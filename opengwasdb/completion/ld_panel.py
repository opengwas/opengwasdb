"""Read-only interface for the LD reference panel used in Reference Completion.

Panel layout (flat/production):
    ld_dir/{ancestry}/{chr}/{block_name}.tsv              (required)
    ld_dir/{ancestry}/{chr}/{block_name}.ldeig.npz        (eigendecomposition)
    ld_dir/{ancestry}/{chr}/{block_name}.unphased.vcor1.gz (optional LD matrix)

Completion consumes eigenvectors only, so the eigendecomposition is the primary
artifact (ADR 0031, store-format spec §13.1). A block loads when it has a variant
table plus *either* an eigendecomposition or an LD matrix to derive one from; the
matrix alone is retained for panels predating that contract.

A panel's `SNP` id sorts its two alleles, and its eigenvectors and `EAF` are for
its `EA` allele. An indel's ALID spells its reference allele first (ADR 0079),
which the id cannot say, so an indel is placed only where the panel declares its
reference: a block's own `REF` column, or else the indel-reference table beside
the panel's blocks (`ld_dir/{ancestry}/indel_reference.tsv.gz`, which
`scripts/build_panel_indel_reference.py` writes from GRCh38 evidence, and which
is read only beside a provenance its checksum matches). Every other indel names
no ALID. A variant whose ALID's `A1` is not its `EA` is re-signed for its `A1`
when its block is read (`LDBlock.flipped`); a row with no `EA`, or whose `EA`
is neither of its alleles, names none.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import queue
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import copy_context
from dataclasses import dataclass, field
from decimal import Context, Decimal, localcontext
from errno import EINVAL
from functools import lru_cache
from gzip import GzipFile
from io import BytesIO, TextIOWrapper
from pathlib import Path
from typing import Any, BinaryIO, Final, Literal, Protocol, TypeVar
from zipfile import BadZipFile

import numpy as np
import pysam
from numpy.lib.npyio import NpzFile
from ogquery.alid_sidecar import encode_alids
from ogquery.cpra import CpraStatus, ReferenceSequence, to_cpra
from ogquery.ld.format.identity import CPRA_COLUMNS

from opengwasdb.completion.impute import (
    components_for,
    cumulative_variance,
    ld_pca,
    min_observed_points,
)
from opengwasdb.ld.format.cpra_panel import (
    PROVENANCE_FILE,
    REFERENCE_FROM,
    SIDECAR_ARRAYS,
    TABLE_COLUMNS,
    BlockRecord,
    CpraPanelError,
    FileRecord,
    PanelProvenance,
    block_contract_problem,
    declared_files,
    parse_provenance,
)
from opengwasdb.ld.format.cpra_panel import lineage as cpra_panel_lineage
from opengwasdb.model.digests import files_sha256
from opengwasdb.model.ld_panel_files import (
    INDEL_REFERENCE_PROVENANCE,
    INDEL_REFERENCE_TABLE,
    PanelInputChanged,
    PanelInputs,
    PanelInputUnavailable,
    block_matrix_files,
    block_provenance_path,
    bound_panel_inputs,
    bound_panel_version,
    chromosome_tables,
    indel_reference_index,
    list_chromosomes,
    panel_file_opener,
    panel_input_exists,
    panel_input_files,
    panel_input_io,
    panel_input_path,
    panel_input_size,
    scan_panel_inputs,
    unavailable_panel_input,
)
from opengwasdb.store_reader.identity import (
    VariantNormalisationError,
    identity_allele,
    normalise_chromosome,
)
from opengwasdb.variants import CanonicalVariant, orient_to_canonical
from opengwasdb.variants.ploidy import NON_AUTOSOMES, PloidyError, span_zone

log = logging.getLogger(__name__)
_T = TypeVar("_T")


@dataclass
class LDBlock:
    block_id: str       # "{chr}/{block_name}"
    chrom: str
    start_bp: int
    end_bp: int
    tsv_path: Path
    ld_path: Path | None      # None when the panel stores no LD matrix
    ldeig_npz_path: Path | None
    n_ld_snps: int
    snp_ids: list[str]  # panel-native ids; see canonical_panel_alid
    eaf: np.ndarray     # float64, length n_ld_snps, for the row's EA; NaN where absent
    #: Each row's canonical ALID, or None where it names none: an unparseable
    #: id, an indel the panel declares no reference for, or a row whose `EA`
    #: is not one of its alleles.
    alids: list[str | None]
    #: Each row whose ALID's A1 is not its EA, so its eigenvector row and EAF
    #: are re-signed for its A1 before they meet the Store's statistics.
    flipped: np.ndarray
    #: Where the block's indels took their reference: ``ref_column``, ``table``
    #: or ``none``; and how many indels it holds and how many it placed.
    indel_reference: str
    n_indels: int
    n_indels_placed: int
    #: Per reason, the indels (`INDEL_UNPLACED_REASONS`) and the SNVs and
    #: substitutions (`SNV_UNPLACED_REASONS`) it does not place.
    unplaced_indels: dict[str, int]
    unplaced_snvs: dict[str, int]

    #: For a prepared CPRA block, the ALT frequency already settled with the key.
    oriented_eaf: np.ndarray | None = None
    #: For a CPRA-native block, what its manifest declares of it and the panel's
    #: `stored_variance`: the contract its eigenvectors are held to when they are read.
    declared: tuple[BlockRecord, float] | None = None

    def eaf_for_a1(self) -> np.ndarray:
        """Each row's frequency for its ALID's A1 or its CPRA's ALT."""
        if self.oriented_eaf is not None:
            return self.oriented_eaf
        return np.where(self.flipped, 1.0 - self.eaf, self.eaf)

    def oriented_eigenvectors(self, eigenvectors: np.ndarray) -> np.ndarray:
        """``eigenvectors`` (one row per block position) re-signed for each row's A1:
        a flipped row's correlations with every other row change sign."""
        if not self.flipped.any():
            return eigenvectors
        oriented: np.ndarray = np.where(self.flipped[:, None], -eigenvectors, eigenvectors)
        return oriented


def _strip_chr(s: str) -> str:
    return s[3:] if s.startswith("chr") else s


def panel_id_parts(snp_id: str) -> tuple[str, str, str, str] | None:
    """``(chrom, pos, allele, allele)`` of a panel SNP id, in its own order:
    ``[chr]CHR:POS:A:B``, or ``[chr]CHR:POS_A_B`` as the UKB EUR panel writes it."""
    parts = _strip_chr(snp_id).split(":")
    if len(parts) == 4:
        chrom, pos_s, first, second = parts
        return chrom, pos_s, first, second
    if len(parts) == 2 and parts[1].count("_") == 2:
        chrom, rest = parts
        pos_s, first, second = rest.split("_")
        return chrom, pos_s, first, second
    return None


def canonical_panel_alid(snp_id: str, reference: str | None = None) -> str | None:
    """Normalise an LD-panel SNP id to a canonical store ALID (``chr:pos:a1:a2``).

    Handles both the legacy ``[chr]CHR:POS_REF_ALT`` form (underscores, as in the
    UKB EUR panel) and an already-colon-delimited ``CHR:POS:A1:A2`` form, sorting
    the alleles of an SNV or a substitution. Returns None for ids that don't
    parse — callers treat that as "not matchable" rather than an error, so a panel
    carrying a stray malformed row does not fail a whole block.

    An indel's ALID spells its reference allele first (ADR 0079), and no panel id
    says which allele that is: every panel on the host writes the pair sorted,
    whatever the genome's reference (issue #381). ``reference`` is the allele
    the panel declares the reference, from its `REF` column or its
    indel-reference table; without one, or with one that is neither allele, an
    indel names no ALID, so completion neither matches nor fills it.
    """
    parts = panel_id_parts(snp_id)
    if parts is None:
        return None
    chrom, pos_s, first, second = parts
    if len(first) != len(second):
        if reference is None or identity_allele(reference) not in {
            identity_allele(first), identity_allele(second)
        }:
            return None
        alt = second if identity_allele(reference) == identity_allele(first) else first
        first, second = reference, alt
    try:
        return orient_to_canonical(
            chrom, int(pos_s), second, first, other_is_reference=True
        ).variant.alid
    except (VariantNormalisationError, ValueError):
        return None


def panel_variant(alid: str) -> CanonicalVariant | None:
    """The canonical variant a panel ALID (`canonical_panel_alid`'s) names, or
    None where it names none. An ALID read back keeps its order: an indel's A1
    is its reference (ADR 0079), and an SNV's pair is already sorted."""
    parts = alid.split(":")
    if len(parts) != 4:
        return None
    chrom, pos_s, a1, a2 = parts
    try:
        return orient_to_canonical(chrom, int(pos_s), a2, a1, other_is_reference=True).variant
    except (VariantNormalisationError, ValueError):
        return None


def panel_key_variant(key: str, *, cpra: bool) -> CanonicalVariant | None:
    """The variant a panel row's key names: for a 0.4.0 completion (``cpra``) its CPRA's
    chromosome, position, REF and ALT as `to_cpra` spelt them, the order a 0.4.0 Variant Table
    holds them in (`variants.axis.CPRA_AXIS`), never re-sorted; for the 0.3 series its ALID's
    (`panel_variant`)."""
    if not cpra:
        return panel_variant(key)
    chrom, pos_s, ref, alt = key.split(":")
    return CanonicalVariant(chrom, int(pos_s), ref, alt)


#: An indel's key in an indel-reference table: its chromosome, its position,
#: and its two alleles sorted, each as `identity_allele` spells it.
IndelKey = tuple[str, int, str, str]


def indel_key(chromosome: str, position: str | int, first: str, second: str) -> IndelKey | None:
    """The key a table holds an indel under, or None for alleles of one length
    or a site that names none. The table's builder keys the panel's ids and its
    evidence by it, and completion looks each panel indel up by it, so the two
    never spell one key two ways."""
    first, second = identity_allele(first.strip()), identity_allele(second.strip())
    if len(first) == len(second):
        return None
    try:
        chrom = normalise_chromosome(chromosome)
        pos = int(position)
    except (VariantNormalisationError, ValueError):
        return None
    a1, a2 = sorted((first, second))
    return chrom, pos, a1, a2


#: The indel-reference table's columns. ``allele1``/``allele2`` are the panel id's (sorted)
#: alleles, ``reference`` one of them or ``.``, and ``outcome`` how it was
#: settled or why not.
INDEL_REFERENCE_COLUMNS = ("chromosome", "position", "allele1", "allele2", "reference", "outcome")


#: What a table's provenance must record: the table's checksum, and the
#: counts and script revision a completion record repeats.
_PROVENANCE_KEYS = ("table_sha256", "counts", "revision")


class IndelReferenceTableError(ValueError):
    """An indel-reference table completion does not read: one with no
    provenance beside it, or one its provenance's checksum does not match."""


def indel_reference_table(ancestry_dir: Path) -> Path | None:
    """The panel's indel-reference table, or None when it has none."""
    path = Path(ancestry_dir) / INDEL_REFERENCE_TABLE
    return path if panel_input_exists(path) else None


@dataclass(frozen=True)
class _IndelReference:
    """An opened indel-reference table, its checksum and its provenance."""

    tabix: pysam.TabixFile
    sha256: str
    provenance: dict[str, object]


def _sha256(path: Path) -> str:
    with panel_input_io(path), open(path, "rb", opener=panel_file_opener) as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _read_indel_reference(path: str) -> _IndelReference:
    """The table at ``path``, once its provenance is found and its checksum
    matches the one the provenance records. A table that cannot say what
    evidence settled it, or is not the table its provenance describes, would
    place indels by a reference nothing vouches for."""
    table = Path(path)
    provenance = _read_indel_provenance(table)
    digest = _sha256(table)
    if provenance["table_sha256"] != digest:
        provenance_path = table.with_name(INDEL_REFERENCE_PROVENANCE)
        raise IndelReferenceTableError(
            f"{table} has sha256 {digest}, but {provenance_path} records table_sha256 "
            f"{provenance['table_sha256']}: the table is not the one its provenance describes"
        )
    return _IndelReference(_panel_tabix(table), digest, provenance)


def _read_indel_provenance(table: Path) -> dict[str, object]:
    provenance_path = table.with_name(INDEL_REFERENCE_PROVENANCE)
    if not panel_input_exists(provenance_path) or (
        bound_panel_version() is None and not provenance_path.is_file()
    ):
        raise IndelReferenceTableError(
            f"{table} has no {INDEL_REFERENCE_PROVENANCE} beside it, so nothing says "
            "what evidence settled its indels; completion does not read it (ADR 0079)"
        )
    with (
        panel_input_io(provenance_path),
        open(provenance_path, encoding="utf-8", opener=panel_file_opener) as handle,
    ):
        provenance = json.load(handle)
    if not isinstance(provenance, dict):
        raise IndelReferenceTableError(f"{provenance_path} is not a JSON object")
    missing = [key for key in _PROVENANCE_KEYS if provenance.get(key) is None]
    if missing:
        raise IndelReferenceTableError(f"{provenance_path} records no {', '.join(missing)}")
    return provenance


def _panel_tabix(table: Path) -> pysam.TabixFile:
    if bound_panel_version() is None:
        return pysam.TabixFile(str(table))
    index = indel_reference_index(table)
    if not panel_input_exists(index):
        raise OSError(f"index `{index}` not found")
    with panel_input_path(table) as tabix_path, panel_input_path(index) as index_path:
        try:
            return pysam.TabixFile(tabix_path, index=index_path)
        except OSError as exc:
            # HTSlib reopens the checked descriptors and pysam can omit the errno.
            raise unavailable_panel_input(table, exc) from exc


class _IndelReferenceCache(threading.local):
    """Keep a Tabix cursor private to the thread making its fetches."""

    def __init__(self) -> None:
        @lru_cache(maxsize=8)
        def read(path: str, panel_version: str | None) -> _IndelReference:
            return _read_indel_reference(path)

        self.read = read

    def clear(self) -> None:
        self.read.cache_clear()


_indel_references = _IndelReferenceCache()
# A fork also inherits the calling thread's handles, which would share file offsets.
os.register_at_fork(after_in_child=_indel_references.clear)


def _open_indel_reference(path: str) -> _IndelReference:
    return _indel_references.read(path, bound_panel_version())


class PanelIndelReference:
    """One CPRA preparation's indel-reference table, opened only if a block uses it."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._opened: _IndelReference | None = None

    def read(self) -> _IndelReference:
        if self._opened is None:
            assert self.path is not None
            self._opened = _read_indel_reference(str(self.path))
        return self._opened

    def close(self) -> None:
        if self._opened is not None:
            self._opened.tabix.close()
            self._opened = None


@contextmanager
def open_panel_indel_reference(ancestry_dir: Path) -> Iterator[PanelIndelReference]:
    """Keep placement and provenance on one handle even if a path is reused between runs."""
    reference = PanelIndelReference(indel_reference_table(ancestry_dir))
    try:
        yield reference
    finally:
        reference.close()


def _table_references(
    tabix: pysam.TabixFile, table: Path, chrom: str, start_bp: int, end_bp: int,
) -> dict[IndelKey, str]:
    """``key -> reference`` for the settled indels the table holds in one
    block's extent."""
    if chrom not in tabix.contigs:
        return {}
    settled: dict[IndelKey, str] = {}
    lines = tabix.fetch(chrom, max(start_bp - 1, 0), end_bp)
    for line in _tabix_lines(table, lines):
        chromosome, pos, allele1, allele2, reference, _outcome = line.split("\t")
        key = indel_key(chromosome, pos, allele1, allele2)
        if key is not None and reference != ".":
            settled[key] = reference
    return settled


def _tabix_lines(table: Path, lines: Iterable[str]) -> Iterator[str]:
    try:
        yield from lines
    except ValueError as exc:
        if bound_panel_version() is None or str(exc) != "iteration failed (error code -2)":
            raise
        # Pysam drops the errno and gives native read/seek and record errors the same code.
        raise PanelInputUnavailable(None, str(exc), str(table)) from exc


def indel_reference_rows(table: Path) -> Iterator[tuple[str, str, str, str, str, str]]:
    """Every row of an indel-reference table, contig by contig, as its six fields:
    chromosome, position, the two alleles, the reference (`.` when unsettled) and the
    outcome. Read only once its provenance vouches for it (ADR 0079 §6)."""
    tabix = _open_indel_reference(str(table)).tabix
    for contig in tabix.contigs:
        for line in _tabix_lines(table, tabix.fetch(contig)):
            chromosome, pos, allele1, allele2, reference, outcome = line.split("\t")
            yield chromosome, pos, allele1, allele2, reference, outcome


class PanelReadMismatchError(RuntimeError):
    """A block read where it is completed named its rows otherwise than the read
    the completion was planned from."""


@dataclass(frozen=True)
class BlockPlacement:
    """What one read of a block named: its rows, the rows it gave an ALID, the
    indels it placed, and a digest of every row's ALID and whether it is
    re-signed. A completion records the panel as its plan read it, and fills
    from each block as a worker reads it again; the two must be one reading.
    """

    n_rows: int
    n_named: int
    n_indels_placed: int
    digest: str

    @classmethod
    def of(cls, block: LDBlock) -> BlockPlacement:
        named = "\n".join("" if alid is None else alid for alid in block.alids)
        digest = hashlib.sha256(named.encode() + block.flipped.tobytes()).hexdigest()
        return cls(
            len(block.alids), sum(alid is not None for alid in block.alids),
            block.n_indels_placed, digest,
        )

    def require(self, block: LDBlock) -> None:
        """Raise `PanelReadMismatchError` where ``block``, read again, is not
        this reading: a read that places fewer indels, as a worker reading the
        indel table through another process's handle once did, would fill a
        panel the completion record does not describe."""
        again = BlockPlacement.of(block)
        if again != self:
            raise PanelReadMismatchError(
                f"LD block {block.block_id}: this read names {again.n_named} of "
                f"{again.n_rows} rows and places {again.n_indels_placed} indels, where "
                f"the read the completion was planned from named {self.n_named} of "
                f"{self.n_rows} and placed {self.n_indels_placed}"
            )


class PanelPlacement:
    """How a completion's panel blocks placed their rows, for its log and its
    record (`provenance.completion.panel_indels` and `panel_snvs_unplaced`,
    ADR 0079), and each block's own placement, which the read that completes
    it must repeat (`BlockPlacement`).

    A panel with neither a `REF` column nor an indel-reference table places no
    indel; its blocks are still read, its indels are no row of the Store, so
    `completion_quality` counts them nowhere, and this record says why. Every count
    is summed over LD blocks: an indel on a block boundary counts once per block.
    """

    def __init__(self, *, cpra: bool = False, native: bool = False) -> None:
        """``cpra``: the panel is keyed by CPRA (a 0.4.0 completion), so its record counts the
        0.4.0 reasons too (`CPRA_INDEL_UNPLACED_REASONS`, `CPRA_SNV_UNPLACED_REASONS`), each
        at 0 where no row was left out for it; the 0.3 record's reasons are fixed. ``native``:
        the panel is CPRA-native, so every row's key is its CPRA as generated, and the record
        says so (`reference_from` `cpra`) though no block is read (ADR 0114 §5)."""
        indel_reasons, snv_reasons = (
            (CPRA_INDEL_UNPLACED_REASONS, CPRA_SNV_UNPLACED_REASONS)
            if cpra
            else (INDEL_UNPLACED_REASONS, SNV_UNPLACED_REASONS)
        )
        self.cpra = cpra
        self.sources: set[str] = {REFERENCE_FROM} if native else set()
        self.tables: set[Path] = set()
        self.n_indels = 0
        self.n_placed = 0
        self.unplaced_indels = Counter({reason: 0 for reason in indel_reasons})
        self.unplaced_snvs = Counter({reason: 0 for reason in snv_reasons})
        self.blocks: dict[Path, BlockPlacement] = {}

    def add(self, block: LDBlock) -> None:
        unknown = (set(block.unplaced_indels) - set(self.unplaced_indels)) | (
            set(block.unplaced_snvs) - set(self.unplaced_snvs)
        )
        if unknown:
            raise ValueError(
                f"LD block {block.block_id} counts rows unplaced for {sorted(unknown)}, which "
                "this completion's record does not hold: it was keyed by the other series"
            )
        if not self.cpra:
            self.blocks[block.tsv_path] = BlockPlacement.of(block)
        self.sources.add(block.indel_reference)
        if block.indel_reference == "table":
            table = indel_reference_table(block.tsv_path.parent.parent)
            if table is not None:
                self.tables.add(table)
        self.n_indels += block.n_indels
        self.n_placed += block.n_indels_placed
        self.unplaced_indels.update(block.unplaced_indels)
        self.unplaced_snvs.update(block.unplaced_snvs)

    def record(
        self, indel_reference: PanelIndelReference | None = None
    ) -> dict[str, dict[str, object]]:
        """The completion record's two entries. ``panel_indels``: where the
        references came from, each table read (with its checksum and
        provenance), the indels read and placed, and, per reason, those not
        placed, which sum to the difference. ``panel_snvs_unplaced``: per
        reason, the SNVs and substitutions not placed."""
        source = next(iter(self.sources)) if len(self.sources) == 1 else (
            "mixed" if self.sources else "none"
        )
        return {
            "panel_indels": {
                "reference_from": source,
                "tables": [
                    indel_reference_record(table, indel_reference) for table in sorted(self.tables)
                ],
                "n_indels": self.n_indels,
                "n_placed": self.n_placed,
                "unplaced": dict(self.unplaced_indels),
            },
            "panel_snvs_unplaced": dict(self.unplaced_snvs),
        }

    def log(self, ld_dir: str | Path, ancestry: str) -> None:
        if self.n_indels and not self.n_placed:
            log.warning(
                "LD panel %s/%s names no indel's reference (no REF column, no %s): "
                "its %d indels are neither matched nor filled",
                ld_dir, ancestry, INDEL_REFERENCE_TABLE, self.n_indels,
            )
        elif self.n_indels:
            log.info(
                "LD panel %s/%s: %d of %d indels placed by %s",
                ld_dir, ancestry, self.n_placed, self.n_indels, ", ".join(sorted(self.sources)),
            )
        unplaced_snvs = sum(self.unplaced_snvs.values())
        if unplaced_snvs:
            log.warning(
                "LD panel %s/%s: %d SNV rows are not placed (%s): they record no EA, "
                "one that is neither of their alleles, or an id no ALID can spell",
                ld_dir, ancestry, unplaced_snvs, dict(self.unplaced_snvs),
            )


def indel_reference_record(
    table: Path, indel_reference: PanelIndelReference | None = None
) -> dict[str, object]:
    """What a completion records of the indel-reference table it read: its path,
    checksum, counts and revision, once its provenance vouches for it."""
    opened = (
        _open_indel_reference(str(table))
        if indel_reference is None else indel_reference.read()
    )
    return {
        "path": str(table),
        "sha256": opened.sha256,
        "counts": opened.provenance["counts"],
        "revision": opened.provenance["revision"],
    }


def snp_position(snp_id: str) -> int:
    """Extract the base-pair position from a panel SNP id (either format).

    Returns -1 if it cannot be parsed.
    """
    parts = _strip_chr(snp_id).split(":")
    field = parts[1] if len(parts) >= 2 else parts[0]
    try:
        return int(field.split("_")[0])
    except ValueError:
        return -1


@dataclass(frozen=True)
class _BlockTable:
    """One block TSV's columns: ids, EA frequencies, extent, and, where the
    panel writes them, each row's EA and its REF."""

    snp_ids: list[str]
    eaf: np.ndarray
    eaf_text: list[str]
    min_bp: int
    max_bp: int
    effect: list[str] | None
    reference: list[str] | None


def _float_or_nan(cell: str | None) -> float:
    try:
        return float(cell or "nan")
    except ValueError:
        return float("nan")


def _int_or_zero(cell: str | None) -> int:
    try:
        return int(cell or "")
    except ValueError:
        return 0


def _optional_column(rows: list[dict[str, str]], names: set[str], name: str) -> list[str] | None:
    """One column's cells, empty where a row has none, or None when the block has no such column."""
    if name not in names:
        return None
    return [row.get(name) or "" for row in rows]


#: The columns that make a block table CPRA-native, in any order: its CPRA key and the ALT
#: frequency it is signed for. No table keyed on read names either (its are `SNP`, `EA`, `EAF`).
_NATIVE_KEY_COLUMNS: Final = frozenset({CPRA_COLUMNS.key, CPRA_COLUMNS.frequency})


def _refuse_unprovenanced_native_table(tsv_path: Path, names: Sequence[str] | None) -> None:
    """A table in the CPRA-native format, known by its CPRA columns in any order (a damaged one
    with them reordered still), read where no `cpra_panel.json` says it is one, is refused: read
    as a table keyed on read it would be skipped, and its panel completed without it (ADR 0114
    §2)."""
    if _NATIVE_KEY_COLUMNS & set(names or ()):
        raise CpraPanelError(
            f"{tsv_path} is a CPRA-native block table, and {PROVENANCE_FILE} is not beside its "
            "chromosome directory: its genome and sources are unknown, so it is refused (ADR 0114)"
        )


def _read_block_tsv(tsv_path: Path) -> _BlockTable:
    """Parse a block TSV."""
    with panel_input_io(tsv_path), open(tsv_path, opener=panel_file_opener) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        names = set(reader.fieldnames or ())
        rows = list(reader)
    bps = [_int_or_zero(row.get("BP")) for row in rows] or [0]
    eaf_text = [row.get("EAF") or "" for row in rows]
    return _BlockTable(
        snp_ids=[row["SNP"] for row in rows],
        eaf=np.array([_float_or_nan(cell) for cell in eaf_text], dtype=np.float64),
        eaf_text=eaf_text,
        min_bp=min(bps),
        max_bp=max(bps),
        effect=_optional_column(rows, names, "EA"),
        reference=_optional_column(rows, names, "REF"),
    )


#: Why a panel row naming a variant is not placed: an indel the panel
#: declares no reference for; a row whose `EA` is empty, or whose block has no
#: `EA` column; a row whose `EA` is neither of its alleles; and a row whose id
#: no ALID can spell (an allele outside the alphabet, say), once any
#: reference it needs is found.
INDEL_UNPLACED_REASONS = (
    "no_reference", "no_effect_allele", "effect_allele_not_an_allele", "identity_invalid",
)
SNV_UNPLACED_REASONS = ("no_effect_allele", "effect_allele_not_an_allele", "identity_invalid")
#: The reasons a row keyed by CPRA (a 0.4.0 source; `cpra_block_alleles`) is not placed: the
#: 0.3 series' reasons, and why `to_cpra` formed no CPRA (store-format §13, "Completing a 0.4.0
#: release"): its declared REF is not the genome's (`ref_mismatch`); an SNV or substitution with
#: no declared REF neither of whose alleles is the genome's (`allele_not_reference`), never
#: complemented; or a span off the genome's A, C, G, T (`off_sequence`).
#: A row whose declared reference (its `REF` cell, or the indel-reference table's) is neither of
#: its alleles is a bad declaration: counted as `reference_not_an_allele`, never read as no
#: declaration and keyed from the genome's base instead.
REFERENCE_NOT_AN_ALLELE = "reference_not_an_allele"
CPRA_INDEL_UNPLACED_REASONS = (
    *INDEL_UNPLACED_REASONS, REFERENCE_NOT_AN_ALLELE, "ref_mismatch", "off_sequence",
)
CPRA_SNV_UNPLACED_REASONS = (
    *SNV_UNPLACED_REASONS,
    REFERENCE_NOT_AN_ALLELE,
    "allele_not_reference",
    "ref_mismatch",
    "off_sequence",
)


@dataclass(frozen=True)
class _BlockAlleles:
    alids: list[str | None]
    flipped: np.ndarray
    source: str
    n_indels: int
    n_placed: int
    unplaced_indels: dict[str, int]
    unplaced_snvs: dict[str, int]


@dataclass(frozen=True)
class _Row:
    """One panel row's placement: its ALID or None, whether its A1 is not its
    EA, whether it is an indel, and why a row naming a variant is not placed."""

    alid: str | None
    flipped: bool
    indel: bool
    unplaced: str | None


def _block_alleles(
    table: _BlockTable, chrom: str, indel_table: Path | None
) -> _BlockAlleles:
    """Each row's ALID and whether its A1 is not its EA (`_place_row`).

    An indel's reference is the row's `REF`, where the block has the column,
    else the panel's indel-reference table.
    """
    source = _reference_source(table, indel_table)
    settled: Mapping[IndelKey, str] = {}
    if source == "table" and indel_table is not None:
        tabix = _open_indel_reference(str(indel_table)).tabix
        settled = _table_references(tabix, indel_table, chrom, table.min_bp, table.max_bp)
    return _tallied([_place_row(table, i, settled) for i in range(len(table.snp_ids))], source)


def cpra_block_alleles(
    table: _BlockTable, chrom: str, indel_reference: PanelIndelReference, genome: ReferenceSequence
) -> _BlockAlleles:
    """Each row's CPRA, and whether its `EA` is its CPRA's REF (`_cpra_row`): the panel keys a
    0.4.0 source is completed with (store-format §13, "Completing a 0.4.0 release"; ADR 0108 §7,
    §10). A row is keyed by `to_cpra` against `genome`, its `REF` column or the indel-reference
    table as the declared reference; a flipped row's eigenvector row is negated and its EAF
    complemented (`LDBlock.oriented_eigenvectors`, `eaf_for_a1`), so both are for ALT, as a
    0.4.0 Store's statistics are. One indel spelt two ways, by the panel and a source, is one
    CPRA, so completion unions it and never imputes it beside the observed one."""
    path = indel_reference.path
    source = _reference_source(table, path)
    settled: Mapping[IndelKey, str] = {}
    if source == "table":
        assert path is not None
        settled = _table_references(
            indel_reference.read().tabix, path, chrom, table.min_bp, table.max_bp,
        )
    rows = [_cpra_row(table, i, settled, genome) for i in range(len(table.snp_ids))]
    return _tallied(rows, source, (CPRA_INDEL_UNPLACED_REASONS, CPRA_SNV_UNPLACED_REASONS))


def _cpra_row(
    table: _BlockTable, row: int, settled: Mapping[IndelKey, str], genome: ReferenceSequence
) -> _Row:
    """One row keyed by CPRA: not placed without an `EA` that is one of its alleles, an indel
    without a declared reference, or a row `to_cpra` forms no CPRA for (under its status)."""
    parts = panel_id_parts(table.snp_ids[row])
    if parts is None:
        return _Row(None, False, False, None)
    indel = len(parts[2]) != len(parts[3])
    alleles = _row_alleles(table, row, parts, indel)
    if isinstance(alleles, _Row):
        return alleles
    a, b, effect = alleles
    reference, declared_badly = _declared_reference(table, row, parts, settled, indel=indel)
    if declared_badly:
        return _Row(None, False, indel, REFERENCE_NOT_AN_ALLELE)
    if indel and reference is None:
        return _Row(None, False, True, "no_reference")
    declared: Literal["a1", "a2"] | None = (
        None if reference is None else "a1" if reference == a else "a2"
    )
    return _keyed_row(parts, a, b, effect, declared, genome, indel)


def _row_alleles(
    table: _BlockTable, row: int, parts: tuple[str, str, str, str], indel: bool
) -> tuple[str, str, str] | _Row:
    """A row's two alleles and its `EA`, as identity spells them, or the unplaced row that says
    why it has none: no `EA`, an allele outside the alphabet, or an `EA` that is neither."""
    effect = _effect_allele(table, row)
    if not effect:
        return _Row(None, False, indel, "no_effect_allele")
    try:
        a, b = identity_allele(parts[2]), identity_allele(parts[3])
    except VariantNormalisationError:
        return _Row(None, False, indel, "identity_invalid")
    if effect not in (a, b):
        return _Row(None, False, indel, "effect_allele_not_an_allele")
    return a, b, effect


def _keyed_row(
    parts: tuple[str, str, str, str],
    a: str,
    b: str,
    effect: str,
    declared: Literal["a1", "a2"] | None,
    genome: ReferenceSequence,
    indel: bool,
) -> _Row:
    """A row's CPRA from `to_cpra`, flipped where its `EA` is the CPRA's REF, or the unplaced row
    naming the status that formed none."""
    try:
        formed = to_cpra(parts[0], int(parts[1]), a, b, sequence=genome, declared_ref=declared)
    except (VariantNormalisationError, ValueError):
        return _Row(None, False, indel, "identity_invalid")
    if formed.status is not CpraStatus.OK or formed.cpra is None:
        return _Row(None, False, indel, formed.status.value)
    effect_is_alt = formed.a1_is_alt if effect == a else not formed.a1_is_alt
    return _Row(formed.cpra, not effect_is_alt, indel, None)


def _declared_reference(
    table: _BlockTable,
    row: int,
    parts: tuple[str, str, str, str],
    settled: Mapping[IndelKey, str],
    *,
    indel: bool,
) -> tuple[str | None, bool]:
    """The reference a row declares, and whether the declaration is bad: its `REF` cell where the
    block has the column, for any row; else, for an indel, the table's. No declaration (no column
    for an SNV, an empty cell, an indel the table does not settle) is ``(None, False)``, so
    `to_cpra` reads the genome's base for an SNV; a declaration that is neither of the row's
    alleles is ``(None, True)``, dropped and counted (store-format §13), never ignored."""
    if table.reference is not None:
        cell = table.reference[row].strip()
    elif indel:
        key = indel_key(*parts)
        cell = (None if key is None else settled.get(key)) or ""
    else:
        return None, False
    if cell in ("", "."):
        return None, False
    try:
        reference = identity_allele(cell)
    except VariantNormalisationError:
        return None, True
    alleles = {identity_allele(parts[2]), identity_allele(parts[3])}
    return (reference, False) if reference in alleles else (None, True)


def _tallied(
    rows: list[_Row],
    source: str,
    reasons: tuple[tuple[str, ...], tuple[str, ...]] = (
        INDEL_UNPLACED_REASONS, SNV_UNPLACED_REASONS,
    ),
) -> _BlockAlleles:
    """A block's rows, with its indels counted and its unplaced rows tallied by
    reason, indels apart from SNVs."""
    unplaced = {
        True: Counter({reason: 0 for reason in reasons[0]}),
        False: Counter({reason: 0 for reason in reasons[1]}),
    }
    n_indels = n_placed = 0
    for row in rows:
        n_indels += row.indel
        n_placed += row.indel and row.alid is not None
        if row.unplaced is not None:
            unplaced[row.indel][row.unplaced] += 1
    return _BlockAlleles(
        alids=[row.alid for row in rows],
        flipped=np.array([row.flipped for row in rows], dtype=bool),
        source=source,
        n_indels=n_indels,
        n_placed=n_placed,
        unplaced_indels=dict(unplaced[True]),
        unplaced_snvs=dict(unplaced[False]),
    )


def _place_row(table: _BlockTable, row: int, settled: Mapping[IndelKey, str]) -> _Row:
    """One row's placement.

    A row is placed only where its `EA`, which its LD and `EAF` are coded on,
    is one of its alleles (`_oriented_row`). A row with no `EA` -- an empty
    cell, or a block with no `EA` column -- places nothing, SNV or indel,
    since nothing says which allele its LD is for.
    """
    snp_id = table.snp_ids[row]
    parts = panel_id_parts(snp_id)
    if parts is None:
        return _Row(None, False, False, None)
    indel = len(parts[2]) != len(parts[3])
    effect = _effect_allele(table, row)
    if not effect:
        return _Row(None, False, indel, "no_effect_allele")
    if not indel:
        return _oriented_row(canonical_panel_alid(snp_id), effect, indel=False)
    # One reader of a row's declaration for both series (`_declared_reference`). A 0.3
    # completion record's reasons are fixed (store-format §13's four; the golden completion stores
    # and the contract bundle hold them), so a declared reference that is neither allele is
    # counted there under `no_reference`, the row having no usable reference: counted, never
    # ignored. A 0.4.0 completion counts it as `reference_not_an_allele` (`_cpra_row`).
    reference, _declared_badly = _declared_reference(table, row, parts, settled, indel=True)
    if reference is None:
        return _Row(None, False, True, "no_reference")
    return _oriented_row(canonical_panel_alid(snp_id, reference), effect, indel=True)


def _effect_allele(table: _BlockTable, row: int) -> str:
    """A row's `EA` as identity spells it, ``""`` where its cell is empty or
    the block records none."""
    return "" if table.effect is None else identity_allele(table.effect[row].strip())


def _oriented_row(alid: str | None, effect: str, *, indel: bool) -> _Row:
    """A row's placement once its id is read: not placed where no ALID can
    spell it or its `EA` is neither allele, else flipped where its `EA` is its
    ALID's A2."""
    if alid is None:
        return _Row(None, False, indel, "identity_invalid")
    a1, a2 = alid.split(":")[2:]
    if effect not in (a1, a2):
        return _Row(None, False, indel, "effect_allele_not_an_allele")
    return _Row(alid, effect != a1, indel, None)


def _reference_source(table: _BlockTable, indel_table: Path | None) -> str:
    """Where a block's indels take their reference: its `REF` column, the
    panel's table, or nowhere."""
    if table.reference is not None:
        return "ref_column"
    return "none" if indel_table is None else "table"


def panel_indel_frequencies(ld_dir: str | Path, ancestry: str) -> dict[str, float]:
    """``{ALID: A1 frequency}`` of every indel the panel places (ADR 0079).

    The panel's `EAF` is for its `EA`, and a placed indel's A1 is its reference,
    so a deletion's frequency is complemented (`LDBlock.eaf_for_a1`), as its
    eigenvector row is re-signed. A frequency outside ``[0, 1]`` is none.
    """
    frequencies: dict[str, float] = {}
    for chrom in list_chromosomes(ld_dir, ancestry):
        for block in list_all_blocks(ld_dir, ancestry, chrom):
            for alid, eaf in zip(block.alids, block.eaf_for_a1().tolist(), strict=True):
                if alid is None or not 0.0 <= eaf <= 1.0:
                    continue
                _chrom, _pos, a1, a2 = alid.split(":")
                if len(a1) != len(a2):
                    frequencies[alid] = eaf
    return frequencies


def load_block(
    tsv_path: Path, *, genome: ReferenceSequence | None = None,
    indel_reference: PanelIndelReference | None = None, panel: OpenedPanel | None = None,
) -> LDBlock | None:
    """Load one LD block from its TSV path. Returns None if unreadable/incomplete.

    ``panel`` is the inventory the gate verified (`open_cpra_panel`). A CPRA-native block, known
    from its table's header or its panel's manifest before the table is parsed, loads only with
    one, from the bytes the manifest it verified records (`_load_cpra_native`); without one it
    is refused, never returned as no block (ADR 0114 §2). A block keyed on read needs none.

    With a `genome` (the Byte Genome a 0.4.0 source names), each row is keyed by its CPRA and
    flipped where its `EA` is its REF (`cpra_block_alleles`); without one, by the 0.3 series'
    ALID, flipped where its `EA` is not its A1 (`_block_alleles`). `LDBlock.alids` holds the
    keys either way, and `flipped` what re-signs a row for the allele its source signs for.

    A block is loadable when it can yield eigenvectors by either route: a stored
    eigendecomposition, or an LD matrix to derive one from. Requiring the matrix
    would make eigendecomposition-only panels silently empty.

    chrom is taken from the parent directory name, matching the panel's
    ld_dir/{ancestry}/{chr}/{block_name}.tsv layout.
    """
    tsv_path = Path(tsv_path)
    if panel is not None and panel.provenance is not None:
        return _load_cpra_native(tsv_path, panel)
    _refuse_native_table(tsv_path)
    return _load_keyed_on_read(tsv_path, genome, indel_reference)


def _load_keyed_on_read(
    tsv_path: Path, genome: ReferenceSequence | None,
    indel_reference: PanelIndelReference | None,
) -> LDBlock | None:
    """A block of a panel keyed on read (ADR 0111 §6), its rows keyed and flipped as
    `load_block` says; None where it has no LD file or its table cannot be read."""
    matrices = block_matrix_files(tsv_path)
    if not matrices:
        return None
    npz_path = tsv_path.with_suffix(".ldeig.npz")
    ld_path = tsv_path.with_suffix(".unphased.vcor1.gz")
    has_npz = npz_path in matrices
    has_ld = ld_path in matrices

    try:
        table = _read_block_tsv(tsv_path)
    except (PanelInputChanged, PanelInputUnavailable, CpraPanelError):
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not read %s: %s — skipping", tsv_path, exc)
        return None

    chrom = tsv_path.parent.name
    _one_ploidy_zone(tsv_path, chrom, table.min_bp, table.max_bp)
    alleles = _settle_block(table, tsv_path, genome, indel_reference)
    return LDBlock(
        block_id=f"{chrom}/{tsv_path.stem}",
        chrom=chrom,
        start_bp=table.min_bp,
        end_bp=table.max_bp,
        tsv_path=tsv_path,
        ld_path=ld_path if has_ld else None,
        ldeig_npz_path=npz_path if has_npz else None,
        n_ld_snps=len(table.snp_ids),
        snp_ids=table.snp_ids,
        eaf=table.eaf,
        alids=alleles.alids,
        flipped=alleles.flipped,
        indel_reference=alleles.source,
        n_indels=alleles.n_indels,
        n_indels_placed=alleles.n_placed,
        unplaced_indels=alleles.unplaced_indels,
        unplaced_snvs=alleles.unplaced_snvs,
        oriented_eaf=None if genome is None else _cpra_alt_eaf(table, alleles.flipped),
    )


#: `LDBlock.indel_reference` for a CPRA-native block: every row is its CPRA, as generated.
CPRA_NATIVE = REFERENCE_FROM


class GenomeIdentity(Protocol):
    """What the gate reads of a Byte Genome: its sequence digest (ADR 0108 §9). A
    `ReferenceSequence` is one."""

    def digest(self) -> str: ...


class PanelGenomeMismatch(ValueError):
    """A CPRA-native panel generated on another Byte Genome than the one a completion keys by
    (ADR 0114): its CPRAs and its signs are not the release's."""


@dataclass(frozen=True)
class _Manifest:
    """A CPRA-native panel's `cpra_panel.json` as the gate read it, once: the provenance parsed
    from its bytes, and those bytes' size and SHA-256, which the panel's digest records."""

    path: Path
    provenance: PanelProvenance
    size: int
    sha256: str


def _read_manifest(root: Path) -> _Manifest | None:
    """The manifest of the CPRA-native panel at ``root``, read whole on every call, never from a
    cache a same-size edit can outlive; None for a panel keyed on read (ADR 0111 §6). Refused
    unless it is one this reads."""
    path = root / PROVENANCE_FILE
    if not panel_input_exists(path):
        return None
    with panel_input_io(path), open(path, "rb", opener=panel_file_opener) as handle:
        data = handle.read()
    provenance = parse_provenance(json.loads(data.decode("utf-8")), str(path))
    return _Manifest(path, provenance, len(data), hashlib.sha256(data).hexdigest())


def require_panel_genome(
    provenance: PanelProvenance, genome: GenomeIdentity | None, where: str | Path
) -> None:
    """The one identity check a CPRA-native panel needs (ADR 0114): its Byte Genome's sequence
    digest is the completion's. Refused, naming both, where it is not; and refused to a 0.3
    completion, which keys rows by ALID and has no genome to compare."""
    if genome is None:
        raise CpraPanelError(
            f"{where} is a CPRA-native panel, keyed by CPRA and signed for ALT: it completes a "
            "0.4.0 source only, given --byte-genome, never a 0.3 one keyed by ALID (ADR 0114)"
        )
    ours = genome.digest()
    if ours != provenance["sequence_digest"]:
        raise PanelGenomeMismatch(
            f"{where} was generated on the Byte Genome of sequence digest "
            f"{provenance['sequence_digest']}, but this completion keys by {ours}: its CPRAs and "
            "signs are not this release's, so it is refused (ADR 0114)"
        )


@dataclass(frozen=True)
class OpenedPanel:
    """The inventory the one gate verified (`open_cpra_panel`): the panel's root, resolved once
    (its directory resolved, then the ancestry asked for, so a link there keeps its name); the
    ancestry asked for, never a linked directory's own name; the #327 digest of the files the
    gate hashed; and, for a CPRA-native panel, the manifest it verified every file against, on
    the genome it compared once (`require_panel_genome`). A native block loads only with one
    (`load_block`): its blocks are the manifest's (`panel_tables`), and each of their files is
    hashed again as it is opened, so a file replaced or lost since is refused."""

    root: Path
    ancestry: str
    digest: str
    provenance: PanelProvenance | None = None

    @property
    def lineage(self) -> dict[str, Any]:
        """What a completion record repeats of a CPRA-native panel (ADR 0114 §5), from the
        provenance the gate verified, never read again from a path that may since name another
        panel; nothing for a panel keyed on read."""
        return {} if self.provenance is None else cpra_panel_lineage(self.provenance)


@dataclass(frozen=True)
class BoundPanel:
    """A panel gated under the inventory of its inputs it is read through (`bound_cpra_panel`):
    a later reader binds the same inputs and holds the same gated inventory, so the panel it
    reads is the one that was checked, never one a path names by then."""

    inputs: PanelInputs
    opened: OpenedPanel


def bound_cpra_panel(
    ld_dir: str | Path, ancestry: str, genome: GenomeIdentity | None, *,
    defer_contracts: bool = False, verified: Path | None = None,
) -> BoundPanel:
    """The panel at ``ld_dir``/``ancestry``, its inputs captured (`scan_panel_inputs`) and
    gated once under them (`open_cpra_panel`), once it has chromosomes to read. Its root is
    resolved once, here, and gated as resolved. ``defer_contracts`` as `open_cpra_panel_at`.

    With ``verified``, a directory of verified digests (`VerifiedDigests`, #599), the gate
    takes each file's SHA-256 from the panel's record there where its inputs stand at the
    stamps they were hashed at, and refuses the panel where they have changed since; with no
    record, it hashes them and writes one once it has passed."""
    from opengwasdb.completion.verified_panel import VerifiedDigests

    root = Path(ld_dir).resolve()
    check_panel_has_chromosomes(root, ancestry)
    inputs = scan_panel_inputs(root, ancestry, cpra=genome is not None)
    record = None if verified is None else VerifiedDigests.open(
        verified, root / ancestry, ancestry, None if genome is None else genome.digest(), inputs)
    hashes = _sha256_each if record is None else record.hashes(_sha256_each)
    with bound_panel_inputs(inputs):
        opened = open_cpra_panel_at(root / ancestry, ancestry, genome,
                                    defer_contracts=defer_contracts, hashes=hashes)
    if record is not None:
        record.keep(opened.digest)
    return BoundPanel(inputs, opened)


def open_cpra_panel(
    ld_dir: str | Path, ancestry: str, genome: GenomeIdentity | None
) -> OpenedPanel:
    """The one gate every panel passes before any of its blocks is read (ADR 0114 §2), whether
    or not any Analysis reaches one, and the one place its #327 digest is computed. The panel
    root is resolved once, here.

    A panel with a `cpra_panel.json` is CPRA-native. Before any block file is read or hashed,
    its ancestry must be the one asked for and its genome the completion's
    (`require_panel_genome`); its files must then be exactly those its manifest records, each of
    the size and SHA-256 recorded; and each block must be the block it declares: its rows, its key
    sidecar naming them, its eigenvectors and the share of eigenvalue mass they hold
    (`block_contract_problem`). The first fault is refused, by name. A panel without one is keyed
    on read (ADR 0111 §6): it is refused if any table of it is in the native format, before any
    file is hashed."""
    return open_cpra_panel_at(Path(ld_dir).resolve() / ancestry, ancestry, genome)


def open_cpra_panel_at(
    root: Path, ancestry: str, genome: GenomeIdentity | None, *,
    defer_contracts: bool = False, hashes: Callable[[Sequence[Path]], list[str]] | None = None,
) -> OpenedPanel:
    """`open_cpra_panel` of the directory ``root``, its directory already resolved, opened as
    ``ancestry``'s panel whatever ``root`` is named: a link's target, or a generator's staged
    directory, is never read as an ancestry of its own name. With ``defer_contracts`` its
    blocks' contracts are left to the caller, which checks every block's
    (`_require_contract`) before it reads any: the calibration harness, which checks them
    across its workers against the tables it prepares. ``hashes`` gives each input's
    SHA-256: `_sha256_each`, each read whole, unless a verified record stands for it
    (`bound_cpra_panel`)."""
    hashes = hashes or _sha256_each
    manifest = _read_manifest(root)
    if manifest is None:
        return _opened_on_read(root, ancestry, genome, hashes)
    provenance = manifest.provenance
    _require_recorded_ancestry(root, provenance, ancestry)
    require_panel_genome(provenance, genome, root)
    files = panel_input_files(root.parent, root.name, cpra=genome is not None)
    declared = declared_files(provenance)
    _require_declared(root, files, declared)
    hashed = _require_hashes(
        root, [path for path in files if path != manifest.path], declared, hashes)
    for name in [] if defer_contracts else provenance["blocks"]:
        _require_contract(root, name, provenance)
    hashed[manifest.path] = manifest.sha256
    digest = _digest_of(
        root, files, [hashed[path] for path in files], {manifest.path: manifest.size}
    )
    return OpenedPanel(root, ancestry, digest, provenance)


def _require_recorded_ancestry(
    root: Path, provenance: Mapping[str, Any], ancestry: str
) -> None:
    if provenance["ancestry"] != ancestry:
        raise CpraPanelError(
            f"{root}: {PROVENANCE_FILE} records ancestry {provenance['ancestry']!r}, and the "
            f"completion asked for {ancestry!r}: its LD is another population's"
        )


def _opened_on_read(
    root: Path, ancestry: str, genome: GenomeIdentity | None,
    hashes: Callable[[Sequence[Path]], list[str]],
) -> OpenedPanel:
    """`open_cpra_panel_at` of a panel keyed on read: refused where a table of it is native,
    else its digest, of the inputs a completion of its format reads (`panel_input_files`): a
    0.4.0 one's (a ``genome``) hash each block's provenance, a 0.3 one's do not."""
    _refuse_unprovenanced_native_tables(root.parent, root.name)
    files = panel_input_files(root.parent, root.name, cpra=genome is not None)
    return OpenedPanel(root, ancestry, _digest_of(root, files, hashes(files)))


def _require_hashes(
    root: Path, files: list[Path], declared: Mapping[str, Any],
    hashes: Callable[[Sequence[Path]], list[str]],
) -> dict[Path, str]:
    """Each block file's SHA-256 (``hashes``'), refused, naming the first, where one is not
    the hash its manifest records."""
    hashed = dict(zip(files, hashes(files), strict=True))
    for path, digest in hashed.items():
        name = path.relative_to(root).as_posix()
        if declared[name]["sha256"] != digest:
            raise CpraPanelError(
                f"{root}: {name} has SHA-256 {digest}, where {PROVENANCE_FILE} records "
                f"{declared[name]['sha256']}: it is not the file the panel was generated with"
            )
    return hashed


def _require_declared(root: Path, files: list[Path], declared: Mapping[str, Any]) -> None:
    """Refuse a panel whose inputs are not the files its manifest records, or one whose size is
    not the recorded size, naming the first: a block declared and missing would be completed
    against no LD, and one undeclared has no source."""
    held = {path.relative_to(root).as_posix(): path for path in files}
    held.pop(PROVENANCE_FILE)
    faults = [
        *(f"records {name}, which it lacks" for name in sorted(set(declared) - set(held))),
        *(f"holds {name}, which {PROVENANCE_FILE} does not record"
          for name in sorted(set(held) - set(declared))),
        *(
            f"{name} is {panel_input_size(held[name])} bytes, where {PROVENANCE_FILE} records "
            f"{declared[name]['size']}" for name in sorted(set(held) & set(declared))
            if panel_input_size(held[name]) != declared[name]["size"]
        ),
    ]
    if faults:
        raise CpraPanelError(f"{root}: {faults[0]} ({len(faults)} file fault(s))")


def _require_contract(
    root: Path, name: str, provenance: PanelProvenance, keys: list[str] | None = None
) -> None:
    """Refuse a block whose table and archive are not the block its manifest declares, though
    their bytes hash as recorded: a manifest can be rewritten to match a broken archive.
    ``keys`` are its table's, where the caller has parsed it from the verified bytes."""
    tsv_path = root / f"{name}.tsv"
    if keys is None:
        keys, _positions, _eaf = _read_cpra_table(tsv_path, tsv_path.parent.name)
    values, sidecar, shape = _archive_contract(tsv_path.with_suffix(".ldeig.npz"))
    problem = block_contract_problem(
        provenance["blocks"][name], provenance["rules"]["stored_variance"],
        rows=len(keys), sidecar_names_rows=_sidecar_names(sidecar, keys),
        values=values, vectors_shape=shape,
    )
    if problem is not None:
        raise CpraPanelError(f"{root}: block {name} {problem}")


def _archive_contract(
    path: Path,
) -> tuple[np.ndarray, list[np.ndarray], tuple[int, ...]]:
    """A block archive's eigenvalues, its key sidecar's arrays and its eigenvectors' shape, the
    vectors themselves never read; refused where it lacks one of them."""

    def read(data: NpzFile) -> tuple[np.ndarray, list[np.ndarray], tuple[int, ...]]:
        missing = [n for n in ("values", "vectors", *SIDECAR_ARRAYS) if n not in data.files]
        if missing:
            raise CpraPanelError(f"{path} holds no {', '.join(missing)}")
        assert data.zip is not None  # an archive np.load opened, as a zip, until it is closed
        with data.zip.open("vectors.npy") as member:
            header = (
                np.lib.format.read_array_header_1_0
                if np.lib.format.read_magic(member) == (1, 0)
                else np.lib.format.read_array_header_2_0
            )
            shape = header(member)[0]
        values: np.ndarray = data["values"].astype(np.float64)
        return values, [data[n] for n in SIDECAR_ARRAYS], tuple(shape)

    try:
        return _from_npz(path, read)
    except (PanelInputChanged, PanelInputUnavailable, CpraPanelError):
        raise
    except (BadZipFile, EOFError, KeyError, OSError, ValueError) as exc:
        raise CpraPanelError(f"{path}: its archive cannot be read: {exc}") from exc


def _sidecar_names(sidecar: list[np.ndarray], keys: list[str]) -> bool:
    """Whether a key sidecar names the table's rows, row for row: each of its arrays is the one
    the table's keys encode to (`encode_alids`, as the generator wrote it). A search alone would
    not do: it matches on each key's leading bytes, so a sidecar with other bytes can pass it."""
    try:
        made = encode_alids(keys)
    except ValueError:  # an empty or repeated key: no sidecar names such rows
        return False
    expected = (made.utf8, made.offsets, made.keys, made.order)
    return all(
        np.array_equal(held, wanted) and held.dtype == wanted.dtype
        for held, wanted in zip(sidecar, expected, strict=True)
    )


def _from_npz(
    path: Path, read: Callable[[NpzFile], _T], declared: FileRecord | None = None
) -> _T:
    """``read`` of the archive at ``path``: where its manifest's record is ``declared``, of the
    bytes hashed as they are read (`_verified_bytes`), else streamed through the guarded reader
    that keeps a bound panel's I/O errors distinct from an unreadable archive."""
    if declared is not None:
        with np.load(BytesIO(_verified_bytes(path, declared)), allow_pickle=False) as data:
            return read(data)
    try:
        with panel_input_io(path), open(path, "rb", opener=panel_file_opener) as handle:
            reader = (
                handle if bound_panel_version() is None
                else _GuardedNpzReader(handle, panel_input_size(path))
            )
            with np.load(reader, allow_pickle=False) as data:
                return read(data)
    except _NpzIOError as exc:
        raise unavailable_panel_input(path, exc.error) from exc.error


def _refuse_unprovenanced_native_tables(ld_dir: Path, ancestry: str) -> None:
    """Refuse a panel with no `cpra_panel.json` any of whose tables is in the CPRA-native format:
    read as a panel keyed on read, its blocks would be skipped and completed against nothing."""
    for table in panel_input_files(ld_dir, ancestry):
        if table.suffix == ".tsv":
            _refuse_unprovenanced_native_table(table, _table_header(table))


def _table_header(table: Path) -> list[str]:
    """A block table's column names: its first line, and nothing more of it read."""
    with panel_input_io(table), open(table, encoding="utf-8", opener=panel_file_opener) as fh:
        return fh.readline().rstrip("\r\n").split("\t")


def _refuse_native_table(tsv_path: Path) -> None:
    """Refuse a CPRA-native block, known from its table's header or its panel's manifest before
    the table is parsed, to a caller that holds no inventory the gate verified: loaded without
    one it would be unchecked, and skipped where its archive is missing (ADR 0114 §2)."""
    if panel_input_exists(tsv_path.parent.parent / PROVENANCE_FILE):
        raise CpraPanelError(
            f"{tsv_path} is a block of a CPRA-native panel, and it loads only with the inventory "
            "the gate verified (open_cpra_panel), which this caller does not hold: refused, "
            "never skipped (ADR 0114)"
        )
    if panel_input_exists(tsv_path):  # a missing table is no block, as it always was
        _refuse_unprovenanced_native_table(tsv_path, _table_header(tsv_path))


def _verified_bytes(path: Path, declared: FileRecord) -> bytes:
    """The bytes of ``path``, read once, refused unless their size and SHA-256 are the ones the
    manifest the gate verified records: what a load parses is what was checked, whatever has
    happened to the file since (spec §13.3)."""
    try:
        with panel_input_io(path), open(path, "rb", opener=panel_file_opener) as handle:
            data = handle.read()
    except FileNotFoundError as exc:
        raise CpraPanelError(
            f"{path} is missing, where the manifest the gate verified records it: a declared "
            "block file is refused, never skipped (ADR 0114)"
        ) from exc
    digest = hashlib.sha256(data).hexdigest()
    if (len(data), digest) != (declared["size"], declared["sha256"]):
        raise CpraPanelError(
            f"{path} is {len(data)} bytes of SHA-256 {digest}, where the manifest the gate "
            f"verified records {declared['size']} bytes of {declared['sha256']}: it is not the "
            "file the gate verified, so it is refused"
        )
    return data


def _load_cpra_native(tsv_path: Path, panel: OpenedPanel) -> LDBlock:
    """One block of a CPRA-native panel, read as written: its CPRAs, ALT frequencies and
    ALT-signed LD, with no row flipped and none unplaced. It is loaded only from the inventory the
    gate verified, which compared its genome once (`require_panel_genome`), never again here.
    Its table is read from bytes hashed as they are read (`_verified_bytes`) and its archive
    likewise when it is read (`load_ld_eigenvectors`), so a file replaced or lost since the gate
    is refused, never read."""
    assert panel.provenance is not None
    _require_ancestry(tsv_path.parent.parent, tsv_path.parent.parent.name, panel)
    chrom = tsv_path.parent.name
    name = f"{chrom}/{tsv_path.stem}"
    record = panel.provenance["blocks"].get(name)
    if record is None:
        raise CpraPanelError(f"{tsv_path} is no block {PROVENANCE_FILE} records")
    tsv_path = panel.root / f"{name}.tsv"  # read under the root the gate resolved, not again
    text = _verified_bytes(tsv_path, record["files"][f"{name}.tsv"]).decode("utf-8")
    keys, positions, eaf = _read_cpra_table(tsv_path, chrom, text)
    start_bp, end_bp = int(positions.min()), int(positions.max())
    _one_ploidy_zone(tsv_path, chrom, start_bp, end_bp)
    variants = [panel_key_variant(key, cpra=True) for key in keys]
    n_indels = sum(len(v.effect_allele) != len(v.other_allele) for v in variants if v is not None)
    return LDBlock(
        block_id=name,
        chrom=chrom,
        start_bp=start_bp,
        end_bp=end_bp,
        tsv_path=tsv_path,
        ld_path=None,
        ldeig_npz_path=tsv_path.with_suffix(".ldeig.npz"),
        n_ld_snps=len(keys),
        snp_ids=keys,
        eaf=eaf,
        alids=list(keys),
        flipped=np.zeros(len(keys), dtype=bool),
        indel_reference=CPRA_NATIVE,
        n_indels=n_indels,
        n_indels_placed=n_indels,
        unplaced_indels=dict.fromkeys(CPRA_INDEL_UNPLACED_REASONS, 0),
        unplaced_snvs=dict.fromkeys(CPRA_SNV_UNPLACED_REASONS, 0),
        oriented_eaf=eaf,
        declared=(record, float(panel.provenance["rules"]["stored_variance"])),
    )


def _read_cpra_table(
    tsv_path: Path, chrom: str, text: str | None = None
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """A CPRA-native block table's keys, positions and ALT frequencies, each row checked: its
    key on the block's chromosome at its position, its frequency in [0, 1]. ``text`` is the
    table as already read, where the caller has verified its bytes."""
    rows = _cpra_table_rows(tsv_path, text)
    keys = [row[0] for row in rows]
    positions = np.array([int(row[1]) for row in rows], dtype=np.int64)
    eaf = np.array([float(row[2]) for row in rows], dtype=np.float64)
    misplaced = _misplaced_key(keys, positions, chrom)
    if misplaced is not None:
        raise CpraPanelError(f"{tsv_path}: {misplaced} is not a CPRA on {chrom} at its position")
    if not (np.isfinite(eaf) & (eaf >= 0) & (eaf <= 1)).all():
        raise CpraPanelError(f"{tsv_path}: an ALT frequency is outside [0, 1]")
    return keys, positions, eaf


def _misplaced_key(keys: list[str], positions: np.ndarray, chrom: str) -> str | None:
    """The first key that is not four fields on ``chrom`` at its row's position, if any."""
    for key, pos in zip(keys, positions.tolist(), strict=True):
        try:
            variant = panel_key_variant(key, cpra=True)
        except ValueError:
            return key
        if variant is None or (variant.chromosome, variant.position) != (chrom, pos):
            return key
    return None


def _cpra_table_rows(tsv_path: Path, text: str | None = None) -> list[list[str]]:
    """A CPRA-native block table's rows, once its header and every row's width are its own."""
    if text is None:
        with panel_input_io(tsv_path), open(tsv_path, opener=panel_file_opener) as handle:
            text = handle.read()
    lines = text.splitlines()
    if not lines or tuple(lines[0].split("\t")) != TABLE_COLUMNS:
        raise CpraPanelError(f"{tsv_path}: a CPRA-native block's columns are {TABLE_COLUMNS}")
    rows = [line.split("\t") for line in lines[1:]]
    if not rows or any(len(row) != len(TABLE_COLUMNS) for row in rows):
        raise CpraPanelError(f"{tsv_path}: every row needs {len(TABLE_COLUMNS)} fields")
    return rows


def _settle_block(
    table: _BlockTable, path: Path, genome: ReferenceSequence | None,
    indel_reference: PanelIndelReference | None,
) -> _BlockAlleles:
    chrom = path.parent.name
    ancestry_dir = path.parent.parent
    if genome is None:
        return _block_alleles(table, chrom, indel_reference_table(ancestry_dir))
    with (
        open_panel_indel_reference(ancestry_dir)
        if indel_reference is None else nullcontext(indel_reference)
    ) as reference:
        return cpra_block_alleles(table, chrom, reference, genome)


def _cpra_alt_eaf(table: _BlockTable, flipped: np.ndarray) -> np.ndarray:
    # Binary subtraction near 1 can round a rare ALT differently from the
    # same ALT written directly in another block. Complement the input text first.
    eaf = np.where(flipped, 1.0 - table.eaf, table.eaf)
    rows = np.flatnonzero(flipped & np.isfinite(table.eaf) & (table.eaf != 0))
    # Leave room for the leading fractional places of a binary64-sized correction
    # when the TSV spells the frequency in scientific notation.
    precision = max(28, max(map(len, table.eaf_text), default=0) + 17)
    with localcontext(Context(prec=precision)):
        one = Decimal(1)
        for row in rows:
            eaf[row] = float(one - Decimal(table.eaf_text[row]))
    return eaf


def _one_ploidy_zone(tsv_path: Path, chrom: str, start_bp: int, end_bp: int) -> None:
    """Refuse a block whose extent crosses a pseudoautosomal boundary (ADR 0109): the SE model
    (`completion.impute.scalar_n_se`) scales by 2·EAF·(1 − EAF), a factor that cancels inside a
    block only when every variant in it has one ploidy model."""
    try:
        name = normalise_chromosome(chrom)
    except VariantNormalisationError:
        return  # not a chromosome label: the block's ALIDs already name nothing it could hold
    if name not in NON_AUTOSOMES:
        return
    try:
        span_zone(name, start_bp, end_bp)
    except PloidyError as refused:
        raise PloidyError(f"panel block {tsv_path}: {refused}") from refused


def blocks_over_variants(
    ld_dir: str | Path,
    ancestry: str,
    analyses_by_alid: Mapping[str, Sequence[int]],
    chromosomes: Iterable[str],
    *,
    min_observed: int | None = None,
) -> dict[int, list[LDBlock]]:
    """Per Analysis, the LD blocks it already holds enough observations in.

    The block-enumeration path for an Analysis with no Trait position to scan a
    cis window around -- a Store Family with no single encoding gene per
    Analysis has no `trait_chr`/`trait_bp` by design, and completion was a
    silent no-op for every one of them (issue #102). Where the cis path asks
    "which blocks are near this Analysis's gene", this asks "which blocks does
    this Analysis already have enough of a region in to impute from".

    `analyses_by_alid` maps a canonical ALID to the Analyses observing it, so
    the count is over **the Analysis's observations at the block's own panel
    SNPs** -- the same set `completion.block.run_block` counts when it decides
    whether it can fit. Counting positions inside the block's base-pair extent
    instead would include off-panel variants and enumerate blocks that then
    impute nothing.

    `min_observed` defaults to `impute.min_observed_points()`: below it,
    `poly_rescale` returns NaN and imputation is rejected, so enumerating the
    block would add its panel variants to the axis as missing rows and fill
    none of them. Spec §17's "do not expand singleton suggestive associations"
    falls out of the same threshold.

    Blocks are read one chromosome at a time and only the selected ones are
    retained: a whole panel's blocks carry every SNP id and EAF they hold, and
    the Store Families this path exists for span the genome.
    """
    if min_observed is None:
        min_observed = min_observed_points()
    per_analysis: dict[int, list[LDBlock]] = defaultdict(list)
    if not analyses_by_alid:
        return {}
    for chrom in chromosomes:
        for block in list_all_blocks(ld_dir, ancestry, chrom):
            observed: Counter[int] = Counter()
            for alid in block.alids:
                if alid is None:
                    continue
                for analysis_index in analyses_by_alid.get(alid, ()):
                    observed[analysis_index] += 1
            for analysis_index, n_observed in observed.items():
                if n_observed >= min_observed:
                    per_analysis[analysis_index].append(block)
    return dict(per_analysis)


@dataclass(frozen=True)
class SharedEndpoint:
    """The position a block ends at and the next block starts at, and the
    variants both blocks hold there, which the next block owns."""

    following: str
    alids: frozenset[str]


def shared_endpoints(blocks: Iterable[LDBlock]) -> dict[str, SharedEndpoint]:
    """Each block's end that one other block starts at, keyed by the ending block.

    Blocks are half-open, ``[start, end)``: a variant at a position one block
    ends at and the next starts at belongs to the block that starts there, and
    only that block fills it; it stays in both blocks' LD context (ADR 0072).
    A block no other block follows, such as a chromosome's last, keeps its end.
    The panels completion reads put a shared endpoint in both blocks, since
    they were cut with an inclusive end. A variant two blocks hold anywhere
    else is no endpoint of theirs, and a completion resolves its two fills by
    the duplicate rule (D5).

    A block's extent is the span of its variants' positions, so an endpoint is
    a position both blocks hold a variant at.
    """
    by_chromosome: dict[str, list[LDBlock]] = defaultdict(list)
    for block in blocks:
        by_chromosome[block.chrom].append(block)
    shared: dict[str, SharedEndpoint] = {}
    for chromosome_blocks in by_chromosome.values():
        shared.update(_chromosome_endpoints(chromosome_blocks))
    return shared


def ceded_at_end(blocks: Iterable[LDBlock]) -> dict[str, frozenset[str]]:
    """Per block, the variants at its end the next block owns, for a completion
    that completes every Analysis against every block (`shared_endpoints`)."""
    return {block_id: end.alids for block_id, end in shared_endpoints(blocks).items()}


def _chromosome_endpoints(blocks: list[LDBlock]) -> dict[str, SharedEndpoint]:
    starting: dict[int, list[LDBlock]] = defaultdict(list)
    for block in blocks:
        starting[block.start_bp].append(block)
    shared: dict[str, SharedEndpoint] = {}
    for block in blocks:
        following = [b for b in starting.get(block.end_bp, ()) if b.block_id != block.block_id]
        if len(following) != 1:
            continue
        (successor,) = following
        alids = _alids_at(block, block.end_bp) & _alids_at(successor, successor.start_bp)
        if alids:
            shared[block.block_id] = SharedEndpoint(successor.block_id, frozenset(alids))
    return shared


def _alids_at(block: LDBlock, position: int) -> set[str]:
    """The canonical ALIDs a block holds at one position."""
    return {
        alid
        for snp, alid in zip(block.snp_ids, block.alids, strict=True)
        if snp_position(snp) == position and alid is not None
    }


#: The most threads that hash a panel's files at once. Hashing releases the GIL,
#: and a daemon thread blocked on an unreadable file never holds the process open.
_HASH_WORKERS = 16


def _hash_from(
    paths: Sequence[Path], pending: queue.SimpleQueue[int], digests: list[str | None],
    errors: list[Exception],
) -> None:
    """One hashing thread: `_sha256` of each path whose index it takes from ``pending``."""
    while not errors:
        try:
            index = pending.get_nowait()
            digests[index] = _sha256(paths[index])
        except queue.Empty:
            return
        except Exception as exc:
            errors.append(exc)


def _sha256_each(paths: Sequence[Path]) -> list[str]:
    """`_sha256` of every path, up to `_HASH_WORKERS` at a time. A file that cannot
    be read raises its error, whatever kind; one that never returns (a FIFO) leaves the caller
    interruptible."""
    digests: list[str | None] = [None] * len(paths)
    pending: queue.SimpleQueue[int] = queue.SimpleQueue()
    for index in range(len(paths)):
        pending.put(index)
    errors: list[Exception] = []
    threads = [
        threading.Thread(
            target=copy_context().run, args=(_hash_from, paths, pending, digests, errors),
            daemon=True,
        )
        for _ in range(min(_HASH_WORKERS, len(paths)))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        while thread.is_alive():
            thread.join(0.5)
    if errors:
        _raise_hash_error(errors)
    return [_hashed(digest) for digest in digests]


def _raise_hash_error(errors: list[Exception]) -> None:
    if bound_panel_version() is not None:
        # Another in-flight hash may have confirmed replacement after the first error.
        for error in errors:
            if isinstance(error, PanelInputChanged):
                raise error
    raise errors[0]


def _hashed(digest: str | None) -> str:
    if digest is None:
        raise RuntimeError("a panel file was not hashed: no digest is better than a wrong one")
    return digest


def panel_digest(
    ld_dir: str | Path, ancestry: str, genome: GenomeIdentity | None = None
) -> str:
    """The sha256 of the panel completion reads: for each of `panel_input_files`, in
    that order, the line ``<path under ld_dir/ancestry>\\n<size>\\n<sha256 of the file>\\n``.
    The whole of every input is hashed (spec §12.1), so one changed byte changes it. Computed by
    the one gate (`open_cpra_panel`) only, so a CPRA-native panel is checked against ``genome``
    and its manifest before any of its files is hashed."""
    return open_cpra_panel(ld_dir, ancestry, genome).digest


def _digest_of(
    root: Path, files: Sequence[Path], digests: Sequence[str],
    sizes: Mapping[Path, int] | None = None,
) -> str:
    """`panel_digest` of `files` under `root`, given each one's SHA-256, and the size of any
    the caller read whole (a manifest, of the bytes it parsed)."""
    def size_of(path: Path) -> int:
        size = (sizes or {}).get(path)
        return panel_input_size(path) if size is None else size

    return files_sha256(
        (path.relative_to(root).as_posix(), size_of(path), digest)
        for path, digest in zip(files, digests, strict=True)
    )


@dataclass(frozen=True)
class PanelSource:
    """The LD panel a completion is asked to read: its root as the caller gave it, the
    ancestry whose blocks it reads, and the name the caller gives the panel, if any."""

    path: str | Path
    ancestry: str = "EUR"
    name: str | None = None

    def __post_init__(self) -> None:
        if self.name is not None and not self.name.strip():
            raise ValueError("ld_panel_id is empty: name the panel or leave it unset")


@dataclass(frozen=True)
class PanelIdentity:
    """Which LD panel a completion read: the path as the caller gave it, the digest
    of its inputs, its ancestry directory, the name the caller gave it, if any, and, for a
    CPRA-native panel, its lineage (ADR 0114 §5) as the one gate verified it."""

    path: str
    digest: str
    ancestry_dir: str
    given_id: str | None
    lineage: Mapping[str, Any] = field(default_factory=dict)
    #: The inventory the gate verified, which the completion loads its blocks with
    #: (`load_block`); None for an identity read back from a checkpoint.
    opened: OpenedPanel | None = field(default=None, compare=False, repr=False)

    @classmethod
    def read(
        cls, source: PanelSource, *, genome: ReferenceSequence | None,
        read_from: str | Path | None = None, gated: OpenedPanel | None = None,
    ) -> PanelIdentity:
        """The panel ``source`` names, read from ``read_from`` where that is the resolved
        path of the same directory (a resumed run's), through the one gate (`open_cpra_panel`),
        which checks it before it hashes any file and computes its digest; or, where a caller
        has gated it already (``gated``, a Hybrid Increment's preflight), that inventory, never
        a second read of a path that may since name another panel. The caller has checked it has
        chromosomes (`check_panel_has_chromosomes`)."""
        opened = gated or open_cpra_panel(read_from or source.path, source.ancestry, genome)
        if opened.ancestry != source.ancestry:
            raise CpraPanelError(
                f"{opened.root} was gated as {opened.ancestry!r}'s panel, and this completion "
                f"reads {source.ancestry!r}'s"
            )
        named = str(Path(source.path) / source.ancestry)
        return cls(str(source.path), opened.digest, named, source.name, opened.lineage, opened)

    @property
    def panel_id(self) -> str:
        """The caller's name, else ``sha256:`` and the digest's first 16 digits."""
        return self.given_id or f"sha256:{self.digest[:16]}"


class LdPanelNotFoundError(Exception):
    """``ld_dir``/``ancestry`` has no chromosome directories to read blocks from."""


def check_panel_has_chromosomes(ld_dir: str | Path, ancestry: str) -> None:
    """Raise if the panel has no chromosome directory for *ancestry*.

    `list_all_blocks` treats a missing `ld_dir/{ancestry}/{chr}`
    as "no blocks here" and returns `[]` -- correct when scanning one
    chromosome a real panel simply has nothing on, wrong when `ld_dir` or
    `ancestry` is misconfigured: every chromosome then reports the same empty
    result, and completion runs to a successful finish with the "0 imputed"
    line reading like a genuine finding rather than a broken path. That is the
    same completes-and-contains-nothing shape ADR 0039 closed for ancestry
    mismatches and gene-target-less Store Families, reached here by a
    different route -- called once, up front, so it fails before the
    LD-block scan rather than after it.
    """
    ancestry_dir = Path(ld_dir) / ancestry
    if not list_chromosomes(ld_dir, ancestry):
        hint = ""
        if Path(ld_dir).name == ancestry:
            hint = (
                f" ld_dir={str(ld_dir)!r} already ends in the ancestry directory -- "
                "ld_dir must be the panel *root* (blocks live at "
                "ld_dir/{ancestry}/{chr}/...), not the ancestry directory itself."
            )
        raise LdPanelNotFoundError(
            f"No chromosome directories under {ancestry_dir} (ld_dir={str(ld_dir)!r}, "
            f"ancestry={ancestry!r}) -- completion would scan every chromosome, find "
            "no blocks anywhere, and finish reporting 0 imputed as if that were a "
            f"genuine result.{hint}"
        )


def list_all_blocks(
    ld_dir: str | Path, ancestry: str, chrom: str, *, genome: ReferenceSequence | None = None,
    panel: OpenedPanel | None = None,
) -> list[LDBlock]:
    """Return every LD block for one chromosome, genome-wide (no region filter), keyed by CPRA
    against `genome` when one is given, a CPRA-native block from the inventory the gate verified
    (``panel``; `load_block`).

    Used for `gwas`-coverage Dense completion, where the block set is the
    reference panel's entire block list rather than a per-analysis cis window.
    """
    native = panel is not None and panel.provenance is not None
    panel_dir = Path(ld_dir) / ancestry / chrom
    if not native and bound_panel_version() is None and not panel_dir.is_dir():
        return []

    blocks: list[LDBlock] = []
    for tsv_path in panel_tables(ld_dir, ancestry, chrom, panel):
        block = load_block(tsv_path, genome=genome, panel=panel)
        if block is not None:
            blocks.append(block)
    return blocks


def panel_tables(
    ld_dir: str | Path, ancestry: str, chrom: str, panel: OpenedPanel | None
) -> list[Path]:
    """The block tables of one chromosome, sorted. A CPRA-native panel's are the blocks the
    manifest the gate verified declares (``panel``), under the root it resolved, never what the
    live directory holds now, so a block lost since is refused when it loads, never skipped; and
    they are given only for the ancestry and panel root the gate opened. A panel keyed on read's
    are its directory's (`chromosome_tables`)."""
    if panel is None or panel.provenance is None:
        return chromosome_tables(ld_dir, ancestry, chrom)
    return sorted(
        panel.root / f"{name}.tsv" for name in _declared_blocks(ld_dir, ancestry, panel)
        if name.split("/", 1)[0] == chrom
    )


def panel_chromosomes(ld_dir: str | Path, ancestry: str, panel: OpenedPanel | None) -> list[str]:
    """The chromosomes a completion reads blocks of, in `list_chromosomes`' order: a
    CPRA-native panel's are those of the blocks the manifest the gate verified declares
    (``panel``), so a chromosome directory lost since is refused when its blocks load, never
    passed over; a panel keyed on read's are its directory's."""
    if panel is None or panel.provenance is None:
        return list_chromosomes(ld_dir, ancestry)
    return sorted(
        {name.split("/", 1)[0] for name in _declared_blocks(ld_dir, ancestry, panel)},
        key=lambda c: (len(c), c),
    )


def _declared_blocks(ld_dir: str | Path, ancestry: str, panel: OpenedPanel) -> Iterable[str]:
    """The blocks ``panel``'s manifest declares, under the root the gate resolved, never
    resolved again: a name a link gave the root, retargeted since, still lists the inventory the
    gate verified. They are given only for the ancestry the gate opened: asked for as another's,
    their LD is another population's."""
    assert panel.provenance is not None
    _require_ancestry(Path(ld_dir) / ancestry, ancestry, panel)
    return panel.provenance["blocks"]


def _require_ancestry(named: Path, ancestry: str, panel: OpenedPanel) -> None:
    if ancestry != panel.ancestry:
        raise CpraPanelError(
            f"{named} is asked for as {ancestry!r}'s panel, with the inventory the gate verified "
            f"for {panel.ancestry!r}'s at {panel.root}: its LD is another panel's, so it is "
            "refused"
        )


class _NpzIOError(Exception):
    """Carry a file I/O error past zipfile's OSError-to-BadZipFile conversion."""

    def __init__(self, error: OSError) -> None:
        super().__init__(str(error))
        self.error = error


@contextmanager
def _preserve_npz_io(*, short_seek: bool = False) -> Iterator[None]:
    try:
        yield
    except OSError as exc:
        if short_seek and exc.errno == EINVAL:
            # ZIP probes for its end record even in a file shorter than the record.
            raise
        raise _NpzIOError(exc) from exc


class _GuardedNpzReader:
    def __init__(self, handle: BinaryIO, size: int) -> None:
        self._handle = handle
        self._size = size
        self.seekable = handle.seekable

    def read(self, size: int = -1) -> bytes:
        with _preserve_npz_io():
            return self._handle.read(size)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET and offset < 0:
            # A malformed directory can point to a member before the archive starts.
            raise BadZipFile(f"Negative ZIP member offset {offset}")
        with _preserve_npz_io(short_seek=whence == os.SEEK_END and offset < -self._size):
            return self._handle.seek(offset, whence)

    def tell(self) -> int:
        with _preserve_npz_io():
            return self._handle.tell()


def eigendecomposition_sha256(block: LDBlock) -> str | None:
    """The SHA-256 of the block's stored eigendecomposition: for a CPRA-native block, the one
    its manifest records, which its read is hashed against (`_declared_archive`); otherwise the
    file read as bound (`panel_file_opener`). None for a block that stores none."""
    if (declared := _declared_archive(block)) is not None:
        return declared["sha256"]
    path = block.ldeig_npz_path
    return None if path is None else _sha256(path)


class PanelSampleCountMissing(ValueError):
    """A block the r2_pred score needs has no usable sample count in its panel's manifest."""


#: Fewest samples a block's shrinkage, ``2 / sqrt(n)``, leaves a score for: at four or
#: fewer it is 1 or more, and every target's score would be 0 or less.
_MIN_PANEL_N = 5


@dataclass(frozen=True)
class PanelSampleCounts:
    """Each block's panel sample count, from the record its panel's kind keeps: per block,
    because X, Y and MT blocks differ (epic #556, ruling (b)). Read once, when the gated
    panel is planned for (`of_panel`):

    - a CPRA-native panel's manifest (`PROVENANCE_FILE`), ``blocks[<block id>].n``, from the
      provenance the gate verified (`OpenedPanel`), never read again;
    - a panel keyed on read's ``<block>.provenance.json``, ``n_individuals``
      (`block_provenance_path`), each an input the completion binds and its digest hashes.

    Never assumed: a block whose count is absent, or is not an integer of at least five, is
    refused by name when asked for (`of`), and only then.
    """

    #: Where a block with no entry in ``counts`` was looked for.
    where: str
    #: Each block's recorded count, and where it was read.
    counts: Mapping[str, tuple[object, str]]

    @classmethod
    def of_panel(cls, panel: OpenedPanel | None) -> PanelSampleCounts:
        """The counts the gated ``panel`` records, in its manifest or beside its blocks."""
        if panel is None:
            return cls("no gated panel records it", {})
        if panel.provenance is None:
            return cls(
                f"the panel at {panel.root} is keyed on read, and holds no table of it",
                _block_provenance_counts(panel.root),
            )
        manifest = panel.root / PROVENANCE_FILE
        return cls(f"{manifest} does not record it", {
            block_id: (n, f"{manifest} gives it n = {n!r}")
            for block_id, n in ((b, r.get("n")) for b, r in panel.provenance["blocks"].items())
        })

    def of(self, block_id: str) -> int:
        """The block's sample count; refused when its record gives it none it can use."""
        n, where = self.counts.get(block_id, (None, self.where))
        if type(n) is not int or n < _MIN_PANEL_N:
            raise PanelSampleCountMissing(
                f"LD block {block_id} has no panel sample count: {where}. The r2_pred score "
                f"shrinks by 2/sqrt(n) of the block's own samples (at least {_MIN_PANEL_N}), "
                "never an assumed n"
            )
        return n


def _block_provenance_counts(root: Path) -> dict[str, tuple[object, str]]:
    """Each block table of the panel keyed on read at ``root``: the ``n_individuals`` its
    provenance records, and where that was read. Read through the bound inputs, so a record
    the completion's inventory does not hold is never read."""
    counts: dict[str, tuple[object, str]] = {}
    for table in panel_input_files(root.parent, root.name, cpra=True):
        if table.suffix == ".tsv":
            path = block_provenance_path(table)
            counts[f"{table.parent.name}/{table.stem}"] = (
                _recorded_individuals(path) if panel_input_exists(path)
                else (None, f"the panel at {root} is keyed on read, and {path} does not exist")
            )
    return counts


def _recorded_individuals(path: Path) -> tuple[object, str]:
    with panel_input_io(path), open(path, "rb", opener=panel_file_opener) as handle:
        data = handle.read()
    try:
        record = json.loads(data)
    except ValueError as exc:
        return None, f"{path} is not JSON ({exc})"
    n = record.get("n_individuals") if isinstance(record, dict) else None
    return n, f"{path} gives it n_individuals = {n!r}"


def _read_ld_npz(
    path: Path, declared: FileRecord | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """A block archive's eigenvalues and eigenvectors (`_from_npz`)."""

    def read(data: NpzFile) -> tuple[np.ndarray, np.ndarray]:
        values: np.ndarray = data["values"].astype(np.float64)
        vectors: np.ndarray = data["vectors"].astype(np.float64)
        return values, vectors

    return _from_npz(path, read, declared)


def load_ld_eigenvectors(
    block: LDBlock,
    thresh: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Load (eigenvalues, eigenvectors) for a block, truncated to *thresh* variance.

    Reads the stored eigendecomposition; falls back to deriving one from the LD
    matrix only when no decomposition is present or it cannot be read.

    A panel stores a finite number of eigenvectors. When that number is too small
    to reach *thresh*, this returns what is stored and warns — proceeding silently
    would mean imputing against less variance than the caller asked for, with the
    shortfall visible only as degraded results (spec §13.1).
    """
    if (path := block.ldeig_npz_path) is not None:
        try:
            vals, vecs = _read_ld_npz(path, _declared_archive(block))
            if block.declared is not None:
                _require_declared_eigensystem(block, vals, vecs, thresh)
            cumvar = cumulative_variance(vals)
            k_wanted = components_for(vals, thresh)
            k = min(k_wanted, vecs.shape[1])
            if k_wanted > vecs.shape[1]:
                _under_resolved(block, vecs.shape[1], k_wanted, thresh,
                                float(cumvar[k - 1]) if k else 0.0)
            return vals[:k], vecs[:, :k]
        except (PanelInputChanged, PanelInputUnavailable, CpraPanelError):
            raise
        except Exception as exc:  # noqa: BLE001
            if block.indel_reference == CPRA_NATIVE:
                # A CPRA-native block has no matrix to fall back on, and is refused, never
                # skipped (ADR 0114 §2).
                raise CpraPanelError(f"{path}: its eigenvectors cannot be read: {exc}") from exc
            log.warning(
                "Could not load %s: %s — falling back to LD matrix",
                path, exc,
            )

    return _load_from_ld_matrix(block, thresh)


def _under_resolved(
    block: LDBlock, stored: int, wanted: int, thresh: float, held: float
) -> None:
    """Warn that ``block`` stores ``stored`` of the ``wanted`` eigenvectors ``thresh`` needs,
    so holds only ``held`` of its variance."""
    log.warning(
        "Block %s stores %d eigenvectors but %d are needed for %.3f "
        "variance; using %.4f — panel is under-resolved for this "
        "truncation",
        block.block_id, stored, wanted, thresh, held,
    )


def _declared_archive(block: LDBlock) -> FileRecord | None:
    """The manifest's record of a CPRA-native block's archive, which its read is hashed
    against; None for a block keyed on read."""
    if block.declared is None:
        return None
    record, _stored_variance = block.declared
    return record["files"][f"{block.block_id}.ldeig.npz"]


def _require_declared_eigensystem(
    block: LDBlock, values: np.ndarray, vectors: np.ndarray, thresh: float
) -> None:
    """Refuse a CPRA-native block whose eigensystem, as read, is not the one its manifest
    declares (`block_contract_problem`), or holds fewer components than ``thresh`` needs: it has
    no matrix to derive more from, so a completion would impute with less variance than asked
    (spec §13.1)."""
    assert block.declared is not None
    record, stored_variance = block.declared
    problem = block_contract_problem(
        record, stored_variance, rows=block.n_ld_snps, sidecar_names_rows=True,
        values=values, vectors_shape=vectors.shape,
    )
    if problem is None and components_for(values, thresh) > vectors.shape[1]:
        problem = (
            f"stores {vectors.shape[1]} components, and {components_for(values, thresh)} are "
            f"needed for the truncation {thresh} asked for"
        )
    if problem is not None:
        raise CpraPanelError(f"{block.ldeig_npz_path}: block {block.block_id} {problem}")


def _load_from_ld_matrix(block: LDBlock, thresh: float) -> tuple[np.ndarray, np.ndarray]:
    if block.ld_path is None:
        raise RuntimeError(
            f"Block {block.block_id} has neither a readable eigendecomposition nor "
            f"an LD matrix to derive one from"
        )
    try:
        with (
            panel_input_io(block.ld_path),
            open(block.ld_path, "rb", opener=panel_file_opener) as handle,
        ):
            full = _read_ld_matrix(handle, gzipped=block.ld_path.suffix == ".gz")
    except (PanelInputChanged, PanelInputUnavailable):
        raise
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Cannot load LD matrix {block.ld_path}: {exc}") from exc
    return ld_pca(full, thresh)


def _read_ld_matrix(handle: BinaryIO, *, gzipped: bool) -> np.ndarray:
    """A block's LD matrix, each cell parsed as Python's `float` parses it (#579).

    `read_csv` with `float_precision="round_trip"` defines the read, under every pandas: the
    default parser before pandas 3.1 is off by up to thousands of ULP, enough to change how
    many components a block keeps. Before 3.1, though, "round_trip" parses at half the speed
    of that default, so there `np.loadtxt`, which is exact and faster, reads a well-formed
    matrix first (`_loadtxt_matrix`); from 3.1 `read_csv` is the faster exact read and reads
    every matrix. Anything `np.loadtxt` would not read as `read_csv` does -- an empty file, a
    blank or `NA` cell, a ragged row, a non-numeric cell, a non-finite value, a `-0` that an
    integer column reads as `0` -- is read by `read_csv`, which gives the matrix or the error
    it always gave.
    """
    import pandas as pd

    if _loadtxt_reads_faster(pd.__version__):
        full = _loadtxt_matrix(handle, gzipped=gzipped)
        if full is not None:
            return full
        handle.seek(0)
    matrix: np.ndarray = pd.read_csv(
        handle, header=None, delimiter="\t", compression="gzip" if gzipped else None,
        float_precision="round_trip",
    ).values.astype(np.float64)
    return matrix


def _loadtxt_reads_faster(pandas_version: str) -> bool:
    """Whether `np.loadtxt` reads a matrix faster than `read_csv`'s exact parser: before
    pandas 3.1 (on a real 3,525-square UKB block, 1.6 s against 3.3 s; from 3.1, 1.8 s
    against 1.4 s)."""
    major, minor = (int(part) for part in re.findall(r"\d+", pandas_version)[:2])
    return (major, minor) < (3, 1)


def _loadtxt_matrix(handle: BinaryIO, *, gzipped: bool) -> np.ndarray | None:
    """`_read_ld_matrix`'s fast read, or None for a file it does not read as `read_csv`
    would."""
    stream = GzipFile(fileobj=handle, mode="rb") if gzipped else handle
    text = TextIOWrapper(stream, encoding="ascii")
    try:
        if not text.readline().strip():
            return None
        text.seek(0)
        full: np.ndarray = np.loadtxt(
            text, delimiter="\t", comments=None, dtype=np.float64, ndmin=2
        )
    except ValueError:  # a cell, row or byte `loadtxt` refuses; UnicodeDecodeError too
        return None
    finally:
        text.detach()
    if not np.isfinite(full).all() or bool((full == 0.0)[np.signbit(full)].any()):
        return None
    return full
