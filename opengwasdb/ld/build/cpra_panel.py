"""Generate a CPRA-native completion panel from a CPRA source (#535, ADR 0114; spec §13.3).

For each block, the generator reads the source's rows in the block, drops those below the panel's
MAC floor, and takes the block's eigensystem from a singular value decomposition of its
standardised, PC-adjusted ALT dosages, X (n samples x m rows, `XᵀX / n` the block's r): no r is
rounded, none is masked, and the rank is at most n. It stores every eigenvalue and the
eigenvectors that hold `STORED_VARIANCE` of their mass (`impute.components_for`, the one owner of
that search). It checks no allele: a source is CPRA-keyed and signed for ALT on its Byte Genome,
so its rows are written as they are read.

A source is anything that meets `LdSource`. `GenotypeStoreSource` reads a one-Store Genotype
Store of format 0.3.0 or later (#538) through ogquery's public reader (`GenotypeReader.variants`,
`chromosome_samples`, `dosages`, `chromosome_iids` and `adjusted_dosages`), so a block is read on
its chromosome's own sample mask with the store's own adjustment, and a row's minor allele count
is counted from its decoded calls as the build's own filter counted it (`alleles.counts`). An LD
Store source, and a panel whose blocks come from several sources, are #539's; the provenance
already records each block's source.

A panel is built into a staged group (`store.open.staged_named_group`): a directory of this
invocation's own, published whole under the parent's lock, so two builds never share one.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from ogquery.alid_sidecar import encode_alids
from ogquery.ld.format import InputError
from ogquery.ld.genotypes.layout import MASKED_SINCE, READABLE
from ogquery.ld.store.tables import CpraVariants

from opengwasdb.completion.impute import components_for
from opengwasdb.completion.ld_panel import open_cpra_panel_at
from opengwasdb.ld.build import alleles
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.ld.format.provenance import provenance_sha256
from opengwasdb.store.open import DestinationExistsError, staged_named_group
from opengwasdb.variants.ploidy import HAPLOID_ZONES, Zone, span_zone


@dataclass(frozen=True)
class BlockSpan:
    """One block to generate: a canonical chromosome and its extent, both ends inclusive."""

    chrom: str
    start: int
    end: int

    @property
    def name(self) -> str:
        return f"{self.chrom}/{self.start}-{self.end}"


@dataclass(frozen=True)
class SourceRows:
    """A source's rows in one block, in its own row handles: their CPRAs, positions, REF, ALT,
    ALT frequencies and minor allele counts over its called copies; the MAC floor the source
    itself applied there; and n, the samples the block's chromosome is read from."""

    rows: npt.NDArray[np.int64]
    cpra: npt.NDArray[np.str_]
    position: npt.NDArray[np.int64]
    ref: npt.NDArray[np.str_]
    alt: npt.NDArray[np.str_]
    alt_frequency: npt.NDArray[np.float64]
    mac: npt.NDArray[np.float64]
    source_floor: int
    n: int


class LdSource(Protocol):
    """What the generator reads of a source: its record, its genome, a block's rows, and their
    standardised ALT dosages X (n x m, `XᵀX / n` their r)."""

    @property
    def record(self) -> fmt.SourceRecord: ...
    @property
    def sequence_digest(self) -> str: ...
    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows: ...
    def adjusted(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]: ...


class GenotypeStoreSource:
    """A one-Store Genotype Store (format 0.3.0 or later, #538), read through `GenotypeReader`."""

    KIND = "genotype_store"

    def __init__(self, reader: Any, location: Path) -> None:
        self._reader = reader
        self._location = location
        provenance = reader.provenance
        self._provenance = provenance
        version = provenance.get("format_version")
        if version not in READABLE or READABLE.index(version) < READABLE.index(MASKED_SINCE):
            raise InputError(
                f"{location} is a Genotype Store of format {version!r}: a CPRA-native panel is "
                f"generated from a one-Store Genotype Store of format {MASKED_SINCE} or later "
                "(#538), keyed by CPRA and signed for ALT, each chromosome read from its own "
                "sample mask; rebuild it"
            )
        form = reader.cpra_normal_form
        if form.sequence is None or form.signed_for != "alt":
            raise InputError(f"{location}: its rows are not keyed by CPRA and signed for ALT")
        self._digest = form.sequence.digest
        self._sexes: dict[str, alleles.Sexes] = {}

    @classmethod
    @contextmanager
    def open(cls, location: str | os.PathLike[str]) -> Iterator[GenotypeStoreSource]:
        from ogquery.ld.genotypes.reader import GenotypeReader

        reader = GenotypeReader.open(location)
        try:
            yield cls(reader, Path(location))
        finally:
            reader.close()

    @property
    def record(self) -> fmt.SourceRecord:
        """The store's kind, its panel id, its provenance's canonical SHA-256 (ADR 0106 §4,
        `provenance_sha256`, which every array's and input's own SHA-256 is part of), its path."""
        return {
            "kind": self.KIND,
            "id": str(self._provenance["panel"]["id"]),
            "digest": provenance_sha256(self._provenance),
            "location": str(self._location),
        }

    @property
    def sequence_digest(self) -> str:
        return str(self._digest)

    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows:
        """The store's rows in `span`, in its own order (a 0.4.0 Variant Table's: position, REF,
        ALT), each with its minor allele count over its decoded calls."""
        rows = self._reader.rows_in(span.chrom, span.start, span.end)
        found = self._reader.variants(rows)
        if not isinstance(found, CpraVariants):
            raise InputError(f"{self._location}: its variant table is not keyed by CPRA")
        held = self._reader.chromosome_samples(span.chrom)
        filters = self._provenance["variant_filters"]
        cpra = np.asarray(found.cpra, dtype=np.str_)
        return SourceRows(
            rows=rows,
            cpra=cpra,
            position=np.asarray(found.position, dtype=np.int64),
            ref=np.asarray(found.ref, dtype=np.str_),
            alt=np.asarray(found.alt, dtype=np.str_),
            alt_frequency=np.asarray(found.alt_frequency, dtype=np.float64),
            mac=self._mac(rows, cpra, zone, span),
            source_floor=int(filters["ploidy"]["mac_min_haploid"] if zone in HAPLOID_ZONES
                             else filters["mac_min"]),
            n=int(held.n),
        )

    def _mac(
        self, rows: npt.NDArray[np.int64], cpra: npt.NDArray[np.str_], zone: Zone, span: BlockSpan
    ) -> npt.NDArray[np.float64]:
        """Each row's minor allele count as the build's own MAC filter counted it
        (`build.variant_set`): `alleles.counts` over the row's decoded calls on its chromosome's
        samples, a one-copy sample's call counted once, with no frequency rounded to a count."""
        if not len(rows):
            return np.zeros(0, dtype=np.float64)
        calls = self._reader.dosages(rows)
        zones = np.full(len(rows), zone, dtype=np.int8)
        alt, total = alleles.counts(
            zones, calls, self._sexes_of(span.chrom, zone), cpra.tolist(),
            f"{self._location}, block {span.name}",
        )
        mac: npt.NDArray[np.float64] = np.minimum(alt, total - alt)
        return mac

    def _sexes_of(self, chrom: str, zone: Zone) -> alleles.Sexes:
        """The sexes of the samples `chrom` is read from, in its calls' order: the SEX every
        fileset's psam gives each sample, as the build reads them (`passes.plan`), selected to
        the IIDs of its chromosome's mask (`alleles.sexes`), each needed outside X's PARs, where
        a male holds one copy."""
        if chrom not in self._sexes:
            psams = [
                self._location / str(fileset["psam"]["path"])
                for fileset in self._provenance["filesets"]
            ]
            panel = str(self._provenance["panel"]["id"])
            self._sexes[chrom] = alleles.sexes(psams, self._reader.chromosome_iids(chrom), panel)
        sexes = self._sexes[chrom]
        if zone is Zone.X_HEMIZYGOUS:
            alleles.require_known(sexes, chrom, str(self._location))
        return sexes

    def adjusted(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        with self._reader.request():
            values: npt.NDArray[np.float64] = self._reader.adjusted_dosages(rows)
        return values


@dataclass(frozen=True)
class GeneratedPanel:
    """What a generation wrote: its provenance and the panel's #327 digest."""

    provenance: fmt.PanelProvenance
    digest: str


@dataclass(frozen=True)
class _SourceGenome:
    """The Byte Genome a source records, by its sequence digest: the genome a panel just
    generated from it is opened through the gate on (`ld_panel.GenomeIdentity`)."""

    sequence_digest: str

    def digest(self) -> str:
        return self.sequence_digest


def read_blocks(path: Path, ancestry: str) -> list[BlockSpan]:
    """The blocks a regions file defines for `ancestry`: tab-separated `chr start end`, with an
    `ancestry` column where the file covers several (rows of other ancestries are skipped)."""
    lines = [line.split("\t") for line in path.read_text().splitlines() if line.strip()]
    header = [name.strip() for name in lines[0]]
    if header[:3] != ["chr", "start", "end"]:
        raise InputError(f"{path}: a regions file starts `chr start end`, not {header[:3]}")
    wanted = _of_ancestry(header, ancestry)
    return [_span(fields) for fields in lines[1:] if wanted(fields)]


def _of_ancestry(header: list[str], ancestry: str) -> Any:
    """Whether a regions row is `ancestry`'s: every row, where the file has no `ancestry`."""
    if "ancestry" not in header:
        return lambda fields: True
    at = header.index("ancestry")
    return lambda fields: fields[at].strip() == ancestry


def _span(fields: list[str]) -> BlockSpan:
    return BlockSpan(fields[0].strip().removeprefix("chr"), int(fields[1]), int(fields[2]))


def generate_panel(
    source: LdSource,
    blocks: Iterable[BlockSpan],
    root: Path,
    *,
    ancestry: str,
    stored_variance: float = fmt.STORED_VARIANCE,
) -> GeneratedPanel:
    """Write the panel for `ancestry` under `root` from `source`, one block per span, and return
    its provenance and digest. `root/ancestry` must not exist: it is built in a staged group of
    this invocation's own, opened through the one gate there, as `ancestry`'s panel
    (`open_cpra_panel_at`), and published whole only once the gate passes it, or not at all
    (`staged_named_group`). Its digest is the gate's: every path in it is under the root."""
    final = root / ancestry
    if final.exists():
        raise InputError(f"{final} exists: a panel is written once, never over another")
    root.mkdir(parents=True, exist_ok=True)
    genome = _SourceGenome(source.sequence_digest)
    try:
        with staged_named_group(final) as work:
            provenance = _write_panel(source, blocks, work, ancestry, stored_variance)
            gated = open_cpra_panel_at(work.resolve(), ancestry, genome)
    except DestinationExistsError as taken:
        raise InputError(f"{final} exists: a panel is written once, never over another") from taken
    return GeneratedPanel(provenance, gated.digest)


def _write_panel(
    source: LdSource, blocks: Iterable[BlockSpan], work: Path, ancestry: str,
    stored_variance: float,
) -> fmt.PanelProvenance:
    """Every block's files and the provenance that records them, under `work`."""
    records: dict[str, fmt.BlockRecord] = {}
    empty: list[str] = []
    for span in blocks:
        made = _generate_block(source, span, work, stored_variance)
        if made is None:
            empty.append(span.name)
        else:
            records[span.name] = made
    provenance = _provenance(source, ancestry, records, empty, stored_variance)
    (work / fmt.PROVENANCE_FILE).write_text(
        json.dumps({fmt.PROVENANCE_KEY: provenance}, indent=1, sort_keys=True) + "\n"
    )
    return provenance


def _generate_block(
    source: LdSource, span: BlockSpan, out: Path, stored_variance: float
) -> fmt.BlockRecord | None:
    zone = span_zone(span.chrom, span.start, span.end)
    found = source.block_rows(span, zone)
    floor = max(fmt.MAC_MIN_HAPLOID if zone in HAPLOID_ZONES else fmt.MAC_MIN, found.source_floor)
    keep = found.mac >= floor
    order = np.flatnonzero(keep)  # the source's own order: a 0.4.0 Variant Table's
    if not len(order):
        return None
    values, vectors, rank = eigensystem(source.adjusted(found.rows[order]))
    k = min(components_for(values, stored_variance), vectors.shape[1])
    files = write_block(
        out, span, found.cpra[order], found.position[order], found.alt_frequency[order],
        values, vectors[:, :k],
    )
    return {
        "source": 0,
        "n_variants": len(order),
        "n_dropped_mac": int((~keep).sum()),
        "n": found.n,
        "source_mac_floor": found.source_floor,
        "mac_floor": floor,
        "rank": rank,
        "components": int(k),
        "variance": float(values[:k].sum() / (values.sum() or 1.0)),
        "files": files,
    }


def eigensystem(
    adjusted: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
    """The eigensystem of a block's r = `XᵀX / n`, X its standardised dosages (n x m): every
    eigenvalue, descending (m of them, those past the rank exactly 0), the eigenvectors of the
    nonzero ones (m x min(n, m)), and the rank. From the SVD of X / sqrt(n), whose squared
    singular values are r's eigenvalues: no m x m matrix is formed, none of r is rounded."""
    n, m = adjusted.shape
    _, singular, vt = np.linalg.svd(adjusted / np.sqrt(n), full_matrices=False)
    tolerance = singular.max(initial=0.0) * max(n, m) * np.finfo(np.float64).eps
    rank = int((singular > tolerance).sum())
    values = np.zeros(m, dtype=np.float64)
    values[:rank] = singular[:rank] ** 2
    return values, vt[:rank].T, rank


def write_block(
    out: Path,
    span: BlockSpan,
    cpra: Sequence[str] | npt.NDArray[np.str_],
    position: npt.NDArray[np.int64],
    alt_frequency: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    vectors: npt.NDArray[np.float64],
) -> dict[str, fmt.FileRecord]:
    """One block's table and `.ldeig.npz` under `out/<chrom>/`, rows in the order given; and
    each file's record, its size and SHA-256, by its path under `out`."""
    keys = [str(key) for key in cpra]
    if vectors.shape[0] != len(keys) or len(values) != len(keys):
        raise ValueError(f"block {span.name}: {len(keys)} rows but LD for {vectors.shape[0]}")
    lines = ["\t".join(fmt.TABLE_COLUMNS)]
    lines += [
        f"{key}\t{int(pos)}\t{float(eaf)!r}"
        for key, pos, eaf in zip(keys, position.tolist(), alt_frequency.tolist(), strict=True)
    ]
    sidecar = encode_alids(keys)
    arrays: dict[str, Any] = {"values": values, "vectors": vectors}
    arrays.update(zip(
        fmt.SIDECAR_ARRAYS, (sidecar.utf8, sidecar.offsets, sidecar.keys, sidecar.order),
        strict=True,
    ))
    archive = io.BytesIO()
    np.savez(archive, **arrays)
    (out / span.chrom).mkdir(parents=True, exist_ok=True)
    contents = (("\n".join(lines) + "\n").encode(), archive.getvalue())
    files: dict[str, fmt.FileRecord] = {}
    for suffix, data in zip(fmt.BLOCK_FILES, contents, strict=True):
        name = f"{span.name}{suffix}"
        (out / name).write_bytes(data)
        files[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return files


def _provenance(
    source: LdSource,
    ancestry: str,
    blocks: dict[str, fmt.BlockRecord],
    empty: list[str],
    stored_variance: float,
) -> fmt.PanelProvenance:
    from opengwasdb.version import __version__

    return {
        "format": fmt.FORMAT,
        "format_version": fmt.VERSION,
        "ancestry": ancestry,
        "sequence_digest": source.sequence_digest,
        "sources": [source.record],
        "rules": {
            "mac_min": fmt.MAC_MIN,
            "mac_min_haploid": fmt.MAC_MIN_HAPLOID,
            "samples": "the source's own sample set, per chromosome: each block records its n",
            "stored_variance": stored_variance,
            "block_bounds": fmt.BLOCK_BOUNDS,
            "ld": fmt.LD_FROM,
        },
        "blocks": blocks,
        "empty_blocks": empty,
        "software": {"opengwasdb": __version__},
    }


__all__ = [
    "BlockSpan",
    "GeneratedPanel",
    "GenotypeStoreSource",
    "LdSource",
    "SourceRows",
    "generate_panel",
    "read_blocks",
    "write_block",
]
