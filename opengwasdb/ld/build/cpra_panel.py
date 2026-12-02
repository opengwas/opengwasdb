"""Generate a CPRA-native completion panel from a CPRA source (#535, ADR 0114; spec §13.3).

For each block, the generator reads the source's rows in the block, drops those below the panel's
MAC floor, and takes the block's eigensystem from a singular value decomposition of its
standardised, PC-adjusted ALT dosages, X (n samples x m rows, `XᵀX / n` the block's r): no r is
rounded, none is masked, and the rank is at most n. It stores every eigenvalue and the
eigenvectors that hold `STORED_VARIANCE` of their mass (`impute.components_for`, the one owner of
that search). It checks no allele: a source is CPRA-keyed and signed for ALT on its Byte Genome,
so its rows are written as they are read.

A source is anything that meets `LdSource`. `GenotypeStoreSource` reads a CPRA Genotype Store
through ogquery's public reader (`GenotypeReader.variants`, `chromosome_samples` and
`adjusted_dosages`), so a block is read on its chromosome's own sample mask with the store's own
adjustment. An LD Store source, and a panel whose blocks come from several sources, are #539's;
the provenance already records each block's source.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from ogquery.alid_sidecar import encode_alids
from ogquery.ld.format import InputError
from ogquery.ld.store.tables import CpraVariants

from opengwasdb.completion.impute import components_for
from opengwasdb.completion.ld_panel import PanelIdentity, PanelSource
from opengwasdb.ld.build import alleles
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.ld.format.provenance import provenance_sha256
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
    """A CPRA Genotype Store (format 0.2.0 or later), read through `GenotypeReader`."""

    KIND = "genotype_store"

    def __init__(self, reader: Any, location: Path) -> None:
        self._reader = reader
        self._location = location
        provenance = reader.provenance
        self._provenance = provenance
        form = reader.cpra_normal_form
        if form.sequence is None or form.signed_for != "alt":
            raise InputError(
                f"{location} is a Genotype Store of format {provenance.get('format_version')!r}, "
                "keyed by sorted spelling: a CPRA-native panel is generated from a CPRA store "
                "(Genotype Store 0.2.0 or later), whose rows are signed for ALT"
            )
        self._digest = form.sequence.digest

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
        rows = self._reader.rows_in(span.chrom, span.start, span.end)
        found = self._reader.variants(rows)
        if not isinstance(found, CpraVariants):
            raise InputError(f"{self._location}: its variant table is not keyed by CPRA")
        held = self._reader.chromosome_samples(span.chrom)
        filters = self._provenance["variant_filters"]
        frequency = np.asarray(found.alt_frequency, dtype=np.float64)
        return SourceRows(
            rows=rows,
            cpra=np.asarray(found.cpra, dtype=np.str_),
            position=np.asarray(found.position, dtype=np.int64),
            ref=np.asarray(found.ref, dtype=np.str_),
            alt=np.asarray(found.alt, dtype=np.str_),
            alt_frequency=frequency,
            mac=self._mac(frequency, zone, held, span),
            source_floor=int(filters["ploidy"]["mac_min_haploid"] if zone in HAPLOID_ZONES
                             else filters["mac_min"]),
            n=int(held.n),
        )

    def _mac(
        self, frequency: npt.NDArray[np.float64], zone: Zone, held: Any, span: BlockSpan
    ) -> npt.NDArray[np.float64]:
        """Each row's minor allele count, as the build's own MAC filter counts it: the store
        records ALT's frequency over the chromosome's called copies (its genotypes are complete,
        build-inputs §7), and `alleles.counts`, the owner of copies by zone, counts those copies
        over the n samples and sexes the reader records for the chromosome (opengwasdb#538)."""
        total = _copies(zone, held, f"{self._location}, block {span.name}")
        alt = np.rint(frequency * total)
        mac: npt.NDArray[np.float64] = np.minimum(alt, total - alt)
        return mac

    def adjusted(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        with self._reader.request():
            values: npt.NDArray[np.float64] = self._reader.adjusted_dosages(rows)
        return values


def _copies(zone: Zone, held: Any, where: str) -> float:
    """The allele copies `zone` holds over a chromosome's samples, from `alleles.counts` given
    every copy ALT: twice n where diploid, a male's non-PAR X once, one per sample on Y and MT."""
    n = int(held.n)
    hemizygous = zone is Zone.X_HEMIZYGOUS
    if hemizygous and (held.males is None or held.females is None):
        raise InputError(f"{where}: the store records no sexes for non-PAR X, so no copies")
    males = int(held.males) if hemizygous else 0
    if hemizygous and males + int(held.females) != n:
        raise InputError(f"{where}: its {n} samples are not its {males} males and its females")
    sexes = alleles.Sexes(
        tuple(f"s{i}" for i in range(n)), np.arange(n) < males, np.ones(n, dtype=np.bool_)
    )
    every = np.full((1, n), 2.0)
    _alt, total = alleles.counts(np.array([zone], dtype=np.int8), every, sexes, ["copies"], where)
    return float(total[0])


@dataclass(frozen=True)
class GeneratedPanel:
    """What a generation wrote: its provenance and the panel's #327 digest."""

    root: Path
    ancestry: str
    provenance: fmt.PanelProvenance
    digest: str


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
    its provenance and digest. `root/ancestry` must not exist; it appears whole or not at all."""
    final = root / ancestry
    if final.exists():
        raise InputError(f"{final} exists: a panel is written once, never over another")
    root.mkdir(parents=True, exist_ok=True)
    partial = root / f".{ancestry}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    records: dict[str, fmt.BlockRecord] = {}
    empty: list[str] = []
    for span in blocks:
        made = _generate_block(source, span, partial, stored_variance)
        if made is None:
            empty.append(span.name)
        else:
            records[span.name] = made
    provenance = _provenance(source, ancestry, records, empty, stored_variance)
    (partial / fmt.PROVENANCE_FILE).write_text(
        json.dumps({fmt.PROVENANCE_KEY: provenance}, indent=1, sort_keys=True) + "\n"
    )
    os.replace(partial, final)
    digest = PanelIdentity.read(PanelSource(str(root), ancestry)).digest
    return GeneratedPanel(root, ancestry, provenance, digest)


def _generate_block(
    source: LdSource, span: BlockSpan, out: Path, stored_variance: float
) -> fmt.BlockRecord | None:
    zone = span_zone(span.chrom, span.start, span.end)
    found = source.block_rows(span, zone)
    floor = max(fmt.MAC_MIN_HAPLOID if zone in HAPLOID_ZONES else fmt.MAC_MIN, found.source_floor)
    keep = found.mac >= floor
    order = np.flatnonzero(keep)
    order = order[np.lexsort((found.alt[order], found.ref[order], found.position[order]))]
    if not len(order):
        return None
    values, vectors, rank = eigensystem(source.adjusted(found.rows[order]))
    k = min(components_for(values, stored_variance), vectors.shape[1])
    write_block(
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
) -> None:
    """One block's table and `.ldeig.npz` under `out/<chrom>/`, rows in the order given."""
    keys = [str(key) for key in cpra]
    if vectors.shape[0] != len(keys) or len(values) != len(keys):
        raise ValueError(f"block {span.name}: {len(keys)} rows but LD for {vectors.shape[0]}")
    directory = out / span.chrom
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"{span.start}-{span.end}"
    lines = ["\t".join(fmt.TABLE_COLUMNS)]
    lines += [
        f"{key}\t{int(pos)}\t{float(eaf)!r}"
        for key, pos, eaf in zip(keys, position.tolist(), alt_frequency.tolist(), strict=True)
    ]
    stem.with_suffix(".tsv").write_text("\n".join(lines) + "\n")
    sidecar = encode_alids(keys)
    arrays: dict[str, Any] = {"values": values, "vectors": vectors}
    arrays.update(zip(
        fmt.SIDECAR_ARRAYS, (sidecar.utf8, sidecar.offsets, sidecar.keys, sidecar.order),
        strict=True,
    ))
    with stem.with_suffix(".ldeig.npz").open("wb") as handle:
        np.savez(handle, **arrays)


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
