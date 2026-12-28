"""Pan-UKB's published LD matrix as a source of completion-panel blocks (#516, ADR 0121).

Pan-UKB publishes, for each ancestry, the covariance of its PC- and covariate-adjusted dosages
between every pair of variants within 10 Mb on GRCh37, as a Hail BlockMatrix, and no genotypes. A
block's r is that covariance over the root of its two variances, at float64: nothing is rounded,
no pair is masked, and no pair is filled. An LD Store of the same release would round r and drop
pairs past its Near Band (ADR 0115), so a panel is read from the matrix itself.

A chromosome is staged first (`stage_chromosome`): its variants lifted to CPRAs once, whole, and
each block's rows and matrix parts written under a directory of its own. `PanukbMatrixSource`
reads that directory and the parts fetched beside it. Only autosomes are read: non-PAR X's
frequencies weigh a male twice, and the ancestry's HGDP+1kGP panel holds X, Y and MT.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import multiprocessing
import os
import time
import urllib.parse
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, BinaryIO, Final

import numpy as np
import numpy.typing as npt
from ogquery.ld.format import InputError

from opengwasdb.ld.build import open_genome
from opengwasdb.ld.build.cpra_panel import BlockLd, BlockSpan, Reopen, SourceRows
from opengwasdb.ld.build.importing import variant_table
from opengwasdb.ld.build.importing.download import (
    ATTEMPTS,
    BUCKET,
    Fetch,
    atomic_json,
    release_prefix,
)
from opengwasdb.ld.build.importing.lift import (
    SOURCE_BAND_BP,
    Lifted,
    LiftedVariant,
    RowLift,
    SourceVariant,
    lifted_table,
)
from opengwasdb.ld.build.importing.matrix import MatrixSource, correlation, diagonal_mask
from opengwasdb.ld.build.ld_store_source import LAPACK_ROWS
from opengwasdb.ld.build.record import sha256
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.store_reader.identity import AUTOSOMES
from opengwasdb.variants.ploidy import Zone

KIND: Final = "panukb_matrix"
#: The release's group for a panel's ancestry, where Pan-UKB names it otherwise: it puts South
#: Asians in Central/South Asian (CSA), and an Analysis, a Store and the other panels say SAS.
_GROUPS: Final = {"SAS": "CSA"}
LD_FROM: Final = (
    "the eigendecomposition of Pan-UKB's published covariance normalised to r, at float64: no r "
    "rounded, masked or filled; a pair the release did not measure is refused"
)
#: The release records no minor-allele-count floor, and its frequencies show none: EAS chr22 has
#: rows of a count near 2. The panel's own floor is the only one.
SOURCE_MAC_FLOOR: Final = 0
#: An eigenvalue counts towards the rank above this, or above rounding error if that is larger;
#: one below minus `_NEGATIVE` is no rounding of a covariance matrix's.
_RANK_FLOOR: Final = 1e-9
_NEGATIVE: Final = 1e-6
#: Decoded matrix parts a source keeps, each at most 128 MiB.
_CACHED_PARTS: Final = 24
_STAGE: Final = "stage.json"
_METADATA: Final = {
    "matrix": "bm/metadata.json",
    "table": "variant.ht/metadata.json.gz",
    "rows": "variant.ht/rows/metadata.json.gz",
    "globals": "variant.ht/globals/parts/part-0",
}


def group_of(ancestry: str) -> str:
    """The Pan-UKB group `ancestry`'s panel is read from, refused where `ancestry` is itself a
    group another name stands for: its panel could be neither joined nor completed against."""
    for panel, group in _GROUPS.items():
        if ancestry == group:
            raise InputError(f"Pan-UKB's {group} is read as {panel}: ask for {panel}")
    return _GROUPS.get(ancestry, ancestry)


class Release:
    """One ancestry's published LD: its metadata and variant table, fetched once into `cache`.
    `group` is Pan-UKB's name for it (`group_of`)."""

    def __init__(self, ancestry: str, cache: Path, fetch: Fetch, *, retry_delay: float = 1) -> None:
        self.ancestry, self._cache, self._fetch, self._delay = ancestry, cache, fetch, retry_delay
        self.group = group_of(ancestry)

    def read(self, name: str) -> bytes:
        path = self._cache / name
        if not path.exists():
            data = self._fetched(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
            partial.write_bytes(data)
            partial.replace(path)
        return path.read_bytes()

    def _fetched(self, name: str) -> bytes:
        url = BUCKET + urllib.parse.quote(release_prefix(self.group) + name)
        for attempt in range(ATTEMPTS):
            try:
                with self._fetch(url) as stream:
                    return stream.read()
            except OSError as failed:
                if attempt == ATTEMPTS - 1:
                    raise InputError(f"{url}: {failed}") from failed
                time.sleep(min(self._delay * 2**attempt, 30 * self._delay))
        raise AssertionError("unreachable: the last attempt returns or raises")

    def _document(self, key: str) -> Any:
        data = self.read(_METADATA[key])
        return json.loads(gzip.decompress(data) if _METADATA[key].endswith(".gz") else data)

    @cached_property
    def matrix(self) -> dict[str, Any]:
        found: dict[str, Any] = self._document("matrix")
        return found

    @cached_property
    def n(self) -> int:
        return variant_table.sample_size(self.read(_METADATA["globals"]), self.group)

    @cached_property
    def partitions(self) -> list[variant_table.Partition]:
        return variant_table.partitions(
            self._document("table"), self._document("rows"), int(self.matrix["nRows"])
        )

    def rows(self, partition: variant_table.Partition) -> list[SourceVariant]:
        return variant_table.read_partition(partition, self.read(_partition_name(partition)))

    def held(self, chrom: str, downloads: int) -> Release:
        """This release with `chrom`'s partitions fetched, `downloads` at once, reading only what
        `cache` holds: what a worker process is given, a connection being this process's own."""
        found = variant_table.of_chromosome(self.partitions, chrom)
        with ThreadPoolExecutor(downloads) as pool:
            list(pool.map(self.read, map(_partition_name, found)))
        cached = Release(self.ancestry, self._cache, _not_fetched)
        cached.__dict__["partitions"] = self.partitions
        return cached

    def record(self, chain: Path) -> fmt.SourceRecord:
        """The release as a panel's source. Its digest is of its metadata files, which name every
        part and partition by its write's own id, and of the chain its rows are lifted by."""
        files = {name: hashlib.sha256(self.read(name)).hexdigest() for name in _METADATA.values()}
        identity = {"files": files, "chain": sha256(chain)}
        return {
            "kind": KIND,
            "id": release_prefix(self.group).rpartition("/")[2].rstrip("."),
            "digest": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
            "location": BUCKET + release_prefix(self.group),
        }


def _partition_name(partition: variant_table.Partition) -> str:
    return f"variant.ht/rows/parts/{partition.name}"


def _not_fetched(url: str) -> BinaryIO:
    raise InputError(f"{url} is not in the release's cache")


@dataclass(frozen=True)
class Reference:
    """What the variants are lifted by: the GRCh37 to GRCh38 chain and the GRCh38 Byte Genome."""

    chain: Path
    byte_genome: Path


#: A worker's release and lift, opened once (`_open_worker`).
_WORKER: dict[str, Any] = {}


def _open_worker(release: Release, reference: Reference) -> None:
    genome = open_genome(reference.byte_genome)
    _WORKER.update(release=release, lift=RowLift(reference.chain, genome))


def _project(
    job: tuple[variant_table.Partition, str],
) -> tuple[list[LiftedVariant], Counter[str]]:
    """One partition's rows on one chromosome, lifted, in a worker process."""
    partition, chrom = job
    rows = [row for row in _WORKER["release"].rows(partition) if row.chrom == chrom]
    projected: tuple[list[LiftedVariant], Counter[str]] = _WORKER["lift"].project(rows)
    return projected


def _lifted(
    release: Release, reference: Reference, chrom: str, processes: int
) -> tuple[Lifted, dict[str, int]]:
    """The chromosome's variants on GRCh38. Partitions are lifted in worker processes and joined
    before collisions are sought, since two partitions' rows can land on one CPRA."""
    jobs = [(p, chrom) for p in variant_table.of_chromosome(release.partitions, chrom)]
    if not jobs:
        raise InputError(f"Pan-UKB {release.group} holds no variant on chromosome {chrom}")
    held = release.held(chrom, processes)
    kept: list[LiftedVariant] = []
    losses: Counter[str] = Counter()
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        processes, mp_context=spawn, initializer=_open_worker, initargs=(held, reference)
    ) as pool:
        for rows, lost in pool.map(_project, jobs, chunksize=4):
            kept += rows
            losses.update(lost)
    return lifted_table(kept, losses)


def _macs(table: Lifted, n: int) -> npt.NDArray[np.float64]:
    frequency = table.variants.alt_frequency
    counts: npt.NDArray[np.float64] = np.minimum(frequency, 1 - frequency) * 2 * n
    return counts


def _within_band(source: npt.NDArray[np.int64]) -> tuple[int, int]:
    """The GRCh37 window no wider than the release's band that holds the most of `source`: a pair
    further apart was never measured, and the matrix stores it as 0."""
    ordered = np.sort(source)
    held = np.searchsorted(ordered, ordered + SOURCE_BAND_BP, "right") - np.arange(len(ordered))
    start = int(ordered[held.argmax()])
    return start, start + SOURCE_BAND_BP


def _block(table: Lifted, span: BlockSpan, n: int) -> tuple[Lifted, npt.NDArray[np.bool_], int]:
    """The block's rows, which of them reach the panel's MAC floor, and how many that did were
    dropped for lying past the band of the rest: a segment GRCh38 moved into the block."""
    position = table.variants.position
    inside = table.select((position >= span.start) & (position <= span.end))
    kept = _macs(inside, n) >= fmt.MAC_MIN
    if not kept.any():
        return inside, kept, 0
    low, high = _within_band(inside.source_position[kept])
    near = (inside.source_position >= low) & (inside.source_position <= high)
    return inside.select(near), kept[near], int((kept & ~near).sum())


def _parts_of(matrix: MatrixSource, index: npt.NDArray[np.int64], block: str) -> list[str]:
    """The matrix parts holding every pair of `index`, refused where the release has not one."""
    blocks = [int(b) for b in np.unique(index // matrix.size)]
    pairs = [(row, column) for i, row in enumerate(blocks) for column in blocks[i:]]
    absent = [pair for pair in pairs if pair not in matrix.parts]
    if absent:
        raise InputError(f"block {block}: Pan-UKB published no matrix block {absent[0]} it needs")
    return [matrix.parts[pair] for pair in pairs]


def stage_chromosome(
    release: Release, reference: Reference, spans: Sequence[BlockSpan], folder: Path, *,
    processes: int = 1,
) -> dict[str, Any]:
    """Write `folder`, what `PanukbMatrixSource` reads of one chromosome's `spans` but the matrix
    parts, and return its record, which names those parts block by block. The record is written
    last, so a folder without one is not a stage."""
    chroms = {span.chrom for span in spans}
    if len(chroms) != 1 or not chroms <= set(AUTOSOMES):
        raise InputError(f"Pan-UKB's matrix is staged one autosome at a time, not {sorted(chroms)}")
    chrom, n = chroms.pop(), release.n
    table, losses = _lifted(release, reference, chrom, processes)
    matrix = MatrixSource(folder, release.matrix)
    folder.mkdir(parents=True, exist_ok=True)
    blocks = {}
    for span in spans:
        rows, kept, displaced = _block(table, span, n)
        _save(folder / _table_name(span.name), rows)
        blocks[span.name] = {"parts": _parts_of(matrix, rows.index[kept], span.name),
                             "displaced": displaced}
    record = {
        "source": release.record(reference.chain),
        "ancestry": release.ancestry,
        "n": n,
        "sequence_digest": open_genome(reference.byte_genome).digest(),
        "matrix": release.matrix,
        "losses": losses,
        "blocks": blocks,
    }
    atomic_json(folder / _STAGE, record)
    return record


def stage_parts(record: dict[str, Any]) -> list[str]:
    """Every matrix part a stage's blocks need, once."""
    return sorted({name for block in record["blocks"].values() for name in block["parts"]})


def _table_name(block: str) -> str:
    return block.replace("/", "_") + ".npz"


def _save(path: Path, rows: Lifted) -> None:
    v = rows.variants
    np.savez(path, cpra=v.cpra, position=v.position, ref=v.ref, alt=v.alt,
             alt_frequency=v.alt_frequency, matrix_row=rows.index)


class _Eigh:
    """`scipy.linalg.eigh`, bound when first used: scipy publishes no type stubs."""

    def __call__(self, r: npt.NDArray[np.float64]) -> tuple[Any, Any]:
        solve = importlib.import_module("scipy.linalg").eigh
        values, vectors = solve(r, overwrite_a=True, check_finite=False, driver="evr")
        return values[::-1], vectors[:, ::-1]


class PanukbMatrixSource:
    """One staged chromosome (`stage_chromosome`), its matrix parts under `folder/parts`."""

    ld_from = LD_FROM
    max_rows: int | None = LAPACK_ROWS

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        stage = json.loads((folder / _STAGE).read_text())
        self._blocks, self._n = stage["blocks"], int(stage["n"])
        self.record: fmt.SourceRecord = stage["source"]
        self.ancestry: str = stage["ancestry"]
        self.sequence_digest: str = stage["sequence_digest"]
        self._matrix = MatrixSource(folder / "parts", stage["matrix"], cache_blocks=_CACHED_PARTS)
        self.reopen: Reopen | None = Reopen(type(self), str(folder))

    @classmethod
    @contextmanager
    def open(cls, location: str | os.PathLike[str]) -> Iterator[PanukbMatrixSource]:
        yield cls(Path(location))

    def _table(self, span: BlockSpan) -> dict[str, npt.NDArray[Any]]:
        if span.name not in self._blocks:
            raise InputError(f"block {span.name} is not staged in {self._folder}")
        with np.load(self._folder / _table_name(span.name)) as saved:
            return {name: saved[name] for name in saved.files}

    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows:
        table = self._table(span)
        frequency = table["alt_frequency"]
        return SourceRows(
            rows=np.arange(len(frequency), dtype=np.int64),
            cpra=table["cpra"], position=table["position"], ref=table["ref"], alt=table["alt"],
            alt_frequency=frequency,
            mac=np.minimum(frequency, 1 - frequency) * 2 * self._n,
            source_floor=SOURCE_MAC_FLOOR,
            n=self._n,
        )

    def eigensystem(self, span: BlockSpan, rows: npt.NDArray[np.int64]) -> BlockLd:
        values, vectors = _Eigh()(self._r(span, self._table(span)["matrix_row"][rows]))
        if values[-1] < -_NEGATIVE:
            raise InputError(
                f"block {span.name}: eigenvalue {values[-1]} is no covariance matrix's"
            )
        rounding = values[0] * len(values) * np.finfo(np.float64).eps
        rank = int((values > max(rounding, _RANK_FLOOR)).sum())
        whole = np.where(np.arange(len(values)) < rank, values, 0.0)
        return BlockLd(whole, vectors[:, :rank], rank)

    def _r(self, span: BlockSpan, index: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """The rows' r. Refused where a variance is not positive, or where a covariance is absent
        or exactly 0, as the release stores a pair past its band."""
        variance = self._matrix.diagonals(index)
        usable, why = diagonal_mask(variance)
        if not usable.all():
            raise InputError(f"block {span.name}: rows with no usable variance: {why}")
        covariance = self._matrix.covariance(index, index)
        unmeasured = int((~np.isfinite(covariance) | (covariance == 0)).sum())
        if unmeasured:
            raise InputError(f"block {span.name}: {unmeasured} pairs Pan-UKB did not measure")
        signed = np.ones(len(index), dtype=np.int64)
        return correlation(covariance, variance, variance, signed, signed)


def chromosomes_of(spans: Iterable[BlockSpan]) -> dict[str, list[BlockSpan]]:
    """The spans by chromosome, in their own order."""
    found: dict[str, list[BlockSpan]] = {}
    for span in spans:
        found.setdefault(span.chrom, []).append(span)
    return found


__all__ = [
    "KIND", "LD_FROM", "PanukbMatrixSource", "Reference", "Release", "chromosomes_of",
    "stage_chromosome", "stage_parts",
]
