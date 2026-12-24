"""A Dense component's per-variant N grid (ADR 0117).

An Analysis whose stored row N varies at all is `sample_size_scope=variant_level`, and
keeps that N in a narrow `[n_variants x k]` grid, `n`, one column per such Analysis,
mapped to its `analysis_index` by the plan's `n_grid`. Every other Analysis stores none
and costs nothing: its `sample_size` says all there is.

Which Analyses vary, the rounding, the N-below-1 refusal and the provenance block are the
model's (`opengwasdb.model.sample_size`), the one judge every layout calls; this module
lays a Dense component's judged N out as its grid and writes it.
"""

from __future__ import annotations

import mmap
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.encoding.codec import encode_sample_sizes
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.sample_size import (
    SampleSizeJudgement,
    SampleSizeSource,
    StoredSampleSizes,
    judge_sample_sizes,
    varies,
    with_sample_size_scopes,
)
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MAX, N_MISSING, NGridEncoding
from opengwasdb.store_reader.layout import ArrayRole

__all__ = [
    "SampleSizeGrid",
    "SampleSizeSource",
    "StoredSampleSizes",
    "create_dense_grid",
    "dense_sample_sizes",
    "grid_of",
    "holds_sample_size",
    "read_spilled_sample_sizes",
    "sample_size_grid",
    "spill_sample_sizes",
    "varying_sample_sizes",
    "write_dense_grid",
    "write_sample_size_grid",
]


@dataclass(frozen=True)
class SampleSizeGrid:
    """The grid a build writes: its flagged Analyses' columns and their whole counts
    (NaN missing), and the provenance block that says where each came from."""

    analysis_index: tuple[int, ...]
    values: np.ndarray
    provenance: dict[str, Any] | None

    @property
    def encoding(self) -> NGridEncoding | None:
        """The plan's `n_grid`, or None where no Analysis is flagged."""
        return NGridEncoding(self.analysis_index) if self.analysis_index else None


def dense_sample_sizes(
    stored: Mapping[int, StoredSampleSizes],
    n_variants: int,
    analyses: Sequence[Analysis],
    sources: Mapping[str, SampleSizeSource],
    keys: Sequence[str],
    *,
    grid: bool,
) -> tuple[list[Analysis], SampleSizeGrid]:
    """A Dense build's N: its Analyses with the scopes their stored N give them, and the
    grid of those whose N vary (ADR 0117). The one entry point of every Dense builder.

    ``stored`` holds, by `analysis_index`, the stored rows' N of each Analysis that read
    any; ``keys`` name the grid's ``n_variants`` rows, for a refusal; ``sources`` give each
    Analysis's N source, by id. Only a release that holds a grid (``grid``, 0.4.0) keeps
    one: a 0.3-series build writes its Analyses as they came and no grid, and is refused
    where an Analysis's N vary, rather than dropping them.
    """
    if not grid:
        varying = varying_sample_sizes(stored)
        if varying:
            flagged = ", ".join(analyses[i].analysis_id for i in varying)
            raise ValueError(
                f"Analyses {flagged} hold a per-variant N, which only a 0.4.0 release "
                "stores (ADR 0117); build with --byte-genome and --dbsnp"
            )
        return list(analyses), SampleSizeGrid((), np.empty((n_variants, 0)), None)
    sizes = sample_size_grid(stored, n_variants, analyses, sources, keys)
    return with_sample_size_scopes(analyses, sizes.analysis_index), sizes


def sample_size_grid(
    stored: Mapping[int, StoredSampleSizes],
    n_variants: int,
    analyses: Sequence[Analysis],
    sources: Mapping[str, SampleSizeSource],
    keys: Sequence[str],
) -> SampleSizeGrid:
    """The grid of the Analyses whose stored N varies, as `dense_sample_sizes` reads its
    arguments: each such Analysis's whole counts at its stored rows, NaN elsewhere."""
    judged = judge_sample_sizes(
        {index: (sizes,) for index, sizes in stored.items()}, analyses, sources, (keys,)
    )
    return grid_of(judged, n_variants)


def grid_of(judged: SampleSizeJudgement, n_variants: int, *, component: int = 0) -> SampleSizeGrid:
    """A Dense grid from a judgement: each flagged Analysis's whole counts in
    ``component`` (a Hybrid's Dense Component is its first) at its rows there, NaN at
    every other of the ``n_variants``."""
    values: list[np.ndarray] = []
    for index in judged.flagged:
        column = np.full(n_variants, np.nan)
        column[judged.rows[index][component]] = judged.whole[index][component]
        values.append(column)
    grid = np.stack(values, axis=1) if values else np.empty((n_variants, 0), dtype=np.float64)
    return SampleSizeGrid(judged.flagged, grid, judged.provenance)


def varying_sample_sizes(stored: Mapping[int, StoredSampleSizes]) -> list[int]:
    """The `analysis_index` of each Analysis whose stored N vary, as `sample_size_grid`
    judges them, without rounding, refusing or storing any."""
    return [index for index in sorted(stored) if varies(stored[index].n)]


#: The name, after its column's index, of the file a column's stored N is spilled to.
SAMPLE_SIZE_SPILL = ".sample_size.npz"


def spill_sample_sizes(
    spill_dir: Path, col_idx: int, rows: np.ndarray, n: np.ndarray, column: str | None
) -> None:
    """Spill the N of the rows a column stores, in row order, and the source column they
    were read from (``column``), beside the column's spill (ADR 0117). The caller spills
    only a column some row of which holds an N (`holds_sample_size`), so a source with
    none spills nothing."""
    order = np.argsort(rows, kind="stable")
    tmp = spill_dir / f"{col_idx}.sample_size.tmp.npz"
    np.savez(tmp, rows=rows[order], n=n[order], column=np.array(column or ""))
    tmp.replace(spill_dir / f"{col_idx}{SAMPLE_SIZE_SPILL}")


def holds_sample_size(*n: np.ndarray | None) -> bool:
    """Whether any row of any of ``n`` (None: a part with no N) holds an N."""
    return any(part is not None and not bool(np.isnan(part).all()) for part in n)


def read_spilled_sample_sizes(
    spill_dir: Path, col_idx: int
) -> tuple[StoredSampleSizes, str | None] | None:
    """A column's spilled N (`spill_sample_sizes`) and the source column they came from;
    None where it spilled none."""
    path = spill_dir / f"{col_idx}{SAMPLE_SIZE_SPILL}"
    if not path.exists():
        return None
    with np.load(path) as data:
        return StoredSampleSizes(data["rows"], data["n"]), str(data["column"]) or None


def write_sample_size_grid(group: Any, grid: SampleSizeGrid) -> None:
    """Write the grid as `n`, `uint32` codes (`encode_sample_sizes`), laid out by its role:
    `[1000, 64]` chunks in `[100000, 1024]` shards (ADR 0117). Nothing where no Analysis
    is flagged."""
    if not grid.analysis_index:
        return
    write_dense_grid(group, list(grid.values.T), len(grid.values))


def write_dense_grid(
    group: Any, columns: Sequence[np.ndarray], n_rows: int, *, band_rows: int | None = None
) -> None:
    """Write a Dense grid as `n`, one column per flagged Analysis in `n_grid` order, a
    row band at a time: the one writer of every Dense grid, a Dense release's and a
    Hybrid's Dense Component's (ADR 0117). Nothing where there is no column.

    Each of ``columns`` is one Analysis's whole-count N at every one of the ``n_rows``
    grid rows, read only a band at a time, so a `numpy.memmap` serves as well as an
    in-memory array: `uint32` codes as stored (`N_MISSING` where missing), or whole
    counts in a floating array (NaN where missing), coded as each band is written
    (`encode_sample_sizes`). Any other column is refused. A band is a whole shard row
    (``band_rows`` sets another height), so the writer holds one band of every column,
    never the grid; and once a band is written, it drops a memmap column's pages of it
    from the page cache (`_drop_band_pages`), so a grid read from spill files does not
    evict what else the host caches."""
    if not columns:
        return
    for j, column in enumerate(columns):
        _require_grid_column(column, n_rows, j)
    array = create_dense_grid(group, n_rows, len(columns))
    height = band_rows or (array.shards or array.chunks)[0]
    for start in range(0, n_rows, height):
        stop = min(start + height, n_rows)
        array[start:stop, :] = _grid_band(columns, start, stop)
        for column in columns:
            _drop_band_pages(column, start, stop)


def create_dense_grid(group: Any, n_rows: int, n_columns: int) -> Any:
    """The empty `n` grid of a Dense component, ``n_rows`` by ``n_columns`` `uint32`,
    filled with `N_MISSING` so a chunk never written reads as no N: what `write_dense_grid`
    fills, and what Dense completion writes a row band at a time (#587)."""
    return create_array(
        group,
        N_GRID_ARRAY,
        ArrayRole.DENSE_SAMPLE_SIZE_GRID,
        shape=(n_rows, n_columns),
        dtype=np.uint32,
        fill_value=N_MISSING,
        compressor=compressor(),
    )


def _require_grid_column(column: np.ndarray, n_rows: int, j: int) -> None:
    """Refuse a grid column that is not ``n_rows`` long, or neither codes nor counts."""
    if column.shape != (n_rows,):
        raise ValueError(
            f"n grid column {j} has shape {column.shape}, not one value per grid row "
            f"({n_rows},)"
        )
    if column.dtype != np.uint32 and not np.issubdtype(column.dtype, np.floating):
        raise TypeError(
            f"n grid column {j} is {column.dtype}: a grid column holds uint32 codes, or "
            "whole counts as floats with NaN where missing"
        )


def _drop_band_pages(column: np.ndarray, start: int, stop: int) -> None:
    """Drop the pages of rows ``start:stop`` of a file-backed ``column`` from this
    process and from the page cache: unmapped (`MADV_DONTNEED`), since the kernel keeps
    a mapped page, then advised away (`POSIX_FADV_DONTNEED`). Nothing for an in-memory
    column, or a copy-on-write memmap, whose own changes unmapping would discard."""
    span = _band_span(column, start, stop)
    if span is None:
        return
    filename, at, mapping, first, length = span
    mapping.madvise(mmap.MADV_DONTNEED, first, length)
    fd = os.open(filename, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, at + first, length, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def _read_band_pages(column: np.ndarray, start: int, stop: int) -> None:
    """Have the kernel read rows ``start:stop`` of a file-backed ``column`` and no
    more: its mapping read at random (`MADV_RANDOM`), so a fault reads no pages around
    it, which `_drop_band_pages` would leave behind, and the band asked for whole
    (`MADV_WILLNEED`). Nothing for a column `_drop_band_pages` leaves alone."""
    span = _band_span(column, start, stop)
    if span is not None:
        _, _, mapping, first, length = span
        mapping.madvise(mmap.MADV_RANDOM)
        mapping.madvise(mmap.MADV_WILLNEED, first, length)


def _band_span(
    column: np.ndarray, start: int, stop: int
) -> tuple[str, int, mmap.mmap, int, int] | None:
    """Where rows ``start:stop`` of a file-backed ``column`` lie: its file, the file
    offset its mapping starts at, the mapping, and the band's start and length in it,
    widened to whole pages (which costs a neighbouring band only a re-read). None for a
    column held in memory, or mapped copy-on-write."""
    mapped = _file_mapping(column)
    if mapped is None:
        return None
    filename, offset, mapping = mapped
    low, high = np.lib.array_utils.byte_bounds(column[start:stop])
    base = np.frombuffer(mapping, dtype=np.uint8).ctypes.data
    first = (low - base) // mmap.PAGESIZE * mmap.PAGESIZE
    last = min(-(-(high - base) // mmap.PAGESIZE) * mmap.PAGESIZE, len(mapping))
    at = offset - offset % mmap.ALLOCATIONGRANULARITY
    return filename, at, mapping, first, last - first


def _file_mapping(column: np.ndarray) -> tuple[str, int, mmap.mmap] | None:
    """The file ``column`` is mapped from, the offset its memmap asked for, and the
    mapping; None for a column held in memory, or mapped copy-on-write."""
    held: Any = column
    while held is not None:
        if isinstance(held, np.memmap) and isinstance(held.base, mmap.mmap):
            if held.mode == "c" or not held.filename:
                return None
            return held.filename, held.offset, held.base
        held = held.base
    return None


def _grid_band(columns: Sequence[np.ndarray], start: int, stop: int) -> np.ndarray:
    """Rows ``start:stop`` of every column, as the `uint32` codes the grid stores: a
    column of codes as it holds them, once each is checked (`_require_codes`)."""
    band = np.empty((stop - start, len(columns)), dtype=np.uint32)
    for j, column in enumerate(columns):
        _read_band_pages(column, start, stop)
        part = np.asarray(column[start:stop])
        if part.dtype == np.uint32:
            _require_codes(part, j, start)
            band[:, j] = part
        else:
            band[:, j] = encode_sample_sizes(part)
    return band


def _require_codes(part: np.ndarray, j: int, start: int) -> None:
    """Refuse a band of a `uint32` column holding a code that is no sample size: 0, or
    above `N_MAX` and not the missing code (ADR 0067, ADR 0117), as the `n` plane's
    writer refuses one."""
    bad = (part == 0) | ((part > N_MAX) & (part != N_MISSING))
    if bad.any():
        row = int(np.argmax(bad))
        raise ValueError(
            f"n grid column {j} holds {int(np.count_nonzero(bad))} code(s) that are no "
            f"sample size, first at row {start + row}: code {int(part[row])}"
        )
