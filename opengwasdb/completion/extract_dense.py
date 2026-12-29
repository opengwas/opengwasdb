"""The observed view of a completed Dense grid, written as an Observed-Only one (ADR 0126).

A Reference Completion replaces its Observed-Only source, which is then deleted (stores ADR
0037), and holds every association that source held. This writes the source back: the rows an
Analysis observes, the imputed cells missing again, and every observed cell's stored codes
unchanged, so it can be completed again against another panel without reading a study file.

It works on a **Dense grid**, not on a layout: a Dense release's own, or a Hybrid's Dense
Component's, the only part of a Hybrid a completion imputes. `completion.extract_observed`
wraps it for either.

Two banded passes over the source (`store.banded_pass`):

1. `observed_rows`: `r2_pred` and `z` say which cells are observed (stored, and not a fill),
   so which rows stay, and how many cells each Analysis observes.
2. `write_observed_grid`: a shard of output rows a band. Each plane's codes are copied, a cell
   that is not observed takes the plane's missing marker, and each exact-value table's run is
   re-keyed onto the kept rows. Nothing is decoded, so nothing is coded again. The cells it
   writes are counted by Analysis and held to the first pass's.

An array this module does not name is refused, never dropped or copied unexamined.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.encoding.codec import StoreCodec
from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.layouts.dense.constants import dense_layout_records
from opengwasdb.layouts.dense.indexed_subsets import flat_column, flat_key, flat_row
from opengwasdb.layouts.dense.sample_size import create_dense_grid
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.arrays import R2_PRED
from opengwasdb.store.banded_pass import OpensOnce, banded_pass, grid_bands
from opengwasdb.store.index_map import IndexMap
from opengwasdb.store.streamed_table import streamed_tables
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.encoding.codec import (
    EAF_BASELINE,
    EAF_REFERENCE,
    EafExceptionTable,
    SeExceptionTable,
    SparseExactTable,
    ZOverflowTable,
)
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MISSING, StoreEncoding
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.release import release_arrays

__all__ = ["ExtractionError", "ObservedRows", "observed_rows", "write_observed_grid"]

#: A run of an exact-value table: its keys, ascending, and their values.
Run = tuple[np.ndarray, np.ndarray]

_TABLES: dict[str, type[SparseExactTable]] = {
    kind.index_name: kind for kind in (ZOverflowTable, EafExceptionTable, SeExceptionTable)
}
_SE_COEFFICIENTS = "se_coefficients"
_STATISTICS = ("z", "se", "eaf")
#: What a completion adds to its source, and what each release derives from its planes.
_COMPLETION_ONLY = frozenset({R2_PRED, "on_panel", EAF_REFERENCE})
_DERIVED_GROUPS = frozenset({"top_hits", "rho", "indexed_subsets"})
#: Source rows a band reads at a time, in inner chunks: it holds one step's codes, not the
#: source span of a whole output shard, which has no bound where few rows are kept.
_STEP_CHUNKS = 10
#: What pass 1 holds a cell: `z`, `r2_pred`, and the masks made from them.
_SCAN_BYTES = 6


class ExtractionError(ValueError):
    """The release has no observed view this module can write."""


@dataclass(frozen=True)
class ObservedRows:
    """Which rows of a completed grid an Analysis observes, and how many cells each does."""

    rows: IndexMap
    cells: np.ndarray


def _observed(z: np.ndarray, scores: np.ndarray, z_missing: Any) -> np.ndarray:
    """Each cell an Analysis's source reported: it holds a Z, and no fill's score."""
    held: np.ndarray = (z != z_missing) & (scores == R2_NONE)
    return held


def observed_rows(dense: Path, encoding: StoreEncoding, n_workers: int) -> ObservedRows:
    """Pass 1 over the completed grid at ``dense``."""
    if encoding.z.kind != "int16_fixed":
        raise ExtractionError(f"{dense}: its z is {encoding.z.kind}, which has no code for a "
                              "missing cell; only an int16_fixed one is extracted")
    z = release_arrays(dense)["z"]
    n_rows, width = (int(n) for n in z.shape)
    bands = grid_bands(n_rows, width, int(inner_chunk_of(z)[0]))
    height = max((r1 - r0 for r0, r1 in bands), default=0)
    keep, cells = np.zeros(n_rows, dtype=bool), np.zeros(width, dtype=np.int64)
    work = _RowScan(str(dense), StoreCodec(encoding).z_fill_value)
    passed = banded_pass(work, bands, n_workers, what="the observed rows",
                         band_bytes=_SCAN_BYTES * height * width, result_bytes=height + 8 * width)
    for (r0, r1), (observed, counted) in zip(bands, passed, strict=True):
        keep[r0:r1] = observed
        cells += counted
    return ObservedRows(IndexMap.keeping(keep), cells)


@dataclass(frozen=True)
class _RowScan(OpensOnce):
    path: str
    z_missing: Any

    def band(self, r0: int, r1: int) -> tuple[np.ndarray, np.ndarray]:
        group = self.opened(lambda: release_arrays(Path(self.path)))
        held = _observed(np.asarray(group["z"][r0:r1]), np.asarray(group[R2_PRED][r0:r1]),
                         self.z_missing)
        return np.asarray(held.any(axis=1)), np.asarray(held.sum(axis=0, dtype=np.int64))


def write_observed_grid(
    source: Path, target: Path, encoding: StoreEncoding, observed: ObservedRows, n_workers: int,
) -> None:
    """Pass 2: the observed view of the grid at ``source`` written as the ``data.zarr`` of
    ``target``, on the rows ``observed`` keeps. ``encoding`` is the source's plan."""
    src = release_arrays(source)
    planes, tables = _known_arrays(src, source)
    path = target / "data.zarr"
    dst = store_arrays.open_group_for_write(path, "w")
    rows = observed.rows
    _create_grid(src, dst, rows, planes, encoding)
    work = _GridWrite(str(source), str(path), rows.kept, rows.old_to_new, tuple(planes),
                      _missing_codes(src, planes), tuple(tables),
                      () if encoding.n_grid is None else tuple(encoding.n_grid.analysis_index))
    bands = _shard_bands(dst["z"])
    written = np.zeros(len(observed.cells), dtype=np.int64)
    with streamed_tables(path, tables) as streams:
        for band in banded_pass(work, bands, n_workers, what="the observed grid",
                                band_bytes=work.band_bytes(src, bands),
                                attach=_SourceRuns(src, tables, rows).take):
            for name, (keys, values) in band.tables.items():
                streams[name].add(keys, values)
            written += band.cells
    if not np.array_equal(written, observed.cells):
        first = int(np.flatnonzero(written != observed.cells)[0])
        raise ExtractionError(
            f"{source}: analysis_index {first} observes {int(observed.cells[first]):,} cell(s), "
            f"but {int(written[first]):,} were written"
        )


def _known_arrays(
    src: Any, source: Path
) -> tuple[list[str], dict[str, type[SparseExactTable]]]:
    """The planes and the exact-value tables to carry; refused where the grid holds an array
    this module has no rule for, or is not a scored completion's."""
    held = set(src.array_keys())
    if R2_PRED not in held:
        raise ExtractionError(f"{source}: no {R2_PRED} plane says which cells are imputed")
    tables = {name: kind for name, kind in _TABLES.items() if name in held}
    known = {*_STATISTICS, N_GRID_ARRAY, EAF_BASELINE, _SE_COEFFICIENTS, *_COMPLETION_ONLY,
             *tables, *(kind.value_name for kind in tables.values())}
    unknown = sorted((held - known) | (set(src.group_keys()) - _DERIVED_GROUPS))
    if unknown:
        raise ExtractionError(
            f"{source}: data.zarr holds {', '.join(unknown)}, which an extraction has no rule "
            "to carry"
        )
    return [name for name in _STATISTICS if name in held], tables


def _create_grid(
    src: Any, dst: Any, rows: IndexMap, planes: Iterable[str], encoding: StoreEncoding
) -> None:
    """The empty planes in the source's codes and chunks, its `n` grid, and the arrays that
    need no pass: the per-variant baseline on the kept rows, and the SE model."""
    shape = (rows.n_after, int(src["z"].shape[1]))
    hint = tuple(int(c) for c in inner_chunk_of(src["z"]))
    for name in planes:
        store_arrays.create_array(
            dst, name, ArrayRole.DENSE_STATISTIC_PLANE, shape=shape, dtype=src[name].dtype,
            fill_value=src[name].fill_value,
            compressor=store_arrays.compressor_of(src[name]), hint=hint,
        )
    if encoding.n_grid is not None:
        create_dense_grid(dst, shape[0], len(encoding.n_grid.analysis_index))
    for name, role in ((EAF_BASELINE, ArrayRole.PER_VARIANT),
                       (_SE_COEFFICIENTS, ArrayRole.SE_COEFFICIENTS)):
        if name not in src:
            continue
        values = np.asarray(src[name][:])
        store_arrays.create_array(
            dst, name, role, data=values[rows.kept] if name == EAF_BASELINE else values,
            dtype=src[name].dtype, fill_value=src[name].fill_value,
            compressor=store_arrays.compressor_of(src[name]),
            component_chunk=int(dst["z"].chunks[0]) if name == EAF_BASELINE else None,
        )
    dst.attrs.update({"layout": "dense", "completion_state": "observed_only",
                      **dense_layout_records(shape, hint=(hint[0], hint[1]))})


def _missing_codes(src: Any, planes: Iterable[str]) -> dict[str, Any]:
    """Each plane's stored missing marker: its fill value (spec §15)."""
    return {name: src[name].fill_value for name in planes}


def _shard_bands(z: Any) -> list[tuple[int, int]]:
    """The output's rows a whole shard at a time, so no two workers write one shard."""
    step, n_rows = int((z.shards or z.chunks)[0]), int(z.shape[0])
    return [(o0, min(o0 + step, n_rows)) for o0 in range(0, n_rows, step)]


class _SourceRuns:
    """The source's exact-value tables streamed once, in row order: each output band is
    handed the run from where the last band's ended to its own last source row."""

    def __init__(self, src: Any, tables: Mapping[str, type[SparseExactTable]],
                 rows: IndexMap) -> None:
        from opengwasdb.validation.scans import TablePages

        self.pages = {name: TablePages(src, kind) for name, kind in tables.items()}
        self.kept, self.width = rows.kept, int(src["z"].shape[1])

    def take(self, o0: int, o1: int) -> tuple[dict[str, Run]]:
        until = (int(self.kept[o1 - 1]) + 1) * self.width
        return ({name: pages.take(until) for name, pages in self.pages.items()},)


@dataclass(frozen=True)
class _Band:
    tables: dict[str, Run]
    cells: np.ndarray


@dataclass(frozen=True)
class _GridWrite(OpensOnce):
    """One output band: its source rows read a step at a time, every plane's codes blanked
    where the cell is not observed, and written a whole shard row at once."""

    source: str
    target: str
    kept: np.ndarray
    old_to_new: np.ndarray
    planes: tuple[str, ...]
    missing: Mapping[str, Any]
    tables: tuple[str, ...]
    n_columns: tuple[int, ...]

    def band_bytes(self, src: Any, bands: list[tuple[int, int]]) -> int:
        """A band's codes and mask, the step it reads them by, and one plane encoded."""
        height = max((o1 - o0 for o0, o1 in bands), default=0)
        width = int(src["z"].shape[1])
        cell = sum(int(src[name].dtype.itemsize) for name in self.planes) + 1
        step = _STEP_CHUNKS * int(inner_chunk_of(src["z"])[0])
        return width * cell * (2 * height + 2 * step) + 8 * height * len(self.n_columns)

    def _open(self) -> tuple[Any, Any]:
        return (release_arrays(Path(self.source)),
                store_arrays.open_group_for_write(Path(self.target), "a"))

    def band(self, r0: int, r1: int, runs: Mapping[str, Run] | None = None) -> _Band:
        src, dst = self.opened(self._open)
        rows, width = self.kept[r0:r1], int(src["z"].shape[1])
        held = np.empty((r1 - r0, width), dtype=bool)
        carried = [*self.planes, *([N_GRID_ARRAY] if self.n_columns else [])]
        out = {name: np.empty((r1 - r0, src[name].shape[1]), dtype=src[name].dtype)
               for name in carried}
        for at, lo, hi in _steps(rows, _STEP_CHUNKS * int(inner_chunk_of(src["z"])[0])):
            held[at] = self._read_step(src, rows[at] - lo, lo, hi, at, out)
        for name, codes in out.items():
            dst[name][r0:r1] = codes
        tables = {name: self._rekeyed((runs or {})[name], held, r0, width)
                  for name in self.tables}
        return _Band(tables, held.sum(axis=0, dtype=np.int64))

    def _read_step(self, src: Any, wanted: np.ndarray, lo: int, hi: int, at: slice,
                   out: Mapping[str, np.ndarray]) -> np.ndarray:
        """Source rows ``[lo, hi)`` read once a plane, the ``wanted`` of them put in ``out``
        with the cells not observed blanked; returns which are observed."""
        codes = {name: np.asarray(src[name][lo:hi])[wanted] for name in out}
        observed = _observed(codes["z"], np.asarray(src[R2_PRED][lo:hi])[wanted],
                             self.missing["z"])
        for name, plane in codes.items():
            if name == N_GRID_ARRAY:
                plane[~observed[:, list(self.n_columns)]] = N_MISSING
            else:
                plane[~observed] = self.missing[name]
            out[name][at] = plane
        return observed

    def _rekeyed(self, run: Run, held: np.ndarray, o0: int, width: int) -> Run:
        """The run's entries of observed cells, keyed by their new rows. Rows and columns
        keep their order, so the run stays sorted (spec §6a)."""
        keys, values = run
        row, column = self.old_to_new[flat_row(keys, width)], flat_column(keys, width)
        kept = row >= 0
        kept[kept] = held[row[kept] - o0, column[kept]]
        return flat_key(row[kept], column[kept], width), values[kept]


def _steps(rows: np.ndarray, step: int) -> Iterable[tuple[slice, int, int]]:
    """``rows``, ascending, cut at each multiple of ``step`` source rows: the slice of them
    in each stretch, and the source rows to read for it. A stretch with none is not read."""
    if not len(rows):
        return
    stretch = rows // step
    starts = np.flatnonzero(np.concatenate(([True], stretch[1:] != stretch[:-1])))
    for a, b in zip(starts.tolist(), [*starts[1:].tolist(), len(rows)], strict=True):
        yield slice(a, b), int(rows[a]), int(rows[b - 1]) + 1
