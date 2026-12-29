"""The splice's Dense surgery, in one banded pass across the workers (#599).

The Dense planes are rewritten a stored shard of rows at a time (`store.banded_pass`): a
band reads each SOURCE plane once, keeps its columns code for code, appends an add's
(`splice.add.AddedDense`: `z`, `se` and the mask as the Increment stores them, `eaf`, and
a residual `se`, coded under SOURCE's plan), and writes the whole shard row at once, every
plane and the `n` grid in turn, kept and added columns in the one write. A band is a whole
shard row, so no two workers write one shard. Only the shard columns from the first that
moves are written (`_column_target`): the shards before it stay the reflinked copy.

Each exact-value table is keyed row-major (spec §6a), so a band's entries are one run of
it: SOURCE's run is streamed to the band in order (`TablePages`, as the proof's cell pass
streams it), re-keyed there (`rekey_run`), merged with the band's added entries, and handed
back in band order to `store.streamed_table.StreamedTable`, which writes it into the table's shard.
Neither the table nor a copy of it is held anywhere: the serial surgery held OGS-00011's
2.02e9-entry `eaf` table re-keyed and again merged, ~48 GB, and took 8,588 s over its
planes in turn in one process.

Every path here is a grid's own (`splice.release.SplicePlan.grid`): `dense/` in a Hybrid, the
release itself in a Dense Store (ADR 0125 §6).

A band also counts its stored cells, every `z` cell decoding to a value, so the splice's
report counts them here, not in a second decode of the whole staged plane in one process
afterwards (~25 min on OGS-00011).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.layouts.dense.indexed_subsets import flat_column, flat_key, flat_row
from opengwasdb.splice.add import (
    AddedDense,
    AddRefused,
    ExceptionShare,
    merged_entries,
)
from opengwasdb.splice.sample_size import SplicedColumn
from opengwasdb.splice.sample_size import _band as grid_band
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store.open import open_store
from opengwasdb.store.streamed_table import StreamedTable
from opengwasdb.store_reader.encoding.codec import SparseExactTable
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY
from opengwasdb.store_reader.layout import ArrayRole, shard_layout
from opengwasdb.store_reader.release import release_arrays

__all__ = ["DenseMaps", "DenseSurgery", "rekey_run", "splice_dense"]

#: The roles a band rewrites column by column: the statistic planes and the imputed mask.
PLANE_ROLES = (ArrayRole.DENSE_STATISTIC_PLANE, ArrayRole.DENSE_IMPUTED_MASK)

#: A band's working set, per cell of the wider grid: a plane's band as read, its kept
#: columns, the written band, `z` decoded to count its cells, and an add's coding scratch.
BYTES_PER_CELL = 16

#: A band's run of an exact table: its keys and values.
Run = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class DenseMaps:
    """What the pass needs of the plan's `analysis_map`: SOURCE's kept columns in their
    new order, each old column's new one (-1 dropped), and the widths before and after."""

    kept: np.ndarray
    old_to_new: np.ndarray
    n_before: int
    n_after: int

    @property
    def n_kept(self) -> int:
        return len(self.kept)


@dataclass(frozen=True)
class DenseSurgery:
    """What the pass found: every stored Dense cell (a `z` cell decoding to a value), and,
    where it was asked, the rows that hold no observed cell: how many, and how many of
    those are off the LD panel, so hold nothing at all (ADR 0125 §1)."""

    stored_cells: int
    unobserved_rows: tuple[int, int] | None = None


@dataclass(frozen=True)
class _Plane:
    """A plane the bands write, from column `start` on (a multiple of its shard width)."""

    name: str
    start: int


@dataclass(frozen=True)
class _Band:
    """One band's tables' runs, its added `eaf` share, and its stored cells."""

    tables: dict[str, Run]
    cells: np.ndarray
    exceptions: np.ndarray
    stored: int
    unobserved: tuple[int, int] = (0, 0)


def rekey_run(keys: np.ndarray, values: np.ndarray, maps: DenseMaps) -> Run:
    """A run of a Dense exact-value table re-keyed onto the spliced grid: a kept key
    `v·n + a` becomes `v·n′ + A(a)`, a dropped column's entries leave (spec §6a). `A` is
    monotone, so the run stays sorted."""
    keys = np.asarray(keys, dtype=np.int64)
    mapped = maps.old_to_new[flat_column(keys, maps.n_before)]
    kept = mapped >= 0
    return (flat_key(flat_row(keys[kept], maps.n_before), mapped[kept], maps.n_after),
            np.asarray(values, dtype=np.float32)[kept])


def splice_dense(
    source: Path, staged: Path, maps: DenseMaps, *, added: AddedDense | None,
    grid: list[SplicedColumn], share: ExceptionShare, n_workers: int,
    count_unobserved: bool = False,
) -> DenseSurgery:
    """Rewrite the staged Dense planes, `n` grid and exact-value tables from SOURCE's (and
    an add's), one shard row a band, on up to `n_workers` (module docstring); ``source`` and
    ``staged`` are the two grids. A row whose EAF Baseline the add fills is refused where a
    kept cell of it is coded against one (`_refuse_coded`)."""
    src = release_arrays(source)
    path = staged / "data.zarr"
    dst = store_arrays.open_group_for_write(path, "a")
    layout = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    planes = _planes(src, dst, maps, layout["provenance"]["dense"])
    _prepare_grid(dst, grid, int(src["z"].shape[0]))
    tables = {name: kind for name, kind in _exact_tables().items() if name in src}
    work = _DenseWork(str(source), str(staged), maps, tuple(planes), tuple(tables), tuple(grid),
                      added, count_unobserved)
    bands = _shard_bands(dst, [p.name for p in planes] + ([N_GRID_ARRAY] if grid else []))
    height = max((r1 - r0 for r0, r1 in bands), default=0)
    passed = banded_pass(work, bands, n_workers, what="the splice's Dense surgery",
                         band_bytes=BYTES_PER_CELL * height * max(maps.n_before, maps.n_after),
                         attach=_SourceRuns(src, tables, maps.n_before).take)
    stored, unobserved = _written(passed, path, tables, share)
    return DenseSurgery(stored, unobserved if count_unobserved else None)


def _written(bands: Iterable[_Band], path: Path, tables: Mapping[str, type[SparseExactTable]],
             share: ExceptionShare) -> tuple[int, tuple[int, int]]:
    """The pass's bands folded (`_folded`), each table's runs written into its shard as they
    come and the tables finished; the stored cells and unobserved rows returned. A failure
    leaves no partial shard behind."""
    written = {name: StreamedTable(path, kind, store_arrays.role_for_array_path(name)
                                   or ArrayRole.EXCEPTION_TABLE)
               for name, kind in tables.items()}
    try:
        counts = _folded(bands, written, share)
        group = store_arrays.open_group_for_write(path, "a")
        for table in written.values():
            table.finish(group)
    except BaseException:
        for table in written.values():
            table.discard()
        raise
    return counts


def _planes(src: Any, dst: Any, maps: DenseMaps, recorded: Mapping[str, Any]) -> list[_Plane]:
    """The planes the bands write, each made ready (`_column_target`)."""
    return [_Plane(name, _column_target(src[name], dst, name, maps, recorded))
            for name in sorted(src.array_keys())
            if store_arrays.role_for_array_path(name) in PLANE_ROLES]


def _folded(bands: Iterable[_Band], written: Mapping[str, StreamedTable],
            share: ExceptionShare) -> tuple[int, tuple[int, int]]:
    """Each band's results, in band order: its tables' runs written, its share, stored
    cells and unobserved rows summed; the last two returned."""
    stored, unobserved, off_panel = 0, 0, 0
    for band in bands:
        for name, (keys, values) in band.tables.items():
            written[name].add(keys, values)
        share.cells += band.cells
        share.exceptions += band.exceptions
        stored += band.stored
        unobserved += band.unobserved[0]
        off_panel += band.unobserved[1]
    return stored, (unobserved, off_panel)


def _exact_tables() -> dict[str, type[SparseExactTable]]:
    from opengwasdb.store_reader.encoding.codec import (
        EafExceptionTable,
        SeExceptionTable,
        ZOverflowTable,
    )

    return {kind.index_name: kind for kind in (ZOverflowTable, EafExceptionTable,
                                               SeExceptionTable)}


def _column_target(
    source: Any, group: Any, name: str, maps: DenseMaps, recorded: Mapping[str, Any]
) -> int:
    """Make the staged plane `name` under the recorded `chunk`/`shard` layout clipped to the
    new shape, as `validate` judges it (spec §10a), and return the first column the bands
    write. Where the staged array already has that layout it is resized in place, and only
    the shard columns from the one holding the first moved column on are written: the
    shards before it stay the reflinked source's bytes. Otherwise a fresh array is made,
    and written whole."""
    role = store_arrays.role_for_array_path(name)
    assert role is not None
    shape = (int(source.shape[0]), maps.n_after)
    chunk, shard = recorded["chunk_shape"], recorded["shard_shape"]
    inner = tuple(min(int(c), d) for c, d in zip(chunk, shape, strict=True))
    shards = shard_layout(role, shape, inner_chunk=inner,
                          dense_shard=(int(shard[0]), int(shard[1])))
    held = group[name] if name in group else None
    if held is not None and tuple(held.chunks) == inner and tuple(held.shards or ()) == shards:
        held.resize(shape)
        moved = np.flatnonzero(maps.kept != np.arange(maps.n_kept))
        first = int(moved[0]) if moved.size else maps.n_kept
        return first // shards[1] * shards[1]
    store_arrays.create_array(
        group, name, role, shape=shape, dtype=source.dtype, fill_value=source.fill_value,
        compressor=store_arrays.compressor_of(source), inner_chunk=inner, shards=shards,
        overwrite=True,
    )
    return 0


def _prepare_grid(group: Any, grid: list[SplicedColumn], n_rows: int) -> None:
    """The spliced `n` grid made empty over the copied one, or the copy removed where no
    column is kept (`splice_n`): the bands fill it."""
    from opengwasdb.layouts.dense.sample_size import create_dense_grid

    if N_GRID_ARRAY in group:
        del group[N_GRID_ARRAY]
    if grid:
        create_dense_grid(group, n_rows, len(grid))


def _shard_bands(group: Any, names: list[str]) -> list[tuple[int, int]]:
    """The bands: whole stored shards of rows of every written array (their shard heights'
    least common multiple: one shard row on OGS-00011, 100,000 rows), so that no two
    workers write one shard."""
    step = math.lcm(*(int((group[n].shards or group[n].chunks)[0]) for n in names))
    n_rows = int(group[names[0]].shape[0])
    return [(r0, min(r0 + step, n_rows)) for r0 in range(0, n_rows, step)]


class _SourceRuns:
    """SOURCE's exact tables streamed once, in row order, each band handed its run
    (`TablePages`, as validation and the proof's cell pass stream them)."""

    def __init__(self, group: Any, tables: Mapping[str, type[SparseExactTable]],
                 width: int) -> None:
        from opengwasdb.validation.scans import TablePages

        self.pages = {name: TablePages(group, kind) for name, kind in tables.items()
                      if kind.value_name in group}
        self.width = width

    def take(self, r0: int, r1: int) -> tuple[dict[str, Run]]:
        return ({name: pages.take(r1 * self.width) for name, pages in self.pages.items()},)


class _Held:
    """What one process opened for the pass: SOURCE's and the staged Dense arrays, the
    grids the `n` columns come from, and the staged release's encoding."""

    def __init__(self, work: _DenseWork) -> None:
        self.src = release_arrays(Path(work.source))
        self.dst = store_arrays.open_group_for_write(Path(work.staged) / "data.zarr", "a")
        self.encoding = open_store(Path(work.source)).manifest.encoding
        self.mask = store_arrays.mask_plane(self.src)
        sides = {c.side for c in work.grid}
        self.grids = {side: release_arrays(Path(work.source if side == "source"
                                                else work.increment))[N_GRID_ARRAY]
                      for side in sides}


class _DenseWork(OpensOnce):
    """One band of the Dense surgery, in whichever process runs it (`banded_pass`)."""

    def __init__(self, source: str, staged: str, maps: DenseMaps, planes: tuple[_Plane, ...],
                 tables: tuple[str, ...], grid: tuple[SplicedColumn, ...],
                 added: AddedDense | None, count_unobserved: bool = False) -> None:
        self.source, self.staged, self.maps = source, staged, maps
        self.planes, self.tables, self.grid, self.added = planes, tables, grid, added
        self.increment = "" if added is None else str(added.increment)
        self.count_unobserved = count_unobserved

    def band(self, r0: int, r1: int, runs: Mapping[str, Run] | None = None) -> _Band:
        held: _Held = self.opened(lambda: _Held(self))
        runs = runs or {}
        if self.added is not None:
            self.added.fresh()
        kept = self._written_planes(held, r0, r1)
        if self.grid:
            held.dst[N_GRID_ARRAY][r0:r1] = grid_band(held.grids, list(self.grid), r0, r1)
        tables = {name: self._table(name, runs.get(name), r0, r1) for name in self.tables}
        share = self.added.share if self.added is not None else ExceptionShare.none(0)
        present = self._present(held, kept["z"], tables.get("z_overflow_index"), r0)
        return _Band(tables, share.cells, share.exceptions, int(present.sum()),
                     self._unobserved(held, present, kept, r0, r1))

    def _written_planes(self, held: _Held, r0: int, r1: int) -> dict[str | None, np.ndarray]:
        """Write each plane's band; the whole band returned of those read again from it: `z`,
        `eaf` where a baseline is filled, once no kept cell there is coded (`_refuse_coded`),
        and the mask where the unobserved rows are counted."""
        filled = self._filled(r0, r1)
        whole = {"z", *(["eaf"] if filled is not None else []),
                 *([held.mask] if self.count_unobserved else [])}
        kept: dict[str | None, np.ndarray] = {}
        for plane in self.planes:
            codes = self._plane(held, plane, r0, r1, whole=plane.name in whole)
            if plane.name in whole:
                kept[plane.name] = codes
        if filled is not None:
            _refuse_coded(kept["eaf"][:, :self.maps.n_kept], filled, r0)
        return kept

    def _filled(self, r0: int, r1: int) -> np.ndarray | None:
        """Which of the band's rows take an EAF Baseline from the add; None where none does."""
        filled = None if self.added is None else self.added.filled
        rows = None if filled is None else filled[r0:r1]
        return rows if rows is not None and rows.any() else None

    def _unobserved(self, held: _Held, present: np.ndarray,
                    kept: Mapping[str | None, np.ndarray], r0: int, r1: int) -> tuple[int, int]:
        """The band's rows with no observed cell, and those of them off the panel."""
        if not self.count_unobserved:
            return 0, 0
        if held.mask is None or "on_panel" not in held.src:
            raise ValueError(f"{self.source}: a completed grid holds an imputed mask and on_panel")
        observed = present & (store_arrays.imputed_flags(held.mask, kept[held.mask]) != 1)
        none = ~observed.any(axis=1)
        off = np.asarray(held.src["on_panel"][r0:r1]) != 1
        return int(none.sum()), int((none & off).sum())

    def _plane(self, held: _Held, plane: _Plane, r0: int, r1: int, *, whole: bool) -> np.ndarray:
        """Rows `[r0, r1)` of the spliced plane, written from `plane.start` on: SOURCE's kept
        columns as stored, then an add's. Returned from `plane.start` on, or ``whole``, every
        column, as `z` is for the count."""
        kept, target = self.maps.kept, held.dst[plane.name]
        first = 0 if whole else plane.start
        parts = []
        if first < len(kept):
            lo, hi = int(kept[first]), int(kept[-1]) + 1
            parts.append(np.asarray(held.src[plane.name][r0:r1, lo:hi])[:, kept[first:] - lo])
        if self.added is not None:
            parts.append(np.asarray(self.added.band(plane.name, r0, r1), dtype=target.dtype))
        if not parts:
            return np.empty((r1 - r0, 0), dtype=target.dtype)
        band = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
        if band.shape[1] > plane.start - first:
            target[r0:r1, plane.start:] = band[:, plane.start - first:]
        return band

    def _table(self, name: str, run: Run | None, r0: int, r1: int) -> Run:
        """The band's entries of the spliced table `name`: SOURCE's run re-keyed, and an
        add's, in key order."""
        empty = (np.empty(0, np.int64), np.empty(0, np.float32))
        kept = empty if run is None else rekey_run(run[0], run[1], self.maps)
        if self.added is None:
            return kept
        return merged_entries(kept, self.added.entries(name, r0, r1))

    def _present(self, held: _Held, z: np.ndarray, table: Run | None, r0: int) -> np.ndarray:
        """Which of the band's `z` cells decode to a value, decoded as a reader decodes them,
        with the band's own run of the spliced `z` overflow table."""
        from opengwasdb.store_reader.encoding.codec import (
            StoreDecoder,
            ZOverflowTable,
            positions_row_band,
        )

        overflow = (ZOverflowTable.empty() if table is None
                    else ZOverflowTable(index=table[0], value=table[1]))
        decoded = StoreDecoder(held.encoding, z_overflow=overflow).decode_z(
            z, positions=positions_row_band(r0, self.maps.n_after))
        return np.asarray(np.isfinite(decoded))


def _refuse_coded(codes: np.ndarray, filled: np.ndarray, r0: int) -> None:
    """Refuse a kept cell coded against an EAF Baseline at a row SOURCE has none for, which
    the splice fills: SOURCE cannot decode it, and the filled baseline would give it a
    frequency no source reported (ADR 0125 §4)."""
    from opengwasdb.store_reader.encoding.plan import EAF_ABSENT, EAF_EXCEPTION

    held = codes[filled].astype(np.int64)
    coded = (held != EAF_ABSENT) & (held != EAF_EXCEPTION)
    if coded.any():
        row = r0 + int(np.flatnonzero(filled)[np.argwhere(coded)[0][0]])
        raise AddRefused(
            f"SOURCE holds a residual eaf code at row {row}, where it has no eaf_baseline to "
            f"decode it by, and {int(coded.sum())} such in rows [{r0}, {r0 + len(codes)}): a "
            "filled baseline would invent their frequencies (ADR 0125 §4)")
