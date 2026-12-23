"""Splice's per-variant N (ADR 0117, #587): the Dense Component's `n` grid and the
Overflow's `n` plane of a spliced Hybrid, and the two encodings that declare them.

A `variant_level` Analysis keeps one grid column and its Overflow segment's N. A splice
keeps each kept Analysis's, under its new index, and appends an add's, as the Increment
holds them; a release left with no such Analysis declares neither (both or neither, as
`hybrid.plan` checks). The grid is copied a stored shard of rows at a time, and the plane
is the one writer's (`write_sample_size_plane`), its kept segments carried in windows of
whole shards across the surgery's workers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from opengwasdb.layouts.dense.sample_size import create_dense_grid
from opengwasdb.layouts.ragged.zarr_csr import (
    analyses_spanning,
    create_sample_size_plane,
    refuse_unsized_codes,
    write_sample_size_region,
)
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.banded_pass import OpensOnce
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MISSING
from opengwasdb.store_reader.release import release_arrays

if TYPE_CHECKING:
    from opengwasdb.layouts.hybrid.splice import SplicePlan

#: The side of a splice a grid column comes from.
SOURCE, INCREMENT = "source", "increment"


@dataclass(frozen=True)
class SplicedColumn:
    """One column of the spliced grid: its Analysis's new index, and where it comes from,
    the `side`'s grid column `column` (whose Analysis is `old` there)."""

    analysis_index: int
    side: str
    column: int
    old: int


def spliced_columns(plan: SplicePlan) -> list[SplicedColumn]:
    """The spliced grid's columns, ascending: SOURCE's kept, then an add's."""
    columns = [
        SplicedColumn(int(plan.analysis_map.old_to_new[old]), SOURCE, j, int(old))
        for j, old in enumerate(_grid_index(plan.source))
        if plan.analysis_map.old_to_new[old] >= 0
    ]
    if plan.add is not None:
        columns += [
            SplicedColumn(plan.n_kept + int(old), INCREMENT, j, int(old))
            for j, old in enumerate(_grid_index(plan.add.path))
        ]
    return columns


def _grid_index(release: Path) -> list[int]:
    grid = open_store(release / "dense").manifest.encoding.n_grid
    return [] if grid is None else [int(a) for a in grid.analysis_index]


def splice_grid(plan: SplicePlan, staged: Path) -> None:
    """Write the spliced Dense grid over the copied one, or remove the copy where no
    column is kept. The Dense axis is the build's (§2), so each row is the source's."""
    group = store_arrays.open_group_for_write(staged / "dense" / "data.zarr", "a")
    if N_GRID_ARRAY in group:
        del group[N_GRID_ARRAY]
    columns = spliced_columns(plan)
    if not columns:
        return
    grids = _grids(plan, columns)
    n_rows = int(grids[SOURCE].shape[0]) if SOURCE in grids else int(grids[INCREMENT].shape[0])
    target = create_dense_grid(group, n_rows, len(columns))
    for r0, r1 in _shard_rows(target, n_rows):
        target[r0:r1] = _band(grids, columns, r0, r1)


def _grids(plan: SplicePlan, columns: list[SplicedColumn]) -> dict[str, Any]:
    """The `n` grid of each side a spliced column comes from."""
    return {side: release_arrays(_release(plan, side) / "dense")[N_GRID_ARRAY]
            for side in {c.side for c in columns}}


def _release(plan: SplicePlan, side: str) -> Path:
    """The release a side's columns come from; an Increment's only where there is an add."""
    if side == SOURCE:
        return plan.source
    if plan.add is None:
        raise ValueError("a spliced column from an Increment, in a splice that adds none")
    return Path(plan.add.path)


def _shard_rows(grid: Any, n_rows: int) -> list[tuple[int, int]]:
    step = int(grid.shards[0] if grid.shards else grid.chunks[0])
    return [(r0, min(r0 + step, n_rows)) for r0 in range(0, n_rows, step)]


def _band(grids: dict[str, Any], columns: list[SplicedColumn], r0: int, r1: int) -> np.ndarray:
    """Rows `[r0, r1)` of the spliced columns, each side's band read once."""
    bands = {side: np.asarray(grid[r0:r1]) for side, grid in grids.items()}
    return np.stack([bands[c.side][:, c.column] for c in columns], axis=1)


def splice_plane(
    plan: SplicePlan, staged: Path, offsets: np.ndarray, new_offsets: np.ndarray, *,
    n_workers: int = 1, segment_read: int,
) -> None:
    """Write the spliced Overflow `n` plane over the copied one, or remove the copy where
    no Analysis keeps N: each kept `variant_level` Analysis's segment as SOURCE stored it,
    and an add's as the Increment did; every other segment holds the missing code.

    SOURCE's `offsets` give its segments, `new_offsets` the spliced ones, the kept first.
    The kept segments are carried in windows of whole output shards across ``n_workers``
    forked workers (`_CarriedN`), at most ``segment_read`` codes a window, as every other
    sequence is (`splice.carry_segments`): SOURCE's plane is read once, never an Analysis
    at a time, and no window holds more than its own codes (#599 final review). The plane
    is the one writer's (`write_sample_size_plane`), byte for byte: created by it, and
    refused as it refuses a segment."""
    group = store_arrays.open_group_for_write(staged / "data.zarr" / "ragged", "a")
    if "n" in group:
        del group["n"]
    columns = spliced_columns(plan)
    if not columns:
        return
    carried = np.zeros(len(offsets) - 1, dtype=bool)
    carried[[c.old for c in columns if c.side == SOURCE]] = True
    if carried.any():
        _require_plane(release_arrays(plan.source)["ragged"], int(np.flatnonzero(carried)[0]))
    kept_total, total = int(new_offsets[plan.n_kept]), int(new_offsets[-1])
    target = create_sample_size_plane(group, total)
    work = _CarriedN(str(plan.source), str(staged), np.asarray(offsets, dtype=np.int64),
                     np.asarray(new_offsets[:plan.n_kept + 1], dtype=np.int64),
                     np.asarray(plan.analysis_map.kept), carried)
    _carry_kept(work, shard_windows_step(target, kept_total, n_workers, segment_read),
                kept_total, n_workers)
    if total > kept_total:
        write_sample_size_region(target, new_offsets, _added_codes(plan, columns),
                                 kept_total, total)


def _added_codes(plan: SplicePlan, columns: list[SplicedColumn]) -> dict[int, np.ndarray]:
    """An add's segments that keep N, by spliced `analysis_index`, as the Increment holds
    them: an Increment's Overflow is written whole after the kept, as its other sequences
    are (`AddedOverflow.values`)."""
    added = [c for c in columns if c.side == INCREMENT]
    if not added:
        return {}
    ragged = release_arrays(_release(plan, INCREMENT))["ragged"]
    offsets = np.asarray(ragged["offsets"][:], dtype=np.int64)
    return {c.analysis_index: _segment(ragged, offsets, c.old) for c in added}


def _carry_kept(work: _CarriedN, step: int, kept_total: int, n_workers: int) -> None:
    """The kept segments' `[0, kept_total)` of the spliced plane, a window of ``step``
    rows a band, across ``n_workers`` forked workers."""
    from opengwasdb.store.banded_pass import banded_pass

    windows = [(lo, min(lo + step, kept_total)) for lo in range(0, kept_total, step)]
    for _ in banded_pass(work, windows, n_workers, what="the Overflow's `n` carried",
                         band_bytes=2 * np.dtype(np.uint32).itemsize * step):
        pass


def shard_windows_step(target: Any, total: int, n_workers: int, segment_read: int) -> int:
    """The rows of one window of a sequence carried into ``target``: whole output shards,
    at most ``segment_read`` rows, and a window for each worker (`carry_segments`)."""
    shard = max(int((target.shards or target.chunks)[0]), 1)
    return shard * max(1, min(segment_read, -(-total // max(1, n_workers))) // shard)


@dataclass(frozen=True)
class _CarriedN(OpensOnce):
    """One window of `splice_plane`'s kept segments: the spliced plane's `[lo, hi)`, each
    kept Analysis's codes that keep N read from SOURCE's plane, the missing code for every
    other, written whole, its shards no other window's."""

    source: str
    staged: str
    offsets: np.ndarray
    new_offsets: np.ndarray
    kept: np.ndarray
    carried: np.ndarray

    def band(self, lo: int, hi: int) -> None:
        source, target = self.opened(self._open)
        out = np.full(hi - lo, N_MISSING, dtype=np.uint32)
        for new in analyses_spanning(self.new_offsets, lo, hi, len(self.kept)):
            old = int(self.kept[new])
            if not self.carried[old]:
                continue
            seg_lo = max(lo, int(self.new_offsets[new]))
            seg_hi = min(hi, int(self.new_offsets[new + 1]))
            start = int(self.offsets[old]) + seg_lo - int(self.new_offsets[new])
            codes = np.asarray(source[start:start + seg_hi - seg_lo])
            refuse_unsized_codes(new, codes)
            out[seg_lo - lo:seg_hi - lo] = codes
        target[lo:hi] = out

    def _open(self) -> tuple[Any, Any]:
        group = store_arrays.open_group_for_write(Path(self.staged) / "data.zarr" / "ragged",
                                                  "a")
        return release_arrays(Path(self.source))["ragged"]["n"], group["n"]


def _require_plane(ragged: Any, analysis: int) -> None:
    """Refuse a release that keeps a grid column for ``analysis`` and no Overflow `n`
    plane of `uint32` codes, which `validate` refuses too (both or neither)."""
    if "n" not in ragged:
        raise ValueError(
            f"Analysis {analysis} has an `n` grid column and its release no Overflow `n` "
            "plane: a Hybrid keeping N declares both (ADR 0117)"
        )
    if ragged["n"].dtype != np.uint32:
        raise ValueError(
            f"analysis_index {analysis}'s n codes are {ragged['n'].dtype}, not the uint32 "
            "codes encode_sample_sizes makes of whole counts; a float N would be cast, "
            "not coded"
        )


def _segment(ragged: Any, offsets: np.ndarray, analysis: int) -> np.ndarray:
    """An Analysis's stored `n` codes; refused where the release keeps a grid column for it
    and no plane, which `validate` refuses too (both or neither)."""
    _require_plane(ragged, analysis)
    return np.asarray(ragged["n"][int(offsets[analysis]):int(offsets[analysis + 1])])


@dataclass(frozen=True)
class KeptGrid:
    """What §8b's cell proof compares of the `n` grid (`kept_grid`): SOURCE's grid column of
    each kept spliced column, in order, and the spliced grid's stored shard height, the
    rows a difference is named by."""

    columns: tuple[int, ...]
    shard_rows: int


def kept_grid(plan: SplicePlan, staged: Path) -> tuple[list[str], KeptGrid | None]:
    """The spliced grid held to its columns (§8b's cell proof): a column for each kept and
    added Analysis keeping N and no other, or the differences; and, where there are kept
    columns to compare row by row, which (`splice_cells` compares them in its one pass)."""
    columns = spliced_columns(plan)
    held = release_arrays(staged / "dense")
    if N_GRID_ARRAY not in held:
        return (["Dense n: the spliced release has no grid"] if columns else []), None
    spliced = held[N_GRID_ARRAY]
    if int(spliced.shape[1]) != len(columns):
        return [f"Dense n: {spliced.shape[1]} grid column(s), not {len(columns)}"], None
    kept = tuple(c.column for c in columns if c.side == SOURCE)
    step = int(spliced.shards[0] if spliced.shards else spliced.chunks[0])
    return [], KeptGrid(kept, step) if kept else None


def stamp_sample_size_encodings(
    plan: SplicePlan, data: dict[str, Any], *, root: bool
) -> None:
    """The root's `encoding.n` and the Dense Component's `encoding.n_grid`, as the spliced
    release holds them."""
    columns = spliced_columns(plan)
    encoding = data["encoding"]
    name = "n" if root else "n_grid"
    if not columns:
        encoding.pop(name, None)
    elif root:
        encoding[name] = {"kind": "uint32"}
    else:
        encoding[name] = {"kind": "uint32",
                          "analysis_index": [c.analysis_index for c in columns]}
