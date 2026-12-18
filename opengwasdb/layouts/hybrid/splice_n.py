"""Splice's per-variant N (ADR 0117, #587): the Dense Component's `n` grid and the
Overflow's `n` plane of a spliced Hybrid, and the two encodings that declare them.

A `variant_level` Analysis keeps one grid column and its Overflow segment's N. A splice
keeps each kept Analysis's, under its new index, and appends an add's, as the Increment
holds them; a release left with no such Analysis declares neither (both or neither, as
`hybrid.plan` checks). The grid is copied a stored shard of rows at a time, and the plane
is written by its one writer, `write_sample_size_plane`, from the segments that hold N.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from opengwasdb.layouts.dense.sample_size import create_dense_grid
from opengwasdb.layouts.ragged.zarr_csr import write_sample_size_plane
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY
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


def splice_plane(plan: SplicePlan, staged: Path, new_offsets: np.ndarray) -> None:
    """Write the spliced Overflow `n` plane over the copied one, or remove the copy where
    no Analysis keeps N: each kept `variant_level` Analysis's segment as SOURCE stored it,
    and an add's as the Increment did; every other segment holds the missing code."""
    group = store_arrays.open_group_for_write(staged / "data.zarr" / "ragged", "a")
    if "n" in group:
        del group["n"]
    columns = spliced_columns(plan)
    if not columns:
        return
    codes: dict[int, np.ndarray] = {}
    for side in sorted({c.side for c in columns}):
        ragged = release_arrays(_release(plan, side))["ragged"]
        offsets = np.asarray(ragged["offsets"][:], dtype=np.int64)
        for column in (c for c in columns if c.side == side):
            codes[column.analysis_index] = _segment(ragged, offsets, column.old)
    write_sample_size_plane(group, new_offsets, codes)


def _segment(ragged: Any, offsets: np.ndarray, analysis: int) -> np.ndarray:
    """An Analysis's stored `n` codes; refused where the release keeps a grid column for it
    and no plane, which `validate` refuses too (both or neither)."""
    if "n" not in ragged:
        raise ValueError(
            f"Analysis {analysis} has an `n` grid column and its release no Overflow `n` "
            "plane: a Hybrid keeping N declares both (ADR 0117)"
        )
    return np.asarray(ragged["n"][int(offsets[analysis]):int(offsets[analysis + 1])])


def prove_grid(plan: SplicePlan, staged: Path) -> list[str]:
    """Every kept grid column holds SOURCE's codes, a stored shard of rows at a time, and
    the spliced grid has a column for each kept and added Analysis keeping N and no other
    (§8b's cell proof)."""
    columns = spliced_columns(plan)
    held = release_arrays(staged / "dense")
    if N_GRID_ARRAY not in held:
        return ["Dense n: the spliced release has no grid"] if columns else []
    spliced = held[N_GRID_ARRAY]
    if int(spliced.shape[1]) != len(columns):
        return [f"Dense n: {spliced.shape[1]} grid column(s), not {len(columns)}"]
    return _kept_columns_differ(plan, [c for c in columns if c.side == SOURCE], spliced)


def _kept_columns_differ(plan: SplicePlan, kept: list[SplicedColumn], spliced: Any) -> list[str]:
    """The first band where a kept column's codes are not SOURCE's, if any."""
    source = _grids(plan, kept)
    for r0, r1 in _shard_rows(spliced, int(spliced.shape[0])) if kept else []:
        if not np.array_equal(_band(source, kept, r0, r1),
                              np.asarray(spliced[r0:r1])[:, : len(kept)]):
            return [f"Dense n, rows {r0}-{r1}: a kept column's N differs from the source's"]
    return []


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
