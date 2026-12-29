"""Splice's per-variant N (ADR 0117, #587): the Dense Component's `n` grid and the
Overflow's `n` plane of a spliced Hybrid, and the two encodings that declare them.

A `variant_level` Analysis keeps one grid column and its Overflow segment's N. A splice
keeps each kept Analysis's, under its new index, and appends an add's, as the Increment
holds them; a release left with no such Analysis declares neither (both or neither, as
`hybrid.plan` checks). The grid is copied a stored shard of rows at a time, and the plane
is the one writer's (`write_sample_size_plane`), kept and added segments alike carried in
windows of whole shards across the surgery's workers, each input chunk read once.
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
)
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.banded_pass import OpensOnce
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MISSING
from opengwasdb.store_reader.release import release_arrays

if TYPE_CHECKING:
    from opengwasdb.splice.release import SplicePlan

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
        for j, old in enumerate(_grid_index(plan.grid(plan.source)))
        if plan.analysis_map.old_to_new[old] >= 0
    ]
    if plan.add is not None:
        columns += [
            SplicedColumn(plan.n_kept + int(old), INCREMENT, j, int(old))
            for j, old in enumerate(_grid_index(plan.grid(plan.add.path)))
        ]
    return columns


def _grid_index(component: Path) -> list[int]:
    grid = open_store(component).manifest.encoding.n_grid
    return [] if grid is None else [int(a) for a in grid.analysis_index]


def splice_grid(plan: SplicePlan, staged: Path) -> None:
    """Write the spliced Dense grid over the copied one, or remove the copy where no
    column is kept. The Dense axis is the build's (§2), so each row is the source's."""
    group = store_arrays.open_group_for_write(plan.grid(staged) / "data.zarr", "a")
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
    return {side: release_arrays(plan.grid(_release(plan, side)))[N_GRID_ARRAY]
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

    SOURCE's `offsets` give its segments, `new_offsets` the spliced ones, the kept first
    and an add's after them. The whole plane, kept rows and added alike, is written in
    windows of whole output shards across ``n_workers`` forked workers, at most
    ``segment_read`` codes a window (`_SplicedN`), as every other sequence is
    (`splice.release.carry_segments`). A window reads each side's codes as runs, the segments that
    share a chunk one read (`chunk_runs`), and a chunk two windows read is read once, by
    the parent, before the workers fork (`_shared_chunks`): each chunk of each side's plane
    is read once. A side's plane is opened only where an Analysis of it keeps N, so a
    SOURCE keeping none gains the plane from an add (#599 final review 2). The plane is
    the one writer's (`write_sample_size_plane`), byte for byte: created by it, and each
    segment refused as it refuses one."""
    from opengwasdb.store.banded_pass import banded_pass

    group = store_arrays.open_group_for_write(staged / "data.zarr" / "ragged", "a")
    if "n" in group:
        del group["n"]
    columns = spliced_columns(plan)
    if not columns:
        return
    layout = _NLayout.of(plan, columns, offsets, new_offsets)
    total = int(layout.new_offsets[-1])
    target = create_sample_size_plane(group, total)
    step = shard_windows_step(target, total, n_workers, segment_read)
    windows = [(lo, min(lo + step, total)) for lo in range(0, total, step)]
    work = _SplicedN(str(staged), layout, {})
    work = _SplicedN(work.staged, layout, _shared_chunks(work, windows))
    for _ in banded_pass(work, windows, n_workers, what="the Overflow's `n` spliced",
                         band_bytes=3 * np.dtype(np.uint32).itemsize * step):
        pass


def shard_windows_step(target: Any, total: int, n_workers: int, segment_read: int) -> int:
    """The rows of one window of a sequence carried into ``target``: whole output shards,
    at most ``segment_read`` rows, and a window for each worker (`carry_segments`)."""
    shard = max(int((target.shards or target.chunks)[0]), 1)
    return shard * max(1, min(segment_read, -(-total // max(1, n_workers))) // shard)


def chunk_runs(lo: np.ndarray, hi: np.ndarray, chunk: int) -> np.ndarray:
    """Intervals ``[lo, hi)`` as runs of rows, those sharing a chunk of ``chunk`` rows one:
    each run read once reads each chunk the intervals touch once."""
    if not len(lo):
        return np.empty((0, 2), dtype=np.int64)
    order = np.argsort(lo, kind="stable")
    lo, hi = lo[order], hi[order]
    reach = np.maximum.accumulate(hi)
    begins = np.ones(len(lo), dtype=bool)
    begins[1:] = lo[1:] // chunk > (reach[:-1] - 1) // chunk
    at = np.flatnonzero(begins)
    return np.stack([lo[at], np.maximum.reduceat(hi, at)], axis=1).astype(np.int64)


@dataclass(frozen=True)
class _NLayout:
    """Where each spliced Analysis's `n` codes come from: its side's plane (`paths`, by
    side), the row there of its segment's first code (`start`), and whether it keeps N
    (`carried`); the spliced `new_offsets`, and each side's plane's inner chunk rows."""

    paths: dict[str, str]
    side: np.ndarray
    start: np.ndarray
    carried: np.ndarray
    new_offsets: np.ndarray
    chunks: dict[str, int]

    @classmethod
    def of(cls, plan: SplicePlan, columns: list[SplicedColumn], offsets: np.ndarray,
           new_offsets: np.ndarray) -> _NLayout:
        n_after = len(new_offsets) - 1
        side = np.zeros(n_after, dtype=np.int8)
        start = np.zeros(n_after, dtype=np.int64)
        kept = np.asarray(plan.analysis_map.kept, dtype=np.int64)
        start[:plan.n_kept] = np.asarray(offsets, dtype=np.int64)[kept]
        carried = np.zeros(n_after, dtype=bool)
        carried[[c.analysis_index for c in columns]] = True
        sides = [SOURCE]
        if n_after > plan.n_kept:
            side[plan.n_kept:] = 1
            added = release_arrays(_release(plan, INCREMENT))["ragged"]
            start[plan.n_kept:] = np.asarray(added["offsets"][:-1], dtype=np.int64)
            sides.append(INCREMENT)
        paths, chunks = {}, {}
        for i, name in enumerate(sides):
            keeping = np.flatnonzero(carried & (side == i))
            if not len(keeping):
                continue  # this side's plane, which it may not have, is never opened
            ragged = release_arrays(_release(plan, name))["ragged"]
            old = (int(kept[keeping[0]]) if name == SOURCE
                   else int(keeping[0]) - plan.n_kept)
            _require_plane(ragged, old)
            paths[name] = str(_release(plan, name))
            chunks[name] = int(ragged["n"].chunks[0])
        return cls(paths, side, start, carried, np.asarray(new_offsets, dtype=np.int64),
                   chunks)

    def reads(self, lo: int, hi: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Window ``[lo, hi)``'s reads, by side: each member, ``(analysis, input lo, input
        hi, output lo)``, and the runs that read them (`chunk_runs`)."""
        n = len(self.new_offsets) - 1
        spanning = np.asarray(list(analyses_spanning(self.new_offsets, lo, hi, n)),
                              dtype=np.int64)
        spanning = spanning[self.carried[spanning]] if len(spanning) else spanning
        out_lo = np.maximum(lo, self.new_offsets[spanning])
        out_hi = np.minimum(hi, self.new_offsets[spanning + 1])
        in_lo = self.start[spanning] + out_lo - self.new_offsets[spanning]
        members = np.stack([spanning, in_lo, in_lo + out_hi - out_lo, out_lo], axis=1)
        members = members[out_hi > out_lo]
        found = {}
        for i, name in enumerate((SOURCE, INCREMENT)):
            mine = members[self.side[members[:, 0]] == i] if len(members) else members
            if len(mine):
                found[name] = (mine, chunk_runs(mine[:, 1], mine[:, 2], self.chunks[name]))
        return found


#: The chunks two windows read, read once by the parent: by side, by chunk, its codes.
_Handed = dict[str, dict[int, np.ndarray]]


def _shared_chunks(work: _SplicedN, windows: list[tuple[int, int]]) -> _Handed:
    """Each input chunk two of ``windows`` read, read here, once, before the workers fork,
    and inherited by them: without it a chunk at a window's edge is read by both."""
    from concurrent.futures import ThreadPoolExecutor

    first: dict[tuple[str, int], int] = {}
    shared: set[tuple[str, int]] = set()
    for i, (lo, hi) in enumerate(windows):
        for name, (_, runs) in work.layout.reads(lo, hi).items():
            size = work.layout.chunks[name]
            for a, b in runs.tolist():
                for chunk in range(a // size, (b - 1) // size + 1):
                    if first.setdefault((name, chunk), i) != i:
                        shared.add((name, chunk))
    handed: _Handed = {}
    planes = {name: release_arrays(Path(path))["ragged"]["n"]
              for name, path in work.layout.paths.items()}

    def read(key: tuple[str, int]) -> np.ndarray:
        name, chunk = key
        size = work.layout.chunks[name]
        return np.asarray(planes[name][chunk * size:(chunk + 1) * size])

    keys = sorted(shared)
    with ThreadPoolExecutor(max_workers=_SHARED_READERS) as pool:
        for (name, chunk), codes in zip(keys, pool.map(read, keys), strict=True):
            handed.setdefault(name, {})[chunk] = codes
    return handed


#: The threads `_shared_chunks` reads in.
_SHARED_READERS = 16


@dataclass(frozen=True)
class _SplicedN(OpensOnce):
    """One window of `splice_plane`: the spliced plane's `[lo, hi)`, each Analysis keeping
    N read from its side's plane as runs, a chunk the parent read (`handed`) taken from it,
    the missing code for every other Analysis, written whole, its shards no other
    window's."""

    staged: str
    layout: _NLayout
    handed: _Handed

    def band(self, lo: int, hi: int) -> None:
        planes, target = self.opened(self._open)
        out = np.full(hi - lo, N_MISSING, dtype=np.uint32)
        for name, (members, runs) in self.layout.reads(lo, hi).items():
            read = [self._read(planes[name], name, int(a), int(b)) for a, b in runs.tolist()]
            at = np.searchsorted(runs[:, 0], members[:, 1], side="right") - 1
            for (analysis, a, b, o), r in zip(members.tolist(), at.tolist(), strict=True):
                codes = read[r][a - int(runs[r, 0]):b - int(runs[r, 0])]
                refuse_unsized_codes(analysis, codes)
                out[o - lo:o - lo + b - a] = codes
        target[lo:hi] = out

    def _read(self, plane: Any, name: str, a: int, b: int) -> np.ndarray:
        """Rows ``[a, b)`` of a side's plane: the chunks the parent read from `handed`, the
        rest in runs of consecutive chunks."""
        size, handed = self.layout.chunks[name], self.handed.get(name, {})
        parts, c = [], a // size
        while c * size < b:
            if c in handed:
                lo = max(a, c * size)
                parts.append(handed[c][lo - c * size:min(b, (c + 1) * size) - c * size])
                c += 1
                continue
            d = c
            while (d + 1) * size < b and d + 1 not in handed:
                d += 1
            parts.append(np.asarray(plane[max(a, c * size):min(b, (d + 1) * size)]))
            c = d + 1
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    def _open(self) -> tuple[dict[str, Any], Any]:
        group = store_arrays.open_group_for_write(Path(self.staged) / "data.zarr" / "ragged",
                                                  "a")
        return ({name: release_arrays(Path(path))["ragged"]["n"]
                 for name, path in self.layout.paths.items()}, group["n"])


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
    held = release_arrays(plan.grid(staged))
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
    """A Hybrid root's `encoding.n` (``root``) and the grid's own `encoding.n_grid`, as the
    spliced release holds them. A Dense release's one manifest is its grid's."""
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
