"""Cells partitioned by the shard they fall in, once per compatible placement (#592).

A cell write to a sharded 2-D array reads each shard the cells touch, patches it in
memory and writes it back whole (`store.arrays.write_shard_groups`): patching cells
through ``vindex`` is a read-modify-write of every shard they touch, invisible to the
whole-shard guard (`require_whole_shard_write`). Which cells fall in which shard depends
on nothing but the cells and the array's **placement**, its shape and its shard shape.
The planes of a Dense Component that address the same cells under one placement (z, SE,
EAF, the imputed mask or r2_pred, and an Increment's ``se_exact``) share one partition:
`CellPartitions` partitions a batch of cells once per placement it is written under and
hands every array of that placement the same `ShardGroups`. An array whose cells are
other coordinates (the narrow ``n`` grid, whose columns are its own) is another batch,
partitioned on its own; two placements that differ in shape or shard are never shared,
whatever their cells.

**Bounds.** Partitioning ``n`` cells is one stable sort of their shard keys: it allocates
the keys, the order, the sorted keys and their boundaries, at most `PARTITION_BYTES_PER_CELL`
bytes a cell and `PARTITION_BYTES_PER_GROUP` a touched shard, and nothing in proportion to
the array's shape or its number of shards, however large the coordinates. A group yields
its cells' local coordinates when it is written, so the writer holds one shard's band and
one group's indices at a time. The groups come in shard-key order (row shard, then column
shard), the order the writer has always written them in.

This module is geometry only: it reads an array's ``shape`` and ``shards`` and nothing
else, and imports nothing above `store`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

#: The most a partition allocates per cell: its int64 shard key, order and sorted keys,
#: the boolean boundary test, and the stable sort's own buffer (half the keys).
PARTITION_BYTES_PER_CELL = 8 + 8 + 8 + 1 + 4
#: The most a partition allocates per touched shard: its int64 start offset.
PARTITION_BYTES_PER_GROUP = 8


class IncompatiblePlacementError(ValueError):
    """Cells partitioned for one placement handed to an array of another."""


@dataclass(frozen=True)
class Placement:
    """Where an array's cells fall: its shape and its shard shape, None if unsharded."""

    shape: tuple[int, ...]
    shards: tuple[int, ...] | None

    @classmethod
    def of(cls, array: Any) -> Placement:
        shards = getattr(array, "shards", None)
        return cls(
            tuple(int(size) for size in array.shape),
            None if shards is None else tuple(int(size) for size in shards),
        )

    @property
    def grouped(self) -> bool:
        """Whether its cells are written a shard at a time: a sharded 2-D array. Any
        other is written directly, which is what the element-capped and whole-array
        policies expect."""
        return self.shards is not None and len(self.shape) == 2


@dataclass(frozen=True)
class ShardGroup:
    """One touched shard: its region, clipped at the array's edge, and the batch
    positions of the cells in it, with their coordinates local to the region."""

    region: tuple[slice, slice]
    positions: np.ndarray
    local_rows: np.ndarray
    local_cols: np.ndarray


@dataclass(frozen=True)
class ShardGroups:
    """A batch of cells ``(rows[i], cols[i])`` partitioned by the shard of
    ``placement`` each falls in: ``order`` lists the batch positions shard by shard,
    ``starts`` where each shard's run begins (with the end appended)."""

    placement: Placement
    rows: np.ndarray
    cols: np.ndarray
    order: np.ndarray
    starts: np.ndarray

    @classmethod
    def of(cls, rows: Any, cols: Any, placement: Placement) -> ShardGroups:
        """Partition the cells for ``placement``; refuse coordinates that are not
        parallel, whole, or inside its shape."""
        rows, cols = _coordinates(rows, cols, placement)
        if not placement.grouped or not len(rows):
            empty = np.zeros(0, dtype=np.int64)
            return cls(placement, rows, cols, empty, np.zeros(1, dtype=np.int64))
        assert placement.shards is not None
        shard_rows, shard_cols = (max(size, 1) for size in placement.shards)
        n_col_shards = -(-placement.shape[1] // shard_cols)
        if -(-placement.shape[0] // shard_rows) * n_col_shards > np.iinfo(np.int64).max:
            raise OverflowError(
                f"a plane of shape {placement.shape} and shards {placement.shards} has more "
                "shards than an int64 shard key can number"
            )
        keys = (rows // shard_rows) * n_col_shards + cols // shard_cols
        order = np.argsort(keys, kind="stable")
        ordered = keys[order]
        del keys
        boundaries = np.flatnonzero(ordered[1:] != ordered[:-1])
        del ordered
        starts = np.concatenate(([0], boundaries + 1, [len(rows)])).astype(np.int64, copy=False)
        return cls(placement, rows, cols, order, starts)

    @property
    def n_cells(self) -> int:
        return len(self.rows)

    def __len__(self) -> int:
        """How many shards the cells touch; 0 for a placement written directly."""
        return len(self.starts) - 1

    def __iter__(self) -> Iterator[ShardGroup]:
        assert self.placement.shards is not None or not len(self)
        for start, stop in zip(self.starts[:-1], self.starts[1:], strict=True):
            positions = self.order[start:stop]
            yield self._group(positions)

    def _group(self, positions: np.ndarray) -> ShardGroup:
        assert self.placement.shards is not None
        shard_rows, shard_cols = (max(size, 1) for size in self.placement.shards)
        rows, cols = self.rows[positions], self.cols[positions]
        r0 = int(rows[0]) // shard_rows * shard_rows
        c0 = int(cols[0]) // shard_cols * shard_cols
        r1 = min(r0 + shard_rows, self.placement.shape[0])
        c1 = min(c0 + shard_cols, self.placement.shape[1])
        return ShardGroup((slice(r0, r1), slice(c0, c1)), positions, rows - r0, cols - c0)

    def require(self, array: Any) -> None:
        """Refuse ``array`` unless its placement is the one these cells were
        partitioned for."""
        found = Placement.of(array)
        if found != self.placement:
            raise IncompatiblePlacementError(
                f"array {getattr(array, 'path', '?')!r}: cells partitioned for shape "
                f"{self.placement.shape} and shards {self.placement.shards} cannot be "
                f"written to one of shape {found.shape} and shards {found.shards}"
            )


class CellPartitions:
    """One batch of cells, partitioned once per placement it is written under: every
    array of one placement is handed the same `ShardGroups`. ``partitions`` counts the
    partitions made, by placement."""

    def __init__(self, rows: Any, cols: Any) -> None:
        self.rows = np.asarray(rows)
        self.cols = np.asarray(cols)
        self._groups: dict[Placement, ShardGroups] = {}

    def of(self, array: Any) -> ShardGroups:
        placement = Placement.of(array)
        held = self._groups.get(placement)
        if held is None:
            held = self._groups[placement] = ShardGroups.of(self.rows, self.cols, placement)
        return held

    def require_cells(self, rows: Any, cols: Any) -> None:
        """Refuse ``(rows, cols)`` unless they are these cells, in this order: a partition
        handed a writer for other cells would put each value in another cell."""
        if not (np.array_equal(self.rows, np.asarray(rows))
                and np.array_equal(self.cols, np.asarray(cols))):
            raise ValueError("cells partitioned for other coordinates than the batch's")

    @property
    def partitions(self) -> dict[Placement, int]:
        """Each placement partitioned for, and how many shards its cells touch."""
        return {placement: len(groups) for placement, groups in self._groups.items()}


def _coordinates(rows: Any, cols: Any, placement: Placement) -> tuple[np.ndarray, np.ndarray]:
    """The cells' coordinates as int64, refused unless one whole pair per cell inside a 2-D
    placement's shape: a coordinate outside it is no cell of the array."""
    rows, cols = _whole_indices(rows, cols)
    if len(placement.shape) == 2:
        for axis, (name, values) in enumerate((("row", rows), ("column", cols))):
            outside = (values < 0) | (values >= placement.shape[axis])
            if outside.any():
                raise IndexError(
                    f"cell {name} {int(values[np.flatnonzero(outside)[0]])} is outside "
                    f"0..{placement.shape[axis] - 1}"
                )
    return rows, cols


def _whole_indices(rows: Any, cols: Any) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.asarray(rows), np.asarray(cols)
    if rows.ndim != 1 or rows.shape != cols.shape:
        raise ValueError(
            f"cell rows {rows.shape} and columns {cols.shape} are not one coordinate pair "
            "per cell"
        )
    for name, values in (("row", rows), ("column", cols)):
        if values.size and not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"cell {name}s are {values.dtype}, not whole indices")
    return rows.astype(np.int64, copy=False), cols.astype(np.int64, copy=False)
