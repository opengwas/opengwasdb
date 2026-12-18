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

**Ownership.** A partition holds its own int64 copy of the cells' coordinates, read-only,
and leaves the caller's arrays as they were, writable: a caller changing its arrays
afterwards, directly or through a view, changes no group, and `CellPartitions` refuses a
writer handed coordinates other than the ones it copied. `ShardGroups` accepts only
arrays it owns and that are read-only; `ShardGroups.of` makes them.

**Bounds.** Partitioning ``n`` cells under one placement whose cells touch ``g`` shards
holds the coordinates' int64 copy (16 bytes a cell), the order (8 a cell) and the starts
(8 a touched shard, and one more); while it is made it also holds at most two int64
cell-length temporaries (the shard keys and their sorted copy, or the keys and the
stable sort's buffer) and the int64 boundaries (8 a touched shard). A `CellPartitions`
adds its own copy of the coordinates and keeps each placement's partition.
`partition_peak_bytes` states the sum, with an allowance for the Python objects and
array headers beside them; nothing in it grows with the array's shape or
its number of shards, however large the coordinates. A group yields its cells' local
coordinates when it is written, and the writer holds one shard's band and one group at a
time. The groups come in shard-key order (row shard, then column shard), the order the
writer has always written them in.

This module is geometry only: it reads an array's ``shape`` and ``shards`` and nothing
else, and imports nothing above `store`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_INT64 = np.dtype(np.int64).itemsize
#: Per cell: the coordinates' int64 copy, rows and columns.
COORDINATE_BYTES_PER_CELL = 2 * _INT64
#: Per cell, kept by each partition: its coordinates' copy and its int64 order.
PARTITION_BYTES_PER_CELL = COORDINATE_BYTES_PER_CELL + _INT64
#: Per touched shard, kept by each partition: its int64 start.
PARTITION_BYTES_PER_GROUP = _INT64
#: Per cell, while a partition is made: two int64 cell-length temporaries.
WORKING_BYTES_PER_CELL = 2 * _INT64
#: Per touched shard, while a partition is made: its int64 boundaries.
WORKING_BYTES_PER_GROUP = _INT64
#: Per placement partitioned: the Python objects and array headers beside the arrays'
#: data (about 1.5 KB measured; #592 review).
OBJECT_BYTES_PER_PLACEMENT = 16 * 1024


def partition_peak_bytes(n_cells: int, groups: Sequence[int], *, cached: bool = False) -> int:
    """The most partitioning ``n_cells`` cells under each placement of ``groups`` (the
    shards each touches) holds at once: the batch's own copy of its coordinates when
    ``cached`` (`CellPartitions`), every partition kept, and one partition's working
    arrays, the largest's, with `OBJECT_BYTES_PER_PLACEMENT` for the objects beside them."""
    own = COORDINATE_BYTES_PER_CELL * n_cells if cached else 0
    kept = sum(PARTITION_BYTES_PER_CELL * n_cells + PARTITION_BYTES_PER_GROUP * (g + 1)
               + OBJECT_BYTES_PER_PLACEMENT for g in groups)
    working = WORKING_BYTES_PER_CELL * n_cells + WORKING_BYTES_PER_GROUP * max(groups, default=0)
    return own + kept + working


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

    def __post_init__(self) -> None:
        for name in ("rows", "cols", "order", "starts"):
            held = getattr(self, name)
            if (not isinstance(held, np.ndarray) or held.dtype != np.int64
                    or not held.flags.owndata or held.flags.writeable):
                raise ValueError(
                    f"shard groups' {name} must be owned, read-only int64 arrays: build them "
                    "with ShardGroups.of"
                )

    @classmethod
    def of(cls, rows: Any, cols: Any, placement: Placement) -> ShardGroups:
        """Partition the cells for ``placement``, from an owned, read-only int64 copy of
        their coordinates; refuse coordinates that are not parallel, whole, or inside its
        shape, each judged by its own value before it is cast."""
        rows, cols = _coordinates(rows, cols, placement)
        if not placement.grouped or not len(rows):
            return cls(placement, rows, cols, _frozen(np.zeros(0, dtype=np.int64)),
                       _frozen(np.zeros(1, dtype=np.int64)))
        order, starts = _partition(rows, cols, placement)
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
    array of one placement is handed the same `ShardGroups`. The batch keeps its own
    read-only copy of the coordinates, so a placement partitioned later sees the cells
    the batch was made with, whatever the caller has done to its arrays since."""

    def __init__(self, rows: Any, cols: Any) -> None:
        rows, cols = _whole_indices(rows, cols)
        self.rows, self.cols = _owned(rows, "row"), _owned(cols, "column")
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


def _frozen(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


def _partition(rows: np.ndarray, cols: np.ndarray, placement: Placement,
               ) -> tuple[np.ndarray, np.ndarray]:
    """The cells' order, shard by shard, and where each shard's run starts (the end
    appended), both owned and read-only. At most two cell-length int64 temporaries live
    at once, and each is released before the next is made (`partition_peak_bytes`)."""
    assert placement.shards is not None
    shard_rows, shard_cols = (max(size, 1) for size in placement.shards)
    n_col_shards = -(-placement.shape[1] // shard_cols)
    if -(-placement.shape[0] // shard_rows) * n_col_shards > np.iinfo(np.int64).max:
        raise OverflowError(
            f"a plane of shape {placement.shape} and shards {placement.shards} has more "
            "shards than an int64 shard key can number"
        )
    keys = rows // shard_rows
    keys *= n_col_shards
    column_shards = cols // shard_cols
    keys += column_shards
    del column_shards
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    del keys
    change = ordered[1:] != ordered[:-1]
    del ordered
    boundaries = np.flatnonzero(change)
    del change
    starts = np.empty(len(boundaries) + 2, dtype=np.int64)
    starts[0], starts[-1] = 0, len(rows)
    np.add(boundaries, 1, out=starts[1:-1])
    del boundaries
    return _frozen(order), _frozen(starts)


def _coordinates(rows: Any, cols: Any, placement: Placement) -> tuple[np.ndarray, np.ndarray]:
    """The cells' coordinates as owned, read-only int64 copies, refused unless one whole
    pair per cell inside a 2-D placement's shape: a coordinate outside it is no cell of
    the array, and an unsigned one past int64 is refused by its own value, not wrapped."""
    rows, cols = _whole_indices(rows, cols)
    if len(placement.shape) == 2:
        for axis, (name, values) in enumerate((("row", rows), ("column", cols))):
            outside = values >= placement.shape[axis]
            if values.dtype.kind == "i":
                outside |= values < 0
            if outside.any():
                raise IndexError(
                    f"cell {name} {int(values[np.flatnonzero(outside)[0]])} is outside "
                    f"0..{placement.shape[axis] - 1}"
                )
            del outside
    return _owned(rows, "row"), _owned(cols, "column")


def _owned(values: np.ndarray, name: str) -> np.ndarray:
    """An owned, read-only int64 copy of ``values``; an unsigned value past int64 refused
    by its own value rather than wrapped."""
    if values.dtype.kind == "u" and values.size and values.max() > np.iinfo(np.int64).max:
        raise IndexError(f"cell {name} {int(values.max())} is outside int64")
    return _frozen(np.array(values, dtype=np.int64))


def _whole_indices(rows: Any, cols: Any) -> tuple[np.ndarray, np.ndarray]:
    """The coordinates as arrays, their dtype as given: one integer pair per cell."""
    rows, cols = np.asarray(rows), np.asarray(cols)
    if rows.ndim != 1 or rows.shape != cols.shape:
        raise ValueError(
            f"cell rows {rows.shape} and columns {cols.shape} are not one coordinate pair "
            "per cell"
        )
    for name, values in (("row", rows), ("column", cols)):
        if values.size and not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"cell {name}s are {values.dtype}, not whole indices")
    return rows, cols
