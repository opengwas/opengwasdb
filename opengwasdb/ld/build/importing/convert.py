"""A legacy A1-signed Pan-UKB LD Store converted once to a CPRA LD Store (#532, ADR 0111).

The owner ruled on 1 December 2026 that Pan-UKB EUR is converted, not reimported. A converted
Store is a source import in identity: its rows are the importer's own (`run._plan`: the span
lift, Byte Genome normalisation, collisions and displacement), and every code is either the
donor's, re-signed once from its A1 to the CPRA's ALT, or computed from a verified source part
through the importer's matrix owners (`matrix.MatrixSource`, `matrix.correlation`).

This half compares the donor's axis with the import's, by source matrix row (`compare_axes`):
the rows each holds alone, and the shared pairs whose distance crosses the Near Band or the Far
radius when positions move. A shared pair entering the radius from outside it was never measured
by the donor, and needs the source; one moving from Far into the Near Band needs it only if the
donor holds no Far code for it (a Bound). A target-only row needs the source for every pair in
its radius, and its diagonal before it is admitted. Each need is a block pair of the source
BlockMatrix, deduplicated before it is named as a part (`part_names`)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from opengwasdb.ld.build.importing.matrix import IntArray

Block = tuple[int, int]

#: The shared pairs whose band changes, in the order a report lists them; the first two need
#: source parts (the second only where the donor holds no Far code).
CROSSINGS: Final = (
    "old_outside_target_inside",
    "old_far_target_near",
    "old_inside_target_outside",
    "old_near_target_far",
)
ENTERING: Final = CROSSINGS[:2]


@dataclass(frozen=True)
class Axis:
    """One chromosome's rows in Store order: each row's source matrix row and GRCh38 position."""

    source_row: IntArray
    position: IntArray


@dataclass(frozen=True)
class Comparison:
    """The donor and target axes of one chromosome, compared (`compare_axes`).

    `target_only` are target rows; `crossings[name]` holds target row pairs (i < j) of each
    class in `CROSSINGS`. `blocks` holds source block pairs (lower block first): `source_only`
    for every pair of a target-only row within far_bp and both its endpoints' diagonals,
    `diagonal_qc` for those rows' own diagonals, and one entry per class in `ENTERING`."""

    shared: int
    target_only: IntArray
    donor_only: int
    source_only_pairs: int
    crossings: dict[str, IntArray]
    blocks: dict[str, set[Block]]

    def lower(self) -> set[Block]:
        """The blocks every conversion reads: target-only diagonals and pairs entering far_bp."""
        return self.blocks["diagonal_qc"] | self.blocks["old_outside_target_inside"]

    def upper(self) -> set[Block]:
        """The blocks a conversion may read: every target-only pair, every entering pair."""
        return self.blocks["source_only"] | self.blocks[ENTERING[0]] | self.blocks[ENTERING[1]]


def compare_axes(
    donor: Axis, target: Axis, *, near_bp: int, far_bp: int, block_size: int
) -> Comparison:
    """Compare one chromosome's donor and target axes by source row (module docstring).

    Shared pairs are visited only around a shifted row, within the widest shift of the
    Near Band and far_bp boundaries; a shift as wide as the Near Band is refused, never
    approximated. Rows out of position order are refused."""
    for name, axis in (("donor", donor), ("target", target)):
        if np.any(np.diff(axis.position) < 0):
            raise ValueError(f"{name} rows are not in position order")
    _, donor_at, target_at = np.intersect1d(
        donor.source_row, target.source_row, assume_unique=True, return_indices=True
    )
    only = np.ones(len(target.source_row), dtype=bool)
    only[target_at] = False
    target_only = np.flatnonzero(only)
    blocks = target.source_row // block_size
    pairs, source_only = _source_only(target.position, blocks, target_only, far_bp)
    order = np.argsort(target_at)
    shared_rows = target_at[order]
    crossings = _crossings(
        donor.position[donor_at[order]], target.position[shared_rows], (near_bp, far_bp)
    )
    crossings = {name: shared_rows[found] for name, found in crossings.items()}
    found = {"source_only": source_only, "diagonal_qc": _diagonals(blocks[target_only])}
    for name in ENTERING:
        found[name] = _pair_blocks(blocks, crossings[name])
    return Comparison(
        len(target_at),
        target_only,
        len(donor.source_row) - len(target_at),
        pairs,
        crossings,
        found,
    )


def _diagonals(blocks: IntArray) -> set[Block]:
    return {(int(b), int(b)) for b in np.unique(blocks)}


def _pair_blocks(blocks: IntArray, pairs: IntArray) -> set[Block]:
    """Each pair's block pair and both its endpoints' diagonal blocks."""
    found: set[Block] = set()
    for i, j in pairs:
        a, b = sorted((int(blocks[i]), int(blocks[j])))
        found.update({(a, b), (a, a), (b, b)})
    return found


def _source_only(
    position: IntArray, blocks: IntArray, rows: IntArray, far_bp: int
) -> tuple[int, set[Block]]:
    """The pairs of target-only `rows` within far_bp, counted once each, and their blocks.

    Blocks come from the runs of one block id along the target order, so no pair is listed."""
    left = np.searchsorted(position, position[rows] - far_bp, side="left")
    right = np.searchsorted(position, position[rows] + far_bp, side="right")
    runs = np.r_[0, np.flatnonzero(np.diff(blocks)) + 1]
    run_blocks = blocks[runs]
    lo = np.searchsorted(runs, left, side="right") - 1
    hi = np.searchsorted(runs, right - 1, side="right") - 1
    found: set[Block] = set()
    for i, j, k in zip(rows, lo, hi, strict=True):
        a = int(blocks[i])
        for other in np.unique(run_blocks[j : k + 1]):
            b = int(other)
            found.update({(min(a, b), max(a, b)), (a, a), (b, b)})
    own = position[rows]
    both = np.searchsorted(own, own + far_bp, side="right")
    both -= np.searchsorted(own, own - far_bp, side="left")
    twice = int(both.sum()) - len(rows)
    return int((right - left).sum()) - len(rows) - twice // 2, found


def _crossings(old: IntArray, new: IntArray, distances: tuple[int, int]) -> dict[str, IntArray]:
    """The shared pairs (indices into `old`/`new`, i < j) whose band changes, by class.

    Only a pair with a shifted endpoint can change; its new distance is within the shifts'
    span of each boundary, so only those windows of the target order are visited."""
    near_bp, _ = distances
    change = new - old
    shifted = change != 0
    found: dict[str, list[IntArray]] = {name: [] for name in CROSSINGS}
    if not shifted.any():
        return {name: np.empty((0, 2), dtype=np.int64) for name in CROSSINGS}
    span = int(change.max() - change.min())
    if span >= near_bp:
        raise ValueError(
            f"shared rows shift by up to {span:,} bp against each other, as wide as the Near "
            f"Band ({near_bp:,} bp): the boundary windows cannot bound the pairs that cross"
        )
    for row in np.flatnonzero(shifted):
        for name, pairs in _row_crossings(old, new, shifted, int(row), span, distances).items():
            found[name].append(pairs)
    return {
        name: np.concatenate(parts) if parts else np.empty((0, 2), dtype=np.int64)
        for name, parts in found.items()
    }


def _row_crossings(
    old: IntArray,
    new: IntArray,
    shifted: npt.NDArray[np.bool_],
    row: int,
    span: int,
    distances: tuple[int, int],
) -> dict[str, IntArray]:
    """One shifted row's crossing pairs; a pair of two shifted rows is the lower row's."""
    near_bp, far_bp = distances
    result: dict[str, IntArray] = {}
    for radius, enter, leave in (
        (near_bp, "old_far_target_near", "old_near_target_far"),
        (far_bp, "old_outside_target_inside", "old_inside_target_outside"),
    ):
        partner = _window(new, int(new[row]), radius, span)
        partner = partner[~shifted[partner] | (partner > row)]
        before = np.abs(old[row] - old[partner])
        after = np.abs(new[row] - new[partner])
        closer = (before > radius) & (after <= radius)
        farther = (before <= radius) & (after > radius)
        if radius == near_bp:
            closer &= before <= far_bp
            farther &= after <= far_bp
        result[enter] = _ordered(row, partner[closer])
        result[leave] = _ordered(row, partner[farther])
    return result


def _window(position: IntArray, center: int, radius: int, span: int) -> IntArray:
    """The rows within `span` of `radius` from `center`, on either side."""
    lo = np.searchsorted(position, [center - radius - span, center + radius - span], side="left")
    hi = np.searchsorted(position, [center - radius + span, center + radius + span], side="right")
    rows: IntArray = np.r_[lo[0] : hi[0], lo[1] : hi[1]].astype(np.int64)
    return rows


def _ordered(row: int, partners: IntArray) -> IntArray:
    pairs = np.empty((len(partners), 2), dtype=np.int64)
    pairs[:, 0] = np.minimum(row, partners)
    pairs[:, 1] = np.maximum(row, partners)
    return pairs


def part_names(parts: dict[Block, str], blocks: Iterable[Block]) -> tuple[set[str], list[Block]]:
    """The deduplicated part names of `blocks` (either order), and the blocks the source never
    allocated, which are refused by whoever needs them: never read as zeros."""
    wanted = {(min(a, b), max(a, b)) for a, b in blocks}
    unallocated = sorted(block for block in wanted if block not in parts)
    return {parts[block] for block in wanted if block in parts}, unallocated
