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
from ogquery.ld.format.geometry import stop_within

from opengwasdb.ld.build.importing.donor import BOUND, FAR, NEAR, DonorChromosome
from opengwasdb.ld.build.importing.matrix import FloatArray, IntArray, MatrixSource, correlation
from opengwasdb.ld.build.importing.run import Rows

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
    pairs, source_only = source_only_blocks(target.position, blocks, target_only, far_bp)
    order = np.argsort(target_at)
    shared_rows = target_at[order]
    crossings = _crossings(
        donor.position[donor_at[order]], target.position[shared_rows], (near_bp, far_bp)
    )
    crossings = {name: shared_rows[found] for name, found in crossings.items()}
    found = {"source_only": source_only, "diagonal_qc": _diagonals(blocks[target_only])}
    for name in ENTERING:
        found[name] = pair_blocks(blocks, crossings[name])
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


def pair_blocks(blocks: IntArray, pairs: IntArray) -> set[Block]:
    """Each pair's block pair and both its endpoints' diagonal blocks."""
    found: set[Block] = set()
    for i, j in pairs:
        found |= _with_diagonals(int(blocks[i]), int(blocks[j]))
    return found


def repair_pairs(name: str, pairs: object, rows: int) -> IntArray:
    """A plan's repair pairs as target row pairs (i, j), refused unless each is i < j within
    the chromosome's `rows`: a reversed or out-of-range pair would be read past, never repaired
    (`Recoder`'s lookup ranges over i < j)."""
    found = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    bad = (found[:, 0] < 0) | (found[:, 0] >= found[:, 1]) | (found[:, 1] >= rows)
    if bad.any():
        raise ValueError(
            f"chromosome {name}: repair pair {found[bad][0].tolist()} is not a pair i < j of its "
            f"{rows} rows, and {int(bad.sum()) - 1} more: the plan is refused"
        )
    return found


def _with_diagonals(a: int, b: int) -> set[Block]:
    """Blocks a and b's block pair, lower block first, and both their diagonal blocks: what a
    pair across them reads (its covariance and both its rows' variances)."""
    return {(min(a, b), max(a, b)), (a, a), (b, b)}


def source_only_blocks(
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
            found |= _with_diagonals(a, int(other))
    own = position[rows]
    both = np.searchsorted(own, own + far_bp, side="right")
    both -= np.searchsorted(own, own - far_bp, side="left")
    twice = int(both.sum()) - len(rows)
    return int((right - left).sum()) - len(rows) - twice // 2, found


def _crossings(old: IntArray, new: IntArray, distances: tuple[int, int]) -> dict[str, IntArray]:
    """The shared pairs (indices into `old`/`new`, i < j) whose band changes, by class.

    Only a pair with a shifted endpoint can change; its new distance is within the shifts'
    span of each boundary, so only those windows of the target order are visited."""
    change = new - old
    shifted = change != 0
    found: dict[str, list[IntArray]] = {name: [np.empty((0, 2), np.int64)] for name in CROSSINGS}
    if shifted.any():
        span = _span(change, distances[0])
        for row in np.flatnonzero(shifted):
            for name, pairs in _row_crossings(old, new, shifted, int(row), span, distances).items():
                found[name].append(pairs)
    return {name: np.concatenate(parts) for name, parts in found.items()}


def _span(change: IntArray, near_bp: int) -> int:
    """How far shared rows move against each other; as wide as the Near Band is refused."""
    span = int(change.max() - change.min())
    if span >= near_bp:
        raise ValueError(
            f"shared rows shift by up to {span:,} bp against each other, as wide as the Near "
            f"Band ({near_bp:,} bp): the boundary windows cannot bound the pairs that cross"
        )
    return span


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


@dataclass(frozen=True)
class Recoding:
    """What one chromosome's r is made from: the target rows (positions and source rows, in
    Store order), each one's donor row (−1 where the donor lacks it) and historical sign, the
    donor, the source, and the shared pairs planned for the source (`planned`: target pairs
    i < j entering far_bp, and Bounds entering the Near Band)."""

    position: IntArray
    source_row: IntArray
    donor_row: IntArray
    sign: IntArray
    donor: DonorChromosome
    matrix: MatrixSource
    planned: IntArray
    scale: int
    far_bp: int


class Recoder:
    """A converted chromosome's r, block by block, as `StoreWriter.cut` takes it.

    A shared pair's r is the donor's code re-signed for ALT (`code × s_i × s_j / scale`, so it
    quantises back to exactly that code); a Bound that stays beyond near_bp stays a Bound
    (`Rows.bound`, its r NaN), stored as nothing, as the donor stored it. Every pair with a
    target-only row, and every planned pair, is the source's correlation for ALT, thresholded by
    the writer as an import's is. A shared pair the donor did not measure and the plan did not
    name is refused: never filled."""

    def __init__(self, recoding: Recoding) -> None:
        self._at = recoding
        self._far_stop = stop_within(recoding.position, recoding.far_bp)
        self._only = np.flatnonzero(recoding.donor_row < 0)
        width = len(recoding.position)
        self._planned = np.sort(recoding.planned[:, 0] * width + recoding.planned[:, 1])
        self._diagonal = np.full(width, np.nan)

    def block(self, first: int, last: int, stop: int) -> Rows:
        r = np.full((last - first, stop - first), np.nan)
        bound = np.zeros(r.shape, dtype=bool)
        rows, columns = self._shared_pairs(first, last)
        self._from_donor(r, bound, first, rows, columns)
        for row in range(first, last):
            self._from_source(r, first, row)
        return Rows(r, bound)

    def _shared_pairs(self, first: int, last: int) -> tuple[IntArray, IntArray]:
        """Every pair of shared rows (i in the block, i < j within far_bp)."""
        rows, columns = [], []
        held = self._at.donor_row >= 0
        for row in range(first, last):
            if not held[row]:
                continue
            later = np.arange(row + 1, self._far_stop[row], dtype=np.int64)
            later = later[held[later]]
            rows.append(np.full(len(later), row, dtype=np.int64))
            columns.append(later)
        if not rows:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        return np.concatenate(rows), np.concatenate(columns)

    def _from_donor(
        self,
        r: FloatArray,
        bound: npt.NDArray[np.bool_],
        first: int,
        rows: IntArray,
        columns: IntArray,
    ) -> None:
        at = self._at
        a, b = at.donor_row[rows], at.donor_row[columns]
        answered = at.donor.codes(np.minimum(a, b), np.maximum(a, b))
        stored = (answered.kind == NEAR) | (answered.kind == FAR)
        signed = answered.code * at.sign[rows] * at.sign[columns]
        r[rows[stored] - first, columns[stored] - first] = signed[stored] / at.scale
        apart = at.position[columns] - at.position[rows]
        stays = (answered.kind == BOUND) & (apart > at.donor.near_bp)
        bound[rows[stays] - first, columns[stays] - first] = True
        unmeasured = ~stored & ~stays
        keys = rows[unmeasured] * len(at.position) + columns[unmeasured]
        missing = ~np.isin(keys, self._planned)
        if missing.any():
            i, j = rows[unmeasured][missing][0], columns[unmeasured][missing][0]
            raise ValueError(
                f"chromosome {at.donor.name}: rows {i} and {j} are {apart[unmeasured][missing][0]}"
                " bp apart and the donor holds no code for them, but the conversion plan does not "
                "name them for the source: refused, never filled"
            )

    def _from_source(self, r: FloatArray, first: int, row: int) -> None:
        columns = self._source_columns(row)
        if not len(columns):
            return
        at = self._at
        indices = at.source_row[np.r_[row, columns]]
        raw = at.matrix.covariance(indices[:1], indices[1:])
        diagonal = self._diagonals(np.r_[row, columns])
        ones = np.ones(len(indices), dtype=np.int64)
        normal = correlation(raw, diagonal[:1], diagonal[1:], ones[:1], ones[1:])
        r[row - first, columns - first] = normal[0]

    def _source_columns(self, row: int) -> IntArray:
        """The later rows within far_bp whose pair with `row` comes from the source."""
        stop = int(self._far_stop[row])
        if self._at.donor_row[row] < 0:
            return np.arange(row + 1, stop, dtype=np.int64)
        only = self._only[np.searchsorted(self._only, row + 1) : np.searchsorted(self._only, stop)]
        width = len(self._at.position)
        lo, hi = np.searchsorted(self._planned, [row * width + row + 1, row * width + stop])
        return np.union1d(only, self._planned[lo:hi] - row * width)

    def _diagonals(self, rows: IntArray) -> FloatArray:
        unknown = rows[np.isnan(self._diagonal[rows])]
        if len(unknown):
            self._diagonal[unknown] = self._at.matrix.diagonals(self._at.source_row[unknown])
        values: FloatArray = self._diagonal[rows]
        return values
