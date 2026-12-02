"""Comparing a legacy donor's axis with a CPRA import's, pair by pair and part by part (#532).

The hand-worked fixture: near_bp 10, far_bp 25, source blocks of two rows. Source rows s0…s7
sit in blocks s0,s1 → 0; s2,s3 → 1; s4,s5 → 2; s6,s7 → 3.

    donor   D0 s0@0  D1 s1@11  D2 s6@15  D3 s2@26  D4 s3@30           D5 s5@40  D6 s4@50
    target  T0 s0@0  T1 s1@10  T2 s6@15  T3 s2@25  T4 s3@30  T5 s7@30  T6 s5@41

s4 is donor-only (a CPRA loss), s7 target-only (a row the legacy lift lost), and s1, s2 and
s5 move by −1, −1 and +1 bp. The fifteen shared pairs, old → new distance:

    s0-s1 11 → 10  old Far, new Near: a stored Far code is reused, a Bound needs the source
    s6-s2 11 → 10  likewise
    s0-s2 26 → 25  old outside the radius, new exactly at it: definitely needs the source
    s6-s5 25 → 26  leaves the radius
    s3-s5 10 → 11  leaves the Near Band for Far
    the other ten keep their band.

T5's partners within 25 bp are T1, T2, T3, T4 (at its own position) and T6, five pairs; T0 is
30 bp away. Its blocks with theirs, and every endpoint's diagonal, are the source-only parts.
"""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.ld.build.importing.convert import Axis, compare_axes, part_names

NEAR, FAR, BLOCK = 10, 25, 2

DONOR = Axis(
    source_row=np.array([0, 1, 6, 2, 3, 5, 4]), position=np.array([0, 11, 15, 26, 30, 40, 50])
)
TARGET = Axis(
    source_row=np.array([0, 1, 6, 2, 3, 7, 5]), position=np.array([0, 10, 15, 25, 30, 30, 41])
)


@pytest.fixture(scope="module")
def compared():
    assert len(np.unique(DONOR.source_row)) == len(DONOR.source_row) == 7
    assert np.all(np.diff(TARGET.position) >= 0) and np.all(np.diff(DONOR.position) >= 0)
    return compare_axes(DONOR, TARGET, near_bp=NEAR, far_bp=FAR, block_size=BLOCK)


def test_shared_new_and_lost_rows_are_counted_apart(compared) -> None:
    assert compared.shared == 6
    assert compared.target_only.tolist() == [5]
    assert compared.donor_only == 1


def pairs(compared, name: str) -> set[tuple[int, int]]:
    """A crossing class as sorted source-row pairs, independent of row order."""
    found = compared.crossings[name]
    rows = TARGET.source_row
    return {tuple(sorted((int(rows[i]), int(rows[j])))) for i, j in found}


def test_each_boundary_crossing_is_found_once(compared) -> None:
    assert pairs(compared, "old_outside_target_inside") == {(0, 2)}
    assert pairs(compared, "old_far_target_near") == {(0, 1), (2, 6)}
    assert pairs(compared, "old_inside_target_outside") == {(5, 6)}
    assert pairs(compared, "old_near_target_far") == {(3, 5)}
    assert [len(found) for found in compared.crossings.values()] == [1, 2, 1, 1]


def test_the_exact_radius_is_inside_and_one_more_is_outside() -> None:
    # One shared pair, 26 → 25: entering at exactly far_bp; 26 → 26 does not.
    donor = Axis(np.array([0, 1]), np.array([0, 26]))
    entering = compare_axes(
        donor, Axis(np.array([0, 1]), np.array([0, 25])), near_bp=NEAR, far_bp=FAR, block_size=BLOCK
    )
    assert len(entering.crossings["old_outside_target_inside"]) == 1
    staying = compare_axes(
        donor, Axis(np.array([0, 1]), np.array([1, 27])), near_bp=NEAR, far_bp=FAR, block_size=BLOCK
    )
    assert not any(len(found) for found in staying.crossings.values())


def test_a_source_only_row_pairs_with_every_row_in_its_radius(compared) -> None:
    # T1 (20 bp), T2, T3, T4 (0 bp: the same position) and T6; not T0 (30 bp).
    assert compared.source_only_pairs == 5
    assert compared.blocks["source_only"] == {
        (0, 3),
        (1, 3),
        (2, 3),
        (3, 3),
        (0, 0),
        (1, 1),
        (2, 2),
    }


def test_a_source_only_row_needs_its_diagonal_to_be_admitted(compared) -> None:
    assert compared.blocks["diagonal_qc"] == {(3, 3)}


def test_entering_pairs_need_their_block_and_both_diagonals(compared) -> None:
    assert compared.blocks["old_outside_target_inside"] == {(0, 1), (0, 0), (1, 1)}
    assert compared.blocks["old_far_target_near"] == {(0, 0), (1, 3), (1, 1), (3, 3)}


def test_the_repair_bounds_deduplicate_blocks(compared) -> None:
    assert compared.lower() == {(0, 1), (0, 0), (1, 1), (3, 3)}
    assert compared.upper() == {(0, 3), (1, 3), (2, 3), (3, 3), (0, 0), (1, 1), (2, 2), (0, 1)}


def test_part_names_deduplicate_and_name_unallocated_blocks() -> None:
    # Four blocks; z = row + column × 4 for the upper triangle, (2, 3) left unallocated.
    allocated = [(0, 0), (0, 1), (1, 1), (0, 3), (1, 3), (2, 2), (3, 3)]
    parts = {block: f"part-{n}" for n, block in enumerate(allocated)}
    names, unallocated = part_names(parts, {(0, 1), (1, 0), (0, 0), (2, 3), (3, 2)})
    assert names == {"part-0", "part-1"}
    assert unallocated == [(2, 3)]


def test_a_shift_as_wide_as_the_near_band_is_refused() -> None:
    donor = Axis(np.array([0, 1, 2]), np.array([0, 5, 40]))
    target = Axis(np.array([0, 1, 2]), np.array([0, 16, 40]))
    with pytest.raises(ValueError, match="shift"):
        compare_axes(donor, target, near_bp=NEAR, far_bp=FAR, block_size=BLOCK)


def test_target_rows_out_of_position_order_are_refused() -> None:
    with pytest.raises(ValueError, match="position order"):
        compare_axes(
            DONOR,
            Axis(TARGET.source_row, TARGET.position[::-1]),
            near_bp=NEAR,
            far_bp=FAR,
            block_size=BLOCK,
        )


def test_a_pair_of_two_shifted_rows_is_one_crossing() -> None:
    # Both rows move, 26 → 24 apart: one pair, found from either row, counted once.
    donor = Axis(np.array([0, 1]), np.array([0, 26]))
    target = Axis(np.array([0, 1]), np.array([1, 25]))
    found = compare_axes(donor, target, near_bp=NEAR, far_bp=FAR, block_size=BLOCK)
    assert found.crossings["old_outside_target_inside"].tolist() == [[0, 1]]


def test_a_pair_of_two_source_only_rows_is_counted_once() -> None:
    # s8 and s9 are target-only and 2 bp apart: three pairs, s8-s0, s9-s0 and s8-s9.
    donor = Axis(np.array([0]), np.array([0]))
    target = Axis(np.array([0, 8, 9]), np.array([0, 5, 7]))
    found = compare_axes(donor, target, near_bp=NEAR, far_bp=FAR, block_size=BLOCK)
    assert found.source_only_pairs == 3
    assert found.blocks["source_only"] == {(0, 4), (4, 4), (0, 0)}
