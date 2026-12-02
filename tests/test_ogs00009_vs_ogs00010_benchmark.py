"""Tests for the OGS-00009/OGS-00010 comparison's fidelity classifier (#312).

The classifier is the part of that benchmark that can produce a wrong answer
looking like a right one: a difference filed under "the lift did it" that the
lift did not do would pass a Store with a defect. This pins that a collapse the
parents do not mark as a collision fails the comparison loudly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.benchmark_ogs00009_vs_ogs00010 import (
    Cells,
    LiftMap,
    Tally,
    Tolerance,
    _pair_one_sided,
    compare_reads,
)

TOL = Tolerance(se_log=0.004, eaf_logit=0.004)
ANALYSES = ["a1", "a2", "a3"]
NAN = np.nan


def _cells(rows: list[tuple[str, list[float], list[float], list[float]]]) -> Cells:
    """`(alid, z, se, eaf)` per row; a NaN z is an unobserved cell."""
    z = np.array([r[1] for r in rows], dtype=np.float32)
    se = np.array([r[2] for r in rows], dtype=np.float32)
    eaf = np.array([r[3] for r in rows], dtype=np.float32)
    return Cells(np.array([r[0] for r in rows]), z, se, eaf, np.isfinite(z) & np.isfinite(se))


SE = [0.1, 0.2, 0.3]
EAF = [0.3, 0.4, 0.05]
FLIPPED_EAF = [0.7, 0.6, 0.95]


def _fixture() -> tuple[Cells, Cells, LiftMap]:
    """One old/new read holding every category the classifier assigns."""
    old = _cells([
        ("1:100:A:G", [1.0, -2.0, NAN], SE, EAF),        # identical; a3 unobserved
        ("1:200:A:T", [1.5, 0.5, -3.0], SE, EAF),        # reverse-strand palindrome
        ("2:300:A:C", [2.0, 1.0, 0.25], SE, EAF),        # renamed by the lift
        ("7:500:C:T", [-1.0, 0.75, 2.5], SE, EAF),       # collapses onto 7:500:A:G
        ("7:500:A:G", [4.0, 4.0, 4.0], SE, EAF),         # the collapse target's own
        ("3:400:C:G", [0.5, 0.5, 0.5], SE, EAF),         # one cell will not match
        ("4:600:C:T", [0.2, 0.3, 0.4], SE, EAF),         # a collision both Stores share
        ("9:1:A:C", [NAN, NAN, NAN], SE, [NAN] * 3),     # a panel-only row
    ])
    new = _cells([
        ("1:100:A:G", [1.0, -2.0, 6.0], SE, EAF),        # a3 observed only in new
        ("1:200:A:T", [-1.5, -0.5, 3.0], SE, FLIPPED_EAF),
        ("2:300:G:T", [-2.0, -1.0, -0.25], SE, FLIPPED_EAF),
        ("7:500:A:G", [1.0, -0.75, -2.5], SE, FLIPPED_EAF),
        ("3:400:C:G", [0.5, 9.0, 0.5], SE, EAF),
        ("4:600:C:T", [0.2, 0.3, 0.4], SE, EAF),
    ])
    old_axis = {str(a) for a in old.alid[:-1]}
    new_axis = {str(a) for a in new.alid}
    # The parents' blank source_alids: the collapse target in the new Store,
    # and a collision both Stores carry.
    lift = LiftMap(old_axis, new_axis, collided_old={"4:600:C:T"},
                   collided_new={"7:500:A:G", "4:600:C:T"}, expected={"1:200:A:T": "flip"})
    _pair_one_sided(lift, old_axis - new_axis, new_axis - old_axis)
    return old, new, lift


def test_a_collapse_the_parents_do_not_mark_as_a_collision_fails_loudly():
    """Two old rows landing on one new row must be a recorded build collision."""
    old, new, lift = _fixture()
    lift.collided_new.discard("7:500:A:G")
    with pytest.raises(SystemExit, match="does not record as a build collision"):
        compare_reads(old, new, lift, TOL, ANALYSES, Tally())


def _write_chain(path: Path) -> Path:
    """A reverse chain of two blocks with a gap, offset in both assemblies, and a forward one."""
    path.write_text(
        "chain 1000 chr5 100000 + 1000 3000 chr5 90000 - 2000 4000 1\n"
        "1000 100 100\n900\n\n"
        "chain 1000 chr6 100000 + 0 5000 chr6 100000 + 10000 15000 2\n5000\n\n",
        encoding="utf-8",
    )
    return path


