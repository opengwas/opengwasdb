"""The variable-N calibration harness (#595, `notes/595-protocol.md` §3) at its four seams.

These tests check that the harness fails loudly rather than report a wrong number
(CONTRIBUTING, "Benchmark figures are re-run, not unit-tested"). They run only on synthetic
arrays and the tiny Dense Store of `tests/test_dense_sample_size.py`, never on study data.

1. Observed holdout membership: which observed rows are hidden.
2. Disjoint training: a hidden row reaches the fit by no route.
3. Public completion: with nothing hidden, the harness completes as production does.
4. Independent comparisons: bands, beta, SE, both coverages, signal errors, the rule
   identity of controls, and the verdict, from fills and truths only.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks._variable_n_holdout import holdout, holdout_rng

# ── Seam 1: observed holdout membership ──────────────────────────────────────────────────


def _runs(ranks: np.ndarray) -> list[np.ndarray]:
    """``ranks`` (sorted) cut into maximal runs of consecutive integers."""
    return np.split(ranks, np.flatnonzero(np.diff(ranks) != 1) + 1)


@pytest.mark.parametrize("scheme", ["scattered", "contiguous"])
def test_a_holdout_hides_exactly_a_fifth_of_the_eligible_rows(scheme: str) -> None:
    """500 eligible rows (every other block row): ceil(0.2 x 500) = 100 are hidden, all of
    them eligible, none twice; the same key draws the same rows, another key others."""
    eligible = np.arange(0, 1000, 2)
    held = holdout(eligible, scheme, holdout_rng("EUR", "GCST1", "1/100-200", scheme))
    assert len(held) == 100
    assert len(np.unique(held)) == 100
    assert np.isin(held, eligible).all()
    again = holdout(eligible, scheme, holdout_rng("EUR", "GCST1", "1/100-200", scheme))
    other = holdout(eligible, scheme, holdout_rng("EUR", "GCST2", "1/100-200", scheme))
    assert np.array_equal(held, again)
    assert not np.array_equal(held, other)


def test_a_contiguous_holdout_hides_runs_of_forty_consecutive_eligible_rows() -> None:
    """100 targets from windows of 40 consecutive eligible rows: at most four windows (two
    full, a trimmed one and at most one edge window cut short by the offset), so at most
    four runs in eligible-row order, and the scattered draw of the same size has many."""
    eligible = np.arange(0, 1000, 2)
    rng = holdout_rng("EUR", "GCST1", "1/100-200", "contiguous")
    ranks = np.searchsorted(eligible, holdout(eligible, "contiguous", rng))
    assert len(_runs(ranks)) <= 4
    assert max(len(run) for run in _runs(ranks)) >= 40
    scattered = holdout(eligible, "scattered", holdout_rng("EUR", "GCST1", "1/100-200", "s"))
    assert len(_runs(np.searchsorted(eligible, scattered))) > 20


def test_a_holdout_refuses_an_unknown_scheme_and_too_few_rows() -> None:
    with pytest.raises(ValueError, match="scheme"):
        holdout(np.arange(100), "blocky", holdout_rng("x"))
    with pytest.raises(ValueError, match="eligible"):
        holdout(np.arange(1), "scattered", holdout_rng("x"))
