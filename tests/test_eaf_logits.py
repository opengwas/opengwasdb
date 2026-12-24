"""`eaf` compared in logit space, in float64, from codes (ADR 0112 §5, D2; #522 fix 4).

A residual-coded cell is `logit(baseline) + code * step`; its decoded `float32` frequency
rounds that, and near 0 and 1 one representable frequency spans several codes. Comparing
decoded frequencies both fails a pair inside D2's bound and passes a wrong code. These
are the review's cases, and one at each endpoint.
"""

from __future__ import annotations

import numpy as np

from opengwasdb.encoding.codec import (
    coded_cells_differ,
    eaf_logits_agree,
    exact_eaf_allowance,
    exact_eaf_logits,
    largest_exact_eaf_allowance,
    stored_eaf_logits,
)
from opengwasdb.store_reader.encoding.plan import EAF_EXCEPTION

#: Both releases' step at `residual_range` 0.5, and D2's bound, `r_a/254 + r_b/254`.
STEP = 0.5 / 127
DELTA = 0.5 / 254 + 0.5 / 254


def _decoded_logit(baseline: float, code: int) -> float:
    """What a reader's decoded `float32` frequency gives back as a logit."""
    p = np.float32(1 / (1 + np.exp(-(np.log(baseline / (1 - baseline)) + code * STEP))))
    return float(np.log(np.float64(p) / (1 - np.float64(p))))


def test_a_pair_inside_d2s_bound_agrees_though_float32_rounding_moves_it_out() -> None:
    """Two coded cells, each release at range 0.5, 0.003775 apart in logit (inside
    δ = 0.003937); decoded to `float32` they are 0.004019 apart, beyond it."""
    a = stored_eaf_logits(np.array([-4]), np.array([0.9998244643211365]), STEP,
                          np.array([np.nan]))
    b = stored_eaf_logits(np.array([-21]), np.array([0.9998364448547363]), STEP,
                          np.array([np.nan]))
    assert abs(a[0][0] - b[0][0]) <= DELTA
    assert abs(_decoded_logit(0.9998244643211365, -4)
               - _decoded_logit(0.9998364448547363, -21)) > DELTA
    assert eaf_logits_agree(a[0], a[1], b[0], b[1]).all()
    assert a[1][0] + b[1][0] == DELTA


def test_a_wrong_code_near_one_is_refused_though_it_decodes_alike() -> None:
    """At a baseline of 0.999998, codes 0 and 2 decode to the same `float32`; the
    Increment's exact value is the baseline, whose code is 0, so code 2 is wrong."""
    baseline = np.float32(0.999998)
    assert _decoded_logit(float(baseline), 2) == _decoded_logit(float(baseline), 0)
    values = np.array([baseline], np.float32)
    assert coded_cells_differ(values, np.array([2]), np.array([baseline]), STEP,
                              np.array([np.nan])).all()
    assert not coded_cells_differ(values, np.array([0]), np.array([baseline]), STEP,
                                  np.array([np.nan])).any()


def test_near_zero_an_exception_must_hold_the_exact_value() -> None:
    """1e-9 held as an exception of 1e-4 is refused at any step: an exception holds the
    exact `float32`. (The removed allowance, 8 eps at 1.0 over p(1 - p), accepted it.)"""
    values = np.array([1e-9], np.float32)
    exception = np.array([1e-4], np.float32)
    code = np.array([EAF_EXCEPTION])
    assert coded_cells_differ(values, code, np.array([0.5]), STEP, exception).all()
    assert not coded_cells_differ(values, code, np.array([0.5]), STEP, values).any()
    assert 8 * np.finfo(np.float32).eps / (1e-9 * (1 - 1e-9)) > abs(
        np.log(1e-4 / (1 - 1e-4)) - np.log(1e-9 / (1 - 1e-9)))


def test_at_the_endpoints_only_the_same_endpoint_agrees() -> None:
    """0 and 1 have no logit: each agrees with itself only; a frequency one float32
    step inside 1 does not agree with 1."""
    ends = exact_eaf_logits(np.array([0.0, 1.0, np.nextafter(np.float32(1), np.float32(0))],
                                     np.float32))
    allowance = exact_eaf_allowance(np.array([0.0, 1.0, 0.99999994], np.float32))
    assert list(ends[:2]) == [-np.inf, np.inf] and np.isfinite(ends[2])
    assert eaf_logits_agree(ends[:2], allowance[:2], ends[:2], allowance[:2]).all()
    assert not eaf_logits_agree(ends[1:2], allowance[1:2], ends[2:], allowance[2:]).any()


def test_the_rounding_allowance_is_the_local_spacing_not_eps_at_one() -> None:
    p = np.array([1e-9, 0.5, 0.999998], np.float32)
    allowance = exact_eaf_allowance(p)
    expected = np.spacing(p).astype(np.float64) / 2 / (p.astype(np.float64)
                                                       * (1 - p.astype(np.float64)))
    assert np.array_equal(allowance, expected)
    assert allowance[0] < 1e-6
    # Its largest, as the splice's answer proof takes it of every answer (#599), is the
    # whole array's bit for bit: read from the largest value below 1 where one is above
    # 0.5 and none is subnormal, else from them all.
    rng = np.random.default_rng(599)
    below = np.float32(1) - np.float32(2**-24)
    tiny = np.finfo(np.float32).tiny
    arrays = [
        rng.random(100_000).astype(np.float32),
        np.concatenate([rng.random(1000).astype(np.float32), [np.nan, 0.0, 1.0, below]]),
        np.array([0.5, 0.25, 1e-9, 0.0, 1.0, np.nan], np.float32),  # none above 0.5
        np.array([np.nextafter(np.float32(0.5), np.float32(1)), 0.5, 0.1], np.float32),
        np.array([0.9, 2.0**-149, 0.3], np.float32),  # the subnormal's allowance is largest
        np.array([0.75, tiny, 0.2], np.float32),
        np.array([np.nan, 1.0, 0.0], np.float32), np.array([], np.float32),
        rng.random(1000) * 0.5 + 0.5,  # float64 answers, cast as the allowance casts them
    ]
    for values in arrays:
        whole = exact_eaf_allowance(values).max(initial=0.0)
        assert largest_exact_eaf_allowance(values) == whole, values
    assert largest_exact_eaf_allowance(arrays[4]) > exact_eaf_allowance(
        np.array([0.9], np.float32))[0], "the subnormal is what the largest is"
