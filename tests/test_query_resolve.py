from __future__ import annotations

import math

import numpy as np

from opengwasdb.store_reader.stats import log10_p_two_sided


def test_log10_p_two_sided_matches_known_values():
    # z=0 -> p=1 -> log10(p)=0; z=1.959964 -> p~0.05 -> log10(p)~-1.301
    log10_p = log10_p_two_sided(np.array([0.0, 1.959964]))
    assert math.isclose(log10_p[0], 0.0, abs_tol=1e-9)
    assert math.isclose(log10_p[1], math.log10(0.05), abs_tol=1e-3)


def test_log10_p_two_sided_stays_finite_past_float64_underflow():
    # 2*norm.sf(47.8) underflows to exactly 0.0 in float64 (FADS1/FADS2, issue #104);
    # the log-space computation must stay finite and strictly negative.
    log10_p = log10_p_two_sided(np.array([47.8]))
    assert np.isfinite(log10_p[0])
    assert log10_p[0] < -300

    from scipy import stats

    assert 2.0 * stats.norm.sf(47.8) == 0.0  # sanity: confirms the naive path underflows


def test_log10_p_two_sided_is_sign_independent():
    assert log10_p_two_sided(np.array([-6.0]))[0] == log10_p_two_sided(np.array([6.0]))[0]


