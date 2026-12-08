"""The precision of an imputed cell from its r2_pred code (epic #556 ruling 3,
ADR 0116): the SE scale ``s``, the imputed SE and the effective N.

Every expected literal below is worked by hand in the comment beside it, not by
the helper's formula."""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.build.phenotype_sd import se_scale_constant, se_scale_samples
from opengwasdb.completion.impute import scalar_n_se
from opengwasdb.completion.precision import effective_n, imputed_se, se_scale_s
from opengwasdb.encoding.r2_pred import R2_NONE

# Six tags. The fifth has af 0 and the sixth no SE, so neither enters s.
SE = np.array([0.02, 0.01, 0.04, 0.05, 0.3, np.nan])
AF = np.array([0.5, 0.5, 0.5, 0.1, 0.0, 0.5])
# A per-tag N (a Ragged N plane); the fifth tag's N is never used.
TAG_N = np.array([20_000.0, 180_000.0, 800.0, 20_000.0, np.nan, 5.0])


def test_s_over_per_tag_n_is_the_median_of_se_root_2pq_n() -> None:
    # 2pq is 0.5 at af 0.5 and 0.18 at af 0.1:
    #   0.02 × √(0.5 × 20,000)  = 0.02 × 100 = 2
    #   0.01 × √(0.5 × 180,000) = 0.01 × 300 = 3
    #   0.04 × √(0.5 × 800)     = 0.04 × 20  = 0.8
    #   0.05 × √(0.18 × 20,000) = 0.05 × 60  = 3
    # sorted 0.8, 2, 3, 3: the median is 2.5.
    np.testing.assert_allclose(se_scale_samples(SE, AF, TAG_N), [2, 3, 0.8, 3], rtol=1e-12)
    assert se_scale_s(SE, AF, TAG_N) == pytest.approx(2.5, rel=1e-12)


def test_s_over_the_reference_n_is_the_same_median_at_one_n() -> None:
    # √(0.5 × 80,000) = 200 and √(0.18 × 80,000) = 120:
    #   0.02 × 200 = 4, 0.01 × 200 = 2, 0.04 × 200 = 8, 0.05 × 120 = 6
    # sorted 2, 4, 6, 8: the median is 5.
    assert se_scale_s(SE, AF, 80_000) == pytest.approx(5.0, rel=1e-12)


def test_s_is_nan_when_no_tag_qualifies() -> None:
    assert np.isnan(se_scale_s(SE[4:], AF[4:], 1_000))


@pytest.mark.parametrize("n", [0.0, -5.0, np.nan, np.inf])
def test_s_refuses_a_used_tag_n_that_is_not_finite_and_positive(n: float) -> None:
    bad = TAG_N.copy()
    bad[2] = n
    with pytest.raises(ValueError, match="not finite and positive"):
        se_scale_s(SE, AF, bad)
    with pytest.raises(ValueError, match="not finite and positive"):
        se_scale_s(SE, AF, n)


def test_s_refuses_a_per_tag_n_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="one per variant"):
        se_scale_s(SE, AF, TAG_N[:-1])


def test_the_adr_0029_samples_are_unchanged_without_n() -> None:
    # 0.02 × √0.5, 0.01 × √0.5, 0.04 × √0.5, 0.05 × √0.18, as before n existed.
    expected = [0.02 * 0.5**0.5, 0.01 * 0.5**0.5, 0.04 * 0.5**0.5, 0.05 * 0.18**0.5]
    np.testing.assert_allclose(se_scale_samples(SE, AF), expected, rtol=1e-15)
    # Bit for bit, the body `se_scale_samples` had before it took an `n`.
    valid = np.isfinite(SE) & np.isfinite(AF) & (AF > 0) & (AF < 1)
    before = SE[valid] * np.sqrt(2.0 * AF[valid] * (1.0 - AF[valid]))
    np.testing.assert_array_equal(se_scale_samples(SE, AF), before)
    assert se_scale_constant(SE, AF) == float(np.median(before))


def test_imputed_se_is_s_over_root_2pq_reference_n_r() -> None:
    # s = 2.5, reference_n = 50,800, so 2pq × reference_n = 25,400 at af 0.5 and
    # 25,400 × code / 254 = 100 × code:
    #   code 1  -> √100  = 10 -> 2.5 / 10 = 0.25
    #   code 4  -> √400  = 20 -> 0.125
    #   code 16 -> √1600 = 40 -> 0.0625
    # and NaN for code 255, af 0, af 1, af NaN and code 0 (no information).
    af = np.array([0.5, 0.5, 0.5, 0.5, 0.0, 1.0, np.nan, 0.5])
    code = np.array([1, 4, 16, R2_NONE, 4, 4, 4, 0], dtype=np.uint8)
    se = imputed_se(2.5, af, 50_800, code)
    np.testing.assert_allclose(se[:3], [0.25, 0.125, 0.0625], rtol=1e-12)
    assert np.isnan(se[3:]).all()


def test_effective_n_is_reference_n_times_r() -> None:
    # 50,800 / 254 = 200, so code k gives 200 k; 255 gives NaN.
    code = np.array([1, 4, 16, 254, 0, R2_NONE], dtype=np.uint8)
    n = effective_n(50_800, code)
    np.testing.assert_allclose(n[:5], [200, 800, 3_200, 50_800, 0], rtol=1e-12)
    assert np.isnan(n[5])


def test_effective_n_rounds_once_as_the_reader_does() -> None:
    # The canonical form is reference_n × code / 254, multiplied then divided in
    # float64 (ogquery#35): 5,000,000 / 254 rounds to 19685.03937007874, where
    # 25,000 × (200 / 254) rounds twice, to 19685.039370078743.
    found = effective_n(25_000, np.array([200, R2_NONE], dtype=np.uint8))
    assert found[0] == 19685.03937007874
    assert np.isnan(found[1])


@pytest.mark.parametrize("reference_n", [0, -1, np.nan, np.inf])
def test_the_helpers_refuse_a_reference_n_that_is_not_finite_and_positive(
    reference_n: float,
) -> None:
    code = np.array([127], dtype=np.uint8)
    with pytest.raises(ValueError, match="reference_n"):
        imputed_se(2.5, [0.5], reference_n, code)
    with pytest.raises(ValueError, match="reference_n"):
        effective_n(reference_n, code)


def test_without_a_tag_n_imputed_se_is_today_s_scalar_se_over_root_r() -> None:
    rng = np.random.default_rng(557)
    se_obs = rng.uniform(0.005, 0.2, 300)
    af_obs = rng.uniform(0.0, 1.0, 300)
    af_obs[:5] = [0.0, 1.0, np.nan, 0.5, 0.5]
    se_obs[3] = np.nan
    af_ref = rng.uniform(0.0, 1.0, 1_000)
    af_ref[:3] = [0.0, 1.0, np.nan]
    code = rng.integers(1, 255, 1_000).astype(np.uint8)
    reference_n = 337_000.0

    today = scalar_n_se(se_obs, af_obs, af_ref)
    assert np.isfinite(today[3:]).all() and np.isnan(today[:3]).all()
    expected = today / np.sqrt(code / 254)
    found = imputed_se(se_scale_s(se_obs, af_obs, reference_n), af_ref, reference_n, code)
    np.testing.assert_allclose(found, expected, rtol=1e-12)
    np.testing.assert_array_equal(np.isnan(found), np.isnan(expected))
