"""Tests for opengwasdb.build.phenotype_sd (issue #15)."""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.build.phenotype_sd import (
    estimate_phenotype_sd,
    has_usable_sample_size,
    usable_sample_sizes,
)
from opengwasdb.model.enums import OriginalSdMethod


def test_refuses_when_no_variant_has_usable_se_or_af():
    se = np.array([np.nan, np.nan])
    af = np.array([0.2, 0.3])

    result = estimate_phenotype_sd(
        OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF, 10_000.0, se=se, af=af
    )

    assert result.method is OriginalSdMethod.UNAVAILABLE


def test_refuses_beta_distribution_with_fewer_than_two_finite_values():
    result = estimate_phenotype_sd(
        OriginalSdMethod.ESTIMATED_FROM_BETA_DISTRIBUTION,
        10_000.0,
        beta=np.array([1.0, np.nan]),
    )

    assert result.method is OriginalSdMethod.UNAVAILABLE


def test_rejects_a_non_estimation_method():
    with pytest.raises(ValueError, match="estimated_from_source_maf"):
        estimate_phenotype_sd(
            OriginalSdMethod.DECLARED_STANDARDISED,
            10_000.0,
            se=np.array([0.1]),
            af=np.array([0.2]),
        )


def test_rejects_af_method_missing_se_or_af():
    with pytest.raises(ValueError, match="requires se and af"):
        estimate_phenotype_sd(OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF, 10_000.0)


def test_rejects_beta_method_missing_beta():
    with pytest.raises(ValueError, match="requires beta"):
        estimate_phenotype_sd(OriginalSdMethod.ESTIMATED_FROM_BETA_DISTRIBUTION, 10_000.0)




def test_one_rule_judges_one_sample_size_and_many():
    """A sample size is usable when finite and positive, alone or in an array (#557)."""
    sizes = [10_000.0, 1.0, 0.0, -5.0, np.nan, np.inf, -np.inf]
    expected = [True, True, False, False, False, False, False]
    assert [has_usable_sample_size(n) for n in sizes] == expected
    assert usable_sample_sizes(np.array(sizes)).tolist() == expected
    assert not has_usable_sample_size(None)
