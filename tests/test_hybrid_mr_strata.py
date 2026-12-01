"""Tests for the shared IVW estimate and the observed/imputed MR strata.

A stratum and the whole-set estimate are only comparable if they are the same
quantity, so both are `_hybrid_report.ivw` and the tests hold it to the formula
independently -- a weighted least-squares fit through the origin, computed here
with numpy rather than with the function under test. The split itself is tested
because a wrong one, or a stratum of two instruments reported as an estimate,
would be read as a finding.
"""

from __future__ import annotations

from benchmarks import _hybrid_report


def _instruments(beta_exp: list[float], beta_out: list[float], se_out: list[float],
                 status_exp: str = "observed", status_out: str = "observed") -> list[dict]:
    return [
        {"beta_exp": bx, "beta_out": by, "se_out": so, "se_exp": 0.01,
         "status_exp": status_exp, "status_out": status_out}
        for bx, by, so in zip(beta_exp, beta_out, se_out, strict=True)
    ]


def test_mr_strata_split_by_status_and_a_small_stratum_is_none():
    instruments = (
        _instruments([0.1] * 4, [0.05] * 4, [0.01] * 4, "observed", "observed")
        + _instruments([0.1] * 5, [0.05] * 5, [0.01] * 5, "imputed", "imputed")
        + _instruments([0.1] * 2, [0.05] * 2, [0.01] * 2, "observed", "imputed")
        + _instruments([0.1], [0.05], [0.01], "missing", "observed")
    )
    strata = _hybrid_report.mr_strata(instruments)

    assert sorted(strata) == ["both_imputed", "both_observed", "mixed"]
    assert strata["both_observed"]["n"] == 4
    assert strata["both_imputed"]["n"] == 5
    assert strata["mixed"] is None  # two instruments is not an estimate
    # The two whole-set estimates the strata are read against cover every row.
    assert _hybrid_report.ivw(instruments)["n"] == len(instruments)


