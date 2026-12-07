"""The completion kernel fits on the reference-N scale and scores every 0.4.0 fill (#558,
epic #556 ruling 3, ADR 0116).

`complete_block_for_analysis` is called directly: these are the kernel's seams. The
Store-level ones (the panel's sample count, each Analysis's ``sample_size``, resume) are
in ``tests/test_cpra_completion.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from opengwasdb.completion import block as kernel
from opengwasdb.completion.block import (
    FillScoring,
    complete_block_for_analysis,
    panel_positions,
)
from opengwasdb.completion.impute import elastic_net_impute
from opengwasdb.completion.ld_panel import LDBlock, load_block, load_ld_eigenvectors
from opengwasdb.completion.r2_score import score_basis
from opengwasdb.encoding.r2_pred import R2_NONE
from tests.ld_blocks import write_ld_block

# ── Seam 1: two tags in perfect LD, n = 1,000 and n = 10,000 ─────────────────────────────

#: Four groups of variants in perfect LD within and none between, each holding a tag at
#: n = 1,000 and one at n = 10,000 with the same beta; the target is in the first group.
_GROUP_BETAS = (0.05, -0.03, 0.02, 0.04)
_TAG_NS = (1_000.0, 10_000.0)
_REFERENCE_N = 10_000.0
_EAF = 0.3


def _groups() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """(z, se, n, eigenvalues, eigenvectors, target): the tags' z for their own n, the
    target's NaN, and the LD's group-indicator eigendecomposition."""
    h = 2 * _EAF * (1 - _EAF)
    z, se, n, group = [], [], [], []
    for g, beta in enumerate(_GROUP_BETAS):
        for tag_n in _TAG_NS:
            tag_se = 1 / np.sqrt(h * tag_n)
            z.append(beta / tag_se)
            se.append(tag_se)
            n.append(tag_n)
            group.append(g)
    z.append(np.nan)
    se.append(np.nan)
    n.append(np.nan)
    group.append(0)
    members = np.array(group)
    vectors = np.stack([(members == g) / np.sqrt((members == g).sum()) for g in range(4)], 1)
    values = np.array([float((members == g).sum()) for g in range(4)])
    return np.array(z), np.array(se), np.array(n), values, vectors, len(members) - 1


def _complete(z, se, values, vectors, *, n=None, scoring=True):
    eaf = np.full(len(z), _EAF)
    positions = np.arange(len(z), dtype=np.int64) * 100 + 1_000
    return complete_block_for_analysis(
        z, se, eaf, positions, vectors, values, min_cor=0.7,
        scoring=FillScoring(_REFERENCE_N, score_basis(values, vectors, 10_000), 0.0)
        if scoring else None,
        n_dense=n,
    )


def test_two_tags_in_perfect_ld_at_different_n_impute_their_shared_beta() -> None:
    """The ticket's criterion: on the reference-N scale the two tags' ``z~`` agree, so the fit
    imputes their shared beta whatever its weights; fitted on the observed Z, it would not."""
    z, se, n, values, vectors, target = _groups()
    # The fixture: within each group the two tags' Z differ by sqrt(10), their beta does not.
    assert z[1] / z[0] == pytest.approx(np.sqrt(10))
    assert z[0] * se[0] == pytest.approx(z[1] * se[1]) == pytest.approx(_GROUP_BETAS[0])

    result = _complete(z, se, values, vectors, n=n)
    [fill] = result.fills
    assert fill["local_index"] == target
    assert fill["z"] * fill["se"] == pytest.approx(_GROUP_BETAS[0], rel=1e-6)


def test_a_per_tag_n_is_fitted_only_when_fills_are_scored() -> None:
    z, se, n, values, vectors, _ = _groups()
    with pytest.raises(ValueError, match="reference-N scale"):
        _complete(z, se, values, vectors, n=n, scoring=False)


def test_a_tag_without_a_positive_n_is_refused() -> None:
    z, se, n, values, vectors, _ = _groups()
    n[3] = 0.0
    with pytest.raises(ValueError, match="block position 3 has source N 0.0"):
        _complete(z, se, values, vectors, n=n)


def test_the_elastic_net_weights_each_observed_row() -> None:
    """Forty rows on five components: the weight-one rows follow one coefficient vector, the
    rest, weighted 0.01, another. The weighted fit predicts the first rows as they are, where
    the unweighted one is pulled toward the second."""
    rng = np.random.default_rng(558)
    e = np.linalg.qr(rng.standard_normal((41, 5)))[0]
    trusted = np.arange(41) % 2 == 0
    z = np.where(trusted, e @ [6.0, -4, 3, 2, -5], e @ [-6.0, 4, -3, -2, 5])
    z[-1] = np.nan
    weights = np.where(trusted, 1.0, 0.01)
    rows = np.flatnonzero(trusted[:-1])
    weighted, unweighted = elastic_net_impute(z, e, 5, weights), elastic_net_impute(z, e, 5)
    assert weighted is not None and unweighted is not None
    error = {
        name: float(np.abs(fit[rows] - z[rows]).max())
        for name, fit in (("weighted", weighted), ("unweighted", unweighted))
    }
    assert error["weighted"] < 0.1 * error["unweighted"], error


# ── Seam 2: without a per-tag N, the fit is the 0.3 fit, bit for bit ─────────────────────

#: The 0.3 kernel's fills on `_fixture_block`, printed by the base branch's code
#: (f77835d7, run from a `git archive`) and pinned here: ``(local_index, z, SE)``.
_BASE_FILLS = [
    (0, -0.42789690583176304, 0.02091165472776641),
    (4, -0.8784683190910274, 0.021659707657946347),
    (8, -0.08182348542340659, 0.021988940279462976),
    (12, -0.12382750929859443, 0.026764466702275485),
    (16, -0.8702850632778545, 0.022409979641339613),
    (20, 0.572900796529562, 0.02048098053328404),
    (24, -1.489190524497891, 0.022652767770395005),
    (28, -0.021016210248063424, 0.020686437406000843),
]
_BASE_PEARSON = 0.9982457209939998
#: How far a recorded literal above may sit from this machine's run. The fit goes through
#: BLAS, whose last bits differ between machines (CI printed pearson 0.998245720994 for
#: 0.9982457209939998: 2 ulp, 2e-16 relative). 1e-12 relative absorbs that and still fails
#: on any real change to the kernel, whose effects on these values are many orders larger.
#: Comparisons within one run (legacy against scored) stay exact.
_BASE_RTOL = 1e-12


def _fixture_block(tmp: Path) -> tuple[LDBlock, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A 30-variant block from the completion tests' LD writer, a z tagging variant 7
    with noise, and every fourth variant left to impute."""
    rng = np.random.default_rng(558)
    snps = [
        (f"1:{1000 + 10 * i}:A:G", float(rng.uniform(0.05, 0.95)), 1000 + 10 * i)
        for i in range(30)
    ]
    write_ld_block(tmp / "EUR" / "1", "1000-1290", snps, write_matrix=False, write_npz=True)
    block = load_block(tmp / "EUR" / "1" / "1000-1290.tsv")
    assert block is not None
    values, vectors = load_ld_eigenvectors(block, 0.9)
    ld = vectors @ np.diag(values) @ vectors.T
    corr = ld / np.sqrt(np.outer(np.diag(ld), np.diag(ld)))
    z = 6.0 * corr[:, 7] + 0.3 * rng.standard_normal(30)
    se = 0.02 + 0.01 * rng.random(30)
    z[::4] = se[::4] = np.nan
    return block, z, se, values, block.oriented_eigenvectors(vectors)


def test_without_a_per_tag_n_the_fit_and_beta_are_the_0_3_kernels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    block, z, se, values, vectors = _fixture_block(tmp_path)
    eaf, positions = block.eaf_for_a1(), panel_positions(block)
    fits: list[tuple[np.ndarray, float, dict]] = []
    impute = kernel.impute_z_block

    def recorded(*args, **kwargs):
        fits.append((*impute(*args, **kwargs), kwargs))
        return fits[-1][:2]

    monkeypatch.setattr(kernel, "impute_z_block", recorded)
    legacy = complete_block_for_analysis(z, se, eaf, positions, vectors, values, min_cor=0.7)
    basis = score_basis(*load_ld_eigenvectors(block, 0.95), 500)
    scored = complete_block_for_analysis(
        z, se, eaf, positions, vectors, values, min_cor=0.7,
        scoring=FillScoring(_REFERENCE_N, basis, 0.0),
    )

    # The fixture is a real fit: every target passes the gate, as the base branch's did.
    assert legacy.pearson_r == pytest.approx(_BASE_PEARSON, rel=_BASE_RTOL, abs=0)
    fills = legacy.fills[["local_index", "z", "se"]].tolist()
    assert [index for index, _z, _se in fills] == [index for index, _z, _se in _BASE_FILLS]
    assert [(z_out, se_out) for _i, z_out, se_out in fills] == [
        pytest.approx((z_base, se_base), rel=_BASE_RTOL, abs=0)
        for _i, z_base, se_base in _BASE_FILLS
    ]
    assert set(legacy.fills["r2_code"]) == {R2_NONE}
    # The elastic net is called with the same z and no weight, and returns the same bits.
    (legacy_z, legacy_r, _), (scored_z, scored_r, kwargs) = fits
    assert kwargs["sample_weight"] is None
    assert np.array_equal(legacy_z, scored_z) and legacy_r == scored_r
    # So each fill's beta is the 0.3 kernel's: the same fitted z times the same SE scale,
    # here ``s / sqrt(2pq N_ref)`` (one s for beta and SE), to rounding.
    beta = dict(
        zip(legacy.fills["local_index"], legacy.fills["z"] * legacy.fills["se"], strict=True)
    )
    assert len(scored.fills) == len(legacy.fills)
    for index, z_out, se_out, code in scored.fills:
        assert z_out * se_out == pytest.approx(beta[index], rel=1e-15, abs=0)
        assert 0 < code < R2_NONE


# ── Seam 4: each fill's code, beta, SE and Z, worked by hand ──────────────────────────────

#: Rows 0-2 are tags, z 3 and SE 0.1 at EAF 0.2; rows 3 and 4 are targets in perfect LD
#: with them, at EAF 0.2 and 0.5; row 5 is a target in no LD with any of them; row 6 is
#: in their LD but monomorphic in the panel.
_WORKED_EAF = np.array([0.2, 0.2, 0.2, 0.2, 0.5, 0.3, 0.0])


def _worked(
    monkeypatch: pytest.MonkeyPatch, panel_n: int, n_dense: np.ndarray | None = None
) -> np.ndarray:
    """The fills of the rows above, a tag's z and SE at its ``n_dense`` (10,000 without),
    the fit's z~ given: 3 throughout the group, 0.5 at row 5."""
    group = np.array([1, 1, 1, 1, 1, 0, 1], dtype=float)
    vectors = np.stack([group / np.sqrt(group.sum()), 1 - group], 1)
    values = np.array([6.0, 1.0])
    tag_n = np.full(7, _REFERENCE_N) if n_dense is None else n_dense
    z = np.array([3.0, 3.0, 3.0, *[np.nan] * 4]) * np.sqrt(tag_n / _REFERENCE_N)
    se = 0.1 * np.sqrt(_REFERENCE_N / tag_n)
    se[np.isnan(z)] = np.nan
    weights = None if n_dense is None else np.r_[np.minimum(1, tag_n[:3] / _REFERENCE_N), [0] * 4]

    def fit(z_fit, eigenvectors, eigenvalues, *, min_cor, sample_weight):
        assert np.allclose(z_fit, [3.0, 3.0, 3.0, *[np.nan] * 4], equal_nan=True, rtol=1e-15)
        if weights is None:
            assert sample_weight is None
        else:
            assert np.array_equal(sample_weight, weights)
        return np.array([3.0, 3.0, 3.0, 3.0, 3.0, 0.5, 3.0]), 0.95

    monkeypatch.setattr(kernel, "impute_z_block", fit)
    result = complete_block_for_analysis(
        z, se, _WORKED_EAF, np.arange(7, dtype=np.int64), vectors, values, min_cor=0.7,
        scoring=FillScoring(_REFERENCE_N, score_basis(values, vectors, panel_n), 0.0),
        n_dense=n_dense,
    )
    assert result.n_missing == 4 - len(result.fills)
    return result.fills


def test_fills_carry_the_code_beta_se_and_z_worked_by_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With panel n = 400 the shrinkage is 2/sqrt(400) = 0.1, so each in-LD row's basis
    variance is d = 0.9 and each tag's Gram term is d/(1 - d) = 9: the Gram is 1 + 3 x 9 =
    28 on the group's component. A target in the group scores 0.9 - 0.9/28 = 0.867857,
    code round(0.867857 x 254) = round(220.44) = 220.

    s = median(0.1 x sqrt(0.32 x 10,000)) = 5.656854. Row 3 (p 0.2, 2pq 0.32): beta =
    3 x 0.1 = 0.3, SE = 5.656854 / sqrt(0.32 x 10,000 x 220/254) = 0.107450, Z = 2.792002.
    Row 4 (p 0.5, 2pq 0.5): scalar SE 0.1 x sqrt(0.32 / 0.5) = 0.08, beta = 0.24, SE =
    0.085960, Z = 2.792002 (each 3 x sqrt(220/254)). Row 5 scores 0.9 - 0.9 = 0: code 0,
    dropped. Row 6 has no 2pq: no beta, dropped.
    """
    fills = _worked(monkeypatch, panel_n=400)
    assert fills["local_index"].tolist() == [3, 4]
    assert fills["r2_code"].tolist() == [220, 220]
    assert fills["se"] == pytest.approx([0.107450, 0.085960], abs=5e-7)
    assert fills["z"] == pytest.approx([2.792002, 2.792002], abs=5e-7)
    assert fills["z"] * fills["se"] == pytest.approx([0.3, 0.24], rel=1e-12)


def test_a_down_weighted_tag_counts_for_less_in_the_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows 0-2 as above, but row 0 at n = 1,000 (z 3/sqrt(10), SE 0.1 sqrt(10)): the same
    beta and s = 5.656854, and weight a = 0.1, so the fit is weighted [0.1, 1, 1] and its
    Gram term is 0.1 x 0.9 / (1 - 0.09) = 0.098901. The Gram is 1 + 9 + 9 + 0.098901 =
    19.098901, and a target in the group scores 0.9 - 0.9/19.098901 = 0.852877: code
    round(216.63) = 217, where unweighted tags would give 220. SE = 5.656854 /
    sqrt(0.32 x 10,000 x 217/254) = 0.108190, Z = 0.3 / 0.108190 = 2.772900.
    """
    n = np.array([1_000.0, 10_000.0, 10_000.0, *[np.nan] * 4])
    fills = _worked(monkeypatch, panel_n=400, n_dense=n)
    assert fills["r2_code"].tolist() == [217, 217]
    assert fills["se"] == pytest.approx([0.108190, 0.086552], abs=5e-7)
    assert fills["z"] == pytest.approx([2.772900, 2.772900], abs=5e-7)
    assert fills["z"] * fills["se"] == pytest.approx([0.3, 0.24], rel=1e-12)


def test_a_larger_panel_shrinks_the_score_less(monkeypatch: pytest.MonkeyPatch) -> None:
    """At panel n = 10,000 the shrinkage is 0.02: d = 0.98, each tag's term 49, the Gram
    148, and a target in the group scores 0.98 - 0.98/148 = 0.973378: code 247."""
    fills = _worked(monkeypatch, panel_n=10_000)
    assert fills["r2_code"].tolist() == [247, 247]


# ── Seam 5: the Analysis's observed MAF floor (#565) ──────────────────────────────────────

#: The floor of an Analysis whose rarest observed association has EAF 0.05, as the Store
#: holds it (a `float32`): rows 0-2 are its tags, row 3 a tag at panel MAF 0.001, which is
#: fitted like any other; rows 4-7 are targets at panel MAF 0.004, 0.05 (the floor itself),
#: 0.05 from the other allele, and 0.3.
_FLOOR = float(np.float32(0.05))
_FLOORED_EAF = np.array([0.2, 0.2, 0.2, 0.999, 0.004, 0.05, 0.95, 0.3])


def test_a_target_rarer_than_the_analysis_s_observed_floor_is_skipped_and_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every target is in perfect LD with the tags, so each would be filled: the one at
    panel MAF 0.004 is below the floor, skipped and counted apart from the missing; the
    one at the floor, and the one at it from the other allele, are kept."""
    vectors = np.full((8, 1), 1 / np.sqrt(8))
    values = np.array([8.0])
    z = np.array([3.0, 3.0, 3.0, 3.0, *[np.nan] * 4])
    se = np.where(np.isnan(z), np.nan, 0.1)
    monkeypatch.setattr(
        kernel, "impute_z_block", lambda *_a, **_k: (np.full(8, 3.0), 0.95)
    )

    def complete(floor: float):
        return complete_block_for_analysis(
            z, se, _FLOORED_EAF, np.arange(8, dtype=np.int64), vectors, values, min_cor=0.7,
            scoring=FillScoring(_REFERENCE_N, score_basis(values, vectors, 400), floor),
        )

    unfloored = complete(0.0)
    assert unfloored.fills["local_index"].tolist() == [4, 5, 6, 7], "fixture: all filled"
    assert len(unfloored.below_floor) == 0 and unfloored.n_missing == 0

    floored = complete(_FLOOR)
    assert floored.fills["local_index"].tolist() == [5, 6, 7]
    assert floored.below_floor.tolist() == [4]
    assert floored.n_missing == 0
    # What it keeps is what the unfloored kernel gave: the floor gates targets, not the fit.
    assert floored.fills.tolist() == unfloored.fills[1:].tolist()


def test_a_0_3_completion_has_no_floor() -> None:
    z, se, _n, values, vectors, _ = _groups()
    result = _complete(z, se, values, vectors, scoring=False)
    assert len(result.fills) == 1 and len(result.below_floor) == 0
