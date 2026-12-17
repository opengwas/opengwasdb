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

from pathlib import Path

import numpy as np
import pytest

from benchmarks._variable_n_holdout import HeldOut, holdout, holdout_rng, masking_reader
from opengwasdb.completion.block import BlockScoring, run_block
from opengwasdb.completion.checkpoint import BlockCompletionResult
from opengwasdb.completion.ld_panel import LDBlock, load_block, load_ld_eigenvectors
from opengwasdb.completion.r2_score import ReferenceSampleSizes
from opengwasdb.encoding.r2_pred import decode_r2
from opengwasdb.store.observed_maf_floor import ObservedMafFloors
from tests.dbsnp_writer_fixtures import genome as genome
from tests.ld_blocks import write_ld_block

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


# ── Seam 2: disjoint training ────────────────────────────────────────────────────────────

#: A synthetic block's Analysis: N varies over its tags, its largest 20,000 (reference N).
_N_REF = 20_000.0


def _synthetic_block(tmp: Path) -> tuple[LDBlock, np.ndarray, np.ndarray, np.ndarray]:
    """A 60-variant block from the completion tests' LD writer and one Analysis on it: z
    tagging variant 20 with noise, SE for its N, N from 5,000 to 20,000, every fifth row
    unobserved."""
    rng = np.random.default_rng(595)
    snps = [
        (f"1:{1000 + 10 * i}:A:G", float(rng.uniform(0.1, 0.9)), 1000 + 10 * i)
        for i in range(60)
    ]
    write_ld_block(tmp / "EUR" / "1", "1000-1590", snps, write_matrix=False, write_npz=True)
    block = load_block(tmp / "EUR" / "1" / "1000-1590.tsv")
    assert block is not None
    values, vectors = load_ld_eigenvectors(block, 0.9)
    ld = vectors @ np.diag(values) @ vectors.T
    corr = ld / np.sqrt(np.outer(np.diag(ld), np.diag(ld)))
    n = rng.choice([5_000.0, 10_000.0, 20_000.0], 60)
    z = 8.0 * corr[:, 20] * np.sqrt(n / _N_REF) + rng.standard_normal(60)
    se = 1 / np.sqrt(2 * 0.3 * 0.7 * n)
    z[::5] = se[::5] = n[::5] = np.nan
    return block, z, se, n


def _reader(z: np.ndarray, se: np.ndarray, n: np.ndarray):
    """A block reader factory of the one Analysis (index 0), as production's gives a
    `variant_level` Analysis's reads: Z, SE and N."""

    def make_reader(block, alids):
        return [0], lambda ai: (z.copy(), se.copy(), n.copy())

    return make_reader


def _scoring() -> BlockScoring:
    return BlockScoring(
        ReferenceSampleSizes({0: _N_REF}, {}), 1_000, ObservedMafFloors({0: 0.0}, {})
    )


def _complete(block: LDBlock, make_reader) -> BlockCompletionResult:
    result = run_block(
        block.tsv_path, 0.9, 0.7, None, make_reader, prepared=block, scoring=_scoring(),
    )
    assert result is not None
    return result


def test_hidden_rows_reach_the_fit_by_no_route(tmp_path: Path) -> None:
    """Every third observed row is hidden. The masked read is NaN there in Z, SE and N, and
    the truths are kept as read. Replacing the hidden truths by absurd values (Z 1,000, SE
    1e-9, N 1) changes nothing the completion returns, bit for bit: no fill, score, r or
    count reads a hidden row. Without the mask the same change does reach the fills."""
    block, z, se, n = _synthetic_block(tmp_path)
    observed = np.flatnonzero(np.isfinite(z))
    targets = observed[::3]

    def choose(blk, ai, read):
        return targets

    held: list[HeldOut] = []
    reader = masking_reader(_reader(z, se, n), choose, held)
    indices, read = reader(block, block.alids)
    masked = read(0)
    assert list(indices) == [0]
    for array in masked:
        assert np.isnan(array[targets]).all()
    tags = np.flatnonzero(np.isfinite(masked[0]))
    assert len(np.intersect1d(tags, targets)) == 0
    assert np.array_equal(np.sort(np.concatenate([tags, targets])), observed)
    (record,) = held
    assert record.block_id == block.block_id and record.analysis_index == 0
    assert np.array_equal(record.rows, targets)
    assert np.array_equal(record.z, z[targets]) and np.array_equal(record.n, n[targets])

    absurd_z, absurd_se, absurd_n = z.copy(), se.copy(), n.copy()
    absurd_z[targets], absurd_se[targets], absurd_n[targets] = 1_000.0, 1e-9, 1.0
    honest = _complete(block, masking_reader(_reader(z, se, n), choose, []))
    absurd = _complete(block, masking_reader(_reader(absurd_z, absurd_se, absurd_n), choose, []))
    assert len(honest.fills) > 0, "fixture: the masked fit fills"
    assert honest.fills.tobytes() == absurd.fills.tobytes()
    assert honest.quality_rows == absurd.quality_rows
    unmasked = _complete(block, _reader(absurd_z, absurd_se, absurd_n))
    assert unmasked.fills.tobytes() != _complete(block, _reader(z, se, n)).fills.tobytes()


# ── Seam 3: public completion ────────────────────────────────────────────────────────────


def test_with_nothing_hidden_the_harness_completes_as_production_does(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The weighted Dense study of `tests/test_dense_sample_size.py` (`lown` keeps per-variant
    N, `flat` does not), completed by `complete_dense_store`, then by the harness with no
    row hidden under the corrected rule, through the pinned production reader. Each
    Analysis's imputed variants and r2_pred codes are the completed release's exactly, and
    their Z and SE are within the release's codec step. The completed release itself is
    refused as an input."""
    from benchmarks.benchmark_completion_calibration_variable_n import StoreInput, open_harness
    from tests.test_dense_sample_size import _complete_weighted, _rows

    source, completed = _complete_weighted(tmp_path / "prod", genome, monkeypatch, with_n=True)
    store = StoreInput("EUR", source, tmp_path / "prod" / "panel", "EUR", genome, None)
    with open_harness(store) as harness:
        runs = list(harness.complete(["lown", "flat"], harness.block_ids(), "corrected", None))
    assert [run.held for run in runs] == [[]]
    (run,) = runs
    for name in ("lown", "flat"):
        ai = harness.analysis_index(name)
        fills = run.result.fills[run.result.fills["analysis_index"] == ai]
        ours = {
            run.block.alids[int(f["local_index"])]: (
                float(decode_r2(f["r2_code"])), f["z"], f["se"]
            )
            for f in fills
        }
        theirs = {
            cpra: row for cpra, row in _rows(completed, name).items()
            if np.isfinite(row["r2_pred"])
        }
        assert len(theirs) >= 3, "fixture: production fills"
        assert ours.keys() == theirs.keys(), name
        for cpra, (r2, z, se) in ours.items():
            assert r2 == pytest.approx(float(theirs[cpra]["r2_pred"]), abs=1e-6), (name, cpra)
            assert z == pytest.approx(float(theirs[cpra]["z"]), rel=5e-3), (name, cpra)
            assert se == pytest.approx(float(theirs[cpra]["se"]), rel=5e-3), (name, cpra)
    # A completed release is refused: its observed cells were not all the fit's tags.
    done = StoreInput("EUR", completed, tmp_path / "prod" / "panel", "EUR", genome, None)
    with pytest.raises(ValueError, match="Observed-Only"), open_harness(done):
        pass


# ── Seam 4: independent comparisons ──────────────────────────────────────────────────────


def test_each_target_is_filled_skipped_gated_undefined_or_unscored() -> None:
    """Five targets of one pair: row 3 filled, row 5 below the floor, the rest unfilled. What
    the unfilled are depends on the pair's r alone: below 0.7 the gate, None or NaN an
    undefined r, at or above 0.7 a fill production did not keep (no score)."""
    from benchmarks._variable_n_holdout import classify

    rows, filled, below = np.array([3, 5, 7, 9]), np.array([3]), np.array([5])
    assert classify(rows, filled, below, 0.9, 0.7).tolist() == [
        "filled", "below_floor", "not_scored", "not_scored"]
    assert classify(rows, filled, below, 0.5, 0.7).tolist() == [
        "filled", "below_floor", "gate", "gate"]
    for r in (None, float("nan")):
        assert classify(rows, filled, below, r, 0.7).tolist() == [
            "filled", "below_floor", "undefined_r", "undefined_r"]


def test_truths_and_fills_meet_on_the_reference_n_scale() -> None:
    """A fill of Z 2 scored 1 (code 254) imputes z~ = 2; one scored 0.25 (code 64 decodes
    to 0.2520) imputes 2 / sqrt(0.2520). Its truth z 3 at N 2,500 against a reference N
    of 10,000 is z~ = 3 x 2 = 6. A zero score is counted and given no z~, never divided by."""
    from benchmarks._variable_n_holdout import reference_scale

    out = reference_scale(
        fill_z=np.array([2.0, 2.0, 2.0]), code=np.array([254, 64, 0]),
        z_obs=np.array([3.0, 3.0, 3.0]), n_obs=np.array([2_500.0, 10_000.0, 2_500.0]),
        n_ref=np.array([10_000.0, 10_000.0, 10_000.0]),
    )
    assert out["imp"][0] == pytest.approx(2.0)
    assert out["imp"][1] == pytest.approx(2.0 / np.sqrt(64 / 254))
    assert np.isnan(out["imp"][2]) and out["zero_score"].tolist() == [False, False, True]
    assert out["obs"].tolist() == pytest.approx([6.0, 3.0, 6.0])


def _orthogonal(n: int, achieved: float) -> tuple[np.ndarray, np.ndarray]:
    """Two zero-mean series whose squared correlation is ``achieved`` exactly: x of +-1
    and y = x + a e, e orthogonal to x, so r^2 = 1 / (1 + a^2)."""
    x = np.tile([1.0, -1.0, 1.0, -1.0], n // 4)
    e = np.tile([1.0, 1.0, -1.0, -1.0], n // 4)
    return x, x + np.sqrt(1 / achieved - 1) * e


def test_achieved_against_predicted_by_band_with_sparse_bands_set_apart() -> None:
    """Three bands of predicted r2: 200 targets at code 254 (1.0) achieving 0.98, 200 at
    code 216 (0.8504) achieving 0.5, and 100 at code 152 (0.5984), too few to judge. Over
    5 pairs of 3 Analyses: the first band passes (overstatement 0.02, under the approved
    0.05), the second fails (0.3504 over the approved 0.05), the third is sparse and outside
    the mean error, which is (200 x 0.02 + 200 x 0.3504) / 400 = 0.1852."""
    from benchmarks._variable_n_holdout import Tolerances, band_calibration

    x1, y1 = _orthogonal(200, 0.98)
    x2, y2 = _orthogonal(200, 0.5)
    x3, y3 = _orthogonal(100, 0.9)
    r2 = np.concatenate([np.full(200, 1.0), np.full(200, 216 / 254), np.full(100, 152 / 254)])
    clusters = np.tile(np.arange(5), 100)
    analyses = clusters % 3
    out = band_calibration(r2, np.concatenate([x1, x2, x3]), np.concatenate([y1, y2, y3]),
                           clusters, analyses, Tolerances(), "scattered")
    bands = {b["lo"]: b for b in out["bands"]}
    assert bands[0.95]["achieved"] == pytest.approx(0.98) and bands[0.95]["status"] == "pass"
    assert bands[0.8]["achieved"] == pytest.approx(0.5) and bands[0.8]["status"] == "fail"
    assert bands[0.5]["n"] == 100 and bands[0.5]["status"] == "sparse"
    assert out["error"] == pytest.approx((200 * 0.02 + 200 * (216 / 254 - 0.5)) / 400)
    assert out["T1"] == "fail" and out["T2"] == "fail"

    # Without the failing band, the sparse band decides T1. It is immaterial only when
    # production's share of it is known and under 5%. Unknown, either because production
    # made no fills (None) or because the band is not recorded, is inconclusive, never 0.
    keep = r2 != 216 / 254
    x, y = np.concatenate([x1, x2, x3])[keep], np.concatenate([y1, y2, y3])[keep]
    # The empty bands 0.7-0.95 are sparse too, so each needs a known share.
    small = dict.fromkeys((0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95), 0.01)
    unrecorded = {k: v for k, v in small.items() if k != 0.7}
    for share, t1 in ((None, "inconclusive"), (small, "pass"),
                      ({**small, 0.5: 0.20}, "inconclusive"), (unrecorded, "inconclusive")):
        out = band_calibration(r2[keep], x, y, clusters[keep], analyses[keep], Tolerances(),
                               "scattered", share)
        assert (out["T1"], out["T2"]) == (t1, "pass"), share


def test_se_beta_and_interval_coverage_worked_by_hand() -> None:
    """SE: an imputed 0.02 scored 1 against an observed 0.01 at N 2,500 of a reference
    10,000 (0.005 on its scale) is rho = 4. Beta: observed twice imputed, slope 2. Interval:
    |beta_imp - beta_obs| = beta_imp of 1..4 within 1.96 x SE 1 covers one of four."""
    from benchmarks._variable_n_holdout import beta_summary, interval_coverage, se_ratio

    rho = se_ratio(np.array([0.02]), np.array([1.0]), np.array([0.01]),
                   np.array([2_500.0]), np.array([10_000.0]))
    assert rho.tolist() == pytest.approx([4.0])
    imputed = np.array([1.0, 2.0, 3.0, 4.0])
    assert beta_summary(imputed, 2 * imputed)["slope"] == pytest.approx(2.0)
    coverage = interval_coverage(imputed, 2 * imputed, np.ones(4))
    assert (coverage["covered"], coverage["n"]) == (1, 4)
    assert coverage["share"] == pytest.approx(0.25)


def test_signal_errors_count_false_and_missed_hits_with_their_denominators() -> None:
    """Four targets: imputed Z 6 / observed 6 (a true hit), 6 / 1 (false: observed p above
    1e-5), 1 / 6 (missed) and an unfilled one observed at 7 (missed). Two imputed hits are
    under the 20 T6 needs, so T6 is inconclusive, never a pass."""
    from benchmarks._variable_n_holdout import Tolerances, signal_errors

    out = signal_errors(np.array([True, True, True, False]),
                        np.array([6.0, 6.0, 1.0, np.nan]), np.array([6.0, 1.0, 6.0, 7.0]),
                        Tolerances())
    assert (out["imputed_hits"], out["false_hits"]) == (2, 1)
    assert (out["observed_hits"], out["missed_hits"]) == (3, 2)
    assert out["T6"] == "inconclusive"


@pytest.mark.parametrize(
    ("evidence", "controls", "inputs", "want"),
    [
        ({"T1": "pass", "T2": "pass", "T3": "pass", "T4": "pass", "T5": "pass", "T6": "pass"},
         True, True, "PASS"),
        ({"T1": "pass", "T2": "pass", "T3": "pass", "T4": "pass", "T5": "pass"},
         True, True, "INCONCLUSIVE"),
        ({"T1": "pass", "T2": "pass", "T3": "pass", "T4": "pass", "T5": "pass",
          "T6": "inconclusive"}, True, True, "INCONCLUSIVE"),
        ({"T1": "pass", "T2": "pass", "T3": "pass", "T4": "pass", "T5": "pass", "T6": "pass"},
         None, True, "INCONCLUSIVE"),
        ({"T1": "pass", "T2": "pass", "T3": "pass", "T4": "pass", "T5": "pass", "T6": "pass"},
         True, False, "INCONCLUSIVE"),
        ({"T1": "fail", "T2": "pass", "T3": "sparse", "T4": "pass", "T5": "pass",
          "T6": "pass"}, True, True, "FAIL"),
    ],
    ids=["all-pass", "t6-absent", "t6-inconclusive", "controls-unknown", "inputs-unapproved",
         "one-fail"],
)
def test_a_verdict_passes_only_on_complete_evidence(
    evidence: dict[str, str], controls: bool | None, inputs: bool, want: str
) -> None:
    """The offered verdict: PASS only when every T is a pass, the controls were identical
    under both rules and the inputs approved; any fail is FAIL; anything else, absent,
    sparse or inconclusive, is INCONCLUSIVE. It is offered for the owner, not asserted."""
    from benchmarks._variable_n_holdout import verdict

    out = verdict(evidence, controls_identical=controls, inputs_approved=inputs,
                  tolerances_approved=True)
    assert out["verdict"] == want
    assert "owner" in out["status"]


def test_the_default_tolerances_are_the_owner_approved_ones_and_any_change_is_not() -> None:
    """The owner approved the proposed tolerances on 17 Dec 2026 (#595). The defaults carry
    that approval. A configured change keeps its values, names what differs and is not
    approved. Complete passing evidence then stays INCONCLUSIVE, since the gates are not
    the agreed ones. A recorded result's `to_dict` reads back as the same tolerances."""
    import json

    from benchmarks._variable_n_holdout import Tolerances, verdict

    agreed = Tolerances()
    assert agreed.approval["approved"] is True
    assert "issuecomment-7814335688" in agreed.approval["ruling"]
    assert (agreed.over_high, agreed.over_mid, agreed.under) == (0.05, 0.10, 0.10)
    assert dict(agreed.error) == {"scattered": 0.05, "contiguous": 0.08}
    assert (agreed.se_ratio, agreed.beta_slope) == ((0.90, 1.20), (0.90, 1.10))
    assert (agreed.coverage_high, agreed.coverage_mid) == (0.92, 0.80)
    assert (agreed.false_hit_share, agreed.min_imputed_hits) == (0.05, 20)
    assert (agreed.min_band_targets, agreed.min_band_clusters, agreed.min_band_analyses,
            agreed.full_n) == (200, 5, 3, 0.9)

    looser = Tolerances(over_high=0.08, error={"scattered": 0.05, "contiguous": 0.10})
    assert looser.approval["approved"] is False
    assert looser.approval["differs"] == ["error", "over_high"]

    passing = dict.fromkeys(("T1", "T2", "T3", "T4", "T5", "T6"), "pass")
    for tol, want in ((agreed, "PASS"), (looser, "INCONCLUSIVE")):
        out = verdict(passing, controls_identical=True, inputs_approved=True,
                      tolerances_approved=tol.approval["approved"])
        assert out["verdict"] == want

    path = Path(__import__("tempfile").mkdtemp()) / "tol.json"
    path.write_text(json.dumps(looser.to_dict()))
    assert Tolerances.from_json(path) == looser


def test_a_material_sparse_band_alone_calls_for_the_extension() -> None:
    """R is extended once (protocol §8) exactly when the verdict's T1 is inconclusive under
    either scheme: a sparse band holding a material share of production's fills. A fail,
    absent evidence or a sparse band elsewhere does not call for it."""
    from benchmarks.benchmark_completion_calibration_variable_n import extension_needed

    def summary(scattered: str, contiguous: str) -> dict:
        return {"measures": {
            "corrected/scattered/variable_n/full": {"T1": scattered},
            "corrected/contiguous/variable_n/full": {"T1": contiguous},
            "old/scattered/variable_n/full": {"T1": "inconclusive"},
            "corrected/scattered/variable_n/mid": {"T1": "inconclusive"},
        }}

    assert extension_needed(summary("pass", "inconclusive"))
    assert extension_needed(summary("inconclusive", "fail"))
    for other in ("pass", "fail", "absent"):
        assert not extension_needed(summary(other, "pass"))


def test_the_extension_is_drawn_once_from_the_plan_and_then_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Store whose first evaluation calls for the extension is evaluated once more, on R
    and E together. That second result stands even if it is still inconclusive: no third
    pass. A plan without E stops the run."""
    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_holdout import Tolerances

    seen: list[list[str]] = []

    def fake(harness: object, store: object, blocks: list[str], tol: object,
             **_: object) -> dict:
        seen.append(blocks)
        t1 = {"measures": {f"corrected/{s}/variable_n/full": {"T1": "inconclusive"}
                           for s in ("scattered", "contiguous")}}
        return {**t1, "pass": len(seen)}

    monkeypatch.setattr(driver, "_evaluate_blocks", fake)
    store = {"blocks": {"R": ["1/a", "1/b"], "E": ["2/c"], "S": {}}}
    harness = type("H", (), {"store": type("S", (), {"label": "EUR"})})()
    out = driver.evaluate_store(harness, store, Tolerances(), draws=0, seed=595,
                                inputs_approved=True)
    assert seen == [["1/a", "1/b"], ["1/a", "1/b", "2/c"]]
    assert out["pass"] == 2 and out["extension"] == {"needed": True, "used": True, "blocks": 1}
    with pytest.raises(ValueError, match="extension"):
        driver.evaluate_store(harness, {"blocks": {"R": [], "S": {}}}, Tolerances(), draws=0,
                              seed=595, inputs_approved=True)


# ── The plan: selection and the evaluation gate (protocol §5, §10) ───────────────────────


def test_analyses_fall_into_classes_by_scope_and_largest_n() -> None:
    """A: keeps per-variant N and its largest differs from its sample_size; B: keeps N and
    its largest equals it; C: keeps none. Excluded Analyses are in no class."""
    from benchmarks._variable_n_plan import analysis_classes

    rows = [("a1", "variant_level", 99_432.0, 29_612.0), ("a2", "variant_level", 19_133.0,
            19_500.0), ("b", "variant_level", 99_432.0, 99_432.0), ("c", "analysis_level",
            5_000.0, None), ("x", "variant_level", 1_000.0, 14.0)]
    got = analysis_classes(rows, exclude={"x"})
    assert got == {"A": [("a1", 29_612 / 99_432), ("a2", 19_500 / 19_133)],
                   "B": [("b", 1.0)], "C": [("c", 1.0)]}


def test_selection_fills_each_stratum_carries_a_shortfall_on_and_keeps_forced_analyses() -> None:
    """A wants 3, 3, 1 and 1 from the ratio strata [0, 0.5), [0.5, 0.95), [0.95, 1) and
    (1, inf), which hold 1, 5, 0 and 2: the first gives its one and carries 2 on, the
    second gives all 5, the third none and carries 1 on, the last its 2: eight in all. A
    forced Analysis is drawn first and counts against its stratum. The same seed draws the
    same Analyses."""
    from benchmarks._variable_n_plan import select_class

    population = [("s0", 0.3), *[(f"s1-{i}", 0.7) for i in range(5)], ("s3a", 1.2), ("s3b", 1.5)]
    allocation = [3, 3, 1, 1]
    first = select_class(population, allocation, forced={"s1-4"}, seed=(595, 0, 1))
    assert sorted(first["selected"]) == sorted(
        ["s0", *[f"s1-{i}" for i in range(5)], "s3a", "s3b"])
    assert first["shortfall"] == 0
    small = select_class(population, [1, 1, 0, 0], forced={"s1-4"}, seed=(595, 0, 1))
    assert "s1-4" in small["selected"] and len(small["selected"]) == 2
    assert small == select_class(population, [1, 1, 0, 0], forced={"s1-4"}, seed=(595, 0, 1))


def test_signal_blocks_are_the_strongest_outside_the_random_set() -> None:
    from benchmarks._variable_n_plan import signal_blocks

    peaks = {"1/a": 9.0, "1/b": 12.0, "2/c": 3.0, "2/d": 12.0, "3/e": 7.0}
    assert signal_blocks(peaks, exclude={"2/d"}, k=3) == ["1/b", "1/a", "3/e"]


def _plan(tmp_path: Path, *, approved: bool = True) -> tuple[Path, str]:
    import hashlib
    import json

    root = tmp_path / "store.opengwasdb"
    root.mkdir(exist_ok=True)
    (root / "manifest.json").write_text('{"store_id": "x"}')
    plan = {
        "protocol": "notes/595-protocol.md", "seed": 595, "stores": [{
            "label": "EUR", "root": str(root), "ld_dir": str(tmp_path), "ancestry": "EUR",
            "byte_genome": str(tmp_path / "g"), "max_components": 200,
            "manifest_sha256": hashlib.sha256(b'{"store_id": "x"}').hexdigest(),
            "approved": approved, "analyses": {"A": [], "B": [], "C": []},
            "blocks": {"R": [], "S": {}},
        }],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_evaluation_stops_without_the_plan_hash_its_approval_or_its_inputs(
    tmp_path: Path,
) -> None:
    """The plan is read only under its recorded sha256, with every input approved, present
    and holding the manifest the plan names; each lack stops evaluation, by name."""
    from benchmarks._variable_n_plan import PlanRefused, load_plan

    path, digest = _plan(tmp_path)
    assert load_plan(path, digest)["stores"][0]["label"] == "EUR"
    with pytest.raises(PlanRefused, match="sha256"):
        load_plan(path, None)
    with pytest.raises(PlanRefused, match="sha256"):
        load_plan(path, "0" * 64)
    unapproved, digest2 = _plan(tmp_path, approved=False)
    with pytest.raises(PlanRefused, match="approved"):
        load_plan(unapproved, digest2)
    path, digest = _plan(tmp_path)
    (tmp_path / "store.opengwasdb" / "manifest.json").write_text('{"store_id": "y"}')
    with pytest.raises(PlanRefused, match="manifest"):
        load_plan(path, digest)
    (tmp_path / "store.opengwasdb" / "manifest.json").unlink()
    with pytest.raises(PlanRefused, match="missing"):
        load_plan(path, digest)


# ── End to end, on the synthetic weighted study ──────────────────────────────────────────


def _study(tmp: Path, genome: Path) -> tuple[Path, Path]:
    """The weighted study of `tests/test_dense_sample_size.py`, Observed-Only, with `lown`'s
    sample_size recorded at 40,000 against its largest stored N of 10,000 (class A, as
    GCST90239668 is) and `flat` keeping no N (class C), and its two-cluster panel."""
    from tests.cpra_stores import set_analyses_cells
    from tests.test_dense_sample_size import _two_cluster_panel, _weighted_study, build_study

    tmp.mkdir(parents=True)
    source = build_study(tmp, genome, _weighted_study(tmp))
    set_analyses_cells(source, "sample_size", "40000", only="lown")
    return source, _two_cluster_panel(tmp / "panel")


def test_the_harness_runs_end_to_end_and_offers_no_pass_on_thin_evidence(
    genome: Path, tmp_path: Path
) -> None:
    """plan, then evaluate, through the command line on a 10-variant study.
    - The plan is drawn unapproved and evaluation refuses it until it is approved.
    - Every hidden target is counted under one outcome, beside its denominator.
    - The control is identical under both rules.
    - Thin evidence gives INCONCLUSIVE under the approved tolerances, never PASS.
    - The same plan evaluates to the same numbers twice.
    - The z-scale run counts both pairs."""
    import hashlib
    import json

    from benchmarks._variable_n_plan import PlanRefused
    from benchmarks.benchmark_completion_calibration_variable_n import main

    source, panel = _study(tmp_path / "study", genome)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({
        "protocol": "synthetic", "seed": 595, "random_blocks": 1, "signal_blocks": 1,
        "min_eligible": 4, "stores": [{
            "label": "EUR", "root": str(source), "ld_dir": str(panel), "ancestry": "EUR",
            "byte_genome": str(genome), "max_components": None,
            "allocation": {"A": [1, 0, 0, 0], "B": 0, "C": 1},
        }],
    }))
    plan_path = tmp_path / "plan.json"
    main(["plan", "--spec", str(spec), "--out", str(plan_path)])
    plan = json.loads(plan_path.read_text())
    (entry,) = plan["stores"]
    assert entry["approved"] is False
    assert entry["analyses"] == {"A": ["lown"], "B": [], "C": ["flat"]}
    # One block in the panel: R takes it, so the extension and the signal set are empty.
    assert entry["blocks"] == {"R": ["1/100001-100021"], "E": [], "S": {"lown": []}}

    out = tmp_path / "result.json"

    def evaluate() -> dict:
        digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        main(["evaluate", "--plan", str(plan_path), "--plan-sha256", digest,
              "--bootstrap", "20", "--out", str(out)])
        return json.loads(out.read_text())

    with pytest.raises(PlanRefused, match="approved"):
        evaluate()
    entry["approved"] = True
    plan_path.write_text(json.dumps({**plan, "stores": [entry]}))
    first, second = evaluate(), evaluate()
    result = first["stores"]["EUR"]
    assert result == second["stores"]["EUR"]
    assert first["tolerances"]["approval"]["approved"] is True
    assert result["verdict"]["tolerances_approved"] is True
    # Seven observed rows each: ceil(0.2 x 7) = 2 hidden per Analysis, scheme and rule.
    assert result["targets"] == 2 * 2 * 2 * 2
    assert len(result["fill_coverage"]) == 2 * 2 * 2, "rule x scheme x class"
    for row in result["fill_coverage"]:
        assert row["targets"] == 2 and sum(row[o] for o in
            ("filled", "below_floor", "gate", "undefined_r", "not_scored")) == 2
    for stratum in ("full", "mid", "low"):
        assert f"corrected/scattered/variable_n/{stratum}" in result["measures"]
    assert result["ineligible_pairs"] == 0 and result["zero_scores"] == 0
    # Production made no fills here, so a sparse band's weight is unknown: inconclusive,
    # which calls for the extension, and there is none to draw.
    assert result["production"] == {"fills": 0, "share": None}
    assert result["extension"] == {"needed": True, "used": False, "blocks": 0}
    offered = result["verdict"]
    assert offered["controls_identical"] is True and offered["inputs_approved"] is True
    assert offered["verdict"] == "INCONCLUSIVE"
    assert offered["evidence"]["T6"] == "inconclusive"

    zout = tmp_path / "zscale.json"
    digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    main(["zscale", "--plan", str(plan_path), "--plan-sha256", digest, "--scales", "1,3",
          "--out", str(zout)])
    z = json.loads(zout.read_text())["EUR"]
    assert z["pairs"] == 2 and set(z["by_scale"]) == {"1.0", "3.0"}
    assert z["by_scale"]["1.0"]["flips_from_1"] == 0


def test_a_probe_refit_scales_z_tilde_by_the_reference_n_ratio(tmp_path: Path) -> None:
    """Z1's refit of a dumped fit input, the synthetic block's Analysis at one N of 29,612.
    At reference N 29,612, z~ is z and every weight 1: the same fit as z at scale 1 with the
    weights fixed at 29,612, bit for bit. At 99,432, z~ is z x sqrt(99,432 / 29,612) with
    every weight 0.298: the elastic net renormalises equal weights (the #587 finding), so
    its r is the scale-sqrt(3.36) refit's, to rounding."""
    from benchmarks.benchmark_completion_calibration_variable_n import refit_probe

    block, z, _, _ = _synthetic_block(tmp_path)
    values, vectors = load_ld_eigenvectors(block, 0.9)
    n = np.where(np.isfinite(z), 29_612.0, np.nan)
    path = tmp_path / "probe.npz"
    np.savez(path, z=z, n=n, vectors=block.oriented_eigenvectors(vectors), values=values)
    c = float(np.sqrt(99_432 / 29_612))
    at_new, at_base, at_one, at_c, unweighted = refit_probe(
        path, [29_612.0, 99_432.0], [1.0, c], 29_612.0
    )
    assert np.isfinite(at_new), "fixture: the fit gives an r"
    assert at_new == at_one
    assert at_base == pytest.approx(at_c, abs=1e-6)
    assert unweighted == pytest.approx(at_one, abs=1e-6)
