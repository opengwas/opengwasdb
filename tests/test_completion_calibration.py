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
