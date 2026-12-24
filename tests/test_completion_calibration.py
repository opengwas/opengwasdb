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

import os
import select
import shutil
import stat
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmarks._variable_n_holdout import HeldOut, holdout, holdout_rng, masking_reader
from opengwasdb.completion.block import (
    BlockReaderFactory,
    BlockScoring,
    ObservedReader,
    run_block,
)
from opengwasdb.completion.checkpoint import BlockCompletionResult
from opengwasdb.completion.ld_panel import LDBlock, load_block, load_ld_eigenvectors
from opengwasdb.completion.r2_score import ReferenceSampleSizes
from opengwasdb.encoding.r2_pred import decode_r2
from opengwasdb.store.observed_maf_floor import ObservedMafFloors
from tests.dbsnp_writer_fixtures import genome as genome
from tests.ld_blocks import write_ld_block
from tests.store_reads import chunk_reads, duplicate_chunk_keys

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


def _hybrid_study(
    tmp: Path, genome: Path, monkeypatch: pytest.MonkeyPatch, *, crossover: bool = False,
    rare_overflow: bool = False, overflow_eaf: float = 0.1,
) -> tuple[Path, Path]:
    """An Observed-Only Hybrid of the two-cluster study, its Dense Component the panel's
    rows (`tests/hybrid_sample_size_study.build_study`):
    - `lown` (class A) and `even` (class B) observe the seven tags at N 1,000 to 10,000,
      and 3:100002:A:C, off the panel and so in the Overflow, at N 20,000: their largest N
      is in the Overflow alone. `lown`'s sample_size is 40,000, `even`'s 20,000.
    - `flat` (class C) observes the tags at a constant 10,000.
    - `wide` observes every panel row, so the cluster-B targets are on the axis.
    Every row's panel frequency is 0.4, so each Analysis's Observed MAF Floor is too.

    With ``crossover``, a second LD block, `_CROSSOVER_BLOCK`: five more Dense tags, which
    `lown` and `even` observe at N 5,000 with beta 0.0185 (so z~ is 3.7 at reference N
    40,000 and 2.62 at 20,000), and 1:100027:G:A, which they observe off the panel, in the
    Overflow, at N 20,000. The LD block extends the Dense axis to it, so a completion
    attempts it there and the fold overwrites the attempt with the observation: a crossover
    (spec §12).

    With ``rare_overflow``, `lown` observes 3:100002:A:C at frequency 0.1, so its lowest MAF
    lies in its Overflow alone: its Observed MAF Floor is 0.1, its Dense Component's 0.4
    (``overflow_eaf`` another frequency there: 0.001 is stored exactly, an EAF exception)."""
    import tests.hybrid_sample_size_study as hybrid
    from tests.cpra_stores import set_analyses_cells
    from tests.test_dense_sample_size import (
        _CLUSTER_A,
        _CLUSTER_B_TAGS,
        _CLUSTER_B_TARGETS,
        _REFERENCE_N,
        _two_cluster_panel,
    )

    tags = [*_CLUSTER_A, *_CLUSTER_B_TAGS]
    panel_rows = [(pos, alt, ref) for pos, alt, ref, _ in tags] + list(_CLUSTER_B_TARGETS)

    def row(chrom: str, pos: int, ref: str, alt: str, n: float, beta: float = 0.02,
            eaf: float = 0.4) -> tuple:
        return (chrom, pos, ref, alt, beta, 0.01 * np.sqrt(_REFERENCE_N / n), eaf)

    varying = [row("1", pos, ref, alt, n) for pos, alt, ref, n in tags]
    varying.append(row("3", 100_002, "A", "C", 20_000))
    sizes = [str(n) for *_, n in tags] + ["20000"]
    if crossover:
        second, (pos, alt, ref) = _CROSSOVER_BLOCK[:-1], _CROSSOVER_BLOCK[-1]
        panel_rows += second
        varying += [row("1", p, r, a, 5_000, 0.0185) for p, a, r in second]
        varying.append(row("1", pos, ref, alt, 20_000))
        sizes += ["5000"] * len(second) + ["20000"]
    lown = list(varying)
    if rare_overflow:
        lown[len(tags)] = row("3", 100_002, "A", "C", 20_000, eaf=overflow_eaf)
    study = {
        "lown": ("hg38", lown, sizes),
        "even": ("hg38", varying, sizes),
        "flat": ("hg38", [row("1", pos, ref, alt, _REFERENCE_N) for pos, alt, ref, _ in tags],
                 ["10000"] * len(tags)),
        "wide": ("hg38", [row("1", pos, ref, alt, _REFERENCE_N) for pos, alt, ref in panel_rows],
                 ["10000"] * len(panel_rows)),
    }
    tmp.mkdir(parents=True)
    manifest = hybrid.write_study(tmp, study, opt_out={})
    (tmp / "extract.tsv").write_text(manifest.read_text())
    monkeypatch.setattr(hybrid, "PANEL", tuple(f"1:{p}:{r}:{a}" for p, a, r in panel_rows))
    source = hybrid.build_study(tmp, genome, manifest)
    set_analyses_cells(source, "sample_size", "40000", only="lown")
    set_analyses_cells(source, "sample_size", "20000", only="even")
    panel = _two_cluster_panel(tmp / "panel")
    if crossover:
        from tests.test_cpra_completion import _write_panel_block

        _write_panel_block(panel, "100022-100027", [
            (f"1:{p}:{r}:{a}", p, a, 0.4, "") for p, a, r in _CROSSOVER_BLOCK])
    return source, panel


#: `_hybrid_study`'s second LD block with ``crossover``, (position, ALT, REF) on the fixture
#: genome's chr1: five Dense tags, then the crossover, which the Dense Component lacks.
_CROSSOVER_BLOCK = [(100_022, "T", "C"), (100_023, "A", "G"), (100_024, "C", "T"),
                    (100_025, "G", "A"), (100_026, "A", "C"), (100_027, "A", "G")]


def _z_dependent_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fit replaced by one that passes the gate and predicts, everywhere, the weighted
    mean of the observed z it is given: a fill moves with any tag's z, SE (through the
    score) or N (through the weights)."""
    from opengwasdb.completion import block

    def fit(
        z: np.ndarray, vectors: np.ndarray, values: np.ndarray, *, min_cor: float,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        seen = np.isfinite(z)
        w = np.ones(len(z)) if sample_weight is None else np.asarray(sample_weight)
        mean = float(np.sum(z[seen] * w[seen]) / np.sum(w[seen]))
        return np.full(len(z), mean), 0.9

    monkeypatch.setattr(block, "impute_z_block", fit)


_HYBRID_IDS = ["lown", "even", "flat"]


@pytest.fixture(scope="module")
def hybrid_case(
    genome: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, Path, dict[str, dict[str, tuple[float, float, float]]]]:
    """`_hybrid_study`, and production's fills of it (`complete_hybrid_store`, under
    `_z_dependent_fit`): each selected Analysis's imputed cells by CPRA, (r2_pred, z, se)."""
    from ogquery.release import open_release

    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
    from tests.dbsnp_writer_fixtures import study_dbsnp

    tmp = tmp_path_factory.mktemp("hybrid-calibration")
    with pytest.MonkeyPatch.context() as patch:
        _z_dependent_fit(patch)
        source, panel = _hybrid_study(tmp / "study", genome, patch)
        completed = tmp / "completed.opengwasdb"
        complete_hybrid_store(source, completed, PanelSource(str(panel), "EUR"),
                              byte_genome=genome, dbsnp=study_dbsnp(genome))
    release = open_release(completed)
    axis = release.variant_axis(aliases=False)
    production = {}
    with release.query() as q:
        for name in _HYBRID_IDS:
            found = q.analysis(name)
            cpras = axis.identity_by_indices(
                np.asarray(found["variant_index"], dtype=np.int64),
                expect_space=axis.index_space)["cpra"]
            production[name] = {
                str(c): (float(found["r2_pred"][k]), float(found["z"][k]), float(found["se"][k]))
                for k, c in enumerate(cpras) if np.isfinite(found["r2_pred"][k])
            }
    return source, panel, production


def test_on_a_hybrid_the_harness_reads_production_s_n_and_floors_and_completes_as_it_does(
    genome: Path, hybrid_case: tuple, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """On a Hybrid whose largest N lies in the Overflow alone, the harness reads each rule's
    reference N as production does: the corrected one is the Overflow's 20,000 (the Dense
    Component holds at most 10,000), the old one each sample_size. With nothing hidden its
    fills are `complete_hybrid_store`'s, variant for variant and code for code, Z and SE
    within the codec step.

    Its floors are production's too: the ones its build recorded (#568), and, for a Hybrid
    built before #568 that records none (OGS-00011's 13 Dec release), the ones
    `complete_hybrid_store` derives and applies over both components, never refused nor
    floored over the Dense Component alone: `lown`'s 0.1, observed in its Overflow only,
    not the Dense Component's 0.4.

    The review's finding: every block visited kept every variable-N Analysis's raw stored N,
    unmasked runs included, which hold nothing out. A block's stored N is read once, with
    its Z and SE, at the fitted Analyses' columns alone (`_read_observed`); a holdout takes
    only rows with their own N, here once `lown`'s cluster-A rows have none."""
    from benchmarks import benchmark_completion_calibration_variable_n as driver

    source, panel, production = hybrid_case
    _z_dependent_fit(monkeypatch)
    store = driver.StoreInput("EUR", source, panel, "EUR", genome, None)
    real_read = driver._read_observed

    with driver.open_harness(store) as harness:
        assert harness.hybrid and harness.floor_source == "recorded"
        assert harness.largest == _owners_largest(source) and harness.largest
        index = {a: harness.analysis_index(a) for a in _HYBRID_IDS}
        reference = {r: {a: harness.plans[r].reference_n.of(i) for a, i in index.items()}
                     for r in driver.RULES}
        (plain,) = harness.complete(_HYBRID_IDS, harness.block_ids(), "corrected", None)

        def cluster_a_without_n(*args: Any) -> Any:
            observed = real_read(*args)
            assert set(observed.columns) == set(index.values()), "the fitted Analyses alone"
            sizes = observed.n
            assert sizes is not None and np.isfinite(sizes[index["lown"]][:7]).all(), (
                "fixture: lown's seven tags carry N")
            sizes[index["lown"]][:5] = np.nan
            return observed

        monkeypatch.setattr(driver, "_read_observed", cluster_a_without_n)
        harness.min_eligible = 2
        (masked,) = harness.complete(_HYBRID_IDS, harness.block_ids(), "corrected",
                                     "scattered")
    held = {h.analysis_index: set(h.rows.tolist()) for h in masked.held}
    assert held[index["lown"]] <= {5, 6} and len(held[index["lown"]]) == 1
    assert len(held[index["even"]]) == 2, "fixture: ceil(0.2 x 7) of its own rows"
    assert reference == {"old": {"lown": 40000, "even": 20000, "flat": 10000},
                         "corrected": {"lown": 20000, "even": 20000, "flat": 10000}}
    for name in _HYBRID_IDS:
        fills = plain.result.fills[plain.result.fills["analysis_index"] == index[name]]
        ours = {plain.block.alids[int(f["local_index"])]: (float(decode_r2(f["r2_code"])),
                                                           f["z"], f["se"]) for f in fills}
        theirs = production[name]
        assert len(theirs) == 3, ("fixture: production fills each target", name)
        assert ours.keys() == theirs.keys(), name
        for cpra, (r2, z, se) in ours.items():
            assert r2 == pytest.approx(theirs[cpra][0], abs=1e-6), (name, cpra)
            assert z == pytest.approx(theirs[cpra][1], rel=5e-3), (name, cpra)
            assert se == pytest.approx(theirs[cpra][2], rel=5e-3), (name, cpra)
    with driver.open_harness(store, workers=2) as two:
        assert two.largest == _owners_largest(source), "the n plane alone, split"
    _assert_derives_production_s_floors(genome, tmp_path, monkeypatch)


def _owners_largest(release: Path) -> dict[int, float]:
    """Each Analysis's largest stored N over a Hybrid's both components, by their owners."""
    from opengwasdb.store.largest_sample_size import (
        grid_largest_sample_sizes,
        larger_sample_sizes,
        sequence_largest_sample_sizes,
    )
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.hybrid import dense_component_path

    return larger_sample_sizes(grid_largest_sample_sizes(open_store(dense_component_path(
        release))), sequence_largest_sample_sizes(release))


def _assert_grid_shares_are_grid_floors(tmp_path: Path) -> None:
    """On a Dense grid whose every Analysis floors at its own row, with a frequency without
    a Z, the band pass's grid shares (as cut by the caller) joined are `grid_floors`'."""
    import functools

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from opengwasdb.layouts.dense.build import NormalisedAssociation
    from opengwasdb.store.observed_maf_floor import grid_floors
    from opengwasdb.store.open import open_store
    from opengwasdb.variants import CanonicalVariant
    from tests.dense_sources import build_dense_from_records

    rows, ids = 8, [f"a{k}" for k in range(5)]
    records = [
        NormalisedAssociation(analysis_id=a, variant=CanonicalVariant("1", r + 1, "A", "G"),
                              z=1.0, se=0.2,
                              eaf=0.02 * (k + 1) + 0.01 * r if r == (2 * k + 1) % rows
                              else 0.45 - 0.01 * k)
        for k, a in enumerate(ids) for r in range(rows) if (k, r) != (4, 0)
    ]
    path = build_dense_from_records(records, tmp_path / "floored.opengwasdb",
                                    store_id="floored", release_id="floored-v1",
                                    reference_assembly="GRCh38", chunk_shape=(2, 2)).output_path
    owners = grid_floors(open_store(path), ids)
    assert len(set(owners.texts())) == len(ids), f"fixture: floors {owners.texts()}"
    shares = [driver._grid_share(str(path), tuple(ids), True, k) for k in range(-(-rows // 3))]
    joined = functools.reduce(ObservedMafFloors.lower, [s.floors for s in shares if s.floors])
    assert joined == owners, (joined.texts(), owners.texts())


def _assert_peaks_came_from_the_floors_z(harness: Any, ids: list[str]) -> None:
    """Where a plan derives floors, its peaks are the one-process completion reader's and
    come from the floors' own read of `z` (the band pass): the peak pass reads no `z`."""
    blocks = harness.block_ids()
    reference = _completion_reader_peaks(harness, ids, blocks)
    assert any(reference.values()), "fixture: an observed peak"
    with pytest.MonkeyPatch.context() as counted, chunk_reads(counted, ("z",)) as reads:
        assert harness.observed_peaks(ids, blocks) == reference
    assert reads["z"] == [], "the peaks read z again after the floors' band pass"


def _assert_overflow_shares_read_each_plane_once(
    release: Path, ids: list[str], tmp_path: Path
) -> None:
    """A Hybrid's Overflow floors and largest N, derived in shares, are the owners'
    (`sequence_floors`, `sequence_largest_sample_sizes`), and read the planes they need
    once between the shares: `z`, `se`, `eaf`, `n` and `variant_index` once each, the EAF
    baseline once a share; and no share builds another's positions. The review found every
    share building every window's positions, and each window reading every plane,
    `variant_index` twice, and gathering the baseline again. The fix-5 review's: a cell
    with Z and EAF but no SE (partial) is refused as `sequence_floors` refuses it, where
    the shares had taken its frequency (0.0998 against the Dense Component's 0.4)."""
    import functools
    import shutil

    import zarr
    from ogquery.associations.cells import Cells
    from ogquery.associations.record import InvalidAssociations

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from opengwasdb.store.largest_sample_size import (
        larger_sample_sizes,
        sequence_largest_sample_sizes,
    )
    from opengwasdb.store.observed_maf_floor import ObservedMafFloors, sequence_floors
    from opengwasdb.store_reader.associations import CsrReader
    from opengwasdb.store_reader.hybrid import dense_component_path
    from tests.store_reads import element_reads, times_read

    group = zarr.open_group(str(release / "data.zarr" / "ragged"), mode="r")
    total, parts = int(group["z"].shape[0]), 2
    assert total >= parts and "eaf_baseline" in group and "n" in group, "fixture: an Overflow"
    built: list[int] = []
    real = Cells.positions

    def counted(cls: Any, pos: Any) -> Any:
        built.append(len(pos))
        return real(pos)

    with pytest.MonkeyPatch.context() as m, element_reads(m) as counts:
        m.setattr(Cells, "positions", classmethod(counted))
        shares = [driver._overflow_share(str(release), tuple(ids), True, k, parts)
                  for k in range(parts)]
    for name in ("z", "se", "eaf", "n", "variant_index"):
        assert times_read(counts, group[name]) == 1, (name, times_read(counts, group[name]))
    assert times_read(counts, group["eaf_baseline"]) <= parts
    assert sum(built) <= total, f"{sum(built)} positions built for {total} cells"
    owner = sequence_floors(functools.partial(CsrReader.open, release, requires_mask=False), ids)
    assert functools.reduce(ObservedMafFloors.lower, [s.floors for s in shares]) == owner
    largest = functools.reduce(larger_sample_sizes, [s.largest for s in shares])
    assert largest == sequence_largest_sample_sizes(release) and largest, "fixture: N"
    partial = Path(shutil.copytree(release, tmp_path / "partial-se.opengwasdb"))
    zarr.open_group(str(partial / "data.zarr" / "ragged"), mode="r+")["se"][0] = np.nan
    with pytest.raises(InvalidAssociations, match="partial"):
        sequence_floors(functools.partial(CsrReader.open, partial, requires_mask=False), ids)
    with pytest.raises(InvalidAssociations, match="partial"):
        for k in range(parts):
            driver._overflow_share(str(partial), tuple(ids), True, k, parts)
    # The fix-6 review: over two workers the owner's refusal could not cross back (it does
    # not pickle), so the pool broke and the cell was lost. It names the same cell however
    # many workers derive the floors.
    refused = []
    for workers in (1, 2):
        with pytest.raises(ValueError, match="partial") as caught:
            driver.release_values(partial, dense_component_path(partial), ids, True, True,
                                  workers)
        refused.append((type(caught.value), str(caught.value)))
    assert refused[0] == refused[1] and "(variant " in refused[0][1], refused


class _CountedArray:
    """A 1-D array read as zarr reads one (``[a:b]``, ``.chunks``, ``.shape``), counting
    each inner chunk a read touches."""

    def __init__(self, values: np.ndarray, chunk: int) -> None:
        self.values, self.chunks, self.shape = values, (chunk,), values.shape
        self.reads: dict[int, int] = {}

    def __getitem__(self, key: slice) -> np.ndarray:
        start, stop, _ = key.indices(len(self.values))
        for c in range(start // self.chunks[0], -(-stop // self.chunks[0])):
            self.reads[c] = self.reads.get(c, 0) + 1
        return self.values[key]


def _assert_exceptions_read_by_band() -> None:
    """The fix-6 review: the band pass held the whole EAF exception table (about 3.9 GB on
    EUR while two copies met). A share's cells now run between the plane chunks its
    exception chunks start in (`_exception_run`), and its exceptions are read forward a
    band at a time (`BandExceptions`), so a share holds about a band's entries; a chunk is
    read by at most the two shares it borders, and once by each; every lookup is the
    owner's answer (`SparseExactTable.lookup`, its refusal of a missing entry too)."""
    from ogquery.encoding.codec import EafExceptionTable

    from benchmarks import benchmark_completion_calibration_variable_n as driver

    rng = np.random.default_rng(595)
    # A table chunk at least a plane chunk, as every Store's (200,000 both): a share steps
    # back at most one chunk to its first cell's entry.
    total, plane, band, chunk = 5_000, 20, 40, 25
    exceptional = np.sort(rng.choice(total, 600, replace=False)).astype(np.int64)
    exceptional = exceptional[(exceptional < 1_000) | (exceptional >= 1_400)]  # a gap
    owner = EafExceptionTable(index=exceptional,
                              value=rng.random(len(exceptional)).astype(np.float32))
    for parts in (1, 3, 8, 12, 200):
        index = _CountedArray(owner.index, chunk)
        value = _CountedArray(owner.value, chunk)
        runs, held = [], 0
        for share in range(parts):
            first, stop, table = driver._exception_run(index, value, total, plane, share,
                                                       parts)
            runs.append((first, stop))
            before = {**index.reads}
            for start in range(first, stop, band):
                at = exceptional[(exceptional >= start) & (exceptional < min(start + band,
                                                                              stop))]
                assert np.array_equal(table.lookup(at), owner.lookup(at)), (parts, start)
                held = max(held, table.held())
            mine = [n - before.get(c, 0) for c, n in index.reads.items()]
            assert max(mine, default=0) <= 1, f"share {share} of {parts} read a chunk twice"
        cells = [r for r in runs if r[1] > r[0]]  # a share holding no table chunk: none
        assert [r[0] for r in cells] == [0, *(r[1] for r in cells[:-1])], runs
        assert cells[-1][1] == total and all(r[0] % plane == 0 for r in cells), runs
        assert max(index.reads.values()) <= 2 and max(value.reads.values()) <= 2, parts
        assert held <= band + 2 * chunk, f"{parts} shares: a window held {held} entries"
        if parts == 3:
            with pytest.raises(ValueError, match="no entry"):
                driver._exception_run(index, value, total, plane, 0, 1)[2].lookup(
                    np.array([1_200]))


def _assert_overflow_reduced_by_analysis_span(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fix-5 reviews: deriving the Overflow's floors and largest N expanded an Analysis
    index per cell and scattered MAF and N per cell, and every share reopened the EAF
    exception table. Each band now gives the owners (`FloorReader`, `LargestSampleSizes`)
    one value per Analysis it holds, as the N-only path does, and a release's band pass
    reads the exception table once for every share. Here `lown` and `even` hold two
    Overflow cells each; the answers are still the owners'. Over two workers the table and
    the EAF baseline are read by chunk run in the workers, never whole in one process
    (`EafExceptionTable.read`: 417 s for EUR's 1.95 GB), and the answers are the same."""
    import functools

    import zarr
    from ogquery.encoding.codec import EafExceptionTable

    import tests.supervised_jobs as jobs
    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from opengwasdb.store.largest_sample_size import (
        LargestSampleSizes,
        larger_sample_sizes,
        sequence_largest_sample_sizes,
    )
    from opengwasdb.store.observed_maf_floor import (
        FloorReader,
        ObservedMafFloors,
        sequence_floors,
    )
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.associations import CsrReader
    from opengwasdb.store_reader.hybrid import dense_component_path
    from tests.cpra_stores import without_observed_floors
    from tests.store_reads import element_reads, times_read

    wide, _ = _hybrid_study(tmp_path / "wide", genome, monkeypatch, crossover=True,
                            rare_overflow=True, overflow_eaf=0.001)
    without_observed_floors(wide)
    offsets = np.asarray(CsrReader.open(wide, requires_mask=False).structure.offsets)
    assert np.diff(offsets).max() >= 2, "fixture: an Analysis with two Overflow cells"
    table = zarr.open_group(str(wide / "data.zarr" / "ragged"), mode="r")
    assert table["eaf_exception_index"].shape[0] >= 1, "fixture: an EAF exception"
    ids = [a.analysis_id for a in driver.read_analysis_records(
        open_store(dense_component_path(wide)).analyses_path)]
    given: list[tuple[str, np.ndarray]] = []
    with pytest.MonkeyPatch.context() as m, element_reads(m) as counts:
        for owner, name in ((FloorReader, "add_cells"), (LargestSampleSizes, "add"),
                            (LargestSampleSizes, "add_codes")):
            real = getattr(owner, name)

            def watched(self: Any, analysis: Any, *rest: Any, _real: Any = real,
                        _name: str = name) -> Any:
                given.append((_name, np.asarray(analysis)))
                return _real(self, analysis, *rest)

            m.setattr(owner, name, watched)
        floors, largest, _ = driver.release_values(
            wide, dense_component_path(wide), ids, True, True, 1)
        in_pass = {name: times_read(counts, table[name])
                   for name in ("eaf_exception_index", "eaf_exception_value")}
        shares = [driver._overflow_share(str(wide), tuple(ids), True, k, 2) for k in range(2)]
    assert given, "fixture: values reach the owners"
    for name, analysis in given:
        # add_codes takes each Analysis twice, its least and its largest code.
        held = analysis[: len(analysis) // 2] if name == "add_codes" else analysis
        assert len(np.unique(held)) == len(held), f"{name}: per cell, not per Analysis: {held}"
    assert in_pass == dict.fromkeys(in_pass, 1.0), f"the exception table, by share: {in_pass}"
    owner = sequence_floors(functools.partial(CsrReader.open, wide, requires_mask=False), ids)
    assert functools.reduce(ObservedMafFloors.lower, [s.floors for s in shares]) == owner
    assert functools.reduce(larger_sample_sizes, [s.largest for s in shares]) == (
        sequence_largest_sample_sizes(wide))
    assert floors is not None and largest

    pids = tmp_path / "exception-readers"
    pids.mkdir()

    def whole(cls: Any, group: Any) -> Any:
        raise AssertionError("the exception table read whole, in one process")

    jobs.REAL["array_run"] = driver._array_run
    with pytest.MonkeyPatch.context() as m:
        m.setattr(EafExceptionTable, "read", classmethod(whole))
        m.setattr(driver, "_array_run", functools.partial(
            jobs.split_across_workers, str(pids), "array_run"))
        across = driver.release_values(wide, dense_component_path(wide), ids, True, True, 2)
    readers = {int(f.name) for f in pids.iterdir()}
    assert len(readers) == 2 and os.getpid() not in readers, f"read in {readers}"
    assert across[:2] == (floors, largest), "over workers"


def _assert_overflow_se_indexed_by_span(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fix-6 review: the Overflow's SE decode built every cell's Analysis index
    (`RaggedSePlane.slice`, 2.735 B on EUR) though literal float16 SE never reads one. A
    float16 Overflow's decode is given none; a residual one's are its band's Analysis spans,
    each cell's the owner's (its offsets), and both answers are still the owners'."""
    import functools
    import json
    from unittest import mock

    from ogquery.encoding.codec import StoreDecoder
    from ogquery.encoding.planes import RaggedSePlane

    import opengwasdb.encoding.se as se_module
    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from opengwasdb.store.observed_maf_floor import ObservedMafFloors, sequence_floors
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.associations import CsrReader
    from opengwasdb.store_reader.hybrid import dense_component_path

    # The owner's choice, each candidate charged its own cost (residual) or float16's.
    with mock.patch.object(se_module, "_charged_jointly",
                           lambda dense, overflow, *, joint_float, **_: joint_float):
        literal, _ = _hybrid_study(tmp_path / "literal-se", genome, monkeypatch,
                                   crossover=True, rare_overflow=True)
    with mock.patch.object(se_module, "_charged_jointly",
                           lambda dense, overflow, **_: dense + overflow):
        residual, _ = _hybrid_study(tmp_path / "residual-se", genome, monkeypatch,
                                    crossover=True, rare_overflow=True)
    for root, kind in ((literal, "float16"), (residual, "int8_residual")):
        assert json.loads((root / "manifest.json").read_text())["encoding"]["se"]["kind"] \
            == kind, f"fixture: {kind} SE"
        ids = [a.analysis_id for a in driver.read_analysis_records(
            open_store(dense_component_path(root)).analyses_path)]
        given: list[np.ndarray] = []
        per_cell: list[int] = []
        real_decode, real_index = StoreDecoder.decode_se, RaggedSePlane._analysis_indices

        def decode(self: Any, raw: Any, *, analysis_index: Any, _real: Any = real_decode,
                   _given: list = given, **kwargs: Any) -> Any:
            _given.append(np.array(analysis_index))
            return _real(self, raw, analysis_index=analysis_index, **kwargs)

        def indexed(self: Any, positions: Any, _real: Any = real_index,
                    _per_cell: list = per_cell) -> Any:
            _per_cell.append(len(positions))
            return _real(self, positions)

        with pytest.MonkeyPatch.context() as m:
            m.setattr(StoreDecoder, "decode_se", decode)
            m.setattr(RaggedSePlane, "_analysis_indices", indexed)
            shares = [driver._overflow_share(str(root), tuple(ids), True, k, 2)
                      for k in range(2)]
        assert given and not per_cell, f"{kind}: {sum(per_cell)} cells indexed by the plane"
        offsets = np.asarray(CsrReader.open(root, requires_mask=False).structure.offsets)
        owner = np.searchsorted(offsets[1:], np.arange(offsets[-1]), side="right")
        assert np.array_equal(np.concatenate(given), owner if kind == "int8_residual"
                              else owner[:0]), kind
        assert functools.reduce(ObservedMafFloors.lower, [s.floors for s in shares]) == (
            sequence_floors(functools.partial(CsrReader.open, root, requires_mask=False), ids)
        ), kind


def _assert_derives_production_s_floors(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Hybrid recording no floors, `lown`'s lowest MAF in its Overflow alone: the harness's
    floors are the ones `complete_hybrid_store` applies (`completion_observed_maf_floor`),
    Analysis for Analysis, the owner's (`release_floors`) however many processes derive
    them, and `lown`'s is below its Dense Component's. They are derived once, in the plan,
    which records them: a Store's evaluation reads them from the plan and never derives
    them again, and a plan recording none for it is refused."""
    import copy

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_plan import PlanRefused, Protocol, StoreProtocol
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
    from opengwasdb.store import largest_sample_size, observed_maf_floor
    from opengwasdb.store.observed_maf_floor import floor_text, grid_floors, release_floors
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.hybrid import dense_component_path
    from tests.cpra_stores import analyses_column, without_observed_floors
    from tests.dbsnp_writer_fixtures import study_dbsnp

    older, panel = _hybrid_study(tmp_path / "older", genome, monkeypatch, rare_overflow=True)
    without_observed_floors(older)
    completed = tmp_path / "older-completed.opengwasdb"
    complete_hybrid_store(older, completed, PanelSource(str(panel), "EUR"),
                          byte_genome=genome, dbsnp=study_dbsnp(genome))
    applied = analyses_column(completed, "completion_observed_maf_floor")
    assert float(applied["lown"]) == pytest.approx(0.1, abs=1e-3), "fixture: Overflow's floor"
    store = driver.StoreInput("EUR", older, panel, "EUR", genome, None)
    rule = StoreProtocol("EUR", None, {"A": (1, 0, 0, 0), "B": 1, "C": 1})
    protocol = Protocol("synthetic", "0" * 64, 595, 4, 1, 40, 1, {"EUR": rule})
    for workers in (1, 2):
        with driver.open_harness(store, workers=workers) as h:
            assert h.floor_source == "derived"
            lown = h.analysis_index("lown")
            ids = [a.analysis_id for a in h.analyses]
            assert {a: floor_text(h.floors.get(i)) for i, a in enumerate(ids)} == applied
            assert h.floors == release_floors(older), workers
            assert h.largest == _owners_largest(older), workers
            assert h.plans["corrected"].reference_n.of(lown) == 20_000, "the Overflow's N"
            dense_only = grid_floors(open_store(dense_component_path(older)), ids)
            assert dense_only.get(lown) == pytest.approx(0.4, abs=1e-3)
            assert h.floors.of(lown) < dense_only.of(lown)
            _assert_peaks_came_from_the_floors_z(h, ids)
            entry = {**driver.make_plan_store(h, rule, protocol, 1), "approved": True}
    with monkeypatch.context() as cut:
        # Shards of 3 rows read in bands of 2: each shard's last band short.
        cut.setattr(driver, "_shard_shape", lambda plane: (3, 4))
        cut.setattr(driver, "_band_rows", lambda plane, width: 2)
        with driver.open_harness(store, workers=2) as h:
            assert h.floors == release_floors(older), "by row of shards and band"
            assert h.largest == _owners_largest(older), "by row of shards"
            _assert_peaks_came_from_the_floors_z(h, [a.analysis_id for a in h.analyses])
        _assert_grid_shares_are_grid_floors(tmp_path)
    _assert_overflow_shares_read_each_plane_once(older, ids, tmp_path)
    _assert_overflow_se_indexed_by_span(genome, tmp_path, monkeypatch)
    _assert_overflow_reduced_by_analysis_span(genome, tmp_path, monkeypatch)
    _assert_exceptions_read_by_band()
    assert entry["floors"]["source"] == "derived"
    assert dict(entry["floors"]["values"]) == applied

    def derived_again(*args: object, **kwargs: object) -> None:
        raise AssertionError("the floors were derived again after the plan")

    with monkeypatch.context() as patched:
        for owner, name in ((observed_maf_floor, "release_floors"),
                            (observed_maf_floor, "grid_floors"),
                            (observed_maf_floor, "sequence_floors"),
                            (largest_sample_size, "grid_largest_sample_sizes"),
                            (largest_sample_size, "sequence_largest_sample_sizes"),
                            (driver, "release_values"), (driver, "_release_share"),
                            (driver, "_grid_share"), (driver, "_overflow_share")):
            patched.setattr(owner, name, derived_again, raising=owner is not driver)
            patched.setattr(driver, name, derived_again, raising=False)
        result = driver.evaluate_planned_store(entry, protocol, driver.engine_revision())
        assert result, "fixture: the Store is evaluated"
        for change, word in (
            (lambda e: e.pop("floors"), "records no derived floors"),
            (lambda e: e["floors"].update(source="recorded"), "records no derived floors"),
            (lambda e: e["floors"].update(values=None), "records no derived floors"),
            (lambda e: e["floors"]["values"].reverse(), "not its Analyses' in their order"),
            (lambda e: e.pop("largest"), "records no largest stored N"),
            (lambda e: e["largest"]["values"].reverse(), "largest N are not its Analyses'"),
        ):
            tampered = copy.deepcopy(entry)
            change(tampered)
            with pytest.raises(PlanRefused, match=word):
                driver.evaluate_planned_store(tampered, protocol, driver.engine_revision())


def test_on_a_hybrid_hidden_values_reach_no_fill_score_reference_n_or_floor(
    genome: Path, hybrid_case: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a fifth of each pair hidden, replacing the hidden values by absurd ones (Z 1,000,
    SE 1e-9, N 1) changes no fill, quality row, reference N or floor, under either rule,
    on the Hybrid of `hybrid_case` (its largest N in the Overflow). The same replacement
    with nothing masked does change the fills."""
    from benchmarks import benchmark_completion_calibration_variable_n as driver

    source, panel, _ = hybrid_case
    _z_dependent_fit(monkeypatch)
    store = driver.StoreInput("EUR", source, panel, "EUR", genome, None)
    real_reader = driver._observed_reader
    with driver.open_harness(store) as harness:
        harness.min_eligible = 4
        blocks = harness.block_ids()
        lown = harness.analysis_index("lown")
        honest = {r: list(harness.complete(_HYBRID_IDS, blocks, r, "scattered"))
                  for r in driver.RULES}
        (plain,) = harness.complete(_HYBRID_IDS, blocks, "corrected", None)
        hidden = {h.analysis_index: h.rows for h in honest["corrected"][0].held}
        assert len(hidden) == 3 and all(len(rows) == 2 for rows in hidden.values()), (
            "fixture: two of seven hidden each")

        def absurd(*task: Any) -> BlockReaderFactory:
            inner = real_reader(*task)

            def factory(
                blk: LDBlock, alids: list[str | None]
            ) -> tuple[Iterable[int], ObservedReader]:
                indices, read = inner(blk, alids)

                def tampered(ai: int) -> tuple:
                    out = [np.array(a, dtype=np.float64, copy=True) for a in read(ai)]
                    rows = hidden.get(ai, np.empty(0, dtype=np.int64))
                    for array, value in zip(out, (1_000.0, 1e-9, 1.0), strict=False):
                        array[rows] = value
                    return tuple(out)

                return indices, tampered

            return factory

        monkeypatch.setattr(driver, "_observed_reader", absurd)
        for rule, expected_n in (("old", 40000), ("corrected", 20000)):
            (a,), (b,) = honest[rule], harness.complete(_HYBRID_IDS, blocks, rule, "scattered")
            assert len(a.result.fills) > 0, "fixture: the masked fit fills"
            assert a.result.fills.tobytes() == b.result.fills.tobytes(), rule
            assert a.result.quality_rows == b.result.quality_rows, rule
            assert (a.reference_n, a.floors) == (b.reference_n, b.floors), rule
            assert a.reference_n[lown] == expected_n
            assert list(a.floors.values()) == pytest.approx([0.4] * 3, abs=1e-6)
        (leaky,) = harness.complete(_HYBRID_IDS, blocks, "corrected", None)
    assert leaky.result.fills.tobytes() != plain.result.fills.tobytes()


def test_from_the_release_files_on_hidden_values_reach_no_fill_but_fixed_metadata_reads_all(
    genome: Path, hybrid_case: tuple, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Isolation from the point the inputs are frozen: a copy of `hybrid_case`'s release
    whose stored Z, SE and N are rewritten at the targets the harness hides (Z codes +500,
    SE x3, N 500, under the largest), opened afresh. Its frozen metadata (reference N under
    each rule, floors, sample_size) is the original's, and under both rules every fill,
    quality row, reference N and floor is too, while the truths read are the rewritten
    ones. N is also fixed metadata, read over every row as production reads it: a target's
    N rewritten above the largest moves the corrected reference N, and a plan drawn before
    would be refused (`verify_store`)."""
    import shutil

    import zarr

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.hybrid import dense_component_path

    source, panel, _ = hybrid_case
    _z_dependent_fit(monkeypatch)
    selected = {"A": ["lown"], "B": ["even"], "C": ["flat"]}

    def opened(root: Path) -> tuple[dict, dict]:
        store = driver.StoreInput("EUR", root, panel, "EUR", genome, None)
        with driver.open_harness(store) as harness:
            harness.min_eligible = 4
            runs = {r: list(harness.complete(_HYBRID_IDS, harness.block_ids(), r, "scattered"))
                    for r in driver.RULES}
            return driver.frozen_metadata(harness, selected), runs

    frozen, honest = opened(source)
    (run,) = honest["corrected"]
    hidden = {h.analysis_index: h.rows for h in run.held}
    assert len(hidden) == 3, "fixture: every Analysis has targets"
    local, src = driver._match_source_rows(open_store(dense_component_path(source)),
                                           run.block.alids)
    to_source = dict(zip(local, src, strict=True))

    def rewritten(name: str, n_value: int) -> Path:
        root = tmp_path / name
        shutil.copytree(source, root, symlinks=True)
        dense = dense_component_path(root)
        grid = zarr.open_group(dense / "data.zarr", mode="r+")
        n_grid = open_store(dense).manifest.encoding.n_grid
        assert n_grid is not None, "fixture: the Dense Component keeps per-variant N"
        columns = [int(ai) for ai in n_grid.analysis_index]
        for ai, rows in hidden.items():
            for row in (to_source[int(r)] for r in rows):
                grid["z"][row, ai] = int(grid["z"][row, ai]) + 500
                grid["se"][row, ai] = float(grid["se"][row, ai]) * 3
                if ai in columns:
                    grid["n"][row, columns.index(ai)] = n_value
        return root

    frozen_after, tampered = opened(rewritten("lower", 500))
    assert frozen_after == frozen
    for rule in driver.RULES:
        (a,), (b,) = honest[rule], tampered[rule]
        assert len(a.result.fills) > 0, "fixture: the masked fit fills"
        assert a.result.fills.tobytes() == b.result.fills.tobytes(), rule
        assert a.result.quality_rows == b.result.quality_rows, rule
        assert (a.reference_n, a.floors) == (b.reference_n, b.floors), rule
        truths = {h.analysis_index: h.z for h in a.held}
        for h in b.held:
            assert not np.array_equal(h.z, truths[h.analysis_index]), "fixture: rewritten"
    frozen_above, _ = opened(rewritten("above", 50_000))
    assert frozen_above["lown"]["reference_n"]["corrected"] == 50_000
    assert frozen_above["lown"]["reference_n"] != frozen["lown"]["reference_n"]


def _scale_gated_fit(patch: pytest.MonkeyPatch) -> None:
    """The fit replaced by one whose r depends on the scale of z~ alone, as the AFR
    regression's did (#587): the largest |z~| from 3.5 passes the gate (0.9), from 2.7 is
    under it (0.6), below has no r (NaN). Its fills are the weighted mean of z~."""
    from opengwasdb.completion import block

    def fit(
        z: np.ndarray, vectors: np.ndarray, values: np.ndarray, *, min_cor: float,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, float]:
        seen = np.isfinite(z)
        top = float(np.max(np.abs(z[seen])))
        r = 0.9 if top >= 3.5 else 0.6 if top >= 2.7 else float("nan")
        if not r >= min_cor:
            return None, r
        w = np.ones(len(z)) if sample_weight is None else np.asarray(sample_weight)
        return np.full(len(z), float(np.sum(z[seen] * w[seen]) / np.sum(w[seen]))), r

    patch.setattr(block, "impute_z_block", fit)


@pytest.fixture(scope="module")
def replay_releases(genome: Path, tmp_path_factory: pytest.TempPathFactory
                    ) -> dict[str, Path]:
    """`_hybrid_study` with its crossover block (``source``, ``panel``), completed by
    production under `_scale_gated_fit` twice: under the corrected rule, and under the old
    one (production's largest-N reads returning none, so every reference N is its
    sample_size), as the AFR comparison's two releases were."""
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.dbsnp_writer_fixtures import study_dbsnp

    tmp = tmp_path_factory.mktemp("replay")
    with pytest.MonkeyPatch.context() as patch:
        source, panel = _hybrid_study(tmp / "study", genome, patch, crossover=True)
    out = {"source": source, "panel": panel}
    for rule in ("corrected", "old"):
        with pytest.MonkeyPatch.context() as patch:
            _scale_gated_fit(patch)
            if rule == "old":
                # No largest stored N in either component: the Dense grid's, read in the
                # pass before the blocks since #599, joined with the Overflow's, taken in
                # its one decode since #593.
                patch.setattr(dense_complete, "larger_sample_sizes", lambda *a, **k: {})
                patch.setattr(hybrid_complete.LargestSampleSizes, "sizes", lambda self: {})
            out[rule] = tmp / f"{rule}.opengwasdb"
            hybrid_complete.complete_hybrid_store(
                source, out[rule], PanelSource(str(panel), "EUR"), byte_genome=genome,
                dbsnp=study_dbsnp(genome))
    return out


def _imputed_cpras(path: Path, names: Sequence[str]) -> dict[str, set[str]]:
    """By Analysis of ``names``, the CPRAs of the cells the release at ``path`` holds
    imputed, by the query facade's whole-Analysis read and its status labels."""
    from ogquery.release import open_release

    release = open_release(path)
    axis = release.variant_axis(aliases=False)
    out = {}
    with release.query() as q:
        for name in names:
            found = q.analysis(name)
            rows = np.asarray(found["variant_index"], dtype=np.int64)[
                np.asarray(found["association_status"]) == "imputed"]
            out[name] = {str(c) for c in axis.identity_by_indices(
                rows, expect_space=axis.index_space)["cpra"]}
    return out


def _refit_table(probe: Path, reference_ns: tuple[float, float], scales: tuple[float, ...]
                 ) -> str:
    """The table `$O/dryrun/587-refn/refit.py` prints, transcribed: z~ and the weights by
    hand (not `_ReferenceScale`), each r rounded to 3 decimals."""
    from opengwasdb.completion.impute import impute_z_block

    lines = []
    for path in sorted(probe.glob("*.npz")):
        d = np.load(path)
        z, n, e, vals = d["z"], d["n"], d["vectors"], d["values"]
        tags = np.isfinite(z)
        row = [path.stem, int(tags.sum()), e.shape[1]]
        for ref in reference_ns:
            zt = np.full_like(z, np.nan)
            zt[tags] = z[tags] * np.sqrt(ref / n[tags])
            w = np.zeros_like(z)
            w[tags] = np.minimum(1, n[tags] / ref)
            row.append(round(impute_z_block(zt, e, vals, min_cor=0.0, sample_weight=w)[1], 3))
        w = np.zeros_like(z)
        w[tags] = np.minimum(1, n[tags] / reference_ns[0])
        for c in scales:
            row.append(round(impute_z_block(z * c, e, vals, min_cor=0.0, sample_weight=w)[1], 3))
        row.append(round(impute_z_block(z, e, vals, min_cor=0.0)[1], 3))
        lines.append(" ".join(map(str, row)))
    return "\n".join(lines) + "\n"


def test_the_afr_replay_reconciles_quality_and_reports_rejected_blocks_apart(
    genome: Path, replay_releases: dict[str, Path], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Z1 and Z3 through the command line, on synthetic stand-ins for the AFR comparison:
    - `replay-inputs` records every input by content, unapproved; `replay` refuses it until
      the owner approves it, and refuses it again once a probe dump changes;
    - two probe dumps refit as `refit.py` printed them: reproduced;
    - the public completion with nothing hidden gives each rule's completed release's r and
      imputed count, block for block, every expected pair present. `lown` (reference N
      40,000 old, 20,000 corrected) has its two-cluster block rejected by the corrected
      rule and loses its 3 stored fills there; the control `even`, gated under both rules,
      has no fills, which the unfixed replay called identical codes;
    - the crossover block (`_hybrid_study`'s): the corrected rule leaves `lown` no r there,
      so its one attempt goes, but the old release stores that cell observed, the fold's
      crossover. The reviews' repro: attempts put it in the loss population, the undefined
      subset and Z3, though no stored fill was lost there. Each stored loss is now
      attributed by CPRA to the block whose old-rule replay filled it: the loss is the
      two-cluster block's alone, the crossover block lost nothing (``zero_loss``), and the
      attempt it overwrote is reported apart (``not_held``), as are the attempts;
    - the panel has no control block to show `lown`'s codes rising (`reproduced` holds
      that part): the quality agrees and the refits reproduce, but the regression is not
      called reproduced on that incomplete evidence, nor without an approved block
      inventory (``unverified``);
    - the inputs are bound to the protocol's frozen regression (`FrozenRegression`): an
      Analysis, control or reference N other than the frozen ones is refused, unrecorded;
    - the rejected block's holdouts are reported by rule and scheme with fill coverage and
      counts, labelled outcome-selected, with no verdict anywhere;
    - a replay whose checkout changes while it runs writes no record (the standards review
      at `63ea6e05`), and the record names the inputs' revision and the owner's approval
      beside their sha256."""
    import hashlib
    import json

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_plan import (
        FrozenRegression,
        PlanRefused,
        Protocol,
        StoreProtocol,
    )

    source, panel = replay_releases["source"], replay_releases["panel"]
    _scale_gated_fit(monkeypatch)
    tree = tmp_path / "tree-revision"  # a stand-in checkout, its revision read at each call
    tree.write_text("abc")
    monkeypatch.setattr(driver, "engine_revision", tree.read_text)
    frozen = FrozenRegression("lown", "even", lost_cells=3, lost_blocks=1, undefined_blocks=0,
                              control_blocks=0, probe_dumps=2,
                              reference_ns=(29_612.0, 99_432.0), scales=(1.0, 3.0, 10.0))
    protocol = Protocol("synthetic", "0" * 64, 595, 4, 1, 1, 1,
                        {"AFR": StoreProtocol("EUR", None, {"A": 1, "B": 1, "C": 1})},
                        regression=frozen)
    probe = tmp_path / "probe"
    probe.mkdir()
    block, z, _, _ = _synthetic_block(tmp_path)
    values, vectors = load_ld_eigenvectors(block, 0.9)
    for k, n in enumerate((5_000.0, 29_612.0)):
        np.savez(probe / f"dump{k}.npz", z=z, n=np.where(np.isfinite(z), n, np.nan),
                 vectors=block.oriented_eigenvectors(vectors), values=values)
    refit = tmp_path / "refit.txt"
    refit.write_text(_refit_table(probe, (29_612.0, 99_432.0), (1.0, 3.0, 10.0)))
    store = tmp_path / "store.json"
    store.write_text(json.dumps({"label": "AFR", "root": str(source), "ld_dir": str(panel),
                                 "byte_genome": str(genome)}))
    record, out = tmp_path / "inputs.json", tmp_path / "replay.json"

    def record_inputs(analysis: str = "lown", control: str = "even",
                      reference_n: str = "29612,99432", to: Path = record) -> None:
        driver.main(["replay-inputs", "--store", str(store), "--analysis", analysis,
                     "--control", control, "--completed", f"old={replay_releases['old']}",
                     "--completed", f"corrected={replay_releases['corrected']}",
                     "--probe", str(probe), "--refit", str(refit),
                     "--reference-n", reference_n, "--weight-n", "29612",
                     "--out", str(to)], protocol=protocol)

    # An --out among the declared inputs, or in an input tree, is refused before any input
    # is hashed or opened, the inputs untouched.
    inside = [source / "x.json", panel / "x.json", probe / "x.json",
              replay_releases["old"] / "x.json", replay_releases["corrected"] / "x.json"]
    kept = [store, refit, genome, probe / "dump0.npz"]

    def unread(*_: Any, **__: Any) -> Any:
        raise AssertionError("inputs were read before --out was checked")

    def refused(run: Callable[[Path], Any], outputs: list[Path]) -> None:
        before = {k: k.read_bytes() for k in kept}
        with monkeypatch.context() as m:
            for name in ("replay_digests", "open_harness", "probe_refits"):
                m.setattr(driver, name, unread)
            for to in outputs:
                with pytest.raises(PlanRefused, match="an input"):
                    run(to)
        assert {k: k.read_bytes() for k in kept} == before
        assert not any(to.exists() for to in inside)

    refused(lambda to: record_inputs(to=to), [store, refit, genome, *inside])

    for given in ({"analysis": "even", "control": "lown"}, {"control": "flat"},
                  {"reference_n": "29612,50000"}, {"reference_n": "99432,29612"}):
        with pytest.raises(PlanRefused, match="frozen"):
            record_inputs(**given)
    assert not record.exists()
    record_inputs()

    def replay() -> dict:
        digest = hashlib.sha256(record.read_bytes()).hexdigest()
        driver.main(["replay", "--inputs", str(record), "--inputs-sha256", digest,
                     "--out", str(out)], protocol=protocol)
        return json.loads(out.read_text())

    drafted = json.loads(record.read_text())
    inputs = drafted["replay_inputs"]
    assert inputs["approved"] is False and sorted(inputs["digests"]["probe"]) == [
        "dump0.npz", "dump1.npz"] and inputs["digests"]["refit"]
    with pytest.raises(PlanRefused, match="approved"):
        replay()
    inputs["approved"] = True
    approval = "synthetic: the owner's approval comment"
    inputs["approval"] = approval
    record.write_text(json.dumps(drafted))
    kept.append(record)
    approved = hashlib.sha256(record.read_bytes()).hexdigest()
    refused(lambda to: driver.main(["replay", "--inputs", str(record), "--inputs-sha256",
                                    approved, "--out", str(to)], protocol=protocol),
            [record, refit, genome, *inside])
    real_refits = driver.probe_refits

    def refits_then_a_change(*args: Any) -> Any:
        done = real_refits(*args)
        tree.write_text("def")  # the checkout changes mid-run
        return done

    with monkeypatch.context() as m:
        m.setattr(driver, "probe_refits", refits_then_a_change)
        with pytest.raises(PlanRefused, match="revision changed"):
            replay()
    assert not out.exists()
    tree.write_text("abc")
    result = replay()
    assert (result["inputs_engine_rev"], result["inputs_approval"]) == ("abc", approval)
    assert result["status"].startswith("sensitivity, outcome-selected")
    assert "verdict" not in json.dumps({k: v for k, v in result.items() if k != "status"})
    probe_out = result["probe"]
    assert {k: probe_out[k] for k in ("dumps", "mismatched", "reproduced")} == {
        "dumps": 2, "mismatched": [], "reproduced": True}
    assert probe_out["reference_ns"] == [29_612.0, 99_432.0]
    assert sorted(probe_out["refits"]) == ["dump0", "dump1"]
    assert all(len(v) == 2 + 3 + 1 for v in probe_out["refits"].values())
    quality = result["quality"]
    lown = quality["releases"]["lown"]
    clusters, crossed = "1/100001-100021", "1/100022-100027"
    assert lown["blocks"]["rejected"] == [clusters], "fixture: the gate rejects it"
    assert lown["blocks"]["undefined_r"] == [crossed], "fixture: no r there, corrected"
    assert lown["lost"] == {"rejected": [clusters], "undefined_r": []}
    assert result["z3"]["undefined_r"] == {"blocks": 0}
    # Attempts, a diagnostic: the old rule attempted the crossover too.
    assert lown["attempts"] == {clusters: {"old": 3, "corrected": 0},
                                crossed: {"old": 1, "corrected": 0}}
    assert lown["attempted"] == {"old": 4, "corrected": 0, "difference": -4}
    assert lown["lost_cells"] == {clusters: 3} and lown["lost_elsewhere"] == []
    assert lown["zero_loss"] == [crossed]
    assert lown["gained"] == [] and lown["zero_gain"] == []
    assert quality["reference_n"]["lown"] == {"old": 40_000.0, "corrected": 20_000.0}
    assert set(quality["replayed"]["lown"]["old"]) == {clusters, crossed}
    assert quality["releases"]["even"]["attempted"]["difference"] == 0
    # The crossover, read through the query facade: observed in both releases.
    from opengwasdb.query import query_store

    crossover = "1:100027:G:A"
    for rule in ("old", "corrected"):
        with query_store(replay_releases[rule]) as query:
            found = query.lookup([crossover], ["lown"])["association_status"].tolist()
        assert found == ["observed"], (rule, "fixture: the fold's crossover")
    attributed = quality["stored"]["lown"]["attribution"]
    assert attributed["lost"] == _side({clusters: 3})
    assert attributed["gained"] == _side({})
    # Complete, so Z3 runs (below) on the attributed blocks.
    assert lown["loss_complete"] is True and lown["unresolved"] == []
    # Every block that could fill a changed cell was replayed: none left unexamined.
    assert lown["unexamined_blocks"] == []
    assert lown["gain_complete"] is True and lown["gain_unresolved"] == []
    assert attributed["not_held"] == {"old": {crossed: 1}, "corrected": {},
                                      "examples": [crossover]}
    # The stored fills, by CPRA, are each release's own: read here through the query facade
    # alone, independent of the windows `stored_fills` streams.
    held = {(rule, name): cpras for rule in ("old", "corrected")
            for name, cpras in _imputed_cpras(replay_releases[rule], ("lown", "even")).items()}
    assert held["old", "lown"] and not held["corrected", "lown"], "fixture: lown loses all"
    for name in ("lown", "even"):
        old_, new_ = held["old", name], held["corrected", name]
        got = quality["stored"][name]
        assert {k: got[k] for k in ("old", "corrected", "retained", "lost", "gained")} == {
            "old": len(old_), "corrected": len(new_), "retained": len(old_ & new_),
            "lost": len(old_ - new_), "gained": len(new_ - old_)}
        assert set(got["lost_examples"]) <= old_ - new_
        assert len(got["lost_examples"]) == min(len(old_ - new_), driver.FILL_EXAMPLES)
    assert quality["blocks"] == quality["changed"] == [clusters, crossed]
    assert quality["pairs"] == 2 * 2 * 2
    assert quality["missing"] == [] and quality["mismatched"] == [] and quality["agree"]
    assert lown["count_changed"] == [clusters, crossed]
    assert quality["releases"]["even"]["count_changed"] == []
    assert quality["codes"] == {f"{a}|{b}": "fills changed" if a == "lown" else "no fills"
                                for a in ("lown", "even") for b in (clusters, crossed)}
    assert quality["control_outcomes"] == {}
    checks = result["reproduction"]["checks"]
    assert checks["quality_agrees"] and checks["refits"] and checks["control_unchanged"]
    assert len(held["old", "lown"]) == 3, "fixture: the frozen loss is lown's 3 stored fills"
    assert checks["fills_lost"] is True and checks["fills_attributed"] is True
    assert checks["lost_blocks"] is True and checks["undefined_blocks"] is True
    assert checks["no_fill_gained"] and checks["control_fills_kept"]
    assert checks["control_blocks"] is False and result["reproduction"]["reproduced"] is False
    assert checks["inventory"] is False and result["reproduction"]["unverified"]
    z3 = result["z3"]
    assert z3["undefined_r"] == {"blocks": 0}
    cells = z3["rejected"]["cells"]
    # `lown` observes 7 Dense rows: ceil(0.2 x 7) = 2 targets, filled by the old rule only.
    assert cells["old/scattered"]["targets"] == 2 and cells["old/scattered"]["filled"] == 2
    assert cells["corrected/scattered"]["gate"] == 2

    np.savez(probe / "dump0.npz", z=z * 2, n=z, vectors=vectors, values=values)
    with pytest.raises(PlanRefused, match="probe"):
        replay()


def test_quality_is_reproduced_only_on_every_expected_pair() -> None:
    """The review's repros: with no pair to compare the replay said reproduced. Now nothing
    expected, a pair missing on either side, or one differing (r beyond 1e-9, a count, or
    none against a value) is never agreement; every expected pair equal is."""
    from benchmarks.benchmark_completion_calibration_variable_n import compare_quality

    k1, k2 = ("old", "a", "1/b"), ("corrected", "a", "1/b")
    same = {k1: (0.8, 10), k2: (None, 0)}
    assert compare_quality({}, {}, [])["agree"] is False
    assert compare_quality(same, same, [k1, k2])["agree"] is True
    gone = compare_quality({k1: (0.8, 10)}, same, [k1, k2])
    assert gone["agree"] is False and gone["missing"] == [list(k2)]
    for theirs in ((0.8 + 1e-6, 10), (0.8, 11), (None, 10)):
        out = compare_quality(same, {**same, k1: theirs}, [k1, k2])
        assert out["agree"] is False and [m["pair"] for m in out["mismatched"]] == [list(k1)]


def _stored(old: int, lost: int, gained: int, blocks: Sequence[str] = ("1/r00",)) -> dict:
    """One Analysis's stored imputed cells under both rules (`stored_fills`): ``old`` held
    by the old rule's release, ``lost`` of them not by the corrected rule's, which holds
    ``gained`` cells the old one did not. The loss is attributed to ``blocks``, as evenly
    as it divides, the gain to block 3/k, none unassigned or ambiguous."""
    share, extra = divmod(lost, len(blocks))
    spread = {b: share + (k < extra) for k, b in enumerate(blocks)}

    def side(by_block: dict[str, int]) -> dict:
        return _side({b: n for b, n in by_block.items() if n})

    return {"old": old, "corrected": old - lost + gained, "retained": old - lost,
            "lost": lost, "gained": gained, "lost_examples": [], "gained_examples": [],
            "attribution": {"lost": side(spread), "gained": side({"3/k": gained}),
                            "not_held": {"old": {}, "corrected": {}, "examples": []}}}


def _frozen_account(frozen, lost: list[str], undefined: list[str], controls: list[str]
                    ) -> dict:
    """A replay's quality reconciliation (`quality_reconciliation`) that is the regression
    ``frozen`` observed, on blocks ``lost`` (``undefined`` of them without r) and control
    blocks ``controls``: every pair agrees, the Analysis's attempts there fell by its cells
    and its stored fills lost exactly them, each attributed to one of ``lost``, and gained
    none (its stored count below its attempts, as crossovers leave it), the control changed
    nothing, and on each control
    block the Analysis's codes rose and the control's stayed. Its replayed r, at full
    precision: 0.85123 old and 0.60471 corrected on a rejected block, none corrected on an
    undefined one, 0.90118 and 0.95342 on a control block."""
    a, c = frozen.analysis, frozen.control
    rejected = [b for b in lost if b not in undefined]
    stored = _stored(24_000, frozen.lost_cells, 0, sorted(lost))
    complete = {"unresolved": [], "loss_complete": True, "gain_unresolved": [],
                "gain_complete": True,
                "unattributed": {"unassigned": 0, "ambiguous": 0, "unexamined": 0,
                                 "candidates": {}, "possible": {}, "examples": []}}
    replayed = {"old": {}, "corrected": {}}
    for b in rejected:
        replayed["old"][b], replayed["corrected"][b] = 0.85123, 0.60471
    for b in undefined:
        replayed["old"][b], replayed["corrected"][b] = 0.85123, None
    for b in controls:
        replayed["old"][b], replayed["corrected"][b] = 0.90118, 0.95342
    return {
        "agree": True,
        "releases": {
            a: {"blocks": {"rejected": rejected, "undefined_r": list(undefined),
                           "admitted": [], "unchanged": ["3/k", *controls]},
                "lost": {"rejected": rejected, "undefined_r": list(undefined)},
                "lost_cells": stored["attribution"]["lost"]["blocks"], "lost_elsewhere": [],
                "zero_loss": [], "gained": [], "zero_gain": [], **complete,
                "attempts": {b: {"old": 1_000, "corrected": 0} for b in sorted(lost)},
                "attempted": {"old": 25_000, "corrected": 25_000 - frozen.lost_cells,
                              "difference": -frozen.lost_cells},
                "count_changed": sorted(lost)},
            c: {"blocks": {"rejected": [], "undefined_r": [], "admitted": [],
                           "unchanged": lost},
                "lost": {"rejected": [], "undefined_r": []}, "lost_cells": {},
                "lost_elsewhere": [], "zero_loss": [], "gained": [], "zero_gain": [],
                **complete, "attempts": {},
                "attempted": {"old": 900, "corrected": 900, "difference": 0},
                "count_changed": []},
        },
        "stored": {a: stored, c: _stored(880, 0, 0)},
        "control_outcomes": {b: {a: "rose", c: "identical"} for b in controls},
        "replayed": {a: replayed},
        "reference_n": {a: {"old": frozen.reference_ns[0], "corrected": frozen.reference_ns[1]}},
    }


def _frozen_probe(account: dict, frozen, dumps: dict[str, str]) -> dict:
    """The probe's refits (`probe_refits`), reproduced, each dump in ``dumps`` (name: block)
    refitting at each reference N to the r replayed on its block under the rule of that N,
    rounded to 3 decimals as `refit.txt` is; none where the replay has none."""
    replayed, ref_n = account["replayed"][frozen.analysis], account["reference_n"][
        frozen.analysis]
    rule_of = {n: rule for rule, n in ref_n.items()}

    def r(block: str, n: float) -> float | None:
        v = replayed[rule_of[n]][block]
        return None if v is None else round(v, 3)

    refits = {name: [*(r(b, n) for n in frozen.reference_ns), 0.5, 0.4, 0.3, 0.2]
              for name, b in dumps.items()}
    return {"dumps": len(dumps), "mismatched": [], "reproduced": True,
            "reference_ns": list(frozen.reference_ns), "refits": refits}


def test_the_regression_is_reproduced_only_as_the_frozen_observations_say() -> None:
    """Reproduced is bound to what the AFR comparison observed (protocol §9, the issue):
    GCST90239668 lost 19,783 stored fills, by variant identity, on 18 blocks, 3 without r,
    gained none, kept every other block's count; GCST90239674 changed no count; on the 3
    control blocks the Analysis's codes rose and the control's stayed; the 21 probe dumps
    refit to refit.txt; and every replayed pair agrees. The spec review's repro (one lost
    fill, one control block, no undefined block, no probe) was called reproduced on any
    change: now each departure is named, and only the whole account is reproduced. The
    score review's repro: a gate the corrected rule opened on a block with no fill under
    either rule (its candidate under the MAF floor) vetoed reproduction as a gain; only a
    block that gained fills does (`gain_population`).

    The round-1 reviews' repros: those counts held on any blocks the releases and the CLI
    supplied, and on any dump/table pair. Each block's identity and role, and which dump
    refits which block, are the owner-approved inventory's (`BlockInventory`); the
    protocol has none approved, so a real replay matching every count is still not
    reproduced: it says so (``unverified``), and no inventory is inferred from it. On a
    synthetic inventory, the same account is reproduced only on its own blocks, and only
    when each dump's refit equals the r replayed on its block under the rule of each
    reference N."""
    import copy
    import dataclasses

    from benchmarks._variable_n_plan import PROTOCOL_595, BlockInventory
    from benchmarks.benchmark_completion_calibration_variable_n import reproduced

    approved = PROTOCOL_595.regression
    assert approved is not None and approved.inventory is not None
    real = dataclasses.replace(approved, inventory=None)  # the frozen counts, no inventory
    a, c = real.analysis, real.control
    assert (a, c) == ("GCST90239668", "GCST90239674")
    lost = [f"1/r{k:02d}" for k in range(15)] + ["2/u0", "2/u1", "2/u2"]
    controls = [f"4/c{k}" for k in range(3)]
    account = _frozen_account(real, lost, lost[15:], controls)
    dumps = {f"d{k:02d}": b for k, b in enumerate([*lost, *controls])}
    probe = _frozen_probe(account, real, dumps)
    unbound = reproduced(account, probe, real)
    assert unbound["reproduced"] is False
    assert {k for k, v in unbound["checks"].items() if not v} == {"inventory"}
    (why,) = unbound["unverified"]
    assert why.startswith("inventory: the protocol has no approved block inventory")

    frozen = dataclasses.replace(real, inventory=BlockInventory(
        lost=tuple(lost), undefined=tuple(lost[15:]), controls=tuple(controls),
        dumps=tuple(dumps.items())))
    good = reproduced(account, probe, frozen)
    assert good["reproduced"] is True and all(good["checks"].values()), good
    assert good["unverified"] == []

    def departs(quality: dict | None = None, probe_: dict | None = None) -> set[str]:
        out = reproduced(quality or copy.deepcopy(account), probe_ or probe, frozen)
        assert out["reproduced"] is False
        return {k for k, v in out["checks"].items() if not v}

    def releases(change) -> dict:
        q = copy.deepcopy(account)
        change(q["releases"][a], q)
        return q

    repro = releases(lambda r, q: (
        r["lost"].update(rejected=["1/r00"], undefined_r=[]),
        r["attempted"].update(difference=-1), r.update(count_changed=["1/r00"]),
        q["stored"].update({a: _stored(24_000, 1, 0)}),
        q.update(control_outcomes={"4/c0": q["control_outcomes"]["4/c0"]})))
    assert departs(repro, {**probe, "reproduced": False}) >= {
        "refits", "lost_blocks", "undefined_blocks", "fills_lost", "control_blocks"}
    assert departs({**account, "agree": False}) == {"quality_agrees"}
    assert departs(probe_={**probe, "dumps": 20}) == {"refits"}
    assert departs(probe_={**probe, "reproduced": False}) == {"refits"}
    # The round-3 reviews' repro: a block whose attempts changed only as a crossover
    # overwrote one (3/k: attempted under the old rule, no stored fill lost there) is no
    # lost block, whatever the attempt counts say; a stored loss on a block whose gate did
    # not fail is, and is not the regression; nor is a loss no replayed block filled, or
    # one two of them did, nor one a block that was not replayed could have filled.
    crossed = releases(lambda r, q: (r.update(count_changed=sorted([*lost, "3/k"]),
                                              zero_loss=["3/k"]),
                                     r["attempts"].update({"3/k": {"old": 1, "corrected": 0}}),
                                     r["blocks"].update(undefined_r=[*lost[15:], "3/k"],
                                                        unchanged=controls)))
    assert reproduced(crossed, probe, frozen)["reproduced"] is True
    assert departs(releases(lambda r, q: r.update(lost_elsewhere=["3/k"]))) == {"lost_blocks"}
    for flaw in ("unassigned", "ambiguous", "unexamined"):
        q = copy.deepcopy(account)
        q["stored"][a]["attribution"]["lost"]["blocks"]["1/r00"] -= 1
        q["stored"][a]["attribution"]["lost"][flaw] = 1
        assert departs(q) == {"fills_attributed"}, flaw
    short = copy.deepcopy(account)
    short["stored"][a]["attribution"]["lost"]["blocks"]["1/r00"] -= 1
    assert departs(short) == {"fills_attributed"}
    unattributed = copy.deepcopy(account)
    del unattributed["stored"][a]["attribution"]
    assert departs(unattributed) == {"fills_attributed"}
    # The round-4 spec review's repro: a loss two overlapping blocks filled is ambiguous,
    # its candidates unresolved. The population is incomplete, so neither its block count
    # nor its undefined subset is judged, whatever they would say; nor gains, incomplete.
    overlap = copy.deepcopy(account)
    overlap["stored"][a]["attribution"]["lost"].update(
        ambiguous=1, candidates={"1/r00": 1, "1/r01": 1})
    overlap["stored"][a]["attribution"]["lost"]["blocks"]["1/r00"] -= 1
    overlap["releases"][a].update(loss_complete=False, unresolved=["1/r00", "1/r01"])
    assert departs(overlap) == {"lost_blocks", "undefined_blocks", "fills_attributed"}
    assert departs(releases(lambda r, q: r.update(gain_complete=False))) == {"none_admitted"}
    def opened(r: dict, gained: bool) -> None:
        r["blocks"].update(admitted=["3/k"], unchanged=controls)
        r.update(gained=["3/k"] if gained else [], zero_gain=[] if gained else ["3/k"])

    assert departs(releases(lambda r, q: opened(r, gained=True))) == {"none_admitted"}
    zero_fill = reproduced(releases(lambda r, q: opened(r, gained=False)), probe, frozen)
    assert zero_fill["reproduced"] is True, zero_fill
    # The spec review's repro: a completion_quality row counts attempts, which a Hybrid
    # crossover overwrites with an observation the old row still counts (spec §12). The
    # attempts fell by exactly the frozen cells, but one of them is a crossover observed
    # in both releases: the stored fills lost one fewer, so the loss is not reproduced; and
    # the stored loss decides alone, whatever the attempts say.
    def stored(analysis: str, old: int, lost_: int, gained_: int,
               blocks: Sequence[str] = ("1/r00",)) -> dict:
        q = copy.deepcopy(account)
        q["stored"][analysis] = _stored(old, lost_, gained_, blocks)
        return q

    assert departs(stored(a, 24_000, real.lost_cells - 1, 0, lost)) == {"fills_lost"}
    attempts_off = releases(lambda r, q: r["attempted"].update(difference=-real.lost_cells - 2))
    assert reproduced(attempts_off, probe, frozen)["reproduced"] is True
    # Same counts, other members: the corrected release holds the frozen loss and one cell
    # the old did not, or the control traded one fill for another. Neither is the regression.
    assert departs(stored(a, 24_000, real.lost_cells, 1)) == {"no_fill_gained"}
    assert departs(stored(c, 880, 1, 1)) == {"control_fills_kept"}
    unread = copy.deepcopy(account)
    del unread["stored"][c]
    assert departs(unread) == {"control_fills_kept"}
    moved = copy.deepcopy(account)
    moved["releases"][c]["count_changed"] = ["1/r00"]
    moved["releases"][c]["attempted"]["difference"] = -4
    assert departs(moved) == {"control_unchanged"}
    for by in ({a: "rose", c: "rose"}, {a: "identical", c: "identical"}, {a: "rose"}):
        q = copy.deepcopy(account)
        q["control_outcomes"]["4/c0"] = by
        assert departs(q) == {"control_blocks"}

    # 18 other blocks lost, with the same counts: not the comparison's.
    other = [f"9/x{k:02d}" for k in range(18)]
    swapped = _frozen_account(real, other, other[15:], controls)
    assert departs(swapped, _frozen_probe(swapped, real, {
        **{f"d{k:02d}": b for k, b in enumerate(other)},
        **{f"d{18 + k:02d}": b for k, b in enumerate(controls)}})) >= {
        "lost_blocks", "undefined_blocks", "refits_replayed"}
    # Three other valid control blocks, the Analysis's codes rising, the control's not.
    substitute = copy.deepcopy(account)
    substitute["control_outcomes"] = {f"5/s{k}": {a: "rose", c: "identical"}
                                      for k in range(3)}
    assert departs(substitute) == {"control_blocks"}
    # A different dump/table pair, reproduced against its own table: its refits are not
    # the r replayed on the blocks the inventory binds the dumps to.
    other_pair = copy.deepcopy(probe)
    other_pair["refits"]["d00"][1] = 0.71
    assert departs(probe_=other_pair) == {"refits_replayed"}
    renamed = copy.deepcopy(probe)
    renamed["refits"]["e00"] = renamed["refits"].pop("d00")
    assert departs(probe_=renamed) == {"refits_replayed"}


def _side(blocks: dict[str, int], unassigned: int = 0, ambiguous: int = 0,
          candidates: dict[str, int] | None = None, examples: Sequence[str] = (),
          unexamined: int = 0, possible: dict[str, int] | None = None) -> dict:
    """One side of a stored difference's attribution (`compare_fills`): cells by block,
    unassigned, ambiguous and unexamined counts, the candidate blocks of the ambiguous and
    unexamined cells, the blocks that could hold an unassigned one, examples."""
    return {"blocks": blocks, "unassigned": unassigned, "ambiguous": ambiguous,
            "unexamined": unexamined, "candidates": candidates or {},
            "possible": possible or {}, "examples": list(examples)}


def _held_by(replayed: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Each replayed block's keys as the keys it can fill (`plausible_holders`): a replay
    with no other block that could fill its cells."""
    return {b: k for side in replayed.values() for b, k in side.items()}


def _merged(fills: dict[str, dict[str, float]]) -> set[str]:
    """The cells one Analysis's release holds imputed once production's fill merger
    (`apply_fill_batch`, spec §12) has met every block's fills (block: {CPRA: z}): fills
    that agree are one cell, fills that disagree are all dropped."""
    from opengwasdb.completion.fill_shards import CONFLICTED, apply_fill_batch, clear_conflicted

    cells = sorted({c for by in fills.values() for c in by})
    zb, sb = np.full((len(cells), 1), np.nan), np.full((len(cells), 1), np.nan)
    band = np.zeros((len(cells), 1), dtype=np.uint8)
    for by in fills.values():
        rows = np.array([cells.index(c) for c in by], dtype=np.int64)
        apply_fill_batch(zb, sb, band, rows, np.zeros(len(rows), dtype=np.int64),
                         np.array(list(by.values())), np.ones(len(rows)))
    clear_conflicted(zb, sb, band, band == CONFLICTED)
    return {c for c, held in zip(cells, band[:, 0] == 1, strict=True) if held}


def test_a_gate_flip_that_lost_no_fill_is_not_in_the_loss_population() -> None:
    """The round-1 reviews' repro: a block whose r fell under the gate (0.70647 to 0.69526)
    with no fill under either rule, its sole candidate under the MAF floor, entered Z3 and
    the loss tally on its r alone. The loss population (protocol §9, Z3) is the blocks whose
    gate the corrected rule failed and to which stored fills the corrected release lost are
    attributed (`compare_fills`); a flip with nothing lost is reported apart
    (``zero_loss``). The round-3 reviews' repro: a block whose only old attempt a crossover
    overwrote (2/c: its attempts fell, no stored fill was lost) entered the loss and Z3 on
    its attempts; it too is ``zero_loss``. A stored loss on a block whose gate did not fail
    is named apart (``lost_elsewhere``), never in Z3.

    The round-4 spec review's repro: two overlapping blocks filled one cell alike (spec §12:
    one stored cell) and both lost it, beside a loss 1/a alone filled. Both candidates were
    labelled ``zero_loss`` and Z3 ran on 1/a alone. Now the candidates are ``unresolved``,
    the population incomplete (``loss_complete``) with the counts, candidates and examples
    that say why, and Z3 withheld (`loss_holdouts`, which reads no block); so too where no
    replayed block filled a lost cell (every owner empty). No owner is chosen for a cell
    two blocks filled.

    The round-5 reviews' repros: replay chose blocks by changed attempt counts, so where
    three blocks filled one cell alike and only one changed its count, the replay of that
    one owned the cell alone, the population complete. Every attempted block that can fill
    a lost cell's CPRA is now a plausible owner (`plausible_holders`); a cell one that was
    not replayed could fill is ``unexamined``, the population incomplete. And a gate-failed
    block that could hold a lost cell no replay filled was called ``zero_loss``: it is now
    ``unresolved`` (``possible``), as is an opening that could hold an unassigned gain;
    so too where an unreplayed block also holds that cell (round 6), losses and gains."""
    from benchmarks._variable_n_holdout import Tolerances
    from benchmarks.benchmark_completion_calibration_variable_n import (
        compare_fills,
        gain_population,
        loss_holdouts,
        loss_population,
        plausible_holders,
    )

    changes = {"rejected": ["1/a", "1/b"], "undefined_r": ["2/a", "2/b", "2/c"],
               "admitted": [], "unchanged": ["3/a"]}
    out = loss_population(changes, _side({"1/a": 12, "2/a": 4, "2/c": 0}))
    assert out == {"lost": {"rejected": ["1/a"], "undefined_r": ["2/a"]},
                   "lost_cells": {"1/a": 12, "2/a": 4}, "lost_elsewhere": [],
                   "zero_loss": ["1/b", "2/b", "2/c"], "unresolved": [], "loss_complete": True,
                   "unattributed": {"unassigned": 0, "ambiguous": 0, "unexamined": 0,
                                    "candidates": {}, "possible": {}, "examples": []}}
    assert loss_population(changes, _side({"1/a": 12, "3/a": 2}))["lost_elsewhere"] == ["3/a"]

    # The overlap, from the streams: 1:200:C:T filled alike by 1/a and 1/b, one stored cell;
    # 1:100:A:G by 1/a alone. Both lost; the corrected rule filled neither block.
    stored = [(np.array([2**32 + 100, 2**32 + 200]), np.array([b"1:100:A:G", b"1:200:C:T"]))]
    none = np.empty(0, dtype="S1")
    replayed = {"old": {"1/a": np.array([b"1:100:A:G", b"1:200:C:T"]),
                        "1/b": np.array([b"1:200:C:T"])},
                "corrected": {"1/a": none, "1/b": none}}
    lost = compare_fills(stored, [], replayed, _held_by(replayed))["attribution"]["lost"]
    assert lost == _side({"1/a": 1}, ambiguous=1, candidates={"1/a": 1, "1/b": 1},
                         examples=["1:200:C:T"])
    two = {"rejected": ["1/a", "1/b"], "undefined_r": ["2/u"], "admitted": [], "unchanged": []}
    overlap = loss_population(two, lost)
    assert overlap == {"lost": {"rejected": ["1/a"], "undefined_r": []},
                       "lost_cells": {"1/a": 1}, "lost_elsewhere": [], "zero_loss": ["2/u"],
                       "unresolved": ["1/a", "1/b"], "loss_complete": False,
                       "unattributed": {"unassigned": 0, "ambiguous": 1, "unexamined": 0,
                                        "candidates": {"1/a": 1, "1/b": 1}, "possible": {},
                                        "examples": ["1:200:C:T"]}}
    no_harness: Any = None  # an incomplete population reads no block
    withheld = loss_holdouts(no_harness, "x", overlap, Tolerances())
    assert withheld == {"withheld": withheld["withheld"], "unresolved": ["1/a", "1/b"],
                        **overlap["unattributed"]}
    assert "incomplete" in withheld["withheld"]
    # Every owner empty: both lost cells unassigned; no block is a candidate. 1/a and 1/b
    # can hold them (``possible``), so neither is a zero loss; 2/u holds neither, and is.
    orphaned = compare_fills(stored, [], {"old": {"1/a": none, "1/b": none},
                                          "corrected": {}},
                             replayed["old"])["attribution"]["lost"]
    empty_owner = loss_population(two, orphaned)
    assert empty_owner["loss_complete"] is False and empty_owner["lost_cells"] == {}
    assert empty_owner["unattributed"] == {
        "unassigned": 2, "ambiguous": 0, "unexamined": 0, "candidates": {},
        "possible": {"1/a": 2, "1/b": 1}, "examples": ["1:100:A:G", "1:200:C:T"]}
    assert empty_owner["zero_loss"] == ["2/u"]
    assert empty_owner["unresolved"] == ["1/a", "1/b"]
    assert loss_holdouts(no_harness, "x", empty_owner, Tolerances())["unassigned"] == 2
    # The reviews' single-block repro: one gate-failed block, one stored loss, a replay
    # that fills nothing. The block can hold the cell, so its zero is not established.
    sole = compare_fills([(np.array([2**32 + 100]), np.array([b"1:100:A:G"]))], [],
                         {"old": {"1/100-300": none}, "corrected": {"1/100-300": none}},
                         {"1/100-300": np.array([b"1:100:A:G"])})["attribution"]["lost"]
    alone = loss_population({"rejected": ["1/100-300"], "undefined_r": [], "admitted": [],
                             "unchanged": []}, sole)
    assert (alone["zero_loss"], alone["unresolved"]) == ([], ["1/100-300"])

    # A genuine overlap, through production's fill merger: 1/a, 1/b and 1/c each fill X
    # alike under the old rule (one stored cell), 1/a also Z. The corrected rule fails
    # 1/a's gate; 1/b and 1/c still fill X, disagreeing, so X is dropped. Only 1/a's
    # attempt count changes, so only it is replayed.
    x, z = "1:200:C:T", "1:300:G:A"
    old_fills = {"1/a": {x: 1.0, z: 2.0}, "1/b": {x: 1.0}, "1/c": {x: 1.0}}
    new_fills = {"1/b": {x: 1.1}, "1/c": {x: 1.2}}
    assert _merged(old_fills) == {x, z} and _merged(new_fills) == set(), "fixture: both lost"
    counts = {b: (len(old_fills.get(b, {})), len(new_fills.get(b, {})))
              for b in ("1/a", "1/b", "1/c")}
    assert [b for b, (o, n) in counts.items() if o != n] == ["1/a"], "fixture: one changed"
    fillable = {"1/a": np.array([x.encode(), z.encode()]),
                "1/b": np.array([x.encode(), b"1:250:T:C"]),
                "1/c": np.array([x.encode(), b"1:260:A:C"]),
                "1/d": np.array([b"1:900:G:T"]), "2/e": np.array([b"2:5:C:G"])}
    holders = plausible_holders(["1/a"], {"1/a", "1/b", "1/c", "1/d", "2/e"}, ["1/a"],
                                lambda chrom: [b for b in fillable if b.startswith(chrom)],
                                fillable.__getitem__)
    assert sorted(holders) == ["1/a", "1/b", "1/c"]  # 1/d fills nothing 1/a can
    only_a = {"old": {"1/a": fillable["1/a"]}, "corrected": {"1/a": none}}
    cells = [(np.array([2**32 + 200, 2**32 + 300]), np.array([x.encode(), z.encode()]))]
    shared = compare_fills(cells, [], only_a, holders)["attribution"]["lost"]
    assert shared == _side({"1/a": 1}, unexamined=1, examples=[x],
                           candidates={"1/a": 1, "1/b": 1, "1/c": 1})
    unseen = loss_population({"rejected": ["1/a"], "undefined_r": [], "admitted": [],
                              "unchanged": ["1/b", "1/c"]}, shared)
    assert unseen["loss_complete"] is False and unseen["unresolved"] == ["1/a", "1/b", "1/c"]
    assert loss_holdouts(no_harness, "x", unseen, Tolerances())["unexamined"] == 1
    # A gate-changed block the Analysis attempted is a holder wherever it is, replayed or
    # not: a loss it can hold is then never another block's alone, nor its own zero.
    moved = plausible_holders(["1/a"], {"1/a", "1/b", "1/c", "1/d", "2/e"}, ["1/a", "2/e"],
                              lambda chrom: [b for b in fillable if b.startswith(chrom)],
                              fillable.__getitem__)
    assert sorted(moved) == ["1/a", "1/b", "1/c", "2/e"]
    far = compare_fills([(np.array([2 * 2**32 + 5]), np.array([b"2:5:C:G"]))], [], only_a,
                        moved)["attribution"]["lost"]
    assert far == _side({}, unexamined=1, candidates={"2/e": 1}, examples=["2:5:C:G"])
    # The round-6 standards review's repro: a lost cell no replay filled, which an
    # unreplayed block can hold, became unexamined, and the replayed block that holds it
    # (its replay filled another target, at the same count) dropped out of the possible
    # owners, so it was a zero loss. Through the merger: 1/a filled X, 1/b W; the corrected
    # rule gates 1/a. The replay of 1/a fills Y instead.
    w, y, v = "1:250:T:C", "1:220:A:T", "1:280:C:A"
    assert _merged({"1/a": {x: 1.0}, "1/b": {w: 3.0}}) == {x, w}, "fixture: X and W stored"
    assert _merged({"1/b": {w: 3.0}}) == {w}, "fixture: X lost"
    keys = {"1/a": [x, y, z, v], "1/b": [x, w, v], "1/c": [v]}
    held = {b: np.array([k.encode() for k in ks]) for b, ks in keys.items()}
    lost_x = [(np.array([2**32 + 200]), np.array([x.encode()]))]
    elsewhere = {"old": {"1/a": np.array([y.encode()])}, "corrected": {"1/a": none}}
    hidden = compare_fills(lost_x, [], elsewhere,
                           {"1/a": held["1/a"], "1/b": held["1/b"]})["attribution"]["lost"]
    assert hidden == _side({}, unexamined=1, candidates={"1/b": 1}, possible={"1/a": 1},
                           examples=[x])
    gated = loss_population({"rejected": ["1/a"], "undefined_r": [], "admitted": [],
                             "unchanged": ["1/b"]}, hidden)
    assert (gated["zero_loss"], gated["unresolved"], gated["lost_cells"]) == (
        [], ["1/a", "1/b"], {})
    assert gated["loss_complete"] is False
    assert loss_holdouts(no_harness, "x", gated, Tolerances())["possible"] == {"1/a": 1}
    # In one window, partial and multiple matches: X unmatched (1/a, 1/b hold it), Z 1/a's
    # alone (no unreplayed holder), V filled by 1/a and 1/c and held by 1/b. Only Z is
    # owned; only X's replayed holder is a possible owner; nothing is attributed twice.
    mixed = {"old": {"1/a": np.array([y.encode(), z.encode(), v.encode()]),
                     "1/c": np.array([v.encode()])}, "corrected": {"1/a": none, "1/c": none}}
    window = [(np.array([2**32 + 200, 2**32 + 280, 2**32 + 300]),
               np.array([x.encode(), v.encode(), z.encode()]))]
    both = compare_fills(window, [], mixed, held)["attribution"]["lost"]
    assert both == _side({"1/a": 1}, unexamined=2, examples=[x, v],
                         candidates={"1/a": 1, "1/b": 2, "1/c": 1}, possible={"1/a": 1})
    # The unique-owner path stands: where 1/b and 1/c agree under the corrected rule, X is
    # kept, and Z, which neither can fill, is 1/a's alone, the population complete.
    kept = {"1/b": {x: 1.1}, "1/c": {x: 1.1}}
    assert _merged(kept) == {x}, "fixture: X kept"
    after = [(np.array([2**32 + 200]), np.array([x.encode()]))]
    unique = compare_fills(cells, after, only_a, holders)["attribution"]["lost"]
    assert unique == _side({"1/a": 1})
    assert loss_population({"rejected": ["1/a"], "undefined_r": [], "admitted": [],
                            "unchanged": ["1/b", "1/c"]}, unique)["loss_complete"] is True

    # The score review's repro, an opening: r 0.68526 -> 0.71508 with no fill under either
    # rule. A block gained fills only where stored fills the old release lacks are
    # attributed to it; an opening that gained none is apart (``zero_gain``), and one that
    # is a candidate of an ambiguous gain is unresolved, the gains incomplete.
    opened = {**changes, "admitted": ["4/a", "4/b", "4/c"]}
    assert gain_population(opened, _side({"4/a": 5, "4/b": 0})) == {
        "gained": ["4/a"], "zero_gain": ["4/b", "4/c"], "gain_unresolved": [],
        "gain_complete": True}
    assert gain_population(opened, _side({}, ambiguous=1, candidates={"4/b": 1, "4/c": 1})) == {
        "gained": [], "zero_gain": ["4/a"], "gain_unresolved": ["4/b", "4/c"],
        "gain_complete": False}
    assert gain_population(opened, _side({}, unassigned=1, possible={"4/c": 1})) == {
        "gained": [], "zero_gain": ["4/a", "4/b"], "gain_unresolved": ["4/c"],
        "gain_complete": False}
    assert gain_population(opened, _side({}, unexamined=1, candidates={"4/a": 1}))[
        "gain_complete"] is False
    # The same on the gain side: G gained, which the corrected replay of the opened 4/a
    # did not fill (it filled H) and the unreplayed 4/b can hold: 4/a is no zero gain.
    g, h = b"4:10:A:C", b"4:20:G:T"
    gained = compare_fills([], [(np.array([4 * 2**32 + 10]), np.array([g]))],
                           {"old": {"4/a": none}, "corrected": {"4/a": np.array([h])}},
                           {"4/a": np.array([g, h]), "4/b": np.array([g])})
    side = gained["attribution"]["gained"]
    assert side == _side({}, unexamined=1, candidates={"4/b": 1}, possible={"4/a": 1},
                         examples=["4:10:A:C"])
    assert gain_population({**changes, "admitted": ["4/a"]}, side) == {
        "gained": [], "zero_gain": [], "gain_unresolved": ["4/a", "4/b"],
        "gain_complete": False}


def test_stored_fills_are_compared_by_identity_whatever_their_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two releases' stored imputed cells of one Analysis, streamed in variant order in
    windows of their own (`compare_fills`), are compared by canonical identity: the same
    cells cut at other rows, or shifted by a row each, are retained; a cell held only by
    the old release is lost and one held only by the corrected gained, so two releases
    holding the same count of other cells differ, never agree. A key held twice, or a
    stream out of variant order, is refused. So is a release whose fills are not read here
    (`stored_fills`): one not Reference-Completed, a Ragged one, or one without the
    Analysis, never read as holding no fills."""
    from types import SimpleNamespace

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_plan import PlanRefused
    from benchmarks.benchmark_completion_calibration_variable_n import compare_fills
    from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout

    def release(state: CompletionState, layout: PrimaryStorageLayout) -> SimpleNamespace:
        return SimpleNamespace(analyses_path="analyses.tsv", manifest=SimpleNamespace(
            completion_state=state, primary_layout=layout))

    done = CompletionState.REFERENCE_COMPLETED
    held = {"observed": release(CompletionState.OBSERVED_ONLY, PrimaryStorageLayout.DENSE),
            "ragged": release(done, PrimaryStorageLayout.RAGGED),
            "dense": release(done, PrimaryStorageLayout.DENSE)}
    monkeypatch.setattr(driver, "open_store", lambda path: held[str(path)])
    monkeypatch.setattr(driver, "read_analysis_records",
                        lambda path: [SimpleNamespace(analysis_id="lown")])
    for path, name, why in (("observed", "lown", "not Reference-Completed"),
                            ("ragged", "lown", "a ragged release's stored fills"),
                            ("dense", "nowhere", "holds no Analysis nowhere")):
        with pytest.raises(PlanRefused, match=why):
            driver.stored_fills(Path(path), Path("dense"), [name])

    def chunks(cells: list[tuple[int, int, str]], cuts: list[int]) -> list[tuple]:
        loc = np.array([rank * 2**32 + pos for rank, pos, _ in cells], dtype=np.int64)
        key = np.array([k.encode() for _, _, k in cells])
        edges = [0, *cuts, len(cells)]
        return [(loc[a:b], key[a:b]) for a, b in zip(edges[:-1], edges[1:], strict=True)]

    cells = [(1, 100, "1:100:A:G"), (1, 100, "1:100:A:T"), (1, 205, "1:205:C:T"),
             (2, 50, "2:50:G:A"), (23, 9, "X:9:T:C")]
    same = compare_fills(chunks(cells, [1, 3]), chunks(cells, [2]))
    assert {k: same[k] for k in ("old", "corrected", "retained", "lost", "gained")} == {
        "old": 5, "corrected": 5, "retained": 5, "lost": 0, "gained": 0}
    traded = [*cells[:2], (1, 300, "1:300:G:C"), *cells[3:]]
    out = compare_fills(chunks(cells, [4]), chunks(traded, [1, 2, 3]))
    assert (out["old"], out["corrected"], out["retained"], out["lost"], out["gained"]) == (
        5, 5, 4, 1, 1)
    assert out["lost_examples"] == ["1:205:C:T"] and out["gained_examples"] == ["1:300:G:C"]
    gone = compare_fills(chunks(cells, []), chunks(cells[1:4], [1]))
    assert (gone["lost"], gone["gained"], gone["lost_examples"]) == (
        2, 0, ["1:100:A:G", "X:9:T:C"])
    assert "attribution" not in gone
    # Attributed to the replayed blocks (each rule's, by key): 1:100:A:G only 1/a filled;
    # X:9:T:C both 23/y and 23/z did, so it is ambiguous; the gained 1:300:G:C no
    # corrected-rule block filled, so it is unassigned. 2/a's replay filled 2:60:T:C, which
    # the old release does not hold imputed (a crossover's, say): not held.
    moved = [cells[1], cells[2], (1, 300, "1:300:G:C"), cells[3]]
    replayed = {"old": {"1/a": np.array([b"1:100:A:G", b"1:100:A:T"]),
                        "23/y": np.array([b"X:9:T:C"]), "23/z": np.array([b"X:9:T:C"]),
                        "2/a": np.array([b"2:50:G:A", b"2:60:T:C"])},
                "corrected": {"1/c": np.array([b"1:205:C:T"])}}
    out = compare_fills(chunks(cells, [2]), chunks(moved, [3]), replayed, _held_by(replayed))
    assert (out["lost"], out["gained"]) == (2, 1)
    assert out["attribution"] == {
        "lost": _side({"1/a": 1}, ambiguous=1, candidates={"23/y": 1, "23/z": 1},
                      examples=["X:9:T:C"]),
        "gained": _side({}, unassigned=1, examples=["1:300:G:C"]),
        "not_held": {"old": {"2/a": 1}, "corrected": {}, "examples": ["2:60:T:C"]}}
    # The round-4 standards review's repro: every replayed block of a side empty (the
    # old-rule fit gated everywhere; no corrected-rule block at all). Each lost and gained
    # cell is unassigned, named, and the record is strict JSON, never an IndexError.
    import json

    from benchmarks._variable_n_holdout import strict_json

    empty = {"old": {"1/a": np.empty(0, dtype="S1")}, "corrected": {}}
    out = compare_fills(chunks(cells, [2]), chunks(moved, [3]), empty, _held_by(empty))
    assert out["attribution"]["lost"] == _side({}, unassigned=2,
                                               examples=["1:100:A:G", "X:9:T:C"])
    assert out["attribution"]["gained"] == _side({}, unassigned=1, examples=["1:300:G:C"])
    assert out["attribution"]["not_held"] == {"old": {}, "corrected": {}, "examples": []}
    assert json.loads(strict_json(out))["attribution"] == out["attribution"]
    # An attribution is never made without its plausible owners: a replay alone cannot
    # say whether an unreplayed block could have filled the same cell.
    with pytest.raises(ValueError, match="plausible owners"):
        compare_fills(chunks(cells, [2]), chunks(moved, [3]), replayed)
    with pytest.raises(PlanRefused, match="twice"):
        compare_fills(chunks([*cells[:2], cells[1]], []), chunks(cells, []))
    with pytest.raises(PlanRefused, match="variant order"):
        compare_fills(chunks(cells, [3]), chunks([cells[3], *cells[:3]], [1]))


def test_the_inventory_binds_the_replay_s_blocks_and_must_agree_with_its_counts() -> None:
    """The approved inventory is `PROTOCOL_595`'s. An inventory must hold the frozen
    regression's counts (its lost, undefined and
    control blocks and dumps, each dump on one of its blocks), or the protocol is refused;
    with one, a replay's inputs naming other control blocks are refused, unrecorded."""
    import dataclasses

    from benchmarks._variable_n_plan import PROTOCOL_595, BlockInventory, PlanRefused, Protocol
    from benchmarks.benchmark_completion_calibration_variable_n import require_frozen

    real = PROTOCOL_595.regression
    assert real is not None
    # The inventory the owner approved on 21 Dec 2026 (opengwas/opengwasdb#595, comment
    # 7905813112), transcribed from `dryrun/587-refn`'s completed releases and probe
    # dumps; its counts are checked as the protocol is built.
    approved = real.inventory
    assert approved is not None, "the approved inventory is the protocol's"
    assert approved.undefined == ("16/24344311-26119504", "20/12037214-13707828",
                                  "6/135614756-138017959")
    assert approved.controls == ("1/102190802-103548953", "1/103548953-105886179",
                                 "1/105886179-109703087")
    assert {b for _, b in approved.dumps} == {*approved.lost, *approved.controls}
    assert all(name == block.replace("/", "_") for name, block in approved.dumps)
    lost = tuple(f"1/r{k:02d}" for k in range(18))
    controls = ("4/c0", "4/c1", "4/c2")
    dumps = tuple((f"d{k:02d}", b) for k, b in enumerate([*lost, *controls]))
    inventory = BlockInventory(lost, lost[15:], controls, dumps)
    frozen = dataclasses.replace(real, inventory=inventory)
    for bad in (dataclasses.replace(inventory, lost=lost[:17]),
                dataclasses.replace(inventory, undefined=("9/x", *lost[16:])),
                dataclasses.replace(inventory, controls=controls[:2]),
                dataclasses.replace(inventory, dumps=dumps[:20]),
                dataclasses.replace(inventory, dumps=(("d00", "9/x"), *dumps[1:]))):
        with pytest.raises(ValueError, match="inventory"):
            dataclasses.replace(real, inventory=bad)
    protocol = dataclasses.replace(PROTOCOL_595, regression=frozen)
    record = {"analysis": real.analysis, "controls": [real.control],
              "control_blocks": list(controls), "probe": "p", "refit": "r",
              "reference_n": list(real.reference_ns), "scales": list(real.scales)}
    assert require_frozen(record, protocol) is frozen
    # The standards review's repro: the refit table's columns are in the frozen order, and
    # its reverse passed a sorted comparison. Each is compared in the order declared.
    for reverse in ("reference_n", "scales"):
        with pytest.raises(PlanRefused, match="frozen"):
            require_frozen({**record, reverse: record[reverse][::-1]}, protocol)
    with pytest.raises(PlanRefused, match="control blocks"):
        require_frozen({**record, "control_blocks": ["5/s0", "5/s1", "5/s2"]}, protocol)
    assert isinstance(protocol, Protocol)


def test_codes_are_compared_target_by_target() -> None:
    """The review's repro: two targets trading codes read as identical once each side was
    sorted. By target they are mixed; one rising is rose; other targets are fills
    changed; none on either side is no fills, never identical."""
    from benchmarks.benchmark_completion_calibration_variable_n import code_change

    def fills(pairs: list[tuple[int, int]]) -> np.ndarray:
        out = np.zeros(len(pairs), dtype=[("local_index", np.int64), ("r2_code", np.uint8)])
        for k, (row, code) in enumerate(pairs):
            out[k] = row, code
        return out

    a = fills([(1, 100), (2, 200)])
    assert code_change(a, fills([(2, 100), (1, 200)])) == "mixed"
    assert code_change(a, fills([(2, 200), (1, 120)])) == "rose"
    assert code_change(a, fills([(1, 90), (2, 200)])) == "fell"
    assert code_change(a, a[::-1]) == "identical"
    assert code_change(a, fills([(1, 100), (3, 200)])) == "fills changed"
    assert code_change(fills([]), fills([])) == "no fills"


def test_engine_revision_names_the_package_actually_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The review's repro: the revision was the checkout's HEAD whatever was imported. It
    now carries the imported `opengwasdb`'s fingerprint (`_artifact.package_fingerprint`),
    so other code under the same commit is another revision."""
    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._artifact import package_fingerprint

    assert package_fingerprint()[1] in driver.engine_revision()
    monkeypatch.setattr(driver, "package_fingerprint", lambda: ("elsewhere", "f" * 64))
    assert "f" * 64 in driver.engine_revision()


def test_the_release_digest_binds_linked_directories_and_refuses_a_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The review's repro: a linked `data.zarr` was skipped, so its content was unbound. It
    is followed and bound; a link back into the release is refused, never walked. Hashed
    file by file across two workers, both of which take files, the digest is the one
    process's, each file's path, size and sha256 as `files_sha256` binds them."""
    import functools

    import tests.supervised_jobs as jobs
    from benchmarks import _variable_n_plan as plan
    from benchmarks._variable_n_plan import PlanRefused, release_digest
    from opengwasdb.model.digests import compute_file_sha256, files_sha256

    root, elsewhere = tmp_path / "release", tmp_path / "planes"
    root.mkdir()
    elsewhere.mkdir()
    (root / "manifest.json").write_text("{}")
    (elsewhere / "z").write_bytes(b"1")
    (root / "data.zarr").symlink_to(elsewhere, target_is_directory=True)
    before = release_digest(root)
    assert before == files_sha256(sorted(
        (name, (root / name).stat().st_size, compute_file_sha256(root / name))
        for name in ("manifest.json", "data.zarr/z")))
    pids = tmp_path / "digest-workers"
    pids.mkdir()
    jobs.REAL["file_entry"] = plan._file_entry
    with monkeypatch.context() as patched:
        patched.setattr(plan, "_file_entry", functools.partial(
            jobs.split_across_workers, str(pids), "file_entry"))
        assert release_digest(root, workers=2) == before
    split = {int(p.name) for p in pids.iterdir()}
    assert len(split) == 2 and os.getpid() not in split, split
    (elsewhere / "z").write_bytes(b"2")
    assert release_digest(root) != before
    (elsewhere / "back").symlink_to(root, target_is_directory=True)
    with pytest.raises(PlanRefused, match="twice"):
        release_digest(root)


def test_blocks_are_classed_by_what_the_corrected_rule_did_to_their_gate() -> None:
    """r 0.75 -> 0.65 is rejected, r 0.8 -> NaN or none undefined, 0.6 -> 0.72 admitted,
    0.9 -> 0.85 and 0.5 -> 0.4 unchanged. The reviews' repro: a block with no r under
    either rule (g), or under the gate before and without r after (h), was undefined, so
    Z3 held out blocks the old rule never filled. Only an old-rule fill the corrected rule
    leaves without r is undefined (protocol §9); the others kept their gate decision."""
    from benchmarks.benchmark_completion_calibration_variable_n import gate_changes

    old = {"a": 0.75, "b": 0.8, "c": 0.6, "d": 0.9, "e": 0.5, "f": 0.8, "g": None, "h": 0.5}
    new = {"a": 0.65, "b": float("nan"), "c": 0.72, "d": 0.85, "e": 0.4, "f": None,
           "g": float("nan"), "h": None}
    assert gate_changes(old, new, 0.7) == {"rejected": ["a"], "undefined_r": ["b", "f"],
                                           "admitted": ["c"], "unchanged": ["d", "e", "g", "h"]}


# ── Seam 4: independent comparisons ──────────────────────────────────────────────────────


def test_the_bands_and_measures_are_the_579_calibration_s_own() -> None:
    """One owner of the bands, a band's predicted and achieved r2, the squared correlation
    and the beta slope: the #579
    calibration benchmark and this harness import them from `benchmarks._calibration_shared`.
    On ordinary data they are numpy's corrcoef squared and polyfit slope, and the #579
    numbers are unchanged. A series without variance has no correlation: NaN, not a number."""
    from benchmarks import _calibration_shared as shared
    from benchmarks import _variable_n_holdout as holdout_mod
    from benchmarks import benchmark_completion_calibration as calibration_579

    assert calibration_579.BINS is shared.BINS is holdout_mod.BINS
    assert calibration_579.MAF_BINS is shared.MAF_BINS
    assert calibration_579._r2 is shared.squared_correlation
    assert calibration_579.band_r2 is shared.band_r2 is holdout_mod.band_r2
    pred, imp, truth = np.array([0.9, 0.7]), np.array([1.0, 2.0]), np.array([1.0, 3.0])
    assert shared.band_r2(pred, imp, truth) == pytest.approx((0.8, 1.0))
    rng = np.random.default_rng(595)
    x, y = rng.standard_normal(50), rng.standard_normal(50)
    assert shared.squared_correlation(x, y) == float(np.corrcoef(x, y)[0, 1] ** 2)
    assert shared.ols_slope(x, 3 * x + 1) == pytest.approx(3.0)
    assert np.isnan(shared.squared_correlation(np.ones(5), y[:5]))
    assert np.isnan(shared.squared_correlation(x[:1], y[:1]))
    # The review's repro: 240 equal values of 0.1 have a float std of 1.4e-17, not 0, and
    # corrcoef gave them a correlation. Equal values have no variance, whatever rounding says.
    constant = np.full(240, 0.1)
    assert np.std(constant) > 0, "fixture: rounding leaves a std"
    assert np.isnan(shared.squared_correlation(constant, rng.standard_normal(240)))
    assert np.isnan(shared.squared_correlation(rng.standard_normal(240), constant))


def test_each_target_is_filled_skipped_gated_unfitted_or_dropped() -> None:
    """Five targets of one pair: row 3 filled, row 5 below the floor, the rest unfilled, by
    the pair's r, whether its fit returned none and whether production scored it: below 0.7
    the gate; no r with a fit, no r (``no_r``); no r as the fit returned none, its own
    outcome (``fit_none``, protocol §7); at or above 0.7 and scored, dropped (code 0 or not
    a storable Z and SE, which production removes before its fill rows). At or above 0.7
    unscored is no outcome production has: it is refused."""
    from benchmarks._variable_n_holdout import classify

    rows, filled, below = np.array([3, 5, 7, 9]), np.array([3]), np.array([5])
    assert classify(rows, filled, below, 0.9, True, 0.7, fit_none=False).tolist() == [
        "filled", "below_floor", "dropped", "dropped"]
    assert classify(rows, filled, below, 0.5, True, 0.7, fit_none=False).tolist() == [
        "filled", "below_floor", "gate", "gate"]
    for r in (None, float("nan")):
        assert classify(rows, filled, below, r, False, 0.7, fit_none=False).tolist() == [
            "filled", "below_floor", "no_r", "no_r"]
        assert classify(rows, filled, below, r, False, 0.7, fit_none=True).tolist() == [
            "filled", "below_floor", "fit_none", "fit_none"]
    with pytest.raises(ValueError, match="unscored"):
        classify(rows, filled, below, 0.9, False, 0.7, fit_none=False)


def test_a_fit_that_returned_none_is_seen_apart_from_one_without_r() -> None:
    """Production records no r for both (`run_block`), so the harness watches the fit:
    constant tags give the elastic net nothing to fit (None), varied ones a fit whose r
    may still be undefined. Only the first is counted, and the fit's results are its own."""
    from benchmarks.benchmark_completion_calibration_variable_n import fits_returning_none
    from opengwasdb.completion.impute import impute_z_block

    vectors = np.linalg.qr(np.random.default_rng(1).normal(size=(12, 4)))[0]
    values = np.ones(4)
    flat = np.r_[np.full(6, 1.5), np.full(6, np.nan)]
    varied = np.r_[np.random.default_rng(2).normal(size=6), np.full(6, np.nan)]
    seen: list[int] = []
    with fits_returning_none(lambda: seen.append(1)):
        got = impute_z_block(flat, vectors, values)
        impute_z_block(varied, vectors, values)
    assert got[0] is None and seen == [1], "the constant tags' fit, not the varied one"
    impute_z_block(flat, vectors, values)
    assert seen == [1], "unwatched once the block is done"


def test_truths_and_fills_meet_on_the_reference_n_scale() -> None:
    """A fill scored code 254 (r2 1) of Z 2 imputes z~ = 2; code 64 (decoded 64 / 254)
    imputes 2 / sqrt(64 / 254). A truth z 3 at N 2,500 against a reference N of 10,000 is
    z~ = 3 x 2 = 6 (`_ReferenceScale`'s z~); an Analysis without N is its z. A fill carrying
    code 0 or 255 is none production writes, and is refused rather than divided by."""
    from benchmarks._variable_n_holdout import imputed_z_tilde, true_z_tilde

    imp = imputed_z_tilde(np.array([2.0, 2.0]), np.array([254, 64], dtype=np.uint8))
    assert imp.tolist() == pytest.approx([2.0, 2.0 / np.sqrt(64 / 254)])
    for code in (0, 255):
        with pytest.raises(ValueError, match="code"):
            imputed_z_tilde(np.array([2.0]), np.array([code], dtype=np.uint8))
    truth = true_z_tilde(np.array([3.0, 3.0]), np.array([2_500.0, 10_000.0]), 10_000.0)
    assert truth.tolist() == pytest.approx([6.0, 3.0])
    assert true_z_tilde(np.array([3.0]), None, 10_000.0).tolist() == [3.0]


def _orthogonal(n: int, achieved: float) -> tuple[np.ndarray, np.ndarray]:
    """Two zero-mean series whose squared correlation is ``achieved`` exactly: x of +-1
    and y = x + a e, e orthogonal to x, so r^2 = 1 / (1 + a^2)."""
    x = np.tile([1.0, -1.0, 1.0, -1.0], n // 4)
    e = np.tile([1.0, 1.0, -1.0, -1.0], n // 4)
    return x, x + np.sqrt(1 / achieved - 1) * e


#: Every band's production share, small: no sparse band is material unless a case says.
_SMALL = dict.fromkeys((0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95), 0.01)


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
                           clusters, analyses, Tolerances(), "scattered", _SMALL)
    bands = {b["lo"]: b for b in out["bands"]}
    assert bands[0.95]["achieved"] == pytest.approx(0.98) and bands[0.95]["status"] == "pass"
    assert bands[0.8]["achieved"] == pytest.approx(0.5) and bands[0.8]["status"] == "fail"
    assert bands[0.5]["n"] == 100 and bands[0.5]["status"] == "sparse"
    assert bands[0.95]["sqrt_achieved_over_predicted"] == pytest.approx(np.sqrt(0.98))
    assert out["error"] == pytest.approx((200 * 0.02 + 200 * (216 / 254 - 0.5)) / 400)
    assert out["T1"] == "fail" and out["T2"] == "fail" and out["extend"] is False

    # Without the failing band, the sparse band decides T1. It is immaterial only when
    # production's share of it is known and under 5%. Unknown, either because production
    # made no fills (None) or because the band is not recorded, is inconclusive, never 0.
    keep = r2 != 216 / 254
    x, y = np.concatenate([x1, x2, x3])[keep], np.concatenate([y1, y2, y3])[keep]
    unrecorded = {k: v for k, v in _SMALL.items() if k != 0.7}
    for share, t1 in ((None, "inconclusive"), (_SMALL, "pass"),
                      ({**_SMALL, 0.5: 0.20}, "inconclusive"), (unrecorded, "inconclusive")):
        out = band_calibration(r2[keep], x, y, clusters[keep], analyses[keep], Tolerances(),
                               "scattered", share)
        assert (out["T1"], out["T2"]) == (t1, "pass"), share
        assert out["extend"] is (t1 == "inconclusive"), share


def test_a_material_sparse_band_calls_for_the_extension_beside_a_failing_band() -> None:
    """A failing band does not hide a material sparse one, below it or above it: T1 is FAIL,
    and the extension is still called for, since the sparse band's evidence is missing."""
    from benchmarks._variable_n_holdout import Tolerances, band_calibration

    x2, y2 = _orthogonal(200, 0.5)
    x3, y3 = _orthogonal(100, 0.9)
    clusters = np.tile(np.arange(5), 60)
    for sparse_code, lo in ((152, 0.5), (254, 0.95)):
        r2 = np.concatenate([np.full(200, 216 / 254), np.full(100, sparse_code / 254)])
        out = band_calibration(r2, np.concatenate([x2, x3]), np.concatenate([y2, y3]),
                               clusters, clusters % 3, Tolerances(), "scattered",
                               {**_SMALL, lo: 0.20})
        assert out["T1"] == "fail" and out["extend"] is True, lo


def test_a_band_without_a_correlation_is_inconclusive_never_a_fail_or_nan() -> None:
    """200 targets over 5 pairs and 3 Analyses, enough to judge, whose imputed z~ is
    constant: no achieved r2 exists. The band is `undefined`, outside T2, and, being
    material, inconclusive and a call for the extension. Nothing in the result is NaN, so
    it writes as strict JSON."""
    from benchmarks._variable_n_holdout import Tolerances, band_calibration, strict_json

    clusters = np.tile(np.arange(5), 40)
    out = band_calibration(np.full(200, 1.0), np.ones(200), np.arange(200.0), clusters,
                           clusters % 3, Tolerances(), "scattered", {**_SMALL, 0.95: 0.5})
    band = next(b for b in out["bands"] if b["lo"] == 0.95)
    assert band["status"] == "undefined" and band["achieved"] is None
    assert (out["T1"], out["T2"], out["extend"]) == ("inconclusive", "absent", True)
    strict_json(out)
    with pytest.raises(ValueError, match="JSON"):
        strict_json({"x": float("nan")})


def test_se_beta_effective_n_and_interval_coverage_worked_by_hand() -> None:
    """SE: an imputed 0.02 scored 1 against an observed 0.01 at N 2,500 of a reference
    10,000 (0.005 on its scale) is rho = 4. Effective N: a score of 0.5 at reference N 10,000
    is an N of 5,000, so a ratio of 1 to an observed 5,000. Beta: observed twice imputed,
    slope 2, in its MAF bin. Interval: |beta_imp - beta_obs| = beta_imp of 1..4 within
    1.96 x SE 1 covers one of four. Effective N is production's (`precision.effective_n`),
    from the code."""
    from benchmarks._variable_n_holdout import (
        beta_by_maf,
        beta_summary,
        effective_n_ratio,
        interval_coverage,
        se_ratio,
    )

    rho = se_ratio(np.array([0.02]), np.array([1.0]), np.array([0.01]),
                   np.array([2_500.0]), np.array([10_000.0]))
    assert rho.tolist() == pytest.approx([4.0])
    assert effective_n_ratio(np.array([127], dtype=np.uint8), np.array([10_000.0]),
                             np.array([5_000.0])).tolist() == [1.0]
    imputed = np.array([1.0, 2.0, 3.0, 4.0])
    assert beta_summary(imputed, 2 * imputed)["slope"] == pytest.approx(2.0)
    assert beta_summary(np.ones(4), imputed)["slope"] is None
    # The review's repro: 240 constant imputed betas of 0.1 against truths near 0.2 gave a
    # slope of about 1 (polyfit through a rounding residue). No regression exists on them.
    truth = 0.2 + np.random.default_rng(0).normal(0, 0.01, 240)
    assert beta_summary(np.full(240, 0.1), truth) == {
        "n": 240, "slope": None, "r2": None, "relative_rmse": None}
    by_maf = {b["lo"]: b for b in beta_by_maf(imputed, 2 * imputed, np.full(4, 0.2))}
    assert by_maf[0.05]["n"] == 4 and by_maf[0.05]["slope"] == pytest.approx(2.0)
    assert by_maf[0.0]["n"] == 0 and by_maf[0.0]["slope"] is None
    coverage = interval_coverage(imputed, 2 * imputed, np.ones(4))
    assert (coverage["covered"], coverage["n"]) == (1, 4)
    assert coverage["share"] == pytest.approx(0.25)
    assert interval_coverage(np.empty(0), np.empty(0), np.empty(0))["share"] is None


def test_signal_errors_count_false_and_missed_hits_with_their_denominators() -> None:
    """Four targets: imputed Z 6 / observed 6 (a true hit), 6 / 1 (false: observed p above
    1e-5), 1 / 6 (missed) and an unfilled one observed at 7 (missed)."""
    from benchmarks._variable_n_holdout import Tolerances, signal_counts

    out = signal_counts(np.array([True, True, True, False]),
                        np.array([6.0, 6.0, 1.0, np.nan]), np.array([6.0, 1.0, 6.0, 7.0]),
                        Tolerances())
    assert (out["targets"], out["imputed_hits"], out["false_hits"]) == (4, 2, 1)
    assert (out["observed_hits"], out["missed_hits"]) == (3, 2)
    assert out["false_share"] == pytest.approx(0.5)
    assert signal_counts(np.zeros(2, bool), np.full(2, np.nan), np.zeros(2),
                         Tolerances())["false_share"] is None


@pytest.mark.parametrize(
    ("scattered", "contiguous", "want"),
    [
        ((395, 0), (0, 0), "inconclusive"),
        ((20, 1), (20, 1), "pass"),
        ((19, 0), (40, 0), "inconclusive"),
        ((20, 2), (40, 0), "fail"),
        ((21, 1), (100, 6), "fail"),
    ],
    ids=["one-scheme-only", "edge-20-and-5pc", "19-hits", "10pc", "6pc-other-scheme"],
)
def test_t6_judges_each_scheme_on_its_own_hits(
    scattered: tuple[int, int], contiguous: tuple[int, int], want: str
) -> None:
    """T6 is each scheme's own: (imputed hits, false hits) per scheme over R and S. Each needs
    20 imputed hits and at most 5% false; hits in one scheme never stand in for the other's.
    395 scattered hits beside none contiguous is inconclusive, not a pass."""
    from benchmarks._variable_n_holdout import Tolerances, t6_evidence

    def counts(hits: int, false: int) -> dict:
        return {"imputed_hits": hits, "false_hits": false}

    out = t6_evidence({"scattered": counts(*scattered), "contiguous": counts(*contiguous)},
                      Tolerances())
    assert out["T6"] == want


def test_a_cluster_bootstrap_keeps_each_draw_s_multiplicity() -> None:
    """Clusters A, B and C hold the values 0, 3 and 90. A draw of A, A and C stands for
    three clusters, A twice: its mean is (0 + 0 + 90) / 3 = 30, not the 45 of a mask that
    keeps A once. The interval is over the draws whose statistic exists, and the ones
    without are counted."""
    from benchmarks._variable_n_holdout import ClusterIndex, cluster_interval

    values = np.array([0.0, 3.0, 90.0])
    index = ClusterIndex(np.array(["A", "B", "C"]))
    picks = np.array([index.position("A"), index.position("A"), index.position("C")])
    assert float(values[index.rows(picks)].mean()) == 30.0
    rng = np.random.default_rng(595)
    out = cluster_interval(lambda p: float(values[index.rows(p)].mean()), index.size, 200, rng)
    assert out["draws"] == 200 and out["undefined"] == 0
    assert 0.0 <= out["lo"] <= out["hi"] <= 90.0
    none = cluster_interval(lambda p: None, index.size, 10, rng)
    assert none["lo"] is None and none["undefined"] == 10
    assert cluster_interval(lambda p: 1.0, 1, 10, rng) is None, "one cluster: no interval"


def test_a_failure_whose_interval_crosses_its_threshold_is_labelled_uncertain() -> None:
    """A fail is `uncertain` when its 95% interval reaches the pass region, else certain. An
    absent interval labels nothing, nor does one with a draw missing (not `complete`)."""
    from benchmarks._variable_n_holdout import uncertain

    def drawn(lo: float, hi: float, whole: bool = True) -> dict:
        return {"lo": lo, "hi": hi, "complete": whole}

    assert uncertain(drawn(0.04, 0.06), None, 0.05) is True
    assert uncertain(drawn(0.06, 0.08), None, 0.05) is False
    assert uncertain(drawn(0.85, 0.89), 0.90, 1.10) is False
    assert uncertain(drawn(0.85, 0.95), 0.90, 1.10) is True
    assert uncertain(drawn(0.04, 0.06, whole=False), None, 0.05) is None
    assert uncertain(None, 0.9, 1.1) is None


_PASSING = dict.fromkeys(("T1", "T2", "T3", "T4", "T5", "T6"), "pass")


@pytest.mark.parametrize(
    ("evidence", "controls", "inputs", "want"),
    [
        (_PASSING, True, True, "PASS"),
        ({k: v for k, v in _PASSING.items() if k != "T6"}, True, True, "INCONCLUSIVE"),
        ({**_PASSING, "T6": "inconclusive"}, True, True, "INCONCLUSIVE"),
        ({**_PASSING, "T2": "absent"}, True, True, "INCONCLUSIVE"),
        (_PASSING, None, True, "INCONCLUSIVE"),
        (_PASSING, False, True, "INCONCLUSIVE"),
        (_PASSING, True, False, "INCONCLUSIVE"),
        ({**_PASSING, "T1": "fail", "T3": "inconclusive"}, True, True, "FAIL"),
    ],
    ids=["all-pass", "t6-absent", "t6-inconclusive", "t2-absent", "controls-absent",
         "controls-unproven", "inputs-unapproved", "one-fail"],
)
def test_a_verdict_passes_only_on_complete_evidence(
    evidence: dict[str, str], controls: bool | None, inputs: bool, want: str
) -> None:
    """The offered verdict: PASS only when every T is a pass, the controls were identical
    under both rules and the inputs approved; any fail is FAIL; anything else, absent,
    sparse or inconclusive, is INCONCLUSIVE. It is offered for the owner, not asserted."""
    from benchmarks._variable_n_holdout import verdict

    out = verdict(evidence, controls_identical=controls, inputs_approved=inputs,
                  tolerances_approved=True, uncertain=[])
    assert out["verdict"] == want
    assert "owner" in out["status"]


def test_a_failing_verdict_names_its_uncertain_measures() -> None:
    from benchmarks._variable_n_holdout import verdict

    out = verdict({**_PASSING, "T2": "fail", "T4": "fail"}, controls_identical=True,
                  inputs_approved=True, tolerances_approved=True, uncertain=["T2"])
    assert out["verdict"] == "FAIL" and out["uncertain"] == ["T2"]


def test_the_default_tolerances_are_the_owner_approved_ones_and_any_change_is_not() -> None:
    """The owner approved the proposed tolerances on 17 Dec 2026 (#595), with the protocol's
    1,000 bootstrap draws. The defaults carry that approval. A configured change keeps its
    values, names what differs and is not approved. Complete passing evidence then stays
    INCONCLUSIVE, since the gates are not the agreed ones."""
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
            agreed.full_n, agreed.bootstrap_draws) == (200, 5, 3, 0.9, 1000)

    looser = Tolerances(over_high=0.08, error={"scattered": 0.05, "contiguous": 0.10},
                        bootstrap_draws=0)
    assert looser.approval["approved"] is False
    assert looser.approval["differs"] == ["bootstrap_draws", "error", "over_high"]

    passing = dict.fromkeys(("T1", "T2", "T3", "T4", "T5", "T6"), "pass")
    for tol, want in ((agreed, "PASS"), (looser, "INCONCLUSIVE")):
        out = verdict(passing, controls_identical=True, inputs_approved=True,
                      tolerances_approved=tol.approval["approved"], uncertain=[])
        assert out["verdict"] == want


def test_the_extension_is_called_for_by_a_material_band_whatever_else_fails() -> None:
    """R is extended once (protocol §8) when, under either scheme, the verdict's bands hold a
    material sparse or undefined band (`band_calibration`'s ``extend``), even where another
    band fails; never for the old rule's or a lower stratum's bands."""
    from benchmarks.benchmark_completion_calibration_variable_n import extension_needed

    def summary(scattered: bool, contiguous: bool) -> dict:
        return {"measures": {
            "corrected/scattered/variable_n/full": {"T1": "fail", "extend": scattered},
            "corrected/contiguous/variable_n/full": {"T1": "pass", "extend": contiguous},
            "old/scattered/variable_n/full": {"extend": True},
            "corrected/scattered/variable_n/mid": {"extend": True},
        }}

    assert extension_needed(summary(True, False))
    assert extension_needed(summary(False, True))
    assert not extension_needed(summary(False, False))


def test_the_extension_is_drawn_once_from_the_plan_and_then_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Store whose first evaluation calls for the extension evaluates E alone, once, and
    is summarised again on R's evidence and E's together: R is not run again. The bands
    that called for it stay required in the second summary, whatever the new production
    shares. That result stands even if it still calls for one: no third pass. A plan
    without E stops the run."""
    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_holdout import Tolerances

    seen: list[tuple[list[str], bool]] = []
    summaries: list[tuple[list[str], dict]] = []

    def collect(harness: object, store: object, blocks: list[str], *, signal: bool,
                keep: object = ()) -> list:
        seen.append((list(blocks), signal))
        return list(blocks)

    def summarize_evidence(evidence: list, tol: object, *, required: dict,
                           **_: object) -> dict:
        summaries.append((evidence, required))
        bands = [{"lo": 0.5, "status": "sparse", "material": True},
                 {"lo": 0.8, "status": "pass", "material": False},
                 {"lo": 0.3, "status": "sparse", "material": True}]
        return {"measures": {f"corrected/{s}/variable_n/full": {"extend": True, "bands": bands}
                             for s in ("scattered", "contiguous")}, "pass": len(summaries)}

    monkeypatch.setattr(driver, "collect_evidence", collect)
    monkeypatch.setattr(driver, "summarize_evidence", summarize_evidence)
    monkeypatch.setattr(driver, "joined", lambda a, b: [*a, *b])
    store = {"blocks": {"R": ["1/a", "1/b"], "E": ["2/c"], "S": {}}}
    harness = type("H", (), {"store": type("S", (), {"label": "EUR"}), "retained": {},
                             "workers": 1})()
    out = driver.evaluate_store(harness, store, Tolerances(), seed=595, inputs_approved=True,
                                extension_blocks=1)
    assert seen == [(["1/a", "1/b"], True), (["2/c"], False)]
    assert summaries[0] == (["1/a", "1/b"], {})
    assert summaries[1] == (["1/a", "1/b", "2/c"], {"scattered": [0.5], "contiguous": [0.5]})
    assert out["pass"] == 2 and out["extension"] == {
        "needed": True, "used": True, "blocks": 1, "planned": 1,
        "required_bands": {"scattered": [0.5], "contiguous": [0.5]}}
    with pytest.raises(ValueError, match="extension"):
        driver.evaluate_store(harness, {"blocks": {"R": [], "S": {}}}, Tolerances(),
                              seed=595, inputs_approved=True, extension_blocks=1)
    # The reviews' repro: a panel with 41 autosomal blocks drew R = 40 and E = 1, and the
    # one block was run as "40 more" (protocol §8). An extension short of the protocol's
    # size is not run: the first summary stands, its material band still inconclusive.
    seen.clear()
    summaries.clear()
    out = driver.evaluate_store(harness, store, Tolerances(), seed=595, inputs_approved=True,
                                extension_blocks=40)
    assert seen == [(["1/a", "1/b"], True)] and out["pass"] == 1
    assert out["extension"] == {"needed": True, "used": False, "blocks": 1, "planned": 40}


def test_a_band_that_called_for_the_extension_stays_required_whatever_its_new_share() -> None:
    """The review's repro: a band from 0.5 with no target called for the extension at a 5%
    production share. Evaluated again at 4.9%, it would be immaterial and T1 would pass on
    the other bands; required, it stays material and T1 is inconclusive."""
    from benchmarks._variable_n_holdout import Tolerances, band_calibration

    rng = np.random.default_rng(0)
    z = rng.normal(size=600)
    truth = z + rng.normal(0, np.sqrt(1 / 0.85 - 1), 600)  # achieved about 0.85
    clusters = np.array([f"c{k % 6}" for k in range(600)])
    share = dict.fromkeys((0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95), 0.0)
    share[0.5] = 0.049
    args = (np.full(600, 0.85), z, truth, clusters, np.arange(600) % 3, Tolerances(),
            "scattered", share)
    assert band_calibration(*args)["T1"] == "pass", "fixture: immaterial at 4.9%"
    out = band_calibration(*args, required=[0.5])
    band = next(b for b in out["bands"] if b["lo"] == 0.5)
    assert band["status"] == "sparse" and band["material"] is True
    assert out["T1"] == "inconclusive"


def test_a_signal_block_the_extension_also_drew_stays_signal_only() -> None:
    """S is drawn outside R only (protocol §5), so an extension block can be one of an
    Analysis's signal blocks. Its targets there are signal-selected: they are counted once,
    in S, and never in the accuracy verdict's random blocks; every other Analysis's targets
    in that block are the extension's."""
    from benchmarks.benchmark_completion_calibration_variable_n import without_signal

    table = _targets([{"ai": 0, "block_id": "3/d", "row": 1}, {"ai": 1, "block_id": "3/d"},
                      {"ai": 0, "block_id": "4/e", "row": 2}])
    kept, dropped = without_signal(table, {0: ["3/d"]})
    assert [(int(r["ai"]), str(r["block_id"])) for r in kept] == [(1, "3/d"), (0, "4/e")]
    assert dropped == 1

    # The review's repro: the extension's full-tag fills, which weigh a sparse band
    # (production's share), kept the signal pair's codes. Analysis 0's six fills in its own
    # signal block 3/d, all in the 0.5 band, moved that band's share from 0 to 6% (made it
    # material). They are S's too: the share is of the other 94 fills, the 0.5 band's 0.
    from types import SimpleNamespace

    from benchmarks.benchmark_completion_calibration_variable_n import (
        _production_codes,
        _production_share,
    )

    def run(block_id: str, codes: dict[int, list[int]]) -> SimpleNamespace:
        fills = np.array([(ai, c) for ai, cs in codes.items() for c in cs],
                         dtype=[("analysis_index", np.int64), ("r2_code", np.uint8)])
        return SimpleNamespace(block=SimpleNamespace(block_id=block_id),
                               result=SimpleNamespace(fills=fills))

    runs = [run("3/d", {0: [140] * 6, 1: [254] * 44}), run("4/e", {0: [254] * 50})]
    codes = _production_codes(runs, {0, 1}, {0: ["3/d"]})
    assert sorted(codes.tolist()) == [254] * 94
    assert _production_share(codes)["share"][0.5] == 0.0


# ── The summary: populations, intervals, paired rules (protocol §6-§8) ───────────────────


def _targets(rows: list[dict]) -> np.ndarray:
    """A target table (`TARGET_DTYPE`) of ``rows``, each a dict of the columns it sets over
    a full-N, common, filled class-A target on random blocks under the corrected rule."""
    from benchmarks.benchmark_completion_calibration_variable_n import TARGET_DTYPE

    base = {"rule": "corrected", "scheme": "scattered", "block_set": "R", "klass": "A",
            "ai": 0, "block_id": "1/b0", "row": 0, "z_obs": 0.0, "se_obs": 0.01,
            "n_obs": 10_000.0, "n_ref": 10_000.0, "z_tilde_obs": 0.0, "maf": 0.3,
            "outcome": "filled", "fill_z": 0.0, "fill_se": 0.01, "code": 254,
            "pearson_r": 0.9}
    table = np.zeros(len(rows), dtype=TARGET_DTYPE)
    for k, row in enumerate(rows):
        for key, value in {**base, **row}.items():
            table[key][k] = value
    return table


def _hits(count: int, scheme: str, start: int = 0, **extra: object) -> list[dict]:
    return [{"scheme": scheme, "ai": k % 3, "block_id": f"1/b{k % 5}", "row": start + k,
             "z_obs": 8.0, "z_tilde_obs": 8.0, "fill_z": 8.0, **extra} for k in range(count)]


def _paired(rows: list[dict]) -> list[dict]:
    """``rows`` and each one under the other rule, imputed at Z 0 there: the two rules hold
    out the same targets, as the harness's do."""
    other = {"old": "corrected", "corrected": "old"}
    return [*rows, *({**r, "rule": other[r.get("rule", "corrected")], "fill_z": 0.0}
                     for r in rows)]


def _summarize(table: np.ndarray, draws: int = 0, workers: int = 1) -> dict:
    """`summarize` under the approved tolerances, but for ``draws`` bootstrap draws (only
    1,000 is approved), every band's production share small."""
    from benchmarks._variable_n_holdout import Tolerances
    from benchmarks.benchmark_completion_calibration_variable_n import summarize

    return summarize(table, Tolerances(bootstrap_draws=draws),
                     production={"fills": 1, "share": _SMALL}, controls_identical=True,
                     inputs_approved=True, ineligible=[], seed=595, workers=workers)


def _assert_draws_gather_metric_columns_across_workers(
    table: np.ndarray, once: dict, tmp_path: Path
) -> None:
    """The bootstrap draws gather only the columns their statistics read, never the target
    rows (`TARGET_DTYPE`, 629 bytes each: the review's 944 GB a round at EUR scale), and run
    across the workers in batches, each draw's clusters drawn in order from the one seed:
    over two workers the summary is the one process's, byte for byte."""
    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_holdout import strict_json

    seen = tmp_path / "draw-widths"
    seen.mkdir()
    real_values, real_signal = driver._values, driver.signal_counts

    def note(width: int) -> None:
        with Path(seen, str(os.getpid())).open("a") as f:
            f.write(f"{width}\n")

    def values(c: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        note(c.dtype.itemsize)
        return real_values(c, *args, **kwargs)

    def signal(filled: np.ndarray, fill_z: np.ndarray, z_obs: np.ndarray, tol: Any) -> Any:
        note(z_obs.strides[0])
        return real_signal(filled, fill_z, z_obs, tol)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(driver, "_values", values)
        m.setattr(driver, "signal_counts", signal)
        two = _summarize(table, draws=50, workers=2)
    assert strict_json(two) == strict_json(once), "over workers"
    widths = {int(f.name): {int(w) for w in f.read_text().split()} for f in seen.iterdir()}
    drawn = {pid: w for pid, w in widths.items() if pid != os.getpid()}
    assert drawn, "no draw ran in a worker"
    wide = {pid: sorted(w) for pid, w in drawn.items()
            if max(w) > 9 * np.dtype(np.float64).itemsize}
    assert not wide, f"draws gathered target rows of {driver.TARGET_DTYPE.itemsize} " \
                     f"bytes: {wide}"


def test_t6_counts_each_scheme_s_own_hits_at_full_n_and_never_pools() -> None:
    """395 scattered imputed hits at full N, none contiguous but 30 at a tenth of the
    reference N, 30 among the controls and 30 under the old rule: each of those is reported
    in its own cell, and none of them stands in for the contiguous scheme's missing hits, so
    T6 is inconclusive, not a pass."""
    table = _targets(_paired([
        *_hits(395, "scattered"),
        *_hits(30, "contiguous", n_obs=1_000.0),
        *_hits(30, "contiguous", 100, klass="C"),
        *_hits(30, "contiguous", 200, rule="old"),
    ]))
    out = _summarize(table, draws=20)
    t6 = out["signal"]["T6"]
    assert t6["by_scheme"] == {"scattered": "pass", "contiguous": "inconclusive"}
    assert out["verdict"]["evidence"]["T6"] == "inconclusive"
    cells = out["signal"]["counts"]
    assert cells["corrected/scattered/R/variable_n/full"]["imputed_hits"] == 395
    assert cells["corrected/contiguous/R/variable_n/low"]["imputed_hits"] == 30
    assert cells["corrected/contiguous/R/controls/full"]["imputed_hits"] == 30
    assert cells["old/contiguous/R/variable_n/full"]["imputed_hits"] == 30
    assert cells["corrected/contiguous/R/variable_n/full"]["imputed_hits"] == 0
    assert "full-N" in out["signal"]["population"]


def _calibrated(scheme: str, rule: str, slope: float, n: int = 400) -> list[dict]:
    """``n`` targets scored 1 over 5 blocks and 3 Analyses whose truth is the fill times
    ``slope``, plus noise: a judged band from 0.95 with beta, SE and coverage to measure."""
    rng = np.random.default_rng([595, len(scheme), len(rule)])
    z = rng.normal(0, 3, n)
    truth = slope * z + rng.normal(0, 0.3, n)
    return [{"scheme": scheme, "rule": rule, "ai": k % 3, "block_id": f"1/b{k % 5}",
             "row": k, "fill_z": z[k], "z_obs": truth[k], "z_tilde_obs": truth[k],
             "maf": 0.004 if k % 10 == 0 else 0.3} for k in range(n)]


def test_the_summary_reports_intervals_paired_rules_beta_by_maf_and_effective_n(
    tmp_path: Path,
) -> None:
    """Both schemes and rules over a judged band, with a bootstrap: every T measure of the
    verdict's rows has an interval; each scheme's old-to-corrected difference, on the
    targets both rules filled, is reported with intervals for the T measures; beta is
    reported by MAF bin, outside the verdict's MAF floor too; each band has its effective-N
    ratio. The record is strict JSON."""
    from benchmarks._variable_n_holdout import strict_json

    table = _targets([*_calibrated("scattered", "corrected", 1.0),
                      *_calibrated("contiguous", "corrected", 1.0),
                      *_calibrated("scattered", "old", 0.8),
                      *_calibrated("contiguous", "old", 0.8)])
    out = _summarize(table, draws=50)
    m = out["measures"]["corrected/scattered/variable_n/full"]
    for key in ("error", "median_rho", "slope", "coverage_high", "over_0.95"):
        assert m["intervals"][key]["draws"] == 50, key
        assert m["intervals"][key]["lo"] is not None, key
    assert m["T4"] == "pass" and m["beta"]["slope"] == pytest.approx(1.0, abs=0.05)
    assert out["measures"]["old/scattered/variable_n/full"]["T4"] == "fail"
    diff = out["paired"]["cells"]["R/scattered/variable_n/full"]["accuracy"]
    assert diff["targets"] == 360, "fixture: both rules fill the targets from MAF 0.01"
    assert diff["measures"]["slope"]["difference"] == pytest.approx(0.2, abs=0.05)
    assert diff["intervals"]["slope"]["lo"] > 0
    maf = {b["lo"]: b for b in m["beta_by_maf"]}
    assert maf[0.001]["n"] == 40 and maf[0.05]["n"] == 360
    band = next(b for b in m["bands"] if b["lo"] == 0.95)
    assert band["median_effective_n_ratio"] == pytest.approx(1.0)
    strict_json(out)
    _assert_draws_gather_metric_columns_across_workers(table, out, tmp_path)


def test_the_rules_are_compared_on_the_same_targets_in_the_corrected_stratum() -> None:
    """Two class-A targets observed at N 20,000: under the old rule (reference 40,000) at
    half the reference N, under the corrected one (20,000) at full N. Paired, both sit in
    the corrected full-N cell under both rules, and the move is counted (mid -> full),
    where splitting each rule by its own stratum gave a full-N count differing by 2 for
    the same holdouts. The corrected rule fills one target the old rule's gate refused:
    fill and signal differences are +1 filled, -1 gated and +1 imputed hit. A target held
    out under one rule only is refused."""
    from benchmarks._variable_n_holdout import Tolerances
    from benchmarks.benchmark_completion_calibration_variable_n import (
        _derived,
        paired_rules,
        paired_summary,
    )

    rows = []
    for rule, n_ref in (("old", 40_000.0), ("corrected", 20_000.0)):
        rows += [{"rule": rule, "row": 1, "n_obs": 20_000.0, "n_ref": n_ref, "z_obs": 8.0,
                  "fill_z": 8.0},
                 {"rule": rule, "row": 2, "n_obs": 20_000.0, "n_ref": n_ref, "z_obs": 8.0,
                  "fill_z": 8.0 if rule == "corrected" else np.nan,
                  "outcome": "filled" if rule == "corrected" else "gate",
                  "code": 254 if rule == "corrected" else 255}]
    table = _derived(_targets(rows))
    out = paired_summary(table, Tolerances(), 0, np.random.default_rng(0))
    assert out["moved"] == {"mid->full": 2}
    cell = out["cells"]["R/scattered/variable_n/full"]
    assert cell["targets"] == 2 and out["cells"]["R/scattered/variable_n/mid"]["targets"] == 0
    assert cell["fill"]["filled"] == {"old": 1, "corrected": 2, "difference": 1}
    assert cell["fill"]["gate"] == {"old": 1, "corrected": 0, "difference": -1}
    assert cell["signal"]["imputed_hits"]["difference"] == 1
    assert cell["accuracy"]["targets"] == 1
    with pytest.raises(ValueError, match="different targets"):
        paired_rules(table[[0, 1, 3]])


def test_paired_measures_compare_targets_in_the_same_band_under_both_rules() -> None:
    """The review's repro: two targets swap score bands between the rules (0.9 and 0.65),
    one covered, one not, their betas otherwise alike. Each rule's own bands compared high
    band coverage 1 against 0, a difference of -1 though no target changed. Paired, a
    measure compares only targets in the same band (and gate range) under both rules: the
    swapped two are counted as moved, and no band holds them; a third target, in the 0.9
    band under both, is compared band by band, every measure with its difference."""
    from benchmarks._variable_n_holdout import Tolerances
    from benchmarks.benchmark_completion_calibration_variable_n import _derived, paired_summary

    high, mid = 230, 165  # 0.906 and 0.650
    rows = []
    for rule, (x, y) in (("old", (high, mid)), ("corrected", (mid, high))):
        rows += [{"rule": rule, "row": 1, "code": x, "fill_z": 4.0, "z_obs": 4.0},
                 {"rule": rule, "row": 2, "code": y, "fill_z": 4.0, "z_obs": -4.0},
                 {"rule": rule, "row": 3, "code": high, "fill_z": 4.0, "z_obs": 4.0},
                 # The second review's repro: 0.571 -> 0.630 stays in the 0.5-0.7 band but
                 # crosses T5's 0.6 edge. It was dropped from its band as if moved.
                 {"rule": rule, "row": 4, "code": 145 if rule == "old" else 160,
                  "fill_z": 2.0, "z_obs": 2.0}]
    out = paired_summary(_derived(_targets(rows)), Tolerances(), 0, np.random.default_rng(0))
    accuracy = out["cells"]["R/scattered/variable_n/full"]["accuracy"]
    assert (145 / 254, 160 / 254) == pytest.approx((0.571, 0.630), abs=1e-3), "fixture"
    assert accuracy["targets"] == 4 and accuracy["moved"] == {"0.9->0.5": 1, "0.5->0.9": 1}
    assert accuracy["common"] == 2, "rows 3 and 4 keep their band"
    assert accuracy["measures"]["coverage_high"] == {
        "old": 1.0, "corrected": 1.0, "difference": 0.0}
    band = accuracy["bands"]["0.9"]
    assert band["targets"] == 1
    assert band["coverage"] == {"old": 1.0, "corrected": 1.0, "difference": 0.0}
    assert set(band) >= {"predicted", "achieved", "overstatement", "median_rho", "slope"}
    assert accuracy["bands"]["0.5"]["targets"] == 1
    assert accuracy["bands"]["0.5"]["predicted"]["old"] == pytest.approx(145 / 254)
    assert accuracy["bands"]["0.5"]["predicted"]["corrected"] == pytest.approx(160 / 254)
    # Each gate reads the targets in its own range under both rules: T5's mid part (0.6 to
    # 0.8) holds row 4 under the corrected rule only, so it compares none; T3 (from 0.5)
    # holds all four under both. Row 4's rho is 0.01 x 1 / (0.01 x sqrt(r2)), the others'
    # alike, so the median moves only by the scores.
    assert accuracy["measures"]["coverage_mid"] == {
        "old": None, "corrected": None, "difference": None}
    rho = {rule: float(np.median(np.sqrt(np.array(codes) / 254)))
           for rule, codes in (("old", (high, mid, high, 145)),
                               ("corrected", (mid, high, high, 160)))}
    assert accuracy["measures"]["median_rho"]["old"] == pytest.approx(rho["old"])
    assert accuracy["measures"]["median_rho"]["corrected"] == pytest.approx(rho["corrected"])


def test_a_failure_is_uncertain_only_while_its_interval_reaches_the_threshold() -> None:
    """The old rule's slope of 0.8 fails T4 with an interval well below 0.9: certain. The
    verdict names a failure uncertain only when every scheme's failing interval reaches its
    pass region."""
    table = _targets([*_calibrated("scattered", "corrected", 0.8),
                      *_calibrated("contiguous", "corrected", 0.8),
                      *_calibrated("scattered", "old", 0.8),
                      *_calibrated("contiguous", "old", 0.8)])
    out = _summarize(table, draws=50)
    assert out["verdict"]["verdict"] == "FAIL"
    assert out["measures"]["corrected/scattered/variable_n/full"]["uncertain"]["T4"] is False
    assert "T4" not in out["verdict"]["uncertain"]


def test_controls_are_evidence_only_when_both_classes_were_compared_in_each_scheme() -> None:
    """Identity under both rules is shown only by controls of class B and C compared on
    held-out targets in each scheme: a class or scheme with none is absent evidence
    (None), never True."""
    from benchmarks.benchmark_completion_calibration_variable_n import control_evidence

    both = {"B": 2, "C": 1}
    assert control_evidence({"scattered": both, "contiguous": both}) is True
    assert control_evidence({"scattered": both, "contiguous": {"B": 1, "C": 0}}) is None
    assert control_evidence({"scattered": both}) is None
    assert control_evidence({"scattered": {"C": 3}, "contiguous": both}) is None


def _passing(scheme: str, rule: str, n_high: int = 400, n_mid: int = 200) -> list[dict]:
    """Targets that meet every gate, over 5 blocks and 3 Analyses: ``n_high`` scored 1
    (code 254) whose truth is the fill plus noise of SD 0.3 (achieved about 0.99), and
    ``n_mid`` scored 0.7008 (code 178) achieving about 0.78. SE is the fill's on the
    reference scale (rho 1), so beta's slope is about 1 and coverage high. Analyses 0 and 1
    are class A, whose reference N the correction changed, and Analysis 2 class B: both
    classes of the verdict's pool feed it."""
    rng = np.random.default_rng([595, len(scheme), len(rule)])
    rows = []
    for k in range(n_high + n_mid):
        x = rng.normal(0, 3)
        mid = k >= n_high
        code, r2 = (178, 178 / 254) if mid else (254, 1.0)
        noise = rng.normal(0, 3 * np.sqrt(1 / 0.78 - 1)) if mid else rng.normal(0, 0.3)
        rows.append({"scheme": scheme, "rule": rule, "ai": k % 3, "block_id": f"1/b{k % 5}",
                     "klass": "B" if k % 3 == 2 else "A",
                     "row": k, "code": code, "fill_z": x * np.sqrt(r2), "z_obs": x + noise,
                     "z_tilde_obs": x + noise, "fill_se": 0.01 / np.sqrt(r2)})
    return rows


def _controls(scheme: str, rule: str, n: int = 30) -> list[dict]:
    """``n`` class-C targets (Analysis 3, whose N is constant) scored 1 (code 254) whose
    truth is the fill plus noise of SD 0.3, the same under both rules: an estimable control
    comparison in the verdict's judged 0.95 band. Reported beside the pool, never in it."""
    rng = np.random.default_rng([596, len(scheme)])
    x = rng.normal(0, 3, n)
    truth = x + rng.normal(0, 0.3, n)
    return [{"scheme": scheme, "rule": rule, "ai": 3, "block_id": f"1/b{k % 5}",
             "klass": "C", "row": 20_000 + k, "code": 254, "fill_z": x[k],
             "z_obs": truth[k], "z_tilde_obs": truth[k]} for k in range(n)]


def test_a_pass_needs_every_gate_s_evidence_and_the_approved_draws() -> None:
    """Targets meeting every gate in both schemes, with 1,000 draws: PASS. The same with one
    T5 mid-band target, covered, in place of the 200: T5's mid band holds one target (the
    review's 1/1), short of 200 targets, 5 pairs and 3 Analyses, so it is inconclusive and
    so is the verdict, though the target is perfect; T3, T4 and T5's high band are judged on
    their own populations. With 50 draws, not the approved 1,000, the same gates pass but
    the verdict is never PASS."""
    rows = [r for s in SCHEMES_ for rule in ("corrected", "old")
            for r in (*_passing(s, rule), *_controls(s, rule))]
    out = _summarize(_targets(rows), draws=1000)
    m = out["measures"]["corrected/scattered/variable_n/full"]
    assert m["coverage_mid"]["n"] == 200 and m["gates"]["T5_mid"]["enough"] is True, "fixture"
    for s in SCHEMES_:
        assert all(out["contribution"][s][k]["estimable"] for k in "ABC"), "fixture: A, B, C"
    assert {t: m[t] for t in ("T1", "T2", "T3", "T4", "T5_high", "T5_mid", "T5")} == dict.fromkeys(
        ("T1", "T2", "T3", "T4", "T5_high", "T5_mid", "T5"), "pass")
    assert out["verdict"]["verdict"] == "PASS", out["verdict"]

    fewer = _summarize(_targets(rows), draws=50)
    assert fewer["measures"]["corrected/scattered/variable_n/full"]["T5"] == "pass"
    assert fewer["verdict"]["verdict"] == "INCONCLUSIVE"

    lone = [r for s in SCHEMES_ for rule in ("corrected", "old")
            for r in _passing(s, rule, n_mid=1)]
    out = _summarize(_targets(lone), draws=50)
    m = out["measures"]["corrected/scattered/variable_n/full"]
    assert (m["coverage_mid"]["covered"], m["coverage_mid"]["n"]) == (1, 1)
    gate = m["gates"]["T5_mid"]
    assert (gate["targets"], gate["clusters"], gate["analyses"], gate["enough"]) == (
        1, 1, 1, False)
    assert (m["T5_high"], m["T5_mid"], m["T5"]) == ("pass", "inconclusive", "inconclusive")
    assert out["verdict"]["evidence"]["T5"] == "inconclusive"


def test_a_gate_without_its_interval_does_not_pass() -> None:
    """A gate whose point estimate passes on enough targets still needs its interval: with
    no bootstrap draw it is inconclusive in the verdict's cell, and so is T6."""
    rows = [r for s in SCHEMES_ for rule in ("corrected", "old") for r in _passing(s, rule)]
    m = _summarize(_targets(rows), draws=0)
    cell = m["measures"]["corrected/scattered/variable_n/full"]
    assert cell["gates"]["T3"]["enough"] is True and cell["median_rho"] is not None
    assert cell["T3"] == "inconclusive" and cell["T5_high"] == "inconclusive"
    assert m["signal"]["T6"]["by_scheme"]["scattered"] == "inconclusive"


SCHEMES_ = ("scattered", "contiguous")


def test_no_pass_without_class_a_s_predictions_in_every_scheme() -> None:
    """The review's repro: every gate met by 600 class-B fills per scheme and none of class
    A, whose reference N the correction changed. The pooled A and B measures are unchanged
    (T4 passes on B's targets), but class A fed no judged gate in the verdict's population,
    so the verdict names that requirement unmet and is never PASS; with A's targets in one
    scheme only, the other scheme is still unmet.

    The second review's repro: one class-A fill per scheme scored 25/254 (0.098), in a band
    reported only, beside B's 600. It is a prediction, but it enters no T1 band, T2, or the
    range of T3, T4 or T5, so A still informs no gate: unmet.

    The third review's repro: the same single fill moved into the judged 0.95 band feeds T1,
    T3, T4 and T5's high part, but one target has no correlation or slope of its own: A's
    relationship is not estimable, so still unmet.

    The score review's repro: two A fills in that band, both predicting the wrong sign.
    Any two distinct pairs have a squared correlation of 1, so it shows nothing of A: a
    correlation is evidence only with a residual degree of freedom, three finite targets,
    the floor beta's slope already has (`beta_summary`). Still unmet. Three A fills in that
    band, their z~ not all equal, give A its own achieved r2 there and meet it. Each class
    is also reported in its own cells (protocol §6), A and B apart from the pool."""
    rows = [{**r, "klass": "B"} for s in SCHEMES_ for rule in ("corrected", "old")
            for r in _passing(s, rule)]
    out = _summarize(_targets(rows), draws=20)
    assert out["measures"]["corrected/scattered/variable_n/full"]["T4"] == "pass"
    for s in SCHEMES_:
        assert out["contribution"][s]["A"]["any"] == 0
        assert out["contribution"][s]["B"]["any"] == 600
        assert out["contribution"][s]["B"]["estimable"] is True
    assert "class_a_informative" in out["verdict"]["unmet"]

    lone = [{"scheme": s, "rule": rule, "klass": "A", "ai": 7, "block_id": "1/b9",
             "row": 9_000, "code": code, "fill_z": 2.0, "z_obs": 2.0, "z_tilde_obs": 2.0}
            for s in SCHEMES_ for rule in ("corrected", "old") for code in (25,)]
    out = _summarize(_targets([*rows, *lone]), draws=20)
    for s in SCHEMES_:
        assert out["measures"][f"corrected/{s}/A/full"]["filled"] == 1, "fixture: A filled"
        assert out["contribution"][s]["A"]["any"] == 0
    assert "class_a_informative" in out["verdict"]["unmet"]
    high = [{**r, "code": 254, "fill_z": 2.0} for r in lone]
    out = _summarize(_targets([*rows, *high]), draws=20)
    judged = {g: 1 for g in ("T1", "T3", "T4", "T5_high")}
    for s in SCHEMES_:
        a = out["contribution"][s]["A"]
        assert {g: a[g] for g in judged} == judged and a["T5_mid"] == 0 and a["any"] == 1
        assert a["estimable"] is False
        assert out["measures"][f"corrected/{s}/B/full"]["common"] == 600
    assert "class_a_informative" in out["verdict"]["unmet"]
    reversed_ = [{**r, "row": 9_000 + k, "fill_z": 1.0 + k, "z_obs": -1.0 - k,
                  "z_tilde_obs": -1.0 - k} for r in high for k in range(2)]
    assert np.corrcoef([1.0, 2.0], [-1.0, -2.0])[0, 1] ** 2 == pytest.approx(1.0), (
        "fixture: two pairs correlate perfectly, whatever their sign")
    out = _summarize(_targets([*rows, *reversed_]), draws=20)
    for s in SCHEMES_:
        a = out["contribution"][s]["A"]
        assert a["T1"] == 2 and a["estimable"] is False
    assert "class_a_informative" in out["verdict"]["unmet"]
    several = [{**r, "row": 9_000 + k, "fill_z": 1.0 + k, "z_obs": 1.1 + k,
                "z_tilde_obs": 1.1 + k + 0.1 * (k % 2)} for r in high for k in range(3)]
    out = _summarize(_targets([*rows, *several]), draws=20)
    for s in SCHEMES_:
        a = out["contribution"][s]["A"]
        assert a["T1"] == 3 and a["estimable"] is True
    assert "class_a_informative" not in out["verdict"]["unmet"]

    rows = [{**r, "klass": "A" if r["scheme"] == "scattered" else "B"} for r in rows]
    out = _summarize(_targets(rows), draws=20)
    assert out["contribution"]["scattered"]["A"]["any"] == 600
    assert out["contribution"]["scattered"]["B"]["any"] == 0
    assert "class_a_informative" in out["verdict"]["unmet"]


def test_no_pass_without_class_b_s_judged_predictions_in_every_scheme() -> None:
    """The standards review's repro: 600 judged class-A fills per scheme meet every gate,
    and class B, whose reference N neither rule changed, predicts only at a tenth of its
    reference N or with a score in a band reported only (25/254). Its identity comparisons
    stand (the controls were shown identical), but B fed no judged gate of the verdict's
    full-N population: its requirement is unmet and the verdict never PASS, though every
    pooled gate passes; with 20 draws, not the approved 1,000, the tolerances are the only
    other requirement unmet. With B's own judged fills in the pool (`_passing`'s Analysis
    2) it is met: `test_a_pass_needs_every_gate_s_evidence_and_the_approved_draws`.

    Class C, the constant-N controls, needs the same estimable comparison in each scheme,
    apart from its identity check and outside the pool: its own targets, at least three, in
    a band or range the verdict judges (`informative`). The standards review's repro: one
    matched C fill per scheme, identical under both rules, showed the controls identical
    and the verdict PASS with C's slope and correlation undefined. It is unmet; thirty C
    fills in the judged 0.95 band meet it."""
    controls = [r for s in SCHEMES_ for rule in ("corrected", "old") for r in _controls(s, rule)]
    rows = [{**r, "klass": "A"} for s in SCHEMES_ for rule in ("corrected", "old")
            for r in _passing(s, rule)]
    thin = [{"scheme": s, "rule": rule, "klass": "B", "ai": 8, "block_id": "1/b8",
             "row": 9_100 + k, "fill_z": 1.0 + k, "z_obs": 1.0 + k, "z_tilde_obs": 1.2 + k,
             **extra}
            for s in SCHEMES_ for rule in ("corrected", "old") for k in range(5)
            for extra in ({"n_obs": 1_000.0}, {"code": 25, "row": 9_200 + k})]
    out = _summarize(_targets([*rows, *thin, *controls]), draws=20)
    for s in SCHEMES_:
        assert out["contribution"][s]["C"]["estimable"] is True, "fixture: C estimable"
        assert out["measures"][f"corrected/{s}/B/low"]["filled"] == 5, "fixture: B at N/10"
        assert out["measures"][f"corrected/{s}/B/full"]["filled"] == 5, "fixture: B at 0.098"
        b = out["contribution"][s]["B"]
        assert b["any"] == 0 and b["estimable"] is False
        assert out["contribution"][s]["A"]["estimable"] is True
    assert {t: out["verdict"]["evidence"][t] for t in ("T1", "T2", "T3", "T4", "T5")} == (
        dict.fromkeys(("T1", "T2", "T3", "T4", "T5"), "pass"))
    assert out["verdict"]["controls_identical"] is True
    assert out["verdict"]["unmet"] == ["class_b_informative", "tolerances_approved"]
    assert out["verdict"]["verdict"] == "INCONCLUSIVE"

    lone = [r for r in controls if r["row"] == 20_000]
    out = _summarize(_targets([*rows, *thin, *lone]), draws=20)
    for s in SCHEMES_:
        assert out["measures"][f"corrected/{s}/controls/full"]["filled"] == 1, "fixture"
        c = out["contribution"][s]["C"]
        assert c["T1"] == 1 and c["estimable"] is False
    assert out["verdict"]["unmet"] == [
        "class_b_informative", "class_c_informative", "tolerances_approved"]


def test_an_interval_with_an_undefined_or_nonfinite_draw_is_incomplete() -> None:
    """Every planned draw must give the statistic for its interval to stand: a draw where it
    is undefined (None) or not finite is counted apart, and the interval is incomplete;
    never a narrower interval of the draws left, nor a draw made again."""
    from benchmarks._variable_n_holdout import cluster_intervals

    def stat(picks: np.ndarray) -> dict:
        drawn = set(picks.tolist())
        return {"all": 1.0, "none": None if 0 not in drawn else 1.0,
                "nan": float("nan") if 1 not in drawn else 1.0}

    out = cluster_intervals(stat, ["all", "none", "nan"], 3, 200, np.random.default_rng(0))
    assert out["all"]["complete"] is True and out["all"]["undefined"] == 0
    assert out["none"]["undefined"] > 0 and out["none"]["nonfinite"] == 0
    assert out["nan"]["nonfinite"] > 0 and out["nan"]["undefined"] == 0
    assert out["none"]["complete"] is False and out["nan"]["complete"] is False
    assert out["none"]["draws"] == 200


def test_t6_on_one_cluster_s_hits_is_never_a_pass() -> None:
    """The review's repro: 20 imputed hits, none false, all in one Analysis x block pair
    beside 20 pairs without one. Draws that miss the pair have no imputed hit, so T6's
    false share is undefined there: the interval is incomplete and T6 inconclusive."""
    rows = []
    for s in SCHEMES_:
        rows += _hits(20, s, ai=0, block_id="1/b0")
        rows += [{"scheme": s, "ai": k % 4, "block_id": f"1/c{k % 5}", "row": 100 + k}
                 for k in range(200)]
    out = _summarize(_targets(_paired(rows)), draws=50)
    t6 = out["signal"]["T6"]
    assert t6["counts"]["scattered"]["imputed_hits"] == 20, "fixture: T6's count is met"
    assert t6["false_share_intervals"]["scattered"]["undefined"] > 0
    assert t6["by_scheme"] == dict.fromkeys(SCHEMES_, "inconclusive")


def _control_run(held: dict[int, list[int]], fills: dict[int, list[int]],
                 r: dict[int, float | None]) -> object:
    """A stand-in `BlockRun` of one block: each Analysis's hidden rows, its fill rows and
    its r, as production's result gives them."""
    from types import SimpleNamespace

    from opengwasdb.completion.block import PREPARED_FILL_DTYPE

    table = np.zeros(sum(len(v) for v in fills.values()),
                     dtype=[("analysis_index", np.int32), *PREPARED_FILL_DTYPE.descr])
    k = 0
    for ai, rows in fills.items():
        for row in rows:
            table[k]["analysis_index"], table[k]["local_index"], table[k]["r2_code"] = ai, row, 200
            k += 1
    quality = [SimpleNamespace(analysis_index=ai, pearson_r=v) for ai, v in r.items()]
    return SimpleNamespace(
        block=SimpleNamespace(block_id="1/b"), scheme="scattered",
        held=[SimpleNamespace(analysis_index=ai, rows=np.array(v)) for ai, v in held.items()],
        result=SimpleNamespace(quality_rows=quality, fills=table))


def test_controls_are_compared_only_where_they_predicted_a_hidden_target_with_r() -> None:
    """A control pair is evidence of identity only if, under both rules, it has a defined
    r and a fill at a hidden target. The review's repros, each identical under both rules
    and none counted: B with no fills and r 0.2 (gated), C with no r, B with nothing
    hidden, C filled only where nothing was hidden. Then B and C each with a fill at a
    hidden target and r 0.9: counted, one each. A fill at a hidden target beside no r is no
    outcome production gives; it compares nothing either."""
    from benchmarks.benchmark_completion_calibration_variable_n import control_mismatches

    controls = {1: "B", 2: "C", 3: "B", 4: "C"}
    empty = _control_run({1: [5], 2: [5], 4: [5]}, {4: [7]},
                         {1: 0.2, 2: None, 3: 0.9, 4: 0.9})
    assert control_mismatches([empty], [empty], controls) == ([], {"B": 0, "C": 0})
    filled = _control_run({1: [5], 2: [5, 6]}, {1: [5, 8], 2: [6]},
                          {1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9})
    assert control_mismatches([filled], [filled], controls) == ([], {"B": 1, "C": 1})
    unscored = _control_run({1: [5]}, {1: [5]}, {1: None, 2: 0.9, 3: 0.9, 4: 0.9})
    assert control_mismatches([unscored], [unscored], controls) == ([], {"B": 0, "C": 0})


# ── The plan: selection and the evaluation gate (protocol §5, §10) ───────────────────────


def test_analyses_fall_into_classes_by_scope_and_largest_n() -> None:
    """A: keeps per-variant N and its largest differs from its sample_size; B: keeps N and
    its largest equals it; C: keeps none."""
    from benchmarks._variable_n_plan import analysis_classes

    rows = [("a1", "variant_level", 99_432.0, 29_612.0), ("a2", "variant_level", 19_133.0,
            19_500.0), ("b", "variant_level", 99_432.0, 99_432.0), ("c", "analysis_level",
            5_000.0, None)]
    got = analysis_classes(rows)
    assert got == {"A": [("a1", 29_612 / 99_432), ("a2", 19_500 / 19_133)],
                   "B": [("b", 1.0)], "C": [("c", 1.0)]}


def test_selection_fills_each_stratum_carries_a_shortfall_on_and_adds_forced_analyses() -> None:
    """A wants 3, 3, 1 and 1 from the ratio strata [0, 0.5), [0.5, 0.95), [0.95, 1) and
    (1, inf), which hold 1, 5, 0 and 2: the first gives its one and carries 2 on, the
    second gives all 5, the third none and carries 1 on, the last its 2: eight in all. A
    forced Analysis is drawn first, beside the allocation (protocol §5: "GCST90239668
    (forced) + 5"). The same seed draws the same Analyses."""
    from benchmarks._variable_n_plan import select_class

    def rng() -> np.random.Generator:
        return np.random.default_rng([595, 0, 1])

    population = [("s0", 0.3), *[(f"s1-{i}", 0.7) for i in range(5)], ("s3a", 1.2), ("s3b", 1.5)]
    first = select_class(population, [3, 3, 1, 1], forced=set(), rng=rng())
    assert sorted(first["selected"]) == sorted(
        ["s0", *[f"s1-{i}" for i in range(5)], "s3a", "s3b"])
    assert first["shortfall"] == 0
    small = select_class(population, [1, 1, 0, 0], forced={"s1-4"}, rng=rng())
    assert "s1-4" in small["selected"] and len(small["selected"]) == 3
    assert small == select_class(population, [1, 1, 0, 0], forced={"s1-4"}, rng=rng())
    with pytest.raises(ValueError, match="forced"):
        select_class(population, [1, 1, 0, 0], forced={"absent"}, rng=rng())


def test_the_protocol_pins_the_approved_selection_and_model() -> None:
    """The real evaluation's protocol (`PROTOCOL_595`): seed 595, 50 eligible rows, 40
    random and 40 extension blocks, 5 signal blocks; EUR at the Pan-UKB cap of 200 without
    its 15 study-count Analyses; AFR forcing GCST90239668 into A and GCST90239674 into B;
    the thresh and gate unchanged; and the protocol document by its recorded hash. The
    harness names EUR's exclusions not imputed, each with its reason, as the production
    completion names them; the other Stores name none."""
    from benchmarks._variable_n_plan import PROTOCOL_595
    from benchmarks.benchmark_completion_calibration_variable_n import _store_input

    p = PROTOCOL_595
    assert (p.seed, p.min_eligible, p.random_blocks, p.extension_blocks, p.signal_blocks) == (
        595, 50, 40, 40, 5)
    assert p.document_sha256.startswith("9f813c6518f4752b")
    eur, eas, afr = p.stores["EUR"], p.stores["EAS"], p.stores["AFR"]
    assert (eur.max_components, eas.max_components, afr.max_components) == (200, None, None)
    assert len(eur.exclude) == 15 and "GCST011071" in eur.exclude
    assert "GCST011086" in eur.exclude and "GCST011079" not in eur.exclude
    assert dict(afr.forced) == {"A": ("GCST90239668",), "B": ("GCST90239674",)}
    assert dict(eur.allocation) == {"A": (3, 3, 1, 1), "B": 6, "C": 6}
    assert dict(eas.allocation) == {"A": "all", "B": 5, "C": 6}
    assert dict(afr.allocation) == {"A": (2, 1, 0, 2), "B": 3, "C": 6}
    assert {(s.min_cor, s.thresh) for s in p.stores.values()} == {(0.7, 0.9)}
    assert p.tolerances.approval["approved"] and p.tolerances.bootstrap_draws == 1000
    assert p.store_hours == 3.0, "protocol §10: 3 h per Store, then a partial record"
    r = p.regression
    assert r is not None and (r.lost_cells, r.lost_blocks, r.undefined_blocks) == (19_783, 18, 3)
    assert (r.control_blocks, r.probe_dumps) == (3, 21)
    assert sorted(r.reference_ns) == [29_612.0, 99_432.0] and sorted(r.scales) == [1, 3, 10]
    paths = {"root": "r", "ld_dir": "l", "byte_genome": "g"}
    named = _store_input("EUR", paths, eur).not_imputed
    assert sorted(named) == sorted(eur.exclude) and all("studies" in v for v in named.values())
    assert _store_input("AFR", paths, afr).not_imputed == {}


def test_signal_blocks_are_the_strongest_outside_the_random_set_ties_by_position() -> None:
    """Walked by descending peak |z| outside R; equal peaks go in genome order (chromosome
    rank, then start), not in the order of their ids: chromosome 2 before 10, and a block
    starting at 900 before one at 1,000, though "10/" and "1/1000" sort first as text."""
    from benchmarks._variable_n_plan import signal_blocks

    peaks = {"1/a": 9.0, "1/b": 12.0, "2/c": 3.0, "2/d": 12.0, "3/e": 7.0}
    position = {b: (int(b[0]), k) for k, b in enumerate(sorted(peaks))}
    assert signal_blocks(peaks, position, exclude={"2/d"}, k=3) == ["1/b", "1/a", "3/e"]
    tied = {"10/0-5": 8.0, "2/0-5": 8.0, "1/1000-1100": 8.0, "1/900-1000": 8.0}
    order = {"1/900-1000": (0, 900), "1/1000-1100": (0, 1000), "2/0-5": (1, 0),
             "10/0-5": (9, 0)}
    assert signal_blocks(tied, order, exclude=set(), k=3) == [
        "1/900-1000", "1/1000-1100", "2/0-5"]


def test_a_draw_leaves_out_an_unusable_sample_size_and_refuses_too_few_blocks() -> None:
    """The population needs a usable sample_size (protocol §5): zero, negative or not finite
    is left out with its reason, never divided by. R is the protocol's 40 blocks or none: a
    Store with fewer autosomal blocks has no plan (the review's repro drew one block).

    The reviews' repros: a blank sample_size, which production completes without a
    reference N, crashed the census (`float("")`) before it could be left out; the census
    now reads it by production's own rule (`sample_size_reference_n`), as no usable N.
    And the Analyses are drawn from one stream, ``default_rng([595, 0, store_no])``, class
    by class in order (protocol §5), not a stream per class: B's three of ten are the
    stream's first draw (A draws none), C's one its next."""
    import dataclasses
    from types import SimpleNamespace

    from benchmarks._variable_n_plan import (
        PROTOCOL_595,
        Census,
        PlanRefused,
        StoreProtocol,
        draw_selection,
    )
    from benchmarks.benchmark_completion_calibration_variable_n import census as census_of
    from opengwasdb.model.analyses import Analysis

    analyses = [Analysis("blank", sample_size_scope="variant_level", sample_size=""),
                Analysis("b", sample_size_scope="variant_level", sample_size="10"),
                Analysis("c", sample_size_scope="analysis_level", sample_size="10")]
    reference = ReferenceSampleSizes({1: 10.0, 2: 10.0}, {0: "blank ('')"})
    blocks = [f"1/{k:03d}" for k in range(80)]
    harness = SimpleNamespace(
        analyses=analyses, plans={"corrected": SimpleNamespace(reference_n=reference)},
        block_ids=lambda: blocks, position=lambda b: (1, blocks.index(b)),
        observed_peaks=lambda ids, bl: {a: {} for a in ids}, workers=1,
        blocks=SimpleNamespace(prepare=lambda ids, workers: None))
    found = census_of(harness)
    assert found.analyses[0] == ("blank", "variant_level", None, None, True)
    drawn = draw_selection(found, StoreProtocol("EUR", None, {"A": 1, "B": 1, "C": 1}),
                           PROTOCOL_595, 1)
    assert drawn["excluded"] == {"blank": "no usable sample_size"}
    assert drawn["analyses"] == {"A": [], "B": ["b"], "C": ["c"]}

    many = [(f"b{k}", "variant_level", 10.0, 10.0, True) for k in range(10)]
    many += [(f"c{k}", "analysis_level", 10.0, None, True) for k in range(4)]
    split = draw_selection(Census(many, blocks, {b: (1, k) for k, b in enumerate(blocks)},
                                  lambda ids, bl: {a: {} for a in ids}),
                           StoreProtocol("EUR", None, {"A": (1, 1, 1, 1), "B": 3, "C": 1}),
                           PROTOCOL_595, 2)
    stream = np.random.default_rng([595, 0, 2])
    want_b = sorted(stream.choice(sorted(f"b{k}" for k in range(10)), 3, replace=False))
    want_c = sorted(stream.choice(sorted(f"c{k}" for k in range(4)), 1, replace=False))
    assert split["analyses"] == {"A": [], "B": want_b, "C": want_c}

    rows = [("a0", "variant_level", 0.0, 10.0, True), ("a1", "variant_level", float("nan"),
            10.0, True), ("a2", "variant_level", -5.0, 10.0, True),
            ("b", "variant_level", 10.0, 10.0, True), ("c", "analysis_level", 10.0, None, True)]
    blocks = [f"1/{k:03d}" for k in range(50)]
    census = Census(rows, blocks, {b: (1, k) for k, b in enumerate(blocks)},
                    lambda ids, bl: {a: {} for a in ids})
    rule = StoreProtocol("EUR", None, {"A": 1, "B": 1, "C": 1})
    drawn = draw_selection(census, rule, PROTOCOL_595, 1)
    assert drawn["excluded"] == dict.fromkeys(("a0", "a1", "a2"), "no usable sample_size")
    assert drawn["population"] == {"A": 0, "B": 1, "C": 1}
    assert len(drawn["blocks"]["R"]) == 40
    short = dataclasses.replace(census, blocks=blocks[:39])
    with pytest.raises(PlanRefused, match="random blocks"):
        draw_selection(short, rule, PROTOCOL_595, 1)


def _fixture_protocol(document: Path) -> object:
    """A protocol for the synthetic fixtures: one EUR Store, uncapped, two Analyses
    excluded, one forced into A; the gates the real one has."""
    from benchmarks._variable_n_plan import Protocol, StoreProtocol
    from opengwasdb.model.digests import compute_file_sha256

    return Protocol(
        name="synthetic", document_sha256=compute_file_sha256(document), seed=595,
        min_eligible=4, random_blocks=2, extension_blocks=2, signal_blocks=1,
        stores={"EUR": StoreProtocol("EUR", None, {"A": (0, 0, 0, 0), "B": 1, "C": 1},
                                     forced={"A": ("lown",)}, exclude=frozenset({"x1", "x2"}))},
    )


def _fake_plan(tmp_path: Path) -> tuple[dict, object]:
    """A complete plan of one fake EUR Store, whose inputs are files on disk."""
    from benchmarks._variable_n_plan import input_digests

    root = tmp_path / "store.opengwasdb"
    root.mkdir(exist_ok=True)
    (root / "manifest.json").write_text('{"store_id": "x"}')
    (root / "analyses.tsv").write_text("analysis_id\nlown\n")
    (tmp_path / "genome.bytes").write_bytes(b"ACGT")
    (tmp_path / "protocol.md").write_text("synthetic protocol\n")
    protocol = _fixture_protocol(tmp_path / "protocol.md")
    plan = {
        "protocol": {"name": "synthetic", "document_sha256": protocol.document_sha256},
        "seed": 595, "min_eligible": 4, "engine_rev": "abc",
        "stores": [{
            "label": "EUR", "root": str(root), "ld_dir": str(tmp_path), "ancestry": "EUR",
            "byte_genome": str(tmp_path / "genome.bytes"), "max_components": None,
            "min_cor": 0.7, "thresh": 0.9, "approved": True,
            "inputs": input_digests(root, tmp_path / "genome.bytes"),
            "panel_digest": "p", "floors": {"source": "recorded", "values": []},
            "largest": {"source": "derived", "values": []},
            "exclude": ["x1", "x2"],
            "forced": {"A": ["lown"]},
            "excluded": {"x1": "excluded by the protocol", "gone": "not completed"},
            "analyses": {"A": ["lown"], "B": ["even"], "C": ["flat"]},
            "frozen": {a: {"class": k} for k, a in (("A", "lown"), ("B", "even"),
                                                    ("C", "flat"))},
            "shortfall": {"A": 0, "B": 0, "C": 0}, "population": {"A": 1, "B": 1, "C": 1},
            "blocks": {"R": ["1/b", "2/c"], "E": ["3/d"], "S": {"lown": ["3/d"]}},
        }],
    }
    return plan, protocol


def _write(path: Path, plan: dict) -> str:
    import hashlib
    import json

    path.write_text(json.dumps(plan))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tampered(plan: dict, change: Callable[[dict, dict], object]) -> dict:
    import copy

    out = copy.deepcopy(plan)
    change(out, out["stores"][0])
    return out


#: Each way a plan is not the approved one, and the word its refusal names. Signal blocks
#: may be extension blocks (S is drawn outside R only; evaluation counts a pair once).
_REFUSED = {
    "unapproved": (lambda p, s: s.update(approved=False), "approved"),
    "incomplete": (lambda p, s: s.pop("frozen"), "frozen"),
    "no-blocks-E": (lambda p, s: s["blocks"].pop("E"), "blocks"),
    "no-release-digest": (lambda p, s: s["inputs"].pop("release"), "release"),
    "other-protocol": (lambda p, s: p["protocol"].update(document_sha256="0" * 64),
                       "protocol"),
    "other-seed": (lambda p, s: p.update(seed=1), "seed"),
    "other-engine": (lambda p, s: p.update(engine_rev="def"), "revision"),
    "other-cap": (lambda p, s: s.update(max_components=500), "max_components"),
    "other-gate": (lambda p, s: s.update(min_cor=0.6), "min_cor"),
    "no-ancestry": (lambda p, s: p.update(stores=[]), "ancestry"),
    "ancestry-twice": (lambda p, s: p["stores"].append(dict(s)), "ancestry"),
    "unknown-store": (lambda p, s: s.update(label="SAS"), "ancestry"),
    "exclusions-dropped": (lambda p, s: s.update(exclude=["x1"]), "exclude"),
    "excluded-selected": (lambda p, s: s["analyses"]["C"].append("x1"), "excluded"),
    "unfit-selected": (lambda p, s: s["analyses"]["C"].append("gone"), "excluded"),
    "forced-missing": (lambda p, s: s["analyses"].update(A=["other"]), "forced"),
    "no-class-B": (lambda p, s: s["analyses"].update(B=[]), "class B"),
    "no-class-C": (lambda p, s: s["analyses"].update(C=[]), "class C"),
    "in-two-classes": (lambda p, s: s["analyses"].update(C=["flat", "even"]), "twice"),
    "unfrozen-analysis": (lambda p, s: s["frozen"].pop("even"), "frozen"),
    "frozen-other-class": (lambda p, s: s["frozen"]["even"].update({"class": "C"}),
                           "frozen"),
    "signal-not-A": (lambda p, s: s["blocks"].update(S={}), "signal"),
    "signal-in-R": (lambda p, s: s["blocks"]["S"].update(lown=["1/b"]), "in R"),
    "R-in-E": (lambda p, s: s["blocks"].update(E=["1/b"]), "both R and E"),
    "R-repeated": (lambda p, s: s["blocks"].update(R=["1/b", "1/b"]), "repeat"),
    "S-repeated": (lambda p, s: s["blocks"]["S"].update(lown=["3/d", "3/d"]), "repeat"),
    "R-over-count": (lambda p, s: s["blocks"].update(R=["1/b", "2/c", "4/e"]), "over"),
    "X-block": (lambda p, s: s["blocks"].update(R=["1/b", "X/x"]), "autosomes"),
    "R-short": (lambda p, s: s["blocks"].update(R=["1/b"]), "random blocks"),
}


@pytest.mark.parametrize("case", sorted(_REFUSED))
def test_evaluation_refuses_a_plan_that_is_not_the_approved_one(tmp_path: Path, case: str) -> None:
    """The plan is read under its recorded sha256 and must be complete and agree with the
    protocol: every ancestry once, its document, seed, model, exclusions, forced and control
    Analyses, classes disjoint, frozen metadata of each Analysis's own class, unique
    autosomal blocks with R, E and each S apart as drawn, and the engine revision. Each
    departure stops evaluation, by name."""
    from benchmarks._variable_n_plan import PlanRefused, load_plan

    plan, protocol = _fake_plan(tmp_path)
    path = tmp_path / "plan.json"
    assert load_plan(path, _write(path, plan), protocol, "abc")["stores"][0]["label"] == "EUR"
    change, word = _REFUSED[case]
    digest = _write(path, _tampered(plan, change))
    with pytest.raises(PlanRefused, match=word):
        load_plan(path, digest, protocol, "abc")


def test_evaluation_refuses_a_plan_without_its_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No hash, a wrong one, or a blank running revision stops evaluation. The plan file is
    read once: the bytes hashed are the bytes parsed."""
    import json

    from benchmarks._variable_n_plan import PlanRefused, load_plan

    plan, protocol = _fake_plan(tmp_path)
    path = tmp_path / "plan.json"
    digest = _write(path, plan)
    for given, word in ((None, "sha256"), ("0" * 64, "sha256")):
        with pytest.raises(PlanRefused, match=word):
            load_plan(path, given, protocol, "abc")
    with pytest.raises(PlanRefused, match="revision"):
        load_plan(path, digest, protocol, "")
    with pytest.raises(PlanRefused, match="uncommitted"):
        load_plan(path, digest, protocol, "abc-dirty")
    # Swap the file for an unapproved plan the moment it has been read: a second read, by
    # any route, would see it.
    real = Path.read_bytes
    swapped = json.dumps(_tampered(plan, lambda p, s: s.update(approved=False)))

    def read_then_swap(self: Path) -> bytes:
        raw = real(self)
        if self == path:
            self.write_text(swapped)
        return raw

    monkeypatch.setattr(Path, "read_bytes", read_then_swap)
    assert load_plan(path, digest, protocol, "abc")["stores"][0]["approved"] is True


# ── End to end, on the synthetic weighted study ──────────────────────────────────────────


def _study(tmp: Path, genome: Path, *, control_b: bool = False) -> tuple[Path, Path]:
    """The weighted study of `tests/test_dense_sample_size.py`, Observed-Only, with `lown`'s
    sample_size recorded at 40,000 against its largest stored N of 10,000 (class A, as
    GCST90239668 is) and `flat` keeping no N (class C), and its two-cluster panel. With
    ``control_b``, `even` too, after them: `lown`'s rows at its own largest N (class B)."""
    from tests.cpra_stores import set_analyses_cells
    from tests.test_dense_sample_size import (
        _CLUSTER_A,
        _CLUSTER_B_TAGS,
        _REFERENCE_N,
        _two_cluster_panel,
        _weighted_study,
        build_study,
        write_study,
    )

    tmp.mkdir(parents=True)
    manifest = _weighted_study(tmp)
    if control_b:
        rows = [*_CLUSTER_A, *_CLUSTER_B_TAGS]
        varying = [(pos, alt, ref, 0.02, 0.01 * np.sqrt(_REFERENCE_N / n), str(n))
                   for pos, alt, ref, n in rows]
        flat = [(pos, alt, ref, 0.02, 0.01, "10000") for pos, alt, ref, _ in rows]
        manifest = write_study(tmp, {"lown": varying, "flat": flat, "even": varying},
                               opt_out={})
    source = build_study(tmp, genome, manifest)
    set_analyses_cells(source, "sample_size", "40000", only="lown")
    return source, _two_cluster_panel(tmp / "panel")


def test_a_block_or_analysis_production_did_not_complete_stops_the_run(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing production failed to complete drops out of a denominator quietly:
    - run_block's None (the block did not load) stops the run;
    - so does its empty result (the eigensystem did not load);
    - so does an Analysis the reader never offered, which has no completion row.
    A fit returning none is the Analysis's whose read it followed: production reads `lown`
    then fits it, then `flat`; with the second fit returning none, `flat`'s alone is, and
    each of its hidden targets is `fit_none`. A pair left with fewer tags than the fit
    needs once masked is counted with its reason, and nothing of it is hidden. An
    Analysis the protocol names is left out as production leaves it (`impute_set`): no
    scoring plan, so not completed in the census; a name the source does not hold is
    refused, as production refuses it."""
    import dataclasses

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from opengwasdb.completion.checkpoint import BlockCompletionResult
    from opengwasdb.completion.not_imputed import NotImputedError

    source, panel = _study(tmp_path / "study", genome)
    store = driver.StoreInput("EUR", source, panel, "EUR", genome, None)
    real_loaded, real_reader = driver._complete_loaded_block, driver._observed_reader
    with driver.open_harness(store) as harness:
        harness.min_eligible = 4
        blocks = harness.block_ids()

        def attempt() -> list:
            return list(harness.complete(["lown", "flat"], blocks, "corrected", "scattered"))

        with monkeypatch.context() as unloaded:
            unloaded.setattr(driver, "_capped_eigensystem", lambda *a: 1 / 0)
            with pytest.raises(ValueError, match="eigensystem did not load"):
                attempt()
        monkeypatch.setattr(driver, "_complete_loaded_block",
                            lambda *a, **k: BlockCompletionResult(blocks[0], []))
        with pytest.raises(ValueError, match="no completion row"):
            attempt()
        monkeypatch.setattr(driver, "_complete_loaded_block", real_loaded)
        monkeypatch.setattr(driver, "_observed_reader", lambda *task: (
            lambda block, alids: ([0], real_reader(*task)(block, alids)[1])))
        with pytest.raises(ValueError, match="no completion row"):
            attempt()
        monkeypatch.setattr(driver, "_observed_reader", real_reader)
        calls: list[int] = []
        real_fit = driver.impute.elastic_net_impute

        def second_none(*args: object, **kwargs: object) -> object:
            calls.append(1)
            return None if len(calls) == 2 else real_fit(*args, **kwargs)

        monkeypatch.setattr(driver.impute, "elastic_net_impute", second_none)
        (watched,) = attempt()
        assert len(calls) == 2, "fixture: one fit per Analysis"
        flat = harness.analysis_index("flat")
        assert watched.fit_none == {flat}
        classes = {harness.analysis_index("lown"): "A", flat: "C"}
        outcomes = driver.target_rows(watched, classes, "R", 0.7)
        assert set(outcomes["outcome"][outcomes["ai"] == flat]) == {"fit_none"}
        assert "fit_none" not in set(outcomes["outcome"][outcomes["ai"] != flat])
        monkeypatch.setattr(driver.impute, "elastic_net_impute", real_fit)
        monkeypatch.setattr(driver, "min_observed_points", lambda: 100)
        (run,) = attempt()
    assert run.held == []
    assert sorted((ai, reason) for ai, _, reason in run.ineligible) == [
        (0, "tags after masking"), (1, "tags after masking")]
    named = dataclasses.replace(store, not_imputed={"flat": "counts studies"})
    with driver.open_harness(named) as harness:
        flat = harness.analysis_index("flat")
        assert flat not in harness.plans["corrected"].reference_n
        rows = {row[0]: row for row in driver.census(harness).analyses}
        assert rows["flat"][4] is False and rows["lown"][4] is True
    with pytest.raises(NotImputedError, match="absent"):
        with driver.open_harness(dataclasses.replace(store, not_imputed={"absent": "x"})):
            pass


def _completion_reader_peaks(
    harness: Any, ids: Sequence[str], blocks: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Each Analysis's peak |z| by block, read as the signal stratum first read it: one
    process, through the completion's reader (`make_reader`, every plane)."""
    from opengwasdb.layouts.dense.complete import _BlockTask, _make_reader

    index = {a: harness.analysis_index(a) for a in ids}
    peaks: dict[str, dict[str, float]] = {a: {} for a in ids}
    for block_id in blocks:
        chromosome, ceded = harness._chromosome(block_id.split("/", 1)[0])
        block = chromosome[block_id]
        task = _BlockTask(
            tsv_path=block.tsv_path, source_path=harness.dense, min_cor=harness.store.min_cor,
            thresh=harness.store.thresh, checkpoint_path=Path("/nonexistent"), placement=None,
            ceded=ceded.get(block_id, frozenset()),
            scoring=harness.plans["corrected"].block(block_id, list(index.values())),
            max_components=harness.store.max_components, panel=harness.bound.opened,
        )
        _, read = _make_reader(task)(block, block.alids)
        for analysis_id, ai in index.items():
            z = read(ai)[0]
            if np.isfinite(z).any():
                peaks[analysis_id][block_id] = float(np.nanmax(np.abs(z)))
    return peaks


def _assert_peaks_split_and_read_z_alone(
    store: Any, rule: Any, protocol: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On ``store`` with its panel given a second block (`_CROSSOVER_BLOCK`'s), the signal
    stratum's peaks, and the plan drawn from them, are the one-process completion reader's,
    at one worker and split across two; neither reads through the completion's reader,
    which decodes every plane, and two workers both take blocks. Their lookups are read by
    source band: a `z` chunk the blocks share is fetched once."""
    import dataclasses
    import functools
    import shutil

    import tests.supervised_jobs as jobs
    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from tests.test_cpra_completion import _write_panel_block

    panel = Path(shutil.copytree(store.ld_dir, tmp_path / "two-block-panel"))
    _write_panel_block(panel, "100022-100027", [
        (f"1:{p}:{r}:{a}", p, a, 0.4, "") for p, a, r in _CROSSOVER_BLOCK])
    pids = tmp_path / "peak-workers"
    pids.mkdir()
    jobs.REAL["matched_rows"] = driver._matched_rows

    def every_plane(*args: object) -> None:
        raise AssertionError("the peaks were read through the fits' reader")

    with driver.open_harness(dataclasses.replace(store, ld_dir=panel)) as harness:
        ids = sorted(harness._index)
        blocks = harness.block_ids()
        reference = _completion_reader_peaks(harness, ids, blocks)
        assert len(blocks) == 2 and sum(map(len, reference.values())) >= 2, "fixture: peaks"
        drawn = driver.make_plan_store(harness, rule, protocol, 1)
        with monkeypatch.context() as patched:
            patched.setattr(driver, "_read_observed", every_plane)
            for workers in (1, 2):
                if workers == 2:
                    patched.setattr(driver, "_matched_rows", functools.partial(
                        jobs.split_across_workers, str(pids), "matched_rows"))
                harness.workers = workers
                assert harness.observed_peaks(ids, blocks) == reference, workers
                assert driver.make_plan_store(harness, rule, protocol, 1) == drawn, workers
    split = {int(p.name) for p in pids.iterdir()}
    assert len(split) >= 2 and os.getpid() not in split, split
    # The review's finding: each block read its own z, so a chunk two observed blocks share
    # was fetched once a block. Read by source band, it is fetched once.
    halves = _split_panel(store.ld_dir, tmp_path / "split-panel")
    with driver.open_harness(dataclasses.replace(store, ld_dir=halves)) as harness:
        blocks = harness.block_ids()
        reference = _completion_reader_peaks(harness, ids, blocks)
        assert len(blocks) == 2 and all(len(set(p)) == 2 for p in reference.values()), (
            "fixture: every Analysis observed in both blocks")
        with pytest.MonkeyPatch.context() as counted, chunk_reads(counted, ("z",)) as reads:
            assert harness.observed_peaks(ids, blocks) == reference
        assert reads["z"], "fixture: the peaks read z"
        assert duplicate_chunk_keys(reads) == {}, reads


def _split_panel(panel: Path, dest: Path) -> Path:
    """``panel``'s one block of chromosome 1 cut into two at its 100,010 bp, each half its
    own block with its own eigensystem: two blocks whose rows share the grid's chunks."""
    from tests.test_cpra_completion import _write_panel_block

    (table,) = (panel / "EUR" / "1").glob("*.tsv")
    header, *lines = table.read_text(encoding="utf-8").splitlines()
    rows = [dict(zip(header.split("\t"), line.split("\t"), strict=True)) for line in lines]
    for name, part in (("100001-100010", [r for r in rows if int(r["BP"]) <= 100_010]),
                       ("100011-100021", [r for r in rows if int(r["BP"]) > 100_010])):
        _write_panel_block(dest, name, [(r["SNP"], int(r["BP"]), r["EA"], float(r["EAF"]),
                                         r.get("REF", "")) for r in part])
    return dest


def _assert_chromosomes_prepared_in_workers(store: Any, tmp_path: Path) -> None:
    """The panel's chromosomes are prepared across the workers, not in the parent (the
    review: EUR's 1,459 tables parsed serially before any pool), and merged in panel order:
    each block, its rows and what it cedes to the next are the one process's."""
    import dataclasses
    import functools

    import tests.supervised_jobs as jobs
    from benchmarks import benchmark_completion_calibration_variable_n as driver

    halves = _split_panel(store.ld_dir, tmp_path / "prepared-panel")
    pids = tmp_path / "chromosome-workers"
    pids.mkdir()

    def prepared(workers: int) -> list[tuple[str, list[tuple[str, list]], list]]:
        with driver.open_harness(dataclasses.replace(store, ld_dir=halves),
                                 workers=workers) as harness:
            driver.census(harness)
            return [(chrom, [(b, block.alids) for b, block in blocks.items()],
                     sorted((b, sorted(c)) for b, c in ceded.items()))
                    for chrom, (blocks, ceded) in harness.blocks._chromosomes.items()]

    alone = prepared(1)
    assert alone and len(alone[0][1]) == 2, "fixture: a chromosome of two blocks"
    jobs.REAL["prepared_chromosome"] = driver._prepared_chromosome
    with pytest.MonkeyPatch.context() as m:
        m.setattr(driver, "_prepared_chromosome", functools.partial(
            jobs.record_pid, str(pids), "prepared_chromosome"))
        assert prepared(2) == alone
    seen = {int(p.name) for p in pids.iterdir()}
    assert seen and os.getpid() not in seen, f"prepared in the parent: {seen}"
    _assert_contracts_checked_in_workers(store, tmp_path)


def _assert_panel_hashed_once_across_commands(
    store: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each command opens the harness, and with it the panel's gate. Kept in
    ``panel_digests``, the panel's verified digest is reused: the first command hashes every
    input, the next none, with the same digest. A file rewritten since, its bytes the same,
    refuses the panel, naming it, and nothing is hashed or reused; once its record is
    removed, the panel is verified afresh. The final review: each command rehashed the EUR
    panel, 843 GB and about 206 s a command."""
    import dataclasses

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from opengwasdb.completion import ld_panel

    panel = Path(shutil.copytree(store.ld_dir, tmp_path / "hashed-once-panel"))
    hashed: list[Path] = []
    real = ld_panel._sha256

    def counted(path: Path) -> str:
        hashed.append(path)
        return real(path)

    monkeypatch.setattr(ld_panel, "_sha256", counted)

    def command(digests: Path | None) -> tuple[str, int]:
        hashed.clear()
        at = dataclasses.replace(store, ld_dir=panel, panel_digests=digests)
        with driver.open_harness(at) as harness:
            return harness.bound.opened.digest, len(hashed)

    digest, every = command(None)
    assert every > 1 and command(None) == (digest, every), "fixture: unkept, each hashes all"
    kept = tmp_path / "panel-digests"
    assert command(kept) == (digest, every)
    (record,) = kept.iterdir()
    assert command(kept) == (digest, 0)
    table = sorted((panel / "EUR" / "1").glob("*.tsv"))[0]
    table.write_bytes(table.read_bytes())
    hashed.clear()
    with pytest.raises(ld_panel.CpraPanelError, match=f"{table.name} rewritten"):
        command(kept)
    assert hashed == []
    record.unlink()
    assert command(kept) == (digest, every)


def _assert_contracts_checked_in_workers(store: Any, tmp_path: Path) -> None:
    """A CPRA-native panel's block contracts are checked across the workers by their owner
    (`ld_panel._require_contract`), never in the parent, each against the table its
    preparation parsed from the verified bytes: every table parsed once. A block whose
    files are not the block its manifest declares is refused at open all the same, by
    name. The fix-6 review: the gate parsed EUR's 20.84 M table rows serially in the
    parent, then the workers parsed each table again."""
    import dataclasses
    import functools
    import json
    from collections import Counter

    import tests.supervised_jobs as jobs
    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from opengwasdb.completion import ld_panel
    from opengwasdb.ld.build.cpra_panel import BlockSpan, generate_panel
    from tests.test_cpra_panel_completion import _digest, _Rows

    native = tmp_path / "native-panel"
    generate_panel(_Rows(_digest(store.byte_genome)), [BlockSpan("1", 100_003, 100_010),
                                                       BlockSpan("1", 100_011, 100_022)],
                   native, ancestry="EUR")
    manifest = native / "EUR" / "cpra_panel.json"
    record = json.loads(manifest.read_text())
    assert len(record["cpra_panel"]["blocks"]) == 2, "fixture: a native panel of two blocks"
    at = dataclasses.replace(store, ld_dir=native)

    def opened(workers: int) -> dict[str, list]:
        with driver.open_harness(at, workers=workers) as harness:
            return {b: harness.blocks.block(b).alids for b in harness.block_ids()}

    alone = opened(1)
    assert len(alone) == 2 and all(alone.values()), "fixture: two blocks with rows"
    checked, parsed = tmp_path / "contracts-in", tmp_path / "tables-parsed"
    checked.mkdir()
    real_parse = ld_panel._read_cpra_table

    def parse(path: Path, *args: Any) -> Any:
        with open(parsed, "a", encoding="utf-8") as out:
            out.write(f"{path.name}\n")
        return real_parse(path, *args)

    jobs.REAL["require_contract"] = ld_panel._require_contract
    with pytest.MonkeyPatch.context() as m:
        m.setattr(ld_panel, "_require_contract", functools.partial(
            jobs.record_pid, str(checked), "require_contract"))
        m.setattr(ld_panel, "_read_cpra_table", parse)
        assert opened(2) == alone
    seen = {int(f.name) for f in checked.iterdir()}
    assert seen and os.getpid() not in seen, f"contracts checked in {seen}, the parent " \
                                             f"{os.getpid()}"
    tables = Counter(parsed.read_text(encoding="utf-8").split())
    assert tables == {f"{b.split('/')[1]}.tsv": 1 for b in alone}, tables
    name = sorted(alone)[1]
    record["cpra_panel"]["blocks"][name]["n_variants"] += 1
    manifest.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ld_panel.CpraPanelError, match=f"block {name} holds"):
        opened(2)


def _assert_each_cell_read_once(
    store: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`evaluate` and `zscale`, each through its Store job (`evaluate_planned_store`,
    `zscale_planned_store`: the plan verified, then the fits), read each block's eigensystem
    once, and each of its selected cells once in each of Z, SE and EAF: its matched rows at
    the Analyses its fits name, whatever the rules, schemes, production counts and scales
    that fit it, the plan's redrawn peaks included, and no Z cell twice. Cells are counted
    by plane as each plane reads them (its cross read), and zarr's elements must be no
    more; SE and EAF are read nowhere else. On ``store`` with its block split in two,
    `flat` unselected, one random block R and the other both the extension E and `lown`'s
    signal block S. The reviews counted 5 and 4 reads of the random block; then E's block
    read again in the extension; then the redraw's peaks reading the fits' Z again, 21 Z
    cells against 14 for `evaluate` and 11 against 4 for `zscale`. Over two workers, each
    command gives the one process's result."""
    import dataclasses
    import functools
    from collections import Counter

    import zarr
    from ogquery.encoding.planes import DenseEafPlane, DenseSePlane, DenseZPlane

    import tests.supervised_jobs as jobs
    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_plan import Protocol, StoreProtocol
    from opengwasdb.store.open import open_store
    from tests.store_reads import array_key, element_reads

    rule = StoreProtocol("EUR", None, {"A": (1, 0, 0, 0), "B": 1, "C": 0})
    protocol = Protocol("synthetic", "0" * 64, 595, 4, 1, 1, 1, {"EUR": rule})
    halves = _split_panel(store.ld_dir, tmp_path / "read-once-panel")
    grid = zarr.open_group(str(Path(store.root) / "data.zarr"), mode="r")
    planes = {name: array_key(grid[name]) for name in ("z", "se", "eaf")}
    with driver.open_harness(dataclasses.replace(store, ld_dir=halves)) as harness:
        harness.min_eligible = protocol.min_eligible
        entry = driver.make_plan_store(harness, rule, protocol, 1)
        blocks = entry["blocks"]
        assert entry["analyses"] == {"A": ["lown"], "B": ["even"], "C": []}, "fixture"
        assert len(harness._index) > 2, "fixture: an unselected Analysis"
        assert blocks["E"] == blocks["S"]["lown"] and blocks["E"] != blocks["R"], (
            "fixture: E is lown's signal block", blocks)
        source = open_store(harness.dense)
        rows = {b: len(driver._match_source_rows(source, harness._chromosome("1")[0][b].alids)[1])
                for b in harness.block_ids()}
        assert all(rows.values()), f"fixture: both blocks observed {rows}"
        loads: Counter[str] = Counter()
        real_load = driver._capped_eigensystem

        def counted_load(block: Any, *args: Any) -> Any:
            loads[block.block_id] += 1
            return real_load(block, *args)

        rev = driver.engine_revision()

        def evaluate(workers: int = 1) -> dict:
            return driver.evaluate_planned_store(entry, protocol, rev, workers)

        def zscale(workers: int = 1) -> dict:
            return driver.zscale_planned_store(entry, protocol, rev, [0.5, 1.0, 1.83, 3.0],
                                               workers)

        matched = {b: driver._match_source_rows(
            source, harness._chromosome("1")[0][b].alids)[1] for b in harness.block_ids()}
        (r,), (e,) = blocks["R"], blocks["E"]
        selected = [harness.analysis_index(a) for a in ("lown", "even")]
        fitted = {"evaluate": (r, e), "zscale": (r,)}
        cells: Counter[tuple[str, int, int]] = Counter()

        def crossed(plane: str, real: Any) -> Any:
            def read(self: Any, rows: Any, cols: Any, *args: Any, **kwargs: Any) -> Any:
                cells.update((plane, int(row), int(c)) for row in np.asarray(rows).tolist()
                             for c in np.asarray(cols).tolist())
                return real(self, rows, cols, *args, **kwargs)
            return read

        reads = {(DenseZPlane, "block"): "z", (DenseSePlane, "block"): "se",
                 (DenseEafPlane, "read_block"): "eaf"}

        once: dict[str, dict] = {}
        twice: list[str] = []
        for name, command in (("evaluate", evaluate), ("zscale", zscale)):
            loads.clear()
            cells.clear()
            with pytest.MonkeyPatch.context() as m, element_reads(m) as counts:
                m.setattr(driver, "_capped_eigensystem", counted_load)
                for (kind, method), plane in reads.items():
                    m.setattr(kind, method, crossed(plane, getattr(kind, method)))
                once[name] = command()
            want = {(int(row), c) for b in fitted[name] for row in matched[b] for c in selected}
            for plane in ("z", "se", "eaf"):
                assert counts[planes[plane]] == sum(
                    n for key, n in cells.items() if key[0] == plane), (name, plane, "escaped")
                got = {cell: cells[(plane, *cell)] for cell in want}
                over = {key: n for key, n in cells.items() if key[0] == plane and n > 1}
                if set(got.values()) != {1} or over:
                    total = sum(n for (p, *_), n in cells.items() if p == plane)
                    twice.append(f"{name} {plane}: {total} reads, {len(want)} fit cells")
                if plane != "z":  # read nowhere but the fits' cells
                    read = {(row, c) for p, row, c in cells if p == plane}
                    assert read == want, (name, plane, sorted(read - want))
            assert set(loads.values()) == {1}, (name, dict(loads))
        assert not twice, twice
        assert once["evaluate"]["extension"]["used"] is True, "fixture: the extension runs"
        # The fix-6 review: each run's targets were assembled in the parent, one target at
        # a time; they are assembled in the run's own worker.
        assembled = tmp_path / "assembled-in"
        assembled.mkdir()
        jobs.REAL["target_rows"] = driver.target_rows
        with pytest.MonkeyPatch.context() as m:
            m.setattr(driver, "target_rows", functools.partial(
                jobs.record_pid, str(assembled), "target_rows"))
            assert evaluate(2) == once["evaluate"] and zscale(2) == once["zscale"], \
                "over workers"
        at = {int(f.name) for f in assembled.iterdir()}
        assert at and os.getpid() not in at, f"targets assembled in {at}, the parent " \
                                             f"{os.getpid()}"


def test_evaluation_draws_the_plan_again_and_refuses_any_difference(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan entry is drawn on the release (`make_plan_store`), then drawn again from the
    release as evaluation opens it (`verify_store`): accepted as drawn; refused when the
    entry's panel digest, frozen metadata, classes, populations, exclusions or blocks are not
    what the release gives, so a plan's word is never taken for its own membership; and
    refused once one Z cell of the payload is rewritten, which no manifest or analyses.tsv
    records."""
    import copy

    import zarr

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_plan import PlanRefused, Protocol, StoreProtocol

    source, panel = _study(tmp_path / "study", genome, control_b=True)
    rule = StoreProtocol("EUR", None, {"A": (1, 0, 0, 0), "B": 1, "C": 1})
    protocol = Protocol("synthetic", "0" * 64, 595, 4, 1, 40, 1, {"EUR": rule})
    store = driver.StoreInput("EUR", source, panel, "EUR", genome, None)
    _assert_peaks_split_and_read_z_alone(store, rule, protocol, tmp_path, monkeypatch)
    _assert_each_cell_read_once(store, tmp_path, monkeypatch)
    _assert_chromosomes_prepared_in_workers(store, tmp_path)
    _assert_panel_hashed_once_across_commands(store, tmp_path, monkeypatch)
    with driver.open_harness(store) as harness:
        entry = driver.make_plan_store(harness, rule, protocol, 1)
        assert entry["frozen"]["lown"]["observed_maf_floor"] is not None, "fixture: a floor"
        assert entry["analyses"] == {"A": ["lown"], "B": ["even"], "C": ["flat"]}
        driver.verify_store(harness, entry, rule, protocol, 1)

        def swap(e: dict) -> None:
            e["analyses"].update(B=["flat"], C=["even"])
            e["frozen"]["flat"]["class"], e["frozen"]["even"]["class"] = "B", "C"

        for change, word in (
            (lambda e: e.update(panel_digest="other"), "panel_digest"),
            (lambda e: e["floors"].update(source="derived"), "floors"),
            (lambda e: e["floors"]["values"][0].__setitem__(1, "0.01"), "floors"),
            (lambda e: e["largest"]["values"][0].__setitem__(1, 1.0), "largest"),
            (lambda e: e["frozen"]["lown"].update(observed_maf_floor=0.5), "frozen"),
            (lambda e: e["frozen"]["even"]["reference_n"].update(corrected=1.0), "frozen"),
            (swap, "analyses"),
            (lambda e: e["population"].update(B=5), "population"),
            (lambda e: e["excluded"].update(flat="not completed by production"), "excluded"),
            (lambda e: e["blocks"].update(R=[], E=entry["blocks"]["R"]), "blocks"),
        ):
            tampered = copy.deepcopy(entry)
            change(tampered)
            with pytest.raises(PlanRefused, match=word):
                driver.verify_store(harness, tampered, rule, protocol, 1)
    z = zarr.open_group(source / "data.zarr", mode="r+")["z"]
    before = int(z[0, 0])
    z[0, 0] = before + 1
    assert int(z[0, 0]) == before + 1, "fixture: one stored Z code rewritten"
    with driver.open_harness(store) as harness, pytest.raises(PlanRefused, match="inputs"):
        driver.verify_store(harness, entry, rule, protocol, 1)


def test_the_harness_runs_end_to_end_and_offers_no_pass_on_thin_evidence(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """plan, then evaluate, through the command line on a 10-variant study, under a
    synthetic protocol (the command line offers none but the approved one).
    - The plan is drawn unapproved and evaluation refuses it until it is approved.
    - Every hidden target is counted under one outcome, beside its denominator.
    - Both controls are identical under both rules, but predicted no hidden target, so
      they are no evidence of identity.
    - Thin evidence gives INCONCLUSIVE under the approved tolerances, never PASS.
    - The same plan evaluates to the same numbers twice.
    - The z-scale run counts every pair, by class.
    - Each command refuses an ``--out`` that is one of its declared inputs or lies in an
      input Store or panel, by its own path or through a linked parent, before any Store
      is opened (the standards review at `3534c6fc`: ``zscale --out`` the plan replaced
      the approved plan), the inputs untouched; and ``evaluate`` refuses a report it could
      not write before the first Store runs (both reviews: an hour's Store was lost).
    - Each Store's process runs at the plan's engine revision (the standards review at
      `63ea6e05`: the revision was checked once, in the parent, and the record stamped
      when written): the stand-in checkout changed between the parent's check and the
      Store's start, the Store refuses by name before it opens its release, and no record is
      written, the revision having moved since the run began; the record names the plan's
      revision and the owner's approval beside its sha256."""
    import dataclasses
    import functools
    import hashlib
    import json
    import re

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_holdout import Tolerances
    from benchmarks._variable_n_plan import PlanRefused, Protocol, StoreProtocol
    from tests.supervised_jobs import at_tree_revision

    # A stand-in checkout: its revision is what the parent and each Store's process read.
    tree = tmp_path / "tree-revision"
    tree.write_text("abc")
    monkeypatch.setattr(driver, "engine_revision", tree.read_text)
    real_stores = driver.evaluate_stores

    def stores_at_tree(entries: Any, job: Any, hours: float, partial: Any) -> Any:
        return real_stores(entries, functools.partial(at_tree_revision, str(tree), job),
                           hours, partial)

    monkeypatch.setattr(driver, "evaluate_stores", stores_at_tree)
    source, panel = _study(tmp_path / "study", genome, control_b=True)
    rule = StoreProtocol("EUR", None, {"A": (1, 0, 0, 0), "B": 1, "C": 1})
    protocol = Protocol(
        name="synthetic", document_sha256="0" * 64, seed=595, min_eligible=4,
        random_blocks=1, extension_blocks=40, signal_blocks=1, stores={"EUR": rule},
        tolerances=Tolerances(bootstrap_draws=20),
    )

    def main(argv: list[str], under: Protocol = protocol) -> None:
        driver.main(argv, protocol=under)

    stores = tmp_path / "stores.json"
    stores.write_text(json.dumps({"stores": [{
        "label": "EUR", "root": str(source), "ld_dir": str(panel), "byte_genome": str(genome),
    }]}))
    plan_path = tmp_path / "plan.json"
    two = dataclasses.replace(protocol, stores={"EUR": rule, "AFR": rule})
    with pytest.raises(PlanRefused, match="ancestry"):
        main(["plan", "--workers", "1", "--stores", str(stores), "--out", str(plan_path)], two)
    via = tmp_path / "via"
    via.symlink_to(source)
    assert (via / "manifest.json").is_file(), "fixture: a linked parent into the Store"
    inside = [source / "result.json", panel / "result.json", via / "result.json",
              source / "data.zarr" / "result.json"]

    def unopened(*_: Any, **__: Any) -> Any:
        raise AssertionError("Store work began before --out was checked")

    def refused_outputs(argv: list[str], outputs: list[Path], kept: list[Path]) -> None:
        before = {k: k.read_bytes() for k in kept}
        with monkeypatch.context() as m:
            for name in ("open_harness", "evaluate_stores"):
                m.setattr(driver, name, unopened)
            for to in outputs:
                with pytest.raises(PlanRefused, match="an input"):
                    main([*argv, "--out", str(to)])
        assert {k: k.read_bytes() for k in kept} == before
        assert not any(to.exists() for to in inside)

    refused_outputs(["plan", "--workers", "1", "--stores", str(stores)], [stores, genome, *inside],
                    [stores, genome])
    # A private Store whose component links out of it, as a release may (the spec review
    # at `da8df5e6`: `--out <store>/data.zarr/z/zarr.json` resolved outside the Store and
    # replaced the array's metadata): refused as given, the linked file untouched. The
    # same directory reached by its own path, beside the Store, is an ordinary output.
    private, elsewhere = tmp_path / "private-store", tmp_path / "elsewhere"
    (private / "data.zarr").mkdir(parents=True)
    elsewhere.mkdir()
    (elsewhere / "zarr.json").write_text("{}\n")
    (private / "data.zarr" / "z").symlink_to(elsewhere)
    linked = tmp_path / "linked-stores.json"
    linked.write_text(json.dumps({"stores": [{
        "label": "EUR", "root": str(private), "ld_dir": str(panel), "byte_genome": str(genome),
    }]}))
    component = private / "data.zarr" / "z"
    assert component.resolve() == elsewhere.resolve(), "fixture: the component links out"
    # Parent components in filesystem order (the spec review at `2abba777`): `entry` links
    # to `current/../private-store/data.zarr/z`, and `current` to a directory beside the
    # Store, so `..` after following it lands beside the Store and the path enters it; read
    # textually, `current/..` vanished and the path never did. The same `current/..` in
    # --out itself, and `..` inside the linked component, below its target, likewise.
    (elsewhere / "sub").mkdir()
    (tmp_path / "beside").mkdir()
    deep = tmp_path / "deep"
    deep.mkdir()
    (deep / "current").symlink_to(tmp_path / "beside")
    (deep / "entry").symlink_to(f"current/../{private.name}/data.zarr/z")
    assert (deep / "entry").resolve() == elsewhere.resolve(), "fixture: entry reaches z"
    assert not (deep / private.name).exists(), "fixture: textually, entry is not the Store"
    # Two linked directories (the spec review at `5fb2e7d2`): the component's `c` links on
    # to a shard directory outside both, and `<store>/data.zarr/z/c/0/0` replaced a shard.
    # A link followed inside the Store is enough: where the path ends does not matter.
    shards = tmp_path / "shards"
    (shards / "0").mkdir(parents=True)
    (shards / "0" / "0").write_bytes(b"a shard\n")
    (elsewhere / "c").symlink_to(shards)
    assert (component / "c" / "0" / "0").resolve() == (shards / "0" / "0").resolve(), (
        "fixture: the shard is reached through two links, outside the component's target")
    refused_outputs(["plan", "--workers", "1", "--stores", str(linked)],
                    [component / "zarr.json", component / "result.json",
                     deep / "entry" / "zarr.json", component / "sub" / ".." / "zarr.json",
                     deep / "current" / ".." / private.name / "data.zarr" / "z" / "zarr.json",
                     component / "c" / "0" / "0", component / "c" / "0" / "result.json"],
                    [linked, elsewhere / "zarr.json", shards / "0" / "0"])
    assert not (shards / "0" / "result.json").exists()
    assert not (elsewhere / "result.json").exists()
    # A linked ancestry directory (final review, round 2): the Stores name `linked-ld`,
    # whose `EUR` links to the panel's own. A digest cache beneath the link, or at the
    # directory it resolves to, would be written inside the panel, which the next command
    # reads and refuses as changed: both are refused before any Store work, nothing written.
    linked_ld = tmp_path / "linked-ld"
    linked_ld.mkdir()
    (linked_ld / "EUR").symlink_to(panel / "EUR", target_is_directory=True)
    assert (linked_ld / "EUR").resolve() == (panel / "EUR").resolve(), "fixture: EUR links"
    linked_panel = tmp_path / "linked-panel-stores.json"
    linked_panel.write_text(json.dumps({"stores": [{
        "label": "EUR", "root": str(source), "ld_dir": str(linked_ld),
        "byte_genome": str(genome),
    }]}))
    panel_files = sorted(p for p in (panel / "EUR").rglob("*"))
    for digests in (linked_ld / "EUR" / "panel-digests", panel / "EUR" / "panel-digests"):
        with monkeypatch.context() as m:
            for name in ("open_harness", "evaluate_stores"):
                m.setattr(driver, name, unopened)
            with pytest.raises(PlanRefused, match="an input"):
                main(["plan", "--workers", "1", "--stores", str(linked_panel),
                      "--out", str(tmp_path / "linked-plan.json"),
                      "--panel-digests", str(digests)])
    assert sorted(p for p in (panel / "EUR").rglob("*")) == panel_files
    # Beside the Store, named directly or by climbing out of it, an ordinary output.
    for beside in (elsewhere / "result.json", private / ".." / "elsewhere" / "result.json"):
        with monkeypatch.context() as m, pytest.raises(AssertionError, match="Store work"):
            m.setattr(driver, "open_harness", unopened)  # checked and accepted, then opened
            main(["plan", "--workers", "1", "--stores", str(linked), "--out", str(beside)])
    main(["plan", "--workers", "1", "--stores", str(stores), "--out", str(plan_path)])
    plan = json.loads(plan_path.read_text())
    assert plan["engine_rev"] == "abc" and plan["protocol"]["name"] == "synthetic"
    (entry,) = plan["stores"]
    assert entry["approved"] is False
    assert entry["analyses"] == {"A": ["lown"], "B": ["even"], "C": ["flat"]}
    assert entry["frozen"]["lown"]["reference_n"] == {"old": 40000.0, "corrected": 10000.0}
    assert entry["frozen"]["even"]["reference_n"] == {"old": 10000.0, "corrected": 10000.0}
    assert set(entry["inputs"]) == {"release", "byte_genome"} and entry["panel_digest"]
    # One block in the panel: R takes it, so the extension and the signal set are empty.
    assert entry["blocks"] == {"R": ["1/100001-100021"], "E": [], "S": {"lown": []}}
    out = tmp_path / "result.json"

    def evaluate(*extra: str) -> dict:
        digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        main(["evaluate", "--workers", "2", "--plan", str(plan_path), "--plan-sha256", digest,
              "--out", str(out), *extra])
        return json.loads(out.read_text())

    with pytest.raises(PlanRefused, match="approved"):
        evaluate()
    entry["approved"] = True
    approval = "synthetic: the owner's approval comment"
    plan_path.write_text(json.dumps({**plan, "stores": [entry], "approval": approval}))
    approved = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    for command in ("evaluate", "zscale"):
        refused_outputs([command, "--workers", "1", "--plan", str(plan_path),
                         "--plan-sha256", approved],
                        [plan_path, genome, *inside], [plan_path, genome])
    held = tmp_path / "held"
    held.mkdir()
    report = held / "result.json"
    report.write_text("an earlier report\n")
    report.chmod(0o400)
    with monkeypatch.context() as m:
        m.setattr(driver, "evaluate_stores", unopened)
        argv = ["evaluate", "--workers", "2", "--plan", str(plan_path), "--plan-sha256", approved,
                "--out", str(report)]
        with pytest.raises(PermissionError):
            main(argv)
        report.chmod(0o600)
        held.chmod(0o300)
        try:
            assert not os.access(held, os.R_OK), "fixture: the directory is unreadable"
            with pytest.raises(PermissionError):
                main(argv)
        finally:
            held.chmod(0o700)
    assert report.read_text() == "an earlier report\n"
    # The draws and tolerances are the protocol's alone: the command line takes neither.
    for extra in (("--bootstrap", "0"), ("--tolerances", str(stores))):
        with pytest.raises(SystemExit):
            evaluate(*extra)
    # The checkout changes after the parent's check, before the Store's process starts.
    out.write_text("an earlier report\n")

    def stores_after_a_change(*args: Any) -> Any:
        tree.write_text("def")
        return stores_at_tree(*args)

    with monkeypatch.context() as m:
        m.setattr(driver, "evaluate_stores", stores_after_a_change)
        with pytest.raises(PlanRefused, match="revision changed") as refused:
            evaluate()
    started = refused.value.__context__
    assert isinstance(started, PlanRefused), "the Store's own refusal, in its process"
    assert re.search(r"EUR.*revision def.*plan's abc", str(started)), started
    assert out.read_text() == "an earlier report\n"
    tree.write_text("abc")
    # The Store's check comes before its release is opened (here, in this process).
    with monkeypatch.context() as m:
        m.setattr(driver, "open_harness", unopened)
        with pytest.raises(PlanRefused, match="EUR.*revision abc.*plan's def"):
            driver.evaluate_planned_store(entry, protocol, "def")
    first, second = evaluate(), evaluate()
    assert (first["plan_engine_rev"], first["plan_approval"]) == ("abc", approval)
    assert first["engine_rev"] == "abc"
    result = first["stores"]["EUR"]
    assert result == second["stores"]["EUR"]
    assert first["tolerances"]["approval"]["differs"] == ["bootstrap_draws"]
    assert result["verdict"]["tolerances_approved"] is False
    # Seven observed rows each: ceil(0.2 x 7) = 2 hidden per Analysis, scheme and rule.
    assert result["targets"] == 3 * 2 * 2 * 2
    assert len(result["fill_coverage"]) == 2 * 2 * 3, "rule x scheme x class"
    for row in result["fill_coverage"]:
        assert row["targets"] == 2 and sum(row[o] for o in
            ("filled", "below_floor", "gate", "no_r", "fit_none", "dropped")) == 2
    for stratum in ("full", "mid", "low"):
        assert f"corrected/scattered/variable_n/{stratum}" in result["measures"]
    assert result["ineligible_pairs"] == []
    # Production made no fills here, so a sparse band's weight is unknown: inconclusive,
    # which calls for the extension, and there is none to draw.
    assert result["production"] == {"fills": 0, "share": None}
    assert result["extension"] == {"needed": True, "used": False, "blocks": 0, "planned": 40}
    offered = result["verdict"]
    # Both controls are held out and identical, but neither filled a hidden target: they
    # predicted nothing, so they compared nothing (the review's repro counted them).
    assert sum(row["filled"] for row in result["fill_coverage"] if row["class"] != "A") == 0
    assert result["controls_compared"] == dict.fromkeys(("scattered", "contiguous"),
                                                         {"B": 0, "C": 0})
    assert offered["controls_identical"] is None and offered["inputs_approved"] is True
    assert {"controls_identical", "tolerances_approved"} <= set(offered["unmet"])
    assert offered["verdict"] == "INCONCLUSIVE"
    assert offered["evidence"]["T6"] == "inconclusive"

    zout = tmp_path / "zscale.json"
    digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    # The review's finding: zscale ran every Store inline and wrote only once all finished,
    # with no limit. Each Store now runs under its own (`evaluate_stores`), as evaluate's do.
    supervised: list[tuple[list[str], float]] = []

    def watched(entries: Any, job: Any, hours: float, partial: Any) -> Any:
        supervised.append(([e["label"] for e in entries], hours))
        return stores_at_tree(entries, job, hours, partial)

    with monkeypatch.context() as m:
        m.setattr(driver, "evaluate_stores", watched)
        main(["zscale", "--workers", "2", "--plan", str(plan_path), "--plan-sha256", digest,
              "--scales", "1,3",
              "--out", str(zout)])
    assert supervised == [(["EUR"], protocol.store_hours)]
    zrecord = json.loads(zout.read_text())
    assert zrecord["complete"] is True and zrecord["pending"] == []
    assert zrecord["status"].startswith("z-scale sensitivity")
    z = zrecord["stores"]["EUR"]
    assert z["pairs"] == 3 and set(z["by_class"]) == {"A", "B", "C"}
    assert set(z["by_class"]["A"]) == {"1.0", "3.0"}
    assert z["by_class"]["A"]["1.0"]["flips_from_1"] == 0
    assert z["by_class"]["A"]["1.0"]["median_change_in_r"] == 0.0


def _writers_gone(fd: int) -> bool:
    """Whether every writer of the FIFO open for reading at ``fd`` has gone, waited for (end
    of file) for up to 10 s."""
    os.set_blocking(fd, True)
    readable, _, _ = select.select([fd], [], [], 10.0)
    return bool(readable) and os.read(fd, 1) == b""


def test_each_store_is_written_as_it_finishes_and_a_store_over_its_limit_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spec review's repro: evaluation ran every Store before writing any record, so a
    Store over the protocol's 3 hours (§10) lost every finished one. The round-3 reviews':
    a limit checked between calls let one call already under way (a fit, an eigensystem
    load, the bootstrap) run on past it, and the partial record waited for it. Each Store
    now runs in a process of its own (`run_supervised`), verification, fits and summary
    included, and the parent stops it at its limit, wherever it is: here one call that
    runs far past it, and a process it started, under a limit of 3 s. A partial record,
    marked incomplete, is written after each Store; the one reaching its limit is named with
    no result of it, and the run stops."""
    from benchmarks.benchmark_completion_calibration_variable_n import RunLimit, evaluate_stores
    from tests.supervised_jobs import evaluate_as_labelled

    pidfile, fifo = tmp_path / "helper.pid", tmp_path / "helper.fifo"
    os.mkfifo(fifo)
    reading = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    # The call ends by itself past the 20 s bound below (its escape), so a supervisor that
    # waits for it fails that bound rather than hang the suite.
    entries = [{"label": "EUR"},
               {"label": "EAS", "fifo": str(fifo), "pidfile": str(pidfile), "hang": 25.0},
               {"label": "AFR"}]
    written: list[dict] = []
    limit = 3 / 3600
    began = time.monotonic()
    with pytest.raises(RunLimit, match="EAS"):
        evaluate_stores(entries, evaluate_as_labelled, limit, written.append)
    took = time.monotonic() - began
    assert took < 20, f"the in-flight call ran on to {took:.1f} s"
    assert pidfile.exists(), "fixture: the Store started its own process"
    try:
        assert _writers_gone(reading), "the Store's own process outlived the limit"
    finally:
        os.close(reading)
    assert written[0] == {"stores": {"EUR": {"verdict": "EUR"}}, "complete": False,
                          "pending": ["EAS", "AFR"]}
    aborted = written[-1].pop("aborted")
    assert written[-1] == {"stores": {"EUR": {"verdict": "EUR"}}, "complete": False,
                           "pending": ["EAS", "AFR"]}
    assert aborted["store"] == "EAS" and aborted["limit_hours"] == limit
    assert "limit" in aborted["reason"] and "verdict" not in aborted
    # The round-5 reviews' repro: a Store that starts sending its summary just before its
    # limit, its transfer paused once the frame's header is sent, was accepted at 0.88 s on
    # a 0.40 s limit, the parent's receive waiting with no deadline. One absolute deadline
    # now covers the whole result: the pause outlasts it, so the Store is stopped there.
    # The pause ends by itself past the 20 s bound below (the escape), so a supervisor that
    # waits through it fails that bound, or accepts the result and fails to raise: neither
    # hangs the suite.
    marker, gate = tmp_path / "header.sent", tmp_path / "transfer.fifo"
    os.mkfifo(gate)
    stalled = {"label": "AFR", "stall": str(gate), "marker": str(marker),
               "release_after": 25.0}
    written.clear()
    began = time.monotonic()
    with pytest.raises(RunLimit, match="AFR"):
        evaluate_stores([{"label": "EUR"}, stalled], evaluate_as_labelled, limit,
                        written.append)
    took = time.monotonic() - began
    assert marker.exists(), "fixture: the transfer began before the limit"
    assert took < 20, f"the paused transfer ran on to {took:.1f} s"
    aborted = written[-1].pop("aborted")
    assert written[-1] == {"stores": {"EUR": {"verdict": "EUR"}}, "complete": False,
                           "pending": ["AFR"]}
    assert aborted["store"] == "AFR" and "verdict" not in aborted
    # Fixture: the same pause, released inside the limit, delivers the whole result.
    marker.unlink()

    def release() -> None:
        with open(gate, "wb") as w:  # opens once the paused Store opens it to read
            w.write(b"x")

    releasing = threading.Thread(target=release, daemon=True)
    releasing.start()
    done = evaluate_stores([stalled], evaluate_as_labelled, 30 / 3600, written.append)
    releasing.join(10)
    assert marker.exists() and not releasing.is_alive(), "fixture: paused, then released"
    assert len(done["stores"]["AFR"]["rows"]) == 900
    # The round-6 reviews' repro: a parent that wakes after its timed wait expired found
    # the reader finished, the payload released 0.1 s after the deadline, and accepted all
    # 900 rows, complete. The reader now times the whole outcome's receipt, and only one
    # received by the deadline is accepted, however late the parent wakes. On a clock the
    # test sets, the parent wakes 5 s past each deadline; the paused Store's payload comes
    # 0.5 s before its deadline, then 0.1 s after it.
    from types import SimpleNamespace

    from benchmarks import _variable_n_supervise as supervise

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(supervise, "time", SimpleNamespace(monotonic=lambda: clock.now))
    limit_s = 30.0

    def wakes_late(reader: threading.Thread, deadline: float) -> None:
        reader.join(20)  # the parent is away until the reader has the whole outcome
        assert not reader.is_alive(), "fixture: the payload was released"
        clock.now = deadline + 5.0

    monkeypatch.setattr(supervise, "_wait", wakes_late)

    def delivered_at(after_start: float) -> dict:
        def release() -> None:
            with open(gate, "wb") as w:  # once the paused Store opens it to read
                # The clock has stood still since the paused Store started, so its
                # deadline is now + limit_s.
                clock.now += after_start
                w.write(b"x")

        marker.unlink(missing_ok=True)
        written.clear()
        clock.now = 0.0
        releasing = threading.Thread(target=release, daemon=True)
        releasing.start()
        try:
            return evaluate_stores([{"label": "EUR"}, stalled], evaluate_as_labelled,
                                   limit_s / 3600, written.append)
        finally:
            releasing.join(10)
            assert marker.exists() and not releasing.is_alive(), "fixture: paused, released"

    on_time = delivered_at(limit_s - 0.5)
    assert on_time["complete"] is True and len(on_time["stores"]["AFR"]["rows"]) == 900
    with pytest.raises(RunLimit, match="AFR"):
        delivered_at(limit_s + 0.1)
    late = written[-1].pop("aborted")
    assert written[-1] == {"stores": {"EUR": {"verdict": "EUR"}}, "complete": False,
                           "pending": ["AFR"]}
    assert late["store"] == "AFR" and "verdict" not in late


def test_a_store_that_fails_or_dies_is_named_with_its_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Store's error in its own process reaches the parent as itself, with the child's
    traceback as a note, and the partial record names the Store and the error; a process
    that ends with no result is a `StoreFailed` naming its exit code, its process group
    killed before it is reaped (the round-5 survey: it was reaped first, so the kill could
    reach a reused id). Stores that finish are each the run's, complete."""
    from benchmarks._variable_n_supervise import StoreFailed
    from benchmarks.benchmark_completion_calibration_variable_n import evaluate_stores
    from tests.supervised_jobs import evaluate_as_labelled

    written: list[dict] = []
    with pytest.raises(ValueError, match="no such column") as raised:
        evaluate_stores([{"label": "EUR"}, {"label": "EAS", "raise": "no such column"}],
                        evaluate_as_labelled, 1.0, written.append)
    assert any("supervised_jobs.py" in note for note in raised.value.__notes__)
    assert written[-1] == {"stores": {"EUR": {"verdict": "EUR"}}, "complete": False,
                           "pending": ["EAS"],
                           "failed": {"store": "EAS", "error": "ValueError: no such column"}}
    # The process group is killed before its leader is reaped, never after, when its id
    # could name another process: here one that ended with no result.
    killed: list[bool] = []
    real_killpg = os.killpg

    def killpg(pgid: int, sig: int) -> None:
        killed.append(Path(f"/proc/{pgid}").exists())
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", killpg)
    with pytest.raises(StoreFailed, match="EUR.*exit code 3"):
        evaluate_stores([{"label": "EUR", "exit": 3}], evaluate_as_labelled, 1.0,
                        written.append)
    assert killed == [True], "the group was signalled after its leader was reaped"
    monkeypatch.undo()
    assert written[-1]["failed"]["store"] == "EUR"
    written.clear()
    done = evaluate_stores([{"label": "EUR"}, {"label": "EAS"}], evaluate_as_labelled, 1.0,
                           written.append)
    assert done == {"stores": {"EUR": {"verdict": "EUR"}, "EAS": {"verdict": "EAS"}},
                    "complete": True, "pending": []}
    assert written == [{"stores": {"EUR": {"verdict": "EUR"}}, "complete": False,
                        "pending": ["EAS"]}]


def _run_record_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: dict, out: Path,
    first: list[bytes], flushed: list[int], on_second: Callable[[], Any] | None = None,
    umask: int = 0o022,
) -> None:
    """The command line's ``evaluate`` through its own record writer and `evaluate_stores`,
    two spawned stand-in Stores, EUR then ``second``, writing ``out`` under ``umask``;
    ``on_second``, if given, entered as a context around every write after the first. Kept
    in ``first``, the first record's bytes; in ``flushed``, the mode of each regular file
    flushed to disk, read once every byte of it was written (`os.fsync`)."""
    import contextlib
    import dataclasses

    from benchmarks import benchmark_completion_calibration_variable_n as driver
    from benchmarks._variable_n_plan import PROTOCOL_595
    from tests.supervised_jobs import evaluate_as_labelled

    protocol = dataclasses.replace(PROTOCOL_595, store_hours=1 / 3600)
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        mode = os.fstat(fd).st_mode
        if stat.S_ISREG(mode):
            flushed.append(stat.S_IMODE(mode))
        real_fsync(fd)

    def later() -> Any:
        return on_second() if on_second else contextlib.nullcontext()

    real_stores, real_evaluate = driver.evaluate_stores, driver._evaluate

    def stores(entries: Any, job: Any, hours: float, partial: Any) -> dict:
        def write(body: dict) -> None:
            if first:
                with later():
                    partial(body)
                return
            partial(body)
            first.append(out.read_bytes())

        return real_stores(entries, evaluate_as_labelled, hours, write)

    def evaluate(*args: Any) -> dict:
        done = real_evaluate(*args)
        stack.enter_context(later())  # the complete record's write, every Store finished
        return done

    monkeypatch.setattr(driver, "engine_revision", lambda: "abc")
    declared = {"root": str(tmp_path / "store"), "ld_dir": str(tmp_path / "panel"),
                "byte_genome": str(tmp_path / "genome.bytes")}
    monkeypatch.setattr(driver, "load_plan", lambda *_: {
        "engine_rev": "abc", "stores": [{"label": "EUR", **declared}, {**second, **declared}]})
    monkeypatch.setattr(driver, "evaluate_stores", stores)
    monkeypatch.setattr(driver, "_evaluate", evaluate)
    monkeypatch.setattr(os, "fsync", fsync)
    before = os.umask(umask)
    try:
        with contextlib.ExitStack() as stack:
            driver.main(["evaluate", "--workers", "2", "--plan", str(tmp_path / "plan.json"),
                         "--plan-sha256", "0" * 64, "--out", str(out)], protocol)
    finally:
        left = os.umask(before)
    assert left == umask, "the writer left the process's umask changed"


@pytest.mark.parametrize("ending", ["aborted", "failed", "complete", "renamed", "unsyncable",
                                    "read-only", "link", "unsynced", "aliased",
                                    "linked-component"])
def test_a_failed_record_write_keeps_the_last_record_and_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    """The standards review's repro at `85b10d0c`: the command line rewrote its report in
    place, so a write that failed part-way (there, a file-size limit hit by the abort
    record) truncated the partial record before it and lost the finished Stores. Through
    the command line's own writer and `evaluate_stores`, the first Store's record replaces
    an owner-only report; the next write (a Store over its limit, a Store's error, or the
    run's complete record) is refused part-way by a file-size limit no larger than the
    first record, or, whole, at its rename. The first record survives whole and still
    owner-only, the write's error reaches the caller, and nothing of the refused record is
    left beside it. The reviews at `864591a5`: the staged record was written world-readable
    under umask 022 before the report's mode was applied, and left there on a failure. The
    spec review at `0b1d39c8`: in a directory the user may write and search but not read
    (0300), the record was renamed over the report and only then refused, at the directory's
    flush (``unsyncable``); refused now before anything is published. A report the user may
    not write (``read-only``), or that is not a regular file (``link``, a symbolic link a
    rename would replace), is refused as an ordinary write refuses it, not replaced. The
    rename is the commit point: a directory flush that fails after it (``unsynced``, an
    I/O error) leaves the new record whole in place, its durability uncertain, and reports
    the error; nothing is rolled back. ``--out`` is checked against the run's inputs again
    before each record: a report whose directory is relinked into the plan's Store during
    the run (``aliased``) is refused there, as is one whose directory is relinked to a
    Store component that itself links out of the Store (``linked-component``: the spec
    review at `da8df5e6`), though the path resolves outside it."""
    import contextlib
    import errno
    import json
    import resource

    from benchmarks._variable_n_plan import PlanRefused

    second = {"aborted": {"label": "EAS", "hang": 25.0},
              "failed": {"label": "EAS", "raise": "no such column"}}.get(ending,
                                                                         {"label": "EAS"})
    folder = tmp_path / "out"
    folder.mkdir()
    out = folder / "result.json"
    out.write_text("an earlier, private report\n")
    out.chmod(0o600)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    sized: list[int] = []

    @contextlib.contextmanager
    def refused() -> Iterator[None]:  # only the write under test, never a Store's process
        if ending == "renamed":
            real = os.replace

            def replace(src: Any, dst: Any) -> None:
                sized.append(os.stat(src).st_size)
                raise OSError(errno.EXDEV, "refused at the rename", str(dst))

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "replace", replace)
                yield
            assert os.replace is real
            return
        if ending == "unsyncable":
            folder.chmod(0o300)
            try:
                assert not os.access(folder, os.R_OK), "fixture: the directory is unreadable"
                assert os.access(folder, os.W_OK | os.X_OK), "fixture: and writable"
                yield
            finally:
                folder.chmod(0o700)
            return
        if ending == "read-only":
            out.chmod(0o400)
            try:
                assert not os.access(out, os.W_OK), "fixture: the report is read-only"
                yield
            finally:
                out.chmod(0o600)
            return
        if ending == "aliased":
            store = tmp_path / "store"  # the plan's Store root (`_run_record_cli`)
            folder.rename(store)
            folder.symlink_to(store.name)
            try:
                assert out.resolve().is_relative_to(store), "fixture: --out is in the Store"
                yield
            finally:
                folder.unlink()
                store.rename(folder)
            return
        if ending == "linked-component":
            store, elsewhere = tmp_path / "store", tmp_path / "elsewhere"
            (store / "data.zarr").mkdir(parents=True)
            folder.rename(elsewhere)
            (store / "data.zarr" / "z").symlink_to(elsewhere)
            folder.symlink_to(store / "data.zarr" / "z")
            try:
                assert out.resolve() == (elsewhere / "result.json").resolve(), (
                    "fixture: --out resolves outside the Store")
                yield
            finally:
                folder.unlink()
                elsewhere.rename(folder)
            return
        if ending == "unsynced":
            flush = os.fsync

            def fsync(fd: int) -> None:
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(errno.EIO, "the directory's writeback failed")
                flush(fd)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "fsync", fsync)
                yield
            return
        if ending == "link":
            kept = folder / "kept.json"
            out.rename(kept)
            out.symlink_to(kept.name)
            try:
                yield
            finally:
                out.unlink()
                kept.rename(out)
            return
        resource.setrlimit(resource.RLIMIT_FSIZE, (out.stat().st_size, hard))
        try:
            yield
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

    first: list[bytes] = []
    with pytest.raises((OSError, PlanRefused)) as raised:
        _run_record_cli(tmp_path, monkeypatch, second, out, first, [], refused)
    if ending in ("aliased", "linked-component"):
        assert isinstance(raised.value, PlanRefused) and "within an input" in str(raised.value)
    else:
        expected = {"renamed": errno.EXDEV, "unsyncable": errno.EACCES,
                    "read-only": errno.EACCES, "link": errno.EINVAL,
                    "unsynced": errno.EIO}.get(ending, errno.EFBIG)
        assert isinstance(raised.value, OSError) and raised.value.errno == expected
    if ending == "renamed":
        assert sized and sized[0] > out.stat().st_size, "fixture: refused whole, at the rename"
    assert first, "fixture: the first Store's record was written"
    kept = json.loads(out.read_text())
    if ending == "unsynced":
        assert kept["complete"] is True and kept["pending"] == []
        assert kept["stores"] == {"EUR": {"verdict": "EUR"}, "EAS": {"verdict": "EAS"}}
    else:
        assert out.read_bytes() == first[0]
        assert kept["stores"] == {"EUR": {"verdict": "EUR"}}
        assert kept["complete"] is False and kept["pending"] == ["EAS"]
        assert "aborted" not in kept and "failed" not in kept
    assert kept["command"] == "evaluate"
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert sorted(p.name for p in folder.iterdir()) == ["result.json"], "a stage was left"


@pytest.mark.parametrize("umask", [0o022, 0o000, 0o277],
                         ids=["umask022", "umask000", "umask277"])
@pytest.mark.parametrize("existing", [None, 0o600, 0o640, 0o644],
                         ids=["new", "0600", "0640", "0644"])
def test_a_record_is_owner_only_from_its_first_byte_new_or_replacing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: int | None, umask: int,
) -> None:
    """Each record the command line writes is owner-only (0600) while its bytes are
    written and after it is published, new or replacing a report of any mode, whatever the
    umask, so a restrictive one (0277) cannot make the run refuse its own next snapshot
    (the spec review at `3534c6fc`: a 0400 first snapshot): an unpublished research record
    is its creator's (the reviews at `0b1d39c8`: the
    mode set after writing, from the umask or the old report, let a directory's inherited
    ACL grant access). Nothing is left beside it. Independent expected modes; at
    `0b1d39c8` a new report under umask 022 ended 0644, and a 0640 or 0644 one kept its
    mode."""
    import json

    folder = tmp_path / "out"
    folder.mkdir()
    out = folder / "result.json"
    # The plan's Store (`_run_record_cli`) has a component linking to the report's
    # directory: reached by its own path, beside the Store, the report is written at
    # every check.
    (tmp_path / "store" / "data.zarr").mkdir(parents=True)
    (tmp_path / "store" / "data.zarr" / "z").symlink_to(folder)
    if existing is not None:
        out.write_text("an earlier report\n")
        out.chmod(existing)
        assert stat.S_IMODE(out.stat().st_mode) == existing, "fixture: the report's mode"
    first: list[bytes] = []
    flushed: list[int] = []
    _run_record_cli(tmp_path, monkeypatch, {"label": "EAS"}, out, first, flushed,
                    umask=umask)
    assert first and len(flushed) == 2, "fixture: the partial and the complete record"
    assert flushed == [0o600, 0o600]
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    done = json.loads(out.read_text())
    assert done["complete"] is True and set(done["stores"]) == {"EUR", "EAS"}
    assert sorted(p.name for p in folder.iterdir()) == ["result.json"]
    assert (tmp_path / "store" / "data.zarr" / "z" / "result.json").read_bytes() == \
        out.read_bytes(), "fixture: the Store's component links to the report's directory"


def test_a_probe_refit_scales_z_tilde_by_the_reference_n_ratio(tmp_path: Path) -> None:
    """Z1's refit of a dumped fit input, the synthetic block's Analysis at one N of 29,612.
    At reference N 29,612, z~ is z and every weight 1: the same fit as z at scale 1 with the
    weights fixed at 29,612, bit for bit. At 99,432, z~ is z x sqrt(99,432 / 29,612) with
    every weight 0.298: the elastic net renormalises equal weights (the #587 finding), so
    its r is the scale-sqrt(3.36) refit's, to rounding. Against a refit table, each
    mismatch is a record of both sides in strict JSON (`probe_refits`)."""
    import json

    from benchmarks._variable_n_holdout import strict_json
    from benchmarks.benchmark_completion_calibration_variable_n import (
        probe_refits,
        refit_probe,
    )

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

    # The standards review's repro: a table recording an undefined r (nan) for a dump that
    # refits otherwise, and a row of a dump not staged, are mismatches; strict JSON refused
    # the nan and erased the replay's report. Each is written, undefined as null.
    probe = tmp_path / "probe"
    probe.mkdir()
    path.rename(probe / "d0.npz")
    refit = tmp_path / "refit.txt"
    refit.write_text(_refit_table(probe, (29_612.0, 99_432.0), (1.0, 3.0, 10.0)))
    name, tags, components, *values = refit.read_text().split()
    refit.write_text(f"{name} {tags} {components} nan {' '.join(values[1:])}\n"
                     "ghost 3 2 nan nan 0.5 0.4 0.3 0.2\n")
    out = probe_refits(probe, refit, [29_612.0, 99_432.0], 29_612.0, [1.0, 3.0, 10.0])
    written = json.loads(strict_json(out))
    assert written["reproduced"] is False and written["dumps"] == 1
    by_dump = {m["dump"]: m for m in written["mismatched"]}
    assert sorted(by_dump) == ["d0", "ghost"]
    assert by_dump["d0"]["expected"] == [int(tags), int(components),
                                         [None, *(float(v) for v in values[1:])]]
    assert by_dump["d0"]["ours"][2][0] == float(values[0]), "fixture: ours refit an r"
    assert by_dump["ghost"] == {"dump": "ghost", "ours": None,
                                "expected": [3, 2, [None, None, 0.5, 0.4, 0.3, 0.2]]}
