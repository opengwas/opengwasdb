"""The Hybrid finalisation benchmark cannot report a wrong number or accept a wrong answer
(#591).

`benchmarks/benchmark_hybrid_finalisation.py` is run, not tested: its numbers are re-run.
What is tested here, without a completion, is each part that could make it lie: the
ledger charges every second and shard write once, to the phase that spent it; the probes
refuse every answer but the literal one; a reference is refused alone when a check fails,
however many runs agree; and the comparison #592-#594 are held to refuses missing runs,
changed answers and regressions. `tests/test_hybrid_completion.py` runs the ledger over a
real crossover completion.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from benchmarks import benchmark_hybrid_finalisation as bench
from benchmarks._hybrid_world import (
    DECLARED_N,
    FIRST_POS,
    FLOOR_EAF,
    STEP,
    WORKLOADS,
    World,
    association,
    is_extreme,
    observes,
    panel_eaf,
    sample_size,
    sites,
)

# ── the ledger ─────────────────────────────────────────────────────────────────────


def test_the_ledger_charges_each_second_and_shard_write_once_to_its_phase() -> None:
    """Nested phases partition the root's time and its writes; a write is the phase's that
    was running when the Store made it, and a metadata key is no shard write."""
    now = [0.0]
    writes: list[tuple[str, int]] = []
    ledger = bench.Ledger(writes, clock=lambda: now[0])
    with ledger.phase("root"):
        now[0] += 1.0
        writes.append(("z/c/0/0", 10))
        with ledger.phase("inner"):
            now[0] += 5.0
            writes.append(("z/c/1/0", 20))
            writes.append(("z/zarr.json", 5))
        now[0] += 0.5
        writes.append(("se/c/0/0", 7))
    report = ledger.report()
    phases = report["phases"]
    assert (phases["root"]["wall_s"], phases["root/inner"]["wall_s"]) == (1.5, 5.0)
    # The recorder's every write is counted by the phase that made it, metadata included...
    assert (phases["root"]["shard_writes"], phases["root/inner"]["shard_writes"]) == (2, 2)
    assert phases["root"]["shard_write_bytes"] == 17
    # ...and by array, metadata left out.
    assert report["shard_writes_by_path"] == {
        "root": {"se": {"writes": 1, "shards": 1, "bytes": 7},
                 "z": {"writes": 1, "shards": 1, "bytes": 10}},
        "root/inner": {"z": {"writes": 1, "shards": 1, "bytes": 20}},
    }


@pytest.mark.parametrize(("path", "category"), [
    ("complete_hybrid", "unattributed"),
    # In the Dense pass, the innermost Dense phase owns what runs there: its own encode...
    ("complete_hybrid/dense_pass/band_write/encode", "dense_pass.band_write"),
    ("complete_hybrid/dense_pass", "dense_pass.other"),
    # ...and its Top-Hit build, apart from the one after the fold (#593).
    ("complete_hybrid/dense_pass/dense_finalise/dense_index_build_first",
     "dense_pass.index"),
    ("complete_hybrid/crossover/dense_index_build_after_fold", "indexing.dense_after_fold"),
    ("complete_hybrid/crossover/dense_hit_counts_after_fold/hit_counts",
     "indexing.dense_after_fold"),
    ("complete_hybrid/finalise/hit_counts", "indexing.hit_counts"),
    # #592's seam, grouping included, is a plane write wherever the fold calls it.
    ("complete_hybrid/crossover/fold/write_cells/write_dense_cells/write_shard_cells[z]",
     "plane_writes"),
    ("complete_hybrid/crossover/fold/prior_state_read", "prior_reads"),
])
def test_each_path_is_charged_to_one_category(path: str, category: str) -> None:
    assert bench.category_of(path) == category


def test_combined_finalisation_counts_work_moved_into_the_dense_output() -> None:
    """Everything after the LD blocks is finalisation, the Dense pass's band write and
    index included: a saving cannot be claimed by moving work into them."""
    phases = {
        "complete_hybrid/dense_pass/axis": 1.0, "complete_hybrid/dense_pass/ld_blocks": 10.0,
        "complete_hybrid/dense_pass/band_write": 2.0,
        "complete_hybrid/dense_pass/dense_finalise/dense_index_build_first": 3.0,
        "complete_hybrid/crossover": 4.0, "complete_hybrid": 0.5,
    }
    report = {
        "summary": bench.summarise(
            {p: {f: (s if f == "wall_s" else 0.0) for f in bench._FIELDS}
             for p, s in phases.items()}),
        "counters": {"calls.dense_index_build_first": 1,
                     "calls.dense_index_build_after_fold": 1},
    }
    world = World(Path(), WORKLOADS["tiny"], Path(), Path(), Path(), Path())
    figures = bench.headline(report, world)
    assert figures["total_s"] == pytest.approx(20.5)
    assert figures["combined_finalisation_s"] == pytest.approx(9.5)
    assert figures["ld_pairs_per_s"] == pytest.approx(4 * 5 / 10.0)
    assert figures["dense_index_builds"] == 2


def test_a_renamed_completion_function_stops_the_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrapped function that no longer exists is refused before anything runs, so a
    rename cannot leave its time charged to its caller unnoticed."""
    monkeypatch.setattr(bench, "WRAPPED", (
        *bench.WRAPPED, ("opengwasdb.layouts.hybrid.complete", "_no_such_phase", "x", "x"),
    ))
    import opengwasdb.layouts.hybrid.complete as complete

    original = complete._fold_panel_crossovers
    with pytest.raises(AttributeError, match="_no_such_phase"):
        with bench.instrumented(bench.Ledger()):
            pass
    assert complete._fold_panel_crossovers is original, "every wrapper is restored"


# ── the probes ─────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def layouts() -> dict[str, dict[int, Any]]:
    """Each world's sites by position: the generator's layout, not the completion's."""
    return {name: {s.pos: s for s in sites(WORKLOADS[name])} for name in bench.PROBES}


def test_each_probe_stands_for_its_case_and_its_literal_is_the_source_s(
    layouts: dict[str, dict[int, Any]],
) -> None:
    """Every case of #591 has a probe in every world, each on the site and Analysis its name
    says (the fixture asserted meaningful), and each observed literal is the value the
    world's source holds there: a generator change cannot leave a stale literal."""
    for name, probes in bench.PROBES.items():
        w = WORKLOADS[name]
        by_case = {p.case: p for p in probes}
        assert len(by_case) == len(probes) == 12, name
        site = {p.case: layouts[name][int(p.cpra.split(":")[1])] for p in probes}
        a = {p.case: int(p.analysis_id[1:]) for p in probes}
        filled, failed = site["target_filled"], site["target_failed"]
        assert filled.role == failed.role == "target" and filled.j == 10
        assert (a["target_filled"] + filled.block) % 4 != 0, "a block with its tags"
        assert (a["target_failed"] + failed.block) % 4 == 0, "a block without its tags"
        for case, j in (("crossover_in_filled_block", 11),
                        ("floor_crossover_in_filled_block", 7), ("crossover_exception", 3)):
            assert (site[case].role, site[case].block, site[case].j) == (
                "crossover", filled.block, j), (name, case)
        assert a["crossover_in_filled_block"] == a["target_filled"]
        assert panel_eaf(site["floor_crossover_in_filled_block"]) == FLOOR_EAF
        assert a["crossover_in_failed_block"] == a["target_failed"]
        assert a["crossover_with_stored_n"] % 3 == 0
        assert by_case["crossover_with_stored_n"].n != DECLARED_N, "a row's own N"
        assert a["target_filled_beside_stored_n"] == a["crossover_with_stored_n"]
        assert is_extreme(a["crossover_exception"], site["crossover_exception"])
        assert a["crossover_of_excluded_analysis"] == w.n_analyses - 1
        assert site["off_panel_control"].role == "control"
        assert site["observed_tag"].role == "tag"
        assert by_case["crossover_in_filled_block"].component == (
            "dense" if w.crossovers else "overflow")
        for probe in probes:
            s, analysis = site[probe.case], a[probe.case]
            assert (s.pos - FIRST_POS) % STEP == 0
            if probe.kind != "observed":
                continue
            assert observes(w, analysis, s), (name, probe.case)
            z, se, eaf = association(analysis, s)
            n = float(sample_size(analysis, s) or DECLARED_N)
            assert (probe.z, probe.se, probe.eaf, probe.n) == (z, se, eaf, n), (name, probe)


_RESIDUAL = {"se": {"kind": "int8_residual", "residual_range": 0.5},
             "eaf": {"kind": "int8_residual", "residual_range": 2.0}}
_TAG = next(p for p in bench.PROBES["sparse"] if p.case == "observed_tag")
_EXCEPTION = next(p for p in bench.PROBES["sparse"] if p.case == "crossover_exception")
_FILL = next(p for p in bench.PROBES["sparse"] if p.case == "target_filled")
_ABSENT = next(p for p in bench.PROBES["sparse"] if p.case == "target_failed")


def _literal(value: float | None) -> float:
    assert value is not None
    return value


_Z, _SE, _X_SE = _literal(_TAG.z), _literal(_TAG.se), _literal(_EXCEPTION.se)


def _found(probe: bench.Probe, **changes: Any) -> dict[str, Any]:
    """The answer the Store Reader gives where the release is right, then ``changes``."""
    right = {"association_status": probe.kind, "z": probe.z, "se": probe.se,
             "eaf": probe.eaf, "n": probe.n, "n_basis": probe.n_basis, "r2_pred": None}
    if probe.kind == "imputed":
        right |= {"z": 1.0, "se": 0.01, "eaf": 0.3, "r2_pred": 0.8}
    return right | changes


def test_a_probe_holding_its_literal_answer_passes() -> None:
    """The judge is not vacuous: each kind passes its right answer, within the codecs'
    half step (z 1/2048; SE in log, EAF in logit, residual_range / 254)."""
    assert bench.judge_probe(_TAG, _found(_TAG), "dense", _RESIDUAL) == []
    near = _found(_TAG, z=_Z + 0.0004, se=_SE * 1.0015, eaf=0.15 * 1.006)
    assert bench.judge_probe(_TAG, near, "dense", _RESIDUAL) == []
    assert bench.judge_probe(_EXCEPTION, _found(_EXCEPTION), "dense", _RESIDUAL) == []
    assert bench.judge_probe(_FILL, _found(_FILL), "dense", _RESIDUAL) == []
    assert bench.judge_probe(_ABSENT, None, None, _RESIDUAL) == []


@pytest.mark.parametrize(("probe", "found", "component", "wrong"), [
    (_TAG, None, None, "no association"),
    (_TAG, _found(_TAG, association_status="imputed"), "dense", "status"),
    # A crossover that kept the fill's score: the cleared score is part of the answer.
    (_TAG, _found(_TAG, r2_pred=0.8), "dense", "score"),
    (_TAG, _found(_TAG, z=_Z + 2 / 1024), "dense", "z"),
    (_TAG, _found(_TAG, se=_SE * 1.01), "dense", "SE"),
    (_TAG, _found(_TAG, eaf=0.16), "dense", "EAF"),
    (_TAG, _found(_TAG, eaf=None), "dense", "missing"),
    # N dropped from a crossover: the stored N gives way to the Analysis's fallback.
    (_TAG, _found(_TAG, n=None, n_basis=None), "dense", "N"),
    (_TAG, _found(_TAG, n_basis="fallback"), "dense", "N"),
    (_TAG, _found(_TAG), "overflow", "in overflow"),
    (_EXCEPTION, _found(_EXCEPTION, se=_X_SE * 1.001), "dense", "exactly"),
    (_EXCEPTION, _found(_EXCEPTION, z=149.999), "dense", "exactly"),
    (_FILL, _found(_FILL, r2_pred=None), "dense", "score"),
    (_FILL, _found(_FILL, r2_pred=1.5), "dense", "score"),
    (_FILL, _found(_FILL, association_status="observed"), "dense", "status"),
    (_ABSENT, _found(_TAG), "dense", "expected no association"),
], ids=lambda value: value if isinstance(value, str) else None)
def test_a_probe_refuses_every_wrong_answer(
    probe: bench.Probe, found: dict[str, Any] | None, component: str | None, wrong: str,
) -> None:
    problems = bench.judge_probe(probe, found, component, _RESIDUAL)
    assert problems and any(wrong in problem for problem in problems), problems


def _reference() -> dict[str, Any]:
    probes: dict[str, dict[str, list[str]]] = {
        p.case: {"problems": []} for p in bench.PROBES["tiny"]}
    return {"validate": {"ok": True, "failed": []},
            "observed_view": {"passed": True, "failures": []}, "probes": probes,
            "arrays": {"z": {}}, "quality": {"rows": [[0, 0]]}}


@pytest.mark.parametrize(("change", "refused"), [
    (lambda r: r["validate"].update(ok=False, failed=["completion.imputed_total"]),
     "validate failed"),
    (lambda r: r["observed_view"].update(passed=False, failures=["x"]),
     "check-observed-view failed"),
    (lambda r: r["probes"].pop("target_filled"), "probes"),
    (lambda r: r["probes"]["target_filled"].update(problems=["target_filled: no association"]),
     "no association"),
    (lambda r: r.update(arrays={}), "no arrays"),
    (lambda r: r["quality"].update(rows=[]), "no completion_quality rows"),
])
def test_a_reference_is_judged_alone(change: Any, refused: str) -> None:
    """Each run's reference must pass by itself: agreeing runs that all fail a check are
    not a reference."""
    assert bench.reference_problems(_reference(), "tiny") == []
    ref = _reference()
    change(ref)
    assert any(refused in problem for problem in bench.reference_problems(ref, "tiny"))
    assert bench.reference_problems(_reference(), "no-such-world")


def test_runs_that_agree_on_a_failure_or_disagree_stop_the_benchmark() -> None:
    failing = {"problems": ["validate failed: ['x']"], "reference": {"a": 1}}
    runs: list[dict[str, Any]] = [
        {"n_workers": w, "rep": 0, "reference": copy.deepcopy(failing)} for w in (1, 2)]
    with pytest.raises(SystemExit, match="1 worker.*not a reference"):
        bench.require_one_reference(runs, "w")
    for run in runs:
        run["reference"]["problems"] = []
    assert bench.require_one_reference(runs, "w") == {"a": 1}
    runs[1]["reference"]["reference"] = {"a": 2}
    with pytest.raises(SystemExit, match=r"2 worker\(s\).*differs.*/a: 1 != 2"):
        bench.require_one_reference(runs, "w")


# ── the comparison ─────────────────────────────────────────────────────────────────


def _run(workers: int, rep: int, combined: float, *, builds: int = 2,
         writes: int = 6, load: float = 10.0) -> dict[str, Any]:
    return {
        "n_workers": workers, "rep": rep, "reference_sha256": "answer",
        "reference": {"problems": []},
        "complete": {
            "summary": {"dense_pass.ld_blocks": {"wall_s": 50.0},
                        "plane_writes": {"wall_s": 1.0}, "mapping": {"wall_s": combined - 1.0}},
            "headline": {"total_s": 50.0 + combined, "combined_finalisation_s": combined,
                         "dense_index_builds": builds},
            "shard_writes": {"plane_writes": {"z": {"writes": writes}, "se": {"writes": writes}}},
            "invocation": {"loadavg_start": [load, load, load]},
        },
    }


def _record(combined: tuple[float, float, float] = (20.0, 20.5, 21.0), **kw: Any
            ) -> dict[str, Any]:
    worlds: dict[str, dict[str, Any]] = {
        name: {"setup": {"inputs_sha256": "inputs"}, "reference": {"answer": 1},
               "reference_sha256": "answer",
               "runs": [_run(w, rep, c, **kw) for rep, c in enumerate(combined) for w in (1, 2)]}
        for name in ("sparse", "dense", "no-crossover")
    }
    record: dict[str, Any] = {"reps": 3, "workers": [1, 2], "commit": "c",
                              "tree_fingerprint": "t", "workloads": worlds}
    return record


def test_a_candidate_equal_to_the_baseline_is_accepted() -> None:
    report = bench.compare(_record(), _record(), None)
    assert report["accepted"], report


@pytest.mark.parametrize(("spoil", "refused"), [
    (lambda r: r["workloads"].pop("dense"), "dense: not run"),
    (lambda r: [r["workloads"][w].update(runs=[x for x in r["workloads"][w]["runs"]
                                               if x["n_workers"] == 1])
                for w in r["workloads"]], "repetitions [], expected [0, 1, 2]"),
    (lambda r: r["workloads"]["sparse"]["runs"].pop(), "repetitions [0, 1], expected"),
    (lambda r: r["workloads"]["sparse"].update(reference={"answer": 2}), "answers differ"),
    (lambda r: r["workloads"]["sparse"]["runs"][0].update(reference_sha256="other"),
     "another answer"),
    (lambda r: r["workloads"]["sparse"]["runs"][0].update(
        reference={"problems": ["validate failed"]}), "validate failed"),
    (lambda r: r["workloads"]["sparse"]["setup"].update(inputs_sha256="other"),
     "other inputs"),
])
def test_the_comparison_refuses_missing_runs_and_changed_answers(
    spoil: Any, refused: str,
) -> None:
    candidate = _record()
    spoil(candidate)
    report = bench.compare(_record(), candidate, None)
    assert not report["accepted"]
    assert any(refused in line for line in report["refused"]), report["refused"]


def test_a_regression_past_the_greater_of_10_percent_and_0_3_s_is_flagged() -> None:
    """mapping's median is 19.5 s: 10% (1.95 s) is the bar, not 0.3 s; plane_writes' is
    1.0 s: 0.3 s is."""
    slower = _record(combined=(21.0, 21.4, 22.0))
    assert bench.compare(_record(), slower, None)["flagged"] == []
    slower = _record(combined=(22.0, 22.5, 23.0))
    flagged = bench.compare(_record(), slower, None)["flagged"]
    assert any("mapping 19.50 -> 21.50" in line for line in flagged), flagged
    for seconds, flags in ((1.25, False), (1.35, True)):
        candidate = _record()
        for world in candidate["workloads"].values():
            for run in world["runs"]:
                run["complete"]["summary"]["plane_writes"]["wall_s"] = seconds
        flagged = bench.compare(_record(), candidate, None)["flagged"]
        assert any(f"plane_writes 1.00 -> {seconds:.2f}" in line for line in flagged) == flags


def test_592_may_not_write_a_shard_more_often() -> None:
    assert bench.compare(_record(), _record(writes=6), 592)["accepted"]
    report = bench.compare(_record(), _record(writes=7), 592)
    assert any("z written 7 times, the baseline 6" in line for line in report["refused"])


def test_593_needs_one_dense_index_build_and_a_tenth_off_combined_finalisation() -> None:
    better = _record(combined=(16.0, 16.5, 17.0), builds=1)
    assert bench.compare(_record(), better, 593)["accepted"]
    report = bench.compare(_record(), _record(combined=(16.0, 16.5, 17.0)), 593)
    assert any("built 2 times" in line for line in report["refused"])
    report = bench.compare(_record(), _record(combined=(18.0, 19.0, 19.5), builds=1), 593)
    assert any("above 18.45 s" in line for line in report["refused"]), report["refused"]
    # A median past the bar whose range still overlaps the baseline's proves nothing yet.
    report = bench.compare(_record(), _record(combined=(15.0, 16.0, 20.5), builds=1), 593)
    assert any("ranges overlap" in line for line in report["inconclusive"])
    # Nor does one taken at another load.
    report = bench.compare(_record(), _record(combined=(16.0, 16.5, 17.0), builds=1, load=30),
                           594)
    assert any("rerun both paired" in line for line in report["inconclusive"])
    assert report["not_measured_here"]


def test_the_replay_command_names_no_machine_path() -> None:
    argv = ["run", "--work", "/scratch/me", "--workers", "1", "--out", "/home/me/o.json"]
    replay = bench._replay(argv)
    assert "/scratch" not in replay and "/home" not in replay
    assert replay.endswith("run --work WORK --workers 1 --out OUT")


# ── the budget ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("budget", "breach"), [
    ({"seconds_per_invocation": 0}, "ran past 0 s"),
    ({"rss_gib": 1e-9}, "tree RSS"),
    ({"scratch_gib": 1e-9}, "scratch"),
])
def test_an_invocation_over_its_budget_is_killed_while_it_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, budget: dict[str, float], breach: str,
) -> None:
    """The parent stops a child the moment it passes a limit, rather than reporting past it
    afterwards: the child here would build a world for seconds and is gone in a fraction
    of one, its result never written."""
    monkeypatch.setattr(bench, "BUDGET", {**bench.BUDGET, **budget})
    held = tmp_path / "held"
    held.mkdir()
    (held / "bytes").write_bytes(b"x" * 4096)
    result = tmp_path / "result.json"
    with pytest.raises(SystemExit, match=f"killed, {breach}"):
        bench.invoke(["child", "setup", "--workload", "tiny", "--world", str(tmp_path / "w")],
                     tmp_path / "scratch", tmp_path / "log", result, also=(held,))
    assert not result.exists()
