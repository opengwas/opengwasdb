"""The Hybrid finalisation benchmark cannot report a wrong number or accept a wrong answer
(#591).

`benchmarks/benchmark_hybrid_finalisation.py` is run, not tested: its numbers are re-run.
What is tested here, without a completion, is each part that could make it lie: the
ledger charges every second and shard write once, to the phase that spent it; the probes
refuse every answer but the literal one, a fill's SE and effective N included; a reference
is refused alone when a check fails or a probe's record is empty, however many runs agree;
`check` refuses a record that is not the complete baseline, the frozen one passing it; and
the budget is held while an invocation runs and again at its exit. No test approves
performance: comparing with the baseline belongs to #592-#594.
`tests/test_hybrid_completion.py` runs the ledger over a real crossover completion.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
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
    # #592's seam, grouping included, is charged to the fold phase that calls it: a
    # plane write, `se_exact`'s, or the `n` grid's; the baseline's spelling the same.
    ("complete_hybrid/crossover/fold/write_cells/write_dense_cells/write_shard_cells[z]",
     "plane_writes"),
    ("complete_hybrid/crossover/fold/write_cells/write_dense_cells/write_shard_groups[z]",
     "plane_writes"),
    ("complete_hybrid/crossover/fold/write_cells/write_dense_cells/partition", "plane_writes"),
    ("complete_hybrid/crossover/fold/write_cells/se_exact/write_shard_groups[se_exact]",
     "plane_writes"),
    ("complete_hybrid/crossover/fold/n_grid/partition", "n_grid"),
    ("complete_hybrid/crossover/fold/n_grid/write_shard_groups[n]", "n_grid"),
    ("complete_hybrid/crossover/fold/prior_state_read", "prior_reads"),
    # Since #593 the Dense pass places the crossovers and its band write writes them: both
    # are the Dense pass's, inside the combined figure, never a category of their own.
    ("complete_hybrid/dense_pass/crossover_placement/selection", "dense_pass.other"),
    ("complete_hybrid/dense_pass/band_write/crossover_write/encode", "dense_pass.band_write"),
    ("complete_hybrid/dense_pass/band_write/crossover_write/side_table_merge",
     "dense_pass.band_write"),
    ("complete_hybrid/crossover/crossover_check", "records"),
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

    original = complete._remap_shared_axis
    with pytest.raises(AttributeError, match="_no_such_phase"):
        with bench.instrumented(bench.Ledger()):
            pass
    assert complete._remap_shared_axis is original, "every wrapper is restored"


def test_each_restart_boundary_names_a_function_and_scaling_beyond_two_is_refused(
    tmp_path: Path,
) -> None:
    """`restart` (#594) kills a completion in a function at each boundary the finalisation
    record declares: every one must resolve, or a rename would leave a boundary untested.
    It runs at most two workers; the scaling points past two need a budget of their own and
    are refused before anything runs."""
    import importlib

    for boundary, spec in bench.RESTART_BOUNDARIES.items():
        target = spec.partition("@")[0]
        module, _, attribute = target.partition(":")
        owner: Any = importlib.import_module(module)
        for part in attribute.split("."):
            owner = getattr(owner, part)
        assert callable(owner), boundary
    with pytest.raises(SystemExit, match=r"at most 2 workers .* \[4, 8, 16, 32\]"):
        bench.main(["restart", "--work", str(tmp_path), "--out", str(tmp_path / "o.json"),
                    "--logs", str(tmp_path / "logs"), "--workers", "1", "4"])
    assert not (tmp_path / "logs").exists()


# ── the probes ─────────────────────────────────────────────────────────────────────


def _fill_literals(w: Any, a: int, target: Any, layout: dict[int, Any],
                   ) -> tuple[float, float, float]:
    """A fill's panel EAF, reference N and ``s``, worked from the world's formulas and ADR
    0116's definitions, not the completion's code: the reference N is the largest N the
    Analysis's source states (its declared N where it states none); ``s`` the median, over
    its observed tags of the target's block, of ``SE sqrt(2p(1 - p) n)``, ``p`` the tag's
    panel EAF and ``n`` its source N."""
    # A backbone site is observed by nobody (``observes``): the rest are every observation.
    held = [s for s in layout.values() if s.role != "backbone" and observes(w, a, s)]
    reference_n = max(float(sample_size(a, s) or DECLARED_N) for s in held)
    tags = [s for s in held if s.role == "tag" and s.block == target.block]
    assert len(tags) >= 8, "a block the fit has tags in"
    scaled = [
        association(a, s)[1]
        * math.sqrt(2 * panel_eaf(s) * (1 - panel_eaf(s)) * float(sample_size(a, s) or DECLARED_N))
        for s in tags
    ]
    return panel_eaf(target), reference_n, round(float(np.median(scaled)), 6)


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
            if probe.kind == "imputed":
                assert (probe.eaf, probe.reference_n, probe.se_scale) == _fill_literals(
                    w, analysis, s, layouts[name]), (name, probe)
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
#: The fill's score code, and what ADR 0116 makes of it at the fill's literals.
#: The sparse fill's score code and z, as the verified frozen baseline holds them (the fit's
#: output, which no formula of the world gives).
_CODE, _FILL_Z = 201, -0.974609375


def _fill_se(code: int) -> float:
    """ADR 0116's SE of the sparse fill at score ``code``: s / sqrt(2pq N r)."""
    return _literal(_FILL.se_scale) / math.sqrt(2 * 0.1 * 0.9 * 20000.0 * code / 254)


def _found(probe: bench.Probe, **changes: Any) -> dict[str, Any]:
    """The answer the Store Reader gives where the release is right, then ``changes``."""
    z, se = probe.z, probe.se
    if probe.kind == "imputed":
        z, se = _FILL_Z, _fill_se(_CODE)
    right = {"variant_index": 1, "analysis_index": int(probe.analysis_id[1:]),
             "association_status": probe.kind, "z": z, "se": se, "pval": 0.5,
             "eaf": probe.eaf, "n": probe.n, "n_basis": probe.n_basis, "r2_pred": None,
             "effective_n": None}
    if probe.kind == "imputed":
        right |= {"r2_pred": _CODE / 254, "effective_n": 20000.0 * _CODE / 254}
    found = right | changes
    if "beta" not in changes:
        # The reader's beta follows its z and SE: a changed z or SE is not also a bad beta.
        z, se = found["z"], found["se"]
        numbers = all(isinstance(v, float) for v in (z, se))
        found["beta"] = z * se if numbers else 0.0
    return found


def _scored(code: int, **changes: Any) -> dict[str, Any]:
    """The fill re-scored at ``code`` with its SE, effective N and beta made to agree."""
    return _found(_FILL, r2_pred=code / 254, effective_n=20000.0 * code / 254,
                  se=_fill_se(code), **changes)


def test_a_probe_holding_its_literal_answer_passes() -> None:
    """The judge is not vacuous: each kind passes its right answer, within the codecs'
    half step (z 1/2048; SE in log, EAF in logit, residual_range / 254); a fill's SE within
    two SE half steps of ADR 0116's."""
    assert bench.judge_probe(_TAG, _found(_TAG), "dense", _RESIDUAL) == []
    near = _found(_TAG, z=_Z + 0.0004, se=_SE * 1.0015, eaf=0.15 * 1.006)
    assert bench.judge_probe(_TAG, near, "dense", _RESIDUAL) == []
    assert bench.judge_probe(_EXCEPTION, _found(_EXCEPTION), "dense", _RESIDUAL) == []
    assert bench.judge_probe(_FILL, _found(_FILL), "dense", _RESIDUAL) == []
    near = _found(_FILL, se=_fill_se(_CODE) * 1.0035)
    assert bench.judge_probe(_FILL, near, "dense", _RESIDUAL) == []
    assert bench.judge_probe(_ABSENT, None, None, _RESIDUAL) == []


def _without(probe: bench.Probe, field: str) -> dict[str, Any]:
    found = _found(probe)
    found.pop(field)
    return found


@pytest.mark.parametrize(("probe", "found", "component", "wrong"), [
    (_TAG, None, None, "no association"),
    # An empty record is no answer, not a passing one.
    (_TAG, {}, "dense", "no association"),
    (_TAG, _without(_TAG, "se"), "dense", "lacks ['se']"),
    (_TAG, _found(_TAG, association_status="imputed"), "dense", "status"),
    # A crossover that kept the fill's score, or its effective N: both are the answer.
    (_TAG, _found(_TAG, r2_pred=0.8), "dense", "score"),
    (_TAG, _found(_TAG, effective_n=16000.0), "dense", "effective N"),
    (_TAG, _found(_TAG, z=_Z + 2 / 1024), "dense", "z"),
    (_TAG, _found(_TAG, se=_SE * 1.01), "dense", "SE"),
    (_TAG, _found(_TAG, eaf=0.16), "dense", "EAF"),
    (_TAG, _found(_TAG, eaf=None), "dense", "eaf None"),
    # N dropped from a crossover: the stored N gives way to the Analysis's fallback.
    (_TAG, _found(_TAG, n=None, n_basis=None), "dense", "N"),
    (_TAG, _found(_TAG, n_basis="fallback"), "dense", "N"),
    (_TAG, _found(_TAG), "overflow", "in overflow"),
    (_EXCEPTION, _found(_EXCEPTION, se=_X_SE * 1.001), "dense", "exactly"),
    (_EXCEPTION, _found(_EXCEPTION, z=149.999), "dense", "exactly"),
    # Every reader field must be a valid value, not merely present (review, 17 Dec).
    (_TAG, _found(_TAG, beta=None), "dense", "beta"),
    (_TAG, _found(_TAG, beta="x"), "dense", "beta"),
    (_TAG, _found(_TAG, beta=1.0), "dense", "beta"),
    (_TAG, _found(_TAG, pval=-1.0), "dense", "p"),
    (_TAG, _found(_TAG, pval=float("nan")), "dense", "p"),
    (_TAG, _found(_TAG, analysis_index=-1), "dense", "Analysis index"),
    (_TAG, _found(_TAG, analysis_index=None), "dense", "Analysis index"),
    (_TAG, _found(_TAG, variant_index=-1), "dense", "variant index"),
    (_FILL, _found(_FILL, r2_pred=None), "dense", "score"),
    # A fill re-scored with SE, effective N and beta made to agree: the score is pinned.
    (_FILL, _scored(202), "dense", "score"),
    (_FILL, _scored(254), "dense", "score"),
    (_FILL, _found(_FILL, z=1.5), "dense", "z"),
    (_FILL, _found(_FILL, r2_pred=1.5), "dense", "score"),
    (_FILL, _found(_FILL, r2_pred=0.5 + 1e-9), "dense", "no code"),
    # A score moved without its effective N and SE, and each of those moved alone.
    (_FILL, _found(_FILL, r2_pred=150 / 254), "dense", "effective N"),
    (_FILL, _found(_FILL, effective_n=1.0), "dense", "effective N"),
    (_FILL, _found(_FILL, effective_n=None), "dense", "effective N"),
    (_FILL, _found(_FILL, se=None), "dense", "se None"),
    (_FILL, _found(_FILL, se=_fill_se(_CODE) * 1.006), "dense", "SE"),
    (_FILL, _found(_FILL, eaf=0.12), "dense", "EAF"),
    (_FILL, _found(_FILL, z=None), "dense", "z"),
    (_FILL, _found(_FILL, association_status="observed"), "dense", "status"),
    (_ABSENT, _found(_TAG), "dense", "expected no association"),
], ids=lambda value: value if isinstance(value, str) else None)
def test_a_probe_refuses_every_wrong_answer(
    probe: bench.Probe, found: dict[str, Any] | None, component: str | None, wrong: str,
) -> None:
    problems = bench.judge_probe(probe, found, component, _RESIDUAL)
    assert problems and any(wrong in problem for problem in problems), problems


# ── the frozen baseline ────────────────────────────────────────────────────────────

_FROZEN = Path(__file__).resolve().parents[1] / (
    "docs/benchmark-output/opengwasdb_591_hybrid_finalisation_baseline.json")


@pytest.fixture(scope="module")
def frozen_text() -> str:
    """The committed baseline, asserted meaningful: three worlds of six runs, each world
    one reference whose twelve probes include two scored fills."""
    text = _FROZEN.read_text()
    record = json.loads(text)
    assert sorted(record["workloads"]) == ["dense", "no-crossover", "sparse"]
    for world in record["workloads"].values():
        assert len(world["runs"]) == 6
        probes = world["reference"]["probes"]
        assert len(probes) == 12
        assert sum(p["found"] is not None and p["found"]["r2_pred"] is not None
                   for p in probes.values()) == 2
    return text


def _frozen(text: str) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(text)
    return record


def _fresh(text: str) -> dict[str, Any]:
    """Fresh evidence: the 18 runs as `run` would write them today, without the frozen
    record's annotation."""
    record = _frozen(text)
    record.pop("annotation")
    return record


def _redigest(record: dict[str, Any]) -> None:
    """Each world's internal digests made to agree with its reference again, as a fresh
    run's own would: they authenticate nothing."""
    for world in record.get("workloads", {}).values():
        world["reference_sha256"] = bench.digest(world["reference"])
        for run in world["runs"]:
            run["reference_sha256"] = world["reference_sha256"]


def test_the_frozen_baseline_is_a_complete_baseline(frozen_text: str) -> None:
    """The committed file itself, by the digest pinned in the harness: every world, worker
    count and repetition, every budget, every reference re-judged from its recorded cells,
    every derived figure worked again; and its runs, as fresh evidence, are the trusted
    answers."""
    assert bench.FROZEN_RAW_SHA256 == (
        "e1f19e57653fb7e88a97d70f77bce9abf5eb3a269f5a554df98c2270cf70c15d")
    assert bench.frozen_problems(_frozen(frozen_text)) == []
    assert bench.fresh_problems(_fresh(frozen_text), _frozen(frozen_text)) == []


def test_the_frozen_check_needs_the_pinned_digest_annotation_and_scope(
    frozen_text: str,
) -> None:
    """Deleting the annotation does not skip the raw digest, nor does a scope without its
    criteria pass; a measured value moved fails the pinned digest."""
    for spoil, refused in (
        (lambda r: r.pop("annotation"), "annotation"),
        (lambda r: r["annotation"].update(raw_sha256="0" * 64), "annotation"),
        (lambda r: r["scope"].pop("criteria"), "scope"),
        (lambda r: r["scope"]["criteria"].update(regression_s=0.5), "scope"),
        (lambda r: _run_of(r)["complete"]["result"].update(n_imputed=0), "raw"),
    ):
        record = _frozen(frozen_text)
        spoil(record)
        problems = bench.frozen_problems(record)
        assert any(refused in p for p in problems), (refused, problems)


_SPARSE = ("workloads", "sparse")


def _at(record: dict[str, Any], *path: Any) -> Any:
    for key in path:
        record = record[key]
    return record


def _reference_of(record: dict[str, Any]) -> dict[str, Any]:
    ref: dict[str, Any] = _at(record, *_SPARSE, "reference")
    return ref


def _probe_of(record: dict[str, Any], case: str) -> dict[str, Any]:
    probe: dict[str, Any] = _reference_of(record)["probes"][case]
    return probe


@pytest.mark.parametrize(("change", "refused"), [
    (lambda r: _reference_of(r)["validate"].update(ok=False, failed=["x"]), "validate failed"),
    (lambda r: _reference_of(r)["observed_view"].update(passed=False, failures=["x"]),
     "check-observed-view failed"),
    (lambda r: _reference_of(r)["probes"].pop("target_filled"), "probes"),
    # A probe record emptied, or its cell emptied, is no answer (review, 17 Dec).
    (lambda r: _reference_of(r)["probes"].update(target_filled={}), "not a probe's"),
    (lambda r: _probe_of(r, "target_filled").update(found={}), "no association"),
    (lambda r: _probe_of(r, "target_filled")["found"].pop("se"), "lacks ['se']"),
    (lambda r: _probe_of(r, "target_filled")["found"].update(effective_n=1.0), "effective N"),
    (lambda r: _probe_of(r, "target_filled")["found"].update(se=None), "se None"),
    # A wrong cell whose record still says it passed: the record's verdict is not trusted.
    (lambda r: _probe_of(r, "observed_tag")["found"].update(z=0.0), "recorded []"),
    (lambda r: _probe_of(r, "observed_tag").update(cpra="1:1:A:G"), "the probe is"),
    (lambda r: _reference_of(r).update(arrays={}), "no arrays"),
    (lambda r: _reference_of(r).pop("top_hit_counts"), "no top_hit_counts"),
    (lambda r: _reference_of(r)["quality"].update(rows=[]), "no completion_quality rows"),
    (lambda r: _reference_of(r)["manifests"]["dense"].pop("encoding"), "no encoding"),
    # Validation evidence is explicit, and quality and counts cover the world.
    (lambda r: _reference_of(r)["validate"].pop("failed"), "validate"),
    (lambda r: _reference_of(r)["observed_view"].pop("failures"), "check-observed-view"),
])
def test_a_reference_is_judged_alone(frozen_text: str, change: Any, refused: str) -> None:
    """Each reference must pass by itself: agreeing runs that all fail a check, or all
    record an empty probe, are not a reference."""
    record = _frozen(frozen_text)
    assert bench.reference_problems(_reference_of(record), "sparse") == []
    change(record)
    problems = bench.reference_problems(_reference_of(record), "sparse")
    assert any(refused in problem for problem in problems), problems
    assert bench.reference_problems(_reference_of(_frozen(frozen_text)), "no-such-world")


def _run_of(record: dict[str, Any], index: int = 0) -> dict[str, Any]:
    run: dict[str, Any] = _at(record, *_SPARSE, "runs", index)
    return run


_OVER = 4 * 1024**3 + 1


def _setup_of(record: dict[str, Any]) -> dict[str, Any]:
    setup: dict[str, Any] = _at(record, *_SPARSE, "setup", "invocation")
    return setup


#: Each spoil, and what both checks name: the frozen record's (`frozen_problems`) and a
#: fresh one's, whose internal digests are made to agree again (`fresh_problems`).
_SPOILS = [
    (lambda r: r["workloads"].pop("dense"), "worlds"),
    (lambda r: _at(r, *_SPARSE, "runs").pop(), "runs (workers, repetition)"),
    (lambda r: _run_of(r, 1).update(rep=0, n_workers=1), "runs (workers, repetition)"),
    (lambda r: r.update(workers=[1]), "workers [1]"),
    (lambda r: r.update(reps=2), "reps 2"),
    (lambda r: r["thread_env"].update(OPENBLAS_NUM_THREADS="4"), "thread_env"),
    (lambda r: r["machine_after"].update(cpus=8), "not one machine"),
    (lambda r: r.pop("replay"), "replay"),
    (lambda r: r.update(argv=["run", 3]), "argv"),
    (lambda r: r.pop("scope"), "scope"),
    (lambda r: r["scope"]["counters"].pop("write_bytes"), "scope"),
    # Each limit, on each kind of invocation, judged at its last sampled peak.
    (lambda r: _run_of(r)["complete"]["invocation"].update(peak_tree_rss_bytes=_OVER),
     "completion: tree RSS"),
    (lambda r: _run_of(r)["reference"]["invocation"].update(wall_s=300.5),
     "reference: ran past 300 s"),
    (lambda r: _setup_of(r).update(peak_scratch_bytes=_OVER), "setup: scratch"),
    (lambda r: _run_of(r)["complete"]["invocation"].update(rss_samples=0), "samples"),
    (lambda r: _setup_of(r).update(scratch_samples=0), "samples"),
    # Resource evidence that is not a reading: NaN, Infinity, negative, missing.
    (lambda r: _setup_of(r).update(wall_s=float("nan")), "not a finite"),
    (lambda r: _setup_of(r).update(peak_scratch_bytes=-1), "not a finite"),
    (lambda r: _run_of(r)["complete"]["invocation"].update(peak_tree_rss_bytes=-5),
     "not a finite"),
    (lambda r: _run_of(r)["reference"]["invocation"].update(wall_s=float("inf")),
     "not a finite"),
    (lambda r: _run_of(r)["reference"]["invocation"].pop("loadavg_start"), "invocation"),
    (lambda r: _run_of(r)["complete"]["phases"]["complete_hybrid"].update(
        wall_s=float("nan")), "NaN or Infinity"),
    (lambda r: _run_of(r)["reference"].update(problems=["validate failed"]), "failed"),
    (lambda r: _run_of(r)["complete"].pop("shard_writes"), "lacks ['shard_writes']"),
    (lambda r: _at(r, *_SPARSE, "setup").update(inputs_sha256=""), "inputs digest"),
    (lambda r: _at(r, *_SPARSE, "setup").update(inputs_sha256="g" * 64), "inputs digest"),
    (lambda r: _run_of(r)["complete"]["result"].update(n_imputed=0), "result"),
    (lambda r: _run_of(r)["complete"]["result"].pop("n_overflow"), "result"),
    (lambda r: _reference_of(r)["validate"].pop("failed"), "validate"),
    (lambda r: _probe_of(r, "target_filled")["found"].update(
        beta=None, pval=-1.0, variant_index=-1, analysis_index=-1), "p"),
    # The baseline reviews' repros (#592): a command its own replay agrees with but that
    # is no replay of the protocol; findings that are not an explicit empty list; an
    # identity that is a Boolean; a completion's own RSS evidence that is no reading; an
    # invocation without its end load.
    (lambda r: r.update(argv=["run"], replay=bench._replay(["run"])), "argv"),
    (lambda r: r.update(argv=_TINY_ARGV, replay=bench._replay(_TINY_ARGV)), "argv"),
    (lambda r: r.update(argv=_KEPT_ARGV[:-2], replay=bench._replay(_KEPT_ARGV[:-2])), "argv"),
    (lambda r: _run_of(r)["reference"].update(problems=None), "problems"),
    (lambda r: _run_of(r)["reference"].update(problems=()), "problems"),
    (lambda r: _run_of(r).update(rep=False), "repetition"),
    (lambda r: _run_of(r).update(n_workers=True), "worker"),
    (lambda r: _run_of(r)["complete"].update(peak_rss_bytes=-1, rss_samples=0), "own RSS"),
    (lambda r: _run_of(r)["complete"].update(peak_rss_bytes=5 * 1024**3), "own RSS"),
    (lambda r: _run_of(r)["complete"].update(rss_samples=True), "own RSS"),
    (lambda r: _run_of(r)["complete"]["invocation"].pop("loadavg_end"), "invocation"),
    (lambda r: _run_of(r)["reference"]["invocation"].update(loadavg_end=[1.0]), "loadavg_end"),
    (lambda r: _setup_of(r).update(loadavg_end=None), "loadavg_end"),
    # The #592 reviews' repros: a zero wall time or tree RSS is no reading of a run that
    # ran; a run's own reference record carrying a verdict beside its findings.
    (lambda r: _run_of(r)["complete"]["invocation"].update(wall_s=0.0), "not a positive"),
    (lambda r: _run_of(r)["complete"]["invocation"].update(peak_tree_rss_bytes=0),
     "not a positive"),
    (lambda r: _setup_of(r).update(peak_tree_rss_bytes=0.5), "not a positive"),
    (lambda r: _run_of(r)["reference"].update(validate={"ok": False, "failed": ["x"]}),
     "reference record"),
    (lambda r: _run_of(r)["reference"].update(reference_s=0.0), "reference_s"),
    (lambda r: _run_of(r)["reference"].update(reference_s=1e6), "reference_s"),
]

#: Commands that parse but are not the protocol's: the tiny smoke, and the frozen run's
#: own command with its `--out` taken away (no record could have been written).
_TINY_ARGV = ["run", "--work", "W", "--out", "O", "--workloads", "tiny", "--workers", "1",
              "--reps", "1"]
_KEPT_ARGV = ["run", "--work", "W", "--workers", "1", "2", "--reps", "3", "--out", "O"]


@pytest.mark.parametrize(("change", "refused"), _SPOILS)
def test_the_frozen_check_refuses_a_spoiled_record(
    frozen_text: str, change: Any, refused: str,
) -> None:
    record = _frozen(frozen_text)
    change(record)
    problems = bench.frozen_problems(record)
    assert any(refused in problem for problem in problems), problems


@pytest.mark.parametrize(("change", "refused"), _SPOILS)
def test_the_fresh_check_refuses_spoiled_evidence_whose_digests_agree(
    frozen_text: str, change: Any, refused: str,
) -> None:
    record = _fresh(frozen_text)
    change(record)
    _redigest(record)
    problems = bench.fresh_problems(record, _frozen(frozen_text))
    assert any(refused in problem for problem in problems), problems


def _rescore(record: dict[str, Any]) -> None:
    """The sparse fill re-scored 201 -> 202 with its SE, effective N and beta made to
    agree, and its record's verdict too."""
    found = _probe_of(record, "target_filled")["found"]
    se = _fill_se(202)
    found.update(r2_pred=202 / 254, effective_n=20000.0 * 202 / 254, se=se,
                 beta=found["z"] * se)


def _counts_emptied(record: dict[str, Any]) -> None:
    _reference_of(record)["top_hit_counts"].update(dense={}, overflow={})


#: The reviewers' answer probes: a frozen record so changed fails its pinned digest, and
#: fresh evidence, digests made to agree, the trusted answers object for object.
_ANSWERS: list[Any] = [
    lambda r: _reference_of(r)["quality"].update(rows=[[0]]),
    lambda r: _reference_of(r)["quality"]["rows"].pop(),
    _counts_emptied,
    lambda r: _reference_of(r)["top_hit_counts"]["dense"].update(n_hits_5e4=[0] * 32),
    _rescore,
]


@pytest.mark.parametrize("change", _ANSWERS)
def test_a_changed_answer_fails_the_pinned_digest_and_the_trusted_answers(
    frozen_text: str, change: Any,
) -> None:
    record = _frozen(frozen_text)
    change(record)
    assert any("pinned raw" in p for p in bench.frozen_problems(record))
    record = _fresh(frozen_text)
    change(record)
    _redigest(record)
    problems = bench.fresh_problems(record, _frozen(frozen_text))
    assert any("answers differ" in p for p in problems), problems


@pytest.mark.parametrize(("change", "refused"), [
    # Answers that are consistent with themselves, but not the trusted ones.
    (_rescore, "answers differ"),
    (lambda r: [run["complete"]["result"].update(n_imputed=0)
                for run in _at(r, *_SPARSE, "runs")], "result"),
    (lambda r: _at(r, *_SPARSE, "setup").update(inputs_sha256="a" * 64), "other inputs"),
    (lambda r: _reference_of(r)["quality"]["rows"].reverse(), "answers differ"),
    (lambda r: _probe_of(r, "observed_tag")["found"].update(variant_index=7), "answers differ"),
    (lambda r: r.update(annotation={"raw_sha256": bench.FROZEN_RAW_SHA256}), "annotat"),
])
def test_fresh_evidence_must_give_the_trusted_answers(
    frozen_text: str, change: Any, refused: str,
) -> None:
    """A fresh record is held to the verified frozen one, object for object: its own
    digests, recomputed, authenticate nothing."""
    record = _fresh(frozen_text)
    change(record)
    _redigest(record)
    problems = bench.fresh_problems(record, _frozen(frozen_text))
    assert any(refused in problem for problem in problems), problems


@pytest.mark.parametrize("change", [
    lambda r: _run_of(r)["complete"]["headline"].update(total_s=1.0),
    lambda r: _run_of(r)["complete"]["summary"]["mapping"].update(wall_s=0.1),
    lambda r: _run_of(r)["complete"]["shard_writes"]["plane_writes"]["z"].update(writes=1),
    lambda r: _at(r, *_SPARSE, "variation", "1", "headline", "total_s").update(median=1.0),
])
def test_a_moved_measurement_is_refused_by_its_phases_and_the_raw_digest(
    frozen_text: str, change: Any,
) -> None:
    """A figure edited after the run fails twice: it is not its phases' (or its runs'), and
    the record no longer hashes to the raw bytes `run` wrote."""
    record = _frozen(frozen_text)
    change(record)
    problems = bench.frozen_problems(record)
    assert any("not its" in p for p in problems), problems
    assert any("raw" in p for p in problems), problems


def test_the_record_says_which_counters_overlap_and_which_are_partial(
    frozen_text: str,
) -> None:
    scope = _frozen(frozen_text)["scope"]
    assert sorted(scope["counters"]) == sorted(bench._FIELDS)
    assert "worker_write_bytes" in scope["counters"]["write_bytes"]
    assert "dense_pass" in scope["partial_counters"]
    assert sorted(scope["downstream"]) == ["592", "593", "594", "597"]
    assert scope["approves"].startswith("nothing")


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
    with pytest.raises(SystemExit, match=f"stopped, {breach}"):
        bench.invoke(["child", "setup", "--workload", "tiny", "--world", str(tmp_path / "w")],
                     tmp_path / "scratch", tmp_path / "log", result, also=(held,))
    assert not result.exists()


def test_a_limit_passed_after_the_last_check_is_refused_at_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The budget holds through the child's exit: a scratch peak first seen by the
    sampler's last reading, after the parent's last check, is refused, not recorded. The
    sampler here reads only on entry and on exit, and the scratch is over budget only from
    its second reading on; the child (`--help`) exits at once, having written nothing."""
    readings = iter([0, *[2 * 1024**3] * 10])
    monkeypatch.setitem(bench.SAMPLING, "scratch_s", 3600.0)
    monkeypatch.setattr(bench, "BUDGET", {**bench.BUDGET, "scratch_gib": 1.0})
    monkeypatch.setattr(bench, "_dir_bytes", lambda root: next(readings))
    with pytest.raises(SystemExit, match="over budget at exit, scratch 2.00 GiB"):
        bench.invoke(["--help"], tmp_path / "scratch", tmp_path / "log", tmp_path / "r.json")


def test_a_failed_sampler_reading_stops_the_invocation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A scratch reading that fails while the child runs invalidates the run: the child is
    killed and the error named, even though the exit reading would succeed."""
    calls = iter([0, *[OSError("disk vanished")] * 1, *[0] * 10000])

    def reading(root: Path) -> int:
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setitem(bench.SAMPLING, "scratch_s", 0.01)
    monkeypatch.setattr(bench, "_dir_bytes", reading)
    result = tmp_path / "result.json"
    with pytest.raises(SystemExit, match="sampler failed.*disk vanished"):
        bench.invoke(["child", "setup", "--workload", "tiny", "--world", str(tmp_path / "w")],
                     tmp_path / "scratch", tmp_path / "log", result)
    assert not result.exists()


def test_a_peak_sampler_raises_what_its_probe_raised() -> None:
    """A reading that raises on the sampler's thread is raised when the block is left,
    not lost with the thread."""
    import threading

    from benchmarks._rss import PeakSampler

    raised = threading.Event()
    readings = iter([1.0])

    def probe() -> float:
        for value in readings:
            return value
        raised.set()
        raise ValueError("no statm")

    with pytest.raises(RuntimeError, match="no statm"):
        with PeakSampler(probe, 0.001):
            assert raised.wait(5), "the thread's second reading was taken"


def test_a_sampler_still_reading_after_its_join_is_refused() -> None:
    """A monitor that outlives its block is refused, not passed as a quiet one: its last
    reading is still to come, so the peak it reports is not the block's (review of
    7e212407). The probe here blocks on its second reading until released."""
    import threading

    from benchmarks._rss import PeakSampler

    blocked, release = threading.Event(), threading.Event()
    readings = iter([1.0])

    def probe() -> float:
        for value in readings:
            return value
        blocked.set()
        release.wait(10)
        return 2.0

    try:
        with pytest.raises(RuntimeError, match="still running"):
            with PeakSampler(probe, 0.001, join_timeout=0.05):
                assert blocked.wait(5), "the thread's second reading started"
    finally:
        release.set()


def test_a_scratch_traversal_error_is_raised_not_read_as_no_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A directory the scratch reading cannot list is an error, not zero bytes (review of
    7e212407: `os.walk` dropped it); a temporary tree that vanished before it was read is
    no bytes, as it holds none. The listing is refused at `os.scandir`, which `os.walk`
    lists with, so the refusal reaches the walk as a denied directory's would."""
    import os

    from benchmarks.completion_write_pilot import _tree_bytes

    held = tmp_path / "held"
    (held / "locked").mkdir(parents=True)
    (held / "locked" / "bytes").write_bytes(b"x" * 4096)
    (held / "open").write_bytes(b"y" * 100)
    assert _tree_bytes(held) == 4196, "fixture: both files are counted while readable"
    assert _tree_bytes(tmp_path / "gone") == 0
    listing = os.scandir

    def denied(path: Any = ".") -> Any:
        if Path(path) == held / "locked":
            raise PermissionError(13, "Permission denied", str(path))
        return listing(path)

    monkeypatch.setattr(os, "scandir", denied)
    with pytest.raises(PermissionError):
        _tree_bytes(held)
    with pytest.raises(PermissionError):
        bench._dir_bytes(held)


def test_a_child_spawned_by_another_thread_is_a_descendant() -> None:
    """Descendants are read from every task's `children`, not the leader's alone: a pool
    or a thread that forks is in the tree whose RSS is held to the budget."""
    import os
    import subprocess
    import threading

    from benchmarks._rss import descendants

    spawned: list[subprocess.Popen[bytes]] = []
    ready, done = threading.Event(), threading.Event()

    def spawn() -> None:
        # The thread stays alive: a child is listed under the task that forked it only
        # while that task lives (an exiting thread's children go to the leader).
        spawned.append(subprocess.Popen(["sleep", "30"]))
        ready.set()
        done.wait(10)

    thread = threading.Thread(target=spawn)
    thread.start()
    try:
        assert ready.wait(10)
        assert spawned[0].pid in descendants(os.getpid())
    finally:
        done.set()
        thread.join()
        spawned[0].kill()
        spawned[0].wait()


def test_a_known_world_s_fresh_reference_is_pinned_to_the_trusted_one(
    frozen_text: str,
) -> None:
    """`run` holds a known world's reference to the verified frozen one before it reports
    a run without problems; an unknown world (the tiny smoke) has no pin."""
    trusted = _frozen(frozen_text)
    ref = copy.deepcopy(_reference_of(trusted))
    assert bench.pinned_problems("sparse", ref, trusted) == []
    assert bench.pinned_problems("tiny", ref, trusted) == []
    _probe_of({"workloads": {"sparse": {"reference": ref}}}, "target_filled")["found"].update(
        pval=0.25)
    assert any("pval" in p for p in bench.pinned_problems("sparse", ref, trusted))


# ── #592: a candidate held to the baseline ───────────────────────────────────────────


def _rederived(record: dict[str, Any]) -> dict[str, Any]:
    """Every derived figure worked again from its run's phases and writes, as `run` would
    have written it: an edit to a phase or a write is then the run's own evidence."""
    for name, world in record["workloads"].items():
        w = World(Path(), WORKLOADS[name], Path(), Path(), Path(), Path())
        for run in world["runs"]:
            complete = run["complete"]
            complete["summary"] = bench.summarise(complete["phases"])
            complete["shard_writes"] = bench.shard_writes_by_category(
                complete["shard_writes_by_path"])
            complete["headline"] = bench.headline(complete, w)
        world["variation"] = bench.variation(world["runs"])
    return record


#: The fold's placements, as the frozen references record the crossover worlds' Dense
#: planes (`dense/data.zarr/<array>`: shape and shard): z, SE, EAF and r2_pred share one;
#: the narrow `n` grid has its own.
_PLANES, _GRID = "549216x32/100000x32", "549216x11/100000x11"


def _candidate(text: str) -> dict[str, Any]:
    """The frozen runs as a #592 candidate: fresh, each crossover run recording one
    partition of the planes' placement and one of the `n` grid's, each touching the
    shards its arrays wrote, and each fold array's touched shards its writes; the same
    answers and costs as the baseline."""
    record = _fresh(text)
    for world in record["workloads"].values():
        for run in world["runs"]:
            writes = bench._fold_writes(run)
            counters = run["complete"]["counters"]
            if writes:
                counters.update({f"partitions[{_PLANES}]": 1, f"partitions[{_GRID}]": 1,
                                 f"partition_groups[{_PLANES}]": writes["z"],
                                 f"partition_groups[{_GRID}]": writes["n"],
                                 "partitioned_cells": 2_000})
            counters.update({f"shard_groups[{array}]": n for array, n in writes.items()})
    return record


def _drop_fold_write(record: dict[str, Any], array: str) -> None:
    """Sparse, one worker, repetition 0: no write of ``array`` recorded, nor its touched
    shards: the evidence of that write deleted."""
    run = _run_of(record)
    for arrays in run["complete"]["shard_writes_by_path"].values():
        arrays.pop(array, None)
    run["complete"]["counters"].pop(f"shard_groups[{array}]")


def _drop_phases(record: dict[str, Any], category: str | None) -> None:
    """Sparse, one worker, repetition 0: every phase of ``category`` gone (all, for
    None), its summary then worked again from what is left."""
    phases = _run_of(record)["complete"]["phases"]
    for label in [p for p in phases if category is None or bench.category_of(p) == category]:
        phases.pop(label)


def _fold_write(record: dict[str, Any], rep: int, array: str, writes: int) -> None:
    """Sparse, one worker, repetition ``rep``: the fold's writes of ``array`` set to
    ``writes`` in the Store recorder's evidence, its partition counting as many."""
    run = next(r for r in _at(record, *_SPARSE, "runs") if (r["n_workers"], r["rep"]) == (1, rep))
    for arrays in run["complete"]["shard_writes_by_path"].values():
        if array in arrays and arrays[array]["writes"] == 6:
            arrays[array].update(writes=writes, shards=writes)
    run["complete"]["counters"][f"shard_groups[{array}]"] = writes


def test_a_matched_candidate_with_the_baseline_s_answers_is_comparable(frozen_text: str) -> None:
    """The baseline's own runs, with partition evidence, are comparable with it: nothing
    refused, inconclusive or regressed, and the write table names each fold array's most
    per repetition, the `n` grid's included."""
    report = bench.compare(_frozen(frozen_text), _rederived(_candidate(frozen_text)))
    assert (report["refused"], report["inconclusive"], report["regressions"]) == ([], [], [])
    sparse = report["worlds"]["sparse at 1 worker(s)"]
    assert sparse["writes"]["baseline_max"] == {
        "eaf": 6, "n": 6, "r2_pred": 6, "se": 6, "z": 6}
    assert report["worlds"]["dense at 2 worker(s)"]["writes"]["candidate"]["2"]["n"] == 1
    assert report["worlds"]["no-crossover at 1 worker(s)"]["writes"]["baseline_max"] == {}
    assert report["scope"].startswith("approves nothing")


def test_a_candidate_without_partition_evidence_is_refused(frozen_text: str) -> None:
    """The baseline's own runs as a candidate, with no partition recorded: an evidence
    gap, never a pass."""
    report = bench.compare(_frozen(frozen_text), _fresh(frozen_text))
    assert any("records no partition" in p for p in report["refused"]), report["refused"]


@pytest.mark.parametrize(("change", "refused"), [
    # Not matched: another host or CPU count throughout, other BLAS threads, a world
    # reused where the baseline built it afresh.
    (lambda r: [r[m].update(host="elsewhere") for m in ("machine_before", "machine_after")],
     "machine host"),
    (lambda r: [r[m].update(cpus=8) for m in ("machine_before", "machine_after")],
     "machine cpus"),
    (lambda r: r["thread_env"].update(OPENBLAS_NUM_THREADS="4"), "thread_env"),
    (lambda r: _at(r, *_SPARSE, "setup").update(reused=True), "cache protocol"),
    # A recorded 999 s or 99 GiB invocation (591 spec review).
    (lambda r: _run_of(r)["complete"]["invocation"].update(wall_s=999.0), "ran past 300 s"),
    (lambda r: _run_of(r)["complete"]["invocation"].update(peak_tree_rss_bytes=99 * 1024**3),
     "tree RSS"),
    # SE up 6 -> 7 in one repetition while z falls 6 -> 4: no sum across planes hides it.
    (lambda r: (_fold_write(r, 1, "se", 7), _fold_write(r, 1, "z", 4)),
     "se written 7 times, the baseline at most 6"),
    # The `n` grid, outside the planes' category, held too.
    (lambda r: _fold_write(r, 2, "n", 60), "n written 60 times"),
    # Partition evidence: twice for one placement, or a plane's writes not its shards.
    (lambda r: _run_of(r)["complete"]["counters"].update({f"partitions[{_PLANES}]": 2}),
     "not one partition"),
    (lambda r: _run_of(r)["complete"]["counters"].update({"shard_groups[eaf]": 5}),
     "its partition touched 5"),
    # The #592 reviews' repros. A deleted `n` (or z) write: fewer arrays than the
    # baseline's is no pass.
    (lambda r: _drop_fold_write(r, "n"), "fold arrays"),
    (lambda r: _drop_fold_write(r, "z"), "fold arrays"),
    # Partition counters malformed, a Boolean, extra or absent.
    (lambda r: [_run_of(r)["complete"]["counters"].pop(k) for k in (
        f"partitions[{_PLANES}]", f"partitions[{_GRID}]")]
     and _run_of(r)["complete"]["counters"].update({"partitions[bogus": True}),
     "partition counters"),
    (lambda r: _run_of(r)["complete"]["counters"].update({f"partitions[{_GRID}]": True}),
     "partition counters"),
    (lambda r: _run_of(r)["complete"]["counters"].update({"partitions[1x1/1x1]": 1}),
     "partition counters"),
    (lambda r: _run_of(r)["complete"]["counters"].pop(f"partitions[{_GRID}]"),
     "partition counters"),
    (lambda r: _run_of(r)["complete"]["counters"].pop(f"partition_groups[{_PLANES}]"),
     "partition counters"),
    (lambda r: _run_of(r)["complete"]["counters"].update({"partitioned_cells": 0}),
     "partitioned_cells"),
    # Inconsistent: the planes' partition touched other shards than they wrote.
    (lambda r: _run_of(r)["complete"]["counters"].update({f"partition_groups[{_PLANES}]": 5}),
     "partition of 549216x32/100000x32 touched 5"),
    # Timings missing or empty, the LD blocks' included.
    (lambda r: _drop_phases(r, "dense_pass.ld_blocks"), "dense_pass.ld_blocks"),
    (lambda r: _drop_phases(r, None), "categories"),
    (lambda r: _run_of(r)["complete"]["phases"]["complete_hybrid/dense_pass/ld_blocks"].update(
        wall_s=0.0), "dense_pass.ld_blocks"),
])
def test_an_unmatched_or_rewriting_candidate_is_refused(
    frozen_text: str, change: Any, refused: str,
) -> None:
    candidate = _candidate(frozen_text)
    change(candidate)
    _redigest(_rederived(candidate))
    report = bench.compare(_frozen(frozen_text), candidate)
    assert any(refused in p for p in report["refused"]), report["refused"]


def test_regressions_and_load_are_reported_apart_from_refusals(frozen_text: str) -> None:
    """A candidate 5 s slower in mapping at one worker on the sparse world is comparable,
    and its regression listed, not hidden: the category (2.57 -> 7.57 s, past 0.3 s) and
    the combined finalisation (41.96 -> 46.96 s, past its 10%), but not the 138.5 s total,
    whose 10% is 13.9 s. One whose start load is four times the baseline's is
    inconclusive."""
    candidate = _candidate(frozen_text)
    for run in _at(candidate, *_SPARSE, "runs"):
        if run["n_workers"] == 1:
            run["complete"]["phases"]["complete_hybrid/crossover"]["wall_s"] += 5.0
            run["complete"]["invocation"]["loadavg_start"][0] *= 4
    report = bench.compare(_frozen(frozen_text), _rederived(candidate))
    assert report["refused"] == []
    flagged = [r for r in report["regressions"] if r.startswith("sparse at 1 worker(s)")]
    assert any(": mapping median" in r for r in flagged), flagged
    assert any(": (combined finalisation) median" in r for r in flagged), flagged
    assert not any(": (total) median" in r for r in flagged), flagged
    assert not [r for r in report["regressions"] if "2 worker" in r]
    assert report["inconclusive"] == [
        r for r in report["inconclusive"] if r.startswith("sparse at 1 worker(s): median "
                                                         "loadavg_start")] != []


# ── #593: the crossovers written in the Dense output, held to the baseline ──────────

#: The labels of the fold #593 removed (`bench.RETIRED`): a #593 run has no such phase.
_FOLD_LABELS = {label for label, _ in bench.RETIRED}
#: The frozen worlds' Dense grids and their shards: 549,216 (546,912) rows in 100,000-row
#: shards, every column in one: six shards each, the `n` grid's included.
_GRID_SHARDS = {"eaf": 6, "n": 6, "r2_pred": 6, "se": 6, "z": 6}


def _candidate_593(text: str) -> dict[str, Any]:
    """The frozen runs as a #593 candidate would record them: no fold phase (its time
    gone, not moved), one Dense index build, each Dense grid shard written once over the
    whole run, every band recorded by its worker at two workers, and every crossover the
    baseline folded written. Its derived figures are worked again from what is left."""
    record = _fresh(text)
    for world in record["workloads"].values():
        for run in world["runs"]:
            complete = run["complete"]
            complete["phases"] = {p: v for p, v in complete["phases"].items()
                                  if not _FOLD_LABELS & set(p.split("/"))}
            counters = complete["counters"]
            for key in [k for k in counters if k.removeprefix("calls.") in _FOLD_LABELS]:
                counters.pop(key)
            counters["crossovers_written"] = counters["crossovers_folded"]
            complete["shard_keys_written"] = {
                a: {"writes": n, "distinct": n} for a, n in _GRID_SHARDS.items()}
            complete["worker_bands"] = list(range(6)) if run["n_workers"] == 2 else []
            complete["unrecorded_bands"] = []
            complete["worker_shard_writes"] = (
                {a: {"writes": n, "shards": n, "bytes": 1_000 * n}
                 for a, n in _GRID_SHARDS.items()}
                if run["n_workers"] == 2 else {})
            complete["worker_time"] = (
                {"bands": list(range(6)), "wall_s": 6.0, "cpu_s": 5.0,
                 "phases": {"crossover_write": {"wall_s": 0.6, "calls": 6}}}
                if run["n_workers"] == 2 else
                {"bands": [], "wall_s": 0.0, "cpu_s": 0.0, "phases": {}})
    _redigest(_rederived(record))
    return record


def _runs(record: dict[str, Any], name: str = "sparse", workers: int | None = None,
          ) -> list[dict[str, Any]]:
    return [r for r in _at(record, "workloads", name, "runs")
            if workers is None or r["n_workers"] == workers]


def test_a_593_candidate_with_the_baseline_s_answers_meets_its_criterion(
    frozen_text: str,
) -> None:
    """The baseline's runs less the fold's phases, with #593's evidence, are comparable
    with it: nothing refused or inconclusive; each crossover world meets the criterion at
    each worker count (sparse at one worker: the baseline's 41.96 s, a 37.764 s target),
    and the control world has none to meet."""
    report = bench.compare_593(_frozen(frozen_text), _candidate_593(frozen_text))
    assert (report["refused"], report["inconclusive"], report["missed"]) == ([], [], [])
    assert sorted(report["criteria"]) == [f"{w} at {n} worker(s)" for w in ("dense", "sparse")
                                          for n in (1, 2)]
    sparse = report["criteria"]["sparse at 1 worker(s)"]
    assert (sparse["baseline_median_s"], sparse["target_s"]) == (41.96, 37.764)
    assert sparse["met"] and sparse["candidate_median_s"] < sparse["target_s"]
    world = report["worlds"]["no-crossover at 2 worker(s)"]
    assert world["dense_index_builds"] == [1, 1, 1]
    assert world["grid_shards_expected"] == _GRID_SHARDS
    assert report["scope"].startswith("approves nothing")


def test_the_baseline_s_own_runs_miss_the_593_criterion(frozen_text: str) -> None:
    """The baseline's runs with #593's evidence but the fold's time kept miss the
    criterion at every crossover world and worker count, and an extra Dense index build
    in them is refused: a run that wrote its crossovers in the Dense output but kept the
    second build is not #593's."""
    record = _fresh(frozen_text)
    for world in record["workloads"].values():
        for run in world["runs"]:
            complete = run["complete"]
            complete["counters"]["crossovers_written"] = complete["counters"][
                "crossovers_folded"]
            complete |= {"shard_keys_written": {a: {"writes": n, "distinct": n}
                                                for a, n in _GRID_SHARDS.items()},
                         "worker_bands": list(range(6)) if run["n_workers"] == 2 else [],
                         "unrecorded_bands": [], "worker_shard_writes": {}}
    report = bench.compare_593(_frozen(frozen_text), record)
    assert any("2 Dense Top-Hit Index builds" in p for p in report["refused"])
    assert sorted(report["missed"]) == sorted(report["criteria"]) != []


def _shard_keys(record: dict[str, Any], array: str, entry: dict[str, int] | None,
                workers: int = 1) -> None:
    run = _runs(record, workers=workers)[0]
    if entry is None:
        run["complete"]["shard_keys_written"].pop(array)
    else:
        run["complete"]["shard_keys_written"][array] = entry


@pytest.mark.parametrize(("change", "refused"), [
    # An extra Dense index build: the second one #593 removes.
    (lambda r: _runs(r)[0]["complete"]["counters"].update(
        {"calls.dense_index_build_after_fold": 1}), "2 Dense Top-Hit Index builds"),
    # An extra write of one shard, in the parent or a worker: no sum across arrays hides it.
    (lambda r: _shard_keys(r, "z", {"writes": 7, "distinct": 6}), "Dense grid shards"),
    (lambda r: _shard_keys(r, "se", {"writes": 12, "distinct": 6}, workers=2),
     "Dense grid shards"),
    # A missing N: the `n` grid never written, or written short.
    (lambda r: _shard_keys(r, "n", None), "Dense grid shards"),
    (lambda r: _shard_keys(r, "n", {"writes": 5, "distinct": 5}), "Dense grid shards"),
    # Dropped evidence: no worker records at two workers, a band whose worker recorded
    # nothing, the whole-run table gone, workers claimed at one worker.
    (lambda r: _runs(r, workers=2)[0]["complete"].update(worker_bands=[]),
     "no band worker recorded"),
    (lambda r: _runs(r, workers=2)[0]["complete"].update(unrecorded_bands=[3]),
     "recorded nothing"),
    (lambda r: _runs(r)[0]["complete"].pop("shard_keys_written"), "worker evidence"),
    (lambda r: _runs(r)[0]["complete"].update(worker_bands=[0]), "at one worker"),
    # A crossover dropped, or none written where the baseline folded 73,728.
    (lambda r: _runs(r)[0]["complete"]["counters"].update(crossovers_written=73_727),
     "wrote 73727 crossovers"),
    (lambda r: _runs(r)[0]["complete"]["counters"].pop("crossovers_written"),
     "wrote None crossovers"),
    # A timing the baseline had, gone: the LD blocks' (upstream of the criterion).
    (lambda r: _drop_phases(r, "dense_pass.ld_blocks"), "dense_pass.ld_blocks"),
    # Mismatched inputs or setup: another world input, another host.
    (lambda r: _at(r, *_SPARSE, "setup").update(inputs_sha256="0" * 64), "inputs"),
    (lambda r: [r[m].update(host="elsewhere") for m in ("machine_before", "machine_after")],
     "machine host"),
])
def test_a_593_candidate_with_an_extra_build_write_or_missing_evidence_is_refused(
    frozen_text: str, change: Any, refused: str,
) -> None:
    candidate = _candidate_593(frozen_text)
    change(candidate)
    _redigest(_rederived(candidate))
    report = bench.compare_593(_frozen(frozen_text), candidate)
    assert any(refused in p for p in report["refused"]), report["refused"]
    assert report.get("missed", list(report.get("criteria", {}))) == list(
        report.get("criteria", {})), "a refused comparison meets no criterion"


def test_work_shifted_upstream_of_the_combined_figure_misses_the_criterion(
    frozen_text: str,
) -> None:
    """Moving 5 s of the band write into the Dense axis takes it out of the combined
    figure, which then looks 5 s better; the axis's regression is listed and the
    criterion is not met there, though nothing is refused."""
    candidate = _candidate_593(frozen_text)
    for run in _runs(candidate, workers=1):
        phases = run["complete"]["phases"]
        phases["complete_hybrid/dense_pass/band_write"]["wall_s"] -= 5.0
        phases["complete_hybrid/dense_pass/axis"]["wall_s"] += 5.0
    report = bench.compare_593(_frozen(frozen_text), _rederived(candidate))
    assert report["refused"] == []
    criterion = report["criteria"]["sparse at 1 worker(s)"]
    assert criterion["upstream_regressions"] and not criterion["met"]
    assert report["missed"] == ["sparse at 1 worker(s)"]


def test_a_593_criterion_is_not_met_on_an_inconclusive_comparison(frozen_text: str) -> None:
    """A start load four times the baseline's on the sparse world at one worker makes that
    comparison inconclusive, and its criterion is not met: an improvement needs a paired
    rerun. The others, their loads matched, are judged as they are."""
    candidate = _candidate_593(frozen_text)
    for run in _runs(candidate, workers=1):
        run["complete"]["invocation"]["loadavg_start"][0] *= 4
    report = bench.compare_593(_frozen(frozen_text), _rederived(candidate))
    assert report["refused"] == [] and report["inconclusive"]
    assert report["missed"] == ["sparse at 1 worker(s)"]
    assert report["criteria"]["sparse at 1 worker(s)"]["inconclusive"]


def test_a_593_regression_is_listed_though_the_criterion_is_met(frozen_text: str) -> None:
    """A 2 s slower Overflow rebuild at one worker on the sparse world is listed as a
    regression (0.70 -> 2.70 s, past 0.3 s), whatever the combined figure does."""
    candidate = _candidate_593(frozen_text)
    for run in _runs(candidate, workers=1):
        run["complete"]["phases"]["complete_hybrid/overflow_rebuild"]["wall_s"] += 2.0
    report = bench.compare_593(_frozen(frozen_text), _rederived(candidate))
    assert report["refused"] == []
    assert any(r.startswith("sparse at 1 worker(s): overflow_rebuild median")
               for r in report["regressions"]), report["regressions"]


# ── the frozen worlds' variant reference, byte for byte (#592) ──────────────────────


# ── #593: the baseline's code instrumented alike, and a paired rerun judged ──────────


def test_the_591_baseline_s_code_is_wrapped_as_its_harness_wrapped_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paired rerun measures the #591 baseline's own code (9b4a1129) beside the
    candidate's: where the package has the baseline's fold and none of #593's functions,
    the fold's phases are wrapped under the labels the baseline's harness gave them, and
    #593's are not; the candidate's code is wrapped as ever; a package with some of each
    is refused, since a phase half wrapped would charge its time to its caller."""
    import opengwasdb.layouts.dense.complete as dense
    import opengwasdb.layouts.hybrid.complete as hybrid

    assert bench.instrumentation() == ("593", bench.WRAPPED)
    monkeypatch.delattr(hybrid._Crossovers, "place")
    with pytest.raises(RuntimeError, match="neither #593's code nor the #591 baseline's"):
        bench.instrumentation()
    monkeypatch.delattr(dense, "_write_crossovers")
    monkeypatch.delattr(hybrid, "_require_written")

    def fold(*args: Any, **kwargs: Any) -> None:
        return None

    class Overwritten:
        @classmethod
        def read(cls) -> None:
            return None

    monkeypatch.setattr(hybrid, "_Overwritten", Overwritten, raising=False)
    for _, attribute, _, _ in bench.LEGACY_WRAPPED[1:]:
        monkeypatch.setattr(hybrid, attribute, fold, raising=False)
    code, wrapped = bench.instrumentation()
    labels = {label for _, _, label, _ in wrapped}
    assert code == "591"
    assert {label for label, _ in bench.RETIRED} <= labels
    assert labels.isdisjoint({"crossover_placement", "crossover_write", "crossover_check"})
    ledger = bench.Ledger()
    with bench.instrumented(ledger):
        hybrid._fold_panel_crossovers()
        hybrid._Overwritten.read()
    assert ledger.code == "591"
    assert (ledger.calls["fold"], ledger.calls["prior_state_read"]) == (1, 1)
    assert hybrid._fold_panel_crossovers is fold, "every wrapper is restored"


def _slot_record(record: dict[str, Any], name: str, run: dict[str, Any], code: str,
                 tree: str) -> dict[str, Any]:
    """``run`` alone, as a `run` of one world, worker count and repetition writes it, the
    code it measured ``code`` and its package's fingerprint ``tree``."""
    held = record["workloads"][name]
    complete = {**run["complete"], "instrumented_code": code}
    return {**{k: record[k] for k in ("issue", "thread_env", "budget", "sampling",
                                      "machine_before", "machine_after")},
            "tree_fingerprint": tree, "workers": [run["n_workers"]], "reps": 1,
            "workloads": {name: {"setup": held["setup"],
                                 "runs": [{**run, "rep": 0, "complete": complete}]}}}


def _paired(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A paired rerun of the frozen runs (the baseline's side, code "591") and the #593
    candidate's (`_candidate_593`, "593"): each slot's two in turn, the baseline first in
    repetitions 0 and 2 and the candidate in 1."""
    baseline, candidate = _fresh(text), _candidate_593(text)
    entries, records = [], []
    for name in bench.PROTOCOL["workloads"]:
        for rep in range(3):
            for workers in (1, 2):
                for side in (("baseline", "candidate") if rep != 1 else
                             ("candidate", "baseline")):
                    source = baseline if side == "baseline" else candidate
                    run = next(r for r in source["workloads"][name]["runs"]
                               if (r["n_workers"], r["rep"]) == (workers, rep))
                    entries.append({"side": side, "workload": name, "workers": workers,
                                    "rep": rep})
                    records.append(_slot_record(source, name, run, bench._SIDES[side],
                                                side[0] * 64))
    return entries, records


def test_a_paired_rerun_is_judged_against_its_own_baseline_runs(frozen_text: str) -> None:
    """A paired rerun of the baseline's code and the candidate's, slot by slot, is held to
    the frozen answers and judged against its own baseline runs: nothing refused, each
    crossover world meeting the criterion; each figure's medians, ranges and the paired
    differences reported; the shard write bytes of the parent, of the band workers and
    their total apart, the workers' unavailable where the baseline's code recorded none;
    and the workers' own timers apart from elapsed time."""
    entries, records = _paired(frozen_text)
    report = bench.paired_report(entries, records, _frozen(frozen_text))
    assert (report["refused"], report["inconclusive"], report["missed"]) == ([], [], [])
    assert sorted(report["criteria"]) == [f"{w} at {n} worker(s)" for w in ("dense", "sparse")
                                          for n in (1, 2)]
    world = report["worlds"]["sparse at 2 worker(s)"]
    assert set(world["figures"]) == set(bench.PAIRED_FIGURES)
    combined = world["figures"]["combined_finalisation_s"]
    assert combined["paired_difference"]["max"] < 0 < combined["baseline"]["min"]
    assert world["dense_index_builds"] == {"baseline": [2, 2, 2], "candidate": [1, 1, 1]}
    before, after = world["before"]["io_bytes"], world["after"]["io_bytes"]
    assert before["run.shard_write_bytes_workers"] == {"unavailable": "3 of 3 runs recorded none"}
    assert before["run.shard_write_bytes_total"] == before["run.shard_write_bytes_workers"]
    workers = after["run.shard_write_bytes_workers"]
    assert workers["min"] == workers["max"] == 1_000 * sum(_GRID_SHARDS.values())
    assert after["run.shard_write_bytes_total"]["median"] == (
        after["run.shard_write_bytes_parent"]["median"] + workers["median"])
    timers = world["after"]["worker_time_s"]
    assert (timers["wall_s"]["median"], timers["crossover_write"]["median"]) == (6.0, 0.6)
    assert world["before"]["worker_time_s"]["wall_s"] == {
        "unavailable": "3 of 3 runs recorded none"}
    one = report["worlds"]["sparse at 1 worker(s)"]
    assert one["after"]["io_bytes"]["run.shard_write_bytes_workers"]["max"] == 0
    assert one["after"]["worker_time_s"]["wall_s"]["max"] == 0
    assert report["scope"] == bench.PAIRED_SCOPE and "cost_scope" in report


def _slot(entries: list[dict[str, Any]], records: list[dict[str, Any]], side: str,
          name: str = "sparse", workers: int = 2, rep: int = 1) -> dict[str, Any]:
    at = next(i for i, e in enumerate(entries)
              if (e["side"], e["workload"], e["workers"], e["rep"]) == (side, name, workers, rep))
    run: dict[str, Any] = records[at]["workloads"][name]["runs"][0]
    return run


def _reordered(entries: list[dict[str, Any]], records: list[dict[str, Any]]) -> None:
    """Every slot's baseline run first."""
    order = sorted(range(len(entries)), key=lambda i: (
        entries[i]["workload"], entries[i]["rep"], entries[i]["workers"],
        entries[i]["side"] != "baseline"))
    entries[:], records[:] = [entries[i] for i in order], [records[i] for i in order]


@pytest.mark.parametrize(("change", "refused"), [
    # The baseline run first in every repetition: order not alternated.
    (_reordered, "ran first in every repetition"),
    # A slot's two runs apart: not run in turn.
    (lambda e, r: (e.insert(3, e.pop(0)), r.insert(3, r.pop(0))), "not in turn"),
    # A slot missing, or run twice on one side.
    (lambda e, r: (e.pop(), r.pop(), e.pop(), r.pop()), "missing or not the protocol's"),
    (lambda e, r: e[1].update(side="baseline"), "not one of each"),
    # The baseline's runs measuring #593's code, or a candidate's code changing midway.
    (lambda e, r: _slot(e, r, "baseline")["complete"].update(instrumented_code="593"),
     "instrumented code '593'"),
    (lambda e, r: r[5].update(tree_fingerprint="d" * 64), "code changed between its runs"),
    # Another answer, other inputs, or a record of more than its slot.
    (lambda e, r: _slot(e, r, "candidate").update(reference_sha256="0" * 64),
     "another answer"),
    (lambda e, r: r[0]["workloads"][e[0]["workload"]]["setup"].update(
        inputs_sha256="0" * 64), "other inputs"),
    (lambda e, r: r[0].update(workers=[1, 2]), "not this one slot"),
    # Another thread setting.
    (lambda e, r: r[2].update(thread_env={"OPENBLAS_NUM_THREADS": "4"}), "thread_env"),
])
def test_a_paired_rerun_that_is_not_paired_or_not_the_frozen_answer_is_refused(
    frozen_text: str, change: Any, refused: str,
) -> None:
    entries, records = _paired(frozen_text)
    change(entries, records)
    report = bench.paired_report(entries, records, _frozen(frozen_text))
    assert any(refused in p for p in report["refused"]), report["refused"]
    assert report["criteria"] == {} or report["missed"] == sorted(report["criteria"])


def test_a_load_apart_unsettles_only_its_own_paired_world(frozen_text: str) -> None:
    """A load far from the paired baseline's at one world and worker count makes that one
    inconclusive and its criterion unmet; the others stand."""
    entries, records = _paired(frozen_text)
    for rep in range(3):
        _slot(entries, records, "candidate", "dense", 1, rep)["complete"]["invocation"][
            "loadavg_start"][0] *= 4
    report = bench.paired_report(entries, records, _frozen(frozen_text))
    assert report["refused"] == []
    assert report["missed"] == ["dense at 1 worker(s)"]
    assert report["criteria"]["dense at 1 worker(s)"]["inconclusive"] != []


def _member(text: bytes, mtime: int, name: str = "world.variant-ref.tsv") -> bytes:
    """One gzip member as `extract-variant-reference` writes each, named ``name`` and
    stamped ``mtime``; written here by the standard library, not by the code under test."""
    import gzip
    import io

    member = io.BytesIO()
    with gzip.GzipFile(filename=name, mode="wb", fileobj=member, mtime=mtime) as handle:
        handle.write(text)
    return member.getvalue()


def _two_members(rows: bytes, mtimes: tuple[int, int]) -> bytes:
    """A variant reference as the archived worlds hold one: the header member, named for
    the output, then its one window's member, ``member.000000.tsv``."""
    return _member(b"alid\n", mtimes[0]) + _member(rows, mtimes[1], "member.000000.tsv")


@pytest.fixture
def frozen_reference(monkeypatch: pytest.MonkeyPatch) -> tuple[bytes, bytes]:
    """A fresh reference (mtimes of now) and the frozen bytes it must become, the frozen
    table pointed at the latter for a world named ``sparse``."""
    import hashlib

    from benchmarks import _hybrid_world as world

    rows = b"".join(b"1:%d:A:G\n" % (2_800_001 + 16 * i) for i in range(500))
    frozen, fresh = _two_members(rows, (1797536984, 1797536982)), _two_members(rows, (5, 4))
    assert frozen != fresh and len(frozen) == len(fresh), "fixture: only the mtimes differ"
    monkeypatch.setitem(world.FROZEN_VARIANT_REFERENCE, "sparse", (
        (1797536984, 1797536982), hashlib.sha256(frozen).hexdigest()))
    return fresh, frozen


def test_a_fresh_world_s_variant_reference_is_stamped_with_the_frozen_mtimes(
    tmp_path: Path, frozen_reference: tuple[bytes, bytes],
) -> None:
    """The two members' wall-clock mtimes are the only bytes a fresh extraction changes:
    stamped with the frozen world's, its file is the frozen file, byte for byte (#592)."""
    from benchmarks._hybrid_world import stamp_frozen_variant_reference

    fresh, frozen = frozen_reference
    path = tmp_path / "world.variant-ref.tsv.gz"
    path.write_bytes(fresh)
    stamp_frozen_variant_reference(path, "sparse")
    assert path.read_bytes() == frozen
    # A world the baseline does not hold is left as extraction wrote it.
    path.write_bytes(fresh)
    stamp_frozen_variant_reference(path, "tiny")
    assert path.read_bytes() == fresh


def _renamed(data: bytes) -> bytes:
    return data.replace(b"member.000000.tsv\x00", b"member.000001.tsv\x00", 1)


@pytest.mark.parametrize(("spoil", "refused"), [
    # Another row: the content changed, not just the mtimes.
    (lambda fresh: _two_members(b"1:9:A:G\n" * 500, (5, 4)), "SHA-256"),
    # One member, or three.
    (lambda fresh: _member(b"alid\n", 5), "2 gzip members"),
    (lambda fresh: fresh + _member(b"x\n", 5, "member.000000.tsv"), "2 gzip members"),
    # A member named otherwise, or a header flag beyond its name.
    (_renamed, "header"),
    (lambda fresh: fresh[:3] + bytes([fresh[3] | 0x10]) + fresh[4:], "header"),
    # A truncated member: its deflate stream or trailer cut short.
    (lambda fresh: fresh[:-3], "member"),
])
def test_any_other_change_to_a_frozen_world_s_variant_reference_is_refused(
    tmp_path: Path, frozen_reference: tuple[bytes, bytes], spoil: Any, refused: str,
) -> None:
    from benchmarks._hybrid_world import stamp_frozen_variant_reference

    fresh, _ = frozen_reference
    path = tmp_path / "world.variant-ref.tsv.gz"
    spoiled = spoil(fresh)
    path.write_bytes(spoiled)
    with pytest.raises(SystemExit, match=refused):
        stamp_frozen_variant_reference(path, "sparse")
    assert path.read_bytes() == spoiled, "a refused file is left as it was"


def test_the_frozen_variant_reference_table_is_the_frozen_baseline_s(frozen_text: str) -> None:
    """Each frozen world's pinned digest is the one its frozen manifests record."""
    from benchmarks._hybrid_world import FROZEN_VARIANT_REFERENCE

    worlds = _frozen(frozen_text)["workloads"]
    assert sorted(FROZEN_VARIANT_REFERENCE) == sorted(worlds)
    for name, (mtimes, sha) in FROZEN_VARIANT_REFERENCE.items():
        manifest = worlds[name]["reference"]["manifests"]["root"]
        assert manifest["provenance"]["build_inputs"]["variant_reference_sha256"] == sha, name
        assert len(mtimes) == 2 and all(isinstance(m, int) for m in mtimes)


def _crossover_criteria(**rows: tuple[float, float, bool, list[str]]) -> dict[str, Any]:
    """A `compare --ticket 593` report's criteria: per crossover world and worker count, its
    candidate median, target, whether met and its inconclusive loads."""
    return {"refused": [], "criteria": {
        f"{world} at {workers} worker(s)": {
            "baseline_median_s": round(target / 0.9, 3), "candidate_median_s": candidate,
            "target_s": target, "met": met, "inconclusive": apart,
        }
        for key, (candidate, target, met, apart) in rows.items()
        for world, workers in [key.rsplit("_", 1)]
    }}


def test_a_criterion_met_only_on_the_eliminated_pre_pass_is_not_met() -> None:
    """#593 may take no credit for the Overflow N pre-pass it eliminated (#593 review): the
    frozen code (9b4a1129) read the Overflow's `n` plane before its Dense pass, inside
    `dense_pass.other`, which the combined finalisation counts. `charged_593` charges the
    pre-pass's worst measured duration on the world back to the candidate's median and holds
    it to the same target: met with room for it stays met, met only by it is not, and an
    inconclusive load or a miss stays so. A world with no pre-pass measured is refused,
    never charged nothing."""
    comparison = _crossover_criteria(
        sparse_1=(33.0, 36.0, True, []),
        sparse_2=(34.0, 36.0, True, []),
        dense_1=(35.0, 36.0, False, ["dense at 1 worker(s): median loadavg_end 6.8 against"]),
        dense_2=(37.0, 36.0, False, []),
    )
    prepass = {"issue": 593, "kind": "frozen_prepass",
               "worlds": {"sparse": {"max_s": 2.5}, "dense": {"max_s": 0.5}}}
    report = bench.charged_593(comparison, prepass)
    judged = report["criteria"]
    assert judged["sparse at 1 worker(s)"]["charged_s"] == 35.5
    assert judged["sparse at 1 worker(s)"]["met"] is True
    assert judged["sparse at 2 worker(s)"]["charged_s"] == 36.5
    assert judged["sparse at 2 worker(s)"]["met"] is False
    assert judged["dense at 1 worker(s)"]["charged_s"] == 35.5
    assert judged["dense at 1 worker(s)"]["met"] is False
    assert report["met_only_on_prepass"] == ["sparse at 2 worker(s)"]
    assert report["inconclusive"] == ["dense at 1 worker(s)"]
    assert report["missed"] == [
        "sparse at 2 worker(s)", "dense at 1 worker(s)", "dense at 2 worker(s)"]
    assert report["met"] == ["sparse at 1 worker(s)"]
    with pytest.raises(SystemExit, match="no frozen pre-pass measured for dense"):
        bench.charged_593(comparison, {**prepass, "worlds": {"sparse": {"max_s": 2.5}}})
    del comparison["criteria"]["dense at 2 worker(s)"]
    with pytest.raises(SystemExit, match="judges no dense at 2 worker"):
        bench.charged_593(comparison, prepass)
    with pytest.raises(SystemExit, match="refused"):
        bench.charged_593({**_crossover_criteria(), "refused": ["x"]}, prepass)


def test_the_frozen_pre_pass_is_timed_as_the_frozen_code_ran_it() -> None:
    """The pre-pass is timed as 9b4a1129's `_complete_dense_component` ran it: the Overflow's
    floors, then its largest stored N, from the source, each repetition; charged at its
    worst. Its code is the frozen baseline's own, refused by fingerprint otherwise: the
    candidate's code has no such pass to time."""
    calls: list[tuple[str, Path]] = []

    def floors_of(source: Path) -> None:
        calls.append(("floors", source))

    def largest_of(source: Path) -> dict[int, float]:
        calls.append(("largest", source))
        return {0: 10.0, 3: 7.0}

    timed = bench.time_frozen_prepass(Path("source.opengwasdb"), 3, floors_of, largest_of)
    assert calls == [("floors", Path("source.opengwasdb")),
                     ("largest", Path("source.opengwasdb"))] * 3
    assert len(timed["reps_s"]) == 3 and timed["max_s"] == max(timed["reps_s"]) >= 0
    assert timed["n_largest"] == 2
    with pytest.raises(SystemExit, match="not the frozen baseline's code"):
        bench.frozen_prepass_functions()
