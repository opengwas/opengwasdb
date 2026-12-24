"""The worker-scaling report cannot claim a worker count, a knee or a figure its record
and logs do not show (#594).

`benchmarks/hybrid_worker_scaling.py` runs nothing; it reads a harness record and its
logs. The fixture is #593's committed final record; each run's log is written here from
lines the package logs verbatim (#593's `sparse-w2-r0-complete.log`), its request and pool
sizes substituted, beside the run's own ``<tag>.json`` as the harness writes it.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks import benchmark_hybrid_finalisation as bench
from benchmarks import hybrid_worker_scaling as scaling

_RECORD = Path(__file__).resolve().parents[1] / (
    "docs/benchmark-output/opengwasdb_593_hybrid_finalisation_final_candidate.json")

_LOG = """\
Running reference completion across 48 LD blocks (n_workers={n})...
2026-12-20 04:53:50 INFO opengwasdb.encoding.memory: Checkpoint merge: {merge} of {pool} \
worker(s); a checkpoint of up to 0 MiB is 512 MiB a worker and 0 MiB of results held by the \
parent, beside the parent's 596 MiB, against a budget of 203296 MiB
2026-12-20 04:53:50 INFO opengwasdb.encoding.memory: Band write: {band} of {pool} worker(s); \
a 200,000-row band of 32 Analyses is 4242 MiB a worker and 0 MiB of results held by the \
parent, beside the parent's 566 MiB, against a budget of 203311 MiB
2026-12-20 04:53:58 INFO opengwasdb.layouts.dense.complete: Band write: 3/3 — elapsed 7s, ETA 0s
2026-12-20 04:53:58 INFO opengwasdb.layouts.dense.top_hits: Top-hit index: scanning 549216 \
variants over 32 Analyses (n_workers={n}, 250000 rows per band, 1073741824-byte \
decoded-band budget)
2026-12-20 04:53:58 INFO opengwasdb.encoding.memory: Top-hit scan: {scan} of {pool} \
worker(s); a 250,000-row band of 32 Analyses is 1244 MiB a worker and 885 MiB of results \
held by the parent, beside the parent's 568 MiB, against a budget of 203397 MiB
"""
#: A one-worker run's log: `pool_workers` returns before it logs, so no pool line.
_SERIAL = """\
Running reference completion across 48 LD blocks (n_workers=1)...
2026-12-20 04:51:20 INFO opengwasdb.layouts.dense.complete: Band write: 3/3 — elapsed 9s, ETA 0s
2026-12-20 04:51:30 INFO opengwasdb.layouts.dense.top_hits: Top-hit index: scanning 549216 \
variants over 32 Analyses (n_workers=1, 250000 rows per band, 1073741824-byte \
decoded-band budget)
"""


@pytest.fixture(scope="module")
def recorded() -> dict[str, Any]:
    record: dict[str, Any] = json.loads(_RECORD.read_text())
    # The fixture is meaningful: the #591 protocol, every world, accepted as it stands.
    assert record["workers"] == [1, 2] and record["reps"] == 3
    assert sorted(record["workloads"]) == ["dense", "no-crossover", "sparse"]
    assert bench.baseline_problems(record) == []
    return record


def _logs(record: dict[str, Any], into: Path, **pools: int) -> Path:
    """Each run's log and ``<tag>.json``; ``pools`` overrides an actual pool size
    (``band``, ``merge``, ``scan``) or the request it is capped at (``pool``) at every
    multi-worker run."""
    into.mkdir()
    for name, found in record["workloads"].items():
        for run_ in found["runs"]:
            n, tag = run_["n_workers"], f"{name}-w{run_['n_workers']}-r{run_['rep']}"
            sizes = {"band": n, "merge": n, "scan": n, "pool": n, **pools}
            text = _SERIAL if n == 1 else _LOG.format(n=n, **sizes)
            (into / f"{tag}-complete.log").write_text(text)
            own = {k: v for k, v in run_["complete"].items() if k != "invocation"}
            (into / f"{tag}.json").write_text(json.dumps(own))
    return into


def _executed(report: dict[str, Any], name: str = "sparse") -> dict[str, Any]:
    found: dict[str, Any] = report["executed"]["workloads"][name]
    return found


def test_the_593_record_gives_measured_figures_and_no_knee_from_two_settings(
    recorded: dict[str, Any], tmp_path: Path,
) -> None:
    report = scaling.report(recorded, _logs(recorded, tmp_path / "logs"))
    assert report["refused"] == [] and report["executed"]["workers"] == [1, 2]
    assert report["plan"]["pending"] == [4, 8, 16, 32]
    assert report["plan"]["status"].startswith("not run")
    sparse = _executed(report)
    assert sparse["same_answers"] and sparse["load"] == []
    assert sparse["scaling"] == {"knee": None,
                                 "why": "2 measured setting(s): a knee needs three"}
    # The one-against-two comparison is kept: medians 103.046 s and 77.965 s.
    assert sparse["throughput"]["2"] == {"total_s_median": 77.965, "speedup_vs_1": 1.322}
    two = sparse["settings"]["2"]
    assert two["attributed"] and two["unavailable"] == []
    assert two["scheduling"]["LD blocks"]["capacity"] == [2]  # configured, from the request
    # CPU in core equivalents, not rounded up into workers: 78.125634 s over 40.06518 s.
    ld = two["phases"]["dense_pass.ld_blocks"]["worker_core_equivalents"]
    assert ld["min"] == 1.945 and ld["max"] == 1.95


def test_capacity_is_the_logged_one_not_the_request(
    recorded: dict[str, Any], tmp_path: Path,
) -> None:
    report = scaling.report(recorded, _logs(recorded, tmp_path / "logs", band=1))
    two = _executed(report)["settings"]["2"]
    assert two["scheduling"]["Band write"] == {
        "requested": 2, "capacity": [1], "capped_request": [2], "units": [3]}
    # Workers' core equivalents over a capacity of ONE: run 0's 12.148022 / 7.942005.
    assert two["phases"]["dense_pass.band_write"]["worker_utilisation_of_capacity"][
        "max"] == 1.53


def test_a_missing_log_leaves_capacity_unavailable_and_no_log_is_another_run_s(
    recorded: dict[str, Any], tmp_path: Path,
) -> None:
    logs = _logs(recorded, tmp_path / "logs")
    (logs / "dense-w2-r1-complete.log").unlink()
    report = scaling.report(recorded, logs)
    two = _executed(report, "dense")["settings"]["2"]
    assert report["refused"] == [] and not two["attributed"]
    assert two["unavailable"] == ["dense-w2-r1-complete.log is missing"]
    assert two["scheduling"]["Band write"]["capacity"] == [2, None]
    (logs / "sparse-w2-r0.json").write_text((logs / "sparse-w2-r1.json").read_text())
    refused = scaling.report(recorded, logs)
    assert refused["executed"]["workloads"] == {}
    assert any("another run's" in p for p in refused["refused"])


def test_a_pool_past_its_request_or_a_serial_run_with_worker_cpu_is_refused(
    recorded: dict[str, Any], tmp_path: Path,
) -> None:
    over = scaling.report(recorded, _logs(recorded, tmp_path / "over", band=3))
    assert any("Band write" in p and "exceeds 2" in p for p in over["refused"])
    wider = scaling.report(recorded, _logs(recorded, tmp_path / "wider", pool=3))
    assert any("2 of 3 worker(s)" in p and "exceeds 2" in p for p in wider["refused"])
    record = copy.deepcopy(recorded)
    one = record["workloads"]["sparse"]["runs"][0]
    assert one["n_workers"] == 1
    one["complete"]["phases"]["complete_hybrid/dense_pass/band_write"]["worker_cpu_s"] = 1.5
    one["complete"]["summary"] = bench.summarise(one["complete"]["phases"])
    assert bench.baseline_problems(record) == []  # the harness alone cannot see it
    serial = scaling.report(record, _logs(record, tmp_path / "serial"))
    assert any("reaped 1.5 s of worker CPU at 1" in p for p in serial["refused"])


def test_a_record_the_harness_refuses_gets_no_figures(recorded: dict[str, Any]) -> None:
    record = copy.deepcopy(recorded)
    record["workloads"]["sparse"]["runs"][1]["complete"]["headline"]["total_s"] = 1.0
    report = scaling.report(record, None)
    assert report["executed"]["workloads"] == {} and report["refused"]
    record = copy.deepcopy(recorded)
    record["budget"] = {**bench.BUDGET, "rss_gib": 64.0}
    assert scaling.report(record, None)["executed"]["workloads"] == {}


def _three(recorded: dict[str, Any]) -> dict[str, Any]:
    """#593's sparse world with its two-worker runs again as a four-worker setting."""
    record = copy.deepcopy(recorded)
    record["workers"], record["workloads"] = [1, 2, 4], {
        "sparse": record["workloads"]["sparse"]}
    runs = record["workloads"]["sparse"]["runs"]
    runs += [{**copy.deepcopy(r), "n_workers": 4} for r in runs if r["n_workers"] == 2]
    assert scaling.record_problems(record) == []
    return record


def _no_attribution(record: dict[str, Any], logs: Path) -> Path | None:
    (logs / "sparse-w4-r2.json").unlink()
    return logs


def _incomplete_log(record: dict[str, Any], logs: Path) -> Path | None:
    log = logs / "sparse-w4-r0-complete.log"
    log.write_text(log.read_text().split("\n", 1)[1])  # the LD request line gone
    return logs


def _incomplete_pool_line(record: dict[str, Any], logs: Path) -> Path | None:
    log = logs / "sparse-w4-r1-complete.log"
    lines = log.read_text().splitlines(keepends=True)
    log.write_text("".join(x for x in lines if "Band write: 4 of 4" not in x))
    return logs


def _no_logs(record: dict[str, Any], logs: Path) -> Path | None:
    return None


def _busier_host(record: dict[str, Any], logs: Path) -> Path | None:
    for run_ in record["workloads"]["sparse"]["runs"]:
        if run_["n_workers"] == 4:
            run_["complete"]["invocation"]["loadavg_start"][0] *= 10
    return logs


@pytest.mark.parametrize("spoil", [_no_attribution, _incomplete_log, _incomplete_pool_line,
                                   _no_logs, _busier_host])
def test_a_multi_point_record_gives_no_knee_or_recommendation_it_cannot_support(
    recorded: dict[str, Any], tmp_path: Path, spoil: Any,
) -> None:
    record = _three(recorded)
    held = _executed(scaling.report(record, _logs(record, tmp_path / "held")))
    assert held["scaling"]["knee"] == 4 and held["scaling"]["recommended"] == 2
    logs = spoil(record, _logs(record, tmp_path / "logs"))
    found = scaling.report(record, logs)
    assert found["refused"] == []
    spoiled = _executed(found)
    assert spoiled["scaling"]["knee"] is None and "recommended" not in spoiled["scaling"]
    assert "inconclusive" in spoiled["scaling"]["why"]
    assert sorted(spoiled["throughput"]) == ["1", "2", "4"]  # measured, still reported


def test_the_knee_is_the_first_step_inside_the_noise_allowance() -> None:
    def at(*medians: float) -> dict[int, dict[str, Any]]:
        return {n: {"attributed": True, "total_s": {"median": m}}
                for n, m in zip((1, 2, 4, 8), medians, strict=False)}

    assert scaling.knee(at(100.0, 60.0, 55.0), [])["knee"] == 4  # 5 s <= 10% of 60 s
    assert scaling.knee(at(100.0, 60.0, 53.9, 50.0), [])["knee"] == 8
    assert scaling.knee(at(100.0, 60.0, 40.0), []) | {"why": ""} == {
        "knee": None, "recommended": 4, "why": ""}
    assert "recommended" not in scaling.knee(at(100.0, 60.0, 40.0), ["load"])


def test_the_plan_counts_each_phase_s_units_against_every_scaling_count(
    recorded: dict[str, Any], tmp_path: Path,
) -> None:
    report = scaling.report(recorded, _logs(recorded, tmp_path / "logs"))
    ready = report["plan"]["readiness"]["sparse"]
    assert ready["LD blocks"]["units"] == 48 and all(ready["LD blocks"]["enough"].values())
    assert ready["Band write"]["enough"] == {1: True, 2: True, 4: False, 8: False,
                                             16: False, 32: False}
    assert ready["Top-hit scan"]["units"] == 3
    assert ready["Checkpoint merge"]["units"] is None  # not logged, never guessed
