#!/usr/bin/env python3
"""What a Hybrid finalisation record says about worker scaling, and what it cannot (#594).

Reads a record `benchmarks/benchmark_hybrid_finalisation.py run` wrote, and the logs it
wrote beside it; runs nothing. The record is held to the harness's own checks first: the
#591 protocol's record (1 and 2 workers) to `baseline_problems` in full, any other to the
same per-run checks (`_run_problems`: budget, answers, derived figures) with its own
worker counts. A refused record gets no figures.

**Capacity is read, not assumed; processes are never counted.** A run's log is
attributed to it only where the log's ``<tag>.json`` is the run's own record. Each pool's
*configured capacity* is then read from it: the memory scheduler's line (``Band write: A of
B worker(s)``) gives A, against B, the request already capped at the phase's units; the LD
pool's is its logged request, which `run_block_tasks` passes to its fork pool unchanged.
A one-worker run has no pool and logs no line, and must reap no worker CPU. How many
processes or threads actually ran is not recorded: it is unavailable, never inferred from
a request, a capacity or the BLAS settings. An absent or incomplete log leaves the
capacity unavailable, never filled from the request.

**Observed figures** are the harness's exclusive per-phase counters, medians over
repetitions with ranges (`_spread`). CPU is given in core equivalents, CPU seconds over
the phase's wall seconds: the parent's (RUSAGE_SELF) and the reaped workers' apart.
Worker utilisation of capacity divides the workers' core equivalents by the attributed
capacity. ``rchar``/``wchar`` are logical I/O, ``read_bytes``/``write_bytes`` physical;
both already include the ``worker_*`` bytes (`FIELD_SCOPE`), never added to them. Peak tree
RSS and scratch are the invocation's sampled lower bounds. Cache state is not recorded.

**Throughput** (each setting's median total against the fewest workers') is reported
whatever the evidence. **A knee** (the first worker count not faster than the one before
by more than the harness's noise allowance, `CRITERIA`) and the recommendation before it
are given only from three or more settings with capacity attributed in every phase and
repetition and load the harness finds comparable (`_load_problems`); otherwise the
report says why not. The plan for unrun settings is reported apart from what was run.
Usage::

    pixi run -e dev python benchmarks/hybrid_worker_scaling.py RECORD --logs LOGS --out OUT
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from benchmarks import benchmark_hybrid_finalisation as bench
from benchmarks._artifact import write_artifact
from benchmarks._hybrid_world import WORKLOADS, World

#: The harness category each scheduled pool's time is charged to, and the pool's log name.
POOLS = {"dense_pass.ld_blocks": "LD blocks", "dense_pass.merge": "Checkpoint merge",
         "dense_pass.band_write": "Band write", "dense_pass.index": "Top-hit scan"}
_SCHEDULED = re.compile(
    r"INFO opengwasdb\.[\w.]+: (?P<phase>Checkpoint merge|Band write|Top-hit scan): "
    r"(?P<actual>\d+) of (?P<pool>\d+) worker\(s\); a (?P<unit>.+?) is (?P<mib>\d+) MiB a "
    r"worker .* against a budget of (?P<budget>\d+ MiB|unknown)")
_LD = re.compile(r"^Running reference completion across (?P<units>\d+) LD blocks "
                 r"\(n_workers=(?P<requested>\d+)\)", re.M)
_BANDS = re.compile(r"Band write: \d+/(?P<units>\d+) ")
_SCAN = re.compile(r"Top-hit index: scanning (?P<rows>\d+) variants over \d+ Analyses "
                   r"\(n_workers=\d+, (?P<band>\d+) rows per band")
UNAVAILABLE = {
    "processes": "not recorded: how many worker processes ran at once; capacity is the "
                 "pool's configured size, CPU is in core equivalents",
    "threads": "not recorded: BLAS and OpenMP at one thread limit those libraries only; "
               "other native code may run threads of its own",
    "process_limits": "RLIMIT_NPROC and CPU affinity are not recorded",
    "merge_units": "not logged: the merge line gives the pool, capped at its checkpoints",
    "per_worker_rss": "not recorded: the tree RSS sums the parent and its workers",
    "cache_state": "not recorded: nothing drops or reads the page cache; physical read "
                   "counters alone do not show it",
}


def record_problems(record: dict[str, Any]) -> list[str]:
    """The harness's own refusals: `baseline_problems` for the #591 protocol's record,
    else its per-run checks at the record's worker counts, each in `SCALING_WORKERS`."""
    if record.get("workers") == list(bench.PROTOCOL["workers"]):
        return bench.baseline_problems(record)
    problems = [f"NaN or Infinity at {path}" for path in bench._nonfinite(record)[:5]]
    for key, wanted in (("issue", 591), ("thread_env", bench.THREAD_ENV),
                        ("budget", bench.BUDGET), ("sampling", bench.SAMPLING)):
        if record.get(key) != wanted:
            problems.append(f"{key} {record.get(key)!r}, expected {wanted!r}")
    workers, reps = record.get("workers") or [], record.get("reps")
    if not workers or len(set(workers)) != len(workers) or not set(workers) <= set(
            bench.SCALING_WORKERS) or not isinstance(reps, int) or reps < 1:
        problems.append(f"workers {workers!r} x reps {reps!r} is not a scaling protocol")
        return problems
    hosts = {json.dumps([(record.get(m) or {}).get(k) for k in ("host", "cpus", "mem_total")])
             for m in ("machine_before", "machine_after")}
    if len(hosts) != 1:
        problems.append(f"the machine is not one machine throughout: {sorted(hosts)}")
    for name, found in (record.get("workloads") or {}).items():
        w = WORKLOADS.get(name)
        if w is None or found.get("dimensions") != w.record():
            problems.append(f"{name}: not a harness world")
            continue
        ref, answer = found.get("reference") or {}, found.get("reference_sha256")
        problems += [f"{name}: reference: {p}" for p in bench.reference_problems(ref, name)]
        if bench.digest(ref) != answer:
            problems.append(f"{name}: reference_sha256 is not its reference's digest")
        runs = found.get("runs") or []
        covered = sorted((r.get("n_workers"), r.get("rep")) for r in runs)
        if covered != sorted((n, rep) for n in workers for rep in range(reps)):
            problems.append(f"{name}: runs {covered} are not {workers} x {reps} repetitions")
        world = World(Path(), w, Path(), Path(), Path(), Path())
        problems += [f"{name}: {p}" for r in runs for p in bench._run_problems(r, world, answer)]
    return problems


def _ld_capacity(text: str, requested: int, log: str) -> tuple[dict[str, Any], list[str]]:
    """The LD pool's configured capacity: `run_block_tasks` hands the logged request to
    its fork pool unchanged, and runs in the parent at one worker."""
    ld = _LD.findall(text)
    if not ld:
        return {"capacity": None, "unavailable": f"{log}: no LD request line"}, []
    if len(ld) > 1 or int(ld[0][1]) != requested:
        return {}, [f"{log}: LD request {ld}, expected one at {requested}"]
    return {"capacity": requested, "units": int(ld[0][0]),
            "source": "LD request line, passed unchanged to the pool"}, []


def scheduling(run_: dict[str, Any], log: Path, own: Path) -> tuple[dict[str, Any], list[str]]:
    """Each pool's configured capacity in ``run_``, from ``log`` once ``own`` (the log's
    ``<tag>.json``) proves the log is this run's; unavailable where it cannot be read."""
    requested, complete = run_["n_workers"], run_["complete"]
    if not log.exists() or not own.exists():
        return {"unavailable": f"{log.name if not log.exists() else own.name} is missing"}, []
    mine = {k: v for k, v in complete.items() if k != "invocation"}
    if json.loads(own.read_text()) != mine:
        return {}, [f"{own}: not this run's record; its log is another run's"]
    text = log.read_text()
    ld, problems = _ld_capacity(text, requested, log.name)
    out: dict[str, Any] = {"LD blocks": {"requested": requested, **ld}}
    bands, scans = _BANDS.findall(text), _SCAN.findall(text)
    units = {"Band write": int(bands[-1]) if bands else None,
             "Top-hit scan": math.ceil(int(scans[0][0]) / int(scans[0][1])) if scans else None,
             "Checkpoint merge": None}
    for category, phase in list(POOLS.items())[1:]:
        lines = [m for m in _SCHEDULED.finditer(text) if m["phase"] == phase]
        entry: dict[str, Any] = {"requested": requested, "units": units[phase]}
        if len(lines) > 1:
            problems.append(f"{log.name}: {phase} scheduled {len(lines)} times")
        elif lines:
            line = lines[0]
            entry |= {"capacity": int(line["actual"]), "capped_request": int(line["pool"]),
                      "unit": line["unit"], "unit_mib": int(line["mib"]),
                      "memory_budget": line["budget"], "source": "memory scheduler line"}
            if not entry["capacity"] <= entry["capped_request"] <= requested:
                problems.append(f"{log.name}: {phase} {line[0]!r} exceeds {requested}")
        elif requested == 1:  # `pool_workers` logs nothing at one worker: no pool
            entry |= {"capacity": 1, "source": "one worker: no pool, no line"}
            cpu = complete["summary"].get(category, {}).get("worker_cpu_s", 0.0)
            if cpu:
                problems.append(f"{log.name}: {phase} reaped {cpu} s of worker CPU at 1")
        else:
            entry |= {"capacity": None, "unavailable": f"{log.name}: no {phase} line"}
        out[phase] = entry
    return out, problems


def _ratio(rows: list[dict[str, Any]], field: str, per: float = 1.0) -> Any:
    """``field`` over each row's wall time and ``per``, as a spread; unavailable for a
    row without wall time."""
    if not all(row.get("wall_s") for row in rows):
        return "unavailable: a repetition has no wall time in this phase"
    return bench._spread([row.get(field, 0.0) / (row["wall_s"] * per) for row in rows])


def _setting(runs: list[dict[str, Any]], scheduled: list[dict[str, Any]]) -> dict[str, Any]:
    """One worker count's figures across its repetitions."""
    out: dict[str, Any] = {"reps": len(runs), "phases": {}, "scheduling": {}}
    for category in sorted({c for r in runs for c in r["complete"]["summary"]}):
        rows = [r["complete"]["summary"].get(category, {}) for r in runs]
        out["phases"][category] = {
            **{f: bench._spread([row.get(f, 0.0) for row in rows]) for f in bench._FIELDS},
            "parent_core_equivalents": _ratio(rows, "cpu_s"),
            "worker_core_equivalents": _ratio(rows, "worker_cpu_s")}
    reasons = {s["unavailable"] for s in scheduled if "unavailable" in s}
    for category, phase in POOLS.items():
        found = [s.get(phase) or {} for s in scheduled]
        reasons |= {f["unavailable"] for f in found if "unavailable" in f}
        capacity = sorted({f.get("capacity") for f in found}, key=str)
        out["scheduling"][phase] = {
            "requested": runs[0]["n_workers"], "capacity": capacity,
            "capped_request": sorted({f.get("capped_request") for f in found}, key=str),
            "units": sorted({f.get("units") for f in found}, key=str)}
        rows = [r["complete"]["summary"].get(category, {}) for r in runs]
        out["phases"].setdefault(category, {})["worker_utilisation_of_capacity"] = (
            _ratio(rows, "worker_cpu_s", capacity[0])
            if len(capacity) == 1 and capacity[0] else "unavailable: no attributed capacity")
    head = [r["complete"]["headline"] for r in runs]
    inv = [r["complete"]["invocation"] for r in runs]
    out |= {"total_s": bench._spread([h["total_s"] for h in head]),
            "combined_finalisation_s": bench._spread([h["combined_finalisation_s"]
                                                      for h in head]),
            "ld_pairs_per_s": bench._spread([h["ld_pairs_per_s"] for h in head]),
            "peak_tree_rss_bytes": max(i["peak_tree_rss_bytes"] for i in inv),
            "fewest_rss_samples": min(i["rss_samples"] for i in inv),
            "peak_scratch_bytes": max(i["peak_scratch_bytes"] for i in inv),
            "answers": sorted({r["reference_sha256"] for r in runs}),
            "attributed": all(None not in s["capacity"] for s in out["scheduling"].values()),
            "unavailable": sorted(reasons)}
    return out


def throughput(settings: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Each measured setting's median total against the fewest workers' (a measured
    ratio of medians, whatever the scheduling evidence; it names no knee)."""
    base = settings[min(settings)]["total_s"]["median"]
    return {str(n): {"total_s_median": s["total_s"]["median"],
                     "speedup_vs_" + str(min(settings)): round(base / s["total_s"]["median"], 3)}
            for n, s in sorted(settings.items())}


def knee(settings: dict[int, dict[str, Any]], loads: list[str]) -> dict[str, Any]:
    """Where adding workers stops helping, and the count before it, or why neither can be
    said: fewer than three settings, a setting without attributed capacity in every
    phase and repetition, or load the harness finds incomparable."""
    counts = sorted(settings)
    if len(counts) < 3:
        return {"knee": None, "why": f"{len(counts)} measured setting(s): a knee needs three"}
    unattributed = [n for n in counts if not settings[n]["attributed"]]
    if unattributed or loads:
        return {"knee": None, "why": f"inconclusive: capacity unattributed at {unattributed}, "
                                     f"load not comparable: {loads}"}
    for before, after in zip(counts, counts[1:], strict=False):
        prior, now = (settings[n]["total_s"]["median"] for n in (before, after))
        allowed = max(bench.CRITERIA["regression_fraction"] * prior,
                      bench.CRITERIA["regression_s"])
        if prior - now <= allowed:
            return {"knee": after, "recommended": before,
                    "why": f"{after} workers' median {now:.3f} s is not faster than {before}'s "
                           f"{prior:.3f} s by more than {allowed:.3f} s"}
    return {"knee": None, "recommended": counts[-1],
            "why": "every measured step helped: scaling past the largest is unmeasured"}


def _workload(name: str, runs: list[dict[str, Any]], logs: Path | None,
              refused: list[str]) -> dict[str, Any]:
    """One world's executed settings, their throughput and knee."""
    by_count = {}
    for n in sorted({r["n_workers"] for r in runs}):
        mine, scheduled = [r for r in runs if r["n_workers"] == n], []
        for r in mine:
            tag = f"{name}-w{n}-r{r['rep']}"
            if logs is None:
                scheduled.append({"unavailable": "no logs given"})
                continue
            found, problems = scheduling(r, logs / f"{tag}-complete.log", logs / f"{tag}.json")
            refused += problems
            scheduled.append(found)
        by_count[n] = _setting(mine, scheduled)
    first = [r for r in runs if r["n_workers"] == min(by_count)]
    loads = [p for n in by_count if n != min(by_count) for p in bench._load_problems(
        first, [r for r in runs if r["n_workers"] == n], f"{name} w{n}")]
    answers = {a for s in by_count.values() for a in s["answers"]}
    return {"settings": {str(n): s for n, s in by_count.items()},
            "same_answers": len(answers) == 1, "load": loads,
            "throughput": throughput(by_count), "scaling": knee(by_count, loads)}


def readiness(executed: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per world and phase: the units its logs show, and at each `SCALING_WORKERS` count
    whether there are at least as many units as workers (None where not logged)."""
    out: dict[str, dict[str, Any]] = {}
    for name, found in executed.items():
        phases = next(iter(found["settings"].values()))["scheduling"]
        for phase, entry in phases.items():
            units = [u for u in entry["units"] if u is not None]
            out.setdefault(name, {})[phase] = {
                "units": units[0] if len(units) == 1 else None,
                "enough": {n: (units[0] >= n if len(units) == 1 else None)
                           for n in bench.SCALING_WORKERS}}
    return out


def report(record: dict[str, Any], logs: Path | None) -> dict[str, Any]:
    """The scaling report of ``record`` and its ``logs``: what was executed, apart from
    the plan for what was not; figures only for a record the harness's checks accept."""
    refused = record_problems(record)
    measured = sorted(set(record.get("workers") or []))
    out: dict[str, Any] = {
        "issue": 594, "record_commit": record.get("commit"), "refused": refused,
        "thread_env": record.get("thread_env"), "budget": record.get("budget"),
        "machine": record.get("machine_before"), "unavailable": UNAVAILABLE,
        "approves": "nothing: a report of measured figures, not a speedup or production claim",
        "executed": {"workers": measured, "workloads": {}},
    }
    if not refused:
        out["executed"]["workloads"] = {
            name: _workload(name, found["runs"], logs, out["refused"])
            for name, found in record["workloads"].items()}
    if out["refused"]:
        out["executed"]["workloads"] = {}
    out["plan"] = {
        "status": "not run: pending an approved resource budget; the two-worker limit stands",
        "pending": [n for n in bench.SCALING_WORKERS if n not in measured],
        "readiness": readiness(out["executed"]["workloads"])}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("record", type=Path, help="a `run` record")
    parser.add_argument("--logs", type=Path, help="the run's --logs; omitted: unavailable")
    parser.add_argument("--out", type=Path, required=True, help="must not exist")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: a report is written fresh")
    scaled = report(json.loads(args.record.read_text()), args.logs)
    write_artifact(args.out, scaled)
    for name, found in scaled["executed"]["workloads"].items():
        for n, s in found["settings"].items():
            print(f"{name} w{n}: total median {s['total_s']['median']} s, capacity "
                  f"{ {p: e['capacity'] for p, e in s['scheduling'].items()} }, peak RSS "
                  f"{s['peak_tree_rss_bytes'] / 2**30:.2f} GiB")
        print(f"{name}: throughput {found['throughput']}; {found['scaling']['why']}")
    print(f"plan, {scaled['plan']['status']}: {scaled['plan']['pending']}; it approves nothing")
    if scaled["refused"]:
        raise SystemExit("\n".join(scaled["refused"][:40]))


if __name__ == "__main__":
    main()
