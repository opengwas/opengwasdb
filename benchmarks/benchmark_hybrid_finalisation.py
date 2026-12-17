#!/usr/bin/env python3
"""Where Hybrid finalisation spends its time, on a bounded observed-data world (#591).

The 32-worker OGS-00011 completion took 45h 51m; 34h 15m of it, after the first Dense
Top-Hit write, has no internal breakdown. This harness completes the bounded worlds of
`benchmarks/_hybrid_world.py` with the package's own `complete_hybrid_store`, unchanged,
and charges every second, byte, shard write and RSS peak to the operation that spent it.

**Phases, measured.** The completion's own functions are wrapped in place (module
attributes, for the run only; a renamed one stops the harness): the Dense pass's axis, LD
blocks, merge, band write, its Dense Top-Hit build and its finalise; the Overflow read;
mapping and crossover selection; the prior-state read of the cells a fold overwrites;
encoding; each plane's `write_shard_cells`; side-table reads, merges and writes; the `n`
grid; the records; the Dense Top-Hit build after the fold, the Overflow's, the hit counts
and the Variant Index; the Overflow rebuild; the final manifest. Time, CPU, `/proc/self/io`
and shard writes are charged exclusively along the call path, so the phases partition the
run; what no wrapper claims is its path's own time, never dropped. A category takes the
innermost Dense pass label inside the Dense pass, and the after-fold Dense index build owns
what it calls, so moved work is charged once, where it now runs.

**Shard writes** come from the Store's own recorder, `store.arrays.count_shard_writes`:
every storage write of this process, by array and shard key, attributed to the phase that
made it. #592's seam is `write_shard_cells`, which groups a plane's cells by shard, reads
each touched shard's band, patches it and writes it whole; the harness times that call per
plane (grouping included) and counts its writes and bytes per array. How many coordinates
it compares is not observable without editing it, so it is not reported. Writes a forked
Dense pass worker makes (two or more workers) are its own process's and are not counted;
its block I/O is, as `worker_write_bytes`.

**Bounded invocations.** World setup, each measured completion and each reference run in
their own interpreter (BLAS at one thread, `TMPDIR` inside the invocation's directory).
The parent samples the child's process tree RSS every 5 ms and its directory's apparent
bytes every 0.25 s, and kills the process group the moment either passes its budget or
the invocation passes 300 s. A peak shorter than a sampling interval can be missed: peaks
are lower bounds, the sample counts are recorded beside them. The tree RSS counts a page
two forks share in each, so it can exceed the memory in use, never fall short of it.

**The reference** each completion is held to, computed in its own invocation: `validate`
and `check-observed-view` must both pass; every probe of the world must hold the literal
answer worked from the world's formulas (``PROBES``); and the decoded result is recorded:
every array's metadata (ADR 0080's) and a digest of its decoded values, the `.npy`
tables' values, `analyses.tsv`'s rows, `variants.tsv.gz`'s text, the ordered
`completion_quality` rows through `ReleaseIndex`, both manifests but for `created_at`
(the run's paths spelt ``<world>`` and ``<release>``), and each Analysis's Top-Hit Counts.
Every run's reference must pass and equal every other's, at every worker count.

Linux only: `/proc/<pid>/statm`, `/proc/<pid>/task/<pid>/children`, `/proc/self/io`,
`/proc/meminfo` and `os.getloadavg`, checked before anything runs. Usage::

    pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py run \\
        --work WORK --workers 1 2 --reps 3 --out OUT.json
    pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py compare \\
        BASELINE.json CANDIDATE.json --ticket 592 --out COMPARISON.json

`run` refuses an `--out` or `--logs` that exists; each run's directory is new under
`WORK/runs/<stamp>` and its release is deleted once its reference is taken
(`--keep-releases` keeps them); worlds under `WORK/worlds` are reused only after
`_hybrid_world.verify_world` reads every file again. `compare` holds a candidate to the
baseline's answers and to the criteria of #591's ruling (``CRITERIA``).
"""

from __future__ import annotations

import argparse
import functools
import gzip
import hashlib
import json
import math
import os
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks._artifact import commit, tree_fingerprint, write_artifact
from benchmarks._hybrid_world import WORKLOADS, World, build_world, not_imputed, verify_world
from benchmarks._rss import PeakSampler, tree_rss_bytes

#: BLAS pools pinned so a worker count is the only parallelism (the `test` task's setting).
THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
#: The budget every invocation must stay inside (#591), enforced while it runs.
BUDGET = {"rss_gib": 4.0, "scratch_gib": 4.0, "seconds_per_invocation": 300}
#: How often the parent reads a child's tree RSS and its directory's bytes, in seconds.
SAMPLING = {"rss_s": 0.005, "scratch_s": 0.25, "phase_rss_s": 0.005}
_GIB = 1024**3
#: The worlds a crossover criterion is judged on: the control has no crossovers.
CROSSOVER_WORLDS = ("sparse", "dense")


def require_linux() -> None:
    """Stop before anything runs where a measurement this harness reports cannot be taken."""
    pid = os.getpid()
    for path in ("/proc/self/io", "/proc/self/statm", f"/proc/{pid}/task/{pid}/children",
                 "/proc/meminfo"):
        if not Path(path).exists():
            raise SystemExit(f"{path} is missing: this harness reads Linux procfs")


# ── the ledger ─────────────────────────────────────────────────────────────────────


def _proc_io() -> dict[str, int]:
    with open("/proc/self/io") as handle:
        fields = dict(line.split(": ") for line in handle.read().splitlines())
    return {key: int(fields[key]) for key in ("rchar", "wchar", "read_bytes", "write_bytes")}


_FIELDS = (
    "wall_s", "cpu_s", "worker_cpu_s", "rchar", "wchar", "read_bytes", "write_bytes",
    "worker_read_bytes", "worker_write_bytes", "shard_writes", "shard_write_bytes",
)


class Ledger:
    """Exclusive charges per call path, counters, per-path RSS peaks, and each recorded
    shard write's phase. ``writes`` is the Store recorder's list of ``(key, bytes)``,
    or an empty list where nothing records; ``clock`` the wall clock."""

    def __init__(
        self, writes: list[tuple[str, int]] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.writes: list[tuple[str, int]] = [] if writes is None else writes
        self.clock = clock
        self.stack: list[tuple[str, np.ndarray, list[np.ndarray]]] = []
        self.exclusive: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(_FIELDS)))
        self.calls: dict[str, int] = defaultdict(int)
        self.peak_rss: dict[str, int] = defaultdict(int)
        self.counters: dict[str, int] = defaultdict(int)
        #: ``(writes recorded so far, the path from then on)`` at every phase boundary.
        self.marks: list[tuple[int, str]] = [(0, "(outside)")]
        self._seen = 0
        self._bytes = 0
        self.rss_samples = 0

    def path(self) -> str:
        return "/".join(label for label, _, _ in self.stack) or "(outside)"

    def _snapshot(self) -> np.ndarray:
        """Every cumulative quantity a phase is charged, as one vector (`_FIELDS`)."""
        me = resource.getrusage(resource.RUSAGE_SELF)
        kids = resource.getrusage(resource.RUSAGE_CHILDREN)
        io = _proc_io()
        count = len(self.writes)
        self._bytes += sum(size for _, size in self.writes[self._seen:count])
        self._seen = count
        return np.array([
            self.clock(), me.ru_utime + me.ru_stime, kids.ru_utime + kids.ru_stime,
            io["rchar"], io["wchar"], io["read_bytes"], io["write_bytes"],
            kids.ru_inblock * 512, kids.ru_oublock * 512, count, self._bytes,
        ], dtype=np.float64)

    @contextmanager
    def phase(self, label: str) -> Iterator[None]:
        self.stack.append((label, self._snapshot(), []))
        path = self.path()
        self.marks.append((len(self.writes), path))
        try:
            yield
        finally:
            _, started, children = self.stack.pop()
            inclusive = self._snapshot() - started
            self.exclusive[path] += inclusive - sum(children, np.zeros(len(_FIELDS)))
            self.calls[path] += 1
            if self.stack:
                self.stack[-1][2].append(inclusive)
            self.marks.append((len(self.writes), self.path()))

    def _observe_rss(self, value: float) -> None:
        path = self.path()
        self.peak_rss[path] = max(self.peak_rss[path], int(value))

    @contextmanager
    def sampling(self) -> Iterator[None]:
        """This process tree's RSS every 5 ms, its peak charged to the path running."""
        pid = os.getpid()
        sampler = PeakSampler(lambda: tree_rss_bytes(pid), SAMPLING["phase_rss_s"],
                              observe=self._observe_rss)
        with sampler:
            yield
        self.rss_samples = sampler.samples

    def writes_by_path(self) -> dict[str, dict[str, dict[str, int]]]:
        """``path -> array -> {writes, shards, bytes}``: each recorded write charged to the
        path that was running when the Store made it; metadata writes left out."""
        from opengwasdb.store.arrays import array_key_of_store_key

        out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        bounds = [*self.marks, (len(self.writes), "(outside)")]
        for (start, path), (stop, _) in zip(bounds, bounds[1:], strict=False):
            for key, size in self.writes[start:stop]:
                array = array_key_of_store_key(key)
                if array is None:
                    continue
                entry = out[path].setdefault(array, {"writes": 0, "shards": set(), "bytes": 0})
                entry["writes"] += 1
                entry["shards"].add(key)
                entry["bytes"] += size
        return {
            path: {a: {**e, "shards": len(e["shards"])} for a, e in sorted(arrays.items())}
            for path, arrays in sorted(out.items())
        }

    def report(self) -> dict[str, Any]:
        phases = {
            path: {
                "calls": self.calls[path],
                **{f: round(float(v), 6)
                   for f, v in zip(_FIELDS, self.exclusive[path], strict=True)},
                "peak_rss_bytes": self.peak_rss.get(path, 0),
            }
            for path in sorted(self.exclusive)
        }
        return {
            "phases": phases,
            "peak_rss_bytes": max(self.peak_rss.values(), default=0),
            "rss_samples": self.rss_samples,
            "counters": dict(sorted(self.counters.items())),
            "shard_writes_by_path": self.writes_by_path(),
        }


# ── what is wrapped ────────────────────────────────────────────────────────────────

_HYBRID = "opengwasdb.layouts.hybrid.complete"
_DENSE = "opengwasdb.layouts.dense.complete"

#: ``(module, attribute, label, category)``: the completion's own functions, wrapped in
#: place for one run. ``attribute`` may name a method as ``Class.method``. The category is
#: #591's acceptance criteria's: what the operation is, wherever it is called from.
WRAPPED: tuple[tuple[str, str, str, str], ...] = (
    (_HYBRID, "_carry_admission_counts", "admission_counts", "setup"),
    (_HYBRID, "_complete_dense_component", "dense_pass", "dense_pass.other"),
    (_DENSE, "_build_union_axis", "axis", "dense_pass.axis"),
    (_DENSE, "_complete_pending_blocks", "ld_blocks", "dense_pass.ld_blocks"),
    (_DENSE, "_merge_checkpoint_fills", "merge", "dense_pass.merge"),
    (_DENSE, "_write_completed_bands", "band_write", "dense_pass.band_write"),
    (_DENSE, "_finalise_release", "dense_finalise", "dense_pass.finalise"),
    # The Dense pass's own Top-Hit Index and counts, built before the fold (#593).
    (_DENSE, "build_top_hit_indexes", "dense_index_build_first", "dense_pass.index"),
    (_DENSE, "add_hit_counts", "dense_hit_counts_first", "dense_pass.index"),
    (_DENSE, "write_analyses_tsv", "dense_analyses_tsv", "dense_pass.finalise"),
    (_HYBRID, "_read_source_overflow", "overflow_read", "prior_reads"),
    (_HYBRID, "_remap_shared_axis", "crossover", "mapping"),
    (_HYBRID, "_stored_crossovers", "selection", "mapping"),
    (_HYBRID, "_Overwritten.read", "prior_state_read", "prior_reads"),
    (_HYBRID, "_fold_panel_crossovers", "fold", "mapping"),
    (_HYBRID, "_write_crossover_cells", "write_cells", "plane_writes"),
    ("opengwasdb.encoding.association_codec", "AssociationCodec.encode", "encode", "encoding"),
    ("opengwasdb.encoding.planes", "write_dense_cells", "write_dense_cells", "plane_writes"),
    ("opengwasdb.encoding.planes", "_merged", "side_table_merge", "side_tables"),
    ("opengwasdb.encoding.planes", "write_exact_table", "side_table_write", "side_tables"),
    # The z overflow, EAF and SE exception tables share their one read.
    ("ogquery.encoding.codec", "SparseExactTable.read", "side_table_read", "side_tables"),
    (_HYBRID, "_fold_exact_se", "se_exact", "plane_writes"),
    (_HYBRID, "_fold_sample_sizes", "n_grid", "n_grid"),
    (_HYBRID, "_publish_crossover_records", "records", "records"),
    # The Dense Top-Hit Index built again after the fold, and its counts (#593).
    (_HYBRID, "build_dense_top_hit_indexes", "dense_index_build_after_fold",
     "indexing.dense_after_fold"),
    (_HYBRID, "_recount_dense_hits", "dense_hit_counts_after_fold",
     "indexing.dense_after_fold"),
    (_HYBRID, "_write_shared_tables_and_overflow", "overflow_rebuild", "overflow_rebuild"),
    (_HYBRID, "write_variant_table", "variant_table", "shared_tables"),
    (_HYBRID, "_carry_collisions", "collisions", "shared_tables"),
    (_HYBRID, "_remapped_overflow_baseline", "baseline", "overflow_rebuild"),
    (_HYBRID, "_remapped_analysis_arrays", "remap", "mapping"),
    ("opengwasdb.layouts.ragged.zarr_csr", "RaggedCSRWriter.add_analysis", "add",
     "overflow_rebuild"),
    ("opengwasdb.layouts.ragged.zarr_csr", "RaggedCSRWriter.flush", "flush",
     "overflow_rebuild"),
    (_HYBRID, "build_variant_index", "variant_index", "indexing.variant_index"),
    (_HYBRID, "_finalize_completed_hybrid", "finalise", "finalise"),
    (_HYBRID, "_write_completed_manifest", "manifest", "finalise"),
    (_HYBRID, "build_ragged_top_hit_indexes", "overflow_index_build", "indexing.overflow"),
    ("opengwasdb.top_hits", "add_hit_counts", "hit_counts", "indexing.hit_counts"),
    (_HYBRID, "write_analyses_tsv", "analyses_tsv", "records"),
    (_HYBRID, "_drop_dense_copies", "drop_copies", "finalise"),
)

#: Each wrapped label's category.
CATEGORY = {label: category for _, _, label, category in WRAPPED}
#: Categories that own every phase they call: the Dense pass (its innermost Dense label)
#: and the after-fold Dense index build, so work they call is charged to them once.
_OWNING = ("dense_pass", "indexing.dense_after_fold")
#: The write path #592 changes, timed per plane.
_SHARD_WRITER = "write_shard_cells"


def _resolve(module: str, attribute: str) -> tuple[Any, str]:
    import importlib

    owner: Any = importlib.import_module(module)
    *parents, name = attribute.split(".")
    for parent in parents:
        owner = getattr(owner, parent)
    return owner, name


def _plane_name(array: Any) -> str:
    return str(getattr(array, "path", None) or getattr(array, "name", "?")).rsplit("/", 1)[-1]


def _timing_shard_writes(ledger: Ledger, original: Callable[..., Any]) -> Callable[..., Any]:
    """`write_shard_cells`, its time charged by plane; its writes are the recorder's."""

    @functools.wraps(original)
    def wrapper(array: Any, *args: Any, **kwargs: Any) -> Any:
        plane = _plane_name(array)
        ledger.counters[f"calls.{_SHARD_WRITER}[{plane}]"] += 1
        with ledger.phase(f"{_SHARD_WRITER}[{plane}]"):
            return original(array, *args, **kwargs)

    return wrapper


def _wrapping(ledger: Ledger, label: str, original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ledger.counters[f"calls.{label}"] += 1
        with ledger.phase(label):
            result = original(*args, **kwargs)
        if label == "selection":
            ledger.counters["crossovers_folded"] += int(np.count_nonzero(result[0]))
            ledger.counters["crossovers_left_out"] += int(np.sum(result[1]))
        return result

    return wrapper


@contextmanager
def instrumented(ledger: Ledger) -> Iterator[None]:
    """Every `WRAPPED` function, and `write_shard_cells` where the fold calls it, charged
    to ``ledger`` for the duration; each restored after, whatever happens."""
    restore: list[tuple[Any, str, Any]] = []
    try:
        for module, attribute, label, _ in WRAPPED:
            owner, name = _resolve(module, attribute)
            original = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
            restore.append((owner, name, original))
            if isinstance(original, classmethod):
                wrapped: Any = classmethod(_wrapping(ledger, label, original.__func__))
            else:
                wrapped = _wrapping(ledger, label, original)
            setattr(owner, name, wrapped)
        for module in ("opengwasdb.encoding.planes", _HYBRID):
            owner, name = _resolve(module, _SHARD_WRITER)
            restore.append((owner, name, getattr(owner, name)))
            setattr(owner, name, _timing_shard_writes(ledger, getattr(owner, name)))
        yield
    finally:
        for owner, name, original in reversed(restore):
            setattr(owner, name, original)


# ── one measured completion ────────────────────────────────────────────────────────


def measure(run: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
    """``run()`` under the ledger, the wrappers and the Store's write recorder; its result
    and the ledger's report, the whole run as the one root phase ``complete_hybrid``."""
    from opengwasdb.store.arrays import count_shard_writes

    with count_shard_writes() as recorder:
        ledger = Ledger(recorder.writes)
        with ledger.sampling(), instrumented(ledger), ledger.phase("complete_hybrid"):
            result = run()
    return result, ledger.report()


def complete_once(world: World, destination: Path, n_workers: int) -> dict[str, Any]:
    """Complete ``world``'s source to ``destination``: the measurement."""
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

    result, report = measure(lambda: complete_hybrid_store(
        world.source, destination, PanelSource(world.panel),
        CompletionOptions(n_workers=n_workers),
        byte_genome=world.genome, dbsnp=world.dbsnp, not_imputed=not_imputed(world.workload),
    ))
    report["result"] = {
        key: getattr(result, key) for key in (
            "n_variants", "n_analyses", "n_panel", "n_off_panel", "n_overflow", "n_imputed",
            "n_below_floor",
        )
    }
    report["summary"] = summarise(report["phases"])
    report["shard_writes"] = shard_writes_by_category(report["shard_writes_by_path"])
    report["headline"] = headline(report, world)
    return report


def category_of(path: str) -> str:
    """The category a path's own charge belongs to: its innermost wrapped label's, unless an
    owning label (`_OWNING`) encloses it; the root's own time is ``unattributed``."""
    labels = path.split("/")
    for label in reversed(labels):
        category = CATEGORY.get(label, "")
        if category.startswith(_OWNING[1]):
            return category
    if "dense_pass" in labels:
        return next(
            CATEGORY[label] for label in reversed(labels)
            if CATEGORY.get(label, "").startswith(_OWNING[0])
        )
    label = labels[-1]
    if label.startswith(f"{_SHARD_WRITER}["):
        return "plane_writes"
    if label in ("complete_hybrid", "(outside)"):
        return "unattributed"
    return CATEGORY[label]


def summarise(phases: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Phase charges summed by category (`category_of`)."""
    out: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for path, charge in phases.items():
        for field in _FIELDS:
            out[category_of(path)][field] += charge[field]
    return {k: {f: round(v, 6) for f, v in fields.items()} for k, fields in sorted(out.items())}


def shard_writes_by_category(
    by_path: dict[str, dict[str, dict[str, int]]],
) -> dict[str, dict[str, dict[str, int]]]:
    """Recorded shard writes summed by category and array."""
    out: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
    for path, arrays in by_path.items():
        for array, entry in arrays.items():
            total = out[category_of(path)].setdefault(
                array, {"writes": 0, "shards": 0, "bytes": 0})
            for key in total:
                total[key] += entry[key]
    return {c: dict(sorted(a.items())) for c, a in sorted(out.items())}


#: The categories before the Dense output: what `combined_finalisation_s` leaves out.
_BEFORE_OUTPUT = ("dense_pass.axis", "dense_pass.ld_blocks")


def headline(report: dict[str, Any], world: World) -> dict[str, float]:
    """One run's figures a criterion reads. ``combined_finalisation_s`` is everything after
    the LD blocks (the merge, the band write, the Dense pass's finalise and index, the fold
    and every later phase), so work moved into the Dense output is still counted (#591
    ruling); LD throughput is the imputing Analysis-block pairs over the LD block time."""
    summary = report["summary"]
    total = sum(fields["wall_s"] for fields in summary.values())
    ld = summary.get("dense_pass.ld_blocks", {}).get("wall_s", 0.0)
    before = sum(summary.get(c, {}).get("wall_s", 0.0) for c in _BEFORE_OUTPUT)
    w = world.workload
    pairs = w.n_blocks * (w.n_analyses - len(not_imputed(w)))
    counters = report["counters"]
    return {
        "total_s": round(total, 6),
        "ld_blocks_s": round(ld, 6),
        "combined_finalisation_s": round(total - before, 6),
        "ld_pairs_per_s": round(pairs / ld, 3) if ld else 0.0,
        "dense_index_builds": counters.get("calls.dense_index_build_first", 0)
        + counters.get("calls.dense_index_build_after_fold", 0),
        "analyses_tsv_writes": counters.get("calls.dense_analyses_tsv", 0)
        + counters.get("calls.analyses_tsv", 0),
    }


# ── the probes: literal answers, worked from `_hybrid_world`'s formulas ──────────────


@dataclass(frozen=True)
class Probe:
    """One cell and the answer it must hold. ``kind`` is ``observed`` (the source's own
    value: z, SE, EAF, N and its basis, no score), ``imputed`` (a fill: a score in
    (0, 1], N and basis) or ``absent`` (no association). ``component`` is where the
    variant lives: ``dense`` or ``overflow``."""

    case: str
    analysis_id: str
    cpra: str
    kind: str
    component: str = "dense"
    z: float | None = None
    se: float | None = None
    eaf: float | None = None
    n: float | None = None
    n_basis: str | None = None
    #: An exception: z outside the code's range, held exactly, and SE too where the SE
    #: code is a residual one (float16 has no exceptions).
    exact: bool = False


def _observed(case: str, a: str, cpra: str, component: str, z: float, se: float, eaf: float,
              n: float, basis: str, *, exact: bool = False) -> Probe:
    return Probe(case, a, cpra, "observed", component, z, se, eaf, n, basis, exact)


def _probes(
    *, folded: str, fill: tuple[str, str, str], floor: str, failed: tuple[str, str],
    stored: tuple[str, float, float, float, float], exception: tuple[str, str, float, float],
    excluded: tuple[str, float, float, float], control: tuple[str, float, float, float],
    tag: tuple[str, float, float, float], values: dict[str, tuple[float, float, float]],
) -> tuple[Probe, ...]:
    """A world's probes. Its block 0 holds them all: target ``j`` = 10, crossover sites
    ``j`` = 11 and the floor site ``j`` = 7, its first crossover ``j`` = 3 and its control.
    ``folded`` is where a crossover site lives once completed."""
    a_fill, target, crossover = fill
    a_failed, failed_target = failed
    a_stored, n_stored, z_s, se_s, eaf_s = stored
    return (
        Probe("target_filled", a_fill, target, "imputed", n=20000.0, n_basis="analysis_level"),
        _observed("crossover_in_filled_block", a_fill, crossover, folded,
                  *values["crossover_in_filled_block"], 20000.0, "analysis_level"),
        _observed("floor_crossover_in_filled_block", a_fill, floor, folded,
                  *values["floor_crossover_in_filled_block"], 20000.0, "analysis_level"),
        Probe("target_failed", a_failed, failed_target, "absent"),
        _observed("crossover_in_failed_block", a_failed, crossover, folded,
                  *values["crossover_in_failed_block"], 20000.0, "analysis_level"),
        _observed("crossover_with_stored_n", a_stored, crossover, folded, z_s, se_s, eaf_s,
                  n_stored, "stored"),
        Probe("target_filled_beside_stored_n", a_stored, target, "imputed", n=20000.0,
              n_basis="fallback"),
        _observed("crossover_exception", exception[0], exception[1], folded, 150.0,
                  exception[2], exception[3], 20000.0, "analysis_level", exact=True),
        _observed("crossover_of_excluded_analysis", excluded[0], crossover, folded,
                  *excluded[1:], 20000.0, "analysis_level"),
        Probe("target_of_excluded_analysis", excluded[0], target, "absent"),
        _observed("off_panel_control", "a01", control[0], "overflow", *control[1:], 20000.0,
                  "analysis_level"),
        _observed("observed_tag", "a01", tag[0], "dense", *tag[1:], 20000.0, "analysis_level"),
    )


#: Each world's probes. Site ``i`` is at ``2,800,001 + 16 i``; Analysis ``a``'s z there is
#: ``((31 i + 17 a) % 97) / 97 * 12 - 6`` (4 places), EAF ``0.1 + 0.4 k / 8`` with
#: ``k = (7 i + a) % 9``, SE ``1 / sqrt(2 N EAF (1 - EAF))`` (6 places) at N 20,000 or
#: its row's `SS`, ``20,000 - 500 ((i + a) % 7)`` where ``a % 3 == 0``; an exception is
#: z 150 and 20 times that SE. Worked for the sparse world's exception, ``a11`` at
#: ``1:2890049`` (``i`` = 5628): ``k = 39407 % 9 = 5``, EAF 0.35, SE ``1 / sqrt(9100)`` =
#: 0.010483, so 0.20966. Which blocks fill is the fit's (`_hybrid_world`): each world's
#: filled pair was found in a completed release, then held as a literal.
PROBES: dict[str, tuple[Probe, ...]] = {
    "sparse": _probes(
        folded="dense",
        fill=("a17", "1:2890161:A:G", "1:2890177:A:G"), floor="1:2890113:A:G",
        failed=("a04", "1:2890161:A:G"),
        stored=("a21", 19500.0, 4.5155, 0.010127, 0.5),
        exception=("a11", "1:2890049:A:G", 0.20966, 0.35),
        excluded=("a31", 1.5464, 0.016667, 0.1),
        control=("1:2893073:A:G", -3.4021, 0.010911, 0.3),
        tag=("1:2890001:A:G", 4.268, 0.014003, 0.15),
        values={"crossover_in_filled_block": (-3.8969, 0.010911, 0.3),
                "floor_crossover_in_filled_block": (4.7629, 0.011547, 0.25),
                "crossover_in_failed_block": (4.7629, 0.016667, 0.1)},
    ),
    "dense": _probes(
        folded="dense",
        fill=("a02", "1:3200161:A:G", "1:3200177:A:G"), floor="1:3200113:A:G",
        failed=("a04", "1:3200161:A:G"),
        stored=("a03", 18500.0, 2.7835, 0.012006, 0.25),
        exception=("a11", "1:3200049:A:G", 0.33334, 0.1),
        excluded=("a31", 1.6701, 0.010911, 0.3),
        control=("1:3203073:A:G", -3.2784, 0.01, 0.5),
        tag=("1:3200001:A:G", 4.3918, 0.010483, 0.35),
        values={"crossover_in_filled_block": (0.6804, 0.0125, 0.2),
                "floor_crossover_in_filled_block": (-2.6598, 0.014003, 0.15),
                "crossover_in_failed_block": (4.8866, 0.010911, 0.3)},
    ),
    "no-crossover": _probes(
        folded="overflow",
        fill=("a02", "1:2890161:A:G", "1:2890177:A:G"), floor="1:2890113:A:G",
        failed=("a04", "1:2890161:A:G"),
        stored=("a03", 18000.0, 2.6598, 0.010541, 0.5),
        exception=("a11", "1:2890049:A:G", 0.20966, 0.35),
        excluded=("a31", 1.5464, 0.016667, 0.1),
        control=("1:2893073:A:G", -3.4021, 0.010911, 0.3),
        tag=("1:2890001:A:G", 4.268, 0.014003, 0.15),
        values={"crossover_in_filled_block": (0.5567, 0.01005, 0.45),
                "floor_crossover_in_filled_block": (-2.7835, 0.010206, 0.4),
                "crossover_in_failed_block": (4.7629, 0.016667, 0.1)},
    ),
    "tiny": _probes(
        folded="dense",
        fill=("a02", "1:2800561:A:G", "1:2800577:A:G"), floor="1:2800513:A:G",
        failed=("a04", "1:2800561:A:G"),
        stored=("a03", 18000.0, -5.6289, 0.012172, 0.25),
        # a01, block 0's first crossover (i = 28): EAF 0.5, SE 1/100, so 0.2.
        exception=("a01", "1:2800449:A:G", 0.2, 0.5),
        excluded=("a05", -1.4227, 0.010483, 0.35),
        control=("1:2800657:A:G", -2.6598, 0.016667, 0.1),
        tag=("1:2800401:A:G", -4.0206, 0.010483, 0.35),
        values={"crossover_in_filled_block": (4.268, 0.0125, 0.2),
                "floor_crossover_in_filled_block": (0.9278, 0.014003, 0.15),
                "crossover_in_failed_block": (-3.5258, 0.010911, 0.3)},
    ),
}

#: z is `int16_fixed` at scale 1024: a code is within half a step of the source's z.
_Z_HALF_STEP = 1 / 2048
#: The source's own rounding: z is ES / SE of 6 significant figures; SE 6 places.
_SLACK = 1e-4


def _residual_half_step(codec: dict[str, Any]) -> float:
    """How far a decoded SE (in log) or EAF (in logit) can sit from its source: half of
    ``residual_range / 127`` for an `int8_residual` code (spec §6a), float16's relative
    precision for a float16 one."""
    from benchmarks.compare_store_releases import _FLOAT16_LOG_HALF_STEP

    if codec.get("kind") == "int8_residual":
        return float(codec["residual_range"]) / 127 / 2
    if codec.get("kind") == "float16":
        return _FLOAT16_LOG_HALF_STEP
    raise SystemExit(f"no bound for the codec {codec!r}")


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def judge_probe(
    probe: Probe, found: dict[str, Any] | None, component: str | None,
    encoding: dict[str, Any],
) -> list[str]:
    """What is wrong with ``found`` as ``probe``'s answer; empty when nothing is. Each
    check is the probe's literal against the value the Store Reader returned."""
    where = f"{probe.case} ({probe.analysis_id} at {probe.cpra})"
    if probe.kind == "absent":
        return [] if found is None else [f"{where}: holds {found!r}, expected no association"]
    if found is None:
        return [f"{where}: no association, expected {probe.kind}"]
    problems = []

    def require(ok: bool, what: str) -> None:
        if not ok:
            problems.append(f"{where}: {what}")

    require(found.get("association_status") == probe.kind,
            f"status {found.get('association_status')!r}, expected {probe.kind!r}")
    require(component == probe.component, f"in {component}, expected {probe.component}")
    require((found.get("n"), found.get("n_basis")) == (probe.n, probe.n_basis),
            f"N {(found.get('n'), found.get('n_basis'))}, expected {(probe.n, probe.n_basis)}")
    if probe.kind == "imputed":
        r2 = found.get("r2_pred")
        require(r2 is not None and 0 < r2 <= 1, f"score {r2!r}, expected one in (0, 1]")
        require(found.get("z") is not None, "no z")
        return problems
    require(found.get("r2_pred") is None, f"score {found.get('r2_pred')!r}, expected none")
    z, se, eaf = found.get("z"), found.get("se"), found.get("eaf")
    assert probe.z is not None and probe.se is not None and probe.eaf is not None
    if z is None or se is None or eaf is None:
        return [*problems, f"{where}: z, SE or EAF missing: {(z, se, eaf)}"]
    if probe.exact:
        require(math.isclose(z, probe.z, rel_tol=1e-6), f"z {z}, expected exactly {probe.z}")
    else:
        require(abs(z - probe.z) <= _Z_HALF_STEP + _SLACK, f"z {z}, expected {probe.z}")
    # An SE outside a residual code's range is an exact exception; float16 has none.
    if probe.exact and encoding["se"].get("kind") == "int8_residual":
        require(math.isclose(se, probe.se, rel_tol=1e-6), f"SE {se}, expected exactly {probe.se}")
    else:
        bound = _residual_half_step(encoding["se"]) + _SLACK
        require(abs(math.log(se / probe.se)) <= bound, f"SE {se}, expected {probe.se}")
    bound = _residual_half_step(encoding["eaf"]) + _SLACK
    require(abs(_logit(eaf) - _logit(probe.eaf)) <= bound, f"EAF {eaf}, expected {probe.eaf}")
    return problems


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, bytes):
        return value.decode()
    return value


def read_probes(destination: Path, workload: str) -> dict[str, dict[str, Any]]:
    """Each probe's cell as the Store Reader returns it, where it lives, and the problems
    judging it found."""
    from ogquery.release import open_release

    dense_rows = set(np.load(destination / "dense" / "dense_to_shared.npy").tolist())
    encodings = {
        component: json.loads((root / "manifest.json").read_text())["encoding"]
        for component, root in (("dense", destination / "dense"), ("overflow", destination))
    }
    out = {}
    with open_release(destination).query() as query:
        for probe in PROBES[workload]:
            hits = query.lookup([probe.cpra], [probe.analysis_id])
            found = None
            component = None
            if hits.count:
                if hits.count != 1:
                    raise SystemExit(f"{probe.case}: {hits.count} associations for one cell")
                found = {key: _plain(hits[key][0]) for key in hits.keys()}
                component = "dense" if found["variant_index"] in dense_rows else "overflow"
            out[probe.case] = {
                "analysis_id": probe.analysis_id, "cpra": probe.cpra, "kind": probe.kind,
                "component": component, "found": found,
                "problems": judge_probe(probe, found, component,
                                        encodings[component or probe.component]),
            }
    return out


# ── the reference result ───────────────────────────────────────────────────────────


def _values_sha256(values: np.ndarray) -> str:
    data = np.ascontiguousarray(values)
    digest = hashlib.sha256(f"{data.dtype.str}{data.shape}".encode())
    digest.update(data.tobytes())
    return digest.hexdigest()


def _arrays(root: Path) -> dict[str, dict[str, Any]]:
    """Every Zarr array's metadata (`compare_store_releases.discover_arrays`, ADR 0080's
    comparison) and a digest of its decoded values."""
    import zarr

    from benchmarks.compare_store_releases import discover_arrays

    return {
        rel: {**metadata, "values_sha256": _values_sha256(zarr.open_array(root / rel)[...])}
        for rel, metadata in discover_arrays(root).items()
    }


def _scrubbed(value: Any, places: dict[str, str]) -> Any:
    """``value`` with each path of ``places`` spelt as its name, so two runs compare."""
    if isinstance(value, dict):
        return {k: _scrubbed(v, places) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrubbed(v, places) for v in value]
    if isinstance(value, str):
        for path, name in places.items():
            value = value.replace(path, name)
    return value


def _manifest(root: Path, places: dict[str, str]) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest.pop("created_at")
    return dict(_scrubbed(manifest, places))


def _tables(destination: Path) -> dict[str, Any]:
    """The release's tables, decoded: the `.npy` tables' values, `analyses.tsv`'s rows,
    `variants.tsv.gz`'s text and `admission-counts.json`'s content."""
    import csv

    npy = {
        str(path.relative_to(destination)): _values_sha256(np.load(path, allow_pickle=False))
        for path in sorted(destination.rglob("*.npy"))
    }
    with (destination / "analyses.tsv").open(newline="") as handle:
        analyses = list(csv.reader(handle, delimiter="\t"))
    with gzip.open(destination / "variants.tsv.gz", "rb") as handle:
        text = handle.read()
    admission = json.loads((destination / "admission-counts.json").read_text())
    return {
        "npy": npy,
        "analyses_tsv": analyses,
        "variants_tsv": {"lines": text.count(b"\n"), "sha256": hashlib.sha256(text).hexdigest()},
        "admission_counts_sha256": hashlib.sha256(
            json.dumps(admission, sort_keys=True).encode()).hexdigest(),
    }


def _quality(dense: Path) -> dict[str, Any]:
    """The Dense Component's `completion_quality` table and rows, in their stored order."""
    from opengwasdb.index.release_index import ReleaseIndex

    with ReleaseIndex(dense) as index:
        statements, rows = index.completion_quality_copy()
        names = sorted(index.names(tables_only=False))
    return {"statements": statements, "rows": [list(row) for row in rows], "objects": names}


def reference(world: World, destination: Path) -> dict[str, Any]:
    """What #592-#594 must reproduce, with the verdicts that make it a reference."""
    from opengwasdb.top_hits import read_top_hit_counts
    from opengwasdb.validation import validate_store
    from opengwasdb.validation.observed_view import check_observed_view

    verdict = validate_store(destination, byte_genome=world.genome, dbsnp=world.dbsnp)
    view = check_observed_view(world.source, destination, seed=591)
    n = world.workload.n_analyses
    places = {str(destination): "<release>", str(world.root): "<world>"}
    return {
        "validate": {"ok": verdict.ok, "failed": sorted(verdict.failed())},
        "observed_view": {"passed": view.passed, "failures": view.failures},
        "probes": read_probes(destination, world.workload.name),
        "arrays": _arrays(destination),
        "tables": _tables(destination),
        "quality": _quality(destination / "dense"),
        "manifests": {"root": _manifest(destination, places),
                      "dense": _manifest(destination / "dense", places)},
        "top_hit_counts": {
            component: {tier: [int(c) for c in counts]
                        for tier, counts in read_top_hit_counts(path, n).items()}
            for component, path in (("dense", destination / "dense"), ("overflow", destination))
        },
    }


def reference_problems(ref: dict[str, Any], workload: str) -> list[str]:
    """Why ``ref`` is not a reference, judged alone: a failed check, a probe missing,
    empty or wrong, or a release with no arrays or no quality rows."""
    problems = []
    if not ref["validate"]["ok"]:
        problems.append(f"validate failed: {ref['validate']['failed']}")
    if not ref["observed_view"]["passed"]:
        problems.append(f"check-observed-view failed: {ref['observed_view']['failures']}")
    expected = [probe.case for probe in PROBES.get(workload, ())]
    if not expected:
        problems.append(f"{workload}: no probes")
    if sorted(ref["probes"]) != sorted(expected):
        problems.append(f"probes {sorted(ref['probes'])}, expected {sorted(expected)}")
    for case in expected:
        problems.extend(ref["probes"].get(case, {}).get("problems", []))
    if not ref["arrays"]:
        problems.append("no arrays")
    if not ref["quality"]["rows"]:
        problems.append("no completion_quality rows")
    return problems


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def differences(left: Any, right: Any, where: str = "") -> list[str]:
    """Every path at which ``left`` and ``right`` differ; at most 20."""
    if isinstance(left, dict) and isinstance(right, dict):
        out = []
        for key in sorted(set(left) | set(right), key=str):
            if key not in left or key not in right:
                out.append(f"{where}/{key}: only in {'right' if key not in left else 'left'}")
            else:
                out.extend(differences(left[key], right[key], f"{where}/{key}"))
        return out[:20]
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [d for i, (a, b) in enumerate(zip(left, right, strict=True))
                for d in differences(a, b, f"{where}[{i}]")][:20]
    return [] if left == right else [f"{where or '/'}: {str(left)[:80]} != {str(right)[:80]}"]


# ── bounded invocations ────────────────────────────────────────────────────────────


def _dir_bytes(root: Path) -> int:
    from benchmarks.completion_write_pilot import _tree_bytes

    return int(_tree_bytes(root))


def _machine() -> dict[str, Any]:
    with open("/proc/meminfo") as handle:
        memory = dict(line.split(":", 1) for line in handle.read().splitlines())
    return {
        "host": os.uname().nodename, "cpus": os.cpu_count(),
        "mem_total": memory["MemTotal"].strip(), "mem_available": memory["MemAvailable"].strip(),
        "loadavg": list(os.getloadavg()),
    }


def invoke(
    argv: list[str], scratch: Path, log: Path, result: Path, *, also: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Run this script's ``argv`` in a fresh interpreter, inside the budget: its process
    tree's RSS and the bytes under ``scratch`` (and ``also``) sampled while it runs, its
    process group killed the moment either is over budget or it runs past its time.
    Returns what it wrote to ``result``, with the resources it used."""
    tmp = scratch / "tmp"
    tmp.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(Path(__file__).resolve()), *argv, "--result", str(result)]
    env = {**os.environ, **THREAD_ENV, "TMPDIR": str(tmp)}
    started, load = time.perf_counter(), list(os.getloadavg())
    breach = None
    with log.open("w") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True)
        rss = PeakSampler(lambda: tree_rss_bytes(child.pid), SAMPLING["rss_s"])
        disk = PeakSampler(lambda: sum(_dir_bytes(p) for p in (scratch, *also)),
                           SAMPLING["scratch_s"])
        with rss, disk:
            while child.poll() is None:
                elapsed = time.perf_counter() - started
                if elapsed > BUDGET["seconds_per_invocation"]:
                    breach = f"ran past {BUDGET['seconds_per_invocation']} s"
                elif rss.peak > BUDGET["rss_gib"] * _GIB:
                    breach = f"tree RSS {rss.peak / _GIB:.2f} GiB over {BUDGET['rss_gib']} GiB"
                elif disk.peak > BUDGET["scratch_gib"] * _GIB:
                    breach = f"scratch {disk.peak / _GIB:.2f} GiB over {BUDGET['scratch_gib']}"
                if breach:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    break
                time.sleep(0.05)
    if breach:
        raise SystemExit(f"{' '.join(argv[:2])}: killed, {breach}; see {log}")
    if child.returncode != 0:
        raise SystemExit(f"{' '.join(argv[:2])} failed ({child.returncode}); see {log}")
    measured: dict[str, Any] = json.loads(result.read_text())
    measured["invocation"] = {
        "wall_s": round(time.perf_counter() - started, 3), "loadavg_start": load,
        "loadavg_end": list(os.getloadavg()), "peak_tree_rss_bytes": int(rss.peak),
        "rss_samples": rss.samples, "peak_scratch_bytes": int(disk.peak),
        "scratch_samples": disk.samples,
    }
    return measured


def child(args: argparse.Namespace) -> None:
    """One invocation in this fresh interpreter: set the world up, complete it, or take
    the reference of a completion; its record goes to ``--result``."""
    w = WORKLOADS[args.workload]
    world_root = Path(args.world)
    result = Path(args.result)
    if args.step == "setup":
        started = time.perf_counter()
        reused = (world_root / "world.json").exists()
        build_world(world_root, w)
        record = verify_world(world_root, w)
        files = record["files"]
        assert isinstance(files, dict)
        write_artifact(result, {"setup_s": round(time.perf_counter() - started, 3),
                                "reused": reused, "inputs_sha256": record["inputs_sha256"],
                                "n_files": len(files)})
        return
    world = build_world(world_root, w)
    release = Path(args.release)
    if args.step == "complete":
        if release.exists():
            raise SystemExit(f"{release} exists: a measured completion writes a fresh one")
        write_artifact(result, complete_once(world, release, args.n_workers))
        return
    started = time.perf_counter()
    ref = reference(world, release)
    write_artifact(result, {"reference": ref, "problems": reference_problems(ref, w.name),
                            "reference_s": round(time.perf_counter() - started, 3)})


# ── driving the runs ───────────────────────────────────────────────────────────────


def _spread(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {"min": round(ordered[0], 3), "median": round(float(np.median(ordered)), 3),
            "max": round(ordered[-1], 3), "n": len(ordered)}


def variation(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Per worker count: each headline figure, each category's wall time and the resources
    of each invocation, across repetitions (medians of per-run sums, with ranges)."""
    out: dict[str, Any] = {}
    for workers in sorted({run["n_workers"] for run in runs}):
        mine = [run for run in runs if run["n_workers"] == workers]
        categories = sorted({c for run in mine for c in run["complete"]["summary"]})
        heads = sorted(mine[0]["complete"]["headline"])
        out[str(workers)] = {
            "headline": {h: _spread([r["complete"]["headline"][h] for r in mine]) for h in heads},
            "categories": {
                c: _spread([r["complete"]["summary"].get(c, {}).get("wall_s", 0.0) for r in mine])
                for c in categories
            },
            "peak_tree_rss_bytes": {
                step: max(r[step]["invocation"]["peak_tree_rss_bytes"] for r in mine)
                for step in ("complete", "reference")
            },
            "peak_scratch_bytes": {
                step: max(r[step]["invocation"]["peak_scratch_bytes"] for r in mine)
                for step in ("complete", "reference")
            },
            "loadavg_start": _spread([r["complete"]["invocation"]["loadavg_start"][0]
                                      for r in mine]),
        }
    return out


def require_one_reference(runs: list[dict[str, Any]], workload: str) -> dict[str, Any]:
    """The reference every run gave: each must pass alone (`reference_problems`) and equal
    every other, or the run stops, naming the run and what differs."""
    first: dict[str, Any] | None = None
    for run in runs:
        name = f"{workload} at {run['n_workers']} worker(s), repetition {run['rep']}"
        if run["reference"]["problems"]:
            raise SystemExit(f"{name}: not a reference: {run['reference']['problems']}")
        found = run["reference"]["reference"]
        if first is None:
            first = found
        elif found != first:
            raise SystemExit(f"{name} differs from the first: {differences(first, found)}")
    if first is None:
        raise SystemExit(f"{workload}: no runs")
    return first


def _replay(argv: list[str]) -> str:
    """``argv`` as a command any checkout can run: the machine's paths as placeholders."""
    out, path_options = [], {"--work": "WORK", "--out": "OUT", "--logs": "LOGS"}
    skip = None
    for arg in argv:
        if skip:
            out.append(skip)
            skip = None
            continue
        out.append(arg)
        skip = path_options.get(arg)
    return "pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py " + shlex.join(out)


def run(args: argparse.Namespace, argv: list[str]) -> None:
    require_linux()
    for path in (args.out, args.logs):
        if path is not None and path.exists():
            raise SystemExit(f"{path} exists: a run writes fresh output")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    runs_root = args.work / "runs" / stamp
    logs = args.logs or args.work / "logs" / stamp
    runs_root.mkdir(parents=True)
    logs.mkdir(parents=True)
    record: dict[str, Any] = {
        "issue": 591, "commit": commit(),
        "tree_fingerprint": tree_fingerprint(Path(__file__).resolve().parents[1]),
        "argv": argv, "replay": _replay(argv), "thread_env": THREAD_ENV, "budget": BUDGET,
        "sampling": SAMPLING, "reps": args.reps, "workers": args.workers,
        "machine_before": _machine(), "workloads": {},
    }
    for name in args.workloads:
        world_root = args.work / "worlds" / name
        world_root.parent.mkdir(parents=True, exist_ok=True)
        # The world's bytes are the setup's scratch: it writes them.
        setup = invoke(["child", "setup", "--workload", name, "--world", str(world_root)],
                       runs_root / f"{name}-setup", logs / f"{name}-setup.log",
                       logs / f"{name}-setup.json", also=(world_root,))
        runs = []
        for rep in range(args.reps):
            for workers in args.workers:
                tag = f"{name}-w{workers}-r{rep}"
                scratch = runs_root / tag
                release = scratch / "completed.opengwasdb"
                common = ["--workload", name, "--world", str(world_root), "--release",
                          str(release)]
                measured = invoke(["child", "complete", *common, "--n-workers", str(workers)],
                                  scratch, logs / f"{tag}-complete.log", logs / f"{tag}.json")
                ref = invoke(["child", "reference", *common], scratch / "reference",
                             logs / f"{tag}-reference.log", logs / f"{tag}-reference.json")
                if not args.keep_releases:
                    shutil.rmtree(release)
                runs.append({"n_workers": workers, "rep": rep, "complete": measured,
                             "reference": ref})
                print(f"{tag}: {measured['headline']['total_s']:.1f} s, "
                      f"{len(ref['problems'])} problem(s)", flush=True)
        one = require_one_reference(runs, name)
        for item in runs:
            item["reference_sha256"] = digest(item["reference"].pop("reference"))
        record["workloads"][name] = {
            "dimensions": WORKLOADS[name].record(), "setup": setup, "reference": one,
            "reference_sha256": digest(one), "variation": variation(runs), "runs": runs,
        }
    record["machine_after"] = _machine()
    write_artifact(args.out, record)


# ── comparing a candidate with the baseline ────────────────────────────────────────

#: #591's ruling, as numbers: a regression is a median slower by more than the greater of
#: ``regression_fraction`` and ``regression_s``; #593 (and #594, preserving it) needs a
#: median combined finalisation ``improvement_fraction`` lower on both crossover worlds at
#: every worker count; a comparison whose runs' median start load differs from the
#: baseline's by more than ``load_ratio`` is inconclusive and needs a paired rerun.
CRITERIA = {"regression_fraction": 0.10, "regression_s": 0.3, "improvement_fraction": 0.10,
            "load_ratio": 2.0}

#: What the comparison cannot settle, and where it belongs (#591 ruling).
DOWNSTREAM = {
    592: [],
    593: ["the Increment (`se_exact`) check: no bounded world exercises it; #593 adds it"],
    594: ["an interruption at each declared boundary, the work replayed and the rewrites of "
          "verified groups: #594 measures them; this harness does not interrupt"],
}


def _runs(record: dict[str, Any], world: str, workers: int) -> list[dict[str, Any]]:
    return [r for r in record["workloads"][world]["runs"] if r["n_workers"] == workers]


def _median(values: list[float]) -> float:
    return float(np.median(values))


def _plane_writes(run_: dict[str, Any]) -> dict[str, int]:
    return {array: entry["writes"]
            for array, entry in run_["complete"]["shard_writes"].get("plane_writes", {}).items()}


def compare(baseline: dict[str, Any], candidate: dict[str, Any], ticket: int | None
            ) -> dict[str, Any]:
    """The candidate held to the baseline: what is refused (missing runs, other inputs,
    a changed answer, a failed check, a ticket's own gate), what is flagged (a regression),
    and what is inconclusive (load, overlapping ranges)."""
    refused: list[str] = []
    flagged: list[str] = []
    inconclusive: list[str] = []
    gates: dict[str, Any] = {}
    reps = baseline["reps"]
    for world, base in baseline["workloads"].items():
        cand = candidate["workloads"].get(world)
        if cand is None:
            refused.append(f"{world}: not run")
            continue
        if cand["setup"]["inputs_sha256"] != base["setup"]["inputs_sha256"]:
            refused.append(f"{world}: other inputs than the baseline's")
        if cand["reference"] != base["reference"]:
            changed = differences(base["reference"], cand["reference"])
            refused.append(f"{world}: answers differ: {changed}")
        for workers in baseline["workers"]:
            b_runs, c_runs = _runs(baseline, world, workers), _runs(candidate, world, workers)
            where = f"{world} at {workers} worker(s)"
            if sorted(r["rep"] for r in c_runs) != list(range(reps)):
                refused.append(f"{where}: repetitions {sorted(r['rep'] for r in c_runs)}, "
                               f"expected {list(range(reps))}")
                continue
            for r in c_runs:
                if r["reference_sha256"] != base["reference_sha256"]:
                    refused.append(f"{where}, repetition {r['rep']}: another answer")
                if r["reference"]["problems"]:
                    refused.append(f"{where}, repetition {r['rep']}: {r['reference']['problems']}")
            _regressions(b_runs, c_runs, where, flagged)
            load_b = _median([r["complete"]["invocation"]["loadavg_start"][0] for r in b_runs])
            load_c = _median([r["complete"]["invocation"]["loadavg_start"][0] for r in c_runs])
            ratio = CRITERIA["load_ratio"]
            if not (load_b / ratio <= load_c <= load_b * ratio):
                inconclusive.append(f"{where}: median start load {load_c:.1f} against the "
                                    f"baseline's {load_b:.1f}; rerun both paired")
            if ticket == 592:
                _gate_592(b_runs, c_runs, where, refused, gates)
            if ticket in (593, 594) and world in CROSSOVER_WORLDS:
                _gate_593(b_runs, c_runs, where, ticket, refused, inconclusive, gates)
    accepted = not refused and not flagged and not inconclusive
    return {"ticket": ticket, "criteria": CRITERIA, "accepted": accepted, "refused": refused,
            "flagged": flagged, "inconclusive": inconclusive, "gates": gates,
            "not_measured_here": DOWNSTREAM.get(ticket or 0, []),
            "baseline": {"commit": baseline["commit"], "tree": baseline["tree_fingerprint"]},
            "candidate": {"commit": candidate["commit"], "tree": candidate["tree_fingerprint"]}}


def _regressions(b_runs: list[dict[str, Any]], c_runs: list[dict[str, Any]], where: str,
                 flagged: list[str]) -> None:
    """Each category, and the run's total, whose median is slower by more than the
    greater of 10% and 0.3 s."""
    def figures(r: dict[str, Any]) -> dict[str, float]:
        out = {c: f["wall_s"] for c, f in r["complete"]["summary"].items()}
        out["(total)"] = r["complete"]["headline"]["total_s"]
        return out

    names = sorted({n for r in [*b_runs, *c_runs] for n in figures(r)})
    for name in names:
        before = _median([figures(r).get(name, 0.0) for r in b_runs])
        after = _median([figures(r).get(name, 0.0) for r in c_runs])
        allowed = max(CRITERIA["regression_fraction"] * before, CRITERIA["regression_s"])
        if after - before > allowed:
            flagged.append(f"{where}: {name} {before:.2f} -> {after:.2f} s, more than "
                           f"{allowed:.2f} s slower; investigate before accepting")


def _gate_592(b_runs: list[dict[str, Any]], c_runs: list[dict[str, Any]], where: str,
              refused: list[str], gates: dict[str, Any]) -> None:
    """#592: the fold's whole-shard writes per array held or reduced."""
    before = max((_plane_writes(r) for r in b_runs), key=lambda d: sum(d.values()))
    after = max((_plane_writes(r) for r in c_runs), key=lambda d: sum(d.values()))
    gates[f"592 {where}"] = {"shard_writes_before": before, "shard_writes_after": after}
    for array, count in after.items():
        if count > before.get(array, 0):
            refused.append(f"{where}: {array} written {count} times, the baseline "
                           f"{before.get(array, 0)}")


def _gate_593(b_runs: list[dict[str, Any]], c_runs: list[dict[str, Any]], where: str,
              ticket: int, refused: list[str], inconclusive: list[str],
              gates: dict[str, Any]) -> None:
    """#593, and #594 holding it: one Dense index build, and a median combined
    finalisation at least 10% below the baseline's, with ranges apart."""
    key = "combined_finalisation_s"
    before = [r["complete"]["headline"][key] for r in b_runs]
    after = [r["complete"]["headline"][key] for r in c_runs]
    builds = max(r["complete"]["headline"]["dense_index_builds"] for r in c_runs)
    target = (1 - CRITERIA["improvement_fraction"]) * _median(before)
    gates[f"{ticket} {where}"] = {"before": _spread(before), "after": _spread(after),
                                  "target_median": round(target, 3), "dense_index_builds": builds}
    if builds > 1:
        refused.append(f"{where}: the Dense Top-Hit Index is built {builds} times")
    if _median(after) > target:
        refused.append(f"{where}: combined finalisation median {_median(after):.2f} s, "
                       f"above {target:.2f} s")
    elif max(after) >= min(before):
        inconclusive.append(f"{where}: combined finalisation ranges overlap; rerun paired")


# ── the command line ───────────────────────────────────────────────────────────────


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    steps = parser.add_subparsers(dest="command", required=True)
    go = steps.add_parser("run", help="measure the worlds and write a record")
    go.add_argument("--work", type=Path, required=True, help="scratch for worlds and runs")
    go.add_argument("--out", type=Path, required=True, help="the record; must not exist")
    go.add_argument("--logs", type=Path, help="each invocation's log; must not exist")
    go.add_argument("--workloads", nargs="+", default=["sparse", "dense", "no-crossover"],
                    choices=sorted(WORKLOADS))
    go.add_argument("--workers", nargs="+", type=int, default=[1, 2])
    go.add_argument("--reps", type=int, default=3)
    go.add_argument("--keep-releases", action="store_true")
    held = steps.add_parser("compare", help="hold a candidate record to a baseline")
    held.add_argument("baseline", type=Path)
    held.add_argument("candidate", type=Path)
    held.add_argument("--ticket", type=int, choices=(592, 593, 594))
    held.add_argument("--out", type=Path, required=True)
    one = steps.add_parser("child", help="one bounded invocation (run's own)")
    one.add_argument("step", choices=("setup", "complete", "reference"))
    one.add_argument("--workload", required=True)
    one.add_argument("--world", required=True)
    one.add_argument("--release")
    one.add_argument("--n-workers", type=int)
    one.add_argument("--result", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    given = sys.argv[1:] if argv is None else argv
    args = _parser().parse_args(given)
    if args.command == "child":
        child(args)
    elif args.command == "run":
        run(args, given)
    else:
        report = compare(json.loads(args.baseline.read_text()),
                         json.loads(args.candidate.read_text()), args.ticket)
        write_artifact(args.out, report)
        if not report["accepted"]:
            raise SystemExit(
                f"not accepted: {len(report['refused'])} refused, {len(report['flagged'])} "
                f"flagged, {len(report['inconclusive'])} inconclusive; see {args.out}")


if __name__ == "__main__":
    main()
