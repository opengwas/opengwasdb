#!/usr/bin/env python3
"""Where Hybrid finalisation spends its time, on a bounded observed-data world (#591).

The 32-worker OGS-00011 completion took 45h 51m; 34h 15m of it, after the first Dense
Top-Hit write, has no internal breakdown. This harness completes the bounded worlds of
`benchmarks/_hybrid_world.py` with the package's own `complete_hybrid_store`, unchanged,
and charges every second, byte and RSS peak to the operation that spent it:

- **Phases by operation, measured, not inferred.** The harness wraps the completion's
  own functions in place (module attributes, for the run only): the Dense pass's axis, LD
  blocks, merge, band write and Top-Hit build; the Overflow read; coordinate mapping and
  crossover selection; the prior-state read of the cells a fold overwrites; encoding; each
  plane's write; side-table reads, merges and writes; the `n` grid; the records; each
  index; the Overflow rebuild; the final manifest. Time is charged exclusively along the
  call path, so the phases partition the run's wall time; what no wrapper claims is
  reported as the path's own (``self``) time, never dropped.
- **Counters** for the follow-on tickets: crossover cells by what they overwrote, the
  shards each plane write touched, and the coordinates `write_shard_cells` compares (it
  scans every coordinate once per touched shard, #592), and how many times each index
  is built (#593).
- **Resources**: wall and CPU time of this process and its workers, `/proc/self/io`
  characters and block bytes, workers' block I/O, peak RSS of the process tree sampled
  every 5 ms (never `ru_maxrss`, a lifetime high-water mark under `pixi run`), and the
  scratch the run's directory holds at each phase's end.
- **A reference result** for #592-#594: digests of every array and table the completed
  release holds, its counts and completion records, named cells read back through the
  Store Reader, `validate` and `check-observed-view`. Each worker count's result must
  equal the others', or the run fails.

Each (workload, workers, repetition) runs in a fresh interpreter with BLAS at one
thread. Usage (`--help` lists the options)::

    pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py \\
        --work /path/to/scratch --workers 1 2 --reps 3 \\
        --out docs/benchmark-output/opengwasdb_591_hybrid_finalisation.json
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks._artifact import commit, tree_fingerprint
from benchmarks._hybrid_world import (
    DECLARED_N,
    WORKLOADS,
    Workload,
    World,
    analysis_id,
    association,
    build_world,
    is_extreme,
    not_imputed,
    observes,
    panel_eaf,
    sample_size,
    sites,
)

#: BLAS pools pinned so a worker count is the only parallelism (the `test` task's setting).
THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
#: The budget a run must stay inside (#591): fail loudly rather than report past it.
BUDGET = {"rss_gib": 4.0, "scratch_gib": 4.0, "seconds_per_invocation": 300}
_PAGE = resource.getpagesize()

# ── the ledger ─────────────────────────────────────────────────────────────────────


def _proc_io() -> dict[str, int]:
    with open("/proc/self/io") as handle:
        fields = dict(line.split(": ") for line in handle.read().splitlines())
    return {key: int(fields[key]) for key in ("rchar", "wchar", "read_bytes", "write_bytes")}


def _snapshot() -> np.ndarray:
    """Every cumulative quantity a phase is charged, as one vector (`_FIELDS`)."""
    me, kids = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(
        resource.RUSAGE_CHILDREN
    )
    io = _proc_io()
    return np.array([
        time.perf_counter(), me.ru_utime + me.ru_stime, kids.ru_utime + kids.ru_stime,
        io["rchar"], io["wchar"], io["read_bytes"], io["write_bytes"],
        kids.ru_inblock * 512, kids.ru_oublock * 512,
    ], dtype=np.float64)


_FIELDS = (
    "wall_s", "cpu_s", "worker_cpu_s", "rchar", "wchar", "read_bytes", "write_bytes",
    "worker_read_bytes", "worker_write_bytes",
)


def _tree_rss_bytes(pid: int) -> int:
    """RSS of ``pid`` and every descendant, from `/proc` (the Dense pass forks workers)."""
    total, stack = 0, [pid]
    while stack:
        current = stack.pop()
        try:
            with open(f"/proc/{current}/statm") as handle:
                total += int(handle.read().split()[1]) * _PAGE
            with open(f"/proc/{current}/task/{current}/children") as handle:
                stack.extend(int(child) for child in handle.read().split())
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total


def _tree_bytes(root: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_blocks * 512
            except FileNotFoundError:
                continue
    return total


class Ledger:
    """Exclusive charges per call path, counters, and the RSS and scratch peaks."""

    def __init__(self, scratch_root: Path) -> None:
        self.scratch_root = scratch_root
        self.stack: list[tuple[str, np.ndarray, list[np.ndarray]]] = []
        self.exclusive: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(_FIELDS)))
        self.calls: dict[str, int] = defaultdict(int)
        self.peak_rss: dict[str, int] = defaultdict(int)
        self.counters: dict[str, Any] = defaultdict(int)
        self.scratch_peak = 0
        self._stop = threading.Event()

    def path(self) -> str:
        return "/".join(label for label, _, _ in self.stack)

    @contextmanager
    def phase(self, label: str) -> Iterator[None]:
        self.stack.append((label, _snapshot(), []))
        path = self.path()
        try:
            yield
        finally:
            _, started, children = self.stack.pop()
            inclusive = _snapshot() - started
            self.exclusive[path] += inclusive - sum(children, np.zeros(len(_FIELDS)))
            self.calls[path] += 1
            if self.stack:
                self.stack[-1][2].append(inclusive)
            if len(self.stack) <= 1:
                self.scratch_peak = max(self.scratch_peak, _tree_bytes(self.scratch_root))

    def _sample(self) -> None:
        pid = os.getpid()
        while not self._stop.is_set():
            path = self.path() or "(outside)"
            rss = _tree_rss_bytes(pid)
            self.peak_rss[path] = max(self.peak_rss[path], rss)
            self._stop.wait(0.005)

    @contextmanager
    def sampling(self) -> Iterator[None]:
        thread = threading.Thread(target=self._sample, daemon=True)
        thread.start()
        try:
            yield
        finally:
            self._stop.set()
            thread.join(timeout=2.0)

    def report(self) -> dict[str, Any]:
        phases = {
            path: {
                "calls": self.calls[path],
                **{
                    f: round(float(v), 6)
                    for f, v in zip(_FIELDS, self.exclusive[path], strict=True)
                },
                "peak_rss_bytes": self.peak_rss.get(path, 0),
            }
            for path in sorted(self.exclusive)
        }
        return {
            "phases": phases,
            "peak_rss_bytes": max(self.peak_rss.values(), default=0),
            "scratch_peak_bytes": self.scratch_peak,
            "counters": dict(self.counters),
        }


# ── what is wrapped ────────────────────────────────────────────────────────────────

#: ``(module, attribute, label, category)``: the completion's own functions, wrapped in
#: place for one run. ``attribute`` may name a method as ``Class.method``. The category is
#: #591's acceptance criteria's: what the operation is, wherever it is called from.
WRAPPED: tuple[tuple[str, str, str, str], ...] = (
    ("opengwasdb.layouts.hybrid.complete", "_carry_admission_counts", "admission_counts",
     "setup"),
    ("opengwasdb.layouts.hybrid.complete", "_complete_dense_component", "dense_pass",
     "dense_pass"),
    ("opengwasdb.layouts.dense.complete", "_build_union_axis", "axis", "dense_pass.axis"),
    ("opengwasdb.layouts.dense.complete", "_complete_pending_blocks", "ld_blocks",
     "dense_pass.ld_blocks"),
    ("opengwasdb.layouts.dense.complete", "_merge_checkpoint_fills", "merge",
     "dense_pass.merge"),
    ("opengwasdb.layouts.dense.complete", "_write_completed_bands", "band_write",
     "dense_pass.band_write"),
    ("opengwasdb.layouts.dense.complete", "_finalise_release", "dense_finalise",
     "dense_pass.finalise"),
    ("opengwasdb.layouts.hybrid.complete", "_read_source_overflow", "overflow_read",
     "prior_reads"),
    ("opengwasdb.layouts.hybrid.complete", "_remap_shared_axis", "crossover", "mapping"),
    ("opengwasdb.layouts.hybrid.complete", "_stored_crossovers", "selection", "mapping"),
    ("opengwasdb.layouts.hybrid.complete", "_Overwritten.read", "prior_state_read",
     "prior_reads"),
    ("opengwasdb.layouts.hybrid.complete", "_fold_panel_crossovers", "fold", "mapping"),
    ("opengwasdb.layouts.hybrid.complete", "_write_crossover_cells", "write_cells",
     "plane_writes"),
    ("opengwasdb.encoding.association_codec", "AssociationCodec.encode", "encode",
     "encoding"),
    ("opengwasdb.encoding.planes", "write_dense_cells", "write_dense_cells", "plane_writes"),
    ("opengwasdb.encoding.planes", "_merged", "side_table_merge", "side_tables"),
    ("opengwasdb.encoding.planes", "write_exact_table", "side_table_write", "side_tables"),
    # The z overflow, EAF and SE exception tables share their one read.
    ("ogquery.encoding.codec", "SparseExactTable.read", "side_table_read", "side_tables"),
    ("opengwasdb.layouts.hybrid.complete", "_fold_exact_se", "se_exact", "plane_writes"),
    ("opengwasdb.layouts.hybrid.complete", "_fold_sample_sizes", "n_grid", "n_grid"),
    ("opengwasdb.layouts.hybrid.complete", "_publish_crossover_records", "records",
     "records"),
    ("opengwasdb.layouts.hybrid.complete", "build_dense_top_hit_indexes", "dense_top_hits",
     "indexing"),
    ("opengwasdb.layouts.hybrid.complete", "_recount_dense_hits", "dense_hit_counts",
     "indexing"),
    ("opengwasdb.layouts.hybrid.complete", "_write_shared_tables_and_overflow",
     "overflow_rebuild", "overflow_rebuild"),
    ("opengwasdb.layouts.hybrid.complete", "write_variant_table", "variant_table",
     "shared_tables"),
    ("opengwasdb.layouts.hybrid.complete", "_carry_collisions", "collisions",
     "shared_tables"),
    ("opengwasdb.layouts.hybrid.complete", "_remapped_overflow_baseline", "baseline",
     "overflow_rebuild"),
    ("opengwasdb.layouts.hybrid.complete", "_remapped_analysis_arrays", "remap", "mapping"),
    ("opengwasdb.layouts.ragged.zarr_csr", "RaggedCSRWriter.add_analysis", "add",
     "overflow_rebuild"),
    ("opengwasdb.layouts.ragged.zarr_csr", "RaggedCSRWriter.flush", "flush",
     "overflow_rebuild"),
    ("opengwasdb.layouts.hybrid.complete", "build_variant_index", "variant_index",
     "indexing"),
    ("opengwasdb.layouts.hybrid.complete", "_finalize_completed_hybrid", "finalise",
     "finalise"),
    ("opengwasdb.layouts.hybrid.complete", "_write_completed_manifest", "manifest",
     "finalise"),
    ("opengwasdb.layouts.hybrid.complete", "build_ragged_top_hit_indexes",
     "overflow_top_hits", "indexing"),
    ("opengwasdb.top_hits", "add_hit_counts", "hit_counts", "indexing"),
    ("opengwasdb.layouts.hybrid.complete", "write_analyses_tsv", "analyses_tsv", "records"),
    ("opengwasdb.layouts.hybrid.complete", "_drop_dense_copies", "drop_copies", "finalise"),
)

#: Each wrapped label's category, and the category of a path's own time.
CATEGORY = {label: category for _, _, label, category in WRAPPED}


def _resolve(module: str, attribute: str) -> tuple[Any, str]:
    import importlib

    owner: Any = importlib.import_module(module)
    *parents, name = attribute.split(".")
    for parent in parents:
        owner = getattr(owner, parent)
    return owner, name


def _plane_name(array: Any) -> str:
    return str(getattr(array, "path", None) or getattr(array, "name", "?")).rsplit("/", 1)[-1]


def _counting_shard_writes(ledger: Ledger, original: Callable[..., Any]) -> Callable[..., Any]:
    """`write_shard_cells`, charged by plane, counting its cells, the shards it touches and
    the coordinates it compares: one pass over every coordinate per touched shard."""

    @functools.wraps(original)
    def wrapper(array: Any, rows: Any, cols: Any, values: Any) -> Any:
        plane = _plane_name(array)
        rows_ = np.asarray(rows, dtype=np.int64)
        shards = getattr(array, "shards", None)
        if shards is not None and len(array.shape) == 2 and rows_.size:
            cols_ = np.asarray(cols, dtype=np.int64)
            n_col_shards = -(-int(array.shape[1]) // int(shards[1]))
            keys = (rows_ // int(shards[0])) * n_col_shards + cols_ // int(shards[1])
            touched = int(len(np.unique(keys)))
            ledger.counters[f"shard_write.{plane}.cells"] += int(rows_.size)
            ledger.counters[f"shard_write.{plane}.shards_touched"] += touched
            ledger.counters[f"shard_write.{plane}.coordinates_compared"] += (
                int(rows_.size) * touched
            )
        with ledger.phase(f"write_shard_cells[{plane}]"):
            return original(array, rows, cols, values)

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
        for module in ("opengwasdb.encoding.planes", "opengwasdb.layouts.hybrid.complete"):
            owner, name = _resolve(module, "write_shard_cells")
            restore.append((owner, name, getattr(owner, name)))
            setattr(owner, name, _counting_shard_writes(ledger, getattr(owner, name)))
        yield
    finally:
        for owner, name, original in reversed(restore):
            setattr(owner, name, original)


# ── one run ────────────────────────────────────────────────────────────────────────


def complete_once(world: World, destination: Path, n_workers: int) -> dict[str, Any]:
    """Complete ``world``'s source to ``destination`` under the ledger: the measurement."""
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

    ledger = Ledger(destination.parent)
    with ledger.sampling(), instrumented(ledger), ledger.phase("complete_hybrid"):
        result = complete_hybrid_store(
            world.source, destination, PanelSource(world.panel),
            CompletionOptions(n_workers=n_workers),
            byte_genome=world.genome, dbsnp=world.dbsnp,
            not_imputed=not_imputed(world.workload),
        )
    report = ledger.report()
    report["result"] = {
        key: getattr(result, key) for key in (
            "n_variants", "n_analyses", "n_panel", "n_off_panel", "n_overflow", "n_imputed",
            "n_below_floor",
        )
    }
    report["destination_bytes"] = _tree_bytes(destination)
    return report


def summarise(phases: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Phase charges by category: a path's category is its last wrapped label's, and a
    `write_shard_cells[<plane>]` path is a plane write."""
    out: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for path, charge in phases.items():
        label = path.rsplit("/", 1)[-1]
        if label.startswith("write_shard_cells["):
            category = "plane_writes"
        elif label == "complete_hybrid":
            category = "unattributed"
        else:
            category = CATEGORY[label]
        # Work inside the Dense pass is that pass's, charged to its innermost Dense phase:
        # at one worker its band encode runs in this process (`dense_pass.band_write`), at
        # two in its workers, so a fold category must not absorb it.
        if "/dense_pass/" in path and not category.startswith("dense_pass"):
            category = next(
                CATEGORY[part] for part in reversed(path.split("/"))
                if CATEGORY.get(part, "").startswith("dense_pass")
            )
        for field in _FIELDS:
            out[category][field] += charge[field]
    return {k: {f: round(v, 6) for f, v in fields.items()} for k, fields in sorted(out.items())}


# ── the reference result ───────────────────────────────────────────────────────────


def _array_digests(root: Path) -> dict[str, str]:
    """sha256 of every zarr array's stored codes, by path, under ``root``."""
    import zarr

    digests: dict[str, str] = {}
    for store in sorted(root.rglob("zarr.json")):
        node = json.loads(store.read_text())
        if node.get("node_type") != "array":
            continue
        array = zarr.open_array(store.parent, mode="r")
        data = np.ascontiguousarray(array[...])
        digest = hashlib.sha256(f"{data.dtype}{data.shape}".encode())
        digest.update(data.tobytes())
        digests[str(store.parent.relative_to(root))] = digest.hexdigest()
    return digests


#: Files whose bytes carry a time or a path, judged by their content elsewhere.
_VOLATILE = {"manifest.json", "overview.html"}


def _file_digests(root: Path) -> dict[str, str]:
    """sha256 of every file outside the zarr arrays, by path, but the volatile ones."""
    out = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root)
        if any(part.endswith(".zarr") for part in rel.parts) or path.name in _VOLATILE:
            continue
        out[str(rel)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _completion_records(destination: Path) -> dict[str, Any]:
    """The counts the root and Dense manifests record, without time or place."""
    kept = (
        "n_imputed", "n_missing_imputation_failed", "crossover_overwritten", "se_exceptions",
        "n_imputed_dense", "se_out_of_range", "not_imputed",
    )
    out = {}
    for where in (destination, destination / "dense"):
        provenance = json.loads((where / "manifest.json").read_text())["provenance"]
        completion = provenance["completion"]
        out[str(where.relative_to(destination.parent))] = {
            **{k: completion[k] for k in kept if k in completion},
            **{k: provenance.get("hybrid", {}).get(k) for k in (
                "n_panel", "n_off_panel", "n_overflow_associations") if "hybrid" in provenance},
        }
    return out


#: The cases each named cell stands for, read back through the Store Reader.
def named_cells(w: Workload) -> dict[str, tuple[int, str]]:
    """One ``(analysis, CPRA)`` per case of #591, chosen from the world's formulas."""
    all_sites = sites(w)
    crossings = [s for s in all_sites if s.role == "crossover"]
    last = w.n_analyses - 1

    def first(predicate: Callable[[int, Any], bool], analyses: range) -> tuple[int, str]:
        for site in crossings:
            for a in analyses:
                if predicate(a, site):
                    return a, site.cpra
        raise ValueError(f"{w.name}: no site holds the case")

    imputing = range(last)
    cells = {
        "crossover_onto_fill": first(
            lambda a, s: s.j % 8 != 7 and (a + s.block) % 4 != 0 and not is_extreme(a, s)
            and sample_size(a, s) is None, imputing),
        "crossover_onto_missing": first(
            lambda a, s: s.j % 8 != 7 and (a + s.block) % 4 == 0 and not is_extreme(a, s),
            imputing),
        "crossover_onto_skipped": first(
            lambda a, s: s.j % 8 == 7 and not is_extreme(a, s), imputing),
        "crossover_of_excluded_analysis": first(lambda a, s: not is_extreme(a, s),
                                                range(last, last + 1)),
        "crossover_exceptional": first(lambda a, s: is_extreme(a, s), imputing),
        "crossover_carries_n": first(
            lambda a, s: a % 3 == 0 and sample_size(a, s) != str(DECLARED_N)
            and not is_extreme(a, s), imputing),
    }
    control = next(s for s in all_sites if s.role == "control")
    target = next(s for s in all_sites if s.role == "target" and (1 + s.block) % 4 != 0)
    tag = next(s for s in all_sites if s.role == "tag" and observes(w, 1, s))
    cells |= {"off_panel_control": (1, control.cpra), "imputed_fill": (1, target.cpra),
              "observed_tag": (1, tag.cpra)}
    return cells


def read_cells(destination: Path, w: Workload) -> dict[str, dict[str, Any]]:
    """Each named cell as the Store Reader returns it, with its source's own values."""
    from ogquery.release import open_release

    by_cpra = {s.cpra: s for s in sites(w)}
    out = {}
    with open_release(destination).query() as query:
        for case, (a, cpra) in named_cells(w).items():
            hits = query.lookup([cpra], [analysis_id(a)])
            found = {
                key: _plain(hits[key][0]) for key in hits.keys()
                if hits.count and key not in ("variant_index",)
            }
            site = by_cpra[cpra]
            z, se, eaf = association(a, site) if observes(w, a, site) else (None, None, None)
            out[case] = {
                "analysis_id": analysis_id(a), "cpra": cpra, "found": found,
                "source": {"z": z, "se": se, "eaf": eaf, "n": sample_size(a, site),
                           "panel_eaf": panel_eaf(site)},
            }
    return out


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return None if not np.isfinite(value) else round(value, 6)
    if isinstance(value, bytes):
        return value.decode()
    return value


def reference(world: World, destination: Path) -> dict[str, Any]:
    """What #592-#594 must reproduce: digests, counts, records, cells and the checks."""
    from opengwasdb.top_hits import read_top_hit_counts
    from opengwasdb.validation import validate_store
    from opengwasdb.validation.observed_view import check_observed_view

    verdict = validate_store(destination, byte_genome=world.genome, dbsnp=world.dbsnp)
    view = check_observed_view(world.source, destination, seed=591)
    n = world.workload.n_analyses
    hits = {
        component: {tier: int(sum(counts)) for tier, counts in read_top_hit_counts(
            path, n).items()}
        for component, path in (("dense", destination / "dense"), ("overflow", destination))
    }
    arrays = _array_digests(destination)
    files = _file_digests(destination)
    combined = hashlib.sha256(json.dumps([arrays, files], sort_keys=True).encode()).hexdigest()
    return {
        "digest": combined,
        "arrays": arrays,
        "files": files,
        "records": _completion_records(destination),
        "top_hit_counts": hits,
        "cells": read_cells(destination, world.workload),
        "validate": {"ok": verdict.ok, "failed": sorted(verdict.failed())},
        "observed_view": {"passed": view.passed, "failures": view.failures},
    }


# ── driving the runs ───────────────────────────────────────────────────────────────


def child(args: argparse.Namespace) -> None:
    """One measured completion in this fresh interpreter; prints one JSON line."""
    w = WORKLOADS[args.workload]
    world = build_world(Path(args.world), w)
    run_dir = Path(args.run_dir)
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    destination = run_dir / "completed.opengwasdb"
    measured = complete_once(world, destination, args.n_workers)
    measured["summary"] = summarise(measured["phases"])
    if args.reference:
        measured["reference"] = reference(world, destination)
    print(json.dumps(measured))


def _machine() -> dict[str, Any]:
    with open("/proc/meminfo") as handle:
        memory = dict(line.split(":", 1) for line in handle.read().splitlines())
    return {
        "host": os.uname().nodename, "cpus": os.cpu_count(),
        "mem_total": memory["MemTotal"].strip(), "mem_available": memory["MemAvailable"].strip(),
        "loadavg": list(os.getloadavg()),
    }


def _run_child(
    workload: str, world: Path, run_dir: Path, n_workers: int, *, with_reference: bool,
    log: Path,
) -> dict[str, Any]:
    command = [
        sys.executable, str(Path(__file__).resolve()), "--child", "--workload", workload,
        "--world", str(world), "--run-dir", str(run_dir), "--n-workers", str(n_workers),
        *(["--reference"] if with_reference else []),
    ]
    started = time.perf_counter()
    with log.open("w") as stderr:
        done = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=stderr, text=True,
            env={**os.environ, **THREAD_ENV}, timeout=BUDGET["seconds_per_invocation"],
        )
    if done.returncode != 0:
        raise SystemExit(f"{workload} at {n_workers} worker(s) failed; see {log}")
    measured: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    measured["invocation_s"] = round(time.perf_counter() - started, 3)
    _require_budget(measured, workload, n_workers)
    return measured


def _require_budget(measured: dict[str, Any], workload: str, n_workers: int) -> None:
    gib = 1024**3
    if measured["peak_rss_bytes"] > BUDGET["rss_gib"] * gib:
        raise SystemExit(f"{workload}/{n_workers}: peak RSS over {BUDGET['rss_gib']} GiB")
    if measured["scratch_peak_bytes"] > BUDGET["scratch_gib"] * gib:
        raise SystemExit(f"{workload}/{n_workers}: scratch over {BUDGET['scratch_gib']} GiB")


def require_one_reference(runs: list[dict[str, Any]], workload: str) -> dict[str, Any]:
    """The reference every worker count gave; a difference fails the run, naming it."""
    references: dict[int, dict[str, Any]] = {
        run["n_workers"]: run["reference"] for run in runs if "reference" in run
    }
    first = next(iter(references.values()))
    for workers, found in references.items():
        if found != first:
            differing = sorted(k for k in first if first[k] != found.get(k))
            raise SystemExit(
                f"{workload}: the reference at {workers} worker(s) differs from the first "
                f"in {differing}"
            )
    return first


def _spread(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {"min": round(ordered[0], 3), "median": round(float(np.median(ordered)), 3),
            "max": round(ordered[-1], 3)}


def variation(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Each category's wall time across repetitions, per worker count."""
    out: dict[str, Any] = {}
    for workers in sorted({run["n_workers"] for run in runs}):
        mine = [run for run in runs if run["n_workers"] == workers]
        categories = sorted({c for run in mine for c in run["summary"]})
        out[str(workers)] = {
            "total_wall_s": _spread([sum(c["wall_s"] for c in r["summary"].values())
                                     for r in mine]),
            "peak_rss_bytes": max(run["peak_rss_bytes"] for run in mine),
            "scratch_peak_bytes": max(run["scratch_peak_bytes"] for run in mine),
            "categories": {
                c: _spread([r["summary"].get(c, {}).get("wall_s", 0.0) for r in mine])
                for c in categories
            },
        }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, help="scratch for the worlds and runs")
    parser.add_argument("--workloads", nargs="+", default=["sparse", "dense", "no-crossover"])
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--logs", type=Path, help="where each run's stderr is kept")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workload", help=argparse.SUPPRESS)
    parser.add_argument("--world", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", help=argparse.SUPPRESS)
    parser.add_argument("--n-workers", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--reference", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        child(args)
        return
    if args.work is None or args.out is None:
        parser.error("--work and --out are required")
    logs = args.logs or args.work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "issue": 591, "commit": commit(),
        "tree_fingerprint": tree_fingerprint(Path(__file__).resolve().parents[1]),
        "thread_env": THREAD_ENV, "budget": BUDGET, "machine_before": _machine(),
        "workloads": {}, "command": " ".join(sys.argv),
    }
    for name in args.workloads:
        w = WORKLOADS[name]
        world_dir = args.work / "worlds" / name
        reused = (world_dir / "world.json").exists()
        started = time.perf_counter()
        build_world(world_dir, w)
        built_s = round(time.perf_counter() - started, 3)
        runs = []
        for rep in range(args.reps):
            for workers in args.workers:
                measured = _run_child(
                    name, world_dir, args.work / "runs" / name, workers,
                    with_reference=rep == 0, log=logs / f"{name}-w{workers}-r{rep}.log",
                )
                measured |= {"n_workers": workers, "rep": rep, "loadavg": list(os.getloadavg())}
                runs.append(measured)
        ref = require_one_reference(runs, name)
        record["workloads"][name] = {
            "dimensions": w.record(),
            # Untimed setup: the world's build, ~0 where --work already held it.
            "world": {"build_s": built_s, "reused": reused},
            "reference": ref,
            "variation": variation(runs),
            "runs": [{k: v for k, v in run.items() if k != "reference"} for run in runs],
        }
    record["machine_after"] = _machine()
    args.out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
