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
it compares is not observable without editing it, so it is not reported. A forked Dense
pass worker (two or more workers) records nothing here: at two workers the Dense pass's
shard writes are partial, and nothing infers the missing ones (``SCOPE``).

**Counters overlap.** `/proc/self/io` adds each reaped child's I/O to this process's own,
so ``rchar``, ``wchar``, ``read_bytes`` and ``write_bytes`` already hold the workers'
``worker_read_bytes`` and ``worker_write_bytes``, charged to the phase that reaped them.
Never add the two (``FIELD_SCOPE``).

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
    pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py check \\
        docs/benchmark-output/opengwasdb_591_hybrid_finalisation_baseline.json
    pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py check --fresh OUT.json
    pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py compare OUT.json \\
        --out REPORT.json

`run` refuses an `--out` or `--logs` that exists; each run's directory is new under
`WORK/runs/<stamp>` and its release is deleted once its reference is taken
(`--keep-releases` keeps them); worlds under `WORK/worlds` are reused only after
`_hybrid_world.verify_world` reads every file again. A known world's reference must be
the frozen baseline's, object for object, before a run reports no problems. `check`
refuses a record that is not the frozen baseline, by the raw digest pinned here
(`frozen_problems`); `check --fresh` holds a fresh run to it, answers and results object
for object (`fresh_problems`). Neither approves performance. `compare` holds a candidate
to it for #592 (`compare`): matched runs, the fold's writes per array and repetition, its
partitions, regressions and costs; it approves no speedup either (``SCOPE``). `compare
--ticket 593` holds it for #593 (`compare_593`): one Dense Top-Hit Index build, every
Dense grid shard written once with the band workers' writes recorded, every crossover
written, and the combined finalisation criterion per crossover world and worker count.
`paired MANIFEST` judges a paired rerun (`paired_report`): the #591 baseline's own code,
wrapped as its harness wrapped it (`LEGACY_WRAPPED`), and a candidate's, run in turn slot
by slot, the candidate's medians judged against the paired baseline's; the frozen record
stays the frozen reference and gate. Every cost report gives the parent's and the band
workers' shard write bytes apart, and the workers' own timers apart from elapsed time
(`COST_SCOPE`).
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
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np

from benchmarks._artifact import commit, tree_fingerprint, write_artifact
from benchmarks._hybrid_world import WORKLOADS, World, build_world, not_imputed, verify_world
from benchmarks._rss import PeakSampler, tree_rss_bytes
from opengwasdb.model.record_values import is_sha256

#: BLAS pools pinned so a worker count is the only parallelism (the `test` task's setting).
THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
#: The budget every invocation must stay inside (#591), enforced while it runs.
BUDGET = {"rss_gib": 4.0, "scratch_gib": 4.0, "seconds_per_invocation": 300}
#: How often the parent reads a child's tree RSS and its directory's bytes, in seconds.
SAMPLING = {"rss_s": 0.005, "scratch_s": 0.25, "phase_rss_s": 0.005}
_GIB = 1024**3
#: What a baseline covers (#591 ruling): every world, 1 and 2 workers, three repetitions.
PROTOCOL: dict[str, Any] = {"workloads": ("sparse", "dense", "no-crossover"),
                            "workers": (1, 2), "reps": 3}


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

_REAPED = "a child's share is added when it is reaped, to the phase that reaped it"
#: What each charged field counts, and whose. Parent and child counters overlap: the
#: `/proc/self/io` fields include every reaped worker's I/O, which the ``worker_*``
#: fields count again, so the two are never added.
FIELD_SCOPE = {
    "wall_s": "wall time of the phase, exclusive of the phases it calls",
    "cpu_s": "this process's user and system CPU (RUSAGE_SELF): no worker's",
    "worker_cpu_s": f"reaped workers' user and system CPU (RUSAGE_CHILDREN); {_REAPED}",
    **{field: f"/proc/self/io {field}: this process's AND every reaped worker's; "
              f"{_REAPED}; includes worker_read_bytes and worker_write_bytes"
       for field in ("rchar", "wchar", "read_bytes", "write_bytes")},
    "worker_read_bytes": f"reaped workers' block input (ru_inblock x 512); {_REAPED}; "
                         "already inside read_bytes",
    "worker_write_bytes": f"reaped workers' block output (ru_oublock x 512); {_REAPED}; "
                          "already inside write_bytes",
    "shard_writes": "storage writes this process's Store recorder saw, metadata included; "
                    "a forked worker's are absent",
    "shard_write_bytes": "the bytes of shard_writes; a forked worker's are absent",
}


#: The phases a source read is charged to (`counting_source_reads`): the innermost of these
#: functions on the reading call's stack, ``other`` for none. The Overflow's one decode and
#: the summaries it carries (#593), the pre-passes a source before #568 needs, and every
#: later phase that could read the source again.
READ_PHASES: tuple[str, ...] = (
    "_read_source_overflow", "_overflow_floors", "sequence_largest_sample_sizes",
    "grid_floors", "grid_largest_sample_sizes", "_carry_admission_counts", "_build_union_axis",
    "_complete_pending_blocks", "_write_completed_bands", "_finalise_release",
    "_remap_shared_axis", "_write_shared_tables_and_overflow", "_finalize_completed_hybrid",
)


@dataclass
class SourceReads:
    """What this process read of the source release at ``source`` (#593): per component
    (``overflow``, the root's `data.zarr/ragged`; ``dense``, the Dense Component's grid;
    ``root``, anything else), plane and phase (`READ_PHASES`), the cells selected and the
    reads made. A forked band worker's reads are its own process's, never counted here."""

    source: Path
    cells: dict[tuple[str, str, str], int]
    calls: dict[tuple[str, str, str], int]

    def by_plane(self, component: str) -> dict[str, int]:
        """The cells read of each plane of ``component``, every phase summed."""
        out: dict[str, int] = defaultdict(int)
        for (where, plane, _), cells in self.cells.items():
            if where == component:
                out[plane] += cells
        return dict(out)

    def phases(self, component: str) -> set[str]:
        """The phases that read ``component``."""
        return {phase for where, _, phase in self.cells if where == component}

    def report(self) -> dict[str, dict[str, dict[str, dict[str, int]]]]:
        """``component -> plane -> phase -> {cells, calls}``."""
        out: dict[str, Any] = {}
        for key in sorted(self.cells):
            component, plane, phase = key
            out.setdefault(component, {}).setdefault(plane, {})[phase] = {
                "cells": self.cells[key], "calls": self.calls[key]}
        return out


def _store_root(store: Any) -> Path | None:
    """The directory a zarr store reads from, through any wrapper; None for another kind."""
    while store is not None:
        root = getattr(store, "root", None)
        if root is not None:
            return Path(root)
        store = getattr(store, "_store", None)
    return None


def _source_array(source: Path, store_path: Any) -> tuple[str, str] | None:
    """``(component, plane)`` of the array ``store_path`` names, None outside ``source``."""
    root = _store_root(getattr(store_path, "store", None))
    if root is None:
        return None
    path = (root / str(getattr(store_path, "path", ""))).resolve()
    if not path.is_relative_to(source):
        return None
    parts = path.relative_to(source).parts
    if parts[:2] == ("data.zarr", "ragged"):
        return "overflow", "/".join(parts[2:])
    if parts[:2] == ("dense", "data.zarr"):
        return "dense", "/".join(parts[2:])
    return "root", "/".join(parts)


def _read_phase() -> str:
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name in READ_PHASES:
            return frame.f_code.co_name
        frame = frame.f_back
    return "other"


#: The zarr `Array` methods every read goes through, in the reading thread: `__getitem__`
#: and `oindex` reach these, and the async sink below them runs on zarr's own loop thread,
#: where the reader's stack is not.
_SELECTIONS = ("get_basic_selection", "get_orthogonal_selection", "get_coordinate_selection",
               "get_mask_selection", "get_block_selection")


@contextmanager
def counting_source_reads(source: Path) -> Iterator[SourceReads]:
    """Count every zarr read of ``source`` this process makes inside the block, at the
    `zarr.Array` selection methods (`_SELECTIONS`), by component, plane and phase: the cells
    each returns. For a test or a diagnostic run: the stack walk per read is not free, so
    the timed protocol runs never count."""
    import zarr

    reads = SourceReads(Path(source).resolve(), defaultdict(int), defaultdict(int))
    originals = {name: getattr(zarr.Array, name) for name in _SELECTIONS}

    def recording(real: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(real)
        def recorded(self: Any, *args: Any, **kwargs: Any) -> Any:
            found = real(self, *args, **kwargs)
            where = _source_array(reads.source, self.store_path)
            if where is not None:
                key = (*where, _read_phase())
                reads.cells[key] += int(np.size(found))
                reads.calls[key] += 1
            return found
        return recorded

    for name, real in originals.items():
        setattr(zarr.Array, name, recording(real))
    try:
        yield reads
    finally:
        for name, real in originals.items():
            setattr(zarr.Array, name, real)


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
        #: Each forked Dense band worker's shard writes, by band (`_recording_bands`, #593).
        self.worker_bands: dict[int, list[tuple[str, int]]] = {}
        #: Band writers that ran in a fork with no recorder to read: evidence lost.
        self.unrecorded_bands: list[int] = []
        #: Each forked band worker's own timers, by band (`_recording_bands`): overlapping.
        self.worker_timers: dict[int, dict[str, Any]] = {}
        #: The parts a band was written in, by band, where its workers wrote it in column
        #: parts (#599): its writes and timers above are its parts' together.
        self.worker_parts: dict[int, int] = {}
        #: Which code `instrumented` wrapped (`instrumentation`): "593" or "591".
        self.code = ""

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
        from opengwasdb.store.arrays import ShardWriteRecorder

        slices: dict[str, list[tuple[str, int]]] = defaultdict(list)
        bounds = [*self.marks, (len(self.writes), "(outside)")]
        for (start, path), (stop, _) in zip(bounds, bounds[1:], strict=False):
            slices[path] += self.writes[start:stop]
        out: dict[str, dict[str, dict[str, int]]] = {}
        for path, writes in sorted(slices.items()):
            recorder = ShardWriteRecorder()
            recorder.writes = writes
            shards, sizes = recorder.chunk_writes(), recorder.bytes_written_by_array()
            if shards:
                out[path] = {
                    array: {"writes": sum(keys.values()), "shards": len(keys),
                            "bytes": sizes[array]}
                    for array, keys in sorted(shards.items())
                }
        return out

    def worker_writes(self) -> dict[str, dict[str, int]]:
        """``array -> {writes, shards, bytes}`` of the forked band workers' shard writes,
        which this process's recorder never sees (#593)."""
        from opengwasdb.store.arrays import ShardWriteRecorder

        recorder = ShardWriteRecorder()
        recorder.writes = [w for band in sorted(self.worker_bands)
                           for w in self.worker_bands[band]]
        shards, sizes = recorder.chunk_writes(), recorder.bytes_written_by_array()
        return {array: {"writes": sum(keys.values()), "shards": len(keys), "bytes": sizes[array]}
                for array, keys in sorted(shards.items())}

    def worker_time(self) -> dict[str, Any]:
        """The forked band workers' own timers, summed over bands: their wall and CPU time
        and each wrapped phase's wall time by label (a path's last), with the bands they
        cover. Overlapping, never elapsed: see `WORKER_TIMER_SCOPE`."""
        phases: dict[str, dict[str, float]] = defaultdict(lambda: {"wall_s": 0.0, "calls": 0})
        for timer in self.worker_timers.values():
            for path, entry in timer["phases"].items():
                label = path.rsplit("/", 1)[-1]
                phases[label]["wall_s"] += entry["wall_s"]
                phases[label]["calls"] += entry["calls"]
        return {
            "bands": sorted(self.worker_timers),
            "wall_s": round(sum(t["wall_s"] for t in self.worker_timers.values()), 6),
            "cpu_s": round(sum(t["cpu_s"] for t in self.worker_timers.values()), 6),
            "phases": {k: {"wall_s": round(v["wall_s"], 6), "calls": int(v["calls"])}
                       for k, v in sorted(phases.items())},
        }

    def keys_written(self) -> dict[str, dict[str, int]]:
        """``array -> {writes, distinct}`` of the grids' shards over the whole run, this
        process's writes and the band workers' together: a shard written twice has more
        writes than distinct keys, wherever each write was made (#593). Only a key of two
        shard coordinates (``<array>/c/<row>/<column>``) is a grid's: the Overflow's
        sequences share the planes' names (`z`, `se`, `eaf`, `n`) in the root's own store,
        and their keys have one."""
        from opengwasdb.store.arrays import array_key_of_store_key

        writes: dict[str, int] = defaultdict(int)
        keys: dict[str, set[str]] = defaultdict(set)
        for key, _ in [*self.writes, *(w for band in self.worker_bands.values() for w in band)]:
            array = array_key_of_store_key(key)
            if array is not None and len(key.rsplit("/c/", 1)[-1].split("/")) == 2:
                writes[array] += 1
                keys[array].add(key)
        return {array: {"writes": writes[array], "distinct": len(keys[array])}
                for array in sorted(writes)}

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
            "worker_bands": sorted(self.worker_bands),
            "worker_parts": {band: n for band, n in sorted(self.worker_parts.items())},
            "unrecorded_bands": sorted(self.unrecorded_bands),
            "worker_shard_writes": self.worker_writes(),
            "shard_keys_written": self.keys_written(),
            "worker_time": self.worker_time(),
            "instrumented_code": self.code,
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
    # Since #593 the Dense pass places the crossovers on its axis and writes each in its
    # band write: both are the Dense pass's, so charged to it, inside the combined figure.
    (_HYBRID, "_Crossovers.place", "crossover_placement", "mapping"),
    (_HYBRID, "_stored_crossovers", "selection", "mapping"),
    (_DENSE, "_write_crossovers", "crossover_write", "dense_pass.band_write"),
    (_HYBRID, "_require_written", "crossover_check", "records"),
    ("opengwasdb.encoding.association_codec", "AssociationCodec.encode", "encode", "encoding"),
    ("opengwasdb.encoding.planes", "write_dense_cells", "write_dense_cells", "plane_writes"),
    ("opengwasdb.encoding.planes", "_merged", "side_table_merge", "side_tables"),
    ("opengwasdb.encoding.planes", "write_exact_table", "side_table_write", "side_tables"),
    # The z overflow, EAF and SE exception tables share their one read.
    ("ogquery.encoding.codec", "SparseExactTable.read", "side_table_read", "side_tables"),
    (_HYBRID, "_publish_crossover_records", "records", "records"),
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

#: The #591 baseline's own fold (9b4a1129), which #593 removed: wrapped, with the labels
#: and categories its harness gave them, where the package measured is that code (a paired
#: rerun of the baseline, `instrumentation`), so both sides are charged alike.
LEGACY_WRAPPED: tuple[tuple[str, str, str, str], ...] = (
    (_HYBRID, "_Overwritten.read", "prior_state_read", "prior_reads"),
    (_HYBRID, "_fold_panel_crossovers", "fold", "mapping"),
    (_HYBRID, "_write_crossover_cells", "write_cells", "plane_writes"),
    (_HYBRID, "_fold_exact_se", "se_exact", "plane_writes"),
    (_HYBRID, "_fold_sample_sizes", "n_grid", "n_grid"),
    (_HYBRID, "build_dense_top_hit_indexes", "dense_index_build_after_fold",
     "indexing.dense_after_fold"),
    (_HYBRID, "_recount_dense_hits", "dense_hit_counts_after_fold",
     "indexing.dense_after_fold"),
)
#: The labels of the fold #593 removed, with their categories: the frozen baseline's runs
#: (#591) and #592's carry them, and are summarised by them still.
RETIRED: tuple[tuple[str, str], ...] = tuple((label, c) for _, _, label, c in LEGACY_WRAPPED)
#: What only the code since #593 has: the crossovers placed, written in the band write and
#: checked. The #591 baseline's code has none of them and every `LEGACY_WRAPPED`.
SINCE_593 = ((_HYBRID, "_Crossovers.place"), (_DENSE, "_write_crossovers"),
             (_HYBRID, "_require_written"))

#: Each wrapped label's category, and each retired one's.
CATEGORY = {label: category for _, _, label, category in (*WRAPPED, *LEGACY_WRAPPED)}
#: Categories that own every phase they call: the Dense pass (its innermost Dense label)
#: and the after-fold Dense index build, so work they call is charged to them once.
_OWNING = ("dense_pass", "indexing.dense_after_fold")
#: The write path #592 changed, timed per plane: the grouped whole-shard writer, and the
#: #591 baseline's per-shard one it replaced (in the planes module and the Hybrid's).
_SHARD_WRITER = "write_shard_groups"
_LEGACY_SHARD_WRITER = "write_shard_cells"
#: The partition of a batch of cells by shard (#592), timed and counted per placement.
_PARTITION = "partition"
#: Labels charged to the category of the phase that calls them: the plane writer and the
#: partition run inside the fold's own phases (its plane writes, `se_exact`, the `n` grid),
#: so neither moves time between categories. ``write_shard_cells[`` is the baseline's
#: (#591) spelling of the writer.
_INHERITING = (f"{_SHARD_WRITER}[", "write_shard_cells[", _PARTITION)


def _resolve(module: str, attribute: str) -> tuple[Any, str]:
    import importlib

    owner: Any = importlib.import_module(module)
    *parents, name = attribute.split(".")
    for parent in parents:
        owner = getattr(owner, parent)
    return owner, name


def _resolves(module: str, attribute: str) -> bool:
    try:
        owner, name = _resolve(module, attribute)
    except (ImportError, AttributeError):
        return False
    return hasattr(owner, name)


def instrumentation() -> tuple[str, tuple[tuple[str, str, str, str], ...]]:
    """Which code the imported package is, and what is wrapped in it: ``"593"`` (every
    `SINCE_593` function and no `LEGACY_WRAPPED` one) wraps `WRAPPED`; ``"591"``, the
    #591 baseline's fold (every `LEGACY_WRAPPED` and no `SINCE_593`), wraps those of
    `WRAPPED` it has and `LEGACY_WRAPPED`. Anything else is refused: a phase half wrapped
    would charge its time to another."""
    since = [_resolves(m, a) for m, a in SINCE_593]
    legacy = [_resolves(m, a) for m, a, _, _ in LEGACY_WRAPPED]
    if all(since) and not any(legacy):
        return "593", WRAPPED
    if all(legacy) and not any(since):
        return "591", (*(w for w in WRAPPED if w[:2] not in SINCE_593), *LEGACY_WRAPPED)
    raise RuntimeError(
        f"the package is neither #593's code nor the #591 baseline's: it has "
        f"{sum(since)} of {len(since)} functions since #593 and {sum(legacy)} of "
        f"{len(legacy)} of the baseline's fold")


def _plane_name(array: Any) -> str:
    return str(getattr(array, "path", None) or getattr(array, "name", "?")).rsplit("/", 1)[-1]


def _timing_shard_writes(ledger: Ledger, original: Callable[..., Any],
                         writer: str = _SHARD_WRITER) -> Callable[..., Any]:
    """`write_shard_groups` (or the baseline's ``writer``, `write_shard_cells`), its time
    charged by plane and the shards its cells touch counted (``shard_groups[<plane>]``,
    for the grouped writer); its writes are the recorder's."""

    @functools.wraps(original)
    def wrapper(array: Any, groups: Any, *args: Any, **kwargs: Any) -> Any:
        plane = _plane_name(array)
        ledger.counters[f"calls.{writer}[{plane}]"] += 1
        if writer == _SHARD_WRITER:
            ledger.counters[f"shard_groups[{plane}]"] += len(groups)
        with ledger.phase(f"{writer}[{plane}]"):
            return original(array, groups, *args, **kwargs)

    return wrapper


def placement_key(placement: Any) -> str:
    """A placement as a counter names it: ``<shape>/<shards>``, e.g. ``540000x32/100000x1024``."""
    shards = "unsharded" if placement.shards is None else "x".join(map(str, placement.shards))
    return f"{'x'.join(map(str, placement.shape))}/{shards}"


def _counting_partitions(ledger: Ledger, original: Callable[..., Any]) -> Callable[..., Any]:
    """`ShardGroups.of`, timed, and counted by placement: ``partitions[<placement>]`` the
    partitions made, ``partition_groups[<placement>]`` the shards their cells touch,
    ``partitioned_cells`` the cells."""

    @functools.wraps(original)
    def wrapper(cls: Any, rows: Any, cols: Any, placement: Any) -> Any:
        with ledger.phase(_PARTITION):
            groups = original(cls, rows, cols, placement)
        key = placement_key(placement)
        ledger.counters[f"partitions[{key}]"] += 1
        ledger.counters[f"partition_groups[{key}]"] += len(groups)
        ledger.counters["partitioned_cells"] += groups.n_cells
        return groups

    return wrapper


def _recording_bands(
    original: Callable[..., Any], parent: int, into: Path, ledger: Ledger | None = None,
) -> Callable[..., Any]:
    """The Dense pass's band writer, which in a forked worker writes to ``into`` (one file
    a unit: a band, or one column part of a band, #599) the shard writes its unit made,
    since the parent's recorder sees only its own process's (#593), and the unit's own
    timers: its wall and CPU time in the worker and, with ``ledger`` (the worker's forked
    copy), the wrapped phases it ran there, each by its path (a crossover write's). These
    run at once in every worker and inside the parent's band write: never added to an
    elapsed time (`WORKER_TIMER_SCOPE`). In the parent (one worker) it is the writer
    itself, charged to the parent's ledger as ever."""

    @functools.wraps(original)
    def wrapper(plan: Any, band: int, part: Any = None) -> Any:
        args = (plan, band) if part is None else (plan, band, part)
        if os.getpid() == parent:
            return original(*args)
        from opengwasdb.store import arrays as store_arrays

        recorder = store_arrays._WRITE_RECORDER
        start = None if recorder is None else len(recorder.writes)
        held = {} if ledger is None else {p: v.copy() for p, v in ledger.exclusive.items()}
        calls = {} if ledger is None else dict(ledger.calls)
        cpu, began = time.process_time(), time.perf_counter()
        result = original(*args)
        wall, cpu = time.perf_counter() - began, time.process_time() - cpu
        writes = None if recorder is None or start is None else recorder.writes[start:]
        phases = {} if ledger is None else {
            path: {"wall_s": round(float(v[0] - held.get(path, np.zeros(len(_FIELDS)))[0]), 6),
                   "calls": ledger.calls[path] - calls.get(path, 0)}
            for path, v in ledger.exclusive.items()
            if ledger.calls[path] != calls.get(path, 0)
        }
        columns = None if part is None else [int(c) for c in part.columns]
        record = {"band": band, "columns": columns, "pid": os.getpid(), "writes": writes,
                  "wall_s": round(wall, 6), "cpu_s": round(cpu, 6), "phases": phases}
        unit = "" if columns is None else f"-columns-{columns[0]}-{columns[1]}"
        (into / f"band-{band}{unit}-{os.getpid()}.json").write_text(json.dumps(record))
        return result

    return wrapper


def collect_worker_bands(ledger: Ledger, into: Path) -> None:
    """The band workers' records into ``ledger``, a band's parts (#599) taken together: its
    writes, wall and CPU time and phases summed, so it counts as a band written whole does.
    A unit recorded twice, or a band recorded both whole and in parts, is refused: a worker
    writes each unit once, and a second record would count its writes twice."""
    units: dict[int, set[Any]] = defaultdict(set)
    for path in sorted(into.glob("band-*.json")):
        record = json.loads(path.read_text())
        band, columns = int(record["band"]), record.get("columns")
        unit = None if columns is None else tuple(columns)
        if unit in units[band] or (units[band] and (unit is None or None in units[band])):
            raise RuntimeError(f"band {band} recorded by two workers")
        units[band].add(unit)
        if unit is not None:
            ledger.worker_parts[band] = len(units[band])
        _take_worker_unit(ledger, band, record)


def _take_worker_unit(ledger: Ledger, band: int, record: dict[str, Any]) -> None:
    """One unit's record added to its band's: a band any of whose units recorded no writes
    is unrecorded."""
    if record["writes"] is None:
        if band not in ledger.unrecorded_bands:
            ledger.unrecorded_bands.append(band)
        ledger.worker_bands.pop(band, None)
    elif band not in ledger.unrecorded_bands:
        ledger.worker_bands.setdefault(band, []).extend(
            (str(k), int(n)) for k, n in record["writes"])
    if "wall_s" not in record:
        return
    timer = ledger.worker_timers.setdefault(band, {"wall_s": 0.0, "cpu_s": 0.0, "phases": {}})
    timer["wall_s"] += float(record["wall_s"])
    timer["cpu_s"] += float(record["cpu_s"])
    for path, entry in record["phases"].items():
        held = timer["phases"].setdefault(path, {"wall_s": 0.0, "calls": 0})
        held["wall_s"] += float(entry["wall_s"])
        held["calls"] += int(entry["calls"])


def _wrapping(ledger: Ledger, label: str, original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ledger.counters[f"calls.{label}"] += 1
        with ledger.phase(label):
            result = original(*args, **kwargs)
        if label == "crossover_placement":
            # Placement judges no crossover where no variant crosses (#593): none folded.
            ledger.counters["crossovers_folded"] += 0
            ledger.counters["crossovers_left_out"] += 0
        if label == "selection":
            ledger.counters["crossovers_folded"] += int(np.count_nonzero(result[0]))
            ledger.counters["crossovers_left_out"] += int(np.sum(result[1]))
        if label == "crossover_check":
            # The crossovers the Dense pass's bands wrote, every worker's included (#593).
            ledger.counters["crossovers_written"] += 0 if result is None else result.n_cells
        return result

    return wrapper


@contextmanager
def instrumented(ledger: Ledger, workers: Path | None = None) -> Iterator[None]:
    """Every function `instrumentation` names for the code imported, its grouped shard
    writer (or the #591 baseline's per-shard one) and the partition of its cells where it
    has one, charged to ``ledger`` for the duration; each restored after, whatever happens.
    ``ledger.code`` says which code it was. With ``workers``, the Dense pass's band writer
    records each forked worker's shard writes and timers there (`_recording_bands`)."""
    restore: list[tuple[Any, str, Any]] = []
    ledger.code, wrapped_here = instrumentation()
    try:
        if workers is not None:
            owner, name = _resolve(_DENSE, "_complete_band")
            restore.append((owner, name, getattr(owner, name)))
            setattr(owner, name,
                    _recording_bands(getattr(owner, name), os.getpid(), workers, ledger))
        for module, attribute, label, _ in wrapped_here:
            owner, name = _resolve(module, attribute)
            original = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
            restore.append((owner, name, original))
            if isinstance(original, classmethod):
                wrapped: Any = classmethod(_wrapping(ledger, label, original.__func__))
            else:
                wrapped = _wrapping(ledger, label, original)
            setattr(owner, name, wrapped)
        # The grouped writer where a write against a built grid calls it; since #593 the
        # Hybrid writes no plane of its own. The #591 baseline's fold called its per-shard
        # writer from both modules, and partitioned nothing.
        writers = [(module, writer) for module, writer in (
            ("opengwasdb.encoding.planes", _SHARD_WRITER),
            ("opengwasdb.encoding.planes", _LEGACY_SHARD_WRITER),
            (_HYBRID, _LEGACY_SHARD_WRITER)) if _resolves(module, writer)]
        if not writers:
            raise RuntimeError("the package has no shard writer this harness knows")
        for module, writer in writers:
            owner, name = _resolve(module, writer)
            restore.append((owner, name, getattr(owner, name)))
            setattr(owner, name, _timing_shard_writes(ledger, getattr(owner, name), writer))
        if _resolves("opengwasdb.store.shard_groups", "ShardGroups.of"):
            owner, name = _resolve("opengwasdb.store.shard_groups", "ShardGroups.of")
            original = owner.__dict__[name]
            restore.append((owner, name, original))
            setattr(owner, name, classmethod(_counting_partitions(ledger, original.__func__)))
        yield
    finally:
        for owner, name, original in reversed(restore):
            setattr(owner, name, original)


# ── one measured completion ────────────────────────────────────────────────────────


def measure(run: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
    """``run()`` under the ledger, the wrappers and the Store's write recorder; its result
    and the ledger's report, the whole run as the one root phase ``complete_hybrid``."""
    from opengwasdb.store.arrays import count_shard_writes

    with count_shard_writes() as recorder, tempfile.TemporaryDirectory() as workers:
        ledger = Ledger(recorder.writes)
        with ledger.sampling(), instrumented(ledger, Path(workers)), ledger.phase(
            "complete_hybrid"
        ):
            result = run()
        collect_worker_bands(ledger, Path(workers))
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
    owning label (`_OWNING`) encloses it; an inheriting label's (`_INHERITING`) is its
    caller's; the root's own time is ``unattributed``."""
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
    if label.startswith(_INHERITING) and len(labels) > 1:
        return category_of("/".join(labels[:-1]))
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
    value: z, SE, EAF, N and its basis, no score), ``imputed`` (a fill: N and basis, a
    score, and what ADR 0116's precision model makes of it) or ``absent`` (no
    association). ``component`` is where the variant lives: ``dense`` or ``overflow``.

    A fill's ``eaf`` is the target's panel EAF, ``reference_n`` its Analysis's reference
    N and ``se_scale`` the block's ``s``: the median, over the Analysis's observed tags
    of the target's block, of ``SE x sqrt(2p(1 - p) n)``, ``p`` the tag's panel EAF and
    ``n`` its source N where the Analysis keeps one, else ``reference_n``. Its SE must be
    ``s / sqrt(2p(1 - p) x reference_n x r)`` and its effective N ``reference_n x r``,
    ``r`` its score (ADR 0116, decision 3)."""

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
    reference_n: float | None = None
    se_scale: float | None = None
    #: A fill's score code (of 254) and z: the fit's output, pinned from the verified
    #: frozen baseline (``tiny``'s from its smoke run), since no formula of the world
    #: gives them.
    code: int | None = None


def _observed(case: str, a: str, cpra: str, component: str, z: float, se: float, eaf: float,
              n: float, basis: str, *, exact: bool = False) -> Probe:
    return Probe(case, a, cpra, "observed", component, z, se, eaf, n, basis, exact)


def _fill(case: str, a: str, cpra: str, n_basis: str, eaf: float, s: float,
          pinned: tuple[int, float]) -> Probe:
    """A fill of an Analysis whose reference N, and N, is the declared 20,000: no Analysis
    of a world stores an N above it, and a varying N reaches it (``_hybrid_world``), so
    these probes cannot tell ADR 0116's largest-stored-N rule from the declared N; #596
    holds distinct values. ``pinned`` is its score code and z."""
    return Probe(case, a, cpra, "imputed", z=pinned[1], eaf=eaf, n=20000.0,
                 n_basis=n_basis, reference_n=20000.0, se_scale=s, code=pinned[0])


def _probes(
    *, folded: str, fill: tuple[str, str, str], floor: str, failed: tuple[str, str],
    stored: tuple[str, float, float, float, float], exception: tuple[str, str, float, float],
    excluded: tuple[str, float, float, float], control: tuple[str, float, float, float],
    tag: tuple[str, float, float, float], values: dict[str, tuple[float, float, float]],
    target_eaf: float, scales: tuple[float, float],
    pinned: tuple[tuple[int, float], tuple[int, float]],
) -> tuple[Probe, ...]:
    """A world's probes. Its block 0 holds them all: target ``j`` = 10, crossover sites
    ``j`` = 11 and the floor site ``j`` = 7, its first crossover ``j`` = 3 and its control.
    ``folded`` is where a crossover site lives once completed; ``scales`` are the two
    fills' ``s`` (`Probe`), the filled Analysis's then the stored-N one's; ``pinned`` their
    score codes and z."""
    a_fill, target, crossover = fill
    a_failed, failed_target = failed
    a_stored, n_stored, z_s, se_s, eaf_s = stored
    return (
        _fill("target_filled", a_fill, target, "analysis_level", target_eaf, scales[0],
              pinned[0]),
        _observed("crossover_in_filled_block", a_fill, crossover, folded,
                  *values["crossover_in_filled_block"], 20000.0, "analysis_level"),
        _observed("floor_crossover_in_filled_block", a_fill, floor, folded,
                  *values["floor_crossover_in_filled_block"], 20000.0, "analysis_level"),
        Probe("target_failed", a_failed, failed_target, "absent"),
        _observed("crossover_in_failed_block", a_failed, crossover, folded,
                  *values["crossover_in_failed_block"], 20000.0, "analysis_level"),
        _observed("crossover_with_stored_n", a_stored, crossover, folded, z_s, se_s, eaf_s,
                  n_stored, "stored"),
        _fill("target_filled_beside_stored_n", a_stored, target, "fallback", target_eaf,
              scales[1], pinned[1]),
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
#: filled pair was found in a completed release, then held as a literal. A fill's ``s``
#: is worked from its block's 96 (``tiny``: 8) observed tags at 6 places, its EAF is the
#: target's panel EAF, ``0.1 + 0.3 ((5 i) % 7) / 6`` (4 places).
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
        target_eaf=0.1, scales=(0.967187, 0.959753),
        pinned=((201, -0.974609375), (194, -0.4111328125)),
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
        target_eaf=0.2, scales=(0.959746, 0.960733),
        pinned=((201, 2.8115234375), (197, -1.7197265625)),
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
        target_eaf=0.1, scales=(0.97359, 0.959738),
        pinned=((203, 2.654296875), (198, -3.1640625)),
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
        target_eaf=0.1, scales=(0.937612, 0.95734),
        pinned=((204, -2.8203125), (199, -4.5810546875)),
    ),
}

#: z is `int16_fixed` at scale 1024: a code is within half a step of the source's z.
_Z_HALF_STEP = 1 / 2048
#: The source's own rounding: z is ES / SE of 6 significant figures; SE 6 places.
_SLACK = 1e-4
#: Every field the Store Reader returns for a cell: a record lacking one is refused, never
#: read as an absent value.
READER_FIELDS = ("variant_index", "analysis_index", "z", "se", "beta", "pval", "eaf", "n",
                 "n_basis", "r2_pred", "effective_n", "association_status")


def _se_half_step(encoding: dict[str, Any]) -> float:
    """How far, in log, a decoded SE can sit from the SE it was coded from: the owner's
    (`compare_store_releases.se_log_half_step`)."""
    from benchmarks.compare_store_releases import se_log_half_step

    return se_log_half_step(encoding)


def _eaf_half_step(encoding: dict[str, Any]) -> float:
    """How far, in logit, a decoded EAF can sit from its source: half the residual code's
    step (ogquery's `EafEncoding`), 0 for an exact `float32` plane."""
    from ogquery.encoding.plan import EafEncoding

    eaf = EafEncoding.from_manifest(encoding["eaf"])
    return eaf.worst_case_relative_error if eaf.is_residual else 0.0


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def judge_probe(
    probe: Probe, found: dict[str, Any] | None, component: str | None,
    encoding: dict[str, Any],
) -> list[str]:
    """What is wrong with ``found`` as ``probe``'s answer; empty when nothing is. Each
    check is the probe's literal against the value the Store Reader returned; ``encoding``
    is the manifest's of the component the cell was found in."""
    where = f"{probe.case} ({probe.analysis_id} at {probe.cpra})"
    if probe.kind == "absent":
        return [] if found is None else [f"{where}: holds {found!r}, expected no association"]
    if not found:
        return [f"{where}: no association, expected {probe.kind}"]
    lacking = [field for field in READER_FIELDS if field not in found]
    if lacking:
        return [f"{where}: the record lacks {lacking}"]
    problems = [f"{where}: {problem}" for problem in _reader_value_problems(probe, found)]
    if problems:
        return problems

    def require(ok: bool, what: str) -> None:
        if not ok:
            problems.append(f"{where}: {what}")

    require(found["association_status"] == probe.kind,
            f"status {found['association_status']!r}, expected {probe.kind!r}")
    require(component == probe.component, f"in {component}, expected {probe.component}")
    require((found["n"], found["n_basis"]) == (probe.n, probe.n_basis),
            f"N {(found['n'], found['n_basis'])}, expected {(probe.n, probe.n_basis)}")
    if probe.kind == "imputed":
        _judge_fill(probe, found, encoding, require)
        return problems
    require(found["r2_pred"] is None, f"score {found['r2_pred']!r}, expected none")
    require(found["effective_n"] is None,
            f"effective N {found['effective_n']!r}, expected none for an observation")
    z, se, eaf = found["z"], found["se"], found["eaf"]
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
        bound = _se_half_step(encoding) + _SLACK
        require(se > 0 and abs(math.log(se / probe.se)) <= bound, f"SE {se}, expected {probe.se}")
    bound = _eaf_half_step(encoding) + _SLACK
    require(0 < eaf < 1 and abs(_logit(eaf) - _logit(probe.eaf)) <= bound,
            f"EAF {eaf}, expected {probe.eaf}")
    return problems


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(
        value)


def _index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _reader_value_problems(probe: Probe, found: dict[str, Any]) -> list[str]:
    """Each reader field a value it can hold: indices whole and the Analysis's own, z,
    SE, beta, p, EAF and N finite numbers in range, beta the reader's ``z SE`` (to
    float rounding), and the basis and status text."""
    problems = []
    if not _index(found["variant_index"]):
        problems.append(f"variant index {found['variant_index']!r}")
    if found["analysis_index"] != int(probe.analysis_id[1:]) or not _index(
            found["analysis_index"]):
        problems.append(f"Analysis index {found['analysis_index']!r}, expected "
                        f"{int(probe.analysis_id[1:])}")
    for field in ("z", "se", "beta", "pval", "eaf", "n"):
        if not _number(found[field]):
            problems.append(f"{field} {found[field]!r} is not a finite number")
    if problems:
        return problems
    if not 0 <= found["pval"] <= 1:
        problems.append(f"p {found['pval']!r} outside [0, 1]")
    if found["se"] <= 0 or found["n"] <= 0:
        problems.append(f"SE {found['se']!r} or N {found['n']!r} not positive")
    elif abs(found["beta"] / found["se"] - found["z"]) > 1e-6 * max(1.0, abs(found["z"])):
        problems.append(f"beta {found['beta']!r} is not z {found['z']!r} times SE")
    if not isinstance(found["n_basis"], str) or not isinstance(
            found["association_status"], str):
        problems.append("N basis or status is not text")
    return problems


def _judge_fill(probe: Probe, found: dict[str, Any], encoding: dict[str, Any],
                require: Callable[[bool, str], None]) -> None:
    """A fill against ADR 0116's precision model: its score a code ``k / 254`` in (0, 1],
    its effective N ``reference_n x k / 254``, its SE ``s / sqrt(2p(1 - p) reference_n
    r)`` within two SE half steps (the tags' decoded SE move ``s`` by one, the fill's own
    code by another), its EAF the target's panel EAF and its z a number."""
    from opengwasdb.encoding.r2_pred import R2_SCALE

    assert probe.eaf is not None and probe.reference_n is not None
    assert probe.se_scale is not None and probe.code is not None and probe.z is not None
    r2 = found["r2_pred"]
    if not _number(r2) or not 0 < r2 <= 1:
        require(False, f"score {r2!r}, expected one in (0, 1]")
        return
    code = round(r2 * R2_SCALE)
    require(r2 == code / R2_SCALE, f"score {r2!r} is no code of {R2_SCALE}")
    require(code == probe.code, f"score code {code}, expected the pinned {probe.code}")
    expected_n = probe.reference_n * code / R2_SCALE
    effective = found["effective_n"]
    require(effective is not None and math.isclose(effective, expected_n, rel_tol=1e-12),
            f"effective N {effective!r}, expected {expected_n} (reference N x score)")
    z, se, eaf = found["z"], found["se"], found["eaf"]
    require(abs(z - probe.z) <= 1e-9, f"z {z!r}, expected the pinned {probe.z}")
    p = probe.eaf
    expected_se = probe.se_scale / math.sqrt(2 * p * (1 - p) * expected_n)
    bound = 2 * _se_half_step(encoding) + _SLACK
    require(se is not None and se > 0 and abs(math.log(se / expected_se)) <= bound,
            f"SE {se!r}, expected {expected_se:.6g} (s / sqrt(2pq x effective N))")
    bound = _eaf_half_step(encoding) + _SLACK
    require(eaf is not None and 0 < eaf < 1 and abs(_logit(eaf) - _logit(p)) <= bound,
            f"EAF {eaf!r}, expected the panel's {p}")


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


#: What a reference records; each must be there and hold something.
REFERENCE_KEYS = ("validate", "observed_view", "probes", "arrays", "tables", "quality",
                  "manifests", "top_hit_counts")
#: What each probe's record holds (`read_probes`).
PROBE_RECORD_KEYS = ("analysis_id", "cpra", "kind", "component", "found", "problems")


def reference_problems(ref: dict[str, Any], workload: str) -> list[str]:
    """Why ``ref`` is not a reference, judged alone: a part missing or empty, a failed
    check, a release with no quality rows, or a probe missing, incomplete or wrong. Each
    probe is judged again from the cell it recorded, against the encoding its manifest
    recorded, and must have recorded exactly what that judgement finds: a record's own
    verdict is never taken on trust."""
    problems = [f"no {key}" for key in REFERENCE_KEYS if not ref.get(key)]
    if problems:
        return problems
    # Both verdicts explicit and whole: a missing findings list is no passing check.
    if ref["validate"] != {"ok": True, "failed": []}:
        problems.append(f"validate failed or incomplete: {ref['validate']!r}")
    if ref["observed_view"] != {"passed": True, "failures": []}:
        problems.append(f"check-observed-view failed or incomplete: {ref['observed_view']!r}")
    if not ref["quality"].get("rows"):
        problems.append("no completion_quality rows")
    encodings = {component: ref["manifests"].get(name, {}).get("encoding")
                 for component, name in (("dense", "dense"), ("overflow", "root"))}
    if not all(encodings.values()):
        problems.append(f"a manifest records no encoding: {sorted(ref['manifests'])}")
        return problems
    expected = {probe.case: probe for probe in PROBES.get(workload, ())}
    if not expected:
        problems.append(f"{workload}: no probes")
    if sorted(ref["probes"]) != sorted(expected):
        problems.append(f"probes {sorted(ref['probes'])}, expected {sorted(expected)}")
    for case, probe in expected.items():
        problems.extend(_probe_record_problems(probe, ref["probes"].get(case), encodings))
    return problems


def _probe_record_problems(probe: Probe, record: Any, encodings: dict[str, Any]) -> list[str]:
    if not isinstance(record, dict) or sorted(record) != sorted(PROBE_RECORD_KEYS):
        return [f"{probe.case}: record {record!r} is not a probe's"]
    named = (record["analysis_id"], record["cpra"], record["kind"])
    if named != (probe.analysis_id, probe.cpra, probe.kind):
        return [f"{probe.case}: records {named}, the probe is "
                f"{(probe.analysis_id, probe.cpra, probe.kind)}"]
    component = record["component"]
    if component not in (None, *encodings):
        return [f"{probe.case}: in {component!r}, no component"]
    judged = judge_probe(probe, record["found"], component,
                         encodings[component or probe.component])
    if record["problems"] != judged:
        judged = [*judged, f"{probe.case}: recorded {record['problems']!r}, judged {judged!r}"]
    return judged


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


def over_budget(seconds: float, rss_bytes: float, scratch_bytes: float) -> str | None:
    """Which limit of `BUDGET` an invocation's figures pass, if any."""
    if seconds > BUDGET["seconds_per_invocation"]:
        return f"ran past {BUDGET['seconds_per_invocation']} s ({seconds:.1f} s)"
    if rss_bytes > BUDGET["rss_gib"] * _GIB:
        return f"tree RSS {rss_bytes / _GIB:.2f} GiB over {BUDGET['rss_gib']} GiB"
    if scratch_bytes > BUDGET["scratch_gib"] * _GIB:
        return f"scratch {scratch_bytes / _GIB:.2f} GiB over {BUDGET['scratch_gib']}"
    return None


def invoke(
    argv: list[str], scratch: Path, log: Path, result: Path, *, also: tuple[Path, ...] = (),
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run this script's ``argv`` in a fresh interpreter, inside the budget: its process
    tree's RSS and the bytes under ``scratch`` (and ``also``) sampled while it runs, its
    process group killed the moment either is over budget or it runs past its time, and
    the budget held again once it has exited, to the samplers' last readings and its
    whole wall time: a limit passed between the last check and the exit is refused too.
    Returns what it wrote to ``result``, with the resources it used. ``env`` is set in the
    child's environment beside the thread settings (`prepass`'s frozen package)."""
    tmp = scratch / "tmp"
    tmp.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(Path(__file__).resolve()), *argv, "--result", str(result)]
    env = {**os.environ, **THREAD_ENV, **(env or {}), "TMPDIR": str(tmp)}
    started, load = time.perf_counter(), list(os.getloadavg())
    breach = None
    with log.open("w") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True)
        rss = PeakSampler(lambda: tree_rss_bytes(child.pid), SAMPLING["rss_s"])
        disk = PeakSampler(lambda: sum(_dir_bytes(p) for p in (scratch, *also)),
                           SAMPLING["scratch_s"])
        try:
            with rss, disk:
                while child.poll() is None:
                    failed = rss.failed or disk.failed
                    breach = (f"a sampler failed: {failed}" if failed else
                              over_budget(time.perf_counter() - started, rss.peak, disk.peak))
                    if breach:
                        break
                    time.sleep(0.05)
        except RuntimeError as error:  # a reading failed, seen as the samplers stopped
            breach = breach or f"a sampler failed: {error}"
        finally:
            if child.poll() is None:  # whatever stopped the watch, the child goes with it
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    wall = time.perf_counter() - started
    if breach:
        raise SystemExit(f"{' '.join(argv[:2])}: stopped, {breach}; see {log}")
    breach = over_budget(wall, rss.peak, disk.peak)
    if breach:
        raise SystemExit(f"{' '.join(argv[:2])}: over budget at exit, {breach}; see {log}")
    if child.returncode != 0:
        raise SystemExit(f"{' '.join(argv[:2])} failed ({child.returncode}); see {log}")
    measured: dict[str, Any] = json.loads(result.read_text())
    measured["invocation"] = {
        "wall_s": round(wall, 3), "loadavg_start": load,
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
    if args.step == "prepass":
        floors_of, largest_of = frozen_prepass_functions()
        write_artifact(result, time_frozen_prepass(
            world_root / "source.opengwasdb", args.reps, floors_of, largest_of))
        return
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
    if args.step == "restart":
        write_artifact(result, restart_child(args, world, release))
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
        if run["reference"]["problems"] != []:
            raise SystemExit(f"{name}: not a reference: {run['reference']['problems']!r}")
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
    trusted = None
    if set(args.workloads) & set(PROTOCOL["workloads"]):
        trusted = json.loads(FROZEN.read_text())
        if frozen_problems(trusted):
            raise SystemExit(f"{FROZEN} is not the frozen baseline: {frozen_problems(trusted)}")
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
                if trusted is not None:  # a known world's answer is the verified one
                    ref["problems"] += pinned_problems(name, ref["reference"], trusted)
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
    record["scope"] = SCOPE
    write_artifact(args.out, record)


# ── what a record is, and what it is not ───────────────────────────────────────────

#: #591's ruling, recorded for #592-#594 to apply; no code here computes a verdict from
#: it. A regression is a median slower by more than the greater of ``regression_fraction``
#: and ``regression_s``, phase for equivalent phase or in total; #593 needs its median
#: combined finalisation ``improvement_fraction_593`` lower on both crossover worlds at
#: each worker count, work moved into the Dense output included.
CRITERIA: dict[str, Any] = {
    "protocol": "the same workload before and after, at comparable host load and cache "
                "state, BLAS at one thread, 1 and 2 workers, 3 repetitions each; medians "
                "of per-run sums, with ranges; an inconclusive result needs a paired rerun "
                "before any improvement is claimed",
    "regression_fraction": 0.10, "regression_s": 0.3, "improvement_fraction_593": 0.10,
    "budget": BUDGET,
}

#: What a record measures, what it cannot, and who owns the rest (17 Dec ruling). It is
#: written into every record and checked there (`baseline_problems`).
SCOPE: dict[str, Any] = {
    "approves": "nothing: a record is a baseline of answers and costs, never a verdict on "
                "performance; no speedup has been accepted",
    "counters": FIELD_SCOPE,
    "overlapping_counters": "rchar, wchar, read_bytes and write_bytes include the "
                            "worker_read_bytes and worker_write_bytes of every reaped worker: "
                            "never add them",
    "partial_counters": "at n_workers >= 2 the Dense pass runs in forked workers whose shard "
                        "writes the recorder does not see: shard_writes and "
                        "shard_write_bytes under dense_pass.* are this process's only, and "
                        "no figure infers the workers'; at n_workers 1 they are complete",
    "peak_rss_bytes": "tree RSS (this process and its live descendants), sampled: a lower "
                      "bound beside its sample count; a page two forks share counts twice",
    "criteria": CRITERIA,
    "downstream": {
        "592": "before any comparison: matched host, configuration, cache protocol, "
               "repetitions, resource use, answers and validation; the actual partition "
               "count; each fold plane's write count, N included, held on every repetition",
        "593": "worker instrumentation: exactly one Dense index build per run, rewrites "
               "with the workers' activity measured, the Increment check, and the "
               "criteria's combined finalisation improvement",
        "594": "interruption at each declared boundary: work replayed, rewrites of verified "
               "durable groups, wall time against uninterrupted work",
        "597": "splice and its CLI",
    },
}


#: Where the frozen baseline lives, and the SHA-256 of its 18 runs' record as `run` wrote
#: it (`591-logs/fix1/baseline.json`), verified against the archived per-run records by both
#: reviews of 17 Dec. Pinned here, outside the file it authenticates.
FROZEN = Path(__file__).resolve().parents[1] / (
    "docs/benchmark-output/opengwasdb_591_hybrid_finalisation_baseline.json")
FROZEN_RAW_SHA256 = "e1f19e57653fb7e88a97d70f77bce9abf5eb3a269f5a554df98c2270cf70c15d"
#: What every measured completion records (`complete_once`), and its result's counts.
COMPLETE_KEYS = ("phases", "peak_rss_bytes", "rss_samples", "counters",
                 "shard_writes_by_path", "result", "summary", "shard_writes", "headline",
                 "invocation")
RESULT_KEYS = ("n_variants", "n_analyses", "n_panel", "n_off_panel", "n_overflow",
               "n_imputed", "n_below_floor")
_READINGS = ("wall_s", "peak_tree_rss_bytes", "peak_scratch_bytes")
_SAMPLE_COUNTS = ("rss_samples", "scratch_samples")


def _nonfinite(value: Any, where: str = "") -> list[str]:
    """Every path holding NaN or Infinity."""
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _nonfinite(v, f"{where}/{k}")]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _nonfinite(v, f"{where}[{i}]")]
    return [where] if isinstance(value, float) and not math.isfinite(value) else []


_LOADS = ("loadavg_start", "loadavg_end")


def _invocation_problems(invocation: Any, where: str) -> list[str]:
    """An invocation's resource evidence: every reading a finite, non-negative number,
    at least one sample of each kind, a load at its start and at its end, and the budget
    held."""
    fields = (*_READINGS, *_SAMPLE_COUNTS, *_LOADS)
    if not isinstance(invocation, dict) or any(f not in invocation for f in fields):
        return [f"{where}: no complete invocation record"]
    bad = [f for f in _READINGS if not _number(invocation[f]) or invocation[f] < 0]
    if bad:
        return [f"{where}: {f} {invocation[f]!r} is not a finite, non-negative reading"
                for f in bad]
    # A run that ran took time and held memory: zero is no reading of it. Scratch may be
    # empty (a reference writes none), but is whole bytes.
    problems = [f"{where}: {f} {invocation[f]!r} is not a positive reading of a run that ran"
                for f, ok in (("wall_s", invocation["wall_s"] > 0),
                              ("peak_tree_rss_bytes", _index(invocation["peak_tree_rss_bytes"])
                               and invocation["peak_tree_rss_bytes"] >= 1),
                              ("peak_scratch_bytes", _index(invocation["peak_scratch_bytes"])))
                if not ok]
    problems += [f"{where}: {f} {invocation[f]!r}, expected whole samples >= 1"
                 for f in _SAMPLE_COUNTS
                 if not _index(invocation[f]) or invocation[f] < 1]
    problems += [f"{where}: {f} {invocation[f]!r} is not a load reading" for f in _LOADS
                 if not _load_reading(invocation[f])]
    breach = over_budget(invocation["wall_s"], invocation["peak_tree_rss_bytes"],
                         invocation["peak_scratch_bytes"])
    if breach:
        problems.append(f"{where}: {breach}")
    return problems


def _load_reading(load: Any) -> bool:
    """Whether ``load`` is what `os.getloadavg` returns, as JSON keeps it."""
    return isinstance(load, list) and len(load) == 3 and all(
        _number(v) and v >= 0 for v in load)


def _own_rss_problems(complete: dict[str, Any], where: str) -> list[str]:
    """The completion's own sampled tree RSS (`Ledger.sampling`): whole samples, at
    least one, and a whole peak above zero, no lower than any phase's and inside the
    budget."""
    peak, samples = complete["peak_rss_bytes"], complete["rss_samples"]
    phases = [phase.get("peak_rss_bytes") for phase in complete["phases"].values()]
    if not all(_index(p) for p in phases):
        return [f"{where}: a phase's own RSS peak is not a whole number of bytes"]
    if (not _index(peak) or not _index(samples) or samples < 1 or peak < 1
            or peak < max(phases, default=0) or peak > BUDGET["rss_gib"] * _GIB):
        return [f"{where}: the completion's own RSS peak {peak!r} from {samples!r} "
                "samples is not a reading of its phases inside the budget"]
    return []


def _run_problems(run_: dict[str, Any], w: World, answer: str) -> list[str]:
    """One run judged against its world's answer and the budget, and its derived figures
    worked again from its phases: a summary, shard write table or headline that is not its
    phases' is refused."""
    where = f"{run_.get('n_workers')} worker(s), repetition {run_.get('rep')}"
    complete, ref = run_.get("complete") or {}, run_.get("reference") or {}
    lacking = [key for key in COMPLETE_KEYS if key not in complete]
    if lacking or "problems" not in ref:
        return [f"{where}: lacks {lacking or ['the reference problems']}"]
    problems = []
    if not is_sha256(run_.get("reference_sha256")) or run_["reference_sha256"] != answer:
        problems.append(f"{where}: another answer than the world's")
    if not isinstance(ref["problems"], list):
        problems.append(f"{where}: reference problems {ref['problems']!r}, not an explicit "
                        "list of findings")
    elif ref["problems"]:
        problems.append(f"{where}: its reference failed: {ref['problems']}")
    problems += _run_reference_problems(ref, where)
    problems += _own_rss_problems(complete, where)
    result = complete["result"]
    if not isinstance(result, dict) or sorted(result) != sorted(RESULT_KEYS) or not all(
            _index(v) for v in result.values()):
        problems.append(f"{where}: result {result!r} is not the completion's counts")
    problems += _invocation_problems(complete["invocation"], f"{where}, completion")
    problems += _invocation_problems(ref.get("invocation"), f"{where}, reference")
    worked = {
        "summary": summarise(complete["phases"]),
        "shard_writes": shard_writes_by_category(complete["shard_writes_by_path"]),
    }
    worked["headline"] = headline({**complete, **worked}, w)
    problems += [f"{where}: {key} is not its phases'" for key, value in worked.items()
                 if value != complete[key]]
    return problems


#: What a run's own reference record holds: its findings, its time and its invocation;
#: a verdict beside them would be a second, possibly contradictory, one.
RUN_REFERENCE_KEYS = ("invocation", "problems", "reference_s")


def _run_reference_problems(ref: dict[str, Any], where: str) -> list[str]:
    """A run's reference record: exactly `RUN_REFERENCE_KEYS`, and a reference time that
    is positive and inside its invocation's wall time."""
    if sorted(ref) != sorted(RUN_REFERENCE_KEYS):
        return [f"{where}: reference record keys {sorted(ref)}, expected "
                f"{sorted(RUN_REFERENCE_KEYS)}"]
    took, wall = ref["reference_s"], (ref.get("invocation") or {}).get("wall_s")
    if not (_number(took) and _number(wall) and 0 < took <= wall):
        return [f"{where}: reference_s {took!r} is not a time inside its invocation's {wall!r}"]
    return []


def _workload_problems(record: dict[str, Any], name: str) -> list[str]:
    w = WORKLOADS[name]
    if record.get("dimensions") != w.record():
        return [f"dimensions {record.get('dimensions')}, not the workload's {w.record()}"]
    setup = record.get("setup") or {}
    problems = [] if is_sha256(setup.get("inputs_sha256")) else [
        f"setup records no inputs digest: {setup.get('inputs_sha256')!r}"]
    problems += _invocation_problems(setup.get("invocation"), "setup")
    ref = record.get("reference") or {}
    problems += [f"reference: {problem}" for problem in reference_problems(ref, name)]
    if not is_sha256(record.get("reference_sha256")) or digest(ref) != record[
            "reference_sha256"]:
        problems.append("reference_sha256 is not the recorded reference's digest")
    runs = record.get("runs") or []
    problems += [f"worker count {r.get('n_workers')!r}, repetition {r.get('rep')!r}: "
                 "not whole numbers" for r in runs
                 if not (_index(r.get("n_workers")) and _index(r.get("rep")))]
    covered = sorted((r.get("n_workers"), r.get("rep")) for r in runs)
    wanted = sorted((n, rep) for n in PROTOCOL["workers"] for rep in range(PROTOCOL["reps"]))
    if covered != wanted:
        problems.append(f"runs (workers, repetition) {covered}, expected {wanted}")
    world = World(Path(), w, Path(), Path(), Path(), Path())
    for run_ in runs:
        problems += _run_problems(run_, world, str(record.get("reference_sha256")))
    results = {json.dumps((r.get("complete") or {}).get("result"), sort_keys=True)
               for r in runs}
    if len(results) > 1:
        problems.append(f"the runs' result differs between runs: {sorted(results)}")
    if covered == wanted and not problems and record.get("variation") != variation(runs):
        problems.append("variation is not its runs'")
    return problems


def baseline_problems(record: dict[str, Any]) -> list[str]:
    """Why ``record`` is not a complete baseline by its own evidence: another protocol,
    thread setting, budget, machine mid-run or command; NaN or Infinity anywhere; a world,
    worker count or repetition missing or repeated; a run or setup past its budget or
    with malformed resource evidence; a reference failed, incomplete or differing; a
    derived figure that is not its phases'; no scope. It trusts no digest of its own and
    judges no performance: `frozen_problems` pins the frozen record, `fresh_problems`
    holds a fresh one to it."""
    problems = [f"NaN or Infinity at {path}" for path in _nonfinite(record)[:5]]
    for key, wanted in (("issue", 591), ("thread_env", THREAD_ENV), ("budget", BUDGET),
                        ("sampling", SAMPLING), ("reps", PROTOCOL["reps"]),
                        ("workers", list(PROTOCOL["workers"]))):
        if record.get(key) != wanted:
            problems.append(f"{key} {record.get(key)!r}, expected {wanted!r}")
    problems += _command_problems(record)
    machines = [record.get(m) or {} for m in ("machine_before", "machine_after")]
    if any(not m.get("host") for m in machines) or len(
            {(m.get("host"), m.get("cpus"), m.get("mem_total")) for m in machines}) != 1:
        problems.append(f"the machine is not one machine throughout: {machines}")
    scope = record.get("scope") or {}
    if sorted(scope.get("counters") or {}) != sorted(_FIELDS) or not all(
            scope.get(k) for k in ("overlapping_counters", "partial_counters", "downstream",
                                   "criteria")):
        problems.append("no scope saying what each counter counts and what is partial")
    worlds = record.get("workloads") or {}
    if sorted(worlds) != sorted(PROTOCOL["workloads"]):
        problems.append(f"worlds {sorted(worlds)}, expected {sorted(PROTOCOL['workloads'])}")
    for name in sorted(set(worlds) & set(PROTOCOL["workloads"])):
        problems += [f"{name}: {problem}" for problem in _workload_problems(worlds[name], name)]
    return problems


def _parsed_run(argv: list[str]) -> argparse.Namespace | None:
    """``argv`` as this harness's parser reads it, or None where it refuses it."""
    import contextlib
    import io

    with contextlib.redirect_stderr(io.StringIO()):
        try:
            return _parser().parse_args(argv)
        except SystemExit:
            return None


def _command_problems(record: dict[str, Any]) -> list[str]:
    """The recorded command parsed by the harness's own parser, not read as text: a `run`
    with its required arguments, whose worlds, worker counts and repetitions are the
    protocol's and the record's, and whose replay is its own."""
    argv = record.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        return [f"argv {argv!r} is not a recorded `run` command"]
    args = _parsed_run(argv)
    if args is None or args.command != "run":
        return [f"argv {argv!r} is not a `run` command the harness parses"]
    protocol = (sorted(PROTOCOL["workloads"]), list(PROTOCOL["workers"]), PROTOCOL["reps"])
    found = (sorted(args.workloads), list(args.workers), args.reps)
    recorded = (sorted(record.get("workloads") or {}), record.get("workers"),
                record.get("reps"))
    problems = []
    if found != protocol or found != recorded:
        problems.append(f"argv {argv!r} runs (worlds, workers, repetitions) {found}, not the "
                        f"protocol's {protocol} the record holds as {recorded}")
    if record.get("replay") != _replay(argv):
        problems.append(f"replay {record.get('replay')!r} is not its argv's")
    return problems


def _raw_sha256(record: dict[str, Any]) -> str:
    """The digest of ``record`` as `run` writes it, without ``scope`` and ``annotation``."""
    raw = {k: v for k, v in record.items() if k not in ("scope", "annotation")}
    return hashlib.sha256((json.dumps(raw, indent=2) + "\n").encode()).hexdigest()


def frozen_problems(record: dict[str, Any]) -> list[str]:
    """Why ``record`` is not the frozen baseline: its measured bytes not the pinned raw
    digest (`FROZEN_RAW_SHA256`), whatever its annotation says or lacks; an annotation
    missing or naming another digest; a scope other than this harness's, criteria
    included; and every check of `baseline_problems`."""
    problems = []
    found = _raw_sha256(record)
    if found != FROZEN_RAW_SHA256:
        problems.append(f"without scope and annotation the record hashes to {found}, not "
                        f"the pinned raw {FROZEN_RAW_SHA256}")
    annotation = record.get("annotation")
    if not isinstance(annotation, dict) or annotation.get("raw_sha256") != FROZEN_RAW_SHA256:
        problems.append(f"annotation {annotation!r} does not name the pinned raw digest")
    if record.get("scope") != SCOPE:
        problems.append("scope is not this harness's, criteria included")
    return problems + baseline_problems(record)


def pinned_problems(name: str, reference: dict[str, Any], trusted: dict[str, Any],
                    ) -> list[str]:
    """How ``reference`` differs from the verified frozen reference of world ``name``,
    object for object; nothing for a world the frozen baseline does not hold."""
    held = trusted["workloads"].get(name)
    if held is None:
        return []
    return [f"{name}: answers differ from the verified baseline at {d}"
            for d in differences(held["reference"], reference)]


def fresh_problems(record: dict[str, Any], trusted: dict[str, Any]) -> list[str]:
    """Why a fresh ``record`` is not a replay of the verified frozen baseline: ``trusted``
    not the frozen record; an annotation; the checks of `baseline_problems`; and, world by
    world, other inputs, a reference not the trusted one object for object (every probe's
    every field, the ordered quality rows, counts, validation, arrays, tables and
    manifests), a run's answer not the trusted digest, or a completion's result not the
    trusted runs'."""
    if frozen_problems(trusted):
        return ["the trusted record is not the frozen baseline"]
    problems = ["a fresh record carries an annotation"] if "annotation" in record else []
    if record.get("scope") != SCOPE:
        problems.append("scope is not this harness's, criteria included")
    problems += baseline_problems(record)
    worlds = record.get("workloads") or {}
    for name, held in trusted["workloads"].items():
        mine = worlds.get(name)
        if not isinstance(mine, dict):
            continue  # `baseline_problems` names it
        if (mine.get("setup") or {}).get("inputs_sha256") != held["setup"]["inputs_sha256"]:
            problems.append(f"{name}: other inputs than the trusted baseline's")
        problems += pinned_problems(name, mine.get("reference") or {}, trusted)
        answer, result = digest(held["reference"]), held["runs"][0]["complete"]["result"]
        for run_ in mine.get("runs") or []:
            where = f"{name} at {run_.get('n_workers')} worker(s), rep {run_.get('rep')}"
            if run_.get("reference_sha256") != answer:
                problems.append(f"{where}: another answer than the trusted one")
            if (run_.get("complete") or {}).get("result") != result:
                problems.append(f"{where}: result differs from the trusted {result}")
    return problems


# ── #592: holding a candidate to the baseline ────────────────────────────────────────

#: The categories the fold's whole-shard writes are charged to: its planes and the `n` grid.
FOLD_WRITES = ("plane_writes", "n_grid")
#: How far a median load may sit from the baseline's, as a ratio either way, before a
#: comparison is inconclusive and needs a paired rerun: the ratio #591's first comparison
#: gate applied (9b4a1129), kept so a load judged comparable then is judged so now.
LOAD_RATIO = 2.0
#: What a comparison concludes, whatever it finds (#592 owns no speed target; #593 does).
COMPARISON_SCOPE = (
    "approves nothing: it says whether a candidate is comparable with the frozen baseline, "
    "its answers the baseline's, the fold's whole-shard writes held per array on every "
    "repetition, its partition once per placement; it lists regressions, and costs before "
    "and after; no speedup is accepted by it")


def _fold_writes(run_: dict[str, Any]) -> dict[str, int]:
    """A run's whole-shard writes per fold array (`FOLD_WRITES`), the `n` grid included."""
    out: dict[str, int] = {}
    for category in FOLD_WRITES:
        for array, entry in run_["complete"]["shard_writes"].get(category, {}).items():
            out[array] = out.get(array, 0) + entry["writes"]
    return out


def _matched_problems(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    """What makes the two records incomparable: another host, CPU count or memory, other
    thread settings, budget or sampling, or another cache protocol (a world built afresh
    in one and reused in the other)."""
    problems = []
    for key in ("host", "cpus", "mem_total"):
        held = {(record.get(m) or {}).get(key) for record in (baseline, candidate)
                for m in ("machine_before", "machine_after")}
        if len(held) != 1:
            problems.append(f"machine {key}: {sorted(map(str, held))}, not one throughout")
    for key in ("thread_env", "budget", "sampling", "workers", "reps"):
        if baseline.get(key) != candidate.get(key):
            problems.append(f"{key} {candidate.get(key)!r}, the baseline's {baseline.get(key)!r}")
    for name, held in baseline["workloads"].items():
        mine = (candidate.get("workloads") or {}).get(name) or {}
        reused = (mine.get("setup") or {}).get("reused")
        if not isinstance(reused, bool) or reused != held["setup"]["reused"]:
            problems.append(f"{name}: setup reused {reused!r}, the baseline's "
                            f"{held['setup']['reused']!r}: another cache protocol")
    return problems


def _placements(reference: dict[str, Any]) -> dict[str, str]:
    """Each Dense array's placement as a partition counter names it (`placement_key`),
    from a verified reference's array record (``dense/data.zarr/<array>``)."""
    out = {}
    for path, entry in reference["arrays"].items():
        parent, _, array = path.rpartition("/")
        if parent == "dense/data.zarr" and entry.get("shard"):
            shape, shard = ("x".join(map(str, entry[k])) for k in ("shape", "shard"))
            out[array] = f"{shape}/{shard}"
    return out


def _write_problems(b_runs: list[dict[str, Any]], c_runs: list[dict[str, Any]],
                    where: str, placements: dict[str, str],
                    ) -> tuple[list[str], dict[str, Any]]:
    """#592's write criterion, array by array and repetition by repetition: every
    candidate repetition writes the fold arrays the baseline wrote, no other and none
    more often than the baseline's most; each fold array's writes are the touched shards
    its cells were partitioned into, once each; and every category the baseline timed is
    timed. Placements come from the verified reference (`_placements`)."""
    allowed: dict[str, int] = {}
    for run_ in b_runs:
        for array, count in _fold_writes(run_).items():
            allowed[array] = max(allowed.get(array, 0), count)
    problems, table = [], {"baseline_max": allowed, "candidate": {}}
    for run_ in c_runs:
        found = _fold_writes(run_)
        table["candidate"][str(run_["rep"])] = found
        rep = f"{where}, repetition {run_['rep']}"
        problems += [f"{rep}: {array} written {count} times, the baseline at most "
                     f"{allowed.get(array, 0)}"
                     for array, count in sorted(found.items()) if count > allowed.get(array, 0)]
        if sorted(found) != sorted(allowed):
            problems.append(f"{rep}: wrote fold arrays {sorted(found)}, the baseline's "
                            f"{sorted(allowed)}")
        else:
            problems += _partition_problems(run_, found, placements, rep)
        problems += _timing_problems(b_runs, run_, rep)
    return problems, table


_PARTITION_COUNTERS = ("partitions[", "partition_groups[")


def _partition_problems(run_: dict[str, Any], found: dict[str, int],
                        placements: dict[str, str], rep: str) -> list[str]:
    """The run's partition evidence: exactly one ``partitions[...]`` and one
    ``partition_groups[...]`` counter per placement its fold arrays have, whole counts,
    one partition each, touching the shards each of its arrays wrote; one
    ``shard_groups[...]`` per fold array, its writes and written shards; and the cells
    partitioned counted. Nothing for a run whose fold wrote nothing, and nothing else."""
    counters = run_["complete"]["counters"]
    unplaced = sorted(a for a in found if a not in placements)
    if unplaced:
        return [f"{rep}: the reference records no placement for {unplaced}"]
    keys = sorted({placements[a] for a in found})
    wanted = sorted(f"{c}{k}]" for c in _PARTITION_COUNTERS for k in keys)
    held = sorted(k for k in counters if k.startswith(_PARTITION_COUNTERS))
    if found and not held:
        return [f"{rep}: the fold wrote {sorted(found)} but records no partition"]
    if held != wanted or not all(_index(counters[k]) for k in held):
        return [f"{rep}: partition counters {({k: counters[k] for k in held})!r}, expected "
                f"whole counts of {wanted}"]
    problems = [f"{rep}: partitions[{k}] is {counters[f'partitions[{k}]']}, not one partition "
                "for the placement" for k in keys if counters[f"partitions[{k}]"] != 1]
    cells = counters.get("partitioned_cells")
    if found and not (_index(cells) and cells >= 1):
        problems.append(f"{rep}: partitioned_cells {cells!r}, not a whole count of cells")
    touched_keys = sorted(k for k in counters if k.startswith("shard_groups["))
    if touched_keys != sorted(f"shard_groups[{a}]" for a in found):
        problems.append(f"{rep}: touched-shard counters {touched_keys}, expected one per "
                        f"fold array {sorted(found)}")
    shards = {array: entry["shards"] for category in FOLD_WRITES
              for array, entry in run_["complete"]["shard_writes"].get(category, {}).items()}
    for array, count in sorted(found.items()):
        touched = counters.get(f"shard_groups[{array}]")
        if not _index(touched) or count < 1 or count != touched or shards[array] != touched:
            problems.append(f"{rep}: {array} wrote {count} times to {shards[array]} shards, "
                            f"its partition touched {touched!r}")
        grouped = counters[f"partition_groups[{placements[array]}]"]
        if grouped != touched:
            problems.append(f"{rep}: the partition of {placements[array]} touched {grouped!r} "
                            f"shards, {array}'s writes {touched!r}")
    return problems


def _timing_problems(b_runs: list[dict[str, Any]], run_: dict[str, Any], rep: str,
                     moved: tuple[str, ...] = ()) -> list[str]:
    """Every category the baseline's runs timed, timed in this run at a positive time,
    and none the baseline has not: a timing missing or empty is an evidence gap. The
    ``moved`` categories (#593's `MOVED_593`) may be absent, and are not judged."""
    wanted = sorted({c for r in b_runs for c in r["complete"]["summary"]} - set(moved))
    summary = {c: f for c, f in run_["complete"]["summary"].items() if c not in moved}
    problems = []
    missing, extra = sorted(set(wanted) - set(summary)), sorted(set(summary) - set(wanted))
    if missing or extra:
        problems.append(f"{rep}: timed categories lack {missing} and add {extra}")
    empty = sorted(c for c in set(wanted) & set(summary)
                   if not (_number(summary[c].get("wall_s")) and summary[c]["wall_s"] > 0))
    if empty:
        problems.append(f"{rep}: categories {empty} timed at no time")
    return problems


def _median_of(values: list[float]) -> float:
    return float(np.median(values))


def _time_figures(run_: dict[str, Any]) -> dict[str, float]:
    """A run's figures a regression is judged on: each category's wall time, the total
    and the combined finalisation."""
    figures = {c: f["wall_s"] for c, f in run_["complete"]["summary"].items()}
    head = run_["complete"]["headline"]
    figures |= {"(total)": head["total_s"], "(combined finalisation)":
                head["combined_finalisation_s"]}
    return figures


def _regressions(b_runs: list[dict[str, Any]], c_runs: list[dict[str, Any]],
                 where: str) -> list[str]:
    """Each figure whose candidate median is slower than the baseline's by more than the
    greater of `CRITERIA`'s fraction and seconds (#591 ruling)."""
    names = sorted({n for r in [*b_runs, *c_runs] for n in _time_figures(r)})
    out = []
    for name in names:
        before = _median_of([_time_figures(r).get(name, 0.0) for r in b_runs])
        after = _median_of([_time_figures(r).get(name, 0.0) for r in c_runs])
        allowed = max(CRITERIA["regression_fraction"] * before, CRITERIA["regression_s"])
        if after - before > allowed:
            out.append(f"{where}: {name} median {before:.3f} -> {after:.3f} s, slower by more "
                       f"than {allowed:.3f} s")
    return out


def _load_problems(b_runs: list[dict[str, Any]], c_runs: list[dict[str, Any]],
                   where: str) -> list[str]:
    out = []
    for key in _LOADS:
        before = _median_of([r["complete"]["invocation"][key][0] for r in b_runs])
        after = _median_of([r["complete"]["invocation"][key][0] for r in c_runs])
        if not before / LOAD_RATIO <= after <= before * LOAD_RATIO:
            out.append(f"{where}: median {key} {after:.2f} against the baseline's "
                       f"{before:.2f}, beyond {LOAD_RATIO}x; rerun paired")
    return out


#: What a cost report's byte and worker figures count, and whose. A two-worker run's
#: shard write bytes were once reported as the parent's alone, which leaves the band
#: workers' out (#593 review): the parent's, the workers' and their total are now apart.
WORKER_TIMER_SCOPE = (
    "each forked band worker's own wall and CPU time for its band, and the wrapped phases "
    "it ran there (its crossover write's): the workers run at once, inside the parent's "
    "band write, so these overlap each other and the parent's elapsed time and are never "
    "added to it; none at one worker, where the bands run in the parent and its phases "
    "hold them; unavailable for a run that recorded none (the frozen #591 baseline's)")
COST_SCOPE = {
    "time_s": "the parent's elapsed time by category and in total: the workers' included "
              "once, as the parent waited for them",
    "io_bytes.<run|fold>.<rchar|wchar|read_bytes|write_bytes>":
        "/proc/self/io: this process's and every reaped worker's (worker-inclusive)",
    "io_bytes.<run|fold>.shard_write_bytes_parent":
        "the shard writes this process's Store recorder saw: at two or more workers none of "
        "the band workers'",
    "io_bytes.run.shard_write_bytes_workers":
        "the forked band workers' own recorded shard writes (`_recording_bands`): 0 at one "
        "worker, where the bands run in this process; unavailable for a run whose workers "
        "recorded none, as the frozen #591 baseline's did not",
    "io_bytes.run.shard_write_bytes_total": "the parent's and the workers' together: the "
                                            "whole run's; unavailable where the workers' are",
    "worker_time_s": WORKER_TIMER_SCOPE,
}


def _worker_bytes(run_: dict[str, Any]) -> float | None:
    """The band workers' recorded shard write bytes; None where they are not all
    recorded (a record from before #593, or a band whose worker recorded nothing)."""
    complete = run_["complete"]
    if "worker_shard_writes" not in complete or complete.get("unrecorded_bands"):
        return None
    return float(sum(e["bytes"] for e in complete["worker_shard_writes"].values()))


def _worker_timer(run_: dict[str, Any], figure: str) -> float | None:
    """A band worker timer summed over bands (`WORKER_TIMER_SCOPE`): 0 at one worker, None
    where the run recorded none at two or more."""
    timers = run_["complete"].get("worker_time")
    if run_["n_workers"] < 2:
        return 0.0
    if not timers or not timers.get("bands"):
        return None
    if figure in ("wall_s", "cpu_s"):
        return float(timers[figure])
    return float(timers["phases"].get(figure, {}).get("wall_s", 0.0))


def _available(values: list[float | None]) -> dict[str, Any]:
    if any(v is None for v in values):
        return {"unavailable": f"{sum(v is None for v in values)} of {len(values)} runs "
                               "recorded none"}
    return _spread([float(v) for v in values if v is not None])


def _costs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Medians with ranges of what a run costs: time by category and in total, the
    fold's and the whole run's I/O, the shard write bytes of the parent and of the band
    workers apart and together, the workers' own (overlapping) timers, and each
    invocation's peak RSS and scratch (`COST_SCOPE`)."""
    def total(r: dict[str, Any], field: str, categories: tuple[str, ...] | None = None
              ) -> float:
        summary = r["complete"]["summary"]
        return sum(f[field] for c, f in summary.items() if categories is None or c in categories)

    def whole(r: dict[str, Any]) -> float | None:
        workers = _worker_bytes(r)
        return None if workers is None else total(r, "shard_write_bytes") + workers

    fold = ("mapping", "prior_reads", "encoding", *FOLD_WRITES, "side_tables", "records")
    io = {f"{scope}.{field}": _spread([total(r, field, cats) for r in runs])
          for scope, cats in (("run", None), ("fold", fold))
          for field in ("rchar", "wchar", "read_bytes", "write_bytes")}
    io |= {f"{scope}.shard_write_bytes_parent":
           _spread([total(r, "shard_write_bytes", cats) for r in runs])
           for scope, cats in (("run", None), ("fold", fold))}
    io["run.shard_write_bytes_workers"] = _available([_worker_bytes(r) for r in runs])
    io["run.shard_write_bytes_total"] = _available([whole(r) for r in runs])
    return {
        "time_s": {n: _spread([_time_figures(r).get(n, 0.0) for r in runs])
                   for n in sorted({n for r in runs for n in _time_figures(r)})},
        "io_bytes": io,
        "worker_time_s": {f: _available([_worker_timer(r, f) for r in runs])
                          for f in ("wall_s", "cpu_s", "crossover_write")},
        "peak_tree_rss_bytes": {step: _spread([r[step]["invocation"]["peak_tree_rss_bytes"]
                                               for r in runs])
                                for step in ("complete", "reference")},
        "peak_scratch_bytes": {step: _spread([r[step]["invocation"]["peak_scratch_bytes"]
                                              for r in runs])
                               for step in ("complete", "reference")},
    }


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """``candidate`` held to the frozen ``baseline`` for #592. ``refused``: the baseline is
    not the frozen one, the candidate is no replay of it (`fresh_problems`: protocol,
    answers, validation, budgets, evidence), the two are not matched (`_matched_problems`),
    or a repetition breaks the write criterion or lacks its partition evidence
    (`_write_problems`). ``inconclusive``: loads apart (`LOAD_RATIO`). ``regressions``:
    every figure slower beyond the ruling's threshold, listed whatever else is found.
    Costs before and after are reported per world and worker count."""
    refused = [f"baseline: {p}" for p in frozen_problems(baseline)]
    if refused:
        return {"scope": COMPARISON_SCOPE, "refused": refused}
    refused += [f"candidate: {p}" for p in fresh_problems(candidate, baseline)]
    refused += _matched_problems(baseline, candidate)
    report: dict[str, Any] = {"scope": COMPARISON_SCOPE, "cost_scope": COST_SCOPE,
                              "refused": refused, "inconclusive": [], "regressions": [],
                              "worlds": {}}
    if refused:
        return report
    for name, held in baseline["workloads"].items():
        for workers in baseline["workers"]:
            where = f"{name} at {workers} worker(s)"
            b_runs = [r for r in held["runs"] if r["n_workers"] == workers]
            c_runs = [r for r in candidate["workloads"][name]["runs"]
                      if r["n_workers"] == workers]
            problems, writes = _write_problems(b_runs, c_runs, where,
                                               _placements(held["reference"]))
            refused += problems
            report["inconclusive"] += _load_problems(b_runs, c_runs, where)
            report["regressions"] += _regressions(b_runs, c_runs, where)
            report["worlds"][where] = {
                "writes": writes, "before": _costs(b_runs), "after": _costs(c_runs),
                "partitions": {str(r["rep"]): {k: v for k, v in r["complete"]["counters"].items()
                                               if k.startswith(("partition", "shard_groups["))}
                               for r in c_runs},
            }
    return report


# ── #593: the crossovers written in the Dense output, held to the baseline ──────────

#: The categories whose work #593 moved into the Dense pass's band write (the fold's
#: plane, `n` grid and side-table writes, its encoding) or removed (the second Dense
#: index build and the prior-state read): a #593 run may leave them untimed, and the
#: combined finalisation still counts what moved, since the band write is inside it.
MOVED_593 = ("plane_writes", "n_grid", "side_tables", "encoding", "indexing.dense_after_fold")
#: The categories upstream of the combined finalisation (`_BEFORE_OUTPUT`): work moved
#: into them would leave the combined figure and look like a gain.
UPSTREAM = _BEFORE_OUTPUT
COMPARISON_SCOPE_593 = (
    "approves nothing by itself: it says whether a #593 candidate is comparable with the "
    "frozen baseline and its answers the baseline's; whether every run built the Dense "
    "Top-Hit Index once, wrote every Dense grid shard once (the band workers' writes "
    "included), wrote every crossover the baseline folded and timed every category the "
    "baseline timed but those #593 moved; whether each crossover world met #593's "
    "combined-finalisation criterion at each worker count; and it lists regressions and "
    "costs before and after. A criterion is met only where the comparison is not refused "
    "and its world and worker count are not inconclusive")


def _grids(reference: dict[str, Any]) -> dict[str, int]:
    """Each Dense grid (a 2-D array of ``dense/data.zarr`` with a row per variant, as `z`
    has) and its shard count, from a verified reference's array record: the shards a
    band write writes once each. `se_coefficients` (Analyses x 2) is no grid."""
    arrays = reference["arrays"]
    rows = (arrays.get("dense/data.zarr/z") or {}).get("shape", [None])[0]
    out = {}
    for path, entry in arrays.items():
        parent, _, array = path.rpartition("/")
        shape, shard = entry.get("shape") or [], entry.get("shard") or []
        if parent == "dense/data.zarr" and len(shape) == len(shard) == 2 and shape[0] == rows:
            out[array] = math.prod(-(-int(n) // int(k))
                                   for n, k in zip(shape, shard, strict=True))
    return out


def _evidence_593(run_: dict[str, Any], where: str, grids: dict[str, int],
                  crossovers: int) -> list[str]:
    """One #593 run's evidence: one Dense Top-Hit Index build; every Dense grid's shards
    written once each over the whole run, the band workers' included, as the reference's
    shape and shard give them (an `n` grid missing is a write missing); at two or more
    workers, every band recorded by the worker that wrote it, none unrecorded; and every
    crossover the baseline folded written once, none left to a fold."""
    complete = run_["complete"]
    rep = f"{where}, repetition {run_['rep']}"
    held = [k for k in ("shard_keys_written", "worker_bands", "unrecorded_bands",
                        "worker_shard_writes") if k not in complete]
    if held:
        return [f"{rep}: lacks the worker evidence {held}"]
    problems = []
    builds = complete["headline"]["dense_index_builds"]
    if builds != 1:
        problems.append(f"{rep}: {builds!r} Dense Top-Hit Index builds, not one")
    written = complete["shard_keys_written"]
    found = {a: (written[a].get("writes"), written[a].get("distinct"))
             for a in grids if a in written}
    if found != {a: (n, n) for a, n in grids.items()}:
        problems.append(f"{rep}: Dense grid shards written (writes, distinct) {found}, "
                        f"expected each shard once: {grids}")
    bands, unrecorded = complete["worker_bands"], complete["unrecorded_bands"]
    if unrecorded:
        problems.append(f"{rep}: bands {unrecorded} ran in a worker that recorded nothing")
    if run_["n_workers"] >= 2 and not bands:
        problems.append(f"{rep}: no band worker recorded its writes at "
                        f"{run_['n_workers']} workers")
    if run_["n_workers"] == 1 and bands:
        problems.append(f"{rep}: band workers {bands} at one worker")
    counters = complete["counters"]
    if (counters.get("crossovers_written"), counters.get("crossovers_folded")) != (
            crossovers, crossovers):
        problems.append(
            f"{rep}: wrote {counters.get('crossovers_written')!r} crossovers and selected "
            f"{counters.get('crossovers_folded')!r}, the baseline folded {crossovers}")
    return problems


def _criterion_593(b_runs: list[dict[str, Any]], c_runs: list[dict[str, Any]],
                   where: str) -> dict[str, Any]:
    """#593's criterion for one crossover world and worker count: the candidate's median
    combined finalisation at least `improvement_fraction_593` below the baseline's. It is
    not met where an upstream category (`UPSTREAM`) regressed, since work moved there
    leaves the combined figure."""
    def combined(runs: list[dict[str, Any]]) -> list[float]:
        return [r["complete"]["headline"]["combined_finalisation_s"] for r in runs]

    before, after = _median_of(combined(b_runs)), _median_of(combined(c_runs))
    target = before * (1 - CRITERIA["improvement_fraction_593"])
    shifted = [r for r in _regressions(b_runs, c_runs, where)
               if any(f": {c} median" in r for c in UPSTREAM)]
    return {
        "baseline_median_s": round(before, 3), "candidate_median_s": round(after, 3),
        "target_s": round(target, 3), "reduction": round(1 - after / before, 4),
        "baseline_range_s": _spread(combined(b_runs)),
        "candidate_range_s": _spread(combined(c_runs)),
        "upstream_regressions": shifted, "met": after <= target and not shifted,
    }


def _judged_593(report: dict[str, Any], b_runs: list[dict[str, Any]],
                c_runs: list[dict[str, Any]], where: str, grids: dict[str, int]) -> bool:
    """One world and worker count judged into ``report`` for #593: each candidate run's
    evidence (`_evidence_593`) and timings refused where wanting, loads apart, regressions,
    and the criterion where the baseline folded crossovers. False, and refused, where the
    baseline's runs do not agree on how many they folded."""
    folded = {r["complete"]["counters"].get("crossovers_folded") for r in b_runs}
    if len(folded) != 1 or not _index(next(iter(folded))):
        report["refused"].append(f"{where}: the baseline's crossovers folded {folded}")
        return False
    crossovers = int(next(iter(folded)))
    for run_ in c_runs:
        report["refused"] += _evidence_593(run_, where, grids, crossovers)
        report["refused"] += _timing_problems(b_runs, run_, f"{where}, repetition "
                                              f"{run_['rep']}", MOVED_593)
    report["inconclusive"] += _load_problems(b_runs, c_runs, where)
    report["regressions"] += _regressions(b_runs, c_runs, where)
    if crossovers:
        report["criteria"][where] = _criterion_593(b_runs, c_runs, where)
    return True


def _settled(report: dict[str, Any]) -> dict[str, Any]:
    """Each criterion settled: a refusal unsettles every one, a load apart only its own
    world and worker count; ``missed`` names each not met."""
    for where, criterion in report["criteria"].items():
        apart = [p for p in report["inconclusive"] if p.startswith(f"{where}:")]
        criterion["inconclusive"] = apart
        criterion["met"] = criterion["met"] and not (report["refused"] or apart)
        if not criterion["met"]:
            report["missed"].append(where)
    return report


def compare_593(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """``candidate`` held to the frozen ``baseline`` for #593. ``refused``: the baseline is
    not the frozen one, the candidate is no replay of it (`fresh_problems`) or not matched
    (`_matched_problems`), or a run lacks #593's evidence (`_evidence_593`) or a timing
    (`_timing_problems`, less `MOVED_593`). ``inconclusive``: loads apart (`LOAD_RATIO`).
    ``criteria``: #593's per crossover world and worker count (`_criterion_593`), never
    met where the comparison is refused or that world and worker count is inconclusive;
    ``missed`` names each not met; ``regressions`` lists every figure slower beyond the
    ruling's threshold."""
    refused = [f"baseline: {p}" for p in frozen_problems(baseline)]
    if refused:
        return {"scope": COMPARISON_SCOPE_593, "refused": refused}
    refused += [f"candidate: {p}" for p in fresh_problems(candidate, baseline)]
    refused += _matched_problems(baseline, candidate)
    report: dict[str, Any] = {"scope": COMPARISON_SCOPE_593, "cost_scope": COST_SCOPE,
                              "refused": refused, "inconclusive": [], "regressions": [],
                              "criteria": {}, "missed": [], "worlds": {}}
    if refused:
        return report
    for name, held in baseline["workloads"].items():
        grids = _grids(held["reference"])
        for workers in baseline["workers"]:
            where = f"{name} at {workers} worker(s)"
            b_runs = [r for r in held["runs"] if r["n_workers"] == workers]
            c_runs = [r for r in candidate["workloads"][name]["runs"]
                      if r["n_workers"] == workers]
            if not _judged_593(report, b_runs, c_runs, where, grids):
                continue
            report["worlds"][where] = {
                "before": _costs(b_runs), "after": _costs(c_runs),
                "dense_index_builds": [r["complete"]["headline"]["dense_index_builds"]
                                       for r in c_runs],
                "grid_shards_expected": grids,
                "grid_shards_written": {
                    str(r["rep"]): {a: r["complete"].get("shard_keys_written", {}).get(a)
                                    for a in grids} for r in c_runs},
                "worker_bands": {str(r["rep"]): r["complete"].get("worker_bands")
                                 for r in c_runs},
            }
    return _settled(report)


# ── #593: a paired rerun, the baseline's code and the candidate's alternately ─────────

#: The figures a paired rerun reports for every world and worker count, by headline key.
PAIRED_FIGURES = ("total_s", "ld_blocks_s", "combined_finalisation_s")
PAIRED_SCOPE = (
    "a paired timing diagnostic, approving nothing by itself: the #591 baseline's code "
    "(instrumented as its harness did, `LEGACY_WRAPPED`) and the candidate's, each run in "
    "turn on one host, the same worlds, thread settings, budget and cache protocol, three "
    "matched repetitions a world and worker count, the side run first alternating. Both "
    "are held to the frozen baseline's answers; the candidate's medians are judged against "
    "the paired baseline's, never against the frozen record's timings, which stay the "
    "frozen reference and the frozen gate (`compare --ticket 593`). A criterion is met only "
    "where nothing is refused and its world and worker count are not inconclusive")
_SIDES = {"baseline": "591", "candidate": "593"}


def _paired_record_problems(entry: dict[str, Any], record: dict[str, Any],
                            trusted: dict[str, Any]) -> list[str]:
    """One slot's `run` record: one world, worker count and repetition, the protocol's
    thread settings, budget and sampling, the trusted world's inputs, its run judged as a
    frozen run is (`_run_problems`, answer and result the trusted ones), and the code
    instrumented the side's (`_SIDES`)."""
    name, workers = entry["workload"], entry["workers"]
    where = f"{entry['side']} {name} at {workers} worker(s), repetition {entry['rep']}"
    worlds = record.get("workloads") or {}
    if sorted(worlds) != [name] or record.get("workers") != [workers] or record.get(
            "reps") != 1:
        return [f"{where}: record holds {sorted(worlds)} at {record.get('workers')} x "
                f"{record.get('reps')}, not this one slot"]
    problems = [f"{where}: {key} {record.get(key)!r}, expected {wanted!r}"
                for key, wanted in (("thread_env", THREAD_ENV), ("budget", BUDGET),
                                    ("sampling", SAMPLING)) if record.get(key) != wanted]
    problems += [f"{where}: NaN or Infinity at {path}" for path in _nonfinite(record)[:3]]
    held, mine = trusted["workloads"][name], worlds[name]
    if (mine.get("setup") or {}).get("inputs_sha256") != held["setup"]["inputs_sha256"]:
        problems.append(f"{where}: other inputs than the frozen baseline's")
    runs = mine.get("runs") or []
    if len(runs) != 1:
        return [*problems, f"{where}: {len(runs)} runs, not one"]
    world = World(Path(), WORKLOADS[name], Path(), Path(), Path(), Path())
    problems += [f"{where}: {p}" for p in _run_problems(runs[0], world, digest(held["reference"]))]
    if runs[0]["complete"].get("result") != held["runs"][0]["complete"]["result"]:
        problems.append(f"{where}: result differs from the frozen baseline's")
    code = runs[0]["complete"].get("instrumented_code")
    if code != _SIDES[entry["side"]]:
        problems.append(f"{where}: instrumented code {code!r}, not the {entry['side']}'s "
                        f"{_SIDES[entry['side']]!r}")
    return problems


def _pairing_problems(entries: list[dict[str, Any]]) -> list[str]:
    """Each world, worker count and repetition run once on each side, the two in turn
    (adjacent in the run order), every world and worker count with `PROTOCOL`'s
    repetitions, and the side run first not the same in every repetition."""
    problems, slots = [], defaultdict(list)
    for position, entry in enumerate(entries):
        slots[(entry["workload"], entry["workers"], entry["rep"])].append((position, entry))
    wanted = {(n, w, r) for n in PROTOCOL["workloads"] for w in PROTOCOL["workers"]
              for r in range(PROTOCOL["reps"])}
    if set(slots) != wanted:
        problems.append(f"slots {sorted(set(slots) ^ wanted)} missing or not the protocol's")
    first: dict[tuple[str, int], set[str]] = defaultdict(set)
    for key, held in sorted(slots.items()):
        sides = sorted(e["side"] for _, e in held)
        if sides != sorted(_SIDES):
            problems.append(f"{key}: sides {sides}, not one of each")
            continue
        (a, one), (b, _) = held
        if b != a + 1:
            problems.append(f"{key}: its two runs are not in turn (positions {a} and {b})")
        first[key[:2]].add(one["side"])
    problems += [f"{key}: the {sorted(f)[0]} ran first in every repetition"
                 for key, f in sorted(first.items()) if len(f) < 2]
    return problems


def _paired_figures(b_runs: list[dict[str, Any]], c_runs: list[dict[str, Any]],
                    ) -> dict[str, Any]:
    """Each `PAIRED_FIGURES` figure: both sides' medians and ranges, and the candidate's
    difference from its own repetition's baseline, as a median and range."""
    out = {}
    by_rep = {r["rep"]: r for r in b_runs}
    for figure in PAIRED_FIGURES:
        def values(runs: list[dict[str, Any]], key: str = figure) -> list[float]:
            return [r["complete"]["headline"][key] for r in runs]

        diffs = [r["complete"]["headline"][figure] - by_rep[r["rep"]]["complete"]["headline"][
            figure] for r in c_runs]
        out[figure] = {"baseline": _spread(values(b_runs)), "candidate": _spread(values(c_runs)),
                       "paired_difference": _spread(diffs)}
    return out


def paired_report(entries: list[dict[str, Any]], records: list[dict[str, Any]],
                  trusted: dict[str, Any]) -> dict[str, Any]:
    """The paired rerun judged (`PAIRED_SCOPE`): ``entries`` in run order, each with its
    side, world, worker count and repetition, and ``records`` their `run` records.
    ``refused``: the frozen baseline is not the frozen one, a record is not its slot's
    (`_paired_record_problems`), the slots are not paired (`_pairing_problems`), a side's
    code changed between its runs, or a candidate run lacks #593's evidence
    (`_evidence_593`) or a timing. ``inconclusive``, ``regressions``, ``criteria`` and
    ``missed`` as `compare_593`'s, against the paired baseline; ``worlds`` each world and
    worker count's figures (`_paired_figures`) and costs (`_costs`)."""
    refused = [f"frozen baseline: {p}" for p in frozen_problems(trusted)]
    if refused:
        return {"scope": PAIRED_SCOPE, "refused": refused}
    refused += _pairing_problems(entries)
    for entry, record in zip(entries, records, strict=True):
        refused += _paired_record_problems(entry, record, trusted)
    trees = {side: {r.get("tree_fingerprint") for e, r in zip(entries, records, strict=True)
                    if e["side"] == side} for side in _SIDES}
    refused += [f"{side}: code changed between its runs: {sorted(map(str, t))}"
                for side, t in trees.items() if len(t) != 1]
    report: dict[str, Any] = {
        "scope": PAIRED_SCOPE, "cost_scope": COST_SCOPE,
        "order": [{k: e[k] for k in ("side", "workload", "workers", "rep")} for e in entries],
        "tree_fingerprints": {side: sorted(map(str, t)) for side, t in trees.items()},
        "refused": refused, "inconclusive": [], "regressions": [], "criteria": {},
        "missed": [], "worlds": {}}
    if refused:
        return report
    for name in PROTOCOL["workloads"]:
        grids = _grids(trusted["workloads"][name]["reference"])
        for workers in PROTOCOL["workers"]:
            where = f"{name} at {workers} worker(s)"
            side_runs = {side: [{**rec["workloads"][name]["runs"][0], "rep": e["rep"]}
                                for e, rec in zip(entries, records, strict=True)
                                if (e["side"], e["workload"], e["workers"]) == (
                                    side, name, workers)] for side in _SIDES}
            b_runs, c_runs = side_runs["baseline"], side_runs["candidate"]
            if not _judged_593(report, b_runs, c_runs, where, grids):
                continue
            report["worlds"][where] = {
                "figures": _paired_figures(b_runs, c_runs),
                "before": _costs(b_runs), "after": _costs(c_runs),
                "dense_index_builds": {side: [r["complete"]["headline"]["dense_index_builds"]
                                              for r in runs]
                                       for side, runs in side_runs.items()},
            }
    return _settled(report)


# ── #593: the Overflow pre-pass it eliminated, charged back ─────────────────────────

#: The worlds #593's criterion judges: those whose crossovers the Dense output writes.
CROSSOVER_WORLDS = ("sparse", "dense")


def frozen_prepass_functions() -> tuple[Callable[[Path], Any], Callable[[Path], Any]]:
    """The Overflow pre-pass of the frozen baseline's code, as 9b4a1129's
    `_complete_dense_component` ran it before its Dense pass: the Overflow's floors
    (`_overflow_floors`) and its largest stored N (`sequence_largest_sample_sizes`, a pass
    over the `n` plane). Refused unless the `opengwasdb` imported is the frozen record's
    (`tree_fingerprint`): the candidate's code has no such pass to time."""
    import importlib

    import opengwasdb

    root = Path(opengwasdb.__file__).resolve().parents[1]
    frozen = json.loads(FROZEN.read_text())
    found = tree_fingerprint(root)
    if found != frozen["tree_fingerprint"]:
        raise SystemExit(
            f"{root}: not the frozen baseline's code (package fingerprint {found[:12]}, the "
            f"frozen record's {frozen['tree_fingerprint'][:12]}); give `prepass` a read-only "
            f"archive of {frozen['commit']} as --frozen-tree")
    complete = importlib.import_module("opengwasdb.layouts.hybrid.complete")
    largest = importlib.import_module("opengwasdb.store.largest_sample_size")
    return complete._overflow_floors, largest.sequence_largest_sample_sizes


def time_frozen_prepass(source: Path, reps: int, floors_of: Callable[[Path], Any],
                        largest_of: Callable[[Path], Any]) -> dict[str, Any]:
    """The frozen pre-pass on ``source``, ``reps`` times in turn, each its floors then its
    largest N, as the frozen code read them: each repetition's wall time, and the worst,
    which `charged_593` charges back."""
    if reps < 1:
        raise SystemExit("the pre-pass is timed at least once")
    times, largest = [], None
    for _ in range(reps):
        started = time.perf_counter()
        floors_of(source)
        largest = largest_of(source)
        times.append(round(time.perf_counter() - started, 6))
    return {"reps_s": times, "max_s": max(times), "median_s": round(float(np.median(times)), 6),
            "n_largest": len(largest or {})}


def prepass(args: argparse.Namespace, argv: list[str]) -> None:
    """Time the frozen Overflow pre-pass on each crossover world a `run` generated under
    ``--work``, each world in one bounded invocation of the frozen package (``--frozen-tree``,
    a read-only archive of the frozen commit); the worlds are held to this generator's
    records first, as `run` holds them. Writes the record `charged` reads."""
    require_linux()
    for path in (args.out, args.logs):
        if path.exists():
            raise SystemExit(f"{path} exists: a pre-pass record is written fresh")
    package = args.frozen_tree / "opengwasdb"
    if not (package / "__init__.py").is_file():
        raise SystemExit(f"{args.frozen_tree}: no opengwasdb package to time")
    # The child sees the frozen package alone: this harness's helpers stay its own.
    alone = args.logs / "frozen-package"
    alone.mkdir(parents=True)
    (alone / "opengwasdb").symlink_to(package.resolve(), target_is_directory=True)
    record: dict[str, Any] = {
        "issue": 593, "kind": "frozen_prepass", "commit": commit(), "argv": argv,
        "frozen": {key: json.loads(FROZEN.read_text())[key]
                   for key in ("commit", "tree_fingerprint")},
        "thread_env": THREAD_ENV, "budget": BUDGET, "reps": args.reps, "worlds": {},
    }
    for name in CROSSOVER_WORLDS:
        root = args.work / "worlds" / name
        verify_world(root, WORKLOADS[name])
        record["worlds"][name] = invoke(
            ["child", "prepass", "--workload", name, "--world", str(root),
             "--reps", str(args.reps)],
            args.logs / name, args.logs / f"{name}-prepass.log",
            args.logs / f"{name}-prepass.json", env={"PYTHONPATH": str(alone)})
        print(f"{name}: frozen pre-pass worst {record['worlds'][name]['max_s']:.3f} s of "
              f"{args.reps}")
    write_artifact(args.out, record)


def charged_593(comparison: dict[str, Any], prepass: dict[str, Any]) -> dict[str, Any]:
    """#593's criterion with the eliminated pre-pass charged back (#593 review): each
    crossover world and worker count's candidate median plus the frozen pre-pass's worst
    duration on that world, held to the comparison's own target. Met only where met with
    the charge; a criterion met without it and missed with it is named in
    ``met_only_on_prepass``; an inconclusive load stays inconclusive. A refused comparison,
    a world or worker count it does not judge, or a world with no pre-pass measured is
    refused, never judged on nothing."""
    if comparison.get("refused"):
        raise SystemExit(f"the comparison refused its candidate: {comparison['refused'][:3]}")
    if prepass.get("issue") != 593 or prepass.get("kind") != "frozen_prepass":
        raise SystemExit("not a `prepass` record")
    report: dict[str, Any] = {"criteria": {}, "met": [], "missed": [], "inconclusive": [],
                              "met_only_on_prepass": []}
    for world in CROSSOVER_WORLDS:
        if world not in prepass["worlds"]:
            raise SystemExit(f"no frozen pre-pass measured for {world}")
        for workers in PROTOCOL["workers"]:
            where = f"{world} at {workers} worker(s)"
            if where not in comparison["criteria"]:
                raise SystemExit(f"the comparison judges no {where}")
            criterion = comparison["criteria"][where]
            charge = float(prepass["worlds"][world]["max_s"])
            charged = round(float(criterion["candidate_median_s"]) + charge, 3)
            met = bool(criterion["met"]) and charged <= float(criterion["target_s"])
            report["criteria"][where] = {
                "candidate_median_s": criterion["candidate_median_s"],
                "prepass_charged_s": charge, "charged_s": charged,
                "target_s": criterion["target_s"], "met_uncharged": criterion["met"],
                "inconclusive": criterion["inconclusive"], "met": met,
            }
            report["met" if met else "missed"].append(where)
            if criterion["inconclusive"]:
                report["inconclusive"].append(where)
            elif criterion["met"] and not met:
                report["met_only_on_prepass"].append(where)
    return report


# ── the command line ───────────────────────────────────────────────────────────────


# ── restart cost (#594) ────────────────────────────────────────────────────────────

#: Where `restart` interrupts a completion (#594): one point at each boundary its
#: finalisation record declares, by the function a kill there falls in, and how many calls
#: of it run first. ``blocks`` is #569's boundary, the record's own begin after it.
RESTART_BOUNDARIES: dict[str, str] = {
    "blocks": "opengwasdb.layouts.dense.complete:_run_block@1",
    "merge": "opengwasdb.layouts.dense.complete:_merge_checkpoint_fills@0",
    "band": "opengwasdb.layouts.dense.complete:_complete_band@1",
    "side_tables": "opengwasdb.layouts.dense.complete:_write_side_arrays@0",
    "dense_records": "opengwasdb.layouts.dense.complete:_write_completed_manifest@0",
    "dense_index": "opengwasdb.layouts.dense.complete:_finalise_release@0",
    "hybrid": "opengwasdb.layouts.hybrid.complete:_write_shared_tables_and_overflow@0",
    "publish": "opengwasdb.completion.hybrid_checkpoint:Finalisation.publishing@0",
}
#: The worker counts a scaling experiment would measure (#594). `restart` runs at most two
#: (#591's budget); the rest need a budget of their own (owner, 594-decision), and stay
#: pending until one is given.
SCALING_WORKERS = (1, 2, 4, 8, 16, 32)
_RESTART_MAX_WORKERS = 2


class _Killed(RuntimeError):
    """The interruption `restart` makes, raised where a kill would fall."""


def _killing(spec: str) -> None:
    """Make ``module:Attr.name@after``'s function raise `_Killed` once it has run
    ``after`` times in this process (a forked worker counts its own)."""
    import importlib

    target, _, after = spec.partition("@")
    module, _, attribute = target.partition(":")
    owner: Any = importlib.import_module(module)
    *path, name = attribute.split(".")
    for part in path:
        owner = getattr(owner, part)
    real, calls = getattr(owner, name), [0]

    @functools.wraps(real)
    def killed(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] > int(after or 0):
            raise _Killed(f"killed in {target}")
        return real(*args, **kwargs)

    setattr(owner, name, killed)


def _finalisation_ledger() -> dict[str, Any] | None:
    from opengwasdb.completion import hybrid_checkpoint

    ledger = hybrid_checkpoint.LAST_LEDGER
    return ledger[0].summary() if ledger else None


def restart_child(args: argparse.Namespace, world: World, release: Path) -> dict[str, Any]:
    """One `restart` invocation: a completion from the start, killed at ``--kill-at`` where
    given, or a `complete-hybrid-resume` of ``release``'s checkpoint (``--resume``), from
    its blocks alone where ``--legacy`` (the record removed first: #569's resume)."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for
    from opengwasdb.completion.hybrid_checkpoint import FINALISATION_DIR, STAGED_DIR
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid.complete import (
        complete_hybrid_store,
        resume_hybrid_completion,
    )

    if args.kill_at:
        _killing(args.kill_at)
    checkpoint = checkpoint_dir_for(release)
    io_before, started = _proc_io(), time.perf_counter()
    killed = None
    try:
        if args.resume:
            if args.legacy:
                for leftover in (checkpoint / FINALISATION_DIR, checkpoint / STAGED_DIR):
                    shutil.rmtree(leftover, ignore_errors=True)
            resume_hybrid_completion(checkpoint, n_workers=args.n_workers)
        else:
            complete_hybrid_store(
                world.source, release, PanelSource(world.panel),
                CompletionOptions(n_workers=args.n_workers), byte_genome=world.genome,
                dbsnp=world.dbsnp, not_imputed=not_imputed(world.workload),
            )
    except _Killed as kill:
        killed = str(kill)
    wall = time.perf_counter() - started
    io_after = _proc_io()
    if args.kill_at and killed is None:
        raise SystemExit(f"{args.kill_at} was never reached: no interruption was made")
    return {
        "wall_s": round(wall, 3), "killed": killed, "published": release.exists(),
        "io": {key: io_after[key] - io_before[key] for key in io_after},
        "finalisation": _finalisation_ledger(),
        "checkpoint_bytes": _dir_bytes(checkpoint) if checkpoint.exists() else 0,
    }


@dataclass(frozen=True)
class _RestartCase:
    """One workload at one worker count, as `restart` invokes it."""

    workload: str
    world: Path
    workers: int
    logs: Path

    def step(self, tag: str, scratch: Path, extra: list[str]) -> dict[str, Any]:
        """A bounded `child restart` writing the release under ``scratch``."""
        common = ["--workload", self.workload, "--world", str(self.world), "--release",
                  str(scratch / "completed.opengwasdb"), "--n-workers", str(self.workers)]
        stem = self.logs / f"{self.workload}-w{self.workers}-{tag}"
        return invoke(["child", "restart", *common, *extra], scratch / tag,
                      stem.with_suffix(".log"), stem.with_suffix(".json"), also=(scratch,))

    def held(self, scratch: Path, tag: str) -> str:
        """The reference of the release under ``scratch``, which must pass, as a digest;
        the release is removed once it is taken."""
        release = scratch / "completed.opengwasdb"
        stem = self.logs / f"{self.workload}-w{self.workers}-{tag}-reference"
        ref = invoke(["child", "reference", "--workload", self.workload, "--world",
                      str(self.world), "--release", str(release)],
                     scratch / f"{tag}-reference", stem.with_suffix(".log"),
                     stem.with_suffix(".json"))
        if ref["problems"]:
            raise SystemExit(f"{self.workload} w{self.workers} {tag}: {ref['problems']}")
        shutil.rmtree(release)
        return digest(ref["reference"])


def restart(args: argparse.Namespace, argv: list[str]) -> None:
    """Interrupt a completion at each boundary of ``--boundaries`` and resume it, beside an
    uninterrupted completion and #569's resume from blocks, every release held to the
    uninterrupted one's reference (#594). Each invocation is bounded as `run`'s are."""
    require_linux()
    if max(args.workers) > _RESTART_MAX_WORKERS:
        raise SystemExit(
            f"restart runs at most {_RESTART_MAX_WORKERS} workers (#591's budget); the "
            f"scaling points {[w for w in SCALING_WORKERS if w > _RESTART_MAX_WORKERS]} need "
            "a budget of their own (594-decision)")
    for path in (args.out, args.logs):
        if path.exists():
            raise SystemExit(f"{path} exists: a run writes fresh output")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    runs_root = args.work / "restart" / stamp
    runs_root.mkdir(parents=True)
    args.logs.mkdir(parents=True)
    record: dict[str, Any] = {
        "issue": 594, "commit": commit(),
        "tree_fingerprint": tree_fingerprint(Path(__file__).resolve().parents[1]),
        "argv": argv, "thread_env": THREAD_ENV, "budget": BUDGET, "boundaries": {},
        "machine_before": _machine(), "workloads": {},
        "scaling": {"workers": list(SCALING_WORKERS), "measured": sorted(set(args.workers)),
                    "pending": [w for w in SCALING_WORKERS if w > _RESTART_MAX_WORKERS]},
    }
    for name in args.workloads:
        world_root = args.work / "worlds" / name
        world_root.parent.mkdir(parents=True, exist_ok=True)
        invoke(["child", "setup", "--workload", name, "--world", str(world_root)],
               runs_root / f"{name}-setup", args.logs / f"{name}-setup.log",
               args.logs / f"{name}-setup.json", also=(world_root,))
        cases: dict[str, Any] = {}
        for workers in args.workers:
            case = _RestartCase(name, world_root, workers, args.logs)
            fresh_dir = runs_root / f"{name}-w{workers}-fresh"
            fresh = case.step("fresh", fresh_dir, [])
            truth = case.held(fresh_dir, "fresh")
            by_boundary: dict[str, Any] = {"fresh": fresh}
            for boundary in [*args.boundaries, *(["legacy"] if args.legacy else [])]:
                where = runs_root / f"{name}-w{workers}-{boundary}"
                kill = RESTART_BOUNDARIES["dense_index" if boundary == "legacy" else boundary]
                interrupted = case.step("interrupted", where, ["--kill-at", kill])
                resumed = case.step(
                    "resumed", where, ["--resume", *(["--legacy"] if boundary == "legacy" else [])])
                same = case.held(where, boundary) == truth
                if not same:
                    raise SystemExit(f"{name} w{workers} {boundary}: the resumed release is "
                                     "not the uninterrupted one's")
                by_boundary[boundary] = {
                    "kill_at": kill, "interrupted": interrupted, "resumed": resumed,
                    "same_release": same,
                    "resume_over_fresh": round(resumed["wall_s"] / fresh["wall_s"], 3),
                    "overhead_s": round(interrupted["wall_s"] + resumed["wall_s"]
                                        - fresh["wall_s"], 3),
                }
                print(f"{name} w{workers} {boundary}: interrupted {interrupted['wall_s']:.1f}"
                      f" s, resumed {resumed['wall_s']:.1f} s, fresh {fresh['wall_s']:.1f} s",
                      flush=True)
            cases[f"w{workers}"] = by_boundary
        record["workloads"][name] = cases
    record["boundaries"] = {b: RESTART_BOUNDARIES[b] for b in args.boundaries}
    record["machine_after"] = _machine()
    write_artifact(args.out, record)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    steps = parser.add_subparsers(dest="command", required=True)
    go = steps.add_parser("run", help="measure the worlds and write a record")
    go.add_argument("--work", type=Path, required=True, help="scratch for worlds and runs")
    go.add_argument("--out", type=Path, required=True, help="the record; must not exist")
    go.add_argument("--logs", type=Path, help="each invocation's log; must not exist")
    go.add_argument("--workloads", nargs="+", default=list(PROTOCOL["workloads"]),
                    choices=sorted(WORKLOADS))
    go.add_argument("--workers", nargs="+", type=int, default=list(PROTOCOL["workers"]))
    go.add_argument("--reps", type=int, default=PROTOCOL["reps"])
    go.add_argument("--keep-releases", action="store_true")
    held = steps.add_parser("check", help="refuse a record that is not the frozen baseline, "
                            "or with --fresh not a replay of it")
    held.add_argument("record", type=Path)
    held.add_argument("--fresh", action="store_true",
                      help="hold a fresh run's record to the verified frozen baseline")
    versus = steps.add_parser("compare", help="hold a candidate record to the frozen "
                              "baseline for #592 or #593; approves no speedup by itself")
    versus.add_argument("candidate", type=Path)
    versus.add_argument("--out", type=Path, required=True, help="the report; must not exist")
    versus.add_argument("--ticket", choices=("592", "593"), default="592",
                        help="whose criteria: #592's writes and partitions (the default) "
                        "or #593's one index build, once-written shards and combined "
                        "finalisation")
    pair = steps.add_parser("paired", help="judge a paired rerun of the baseline's code and "
                            "the candidate's (#593); approves no speedup by itself")
    pair.add_argument("manifest", type=Path, help="JSON: the runs in order, each with side, "
                      "workload, workers, rep and its `run` record's path")
    pair.add_argument("--out", type=Path, required=True, help="the report; must not exist")
    pre = steps.add_parser("prepass", help="time the frozen code's Overflow pre-pass "
                           "(#593 review) on the crossover worlds a `run` generated")
    pre.add_argument("--work", type=Path, required=True, help="a `run`'s --work")
    pre.add_argument("--frozen-tree", type=Path, required=True,
                     help="a read-only archive of the frozen baseline's commit")
    pre.add_argument("--out", type=Path, required=True, help="the record; must not exist")
    pre.add_argument("--logs", type=Path, required=True, help="must not exist")
    pre.add_argument("--reps", type=int, default=5)
    charge = steps.add_parser("charged", help="#593's criterion with the eliminated "
                              "pre-pass charged back; approves no speedup by itself")
    charge.add_argument("comparison", type=Path, help="`compare --ticket 593`'s report")
    charge.add_argument("--prepass", type=Path, required=True, help="`prepass`'s record")
    charge.add_argument("--out", type=Path, required=True, help="the report; must not exist")
    again = steps.add_parser("restart", help="interrupt a completion at each declared "
                             "boundary and resume it, beside an uninterrupted one (#594)")
    again.add_argument("--work", type=Path, required=True, help="scratch for worlds and runs")
    again.add_argument("--out", type=Path, required=True, help="the record; must not exist")
    again.add_argument("--logs", type=Path, required=True, help="must not exist")
    again.add_argument("--workloads", nargs="+", default=["sparse"], choices=sorted(WORKLOADS))
    again.add_argument("--workers", nargs="+", type=int, default=[1, 2])
    again.add_argument("--boundaries", nargs="+", default=list(RESTART_BOUNDARIES),
                       choices=sorted(RESTART_BOUNDARIES))
    again.add_argument("--legacy", action="store_true",
                       help="also resume from the blocks alone, #569's resume")
    one = steps.add_parser("child", help="one bounded invocation (run's own)")
    one.add_argument("step", choices=("setup", "complete", "reference", "prepass", "restart"))
    one.add_argument("--workload", required=True)
    one.add_argument("--world", required=True)
    one.add_argument("--release")
    one.add_argument("--n-workers", type=int)
    one.add_argument("--reps", type=int, default=1)
    one.add_argument("--kill-at")
    one.add_argument("--resume", action="store_true")
    one.add_argument("--legacy", action="store_true")
    one.add_argument("--result", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    given = sys.argv[1:] if argv is None else argv
    args = _parser().parse_args(given)
    if args.command == "child":
        child(args)
    elif args.command == "run":
        run(args, given)
    elif args.command == "prepass":
        prepass(args, given)
    elif args.command == "restart":
        restart(args, given)
    elif args.command == "charged":
        if args.out.exists():
            raise SystemExit(f"{args.out} exists: a charged report is written fresh")
        report = charged_593(json.loads(args.comparison.read_text()),
                             json.loads(args.prepass.read_text()))
        write_artifact(args.out, report)
        print(f"{args.out}: met at {report['met']} with the pre-pass charged back; missed at "
              f"{report['missed']} (inconclusive {report['inconclusive']}, met only on the "
              f"pre-pass's credit {report['met_only_on_prepass']}); it approves no speedup "
              "by itself")
    elif args.command == "paired":
        if args.out.exists():
            raise SystemExit(f"{args.out} exists: a paired report is written fresh")
        entries = json.loads(args.manifest.read_text())["runs"]
        records = [json.loads(Path(e["record"]).read_text()) for e in entries]
        report = paired_report(entries, records, json.loads(FROZEN.read_text()))
        write_artifact(args.out, report)
        print(f"{args.out}: {len(report['refused'])} refused, "
              f"{len(report.get('inconclusive', []))} inconclusive, "
              f"{len(report.get('regressions', []))} regression(s), criterion missed at "
              f"{report.get('missed')}; it approves no speedup by itself")
        if report["refused"]:
            raise SystemExit("\n".join(report["refused"][:40]))
    elif args.command == "compare":
        if args.out.exists():
            raise SystemExit(f"{args.out} exists: a comparison writes a fresh report")
        judge = compare_593 if args.ticket == "593" else compare
        report = judge(json.loads(FROZEN.read_text()), json.loads(args.candidate.read_text()))
        write_artifact(args.out, report)
        missed = (f", criterion missed at {report['missed']}"
                  if args.ticket == "593" and "missed" in report else "")
        print(f"{args.out}: {len(report['refused'])} refused, "
              f"{len(report.get('inconclusive', []))} inconclusive, "
              f"{len(report.get('regressions', []))} regression(s){missed}; it approves "
              "no speedup by itself")
        if report["refused"]:
            raise SystemExit("\n".join(report["refused"][:40]))
    else:
        record = json.loads(args.record.read_text())
        problems = (fresh_problems(record, json.loads(FROZEN.read_text())) if args.fresh
                    else frozen_problems(record))
        if problems:
            raise SystemExit(f"{args.record}: not a baseline ({len(problems)} problems):\n"
                             + "\n".join(problems))
        kind = "a replay of the frozen baseline" if args.fresh else "the frozen baseline"
        print(f"{args.record}: {kind}; it approves no performance")

if __name__ == "__main__":
    main()
