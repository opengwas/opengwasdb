"""Shared RSS probing for the query benchmarks.

Lives here rather than in one harness because the probe method is the
contract the reports rest on: each query shape runs in a fresh interpreter,
`baseline` is RSS with the store open before the query, `peak` is sampled on a
background thread *during* it (a query's intermediate buffers are freed before
it returns, so a before/after read misses the peak entirely), and RSS comes
from `/proc/self/statm` rather than `ru_maxrss`, which is a lifetime
high-water mark that cannot be reset. Two harnesses measure the same way or
their numbers are not comparable — so they share this one implementation.

The harness-specific half stays with the harness: which store to open, which
query shapes to build, and what extra argv the re-invocation needs.
`run_probe` re-invokes the *current* script with `--rss-shape <name>` and the
caller's extra argv, and reads back the single JSON line it prints.
"""

from __future__ import annotations

import json
import resource
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

_PAGE_BYTES = resource.getpagesize()


def resident_bytes(pid: int | str = "self") -> int:
    """Current (not high-water) resident bytes of process ``pid``, from its
    `/proc/<pid>/statm`: the one reading every RSS here is made of."""
    with open(f"/proc/{pid}/statm") as fh:
        return int(fh.read().split()[1]) * _PAGE_BYTES


def rss_mb() -> float:
    """Current (not high-water) RSS of this process in MB."""
    return resident_bytes() / 1024.0 / 1024.0


class PeakSampler:
    """Poll ``probe`` on a background thread and keep the maximum it returns.

    The one thread lifecycle every sampler here shares: a first reading on entry, one
    every ``interval`` seconds while the block runs, a last one on exit, and the count
    of readings taken, so a record can say how finely its peak was resolved. A value
    held for less than ``interval`` between two readings is missed: a peak is a lower
    bound. ``observe``, when given, sees each reading as it is taken.

    A reading that raises stops the thread and is kept as ``error``: a supervisor polls
    ``failed`` while the block runs, and leaving the block raises it, so a lost monitor
    never passes as a quiet one. A thread still running ``join_timeout`` seconds after the
    block is left is refused the same way: its reading is still to come, so its peak is
    not the block's.
    """

    def __init__(
        self, probe: Callable[[], float], interval: float = 0.005,
        observe: Callable[[float], None] | None = None, join_timeout: float = 2.0,
    ) -> None:
        self._probe = probe
        self._interval = interval
        self._observe = observe
        self._join_timeout = join_timeout
        self._stop = threading.Event()
        self.peak = 0.0
        self.samples = 0
        self.error: BaseException | None = None

    def _take(self) -> None:
        value = self._probe()
        self.samples += 1
        self.peak = max(self.peak, value)
        if self._observe is not None:
            self._observe(value)

    def __enter__(self) -> Self:
        self._take()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            while not self._stop.wait(self._interval):
                self._take()
        except BaseException as error:  # kept, then raised on exit: never swallowed
            self.error = error

    @property
    def failed(self) -> BaseException | None:
        """The reading's error, or a thread that stopped without being asked to."""
        if self.error is not None:
            return self.error
        if not self._thread.is_alive() and not self._stop.is_set():
            return RuntimeError("the sampler thread stopped")
        return None

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=self._join_timeout)
        if self._thread.is_alive():
            raise RuntimeError(
                f"the sampler thread is still running {self._join_timeout} s after its "
                "block: its last reading is missing"
            )
        if self.error is not None:
            raise RuntimeError(f"a sampler reading failed: {self.error}") from self.error
        self._take()


class RssSampler(PeakSampler):
    """Poll this process's RSS on a background thread and keep the maximum seen.

    The 5 ms interval trades resolution against perturbing the measurement;
    it resolves the sub-second shapes without measurably slowing them.
    """

    def __init__(self, interval: float = 0.005) -> None:
        super().__init__(rss_mb, interval)

    @property
    def peak_mb(self) -> float:
        return self.peak


def children(pid: int) -> list[int]:
    """``pid``'s children, read from every one of its tasks' `children` file: a child is
    listed under the thread that forked it, so the leader's file alone misses a pool's
    or another thread's. A task that exits between reads is skipped."""
    found: list[int] = []
    try:
        tasks = list(Path(f"/proc/{pid}/task").iterdir())
    except (FileNotFoundError, ProcessLookupError):
        return found
    for task in tasks:
        try:
            found += [int(child) for child in (task / "children").read_text().split()]
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


def descendants(pid: int) -> list[int]:
    """Every live descendant of ``pid`` (`children`, recursively)."""
    out: list[int] = []
    stack = children(pid)
    while stack:
        current = stack.pop()
        out.append(current)
        stack.extend(children(current))
    return out


def tree_rss_bytes(pid: int) -> int:
    """RSS of ``pid`` and every live descendant, from `/proc` (Linux only): a completion
    forks its workers, so its memory is the tree's. Shared pages a fork has not yet
    copied count once in each process, so the sum can exceed the memory in use; it never
    falls short of it, which is the side a budget must err on. A process that exits
    between reads is skipped."""
    total = 0
    for current in [pid, *descendants(pid)]:
        try:
            total += resident_bytes(current)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total


def sample_query(fn: Callable[[], dict[str, Any]]) -> dict[str, float]:
    """Run one query callable, returning its baseline/peak/delta RSS and count."""
    baseline = rss_mb()
    with RssSampler() as sampler:
        result = fn()
    peak = max(sampler.peak_mb, rss_mb())
    return {
        "baseline_mb": round(baseline, 1),
        "peak_mb": round(peak, 1),
        "delta_mb": round(peak - baseline, 1),
        "result_count": len(result["z"]),
    }


def run_probe(shape: str, extra_argv: list[str]) -> dict[str, Any]:
    """Re-invoke the current script for one shape's RSS record."""
    out = subprocess.run(
        [sys.executable, str(Path(sys.argv[0]).resolve()), "--rss-shape", shape, *extra_argv],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        raise SystemExit(f"RSS probe for {shape!r} failed:\n{out.stdout}\n{out.stderr}")
    record: dict[str, Any] = json.loads(out.stdout.strip().splitlines()[-1])
    return record
