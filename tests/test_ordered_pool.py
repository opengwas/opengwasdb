"""`ordered_map` yields in input order and bounds work in flight (#217)."""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import signal
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from opengwasdb.build.ordered_pool import RESULTS_HELD_PER_WORKER, ordered_map

_WORKERS = 4
# The whole input fits the pool's window, so item 0 can wait on later items
# that would otherwise not be submitted until it yielded.
_ITEMS = RESULTS_HELD_PER_WORKER * _WORKERS
# Item 0 waits for every other item to finish before returning, and each item
# logs its completion position here. A shared counter rather than a sleep makes
# that ordering a condition, not a race with the clock; a map that yields in
# completion order therefore fails the order assertion below.
_fork = multiprocessing.get_context("fork")
_completed = _fork.Value("i", 0)
_completion_order = _fork.Array("i", _ITEMS)


def _reverse_completion(i: int) -> tuple[int, int]:
    _claim_completion(i)
    return i, os.getpid()


def _reverse_completion_shared(shared: dict[str, Any], i: int) -> tuple[int, int, int]:
    """`_reverse_completion` beside the shared value's tag and the process id."""
    _claim_completion(i)
    return i, shared["tag"], os.getpid()


def _claim_completion(i: int) -> None:
    """Item 0 waits for every other item; each then records its position."""
    if i == 0:
        while True:
            with _completed.get_lock():
                if _completed.value >= _ITEMS - 1:
                    break
            os.sched_yield()
    with _completed.get_lock():
        position = _completed.value
        _completed.value += 1
    _completion_order[position] = i


def _reset_completion() -> None:
    with _completed.get_lock():
        _completed.value = 0


def _fail_on_three(i: int) -> int:
    if i == 3:
        raise RuntimeError("column 3 failed")
    return i


def test_parallel_results_come_back_in_input_order() -> None:
    _reset_completion()
    results = list(ordered_map(_reverse_completion, range(_ITEMS), n_workers=_WORKERS))
    assert [i for i, _ in results] == list(range(_ITEMS))
    # Fixture is meaningful only if work really left the parent process...
    assert {pid for _, pid in results} - {os.getpid()}
    # ... and if completion order really differed from input order: item 0,
    # which input order demands is returned first, completed last.
    assert list(_completion_order)[-1] == 0


@pytest.mark.parametrize("n_workers", [3])
def test_worker_error_propagates(n_workers: int) -> None:
    with pytest.raises(RuntimeError, match="column 3 failed"):
        list(ordered_map(_fail_on_three, range(10), n_workers=n_workers))


# ── ordered_map with one shared value (#395) ────────────────────────────────


def test_shared_value_keeps_input_order_under_a_slow_item() -> None:
    """A shared value does not cost ``ordered_map`` its ordering (issue #395).

    The same rendezvous as the order test above: item 0 finishes only after
    every later item, so a map that yielded as results completed would return
    it last.
    """
    _reset_completion()
    results = list(
        ordered_map(
            _reverse_completion_shared,
            range(_ITEMS),
            n_workers=_WORKERS,
            shared={"tag": 11},
        )
    )
    assert [i for i, _tag, _pid in results] == list(range(_ITEMS))
    assert {tag for _i, tag, _pid in results} == {11}
    # Meaningful only if the work really left the parent process and completion
    # order really differed from input order: item 0 completed last.
    assert os.getpid() not in {pid for _i, _tag, pid in results}
    assert list(_completion_order)[-1] == 0


# ── fork_each: one shared value, results in completion order ─────────────────




def _record_and_wait(pids: str, i: int) -> int:
    """A worker that records its pid and then works on, as a band write does, until killed."""
    with open(pids, "a") as handle:
        handle.write(f"{os.getpid()}\n")
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        time.sleep(0.05)
    return i


def _alive(pid: int) -> bool:
    """Whether ``pid`` still runs: neither gone nor a zombie awaiting its reaper."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):  # gone, or going as it is read
        return False
    return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")


def _within(seconds: float, condition: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the supported Linux path")
def test_workers_exit_when_their_parent_is_killed_outright(tmp_path: Path) -> None:
    """A pool's parent killed by SIGKILL takes its forked workers with it (#594 review):
    none is left working -- writing, holding what it inherited, the run's lock among it --
    after the process that would have collected its result is gone. Every worker the test
    saw is killed at the end whatever happens, so none outlives it."""
    pids = tmp_path / "pids"

    def parent() -> None:
        list(ordered_map(partial(_record_and_wait, str(pids)), range(2), 2))

    proc = _fork.Process(target=parent)
    proc.start()
    workers: list[int] = []
    try:
        assert _within(30, lambda: pids.exists() and len(pids.read_text().split()) == 2)
        workers = [int(pid) for pid in pids.read_text().split()]
        assert all(_alive(pid) for pid in workers), "fixture: both workers at work"
        os.kill(proc.pid, signal.SIGKILL)
        proc.join(30)
        assert proc.exitcode == -signal.SIGKILL
        assert _within(10, lambda: not any(_alive(pid) for pid in workers)), workers
    finally:
        for pid in workers:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        if proc.is_alive():
            proc.kill()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the supported Linux path")
def test_a_worker_whose_parent_died_before_it_asked_to_die_with_it_exits() -> None:
    """The race the parent-death signal leaves: a parent dead before its worker set it is
    never signalled, so the worker checks its parent is still the one that forked it."""
    from opengwasdb.build.ordered_pool import _exit_with_parent

    child = _fork.Process(target=_exit_with_parent, args=(os.getpid() + 10**7,))
    child.start()
    child.join(30)
    assert child.exitcode == -signal.SIGKILL
    alive = _fork.Process(target=_exit_with_parent, args=(os.getpid(),))
    alive.start()
    alive.join(30)
    assert alive.exitcode == 0
