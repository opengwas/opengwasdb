"""`ordered_map` yields in input order and bounds work in flight (#217)."""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import select
import signal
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




def _record_and_wait(report: int, i: int) -> int:
    """A worker that reports its pid and then works on, as a band write does, until killed."""
    report_pid(report)
    signal.pause()
    return i


def report_pid(report: int) -> None:
    """A pool worker's report of its pid to the test watching it (`killed_with_its_workers`)."""
    os.write(report, f"{os.getpid()}\n".encode())


def _alive(pid: int) -> bool:
    """Whether ``pid`` still runs: neither gone nor a zombie awaiting its reaper."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):  # gone, or going as it is read
        return False
    return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")


def _readable(fd: int, deadline: float) -> bool:
    """Whether ``fd`` has something to read, or its end, before ``deadline``."""
    ready, _, _ = select.select([fd], [], [], max(0.0, deadline - time.monotonic()))
    return bool(ready)


def _reported(pids: int, n: int, within: float) -> list[int]:
    """The pids ``n`` workers reported on ``pids`` within ``within`` seconds."""
    data, deadline = b"", time.monotonic() + within
    while data.count(b"\n") < n:
        assert _readable(pids, deadline), f"{n} workers did not start: {data!r}"
        chunk = os.read(pids, 4096)
        assert chunk, f"every reporter exited before {n} workers started: {data!r}"
        data += chunk
    return sorted({int(pid) for pid in data.split()})


def _ended(held: int, within: float) -> bool:
    """Whether every process holding the other end of ``held`` exits within ``within``."""
    deadline = time.monotonic() + within
    while _readable(held, deadline):
        if os.read(held, 4096) == b"":
            return True
    return False


def killed_with_its_workers(target: Callable[[int], Any], n: int, *, within: float) -> None:
    """Run ``target`` in a forked process, giving it the descriptor its pool's workers report
    their pids on (`report_pid`). Once ``n`` distinct workers have, kill it by SIGKILL and
    require every one of them gone within 10 s (#594 review). Waited for, not slept on:
    every process inherits the write end of a pipe the test does not hold, so its read end
    ends exactly when the last of them has exited. Every process the test saw is killed at
    the end whatever happens, so none outlives it."""
    pids_r, pids_w = os.pipe()
    held_r, held_w = os.pipe()
    proc = _fork.Process(target=target, args=(pids_w,))
    proc.start()
    os.close(pids_w)
    os.close(held_w)
    workers: list[int] = []
    try:
        workers = _reported(pids_r, n, within)
        assert len(workers) == n and all(_alive(pid) for pid in workers), workers
        os.kill(proc.pid, signal.SIGKILL)
        proc.join(30)
        assert proc.exitcode == -signal.SIGKILL
        assert _ended(held_r, 10), f"workers {workers} outlived their parent"
    finally:
        for pid in workers:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        if proc.is_alive():
            proc.kill()
            proc.join(30)
        os.close(pids_r)
        os.close(held_r)


def _two_waiting_workers(report: int) -> None:
    list(ordered_map(partial(_record_and_wait, report), range(2), 2))


def _two_waiting_workers_on_a_thread(report: int) -> None:
    """`_two_waiting_workers` on a thread of its own, as a caller's background thread runs a
    completion: the pool is that thread's, which forks its workers."""
    import threading

    worker = threading.Thread(target=_two_waiting_workers, args=(report,))
    worker.start()
    worker.join()


@pytest.mark.parametrize("target", [_two_waiting_workers, _two_waiting_workers_on_a_thread])
def test_workers_exit_when_their_parent_is_killed_outright(target: Callable[[int], Any]) -> None:
    """A pool's parent killed by SIGKILL takes its forked workers with it (#594 review):
    none is left working -- writing, holding what it inherited, the run's lock among it --
    after the process that would have collected its result is gone; and so whatever thread
    of it made the pool."""
    killed_with_its_workers(target, 2, within=30)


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


def _reported_then_held(report: int, go: int, i: int) -> int:
    """Item 0 at once; every later item's worker reports its pid and waits for the word."""
    if i:
        report_pid(report)
        select.select([go], [], [])
    return i


def test_a_scope_joins_the_workers_of_a_map_its_consumer_abandoned() -> None:
    """A consumer that raises while its map is suspended -- Ctrl-C as it takes a result --
    keeps the generator, and with it the pool and its workers, for as long as the traceback
    lives. Inside `owned_pools` the map is the scope's: as the error leaves the scope, the
    work in flight is finished and every worker joined (#594 review)."""
    from opengwasdb.build.ordered_pool import owned_pools

    pids_r, pids_w = os.pipe()
    go_r, go_w = os.pipe()
    workers: list[int] = []
    try:
        with pytest.raises(RuntimeError, match="consumer failed"), owned_pools():
            results = ordered_map(partial(_reported_then_held, pids_w, go_r), range(6), 2)
            assert next(results) == 0
            workers = _reported(pids_r, 2, within=30)
            assert all(_alive(pid) for pid in workers), "fixture: both workers mid-item"
            os.write(go_w, b"go")
            raise RuntimeError("consumer failed")
        assert not [pid for pid in workers if _alive(pid)], workers
    finally:
        for pid in workers:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        for fd in (pids_r, pids_w, go_r, go_w):
            os.close(fd)


def test_a_pool_s_workers_live_as_long_as_the_thread_that_made_it() -> None:
    """The kernel kills a worker when the *thread* that forked it exits (#594 review), so a
    pool forks its workers as it is made, on the making thread, not at the first submit
    wherever that falls: a first submit from a thread that has since exited leaves the
    pool working for the thread that made it and holds it."""
    import threading

    from opengwasdb.build.ordered_pool import fork_pool

    with fork_pool(2) as pool:
        first: list[int] = []
        helper = threading.Thread(target=lambda: first.append(pool.submit(os.getpid).result()))
        helper.start()
        helper.join()
        assert first and first[0] != os.getpid(), "fixture: the helper's submit ran"
        # Each worker still answers, after the helper that first submitted has exited.
        assert len({pool.submit(os.getpid).result() for _ in range(8)} - {os.getpid()}) >= 1
