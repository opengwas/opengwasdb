"""`ordered_map` yields in input order and bounds work in flight (#217)."""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import os
import select
import signal
import sys
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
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


def _invalid_on_three(i: int) -> int:
    """ogquery's `InvalidAssociations` at item 3: an error its message cannot rebuild."""
    from ogquery.associations.record import InvalidAssociations

    if i == 3:
        raise InvalidAssociations("Ragged Overflow of x", np.array([41]), np.array([7]),
                                  np.array([3]))
    return i


@pytest.mark.parametrize("n_workers", [3])
def test_worker_error_propagates(n_workers: int) -> None:
    with pytest.raises(RuntimeError, match="column 3 failed"):
        list(ordered_map(_fail_on_three, range(10), n_workers=n_workers))


@pytest.mark.parametrize("shared", [False, True])
def test_a_worker_error_its_message_cannot_rebuild_reaches_the_parent_as_raised(
    shared: bool,
) -> None:
    """An exception built from arguments its message does not hold -- ogquery's
    `InvalidAssociations`, naming the variant and Analysis -- pickles, then fails to
    unpickle in the parent, which breaks the pool (`BrokenProcessPool`) and loses the cell
    (#599 review 2). It arrives as inline: its type, its message, its attributes."""
    from ogquery.associations.record import InvalidAssociations

    def run(n_workers: int) -> BaseException:
        fn: Callable[..., int] = (
            partial(_ignore_shared, _invalid_on_three) if shared else _invalid_on_three)
        kwargs = {"shared": {"tag": 1}} if shared else {}
        with pytest.raises(Exception) as caught:
            list(ordered_map(fn, range(10), n_workers=n_workers, **kwargs))
        return caught.value

    inline, forked = run(1), run(3)
    assert type(inline) is InvalidAssociations, inline
    assert type(forked) is InvalidAssociations, repr(forked)
    assert str(forked) == str(inline) and "variant 41, analysis 7" in str(forked)
    assert forked.count == inline.count == 1


def _ignore_shared(fn: Callable[[int], int], _shared: Any, i: int) -> int:
    return fn(i)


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
    # A value is held only while its pool forks: with one shared map open, another thread
    # shares its own with a second, and each pool's workers have their own (#599 round 7:
    # the splice proof's answer walks run beside its cell proof's banded passes).
    first = ordered_map(_tagged, range(_ITEMS), n_workers=2, shared={"tag": 1})
    assert next(first)[:2] == (0, 1)
    with ThreadPoolExecutor(1) as other:
        second = other.submit(lambda: list(
            ordered_map(_tagged, range(_ITEMS), n_workers=2, shared={"tag": 2}))).result()
    assert [(i, tag) for i, tag, _pid in second] == [(i, 2) for i in range(_ITEMS)]
    assert [(i, tag) for i, tag, _pid in first] == [(i, 1) for i in range(1, _ITEMS)]
    assert os.getpid() not in {pid for _i, _tag, pid in second}
    # A worker still refuses a share of its own: its pool's value is still open to it.
    with pytest.raises(RuntimeError, match="already with an open pool"):
        list(ordered_map(_nested_share, range(2), n_workers=2, shared={"tag": 3}))


def _tagged(shared: dict[str, Any], i: int) -> tuple[int, int, int]:
    return i, shared["tag"], os.getpid()


def _nested_share(shared: dict[str, Any], i: int) -> list[tuple[int, int, int]]:
    return list(ordered_map(_tagged, range(2), n_workers=2, shared={"tag": shared["tag"]}))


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


@pytest.mark.parametrize("nested", [False, True])
def test_a_scope_joins_the_workers_of_a_map_its_consumer_abandoned(nested: bool) -> None:
    """A consumer that raises while its map is suspended -- Ctrl-C as it takes a result --
    keeps the generator, and with it the pool and its workers, for as long as the traceback
    lives. Inside `owned_pools` the map is the scope's: as the error leaves the scope, the
    work in flight is finished and every worker joined (#594 review). So too after a scope
    nested in it has come and gone, which takes itself, and no other, off (``nested``)."""
    from opengwasdb.build.ordered_pool import owned_pools

    pids_r, pids_w = os.pipe()
    go_r, go_w = os.pipe()
    workers: list[int] = []
    try:
        with pytest.raises(RuntimeError, match="consumer failed"), owned_pools():
            if nested:
                with owned_pools():
                    pass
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
    pool working for the thread that made it and holds it. One a thread makes and closes
    leaves the process's SIGINT handler alone."""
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
    # A pool made and closed on a thread of its own is that thread's alone: the process's
    # Ctrl-C, which only its main thread takes, is left as it was (#594 review).
    handler = signal.getsignal(signal.SIGINT)
    failures: list[BaseException] = []

    def on_a_thread() -> None:
        try:
            with fork_pool(2) as own:
                own.submit(int).result()
        except BaseException as exc:
            failures.append(exc)

    thread = threading.Thread(target=on_a_thread)
    thread.start()
    thread.join()
    assert failures == [] and signal.getsignal(signal.SIGINT) is handler


def stopped(child: Any, workers: Iterable[int], fds: Iterable[int]) -> None:
    """The end of a test that ran ``child`` and saw its pool's ``workers``, whatever happened:
    none of them left running, and ``fds`` closed."""
    for pid in workers:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    if child.is_alive():
        child.kill()
        child.join(30)
    for fd in fds:
        os.close(fd)


class _Lines:
    """The lines a process under test writes to ``fd``, read as they come."""

    def __init__(self, fd: int) -> None:
        self.fd, self.data = fd, b""
        self.seen: list[str] = []

    def until(self, done: Callable[[list[str]], bool], within: float) -> list[str]:
        deadline = time.monotonic() + within
        while not done(self.seen):
            assert _readable(self.fd, deadline), f"timed out: {self.seen}"
            chunk = os.read(self.fd, 4096)
            assert chunk, f"every writer exited: {self.seen}"
            *lines, self.data = (self.data + chunk).split(b"\n")
            self.seen.extend(line.decode() for line in lines)
        return self.seen


def _settling(
    report: int, go: int, fail: int, start: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a process of its own, as the CLI runs: two workers held mid-item, by ``go``, while
    the pool settles -- its map abandoned by a consumer interrupted (``interrupted``) or
    failed (``failed``, once told on ``fail``) inside `owned_pools`, or a ``with`` block's
    pool simply leaving it (``exit``, under a SIGINT handler of the caller's own). Says
    ``joining`` as the join begins, ``deferred`` for an interrupt the settling holds back,
    and, as the error leaves the scope, ``exited`` and its type."""
    import concurrent.futures
    import logging

    from opengwasdb.build.ordered_pool import fork_pool, owned_pools

    def say(line: str) -> None:
        os.write(report, f"{line}\n".encode())

    real_shutdown = concurrent.futures.ProcessPoolExecutor.shutdown

    def joining(pool: Any, *a: Any, **k: Any) -> None:
        say("joining")
        real_shutdown(pool, *a, **k)

    monkeypatch.setattr(concurrent.futures.ProcessPoolExecutor, "shutdown", joining)

    class Deferred(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            say("deferred")

    logging.getLogger("opengwasdb.build.ordered_pool").addHandler(Deferred())

    def own_handler(signum: int, frame: Any) -> None:
        say("handled")
        raise KeyboardInterrupt("the caller's own handler")

    try:
        if start == "exit":
            signal.signal(signal.SIGINT, own_handler)
            with fork_pool(2) as pool:
                for i in (1, 2):
                    pool.submit(_reported_then_held, report, go, i)
        else:
            with owned_pools():
                results = ordered_map(partial(_reported_then_held, report, go), range(6), 2)
                assert next(results) == 0
                say("taking")
                if start == "interrupted":
                    # Not `signal.pause()`: a SIGINT delivered between the interpreter's
                    # last check for signals and the call is lost, and it sleeps for ever.
                    # The wakeup fd is written by the C handler itself, so the select
                    # returns whenever the signal came, and the handler then raises.
                    wake_r, wake_w = os.pipe()
                    os.set_blocking(wake_w, False)
                    signal.set_wakeup_fd(wake_w)
                    select.select([wake_r], [], [])
                else:
                    # Failed only once both workers are held: a map closed earlier cancels
                    # every item the pool's manager has not yet queued, and could leave one
                    # worker idle (CI, 29 Dec 2026).
                    select.select([fail], [], [])
                raise RuntimeError("consumer failed")
    except BaseException as exc:
        say(f"exited {type(exc).__name__}")
        if start == "exit":
            say(f"handler {'kept' if signal.getsignal(signal.SIGINT) is own_handler else 'lost'}")
        return
    say("exited cleanly")


@pytest.mark.parametrize("start", ["interrupted", "failed", "exit"])
def test_an_interrupt_as_a_pool_settles_waits_for_its_workers(
    start: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl-C while a pool settles -- a second as the run waits on the workers the first left
    at work (``interrupted``), the first as a failed consumer's map is closed (``failed``),
    or as a ``with`` block's pool joins its workers (``exit``) -- is held back until every
    worker has finished the item it is at and exited, then raised as the caller's handler
    raises it (#594 review): nothing a pool's owner lets go of after it, a staged release
    handed back, its lock, is let go of with a worker still writing to it."""
    report_r, report_w = os.pipe()
    go_r, go_w = os.pipe()
    fail_r, fail_w = os.pipe()
    child = _fork.Process(target=_settling, args=(report_w, go_r, fail_r, start, monkeypatch))
    child.start()
    assert child.pid is not None
    os.close(report_w)
    lines = _Lines(report_r)
    workers: list[int] = []

    def pids(seen: list[str]) -> list[int]:
        return sorted({int(line) for line in seen if line.isdigit()})

    try:
        begun = "joining" if start == "exit" else "taking"
        lines.until(lambda seen: len(pids(seen)) == 2 and begun in seen, within=30)
        workers = pids(lines.seen)
        if start == "interrupted":
            os.kill(child.pid, signal.SIGINT)
        elif start == "failed":
            os.write(fail_w, b"fail")
        lines.until(lambda seen: "joining" in seen, within=30)
        assert all(_alive(pid) for pid in workers), "fixture: both workers mid-item"
        os.kill(child.pid, signal.SIGINT)
        lines.until(lambda seen: any(line.startswith(("exited", "deferred")) for line in seen),
                    within=30)
        assert all(_alive(pid) for pid in workers), "fixture: the workers still held"
        exited = [line for line in lines.seen if line.startswith("exited")]
        assert not exited, f"{exited} with workers {workers} alive, mid-item"
        os.write(go_w, b"go")
        lines.until(lambda seen: any(line.startswith("exited") for line in seen), within=30)
        assert not [pid for pid in workers if _alive(pid)], workers
        assert "exited KeyboardInterrupt" in lines.seen, lines.seen
        if start == "exit":
            lines.until(lambda seen: seen[-1].startswith("handler"), within=30)
            assert lines.seen[-3:] == ["handled", "exited KeyboardInterrupt", "handler kept"]
        child.join(30)
        assert child.exitcode == 0
    finally:
        stopped(child, workers, (report_r, go_r, go_w, fail_r, fail_w))


#: The size every worker's exit message is made in the test below, a frame of the kernel's
#: 4,096-byte page two to a page (a pid's own is 19 or 21 bytes, by how large it is).
_FRAME = 2000


def _close_a_pool_with_a_one_page_result_pipe(workers: int, report: Any) -> None:
    import concurrent.futures.process as futures_process
    import fcntl
    import types

    from opengwasdb.build import ordered_pool

    frame = ForkingPickler
    padding = b"\0" * (_FRAME - 4 - len(frame.dumps(b"\0" * _FRAME)) + _FRAME)
    assert len(frame.dumps(padding)) + 4 == _FRAME
    original = ordered_pool._SettlingPool.__init__

    def small_pipe(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        # A real kernel pipe, shrunk to the one page an over-quota user's new pipes get.
        fcntl.fcntl(self._result_queue._reader.fileno(), fcntl.F_SETPIPE_SZ, 4096)

    # `_process_worker` writes `os.getpid()` as it exits: here, a padded one of known size.
    shim = types.SimpleNamespace(getpid=lambda: padding)
    patched_os = types.ModuleType("os")
    patched_os.__dict__.update(os.__dict__, getpid=shim.getpid)
    with (
        mock.patch.object(ordered_pool._SettlingPool, "__init__", small_pipe),
        mock.patch.object(ordered_pool, "_EXIT_MESSAGE_BYTES", _FRAME),
        mock.patch.object(futures_process, "os", patched_os),
    ):
        with ordered_pool.fork_pool(workers) as pool:
            assert pool.submit(int).result() == 0
            report.value = len(pool._processes)
            signal.alarm(5)  # the close below is what hung; the clock starts as the task ends


def test_a_pool_with_more_workers_than_its_result_pipe_holds_exit_messages_closes() -> None:
    """A page holds two 2,000-byte exit messages, so a third worker used to block in its write
    for good as the pool closed (27 Dec 2026: 195 of 21 bytes). The pool now runs two."""
    started = _fork.Value("i", -1)
    child = _fork.Process(target=_close_a_pool_with_a_one_page_result_pipe, args=(4, started))
    child.start()
    child.join(30)
    if child.is_alive():
        child.kill()  # its workers die with it
        child.join()
    assert child.exitcode == 0, f"closing the pool hung or failed ({child.exitcode})"
    assert started.value == 2


def _square_and_pid(i: int) -> tuple[int, int]:
    return i * i, os.getpid()


def _square_band(band: tuple[int, int]) -> int:
    return band[0] * band[0]


def _fork_beside_another_threads_submit(which: str, done: Any) -> None:
    """In a child: a fork pool open, another thread inside its submit -- holding its wakeup's
    lock, as the splice proof's main thread did beside the answer walks (28 Dec 2026) -- and
    then, on this thread, a pool of ``which`` forked, run and closed. ``done``: 1 where the
    lock was held as it forked and every result came back, the pool closed."""
    import threading
    from concurrent.futures import process as futures_process

    from ogquery.banded import bands_of, pooled

    from opengwasdb.build import ordered_pool

    ordered_pool.EXIT_GRACE_SECONDS = 3600.0  # no bounded wait: the fork's own fix alone
    with ordered_pool.fork_pool(2) as beside:
        wakeup = futures_process._threads_wakeups[beside._executor_manager_thread]
        held, release = threading.Event(), threading.Event()

        def submitting() -> None:
            with wakeup._lock:
                held.set()
                release.wait()

        threading.Thread(target=submitting, daemon=True).start()
        held.wait()
        try:
            held_as_it_forked = wakeup._lock.locked()
            if which == "ordered_map":
                got = [square for square, _ in ordered_pool.ordered_map(
                    _square_and_pid, range(8), 2)]
            else:
                got = [square for _, square in pooled(_square_band, bands_of(8, 1), 2)]
        finally:
            release.set()
    done.value = int(held_as_it_forked and got == [i * i for i in range(8)])


def _descendants(pid: int) -> list[int]:
    """Every process under ``pid``, from /proc."""
    found: list[int] = []
    for task in Path(f"/proc/{pid}/task").glob("*"):
        with contextlib.suppress(OSError):
            for child in (task / "children").read_text().split():
                found += [int(child), *_descendants(int(child))]
    return found


def _ran_within(target: Callable[..., None], args: tuple[Any, ...], within: float) -> Any:
    """``target(*args)`` run in a forked child; the child, ended with everything under it
    where it has not finished ``within`` seconds."""
    child = _fork.Process(target=target, args=args)
    child.start()
    child.join(within)
    if child.is_alive():
        for pid in _descendants(child.pid):  # an ogquery pool's workers outlive it
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        child.kill()
        child.join()
    return child


@pytest.mark.parametrize("which", ["ordered_map", "pooled"])
def test_a_pool_forked_as_another_thread_submits_to_a_fork_pool_closes(which: str) -> None:
    """A worker forked while another thread of its parent held a process pool's wakeup lock
    waited on its copy for good as it exited, and its pool's close with it: the splice
    proof's answer walk, 1 h 56 min (28 Dec 2026). Every child forked in an engine process
    now forgets the parent's pools (`opengwasdb.forked_exit`): the engine's pools and
    ogquery's `pooled` alike."""
    done = _fork.Value("i", -1)
    child = _ran_within(_fork_beside_another_threads_submit, (which, done), 30)
    assert child.exitcode == 0, f"the {which} pool's close hung or failed ({child.exitcode})"
    assert done.value == 1, "fixture: the lock was held as the pool forked, every result back"


class _Counted(logging.Handler):
    """Counts the warnings that name a worker its exit timer ended."""

    def __init__(self, warned: Any) -> None:
        super().__init__(logging.WARNING)
        self.warned = warned

    def emit(self, record: logging.LogRecord) -> None:
        if "did not exit" in record.getMessage():
            self.warned.value += 1


def _square_never_exiting(i: int) -> tuple[int, int]:
    """``i * i`` from a worker that, done, never exits: its interpreter's exit joins a thread
    that never ends, as it would wait on a held lock's copy."""
    import threading

    threading.Thread(target=threading.Event().wait).start()
    return i * i, os.getpid()


#: Set in `_close_a_pool_whose_workers_never_exit` before its pool forks; its workers inherit it.
_told: Any = None


def _square_once_told(i: int) -> int:
    assert _told.wait(30)
    return i * i


def _close_a_pool_whose_workers_never_exit(done: Any, warned: Any) -> None:
    import threading

    from opengwasdb.build import ordered_pool

    ordered_pool.EXIT_GRACE_SECONDS = 1.0
    logging.getLogger(ordered_pool.__name__).addHandler(_Counted(warned))
    got = list(ordered_pool.ordered_map(_square_never_exiting, range(8), 2))
    # A worker still at work is waited for, however far past the grace its work runs: told
    # to finish three graces after its pool began to close.
    global _told
    _told = _fork.Event()
    with ordered_pool.fork_pool(2) as pool:
        slow = pool.submit(_square_once_told, 3)
        threading.Timer(3 * ordered_pool.EXIT_GRACE_SECONDS, _told.set).start()
    ended = len({pid for _, pid in got})
    done.value = ended if [square for square, _ in got] == [i * i for i in range(8)] and (
        slow.result() == 9) else 0


def test_a_finished_worker_that_does_not_exit_is_ended_with_a_warning() -> None:
    """Whatever holds a finished worker's exit -- the lock above, or another a fork inherits
    held -- its pool's close no longer waits on it for good: past `EXIT_GRACE_SECONDS` it is
    ended and named. It has returned every result and its exit message; one at work is not
    touched."""
    done, warned = _fork.Value("i", -1), _fork.Value("i", 0)
    child = _ran_within(_close_a_pool_whose_workers_never_exit, (done, warned), 30)
    assert child.exitcode == 0, f"the pool's close hung or failed ({child.exitcode})"
    assert done.value >= 1, "fixture: every result back, from at least one worker"
    assert warned.value == done.value, (done.value, warned.value)


_worker_log = logging.getLogger("tests.a_worker_s_own_log")


def _square_logged(i: int) -> tuple[int, int]:
    _worker_log.warning("worker line %d", i)
    return _square_and_pid(i)


def _square_band_logged(band: tuple[int, int]) -> int:
    return _square_logged(band[0])[0]


def _fork_beside_another_threads_log_line(which: str, done: Any, path: Path) -> None:
    """In a child: a pool of ``which`` whose first worker is forked while another thread is
    writing to stderr, its buffer's lock held, as a log line on a busy disk holds it; and
    whose workers log as they work. ``done``: 1 where the lock was held as that worker
    forked, and every result came back and the pool closed."""
    import io
    import threading

    from ogquery import banded

    from opengwasdb.build import ordered_pool

    writing, written, parent = threading.Event(), threading.Event(), os.getpid()

    class _SlowDisk(io.FileIO):
        def write(self, line: Any) -> int:
            if os.getpid() == parent:
                writing.set()
                written.wait()
            return super().write(line)

    stderr = io.TextIOWrapper(io.BufferedWriter(_SlowDisk(path, "a")), line_buffering=True)
    held_as_it_forked: list[bool] = []

    def before() -> None:  # after the fork's own flush of stderr, which waits for the lock
        if not held_as_it_forked:
            threading.Thread(target=stderr.write, args=("parent line\n",), daemon=True).start()
            held_as_it_forked.append(writing.wait(30) and not written.is_set())

    # No bounded exit: the fork's own fix alone.
    ordered_pool.EXIT_GRACE_SECONDS = banded.EXIT_GRACE_SECONDS = 3600.0
    sys.stderr = stderr
    _worker_log.addHandler(logging.StreamHandler())
    os.register_at_fork(before=before, after_in_parent=written.set)
    if which == "ordered_map":
        got = [square for square, _ in ordered_pool.ordered_map(_square_logged, range(8), 2)]
    else:
        got = [square for _, square in banded.pooled(
            _square_band_logged, banded.bands_of(8, 1), 2)]
    done.value = int(held_as_it_forked == [True] and got == [i * i for i in range(8)])


@pytest.mark.parametrize("which", ["ordered_map", "pooled"])
def test_a_worker_forked_as_another_thread_logs_works_and_exits(
    which: str, tmp_path: Path,
) -> None:
    """A worker forked while another thread was writing a log line waited on its copy of the
    stream's lock for good: at its own first line, its result never sent, or at the flush
    every worker ends with. A splice's answer walks stood still both ways (29-30 Dec 2026),
    and a bound on a worker's exit ends only the second. Every child forked in an engine
    process now writes through a stream of its own (`opengwasdb.forked_exit`), to the same
    file: every line arrives, once."""
    done = _fork.Value("i", -1)
    child = _ran_within(
        _fork_beside_another_threads_log_line, (which, done, tmp_path / "log"), 30)
    assert child.exitcode == 0, f"the {which} pool hung or failed ({child.exitcode})"
    assert done.value == 1, "fixture: the lock was held as the pool forked, every result back"
    assert sorted((tmp_path / "log").read_text().splitlines()) == [
        "parent line", *(f"worker line {i}" for i in range(8))]


@pytest.mark.parametrize("why", ["hooks_refused", "no_private_hook"])
def test_a_worker_that_cannot_bound_its_exit_works_without_the_timer(
    why: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that cannot register its exit timer -- forked from a process whose threading
    module refuses new exit hooks, as one whose main thread has finished does, or on a
    Python without the private hook -- failed in its initializer, and the map with it
    (review of 19f0885b). It works, and exits, without the timer, as it did before there
    was one. (A process pool refuses work itself once its interpreter is past its exit
    hooks, so here the refusal alone is inherited.)"""
    import threading

    from opengwasdb.build import ordered_pool

    if why == "hooks_refused":
        monkeypatch.setattr(threading, "_SHUTTING_DOWN", True)
    else:
        monkeypatch.delattr(threading, "_register_atexit")
    assert list(ordered_pool.ordered_map(abs, range(-3, 3), 2)) == [3, 2, 1, 0, 1, 2]


def test_the_fork_hook_needs_no_process_pool_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a Python whose process pools keep no exit table, the fork hook has nothing to
    empty and forks on: it raised in every child (review of 19f0885b)."""
    import concurrent.futures.process

    from opengwasdb import forked_exit

    monkeypatch.delattr(concurrent.futures.process, "_threads_wakeups")
    vars(forked_exit)["_forget_the_parents_pools"]()


def _close_a_pool_that_cannot_start_a_thread(done: Any) -> None:
    """A pool closed when no new thread can start (a task quota spent): ``done`` 1 where the
    close ran all the same and every worker had exited when it returned."""
    import threading

    from opengwasdb.build import ordered_pool

    pool = ordered_pool.fork_pool(2)
    assert pool.submit(int).result() == 0
    workers = list(pool._processes.values())
    with mock.patch.object(threading.Thread, "start",
                           side_effect=RuntimeError("can't start new thread")):
        pool.shutdown()
    done.value = int(all(worker.exitcode is not None for worker in workers))


def test_a_pool_closes_its_workers_when_no_thread_can_start() -> None:
    """A close that needed a thread of its own raised before it joined a worker, where the
    task quota was spent (review of 12c3f8d8): a caller let go of a staged release while a
    worker still wrote to it. The close starts nothing."""
    done = _fork.Value("i", -1)
    child = _ran_within(_close_a_pool_that_cannot_start_a_thread, (done,), 30)
    assert child.exitcode == 0, f"the close raised or hung ({child.exitcode})"
    assert done.value == 1, "a worker outlived the pool's close"


#: Set by `_square_never_exiting_once_told` as it starts; inherited as `_told` is.
_started: Any = None


def _square_never_exiting_once_told(i: int) -> int:
    """`_square_never_exiting`, once `_told` is set."""
    _started.set()
    assert _told.wait(30)
    return _square_never_exiting(i)[0]


def _cancel_beside_a_worker_that_never_exits(done: Any, warned: Any) -> None:
    from opengwasdb.build import ordered_pool

    ordered_pool.EXIT_GRACE_SECONDS = 1.0
    logging.getLogger(ordered_pool.__name__).addHandler(_Counted(warned))
    global _told, _started
    _told, _started = _fork.Event(), _fork.Event()
    pool = ordered_pool.fork_pool(1)
    futures = [pool.submit(_square_never_exiting_once_told, i) for i in range(6)]
    assert _started.wait(30), "fixture: the first task reached the worker"
    # The worker goes on only once the close has cancelled what it could: then some work is
    # cancelled and the rest returns, however slow the host.
    for future in futures:
        future.add_done_callback(lambda f: f.cancelled() and _told.set())
    # Ctrl-C as a pool warms up: its work cancelled, the work at a worker finished.
    pool.shutdown(wait=True, cancel_futures=True)
    finished = [f.result() for f in futures if not f.cancelled()]
    done.value = int(finished == [i * i for i in range(len(finished))]
                     and 0 < len(finished) < len(futures))


def test_a_cancelled_pool_ends_a_finished_worker_that_does_not_exit() -> None:
    """Cancelled as it closed, a pool's manager replaced the table of work it had pending:
    a watcher reading the table it began with never saw the work end, and waited on a
    worker that would not exit for good (review of 12c3f8d8). Each worker now ends its own
    exit past the grace, whatever the pool's tables say."""
    done, warned = _fork.Value("i", -1), _fork.Value("i", 0)
    child = _ran_within(_cancel_beside_a_worker_that_never_exits, (done, warned), 30)
    assert child.exitcode == 0, f"the cancelled pool's close hung ({child.exitcode})"
    assert done.value == 1, "fixture: some work cancelled, the rest returned"
    assert warned.value == 1


def test_a_cap_inside_a_cap_walks_no_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the outermost `single_threaded_blas` asks threadpoolctl, which walks the dynamic
    loader; one opened inside it, on any thread, is already capped. A walk while another
    thread forks would hand the child the loader's lock held: Rho's own pool inside the
    splice proof's walks (review of 12c3f8d8)."""
    import threading

    from threadpoolctl import threadpool_info

    from opengwasdb.build import ordered_pool

    def blas_threads() -> set[int]:
        return {i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"}

    asked: list[int] = []
    real = ordered_pool.threadpool_limits

    def counted(*args: Any, **kwargs: Any) -> Any:
        asked.append(1)
        return real(*args, **kwargs)

    with real(limits=4, user_api="blas"):
        assert blas_threads() == {4}, "fixture: BLAS on four threads"
        monkeypatch.setattr(ordered_pool, "threadpool_limits", counted)
        with ordered_pool.single_threaded_blas():
            def capped_again() -> None:
                with ordered_pool.single_threaded_blas():
                    assert blas_threads() == {1}

            inner = threading.Thread(target=capped_again)
            with ordered_pool.single_threaded_blas():
                assert blas_threads() == {1}
            inner.start()
            inner.join()
            assert blas_threads() == {1}
            # A child forked as another thread holds the cap's lock opens a scope all the same.
            held, release = threading.Event(), threading.Event()

            def holding() -> None:
                with ordered_pool._blas_lock:
                    held.set()
                    release.wait()

            threading.Thread(target=holding, daemon=True).start()
            assert held.wait(30), "fixture: another thread holds the cap's lock"
            try:
                child = _ran_within(_open_a_cap, (), 20)
            finally:
                release.set()
            assert child.exitcode == 0, f"the forked child's cap hung ({child.exitcode})"
        assert asked == [1]


def _open_a_cap() -> None:
    from opengwasdb.build import ordered_pool

    with ordered_pool.single_threaded_blas():
        pass
