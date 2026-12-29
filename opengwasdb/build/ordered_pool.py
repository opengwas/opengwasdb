"""Ordered, bounded parallel map for per-column build phases (#217).

The post-Pass-2 consolidation walks independent columns (or zarr row chunks)
whose results must be combined in input order: CSR offsets align with
``analysis_index``, overflow tables and top-hit harvests are ordered. A plain
``as_completed`` loop would reorder them silently, and ``pool.map`` over a list
submits every item at once and holds every result. ``ordered_map`` does
neither: it keeps at most `RESULTS_HELD_PER_WORKER` items a worker submitted,
and yields results strictly in input order.

Workers are forked, so large read-only state the parent set up before the call
(numpy arrays, not Python dicts, which fork copies page by page as reference
counts change) is shared without pickling. ``fn`` and each item must still be
picklable to cross the pool boundary; results are pickled back. A call that
also needs one value of its own -- a reference panel, a routing table -- passes
it as ``shared``, and the forked workers inherit it rather than receiving a
copy per item.

With ``n_workers <= 1`` no pool is created and ``fn`` runs in the calling
process, which is the serial path every caller keeps.

``fork_each`` is the per-Analysis form Pass 2 uses: results in completion
order, and one ``shared`` value -- a routing table, a spill directory --
handed to every call. Forked workers inherit it, so it is never pickled.

Both are generators, so their pool lives as long as the generator does: a consumer
that raises while one is suspended -- Ctrl-C as it takes a result -- leaves the pool
open, its workers writing, for as long as the traceback keeps the generator.
``owned_pools`` gives them an owner: every map begun in its scope, on its thread, is
closed as the scope exits, each pool's work cancelled and its workers joined, before
whatever encloses the scope -- a run's hand-back of its staged release, its lock --
lets go (#594).

That settling is not itself cut short: Ctrl-C while a pool joins its workers -- a second
one as a run waits on the workers its first left at work -- is held back until they have
exited, then raised as the caller's handler raises it (`interrupts_held`). A worker cannot
be stopped mid-write and the parent let go of what it writes; one is waited for, and a
process killed outright (SIGTERM, SIGKILL) takes its workers with it (`fork_pool`).
"""

from __future__ import annotations

import ctypes
import fcntl
import logging
import mmap
import multiprocessing
import os
import pickle
import signal
import sys
import threading
import weakref
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import cache, partial
from typing import Any, TypeVar, overload

from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

T = TypeVar("T")
R = TypeVar("R")
S = TypeVar("S")

log = logging.getLogger(__name__)

# The value a shared call hands its workers, and the process that shared it. Set in the
# parent as the pool forks and cleared once it has, so a worker reads what the parent held.
_shared: Any = None
_shared_by: int | None = None
# Held while a shared pool forks: one thread's value never reaches another's workers.
_share_lock = threading.Lock()

#: Marks a call that carries no shared value, so that one which is deliberately
#: ``None`` is still shared rather than silently dropped.
_NO_SHARED: Any = object()

#: The results an ordered pool's parent holds for each worker at most: what it
#: has submitted and not yet taken back. Two keep every worker busy while the
#: parent waits on the result ahead of them. One window for every pool, so the
#: memory a pool is sized against (`encoding.memory.pool_workers`) counts what
#: the parent really holds.
RESULTS_HELD_PER_WORKER = 2


def fork_pool(n_workers: int, *, keep_freed: bool = False) -> ProcessPoolExecutor:
    """A ``ProcessPoolExecutor`` pinned to the fork start method.

    Its workers inherit the parent's read-only state, numpy lookup arrays among
    them, without re-pickling it per task. Only correct on platforms with fork
    (Linux).

    On Linux each worker dies with its parent (`_exit_with_parent`): a parent killed
    outright, SIGKILL included, would otherwise leave its workers at work, writing and
    holding what they inherited -- a run's lock among it -- for a result no process will
    collect (#594). The kernel signals a worker when the *thread* that forked it exits, so
    the pool forks every worker here, on the thread that makes it, whichever thread that is
    -- a caller's background thread runs a completion as the main thread does (#594
    review) -- rather than at its first submit, wherever that falls. That thread holds the
    pool until it closes (a ``with`` block, `owned_pools`), so it outlives the workers.

    With ``keep_freed``, each worker keeps the memory it frees (`_keep_freed_memory`): up
    to `KEPT_FREE_BYTES` more a worker, which its pool's budget must count.
    """
    fork_ctx = multiprocessing.get_context("fork")
    if not sys.platform.startswith("linux"):
        return _SettlingPool(max_workers=n_workers, mp_context=fork_ctx)
    _prctl()
    pool = _SettlingPool(
        max_workers=n_workers, mp_context=fork_ctx,
        initializer=_start_worker, initargs=(os.getpid(), keep_freed),
    )
    try:
        _fit_workers_to_exit_pipe(pool)
        # The first submit forks them all (the fork start method); this one, on this thread.
        pool.submit(int).result()
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    return pool


#: What `_process_worker` puts on the result queue as a worker exits: its pid, pickled, and
#: the 4-byte length `SimpleQueue` frames it with. Sized for the largest pid Linux allows.
_EXIT_MESSAGE_BYTES = len(multiprocessing.reduction.ForkingPickler.dumps(2**31 - 1)) + 4
_F_GETPIPE_SZ = getattr(fcntl, "F_GETPIPE_SZ", 1032)


def _fit_workers_to_exit_pipe(pool: ProcessPoolExecutor) -> None:
    """Keep ``pool``'s worker count to what its result pipe holds of exit messages.

    As each worker exits it writes its pid to the result queue, and the parent's manager
    thread, joining the workers, no longer reads it. A pipe normally holds 64 KiB; past
    a user's ``pipe-user-pages-soft`` the kernel gives new ones one page, which 196
    workers' messages overfill: the 196th blocks in its write for good and the join never
    ends (27 Dec 2026, 224 workers, 35 minutes). Raising the pipe's size is refused for an
    unprivileged user in that state, so the count is cut instead, and a warning says so.
    Results in flight cannot take the room: the manager reads every result of submitted
    work before it joins. Read before the first submit, which forks the workers."""
    # Read directly: a Python that renames these raises here, and the tests see it, rather
    # than the hang coming back unseen.
    reader = pool._result_queue._reader  # type: ignore[attr-defined]
    # Linux appends a message to a page whole or starts a new one, so a page's tail goes
    # unused: the count is the whole messages a page holds, times the pages.
    pages = fcntl.fcntl(reader.fileno(), _F_GETPIPE_SZ) // mmap.PAGESIZE
    capacity = pages * (mmap.PAGESIZE // _EXIT_MESSAGE_BYTES)
    wanted = pool._max_workers  # type: ignore[attr-defined]
    if capacity < wanted:
        log.warning("The result pipe of this pool holds the exit messages of %d workers, not "
                    "the %d asked for (the kernel gives a user's new pipes one page past its "
                    "pipe-user-pages-soft): running %d", capacity, wanted, max(capacity, 1))
        pool._max_workers = max(capacity, 1)  # type: ignore[attr-defined]


class _SettlingPool(ProcessPoolExecutor):
    """A pool whose join of its workers Ctrl-C does not cut short (`interrupts_held`): it
    returns, however it was reached -- a ``with`` block left, a map's generator closed --
    only once every worker has finished the work it is at and exited (#594 review). A
    worker whose exit hung was ended by its own timer (`_bounded_exit`), and is named."""

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        if not wait:
            super().shutdown(wait=False, cancel_futures=cancel_futures)
            return
        workers = list((getattr(self, "_processes", None) or {}).values())
        with interrupts_held():
            super().shutdown(wait=True, cancel_futures=cancel_futures)
        _name_hung_exits(workers)


#: How long a worker's exit may take, from its first exit hook on, before the kernel ends it
#: (`_bounded_exit`). A worker exits in well under a second, freeing tens of GiB included;
#: one past this waits on something that will never come.
EXIT_GRACE_SECONDS = 60.0


def _bounded_exit() -> None:
    """A worker's first exit hook: SIGALRM, at its default action, `EXIT_GRACE_SECONDS` from
    now, so an exit that hangs ends rather than holding its pool's close, and the run, for
    good (28 Dec 2026: 1 h 56 min of a splice, on a worker's copy of a lock another thread
    of its parent held as it forked; `forked_exit`).

    It runs once the worker has left its work loop: every result it was given returned,
    its exit message sent, nothing left to run, no task and no queue lock held. What a
    timer ends is the interpreter's exit -- exit hooks, the flush of stdio -- which no
    process reads, unless a task left a thread of its own at work (`ordered_map` forbids
    it). The worker ends itself: no other process signals a pid that could have
    been reaped and reused, and no thread of the parent has to start or watch."""
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    signal.setitimer(signal.ITIMER_REAL, EXIT_GRACE_SECONDS)


def _arm_bounded_exit() -> None:
    """Register `_bounded_exit` as this worker's first exit hook, if it can be: after every
    hook the parent's imports made, so it runs first, as the threading module calls them
    newest first, before it joins the worker's threads. A worker forked after its parent's
    main thread finished inherits a threading module that refuses new hooks (RuntimeError),
    and a Python without the private hook has none to register: the worker then works, and
    exits, without the timer, as it did before there was one."""
    register = getattr(threading, "_register_atexit", None)
    if register is None:
        return
    try:
        register(_bounded_exit)
    except RuntimeError:
        pass


def _name_hung_exits(workers: Iterable[Any]) -> None:
    """A warning for each of a closed pool's ``workers`` its exit timer ended."""
    for worker in workers:
        if worker.exitcode == -signal.SIGALRM:
            log.warning(
                "Worker %d of this pool returned all its work but did not exit within %.0f "
                "s: its exit timer ended it, and any thread a task of it left running. A "
                "forked child's exit waiting on a lock another thread of its parent held as "
                "it forked is the known cause (opengwasdb.forked_exit)", worker.pid,
                EXIT_GRACE_SECONDS)


#: Whether this process's main thread holds Ctrl-C back now (`interrupts_held`).
_holding = False


@contextmanager
def interrupts_held() -> Iterator[None]:
    """Hold Ctrl-C back for the scope: SIGINT received in it is raised as the scope exits,
    once, through the handler the caller had, which is put back -- a KeyboardInterrupt, or
    whatever a handler of the caller's own does. For what must finish once begun: a pool's
    join of its workers, whose writes a run's hand-back of its staged release must not race
    (#594 review). Each interrupt held is logged, and a process can still be stopped at once
    by SIGTERM or SIGKILL, which takes its workers with it.

    Only the main thread receives SIGINT, so elsewhere the scope changes nothing -- a
    caller's thread is never interrupted -- and nor where SIGINT is ignored or left to the
    system; nested in another, a scope leaves the holding to the outermost."""
    global _holding
    previous = signal.getsignal(signal.SIGINT)
    if _holding or not callable(previous) or (
            threading.current_thread() is not threading.main_thread()):
        yield
        return
    held: list[int] = []

    def hold(signum: int, frame: Any) -> None:
        held.append(signum)
        log.warning("Interrupted: held back until this run's workers finish the work they "
                    "are at and exit, so none writes to what it lets go of. To stop at once, "
                    "kill the process (SIGTERM): its workers go with it, and a checkpointed "
                    "run resumes")

    signal.signal(signal.SIGINT, hold)
    _holding = True
    try:
        yield
    finally:
        _holding = False
        signal.signal(signal.SIGINT, previous)
        if held:
            signal.raise_signal(signal.SIGINT)


#: `prctl(2)`'s option that signals a process when the thread that forked it exits.
_PR_SET_PDEATHSIG = 1


@cache
def _prctl() -> Any:
    """libc's ``prctl``, looked up in the parent: a forked worker never walks the dynamic
    loader (`single_threaded_fork_pool` says why)."""
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong,
                      ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    return prctl


def _start_worker(parent: int, keep_freed: bool) -> None:
    """A forked worker's first acts: die with ``parent`` (`_exit_with_parent`), bound its
    exit (`_bounded_exit`), and, with ``keep_freed``, keep the memory it frees
    (`_keep_freed_memory`)."""
    _exit_with_parent(parent)
    _arm_bounded_exit()
    if keep_freed:
        _keep_freed_memory()


#: glibc's `mallopt` parameters (malloc.h).
_M_TRIM_THRESHOLD, _M_TOP_PAD, _M_MMAP_MAX = -1, -2, -4
#: The free heap a worker keeps before trimming, and grows by.
_KEPT_TRIM, _KEPT_PAD = 2 * 1024**3, 1024**3
#: What a `keep_freed` worker holds beyond its own peak, at most, besides fragmentation: its
#: trim threshold and its top pad. OGS-00011's LD blocks measured 2.2 GiB a worker (a fit's
#: fixed part, 0.55 -> 2.75 GiB) and 2.9 GiB at most.
KEPT_FREE_BYTES = _KEPT_TRIM + _KEPT_PAD


def _keep_freed_memory() -> None:
    """Have this worker's glibc keep the memory numpy frees, for its next array, rather
    than hand it to the kernel (#599 round 3): no allocation by `mmap`, the heap trimmed
    only past 2 GiB free, grown 1 GiB at a time. A worker allocates and frees arrays over
    and over; returned each time, each came back as fresh pages the kernel had to zero,
    and on a loaded host with no free memory, reclaim first: at 48 LD-block workers a
    quarter of their CPU, and 92% of the band write's 14 (30,000 page faults a second).
    Set in each worker, after the fork, never in the parent, whose held memory would then
    outlive what it holds. A process without glibc keeps its defaults.

    The cost is memory (`KEPT_FREE_BYTES` a worker), so a pool opts in (`fork_pool`'s
    ``keep_freed``) where its budget counts it and the time saved pays for the workers it
    loses: the band write. The LD blocks keep the defaults: kept, 24 of them ran 18%
    faster, but each held 2.2 GiB more, which costs a memory-capped pool 28% of its
    workers."""
    try:
        libc = ctypes.CDLL("libc.so.6")
    except OSError:
        return
    for parameter, value in ((_M_MMAP_MAX, 0), (_M_TRIM_THRESHOLD, _KEPT_TRIM),
                             (_M_TOP_PAD, _KEPT_PAD)):
        if libc.mallopt(parameter, value) != 1:
            log.warning("mallopt(%d, %d) refused: this worker's malloc keeps its defaults",
                        parameter, value)


def _exit_with_parent(parent: int) -> None:
    """A forked worker's first act: SIGKILL when ``parent`` dies, then -- the race the
    signal leaves, a parent dead before it was asked for -- SIGKILL now if its parent is
    no longer ``parent``. A worker killed so writes nothing more; what it was writing is
    what a kill of the whole run leaves, which a resume discards and writes again."""
    if _prctl()(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, f"prctl(PR_SET_PDEATHSIG) failed: {os.strerror(errno)}")
    if os.getppid() != parent:
        os.kill(os.getpid(), signal.SIGKILL)


#: The scopes of `single_threaded_blas` open in this process, and the limit the outermost set.
_blas_lock = threading.Lock()
_blas_scopes = 0
_blas_limit: Any = None


def _new_blas_lock() -> None:
    """In a forked child: a lock of its own, as the copy of one another thread of its parent
    held as it forked would stay held. Its count it keeps: forked inside a scope, the child
    is capped, and must never walk the loader."""
    global _blas_lock
    _blas_lock = threading.Lock()


os.register_at_fork(after_in_child=_new_blas_lock)


@contextmanager
def single_threaded_blas() -> Iterator[None]:
    """Cap BLAS and OpenMP in the current process, restoring its limits as the outermost
    scope exits, whichever thread that is on.

    Set this in the parent before forking, never inside a forked worker: the
    library discovery walks the dynamic loader (see `single_threaded_fork_pool`).
    A serial block profiler uses the same cap to measure what a worker runs.

    Only the outermost scope walks the loader. A scope opened inside it, on any thread, is
    already capped and walks nothing: a walk while another thread forks would hand the
    child the loader's lock held. So a process whose threads may fork holds one scope
    from before the first of them starts until the last has ended (`splice_proof._Walks`).
    """
    global _blas_scopes, _blas_limit
    with _blas_lock:
        if _blas_scopes == 0:
            _blas_limit = threadpool_limits(limits=1)
        _blas_scopes += 1
    try:
        yield
    finally:
        with _blas_lock:
            _blas_scopes -= 1
            if _blas_scopes == 0:
                _blas_limit.restore_original_limits()
                _blas_limit = None


@contextmanager
def single_threaded_fork_pool(n_workers: int) -> Iterator[ProcessPoolExecutor]:
    """A fork pool whose workers run BLAS and OpenMP on one thread each.

    Without the cap, ``n_workers`` processes each start a thread per core in
    numpy's linear algebra and sklearn: about a thousand threads on 256 cores.
    The cap is set here, in the parent, for as long as the pool is open, and
    every worker inherits it when it forks -- `fork_pool` forks them all as the
    pool is made, inside the cap. A worker never sets it itself: threadpoolctl
    finds the libraries by walking the dynamic loader's list of loaded objects
    (``dl_iterate_phdr``, through a ctypes callback), and a forked worker's
    copy of that state is whatever the parent's other threads left it. From a
    parent holding OpenBLAS's threads that had already used threadpoolctl, the
    walk aborted or segfaulted a worker in 3 of 5 pools (13 Nov 2026), the
    abort #321's full test run had seen; forked while another thread of the
    parent was inside the loader, every worker waited on the loader's lock for
    good. In the parent the walk is safe. Its own linear algebra runs on one
    thread while the pool is open, which costs nothing: it waits on the workers.
    """
    with single_threaded_blas(), fork_pool(n_workers) as pool:
        yield pool


@contextmanager
def _shared_pool(
    value: Any, n_workers: int, *, keep_freed: bool = False,
) -> Iterator[ProcessPoolExecutor]:
    """A `fork_pool` (``keep_freed`` its) whose workers inherit ``value``; a share in a
    worker is refused.

    A worker that opened its own pool would hand that pool's children a value
    whose owner is still open, so its share is refused rather than guessed at. In
    the parent the value is held only while the pool forks, under a lock, and goes
    once its workers have it, whether or not that succeeded: another thread may
    share its own beside an open pool (#599 round 7: the splice proof's answer
    walks beside its cell proof's banded passes), never with these workers.
    """
    global _shared, _shared_by
    if _shared_by is not None and _shared_by != os.getpid():
        raise RuntimeError("a shared value is already with an open pool")
    with _share_lock:
        _shared, _shared_by = value, os.getpid()
        try:
            pool = fork_pool(n_workers, keep_freed=keep_freed)
            with _settled_if_raised(pool):
                pool.submit(int).result()  # forked here, wherever `fork_pool` forks
        finally:
            _shared, _shared_by = None, None
    with pool:
        yield pool


@contextmanager
def _settled_if_raised(pool: ProcessPoolExecutor) -> Iterator[None]:
    try:
        yield
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise


#: Per thread, the maps each enclosing `owned_pools` scope owns, innermost last.
_owners = threading.local()
_Owned = weakref.WeakSet[Generator[Any, None, None]]


@contextmanager
def owned_pools() -> Iterator[None]:
    """Own every `ordered_map` and `fork_each` begun on this thread inside the scope: as it
    exits, however it exits, each one still open is closed -- its unstarted work cancelled,
    the work its workers are at finished, the workers joined -- so no worker of it outlives
    the scope (#594). A map its consumer finished or dropped is already closed; one a
    consumer abandoned by raising, held open by the traceback, is closed here, before the
    exception leaves the scope, and Ctrl-C as it is does not cut that short
    (`interrupts_held`). Maps on other threads, and pools used through `fork_pool`
    in a ``with`` block, which settles them itself, are not the scope's."""
    held: _Owned = weakref.WeakSet()
    stack = _owner_stack()
    stack.append(held)
    try:
        yield
    finally:
        # Held through every close: Ctrl-C between one map's pool and the next is no gap.
        with interrupts_held():
            # This scope, by identity: sets of maps compare by what they hold.
            del stack[next(i for i in reversed(range(len(stack))) if stack[i] is held)]
            _close_all(list(held))


def _owner_stack() -> list[_Owned]:
    stack: list[_Owned] | None = getattr(_owners, "stack", None)
    if stack is None:
        stack = _owners.stack = []
    return stack


def _owned(gen: Generator[R, None, None]) -> Generator[R, None, None]:
    """``gen``, a map's generator, owned by this thread's innermost `owned_pools`, if any."""
    stack = _owner_stack()
    if stack:
        stack[-1].add(gen)
    return gen


def _close_all(maps: list[Generator[Any, None, None]]) -> None:
    """Close every one of ``maps``, each pool settled, raising the first failure after all
    were tried: one that cannot settle never leaves another's workers running."""
    failure: BaseException | None = None
    for gen in maps:
        try:
            gen.close()
        except BaseException as exc:  # noqa: BLE001 - re-raised below, once all are closed
            failure = failure or exc
    if failure is not None:
        raise failure


@overload
def ordered_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    n_workers: int,
) -> Generator[R, None, None]: ...


@overload
def ordered_map(
    fn: Callable[[S, T], R],
    items: Iterable[T],
    n_workers: int,
    *,
    shared: S,
    keep_freed: bool = False,
) -> Generator[R, None, None]: ...


def ordered_map(
    fn: Callable[..., R],
    items: Iterable[T],
    n_workers: int,
    *,
    shared: Any = _NO_SHARED,
    keep_freed: bool = False,
) -> Generator[R, None, None]:
    """Yield ``fn(item)`` for each item, in input order.

    With ``shared``, each call is ``fn(shared, item)`` instead, and the value
    reaches the forked workers by inheritance exactly as ``fork_each``'s does
    (issue #395): a reference panel or frequency table is not pickled once per
    item. Not re-entrant in that form -- a second shared call while one has a
    pool open is refused, as it is for ``fork_each``.

    At most `RESULTS_HELD_PER_WORKER` items a worker are submitted but not yet
    yielded, which bounds the results the parent holds. An exception raised by
    ``fn`` propagates from the iteration at that item's position; remaining
    submitted work is cancelled. Inside `owned_pools`, the scope owns the map.
    ``keep_freed``: `fork_pool`'s.

    ``fn`` must not return while a thread it started is still at work, writing above all:
    once a worker has returned all its work it exits, and an exit not done within
    `EXIT_GRACE_SECONDS` is ended, with whatever such a thread was doing.
    """
    return _owned(_ordered_map(fn, items, n_workers, shared, keep_freed))


def _ordered_map(
    fn: Callable[..., R], items: Iterable[T], n_workers: int, shared: Any,
    keep_freed: bool = False,
) -> Generator[R, None, None]:
    if n_workers <= 1:
        if shared is _NO_SHARED:
            for item in items:
                yield fn(item)
        else:
            for item in items:
                yield fn(shared, item)
        return
    limit = RESULTS_HELD_PER_WORKER * n_workers
    if shared is _NO_SHARED:
        with fork_pool(n_workers, keep_freed=keep_freed) as pool:
            yield from _in_input_order(partial(pool.submit, _crossing, fn), items, limit)
        return
    with _shared_pool(shared, n_workers, keep_freed=keep_freed) as pool:

        def _submit(item: T) -> Future[R]:
            return pool.submit(_call_shared, fn, item)

        yield from _in_input_order(_submit, items, limit)


def _in_input_order(
    submit: Callable[[T], Future[R]], items: Iterable[T], limit: int
) -> Iterator[R]:
    """Submit ``items`` through ``submit``, yielding results in submission order.

    At most ``limit`` results are held at once, and an exception propagates at
    its own item's position; whatever is still submitted is then cancelled.
    """
    pending: deque[Future[R]] = deque()
    try:
        for item in items:
            pending.append(submit(item))
            if len(pending) >= limit:
                yield _result(pending.popleft())
        while pending:
            yield _result(pending.popleft())
    finally:
        for future in pending:
            future.cancel()


def fork_each(
    fn: Callable[[S, T], R], shared: S, items: Iterable[T], n_workers: int
) -> Generator[R, None, None]:
    """Yield ``fn(shared, item)`` for each item, in completion order.

    Every item is submitted at once, so this suits a modest number of large
    tasks -- one per Analysis -- whose results are small. ``shared`` reaches
    each call without pickling: a forked worker inherits it, numpy arrays and
    all. With ``n_workers <= 1`` the calls run here, in input order. Not
    re-entrant: a second shared call while one has a pool open is refused. Inside
    `owned_pools`, the scope owns the map.
    """
    return _owned(_fork_each(fn, shared, items, n_workers))


def _fork_each(
    fn: Callable[[S, T], R], shared: S, items: Iterable[T], n_workers: int
) -> Generator[R, None, None]:
    if n_workers <= 1:
        for item in items:
            yield fn(shared, item)
        return
    with _shared_pool(shared, n_workers) as pool:
        futures = [pool.submit(_call_shared, fn, item) for item in items]
        for future in as_completed(futures):
            yield _result(future)


def _call_shared(fn: Callable[[Any, T], R], item: T) -> R:
    """Run ``fn`` in a worker against the value its parent shared before forking."""
    return _crossing(fn, _shared, item)


def _crossing(fn: Callable[..., R], *args: Any) -> R:
    """``fn(*args)`` in a worker, an exception it raises made to reach the parent whole
    (`Crossing`)."""
    try:
        return fn(*args)
    except Exception as error:
        raise Crossing.of(error) from None


def _result(future: Future[R]) -> R:
    """``future``'s result; a worker's exception as the worker raised it (`Crossing`)."""
    try:
        return future.result()
    except Crossing as crossing:
        raise crossing.restored() from crossing.__cause__


class Crossing(Exception):
    """A worker's exception on its way to the parent: its type, `args` and attributes.

    A pool pickles a worker's exception as its type and `args`, and the parent calls the
    type with them; one built from arguments its `args` do not hold (ogquery's
    `InvalidAssociations`, which names the variant and Analysis) then fails to unpickle,
    which breaks the pool (`BrokenProcessPool`) and loses the error (#599 review 2). The
    parent rebuilds the same exception from this, its ``__init__`` not called, so it
    reads as it would have inline. One that survives pickling crosses as it is."""

    def __init__(self, kind: type[BaseException], args: tuple[Any, ...],
                 state: dict[str, Any]) -> None:
        super().__init__(kind, args, state)
        self.kind, self.held, self.state = kind, args, state

    @classmethod
    def of(cls, error: Exception) -> Exception:
        """``error`` itself where it survives a pickle round trip; else its carrier, with
        its attributes where they pickle; else a `RuntimeError` naming it."""
        if _round_trips(error):
            return error
        for state in (dict(vars(error)), {}):
            carrier = cls(type(error), error.args, state)
            if _round_trips(carrier):
                return carrier
        return RuntimeError(f"{type(error).__qualname__}: {error}")

    def restored(self) -> BaseException:
        error = self.kind.__new__(self.kind)
        error.args = self.held
        vars(error).update(self.state)
        return error


def carried(value: Any) -> Any:
    """``value`` ready to leave a worker as a result: an exception as its `Crossing`,
    anything else as it is. A refusal answer, compared by its type and message, is one."""
    return Crossing.of(value) if isinstance(value, Exception) else value


def uncarried(value: Any) -> Any:
    """``value`` as it was before `carried`."""
    return value.restored() if isinstance(value, Crossing) else value


def _round_trips(error: BaseException) -> bool:
    """Whether ``error`` pickles and unpickles as the same type and message."""
    try:
        crossed = pickle.loads(pickle.dumps(error))
    except Exception:  # noqa: BLE001 - any failure to rebuild is the one guarded
        return False
    return type(crossed) is type(error) and str(crossed) == str(error)
