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
"""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import signal
import sys
import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import cache, partial
from typing import Any, TypeVar, overload

from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

T = TypeVar("T")
R = TypeVar("R")
S = TypeVar("S")

# The value a shared call hands its workers. Set in the parent before the pool
# forks and cleared when it closes, so a worker reads what the parent held.
_shared: Any = None
_sharing = False

#: Marks a call that carries no shared value, so that one which is deliberately
#: ``None`` is still shared rather than silently dropped.
_NO_SHARED: Any = object()

#: The results an ordered pool's parent holds for each worker at most: what it
#: has submitted and not yet taken back. Two keep every worker busy while the
#: parent waits on the result ahead of them. One window for every pool, so the
#: memory a pool is sized against (`encoding.memory.pool_workers`) counts what
#: the parent really holds.
RESULTS_HELD_PER_WORKER = 2


def fork_pool(n_workers: int) -> ProcessPoolExecutor:
    """A ``ProcessPoolExecutor`` pinned to the fork start method.

    Its workers inherit the parent's read-only state, numpy lookup arrays among
    them, without re-pickling it per task. Only correct on platforms with fork
    (Linux).

    On Linux each worker dies with its parent (`_exit_with_parent`): a parent killed
    outright, SIGKILL included, would otherwise leave its workers at work, writing and
    holding what they inherited -- a run's lock among it -- for a result no process will
    collect (#594). The signal is the forking *thread*'s, so it is asked for only where
    the pool is made on the main thread, which also submits to it: the fork start method
    launches every worker at the first submit.
    """
    fork_ctx = multiprocessing.get_context("fork")
    if _dies_with_parent():
        return ProcessPoolExecutor(
            max_workers=n_workers, mp_context=fork_ctx,
            initializer=_exit_with_parent, initargs=(os.getpid(),),
        )
    return ProcessPoolExecutor(max_workers=n_workers, mp_context=fork_ctx)


#: `prctl(2)`'s option that signals a process when the thread that forked it exits.
_PR_SET_PDEATHSIG = 1


def _dies_with_parent() -> bool:
    """Whether this pool's workers can be bound to its parent's life: Linux, a pool made
    on the main thread, and ``prctl`` found, here in the parent (`_prctl`)."""
    if not sys.platform.startswith("linux"):
        return False
    if threading.current_thread() is not threading.main_thread():
        return False
    _prctl()
    return True


@cache
def _prctl() -> Any:
    """libc's ``prctl``, looked up in the parent: a forked worker never walks the dynamic
    loader (`single_threaded_fork_pool` says why)."""
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong,
                      ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    return prctl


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


@contextmanager
def single_threaded_blas() -> Iterator[None]:
    """Cap BLAS and OpenMP in the current process, restoring its limits on exit.

    Set this in the parent before forking, never inside a forked worker: the
    library discovery walks the dynamic loader (see `single_threaded_fork_pool`).
    A serial block profiler uses the same cap to measure what a worker runs.
    """
    with threadpool_limits(limits=1):
        yield


@contextmanager
def single_threaded_fork_pool(n_workers: int) -> Iterator[ProcessPoolExecutor]:
    """A fork pool whose workers run BLAS and OpenMP on one thread each.

    Without the cap, ``n_workers`` processes each start a thread per core in
    numpy's linear algebra and sklearn: about a thousand threads on 256 cores.
    The cap is set here, in the parent, for as long as the pool is open, and
    every worker inherits it when it forks -- the fork start method launches
    them all at the first submit. A worker never sets it itself: threadpoolctl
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
def _sharing_value(value: Any) -> Iterator[None]:
    """Hold ``value`` for the workers about to fork; refuse a nested share.

    A worker that opened its own pool would hand that pool's children a value
    whose owner is still open, so the second share is refused rather than
    guessed at. The value goes when the pool closes, whether or not the work
    succeeded.
    """
    global _shared, _sharing
    if _sharing:
        raise RuntimeError("a shared value is already with an open pool")
    _shared, _sharing = value, True
    try:
        yield
    finally:
        _shared, _sharing = None, False


@overload
def ordered_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    n_workers: int,
) -> Iterator[R]: ...


@overload
def ordered_map(
    fn: Callable[[S, T], R],
    items: Iterable[T],
    n_workers: int,
    *,
    shared: S,
) -> Iterator[R]: ...


def ordered_map(
    fn: Callable[..., R],
    items: Iterable[T],
    n_workers: int,
    *,
    shared: Any = _NO_SHARED,
) -> Iterator[R]:
    """Yield ``fn(item)`` for each item, in input order.

    With ``shared``, each call is ``fn(shared, item)`` instead, and the value
    reaches the forked workers by inheritance exactly as ``fork_each``'s does
    (issue #395): a reference panel or frequency table is not pickled once per
    item. Not re-entrant in that form -- a second shared call while one has a
    pool open is refused, as it is for ``fork_each``.

    At most `RESULTS_HELD_PER_WORKER` items a worker are submitted but not yet
    yielded, which bounds the results the parent holds. An exception raised by
    ``fn`` propagates from the iteration at that item's position; remaining
    submitted work is cancelled.
    """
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
        with fork_pool(n_workers) as pool:
            yield from _in_input_order(partial(pool.submit, fn), items, limit)
        return
    with _sharing_value(shared), fork_pool(n_workers) as pool:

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
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()


def fork_each(
    fn: Callable[[S, T], R], shared: S, items: Iterable[T], n_workers: int
) -> Iterator[R]:
    """Yield ``fn(shared, item)`` for each item, in completion order.

    Every item is submitted at once, so this suits a modest number of large
    tasks -- one per Analysis -- whose results are small. ``shared`` reaches
    each call without pickling: a forked worker inherits it, numpy arrays and
    all. With ``n_workers <= 1`` the calls run here, in input order. Not
    re-entrant: a second shared call while one has a pool open is refused.
    """
    if n_workers <= 1:
        for item in items:
            yield fn(shared, item)
        return
    with _sharing_value(shared), fork_pool(n_workers) as pool:
        futures = [pool.submit(_call_shared, fn, item) for item in items]
        for future in as_completed(futures):
            yield future.result()


def _call_shared(fn: Callable[[Any, T], R], item: T) -> R:
    """Run ``fn`` in a worker against the value its parent shared before forking."""
    return fn(_shared, item)
