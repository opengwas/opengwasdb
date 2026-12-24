"""The LD-block process pool Dense and Ragged completion share.

The LD blocks run on a plain process pool whose workers write their own
checkpoints (ADR 0023). The write after them runs its units -- a Dense row band,
a Ragged Analysis, a checkpoint to resolve -- on the ordered fork pool
(`ordered_map` with ``shared=``): each worker reads and computes its own unit,
the parent takes the results in unit order, so what the parent assembles from
them (side tables, counts, a CSR sequence) is the serial pass's whichever
worker finished first. A unit holds its cells in memory, so the write runs no
more workers than a quarter of the host's available memory holds beside the
parent (`encoding.memory.pool_workers`).
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, as_completed, wait
from typing import Any

from opengwasdb.build.ordered_pool import single_threaded_fork_pool
from opengwasdb.completion.checkpoint import PanelWorkerOutcomesUnknown
from opengwasdb.encoding import memory
from opengwasdb.encoding.timing import log_progress
from opengwasdb.model.ld_panel_files import (
    PanelInputChanged,
    PanelInputUnavailable,
    bound_panel_version,
)

log = logging.getLogger(__name__)


#: What an LD block's worker holds beside its fork, a cell of the block (its panel rows by
#: the Analyses it completes): its observed Z, SE and N read as `float64` rows, the
#: decode they came from, and its fills. Fitted to the peak RSS over the fork of 96 real
#: OGS-00011 blocks (6,000 to 35,000 rows by 3,317 Analyses, 48 workers, #599 round 3):
#: 71 bytes a cell, 84.5 at most; set at 100, with a fixed 256 MiB.
BLOCK_BYTES_PER_CELL = 100
BLOCK_FIXED_BYTES = 256 * 1024**2


def block_bytes(rows: int, n_analyses: int) -> int:
    """What one LD block's worker holds, beside its fork's floor, completing ``rows`` panel
    rows for ``n_analyses`` Analyses."""
    return BLOCK_FIXED_BYTES + BLOCK_BYTES_PER_CELL * int(rows) * int(n_analyses)


def run_block_tasks(
    pending: list[Any],
    n_workers: int,
    run_block: Any,
    *,
    noun: str = "blocks",
    every: int = 200,
    task_bytes: Callable[[Any], int] | None = None,
) -> None:
    """Run completion block tasks over a process pool, or serially when
    ``n_workers <= 1``, propagating worker errors and logging progress, with an
    ETA, every ``every`` tasks and on the last. Each task writes its own
    checkpoint; the parent keeps nothing per block (issue 044). Shared by the
    dense and ragged completion drivers, which differ only in what
    ``run_block`` does.

    With ``task_bytes`` (what a task's worker holds, `block_bytes`), the pool is capped by
    memory (#599 round 3): it forks as many of ``n_workers`` as the phase's budget holds at
    the median task, and runs a task only while every running task, and every worker's
    fork floor, fits the budget beside the parent; a task larger than the room runs alone.
    The largest tasks start first, so the longest block is not the last. Each task writes
    its own checkpoint, so the order changes nothing written.

    The ETA extrapolates the mean time per block so far; blocks differ in size,
    so it is a guide, not a promise."""
    total = len(pending)
    started = time.monotonic()
    label = f"LD {noun}"

    def progress(done: int) -> None:
        log_progress(log, label, done, total, started, every=every)

    sizes, pending = _largest_first(pending, task_bytes)
    room, n_workers = _block_room(n_workers, sizes, label)
    if n_workers <= 1:
        for i, task in enumerate(pending):
            run_block(task)
            progress(i + 1)
        return
    _run_in_pool(pending, sizes, room, n_workers, run_block, progress)


def _largest_first(
    pending: list[Any], task_bytes: Callable[[Any], int] | None
) -> tuple[list[int] | None, list[Any]]:
    """The tasks' sizes and the tasks, largest first; without ``task_bytes``, as given."""
    if task_bytes is None:
        return None, pending
    by_size = sorted(((int(task_bytes(task)), task) for task in pending),
                     key=lambda sized: -sized[0])
    return [size for size, _ in by_size], [task for _, task in by_size]


def _run_in_pool(
    pending: list[Any], sizes: list[int] | None, room: int | None, n_workers: int,
    run_block: Any, progress: Callable[[int], None],
) -> None:
    """The tasks on ``n_workers`` forked workers: all submitted at once when uncapped
    (``room`` None), else each while the running ones leave it room (`_submit_within`)."""
    # BLAS and OpenMP on one thread a worker, set before the workers fork
    # (`single_threaded_fork_pool` says why not in each worker): one block
    # a worker gives process-level parallelism that scales with n_workers.
    futures: list[Future[Any]] = []
    try:
        with single_threaded_fork_pool(n_workers) as pool:
            if room is None:
                futures.extend(pool.submit(run_block, task) for task in pending)
                for i, fut in enumerate(as_completed(futures)):
                    fut.result()  # propagate worker errors; result is on disk
                    progress(i + 1)
            else:
                _submit_within(pool, pending, sizes, room, n_workers, run_block, futures,
                               progress)
    except PanelInputChanged:
        raise
    except (Exception, KeyboardInterrupt):
        if bound_panel_version() is not None:
            _check_panel_worker_outcomes(futures)
        raise


def _block_room(
    n_workers: int, sizes: list[int] | None, label: str
) -> tuple[int | None, int]:
    """The bytes the running tasks may hold (None: uncapped) and the workers to fork: as
    many of ``n_workers`` as the budget beside the parent holds at the median task's size
    and a fork's floor each (`encoding.memory`), never more than there are tasks."""
    if sizes is None or n_workers <= 1 or not sizes:
        return None, n_workers if sizes is None else min(n_workers, max(len(sizes), 1))
    budget = memory.memory_budget_bytes(memory.available_memory_bytes())
    if budget is None:
        log.warning("%s: cannot read %s, so no memory budget; running on one worker",
                    label, memory.MEMINFO)
        return None, 1
    room = budget - memory.resident_bytes()
    median = sorted(sizes)[len(sizes) // 2]
    workers = max(1, min(n_workers, len(sizes),
                         max(room, 0) // (memory.FORK_FLOOR_BYTES + median)))
    log.info(
        "%s: %d of %d worker(s); a task holds %d to %d MiB (median %d) beside a %d MiB fork "
        "floor, run while they fit %d MiB beside the parent",
        label, workers, n_workers, sizes[-1] >> 20, sizes[0] >> 20, median >> 20,
        memory.FORK_FLOOR_BYTES >> 20, max(room, 0) >> 20,
    )
    return room - workers * memory.FORK_FLOOR_BYTES, workers


def _submit_within(
    pool: Any, pending: list[Any], sizes: list[int] | None, room: int,
    n_workers: int, run_block: Any, futures: list[Future[Any]],
    progress: Callable[[int], None],
) -> None:
    """Submit each task once the running ones leave it ``room`` and a worker, and take each
    result as it completes, propagating a worker's error."""
    running: dict[Future[Any], int] = {}
    held = done = 0

    def take(finished: set[Future[Any]]) -> None:
        nonlocal held, done
        for future in finished:
            future.result()  # propagate worker errors; result is on disk
            held -= running.pop(future)
            done += 1
            progress(done)

    for i, task in enumerate(pending):
        size = 0 if sizes is None else sizes[i]
        while running and (held + size > room or len(running) >= n_workers):
            take(wait(running, return_when=FIRST_COMPLETED).done)
        future = pool.submit(run_block, task)
        futures.append(future)
        running[future] = size
        held += size
    while running:
        take(wait(running, return_when=FIRST_COMPLETED).done)


def _check_panel_worker_outcomes(futures: list[Future[Any]]) -> None:
    """A restored panel cannot settle a replacement a worker saw during its read."""
    pending = False
    unavailable: PanelInputUnavailable | None = None
    for future in futures:
        if not future.done():
            pending = True
            continue
        if future.cancelled():
            continue
        error = future.exception()
        if isinstance(error, PanelInputChanged):
            raise error
        if isinstance(error, PanelInputUnavailable):
            unavailable = error
    if pending:
        # A Ctrl-C in the executor join may leave results in flight after the panel is restored.
        raise PanelWorkerOutcomesUnknown
    if unavailable is not None:
        raise unavailable
