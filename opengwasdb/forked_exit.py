"""A forked child's exit, kept clear of its parent's process pools.

As any Python process ends, `concurrent.futures.process` wakes every ProcessPoolExecutor
it registered (``_threads_wakeups``), each wakeup under a lock of its own. A forked child
inherits that table with the rest of the parent's memory, so it wakes pools it does not
own. And a child forked while another thread of the parent was inside one of those pools'
``submit`` or ``shutdown``, holding a wakeup's lock, has a copy of that lock no thread
will ever release. It waits on it for good as it exits: finished, its results delivered,
never joined, its pool's join with it. OGS-00011's splice rehearsal stood still 1 h 56 min
on one such worker of an answer walk (28 Dec 2026), forked by ogquery's ``pooled`` while
the proof's main thread submitted to a fork pool of its own.

The thread pool's table has the same shape, and the standard library empties it in each
child (``concurrent.futures.thread``); the process pool's it leaves, in 3.12. `install`
empties it in each child too, for every fork made in this process: the engine's pools,
ogquery's, anyone's. Nothing in the child loses by it. The pools in the table are the
parent's: their manager threads stayed in the parent, so the child had nothing to wake
and nothing to join, and a pool the child makes for itself registers after the fork.

It is installed as the package is imported (`opengwasdb/__init__.py`), before any process
of the engine can fork. ogquery, which forks ``pooled`` without the engine, needs its own.
"""

from __future__ import annotations

import os
import sys

_installed = False


def _forget_the_parents_pools() -> None:
    """In a forked child: the parent's process pools, no longer woken as it exits."""
    # Unimported, the parent made no process pool; a Python without the table has none to
    # empty.
    table = getattr(sys.modules.get("concurrent.futures.process"), "_threads_wakeups", None)
    if table is not None:
        table.clear()


def install() -> None:
    """Empty the process-pool exit table in every child this process forks; once a process,
    and a child inherits it."""
    global _installed
    if not _installed and hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_forget_the_parents_pools)
        _installed = True
