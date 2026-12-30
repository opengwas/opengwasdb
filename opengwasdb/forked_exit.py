"""A forked child, kept clear of the locks its parent's other threads held as it forked:
its process pools' as the child exits, and its log streams' at any time.

**Process pools.** As any Python process ends, `concurrent.futures.process` wakes every
ProcessPoolExecutor it registered (``_threads_wakeups``), each wakeup under a lock of
its own. A forked child inherits that table with the rest of the parent's memory, so it
wakes pools it does not own. And a child forked while another thread of the parent was
inside one of those pools' ``submit`` or ``shutdown``, holding a wakeup's lock, has a
copy of that lock no thread will ever release. It waits on it for good as it exits:
finished, its results delivered, never joined, its pool's join with it. OGS-00011's
splice rehearsal stood still 1 h 56 min on one such worker of an answer walk (28 Dec
2026), forked by ogquery's ``pooled`` while the proof's main thread submitted to a fork
pool of its own.

The thread pool's table has the same shape, and the standard library empties it in each
child (``concurrent.futures.thread``); the process pool's it leaves, in 3.12. `install`
empties it in each child too, for every fork made in this process: the engine's pools,
ogquery's, anyone's. Nothing in the child loses by it. The pools in the table are the
parent's: their manager threads stayed in the parent, so the child had nothing to wake
and nothing to join, and a pool the child makes for itself registers after the fork.

**Log streams.** A buffered stream holds a lock of its own while it writes. A child forked
while another thread was writing a log line has a copy of stderr's lock no thread will
release, and waits on it for good at its first line, or at the flush of stderr every
multiprocessing child ends with. `logging` renews its handlers' locks in a child; the
stream's own is beneath them. Two answer walks stood still so (29-30 Dec 2026): one worker
of OGS-00015's rehearsal as it exited, 2 h 9 min, and one of a test's as it logged a
warning, its question never answered. So each child writes to the same file through a
stream of its own, and so does every log handler that wrote through the parent's. What the
parent had not yet flushed stays the parent's to write.

It is installed as the package is imported (`opengwasdb/__init__.py`), before any process
of the engine can fork. ogquery, which forks ``pooled`` without the engine, needs its own.
"""

from __future__ import annotations

import io
import logging
import os
import sys
from typing import Any

_installed = False

#: The parent's streams a child replaced (`_streams_of_its_own`), kept: a stream let go of
#: is closed, which takes the lock and closes the file.
_replaced: list[Any] = []


def _forget_the_parents_pools() -> None:
    """In a forked child: the parent's process pools, no longer woken as it exits."""
    # Unimported, the parent made no process pool; a Python without the table has none to
    # empty.
    table = getattr(sys.modules.get("concurrent.futures.process"), "_threads_wakeups", None)
    if table is not None:
        table.clear()


def _of_its_own(stream: Any) -> Any:
    """A stream writing where ``stream`` does, through a buffer, and so a lock, of its own;
    ``stream`` itself where it is not text over a buffered file, and holds no such lock."""
    buffer = getattr(stream, "buffer", None)
    if not isinstance(stream, io.TextIOWrapper) or not isinstance(buffer, io.BufferedWriter):
        return stream
    _replaced.append(stream)
    return io.TextIOWrapper(
        io.BufferedWriter(buffer.raw), encoding=stream.encoding, errors=stream.errors,
        line_buffering=stream.line_buffering, write_through=stream.write_through)


def _streams_of_its_own() -> None:
    """In a forked child: stdout, stderr and every log handler's stream, each through a
    buffer of the child's (`_of_its_own`), those that shared one still sharing one."""
    made: dict[int, Any] = {}

    def own(stream: Any) -> Any:
        if id(stream) not in made:
            made[id(stream)] = _of_its_own(stream)
        return made[id(stream)]

    sys.stdout, sys.stderr = own(sys.stdout), own(sys.stderr)
    # Every handler made, by weak reference; a Python without the list has none to renew.
    for held in getattr(logging, "_handlerList", ()):
        handler = held()
        if isinstance(handler, logging.StreamHandler) and "stream" in vars(handler):
            handler.stream = own(handler.stream)


def install() -> None:
    """Empty the process-pool exit table, and renew the output streams, in every child this
    process forks; once a process, and a child inherits it."""
    global _installed
    if not _installed and hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_forget_the_parents_pools)
        os.register_at_fork(after_in_child=_streams_of_its_own)
        _installed = True
