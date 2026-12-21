"""Each Store's evaluation of the #595 calibration in a process of its own, under a limit its
parent enforces (protocol §10: "3 h per Store, then abort with a partial record, never a
truncated result").

A limit checked between calls cannot stop a call already under way: a fit, an eigensystem
load or the bootstrap runs on past it. So the Store runs in a child (`run_supervised`),
its verification, fits and summary included, and the parent waits for its result no longer
than the limit: one absolute deadline for the whole result, every byte of it received (a
reader thread takes it off the pipe and records when it had it all; the parent waits on
that thread and accepts only an outcome received by the deadline, however late it wakes),
so a result that starts arriving before the limit and pauses midway is stopped at it too.
At the limit, or on any failure, the parent kills the child's whole process group, so
nothing the Store started outlives it, and raises: `RunLimit`, or the child's own
exception with its traceback as a note, or `StoreFailed` for a child that ended without a
result. The child is spawned, never forked: a fork would copy the parent's threads' locks
(zarr's event loop, Blosc's pool) mid-use. Standard library only, so a child imports no
more than its job needs.
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import signal
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any


class RunLimit(RuntimeError):
    """A Store's evaluation reached its limit (`Protocol.store_hours`, protocol §10): it was
    stopped where it was, its result is not written, never a truncated one, and the run
    stops."""


class StoreFailed(RuntimeError):
    """A Store's process ended without a result, or with an error or result that could not
    be sent to its parent: named with what is known of it."""


def run_supervised(
    job: Callable[..., Any], args: tuple[Any, ...], seconds: float, *, label: str
) -> Any:
    """``job(*args)`` run in a spawned process of its own, its result returned, waited for no
    longer than ``seconds``. Past them the process and all it started are killed and
    `RunLimit` raised; an error in it is raised here as itself (or as `StoreFailed` where
    it cannot be sent), its traceback a note. ``job`` and ``args`` must pickle."""
    deadline = time.monotonic() + max(0.0, seconds)
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    child = context.Process(target=_child, args=(send, os.getpid(), job, args),
                            name=f"#595 store {label}")
    child.start()
    send.close()
    received: list[tuple[float, tuple[Any, ...]]] = []
    reader = threading.Thread(target=_receive, args=(receive, received), daemon=True,
                              name=f"#595 result of {label}")
    reader.start()
    try:
        _wait(reader, deadline)
        # Judged by when the reader had the whole outcome, never by when the parent woke:
        # a parent descheduled past its wait would otherwise accept a late result.
        if not received or received[0][0] > deadline:
            raise RunLimit(f"{label}: its result was not all received at its limit of "
                           f"{seconds:g} s (protocol §10); stopped there, not written")
    finally:
        _stop(child)
    message = received[0][1]
    if message[0] == "eof":
        raise StoreFailed(f"{label}: its process ended with exit code {child.exitcode} "
                          "and no result")
    if message[0] == "unreadable":
        raise StoreFailed(f"{label}: its result could not be read: {message[1]!r}"
                          ) from message[1]
    if message[0] == "error":
        _, error, trace = message
        error.add_note(f"raised in the process of Store {label}:\n{trace}")
        raise error
    return message[1]


def _wait(reader: threading.Thread, deadline: float) -> None:
    """Wait for ``reader`` no longer than the absolute monotonic ``deadline``."""
    reader.join(max(0.0, deadline - time.monotonic()))


def _receive(receive: Connection, received: list[tuple[float, tuple[Any, ...]]]) -> None:
    """The child's whole message read from ``receive`` into ``received`` (``("eof",)`` if
    it ended without one) with the monotonic time it was all received, in one append, the
    connection then closed: the parent waits on this, never on
    the pipe, so a transfer that pauses midway cannot outlast the limit. A message that
    cannot be read is kept as its error (``"unreadable"``). Once the child's
    group is killed the pipe has no writer, so this ends too."""
    with receive:
        try:
            message: tuple[Any, ...] = receive.recv()
        except EOFError:
            message = ("eof",)
        except Exception as exc:  # a result the parent cannot rebuild: named, not lost
            message = ("unreadable", exc)
        received.append((time.monotonic(), message))


def _stop(child: BaseProcess) -> None:
    """``child`` and every process in its group killed, then reaped. The group is killed
    before the child is reaped, so its id cannot have been reused: nothing before this
    reaps it (no join, ``exitcode`` or ``is_alive``). A child that has not yet made its
    group is killed alone."""
    assert child.pid is not None
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        child.kill()
    child.join()


def _child(send: Connection, parent: int, job: Callable[..., Any], args: tuple[Any, ...]
           ) -> None:
    """The Store's process: its own process group, killed whole if its parent goes, the
    job's result or error sent to the parent."""
    os.setpgid(0, 0)
    threading.Thread(target=_orphaned, args=(parent,), daemon=True).start()
    try:
        message: tuple[Any, ...] = ("ok", job(*args))
    except BaseException as exc:
        message = ("error", _portable(exc), traceback.format_exc())
    try:
        send.send(message)
    except Exception as exc:
        send.send(("error", StoreFailed(f"its result could not be sent: {exc!r}"),
                   traceback.format_exc()))
    send.close()


def _portable(exc: BaseException) -> BaseException:
    """``exc`` if it survives pickling, else a `StoreFailed` naming its type and message, so
    the parent never gets an error it cannot rebuild."""
    try:
        restored: BaseException = pickle.loads(pickle.dumps(exc))
    except Exception:
        return StoreFailed(f"{type(exc).__qualname__}: {exc}")
    return restored


def _orphaned(parent: int) -> None:
    """Kill this process group once ``parent`` has gone (a parent killed outright runs no
    cleanup), checked each second."""
    while os.getppid() == parent:
        time.sleep(1.0)
    os.killpg(0, signal.SIGKILL)
