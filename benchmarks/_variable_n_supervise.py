"""Each Store's evaluation of the #595 calibration in a process of its own, under a limit
its parent enforces (protocol §10: "3 h per Store, then abort with a partial record, never
a truncated result").

A limit checked between calls cannot stop a call already under way: a fit, an eigensystem
load or the bootstrap runs on past it. So the Store runs in a child (`run_supervised`),
its verification, fits and summary included, and the parent waits for its result no
longer than the limit. At the limit, or on any failure, the parent kills the child's whole
process group, so nothing the Store started outlives it, and raises: `RunLimit`, or the
child's own exception with its traceback as a note, or `StoreFailed` for a child that ended
without a result. The child is spawned, never forked: a fork would copy the parent's
threads' locks (zarr's event loop, Blosc's pool) mid-use. Standard library only, so a child
imports no more than its job needs.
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
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    child = context.Process(target=_child, args=(send, os.getpid(), job, args),
                            name=f"#595 store {label}")
    child.start()
    send.close()
    try:
        if not receive.poll(max(0.0, seconds)):
            raise RunLimit(f"{label}: still running at its limit of {seconds:g} s (protocol "
                           "§10); stopped there, its result not written")
        try:
            message = receive.recv()
        except EOFError:
            child.join()
            raise StoreFailed(f"{label}: its process ended with exit code {child.exitcode} "
                              "and no result") from None
    finally:
        receive.close()
        _stop(child)
    if message[0] == "error":
        _, error, trace = message
        error.add_note(f"raised in the process of Store {label}:\n{trace}")
        raise error
    return message[1]


def _stop(child: BaseProcess) -> None:
    """``child`` and every process in its group killed, then reaped. The group is killed
    before the child is reaped, so its id cannot have been reused; a child that has not
    yet made its group is killed alone."""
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
