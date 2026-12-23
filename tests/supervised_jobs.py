"""Stand-ins for one Store's evaluation, run by the #595 harness's supervisor in a process
of its own (`benchmarks._variable_n_supervise`). Standard library only, so a spawned child
imports nothing heavy: each behaves as its entry says. `at_tree_revision` alone imports
the harness, to run its real job."""

from __future__ import annotations

import os
import select
import subprocess
import threading
from collections.abc import Callable
from multiprocessing import connection
from pathlib import Path
from typing import Any


def evaluate_as_labelled(entry: dict[str, Any]) -> dict[str, Any]:
    """``entry``'s Store evaluated: by default its label as its verdict, at once. With
    ``fifo``, it first starts a process of its own (a 60 s sleep) whose stdout is that FIFO,
    so a reader sees end of file only once that process has gone, and records its pid at
    ``pidfile``; with ``hang``, it then blocks in one call, as an in-flight fit or
    bootstrap does at the limit, that returns only after ``hang`` seconds, an escape
    independent of the supervisor under test; with ``raise``, it raises a ValueError of
    that message; with ``exit``, its process ends there with that code, no result sent;
    with ``stall``, a FIFO, its result is 900 rows (a summary's size, larger than a pipe
    frame's single write) and its transfer pauses once the frame's header is sent, writing
    ``marker``, until a byte is written to that FIFO: a Store that starts sending its
    summary just before its limit. The pause has its own escape, independent of the
    supervisor under test: ``release_after`` seconds after it begins, the Store writes that
    byte itself, so a supervisor that waits through the pause ends with the whole result
    there and a test of it fails, never hangs."""
    if "fifo" in entry:
        with open(entry["fifo"], "wb") as out:
            helper = subprocess.Popen(["sleep", "60"], stdout=out)
        Path(entry["pidfile"]).write_text(str(helper.pid))
    if "hang" in entry:
        read_end, _ = os.pipe()
        # Nothing writes it: the call is under way until killed, or its escape ends it.
        select.select([read_end], [], [], float(entry["hang"]))
    if "raise" in entry:
        raise ValueError(entry["raise"])
    if "exit" in entry:
        os._exit(entry["exit"])
    if "stall" in entry:
        writes = "_send"  # the private method a frame's header and payload each go through
        real = getattr(connection.Connection, writes)

        def escape() -> None:
            try:  # never blocks: the paused read below holds the FIFO open, or has gone
                gate = os.open(entry["stall"], os.O_WRONLY | os.O_NONBLOCK)
            except OSError:
                return
            try:
                os.write(gate, b"x")
            finally:
                os.close(gate)

        def paused(self: connection.Connection, buf: bytes, *args: Any) -> None:
            real(self, buf, *args)
            setattr(connection.Connection, writes, real)
            Path(entry["marker"]).write_text("header sent")
            watchdog = threading.Timer(float(entry["release_after"]), escape)
            watchdog.daemon = True
            watchdog.start()
            with open(entry["stall"], "rb") as gate:  # the header is sent, its payload not
                gate.read(1)  # until the test writes the FIFO, or the escape does
            watchdog.cancel()

        setattr(connection.Connection, writes, paused)
        return {"verdict": entry["label"], "rows": [f"{k:0100d}" for k in range(900)]}
    return {"verdict": entry["label"]}


def at_tree_revision(tree: str, job: Callable[[dict[str, Any]], Any],
                     entry: dict[str, Any]) -> Any:
    """``job(entry)`` in a Store's spawned process, whose engine revision is read from the
    file ``tree`` as the parent's is in the test: a stand-in checkout, so a test can change
    it between the parent's check and the child's start. The one job here that imports the
    harness, as the real one does."""
    from benchmarks import benchmark_completion_calibration_variable_n as driver

    def revision() -> str:
        return Path(tree).read_text()

    vars(driver)["engine_revision"] = revision  # this process's module, as the parent's
    return job(entry)


#: The real functions `split_across_workers` stands in front of, set by a test before it
#: patches them in; forked workers inherit them.
REAL: dict[str, Callable[..., Any]] = {}


def split_across_workers(directory: str, name: str, *args: Any) -> Any:
    """``REAL[name](*args)``, once this process's pid is recorded in ``directory`` and a
    second process has recorded its own (or 30 s have passed): a barrier that makes a
    two-worker pass give its items to both workers, so a test of the split never passes
    on one process taking them all."""
    Path(directory, str(os.getpid())).touch()
    for _ in range(300):
        if len(list(Path(directory).iterdir())) >= 2:
            break
        select.select([], [], [], 0.1)
    return REAL[name](*args)


def record_pid(directory: str, name: str, *args: Any) -> Any:
    """``REAL[name](*args)``, this process's pid recorded in ``directory`` first: which
    processes a pass ran its items in."""
    Path(directory, str(os.getpid())).touch()
    return REAL[name](*args)
