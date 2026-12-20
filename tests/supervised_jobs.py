"""Stand-ins for one Store's evaluation, run by the #595 harness's supervisor in a process
of its own (`benchmarks._variable_n_supervise`). Standard library only, so a spawned child
imports nothing heavy: each behaves as its entry says."""

from __future__ import annotations

import os
import subprocess
from multiprocessing import connection
from pathlib import Path
from typing import Any


def evaluate_as_labelled(entry: dict[str, Any]) -> dict[str, Any]:
    """``entry``'s Store evaluated: by default its label as its verdict, at once. With
    ``fifo``, it first starts a process of its own (a 60 s sleep) whose stdout is that FIFO,
    so a reader sees end of file only once that process has gone, and records its pid at
    ``pidfile``; with ``hang``, it then blocks in one call that never returns, as an
    in-flight fit or bootstrap does at the limit; with ``raise``, it raises a ValueError of
    that message; with ``exit``, its process ends there with that code, no result sent;
    with ``stall``, a FIFO, its result is 900 rows (a summary's size, larger than a pipe
    frame's single write) and its transfer pauses once the frame's header is sent, writing
    ``marker``, until a byte is written to that FIFO, if one ever is: a Store that starts
    sending its summary just before its limit."""
    if "fifo" in entry:
        with open(entry["fifo"], "wb") as out:
            helper = subprocess.Popen(["sleep", "60"], stdout=out)
        Path(entry["pidfile"]).write_text(str(helper.pid))
    if entry.get("hang"):
        read_end, _ = os.pipe()
        os.read(read_end, 1)  # nothing writes it: the call is under way until killed
    if "raise" in entry:
        raise ValueError(entry["raise"])
    if "exit" in entry:
        os._exit(entry["exit"])
    if "stall" in entry:
        writes = "_send"  # the private method a frame's header and payload each go through
        real = getattr(connection.Connection, writes)

        def paused(self: connection.Connection, buf: bytes, *args: Any) -> None:
            real(self, buf, *args)
            setattr(connection.Connection, writes, real)
            Path(entry["marker"]).write_text("header sent")
            with open(entry["stall"], "rb") as gate:  # the header is sent, its payload not
                gate.read(1)  # until the test writes the FIFO, if ever

        setattr(connection.Connection, writes, paused)
        return {"verdict": entry["label"], "rows": [f"{k:0100d}" for k in range(900)]}
    return {"verdict": entry["label"]}
