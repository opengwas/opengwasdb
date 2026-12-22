"""The LD blocks' pool, capped by memory (#599 round 3): a completion asks for every usable
CPU, and its blocks hold their cells while they fit, so the pool runs a block only while
every running block's measured footprint fits the phase's budget, the largest first."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from opengwasdb.completion import parallel
from opengwasdb.encoding import memory


def _task(directory: Path, name: str, size: int) -> dict[str, Any]:
    return {"directory": str(directory), "name": name, "size": size}


def _run(task: dict[str, Any]) -> None:
    """A block: recorded as it starts and ends, holding nothing, taking a moment."""
    directory = Path(task["directory"])
    with (directory / "log").open("a") as log:
        log.write(json.dumps(["start", task["name"], os.getpid(), time.monotonic()]) + "\n")
    time.sleep(0.3)
    with (directory / "log").open("a") as log:
        log.write(json.dumps(["end", task["name"], os.getpid(), time.monotonic()]) + "\n")


def test_the_block_pool_runs_blocks_while_they_fit_the_budget_largest_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gib = 1024**3
    # A 40 GiB budget (a quarter of 160 available), the parent holding 4: 36 GiB of room,
    # four workers' fork floors (2 GiB) taken from it.
    monkeypatch.setattr(memory, "available_memory_bytes", lambda *a: 160 * gib)
    monkeypatch.setattr(memory, "resident_bytes", lambda *a: 4 * gib)
    sizes = {"a": 6, "b": 20, "c": 6, "d": 12, "e": 6, "f": 6}
    tasks = [_task(tmp_path, name, size * gib) for name, size in sizes.items()]
    parallel.run_block_tasks(tasks, 4, _run, task_bytes=lambda t: t["size"])
    events = [json.loads(line) for line in (tmp_path / "log").read_text().splitlines()]
    starts = [name for kind, name, _, _ in sorted(events, key=lambda e: e[3]) if kind == "start"]
    assert set(starts[:2]) == {"b", "d"}, "the largest blocks start first"
    assert sorted(starts) == sorted(sizes), "every block ran, once"
    held, most = 0, 0
    for kind, name, _, _ in sorted(events, key=lambda e: (e[3], e[0] == "start")):
        held += sizes[name] if kind == "start" else -sizes[name]
        most = max(most, held)
    assert most <= 34, f"running blocks held {most} GiB, past the 34 GiB beside the floors"
    assert len({pid for _, _, pid, _ in events}) > 1, "the blocks ran across workers"


def test_a_block_larger_than_the_room_still_runs_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gib = 1024**3
    monkeypatch.setattr(memory, "available_memory_bytes", lambda *a: 40 * gib)
    monkeypatch.setattr(memory, "resident_bytes", lambda *a: 1 * gib)
    tasks = [_task(tmp_path, "huge", 50 * gib), _task(tmp_path, "small", 1 * gib)]
    parallel.run_block_tasks(tasks, 2, _run, task_bytes=lambda t: t["size"])
    events = [json.loads(line) for line in (tmp_path / "log").read_text().splitlines()]
    order = [(kind, name) for kind, name, _, _ in sorted(events, key=lambda e: e[3])]
    assert order == [("start", "huge"), ("end", "huge"), ("start", "small"), ("end", "small")]
