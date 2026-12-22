"""The LD blocks' pool, capped by memory (#599 round 3): a completion asks for every usable
CPU, and its blocks hold their cells while they fit, so the pool runs a block only while
every running block's measured footprint fits the phase's budget, the largest first."""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.completion import parallel
from opengwasdb.encoding import memory


def _task(directory: Path, name: str, size: int) -> dict[str, Any]:
    return {"directory": str(directory), "name": name, "size": size}


class _Pool:
    """A pool that runs nothing until the pool's caller waits (`_Pool.wait`): each submit
    is recorded with what was running then, and a wait finishes the oldest running task."""

    def __init__(self) -> None:
        self.running: list[tuple[Future[Any], str, Any, Any]] = []
        self.submitted: list[tuple[str, list[str]]] = []

    def submit(self, run: Any, task: dict[str, Any]) -> Future[Any]:
        future: Future[Any] = Future()
        self.submitted.append((task["name"], [name for _, name, _, _ in self.running]))
        self.running.append((future, task["name"], run, task))
        return future

    def wait(self, futures: Any, return_when: Any = None) -> Any:
        future, _, run, task = self.running.pop(0)
        future.set_result(run(task))
        return SimpleNamespace(done={future}, not_done=set())


def _pooled(monkeypatch: pytest.MonkeyPatch, available_gib: int, parent_gib: int) -> _Pool:
    gib = 1024**3
    monkeypatch.setattr(memory, "available_memory_bytes", lambda *a: available_gib * gib)
    monkeypatch.setattr(memory, "resident_bytes", lambda *a: parent_gib * gib)
    pool = _Pool()

    @contextmanager
    def opened(n_workers: int) -> Iterator[_Pool]:
        yield pool

    monkeypatch.setattr(parallel, "single_threaded_fork_pool", opened)
    monkeypatch.setattr(parallel, "wait", pool.wait)
    return pool


def _nothing(task: dict[str, Any]) -> None:
    return None


def test_the_block_pool_runs_blocks_while_they_fit_the_budget_largest_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A 40 GiB budget (a quarter of 160 available), the parent holding 4: 36 GiB of room,
    # four workers' fork floors (2 GiB) taken from it.
    pool = _pooled(monkeypatch, 160, 4)
    sizes = {"a": 6, "b": 20, "c": 6, "d": 12, "e": 6, "f": 6}
    tasks = [_task(Path("."), name, size * 1024**3) for name, size in sizes.items()]
    parallel.run_block_tasks(tasks, 4, _nothing, task_bytes=lambda t: t["size"])
    order = [name for name, _ in pool.submitted]
    assert order[:2] == ["b", "d"], "the largest blocks start first"
    assert sorted(order) == sorted(sizes), "every block ran, once"
    held = [sizes[name] + sum(sizes[r] for r in running) for name, running in pool.submitted]
    assert max(held) <= 34, f"running blocks held {held}, past the 34 GiB beside the floors"
    assert max(len(running) for _, running in pool.submitted) >= 1, "blocks ran together"
    assert all(len(running) < 4 for _, running in pool.submitted), "never past 4 workers"


def test_a_block_larger_than_the_room_still_runs_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    # 39 GiB of room beside the parent, two workers' floors from it: 35 for the blocks.
    pool = _pooled(monkeypatch, 160, 1)
    tasks = [_task(Path("."), "huge", 50 * 1024**3), _task(Path("."), "one", 1024**3),
             _task(Path("."), "two", 1024**3)]
    parallel.run_block_tasks(tasks, 2, _nothing, task_bytes=lambda t: t["size"])
    assert pool.submitted == [("huge", []), ("one", []), ("two", ["one"])]


def _rss_bytes() -> int:
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise AssertionError("no VmRSS")


def _freed_and_kept(task: dict[str, Any]) -> None:
    """A block that allocates 256 MiB, frees it, and records how much of it stayed."""
    import numpy as np

    held = np.ones(256 * 1024**2 // 8)
    with_it = _rss_bytes()
    del held
    kept = _rss_bytes() - (with_it - 256 * 1024**2)
    with (Path(task["directory"]) / "kept").open("a") as log:
        log.write(f"{os.getpid()}\t{kept}\n")


def _freed_and_kept_item(directory: str, item: int) -> None:
    _freed_and_kept({"directory": directory})


def _ld_blocks(directory: Path) -> None:
    parallel.run_block_tasks([_task(directory, name, 0) for name in ("a", "b")], 2,
                             _freed_and_kept)


def _completion_bands(directory: Path) -> None:
    # The band write's pool: `ordered_map` with a shared plan, keeping what it frees.
    for _ in ordered_map(_freed_and_kept_item, [0, 1], 2, shared=str(directory),
                         keep_freed=True):
        pass


def _banded_passes(directory: Path) -> None:
    # Every other fork pool (banded passes, validation): glibc's defaults.
    for _ in ordered_map(_freed_and_kept_item, [0, 1], 2, shared=str(directory)):
        pass


def _kept(directory: Path) -> list[int]:
    return [int(line.split("\t")[1]) for line in (directory / "kept").read_text().splitlines()]


def test_a_band_write_worker_keeps_the_memory_it_frees(tmp_path: Path) -> None:
    """#599 round 3: the band write's workers spent 92% of their time in the kernel
    (OGS-00011, 14 workers: 150 s user, 1,829 s system, 30,000 page faults a second),
    faulting in again what glibc had just handed back. A band's worker keeps what it
    frees, for its next array: a freed 256 MiB array stays resident in the worker."""
    _completion_bands(tmp_path)
    kept = _kept(tmp_path)
    assert len(kept) == 2 and min(kept) > 200 * 1024**2, kept


@pytest.mark.parametrize("pool", [_ld_blocks, _banded_passes], ids=["ld-blocks", "passes"])
def test_other_workers_hand_back_what_they_free(tmp_path: Path, pool: Any) -> None:
    """Kept memory costs a worker up to `KEPT_FREE_BYTES`; an LD block's worker kept 2.2
    GiB more, which on a memory-capped pool costs more workers than the 18% it saved, so
    only the band write keeps it. A freed 256 MiB array leaves these workers."""
    pool(tmp_path)
    kept = _kept(tmp_path)
    assert len(kept) == 2 and max(kept) < 64 * 1024**2, kept


def test_the_band_write_counts_what_its_workers_keep(monkeypatch: pytest.MonkeyPatch) -> None:
    """The band write's pool counts each worker's kept memory in its unit."""
    from opengwasdb.build.ordered_pool import KEPT_FREE_BYTES
    from opengwasdb.layouts.dense import complete as dense_complete

    seen: list[int] = []

    def counted(requested: int, unit_bytes: int, **kwargs: Any) -> int:
        seen.append(unit_bytes)
        return 1

    monkeypatch.setattr(dense_complete, "pool_workers", counted)
    dense_complete._band_workers(8, 3317, 100_000, 10, 0)
    assert seen == [dense_complete._band_bytes(3317, 100_000) + KEPT_FREE_BYTES]
