"""Count the reads a pass makes of a Store's planes, in this process and in every worker a
`spawned_map` starts (#599; CONTRIBUTING, "Reads are counted in tests").

`counted_reads` wraps every zarr selection of the arrays it is told to watch -- basic,
orthogonal, coordinate and mask, which every slice, ``oindex`` and ``vindex`` read goes
through -- and records which cells each read returned, and in which process. A worker
records through `ordered_pool.WORKER_HOOKS`, which a spawned worker runs as it starts, so
its reads are counted as the parent's are. Each process appends to its own file.

`Reads` answers the two questions a test of a pass asks of a plane: how many times its most
read cell was read (`times_read`: 1 for a plane read once, 2 for a re-read, however the
reads were cut), and which processes read it (`processes`: the work split, or not). For a
small Store only: a read's cells are listed one by one.

A small Store's bands take less time than a worker takes to spawn, so one worker could take
them all and a split would be luck. With ``rendezvous=n``, each worker's first band of a
`banded_pass` waits until ``n`` workers have begun one (or a minute has passed): a pass that
runs its bands in one process, or on one worker, still shows as one.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

#: The selections every zarr read goes through.
_SELECTIONS = (
    "get_basic_selection", "get_orthogonal_selection", "get_coordinate_selection",
    "get_mask_selection",
)

#: The most cells an array this helper watches may hold.
_MAX_CELLS = 50_000_000


@dataclass(frozen=True)
class _Read:
    pid: int
    path: str
    cells: np.ndarray


@dataclass(frozen=True)
class Reads:
    """The reads `counted_reads` recorded, in every process."""

    directory: Path

    def _reads(self) -> list[_Read]:
        found = []
        for log in sorted(self.directory.glob("*.jsonl")):
            for line in log.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                found.append(_Read(record["pid"], record["path"],
                                   np.asarray(record["cells"], dtype=np.int64)))
        return found

    def of(self, release: Path, plane: str) -> list[_Read]:
        """Every read of ``release``'s array at ``plane``, a path below the release
        (``dense/data.zarr/z``)."""
        wanted = f"{Path(release).resolve()}/{plane}".replace("//", "/")
        return [read for read in self._reads() if read.path.endswith(wanted)]

    def times_read(self, release: Path, plane: str) -> int:
        """How many times the plane's most read cell was read: 0 for a plane never read."""
        counts: Counter[int] = Counter()
        for read in self.of(release, plane):
            counts.update(read.cells.tolist())
        return max(counts.values(), default=0)

    def processes(self, release: Path, plane: str) -> set[int]:
        """The processes that read the plane."""
        return {read.pid for read in self.of(release, plane)}


def _path_of(array: Any) -> str:
    store = array.store_path.store
    root = str(getattr(store, "root", store))
    return f"{root}/{array.store_path.path}".replace("//", "/")


def _cells(array: Any, method: str, selection: Any) -> np.ndarray:
    """The flat cells of ``array`` a ``method`` read of ``selection`` returns."""
    shape = tuple(int(n) for n in array.shape)
    size = int(np.prod(shape, dtype=np.int64))
    if size > _MAX_CELLS:
        raise ValueError(f"{_path_of(array)}: {size} cells, too many to count one by one")
    probe = np.arange(size, dtype=np.int64).reshape(shape)
    if method == "get_orthogonal_selection":
        return np.asarray(probe[np.ix_(*_orthogonal(selection, shape))]).ravel()
    if method == "get_coordinate_selection":
        return np.asarray(probe[tuple(np.asarray(s) for s in _as_tuple(selection))]).ravel()
    return np.asarray(probe[selection]).ravel()


def _as_tuple(selection: Any) -> tuple[Any, ...]:
    return selection if isinstance(selection, tuple) else (selection,)


def _orthogonal(selection: Any, shape: tuple[int, ...]) -> list[np.ndarray]:
    """Each dimension's selection of an orthogonal read, as the indices it takes."""
    parts = list(_as_tuple(selection))
    if any(part is Ellipsis for part in parts):
        at = parts.index(Ellipsis)
        parts[at : at + 1] = [slice(None)] * (len(shape) - len(parts) + 1)
    parts += [slice(None)] * (len(shape) - len(parts))
    out = []
    for part, n in zip(parts, shape, strict=True):
        if isinstance(part, slice):
            out.append(np.arange(*part.indices(n)))
        elif np.ndim(part) == 0:
            out.append(np.asarray([int(part) % n]))
        else:
            values = np.asarray(part)
            out.append(np.flatnonzero(values) if values.dtype == bool else values % n)
    return out


#: How long a worker's first band waits for the others (`rendezvous`), in seconds.
_RENDEZVOUS_S = 60.0


def _meet(directory: Path, n: int) -> None:
    """Check in, then wait until ``n`` workers have, or `_RENDEZVOUS_S` has passed."""
    directory.mkdir(exist_ok=True)
    (directory / str(os.getpid())).touch()
    deadline = time.monotonic() + _RENDEZVOUS_S
    while len(list(directory.iterdir())) < n and time.monotonic() < deadline:
        os.sched_yield()


def _first_band_meets(directory: Path, n: int) -> None:
    """In a worker: its first band of a `banded_pass` waits for ``n`` workers (`_meet`)."""
    from opengwasdb.store import banded_pass

    original = banded_pass._run_band
    met: list[bool] = []

    def run_band(work: Any, band: tuple[int, int]) -> Any:
        if not met:
            met.append(True)
            _meet(directory, n)
        return original(work, band)

    banded_pass._run_band = run_band


def worker_started(directory: str, watched: tuple[str, ...], rendezvous: int) -> None:
    """A spawned worker's hook (`WORKER_HOOKS`): count its reads, and meet the others."""
    install(directory, watched)
    if rendezvous > 1:
        _first_band_meets(Path(directory) / "rendezvous", rendezvous)


def install(directory: str, watched: tuple[str, ...]) -> None:
    """Record, in this process, every read of an array whose name is one of ``watched``:
    a test calls it for itself, and a spawned worker as it starts (`worker_started`)."""
    log = Path(directory) / f"{os.getpid()}.jsonl"

    def wrap(method: str) -> None:
        original = getattr(zarr.Array, method)
        if getattr(original, "_counted", False):
            return

        def counted(self: Any, selection: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(self, selection, *args, **kwargs)
            path = _path_of(self)
            if path.rsplit("/", 1)[-1] in watched:
                cells = _cells(self, method, selection)
                with log.open("a", encoding="utf-8") as out:
                    out.write(json.dumps({"pid": os.getpid(), "path": path,
                                          "cells": cells.tolist()}) + "\n")
            return result

        counted._counted = True  # type: ignore[attr-defined]
        counted._original = original  # type: ignore[attr-defined]
        setattr(zarr.Array, method, counted)

    for method in _SELECTIONS:
        wrap(method)


#: The planes a Dense grid pass reads, by array name.
PLANES = ("z", "se", "eaf", "imputed", "r2_pred", "n", "se_exact")


@contextmanager
def counted_reads(
    monkeypatch: pytest.MonkeyPatch, directory: Path, watched: tuple[str, ...] = PLANES,
    *, rendezvous: int = 1,
) -> Iterator[Reads]:
    """Count the reads of the arrays named ``watched``, here and in every spawned worker,
    for the scope; with ``rendezvous``, hold each worker's first band for the others
    (module docstring)."""
    from opengwasdb.build import ordered_pool

    directory.mkdir(parents=True, exist_ok=True)
    for method in _SELECTIONS:
        monkeypatch.setattr(zarr.Array, method, getattr(zarr.Array, method))
    install(str(directory), watched)
    hook = partial(worker_started, str(directory), watched, rendezvous)
    monkeypatch.setattr(ordered_pool, "WORKER_HOOKS", (*ordered_pool.WORKER_HOOKS, hook))
    try:
        yield Reads(directory)
    finally:
        for method in _SELECTIONS:
            original = getattr(zarr.Array, method)
            setattr(zarr.Array, method, getattr(original, "_original", original))
