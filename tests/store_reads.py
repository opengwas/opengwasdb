"""Counting the chunk reads one query makes at a Store Release's zarr store.

It counts chunk reads by wrapping zarr's store for the duration of one query, the
way `test_query_metadata_reads` counts metadata reads.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore

#: Zarr keys that hold metadata, not chunk bytes; a metadata read is not a read
#: of the array's data.
_METADATA_SUFFIXES = (".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json")


def array_of(key: object, names: tuple[str, ...]) -> str | None:
    """Which of `names` a store key holds a chunk of, or None."""
    text = str(key)
    if text.endswith(_METADATA_SUFFIXES):
        return None
    for name in names:
        if name in text.split("/"):
            return name
    return None


@contextmanager
def chunk_reads(
    monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]
) -> Iterator[dict[str, list[str]]]:
    """Record every chunk read of each array in `names` through a LocalStore.

    zarr 3 routes a synchronous read through `LocalStore.get_sync` and an
    asynchronous one through `LocalStore.get`; both are counted, so a read via
    either path is seen. The wrapper returns whatever the original returns, so
    the same code covers the sync method and the coroutine one.
    """
    reads: dict[str, list[str]] = {name: [] for name in names}
    for method in ("get", "get_sync"):
        original = getattr(LocalStore, method)

        def wrapper(
            self: LocalStore,
            key: str,
            *args: Any,
            _original: Any = original,
            **kwargs: Any,
        ) -> Any:
            name = array_of(key, names)
            if name is not None:
                reads[name].append(str(key))
            return _original(self, key, *args, **kwargs)

        monkeypatch.setattr(LocalStore, method, wrapper)
    yield reads
    monkeypatch.undo()


#: zarr's selection entry points. Every array read, `[...]`, `.oindex` and `.vindex`
#: alike, goes through exactly one of them.
_SELECTIONS = (
    "get_basic_selection",
    "get_orthogonal_selection",
    "get_coordinate_selection",
    "get_mask_selection",
    "get_block_selection",
)


@contextmanager
def element_reads(monkeypatch: pytest.MonkeyPatch) -> Iterator[Counter[str]]:
    """Count the elements every array returns, keyed by the array's store path.

    A sharded plane's inner chunks share one shard file, and zarr fetches a whole
    shard without a byte range, so store keys cannot tell one read of a plane from
    two. Elements returned can: a plane read once returns `plane.size` elements, and
    `times_read` divides by it.
    """
    counts: Counter[str] = Counter()
    for method in _SELECTIONS:
        original = getattr(zarr.Array, method)

        def wrapper(self: zarr.Array, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            result = _original(self, *args, **kwargs)
            counts[array_key(self)] += int(np.size(result))
            return result

        monkeypatch.setattr(zarr.Array, method, wrapper)
    yield counts
    monkeypatch.undo()


def array_key(array: zarr.Array) -> str:
    """The key `element_reads` files an array's reads under."""
    return str(array.store_path)


def times_read(counts: Counter[str], array: zarr.Array) -> float:
    """How many times over `array`'s elements were returned while `counts` was counting."""
    return counts[array_key(array)] / array.size


@contextmanager
def largest_read(monkeypatch: pytest.MonkeyPatch) -> Iterator[Counter[str]]:
    """The most elements any one read returns, keyed by the array's store path.

    `element_reads` says how many elements a pass read in total; this says how much
    of an array it held at once, which is what a rule that pages through a table
    instead of loading it is for.
    """
    sizes: Counter[str] = Counter()
    for method in _SELECTIONS:
        original = getattr(zarr.Array, method)

        def wrapper(self: zarr.Array, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            result = _original(self, *args, **kwargs)
            sizes[array_key(self)] = max(sizes[array_key(self)], int(np.size(result)))
            return result

        monkeypatch.setattr(zarr.Array, method, wrapper)
    yield sizes
    monkeypatch.undo()


#: The selections that can return one run of rows of a 1-D array.
_RUNS = ("get_basic_selection", "get_orthogonal_selection")


@dataclass(frozen=True)
class Read:
    """One selection of one array: the process that made it and the rows it returned
    (``lo``, ``hi``), or ``None`` for a selection that is not one run of rows."""

    pid: int
    array: str
    rows: tuple[int, int] | None


@contextmanager
def reads_in_every_process(monkeypatch: pytest.MonkeyPatch, written: Path) -> Iterator[
    dict[str, list[Read]]
]:
    """Every selection of every array, in this process and in every worker it forks while
    recording, by the array's store path once recording ends.

    `element_reads` counts in one process, and sums: a worker's reads are lost, and two
    reads of one window weigh what a read of two windows does. Each read here is a line
    of ``written``, appended whole, naming its process and the rows it returned, so a
    window read twice, by any two processes, is two lines.
    """
    for method in _SELECTIONS:
        original = getattr(zarr.Array, method)

        def wrapper(self: zarr.Array, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            result = _original(self, *args, **kwargs)
            selection = args[0] if args else kwargs.get("selection", ...)
            # zarr 3 sends `array[lo:hi]` through the orthogonal path, `array[i]` the basic
            rows = _rows(self, selection) if _original.__name__ in _RUNS else None
            line = f"{os.getpid()}\t{array_key(self)}\t{rows or ''}\n".encode()
            out = os.open(written, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
            try:
                os.write(out, line)
            finally:
                os.close(out)
            return result

        monkeypatch.setattr(zarr.Array, method, wrapper)
    reads: dict[str, list[Read]] = {}
    yield reads
    monkeypatch.undo()
    for line in written.read_text().splitlines() if written.exists() else []:
        pid, array, rows = line.split("\t")
        span: tuple[int, int] | None = None
        if rows:
            lo, hi = rows.strip("()").split(", ")
            span = int(lo), int(hi)
        reads.setdefault(array, []).append(Read(int(pid), array, span))


def _rows(array: zarr.Array, selection: Any) -> tuple[int, int] | None:
    """The run of rows a basic selection of a 1-D array returns, or of an array of more
    dimensions whose every other axis it takes whole (a grid's band); else None."""
    if array.ndim != 1:
        return _band_rows(array, selection)
    if isinstance(selection, tuple):
        if len(selection) != 1:
            return None if selection else (0, array.shape[0])
        selection = selection[0]
    if selection is Ellipsis:
        return 0, array.shape[0]
    if isinstance(selection, slice):
        lo, hi, step = selection.indices(array.shape[0])
        return (lo, max(lo, hi)) if step == 1 else None
    if isinstance(selection, (int, np.integer)):
        at = int(selection) % array.shape[0]
        return at, at + 1
    return None


def _band_rows(array: zarr.Array, selection: Any) -> tuple[int, int] | None:
    """The run of rows ``array[lo:hi]`` (every other axis whole) returns, or None."""
    held = selection if isinstance(selection, tuple) else (selection,)
    rest = held[1:]
    if not held or any(not isinstance(s, slice) or s.indices(n) != (0, n, 1)
                       for s, n in zip(rest, array.shape[1:], strict=False)):
        return None
    first = held[0]
    if first is Ellipsis and not rest:
        return 0, array.shape[0]
    if not isinstance(first, slice):
        return None
    lo, hi, step = first.indices(array.shape[0])
    return (lo, max(lo, hi)) if step == 1 else None


def duplicate_chunk_keys(reads: dict[str, list[str]]) -> dict[str, list[str]]:
    """Each array's chunk keys read more than once in one query."""
    out: dict[str, list[str]] = {}
    for name, keys in reads.items():
        duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
        if duplicates:
            out[name] = duplicates
    return out
