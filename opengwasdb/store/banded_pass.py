"""One banded, parallel pass over a Dense grid's planes (#599, CONTRIBUTING "Performance is
the product").

A pass over a Store reads each plane once, a band of rows at a time, and hands each band to
every consumer that needs it; its bands run across the builders' fork pool (`ordered_map`,
ADR 0056: zarr's codec pipeline keeps one worker, so a forked child is safe), and a worker
holds one band, never a plane. This module owns that shape:

- `grid_bands` cuts a grid's rows into bands under the decoded-band budget
  (`encoding.banding.band_rows`, the budget validation and the Top-Hit scan read), at
  whole inner chunks, and at any row a consumer reports by (``cuts``), so no band straddles
  a unit a consumer names its findings in.
- `read_rows` reads one band of several arrays, once each.
- `RowWindow` serves a band already read back to a plane decoder, so a decode reads
  nothing a second time (validation's band read, issue #254, holds its bands the same way).
- `banded_pass` runs a `BandWork`'s bands across the workers, sized against memory
  (`encoding.memory.pool_workers`), and yields each band's result in band order.

A `BandWork` reaches the forked workers by inheritance (`ordered_map`'s ``shared``), never
pickled; each process opens what it reads for itself on its first band
(`OpensOnce.opened`), and keeps that for every band it is given. Its consumers are
whatever its `band` computes from the one read; it returns what the parent folds, which
should be small. The splice proof's cell comparison and its count of the dropped
Analyses' imputation failures are the first passes on it (`layouts.hybrid.splice_cells`,
`layouts.hybrid.splice._failed_dropped`).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import partial
from typing import Any, Protocol, TypeVar

import numpy as np

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding.banding import band_rows
from opengwasdb.encoding.memory import pool_workers
from opengwasdb.store.arrays import banded_reads

__all__ = ["BandWork", "OpensOnce", "RowWindow", "banded_pass", "grid_bands", "read_rows"]

R_co = TypeVar("R_co", covariant=True)


class BandWork(Protocol[R_co]):
    """A pass's work on one band of rows ``[r0, r1)``: picklable, opening what it reads
    in whichever process runs it."""

    def band(self, r0: int, r1: int) -> R_co: ...


class RowWindow:
    """One band of a plane already in memory, read in the plane's own row numbers: a plane
    decoder reads ``array[r0:r1]`` and the array's shape, and this answers both from the
    band held, so the decode reads nothing again."""

    def __init__(self, band: np.ndarray, r0: int, shape: tuple[int, ...]) -> None:
        self._band = band
        self._r0 = r0
        self.shape = shape

    def __getitem__(self, rows: slice) -> np.ndarray:
        if not isinstance(rows, slice) or rows.step not in (None, 1):
            raise TypeError(f"a held band is read by a slice of its rows, not {rows!r}")
        start = self._r0 if rows.start is None else rows.start
        stop = self._r0 + len(self._band) if rows.stop is None else rows.stop
        if start < self._r0 or stop > self._r0 + len(self._band):
            raise IndexError(
                f"rows {start}-{stop} are not in the band held, "
                f"{self._r0}-{self._r0 + len(self._band)}"
            )
        return self._band[start - self._r0 : stop - self._r0]


def grid_bands(
    n_rows: int, n_analyses: int, row_chunk: int, cuts: Iterable[int] = ()
) -> list[tuple[int, int]]:
    """Every band of a grid's ``n_rows``, in order: `band_rows` high (the decoded-band
    budget over ``n_analyses`` columns) in whole ``row_chunk`` inner chunks, one at least,
    and cut again at each multiple of each of ``cuts``, so a band never spans two of a
    consumer's reporting units."""
    if n_rows <= 0:
        return []
    # Never less than a whole inner chunk: a band cutting one would read it again with the
    # next, however wide the grid (`band_rows` alone goes below a chunk for a wide one).
    height = band_rows(n_analyses, row_chunk)
    if row_chunk > 0:
        height = max(row_chunk, height // row_chunk * row_chunk)
    edges = set(range(0, n_rows, height))
    for step in cuts:
        if step > 0:
            edges.update(range(0, n_rows, int(step)))
    starts = sorted(edges)
    return [(r0, r1) for r0, r1 in zip(starts, [*starts[1:], n_rows], strict=True) if r1 > r0]


def read_rows(arrays: Mapping[str, Any], r0: int, r1: int) -> dict[str, np.ndarray]:
    """Rows ``[r0, r1)`` of each of ``arrays``, read once each."""
    return {name: np.asarray(array[r0:r1]) for name, array in arrays.items()}


R = TypeVar("R")


def banded_pass(
    work: BandWork[R],
    bands: Sequence[tuple[int, int]],
    n_workers: int,
    *,
    what: str,
    band_bytes: int,
    result_bytes: int = 0,
    attach: Callable[[int, int], tuple[Any, ...]] | None = None,
) -> Iterator[R]:
    """``work.band`` of each of ``bands``, in band order, across up to ``n_workers``
    forked workers: as many as memory holds at ``band_bytes`` a band in a worker and
    ``result_bytes`` a result in the parent (`pool_workers`), and never more than there are
    bands. One worker runs the bands here, in this process.

    With ``attach``, each band is handed ``attach(r0, r1)``'s values as well, made in the
    parent in band order as the band is handed out: what the parent reads once, in order,
    for every band, such as a side table's run of entries (`TablePages`)."""
    workers = pool_workers(
        n_workers, band_bytes, what=what, unit=f"band of {what}", units=len(bands),
        result_bytes=result_bytes,
    )
    items: Iterable[tuple[Any, ...]] = (
        bands if attach is None else ((*band, *attach(*band)) for band in bands))
    return ordered_map(partial(_noted_band, what), items, workers, shared=work)


def _noted_band(what: str, work: BandWork[R], band: tuple[Any, ...]) -> R:
    """`_run_band`, an error in it noted with the pass and the band, in a worker as here."""
    try:
        return _run_band(work, band)
    except Exception as error:
        error.add_note(f"{what}: the band of rows [{band[0]}, {band[1]})")
        raise


def _run_band(work: BandWork[R], band: tuple[Any, ...]) -> R:
    """One band, its reads (and its process's opens) cut to the chunks it holds."""
    with banded_reads():
        return work.band(*band)


class OpensOnce:
    """A `BandWork`'s base: what it reads, opened once in each process that runs it
    (`opened`). A forked worker opens its own, never reading through the handles of the
    process it was forked from (ADR 0056; validation's band read does the same)."""

    def opened(self, open_: Callable[[], Any]) -> Any:
        """``open_()``, called on this process's first band and kept for the rest."""
        pid, held = self.__dict__.get("_opened", (None, None))
        if pid != os.getpid():
            held = open_()
            object.__setattr__(self, "_opened", (os.getpid(), held))
        return held

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "_opened"}
