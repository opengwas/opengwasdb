"""A Dense grid's side tables, each chunk read once for a measurement's sampled windows
(N2 review round 1).

A grid's EAF and SE exception tables and its Z overflow are each one array of cells, sorted
by flat position (``row * n_analyses + column``): OGS-00011's EAF table is 2.02 billion
entries in inner chunks of 200,000, about 83 a row. A window of rows decodes against its
run of each, the entries between its first and last flat position. Read through the
reader's lazy tables, every window, in every worker, bisected each table on disk and looked
its cells up a chunk at a time: on six windows of OGS-00011, 701 MB of exception chunks were
read where 17 MB held them.

`SideTables` reads them by chunk instead, never by window:

- **Which chunks a round needs** is settled in the parent from what it has read: each
  chunk read leaves its first and last position, and a window's run lies in the chunks
  from the one holding its first entry to the one holding its last. Where those are not
  yet known, the chunk the window's edge most likely falls in is read (interpolated
  between the nearest known positions: the entries spread over the rows roughly evenly,
  so the guess lands on or beside it), and the plan settled again.
- **Each chunk is read once**, whole, index and values, by one forked worker
  (`store.banded_pass`), the chunks a round needs shared out among them; the worker keeps
  the entries of the Analyses still being measured, and hands those back with the
  chunk's ends. A chunk once read is never asked again: later rounds measure fewer
  Analyses, never others, so what it kept still holds theirs.
- **Each window is handed its runs** (`SideTables.runs`), sliced from the kept entries in
  the parent, and decodes against them in memory (`band_tables`), never the table on disk.
"""

from __future__ import annotations

import bisect
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.arrays import array_length, inner_chunk_of
from opengwasdb.store_reader.encoding.codec import (
    EafExceptionTable,
    SeExceptionTable,
    SparseExactTable,
    StoreDecoder,
    ZOverflowTable,
)

__all__ = ["TABLES", "Run", "SideTables", "band_tables"]

#: The side tables a Dense grid's decode looks cells up in, in the order `runs` hands them.
TABLES: tuple[type[SparseExactTable], ...] = (EafExceptionTable, SeExceptionTable,
                                              ZOverflowTable)

#: One window's run of one table, its measured Analyses' entries: flat positions, values.
Run = tuple[np.ndarray, np.ndarray]

#: Chunks a band of a read holds at most: 16 of OGS-00011's are 38 MB in a worker.
_BAND_CHUNKS = 16


def _empty() -> Run:
    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)


@dataclass
class _Table:
    """One side table: the chunks read of it, each one's ends and the entries it kept."""

    kind: type[SparseExactTable]
    total: int
    chunk: int
    n_flat: int
    #: Read chunks, in order, with their first and last position (parallel lists).
    ids: list[int] = field(default_factory=list)
    firsts: list[int] = field(default_factory=list)
    lasts: list[int] = field(default_factory=list)
    kept: dict[int, Run] = field(default_factory=dict)

    @property
    def n_chunks(self) -> int:
        return -(-self.total // self.chunk)

    def add(self, chunk: int, first: int, last: int, run: Run) -> None:
        """A chunk a worker read: its ends, and the entries it kept; refused out of order."""
        at = bisect.bisect_left(self.ids, chunk)
        before = self.lasts[at - 1] if at else -1
        after = self.firsts[at] if at < len(self.ids) else self.n_flat
        if (at < len(self.ids) and self.ids[at] == chunk) or not before < first <= last < after:
            raise ValueError(f"{self.kind.what} table: chunk {chunk} holds positions "
                             f"{first} to {last}, out of order with the chunks around it")
        self.ids.insert(at, chunk)
        self.firsts.insert(at, first)
        self.lasts.insert(at, last)
        self.kept[chunk] = run

    def needs(self, low: int, high: int) -> set[int]:
        """The chunks to read next for the run at flat positions ``[low, high)``: none once
        every chunk holding one of its entries has been read."""
        start, end = self._holding(low), self._holding(high)
        if start[0] == "guess":
            return {start[1]}
        if end[0] == "guess":
            return {end[1]}
        first, last = self._span(start, end, high)
        return {chunk for chunk in range(first, last + 1) if chunk not in self.kept}

    def run(self, low: int, high: int) -> Run:
        """The kept entries at flat positions ``[low, high)``, every chunk they lie in read."""
        first, last = self._span(self._holding(low), self._holding(high), high)
        parts = [self.kept[chunk] for chunk in range(first, last + 1)]
        if not parts:
            return _empty()
        index = np.concatenate([part[0] for part in parts])
        value = np.concatenate([part[1] for part in parts])
        lo, hi = np.searchsorted(index, [low, high])
        return index[lo:hi], value[lo:hi]

    def _span(self, start: tuple[str, int], end: tuple[str, int], high: int) -> tuple[int, int]:
        """The first and last chunk holding entries before ``high`` from ``start`` on, from
        the chunks holding the first entry at or after each edge (`_holding`)."""
        if start[0] == "none":
            return 0, -1
        if end[0] == "none":
            return start[1], self.n_chunks - 1
        at = bisect.bisect_left(self.ids, end[1])
        return start[1], end[1] if self.firsts[at] < high else end[1] - 1

    def _holding(self, position: int) -> tuple[str, int]:
        """The chunk holding the table's first entry at or after ``position``: ``("at",
        chunk)``, read; ``("none", -1)``, no entry is; or ``("guess", chunk)``, the unread
        chunk it most likely lies in."""
        j = bisect.bisect_left(self.lasts, position)
        below, below_at = (self.ids[j - 1], self.lasts[j - 1]) if j else (-1, -1)
        if j < len(self.ids):
            if self.firsts[j] <= position or self.ids[j] == below + 1:
                return "at", self.ids[j]
            above, above_at = self.ids[j], self.firsts[j]
        elif below == self.n_chunks - 1:
            return "none", -1
        else:
            above, above_at = self.n_chunks, self.n_flat
        share = (position - below_at) / max(above_at - below_at, 1)
        guess = below + 1 + int(share * (above - below - 1))
        return "guess", min(max(guess, below + 1), above - 1)


@dataclass(frozen=True)
class _ChunkRead(OpensOnce):
    """Chunks of one side table, read whole, each by one worker: each chunk's first and last
    position, and its entries in the columns ``wanted`` marks."""

    component: str
    kind: type[SparseExactTable]
    chunk: int
    total: int
    n_analyses: int
    wanted: np.ndarray

    def band(self, c0: int, c1: int) -> list[tuple[int, int, int, Run]]:
        index_array, value_array = self.opened(self._open)
        start, stop = c0 * self.chunk, min(c1 * self.chunk, self.total)
        index = np.asarray(index_array[start:stop], dtype=np.int64)
        value = np.asarray(value_array[start:stop])
        out = []
        for chunk in range(c0, c1):
            lo, hi = (chunk - c0) * self.chunk, min((chunk + 1 - c0) * self.chunk, stop - start)
            part = index[lo:hi]
            keep = self.wanted[part % self.n_analyses]
            out.append((chunk, int(part[0]), int(part[-1]),
                        (part[keep].copy(), value[lo:hi][keep].copy())))
        return out

    def _open(self) -> tuple[Any, Any]:
        group = open_store(Path(self.component)).arrays()
        return group[self.kind.index_name], group[self.kind.value_name]


class SideTables:
    """A Dense grid's side tables, read by chunk for the windows of each round (module
    docstring). Kept across a measurement's rounds: the chunks read, their ends and the
    entries they kept serve every later round."""

    def __init__(self, component: Path, group: Any, n_analyses: int, n_workers: int) -> None:
        self.component, self.n_analyses, self.n_workers = component, n_analyses, n_workers
        self.n_flat = int(group["z"].shape[0]) * n_analyses
        self.tables: list[_Table | None] = [self._table(group, kind) for kind in TABLES]
        self.wanted = np.ones(n_analyses, dtype=bool)

    def _table(self, group: Any, kind: type[SparseExactTable]) -> _Table | None:
        if kind.index_name not in group or kind.value_name not in group:
            return None
        index = group[kind.index_name]
        return _Table(kind, array_length(index), max(1, int(inner_chunk_of(index)[0])),
                      self.n_flat)

    def runs(
        self, windows: Sequence[tuple[int, int]], columns: Collection[int]
    ) -> dict[tuple[int, int], tuple[Run | None, ...]]:
        """Each window's run of each table (None where the grid has none), in the
        ``columns`` measured: every chunk they lie in read first, each once."""
        self._measure(columns)
        flat = [(r0 * self.n_analyses, r1 * self.n_analyses) for r0, r1 in windows]
        for table in self.tables:
            if table is not None and table.total:
                self._read_all(table, flat)
        return {window: tuple(_run(table, span) for table in self.tables)
                for window, span in zip(windows, flat, strict=True)}

    def _measure(self, columns: Collection[int]) -> None:
        """Keep only ``columns``' entries of the chunks read from here on: refused for one no
        earlier round measured, whose entries the chunks already read have not kept."""
        wanted = np.zeros(self.n_analyses, dtype=bool)
        wanted[np.asarray(sorted(columns), dtype=np.int64)] = True
        if (wanted & ~self.wanted).any():
            raise ValueError("a later round measures an Analysis no earlier round did")
        self.wanted = wanted

    def _read_all(self, table: _Table, flat: Sequence[tuple[int, int]]) -> None:
        """Read the chunks ``flat``'s runs lie in, a round of reads at a time, until every
        run's chunks are known and read."""
        while True:
            needed: set[int] = set()
            for low, high in flat:
                needed |= table.needs(low, high)
            if not needed:
                return
            work = _ChunkRead(str(self.component), table.kind, table.chunk, table.total,
                              self.n_analyses, self.wanted)
            bands = _bands(sorted(needed), self.n_workers)
            for read in banded_pass(
                work, bands, self.n_workers, what=f"the {table.kind.what} table's chunks",
                band_bytes=3 * 12 * table.chunk * max(c1 - c0 for c0, c1 in bands),
                result_bytes=12 * table.chunk,
            ):
                for chunk, first, last, run in read:
                    table.add(chunk, first, last, run)


def _run(table: _Table | None, span: tuple[int, int]) -> Run | None:
    """A window's run of ``table``: None where the grid has none, empty where it is empty."""
    if table is None:
        return None
    return table.run(*span) if table.total else _empty()


def _bands(chunks: Sequence[int], n_workers: int) -> list[tuple[int, int]]:
    """``chunks`` (sorted) as bands of neighbouring chunks: at most `_BAND_CHUNKS` a band,
    and enough bands for every worker where there are chunks enough."""
    size = max(1, min(_BAND_CHUNKS, len(chunks) // max(4 * n_workers, 1)))
    bands: list[tuple[int, int]] = []
    for chunk in chunks:
        if bands and bands[-1][1] == chunk and bands[-1][1] - bands[-1][0] < size:
            bands[-1] = (bands[-1][0], chunk + 1)
        else:
            bands.append((chunk, chunk + 1))
    return bands


def band_tables(reader: Any, runs: Sequence[Run | None]) -> None:
    """Point ``reader``'s decoders at a window's runs of their tables (in `TABLES`' order),
    so its lookups search the runs in memory, never the tables on disk. The decoders are
    the reader's own (`StoreDecoder`, whose tables are public), reached through its planes;
    a reader that holds them otherwise is refused rather than left reading the release. A
    grid without a table keeps the decoder's own."""
    decoders = (reader._eaf._codec, reader._se._codec, reader._z._codec)
    if not all(isinstance(decoder, StoreDecoder) for decoder in decoders):
        raise TypeError(f"{type(reader).__name__}'s planes hold no StoreDecoder to hand a "
                        "window's side-table runs to")
    eaf, se, z = runs
    if eaf is not None:
        decoders[0].eaf_exceptions = EafExceptionTable(index=eaf[0], value=eaf[1])
    if se is not None:
        decoders[1].se_exceptions = SeExceptionTable(index=se[0], value=se[1])
    if z is not None:
        decoders[2].z_overflow = ZOverflowTable(index=z[0], value=z[1])
