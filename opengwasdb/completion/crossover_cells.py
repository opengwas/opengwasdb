"""A Hybrid's crossovers as a Dense pass writes them: in its band write, once (#593).

A crossover is a source Overflow association whose variant the completed Dense axis
holds (issue #99). The Hybrid selects them (`hybrid.complete`), once the Dense pass has
its axis; the Dense pass writes each in the band that holds its row, over whatever its
fills left there, before any plane of that band is written. Its Top-Hit Index and counts
are then built once, from the final cells, and every plane's shard is written once.

`CrossoverCells` is what the Hybrid hands the pass: each crossover's cell and where its
observation is, gathered only when its band writes it. A Hybrid places them a bounded chunk
at a time into files (`CrossoverSpill`), so that through the fit it holds nothing one a
crossover or one an association: each band finds its own cells, Analysis by Analysis.
`Overwritten` is what the pass hands back: what the crossovers replaced, read from the
band's own codes before they were written, and the SEs they wrote, for the Hybrid's records
(`_publish_crossover_records`), the one owner of those.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from opengwasdb.encoding.se_counts import SeExceptionCounts


class CrossoverError(RuntimeError):
    """The crossovers cannot be written as one observation per cell, once."""


@dataclass(frozen=True)
class Observations:
    """Observations held in arrays a crossover names by position: ``z``, ``se`` and ``eaf``
    (``float32``, NaN where one holds none) and ``n`` (NaN where one holds none; None where
    no N is kept). A Hybrid's are its decoded Overflow's own columns, files it reads for the
    Overflow rebuild anyway: nothing is copied until a band gathers its own (`at`)."""

    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    n: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.z)

    def at(self, positions: np.ndarray) -> Observations:
        """The observations at ``positions``, gathered: a band's, when it writes them."""
        def gathered(values: np.ndarray) -> np.ndarray:
            return np.asarray(values[positions], dtype=np.float32)

        n = (np.full(len(positions), np.nan) if self.n is None
             else np.asarray(self.n[positions], dtype=np.float64))
        return Observations(gathered(self.z), gathered(self.se), gathered(self.eaf), n)


#: How many cells a whole-set check of `CrossoverCells` takes at once (`chunks`).
CELL_CHUNK = 1 << 20


@dataclass(frozen=True)
class CrossoverCells:
    """Each crossover's Dense cell, by Analysis and, within one, in row order, and where its
    observation is.

    ``rows`` are completed-axis rows and ``columns`` Analysis indexes; ``n_columns`` is
    each one's column of the completed `n` grid, -1 where it keeps no N there; and
    ``positions`` each one's position in ``observations``. ``spans`` holds, for each
    Analysis with a crossover, its index and the ``[start, stop)`` of its cells. The cells
    may be files' (`CrossoverSpill`): a band reads only its own (`within`), and the
    observations are gathered a band at a time, as the band writes them (`observed`)."""

    rows: np.ndarray
    columns: np.ndarray
    n_columns: np.ndarray
    positions: np.ndarray
    observations: Observations
    #: ``(analysis, start, stop)`` per Analysis holding a crossover, ``int64`` by 3.
    spans: np.ndarray

    @classmethod
    def of(
        cls, rows: np.ndarray, columns: np.ndarray, n_columns: np.ndarray,
        positions: np.ndarray, observations: Observations,
    ) -> CrossoverCells:
        """The cells held in memory, by Analysis and row; refused where one cell is given
        twice, since a cell holds one observation and the second would silently replace the
        first, where a position names no observation, or where an N and its `n` grid column
        disagree."""
        rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        positions = np.asarray(positions, dtype=np.int64)
        lengths = {len(a) for a in (rows, columns, n_columns, positions)}
        if len(lengths) != 1:
            raise CrossoverError(f"crossover cells of unequal lengths {sorted(lengths)}")
        order = np.lexsort((rows, columns))
        rows, columns = rows[order], columns[order]
        _require_one_a_cell(rows, columns)
        held = np.asarray(n_columns, dtype=np.int32)[order]
        positions = positions[order]
        _require_observed(positions, held, observations)
        return cls(rows, columns.astype(np.int32), held, positions, observations,
                   _spans(columns))

    def __len__(self) -> int:
        return len(self.rows)

    def within(self, r0: int, r1: int) -> np.ndarray:
        """The indexes of the cells of rows ``[r0, r1)``, one band's, in row order and, in
        a row, Analysis order: found in each Analysis's run by its rows, which ascend."""
        found = []
        for _, start, stop in self.spans:
            run = self.rows[start:stop]
            lo, hi = (int(start) + int(np.searchsorted(run, r, side="left")) for r in (r0, r1))
            if hi > lo:
                found.append(np.arange(lo, hi, dtype=np.int64))
        if not found:
            return np.zeros(0, dtype=np.int64)
        at = np.concatenate(found)
        return at[np.lexsort((self.columns[at], self.rows[at]))]

    def observed(self, at: np.ndarray) -> Observations:
        """The observations of the cells ``at`` (one band's), gathered now."""
        return self.observations.at(self.positions[at])

    def chunks(self) -> Iterator[slice]:
        """The cells a bounded run at a time, for a check of every one."""
        for start in range(0, len(self), CELL_CHUNK):
            yield slice(start, min(start + CELL_CHUNK, len(self)))


def _spans(columns: np.ndarray) -> np.ndarray:
    """``(analysis, start, stop)`` of each run of one Analysis in ``columns``, which are
    grouped by Analysis."""
    if not len(columns):
        return np.zeros((0, 3), dtype=np.int64)
    analyses, starts = np.unique(columns, return_index=True)
    stops = np.append(starts[1:], len(columns))
    return np.stack([analyses, starts, stops], axis=1).astype(np.int64)


def _require_observed(positions: np.ndarray, n_columns: np.ndarray,
                      observations: Observations) -> None:
    """Refuse a position that names no observation, or an N and its column that disagree."""
    if len(positions) and (positions.min() < 0 or positions.max() >= len(observations)):
        raise CrossoverError(
            f"a crossover names no observation of the {len(observations):,} held")
    n = observations.n
    found = np.zeros(len(positions), dtype=bool) if n is None else np.isfinite(n[positions])
    if (found != (np.asarray(n_columns) >= 0)).any():
        raise CrossoverError("a crossover's N and its n grid column disagree")


class CrossoverSpill:
    """Crossover cells written to files under ``directory`` a chunk at a time, in the order
    a Hybrid's Overflow holds its associations: by Analysis, and within one by variant, so by
    completed row (both axes keep one order). Each chunk is checked as it comes: a row that
    does not ascend within its Analysis, which would be a cell given twice or one a band's
    search misses, an Analysis out of order, a position that names no observation, an N and
    its column that disagree. Nothing one a cell stays in memory."""

    _FIELDS = (("rows", np.int64), ("columns", np.int32), ("n_columns", np.int32),
               ("positions", np.int64))

    def __init__(self, directory: Path, observations: Observations) -> None:
        directory.mkdir(parents=True, exist_ok=False)
        self.directory = directory
        self.observations = observations
        self._files = {name: open(directory / f"{name}.bin", "wb")  # noqa: SIM115
                       for name, _ in self._FIELDS}
        self._n = 0
        self._last = (-1, -1)  # the last cell's (analysis, row)
        self._counts: dict[int, int] = {}

    def add(self, rows: np.ndarray, columns: np.ndarray, n_columns: np.ndarray,
            positions: np.ndarray) -> None:
        """The next cells, continuing the Overflow's order."""
        rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        positions = np.asarray(positions, dtype=np.int64)
        if not len(rows):
            return
        _require_observed(positions, n_columns, self.observations)
        keys = np.concatenate([[self._last[0]], columns])
        prior = np.concatenate([[self._last[1]], rows])
        same = keys[1:] == keys[:-1]
        if (keys[1:] < keys[:-1]).any() or (same & (prior[1:] <= prior[:-1])).any():
            k = int(np.flatnonzero((keys[1:] < keys[:-1]) | (same & (prior[1:] <= prior[:-1])))[0])
            raise CrossoverError(
                f"two crossovers for Dense row {int(rows[k]):,}, analysis_index "
                f"{int(columns[k])}, or one out of the Overflow's order: a cell holds one "
                "observation, and a band finds its cells by their order")
        for name, dtype in self._FIELDS:
            values = {"rows": rows, "columns": columns, "n_columns": n_columns,
                      "positions": positions}[name]
            np.asarray(values, dtype=dtype).tofile(self._files[name])
        analyses, counts = np.unique(columns, return_counts=True)
        for analysis, count in zip(analyses.tolist(), counts.tolist(), strict=True):
            self._counts[analysis] = self._counts.get(analysis, 0) + count
        self._n += len(rows)
        self._last = (int(columns[-1]), int(rows[-1]))

    def cells(self) -> CrossoverCells:
        """The cells written, read back from their files, never into memory whole."""
        for handle in self._files.values():
            handle.close()
        arrays = {name: _mapped(self.directory / f"{name}.bin", dtype, self._n)
                  for name, dtype in self._FIELDS}
        stops = np.cumsum([self._counts[a] for a in sorted(self._counts)], dtype=np.int64)
        spans = np.stack([np.array(sorted(self._counts), dtype=np.int64),
                          stops - [self._counts[a] for a in sorted(self._counts)], stops],
                         axis=1) if self._counts else np.zeros((0, 3), dtype=np.int64)
        return CrossoverCells(arrays["rows"], arrays["columns"], arrays["n_columns"],
                              arrays["positions"], self.observations, spans.astype(np.int64))


def _mapped(path: Path, dtype: type, n: int) -> np.ndarray:
    """``n`` values of ``dtype`` in the file at ``path``, mapped read-only (none for none: an
    empty file cannot be mapped)."""
    if n == 0:
        return np.zeros(0, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=(n,))


def _require_one_a_cell(rows: np.ndarray, columns: np.ndarray) -> None:
    """Refuse a cell given twice in ``(rows, columns)``, in row and column order."""
    twice = (rows[1:] == rows[:-1]) & (columns[1:] == columns[:-1])
    if twice.any():
        k = int(np.flatnonzero(twice)[0])
        raise CrossoverError(
            f"two crossovers for Dense row {int(rows[k]):,}, analysis_index "
            f"{int(columns[k])}: a cell holds one observation"
        )


class CrossoverSource(Protocol):
    """What places a Hybrid's crossovers on the completed Dense axis."""

    def place(self, row_of: Mapping[str, int]) -> CrossoverCells:
        """The crossovers on the axis whose row each key names (``row_of``)."""
        ...


@dataclass(frozen=True)
class Overwritten:
    """Per Analysis, what the crossovers replaced: the cells that were imputed and those
    that were missing (#362), of the missing ones those the Dense pass skipped below the
    Analysis's observed MAF floor (#565), and their SE codes counted as the pass counted
    them (#390); and the SEs the crossovers wrote, as observed cells. Both SE counts are
    None for a plane with no residual SE. ``n_cells`` is how many crossovers were
    written."""

    imputed: np.ndarray
    missing: np.ndarray
    skipped: np.ndarray
    se: SeExceptionCounts | None
    written_se: SeExceptionCounts | None
    n_cells: int = 0

    @classmethod
    def zeros(cls, n_analyses: int, *, residual: bool) -> Overwritten:
        def zero() -> np.ndarray:
            return np.zeros(n_analyses, dtype=np.int64)

        se = SeExceptionCounts.zeros(n_analyses) if residual else None
        written = SeExceptionCounts.zeros(n_analyses) if residual else None
        return cls(zero(), zero(), zero(), se, written)

    def plus(self, other: Overwritten) -> Overwritten:
        """Both bands' cells, as one new record."""
        return Overwritten(
            self.imputed + other.imputed, self.missing + other.missing,
            self.skipped + other.skipped, _summed(self.se, other.se),
            _summed(self.written_se, other.written_se), self.n_cells + other.n_cells,
        )


def _summed(
    left: SeExceptionCounts | None, right: SeExceptionCounts | None
) -> SeExceptionCounts | None:
    if (left is None) != (right is None):
        raise CrossoverError("one band counted residual SEs and another did not")
    if left is None or right is None:
        return None
    total = SeExceptionCounts.zeros(len(left.n_se))
    total.merge(left)
    total.merge(right)
    return total


__all__ = [
    "CELL_CHUNK", "CrossoverCells", "CrossoverError", "CrossoverSource", "CrossoverSpill",
    "Observations", "Overwritten",
]
