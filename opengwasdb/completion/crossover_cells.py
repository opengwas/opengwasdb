"""A Hybrid's crossovers as a Dense pass writes them: in its band write, once (#593).

A crossover is a source Overflow association whose variant the completed Dense axis
holds (issue #99). The Hybrid selects them (`hybrid.complete`), once the Dense pass has
its axis; the Dense pass writes each in the band that holds its row, over whatever its
fills left there, before any plane of that band is written. Its Top-Hit Index and counts
are then built once, from the final cells, and every plane's shard is written once.

`CrossoverCells` is what the Hybrid hands the pass: each crossover's cell and where its
observation is, gathered only when its band writes it. `Overwritten` is what the pass
hands back: what the crossovers replaced, read from the band's own codes before they were
written, and the SEs they wrote, for the Hybrid's records (`_publish_crossover_records`),
the one owner of those.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from opengwasdb.encoding.se_counts import SeExceptionCounts


class CrossoverError(RuntimeError):
    """The crossovers cannot be written as one observation per cell, once."""


@dataclass(frozen=True)
class Observations:
    """Observations held in arrays a crossover names by position: ``z``, ``se`` and ``eaf``
    (``float32``, NaN where one holds none) and ``n`` (NaN where one holds none; None where
    no N is kept). A Hybrid's are its decoded Overflow's own arrays, which it holds for the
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


@dataclass(frozen=True)
class CrossoverCells:
    """Each crossover's Dense cell, in row order, and where its observation is.

    ``rows`` are completed-axis rows and ``columns`` Analysis indexes; ``n_columns`` is
    each one's column of the completed `n` grid, -1 where it keeps no N there; and
    ``positions`` each one's position in ``observations``. Only these are held while the
    Dense pass fits its blocks (24 bytes a crossover): the observations are gathered a
    band at a time, as the band writes them (`observed`)."""

    rows: np.ndarray
    columns: np.ndarray
    n_columns: np.ndarray
    positions: np.ndarray
    observations: Observations

    @classmethod
    def of(
        cls, rows: np.ndarray, columns: np.ndarray, n_columns: np.ndarray,
        positions: np.ndarray, observations: Observations,
    ) -> CrossoverCells:
        """The cells in row order; refused where one cell is given twice, since a cell
        holds one observation and the second would silently replace the first, where a
        position names no observation, or where an N and its `n` grid column disagree."""
        rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        positions = np.asarray(positions, dtype=np.int64)
        lengths = {len(a) for a in (rows, columns, n_columns, positions)}
        if len(lengths) != 1:
            raise CrossoverError(f"crossover cells of unequal lengths {sorted(lengths)}")
        if len(positions) and (positions.min() < 0 or positions.max() >= len(observations)):
            raise CrossoverError(
                f"a crossover names no observation of the {len(observations):,} held")
        order = np.lexsort((columns, rows))
        rows, columns = rows[order], columns[order]
        _require_one_a_cell(rows, columns)
        held = np.asarray(n_columns, dtype=np.int32)[order]
        positions = positions[order]
        n = observations.n
        found = (np.zeros(len(positions), dtype=bool) if n is None
                 else np.isfinite(n[positions]))
        if (found != (held >= 0)).any():
            raise CrossoverError("a crossover's N and its n grid column disagree")
        return cls(rows, columns.astype(np.int32), held, positions, observations)

    def __len__(self) -> int:
        return len(self.rows)

    def within(self, r0: int, r1: int) -> slice:
        """The cells of rows ``[r0, r1)``: one band's."""
        return slice(
            int(np.searchsorted(self.rows, r0, side="left")),
            int(np.searchsorted(self.rows, r1, side="left")),
        )

    def observed(self, at: slice) -> Observations:
        """The observations of the cells ``at`` (one band's), gathered now."""
        return self.observations.at(self.positions[at])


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


__all__ = ["CrossoverCells", "CrossoverError", "CrossoverSource", "Observations", "Overwritten"]
