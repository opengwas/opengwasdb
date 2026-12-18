"""A Hybrid's crossovers as a Dense pass writes them: in its band write, once (#593).

A crossover is a source Overflow association whose variant the completed Dense axis
holds (issue #99). The Hybrid selects them (`hybrid.complete`), once the Dense pass has
its axis; the Dense pass writes each in the band that holds its row, over whatever its
fills left there, before any plane of that band is written. Its Top-Hit Index and counts
are then built once, from the final cells, and every plane's shard is written once.

`CrossoverCells` is what the Hybrid hands the pass: each crossover's cell and its
observation. `Overwritten` is what the pass hands back: what the crossovers replaced, read
from the band's own codes before they were written, and the SEs they wrote, for the
Hybrid's records (`_publish_crossover_records`), the one owner of those.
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
class CrossoverCells:
    """Each crossover's Dense cell and observation, in row order.

    ``rows`` are completed-axis rows and ``columns`` Analysis indexes; ``z``, ``se`` and
    ``eaf`` are each observation's (``float32``, NaN where it holds none). ``n_columns``
    is each one's column of the completed `n` grid, -1 where it keeps no N there, and
    ``n`` its stored N (NaN where -1)."""

    rows: np.ndarray
    columns: np.ndarray
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    n_columns: np.ndarray
    n: np.ndarray

    @classmethod
    def of(
        cls, rows: np.ndarray, columns: np.ndarray, z: np.ndarray, se: np.ndarray,
        eaf: np.ndarray, n_columns: np.ndarray, n: np.ndarray,
    ) -> CrossoverCells:
        """The cells in row order; refused where one cell is given twice, since a cell
        holds one observation and the second would silently replace the first."""
        rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        lengths = {len(a) for a in (rows, columns, z, se, eaf, n_columns, n)}
        if len(lengths) != 1:
            raise CrossoverError(f"crossover cells of unequal lengths {sorted(lengths)}")
        order = np.lexsort((columns, rows))
        rows, columns = rows[order], columns[order]
        twice = (rows[1:] == rows[:-1]) & (columns[1:] == columns[:-1])
        if twice.any():
            k = int(np.flatnonzero(twice)[0])
            raise CrossoverError(
                f"two crossovers for Dense row {int(rows[k]):,}, analysis_index "
                f"{int(columns[k])}: a cell holds one observation"
            )
        held = np.asarray(n_columns, dtype=np.int64)[order]
        values = np.asarray(n, dtype=np.float64)[order]
        if (np.isfinite(values) != (held >= 0)).any():
            raise CrossoverError("a crossover's N and its n grid column disagree")
        def ordered(v: np.ndarray) -> np.ndarray:
            return np.asarray(v, dtype=np.float32)[order]

        return cls(rows, columns, ordered(z), ordered(se), ordered(eaf), held, values)

    def __len__(self) -> int:
        return len(self.rows)

    def within(self, r0: int, r1: int) -> slice:
        """The cells of rows ``[r0, r1)``: one band's."""
        return slice(
            int(np.searchsorted(self.rows, r0, side="left")),
            int(np.searchsorted(self.rows, r1, side="left")),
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


__all__ = ["CrossoverCells", "CrossoverError", "CrossoverSource", "Overwritten"]
