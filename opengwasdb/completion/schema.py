"""The ``completion_quality`` SQLite schema shared by Dense and Ragged Reference
Completion (issue #22) and checked by the validator -- one definition instead
of three independently typed-out copies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

COMPLETION_QUALITY_COLUMNS = frozenset(
    {"analysis_index", "block_id", "pearson_r", "n_imputed", "n_missing"}
)

#: The column a 0.4.0 completion's table adds: the targets each (Analysis, block) skipped
#: as rarer in the panel than the Analysis's observed MAF floor (#565, spec §12.2). A 0.3
#: table has none, so a 0.3 completion's `index.sqlite` is unchanged.
N_BELOW_FLOOR = "n_below_floor"

#: A Hybrid Dense Component's `provenance.completion.crossover_overwritten` (spec §12): per
#: Analysis, the attempts its crossover overwrote, as `hybrid.complete` writes them, and
#: written nowhere else. A scored (0.4.0) completion adds `N_BELOW_FLOOR` (#565).
CROSSOVER_OVERWRITTEN = "crossover_overwritten"
CROSSOVER_PARTS = ("n_imputed", "n_missing")


def crossover_parts(*, scored: bool) -> tuple[str, ...]:
    """The counts a crossover record holds: `CROSSOVER_PARTS`, and `N_BELOW_FLOOR` where
    the completion scored its fills (`r2_pred`, 0.4.0)."""
    return (*CROSSOVER_PARTS, N_BELOW_FLOOR) if scored else CROSSOVER_PARTS


@dataclass(frozen=True)
class CompletionQualityRollup:
    """One Analysis's completion-rollup columns, named rather than positional
    so Dense/Ragged's differing use of ``n_missing_total`` (see
    ``completion_quality_rollup`` below) can't be mixed up by index."""

    median_pearson_r: str
    n_imputed_total: str
    n_missing_total: str
    #: The sum of its blocks' `n_below_floor`; None where the table has no such column.
    n_below_floor_total: str | None = None

CREATE_COMPLETION_QUALITY_SQL = """
    CREATE TABLE completion_quality (
        analysis_index INTEGER NOT NULL,
        block_id       TEXT    NOT NULL,
        pearson_r      REAL,
        n_imputed      INTEGER NOT NULL,
        n_missing      INTEGER NOT NULL,
        PRIMARY KEY (analysis_index, block_id)
    )
"""

#: The columns a 0.4.0 completion's table adds from #587, so every (Analysis, block) can be
#: audited: the observed tags its fit was given, and how its fills' r2_pred was scored
#: (`checkpoint.SCORING_METHODS`; NULL where none was). A table written before has neither.
N_OBSERVED = "n_observed"
R2_PRED_SCORING = "r2_pred_scoring"

#: A 0.4.0 completion's table: the same, and `N_BELOW_FLOOR`, `N_OBSERVED` and
#: `R2_PRED_SCORING` after the counts.
CREATE_FLOORED_COMPLETION_QUALITY_SQL = CREATE_COMPLETION_QUALITY_SQL.replace(
    "n_missing      INTEGER NOT NULL,",
    f"n_missing      INTEGER NOT NULL,\n        {N_BELOW_FLOOR}  INTEGER NOT NULL,"
    f"\n        {N_OBSERVED}     INTEGER NOT NULL,\n        {R2_PRED_SCORING} TEXT,",
)


def create_completion_quality_table(connection: Any, *, floored: bool = False) -> None:
    """The table, with `N_BELOW_FLOOR` where the completion floors its targets (0.4.0)."""
    connection.execute(
        CREATE_FLOORED_COMPLETION_QUALITY_SQL if floored else CREATE_COMPLETION_QUALITY_SQL
    )


def has_floor_column(connection: Any) -> bool:
    """Whether the connection's `completion_quality` counts targets below the floor."""
    columns = connection.execute("PRAGMA table_info(completion_quality)").fetchall()
    return any(row[1] == N_BELOW_FLOOR for row in columns)


def completion_quality_rollup(
    connection: Any, n_analyses: int, *, imputed: np.ndarray, missing: np.ndarray
) -> dict[int, CompletionQualityRollup]:
    """Per-Analysis completion-rollup columns: the LD-block-by-Analysis
    ``completion_quality`` table's median Pearson r (issue #22) -- the large,
    fine-grained table stays SQLite-only per ADR 0030; only this rollup travels
    into ``analyses.tsv`` -- and the counts the release holds.

    A quality row is one block's attempts, so a cell two overlapping blocks attempt is
    in both rows and the rows' sums are not the Analysis's totals. ``imputed`` and
    ``missing`` (per Analysis) are required: the cells the layout counted where it wrote
    them, the totals `analyses.tsv` declares (#362). Dense's missing count is its
    off-panel cells (variants never attempted), Ragged's the rows it holds no value at.
    """
    per_analysis_r: dict[int, list[float]] = {}
    for row in connection.execute(
        "SELECT analysis_index, pearson_r FROM completion_quality WHERE pearson_r IS NOT NULL"
    ):
        per_analysis_r.setdefault(int(row["analysis_index"]), []).append(float(row["pearson_r"]))
    below = below_floor_totals(connection, n_analyses)
    rollup: dict[int, CompletionQualityRollup] = {}
    for idx in range(n_analyses):
        r_values = per_analysis_r.get(idx, [])
        median_r = f"{float(np.median(r_values)):.6g}" if r_values else ""
        rollup[idx] = CompletionQualityRollup(
            median_pearson_r=median_r,
            n_imputed_total=str(int(imputed[idx])),
            n_missing_total=str(int(missing[idx])),
            n_below_floor_total=None if below is None else str(int(below[idx])),
        )
    return rollup


def below_floor_totals(connection: Any, n_analyses: int) -> np.ndarray | None:
    """Per Analysis, the sum of its blocks' `n_below_floor`; None for a table without it.

    A sum of attempts, like the rows themselves: a target two overlapping blocks both skip is
    counted by each, though a shared endpoint only by the block that owns it (ADR 0072). No
    cell records a skip, so no count of cells can stand in for it."""
    if not has_floor_column(connection):
        return None
    totals = np.zeros(n_analyses, dtype=np.int64)
    for row in connection.execute(
        f"SELECT analysis_index, SUM({N_BELOW_FLOOR}) FROM completion_quality "
        "GROUP BY analysis_index"
    ):
        totals[int(row[0])] = int(row[1])
    return totals
