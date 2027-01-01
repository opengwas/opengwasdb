"""A Store Release's `index.sqlite`, read: the named reads the engine makes of it (#473).

Format 0.2.x keeps a few facts in `index.sqlite`: the `metadata` table (the
`dense` layout recording among them), Reference Completion's
`completion_quality` rows, and, for a Store built before the rsid index, the
`variant_aliases` table. From 0.3.0 only `completion_quality` is left, and only a
Reference-Completed release carries the file (ADR 0102, #471): `metadata` and
`variant_aliases` are read here for a 0.2 release alone. The Store Reader may not
import sqlite3 (#464), so, like the 0.2.x Store Variant Table
(`opengwasdb.variants.legacy_table`), these reads live beside it as its SQLite
implementation, and count as the Store Reader (#473 ruling 1): the validator and the
observed-view check ask for them here, by what they return, and no other read module
opens `index.sqlite`.
Writing it -- the schema, metadata and quality rows a build or a completion
writes -- is `opengwasdb.index.sqlite`'s and the writers'. #476 removes SQLite
from every read path.

The index is opened read-only, by the one read-only opener the alias lookup also
uses (`opengwasdb.variants.legacy_table.open_index_read_only`), with rows as
`sqlite3.Row` as the readers before it had them: what a read returns, and what a
missing table or column raises (`UnreadableIndex`), are as they were, and a read
never creates a missing index (#334).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Any

from opengwasdb.index.sqlite import get_metadata
from opengwasdb.store_reader.release import release_paths
from opengwasdb.variants.legacy_table import open_index_read_only

#: What a read of a table or column the index lacks raises: sqlite3's own error,
#: named here so a caller can catch it without importing sqlite3.
UnreadableIndex = sqlite3.OperationalError

#: The `completion_quality` columns a count of its rows reads, in this order.
QUALITY_COUNTS = ("analysis_index", "block_id", "n_imputed", "n_missing")
#: The same, and the targets each row skipped below its Analysis's observed MAF floor, in a
#: 0.4.0 completion's table (#565).
QUALITY_FLOORED_COUNTS = (*QUALITY_COUNTS, "n_below_floor")
#: The `completion_quality` columns that say which blocks it records.
QUALITY_BLOCKS = ("analysis_index", "block_id")


class ReleaseIndex:
    """The `index.sqlite` of the release at `release`, open for reading.

    A context manager: leaving it closes the connection.
    """

    def __init__(self, release: str | Path) -> None:
        self._connection = open_index_read_only(release_paths(Path(release))["index"])

    def __enter__(self) -> ReleaseIndex:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    def names(self, *, tables_only: bool) -> set[str]:
        """The named objects the index holds: its tables, or with `tables_only` false
        its indexes and views as well."""
        query = "SELECT name FROM sqlite_master"
        if tables_only:
            query += " WHERE type='table'"
        return {row[0] for row in self._connection.execute(query)}

    def metadata(self, key: str, default: Any = None) -> Any:
        """One `metadata` value, decoded, or `default` when the index records none."""
        return get_metadata(self._connection, key, default=default)

    def completion_quality_columns(self) -> set[str]:
        """The columns `completion_quality` has; empty when there is no such table."""
        return {
            row[1]
            for row in self._connection.execute("PRAGMA table_info(completion_quality)").fetchall()
        }

    def completion_quality_definitions(self) -> dict[str, tuple[Any, ...]]:
        """Each `completion_quality` column's definition by name: type, whether it is NOT
        NULL, default, place in the primary key, and 0 unless it is hidden or generated.
        In the order `completion_quality_copy`'s rows hold them; empty with no such table."""
        return {
            str(row[1]): tuple(row[2:7])
            for row in self._connection.execute("PRAGMA table_xinfo(completion_quality)")
        }

    def completion_quality_checks(self) -> bool:
        """Whether `completion_quality` carries a CHECK, which no column definition shows."""
        found = self._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='completion_quality' "
            "AND sql LIKE '%CHECK%'").fetchone()
        return found is not None

    def completion_quality_rows_outside(self, n_analyses: int) -> int:
        """How many `completion_quality` rows name an Analysis outside ``[0, n_analyses)``."""
        count: int = self._connection.execute(
            "SELECT COUNT(*) FROM completion_quality "
            "WHERE analysis_index < 0 OR analysis_index >= ?",
            (n_analyses,),
        ).fetchone()[0]
        return count

    def completion_quality_audit_faults(self, methods: tuple[str, ...]) -> dict[str, int]:
        """How many `completion_quality` rows break the audit columns' rules (#587): a
        negative `n_observed`; a `r2_pred_scoring` none of ``methods``; a row with imputed
        cells that names no scoring method; and one naming a method that imputed none
        from fewer than one observed tag."""
        marks = ", ".join("?" for _ in methods)
        query = (
            "SELECT "
            "SUM(n_observed < 0), "
            f"SUM(r2_pred_scoring IS NOT NULL AND r2_pred_scoring NOT IN ({marks})), "
            "SUM(n_imputed > 0 AND r2_pred_scoring IS NULL), "
            "SUM(r2_pred_scoring IS NOT NULL AND n_observed < 1) "
            "FROM completion_quality"
        )
        row = self._connection.execute(query, methods).fetchone()
        names = ("negative n_observed", "unknown r2_pred_scoring",
                 "imputed cells with no r2_pred_scoring", "scored with no observed tag")
        return {name: int(count or 0) for name, count in zip(names, row, strict=True)}

    def completion_quality(
        self, columns: tuple[str, ...] = QUALITY_COUNTS
    ) -> list[tuple[Any, ...]]:
        """Every `completion_quality` row's `columns`, the values as stored.

        `columns` is `QUALITY_COUNTS` -- what a count of the rows needs -- or
        `QUALITY_BLOCKS`, which reads only the two key columns, so a table missing
        a count column still says which blocks it records. `UnreadableIndex` when
        the table, or one of the columns, is not there.
        """
        if columns not in (QUALITY_COUNTS, QUALITY_FLOORED_COUNTS, QUALITY_BLOCKS):
            raise ValueError(
                f"completion_quality reads {QUALITY_COUNTS}, {QUALITY_FLOORED_COUNTS} or "
                f"{QUALITY_BLOCKS}"
            )
        query = f"SELECT {', '.join(columns)} FROM completion_quality"
        return [tuple(row) for row in self._connection.execute(query)]

    def completion_quality_copy(self) -> tuple[list[str], list[tuple[Any, ...]]]:
        """`completion_quality` as a copy of it needs it: the statements that create the
        table and its indexes, table first, and every row, as stored. Empty when there is
        no such table. What `ogdb rewrite-release` keeps of a 0.2 index (#471)."""
        statements = [
            str(row[0])
            for row in self._connection.execute(
                "SELECT sql FROM sqlite_master WHERE tbl_name='completion_quality' "
                "AND sql IS NOT NULL ORDER BY type='index', name"
            )
        ]
        if not statements:
            return [], []
        rows = [tuple(row) for row in self._connection.execute("SELECT * FROM completion_quality")]
        return statements, rows

    def variant_aliases(self) -> list[tuple[Any, Any]]:
        """Every `variant_aliases` row as ``(alias, variant_index)``, the values as
        stored. `UnreadableIndex` when there is no such table."""
        return [
            (row["alias"], row["variant_index"])
            for row in self._connection.execute(
                "SELECT alias, variant_index FROM variant_aliases"
            ).fetchall()
        ]
