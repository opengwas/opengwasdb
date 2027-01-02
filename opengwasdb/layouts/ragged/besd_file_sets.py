"""The table of BESD file sets one Ragged build reads together (ADR 0130).

A tab-separated file, one row a file set, whose header names:

* `besd_prefix`: the file set's path without its extension, as `build-ragged-besd` takes one;
* `tissue`: what its probes were measured in, which each of its Analysis ids carries
  (``<probe>::<tissue>``), so two sets' measurements of one probe are two Analyses;
* `indel_references`: optional, its indel reference table (ADR 0129); blank for none.

A relative path is the table's folder's. Another column is refused: a misspelt
`indel_references` would otherwise drop every indel of every set, saying nothing.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from opengwasdb.readers.besd import besd_member_files

FILE_SET_COLUMNS = ("besd_prefix", "tissue")
_INDELS = "indel_references"


class BesdFileSetError(ValueError):
    """A table of file sets, or one file set of it, that no Store can be built from."""


@dataclass(frozen=True)
class BesdFileSet:
    """One file set of a build of several."""

    prefix: Path
    tissue: str
    indel_references: Path | None = None

    def __str__(self) -> str:
        return f"BESD file set {self.prefix} (tissue {self.tissue!r})"


def read_file_sets(path: str | Path) -> list[BesdFileSet]:
    """The file sets ``path`` names, in its order, each one's files checked to be there."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t", strict=True)
        _require_columns(path, list(reader.fieldnames or []))
        sets = [_file_set(path, reader.line_num, row) for row in reader]
    if not sets:
        raise BesdFileSetError(f"{path} names no BESD file set")
    _refuse_repeats(path, sets)
    return sets


def _require_columns(path: Path, names: list[str]) -> None:
    allowed = (*FILE_SET_COLUMNS, _INDELS)
    missing = [name for name in FILE_SET_COLUMNS if name not in names]
    unknown = [name for name in names if name not in allowed]
    if missing or unknown or len(set(names)) != len(names):
        raise BesdFileSetError(
            f"{path}: its header is {names}; a table of BESD file sets names "
            f"{' and '.join(FILE_SET_COLUMNS)}, and may name {_INDELS}, each once"
        )


def _cells(table: Path, line: int, row: dict[str, str | None]) -> dict[str, str]:
    """A row's cells by column, trimmed: one for each, and no required one blank."""
    if None in row or None in row.values():
        raise BesdFileSetError(f"{table}:{line}: its cells are not one for each column")
    cells = {name: (value or "").strip() for name, value in row.items()}
    blank = [name for name in FILE_SET_COLUMNS if not cells[name]]
    if blank:
        raise BesdFileSetError(f"{table}:{line}: {blank[0]} is blank")
    return cells


def _file_set(table: Path, line: int, row: dict[str, str | None]) -> BesdFileSet:
    cells = _cells(table, line, row)
    indels = cells.get(_INDELS, "")
    named = table.parent / indels if indels else None
    prefix = table.parent / cells["besd_prefix"]
    for file in (*besd_member_files(prefix), *([named] if named else [])):
        _require_file(table, line, file)
    return BesdFileSet(prefix, cells["tissue"], named)


def _require_file(table: Path, line: int, file: Path) -> None:
    if not file.is_file():
        raise BesdFileSetError(f"{table}:{line}: {file} is not a file")


def _refuse_repeats(table: Path, sets: list[BesdFileSet]) -> None:
    """One file set under two tissues would store its associations twice, once under a
    tissue they were not measured in."""
    seen: dict[Path, BesdFileSet] = {}
    for file_set in sets:
        first = seen.setdefault(file_set.prefix.resolve(), file_set)
        if first is not file_set:
            raise BesdFileSetError(f"{table}: {first} is named again as {file_set}")
