"""Splice's `completion_reference_n` across #587's ruling (#579, ADR 0112 §4).

A 0.4.0 completion since #587's ruling (ADR 0116 decision 2, as amended 14 Dec 2026)
records each completed Analysis's reference N in `analyses.tsv`'s
`completion_reference_n`. One from before it records no column. Its reference N was
each Analysis's recorded `sample_size`, read as a number: the rule it applied, and the
value a reader falls back to where the column is absent (spec §12.2).

So when an Increment completed under the ruling is added to such a SOURCE, the spliced
`analyses.tsv` gains the column, and each kept row gets the reference N SOURCE's own
completion applied (`filled_value`): its `sample_size`, spelled as a completion spells
it, where it was completed (`completed_against` not blank); blank where it was not
completed, or where its `sample_size` is not a positive number, which a completion gives
no fills. Nothing is computed from the cells: the value is what SOURCE already implies.
The lineage entry names the rows filled (`lineage_record`).

The other way round, a SOURCE that records the column and an Increment that does not,
would leave the added rows blank, which reads as "not completed": refused by name
(`column_faults`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from opengwasdb.completion.r2_score import sample_size_reference_n
from opengwasdb.model.analyses import COMPLETION_REFERENCE_N, spell_reference_n

#: Where the filled value comes from, as the lineage entry records it.
FILLED_FROM = "sample_size"

_WHY = (
    "SOURCE was completed before #587's ruling and records no completion_reference_n; its "
    "completion's reference N was each Analysis's sample_size (ADR 0116 decision 2 before "
    "its 14 Dec 2026 amendment), so each kept completed row records that"
)


def fills_reference_n(
    source_fieldnames: Sequence[str], increment_fieldnames: Sequence[str], *, cpra: bool,
) -> bool:
    """Whether a splice fills the column for SOURCE's kept rows: a 0.4.0 SOURCE that
    records none, and an Increment that records it."""
    return (cpra and COMPLETION_REFERENCE_N not in source_fieldnames
            and COMPLETION_REFERENCE_N in increment_fieldnames)


def column_faults(
    source_fieldnames: Sequence[str], increment_fieldnames: Sequence[str],
) -> list[str]:
    """The reverse case, by name: SOURCE records the column and the Increment does not."""
    if COMPLETION_REFERENCE_N in source_fieldnames and (
        COMPLETION_REFERENCE_N not in increment_fieldnames
    ):
        return [
            f"analyses.tsv: SOURCE records {COMPLETION_REFERENCE_N} and the Increment does "
            "not, so its completed Analyses would be stated at no reference N; complete it "
            "with a version that records one (#587)"
        ]
    return []


def filled_value(row: Mapping[str, str]) -> str:
    """A kept row's reference N under the rule SOURCE's completion applied (module
    docstring): its `sample_size` where it was completed, else blank."""
    if not row.get("completed_against"):
        return ""
    n = sample_size_reference_n(row.get("sample_size"))
    return "" if n is None else spell_reference_n(n)


def spliced_fieldnames(
    source_fieldnames: Sequence[str], increment_fieldnames: Sequence[str],
    column: str = COMPLETION_REFERENCE_N,
) -> list[str]:
    """SOURCE's columns with ``column`` (the reference N's, unless named) where the
    Increment places it: after the nearest column before it that SOURCE holds too."""
    out = list(source_fieldnames)
    at = list(increment_fieldnames).index(column)
    before = [name for name in increment_fieldnames[:at] if name in out]
    out.insert(out.index(before[-1]) + 1 if before else len(out), column)
    return out


def filled_rows(rows: Sequence[Mapping[str, str]]) -> list[str]:
    """The kept rows the fill gives a value, by `analysis_id`."""
    return [row["analysis_id"] for row in rows if filled_value(row)]


def lineage_record(filled: Sequence[str]) -> dict[str, Any]:
    """The lineage entry's record of the fill (spec §2b)."""
    return {"filled_from": FILLED_FROM, "analyses": list(filled), "why": _WHY}
