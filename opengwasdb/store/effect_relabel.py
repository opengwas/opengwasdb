"""What a `rescale-effects` row says of its Analysis's effect labels and unknown case counts
(ADR 0128, spec §7b and §21.4).

A table may name any of the five label columns, on a row of any basis but `sample_size_only`.
A label a row states is set and a blank keeps what the release holds, so a label is
corrected by stating another. What the row ends with is held to the rules a build is held to
(`model.effect_labels`), so no run writes a release that `validate` then fails.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from opengwasdb.model.effect_labels import (
    EFFECT_LABEL_COLUMNS,
    LOG_SCALES,
    counts_marked_missing,
    effect_label_faults,
    unknown_labels,
)
from opengwasdb.model.enums import StoredEffectScale

COUNT_COLUMNS = ("n_cases", "n_controls")

#: In both count cells of a row that puts an Analysis on a log scale: its counts are not
#: known. Said, never left blank, so a count somebody forgot is still refused.
UNKNOWN_COUNT = "unknown"


def labels_after(row: Mapping[str, str], held: Mapping[str, str]) -> dict[str, str]:
    """All five labels as a row leaves them, or none where it states none: a run writes, and
    its line records, labels only for a row that sets one."""
    if not any(row.get(name, "") for name in EFFECT_LABEL_COLUMNS):
        return {}
    return {name: row.get(name, "") or held.get(name, "") for name in EFFECT_LABEL_COLUMNS}


def says_counts_unknown(row: Mapping[str, str], target: str, *, allowed: bool) -> bool:
    """Whether a row says its case counts are not known; refused for one count alone, for a
    target that is no log scale, and for a basis that computes from them (not ``allowed``)."""
    said = [row[name] == UNKNOWN_COUNT for name in COUNT_COLUMNS]
    if not any(said):
        return False
    if not (all(said) and allowed and target in LOG_SCALES):
        raise ValueError(
            f"{UNKNOWN_COUNT!r} counts are for undo_sd or label_only to a log scale, in both "
            f"{' and '.join(COUNT_COLUMNS)}"
        )
    return True


def require_coherent(held: Mapping[str, str], after: Mapping[str, str], *, uncounted: bool) -> None:
    """The row a run would write, held to a build's rules: its labels agree with each other
    and its scale, and, ``uncounted``, its `sample_size_kind` does not claim the counts."""
    written = {**held, **after}
    for fault in (*unknown_labels(written), *effect_label_faults(written)):
        raise ValueError(fault)
    if uncounted and not counts_marked_missing(written):
        raise ValueError(
            f"its counts are {UNKNOWN_COUNT}, but its sample_size_kind "
            f"{written.get('sample_size_kind', '')!r} does not say its sample size is another "
            "kind than cases and controls"
        )


def sides_labels(side: Mapping[str, Any]) -> frozenset[str]:
    """The label columns a line's `from` or `to` holds."""
    return frozenset(side) & frozenset(EFFECT_LABEL_COLUMNS)


def line_labels_agree(line: Mapping[str, Any], *, only: bool, never: bool) -> bool:
    """Whether a line's label columns are ones a run writes: all five or none, each a string,
    in agreement; there where its basis sets labels ``only`` or its scale becomes
    `source_units`, and not there where its basis ``never`` sets one."""
    was, now = line["from"], line["to"]
    labels = sides_labels(now)
    source_units = StoredEffectScale.SOURCE_UNITS.value
    entered = now["stored_effect_scale"] == source_units != was["stored_effect_scale"]
    if not labels:
        return not (only or entered)
    if never or labels != frozenset(EFFECT_LABEL_COLUMNS):
        return False
    if not all(isinstance(side[name], str) for side in (was, now) for name in labels):
        return False
    return not [*unknown_labels(now), *effect_label_faults(now)]


__all__ = [
    "COUNT_COLUMNS",
    "UNKNOWN_COUNT",
    "labels_after",
    "line_labels_agree",
    "require_coherent",
    "says_counts_unknown",
    "sides_labels",
]
