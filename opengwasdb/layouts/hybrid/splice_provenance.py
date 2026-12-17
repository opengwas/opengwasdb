"""The provenance records a splice holds to their writers' shapes (ADR 0112 §4, #597).

`splice_add.refuse_unsupported_provenance` is the one check planning and writing share;
this module is what it reads beyond its own registries:

- **An explicit `analysis_index`**, wherever it sits, in a mapping or a list's records,
  lineage included: an index is valid only in its own release (ADR 0112 §2, spec §2b), no
  writer records one in `provenance`, and no renumbering reaches one, so it is refused.
- **`sample_size_repair`**, as `repair-sample-sizes` writes it (`_repair_record`): its
  `flagged` ids and one line per Analysis it examined (`AnalysisRepair.record`), sparse,
  each with the writer's keys, a written outcome and non-negative integer counters, each
  naming a distinct Analysis of its release, and the flagged ids those whose outcome is
  `flagged`, in their order. An Increment is built with its N and holds none.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from opengwasdb.store.sample_size_repair import OUTCOMES, RECORD_COUNTERS, UNRECORDED

#: The provenance block `repair-sample-sizes` writes.
REPAIR = "sample_size_repair"

#: The keys of each line, as `AnalysisRepair.record` writes them.
_LINE_KEYS = frozenset({"analysis_id", "outcome", *RECORD_COUNTERS})

#: The outcomes a line can hold: every one but the Analyses the repair did not examine.
_LINE_OUTCOMES = tuple(outcome for outcome in OUTCOMES if outcome != UNRECORDED)


def explicit_indices(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """The path of each mapping under ``value`` that names an `analysis_index`, through
    mappings and lists alike (a list's item is `[i]`)."""
    if isinstance(value, Mapping):
        if "analysis_index" in value:
            yield path
        for key, item in value.items():
            yield from explicit_indices(item, (*path, str(key)))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from explicit_indices(item, (*path, f"[{i}]"))


def repair_faults(record: Any, ids: Sequence[str]) -> list[str]:
    """What ``record``, a release's `sample_size_repair`, holds that its writer does not
    write, for a release of the Analyses ``ids``: nothing where it is the writer's."""
    faults = _shape_faults(record)
    if faults:
        return faults
    lines, flagged = record["analyses"], record["flagged"]
    named = [line["analysis_id"] for line in lines]
    return [*_id_faults(f"{REPAIR}/analyses", named, ids),
            *_id_faults(f"{REPAIR}/flagged", flagged, ids),
            *_flag_faults(flagged, lines)]


def _shape_faults(record: Any) -> list[str]:
    """Where ``record`` is not the writer's block of `flagged` and `analyses` lists, each
    line as `AnalysisRepair.record` writes it."""
    if not isinstance(record, Mapping):
        return [f"{REPAIR} is {record!r:.80}, not the record repair-sample-sizes writes"]
    faults = [f"{REPAIR} holds no {key} list" for key in ("analyses", "flagged")
              if not isinstance(record.get(key), list)]
    return faults or [
        f"{REPAIR}/analyses[{i}] {line!r:.120} is not a line repair-sample-sizes writes: "
        "the writer's keys, a written outcome, non-negative integer counters"
        for i, line in enumerate(record["analyses"]) if not _written_line(line)]


def _written_line(line: Any) -> bool:
    return (isinstance(line, Mapping) and set(line) == _LINE_KEYS
            and isinstance(line["analysis_id"], str) and line["outcome"] in _LINE_OUTCOMES
            and all(type(line[counter]) is int and line[counter] >= 0
                    for counter in RECORD_COUNTERS))


def _id_faults(where: str, named: Sequence[Any], ids: Sequence[str]) -> list[str]:
    """Each id ``named`` twice, and each that is not one of the release's Analyses."""
    twice = sorted({str(aid) for aid in named if named.count(aid) > 1})
    unheld = sorted({repr(aid) for aid in named if aid not in set(ids)})
    return [
        *([f"{where} names {twice} more than once"] if twice else []),
        *([f"{where} names [{', '.join(unheld)}], none of SOURCE's Analyses"] if unheld else []),
    ]


def _flag_faults(flagged: Sequence[Any], lines: Sequence[Mapping[str, Any]]) -> list[str]:
    """The flagged ids, unless they are the lines whose outcome is `flagged`, in order."""
    expected = [line["analysis_id"] for line in lines if line["outcome"] == "flagged"]
    if list(flagged) == expected:
        return []
    return [f"{REPAIR}/flagged {list(flagged)!r:.120} is not the lines whose outcome is "
            f"flagged, {expected!r:.120}"]


__all__ = ["REPAIR", "explicit_indices", "repair_faults"]
