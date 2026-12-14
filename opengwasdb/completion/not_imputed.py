"""Analyses a completion leaves Observed-Only by name, each with its reason (#579).

The ancestry-match filter (ADR 0028, `ancestry_filter`) decides which Analyses a
completion imputes from each one's `assigned_ancestry`. The owner's ruling of 14 Dec
2026 adds one more reason not to: an Analysis whose `n` column counts studies has no
sample size that describes it, so it is not completed at all. `complete-hybrid
--not-imputed FILE` names such Analyses, each with its reason.

A named Analysis stays in the completed release with its observed cells only:
`completed_against` and `completion_reference_n` blank, no imputed cell. The release
records the names and reasons in both manifests' `provenance.completion.not_imputed`,
a list of `{analysis_id, reason}` in `analysis_index` order. That record is the stored
routing evidence `validate` reads (`validation.rules.completion`): without it an
ancestry-eligible Analysis with no imputed cell is what a broken filter looks like.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from opengwasdb.completion.ancestry_filter import derive_impute_analysis_ids

#: The key of `provenance.completion` that records the names and reasons.
NOT_IMPUTED_KEY = "not_imputed"


class NotImputedError(ValueError):
    """A `--not-imputed` list a completion cannot honour."""


def read_not_imputed(path: str | Path) -> dict[str, str]:
    """The `{analysis_id: reason}` object at ``path``, refused unless every id and reason
    is non-blank text: a name without a reason records nothing a reader can check."""
    try:
        named = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_once)
    except (OSError, ValueError) as exc:
        raise NotImputedError(f"--not-imputed {path}: {exc}") from exc
    if not isinstance(named, dict) or not named:
        raise NotImputedError(
            f"--not-imputed {path}: not a JSON object of analysis_id to reason, or empty"
        )
    return require_reasons(named, where=f"--not-imputed {path}")


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object, refused where it names a key twice: the second would replace the
    first unseen, a blank reason among them."""
    _refuse_duplicates([key for key, _value in pairs], where="--not-imputed")
    return dict(pairs)


def _refuse_duplicates(ids: Sequence[Any], *, where: str) -> None:
    seen: set[str] = set()
    twice: set[str] = set()
    for aid in ids:
        key = aid if isinstance(aid, str) else repr(aid)
        (twice if key in seen else seen).add(key)
    if twice:
        raise NotImputedError(
            f"{where} names {', '.join(map(repr, sorted(twice)))} more than once: each "
            "Analysis is left uncompleted once, for one reason"
        )


def require_reasons(named: Mapping[Any, Any], *, where: str) -> dict[str, str]:
    """``named``, each id and reason checked to be non-blank text."""
    unreasoned = sorted(
        str(aid) for aid, reason in named.items()
        if not isinstance(aid, str) or not aid.strip()
        or not isinstance(reason, str) or not reason.strip()
    )
    if unreasoned:
        raise NotImputedError(
            f"{where}: {', '.join(map(repr, unreasoned))} named with no reason; each "
            "Analysis left uncompleted records why"
        )
    return {str(aid): str(reason) for aid, reason in named.items()}


def impute_set(
    rows: Sequence[Mapping[str, str]], ancestry: str, named: Mapping[str, str]
) -> set[str]:
    """The Analyses to impute: those the ancestry filter matches (every one where no row
    carries an ancestry), less ``named``. Refused, by name, where ``named`` holds an id
    the source does not hold, or one the filter leaves out already, which would record a
    reason for nothing; and where nothing would be left to impute."""
    held = [row["analysis_id"] for row in rows]
    unheld = sorted(set(named) - set(held))
    if unheld:
        raise NotImputedError(
            f"--not-imputed names {', '.join(map(repr, unheld))}, which the source does "
            "not hold"
        )
    matched = derive_impute_analysis_ids(rows, ancestry)
    eligible = set(held) if matched is None else matched
    unmatched = sorted(set(named) - eligible)
    if unmatched:
        raise NotImputedError(
            f"--not-imputed names {', '.join(map(repr, unmatched))}, which the "
            f"{ancestry} panel's ancestry filter leaves uncompleted already (ADR 0028)"
        )
    imputed = eligible - set(named)
    if not imputed:
        raise NotImputedError(
            "--not-imputed leaves no Analysis to complete: a completed release with "
            "nothing completed is refused, as the ancestry filter refuses one (#98)"
        )
    return imputed


def not_imputed_record(
    rows: Iterable[Mapping[str, str]], named: Mapping[str, str]
) -> list[dict[str, str]]:
    """`provenance.completion.not_imputed`: each named Analysis's id and reason, in the
    rows' order (`analysis_index`)."""
    return [
        {"analysis_id": row["analysis_id"], "reason": named[row["analysis_id"]]}
        for row in rows if row["analysis_id"] in named
    ]


def recorded_not_imputed(completion: Mapping[str, Any]) -> dict[str, str]:
    """The `{analysis_id: reason}` a completion record names, empty where it names none;
    a record that is not a list of `{analysis_id, reason}` is refused."""
    record = completion.get(NOT_IMPUTED_KEY)
    if record is None:
        return {}
    if not isinstance(record, list) or not all(
        isinstance(entry, Mapping) and set(entry) == {"analysis_id", "reason"}
        for entry in record
    ):
        raise NotImputedError(
            f"provenance.completion.{NOT_IMPUTED_KEY} is not a list of "
            "{analysis_id, reason}"
        )
    where = f"provenance.completion.{NOT_IMPUTED_KEY}"
    _refuse_duplicates([entry["analysis_id"] for entry in record], where=where)
    return require_reasons(
        {entry["analysis_id"]: entry["reason"] for entry in record}, where=where,
    )
