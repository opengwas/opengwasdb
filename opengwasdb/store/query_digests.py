"""The Store Reader's query digests, opened the way opengwasdb opens a release (#475).

The digests live in `ogquery.digests`; this module re-exports its `__all__` and the few
names opengwasdb imports that `__all__` leaves out, each by an explicit import, and overrides
two functions. `ogquery` opens a release with the Store Reader alone, so a 0.2.x release is
refused for want of a Store Variant Table reader; opengwasdb has one. `release_answers` and
`release_digests` below default `query=` to `opengwasdb.query.query_store`, which plugs it in
(`variants.legacy_table`), and this is the only place that knows the default: the rewrite
proof (`store.rewrite`) and the tests that digest a 0.2.3 release call these.

It also holds the splice proof's two probes (ADR 0112 §8b, #521), which ogquery's question
set does not pose: `refused_analysis_ids`, that a dropped Analysis is refused as unknown and
never answered empty, and `present_alids`, that a pruned variant is absent.
"""

from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from ogquery import digests as _digests
from ogquery.digests import (
    CROSS_MACHINE_RTOL,
    RANGE_CELLS_ASKED,
    RANGE_QUESTIONS,
    RANGE_ROWS_ASKED,
    RESULT_ARRAY_NAMES,
    SECTIONS,
    VALUES,
    IncompleteResultError,
    QueryOpener,
    Question,
    Reference,
    adapter_name,
    array_differences,
    differences,
    digest_array,
    expects_refusal,
    narrowed_range_question,
    probed_alids,
    projected_arrays,
    query_shapes,
    questions,
    range_questions,
    readable_answer,
    readable_differences,
    readable_value,
    reference_of,
    refusal_questions,
    result_digests,
    unposed_range_questions,
    values_agree,
)


def _query_store(path: Path) -> Any:
    from opengwasdb.query import query_store

    return query_store(path)


def release_answers(
    path: str | Path,
    *,
    query: QueryOpener | None = None,
    readable: bool = True,
    reference: Reference | None = None,
) -> dict[str, Any]:
    """`ogquery.digests.release_answers`, opening the release with `query_store` unless
    `query` says otherwise."""
    return _digests.release_answers(
        path, query=query or _query_store, readable=readable, reference=reference
    )


def release_digests(
    path: str | Path, *, query: QueryOpener | None = None, reference: Reference | None = None
) -> dict[str, Any]:
    """`ogquery.digests.release_digests`, opening the release with `query_store` unless
    `query` says otherwise."""
    return _digests.release_digests(path, query=query or _query_store, reference=reference)


def refused_analysis_ids(
    path: str | Path, analysis_ids: list[str], *, query: QueryOpener | None = None
) -> list[str]:
    """Those of `analysis_ids` the release refuses as unknown, by `analysis()` and by
    `top_hits()`: a splice's probe that a dropped Analysis is refused and never answered
    empty (ADR 0112 §8b). An id either question answers is left out."""
    from ogquery.analyses import UnknownAnalysisError

    refused = []
    opened = (query or _query_store)(Path(path))
    try:
        for analysis_id in analysis_ids:
            asks = (
                lambda aid=analysis_id: opened.analysis(aid),
                lambda aid=analysis_id: opened.top_hits(analysis_id=aid),
            )
            if all(_refused_as_unknown(ask, UnknownAnalysisError) for ask in asks):
                refused.append(analysis_id)
    finally:
        opened.close()
    return refused


def _refused_as_unknown(ask: Any, unknown: type[Exception]) -> bool:
    try:
        ask()
    except unknown:
        return True
    return False


def present_alids(path: str | Path, alids: list[str]) -> list[str]:
    """Those of `alids` the release's shared axis holds, found in one vectorised search of
    its ALID index: a splice's probe that every pruned variant is absent, never present with
    no association (ADR 0112 §8b)."""
    from opengwasdb.store import open_store

    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        rows = axis.alid_index.search(alids) if alids else np.empty(0, dtype=np.int64)
    return [alid for alid, row in zip(alids, rows, strict=True) if row >= 0]


__all__ = [
    "CROSS_MACHINE_RTOL",
    "IncompleteResultError",
    "QueryOpener",
    "Question",
    "RANGE_CELLS_ASKED",
    "Reference",
    "RANGE_QUESTIONS",
    "RANGE_ROWS_ASKED",
    "RESULT_ARRAY_NAMES",
    "SECTIONS",
    "VALUES",
    "adapter_name",
    "array_differences",
    "differences",
    "digest_array",
    "expects_refusal",
    "narrowed_range_question",
    "present_alids",
    "probed_alids",
    "projected_arrays",
    "query_shapes",
    "questions",
    "range_questions",
    "readable_answer",
    "readable_differences",
    "readable_value",
    "reference_of",
    "refusal_questions",
    "refused_analysis_ids",
    "release_answers",
    "release_digests",
    "result_digests",
    "unposed_range_questions",
    "values_agree",
]
