"""Which Analyses keep a per-variant N, and the N they keep (ADR 0117): the one judge.

An Analysis whose stored row N varies at all is `sample_size_scope=variant_level`
(`sample_size_scope_of`) and keeps that N; every other Analysis stores none. Every
layout's builder hands this module the N of the cells it stores, after normalisation and
admission (a row Admission drops, or a cell left out for its SE, takes its N with it), an
Analysis at a time and a component at a time, and keeps what it returns. A Dense build
has one component, its grid; a Hybrid two, its Dense Component and its Ragged Overflow,
judged together so that an Analysis whose Dense N is constant but whose Overflow N differs
varies (#586); a Ragged build one, its sequence.

Whether N varies is judged on the source's N, before rounding: 1000.1 and 1000.4 vary,
and store 1000 twice. A fractional N is then rounded to the nearest whole count, half to
even, and counted; an N below 1 is not a sample size, and stops the build, naming the
Analysis and the row. Nor is a column whose largest N is under 1% of the Analysis's
`sample_size` (`refuse_under_share`, #587): a count of studies (10 to 52 against
`sample_size`s of 14,000 to 1.9 million, GCST011071-011086) is whole and above 1. The
rounding, the refusals and the provenance block are this module's, so no layout holds a
second classifier, rounder or refusal.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np

from opengwasdb.model.analyses import Analysis, sample_size_scope_of
from opengwasdb.model.enums import SampleSizeScope

__all__ = [
    "NamedAnalysis",
    "SampleSizeJudgement",
    "SampleSizeSource",
    "StoredSampleSizes",
    "WholeSampleSizes",
    "judge_sample_sizes",
    "provenance_block",
    "provenance_entry",
    "refuse_below_one",
    "refuse_under_share",
    "refuse_unkept",
    "under_share",
    "varies",
    "whole_sample_sizes",
    "with_sample_size_scopes",
]


class NamedAnalysis(Protocol):
    """What the judge reads of an Analysis: its id, the `sample_size_scope` its manifest
    declares ("" where none), which its provenance entry records, and its `sample_size`
    ("" where none), which its largest N is held to (`refuse_under_share`)."""

    @property
    def analysis_id(self) -> str: ...

    @property
    def sample_size_scope(self) -> str: ...

    @property
    def sample_size(self) -> str: ...


@dataclass(frozen=True)
class SampleSizeSource:
    """Where one Analysis's N comes from: its source and the column its reader read N
    from, None where it has none; or why its N column is not a sample size, from the
    manifest's `sample_size_column_exclusion_reason`, "" where it is one."""

    source_file: str
    column: str | None = None
    exclusion_reason: str = ""


@dataclass(frozen=True)
class StoredSampleSizes:
    """One Analysis's N at the cells one component holds for it: ``rows``, their rows
    of that component (a Dense grid row, or an Overflow's or sequence's Variant Index),
    ascending, and ``n``, each one's N as its source reported it, NaN where it reported
    none."""

    rows: np.ndarray
    n: np.ndarray

    def __post_init__(self) -> None:
        if len(self.rows) != len(self.n):
            raise ValueError(f"{len(self.rows)} row(s) but {len(self.n)} N")
        if len(self.rows) > 1 and not bool(np.all(self.rows[1:] > self.rows[:-1])):
            raise ValueError("stored rows must be in row order, each once")

    @classmethod
    def at(cls, column: np.ndarray, cells: np.ndarray) -> StoredSampleSizes:
        """``column``'s N (one a row) at the rows ``cells`` marks stored."""
        rows = np.flatnonzero(cells)
        return cls(rows, np.asarray(column, dtype=np.float64)[rows])

    @classmethod
    def none(cls) -> StoredSampleSizes:
        """No stored cell: a component that holds none of the Analysis's rows."""
        return cls(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))

    @classmethod
    def sorted(cls, rows: np.ndarray, n: np.ndarray) -> StoredSampleSizes:
        """``rows``' N, in any order, put in row order."""
        order = np.argsort(rows, kind="stable")
        return cls(np.asarray(rows)[order], np.asarray(n, dtype=np.float64)[order])


@dataclass(frozen=True)
class WholeSampleSizes:
    """Sample sizes as whole counts (`whole_sample_sizes`), and what rounding them did."""

    values: np.ndarray
    #: How many present sizes were not whole, and the largest distance one moved.
    n_rounded: int
    max_rounding: float


def whole_sample_sizes(values: np.ndarray) -> WholeSampleSizes:
    """``values`` (NaN missing) rounded to the nearest whole count, half to even (`np.rint`).

    The one place a source's N is rounded (ADR 0117, spec §8): an effective N such
    as 63549.7 is stored as 63550, within 0.5 of the source's. `encode_sample_sizes` still
    refuses anything not whole, so nothing reaches a plane unrounded or rounded twice. A
    size below 1 is not a count to round; the caller refuses it, naming its row.
    """
    v = np.asarray(values, dtype=np.float64)
    rounded = np.rint(v)
    moved = np.abs(rounded - v)
    present = ~np.isnan(v)
    shifted = present & (moved > 0)
    return WholeSampleSizes(
        values=rounded,
        n_rounded=int(np.count_nonzero(shifted)),
        max_rounding=float(moved[shifted].max()) if shifted.any() else 0.0,
    )


@dataclass(frozen=True)
class SampleSizeJudgement:
    """What a build keeps of its Analyses' N: the flagged Analyses (`variant_level`), by
    `analysis_index` ascending; each one's stored rows, per component, and its whole
    counts there (NaN where the source reported none); and the `provenance.sample_size`
    block, None where there is nothing to say."""

    flagged: tuple[int, ...]
    rows: Mapping[int, tuple[np.ndarray, ...]]
    whole: Mapping[int, tuple[np.ndarray, ...]]
    provenance: dict[str, Any] | None


def judge_sample_sizes(
    stored: Mapping[int, Sequence[StoredSampleSizes]],
    analyses: Sequence[NamedAnalysis],
    sources: Mapping[str, SampleSizeSource],
    keys: Sequence[Sequence[str]],
) -> SampleSizeJudgement:
    """Judge every Analysis that read an N, over all its components together.

    ``stored`` holds, by `analysis_index`, one `StoredSampleSizes` per component (the
    same number for every Analysis); ``keys`` name each component's rows, for a refusal;
    ``sources`` give each Analysis's N source, by id. An N below 1 in any component
    refuses the build. An Analysis is flagged when its N varies across every row it
    stores, whichever component holds it, and then its N is rounded and recorded.
    """
    flagged: list[int] = []
    rows: dict[int, tuple[np.ndarray, ...]] = {}
    whole: dict[int, tuple[np.ndarray, ...]] = {}
    entries: list[dict[str, Any]] = []
    for index in sorted(stored):
        parts, analysis = tuple(stored[index]), analyses[index]
        _refuse_unjudgeable(parts, analysis.analysis_id, keys)
        refuse_under_share(parts, analysis)
        if varies(*(sizes.n for sizes in parts)):
            rounded = tuple(whole_sample_sizes(sizes.n) for sizes in parts)
            flagged.append(index)
            rows[index] = tuple(sizes.rows for sizes in parts)
            whole[index] = tuple(counts.values for counts in rounded)
            entries.append(provenance_entry(analysis, sources[analysis.analysis_id], rounded))
    return SampleSizeJudgement(
        tuple(flagged), rows, whole, provenance_block(entries, analyses, sources)
    )


def _refuse_unjudgeable(
    parts: Sequence[StoredSampleSizes], analysis_id: str, keys: Sequence[Sequence[str]]
) -> None:
    """Refuse an Analysis whose N covers other than one part per component, or holds an
    N below 1 in any component, named by ``keys``."""
    if len(parts) != len(keys):
        raise ValueError(
            f"Analysis {analysis_id!r} holds N for {len(parts)} component(s) of {len(keys)}"
        )
    for sizes, named in zip(parts, keys, strict=True):
        refuse_below_one(sizes, analysis_id, named)


def varies(*n: np.ndarray) -> bool:
    """Whether the source's N vary, before rounding, over every row an Analysis stores in
    any component: a row it has no cell at is no row of its own missing an N."""
    joined = np.concatenate([np.asarray(part, dtype=np.float64) for part in n]) if n else None
    return sample_size_scope_of(joined) is SampleSizeScope.VARIANT_LEVEL


def refuse_below_one(sizes: StoredSampleSizes, analysis_id: str, keys: Sequence[str]) -> None:
    """An N below 1 is no sample size, rounded or not (ADR 0117, spec §7a): the build
    stops, naming the row, unless the manifest says the column is not one."""
    below = np.flatnonzero(sizes.n < 1)
    if len(below):
        at = int(below[0])
        row = int(sizes.rows[at])
        raise ValueError(
            f"Analysis {analysis_id!r}: row {keys[row]} holds N {float(sizes.n[at])!r}, below "
            f"1, which is no sample size ({len(below)} such row(s)). If the column is not "
            "one, say so in the manifest's sample_size_column_exclusion_reason (ADR 0117)"
        )


#: The share of an Analysis's `sample_size` its largest stored N must reach to be a sample
#: size (#587, owner ruling of 14 December 2026).
MIN_SAMPLE_SIZE_SHARE = 0.01


def under_share(largest: float, sample_size: str) -> bool:
    """Whether ``largest``, an Analysis's largest stored N, is under 1% of its recorded
    ``sample_size``; never where that is blank, not a number, or not finite and positive."""
    try:
        recorded = float(sample_size)
    except ValueError:
        return False
    usable = bool(np.isfinite(recorded)) and recorded > 0
    return usable and largest < MIN_SAMPLE_SIZE_SHARE * recorded


def refuse_under_share(parts: Sequence[StoredSampleSizes], analysis: NamedAnalysis) -> None:
    """An N column whose largest N, over every component, is under 1% of the Analysis's
    `sample_size` is no sample size (#587): the build stops, naming the Analysis, its
    largest N and its `sample_size`, unless the manifest says the column is not one. An
    Analysis without a usable `sample_size`, or whose rows hold no N, is not judged."""
    present = [part.n[~np.isnan(part.n)] for part in parts]
    largest = max((float(n.max()) for n in present if n.size), default=None)
    if largest is not None and under_share(largest, analysis.sample_size):
        raise ValueError(
            f"Analysis {analysis.analysis_id!r}: its N column's largest N {largest:g} is "
            f"under 1% of its sample_size {analysis.sample_size}, so the column is no "
            "sample size (a count of studies, say). If the column is not one, say so in the "
            "manifest's sample_size_column_exclusion_reason (ADR 0117)"
        )


def provenance_block(
    entries: list[dict[str, Any]],
    analyses: Sequence[NamedAnalysis],
    sources: Mapping[str, SampleSizeSource],
) -> dict[str, Any] | None:
    """`provenance.sample_size`: the flagged Analyses' entries, and each Analysis whose
    manifest says its N column is not a sample size; None where there is neither."""
    excluded = [
        {"analysis_id": a.analysis_id, "reason": sources[a.analysis_id].exclusion_reason}
        for a in analyses
        if a.analysis_id in sources and sources[a.analysis_id].exclusion_reason
    ]
    return {"analyses": entries, "excluded": excluded} if entries or excluded else None


def provenance_entry(
    analysis: NamedAnalysis, source: SampleSizeSource, whole: Sequence[WholeSampleSizes]
) -> dict[str, Any]:
    """One flagged Analysis's `provenance.sample_size.analyses` entry (spec §8), over
    every component's rows. Its `declared_sample_size_scope` is the manifest's, which its
    rows override: null where the manifest declares none."""
    n_rows = sum(len(part.values) for part in whole)
    present = sum(int(np.count_nonzero(~np.isnan(part.values))) for part in whole)
    return {
        "analysis_id": analysis.analysis_id,
        "declared_sample_size_scope": analysis.sample_size_scope or None,
        "source_file": source.source_file,
        "column": source.column,
        "n_rows": n_rows,
        "n_missing": n_rows - present,
        "n_rounded": sum(part.n_rounded for part in whole),
        "max_rounding": max((part.max_rounding for part in whole), default=0.0),
    }


def with_sample_size_scopes(
    analyses: Sequence[Analysis], flagged: Collection[int]
) -> list[Analysis]:
    """Each Analysis's `sample_size_scope`: `variant_level` for one ``flagged`` (by
    `analysis_index`), `analysis_level` for every other (spec §8). `sample_size` is kept
    as given.

    What the stored N show decides, over a manifest's `analysis_level`, which a generator
    writes for every Analysis without reading its rows. A manifest's `variant_level` for
    an Analysis whose stored N do not vary is a claim no stored N would back, so the build
    stops rather than drop it or store it unbacked.
    """
    kept = set(flagged)
    unbacked = [
        a.analysis_id
        for index, a in enumerate(analyses)
        if a.sample_size_scope == SampleSizeScope.VARIANT_LEVEL.value and index not in kept
    ]
    if unbacked:
        raise ValueError(
            f"Analyses {', '.join(unbacked)} declare sample_size_scope=variant_level, but "
            "their stored rows hold no varying N for the Store to keep (ADR 0117)"
        )
    return [
        replace(
            analysis,
            sample_size_scope=(
                SampleSizeScope.VARIANT_LEVEL if index in kept
                else SampleSizeScope.ANALYSIS_LEVEL
            ).value,
        )
        for index, analysis in enumerate(analyses)
    ]


def refuse_unkept(flagged: Sequence[int], analysis_ids: Sequence[str], why: str) -> None:
    """Refuse a build whose Analyses ``flagged`` (by `analysis_index`, into
    ``analysis_ids``) hold a per-variant N it cannot keep, rather than drop the N: ``why``
    says what cannot keep it."""
    if flagged:
        ids = ", ".join(analysis_ids[index] for index in flagged)
        raise ValueError(f"Analyses {ids} hold a per-variant N, which {why}")
