"""The A/T and C/G audit: an Analysis whose palindromic SNVs were lifted without their strand.

Where GRCh38 runs against GRCh37 (`opengwasdb.variants.strand_turns`) a lift that loses the
strand leaves an A/T or C/G SNV's effect on the other allele, and nothing in its alleles
says so (ADR 0127). Its frequency does: it reads as one minus the panel's. A release built
before its reader settled such rows from their neighbours holds thousands of them, and the
few source files whose neighbours mislead leave some after it.

The rule counts, per Analysis, the observed A/T and C/G SNVs in those stretches whose
frequency fits the panel's (`eaf_reference`), and those that fit one minus it, and flags an
Analysis with more than 5% of the second. A panel frequency within 0.15 of a half tells
the two apart too poorly to count, and so does one that fits neither. What it cannot judge
it does not flag: an Analysis whose source gave no frequency, whose own is the panel's. A
release in which it can judge no SNV by a study's own frequency, such as one with no
`eaf_reference`, is skipped.

It counts them per variant too, over the Analyses with a frequency of their own, and flags
one that most of 20 or more hold on the other allele. A fault of the place, not of the file,
puts a few variants wrong in most Analyses, and is too few in any one to be 5% of it: engine
0.57.1 turned 8 SNVs that were right in 60 to 98% of OGS-00032's Analyses, none of which
passed 5%. This names the 3 of them whose panel frequency is one it judges by. Less than
most is what the sources hold: one consortium's files have the same few SNVs on the other
allele, in up to 40% of a Store's judged Analyses.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from opengwasdb.model.enums import EafSource
from opengwasdb.store_reader.panel_axis import AnyVariantAxis
from opengwasdb.validation.rule import Kind, Rule, Skip, Target
from opengwasdb.validation.rules.associations import VALUES_AFTER
from opengwasdb.validation.rules.release import FoldByFormat
from opengwasdb.validation.rules.z_plausibility import analysis_ids, release_total
from opengwasdb.validation.scans import ASSOCIATIONS, SCAN_NAME, Block, per_variant
from opengwasdb.variants.strand_turns import CHROMOSOMES, SPAN, grch38

__all__ = [
    "MAX_SHARE_SWAPPED", "MAX_VARIANT_SHARE", "MIN_JUDGED", "RULE", "RULES", "Counts",
    "turned_palindromes",
]

RULE = "associations.palindrome_strand"
#: The largest share of an Analysis's judged SNVs that may fit the other allele. Sound
#: Analyses have up to 2%, from variants the panel and the study disagree on.
MAX_SHARE_SWAPPED = 0.05
#: The largest share of a variant's judged Analyses that may hold it on the other allele. No
#: variant of the six published Stores lifted with their strand has 5%, of 2,422 judged.
MAX_VARIANT_SHARE = 0.5
#: Fewest judged SNVs an Analysis is flagged on, and Analyses a variant is.
MIN_JUDGED = 20
#: How many flagged variants the message names.
_NAMED = 20
#: How near a frequency must be to the panel's, or to one minus it, to fit.
FITS_WITHIN = 0.15

_REFERENCE = "eaf_reference"
_PALINDROMES = frozenset({"AT", "TA", "CG", "GC"})
_FITS, _SWAPPED = range(2)
_WAITING = "palindrome_strand/first_component"


def turned_palindromes(axis: AnyVariantAxis) -> np.ndarray:
    """The rows of ``axis`` holding an A/T or C/G SNV in a stretch GRCh38 turned round."""
    turns = grch38()
    found = [
        np.asarray(axis.range_indices(
            CHROMOSOMES[start // SPAN], int(start % SPAN), int(end % SPAN)
        ), dtype=np.int64)
        for start, end in zip(turns.starts, turns.ends, strict=True)
    ]
    rows = np.unique(np.concatenate(found))
    identity = axis.identity_by_indices(rows, expect_space=axis.index_space)
    first, second = ("ref", "alt") if axis.keys_are_cpra else ("effect_allele", "other_allele")
    pairs = zip(identity[first].tolist(), identity[second].tolist(), strict=True)
    held: np.ndarray = rows[np.array([a + b in _PALINDROMES for a, b in pairs], dtype=bool)]
    return held


def _judged_rows(target: Target) -> np.ndarray:
    """The rows this target's component is judged on: those whose panel frequency tells one
    allele from the other."""

    def read() -> np.ndarray:
        rows = turned_palindromes(target.variant_axis)
        with np.errstate(invalid="ignore"):
            told = np.abs(per_variant(target, _REFERENCE)[rows] - 0.5) > FITS_WITHIN
        judged: np.ndarray = rows[told]
        return judged

    return target.remember("palindrome_strand/rows", read, until=SCAN_NAME)


@dataclass(frozen=True)
class Counts:
    """The judged cells that fit the panel and those on the other allele, a row each: per
    Analysis, and per variant of ``rows``, the component's rows that some cell judged. It
    holds only those, so a block hands back what it touched, and names them, so judging it
    reads nothing again."""

    by_analysis: np.ndarray
    rows: np.ndarray
    by_variant: np.ndarray

    def __add__(self, other: Counts) -> Counts:
        rows, at = np.unique(np.concatenate([self.rows, other.rows]), return_inverse=True)
        by_variant = np.zeros((2, len(rows)), dtype=np.int64)
        parts = np.concatenate([self.by_variant, other.by_variant], axis=1)
        for kind in (_FITS, _SWAPPED):
            np.add.at(by_variant[kind], at, parts[kind])
        return Counts(self.by_analysis + other.by_analysis, rows, by_variant)


def _no_variant(by_analysis: np.ndarray) -> Counts:
    return Counts(by_analysis, np.empty(0, dtype=np.int64), np.empty((2, 0), dtype=np.int64))


_ZERO = _no_variant(np.zeros((2, 1), dtype=np.int64))


def _measure(target: Target, block: Block) -> Counts:
    by_analysis = np.zeros((2, block.n_analyses), dtype=np.int64)
    if block.eaf is None or _REFERENCE not in target.group:
        return _no_variant(by_analysis)
    rows = _judged_rows(target)
    if block.variant is not None:
        at = np.flatnonzero(np.isin(block.variant, rows))
        rows, which = np.unique(block.variant[at], return_inverse=True)
    else:
        first = block.offset // block.n_analyses
        rows = rows[slice(*np.searchsorted(rows, (first, first + block.rows)))]
        at, which = rows - first, np.arange(len(rows))
    if not len(at):
        return _no_variant(by_analysis)
    by_variant = np.zeros((2, len(rows)), dtype=np.int64)
    panel = per_variant(target, _REFERENCE)[rows[which]]
    panel = panel if block.analysis is not None else panel[:, None]
    eaf = np.where(block.observed[at], block.eaf[at], np.nan)
    own = _own(target, block.n_analyses)
    for kind, expected in ((_FITS, panel), (_SWAPPED, 1 - panel)):
        fits = np.abs(eaf - expected) < FITS_WITHIN
        if block.analysis is not None:
            analysis = block.analysis[at]
            by_analysis[kind] = np.bincount(analysis[fits], minlength=block.n_analyses)
            by_variant[kind] = np.bincount(which[fits & own[analysis]], minlength=len(rows))
        else:
            by_analysis[kind] = fits.sum(axis=0)
            by_variant[kind] = fits[:, own].sum(axis=1)
    held = by_variant.any(axis=0)
    return Counts(by_analysis, rows[held], by_variant[:, held])


def _own(target: Target, n_analyses: int) -> np.ndarray:
    """Per Analysis, whether its frequencies are its study's own."""

    def read() -> np.ndarray:
        own = np.ones(n_analyses, dtype=bool)
        own[[i for i in _borrowed(target) if i < n_analyses]] = False
        return own

    return target.remember("palindrome_strand/own", read, until=SCAN_NAME)


def _borrowed(target: Target) -> set[int]:
    """The Analyses whose frequencies are a panel's, so fit it whatever their effects are."""
    return {
        int(row["analysis_index"]) for row in target.outer_release().analyses.rows
        if row.get("eaf_source") == EafSource.REFERENCE_PANEL.value
        and row.get("analysis_index", "").isdigit()
    }


def _judge(target: Target, counts: Counts) -> Iterator[str]:
    """The component's variants, then the release's Analyses, over a Hybrid's components."""
    yield from _variants(target, counts.rows, counts.by_variant)
    yield from _analyses(target, counts.by_analysis)


def _variants(target: Target, rows: np.ndarray, counts: np.ndarray) -> Iterator[str]:
    judged = counts.sum(axis=0)
    share = counts[_SWAPPED] / np.maximum(judged, 1)
    flagged = np.flatnonzero((judged >= MIN_JUDGED) & (share > MAX_VARIANT_SHARE))
    if not len(flagged):
        return
    worst = flagged[np.argsort(-share[flagged], kind="stable")][:_NAMED]
    axis = target.variant_axis
    identity = axis.identity_by_indices(rows[worst], expect_space=axis.index_space)
    places = zip(identity["chromosome"].tolist(), identity["position"].tolist(), strict=True)
    named = "; ".join(
        f"{chromosome}:{position}: {counts[_SWAPPED, i]:,} of {judged[i]:,}"
        for (chromosome, position), i in zip(places, worst.tolist(), strict=True)
    )
    yield (
        f"{len(flagged)} A/T and C/G SNV(s) in {target.label} are probably on the other allele "
        "in most Analyses: where GRCh38 runs against GRCh37, more than "
        f"{MAX_VARIANT_SHARE:.0%} of those the panel's frequency can judge fit one minus it: "
        f"{named}{'; ...' if len(flagged) > _NAMED else ''}. A fault of the place, not of one "
        "source: their strand was settled wrongly there (ADR 0127)"
    )


def _analyses(target: Target, counts: np.ndarray) -> Iterator[str]:
    summed = release_total(target, counts, _WAITING)
    if summed is None:
        return
    label, total = summed
    judged = total.sum(axis=0)
    share = total[_SWAPPED] / np.maximum(judged, 1)
    flagged = np.flatnonzero((judged >= MIN_JUDGED) & (share > MAX_SHARE_SWAPPED)).tolist()
    if not flagged:
        borrowed = _borrowed(target)
        if not any(i not in borrowed for i in np.flatnonzero(judged).tolist()):
            raise Skip(
                f"{label} holds no A/T or C/G SNV that can be judged: one where GRCh38 "
                f"runs against GRCh37, with the study's own frequency and one in `{_REFERENCE}`")
        return
    ids = analysis_ids(target)
    named = "; ".join(
        f"{ids.get(i, f'analysis_index {i}')!r}: {total[_SWAPPED, i]:,} of {judged[i]:,}"
        for i in flagged
    )
    yield (
        f"{len(flagged)} Analysis/Analyses in {label} hold A/T and C/G SNVs whose effect is "
        "probably on the other allele: where GRCh38 runs against GRCh37, more than "
        f"{MAX_SHARE_SWAPPED:.0%} of those the panel's frequency can judge fit one minus it: "
        f"{named}. Their sources were lifted without their strand; read them again (ADR 0127)"
    )


def _any_release(_target: Target) -> bool:
    return True


RULES: tuple[Rule, ...] = (
    FoldByFormat(
        name=RULE,
        deviation_lowers=True,
        kinds=Kind.GRID | Kind.CSR,
        after=VALUES_AFTER,
        when=_any_release,
        scan=ASSOCIATIONS,
        zero=_ZERO,
        measure=_measure,
        judge=_judge,
    ),
)
