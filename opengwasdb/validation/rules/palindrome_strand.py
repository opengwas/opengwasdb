"""The A/T and C/G audit: an Analysis whose palindromic SNVs were lifted without their strand.

Where GRCh38 runs against GRCh37 (`opengwasdb.variants.strand_turns`) a lift that loses the
strand leaves an A/T or C/G SNV's effect on the other allele, and nothing in its alleles
says so (ADR 0127). Its frequency does: it reads as one minus the panel's. A release built
before its reader settled such rows from their neighbours holds thousands of them, and the
few source files whose neighbours mislead leave some after it.

So the rule counts, per Analysis, the observed A/T and C/G SNVs in those stretches whose
frequency fits the panel's (`eaf_reference`), and those that fit one minus it, and flags an
Analysis with more than 5% of the second. A panel frequency within 0.15 of a half tells
the two apart too poorly to count, and so does one that fits neither. What it cannot judge
it does not flag: an Analysis whose source gave no frequency, whose own is the panel's. A
release in which it can judge no SNV by a study's own frequency, such as one with no
`eaf_reference`, is skipped.

It is a fold over the association scan, so it adds no read of the planes. The rows it
counts are found once from the release's positions.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from opengwasdb.model.enums import EafSource
from opengwasdb.store_reader.panel_axis import AnyVariantAxis
from opengwasdb.validation.rule import Rule, Skip, Target
from opengwasdb.validation.rules.z_plausibility import (
    analysis_ids,
    counting_rule,
    release_total,
)
from opengwasdb.validation.scans import SCAN_NAME, Block, per_variant
from opengwasdb.variants.strand_turns import CHROMOSOMES, SPAN, grch38

__all__ = ["MAX_SHARE_SWAPPED", "MIN_JUDGED", "RULE", "RULES", "turned_palindromes"]

RULE = "associations.palindrome_strand"
#: The largest share of an Analysis's judged SNVs that may fit the other allele. Sound
#: Analyses have up to 2%, from variants the panel and the study disagree on.
MAX_SHARE_SWAPPED = 0.05
#: Fewest judged SNVs an Analysis is flagged on.
MIN_JUDGED = 20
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


def _measure(target: Target, block: Block) -> np.ndarray:
    counts = np.zeros((2, block.n_analyses), dtype=np.int64)
    if block.eaf is None or _REFERENCE not in target.group:
        return counts
    rows = _judged_rows(target)
    if block.variant is not None:
        at = np.flatnonzero(np.isin(block.variant, rows))
        panel = per_variant(target, _REFERENCE)[block.variant[at]]
    else:
        first = block.offset // block.n_analyses
        rows = rows[np.searchsorted(rows, first) : np.searchsorted(rows, first + block.rows)]
        at = rows - first
        panel = per_variant(target, _REFERENCE)[rows][:, None]
    if not len(at):
        return counts
    eaf = np.where(block.observed[at], block.eaf[at], np.nan)
    for kind, expected in ((_FITS, panel), (_SWAPPED, 1 - panel)):
        fits = np.abs(eaf - expected) < FITS_WITHIN
        if block.analysis is not None:
            counts[kind] = np.bincount(block.analysis[at][fits], minlength=block.n_analyses)
        else:
            counts[kind] = fits.sum(axis=0)
    return counts


def _borrowed(target: Target) -> set[int]:
    """The Analyses whose frequencies are a panel's, so fit it whatever their effects are."""
    return {
        int(row["analysis_index"]) for row in target.outer_release().analyses.rows
        if row.get("eaf_source") == EafSource.REFERENCE_PANEL.value
        and row.get("analysis_index", "").isdigit()
    }


def _judge(target: Target, counts: np.ndarray) -> Iterator[str]:
    summed = release_total(target, np.asarray(counts).reshape(2, -1), _WAITING)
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
    counting_rule(RULE, 2, when=_any_release, measure=_measure, judge=_judge),
)
