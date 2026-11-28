"""The span rule and reverse complement every lift shares (issue #479, ADR 0108 §3).

Expectations are written by hand: a ``+`` block keeps a span's direction, a ``-`` block
reverses it, and an allele read on the other strand is complemented and reversed.
"""

from __future__ import annotations

import pytest

from opengwasdb.variants.span_lift import (
    ALLELE_SPAN,
    CONTIG_OR_STRAND,
    reverse_complement,
    span_target,
)


@pytest.mark.parametrize(
    ("first", "last", "length", "expected"),
    [
        (("2", 500, "+"), ("2", 500, "+"), 1, ("2", 500, "+")),
        (("2", 500, "+"), ("2", 502, "+"), 3, ("2", 500, "+")),
        # A reverse block puts the last base to the left: the span starts there.
        (("2", 500, "-"), ("2", 498, "-"), 3, ("2", 498, "-")),
        (("2", 500, "+"), ("3", 502, "+"), 3, CONTIG_OR_STRAND),
        (("2", 500, "+"), ("2", 502, "-"), 3, CONTIG_OR_STRAND),
        (("2", 500, "+"), ("2", 503, "+"), 3, ALLELE_SPAN),  # a gap inside the span
        # The right distance the wrong way round for the strand: not one block's span.
        (("2", 500, "+"), ("2", 498, "+"), 3, ALLELE_SPAN),
        (("2", 500, "-"), ("2", 502, "-"), 3, ALLELE_SPAN),
    ],
)
def test_a_span_lands_whole_or_nowhere(first, last, length, expected) -> None:
    assert span_target(first, last, length) == expected


@pytest.mark.parametrize(
    ("allele", "expected"),
    [("A", "T"), ("C", "G"), ("AC", "GT"), ("AAG", "CTT"), ("acg", "cgt")],
)
def test_an_allele_on_the_other_strand_is_reverse_complemented(allele, expected) -> None:
    assert reverse_complement(allele) == expected
