"""`benchmarks/measure_ref_alt.py`'s classification of a row against GRCh38 (#517).

`parsimonious` is #517's substitution normal form as the measurement applies it, and
`_outcome` the class each row is counted in (ADR 0108 §3, §4). Expectations are
written by hand.
"""

from __future__ import annotations

import pytest

from benchmarks.measure_ref_alt import _outcome, parsimonious


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ((100, "A", "G"), (100, "A", "G", "snv")),
        ((100, "CC", "TC"), (100, "C", "T", "substitution_snv")),  # trailing base shared
        ((100, "GCA", "GTA"), (101, "C", "T", "substitution_snv")),  # both ends shared
        ((100, "AAC", "AGC"), (101, "A", "G", "substitution_snv")),
        ((100, "AC", "GT"), (100, "AC", "GT", "substitution")),  # nothing shared
        ((100, "ACGT", "ATGA"), (101, "CGT", "TGA", "substitution")),
    ],
)
def test_a_substitution_is_trimmed_before_it_is_classed(given, expected) -> None:
    assert parsimonious(*given) == expected


@pytest.mark.parametrize(
    ("a1", "a2", "genome", "expected"),
    [
        ("A", "G", "A", "ref_is_a1"),
        ("A", "G", "G", "ref_is_a2"),
        ("A", "G", "T", "strand_flip"),  # T is A's complement: dropped, never complemented
        ("A", "T", "C", "neither"),  # a palindromic pair at a third base
        ("AC", "GT", "TG", "neither"),  # neither span, nor either reverse complement
        ("AC", "TT", "AA", "strand_flip"),  # `AA` is `TT` reverse-complemented
        ("A", "G", "N", "genome_not_acgt"),
    ],
)
def test_a_row_is_classed_against_the_genome(a1, a2, genome, expected) -> None:
    assert _outcome(a1, a2, genome) == expected
