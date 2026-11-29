"""The span rule and reverse complement every lift shares (issue #479, ADR 0108 §3).

Expectations are written by hand: a ``+`` block keeps a span's direction, a ``-`` block
reverses it, and an allele read on the other strand is complemented and reversed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pyliftover import LiftOver

from opengwasdb.build.liftover import lifted_rows
from opengwasdb.ld.build.importing.lift import SourceVariant, _mapped
from opengwasdb.variants.span_lift import (
    ALLELE_SPAN,
    CONTIG_OR_STRAND,
    reverse_complement,
    span_target,
)


def _run(contig: str, positions: list[int], strand: str) -> list[tuple[str, int, str]]:
    return [(contig, position, strand) for position in positions]


@pytest.mark.parametrize(
    ("bases", "expected"),
    [
        (_run("2", [500], "+"), ("2", 500, "+")),
        (_run("2", [500, 501, 502], "+"), ("2", 500, "+")),
        # A reverse block puts the last base to the left: the span starts there.
        (_run("2", [500, 499, 498], "-"), ("2", 498, "-")),
        ([("2", 500, "+"), ("2", 501, "+"), ("3", 502, "+")], CONTIG_OR_STRAND),
        ([("2", 500, "+"), ("2", 501, "+"), ("2", 502, "-")], CONTIG_OR_STRAND),
        (_run("2", [500, 501, 503], "+"), ALLELE_SPAN),  # a target gap inside the span
        # The right distance the wrong way round for the strand: not one block's span.
        (_run("2", [500, 499, 498], "+"), ALLELE_SPAN),
        (_run("2", [500, 501, 502], "-"), ALLELE_SPAN),
        # The ends are the right distance apart, but the middle bases jump: a block
        # boundary whose source and target gaps cancel, which the ends alone miss.
        (_run("2", [500, 505, 502], "+"), ALLELE_SPAN),
    ],
)
def test_a_span_lands_whole_or_nowhere(bases, expected) -> None:
    assert span_target(bases) == expected


def test_a_span_across_two_chain_blocks_is_not_placed(tmp_path: Path) -> None:
    """One forward chain of two blocks, with a 5-base gap in both source and target
    between them: 0-based source [0, 1000) -> target [0, 1000), then [1005, 2000) ->
    [1005, 2000). A 1-based hg19 span 999-1007 has both ends mapped, 8 bases apart as
    it was, but its middle falls in the gap: it is not within one block, so neither the
    build's lift nor the LD import's places it. A span inside one block is placed."""
    chain = tmp_path / "two_blocks.chain"
    size = 10_000
    chain.write_text(
        f"chain 1000 chr1 {size} + 0 2000 chr1 {size} + 0 2000 1\n1000\t5\t5\n995\n\n",
        encoding="utf-8",
    )
    across, inside = ("1", 999, "A" * 9, "C" * 9), ("1", 1_100, "AC", "GT")
    engine = LiftOver(str(chain))
    # Fixture first: both ends map, as far apart as in the source, on one strand.
    ends = [engine.convert_coordinate("chr1", p - 1) for p in (999, 1_007)]
    assert [(m[0][1], m[0][2]) for m in ends] == [(998, "+"), (1_006, "+")]
    assert engine.convert_coordinate("chr1", 1_001) == [], "fixture: the middle is a gap"

    lifted, attempts, failures = lifted_rows([across, inside], chain_file=chain)
    assert (attempts, failures) == (2, 1)
    assert list(lifted) == [inside]
    assert lifted[inside].position == 1_100

    rows = [SourceVariant(0, "1", 999, "A" * 9, "C" * 9, 0.1),
            SourceVariant(1, "1", 1_100, "AC", "GT", 0.1)]
    # The LD import's span is 0-based, and an unmapped base names no place.
    assert _mapped(rows[0], engine) == "liftover_missing_or_ambiguous"
    assert _mapped(rows[1], engine) == (1_099, "+")


@pytest.mark.parametrize(
    ("allele", "expected"),
    [("A", "T"), ("C", "G"), ("AC", "GT"), ("AAG", "CTT"), ("acg", "cgt")],
)
def test_an_allele_on_the_other_strand_is_reverse_complemented(allele, expected) -> None:
    assert reverse_complement(allele) == expected
