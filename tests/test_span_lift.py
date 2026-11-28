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


# ── project_indel_span (ADR 0108 §3; #517) ───────────────────────────────────────────

#: GRCh38 contig 1 by 1-based position: 3 T, 4 C, 5 A ... `CAAAA` at 4-8.
CONTIG_1 = "GATCAAAAGTCACACAGGTTACGTACGT"


@pytest.fixture
def grch38(tmp_path):
    from ogquery.genome import ByteGenome, write_byte_genome

    path = tmp_path / "g.bytes"
    write_byte_genome(path, [("1", [CONTIG_1])], assembly="GRCh38", provenance={})
    with ByteGenome.open(path) as genome:
        assert genome.fetch("1", 2, 8) == "TCAAAA"
        yield genome


def _blocks(**by_chrom):
    """A `BlockLookup` of one whole-contig block per source contig."""
    from opengwasdb.variants.span_lift import ChainBlock

    def lookup(chrom, position0):
        found = by_chrom.get(chrom)
        if found is None or not 0 <= position0 < 28:
            return None
        target, strand = found
        return ChainBlock(0, 28, target, 0, 28, strand, chain=hash(chrom))

    return lookup


@pytest.mark.parametrize(
    ("site", "expected"),
    [
        # A forward block: AA>A at 7 reads as itself, trimmed to A>-, re-anchored on 6.
        (("5", 7, "AA", "A"), ("1", 6, "AA", "A", "+")),
        # A reverse block maps source p to target 29 - p. Source TG>T at 24 reads CA>A at
        # target 4: the shared A is now on the right, so it is re-anchored on 3's T.
        (("6", 24, "TG", "T"), ("1", 3, "TC", "T", "-")),
        # An insertion on the reverse block: source 24 is T (target 5's A, complemented);
        # T>TG there reads A>CA at 5, its shared A on the right, so it is C>CC at 4.
        (("6", 24, "T", "TG"), ("1", 4, "C", "CC", "-")),
        # The declared REF, projected, must be GRCh38's: 4-5 is CA, not GA.
        (("5", 4, "GA", "G"), "lift_reference_mismatch"),
        (("6", 24, "TC", "T"), "lift_reference_mismatch"),
        # Off the sequence, off the chain, onto an alt contig, across two blocks.
        (("5", 28, "TA", "T"), "lift_unmapped"),
        (("9", 7, "AA", "A"), "lift_unmapped"),
        (("7", 7, "AA", "A"), "lift_off_primary"),
    ],
)
def test_an_indel_is_projected_by_its_span(grch38, site, expected) -> None:
    from opengwasdb.variants.span_lift import ProjectedIndel, project_indel_span

    blocks = _blocks(**{"5": ("chr1", "+"), "6": ("chr1", "-"),
                        "7": ("chr1_KI270706v1_random", "+")})
    got = project_indel_span(blocks, grch38, *site)
    if isinstance(expected, str):
        assert got == expected
    else:
        assert got == ProjectedIndel(*expected)


def test_a_span_across_two_blocks_is_not_placed(grch38) -> None:
    from opengwasdb.variants.span_lift import ChainBlock, project_indel_span

    def split(chrom, position0):  # contig 5 in two blocks, split after source base 7
        if position0 < 7:
            return ChainBlock(0, 7, "chr1", 0, 28, "+", chain=1)
        return ChainBlock(7, 28, "chr1", 7, 28, "+", chain=1)

    assert project_indel_span(split, grch38, "5", 7, "AA", "A") == "lift_unmapped"
    assert project_indel_span(split, grch38, "5", 9, "GT", "G") != "lift_unmapped"


def test_pyliftover_blocks_place_a_base_as_the_engine_does(tmp_path) -> None:
    from liftover_fixtures import write_two_strand_chain

    from opengwasdb.build.liftover import _liftover_engine
    from opengwasdb.variants.span_lift import pyliftover_blocks

    engine = _liftover_engine("hg19", "hg38", write_two_strand_chain(tmp_path / "c.chain"))
    lookup = pyliftover_blocks(engine)
    for chrom in ("2", "3"):
        for position0 in (0, 999, 500_000, 999_999):
            block = lookup(chrom, position0)
            mapped = engine.convert_coordinate(f"chr{chrom}", position0)[0]
            assert (block.target, block.target_of(position0), block.strand) == mapped[:3]
    assert lookup("4", 10) is None
