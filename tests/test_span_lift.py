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
        # A forward block: AA>A at 7 reads as itself, and is left-shifted through the run
        # of A at 5-8 onto 4's C: CA>C at 4.
        (("5", 7, "AA", "A"), ("1", 4, "CA", "C", "+")),
        # A reverse block maps source p to target 29 - p. Source TG>T at 24 reads CA>A at
        # target 4: the shared A is now on the right, so it is re-anchored on 3's T,
        # TCA>TA at 3, which normalises to TC>T.
        (("6", 24, "TG", "T"), ("1", 3, "TC", "T", "-")),
        # An insertion on the reverse block: source 24 is T (target 5's A, complemented);
        # T>TG there reads A>CA at 5, re-anchored on 4's C as CA>CCA, which trims to C>CC
        # and shifts onto 3's T: T>TC.
        (("6", 24, "T", "TG"), ("1", 3, "T", "TC", "-")),
        # The declared REF, projected, must be GRCh38's: 4-5 is CA, not GA.
        (("5", 4, "GA", "G"), "lift_reference_mismatch"),
        (("6", 24, "TC", "T"), "lift_reference_mismatch"),
        # Off the sequence, off the chain, onto an alt contig, across two blocks.
        (("5", 28, "TA", "T"), "lift_unmapped"),
        (("9", 7, "AA", "A"), "lift_unmapped"),
        (("7", 7, "AA", "A"), "lift_off_primary"),
        # Reverse A>AC at source 28 reads T>GT at target 1: no base lies left of it to
        # re-anchor on, so it names no variant, rather than 1:1:T:GT (fix round 1).
        (("6", 28, "A", "AC"), "allele_not_reference"),
    ],
)
def test_an_indel_is_projected_by_its_span(grch38, site, expected) -> None:
    from opengwasdb.variants.span_lift import ProjectedIndel, SpanDrop, project_indel_span

    blocks = _blocks(**{"5": ("chr1", "+"), "6": ("chr1", "-"),
                        "7": ("chr1_KI270706v1_random", "+")})
    got = project_indel_span(blocks, grch38, *site)
    if isinstance(expected, str):
        assert got is SpanDrop(expected)
    else:
        assert got == ProjectedIndel(*expected)


@pytest.mark.parametrize(
    ("site", "expected"),
    [
        # The lift's placement, before any check or normalisation: a forward block keeps
        # the source's spelling and position; a reverse one is re-anchored on the left.
        (("5", 7, "AA", "A"), ("1", 7, "AA", "A", "+")),
        (("5", 6, "AAA", "AA"), ("1", 6, "AAA", "AA", "+")),
        (("6", 24, "TG", "T"), ("1", 3, "TCA", "TA", "-")),
        # Placed though GRCh38 does not carry its REF: the CPRA owner judges that.
        (("5", 4, "GA", "G"), ("1", 4, "GA", "G", "+")),
        (("6", 28, "A", "AC"), "allele_not_reference"),
        (("9", 7, "AA", "A"), "lift_unmapped"),
    ],
)
def test_the_lift_places_an_indel_before_it_is_checked_or_normalised(
    grch38, site, expected
) -> None:
    from opengwasdb.variants.span_lift import PlacedIndel, SpanDrop, place_indel_span

    blocks = _blocks(**{"5": ("chr1", "+"), "6": ("chr1", "-")})
    got = place_indel_span(blocks, grch38, *site)
    if isinstance(expected, str):
        assert got is SpanDrop(expected)
    else:
        assert got == PlacedIndel(*expected)


class _Reads:
    """A sequence that records each span it is asked for, in order."""

    def __init__(self, genome) -> None:
        self._genome = genome
        self.asked: list[tuple[int, int]] = []

    def fetch(self, chrom, start, end):
        self.asked.append((start, end))
        return self._genome.fetch(chrom, start, end)

    def digest(self):
        return self._genome.digest()


def test_a_reverse_indel_is_re_anchored_before_its_ref_is_checked(grch38) -> None:
    """ADR 0108 §3: re-anchor on GRCh38, then check the projected REF, then normalise.
    Source TG>T at 24 reads CA>A at 4-5 on the reverse block. Its anchor, 3's T (0-based
    [2, 3)), is read first; the REF it checks is the anchored TCA at [2, 5)."""
    from opengwasdb.variants.span_lift import ProjectedIndel, project_indel_span

    reads = _Reads(grch38)
    got = project_indel_span(_blocks(**{"6": ("chr1", "-")}), reads, "6", 24, "TG", "T")
    assert got == ProjectedIndel("1", 3, "TC", "T", "-")
    assert reads.asked[0] == (2, 3)
    assert reads.asked[1] == (2, 5)


class _Short:
    """A sequence that answers one base short."""

    def __init__(self, genome) -> None:
        self._genome = genome

    def fetch(self, chrom, start, end):
        return self._genome.fetch(chrom, start, end)[:-1]

    def digest(self):
        return self._genome.digest()


def test_a_short_read_is_a_broken_sequence_not_a_drop(grch38) -> None:
    from ogquery.cpra import ShortReferenceRead

    from opengwasdb.variants.span_lift import place_indel_span, project_indel_span

    blocks = _blocks(**{"5": ("chr1", "+"), "6": ("chr1", "-")})
    with pytest.raises(ShortReferenceRead):
        place_indel_span(blocks, _Short(grch38), "6", 24, "TG", "T")
    with pytest.raises(ShortReferenceRead):
        project_indel_span(blocks, _Short(grch38), "5", 7, "AA", "A")


def test_a_span_across_two_blocks_is_not_placed(grch38) -> None:
    from opengwasdb.variants.span_lift import ChainBlock, SpanDrop, project_indel_span

    def split(chrom, position0):  # contig 5 in two blocks, split after source base 7
        if position0 < 7:
            return ChainBlock(0, 7, "chr1", 0, 28, "+", chain=1)
        return ChainBlock(7, 28, "chr1", 7, 28, "+", chain=1)

    assert project_indel_span(split, grch38, "5", 7, "AA", "A") is SpanDrop.LIFT_UNMAPPED
    assert project_indel_span(split, grch38, "5", 9, "GT", "G") != SpanDrop.LIFT_UNMAPPED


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
