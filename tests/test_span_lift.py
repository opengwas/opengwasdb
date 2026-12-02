"""The span rule and reverse complement every lift shares (issue #479, ADR 0108 §3).

Expectations are written by hand: a ``+`` block keeps a span's direction, a ``-`` block
reverses it, and an allele read on the other strand is complemented and reversed.
"""

from __future__ import annotations

import pytest

from opengwasdb.variants.span_lift import (
    ALLELE_SPAN,
    CONTIG_OR_STRAND,
    span_target,
)


def _run(contig: str, positions: list[int], strand: str) -> list[tuple[str, int, str]]:
    return [(contig, position, strand) for position in positions]


@pytest.mark.parametrize(
    ("bases", "expected"),
    [
        (_run("2", [500], "+"), ("2", 500, "+")),
        ([("2", 500, "+"), ("2", 501, "+"), ("3", 502, "+")], CONTIG_OR_STRAND),
        (_run("2", [500, 501, 503], "+"), ALLELE_SPAN),  # a target gap inside the span
        # The ends are the right distance apart, but the middle bases jump: a block
        # boundary whose source and target gaps cancel, which the ends alone miss.
        (_run("2", [500, 505, 502], "+"), ALLELE_SPAN),
    ],
)
def test_a_span_lands_whole_or_nowhere(bases, expected) -> None:
    assert span_target(bases) == expected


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
        # A reverse block maps source p to target 29 - p. Source TG>T at 24 reads CA>A at
        # target 4: the shared A is now on the right, so it is re-anchored on 3's T,
        # TCA>TA at 3, which normalises to TC>T.
        (("6", 24, "TG", "T"), ("1", 3, "TC", "T", "-")),
        # The declared REF, projected, must be GRCh38's: 4-5 is CA, not GA.
        (("5", 4, "GA", "G"), "lift_reference_mismatch"),
        # Even where GRCh38 carries the other allele (C at 4, for the declared CG>C): the
        # owner's ruling keeps lifted SNVs with REF taken from GRCh38, not indels (#540).
        (("5", 4, "CG", "C"), "lift_reference_mismatch"),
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


