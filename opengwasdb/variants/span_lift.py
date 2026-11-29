"""Where a lift puts an allele's span, and how the allele reads there (ADR 0108 §3).

A chain maps one base at a time. An allele of several bases is placed only when the
chain maps it within one chain block: every base lands on one contig and one strand,
each the next base along from the one before in the strand's direction. A block
boundary always breaks that, since one block's end and the next's start are separated
by a gap in the source (a base the chain does not map) or in the target (two adjacent
bases mapped apart), or both; so a span the chain breaks, reverses or carries across a
block boundary is placed nowhere, never by its first base. Checking only the two ends
would miss a boundary whose source and target gaps are equal. On a reverse-strand
block the target reads the source's bases on the other strand and the other way
along, so an allele is reverse-complemented, which for one base is its complement.

Every lift that places a multi-base allele calls these two: the builders'
(`opengwasdb.build.liftover`), the GWAS-VCF resolver's projection
(`opengwasdb.readers.gwas_vcf.project_lifted_alleles`) and the LD import's
(`opengwasdb.ld.build.importing.lift`). Positions are whatever base the caller
uses, 0 or 1, so long as every base uses the same one.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Final

#: One lifted base: ``(target contig, position, strand)``.
MappedBase = tuple[str, int, str]

#: The span's bases landed on two contigs, or on two strands.
CONTIG_OR_STRAND: Final = "liftover_chromosome_or_strand"

#: Two of its adjacent bases landed apart, or the wrong way round for the strand: the
#: span is not within one chain block.
ALLELE_SPAN: Final = "liftover_allele_span"

_COMPLEMENT: Final = str.maketrans("ACGTacgt", "TGCAtgca")


def span_target(bases: Sequence[MappedBase]) -> MappedBase | str:
    """Where a span lands, given where each of its bases did, in source order:
    ``(contig, the span's leftmost position, strand)``, or why it lands nowhere
    (`CONTIG_OR_STRAND`, `ALLELE_SPAN`). The span must lie in one chain block: on a
    ``+`` block each base lands one to the right of the one before, on a ``-`` block
    one to the left. A base the chain does not map is the caller's to refuse, before
    this is asked."""
    if not bases:
        raise ValueError("a span has at least one base")
    first, last = bases[0], bases[-1]
    if any(base[0] != first[0] or base[2] != first[2] for base in bases):
        return CONTIG_OR_STRAND
    step = 1 if first[2] == "+" else -1
    if any(after[1] != before[1] + step for before, after in pairwise(bases)):
        return ALLELE_SPAN
    return first[0], min(first[1], last[1]), first[2]


def reverse_complement(allele: str) -> str:
    """``allele`` as the other strand reads it, left to right: `AC` is `GT`, `A` is `T`."""
    return allele.translate(_COMPLEMENT)[::-1]
