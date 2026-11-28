"""Where a lift puts an allele's span, and how the allele reads there (ADR 0108 §3).

A chain maps one base at a time. An allele of several bases is placed only when its
first and last bases land on one contig and one strand, as far apart as they were and
in the strand's direction; a span the chain breaks or reverses is placed nowhere,
never by its first base. On a reverse-strand block the target reads the source's
bases on the other strand and the other way along, so an allele is
reverse-complemented, which for one base is its complement.

Every lift that places a multi-base allele calls these two: the builders'
(`opengwasdb.build.liftover`), the GWAS-VCF resolver's projection
(`opengwasdb.readers.gwas_vcf.project_lifted_alleles`) and the LD import's
(`opengwasdb.ld.build.importing.lift`). Positions are whatever base the caller
uses, 0 or 1, so long as both endpoints use the same one.
"""

from __future__ import annotations

from typing import Final

#: One lifted base: ``(target contig, position, strand)``.
MappedBase = tuple[str, int, str]

#: The first and last bases landed on two contigs, or on two strands.
CONTIG_OR_STRAND: Final = "liftover_chromosome_or_strand"

#: They landed the wrong distance apart, or the wrong way round for the strand.
ALLELE_SPAN: Final = "liftover_allele_span"

_COMPLEMENT: Final = str.maketrans("ACGTacgt", "TGCAtgca")


def span_target(first: MappedBase, last: MappedBase, length: int) -> MappedBase | str:
    """Where a ``length``-base span lands, given where its first and last bases did:
    ``(contig, the span's leftmost position, strand)``, or why it lands nowhere
    (`CONTIG_OR_STRAND`, `ALLELE_SPAN`). On a ``+`` block the last base lies
    ``length - 1`` to the right of the first; on a ``-`` block as far to the left."""
    if last[0] != first[0] or last[2] != first[2]:
        return CONTIG_OR_STRAND
    step = length - 1 if first[2] == "+" else 1 - length
    if last[1] != first[1] + step:
        return ALLELE_SPAN
    return first[0], min(first[1], last[1]), first[2]


def reverse_complement(allele: str) -> str:
    """``allele`` as the other strand reads it, left to right: `AC` is `GT`, `A` is `T`."""
    return allele.translate(_COMPLEMENT)[::-1]
