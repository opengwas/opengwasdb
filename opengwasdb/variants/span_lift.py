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

A lift that has the chain's blocks asks the block itself (`span_in_one_block`): both
ends in one block of one chain, which is the builders' rule for an indel and a
substitution alike (`opengwasdb.build.liftover`, `place_indel_span`). One that has only
where each base landed (the LD import's, `opengwasdb.ld.build.importing.lift`) asks
`span_target`. The GWAS-VCF resolver's projection
(`opengwasdb.readers.gwas_vcf.project_lifted_alleles`) and every lift reverse-complement
with `reverse_complement`. `span_target`'s positions are whatever base the caller uses,
0 or 1, so long as every base uses the same one.
"""

from __future__ import annotations

from collections.abc import Callable, Container, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import Any, Final, assert_never

from ogquery.cpra import (
    CpraResult,
    CpraStatus,
    PositionOutsideContig,
    ReferenceSequence,
    ShortReferenceRead,
    to_cpra,
)
from ogquery.identity import (
    VALID_BASES,
    VariantNormalisationError,
    is_primary_contig,
    normalise_chromosome,
)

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


# ── An indel's span projection (ADR 0108 §3, §7; #517) ───────────────────────────────


class SpanDrop(StrEnum):
    """Why an indel's span projection names no variant: the Admission reason its rows
    are dropped and counted under (spec §4.0, §4.1). Each value is
    `opengwasdb.admission.rules.Reason`'s own string."""

    #: The chain places the span's first base nowhere, or its two ends in two blocks.
    LIFT_UNMAPPED = "lift_unmapped"
    #: The span lands on an alt, random or unplaced contig (#376).
    LIFT_OFF_PRIMARY = "lift_off_primary"
    #: The declared REF, projected, is not what GRCh38 carries at the projected position.
    LIFT_REFERENCE_MISMATCH = "lift_reference_mismatch"
    #: The span, or the base it is re-anchored on, leaves its contig or is not A/C/G/T.
    ALLELE_NOT_REFERENCE = "allele_not_reference"


@dataclass(frozen=True)
class ChainBlock:
    """One ungapped chain block: source ``[source_start, source_end)`` (0-based) maps
    onto ``target`` from ``target_start``, on ``strand``; on ``-`` the target's
    coordinate is counted from the end of a contig ``target_size`` long, as UCSC writes
    it. ``chain`` names the chain the block belongs to, so two blocks are one only when
    both their spans and their chain agree."""

    source_start: int
    source_end: int
    target: str
    target_start: int
    target_size: int
    strand: str
    chain: int

    def target_of(self, position0: int) -> int:
        """The 0-based target position of the 0-based source ``position0``."""
        offset = self.target_start + (position0 - self.source_start)
        return self.target_size - 1 - offset if self.strand == "-" else offset


#: The block holding a 0-based source position of a contig, or None.
BlockLookup = Callable[[str, int], ChainBlock | None]


@dataclass(frozen=True)
class PlacedIndel:
    """Where a lift places an indel, before anything is checked or normalised: its REF
    span's leftmost GRCh38 position, its alleles as GRCh38's strand reads them
    (reverse-complemented on a ``-`` block, ``ref`` the source's declared REF), and, on a
    ``-`` block, re-anchored on the base to their left, which reversal moved to their
    right. A lift collision is judged on this placement (spec §4.0)."""

    chromosome: str
    position: int
    ref: str
    alt: str
    strand: str


@dataclass(frozen=True)
class ProjectedIndel:
    """An indel projected onto GRCh38 (ADR 0108 §3): placed, its REF checked against
    GRCh38, and normalised by ogquery (`to_cpra`): ``ref`` is GRCh38's, left-shifted."""

    chromosome: str
    position: int
    ref: str
    alt: str
    strand: str


def place_indel_span(
    blocks: BlockLookup, seq: ReferenceSequence, chrom: str, pos: int, ref: str, alt: str
) -> PlacedIndel | SpanDrop:
    """ADR 0108 §3's first three steps for the indel ``chrom:pos:ref:alt``: its REF span
    placed in one chain block, both ends (`SpanDrop.LIFT_UNMAPPED`), on a primary contig
    (`SpanDrop.LIFT_OFF_PRIMARY`); its alleles reverse-complemented on a ``-`` block and
    re-anchored on GRCh38's base to their left (`SpanDrop.ALLELE_NOT_REFERENCE` where
    there is none, or it is not A, C, G or T). Nothing is trimmed: a build's lift places
    the site here, and the CPRA owner checks its REF and normalises it, as
    `project_indel_span` does."""
    placed = _placed_span(blocks, chrom, pos, len(ref))
    if isinstance(placed, SpanDrop):
        return placed
    target, start1, strand = placed
    if strand == "+":
        return PlacedIndel(target, start1, ref, alt, strand)
    anchor = _anchor_base(seq, target, start1)
    if anchor is None:
        return SpanDrop.ALLELE_NOT_REFERENCE
    projected_ref, projected_alt = reverse_complement(ref), reverse_complement(alt)
    return PlacedIndel(target, start1 - 1, anchor + projected_ref, anchor + projected_alt, strand)


def project_indel_span(
    blocks: BlockLookup, seq: ReferenceSequence, chrom: str, pos: int, ref: str, alt: str
) -> ProjectedIndel | SpanDrop:
    """The indel ``chrom:pos:ref:alt`` (``ref`` its declared REF) projected onto GRCh38,
    or the `SpanDrop` that names why not (ADR 0108 §3), in the ADR's order: placed and
    re-anchored (`place_indel_span`); then its projected REF checked against GRCh38
    (`SpanDrop.LIFT_REFERENCE_MISMATCH`, or `SpanDrop.ALLELE_NOT_REFERENCE` for a span
    off the sequence) and normalised, both by ogquery's `to_cpra`, which reads ``seq``
    through `ReferenceSequence.fetch` and raises its own errors."""
    placed = place_indel_span(blocks, seq, chrom, pos, ref, alt)
    if isinstance(placed, SpanDrop):
        return placed
    result = to_cpra(
        placed.chromosome, placed.position, placed.ref, placed.alt,
        sequence=seq, declared_ref="a1",
    )
    if result.status is not CpraStatus.OK:
        return _span_drop(result.status)
    return _projected(result, placed.strand)


def _projected(result: CpraResult, strand: str) -> ProjectedIndel:
    """A formed `CpraResult` as the indel it projects to."""
    chrom, pos, ref, alt = result.chrom, result.pos, result.ref, result.alt
    if chrom is None or pos is None or ref is None or alt is None:
        raise ValueError(f"to_cpra formed {result.cpra} without its fields")
    return ProjectedIndel(chrom, pos, ref, alt, strand)


def _span_drop(status: CpraStatus) -> SpanDrop:
    """The `SpanDrop` of a declared indel `to_cpra` formed no CPRA for: every status is
    mapped, and one a declared indel never gets raises."""
    match status:
        case CpraStatus.REF_MISMATCH:
            return SpanDrop.LIFT_REFERENCE_MISMATCH
        case CpraStatus.OFF_SEQUENCE:
            return SpanDrop.ALLELE_NOT_REFERENCE
        case CpraStatus.OK | CpraStatus.ALLELE_NOT_REFERENCE | CpraStatus.INDEL_UNRESOLVED:
            raise ValueError(f"to_cpra answered {status} for a declared indel: no drop names it")
        case _:
            assert_never(status)


def span_in_one_block(
    blocks: BlockLookup, chrom: str, pos: int, length: int
) -> MappedBase | None:
    """Where a lift places the ``length`` source bases from the 1-based ``pos``:
    ``(target contig, bare of any `chr`, the span's leftmost 1-based position, strand)``,
    or None. The one placement rule for a span of several bases (ADR 0108 §3): one chain
    block holds both its ends, so it lies whole in that block. Every lift that places a
    multi-base allele by a chain's blocks calls it: an indel's (`place_indel_span`) and a
    substitution's (`opengwasdb.build.liftover`)."""
    first, last = pos - 1, pos - 1 + length - 1
    block = blocks(chrom, first)
    if block is None or blocks(chrom, last) != block:
        return None
    target = block.target[3:] if block.target.lower().startswith("chr") else block.target
    leftmost = min(block.target_of(first), block.target_of(last))
    return target, leftmost + 1, block.strand


def _placed_span(
    blocks: BlockLookup, chrom: str, pos: int, length: int
) -> tuple[str, int, str] | SpanDrop:
    """``(target contig label, 1-based leftmost position, strand)`` of the span, or why not."""
    placed = span_in_one_block(blocks, chrom, pos, length)
    if placed is None:
        return SpanDrop.LIFT_UNMAPPED
    target, leftmost, strand = placed
    if not is_primary_contig(target):
        return SpanDrop.LIFT_OFF_PRIMARY
    return normalise_chromosome(target), leftmost, strand


def _anchor_base(seq: ReferenceSequence, chrom: str, start1: int) -> str | None:
    """GRCh38's base before the 1-based ``start1``, read through ``seq.fetch``: None where
    there is none (the span starts the contig, which ``fetch`` refuses as outside it) or
    it is not A, C, G or T. A sequence that answers with another number of bases is
    broken, and raises ogquery's `ShortReferenceRead`: ``seq`` is any
    `ReferenceSequence`, and a short answer must not read as a drop."""
    try:
        base = seq.fetch(chrom, start1 - 2, start1 - 1)
    except PositionOutsideContig:
        return None
    if len(base) != 1:
        raise ShortReferenceRead(
            f"{chrom}:{start1 - 1}: the reference sequence answered {base!r} for one base"
        )
    return base if base in VALID_BASES else None


def chain_contig(chrom: str, keys: Container[str]) -> str:
    """Use canonical primary labels for the chain, with two mitochondrial spellings.

    UCSC uses ``chrM`` and custom chains can use ``chrMT``. If both occur, their blocks
    may differ, so an input that names one keeps that mapping. Other primary aliases
    keep their canonical key even when the chain also has a key such as ``chr23``.
    """
    exact = f"chr{chrom[3:] if chrom.lower().startswith('chr') else chrom}"
    try:
        label = normalise_chromosome(chrom)
    except VariantNormalisationError:
        return exact
    if label != "MT":
        return f"chr{label}"
    if exact in keys:
        return exact
    if chrom in keys:
        return chrom
    return "chrM" if "chrM" in keys else "chrMT"


def pyliftover_blocks(engine: Any) -> BlockLookup:
    """A `BlockLookup` over a ``pyliftover.LiftOver``'s chain index: the highest-scoring
    block holding the position, as `convert_coordinate` takes it."""

    chain_file = engine.chain_file

    def lookup(chrom: str, position0: int) -> ChainBlock | None:
        found = chain_file.query(chain_contig(chrom, chain_file.chain_index), position0) or []
        best = max(found, key=lambda hit: hit[2][1].score, default=None)
        if best is None:
            return None
        source_start, source_end, (target_start, chain) = best
        return ChainBlock(
            source_start, source_end, str(chain.target_name), int(target_start),
            int(chain.target_size), str(chain.target_strand), id(chain),
        )

    return lookup
