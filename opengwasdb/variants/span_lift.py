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

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Protocol

from ogquery.cpra import PositionOutsideContig, trim_alleles
from ogquery.identity import is_primary_contig, normalise_chromosome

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


# ── An indel's span projection (ADR 0108 §3, §7; #517) ───────────────────────────────

#: The chain places the span's first base nowhere, or its two ends in two blocks.
SPAN_UNPLACED: Final = "lift_unmapped"
#: The span lands on an alt, random or unplaced contig (#376).
SPAN_OFF_PRIMARY: Final = "lift_off_primary"
#: The declared REF, projected, is not what GRCh38 carries at the projected position.
SPAN_REFERENCE_MISMATCH: Final = "lift_reference_mismatch"
#: The span, or the base it is re-anchored on, leaves its contig or is not A/C/G/T.
SPAN_OFF_SEQUENCE: Final = "allele_not_reference"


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


class IndelSequence(Protocol):
    """The release assembly's sequence, as an indel's projection reads it."""

    def fetch(self, chrom: str, start: int, end: int) -> str: ...


_Sequence = IndelSequence


@dataclass(frozen=True)
class ProjectedIndel:
    """An indel as it reads on GRCh38, anchored as VCF anchors one: ``ref`` is the
    projected declared REF, checked against the sequence, and ``alt`` the other allele,
    both re-anchored on the base to their left when a reverse-strand block moved the
    shared base to their right. Not yet left-shifted: `ogquery.cpra.to_cpra` does that."""

    chromosome: str
    position: int
    ref: str
    alt: str
    strand: str


def project_indel_span(
    blocks: BlockLookup, seq: _Sequence, chrom: str, pos: int, ref: str, alt: str
) -> ProjectedIndel | str:
    """The indel ``chrom:pos:ref:alt`` (``ref`` its declared REF) projected onto GRCh38,
    or the Admission reason it is dropped (ADR 0108 §3).

    Its REF span must lie in one chain block, both ends (`SPAN_UNPLACED`), on a primary
    contig (`SPAN_OFF_PRIMARY`). On a ``-`` block both alleles are reverse-complemented.
    The projected REF must be the sequence's at the projected position
    (`SPAN_REFERENCE_MISMATCH`). The shared bases are then trimmed, and an allele left
    empty is re-anchored on the sequence's base to the left (`SPAN_OFF_SEQUENCE` where
    there is none)."""
    placed = _placed_span(blocks, chrom, pos, len(ref))
    if isinstance(placed, str):
        return placed
    target, start1, strand = placed
    if strand == "-":
        ref, alt = reverse_complement(ref), reverse_complement(alt)
    carried = _read(seq, target, start1, len(ref))
    if carried is None:
        return SPAN_OFF_SEQUENCE
    if carried != ref:
        return SPAN_REFERENCE_MISMATCH
    return _anchored(seq, target, start1, ref, alt, strand)


def _placed_span(
    blocks: BlockLookup, chrom: str, pos: int, length: int
) -> tuple[str, int, str] | str:
    """``(target contig label, 1-based leftmost position, strand)`` of the span, or why not."""
    first, last = pos - 1, pos - 1 + length - 1
    block = blocks(chrom, first)
    if block is None or blocks(chrom, last) != block:
        return SPAN_UNPLACED
    target = block.target[3:] if block.target.lower().startswith("chr") else block.target
    if not is_primary_contig(target):
        return SPAN_OFF_PRIMARY
    leftmost = min(block.target_of(first), block.target_of(last))
    return normalise_chromosome(target), leftmost + 1, block.strand


def _anchored(
    seq: _Sequence, target: str, start1: int, ref: str, alt: str, strand: str
) -> ProjectedIndel | str:
    position, ref, alt = trim_alleles(start1, ref, alt, keep=0)
    if not ref or not alt:
        base = _read(seq, target, position - 1, 1)
        if base is None:
            return SPAN_OFF_SEQUENCE
        position, ref, alt = position - 1, base + ref, base + alt
    return ProjectedIndel(target, position, ref, alt, strand)


def _read(seq: _Sequence, chrom: str, start1: int, length: int) -> str | None:
    """``length`` bases from the 1-based ``start1``, or None off the contig or not A/C/G/T."""
    if start1 < 1:
        return None
    try:
        bases = seq.fetch(chrom, start1 - 1, start1 - 1 + length)
    except PositionOutsideContig:
        return None
    return bases if len(bases) == length and set(bases) <= set("ACGT") else None


def lifted_indel(
    blocks: BlockLookup, seq: IndelSequence, chrom: str, pos: int, ref: str, alt: str
) -> ProjectedIndel | None:
    """Where a build's lift places the indel ``chrom:pos:ref:alt``, or None where the
    chain does not keep its REF span in one block (`lift_unmapped`).

    A span `project_indel_span` places and checks is returned anchored. One it places
    but cannot keep is returned as projected, untrimmed, for the rule downstream that
    names its reason: on an alt contig, the lift's off-primary rule (`lift_off_primary`);
    a REF GRCh38 does not carry, or a span off the sequence, the CPRA owner's, which
    compares the whole projected REF (`lift_reference_mismatch`,
    `allele_not_reference`)."""
    placed = _placed_span(blocks, chrom, pos, len(ref))
    if placed == SPAN_UNPLACED:
        return None
    checked = project_indel_span(blocks, seq, chrom, pos, ref, alt)
    if isinstance(checked, ProjectedIndel):
        return checked
    first = blocks(chrom, pos - 1)
    if first is None:  # `_placed_span` placed it; a lookup that changed its mind places none
        return None
    target = first.target[3:] if first.target.lower().startswith("chr") else first.target
    leftmost = min(first.target_of(pos - 1), first.target_of(pos - 1 + len(ref) - 1)) + 1
    if first.strand == "-":
        ref, alt = reverse_complement(ref), reverse_complement(alt)
    return ProjectedIndel(target, leftmost, ref, alt, first.strand)


def pyliftover_blocks(engine: Any) -> BlockLookup:
    """A `BlockLookup` over a ``pyliftover.LiftOver``'s chain index: the highest-scoring
    block holding the position, as `convert_coordinate` takes it."""

    def lookup(chrom: str, position0: int) -> ChainBlock | None:
        bare = chrom[3:] if chrom.lower().startswith("chr") else chrom
        found = engine.chain_file.query(f"chr{bare}", position0) or []
        best = max(found, key=lambda hit: hit[2][1].score, default=None)
        if best is None:
            return None
        source_start, source_end, (target_start, chain) = best
        return ChainBlock(
            source_start, source_end, str(chain.target_name), int(target_start),
            int(chain.target_size), str(chain.target_strand), id(chain),
        )

    return lookup
