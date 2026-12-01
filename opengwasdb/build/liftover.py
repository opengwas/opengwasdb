"""Batch hg19 → hg38 liftover utility for the build pipelines.

Converts a collection of (bare_chrom, pos, ref, alt) tuples in hg19
coordinates to hg38 coordinates, and to ALIDs, in a single pass using one
LiftOver object.

A chain block has an orientation, and on a reverse-strand block the source's
alleles are read on the other strand of the target. Until issue #284 this lift
ignored that: it took the target coordinate and kept the source's alleles,
so every reverse-strand SNP was stored under an hg38 position carrying
hg19-strand alleles -- a variant the resolver's `oriented_variant` (which does
complement) could never match. The projection now comes from that same helper
(`opengwasdb.readers.gwas_vcf.project_lifted_alleles`), so the two lifts agree
by construction rather than by coincidence.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

from ogquery.cpra import ReferenceSequence

from opengwasdb.readers.gwas_vcf import project_lifted_alleles
from opengwasdb.store_reader.alid import parse_canonical_alid

# Re-exported: opengwasdb-stores imports `normalise_build` from here.
from opengwasdb.store_reader.assembly import normalise_build as normalise_build
from opengwasdb.store_reader.identity import is_primary_contig
from opengwasdb.variants.normalise import canonical_alid, ref_is_a1
from opengwasdb.variants.reference import iter_reference_alids
from opengwasdb.variants.span_lift import (
    PlacedIndel,
    SpanDrop,
    chain_contig,
    place_indel_span,
    pyliftover_blocks,
    reverse_complement,
    span_in_one_block,
)

log = logging.getLogger(__name__)

#: A source variant as the lift is given it: ``(chrom, pos, ref, alt)``.
SourceVariantKey = tuple[str, int, str, str]

#: What a build records as `provenance.chain_file` when it lifted with pyliftover's
#: built-in hg19->hg38 chain rather than a chain file it was given.
BUILTIN_CHAIN_LABEL = "pyliftover_builtin_hg19_hg38"


class LiftoverFailureError(RuntimeError):
    """Raised when the liftover failure rate exceeds the configured threshold."""


class IndelLiftRefused(ValueError):
    """An indel reached `lifted_rows`, which places an allele pair by its first base.

    That is right for an SNV and wrong for an indel: on a reverse-strand block the
    first base is the last of the span, and the alleles are complemented without
    being reversed, so the lifted ALID names a variant GRCh38 does not carry (729 of
    1,456 such Pan-UKB indels, ADR 0108); on a forward block nothing checks that the
    span stays in one block. Until ADR 0108 §3's span projection is built, every
    caller refuses the batch, as the GWAS-VCF reader refuses an indel under a lift
    (ADR 0044). No published Store holds a lifted indel.
    """


class LiftedAlleleMismatchError(ValueError):
    """A lifted variant's alleles disagree with the reference at its hg38 position.

    The rule the issue asked for: the lift moved the variant, and the reference
    is the authority on what lives at the position it moved to. A disagreement
    means the lift produced a variant that does not exist -- the shape of
    failure #284 was, at every reverse-strand SNP.
    """


@dataclass(frozen=True)
class LiftedRow:
    """One lifted source variant: its hg38 coordinate and projected alleles.

    ``effect_allele``/``other_allele`` are the source's ``ref``/``alt`` as they
    read *on the target assembly*, which on a reverse-strand chain block means
    complemented. They are kept in source order -- not sorted -- because the
    caller needs to know which of them the source called the effect allele in
    order to sign its statistics (``orient_to_canonical().flipped``).

    ``strand`` is the chain block's orientation, recorded rather than consumed:
    the allele check reads it to know which spelling of a variant the reference
    *should* carry, so a lift that stops projecting its alleles still says what
    it was supposed to do (issue #284).
    """

    chromosome: str
    position: int
    effect_allele: str
    other_allele: str
    strand: str = "+"

    @property
    def alid(self) -> str:
        return canonical_alid(self.chromosome, self.position, self.effect_allele, self.other_allele)


def statistics_swap(source: SourceVariantKey, row: LiftedRow) -> bool:
    """Whether the lift swapped which allele is canonical, so z and EAF must follow.

    A source reader signs a statistic against the source-assembly ALID's A1
    (`alid_alleles`: the upper-cased pair sorted, or an indel's reference), by
    `opengwasdb.readers.orientation`'s rule. A reverse-strand block
    complements both alleles, and a complement reverses their alphabetical
    order -- or, for a palindromic pair, maps A1 onto A2 -- so the projected
    alleles a Dense or Hybrid build stores may call the *other* allele A1. The
    stored z is then the negation of the source's and the stored frequency is
    ``1 - eaf``, exactly as BESD orients a probe (issue #284).

    Computed from the row's projected alleles in source order. An indel's ALID
    spells its reference first on either assembly -- the projected `ref` is
    the release assembly's reference (ADR 0079) -- so a lift never swaps one.
    """
    projected_ref, projected_alt = row.effect_allele, row.other_allele
    return ref_is_a1(source[2], source[3]) != ref_is_a1(projected_ref, projected_alt)


def build_liftover_lookup(
    variants: Iterable[SourceVariantKey],
    from_build: str = "hg19",
    to_build: str = "hg38",
    failure_threshold: float = 0.01,
    chain_file: str | Path | None = None,
) -> dict[SourceVariantKey, str]:
    """Convert hg19 (bare_chrom, pos, ref, alt) tuples to hg38 ALIDs.

    Returns a dict mapping each input tuple to its hg38 ALID
    (``chr:pos:A1:A2`` by `alid_alleles`: the pair sorted, an indel's reference
    first), with the
    alleles projected onto the mapping's strand (issue #284). Variants that
    fail liftover are omitted; a warning is logged.

    When the failure rate exceeds ``failure_threshold``, ``LiftoverFailureError``
    is raised before any output is returned.

    The ``LiftOver`` object is cached per process (`_liftover_engine`), so a
    batch of window-task workers each loads the chain once (issue #197).

    Parameters
    ----------
    variants:
        Iterable of ``(bare_chrom, pos, ref, alt)`` tuples.  Both bare (``1``)
        and chr-prefixed (``chr1``) chrom forms are accepted.
    from_build / to_build:
        Genome build identifiers.  Ignored when ``chain_file`` is provided.
    failure_threshold:
        Maximum allowed fraction of failures before raising.  Default 0.01 (1%).
    chain_file:
        Path to a chain file.  When provided, ``LiftOver`` is initialised from
        the file rather than by downloading by build name.
    """
    lifted, attempts, failures = lifted_rows(
        variants, from_build=from_build, to_build=to_build, chain_file=chain_file
    )
    enforce_liftover_threshold(
        attempts,
        failures,
        from_build=normalise_build(from_build),
        to_build=normalise_build(to_build),
        failure_threshold=failure_threshold,
    )
    return {key: row.alid for key, row in lifted.items()}


def lift_hg19_to_hg38(
    variants: Iterable[SourceVariantKey],
    *,
    chain_file: str | Path | None = None,
    failure_threshold: float = 0.01,
) -> dict[SourceVariantKey, LiftedRow]:
    """`lifted_rows` for the hg19→hg38 lift every builder performs, threshold applied.

    The pair -- lift, then refuse a batch whose failure rate exceeds the
    threshold -- is one operation for every caller that lifts a source union
    (the Dense and Hybrid Pass 1, the Hybrid off-reference fold and the BESD
    builder), so it lives here rather than being spelled out four times. A CPRA
    build, which lifts indels too, calls `lift_hg19_to_hg38_spans`.
    """
    return lift_hg19_to_hg38_spans(
        variants, chain_file=chain_file, failure_threshold=failure_threshold, sequence=None
    ).rows


def lift_hg19_to_hg38_spans(
    variants: Iterable[SourceVariantKey],
    *,
    chain_file: str | Path | None,
    failure_threshold: float,
    sequence: ReferenceSequence | None,
) -> LiftBatch:
    """`lift_batch` hg19→hg38, its threshold applied: `lift_hg19_to_hg38` for a build that
    places indels by their span (a CPRA build, #517, given GRCh38's ``sequence``)."""
    batch = lift_batch(
        variants, from_build="hg19", to_build="hg38", chain_file=chain_file, sequence=sequence
    )
    enforce_liftover_threshold(
        batch.attempts,
        batch.failures,
        from_build="hg19",
        to_build="hg38",
        failure_threshold=failure_threshold,
    )
    return batch


def enforce_liftover_threshold(
    attempts: int,
    failures: int,
    *,
    from_build: str,
    to_build: str,
    failure_threshold: float,
) -> None:
    """Log the failure rate and raise when it exceeds ``failure_threshold``.

    The one place the threshold rule lives: `build_liftover_lookup` applies it
    to a whole batch, and a builder that lifts through `lifted_rows` (for the
    per-row strand it needs) applies it here instead, rather than restating it.
    """
    if not (attempts and failures):
        return
    rate = failures / attempts
    log.warning(
        "Liftover %s→%s: %d/%d variants failed (%.1f%%)",
        from_build, to_build, failures, attempts, rate * 100,
    )
    if rate > failure_threshold:
        raise LiftoverFailureError(
            f"Liftover failure rate {rate:.1%} ({failures}/{attempts}) exceeds "
            f"threshold {failure_threshold:.1%}"
        )


#: One ``LiftOver`` per process, keyed by build pair and chain file. A worker
#: pool that lifts one window per task must not reload the chain each task.
_LIFTOVER_CACHE: dict[tuple[str, str, str | None], Any] = {}


def _liftover_engine(from_build: str, to_build: str, chain_file: str | Path | None) -> Any:
    """The cached ``LiftOver`` for this build pair (issue #197)."""
    key = (
        normalise_build(from_build),
        normalise_build(to_build),
        str(chain_file) if chain_file is not None else None,
    )
    engine = _LIFTOVER_CACHE.get(key)
    if engine is None:
        try:
            from pyliftover import LiftOver  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "pyliftover is required for coordinate liftover: pip install pyliftover"
            ) from exc
        engine = LiftOver(str(chain_file)) if chain_file is not None else LiftOver(key[0], key[1])
        _LIFTOVER_CACHE[key] = engine
    return engine


_Key = TypeVar("_Key")


def off_primary_keys(rows: Mapping[_Key, LiftedRow]) -> list[_Key]:
    """The keys, in row order, of the lifted ``rows`` the chain put on a contig that is not primary: an alt,
    random or unplaced contig (#376), where no Store row can be. The one place the lifted
    target's contig is judged, for routing's split and for the alignment tool alike."""
    return [key for key, row in rows.items() if not is_primary_contig(row.chromosome)]


class LiftBatch(NamedTuple):
    """`lift_batch`'s result: the rows it placed, how many sites it tried and how many
    the chain placed nowhere (the failure rate's terms), and, on a CPRA build (given a
    sequence), each site the lift dropped, with the reason (`SpanDrop`): an indel its span
    projection dropped, and any other site the chain placed nowhere (`lift_unmapped`, spec
    §4.1). Without a sequence it is always empty."""

    rows: dict[SourceVariantKey, LiftedRow]
    attempts: int
    failures: int
    dropped: dict[SourceVariantKey, SpanDrop]


def lifted_rows(
    variants: Iterable[SourceVariantKey],
    *,
    from_build: str = "hg19",
    to_build: str = "hg38",
    chain_file: str | Path | None = None,
) -> tuple[dict[SourceVariantKey, LiftedRow], int, int]:
    """Lift a batch of source tuples; return ``(rows, attempts, failures)``: `lift_batch`
    without a sequence, so an indel is refused (`IndelLiftRefused`)."""
    batch = lift_batch(
        variants, from_build=from_build, to_build=to_build, chain_file=chain_file, sequence=None
    )
    return batch.rows, batch.attempts, batch.failures


def lift_batch(
    variants: Iterable[SourceVariantKey],
    *,
    from_build: str,
    to_build: str,
    chain_file: str | Path | None,
    sequence: ReferenceSequence | None,
) -> LiftBatch:
    """Lift a batch of source tuples (`LiftBatch`).

    ``rows`` holds only the successful entries, each with its hg38 coordinate
    and its alleles projected onto the mapping's strand (issue #284) -- what a
    caller needs to sign statistics, which an ALID string alone cannot say.
    The failure *rate* is deliberately not enforced here: a caller that lifts
    one window per worker aggregates the counts across workers and enforces the
    threshold once, before writing any artifact (issue #197).

    An indel is placed only given the release assembly's ``sequence`` (a CPRA build,
    #517): by its REF span, through `span_lift.place_indel_span` (ADR 0108 §3), which
    re-anchors it on a reverse-strand block and neither checks nor normalises it: the
    CPRA owner does both when the site is settled, so a lift collision is judged on this
    placement (spec §4.0). An indel the projection drops is in ``dropped`` with its
    reason, and counts as a failure when the chain places it nowhere (`lift_unmapped`);
    so, given a sequence, is an SNV or substitution the chain places nowhere (spec §4.1),
    which a build without one only counts.
    Without a sequence the batch is refused with `IndelLiftRefused`, naming how many
    indels it held (#479). A multi-base substitution is placed by its whole span, and
    reverse-complemented on a reverse-strand block (`_place_span`).

    Where a position maps under more than one chain block the highest-scoring
    mapping is taken, which is this lift's long-standing behaviour. The
    resolver's `oriented_variant` refuses such a row instead (ADR 0044); that
    difference belongs to the resolver's one-variant-at-a-time contract and is
    left as it was.
    """
    engine = _liftover_engine(from_build, to_build, chain_file)
    result: dict[SourceVariantKey, LiftedRow] = {}
    attempts = 0
    failures = 0
    indels: list[SourceVariantKey] = []
    dropped: dict[SourceVariantKey, SpanDrop] = {}
    blocks = None if sequence is None else pyliftover_blocks(engine)
    for chrom, pos, ref, alt in variants:
        if len(ref) != len(alt):
            if blocks is None or sequence is None:
                indels.append((chrom, pos, ref, alt))
                continue
            attempts += 1
            indel = place_indel_span(blocks, sequence, chrom, pos, ref, alt)
            if isinstance(indel, PlacedIndel):
                result[(chrom, pos, ref, alt)] = LiftedRow(
                    indel.chromosome, indel.position, indel.ref, indel.alt, indel.strand
                )
                continue
            dropped[(chrom, pos, ref, alt)] = indel
            failures += indel is SpanDrop.LIFT_UNMAPPED
            continue
        attempts += 1
        placed = _place_span(engine, chrom, pos, len(ref))
        if placed is None:
            failures += 1
            if blocks is not None:
                dropped[(chrom, pos, ref, alt)] = SpanDrop.LIFT_UNMAPPED
            continue
        new_bare, new_pos, strand = placed
        effect, other = project_lifted_alleles(strand, ref, alt)
        result[(chrom, pos, ref, alt)] = LiftedRow(new_bare, new_pos, effect, other, strand)
    if indels:
        raise _refusal(indels, from_build, to_build)
    return LiftBatch(result, attempts, failures, dropped)


def _refusal(indels: list[SourceVariantKey], from_build: str, to_build: str) -> IndelLiftRefused:
    named = ", ".join(":".join(map(str, key)) for key in indels[:3])
    return IndelLiftRefused(
        f"{len(indels)} indel(s) reached the {from_build}->{to_build} lift (e.g. {named}), "
        "which places a variant by its first base and would store an indel at a spelling "
        "the target assembly does not carry. Lifting an indel needs ADR 0108 §3's span "
        "projection, which is not built: lift the source to the release assembly by its "
        "spans, or leave its indels out of the source"
    )


def _place_span(engine: Any, chrom: str, pos: int, length: int) -> tuple[str, int, str] | None:
    """Where the chain puts the ``length`` bases from ``pos``: ``(bare chrom, the span's
    leftmost 1-based position, strand)``, or ``None``. A one-base variant is `_place`'s.
    A longer one is placed by the rule every span shares, an indel's included
    (`span_in_one_block`): one chain block holds both its ends. A span the chain breaks,
    or carries across a block boundary or from one chain into another, is placed
    nowhere rather than by its first base (#479, #517, ADR 0108 §3)."""
    if length == 1:
        return _place(engine, chrom, pos)
    return span_in_one_block(pyliftover_blocks(engine), chrom, pos, length)


def _place(engine: Any, chrom: str, pos: int) -> tuple[str, int, str] | None:
    """Where the chain puts one 1-based position: ``(bare chrom, 1-based pos, strand)``,
    or ``None`` when it places it nowhere. The one place a position is converted."""
    key = chain_contig(chrom, engine.chain_file.chain_index)
    mapped = engine.convert_coordinate(key, pos - 1)  # 1-based → 0-based
    if not mapped:
        return None
    new_bare: str = mapped[0][0]
    if new_bare.lower().startswith("chr"):
        new_bare = new_bare[3:]
    return new_bare, int(mapped[0][1]) + 1, str(mapped[0][2])  # 0-based → 1-based


def lifted_positions(
    positions: Iterable[tuple[str, int]],
    *,
    from_build: str = "hg19",
    to_build: str = "hg38",
    chain_file: str | Path | None = None,
) -> list[tuple[str, int] | None]:
    """Lift bare ``(chrom, pos)`` positions with the same engine and chain as `lifted_rows`.

    One entry per input, in order: the lifted ``(bare chrom, pos)``, or ``None``
    where the chain places it nowhere. There are no alleles and no strand, for a
    caller (a Trait's position) that lifts a place rather than a variant. The
    threshold is the caller's to apply, as it is for `lifted_rows`.
    """
    engine = _liftover_engine(from_build, to_build, chain_file)
    out: list[tuple[str, int] | None] = []
    for chrom, pos in positions:
        placed = _place(engine, chrom, pos)
        out.append(None if placed is None else (placed[0], placed[1]))
    return out


def liftover_batch(
    variants: Iterable[SourceVariantKey],
    *,
    from_build: str = "hg19",
    to_build: str = "hg38",
    chain_file: str | Path | None = None,
) -> tuple[dict[SourceVariantKey, str], int, int]:
    """Lift a batch of hg19 tuples; return ``(mapping, attempts, failures)``.

    ``mapping`` holds only the successful raw-tuple -> hg38 ALID entries, as
    `lifted_rows` computes them.
    """
    rows, attempts, failures = lifted_rows(
        variants, from_build=from_build, to_build=to_build, chain_file=chain_file
    )
    return {key: row.alid for key, row in rows.items()}, attempts, failures


# ── Reference alleles at the lifted position (issue #284) ────────────────────

#: A position on the reference assembly: ``(bare chrom, 1-based pos)``.
PositionKey = tuple[str, int]
#: The unordered allele pair a reference variant carries at one position.
AllelePair = frozenset[str]


def read_reference_alleles(
    path: str | Path, positions: Collection[PositionKey], *, cpras: bool = False
) -> dict[PositionKey, set[AllelePair]]:
    """The allele pairs a Variant Reference carries at `positions`, streamed.

    Reads any of the Variant Reference shapes the Dense builders already accept
    -- a plain ALID list, a ``*.variant-ref.tsv.gz`` artifact, or a Store
    Variant Table (``alid`` column) -- by its ``alid`` column when it has a
    header and by each line's first field otherwise, exactly as
    `opengwasdb.variants.reference` classifies them.

    Only the requested positions are retained. A nine-million-variant panel
    streamed against a build's lifted set is a dict the size of the
    intersection, not of the panel: the alternative is either gigabytes of
    source keys or no check at all.

    The reference must be on the release's Reference Assembly; nothing in an
    ALID says which assembly it is on, so a caller that hands over an hg19 list
    gets the disagreement it asked for.
    """
    wanted = set(positions)
    pairs: dict[PositionKey, set[AllelePair]] = {}
    # ``cpras``: a 0.4.0 build's reference, version 2, whose keys are CPRAs (#517); an
    # allele pair is a set either way.
    for token in iter_reference_alids(path, cpras=cpras):
        parsed = parse_canonical_alid(token)
        if parsed is None:
            raise ValueError(f"reference {path} contains invalid ALID {token!r}")
        key = (parsed.chromosome, parsed.position)
        if key in wanted:
            pairs.setdefault(key, set()).add(
                frozenset({parsed.effect_allele, parsed.other_allele})
            )
    return pairs


@dataclass(frozen=True)
class LiftedAlleleCheck:
    """What one build's lifted alleles were checked against, and what happened.

    `n_verified` are the lifted variants the reference names with the same
    allele pair; `n_other_variant` the positions where it names a *different*
    variant (a statement about the reference's coverage, not about the lift);
    `n_absent` the positions it says nothing about; `n_strand_contradicted` the
    lifted variants it spells on the other strand. Only the last is a defect.
    """

    n_lifted: int
    n_verified: int
    n_other_variant: int
    n_absent: int
    n_strand_contradicted: int = 0


def _complement(pair: frozenset[str]) -> frozenset[str]:
    """The pair as the other strand spells it: reverse-complemented, which for one base
    is its complement (#479)."""
    return frozenset(map(reverse_complement, pair))


def require_lifted_alleles_match_reference(
    lifted: Mapping[SourceVariantKey, LiftedRow],
    reference_path: str | Path,
    *,
    cpras: bool = False,
) -> LiftedAlleleCheck:
    """Fail when a reference spells a lifted variant the way the other strand does.

    The validation rule of issue #284, stated so that it can only fire on
    positive evidence. A Variant Reference is a list of variants, not a genome:
    a position it names with a *different* allele pair says nothing about
    whether this lift's variant exists -- the pair may be a second allele at a
    multi-allelic site, or the site's indel. What it cannot be is silent about
    is the case a strand-blind lift produced: there the reference holds the
    other-strand spelling of the very variant the lift stored (``A:G`` where the
    lift wrote ``C:T``), which is a disagreement about the strand and nothing
    else.

    Measured over eQTLGen's 8,932,843 `.esi` rows: the pre-#284 lift
    contradicted the reference at 1,654 variants against the EUR alid panel
    (6,769 against gnomAD v4 common), and the stratum-projected lift at none,
    while the "different variant at this position" count is identical (2,856 and
    132,671) before and after -- which is why that class is counted rather than
    failed.

    Only rows a reverse-strand block produced are checked. A forward-strand
    row's alleles are the source's own, so there is no projection for a
    reference to contradict, and a complementary pair at its position is an
    ordinary second variant at a multi-allelic site. The row's recorded strand
    is what decides -- not whether the alleles happen to differ from the
    source's -- so a lift that stops projecting still fails here rather than
    sliding into the "different variant" count.
    """
    pairs = read_reference_alleles(
        reference_path, [(row.chromosome, row.position) for row in lifted.values()],
        cpras=cpras,
    )
    mismatches: list[str] = []
    n_verified = 0
    n_other_variant = 0
    for source, row in lifted.items():
        expected = pairs.get((row.chromosome, row.position))
        if expected is None:
            continue
        stored = frozenset({row.effect_allele, row.other_allele})
        if stored in expected:
            n_verified += 1
            continue
        if row.strand == "-" and _complement(stored) in expected:
            reference_alleles = " or ".join(sorted(":".join(sorted(pair)) for pair in expected))
            mismatches.append(
                f"{row.alid} (lifted from {source[0]}:{source[1]}:{source[2]}:{source[3]}; "
                f"the reference carries {reference_alleles} there -- this variant's other "
                f"strand)"
            )
            continue
        n_other_variant += 1
    if mismatches:
        shown = "; ".join(mismatches[:5])
        more = f" and {len(mismatches) - 5} more" if len(mismatches) > 5 else ""
        raise LiftedAlleleMismatchError(
            f"{len(mismatches)} lifted variant(s) disagree with the reference about their "
            f"strand: the reference spells each of them on the other strand from the one "
            f"the lift stored, which is what a lift that ignores its mapping's strand "
            f"produces (issue #284): {shown}{more}. Reference: {reference_path}"
        )
    return LiftedAlleleCheck(
        n_lifted=len(lifted),
        n_verified=n_verified,
        n_other_variant=n_other_variant,
        n_absent=len(lifted) - n_verified - n_other_variant,
        n_strand_contradicted=len(mismatches),
    )
