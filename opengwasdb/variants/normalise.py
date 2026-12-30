"""Canonical variant identity and association orientation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from operator import methodcaller
from typing import Protocol

import numpy as np

# The variant order -- a chromosome's rank and sort key -- is the Store Reader's and the LD Store
# reader's, and its one owner is ogquery (opengwas/ogquery#2): re-exported here for the builders
# and callers (ogdb-api imports `chromosome_sort_key` from opengwasdb.variants) that order by it.
from ogquery.identity import chromosome_rank as chromosome_rank
from ogquery.identity import chromosome_sort_key as chromosome_sort_key

# The read-side rules of identity are the Store Reader's (#464); this module builds
# a source row's canonical identity on them. Re-exported where a caller outside
# this repository imports them from here (opengwasdb-stores).
from opengwasdb.store_reader.identity import (
    VALID_BASES,
    InvalidAllele,
    MalformedIdentity,
    identity_allele,
    normalise_allele,
)
from opengwasdb.store_reader.identity import (
    VariantNormalisationError as VariantNormalisationError,
)
from opengwasdb.store_reader.identity import normalise_chromosome as normalise_chromosome

#: A one-base allele in either case: the cell nearly every row holds, checked
#: without a call.
_ONE_BASE = frozenset("ACGTacgt")


class LiftedOffPrimary(MalformedIdentity):
    """A lift places the row on an alt, random or unplaced contig (#376): a Store
    does not hold it, so a reader that lifts drops it and names it in its tally."""

    reason = "lift_off_primary"


class HmUnplaced(MalformedIdentity):
    """A GWAS Catalog row its harmoniser could not place (#410): in the pre-GWAS-SSF
    layout, `hm_code` 14 ("Required fields are not known"), 15 ("No matching variants
    in reference VCF") or 16 ("Multiple matching variants in reference VCF"). Its
    main-column position is the submitter's, which on real files is often a GRCh37
    position or one on an alt or random scaffold, so it names no variant and is
    dropped. So is a row it could not orient: an A/T or C/G SNV whose strand neither
    the harmoniser nor the rows beside it can tell (code 9, 17 or 18, ADR 0127), whose
    effect may be of either allele."""

    reason = "hm_unplaced"


class UndeclaredReference(MalformedIdentity):
    """An indel whose source declares neither allele the genome's reference.

    An indel's ALID spells its reference allele first (issue #381, ADR 0079):
    at a repeat, `G>GGGGCC` and `GGGGCC>G` are two variants, and only the
    source's declaration tells them apart. Without one no ALID can be formed,
    so the row is dropped and logged rather than stored under a guessed order.
    """

    reason = "indel_reference_undeclared"


class UnharmonisedIndel(UndeclaredReference):
    """An indel of a GWAS-SSF file with no harmoniser columns: nothing declares
    either allele the reference (issue #381)."""

    reason = "indel_ssf_unharmonised"


class HmColumnsIndel(UndeclaredReference):
    """An indel of a GWAS-SSF file that keeps the study's alleles in its main
    columns and the harmonised ones in `hm_*` columns: every such indel is
    dropped (owner, 7 Nov 2026; issue #381)."""

    reason = "indel_ssf_hm_columns"


class HmCodeIndel(UndeclaredReference):
    """An indel of a GWAS-SSF file whose harmonised alleles are its main columns,
    on a row whose harmoniser code is neither 10 nor 11 (issue #381)."""

    reason = "indel_ssf_hm_code"


class ReferenceDeclaration(Protocol):
    """Which rows of a source declare their other allele the genome's
    reference, and the fault an indel on a row that declares none is recorded
    under (`opengwasdb.readers.tabular.DeclaredReference`)."""

    @property
    def fault(self) -> type[UndeclaredReference]: ...

    def of_row(self, row: Mapping[str, str | None]) -> bool: ...

    def unplaced_row(self, row: Mapping[str, str | None]) -> bool: ...

    def unstranded_row(self, row: Mapping[str, str | None]) -> bool: ...

    @property
    def flags_unplaced(self) -> bool: ...


@dataclass
class IdentityFaults:
    """The rows one stream dropped for a malformed identity: ``(source key, reason)``.

    A source key is ``chromosome:position:ref:alt`` as the source spelt them.
    """

    rows: list[tuple[str, str]] = field(default_factory=list)

    def record(self, key: str, fault: MalformedIdentity) -> None:
        self.rows.append((key, fault.reason))


@dataclass(frozen=True)
class CanonicalVariant:
    """Store-local canonical variant identity before variant-index assignment."""

    chromosome: str
    position: int
    effect_allele: str
    other_allele: str

    @property
    def alid(self) -> str:
        return f"{self.chromosome}:{self.position}:{self.effect_allele}:{self.other_allele}"


def key_columns(keys: Sequence[str]) -> tuple[list[str], list[str], list[str], list[str]]:
    """``keys`` spelt ``chrom:pos:a:b`` (a `CanonicalVariant.alid`, an ALID, a CPRA) as
    four columns, split once: each key's chromosome, position as spelt, and two alleles
    in the key's order. A key of other than four fields is refused, naming the first."""
    fields = np.fromiter(map(methodcaller("count", ":"), keys), dtype=np.int64, count=len(keys))
    if len(keys) and not (fields == 3).all():
        raise ValueError(f"{keys[int(np.flatnonzero(fields != 3)[0])]!r} is not chrom:pos:a:b")
    flat = ":".join(keys).split(":") if len(keys) else []
    return flat[0::4], flat[1::4], flat[2::4], flat[3::4]


@dataclass(frozen=True)
class Orientation:
    """How a source association maps to canonical ALID orientation."""

    variant: CanonicalVariant
    flipped: bool


#: A source reader's own coordinate in (chromosome, position, other, effect) order.
SourceKey = tuple[str, int, str, str]


def folded_site(site: SourceKey) -> SourceKey:
    """Spell the site's alleles as identity does, keeping the source's order."""
    chrom, pos, ref, alt = site
    return chrom, int(pos), identity_allele(ref), identity_allele(alt)


def identity_alleles(alleles: Iterable[str]) -> list[str]:
    """`identity_allele` over a batch."""
    return list(map(identity_allele, alleles))


def identity_base(cell: bytes) -> str | None:
    """`normalise_allele` of a cell holding one base, at byte speed, else ``None``.

    The fast form of `identity_allele` for a reader's per-row hot path: the
    mask ``0xDF`` clears ASCII's case bit, and only the ALID alphabet is
    returned, so every other cell -- an indel, an empty cell, any other byte
    -- is left to `normalise_allele`.
    """
    stripped = cell.strip()
    if len(stripped) != 1:
        return None
    base = chr(stripped[0] & 0xDF)
    return base if base in VALID_BASES else None


def alid_alleles(ref: str, alt: str) -> tuple[str, str]:
    """``(A1, A2)`` of the variant whose reference allele is ``ref`` (spec §4, ADR 0079).

    Each allele spelt as `identity_allele` spells it. Alleles of one length --
    an SNV, or a multi-base substitution -- are sorted: the genome holds one
    sequence there, so `A>G` and `G>A` are one variant seen from either allele.
    An indel is written reference first: at a repeat, `G>GGGGCC` and
    `GGGGCC>G` are two variants, and a sorted ALID spelt both as the insertion
    (issue #381). The caller vouches that ``ref`` is the allele its source
    declares the reference: a reader drops an indel whose source declares none
    (`UndeclaredReference`), so no such row reaches an ALID.
    """
    ref, alt = identity_allele(ref), identity_allele(alt)
    if len(ref) != len(alt) or ref < alt:
        return ref, alt
    return alt, ref


def canonical_alid(chromosome: str, position: int | str, ref: str, alt: str) -> str:
    """The ALID of the variant whose reference allele is ``ref`` and alternate ``alt``.

    ``chr:pos:A1:A2``, by `alid_alleles`: an indel reference first, any other
    pair sorted. The one place an ALID is formed from raw alleles. An ALID
    read back -- a Variant Reference's, a variant list's -- is its own
    reference-first spelling, so ``canonical_alid(chrom, pos, a1, a2)`` of a
    parsed ALID is that ALID wherever it is canonical.
    """
    a1, a2 = alid_alleles(ref, alt)
    return f"{chromosome}:{position}:{a1}:{a2}"


def alid_allele_arrays(
    ref: np.ndarray, alt: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`alid_alleles` of each pair, for a reader's vectorised path: ``(A1, A2,
    indel)``, where ``indel`` marks the pairs whose alleles differ in length.

    Unlike `alid_alleles`, it spells nothing: every allele must already be
    spelt as `identity_allele` spells it, upper-case, or the alphabetical
    order it sorts by is not the ALID's. A contract test holds the two to one
    answer.
    """
    indel = np.char.str_len(ref.astype(str)) != np.char.str_len(alt.astype(str))
    ref_first = indel | (ref < alt)
    return np.where(ref_first, ref, alt), np.where(ref_first, alt, ref), indel


def sorted_alid_alleles(ref: str, alt: str) -> tuple[str, str]:
    """``(A1, A2)`` as a Store before format 0.2.2 spells them: every pair
    sorted, an indel's too (ADR 0079 §5). For reading such a Store; nothing
    writes this spelling."""
    a1, a2 = sorted((identity_allele(ref), identity_allele(alt)))
    return a1, a2


def ref_is_a1(ref: str, alt: str) -> bool:
    """Whether the ALID formed from ``ref`` and ``alt`` spells ``ref`` first."""
    return alid_alleles(ref, alt)[0] == identity_allele(ref)


def allele_fault(*alleles: str | None) -> InvalidAllele | None:
    """Why the first of ``alleles`` outside the ALID alphabet is, or ``None``.

    `normalise_allele`'s rule, for a reader that forms no `Orientation`: an
    allele is judged as identity spells it (`identity_allele`), so ``a`` is in
    the alphabet. A one-base cell costs a set lookup. A missing cell (``None``)
    is empty.
    """
    for allele in alleles:
        if allele in _ONE_BASE:
            continue
        try:
            normalise_allele(allele or "")
        except InvalidAllele as fault:
            return fault
    return None


def undeclared_reference(
    first: str, second: str, *, other_is_reference: bool
) -> UndeclaredReference | None:
    """`UndeclaredReference` for an indel whose source declares no reference, else ``None``.

    ``first`` and ``second`` have passed `allele_fault`. ``other_is_reference``
    is the source's declaration for the row: that its other allele -- its
    `ref`, beside an effect allele that is its `alt` -- is the genome's
    reference. Alleles of one length need none (`alid_alleles`).
    """
    if other_is_reference or len(first.strip()) == len(second.strip()):
        return None
    return UndeclaredReference(
        f"indel {second.strip()!r}/{first.strip()!r} has no declared reference allele"
    )


def chromosome_fault(chromosome: str) -> MalformedIdentity | None:
    """Why a row's chromosome is malformed (#365), or ``None``: `identity_fault`
    for a source whose alleles are judged elsewhere. A chromosome refused for
    another reason (an unsupported number) is not this rule's."""
    try:
        normalise_chromosome(chromosome)
    except VariantNormalisationError as refused:
        return refused if isinstance(refused, MalformedIdentity) else None
    return None


def identity_fault(
    chromosome: str, effect: str | None, other: str | None, *, other_is_reference: bool
) -> MalformedIdentity | None:
    """Why a row's identity is malformed (#365), or ``None``, in
    `orient_to_canonical`'s order: the chromosome, the alleles, then, for an
    effect and an other allele of different lengths, whether the source
    declares the other allele the reference (`undeclared_reference`, #381).

    A chromosome refused for another reason (an unsupported number) is not this
    rule's, and neither are the row's alleles then: `orient_to_canonical`
    refuses the row for its chromosome first.
    """
    try:
        normalise_chromosome(chromosome)
    except VariantNormalisationError as refused:
        return refused if isinstance(refused, MalformedIdentity) else None
    return allele_fault(effect, other) or undeclared_reference(
        effect or "", other or "", other_is_reference=other_is_reference
    )


def orient_to_canonical(
    chromosome: str,
    position: int | str,
    source_effect_allele: str,
    source_other_allele: str,
    *,
    other_is_reference: bool,
) -> Orientation:
    """The row's ALID (`alid_alleles`), and whether its effect allele is not A1.

    ``other_is_reference`` is the source's declaration that the other allele
    is the genome's reference (its `ref`, beside an `alt` effect allele). An
    indel is placed only by it (ADR 0079): without one it raises
    `UndeclaredReference`, which every reader drops and Admission logs.

    If the source effect allele is not the canonical A1, signed statistics must
    be negated by the caller.
    """

    # A malformed identity is judged before the position (#365), so a row is
    # dropped for the same reason whichever reader forms it.
    chrom = normalise_chromosome(chromosome)
    effect = normalise_allele(source_effect_allele)
    other = normalise_allele(source_other_allele)
    try:
        pos = int(position)
    except (TypeError, ValueError) as exc:
        raise VariantNormalisationError(f"invalid position {position!r}") from exc
    if pos <= 0:
        raise VariantNormalisationError(f"invalid position {position!r}")

    if effect == other:
        raise VariantNormalisationError("effect and other alleles are identical")
    undeclared = undeclared_reference(effect, other, other_is_reference=other_is_reference)
    if undeclared is not None:
        raise undeclared

    a1, a2 = alid_alleles(other, effect)
    variant = CanonicalVariant(chromosome=chrom, position=pos, effect_allele=a1, other_allele=a2)
    return Orientation(variant=variant, flipped=(effect != a1))


def oriented_alid(
    chromosome: str, position: int, effect: str, other: str, *, other_is_reference: bool
) -> tuple[str, bool] | None:
    """`orient_to_canonical`'s ALID and flip, for a row whose identity is already judged.

    For a reader's per-row hot path: ``chromosome`` is `normalise_chromosome`'s
    and ``position`` positive, and both alleles have passed `allele_fault`, so
    `identity_allele` spells them as `normalise_allele` would. ``None`` where
    `orient_to_canonical` refuses the pair: one allele spelt twice, or an
    indel its source declares no reference for, which a reader judges first
    (`undeclared_reference`) so it is logged. A contract test holds the two
    to one answer.
    """
    snv = _SNV_ORIENTATION.get((effect, other))
    if snv is not None:
        first, second, flipped = snv
        return f"{chromosome}:{position}:{first}:{second}", flipped
    effect, other = identity_allele(effect), identity_allele(other)
    if effect == other:
        return None
    if len(effect) != len(other):
        if not other_is_reference:
            return None
        return f"{chromosome}:{position}:{other}:{effect}", True
    if effect < other:
        return f"{chromosome}:{position}:{effect}:{other}", False
    return f"{chromosome}:{position}:{other}:{effect}", True


#: `oriented_alid`'s answer for every pair of distinct one-base alleles, in
#: either case: ``(A1, A2, flipped)``, formed by `identity_allele`.
_SNV_ORIENTATION: dict[tuple[str, str], tuple[str, str, bool]] = {
    (effect, other): (
        min(identity_allele(effect), identity_allele(other)),
        max(identity_allele(effect), identity_allele(other)),
        identity_allele(effect) > identity_allele(other),
    )
    for effect in _ONE_BASE
    for other in _ONE_BASE
    if identity_allele(effect) != identity_allele(other)
}


def orient_or_drop(
    chromosome: str | None,
    position: int | str | None,
    source_effect_allele: str | None,
    source_other_allele: str | None,
    faults: IdentityFaults | None = None,
    *,
    declaration: ReferenceDeclaration,
    row: Mapping[str, str | None],
) -> Orientation | None:
    """`orient_to_canonical`, or ``None`` for a row that names no variant.

    Whether the other allele is the reference is ``declaration``'s answer for
    ``row``, the row as a mapping of its header's names to its cells, and so is
    whether its harmoniser placed it at all: a row it did not place is dropped as
    `HmUnplaced` before anything else is judged (#410), unless the declaration
    flags such rows (`flags_unplaced`, #542). One that does orients the row at its
    raw position, for settlement to check against dbSNP, and drops it as
    `HmUnplaced` still where it names no variant at all, so a row it cannot keep is
    counted as it always was. An indel
    whose reference is undeclared is recorded under the declaration's fault,
    whose reason names why its source declares none (a GWAS-SSF layout).

    A malformed identity is recorded in ``faults`` under its source key
    (``chromosome:position:other:effect``, the source's ref then alt), for
    Association Admission to count and log (#365); every other refusal stays
    the reader's own silent drop. A cell a truncated row does not reach is
    ``None``, which is an empty cell: a missing chromosome or allele.
    """
    chromosome, position = chromosome or "", "" if position is None else position
    source_effect_allele = source_effect_allele or ""
    source_other_allele = source_other_allele or ""
    unplaced = declaration.unplaced_row(row)
    try:
        _refuse_unplaced(declaration, unplaced)
        _refuse_unstranded(declaration, row)
        return orient_to_canonical(
            chromosome,
            position,
            source_effect_allele,
            source_other_allele,
            other_is_reference=declaration.of_row(row),
        )
    except (MalformedIdentity, VariantNormalisationError) as fault:
        recorded = _recorded_fault(fault, unplaced, declaration.fault)
        if recorded is not None and faults is not None:
            key = f"{chromosome}:{position}:{source_other_allele}:{source_effect_allele}"
            faults.record(key, recorded)
        return None


def _refuse_unplaced(declaration: ReferenceDeclaration, unplaced: bool) -> None:
    """Refuse a row as `HmUnplaced` if its harmoniser placed it nowhere (#410) and
    ``declaration`` does not flag such rows for settlement to check (#542)."""
    if unplaced and not declaration.flags_unplaced:
        raise HmUnplaced("its harmoniser placed it nowhere")


def _refuse_unstranded(
    declaration: ReferenceDeclaration, row: Mapping[str, str | None]
) -> None:
    """Refuse a row as `HmUnplaced` if ``declaration`` says nothing tells its strand
    (ADR 0127)."""
    if declaration.unstranded_row(row):
        raise HmUnplaced("nothing tells its strand")


def _recorded_fault(
    fault: Exception, unplaced: bool, undeclared: type[UndeclaredReference]
) -> MalformedIdentity | None:
    """``fault`` as a row's drop is recorded, or None for a drop the reader keeps silent.
    Any row its harmoniser placed nowhere is recorded `HmUnplaced`, which no other reason
    may claim (#410, #542); every other malformed identity under `_named`."""
    if unplaced:
        if isinstance(fault, HmUnplaced):
            return fault
        return HmUnplaced(f"its harmoniser placed it nowhere, and {fault}")
    if isinstance(fault, MalformedIdentity):
        return _named(fault, undeclared)
    return None


def _named(fault: MalformedIdentity, undeclared: type[UndeclaredReference]) -> MalformedIdentity:
    """``fault``, an undeclared reference recorded under ``undeclared``'s reason."""
    return undeclared(str(fault)) if isinstance(fault, UndeclaredReference) else fault

