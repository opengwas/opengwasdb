"""The engine's variant key from format 0.4.0: a source site's CPRA, or why it has none.

Spec §4.0, ADR 0108 §7. A CPRA is formed by ogquery's `to_cpra` and nowhere else: this
module asks it, once per distinct source site, and turns its answer into what a build
needs. A site that forms one gets its CPRA and whether the source's effect allele is ALT
(`effect_is_alt`, which rides on the site's routing entry, spec §5). A site that forms
none gets the Admission reason its rows are dropped and counted under (`admission/17`'s
reasons, which `admission/18` keeps),
by spec §4.0's table: `to_cpra`'s status, the site's shape, and whether it was lifted.

A lifted SNV whose declared REF GRCh38 does not carry, but whose other allele GRCh38
does, is kept (#540, the owner's ruling of 1 Dec 2026; ADR 0108 ruling 2's note): the
assembly's reference changed between builds, not the variant. Its CPRA takes REF from
GRCh38, as `to_cpra` forms one whose other allele is declared, so the site's
``effect_is_alt`` signs its statistics for the resulting ALT as any native row's does,
and its verdict says so (``reference_changed``), for the build's
`lift_reference_changed` count. A lifted SNV GRCh38 carries neither allele of is still
`lift_reference_mismatch`, and a build refuses one GRCh38 carries the other allele of
(`require_lift_mismatches_carry_neither`), naming the Analysis and the source site, which
its callers add (`LiftMismatchCarriesAllele.naming`).

The genome is a required keyword (ADR 0108 §7), so a caller that forgets it fails at
type-check and at run time. `settle_sites` is the bulk form a build calls on its union:
its SNVs go to ogquery's `to_cpra_snvs` (`settle_snvs`), one call per primary contig,
which reads each distinct position once and gives `to_cpra`'s answer row for row; each
distinct substitution and indel is settled by `to_cpra` once. ogquery spells every
CPRA: nothing here forms one.

In the 0.3 series a key was the ALID (`opengwasdb.variants.normalise`), which this
replaces for a 0.4.0 build; the readers' ALID orientation stays an intermediate until
the panels and LD Stores are CPRA too (#517's later slices, #462).
"""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import batched
from pathlib import Path
from typing import Literal, Protocol, assert_never

import numpy as np
import numpy.typing as npt
from ogquery.cpra import DECLARED_REF_CODES, CpraStatus, ReferenceSequence, to_cpra, to_cpra_snvs
from ogquery.identity import is_primary_contig, normalise_allele, normalise_chromosome

from opengwasdb.store_reader.identity import VariantNormalisationError
from opengwasdb.variants.normalise import (
    LiftedOffPrimary,
    UndeclaredReference,
    canonical_alid,
    ref_is_a1,
)

#: Which of a site's two alleles its source declares the genome's reference, if either.
Declared = Literal["effect", "other"] | None


class CpraDrop(StrEnum):
    """The Admission reason a site that forms no CPRA is dropped and counted under (spec
    §4.0's table): the five `admission/17` adds, and the two older ones the table names;
    and `lift_rsid_disagrees`, a lifted site whose CPRA formed but whose source rsid dbSNP
    places far from it, which the routing drops after settling (#543,
    `routing.lift_rsid`). Each value is `opengwasdb.admission.rules.Reason`'s own string,
    which this layer cannot import; a test holds the two equal."""

    REF_MISMATCH = "ref_mismatch"
    ALLELE_NOT_REFERENCE = "allele_not_reference"
    INDEL_REFERENCE_MISMATCH = "indel_reference_mismatch"
    LIFT_REFERENCE_MISMATCH = "lift_reference_mismatch"
    CONTIG_NOT_PRIMARY = "contig_not_primary"
    INDEL_REFERENCE_UNDECLARED = UndeclaredReference.reason
    LIFT_OFF_PRIMARY = LiftedOffPrimary.reason
    LIFT_RSID_DISAGREES = "lift_rsid_disagrees"


REF_MISMATCH = CpraDrop.REF_MISMATCH
ALLELE_NOT_REFERENCE = CpraDrop.ALLELE_NOT_REFERENCE
INDEL_REFERENCE_MISMATCH = CpraDrop.INDEL_REFERENCE_MISMATCH
LIFT_REFERENCE_MISMATCH = CpraDrop.LIFT_REFERENCE_MISMATCH
CONTIG_NOT_PRIMARY = CpraDrop.CONTIG_NOT_PRIMARY
LIFT_RSID_DISAGREES = CpraDrop.LIFT_RSID_DISAGREES


class CpraGenome(ReferenceSequence, Protocol):
    """What CPRA formation reads: `ogquery.genome.ByteGenome`, as a build opens it."""

    @property
    def contigs(self) -> tuple[str, ...]: ...

    def length(self, chrom: str) -> int: ...

    def bases(self, chrom: str, positions: npt.ArrayLike) -> npt.NDArray[np.uint8]: ...


class GenomeLacksContig(ValueError):
    """A primary contig the genome does not hold: an incomplete genome, never a drop."""


@dataclass(frozen=True, slots=True)
class SourceSite:
    """One distinct source site (spec §4.0): where the source places it, its effect and
    other alleles as the source spells them, which one it declares the reference (if
    either), and whether its position was projected from another assembly by a lift.

    A lifted site's ``chromosome``, ``position`` and alleles are the projected ones, on
    GRCh38; its reverse-strand alleles are already complemented (spec §4.0, §5).
    ``declared`` and ``lifted`` have no default: a site whose source declares nothing
    says so (``declared=None``), so a forgotten declaration fails where it is made."""

    chromosome: str
    position: int
    effect: str
    other: str
    declared: Declared = field(kw_only=True)
    lifted: bool = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class CpraVerdict:
    """A site's CPRA and whether its effect allele is ALT, or the reason it has none.

    Exactly one of ``cpra`` and ``reason`` is set; ``ref``, ``alt`` and
    ``effect_is_alt`` are set with ``cpra``. ``reference_changed`` says a lifted SNV was
    formed with REF taken from GRCh38, the source's other allele (#540)."""

    cpra: str | None
    ref: str | None
    alt: str | None
    effect_is_alt: bool | None
    reason: CpraDrop | None
    reference_changed: bool = False

    @property
    def formed(self) -> bool:
        return self.cpra is not None


#: `to_cpra`'s name for the allele a site declares the reference: its effect allele is
#: `to_cpra`'s ``a1``, its other allele ``a2``.
_DECLARED_REF: dict[Declared, Literal["a1", "a2"] | None] = {
    "effect": "a1", "other": "a2", None: None,
}
#: The allele a lifted SNV's REF is taken from where GRCh38 contradicts its declared one:
#: the source's other allele (#540).
_CHANGED_REF: dict[Literal["a1", "a2"], Literal["a1", "a2"]] = {"a1": "a2", "a2": "a1"}


def _dropped(reason: CpraDrop) -> CpraVerdict:
    return CpraVerdict(None, None, None, None, reason)


def canonical_cpra(
    chromosome: str,
    position: int,
    effect: str,
    other: str,
    *,
    genome: CpraGenome,
    declared: Declared,
    lifted: bool,
) -> CpraVerdict:
    """The CPRA of one source site, or the Admission reason it has none (spec §4.0).

    ``declared`` names the allele the source declares the reference, or is None where it
    declares neither; it has no default, so a caller says which (ADR 0108 §7).

    Malformed alleles (empty, outside A/C/G/T, the two alike) raise ogquery's
    identity errors: a reader drops such a row before it reaches a site. A primary
    contig ``genome`` does not hold raises `GenomeLacksContig`."""
    site = SourceSite(chromosome, position, effect, other, declared=declared, lifted=lifted)
    return _settle(site, genome)


def settle_sites(
    sites: Iterable[SourceSite], *, genome: CpraGenome
) -> dict[SourceSite, CpraVerdict]:
    """`canonical_cpra` of every distinct site in ``sites``, each settled once: the SNVs
    in bulk (`settle_snvs`), every other site by `to_cpra` against ``genome``."""
    distinct = list(dict.fromkeys(sites))
    snvs = [site for site in distinct if _is_snv(site)]
    settled = dict(zip(snvs, settle_snvs(SnvSites.of(snvs), genome=genome).verdicts(),
                       strict=True))
    for site in distinct:
        if site not in settled:
            settled[site] = _settle(site, genome)
    return {site: settled[site] for site in distinct}


def require_axis_cpras(keys: Iterable[str], *, genome: CpraGenome, path: str | Path) -> None:
    """Check a supplied axis, including its unobserved rows, before retaining its keys.

    The Variant Reference reader has already checked the shape. The build treats
    REF as declared and refuses a key whose sequence or normalised spelling differs
    (spec §4.0). Changing it here would change the supplied axis.
    """
    for batch in batched(keys, 8192):
        sites = []
        for key in batch:
            chrom, pos, ref, alt = key.split(":")
            sites.append(SourceSite(chrom, int(pos), alt, ref, declared="other", lifted=False))
        verdicts = settle_sites(sites, genome=genome)
        for key, site in zip(batch, sites, strict=True):
            verdict = verdicts[site]
            if verdict.cpra != key:
                detail = verdict.reason if verdict.cpra is None else f"normalises to {verdict.cpra}"
                raise ValueError(f"{path}: axis CPRA {key}: {detail}")


def _settle(
    site: SourceSite, genome: CpraGenome, sequence: ReferenceSequence | None = None
) -> CpraVerdict:
    label = held_label(site.chromosome, genome)
    return _decided(site, label, genome if sequence is None else sequence)


def _decided(site: SourceSite, label: str | None, sequence: ReferenceSequence) -> CpraVerdict:
    """`to_cpra`'s verdict on ``site``, whose primary contig is ``label`` (None: off it)."""
    if label is None:
        return _dropped(CpraDrop.LIFT_OFF_PRIMARY if site.lifted else CONTIG_NOT_PRIMARY)
    effect, other = normalise_allele(site.effect), normalise_allele(site.other)
    declared = _DECLARED_REF[site.declared]
    result = to_cpra(label, site.position, effect, other, sequence=sequence, declared_ref=declared)
    if declared is not None and _reference_changes(result.status, site):
        # GRCh38 carries the other allele: REF is taken from it (#540). Where it carries
        # neither, the site stays the lifted mismatch it was.
        again = to_cpra(
            label, site.position, effect, other,
            sequence=sequence, declared_ref=_CHANGED_REF[declared],
        )
        if again.status is CpraStatus.OK:
            return CpraVerdict(again.cpra, again.ref, again.alt, again.a1_is_alt, None, True)
    if result.status is CpraStatus.OK:
        return CpraVerdict(result.cpra, result.ref, result.alt, result.a1_is_alt, None)
    return _dropped(_reason(result.status, site, indel=len(effect) != len(other)))


def _reference_changes(status: CpraStatus, site: SourceSite) -> bool:
    """Whether a declared site is asked again with its other allele as REF (#540): a
    lifted SNV whose declared REF GRCh38 does not carry. Only an SNV (`_is_snv`, the
    predicate that sends a site to the bulk path, which asks the same of every lifted
    mismatch): the ruling names no other shape, so a substitution or indel stays
    `lift_reference_mismatch`."""
    return status is CpraStatus.REF_MISMATCH and site.lifted and _is_snv(site)


def held_label(
    chromosome: str, genome: CpraGenome, held: Collection[str] | None = None
) -> str | None:
    """The site's primary contig label, or None for a site on any other contig."""
    try:
        label = normalise_chromosome(chromosome)
    except VariantNormalisationError:
        return None
    if not is_primary_contig(label):
        return None
    if label not in (genome.contigs if held is None else held):
        raise GenomeLacksContig(
            f"{chromosome}: the reference genome holds no primary contig {label} (it holds "
            f"{', '.join(genome.contigs)}); a CPRA build reads a whole primary assembly"
        )
    return label


#: The one-base alleles an SNV's bulk path takes, in either case.
_ONE_BASE = frozenset("ACGTacgt")


def _is_snv(site: SourceSite) -> bool:
    return site.effect in _ONE_BASE and site.other in _ONE_BASE


class FormedIsNoDrop(ValueError):
    """`to_cpra` formed a CPRA, which no Admission reason names: a caller's bug."""


def drop_reason(status: CpraStatus, *, lifted: bool, indel: bool) -> CpraDrop:
    """Spec §4.0's mapping of a `to_cpra` status onto the table's Admission reasons, by
    the site's shape and whether it was lifted: every status that forms none has one, and
    `CpraStatus.OK`, which forms one, raises (`FormedIsNoDrop`). A status ogquery adds
    fails type-checking here until it is mapped."""
    match status:
        case CpraStatus.REF_MISMATCH:
            if lifted:
                return CpraDrop.LIFT_REFERENCE_MISMATCH
            return CpraDrop.INDEL_REFERENCE_MISMATCH if indel else CpraDrop.REF_MISMATCH
        case CpraStatus.INDEL_UNRESOLVED:
            return CpraDrop.INDEL_REFERENCE_UNDECLARED
        case CpraStatus.ALLELE_NOT_REFERENCE | CpraStatus.OFF_SEQUENCE:
            return CpraDrop.ALLELE_NOT_REFERENCE
        case CpraStatus.OK:
            raise FormedIsNoDrop("a formed CPRA is not dropped: it has no Admission reason")
        case _:
            assert_never(status)


def _reason(status: CpraStatus, site: SourceSite, *, indel: bool) -> CpraDrop:
    return drop_reason(status, lifted=site.lifted, indel=indel)


# -- SNVs in bulk ------------------------------------------------------------------------

#: ogquery's declaration code for each `Declared`: the effect allele is `to_cpra`'s
#: ``a1`` and the other ``a2``.
_DECLARED_CODE = {declared: DECLARED_REF_CODES[name] for declared, name in _DECLARED_REF.items()}


@dataclass(frozen=True)
class SnvSites:
    """SNV sites as parallel arrays: each one's chromosome (as spelt), 1-based position,
    effect and other alleles (one ASCII byte each, any case), its declaration
    (`DECLARED_REF_CODES`' code for `to_cpra`'s ``a1``, the effect allele, and ``a2``,
    the other), and whether a lift placed it."""

    chromosome: npt.NDArray[np.object_]
    position: npt.NDArray[np.int64]
    effect: npt.NDArray[np.uint8]
    other: npt.NDArray[np.uint8]
    declared: npt.NDArray[np.uint8]
    lifted: npt.NDArray[np.bool_]

    @classmethod
    def of(cls, sites: Sequence[SourceSite]) -> SnvSites:
        """``sites``, each an SNV, as columns."""
        return cls(
            np.asarray([s.chromosome for s in sites], dtype=object),
            np.asarray([s.position for s in sites], dtype=np.int64),
            np.frombuffer("".join(s.effect for s in sites).encode("ascii"), dtype=np.uint8),
            np.frombuffer("".join(s.other for s in sites).encode("ascii"), dtype=np.uint8),
            np.asarray([_DECLARED_CODE[s.declared] for s in sites], dtype=np.uint8),
            np.asarray([s.lifted for s in sites], dtype=bool),
        )


@dataclass(frozen=True)
class SnvVerdicts:
    """Each SNV's verdict: ``cpra`` (as ogquery spelt it; None where none is formed), its
    ``ref`` and ``alt`` as ogquery answered them (ASCII bytes; 0 where none is formed),
    ``effect_is_alt`` (False where none is formed), ``reason``, the `CpraDrop` of a
    site that forms none (None where one is formed), and ``reference_changed``, a lifted
    SNV formed with REF taken from GRCh38, its source's other allele (#540)."""

    cpra: npt.NDArray[np.object_]
    ref: npt.NDArray[np.uint8]
    alt: npt.NDArray[np.uint8]
    effect_is_alt: npt.NDArray[np.bool_]
    reason: npt.NDArray[np.object_]
    reference_changed: npt.NDArray[np.bool_]

    def verdicts(self) -> list[CpraVerdict]:
        """Each row as `canonical_cpra` gives it."""
        out = []
        for cpra, ref, alt, is_alt, reason, changed in zip(
            self.cpra.tolist(), self.ref.tolist(), self.alt.tolist(),
            self.effect_is_alt.tolist(), self.reason.tolist(),
            self.reference_changed.tolist(), strict=True,
        ):
            if cpra is None:
                out.append(_dropped(reason))
                continue
            out.append(CpraVerdict(cpra, chr(ref), chr(alt), is_alt, None, changed))
        return out


def settle_snvs(sites: SnvSites, *, genome: CpraGenome) -> SnvVerdicts:
    """`canonical_cpra` of every SNV in ``sites``, in bulk, site for site the same.

    Each chromosome spelling is judged once (`held_label`), so `chr1` and `1` are one
    contig, and ogquery's `to_cpra_snvs` is asked once per primary contig: it reads each
    distinct position of the contig once and decides every row as `to_cpra` does. A
    lifted SNV whose declared REF GRCh38 does not carry is asked again with its other
    allele declared (#540), as `canonical_cpra` asks it. A status is mapped to its
    Admission reason by `drop_reason`, as for any site, and every lifted mismatch left
    is checked against the genome (`require_lift_mismatches_carry_neither`)."""
    n = len(sites.position)
    cpra = np.full(n, None, dtype=object)
    ref, alt = np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8)
    effect_is_alt = np.zeros(n, dtype=bool)
    reason = np.full(n, None, dtype=object)
    changed = np.zeros(n, dtype=bool)
    held = frozenset(genome.contigs)
    spellings, spelling = np.unique(sites.chromosome.astype(str), return_inverse=True)
    labels = [held_label(str(spelt), genome, held) for spelt in spellings]
    label_of_row = np.asarray(labels, dtype=object)[spelling.reshape(-1)]
    off = np.asarray([label is None for label in labels], dtype=bool)[spelling.reshape(-1)]
    reason[off & ~sites.lifted] = CpraDrop.CONTIG_NOT_PRIMARY
    reason[off & sites.lifted] = CpraDrop.LIFT_OFF_PRIMARY
    for label in sorted({label for label in labels if label is not None}):
        at = np.flatnonzero(label_of_row == label)
        answer = to_cpra_snvs(
            label, sites.position[at], sites.effect[at], sites.other[at], sites.declared[at],
            genome=genome,
        )
        cpra[at], ref[at], alt[at] = answer.cpra, answer.ref, answer.alt
        effect_is_alt[at] = answer.a1_is_alt
        status = answer.status.copy()
        formed = (cpra, ref, alt, effect_is_alt, changed)
        _change_lifted_references(sites, label, at, status, genome, formed)
        lifted = sites.lifted[at]
        for each in set(status.tolist()) - {CpraStatus.OK}:
            dropped = status == each
            for was_lifted in (False, True):
                rows = at[dropped & (lifted == was_lifted)]
                reason[rows] = drop_reason(each, lifted=was_lifted, indel=False)
        mismatched = at[reason[at] == CpraDrop.LIFT_REFERENCE_MISMATCH]
        require_lift_mismatches_carry_neither(
            label, sites.position[mismatched], sites.effect[mismatched],
            sites.other[mismatched], genome=genome, rows=mismatched,
        )
    return SnvVerdicts(cpra, ref, alt, effect_is_alt, reason, changed)


#: A `SnvVerdicts`' formed columns, filled in place: cpra, ref, alt, effect_is_alt and
#: reference_changed.
_Formed = tuple[
    npt.NDArray[np.object_], npt.NDArray[np.uint8], npt.NDArray[np.uint8],
    npt.NDArray[np.bool_], npt.NDArray[np.bool_],
]


def _change_lifted_references(
    sites: SnvSites, label: str, at: npt.NDArray[np.intp], status: npt.NDArray[np.object_],
    genome: CpraGenome, formed: _Formed,
) -> None:
    """Ask `to_cpra_snvs` again, with the other allele declared, for each lifted SNV of
    ``at`` whose declared REF GRCh38 does not carry (#540): where GRCh38 carries that
    allele the site is formed with it as REF, ``status`` set OK and its row of
    ``formed`` filled; elsewhere it keeps its mismatch."""
    which = np.flatnonzero((status == CpraStatus.REF_MISMATCH) & sites.lifted[at])
    if not len(which):
        return
    rows = at[which]
    other_declared = np.where(
        sites.declared[rows] == DECLARED_REF_CODES["a1"],
        DECLARED_REF_CODES["a2"], DECLARED_REF_CODES["a1"],
    ).astype(np.uint8)
    again = to_cpra_snvs(
        label, sites.position[rows], sites.effect[rows], sites.other[rows], other_declared,
        genome=genome,
    )
    ok = again.status == CpraStatus.OK
    kept, cpra, ref, alt, effect_is_alt, changed = rows[ok], *formed
    cpra[kept], ref[kept], alt[kept] = again.cpra[ok], again.ref[ok], again.alt[ok]
    effect_is_alt[kept], changed[kept] = again.a1_is_alt[ok], True
    status[which[ok]] = CpraStatus.OK


class LiftMismatchCarriesAllele(ValueError):
    """A lifted SNV dropped as `lift_reference_mismatch` whose GRCh38 base is one of its
    alleles: a site the build must have kept (#540), never a drop.

    ``rows`` are the offending rows' positions in what was settled, which knows no source
    site and no Analysis; ``sites`` are their source sites, once a caller that knows them
    says so. Each caller that knows more names it (`naming`), so a build's refusal says
    which Analysis and which variant (CONTRIBUTING's fail-loud rule)."""

    def __init__(
        self, message: str, rows: Sequence[int], sites: Sequence[Hashable] = ()
    ) -> None:
        super().__init__(message)
        self.rows = tuple(rows)
        self.sites = tuple(sites)

    def __reduce__(self) -> tuple[type[LiftMismatchCarriesAllele], tuple[str, tuple[int, ...],
                                                                       tuple[Hashable, ...]]]:
        """Rebuilt whole where it is unpickled: a process pool's worker sends it back to the
        build, which must raise this refusal, not a broken pool (#540)."""
        return type(self), (str(self), self.rows, self.sites)

    def by_analysis(
        self, analyses: Sequence[str], rank: int | None
    ) -> LiftMismatchCarriesAllele:
        """This refusal, said of the Analysis at ``rank`` in ``analyses`` (the manifest's
        order): the one whose source first read the refused site."""
        if rank is None or not 0 <= rank < len(analyses):
            return self.naming(
                "Analysis unknown (no source of this build is ranked as reading the site)"
            )
        return self.naming(f"Analysis {analyses[rank]!r}")

    def naming(
        self, what: str, sites: Sequence[Hashable] | None = None
    ) -> LiftMismatchCarriesAllele:
        """This refusal, said of ``what`` first: an Analysis, a source site."""
        return LiftMismatchCarriesAllele(
            f"{what}: {self}", self.rows, self.sites if sites is None else sites
        )


def require_lift_mismatches_carry_neither(
    label: str,
    positions: npt.NDArray[np.int64],
    effect: npt.NDArray[np.uint8],
    other: npt.NDArray[np.uint8],
    *,
    genome: CpraGenome,
    rows: npt.NDArray[np.intp] | None = None,
) -> None:
    """Refuse a `lift_reference_mismatch` SNV whose GRCh38 base, read here from
    ``genome`` and not from the settlement's answer, is either of its alleles (one byte
    each, any case): its REF must have been taken from GRCh38 (#540). The check every
    build makes of its lifted drops, so a settlement that drops such a site again fails
    the build rather than losing its rows in silence (spec §4.0). ``rows`` are the
    positions of these SNVs in what was settled, which the refusal carries (each SNV's
    own index where None)."""
    if not len(positions):
        return
    carried = genome.bases(label, positions) | 0x20
    held = (carried == (effect | 0x20)) | (carried == (other | 0x20))
    if held.any():
        offending = np.flatnonzero(held)
        first = int(offending[0])
        raise LiftMismatchCarriesAllele(
            f"{int(held.sum())} lifted SNV(s) dropped as lift_reference_mismatch carry an "
            f"allele GRCh38 holds (first: {label}:{int(positions[first])}, alleles "
            f"{chr(int(effect[first]))}/{chr(int(other[first]))}, GRCh38 "
            f"{chr(int(carried[first]) & ~0x20)}); such a site is kept, its REF taken from "
            "GRCh38 (spec §4.0, #540)",
            (offending if rows is None else rows[offending]).tolist(),
        )


# -- A CPRA read against a 0.3-keyed panel ------------------------------------------------


def panel_view(cpra: str) -> tuple[str, bool]:
    """``cpra`` as a 0.3-keyed panel names it: its ALID (`normalise.canonical_alid`: an
    SNV's alleles sorted, an indel's reference first), and whether a frequency signed for
    the CPRA's ALT must be complemented to be that ALID's A1's (`normalise.ref_is_a1`).

    The EAF orientation check's Reference EAF tables are keyed by ALID and give A1's
    frequency (spec §9.1) until the panels are CPRA too (#517's completion slice, #462),
    so a 0.4.0 build's ALT-signed frequencies are compared through this. An indel CPRA is
    left-aligned and a panel's ALID need not be, so a shifted indel is simply not found."""
    chrom, pos, ref, alt = cpra.split(":")
    return canonical_alid(chrom, pos, ref, alt), ref_is_a1(ref, alt)
