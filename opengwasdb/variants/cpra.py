"""The engine's variant key from format 0.4.0: a source site's CPRA, or why it has none.

Spec §4.0, ADR 0108 §7. A CPRA is formed by ogquery's `to_cpra` and nowhere else: this
module asks it, once per distinct source site, and turns its answer into what a build
needs. A site that forms one gets its CPRA and whether the source's effect allele is ALT
(`effect_is_alt`, which rides on the site's routing entry, spec §5). A site that forms
none gets the Admission reason its rows are dropped and counted under (`admission/17`),
by spec §4.0's table: `to_cpra`'s status, the site's shape, and whether it was lifted.

The genome is a required keyword (ADR 0108 §7), so a caller that forgets it fails at
type-check and at run time. `settle_sites` is the bulk form a build calls on its union:
every SNV's REF is read by one vectorised `ByteGenome.bases` gather per contig, once per
distinct position, and each distinct indel is normalised once; `to_cpra` still decides
every site, reading those bases.

In the 0.3 series a key was the ALID (`opengwasdb.variants.normalise`), which this
replaces for a 0.4.0 build; the readers' ALID orientation stays an intermediate until
the panels and LD Stores are CPRA too (#517's later slices, #462).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from ogquery.cpra import CpraStatus, ReferenceSequence, to_cpra
from ogquery.identity import is_primary_contig, normalise_allele, normalise_chromosome

from opengwasdb.store_reader.identity import VariantNormalisationError
from opengwasdb.variants.normalise import LiftedOffPrimary, UndeclaredReference

#: Which of a site's two alleles its source declares the genome's reference, if either.
Declared = Literal["effect", "other"] | None

#: The Admission reasons spec §4.0 adds in `admission/17` (their strings; the `Reason`
#: members are `opengwasdb.admission.rules`'). Each is logged by source key.
REF_MISMATCH = "ref_mismatch"
ALLELE_NOT_REFERENCE = "allele_not_reference"
INDEL_REFERENCE_MISMATCH = "indel_reference_mismatch"
LIFT_REFERENCE_MISMATCH = "lift_reference_mismatch"
CONTIG_NOT_PRIMARY = "contig_not_primary"


class CpraGenome(ReferenceSequence, Protocol):
    """What CPRA formation reads: `ogquery.genome.ByteGenome`, as a build opens it."""

    @property
    def contigs(self) -> tuple[str, ...]: ...

    def length(self, chrom: str) -> int: ...

    def bases(self, chrom: str, positions: np.ndarray) -> np.ndarray: ...


class GenomeLacksContig(ValueError):
    """A primary contig the genome does not hold: an incomplete genome, never a drop."""


@dataclass(frozen=True, slots=True)
class SourceSite:
    """One distinct source site (spec §4.0): where the source places it, its effect and
    other alleles as the source spells them, which one it declares the reference (if
    either), and whether its position was projected from another assembly by a lift.

    A lifted site's ``chromosome``, ``position`` and alleles are the projected ones, on
    GRCh38; its reverse-strand alleles are already complemented (spec §4.0, §5)."""

    chromosome: str
    position: int
    effect: str
    other: str
    declared: Declared = None
    lifted: bool = False


@dataclass(frozen=True, slots=True)
class CpraVerdict:
    """A site's CPRA and whether its effect allele is ALT, or the reason it has none.

    Exactly one of ``cpra`` and ``reason`` is set; ``ref``, ``alt`` and
    ``effect_is_alt`` are set with ``cpra``."""

    cpra: str | None
    ref: str | None
    alt: str | None
    effect_is_alt: bool | None
    reason: str | None

    @property
    def formed(self) -> bool:
        return self.cpra is not None


#: `to_cpra`'s name for the allele a site declares the reference: its effect allele is
#: `to_cpra`'s ``a1``, its other allele ``a2``.
_DECLARED_REF: dict[Declared, Literal["a1", "a2"] | None] = {
    "effect": "a1", "other": "a2", None: None,
}


def _dropped(reason: str) -> CpraVerdict:
    return CpraVerdict(None, None, None, None, reason)


def canonical_cpra(
    chromosome: str,
    position: int,
    effect: str,
    other: str,
    *,
    genome: CpraGenome,
    declared: Declared = None,
    lifted: bool = False,
) -> CpraVerdict:
    """The CPRA of one source site, or the Admission reason it has none (spec §4.0).

    Malformed alleles (empty, outside A/C/G/T, the two alike) raise ogquery's
    identity errors: a reader drops such a row before it reaches a site. A primary
    contig ``genome`` does not hold raises `GenomeLacksContig`."""
    return _settle(SourceSite(chromosome, position, effect, other, declared, lifted), genome)


def settle_sites(
    sites: Iterable[SourceSite], *, genome: CpraGenome
) -> dict[SourceSite, CpraVerdict]:
    """`canonical_cpra` of every distinct site in ``sites``, each settled once.

    The SNVs' bases are read first, one `ByteGenome.bases` gather per contig over its
    distinct positions, and `to_cpra` reads them from there; a substitution's or an
    indel's span is read from ``genome`` itself, once per distinct site. An SNV's
    verdict depends only on the genome's base, its two alleles, which one is declared
    and whether it was lifted, so `to_cpra` is asked once per such combination and its
    answer is placed at each site's own position (`_Settler`)."""
    distinct = list(dict.fromkeys(sites))
    settler = _Settler(genome)
    settler.prefetch(distinct)
    return {site: settler.settle(site) for site in distinct}


def _settle(
    site: SourceSite, genome: CpraGenome, sequence: ReferenceSequence | None = None
) -> CpraVerdict:
    label = _held_label(site.chromosome, genome)
    return _decided(site, label, genome if sequence is None else sequence)


def _decided(site: SourceSite, label: str | None, sequence: ReferenceSequence) -> CpraVerdict:
    """`to_cpra`'s verdict on ``site``, whose primary contig is ``label`` (None: off it)."""
    if label is None:
        return _dropped(LiftedOffPrimary.reason if site.lifted else CONTIG_NOT_PRIMARY)
    effect, other = normalise_allele(site.effect), normalise_allele(site.other)
    result = to_cpra(
        label, site.position, effect, other,
        sequence=sequence,
        declared_ref=_DECLARED_REF[site.declared],
    )
    if result.status is CpraStatus.OK:
        return CpraVerdict(result.cpra, result.ref, result.alt, result.a1_is_alt, None)
    return _dropped(_reason(result.status, site, indel=len(effect) != len(other)))


def _held_label(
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


#: The one-base alleles an SNV's fast path takes, in either case.
_ONE_BASE = frozenset("ACGTacgt")


class _Settler:
    """`settle_sites`' state: each chromosome spelling's label, the SNV bases, and
    `to_cpra`'s SNV verdicts by what decides them."""

    def __init__(self, genome: CpraGenome) -> None:
        self._genome = genome
        self._held = frozenset(genome.contigs)
        self._labels: dict[str, str | None] = {}
        self._sequence: _SnvBases = _SnvBases(genome, {})
        self._snv: dict[tuple[str, str, str, Declared, bool], CpraVerdict] = {}

    def label(self, chromosome: str) -> str | None:
        if chromosome not in self._labels:
            self._labels[chromosome] = _held_label(chromosome, self._genome, self._held)
        return self._labels[chromosome]

    def prefetch(self, sites: Iterable[SourceSite]) -> None:
        self._sequence = _SnvBases.prefetched(sites, self._genome, self.label)

    def settle(self, site: SourceSite) -> CpraVerdict:
        label = self.label(site.chromosome)
        base = None
        if label is not None and site.effect in _ONE_BASE and site.other in _ONE_BASE:
            base = self._sequence.base(label, site.position)
        if base is None:
            return _decided(site, label, self._sequence)
        key = (base, site.effect.upper(), site.other.upper(), site.declared, site.lifted)
        decided = self._snv.get(key)
        if decided is None:
            decided = self._snv[key] = _decided(site, label, self._sequence)
        if decided.cpra is None:
            return decided
        cpra = f"{label}:{site.position}:{decided.ref}:{decided.alt}"
        return CpraVerdict(cpra, decided.ref, decided.alt, decided.effect_is_alt, None)


def _reason(status: CpraStatus, site: SourceSite, *, indel: bool) -> str:
    """Spec §4.0's mapping of a `to_cpra` status onto the table's Admission reasons."""
    if status is CpraStatus.REF_MISMATCH:
        if site.lifted:
            return LIFT_REFERENCE_MISMATCH
        return INDEL_REFERENCE_MISMATCH if indel else REF_MISMATCH
    if status is CpraStatus.INDEL_UNRESOLVED:
        return UndeclaredReference.reason
    return ALLELE_NOT_REFERENCE  # ALLELE_NOT_REFERENCE and OFF_SEQUENCE


def _snv_positions(
    sites: Iterable[SourceSite], label_of: Callable[[str], str | None]
) -> dict[str, set[int]]:
    """The distinct positions of the one-base sites on each primary contig."""
    wanted: defaultdict[str, set[int]] = defaultdict(set)
    for site in sites:
        if site.effect in _ONE_BASE and site.other in _ONE_BASE:
            label = label_of(site.chromosome)
            if label is not None:
                wanted[label].add(site.position)
    return wanted


class _SnvBases:
    """A `ReferenceSequence` answering one-base reads from bases gathered in bulk, and
    every other read from the genome."""

    def __init__(self, genome: CpraGenome, bases: Mapping[tuple[str, int], str]) -> None:
        self._genome = genome
        self._bases = bases

    @classmethod
    def prefetched(
        cls,
        sites: Iterable[SourceSite],
        genome: CpraGenome,
        label_of: Callable[[str], str | None],
    ) -> _SnvBases:
        bases: dict[tuple[str, int], str] = {}
        for label, positions in _snv_positions(sites, label_of).items():
            length = genome.length(label)
            inside = sorted(p for p in positions if 1 <= p <= length)
            where = np.fromiter(inside, dtype=np.int64, count=len(inside))
            read = genome.bases(label, where).tobytes().decode("ascii")
            bases.update(zip(((label, p) for p in inside), read, strict=True))
        return cls(genome, bases)

    def base(self, label: str, position: int) -> str | None:
        """The prefetched base at ``position`` of ``label``, or None (off the contig)."""
        return self._bases.get((label, position))

    def fetch(self, chrom: str, start: int, end: int) -> str:
        if end == start + 1:
            base = self._bases.get((chrom, end))
            if base is not None:
                return base
        return self._genome.fetch(chrom, start, end)

    def digest(self) -> str:
        return self._genome.digest()
