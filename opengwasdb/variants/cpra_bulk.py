"""SNV sites settled to CPRAs in bulk, as arrays (#517; spec §4.0 "Once per site").

A build's union holds tens of millions of SNVs, and settling each through a Python call
costs more than reading the sources (ADR 0108 measured the lookup at 2–19% of a
Store's variant-table read). An SNV's verdict depends only on the genome's base at its
position, its two alleles, whether its source declares its other allele the reference,
and whether it was lifted: so `to_cpra` is asked once for each such combination
(`_TABLE`, 160 answers), and the union's SNVs are looked up in that table with numpy,
their bases read by one `ByteGenome.bases` gather per contig. `to_cpra` stays the one
decider; nothing here forms a CPRA by a rule of its own. Substitutions, indels and
every other shape are settled site by site (`opengwasdb.variants.cpra.settle_sites`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from ogquery.cpra import CpraStatus, PositionOutsideContig, to_cpra

from opengwasdb.variants.cpra import (
    ALLELE_NOT_REFERENCE,
    CONTIG_NOT_PRIMARY,
    LIFT_REFERENCE_MISMATCH,
    REF_MISMATCH,
    CpraGenome,
    held_label,
)
from opengwasdb.variants.normalise import LiftedOffPrimary

#: The bases a table is indexed by; any other byte (an `N`, a gap) is code 4.
_BASES = "ACGT"
_CODE = np.full(256, 4, dtype=np.int64)
for _i, _base in enumerate(_BASES.encode()):
    _CODE[_base] = _CODE[_base | 0x20] = _i

#: A table cell's outcome.
_NOT_REFERENCE, _MISMATCH, _EFFECT_IS_ALT, _EFFECT_IS_REF, _UNREACHABLE = range(5)


class _OneBase:
    """A one-base sequence: what `to_cpra` reads to settle an SNV at position 1."""

    def __init__(self, base: str) -> None:
        self._base = base

    def fetch(self, chrom: str, start: int, end: int) -> str:
        if (start, end) != (0, 1):
            raise PositionOutsideContig(f"{chrom}:{start + 1}-{end}: off a one-base sequence")
        return self._base

    def digest(self) -> str:
        return ""


def _outcome(base: str, effect: str, other: str, declared: bool) -> int:
    result = to_cpra(
        "1", 1, effect, other, sequence=_OneBase(base), declared_ref="a2" if declared else None
    )
    if result.status is CpraStatus.OK:
        return _EFFECT_IS_ALT if result.a1_is_alt else _EFFECT_IS_REF
    if result.status is CpraStatus.REF_MISMATCH:
        return _MISMATCH
    return _NOT_REFERENCE  # ALLELE_NOT_REFERENCE and OFF_SEQUENCE


def _table() -> npt.NDArray[np.int64]:
    """`to_cpra`'s answer for every (base, effect, other, declared): base 4 is an `N`."""
    table = np.full((5, 4, 4, 2), _UNREACHABLE, dtype=np.int64)
    for b, base in enumerate(_BASES + "N"):
        for e, effect in enumerate(_BASES):
            for o, other in enumerate(_BASES):
                if effect != other:
                    for declared in (False, True):
                        table[b, e, o, int(declared)] = _outcome(base, effect, other, declared)
    return table


_TABLE = _table()


@dataclass(frozen=True)
class SnvSites:
    """The union's SNV sites as parallel arrays: each one's chromosome (as spelt),
    1-based position, effect and other alleles (one ASCII byte each, any case), whether
    its source declares the other allele the reference, and whether a lift placed it."""

    chromosome: npt.NDArray[np.object_]
    position: npt.NDArray[np.int64]
    effect: npt.NDArray[np.uint8]
    other: npt.NDArray[np.uint8]
    declared: npt.NDArray[np.bool_]
    lifted: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class SnvVerdicts:
    """Each SNV's verdict: ``label`` its primary contig (None off them), ``ref`` and
    ``alt`` (ASCII bytes, 0 where none is formed), ``effect_is_alt``, and ``reason``,
    the Admission reason of a site that forms none (None where one is formed)."""

    label: npt.NDArray[np.object_]
    ref: npt.NDArray[np.uint8]
    alt: npt.NDArray[np.uint8]
    effect_is_alt: npt.NDArray[np.bool_]
    reason: npt.NDArray[np.object_]
    formed: npt.NDArray[np.bool_]


def settle_snvs(sites: SnvSites, *, genome: CpraGenome) -> SnvVerdicts:
    """`canonical_cpra` of every SNV in ``sites``, in bulk; the same verdicts, site for site."""
    n = len(sites.position)
    contigs = _Contigs.of(sites, genome)
    labels, off = contigs.labels(), contigs.off()
    effect, other = _CODE[sites.effect], _CODE[sites.other]
    if np.any(effect > 3) or np.any(other > 3) or np.any(effect == other):
        raise ValueError("an SNV's alleles are two different bases of A, C, G and T")
    bases = contigs.base_codes(sites.position, genome)
    outcome = _TABLE[bases, effect, other, sites.declared.astype(int)]
    reason = np.full(n, None, dtype=object)
    reason[outcome == _NOT_REFERENCE] = ALLELE_NOT_REFERENCE
    mismatch = outcome == _MISMATCH
    reason[mismatch & ~sites.lifted] = REF_MISMATCH
    reason[mismatch & sites.lifted] = LIFT_REFERENCE_MISMATCH
    reason[off & ~sites.lifted] = CONTIG_NOT_PRIMARY
    reason[off & sites.lifted] = LiftedOffPrimary.reason
    formed = ~off & ((outcome == _EFFECT_IS_ALT) | (outcome == _EFFECT_IS_REF))
    effect_is_alt = formed & (outcome == _EFFECT_IS_ALT)
    effect_upper, other_upper = sites.effect & 0xDF, sites.other & 0xDF
    ref = np.where(formed, np.where(effect_is_alt, other_upper, effect_upper), 0).astype(np.uint8)
    alt = np.where(formed, np.where(effect_is_alt, effect_upper, other_upper), 0).astype(np.uint8)
    return SnvVerdicts(labels, ref, alt, effect_is_alt, reason, formed)


@dataclass(frozen=True)
class _Contigs:
    """Each distinct chromosome spelling's primary contig label (None off them), and
    which spelling each site has."""

    judged: list[str | None]
    spelling: npt.NDArray[np.intp]

    @classmethod
    def of(cls, sites: SnvSites, genome: CpraGenome) -> _Contigs:
        held = frozenset(genome.contigs)
        spellings, inverse = np.unique(sites.chromosome.astype(str), return_inverse=True)
        judged = [held_label(str(spelling), genome, held) for spelling in spellings]
        return cls(judged, inverse.reshape(-1))

    def labels(self) -> npt.NDArray[np.object_]:
        labels = np.empty(len(self.judged), dtype=object)
        labels[:] = self.judged
        return labels[self.spelling]

    def off(self) -> npt.NDArray[np.bool_]:
        off = np.array([label is None for label in self.judged], dtype=bool)
        return off[self.spelling]

    def base_codes(
        self, positions: npt.NDArray[np.int64], genome: CpraGenome
    ) -> npt.NDArray[np.int64]:
        """The genome's base at each site as a table code: 4 off its contig, or not A/C/G/T."""
        codes = np.full(len(positions), 4, dtype=np.int64)
        for k, label in enumerate(self.judged):
            if label is None:
                continue
            at = np.flatnonzero(self.spelling == k)
            inside = (positions[at] >= 1) & (positions[at] <= genome.length(label))
            codes[at[inside]] = _CODE[genome.bases(label, positions[at[inside]])]
        return codes
