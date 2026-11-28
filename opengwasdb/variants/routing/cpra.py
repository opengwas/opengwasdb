"""A routing's sites settled to CPRAs, with the flip that signs each for ALT (#517).

Spec §4.0, "Once per site, on the union", and §5. Pass 1 places every source site on
GRCh38 and names the 0.3 ALID it reaches (`place_union`); this module settles each
placed site to its CPRA through the CPRA owner (`opengwasdb.variants.cpra`), once per
distinct site, and composes the flip Pass 2 applies:

- the site's alleles are read on GRCh38's strand, as the lift projected them: the
  placement's ALID holds them, and whether the lift swapped its A1 says which one is
  the source's `ref` (`build.liftover.statistics_swap`), a palindromic pair included;
- the site's verdict says whether the source's effect allele (its `alt`) is ALT;
- a reader signs each row for its source-assembly A1 (`alid_alleles`), so the row's
  Pass 2 flip is `readers.orientation.routed_swap` of the reader's flip and the
  site's. The lift's own swap is not applied again: it is in the projection.

**A site is its alleles and its declaration** (spec §4.0): which allele its source
declares the reference, if any, is part of what is settled. A tuple some sources
declare and others do not is settled once each way (`SiteDeclarations`), and the two
verdicts must agree: a Pass 2 row does not yet say which way its source declared, so a
tuple settled two ways cannot be routed by one entry, and is refused
(`DeclarationsDisagree`) rather than routed by whichever sighting came first.

A site that forms no CPRA leaves the routing, its routing key carrying the Admission
reason Pass 2 counts its rows under, as a lift's drops do (`LiftedAway`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field

import numpy as np
from ogquery.cpra import DECLARED_REF_CODES

from opengwasdb.readers.orientation import routed_swap
from opengwasdb.variants.cpra import (
    CpraDrop,
    CpraGenome,
    SnvSites,
    SnvVerdicts,
    SourceSite,
    settle_sites,
    settle_snvs,
)
from opengwasdb.variants.normalise import ref_is_a1
from opengwasdb.variants.routing.keys import SourceKey, raw_site_key, routing_key

#: Bits of `SiteDeclarations`: a sighting whose source declares its `ref` the
#: reference, and one whose source declares neither allele.
_DECLARED, _UNDECLARED = 1, 2


class UndeclaredSighting(ValueError):
    """A placed site no sighting declared either way: a builder's omission, never a
    default (round 2's ruling: a source that cannot say is undeclared, and says so)."""


class DeclarationsDisagree(ValueError):
    """A tuple some sources declare and others do not settles to two verdicts, which one
    routing entry cannot carry."""


class SiteDeclarations:
    """How each site's sightings declared it, across every source that read it: whether
    some source declared its `ref` the reference, whether some declared neither, or both.

    A builder notes each sighting in Pass 1, as its reader declares it (GWAS-VCF's REF,
    FinnGen's `ref`, a harmonised GWAS-SSF row's `hm_code`; an undeclared source says
    ``declared=False``). The record is a union of flags, so the order sources are read in
    cannot change what a site is settled as."""

    def __init__(self) -> None:
        self._seen: dict[SourceKey, int] = {}

    def note(self, site: SourceKey, *, declared: bool) -> None:
        self._seen[site] = self._seen.get(site, 0) | (_DECLARED if declared else _UNDECLARED)

    def __call__(self, site: SourceKey) -> tuple[bool, ...]:
        """The declarations ``site`` was sighted under: ``(True,)``, ``(False,)`` or
        ``(True, False)``. A site never noted is refused (`UndeclaredSighting`)."""
        seen = self._seen.get(site, 0)
        if not seen:
            raise UndeclaredSighting(
                f"{raw_site_key(site)}: no sighting of this site says whether its source "
                "declares its ref the reference; a builder notes every one (declared=False "
                "for a source that declares none)"
            )
        return tuple(d for d, bit in ((True, _DECLARED), (False, _UNDECLARED)) if seen & bit)


@dataclass(frozen=True)
class CpraSettlement:
    """What a 0.4.0 routing settles its sites against: the genome, and how each site was
    declared (`SiteDeclarations`, or any callable giving a site's declarations)."""

    genome: CpraGenome
    declarations: Callable[[SourceKey], tuple[bool, ...]]


@dataclass(frozen=True)
class SettledSites:
    """A placement's sites settled: each formed site's CPRA (``lookup``), the sites Pass 2
    flips (``reoriented``), whether each formed site's effect allele is ALT
    (``effect_is_alt``, carried on its routing entry, spec §5), and the routing key of
    each site that forms none, with its Admission reason (``unformed``)."""

    lookup: dict[SourceKey, str]
    reoriented: frozenset[SourceKey]
    effect_is_alt: dict[SourceKey, bool]
    unformed: dict[str, CpraDrop]


def settle_placement(
    lookup: Mapping[SourceKey, str],
    reoriented: Collection[SourceKey],
    *,
    lifted: Collection[SourceKey],
    settlement: CpraSettlement,
) -> SettledSites:
    """``lookup`` (each placed site's 0.3 ALID on GRCh38) settled to CPRAs.

    ``reoriented`` holds the sites whose lift swapped their A1 (#284), and ``lifted``
    the sites a lift placed: a lifted site whose declared REF GRCh38 contradicts is
    `lift_reference_mismatch`, not `ref_mismatch`. Each site is settled once for each
    declaration it was sighted under; the SNVs in bulk (`settle_snvs`), every other
    site one at a time (`settle_sites`); the two agree."""
    verdicts = _Verdicts()
    snvs = _SnvColumns()
    others: dict[tuple[SourceKey, bool], SourceSite] = {}
    for key, alid in lookup.items():
        chrom, pos, a1, a2 = alid.split(":")
        # A reader signs a row for the source-assembly A1, so it flipped the row exactly
        # when that A1 is the source's `ref`, not its effect allele (`alid_alleles`).
        source_ref_is_a1 = ref_is_a1(key[2], key[3])
        ref, alt = (a1, a2) if source_ref_is_a1 != (key in reoriented) else (a2, a1)
        verdicts.reader_flipped[key] = source_ref_is_a1
        for declared in settlement.declarations(key):
            if len(a1) == 1 and len(a2) == 1:
                snvs.add(key, chrom, int(pos), alt, ref, declared, key in lifted)
                continue
            others[(key, declared)] = SourceSite(
                chrom, int(pos), effect=alt, other=ref,
                declared="other" if declared else None, lifted=key in lifted,
            )
    snvs.settle(settlement.genome, verdicts)
    _settle_others(others, settlement.genome, verdicts)
    return verdicts.settled()


@dataclass
class _Verdicts:
    """The verdicts gathered so far, by site: a site settled under two declarations is
    held to one verdict (`DeclarationsDisagree`), whichever is settled first."""

    reader_flipped: dict[SourceKey, bool] = field(default_factory=dict)
    lookup: dict[SourceKey, str] = field(default_factory=dict)
    effect_is_alt: dict[SourceKey, bool] = field(default_factory=dict)
    unformed: dict[SourceKey, CpraDrop] = field(default_factory=dict)

    def formed(self, key: SourceKey, cpra: str, effect_is_alt: bool) -> None:
        if key in self.lookup or key in self.unformed:
            self._same(key, (cpra, effect_is_alt, None))
            return
        self.lookup[key] = cpra
        self.effect_is_alt[key] = effect_is_alt

    def dropped(self, key: SourceKey, reason: CpraDrop) -> None:
        if not isinstance(reason, CpraDrop):
            raise TypeError(f"{raw_site_key(key)}: {reason!r} is no CpraDrop")
        if key in self.lookup or key in self.unformed:
            self._same(key, (None, None, reason))
            return
        self.unformed[key] = reason

    def _same(self, key: SourceKey, other: tuple[str | None, bool | None, CpraDrop | None]) -> None:
        first = (self.lookup.get(key), self.effect_is_alt.get(key), self.unformed.get(key))
        if first != other:
            raise DeclarationsDisagree(
                f"{raw_site_key(key)} is declared by some sources and not by others, and "
                f"settles two ways ({_shown(first)} and {_shown(other)}); a Pass 2 row does "
                "not say which way its source declared, so one routing entry cannot carry "
                "both (spec §4.0: the declaration is part of a site)"
            )

    def settled(self) -> SettledSites:
        flips = frozenset(
            key for key, is_alt in self.effect_is_alt.items()
            if routed_swap(self.reader_flipped[key], is_alt)
        )
        unformed = {routing_key(key): reason for key, reason in self.unformed.items()}
        return SettledSites(self.lookup, flips, self.effect_is_alt, unformed)


def _shown(verdict: tuple[str | None, bool | None, CpraDrop | None]) -> str:
    cpra, effect_is_alt, reason = verdict
    if reason is not None:
        return f"dropped as {reason}"
    return f"{cpra}, effect allele {'ALT' if effect_is_alt else 'REF'}"


def _settle_others(
    others: Mapping[tuple[SourceKey, bool], SourceSite], genome: CpraGenome, into: _Verdicts
) -> None:
    """Settle every site but the SNVs, one at a time, into ``into``."""
    verdicts = settle_sites(others.values(), genome=genome)
    for (key, _declared), site in others.items():
        verdict = verdicts[site]
        if verdict.cpra is not None and verdict.effect_is_alt is not None:
            into.formed(key, verdict.cpra, verdict.effect_is_alt)
        elif verdict.reason is not None:
            into.dropped(key, verdict.reason)
        else:
            raise ValueError(f"{raw_site_key(key)}: a verdict with neither a CPRA nor a reason")


class _SnvColumns:
    """The placement's SNVs, gathered as columns for `settle_snvs`."""

    def __init__(self) -> None:
        self.keys: list[SourceKey] = []
        self._chrom: list[str] = []
        self._pos: list[int] = []
        self._effect: list[str] = []
        self._other: list[str] = []
        self._declared: list[int] = []
        self._lifted: list[bool] = []

    def add(
        self, key: SourceKey, chrom: str, pos: int, effect: str, other: str,
        declared: bool, lifted: bool,
    ) -> None:
        self.keys.append(key)
        self._chrom.append(chrom)
        self._pos.append(pos)
        self._effect.append(effect)
        self._other.append(other)
        # `to_cpra`'s a1 is the effect allele and a2 the other, which a source declares.
        self._declared.append(DECLARED_REF_CODES["a2" if declared else None])
        self._lifted.append(lifted)

    def settle(self, genome: CpraGenome, into: _Verdicts) -> None:
        """Settle every SNV into ``into``."""
        if not self.keys:
            return
        verdicts = settle_snvs(
            SnvSites(
                np.asarray(self._chrom, dtype=object),
                np.asarray(self._pos, dtype=np.int64),
                np.frombuffer("".join(self._effect).encode("ascii"), dtype=np.uint8),
                np.frombuffer("".join(self._other).encode("ascii"), dtype=np.uint8),
                np.asarray(self._declared, dtype=np.uint8),
                np.asarray(self._lifted, dtype=bool),
            ),
            genome=genome,
        )
        _collect_snvs(self.keys, verdicts, into)


def _collect_snvs(keys: list[SourceKey], verdicts: SnvVerdicts, into: _Verdicts) -> None:
    """Write the SNVs' verdicts, each CPRA as ogquery spelt it, into ``into``."""
    rows = zip(
        keys, verdicts.cpra.tolist(), verdicts.effect_is_alt.tolist(), verdicts.reason.tolist(),
        strict=True,
    )
    for key, cpra, is_alt, reason in rows:
        if cpra is None:
            into.dropped(key, reason)
            continue
        into.formed(key, cpra, is_alt)
