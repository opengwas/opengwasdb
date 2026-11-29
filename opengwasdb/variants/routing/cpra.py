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
declare and others do not is settled once each way (`SiteDeclarations`), and routed per
declaration (#517's ruling, `517-core-fix2`): each source's rows are admitted or dropped
under their own sighting's verdict, which a Pass 2 row's declaration selects.

- two verdicts that admit it to one CPRA, with one effect allele, are one entry;
- one that admits and one that drops: the entry routes the admitting declaration's
  rows, and the dropping declaration's rows are held off it (``blocked``) and counted
  under their own reason (``drops_by_declaration``);
- two that both drop: nothing is routed, and each declaration's rows are counted under
  their own reason (``drops_by_declaration``; ``unformed`` holds the declared sighting's,
  for a row whose declaration is the key's only one);
- two that admit differently cannot happen (an SNV whose declared REF is GRCh38's
  settles as an undeclared one does, and an undeclared indel forms nothing), and are
  refused (`AdmittedTwoWays`) rather than routed by either.

A site that forms no CPRA leaves the routing, its routing key carrying the Admission
reason Pass 2 counts its rows under, as a lift's drops do (`LiftedAway`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace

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
#: Bits of a routed site's verdicts (`declaration_verdicts`): the declarations that admit
#: it, as `SiteDeclarations` spells them, and those that drop it, two places up.
ADMITS: dict[bool, int] = {True: _DECLARED, False: _UNDECLARED}
DROPS: dict[bool, int] = {True: _DECLARED << 2, False: _UNDECLARED << 2}


class UndeclaredSighting(ValueError):
    """A placed site no sighting declared either way: a builder's omission, never a
    default (round 2's ruling: a source that cannot say is undeclared, and says so)."""


class AdmittedTwoWays(ValueError):
    """A tuple some sources declare and others do not is admitted two ways, to two CPRAs or
    with two effect alleles: no entry can serve both, and no rule says which is right."""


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

    def note_bits(self, site: SourceKey, bits: int) -> None:
        """Note ``site``'s sightings as Pass 1's shards carry them
        (`union.declaration_bits`: 1 declared, 2 undeclared, 0 a reader that did not
        say, which notes nothing, so the site is refused when it is settled)."""
        if bits & ~(_DECLARED | _UNDECLARED):
            raise ValueError(f"{raw_site_key(site)}: declaration bits {bits} name no sighting")
        if bits:
            self._seen[site] = self._seen.get(site, 0) | bits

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


def declaration_verdicts(
    declarations: Callable[[SourceKey], tuple[bool, ...]],
    blocked: Collection[tuple[SourceKey, bool]],
) -> Callable[[SourceKey], int]:
    """Each routed site's verdict under each declaration it was sighted under, as bits: the
    declarations that admit it (`ADMITS`) and those that drop it (`DROPS`: ``blocked``,
    held off the entry another declaration admits). Pass 2 stores a row only where its
    own declaration admits its site (#517)."""
    held = set(blocked)

    def verdict(site: SourceKey) -> int:
        bits = 0
        for declared in declarations(site):
            bits |= DROPS[declared] if (site, declared) in held else ADMITS[declared]
        return bits

    return verdict


@dataclass(frozen=True)
class CpraSettlement:
    """What a 0.4.0 routing settles its sites against: the genome, and how each site was
    declared (`SiteDeclarations`, or any callable giving a site's declarations)."""

    genome: CpraGenome
    declarations: Callable[[SourceKey], tuple[bool, ...]]

    @classmethod
    def noted(cls, genome: CpraGenome) -> CpraSettlement:
        """A build's settlement: ``genome``, and each site's declarations as the build's
        readers note them in Pass 1 (`SiteDeclarations`, filled by `route_variants`)."""
        return cls(genome, SiteDeclarations())


@dataclass(frozen=True)
class SettledSites:
    """A placement's sites settled: each formed site's CPRA (``lookup``), the sites Pass 2
    flips (``reoriented``), whether each formed site's effect allele is ALT
    (``effect_is_alt``, carried on its routing entry, spec §5), the routing key of
    each site that forms none, with the Admission reason Pass 2 counts its rows under
    (``unformed``: its declared sighting's, where it was sighted both ways), and each
    such site's reason under each declaration it was sighted under
    (``drops_by_declaration``, by routing key and whether the sighting declared)."""

    lookup: dict[SourceKey, str]
    reoriented: frozenset[SourceKey]
    effect_is_alt: dict[SourceKey, bool]
    unformed: dict[str, CpraDrop]
    drops_by_declaration: dict[tuple[str, bool], CpraDrop]
    #: The sightings whose declaration drops a tuple another declaration admits: their
    #: rows are held off its routing entry, each counted under its own reason (#517).
    blocked: frozenset[tuple[SourceKey, bool]] = frozenset()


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
    site one at a time (`settle_sites`); the two agree. A site the declarations name
    none for is refused (`UndeclaredSighting`): settled under none, it would be neither
    routed nor dropped with a reason."""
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
        declarations = settlement.declarations(key)
        if not declarations:
            raise UndeclaredSighting(
                f"{raw_site_key(key)}: the declarations name no sighting of this site, so "
                "it would be settled under none and leave the routing with no reason"
            )
        for declared in declarations:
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


#: A sighting's verdict: the CPRA it forms and whether its effect allele is ALT, or why
#: it forms none.
_Verdict = tuple[str, bool] | CpraDrop


@dataclass
class _Verdicts:
    """The verdicts gathered so far, by site and declaration, held to one routing entry a
    site when settled (`settled`)."""

    reader_flipped: dict[SourceKey, bool] = field(default_factory=dict)
    by_site: dict[SourceKey, dict[bool, _Verdict]] = field(default_factory=dict)

    def formed(self, key: SourceKey, declared: bool, cpra: str, effect_is_alt: bool) -> None:
        self.by_site.setdefault(key, {})[declared] = (cpra, effect_is_alt)

    def dropped(self, key: SourceKey, declared: bool, reason: CpraDrop) -> None:
        if not isinstance(reason, CpraDrop):
            raise TypeError(f"{raw_site_key(key)}: {reason!r} is no CpraDrop")
        self.by_site.setdefault(key, {})[declared] = reason

    def settled(self) -> SettledSites:
        out = SettledSites({}, frozenset(), {}, {}, {})
        blocked: set[tuple[SourceKey, bool]] = set()
        for key, verdicts in self.by_site.items():
            formed = _admitted(key, verdicts)
            _record_drops(out, routing_key(key), verdicts, routed=formed is not None)
            if formed is not None:
                out.lookup[key], out.effect_is_alt[key] = formed
                blocked |= {(key, d) for d, v in verdicts.items() if isinstance(v, CpraDrop)}
        flips = frozenset(
            key for key, is_alt in out.effect_is_alt.items()
            if routed_swap(self.reader_flipped[key], is_alt)
        )
        return replace(out, reoriented=flips, blocked=frozenset(blocked))


def _record_drops(
    out: SettledSites, at: str, verdicts: Mapping[bool, _Verdict], *, routed: bool
) -> None:
    """Each dropping sighting's reason by declaration; and, for a site no sighting admits
    (not ``routed``), the reason Pass 2 counts a row of its key under when the key has
    one declaration only: the declared sighting's where there is one."""
    drops = {d: reason for d, reason in verdicts.items() if isinstance(reason, CpraDrop)}
    for declared, reason in drops.items():
        out.drops_by_declaration[(at, declared)] = reason
    if drops and not routed:
        out.unformed[at] = drops[True] if True in drops else drops[False]


def _admitted(key: SourceKey, verdicts: Mapping[bool, _Verdict]) -> tuple[str, bool] | None:
    """The routing entry ``key``'s admitting sightings agree on, or None where every
    sighting drops it; `AdmittedTwoWays` where two admit differently."""
    admitted = {verdict for verdict in verdicts.values() if not isinstance(verdict, CpraDrop)}
    if not admitted:
        return None
    if len(admitted) > 1:
        shown = "; ".join(
            f"{'declared' if declared else 'undeclared'}: {_shown(verdict)}"
            for declared, verdict in sorted(verdicts.items(), reverse=True)
        )
        raise AdmittedTwoWays(
            f"{raw_site_key(key)} is admitted two ways by the sources that declare it and "
            f"those that do not ({shown}); no routing entry can carry both (spec §4.0)"
        )
    (entry,) = admitted
    return entry


def _shown(verdict: _Verdict) -> str:
    if isinstance(verdict, CpraDrop):
        return f"dropped as {verdict}"
    cpra, effect_is_alt = verdict
    return f"{cpra}, effect allele {'ALT' if effect_is_alt else 'REF'}"


def _settle_others(
    others: Mapping[tuple[SourceKey, bool], SourceSite], genome: CpraGenome, into: _Verdicts
) -> None:
    """Settle every site but the SNVs, one at a time, into ``into``."""
    verdicts = settle_sites(others.values(), genome=genome)
    for (key, declared), site in others.items():
        verdict = verdicts[site]
        if verdict.cpra is not None and verdict.effect_is_alt is not None:
            into.formed(key, declared, verdict.cpra, verdict.effect_is_alt)
        elif verdict.reason is not None:
            into.dropped(key, declared, verdict.reason)
        else:
            raise ValueError(f"{raw_site_key(key)}: a verdict with neither a CPRA nor a reason")


class _SnvColumns:
    """The placement's SNVs, gathered as columns for `settle_snvs`."""

    def __init__(self) -> None:
        self.keys: list[SourceKey] = []
        self.declared: list[bool] = []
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
        self.declared.append(declared)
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
        _collect_snvs(self.keys, self.declared, verdicts, into)


def _collect_snvs(
    keys: list[SourceKey], declared: list[bool], verdicts: SnvVerdicts, into: _Verdicts
) -> None:
    """Write the SNVs' verdicts, each CPRA as ogquery spelt it, into ``into``."""
    rows = zip(
        keys, declared, verdicts.cpra.tolist(), verdicts.effect_is_alt.tolist(),
        verdicts.reason.tolist(), strict=True,
    )
    for key, was_declared, cpra, is_alt, reason in rows:
        if cpra is None:
            into.dropped(key, was_declared, reason)
            continue
        into.formed(key, was_declared, cpra, is_alt)


@dataclass(frozen=True)
class SettledRows:
    """Rows a builder holds settled to CPRAs, one entry a row (`settle_rows`): its CPRA, or
    None where its site forms none under its own declaration; whether its A1-signed
    statistics are flipped to sign them for ALT (``flip``, spec §5); and the Admission
    reason of a row that forms none (``reason``), with ``sites``, the rows' source sites.
    """

    sites: Sequence[SourceKey]
    cpra: list[str | None]
    flip: np.ndarray
    reason: list[CpraDrop | None]
    #: Whether each formed row's effect allele is ALT (None where it forms no CPRA): which
    #: of a lifted row's alleles its `source_cpra` names first (spec §4.0).
    effect_is_alt: list[bool | None]

    def key(self, row: int) -> str:
        """Row ``row``'s routing key, as its drop is logged by (`routing_key`)."""
        return routing_key(self.sites[row])


def settle_rows(
    sites: Sequence[SourceKey],
    alids: Sequence[str],
    declared: Sequence[bool],
    genome: CpraGenome,
    *,
    lifted: Collection[SourceKey] = (),
    reoriented: Collection[SourceKey] = (),
) -> SettledRows:
    """Settle the rows of a build that holds them, not a Pass 1 union (build-dense, a
    Ragged build's admitted rows; spec §4.0, "Once per site, on the union").

    Each row is its source ``site`` (`folded_site` spelling, its reader's ``ref`` and
    ``alt``), the 0.3 ALID it reaches on GRCh38 (``alids``, signed for its A1, as a reader
    signs it) and its own declaration (``declared``). ``lifted`` and ``reoriented`` are the
    sites a lift placed and those whose lift swapped their A1, as `settle_placement` takes
    them. Each distinct site is settled once per declaration it was read under, through
    `settle_placement`, and each row then takes its own declaration's verdict only: a
    site one declaration admits and another drops is admitted for the first's rows and
    dropped, under its own reason, for the second's (#517)."""
    lookup, noted = _held_sites(sites, alids, declared)
    settled = settle_placement(
        lookup, reoriented, lifted=lifted, settlement=CpraSettlement(genome, noted)
    )
    verdicts = [
        _row_verdict(settled, site, said) for site, said in zip(sites, declared, strict=True)
    ]
    cpras = [cpra for cpra, _ in verdicts]
    flip = np.fromiter(
        (cpra is not None and site in settled.reoriented
         for site, cpra in zip(sites, cpras, strict=True)),
        dtype=bool, count=len(sites),
    )
    return SettledRows(
        sites, cpras, flip, [reason for _, reason in verdicts],
        [None if cpra is None else settled.effect_is_alt[site]
         for site, cpra in zip(sites, cpras, strict=True)],
    )


def _held_sites(
    sites: Sequence[SourceKey], alids: Sequence[str], declared: Sequence[bool]
) -> tuple[dict[SourceKey, str], SiteDeclarations]:
    """Each distinct site's ALID, and the declarations its rows were read under."""
    if not len(sites) == len(alids) == len(declared):
        raise ValueError(f"{len(sites)} sites, {len(alids)} ALIDs, {len(declared)} declarations")
    noted = SiteDeclarations()
    lookup: dict[SourceKey, str] = {}
    for site, alid, said in zip(sites, alids, declared, strict=True):
        noted.note(site, declared=said)
        if lookup.setdefault(site, alid) != alid:
            raise ValueError(f"{raw_site_key(site)} reaches two ALIDs, {lookup[site]} and {alid}")
    return lookup, noted


def _row_verdict(
    settled: SettledSites, site: SourceKey, declared: bool
) -> tuple[str | None, CpraDrop | None]:
    """One row's CPRA, or the reason its own declaration drops its site: never another
    declaration's verdict (`SettledSites.blocked`, #517)."""
    if site in settled.lookup and (site, declared) not in settled.blocked:
        return settled.lookup[site], None
    return None, settled.drops_by_declaration[(routing_key(site), declared)]


#: One held row's settlement key: its site, the ALID it reaches, its declaration, and
#: whether a lift placed it and swapped its A1 (`settle_placement`'s inputs for one row).
_HeldKey = tuple[SourceKey, str, bool, bool, bool]


class HeldSettlement:
    """`settle_rows` for a build that settles its held rows a part at a time (a Ragged
    build reads one Analysis at a time): each distinct row key (`_HeldKey`) is settled
    once, however many parts hold it, so a site is settled once per declaration on the
    build's admitted rows (spec §4.0, "Once per site"), and a row takes its own
    declaration's verdict only."""

    def __init__(self, genome: CpraGenome) -> None:
        self.genome = genome
        self._known: dict[_HeldKey, tuple[str | None, bool, CpraDrop | None, bool | None]] = {}

    def rows(
        self,
        sites: Sequence[SourceKey],
        alids: Sequence[str],
        declared: Sequence[bool],
        *,
        lifted: Collection[SourceKey] = (),
        reoriented: Collection[SourceKey] = (),
    ) -> SettledRows:
        """``sites``' rows settled (`settle_rows`'s arguments), each row key once."""
        keys = _held_keys(sites, alids, declared, frozenset(lifted), frozenset(reoriented))
        self._settle([key for key in dict.fromkeys(keys) if key not in self._known])
        known = [self._known[key] for key in keys]
        return SettledRows(
            sites, [k[0] for k in known], np.array([k[1] for k in known], dtype=bool),
            [k[2] for k in known], [k[3] for k in known],
        )

    def _settle(self, keys: Sequence[_HeldKey]) -> None:
        if not keys:
            return
        sites, alids, declared, lifted, reoriented = zip(*keys, strict=True)
        settled = settle_rows(
            sites, alids, declared, self.genome,
            lifted=_where(sites, lifted), reoriented=_where(sites, reoriented),
        )
        verdicts = zip(
            settled.cpra, settled.flip.tolist(), settled.reason, settled.effect_is_alt,
            strict=True,
        )
        self._known.update(zip(keys, verdicts, strict=True))


def _held_keys(
    sites: Sequence[SourceKey],
    alids: Sequence[str],
    declared: Sequence[bool],
    lifted: frozenset[SourceKey],
    reoriented: frozenset[SourceKey],
) -> list[_HeldKey]:
    """Each row's `_HeldKey`."""
    return [
        (site, alid, bool(said), site in lifted, site in reoriented)
        for site, alid, said in zip(sites, alids, declared, strict=True)
    ]


def _where(sites: Sequence[SourceKey], flags: Sequence[bool]) -> set[SourceKey]:
    """The sites whose flag is set."""
    return {site for site, flag in zip(sites, flags, strict=True) if flag}
