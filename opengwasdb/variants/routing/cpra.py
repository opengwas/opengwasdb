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

A lifted SNV whose declared sighting the CPRA owner formed with REF taken from GRCh38,
its source's other allele (#540), is routed as any formed site is, its flip composed
from its ``effect_is_alt``; it is named in ``reference_changed`` and carries the
`CHANGED` bit among its verdicts, by which Pass 2 counts its declared rows as
`lift_reference_changed`.

**An unplaced sighting** (#542) is a row its harmoniser placed nowhere (`hm_code`
14–16), read at its raw position by a build that names a dbSNP table
(`union.UNPLACED`). `SiteDeclarations` gathers it apart (`unplaced.UnplacedSightings`),
and nothing here settles it: it is settled once ordinary routing is final
(`unplaced.settle_unplaced`), so it never changes how another row is routed. An entry
that routes its rows carries `ADMITS_UNPLACED`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from ogquery.cpra import DECLARED_REF_CODES

from opengwasdb.readers.orientation import routed_swap
from opengwasdb.variants.cpra import (
    CpraDrop,
    CpraGenome,
    LiftMismatchCarriesAllele,
    SnvSites,
    SnvVerdicts,
    SourceSite,
    settle_sites,
    settle_snvs,
)
from opengwasdb.variants.normalise import ref_is_a1
from opengwasdb.variants.routing.keys import SourceKey, raw_site_key, routing_key
from opengwasdb.variants.routing.lift_rsid import LiftRsidCheck, SiteRsids, log_disagreeing
from opengwasdb.variants.routing.union import UNPLACED
from opengwasdb.variants.routing.unplaced import UnplacedRoutes, UnplacedSightings

if TYPE_CHECKING:
    from opengwasdb.variants.dbsnp import DbsnpRsids

#: Bits of `SiteDeclarations`: a sighting whose source declares its `ref` the
#: reference, and one whose source declares neither allele.
_DECLARED, _UNDECLARED = 1, 2
#: Bits of a routed site's verdicts (`declaration_verdicts`): the declarations that admit
#: it, as `SiteDeclarations` spells them, and those that drop it, two places up.
ADMITS: dict[bool, int] = {True: _DECLARED, False: _UNDECLARED}
DROPS: dict[bool, int] = {True: _DECLARED << 2, False: _UNDECLARED << 2}
#: The verdict bit of a site whose declared sighting was admitted with REF taken from
#: GRCh38, the source's other allele (#540): its declared rows are counted
#: `lift_reference_changed`. Only a declared sighting can change its REF.
CHANGED = 1 << 4
#: The verdict bit of an entry that routes the unplaced rows of its key (#542,
#: `unplaced.settle_unplaced`): Pass 2 places each such row whose own rsid checks out,
#: counted `hm_unplaced_verified`, and drops every other as `hm_unplaced`.
ADMITS_UNPLACED = 1 << 5
#: The rsids of a site no unplaced sighting reached.
_NO_RSIDS: frozenset[str] = frozenset()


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
    cannot change what a site is settled as. An unplaced sighting (`UNPLACED`, #542) is
    gathered apart (`unplaced`), never noted as a declaration of its site."""

    def __init__(self) -> None:
        self._seen: dict[SourceKey, int] = {}
        self.unplaced = UnplacedSightings()

    def note(self, site: SourceKey, *, declared: bool) -> None:
        self._seen[site] = self._seen.get(site, 0) | (_DECLARED if declared else _UNDECLARED)

    def note_bits(
        self, site: SourceKey, bits: int, unplaced: frozenset[str] = _NO_RSIDS,
        assembly: str = "hg38",
    ) -> None:
        """Note ``site``'s sightings as Pass 1's shards carry them
        (`union.declaration_bits`: 1 declared, 2 undeclared, `UNPLACED` a row its
        harmoniser placed nowhere, 0 a reader that did not say, which notes nothing, so
        the site is refused when it is settled), and ``unplaced``, the rsids its unplaced
        sightings by sources of ``assembly`` carried, gathered apart (#542)."""
        if bits & ~(_DECLARED | _UNDECLARED | UNPLACED):
            raise ValueError(f"{raw_site_key(site)}: declaration bits {bits} name no sighting")
        if unplaced and not bits & UNPLACED:
            raise ValueError(
                f"{raw_site_key(site)}: rsids {sorted(unplaced)} of an unplaced sighting, "
                "but no unplaced sighting of the site (#542)"
            )
        if bits & ~UNPLACED:
            self._seen[site] = self._seen.get(site, 0) | (bits & ~UNPLACED)
        if bits & UNPLACED:
            self.unplaced.note(assembly, site, unplaced)

    def sighted(self) -> Collection[SourceKey]:
        """Every site an ordinary sighting reached: what `unplaced.settle_unplaced`
        compares an unplaced key with."""
        return self._seen.keys()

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
    reference_changed: Collection[SourceKey] = frozenset(),
    unplaced: UnplacedRoutes | None = None,
) -> Callable[[SourceKey], int]:
    """Each routed site's verdict under each declaration it was sighted under, as bits: the
    declarations that admit it (`ADMITS`) and those that drop it (`DROPS`: ``blocked``,
    held off the entry another declaration admits). Pass 2 stores a row only where its
    own declaration admits its site (#517). A site of ``reference_changed`` whose declared
    sighting admits it also carries `CHANGED` (#540). An entry ``unplaced`` routes the
    unplaced rows of its key by carries `ADMITS_UNPLACED`; one of its own carries
    nothing else, since no ordinary sighting reached its key (#542)."""
    held = set(blocked)
    changed = frozenset(reference_changed)
    own = {} if unplaced is None else unplaced.lookup
    shared = frozenset() if unplaced is None else unplaced.shared

    def verdict(site: SourceKey) -> int:
        if site in own:
            return ADMITS_UNPLACED
        bits = 0
        for declared in declarations(site):
            bits |= DROPS[declared] if (site, declared) in held else ADMITS[declared]
        if bits & ADMITS[True] and site in changed:
            bits |= CHANGED
        return bits | ADMITS_UNPLACED if site in shared else bits

    return verdict


@dataclass(frozen=True)
class CpraSettlement:
    """What a 0.4.0 routing settles its sites against: the genome, how each site was
    declared (`SiteDeclarations`, or any callable giving a site's declarations), and the
    build's dbSNP table, which an unplaced sighting is checked against once ordinary
    routing is final (#542). With no table, no unplaced row is routed."""

    genome: CpraGenome
    declarations: Callable[[SourceKey], tuple[bool, ...]]
    dbsnp: DbsnpRsids | None = None

    @classmethod
    def noted(cls, genome: CpraGenome, dbsnp: DbsnpRsids | None = None) -> CpraSettlement:
        """A build's settlement: ``genome``, each site's declarations as the build's
        readers note them in Pass 1 (`SiteDeclarations`, filled by `route_variants`), and
        its dbSNP table (#542)."""
        return cls(genome, SiteDeclarations(), dbsnp)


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
    #: The routed sites whose declared sighting was formed with REF taken from GRCh38,
    #: the source's other allele (#540): its rows are counted `lift_reference_changed`.
    reference_changed: frozenset[SourceKey] = frozenset()


def settle_placement(
    lookup: Mapping[SourceKey, str],
    reoriented: Collection[SourceKey],
    *,
    lifted: Collection[SourceKey],
    settlement: CpraSettlement,
    site_rsids: SiteRsids | None = None,
) -> SettledSites:
    """``lookup`` (each placed site's 0.3 ALID on GRCh38) settled to CPRAs.

    ``reoriented`` holds the sites whose lift swapped their A1 (#284), and ``lifted``
    the sites a lift placed: a lifted site whose declared REF GRCh38 contradicts is
    `lift_reference_mismatch`, not `ref_mismatch`, unless it is an SNV GRCh38 carries
    the other allele of, which is formed with that allele as REF and named in
    ``reference_changed`` (#540). Each site is settled once for each
    declaration it was sighted under; the SNVs in bulk (`settle_snvs`), every other
    site one at a time (`settle_sites`); the two agree. A site the declarations name
    none for is refused (`UndeclaredSighting`): settled under none, it would be neither
    routed nor dropped with a reason.

    With ``site_rsids`` (a build that names a dbSNP table), a lifted site that forms a
    CPRA but whose sources named it by an rsid dbSNP places far from that CPRA is dropped
    under every declaration as `lift_rsid_disagrees` (#543, `lift_rsid`)."""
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
    verdicts.drop_disagreeing(lifted, site_rsids)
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
    #: The declared sightings formed with REF taken from GRCh38 (#540).
    changed: set[SourceKey] = field(default_factory=set)

    def formed(
        self, key: SourceKey, declared: bool, cpra: str, effect_is_alt: bool,
        reference_changed: bool = False,
    ) -> None:
        self.by_site.setdefault(key, {})[declared] = (cpra, effect_is_alt)
        if reference_changed:
            if not declared:
                raise ValueError(
                    f"{raw_site_key(key)}: an undeclared sighting has no REF to change (#540)"
                )
            self.changed.add(key)

    def dropped(self, key: SourceKey, declared: bool, reason: CpraDrop) -> None:
        if not isinstance(reason, CpraDrop):
            raise TypeError(f"{raw_site_key(key)}: {reason!r} is no CpraDrop")
        self.by_site.setdefault(key, {})[declared] = reason

    def drop_disagreeing(
        self, lifted: Collection[SourceKey], site_rsids: SiteRsids | None,
    ) -> None:
        """Drop each lifted site that formed a CPRA whose sources' rsid dbSNP places far
        from it (`LiftRsidCheck`), under every declaration that formed it (#543). Without
        ``site_rsids`` (no dbSNP table) nothing is asked."""
        if site_rsids is None:
            return
        keys, cpras = self._formed_cpras(lifted)
        far = site_rsids.check.disagreeing(cpras, [site_rsids.rsid_of(key) for key in keys])
        for at in np.flatnonzero(far).tolist():
            verdicts = self.by_site[keys[at]]
            for declared, verdict in verdicts.items():
                if not isinstance(verdict, CpraDrop):
                    verdicts[declared] = CpraDrop.LIFT_RSID_DISAGREES
            self.changed.discard(keys[at])
        log_disagreeing("CPRA routing", int(np.count_nonzero(far)))

    def _formed_cpras(self, sites: Collection[SourceKey]) -> tuple[list[SourceKey], list[str]]:
        """Those of ``sites`` some declaration formed a CPRA for, each with that CPRA (two
        declarations that form different ones are refused, `_admitted`)."""
        keys, cpras = [], []
        for key in sites:
            formed = [v for v in self.by_site.get(key, {}).values() if not isinstance(v, CpraDrop)]
            if formed:
                keys.append(key)
                cpras.append(formed[0][0])
        return keys, cpras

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
        return replace(
            out, reoriented=flips, blocked=frozenset(blocked),
            reference_changed=frozenset(self.changed & out.lookup.keys()),
        )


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
            into.formed(
                key, declared, verdict.cpra, verdict.effect_is_alt, verdict.reference_changed
            )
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
        sites = SnvSites(
            np.asarray(self._chrom, dtype=object),
            np.asarray(self._pos, dtype=np.int64),
            np.frombuffer("".join(self._effect).encode("ascii"), dtype=np.uint8),
            np.frombuffer("".join(self._other).encode("ascii"), dtype=np.uint8),
            np.asarray(self._declared, dtype=np.uint8),
            np.asarray(self._lifted, dtype=bool),
        )
        try:
            verdicts = settle_snvs(sites, genome=genome)
        except LiftMismatchCarriesAllele as exc:
            refused = [self.keys[row] for row in exc.rows]
            raise exc.naming(
                f"source site {raw_site_key(refused[0])}", refused
            ) from exc
        _collect_snvs(self.keys, self.declared, verdicts, into)


def _collect_snvs(
    keys: list[SourceKey], declared: list[bool], verdicts: SnvVerdicts, into: _Verdicts
) -> None:
    """Write the SNVs' verdicts, each CPRA as ogquery spelt it, into ``into``."""
    rows = zip(
        keys, declared, verdicts.cpra.tolist(), verdicts.effect_is_alt.tolist(),
        verdicts.reason.tolist(), verdicts.reference_changed.tolist(), strict=True,
    )
    for key, was_declared, cpra, is_alt, reason, changed in rows:
        if cpra is None:
            into.dropped(key, was_declared, reason)
            continue
        into.formed(key, was_declared, cpra, is_alt, changed)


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
    #: Whether each row is a declared row of a lifted SNV formed with REF taken from
    #: GRCh38 (#540): what a build counts `lift_reference_changed`.
    reference_changed: np.ndarray

    def count_reference_changed(self) -> int:
        """How many rows are counted `lift_reference_changed`."""
        return int(np.count_nonzero(self.reference_changed))

    def without_disagreeing(self, check: LiftRsidCheck, rsids: Sequence[str]) -> SettledRows:
        """These rows, each formed one whose own rsid (``rsids``, ``""`` for none) dbSNP
        places far from its CPRA dropped as `lift_rsid_disagrees` (#543): for rows a lift
        placed, each judged on the rsid it carries."""
        formed = [i for i, cpra in enumerate(self.cpra) if cpra is not None]
        far = check.disagreeing(
            [str(self.cpra[i]) for i in formed], [rsids[i] for i in formed]
        )
        dropped = [formed[k] for k in np.flatnonzero(far).tolist()]
        if not dropped:
            return self
        cpra, reason, effect_is_alt = list(self.cpra), list(self.reason), list(self.effect_is_alt)
        flip, changed = self.flip.copy(), self.reference_changed.copy()
        for i in dropped:
            cpra[i], reason[i], effect_is_alt[i] = None, CpraDrop.LIFT_RSID_DISAGREES, None
        flip[dropped], changed[dropped] = False, False
        return SettledRows(self.sites, cpra, flip, reason, effect_is_alt, changed)

    def key(self, row: int) -> str:
        """Row ``row``'s routing key, as its drop is logged by (`routing_key`)."""
        return routing_key(self.sites[row])

    @classmethod
    def of(cls, sites: Sequence[SourceKey], rows: Sequence[_RowVerdict]) -> SettledRows:
        """``sites``' rows, each from its `_RowVerdict`."""
        cpra, flip, reason, effect_is_alt, changed = (
            list(column) for column in zip(*rows, strict=True)
        ) if rows else ([], [], [], [], [])
        return cls(
            sites, cpra, np.array(flip, dtype=bool), reason, effect_is_alt,
            np.array(changed, dtype=bool),
        )


#: One row settled: its CPRA, whether it is flipped, its reason, whether its effect allele
#: is ALT, and whether it is counted `lift_reference_changed` (`SettledRows`' columns).
_RowVerdict = tuple[str | None, bool, CpraDrop | None, bool | None, bool]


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
    return SettledRows.of(
        sites,
        [_row_verdict(settled, site, said) for site, said in zip(sites, declared, strict=True)],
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


def _row_verdict(settled: SettledSites, site: SourceKey, declared: bool) -> _RowVerdict:
    """One row's CPRA, its flip, whether its effect allele is ALT and whether it is a
    declared row of a site whose REF was taken from GRCh38 (#540); or the reason its own
    declaration drops its site: never another declaration's verdict
    (`SettledSites.blocked`, #517)."""
    if site in settled.lookup and (site, declared) not in settled.blocked:
        changed = bool(declared) and site in settled.reference_changed
        return (
            settled.lookup[site], site in settled.reoriented, None,
            settled.effect_is_alt[site], changed,
        )
    return None, False, settled.drops_by_declaration[(routing_key(site), declared)], None, False


#: One held row's settlement key: its site, the ALID it reaches, its declaration, and
#: whether a lift placed it and swapped its A1 (`settle_placement`'s inputs for one row).
_HeldKey = tuple[SourceKey, str, bool, bool, bool]


class HeldSettlement:
    """`settle_rows` for a build that settles its held rows a part at a time (a Ragged
    build reads one Analysis at a time): each distinct row key (`_HeldKey`) is settled
    once, however many parts hold it, so a site is settled once per declaration on the
    build's admitted rows (spec §4.0, "Once per site"), and a row takes its own
    declaration's verdict only."""

    def __init__(self, genome: CpraGenome, lift_rsids: LiftRsidCheck | None = None) -> None:
        self.genome = genome
        self._known: dict[_HeldKey, _RowVerdict] = {}
        #: The build's check of a lifted row's own rsid against its dbSNP table (#543),
        #: which its builder applies to the rows it settles (`SettledRows.without_disagreeing`);
        #: None for a build with no table.
        self.lift_rsids = lift_rsids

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
        return SettledRows.of(sites, [self._known[key] for key in keys])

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
            settled.reference_changed.tolist(), strict=True,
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
