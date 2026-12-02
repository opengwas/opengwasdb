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
from dataclasses import dataclass, replace
from itertools import compress, repeat
from operator import methodcaller
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from ogquery.cpra import DECLARED_REF_CODES

from opengwasdb.variants.cpra import (
    CpraDrop,
    CpraGenome,
    CpraVerdict,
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

    def bits(self, sites: Sequence[SourceKey]) -> npt.NDArray[np.uint8]:
        """Each of ``sites``' declarations as bits (`_DECLARED`, `_UNDECLARED`), 0 for a
        site never noted: `__call__`'s answer for many sites at once."""
        return np.fromiter(
            map(self._seen.get, sites, repeat(0)), dtype=np.uint8, count=len(sites)
        )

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
) -> DeclarationVerdicts:
    """Each routed site's verdict under each declaration it was sighted under, as bits: the
    declarations that admit it (`ADMITS`) and those that drop it (`DROPS`: ``blocked``,
    held off the entry another declaration admits). Pass 2 stores a row only where its
    own declaration admits its site (#517). A site of ``reference_changed`` whose declared
    sighting admits it also carries `CHANGED` (#540). An entry ``unplaced`` routes the
    unplaced rows of its key by carries `ADMITS_UNPLACED`; one of its own carries
    nothing else, since no ordinary sighting reached its key (#542)."""
    return DeclarationVerdicts(
        declarations, frozenset(blocked), frozenset(reference_changed),
        {} if unplaced is None else unplaced.lookup,
        frozenset() if unplaced is None else unplaced.shared,
    )


@dataclass(frozen=True)
class DeclarationVerdicts:
    """`declaration_verdicts`' answer: called with a site, its verdict bits; `column` gives
    many sites' at once."""

    declarations: Callable[[SourceKey], tuple[bool, ...]]
    blocked: frozenset[tuple[SourceKey, bool]]
    changed: frozenset[SourceKey]
    own: Mapping[SourceKey, str]
    shared: frozenset[SourceKey]

    def __call__(self, site: SourceKey) -> int:
        if site in self.own:
            return ADMITS_UNPLACED
        bits = 0
        for declared in self.declarations(site):
            bits |= DROPS[declared] if (site, declared) in self.blocked else ADMITS[declared]
        if bits & ADMITS[True] and site in self.changed:
            bits |= CHANGED
        return bits | ADMITS_UNPLACED if site in self.shared else bits

    def column(self, sites: Sequence[SourceKey]) -> npt.NDArray[np.uint8]:
        """Each of ``sites``' verdict bits, as calling this with each gives them. A site
        sighted as `SiteDeclarations` notes it, and named in none of the few blocked,
        changed or unplaced ones, is admitted under each declaration it was sighted
        under, whose bits are its declarations' own (`ADMITS`); every other site is
        asked one at a time."""
        if not isinstance(self.declarations, SiteDeclarations):
            return np.fromiter(map(self, sites), dtype=np.uint8, count=len(sites))
        column = self.declarations.bits(sites)
        named = {site for site, _declared in self.blocked} | self.changed | self.own.keys()
        asked = (column == 0) | np.fromiter(
            map((named | self.shared).__contains__, sites), dtype=bool, count=len(sites)
        )
        for at in np.flatnonzero(asked).tolist():
            column[at] = self(sites[at])
        return column


def verdict_column(
    verdicts: Callable[[SourceKey], int], sites: Sequence[SourceKey]
) -> npt.NDArray[np.uint8]:
    """Each of ``sites``' verdict bits: a `DeclarationVerdicts`' column, or ``verdicts``
    asked of each."""
    if isinstance(verdicts, DeclarationVerdicts):
        return verdicts.column(sites)
    return np.fromiter(map(verdicts, sites), dtype=np.uint8, count=len(sites))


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
    under every declaration as `lift_rsid_disagrees` (#543, `lift_rsid`).

    The sightings and their verdicts are held as columns, one row a sighting, never as
    an object a site (#537): only the maps a caller reads are built, once."""
    sightings = _Sightings.gather(lookup, reoriented, lifted, settlement.declarations)
    verdicts = sightings.settle(settlement.genome)
    if site_rsids is not None:
        verdicts.drop_disagreeing(sightings, site_rsids)
    return verdicts.settled(sightings)


#: Each declarations tuple a site can be sighted under, as `_Sightings` codes it: the
#: first declaration, and whether a second (the other) follows it.
_DECLARATION_CODES: dict[tuple[bool, ...], tuple[bool, bool]] = {
    (True,): (True, False), (False,): (False, False),
    (True, False): (True, True), (False, True): (False, True),
}


@dataclass(frozen=True)
class _Sightings:
    """A placement's sightings as columns: one row a site and declaration, the SNV sites'
    rows first (``n_snv_rows`` of them, gathered as `SnvSites`), then every other site's
    (``others``), each site's rows together and in its declarations' order. ``sites`` holds
    each site once, in that order, with whether its reader flipped it and whether a lift
    placed it; ``site`` is each row's site and ``declared`` its declaration."""

    sites: list[SourceKey]
    reader_flipped: npt.NDArray[np.bool_]
    lifted: npt.NDArray[np.bool_]
    #: Each site's place on GRCh38: its contig, as a code in the order the placement first
    #: names it, and its position.
    contig: npt.NDArray[np.intp]
    position: npt.NDArray[np.int64]
    site: npt.NDArray[np.intp]
    declared: npt.NDArray[np.bool_]
    snvs: SnvSites
    others: list[SourceSite]

    @property
    def n_snv_rows(self) -> int:
        return len(self.snvs.position)

    @classmethod
    def gather(
        cls,
        lookup: Mapping[SourceKey, str],
        reoriented: Collection[SourceKey],
        lifted: Collection[SourceKey],
        declarations: Callable[[SourceKey], tuple[bool, ...]],
    ) -> _Sightings:
        """``lookup``'s sightings, each site's read off its ALID: its alleles on GRCh38's
        strand, the source's `ref` the one the reader's A1 and the lift's swap say."""
        keys = list(lookup)
        chrom, pos, a1, a2 = _alid_columns(list(lookup.values()))
        first, second = _declaration_columns(keys, declarations)
        n = len(keys)
        snv = (_lengths(a1) == 1) & (_lengths(a2) == 1)
        order = np.concatenate([np.flatnonzero(snv), np.flatnonzero(~snv)])
        n_snv = int(np.count_nonzero(snv))
        sites = [keys[i] for i in order.tolist()]
        # A reader signs a row for the source-assembly A1, so it flipped the row exactly
        # when that A1 is the source's `ref`, not its effect allele (`alid_alleles`).
        source_ref_is_a1 = np.fromiter(
            (ref_is_a1(site[2], site[3]) for site in sites), dtype=bool, count=n
        )
        swapped = np.fromiter(map(reoriented.__contains__, sites), dtype=bool, count=n)
        a1_is_ref = source_ref_is_a1 != swapped
        count = np.where(second[order], 2, 1)
        site = np.repeat(np.arange(n, dtype=np.intp), count)
        declared = _row_declarations(first[order], count)
        lifted_site = np.fromiter(map(lifted.__contains__, sites), dtype=bool, count=n)
        n_snv_rows = int(count[:n_snv].sum())
        at = order[:n_snv]
        snvs = _snv_rows(
            [chrom[i] for i in at.tolist()], pos[at],
            _bytes_of([a1[i] for i in at.tolist()]), _bytes_of([a2[i] for i in at.tolist()]),
            a1_is_ref[:n_snv], site[:n_snv_rows], declared[:n_snv_rows], lifted_site,
        )
        rest = site[n_snv_rows:]
        others = [
            _other_site(chrom[i], int(pos[i]), a1[i], a2[i], bool(a1_is_ref[s]),
                        declared=d, lifted=bool(lifted_site[s]))
            for s, i, d in zip(rest.tolist(), order[rest].tolist(),
                               declared[n_snv_rows:].tolist(), strict=True)
        ]
        codes = {label: code for code, label in enumerate(dict.fromkeys(chrom))}
        contig = np.fromiter(map(codes.__getitem__, chrom), dtype=np.intp, count=n)
        return cls(
            sites, source_ref_is_a1, lifted_site, contig[order], pos[order], site, declared,
            snvs, others,
        )

    def settle(self, genome: CpraGenome) -> _RowVerdicts:
        """Every sighting's verdict: the SNVs' in bulk, every other's one at a time."""
        try:
            snvs = settle_snvs(self.snvs, genome=genome)
        except LiftMismatchCarriesAllele as exc:
            refused = [self.sites[int(self.site[row])] for row in exc.rows]
            raise exc.naming(f"source site {raw_site_key(refused[0])}", refused) from exc
        verdicts = _RowVerdicts.of_snvs(snvs).followed_by(
            _RowVerdicts.of_sites(self.others, settle_sites(self.others, genome=genome))
        )
        verdicts.require_whole(self)
        return verdicts


def _alid_columns(
    alids: list[str],
) -> tuple[list[str], npt.NDArray[np.int64], list[str], list[str]]:
    """Each ALID's chromosome, position and two alleles, as columns; an ALID of other than
    four fields is refused."""
    fields = np.fromiter(map(methodcaller("count", ":"), alids), dtype=np.int64, count=len(alids))
    if len(alids) and not (fields == 3).all():
        bad = alids[int(np.flatnonzero(fields != 3)[0])]
        raise ValueError(f"{bad!r} is not an ALID, chrom:pos:a1:a2")
    flat = ":".join(alids).split(":") if alids else []
    positions = np.fromiter(map(int, flat[1::4]), dtype=np.int64, count=len(alids))
    return flat[0::4], positions, flat[2::4], flat[3::4]


def _lengths(alleles: list[str]) -> npt.NDArray[np.int64]:
    return np.fromiter(map(len, alleles), dtype=np.int64, count=len(alleles))


def _bytes_of(alleles: list[str]) -> npt.NDArray[np.uint8]:
    """One-base alleles as their ASCII bytes."""
    return np.frombuffer("".join(alleles).encode("ascii"), dtype=np.uint8)


def _declaration_columns(
    keys: Sequence[SourceKey], declarations: Callable[[SourceKey], tuple[bool, ...]]
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Each site's first declaration, and whether the other follows it (`_DECLARATION_CODES`);
    a site sighted under none is refused (`UndeclaredSighting`). `SiteDeclarations`, which
    answers ``(True, False)`` for a site sighted both ways, is read for every site at once."""
    if isinstance(declarations, SiteDeclarations):
        bits = declarations.bits(keys)
        if len(bits) and not bits.all():
            declarations(keys[int(np.flatnonzero(bits == 0)[0])])  # refuses it
        return (bits & _DECLARED) != 0, bits == _DECLARED | _UNDECLARED
    first = np.empty(len(keys), dtype=bool)
    second = np.empty(len(keys), dtype=bool)
    for i, key in enumerate(keys):
        said = declarations(key)
        coded = _DECLARATION_CODES.get(said)
        if coded is None:
            coded = _declaration_code(key, said)
        first[i], second[i] = coded
    return first, second


def _declaration_code(key: SourceKey, said: tuple[bool, ...]) -> tuple[bool, bool]:
    """`_DECLARATION_CODES`' code for a declarations tuple that repeats one, or refusal."""
    if not said:
        raise UndeclaredSighting(
            f"{raw_site_key(key)}: the declarations name no sighting of this site, so "
            "it would be settled under none and leave the routing with no reason"
        )
    distinct = tuple(dict.fromkeys(bool(d) for d in said))
    return _DECLARATION_CODES[distinct]


def _row_declarations(
    first: npt.NDArray[np.bool_], count: npt.NDArray[np.int64]
) -> npt.NDArray[np.bool_]:
    """Each row's declaration: its site's first, then, on a site's second row, the other."""
    starts = np.cumsum(count) - count
    declared = np.empty(int(count.sum()), dtype=bool)
    declared[starts] = first
    twice = count == 2
    declared[starts[twice] + 1] = ~first[twice]
    return declared


def _snv_rows(
    chrom: list[str], pos: npt.NDArray[np.int64], a1: npt.NDArray[np.uint8],
    a2: npt.NDArray[np.uint8], a1_is_ref: npt.NDArray[np.bool_], site: npt.NDArray[np.intp],
    declared: npt.NDArray[np.bool_], lifted: npt.NDArray[np.bool_],
) -> SnvSites:
    """The SNV sites' rows as `settle_snvs` takes them: each site's columns repeated for
    each of its rows, the source's `alt` the effect allele and its `ref` the other, which a
    declared sighting declares (`to_cpra`'s ``a2``)."""
    ref, alt = np.where(a1_is_ref, a1, a2), np.where(a1_is_ref, a2, a1)
    return SnvSites(
        np.asarray(chrom, dtype=object)[site] if len(site) else np.empty(0, dtype=object),
        pos[site], alt[site], ref[site],
        np.where(declared, _DECLARED_CODE[True], _DECLARED_CODE[False]).astype(np.uint8),
        lifted[site],
    )


#: ogquery's declaration code for a sighting: a declared one declares its `ref`, which is
#: `to_cpra`'s ``a2`` (the effect allele is ``a1``); an undeclared one declares neither.
_DECLARED_CODE: dict[bool, int] = {
    True: DECLARED_REF_CODES["a2"], False: DECLARED_REF_CODES[None],
}


def _other_site(
    chrom: str, pos: int, a1: str, a2: str, a1_is_ref: bool, *, declared: bool, lifted: bool
) -> SourceSite:
    """One sighting of a site that is not an SNV, as `settle_sites` takes it."""
    ref, alt = (a1, a2) if a1_is_ref else (a2, a1)
    return SourceSite(
        chrom, pos, effect=alt, other=ref, declared="other" if declared else None,
        lifted=lifted,
    )


#: A sighting's verdict: the CPRA it forms and whether its effect allele is ALT, or why
#: it forms none.
_Verdict = tuple[str, bool] | CpraDrop


@dataclass(frozen=True)
class _RowVerdicts:
    """Each sighting's verdict, as columns parallel to `_Sightings`' rows: its CPRA (None
    where it forms none), whether its effect allele is ALT, the `CpraDrop` of one that forms
    none (None where it forms one) and whether it was formed with REF taken from GRCh38
    (#540). `drop_disagreeing` changes them in place."""

    cpra: npt.NDArray[np.object_]
    effect_is_alt: npt.NDArray[np.bool_]
    reason: npt.NDArray[np.object_]
    changed: npt.NDArray[np.bool_]

    @classmethod
    def of_snvs(cls, verdicts: SnvVerdicts) -> _RowVerdicts:
        return cls(
            verdicts.cpra, verdicts.effect_is_alt.copy(), verdicts.reason,
            verdicts.reference_changed.copy(),
        )

    @classmethod
    def of_sites(
        cls, sites: Sequence[SourceSite], settled: Mapping[SourceSite, CpraVerdict]
    ) -> _RowVerdicts:
        """``sites``' verdicts, each a CPRA and an effect allele, or a reason."""
        n = len(sites)
        out = cls(
            np.full(n, None, dtype=object), np.zeros(n, dtype=bool),
            np.full(n, None, dtype=object), np.zeros(n, dtype=bool),
        )
        for row, site in enumerate(sites):
            verdict = settled[site]
            if verdict.cpra is not None and verdict.effect_is_alt is not None:
                out.cpra[row], out.effect_is_alt[row] = verdict.cpra, verdict.effect_is_alt
                out.changed[row] = verdict.reference_changed
            elif verdict.reason is not None:
                out.reason[row] = verdict.reason
            else:
                raise ValueError(f"{site}: a verdict with neither a CPRA nor a reason")
        return out

    def followed_by(self, other: _RowVerdicts) -> _RowVerdicts:
        return _RowVerdicts(*(
            np.concatenate([mine, theirs])
            for mine, theirs in zip(self.columns(), other.columns(), strict=True)
        ))

    def columns(self) -> tuple[np.ndarray, ...]:
        return self.cpra, self.effect_is_alt, self.reason, self.changed

    def formed(self) -> npt.NDArray[np.bool_]:
        """Which sightings form a CPRA: a CPRA is never empty, and None is false."""
        formed: npt.NDArray[np.bool_] = self.cpra.astype(bool)
        return formed

    def require_whole(self, sightings: _Sightings) -> None:
        """Every sighting that forms none carries a `CpraDrop`, and only a declared one was
        formed with REF taken from GRCh38: one that is not names a settlement's bug."""
        formed = self.formed()
        for row in np.flatnonzero(~formed).tolist():
            if not isinstance(self.reason[row], CpraDrop):
                key = sightings.sites[int(sightings.site[row])]
                raise TypeError(f"{raw_site_key(key)}: {self.reason[row]!r} is no CpraDrop")
        undeclared = np.flatnonzero(self.changed & ~sightings.declared)
        if len(undeclared):
            key = sightings.sites[int(sightings.site[undeclared[0]])]
            raise ValueError(
                f"{raw_site_key(key)}: an undeclared sighting has no REF to change (#540)"
            )

    def drop_disagreeing(self, sightings: _Sightings, site_rsids: SiteRsids) -> None:
        """Drop each lifted site that formed a CPRA whose sources' rsid dbSNP places far
        from it (`LiftRsidCheck`), under every declaration that formed it (#543). A site
        is asked with the CPRA of its first sighting that formed one (two that form
        different ones are refused, `settled`)."""
        formed = self.formed()
        asked = formed & sightings.lifted[sightings.site]
        sites, first = np.unique(sightings.site[asked], return_index=True)
        # Asked in GRCh38's order, so dbSNP's sorted keys are read in order, not at random.
        order = np.lexsort((sightings.position[sites], sightings.contig[sites]))
        sites, rows = sites[order], np.flatnonzero(asked)[first][order]
        far = site_rsids.check.disagreeing(
            self.cpra[rows].tolist(),
            [site_rsids.rsid_of(sightings.sites[s]) for s in sites.tolist()],
        )
        dropped = formed & np.isin(sightings.site, sites[far])
        self.cpra[dropped], self.reason[dropped] = None, CpraDrop.LIFT_RSID_DISAGREES
        self.effect_is_alt[dropped] = False
        log_disagreeing("CPRA routing", int(np.count_nonzero(far)))

    def settled(self, sightings: _Sightings) -> SettledSites:
        """Each site held to one routing entry: the CPRA and effect allele its admitting
        sightings agree on (`AdmittedTwoWays` where two admit differently), its flip, and
        each dropping sighting's reason (`_drops`)."""
        entry, routed = self._entries(sightings)
        at = np.flatnonzero(routed)
        keys = [sightings.sites[i] for i in at.tolist()]
        rows = entry[at]
        is_alt = self.effect_is_alt[rows]
        # `routed_swap`, column-wise: the reader's flip composed with the CPRA's for ALT.
        flips = sightings.reader_flipped[at] != ~is_alt
        changed = np.unique(sightings.site[self.changed & self.formed()])
        settled = SettledSites(
            dict(zip(keys, self.cpra[rows].tolist(), strict=True)),
            frozenset(compress(keys, flips.tolist())),
            dict(zip(keys, is_alt.tolist(), strict=True)),
            {}, {},
            reference_changed=frozenset(sightings.sites[i] for i in changed.tolist()),
        )
        return replace(settled, blocked=self._drops(sightings, routed, settled))

    def _entries(
        self, sightings: _Sightings
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
        """Each site's admitting row (its first sighting's where that forms one), and
        whether any sighting admits it; `AdmittedTwoWays` where two admit differently."""
        formed = self.formed()
        if not len(formed):
            return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=bool)
        first = np.flatnonzero(np.r_[True, sightings.site[1:] != sightings.site[:-1]])
        twice = np.r_[first[1:], len(sightings.site)] - first == 2
        second = np.where(twice, first + 1, first)
        by_first, by_second = formed[first], twice & formed[second]
        both = np.flatnonzero(by_first & by_second)
        differ = both[
            (self.cpra[first[both]] != self.cpra[second[both]])
            | (self.effect_is_alt[first[both]] != self.effect_is_alt[second[both]])
        ]
        if len(differ):
            raise self._two_ways(sightings, int(differ[0]), first, second)
        return np.where(by_first, first, second), by_first | by_second

    def _two_ways(
        self, sightings: _Sightings, at: int, first: npt.NDArray[np.intp],
        second: npt.NDArray[np.intp],
    ) -> AdmittedTwoWays:
        verdicts = {
            bool(sightings.declared[row]): self._verdict(row)
            for row in (int(first[at]), int(second[at]))
        }
        shown = "; ".join(
            f"{'declared' if declared else 'undeclared'}: {_shown(verdict)}"
            for declared, verdict in sorted(verdicts.items(), reverse=True)
        )
        return AdmittedTwoWays(
            f"{raw_site_key(sightings.sites[at])} is admitted two ways by the sources that "
            f"declare it and those that do not ({shown}); no routing entry can carry both "
            "(spec §4.0)"
        )

    def _verdict(self, row: int) -> _Verdict:
        cpra = self.cpra[row]
        if cpra is None:
            reason: CpraDrop = self.reason[row]
            return reason
        return cpra, bool(self.effect_is_alt[row])

    def _drops(
        self, sightings: _Sightings, routed: npt.NDArray[np.bool_], into: SettledSites
    ) -> frozenset[tuple[SourceKey, bool]]:
        """Each dropping sighting's reason by routing key and declaration, into ``into``;
        for a site no sighting admits, the reason Pass 2 counts a row of its key under
        when the key has one declaration only, the declared sighting's where there is one
        (``unformed``). The sightings a routed site's admitting one holds off its entry
        (``blocked``) are returned."""
        blocked: set[tuple[SourceKey, bool]] = set()
        unrouted: dict[int, dict[bool, CpraDrop]] = {}
        for row in np.flatnonzero(~self.formed()).tolist():
            at = int(sightings.site[row])
            key, declared = sightings.sites[at], bool(sightings.declared[row])
            reason: CpraDrop = self.reason[row]
            into.drops_by_declaration[(routing_key(key), declared)] = reason
            if routed[at]:
                blocked.add((key, declared))
            else:
                unrouted.setdefault(at, {})[declared] = reason
        for at, drops in unrouted.items():
            reason = drops[True] if True in drops else drops[False]
            into.unformed[routing_key(sightings.sites[at])] = reason
        return frozenset(blocked)


def _shown(verdict: _Verdict) -> str:
    if isinstance(verdict, CpraDrop):
        return f"dropped as {verdict}"
    cpra, effect_is_alt = verdict
    return f"{cpra}, effect allele {'ALT' if effect_is_alt else 'REF'}"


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

    def dropping_far(self, far: npt.NDArray[np.bool_]) -> SettledRows:
        """These rows, each formed one ``far`` marks dropped as `lift_rsid_disagrees`
        (#543): ``far[i]`` is whether row ``i``'s own rsid dbSNP places far from its CPRA
        (`LiftRsidCheck.disagreeing`), judged by the builder that read it."""
        if len(far) != len(self.cpra):
            raise ValueError("each settled row needs its own lift_rsid_disagrees verdict")
        dropped = [i for i in np.flatnonzero(far).tolist() if self.cpra[i] is not None]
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
        #: which its builder applies to the rows it settles (`SettledRows.dropping_far`);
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
