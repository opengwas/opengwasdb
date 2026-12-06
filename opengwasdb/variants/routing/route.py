"""`route_variants`: which Variant Index place every source coordinate reaches.

The authority decides. Under `LiftedUnion` the sources themselves are the
axis: Pass 1 reads each once, lifts the hg19 group to GRCh38 and names each
ALID by its first-named rsid. Under `FromReference` a Variant Reference is
the axis and its source keys the routing; Pass 1 runs to harvest names: the
reference's own names win, and the harvest fills every variant it leaves
unnamed (issue #258). A reference that names no source keys (a plain ALID
list, a Store Variant Table) can route only a GRCh38 row, by identity: when an
hg19 source is in the build, Pass 1's lifted union routes every site and the
reference stays the axis (issue #260); otherwise Pass 1's read of the sources
also says which of its ALIDs a source observed, the only ones that carry a
``source_alid`` (issue #261). Either harvest compares the names a site's
spellings carry, by one rule (issue #379).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, partial
from pathlib import Path
from typing import Any

from ogquery.cpra import ReferenceSequence

from opengwasdb.build.liftover import lifted_positions
from opengwasdb.readers.orientation import flipped_for_alt
from opengwasdb.readers.registry import SourceSpec, open_source
from opengwasdb.store_reader.identity import (
    is_primary_contig,
)
from opengwasdb.variants.axis import sorted_alids
from opengwasdb.variants.cpra import CpraGenome, LiftMismatchCarriesAllele
from opengwasdb.variants.normalise import canonical_alid
from opengwasdb.variants.reference import (
    UnsupportedReferenceVersion,
    VariantReference,
    read_variant_reference,
    require_extracted_with,
)
from opengwasdb.variants.routing.cpra import (
    ADMITS,
    CpraSettlement,
    SiteDeclarations,
    declaration_verdicts,
    settle_placement,
    verdict_column,
)
from opengwasdb.variants.routing.keys import (
    SourceKey,
    contig_label,
    folded_site,
    note_origin,
    raw_site_key,
    routing_key,
    source_alid,
)
from opengwasdb.variants.routing.lift import (
    NO_LIFTED_AWAY,
    LiftCollisions,
    LiftDrops,
    LiftedAway,
    LiftedAwayReason,
    UnionPlacement,
    collided_sites,
    find_lift_collisions,
    place_union,
)
from opengwasdb.variants.routing.lift_rsid import LiftRsidCheck, SiteRsids
from opengwasdb.variants.routing.names import (
    HARVEST_LABEL,
    NO_REFERENCE_NAMES,
    RoutedNames,
    SiteNames,
    harvested_names,
    union_names,
)
from opengwasdb.variants.routing.provenance import SuppliedCoordinates
from opengwasdb.variants.routing.table import RouteTable
from opengwasdb.variants.routing.union import (
    Pass1Stats,
    ReaderFactory,
    UnionOptions,
    consume_shards,
    materialize_site_union,
)
from opengwasdb.variants.routing.unplaced import (
    NO_UNPLACED_ROUTES,
    UnplacedRoute,
    UnplacedRoutes,
    settle_unplaced,
)
from opengwasdb.variants.rsid import RsidConflictPolicy, RsidConflicts

log = logging.getLogger(__name__)

#: What a refusal or a warning calls a build routed by its sources' own
#: union, unless the build says otherwise.
UNION_LABEL = "Two-pass build"


@dataclass(frozen=True)
class LiftedUnion:
    """The sources are the axis: every site read once, hg19 sites lifted.

    ``failure_threshold`` is the fraction of the hg19 group allowed to fail
    the lift before the build refuses (`LiftoverFailureError`).
    """

    chain_file: str | Path | None = None
    failure_threshold: float = 0.01


@dataclass(frozen=True)
class FromReference:
    """A Variant Reference is the axis, and its source keys route.

    A key the reference records as re-oriented has its statistics re-signed
    exactly as Pass 1's lift re-signs them, so a single-pass build stores what
    the two-pass one does (issue #354). Pass 1 runs to harvest the sources'
    rsids, which name every variant the reference leaves unnamed (issue #258);
    its lift then uses ``chain_file`` and ``failure_threshold``, though it
    routes nothing. A reference with no source keys is read beside its sources
    either way: with an hg19 source, Pass 1's lift, with the same chain and
    threshold, routes every site (issue #260); with none, Pass 1 says which
    ALIDs a source observed (issue #261).
    """

    reference: VariantReference
    chain_file: str | Path | None = None
    failure_threshold: float = 0.01


def routing_authority(
    path: str | Path | None,
    chain_file: str | Path | None,
    failure_threshold: float,
    *,
    cpras: bool,
    dbsnp: Mapping[str, Any] | None = None,
) -> LiftedUnion | FromReference:
    """Load the reference in the build's format, or route by the sources' union. A 0.4.0
    build names its dbSNP table by ``dbsnp`` (`dbsnp_build.cpra_dbsnp_identity`), and an
    artifact extracted against another, or none, is refused (`require_extracted_with`)."""
    if path is None:
        return LiftedUnion(chain_file, failure_threshold)
    if cpras:
        require_extracted_with(path, dbsnp)
    reference = read_variant_reference(path, cpras=cpras)
    log.info(
        "Single-pass build: variant axis loaded from %s (%d variants)", path, len(reference.alids)
    )
    return FromReference(reference, chain_file, failure_threshold)


class VariantRouting:
    """Where each source coordinate goes, and what each routed ALID is called.

    ``names`` and ``stats`` are values. The site map behind `alids`,
    `source_alids` and `table` is held only until `table` consumes it, so a
    genome-scale map is not resident through Pass 2: read `alids` and
    `source_alids` first, and call `table` once, before forking.

    ``lift_drops`` is each source site dropped because another source locus lifted
    onto its ALID (#325), by both identities, and the routing keys by which Pass 2
    counts their rows as `lift_collision`. ``lifted_away`` is the routing key of each
    site a lift placed where no Store row can be (Lifted Away), with the reason Pass 2
    counts its rows under (`split_lifted`, #376, #410). ``drops_by_declaration`` is, on a
    CPRA routing, each site that forms no CPRA by its routing key and whether the
    sighting declared its `ref` the reference, with that sighting's reason: a tuple two
    sources declare differently can drop for two reasons, which Pass 2 cannot yet tell
    apart by row, so it counts the key's rows under ``lifted_away``'s, and slice 6
    counts each source's from here (#517).

    ``placed_every_site`` says Pass 1 placed every source site, as a two-pass build
    does: a row the site map does not hold is one the routing dropped (a failed or
    off-primary lift, a collision, a tuple both assemblies declare) and is counted
    as such, never placed later by a Hybrid fold (issue #260).

    ``observed`` is the sites some source supplied, each with the ALID it routes to:
    what `source_alids` reads (#261). It is the site map itself, except under a plain
    reference (``plain_reference``), whose site map is the identity of every ALID it
    lists, observed or not; there Pass 1's sites, routed as Pass 2 routes them, are
    passed, and a plain reference that passes none is refused. ``supplied`` is the
    coordinates the sources supplied, recorded from the sites read and never from
    ``observed``: what a builder checks the provenance it writes against
    (`require_observed_provenance`).
    """

    def __init__(
        self,
        site_alid: Mapping[SourceKey, str],
        reoriented: Collection[SourceKey],
        *,
        axis: Sequence[str] | None,
        names: RoutedNames,
        stats: Pass1Stats,
        supplied: SuppliedCoordinates,
        lifted_away: LiftedAway = NO_LIFTED_AWAY,
        lift_drops: LiftDrops | None = None,
        placed_every_site: bool = False,
        observed: Mapping[SourceKey, str] | None = None,
        plain_reference: bool = False,
        effect_is_alt: Mapping[SourceKey, bool] | None = None,
        drops_by_declaration: Mapping[tuple[str, bool], str] | None = None,
        lifted: frozenset[SourceKey] = frozenset(),
        unformed: Mapping[str, str] | None = None,
        verdicts: Callable[[SourceKey], int] | None = None,
        lift_ranks: Mapping[SourceKey, int] | None = None,
        unplaced: UnplacedRoutes = NO_UNPLACED_ROUTES,
    ) -> None:
        if plain_reference and observed is None:
            raise ValueError(
                "a Variant Reference with no source keys routes every ALID it lists by "
                "identity, so its routing must say which ones a source observed; it says "
                "none, and every listed ALID would record a source_alid no source supplied"
            )
        self._site_alid: Mapping[SourceKey, str] | None = site_alid
        self._observed = observed
        self.supplied = supplied
        self._reoriented = reoriented
        self._axis = axis
        self.names = names
        self.stats = stats
        self.lifted_away = lifted_away
        self.lift_drops = lift_drops if lift_drops is not None else LiftDrops()
        self.placed_every_site = placed_every_site
        self._effect_is_alt = effect_is_alt
        self._lifted = lifted
        #: On a CPRA routing, each site that forms no CPRA by routing key, with the
        #: reason its rows are counted under in every Analysis, lifted or not (#517).
        self.unformed: Mapping[str, str] = unformed if unformed is not None else {}
        #: On a CPRA routing, each routed site's verdict under each declaration
        #: (`declaration_verdicts`), which Pass 2 checks each row's own declaration by.
        self._verdicts = verdicts
        #: Each lifted site's rank, the manifest index of the first source that read it.
        self._lift_ranks: Mapping[SourceKey, int] = lift_ranks if lift_ranks is not None else {}
        #: On a CPRA routing, the routes of the rows a harmoniser placed nowhere, settled
        #: after ordinary routing (#542): the entries of their own, among the site map's,
        #: and the rs numbers that keep each such row, which the table carries.
        self._unplaced = unplaced
        self.drops_by_declaration: Mapping[tuple[str, bool], str] = (
            drops_by_declaration if drops_by_declaration is not None else {}
        )

    @property
    def keys_cpras(self) -> bool:
        """Whether the routing's keys are CPRAs (format 0.4.0, #517), not 0.3 ALIDs."""
        return self._effect_is_alt is not None

    def _sites(self) -> Mapping[SourceKey, str]:
        if self._site_alid is None:
            raise ValueError("the site map was consumed by table(); read it before")
        return self._site_alid

    def _kind(self, cpras: bool, name: str) -> None:
        """Refuse a name for the other kind of key: a CPRA routing's keys are CPRAs, a 0.3
        routing's ALIDs, and each name says which it reads."""
        if self.keys_cpras and not cpras:
            other = name.replace("alid", "cpra")
            raise ValueError(f"this routing's keys are CPRAs (format 0.4.0): read {other}")
        if cpras and not self.keys_cpras:
            other = name.replace("cpra", "alid")
            raise ValueError(f"this routing's keys are 0.3 ALIDs: read {other}")

    @cached_property
    def alids(self) -> list[str]:
        """Every ALID the authority routes to, unique and in genomic order. A CPRA
        routing's keys are CPRAs, which it names `cpras` and refuses to call ALIDs."""
        self._kind(False, "alids")
        return sorted_alids(self._axis if self._axis is not None else self._reached)

    @cached_property
    def cpras(self) -> list[str]:
        """Every CPRA a CPRA routing routes to, unique and in genomic order. A 0.3
        routing's keys are ALIDs, and it refuses to call them CPRAs."""
        self._kind(True, "cpras")
        return sorted_alids(self._axis if self._axis is not None else self._reached)

    @property
    def reached_alids(self) -> frozenset[str]:
        """Every ALID a site of the site map reaches: under a plain reference, every
        ALID it lists, observed or not (`source_alids` holds the observed ones). A CPRA
        routing's are `reached_cpras`."""
        self._kind(False, "reached_alids")
        return self._reached

    @property
    def reached_cpras(self) -> frozenset[str]:
        """Every CPRA a site of a CPRA routing's site map reaches. A 0.3 routing's keys
        are `reached_alids`."""
        self._kind(True, "reached_cpras")
        return self._reached

    @cached_property
    def _reached(self) -> frozenset[str]:
        return frozenset(self._sites().values())

    def _observed_sites(self) -> Mapping[SourceKey, str]:
        return self._sites() if self._observed is None else self._observed

    @property
    def observed_alids(self) -> frozenset[str]:
        """The ALIDs a site some source supplied routes to: the only ones `source_alids`
        names a coordinate for (#261). A CPRA routing's are `observed_cpras`."""
        self._kind(False, "observed_alids")
        return self._observed_keys

    @property
    def observed_cpras(self) -> frozenset[str]:
        """The CPRAs a site some source supplied routes to, on a CPRA routing. A 0.3
        routing's are `observed_alids`."""
        self._kind(True, "observed_cpras")
        return self._observed_keys

    @cached_property
    def _observed_keys(self) -> frozenset[str]:
        return frozenset(self._observed_sites().values())

    def source_alids(self) -> dict[str, str | None]:
        """Each routed ALID's source-build ALID: the own coordinate of the sites a source
        supplied that reach it.

        The Store Variant Table's ``source_alid`` provenance. Several sites can
        reach one ALID (a liftover collapse, two assemblies); when they name
        different origins the provenance is ambiguous and is ``None``, never a
        guess (issue #85). A routed ALID no source observed has no entry, and is
        written ``.``: a plain reference routes it, but no source supplied a
        coordinate for it (#261). Computed afresh on each call.
        """
        by_alid: dict[str, str | None] = {}
        for site, alid in self._observed_sites().items():
            note_origin(by_alid, alid, source_alid(site))
        return by_alid

    def source_cpras(self) -> dict[str, str]:
        """Each routed CPRA's `source_cpra` (spec §4.0), on a CPRA routing: a CPRA some
        source observed on GRCh38 names itself; one only lifted sites reach names the
        first of them in ``(rank, site)`` order (the rank the manifest index of the first
        source that read the site), as the source spelt its locus (position as given,
        alleles upper-cased and neither trimmed nor shifted), the allele whose projection
        is the CPRA's REF first. A CPRA no source observed has no entry (written ``.``).
        Computed afresh on each call."""
        self._kind(True, "source_cpras")
        observed = self._observed_sites()
        own_entries = self._unplaced.lookup
        ordinary = (
            {s: c for s, c in observed.items() if s not in own_entries} if own_entries
            else observed
        )
        own, lifted = _observed_by_lift(ordinary, self._lifted, self._lift_ranks)
        out = {cpra: cpra for cpra in own}
        effect_is_alt = self._effect_is_alt or {}
        for cpra, site in lifted.items():
            out.setdefault(cpra, source_locus(site, effect_is_alt=effect_is_alt[site]))
        for cpra in own_entries.values():  # never another row's provenance (#542)
            out.setdefault(cpra, cpra)
        return out

    def table(
        self, axes: Sequence[Sequence[str]], *, keep_unmatched: bool = False
    ) -> RouteTable:
        """The fork-safe Pass 2 lookup onto ``axes``; the first axis holding an ALID places it.

        ``keep_unmatched`` keeps the associations no axis holds, by routing
        key, for a caller that places them later; otherwise they are only
        counted. Consumes the site map, so it runs once.
        """
        table = RouteTable.build(
            self._sites(), self._reoriented, axes, keep_unmatched=keep_unmatched,
            effect_is_alt=self._effect_is_alt, verdicts=self._verdicts,
            unplaced_names=self._unplaced.names,
            drops=self.drops_by_declaration.keys() if self._verdicts is not None else (),
        )
        self._site_alid = None
        self._observed = None
        self._reoriented = ()
        if self._effect_is_alt is not None:  # still a CPRA routing; the table holds it now
            self._effect_is_alt = {}
        return table


def _admitted_ranks(
    lifted: Collection[SourceKey],
    ranks: Mapping[tuple[SourceKey, bool], int],
    verdicts: Callable[[SourceKey], int],
) -> dict[SourceKey, int]:
    """Each lifted site's rank among the placements that reached its CPRA (spec §4.0): the
    first under a declaration that admits it, never under one that dropped it."""
    out: dict[SourceKey, int] = {}
    sites = list(lifted)
    for site, verdict in zip(sites, verdict_column(verdicts, sites).tolist(), strict=True):
        admitted = [
            ranks[(site, declared)] for declared in (True, False)
            if verdict & ADMITS[declared] and (site, declared) in ranks
        ]
        if not admitted:
            raise ValueError(
                f"{raw_site_key(site)} was routed, but no source read it under a "
                "declaration that admits it: it has no rank of its own (spec §4.0, #517)"
            )
        out[site] = min(admitted)
    return out


def _observed_by_lift(
    observed: Mapping[SourceKey, str],
    lifted: Collection[SourceKey],
    ranks: Mapping[SourceKey, int],
) -> tuple[set[str], dict[str, SourceKey]]:
    """The CPRAs a site observed on GRCh38 reaches, and for each CPRA lifted sites reach,
    the first of them in ``(rank, site)`` order (spec §4.0)."""
    own: set[str] = set()
    first: dict[str, tuple[int, SourceKey]] = {}
    for site, cpra in observed.items():
        if site not in lifted:
            own.add(cpra)
            continue
        ranked = (ranks[site], site)
        if cpra not in first or ranked < first[cpra]:
            first[cpra] = ranked
    return own, {cpra: site for cpra, (_rank, site) in first.items()}


def source_locus(site: SourceKey, *, effect_is_alt: bool) -> str:
    """A lifted site's `source_cpra`: its locus as its source spelt it, upper-cased, the
    allele whose projection is REF first (spec §4.0)."""
    chrom, pos, other, effect = site
    ref, alt = (other, effect) if effect_is_alt else (effect, other)
    return f"{chrom}:{pos}:{ref.upper()}:{alt.upper()}"


def route_variants(
    sources: Sequence[SourceSpec],
    authority: LiftedUnion | FromReference,
    *,
    on_rsid_conflict: RsidConflictPolicy = RsidConflictPolicy.REFUSE,
    n_workers: int = 1,
    union: UnionOptions | None = None,
    readers: ReaderFactory = open_source,
    label: str | None = None,
    cpra: CpraSettlement | None = None,
) -> VariantRouting:
    """Route every source coordinate to the Variant Index, and name what it reaches.

    Every coordinate is matched by its routing key (spec §4). ``n_workers`` and
    ``union`` shape Pass 1's parallel union and never change its result.
    ``readers`` opens a source; a test passes a fake. ``label`` is what a
    harvest's refusals and warnings call the build: by default a two-pass
    build under `LiftedUnion` and a single-pass one under `FromReference`.

    ``cpra``, given, routes to CPRAs (format 0.4.0, #517): every placed site is settled
    once against its genome (`settle_placement`), each routed key carries the flip
    that signs its rows for ALT, and a site that forms no CPRA is dropped and counted
    under its reason, as a lift's drops are. A version-2 Variant Reference fixes the
    reference axis and its recorded routes must agree with the settled placements.

    Raises `LiftoverFailureError` when more of the hg19 group fails the lift
    than the threshold allows, and ``ValueError`` when one routing key spells
    two assemblies' coordinates, when a disputed name meets
    ``on_rsid_conflict=refuse``, or when a rekeyed name disagrees with the
    independent walk of the raw names.
    """
    union_pass = _UnionPass(
        sources, n_workers, union if union is not None else UnionOptions(), Pass1Stats(), readers
    )
    if isinstance(authority, FromReference):
        _require_matching_version(authority.reference, cpra)
        if cpra is None and not _needs_lift_or_refuses(authority.reference, sources):
            return _route_by_reference(
                union_pass, authority, on_rsid_conflict, label or HARVEST_LABEL
            )
    default = HARVEST_LABEL if isinstance(authority, FromReference) else UNION_LABEL
    return _route_by_union(union_pass, authority, on_rsid_conflict, label or default, cpra)


def _require_matching_version(
    reference: VariantReference, cpra: CpraSettlement | None
) -> None:
    supported = (2,) if cpra is not None else (0, 1)
    if reference.version not in supported:
        version = "version 2" if cpra is not None else "version 0 or 1"
        raise UnsupportedReferenceVersion(
            f"this routing requires Variant Reference {version}, got version {reference.version}"
        )


def _needs_lift_or_refuses(reference: VariantReference, sources: Sequence[SourceSpec]) -> bool:
    """Whether ``reference`` cannot route ``sources`` itself, so Pass 1's lift must;
    raises ``ValueError`` for a source neither can place.

    A reference with source keys (an extraction artifact) routes every source it was
    extracted from. One without them routes a row only by its own coordinate, which
    is an hg38 ALID only for a GRCh38 source: an hg19 source's rows are lifted, by
    the lift the two-pass build uses (issue #260). A source declared under any other
    assembly cannot be placed either way, and is refused."""
    if reference.explicit_source_keys:
        return False
    unknown = sorted({s.assembly for s in sources} - {"hg19", "hg38"})
    if unknown:
        raise ValueError(
            f"the Variant Reference names no source keys, so it routes only a GRCh38 "
            f"source by its own coordinate, and an hg19 source by the lift; the manifest "
            f"declares {', '.join(map(repr, unknown))}, which neither places"
        )
    return any(s.assembly == "hg19" for s in sources)


def _route_by_union(
    union_pass: _UnionPass,
    authority: LiftedUnion | FromReference,
    policy: RsidConflictPolicy,
    label: str,
    cpra: CpraSettlement | None = None,
) -> VariantRouting:
    """Every site lifted and placed, each named by its first rsid. A collision's
    sources name nothing: they reach no ALID (#325). With ``cpra``, each placed site is
    settled to its CPRA (`_settled`) before anything is named.

    The sources' own union is the axis, or, under a `FromReference` whose reference
    names no source keys, the reference is (issue #260): it decides which ALIDs
    exist, and a site placed on none of them is off its axis, as an off-panel
    variant is to a two-pass build. A reference that names rsids names those
    variants, and the sources name the rest (issue #258)."""
    ranks: dict[tuple[SourceKey, bool], int] = {}
    placed, rsid_by_site, supplied = _place_union_pass(
        union_pass, authority,
        None if cpra is None else cpra.genome,
        None if cpra is None else cpra.declarations,
        ranks,
    )
    reference = authority.reference if isinstance(authority, FromReference) else None
    verdicts, lift_ranks, unplaced = None, None, NO_UNPLACED_ROUTES
    if cpra is not None:
        placed = _settled_naming(
            placed, cpra, ranks, union_pass.sources, _site_rsids(cpra, rsid_by_site)
        )
        if reference is not None:
            _check_cpra_routes(reference, placed)
        unplaced = _with_unplaced(placed, cpra, reference)
        verdicts = declaration_verdicts(
            cpra.declarations, placed.blocked, placed.reference_changed, unplaced
        )
        lift_ranks = _admitted_ranks(placed.lifted, ranks, verdicts)
        names = RoutedNames({}, RsidConflicts(policy, None))
    else:
        names = union_names(
            rsid_by_site.without(placed.dropped, collided_sites(placed.collisions)),
            placed.lookup, policy=policy, label=label,
            named=NO_REFERENCE_NAMES if reference is None else reference.rsid_by_alid,
        )
    return VariantRouting(
        placed.lookup, placed.reoriented,
        axis=None if reference is None else reference.alids,
        names=names, stats=union_pass.stats, supplied=supplied,
        lifted_away=placed.away,
        lift_drops=LiftDrops.of(placed.collisions, rsid_by_site.lifted),
        placed_every_site=True,
        effect_is_alt=placed.effect_is_alt,
        drops_by_declaration=placed.drops_by_declaration,
        lifted=placed.lifted,
        unformed=placed.unformed,
        verdicts=verdicts,
        lift_ranks=lift_ranks,
        unplaced=unplaced,
    )


def _with_unplaced(
    placed: UnionPlacement, cpra: CpraSettlement, reference: VariantReference | None = None
) -> UnplacedRoutes:
    """The routes of the rows a harmoniser placed nowhere (#542), settled now that
    ordinary routing is final, so none of them changes how another row is routed
    (`settle_unplaced`); the entries of their own are added to ``placed``'s settled
    maps, in place. With declarations not noted from Pass 1 there are none.

    An entry of their own that a version-2 ``reference`` routes otherwise is not added:
    its rows are dropped as `hm_unplaced`, where an ordinary row's would refuse the build
    (`_check_cpra_routes`), since such a row never decides whether a build succeeds."""
    noted = cpra.declarations
    if not isinstance(noted, SiteDeclarations) or not len(noted.unplaced):
        return NO_UNPLACED_ROUTES
    effect_is_alt = placed.effect_is_alt
    if not isinstance(effect_is_alt, dict):
        raise TypeError("a settled CPRA placement carries effect_is_alt as a dict")

    blocked = {site for site, _declared in placed.blocked}

    def route_of(site: SourceKey) -> UnplacedRoute | None:
        """The route every ordinary declaration of ``site`` takes, or None where any of
        them is dropped (spec §4.0: `SettledSites.blocked`)."""
        formed = placed.lookup.get(site)
        if formed is None or site in blocked:
            return None
        return UnplacedRoute(formed, effect_is_alt[site], site in placed.reoriented)

    routes = settle_unplaced(
        noted.unplaced, partial(formed_unplaced, cpra.genome),
        (noted.sighted(), route_of), cpra.dbsnp,
    )
    if reference is not None:
        routes = routes.without(_frozen_otherwise(reference, routes))
    placed.lookup.update(routes.lookup)
    placed.reoriented.update(routes.flipped)
    effect_is_alt.update(routes.effect_is_alt)
    return routes


def formed_unplaced(
    genome: CpraGenome, sites: Collection[SourceKey]
) -> dict[SourceKey, UnplacedRoute]:
    """The route each of ``sites`` forms at its own GRCh38 position, settled as an
    undeclared GRCh38 sighting is (`settle_placement`); a site that forms none has none."""
    settled = settle_placement(
        {site: canonical_alid(*site) for site in sites}, set(), lifted=frozenset(),
        settlement=CpraSettlement(genome, _undeclared),
    )
    return {
        site: UnplacedRoute(formed, settled.effect_is_alt[site], site in settled.reoriented)
        for site, formed in settled.lookup.items()
    }


def _undeclared(site: SourceKey) -> tuple[bool, ...]:
    """An unplaced sighting's one declaration: undeclared (`union.UNPLACED`)."""
    return (False,)


def _site_rsids(cpra: CpraSettlement, names: SiteNames) -> SiteRsids | None:
    """What settlement checks each lifted site's rsid with (#543): the build's dbSNP table,
    and the rsid the site's hg19 sources first named it by (`SiteNames.lifted`, Pass 1's
    one rsid a site); None for a build with no table, which checks none."""
    if cpra.dbsnp is None:
        return None
    return SiteRsids(LiftRsidCheck(cpra.dbsnp), names.lifted)


def _settled_naming(
    placed: UnionPlacement,
    cpra: CpraSettlement,
    ranks: Mapping[tuple[SourceKey, bool], int],
    sources: Sequence[SourceSpec],
    site_rsids: SiteRsids | None = None,
) -> UnionPlacement:
    """`_settled`, whose refusal of a lifted mismatch names the Analysis that read it."""
    try:
        return _settled(placed, cpra, site_rsids)
    except LiftMismatchCarriesAllele as exc:
        # A lifted mismatch is a declared sighting, so its rank is under the declaration.
        site = exc.sites[0] if exc.sites else None
        rank = ranks.get((site, True)) if isinstance(site, tuple) else None
        raise exc.by_analysis([s.analysis_id for s in sources], rank) from exc


def _check_cpra_routes(reference: VariantReference, placed: UnionPlacement) -> None:
    """An artifact freezes a key and its source-effect orientation, but does not say
    which declarations admit it. Compare the admitted routes before Pass 2 uses them.
    Sites the reference never saw still use the common settlement for Hybrid Overflow.
    """
    effect_is_alt = placed.effect_is_alt or {}
    for site, cpra in placed.lookup.items():
        frozen = _frozen_route(reference, site)
        flip = flipped_for_alt(effect_is_alt[site])
        if frozen is not None and frozen != (cpra, flip):
            raise ValueError(
                f"version-2 Variant Reference route for {raw_site_key(folded_site(site))} "
                f"disagrees with CPRA settlement: reference {frozen[0]} (flip={frozen[1]}), "
                f"settled {cpra} (flip={flip})"
            )


def _frozen_route(reference: VariantReference, site: SourceKey) -> tuple[str, bool] | None:
    """The CPRA and flip a version-2 ``reference`` freezes ``site``'s key to, or None
    where it freezes none."""
    if not reference.explicit_source_keys:
        return None
    key = folded_site(site)
    frozen = reference.source_lookup.get(key)
    return None if frozen is None else (frozen, key in reference.reoriented)


def _frozen_otherwise(
    reference: VariantReference, routes: UnplacedRoutes
) -> list[SourceKey]:
    """The sites of ``routes``' own entries that ``reference`` freezes to another CPRA or
    flip (`_with_unplaced`), each logged."""
    otherwise = [
        site for site, cpra in routes.lookup.items()
        if (frozen := _frozen_route(reference, site)) is not None
        and frozen != (cpra, flipped_for_alt(routes.effect_is_alt[site]))
    ]
    if otherwise:
        log.info(
            "%d Routing Key(s) of rows a harmoniser placed nowhere are routed otherwise by "
            "the version-2 Variant Reference; their rows are dropped as hm_unplaced (#542)",
            len(otherwise),
        )
    return otherwise


def _place_union_pass(
    union_pass: _UnionPass,
    authority: LiftedUnion | FromReference,
    sequence: ReferenceSequence | None = None,
    declarations: object = None,
    ranks: dict[tuple[SourceKey, bool], int] | None = None,
) -> tuple[UnionPlacement, SiteNames, SuppliedCoordinates]:
    """Pass 1's union placed on GRCh38: the placement, each site's first-named rsid, and
    the coordinates the union read, recorded before anything is placed (#261). On a CPRA
    routing, ``declarations`` that are a `SiteDeclarations` are noted from Pass 1's reads
    (each source's own declaration of each site, spec §4.0), every sighting must say its
    own, and ``ranks`` is given each lifted site's rank by declaration (`_UnionPass.sites`)."""
    notes = None
    if sequence is not None and isinstance(declarations, SiteDeclarations):
        notes = declarations
    tuples_by_assembly, rsid_by_site = union_pass.sites(
        notes, ranks if sequence is not None else None
    )
    supplied = SuppliedCoordinates.of_sites(
        site for sites in tuples_by_assembly.values() for site in sites
    )
    placed = place_union(
        tuples_by_assembly,
        chain_file=authority.chain_file,
        failure_threshold=authority.failure_threshold,
        sequence=sequence,
    )
    return placed, rsid_by_site, supplied


def _settled(
    placed: UnionPlacement, cpra: CpraSettlement, site_rsids: SiteRsids | None = None
) -> UnionPlacement:
    """``placed`` routed to CPRAs: its lookup settled, its flips composed for ALT, and the
    routing key of each site that forms no CPRA added to its drops with the reason; with
    ``site_rsids``, a lifted site whose rsid dbSNP places far from its CPRA is dropped so
    too, as `lift_rsid_disagrees` (#543)."""
    settled = settle_placement(
        placed.lookup, placed.reoriented, lifted=placed.lifted, settlement=cpra,
        site_rsids=site_rsids,
    )
    log.info(
        "CPRA routing: %d placed sites -> %d CPRAs; %d sites form none; %d flipped for ALT; "
        "%d lifted with REF taken from GRCh38",
        len(placed.lookup), len(set(settled.lookup.values())), len(settled.unformed),
        len(settled.reoriented), len(settled.reference_changed),
    )
    return placed._replace(
        lookup=settled.lookup,
        reoriented=set(settled.reoriented),
        away={**placed.away, **settled.unformed},
        lifted=placed.lifted & settled.lookup.keys(),
        effect_is_alt=settled.effect_is_alt,
        drops_by_declaration=settled.drops_by_declaration,
        unformed=settled.unformed,
        blocked=settled.blocked,
        reference_changed=settled.reference_changed,
        collisions=_collision_targets(placed, cpra),
    )


#: A lift collision's `target_cpra` where its one placement forms no CPRA (spec §21.5).
NO_TARGET_CPRA = "."


def _collision_targets(placed: UnionPlacement, cpra: CpraSettlement) -> LiftCollisions:
    """``placed``'s lift collisions keyed by the CPRA their one placement forms, the
    `target_cpra` a 0.4.0 `lift_collisions.tsv` names (spec §21.5), or `NO_TARGET_CPRA`
    where it forms none. The collided sites are settled as every placed site is
    (`settle_placement`), by their own declarations and the lift's swap of each."""
    if not placed.collisions:
        return {}
    sites = {site: alid for alid, group in placed.collisions.items() for site in group}
    settled = settle_placement(
        sites, placed.collided_reoriented, lifted=frozenset(sites), settlement=cpra
    )
    out: dict[str, tuple[SourceKey, ...]] = {}
    for alid, group in placed.collisions.items():
        target = target_cpra(alid, group, settled.lookup)
        out[target] = (*out.get(target, ()), *group)
    return out


def target_cpra(alid: str, group: Sequence[SourceKey], formed: Mapping[SourceKey, str]) -> str:
    """The one CPRA a collision's sites form at its placement ``alid``, or `NO_TARGET_CPRA`;
    two would be one placement forming two, which is refused."""
    cpras = {formed[site] for site in group if site in formed}
    if len(cpras) > 1:
        raise ValueError(
            f"the lift collision at {alid} forms {len(cpras)} CPRAs "
            f"({', '.join(sorted(cpras))}): one placement forms one (spec §4.0)"
        )
    return cpras.pop() if cpras else NO_TARGET_CPRA


def _unrouted_collisions(
    collisions: LiftCollisions, reference: VariantReference
) -> LiftCollisions:
    """``collisions`` less the sources ``reference`` routes itself, which Pass 2 places.

    Compared by Routing Key, case-folded as Pass 2 matches a row, so a source the
    reference stores under another spelling is not recorded as dropped."""
    if not collisions:
        return {}
    routed = {routing_key(site) for site in reference.source_lookup}
    kept = {
        alid: tuple(s for s in sites if routing_key(s) not in routed)
        for alid, sites in collisions.items()
    }
    return {alid: sites for alid, sites in kept.items() if sites}


@dataclass(frozen=True)
class _UnionPass:
    """Pass 1 over one build's sources, read when a routing needs their sites."""

    sources: Sequence[SourceSpec]
    n_workers: int
    options: UnionOptions
    stats: Pass1Stats
    readers: ReaderFactory

    def sites(
        self,
        declarations: SiteDeclarations | None = None,
        ranks: dict[tuple[SourceKey, bool], int] | None = None,
    ) -> tuple[dict[str, set[SourceKey]], SiteNames]:
        """The site union by assembly, and each site's first-named rsid in
        ``(rank, site)`` order. ``declarations``, given, is noted with each site's, and
        every sighting must say its own (#517); ``ranks``, given, is filled with each
        site off GRCh38's rank under each declaration it was read under, the manifest
        index of the first source that read it so."""

        def noted(
            assembly: str, site: SourceKey, bits: int, by: tuple[int, int],
            unplaced: frozenset[str],
        ) -> None:
            if declarations is not None:
                declarations.note_bits(site, bits, unplaced, assembly)
            if ranks is not None and assembly != "hg38":
                for declared, rank in zip((True, False), by, strict=True):
                    if rank >= 0:
                        held = ranks.get((site, declared), rank)
                        ranks[(site, declared)] = min(rank, held)

        listen = declarations is not None or ranks is not None
        result: tuple[dict[str, set[SourceKey]], SiteNames] = consume_shards(
            self.sources,
            partial(materialize_site_union, declarations=noted if listen else None),
            n_workers=self.n_workers,
            options=self.options,
            stats=self.stats,
            readers=self.readers,
            require_declarations=declarations is not None,
        )
        return result


def _without_off_primary_lifts(
    reference: VariantReference,
) -> tuple[VariantReference, LiftedAway]:
    """``reference`` less the source sites a lift placed on an alt, random or
    unplaced contig, and those sites' routing keys, each `LiftedAwayReason.OFF_PRIMARY` (#376).

    An extraction since #376 leaves such a site out, but one made before it routes
    an hg19 row onto ``11_KI270927v1_alt:…``. A site whose own contig is not the
    contig of the ALID it reaches was lifted; where that ALID is off the primary
    assembly the site is dropped, as a lift drops it, and so is an ALID only such
    sites reach. A site on an alt contig of its own assembly is a chromosome."""
    stale = _lifted_off_primary_sites(reference)
    if not stale:
        return reference, NO_LIFTED_AWAY
    trimmed = _without_sites(reference, stale)
    log.warning(
        "%d source key(s) of the Variant Reference were lifted onto an alt, random or "
        "unplaced contig by the extraction -- their rows are dropped, and so are the %d "
        "ALID(s) only they reach",
        len(stale), len(reference.alids) - len(trimmed.alids),
    )
    return trimmed, {routing_key(site): LiftedAwayReason.OFF_PRIMARY for site in stale}


def _without_sites(reference: VariantReference, sites: set[SourceKey]) -> VariantReference:
    """``reference`` without ``sites``, and without any off-primary ALID only they reach."""
    lookup = {site: alid for site, alid in reference.source_lookup.items() if site not in sites}
    reached = set(lookup.values())
    alids = [
        a for a in reference.alids if is_primary_contig(a.split(":", 1)[0]) or a in reached
    ]
    kept = set(alids)
    return replace(
        reference,
        alids=alids,
        source_lookup=lookup,
        rsid_by_alid={a: r for a, r in reference.rsid_by_alid.items() if a in kept},
        reoriented=reference.reoriented - sites,
    )


def _lifted_off_primary_sites(reference: VariantReference) -> set[SourceKey]:
    """The reference's source sites a lift moved onto the off-primary ALID they reach."""
    off_primary = {a for a in reference.alids if not is_primary_contig(a.split(":", 1)[0])}
    if not off_primary:
        return set()
    return {
        site
        for site, alid in reference.source_lookup.items()
        if alid in off_primary and _moved_by_a_lift(site, alid)
    }


def _without_frozen_collisions(
    reference: VariantReference, sources: Sequence[SourceSpec], chain_file: str | Path | None
) -> tuple[VariantReference, LiftCollisions]:
    """``reference`` less the source keys of every ALID it routes two lifted loci to,
    and those keys by ALID (#325, #260).

    An artifact extracted before #325 keeps such an ALID with both loci's keys, and
    routed as given it would store one locus's statistics under the other's rsid. The
    rule is the lift's (`find_lift_collisions`), held to the lifted keys
    (`_lifted_keys`). The ALID stays on the axis, which the reference decides; no
    source key reaches it. A build with no hg19 source lifted nothing, so its keys are
    not scanned."""
    assemblies = {source.assembly for source in sources}
    if not reference.explicit_source_keys or "hg19" not in assemblies:
        return reference, {}
    collisions = find_lift_collisions(
        _lifted_keys(reference.source_lookup, every_source_hg19=assemblies == {"hg19"},
                     chain_file=chain_file)
    )
    if not collisions:
        return reference, {}
    sites = collided_sites(collisions)
    first, first_sites = next(iter(collisions.items()))
    log.warning(
        "the Variant Reference routes %d ALID(s) from two or more lifted source loci "
        "(first: %s, from %s) -- all %d of their source keys are dropped, as a lift "
        "collision is (#325)",
        len(collisions), first, ", ".join(map(raw_site_key, first_sites)), len(sites),
    )
    return _without_sites(reference, sites), collisions


def _lifted_keys(
    lookup: Mapping[SourceKey, str], *, every_source_hg19: bool, chain_file: str | Path | None
) -> dict[SourceKey, str]:
    """The keys of an artifact's ``lookup`` that an hg19 source's lift placed, by ALID.

    With every source hg19, that is every key. In a mixed manifest, a key a lift moved
    (`_moved_by_a_lift`) was lifted. A key at its ALID's own locus may be a GRCh38
    key, or an hg19 key the chain leaves where it is: the artifact does not say which
    assembly spelled it. It counts as lifted where the chain places its coordinate,
    read as hg19, on its own ALID's locus. Only a key beside a moved key at one ALID can
    collide, so only those are lifted. No failure threshold applies, since a key the
    chain places elsewhere, or nowhere, is a GRCh38 key."""
    if every_source_hg19:
        return dict(lookup)
    moved = {site: alid for site, alid in lookup.items() if _moved_by_a_lift(site, alid)}
    reached = set(moved.values())
    beside = {
        site: alid for site, alid in lookup.items() if alid in reached and site not in moved
    }
    return moved | _left_in_place(beside, chain_file=chain_file)


def _left_in_place(
    lookup: Mapping[SourceKey, str], *, chain_file: str | Path | None
) -> dict[SourceKey, str]:
    """The keys of ``lookup`` whose coordinate, read as hg19, the chain leaves on the
    locus of the ALID they reach."""
    sites = list(lookup)
    landed = lifted_positions([(str(s[0]), int(s[1])) for s in sites], chain_file=chain_file)
    return {
        site: lookup[site]
        for site, place in zip(sites, landed, strict=True)
        if place is not None and not _moved_by_a_lift(place, lookup[site])
    }


def _moved_by_a_lift(site: tuple[str, int] | SourceKey, alid: str) -> bool:
    """Whether ``site`` reaches ``alid`` from another ``(contig, position)``: the one
    rule for whether a reference's source key was lifted, since a GRCh38 key names its
    ALID's own locus."""
    contig, position, _rest = alid.split(":", 2)
    return int(site[1]) != int(position) or contig_label(site[0]) != contig


def _merged_collisions(*groups: LiftCollisions) -> LiftCollisions:
    """The collisions of every group, each ALID's sites once, in sorted order."""
    sites_by_alid: dict[str, set[SourceKey]] = {}
    for group in groups:
        for alid, sites in group.items():
            sites_by_alid.setdefault(alid, set()).update(sites)
    return {alid: tuple(sorted(sites)) for alid, sites in sorted(sites_by_alid.items())}


def _route_by_reference(
    union_pass: _UnionPass,
    authority: FromReference,
    policy: RsidConflictPolicy,
    label: str,
) -> VariantRouting:
    """A reference's routing, named by the reference and Pass 1's harvest.

    The harvest is Pass 1's candidates, by routing key, minus the tuples both
    assemblies declare (issue #255 rounds 4-5). It names every variant the
    reference leaves unnamed, and the reference's own names win (issue #258),
    so a reference that names some rsids is never used as the whole answer. The
    reference routes, and the keys it records as re-oriented are the ones
    re-oriented (issue #354).

    An artifact's source keys are coordinates its sources supplied, so they are its
    provenance. A plain reference has none: its site map is the identity of every
    ALID it lists, so the sites Pass 1 read, routed as Pass 2 routes them, are what
    is observed (#261).
    """
    reference, off_primary = _without_off_primary_lifts(authority.reference)
    reference, frozen = _without_frozen_collisions(
        reference, union_pass.sources, authority.chain_file
    )
    placed, rsid_by_site, read = _place_union_pass(union_pass, authority)
    observed = _observed_by(reference, lambda: placed.lookup)
    # A tuple declared under both assemblies is two loci; naming the lifted
    # one from the other's row would attach an rsid to a variant a different
    # association owns.
    candidates = rsid_by_site.without(placed.dropped)
    # What the harvest's own lift collided on, less the sources the reference routes
    # itself: those rows are placed, so nothing is dropped of them. Each is named by
    # the rsid its own source gave it, whether or not the reference names rsids.
    lift_drops = LiftDrops.of(
        _merged_collisions(_unrouted_collisions(placed.collisions, reference), frozen),
        rsid_by_site.lifted,
    )
    names = harvested_names(
        candidates, reference.source_lookup, placed.lookup, policy=policy, label=label,
        named=reference.rsid_by_alid,
    )
    del rsid_by_site
    return VariantRouting(
        reference.source_lookup,
        reference.reoriented,
        axis=reference.alids,
        names=names,
        stats=union_pass.stats,
        supplied=_supplied_by(reference, read),
        lifted_away=off_primary,
        lift_drops=lift_drops,
        observed=observed,
        plain_reference=not reference.explicit_source_keys,
    )


def _supplied_by(reference: VariantReference, read: SuppliedCoordinates) -> SuppliedCoordinates:
    """The coordinates a reference's build may record as ``source_alid``: an artifact's
    recorded source keys, which its extraction read, or the sites Pass 1 ``read``."""
    if reference.explicit_source_keys:
        return SuppliedCoordinates.of_sites(reference.source_lookup)
    return read


def _observed_by(
    reference: VariantReference, sites: Callable[[], Iterable[SourceKey]]
) -> dict[SourceKey, str] | None:
    """What a plain reference observed: of the ``sites`` a source supplied, each one
    it routes, with the ALID it reaches, matched by Routing Key as Pass 2 matches a row
    (`folded_site`) (#261). None for an artifact, whose source keys are observations
    already; ``sites`` is read only for a plain reference."""
    if reference.explicit_source_keys:
        return None
    routed: dict[SourceKey, str] = {}
    for site in sites():
        alid = reference.source_lookup.get(folded_site(site))
        if alid is not None:
            routed[site] = alid
    return routed

