"""Rows a harmoniser placed nowhere, settled once ordinary routing is final (#542).

Spec §4.1. A row of an older GWAS Catalog harmonised file whose `hm_code` is 14, 15 or
16 is one its harmoniser placed nowhere, and its main-column position is the submitter's:
often GRCh37, or on an alt or random scaffold (#410). Often, too, it is right. A 0.4.0
build that names a dbSNP table reads such a row, flagged, at its raw position: an
*unplaced sighting* (`union.UNPLACED`).

**An unplaced row never changes how another row is routed** (owner's ruling, 2 Dec
2026). Pass 1 notes its sighting apart (`UnplacedSightings`), by its Routing Key, the
case-folded key Pass 2's route table finds every spelling of a row by, and never adds it
to the site union: it takes no part in a lift, a lift collision, the both-assembly drop
or settlement. Once those are final, `settle_unplaced` settles each key against the
genome and dbSNP alone. A key routes its unplaced rows only where:

- every unplaced sighting of it is a GRCh38 source's;
- its raw position forms a CPRA, settled as an undeclared GRCh38 sighting is, and
  dbSNP names that CPRA; and
- no ordinary sighting of the key is routed elsewhere or dropped. Where ordinary
  sightings route it, to that CPRA with the same flip, the unplaced rows share their
  entry; where none sighted it, the key gets an entry of its own, to that CPRA.

A GRCh37 position that happens to fall on a GRCh38 base matching one allele is not
enough on its own, since a quarter or more of SNVs would pass by chance; hence dbSNP.

**Each row is judged on its own rsid** (`UnplacedRoutes.names`), never on another
Analysis's, so what an Analysis keeps does not depend on the Analyses it is built with.
A row that carries no rsid is kept. One that carries an rsid is kept only where it is
dbSNP's for the key's CPRA: the rsid dbSNP names that CPRA by, an rsid dbSNP merged into
that one, or one of the rsids `disputes.tsv.gz` lists at that CPRA, the one chosen there
and those dropped there. The check is per CPRA, as ADR 0110 §1's rule is: whether a
dropped rsid also names another CPRA is not asked. A key none of whose rows could be
kept gets no entry, so no CPRA is added that would hold no row.

A row that is not kept is dropped as `hm_unplaced`, as every such row was before.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from opengwasdb.variants.dbsnp import DbsnpError, parse_rsid
from opengwasdb.variants.routing.keys import SourceKey, folded_site, routing_key

if TYPE_CHECKING:
    from opengwasdb.variants.dbsnp import DbsnpRsids

__all__ = [
    "NO_RSID",
    "NO_UNPLACED_ROUTES",
    "UnplacedRoute",
    "UnplacedRoutes",
    "UnplacedSightings",
    "rsid_number",
    "settle_unplaced",
]

log = logging.getLogger(__name__)

#: What an unplaced sighting that carried no rsid gathers (`union._gather_unplaced`).
NO_RSID = ""


class UnplacedRoute(NamedTuple):
    """Where a site routes: its CPRA, whether its effect allele is the CPRA's ALT, and
    whether its rows are flipped for ALT."""

    cpra: str
    effect_is_alt: bool
    flipped: bool


@dataclass
class _Sighted:
    """One Routing Key's unplaced sightings: the key's folded spelling, the rsids they
    carried (`NO_RSID` for one that carried none), and whether any was a source's not
    on GRCh38."""

    site: SourceKey
    rsids: set[str] = field(default_factory=set)
    off_grch38: bool = False


class UnplacedSightings:
    """Pass 1's unplaced sightings, gathered by Routing Key (module docstring)."""

    def __init__(self) -> None:
        self._by_key: dict[str, _Sighted] = {}

    def note(self, assembly: str, site: SourceKey, rsids: Collection[str]) -> None:
        """Note an unplaced sighting of ``site`` by a source of ``assembly``, and the rsids
        its rows carried."""
        key = routing_key(site)
        held = self._by_key.get(key)
        if held is None:
            held = self._by_key[key] = _Sighted(folded_site(site))
        held.rsids.update(rsids)
        held.off_grch38 = held.off_grch38 or assembly != "hg38"

    def __len__(self) -> int:
        return len(self._by_key)

    def held(self) -> Mapping[str, _Sighted]:
        """Each Routing Key's sightings."""
        return self._by_key

    def ordinary_at(
        self, keys: Collection[str], sites: Iterable[SourceKey]
    ) -> dict[str, list[SourceKey]]:
        """The ``sites`` (ordinary sightings) each of ``keys`` spells. Compared by
        position first, so a genome-scale union is scanned without forming its keys."""
        positions = {self._by_key[key].site[:2] for key in keys}
        out: dict[str, list[SourceKey]] = {}
        for site in sites:
            if (site[0], int(site[1])) in positions:
                key = routing_key(site)
                if key in keys:
                    out.setdefault(key, []).append(site)
        return out


@dataclass(frozen=True)
class UnplacedRoutes:
    """What `settle_unplaced` made of a routing's unplaced sightings: the entries of the
    keys no ordinary sighting reached (each by its folded spelling, to its CPRA), the
    ordinary sites whose entries the unplaced rows of their key share, and, by Routing
    Key, the rs numbers that keep a row there (an empty set keeps only a row with none)."""

    lookup: Mapping[SourceKey, str] = field(default_factory=dict)
    effect_is_alt: Mapping[SourceKey, bool] = field(default_factory=dict)
    flipped: frozenset[SourceKey] = frozenset()
    shared: frozenset[SourceKey] = frozenset()
    names: Mapping[str, frozenset[int]] = field(default_factory=dict)

    def admits(self, site: SourceKey) -> bool:
        """Whether ``site``'s entry routes the unplaced rows of its key."""
        return site in self.lookup or site in self.shared


#: No unplaced row is routed: a routing with no unplaced sighting, or no dbSNP table.
NO_UNPLACED_ROUTES = UnplacedRoutes()


def settle_unplaced(
    sightings: UnplacedSightings,
    form: Callable[[Collection[SourceKey]], Mapping[SourceKey, UnplacedRoute]],
    ordinary: tuple[Iterable[SourceKey], Callable[[SourceKey], UnplacedRoute | None]],
    dbsnp: DbsnpRsids | None,
) -> UnplacedRoutes:
    """Settle each key ``sightings`` holds (module docstring): ``form`` gives the route
    each folded spelling forms as an undeclared GRCh38 sighting, where it forms one;
    ``ordinary`` is every site an ordinary sighting reached and the route each ended
    with (None where it was dropped). With no ``dbsnp`` table nothing is routed, and
    every unplaced row is dropped, as every such row was before #542."""
    if dbsnp is None or not len(sightings):
        _log_settled(len(sightings), NO_UNPLACED_ROUTES)
        return NO_UNPLACED_ROUTES
    named = _named(_formed(sightings, form), dbsnp)
    sites, route_of = ordinary
    at = sightings.ordinary_at(named.keys(), sites)
    settling = _Settling()
    for key, (candidate, accepted) in named.items():
        settling.add(key, candidate, accepted, at.get(key), route_of)
    routes = settling.settled()
    _log_settled(len(sightings), routes)
    return routes


class _Candidate(NamedTuple):
    """A key's unplaced sightings and the route its folded spelling forms."""

    sighted: _Sighted
    route: UnplacedRoute


def _formed(
    sightings: UnplacedSightings,
    form: Callable[[Collection[SourceKey]], Mapping[SourceKey, UnplacedRoute]],
) -> dict[str, _Candidate]:
    """Each key every unplaced sighting of which is a GRCh38 source's, and whose folded
    spelling forms a route."""
    on_grch38 = {key: s for key, s in sightings.held().items() if not s.off_grch38}
    formed = form([sighted.site for sighted in on_grch38.values()])
    return {
        key: _Candidate(sighted, formed[sighted.site])
        for key, sighted in on_grch38.items()
        if sighted.site in formed
    }


def _named(
    candidates: Mapping[str, _Candidate], dbsnp: DbsnpRsids
) -> dict[str, tuple[_Candidate, frozenset[int]]]:
    """Each candidate key whose CPRA dbSNP names, with the rs numbers among its rows'
    rsids that are dbSNP's for that CPRA (module docstring)."""
    keys = list(candidates)
    found = dbsnp.lookup([candidates[key].route.cpra for key in keys])
    numbers = _numbers(candidate.sighted.rsids for candidate in candidates.values())
    merged = dbsnp.merged_into(numbers.values())
    out: dict[str, tuple[_Candidate, frozenset[int]]] = {}
    columns = (found.named.tolist(), found.rsid.tolist(), found.disputed.tolist())
    for key, is_named, chosen, disputed in zip(keys, *columns, strict=True):
        if is_named:
            candidate = candidates[key]
            listed = dbsnp.listed_at(candidate.route.cpra) if disputed else frozenset()
            held = [numbers[rsid] for rsid in candidate.sighted.rsids if rsid in numbers]
            out[key] = (candidate, _accepted(held, chosen, merged, listed))
    return out


def _numbers(rsids: Iterable[Collection[str]]) -> dict[str, int]:
    """Each of ``rsids`` that is an rs identifier, with its rs number."""
    return {
        rsid: number
        for held in rsids
        for rsid in held
        if (number := rsid_number(rsid)) is not None
    }


def _accepted(
    numbers: Iterable[int], chosen: int, merged: Mapping[int, int], listed: frozenset[int]
) -> frozenset[int]:
    """The ``numbers`` that are dbSNP's for a CPRA it names ``chosen``: that rsid, one
    merged into it, or one its dispute lists (``listed``)."""
    return frozenset(
        number for number in numbers
        if number == chosen or merged.get(number) == chosen or number in listed
    )


@dataclass
class _Settling:
    """The routes `settle_unplaced` has settled so far."""

    lookup: dict[SourceKey, UnplacedRoute] = field(default_factory=dict)
    shared: set[SourceKey] = field(default_factory=set)
    names: dict[str, frozenset[int]] = field(default_factory=dict)

    def add(
        self, key: str, candidate: _Candidate, accepted: frozenset[int],
        ordinary: list[SourceKey] | None,
        route_of: Callable[[SourceKey], UnplacedRoute | None],
    ) -> None:
        """Route ``key``'s unplaced rows where the module docstring's rule allows:
        ``ordinary`` is the sites ordinary sightings of the key reached, if any."""
        if NO_RSID not in candidate.sighted.rsids and not accepted:
            return  # no row of the key could be kept
        if ordinary is None:
            self.lookup[candidate.sighted.site] = candidate.route
        elif all(route_of(site) == candidate.route for site in ordinary):
            self.shared.update(ordinary)
        else:
            return  # an ordinary sighting routes the key elsewhere, or dropped it
        self.names[key] = accepted

    def settled(self) -> UnplacedRoutes:
        return UnplacedRoutes(
            lookup={site: route.cpra for site, route in self.lookup.items()},
            effect_is_alt={site: route.effect_is_alt for site, route in self.lookup.items()},
            flipped=frozenset(site for site, route in self.lookup.items() if route.flipped),
            shared=frozenset(self.shared),
            names=self.names,
        )


def rsid_number(rsid: str) -> int | None:
    """``rsid``'s rs number, or None where it is no rs identifier dbSNP could hold."""
    if not rsid:
        return None
    try:
        return parse_rsid(rsid)
    except DbsnpError:
        return None


def _log_settled(n_keys: int, routes: UnplacedRoutes) -> None:
    if n_keys:
        log.info(
            "%d Routing Key(s) a row its harmoniser placed nowhere reached; %d route such "
            "rows after ordinary routing (%d on an entry of their own, %d sharing one), "
            "each row kept only where its own rsid, if any, is dbSNP's for the CPRA",
            n_keys, len(routes.names), len(routes.lookup), len(routes.names) - len(routes.lookup),
        )
