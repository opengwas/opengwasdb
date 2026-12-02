"""A site its harmoniser placed nowhere, checked against dbSNP at settlement (#542).

Spec §4.1. A row of an older GWAS Catalog harmonised file whose `hm_code` is 14, 15 or
16 is one its harmoniser placed nowhere, and its main-column position is the submitter's:
often GRCh37, or on an alt or random scaffold (#410). Often, too, it is right. A 0.4.0
build that names a dbSNP table reads such a row, flagged, at its raw position (an
*unplaced sighting*, `union.UNPLACED`), settles the CPRA that position forms as it
settles an undeclared sighting, and keeps it only where that position checks out
(owner's ruling, 1 Dec 2026):

- dbSNP names the CPRA, and
- every rsid the site's unplaced sightings carried is dbSNP's for that CPRA: the rsid
  dbSNP names it by, an rsid dbSNP merged into that one, or one of the rsids
  `disputes.tsv.gz` lists at that CPRA, a disputed CPRA's losing names, which the
  table holds nowhere else.

A GRCh37 position that happens to fall on a GRCh38 base matching one allele is not
enough on its own, since a quarter or more of SNVs would pass by chance; hence dbSNP.
A site's unplaced sightings are judged together: one whose rsid dbSNP places elsewhere
drops every unplaced row of that site, the rows that carry no rsid or the right one
included, since nothing says which source spelt the position right. A row that is
dropped is dropped as `hm_unplaced`, as every such row was before.
"""

from __future__ import annotations

import gzip
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from opengwasdb.variants.dbsnp import DISPUTES, DbsnpError, parse_rsid
from opengwasdb.variants.routing.keys import SourceKey

if TYPE_CHECKING:
    from opengwasdb.variants.dbsnp import DbsnpRsids

__all__ = ["UnplacedSites", "verified_unplaced"]

#: Each site an unplaced sighting reached, with the CPRA its raw position formed and the
#: rsids its unplaced sightings carried (empty where none carried one).
UnplacedSites = Mapping[SourceKey, tuple[str, frozenset[str]]]


def verified_unplaced(sites: UnplacedSites, dbsnp: DbsnpRsids | None) -> frozenset[SourceKey]:
    """The ``sites`` whose unplaced sightings check out against ``dbsnp`` (module
    docstring). None of them does where the build names no dbSNP table: each is then
    dropped, as every such row was before #542."""
    if dbsnp is None or not sites:
        return frozenset()
    named = _named_sites(sites, dbsnp)
    names = _Names.of(dbsnp, named)
    return frozenset(site.key for site in named if names.check_out(site))


class _NamedSite(NamedTuple):
    """A site whose raw position formed a CPRA dbSNP names ``chosen``."""

    key: SourceKey
    cpra: str
    rsids: frozenset[str]
    chosen: int
    disputed: bool


def _named_sites(sites: UnplacedSites, dbsnp: DbsnpRsids) -> list[_NamedSite]:
    """The ``sites`` whose CPRA dbSNP names, with the rsid it names it by."""
    keys = list(sites)
    found = dbsnp.lookup([sites[key][0] for key in keys])
    columns = (found.named.tolist(), found.rsid.tolist(), found.disputed.tolist())
    return [
        _NamedSite(key, *sites[key], int(chosen), bool(disputed))
        for key, is_named, chosen, disputed in zip(keys, *columns, strict=True)
        if is_named
    ]


_NONE: frozenset[int] = frozenset()


@dataclass(frozen=True)
class _Names:
    """What dbSNP holds besides a CPRA's own rsid that names it: each merged-away rsid's
    current one, and every rsid a disputed CPRA's line in `disputes.tsv.gz` lists."""

    merged_into: Mapping[str, int]
    listed: Mapping[str, frozenset[int]]

    @classmethod
    def of(cls, dbsnp: DbsnpRsids, named: list[_NamedSite]) -> _Names:
        return cls(
            _merged_into(dbsnp, {rsid for site in named for rsid in site.rsids}),
            _listed_at(dbsnp, {site.cpra for site in named if site.disputed}),
        )

    def check_out(self, site: _NamedSite) -> bool:
        """Whether every rsid of a named ``site`` is dbSNP's for its CPRA (`_names`); a
        site whose rows carried none passes."""
        at = self.listed.get(site.cpra, _NONE)
        return all(_names(rsid, site.chosen, self.merged_into, at) for rsid in site.rsids)


def _names(rsid: str, chosen: int, merged_into: Mapping[str, int], listed: frozenset[int]) -> bool:
    """Whether a row's ``rsid`` is dbSNP's for a CPRA it names ``chosen``: that rsid, one
    merged into it, or one of the rsids its dispute lists."""
    number = _number(rsid)
    if number is None:
        return False
    return number == chosen or merged_into.get(rsid) == chosen or number in listed


def _number(rsid: str) -> int | None:
    """``rsid``'s rs number, or None where it is no rs identifier dbSNP could hold."""
    try:
        return parse_rsid(rsid)
    except DbsnpError:
        return None


def _merged_into(dbsnp: DbsnpRsids, rsids: set[str]) -> dict[str, int]:
    """Each of ``rsids`` dbSNP merged into another, with the current rsid it was merged
    into (the table's merged pairs, sorted by the merged rsid)."""
    numbers = {rsid: number for rsid in rsids if (number := _number(rsid)) is not None}
    merged = dbsnp.merged_rsid
    if not numbers or not len(merged):
        return {}
    wanted = np.fromiter(numbers.values(), dtype=np.int64, count=len(numbers))
    at = np.minimum(np.searchsorted(merged, wanted), len(merged) - 1)
    hit = np.asarray(merged[at]).astype(np.int64) == wanted
    current = np.asarray(dbsnp.merged_current_rsid[at]).astype(np.int64)
    return {
        rsid: int(into)
        for rsid, is_hit, into in zip(numbers, hit.tolist(), current.tolist(), strict=True)
        if is_hit
    }


def _listed_at(dbsnp: DbsnpRsids, cpras: set[str]) -> dict[str, frozenset[int]]:
    """Every rsid `disputes.tsv.gz` lists at each of ``cpras``, the chosen one with the
    names it beat (``CPRA<TAB>rsids<TAB>chosen``, ADR 0110 §1). The table checked each
    line's shape when it was opened."""
    if not cpras:
        return {}
    listed: dict[str, frozenset[int]] = {}
    with gzip.open(dbsnp.path / DISPUTES, "rt", encoding="ascii") as stream:
        for line in stream:
            cpra, _, rest = line.partition("\t")
            if cpra in cpras:
                names = rest.partition("\t")[0].split(",")
                listed[cpra] = frozenset(parse_rsid(name) for name in names)
    return listed
