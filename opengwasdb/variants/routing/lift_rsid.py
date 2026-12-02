"""A lifted site whose source rsid dbSNP places far from where the lift put it (#543).

Spec §4.0. The chain and dbSNP's own remapping sometimes disagree: a GRCh37 row lifted to
GRCh38 lands at one place, while dbSNP 157 places the rsid its source carries somewhere
else. Of a 78-row sample of such rows checked against NCBI, half were a wrong lift and a
tenth a segmental duplication, so the lifted statistics may sit at the wrong locus. The
owner's ruling of 2 Dec 2026: a lifted row whose source rsid dbSNP places
`LIFT_RSID_DISAGREES_BP` or more from its lifted GRCh38 position, or only on another
chromosome, is dropped and counted `lift_rsid_disagrees`.

"Places" is `DbsnpRsids.placements`: the rsid's own CPRAs in the table, those a dispute
lists it at, and, for a merged-away rsid, its current rsid's. The nearest placement
decides. Nothing else drops a row:

- an rsid dbSNP places nowhere (not held, or merged into one that names nothing);
- no rsid, or a cell that names no rs identifier dbSNP could hold (`rsid_number`);
- an rsid placed at the lifted position itself, with other alleles (the owner: leave
  them; #540's settlement handles their alleles), or anywhere nearer than the threshold.

Only a lifted site is asked: a GRCh38 source's row never is. A build with no dbSNP
table has no check, and keeps every lifted row as before.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
import numpy.typing as npt

from opengwasdb.variants.routing.unplaced import rsid_number

if TYPE_CHECKING:
    from opengwasdb.variants.dbsnp import DbsnpRsids, Placement
    from opengwasdb.variants.dbsnp_build import BuildDbsnp
    from opengwasdb.variants.routing.keys import SourceKey

__all__ = [
    "LIFT_RSID_DISAGREES_BP", "LiftRsidCheck", "SiteRsids", "lift_rsid_check", "log_disagreeing",
]

log = logging.getLogger(__name__)

#: The distance, in bases, from which a lifted row's source rsid placed by dbSNP on the
#: same chromosome drops it (the owner's ruling of 2 Dec 2026, #543). Below it the
#: measured differences look like local lift or position noise, and are kept.
LIFT_RSID_DISAGREES_BP: Final = 100_000
#: The largest rs number `_placed_at` compares as itself.
_INT64_MAX: Final = int(np.iinfo(np.int64).max)


class LiftRsidCheck:
    """One build's check of its lifted sites' rsids against its dbSNP table. It remembers
    each rsid's placements once read, so a build asking batch by batch reads the table
    once for each rsid it has not asked about."""

    def __init__(self, dbsnp: DbsnpRsids) -> None:
        self.dbsnp = dbsnp
        self._known: dict[int, frozenset[Placement]] = {}

    def disagreeing(self, cpras: Sequence[str], rsids: Sequence[str]) -> npt.NDArray[np.bool_]:
        """For each lifted site, its CPRA (``cpras[i]``, where the lift put it) and the rsid
        its source carries (``rsids[i]``, ``""`` for none): whether dbSNP places that rsid
        `LIFT_RSID_DISAGREES_BP` or more away, or only on another chromosome (module
        docstring). An rsid dbSNP names that CPRA by, merged into that one, or lists there
        is placed at it, so it is found by one join on the CPRA; only the rest are looked
        for across the table."""
        if len(cpras) != len(rsids):
            raise ValueError("each lifted CPRA needs the rsid its source carries, or none")
        out = np.zeros(len(cpras), dtype=bool)
        rows, numbers = _parsed_rsids(rsids)
        if not len(rows):
            return out
        away = ~self._placed_at([cpras[i] for i in rows.tolist()], numbers)
        if away.any():
            out[rows[away]] = self._far(
                [cpras[i] for i in rows[away].tolist()],
                [numbers[k] for k in np.flatnonzero(away).tolist()],
            )
        return out

    def _far(self, cpras: list[str], numbers: list[int]) -> npt.NDArray[np.bool_]:
        """Whether dbSNP's nearest place for each rsid ``numbers[i]``, which it does not
        place at ``cpras[i]``, is `LIFT_RSID_DISAGREES_BP` or more away, or on no place of
        that CPRA's chromosome; an rsid placed nowhere is not."""
        labels, positions = zip(*(cpra.split(":")[:2] for cpra in cpras), strict=True)
        near = self.dbsnp.nearest_placements(
            numbers, labels, [int(position) for position in positions], known=self._known,
        )
        return near.held & ((near.distance < 0) | (near.distance >= LIFT_RSID_DISAGREES_BP))

    def _placed_at(self, cpras: list[str], numbers: list[int]) -> npt.NDArray[np.bool_]:
        """Whether dbSNP places each rsid at its own CPRA: names the CPRA by it, by the rsid
        it was merged into, or lists either there (ADR 0110 §1)."""
        at = self.dbsnp.names_at(cpras, numbers)
        # An rs number past int64 is in no table (`_in_rsid_range`): it is never narrowed
        # onto another rsid, so it is compared as -1, which no table holds.
        ours = np.fromiter((n if n <= _INT64_MAX else -1 for n in numbers), np.int64,
                           len(numbers))
        current = np.fromiter(map(at.current, ours.tolist()), np.int64, len(ours))
        chosen = at.found.rsid.astype(np.int64)
        out: npt.NDArray[np.bool_] = at.found.named & ((chosen == ours) | (chosen == current))
        for i in np.flatnonzero(at.found.disputed & ~out).tolist():
            # Only a disputed CPRA lists rsids. The row is dropped only on dbSNP's word, so
            # an alias of a listed name places its rsid here too (module docstring).
            out[i] = at.is_dbsnps(i, numbers[i], alias_of_listed=True)
        return out


def _parsed_rsids(rsids: Sequence[str]) -> tuple[npt.NDArray[np.intp], list[int]]:
    """The positions of the ``rsids`` that name an rs identifier dbSNP could hold, and
    each one's number; a cell naming none (empty, `RS16`, a bare `16`) is never asked."""
    asked = [(i, number) for i, rsid in enumerate(rsids)
             if (number := rsid_number(rsid)) is not None]
    rows = np.array([i for i, _ in asked], dtype=np.intp)
    return rows, [number for _, number in asked]


def lift_rsid_check(dbsnp: BuildDbsnp | None) -> LiftRsidCheck | None:
    """A Ragged build's check, from the dbSNP table it names; None where it names none."""
    return None if dbsnp is None else LiftRsidCheck(dbsnp.table)


class SiteRsids(NamedTuple):
    """What a routing that settles sites, not rows, asks the check with: the check, and the
    rsid each lifted site's sources named it by (``""`` where none did)."""

    check: LiftRsidCheck
    rsid_of: Callable[[SourceKey], str]


def log_disagreeing(where: str, n_sites: int) -> None:
    """Say how many lifted sites the check dropped, where any were."""
    if n_sites:
        log.info(
            "%s: %d lifted site(s) carry a source rsid dbSNP places %d bp or more away, or "
            "only on another chromosome: dropped as lift_rsid_disagrees (#543)",
            where, n_sites, LIFT_RSID_DISAGREES_BP,
        )
