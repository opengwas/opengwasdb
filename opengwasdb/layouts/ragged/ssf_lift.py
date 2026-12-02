"""Lifting a Ragged SSF build's non-GRCh38 sources onto GRCh38 (#386).

A Ragged SSF Store is one build, GRCh38, and every manifest row declares its
source's build. A source on hg19 is read oriented to its own canonical A1, its
sites are lifted together through `place_sites` (the placement Variant Routing
and the Hybrid fold share), and each row is re-oriented by the same rule if a
reverse-strand chain block made the other allele A1.

The builder does not call `route_variants`. That reads every source twice, and
its first read sees the rows Association Admission would still drop, so the
lift's failure rate and its both-builds drop would judge sites no Store row has.
This build admits each Analysis's rows once, as it reads them, and so places
the sites of the rows it admitted.

What the lift drops, and how each is counted (Admission `Reason`s):

- ``lift_unmapped``: the chain places the site nowhere.
- ``lift_ambiguous``: a Routing Key that a GRCh38 source and a lifted source both
  declare. It is two loci that share a string, as `place_union` treats it, so
  every row of the key is dropped from both builds' Analyses.

Two source sites that lift onto one variant are not dropped here: they are one
Analysis's duplicate rows, which the build's duplicate rule (`collapse_duplicates`)
resolves after the lift, as it does in a Dense or Hybrid build.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from opengwasdb.readers.orientation import swap
from opengwasdb.readers.rows import ReaderBatch
from opengwasdb.variants.cpra import LiftMismatchCarriesAllele
from opengwasdb.variants.routing.cpra import HeldSettlement, SettledRows
from opengwasdb.variants.routing.keys import SourceKey, encode_routing_keys, routing_key
from opengwasdb.variants.routing.lift import (
    LiftDrops,
    LiftedAwayReason,
    away_counts,
    collided_sites,
    cross_assembly_collisions,
    log_cross_assembly_drop,
    place_sites,
)
from opengwasdb.variants.routing.lift import SitePlacement as RoutedPlacement
from opengwasdb.variants.routing.route import target_cpra

log = logging.getLogger(__name__)

#: The one build a Ragged SSF Store holds, as `normalise_build` spells it.
STORE_BUILD = "hg38"


@dataclass(frozen=True)
class LiftOptions:
    """How a build lifts: the chain, and the most sites the chain may fail to place."""

    chain_file: Path | None = None
    failure_threshold: float = 0.01


def require_liftable(declared: Sequence[tuple[str, str]], chain_file: Path | None) -> None:
    """Refuse, before any source is read, a lift the build cannot perform.

    ``declared`` is each Analysis's ``(analysis_id, normalised build)``. A source
    on another build needs a chain that exists: with none, pyliftover would
    fetch UCSC's, and a build must name the chain it lifted by.
    """
    for analysis_id, build in declared:
        if build == STORE_BUILD:
            continue
        if chain_file is None:
            raise ValueError(
                f"analysis {analysis_id!r} declares source_genome_build {build}; "
                f"build-ragged-ssf lifts it to GRCh38 and needs --chain-file"
            )
        if not Path(chain_file).is_file():
            raise FileNotFoundError(
                f"analysis {analysis_id!r} declares source_genome_build {build}: "
                f"liftover chain file not found: {chain_file}"
            )


@dataclass(frozen=True)
class SitePlacement:
    """Where a build's lifted sites land, and what the lift could not place.

    ``alid`` and ``reoriented`` are `place_sites`'. ``ambiguous`` holds the
    Routing Keys both a GRCh38 and a lifted source declare. ``n_unmapped`` is
    the number of lifted sites the chain placed nowhere, ``away`` the sites it placed
    where no Store row can be, each with its Admission reason (`split_lifted`: an
    alt, random or unplaced contig, #376, or where GRCh38 has no sequence, #410), and ``collisions``
    the sites dropped because another source locus reached their ALID (#325), by
    both identities and the routing keys of their rows.
    """

    alid: dict[SourceKey, str]
    reoriented: set[SourceKey]
    ambiguous: frozenset[str]
    n_unmapped: int
    away: Mapping[SourceKey, LiftedAwayReason] = field(default_factory=dict)
    collisions: LiftDrops = LiftDrops()
    #: On a CPRA build, each lifted site its span projection dropped, with its Admission
    #: reason (`SpanDrop`, #517): not Lifted Away, so not in ``away`` nor its counts.
    span_drops: Mapping[SourceKey, str] = field(default_factory=dict)

    def provenance(self, chain_file: Path | None) -> dict[str, object]:
        """The `provenance.lift` block, as `build-ragged-besd` records its lift.

        A lift here is never checked against a reference, so `reference` is
        ``null`` and its counts are too: an unchecked lift does not read as a
        checked one. ``n_lifted`` counts the sites the chain mapped: those it placed
        (the ambiguous and collided ones among them), ``n_off_primary`` on an alt,
        random or unplaced contig and ``n_outside_sequence`` where GRCh38 has no
        sequence, which add up to it; ``n_unmapped`` is the sites it placed nowhere.
        """
        return {
            "source_build": "hg19",
            "chain_file": str(chain_file) if chain_file is not None else None,
            "n_lifted": len(self.alid) + len(self.away) + len(self.collisions.sources),
            "n_unmapped": self.n_unmapped,
            **away_counts(self.away),
            "n_ambiguous": len(self.ambiguous),
            "reference": None,
            "n_alleles_verified": None,
            "n_reference_other_variant": None,
            "n_reference_absent": None,
        }


def _lifted_rsids(
    held: Sequence[tuple[bool, Sequence[ReaderBatch]]],
    collisions: Mapping[str, tuple[SourceKey, ...]],
) -> dict[SourceKey, str]:
    """The first rsid a lifted source named each collided site, for the record."""
    wanted = collided_sites(collisions)
    names: dict[SourceKey, str] = {}
    for lifted, batches in held if wanted else ():
        for batch in batches if lifted else ():
            for site, rsid in zip(source_sites(batch), batch.rsid.tolist(), strict=True):
                if site in wanted and rsid:
                    names.setdefault(site, rsid)
    return names


def _lifted_sites(held: Sequence[tuple[bool, Sequence[ReaderBatch]]]) -> set[SourceKey]:
    """The source key of every row of every lifted Analysis."""
    return {
        site
        for lifted, batches in held if lifted
        for batch in batches
        for site in source_sites(batch)
    }


def place_held_sources(
    held: Sequence[tuple[bool, Sequence[ReaderBatch]]],
    options: LiftOptions,
    cpra: CpraTargets | None = None,
) -> SitePlacement:
    """Place every lifted source's sites, and find the keys both builds declare.

    ``held`` is each Analysis's ``(lifted, admitted batches)`` in Manifest Row
    order. Raises `LiftoverFailureError` when the chain fails more of the lifted
    sites than ``options.failure_threshold`` allows. ``cpra``, on a 0.4.0 build
    (#517), lifts an indel by its span against its genome, and names each lift
    collision by the CPRA its placement forms (`CpraTargets`).
    """
    sites = _lifted_sites(held)
    placement = place_sites(
        {"hg19": sites}, chain_file=options.chain_file,
        failure_threshold=options.failure_threshold,
        sequence=None if cpra is None else cpra.settlement.genome,
    )
    ambiguous = _both_builds_declare(
        [batches for lifted, batches in held if not lifted],
        placement.alid.keys() | placement.away.keys() | collided_sites(placement.collisions),
    )
    log_cross_assembly_drop(len(ambiguous))
    names = _lifted_rsids(held, placement.collisions)
    collisions = LiftDrops.of(
        placement.collisions if cpra is None else cpra.targets(placement, held),
        lambda site: names.get(site, ""),
    )
    away, span_drops = _away_and_span_drops(placement.away, spans=cpra is not None)
    return SitePlacement(
        placement.alid,
        placement.reoriented,
        frozenset(ambiguous),
        len(sites) - len(placement.alid) - len(placement.away) - len(collisions.sources),
        away,
        collisions,
        span_drops,
    )


def _away_and_span_drops(
    away: Mapping[SourceKey, str], *, spans: bool
) -> tuple[dict[SourceKey, LiftedAwayReason], dict[SourceKey, str]]:
    """A lift's drops split into the Lifted Away sites and, on a CPRA build (``spans``),
    those its span projection dropped (`SpanDrop`). A lift without a sequence drops only
    Lifted Away sites: a reason of any other kind is refused here, never miscounted."""
    lifted_away = {reason.value for reason in LiftedAwayReason}
    kept = {key: LiftedAwayReason(r) for key, r in away.items() if r in lifted_away or not spans}
    return kept, {key: r for key, r in away.items() if r not in lifted_away and spans}


@dataclass(frozen=True)
class CpraTargets:
    """What a 0.4.0 Ragged lift settles its collisions against: the build's settlement,
    each Analysis's reader's declaration of every row, parallel to the held sources
    (`interface.reader_declaration`; None where its rows say their own, #517), and the
    Analyses themselves, which a refusal of a collided site names (#540)."""

    settlement: HeldSettlement
    every_row: Sequence[bool | None]
    analyses: Sequence[str]

    def targets(
        self, placement: RoutedPlacement, held: Sequence[tuple[bool, Sequence[ReaderBatch]]]
    ) -> dict[str, tuple[SourceKey, ...]]:
        """``placement``'s lift collisions keyed by the CPRA their placement forms, or
        `NO_TARGET_CPRA` where it forms none (spec §21.5), each collided site settled under
        the declarations its rows were read under (`HeldSettlement`)."""
        rows = self._collided_rows(collided_sites(placement.collisions), held)
        sites = [site for site, _ in rows]
        formed = _formed(sites, self._settled(placement, rows).cpra)
        out: dict[str, tuple[SourceKey, ...]] = {}
        for alid, group in placement.collisions.items():
            target = target_cpra(alid, group, formed)
            out[target] = (*out.get(target, ()), *group)
        return out

    def _settled(
        self, placement: RoutedPlacement, rows: Mapping[tuple[SourceKey, bool], int]
    ) -> SettledRows:
        """The collided ``rows`` settled; a lifted mismatch GRCh38 carries an allele of is
        refused, naming the first Analysis that read the site (#540)."""
        at = _collided_alids(placement)
        sites = [site for site, _ in rows]
        try:
            return self.settlement.rows(
                sites, [at[site] for site in sites], [declared for _, declared in rows],
                lifted=sites, reoriented=placement.collided_reoriented,
            )
        except LiftMismatchCarriesAllele as exc:
            raise exc.by_analysis(self.analyses, _first_reader(rows, exc.sites)) from exc

    def _collided_rows(
        self, wanted: AbstractSet[SourceKey], held: Sequence[tuple[bool, Sequence[ReaderBatch]]]
    ) -> dict[tuple[SourceKey, bool], int]:
        """Each collided site under each declaration a lifted source's rows read it, with
        the index of the first Analysis that read it so."""
        rows: dict[tuple[SourceKey, bool], int] = {}
        for index, ((lifted, batches), every_row) in enumerate(
            zip(held, self.every_row, strict=True)
        ):
            for batch in batches if lifted else ():
                said = batch.declarations(every_row, "a lifted source's reader").tolist()
                for pair in zip(source_sites(batch), said, strict=True):
                    if pair[0] in wanted:
                        rows.setdefault(pair, index)
        return rows


def _collided_alids(placement: RoutedPlacement) -> dict[SourceKey, str]:
    """Each collided site's ALID."""
    return {site: alid for alid, group in placement.collisions.items() for site in group}


def _first_reader(
    rows: Mapping[tuple[SourceKey, bool], int], sites: Sequence[object]
) -> int | None:
    """The index of the first Analysis that read the first of ``sites``, if any did."""
    first = sites[0] if sites else None
    return next((index for (site, _), index in rows.items() if site == first), None)


def _formed(sites: Sequence[SourceKey], cpras: Sequence[str | None]) -> dict[SourceKey, str]:
    """Each site that forms a CPRA, with it."""
    return {site: cpra for site, cpra in zip(sites, cpras, strict=True) if cpra is not None}


def source_sites(batch: ReaderBatch) -> list[SourceKey]:
    """The source key of each row of ``batch``: its site as the batch's one parser reads
    it (`ReaderBatch.sites`, #410) and its alleles as the source spells them."""
    chromosomes, positions = batch.sites()
    return list(
        zip(chromosomes.tolist(), positions.tolist(), batch.ref.tolist(), batch.alt.tolist(),
            strict=True)
    )


def _both_builds_declare(
    grch38: Sequence[Sequence[ReaderBatch]], lifted: AbstractSet[SourceKey]
) -> set[str]:
    """The Routing Keys a GRCh38 source declares that a placed lifted site spells too.

    `cross_assembly_collisions` is the rule; only the GRCh38 rows whose key a
    lifted site spells are formed into sites for it, so a build holds the lifted
    group's keys and never the GRCh38 group's.
    """
    if not lifted:
        return set()
    wanted = np.array(sorted({routing_key(site) for site in lifted}), dtype="S")
    shared: set[SourceKey] = set()
    for batches in grch38:
        for batch in batches:
            shared.update(_sites_spelling(batch, wanted))
    return cross_assembly_collisions(shared, lifted)


def _sites_spelling(batch: ReaderBatch, wanted: np.ndarray) -> list[SourceKey]:
    """The sites of ``batch`` whose Routing Key is one of ``wanted``."""
    sites = source_sites(batch)
    keys = encode_routing_keys(
        [s[0] for s in sites], [s[1] for s in sites], [s[2] for s in sites], [s[3] for s in sites]
    )
    return [sites[i] for i in np.flatnonzero(np.isin(keys, wanted)).tolist()]


@dataclass(frozen=True)
class PlacedBatch:
    """One batch after the lift: the rows it keeps, and the rows it dropped.

    ``batch`` holds the kept rows, their ALIDs on GRCh38 and their statistics
    on its A1. ``source_alid`` is each kept row's ALID as its own source spelt
    it, which the rsid harvest compares by. ``unmapped``, ``ambiguous`` and
    ``collided`` name the dropped rows by the source key Admission logs, and so does
    ``away``, by the Admission reason each was dropped under (`split_lifted`).
    """

    batch: ReaderBatch
    source_alid: np.ndarray
    unmapped: list[str]
    ambiguous: list[str]
    away: dict[str, list[str]] = field(default_factory=dict)
    collided: list[str] = field(default_factory=list)


def place_batch(batch: ReaderBatch, lifted: bool, placement: SitePlacement) -> PlacedBatch:
    """``batch`` on GRCh38: a lifted source's rows moved and re-oriented, every
    row of an ambiguous Routing Key dropped, and a GRCh38 source's rows otherwise
    untouched."""
    if not lifted and not placement.ambiguous:
        return PlacedBatch(batch, batch.alid, [], [], {}, [])
    sites = source_sites(batch)
    ambiguous, collided = _dropped_rows(sites, lifted, placement)
    moved = (
        _moves(sites, {*ambiguous, *collided}, placement) if lifted else _Moves({}, [], {})
    )
    moves, unmapped, away = moved.moves, moved.unmapped, moved.away
    alid = batch.alid.copy()
    swapped = np.zeros(len(sites), dtype=bool)
    for i, (moved_alid, reoriented) in moves.items():
        alid[i], swapped[i] = moved_alid, reoriented
    keep = np.ones(len(sites), dtype=bool)
    keep[ambiguous + collided + unmapped + [i for rows in away.values() for i in rows]] = False
    z, eaf = swap(swapped, batch.z, batch.eaf)
    placed = replace(
        batch,
        alid=alid,
        flipped=batch.flipped ^ swapped,
        z=z,
        eaf=eaf,
    ).take(keep)
    return PlacedBatch(
        placed, batch.alid[keep], batch.keys_at(np.array(unmapped, dtype=np.int64)),
        batch.keys_at(np.array(ambiguous, dtype=np.int64)),
        {
            reason: list(batch.keys_at(np.array(rows, dtype=np.int64)))
            for reason, rows in away.items()
        },
        batch.keys_at(np.array(collided, dtype=np.int64)),
    )


def _dropped_rows(
    sites: list[SourceKey], lifted: bool, placement: SitePlacement
) -> tuple[list[int], list[int]]:
    """The rows whose Routing Key both builds declare, and (of a lifted source)
    those of a site a lift collision dropped (#325)."""
    held = placement.collisions.keys
    collided = [i for i, site in enumerate(sites) if lifted and routing_key(site) in held]
    taken = set(collided)
    ambiguous = [
        i
        for i, site in enumerate(sites)
        if i not in taken and routing_key(site) in placement.ambiguous
    ]
    return ambiguous, collided


class _Moves(NamedTuple):
    """`_moves`' result: each moved row's ALID and orientation, the rows the chain
    placed nowhere, and those it placed where no Store row can be, by reason."""

    moves: dict[int, tuple[str, bool]]
    unmapped: list[int]
    away: dict[str, list[int]]


def _moves(
    sites: list[SourceKey], skip: set[int], placement: SitePlacement
) -> _Moves:
    """Each lifted row's ALID on GRCh38 and whether the lift re-oriented it, the
    rows the chain placed nowhere, and those it placed where no Store row can be,
    by reason. A row in ``skip`` is dropped already."""
    moves: dict[int, tuple[str, bool]] = {}
    unmapped: list[int] = []
    away: dict[str, list[int]] = {}
    for i, site in enumerate(sites):
        if i in skip:
            continue
        moved = placement.alid.get(site)
        reason = (
            placement.away.get(site) or placement.span_drops.get(site) if moved is None else None
        )
        if reason is not None:
            away.setdefault(reason, []).append(i)
        elif moved is None:
            unmapped.append(i)
        else:
            moves[i] = (moved, site in placement.reoriented)
    return _Moves(moves, unmapped, away)
