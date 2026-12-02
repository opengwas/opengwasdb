"""A Ragged build's admitted rows on CPRAs, signed for ALT (#517, spec §4.0, §5).

A Ragged build reads no Pass 1 union: it admits each Analysis's rows as it reads them
(and lifts the sites of the rows it admitted, `ssf_lift`), so its sites are settled on
those rows (spec §4.0: "a Ragged build's admitted rows"), through the core's owner,
each distinct row once (`HeldSettlement`). A row whose site forms no CPRA under its own
declaration is dropped by its Analysis's gate under its `admission/17` reason; every
other row is re-keyed by its CPRA and its z and EAF signed for ALT. Each kept row's
`source_cpra` is its own CPRA, or for a lifted row its locus as its source spelt it,
the allele whose projection is REF first (`route.source_locus`).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from opengwasdb import admission
from opengwasdb.readers.orientation import swap
from opengwasdb.readers.rows import ReaderBatch
from opengwasdb.variants.cpra import LiftMismatchCarriesAllele
from opengwasdb.variants.normalise import CanonicalVariant
from opengwasdb.variants.routing.cpra import HeldSettlement, SettledRows
from opengwasdb.variants.routing.keys import SourceKey, split_raw_site_key
from opengwasdb.variants.routing.lift_rsid import LiftRsidCheck
from opengwasdb.variants.routing.route import source_locus


@dataclass(frozen=True)
class CpraRows:
    """One batch's rows that form a CPRA: ``batch`` keyed by CPRA (its ``alid`` column)
    and signed for ALT, and each row's `source_cpra`."""

    batch: ReaderBatch
    source_cpra: np.ndarray
    #: Which of the batch's rows were kept, parallel to its sites.
    formed: np.ndarray


@dataclass(frozen=True)
class HeldRows:
    """How a batch's rows reached GRCh38: ``sites``, each row's source site, ``lifted``,
    whether its Analysis was lifted, and ``reoriented``, the sites whose lift swapped
    their A1 (whose rows the lift has re-signed already, `ssf_lift.place_batch`)."""

    sites: Sequence[SourceKey]
    lifted: bool = False
    reoriented: Collection[SourceKey] = frozenset()


def on_cpras(
    batch: ReaderBatch,
    held: HeldRows,
    settled: SettledRows,
    gate: admission.Gate,
) -> CpraRows:
    """``batch``'s rows that form a CPRA, re-keyed and signed for ALT; each other row is
    dropped by ``gate`` under its reason, and each lifted SNV row whose REF was taken from
    GRCh38 is counted `lift_reference_changed` (#540). ``settled`` is the batch's rows
    settled (`settle_batches`), a lifted row whose own rsid dbSNP places far from its CPRA
    already dropped as `lift_rsid_disagrees` (#543)."""
    formed = np.array([cpra is not None for cpra in settled.cpra], dtype=bool)
    _drop_unformed(batch, settled.reason, formed, gate)
    gate.reference_changed(settled.count_reference_changed())
    # The settlement's flip signs a row the reader signed for its source A1; a lifted
    # row's re-orientation is already applied, and is part of that flip (`routed_swap`).
    lift_swapped = np.array([site in held.reoriented for site in held.sites], dtype=bool)
    z, eaf = swap(settled.flip ^ lift_swapped, batch.z, batch.eaf)
    source = [
        cpra if not held.lifted or cpra is None
        else source_locus(site, effect_is_alt=bool(is_alt))
        for site, cpra, is_alt in zip(
            held.sites, settled.cpra, settled.effect_is_alt, strict=True
        )
    ]
    keyed = replace(batch, alid=np.array(settled.cpra, dtype=object), z=z, eaf=eaf)
    return CpraRows(keyed.take(formed), np.array(source, dtype=object)[formed], formed)


def settle_batches(
    batches: Sequence[ReaderBatch],
    held: Sequence[HeldRows],
    declared: Sequence[np.ndarray],
    settlement: HeldSettlement,
    analysis_id: str,
) -> list[SettledRows]:
    """One Analysis's ``batches`` settled (`HeldSettlement.rows`), ``declared`` each
    batch's rows' own declarations (`ReaderBatch.declarations`): each lifted row whose own
    rsid dbSNP places far from its CPRA dropped as `lift_rsid_disagrees`, where the build
    names a dbSNP table (#543). The Analysis's lifted rows are judged together, so one
    pass of the table, which is keyed by CPRA, answers all of them."""
    settled = [
        _settle(batch, how, said, settlement, analysis_id)
        for batch, how, said in zip(batches, held, declared, strict=True)
    ]
    check = settlement.lift_rsids
    return settled if check is None else _dropping_far(batches, held, settled, check)


def _dropping_far(
    batches: Sequence[ReaderBatch],
    held: Sequence[HeldRows],
    settled: list[SettledRows],
    check: LiftRsidCheck,
) -> list[SettledRows]:
    """``settled``, each formed lifted row whose own rsid ``check`` finds far dropped
    (`SettledRows.dropping_far`), every batch's rows judged in one call."""
    judged = _lifted_formed(held, settled)
    if not judged:
        return settled
    far = check.disagreeing(
        [str(settled[k].cpra[i]) for k, i in judged],
        [str(batches[k].rsid[i]) for k, i in judged],
    )
    marks = [np.zeros(len(rows.cpra), dtype=bool) for rows in settled]
    for (k, i), is_far in zip(judged, far.tolist(), strict=True):
        marks[k][i] = is_far
    return [rows.dropping_far(mark) for rows, mark in zip(settled, marks, strict=True)]


def _lifted_formed(
    held: Sequence[HeldRows], settled: Sequence[SettledRows]
) -> list[tuple[int, int]]:
    """``(batch, row)`` of each row of a lifted batch that formed a CPRA."""
    return [
        (k, i) for k, (how, rows) in enumerate(zip(held, settled, strict=True)) if how.lifted
        for i, cpra in enumerate(rows.cpra) if cpra is not None
    ]


def _settle(
    batch: ReaderBatch, held: HeldRows, declared: np.ndarray, settlement: HeldSettlement,
    analysis_id: str,
) -> SettledRows:
    """``batch``'s rows settled (`HeldSettlement.rows`); a refusal names the Analysis."""
    try:
        return settlement.rows(
            held.sites, batch.alid.tolist(), declared.tolist(),
            lifted=held.sites if held.lifted else (), reoriented=held.reoriented,
        )
    except LiftMismatchCarriesAllele as exc:
        raise exc.naming(f"Analysis {analysis_id!r}") from exc


def _kept_sites(sites: Sequence[SourceKey], rows: CpraRows) -> list[SourceKey]:
    return [site for site, kept in zip(sites, rows.formed.tolist(), strict=True) if kept]


def _drop_unformed(
    batch: ReaderBatch,
    reasons: Sequence[object],
    formed: np.ndarray,
    gate: admission.Gate,
) -> None:
    """Drop each row that forms no CPRA under its own reason, named as ``batch`` names a
    dropped row (`ReaderBatch.keys_at`)."""
    by_reason: dict[admission.Reason, list[int]] = {}
    for row in np.flatnonzero(~formed).tolist():
        by_reason.setdefault(admission.Reason(str(reasons[row])), []).append(row)
    for reason, rows in by_reason.items():
        gate.unplaced(reason, batch.keys_at(np.array(rows, dtype=np.int64)))


@dataclass
class CpraHarvest:
    """The CPRAs a 0.4.0 Ragged build's kept rows reach, and each one's `source_cpra`
    (spec §4.0): its own where any source observed it on GRCh38, else the first lifted
    placement in ``(rank, site)`` order, the rank the Analysis's place in the manifest.
    A 0.4.0 release names no source's rsid (#524): `names` gives none."""

    alid_variant: dict[str, CanonicalVariant] = field(default_factory=dict)
    _first: dict[str, tuple[int, int, SourceKey, str]] = field(default_factory=dict)

    def add(self, rows: CpraRows, held: HeldRows, rank: int) -> None:
        """Register ``rows``, the kept rows of the Analysis at ``rank``."""
        kept = rows.batch
        sites = _kept_sites(held.sites, rows)
        for cpra, source, site in zip(
            kept.alid.tolist(), rows.source_cpra.tolist(), sites, strict=True
        ):
            if cpra not in self.alid_variant:
                self.alid_variant[cpra] = CanonicalVariant(*split_raw_site_key(cpra))
            ranked = (int(held.lifted), rank if held.lifted else 0, site, source)
            held_first = self._first.get(cpra)
            if held_first is None or ranked[:3] < held_first[:3]:
                self._first[cpra] = ranked

    @property
    def origin(self) -> dict[str, str | None]:
        """Each CPRA's `source_cpra`."""
        return {cpra: first[3] for cpra, first in self._first.items()}

    def names(self) -> dict[str, str]:
        """No rsid: a 0.4.0 release's are dbSNP's (#524)."""
        return {}
