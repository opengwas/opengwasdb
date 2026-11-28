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

A site that forms no CPRA leaves the routing, its routing key carrying the Admission
reason Pass 2 counts its rows under, as a lift's drops do (`LiftedAway`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass

import numpy as np

from opengwasdb.readers.orientation import routed_swap
from opengwasdb.store_reader.identity import identity_allele
from opengwasdb.variants.cpra import CpraGenome, SourceSite, settle_sites
from opengwasdb.variants.cpra_bulk import SnvSites, SnvVerdicts, settle_snvs
from opengwasdb.variants.routing.keys import SourceKey, routing_key


@dataclass(frozen=True)
class CpraSettlement:
    """What a 0.4.0 routing settles its sites against.

    ``declares_reference`` says, for a site, whether its source declares its `ref`
    the genome's reference (a GWAS-VCF's REF, FinnGen's `ref`, a harmonised
    GWAS-SSF's `hm_code` 10/11 row): such a site's REF is checked, not chosen."""

    genome: CpraGenome
    declares_reference: Callable[[SourceKey], bool]


@dataclass(frozen=True)
class SettledSites:
    """A placement's sites settled: each formed site's CPRA (``lookup``), the sites Pass 2
    flips (``reoriented``), whether each formed site's effect allele is ALT, and the
    routing key of each site that forms none, with its Admission reason (``unformed``)."""

    lookup: dict[SourceKey, str]
    reoriented: frozenset[SourceKey]
    effect_is_alt: dict[SourceKey, bool]
    unformed: dict[str, str]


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
    `lift_reference_mismatch`, not `ref_mismatch`. The SNVs are settled in bulk
    (`settle_snvs`), every other site one at a time (`settle_sites`); the two agree."""
    settled = SettledSites({}, frozenset(), {}, {})
    snvs = _SnvColumns()
    others: dict[SourceKey, SourceSite] = {}
    for key, alid in lookup.items():
        chrom, pos, a1, a2 = alid.split(":")
        ref_first = _source_ref_is_a1(key) != (key in reoriented)
        ref, alt = (a1, a2) if ref_first else (a2, a1)
        declared = settlement.declares_reference(key)
        if len(a1) == 1 and len(a2) == 1:
            snvs.add(key, chrom, int(pos), alt, ref, declared, key in lifted)
            continue
        others[key] = SourceSite(
            chrom, int(pos), effect=alt, other=ref,
            declared="other" if declared else None, lifted=key in lifted,
        )
    flips = set(snvs.settle(settlement.genome, settled))
    flips.update(_settle_others(others, settlement.genome, settled))
    return SettledSites(settled.lookup, frozenset(flips), settled.effect_is_alt, settled.unformed)


def _settle_others(
    others: Mapping[SourceKey, SourceSite], genome: CpraGenome, into: SettledSites
) -> list[SourceKey]:
    """Settle every site but the SNVs, one at a time, into ``into``; returns the keys
    Pass 2 flips."""
    verdicts = settle_sites(others.values(), genome=genome)
    flips = []
    for key, site in others.items():
        verdict = verdicts[site]
        if verdict.cpra is None or verdict.effect_is_alt is None:
            into.unformed[routing_key(key)] = str(verdict.reason)
            continue
        into.lookup[key] = verdict.cpra
        into.effect_is_alt[key] = verdict.effect_is_alt
        if routed_swap(_reader_flipped(key), verdict.effect_is_alt):
            flips.append(key)
    return flips


class _SnvColumns:
    """The placement's SNVs, gathered as columns for `settle_snvs`."""

    def __init__(self) -> None:
        self.keys: list[SourceKey] = []
        self._chrom: list[str] = []
        self._pos: list[int] = []
        self._effect: list[str] = []
        self._other: list[str] = []
        self._declared: list[bool] = []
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
        self._declared.append(declared)
        self._lifted.append(lifted)

    def settle(self, genome: CpraGenome, into: SettledSites) -> list[SourceKey]:
        """Settle every SNV into ``into``; returns the keys Pass 2 flips."""
        if not self.keys:
            return []
        verdicts = settle_snvs(
            SnvSites(
                np.asarray(self._chrom, dtype=object),
                np.asarray(self._pos, dtype=np.int64),
                np.frombuffer("".join(self._effect).encode("ascii"), dtype=np.uint8),
                np.frombuffer("".join(self._other).encode("ascii"), dtype=np.uint8),
                np.asarray(self._declared, dtype=bool),
                np.asarray(self._lifted, dtype=bool),
            ),
            genome=genome,
        )
        return _collect_snvs(self.keys, self._pos, verdicts, into)


def _collect_snvs(
    keys: list[SourceKey], positions: list[int], verdicts: SnvVerdicts, into: SettledSites
) -> list[SourceKey]:
    """Write the SNVs' verdicts into ``into``; returns the keys Pass 2 flips."""
    ref = verdicts.ref.tobytes().decode("ascii")
    alt = verdicts.alt.tobytes().decode("ascii")
    flips = []
    rows = zip(
        keys, verdicts.label.tolist(), positions, ref, alt,
        verdicts.effect_is_alt.tolist(), verdicts.reason.tolist(), strict=True,
    )
    for key, label, pos, r, a, is_alt, reason in rows:
        if reason is not None:
            into.unformed[routing_key(key)] = reason
            continue
        into.lookup[key] = f"{label}:{pos}:{r}:{a}"
        into.effect_is_alt[key] = is_alt
        if _source_ref_is_a1(key) == is_alt:  # `routed_swap`, for the reader's own flip
            flips.append(key)
    return flips


def _source_ref_is_a1(key: SourceKey) -> bool:
    """Whether ``key``'s `ref` is its source-assembly ALID's A1 (`ref_is_a1`): an
    indel's always, any other pair's when it sorts first. ``key``'s alleles have passed
    the reader's allele check, so `identity_allele` spells them as `alid_alleles` does."""
    ref, alt = identity_allele(key[2]), identity_allele(key[3])
    return len(ref) != len(alt) or ref < alt


def _reader_flipped(key: SourceKey) -> bool:
    """Whether a reader signed ``key``'s rows against their effect allele (its `alt`):
    it signs for the source-assembly A1 (`alid_alleles`, `orient_to_canonical`), which
    is its `ref` exactly when `_source_ref_is_a1`."""
    return _source_ref_is_a1(key)
