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

from opengwasdb.readers.orientation import routed_swap
from opengwasdb.store_reader.identity import identity_allele
from opengwasdb.variants.cpra import CpraGenome, Declared, SourceSite, settle_sites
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
    `lift_reference_mismatch`, not `ref_mismatch`."""
    sites = {
        key: _projected_site(key, alid, key in reoriented, key in lifted, settlement)
        for key, alid in lookup.items()
    }
    verdicts = settle_sites(sites.values(), genome=settlement.genome)
    settled: dict[SourceKey, str] = {}
    effect_is_alt: dict[SourceKey, bool] = {}
    unformed: dict[str, str] = {}
    for key, site in sites.items():
        verdict = verdicts[site]
        if verdict.cpra is None or verdict.effect_is_alt is None:
            unformed[routing_key(key)] = str(verdict.reason)
            continue
        settled[key] = verdict.cpra
        effect_is_alt[key] = verdict.effect_is_alt
    flips = frozenset(
        key for key, is_alt in effect_is_alt.items() if routed_swap(_reader_flipped(key), is_alt)
    )
    return SettledSites(settled, flips, effect_is_alt, unformed)


def _projected_site(
    key: SourceKey, alid: str, swapped: bool, lifted: bool, settlement: CpraSettlement
) -> SourceSite:
    """The site ``key`` as it reads on GRCh38: the ALID's place and alleles, its `ref`
    being the ALID's A1 exactly when the source's `ref` was A1 and the lift kept it so."""
    chrom, pos, a1, a2 = alid.split(":")
    ref_first = _source_ref_is_a1(key) != swapped
    ref, alt = (a1, a2) if ref_first else (a2, a1)
    declared: Declared = "other" if settlement.declares_reference(key) else None
    return SourceSite(chrom, int(pos), effect=alt, other=ref, declared=declared, lifted=lifted)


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
