"""The Clumps of a Store Release's 5e-8 tier, and `n_loci_5e8` (ADR 0106, spec §18.1, #418).

One step writes them: `clump_store`, which the CLI's `opengwasdb clump` calls. It clumps each
Analysis's observed rows of the 5e-8 Top-Hit tier against the LD Store its Assigned Ancestry
maps to, through `opengwasdb.ld` (`LDStore.clump`, plink2's greedy), and writes, in place:

1. per component holding the tier, `top_hits/p_5e_08/clumps/default/` with `lead` and `r`, one
   entry per tier row, and the `clumps` attribute (§18.1);
2. `n_loci_5e8` and `n_unclumped_5e8` in the release's `analyses.tsv`, and `overview.html`;
3. the manifest's `clumps` entry, last, in each manifest of a Hybrid (§2).

The mapping from Assigned Ancestry to LD Store is an input: the engine has no default LD Store
(ADR 0106 §2). A store has one sample axis and one n, so each haploid chromosome sits in a store
of its own (`HaploidChromosome`; ADR 0109, decisions 5 and 14), which an ancestry may also map
to: a **Y Store**, the males-only LD Store or Genotype Store its Analyses' chromosome Y rows are
clumped against, and an **MT Store**, the LD Store or Genotype Store of MT's own keep (either
sex) its MT rows are clumped against. A Genotype Store of format 0.3.0 reads each chromosome
from its own sample mask, with its own n and t_far, so given as an ancestry's LD Store it is
also its Y and MT Store (`held_haploid`; #538, ADR 0113). A Y or MT row goes to that store
alone: without one, it is marked absent, never given to the ancestry's LD Store. Each mapped store
answers at r2 = its own t_far and kb = 8,000; one that refuses that, or whose reference
assembly is not the release's, fails the step before anything is written, as does a release of
any format but 0.3.0, one with no 5e-8 tier, and a Reference-Completed one whose tier has no
`imputed` array (§18.1, *Refusals*).

An Unassigned Analysis (a blank `assigned_ancestry`) is not clumped, unless the step is given
an ancestry to clump Unassigned Analyses as (`unassigned_as`, the CLI's
`--unassigned-ancestry`; owner, 7 Dec 2026). That is an input like the mapping, never a
default the engine holds, and the group's attribute records it, so a reader repeats the
step's lookup: an Analysis's `assigned_ancestry`, or `unassigned_as` where that is blank.
`analyses.tsv` keeps the blank: no ancestry was assigned.

`compute_clumps` is the compute path without the writes and without the format refusal, so the
same code measures a published 0.2 Store (#418's parity run). `read_clumps` reads what was
written, through the Store Reader (`TopHitTier.clumps`), for the validation rules
(`opengwasdb.validation.rules.clumps`) and the tests; #419's query builds on the same read.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, TypeVar, cast

import numpy as np
from ogquery.format import CpraNormalFormMismatch
from ogquery.ld.format import InputError, Refusal, require_ld_joinable
from ogquery.ld.genotypes.layout import ChromosomeSamples, chromosome_samples
from ogquery.ld.query.kind import open_kind
from ogquery.ld.query.ldstore import LDStore
from ogquery.ld.query.ldstore import open as open_ld_store
from ogquery.opening import GenotypeExtraMissing

from opengwasdb.ld.format import Ploidy, REncoding, provenance_sha256
from opengwasdb.model.analyses import N_LOCI_5E8, N_UNCLUMPED_5E8, write_analysis_columns
from opengwasdb.overview import write_overview_html
from opengwasdb.store.arrays import (
    create_array,
    create_group,
    imputed_flags,
    open_group_for_write,
    refuse_under_consolidated_metadata,
)
from opengwasdb.store.open import (
    COLLISION_RECORD_FORMAT_VERSION,
    OpenGWASDBStore,
    check_release_format_stamp,
    open_store,
    staged_named_group,
)
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import (
    ALID_SIDECAR_FORMAT_VERSION,
    CPRA_FORMAT_VERSION,
    UnsupportedFormatVersion,
)
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.release import StoreRelease
from opengwasdb.store_reader.top_hits import (
    CLUMPS_ARRAYS,
    CLUMPS_ATTRIBUTE,
    CLUMPS_CONFIGURATION,
    CLUMPS_GROUP,
    TOP_HIT_GROUP,
    TierClumps,
    TierRows,
    TopHitTier,
    analysis_hit_counts,
    threshold_key,
)
from opengwasdb.top_hits import TOP_HIT_CHUNK_SIZE, recomputed_abs_z_and_p
from opengwasdb.variants.ploidy import OWN_STORE
from opengwasdb.variants.sorted_spelling import SortedLookup, sorted_lookup
from opengwasdb.version import installed_version

if TYPE_CHECKING:
    from ogquery.format import CpraNormalForm

log = logging.getLogger(__name__)

#: A haploid chromosome's store as `_haploid_stores` groups it: opened, or its location.
_Store = TypeVar("_Store")

#: The tier clumped, and its group's name (§18.1).
THRESHOLD: Final = 5e-8
TIER: Final = threshold_key(THRESHOLD)
#: The one stored Clumping Configuration's window: kb, and W in bp (ADR 0106 §2). 8,000 kb
#: since the owner's ruling of 7 Dec 2026: the Pan-UKB EUR LD Store's Far Pairs reach
#: 8,032,456 bp, and it refuses 10,000 (opengwas/opengwasdb#566).
KB: Final = 8_000
WINDOW_BP: Final = KB * 1_000
#: Every window the step has written, oldest first: a release records its own, and is
#: judged and re-clumped at it. 10,000 kb before opengwas/opengwasdb#566.
WRITTEN_KB: Final = (10_000, KB)
#: The formats a release carrying Clumps may be (ADR 0106 §10, ADR 0112 §9).
CLUMPS_FORMAT_VERSIONS: Final = (
    ALID_SIDECAR_FORMAT_VERSION,
    COLLISION_RECORD_FORMAT_VERSION,
    CPRA_FORMAT_VERSION,
)

#: The markers a negative `lead` holds (§18.1), decided in this order of precedence.
NOT_CLUMPED: Final = -4
IMPUTED: Final = -2
AMBIGUOUS: Final = -3
ABSENT: Final = -1
MARKERS: Final = {"absent": ABSENT, "imputed": IMPUTED, "ambiguous": AMBIGUOUS,
                  "not_clumped": NOT_CLUMPED}
#: The `r` of a row whose `lead` is negative: the LD Store's reserved code (ADR 0090).
NO_R: Final = REncoding.reserved_code

#: The `clumps` attribute's values that are the one stored Clumping Configuration (§18.1), the
#: same on every release: what the step writes and `clumps.structure` holds it to.
CONFIGURATION_ATTRIBUTE: Final = {
    "configuration": CLUMPS_CONFIGURATION,
    "threshold": THRESHOLD,
    "score": "abs(z)",
    "ties": "store_variant_index",
    "kb": KB,
    "join": "r2_gt_distance_lt",
    "markers": MARKERS,
}

#: The manifest's `clumps` entry (§2).
MANIFEST_KEY: Final = "clumps"
MANIFEST_ENTRY: Final = {"tier": TIER, "configuration": CLUMPS_CONFIGURATION}

#: An Analysis's rows are not clumped for one of these reasons (§18.1, `not_clumped`).
NO_ASSIGNED_ANCESTRY: Final = "no_assigned_ancestry"
NO_LD_STORE: Final = "no_ld_store"
#: The attribute's key for the ancestry Unassigned Analyses were clumped as, null where they
#: were not clumped (§18.1). Written always; a group written before it reads as null.
UNASSIGNED_AS: Final = "unassigned_as"


class ClumpRefusal(ValueError):
    """The step refuses a Store or an LD Store, naming it and why; nothing is written."""


# ── the Store's side: its tiers ──────────────────────────────────────────────


@dataclass(frozen=True)
class TierComponent:
    """One component's 5e-8 tier, as the step reads it.

    `label` names the component as validation does (`data.zarr`, or `dense/data.zarr` for a
    Hybrid's Dense Component). `offsets` addresses each Analysis's rows; `shared` is each row's
    shared Store Variant Index, a Dense Component's panel row mapped through
    `dense_to_shared.npy` (ADR 0106 §5). `overflow` is a Hybrid's Ragged Overflow, which is
    observed by construction and carries no `imputed`. `imputed` is each row's imputed flag:
    False throughout an Observed-Only tier and an Overflow's, and refused missing elsewhere
    (`tier_components`).
    """

    label: str
    release: StoreRelease
    tier: TopHitTier
    rows: TierRows
    offsets: np.ndarray
    shared: np.ndarray
    overflow: bool
    imputed: np.ndarray

    @property
    def tier_path(self) -> Path:
        return self.release.data_path / TOP_HIT_GROUP / TIER

    @property
    def n_rows(self) -> int:
        return int(len(self.rows.z))


def component_releases(release: StoreRelease) -> list[tuple[str, StoreRelease]]:
    """The releases a Store Release's Clumps live in, in clump-slice order, with the label
    validation gives each component: a Hybrid's Dense Component, then the Hybrid's root, which
    holds the Ragged Overflow; every other layout's one release."""
    if release.manifest.primary_layout is PrimaryStorageLayout.HYBRID:
        return [("dense/data.zarr", release.dense_component()), ("data.zarr", release)]
    return [("data.zarr", release)]


def tier_components(release: StoreRelease, n_analyses: int) -> list[TierComponent]:
    """The release's 5e-8 tiers, in clump-slice order. Refused, naming the component (§18.1,
    *Refusals*): a component without the tier, and a Reference-Completed one whose tier has no
    `imputed` array, which is what says which of its rows are observed. Every path that clumps
    or judges Clumps reads the tiers here, so none reads such a tier as all observed."""
    completed = release.manifest.completion_state is CompletionState.REFERENCE_COMPLETED
    to_shared = None
    if release.manifest.primary_layout is PrimaryStorageLayout.HYBRID:
        to_shared = np.load(dense_to_shared_path(release.path)).astype(np.int64)
    components = []
    for label, each in component_releases(release):
        overflow = to_shared is not None and each is release
        component = _tier_component(each, label, n_analyses,
                                    None if each is release else to_shared, overflow=overflow)
        if completed and not overflow and component.rows.imputed is None:
            raise ClumpRefusal(
                f"{component.tier_path} is the 5e-8 tier of a Reference-Completed release and "
                "carries no `imputed` array, so its observed rows cannot be told from its "
                "imputed ones (§18.1); rebuild its Top-Hit Index"
            )
        components.append(component)
    return components


def _tier_component(
    release: StoreRelease, label: str, n_analyses: int, to_shared: np.ndarray | None,
    *, overflow: bool,
) -> TierComponent:
    root = release.arrays()
    tier = release.top_hit_tiers(root).tier(THRESHOLD)
    if tier is None:
        raise ClumpRefusal(
            f"{release.path} has no 5e-8 Top-Hit tier ({TOP_HIT_GROUP}/{TIER}) to clump "
            "(spec §18.1); build its Top-Hit Index first"
        )
    rows = tier.read(None)
    counts = np.asarray(analysis_hit_counts(root, THRESHOLD, n_analyses), dtype=np.int64)
    if len(counts) != n_analyses:
        raise ClumpRefusal(
            f"{release.path}: its 5e-8 tier addresses {len(counts)} Analyses, and "
            f"analyses.tsv holds {n_analyses}"
        )
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    vi = np.asarray(rows.variant_index, dtype=np.int64)
    shared = vi if to_shared is None else to_shared[vi]
    # The tier's stored mask, `imputed` flags or 0.4.0 `r2_pred` codes, as flags (never the
    # raw codes cast to bool: 255 means observed).
    imputed = (np.zeros(len(vi), dtype=bool) if rows.imputed is None
               else imputed_flags(tier.mask_name or "imputed", rows.imputed).astype(bool))
    return TierComponent(label, release, tier, rows, offsets, shared, overflow, imputed)


def refuse_format(release: StoreRelease) -> None:
    """Check the release and its Hybrid Dense Component against the Clumps format contract
    (§18.1, ADR 0106 §10). The 0.3.1 Hybrid must carry a collision record (ADR 0112 §9)."""
    for _label, each in component_releases(release):
        version = each.manifest.format_version
        if version not in CLUMPS_FORMAT_VERSIONS:
            raise ClumpRefusal(
                f"{each.path} is format_version {version}; the Clumps are a component of "
                f"format {', '.join(CLUMPS_FORMAT_VERSIONS)} alone (ADR 0106 §10). Rebuild "
                "the Store at 0.4.0, then clump it"
            )
        if version == COLLISION_RECORD_FORMAT_VERSION:
            try:
                check_release_format_stamp(each, source=f"release {each.path}")
            except UnsupportedFormatVersion as exc:
                raise ClumpRefusal(str(exc)) from exc


# ── the LD Stores ────────────────────────────────────────────────────────────


@dataclass
class MappedLDStore:
    """One Assigned Ancestry's LD Store, opened, and what the step records of it (§18.1)."""

    ancestry: str
    location: str
    store: LDStore
    encoding: REncoding
    identity: dict[str, Any]
    #: False for a haploid chromosome's view of its ancestry's own LD Store (`held_haploid`,
    #: #538): the same opened store, which its owner closes, never the view.
    owns_store: bool = True
    #: True for a Y or MT Store coding r at another scale than its ancestry's LD Store: its r
    #: is coded at that LD Store's scale (`encoding`), rounded away from zero, so an Analysis's
    #: codes share one scale and a member's coded r² never falls under the threshold it
    #: passed (`_at_ld_store_scale`, stores#601).
    rounds_away: bool = False

    @property
    def r2(self) -> float:
        return float(self.identity["r2"])


class _HasForm(Protocol):
    @property
    def cpra_normal_form(self) -> CpraNormalForm: ...
    @property
    def release_id(self) -> str: ...


def require_joinable_store(release: _HasForm, mapped: MappedLDStore) -> None:
    """Refuse (`ClumpRefusal`) an LD Store whose variants `release`'s may not be looked up in:
    `ogquery.ld.format.require_ld_joinable`, naming both forms (ADR 0108 §9; #462)."""
    try:
        require_ld_joinable(release, mapped.store)
    except CpraNormalFormMismatch as mismatch:
        where = f"LD Store {mapped.location} (for {mapped.ancestry})"
        raise ClumpRefusal(f"{where}: {mismatch}") from mismatch


def open_ld_stores(
    locations: Mapping[str, str | Path],
    *,
    reference_assembly: str,
    release: _HasForm | None = None,
) -> dict[str, MappedLDStore]:
    """Open each mapped LD Store and judge it before anything is clumped: its reference
    assembly must be the release's, it must record every value §18.1's entry copies, and it
    must answer r2 = its t_far at kb 8,000 (ADR 0106 §2). Given the `release`, its variants
    must be joinable with the store's (`require_ld_joinable`, ADR 0108 §9): a 0.4.0 release
    joins a CPRA LD Store on its sequence, a 0.3 one a sorted LD Store. `compute_clumps` judges
    the same before it looks a key up, for a caller that opened the stores without the release.
    A refusal names the store and the ancestry that maps to it."""
    opened: dict[str, MappedLDStore] = {}
    try:
        for ancestry, location in locations.items():
            opened[ancestry] = _open_mapped(ancestry, str(location), reference_assembly)
            _refuse_haploid_held(opened[ancestry])
            if release is not None:
                require_joinable_store(release, opened[ancestry])
    except BaseException:
        close_ld_stores(opened)
        raise
    return opened


def _refuse_haploid_held(mapped: MappedLDStore) -> None:
    """An LD Store whose ploidy record names Y or MT is refused: those rows clump only against
    their own store (decision 5), so given as the LD Store they would all be marked absent, where
    0.29.0 clumped them. Failing loudly beats a larger `rows_absent` (ADR 0109). A Genotype Store
    of 0.3.0 or later is the exception: it reads each chromosome from its own sample mask, with
    its own n and t_far, so its Y and MT rows clump against it (`held_haploid`; #538, ADR 0113)."""
    recorded = dict(mapped.store.provenance).get("variant_filters")
    ploidy = recorded.get("ploidy") if isinstance(recorded, Mapping) else None
    held = ploidy.get("chromosomes", []) if isinstance(ploidy, Mapping) else []
    masked = _masked_chromosomes(mapped)
    for haploid in HAPLOID:
        if haploid.chromosome in held and haploid.chromosome not in masked:
            raise ClumpRefusal(
                f"LD Store {mapped.location} (for {mapped.ancestry}) holds {haploid.chromosome}, "
                f"whose rows clump only against {haploid.named}: give it with {haploid.option} "
                f"{mapped.ancestry}=PATH, and an LD Store without {haploid.chromosome} with "
                "--ld-store (ADR 0109, decision 5)"
            )


# ── the haploid chromosomes' own stores ──────────────────────────────────────


@dataclass(frozen=True)
class HaploidChromosome:
    """A chromosome clumped against a store of its own beside its ancestry's LD Store, since a
    store has one sample axis and one n (ADR 0109, decision 5): what the step, the `clumps`
    attribute (§18.1) and validation call its stores. Y's is built from the ancestry's males;
    MT's from MT's own keep, the unrelated keep less the samples with no chrM call, of either
    sex (owner's ruling, 28 November 2026)."""

    chromosome: str
    #: The `clumps` attribute's key recording these stores, and `ValidationOptions`' field.
    key: str
    #: The CLI option that maps an ancestry to one (`clump`, `validate`).
    option: str
    #: The article its noun takes: "a Y Store", "an MT Store".
    article: str
    males_only: bool

    @property
    def noun(self) -> str:
        return f"{self.chromosome} Store"

    @property
    def named(self) -> str:
        """The noun with its article: "a Y Store", "an MT Store"."""
        return f"{self.article} {self.noun}"


HAPLOID_Y: Final = HaploidChromosome("Y", "ld_stores_y", "--ld-store-y", "a", males_only=True)
HAPLOID_MT: Final = HaploidChromosome("MT", "ld_stores_mt", "--ld-store-mt", "an",
                                      males_only=False)
_DEFINED: Final = {h.chromosome: h for h in (HAPLOID_Y, HAPLOID_MT)}
if set(_DEFINED) != set(OWN_STORE):
    raise ImportError("clumps defines a store of its own for other chromosomes than OWN_STORE")
#: Every chromosome with a store of its own (`variants.ploidy.OWN_STORE`), in its order, the order
#: the step opens them.
HAPLOID: Final = tuple(_DEFINED[name] for name in OWN_STORE)
HAPLOID_BY_NAME: Final = {h.chromosome: h for h in HAPLOID}


def open_haploid_ld_stores(
    haploid: HaploidChromosome,
    locations: Mapping[str, str | Path],
    ld_stores: Mapping[str, MappedLDStore],
    *,
    reference_assembly: str,
    release: _HasForm | None = None,
) -> dict[str, MappedLDStore]:
    """Open each ancestry's store of `haploid` (module docstring) and judge it as
    `open_ld_stores` does, and as that chromosome's store: its ancestry also maps to an LD
    Store, and its ploidy record holds that chromosome and nothing else (and, for Y, no
    female), unless it is a Genotype Store holding it under its own sample mask, read as that
    view (`held_haploid`). Its r is coded at that LD Store's `r_scale`, so an Analysis's r
    codes share one scale (§18.1, `r`; `_at_ld_store_scale`)."""
    opened: dict[str, MappedLDStore] = {}
    try:
        for ancestry, genome in ld_stores.items():
            view = held_haploid(haploid, genome)
            if view is not None:
                _given_beside(haploid, view, locations.get(ancestry))
                opened[ancestry] = view
        for ancestry, location in locations.items():
            if ancestry in opened:
                continue
            mapped = _open_mapped(ancestry, str(location), reference_assembly)
            opened[ancestry] = mapped
            beside = ld_stores.get(ancestry)
            # A Genotype Store holding the chromosome among others under its own mask, as EUR's
            # HGDP+1kGP Store beside Pan-UKB (owner, 7 Dec 2026; stores#601), is read as the
            # view its ancestry's own LD Store would be: the chromosome's n, mask and t_far.
            view = held_haploid(haploid, mapped)
            if view is not None:
                mapped = opened[ancestry] = replace(view, owns_store=True)
            _judge_haploid(haploid, mapped, beside, masked=view is not None)
            assert beside is not None  # `_judge_haploid` refuses a store with no LD Store beside it
            opened[ancestry] = mapped = _at_ld_store_scale(mapped, beside)
            if release is not None:
                require_joinable_store(release, mapped)
    except BaseException:
        close_ld_stores(opened)
        raise
    return opened


def _given_beside(
    haploid: HaploidChromosome, view: MappedLDStore, given: str | Path | None
) -> None:
    """A store of `haploid`'s chromosome given for an ancestry whose LD Store holds it under its
    own mask is refused unless it is that LD Store, by path: the rows have one store to clump
    against, and two would leave the choice unrecorded (#538)."""
    if given is None or Path(given).resolve() == Path(view.location).resolve():
        return
    raise ClumpRefusal(
        f"{haploid.option} {view.ancestry}={given} is given for an ancestry whose LD Store "
        f"{view.location} holds {haploid.chromosome} under its own sample mask, and clumps its "
        f"{haploid.chromosome} rows (ADR 0113); give {haploid.option} only for an LD Store, or a "
        "Genotype Store before 0.3.0, without that chromosome"
    )


# Kept for compatibility: released in v0.29.0; the step calls `open_haploid_ld_stores`.
def open_y_ld_stores(
    locations: Mapping[str, str | Path],
    ld_stores: Mapping[str, MappedLDStore],
    *,
    reference_assembly: str,
    release: _HasForm | None = None,
) -> dict[str, MappedLDStore]:
    """Each ancestry's Y Store, opened and judged (`open_haploid_ld_stores` for Y)."""
    return open_haploid_ld_stores(HAPLOID_Y, locations, ld_stores,
                                  reference_assembly=reference_assembly, release=release)


def open_all_haploid_ld_stores(
    locations: Mapping[str, Mapping[str, str | Path]],
    ld_stores: Mapping[str, MappedLDStore],
    *,
    reference_assembly: str,
    release: _HasForm | None = None,
) -> dict[str, dict[str, MappedLDStore]]:
    """Every haploid chromosome's stores, by chromosome then ancestry, opened and judged
    (`open_haploid_ld_stores`); `locations` maps a chromosome to its ancestries' stores, and a
    chromosome it leaves out has none. On a refusal, the ones already open are closed."""
    opened: dict[str, dict[str, MappedLDStore]] = {}
    try:
        for haploid in HAPLOID:
            opened[haploid.chromosome] = open_haploid_ld_stores(
                haploid, locations.get(haploid.chromosome, {}), ld_stores,
                reference_assembly=reference_assembly, release=release,
            )
    except BaseException:
        close_haploid_ld_stores(opened)
        raise
    return opened


def close_haploid_ld_stores(opened: Mapping[str, Mapping[str, MappedLDStore]]) -> None:
    for stores in opened.values():
        close_ld_stores(stores)


def _masked_chromosomes(mapped: MappedLDStore) -> dict[str, ChromosomeSamples]:
    """The chromosomes a Genotype Store of 0.3.0 or later reads each from its own sample mask,
    by name (ogquery's `chromosome_samples`); none for an LD Store or an earlier Genotype Store,
    whose every chromosome shares one sample axis."""
    if mapped.identity["kind"] != "genotype_store":
        return {}
    held = chromosome_samples(dict(mapped.store.provenance))
    return {} if held is None else held


def held_haploid(
    haploid: HaploidChromosome, mapped: MappedLDStore
) -> MappedLDStore | None:
    """`haploid`'s chromosome as its ancestry's own LD Store holds it, when that is a Genotype
    Store reading it from its own sample mask (#538, ADR 0113), else None: a view of the same
    opened store whose identity is the chromosome's -- its mask's n and `samples_sha256`, its
    t_far, and r2 = that t_far, as a store of its own would record (§18.1) -- and which the LD
    Store's owner closes. A Y mask with any female, or whose sexes are unknown, is refused."""
    held = _masked_chromosomes(mapped).get(haploid.chromosome)
    if held is None:
        return None
    where = f"{haploid.chromosome} of LD Store {mapped.location} (for {mapped.ancestry})"
    if haploid.males_only and held.females != 0:
        raise ClumpRefusal(
            f"{where} is read from a mask recording females {held.females!r}; Y is read from "
            "males only (ADR 0109, ADR 0113)"
        )
    identity = {
        **mapped.identity,
        "samples_sha256": held.samples_sha256,
        "n": held.n,
        "t_far": held.t_far,
        "r2": held.t_far,
    }
    return MappedLDStore(
        mapped.ancestry, mapped.location, mapped.store, mapped.encoding, identity,
        owns_store=False,
    )


def _holds_alone(haploid: HaploidChromosome, recorded: Any) -> bool:
    """Whether a ploidy record holds `haploid`'s chromosome and nothing else, and, for Y, no
    female (ld-store §7)."""
    ploidy = cast(Ploidy, recorded) if isinstance(recorded, Mapping) else None
    if ploidy is None or list(ploidy.get("chromosomes", [])) != [haploid.chromosome]:
        return False
    return not haploid.males_only or ploidy.get("females") == 0


def _at_ld_store_scale(mapped: MappedLDStore, genome: MappedLDStore) -> MappedLDStore:
    """`mapped`, a Y or MT Store, coding r at `genome`'s scale, its ancestry's LD Store's: the
    Clumps hold one r scale an Analysis (§18.1), and the HGDP+1kGP Genotype Stores code at 511
    where Pan-UKB codes at 2047 (stores#601). Its codes round away from zero (`rounds_away`):
    a member's coded r² then never falls under the threshold its own store clumped it at."""
    if mapped.identity["r_scale"] == genome.identity["r_scale"]:
        return mapped
    return replace(
        mapped, encoding=genome.encoding,
        identity={**mapped.identity, "r_scale": genome.identity["r_scale"]}, rounds_away=True,
    )


def _judge_haploid(
    haploid: HaploidChromosome, mapped: MappedLDStore, genome: MappedLDStore | None,
    *, masked: bool = False,
) -> None:
    where = f"{haploid.noun} {mapped.location} (for {mapped.ancestry})"
    named = haploid.named
    if genome is None:
        raise ClumpRefusal(
            f"{where} is given without an LD Store for {mapped.ancestry}; {named} clumps the "
            f"{haploid.chromosome} rows of an ancestry whose other rows its LD Store clumps "
            "(ADR 0109)"
        )
    if masked:
        return  # read through its own mask, judged there (`held_haploid`)
    recorded = _recorded(dict(mapped.store.provenance), where, "variant_filters", "ploidy")
    if not _holds_alone(haploid, recorded):
        sexes = ", from males only" if haploid.males_only else ""
        raise ClumpRefusal(
            f"{where} records variant_filters.ploidy {recorded!r}; {named} holds chromosome "
            f"{haploid.chromosome} alone{sexes}, or is a Genotype Store holding it under its "
            "own sample mask (ld-store §7, ADR 0109, ADR 0113)"
        )


def _open_mapped(ancestry: str, location: str, reference_assembly: str) -> MappedLDStore:
    where = f"LD Store {location} (for {ancestry})"
    if not ancestry.strip():
        raise ClumpRefusal(f"LD Store {location} is mapped to a blank ancestry; an ancestry is an "
                           "assigned_ancestry value, and a blank one is Unassigned")
    try:
        store = open_ld_store(location)
    # GenotypeExtraMissing is an ImportError, not an InputError: a Genotype Store mapped without
    # ogquery's `genotype` extra is this refusal too, with the extra it names in the message.
    except (InputError, Refusal, OSError, KeyError, GenotypeExtraMissing) as exc:
        raise ClumpRefusal(f"{where} does not open: {exc}") from exc
    try:
        encoding, identity = _judged(store, location, ancestry, reference_assembly)
        mapped = MappedLDStore(ancestry, location, store, encoding, identity)
    except BaseException:
        store.close()
        raise
    return mapped


def _judged(
    store: LDStore, location: str, ancestry: str, reference_assembly: str
) -> tuple[REncoding, dict[str, Any]]:
    """The store's encoding and its `ld_stores` entry's identity and settings (§18.1), once
    its assembly and the configuration are judged. A value it does not record is refused by
    name, never read as a default; `samples_sha256` may be null, but must be recorded."""
    where = f"LD Store {location} (for {ancestry})"
    record: dict[str, Any] = dict(store.provenance)
    assembly = _recorded(record, where, "reference_assembly")
    if assembly != reference_assembly:
        raise ClumpRefusal(
            f"{where} is reference assembly {assembly}, and the Store is {reference_assembly}; "
            "a Store is clumped only against an LD Store of its own assembly (ADR 0106 §2)"
        )
    for key in ("t_far", "near_bp", "far_bp", "encoding"):
        _recorded(record, where, key)  # recorded, and not null, or refused by name
    try:
        t_far, near_bp, far_bp = float(store.t_far), int(store.near_bp), int(store.far_bp)
        encoding = REncoding.of(record["encoding"])
    except (TypeError, ValueError) as exc:  # InputError is a ValueError
        raise ClumpRefusal(
            f"{where} records a t_far, near_bp, far_bp or encoding this package cannot read: "
            f"{exc} (ld-store §3, §7)"
        ) from exc
    try:
        # The request itself, with no hits: `clump` judges the configuration first.
        store.clump([], np.empty(0), r2=t_far, kb=KB)
    except Refusal as refusal:
        raise ClumpRefusal(
            f"{where} refuses the Clumping Configuration, r2 = its t_far {t_far} at kb {KB}: "
            f"{refusal}"
        ) from refusal
    identity = {
        "name": str(_recorded(record, where, "panel", "id")),
        "kind": open_kind(location).kind,
        "format_version": str(_recorded(record, where, "format_version")),
        "samples_sha256": _recorded(record, where, "panel", "samples_sha256", nullable=True),
        "provenance_sha256": provenance_sha256(record),
        "location": location,
        "reference_assembly": assembly,
        "n": int(_recorded(record, where, "panel", "n")),
        "k": int(_recorded(record, where, "adjustment", "k")),
        "t_far": t_far,
        "t_partner": float(_recorded(record, where, "t_partner")),
        "near_bp": near_bp,
        "far_bp": far_bp,
        "r_scale": int(encoding.scale),
        "r2": t_far,
    }
    return encoding, identity


def _recorded(record: Mapping[str, Any], where: str, *path: str, nullable: bool = False) -> Any:
    """The value at `path` in an LD Store's provenance record; refused, naming the store and
    the key, when it is not recorded, or recorded null where null is not allowed."""
    value: Any = record
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            raise ClumpRefusal(f"{where} records no {'.'.join(path)} (ld-store §7)")
        value = value[key]
    if value is None and not nullable:
        raise ClumpRefusal(f"{where} records {'.'.join(path)} as null (ld-store §7)")
    return value


def close_ld_stores(stores: Mapping[str, MappedLDStore]) -> None:
    """Close each store opened for these mappings; a view of another mapping's store is that
    mapping's to close (`held_haploid`)."""
    for mapped in stores.values():
        if mapped.owns_store:
            mapped.store.close()


# ── the compute path ─────────────────────────────────────────────────────────

#: An `ld_stores` entry's per-component counts (§18.1), in the order they are recorded.
_ROW_COUNTS: Final = ("analyses", "rows_clumped", "rows_absent", "rows_ambiguous",
                      "indel_rows_by_sorted_spelling")


@dataclass
class ComponentClumps:
    """One component's Clumps: `lead` and `r`, one entry per tier row, and its rows' counts by
    the ancestry whose LD Store clumped them."""

    lead: np.ndarray
    r: np.ndarray
    counts: dict[str, dict[str, int]]

    @classmethod
    def unclumped(cls, n_rows: int, ancestries: Sequence[str]) -> ComponentClumps:
        """Every row −4, until an Analysis is clumped."""
        return cls(
            np.full(n_rows, NOT_CLUMPED, dtype=np.int32),
            np.full(n_rows, NO_R, dtype=np.int16),
            {a: dict.fromkeys(_ROW_COUNTS, 0) for a in ancestries},
        )


@dataclass
class ClumpResult:
    """What `compute_clumps` found: each component's Clumps, each Analysis's two counts (None
    for one that was not clumped), and the Analyses not clumped, by reason."""

    components: list[TierComponent]
    clumps: list[ComponentClumps]
    n_loci: list[int | None]
    n_unclumped: list[int | None]
    not_clumped: dict[str, Any]
    #: The ancestry Unassigned Analyses were clumped as, or None (`UNASSIGNED_AS`).
    unassigned_as: str | None = None

    def markers(self) -> dict[str, int]:
        """How many rows hold each marker, every component together."""
        lead = np.concatenate([c.lead for c in self.clumps]) if self.clumps else np.empty(0)
        return {name: int((lead == value).sum()) for name, value in MARKERS.items()}


@dataclass(frozen=True)
class Identity:
    """Each distinct shared Store Variant Index of the tiers, looked up once: its chromosome
    and position, the key it is looked up by in the LD Store, whether that swaps the allele r
    is signed for, whether it is an indel, and whether its key is also another variant's of the
    shared Variant Axis.

    For a 0.3 release the key is its sorted spelling (ADR 0106 §6), which swaps A1 for a
    deletion whose REF sorts after its ALT and is shared by an insertion and a deletion of one
    sequence. For a 0.4.0 release it is the CPRA itself, looked up in a CPRA LD Store, where r
    is signed for ALT on both sides: nothing swaps and no key is shared (#462)."""

    chromosome: np.ndarray
    position: np.ndarray
    key: np.ndarray
    swapped: np.ndarray
    indel: np.ndarray
    ambiguous: np.ndarray


def identities(release: StoreRelease, shared: np.ndarray) -> Identity:
    """`Identity` of each of `shared`'s variants, through the release's shared Variant Axis
    (ADR 0106 §5, §6)."""
    axis = release.variant_axis(aliases=False)
    try:
        found = axis.identity_by_indices(
            np.asarray(shared, dtype=np.int64), expect_space=axis.index_space
        )
        if "cpra" in found:
            return _cpra_identity(found)
        lookups = [sorted_lookup(str(alid)) for alid in found["alid"]]
        ambiguous = _shares_its_spelling(axis.alid_index, lookups)
    finally:
        axis.close()
    return Identity(
        chromosome=np.asarray(found["chromosome"], dtype=object),
        position=np.asarray(found["position"], dtype=np.int64),
        key=np.array([lookup.alid for lookup in lookups], dtype=object),
        swapped=np.array([lookup.swapped for lookup in lookups], dtype=bool),
        indel=np.array([lookup.reversed_indel is not None for lookup in lookups], dtype=bool),
        ambiguous=ambiguous,
    )


def _cpra_identity(found: Mapping[str, np.ndarray]) -> Identity:
    """A 0.4.0 release's identity: each row looked up by its CPRA, untranslated (spec §18.1,
    *Identity*; ADR 0108 §9)."""
    keys = np.asarray(found["cpra"], dtype=object)
    n = len(keys)
    indel = np.array(
        [len(ref) != len(alt) for ref, alt in zip(found["ref"], found["alt"], strict=True)],
        dtype=bool,
    )
    return Identity(
        chromosome=np.asarray(found["chromosome"], dtype=object),
        position=np.asarray(found["position"], dtype=np.int64),
        key=keys,
        swapped=np.zeros(n, dtype=bool),
        indel=indel,
        ambiguous=np.zeros(n, dtype=bool),
    )


def _shares_its_spelling(alid_index: Any, lookups: Sequence[SortedLookup]) -> np.ndarray:
    """Whether each variant is an indel whose reversed indel the axis also holds."""
    asked = [(k, lookup.reversed_indel) for k, lookup in enumerate(lookups)
             if lookup.reversed_indel is not None]
    ambiguous = np.zeros(len(lookups), dtype=bool)
    if asked:
        rows = np.asarray(alid_index.search([alid for _, alid in asked]))
        ambiguous[[k for k, _ in asked]] = rows >= 0
    return ambiguous


@dataclass
class Slice:
    """One Analysis's clump slice: its rows of every component, Dense Component first.

    `parts` is each component's (index, start, stop); `identity` each row's index into the
    `Identity` arrays."""

    parts: list[tuple[int, int, int]]
    shared: np.ndarray
    abs_z: np.ndarray
    imputed: np.ndarray
    identity: np.ndarray

    def __len__(self) -> int:
        return int(len(self.shared))


@dataclass(frozen=True)
class Tiers:
    """A release's 5e-8 tiers, in clump-slice order, with what clumping reads of their rows:
    each row's |z| from its `z`, and the identity of every variant they hold. `identity_rows`
    is, per component, each tier row's index into the `Identity` arrays."""

    components: list[TierComponent]
    identity: Identity
    abs_z: list[np.ndarray]
    identity_rows: list[np.ndarray]

    @classmethod
    def read(cls, release: StoreRelease, components: Sequence[TierComponent]) -> Tiers:
        comps = list(components)
        shared = np.concatenate([c.shared for c in comps]) if comps else np.empty(0, np.int64)
        distinct, back = np.unique(shared, return_inverse=True)
        starts = np.cumsum([0, *(c.n_rows for c in comps)])
        return cls(
            components=comps,
            identity=identities(release, distinct),
            abs_z=[recomputed_abs_z_and_p(c.rows.z)[0] for c in comps],
            identity_rows=[back[starts[i]:starts[i + 1]] for i in range(len(comps))],
        )

    def bounds(self, index: int) -> list[tuple[int, int, int]]:
        """Analysis `index`'s rows in each component: (component, start, stop)."""
        return [(i, int(c.offsets[index]), int(c.offsets[index + 1]))
                for i, c in enumerate(self.components)]

    def slice(self, index: int) -> Slice:
        parts = self.bounds(index)
        comps = self.components
        return Slice(
            parts=parts,
            shared=np.concatenate([comps[i].shared[a:b] for i, a, b in parts]),
            abs_z=np.concatenate([self.abs_z[i][a:b] for i, a, b in parts]),
            imputed=np.concatenate([comps[i].imputed[a:b] for i, a, b in parts]),
            identity=np.concatenate([self.identity_rows[i][a:b] for i, a, b in parts]),
        )


def ancestries(release: StoreRelease) -> list[str]:
    """Each Analysis's `assigned_ancestry`, by `analysis_index`, from the release's own
    `analyses.tsv` (a Hybrid's root's). A blank value is an Unassigned Analysis; a table
    without the column is refused rather than read as every Analysis Unassigned."""
    table = read_analyses(release.analyses_path)
    if "assigned_ancestry" not in table.fieldnames:
        raise ClumpRefusal(
            f"{release.analyses_path} has no assigned_ancestry column, so no Analysis can be "
            "mapped to an LD Store; a blank value is Unassigned, a missing column is not "
            "(spec §7a, §18.1)"
        )
    by_index = {int(row["analysis_index"]): row["assigned_ancestry"] for row in table.rows}
    if sorted(by_index) != list(range(len(by_index))):
        raise ClumpRefusal(f"{release.analyses_path}: analysis_index is not 0..n-1")
    return [by_index[i].strip() for i in range(len(by_index))]


def clumped_ancestries(assigned: Sequence[str], unassigned_as: str | None) -> list[str]:
    """The ancestry each Analysis is clumped as: its `assigned_ancestry`, or `unassigned_as`
    where that is blank and one was given (module docstring). Blank stays blank otherwise."""
    if unassigned_as is not None and not unassigned_as.strip():
        raise ClumpRefusal("the ancestry Unassigned Analyses are clumped as is blank")
    return [a or (unassigned_as or "") for a in assigned]


def compute_clumps(
    release: StoreRelease,
    ld_stores: Mapping[str, MappedLDStore],
    *,
    y_stores: Mapping[str, MappedLDStore],
    mt_stores: Mapping[str, MappedLDStore],
    tiers: Tiers | None = None,
    analyses: Sequence[int] | None = None,
    unassigned_as: str | None = None,
    kb: int = KB,
) -> ClumpResult:
    """Clump each Analysis's 5e-8 rows as §18.1 says, writing nothing.

    `y_stores` and `mt_stores` are the ancestries' Y and MT Stores (`open_haploid_ld_stores`),
    required (empty when there is none), so a caller cannot leave them out: an Analysis's Y or
    MT rows are clumped against its ancestry's store of that chromosome, when it has one, and
    are absent otherwise. `tiers` is the release's tiers already
    read (`Tiers.read`); they are read here if not. `analyses` restricts the work to those
    Analyses (validation's seeded re-clump); every other Analysis's rows are left −4 and its
    counts None, and are not counted. The format is not judged here (`refuse_format`), so a 0.2
    Store's tier can be measured too. `unassigned_as` is the ancestry an Unassigned Analysis is
    clumped as, or None (module docstring); `kb` the window, the stored configuration's
    unless validation re-clumps a release that recorded an earlier one (`WRITTEN_KB`)."""
    assigned = clumped_ancestries(ancestries(release), unassigned_as)
    # The join guard, before any key is looked up (ADR 0108 §9): every caller, the step and
    # validation's re-clump alike, compares keys only in a store its release joins.
    for mapped in (*ld_stores.values(), *y_stores.values(), *mt_stores.values()):
        require_joinable_store(release, mapped)
    if tiers is None:
        tiers = Tiers.read(release, tier_components(release, len(assigned)))
    result = ClumpResult(
        tiers.components,
        [ComponentClumps.unclumped(c.n_rows, list(ld_stores)) for c in tiers.components],
        [None] * len(assigned),
        [None] * len(assigned),
        {NO_ASSIGNED_ANCESTRY: 0, NO_LD_STORE: {}},
        unassigned_as,
    )
    wanted = range(len(assigned)) if analyses is None else sorted(set(analyses))
    haploid = _haploid_stores(y_stores, mt_stores)
    for done, index in enumerate(wanted):
        _clump_analysis(result, tiers, ld_stores, assigned[index], index, haploid, kb)
        if (done + 1) % 500 == 0:
            log.info("clumped %d of %d Analyses", done + 1, len(wanted))
    return result


def _haploid_stores(
    y_stores: Mapping[str, _Store], mt_stores: Mapping[str, _Store]
) -> dict[str, Mapping[str, _Store]]:
    """The Y and MT Stores (opened, or their locations) by chromosome, then ancestry."""
    return {HAPLOID_Y.chromosome: y_stores, HAPLOID_MT.chromosome: mt_stores}


def _clump_analysis(
    result: ClumpResult, tiers: Tiers, ld_stores: Mapping[str, MappedLDStore], ancestry: str,
    index: int, haploid: Mapping[str, Mapping[str, MappedLDStore]], kb: int = KB,
) -> None:
    """Clump Analysis `index` into `result`, or count it among those not clumped."""
    mapped = ld_stores.get(ancestry) if ancestry else None
    if mapped is None:
        _count_not_clumped(result.not_clumped, ancestry)
        return
    part = tiers.slice(index)
    own = {chromosome: stores.get(ancestry) for chromosome, stores in haploid.items()}
    lead, r = _clump_routed(part, tiers.identity, mapped, own, kb)
    result.n_loci[index] = int((lead == np.arange(len(part))).sum())
    result.n_unclumped[index] = int(np.isin(lead, (ABSENT, AMBIGUOUS)).sum())
    _scatter(part, lead, r, tiers.identity, result.clumps, ancestry)


def _count_not_clumped(not_clumped: dict[str, Any], ancestry: str) -> None:
    if not ancestry:
        not_clumped[NO_ASSIGNED_ANCESTRY] += 1
    else:
        by_ancestry = not_clumped[NO_LD_STORE]
        by_ancestry[ancestry] = by_ancestry.get(ancestry, 0) + 1


def clump_order(abs_z: np.ndarray, shared: np.ndarray) -> np.ndarray:
    """The score `clump` is given for rows of |z| `abs_z` at shared Store Variant Index
    `shared`: n − rank, rank 0 the largest |z|, ties by Store Variant Index ascending (§18.1)."""
    order = np.lexsort((shared, -np.asarray(abs_z, dtype=np.float64)))
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return (len(order) - rank).astype(np.float64)


# Kept for compatibility: v0.29.0's form, Y alone; the step calls `_clump_routed`.
def _clump_slice(
    part: Slice, identity: Identity, mapped: MappedLDStore, y_mapped: MappedLDStore | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """One clumped Analysis's `lead` and `r`, by offset in its clump slice, its Y rows routed
    to `y_mapped` (`_clump_routed`)."""
    return _clump_routed(part, identity, mapped, {HAPLOID_Y.chromosome: y_mapped})


def _clump_routed(
    part: Slice, identity: Identity, mapped: MappedLDStore,
    own: Mapping[str, MappedLDStore | None], kb: int = KB,
) -> tuple[np.ndarray, np.ndarray]:
    """One clumped Analysis's `lead` and `r`, by offset in its clump slice, at window `kb`. A
    row on a haploid chromosome goes to its store in `own` (by chromosome) when given, and is
    absent otherwise: never to `mapped`, so no Y or MT row is clumped where the group records
    no store of its chromosome (`clumps.greedy`). A clump never crosses a chromosome, so the
    stores never meet."""
    n = len(part)
    lead = np.full(n, ABSENT, dtype=np.int32)
    r = np.full(n, NO_R, dtype=np.int16)
    lead[part.imputed] = IMPUTED
    ambiguous = ~part.imputed & identity.ambiguous[part.identity]
    lead[ambiguous] = AMBIGUOUS
    given = np.flatnonzero(~part.imputed & ~ambiguous)
    chromosome = identity.chromosome[part.identity[given]]
    on_haploid = np.isin(chromosome, list(HAPLOID_BY_NAME))
    _clump_rows(part, identity, mapped, given[~on_haploid], lead, r, kb)
    for name, store in own.items():
        if store is not None:
            _clump_rows(part, identity, store, given[chromosome == name], lead, r, kb)
    return lead, r


def _clump_rows(
    part: Slice, identity: Identity, mapped: MappedLDStore, given: np.ndarray,
    lead: np.ndarray, r: np.ndarray, kb: int = KB,
) -> None:
    """Clump the slice's rows `given` against `mapped`, into `lead` and `r`."""
    if len(given) == 0:
        return
    names = identity.key[part.identity[given]]
    if len(set(names)) != len(names):
        raise ValueError(
            "two rows of one clump slice share a lookup key and neither is ambiguous: "
            f"{sorted({n for n in names if list(names).count(n) > 1})[:5]}"
        )
    score = clump_order(part.abs_z[given], part.shared[given])
    found = mapped.store.clump(list(names), score, r2=mapped.r2, kb=kb)
    absent = set(found.absent)
    present = given[np.array([name not in absent for name in names], dtype=bool)]
    offset_of = {str(name): int(offset) for name, offset in zip(names, given, strict=True)}
    leads = np.array([offset_of[str(name)] for name in found.lead], dtype=np.int64)
    swapped = identity.swapped[part.identity]
    sign = np.where(swapped[present] != swapped[leads], -1, 1).astype(np.int64)
    codes = _r_codes(mapped, found.r) * sign
    lead[present] = leads
    r[present] = codes.astype(np.int16)


def _r_codes(mapped: MappedLDStore, r: np.ndarray) -> np.ndarray:
    """`r` coded at `mapped`'s encoding: quantised, or for a store coding at another scale than
    its ancestry's LD Store, rounded away from zero (`MappedLDStore.rounds_away`)."""
    if not mapped.rounds_away:
        return np.asarray(mapped.encoding.quantise(r), dtype=np.int64)
    scale = mapped.encoding.scale
    magnitude = np.minimum(np.ceil(np.abs(r) * scale - 1e-9), scale)
    codes: np.ndarray = (np.sign(r) * magnitude).astype(np.int64)
    return codes


def _scatter(
    part: Slice, lead: np.ndarray, r: np.ndarray, identity: Identity,
    clumps: list[ComponentClumps], ancestry: str,
) -> None:
    """Write one Analysis's slice back into each component's arrays, and count its rows."""
    at = 0
    indel = identity.indel[part.identity]
    for i, start, stop in part.parts:
        width = stop - start
        piece = slice(at, at + width)
        clumps[i].lead[start:stop] = lead[piece]
        clumps[i].r[start:stop] = r[piece]
        counts = clumps[i].counts[ancestry]
        counts["analyses"] += 1
        given = lead[piece] >= ABSENT
        counts["rows_clumped"] += int(given.sum())
        counts["rows_absent"] += int((lead[piece] == ABSENT).sum())
        counts["rows_ambiguous"] += int((lead[piece] == AMBIGUOUS).sum())
        counts["indel_rows_by_sorted_spelling"] += int((given & indel[piece]).sum())
        at += width


# ── writing ──────────────────────────────────────────────────────────────────


def group_attribute(
    component: TierComponent, clumps: ComponentClumps, result: ClumpResult,
    ld_stores: Mapping[str, MappedLDStore], created_at: str,
    y_stores: Mapping[str, MappedLDStore], mt_stores: Mapping[str, MappedLDStore],
) -> dict[str, Any]:
    """The `clumps` attribute of one component's group (§18.1). `ld_stores_y` and
    `ld_stores_mt` are always written, `{}` where no store of that chromosome was given."""
    return {
        **_haploid_entries(_haploid_stores(y_stores, mt_stores)),
        **CONFIGURATION_ATTRIBUTE,
        "markers": dict(MARKERS),
        "tier_rows": component.n_rows,
        "ld_stores": {
            ancestry: {**mapped.identity, **clumps.counts[ancestry]}
            for ancestry, mapped in sorted(ld_stores.items())
        },
        "not_clumped": result.not_clumped,
        UNASSIGNED_AS: result.unassigned_as,
        "opengwasdb": installed_version(),
        "created_at": created_at,
    }


def _haploid_entries(
    haploid: Mapping[str, Mapping[str, MappedLDStore]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Each haploid chromosome's stores' identities by ancestry, under its attribute key."""
    return {
        h.key: {ancestry: dict(mapped.identity)
                for ancestry, mapped in sorted(haploid[h.chromosome].items())}
        for h in HAPLOID
    }


def _write_group(
    component: TierComponent, clumps: ComponentClumps, attribute: dict[str, Any]
) -> None:
    """One component's `clumps/` group, staged beside the tier and renamed into it whole."""
    refuse_under_consolidated_metadata(component.tier_path, "writing the Clumps into")
    with staged_named_group(component.tier_path / CLUMPS_GROUP, overwrite=True) as work:
        root = open_group_for_write(work, "w", zarr_format=3)
        group = create_group(root, CLUMPS_CONFIGURATION)
        values = {"lead": clumps.lead, "r": clumps.r}
        for name, dtype in CLUMPS_ARRAYS.items():
            create_array(group, name, ArrayRole.TOP_HIT_INDEX, data=values[name], dtype=dtype,
                         hint=TOP_HIT_CHUNK_SIZE)
        group.attrs[CLUMPS_ATTRIBUTE] = attribute


def _manifest_holders(release: OpenGWASDBStore) -> list[OpenGWASDBStore]:
    """The releases whose manifests declare the Clumps (§2), in clump-slice order: a Hybrid's
    Dense Component, then its root, last; every other layout's one."""
    holders = []
    for _label, each in component_releases(release):
        if not isinstance(each, OpenGWASDBStore):
            raise TypeError(f"{each.path} was opened read-only; the Clumps are written to a "
                            "release opened with opengwasdb.store.open_store")
        holders.append(each)
    return holders


def _count_column(counts: Sequence[int | None]) -> list[str]:
    """A count per Analysis as `analyses.tsv` spells it: blank, never 0, where None."""
    return ["" if n is None else str(n) for n in counts]


def write_clumps(
    release: OpenGWASDBStore, result: ClumpResult, ld_stores: Mapping[str, MappedLDStore],
    y_stores: Mapping[str, MappedLDStore], mt_stores: Mapping[str, MappedLDStore],
) -> None:
    """Write `result` into `release` in place, in §18.1's order. Every manifest stops
    declaring any earlier Clumps first, so a step interrupted anywhere leaves a group no
    manifest declares, which `validate` fails (`clumps.declared`), never a declaration of
    stale columns or half a group."""
    holders = _manifest_holders(release)
    for holder in holders:
        holder.set_manifest_entry(MANIFEST_KEY, None)
    created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for component, clumps in zip(result.components, result.clumps, strict=True):
        _write_group(component, clumps,
                     group_attribute(component, clumps, result, ld_stores, created_at, y_stores,
                                     mt_stores))
    write_analysis_columns(release.analyses_path, {
        N_LOCI_5E8: _count_column(result.n_loci),
        N_UNCLUMPED_5E8: _count_column(result.n_unclumped),
    })
    if (release.path / "overview.html").exists():
        write_overview_html(release.path, read_analyses(release.analyses_path))
    for holder in holders:
        holder.set_manifest_entry(MANIFEST_KEY, dict(MANIFEST_ENTRY))


@dataclass(frozen=True)
class ClumpRun:
    """What one run of the step did, for the CLI and a build record (§18.1, *Written last*).

    `n_loci_5e8` and `n_unclumped_5e8` are the totals over the clumped Analyses, and None
    when no Analysis was clumped: a 0 would claim the Store has no locus. `not_clumped`
    gives the Analyses not clumped by reason, as the group's attribute does."""

    store: str
    seconds: float
    analyses: int
    clumped: int
    n_loci_5e8: int | None
    n_unclumped_5e8: int | None
    markers: dict[str, int]
    not_clumped: dict[str, Any]
    ld_stores: dict[str, dict[str, Any]]
    ld_stores_y: dict[str, dict[str, Any]]
    ld_stores_mt: dict[str, dict[str, Any]]
    unassigned_as: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "store": self.store, "seconds": round(self.seconds, 3), "analyses": self.analyses,
            "clumped": self.clumped, "n_loci_5e8": self.n_loci_5e8,
            "n_unclumped_5e8": self.n_unclumped_5e8, "markers": self.markers,
            "not_clumped": self.not_clumped, "ld_stores": self.ld_stores,
            "ld_stores_y": self.ld_stores_y, "ld_stores_mt": self.ld_stores_mt,
            UNASSIGNED_AS: self.unassigned_as,
        }


def clump_store(
    store_path: str | Path,
    ld_stores: Mapping[str, str | Path],
    y_stores: Mapping[str, str | Path] | None = None,
    mt_stores: Mapping[str, str | Path] | None = None,
    unassigned_as: str | None = None,
) -> ClumpRun:
    """Clump the 5e-8 tier of a supported Store Release at `store_path` in place, each
    Analysis against its Assigned Ancestry's LD Store in `ld_stores` (ADR 0106, §18.1), its Y
    rows against its ancestry's Y Store in `y_stores` and its MT rows against its ancestry's MT
    Store in `mt_stores`, where it has one (ADR 0109). None maps no ancestry. Every mapped
    store must be joinable with the release (ADR 0108 §9). An Unassigned Analysis is clumped
    as `unassigned_as`, which must be an ancestry of `ld_stores`, or not at all when None.

    Every refusal comes before anything is written. Running the step again replaces the
    Clumps, the two columns, `overview.html` and the manifest entry whole."""
    started = time.perf_counter()
    try:
        release = open_store(store_path)
    except UnsupportedFormatVersion as exc:
        raise ClumpRefusal(str(exc)) from exc
    refuse_format(release)
    refuse_unassigned_as(unassigned_as, ld_stores)
    n_analyses = len(ancestries(release))
    components = tier_components(release, n_analyses)
    opened, haploid = _open_every_store(
        ld_stores, _haploid_stores(y_stores or {}, mt_stores or {}), release
    )
    y_opened, mt_opened = haploid[HAPLOID_Y.chromosome], haploid[HAPLOID_MT.chromosome]
    try:
        tiers = Tiers.read(release, components)
        result = compute_clumps(release, opened, y_stores=y_opened, mt_stores=mt_opened,
                                tiers=tiers, unassigned_as=unassigned_as)
        write_clumps(release, result, opened, y_opened, mt_opened)
        return _ran(release, started, n_analyses, result, opened, haploid)
    finally:
        close_haploid_ld_stores(haploid)
        close_ld_stores(opened)


def refuse_unassigned_as(unassigned_as: str | None, ld_stores: Mapping[str, object]) -> None:
    """Refuse an ancestry to clump Unassigned Analyses as that is blank or has no LD Store:
    every Unassigned Analysis would be left unclumped while the attribute said otherwise."""
    if unassigned_as is None:
        return
    if not isinstance(unassigned_as, str) or not unassigned_as.strip() \
            or unassigned_as not in ld_stores:
        raise ClumpRefusal(
            f"Unassigned Analyses are to be clumped as {unassigned_as!r}, which has no LD Store "
            f"(the mapping holds {sorted(ld_stores)}); give it one with --ld-store "
            f"{unassigned_as or 'ANCESTRY'}=PATH"
        )


def _ran(
    release: StoreRelease, started: float, n_analyses: int, result: ClumpResult,
    opened: Mapping[str, MappedLDStore], haploid: Mapping[str, Mapping[str, MappedLDStore]],
) -> ClumpRun:
    """What `clump_store` did, once it has written it."""
    def identities(stores: Mapping[str, MappedLDStore]) -> dict[str, dict[str, Any]]:
        return {a: m.identity for a, m in stores.items()}

    return ClumpRun(
        store=str(release.path),
        seconds=time.perf_counter() - started,
        analyses=n_analyses,
        clumped=sum(n is not None for n in result.n_loci),
        n_loci_5e8=_total(result.n_loci),
        n_unclumped_5e8=_total(result.n_unclumped),
        markers=result.markers(),
        not_clumped=result.not_clumped,
        ld_stores=identities(opened),
        ld_stores_y=identities(haploid[HAPLOID_Y.chromosome]),
        ld_stores_mt=identities(haploid[HAPLOID_MT.chromosome]),
        unassigned_as=result.unassigned_as,
    )


def _open_every_store(
    ld_stores: Mapping[str, str | Path], haploid: Mapping[str, Mapping[str, str | Path]],
    release: StoreRelease,
) -> tuple[dict[str, MappedLDStore], dict[str, dict[str, MappedLDStore]]]:
    """The LD Stores and each haploid chromosome's stores, opened and judged; on a refusal,
    every one already open is closed."""
    assembly = release.manifest.reference_assembly
    opened = open_ld_stores(ld_stores, reference_assembly=assembly, release=release)
    try:
        return opened, open_all_haploid_ld_stores(
            haploid, opened, reference_assembly=assembly, release=release
        )
    except BaseException:
        close_ld_stores(opened)
        raise


def _total(counts: Sequence[int | None]) -> int | None:
    """The sum over the clumped Analyses; None when none was clumped, never a false 0."""
    clumped = [n for n in counts if n is not None]
    return int(sum(clumped)) if clumped else None


# ── reading ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StoredComponent:
    """One component's tier and the Clumps stored beside it, read by the Store Reader
    (`TopHitTier.clumps`): None where the tier holds no `clumps/` group."""

    tier: TierComponent
    clumps: TierClumps | None


def read_clumps(release: StoreRelease) -> list[StoredComponent]:
    """Each component's tier and stored Clumps, in clump-slice order. A group the Store
    Reader cannot read as §18.1 lays it out is refused (`MalformedClumps`)."""
    n_analyses = len(ancestries(release))
    return [StoredComponent(c, c.tier.clumps()) for c in tier_components(release, n_analyses)]

