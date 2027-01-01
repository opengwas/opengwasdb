"""Splice: Analyses enter and leave a published Store Release, renumbered and proven (ADR 0112).

`opengwasdb splice-release SOURCE DESTINATION --drop ID[,ID...]` writes a **new** Store Release
of the same Store without the named Analyses: physically, with `analysis_index` renumbered and
no tombstone (ADR 0112 ruling 3). This module is the one owner of splice; the add direction
(#522) extends it, and calls the same surgery.

SOURCE is a Hybrid, or a Dense release of format 0.4.0 (ADR 0125). A Dense release's grid is
its own, where a Hybrid's is its `dense/` component (`SplicePlan.grid`), and one code path
rewrites and proves either. Its Variant Axis never changes: no row is added, pruned or renamed,
so what the steps below say of an Overflow and a shared axis is a Hybrid's alone.

What a drop does, in one staged pass (`splice_release`):

1. **Refuse** before anything is staged (§1, §3; `preflight`, which `--plan` runs and
   stops after): a destination that is the source, lies in it or exists; a source splice does
   not take (`_refuse_scope`); a `--drop` id the source does not hold, named
   twice, or one that would leave no Analysis; a drop that switches the ancestry filter's
   fallback; a Rho Matrix it cannot carry; a kept Analysis without its completion counts;
   and every missing or mismatched post-step input: an `--ld-store` for each ancestry the
   source's Clumps mapped and no other, matching the identity they recorded; an
   `--indexed-subset` for each subset the source carries, whose list is the one it recorded
   and whose policy is one.
2. **Fingerprint** the source (`store.fingerprint.release_fingerprint`, §9), before reading it.
3. **Map** (§2): `analysis_map`, old `analysis_index` to new, the kept in their order; and
   `shared_map`, old shared row to new, which leaves out every off-panel variant only dropped
   Analyses observe (§6). Both are monotone integer arrays (`IndexMap`). The Dense row map is
   the identity.
4. **Stage** a reflinked copy of the source (`store.rewrite.copy_release`), leaving out what is
   rebuilt, and rewrite through the maps (§4): Dense columns code for code
   (`splice_dense`, one banded pass on the workers), exception tables re-keyed
   (`splice.dense.rekey_run` a band's run at a time, `rekey_ordinal_table`),
   Overflow segments (`carry_segments`) and its per-variant baseline (`scatter_onto_axis`), the
   shared axis and its sidecars (`variants.axis.write_variant_axis`), `dense_to_shared`, the
   Rho Matrix re-packed byte for byte, `completion_quality`, `analyses.tsv` and both manifests
   with a `provenance.lineage` entry (spec §2b).
5. **Rebuild** what is derived, by its owners: `by_variant`, both components' Top-Hit tiers,
   the Top-Hit Counts (ADR 0107), the Clumps, each Indexed Variant Subset, the overview.
6. **Prove** (§8b): every kept Analysis decodes to the source's values, cell for cell, in
   every plane and Overflow segment; every kept Rho pair is the source's bytes; SOURCE's own
   question set, projected through the maps (`answer_reference`), answers the same on both
   releases; every dropped id is refused by the reader, never answered empty; every pruned
   ALID is absent. An index read from SOURCE is read in SOURCE's spaces and its image in
   the new release's (ogquery#13).
   Then `validate`, in full, with all the clumping reference maps
   (`store.convert.require_valid_staged_release`). Any failure discards the staging
   directory; the source is never written. Progress goes to stderr: a caller's stdout is
   the report's alone.

`prove_staged` (`--prove-only`) runs step 6 again on a release a splice already wrote, with
no surgery.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.admission.membership import (
    ADMISSION_MEMBERSHIP_PROVEN,
    AdmissionMembershipError,
    MembershipAdmission,
    append_membership,
    from_build_records,
    read_membership_counts,
    retain_membership,
    write_membership_counts,
)
from opengwasdb.admission.record import ADMISSION_RULES
from opengwasdb.clumps import (
    HAPLOID,
    HAPLOID_MT,
    HAPLOID_Y,
    TIER,
    UNASSIGNED_AS,
    ClumpRefusal,
    MappedLDStore,
    close_haploid_ld_stores,
    close_ld_stores,
    open_all_haploid_ld_stores,
    open_ld_stores,
)
from opengwasdb.completion.ancestry_filter import imputes_every_analysis
from opengwasdb.completion.schema import N_OBSERVED, R2_PRED_SCORING
from opengwasdb.encoding.codec import StoreCodec, write_exact_table
from opengwasdb.layouts.dense.indexed_subsets import (
    VariantList,
    resolve_variant_list,
)
from opengwasdb.layouts.dense.rho import packed_pair_index, packed_pairs
from opengwasdb.layouts.hybrid.complete import scatter_onto_axis
from opengwasdb.layouts.ragged.zarr_csr import analyses_spanning
from opengwasdb.model.analyses import (
    COMPLETION_N_BELOW_FLOOR_TOTAL,
    COMPLETION_REFERENCE_N,
    SPLICE_OPTIONAL_COLUMNS,
    owes_orientation_record,
    write_analyses,
)
from opengwasdb.model.file_stamp import FileStamp, file_stamp
from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE, ADMISSION_COUNTS_SHA256
from opengwasdb.splice.add import (
    DENSE_MANIFEST,
    ID_LISTS,
    INDEXED_RECORDS,
    ROOT_MANIFEST,
    AddedDense,
    AddedOverflow,
    AddRefused,
    AddSide,
    ExceptionShare,
    HeldRelease,
    ProvenanceManifest,
    ProvenanceSide,
    UnionAxis,
    follows_membership,
    increment_holds,
    kept_record,
    merge_axes,
    omit_undeclared_policies,
    plan_add,
    recorded_collisions,
    recorded_disputes,
    refuse_fallback,
    refuse_malformed_blocks,
    refuse_unsupported_provenance,
    source_disputes,
    spliced_record,
    union_axis,
)
from opengwasdb.splice.cpra import (
    CpraSpliceReferences,
    CpraUnionRows,
    cpra_union_rows,
    open_splice_references,
    write_cpra_axis,
)
from opengwasdb.splice.dense import (
    PLANE_ROLES,
    DenseMaps,
    DenseSurgery,
    splice_dense,
)
from opengwasdb.splice.dense_add import (
    INCREMENT_ROWS,
    spliced_build_inputs,
    without_build_inputs,
)
from opengwasdb.splice.reference_n import (
    filled_rows,
    filled_value,
    fills_reference_n,
    spliced_fieldnames,
)
from opengwasdb.splice.reference_n import lineage_record as reference_n_lineage
from opengwasdb.splice.sample_size import (
    shard_windows_step,
    splice_plane,
    spliced_columns,
    stamp_sample_size_encodings,
)
from opengwasdb.splice.se import (
    AddedSe,
    completion_se_exceptions,
    fit_added_se,
    se_exception_entries,
    sum_grid,
)
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.banded_pass import OpensOnce
from opengwasdb.store.collisions import COLLISIONS, CollisionRecord, declares_record
from opengwasdb.store.collisions import written as collisions_written
from opengwasdb.store.convert import (
    installed_commit,
    refuse_destination,
    require_valid_staged_release,
)
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.store.index_map import IndexMap
from opengwasdb.store.open import INDEX_FILENAME, OpenGWASDBStore, format_version_for, open_store
from opengwasdb.store.rewrite import copy_release, stamp_manifests, write_completion_quality
from opengwasdb.store_reader.analyses import AnalysesTable, read_analyses
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.encoding.codec import (
    EAF_BASELINE,
    EafExceptionTable,
    SeExceptionTable,
    SparseExactTable,
    ZOverflowTable,
)
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY
from opengwasdb.store_reader.enums import PrimaryStorageLayout
from opengwasdb.store_reader.format import ALID_SIDECAR_FORMAT_VERSION, CPRA_FORMAT_VERSION
from opengwasdb.store_reader.guard import (
    ANALYSIS,
    VARIANT,
    CellSpaces,
    IndexSpace,
    ReleaseIdentity,
)
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.manifest import StoreManifest, release_spaces
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.store_reader.top_hits import has_index, index_group
from opengwasdb.variants.legacy_table import open_legacy_variant_table
from opengwasdb.version import __version__

log = logging.getLogger(__name__)

#: The `completion_quality` columns a completion before #587 wrote neither of.
_AUDIT_COLUMNS = frozenset({N_OBSERVED, R2_PRED_SCORING})

#: The base `format_version` splice supports (ADR 0112 §9, §11).
SPLICE_FORMAT_VERSION = ALID_SIDECAR_FORMAT_VERSION

#: What the lineage entry names as the tool (spec §2b).
TOOL = "opengwasdb splice-release"

#: Each exact-value table, by its index array's name: the plane it serves is re-keyed with it.
_EXACT_TABLES: Mapping[str, type[SparseExactTable]] = {
    "z_overflow_index": ZOverflowTable,
    "eaf_exception_index": EafExceptionTable,
    "se_exception_index": SeExceptionTable,
}

#: Entries of a flat-keyed table read at a time while it is re-keyed.
_TABLE_READ = 50_000_000

#: Overflow associations gathered at a time for one output shard.
_SEGMENT_READ = 50_000_000


#: A release's derived groups, rebuilt after the surgery, and its `index.sqlite`, rewritten
#: from the source's: the copy leaves them out, so nothing is copied to be deleted.
_REBUILT = (
    "dense/index.sqlite",
    "data.zarr/top_hits",
    "data.zarr/ragged/by_variant",
    "dense/data.zarr/top_hits",
    "dense/data.zarr/rho",
    "dense/data.zarr/indexed_subsets",
)


class SpliceError(Exception):
    """A refusal. An `Exception`, so `OpenGWASDBStore.staging` discards the staging directory."""


class SpliceProofError(SpliceError):
    """The spliced release does not answer as its source does under the maps (§8b).
    `differences` names every one; the message shows the first."""

    def __init__(self, message: str, differences: list[str]) -> None:
        super().__init__(message)
        self.differences = differences


@dataclass(frozen=True)
class SubsetInput:
    """One Indexed Variant Subset's inputs, which the subset does not record (§4): its variant
    list, whose sha256 must be the recorded `input_sha256`, and its overflow-only policy."""

    variant_list: Path
    overflow_only: str


# ── the plan and its refusals (§1, §3) ────────────────────────────────────────


@dataclass(frozen=True)
class InputManifests:
    """One input's root and Dense manifests as the splice first read them (#597): read
    before anything else of the input is, SOURCE's before its fingerprint, and their
    enclosing blocks refused by name before any planning read uses one
    (`refuse_malformed_blocks`). The plan's own reads of them, its checks and its join
    read these, typed (`release`), never the files again. Each input is held to them once
    its plan is made and again before the splice publishes (`require_unchanged`), at
    every format, so the
    lineage's fingerprint, taken after them, is of the release they are: an amendment
    (`amend_provenance`, `set_manifest_entry`) landing while the splice reads is refused,
    never written under the fingerprint of the release before it. A file missing is None,
    for the input's own checks to refuse.

    Each is held to its bytes and to its file (`stamps`): an in-place writer replaces a
    manifest even where it writes the same bytes back, as the Clumps writer does when it
    stops declaring the Clumps and declares them again (`clumps.write_clumps`), while the
    groups it rewrote change the fingerprint. What this checks is the two manifest files
    of each input at each guard; it is no lock, and a writer that never touches either
    manifest, or one that changes the release after the last guard, is not seen here."""

    side: str
    path: Path
    manifests: Mapping[str, Mapping[str, Any] | None]
    #: Each manifest's `FileStamp`, taken from the open file its bytes were read from.
    stamps: Mapping[str, FileStamp | None] = field(default_factory=dict)

    @classmethod
    def read(cls, side: str, path: Path) -> InputManifests:
        read = {ROOT_MANIFEST: _stamped_manifest(path / ROOT_MANIFEST)}
        if not _is_dense(read[ROOT_MANIFEST][0]):
            read[DENSE_MANIFEST] = _stamped_manifest(path / DENSE_MANIFEST)
        for name, (manifest, _) in read.items():
            if manifest is not None:
                _as_refusal(refuse_malformed_blocks, manifest.get("provenance", {}), side, name)
        return cls(side, path, {name: manifest for name, (manifest, _) in read.items()},
                   {name: stamp for name, (_, stamp) in read.items()})

    @property
    def grid(self) -> Path:
        """Where the input's Dense grid is: a Hybrid's Dense Component, or a Dense release."""
        return self.path / "dense" if DENSE_MANIFEST in self.manifests else self.path

    @property
    def grid_manifest(self) -> str:
        """The manifest that describes the grid: a Dense release's one, or a Hybrid's Dense
        Component's."""
        return DENSE_MANIFEST if DENSE_MANIFEST in self.manifests else ROOT_MANIFEST

    def described(self, name: str) -> ProvenanceManifest:
        """Manifest ``name`` as its provenance is checked: which it is, and its format."""
        return ProvenanceManifest(name, self.manifest(name).get("format_version"),
                                  grid=name == self.grid_manifest)

    def manifest(self, name: str) -> Mapping[str, Any]:
        held = self.manifests[name]
        if held is None:
            raise SpliceError(f"{self.path / name}: {self.side} has no such manifest")
        return held

    def provenance(self, name: str) -> Mapping[str, Any]:
        provenance: Mapping[str, Any] = self.manifest(name).get("provenance", {})
        return provenance

    def release(self) -> HeldRelease:
        """The input as these manifests say, typed (`HeldRelease`): what the plan's
        decisions read, its arrays and tables the release's own files."""
        import copy

        typed = {name: StoreManifest.from_dict(copy.deepcopy(dict(self.manifest(name))))
                 for name in self.manifests}
        dense = typed.get(DENSE_MANIFEST)
        return HeldRelease(
            self.path, typed[ROOT_MANIFEST], legacy=open_legacy_variant_table,
            held_dense=None if dense is None else OpenGWASDBStore(
                self.path / "dense", dense, legacy=open_legacy_variant_table))

    def completion(self) -> Mapping[str, Any]:
        """The grid's manifest's `completion` block: a mapping, or none held."""
        completion: Mapping[str, Any] = self.provenance(self.grid_manifest).get("completion", {})
        return completion

    def require_unchanged(self) -> None:
        """Each manifest still the file and the bytes first read, or refused, naming how:
        gone, its bytes changed, or the file replaced by one of the same bytes."""
        for name, held in self.manifests.items():
            live, stamp = _stamped_manifest(self.path / name)
            if live is None and held is not None:
                raise self._changed(name, "is gone since")
            if live != held:
                raise self._changed(name, "changed after")
            if stamp != self.stamps.get(name):
                raise self._changed(name, "was replaced, its bytes unchanged, after")

    def _changed(self, name: str, how: str) -> SpliceError:
        return SpliceError(
            f"{self.side}'s {name} {how} the splice first read it: it publishes the release "
            "it read, under that release's fingerprint, or nothing (#597)")


def _is_dense(manifest: Mapping[str, Any] | None) -> bool:
    """Whether a release's root manifest says it is Dense: its grid is its own."""
    layout = None if manifest is None else manifest.get("primary_layout")
    return bool(layout == PrimaryStorageLayout.DENSE.value)


def _stamped_manifest(path: Path) -> tuple[dict[str, Any] | None, FileStamp | None]:
    """The manifest at ``path`` and the stamp of the file its bytes were read from, taken
    first, so a write after it changes the stamp; (None, None) where there is no file."""
    try:
        with path.open("rb") as handle:
            stamp = file_stamp(os.fstat(handle.fileno()))
            data: dict[str, Any] = json.loads(handle.read().decode("utf-8"))
    except FileNotFoundError:
        return None, None
    return data, stamp


@dataclass(frozen=True)
class PlannedProvenance:
    """One manifest's provenance join, planned (#597): what SOURCE's manifest and the
    Increment's held as the splice first read them (`InputManifests`), and the provenance
    the splice writes from them, its per-Analysis lists filtered to the kept and the added
    appended (§4). The writer writes this, and only while both inputs still hold what it
    was planned from (`_unchanged_since_planned`, `_require_unchanged_inputs`)."""

    source: Mapping[str, Any]
    increment: Mapping[str, Any] | None
    spliced: Mapping[str, Any]


@dataclass(frozen=True)
class SplicePlan:
    """What a splice will do, computed before anything is written (`plan_splice`)."""

    source: Path
    source_release_id: str
    source_format_version: str
    source_fingerprint: dict[str, Any]
    analysis_ids: tuple[str, ...]
    dropped: tuple[str, ...]
    analysis_map: IndexMap
    shared_map: IndexMap
    removed_alids: tuple[str, ...]
    n_dense: int
    #: `n_missing_off_panel` restated from the kept rows, None where SOURCE states none.
    n_missing_off_panel: int | None
    #: The imputed cells the kept Analyses hold, the sum of their
    #: `completion_n_imputed_total` (#362); None where SOURCE's Dense manifest states none.
    n_imputed_held: int | None
    #: The imputation-failed cells the dropped Analyses hold, counted from their own Dense
    #: columns (`_failed_dropped`); None where SOURCE's Dense manifest states no total.
    n_failed_dropped: int | None
    #: Whether SOURCE has a Rho Matrix.
    has_rho: bool
    #: Its Overflow-only Analyses, renumbered; None where it records none, as a Dense
    #: release's does.
    rho_overflow_only: tuple[int, ...] | None
    clumped: bool
    subsets: tuple[str, ...]
    #: What SOURCE's indices are scoped to (ogquery#13): an index read from SOURCE is read
    #: back from SOURCE in these spaces, never in the spliced release's.
    source_spaces: CellSpaces
    #: The spliced shared axis's length: SOURCE's kept rows, and an add's new ones.
    n_variants_after: int = 0
    #: What an add brings (`splice.add.plan_add`); None for a drop.
    add: AddSide | None = None
    #: Which of SOURCE's shared rows a kept Overflow association holds, marked while the
    #: plan reads `variant_index` for the rows the drop prunes (`rows_observed_by`): the
    #: spliced baseline's held rows, never read again (#599).
    kept_observed: np.ndarray | None = None
    #: The Increment's shared rows on the spliced axis (§2); None for a drop.
    increment_map: np.ndarray | None = None
    #: The ALIDs new to the release: rows only the Increment holds.
    added_alids: tuple[str, ...] = ()
    #: Every row whose name or `source_alid` the merge changes, and every SOURCE blank it
    #: kept against an Increment name (§7, §12.3).
    name_changes: tuple[dict[str, Any], ...] = ()
    #: A 0.4.0 add's union axis named (`splice.cpra.cpra_union_rows`): its CPRAs and
    #: `source_cpra`s, taken once at planning, which the writer and the names proof reuse
    #: (#599). Not part of the plan's identity: ``name_changes`` records what it decides.
    cpra_union: CpraUnionRows | None = field(default=None, compare=False, repr=False)
    kept_blanks: tuple[dict[str, Any], ...] = ()
    #: How the merge told a collided `source_alid` from a panel-only none (§7): from both
    #: builds' records ("recorded"), for a SOURCE without one by observation
    #: ("inferred"), or for the kept rows a partial record leaves unknown ("partly
    #: inferred"); None for a drop, which merges no names.
    collisions: str | None = None
    #: The input collision records, checked while planning. SOURCE may predate the
    #: record, and an Increment always has a whole record.
    source_collisions: CollisionRecord | None = None
    increment_collisions: CollisionRecord | None = None
    #: The Increment's completion totals the manifests add to the kept ones.
    increment_counts: Mapping[str, int | None] = field(default_factory=dict)
    #: Each added Analysis's `se_coefficients` row and SE gate measurements, for an add into
    #: an `int8_residual` release (`splice_se`, ruling 10); None otherwise.
    added_se: AddedSe | None = None
    admission: MembershipAdmission | None = None
    #: The kept Analyses whose `completion_reference_n` the splice states from their
    #: `sample_size`, for a SOURCE completed before #587's ruling (`splice_reference_n`);
    #: None where the splice fills none.
    reference_n_fill: tuple[str, ...] | None = None
    #: Each manifest's provenance join (`_planned_provenance`), by its path in the release.
    provenance: Mapping[str, PlannedProvenance] = field(default_factory=dict)
    #: Each input's manifests as the splice first read them, SOURCE's then an add's
    #: Increment's (`InputManifests`).
    inputs: tuple[InputManifests, ...] = ()
    #: Whether SOURCE is a Hybrid, whose grid is its Dense Component and which has an
    #: Overflow and a shared axis; else it is Dense, and is its grid (ADR 0125 §6).
    hybrid: bool = True
    #: A Dense add's whole EAF Baseline, SOURCE's filled from the Increment where it has none
    #: (`splice.se.sum_grid`, ADR 0125 §4); None where nothing is filled.
    eaf_baseline: np.ndarray | None = field(default=None, compare=False, repr=False)
    #: How many rows that fills.
    n_baselines_filled: int = 0

    def grid(self, release: Path) -> Path:
        """Where ``release``'s Dense grid is: SOURCE, the Increment and the spliced release
        have one layout."""
        return release / "dense" if self.hybrid else release

    @property
    def added_se_coefficients(self) -> np.ndarray | None:
        return None if self.added_se is None else self.added_se.coefficients

    @property
    def added_lineage(self) -> Mapping[str, Any]:
        """What a Dense add's lineage entry records besides (`AddSide.lineage`)."""
        return {} if self.add is None else self.add.lineage

    @property
    def store_id(self) -> str:
        return self.source_spaces.analysis.identity.store_id

    @property
    def kept_ids(self) -> list[str]:
        return [self.analysis_ids[int(i)] for i in self.analysis_map.kept]

    @property
    def added_ids(self) -> tuple[str, ...]:
        return () if self.add is None else self.add.ids

    @property
    def n_kept(self) -> int:
        return self.analysis_map.n_after

    @property
    def n_analyses_after(self) -> int:
        """The spliced release's Analyses: the kept, then the added (§2)."""
        return self.n_kept + len(self.added_ids)

    @property
    def dropped_only(self) -> tuple[str, ...]:
        """The dropped ids the Increment does not re-add: the only ones a reader of the
        spliced release refuses (§8b)."""
        return tuple(aid for aid in self.dropped if aid not in set(self.added_ids))

    @property
    def new_ids(self) -> list[str]:
        """Every `analysis_id` of the spliced release, by its new `analysis_index`."""
        return [*self.kept_ids, *self.added_ids]

    def phases(self) -> list[dict[str, str]]:
        """The work, phase by phase, in the order `splice_release` runs it."""
        work = _phase_work(self)
        return [{"name": name, "work": work[name]} for name in _PHASES if name in work]

    def as_dict(self) -> dict[str, Any]:
        mapped = self.analysis_map.old_to_new
        return {
            "source": str(self.source),
            "source_release_id": self.source_release_id,
            "source_fingerprint": self.source_fingerprint,
            "increment_release_id": None if self.add is None else self.add.release_id,
            "added": list(self.added_ids),
            "replaced": [] if self.add is None else list(self.add.replaced),
            "dropped": list(self.dropped),
            "analysis_map": {
                aid: (int(mapped[i]) if mapped[i] >= 0 else None)
                for i, aid in enumerate(self.analysis_ids)
            },
            "n_analyses_before": self.analysis_map.n_before,
            "n_analyses_after": self.n_analyses_after,
            "n_variants_before": self.shared_map.n_before,
            "n_variants_after": self.n_variants_after,
            "shared_map": {
                "n_before": self.shared_map.n_before,
                "n_after": self.n_variants_after,
                "n_removed": self.shared_map.n_before - self.shared_map.n_after,
                "n_added": len(self.added_alids),
            },
            "variants_added": list(self.added_alids),
            "variants_removed": list(self.removed_alids),
            **({} if self.hybrid else self._dense_as_dict()),
            "names": {"changed": list(self.name_changes), "kept_blank": list(self.kept_blanks),
                      **({} if self.collisions is None else {"collisions": self.collisions})},
            "phases": self.phases(),
        }

    def _dense_as_dict(self) -> dict[str, Any]:
        """What a Dense release's plan prints besides: its axis stays SOURCE's, so what an add
        left out for having no row there, and the EAF Baselines it fills (ADR 0125 §§2, 4)."""
        side = self.add
        return {} if side is None else {
            INCREMENT_ROWS: side.lineage[INCREMENT_ROWS],
            "eaf_baselines_filled": self.n_baselines_filled}


#: What a splice run with `defer_proof` reports for its proof and `validate`, and records
#: as its lineage entry's `proof` (#579): `splice-release --prove-only` runs both later.
DEFERRED = "deferred"

#: Every phase a splice can run, in order (`SplicePlan.phases`).
_PHASES = (
    "copy", "dense", "overflow", "shared_axis", "by_variant", "tables", "rho", "tiers",
    "recount", "clumps", "indexed_subsets", "overview", "proof", "validate",
)


#: The phases that write what only a Hybrid has: its Overflow and its shared axis.
_HYBRID_PHASES = ("overflow", "shared_axis", "by_variant")


def _adding(plan: SplicePlan) -> str:
    """What the surgery does for an add."""
    n = len(plan.added_ids)
    return (f"; append the Increment's {n}, eaf coded under SOURCE's plan" if n else "") + (
        "" if plan.added_se is None else ", se with each one's own fit")


def _phase_work(plan: SplicePlan) -> dict[str, str]:
    """What each phase the plan runs does: a phase SOURCE gives nothing to is left out."""
    amap, smap = plan.analysis_map, plan.shared_map
    n_added, adds = len(plan.added_ids), _adding(plan)
    stamped, tiers = ("both manifests", "both components'") if plan.hybrid else (
        "the manifest", "the")
    work = {
        "copy": "reflink SOURCE into the staging directory, less what is rewritten",
        "dense": f"carry {amap.n_after} of {amap.n_before} columns of every Dense plane, "
                 f"rewriting from column {amap.first_moved()}{adds}; re-key its exception "
                 "tables",
        "overflow": f"carry {amap.n_after} Overflow segments{adds}, re-key their exception "
                    "tables, move the per-variant arrays through shared_map",
        "shared_axis": f"write the shared axis less {smap.n_before - smap.n_after} rows and "
                       f"with {len(plan.added_alids)} new, every sidecar and dense_to_shared",
        "by_variant": "rebuild the by_variant index",
        "rho": "carry the kept Rho pairs, byte for byte"
               + (f"; estimate the {n_added} added Analyses' pairs" if n_added else ""),
        "tables": f"renumber completion_quality and analyses.tsv; stamp {stamped} "
                  "with the lineage entry",
        "tiers": f"rebuild {tiers} Top-Hit tiers",
        "recount": "recount the Top-Hit Counts",
        "clumps": "re-clump the 5e-8 tier against SOURCE's pinned LD, Y and MT Stores",
        "indexed_subsets": f"rebuild {', '.join(plan.subsets)} from each --indexed-subset",
        "overview": "write overview.html",
        "proof": "decode every kept cell against SOURCE's"
                 + (" and every added one against the Increment's" if n_added else "")
                 + "; refuse each dropped id; look up each pruned ALID",
        "validate": "validate the staged release in full, with all clumping reference maps",
    }
    left_out = {"rho": not plan.has_rho, "clumps": not plan.clumped,
                "indexed_subsets": not plan.subsets,
                **dict.fromkeys(_HYBRID_PHASES, not plan.hybrid)}
    return {name: does for name, does in work.items() if not left_out.get(name, False)}


def plan_splice(
    source: str | Path,
    *,
    add: str | Path | None = None,
    drop: Sequence[str] = (),
    source_record: Mapping[str, Any] | None = None,
    admission_records: Sequence[str | Path] = (),
    n_workers: int = 1,
) -> SplicePlan:
    """Check every refusal a splice of `source` meets, and compute its maps (§1, §2, §3).

    Writes nothing. Its passes over SOURCE's Dense grid (`_failed_dropped`) and an add's
    (`_with_added_cells`) run on ``n_workers`` forked workers. `source_record` is the
    registry's attestation (§3, §12): an add's pins use what SOURCE did not record, and its
    lineage entry records exactly that (§9). A drop builds nothing against SOURCE's Variant
    Reference, so it uses none. `admission_records` are the Admission Records of SOURCE's
    builds, for one that holds only their totals (ADR 0125 §5)."""
    path = Path(source).resolve()
    read, fingerprint = _read_then_fingerprinted(path)
    root = _refuse_source(read)
    _refuse_malformed_se_exceptions(read)
    table = _analyses_in_order(root)
    ids = tuple(row["analysis_id"] for row in table.rows)
    _refuse_uncarried_records(read, ProvenanceSide("SOURCE", ids, adding=add is not None))
    inputs, increment = _with_increment(read, add, root)
    _refuse_quality_tables(*(held.grid for held in inputs))
    side = _added(root, table, increment, drop, source_record, fingerprint)
    dropped = _refuse_drop(ids, drop, adding=side is not None)
    admission = _plan_admission(root, ids, dropped, increment, side, admission_records)
    keep = ~np.isin(np.array(ids, dtype=object), np.array(dropped, dtype=object))
    _refuse_fallback(table, keep, side)
    analysis_map = IndexMap.keeping(keep)
    axis = (_shared_axis if root.is_hybrid else _fixed_axis)(
        root, analysis_map, side, increment, n_workers)
    return _finished(SplicePlan(
        source=path,
        source_release_id=root.manifest.release_id,
        source_format_version=root.manifest.format_version,
        source_fingerprint=fingerprint,
        analysis_ids=ids,
        dropped=dropped,
        analysis_map=analysis_map,
        n_missing_off_panel=_with_added(_missing_off_panel(read, table.rows, keep), side,
                                        "completion_n_missing_total"),
        n_imputed_held=_with_added(_imputed_held(read, table.rows, keep), side,
                                   "completion_n_imputed_total"),
        n_failed_dropped=_failed_dropped(read, ids, np.flatnonzero(~keep), table.rows,
                                         n_workers),
        has_rho=_carries_rho(read.grid),
        rho_overflow_only=_overflow_only(read, analysis_map),
        clumped=_declares_clumping(root),
        subsets=tuple(sorted(_held_subsets(read.grid))),
        source_spaces=release_spaces(path),
        add=side,
        admission=admission,
        reference_n_fill=_reference_n_fill(root, table, keep, side),
        inputs=inputs,
        hybrid=root.is_hybrid,
        **axis,
    ), table.rows, n_workers)


def _shared_axis(
    root: HeldRelease, analysis_map: IndexMap, side: AddSide | None,
    increment: HeldRelease | None, n_workers: int,
) -> dict[str, Any]:
    """What a Hybrid's plan says of its shared axis (§2, §6, §7): the maps onto it, the
    rows a drop prunes, an add's union and the names at the merge."""
    source_collisions = _as_refusal(recorded_collisions, root)
    shared_map, removed, kept_observed = _shared_map(root, analysis_map, side, n_workers)
    return {
        "shared_map": shared_map, "removed_alids": removed, "kept_observed": kept_observed,
        "n_dense": len(np.load(dense_to_shared_path(root.path), mmap_mode="r")),
        "source_collisions": source_collisions, "n_variants_after": shared_map.n_after,
        **_union(root, shared_map, side, source_collisions, increment),
    }


def _fixed_axis(
    root: HeldRelease, _analysis_map: IndexMap, side: AddSide | None,
    increment: HeldRelease | None, _n_workers: int,
) -> dict[str, Any]:
    """What a Dense release's plan says of its axis: it is SOURCE's, row for row, whatever is
    added or dropped (ADR 0125 §1), and the Increment was refused unless its own is too."""
    n = int(release_arrays(root.path)["z"].shape[0])
    same = np.arange(n, dtype=np.int64)
    return {
        "shared_map": IndexMap(same), "removed_alids": (), "n_dense": n, "n_variants_after": n,
        **({} if side is None or increment is None else {
            "increment_map": same, "increment_counts": _increment_counts(increment)}),
    }


def _read_then_fingerprinted(path: Path) -> tuple[InputManifests, dict[str, Any]]:
    """SOURCE's manifests, read before anything else of it, then its fingerprint: the
    lineage's `source_fingerprint` is of the release those manifests are, once the plan
    holds SOURCE to them (`_finished`), never of one read before them (#597)."""
    read = InputManifests.read("SOURCE", path)
    return read, release_fingerprint(path)


def _with_increment(
    read: InputManifests, add: str | Path | None, root: HeldRelease,
) -> tuple[tuple[InputManifests, ...], HeldRelease | None]:
    """SOURCE's manifests as read, then an add's Increment's, read before anything else of
    it is (`InputManifests`); and the Increment as so read, once past the refusals any
    input meets (`_refuse_increment`), None for a drop."""
    if add is None:
        return (read,), None
    increment = InputManifests.read("the Increment", Path(add).resolve())
    return (read, increment), _refuse_increment(
        increment, source_version=root.manifest.format_version)


def _finished(
    plan: SplicePlan, source_rows: Sequence[Mapping[str, str]], n_workers: int,
) -> SplicePlan:
    """The plan with an add's SE fits and its provenance join, once each input still holds
    the manifests the splice first read (`InputManifests.require_unchanged`): one amended
    while the splice planned is refused here, before anything is staged (#597)."""
    plan = plan if plan.add is None else _with_added_cells(plan, n_workers)
    plan = replace(plan, provenance=_planned_provenance(plan, source_rows))
    _require_inputs_as_read(plan)
    return plan


def _require_inputs_as_read(plan: SplicePlan) -> None:
    """Each input's manifests as the splice first read them (`InputManifests`), at each
    guard: once an input is opened by the reader's own checks (`_refuse_source`), the
    map-only plan's end (`_finished`), the public plan's and `--prove-only`'s, once each
    has checked and read the post steps' inputs, which reopen SOURCE (`preflight`,
    `prove_staged`), as the write stamps the join (`_stamp_manifests`), and the last step
    before the splice publishes (`_require_unchanged_inputs`). It reads two manifests per
    input, never the release."""
    for held in plan.inputs:
        held.require_unchanged()


def _planned_provenance(
    plan: SplicePlan, source_rows: Sequence[Mapping[str, str]]
) -> dict[str, PlannedProvenance]:
    """Each manifest's provenance join, resolved against the kept, dropped and added ids
    while planning (#597), by the rules its writing would meet (`_kept_provenance`,
    `appended_provenance`: the sparse lists, the reconstructed and the refused, and a
    filter's block only where a record that survives declares a policy,
    `omit_undeclared_policies`), and the root's orientation evidence held to the spliced
    Analyses that owe it (`_refuse_unevidenced`): a keyed list one input lacks and nothing
    rebuilds, or a row an Analysis owes, is refused here, before anything is staged, not
    hours into the surgery, or never, under `--defer-proof`."""
    import copy

    planned = {}
    for name in plan.inputs[0].manifests:
        held = copy.deepcopy(dict(plan.inputs[0].provenance(name)))
        spliced = _kept_provenance(held, plan, set(plan.kept_ids))
        added = None
        if plan.add is not None:
            added = copy.deepcopy(dict(plan.inputs[1].manifest(name)))
            spliced = _added_provenance(spliced, plan, name, added)
        else:
            omit_undeclared_policies(spliced)
        planned[name] = PlannedProvenance(
            held, None if added is None else added.get("provenance", {}), spliced)
    _refuse_unevidenced(plan, source_rows, planned[ROOT_MANIFEST].spliced)
    return planned


def _refuse_unevidenced(
    plan: SplicePlan, source_rows: Sequence[Mapping[str, str]], spliced: Mapping[str, Any],
) -> None:
    """Refuse a joined root `eaf_orientation.analyses` without the record each kept and
    each added Analysis owes (`owes_orientation_record`, the rule `validate` holds the
    spliced release to, spec §9.1), naming the input whose record is missing."""
    held = _evidenced(spliced)
    kept = set(plan.kept_ids)
    for side, rows in (("SOURCE", [r for r in source_rows if r["analysis_id"] in kept]),
                       ("the Increment", [] if plan.add is None else plan.add.table.rows)):
        if missing := [r["analysis_id"] for r in rows if _unevidenced(r, held)]:
            raise SpliceError(
                f"provenance eaf_orientation.analyses holds no record for {missing} of "
                f"{side}, whose analyses.tsv records an eaf_orientation outcome for "
                "per-association EAF: the spliced release owes each one (spec §9.1), and "
                "it is refused before anything is staged, never written without it"
            )


def _evidenced(provenance: Mapping[str, Any]) -> set[str]:
    """The ids the root's `eaf_orientation.analyses` records, as the schema check holds
    it (a list of records keyed by `analysis_id`); none where it holds no list."""
    evidence = provenance.get("eaf_orientation")
    records = evidence.get("analyses") if isinstance(evidence, Mapping) else None
    return {r["analysis_id"] for r in records} if isinstance(records, list) else set()


def _unevidenced(row: Mapping[str, str], held: set[str]) -> bool:
    return owes_orientation_record(row) and row["analysis_id"] not in held


def _refuse_uncarried_records(read: InputManifests, side: ProvenanceSide) -> None:
    """SOURCE's per-Analysis provenance on both manifests as the splice read them, by the
    check its writing meets (`refuse_unsupported_provenance`), before anything is staged, a
    drop's too (#597)."""
    for where in read.manifests:
        _as_refusal(refuse_unsupported_provenance, read.provenance(where), side,
                    read.described(where))


def _reference_n_fill(
    root: OpenGWASDBStore, table: AnalysesTable, keep: np.ndarray, side: AddSide | None,
) -> tuple[str, ...] | None:
    """The kept Analyses an add fills `completion_reference_n` for (`splice_reference_n`),
    or None where it fills none."""
    cpra = root.manifest.format_version == CPRA_FORMAT_VERSION
    if side is None or not fills_reference_n(table.fieldnames, side.table.fieldnames,
                                             cpra=cpra):
        return None
    return tuple(filled_rows([row for row, k in zip(table.rows, keep, strict=True) if k]))


def _plan_admission(
    root: HeldRelease, ids: Sequence[str], dropped: Sequence[str],
    increment: HeldRelease | None, side: AddSide | None,
    records: Sequence[str | Path] = (),
) -> MembershipAdmission | None:
    """The spliced release's Admission counts: each kept Analysis's from SOURCE, or from the
    ``records`` its builds wrote where SOURCE holds only totals, and an add's Increment's."""
    if root.manifest.format_version != CPRA_FORMAT_VERSION:
        return None
    _require_current_rules(root)
    if increment is not None:
        _require_current_rules(increment)
    drop_ids = set(dropped)
    try:
        before = _counts_before(root, ids, records)
        kept = retain_membership(before, kept=[aid for aid in ids if aid not in drop_ids],
                                 removed=dropped)
        if side is None or increment is None:
            return kept
        return append_membership(kept, read_membership_counts(increment, side.ids))
    except AdmissionMembershipError as exc:
        raise SpliceError(str(exc)) from exc


def _counts_before(
    root: HeldRelease, ids: Sequence[str], records: Sequence[str | Path],
) -> MembershipAdmission:
    held = read_membership_counts(root, ids)
    return from_build_records(held, records, ids) if records else held


def _require_current_rules(store: OpenGWASDBStore) -> None:
    """A splice writes `ADMISSION_RULES`' record, so it reads only releases built under it:
    an `admission/17` Hybrid reads and validates, but admitted different rows, and is never
    spliced or mixed with an `admission/18` one (#540, ADR 0112)."""
    admission = store.manifest.provenance.get("admission")
    rules = admission.get("rules") if isinstance(admission, dict) else None
    if rules != ADMISSION_RULES:
        raise SpliceError(
            f"{store.path} was built under Admission rules {rules!r}, not {ADMISSION_RULES!r}: "
            "a splice writes the current rule set's record and never mixes two; rebuild it"
        )


def _with_added_cells(plan: SplicePlan, n_workers: int) -> SplicePlan:
    """The plan with what an add's cells are coded by, taken before anything is staged, in
    one pass over its grid and one more for the gates: each added Analysis's fit and SE
    gates (`splice.se`), for an `int8_residual` SOURCE, against the EAF the surgery will
    store, refused by name (a `float16` SOURCE's are carried exactly, ruling 10); and, for a
    Dense release, the EAF Baselines it has none of, filled (ADR 0125 §4)."""
    source = plan.inputs[0].release()
    encoding = source.manifest.encoding
    if plan.hybrid and not encoding.se.is_residual:
        return plan
    share = ExceptionShare.none(len(plan.added_ids))
    dense = _added_dense(plan, source.grid_component().manifest.encoding, share,
                         fills=not plan.hybrid)
    sums = sum_grid(dense, fit=encoding.se.is_residual, n_workers=n_workers)
    if encoding.se.is_residual:
        overflow, baseline = _added_overflow(plan, encoding, share)
        plan = replace(plan, added_se=_as_refusal(lambda: fit_added_se(
            plan.added_ids, encoding, dense, overflow, baseline, sums=sums,
            n_workers=n_workers)))
    if plan.hybrid or sums.baseline is None or dense.baseline is None:
        return plan
    filled = int((np.isnan(dense.baseline) & np.isfinite(sums.baseline)).sum())
    return replace(plan, eaf_baseline=sums.baseline if filled else None,
                   n_baselines_filled=filled)


def _added_dense(
    plan: SplicePlan, encoding: Any, share: ExceptionShare, *, fills: bool = False,
) -> AddedDense:
    """The Increment's grid as the plan codes it (`AddedDense`)."""
    assert plan.add is not None
    return AddedDense(
        plan.grid(plan.add.path), release_arrays(plan.grid(plan.source)), encoding, plan.n_kept,
        plan.n_analyses_after, share, plan.added_se_coefficients, baseline=plan.eaf_baseline,
        fills=fills,
    )


def _added_overflow(
    plan: SplicePlan, encoding: Any, share: ExceptionShare,
) -> tuple[AddedOverflow | None, np.ndarray | None]:
    """A Hybrid add's Overflow and the spliced per-variant baseline; none for a Dense one."""
    if not plan.hybrid:
        return None, None
    assert plan.add is not None and plan.increment_map is not None
    overflow = AddedOverflow(plan.add.path, encoding, plan.increment_map, plan.n_kept, share)
    return overflow, _spliced_overflow_baseline(
        plan, release_arrays(plan.source)["ragged"], overflow)


def _as_refusal(check: Any, *args: Any) -> Any:
    """`check(*args)`, its `AddRefused` raised as the `SpliceError` a splice refuses with."""
    try:
        return check(*args)
    except AddRefused as exc:
        raise SpliceError(str(exc)) from exc


def _added(
    root: HeldRelease, table: AnalysesTable, increment: HeldRelease | None,
    drop: Sequence[str], record: Mapping[str, Any] | None, fingerprint: Mapping[str, Any],
) -> AddSide | None:
    """The Increment, once past the version gate and its panel identity
    (`_refuse_increment`), after every other refusal it meets before anything is staged:
    the id rules and the pins (`splice.add.plan_add`), each judged on both inputs'
    manifests as the splice first read them (`HeldRelease`) and SOURCE's ``fingerprint``
    as the splice took it; None for a drop."""
    if increment is None:
        return None
    _refuse_unheld(tuple(row["analysis_id"] for row in table.rows), tuple(drop), adding=True)
    side: AddSide = _as_refusal(plan_add, root, table.rows, increment,
                                _analyses_in_order(increment), drop, record, fingerprint)
    return side


def _union(root: HeldRelease, shared_map: IndexMap, side: AddSide | None,
           source_collisions: CollisionRecord | None, increment: HeldRelease | None,
           ) -> dict[str, Any]:
    """The spliced axis after an add (§2), each side's map onto it, and the names at the
    merge (§7), whose refusals are the plan's; nothing for a drop."""
    if side is None or increment is None:
        return {}
    path = root.path
    union = _as_refusal(union_axis, path, shared_map.old_to_new >= 0, side.path)
    result = {
        "shared_map": IndexMap(union.source_map), "increment_map": union.increment_map,
        "n_variants_after": union.n_after, "added_alids": union.added_alids,
        "increment_counts": _increment_counts(increment),
    }
    if root.manifest.format_version == CPRA_FORMAT_VERSION:
        merged = _cpra_union(path, side.path, union)
        result["name_changes"] = tuple(merged.changes)
        result["cpra_union"] = merged
        return result
    return {**result, **_legacy_names(root, increment, side, union, source_collisions)}


def planned_cpra_union(plan: SplicePlan) -> CpraUnionRows:
    """A 0.4.0 add's union axis named: the plan's (`SplicePlan.cpra_union`), or, for a plan
    made without it, taken again."""
    if plan.cpra_union is not None:
        return plan.cpra_union
    assert plan.add is not None and plan.increment_map is not None
    union = UnionAxis(plan.shared_map.old_to_new, plan.increment_map, plan.n_variants_after,
                      plan.added_alids)
    return _cpra_union(plan.source, plan.add.path, union)


def _cpra_union(source: Path, increment: Path, union: UnionAxis) -> CpraUnionRows:
    from opengwasdb.variants.dbsnp import DbsnpError

    try:
        return cpra_union_rows(source, union.source_map, increment, union.increment_map,
                               union.n_after)
    except DbsnpError as exc:
        raise SpliceError(str(exc)) from exc


def _legacy_names(
    root: HeldRelease, increment: HeldRelease, side: AddSide, union: UnionAxis,
    source_collisions: CollisionRecord | None,
) -> dict[str, Any]:
    increment_collisions = _as_refusal(recorded_collisions, increment)
    if increment_collisions is None or increment_collisions.partial:
        raise SpliceError(f"{side.path}: build_inputs records no whole source_alid_collisions")
    merged = _as_refusal(
        lambda: merge_axes(
            root.path, side.path, union, disputed=recorded_disputes(increment),
            source_disputed=source_disputes(root),
            refuse=side.pins.values["rsid_conflict_policy"] == "refuse",
            collisions=(source_collisions, increment_collisions),
        )
    )
    return {
        "collisions": _collisions_label(source_collisions),
        "increment_collisions": increment_collisions,
        "name_changes": tuple(merged.changes), "kept_blanks": tuple(merged.kept_blanks),
    }


def _collisions_label(source: CollisionRecord | None) -> str:
    """How the merge decides SOURCE's collisions, for the report (§7)."""
    if source is None:
        return "inferred"
    return "partly inferred" if source.partial else "recorded"


def _with_added(kept: int | None, side: AddSide | None, column: str) -> int | None:
    """A kept total and, for an add, the Increment's own (`_kept_total`, every row)."""
    if kept is None or side is None:
        return kept
    rows = side.table.rows
    return kept + _kept_total(side.path, rows, np.ones(len(rows), dtype=bool), column, column)


def _increment_counts(increment: HeldRelease) -> dict[str, int | None]:
    """The Increment's own `n_missing_imputation_failed`, which the spliced total adds."""
    completion = increment.grid_component().manifest.provenance.get("completion", {})
    return {"n_missing_imputation_failed": completion.get("n_missing_imputation_failed")}


def spliced_spaces(identity: ReleaseIdentity) -> CellSpaces:
    """The spaces of the spliced release, from the identity splice minted for it, never
    from a reader of it: an index the maps carry into it is checked against these."""
    return CellSpaces(IndexSpace(identity, VARIANT), IndexSpace(identity, ANALYSIS))


def _manifest(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _missing_off_panel(
    read: InputManifests, rows: Sequence[Mapping[str, str]], keep: np.ndarray
) -> int | None:
    """The Dense manifest's `n_missing_off_panel` for the kept Analyses: the sum of their
    `completion_n_missing_total`, each of which must be a count. None where the manifest
    states no such count. A blank one is refused, never counted as 0."""
    if "n_missing_off_panel" not in read.completion():
        return None
    return _kept_total(read.path, rows, keep, "completion_n_missing_total", "n_missing_off_panel")


def _imputed_held(
    read: InputManifests, rows: Sequence[Mapping[str, str]], keep: np.ndarray
) -> int | None:
    """The Dense manifest's `n_imputed` for the kept Analyses: the imputed cells each holds,
    its `completion_n_imputed_total` (#362; spec §12). A block's `completion_quality` row is
    its attempts, and one a crossover overwrote is an attempt the release no longer holds,
    so the rows are not summed. None where the manifest states no such count."""
    if "n_imputed" not in read.completion():
        return None
    return _kept_total(read.path, rows, keep, "completion_n_imputed_total", "n_imputed")


def _failed_dropped(
    read: InputManifests, ids: Sequence[str], dropped: np.ndarray,
    rows: Sequence[Mapping[str, str]], n_workers: int = 1,
) -> int | None:
    """The imputation-failed cells the `dropped` Analyses hold: on-panel cells their own
    Dense columns hold missing, less the targets a 0.4.0 completion skipped below their
    observed MAF floor (`_skipped_dropped`, #565), which are missing and no failure. A fill
    completion left out for its SE (#338) is on-panel and missing too, and Dense counts it
    among its failures, so it is one here (#565 fix round 2). The Dense manifest's
    `n_missing_imputation_failed` is restated as SOURCE's less this (owner's ruling,
    #522): kept columns are carried unchanged and a pruned variant is off-panel, where
    nothing is imputed, so the delta is exact whenever SOURCE's total is. Only the dropped
    columns are read. None where the manifest states no total.

    A dropped Analysis with an *observed* cell left out is refused: such a cell is missing
    in the planes like an imputation-failed one, a crossover's may sit on a panel row, and
    nothing records which, so the delta would be a guess.

    The dropped columns are read in one banded pass over the `z` plane, across
    ``n_workers`` forked workers (`_DroppedFailures`, #599): never a column at a time,
    which reads every chunk a dropped column shares once for each (OGS-00011's 435
    columns read its 59 GB plane about 26 times)."""
    from opengwasdb.completion.se_out_of_range import LeftOut

    path, completion = read.path, read.completion()
    if "n_missing_imputation_failed" not in completion:
        return None
    try:
        left_out = LeftOut.from_provenance(completion, len(ids))
    except ValueError as error:
        raise SpliceError(f"{path / read.grid_manifest}: {error}") from error
    unsplit = [ids[int(a)] for a in dropped if left_out.observed[int(a)]]
    if unsplit:
        raise SpliceError(
            f"{', '.join(map(repr, unsplit))} left out observed cells for their SE "
            "(provenance.completion.se_out_of_range): in the planes they are missing like "
            "imputation-failed cells, and nothing records which are on a panel row, so "
            "n_missing_imputation_failed cannot be restated without them"
        )
    return _missing_on_panel(read.grid, dropped, n_workers) - _skipped_dropped(
        path, rows, dropped)


def _missing_on_panel(dense: Path, columns: np.ndarray, n_workers: int) -> int:
    """The cells of a Dense grid's ``columns`` its `z` plane holds missing on a panel row
    (`on_panel`), in one banded pass across ``n_workers`` forked workers."""
    from opengwasdb.encoding.banding import BYTES_PER_CELL
    from opengwasdb.store.banded_pass import banded_pass, grid_bands

    if not len(columns):
        return 0
    z = release_arrays(dense)["z"]
    bands = grid_bands(int(z.shape[0]), len(columns), inner_chunk_of(z)[0])
    work = _DroppedFailures(str(dense), tuple(int(c) for c in columns))
    height = max((r1 - r0 for r0, r1 in bands), default=0)
    return sum(banded_pass(work, bands, n_workers, what="the dropped Analyses' failures",
                           band_bytes=BYTES_PER_CELL * height * len(columns)))


@dataclass(frozen=True)
class _DroppedFailures(OpensOnce):
    """One band's count of `_missing_on_panel`: its rows of the dropped columns of `z`, read
    once, missing where the plan's missing code is (`StoreCodec.missing_mask`, the cells
    a decode reads as NaN), on a panel row."""

    dense: str
    columns: tuple[int, ...]

    def band(self, r0: int, r1: int) -> int:
        z, on_panel, codec = self.opened(self._open)
        codes = np.asarray(z.get_orthogonal_selection((slice(r0, r1), list(self.columns))))
        on = np.asarray(on_panel[r0:r1]) == 1
        return int(codec.missing_mask(codes)[on].sum())

    def _open(self) -> tuple[Any, Any, StoreCodec]:
        group = release_arrays(Path(self.dense))
        return (group["z"], group["on_panel"],
                StoreCodec(open_store(Path(self.dense)).manifest.encoding))


def _skipped_dropped(path: Path, rows: Sequence[Mapping[str, str]], dropped: np.ndarray) -> int:
    """The targets the `dropped` Analyses' completion skipped below their observed MAF floor
    and left missing (#565): each one's `completion_n_below_floor_total`, which must be a
    count. A table without the column (a 0.3 completion) skipped none."""
    if not rows or COMPLETION_N_BELOW_FLOOR_TOTAL not in rows[0]:
        return 0
    return _kept_total(
        path, rows, np.isin(np.arange(len(rows)), dropped), COMPLETION_N_BELOW_FLOOR_TOTAL,
        "n_missing_imputation_failed",
    )


def _kept_total(
    path: Path, rows: Sequence[Mapping[str, str]], keep: np.ndarray, column: str, key: str
) -> int:
    """The sum of `column` over the kept rows, each of which must be a count: a blank one
    is refused, never counted as 0."""
    kept = [row for row, k in zip(rows, keep, strict=True) if k]
    uncounted = [row["analysis_id"] for row in kept if not str(row.get(column) or "").isdigit()]
    if uncounted:
        raise SpliceError(
            f"{path / 'analyses.tsv'} gives no {column} for "
            f"{', '.join(map(repr, uncounted))}; the spliced manifest restates "
            f"{key} from the kept Analyses' counts, and a missing one is not 0"
        )
    return sum(int(row[column]) for row in kept)


def _carries_rho(grid: Path) -> bool:
    """Whether SOURCE's ``grid`` has a Rho Matrix, after refusing one splice cannot carry
    (§4): one estimated under another `grid_n` or `method`, which `write_rho_group` would
    restamp."""
    from opengwasdb.layouts.dense.rho import RHO_GRID_N, RHO_METHOD

    group = release_arrays(grid)
    if "rho" not in group:
        return False
    attrs = dict(group["rho"].attrs)
    where = grid / "data.zarr" / "rho"
    if attrs.get("grid_n") != RHO_GRID_N or attrs.get("method") != RHO_METHOD:
        raise SpliceError(
            f"{where} was estimated with grid_n {attrs.get('grid_n')} and method "
            f"{attrs.get('method')!r}, and this package writes {RHO_GRID_N} and "
            f"{RHO_METHOD!r}; its kept pairs cannot be carried under another record"
        )
    return True


def _overflow_only(read: InputManifests, analysis_map: IndexMap) -> tuple[int, ...] | None:
    """The kept Overflow-only Analyses of a Hybrid's Rho Matrix, renumbered, after refusing a
    record ogquery's reader refuses (`recorded_overflow_only`). None without a matrix, and for
    a Dense release, which has no Overflow to be alone in."""
    from opengwasdb.store_reader.rho import recorded_overflow_only

    group = release_arrays(read.grid)
    if "rho" not in group or read.grid_manifest == ROOT_MANIFEST:
        return None
    rho, where = group["rho"], read.grid / "data.zarr" / "rho"
    try:
        recorded = recorded_overflow_only(rho, analysis_map.n_before, str(where))
    except ValueError as exc:
        raise SpliceError(str(exc)) from exc
    mapped = analysis_map.old_to_new
    return tuple(int(mapped[i]) for i in sorted(recorded) if mapped[i] >= 0)


def _held_subsets(grid: Path) -> dict[str, Any]:
    """A grid's Indexed Variant Subsets, by name."""
    group = release_arrays(grid)
    return dict(group["indexed_subsets"].groups()) if "indexed_subsets" in group else {}


@dataclass(frozen=True)
class SpliceRequest:
    """What a splice is asked to do, as `splice_release` takes it: the Analyses to add or
    drop, the registry's attestation, and the post steps' inputs."""

    drop: Sequence[str] = ()
    add: str | Path | None = None
    source_record: Mapping[str, Any] | None = None
    ld_stores: Mapping[str, str | Path] | None = None
    indexed_subsets: Mapping[str, SubsetInput] | None = None
    ld_stores_y: Mapping[str, str | Path] | None = None
    ld_stores_mt: Mapping[str, str | Path] | None = None
    byte_genome: str | Path | None = None
    dbsnp: str | Path | None = None
    admission_records: Sequence[str | Path] = ()


def preflight(
    source: str | Path, destination: str | Path, request: SpliceRequest, *, n_workers: int = 1
) -> tuple[SplicePlan, PostInputs]:
    """Every refusal a splice meets, before anything is staged, and its plan (§1): a
    destination that is the source, lies in it or exists, then `plan_splice`, then the
    post steps' inputs, a 0.4.0 SOURCE's reference pair among them in either direction,
    and last each input's manifests as the plan first read them (`_require_inputs_as_read`,
    #597). `--plan` prints the plan and stops here; `plan_splice` alone is the map-only
    plan."""
    source_path, destination_path = Path(source).resolve(), Path(destination).resolve()
    refuse_destination(source_path, destination_path, error=SpliceError, named="DESTINATION")
    if request.add is not None:
        refuse_destination(Path(request.add).resolve(), destination_path, error=SpliceError,
                           named="DESTINATION", source_named="Increment")
    plan = plan_splice(
        source_path, add=request.add, drop=request.drop, source_record=request.source_record,
        admission_records=request.admission_records, n_workers=n_workers,
    )
    inputs = _request_post_inputs(plan, request)
    _require_executable_plan(plan, inputs)
    _require_inputs_as_read(plan)
    return plan, inputs


def _refuse_source(read: InputManifests) -> HeldRelease:
    """The input as the splice first read its manifests (`InputManifests.release`), after
    refusing anything but a supported Reference-Completed Hybrid (§1, §11), or a
    Reference-Completed Dense release of format 0.4.0 (ADR 0125). The reader's
    own checks open the release again (`open_store`), so the input is held to those
    manifests as soon as they have, before anything is judged on them (#597)."""
    from opengwasdb.layouts.hybrid.increment import PinError, require_splice_formats

    path = read.path
    if read.manifests[ROOT_MANIFEST] is None:
        raise SpliceError(f"{path}: no manifest.json; this is not a Store Release")
    opened = open_store(path)
    read.require_unchanged()
    _refuse_scope(path, opened.manifest)
    root = read.release()
    if not root.is_hybrid:
        return root
    try:
        require_splice_formats(root, cpra_drop_plan=True)
    except PinError as exc:
        raise SpliceError(str(exc)) from exc
    return root


def _refuse_scope(path: Path, manifest: StoreManifest) -> None:
    """Refuse a release splice does not take: a layout but Hybrid or Dense, an Observed-Only
    one, whose axis is its own sources', or a Dense one of the 0.3 series, whose Increment
    could not be built on its CPRAs (ADR 0112 §1; ADR 0125 §10)."""
    layout = manifest.primary_layout
    if layout not in (PrimaryStorageLayout.HYBRID, PrimaryStorageLayout.DENSE):
        raise SpliceError(
            f"{path} is a {layout.value} release; splice takes a Hybrid or a Dense release "
            "only (ADR 0112 §1, ADR 0125)"
        )
    if manifest.completion_state.value != "reference_completed":
        raise SpliceError(
            f"{path} is {manifest.completion_state.value}; splice takes a Reference-Completed "
            "release only (ADR 0112 §1, ADR 0125 §10)"
        )
    if layout is PrimaryStorageLayout.DENSE and manifest.format_version != CPRA_FORMAT_VERSION:
        raise SpliceError(
            f"{path} is a Dense release of format {manifest.format_version}; splice takes a "
            f"Dense release of format {CPRA_FORMAT_VERSION} only (ADR 0125)"
        )


def _refuse_increment(read: InputManifests, *, source_version: str) -> HeldRelease:
    """The Increment, opened, after the version gate and the refusals any SOURCE meets:
    a supported Reference-Completed Hybrid (§1, §11), whose completion
    records the panel it read (Consequences), each read from its manifests as the splice
    first read them (`InputManifests`)."""
    from opengwasdb.layouts.hybrid.increment import SPLICE_FORMAT_VERSIONS

    supported = (CPRA_FORMAT_VERSION,) if source_version == CPRA_FORMAT_VERSION else (
        SPLICE_FORMAT_VERSIONS
    )
    path = read.path
    for name, held in read.manifests.items():
        manifest = path / name
        version = None if held is None else held.get("format_version")
        if version is not None and version not in supported:
            raise SpliceError(
                f"{manifest}: the Increment is format_version {version}, and SOURCE is "
                f"format_version {source_version}; splice supports {' or '.join(supported)} "
                "for an Increment of this SOURCE. "
                "A release never takes an Increment of another series, "
                "whose statistics may be signed for other alleles, a silent sign "
                "error (ADR 0112 §11, #517)"
            )
    root = _refuse_source(read)
    for name in read.manifests:
        if not read.provenance(name).get("completion", {}).get("ld_panel_digest"):
            raise SpliceError(
                f"{path / name}: the Increment's completion records no "
                "ld_panel_digest, so the panel it read cannot be pinned to SOURCE's; neither "
                "ld_panel_id nor matching ALIDs or panel EAF stand in for it (ADR 0112 §3, "
                "Consequences)"
            )
    return root


def _analyses_in_order(root: OpenGWASDBStore) -> AnalysesTable:
    """The root's `analyses.tsv`, its rows in `analysis_index` order, which must be 0..n-1."""
    table = read_analyses(root.analyses_path)
    rows = sorted(table.rows, key=lambda row: int(row["analysis_index"]))
    indices = [int(row["analysis_index"]) for row in rows]
    if indices != list(range(len(rows))):
        raise SpliceError(
            f"{root.analyses_path}: analysis_index is not 0..{len(rows) - 1}; a table that "
            "does not number its Analyses is not spliced"
        )
    return AnalysesTable(fieldnames=table.fieldnames, rows=tuple(rows))


def _refuse_drop(
    ids: Sequence[str], drop: Sequence[str], *, adding: bool = False
) -> tuple[str, ...]:
    """The `--drop` ids, after refusing one named twice or not held, and a splice with
    nothing to do or nothing left (§3). An add needs no `--drop`."""
    dropped = tuple(drop)
    if not dropped and not adding:
        raise SpliceError("no --drop id and no --add: there is nothing to splice")
    twice = sorted({aid for aid in dropped if dropped.count(aid) > 1})
    if twice:
        raise SpliceError(f"--drop names {', '.join(twice)} more than once")
    _refuse_unheld(ids, dropped, adding=adding)
    return dropped


def _refuse_unheld(ids: Sequence[str], dropped: tuple[str, ...], *, adding: bool = False) -> None:
    """A `--drop` id SOURCE does not hold is refused; so is dropping every Analysis, unless
    the splice adds (`adding`), where what is left is checked with the Increment."""
    held = set(ids)
    unknown = [aid for aid in dropped if aid not in held]
    if unknown:
        raise SpliceError(
            f"the source does not hold {', '.join(map(repr, unknown))}; a --drop id must be "
            "one of its analysis_ids"
        )
    if len(dropped) == len(ids) and not adding:
        raise SpliceError(
            f"dropping all {len(ids)} Analyses would leave no Analysis; a release holds at "
            "least one"
        )


def _refuse_fallback(table: AnalysesTable, keep: np.ndarray, side: AddSide | None) -> None:
    """Refuse a splice that switches whether completion imputes every Analysis: a drop by
    `_refuse_fallback_change`, an add by `refuse_fallback` (§3)."""
    if side is None:
        _refuse_fallback_change(table.rows, keep)
    else:
        _as_refusal(refuse_fallback, table.rows, keep, side.table.rows)


def _refuse_fallback_change(rows: Sequence[Mapping[str, str]], keep: np.ndarray) -> None:
    """Refuse a drop that switches whether completion imputes every Analysis (§3): a
    rebuild of the kept Analyses would then impute a different set of them."""
    before = imputes_every_analysis(rows)
    after = imputes_every_analysis(row for row, kept in zip(rows, keep, strict=True) if kept)
    if before != after:
        raise SpliceError(
            "the drop switches the ancestry filter's fallback "
            f"({'on' if after else 'off'}): {'none' if after else 'some'} of the kept "
            "Analyses carry assigned_ancestry, so a rebuild of them would impute a different "
            "set of Analyses than the source did (ADR 0112 §3)"
        )


def _shared_map(
    root: OpenGWASDBStore, analysis_map: IndexMap, side: AddSide | None = None,
    n_workers: int = 1,
) -> tuple[IndexMap, tuple[str, ...], np.ndarray]:
    """`shared_map` after a drop, and the ALIDs it removes: every off-panel row a dropped
    Analysis observes and no kept Analysis does (§6), less any the Increment holds, which
    stays, named by both releases (§7). A Dense row never leaves. And SOURCE's rows a kept
    Overflow association holds (`SplicePlan.kept_observed`)."""
    with closing(root.variant_axis(aliases=False)) as axis:
        n_shared = int(axis.n_variants)
        kept, dropped = rows_observed_by(root.path, analysis_map.old_to_new >= 0, n_shared,
                                         n_workers)
        dropped[np.load(dense_to_shared_path(root.path), mmap_mode="r")] = False
        pruned = np.flatnonzero(dropped & ~kept)
        found = axis.identity_by_indices(pruned, expect_space=release_spaces(root.path).variant)
        key = "cpra" if axis.keys_are_cpra else "alid"
        removed = tuple(str(a) for a in found[key])
    if side is not None and removed:
        held = increment_holds(side.path, removed)
        pruned, removed = pruned[~held], tuple(a for a, h in zip(removed, held, strict=True)
                                               if not h)
    keep = np.ones(n_shared, dtype=bool)
    keep[pruned] = False
    return IndexMap.keeping(keep), removed, kept


def rows_observed_by(
    path: Path, kept: np.ndarray, n_rows: int, n_workers: int
) -> tuple[np.ndarray, np.ndarray]:
    """Which shared rows a kept Analysis's Overflow segment holds, and which a dropped
    one's: two bitmaps marked from the whole of `variant_index`, read once in windows of
    whole chunks across ``n_workers`` forked workers, each window's segments marked as kept
    or dropped by ``kept`` (one flag per Analysis). The spec's `by_variant` index holds the
    same associations by row; read row by row it held planning for minutes on OGS-00011,
    and the windows read in one process took 146 s (#599)."""
    from opengwasdb.store.banded_pass import banded_pass

    ragged = release_arrays(path)["ragged"]
    offsets = np.asarray(ragged["offsets"][:], dtype=np.int64)
    total = int(offsets[-1])
    chunk = int(inner_chunk_of(ragged["variant_index"])[0])
    # Whole chunks, at most `_SEGMENT_READ` a window, and a window for each worker.
    step = max(chunk, min(_SEGMENT_READ, -(-total // max(1, n_workers))) // chunk * chunk)
    windows = [(lo, min(lo + step, total)) for lo in range(0, total, step)]
    observed = np.zeros(n_rows, dtype=bool), np.zeros(n_rows, dtype=bool)
    height = max((hi - lo for lo, hi in windows), default=0)
    work = _ObservedBy(str(path), offsets, kept, n_rows)
    for marks in banded_pass(work, windows, n_workers, what="the rows the drop prunes",
                             band_bytes=12 * height + 2 * n_rows, result_bytes=n_rows // 4):
        for side, packed in zip(observed, marks, strict=True):
            side |= np.unpackbits(packed, count=n_rows).view(bool)
    return observed


@dataclass(frozen=True)
class _ObservedBy(OpensOnce):
    """One window of `rows_observed_by`: its stretch of `variant_index`, read once, each
    segment's rows marked kept or dropped; the two bitmaps packed, to be ORed."""

    path: str
    offsets: np.ndarray
    kept: np.ndarray
    n_rows: int

    def band(self, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        sequence = self.opened(lambda: release_arrays(Path(self.path))["ragged"]["variant_index"])
        values = np.asarray(sequence[lo:hi], dtype=np.int64)
        marks = np.zeros(self.n_rows, dtype=bool), np.zeros(self.n_rows, dtype=bool)
        offsets = self.offsets
        first = int(np.searchsorted(offsets, lo, side="right")) - 1
        for analysis in range(first, int(np.searchsorted(offsets, hi, side="left"))):
            a, b = max(int(offsets[analysis]), lo), min(int(offsets[analysis + 1]), hi)
            marks[0 if self.kept[analysis] else 1][values[a - lo : b - lo]] = True
        return np.packbits(marks[0]), np.packbits(marks[1])


# ── the post steps' inputs: refused before anything is staged (§3, §4) ────────


_ClumpPins = dict[str, dict[str, dict[str, Any]]]


@dataclass(frozen=True)
class PostInputs:
    """The paths resolved against SOURCE's Clumps and each subset's list and policy."""

    ld_stores: dict[str, str] | None
    subsets: dict[str, SubsetInput]
    ld_stores_y: dict[str, str] | None = None
    ld_stores_mt: dict[str, str] | None = None
    clump_pins: _ClumpPins | None = None
    subset_lists: dict[str, VariantList] = field(default_factory=dict)
    cpra: CpraSpliceReferences | None = None
    #: SOURCE's recorded ancestry for its Unassigned Analyses' Clumps, kept by the splice.
    unassigned_as: str | None = None


def refuse_post_inputs(
    source: str | Path,
    ld_stores: Mapping[str, str | Path] | None,
    indexed_subsets: Mapping[str, SubsetInput] | None,
    *,
    ld_stores_y: Mapping[str, str | Path] | None = None,
    ld_stores_mt: Mapping[str, str | Path] | None = None,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
) -> PostInputs:
    """Require exactly SOURCE's reference maps and indexed subsets (§3, §4)."""
    root = open_store(Path(source))
    cpra = _open_reference_pair(root.manifest, byte_genome, dbsnp)
    recorded = _recorded_clumping(root)
    dense = recorded[0] if recorded is not None else None
    genome = _clumping_paths(dense, "ld_stores", ld_stores, "--ld-store", "LD Store")
    given_haploid = {HAPLOID_Y.chromosome: ld_stores_y, HAPLOID_MT.chromosome: ld_stores_mt}
    haploid = {
        h.chromosome: _clumping_paths(
            dense, h.key, given_haploid[h.chromosome], h.option, h.noun
        )
        for h in HAPLOID
    }
    pins = None
    if recorded is not None:
        pins = _resolve_clumping_identities(
            root.manifest.reference_assembly, recorded, genome, haploid
        )
    subsets = dict(indexed_subsets or {})
    return PostInputs(
        ld_stores=genome if recorded is not None else None,
        subsets=subsets,
        ld_stores_y=haploid[HAPLOID_Y.chromosome] or None,
        ld_stores_mt=haploid[HAPLOID_MT.chromosome] or None,
        clump_pins=pins,
        subset_lists=_pinned_subset_lists(root, subsets),
        cpra=cpra,
        unassigned_as=_recorded_unassigned_as(dense),
    )


def _recorded_unassigned_as(recorded: Mapping[str, Any] | None) -> str | None:
    """SOURCE's recorded ancestry for its Unassigned Analyses' Clumps; the step judges it."""
    return None if recorded is None else recorded.get(UNASSIGNED_AS)


def _open_reference_pair(
    manifest: StoreManifest, byte_genome: str | Path | None, dbsnp: str | Path | None,
) -> CpraSpliceReferences | None:
    try:
        return open_splice_references(manifest, byte_genome, dbsnp)
    except (OSError, ValueError) as exc:
        raise SpliceError(str(exc)) from exc


def _components(root: OpenGWASDBStore) -> tuple[OpenGWASDBStore, OpenGWASDBStore]:
    """A release's Dense grid and its Overflow, the two components its Clumps are in: a
    Dense release is both."""
    hybrid = root.manifest.primary_layout is PrimaryStorageLayout.HYBRID
    return (root.dense_component() if hybrid else root), root


def _declares_clumping(root: OpenGWASDBStore, *, role: str = "SOURCE") -> bool:
    declares = root.manifest.clumps is not None
    dense, _ = _components(root)
    if declares != (dense.manifest.clumps is not None):
        raise SpliceError(
            f"{root.path}: {role}'s Dense Component and Ragged Overflow disagree on Clumps "
            "declarations"
        )
    for component in (dense, root):
        tier = component.top_hit_tiers().by_key(TIER)
        if declares != (tier is not None and tier.has_clumps()):
            raise SpliceError(
                f"{component.path}: {role}'s Clumps declaration and 5e-8 group disagree"
            )
    return declares


def _recorded_clumping(
    root: OpenGWASDBStore, *, role: str = "SOURCE",
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Read the two Clumps configurations and check that they share ancestry keys."""
    if not _declares_clumping(root, role=role):
        return None
    dense, overflow = (_component_clump_attribute(c.path, role) for c in _components(root))
    for key in ("ld_stores", *(h.key for h in HAPLOID)):
        if _clump_map(dense, key, role).keys() != _clump_map(overflow, key, role).keys():
            raise SpliceError(
                f"{root.path}: {role}'s Dense Component and Ragged Overflow Clumps "
                f"record different ancestries in {key}"
            )
    if dense.get(UNASSIGNED_AS) != overflow.get(UNASSIGNED_AS):
        raise SpliceError(
            f"{root.path}: {role}'s Dense Component and Ragged Overflow Clumps record "
            f"different {UNASSIGNED_AS}: {dense.get(UNASSIGNED_AS)!r} and "
            f"{overflow.get(UNASSIGNED_AS)!r}"
        )
    return dense, overflow


def _clump_map(config: Mapping[str, Any], key: str, role: str = "SOURCE") -> dict[str, Any]:
    entries = config.get(key, {} if key != "ld_stores" else None)
    if not isinstance(entries, dict):
        raise SpliceError(f"{role}'s Clumps must record {key} as an object")
    return entries


def _component_clump_attribute(path: Path, role: str) -> dict[str, Any]:
    arrays = release_arrays(path)
    try:
        config = arrays["top_hits"]["p_5e_08"]["clumps"]["default"].attrs["clumps"]
    except KeyError as exc:
        raise SpliceError(f"{path}: {role} declares Clumps but lacks their configuration") from exc
    if not isinstance(config, dict):
        raise SpliceError(f"{path}: {role}'s Clumps configuration must be an object")
    return config


def _clumping_paths(
    recorded: Mapping[str, Any] | None, key: str,
    given: Mapping[str, str | Path] | None, option: str, noun: str,
) -> dict[str, str]:
    """Require the exact ancestry keys before opening the referenced Stores."""
    paths = {ancestry: str(path) for ancestry, path in (given or {}).items()}
    if recorded is None:
        if paths:
            raise SpliceError(f"{option} {', '.join(paths)}: the source has no Clumps")
        return paths
    _refuse_unmatched_ancestries(_clump_map(recorded, key).keys(), paths.keys(), option, noun)
    return paths


def _refuse_unmatched_ancestries(
    recorded: Set[str], given: Set[str], option: str, noun: str
) -> None:
    missing = sorted(recorded - given)
    if missing:
        need = " ".join(f"{option} {a}=PATH" for a in missing)
        raise SpliceError(f"the source's Clumps record {noun} inputs for {', '.join(missing)}; "
                          f"give {need}")
    extra = sorted(given - recorded)
    if extra:
        raise SpliceError(f"{option} {', '.join(extra)}: the source's Clumps mapped no "
                          f"{noun} for these ancestries")


def _resolve_clumping_identities(
    assembly: str, recorded: tuple[dict[str, Any], dict[str, Any]],
    genome: Mapping[str, str], haploid: Mapping[str, Mapping[str, str]],
) -> _ClumpPins:
    """Close every Store after resolving SOURCE's pins for the staged release's check."""
    try:
        with ExitStack() as stack:
            opened = open_ld_stores(genome, reference_assembly=assembly)
            stack.callback(close_ld_stores, opened)
            pins = {"ld_stores": _resolve_pins("ld_stores", "--ld-store", recorded, opened)}
            opened_haploid = open_all_haploid_ld_stores(
                haploid, opened, reference_assembly=assembly
            )
            stack.callback(close_haploid_ld_stores, opened_haploid)
            for h in HAPLOID:
                pins[h.key] = _resolve_pins(h.key, h.option, recorded, opened_haploid[h.chromosome])
            return pins
    except ClumpRefusal as exc:
        raise SpliceError(str(exc)) from exc


def _resolve_pins(
    key: str, option: str, recorded: tuple[dict[str, Any], dict[str, Any]],
    opened: Mapping[str, MappedLDStore],
) -> dict[str, dict[str, Any]]:
    pins = {}
    for ancestry, mapped in opened.items():
        _refuse_other_identity(key, option, recorded, mapped)
        pins[ancestry] = mapped.identity
    return pins


def _refuse_other_identity(
    key: str, option: str, recorded: tuple[dict[str, Any], dict[str, Any]], mapped: MappedLDStore
) -> None:
    """Compare both recorded pins with the Store's identity, without its path or row tallies."""
    ancestry = mapped.ancestry
    location = f"{option} {ancestry}={mapped.location}"
    dense, overflow = (config[key][ancestry] for config in recorded)
    if not isinstance(dense, dict) or not isinstance(overflow, dict):
        raise SpliceError(f"{location}: the source's Clumps hold no identity object for {ancestry}")
    differing = _identity_differences(dense, mapped.identity)
    if differing:
        raise SpliceError(
            f"{location} is not the Store the source's Clumps recorded for {ancestry}: "
            f"{', '.join(differing)} differ (ADR 0106 §4)"
        )
    differing = _identity_differences(overflow, mapped.identity)
    if differing:
        raise SpliceError(
            f"{location}: SOURCE's Dense Component and Ragged Overflow disagree on "
            f"{key} for {ancestry}: {', '.join(differing)} differ"
        )


def _identity_differences(recorded: Mapping[str, Any], identity: Mapping[str, Any]) -> list[str]:
    return [key for key, value in identity.items()
            if key != "location" and (key not in recorded or recorded[key] != value)]


def _require_destination_clump_pins(destination: Path, expected: _ClumpPins | None) -> None:
    """Validation alone can pass a release with all its Clumps removed."""
    recorded = _recorded_clumping(open_store(destination), role="DESTINATION")
    if expected is None:
        if recorded is not None:
            raise SpliceError(f"{destination}: DESTINATION declares Clumps but SOURCE has none")
        return
    if recorded is None:
        raise SpliceError(f"{destination}: SOURCE carries Clumps, but DESTINATION declares none")
    for config in recorded:
        for key, identities in expected.items():
            _require_destination_clump_map(
                destination, key, _clump_map(config, key, "DESTINATION"), identities
            )


def _require_destination_clump_map(
    destination: Path, key: str, recorded: Mapping[str, Any],
    expected: Mapping[str, Mapping[str, Any]],
) -> None:
    if recorded.keys() != expected.keys():
        raise SpliceError(f"{destination}: DESTINATION and SOURCE record different ancestries "
                          f"in {key}")
    for ancestry, identity in expected.items():
        entry = recorded[ancestry]
        if not isinstance(entry, dict):
            raise SpliceError(f"{destination}: DESTINATION's {key} has no identity for {ancestry}")
        differing = _identity_differences(entry, identity)
        if differing:
            raise SpliceError(
                f"{destination}: DESTINATION's {key} for {ancestry} differs from SOURCE on "
                f"{', '.join(differing)}"
            )


def _require_destination_post_steps(destination: Path, inputs: PostInputs) -> None:
    _require_destination_clump_pins(destination, inputs.clump_pins)
    _require_destination_subsets(destination, inputs)


def _require_destination_subsets(destination: Path, inputs: PostInputs) -> None:
    """Added-only proof must hold the rebuilt subsets to SOURCE's pins too."""
    grid = _components(open_store(destination))[0].path
    held = _held_subsets(grid)
    if held.keys() != inputs.subsets.keys():
        raise SpliceError(
            f"{destination}: Indexed Variant Subsets differ from SOURCE "
            f"(expected {sorted(inputs.subsets)}, found {sorted(held)})"
        )
    where = f"{destination}: Indexed Variant Subset"
    for name, subset in held.items():
        attrs = dict(subset.attrs)
        listing = inputs.subset_lists[name]
        if attrs.get("input_sha256") != listing.sha256:
            raise SpliceError(
                f"{where} {name} records input_sha256 {attrs.get('input_sha256')!r}, "
                f"expected {listing.sha256}"
            )
        _refuse_policy(name, inputs.subsets[name].overflow_only, attrs, where=where)
        resolved = resolve_variant_list(grid, listing.alids)
        if "variant_index" not in subset or not np.array_equal(
            subset["variant_index"][:], resolved.variant_index
        ):
            raise SpliceError(f"{where} {name}'s variant_index differs from the pinned ALIDs")


def _pinned_subset_lists(
    root: OpenGWASDBStore, given: Mapping[str, SubsetInput],
) -> dict[str, VariantList]:
    """Keep each parsed list after verifying its identity against SOURCE (§4)."""
    from opengwasdb.layouts.dense.indexed_subsets import read_variant_list

    held = _held_subsets(_components(root)[0].path)
    _refuse_unmatched_subsets(sorted(held), sorted(given))
    verified = {}
    for name, subset in held.items():
        attrs = dict(subset.attrs)
        _refuse_policy(name, given[name].overflow_only, attrs)
        listed = read_variant_list(
            given[name].variant_list, format_version=root.manifest.format_version,
        )
        if listed.sha256 != attrs["input_sha256"]:
            raise SpliceError(
                f"--indexed-subset {name}: {given[name].variant_list} has sha256 "
                f"{listed.sha256}, not the input_sha256 {attrs['input_sha256']} the subset "
                "recorded when it was built"
            )
        verified[name] = listed
    return verified


def _refuse_policy(
    name: str, given: str, attrs: Mapping[str, Any], *, where: str = "--indexed-subset",
) -> None:
    """Refuse an overflow-only policy that is not one, or that could not have built the
    subset SOURCE holds, naming the subset."""
    from opengwasdb.layouts.dense.indexed_subsets import OverflowOnlyPolicy

    try:
        policy = OverflowOnlyPolicy(given)
    except ValueError as exc:
        raise SpliceError(
            f"{where} {name}: overflow-only policy {given!r} is not one of "
            f"{', '.join(p.value for p in OverflowOnlyPolicy)}"
        ) from exc
    if policy is OverflowOnlyPolicy.REFUSE and int(attrs.get("overflow_only_count", 0)):
        raise SpliceError(
            f"{where} {name}: policy refuse, but the subset was built skipping "
            f"{attrs['overflow_only_count']} overflow-only ALIDs, so it was not built so"
        )


def _refuse_unmatched_subsets(held: list[str], given: list[str]) -> None:
    missing = [name for name in held if name not in given]
    if missing:
        raise SpliceError(
            "the source carries Indexed Variant Subset(s) the splice must rebuild; give "
            + " ".join(f"--indexed-subset {n}=LIST,POLICY" for n in missing)
        )
    extra = [name for name in given if name not in held]
    if extra:
        raise SpliceError(f"--indexed-subset {', '.join(extra)}: the source carries no such subset")


# ── the surgery: written for both directions and any Store Encoding (§4, §11) ─


def rekey_ordinal_table(
    index: Any, value: Any, offsets: np.ndarray, new_offsets: np.ndarray, analysis_map: IndexMap
) -> tuple[np.ndarray, np.ndarray]:
    """An Overflow exact-value table re-keyed by ordinal (spec §11): an entry of a kept
    segment moves with its segment, a dropped segment's entries leave."""

    def rekey(old: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        segment = np.searchsorted(offsets, old, side="right") - 1
        mapped = analysis_map.old_to_new[segment]
        kept = mapped >= 0
        return new_offsets[mapped[kept]] + (old[kept] - offsets[segment[kept]]), kept

    return _rekeyed(index, value, rekey)


def _rekeyed(index: Any, value: Any, rekey: Any) -> tuple[np.ndarray, np.ndarray]:
    """`index` and `value` streamed through `rekey(old) -> (new keys, kept mask)`, in
    `_TABLE_READ` slices, into one preallocated output: a table is written whole (its one
    shard holds it all), so it is held once, never twice (1.16e9 entries on OGS-00011)."""
    n = int(index.shape[0])
    keys, values = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.float32)
    cursor = 0
    for lo in range(0, n, _TABLE_READ):
        hi = min(lo + _TABLE_READ, n)
        new, kept = rekey(np.asarray(index[lo:hi], dtype=np.int64))
        keys[cursor : cursor + len(new)] = new
        values[cursor : cursor + len(new)] = np.asarray(value[lo:hi], dtype=np.float32)[kept]
        cursor += len(new)
    return keys[:cursor], values[:cursor]


def kept_offsets(offsets: np.ndarray, analysis_map: IndexMap) -> np.ndarray:
    """The CSR offsets of the kept segments, in their new order."""
    kept = analysis_map.kept
    lengths = offsets[kept + 1] - offsets[kept]
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


def carry_segments(
    source: Path, staged: Path, name: str, offsets: np.ndarray, analysis_map: IndexMap,
    *, mapped: np.ndarray | None = None, length: int | None = None, n_workers: int = 1,
) -> Any:
    """Write the kept Overflow segments of SOURCE's sequence `name` as the staged
    release's, in their new order, in windows of whole output shards across ``n_workers``
    forked workers (`_SegmentCarry`); `mapped` maps each value (a `variant_index` through
    `shared_map`), else the codes are carried as stored. `length`, for an add, is the new
    sequence's: what follows the kept segments is the caller's. Returns the staged array."""
    from opengwasdb.store.banded_pass import banded_pass

    array = release_arrays(source)["ragged"][name]
    new_offsets = kept_offsets(offsets, analysis_map)
    total = int(new_offsets[-1])
    group = store_arrays.open_group_for_write(staged / "data.zarr" / "ragged", "a")
    target = store_arrays.create_array(
        group, name, ArrayRole.ASSOCIATION_SEQUENCE, shape=(total if length is None else length,),
        dtype=array.dtype, fill_value=array.fill_value,
        compressor=store_arrays.compressor_of(array), overwrite=True,
    )
    step = shard_windows_step(target, total, n_workers, _SEGMENT_READ)
    windows = [(lo, min(lo + step, total)) for lo in range(0, total, step)]
    work = _SegmentCarry(str(source), str(staged), name, offsets, new_offsets, analysis_map,
                         mapped)
    per_value = 2 * array.dtype.itemsize + (8 if mapped is not None else 0)
    for _ in banded_pass(work, windows, n_workers, what=f"the Overflow's `{name}` carried",
                         band_bytes=per_value * step):
        pass
    return target


@dataclass(frozen=True)
class _SegmentCarry(OpensOnce):
    """One window of `carry_segments`: the new sequence's `[lo, hi)`, read from the kept
    segments it spans and written whole, its shards no other window's."""

    source: str
    staged: str
    name: str
    offsets: np.ndarray
    new_offsets: np.ndarray
    analysis_map: IndexMap
    mapped: np.ndarray | None

    def band(self, lo: int, hi: int) -> None:
        source, target = self.opened(self._open)
        values = _gather_segments(source, self.offsets, self.new_offsets, self.analysis_map,
                                  lo, hi)
        target[lo:hi] = values if self.mapped is None else self.mapped[values].astype(
            target.dtype)

    def _open(self) -> tuple[Any, Any]:
        group = store_arrays.open_group_for_write(Path(self.staged) / "data.zarr" / "ragged",
                                                  "a")
        return release_arrays(Path(self.source))["ragged"][self.name], group[self.name]


def _gather_segments(
    source: Any, offsets: np.ndarray, new_offsets: np.ndarray, analysis_map: IndexMap,
    out_lo: int, out_hi: int,
) -> np.ndarray:
    """The new sequence's `[out_lo, out_hi)`, read from the kept segments it spans."""
    kept = analysis_map.kept
    parts = []
    for new in analyses_spanning(new_offsets, out_lo, out_hi, len(kept)):
        seg_lo, seg_hi = max(out_lo, int(new_offsets[new])), min(out_hi, int(new_offsets[new + 1]))
        old = int(offsets[kept[new]]) + seg_lo - int(new_offsets[new])
        parts.append(np.asarray(source[old : old + seg_hi - seg_lo]))
    return np.concatenate(parts) if parts else np.empty(0, dtype=source.dtype)


# ── the components, rewritten through the maps ────────────────────────────────


def _splice_dense(
    plan: SplicePlan, source: Path, staged: Path, share: ExceptionShare | None = None,
    n_workers: int = 1,
) -> DenseSurgery:
    """The Dense Component's planes (column surgery), `n` grid and exact-value tables
    (re-keyed), with an add's columns after the kept (`AddedDense`), in one banded pass
    (`splice_dense`); its per-Analysis arrays filtered. Per-variant arrays are carried: the
    Dense axis is fixed by the build's inputs (§2); but for the EAF Baselines a Dense add
    fills (ADR 0125 §4). A drop from a Dense release, whose rows all stay, counts those it
    leaves with no observed cell."""
    src, share = release_arrays(plan.grid(source)), share or ExceptionShare.none(
        len(plan.added_ids))
    added = None if plan.add is None else _added_dense(
        plan, open_store(plan.grid(source)).manifest.encoding, share)
    _carry_dense_others(plan, src, staged, added)
    analysis_map = plan.analysis_map
    maps = DenseMaps(analysis_map.kept, analysis_map.old_to_new, analysis_map.n_before,
                     plan.n_analyses_after)
    surgery: DenseSurgery = _as_refusal(lambda: splice_dense(
        plan.grid(source), plan.grid(staged), maps, added=added, grid=spliced_columns(plan),
        share=share, n_workers=n_workers,
        count_unobserved=bool(plan.dropped) and not plan.hybrid))
    return surgery


def _carry_dense_others(plan: SplicePlan, src: Any, staged: Path, added: AddedDense | None
                        ) -> None:
    """The Dense arrays the pass does not write, carried or filtered (`_carry_other`); an
    Increment table SOURCE's plan has no place for is refused before the pass begins."""
    dst = store_arrays.open_group_for_write(plan.grid(staged) / "data.zarr", "a")
    if plan.eaf_baseline is not None:
        _write_baseline(src[EAF_BASELINE], dst, plan.eaf_baseline)
    for name in _dense_arrays(src):
        role = store_arrays.role_for_array_path(name)
        if name in _EXACT_TABLES and added is not None and name not in added.made:
            _as_refusal(added.entries, name, 0, 0)
        if role in PLANE_ROLES or name in _EXACT_TABLES:
            continue
        _carry_other(name, src[name], role, dst, plan.analysis_map, plan.added_se_coefficients)


def _write_baseline(held: Any, group: Any, values: np.ndarray) -> None:
    """The filled EAF Baseline over the copied one, stored as SOURCE stores its own."""
    store_arrays.create_array(
        group, EAF_BASELINE, ArrayRole.PER_VARIANT, data=values.astype(held.dtype),
        dtype=held.dtype, fill_value=held.fill_value,
        compressor=store_arrays.compressor_of(held), inner_chunk=held.chunks,
        shards=held.shards, overwrite=True,
    )


def _dense_arrays(src: Any) -> list[str]:
    """The Dense arrays besides the `n` grid, which the pass writes with the planes."""
    return sorted(set(src.array_keys()) - {N_GRID_ARRAY})


def _value_name(index_name: str) -> str:
    return _EXACT_TABLES[index_name].value_name


def _write_table(
    group: Any, index_name: str, keys: np.ndarray, values: np.ndarray, role: Any
) -> None:
    """`keys` and `values` are `_rekeyed`'s int64 and float32 buffers, written as they are:
    no copy, so the table is held once (ADR 0112 §13)."""
    write_exact_table(_EXACT_TABLES[index_name](index=keys, value=values), group, role=role)


def _carry_other(name: str, array: Any, role: Any, group: Any, analysis_map: IndexMap,
                 appended: np.ndarray | None = None) -> None:
    """An array that is neither a plane nor an index table: a per-Analysis one is filtered,
    a value table goes with its index, a per-variant one is carried; anything else is
    refused, never copied unexamined. `se_coefficients` (a residual `se`'s) keeps the kept
    rows byte for byte, and an add's `appended` rows follow them (§4, ruling 10)."""
    roles = ArrayRole
    if role is roles.SE_COEFFICIENTS:
        rows = np.asarray(array[:])[analysis_map.kept]
        if appended is not None:
            rows = np.concatenate([rows, np.asarray(appended, dtype=array.dtype)])
        store_arrays.create_array(
            group, name, role, data=rows, dtype=array.dtype,
            compressor=store_arrays.compressor_of(array), overwrite=True,
        )
        return
    if name in {t.value_name for t in _EXACT_TABLES.values()}:
        return
    if role in (roles.PER_VARIANT, roles.DENSE_ON_PANEL):
        return
    raise SpliceError(f"the Dense grid's {name}: splice does not know how to carry it")


@dataclass(frozen=True)
class _Overflow:
    """One splice's Overflow surgery: SOURCE's CSR, the staged group, the offsets before
    and after, where the kept segments end, and an add's segments (`AddedOverflow`)."""

    plan: SplicePlan
    src: Any
    dst: Any
    offsets: np.ndarray
    new_offsets: np.ndarray
    kept_total: int
    added: AddedOverflow | None
    staged: Path
    n_workers: int


def _splice_overflow(
    plan: SplicePlan, source: Path, staged: Path, share: ExceptionShare | None = None,
    n_workers: int = 1,
) -> int:
    """The Overflow CSR (segment surgery), an add's segments after the kept, and its
    tables and per-variant baseline (§4); returns its association count."""
    src = release_arrays(source)["ragged"]
    dst = store_arrays.open_group_for_write(staged / "data.zarr" / "ragged", "a")
    offsets = np.asarray(src["offsets"][:], dtype=np.int64)
    new_offsets = kept_offsets(offsets, plan.analysis_map)
    added = None if plan.add is None or plan.increment_map is None else AddedOverflow(
        plan.add.path, open_store(source).manifest.encoding, plan.increment_map, plan.n_kept,
        share or ExceptionShare.none(len(plan.added_ids)), plan.added_se_coefficients,
    )
    surgery = _Overflow(plan, src, dst, offsets,
                        new_offsets if added is None else added.offsets_after(new_offsets),
                        int(new_offsets[-1]), added, staged, n_workers)
    for name in sorted(src.array_keys(), key=_overflow_order):
        if name != "n":  # `splice_plane`, below, from the segments that hold N
            _splice_overflow_array(surgery, name)
    splice_plane(plan, staged, offsets, surgery.new_offsets, n_workers=n_workers,
                 segment_read=_SEGMENT_READ)
    total = int(surgery.new_offsets[-1])
    dst.attrs.update({"n_analyses": plan.n_analyses_after, "n_associations": total})
    return total


def _overflow_order(name: str) -> tuple[int, str]:
    """The order the Overflow's arrays are written in: `offsets`, `variant_index`, then
    the per-variant baseline (a row's holders are read from the spliced `variant_index`),
    the other sequences (an added `eaf` is coded against that baseline), then the tables
    (an added `eaf`'s exceptions are its coding's)."""
    role = store_arrays.role_for_array_path(f"ragged/{name}")
    rank = {"offsets": 0, "variant_index": 1}.get(name)
    if rank is None:
        ranks = {ArrayRole.RAGGED_PER_VARIANT: 2, ArrayRole.ASSOCIATION_SEQUENCE: 3}
        rank = ranks.get(role, 4 if name in _EXACT_TABLES else 5) if role is not None else 5
    return rank, name


def _splice_overflow_array(surgery: _Overflow, name: str) -> None:
    roles = ArrayRole
    plan, array = surgery.plan, surgery.src[name]
    role = store_arrays.role_for_array_path(f"ragged/{name}")
    if name == "offsets":
        store_arrays.create_array(
            surgery.dst, name, ArrayRole.ASSOCIATION_OFFSETS, data=surgery.new_offsets,
            dtype=array.dtype, compressor=store_arrays.compressor_of(array), overwrite=True,
        )
    elif role is roles.ASSOCIATION_SEQUENCE:
        _splice_sequence(surgery, name, array)
    elif name in _EXACT_TABLES:
        keys, values = rekey_ordinal_table(array, surgery.src[_value_name(name)],
                                           surgery.offsets, surgery.new_offsets,
                                           plan.analysis_map)
        if surgery.added is not None:
            more = _as_refusal(surgery.added.entries, name, surgery.kept_total)
            keys, values = np.concatenate([keys, more[0]]), np.concatenate([values, more[1]])
        _write_table(surgery.dst, name, keys, values, role)
    elif role is roles.RAGGED_PER_VARIANT:
        _remap_overflow_per_variant(surgery, name, array, role)
    else:
        _carry_other(name, array, role, surgery.dst, plan.analysis_map,
                     plan.added_se_coefficients)


def _splice_sequence(surgery: _Overflow, name: str, array: Any) -> None:
    """One association sequence: the kept segments in their new order, `variant_index`
    through `shared_map`, on the surgery's workers; then an add's, coded under SOURCE's
    plan."""
    plan = surgery.plan
    target = carry_segments(
        plan.source, surgery.staged, name, surgery.offsets, plan.analysis_map,
        mapped=plan.shared_map.old_to_new if name == "variant_index" else None,
        length=int(surgery.new_offsets[-1]), n_workers=surgery.n_workers,
    )
    if surgery.added is not None:
        baseline = (np.asarray(surgery.dst["eaf_baseline"][:], dtype=np.float32)
                    if "eaf_baseline" in surgery.dst else None)
        target[surgery.kept_total:] = surgery.added.values(
            name, surgery.kept_total, baseline).astype(array.dtype)


def _remap_overflow_per_variant(surgery: _Overflow, name: str, array: Any, role: Any) -> None:
    """A per-shared-row Overflow array moved through `shared_map`; the baseline as
    `_spliced_overflow_baseline` makes it."""
    plan = surgery.plan
    if name == "eaf_baseline":
        values = _spliced_overflow_baseline(plan, surgery.src, surgery.added)
    else:
        values = scatter_onto_axis(np.asarray(array[:]), plan.shared_map.old_to_new,
                                   plan.n_variants_after, np.nan)
    store_arrays.create_array(
        surgery.dst, name, role, data=values.astype(array.dtype), dtype=array.dtype,
        compressor=store_arrays.compressor_of(array), overwrite=True,
    )


def _spliced_overflow_baseline(
    plan: SplicePlan, src: Any, added: AddedOverflow | None
) -> np.ndarray:
    """The spliced Overflow `eaf_baseline`: SOURCE's moved through `shared_map`; NaN on a
    row no kept Overflow association holds, as a build leaves it; and an add's rows SOURCE
    left without one take the Increment's (§4, `AddedOverflow.baseline`). Read from SOURCE
    alone, so the plan's SE fit sees the baseline the surgery writes (ruling 10)."""
    mapped = plan.shared_map.old_to_new
    values = scatter_onto_axis(np.asarray(src["eaf_baseline"][:]), mapped,
                               plan.n_variants_after, np.nan)
    observed = _kept_observed(plan)
    if added is not None:
        return added.baseline(values, observed)
    values[~observed] = np.nan
    return values


def _kept_observed(plan: SplicePlan) -> np.ndarray:
    """Which spliced rows a kept Overflow association holds: the plan's bitmap over
    SOURCE's axis (`SplicePlan.kept_observed`, marked in its one read of `variant_index`),
    moved through `shared_map`; never the sequence loaded, gathered and sorted again (#599:
    881M rows as int64 on OGS-00011, twice a splice)."""
    if plan.kept_observed is None:
        raise SpliceError("the plan holds no kept Overflow rows (`kept_observed`)")
    observed = np.zeros(plan.n_variants_after, dtype=bool)
    observed[plan.shared_map.old_to_new[np.flatnonzero(plan.kept_observed)]] = True
    return observed


def _write_shared_axis(
    plan: SplicePlan, source: Path, staged: Path, cpra: CpraSpliceReferences | None,
    n_workers: int = 1,
) -> dict[str, Any] | None:
    """Rewrite the root axis and its Dense Component's map through shared_map (§4)."""
    if cpra is not None:
        provenance = _write_cpra_splice_axis(plan, staged, cpra, n_workers)
    else:
        if plan.add is None:
            _write_legacy_drop_axis(plan, source, staged)
        else:
            _write_union_axis(plan, staged)
        provenance = None
    dense_to_shared = np.load(dense_to_shared_path(source))
    np.save(dense_to_shared_path(staged),
            plan.shared_map.old_to_new[dense_to_shared].astype(dense_to_shared.dtype))
    return provenance


def _write_cpra_splice_axis(
    plan: SplicePlan, staged: Path, cpra: CpraSpliceReferences, n_workers: int = 1,
) -> dict[str, Any]:
    from opengwasdb.variants.dbsnp import DbsnpError

    if plan.add is None:
        cpras, origins = _kept_cpra_rows(plan)
    else:
        assert plan.increment_map is not None
        merged = planned_cpra_union(plan)
        if tuple(merged.changes) != plan.name_changes:
            raise SpliceError("the source_cpra changes at the merge differ from the plan")
        cpras, origins = merged.keys, merged.origins
    try:
        return write_cpra_axis(staged, cpras, origins, cpra.naming, n_workers)
    except DbsnpError as exc:
        raise SpliceError(str(exc)) from exc


def _kept_cpra_rows(plan: SplicePlan) -> tuple[list[str], list[str | None]]:
    keys: list[str] = []
    origins: list[str | None] = []
    mapped = plan.shared_map.old_to_new
    with closing(open_store(plan.source).variant_axis(aliases=False)) as axis:
        for record in axis.records():
            if mapped[record.variant_index] >= 0:
                keys.append(str(record["cpra"]))
                origins.append(record["source_cpra"])
    if len(keys) != plan.n_variants_after:
        raise SpliceError(f"{plan.source}: shared axis does not hold the planned kept rows")
    return keys, origins


def _write_legacy_drop_axis(plan: SplicePlan, source: Path, staged: Path) -> None:
    """A drop changes no name: each kept legacy row keeps its rsID and source_alid (§7)."""
    from opengwasdb.variants.axis import alid_record, write_variant_axis
    from opengwasdb.variants.normalise import CanonicalVariant

    mapped = plan.shared_map.old_to_new
    variants: list[CanonicalVariant] = []
    rsids: dict[str, str] = {}
    source_alids: list[str | None] = []
    with closing(open_store(source).variant_axis(aliases=False)) as axis:
        for any_record in axis.records():
            record = alid_record(any_record)
            if mapped[record.variant_index] < 0:
                continue
            variants.append(CanonicalVariant(record.chromosome, record.position,
                                             record.effect_allele, record.other_allele))
            if record.rsid:
                rsids[record.alid] = record.rsid
            source_alids.append(record.source_alid)
    if len(variants) != plan.shared_map.n_after:
        raise SpliceError(f"{source}: the shared axis read {len(variants)} kept rows, the map "
                          f"{plan.shared_map.n_after}")
    write_variant_axis(staged, variants, rsids, source_alids)
    if plan.source_collisions is not None:
        kept_record(plan.source_collisions, mapped).write(staged)


def _write_union_axis(plan: SplicePlan, staged: Path) -> None:
    """The union axis, named at the merge (§7); its changes are the plan's, refused or
    listed before anything was staged, and must come out the same: from each input's
    dispute record as the splice first read it (`InputManifests.release`)."""
    from opengwasdb.variants.axis import write_variant_axis

    assert plan.add is not None and plan.increment_map is not None
    union = UnionAxis(plan.shared_map.old_to_new, plan.increment_map, plan.n_variants_after,
                      plan.added_alids)
    theirs, mine = plan.source_collisions, plan.increment_collisions
    assert mine is not None
    source, increment = (held.release() for held in plan.inputs)
    merged = _as_refusal(lambda: merge_axes(
        plan.source, plan.add.path, union, disputed=recorded_disputes(increment),
        source_disputed=source_disputes(source),
        refuse=plan.add.pins.values["rsid_conflict_policy"] == "refuse",
        collisions=(theirs, mine),
    ))
    if tuple(merged.changes) != plan.name_changes:
        raise SpliceError("the names at the merge differ from the plan's; nothing is written "
                          "that the plan did not list")
    write_variant_axis(staged, merged.variants, merged.rsids, merged.source_alids)
    spliced_record(theirs, mine, plan.shared_map.old_to_new, plan.increment_map,
                   merged.collided).write(staged)


def _splice_rho(plan: SplicePlan, source: Path, staged: Path, n_workers: int) -> None:
    """The Rho Matrix's kept pairs, re-packed byte for byte, never re-estimated (§4), with
    its kept Overflow-only Analyses renumbered (`plan_splice` refused one it cannot carry);
    an add's pairs estimated from the spliced planes at the matrix's thinned rows and
    appended, its Overflow-only Analyses recorded (`rho.estimate_added_pairs`), on the
    splice's ``n_workers``, each pool capped by memory as on the command (#599)."""
    from opengwasdb.layouts.dense.rho import write_rho_group

    if not plan.has_rho:
        return
    rho = release_arrays(plan.grid(source))["rho"]
    attrs = dict(rho.attrs)
    pairs = kept_pairs(plan.analysis_map)
    thinned = np.asarray(rho["variant_index"][:])
    values, n_null = np.asarray(rho["rho"][:])[pairs], np.asarray(rho["n_null"][:])[pairs]
    overflow_only = None if plan.rho_overflow_only is None else list(plan.rho_overflow_only)
    if plan.add is not None:
        new, new_n, alone = _added_pairs(plan, staged, thinned, attrs, n_workers)
        values = np.concatenate([values.astype(np.float64), new])
        n_null = np.concatenate([n_null.astype(np.int64), new_n])
        if overflow_only is not None:
            overflow_only += [i for i in alone if i >= plan.n_kept]
    write_rho_group(
        plan.grid(staged), values, n_null, thinned,
        z_thresh=attrs["z_thresh"], min_nulls=attrs["min_nulls"], window_bp=attrs["window_bp"],
        n_analyses=plan.n_analyses_after, overflow_only=overflow_only,
    )


def _added_pairs(
    plan: SplicePlan, staged: Path, thinned: np.ndarray, attrs: Mapping[str, Any],
    n_workers: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The pairs an added Analysis is in, estimated from the spliced planes on
    ``n_workers``."""
    from opengwasdb.layouts.dense.rho import estimate_added_pairs

    return estimate_added_pairs(staged, thinned, plan.n_kept, z_thresh=attrs["z_thresh"],
                                min_nulls=attrs["min_nulls"], n_workers=n_workers)


def kept_pairs(analysis_map: IndexMap) -> np.ndarray:
    """The packed positions of the kept pairs, in the new triangle's order (`rho.py`'s
    `packed_pairs` and `packed_pair_index`)."""
    kept = analysis_map.kept.astype(np.int64)
    rows, cols = packed_pairs(len(kept))
    return packed_pair_index(kept[rows], kept[cols])


def _splice_quality(plan: SplicePlan, staged: Path) -> None:
    """Write the staged release's `index.sqlite`: the source's `completion_quality`, read
    through the Store Reader, with the dropped rows removed and the kept renumbered (§4),
    by the rewrite's writer (`write_completion_quality`). The copy left the file out.
    A row is a block's attempts (#362), so no count is restated from the rows. The table keeps
    SOURCE's columns, by name: the plan found each in the Increment's as SOURCE defines it
    (`_refuse_quality_tables`)."""
    schema, rows = _quality_rows(plan.grid(plan.source))
    added_rows: list[tuple[Any, ...]] = []
    if plan.add is not None:
        grid = plan.grid(plan.add.path)
        held = list(_quality_table(grid))
        at = [held.index(name) for name in _quality_table(plan.grid(plan.source))]
        added_rows = [tuple(row[i] for i in at) for row in _quality_rows(grid)[1]]
    mapped = plan.analysis_map.old_to_new

    def renumber(columns: list[str], rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
        at = columns.index("analysis_index")
        kept = [(*row[:at], int(mapped[row[at]]), *row[at + 1 :])
                for row in rows if mapped[row[at]] >= 0]
        return kept + [(*row[:at], plan.n_kept + int(row[at]), *row[at + 1 :])
                       for row in added_rows]

    write_completion_quality(plan.grid(staged) / INDEX_FILENAME, schema, rows, edit=renumber)


def _quality_table(grid: Path) -> dict[str, tuple[Any, ...]]:
    """A grid's `completion_quality` columns and their definitions, in its rows' order;
    refused where no completion writes such a table: none at all, a CHECK, a hidden or
    generated column, or one audit column without the other (spec §12.2)."""
    from opengwasdb.index.release_index import ReleaseIndex

    with ReleaseIndex(grid) as index:
        columns, checked = index.completion_quality_definitions(), index.completion_quality_checks()
    if not columns:
        raise _no_quality_table(grid)
    if checked or any(definition[-1] for definition in columns.values()):
        raise SpliceError(f"{grid / INDEX_FILENAME}: completion_quality has a CHECK, or a "
                          "hidden or generated column, which no completion writes")
    if len(_AUDIT_COLUMNS & set(columns)) == 1:
        raise SpliceError(f"{grid / INDEX_FILENAME}: completion_quality holds one of "
                          f"{N_OBSERVED} and {R2_PRED_SCORING} without the other (spec §12.2)")
    return columns


def _refuse_quality_tables(source: Path, increment: Path | None = None) -> None:
    """Refuse, before the plan reads a plane, a `completion_quality` the splice could not
    write: SOURCE's, which the spliced table keeps, or an Increment's that does not define
    each of its columns as it does. A SOURCE completed before #587 has neither audit column,
    and the added rows' are left out with a warning: no value would be true of its own rows,
    and a table holds both for every row or neither (spec §12.2)."""
    held = _quality_table(source)
    if increment is None:
        return
    added = _quality_table(increment)
    extra = set(added) - set(held)
    differing = sorted(name for name in held if added.get(name) != held[name])
    if differing or extra not in (set(), _AUDIT_COLUMNS):
        raise SpliceError(
            f"{increment / INDEX_FILENAME}: its completion_quality cannot be joined to "
            f"SOURCE's: it lacks or defines otherwise {differing}, and adds {sorted(extra)} "
            "(ADR 0112 §4)")
    if extra:
        log.warning("SOURCE was completed before completion_quality recorded %s, so the added "
                    "Analyses' are left out of the spliced table", " and ".join(sorted(extra)))


def _no_quality_table(grid: Path) -> SpliceError:
    return SpliceError(
        f"{grid / INDEX_FILENAME} holds no completion_quality, which a "
        "Reference-Completed release holds; its counts cannot be restated")


def _quality_rows(grid: Path) -> tuple[list[str], list[tuple[Any, ...]]]:
    """A grid's `completion_quality`, read through the Store Reader; refused where it
    holds none, as a Reference-Completed release does."""
    from opengwasdb.index.release_index import ReleaseIndex

    with ReleaseIndex(grid) as index:
        schema, rows = index.completion_quality_copy()
    if not schema:
        raise _no_quality_table(grid)
    return schema, rows


def _splice_analyses(plan: SplicePlan, staged: Path) -> AnalysesTable:
    """`analyses.tsv` with the kept rows renumbered and an add's rows after them, each with
    its own EAF-orientation evidence (§3); counts are recounted later (§4). A column
    SOURCE carries and the Increment does not is left blank for its post step to fill.
    Optional metadata is kept from whichever side records it, the other side's rows blank,
    which is what an absent column means: unmeasured, never zero (ADRs 0123/0124)."""
    table = _analyses_in_order(open_store(plan.source))
    kept_rows = [table.rows[int(old)] for old in plan.analysis_map.kept]
    fieldnames = list(table.fieldnames)
    if plan.reference_n_fill is not None:
        assert plan.add is not None, "only an add fills the reference N"
        fieldnames = spliced_fieldnames(fieldnames, plan.add.table.fieldnames)
        kept_rows = [{**row, COMPLETION_REFERENCE_N: filled_value(row)} for row in kept_rows]
    fieldnames = _with_optional_columns(fieldnames, plan)
    added = () if plan.add is None else plan.add.table.rows
    rows = []
    for new, source_row in enumerate([*kept_rows, *added]):
        row = {name: source_row.get(name, "") for name in fieldnames}
        row["analysis_index"] = str(new)
        rows.append(row)
    kept = AnalysesTable(fieldnames=tuple(fieldnames), rows=tuple(rows))
    write_analyses(staged / "analyses.tsv", kept)
    return kept


def _with_optional_columns(fieldnames: list[str], plan: SplicePlan) -> list[str]:
    """Take optional metadata from whichever side records it, preserving its position."""
    if plan.add is None:
        return fieldnames
    for column in SPLICE_OPTIONAL_COLUMNS:
        if column in plan.add.table.fieldnames and column not in fieldnames:
            fieldnames = spliced_fieldnames(fieldnames, plan.add.table.fieldnames, column)
    return fieldnames


# ── the manifests and the lineage entry (§4, §9) ─────────────────────────────


def lineage_entry(plan: SplicePlan, *, reason: str | None, at: str) -> dict[str, Any]:
    """The `provenance.lineage` entry a splice appends (spec §2b). `source_record` holds
    only the attested facts the splice used (§9): a drop uses none (§12)."""
    return {
        "source_release_id": plan.source_release_id,
        "source_fingerprint": plan.source_fingerprint,
        "increment_release_id": None if plan.add is None else plan.add.release_id,
        "added": list(plan.added_ids),
        "dropped": list(plan.dropped),
        "n_analyses_before": plan.analysis_map.n_before,
        "n_analyses_after": plan.n_analyses_after,
        "source_record": None if plan.add is None else plan.add.pins.lineage_record(),
        "se_fit": None if plan.added_se is None else plan.added_se.record(),
        **({} if plan.reference_n_fill is None else {
            COMPLETION_REFERENCE_N: reference_n_lineage(plan.reference_n_fill)}),
        **plan.added_lineage,
        "reason": reason,
        "at": at,
        "tool": TOOL,
        "opengwasdb_version": __version__,
        "opengwasdb_git_hash": installed_commit(),
    }


@dataclass(frozen=True)
class _Counts:
    """The new release's counts that its manifests restate."""

    n_overflow: int
    missing_off_panel: int | None
    imputed: int | None
    failed_dropped: int | None
    #: The Increment's own `n_missing_imputation_failed` (an add), else 0.
    failed_added: Any = 0


def _stamp_manifests(
    plan: SplicePlan, staged: Path, release_id: str, entry: dict[str, Any], counts: _Counts,
    dbsnp_provenance: dict[str, Any] | None,
) -> None:
    """Both manifests, by the rewrite's stamper (`stamp_manifests`): the new `release_id`
    and `created_at`, the counts recomputed, the per-Analysis provenance the plan joined
    (`PlannedProvenance`), and the lineage entry appended (§4, §9). Each manifest is
    held to the join it was planned from as it is stamped (`_unchanged_since_planned`),
    then each input to the manifests the splice first read (`_require_inputs_as_read`), so
    one changed after SOURCE was copied, the same bytes rewritten included, is refused
    here, before the post steps rebuild anything or a proof begins (#597)."""
    import copy

    # A Dense release holds its totals alone (spec §20.0a): its builds' records hold the rest.
    admission_digest = (write_membership_counts(staged, plan.admission)
                        if plan.hybrid and plan.admission is not None else None)

    def edit(path: Path, data: dict[str, Any]) -> None:
        name = path.relative_to(staged).as_posix()
        planned = _unchanged_since_planned(plan, name, data.get("provenance", {}))
        provenance: dict[str, Any] = copy.deepcopy(dict(planned.spliced))
        if plan.admission is not None:
            _stamp_admission(provenance, plan.admission, admission_digest)
        _retake_se_exceptions(provenance)
        provenance["n_analyses"] = plan.n_analyses_after
        provenance["lineage"] = [*provenance.get("lineage", []), entry]
        hybrid_root = plan.hybrid and name == ROOT_MANIFEST
        if plan.hybrid:  # a Dense release's axis and names stay SOURCE's (ADR 0125 §1)
            _stamp_names(plan, provenance, dbsnp_provenance)
        if hybrid_root:
            _stamp_shared_axis(data, provenance, staged, dbsnp_provenance)
            _root_counts(provenance, plan, counts)
        else:
            _dense_counts(provenance, counts)
        data["provenance"] = provenance
        stamp_sample_size_encodings(plan, data, root=hybrid_root)

    stamp_manifests(staged, release_id, entry["at"], edit)
    _require_inputs_as_read(plan)


def _stamp_names(
    plan: SplicePlan, provenance: dict[str, Any], dbsnp_provenance: dict[str, Any] | None,
) -> None:
    """A 0.3 series Hybrid's dispute record after a splice (§7); a 0.4.0 one keeps none."""
    if dbsnp_provenance is not None:
        return
    if plan.add is None:
        _dropped_disputes(provenance, plan)
    _unknown_dispute_count(provenance)


def _stamp_shared_axis(
    data: dict[str, Any], provenance: dict[str, Any], staged: Path,
    dbsnp_provenance: dict[str, Any] | None,
) -> None:
    """What a Hybrid's root says of the shared axis the splice wrote: at 0.4.0 its dbSNP
    record, else its collision record and the format that carries one."""
    if dbsnp_provenance is not None:
        provenance["dbsnp"] = dbsnp_provenance
        return
    _stated_collisions(provenance, staged)
    data["format_version"] = format_version_for(
        carries_regions="regions" in data,
        reference_first_indels=True,
        carries_collision_record=declares_record(provenance),
    )


def _unchanged_since_planned(
    plan: SplicePlan, name: str, staged: Mapping[str, Any]
) -> PlannedProvenance:
    """The join the plan made for manifest ``name``, while SOURCE's copy of it (``staged``)
    and the Increment's still hold what it was planned from: a manifest changed since is
    refused, never joined again by a second reading or written stale (#597)."""
    planned = plan.provenance[name]
    if staged != planned.source:
        raise SpliceError(f"SOURCE's {name} provenance changed after the splice was planned: "
                          "it writes the provenance it planned, or nothing (#597)")
    if plan.add is not None and _manifest(plan.add.path / name).get(
            "provenance", {}) != planned.increment:
        raise SpliceError(f"the Increment's {name} provenance changed after the splice was "
                          "planned: it writes the provenance it planned, or nothing (#597)")
    return planned


def _stamp_admission(
    provenance: dict[str, Any], admission: MembershipAdmission, digest: str | None,
) -> None:
    provenance["admission"] = admission.aggregate()
    if digest is not None:
        provenance[ADMISSION_COUNTS_SHA256] = digest
    else:
        provenance.pop(ADMISSION_COUNTS_SHA256, None)


def _kept_provenance(
    value: Any, plan: SplicePlan, kept_ids: set[str], path: tuple[str, ...] = ()
) -> Any:
    """`value` with every per-Analysis list filtered to the kept, by the one registry an
    add appends by too (`splice.add.INDEXED_RECORDS`, `follows_membership`): a list of
    records keyed by `analysis_id`, the lists of an indexed block, by index, and a list
    of ids (`splice.add.ID_LISTS`), by id."""
    if isinstance(value, dict):
        return _kept_block(value, plan, kept_ids, path)
    if path in ID_LISTS:
        return [aid for aid in value if aid in kept_ids]
    if follows_membership(value):
        return [item for item in value if item["analysis_id"] in kept_ids]
    return value


def _kept_block(
    value: dict[str, Any], plan: SplicePlan, kept_ids: set[str], path: tuple[str, ...]
) -> dict[str, Any]:
    if path in INDEXED_RECORDS:
        return {k: _indexed(v, plan) for k, v in value.items()}
    return {k: _kept_provenance(v, plan, kept_ids, (*path, k)) for k, v in value.items()}


def _indexed(values: Any, plan: SplicePlan) -> list[Any]:
    if not isinstance(values, list) or len(values) != plan.analysis_map.n_before:
        raise SpliceError(
            f"a per-Analysis provenance list holds {values!r:.80} for "
            f"{plan.analysis_map.n_before} Analyses; it is not filtered by guesswork"
        )
    return [values[int(i)] for i in plan.analysis_map.kept]


def _dropped_disputes(provenance: dict[str, Any], plan: SplicePlan) -> None:
    """A drop's dispute record (§7, spec §2c), restated by its one owner from SOURCE's:
    a drop changes no name, so it lists SOURCE's variants and says what SOURCE said of
    its kept rows, `kept_unknown` included, with the key count unknown, read from SOURCE's
    manifest as the splice first read it. A manifest that records none is left without
    one, as SOURCE is."""
    from opengwasdb.layouts.hybrid.increment import BUILD_INPUTS
    from opengwasdb.splice.add import SourceDisputes, spliced_disputes

    inputs = provenance.get(BUILD_INPUTS)
    if isinstance(inputs, dict) and isinstance(inputs.get("rsid_disputes"), dict):
        inputs["rsid_disputes"] = spliced_disputes(
            SourceDisputes.of(plan.inputs[0].release()), frozenset(), ())


def _stated_collisions(provenance: dict[str, Any], staged: Path) -> None:
    """The spliced release's collision entry (spec §2c), stated from the record the
    shared-axis phase wrote (`store.collisions.written`); none where it wrote none, a drop
    of a release that records none."""
    from opengwasdb.layouts.hybrid.increment import BUILD_INPUTS

    record = collisions_written(staged)
    inputs = provenance.get(BUILD_INPUTS)
    if record is not None:
        provenance.setdefault(BUILD_INPUTS, {})[COLLISIONS] = record.entry()
    elif isinstance(inputs, dict):
        inputs.pop(COLLISIONS, None)


def _unknown_dispute_count(provenance: dict[str, Any]) -> None:
    """`rsid_disputes.n_keys` is null after a splice, a drop included: a count of one
    build's disputed keys, which no merge of builds' records restates (spec §2c)."""
    from opengwasdb.layouts.hybrid.increment import BUILD_INPUTS

    disputes = provenance.get(BUILD_INPUTS, {}).get("rsid_disputes")
    if isinstance(disputes, dict):
        disputes["n_keys"] = None


def _added_provenance(
    provenance: dict[str, Any], plan: SplicePlan, name: str, added: Mapping[str, Any],
) -> dict[str, Any]:
    """`provenance` (SOURCE's, filtered to the kept) with the per-Analysis entries of the
    Increment's manifest ``added`` appended (§4), and the variants either build recorded a
    dispute reaching (§7), from each input's record as the splice first read it, as the
    merge planned the names: a later splice withholds a name at them too. A Dense release's
    `build_inputs` are what stays true of all of it (`dense_add.spliced_build_inputs`)."""
    from opengwasdb.layouts.increment import BUILD_INPUTS
    from opengwasdb.splice.add import Membership, appended_provenance

    assert plan.add is not None
    theirs = _with_added_se(added.get("provenance", {}), plan, provenance)
    if not plan.hybrid:
        provenance, theirs = without_build_inputs(provenance), without_build_inputs(theirs)
    verified = theirs.get("eaf_orientation") or {}
    out: dict[str, Any] = _as_refusal(lambda: appended_provenance(
        provenance, theirs, Membership(tuple(plan.kept_ids), plan.added_ids),
        orientation={key: verified[key] for key in ("method", "reference_id") if key in verified},
        attested_assembly=plan.add.pins.attested.get("source_assembly"),
        manifest=plan.inputs[1].described(name),
    ))
    if not plan.hybrid:
        source_side, increment_side = plan.inputs
        return {**out, BUILD_INPUTS: spliced_build_inputs(
            source_side.provenance(name), increment_side.provenance(name), plan.add.pins,
            plan.kept_ids)}
    return _with_hybrid_build_inputs(out, plan, theirs)


def _with_hybrid_build_inputs(
    out: dict[str, Any], plan: SplicePlan, theirs: Mapping[str, Any],
) -> dict[str, Any]:
    """``out`` with a Hybrid add's `build_inputs`, where the Increment's manifest (``theirs``)
    has them: its CPRA pins, or, in the 0.3 series, the disputes either build recorded."""
    from opengwasdb.layouts.hybrid.increment import BUILD_INPUTS, CPRA_BUILD_PINS
    from opengwasdb.splice.add import SourceDisputes, spliced_disputes

    if BUILD_INPUTS not in theirs:
        return out
    if plan.source_format_version == CPRA_FORMAT_VERSION:
        out.setdefault(BUILD_INPUTS, {}).update(
            {key: theirs[BUILD_INPUTS][key] for key in CPRA_BUILD_PINS}
        )
        return out
    source, increment = (held.release() for held in plan.inputs)
    out.setdefault(BUILD_INPUTS, {})["rsid_disputes"] = spliced_disputes(
        SourceDisputes.of(source), recorded_disputes(increment), plan.name_changes)
    return out


def _retake_se_exceptions(provenance: dict[str, Any]) -> None:
    """`completion.se_exceptions`, its entries filtered to the kept (and an add's joined),
    with its `over_budget` taken again over them, a drop's included: a list of ids, which
    filtering by record leaves as it was (#301)."""
    completion = provenance.get("completion", {})
    if "se_exceptions" in completion:
        completion["se_exceptions"] = _as_refusal(completion_se_exceptions,
                                                  completion["se_exceptions"])


def _refuse_malformed_se_exceptions(read: InputManifests) -> None:
    """Refuse, before anything is staged, a SOURCE whose Dense `completion.se_exceptions`
    no splice can filter or join (`splice.se.se_exception_entries`)."""
    completion = read.completion()
    if "se_exceptions" in completion:
        _as_refusal(se_exception_entries, completion["se_exceptions"])


def _with_added_se(
    theirs: dict[str, Any], plan: SplicePlan, kept: Mapping[str, Any]
) -> dict[str, Any]:
    """The Increment's provenance, with the added Analyses' `completion.se_exceptions`
    entries where SOURCE's manifest records the block: the splice's count of their Dense
    SEs and exceptions (`splice_se`), which a `float16` Increment cannot record."""
    if plan.added_se is None or "se_exceptions" not in kept.get("completion", {}):
        return theirs
    completion = {**theirs.get("completion", {}),
                  "se_exceptions": {"analyses": [dict(e) for e in plan.added_se.completion]}}
    return {**theirs, "completion": completion}


def _root_counts(provenance: dict[str, Any], plan: SplicePlan, counts: _Counts) -> None:
    provenance["n_variants"] = plan.n_variants_after
    hybrid = provenance["hybrid"]
    hybrid["n_off_panel"] = plan.n_variants_after - plan.n_dense
    hybrid["n_overflow_associations"] = counts.n_overflow
    by_variant = provenance.get("ragged", {}).get("by_variant")
    if by_variant is not None:
        by_variant.update({"n_axis": plan.n_variants_after, "n_rows": counts.n_overflow})
    completion = provenance.get("completion", {})
    if "n_imputed_dense" in completion:
        if counts.imputed is None:
            raise SpliceError(
                "the root manifest states n_imputed_dense and the Dense manifest no n_imputed: "
                "the kept Analyses' imputed cells are restated from one, never guessed"
            )
        completion["n_imputed_dense"] = counts.imputed


def _dense_counts(provenance: dict[str, Any], counts: _Counts) -> None:
    completion = provenance.get("completion", {})
    for key, value in (
        ("n_imputed", counts.imputed),
        ("n_missing_off_panel", counts.missing_off_panel),
    ):
        if key in completion:
            completion[key] = value
    if "n_missing_imputation_failed" in completion:
        completion["n_missing_imputation_failed"] = _less_failed(
            completion["n_missing_imputation_failed"], counts.failed_dropped
        ) + _added_failed(counts.failed_added)


def _added_failed(total: Any) -> int:
    """The Increment's `n_missing_imputation_failed`, which the spliced total adds; one
    that is not a count is refused, never taken as 0."""
    if not isinstance(total, int) or isinstance(total, bool):
        raise SpliceError(
            f"the Increment's n_missing_imputation_failed is {total!r}: the spliced release "
            "adds it to SOURCE's, and it may not be guessed"
        )
    return total


def _less_failed(total: Any, dropped: int | None) -> int:
    """SOURCE's `n_missing_imputation_failed` less the dropped Analyses' (`_failed_dropped`);
    a total that is not a count, or one the dropped columns exceed, is refused."""
    if dropped is None or not isinstance(total, int) or isinstance(total, bool):
        raise SpliceError(
            f"n_missing_imputation_failed is {total!r}: the spliced release restates it as "
            "SOURCE's count less the dropped Analyses', and neither may be guessed"
        )
    if dropped > total:
        raise SpliceError(
            f"the dropped Analyses hold {dropped:,} imputation-failed cells, more than "
            f"SOURCE's n_missing_imputation_failed ({total:,}): SOURCE's count is wrong"
        )
    return total - dropped


# ── the post steps, each by its owner (§4) ────────────────────────────────────


#: How far a tier's `float32` SE may be from its plane's, relative (`top_hits.se`'s bound).
_TIER_SE_RTOL = 1e-6


def _rebuild_tiers(plan: SplicePlan, staged: Path, n_workers: int) -> None:
    """Both components' Top-Hit tiers, each kept Analysis's SEs then SOURCE's (§4)."""
    from opengwasdb.layouts.dense.top_hits import build_top_hit_indexes
    from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes

    dense, overflow = _components(open_store(staged))
    build_top_hit_indexes(dense.path, n_workers=n_workers)
    if overflow is not dense:
        build_ragged_top_hit_indexes(staged, n_workers=n_workers)
    sources = _components(open_store(plan.source))
    _carry_tier_se(sources[0], dense, plan.analysis_map.kept, None)
    if overflow is not dense:
        _carry_tier_se(sources[1], overflow, plan.analysis_map.kept, plan.shared_map.old_to_new)


def _carry_tier_se(source: OpenGWASDBStore, staged: OpenGWASDBStore, kept: np.ndarray,
                   row_map: np.ndarray | None) -> None:
    """Give the ``kept`` Analyses' rows of a component's rebuilt tiers SOURCE's own `se`.

    A tier copies its plane, so a rebuilt one is SOURCE's bit for bit, except where
    `rescale-effects` wrote SOURCE: it scaled each copy in place, and a tier's `float32` SE is
    then rounded apart from the plane's, by up to 4e-7 on OGS-00009. A kept Analysis answers as
    it did, so its copy is carried, a whole tier at a time and only where every kept row is
    SOURCE's own hit: the same Analysis and variant (``row_map`` takes an Overflow's onto the
    new axis), `z` the same and `se` within `top_hits.se`'s bound. Any other tier is left as
    rebuilt, with a warning, for the proof to judge."""
    source_root, root = source.arrays(mode="r"), staged.arrays(mode="r+")
    if not len(kept) or not has_index(source_root):
        return
    theirs, mine = index_group(source_root), index_group(root)
    for key in sorted(set(theirs) & set(mine)):
        old, new = theirs[key], mine[key]
        end = int(np.searchsorted(new["analysis_index"][:], len(kept)))  # an add's come after
        rows = np.flatnonzero(np.isin(old["analysis_index"][:], kept))
        now, was = np.asarray(new["se"][:]), np.asarray(old["se"][:])[rows]
        if not (_same_hits(old, rows, new, end, kept, row_map) and np.isclose(
                now[:end], was, rtol=_TIER_SE_RTOL, atol=0.0, equal_nan=True).all()):
            log.warning("%s: Top-Hit tier %s, rebuilt from its planes, does not hold SOURCE's "
                        "hits for the kept Analyses, so its SEs stand as rebuilt", staged.path, key)
        elif was.tobytes() != now[:end].tobytes():
            now[:end] = was
            new["se"][:] = now


def _same_hits(old: Any, rows: np.ndarray, new: Any, end: int, kept: np.ndarray,
               row_map: np.ndarray | None) -> bool:
    """Whether SOURCE's tier ``rows`` and the rebuilt tier's first ``end`` are one list of
    hits: each the same kept Analysis, the same variant and the same `z`."""
    variants = np.asarray(old["variant_index"][:])[rows]
    if row_map is not None and variants.max(initial=0) >= len(row_map):
        return False  # a damaged tier, `validate`'s to name
    wanted = {"analysis_index": np.searchsorted(kept, np.asarray(old["analysis_index"][:])[rows]),
              "variant_index": variants if row_map is None else row_map[variants],
              "z": np.asarray(old["z"][:])[rows]}
    return all(np.array_equal(values, new[name][:end]) for name, values in wanted.items())


def _rebuild_subsets(
    staged: Path, subsets: Mapping[str, SubsetInput], assembly: str, n_workers: int
) -> None:
    from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset

    for name, subset in sorted(subsets.items()):
        build_indexed_subset(staged, name, subset.variant_list, reference_assembly=assembly,
                             overflow_only=subset.overflow_only, n_workers=n_workers)


# ── the operation ─────────────────────────────────────────────────────────────


@dataclass
class SpliceRun:
    """What one splice did: the published path and the report the registry records (§12)."""

    destination: Path
    report: dict[str, Any] = field(default_factory=dict)


class _Phases:
    """Each phase's wall time, logged to stderr as it ends (stdout is the report's alone)
    and kept for the report beside the work the plan gave it."""

    def __init__(self, plan: SplicePlan) -> None:
        self.planned = {phase["name"]: phase for phase in plan.phases()}
        self.run: list[dict[str, Any]] = []

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if name not in self.planned:
            raise SpliceError(f"phase {name!r} is not in the plan; the plan is the work")
        started = time.perf_counter()
        yield
        self.ran(name, round(time.perf_counter() - started, 3))

    def ran(self, name: str, seconds: float, *, beside: str | None = None) -> None:
        """Phase ``name``, timed by its caller: ``beside`` the phase it ran inside, if any."""
        if name not in self.planned:
            raise SpliceError(f"phase {name!r} is not in the plan; the plan is the work")
        self.run.append({**self.planned[name], "seconds": seconds,
                         **({} if beside is None else {"beside": beside})})
        print(f"  {name}: {seconds:.1f}s" + ("" if beside is None else f", beside {beside}"),
              file=sys.stderr, flush=True)


def _request_post_inputs(plan: SplicePlan, request: SpliceRequest) -> PostInputs:
    inputs = refuse_post_inputs(
        plan.source, request.ld_stores, request.indexed_subsets,
        ld_stores_y=request.ld_stores_y, ld_stores_mt=request.ld_stores_mt,
        byte_genome=request.byte_genome, dbsnp=request.dbsnp,
    )
    if plan.add is not None and plan.source_format_version == CPRA_FORMAT_VERSION:
        _require_executable_plan(plan, inputs)
        assert inputs.cpra is not None
        hashes = {key: value for key, value in inputs.cpra.digests.items()
                  if key.startswith("dbsnp/")}
        if hashes != plan.add.pins.values["dbsnp_inputs"]:
            raise SpliceError("the physical dbSNP files differ from the Increment's source record")
    return inputs


def _require_executable_plan(plan: SplicePlan, inputs: PostInputs) -> None:
    if plan.source_format_version == CPRA_FORMAT_VERSION and inputs.cpra is None:
        raise SpliceError(f"{plan.source}: format 0.4.0 splice requires --byte-genome and --dbsnp")


def _require_unchanged_inputs(plan: SplicePlan, cpra: CpraSpliceReferences | None) -> None:
    """The last checks before the splice publishes, at every format: each input's
    manifests still the manifests the splice first read (`InputManifests`), so a fact
    recorded in either once it was read (`amend_provenance`, `set_manifest_entry`), its
    proof deferred or not, refuses the splice, never publishes without it (#597); at 0.4.0,
    then the reference files unchanged and each input's whole fingerprint, and the
    manifests once more, last, after every walk: a fact recorded once a walk has read the
    manifest it changes is refused, never published under the fingerprint of the release
    before it."""
    _require_inputs_as_read(plan)
    if cpra is None:
        return
    try:
        cpra.require_unchanged()
    except (OSError, ValueError) as exc:
        raise SpliceError(str(exc)) from exc
    if release_fingerprint(plan.source) != plan.source_fingerprint:
        raise SpliceError(f"{plan.source}: SOURCE's fingerprint changed during the splice")
    if plan.add is not None and release_fingerprint(plan.add.path) != plan.add.fingerprint:
        raise SpliceError(f"{plan.add.path}: the Increment's fingerprint changed during the splice")
    _require_inputs_as_read(plan)


def _cpra_lineage(plan: SplicePlan, references: CpraSpliceReferences) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "cpra_reference_inputs": references.digests, ADMISSION_MEMBERSHIP_PROVEN: True,
    }
    if plan.add is not None:
        entry["increment_fingerprint"] = plan.add.fingerprint
        entry["source_record"] = plan.add.pins.lineage_record()
    return entry


def splice_release(
    source: str | Path,
    destination: str | Path,
    *,
    add: str | Path | None = None,
    drop: Sequence[str] = (),
    source_record: Mapping[str, Any] | None = None,
    ld_stores: Mapping[str, str | Path] | None = None,
    ld_stores_y: Mapping[str, str | Path] | None = None,
    ld_stores_mt: Mapping[str, str | Path] | None = None,
    indexed_subsets: Mapping[str, SubsetInput] | None = None,
    reason: str | None = None,
    n_workers: int = 1,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
    admission_records: Sequence[str | Path] = (),
    defer_proof: bool = False,
) -> SpliceRun:
    """Write the release `source` less `drop` to `destination` (module docstring).

    ``defer_proof`` writes it without the splice proof and `validate` (the owner's ruling of
    12 Dec 2026: no full validation after a targeted repair, #579): the report gives each
    as "deferred", the lineage entry records `proof: deferred`, and `prove_staged`
    (`--prove-only`) proves the release afterwards, unchanged."""
    started = time.perf_counter()
    destination_path = Path(destination).resolve()
    plan, inputs = preflight(source, destination_path, SpliceRequest(
        drop=drop, add=add, source_record=source_record, ld_stores=ld_stores,
        indexed_subsets=indexed_subsets, ld_stores_y=ld_stores_y, ld_stores_mt=ld_stores_mt,
        byte_genome=byte_genome, dbsnp=dbsnp, admission_records=admission_records,
    ), n_workers=n_workers)
    phases = _Phases(plan)
    with OpenGWASDBStore.staging(destination_path) as staged:
        release_id = str(uuid.uuid4())
        entry = lineage_entry(plan, reason=reason, at=datetime.now(UTC).isoformat())
        if inputs.cpra is not None:
            entry.update(_cpra_lineage(plan, inputs.cpra))
        if defer_proof:
            entry["proof"] = DEFERRED
        added, dense = _surgery(plan, staged.path, release_id, entry, phases, inputs.cpra,
                                n_workers)
        post = _post_steps(plan, staged.path, inputs, n_workers, phases, dense)
        _last_lineage(staged.path)
        _require_destination_post_steps(staged.path, inputs)
        proof, verdict = (DEFERRED, DEFERRED) if defer_proof else _proved(
            plan, staged.path, destination_path, ReleaseIdentity(plan.store_id, release_id),
            inputs, n_workers, phases,
        )
        _require_unchanged_inputs(plan, inputs.cpra)
    report = {
        **plan.as_dict(), "release_id": release_id, "destination": str(destination_path),
        "added_analyses": added, "proof": proof, "validate": verdict, "post_steps": post,
        "elapsed_s": round(time.perf_counter() - started, 3), "phases": phases.run,
    }
    return SpliceRun(destination_path, report)


def _proved(
    plan: SplicePlan, staged: Path, destination: Path, identity: ReleaseIdentity,
    inputs: PostInputs, n_workers: int, phases: _Phases,
) -> tuple[Any, Any]:
    """The staged splice's proof and `validate` verdict (§8), validate beside the proof's
    answer walks (`_proof_and_verdict`)."""
    return _proof_and_verdict(plan, staged, identity, n_workers, phases, lambda: (
        require_valid_staged_release(
            staged, destination, error=SpliceError, what="spliced", n_workers=n_workers,
            ld_stores=inputs.ld_stores, ld_stores_y=inputs.ld_stores_y,
            ld_stores_mt=inputs.ld_stores_mt, stream=sys.stderr,
            byte_genome=None if inputs.cpra is None else inputs.cpra.byte_genome,
            dbsnp=None if inputs.cpra is None else inputs.cpra.naming.table.path,
        )))


def _proof_and_verdict(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity, n_workers: int,
    phases: _Phases, validate: Callable[[], Any],
) -> tuple[Any, Any]:
    """The splice proof (§8b) and ``validate``'s verdict: validate runs inside the proof's
    phase, beside its answer walks once the cells are proved (`prove_splice`'s ``beside``,
    #599: on OGS-00011 the Increment's walk alone ran 32 min after the cells, validate 16
    min after the proof), and is reported as its own phase, ``beside`` the proof. Each
    fails the run by its own error, and a failure of both names the two."""
    from opengwasdb.splice.proof import Beside, prove_splice

    beside = Beside(validate)
    with phases.phase("proof"):
        proof = prove_splice(plan, staged, identity, n_workers=n_workers, beside=beside)
    if beside.seconds is None:
        raise SpliceError("the splice proof returned without running validate beside it")
    phases.ran("validate", beside.seconds, beside="proof")
    return proof, beside.result


def prove_staged(
    source: str | Path, destination: str | Path, request: SpliceRequest, *, n_workers: int = 1
) -> SpliceRun:
    """Prove a release a splice already wrote, against SOURCE and the request it was written
    for, without the surgery (`splice-release --prove-only`): the splice proof (§8b) and
    `validate`, validate beside the proof's answer walks (`_proof_and_verdict`). It refuses
    a destination whose last lineage entry is not this request's over this SOURCE,
    fingerprint included, and writes nothing."""
    started = time.perf_counter()
    destination_path = Path(destination).resolve()
    plan = plan_splice(
        source, add=request.add, drop=request.drop, source_record=request.source_record,
        admission_records=request.admission_records, n_workers=n_workers,
    )
    inputs = _request_post_inputs(plan, request)
    _require_executable_plan(plan, inputs)
    _require_inputs_as_read(plan)
    identity = _spliced_by(plan, destination_path, inputs.cpra)
    phases = _Phases(plan)
    _require_destination_post_steps(destination_path, inputs)
    proof, verdict = _proof_and_verdict(
        plan, destination_path, identity, n_workers, phases,
        lambda: _validated(destination_path, inputs, n_workers))
    _require_unchanged_inputs(plan, inputs.cpra)
    report = {
        **plan.as_dict(), "release_id": identity.release_id,
        "destination": str(destination_path), "proof": proof, "validate": verdict,
        "elapsed_s": round(time.perf_counter() - started, 3), "phases": phases.run,
    }
    return SpliceRun(destination_path, report)


def _spliced_by(
    plan: SplicePlan, destination: Path, cpra: CpraSpliceReferences | None = None,
) -> ReleaseIdentity:
    """The identity of the release at `destination`, once its last lineage entry is the
    one this plan's splice wrote, with the same sources and Analysis changes."""
    manifest, entry = _last_lineage(destination)
    wanted = {
        "source_release_id": plan.source_release_id,
        "source_fingerprint": plan.source_fingerprint,
        "increment_release_id": None if plan.add is None else plan.add.release_id,
        "added": list(plan.added_ids),
        "dropped": list(plan.dropped),
        **plan.added_lineage,
    }
    if cpra is not None:
        _require_spliced_format(plan, destination, manifest)
        wanted.update(_cpra_lineage(plan, cpra))
    differing = sorted(key for key, value in wanted.items() if entry.get(key) != value)
    if differing or manifest.get("store_id") != plan.store_id:
        raise SpliceError(
            f"{destination}'s last lineage entry is not this request's over {plan.source}: "
            f"{', '.join(differing) or 'store_id'} differ"
        )
    return ReleaseIdentity(manifest["store_id"], manifest["release_id"])


def _require_spliced_format(
    plan: SplicePlan, destination: Path, manifest: Mapping[str, Any],
) -> None:
    if manifest.get("format_version") != plan.source_format_version:
        raise SpliceError(f"{destination}: DESTINATION's format_version differs from SOURCE")


def _last_lineage(destination: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the root and last lineage entry once a Hybrid's two manifests agree on it."""
    if not (destination / "manifest.json").is_file():
        raise SpliceError(f"{destination}: no manifest.json; --prove-only proves a release a "
                          "splice wrote")
    manifest = _manifest(destination / "manifest.json")
    entries = manifest.get("provenance", {}).get("lineage") or [None]
    entry = entries[-1] if isinstance(entries, list) else None
    if not isinstance(entry, dict):
        raise SpliceError(f"{destination} records no provenance.lineage: no splice wrote it")
    if _is_dense(manifest):
        return manifest, entry
    dense_path = destination / "dense/manifest.json"
    if not dense_path.is_file():
        raise SpliceError(f"{destination}: no dense/manifest.json to check splice lineage")
    dense_entries = _manifest(dense_path).get("provenance", {}).get("lineage")
    if dense_entries != entries:
        raise SpliceError(
            f"{destination}: manifest.json and dense/manifest.json disagree on provenance.lineage"
        )
    return manifest, entry


def _validated(release: Path, inputs: PostInputs, n_workers: int) -> dict[str, Any]:
    """`validate`, in full, with all clumping reference maps (`validation_verdict`); its
    verdict, or a refusal naming the count, each error on stderr. Not a publish gate: the
    release is already there, so nothing is said to be removed."""
    from opengwasdb.store.convert import validation_verdict

    verdict = validation_verdict(
        release, n_workers=n_workers, ld_stores=inputs.ld_stores, ld_stores_y=inputs.ld_stores_y,
        ld_stores_mt=inputs.ld_stores_mt, stream=sys.stderr,
        byte_genome=None if inputs.cpra is None else inputs.cpra.byte_genome,
        dbsnp=None if inputs.cpra is None else inputs.cpra.naming.table.path,
    )
    if not verdict["ok"]:
        raise SpliceError(f"{release} has {len(verdict['errors'])} validation error(s)")
    return verdict


def _surgery(
    plan: SplicePlan, staged: Path, release_id: str, entry: dict[str, Any], phases: _Phases,
    cpra: CpraSpliceReferences | None, n_workers: int = 1,
) -> tuple[dict[str, Any], DenseSurgery]:
    """Copy the source, and rewrite every structure through the maps (§4). Returns each
    added Analysis's `eaf` exception share and EAF-orientation verdict (§5, §12.3), and
    what the Dense pass counted."""
    from opengwasdb.layouts.ragged.by_variant import build_variant_index

    share = ExceptionShare.none(len(plan.added_ids))
    n_overflow, dbsnp_provenance = 0, None
    with phases.phase("copy"):
        copy_release(plan.source, staged, _left_out(plan.source))
    with phases.phase("dense"):
        dense = _splice_dense(plan, plan.source, staged, share, n_workers)
    if plan.hybrid:
        with phases.phase("overflow"):
            n_overflow = _splice_overflow(plan, plan.source, staged, share, n_workers)
        with phases.phase("shared_axis"):
            dbsnp_provenance = _write_shared_axis(plan, plan.source, staged, cpra, n_workers)
        with phases.phase("by_variant"):
            build_variant_index(staged, n_axis=plan.n_variants_after, n_workers=n_workers)
    with phases.phase("tables"):
        _splice_quality(plan, staged)
        _splice_analyses(plan, staged)
        counts = _Counts(n_overflow, plan.n_missing_off_panel, plan.n_imputed_held,
                         plan.n_failed_dropped,
                         plan.increment_counts.get("n_missing_imputation_failed", 0))
        _stamp_manifests(plan, staged, release_id, entry, counts, dbsnp_provenance)
    # After the manifests: an add's pairs are estimated from the staged release, read as
    # the release it now is.
    if plan.has_rho:
        with phases.phase("rho"):
            _splice_rho(plan, plan.source, staged, n_workers)
    return _added_report(plan, share), dense


def _added_report(plan: SplicePlan, share: ExceptionShare) -> dict[str, Any]:
    """Each added Analysis's `eaf` exception share, against ADR 0037's budget, which it is
    reported against and never held to (§5, ADR 0078), and the EAF-orientation verdict
    its build reached against SOURCE's baselines (§3). An Analysis with no `eaf` cell has
    no share, and no verdict on the budget. Into an `int8_residual` release, each added
    Analysis's `se_coefficients` and the SE gate measurements it passed, and `se` the
    frozen range and the budgets they were held to (ruling 10); `se` is None otherwise."""
    from opengwasdb.encoding import EAF_EXCEPTION_BUDGET

    if plan.add is None:
        return {}
    shares = share.report(plan.added_ids)
    fitted = _se_fitted(plan.added_se)
    for row in plan.add.table.rows:
        entry = shares[row["analysis_id"]]
        entry.update(fitted.get(row["analysis_id"], {}))
        entry.update({
            "over_budget": (None if entry["eaf_exception_share"] is None
                            else entry["eaf_exception_share"] > EAF_EXCEPTION_BUDGET),
            "eaf_orientation": row.get("eaf_orientation", ""),
            "eaf_orientation_r": row.get("eaf_orientation_r", ""),
            "eaf_orientation_n": row.get("eaf_orientation_n", ""),
        })
    se = None if plan.added_se is None else {
        key: value for key, value in plan.added_se.record().items() if key != "analyses"}
    return {"budget": EAF_EXCEPTION_BUDGET, "se": se, "analyses": shares}


def _se_fitted(added_se: AddedSe | None) -> dict[str, dict[str, Any]]:
    """Each added Analysis's SE fit and measurements, by id, less the id itself."""
    if added_se is None:
        return {}
    return {entry["analysis_id"]: {k: v for k, v in entry.items() if k != "analysis_id"}
            for entry in added_se.record()["analyses"]}


def _rebuilt_in(source: Path, derived: Sequence[str]) -> frozenset[Path]:
    """The ``derived`` paths ``source`` holds, and its Admission counts."""
    held = {Path(p) for p in derived if (source / p).exists()}
    return frozenset(held | {Path(ADMISSION_COUNTS_FILE)})


def _left_out(source: Path) -> frozenset[Path]:
    """What the copy leaves out: the derived groups, the Overflow's arrays and the shared
    axis's files, each rewritten from the source. A Dense release has only the first, its
    axis files among what is copied (ADR 0125 §1)."""
    ragged = source / "data.zarr" / "ragged"
    if not ragged.is_dir():
        return _rebuilt_in(source, [p.removeprefix("dense/") for p in _REBUILT])
    paths = set(_rebuilt_in(source, _REBUILT))
    paths |= {Path("data.zarr/ragged") / e.name for e in ragged.iterdir() if e.is_dir()}
    paths |= {Path(e.name) for e in source.iterdir() if axis_file(e)}
    return frozenset(paths)


def axis_file(entry: Path) -> bool:
    """A file of the Variant Axis that `write_variant_axis` writes: the Variant Table, its
    index, and every `variant_*.npy` sidecar."""
    if entry.name.startswith("variants.tsv.gz"):
        return True
    return entry.name.startswith("variant_") and entry.suffix == ".npy"


def _post_steps(
    plan: SplicePlan, staged: Path, inputs: PostInputs, n_workers: int, phases: _Phases,
    dense: DenseSurgery,
) -> dict[str, Any]:
    """Every derived structure rebuilt by its owner, and the post-step counts (§12): the
    stored associations are the Overflow's and the Dense cells the surgery's pass counted
    (`DenseSurgery`), never a second decode of the plane."""
    from opengwasdb.clumps import clump_store
    from opengwasdb.overview import write_overview_html
    from opengwasdb.store.top_hit_counts import recount_top_hits

    with phases.phase("tiers"):
        _rebuild_tiers(plan, staged, n_workers)
    with phases.phase("recount"):
        recount_top_hits(staged)
    clumped = None
    if inputs.ld_stores is not None:
        with phases.phase("clumps"):
            clumped = clump_store(
                staged, inputs.ld_stores, y_stores=inputs.ld_stores_y,
                mt_stores=inputs.ld_stores_mt, unassigned_as=inputs.unassigned_as,
            )
    if inputs.subsets:
        with phases.phase("indexed_subsets"):
            assembly = open_store(staged).manifest.reference_assembly
            _rebuild_subsets(staged, inputs.subsets, assembly, n_workers)
    with phases.phase("overview"):
        write_overview_html(staged, read_analyses(staged / "analyses.tsv"))
    rows = read_analyses(staged / "analyses.tsv").rows
    arrays = release_arrays(staged)
    in_overflow = int(arrays["ragged"].attrs["n_associations"]) if "ragged" in arrays else 0
    counts: dict[str, Any] = {
        "n_associations": dense.stored_cells + in_overflow,
        "n_top_hits": sum(int(r["n_hits_5e8"] or 0) for r in rows),
    }
    if dense.unobserved_rows is not None:
        counts.update(zip(("n_rows_without_observation", "n_empty_rows"),
                          dense.unobserved_rows, strict=True))
    if clumped is not None:
        counts.update(n_loci_5e8=clumped.n_loci_5e8, n_unclumped_5e8=clumped.n_unclumped_5e8)
    return counts


__all__ = [
    "SPLICE_FORMAT_VERSION",
    "IndexMap",
    "PostInputs",
    "SpliceError",
    "SplicePlan",
    "SpliceProofError",
    "SpliceRequest",
    "SpliceRun",
    "SubsetInput",
    "carry_segments",
    "kept_offsets",
    "kept_pairs",
    "lineage_entry",
    "plan_splice",
    "preflight",
    "prove_staged",
    "spliced_spaces",
    "refuse_post_inputs",
    "rekey_ordinal_table",
    "splice_release",
]
