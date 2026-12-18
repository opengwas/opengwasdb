"""Hybrid Reference Completion — impute only the Dense Component (ADR 0026, issue 058).

The Dense Component's axis is the LD reference panel, so completing it is exactly
the dense completion problem: this reuses the Dense writer on
``<store>/dense`` with the same verified Byte Genome as the Hybrid root.
The Ragged Overflow Component is off-panel (no LD structure) and is left
observed-only — its associations are copied through untouched.

Because dense completion may extend the panel axis (if the LD panel is a superset
of the build panel), the shared union table and the ``dense_to_shared`` map are
rebuilt from the *completed* Dense Component's axis, and the overflow
``variant_index`` values are remapped onto the rebuilt shared index space. When the
build panel already equals the LD panel (the intended case) nothing is added, so
the overflow indices are unchanged.

When the LD panel *does* extend the axis, a variant that was off-panel (with a
real observed overflow association) can cross onto the newly-extended panel.
``complete_dense_store`` never sees that observation -- it only completes from
the *source* Dense Component's own previously-on-panel cells -- so left alone it
would either impute that cell from LD-correlated neighbours or leave it missing,
while the overflow still carried the real value: the same variant would then
appear in both components, violating the disjoint-partition invariant
(``opengwasdb.validation.validate``), and the real observation would be at risk
of being silently shadowed by a lower-fidelity one. ``_fold_panel_crossovers``
detects every such crossover after dense completion, writes the real observed
value into the completed Dense Component (marked ``imputed=0``, a genuine
observation, not a guess) in place of whatever dense completion computed there,
and excludes it from the rebuilt overflow -- so no association ever needs to
choose between the two components, and no real observation is ever discarded in
favour of an estimate (issue #99).

A 0.4.0 completion checkpoints its Dense pass beside the destination and keeps it until the
Hybrid is published, so an interrupted one is resumed (`resume_hybrid_completion`, #569):
the Dense pass from its checkpointed blocks, then the phases above, unchanged.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from opengwasdb import top_hits
from opengwasdb.admission.membership import read_membership_counts
from opengwasdb.completion.checkpoint import (
    HYBRID_COMPLETION_KEY,
    SOURCE_IDENTITY_KEY,
    checkpoint_dir_for,
    checkpoint_options,
    read_checkpoint_params,
    require_fresh_destination,
    require_recorded,
    source_identity,
)
from opengwasdb.completion.genome import CompletionGenome, completion_genome
from opengwasdb.completion.keys import source_records
from opengwasdb.completion.ld_panel import BoundPanel, PanelSource, bound_cpra_panel
from opengwasdb.completion.manifest import PANEL_FIELDS, panel_fields
from opengwasdb.completion.naming import (
    completion_dbsnp,
    dbsnp_checkpoint_inputs,
    resume_completion_dbsnp,
)
from opengwasdb.completion.not_imputed import (
    NOT_IMPUTED_KEY,
    impute_set,
    not_imputed_record,
    require_reasons,
)
from opengwasdb.completion.options import DEFAULT_OPTIONS, CompletionOptions
from opengwasdb.completion.reference_eaf import eaf_scope_holding
from opengwasdb.completion.schema import CROSSOVER_OVERWRITTEN, CROSSOVER_PARTS, N_BELOW_FLOOR
from opengwasdb.completion.se_exceptions import corrected_se_exception_record, report_se_exceptions
from opengwasdb.completion.se_out_of_range import PROVENANCE_KEY as SE_OUT_OF_RANGE_KEY
from opengwasdb.completion.se_out_of_range import LeftOut, carried_counts, counted
from opengwasdb.encoding.association_codec import (
    AssociationCodec,
    CellValues,
    Placement,
    log_se_out_of_range,
    storable,
)
from opengwasdb.encoding.codec import encode_sample_sizes
from opengwasdb.encoding.planes import write_dense_cells
from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.encoding.se_counts import SeExceptionCounts
from opengwasdb.layouts.dense.build import write_analyses_tsv
from opengwasdb.layouts.dense.complete import (
    CompletionResult,
    FloorSkips,
    resume_dense_pass,
    start_dense_completion,
)
from opengwasdb.layouts.dense.top_hits import build_top_hit_indexes as build_dense_top_hit_indexes
from opengwasdb.layouts.hybrid.build import require_panel_mapped, write_variant_table
from opengwasdb.layouts.hybrid.increment import (
    INCREMENT_OF,
    INCREMENT_SOURCE,
    IncrementTarget,
    PinError,
)
from opengwasdb.layouts.ragged.by_variant import build_variant_index, with_variant_index
from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.model.analyses import (
    Analysis,
    read_analysis_records,
    reset_top_hit_counts,
    with_se_out_of_range,
)
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE
from opengwasdb.store.arrays import R2_PRED, SE_EXACT, open_group_for_write, write_shard_groups
from opengwasdb.store.collisions import CollisionRecord, recorded
from opengwasdb.store.largest_sample_size import sequence_largest_sample_sizes
from opengwasdb.store.observed_maf_floor import (
    ObservedMafFloors,
    below_floor_note,
    below_floor_total,
    recorded_floors,
    sequence_floors,
)
from opengwasdb.store.open import (
    COLLISION_RECORD_FORMAT_VERSION,
    OpenGWASDBStore,
    StagedRelease,
    check_hybrid_component_format,
    check_release_format_stamp,
    check_writable_format_version,
    completed_manifest_version,
    envelope_at,
    open_store,
)
from opengwasdb.store.shard_groups import CellPartitions
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.associations import Cells, CsrReader, DenseGridReader, Status
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, StoreEncoding
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import carries_cpra
from opengwasdb.store_reader.hybrid import DENSE_SUBDIR, dense_component_path, dense_to_shared_path
from opengwasdb.store_reader.manifest import StoreManifest, release_spaces
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.store_reader.stored import eaf_baseline, se_coefficients, sequence_arrays
from opengwasdb.variants.axis import sorted_alids
from opengwasdb.variants.dbsnp_build import BuildDbsnp

log = logging.getLogger(__name__)


class HybridCompletionError(RuntimeError):
    """A completed Hybrid release cannot be written as the format requires."""


__all__ = [
    "HybridCompletionError",
    "HybridCompletionResult",
    "complete_hybrid_store",
    "resume_hybrid_completion",
]


@dataclass(frozen=True)
class HybridCompletionResult:
    output_path: Path
    n_variants: int
    n_analyses: int
    n_panel: int
    n_off_panel: int
    n_overflow: int
    n_imputed: int
    #: The targets its Dense Component's blocks skipped below an Analysis's observed MAF
    #: floor (#565); None for a 0.3 completion, which has none.
    n_below_floor: int | None = None


@dataclass(frozen=True)
class _CompletedDense:
    """What phase 1 hands on: the completed Dense Component's own axis (row
    order), the plan ``complete_dense_store`` wrote for it (issue #116), and
    the imputed count it reported before any panel crossover is folded in."""

    dir: Path
    alids: list[str]
    alid_to_row: dict[str, int]
    encoding: StoreEncoding
    n_imputed: int
    n_below_floor: int | None = None
    #: What judged the cells the Dense pass skipped below the floor (#565); None for 0.3.
    skips: FloorSkips | None = None


@dataclass(frozen=True)
class _SourceOverflow:
    """The observed source's Ragged Overflow Component and shared axis, read
    once and shared by the crossover fold and the overflow rebuild.

    ``offsets`` partitions the flat association arrays (``variant_index``,
    ``z``, ``se``, ``eaf``, and ``n`` where the Overflow keeps per-variant N) by
    Analysis; ``vi_to_key`` maps each overflow association's source shared-axis
    index to its key.
    """

    offsets: np.ndarray
    variant_index: np.ndarray
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    n_analyses: int
    vi_to_key: dict[int, str]
    source_key_by_key: dict[str, str | None]
    rsid_by_alid: dict[str, str]
    #: Each association's stored N (NaN where it holds none), or None where the source's
    #: Overflow keeps no `n` plane (ADR 0117): carried through the rebuild and the fold.
    n: np.ndarray | None = None


@dataclass(frozen=True)
class _SharedAxis:
    """The completed store's shared union axis and the counts describing it.

    ``alids`` are in shared-index order: every completed Dense row plus every
    overflow variant that did not cross onto the extended panel. ``is_crossover``
    masks the flat source-overflow associations the fold wrote into the Dense
    Component, which the overflow rebuild must not rewrite. ``n_imputed`` is
    the corrected count after the fold reclaimed crossed-over imputed cells.
    """

    alids: list[str]
    index: dict[str, int]
    dense_alids: list[str]
    is_crossover: np.ndarray
    n_shared: int
    n_panel: int
    n_off_panel: int
    n_imputed: int


def _open_observed_hybrid_source(source_path: Path) -> OpenGWASDBStore:
    """Open the source release and refuse anything but an Observed-Only
    Hybrid in a writable format, stamped as its features give -- before any work
    begins, for a start and a resume alike (ADR 0038 §4, spec §21.3)."""
    source = open_store(source_path)
    src_manifest = source.manifest
    check_writable_format_version(src_manifest.format_version, source=str(source_path))
    check_release_format_stamp(source, source=str(source_path))
    if src_manifest.primary_layout is not PrimaryStorageLayout.HYBRID:
        raise ValueError(
            f"source store is not Hybrid (primary_layout={src_manifest.primary_layout})"
        )
    if src_manifest.completion_state is not CompletionState.OBSERVED_ONLY:
        raise ValueError(
            "source hybrid store is not Observed-Only "
            f"(completion_state={src_manifest.completion_state})"
        )
    dense = source.dense_component()
    check_hybrid_component_format(source, dense, source=str(dense.manifest_path))
    check_release_format_stamp(dense, source=str(dense.path))
    return source


def complete_hybrid_store(
    source_path: str | Path,
    dest_path: str | Path,
    panel: PanelSource,
    options: CompletionOptions = DEFAULT_OPTIONS,
    *,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
    increment_of: str | Path | None = None,
    not_imputed: Mapping[str, str] | None = None,
) -> HybridCompletionResult:
    """Produce a Reference-Completed Hybrid store from an Observed-Only
    Hybrid source (ADR 0026, issue #058). Format 0.4.0 requires its source's
    verified Byte Genome to key the completed axis by CPRA and sign for ALT
    (spec §2, §21.4). Its shared axis is named from the source's derived dbSNP
    table. Both options are refused for an older source.

    ``not_imputed`` names Analyses the ancestry filter would complete that are left
    Observed-Only instead, each with its reason, which both manifests record
    (`completion.not_imputed`, #579)."""
    src = Path(source_path)
    dst = Path(dest_path)
    source = _open_observed_hybrid_source(src)
    src_manifest = source.manifest
    with completion_genome(src_manifest, byte_genome, source=f"source release {src}") as genome:
        naming = completion_dbsnp(src_manifest, genome, dbsnp, layout="Hybrid")
        dense_pass = _StartedPass.of(
            src, src_manifest, dst, options, genome, naming, increment_of,
            _NotImputed.of(src, panel, not_imputed),
        )
        gated = _check_increment_completion(
            src_manifest, dst, panel, options, genome, naming, increment_of
        )
        return _complete_hybrid(
            src, dst, src_manifest, panel, options, genome, naming, recorded(source), gated,
            dense_pass,
        )


def resume_hybrid_completion(
    checkpoint_dir: str | Path, *, n_workers: int = 1,
) -> HybridCompletionResult:
    """Resume an interrupted 0.4.0 `complete_hybrid_store` from its checkpoint (#569): the
    Dense pass from the blocks it checkpointed (`resume_dense_pass`), then the Hybrid's own
    phases, as the uninterrupted run makes them. Everything else is what the checkpoint
    records: the source, destination, panel, options, Byte Genome, dbSNP table and any
    `--increment-of`. Each is held to the checkpoint before the pass resumes, and refused by
    name where it changed: the Hybrid source's manifest (`SOURCE_IDENTITY_KEY`), the dbSNP
    files, a CPRA Increment's pins, and, by the Dense resume's own checks, its component, its
    Analyses' sample sizes and floors (the whole Analysis's, its Overflow's included), its
    and its panel."""
    checkpoint = Path(checkpoint_dir)
    params = read_checkpoint_params(checkpoint)
    record = params.get(HYBRID_COMPLETION_KEY)
    if not isinstance(record, Mapping):
        raise ValueError(
            f"{checkpoint} records no Hybrid completion ({HYBRID_COMPLETION_KEY}): a Dense "
            "completion's checkpoint is resumed with complete-dense-resume"
        )
    src, dst = Path(record["source_path"]), Path(record["dest_path"])
    source = _open_observed_hybrid_source(src)
    src_manifest = source.manifest
    require_recorded(record, SOURCE_IDENTITY_KEY, source_identity(src, src_manifest))
    panel = PanelSource(params["ld_dir"], params["ancestry"], params["ld_panel_id"])
    options = replace(checkpoint_options(params, n_workers), overwrite=bool(record["overwrite"]))
    where = f"source release {src}"
    with completion_genome(src_manifest, params.get("byte_genome"), source=where) as genome:
        naming = resume_completion_dbsnp(src_manifest, genome, params, layout="Hybrid")
        gated = _check_increment_completion(
            src_manifest, dst, panel, options, genome, naming, record["increment_of"]
        )
        return _complete_hybrid(
            src, dst, src_manifest, panel, options, genome, naming, recorded(source), gated,
            _ResumedPass(checkpoint, params),
        )


@dataclass(frozen=True)
class _OverflowRecord:
    """What the Dense pass reads of the Overflow's observations, since an Analysis's are of
    both components: their observed MAF floors (#565; None where `analyses.tsv` records
    them) and the largest N each Analysis stores there (#587; None for a 0.3 completion)."""

    floors: ObservedMafFloors | None
    largest: Mapping[int, float] | None


@dataclass(frozen=True)
class _StartedPass:
    """A Hybrid completion's Dense pass from its start. A 0.4.0 one checkpoints beside the
    Hybrid's destination (`checkpoint_dir_for`), not in the staged release an interrupted
    completion discards, and records itself there (`HYBRID_COMPLETION_KEY`) with the dbSNP
    files it pins, so it can be resumed (`_ResumedPass`, #569); the checkpoint is removed
    once the Hybrid is published. A 0.3 one checkpoints in the staged release, as it always
    has (``checkpoint`` None)."""

    checkpoint: Path | None = None
    #: What the pass adds to its checkpoint's `build_params.json`.
    params: dict[str, Any] = field(default_factory=dict)
    #: The Analyses it leaves Observed-Only by name (#579).
    not_imputed: _NotImputed = field(default_factory=lambda: _NotImputed())

    @classmethod
    def of(
        cls, src: Path, src_manifest: StoreManifest, dst: Path, options: CompletionOptions,
        genome: CompletionGenome | None, naming: BuildDbsnp | None,
        increment_of: str | Path | None, not_imputed: _NotImputed,
    ) -> _StartedPass:
        """A new pass, refused where its checkpoint is there already, naming the command that
        resumes it, unless ``--overwrite`` discards it, as `complete-dense` refuses its own.
        The pass then claims the checkpoint (`start_checkpoint`), and never discards one."""
        if genome is None:
            return cls(not_imputed=not_imputed)
        checkpoint = checkpoint_dir_for(dst)
        require_fresh_destination(
            dst, checkpoint, options.overwrite, f"complete-hybrid-resume {checkpoint}"
        )
        record = {
            "source_path": str(src.resolve()),
            # As `complete-dense` records its destination (`_run_params`).
            "dest_path": str(dst.resolve()),
            "overwrite": options.overwrite,
            "increment_of": None if increment_of is None else str(Path(increment_of).resolve()),
            SOURCE_IDENTITY_KEY: source_identity(src, src_manifest),
            NOT_IMPUTED_KEY: not_imputed.record,
        }
        return cls(
            checkpoint, {**dbsnp_checkpoint_inputs(naming), HYBRID_COMPLETION_KEY: record},
            not_imputed,
        )

    def run(
        self, source: OpenGWASDBStore, dst: Path, panel: PanelSource, options: CompletionOptions,
        genome: CompletionGenome | None, naming: BuildDbsnp | None, gated: BoundPanel | None,
        overflow: _OverflowRecord,
    ) -> CompletionResult:
        """Complete ``source``, the Dense Component, to ``dst`` from the start."""
        return start_dense_completion(
            source, dst, panel, options, self.not_imputed.impute, genome, naming=naming,
            checkpoint_params=self.params, gated=gated, also_observed=overflow.floors,
            checkpoint_dir=self.checkpoint, also_stored=overflow.largest,
        )

    def published(self) -> None:
        """The Hybrid release is published: its checkpoint has nothing left to resume."""
        if self.checkpoint is not None:
            shutil.rmtree(self.checkpoint)


@dataclass(frozen=True)
class _ResumedPass:
    """A Hybrid completion's Dense pass resumed from the checkpoint at ``checkpoint``, whose
    `build_params.json` is ``params``, under the same options and the same floors."""

    checkpoint: Path
    params: dict[str, Any]

    @property
    def not_imputed(self) -> _NotImputed:
        """What the interrupted run left Observed-Only by name: the record its checkpoint
        holds, and the impute set its Dense pass recorded and resumes with."""
        return _NotImputed.resumed(self.params)

    def run(
        self, source: OpenGWASDBStore, dst: Path, panel: PanelSource, options: CompletionOptions,
        genome: CompletionGenome | None, naming: BuildDbsnp | None, gated: BoundPanel | None,
        overflow: _OverflowRecord,
    ) -> CompletionResult:
        """Complete ``source``, the Dense Component, to ``dst`` from the checkpoint. The
        resumed pass verifies the panel against the checkpoint itself, so ``panel`` and
        ``gated`` are not read."""
        return resume_dense_pass(
            self.checkpoint, self.params, source, genome, naming, options, dst=dst,
            also_observed=overflow.floors, also_stored=overflow.largest,
        )

    def published(self) -> None:
        """The Hybrid release is published: its checkpoint has nothing left to resume."""
        shutil.rmtree(self.checkpoint)


#: How a Hybrid completion runs its Dense pass: from the start, or from a checkpoint.
_DensePass = _StartedPass | _ResumedPass


def _check_increment_completion(
    manifest: StoreManifest, destination: Path, panel: PanelSource, options: CompletionOptions,
    genome: CompletionGenome | None, naming: BuildDbsnp | None,
    increment_of: str | Path | None,
) -> BoundPanel | None:
    """A CPRA Increment's inputs held to its SOURCE's, and the panel its preflight gated, which
    its Dense Component completes against (`_check_increment_panel`); None for another source."""
    if genome is None or INCREMENT_OF not in manifest.provenance:
        if increment_of is not None:
            raise PinError("--increment-of on complete-hybrid applies only to a CPRA Increment")
        return None
    target = _increment_source(manifest, destination, increment_of)
    return _check_increment_inputs(manifest, panel, options, genome, naming, target)


def _increment_source(
    manifest: StoreManifest, destination: Path, increment_of: str | Path | None,
) -> IncrementTarget:
    """The completed SOURCE a CPRA Increment was built for: `--increment-of`, or the
    path its build recorded, reopened against the build's pinned evidence."""
    record = manifest.provenance.get(INCREMENT_SOURCE)
    if not isinstance(record, Mapping):
        raise PinError("a CPRA Increment Completion requires pinned build evidence")
    base_path = increment_of or record.get("source_path")
    if not base_path:
        raise PinError("give --increment-of with the CPRA Increment's completed SOURCE")
    target = IncrementTarget.open(base_path, record, cpra=True)
    out = destination.resolve()
    if out.is_relative_to(target.path) or target.path.is_relative_to(out):
        raise PinError("Completion output must be outside the Increment's SOURCE")
    return target


def _check_increment_inputs(
    manifest: StoreManifest, panel: PanelSource, options: CompletionOptions,
    genome: CompletionGenome, naming: BuildDbsnp | None, target: IncrementTarget,
) -> BoundPanel:
    """The Increment's completion reads SOURCE's references, panel and settings."""
    if manifest.provenance[INCREMENT_OF] != target.as_record():
        raise PinError("the Increment's provenance.increment_of differs from the completed SOURCE")
    if manifest.cpra_normal_form_entry != target.pins.values["cpra_normal_form"]:
        raise PinError("the Increment's CPRA normal form differs from SOURCE")
    if compute_file_sha256(genome.path) != target.pins.values["byte_genome_sha256"]:
        raise PinError("the Byte Genome SHA-256 differs from the Increment's SOURCE")
    if dbsnp_checkpoint_inputs(naming).get("dbsnp_inputs") != target.pins.values["dbsnp_inputs"]:
        raise PinError("the consumed dbSNP files differ from the Increment's source record")
    return _check_increment_panel(panel, options, genome, target)


def _check_increment_panel(
    panel: PanelSource, options: CompletionOptions, genome: CompletionGenome,
    target: IncrementTarget,
) -> BoundPanel:
    """The Increment completes against SOURCE's LD panel, ancestry, min-cor and thresh. The
    panel's inputs are bound and it is opened through the one gate on the Increment's genome
    (`bound_cpra_panel`), so a CPRA-native panel made on another is refused, naming both, before
    any of its files is hashed. The panel it gated is the one its Dense Component reads, under
    the same bound inputs: one check, and no path read again that may name another panel."""
    if panel.ancestry != target.pins.values["ld_ancestry"]:
        raise PinError("the Completion LD panel or ancestry differs from the Increment's SOURCE")
    gated = bound_cpra_panel(panel.path, panel.ancestry, genome.handle)
    if gated.opened.digest != target.pins.values["ld_panel_digest"]:
        raise PinError("the Completion LD panel or ancestry differs from the Increment's SOURCE")
    dense = open_store(target.path / "dense").manifest.provenance["completion"]
    if options.min_cor != dense.get("min_cor") or options.thresh != dense.get("pca_thresh"):
        raise PinError("the Completion min-cor or thresh differs from the Increment's SOURCE")
    if options.max_components != dense.get("max_components"):
        raise PinError("the Completion max-components differs from the Increment's SOURCE")
    return gated


def _complete_hybrid(
    src: Path,
    dst: Path,
    src_manifest: StoreManifest,
    panel: PanelSource,
    options: CompletionOptions,
    genome: CompletionGenome | None,
    naming: BuildDbsnp | None,
    collision_record: CollisionRecord | None,
    gated: BoundPanel | None,
    dense_pass: _DensePass,
) -> HybridCompletionResult:
    with OpenGWASDBStore.staging(dst, overwrite=options.overwrite) as staged:
        if genome is not None:
            _carry_admission_counts(src, staged.path)
        # Phase 1: complete the Dense Component via the dense pipeline.
        dense = _complete_dense_component(
            src,
            staged.path,
            panel,
            options,
            genome,
            naming,
            gated,
            dense_pass,
        )
        # Phase 2: read the source overflow once, fold panel crossovers into
        # the completed component, and rebuild the shared union axis.
        overflow = _read_source_overflow(src, cpras=genome is not None)
        axis = _remap_shared_axis(dense, overflow, src, options.n_workers)
        # Phase 3: shared variant table/dense_to_shared map, then the
        # overflow CSR rebuilt on the remapped indices.
        analyses = _read_analyses(dense.dir)
        written = _write_shared_tables_and_overflow(
            staged, src, src_manifest, dense, axis, overflow, naming, collision_record
        )
        # Phase 4: manifest, overflow top hits and the shared rollups.
        _finalize_completed_hybrid(
            staged, src_manifest, options.release_id,
            _root_analyses(src, analyses, written.left_out), axis, overflow, written,
        )
    dense_pass.published()

    # The skips the fold left: a crossover over a skipped cell takes it off (`_unskipped`).
    n_below_floor = None if dense.n_below_floor is None else below_floor_total(analyses)
    print(
        f"Hybrid completion done: {axis.n_imputed:,} imputed dense cells held after the "
        f"Overflow fold, {written.n_associations:,} overflow associations"
        f"{below_floor_note(n_below_floor)}"
    )
    return HybridCompletionResult(
        output_path=dst,
        n_variants=axis.n_shared,
        n_analyses=overflow.n_analyses,
        n_panel=axis.n_panel,
        n_off_panel=axis.n_off_panel,
        n_overflow=written.n_associations,
        n_imputed=axis.n_imputed,
        n_below_floor=n_below_floor,
    )


def _carry_admission_counts(source: Path, staged: Path) -> None:
    root = open_store(source)
    ids = [row.analysis_id for row in read_analysis_records(root.analyses_path)]
    counts = read_membership_counts(root, ids)
    if counts.content is not None:
        (staged / ADMISSION_COUNTS_FILE).write_bytes(counts.content)


# ── Phase 1: Dense completion ───────────────────────────────────────────────


def _complete_dense_component(
    src: Path,
    staged_path: Path,
    panel: PanelSource,
    options: CompletionOptions,
    genome: CompletionGenome | None,
    naming: BuildDbsnp | None,
    gated: BoundPanel | None,
    dense_pass: _DensePass,
) -> _CompletedDense:
    """Run the dense reference-completion pipeline unchanged on the Dense
    Component, then read back the completed axis and plan it recorded.

    ``start_dense_completion`` derives the per-Analysis ancestry-match filter
    (ADR 0028) itself from the component's own analyses.tsv, so the filter is
    applied uniformly regardless of which pipeline entry point is used.
    """
    log.info("Completing Dense Component via the dense reference-completion pipeline")
    dense_dir = dense_component_path(staged_path)
    # Each Analysis's reference N is the largest N it stores in either component (#587).
    overflow = _OverflowRecord(
        None if genome is None else _overflow_floors(src),
        None if genome is None else sequence_largest_sample_sizes(src),
    )
    dense_result = dense_pass.run(
        open_store(dense_component_path(src)),
        dense_dir,
        panel,
        # The Overflow fold replaces some of this pass's imputed cells, so the total is the
        # Hybrid's to state, after it (#545). The pass never discards a checkpoint: only the
        # caller's --overwrite does, before it starts (`_StartedPass.of`).
        replace(options, report_totals=False),
        genome,
        naming,
        gated,
        overflow,
    )
    _record_not_imputed(dense_dir, dense_pass.not_imputed)
    dense = open_store(dense_dir)
    with closing(dense.variant_axis(aliases=False)) as dense_axis:
        dense_alids = [row.key for row in source_records(dense_axis, cpra=genome is not None)]
    return _CompletedDense(
        dir=dense_dir,
        alids=dense_alids,
        # Dense row order, as the completed component's own axis names it.
        alid_to_row={alid: i for i, alid in enumerate(dense_alids)},
        # The plan `complete_dense_store` just wrote: the source's z/se plus
        # the `eaf_reference` completion added.
        encoding=dense.manifest.encoding,
        n_imputed=dense_result.n_imputed,
        n_below_floor=dense_result.n_below_floor,
        skips=dense_result.skips,
    )


@dataclass(frozen=True)
class _NotImputed:
    """The Analyses a Hybrid completion leaves Observed-Only by name (#579): the impute set
    its Dense pass is given (None: the ancestry filter's own, ADR 0028) and the record both
    manifests carry, `completion.not_imputed` (empty: none named)."""

    impute: set[str] | None = None
    record: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def of(cls, src: Path, panel: PanelSource, named: Mapping[str, str] | None) -> _NotImputed:
        """``named``, checked against the source's Analyses and the panel's ancestry
        filter before anything is written (`not_imputed.impute_set`)."""
        if not named:
            return cls()
        named = require_reasons(named, where="--not-imputed")
        rows = read_analyses(src / "analyses.tsv").rows
        return cls(impute_set(rows, panel.ancestry, named), not_imputed_record(rows, named))

    @classmethod
    def resumed(cls, params: Mapping[str, Any]) -> _NotImputed:
        """What a checkpoint records: the Dense pass resumes with its own recorded impute
        set; the record is the Hybrid's (none in a checkpoint from before #579)."""
        record = params[HYBRID_COMPLETION_KEY].get(NOT_IMPUTED_KEY) or []
        impute = params.get("impute_analysis_ids")
        return cls(None if impute is None else set(impute), [dict(entry) for entry in record])


def _record_not_imputed(dense_dir: Path, not_imputed: _NotImputed) -> None:
    """Record the Analyses left Observed-Only by name in the completed Dense Component's
    `provenance.completion`, which the root copies up (`_dense_completion_provenance`)."""
    if not not_imputed.record:
        return
    store = open_store(dense_dir)
    completion = {**store.manifest.provenance["completion"], NOT_IMPUTED_KEY: not_imputed.record}
    provenance = {**store.manifest.provenance, "completion": completion}
    StagedRelease(dense_dir).write_manifest(replace(store.manifest, provenance=provenance))


def _overflow_floors(src: Path) -> ObservedMafFloors | None:
    """The observed MAF floors of the source's Ragged Overflow (#565): an Analysis's floor
    is of every association it observes, its Overflow's with its Dense Component's, which
    the Dense pipeline takes the lower of (`start_dense_completion`'s ``also_observed``).
    None where the source's `analyses.tsv` records the floors (#568): a Hybrid build records
    each over both components, and the Dense pipeline reads them from it."""
    analyses = read_analysis_records(src / "analyses.tsv")
    if recorded_floors(analyses) is not None:
        return None
    reader = CsrReader.open(
        src, source="complete-hybrid, the source's Ragged Overflow", requires_mask=False
    )
    return sequence_floors(reader, [a.analysis_id for a in analyses])


# ── Phase 2: crossover fold + shared-axis rebuild ───────────────────────────


def _read_overflow_columns(
    src: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """The source's Ragged Overflow as `offsets` and whole flat `variant_index`,
    `z`, `se` and `eaf` columns, and `n` where it keeps an `n` plane (ADR 0117; None
    otherwise), read through the Association Reader a window at a time.

    D1: the Overflow is carried across, so the reader refuses a cell the
    presence rule calls invalid, as the Dense Component's completion refuses
    one of its own. The Overflow is observed by construction (ADR 0026), so it
    owes no imputed mask.
    """
    reader = CsrReader.open(
        src, source="complete-hybrid, the source's Ragged Overflow", requires_mask=False
    )
    total = reader.structure.sequence_length
    variant_index = np.empty(total, dtype=np.int32)
    z, se, eaf = (np.empty(total, dtype=np.float32) for _ in range(3))
    n = np.empty(total, dtype=np.float64) if reader.carries_n else None
    for window in reader.windows():
        assert window.pos is not None
        rows = slice(int(window.pos[0]), int(window.pos[-1]) + 1)
        found = reader.read(window, expect_spaces=reader.spaces)
        variant_index[rows], z[rows], se[rows], eaf[rows] = (
            found.variant_index, found.z, found.se, found.eaf
        )
        if n is not None:
            assert found.n is not None, "a reader that carries n reads it with every window"
            n[rows] = found.n
    exact = _exact_overflow_se(src, se)
    offsets = reader.structure.offsets
    return offsets, variant_index, z, se if exact is None else exact, eaf, n


def _exact_overflow_se(src: Path, se: np.ndarray) -> np.ndarray | None:
    """The source Overflow's exact SEs (`ragged/se_exact`), which an Increment of a
    release whose `se` is `int8_residual` carries (ADR 0112 §3, #522), in place of the
    decoded `float16` ones, refused where they disagree with the plane on which cells
    hold an SE; None for every other source."""
    group = release_arrays(src)["ragged"]
    if SE_EXACT not in group:
        return None
    exact = np.asarray(group[SE_EXACT][:], dtype=np.float32)
    if exact.shape != se.shape or not np.array_equal(np.isnan(exact), np.isnan(se)):
        raise HybridCompletionError(
            f"{src}: ragged/{SE_EXACT} does not hold an SE exactly where ragged/se does")
    return exact


def _read_source_overflow(src: Path, *, cpras: bool) -> _SourceOverflow:
    """Read the observed source's Ragged Overflow Component and shared axis
    once: the crossover fold and the overflow rebuild share these arrays."""
    offsets, variant_index, z, se, eaf, n = _read_overflow_columns(src)
    used = set(np.unique(variant_index).tolist())
    vi_to_key: dict[int, str] = {}
    source_keys: dict[str, str | None] = {}
    rsids: dict[str, str] = {}
    with closing(open_store(src).variant_axis(aliases=False)) as axis:
        for row in source_records(axis, cpra=cpras):
            if row.variant_index in used:
                vi_to_key[row.variant_index] = row.key
            source_keys[row.key] = row.source_key
            if row.rsid:
                rsids[row.key] = row.rsid
    return _SourceOverflow(
        offsets=offsets,
        variant_index=variant_index,
        z=z,
        se=se,
        eaf=eaf,
        n_analyses=len(offsets) - 1,
        vi_to_key=vi_to_key,
        source_key_by_key=source_keys,
        rsid_by_alid=rsids,
        n=n,
    )


def _remap_shared_axis(
    dense: _CompletedDense, overflow: _SourceOverflow, src: Path, n_workers: int,
) -> _SharedAxis:
    """Fold panel crossovers into the completed Dense Component and rebuild
    the shared union axis (issue #99): an off-panel variant that became
    on-panel after completion has its real observed value folded in (marked
    ``imputed=0``) and is excluded from the rebuilt overflow."""
    overflow_alids = (
        np.array(
            [overflow.vi_to_key[int(v)] for v in overflow.variant_index],
            dtype=object,
        )
        if len(overflow.variant_index)
        else np.empty(0, dtype=object)
    )
    is_crossover = (
        np.array([alid in dense.alid_to_row for alid in overflow_alids], dtype=bool)
        if len(overflow_alids)
        else np.empty(0, dtype=bool)
    )
    folded, left_out = _stored_crossovers(overflow, is_crossover)
    overwritten = _Overwritten.read(dense, overflow, overflow_alids, folded)  # before the fold
    folded_se = _fold_panel_crossovers(
        dense.dir,
        dense.alid_to_row,
        overflow.offsets,
        overflow.z,
        overflow.se,
        overflow.eaf,
        overflow_alids,
        folded,
        dense_encoding=dense.encoding,
        src_n=overflow.n,
    )
    n_reclaimed_imputed = _publish_crossover_records(dense, src, overwritten, folded_se, left_out)
    n_imputed = dense.n_imputed - n_reclaimed_imputed
    if is_crossover.any():
        log.info(
            "%d off-panel association(s) crossed onto the newly-extended dense "
            "panel; folded in as real observations (%d had been imputed there, "
            "now corrected to the real value)",
            int(is_crossover.sum()),
            n_reclaimed_imputed,
        )
        # Rebuild the top-hit index complete_dense_store built from its
        # pre-patch z, then recount the Dense Component's Top-Hit Counts from it.
        build_dense_top_hit_indexes(dense.dir, encoding=dense.encoding, n_workers=n_workers)
        _recount_dense_hits(dense.dir)

    union = sorted_alids(set(dense.alids) | set(overflow_alids.tolist()))
    return _SharedAxis(
        alids=union,
        index={alid: i for i, alid in enumerate(union)},
        dense_alids=dense.alids,
        is_crossover=is_crossover,
        n_shared=len(union),
        n_panel=len(dense.alids),
        n_off_panel=len(union) - len(dense.alids),
        n_imputed=n_imputed,
    )


def _recount_dense_hits(dense_dir: Path) -> None:
    """Set the completed Dense Component's `n_hits_*` from its final tiers (#509).

    `complete_dense_store` counted the tiers it built before the crossover fold wrote
    observed values into the component; the rebuilt tiers then hold other rows. The
    counts are reset, so they are set rather than added onto, as `complete-ragged`
    does; the root later adds the Overflow's on top (`_finalize_completed_hybrid`)."""
    write_analyses_tsv(
        dense_dir,
        top_hits.add_hit_counts(dense_dir, reset_top_hit_counts(_read_analyses(dense_dir))),
    )


def _stored_crossovers(
    overflow: _SourceOverflow, is_crossover: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The crossovers the fold writes, and per Analysis those it leaves out.

    A crossover is judged as any association is (`storable`): one whose SE is
    above `float16`'s range -- only a source before format 0.2.3 holds one -- is
    not an association a Store holds (issue #338). It is not folded, so it
    replaces nothing: the Dense cell keeps what Dense completion put there,
    imputed or missing, as it would had the source never held the row. It is
    not in the rebuilt Overflow either, being a crossover, and it is counted.
    """
    n_analyses = overflow.n_analyses
    at = np.flatnonzero(is_crossover)
    if not len(at):
        return is_crossover, np.zeros(n_analyses, dtype=np.int64)
    analysis_of = np.repeat(np.arange(n_analyses), np.diff(overflow.offsets))
    kept = storable(
        CellValues(overflow.z[at], overflow.se[at], overflow.eaf[at]),
        analysis_of[at],
        n_analyses,
        where="complete-hybrid, the crossovers",
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    folded = is_crossover.copy()
    folded[at[~kept.stored]] = False
    return folded, kept.se_out_of_range


def _root_analyses(
    src: Path, dense_analyses: list[Analysis], overflow_left_out: np.ndarray
) -> list[Analysis]:
    """The completed root's Analyses: the completed Dense Component's, counting
    both components (issue #338) -- the Dense Component's own count, the source
    Overflow's carried forward where it is known, and what the rebuilt Overflow
    left out.

    The source Overflow's count is its root's less its Dense Component's: the
    two partition an Analysis's associations, as ADR 0032's counts do. A source
    before 0.2.3 records neither, so it is unknown and nothing is carried
    (`counted`).

    A 0.3.0 source's Dense Component has no `analyses.tsv` of its own (#472): it
    reads the root's, and so did its completion, which carried the root's count --
    both components' -- into the completed Dense Component's. The source Overflow's
    count is then already there, and this carries nothing more. The completed root
    counts what it would from the 0.2.3 form of the source, whose Dense Component
    carried only its own and this added the Overflow's.
    """
    root, dense = open_store(src), open_store(dense_component_path(src))
    carried_root = carried_counts(
        read_analysis_records(src / "analyses.tsv"), root.manifest.format_version,
        source=f"source release {src}",
    )
    carried_dense = carried_counts(
        sorted(read_analysis_records(dense.analyses_path), key=lambda a: int(a.analysis_index)),
        dense.manifest.format_version,
        source=f"source Dense Component {dense_component_path(src)}",
    )
    source_overflow = (
        None if carried_root is None or carried_dense is None else carried_root - carried_dense
    )
    if source_overflow is not None and (source_overflow < 0).any():
        raise HybridCompletionError(
            f"source release {src} counts fewer associations left out for an SE above "
            "float16's range than its Dense Component does"
        )
    return with_se_out_of_range(
        dense_analyses, counted(source_overflow, overflow_left_out), carried_forward=True
    )


@dataclass(frozen=True)
class _Overwritten:
    """The Dense cells the crossover fold is about to replace, read once before it
    writes, per Analysis: how many are imputed and how many missing (#362), how many of
    the missing ones the Dense pass skipped below the Analysis's observed MAF floor rather
    than failed to impute (#565, `FloorSkips`), and their SE codes counted as the Dense pass
    counted them (#390), None for a plane with no residual SE."""

    imputed: np.ndarray
    missing: np.ndarray
    se: SeExceptionCounts | None
    skipped: np.ndarray

    @classmethod
    def read(
        cls, dense: _CompletedDense, overflow: _SourceOverflow, alids: np.ndarray,
        folded: np.ndarray,
    ) -> _Overwritten | None:
        """The cells ``folded`` selects, located once and read once; None for none."""
        selected = np.flatnonzero(folded)
        if not len(selected):
            return None
        rows = np.asarray([dense.alid_to_row[alid] for alid in alids[selected]], dtype=np.int64)
        analyses = np.searchsorted(overflow.offsets[1:], selected, side="right")
        root = open_store(dense.dir).arrays(mode="r")
        grid = DenseGridReader.open(root, dense.encoding)
        status = grid.read(Cells.pairs(rows, analyses), expect_spaces=grid.spaces).status
        imputed = status == Status.IMPUTED
        se = None
        if dense.encoding.se.is_residual:
            se = SeExceptionCounts.zeros(overflow.n_analyses)
            se.add(root["se"].vindex[rows, analyses], analyses, imputed.astype(np.uint8))
        missing = status == Status.MISSING
        skipped = (
            missing & dense.skips.skipped(rows, analyses) if dense.skips is not None
            else np.zeros(len(rows), dtype=bool)
        )
        return cls(
            np.bincount(analyses[imputed], minlength=overflow.n_analyses),
            np.bincount(analyses[missing], minlength=overflow.n_analyses),
            se,
            np.bincount(analyses[skipped], minlength=overflow.n_analyses),
        )


def _publish_crossover_records(
    dense: _CompletedDense, src: Path, overwritten: _Overwritten | None,
    folded_se: SeExceptionCounts | None, left_out: np.ndarray,
) -> int:
    """Bring the Dense Component's records to the cells the fold left, writing
    `analyses.tsv` once and the manifest once; return how many overwritten cells
    were imputed.

    A real Overflow observation replaces a completion attempt, and the Dense phase did
    not see the Overflow, so its records still count the imputed and missing cells the
    fold overwrote. Each is taken off once, from `_Overwritten`: `analyses.tsv`'s
    imputed total, with `eaf_scope` derived again from what remains, and the manifest's
    `n_imputed` and `n_missing_imputation_failed` (spec §9). The `completion_quality`
    rows are left as completion wrote them: they are each block's attempts, and an
    overwritten cell is one of them (#362; spec §12). The `se_exceptions` record is the
    Dense pass's less the cells overwritten, plus the fold's own (#390). The crossovers
    `_stored_crossovers` left out are counted in the component's own count and its
    completion's `observed` part: each would have been a cell of it (#338, ADR 0068)."""
    if overwritten is None and not left_out.any():
        return 0
    store = open_store(dense.dir)
    analyses = _read_analyses(dense.dir)
    completion = dict(store.manifest.provenance["completion"])
    if overwritten is not None:
        analyses = _unskipped(_reclaimed(analyses, dense, src, overwritten.imputed), overwritten)
        completion |= _less_overwritten(
            completion, overwritten, folded_se, floored=dense.skips is not None
        )
    if left_out.any():
        log_se_out_of_range(
            left_out, [a.analysis_id for a in analyses], where="complete-hybrid, the crossovers"
        )
        analyses = with_se_out_of_range(analyses, left_out, carried_forward=True)
        recorded = LeftOut.from_provenance(completion, len(left_out))
        completion[SE_OUT_OF_RANGE_KEY] = (
            recorded + LeftOut.of(left_out, np.zeros_like(left_out))
        ).provenance()
    write_analyses_tsv(dense.dir, analyses)
    provenance = {**store.manifest.provenance, "completion": completion}
    StagedRelease(dense.dir).write_manifest(replace(store.manifest, provenance=provenance))
    return 0 if overwritten is None else int(overwritten.imputed.sum())


def _less_overwritten(
    completion: Mapping[str, Any], overwritten: _Overwritten,
    folded_se: SeExceptionCounts | None, *, floored: bool,
) -> dict[str, Any]:
    """The completion record's totals less the cells the fold overwrote, and its
    `se_exceptions` less theirs plus the fold's own, for a residual SE (#362, #390)."""
    corrected: dict[str, Any] = {
        "n_imputed": int(completion["n_imputed"]) - int(overwritten.imputed.sum()),
        # A skipped cell is not among the failed ones (#565), so only a failed one is taken off.
        "n_missing_imputation_failed": (
            int(completion["n_missing_imputation_failed"])
            - int((overwritten.missing - overwritten.skipped).sum())
        ),
        # What the crossover overwrote, which a block's quality row still counts as an
        # attempt (spec §12): `completion.quality_counts` needs it to judge the row.
        CROSSOVER_OVERWRITTEN: dict(zip(
            CROSSOVER_PARTS, (overwritten.imputed.tolist(), overwritten.missing.tolist()),
            strict=True)),
    }
    if floored:
        # Of the missing ones, those skipped below the floor: `completion.below_floor_total`
        # holds the skip total to the blocks' rows less these (#565 fix round 2).
        corrected[CROSSOVER_OVERWRITTEN][N_BELOW_FLOOR] = overwritten.skipped.tolist()
    if overwritten.se is not None and folded_se is not None:
        record = corrected_se_exception_record(
            completion["se_exceptions"], overwritten.se, folded_se
        )
        report_se_exceptions(record, where="complete-hybrid")
        corrected["se_exceptions"] = record
    return corrected


def _unskipped(analyses: list[Analysis], overwritten: _Overwritten) -> list[Analysis]:
    """``analyses`` with each skip total below the floor less the skipped cells the crossover
    filled with an observation (#565); a 0.3 completion's records none."""
    return [
        a if a.completion_n_below_floor_total is None else replace(
            a, completion_n_below_floor_total=str(
                int(a.completion_n_below_floor_total)
                - int(overwritten.skipped[int(a.analysis_index)])
            ),
        )
        for a in analyses
    ]


def _reclaimed(
    analyses: list[Analysis], dense: _CompletedDense, src: Path, reclaimed: np.ndarray
) -> list[Analysis]:
    """``analyses`` with each imputed total less what the crossover reclaimed, and
    `eaf_scope` derived from it as completion derives it (`eaf_scope_holding`)."""
    source = {int(a.analysis_index): a for a in read_analysis_records(src / "analyses.tsv")}
    carries_reference = dense.encoding.eaf.reference
    corrected = []
    for a in analyses:
        ai = int(a.analysis_index)
        total = int(a.completion_n_imputed_total) - int(reclaimed[ai])
        scope = eaf_scope_holding(source[ai], total, carries_reference)
        corrected.append(replace(a, completion_n_imputed_total=str(total), eaf_scope=scope))
    return corrected


# ── Phase 3: shared tables + overflow rebuild ───────────────────────────────


@dataclass(frozen=True)
class _OverflowWrite:
    n_associations: int
    left_out: np.ndarray
    dbsnp: dict[str, Any] | None


def _carry_collisions(
    src: Path, staged: Path, axis: _SharedAxis, record: CollisionRecord | None,
) -> None:
    """The source's collision record (`store.collisions`) on the completed axis, carried
    by ALID: completion adds panel rows, so a row's number moves and its variant does not.
    A source that records none leaves none (spec §2c)."""
    if record is None:
        return
    with closing(open_store(src).variant_axis(aliases=False)) as held:
        space = release_spaces(src).variant

        def moved(rows: np.ndarray) -> list[int]:
            alids = held.alid_index.alids(rows, expect_space=space)
            return [axis.index[str(alid)] for alid in alids]

        known = None if record.known is None else moved(record.known)
        CollisionRecord.of(moved(record.collided), known).write(staged)


def _write_shared_tables_and_overflow(
    staged: StagedRelease,
    src: Path,
    src_manifest: StoreManifest,
    dense: _CompletedDense,
    axis: _SharedAxis,
    overflow: _SourceOverflow,
    naming: BuildDbsnp | None,
    collision_record: CollisionRecord | None,
) -> _OverflowWrite:
    """Write the shared variant table and dense_to_shared map on the
    completed axis, then rebuild the overflow CSR on its remapped shared
    indices minus the folded crossovers. Returns the overflow association
    count, and per Analysis the rows the rebuild left out for an SE above
    `float16`'s range -- only a source before format 0.2.3 holds one (#338).

    Completion writes into the source's arrays in the source's encoding --
    never re-encoding data an operator asked only to complete (ADR 0038 §4).
    The completed Dense Component's analyses.tsv already carries
    completed_against; writing it back at the shared root is the one place
    Analysis metadata is written, not a second provenance carry.
    """
    source_by_alid = {a: overflow.source_key_by_key.get(a) for a in axis.alids}
    dbsnp_provenance = write_variant_table(
        staged.path, axis.alids, source_by_alid, overflow.rsid_by_alid,
        cpras=carries_cpra(src_manifest.format_version), dbsnp=naming,
    )
    if naming is not None and dbsnp_provenance is None:
        raise HybridCompletionError("the completed shared axis did not record dbSNP provenance")
    _carry_collisions(src, staged.path, axis, collision_record)
    dense_to_shared = np.array([axis.index[a] for a in axis.dense_alids], dtype=np.int32)
    np.save(dense_to_shared_path(staged.path), dense_to_shared)

    # Every Overflow cell is an observation decoded from the source, so it keeps the
    # value it decodes to (#390): re-coded against the shared model, it is an exact
    # exception where no code reaches it.
    csr = RaggedCSRWriter(axis.n_shared, carried=True)
    # The Ragged Overflow's per-variant baselines travel with its values
    # across the shared-axis remap (ADR 0037 §2): recomputing them from the
    # decoded frequencies would re-quantise every cell against a moved baseline.
    overflow_baseline = _remapped_overflow_baseline(
        src, overflow.vi_to_key, axis.index, axis.n_shared
    )
    for ai in range(overflow.n_analyses):
        new_vi, z, se, eaf, n = _remapped_analysis_arrays(ai, overflow, axis)
        csr.add_analysis(
            new_vi, z, se, eaf=eaf, n=n, where=f"complete-hybrid, the Overflow {ai}",
            phenotype_sd=PhenotypeSd.APPLIED,
        )
    csr.flush(
        staged.path,
        src_manifest.encoding,
        eaf_baseline=overflow_baseline,
        se_coefficients=_shared_se_coefficients(dense.dir, src_manifest.encoding),
        exact_se=SE_EXACT in release_arrays(src)["ragged"],
    )
    build_variant_index(staged.path, n_axis=axis.n_shared)
    return _OverflowWrite(csr.n_associations, csr.se_out_of_range, dbsnp_provenance)


def _remapped_analysis_arrays(
    analysis_index: int,
    overflow: _SourceOverflow,
    axis: _SharedAxis,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """The rebuilt overflow arrays for one Analysis: its source associations
    remapped onto the completed shared axis with folded crossovers dropped,
    sorted ascending by shared index, each with its stored N where the Overflow
    keeps them (``n``, NaN where it holds none; None where it keeps no plane).

    ``eaf`` is None when the Analysis's slice carries no usable frequency, so
    the flat EAF array stays aligned with z/se whatever mix an Analysis has
    (ADR 0036); observed EAF itself survives the remap untouched.
    """
    s, e = int(overflow.offsets[analysis_index]), int(overflow.offsets[analysis_index + 1])
    empty: tuple[np.ndarray, np.ndarray, np.ndarray, None, np.ndarray | None] = (
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.float32),
        None,
        None if overflow.n is None else np.empty(0, dtype=np.float64),
    )
    if e == s:
        return empty
    keep = ~axis.is_crossover[s:e]
    if not keep.any():
        return empty
    new_vi = np.array(
        [axis.index[overflow.vi_to_key[int(v)]] for v in overflow.variant_index[s:e][keep]],
        dtype=np.int32,
    )
    order = np.argsort(new_vi, kind="stable")
    z = overflow.z[s:e][keep].astype(np.float32)[order]
    se = overflow.se[s:e][keep].astype(np.float32)[order]
    eaf = overflow.eaf[s:e][keep].astype(np.float32)
    return (
        new_vi[order],
        z,
        se,
        eaf[order] if np.isfinite(eaf).any() else None,
        None if overflow.n is None else overflow.n[s:e][keep][order],
    )


def _shared_se_coefficients(dense_dir: Path, source_encoding: StoreEncoding) -> np.ndarray | None:
    """The shared residual-SE coefficients, read from the completed Dense
    Component.

    The Ragged Overflow has no imputed cells and declares no ``eaf_reference``
    -- each component's plan describes that component (ADR 0037 §4) -- but the
    residual fit itself is shared, so the overflow is coded against the Dense
    Component's coefficients.
    """
    if not source_encoding.se.is_residual:
        return None
    coefficients = se_coefficients(release_arrays(dense_dir))
    if coefficients is None:
        raise HybridCompletionError(
            f"{dense_dir}: its se plane is residual but it holds no se_coefficients"
        )
    return coefficients


# ── Phase 4: manifest + finalization ────────────────────────────────────────


def _finalize_completed_hybrid(
    staged: StagedRelease,
    src_manifest: StoreManifest,
    release_id: str | None,
    analyses: list[Analysis],
    axis: _SharedAxis,
    overflow: _SourceOverflow,
    written: _OverflowWrite,
) -> None:
    """Write the reference-completed Hybrid manifest, the overflow top-hit
    index, and the shared analyses.tsv rollup over both components."""
    # The manifest precedes analyses.tsv: overview.html reads manifest.json
    # fresh from output_path for its header (ADR 0032).
    new_release = release_id or f"{src_manifest.release_id}-completed"
    dense_completion = _dense_completion_provenance(staged.path)
    increment_source = src_manifest.provenance.get(INCREMENT_SOURCE)
    if isinstance(increment_source, Mapping) and (
        dense_completion.get("ld_panel_digest") != increment_source["ld_panel_digest"]
    ):
        raise PinError("the completed Dense Component's LD panel differs from the source record")
    manifest = _write_completed_manifest(
        staged,
        src_manifest,
        new_release,
        axis.n_shared,
        overflow.n_analyses,
        axis.n_panel,
        axis.n_off_panel,
        axis.n_imputed,
        dense_completion=dense_completion,
        written=written,
    )

    build_ragged_top_hit_indexes(staged.path, encoding=src_manifest.encoding)
    # Dense Component counts already live on `analyses` (read back from
    # complete_dense_store's already-completed output); add the Ragged
    # Overflow Component's counts on top -- the two partition an Analysis's
    # associations disjointly (ADR 0032).
    write_analyses_tsv(staged.path, top_hits.add_hit_counts(staged.path, analyses))
    # The completed Dense Component names its rows through the map alone (#472). The
    # root manifest was written above, so from here `shared_axis_root` reads the
    # component as one that shares the axis: the copies go next, and nothing between
    # opens it (the order `shared_axis_root` names).
    _drop_dense_copies(staged.path, axis, manifest.format_version)

    log.info(
        "Hybrid completion complete: %d shared variants (%d panel + %d off-panel), "
        "%d imputed dense cells, %d overflow associations (observed-only)",
        axis.n_shared,
        axis.n_panel,
        axis.n_off_panel,
        axis.n_imputed,
        written.n_associations,
    )


def _drop_dense_copies(staged_path: Path, axis: _SharedAxis, version: str) -> None:
    """Check the shared row map, then drop the Dense writer's standalone copies."""
    dense_dir = dense_component_path(staged_path)
    require_panel_mapped(
        staged_path, np.load(dense_to_shared_path(staged_path)), axis.dense_alids,
        cpras=carries_cpra(version),
    )
    layout, state = PrimaryStorageLayout.DENSE, CompletionState.REFERENCE_COMPLETED
    standalone = envelope_at(layout, version, state, dense_component=False)
    component = envelope_at(layout, version, state, dense_component=True)
    for name in sorted(standalone - component):
        (dense_dir / name).unlink()
    if carries_cpra(version):
        # Before embedding, the strict reader can open the temporary Dense
        # Store on its own. Only the shared Variant Axis owns dbSNP in the result.
        manifest = StoreManifest.load(dense_dir)
        provenance = dict(manifest.provenance)
        del provenance["dbsnp"]
        StagedRelease(dense_dir).write_manifest(replace(manifest, provenance=provenance))


def _fold_panel_crossovers(
    dense_dir: Path,
    dense_alid_to_row: dict[str, int],
    offsets: np.ndarray,
    src_z: np.ndarray,
    src_se: np.ndarray,
    src_eaf: np.ndarray,
    overflow_alids: np.ndarray,
    is_crossover: np.ndarray,
    dense_encoding: StoreEncoding,
    src_n: np.ndarray | None = None,
) -> SeExceptionCounts | None:
    """Write every crossover association's real observed value into the
    completed Dense Component at ``(dense_row, analysis)``, marked
    ``imputed=0``, in place of whatever dense completion computed there.

    ``is_crossover`` is a boolean mask over the flat source-overflow
    association array (same order/length as ``overflow_alids``/``src_z``/
    ``src_se``/``src_eaf``); ``offsets`` partitions that flat array by analysis, exactly
    as the sequence's own ``offsets`` array does. What it overwrites is
    `_Overwritten`, read before this writes -- see the module docstring
    (issue #99). A crossover of an Analysis with a column of the Dense Component's `n`
    grid takes its stored N there with it (``src_n``, ADR 0117, #587). Returns the SEs it
    wrote, per Analysis, for a residual SE (#390).
    """
    if not is_crossover.any():
        return None
    n_analyses = len(offsets) - 1
    assoc_ai = np.repeat(np.arange(n_analyses), np.diff(offsets))
    crossover_idx = np.flatnonzero(is_crossover)

    row_idx = np.fromiter(
        (dense_alid_to_row[overflow_alids[k]] for k in crossover_idx),
        dtype=np.int64,
        count=len(crossover_idx),
    )
    col_idx = assoc_ai[crossover_idx].astype(np.int64)
    values = _Crossed(*(src[crossover_idx].astype(np.float32) for src in (src_z, src_se, src_eaf)))
    # Judged before any plane is written: an N with nowhere to go stops the fold first.
    sizes = None if src_n is None else _crossover_sample_sizes(
        dense_encoding, row_idx, col_idx, src_n[crossover_idx])
    encoded_se = _write_crossover_cells(dense_dir, dense_encoding, row_idx, col_idx, values)
    if sizes is not None:
        _fold_sample_sizes(dense_dir, sizes)
    return _fold_se_counts(encoded_se, col_idx, n_analyses, dense_encoding)


class _GridCells(NamedTuple):
    """Crossover Ns bound for the `n` grid: each one's row, grid column and N."""

    rows: np.ndarray
    columns: np.ndarray
    n: np.ndarray


def _crossover_sample_sizes(
    dense_encoding: StoreEncoding, rows: np.ndarray, cols: np.ndarray, n: np.ndarray,
) -> _GridCells | None:
    """The crossovers' stored Ns at their `n` grid cells, column `at` of the grid's column
    map; None when none holds an N. An Analysis without a column keeps no N, so its
    Overflow rows hold none either; one that does is refused, by Analysis, whether the
    Dense Component has a narrow grid or none: dropping it would lose the N the source
    kept."""
    held = np.isfinite(n)
    grid = dense_encoding.n_grid
    columns = np.array([] if grid is None else grid.analysis_index, dtype=np.int64)
    at = np.searchsorted(columns, cols)
    flagged = np.zeros(len(cols), dtype=bool)
    inside = at < len(columns)
    flagged[inside] = columns[at[inside]] == cols[inside]
    if (held & ~flagged).any():
        k = int(np.flatnonzero(held & ~flagged)[0])
        raise HybridCompletionError(
            f"a crossover of analysis_index {int(cols[k])} holds an N, but the Dense "
            "Component's n grid has no column for it (ADR 0117)"
        )
    if not held.any():
        return None
    return _GridCells(rows[held], at[held], n[held])


def _fold_sample_sizes(dense_dir: Path, sizes: _GridCells) -> None:
    """Each crossover's stored N, written into the completed Dense Component's `n` grid at
    its cell; the cell held the missing code, as a fill or a cell completion never reached
    does."""
    root = open_group_for_write(dense_dir / "data.zarr", "a")
    # The grid's cells are its own coordinates, column `at` of the column map, so they
    # are partitioned for its placement on their own (#592).
    grid_cells = CellPartitions(sizes.rows, sizes.columns)
    write_shard_groups(
        root[N_GRID_ARRAY], grid_cells.of(root[N_GRID_ARRAY]), encode_sample_sizes(sizes.n)
    )


class _Crossed(NamedTuple):
    """The crossover observations' values, one per cell, each `float32`."""

    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray


def _write_crossover_cells(
    dense_dir: Path,
    dense_encoding: StoreEncoding,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    values: _Crossed,
) -> np.ndarray:
    """Encode the crossover observations at their Dense cells, write them and an
    Increment's exact SEs with them, and return the SE codes."""
    root = open_group_for_write(dense_dir / "data.zarr", "a")
    # One encode under the Dense Component's own plan, and every side table
    # rewritten with its plane. The crossed-over cell's EAF moves with its z/se
    # (ADR 0036): the fold writes one real observation, not two. It is coded
    # against the Dense Component's baseline, and its SE against that decoded
    # EAF -- the observation's, since the cell is written as observed
    # (`imputed=0`) and so the panel's frequency never stands in for it.
    encoded = AssociationCodec.of_component(root, dense_encoding).encode(
        CellValues(
            values.z,
            values.se,
            values.eaf if "eaf" in root else None,
            imputed=np.zeros(len(row_idx), dtype=np.uint8) if "imputed" in root else None,
        ),
        Placement.pairs(row_idx, col_idx, int(root["z"].shape[1])),
        where="complete-hybrid, a crossover fold",
        # Observations decoded from the Ragged source: exact under this plan too (#390).
        carried=np.ones(len(row_idx), dtype=bool),
    )
    _refuse_unjudged_crossovers(encoded.storable.se_out_of_range)
    # The cells partitioned once per placement, and every plane of a placement handed
    # that one partition: each plane rewrites each touched shard once and whole (#592).
    cells = CellPartitions(row_idx, col_idx)
    write_dense_cells(root, dense_encoding, row_idx, col_idx, encoded, cells=cells)
    if R2_PRED in root:
        # A 0.4.0 component marks an observed cell by code 255 and no score (§15.1): the
        # crossover is an observation, so it stands in place of whatever fill was there.
        write_shard_groups(
            root[R2_PRED], cells.of(root[R2_PRED]), np.full(len(row_idx), R2_NONE, np.uint8)
        )
    _fold_exact_se(root, cells, values.se)
    se_codes: np.ndarray = encoded.se
    return se_codes


def _fold_exact_se(root: Any, cells: CellPartitions, se: np.ndarray) -> None:
    """An Increment's exact SEs (`se_exact`, #522) moved with the crossover observations
    they belong to, each touched shard rewritten whole; nothing for a Dense Component that
    carries none."""
    if SE_EXACT in root:
        write_shard_groups(root[SE_EXACT], cells.of(root[SE_EXACT]), se)


def _fold_se_counts(
    codes: np.ndarray, analyses: np.ndarray, n_analyses: int, encoding: StoreEncoding
) -> SeExceptionCounts | None:
    """The SEs the fold wrote, per Analysis, as observed cells; None without a residual SE."""
    if not encoding.se.is_residual:
        return None
    counts = SeExceptionCounts.zeros(n_analyses)
    counts.add(codes, analyses, np.zeros(len(analyses), dtype=np.uint8))
    return counts


def _refuse_unjudged_crossovers(left_out: np.ndarray) -> None:
    """`_stored_crossovers` judged every crossover already; one the fold's own
    gate leaves out would be written missing over what Dense completion put there."""
    if left_out.any():
        raise HybridCompletionError(
            f"the crossover fold was handed {int(left_out.sum()):,} crossover(s) with an SE "
            "above float16's range, which it must not write"
        )


def _read_analyses(dense_dir: Path) -> list[Analysis]:
    return sorted(
        read_analysis_records(dense_dir / "analyses.tsv"), key=lambda a: int(a.analysis_index)
    )


#: Keys the outer Hybrid manifest copies up from its Dense Component, and
#: cannot be written without. `ld_panel_id` and `ancestry` are the panel
#: identity that `eaf_reference` made load-bearing (issue #116); `method` says
#: how the cells were filled.
_REQUIRED_DENSE_COMPLETION_KEYS = ("method", *PANEL_FIELDS, "ancestry")


def _dense_completion_provenance(staged_path: Path) -> Mapping[str, Any]:
    """The completed Dense Component's own `provenance["completion"]`.

    The Hybrid release is completed by completing that component, so the panel
    identity is a fact recorded there. Copying it up is how the outer manifest
    states it without a second, independently-stamped copy that could disagree.

    Raises rather than degrading. A completed Hybrid manifest with a null
    `ld_panel_id` is not a smaller answer than one with the panel named -- it
    is a release that cannot say which panel its imputed frequencies came from,
    and nothing downstream would notice (CONTRIBUTING.md, "fail loudly over
    degrading quietly").
    """
    component = dense_component_path(staged_path)
    try:
        provenance = open_store(component).manifest.provenance
    except Exception as exc:
        raise HybridCompletionError(
            f"the Dense Component just written at {component} could not be read back to "
            f"copy up its completion provenance: {exc}"
        ) from exc
    completion = provenance.get("completion")
    if not isinstance(completion, dict):
        raise HybridCompletionError(
            f"the completed Dense Component at {component} records no completion "
            "provenance, so the Hybrid release cannot state which LD panel its imputed "
            "cells came from (issue #116)"
        )
    missing = [k for k in _REQUIRED_DENSE_COMPLETION_KEYS if not completion.get(k)]
    if missing:
        raise HybridCompletionError(
            f"the completed Dense Component at {component} records completion provenance "
            f"without {', '.join(missing)}; the Hybrid release would name no panel for "
            "the frequencies its imputed cells carry (issue #116)"
        )
    return dict(completion)


def _write_completed_manifest(
    staged: StagedRelease,
    src_manifest: StoreManifest,
    release_id: str,
    n_variants: int,
    n_analyses: int,
    n_panel: int,
    n_off_panel: int,
    n_imputed: int,
    dense_completion: Mapping[str, Any],
    written: _OverflowWrite,
) -> StoreManifest:
    manifest = StoreManifest(
        # Preserved with the format version below: a completed release is
        # written into its source's arrays, so it is in its source's encoding.
        encoding=src_manifest.encoding,
        store_id=src_manifest.store_id,
        release_id=release_id,
        # The source's features -- see ADR 0038 §4 and the dense path, which
        # checked it writable before any work began -- and the count every
        # completion records: a 0.2.2 source completes to 0.2.3 (issue #338).
        format_version=(
            COLLISION_RECORD_FORMAT_VERSION
            if src_manifest.format_version == COLLISION_RECORD_FORMAT_VERSION
            else completed_manifest_version(src_manifest.format_version, src_manifest)
        ),
        primary_layout=PrimaryStorageLayout.HYBRID,
        # Preserved, not re-decided: a completion fills the Dense Component's
        # missing cells, so it neither widens nor narrows what the release
        # retains -- the source's coverage is the completed release's (#298).
        association_coverage=src_manifest.association_coverage,
        completion_state=CompletionState.REFERENCE_COMPLETED,
        reference_assembly=src_manifest.reference_assembly,
        created_at=datetime.now(UTC).isoformat(),
        provenance=_completed_hybrid_provenance(
            staged,
            src_manifest,
            variants=n_variants,
            analyses=n_analyses,
            panel=n_panel,
            off_panel=n_off_panel,
            overflow=written.n_associations,
            imputed=n_imputed,
            dense_completion=dense_completion,
            left_out=LeftOut.from_provenance(dense_completion, n_analyses)
            + LeftOut.of(written.left_out, np.zeros_like(written.left_out)),
            dbsnp=written.dbsnp,
        ),
        cpra_normal_form_entry=src_manifest.cpra_normal_form_entry,
    )
    staged.write_manifest(manifest)
    return manifest


def _completed_hybrid_provenance(
    staged: StagedRelease,
    src_manifest: StoreManifest,
    *,
    dense_completion: Mapping[str, Any],
    variants: int,
    analyses: int,
    panel: int,
    off_panel: int,
    overflow: int,
    imputed: int,
    left_out: LeftOut,
    dbsnp: dict[str, Any] | None,
) -> dict[str, Any]:
    """A completed Hybrid release's provenance: the source's, restamped, with
    what the completion left out for an SE above `float16`'s range across both
    components: the Dense Component's parts and the rebuilt Overflow's (#338)."""
    return {
        **src_manifest.provenance,
        **({"dbsnp": dbsnp} if dbsnp is not None else {}),
        "source_release_id": src_manifest.release_id,
        "hybrid": {
            **src_manifest.provenance.get("hybrid", {}),
            "dense_component": DENSE_SUBDIR,
            "n_panel": panel,
            "n_off_panel": off_panel,
            "n_overflow_associations": overflow,
            **_dense_component_layout(staged.path),
        },
        "n_variants": variants,
        "n_analyses": analyses,
        "ragged": with_variant_index(
            staged.path,
            {
                key: value
                for key, value in src_manifest.provenance.get("ragged", {}).items()
                if key != "by_variant"
            },
        ),
        "completion": _completed_hybrid_completion(
            src_manifest, dense_completion, imputed=imputed, left_out=left_out
        ),
    }


def _completed_hybrid_completion(
    src_manifest: StoreManifest, dense_completion: Mapping[str, Any], *, imputed: int,
    left_out: LeftOut,
) -> dict[str, Any]:
    """The completed Hybrid root's `provenance.completion`: the source's, with the Dense
    Component's panel, method and ancestry, and the Analyses it left uncompleted by name."""
    return {
        **src_manifest.provenance.get("completion", {}),
        # The panel this release was completed against, at the top
        # level and not only inside the Dense Component: "one panel per
        # completed store" is load-bearing once `eaf_reference` holds
        # that panel's frequencies, so it is recorded where a reader of
        # the Hybrid store looks (issue #116).
        "method": dense_completion["method"],
        **panel_fields(dense_completion),
        "ancestry": dense_completion["ancestry"],
        **(
            {key: dense_completion[key] for key in ("panel_indels", "panel_snvs_unplaced")}
            if carries_cpra(src_manifest.format_version) else {}
        ),
        "component_completed": "dense",
        "overflow_completion_state": "observed_only",
        "n_imputed_dense": imputed,
        SE_OUT_OF_RANGE_KEY: left_out.provenance(),
        **({NOT_IMPUTED_KEY: dense_completion[NOT_IMPUTED_KEY]}
           if NOT_IMPUTED_KEY in dense_completion else {}),
    }


def _dense_component_layout(staged_path: Path) -> dict[str, Any]:
    """The completed Dense Component's real layout, from its own root attrs.

    The source's `provenance.hybrid` records the **observed** component's chunk
    and shard; completion changes the axis, so re-recording the observed shapes
    would describe arrays the completed component does not have -- the
    recorded-layout rule (issue #245, #248) rejects that, and a reader sizing
    reads from it would decode the wrong blocks.
    """
    attrs = dict(release_arrays(dense_component_path(staged_path)).attrs)
    return {
        key: attrs[key]
        for key in ("chunk_shape", "shard_shape", "compressor", "zarr_format")
        if key in attrs
    }


def _remapped_overflow_baseline(
    source_path: Path,
    vi_to_key: Mapping[int, str],
    new_shared_index: Mapping[str, int],
    n_shared: int,
) -> np.ndarray | None:
    """The source overflow's `eaf_baseline`, moved onto the completed axis.

    A variant with no overflow association after the remap keeps a NaN
    baseline: it has no cell to code against one.
    """
    src_baseline = eaf_baseline(sequence_arrays(source_path))
    if src_baseline is None:
        return None
    old_to_new = np.full(len(src_baseline), -1, dtype=np.int64)
    for src_index, key in vi_to_key.items():
        new_index = new_shared_index.get(key)
        if new_index is not None and 0 <= int(src_index) < len(src_baseline):
            old_to_new[int(src_index)] = new_index
    return scatter_onto_axis(
        np.asarray(src_baseline, dtype=np.float32), old_to_new, int(n_shared)
    )


def scatter_onto_axis(
    values: np.ndarray, old_to_new: np.ndarray, n_after: int, fill: Any = np.nan
) -> np.ndarray:
    """A per-variant array moved onto a new axis: `values[i]` lands at `old_to_new[i]`,
    an old row with no image (-1) leaves, and a new row no old one maps to holds `fill`.
    Completion moves the Overflow's `eaf_baseline` onto the completed axis by it, and
    splice moves every per-variant Overflow array onto the spliced one (#521)."""
    out = np.full(int(n_after), fill, dtype=values.dtype)
    kept = old_to_new >= 0
    out[old_to_new[kept]] = values[kept]
    return out
