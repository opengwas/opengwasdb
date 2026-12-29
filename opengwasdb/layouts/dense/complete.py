"""Dense Reference Completion — enhancement pipeline.

Builds a Dense Reference-Completed Store Release from a Dense Observed-Only
`gwas`-coverage source, per ADR 0022 (dense axis = source ∪ reference panel)
and ADR 0023 (LD-block process-pool parallelism with checkpointed resume).

Pipeline shape:
  Phase 1 (sequential): enumerate the genome-wide LD block set, build the
    union variant axis, seed z/se from the source, compute the per-Analysis
    n_missing_off_panel scalar.
  Phase 2 (parallel, n_workers processes over LD blocks): each worker opens
    the source store and LD panel itself, imputes serially per Analysis
    within its block, and writes its own checkpoint file.
  Phase 3: shard the block results' fills by row band and write the
    completed planes a band at a time, across the same worker count (each band
    read once, completed and encoded whole, #321); then completion_quality
    rows, top-hit indexes, and manifest.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from ogquery.associations.dense_n import DenseNGrid

from opengwasdb.build.ordered_pool import KEPT_FREE_BYTES, RESULTS_HELD_PER_WORKER, ordered_map
from opengwasdb.completion.ancestry_filter import derive_impute_analysis_ids
from opengwasdb.completion.block import (
    COMPLETION_METHOD,
    REGION_CAP_BP,
    BlockScoring,
    ObservedRead,
    ScoringPlan,
    read_as_planned,
    read_with_sample_sizes,
    run_block,
)
from opengwasdb.completion.checkpoint import (
    CHECKPOINT_FORMAT,
    CPRA_CHECKPOINT_FORMAT,
    HYBRID_COMPLETION_KEY,
    PREPARED_PANEL_DIR,
    BlockCompletionResult,
    checked_panel_version,
    checkpoint_blocks_dir,
    checkpoint_dir_for,
    checkpoint_options,
    checkpointed_observations,
    checkpointed_panel,
    cpra_checkpoint_inputs,
    protect_panel_reads,
    read_checkpoint_params,
    record_panel_changes,
    require_fresh_destination,
    require_same_cpra_inputs,
    require_same_panel,
    sanitize_block_id,
    start_checkpoint,
    write_block_checkpoint,
)
from opengwasdb.completion.crossover_cells import (
    CrossoverCells,
    CrossoverError,
    CrossoverSource,
    Gathered,
    Overwritten,
)
from opengwasdb.completion.fill_shards import (
    CONFLICTED,
    FILL_RECORD_DTYPE,
    FillScores,
    OwnedRowFrequencies,
    ShardKey,
    apply_fill_batch,
    band_column_shard,
    by_row_band_and_column,
    clear_conflicted,
    fill_shard_path,
    iter_fill_records,
    log_dropped,
    owned_row_frequencies,
    shard_checkpoint_fills,
    sorted_union_map,
)
from opengwasdb.completion.genome import CompletionGenome, completion_genome
from opengwasdb.completion.hybrid_checkpoint import (
    FINALISATION_FORMAT,
    BandRecords,
    Finalisation,
    band_shard_files,
    bindings_digest,
    implementation,
)
from opengwasdb.completion.increment import check_increment_inputs
from opengwasdb.completion.keys import SourceVariant, axis_series, source_records
from opengwasdb.completion.ld_panel import (
    BlockPlacement,
    BoundPanel,
    LDBlock,
    OpenedPanel,
    PanelIdentity,
    PanelIndelReference,
    PanelPlacement,
    PanelSource,
    ceded_at_end,
    check_panel_has_chromosomes,
    list_all_blocks,
    open_panel_indel_reference,
    panel_chromosomes,
    panel_key_variant,
)
from opengwasdb.completion.manifest import (
    R2_PRED_BASIS,
    R2_PRED_BASIS_KEY,
    build_completion_provenance,
    completed_release_manifest,
)
from opengwasdb.completion.naming import (
    completion_dbsnp,
    dbsnp_checkpoint_inputs,
    resume_completion_dbsnp,
)
from opengwasdb.completion.options import DEFAULT_OPTIONS, CompletionOptions
from opengwasdb.completion.parallel import block_bytes, run_block_tasks
from opengwasdb.completion.prepared_panel import (
    cpra_blocks,
    cpra_reference_eaf,
    prepared_block_path,
    read_prepared_block,
)
from opengwasdb.completion.r2_score import ReferenceSampleSizes, reference_n_text
from opengwasdb.completion.reference_eaf import (
    available_reference_eaf,
    completed_eaf_scope,
    panel_reference_eaf,
)
from opengwasdb.completion.schema import (
    below_floor_totals,
    completion_quality_rollup,
    create_completion_quality_table,
)
from opengwasdb.completion.se_exceptions import report_se_exceptions, se_exception_record
from opengwasdb.completion.se_out_of_range import PROVENANCE_KEY as SE_OUT_OF_RANGE_KEY
from opengwasdb.completion.se_out_of_range import LeftOut, carried_counts
from opengwasdb.encoding import (
    AssociationCodec,
    EafExceptionBuilder,
    SeExceptionBuilder,
    StoreCodec,
    ZOverflowBuilder,
    write_dense_se_side_arrays,
    write_eaf_baseline,
    write_eaf_reference,
)
from opengwasdb.encoding.association_codec import (
    CellValues,
    Encoded,
    Placement,
    log_se_out_of_range,
)
from opengwasdb.encoding.codec import (
    SideTables,
    encode_sample_sizes,
    write_exact_table_runs,
)
from opengwasdb.encoding.memory import (
    EXCEPTION_CELLS_PER_RESULT_BYTE,
    available_memory_bytes,
    memory_budget_bytes,
    pool_workers,
    resident_bytes,
    worker_bytes,
)
from opengwasdb.encoding.planes import with_cells_replaced
from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.encoding.se_counts import SeExceptionCounts
from opengwasdb.encoding.timing import PhaseTimer, format_duration, log_phase, log_progress
from opengwasdb.layouts.dense.build import write_analyses_tsv
from opengwasdb.layouts.dense.constants import (
    DEFAULT_CHUNK_SHAPE,
    DEFAULT_DTYPE,
    dense_layout_records,
)
from opengwasdb.layouts.dense.increment import DenseIncrementTarget
from opengwasdb.layouts.dense.sample_size import create_dense_grid
from opengwasdb.layouts.dense.top_hits import build_top_hit_indexes
from opengwasdb.layouts.increment import INCREMENT_OF, PinError, require_outside_source
from opengwasdb.model.analyses import (
    Analysis,
    ancestry_impute_mask,
    read_analysis_records,
    reset_top_hit_counts,
)
from opengwasdb.model.ld_panel_files import PanelInputs, bound_panel_inputs
from opengwasdb.store.arrays import (
    R2_PRED,
    SE_EXACT,
    banded_reads,
    completed_mask_plane,
    compressor,
    create_array,
    mask_fill_value,
)
from opengwasdb.store.grid_step import step_rows
from opengwasdb.store.largest_sample_size import larger_sample_sizes
from opengwasdb.store.observed_maf_floor import (
    ObservedMafFloors,
    below_floor_note,
    below_floor_total,
    grid_observations,
    recorded_floors,
    with_floor_columns,
)
from opengwasdb.store.open import (
    OpenGWASDBStore,
    StagedRelease,
    check_writable_format_version,
    open_store,
)
from opengwasdb.store_reader.alid import parse_canonical_alid
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.associations import Cells, DenseGridReader
from opengwasdb.store_reader.encoding.codec import (
    EAF_BASELINE,
    EAF_REFERENCE,
    EafExceptionTable,
    SeExceptionTable,
    ZOverflowTable,
    positions_rows_cols,
)
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MISSING, SE_MISSING, StoreEncoding
from opengwasdb.store_reader.enums import AssociationCoverage, CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.hybrid import DENSE_SUBDIR
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.panel_axis import AnyVariantAxis
from opengwasdb.top_hits import add_hit_counts
from opengwasdb.variants import CanonicalVariant, chromosome_sort_key, write_variant_axis
from opengwasdb.variants.dbsnp_build import BuildDbsnp

if TYPE_CHECKING:
    import zarr

log = logging.getLogger(__name__)


_COMPRESSOR = compressor()

#: What the Association Reader names the source in a refusal.
_SOURCE = "complete-dense, the source's Dense grid"


# ── Wall-time accounting ────────────────────────────────────────────────────

#: The five phases of a completion, in the order they run. A run's report
#: partitions its time over these; anything between them (the manifest, the
#: Analyses rows) is small and is not charged to any.
AXIS_PHASE = "Axis construction"
BLOCK_PHASE = "LD-block completion"
MERGE_PHASE = "Checkpoint merge"
BAND_PHASE = "Band write"
TOP_HIT_PHASE = "Top-Hit Index"

@contextmanager
def _completion_phase(timer: PhaseTimer, name: str) -> Iterator[None]:
    """Log `name`'s start and elapsed time and charge it to the run's report."""
    with log_phase(log, name), timer.phase(name):
        yield


def _log_phase_report(timer: PhaseTimer, started: float) -> None:
    log.info(
        "Reference Completion phase report (%s elapsed):\n%s",
        format_duration(time.monotonic() - started),
        timer.format_report(),
    )


@dataclass(frozen=True)
class CompletionResult:
    output_path: Path
    n_variants: int
    n_analyses: int
    n_imputed: int
    n_missing_off_panel: int
    n_missing_imputation_failed: int
    #: The cells its blocks skipped below their Analysis's observed MAF floor (#565), each
    #: once: panel-row cells left missing, and not among `n_missing_imputation_failed`.
    #: None for a 0.3 completion, which floors nothing.
    n_below_floor: int | None = None
    #: What judged those cells (`FloorSkips`), for a Hybrid's crossover fold; None for 0.3.
    skips: FloorSkips | None = None
    #: What a Hybrid's crossovers replaced, which the band write wrote over its fills
    #: (#593); None where the pass was given none to write.
    overwritten: Overwritten | None = None


# ── Phase 2: per-block worker ───────────────────────────────────────────────


@dataclass(frozen=True)
class _BlockTask:
    tsv_path: Path
    source_path: Path
    min_cor: float
    thresh: float
    checkpoint_path: Path
    #: How the plan's read of the block placed its rows, which the worker's must repeat.
    placement: BlockPlacement | None
    #: The variants at this block's end the next block owns (`shared_endpoints`).
    ceded: frozenset[str] = frozenset()
    prepared_path: Path | None = None
    #: A 0.4.0 completion's scoring (`BlockScoring`): it completes only the Analyses
    #: it holds a reference N for, which are those the release keeps fills of.
    scoring: BlockScoring | None = None
    max_components: int | None = None


    #: The inventory the gate verified, which a block read in the worker loads with; a
    #: prepared block was keyed with it in the planner.
    panel: OpenedPanel | None = None
    #: The source as an inline pass opened it for all its blocks (`_OpenedSource`); None
    #: for a block that opens its own, as each a pool's worker runs does.
    source: _OpenedSource | None = field(default=None, compare=False, repr=False)
    #: The block's panel rows, by which the pool charges its memory (`block_bytes`).
    rows: int = 0


@dataclass(frozen=True)
class _OpenedSource:
    """A Dense source opened to read its blocks' cells: its release, arrays and grid reader.

    One process running every LD block in turn opens it once for them all
    (`_complete_pending_blocks`): reopened a block at a time, it re-read the release's
    metadata 48 times over a 48-block pass, 9 to 11 s of 84 (#593). It keeps no variant
    axis: a block opens and closes its own (`_match_source_rows`), since an axis kept for
    the pass would leave resident the pages of the key sidecars its searches touched,
    nearly all of them by the pass's end (#593 measured 97 to 100%).
    """

    path: Path
    store: OpenGWASDBStore
    group: Any
    reader: DenseGridReader

    @classmethod
    def open(cls, path: str | Path) -> _OpenedSource:
        store = open_store(path)
        group = store.arrays(mode="r")
        reader = DenseGridReader.open(group, store.manifest.encoding, source=_SOURCE)
        return cls(Path(path), store, group, reader)

    def of(self, task: _BlockTask) -> _OpenedSource:
        """This opening, for ``task``, which must read the source it was opened for."""
        if Path(task.source_path) != self.path:
            raise ValueError(
                f"LD block {task.tsv_path} reads {task.source_path}, not the source this "
                f"pass opened for its blocks, {self.path}"
            )
        return self


def _source_row_for(src_axis: AnyVariantAxis, alid: str | None) -> int | None:
    """The source row an ALID maps to, or ``None`` for an absent/absent-looking one."""
    parsed = parse_canonical_alid(alid) if alid is not None else None
    rec = src_axis.by_alid(parsed) if parsed is not None else None
    return rec.variant_index if rec is not None else None


def _source_rows_by_cpra(src_axis: AnyVariantAxis, cpras: list[str | None]) -> list[int | None]:
    """The source row each panel CPRA names, or ``None``: one search of a 0.4.0 source's CPRA
    sidecar, which holds every row (a 0.4.0 record is not read: its rsid is #524's)."""
    asked = [(i, cpra) for i, cpra in enumerate(cpras) if cpra is not None]
    found = src_axis.alid_index.search([cpra for _, cpra in asked]).tolist()
    rows: list[int | None] = [None] * len(cpras)
    for (i, _), row in zip(asked, found, strict=True):
        if row >= 0:
            rows[i] = int(row)
    return rows


def _by_row(values: np.ndarray, n_analyses: int) -> np.ndarray:
    """A `variants` region's cells, read variant-major, as rows × Analyses."""
    return values.reshape(-1, n_analyses)


def _match_source_rows(
    source: OpenGWASDBStore, canonical_alids: list[str | None]
) -> tuple[list[int], list[int]]:
    """Map each canonical ALID to its row of the opened ``source``, keeping absence as
    absence, through a variant axis opened and closed here (`_OpenedSource` says why).

    ``None``, an unparsable ALID, and an ALID the source does not carry must all
    stay unmatched: the rows they own keep their NaN fill below, and a source
    position is never fabricated from row 0 or another sentinel.
    """
    src_axis = source.variant_axis(aliases=False)
    try:
        src_rows = (
            _source_rows_by_cpra(src_axis, canonical_alids)
            if src_axis.keys_are_cpra
            else [_source_row_for(src_axis, alid) for alid in canonical_alids]
        )
        matched_local = [i for i, r in enumerate(src_rows) if r is not None]
        matched_src = [row for row in src_rows if row is not None]
        return matched_local, matched_src
    finally:
        src_axis.close()


def _make_reader(task: _BlockTask):
    """dense's half of the ``run_block`` seam: read every Analysis's observed
    z/se at a block's positions as one matrix slice, opening the source store
    and LD panel itself so no payload beyond a lightweight block descriptor
    needs to be pickled into the worker process.

    The cells are read through the Association Reader unjudged (`inspect`): the
    band pass judges every source cell before any completed cell is stored.

    A 0.4.0 source that keeps per-variant N (`encoding.n_grid`, ADR 0117) also gives
    each `variant_level` Analysis's tags their stored N, which the kernel fits and
    scores on the reference-N scale by (#587, `read_with_sample_sizes`), as Ragged
    completion does; every other Analysis is read as before, a Z and SE pair.
    """

    def make_reader(block, canonical_alids: list[str | None]):
        opened = (
            _OpenedSource.open(task.source_path) if task.source is None
            else task.source.of(task)
        )
        src_store, group, source = opened.store, opened.group, opened.reader
        n_analyses = source.n_analyses

        matched_local, matched_src = _match_source_rows(src_store, canonical_alids)

        z_obs = np.full((len(canonical_alids), n_analyses), np.nan, dtype=np.float64)
        se_obs = np.full((len(canonical_alids), n_analyses), np.nan, dtype=np.float64)
        if matched_local:
            cells = source.inspect(Cells.variants(matched_src), expect_spaces=source.spaces)
            z_obs[matched_local, :] = _by_row(cells.z, n_analyses)
            se_obs[matched_local, :] = _by_row(cells.se, n_analyses)
        n_obs = None if task.scoring is None else _block_sample_sizes(
            group, src_store.manifest.encoding, source.n_variants,
            (matched_local, matched_src), len(canonical_alids),
        )

        def read(ai: int) -> ObservedRead:
            if n_obs is None or ai not in n_obs:
                return z_obs[:, ai], se_obs[:, ai]
            assert task.scoring is not None
            return read_with_sample_sizes(
                ai, block.block_id, (z_obs[:, ai], se_obs[:, ai], n_obs[ai]),
                task.scoring.reference_n, log,
            )

        if task.scoring is not None:
            return sorted(task.scoring.reference_n), read
        return range(n_analyses), read

    return make_reader


def _block_sample_sizes(
    group: Any, encoding: StoreEncoding, n_variants: int,
    matched: tuple[list[int], list[int]], n_block_rows: int,
) -> dict[int, np.ndarray] | None:
    """Each `variant_level` Analysis's stored N at a block's rows (NaN where it holds none,
    and at every row the source does not hold), by ``analysis_index``: read from the
    source's `n` grid (`DenseNGrid`, which refuses a grid unlike its declaration), only
    its columns at the block's rows. None for a source that keeps no N."""
    if encoding.n_grid is None:
        return None
    grid = DenseNGrid(group, encoding.n_grid, n_variants, source=_SOURCE)
    columns = grid.analysis_index
    local, rows = matched
    sizes = np.full((n_block_rows, len(columns)), np.nan, dtype=np.float64)
    if local:
        read = grid.read(np.repeat(rows, len(columns)), np.tile(columns, len(rows)))
        sizes[local, :] = read.reshape(len(rows), len(columns))
    return {int(ai): sizes[:, j] for j, ai in enumerate(columns.tolist())}


def _run_block(task: _BlockTask) -> BlockCompletionResult | None:
    """Complete one LD block for every Analysis. Runs inside a worker process.

    Every Analysis is completed against every block, so a block cedes the same
    variants for each.
    """
    reader = _make_reader(task)
    if task.placement is not None:
        reader = read_as_planned(task.placement, reader)
    prepared = None if task.prepared_path is None else read_prepared_block(task.prepared_path)
    result = run_block(
        task.tsv_path, task.thresh, task.min_cor, REGION_CAP_BP, reader,
        ceded=lambda _analysis: task.ceded, prepared=prepared, panel=task.panel,
        scoring=task.scoring, max_components=task.max_components,
    )
    if result is None:
        return None
    if prepared is None:
        write_block_checkpoint(task.checkpoint_path, result)
    else:
        write_block_checkpoint(task.checkpoint_path, result, format_version=CPRA_CHECKPOINT_FORMAT)
    # Fills stay on disk (the checkpoint); the parent reads them back from the
    # checkpoints in Phase 3. Returning them here would push potentially millions
    # of tuples per block through the pool result queue and accumulate them in the
    # parent (issue 044 follow-up), so return an empty-fills marker.
    return BlockCompletionResult(block_id=result.block_id, quality_rows=[])


# ── Public entry points ─────────────────────────────────────────────────────


def complete_dense_store(
    source_path: str | Path,
    dest_path: str | Path,
    panel: PanelSource,
    options: CompletionOptions = DEFAULT_OPTIONS,
    *,
    impute_analysis_ids: set[str] | None = None,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
    increment_of: str | Path | None = None,
) -> CompletionResult:
    """Produce a Dense Reference-Completed Store Release from a `gwas`-coverage
    Dense Observed-Only source.

    source_path: existing Dense Observed-Only, `gwas`-coverage store.
    dest_path:   new store directory to create.
    panel:       the LD panel to read (`PanelSource`): every block of its ancestry's
                 chromosomes completes the whole grid.
    options:     min_cor and thresh shape the imputation; the rest is bookkeeping.
    impute_analysis_ids: if given, only these analyses are imputed (the
        ancestry-match filter, ADR 0028); others are carried through
        observed-only. ``None`` auto-derives the filter from the source's
        ``assigned_ancestry`` column when present, imputing every analysis
        when it is not (no behaviour change for sources with no ancestry
        information).
    byte_genome: the Byte Genome a 0.4.0 source's CPRAs were formed on (`--byte-genome`),
        required of one and refused for an older source (`completion_genome`): the
        completed release is 0.4.0, its panel rows keyed by CPRA and signed for ALT.
    dbsnp: the source release's derived table, required at 0.4.0 to name the completed
        Variant Axis, including variants introduced by the panel (spec §4.0).
    increment_of: the completed release an Increment was built for, where it is no longer at
        the path its build recorded; refused for any other source. An Increment is held to
        that release's references, panel and fit, and adds no variant (ADR 0125 §2).
    """
    src = Path(source_path)
    source = open_store(src)
    where = f"source release {src}"
    check_writable_format_version(source.manifest.format_version, source=where)
    with completion_genome(source.manifest, byte_genome, source=where) as genome:
        naming = completion_dbsnp(source.manifest, genome, dbsnp, layout="Dense")
        gated = _gated_increment(
            source.manifest, Path(dest_path), panel, options, genome, naming, increment_of
        )
        return start_dense_completion(
            source, Path(dest_path), panel, options, impute_analysis_ids, genome,
            naming=naming, checkpoint_params={
                **dbsnp_checkpoint_inputs(naming), **_increment_params(gated, increment_of),
            },
            gated=gated, fixed_axis=gated is not None,
        )


def _gated_increment(
    manifest: StoreManifest, destination: Path, panel: PanelSource, options: CompletionOptions,
    genome: CompletionGenome | None, naming: BuildDbsnp | None,
    increment_of: str | Path | None,
) -> BoundPanel | None:
    """An Increment's inputs held to its SOURCE's (ADR 0125 §5), and the panel its preflight
    gated, which the completion reads; None for a source that is not an Increment."""
    if genome is None or INCREMENT_OF not in manifest.provenance:
        if increment_of is not None:
            raise PinError("--increment-of on complete-dense applies only to an Increment, "
                           "which build-dense-vcf --increment-of builds (ADR 0125 §2)")
        return None
    target = DenseIncrementTarget.reopened(manifest.provenance, increment_of)
    require_outside_source(target.path, destination)
    completion = target.provenance["completion"]
    for key, writes in (("method", COMPLETION_METHOD),
                        (R2_PRED_BASIS_KEY, R2_PRED_BASIS)):
        if completion.get(key) != writes:
            raise PinError(
                f"SOURCE's completion records {key} {completion.get(key)!r}, and this writer's "
                f"is {writes!r}: its fills and the Increment's would not be one completion's"
            )
    return check_increment_inputs(manifest, panel, options, genome, naming, target, completion)


def _increment_params(
    gated: BoundPanel | None, increment_of: str | Path | None
) -> dict[str, Any]:
    """What an Increment's checkpoint records of its SOURCE: where it was found, if not at
    the path its build recorded. A resume holds it to the same pins (`_gated_increment`)."""
    if gated is None:
        return {}
    return {INCREMENT_OF: None if increment_of is None else str(Path(increment_of).resolve())}


def start_dense_completion(
    source: OpenGWASDBStore, dst: Path, panel: PanelSource, options: CompletionOptions,
    impute_analysis_ids: set[str] | None, genome: CompletionGenome | None,
    *,
    naming: BuildDbsnp | None,
    checkpoint_params: dict[str, Any] | None = None,
    gated: BoundPanel | None = None,
    also_observed: ObservedMafFloors | None = None,
    checkpoint_dir: Path | None = None,
    also_stored: Mapping[int, float] | None = None,
    crossovers: CrossoverSource | None = None,
    finalisation: Finalisation | None = None, fixed_axis: bool = False,
) -> CompletionResult:
    """Run the Dense writer with verified references and crossovers its Hybrid caller shares.

    ``checkpoint_params`` are what the caller adds to the checkpoint's `build_params.json`:
    the dbSNP files it pins, and a Hybrid's own record (`HYBRID_COMPLETION_KEY`).
    ``checkpoint_dir`` is a Hybrid's checkpoint (#569), which it removes once it publishes;
    by default the checkpoint is beside ``dst``, and removed once the pass publishes ``dst``.

    ``gated`` is the panel a Hybrid Increment's preflight gated under its bound inputs
    (`bound_cpra_panel`): the completion binds those same inputs and reads that inventory,
    rather than resolving the path again and gating whatever it names by then.

    ``also_observed`` and ``also_stored`` are the observed MAF floors and largest N of the
    Analyses' associations outside this grid, a Hybrid's Overflow: an Analysis's floor is of
    all it observes (#565), its reference N the largest it stores anywhere (#587).
    ``finalisation``: `_run_completion`'s, and ``fixed_axis`` `_build_union_axis`'s. Every run
    pins the named table for resume.
    """
    if impute_analysis_ids is None:
        impute_analysis_ids = _ancestry_matched(source, panel, gated)
    owned = checkpoint_dir is None
    checkpoint_dir = _pass_checkpoint(dst, checkpoint_dir, options.overwrite)
    floors, largest = _completion_observations(
        source, genome, also_observed, also_stored, options.n_workers
    )
    ld_dir, ancestry, panel_version = _panel_to_read(
        checkpoint_dir, panel, gated, cpra=genome is not None
    )
    build_params = {
        **_run_params(source, dst, ld_dir, ancestry, options, impute_analysis_ids),
        **_bound_inputs(source, genome, floors, largest), **(checkpoint_params or {}),
    }
    with bound_panel_inputs(panel_version):
        check_panel_has_chromosomes(ld_dir, ancestry)
        identity = start_checkpoint(
            checkpoint_dir, build_params, panel, genome=genome, read_from=ld_dir,
            gated=None if gated is None else gated.opened,
        )
        result = _run_completion(
            source.path, dst, ld_dir, ancestry=ancestry, panel_version=panel_version,
            opened=identity.opened, options=options, checkpoint_dir=checkpoint_dir,
            impute_analysis_ids=impute_analysis_ids, genome=genome, naming=naming,
            floors=floors, largest=largest, crossovers=crossovers,
            finalisation=finalisation, fixed_axis=fixed_axis,
        )
    if owned:
        shutil.rmtree(checkpoint_dir)
    return result


def _bound_inputs(
    source: OpenGWASDBStore, genome: CompletionGenome | None,
    floors: ObservedMafFloors | None, largest: Mapping[int, float] | None,
) -> dict[str, object]:
    """What a pass's checkpoint binds of its source (`cpra_checkpoint_inputs`): with the
    floors and largest N read before its blocks, which a resume reads back (#599)."""
    return cpra_checkpoint_inputs(
        source.path, source.manifest, genome, source.analyses_path, floors, largest
    )


def _pass_checkpoint(dst: Path, checkpoint_dir: Path | None, overwrite: bool) -> Path:
    """The checkpoint a Dense pass writes: a Hybrid's own, given (#569), which its caller
    has already found clear; else the one beside ``dst``, refused unless ``dst`` and it are
    clear to write into, or ``overwrite`` discards them (`require_fresh_destination`)."""
    if checkpoint_dir is not None:
        return checkpoint_dir
    checkpoint_dir = checkpoint_dir_for(dst)
    require_fresh_destination(dst, checkpoint_dir, overwrite, "resume_dense_completion()")
    return checkpoint_dir


def _ancestry_matched(
    source: OpenGWASDBStore, panel: PanelSource, gated: BoundPanel | None,
) -> set[str] | None:
    """The Analyses whose ancestry matches the panel's, which are imputed (ADR 0028)."""
    ancestry = panel.ancestry if gated is None else gated.opened.ancestry
    return derive_impute_analysis_ids(read_analyses(source.analyses_path).rows, ancestry)


def _run_params(
    source: OpenGWASDBStore, dst: Path, ld_dir: Path, ancestry: str,
    options: CompletionOptions, impute_analysis_ids: set[str] | None,
) -> dict[str, Any]:
    """What a checkpoint's `build_params.json` records of the run itself: its paths, panel
    and options; `cpra_checkpoint_inputs` adds what it binds of the source."""
    return {
        "source_path": str(source.path.resolve()),
        "dest_path": str(dst.resolve()),
        "ld_dir": str(ld_dir),
        "ancestry": ancestry,
        "min_cor": options.min_cor,
        "thresh": options.thresh,
        "max_components": options.max_components,
        "release_id": options.release_id,
        "impute_analysis_ids": sorted(impute_analysis_ids)
        if impute_analysis_ids is not None
        else None,
        "byte_genome": None,
    }


def _completion_observations(
    source: OpenGWASDBStore, genome: CompletionGenome | None,
    also_observed: ObservedMafFloors | None, also_stored: Mapping[int, float] | None,
    n_workers: int,
) -> tuple[ObservedMafFloors | None, dict[int, float] | None]:
    """A 0.4.0 completion's observed MAF floors and each Analysis's largest stored N (its
    reference N where it keeps per-variant N, #587), each the grid's joined with
    ``also_observed``'s and ``also_stored``'s (a Hybrid's Overflow's): neither for a 0.3
    completion. The floors are those the source's `analyses.tsv` records (#568), which a
    Hybrid's records over both its components; a source built before #568 records none, and
    its grid's are derived in the same banded pass over ``n_workers`` that reads the largest
    N of its `n` grid (`grid_observations`, #599), so the grid is read once for both, before
    any block runs. The checkpoint binds both, and a resume reads them there."""
    if genome is None:
        return None, None
    analyses = read_analysis_records(source.analyses_path)
    recorded = recorded_floors(analyses)
    observed = grid_observations(
        source, [a.analysis_id for a in analyses], floors=recorded is None, n_workers=n_workers
    )
    floors = recorded if recorded is not None else observed.floors
    assert floors is not None
    if also_observed is not None:
        floors = floors.lower(also_observed)
    return floors, larger_sample_sizes(observed.largest, also_stored)


def _imputed(
    analyses: list[Analysis], impute_mask: np.ndarray | None
) -> list[tuple[int, Analysis]]:
    """The ``(analysis_index, Analysis)`` the release keeps fills of (ADR 0028)."""
    return [
        (i, a) for i, a in enumerate(analyses) if impute_mask is None or bool(impute_mask[i])
    ]


def _panel_to_read(
    checkpoint_dir: Path, panel: PanelSource, gated: BoundPanel | None, *, cpra: bool
) -> tuple[Path, str, PanelInputs]:
    """The panel's root, resolved once, its ancestry, and the inputs the completion binds: those
    a Hybrid Increment's preflight gated the panel under (``gated``), or captured now, those a
    completion of its format (``cpra``, 0.4.0) reads."""
    if gated is not None:
        ld_dir, ancestry = gated.opened.root.parent, gated.opened.ancestry
        check_panel_has_chromosomes(ld_dir, ancestry)
        return ld_dir, ancestry, gated.inputs
    ld_dir, ancestry = Path(panel.path).resolve(), panel.ancestry
    check_panel_has_chromosomes(ld_dir, ancestry)
    return ld_dir, ancestry, checked_panel_version(checkpoint_dir, ld_dir, ancestry, cpra=cpra)


def resume_dense_completion(
    checkpoint_dir: str | Path,
    *,
    n_workers: int = 1,
) -> CompletionResult:
    """Resume an interrupted complete_dense_store() run.

    Takes only the checkpoint directory path — all other build parameters are
    loaded from the build_params.json written on the first run, so a resumed
    run can never silently apply a different parameter set than the one its
    existing per-block checkpoints were computed under. The Byte Genome it
    recorded is verified again against the source, along with the pinned dbSNP table.
    A Hybrid's Dense pass is refused: it is resumed with the Hybrid (`_refuse_a_hybrid_pass`).
    """
    checkpoint_dir = Path(checkpoint_dir)
    params = read_checkpoint_params(checkpoint_dir)
    _refuse_a_hybrid_pass(checkpoint_dir, params)
    src = Path(params["source_path"])
    source_store = open_store(src)
    manifest = source_store.manifest
    where = f"source release {src}"
    with completion_genome(manifest, params.get("byte_genome"), source=where) as genome:
        naming = resume_completion_dbsnp(manifest, genome, params, layout="Dense")
        options, dst = checkpoint_options(params, n_workers), Path(params["dest_path"])
        gated = _gated_increment(
            manifest, dst, PanelSource(params["ld_dir"], params["ancestry"]), options, genome,
            naming, params.get(INCREMENT_OF),
        )
        result = resume_dense_pass(
            checkpoint_dir, params, source_store, genome, naming, options, dst=dst,
            gated=gated, fixed_axis=gated is not None,
        )
    shutil.rmtree(checkpoint_dir)
    return result


def resume_dense_pass(
    checkpoint_dir: Path, params: dict[str, Any], source: OpenGWASDBStore,
    genome: CompletionGenome | None, naming: BuildDbsnp | None, options: CompletionOptions,
    *, dst: Path, crossovers: CrossoverSource | None = None,
    finalisation: Finalisation | None = None, gated: BoundPanel | None = None,
    fixed_axis: bool = False,
) -> CompletionResult:
    """Check the checkpoint at ``checkpoint_dir`` against what its fills depend on (its
    source, sample sizes and floors, its panel), then complete the pass from it to ``dst``:
    `resume_dense_completion`'s, and a Hybrid's Dense pass (`resume_hybrid_completion`),
    whose ``crossovers`` are its crossovers, as at the start (#569, #593), and
    ``finalisation`` its record of the units after the blocks (#594). The floors and largest
    N are the checkpoint's, over every component, never derived again (#599). ``gated`` is
    the panel a resumed Hybrid Increment's preflight gated, which the checkpoint is held to
    (`_checked_resume`), and ``fixed_axis`` `start_dense_completion`'s. The caller removes
    the checkpoint."""
    src = source.path
    ld_dir = Path(params["ld_dir"])
    with _checked_resume(checkpoint_dir, params, source, genome, gated) as checked:
        (floors, largest), panel_version, identity = checked
        impute_ids = params.get("impute_analysis_ids")
        return _run_completion(
            src, dst, ld_dir, ancestry=params["ancestry"], panel_version=panel_version,
            opened=identity.opened, options=options, checkpoint_dir=checkpoint_dir,
            impute_analysis_ids=set(impute_ids) if impute_ids is not None else None,
            genome=genome, naming=naming, floors=floors, largest=largest,
            crossovers=crossovers, finalisation=finalisation, fixed_axis=fixed_axis,
        )


def check_resumed_pass(
    checkpoint_dir: Path, params: dict[str, Any], source: OpenGWASDBStore,
    genome: CompletionGenome | None, gated: BoundPanel | None = None,
) -> None:
    """`resume_dense_pass`'s checks of its inputs alone, for a resume whose Dense pass is
    recorded done and whose Dense Component was taken into the Hybrid (#594): each input
    is held to the checkpoint as a resume that runs the pass holds it."""
    with _checked_resume(checkpoint_dir, params, source, genome, gated):
        pass


@contextmanager
def _checked_resume(
    checkpoint_dir: Path, params: dict[str, Any], source: OpenGWASDBStore,
    genome: CompletionGenome | None, gated: BoundPanel | None = None,
) -> Iterator[tuple[_Observations, PanelInputs, Any]]:
    """The checkpoint's source, sample sizes and panel held to it, by name, and the floors
    and largest N it binds, read back (`checkpointed_observations`: derived once, at the
    start, never again, #599); inside, the panel's inputs stay bound (`bound_panel_inputs`).
    Where a caller's preflight gated the panel (``gated``), the checkpoint is held to that
    panel and the inputs it bound, and the panel is not hashed a second time (#599 review
    round 4: an 843 GB read on the EUR panel)."""
    with record_panel_changes(checkpoint_dir):
        observations = _checkpointed(params, source, genome)
        floors = observations[0]
        require_same_cpra_inputs(
            params, source.path, source.manifest, genome, source.analyses_path, floors
        )
        panel_version = checked_panel_version(
            checkpoint_dir, Path(params["ld_dir"]), params["ancestry"], cpra=genome is not None,
            require_attestation=genome is not None and bool(params.get("ld_panel_digest")),
            bound=None if gated is None else gated.inputs,
        )
        with bound_panel_inputs(panel_version):
            yield observations, panel_version, require_same_panel(
                checkpoint_dir, params, genome=genome,
                gated=None if gated is None else gated.opened,
            )


#: A 0.4.0 pass's observed MAF floors and largest N (`_completion_observations`).
_Observations = tuple[ObservedMafFloors | None, dict[int, float] | None]


def _checkpointed(
    params: dict[str, Any], source: OpenGWASDBStore, genome: CompletionGenome | None
) -> _Observations:
    """What a 0.4.0 checkpoint binds of the floors and largest N, for the source's Analyses;
    nothing for a 0.3 one, which has neither."""
    if genome is None:
        return None, None
    ids = [a.analysis_id for a in read_analysis_records(source.analyses_path)]
    return checkpointed_observations(params, ids)


def _refuse_a_hybrid_pass(checkpoint_dir: Path, params: dict[str, Any]) -> None:
    """Refuse the checkpoint of a Hybrid's Dense pass, naming how to recover: resumed alone,
    it would complete the Dense Component and publish no Hybrid, with neither the crossover
    fold nor the Overflow carried through (#569). One that records the Hybrid
    (`HYBRID_COMPLETION_KEY`) is resumed by `complete-hybrid-resume`; one left in a staged
    Hybrid release by a version before #569, which records none, by running `complete-hybrid`
    again."""
    if HYBRID_COMPLETION_KEY in params:
        raise ValueError(
            "This checkpoint is a Hybrid completion's: complete-dense-resume would publish its "
            "Dense Component alone, without the crossover or the Overflow. Resume it with "
            f"complete-hybrid-resume {checkpoint_dir}"
        )
    src = Path(params["source_path"])
    root = src.parent
    if src.name != DENSE_SUBDIR or not (root / "manifest.json").is_file():
        return
    # The manifest alone: a refusal must not depend on opening the release's arrays.
    if StoreManifest.load(root).primary_layout is not PrimaryStorageLayout.HYBRID:
        return
    raise ValueError(
        "This checkpoint is a Hybrid's Dense pass from a version before complete-hybrid-resume, "
        "which records no Hybrid to resume: complete-dense-resume would publish its Dense "
        f"Component alone, without the crossover or the Overflow: rerun complete-hybrid on {root}"
    )


# ── Shared pipeline core ────────────────────────────────────────────────────


@dataclass(frozen=True)
class _SourceAxis:
    """What Phase 1 reads from the Observed-Only source: its variant axis, its
    Analysis records, and the per-Analysis ancestry-match impute filter (ADR
    0028) derived from them. Read once and carried whole, so the filter can
    never come from a different read of the axis than the one it was built
    against."""

    src_variants: list[SourceVariant]
    src_analyses: list[Analysis]
    src_alid_to_idx: dict[str, int]
    n_analyses: int
    impute_mask: np.ndarray | None


@dataclass(frozen=True)
class _UnionAxis:
    """Phase 1's product: the merged variant axis (source ∪ panel, ADR 0022)
    and every map later phases read it through. One object, so a phase cannot
    pick up a mask or remap that was built against a different axis than the
    one it is writing."""

    merged_variants: list[CanonicalVariant]
    n_variants: int
    n_variants_new: int
    src_analyses: list[Analysis]
    n_analyses: int
    impute_mask: np.ndarray | None
    new_alid_to_idx: dict[str, int]
    on_panel: np.ndarray
    out_to_src: np.ndarray
    tsv_paths: list[Path]
    #: Per block's TSV, the variants at its end the next block owns.
    ceded: dict[Path, frozenset[str]]
    #: How the panel placed its rows: the completion record's `panel_indels`
    #: and `panel_snvs_unplaced` (`PanelPlacement.record`).
    panel_placement: dict[str, dict[str, object]]
    #: Per block's TSV, how the plan's read placed its rows (`BlockPlacement`).
    block_placement: dict[Path, BlockPlacement]
    prepared_dir: Path | None = None
    dbsnp: dict[str, Any] | None = None
    #: The inventory the gate verified, which every block is loaded with.
    panel: OpenedPanel | None = None
    #: Per block's TSV, its panel rows, by which the block pool charges its memory.
    block_rows: dict[Path, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _CompletedArrays:
    """Phase 3's product: the encoding the completed arrays were written in,
    and the counts the metadata phases must state. ``n_missing_off_panel``
    stays per-Analysis so ``analyses.tsv`` can hold each row's own count."""

    encoding: StoreEncoding
    eaf_reference_present: bool
    n_missing_off_panel: np.ndarray
    n_missing_off_panel_total: int
    n_missing_imputation_failed: int
    total_imputed: int
    #: Per Analysis, the cells the imputed mask holds (#362).
    imputed_by_analysis: np.ndarray
    #: What the completion left out for an SE above `float16`'s range, per
    #: Analysis: source cells it did not carry, and fills it left missing (#338).
    left_out: LeftOut
    #: Per Analysis, the SEs held as exact exceptions; None for a plane that holds
    #: no residual SE (#390, as Ragged completion has recorded since #301).
    se_counts: SeExceptionCounts | None
    #: Per Analysis, the cells its blocks skipped below its observed MAF floor and the
    #: release leaves missing, each once (#565), and what judged them; None for 0.3.
    below_by_analysis: np.ndarray | None = None
    skips: FloorSkips | None = None
    #: What a Hybrid's crossovers replaced in the band write (#593); None without any.
    overwritten: Overwritten | None = None


def _read_source_axis(
    src: Path, impute_analysis_ids: set[str] | None, *, cpra: bool = False
) -> _SourceAxis:
    """Read the source's variant axis and Analysis records (ADR 0034) and
    derive the impute filter: ``None`` (no filter) imputes every Analysis,
    which is what a source with no ``assigned_ancestry`` column gets; a set
    keeps only the matching Analyses imputed and carries the rest through
    observed-only (ADR 0028). A 0.4.0 source's rows (``cpra``) are read by their CPRA
    (`source_records`)."""
    # A 0.3.0 Hybrid's Dense Component reads both from the Hybrid that nests it, its
    # variants in its own panel rows (#472): `open_store` says where.
    source = open_store(src)
    src_variant_axis = source.variant_axis(aliases=False)
    try:
        src_variants = list(source_records(src_variant_axis, cpra=cpra))
    finally:
        src_variant_axis.close()
    src_alid_to_idx = {v.key: v.variant_index for v in src_variants}

    src_analyses = sorted(
        read_analysis_records(source.analyses_path), key=lambda a: int(a.analysis_index)
    )
    n_analyses = len(src_analyses)
    print(f"Source: {len(src_variants):,} variants, {n_analyses:,} analyses")

    impute_mask = ancestry_impute_mask(src_analyses, impute_analysis_ids)
    if impute_mask is not None:
        n_match = int(impute_mask.sum())
        print(f"Ancestry-match filter: imputing {n_match:,}/{n_analyses:,} analyses")
    return _SourceAxis(src_variants, src_analyses, src_alid_to_idx, n_analyses, impute_mask)


@dataclass(frozen=True)
class _Panel:
    """What Phase 1 reads of the LD panel: the block paths Phase 2 schedules,
    the canonical ALIDs the union axis must hold (ADR 0022), and, per block,
    the variants at its end the next block owns."""

    tsv_paths: list[Path]
    alids: set[str]
    ceded: dict[Path, frozenset[str]]
    #: How the panel placed its rows, for the completion record.
    placement: dict[str, dict[str, object]]
    #: Per block's TSV, how this read placed its rows (`BlockPlacement`).
    blocks: dict[Path, BlockPlacement]
    #: Per block's TSV, its panel rows.
    rows: dict[Path, int]


class _CpraPanel(NamedTuple):
    directory: Path
    genome: CompletionGenome


def _blocks_by_chromosome(
    ld_dir: Path, ancestry: str, prepared: _CpraPanel | None,
    indel_reference: PanelIndelReference | None, opened: OpenedPanel | None,
) -> Iterator[list[LDBlock]]:
    for chrom in panel_chromosomes(ld_dir, ancestry, opened):
        if prepared is None:
            yield list_all_blocks(ld_dir, ancestry, chrom, panel=opened)
        else:
            yield list(cpra_blocks(
                prepared.directory, ld_dir, ancestry, chrom, prepared.genome.handle,
                indel_reference=indel_reference, panel=opened,
            ))


def _enumerate_panel(
    ld_dir: Path, ancestry: str, prepared: _CpraPanel | None = None,
    opened: OpenedPanel | None = None,
) -> _Panel:
    """Walk every LD block's TSV in chromosome order, collecting the block
    paths, the panel's keys and shared endpoints. 0.4.0 uses its prepared
    CPRA blocks, so the workers consume these same rows."""
    print("Enumerating genome-wide LD blocks...")
    tsv_paths: list[Path] = []
    panel_alids: set[str] = set()
    ceded: dict[Path, frozenset[str]] = {}
    rows: dict[Path, int] = {}
    placement = PanelPlacement(cpra=prepared is not None)
    with (
        nullcontext() if prepared is None else open_panel_indel_reference(ld_dir / ancestry)
    ) as indel_reference:
        for blocks in _blocks_by_chromosome(ld_dir, ancestry, prepared, indel_reference, opened):
            for block in blocks:
                tsv_paths.append(block.tsv_path)
                rows[block.tsv_path] = len(block.alids)
                panel_alids.update(alid for alid in block.alids if alid is not None)
                placement.add(block)
            at_end = ceded_at_end(blocks)
            ceded.update(
                (block.tsv_path, at_end[block.block_id]) for block in blocks
                if block.block_id in at_end
            )
        record = placement.record(indel_reference)
    print(
        f"LD panel: {len(tsv_paths):,} blocks, {len(panel_alids):,} panel variants, "
        f"{sum(map(len, ceded.values())):,} at an endpoint two blocks share"
    )
    placement.log(ld_dir, ancestry)
    return _Panel(tsv_paths, panel_alids, ceded, record, placement.blocks, rows)


def _union_variant_table(
    src_variants: list[SourceVariant],
    src_alid_to_idx: dict[str, int],
    panel_alids: set[str],
    *,
    cpra: bool = False,
) -> tuple[list[CanonicalVariant], list[CanonicalVariant], dict[str, int]]:
    """Append the panel variants the source does not already hold (deduplicated
    through canonical orientation) and sort the union into the store's
    canonical order. An ALID the panel cannot say what it is never becomes a
    variant the store claims to cover (`panel_key_variant`). A 0.4.0 source's
    union (``cpra``) is of CPRAs, so a panel indel spelt otherwise than the
    source's is the source's variant, not a new one (ADR 0108 §10)."""
    present = set(src_alid_to_idx)
    new_canonical: list[CanonicalVariant] = []
    for alid in panel_alids:
        if alid in present:
            continue
        variant = panel_key_variant(alid, cpra=cpra)
        if variant is None:
            continue
        if variant.alid in present:
            continue
        present.add(variant.alid)
        new_canonical.append(variant)

    merged_variants: list[CanonicalVariant] = [
        CanonicalVariant(v.chromosome, v.position, v.first_allele, v.second_allele)
        for v in src_variants
    ] + new_canonical
    merged_variants.sort(
        key=lambda v: (
            chromosome_sort_key(v.chromosome),
            v.position,
            v.effect_allele,
            v.other_allele,
        )
    )
    new_alid_to_idx: dict[str, int] = {v.alid: i for i, v in enumerate(merged_variants)}
    print(
        f"Union variant axis: {len(merged_variants):,} variants "
        f"({len(new_canonical):,} new panel variants)"
    )
    return merged_variants, new_canonical, new_alid_to_idx


def _write_completed_axis(
    dst: Path, source: list[SourceVariant], variants: list[CanonicalVariant],
    *, cpra: bool, naming: BuildDbsnp | None,
) -> dict[str, Any] | None:
    rsids = {} if cpra else {row.key: row.rsid for row in source if row.rsid}
    source_keys = {row.key: row.source_key for row in source if row.source_key}
    return write_variant_axis(
        dst, variants, rsids, [source_keys.get(v.alid) for v in variants],
        series=axis_series(cpra=cpra), dbsnp=naming,
    )


def _write_union_axis_tables(
    staged: StagedRelease,
    *,
    source_variants: list[SourceVariant],
    merged_variants: list[CanonicalVariant],
    new_alid_to_idx: dict[str, int],
    panel_alids: set[str],
    n_variants: int,
    cpra: bool = False,
    naming: BuildDbsnp | None = None,
    recorded: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Persist the union axis: ``variants.tsv.gz`` with the source's rsids
    carried across (issue #109), the ``on_panel`` mask, the inverse
    output-row → source-row remap (z/se are seeded band-by-band during the
    write, issue 044), and an ``index.sqlite`` holding the completion-quality
    table. A 0.4.0 axis (``cpra``) gets names from dbSNP for every retained
    CPRA, including those brought in by the panel (spec §4.0). A resume past the
    merge (``recorded``, its marker's data, #594) writes nothing: the files are the
    recorded unit's, and the axis's naming provenance is the one it recorded."""
    on_panel = np.zeros(n_variants, dtype=bool)
    for alid in panel_alids:
        idx = new_alid_to_idx.get(alid)
        if idx is not None:
            on_panel[idx] = True

    out_to_src = np.full(n_variants, -1, dtype=np.int64)
    for v in source_variants:
        out_to_src[new_alid_to_idx[v.key]] = v.variant_index
    if recorded is not None:
        return on_panel, out_to_src, recorded["dbsnp"]

    print("Writing variants.tsv.gz...")
    dbsnp = _write_completed_axis(
        staged.path, source_variants, merged_variants, cpra=cpra, naming=naming,
    )

    print("Writing index.sqlite...")
    # From 0.3.0 `index.sqlite` holds `completion_quality` and nothing else (ADR 0102).
    with staged.index_connection() as dst_db:
        create_completion_quality_table(dst_db, floored=cpra)
        dst_db.commit()
        # analyses.tsv is written after the band write, once
        # n_missing_off_panel is known (issue 044; issue #22).
    return on_panel, out_to_src, dbsnp


def _require_no_new_variant(n_new: int) -> None:
    """An Increment is built on its SOURCE's completed axis, which already holds the panel's
    every variant: one the panel would add says the two were not completed against one
    panel, and a splice only adds columns (ADR 0125 §2)."""
    if n_new:
        raise PinError(
            f"completing this Increment would add {n_new:,} variant(s) its "
            "SOURCE's axis does not hold: the axis or the LD panel is not SOURCE's "
            "(ADR 0125 §2)"
        )


def _build_union_axis(
    src: Path,
    staged: StagedRelease,
    ld_dir: Path,
    ancestry: str,
    impute_analysis_ids: set[str] | None,
    prepared: _CpraPanel | None = None,
    naming: BuildDbsnp | None = None,
    opened: OpenedPanel | None = None,
    recorded: Mapping[str, Any] | None = None,
    fixed: bool = False,
) -> _UnionAxis:
    """Phase 1 — axis union (ADR 0022): read the source, append the panel
    variants it lacks, and seed the staged store's variant tables from the
    merged axis. A 0.4.0 source (``prepared``) is unioned by CPRA. ``recorded``: a
    resume past the merge, which writes no table (`_write_union_axis_tables`).
    ``fixed``: a Dense Increment's, whose panel may add no variant (ADR 0125 §2)."""
    cpra = prepared is not None
    source_axis = _read_source_axis(src, impute_analysis_ids, cpra=cpra)
    panel = _enumerate_panel(ld_dir, ancestry, prepared, opened)
    panel_alids = panel.alids
    merged_variants, new_canonical, new_alid_to_idx = _union_variant_table(
        source_axis.src_variants, source_axis.src_alid_to_idx, panel_alids, cpra=cpra
    )
    if fixed:
        _require_no_new_variant(len(new_canonical))
    on_panel, out_to_src, dbsnp = _write_union_axis_tables(
        staged,
        source_variants=source_axis.src_variants,
        merged_variants=merged_variants,
        new_alid_to_idx=new_alid_to_idx,
        panel_alids=panel_alids,
        n_variants=len(merged_variants),
        cpra=cpra,
        naming=naming,
        recorded=recorded,
    )
    return _UnionAxis(
        merged_variants=merged_variants,
        n_variants=len(merged_variants),
        n_variants_new=len(new_canonical),
        src_analyses=source_axis.src_analyses,
        n_analyses=source_axis.n_analyses,
        impute_mask=source_axis.impute_mask,
        new_alid_to_idx=new_alid_to_idx,
        on_panel=on_panel,
        out_to_src=out_to_src,
        tsv_paths=panel.tsv_paths,
        ceded=panel.ceded,
        panel_placement=panel.placement,
        block_placement=panel.blocks,
        prepared_dir=None if prepared is None else prepared.directory,
        dbsnp=dbsnp,
        panel=opened,
        block_rows=panel.rows,
    )


def _placed_crossovers(
    crossovers: CrossoverSource | None, axis: _UnionAxis
) -> CrossoverCells | None:
    """A Hybrid's crossovers on the completed axis (#593), placed before any block runs so
    a refusal costs nothing. Each must fall on a row the panel added: a row the source's
    grid holds is one whose every association is the grid's, so a crossover there would be
    a second owner of an observed cell, and is refused, never written over it."""
    if crossovers is None:
        return None
    placed = crossovers.place(axis.new_alid_to_idx)
    outside = 0
    for part in placed.chunks():
        rows, columns = placed.rows[part], placed.columns[part]
        off = (rows < 0) | (rows >= axis.n_variants) | (columns < 0)
        outside += int((off | (columns >= axis.n_analyses)).sum())
    if outside:
        raise CrossoverError(f"{outside:,} crossover(s) placed off the completed grid")
    for part in placed.chunks():
        rows = placed.rows[part]
        sourced = axis.out_to_src[rows] >= 0
        if sourced.any():
            row = int(rows[np.flatnonzero(sourced)[0]])
            raise CrossoverError(
                f"a crossover falls on completed row {row:,} ({axis.merged_variants[row].alid}), "
                "which the source's Dense grid holds: the cell would have two owners"
            )
    return placed


def _scoring_plan(
    axis: _UnionAxis, floors: ObservedMafFloors | None, largest: Mapping[int, float] | None,
) -> ScoringPlan | None:
    """A 0.4.0 completion's `ScoringPlan` for the Analyses the release keeps fills of: each
    one's reference N the largest N it stores, in any component, where it keeps per-variant
    N (#587), as the pass derived it before its blocks (`_completion_observations`) or its
    checkpoint binds it."""
    if axis.prepared_dir is None:
        return None
    assert floors is not None and largest is not None, "a 0.4.0 completion floors its targets"
    return ScoringPlan.read(
        _imputed(axis.src_analyses, axis.impute_mask), axis.panel, floors, largest,
    )


def _complete_pending_blocks(
    axis: _UnionAxis,
    src: Path,
    checkpoint_dir: Path,
    options: CompletionOptions,
    scoring: ScoringPlan | None = None,
) -> Path:
    """Phase 2 — schedule and run the LD-block completions over the process
    pool (ADR 0023). A block whose checkpoint already exists is skipped; each
    remaining block writes its own checkpoint, so nothing per block is held in
    the parent (issue 044). Every task is planned, and a block ``scoring`` has no
    panel sample count for refused, before any runs."""
    print(
        f"Running reference completion across {len(axis.tsv_paths):,} LD blocks "
        f"(n_workers={options.n_workers})..."
    )
    format_version = CHECKPOINT_FORMAT if axis.prepared_dir is None else CPRA_CHECKPOINT_FORMAT
    blocks_dir = checkpoint_blocks_dir(checkpoint_dir, format_version=format_version)

    pending, n_existing = _pending_tasks(axis, src, blocks_dir, options, scoring)
    if pending:
        print(f"  {n_existing:,} blocks already checkpointed, {len(pending):,} remaining")
    run_block_tasks(
        _opened_inline(pending, src, options.n_workers), options.n_workers, _run_block,
        # A worker reads every Analysis's cells at its block's rows, whichever it completes.
        task_bytes=lambda task: block_bytes(task.rows, axis.n_analyses),
    )
    return blocks_dir


def _pending_tasks(
    axis: _UnionAxis, src: Path, blocks_dir: Path, options: CompletionOptions,
    scoring: ScoringPlan | None,
) -> tuple[list[_BlockTask], int]:
    """Each block's task whose checkpoint is not yet in ``blocks_dir``, and how many are."""
    pending: list[_BlockTask] = []
    n_existing = 0
    for tsv_path in axis.tsv_paths:
        block_id = f"{tsv_path.parent.name}/{tsv_path.stem}"
        ckpt_path = blocks_dir / f"{sanitize_block_id(block_id)}.npz"
        if ckpt_path.exists():
            n_existing += 1  # fills read from the checkpoint in Phase 3
        else:
            pending.append(
                _BlockTask(
                    tsv_path=tsv_path,
                    source_path=src,
                    min_cor=options.min_cor,
                    thresh=options.thresh,
                    max_components=options.max_components,
                    checkpoint_path=ckpt_path,
                    placement=axis.block_placement.get(tsv_path),
                    ceded=axis.ceded.get(tsv_path, frozenset()),
                    prepared_path=None if axis.prepared_dir is None else prepared_block_path(
                        axis.prepared_dir, tsv_path
                    ),
                    scoring=None if scoring is None else scoring.block(block_id),
                    panel=axis.panel if axis.prepared_dir is None else None,
                    rows=axis.block_rows.get(tsv_path, 0),
                )
            )

    return pending, n_existing


def _opened_inline(pending: list[_BlockTask], src: Path, n_workers: int) -> list[_BlockTask]:
    """``pending``, each carrying one opening of ``src`` where one process runs them all in
    turn (`_OpenedSource`), dropped with the tasks; a pool's workers each open their own,
    as they always have, and no pending block opens nothing."""
    if not pending or n_workers > 1:
        return pending
    opened = _OpenedSource.open(src)
    return [replace(task, source=opened) for task in pending]


def _reference_eaf(axis: _UnionAxis, ld_dir: Path, ancestry: str) -> np.ndarray | None:
    directory = axis.prepared_dir
    if directory is None:
        return panel_reference_eaf(ld_dir, ancestry, axis.merged_variants)
    snapshots = (prepared_block_path(directory, tsv) for tsv in axis.tsv_paths)
    return available_reference_eaf(cpra_reference_eaf(axis.new_alid_to_idx, snapshots))


def _merge_checkpoint_fills(
    staged: StagedRelease,
    axis: _UnionAxis,
    blocks_dir: Path,
    ld_dir: Path,
    ancestry: str,
    source_encoding: StoreEncoding,
    n_workers: int = 1,
    mask: str = "imputed",
    floored: bool = False,
) -> _MergedFills:
    """Resolve every block checkpoint's fills to union rows and shard them by
    output row-band on disk, creating the empty completed planes alongside.
    The final zarr writer then reads only the shard for the band it is
    writing, so Phase 3 never needs a whole-genome fill array in RAM (issue
    044). ``impute_mask`` is applied here, where a worker's candidate fills
    become the release's (ADR 0028): dropping fills only, later, at the write
    left ``completion_quality`` -- and through it ``analyses.tsv`` -- counting
    cells the release does not hold."""
    print("Merging block results from checkpoints...")
    union = sorted_union_map(axis.new_alid_to_idx)

    # Reference EAF for imputed cells (ADR 0037 §4): an imputed cell's
    # frequency *is* the panel's -- one `float32` per variant, never a fallback
    # for observed cells. Asked for whatever the source declares, `absent`
    # included: a release whose Analyses reported no frequency still gains
    # imputed cells with the panel's frequency (issue #113).
    src_has_eaf = not source_encoding.eaf.is_absent
    eaf_reference = _reference_eaf(axis, ld_dir, ancestry)
    encoding = source_encoding.with_eaf_reference(eaf_reference is not None)
    effective_chunks = _create_completed_zarr(
        staged,
        axis.n_variants,
        axis.n_analyses,
        axis.on_panel,
        DEFAULT_CHUNK_SHAPE,
        DEFAULT_DTYPE,
        encoding,
        src_has_eaf=src_has_eaf,
        eaf_reference=eaf_reference,
        mask=mask,
    )
    fill_shard_dir, quality_count, left_missing = shard_checkpoint_fills(
        blocks_dir, staged, union, axis.n_variants,
        _fill_shard_key(staged, effective_chunks, axis.n_analyses),
        impute_mask=axis.impute_mask, n_workers=n_workers, floored=floored,
    )
    print(f"Wrote {quality_count:,} completion quality rows")
    return _MergedFills(
        encoding, eaf_reference is not None, effective_chunks, fill_shard_dir,
        LeftOut.from_merge(left_missing, axis.n_analyses),
        owned_row_frequencies(blocks_dir, union, axis.n_variants) if floored else None,
    )


def _fill_shard_key(
    staged: StagedRelease, effective_chunks: tuple[int, int], n_analyses: int
) -> ShardKey:
    """Fills sharded by the band of rows and the column shard they land in, so the band's
    part that owns a column shard reads its own Analyses' fills alone (#599 review round 3)."""
    band_rows = completion_band_rows(_dense_shard_rows(staged, effective_chunks), n_analyses)
    columns = _dense_shard_rows(staged, effective_chunks, axis=1)
    return by_row_band_and_column(band_rows, columns, n_analyses)


class _MergedFills(NamedTuple):
    """The merge's product: the completed plan, whether the panel's frequency is
    held, the planes' chunks, the fill shards, and per Analysis the fills it left
    missing for an SE above `float16`'s range (issue #338)."""

    encoding: StoreEncoding
    eaf_reference_present: bool
    effective_chunks: tuple[int, int]
    fill_shard_dir: Path
    left_missing: np.ndarray
    #: Each axis row's owning blocks' judged panel MAF, for a 0.4.0 completion (#565).
    owned: OwnedRowFrequencies | None = None


def finalisation_bindings(checkpoint_dir: Path) -> dict[str, str]:
    """What binds a Hybrid's finalisation record (#594) before its axis is made: every
    parameter ``checkpoint_dir`` records (the source's identity, sample sizes and floors,
    the panel, the Analyses left Observed-Only), the package version, the code itself
    (`implementation`: an editable checkout switched keeps its version) and the record's
    format, each as a digest. `_Recorded` adds the axis, the Analyses and the crossovers."""
    from opengwasdb.version import __version__

    values = {f"params.{key}": json.dumps(value, sort_keys=True)
              for key, value in read_checkpoint_params(checkpoint_dir).items()}
    values["package"] = __version__
    values["implementation"] = implementation()
    values["finalisation_format"] = str(FINALISATION_FORMAT)
    return {key: bindings_digest([value]) for key, value in values.items()}


@dataclass(frozen=True)
class _Recorded:
    """A Hybrid's Dense pass under its finalisation record (#594), and what binds the record
    to the run's inputs: every parameter the checkpoint records, the package and the
    record's format (`Finalisation.require_bindings`), and, once the axis is made, its
    variants in order."""

    fin: Finalisation
    bindings: dict[str, str]

    @classmethod
    def of(
        cls, fin: Finalisation, checkpoint_dir: Path, crossovers: CrossoverCells | None,
    ) -> _Recorded:
        count = str(0 if crossovers is None else len(crossovers))
        return cls(fin, {**finalisation_bindings(checkpoint_dir),
                         "crossovers": bindings_digest([count])})

    def _bound(self, axis: _UnionAxis) -> dict[str, str]:
        alids = hashlib.sha256()
        for variant in axis.merged_variants:
            alids.update(variant.alid.encode())
            alids.update(b"\n")
        return {**self.bindings, "axis": alids.hexdigest(),
                "analyses": bindings_digest(a.analysis_id for a in axis.src_analyses)}

    def begin(self, merged: _MergedFills, axis: _UnionAxis) -> None:
        """Record the merge, the record's first unit, with what a resume past it reads."""
        owned = {} if merged.owned is None else {
            f"owned_{k}": slot for k, slot in enumerate(merged.owned.slots)}
        self.fin.begin(self._bound(axis), {
            "eaf_reference_present": bool(merged.eaf_reference_present),
            "effective_chunks": [int(c) for c in merged.effective_chunks],
            "floored": merged.owned is not None,
            "dbsnp": axis.dbsnp,
        }, left_missing=np.asarray(merged.left_missing), **owned)

    def merge(
        self, staged: StagedRelease, axis: _UnionAxis, source_encoding: StoreEncoding,
        merge: Callable[[], _MergedFills],
    ) -> _MergedFills:
        """The merge, recorded once it is on disk; or, on a resume past it, what it made,
        from the record, once the record is held to this run's inputs."""
        merged = self.merged(staged, source_encoding)
        if merged is not None:
            self.fin.require_bindings(self._bound(axis))
            return merged
        merged = merge()
        self.begin(merged, axis)
        return merged

    def merged(self, staged: StagedRelease, source_encoding: StoreEncoding) -> _MergedFills | None:
        """What the recorded merge made, or None where it is not recorded."""
        data = self.fin.reuse("dense_merge")
        if data is None:
            return None
        arrays = self.fin.arrays("dense_merge") or {}
        slots = sorted((k for k in arrays if k.startswith("owned_")),
                       key=lambda k: int(k.removeprefix("owned_")))
        return _MergedFills(
            source_encoding.with_eaf_reference(bool(data["eaf_reference_present"])),
            bool(data["eaf_reference_present"]),
            (int(data["effective_chunks"][0]), int(data["effective_chunks"][1])),
            staged.path / FILL_SHARDS,
            arrays["left_missing"],
            OwnedRowFrequencies(tuple(arrays[k] for k in slots)) if data["floored"] else None,
        )


def _stream_completed_arrays(
    staged: StagedRelease,
    src_root: Any,
    axis: _UnionAxis,
    blocks_dir: Path,
    ld_dir: Path,
    ancestry: str,
    source_encoding: StoreEncoding,
    timer: PhaseTimer,
    n_workers: int = 1,
    report_totals: bool = True,
    mask: str = "imputed",
    floors: ObservedMafFloors | None = None,
    crossovers: CrossoverCells | None = None,
    recorded: _Recorded | None = None,
) -> _CompletedArrays:
    """Phase 3 — stream the completed z/se/imputed matrix out of the sharded
    checkpoints into row-band writes (issue 044), across ``n_workers`` (#321),
    returning the counts the metadata phases must state. The merge and the
    band write are charged to ``timer`` separately. A 0.4.0 completion (``floors``)
    counts each cell its blocks skipped below the Analysis's observed MAF floor once,
    apart from the failed ones (`_band_skips`, #565). ``recorded``: `_Recorded.merge`."""

    def merge() -> _MergedFills:
        with _completion_phase(timer, MERGE_PHASE):
            return _merge_checkpoint_fills(
                staged, axis, blocks_dir, ld_dir, ancestry, source_encoding, n_workers, mask,
                floored=floors is not None,
            )

    merged = (merge() if recorded is None
              else recorded.merge(staged, axis, source_encoding, merge))
    encoding, eaf_reference_present, effective_chunks, fill_shard_dir = merged[:4]
    skips = (
        None if floors is None or merged.owned is None
        else FloorSkips(merged.owned, _floor_vector(floors, axis))
    )
    print("Writing data.zarr (band-streamed)...")
    with _completion_phase(timer, BAND_PHASE):
        tallies = _write_completed_bands(
            staged, src_root, axis.out_to_src, axis.on_panel, fill_shard_dir, effective_chunks,
            axis.n_variants, axis.n_analyses, source_encoding, encoding,
            impute_mask=axis.impute_mask, name_row=lambda row: axis.merged_variants[row].alid,
            n_workers=n_workers, mask=mask, skips=skips, crossovers=crossovers,
            fin=None if recorded is None else recorded.fin,
        )
    if recorded is None:
        shutil.rmtree(fill_shard_dir, ignore_errors=True)
    if tallies.below_attempts is not None:
        _require_skips_counted(staged, tallies.below_attempts)
    return replace(_completed_arrays(axis, tallies, merged, report_totals), skips=skips)


def _floor_vector(floors: ObservedMafFloors, axis: _UnionAxis) -> np.ndarray:
    """Each Analysis's observed MAF floor, NaN where it has none or is not completed."""
    vector = np.full(axis.n_analyses, np.nan, dtype=np.float64)
    for analysis, floor in floors.floors.items():
        if axis.impute_mask is None or axis.impute_mask[analysis]:
            vector[analysis] = floor
    return vector


def _require_skips_counted(staged: StagedRelease, attempts: np.ndarray) -> None:
    """Refuse a release whose cells, judged again by each owning block's panel MAF, give
    other skips below the floor than the blocks' `completion_quality` rows count: the
    per-cell count is the release's, and it must be the kernel's."""
    with closing(staged.index_connection()) as db:
        counted = below_floor_totals(db, len(attempts))
    if counted is None or not np.array_equal(counted, attempts):
        first = int(np.flatnonzero(counted != attempts)[0]) if counted is not None else 0
        raise RuntimeError(
            f"complete-dense: Analysis {first}'s blocks count "
            f"{'no' if counted is None else int(counted[first])} target(s) skipped below its "
            f"observed MAF floor, but its cells give {int(attempts[first])}"
        )


def _completed_arrays(
    axis: _UnionAxis, tallies: _BandTallies, merged: _MergedFills, report_totals: bool = True
) -> _CompletedArrays:
    """The band write's counts, said once and returned for the metadata phases.

    The merge left every fill above `float16`'s SE range missing, so a band
    write that leaves one out is a fill the merge did not judge: refused, as
    `completion_quality` would then count an imputed cell the release lacks.
    """
    if tallies.imputed_out_of_range.any():
        raise ValueError(
            "complete-dense: the band write left out "
            f"{int(tallies.imputed_out_of_range.sum()):,} imputed cell(s) for an SE above "
            "float16's range, which the checkpoint merge should have left missing"
        )
    left_out = LeftOut.of(tallies.se_out_of_range, merged.left_missing)
    log_se_out_of_range(
        left_out.total,
        [analysis.analysis_id for analysis in axis.src_analyses],
        where="complete-dense",
    )
    n_missing_off_panel = tallies.n_missing_off_panel
    n_missing_imputation_failed = tallies.n_missing_imputation_failed
    total_imputed = tallies.total_imputed
    n_missing_off_panel_total = int(n_missing_off_panel.sum())
    if report_totals:
        print(
            f"Completion done: {total_imputed:,} imputed, "
            f"{n_missing_imputation_failed:,} imputation-failed, "
            f"{n_missing_off_panel_total:,} off-panel missing"
        )
    return _CompletedArrays(
        encoding=merged.encoding,
        eaf_reference_present=merged.eaf_reference_present,
        n_missing_off_panel=n_missing_off_panel,
        n_missing_off_panel_total=n_missing_off_panel_total,
        n_missing_imputation_failed=n_missing_imputation_failed,
        total_imputed=total_imputed,
        imputed_by_analysis=tallies.imputed_by_analysis,
        left_out=left_out,
        se_counts=tallies.se_counts,
        below_by_analysis=tallies.below_by_analysis,
        overwritten=tallies.overwritten,
    )


def _checked_dense_source(manifest: StoreManifest, src: Path) -> str:
    """The source preconditions, checked with the other source preconditions
    rather than at manifest-write time: a completion that cannot honour its
    source's format should fail before it spends an hour imputing (ADR 0038
    §4), and Dense reference completion is only defined over a Dense,
    Observed-Only, GWAS Coverage source: completion fills the cells a source
    left missing, and only `gwas` makes every such cell mean \"the source did
    not report this\" rather than \"this was filtered out\" (issue #298)."""
    source_format_version = check_writable_format_version(
        manifest.format_version, source=f"source release {src}"
    )
    if manifest.primary_layout is not PrimaryStorageLayout.DENSE:
        raise ValueError(f"source store is not Dense (primary_layout={manifest.primary_layout})")
    if manifest.completion_state is not CompletionState.OBSERVED_ONLY:
        raise ValueError(
            f"source store is not Observed-Only (completion_state={manifest.completion_state})"
        )
    if manifest.association_coverage is not AssociationCoverage.GWAS:
        raise ValueError(
            "Dense reference completion only supports GWAS Coverage sources "
            f"(association_coverage={manifest.association_coverage.value})"
        )
    return source_format_version


def _write_completed_manifest(
    staged: StagedRelease,
    manifest: StoreManifest,
    source_format_version: str,
    axis: _UnionAxis,
    arrays: _CompletedArrays,
    *,
    options: CompletionOptions,
    panel: PanelIdentity,
    ancestry: str,
) -> None:
    """Phase 4a — the completed release's manifest and provenance. Written
    before analyses.tsv/overview.html below, because overview.html reads
    manifest.json fresh from output_path for its header (ADR 0032), so it must
    already reflect the completed release, not the source's. The completed
    release keeps its source's `format_version` and encoding -- completion
    writes into the source's arrays and therefore its encoding (ADR 0038 §4),
    the one addition being `eaf_reference` (ADR 0037 §4)."""
    completed_manifest = completed_release_manifest(
        manifest,
        encoding=arrays.encoding,
        release_id=options.release_id,
        source_format_version=source_format_version,
        completion_provenance=build_completion_provenance(
            ld_panel=panel,
            ancestry=ancestry,
            min_cor=options.min_cor,
            thresh=options.thresh,
            **({} if options.max_components is None else {
                "max_components": options.max_components,
            }),
            n_variants_total=axis.n_variants,
            n_variants_new=axis.n_variants_new,
            n_imputed=arrays.total_imputed,
            n_missing_off_panel=arrays.n_missing_off_panel_total,
            n_missing_imputation_failed=arrays.n_missing_imputation_failed,
            **{SE_OUT_OF_RANGE_KEY: arrays.left_out.provenance()},
            **axis.panel_placement,
            **_se_exceptions_entry(arrays, axis),
        ),
    )
    if axis.dbsnp is not None:
        completed_manifest = replace(
            completed_manifest, provenance={**completed_manifest.provenance, "dbsnp": axis.dbsnp},
        )
    staged.write_manifest(_record_effective_dense_chunk_shape(completed_manifest, staged))


def _se_exceptions_entry(arrays: _CompletedArrays, axis: _UnionAxis) -> dict[str, Any]:
    """`provenance.completion.se_exceptions` for a residual SE plane, logged as
    Ragged completion logs it: each Analysis's share, and those over budget (#390)."""
    if arrays.se_counts is None:
        return {}
    record = se_exception_record(
        arrays.se_counts, [analysis.analysis_id for analysis in axis.src_analyses]
    )
    report_se_exceptions(record, where="complete-dense")
    return {"se_exceptions": record}


def _record_effective_dense_chunk_shape(
    manifest: StoreManifest, staged: StagedRelease
) -> StoreManifest:
    """State the chunk shape the completed Dense planes actually have.

    Completion writes the completed grid at `DEFAULT_CHUNK_SHAPE`, clipped to
    the array dimensions -- not at the source's build-wide hint.  A completed
    release therefore inherits a `provenance.dense.chunk_shape` describing the
    source's *intended* layout, which is not the completed arrays' layout
    whenever the two differ.  A manifest that describes one shape over arrays
    of another is the silent failure class #245's recorded-layout rule exists
    to catch, so completion records what it wrote (the root attrs already carry
    it; this makes the manifest agree).
    """
    dense = dict(manifest.provenance.get("dense", {}))
    if not dense:
        return manifest
    attrs = dict(staged.arrays(mode="r").attrs)
    if attrs.get("chunk_shape") is None:
        return manifest
    # Record the whole layout, not only the inner chunk: a completed release
    # that inherited the source's `shard_shape` or compressor but wrote arrays
    # with another is the same silent-failure class (issue #245, #247). From
    # 0.3.0 the manifest and the root attrs are the two recordings: the
    # `index.sqlite` `dense` blob 0.2 carried as a third is dropped (ADR 0102).
    for key in ("chunk_shape", "shard_shape", "compressor", "zarr_format"):
        if key in attrs:
            dense[key] = attrs[key]
    return replace(manifest, provenance={**manifest.provenance, "dense": dense})


def _completed_analysis_rows(
    staged: StagedRelease,
    axis: _UnionAxis,
    arrays: _CompletedArrays,
    *,
    ancestry: str,
    source: str,
    source_format_version: str,
    floors: ObservedMafFloors | None = None,
    reference_n: ReferenceSampleSizes | None = None,
) -> list[Analysis]:
    """Phase 4b — the completed ``analyses.tsv`` rows: the source's rows with
    the completion rollup columns refreshed, ``n_missing_se_out_of_range`` the
    source's carried forward plus what this completion left out (issue #338),
    and the pre-completion Top-Hit Counts zeroed so ``add_hit_counts`` sets
    fresh post-completion counts rather than adding onto stale ones. A 0.4.0
    completion (``floors``) records each completed Analysis's observed MAF floor and
    the targets its blocks skipped below it (#565, `floor_columns`), and the reference N
    its fills were scaled to (#587, `reference_n_text`)."""
    carried = carried_counts(axis.src_analyses, source_format_version, source=source)
    print("Writing analyses.tsv...")
    with staged.index_connection() as dst_db:
        # The cells the mask holds, not the blocks' sum: a cell two blocks fill is
        # one cell, and one they conflict on is none (#362).
        quality_rollup = completion_quality_rollup(
            dst_db, axis.n_analyses,
            imputed=arrays.imputed_by_analysis, missing=arrays.n_missing_off_panel,
        )
    return reset_top_hit_counts(arrays.left_out.recorded(
        [
            with_floor_columns(replace(
                a,
                completed_against=(
                    ancestry if axis.impute_mask is None or axis.impute_mask[i] else ""
                ),
                # `eaf_scope` is derived from what the release actually holds, not
                # copied forward -- the declaration disagreeing with the arrays is
                # the defect that got through review on #106 (ADR 0037 §4).
                eaf_scope=completed_eaf_scope(a, quality_rollup[i], arrays.eaf_reference_present),
                completion_median_pearson_r=quality_rollup[i].median_pearson_r,
                completion_n_imputed_total=quality_rollup[i].n_imputed_total,
                completion_n_missing_total=quality_rollup[i].n_missing_total,
                completion_reference_n=reference_n_text(reference_n, i, _completes(axis, i)),
            ), floors, i, _below(arrays, i), _completes(axis, i))
            for i, a in enumerate(axis.src_analyses)
        ],
        carried,
    ))


def _completes(axis: _UnionAxis, analysis: int) -> bool:
    """Whether the completion imputes ``analysis`` (ADR 0028's ancestry match)."""
    return axis.impute_mask is None or bool(axis.impute_mask[analysis])


def _below(arrays: _CompletedArrays, analysis: int) -> int | None:
    """An Analysis's cells skipped below its observed MAF floor; None for a 0.3 completion."""
    return None if arrays.below_by_analysis is None else int(arrays.below_by_analysis[analysis])


def _finalise_release(
    staged: StagedRelease,
    dst: Path,
    axis: _UnionAxis,
    arrays: _CompletedArrays,
    dst_analyses: list[Analysis],
    options: CompletionOptions,
) -> CompletionResult:
    """Phase 5 — top-hit indexes and the final summary. The indexes read the
    completed arrays, and ``analyses.tsv``'s Top-Hit Counts read the indexes
    (ADR 0032), so both are written once, here, after Phase 3 and 4."""
    print("Building top-hit indexes...")
    build_top_hit_indexes(staged.path, encoding=arrays.encoding, n_workers=options.n_workers)
    write_analyses_tsv(staged.path, add_hit_counts(staged.path, dst_analyses))
    result = _completion_result(dst, axis, arrays, dst_analyses)
    if options.report_totals:
        print(
            f"Reference completion complete: {result.n_variants:,} variants, "
            f"{result.n_analyses:,} analyses ({result.n_imputed:,} imputed, "
            f"{result.n_missing_off_panel:,} off-panel missing, "
            f"{result.n_missing_imputation_failed:,} imputation-failed"
            f"{below_floor_note(result.n_below_floor)})"
        )
    return result


def _completion_result(
    dst: Path, axis: _UnionAxis, arrays: _CompletedArrays, dst_analyses: list[Analysis],
) -> CompletionResult:
    """What a pass reports: its counts, from the band write's and the Analyses' rows."""
    return CompletionResult(
        output_path=dst,
        n_variants=axis.n_variants,
        n_analyses=axis.n_analyses,
        n_imputed=arrays.total_imputed,
        n_missing_off_panel=arrays.n_missing_off_panel_total,
        n_missing_imputation_failed=arrays.n_missing_imputation_failed,
        n_below_floor=below_floor_total(dst_analyses),
        skips=arrays.skips,
        overwritten=arrays.overwritten,
    )


@contextmanager
def _staged_completion(
    dst: Path, checkpoint_dir: Path, ld_dir: Path, ancestry: str, panel_version: PanelInputs,
    *, direct: bool = False,
) -> Iterator[StagedRelease]:
    """Settle checkpoint eligibility before the staging context publishes the release.
    ``direct``: a Hybrid's Dense Component with a finalisation record (#594), written in
    place at ``dst``, inside the Hybrid's own staged release, whose staging publishes both;
    a work directory of its own, discarded on failure, would discard the units recorded."""
    staging = nullcontext(_direct_staging(dst)) if direct else OpenGWASDBStore.staging(
        dst, overwrite=True)
    with staging as staged, protect_panel_reads(checkpoint_dir, ld_dir, ancestry, panel_version):
        yield staged


def _direct_staging(dst: Path) -> StagedRelease:
    dst.mkdir(exist_ok=True)
    return StagedRelease(dst)


def _run_completion(
    src: Path, dst: Path, ld_dir: Path,
    *,
    ancestry: str, panel_version: PanelInputs, options: CompletionOptions,
    checkpoint_dir: Path,
    impute_analysis_ids: set[str] | None = None,
    genome: CompletionGenome | None = None,
    naming: BuildDbsnp | None = None,
    opened: OpenedPanel | None = None,
    floors: ObservedMafFloors | None = None, largest: Mapping[int, float] | None = None,
    crossovers: CrossoverSource | None = None, finalisation: Finalisation | None = None,
    fixed_axis: bool = False,
) -> CompletionResult:
    """The Dense Reference Completion pipeline (ADR 0022, ADR 0023): a thin
    orchestrator over the five phases above, all inside one staged release so
    a failure leaves no half-written store behind (resume reads the per-block
    checkpoints Phase 2 left). Under a Hybrid's ``finalisation`` record (#594) it writes
    into the Hybrid's staged release and records each unit after the blocks (`_Recorded`)."""
    timer = PhaseTimer()
    started = time.monotonic()
    fin = finalisation
    with _staged_completion(
        dst, checkpoint_dir, ld_dir, ancestry, panel_version, direct=fin is not None,
    ) as staged:
        source = open_store(src)
        manifest = source.manifest
        source_format_version = _checked_dense_source(manifest, src)
        print(f"Source store: {manifest.store_id} / {manifest.release_id}")

        prepared = (
            None if genome is None else _CpraPanel(checkpoint_dir / PREPARED_PANEL_DIR, genome)
        )
        with _completion_phase(timer, AXIS_PHASE):
            axis = _build_union_axis(
                src, staged, ld_dir, ancestry, impute_analysis_ids, prepared, naming, opened,
                recorded=_claimed(fin), fixed=fixed_axis,
            )
        placed = _placed_crossovers(crossovers, axis)
        src_root = source.arrays(mode="r")
        scoring = _scoring_plan(axis, floors, largest)
        with _completion_phase(timer, BLOCK_PHASE):
            blocks_dir = _complete_pending_blocks(axis, src, checkpoint_dir, options, scoring)
        arrays = _stream_completed_arrays(
            staged, src_root, axis, blocks_dir, ld_dir, ancestry, manifest.encoding, timer,
            options.n_workers, options.report_totals,
            mask=completed_mask_plane(source_format_version), floors=floors, crossovers=placed,
            recorded=None if fin is None else _Recorded.of(fin, checkpoint_dir, placed),
        )
        if _due(fin, "dense_records"):
            _write_dense_records(staged, manifest, source_format_version, axis, arrays,
                                 options, checkpoint_dir, ancestry)
            _completed(fin, "dense_records")
        dst_analyses = _completed_analysis_rows(
            staged, axis, arrays, ancestry=ancestry, source=f"source release {src}",
            source_format_version=source_format_version, floors=floors,
            reference_n=None if scoring is None else scoring.reference_n,
        )
        result = _indexed(fin, timer, staged, dst, axis, arrays, dst_analyses, options)
    _log_phase_report(timer, started)
    return result


def _write_dense_records(
    staged: StagedRelease, manifest: StoreManifest, source_format_version: str,
    axis: _UnionAxis, arrays: _CompletedArrays, options: CompletionOptions,
    checkpoint_dir: Path, ancestry: str,
) -> None:
    """Phase 4's manifest, the fill shards the band write read removed with it: one unit of
    a Hybrid's record (#594), whose replay finds them gone."""
    shutil.rmtree(staged.path / FILL_SHARDS, ignore_errors=True)
    _write_completed_manifest(
        staged, manifest, source_format_version, axis, arrays, options=options,
        panel=checkpointed_panel(checkpoint_dir), ancestry=ancestry,
    )


def _claimed(fin: Finalisation | None) -> dict[str, Any] | None:
    """Hold a Hybrid's checkpoint for the run (`Finalisation.claimed`), before any block
    runs; what its merge recorded, where a resume is past it."""
    if fin is None:
        return None
    fin.claimed()
    return fin.done("dense_merge")


def _indexed(
    fin: Finalisation | None, timer: PhaseTimer, staged: StagedRelease, dst: Path,
    axis: _UnionAxis, arrays: _CompletedArrays, dst_analyses: list[Analysis],
    options: CompletionOptions,
) -> CompletionResult:
    """Phase 5 (`_finalise_release`), unless a resume finds it recorded: then its result
    alone, from the counts the band write's records hold."""
    if not _due(fin, "dense_index"):
        return _completion_result(dst, axis, arrays, dst_analyses)
    with _completion_phase(timer, TOP_HIT_PHASE):
        result = _finalise_release(staged, dst, axis, arrays, dst_analyses, options)
    _completed(fin, "dense_index")
    return result


#: Where the merge shards the blocks' fills by band (`shard_checkpoint_fills`), in the
#: staged release until the band write has read them.
FILL_SHARDS = "fill_shards"


def _due(fin: Finalisation | None, stage: str) -> bool:
    """Whether the unit ``stage`` runs: always without a record; with one, unless it is
    recorded done, which is then reused. One that runs is entered first (`Finalisation.enter`)."""
    if fin is None:
        return True
    if fin.reuse(stage) is not None:
        return False
    fin.enter(stage)
    return True


def _completed(fin: Finalisation | None, stage: str, data: Mapping[str, Any] | None = None) -> None:
    if fin is not None:
        fin.complete(stage, data)


# Row-band height for streaming the completed matrix — the seed/fill/write pass
# never holds the full (n_variants × n_analyses) matrices in RAM (issue 044).
#: A fixed row target in place of `_BAND_TARGET_BYTES` (tests set one); None sizes a band
#: by what it costs.
_BAND_ROWS: int | None = None
#: What one band's worker may hold, beside its fork (`_band_bytes`), unless one shard is
#: more (#599 round 3): 4 GiB. A band was 250,000 rows whatever the width, 15.6 GiB at
#: OGS-00011's 3,317 Analyses, so the pool ran 6 to 9 workers; a band a shard high halves
#: that. The rule is the grid's alone, never the host's memory, so a resume cuts the bands,
#: and their fill shards and records, as the run it resumes did.
_BAND_TARGET_BYTES = 4 * 1024**3
#: The most rows a band takes however narrow the grid: the band before #599 sized it by
#: bytes, so a narrow release's bands still spread across the workers (OGS-00033's 2
#: Analyses fit 71 M rows, its whole axis, in the byte target alone).
_BAND_ROW_CAP = 250_000


def completion_band_rows(shard_rows: int, n_analyses: int) -> int:
    """Rows per completion band: whole Dense shards, as many as keep a band's measured
    bytes (`_band_bytes`, over ``n_analyses`` columns) within `_BAND_TARGET_BYTES` and its
    rows within `_BAND_ROW_CAP`, one at least: a function of the grid alone, so a resume
    cuts the bands the run it resumes did.

    The completion band writer sets ``z_arr[r0:r1]`` and the same for se,
    imputed and eaf, so a band that ends inside a shard turns every one of those
    writes into a read-modify-write (issue #247).
    """
    rows = max(int(shard_rows), 1)
    if _BAND_ROWS is not None:
        return max(rows, (_BAND_ROWS // rows) * rows)
    cell = _BAND_BYTES_PER_CELL * max(int(n_analyses), 1)
    fit = min(max(_BAND_TARGET_BYTES - _BAND_FIXED_BYTES, 0) // cell, _BAND_ROW_CAP)
    return max(rows, int(fit) // rows * rows)


# The observed-view check derives the same band from a completed Store's `z`
# (issue #289), so the rule is public; tests have always imported this name.
_completion_band_rows = completion_band_rows


def _dense_shard_rows(
    staged: StagedRelease, effective_chunks: tuple[int, int], axis: int = 0,
) -> int:
    """The variant-axis height of the completed planes' shard, read from `z`; with
    ``axis`` 1, its width in Analyses (`_fill_columns`)."""
    shards = getattr(staged.arrays(mode="r")["z"], "shards", None)
    return int(shards[axis]) if shards is not None else int(effective_chunks[axis])


def _create_se_plane(
    root: Any, codec: StoreCodec, grid: tuple[int, int], chunks: tuple[int, int]
) -> None:
    """The completed grid's `se`, in the destination's own dtype and missing marker."""
    create_array(
        root,
        "se",
        ArrayRole.DENSE_STATISTIC_PLANE,
        shape=grid,
        dtype=codec.encoding.se.dtype,
        fill_value=SE_MISSING if codec.encoding.se.is_residual else float("nan"),
        compressor=compressor(),
        hint=chunks,
    )


def _create_completed_planes(
    root: Any,
    codec: StoreCodec,
    n_variants: int,
    n_analyses: int,
    chunk_shape: tuple[int, int],
    src_has_eaf: bool,
    mask: str = "imputed",
) -> tuple[int, int]:
    """The completed grid's planes; returns the effective clipped chunks.

    z and se are missing-filled, the ``mask`` plane is 0-filled (`imputed`) or filled with
    `R2_NONE` (0.4.0 `r2_pred`), and eaf appears only when
    the observed store carried one (ADR 0036) -- completion adds panel rows, it
    does not invent frequencies the source never reported.  Each plane gets its
    own missing marker (spec §15).

    SE is created in the destination's own dtype and coded as each band is
    written (#321), not staged as a `float32` plane and rewritten: the plane,
    and its fresh seam compressor, are the ones the rewrite made (issue #326).
    """
    grid = (n_variants, n_analyses)

    def plane(name: str, role: ArrayRole, plane_dtype: Any, fill: Any, hint: Any) -> Any:
        return create_array(
            root,
            name,
            role,
            shape=grid,
            dtype=plane_dtype,
            fill_value=fill,
            compressor=_COMPRESSOR,
            hint=hint,
        )

    z_array = plane(
        "z", ArrayRole.DENSE_STATISTIC_PLANE, codec.z_dtype, codec.z_fill_value, chunk_shape
    )
    # The role's layout policy clipped the chunk shape to the array dimensions
    # (ADR 0021); read the effective chunks back for the band writers.
    effective_chunks = (int(z_array.chunks[0]), int(z_array.chunks[1]))
    _create_se_plane(root, codec, grid, effective_chunks)
    plane(mask, ArrayRole.DENSE_IMPUTED_MASK, "uint8", mask_fill_value(mask), effective_chunks)
    if src_has_eaf:
        plane(
            "eaf",
            ArrayRole.DENSE_STATISTIC_PLANE,
            codec.eaf_dtype,
            codec.eaf_fill_value,
            effective_chunks,
        )
    return effective_chunks


def _create_completed_zarr(
    staged: StagedRelease,
    n_variants: int,
    n_analyses: int,
    on_panel: np.ndarray,
    chunk_shape: tuple[int, int],
    dtype: str,
    encoding: StoreEncoding,
    src_has_eaf: bool = False,
    eaf_reference: np.ndarray | None = None,
    mask: str = "imputed",
) -> tuple[int, int]:
    """Create empty z/se (missing-filled), imputed (0), and the 1-D on_panel
    datasets, plus `eaf` when the observed store carried one (ADR 0036). The
    matrices are filled by ``_write_completed_bands``; on_panel is small enough
    to write in one shot.

    The planes are created in the **source's** encoding, which completion
    preserves rather than re-stamping (ADR 0038 §4), and each is filled with
    its own missing marker (spec §15)."""
    root = staged.arrays(mode="w")
    effective_chunks = _create_completed_planes(
        root, StoreCodec(encoding), n_variants, n_analyses, chunk_shape, src_has_eaf, mask
    )
    create_array(
        root,
        "on_panel",
        ArrayRole.DENSE_ON_PANEL,
        data=on_panel.astype(np.uint8),
        dtype="uint8",
        compressor=_COMPRESSOR,
        hint=effective_chunks,
    )
    if eaf_reference is not None:
        write_eaf_reference(root, eaf_reference, compressor=_COMPRESSOR)
    if encoding.n_grid is not None:
        # The source's per-variant N, on the completed axis, written with the bands (#587).
        create_dense_grid(root, n_variants, len(encoding.n_grid.analysis_index))
    root.attrs["layout"] = "dense"
    root.attrs["completion_state"] = "reference_completed"
    root.attrs.update(dense_layout_records((n_variants, n_analyses), hint=chunk_shape))
    return effective_chunks


# ── the completed-band write ──────────────────────────────────────────────
#
# Each row band is written whole by one call, `_complete_band`: it reads the
# band's source rows once (z, SE, and the EAF the SE was decoded against),
# lands the band's fills, counts what is still missing, and encodes and writes
# every plane in the destination's encoding (`AssociationCodec`: z, then EAF,
# then SE against the EAF a reader decodes). A band is whole Dense shards, so
# the bands run on the completion write pool and each worker writes only the
# shards its band owns; the parent adds the bands' counts and side-table
# entries in band order (#321). A band holds its own cells and codes whole --
# its fills land anywhere in it -- and every read, count and encode inside it
# steps through `store.grid_step.STEP_CELLS` at a time (`step_rows`).

#: A band worker's fixed footprint and its footprint per cell of its band, in
#: bytes: what the write pool divides the host's budget by (`_band_bytes`). A
#: band holds its z, SE and EAF (`float32`), its imputed mask, its `n` codes and
#: its codes; the fixed part is a step's intermediates (`STEP_CELLS`). Fitted to
#: the peak RSS each band added over its worker's fork, measured on real bands
#: (#599): 23.1 bytes a cell over OGS-00011's 122 bands of 3,317 Analyses (the
#: fit's intercept over 663.4 M cells), and 14 MiB fixed over 104 bands of a
#: 2-Analysis Hybrid. Set at 28 a cell (21% above) and 256 MiB fixed, 16 bytes a
#: cell of one step. The 4 GiB #321 budgeted, unmeasured, put OGS-00011's band at
#: 23.3 GiB against the 15.6 GiB its worst band took, and ran 6 of 12 workers.
_BAND_FIXED_BYTES = 256 * 1024**2
_BAND_BYTES_PER_CELL = 28


#: What one crossover a band writes holds beside the band's own cells, at the write's peak
#: (#594, the #593 review): its index among the band's cells, its row, column and `n` grid
#: column, its observation gathered, the sorts and copies of each gather, and its side-table
#: entries. Fitted over OGS-00011's bands, from 1.4 M to 18.9 M crossovers each, at 56
#: bytes (#599; a noisy fit, r = 0.59, a band's retained heap varying beside it), and set
#: at 96, 71% above it and twice the 48 its indices and observations alone take.
_CROSSOVER_BYTES = 96

#: What the parent holds of one band's crossovers until it takes the band: an entry in each
#: of the three side tables at most, an `int64` index and a `float32` value.
_CROSSOVER_RESULT_BYTES = 36


def _band_bytes(n_analyses: int, band_rows: int, crossovers: int = 0) -> int:
    """Bytes one band's worker holds, beside the fork's floor, writing ``crossovers``."""
    return (_BAND_FIXED_BYTES + _BAND_BYTES_PER_CELL * n_analyses * band_rows
            + _CROSSOVER_BYTES * crossovers)


#: What the parent holds of one band's outcome until it takes it: four `int64`
#: counts a band per Analysis (off-panel missing, SE out of range, imputed out of
#: range, imputed), and the band's table entries (`EXCEPTION_CELLS_PER_RESULT_BYTE`).
_BAND_RESULT_BYTES_PER_ANALYSIS = 32


def _band_result_bytes(n_analyses: int, band_rows: int, crossovers: int = 0) -> int:
    """Bytes the parent holds of one band's outcome, ``crossovers`` written in it."""
    return (
        _BAND_RESULT_BYTES_PER_ANALYSIS * n_analyses
        + n_analyses * band_rows // EXCEPTION_CELLS_PER_RESULT_BYTE
        + _CROSSOVER_RESULT_BYTES * crossovers
    )


def _band_workers(
    requested: int, n_analyses: int, band_rows: int, n_bands: int, busiest: int,
) -> int:
    """The band write's pool (`pool_workers`): each worker's unit is a band, sized as the
    busiest band, with the ``busiest`` crossovers any one band holds (#594), and the parent
    holds as many of their outcomes as `ordered_map` keeps. A band's worker keeps the
    memory it frees (`KEPT_FREE_BYTES`, `ordered_map`'s ``keep_freed``), which its unit
    counts."""
    held = f", the busiest holding {busiest:,} crossovers" if busiest else ""
    return pool_workers(
        requested,
        _band_bytes(n_analyses, band_rows, busiest) + KEPT_FREE_BYTES,
        what=BAND_PHASE,
        unit=f"{band_rows:,}-row band of {n_analyses:,} Analyses{held}",
        units=n_bands,
        result_bytes=_band_result_bytes(n_analyses, band_rows, busiest),
    )


def _busiest_band(plan: _BandPlan, n_bands: int) -> int:
    """The most crossovers any band of ``plan`` writes, from their placement alone."""
    if plan.crossovers is None or not len(plan.crossovers):
        return 0
    return int(plan.crossovers.per_band(plan.band_rows, n_bands).max())


def _busiest_unit(plan: _BandPlan, n_bands: int, parts: tuple[_Part, ...] | None = None) -> int:
    """The most crossovers any unit of the write holds: a band's, or a part's of one."""
    parts = plan.parts if parts is None else parts
    if not parts:
        return _busiest_band(plan, n_bands)
    if plan.crossovers is None or not len(plan.crossovers):
        return 0
    return max(int(plan.crossovers.per_band(plan.band_rows, n_bands, part.columns).max())
               for part in parts)


#: Column shards a part takes in place of `_column_parts`' choice (tests set one); None
#: chooses by what a part costs.
_PART_SHARDS: int | None = None


def _column_parts(
    plan: _BandPlan, requested: int, n_bands: int, pending: int,
) -> tuple[_Part, ...]:
    """Each band's parts, whole column shards of every plane the bands write (#599 review
    round 2): a band is one unit of the write's pool, or, where a band is more than the
    memory budget lets ``requested`` workers hold at once, several, each as many column
    shards as keep every worker the budget allows busy (`_shards_a_part`). None, a band
    written whole, where one is enough. Parts never change what is written: the release is
    the same, cell for cell, however a band is cut (the parent takes a band's parts
    together, `_take_parts`)."""
    shard = int(np.lcm.reduce([_column_shard(plan.root[name]) for name in _band_planes(plan)]))
    n_shards = -(-plan.n_analyses // shard)
    grid = _ordered_grid_columns(plan)
    if n_shards <= 1 or grid is None:
        return ()
    k = _PART_SHARDS if _PART_SHARDS is not None else _shards_a_part(
        plan, requested, n_bands, pending, shard, n_shards)
    if k >= n_shards:
        return ()
    return tuple(
        _Part(c0, c1, int(np.searchsorted(grid, c0)), int(np.searchsorted(grid, c1)))
        for c0, c1 in _column_spans(plan.n_analyses, k * shard)
    )


def _ordered_grid_columns(plan: _BandPlan) -> np.ndarray | None:
    """The Analysis column of each `n` grid column, ascending, so a part's Analyses hold
    contiguous grid columns; none where the grid is out of order (a band is then written
    whole). Empty where the source keeps no N."""
    if plan.sample_sizes is None:
        return np.zeros(0, dtype=np.int64)
    grid = _grid_columns(plan)
    return None if np.any(np.diff(grid) <= 0) else grid


def _column_spans(n_analyses: int, width: int) -> list[tuple[int, int]]:
    """``[c0, c1)`` spans of ``width`` columns across ``n_analyses``, the last the rest."""
    edges = [*range(0, n_analyses, width), n_analyses]
    return list(zip(edges[:-1], edges[1:], strict=True))


def _column_shard(array: Any) -> int:
    shards = getattr(array, "shards", None) or array.chunks
    return int(shards[1])


def _shards_a_part(
    plan: _BandPlan, requested: int, n_bands: int, pending: int, shard: int, n_shards: int,
) -> int:
    """The most column shards a part may take for the budget to hold as many workers as
    the write has units and ``requested`` allows, each holding its part's cells, the most
    crossovers any one holds and the memory it keeps (`_band_workers`' unit): the widest
    such part, so fewest units; one shard where none is."""
    if requested <= 1:
        return n_shards
    budget = memory_budget_bytes(available_memory_bytes())
    if budget is None:
        return n_shards
    room = budget - resident_bytes()
    for k in range(n_shards, 0, -1):
        parts = tuple(_Part(c0, c1, 0, 0) for c0, c1 in _column_spans(plan.n_analyses, k * shard))
        width = min(k * shard, plan.n_analyses)
        busiest = _busiest_unit(plan, n_bands, parts)
        per_worker = (
            worker_bytes(_band_bytes(width, plan.band_rows, busiest) + KEPT_FREE_BYTES)
            + RESULTS_HELD_PER_WORKER * _band_result_bytes(width, plan.band_rows, busiest)
        )
        if room // per_worker >= min(requested, pending * len(parts)):
            return k
    return 1


def _take_parts(plan: _BandPlan, written: Iterable[_BandOutcome]) -> Iterator[_BandOutcome]:
    """Each band's outcome from its parts', which arrive together in order: its counts
    summed, its side-table runs laid in flat order (`_merged_tables`), and, once every part
    is on disk, its rows of the `n` grid written whole and the band recorded (#594), so a
    recorded band is a band on disk, as a band written whole is."""
    fresh = iter(written)
    while True:
        first = next(fresh, None)
        if first is None:
            return
        parts = [first, *(next(fresh) for _ in plan.parts[1:])]
        if any(outcome.band != first.band for outcome in parts):
            raise RuntimeError(f"a part of band {first.band} arrived with another band's")
        outcome = _merged_outcome(parts)
        r0, r1 = plan.rows(outcome.band)
        planes = list(_band_planes(plan))
        if plan.sample_sizes is not None:
            _write_band_sizes(plan, outcome.band, r0, r1)
            planes.append(N_GRID_ARRAY)
        if plan.recording is not None:
            plan.recording.record(plan, outcome, planes, r0, r1)
        yield outcome


def _write_band_sizes(plan: _BandPlan, band: int, r0: int, r1: int) -> None:
    """The band's rows of the `n` grid, from its parts' (`_hold_part_sizes`), written once."""
    assert plan.sample_sizes is not None
    sizes = np.full((r1 - r0, int(plan.sample_sizes.shape[1])), N_MISSING, dtype=np.uint32)
    held = []
    for part in plan.parts:
        if part.j1 > part.j0:
            path = _part_sizes_path(plan, band, part)
            sizes[:, part.j0 : part.j1] = np.load(path)
            held.append(path)
    plan.root[N_GRID_ARRAY][r0:r1] = sizes
    for path in held:
        path.unlink()


def _merged_outcome(parts: list[_BandOutcome]) -> _BandOutcome:
    """One band's outcome from its parts': each count per Analysis, a part's zero beyond
    its columns, summed."""
    def summed(name: str) -> np.ndarray:
        total: np.ndarray = np.sum([getattr(part, name) for part in parts], axis=0)
        return total

    return _BandOutcome(
        parts[0].band, summed("n_missing_off_panel"), summed("se_out_of_range"),
        summed("imputed_out_of_range"), sum(part.n_imputed for part in parts),
        summed("imputed_by_analysis"),
        sum(part.n_missing_imputation_failed for part in parts),
        _merged_tables([part.tables for part in parts]),
        np.concatenate([part.dropped for part in parts]),
        sum(part.n_conflicted_cells for part in parts), _merged_se_counts(parts),
        _merged_skips(parts), _merged_overwritten(parts),
    )


def _merged_se_counts(parts: list[_BandOutcome]) -> SeExceptionCounts | None:
    """The band's SE exception counts, its parts' merged."""
    held = [part.se_counts for part in parts if part.se_counts is not None]
    if not held:
        return None
    merged = SeExceptionCounts.zeros(len(parts[0].imputed_by_analysis))
    for counts in held:
        merged.merge(counts)
    return merged


def _merged_skips(parts: list[_BandOutcome]) -> _BandSkips | None:
    """The band's skips below the floor, its parts' summed."""
    held = [part.skips for part in parts if part.skips is not None]
    if not held:
        return None
    return _BandSkips(np.sum([skips.attempts for skips in held], axis=0),
                      np.sum([skips.cells for skips in held], axis=0))


def _merged_overwritten(parts: list[_BandOutcome]) -> Overwritten | None:
    """What the band's crossovers replaced, its parts' added."""
    held = [part.overwritten for part in parts if part.overwritten is not None]
    if not held:
        return None
    total = held[0]
    for overwritten in held[1:]:
        total = total.plus(overwritten)
    return total


def _merged_tables(runs: list[SideTables]) -> SideTables:
    """A band's side tables from its parts': each part's entries a run of flat positions
    ascending within it, interleaved row by row with the others', so laid in flat order --
    the order the band written whole holds them in -- which `SparseExactTable` checks."""
    def merged(table_type: Any, tables: list[Any]) -> Any:
        index = np.concatenate([table.index for table in tables])
        order = np.argsort(index, kind="stable")
        value = np.concatenate([table.value for table in tables])
        return table_type(index=index[order], value=value[order])

    return SideTables(
        merged(ZOverflowTable, [run.z_overflow for run in runs]),
        merged(EafExceptionTable, [run.eaf_exceptions for run in runs]),
        merged(SeExceptionTable, [run.se_exceptions for run in runs]),
    )


def _band_source_rows(
    out_to_src: np.ndarray, r0: int, r1: int
) -> tuple[np.ndarray, np.ndarray]:
    """Rows of band ``[r0:r1)`` that carry a source cell, and the source rows
    they map to."""
    valid = np.where(out_to_src[r0:r1] >= 0)[0]
    return valid, out_to_src[r0:r1][valid]


@dataclass(frozen=True)
class _Part:
    """The columns ``[c0, c1)`` of a band, whole column shards of every plane the bands
    write, and the columns ``[j0, j1)`` of the completed `n` grid that hold their Analyses'
    N (ADR 0117), which are contiguous since the grid keeps its Analyses in order."""

    c0: int
    c1: int
    j0: int
    j1: int

    @property
    def width(self) -> int:
        return self.c1 - self.c0

    @property
    def columns(self) -> tuple[int, int]:
        return self.c0, self.c1


@dataclass(frozen=True)
class _BandPlan:
    """What every band of the write reads: opened by the parent before the
    write pool forks, and inherited by its workers rather than pickled
    (`ordered_map`'s ``shared``)."""

    root: Any
    source: DenseGridReader
    out_to_src: np.ndarray
    on_panel: np.ndarray
    fill_shard_dir: Path
    codec: AssociationCodec
    impute_mask: np.ndarray | None
    band_rows: int
    n_variants: int
    n_analyses: int
    #: Whether the source's frequencies are carried into the `eaf` plane.
    carries_eaf: bool
    #: The source's exact SEs (`se_exact`), which an Increment of a release whose
    #: `se` is `int8_residual` carries (ADR 0112 §3), or None: its observed cells
    #: are seeded from them, and every SE the band keeps is written exact beside
    #: the plan's plane.
    exact: zarr.Array | None = None
    #: The mask plane the band writes (`completed_mask_plane`): `r2_pred` score codes
    #: (0.4.0) or the 0.3.x `imputed` flags.
    mask: str = "imputed"
    #: A 0.4.0 completion's skips below the floor, judged again per cell (#565).
    skips: FloorSkips | None = None
    #: The source's `n` grid (`encoding.n_grid`, ADR 0117), whose codes each band carries
    #: onto the completed axis at the cells it keeps observed (#587); None where it keeps none.
    sample_sizes: zarr.Array | None = None
    #: A Hybrid's crossovers, each written over its band's cell before the band is (#593).
    crossovers: CrossoverCells | None = None
    #: Where each band is recorded once written, under a finalisation record (#594).
    recording: _BandRecording | None = None
    #: Each band's parts, whole column shards each, a unit of the write's pool apiece
    #: (`_column_parts`, #599 review round 2); none where a band is written whole.
    parts: tuple[_Part, ...] = ()

    @property
    def whole(self) -> _Part:
        """A band's every column: the part a band written whole is."""
        n_cols = 0 if self.sample_sizes is None else int(self.sample_sizes.shape[1])
        return _Part(0, self.n_analyses, 0, n_cols)

    @property
    def scored(self) -> bool:
        """Whether the imputed cells are stored as `r2_pred` score codes."""
        return self.mask == R2_PRED

    def rows(self, band: int) -> tuple[int, int]:
        r0 = band * self.band_rows
        return r0, min(r0 + self.band_rows, self.n_variants)

    def steps(self, n_rows: int) -> Iterator[tuple[int, int]]:
        """``[0, n_rows)`` a step at a time."""
        step = step_rows(self.n_analyses)
        for s0 in range(0, n_rows, step):
            yield s0, min(s0 + step, n_rows)


@dataclass(frozen=True)
class _BandOutcome:
    """What one band's write counted, and the side-table entries it owes."""

    band: int
    n_missing_off_panel: np.ndarray
    se_out_of_range: np.ndarray
    imputed_out_of_range: np.ndarray
    n_imputed: int
    #: Per Analysis, the cells the band's imputed mask holds once its conflicted
    #: cells are cleared: what `analyses.tsv` declares (#362), which the
    #: `completion_quality` rows' sum is not where two blocks fill one cell.
    imputed_by_analysis: np.ndarray
    n_missing_imputation_failed: int
    tables: SideTables
    #: The fill records at the cells two fills disagree on, none of them kept
    #: (D5), for the parent to log (D8), and how many cells they are at.
    dropped: np.ndarray
    n_conflicted_cells: int
    #: The band's SEs held as exact exceptions per Analysis, None unless residual.
    se_counts: SeExceptionCounts | None
    #: Per Analysis, its blocks' skips below the floor in this band, as attempts and as
    #: cells (`_band_skips`); None for a 0.3 completion.
    skips: _BandSkips | None = None
    #: What the band's crossovers replaced (`_write_crossovers`); None without crossovers.
    overwritten: Overwritten | None = None


class FloorSkips(NamedTuple):
    """What a 0.4.0 Dense completion judges its cells' skips below the floor by (#565): each
    row's owning blocks' judged panel MAF, and each Analysis's floor (NaN where it has none
    or is not completed). A cell the source left missing is skipped when some owning block
    judged it below its Analysis's floor (`_band_skips`)."""

    owned: OwnedRowFrequencies
    floors: np.ndarray

    def skipped(self, rows: np.ndarray, analyses: np.ndarray) -> np.ndarray:
        """Whether each target cell ``(rows[k], analyses[k])`` was skipped below the floor."""
        return self.owned.skipped(rows, self.floors[analyses])


class _BandSkips(NamedTuple):
    """One band's skips below the floor per Analysis: as its blocks' rows count them, one
    per owning block (``attempts``), and as the release holds them, one per cell
    (``cells``)."""

    attempts: np.ndarray
    cells: np.ndarray


def _band_skips(
    skips: FloorSkips, z: np.ndarray, imputed: np.ndarray, r0: int, r1: int, c0: int = 0,
) -> _BandSkips:
    """Each cell its blocks skipped below its Analysis's observed MAF floor (#565): a target
    (a cell the source left missing, so now missing or imputed) some owning block judged
    rarer in the panel than the floor, as `completion.block` judged it. Skipped, it is left
    missing; one another block filled is a CPRA its blocks give conflicting frequencies,
    which is refused. ``z`` and ``imputed`` are the columns from ``c0`` (a part's, #599);
    the counts are per Analysis of the whole grid."""
    width = z.shape[1]
    floors = skips.floors[c0 : c0 + width]
    attempts = np.zeros(len(skips.floors), dtype=np.int64)
    cells = np.zeros(len(skips.floors), dtype=np.int64)
    highest = np.nanmax(floors) if np.isfinite(floors).any() else -np.inf
    owned = skips.owned
    with np.errstate(invalid="ignore"):
        rare = owned.lowest(r0, r1) < highest
    local = np.flatnonzero(rare)
    step = step_rows(width)
    for s0 in range(0, len(local), step):
        at = local[s0 : s0 + step]
        owners = owned.rare_owners(r0 + at, floors)
        target = np.isnan(z[at, :]) | (imputed[at, :] != 0)
        skipped = (owners > 0) & target
        filled = skipped & (imputed[at, :] != 0)
        if filled.any():
            row, analysis = (int(i[0]) for i in np.nonzero(filled))
            raise RuntimeError(_filled_below_floor(
                owned, r0 + int(at[row]), c0 + analysis, owners[row, analysis]))
        attempts[c0 : c0 + width] += (owners * target).sum(axis=0)
        cells[c0 : c0 + width] += skipped.sum(axis=0)
    return _BandSkips(attempts, cells)


def _filled_below_floor(
    owned: OwnedRowFrequencies, row: int, analysis: int, rare_owners: int
) -> str:
    """Why a cell some owning block skipped below the floor holds a fill: another owner,
    judging it at another frequency, filled it; or, where every owner skipped it, a fill
    the kernel's gate did not stop."""
    judged = owned.judged(row)
    cause = (
        "one LD block filled it and another skipped it: its blocks give it conflicting "
        f"panel MAF {judged!r}"
        if rare_owners < len(judged) else
        f"every block that owns it judged it below the floor (panel MAF {judged[0]!r}), so "
        "the fill is one the floor's gate did not stop"
    )
    return (
        f"complete-dense: axis row {row:,} holds a fill for Analysis {analysis} below its "
        f"observed MAF floor: {cause}"
    )


def _complete_unit(plan: _BandPlan, unit: int) -> _BandOutcome:
    """One unit of the write's pool: a band, or with ``plan.parts`` one part of a band
    (``unit`` is ``band * len(parts) + part``). Its reads are a banded pass's
    (`banded_reads`): a part's chunks lie between other parts' in their shards, and zarr's
    default reads those too, coalescing across the gap (#599 review round 4: 35.7 MB of a
    part's EAF where its own chunks are 20.0 MB)."""
    with banded_reads():
        if not plan.parts:
            return _complete_band(plan, unit)
        band, part = divmod(unit, len(plan.parts))
        return _complete_band(plan, band, plan.parts[part])


def _failed_and_skipped(
    plan: _BandPlan, cells: CellValues, r0: int, r1: int, c0: int,
) -> tuple[int, _BandSkips | None]:
    """The band's (or part's, its columns from ``c0``) failed imputations, and its skips
    below the floor where the plan counts them: a skipped target is no failed
    imputation (#565)."""
    assert cells.imputed is not None
    n_failed = _count_band_imputation_failed(cells.z, plan.on_panel, r0, r1)
    if plan.skips is None:
        return n_failed, None
    skips = _band_skips(plan.skips, cells.z, cells.imputed, r0, r1, c0)
    return n_failed - int(skips.cells.sum()), skips


def _complete_band(plan: _BandPlan, band: int, part: _Part | None = None) -> _BandOutcome:
    """Read, fill, count, encode and write one row band, or one ``part`` of it (its column
    shards, #599 review round 2); runs in a pool worker. A band written whole is recorded
    here; a part's band is recorded by the parent once its every part is written, and the
    parent writes its rows of the narrow `n` grid, which no part's columns cover whole
    (`_take_parts`).

    The source's cells are judged as they are read, before any fill, and every
    completed cell is judged whole (`storable`) before any plane holds it. Each count is
    per Analysis of the whole grid, a part's zero outside its own columns.
    """
    r0, r1 = plan.rows(band)
    split = part is not None
    part = plan.whole if part is None else part
    c0, c1 = part.columns
    cells = _seed_band(plan, r0, r1, part)
    n_missing_off_panel = np.zeros(plan.n_analyses, dtype=np.int64)
    _count_band_off_panel_missing(n_missing_off_panel[c0:c1], cells.z, plan.on_panel, r0, r1)
    assert cells.imputed is not None
    r2_band = np.full(cells.z.shape, R2_NONE, dtype=np.uint8) if plan.scored else None
    imputed_by_analysis = np.zeros(plan.n_analyses, dtype=np.int64)
    imputed_by_analysis[c0:c1], dropped, n_conflicted = _apply_fill_shard_records(
        cells.z, cells.se, cells.imputed, _fill_paths(plan, band, part), r0,
        impute_mask=plan.impute_mask, r2_band=r2_band, columns=part.columns if split else None,
    )
    n_failed, skips = _failed_and_skipped(plan, cells, r0, r1, c0)
    sizes = _seed_sample_sizes(plan, r0, r1, part)
    codes, tables, left_out, left_out_off_panel, se_counts = _encode_band(
        plan, cells, r0, r2_band, sizes, part
    )
    # An off-panel cell the encode leaves out is a cell the release holds no value at.
    n_missing_off_panel += left_out_off_panel
    # Every count above is of the band as completion made it; the crossovers then replace
    # their cells in memory, and the band is written once (#593).
    tables, overwritten = _write_crossovers(plan, cells.z, codes, tables, r0, r1, part)
    del cells
    planes = _write_unit(plan, codes, band, part if split else None)
    del codes
    outcome = _BandOutcome(
        band, n_missing_off_panel, *left_out, int(imputed_by_analysis.sum()), imputed_by_analysis,
        n_failed, tables, dropped, n_conflicted, se_counts, skips, overwritten,
    )
    if plan.recording is not None and not split:
        plan.recording.record(plan, outcome, planes, r0, r1)
    return outcome


def _seed_band(plan: _BandPlan, r0: int, r1: int, part: _Part) -> CellValues:
    """The band's source cells in ``part``'s columns, missing on every row no source cell
    maps to, and an imputed mask with nothing imputed yet."""
    shape = (r1 - r0, part.width)
    z = np.full(shape, np.nan, dtype=np.float32)
    se = np.full(shape, np.nan, dtype=np.float32)
    eaf = np.full(shape, np.nan, dtype=np.float32) if plan.carries_eaf else None
    valid, rows = _band_source_rows(plan.out_to_src, r0, r1)
    columns = None if part.width == plan.n_analyses else part.columns
    for s0, s1 in plan.steps(len(valid)):
        _seed_paired_bands(z, se, eaf, plan.source, valid[s0:s1], rows[s0:s1], columns)
        if plan.exact is not None and s1 > s0:
            se[valid[s0:s1], :] = _exact_rows(plan.exact, rows[s0:s1], se[valid[s0:s1], :],
                                              part.columns)
    return CellValues(z, se, eaf, imputed=np.zeros(shape, dtype=np.uint8))


def _seed_sample_sizes(plan: _BandPlan, r0: int, r1: int, part: _Part) -> np.ndarray | None:
    """The band's rows of the completed `n` grid in ``part``'s columns of it: the source's
    codes at every row a source row maps to, the missing code elsewhere (an imputed cell
    holds no N, §15.1); None where the source keeps no N. `_encode_band` clears a cell the
    band does not keep observed."""
    if plan.sample_sizes is None:
        return None
    sizes = np.full((r1 - r0, part.j1 - part.j0), N_MISSING, dtype=np.uint32)
    valid, rows = _band_source_rows(plan.out_to_src, r0, r1)
    if len(valid) and part.j1 > part.j0:
        sizes[valid, :] = np.asarray(
            plan.sample_sizes.get_orthogonal_selection((rows, slice(part.j0, part.j1))),
            dtype=np.uint32,
        )
    return sizes


def _exact_rows(
    exact: zarr.Array, rows: np.ndarray, decoded: np.ndarray,
    columns: tuple[int, int] | None = None,
) -> np.ndarray:
    """Source rows `rows` of `se_exact` (its ``columns``, ``[c0, c1)``, where given),
    refused where they disagree with the decoded `se` on which cells hold an SE: seeded in
    its place, an exact NaN would replace a held SE with nothing (ADR 0112 §3, #522)."""
    held = np.asarray(exact.get_orthogonal_selection(
        (rows, slice(None) if columns is None else slice(*columns))), dtype=np.float32)
    if not np.array_equal(np.isnan(held), np.isnan(decoded)):
        raise ValueError(
            f"complete-dense: the source's {SE_EXACT} does not hold an SE exactly where se "
            f"does, in source rows {int(rows[0]):,} to {int(rows[-1]):,}")
    return held


def _seed_paired_bands(
    zb: np.ndarray,
    sb: np.ndarray,
    eb: np.ndarray | None,
    source: DenseGridReader,
    valid: np.ndarray,
    rows: np.ndarray,
    columns: tuple[int, int] | None = None,
) -> None:
    """Seed band rows ``valid`` with source rows ``rows``: z, SE, and -- where
    the release carries them -- the frequencies, refusing a source cell the
    presence rule calls invalid (`InvalidAssociations`, ADR 0070). With ``columns``,
    ``[c0, c1)``, those Analyses alone, read as a cross of the rows and them: a band's
    part reads its own column chunks, never another part's (#599 review round 2).

    A fill lands where z is missing, so a half-missing source cell (spec §15)
    would come out with an imputed z beside an observed SE, or with its SE
    replaced by an imputed one. A missing marker other than the canonical NaN
    would be read as missing and, where nothing fills the cell, written into
    the completed planes as itself.

    One read: the frequencies are the ones the reader decoded the SE against,
    so the source's `eaf` plane is read once, not again for the `eaf` plane.
    """
    if not len(valid):
        return
    if columns is None:
        cells = source.inspect(
            Cells.variants(rows), expect_spaces=source.spaces
        ).associations(_SOURCE)
        zb[valid, :] = _by_row(cells.z, source.n_analyses)
        sb[valid, :] = _by_row(cells.se, source.n_analyses)
        if eb is not None:
            eb[valid, :] = _by_row(cells.eaf, source.n_analyses)
        return
    width = columns[1] - columns[0]
    cells = source.inspect(  # Analysis-major, as a cross emits it
        Cells.cross(rows, np.arange(*columns, dtype=np.int64)), expect_spaces=source.spaces
    ).associations(_SOURCE)
    zb[valid, :] = np.asarray(cells.z).reshape(width, len(rows)).T
    sb[valid, :] = np.asarray(cells.se).reshape(width, len(rows)).T
    if eb is not None:
        eb[valid, :] = np.asarray(cells.eaf).reshape(width, len(rows)).T


def _count_band_off_panel_missing(
    n_missing_off_panel: np.ndarray,
    band: np.ndarray,
    on_panel: np.ndarray,
    r0: int,
    r1: int,
) -> None:
    """Add this band's still-missing off-panel cells to the per-Analysis count.

    Off-panel rows are never fill targets, so counting their NaN cells before
    the fills are applied and after would give the same answer; counting them
    here keeps the fills and the two missingness accounts in the same pass.
    """
    step = step_rows(band.shape[1])
    for s0 in range(0, r1 - r0, step):
        off_local = s0 + np.flatnonzero(on_panel[r0 + s0 : min(r0 + s0 + step, r1)] == 0)
        if len(off_local):
            n_missing_off_panel += np.isnan(band[off_local, :]).sum(axis=0).astype(np.int64)


def _count_band_imputation_failed(
    band: np.ndarray, on_panel: np.ndarray, r0: int, r1: int
) -> int:
    """On-panel cells still missing once this band's fills were applied."""
    step = step_rows(band.shape[1])
    failed = 0
    for s0 in range(0, r1 - r0, step):
        on_local = s0 + np.flatnonzero(on_panel[r0 + s0 : min(r0 + s0 + step, r1)] == 1)
        if len(on_local):
            failed += int(np.isnan(band[on_local, :]).sum())
    return failed


_NO_FILLS = np.empty(0, dtype=FILL_RECORD_DTYPE)


def _apply_fill_shard_records(
    zb: np.ndarray,
    sb: np.ndarray,
    imputed_band: np.ndarray,
    shard_path: Path | Sequence[Path],
    r0: int,
    *,
    impute_mask: np.ndarray | None = None,
    r2_band: np.ndarray | None = None,
    columns: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Stream one band's fill-shard records into its NaN-seeded z and SE bands: with
    ``columns``, ``[c0, c1)``, a part's, the records of its Analyses alone, the bands its
    columns.

    A 0.4.0 band gives ``r2_band``, which each fill's score code lands in beside its cell. A
    fill with no usable code is refused (`FillScores.judged`): a cell stored with code 255
    would read as observed, and a code 0 is a fill the kernel drops (ADR 0116).

    A record lands only in a cell the source left missing -- it never
    overwrites an observed value -- and fills z and SE together and marks the
    cell imputed. Returns per Analysis the cells filled, the records at cells two
    fills disagree on, and how many cells those are.

    A cell two records fill is resolved by Association Admission's duplicate
    rule (D5): fills that agree on z, SE and r2_pred code are one, and fills that disagree
    are all dropped, leaving the cell missing; the caller logs each (D8). The
    block that starts at a shared endpoint alone fills it (`shared_endpoints`),
    so two fills reach a cell only where two blocks overlap elsewhere.

    It enforces the ancestry-match filter: a nonmatching Analysis reaching the
    write means the filter applied at checkpoint resolution and the one applied
    here disagree -- the disagreement that let ``completion_quality`` count
    cells the release did not hold -- so it is said, not silently re-filtered.
    """
    filled = np.zeros(imputed_band.shape[1], dtype=np.int64)
    c0 = 0 if columns is None else columns[0]
    for path, records in _fill_records(shard_path, columns):
        lr = records["row"] - r0
        ai = records["ai"]
        if impute_mask is not None and len(ai) and not impute_mask[ai].all():
            raise ValueError(
                "fill shard contains analyses excluded by the ancestry-match filter "
                f"(first {int(ai[~impute_mask[ai]][0])}); the filter applied at "
                "checkpoint resolution and the one applied here disagree"
            )
        apply_fill_batch(
            zb, sb, imputed_band, lr, ai - c0, records["z"], records["se"], filled,
            scores=None if r2_band is None else FillScores.judged(
                r2_band, records, f"complete-dense: {path.name}"
            ),
        )
    if imputed_band.max(initial=0) < CONFLICTED:
        return filled, _NO_FILLS, 0
    conflicted = imputed_band == CONFLICTED
    dropped = _conflicting_fill_records(shard_path, conflicted, r0, columns)
    clear_conflicted(zb, sb, imputed_band, conflicted)
    return filled, dropped, int(conflicted.sum())


def _fill_columns(root: Any) -> int:
    """The Analyses a fill shard holds of a band (`by_row_band_and_column`): the `z`
    plane's column shard, which the merge creates (`_dense_shard_rows`, ``axis=1``) and
    nothing changes after, so the merge and every band, a resumed run's included, route a
    fill alike."""
    return _column_shard(root["z"])


def _fill_paths(plan: _BandPlan, band: int, part: _Part) -> list[Path]:
    """The fill shards of ``part``'s columns of ``band``, in column order."""
    width = _fill_columns(plan.root)
    return [
        fill_shard_path(plan.fill_shard_dir,
                        band_column_shard(band, shard, plan.n_analyses, width))
        for shard in range(part.c0 // width, -(-part.c1 // width))
    ]


def _fill_records(
    shard_paths: Path | Sequence[Path], columns: tuple[int, int] | None,
) -> Iterator[tuple[Path, np.ndarray]]:
    """Each shard's fill records a batch at a time, the shards in turn: with ``columns``,
    ``[c0, c1)``, those of its Analyses alone."""
    for path in [shard_paths] if isinstance(shard_paths, Path) else shard_paths:
        for records in iter_fill_records(path):
            if columns is None:
                yield path, records
            else:
                yield path, records[
                    (records["ai"] >= columns[0]) & (records["ai"] < columns[1])]


def _conflicting_fill_records(
    shard_path: Path | Sequence[Path], conflicted: np.ndarray, r0: int,
    columns: tuple[int, int] | None = None,
) -> np.ndarray:
    """Every fill record at a conflicted cell (of ``columns`` alone, where given), in the
    shards' order."""
    c0 = 0 if columns is None else columns[0]
    parts = [
        records[conflicted[records["row"] - r0, records["ai"] - c0]]
        for _, records in _fill_records(shard_path, columns)
    ]
    return np.concatenate(parts) if parts else _NO_FILLS


def _log_conflicting_fills(
    dropped: np.ndarray, n_cells: int, name_row: Callable[[int], str]
) -> None:
    """Log every fill record at a conflicted cell, one line each (D8).

    A completion writes no Admission Record (ADR 0072), so its log is where
    the fills it drops are named, all of them.
    """
    n_rows = log_dropped("fill", (
        (analysis, name_row(row), z, se)
        for row, analysis, z, se in zip(
            dropped["row"].tolist(), dropped["ai"].tolist(),
            dropped["z"].tolist(), dropped["se"].tolist(), strict=True,
        )
    ))
    log.warning(
        "complete-dense: %d fill(s) at %d cell(s) disagree, so none is kept "
        "(duplicate_conflicting)",
        n_rows, n_cells,
    )


def _band_planes(plan: _BandPlan) -> tuple[str, ...]:
    planes = ("z", "se", plan.mask, "eaf") if plan.carries_eaf else ("z", "se", plan.mask)
    return (*planes, SE_EXACT) if plan.exact is not None else planes


def _encode_band(
    plan: _BandPlan, cells: CellValues, r0: int, r2_band: np.ndarray | None = None,
    sizes: np.ndarray | None = None, part: _Part | None = None,
) -> tuple[
    dict[str, np.ndarray],
    SideTables,
    tuple[np.ndarray, np.ndarray],
    np.ndarray,
    SeExceptionCounts | None,
]:
    """Judge and encode the band a step at a time: each plane's codes, the
    band's side-table entries, per Analysis the cells it left out for an SE
    above `float16`'s range and how many of those were flagged imputed, and how
    many of those cells sit on off-panel rows; and, under a residual SE plane, the
    SEs held as exact exceptions per Analysis.

    Each step is placed at its own rows, so a cell's code and its side-table
    entry are the ones a whole-band encode gives it. ``sizes``, the band's `n` grid
    seeded from the source (`_seed_sample_sizes`), keeps its N only at the cells the
    band stores as observed, and is the `n` plane's codes. A ``part``'s cells are its
    columns, placed at their own flat positions; its counts are per Analysis of the grid.
    """
    part = plan.whole if part is None else part
    c0, c1 = part.columns
    n_rows = len(cells.z)
    dtypes = {name: plan.root[name].dtype for name in _band_planes(plan)}
    codes = {name: np.empty((n_rows, part.width), dtype=dt) for name, dt in dtypes.items()}
    columns = None if sizes is None else _grid_columns(plan)[part.j0 : part.j1] - c0
    z_overflow, eaf_exceptions, se_exceptions = (
        ZOverflowBuilder(), EafExceptionBuilder(), SeExceptionBuilder()
    )
    se_out_of_range = np.zeros(plan.n_analyses, dtype=np.int64)
    imputed_out_of_range = np.zeros(plan.n_analyses, dtype=np.int64)
    off_panel_left_out = np.zeros(plan.n_analyses, dtype=np.int64)
    se_counts = SeExceptionCounts.zeros(plan.n_analyses) if plan.codec.plan.se.is_residual else None
    for s0, s1 in plan.steps(n_rows):
        step = CellValues(
            cells.z[s0:s1],
            cells.se[s0:s1],
            None if cells.eaf is None else cells.eaf[s0:s1],
            imputed=None if cells.imputed is None else cells.imputed[s0:s1],
        )
        encoded = plan.codec.encode(
            step,
            _part_placement(r0 + s0, r0 + s1, part, plan.n_analyses),
            where=f"complete-dense, rows {r0 + s0:,} to {r0 + s1:,}",
            # Every cell not flagged imputed was decoded from the source Store,
            # so its EAF and SE must decode to themselves (#301, #390).
            carried=None if step.imputed is None else np.asarray(step.imputed) == 0,
        )
        # Counted per Analysis of the grid, by each cell's own Analysis (`Placement`).
        se_out_of_range += encoded.storable.se_out_of_range
        imputed_out_of_range += encoded.storable.imputed_out_of_range
        off = plan.on_panel[r0 + s0 : r0 + s1] == 0
        off_panel_left_out[c0:c1] += (~encoded.storable.stored[off]).sum(axis=0, dtype=np.int64)
        if se_counts is not None:
            assert encoded.imputed is not None
            se_counts.add(
                encoded.se, np.broadcast_to(np.arange(c0, c1), encoded.se.shape),
                encoded.imputed,
            )
        held = {"z": encoded.z, "se": encoded.se, "eaf": encoded.eaf}
        if r2_band is None:
            held[plan.mask] = encoded.imputed
        else:
            # A cell the encode left out is not imputed (its flag is 0), so it holds no score.
            assert encoded.imputed is not None
            held[plan.mask] = np.where(
                encoded.imputed != 0, r2_band[s0:s1], R2_NONE
            ).astype(np.uint8)
        if plan.exact is not None:
            held[SE_EXACT] = np.where(encoded.storable.stored, step.se, np.nan)
        if sizes is not None and columns is not None:
            assert encoded.imputed is not None
            observed = encoded.storable.stored & (np.asarray(encoded.imputed) == 0)
            sizes[s0:s1][~observed[:, columns]] = N_MISSING
        for name in codes:
            codes[name][s0:s1] = held[name]
        for builder, table in (
            (z_overflow, encoded.tables.z_overflow),
            (eaf_exceptions, encoded.tables.eaf_exceptions),
            (se_exceptions, encoded.tables.se_exceptions),
        ):
            builder.add(table.index, table.value)
    tables = SideTables(z_overflow.table(), eaf_exceptions.table(), se_exceptions.table())
    if sizes is not None:
        codes[N_GRID_ARRAY] = sizes
    return codes, tables, (se_out_of_range, imputed_out_of_range), off_panel_left_out, se_counts


def _part_placement(r0: int, r1: int, part: _Part, n_analyses: int) -> Placement:
    """Rows ``[r0, r1)`` of ``part``'s columns: a whole band's, or a part's at the flat
    positions its cells hold in the whole grid, which key every side table (spec §6a)."""
    if part.width == n_analyses:
        return Placement.band(r0, r1, n_analyses)
    rows = np.arange(r0, r1, dtype=np.int64)
    analyses = np.arange(*part.columns, dtype=np.int64)
    return Placement(rows[:, None], analyses[None, :],
                     positions_rows_cols(rows, analyses, n_analyses), n_analyses)


def _write_crossovers(
    plan: _BandPlan, z: np.ndarray, codes: dict[str, np.ndarray], tables: SideTables,
    r0: int, r1: int, part: _Part | None = None,
) -> tuple[SideTables, Overwritten | None]:
    """Write the band's crossovers over the codes its fills left, in memory, before any
    plane of the band is written (#593), and return the band's side tables with them and
    what they replaced; None for a pass given no crossovers.

    What each replaced is read from the codes, as the band would have written them
    (`_replaced`). The band's observations are gathered then, and only then (`observed`):
    each crossover is coded as an observation decoded from the source under the band's own
    codec (`_coded_crossovers`), and its codes, its exact SE, its N and each side table's
    entry for its cell become its own (`_patch_codes`)."""
    crossovers = plan.crossovers
    if crossovers is None:
        return tables, None
    part = plan.whole if part is None else part
    at = crossovers.within(r0, r1, None if part.width == plan.n_analyses else part.columns)
    if not len(at):
        return tables, Overwritten.zeros(plan.n_analyses, residual=plan.codec.plan.se.is_residual)
    rows, cols = crossovers.rows[at], crossovers.columns[at]
    local = rows - r0
    replaced = _replaced(plan, z, codes, rows, local, cols, part.c0)
    observed = crossovers.observed(at)
    encoded = _coded_crossovers(plan, rows, cols, observed)
    n_columns = np.asarray(crossovers.n_columns[at])
    _patch_codes(plan, codes, local, cols - part.c0,
                 np.where(n_columns >= 0, n_columns - part.j0, -1), observed, encoded)
    written_se = None
    if plan.codec.plan.se.is_residual:
        written_se = SeExceptionCounts.zeros(plan.n_analyses)
        written_se.add(encoded.se, cols, np.zeros(len(rows), dtype=np.uint8))
    return (
        with_cells_replaced(tables, rows, cols, plan.n_analyses, encoded.tables),
        replace(replaced, written_se=written_se),
    )


def _replaced(
    plan: _BandPlan, z: np.ndarray, codes: dict[str, np.ndarray], rows: np.ndarray,
    local: np.ndarray, cols: np.ndarray, c0: int = 0,
) -> Overwritten:
    """Per Analysis, the cells the crossovers at ``(rows, cols)`` (``local`` in the band)
    replace: imputed where the band's mask holds a fill, else missing (``z``, the band's
    values, is NaN there), and of those the cells skipped below the floor; with their SE
    codes, for a residual plane. A cell holding an observation is refused: a crossover never
    has a second owner. What the crossovers write is not yet counted (``written_se``).
    ``z`` and ``codes`` hold the columns from ``c0`` (a band's part, #599)."""
    no_fill = R2_NONE if plan.scored else 0
    held = cols - c0
    imputed = codes[plan.mask][local, held] != no_fill
    missing = ~imputed & np.isnan(z[local, held])
    if not (imputed | missing).all():
        row = int(rows[np.flatnonzero(~(imputed | missing))[0]])
        raise CrossoverError(f"a crossover at completed row {row:,} meets an observed cell")
    skipped = (
        missing & plan.skips.skipped(rows, cols) if plan.skips is not None
        else np.zeros(len(rows), dtype=bool)
    )
    replaced_se = None
    if plan.codec.plan.se.is_residual:
        replaced_se = SeExceptionCounts.zeros(plan.n_analyses)
        replaced_se.add(codes["se"][local, held], cols, imputed.astype(np.uint8))

    def per_analysis(mask: np.ndarray) -> np.ndarray:
        return np.bincount(cols[mask], minlength=plan.n_analyses).astype(np.int64)

    return Overwritten(per_analysis(imputed), per_analysis(missing), per_analysis(skipped),
                       replaced_se, None, len(rows))


def _coded_crossovers(
    plan: _BandPlan, rows: np.ndarray, cols: np.ndarray, observed: Gathered,
) -> Encoded:
    """The band's crossovers at ``(rows, cols)``, ``observed``, coded under its codec as
    observations decoded from the Ragged source (`carried`: exact under this plan too,
    #390), their EAF with them where the band carries one; refused unless the band can
    store every one."""
    n = len(rows)
    encoded = plan.codec.encode(
        CellValues(
            observed.z, observed.se, observed.eaf if plan.carries_eaf else None,
            imputed=np.zeros(n, dtype=np.uint8) if plan.mask == "imputed" else None,
        ),
        Placement.pairs(rows, cols, plan.n_analyses),
        where="complete-hybrid, a crossover",
        carried=np.ones(n, dtype=bool),
    )
    if not np.all(encoded.storable.stored):
        raise CrossoverError(
            f"{int((~encoded.storable.stored).sum()):,} crossover(s) the band cannot store: "
            "the Hybrid judges each before it places it"
        )
    return encoded


def _patch_codes(
    plan: _BandPlan, codes: dict[str, np.ndarray], local: np.ndarray, cols: np.ndarray,
    grid_columns: np.ndarray, observed: Gathered, encoded: Encoded,
) -> None:
    """The band's codes at its crossovers' cells (``local`` rows, ``cols``) made theirs: z,
    SE and EAF codes, no score (code 255, §15.1) and no 0.3 flag, the exact SE beside an
    Increment's plane, and each N the `n` grid keeps in its own Analysis's column
    (``grid_columns``, -1 for none)."""
    codes["z"][local, cols] = encoded.z
    codes["se"][local, cols] = encoded.se
    if "eaf" in codes:
        codes["eaf"][local, cols] = encoded.eaf
    codes[plan.mask][local, cols] = R2_NONE if plan.scored else 0
    if SE_EXACT in codes:
        codes[SE_EXACT][local, cols] = observed.se
    held = grid_columns >= 0
    if held.any():
        assert observed.n is not None, "an observation gathered for a band always has its N"
        codes[N_GRID_ARRAY][local[held], grid_columns[held]] = encode_sample_sizes(
            observed.n[held]
        )


def _require_crossover_sizes(plan: _BandPlan) -> None:
    """Each crossover N bound for a column of the `n` grid the bands write, and that column
    its own Analysis's: a column given by another grid would write the N to another
    Analysis, and an N with no grid would be lost."""
    crossovers = plan.crossovers
    if crossovers is None:
        return
    columns: np.ndarray | None = None
    for part in crossovers.chunks():
        held = crossovers.n_columns[part] >= 0
        if not held.any():
            continue
        if plan.sample_sizes is None:
            raise CrossoverError("crossovers hold an N, but the completed grid keeps no n grid")
        columns = _grid_columns(plan) if columns is None else columns
        at = crossovers.n_columns[part][held]
        if (at >= len(columns)).any() or (columns[np.minimum(at, len(columns) - 1)]
                                          != crossovers.columns[part][held]).any():
            raise CrossoverError("a crossover's n grid column is not its Analysis's")


def _require_every_crossover_written(plan: _BandPlan, tallies: _BandTallies) -> None:
    """Every crossover written by exactly one band: one the bands missed would leave its
    cell as completion made it, and one written twice would be counted twice."""
    if plan.crossovers is None:
        return
    written = 0 if tallies.overwritten is None else tallies.overwritten.n_cells
    if written != len(plan.crossovers):
        raise CrossoverError(
            f"the band write wrote {written:,} of {len(plan.crossovers):,} crossovers"
        )


def _grid_columns(plan: _BandPlan) -> np.ndarray:
    """The `analysis_index` of each column of the completed `n` grid, as the plan declares."""
    n_grid = plan.codec.plan.n_grid
    assert n_grid is not None, "a band carrying N writes a release that declares its grid"
    return np.asarray(n_grid.analysis_index, dtype=np.int64)


def _write_band(plan: _BandPlan, codes: dict[str, np.ndarray], r0: int, r1: int) -> None:
    """Each plane's rows of this band, written once: whole shards, which no
    other band's worker writes."""
    for name, values in codes.items():
        plan.root[name][r0:r1] = values


def _write_unit(
    plan: _BandPlan, codes: dict[str, np.ndarray], band: int, part: _Part | None,
) -> list[str]:
    """A band's planes written whole, or a ``part``'s columns of them, its `n` grid
    columns held for the parent (`_hold_part_sizes`); the planes written."""
    r0, r1 = plan.rows(band)
    if part is None:
        _write_band(plan, codes, r0, r1)
        return list(codes)
    _hold_part_sizes(plan, codes.pop(N_GRID_ARRAY, None), band, part)
    _write_part(plan, codes, r0, r1, part.c0, part.c1)
    return list(codes)


def _write_part(
    plan: _BandPlan, codes: dict[str, np.ndarray], r0: int, r1: int, c0: int, c1: int,
) -> None:
    """Each plane's rows of this band in the columns ``[c0, c1)`` of a part, written once:
    whole shards, which no other part's worker writes (`_column_parts`)."""
    for name, values in codes.items():
        plan.root[name][r0:r1, c0:c1] = values


def _part_sizes_path(plan: _BandPlan, band: int, part: _Part) -> Path:
    """Where a part holds its rows of the `n` grid for its band's parent to write."""
    return plan.fill_shard_dir / f"n-{band:07d}-{part.c0:07d}.npy"


def _hold_part_sizes(
    plan: _BandPlan, sizes: np.ndarray | None, band: int, part: _Part,
) -> None:
    """A part's rows of the `n` grid's columns of its Analyses, saved for the parent: the
    grid is narrower than the planes, so one of its shards spans parts, and only the
    parent, once every part of the band is done, writes it whole (`_take_parts`)."""
    if sizes is not None and part.j1 > part.j0:
        np.save(_part_sizes_path(plan, band, part), sizes)


@dataclass(frozen=True)
class _BandRecording:
    """Where a band write under a finalisation record records each band (#594): the
    records, the completed planes' group, and the staged release their paths are taken in."""

    records: BandRecords
    zarr_dir: Path
    work: Path

    def record(
        self, plan: _BandPlan, outcome: _BandOutcome, planes: Iterable[str], r0: int, r1: int,
    ) -> None:
        """Record ``outcome``'s band, in the worker that wrote it, with the shard files it
        wrote of each of ``planes``: written last, so a recorded band is a band on disk."""
        arrays = [plan.root[name] for name in sorted(planes)]
        files = band_shard_files(self.zarr_dir, arrays, r0, r1)
        self.records.write(outcome.band, _outcome_arrays(outcome), files, self.work)


def _outcome_arrays(outcome: _BandOutcome) -> dict[str, np.ndarray]:
    """``outcome`` as named arrays (`_outcome_of` reads them back)."""
    out = {
        "n_missing_off_panel": outcome.n_missing_off_panel,
        "se_out_of_range": outcome.se_out_of_range,
        "imputed_out_of_range": outcome.imputed_out_of_range,
        "imputed_by_analysis": outcome.imputed_by_analysis,
        "dropped": outcome.dropped,
        "ints": np.array([outcome.band, outcome.n_imputed, outcome.n_missing_imputation_failed,
                          outcome.n_conflicted_cells], dtype=np.int64),
    }
    for name in ("z_overflow", "eaf_exceptions", "se_exceptions"):
        table = getattr(outcome.tables, name)
        out[f"{name}.index"], out[f"{name}.value"] = table.index, table.value
    _counts_arrays(out, "se_counts", outcome.se_counts)
    if outcome.skips is not None:
        out["skips.attempts"], out["skips.cells"] = outcome.skips.attempts, outcome.skips.cells
    if outcome.overwritten is not None:
        written = outcome.overwritten
        out["overwritten.imputed"], out["overwritten.missing"] = written.imputed, written.missing
        out["overwritten.skipped"] = written.skipped
        out["overwritten.n_cells"] = np.array([written.n_cells], dtype=np.int64)
        _counts_arrays(out, "overwritten.se", written.se)
        _counts_arrays(out, "overwritten.written_se", written.written_se)
    return out


_SE_COUNTS = ("n_se", "n_exceptions", "n_imputed_se", "n_imputed_exceptions")


def _counts_arrays(out: dict[str, np.ndarray], key: str, counts: SeExceptionCounts | None) -> None:
    if counts is not None:
        for name in _SE_COUNTS:
            out[f"{key}.{name}"] = getattr(counts, name)


def _counts_of(arrays: Mapping[str, np.ndarray], key: str) -> SeExceptionCounts | None:
    if f"{key}.n_se" not in arrays:
        return None
    return SeExceptionCounts(*(arrays[f"{key}.{name}"] for name in _SE_COUNTS))


#: A band record's fields that only the side tables and the log of dropped fills read:
#: once the side tables are written, a resume neither reads nor keeps them (#594 review).
_TABLE_FIELDS = frozenset({
    "dropped",
    *(f"{table}.{part}" for table in ("z_overflow", "eaf_exceptions", "se_exceptions")
      for part in ("index", "value")),
})


@dataclass(frozen=True)
class _BandCounts:
    """What a band's write counted (`_BandTallies.add`), as its record holds it."""

    band: int
    n_missing_off_panel: np.ndarray
    se_out_of_range: np.ndarray
    imputed_out_of_range: np.ndarray
    n_imputed: int
    imputed_by_analysis: np.ndarray
    n_missing_imputation_failed: int
    se_counts: SeExceptionCounts | None
    skips: _BandSkips | None
    overwritten: Overwritten | None


def _recorded_counts(arrays: Mapping[str, np.ndarray], n_analyses: int) -> _BandCounts:
    """A recorded band's counts (`_outcome_arrays`), its `_TABLE_FIELDS` not read."""
    band, n_imputed, n_failed, _ = (int(v) for v in arrays["ints"])
    skips = (_BandSkips(arrays["skips.attempts"], arrays["skips.cells"])
             if "skips.attempts" in arrays else None)
    overwritten = None
    if "overwritten.n_cells" in arrays:
        overwritten = Overwritten(
            arrays["overwritten.imputed"], arrays["overwritten.missing"],
            arrays["overwritten.skipped"], _counts_of(arrays, "overwritten.se"),
            _counts_of(arrays, "overwritten.written_se"), int(arrays["overwritten.n_cells"][0]),
        )
    if len(arrays["imputed_by_analysis"]) != n_analyses:
        raise ValueError(f"band {band}'s record counts {len(arrays['imputed_by_analysis'])} "
                         f"Analyses, where the completion has {n_analyses}")
    return _BandCounts(
        band, arrays["n_missing_off_panel"], arrays["se_out_of_range"],
        arrays["imputed_out_of_range"], n_imputed, arrays["imputed_by_analysis"], n_failed,
        _counts_of(arrays, "se_counts"), skips, overwritten,
    )


def _outcome_of(arrays: Mapping[str, np.ndarray], n_analyses: int) -> _BandOutcome:
    """A recorded band's outcome (`_outcome_arrays`), as its worker returned it."""
    counts = _recorded_counts(arrays, n_analyses)
    tables = SideTables(
        ZOverflowTable(index=arrays["z_overflow.index"], value=arrays["z_overflow.value"]),
        EafExceptionTable(
            index=arrays["eaf_exceptions.index"], value=arrays["eaf_exceptions.value"]),
        SeExceptionTable(index=arrays["se_exceptions.index"], value=arrays["se_exceptions.value"]),
    )
    return _BandOutcome(
        counts.band, counts.n_missing_off_panel, counts.se_out_of_range,
        counts.imputed_out_of_range, counts.n_imputed, counts.imputed_by_analysis,
        counts.n_missing_imputation_failed, tables, arrays["dropped"], int(arrays["ints"][3]),
        counts.se_counts, counts.skips, counts.overwritten,
    )


def _recorded_tallies(
    recorded: Mapping[int, Mapping[str, np.ndarray]], n_analyses: int, n_bands: int,
) -> _BandTallies:
    """The band write's counts from its bands' records alone: a resume past ``dense_bands``,
    which reads none of their `_TABLE_FIELDS`."""
    if sorted(recorded) != list(range(n_bands)):
        raise ValueError(f"the band write is recorded done with {len(recorded)} of {n_bands} "
                         "bands recorded")
    zeros = [np.zeros(n_analyses, dtype=np.int64) for _ in range(4)]
    tallies = _BandTallies(zeros[0], zeros[1], zeros[2], zeros[3])
    for band in range(n_bands):
        tallies.add(_recorded_counts(recorded[band], n_analyses))
    return tallies


@dataclass
class _BandTallies:
    """What the band write counts, per Analysis or in total."""

    n_missing_off_panel: np.ndarray
    se_out_of_range: np.ndarray
    imputed_out_of_range: np.ndarray
    imputed_by_analysis: np.ndarray
    total_imputed: int = 0
    n_missing_imputation_failed: int = 0
    se_counts: SeExceptionCounts | None = None
    #: Per Analysis, its skips below the floor as attempts and as cells (`_BandSkips`).
    below_attempts: np.ndarray | None = None
    below_by_analysis: np.ndarray | None = None
    #: What the bands' crossovers replaced, summed (#593); None without crossovers.
    overwritten: Overwritten | None = None

    def add(self, outcome: _BandOutcome | _BandCounts) -> None:
        if outcome.overwritten is not None:
            self.overwritten = (
                outcome.overwritten if self.overwritten is None
                else self.overwritten.plus(outcome.overwritten)
            )
        if outcome.skips is not None:
            if self.below_attempts is None or self.below_by_analysis is None:
                self.below_attempts = np.zeros_like(outcome.skips.attempts)
                self.below_by_analysis = np.zeros_like(outcome.skips.cells)
            self.below_attempts += outcome.skips.attempts
            self.below_by_analysis += outcome.skips.cells
        if outcome.se_counts is not None:
            if self.se_counts is None:
                self.se_counts = SeExceptionCounts.zeros(len(outcome.imputed_by_analysis))
            self.se_counts.merge(outcome.se_counts)
        self.n_missing_off_panel += outcome.n_missing_off_panel
        self.se_out_of_range += outcome.se_out_of_range
        self.imputed_out_of_range += outcome.imputed_out_of_range
        self.imputed_by_analysis += outcome.imputed_by_analysis
        self.total_imputed += outcome.n_imputed
        self.n_missing_imputation_failed += outcome.n_missing_imputation_failed


@dataclass
class _BandTables:
    """The bands' side-table entries, each band's a run kept in band order: laid
    end to end they are the tables (`table_end_to_end`), never sorted into place."""

    z_overflow: list[ZOverflowTable] = field(default_factory=list)
    eaf_exceptions: list[EafExceptionTable] = field(default_factory=list)
    se_exceptions: list[SeExceptionTable] = field(default_factory=list)

    def add(self, tables: SideTables) -> None:
        self.z_overflow.append(tables.z_overflow)
        self.eaf_exceptions.append(tables.eaf_exceptions)
        self.se_exceptions.append(tables.se_exceptions)


def _carried_eaf_baseline(
    src_root: Any, out_to_src: np.ndarray, n_variants: int
) -> np.ndarray | None:
    """The per-variant EAF baseline, carried from the source rows across the
    row remap; ``None`` when the source release carries none (ADR 0036).

    Carried with the values rather than recomputed, so a cell decoded from the
    source and re-encoded here lands on the same code -- completion moves
    values between two planes, it does not requantise them. Panel-only rows
    keep NaN: an imputed cell's frequency is the panel's, stored once per
    variant in ``eaf_reference`` and applied on read (ADR 0037 §4).
    """
    if EAF_BASELINE not in src_root:
        return None
    src_baseline = np.asarray(src_root[EAF_BASELINE][:], dtype=np.float32)
    out_baseline = np.full(n_variants, np.nan, dtype=np.float32)
    carried = out_to_src >= 0
    out_baseline[carried] = src_baseline[out_to_src[carried]]
    return out_baseline


def _source_se_coefficients(
    src_root: Any, encoding: StoreEncoding, n_analyses: int
) -> np.ndarray | None:
    """The source's SE model, which every completed SE is coded against under a
    residual plan, never refitted (issue #301); ``None`` for a `float16` plan."""
    if not encoding.se.is_residual:
        return None
    coefficients = np.asarray(src_root["se_coefficients"][:], dtype=np.float32)
    if coefficients.shape != (n_analyses, 2) or not np.all(np.isfinite(coefficients)):
        raise ValueError(f"se_coefficients must have finite shape ({n_analyses}, 2)")
    return coefficients


def _exact_se_plane(
    root: Any, src_root: Any, n_variants: int, n_analyses: int, chunks: tuple[int, int]
) -> zarr.Array | None:
    """The source's `se_exact`, after creating the completed release's beside it, where
    the source carries one: an Increment's exact SEs are carried through its completion,
    observed cells as they are and each kept fill at its `float32` (ADR 0112 §3, #522).
    None for every other source."""
    if SE_EXACT not in src_root:
        return None
    if SE_EXACT in root:  # a resumed band write's, its recorded bands' shards in it (#594)
        return src_root[SE_EXACT]
    create_array(root, SE_EXACT, ArrayRole.DENSE_STATISTIC_PLANE, shape=(n_variants, n_analyses),
                 dtype="float32", fill_value=float("nan"), compressor=_COMPRESSOR, hint=chunks)
    return src_root[SE_EXACT]


def _held_eaf_reference(root: Any) -> np.ndarray | None:
    """The panel frequencies as the release stores them, which an imputed
    cell's SE is coded against (ADR 0037 §4)."""
    if EAF_REFERENCE not in root:
        return None
    return np.asarray(root[EAF_REFERENCE][:], dtype=np.float32)


def _write_completed_bands(
    staged: StagedRelease, src_root: Any, out_to_src: np.ndarray, on_panel: np.ndarray,
    fill_shard_dir: Path,
    effective_chunks: tuple[int, int],
    n_variants: int,
    n_analyses: int,
    source_encoding: StoreEncoding,
    encoding: StoreEncoding,
    impute_mask: np.ndarray | None = None, name_row: Callable[[int], str] = str,
    n_workers: int = 1, mask: str = "imputed", skips: FloorSkips | None = None,
    crossovers: CrossoverCells | None = None, fin: Finalisation | None = None,
) -> _BandTallies:
    """Write every row band of the completed planes, across the write pool, and
    then the side tables and per-variant arrays the bands' codes need.

    Source z, SE and EAF are read decoded and written re-encoded through the
    source's plan -- completion moves values between two planes, it does not
    reinterpret them -- with the per-variant EAF baseline carried across the
    row remap and SE coded against the source's model. Fill records are read
    from per-band shard files in bounded chunks.

    ``impute_mask`` (bool per analysis; ``None`` = impute all) is the
    per-Analysis ancestry-match filter (ADR 0028): a masked-out analysis stays
    observed-only (NaN, ``imputed=0``) -- never imputed against a
    non-matching-ancestry panel. It is applied at checkpoint resolution, not
    here, so that ``completion_quality`` and the arrays are filtered by the
    same act; the band write only checks that the shards it reads honour it.

    Under a record (``fin``, #594) a worker records each band it writes, and a resume
    writes only those not recorded.
    """
    band_rows = completion_band_rows(_dense_shard_rows(staged, effective_chunks), n_analyses)
    n_bands = -(-n_variants // band_rows)
    recorded_bands = {} if fin is None else fin.enter_bands(n_bands, unread=_TABLE_FIELDS)
    if fin is not None and fin.reuse("dense_bands") is not None:
        return _recorded_tallies(recorded_bands, n_analyses, n_bands)
    root = staged.arrays(mode="a")
    carries_eaf = "eaf" in root and "eaf" in src_root
    exact = _exact_se_plane(root, src_root, n_variants, n_analyses, effective_chunks)
    baseline = _carried_eaf_baseline(src_root, out_to_src, n_variants) if carries_eaf else None
    coefficients = _source_se_coefficients(src_root, encoding, n_analyses)
    plan = _BandPlan(
        root=root, source=DenseGridReader.open(src_root, source_encoding, source=_SOURCE),
        out_to_src=out_to_src, on_panel=on_panel, fill_shard_dir=fill_shard_dir,
        codec=AssociationCodec(encoding, eaf_baseline=baseline,
                               eaf_reference=_held_eaf_reference(root),
                               se_coefficients=coefficients),
        impute_mask=impute_mask,
        band_rows=band_rows,
        n_variants=n_variants, n_analyses=n_analyses, carries_eaf=carries_eaf,
        exact=exact, mask=mask, skips=skips, crossovers=crossovers,
        sample_sizes=_carried_sample_sizes(root, src_root, source_encoding),
        recording=None if fin is None else _BandRecording(fin.bands(), staged.data_path, fin.work),
    )
    tallies, tables = _run_bands(plan, n_workers, name_row, recorded_bands)
    _write_side_arrays(root, tables, baseline, coefficients)
    if fin is not None:
        fin.ledger.bands_written = n_bands - len(recorded_bands)
        fin.complete("dense_bands")
    return tallies


def _carried_sample_sizes(
    root: Any, src_root: Any, source_encoding: StoreEncoding
) -> zarr.Array | None:
    """The source's `n` grid, which the bands carry into the completed one, or None where
    the source keeps no N. Opened through `DenseNGrid`, which refuses a grid unlike its
    declaration; a band writes whole shards of the completed grid, as of every plane."""
    if source_encoding.n_grid is None:
        return None
    DenseNGrid(src_root, source_encoding.n_grid, int(src_root["z"].shape[0]), source=_SOURCE)
    return src_root[N_GRID_ARRAY]


def _run_bands(
    plan: _BandPlan, n_workers: int, name_row: Callable[[int], str],
    recorded: Mapping[int, Mapping[str, np.ndarray]] | None = None,
) -> tuple[_BandTallies, _BandTables]:
    """Every band across the write pool, its outcome taken in band order: the
    counts added, the side-table entries kept, and the fills a band dropped
    logged by their variant (D8). A Hybrid's crossovers (``plan.crossovers``) are each
    written by the band that holds its row, over the cells its fills left, and every one
    is written, once (#593). A band ``recorded`` (#594) is not written again: its outcome
    is its record's, taken in its place in band order."""
    _require_crossover_sizes(plan)
    tallies = _BandTallies(
        n_missing_off_panel=np.zeros(plan.n_analyses, dtype=np.int64),
        se_out_of_range=np.zeros(plan.n_analyses, dtype=np.int64),
        imputed_out_of_range=np.zeros(plan.n_analyses, dtype=np.int64),
        imputed_by_analysis=np.zeros(plan.n_analyses, dtype=np.int64),
    )
    tables = _BandTables()
    n_bands = -(-plan.n_variants // plan.band_rows)
    recorded = {} if recorded is None else recorded
    pending = sorted(set(range(n_bands)) - set(recorded))
    started = time.monotonic()
    outcomes = _in_band_order(
        _write_pending(plan, n_workers, pending, n_bands), recorded, n_bands, plan.n_analyses)
    for band, outcome in enumerate(outcomes):
        if outcome.band != band:
            raise RuntimeError(f"band {outcome.band} arrived where band {band} belongs")
        tallies.add(outcome)
        tables.add(outcome.tables)
        if outcome.n_conflicted_cells:
            _log_conflicting_fills(outcome.dropped, outcome.n_conflicted_cells, name_row)
        log_progress(log, BAND_PHASE, band + 1, n_bands, started, every=max(1, n_bands // 20))
    _require_every_crossover_written(plan, tallies)
    return tallies, tables


def _write_pending(
    plan: _BandPlan, n_workers: int, pending: list[int], n_bands: int,
) -> Iterable[_BandOutcome]:
    """The ``pending`` bands written across the pool, a unit a band or a band's part
    (`_column_parts`), each band's outcome in band order."""
    plan = replace(plan, parts=_column_parts(plan, n_workers, n_bands, max(len(pending), 1)))
    n_parts = max(len(plan.parts), 1)
    widest = max((part.width for part in plan.parts), default=plan.n_analyses)
    workers = _band_workers(
        n_workers, widest, plan.band_rows, max(len(pending), 1) * n_parts,
        _busiest_unit(plan, n_bands))
    units = [band * n_parts + part for band in pending for part in range(n_parts)]
    written = ordered_map(_complete_unit, units, workers, shared=plan, keep_freed=True)
    return _take_parts(plan, written) if plan.parts else written


def _in_band_order(
    written: Iterable[_BandOutcome], recorded: Mapping[int, Mapping[str, np.ndarray]],
    n_bands: int, n_analyses: int,
) -> Iterator[_BandOutcome]:
    """Every band's outcome in band order: a recorded band's from its record (#594), the
    rest as the pool returns them, in the order it was given them."""
    fresh = iter(written)
    for band in range(n_bands):
        yield _outcome_of(recorded[band], n_analyses) if band in recorded else next(fresh)


def _write_side_tables(root: Any, tables: _BandTables, *, eaf: bool) -> None:
    """z's overflow table, and with ``eaf`` the EAF exception table, from the bands' runs,
    each released as it is written (`write_exact_table_runs`)."""
    write_exact_table_runs(ZOverflowTable, tables.z_overflow, root)
    if eaf:
        write_exact_table_runs(EafExceptionTable, tables.eaf_exceptions, root)


def _write_side_arrays(
    root: Any,
    tables: _BandTables,
    baseline: np.ndarray | None,
    coefficients: np.ndarray | None,
) -> None:
    """The arrays the bands' codes cannot be decoded without: z's overflow
    table; the carried EAF baseline and its exception table, when the release
    carries one (a baseline-less plane has no residual codes to make exceptions
    for); and a residual SE plane's exception table and model."""
    if baseline is not None:
        write_eaf_baseline(root, baseline, compressor=_COMPRESSOR)
    _write_side_tables(root, tables, eaf=baseline is not None)
    if coefficients is not None:
        write_dense_se_side_arrays(root, tables.se_exceptions, coefficients)
