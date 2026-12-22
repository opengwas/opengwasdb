"""Ragged Reference Completion — enhancement pipeline.

Reads an observed-only ragged store and writes a new Reference-Completed
Store Release by imputing z-scores and SE for the LD reference panel
variants inside each Analysis's regions: its cis region, where it has a Trait
position, and its significant trans regions (`completion.regions`, ADR 0039,
issue #430).

Pipeline shape mirrors dense completion (ADR 0023): LD blocks are the
process-pool parallelism unit, checkpointed for resume. The difference from
dense is the unit of relevance -- a block matters only to the Analyses one of
whose regions it overlaps, not to every Analysis genome-wide -- so Phase 1 also
records a block-to-Analyses mapping alongside the union variant axis, and
Phase 2's tasks are told which Analyses to complete rather than assuming all
of them:
  Phase 1 (sequential): find the LD blocks each Analysis's regions overlap,
    collecting the union variant axis and a block_id -> Analysis indices
    mapping as it goes.
  Phase 2 (parallel, n_workers processes over touched LD blocks): each
    worker opens the source store and LD panel itself, completes every
    Analysis assigned to its block, fitting on all of the block but filling
    and counting only inside the Analysis's regions, and writes its own
    checkpoint file.
  Phase 3 (sequential): shard every block's fills by Analysis batch on disk
    (writing completion_quality as it goes, `completion.fill_shards`, shared
    with dense), assemble each Analysis's completed association list from its
    batch's shard, and write the CSR through `RaggedCSRWriter`, region by
    region; then top-hit indexes and manifest. Nothing in it holds every fill
    or every completed row of the Store at once (issue #424).
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterator
from contextlib import AbstractContextManager, closing, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb import top_hits
from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.completion import checkpoint, fill_shards
from opengwasdb.completion.ancestry_filter import derive_impute_analysis_ids
from opengwasdb.completion.block import (
    REGION_CAP_BP,
    BlockScoring,
    ObservedRead,
    ScoringPlan,
    read_as_planned,
    read_with_sample_sizes,
    run_block,
)
from opengwasdb.completion.genome import CompletionGenome, completion_genome
from opengwasdb.completion.keys import SourceVariant, axis_series, source_records
from opengwasdb.completion.ld_panel import (
    BlockPlacement,
    LDBlock,
    OpenedPanel,
    PanelIdentity,
    PanelIndelReference,
    PanelPlacement,
    PanelSource,
    SharedEndpoint,
    check_panel_has_chromosomes,
    open_panel_indel_reference,
    panel_key_variant,
    shared_endpoints,
)
from opengwasdb.completion.manifest import (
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
from opengwasdb.completion.regions import (
    analysis_regions,
    block_region_positions,
    inside,
    region_blocks,
)
from opengwasdb.completion.schema import (
    completion_quality_rollup,
    create_completion_quality_table,
)
from opengwasdb.completion.se_exceptions import report_se_exceptions, se_exception_record
from opengwasdb.completion.se_out_of_range import PROVENANCE_KEY as SE_OUT_OF_RANGE_KEY
from opengwasdb.completion.se_out_of_range import LeftOut, carried_counts
from opengwasdb.encoding.association_codec import log_se_out_of_range
from opengwasdb.encoding.memory import pool_workers, resident_bytes
from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.ragged.by_variant import build_variant_index, recorded_provenance
from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes
from opengwasdb.layouts.ragged.zarr_csr import (
    RaggedCSRWriter,
    ReferenceCompletion,
)
from opengwasdb.model.analyses import (
    Analysis,
    ancestry_impute_mask,
    read_analysis_records,
    reset_top_hit_counts,
    write_analysis_records,
)
from opengwasdb.model.ld_panel_files import PanelInputs, bound_panel_inputs
from opengwasdb.model.regions import REGIONS_FILE, Region, RegionTable, read_store_regions
from opengwasdb.store.arrays import R2_PRED, completed_mask_plane
from opengwasdb.store.largest_sample_size import sequence_largest_sample_sizes
from opengwasdb.store.observed_maf_floor import (
    ObservedMafFloors,
    below_floor_note,
    below_floor_total,
    recorded_floors,
    sequence_floors,
    with_floor_columns,
)
from opengwasdb.store.open import (
    OpenGWASDBStore,
    StagedRelease,
    check_format_version_stamp,
    check_writable_format_version,
    declares_cpra_normal_form,
    open_store,
)
from opengwasdb.store_reader.associations import Associations, Cells, CsrReader
from opengwasdb.store_reader.encoding.plan import StoreEncoding
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import carries_cpra
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.panel_axis import AnyVariantAxis
from opengwasdb.store_reader.stored import eaf_baseline, se_coefficients, sequence_arrays
from opengwasdb.variants.axis import write_variant_axis
from opengwasdb.variants.dbsnp_build import BuildDbsnp
from opengwasdb.variants.normalise import CanonicalVariant, chromosome_sort_key
from opengwasdb.variants.routing import Duplicates, collapse_duplicates

log = logging.getLogger(__name__)



@dataclass(frozen=True)
class CompletionResult:
    output_path: Path
    n_variants: int
    n_analyses: int
    n_associations: int
    n_imputed: int
    n_missing: int
    #: Its blocks' targets rarer in the panel than their Analysis's observed MAF floor
    #: (#565), at which it holds no row; None for a 0.3 completion, which floors nothing.
    n_below_floor: int | None = None
    #: The `region_id` of each region no LD block of the panel overlaps, which is
    #: therefore completed nowhere (issue #430): a panel gap, reported, not refused.
    regions_without_block: tuple[str, ...] = ()


# ── Phase 2: per-block worker ───────────────────────────────────────────────


@dataclass(frozen=True)
class _BlockTask:
    tsv_path: Path
    source_path: Path
    analysis_indices: list[int]
    min_cor: float
    thresh: float
    region_cap_bp: int | None
    checkpoint_path: Path
    #: The block's chromosome.
    chromosome: str
    #: Each assigned Analysis's regions: only its variants inside one are filled or counted.
    regions: dict[int, tuple[Region, ...]]
    #: How the plan's read of the block placed its rows, which the worker's must repeat.
    placement: BlockPlacement | None
    #: Per Analysis, the variants at this block's end the next block owns.
    ceded: dict[int, frozenset[str]] = field(default_factory=dict)
    prepared_path: Path | None = None
    #: A 0.4.0 completion's scoring of the block's Analyses (`BlockScoring`).
    scoring: BlockScoring | None = None
    #: The inventory the gate verified, which a block read in the worker loads with; a
    #: prepared block was keyed with it in the planner.
    panel: OpenedPanel | None = None
    #: The block's panel rows, by which the pool charges its memory (`block_bytes`).
    rows: int = 0


@dataclass(frozen=True)
class _ObservedAlidMaps:
    """One Analysis's observed z/se/eaf, each keyed by canonical ALID.

    A named record rather than a positional three-dict tuple because a
    statistic placed in the wrong slot travels on without raising (issue
    #130) -- an observed SE in the EAF slot is still a *valid* frequency.
    Field access makes the statistic a caller reads explicit.
    """

    z_by_alid: dict[str, float]
    se_by_alid: dict[str, float]
    eaf_by_alid: dict[str, float]
    #: Each observed row's source N (NaN where the `n` plane holds its missing code), or
    #: None for a source without an `n` plane (ADR 0067).
    n_by_alid: dict[str, float] | None = None


def _admitted_observed(
    obs: Associations,
) -> tuple[Associations, Duplicates]:
    """One Analysis's observed rows, each variant's duplicates resolved by
    Association Admission's rule (`collapse_duplicates`, D5).

    A Store holds a (variant, Analysis) once, but a Store a builder wrote
    before D5 can hold one twice (a BESD probe naming a SNP twice). Rows that
    agree are one association, collapsed to the first; rows that disagree are
    all dropped, so the cell is missing and completion may impute it, rather
    than whichever row a map wrote last.
    """
    found = collapse_duplicates(obs.variant_index, obs.z, obs.se)
    if len(found.keep) == len(obs.variant_index):
        return obs, found
    return obs.take(found.keep), found


def _warn_observed_duplicates(
    ai: int, obs: Associations, found: Duplicates, src_alids: list[str]
) -> None:
    """Say what `_admitted_observed` dropped or collapsed of one Analysis's
    rows, ``obs``: a count, and a line for every dropped row."""
    if len(found.dropped):
        first = [src_alids[int(i)] for i in found.conflicting[:5]]
        log.warning(
            "Analysis %d: %d observed row(s) at %d variant(s) disagree, so none is "
            "carried (duplicate_conflicting); first: %s",
            ai, len(found.dropped), len(found.conflicting), first,
        )
        fill_shards.log_dropped("observed row", (
            (ai, src_alids[int(obs.variant_index[i])], float(obs.z[i]), float(obs.se[i]))
            for i in found.dropped.tolist()
        ))
    if found.collapsed:
        log.warning(
            "Analysis %d: %d observed row(s) repeat an agreeing row and are collapsed "
            "into it (duplicate_collapsed)",
            ai, found.collapsed,
        )


def _observed_alid_maps(
    obs: Associations, src_alids: list[str] | dict[int, str],
) -> _ObservedAlidMaps:
    """Map one Analysis's observed CSR rows onto ``{alid: z/se/eaf}``. Observed
    EAF is carried across the rebuild (ADR 0036): Reference Completion adds
    panel rows to an Analysis; it does not change what the source reported for
    the rows it already had. The block reader folds the observed rows this
    way, and Phase 3's assembly reads the same rows as arrays
    (`_observed_rows`), each variant's duplicates resolved by D5 in both
    (`_admitted_observed`)."""
    obs, _ = _admitted_observed(obs)
    obs_alid_to_z: dict[str, float] = {}
    obs_alid_to_se: dict[str, float] = {}
    obs_alid_to_eaf: dict[str, float] = {}
    obs_alid_to_n: dict[str, float] = {}
    key_of = src_alids.get if isinstance(src_alids, dict) else src_alids.__getitem__
    n = obs.n if obs.n is not None else np.full(len(obs.z), np.nan)
    for vi_old, z_val, se_val, eaf_val, n_val in zip(
        obs.variant_index.tolist(),
        obs.z.tolist(),
        obs.se.tolist(),
        obs.eaf.tolist(),
        n.tolist(),
        strict=True,
    ):
        alid = key_of(vi_old)
        if alid is None:
            continue
        obs_alid_to_z[alid] = float(z_val)
        obs_alid_to_se[alid] = float(se_val)
        obs_alid_to_eaf[alid] = float(eaf_val)
        obs_alid_to_n[alid] = float(n_val)
    return _ObservedAlidMaps(
        z_by_alid=obs_alid_to_z,
        se_by_alid=obs_alid_to_se,
        eaf_by_alid=obs_alid_to_eaf,
        n_by_alid=None if obs.n is None else obs_alid_to_n,
    )


def _open_source_sequence(src: Path) -> CsrReader:
    """The source release's association sequence, read through the Association
    Reader: every Analysis completion reads meets the presence rule (ADR 0070)."""
    return CsrReader.open(src, source=f"complete-ragged's source {src}")


def _source_floors(
    src: Path, genome: CompletionGenome | None, n_workers: int = 1
) -> ObservedMafFloors | None:
    """A 0.4.0 completion's observed MAF floors: the ones its source's `analyses.tsv`
    records (#568), or, for a source built before #568, the ones derived over its sequence
    (`sequence_floors`, #565); None for a 0.3 completion, which has no floor."""
    if genome is None:
        return None
    analyses = read_analysis_records(src / "analyses.tsv")
    recorded = recorded_floors(analyses)
    if recorded is not None:
        return recorded
    return sequence_floors(partial(_open_source_sequence, src),
                           [a.analysis_id for a in analyses], n_workers)


def _source_observations(
    src: Path, genome: CompletionGenome | None, n_workers: int
) -> tuple[ObservedMafFloors, dict[int, float]] | None:
    """A 0.4.0 completion's floors (`_source_floors`) and each Analysis's largest stored N
    (`sequence_largest_sample_sizes`, across ``n_workers``), derived once, at its start, for
    its checkpoint to bind; None for a 0.3 completion."""
    floors = _source_floors(src, genome, n_workers)
    if floors is None:
        return None
    return floors, sequence_largest_sample_sizes(src, n_workers=n_workers)


def _checkpointed_observations(
    params: dict[str, Any], src: Path, genome: CompletionGenome | None
) -> tuple[ObservedMafFloors, dict[int, float]] | None:
    """The floors and largest N a 0.4.0 checkpoint binds, read back, never derived again
    (`checkpoint.checkpointed_observations`, spec §12.1, #599): a checkpoint binding either
    not at all is refused by name. None for a 0.3 completion's."""
    if genome is None:
        return None
    ids = [a.analysis_id for a in read_analysis_records(src / "analyses.tsv")]
    return checkpoint.checkpointed_observations(params, ids)


def _block_source_keys(
    axis: AnyVariantAxis, block_keys: list[str | None],
) -> list[str] | dict[int, str]:
    """A CPRA worker needs only the source indices its panel block names."""
    if not axis.keys_are_cpra:
        return [v.key for v in source_records(axis, cpra=False)]
    keys = [key for key in block_keys if key is not None]
    rows = axis.alid_index.search(keys).tolist()
    return {int(row): key for row, key in zip(rows, keys, strict=True) if row >= 0}


def _make_reader(task: _BlockTask):
    """ragged's half of the ``run_block`` seam: read one Analysis's observed
    z/se at a time from its CSR row, since (unlike dense's `gwas`-coverage
    matrix) only the Analyses this task was assigned even have a cis window
    touching this block.

    A 0.4.0 completion of a source with an `n` plane also reads each tag's source N,
    which the kernel fits on the reference-N scale by (epic #556, ruling 3); a tag whose
    N the plane holds missing is given the Analysis's reference N, as a source without
    a plane gives every tag, since the kernel refuses a tag with no N; each (Analysis,
    block) that substitutes logs how many tags it gave the reference N while preparing
    the fit, so a stand-in N is never silent. That counts substitutions, not fits: the
    kernel may still skip the block (fewer than `impute.min_observed_points` tags). A 0.3
    completion fits the observed Z and is given no N.
    """

    def make_reader(block, canonical_alids: list[str | None]):
        source = _open_source_sequence(task.source_path)
        with closing(open_store(task.source_path).variant_axis(aliases=False)) as axis:
            src_alids = _block_source_keys(axis, canonical_alids)

        def dense(by_alid: dict[str, float]) -> np.ndarray:
            return np.array(
                [by_alid.get(a, np.nan) if a is not None else np.nan for a in canonical_alids],
                dtype=np.float64,
            )

        def read(ai: int) -> ObservedRead:
            obs = source.read(Cells.analysis(ai), expect_spaces=source.spaces)
            observed = _observed_alid_maps(obs, src_alids)
            z_dense, se_dense = dense(observed.z_by_alid), dense(observed.se_by_alid)
            if task.scoring is None or observed.n_by_alid is None:
                return z_dense, se_dense
            return read_with_sample_sizes(
                ai, block.block_id, (z_dense, se_dense, dense(observed.n_by_alid)),
                task.scoring.reference_n, log,
            )

        return task.analysis_indices, read

    return make_reader


def _outside(task: _BlockTask, analysis: int, positions: np.ndarray) -> np.ndarray:
    """The block's rows outside the Analysis's regions (issue #430), by position: the
    fit still sees every observation in the block, and the checkpoint's fills and
    `completion_quality` counts hold only the rows the Analysis is given. A panel row
    no ALID names is never one of those rows, inside or outside a region."""
    return ~inside(task.regions[analysis], task.chromosome, positions)


def _run_block(task: _BlockTask) -> checkpoint.BlockCompletionResult | None:
    """Complete one LD block for the Analyses one of whose regions it overlaps."""
    prepared = None if task.prepared_path is None else read_prepared_block(task.prepared_path)
    regional = None if prepared is None else block_region_positions(prepared)
    reader = _make_reader(task)
    if task.placement is not None:
        reader = read_as_planned(task.placement, reader)
    result = run_block(
        task.tsv_path, task.thresh, task.min_cor, task.region_cap_bp, reader,
        ceded=lambda analysis: task.ceded.get(analysis, frozenset()),
        outside=lambda analysis, positions: _outside(
            task, analysis, positions if regional is None else regional
        ),
        prepared=prepared, panel=task.panel, scoring=task.scoring, skips="cells",
    )
    if result is None:
        return None
    checkpoint.write_block_checkpoint(
        task.checkpoint_path, result, format_version=_checkpoint_format(prepared is not None),
    )
    # Fills stay on disk (the checkpoint); the parent reads them back in Phase 3
    # (mirrors dense — see issue 044).
    return checkpoint.BlockCompletionResult(block_id=result.block_id, quality_rows=[])


# ── Public entry points ─────────────────────────────────────────────────────


def complete_ragged_store(
    source_path: str | Path,
    dest_path: str | Path,
    panel: PanelSource,
    options: CompletionOptions = DEFAULT_OPTIONS,
    *,
    cis_window_bp: int = 1_000_000,
    impute_analysis_ids: set[str] | None = None,
    region_cap_bp: int | None = REGION_CAP_BP,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
) -> CompletionResult:
    """Produce a Reference-Completed Store Release from an observed-only ragged store.

    source_path: existing observed-only ragged store.
    dest_path:   new store directory to create.
    panel:       the LD panel to read (`PanelSource`); only the blocks that overlap an
                 Analysis's regions are read.
    options:     the tuning of the run (`CompletionOptions`); `cis_window_bp` is the
                 ragged-only one, passed beside it.
    impute_analysis_ids: if given, only these analyses are imputed (the
        ancestry-match filter, ADR 0028); others are carried through
        observed-only. ``None`` auto-derives the filter from the source's
        ``assigned_ancestry`` column when present, imputing every analysis
        when it is not (no behaviour change for sources with no ancestry
        information).
    The regions are the source's `regions.tsv` (`completion.regions`, issue #430).
    byte_genome and dbsnp are the two reference inputs required for a 0.4.0 source.
    They verify the source's sequence and reuse the source's derived naming table.
    """
    src, dst = Path(source_path), Path(dest_path)
    manifest = StoreManifest.load(src)
    with completion_genome(manifest, byte_genome, source=f"source release {src}") as genome:
        naming = completion_dbsnp(manifest, genome, dbsnp, layout="Ragged")
        return _start_completion(
            src, dst, panel, options, cis_window_bp, impute_analysis_ids, region_cap_bp,
            genome, naming,
        )


@dataclass(frozen=True)
class _CpraRun:
    genome: CompletionGenome
    naming: BuildDbsnp
    panel: PanelInputs
    #: Each Analysis's observed MAF floor, which the checkpoint binds (#565).
    floors: ObservedMafFloors
    #: Each Analysis's largest stored N by `analysis_index`, its reference N where it keeps
    #: per-variant N (#587): derived once, at the start, and bound in the checkpoint, which
    #: a resume reads it back from (`LARGEST_N_KEY`, #599).
    largest: dict[int, float]


def _cpra_run(
    checkpoint_dir: Path, ld_dir: Path, ancestry: str,
    genome: CompletionGenome | None, naming: BuildDbsnp | None,
    observations: tuple[ObservedMafFloors, dict[int, float]] | None, *, resume: bool = False,
) -> _CpraRun | None:
    if genome is None:
        return None
    assert naming is not None and observations is not None
    version = checkpoint.checked_panel_version(
        checkpoint_dir, ld_dir, ancestry, cpra=True, require_attestation=resume,
    )
    return _CpraRun(genome, naming, version, *observations)


def _start_completion(
    src: Path, dst: Path, panel: PanelSource, options: CompletionOptions,
    cis_window_bp: int, impute_analysis_ids: set[str] | None, region_cap_bp: int | None,
    genome: CompletionGenome | None, naming: BuildDbsnp | None,
) -> CompletionResult:
    """Check resources before claiming the destination or discarding an older checkpoint."""
    ld_dir, ancestry = Path(panel.path).resolve(), panel.ancestry
    manifest, _ = _open_source(src)
    table, impute_analysis_ids, resolved = _check_completion_inputs(
        src, ld_dir, ancestry, cis_window_bp, impute_analysis_ids
    )
    observations = _source_observations(src, genome, options.n_workers)
    floors, largest = (None, None) if observations is None else observations
    build_params = {
        "source_path": str(src.resolve()),
        "dest_path": str(dst.resolve()),
        "ld_dir": str(ld_dir),
        "ancestry": ancestry,
        "cis_window_bp": cis_window_bp,
        "min_cor": options.min_cor,
        "thresh": options.thresh,
        "release_id": options.release_id,
        "impute_analysis_ids": None if impute_analysis_ids is None else sorted(impute_analysis_ids),
        "region_cap_bp": region_cap_bp,
        **_region_params(table),
        **checkpoint.cpra_checkpoint_inputs(
            src, manifest, genome, src / "analyses.tsv", floors, largest
        ),
        **dbsnp_checkpoint_inputs(naming),
    }
    checkpoint_dir = checkpoint.checkpoint_dir_for(dst)
    checkpoint.require_fresh_destination(
        dst, checkpoint_dir, options.overwrite, "resume_ragged_completion()"
    )
    cpra = _cpra_run(checkpoint_dir, ld_dir, ancestry, genome, naming, observations)
    with (nullcontext() if cpra is None else bound_panel_inputs(cpra.panel)):
        identity = checkpoint.start_checkpoint(
            checkpoint_dir, build_params, panel, genome=genome, read_from=ld_dir
        )
        result = _run_completion(
            src, dst, ld_dir, ancestry=ancestry, cis_window_bp=cis_window_bp, options=options,
            checkpoint_dir=checkpoint_dir, impute_analysis_ids=impute_analysis_ids,
            region_cap_bp=region_cap_bp, regions=resolved, cpra=cpra, opened=identity.opened,
        )
    shutil.rmtree(checkpoint_dir)
    return result


def resume_ragged_completion(
    checkpoint_dir: str | Path,
    *,
    n_workers: int = 1,
) -> CompletionResult:
    """Resume an interrupted complete_ragged_store() run.

    Takes only the checkpoint directory path -- all other build parameters
    are loaded from the build_params.json written on the first run, so a
    resumed run can never silently apply a different parameter set than the
    one its existing per-block checkpoints were computed under. Phase 1 (the
    union variant axis and block/Analysis mapping) is cheap and re-derived
    deterministically from source_path/ld_dir/cis_window_bp; only Phase 2's
    per-block results need to survive on disk to make resume skip work.
    """
    checkpoint_dir = Path(checkpoint_dir)
    params = checkpoint.read_checkpoint_params(checkpoint_dir)
    src, ld_dir = Path(params["source_path"]), Path(params["ld_dir"])
    manifest = StoreManifest.load(src)
    where = f"source release {src}"
    with completion_genome(manifest, params.get("byte_genome"), source=where) as genome:
        observations = _checkpointed_observations(params, src, genome)
        checkpoint.require_same_cpra_inputs(
            params, src, manifest, genome, src / "analyses.tsv",
            None if observations is None else observations[0],
        )
        naming = resume_completion_dbsnp(manifest, genome, params, layout="Ragged")
        result = _resume_checked(
            checkpoint_dir, params, src, ld_dir, genome, naming, n_workers, observations
        )
    shutil.rmtree(checkpoint_dir)
    return result


def _resume_checked(
    checkpoint_dir: Path, params: dict[str, Any], src: Path, ld_dir: Path,
    genome: CompletionGenome | None, naming: BuildDbsnp | None, n_workers: int,
    observations: tuple[ObservedMafFloors, dict[int, float]] | None,
) -> CompletionResult:
    _open_source(src)
    impute_ids = params.get("impute_analysis_ids")
    impute_ids = set(impute_ids) if impute_ids is not None else None
    regions = _resolve_regions(
        src, _resumed_regions(checkpoint_dir, params), params["cis_window_bp"], impute_ids,
    )
    with checkpoint.record_panel_changes(checkpoint_dir):
        cpra = _cpra_run(
            checkpoint_dir, ld_dir, params["ancestry"], genome, naming, observations,
            resume=bool(params.get("ld_panel_digest")),
        )
        with (nullcontext() if cpra is None else bound_panel_inputs(cpra.panel)):
            identity = checkpoint.require_same_panel(checkpoint_dir, params, genome=genome)
            return _run_completion(
                src, Path(params["dest_path"]), ld_dir,
                ancestry=params["ancestry"], cis_window_bp=params["cis_window_bp"],
                options=checkpoint.checkpoint_options(params, n_workers),
                checkpoint_dir=checkpoint_dir, impute_analysis_ids=impute_ids,
                region_cap_bp=params.get("region_cap_bp"), regions=regions, cpra=cpra,
                opened=identity.opened,
            )


def _region_params(table: RegionTable | None) -> dict[str, str | None]:
    """The region table's build parameters: its path, and the SHA-256 the source's
    manifest declares for it, which `read_store_regions` has held the file to. Recorded,
    null included, so a resume knows the rule (issue #430) its checkpoints were written
    under, and refuses one that predates it (`_resumed_regions`)."""
    if table is None:
        return {"regions": None, "regions_sha256": None}
    return {"regions": str(table.path.resolve()), "regions_sha256": table.sha256}


def _resumed_regions(checkpoint_dir: Path, params: dict[str, Any]) -> RegionTable | None:
    """The source's `regions.tsv` a resumed completion's checkpoints were written against.

    Refused when the checkpoint predates the region rule (issue #430), whose blocks
    were filled whole, or when the SHA-256 the source's manifest declares has changed
    since, or the table been added or removed: either would land fills one table chose
    beside rows another one chose.
    """
    if "regions" not in params:
        raise ValueError(
            f"{checkpoint_dir} was written by a complete-ragged that filled whole LD "
            "blocks, before completion was bounded to each Analysis's regions (issue "
            "#430); its block checkpoints cannot be resumed, so start the completion again"
        )
    table = read_store_regions(params["source_path"])
    if (None if table is None else table.sha256) != params["regions_sha256"]:
        raise ValueError(
            f"the source's {REGIONS_FILE} has changed since {checkpoint_dir} was written; "
            "its block checkpoints were filled inside the regions it held then"
        )
    return table


def _read_analyses_rows(store_path: Path) -> list[dict]:
    return [
        {"analysis_id": a.analysis_id, "assigned_ancestry": a.assigned_ancestry}
        for a in read_analysis_records(store_path / "analyses.tsv")
    ]


# ── Shared pipeline core ────────────────────────────────────────────────────

# The completion pipeline is one sequence of phases, each a module-level
# function that takes in what the phase before produced and hands on only what
# the phase after needs. `_run_completion` sequences the phases inside the
# staging context; a phase never reaches past its seam -- block discovery
# knows nothing of encodings, the CSR assembly nothing of checkpoint files it
# did not itself merge -- so the resume, counting, EAF and fail-loud rules
# stay next to the code that owns them rather than in one ~550-line core.


@dataclass
class _SourceState:
    """Everything read out of the observed-only source before any stage write:
    the variant axis, Analytical Metadata (ADR 0034) and the per-Analysis
    ancestry-match impute mask (ADR 0028)."""

    src: Path
    src_variants: list[SourceVariant]
    src_alids: list[str]
    src_analyses: list[Analysis]
    n_analyses: int
    impute_mask: np.ndarray | None
    cpra: bool = False
    #: The mask plane the completion writes (`completed_mask_plane`): `r2_pred` from 0.4.0.
    mask: str = "imputed"


@dataclass
class _BlockPlan:
    """Phase 1's LD-block discovery (ADR 0023, issue #430): each Analysis's
    regions and every block they overlap, each block's tsv path, chromosome,
    canonical panel ALIDs and their positions, and the panel ALIDs inside some
    Analysis's regions the source never held. Fills stay on disk in checkpoints;
    this is everything Phase 2 runs and Phase 3 resolves them against."""

    source: CsrReader
    state: _SourceState
    regions: dict[int, tuple[Region, ...]]
    analysis_to_blocks: dict[int, list[str]]
    block_to_tsv: dict[str, Path]
    block_to_analyses: dict[str, list[int]]
    block_chromosome: dict[str, str]
    block_canonical_alids: dict[str, list[str | None]]
    block_positions: dict[str, np.ndarray]
    new_alids: set[str]
    #: How the planned blocks placed their rows: the completion record's
    #: `panel_indels` and `panel_snvs_unplaced` (`PanelPlacement.record`).
    panel_placement: dict[str, dict[str, object]]
    #: Each block's end another planned block starts at (`shared_endpoints`).
    endpoints: dict[str, SharedEndpoint] = field(default_factory=dict)
    #: The `region_id` of each region no block overlaps (`RegionBlocks.uncovered`).
    uncovered: tuple[str, ...] = ()
    #: Per planned block's TSV, how the plan's read placed its rows (`BlockPlacement`).
    block_placement: dict[Path, BlockPlacement] = field(default_factory=dict)
    prepared_dir: Path | None = None
    #: A 0.4.0 completion's scoring of its fills (`ScoringPlan`), read before any block runs.
    scoring: ScoringPlan | None = None
    #: The inventory the gate verified, which every block is loaded with.
    panel: OpenedPanel | None = None

    def block_scoring(self, block_id: str) -> BlockScoring | None:
        """A 0.4.0 block task's scoring of the Analyses assigned the block (`ScoringPlan`)."""
        if self.scoring is None:
            return None
        return self.scoring.block(block_id, self.block_to_analyses[block_id])

    def ceded(self, block_id: str) -> dict[int, frozenset[str]]:
        """Per Analysis, the variants at ``block_id``'s end the next block owns.

        The block that starts at a shared endpoint owns it for an Analysis
        completed against both blocks. One completed against this block alone
        has no block after it there, so this block keeps its end, as a
        chromosome's last block does.
        """
        endpoint = self.endpoints.get(block_id)
        if endpoint is None:
            return {}
        return {
            analysis: endpoint.alids
            for analysis in self.block_to_analyses[block_id]
            if endpoint.following in self.analysis_to_blocks[analysis]
        }


@dataclass
class _MergedAxis:
    """The union variant axis in canonical order, plus the maps that translate
    source variant indices and new panel ALIDs into it."""

    variants: list[CanonicalVariant]
    new_variants: list[CanonicalVariant]
    new_alid_to_idx: dict[str, int]
    src_idx_remap: np.ndarray


@dataclass
class _AnalysisCompleted:
    """One Analysis's rows in the completed CSR, in variant-index order."""

    vi: np.ndarray
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    imp: np.ndarray
    n_imputed: int
    n_missing: int
    #: Each row's N (NaN where none), where the source has an `n` plane; else None.
    n: np.ndarray | None = None
    #: Each row's `r2_pred` code, for a 0.4.0 completion (spec §15.1); else None.
    r2: np.ndarray | None = None
    #: The block positions it holds no row at, as rarer in the panel than its observed
    #: MAF floor (#565, `_skipped_rows`), each counted once.
    n_below_floor: int = 0


@dataclass
class _CompletedCsr:
    """Phase 3's assembly output: the writer holding every completed Analysis,
    in Analysis order, and the imputed/missing totals the later phases report
    and store."""

    writer: RaggedCSRWriter
    #: Per Analysis, the imputed rows it holds once its conflicted fills are
    #: cleared, and the panel rows it holds no value at: what `analyses.tsv`
    #: declares (#362). The `completion_quality` rows' sums are more where two
    #: blocks attempt one row.
    imputed_by_analysis: np.ndarray
    missing_by_analysis: np.ndarray
    #: Per Analysis, the targets its blocks skipped below its observed MAF floor, each
    #: once (#565); None for a 0.3 completion.
    below_by_analysis: np.ndarray | None = None
    #: Per Analysis, the fills the checkpoint merge left missing for an SE above
    #: `float16`'s range (issue #338); set once the merge has run.
    left_missing: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    @property
    def total_imputed(self) -> int:
        return int(self.imputed_by_analysis.sum())

    @property
    def total_missing(self) -> int:
        return int(self.missing_by_analysis.sum())

    @property
    def left_out(self) -> LeftOut:
        """What this completion left out for an SE above `float16`'s range: the
        source rows the writer did not keep, and the fills the merge left missing.

        The merge left every such fill missing, so a fill the writer leaves out is
        one the merge did not judge -- refused, as `completion_quality` would then
        count an imputed row the release lacks."""
        imputed_at_write = self.writer.imputed_out_of_range
        if imputed_at_write.any():
            raise ValueError(
                f"complete-ragged: the writer left out {int(imputed_at_write.sum()):,} "
                "imputed row(s) for an SE above float16's range, which the checkpoint "
                "merge should have left missing"
            )
        return LeftOut.of(self.writer.se_out_of_range, self.left_missing)


@dataclass
class _EncodePlan:
    """The completed release's encoding (ADR 0038 §4) and the per-variant EAF
    data it adds: the panel reference for imputed cells and the carried
    baseline for observed ones (ADR 0037 §2/§4). A residual SE plane carries
    its source's `se_coefficients` too, never a refit (issue #301)."""

    encoding: StoreEncoding
    eaf_reference: np.ndarray | None
    out_baseline: np.ndarray | None
    se_coefficients: np.ndarray | None


def _check_completion_inputs(
    src: Path,
    ld_dir: str | Path,
    ancestry: str,
    cis_window_bp: int,
    impute_analysis_ids: set[str] | None,
) -> tuple[RegionTable | None, set[str] | None, dict[int, tuple[Region, ...]]]:
    """The refusals that need no side effect, run before any is taken: the
    source's region table, read and checked whole, and the Analyses to impute,
    derived from the source's ancestry (ADR 0028) when not given, each with its
    regions.

    Ahead of `require_fresh_destination`, which under `overwrite` deletes a
    previous checkpoint: a run that is going to be refused for its source, its
    panel or its regions must not first discard what an earlier run left.
    """
    _refuse_legacy_sample_size_source(src)
    check_panel_has_chromosomes(ld_dir, ancestry)
    table = read_store_regions(src)
    if impute_analysis_ids is None:
        impute_analysis_ids = derive_impute_analysis_ids(_read_analyses_rows(src), ancestry)
    resolved = _resolve_regions(src, table, cis_window_bp, impute_analysis_ids)
    return table, impute_analysis_ids, resolved


def _resolve_regions(
    src: Path, table: RegionTable | None, cis_window_bp: int, impute_analysis_ids: set[str] | None
) -> dict[int, tuple[Region, ...]]:
    """Each Analysis to impute's regions (`analysis_regions`), refusing what it refuses:
    a Store whose coverage is not `cis` with no table, an Analysis no region can be
    found for, and a table naming an Analysis the source lacks."""
    analyses, mask = _source_analyses(src, impute_analysis_ids)
    return analysis_regions(
        analyses, _imputable_indices(mask, len(analyses)), table, cis_window_bp,
        StoreManifest.load(src).association_coverage,
    )


def _refuse_legacy_sample_size_source(src: Path) -> None:
    """Refuse a 0.3-series source carrying a per-association sample-size plane (ADR 0067).

    A 0.3 completion rewrites the whole CSR from decoded `z`/`se`/`eaf` and its writers
    are unchanged (spec §15.1): it does not carry N through, so a plane would be dropped
    while its Analyses still declared variant-level N. Carrying N, and fitting each tag at
    its own N, is 0.4.0's (epic #556). Refused by name, before any destination or
    checkpoint exists.
    """
    manifest = StoreManifest.load(src)
    if manifest.encoding.n is not None and not carries_cpra(manifest.format_version):
        raise ValueError(
            f"source release {src} carries a per-association sample-size plane "
            f"(data.zarr/ragged/n) at format {manifest.format_version}; Ragged completion "
            "carries N through from format 0.4.0 only, and a 0.3 completion would drop it "
            "(ADR 0067)"
        )


def _open_source(src: Path) -> tuple[StoreManifest, str]:
    """Open the observed-only source and refuse a format this build cannot
    write, or a stamp its features do not give, before any of the work (ADR 0038
    §4, spec §21.3). A 0.4.0 source with a per-association `n` plane (ADR 0067) is
    completed: its observed rows keep their N, and its imputed rows hold none; a 0.3
    one is refused (`_refuse_legacy_sample_size_source`)."""
    _refuse_legacy_sample_size_source(src)
    source = open_store(src)
    manifest = source.manifest
    if manifest.primary_layout is not PrimaryStorageLayout.RAGGED:
        raise ValueError(f"source release {src} is not Ragged")
    if manifest.completion_state is not CompletionState.OBSERVED_ONLY:
        raise ValueError(f"source release {src} is not Observed-Only")
    # See the dense path: refused before the work, not after it (ADR 0038 §4).
    source_format_version = check_format_version_stamp(
        check_writable_format_version(manifest.format_version, source=f"source release {src}"),
        carries_regions=manifest.regions is not None,
        source=f"source release {src}",
        carries_cpra_normal_form=declares_cpra_normal_form(manifest),
    )
    print(f"Source store: {manifest.store_id} / {manifest.release_id}")
    print(f"  completion_state: {manifest.completion_state}")
    return manifest, source_format_version


def _read_source_state(
    src: Path, impute_analysis_ids: set[str] | None, *, cpra: bool = False,
    mask: str = "imputed",
) -> _SourceState:
    """Phase 1 read: the source's variant axis and Analytical Metadata (ADR
    0034), and the per-Analysis ancestry-match impute mask derived from it."""
    with closing(open_store(src).variant_axis(aliases=False)) as axis:
        src_variants = list(source_records(axis, cpra=cpra))
    src_alids = [v.key for v in src_variants]

    src_analyses, impute_mask = _source_analyses(src, impute_analysis_ids)
    n_analyses = len(src_analyses)
    print(f"Source: {len(src_alids):,} variants, {n_analyses:,} analyses")
    if impute_mask is not None:
        n_match = int(impute_mask.sum())
        print(f"Ancestry-match filter: imputing {n_match:,}/{n_analyses:,} analyses")

    return _SourceState(
        src=src,
        src_variants=src_variants,
        src_alids=src_alids,
        src_analyses=src_analyses,
        n_analyses=n_analyses,
        impute_mask=impute_mask,
        cpra=cpra,
        mask=mask,
    )


def _source_analyses(
    src: Path, impute_analysis_ids: set[str] | None
) -> tuple[list[Analysis], np.ndarray | None]:
    """The source's Analyses in `analysis_index` order, and the ancestry-match
    impute mask derived from them (ADR 0028).

    analyses.tsv is the sole source of truth for Analytical Metadata (ADR 0034,
    issue #69) -- including each Analysis's Trait genomic position, so the
    region derivation reads it directly rather than through a second,
    independently-shaped position file."""
    analyses = sorted(
        read_analysis_records(src / "analyses.tsv"), key=lambda a: int(a.analysis_index)
    )
    return analyses, ancestry_impute_mask(analyses, impute_analysis_ids)


def _imputable_indices(impute_mask: np.ndarray | None, n_analyses: int) -> list[int]:
    """Every Analysis, or -- under the ancestry-match filter (ADR 0028) --
    only those the filter admits. The others are left observed-only: Phase 3's
    pass-through path carries them through unchanged, so they never enter the
    block maps at all."""
    return [i for i in range(n_analyses) if impute_mask is None or bool(impute_mask[i])]


def _imputable_analyses(state: _SourceState) -> list[tuple[int, Analysis]]:
    """`_imputable_indices` of the source state, with their Analyses."""
    return [
        (i, state.src_analyses[i])
        for i in _imputable_indices(state.impute_mask, state.n_analyses)
    ]


def _new_panel_alids(alids: list[str | None], source_alids: set[str]) -> set[str]:
    """The panel ALIDs among `alids` the source release never held."""
    return {a for a in alids if a is not None and a not in source_alids}


def _scan_block_maps(
    state: _SourceState,
    source: CsrReader,
    regions: dict[int, tuple[Region, ...]],
    blocks_of: dict[int, list[LDBlock]],
    ld_dir: Path,
    ancestry: str,
    indel_reference: PanelIndelReference | None,
    *,
    native: bool,
) -> _BlockPlan:
    """Map every imputable Analysis to the LD blocks its regions overlap and build
    the `_BlockPlan` Phase 2 runs and Phase 3 resolves: the block -> Analysis
    map, each block's tsv path, canonical panel ALIDs and positions, and the
    union of panel ALIDs inside some Analysis's regions the source never held.
    A panel variant outside every region is no row of any Analysis, so it is
    not added to the axis."""
    block_to_tsv: dict[str, Path] = {}
    block_to_analyses: dict[str, list[int]] = {}
    block_chromosome: dict[str, str] = {}
    block_canonical_alids: dict[str, list[str | None]] = {}
    block_positions: dict[str, np.ndarray] = {}
    analysis_to_blocks: dict[int, list[str]] = {}
    planned: list[LDBlock] = []
    placement = PanelPlacement(cpra=state.cpra, native=native)

    for i, _a in _imputable_analyses(state):
        blocks = blocks_of.get(i, [])
        analysis_to_blocks[i] = [b.block_id for b in blocks]
        for block in blocks:
            block_to_analyses.setdefault(block.block_id, []).append(i)
            if block.block_id in block_to_tsv:
                continue
            block_to_tsv[block.block_id] = block.tsv_path
            block_chromosome[block.block_id] = block.chrom
            block_canonical_alids[block.block_id] = block.alids
            block_positions[block.block_id] = block_region_positions(block)
            planned.append(block)
            placement.add(block)

    return _BlockPlan(
        source=source,
        state=state,
        regions=regions,
        analysis_to_blocks=analysis_to_blocks,
        block_to_tsv=block_to_tsv,
        block_to_analyses=block_to_analyses,
        block_chromosome=block_chromosome,
        block_canonical_alids=block_canonical_alids,
        block_positions=block_positions,
        new_alids=_region_panel_alids(
            state, regions, block_to_analyses, block_chromosome,
            block_canonical_alids, block_positions,
        ),
        endpoints=shared_endpoints(planned),
        block_placement=placement.blocks,
        panel_placement=_logged_placement(placement, ld_dir, ancestry, indel_reference),
    )


def _logged_placement(
    placement: PanelPlacement, ld_dir: Path, ancestry: str,
    indel_reference: PanelIndelReference | None,
) -> dict[str, dict[str, object]]:
    placement.log(ld_dir, ancestry)
    return placement.record(indel_reference)


def _region_panel_alids(
    state: _SourceState,
    regions: dict[int, tuple[Region, ...]],
    block_to_analyses: dict[str, list[int]],
    block_chromosome: dict[str, str],
    block_canonical_alids: dict[str, list[str | None]],
    block_positions: dict[str, np.ndarray],
) -> set[str]:
    """The panel ALIDs the source never held that lie inside a region of an
    Analysis completed against their block: the variants completion adds."""
    source_alids = set(state.src_alids)
    new_alids: set[str] = set()
    for block_id, analyses in block_to_analyses.items():
        held = inside(
            [r for i in analyses for r in regions[i]],
            block_chromosome[block_id], block_positions[block_id],
        )
        alids = block_canonical_alids[block_id]
        new_alids.update(_new_panel_alids(
            [a for a, kept in zip(alids, held.tolist(), strict=True) if kept], source_alids
        ))
    return new_alids


def _plan_blocks(
    state: _SourceState, ld_dir: Path, ancestry: str, regions: dict[int, tuple[Region, ...]],
    genome: CompletionGenome | None, prepared_dir: Path | None, opened: OpenedPanel | None,
) -> _BlockPlan:
    """Phase 1: the LD blocks each imputable Analysis's regions overlap
    (`completion.regions`, issue #430), and the plan Phase 2 runs and Phase 3
    resolves. An Analysis with no region is carried Observed-Only. ``opened`` is the inventory
    the gate verified: every block loads with it, and the record says the panel is CPRA-native
    from it though no block is read."""
    native = opened is not None and opened.provenance is not None
    source = _open_source_sequence(state.src)
    n_imputable = len(_imputable_analyses(state))
    kinds = [r.kind for held in regions.values() for r in held]
    print(
        f"Regions: {kinds.count('cis'):,} cis and {kinds.count('significant_trans'):,} "
        f"significant trans, over {len(regions):,} of {n_imputable:,} analyses to "
        f"impute; {n_imputable - len(regions):,} have none and are carried observed-only"
    )
    print("Scanning the LD blocks the regions overlap + new panel variants...")
    reference = nullcontext() if genome is None else open_panel_indel_reference(ld_dir / ancestry)
    with reference as indels:
        found = region_blocks(
            regions, ld_dir, ancestry, genome=None if genome is None else genome.handle,
            prepared_dir=prepared_dir, indel_reference=indels, panel=opened,
        )
        plan = _scan_block_maps(
            state, source, regions, found.blocks, ld_dir, ancestry, indels, native=native
        )
    plan.uncovered = tuple(r.region_id for r in found.uncovered)
    plan.prepared_dir = prepared_dir
    plan.panel = opened
    print(_uncovered_line(plan.uncovered))
    print(f"New LD panel variants: {len(plan.new_alids):,}")
    print(f"LD blocks touched: {len(plan.block_to_tsv):,}")
    return plan


def _sort_key(v: CanonicalVariant) -> tuple[Any, int, str, str]:
    return (chromosome_sort_key(v.chromosome), v.position, v.effect_allele, v.other_allele)


def _as_canonical(v: SourceVariant) -> CanonicalVariant:
    """A source axis row as a CanonicalVariant: the four fields the merged
    table is sorted and written by (a store axis is already canonical)."""
    return CanonicalVariant(
        chromosome=v.chromosome,
        position=v.position,
        effect_allele=v.first_allele,
        other_allele=v.second_allele,
    )


def _merged_axis(state: _SourceState, new_alids: set[str]) -> _MergedAxis:
    """Merge the new panel ALIDs into the source axis: canonicalise
    (`panel_variant`), drop any that collide with source variants, sort under
    the store's key, and build the maps that translate source variant indices
    and panel ALIDs into the union."""
    source_alids = set(state.src_alids)
    new_variants: list[CanonicalVariant] = []
    for alid in new_alids:
        variant = panel_key_variant(alid, cpra=state.cpra)
        if variant is not None and variant.alid not in source_alids:
            new_variants.append(variant)
    new_variants.sort(key=_sort_key)
    variants = sorted(
        [_as_canonical(v) for v in state.src_variants] + new_variants, key=_sort_key
    )
    print(f"Merged variant table: {len(variants):,} variants")

    new_alid_to_idx = {v.alid: i for i, v in enumerate(variants)}
    src_idx_remap = np.zeros(len(state.src_alids), dtype=np.int64)
    for v in state.src_variants:
        src_idx_remap[v.variant_index] = new_alid_to_idx[v.key]
    return _MergedAxis(
        variants=variants,
        new_variants=new_variants,
        new_alid_to_idx=new_alid_to_idx,
        src_idx_remap=src_idx_remap,
    )


def _write_variant_axis(
    store_path: Path, state: _SourceState, axis: _MergedAxis, naming: BuildDbsnp | None,
) -> dict[str, Any] | None:
    """Write the final axis, preserving source keys and carrying legacy rsids."""
    print("Writing variants.tsv.gz...")
    rsids = {v.key: v.rsid for v in state.src_variants if v.rsid}
    sources = {v.key: v.source_key for v in state.src_variants}
    return write_variant_axis(
        store_path, axis.variants, rsids, [sources.get(v.alid) for v in axis.variants],
        series=axis_series(cpra=state.cpra), dbsnp=naming,
    )


def _checkpoint_format(cpra: bool) -> int:
    return checkpoint.CPRA_CHECKPOINT_FORMAT if cpra else checkpoint.CHECKPOINT_FORMAT


def _run_pending_blocks(
    plan: _BlockPlan,
    *,
    checkpoint_dir: Path,
    n_workers: int,
    min_cor: float,
    thresh: float,
    region_cap_bp: int | None,
) -> None:
    """Phase 2: complete the LD blocks whose checkpoints do not yet exist,
    across the process pool. Each block writes its own checkpoint; the parent
    keeps nothing per block, so an interrupted run resumes from disk (ADR
    0023, issue 044). Every task is planned, and a block the plan's scoring has
    no panel sample count for refused, before any runs."""
    print(
        f"Running reference completion across {len(plan.block_to_tsv):,} LD blocks "
        f"(n_workers={n_workers})..."
    )
    blocks_dir = checkpoint.checkpoint_blocks_dir(
        checkpoint_dir, format_version=_checkpoint_format(plan.state.cpra),
    )

    pending: list[_BlockTask] = []
    n_existing = 0
    for block_id, tsv_path in plan.block_to_tsv.items():
        ckpt_path = blocks_dir / f"{checkpoint.sanitize_block_id(block_id)}.npz"
        if ckpt_path.exists():
            n_existing += 1
        else:
            pending.append(
                _BlockTask(
                    tsv_path=tsv_path,
                    source_path=plan.state.src,
                    analysis_indices=plan.block_to_analyses[block_id],
                    min_cor=min_cor,
                    thresh=thresh,
                    region_cap_bp=region_cap_bp,
                    checkpoint_path=ckpt_path,
                    chromosome=plan.block_chromosome[block_id],
                    regions={i: plan.regions[i] for i in plan.block_to_analyses[block_id]},
                    placement=(
                        plan.block_placement[tsv_path] if plan.prepared_dir is None else None
                    ),
                    ceded=plan.ceded(block_id),
                    prepared_path=None if plan.prepared_dir is None else prepared_block_path(
                        plan.prepared_dir, tsv_path
                    ),
                    scoring=plan.block_scoring(block_id),
                    panel=plan.panel if plan.prepared_dir is None else None,
                    rows=len(plan.block_canonical_alids.get(block_id, ())),
                )
            )

    if pending:
        print(f"  {n_existing:,} blocks already checkpointed, {len(pending):,} remaining")

    run_block_tasks(
        pending, n_workers, _run_block,
        task_bytes=lambda task: block_bytes(task.rows, len(task.analysis_indices)),
    )


#: Fill records one Analysis batch's shard aims to hold: 2**28 records is 4 GiB,
#: read whole when the batch is assembled. A batch never splits an Analysis, so
#: one completed against more cells than this is a batch of its own. The shard
#: pass files each checkpoint's records one batch at a time, so its cost grows
#: with the number of batches: OGS-00006's 10.5B cells make about 39 of these.
_FILL_BATCH_CELLS = 1 << 28


@dataclass(frozen=True)
class _BlockRows:
    """One planned block's panel variants the merged axis holds, in block order:
    their merged-axis rows and their positions."""

    chromosome: str
    rows: np.ndarray
    positions: np.ndarray


def _block_rows(plan: _BlockPlan, axis: _MergedAxis) -> dict[str, _BlockRows]:
    """Each planned block's positions as merged-axis rows: the ALIDs the merged
    axis holds, in block order. An ALID it does not hold is no row of the
    completed Analysis, as before (`_merged_axis` drops what it cannot orient,
    and `_scan_block_maps` adds none outside every region)."""
    lookup = axis.new_alid_to_idx
    out: dict[str, _BlockRows] = {}
    for block_id, alids in plan.block_canonical_alids.items():
        held = [
            (k, lookup[alid]) for k, alid in enumerate(alids) if alid is not None and alid in lookup
        ]
        at = np.array([k for k, _row in held], dtype=np.int64)
        out[block_id] = _BlockRows(
            plan.block_chromosome[block_id],
            np.array([row for _k, row in held], dtype=np.int64),
            plan.block_positions[block_id][at],
        )
    return out


def _region_rows(plan: _BlockPlan, block_rows: dict[str, _BlockRows], ai: int) -> list[np.ndarray]:
    """One Analysis's merged-axis rows in each block it is completed against,
    inside its regions: the rows Phase 2 filled and counted for it, and the
    only ones completion gives it (issue #430)."""
    out = []
    for block_id in plan.analysis_to_blocks.get(ai, []):
        block = block_rows[block_id]
        out.append(block.rows[inside(plan.regions[ai], block.chromosome, block.positions)])
    return out


def _analysis_cells(plan: _BlockPlan, block_rows: dict[str, _BlockRows]) -> np.ndarray:
    """Each Analysis's block positions inside its regions: the most fills it can
    have, and the most rows completion adds to it."""
    return np.array(
        [
            sum(len(rows) for rows in _region_rows(plan, block_rows, ai))
            for ai in range(plan.state.n_analyses)
        ],
        dtype=np.int64,
    )


def _analysis_batches(
    plan: _BlockPlan,
    block_rows: dict[str, _BlockRows],
    budget: int = _FILL_BATCH_CELLS,
    cells: np.ndarray | None = None,
) -> np.ndarray:
    """Each Analysis's fill-shard batch: consecutive Analyses, as many as fit
    `budget` cells. An Analysis has at most one fill per position of each block
    it is completed against, so that count (`cells`) bounds its shard's records."""
    per_analysis = _analysis_cells(plan, block_rows) if cells is None else cells
    batch_of = np.zeros(plan.state.n_analyses, dtype=np.int64)
    batch, held = 0, 0
    for ai, count in enumerate(per_analysis.tolist()):
        if held and held + count > budget:
            batch, held = batch + 1, 0
        batch_of[ai] = batch
        held += count
    return batch_of


def _checkpoint_and_assemble(
    staged: StagedRelease,
    plan: _BlockPlan,
    axis: _MergedAxis,
    *,
    checkpoint_dir: Path,
    n_workers: int,
    min_cor: float,
    thresh: float,
    region_cap_bp: int | None,
    eaf_reference: np.ndarray | None,
) -> _CompletedCsr:
    """Phases 2-3 together: run the pending LD blocks, shard their checkpoints'
    fills by Analysis batch on disk (writing `completion_quality` as it goes)
    and assemble each Analysis from its batch's shard, into a writer of a
    completion whose imputed cells read `eaf_reference`. ADR 0030 keeps the
    fine-grained completion_quality table SQLite-only, so it is created here.

    The shard pass is Dense's (`fill_shards.shard_checkpoint_fills`), keyed by
    Analysis batch rather than row band, so neither the fills nor the completed
    rows of the whole Store are ever held at once (issue #424)."""
    print("Writing index.sqlite...")
    with closing(staged.index_connection()) as dst_db:
        create_completion_quality_table(dst_db, floored=plan.scoring is not None)
        dst_db.commit()

    _run_pending_blocks(
        plan, checkpoint_dir=checkpoint_dir, n_workers=n_workers, min_cor=min_cor,
        thresh=thresh, region_cap_bp=region_cap_bp,
    )
    print("Merging block results from checkpoints...")
    union = fill_shards.sorted_union_map(axis.new_alid_to_idx)
    block_rows = _block_rows(plan, axis)
    cells = _analysis_cells(plan, block_rows)
    batch_of = _analysis_batches(plan, block_rows, cells=cells)
    # No impute_mask here: Phase 1 is where the ancestry-match filter applies
    # (ADR 0028), since an Analysis it excludes is given no block, so its
    # checkpoints hold neither fills nor completion_quality rows to drop.
    fill_shard_dir, quality_count, left_missing = fill_shards.shard_checkpoint_fills(
        checkpoint_dir / "blocks", staged, union, len(axis.variants),
        fill_shards.by_analysis_batch(batch_of), n_workers=n_workers,
        floored=plan.scoring is not None,
    )
    print(f"Wrote {quality_count:,} completion quality rows")
    if plan.scoring is not None:  # the cells the blocks skipped below a floor, by batch
        fill_shards.shard_checkpoint_skips(
            checkpoint_dir / "blocks", fill_shard_dir, union,
            fill_shards.by_analysis_batch(batch_of),
        )
    csr = _assemble_completed_csr(
        _Assembly(plan, axis, block_rows, eaf_reference), fill_shard_dir, batch_of,
        eaf_reference, n_workers=n_workers, added=cells,
    )
    shutil.rmtree(fill_shard_dir)
    print(f"Completion done: {csr.total_imputed:,} imputed, {csr.total_missing:,} missing")
    return replace(
        csr, left_missing=LeftOut.from_merge(left_missing, plan.state.n_analyses)
    )


@dataclass(frozen=True)
class _Assembly:
    """What assembling any Analysis reads: made by the parent before the write
    pool forks, and inherited by its workers rather than pickled
    (`ordered_map`'s ``shared``)."""

    plan: _BlockPlan
    axis: _MergedAxis
    block_rows: dict[str, _BlockRows]
    #: The panel's frequency of each axis variant, as an imputed cell stores it.
    eaf_reference: np.ndarray | None = None


#: An Analysis's worker holds a few masks and an `int64` position over the
#: whole merged axis, and per row of its Analysis its read and its completed
#: arrays. Measured on the OGS-00006 100-Analysis subset (11.5 M variants), its
#: workers held 122 MB private for a typical Analysis -- 10.6 bytes a variant --
#: and 264 MB for its largest, 6.69 M rows: 21 bytes a row more (#321). Each is
#: rounded up by half again, since a 0.2 s sample can miss a short peak; the
#: fork's floor beside them is `FORK_FLOOR_BYTES`, which `pool_workers` adds.
_ASSEMBLY_BYTES_PER_VARIANT = 16
_ASSEMBLY_BYTES_PER_ROW = 32


#: What the parent's writer holds for each completed row: its variant index,
#: z, SE and EAF, and its imputed flag (or `r2_pred` code).
_HELD_BYTES_PER_CELL = 17
#: What a row adds where the source has an `n` plane: its `uint32` N code. The
#: parent holds one completed Analysis until the writer takes it: twice the bytes
#: a row it holds, pickled and unpickled.
_HELD_N_BYTES_PER_CELL = 4


def _assembly_bytes(n_variants: int, max_rows: int) -> int:
    """Bytes one Analysis's worker holds for the largest Analysis, beside the
    fork's floor."""
    return _ASSEMBLY_BYTES_PER_VARIANT * n_variants + _ASSEMBLY_BYTES_PER_ROW * max_rows


def _complete_analysis(
    assembly: _Assembly, item: tuple[int, np.ndarray, np.ndarray]
) -> tuple[int, _AnalysisCompleted]:
    """One Analysis's index and completed rows, from its fills and the axis rows its blocks
    skipped below its observed MAF floor; runs in a write-pool worker."""
    ai, fills, skipped = item
    return ai, _completed_analysis(
        ai,
        source=assembly.plan.source,
        src_alids=assembly.plan.state.src_alids,
        axis=assembly.axis,
        reference=_region_rows(assembly.plan, assembly.block_rows, ai),
        fills=fills,
        mask=assembly.plan.state.mask,
        skipped=None if assembly.plan.scoring is None else skipped,
    )


def _analysis_fills(
    fill_shard_dir: Path, batch_of: np.ndarray
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Each Analysis in order with its fills and the axis rows its blocks skipped below its
    observed MAF floor (#565), one batch's shards read at a time."""
    no_fills = np.empty(0, dtype=fill_shards.FILL_RECORD_DTYPE)
    no_skips = np.empty(0, dtype=np.int64)
    for batch in range(int(batch_of[-1]) + 1 if len(batch_of) else 0):
        fills = _batch_fills(fill_shard_dir, batch)
        skips = _batch_skips(fill_shard_dir, batch)
        for ai in np.flatnonzero(batch_of == batch).tolist():
            yield ai, fills.pop(ai, no_fills), skips.pop(ai, no_skips)


def _batch_skips(fill_shard_dir: Path, batch: int) -> dict[int, np.ndarray]:
    """One batch's skipped axis rows, by Analysis."""
    records = fill_shards.read_skip_records(fill_shards.skip_shard_path(fill_shard_dir, batch))
    return {
        ai: rows["row"].astype(np.int64) for ai, rows in _by_analysis(records).items()
    }


def _batch_fills(fill_shard_dir: Path, batch: int) -> dict[int, np.ndarray]:
    """One batch shard's fill records, by Analysis, each in the order the
    checkpoints gave them (checkpoint order, then block order)."""
    shard = fill_shards.fill_shard_path(fill_shard_dir, batch)
    parts = list(fill_shards.iter_fill_records(shard))
    return _by_analysis(np.concatenate(parts)) if parts else {}


def _by_analysis(records: np.ndarray) -> dict[int, np.ndarray]:
    """``records`` grouped by their ``ai`` field, each Analysis's in the order ``records``
    holds them: one stable sort and a split, linear in the records whatever the number of
    Analyses (a scan per Analysis took 79 minutes on OGS-00027's skips, #565)."""
    if not len(records):
        return {}
    records = records[np.argsort(records["ai"], kind="stable")]
    analyses, starts = np.unique(records["ai"], return_index=True)
    ends = np.append(starts[1:], len(records))
    return {int(a): records[s:e] for a, s, e in zip(analyses, starts, ends, strict=True)}


def _assemble_completed_csr(
    assembly: _Assembly,
    fill_shard_dir: Path,
    batch_of: np.ndarray,
    eaf_reference: np.ndarray | None,
    *,
    n_workers: int,
    added: np.ndarray,
) -> _CompletedCsr:
    """Phase 3 assembly: each Analysis's completed rows -- remapped observed
    rows, its fills and its missing block positions, sorted by variant index --
    added to the writer in Analysis order, one batch's fill shard read at a
    time. The writer judges each Analysis whole (`storable`); as a completion's
    (`ReferenceCompletion`), it logs the SEs above `float16`'s range once, as
    it writes, naming every Analysis.

    The Analyses are completed across ``n_workers`` (#321), each reading its
    own source rows; the parent adds them to the writer in Analysis order, so
    the sequence, its offsets and every side table keyed on a flat position are
    the ones one worker writes. The writer holds every completed row by the
    end, at most the source's rows and the rows completion may add to each
    Analysis (``added``, `_analysis_cells`), and the pool is sized beside that."""
    print("Assembling completed CSR per analysis...")
    plan, axis = assembly.plan, assembly.axis
    analysis_ids = [a.analysis_id for a in plan.state.src_analyses]
    writer = RaggedCSRWriter(
        len(axis.variants),
        ReferenceCompletion(tuple(analysis_ids), eaf_reference, where="complete-ragged"),
    )
    workers = _assembly_workers(assembly, n_workers, added)
    imputed_by_analysis = np.zeros(plan.state.n_analyses, dtype=np.int64)
    missing_by_analysis = np.zeros(plan.state.n_analyses, dtype=np.int64)
    below_by_analysis = np.zeros(plan.state.n_analyses, dtype=np.int64)
    items = _analysis_fills(fill_shard_dir, batch_of)
    outcomes = ordered_map(_complete_analysis, items, workers, shared=assembly)
    for expected, (ai, completed) in enumerate(outcomes):
        if ai != expected:
            raise RuntimeError(f"Analysis {ai} arrived where Analysis {expected} belongs")
        writer.add_analysis(  # its source Store's cells and its fills: never standardised
            completed.vi, completed.z, completed.se, eaf=completed.eaf, n=completed.n,
            # A 0.4.0 completion stores its fills' scores in the mask's place (spec §15.1).
            imputed=completed.imp if completed.r2 is None else None, r2_code=completed.r2,
            where=f"complete-ragged, Analysis {analysis_ids[ai]}", phenotype_sd=PhenotypeSd.APPLIED,
        )
        imputed_by_analysis[ai] = completed.n_imputed
        missing_by_analysis[ai] = completed.n_missing
        below_by_analysis[ai] = completed.n_below_floor
        if (ai + 1) % 500 == 0:
            print(
                f"  {ai + 1:,} / {plan.state.n_analyses:,} analyses | "
                f"imputed {int(imputed_by_analysis.sum()):,} | "
                f"missing {int(missing_by_analysis.sum()):,}"
            )
    return _CompletedCsr(
        writer=writer, imputed_by_analysis=imputed_by_analysis,
        missing_by_analysis=missing_by_analysis,
        below_by_analysis=None if plan.scoring is None else below_by_analysis,
    )


def _assembly_workers(assembly: _Assembly, n_workers: int, added: np.ndarray) -> int:
    """The assembly pool's size: it holds every completed row by the end, at most
    the source's rows and what completion may add to each Analysis."""
    plan, axis = assembly.plan, assembly.axis
    largest = _largest_analysis(plan.source)
    held = _HELD_BYTES_PER_CELL + (
        _HELD_N_BYTES_PER_CELL if StoreManifest.load(plan.state.src).encoding.n else 0
    )
    return pool_workers(
        n_workers,
        _assembly_bytes(len(axis.variants), largest),
        what="Assembly",
        unit=f"completed Analysis over {len(axis.variants):,} variants",
        units=plan.state.n_analyses,
        parent_bytes=resident_bytes()
        + held * (_source_cells(plan.source) + int(added.sum())),
        result_bytes=2 * held * (largest + int(added.max(initial=0))),
    )


def _largest_analysis(source: CsrReader) -> int:
    """The most rows any one source Analysis holds."""
    offsets = np.asarray(source.structure.offsets, dtype=np.int64)
    return int(np.diff(offsets).max()) if len(offsets) > 1 else 0


def _source_cells(source: CsrReader) -> int:
    """Every row the source holds."""
    return int(source.structure.offsets[-1]) if len(source.structure.offsets) else 0


def _observed_rows(
    ai: int, source: CsrReader, src_alids: list[str], src_idx_remap: np.ndarray
) -> tuple[Associations, np.ndarray]:
    """One Analysis's observed rows, each variant's duplicates resolved by D5
    (`_admitted_observed`), and the merged-axis row of each.

    D1: the reader refuses a source cell the presence rule calls invalid,
    whatever completes the Analysis."""
    held = source.read(Cells.analysis(ai), expect_spaces=source.spaces)
    obs, found = _admitted_observed(held)
    _warn_observed_duplicates(ai, held, found, src_alids)
    return obs, src_idx_remap[np.asarray(obs.variant_index, dtype=np.int64)]


def _completed_analysis(
    ai: int,
    *,
    source: CsrReader,
    src_alids: list[str],
    axis: _MergedAxis,
    reference: list[np.ndarray],
    fills: np.ndarray,
    mask: str = "imputed",
    skipped: np.ndarray | None = None,
) -> _AnalysisCompleted:
    """One Analysis's completed rows over the merged axis, in variant order.

    Its rows are its block positions (`reference`, merged-axis rows of each
    block it is completed against, inside its regions) and its observed rows. An observed row is
    carried across untouched, a stored missing one too (ADR 0036), with its source N
    where the source has an `n` plane; a block
    position the source holds no row at takes its fill, an imputed cell whose
    frequency is deferred to `eaf_reference` (ADR 0037 §4), or stays a
    missing (NaN) row, unless its blocks skipped it below the Analysis's observed MAF floor
    (``skipped``, the axis rows they recorded, #565; None for a 0.3 completion). An
    Analysis no completable block touches is its source list, remapped.

    A 0.4.0 completion (``mask`` `r2_pred`, `completed_mask_plane`) gives each imputed row
    its fill's `r2_pred` code and every other row `R2_NONE` (spec §15.1); a 0.3 one keeps the
    `imputed` flags.
    """
    scored = mask == R2_PRED
    obs, obs_rows = _observed_rows(ai, source, src_alids, axis.src_idx_remap)
    in_reference, observed = _row_flags(reference, obs_rows, len(axis.variants))
    skipped = _skipped_rows(ai, skipped, in_reference, fills)
    in_reference[skipped] = False  # a row the source stored there is carried, as observed
    held = in_reference | observed
    rows = np.flatnonzero(held)
    z, se, eaf = (np.full(len(rows), np.nan, dtype=np.float32) for _ in range(3))
    at = np.searchsorted(rows, obs_rows)
    z[at], se[at], eaf[at] = obs.z, obs.se, obs.eaf
    imp = np.zeros(len(rows), dtype=np.uint8)
    r2 = np.full(len(rows), R2_NONE, dtype=np.uint8)
    if len(fills):
        landed, at_rows = _landed_fills(fills, in_reference & ~observed, held)
        _apply_fills(ai, z, se, imp, r2, fills[landed], at_rows, axis, scored=scored)
    n_imputed = int(np.count_nonzero(imp))
    return _AnalysisCompleted(
        vi=rows.astype(np.int32),
        z=z,
        se=se,
        eaf=eaf,
        imp=imp,
        n_imputed=n_imputed,
        n_missing=int(np.count_nonzero(in_reference[rows] & ~observed[rows])) - n_imputed,
        n=_carried_sample_sizes(obs, at, len(rows)),
        r2=r2 if scored else None,
        n_below_floor=len(skipped),
    )


def _landed_fills(
    fills: np.ndarray, unobserved: np.ndarray, held: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Which fills land, and the position of each that does among the Analysis's rows.

    A fill lands on a block position the source holds no row at (``unobserved``): never on
    an observed row, a stored missing one included, which is carried as it stands. Its
    position among the Analysis's rows (``held``) is a lookup over the axis, as
    `searchsorted` over millions of fills is not."""
    landed = unobserved[fills["row"]]
    position = np.cumsum(held) - 1
    return landed, position[fills["row"][landed]]


def _skipped_rows(
    ai: int, recorded: np.ndarray | None, positions: np.ndarray, fills: np.ndarray
) -> np.ndarray:
    """The axis rows Analysis ``ai``'s blocks skipped below its observed MAF floor
    (``recorded``, one per owning block, so a row two blocks own and skip is there twice),
    each once. Each must be one of its block positions (``positions``): one the source
    holds a missing row at is a target too, skipped, and that row is carried as it stands
    (ADR 0036, #565 fix round 2). None may hold a fill: a row one block filled and another
    skipped is a CPRA its blocks give conflicting panel frequencies, which is refused."""
    if recorded is None:
        return np.empty(0, dtype=np.int64)
    rows = np.unique(recorded)
    stray = rows[~positions[rows]]
    if len(stray):
        raise RuntimeError(
            f"Analysis {ai}: its blocks skipped axis row {int(stray[0]):,} below its observed "
            "MAF floor, which is not one of its block positions"
        )
    filled = rows[np.isin(rows, fills["row"])]
    if len(filled):
        raise RuntimeError(
            f"Analysis {ai}: axis row {int(filled[0]):,} is filled by one LD block and skipped "
            "below its observed MAF floor by another: its blocks give it conflicting panel "
            "frequencies"
        )
    return rows


def _row_flags(
    reference: list[np.ndarray], obs_rows: np.ndarray, n_variants: int
) -> tuple[np.ndarray, np.ndarray]:
    """Which merged-axis rows are the Analysis's block positions, and which its observed
    rows, as two masks over the axis."""
    in_reference = np.zeros(n_variants, dtype=bool)
    for rows_of_block in reference:
        in_reference[rows_of_block] = True
    observed = np.zeros(n_variants, dtype=bool)
    observed[obs_rows] = True
    return in_reference, observed


def _carried_sample_sizes(obs: Associations, at: np.ndarray, n_rows: int) -> np.ndarray | None:
    """Each completed row's N where the source has an `n` plane (ADR 0067): an observed
    row's source N exactly, NaN (the plane's missing code) on every other row, an imputed
    one included, which holds no N of its own (spec §15.1). None without a plane."""
    if obs.n is None:
        return None
    n = np.full(n_rows, np.nan, dtype=np.float64)
    n[at] = obs.n
    return n


def _apply_fills(
    ai: int,
    z: np.ndarray,
    se: np.ndarray,
    imp: np.ndarray,
    r2: np.ndarray,
    fills: np.ndarray,
    lr: np.ndarray,
    axis: _MergedAxis,
    *,
    scored: bool = False,
) -> None:
    """Land one Analysis's fills, at positions `lr` among its rows, on the
    rows the source holds no row at, by the shared duplicate rule (D5,
    `fill_shards.apply_fill_batch`): fills two blocks agree on are one, and
    fills they disagree on are all dropped, the cell left missing and every
    dropped fill logged (D8, `fill_shards.log_dropped`). A kept cell's score is
    its fills' code (`r2`): fills agree only when Z, SE and the code are all equal
    (`FillScores`), so a cell never holds one block's value under another's score.
    A 0.4.0 completion's (``scored``) fills are judged first (`FillScores.judged`): each
    carries a code from 1 to 254. A 0.3 completion's fills all carry `R2_NONE`, so the code
    never decides.

    All of the Analysis's fills are one batch, so the rule compares them all at
    once, as Ragged completion always did."""
    column = np.zeros(len(lr), dtype=np.int64)
    scores = (
        fill_shards.FillScores.judged(r2[:, None], fills, f"complete-ragged: Analysis {ai}")
        if scored else fill_shards.FillScores(r2[:, None], fills["r2_code"])
    )
    fill_shards.apply_fill_batch(
        z[:, None], se[:, None], imp[:, None], lr, column, fills["z"], fills["se"],
        scores=scores,
    )
    conflicted = imp == fill_shards.CONFLICTED
    r2[conflicted] = R2_NONE
    if not conflicted.any():
        return
    dropped = fills[conflicted[lr]]
    names = [axis.variants[int(row)].alid for row in dropped["row"].tolist()]
    log.warning(
        "Analysis %d: %d fill(s) at %d variant(s) disagree across LD blocks, so none is kept "
        "(duplicate_conflicting); first: %s",
        ai, len(dropped), int(conflicted.sum()), names[:5],
    )
    fill_shards.log_dropped("fill", (
        (ai, name, z, s) for name, z, s in zip(
            names, dropped["z"].tolist(), dropped["se"].tolist(), strict=True
        )
    ))
    fill_shards.clear_conflicted(z, se, imp, conflicted)


def _encode_plan(
    src: Path,
    ld_dir: Path,
    ancestry: str,
    manifest: StoreManifest,
    axis: _MergedAxis,
    n_analyses: int,
    plan: _BlockPlan,
) -> _EncodePlan:
    """The completed release's encoding: its source's plan, since completion
    writes into the source's arrays (ADR 0038 §4) -- with `eaf_reference`
    added when the panel has frequencies (ADR 0037 §4, issue #113), the
    source's EAF baseline carried across the variant remap (ADR 0037 §2) and,
    under a residual SE plan, the source's SE model (issue #301)."""
    # Asked for whatever the source declares, `absent` included: a release
    # whose Analyses reported no frequency still gains imputed cells, and
    # those cells have the panel's frequency (issue #113). It gets an
    # `eaf_reference` array and no `eaf` plane -- NaN on every observed
    # cell, the panel's value on every imputed one.
    eaf_reference = _panel_eaf(ld_dir, ancestry, axis, plan)
    encoding = manifest.encoding.with_eaf_reference(eaf_reference is not None)
    src_baseline = _source_eaf_baseline(src)
    out_baseline = None
    if src_baseline is not None:
        out_baseline = np.full(len(axis.variants), np.nan, dtype=np.float32)
        out_baseline[axis.src_idx_remap] = src_baseline
    return _EncodePlan(
        encoding=encoding,
        eaf_reference=eaf_reference,
        out_baseline=out_baseline,
        se_coefficients=(
            _source_se_coefficients(src, n_analyses) if encoding.se.is_residual else None
        ),
    )


def _panel_eaf(
    ld_dir: Path, ancestry: str, axis: _MergedAxis, plan: _BlockPlan,
) -> np.ndarray | None:
    directory = plan.prepared_dir
    if directory is None:
        return panel_reference_eaf(ld_dir, ancestry, axis.variants)
    snapshots = (prepared_block_path(directory, path) for path in plan.block_to_tsv.values())
    return available_reference_eaf(cpra_reference_eaf(axis.new_alid_to_idx, snapshots))


def _write_completed_zarr(
    staged: StagedRelease,
    encode_plan: _EncodePlan,
    csr: _CompletedCsr,
    analyses: list[Analysis],
    n_variants: int,
    n_workers: int = 1,
) -> dict[str, Any] | None:
    """Phase 4: write the completed CSR as the store's ragged zarr group, then
    its variant-centric index (ADR 0060). Returns the SE exception record of a
    residual plane, reported here (issue #301).

    Written through the builders' writer, region by region (issue #424), the
    regions across ``n_workers`` (#321), with the source's plan: completion
    writes into the source's arrays, so it encodes with the source's plan (ADR
    0038 §4), the one addition being
    `eaf_reference`. Observed frequencies only: an imputed cell's frequency is
    the panel's, stored once per variant and applied on read (ADR 0037 §4).
    The per-variant baseline travels with the values across the variant remap
    rather than being recomputed from them, so a value decoded from the source
    re-encodes to the same code.

    A residual SE plane is coded against the source's `se_coefficients`, never
    a refit (issue #301): a refit re-points every observed cell's code at a new
    model, which moved all 135,596 observed SEs of three Chen 2023 Analyses.
    Each observed cell is carried (`ReferenceCompletion`), so it decodes to exactly
    its source value, and an imputed cell outside the range is an exact
    exception. That may take an Analysis past the 2% budget; it is recorded and
    named, never met by a refit or a `float16` plane, either of which would
    move observed values.

    The index is rebuilt from the completed planes, never carried over from the
    observed source: the completion remaps the variant axis and adds imputed
    cells, so a copied index would answer with the source's rows.
    """
    print("Writing zarr CSR...")
    counts = csr.writer.flush_regions(
        staged.path,
        encode_plan.encoding,
        eaf_baseline=encode_plan.out_baseline,
        se_coefficients=encode_plan.se_coefficients,
        n_workers=n_workers,
    )
    se_exceptions = (
        None
        if counts is None
        else se_exception_record(counts, [analysis.analysis_id for analysis in analyses])
    )
    if se_exceptions is not None:
        report_se_exceptions(se_exceptions, where="complete-ragged")
    print("Building variant-centric index...")
    build_variant_index(staged.path, n_axis=n_variants, n_workers=n_workers)
    return se_exceptions


def _write_top_hits_and_analyses(
    staged: StagedRelease,
    state: _SourceState,
    encode_plan: _EncodePlan,
    *,
    ancestry: str,
    left_out: LeftOut,
    csr: _CompletedCsr,
    source_format_version: str,
    floors: ObservedMafFloors | None = None,
    scoring: ScoringPlan | None = None,
    n_workers: int = 1,
) -> list[Analysis]:
    """Phase 5 metadata: top-hit indexes built with the completed encoding, scanned across
    ``n_workers``,
    and analyses.tsv -- rollup from index.sqlite (ADR 0030), `eaf_scope` from
    what the release holds, completion columns refreshed,
    `n_missing_se_out_of_range` the source's plus what `left_out` counts (issue
    #338), and the source's pre-completion hit counts zeroed so add_hit_counts
    recomputes them; and the source's regions.tsv, carried unchanged
    (`_carry_regions`). A 0.4.0 completion (``floors``) records each completed Analysis's
    observed MAF floor and its blocks' skips below it (#565, `with_floor_columns`), and the
    reference N its fills were scaled to (#587, `reference_n_text`)."""
    ids = [a.analysis_id for a in state.src_analyses]
    log_se_out_of_range(left_out.total, ids, where="complete-ragged")
    carried = carried_counts(
        state.src_analyses, source_format_version, source=f"source release {state.src}"
    )
    print("Building top-hit indexes...")
    build_ragged_top_hit_indexes(
        staged.path, encoding=encode_plan.encoding, n_workers=n_workers)

    print("Writing analyses.tsv...")
    with staged.index_connection() as quality_db:
        # The rows the release holds, not the blocks' sums: a row two blocks attempt
        # is one row, and a fill they conflict on is none (#362).
        quality_rollup = completion_quality_rollup(
            quality_db, state.n_analyses,
            imputed=csr.imputed_by_analysis, missing=csr.missing_by_analysis,
        )
    carries_reference = encode_plan.eaf_reference is not None
    dst_analyses = reset_top_hit_counts(left_out.recorded(
        [
            _completed_record(
                a, i, quality_rollup[i], state.impute_mask is None or bool(state.impute_mask[i]),
                ancestry=ancestry, carries_reference=carries_reference, floors=floors,
                below=None if csr.below_by_analysis is None else int(csr.below_by_analysis[i]),
                reference_n=None if scoring is None else scoring.reference_n,
            )
            for i, a in enumerate(state.src_analyses)
        ],
        carried,
    ))
    write_analysis_records(
        staged.path / "analyses.tsv", top_hits.add_hit_counts(staged.path, dst_analyses)
    )
    _carry_regions(state.src, staged.path)
    return dst_analyses


def _completed_record(
    a: Analysis, i: int, rollup: Any, completed: bool, *, ancestry: str,
    carries_reference: bool, floors: ObservedMafFloors | None, below: int | None,
    reference_n: ReferenceSampleSizes | None = None,
) -> Analysis:
    """Analysis ``a``'s completion columns, refreshed from its quality ``rollup``."""
    return with_floor_columns(replace(
        a,
        completed_against=ancestry if completed else "",
        # An Analysis that gained imputed cells in a release carrying
        # reference EAF now stores a frequency for them, whatever its
        # source reported (ADR 0037 §4), so `eaf_scope` follows what
        # the release holds rather than being copied forward.
        eaf_scope=completed_eaf_scope(a, rollup, carries_reference),
        completion_median_pearson_r=rollup.median_pearson_r,
        completion_n_imputed_total=rollup.n_imputed_total,
        completion_n_missing_total=rollup.n_missing_total,
        completion_reference_n=reference_n_text(reference_n, i, completed),
    ), floors, i, below, completed)


def _carry_regions(src: Path, dst: Path) -> None:
    """The region table the source's manifest declares, carried into the completed Store
    byte for byte, so the entry its manifest carries forward (`completed_release_manifest`)
    still names it: the regions the Store was built with are what it was completed inside
    (issue #430)."""
    declared = StoreManifest.load(src).regions
    if declared is not None:
        shutil.copyfile(src / declared.path, dst / declared.path)


def _completed_manifest(
    manifest: StoreManifest,
    *,
    staged: StagedRelease,
    source_format_version: str,
    release_id: str | None,
    panel: PanelIdentity,
    ancestry: str,
    min_cor: float,
    thresh: float,
    cis_window_bp: int,
    axis: _MergedAxis,
    panel_placement: dict[str, dict[str, object]],
    csr: _CompletedCsr,
    encode_plan: _EncodePlan,
    se_exceptions: dict[str, Any] | None,
    genome: CompletionGenome | None,
    dbsnp: dict[str, Any] | None,
) -> StoreManifest:
    """Phase 6 finalization: the completed release's manifest, with its
    provenance recording what completion added to its source -- and, for a
    residual SE plane, each Analysis's exception share (issue #301)."""
    completed = completed_release_manifest(
        manifest,
        encoding=encode_plan.encoding,
        release_id=release_id,
        source_format_version=source_format_version,
        completion_provenance=build_completion_provenance(
            ancestry=ancestry,
            min_cor=min_cor,
            thresh=thresh,
            ld_panel=panel,
            n_variants_total=len(axis.variants),
            n_variants_new=len(axis.new_variants),
            cis_window_bp=cis_window_bp,
            n_imputed=csr.total_imputed,
            n_missing=csr.total_missing,
            **{SE_OUT_OF_RANGE_KEY: csr.left_out.provenance()},
            **panel_placement,
            **({} if genome is None else {"byte_genome": str(genome.path)}),
            **({} if se_exceptions is None else {"se_exceptions": se_exceptions}),
        ),
        by_variant=recorded_provenance(staged.path),
    )
    if genome is None:
        return completed
    if dbsnp is None:
        raise ValueError("the completed Ragged Variant Axis did not record dbSNP provenance")
    return replace(completed, provenance={**completed.provenance, "dbsnp": dbsnp})


def _uncovered_line(uncovered: tuple[str, ...]) -> str:
    """The regions completed nowhere, by count and `region_id`."""
    return (
        f"Regions overlapping no LD block of the panel, completed nowhere: {len(uncovered):,}"
        + (f" ({', '.join(uncovered)})" if uncovered else "")
    )


def _completion_result(
    dst: Path, state: _SourceState, axis: _MergedAxis, csr: _CompletedCsr, plan: _BlockPlan,
    analyses: list[Analysis],
) -> CompletionResult:
    result = CompletionResult(
        output_path=dst,
        n_variants=len(axis.variants),
        n_analyses=state.n_analyses,
        n_associations=csr.writer.n_associations,
        n_imputed=csr.total_imputed,
        n_missing=csr.total_missing,
        regions_without_block=plan.uncovered,
        n_below_floor=below_floor_total(analyses),
    )
    print(
        f"Reference completion complete: {result.n_variants:,} variants, "
        f"{result.n_analyses:,} analyses, {result.n_associations:,} associations "
        f"({result.n_imputed:,} imputed, {result.n_missing:,} missing"
        f"{below_floor_note(result.n_below_floor)})"
    )
    print(_uncovered_line(result.regions_without_block))
    return result


def _run_completion(
    src: Path,
    dst: Path,
    ld_dir: Path,
    *,
    ancestry: str,
    cis_window_bp: int,
    options: CompletionOptions,
    checkpoint_dir: Path,
    impute_analysis_ids: set[str] | None,
    region_cap_bp: int | None,
    regions: dict[int, tuple[Region, ...]],
    cpra: _CpraRun | None,
    opened: OpenedPanel | None,
) -> CompletionResult:
    """The shared core: block discovery, checkpointed LD-block completion and
    CSR assembly, encoding, metadata and manifest, sequenced inside the
    staging context that makes a completed release atomic."""
    min_cor, thresh, n_workers = options.min_cor, options.thresh, options.n_workers
    manifest, source_format_version = _open_source(src)

    genome = None if cpra is None else cpra.genome
    prepared, guard = _prepared_panel(cpra, checkpoint_dir, ld_dir, ancestry)
    with OpenGWASDBStore.staging(dst, overwrite=True) as staged, guard:
        state = _read_source_state(
            src, impute_analysis_ids, cpra=cpra is not None,
            mask=completed_mask_plane(source_format_version),
        )
        plan = _plan_blocks(state, ld_dir, ancestry, regions, genome, prepared, opened)
        axis = _merged_axis(state, plan.new_alids)
        dbsnp = _write_variant_axis(staged.path, state, axis, None if cpra is None else cpra.naming)
        encode_plan = _encode_plan(src, ld_dir, ancestry, manifest, axis, state.n_analyses, plan)
        plan.scoring = _scoring_plan(state, options, cpra, opened)
        floors = None if cpra is None else cpra.floors
        csr = _checkpoint_and_assemble(
            staged, plan, axis, checkpoint_dir=checkpoint_dir, n_workers=n_workers,
            min_cor=min_cor, thresh=thresh, region_cap_bp=region_cap_bp,
            eaf_reference=encode_plan.eaf_reference,
        )
        se_exceptions = _write_completed_zarr(
            staged, encode_plan, csr, state.src_analyses, len(axis.variants), n_workers
        )
        staged.write_manifest(
            _completed_manifest(
                manifest, staged=staged, source_format_version=source_format_version,
                release_id=options.release_id, panel=checkpoint.checkpointed_panel(checkpoint_dir),
                ancestry=ancestry,
                min_cor=min_cor, thresh=thresh, cis_window_bp=cis_window_bp, axis=axis,
                panel_placement=plan.panel_placement, csr=csr, encode_plan=encode_plan,
                se_exceptions=se_exceptions, genome=genome, dbsnp=dbsnp,
            )
        )
        written = _write_top_hits_and_analyses(
            staged, state, encode_plan, ancestry=ancestry, left_out=csr.left_out, csr=csr,
            source_format_version=source_format_version, floors=floors, scoring=plan.scoring,
            n_workers=options.n_workers,
        )
        return _completion_result(dst, state, axis, csr, plan, written)


def _prepared_panel(
    cpra: _CpraRun | None, checkpoint_dir: Path, ld_dir: Path, ancestry: str
) -> tuple[Path | None, AbstractContextManager[Any]]:
    """A cpra completion's prepared-panel directory and the guard over its panel reads
    (`checkpoint.protect_panel_reads`); neither for an ALID-keyed one."""
    if cpra is None:
        return None, nullcontext()
    return (checkpoint_dir / checkpoint.PREPARED_PANEL_DIR,
            checkpoint.protect_panel_reads(checkpoint_dir, ld_dir, ancestry, cpra.panel))


def _scoring_plan(
    state: _SourceState, options: CompletionOptions, cpra: _CpraRun | None,
    panel: OpenedPanel | None,
) -> ScoringPlan | None:
    """A 0.4.0 completion's `ScoringPlan` for the Analyses it completes: each one's
    reference N the largest N its `n` plane holds, where it holds any (#587)."""
    if cpra is None:
        return None
    return ScoringPlan.read(_imputable_analyses(state), panel, cpra.floors, cpra.largest)


def _source_eaf_baseline(source_path: Path) -> np.ndarray | None:
    """The observed release's per-variant `eaf_baseline`, or None if it has none.

    Read straight from the source's CSR group rather than recomputed from the
    values it holds: recomputing from *decoded* frequencies would shift each
    baseline by up to half a step and re-quantise every cell against the moved
    baseline, so a completed release would be less accurate than its source for
    no reason (ADR 0037 §2).
    """
    return eaf_baseline(sequence_arrays(source_path))


def _source_se_coefficients(source_path: Path, n_analyses: int) -> np.ndarray:
    """The observed release's `se_coefficients`, which every completed cell is
    coded against (issue #301).

    Read, like the EAF baseline, rather than refitted: a model fitted to the
    completed rows decodes every observed code to a value its source never
    held. A residual source without a finite `(n_analyses, 2)` model cannot be
    completed in its own encoding (ADR 0038 §4), so it is refused here.
    """
    coefficients = se_coefficients(sequence_arrays(source_path))
    if coefficients is None:
        raise ValueError(
            f"{source_path}: its se plane is int8_residual but it holds no se_coefficients"
        )
    if coefficients.shape != (n_analyses, 2) or not np.all(np.isfinite(coefficients)):
        raise ValueError(
            f"{source_path}: se_coefficients must be finite with shape ({n_analyses}, 2), "
            f"not {coefficients.shape}"
        )
    return coefficients
