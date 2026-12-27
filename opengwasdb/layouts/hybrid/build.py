"""Integrated Hybrid build — one read per study, routing on-panel → dense fill,
off-panel → ragged overflow (ADR 0026, PRD "Generation").

This is a **thin integration layer** (PRD "Component reuse"): Variant Routing
(``opengwasdb.variants.routing``) places every source coordinate on the panel
or the shared axis, the dense builder's disk-spill and band-write machinery
(``opengwasdb.layouts.dense.build_vcf``) writes the Dense Component, and the
ragged ``RaggedCSRWriter`` the Overflow. What is the Hybrid's own is the
partition, the off-reference fold and its checkpoint.

Like the dense builder, every source is read through a ``SourceReader``
resolved from its row's ``source_reader_capability`` (issue #20).

``build_hybrid_from_vcf_manifest`` is a thin orchestrator over the deep phase
helpers below (issue #130) - lifting (the shared Pass 1), partition/routing,
EAF verification, joint encoding, component writes and shared metadata -
so no single function carries the whole build's branching. Each phase
preserves the contracts its own code enforces (atomicity of the staging
context, collision/provenance rules, the disjoint-partition layout).
"""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Any

import numpy as np
from ogquery.cpra_sidecar import CpraSidecar
from ogquery.genome import sidecar_path

from opengwasdb.admission import (
    AdmissionCounts,
    AdmissionRecord,
    AnalysisRules,
    Gate,
    Reason,
    admission_record_for,
    require_associations,
)
from opengwasdb.admission.declared import declared_rules
from opengwasdb.admission.duplicates import record_duplicates
from opengwasdb.admission.membership import write_build_counts
from opengwasdb.build.cpra_build import CpraBuild, CpraDeclarations, switched_build
from opengwasdb.build.eaf_orientation import (
    DEFAULT_MIN_OVERLAP,
    DEFAULT_MIN_VARIANCE,
    EafOrientationMethod,
    EafOrientationOutcome,
    EafOrientationReport,
    OrientationEvidence,
    check_eaf_orientation,
    enforce_eaf_orientation,
    panel_frequency_ids,
    site_hashes,
    verify_eaf_orientation,
)
from opengwasdb.build.effect_consistency import (
    ConsistencySource,
    EffectConsistencyReport,
    apply_build_evidence,
    declared_p_value_tests,
    verify_effect_consistency,
)
from opengwasdb.build.info_score_filter import declared_score_state
from opengwasdb.build.liftover import BUILTIN_CHAIN_LABEL, LiftoverFailureError
from opengwasdb.build.ordered_pool import fork_each, ordered_map
from opengwasdb.encoding import combine_eaf_measurements, optimise_dense_se_joint
from opengwasdb.encoding.association_codec import (
    CellValues,
    Storable,
    log_se_out_of_range,
    storable,
)
from opengwasdb.encoding.codec import require_parallel
from opengwasdb.encoding.memory import release_freed_heap
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.encoding.timing import format_duration, log_phase
from opengwasdb.layouts.build_manifest import (
    ManifestRow,
    column_map_provenance,
    manifest_row_to_analysis,
    read_manifest,
)
from opengwasdb.layouts.dense.build import write_analyses_tsv
from opengwasdb.layouts.dense.build_vcf import (
    EafSpillSurvey,
    apply_eaf_scope,
    create_dense_zarr,
    log_progress,
    survey_eaf_spills,
    write_dense_bands,
)
from opengwasdb.layouts.dense.constants import (
    DEFAULT_CHUNK_SHAPE,
    DEFAULT_DTYPE,
    dense_layout_records,
    dense_provenance_block,
)
from opengwasdb.layouts.dense.routed_read import open_analysis_reader, route_analysis
from opengwasdb.layouts.dense.sample_size import SAMPLE_SIZE_SPILL
from opengwasdb.layouts.dense.top_hits import write_top_hit_indexes_for_store
from opengwasdb.layouts.hybrid.checkpoint import (
    AXIS,
    AXIS_CANONICAL_RAW,
    AXIS_LIFT_COLLISIONS,
    AXIS_LIFTED_AWAY,
    AXIS_OFF_PANEL,
    AXIS_PANEL,
    AXIS_SHARED,
    FOLD_DIR,
    HITS,
    ORIENTATION,
    PLAN,
    PLAN_SAMPLE_SIZES,
    PROVENANCE_RSID,
    PROVENANCE_SOURCE,
    RESUME_FUNCTION,
    RSID_CONFLICTS,
    RSID_DISPUTED,
    SE_OUT_OF_RANGE,
    CheckpointState,
    checkpoint_dir_for,
    completed_phases,
    file_sizes,
    input_identities,
    input_identity,
    load_npz,
    mark_phase,
    read_build_params,
    read_json,
    read_lines,
    read_str_map,
    record_plates,
    require_file_sizes,
    require_fresh_destination,
    require_intact_plates,
    require_matching_params,
    save_npz,
    write_build_params,
    write_json,
    write_lines,
    write_str_map,
)
from opengwasdb.layouts.hybrid.increment import (
    BUILD_INPUTS,
    INCREMENT_OF,
    INCREMENT_SOURCE,
    IncrementTarget,
    PinError,
    build_inputs_record,
    collided_rows,
)
from opengwasdb.layouts.hybrid.key_runs import (
    HG19,
    HG38,
    HashedKeyCollision,
    KeyRun,
    column_run,
    merge_key_stream,
    read_run,
    write_run,
)
from opengwasdb.layouts.hybrid.key_table import (
    RAW_KEY_DTYPE,
    AlidIndex,
    CanonicalRawKeys,
    DistinctKeys,
    KeyTable,
    ResolvedKeys,
    collision_message,
    lookup_matched,
    resolve_keys,
)
from opengwasdb.layouts.hybrid.overflow_spills import (
    OVERFLOW_SUFFIX,
    Overflow,
    OverflowSpills,
    assemble_overflow_csr,
    finish_overflow_spill,
    load_overflow_spill,
    mark_column,
    overflow_spill_name,
    replace_overflow_spill,
    spill_arrays,
)
from opengwasdb.layouts.hybrid.sample_size import (
    component_encodings,
    dense_columns,
    judge_hybrid_sample_sizes,
    load_overflow_whole,
    overflow_whole,
    save_overflow_whole,
    spill_column_sizes,
    write_dense_grid,
)
from opengwasdb.layouts.hybrid.unassociated import (
    UNASSOCIATED,
    UnassociatedDrop,
    find_unassociated,
    read_drop,
    record_drop,
    remap_overflow_spills,
    remapped_columns,
)
from opengwasdb.layouts.hybrid.unknown_keys import (
    UnknownKeyEncodingError,
    check_hash,
    decode_packed,
    encode_fields,
    encode_key,
    is_hashed,
    placed_hashed_values,
    validated_hashed_values,
)
from opengwasdb.layouts.ragged.by_variant import build_variant_index, recorded_provenance
from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.layouts.release_manifest import observed_only_release_manifest
from opengwasdb.model.analyses import Analysis, with_se_out_of_range
from opengwasdb.model.enums import coverage_for_layout
from opengwasdb.model.info_score_policy import (
    InfoScorePolicy,
    InfoScoreState,
)
from opengwasdb.model.maf_policy import MafPolicy, MafState
from opengwasdb.model.p_value_test import PValueTest
from opengwasdb.model.sample_size import (
    SampleSizeJudgement,
    with_sample_size_scopes,
)
from opengwasdb.readers.column_map import ColumnMap, as_column_map, load_column_map
from opengwasdb.readers.registry import open_source, open_source_flagging_unplaced
from opengwasdb.store.collisions import COLLISIONS, CollisionRecord, declares_record
from opengwasdb.store.observed_maf_floor import with_release_floors
from opengwasdb.store.open import (
    COLLISION_RECORD_FORMAT_VERSION,
    OpenGWASDBStore,
    StagedRelease,
)
from opengwasdb.store_reader.alid_sidecar import AlidSidecar
from opengwasdb.store_reader.encoding.plan import (
    N_GRID_ARRAY,
    EafMeasurements,
    EncodingMeasurements,
    StoreEncoding,
)
from opengwasdb.store_reader.enums import AssociationCoverage, PrimaryStorageLayout
from opengwasdb.store_reader.guard import ReleaseIdentity
from opengwasdb.store_reader.hybrid import (
    DENSE_SUBDIR,
    check_dense_to_shared,
    dense_component_path,
    dense_to_shared_path,
    misnamed_panel_rows,
)
from opengwasdb.top_hits import add_hit_counts
from opengwasdb.variants import CanonicalVariant, write_variant_axis
from opengwasdb.variants.axis import ALID_AXIS, CPRA_AXIS, AxisRows, sorted_alids
from opengwasdb.variants.cpra import require_axis_cpras
from opengwasdb.variants.dbsnp import DbsnpError, DbsnpRsids
from opengwasdb.variants.dbsnp_build import (
    BuildDbsnp,
    cpra_dbsnp_identity,
    dbsnp_input_digests,
    dbsnp_input_identities,
)
from opengwasdb.variants.reference import iter_reference_alids, require_reference_version
from opengwasdb.variants.routing import (
    FromReference,
    RoutedColumn,
    RoutedNames,
    RouteTable,
    SuppliedCoordinates,
    Unmatched,
    VariantRouting,
    collapse_duplicates,
    require_observed_provenance,
    route_variants,
)
from opengwasdb.variants.routing.cpra import CpraSettlement
from opengwasdb.variants.routing.lift import (
    NO_LIFTED_AWAY,
    DroppedSource,
    LiftDrops,
    LiftedAway,
    LiftedAwayReason,
)
from opengwasdb.variants.routing.provenance import require_observed_source_cpras
from opengwasdb.variants.routing.route import routing_authority
from opengwasdb.variants.rsid import RsidConflictPolicy, RsidConflicts

if TYPE_CHECKING:
    from opengwasdb.variants.reference import VariantReference

log = logging.getLogger(__name__)

# One column's off-reference spill: encoded uint64 keys, z, se, eaf, the side-file half
# of the hashed keys (row positions plus their raw strings), and each row's own N, NaN
# where it reports none, or None where no row of the column reports one (ADR 0117).
_OffReferenceSpill = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray | None
]

__all__ = [
    "build_hybrid_from_vcf_manifest",
    "resume_hybrid_build",
    "HybridBuildResult",
    "read_reference_panel_alids",
    "LiftoverFailureError",
]


@dataclass(frozen=True)
class HybridBuildResult:
    output_path: Path
    n_variants: int  # shared union table
    n_analyses: int
    n_panel: int  # Dense Component rows
    n_off_panel: int  # off-panel observed variants (overflow variant axis)
    n_overflow: int  # overflow associations
    #: Routing keys the sources named differently, and the policy that met them
    #: (issue #306); a count of `None` means no source names were compared.
    rsid_conflicts: RsidConflicts
    #: Off-panel variants the build's routing found that no Analysis holds an
    #: association of, dropped from the axis (#257). A two-pass build finds every one
    #: in Pass 1's union; a single-pass build only those its fold or reference routed.
    n_off_panel_without_association: int


# ── Reference panel input ────────────────────────────────────────────────────


def read_reference_panel_alids(panel_path: str | Path, *, cpras: bool = False) -> set[str]:
    """Read the reference-panel variant set as canonical hg38 ALIDs.

    Accepts either a plain-text file of one ``chr:pos:a1:a2`` ALID per line, or a
    Store Variant Table (``*.tsv.gz`` with an ``alid`` column). The panel defines
    the Dense Component axis (the imputable set).
    """
    return set(iter_reference_alids(panel_path, cpras=cpras))

#: One column's Dense rows: grid row, z, se, eaf, and each row's own N, as `Overflow`'s.
_Component = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]


def _off_reference_spill(unmatched: Unmatched, gate: Gate) -> _OffReferenceSpill:
    """The associations the route table does not hold, one uint64 key per raw
    coordinate, their duplicates on that key resolved as an axis's are
    (`collapse_duplicates`): a conflicting key's rows are dropped and logged
    by raw coordinate. Each kept row's N goes with it (ADR 0117), the first row's where a
    key's rows collapse.

    The reference never named them, so their shared index is assigned only by
    the fold. Only the hashed survivors need a raw string in the side file;
    packed keys decode from their own bits.
    """
    if not len(unmatched):
        return (
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int64),
            [],
            None,
        )
    encoded = encode_fields(unmatched.chromosome, unmatched.position, unmatched.ref, unmatched.alt)
    found = collapse_duplicates(encoded.values, unmatched.z, unmatched.se)
    gate.unplaced(
        Reason.DUPLICATE_CONFLICTING, [unmatched.key_at(row) for row in found.dropped.tolist()]
    )
    gate.collapsed(found.collapsed)
    keep = found.keep
    keys, z, se = encoded.values[keep], unmatched.z[keep], unmatched.se[keep]
    eaf = unmatched.eaf[keep]
    lookup = encoded.hashed_lookup()
    hashed_index = np.flatnonzero(is_hashed(keys)).astype(np.int64)
    hashed_raw = [lookup[int(keys[position])] for position in hashed_index.tolist()]
    # A key whose rows collapse keeps its first row's N, as a placed index does.
    n = None if unmatched.n is None else unmatched.n[keep]
    return keys, z, se, eaf, hashed_index, hashed_raw, n


def _routed_column(
    table: RouteTable, row: ManifestRow, gate: Gate, *, flags_unplaced: bool
) -> tuple[RoutedColumn, str | None]:
    """Read one study once through ``table``, ``gate`` judging each batch before it is
    matched and counting what the reader and the table left out.

    ``flags_unplaced`` reads a GWAS-SSF row its harmoniser placed nowhere (hm 14–16) at
    its raw position, as Pass 1 did, so the table keeps it where settlement found that
    position checks out against dbSNP and drops it as `hm_unplaced` where not (#542,
    spec §4.1)."""
    reader = open_analysis_reader(row.source, gate, flags_unplaced=flags_unplaced)
    return route_analysis(table, reader, gate), reader.sample_size_column


def _resolve_column_hybrid(
    table: RouteTable,
    row: ManifestRow,
    gate: Gate,
    axes: tuple[Sequence[str], ...],
    folds: bool,
    lifted_away: LiftedAway = NO_LIFTED_AWAY,
    lift_collided: frozenset[str] = frozenset(),
    *,
    cpra_drops: Mapping[tuple[str, bool], str] | None = None,
    flags_unplaced: bool = False,
) -> tuple[_Component, Overflow, _OffReferenceSpill, str | None]:
    """Stream one study once, routing each association to the dense fill
    (on-panel), the ragged overflow (off-panel), or -- when the route table does
    not hold its source coordinate at all -- an off-reference bucket keyed by
    the raw coordinate. Returns ``(dense, overflow, off_reference, column)``,
    each part ``(index/key, z f32, se f32, eaf f32, ..., n)`` with its duplicates
    resolved (`collapse_duplicates`); ``eaf`` is NaN where the source reports no frequency
    (ADR 0036), and ``n`` each row's own N, None where no row reports one (ADR 0117);
    ``column`` names the source column the reader read N from.

    Every ``se`` is the source's: `_stored_parts` standardises all three parts
    by the row's phenotype SD, through `storable` (issue #18, ADR 0084). The
    Analysis's imputation-score declaration reaches the reader, and ``gate``
    judges each batch before it is matched. The study is read as its reader's
    association batches where it offers them, else one association at a time
    (`RouteTable.route_reader`).
    """
    routed, column = _routed_column(table, row, gate, flags_unplaced=flags_unplaced)
    dense, overflow = routed.placed
    for placed, alids in zip(routed.placed, axes, strict=True):
        record_duplicates(gate, placed, alids)
    unmatched = routed.unmatched
    lifted = row.source_assembly == "hg19"
    if not folds:
        # A two-pass axis is the sources' whole union, so nothing folds an
        # unmatched row onto it later: it is dropped here, and logged.
        gate.unplaced_unmatched(
            unmatched, lifted_away, lift_collided, lifted=lifted, cpra_drops=cpra_drops,
        )
        unmatched = Unmatched.none()
    elif lift_collided:
        # The routing dropped these sources as a lift collision; a fold that met one
        # without the other would place it (#260).
        collided, unmatched = unmatched.split(lift_collided)
        gate.unplaced_unmatched(collided, NO_LIFTED_AWAY, lift_collided, lifted=lifted)
    return (
        (dense.index, dense.z, dense.se, dense.eaf, dense.n),
        (overflow.index, overflow.z, overflow.se, overflow.eaf, overflow.n),
        _off_reference_spill(unmatched, gate),
        column,
    )


def _spill_hybrid_column(
    spill_dir: Path,
    col_idx: int,
    dense: _Component,
    overflow: Overflow,
    off_reference: _OffReferenceSpill,
    column: str | None = None,
) -> None:
    """Spill one resolved study column: dense rows to ``{col}.npz`` (the layout the
    dense band-writer consumes), overflow to ``{col}.ovf.npz``, and off-reference
    associations -- keyed by one uint64 per raw source coordinate -- to
    ``{col}.unk.npz`` with a ``{col}.unk.raw`` side file for any key the packed
    encoding could not represent. Each part's rows' N goes with them: the Overflow's and
    the off-reference rows' inside their spills, the Dense rows' to
    ``{col}.sample_size.npz`` with the source column ``column`` it was read from, where
    any row of the column holds one (`spill_column_sizes`, ADR 0117).

    Each spill is one cell per entry, and a column whose arrays disagree is
    refused before a file exists: the band-write phase reads each spill back as
    one column, so a short array would put a cell's statistic under another's
    variant (issue #392). The hashed arrays are the hashed subset's axis, not
    the column's."""
    _refuse_unpaired_spills(col_idx, dense, overflow, off_reference)
    d_rows, d_z, d_se, d_eaf, d_n = dense
    for suffix, arrs in (
        ("", {"rows": d_rows, "z": d_z, "se": d_se, "eaf": d_eaf}),
        (OVERFLOW_SUFFIX, spill_arrays(overflow)),
    ):
        final = spill_dir / f"{col_idx}{suffix}.npz"
        tmp = spill_dir / f"{col_idx}{suffix}.tmp.npz"
        np.savez(tmp, **arrs)
        tmp.replace(final)
    _spill_off_reference(spill_dir, col_idx, off_reference)
    spill_column_sizes(spill_dir, col_idx, (d_rows, d_n), (overflow[4], off_reference[6]), column)


def _refuse_unpaired_spills(
    col_idx: int,
    dense: _Component,
    overflow: Overflow,
    off_reference: _OffReferenceSpill,
) -> None:
    """Refuse a column whose spills hold arrays of different lengths (issue #392).

    The band-write phase reads each spill back as one column, so a short array
    would put a cell's statistic under another's variant. The hashed arrays are
    the hashed subset's axis, not the column's, and are not judged here.
    """
    named = ("z", "se", "eaf", "n")
    for first, part, where in (
        ("rows", dense, "hybrid spill"),
        ("variant_index", overflow, "hybrid overflow spill"),
        ("keys", (*off_reference[:4], off_reference[6]), "hybrid off-reference spill"),
    ):
        require_parallel(
            tuple(zip((first, *named), part, strict=True)),
            where=f"{where}, analysis_index {col_idx}",
        )


def _spill_off_reference(
    spill_dir: Path, col_idx: int, off_reference: _OffReferenceSpill
) -> None:
    """Spill the off-reference keys, if the column has any, with their rows' N where a
    row has one."""
    u_keys, u_z, u_se, u_eaf, u_hashed_index, u_hashed_raw, u_n = off_reference
    if not len(u_keys):
        return
    final = spill_dir / f"{col_idx}.unk.npz"
    tmp = spill_dir / f"{col_idx}.unk.tmp.npz"
    sizes: dict[str, Any] = {} if u_n is None else {"n": u_n}
    np.savez(
        tmp, keys=u_keys, z=u_z, se=u_se, eaf=u_eaf, hashed_index=u_hashed_index, **sizes
    )
    tmp.replace(final)
    if len(u_hashed_index):
        _write_unknown_side_file(spill_dir, col_idx, u_hashed_raw)


@dataclass(frozen=True)
class _Pass2Context:
    """What every Pass 2 worker reads: the route table, where to spill, each
    Analysis's declared INFO and MAF policies, and the Admission record its
    gate writes to."""

    table: RouteTable
    spill_dir: Path
    info_score_policies: Mapping[str, InfoScorePolicy]
    maf_policies: Mapping[str, MafPolicy]
    record: AdmissionRecord
    axes: tuple[Sequence[str], ...]
    folds: bool
    lifted_away: LiftedAway = NO_LIFTED_AWAY
    lift_collided: frozenset[str] = frozenset()
    cpra_drops: Mapping[tuple[str, bool], str] = field(default_factory=dict)
    #: Whether a reader flags the rows its harmoniser placed nowhere (`_SourceAxis`).
    flags_unplaced: bool = False


def _route_column(
    context: _Pass2Context, task: tuple[int, ManifestRow]
) -> tuple[int, int, int, frozenset[str]]:
    """Route and spill one Analysis (`_route_and_spill_column`), then hand what
    it freed back to the host: a Pass 2 worker lives for the whole pass, and
    would otherwise keep the high-water of every Analysis it routes (#451)."""
    routed = _route_and_spill_column(context, task)
    # The Analysis's columns went out of scope as it returned, so their pages
    # are among those handed back.
    release_freed_heap()
    return routed


def _route_and_spill_column(
    context: _Pass2Context, task: tuple[int, ManifestRow]
) -> tuple[int, int, int, frozenset[str]]:
    """Route one study and spill it; its Admission part is written beside the
    Store, and only its column returns, with how many associations it left out
    of the Dense Component and of the Overflow (issue #338) and the keys of its
    rows dropped as a lift collision (#325, a handful at most)."""
    col_idx, row = task
    rules = AnalysisRules(
        row.trait_id,
        info=context.info_score_policies[row.trait_id],
        maf=context.maf_policies[row.trait_id],
    ).judging_positions_on(row.source_assembly)
    with context.record.gate(rules) as gate:
        dense, overflow, off_reference, column = _resolve_column_hybrid(
            context.table, row, gate, context.axes, context.folds, context.lifted_away,
            context.lift_collided, cpra_drops=context.cpra_drops,
            flags_unplaced=context.flags_unplaced,
        )
        parts, left_out = _stored_parts(
            row.trait_id, PhenotypeSd.dividing_by(row.se_divisor), dense, overflow, off_reference
        )
        _spill_hybrid_column(context.spill_dir, col_idx, *parts, column)
        collided = gate.lift_collided_rows
    return col_idx, left_out[0], left_out[1], collided


def _stored_parts(
    trait_id: str,
    phenotype_sd: PhenotypeSd,
    dense: _Component,
    overflow: Overflow,
    off_reference: _OffReferenceSpill,
) -> tuple[tuple[_Component, Overflow, _OffReferenceSpill], tuple[int, int]]:
    """Each part of one column as `storable` returns it: the rows it stores,
    with their values. A spill holds rows, so a row not stored is left out, and
    its frequency and its N with it (ADR 0117).

    The parts hold the source's SEs, and `storable` divides all three by the
    Analysis's ``phenotype_sd``, whichever component an association routes to
    (issue #18, ADR 0084). What is spilled is therefore standardised, and the
    Overflow assembly that reads the spill back (`overflow_spills`) hands it
    on as already standardised.

    Also how many associations each component lost for an SE above `float16`'s
    range (issue #338), logged here: the Dense part's, and the Overflow's with
    the off-reference rows', which reach the Overflow or no component at all.
    """

    def judged(name: str, z: np.ndarray, se: np.ndarray, eaf: np.ndarray) -> Storable:
        where = f"build-hybrid {trait_id} {name}"
        kept = storable(CellValues(z, se, eaf), 0, 1, where=where, phenotype_sd=phenotype_sd)
        log_se_out_of_range(kept.se_out_of_range, where=where)
        return kept

    def values(kept: Storable) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cells, rows = kept.cells, kept.stored
        return np.asarray(cells.z)[rows], np.asarray(cells.se)[rows], np.asarray(cells.eaf)[rows]

    kept = judged("Dense", *dense[1:4])
    dense_left_out = int(kept.se_out_of_range.sum())
    stored_dense = (dense[0][kept.stored], *values(kept), _kept_sizes(dense[4], kept))
    kept = judged("Overflow", *overflow[1:4])
    overflow_left_out = int(kept.se_out_of_range.sum())
    stored_overflow = (overflow[0][kept.stored], *values(kept), _kept_sizes(overflow[4], kept))
    kept = judged("off-reference", *off_reference[1:4])
    overflow_left_out += int(kept.se_out_of_range.sum())
    keys, _, _, _, hashed_index, hashed_raw, sizes = off_reference
    stored, position = kept.stored, np.cumsum(kept.stored) - 1
    hashed_kept = stored[hashed_index]
    stored_off_reference = (
        keys[stored],
        *values(kept),
        position[hashed_index[hashed_kept]].astype(np.int64),
        [raw for raw, keep in zip(hashed_raw, hashed_kept.tolist(), strict=True) if keep],
        _kept_sizes(sizes, kept),
    )
    return (stored_dense, stored_overflow, stored_off_reference), (
        dense_left_out, overflow_left_out
    )


def _kept_sizes(n: np.ndarray | None, kept: Storable) -> np.ndarray | None:
    """The N of the rows `storable` stores, None for a part whose rows report none."""
    return None if n is None else np.asarray(n)[kept.stored]


# ── Deep-phase helpers for the build entry point (issue #130) ────────────────


#: The one reference assembly a Hybrid build writes.
_REFERENCE_ASSEMBLY = "GRCh38"


@dataclass(frozen=True)
class _BuildOptions:
    """The public build's scalar configuration, bundled so the seams below
    take one argument rather than a dozen."""

    out: Path
    reference_panel: str | Path | None
    variant_reference: str | Path | None
    store_id: str
    release_id: str
    chain_file: str | Path | None
    liftover_failure_threshold: float
    chunk_shape: tuple[int, int]
    dtype: str
    n_workers: int
    eaf_reference: str | Path | None
    eaf_reference_ancestry: str | None
    allow_unverified_eaf: bool
    on_rsid_conflict: RsidConflictPolicy
    association_coverage: AssociationCoverage
    admission_record: Path
    byte_genome: str | Path | None = None
    cpra: CpraBuild | None = None
    dbsnp: str | Path | None = None
    dbsnp_input: BuildDbsnp | None = None
    #: The sha256 of the Variant Reference and reference panel as the build read them,
    #: None for one it was not given: `provenance.build_inputs` records them (ADR 0112 §3).
    input_sha256: Mapping[str, str | None] = field(default_factory=dict)
    #: The identities those digests came from, which a checkpoint records without hashing
    #: the two files again; empty on a resume, which reads them from the checkpoint.
    input_identity: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    dbsnp_sha256: Mapping[str, str] = field(default_factory=dict)
    #: The release this build is an Increment of (`--increment-of`, ADR 0112 §3).
    increment_of: IncrementTarget | None = None


@dataclass(frozen=True)
class _VariantPartition:
    """One Hybrid build's partition of its union variant set.

    The Dense Component axis is exactly the reference panel's ALIDs in genomic
    order; the Ragged Overflow holds the observed ALIDs outside it.
    ``shared_sorted`` is the union of the two -- the store's root variant axis
    -- the store's root variant axis. The layout contract both components
    share is that dense row ``i`` is the ``i``-th panel ALID of
    ``shared_sorted``, so ``dense_to_shared.npy`` is a strictly ascending map.
    No ALID -> index dict is kept here: at tens of millions of variants one
    would stay resident through Pass 2 and consolidation (ticket #222 review);
    the routing index builds its own and drops it, and later lookups go
    through ``AlidIndex``.
    """

    panel_sorted: list[str]
    off_panel_alids: list[str]
    shared_sorted: list[str]
    n_panel: int
    n_off_panel: int
    n_shared: int
    #: The off-panel variants dropped for holding no association (#257): none
    #: until the drop that follows the fold has run.
    n_without_association: int = 0


@dataclass(frozen=True)
class _SourceAxis:
    """The routed union axis: every phase between Pass 1 and the Dense
    skeleton consumes this and nothing else."""

    dense_dir: Path
    dense_staged: StagedRelease
    partition: _VariantPartition
    analyses: list[Analysis]
    hg38_to_source: dict[str, str | None]
    #: The names routing resolved; pending when a reference was harvested and the
    #: fold still has off-reference keys to route (issues #255, #258).
    names: RoutedNames
    table: RouteTable
    #: The routing keys of the sites a lift placed where no Store row can be, each
    #: with the Admission reason its rows are counted under (#376, #410).
    lifted_away: LiftedAway = NO_LIFTED_AWAY
    #: The sites a lift collision dropped (#325): their keys count their rows, and
    #: the Admission record names each.
    lift_drops: LiftDrops = LiftDrops()
    #: Whether Pass 2's unmatched rows are folded onto the axis after it: only when
    #: the routing did not place every source site (`VariantRouting.placed_every_site`).
    folds: bool = False
    #: The coordinates the sources supplied, recorded from the sites the routing read
    #: (`VariantRouting.supplied`): what the provenance written may name (#261).
    supplied: SuppliedCoordinates | None = None
    cpra_drops: Mapping[tuple[str, bool], str] = field(default_factory=dict)
    #: Whether Pass 1 read the GWAS-SSF rows a harmoniser placed nowhere (hm 14–16)
    #: at their raw positions, for settlement to check against dbSNP (#542): a CPRA
    #: build's. Pass 2 then reads them the same way.
    flags_unplaced: bool = False


@dataclass(frozen=True)
class _PreparedBuild:
    """Everything the build knows before Pass 2 spills exist: the staged
    paths, the partition/provenance maps, the Dense skeleton's
    ``dense_to_shared`` sidecar, the route table and the spill directory
    Pass 2 writes through."""

    staged: StagedRelease
    dense_dir: Path
    dense_staged: StagedRelease
    partition: _VariantPartition
    manifest_rows: list[ManifestRow]
    info_score_policies: Mapping[str, InfoScorePolicy]
    maf_policies: Mapping[str, MafPolicy]
    analyses: list[Analysis]
    hg38_to_source: dict[str, str | None]
    #: The routed names and what the sources disputed (issue #306). Pending,
    #: from a single-pass harvest, until the fold routes the off-reference keys
    #: (issue #255), whether or not the reference names rsids of its own (#258).
    names: RoutedNames
    dense_to_shared: np.ndarray
    spill_dir: Path
    #: None when a resume re-enters after the fold, by which point Pass 2 -- the
    #: table's only reader -- is done.
    table: RouteTable | None
    n_analyses: int
    #: Each Analysis's check against its source's own p-value (#510), measured
    #: before anything was prepared and stamped beside the orientation evidence.
    consistency: EffectConsistencyReport
    #: The routing keys of the sites a lift placed where no Store row can be, each
    #: with the Admission reason its rows are counted under (#376, #410).
    lifted_away: LiftedAway = NO_LIFTED_AWAY
    lift_drops: LiftDrops = LiftDrops()
    #: Whether the fold places Pass 2's unmatched rows (`_SourceAxis.folds`). A
    #: build resumed past the fold has none left to place.
    folds: bool = False
    #: `_SourceAxis.supplied`; None for a build resumed past the fold, whose map was
    #: checked before it was recorded.
    supplied: SuppliedCoordinates | None = None
    cpra_drops: Mapping[tuple[str, bool], str] = field(default_factory=dict)
    #: `_SourceAxis.flags_unplaced`; False for a build resumed past the fold.
    flags_unplaced: bool = False


@dataclass(frozen=True)
class _RoutedSpills:
    """What Pass 2 leaves for the EAF survey: the {column: analysis_id} map, the
    pass start time, and each Analysis's declared-score dispositions (#175)."""

    id_by_col: dict[int, str]
    pass2_start: float
    info_counts: Mapping[str, AdmissionCounts] = field(default_factory=dict)
    #: Per Analysis, the associations `storable` left out of each component for
    #: an SE above `float16`'s range (issue #338): the Dense Component's, and the
    #: Overflow's with the off-reference rows that reach it.
    left_out: _LeftOut = field(default_factory=lambda: _LeftOut.none(0))


@dataclass(frozen=True)
class _LeftOut:
    """Per Analysis and component, what Pass 2 left out for an SE above `float16`'s
    range: what each `analyses.tsv` records as `n_missing_se_out_of_range`."""

    dense: np.ndarray
    overflow: np.ndarray

    @classmethod
    def none(cls, n_analyses: int) -> _LeftOut:
        return cls(np.zeros(n_analyses, np.int64), np.zeros(n_analyses, np.int64))

    def payload(self) -> dict[str, list[int]]:
        return {"dense": self.dense.tolist(), "overflow": self.overflow.tolist()}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], n_analyses: int) -> _LeftOut:
        out = cls(
            np.asarray(payload["dense"], dtype=np.int64),
            np.asarray(payload["overflow"], dtype=np.int64),
        )
        if len(out.dense) != n_analyses or len(out.overflow) != n_analyses:
            raise ValueError(
                f"the checkpoint's {SE_OUT_OF_RANGE} counts {len(out.dense)} and "
                f"{len(out.overflow)} Analyses, and the build has {n_analyses}"
            )
        return out


@dataclass(frozen=True)
class _EafEvidence:
    """The EAF orientation phase's product: each component's frequency survey,
    which the encoding plan is measured from, and the orientation report the
    Analyses are stamped and the manifest's provenance written from.

    A resumed run that reloads the *report* records no survey -- the plan the
    surveys fed is recorded too, so nothing measures again (issue #227)."""

    dense_survey: EafSpillSurvey | None
    overflow_survey: EafSpillSurvey | None
    report: EafOrientationReport


@dataclass(frozen=True)
class _EncodingPlan:
    """The one encoding both components share (ADR 0037) plus the effective
    chunk shape it created the Dense zarr under."""

    encoding: StoreEncoding
    effective_chunks: tuple[int, int]
    #: The Analyses that keep their per-variant N, by `analysis_index` (ADR 0117), and
    #: the `provenance.sample_size` block over both components: frozen with the plan,
    #: because the Dense grid is written under it before the plan is marked.
    keeps_n: tuple[int, ...] = ()
    sample_size: dict[str, Any] | None = None
    #: Each of those Analyses' Overflow rows and their whole N, as the judge rounded them
    #: once (`overflow_whole`), which the Overflow CSR stores.
    overflow_n: Mapping[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def components(self, encoding: StoreEncoding) -> tuple[StoreEncoding, StoreEncoding]:
        """``encoding`` as the Dense Component and the root declare it (`component_encodings`)."""
        return component_encodings(encoding, self.keeps_n)


@dataclass(frozen=True)
class _DenseWritten:
    """The concatenated top-hit candidates the Dense band writer harvested."""

    all_rows: np.ndarray
    all_cols: np.ndarray
    all_z: np.ndarray
    all_se: np.ndarray
    column_has_eaf: np.ndarray


@dataclass(frozen=True)
class _OverflowAssembled:
    """The assembled overflow CSR and its per-Analysis EAF presence."""

    csr: RaggedCSRWriter
    overflow_has_eaf: np.ndarray


@dataclass(frozen=True)
class _ComponentResult:
    """What the spill-lifetime seam hands to finalisation."""

    csr: RaggedCSRWriter
    encoding: StoreEncoding
    se_coefficients: np.ndarray | None
    eaf_provenance: dict[str, Any]
    analyses: list[Analysis]
    info_counts: Mapping[str, AdmissionCounts] = field(default_factory=dict)
    cpra: CpraDeclarations | None = None
    #: The root's `provenance.sample_size`, over both components (ADR 0117).
    sample_size: dict[str, Any] | None = None


def _open_dense_component(staged: StagedRelease) -> tuple[Path, StagedRelease]:
    """Open the nested Dense Component's staging directory inside the outer store's.

    Tolerates an existing one: a resumed checkpointed build adopts the release
    the interrupted run was writing, Dense Component included (issue #227).
    """
    dense_dir = dense_component_path(staged.path)
    dense_dir.mkdir(exist_ok=True)
    return dense_dir, StagedRelease(dense_dir)


def _panel_alids(options: _BuildOptions) -> set[str]:
    """Read the panel in the build's key format, failing loudly when empty."""
    if options.reference_panel is None:
        raise ValueError("a variant reference or reference panel is required")
    panel_alids = read_reference_panel_alids(
        options.reference_panel, cpras=options.cpra is not None,
    )
    if not panel_alids:
        raise ValueError(f"reference panel {options.reference_panel} contained no variants")
    log.info("Reference panel: %d variants", len(panel_alids))
    return panel_alids


def _resolve_reference_panel(
    options: _BuildOptions, reference: VariantReference,
) -> tuple[set[str], str | Path]:
    """The Dense axis a ``--variant-reference`` build stores.

    The reference defines it. When ``--reference-panel`` is also supplied the two
    must be consistent -- every panel ALID must be one the reference carries --
    and the panel then narrows the Dense axis (off-panel variants go to the
    Overflow). An inconsistent panel is ignored and the reference axis used
    instead, with a warning (issue #186).
    """
    reference_alids = set(reference.alids)
    assert options.variant_reference is not None
    if options.reference_panel is None:
        return reference_alids, options.variant_reference
    panel_alids = _panel_alids(options)
    unknown = sorted_alids(panel_alids - reference_alids)
    if unknown:
        log.warning(
            "--reference-panel lists %d variant(s) absent from variant reference %s "
            "(e.g. %r); --variant-reference takes precedence",
            len(unknown),
            options.variant_reference,
            unknown[0],
        )
        return reference_alids, options.variant_reference
    return panel_alids, options.reference_panel


def _partition_variants(
    observed_alids: AbstractSet[str],
    panel_alids: set[str],
    n_analyses: int,
) -> _VariantPartition:
    """Partition the observed hg38 ALIDs (every routed source coordinate's
    lifted or passthrough position) into the on-panel set the Dense Component
    stores and the off-panel set the Ragged Overflow stores (ADR 0026).
    Every observed variant is on the shared root axis here; one off the panel
    that holds no association once Pass 2 and the fold have run is dropped
    then (`_drop_unassociated`, #257)."""
    off_panel_set = observed_alids - panel_alids
    off_panel_alids = sorted_alids(off_panel_set)
    panel_sorted = sorted_alids(panel_alids)
    shared_sorted = sorted_alids(panel_alids | off_panel_set)
    log.info(
        "Partition: %d panel (dense), %d off-panel (overflow), %d shared variants, %d analyses",
        len(panel_sorted),
        len(off_panel_alids),
        len(shared_sorted),
        n_analyses,
    )
    return _VariantPartition(
        panel_sorted=panel_sorted,
        off_panel_alids=off_panel_alids,
        shared_sorted=shared_sorted,
        n_panel=len(panel_sorted),
        n_off_panel=len(off_panel_alids),
        n_shared=len(shared_sorted),
    )


#: The effect-consistency report a resumed build reloads, beside `ORIENTATION` (#510).
EFFECT_CONSISTENCY = "effect_consistency.json"


@dataclass(frozen=True)
class DeclaredPolicies:
    """The per-Analysis declared INFO and MAF policies one manifest carries.

    Read together from a single re-read of the manifest (`_read_declared_policies`)
    because they travel together everywhere: Pass 2 applies both to one batch, the
    manifest provenance records both, and a resumed build re-derives both.
    """

    info: Mapping[str, InfoScorePolicy]
    maf: Mapping[str, MafPolicy]
    #: Each Analysis's declared `p_value_test`, `None` where it declares none (#510).
    p_value_tests: Mapping[str, PValueTest | None] = field(default_factory=dict)


def _load_manifest(
    manifest_path: str | Path,
    *,
    default_source_reader_capability: str | None = None,
    default_source_assembly: str | None = None,
    column_map: ColumnMap | None = None,
) -> tuple[list[ManifestRow], DeclaredPolicies]:
    """Read the build manifest, failing loudly on an empty one rather than
    building a store with no Analyses (a plausible empty answer), alongside each
    row's declared INFO and MAF policies (`_read_declared_policies`).
    """
    manifest_rows = read_manifest(
        manifest_path,
        default_source_reader_capability=default_source_reader_capability,
        default_source_assembly=default_source_assembly,
        column_map=column_map,
    )
    if not manifest_rows:
        raise ValueError(f"manifest {manifest_path} contains no rows")
    return manifest_rows, _read_declared_policies(manifest_path, manifest_rows)


def _read_declared_policies(
    manifest_path: str | Path, rows: list[ManifestRow]
) -> DeclaredPolicies:
    """Parse each Analysis's declared INFO and MAF policies (stores #175, #176).

    `ManifestRow` carries the columns this builder routes with, not the policy
    columns, so the manifest is read once more here -- it lists Analyses, not
    associations -- and matched row for row against the rows `read_manifest`
    produced. The reader capability is the row's own resolved value, exactly as
    the manifest resolver parses the same row, so a CLI default applies to both.
    A partial or contradictory declaration is a manifest error naming its
    Analysis, never a filter silently not applied. Every builder reads them
    through `declared_rules`.
    """
    rules = declared_rules(
        manifest_path, {row.trait_id: row.source_reader_capability for row in rows}
    )
    return DeclaredPolicies(
        info={analysis_id: r.info for analysis_id, r in rules.items()},
        maf={analysis_id: r.maf for analysis_id, r in rules.items()},
        p_value_tests=declared_p_value_tests(manifest_path),
    )


def _route(
    manifest_rows: list[ManifestRow], options: _BuildOptions
) -> tuple[VariantRouting, set[str]]:
    """Route the sources, and the Dense panel the routing is partitioned by.

    With ``--variant-reference`` the reference replaces Pass 1's union: its
    source keys route, its ALIDs define the Dense axis, and Pass 1 runs only
    to harvest the names a reference lacks. A reference with no source keys
    cannot route an hg19 row, so with an hg19 source Pass 1's lifted union
    routes, as in a two-pass build with the reference as its panel (issue
    #260). Without one, Pass 1 reads every source once and lifts hg19 rows.
    Either way the build routes by the
    case-folded key, since a Source Reader keeps the source's allele spelling
    and an ALID is upper-case, and a harvest compares the names a site's
    spellings carry under ``--on-rsid-conflict`` (issue #379).
    """
    cpra = options.cpra
    authority = routing_authority(
        options.variant_reference, options.chain_file, options.liftover_failure_threshold,
        cpras=cpra is not None, dbsnp=_dbsnp_identity(options),
    )
    if isinstance(authority, FromReference):
        panel_alids, axis_path = _resolve_reference_panel(options, authority.reference)
        label = "Hybrid single-pass build"
    else:
        panel_alids = _panel_alids(options)
        assert options.reference_panel is not None
        axis_path = options.reference_panel
        label = "Hybrid two-pass build"
    if cpra is not None:
        require_axis_cpras(panel_alids, genome=cpra.genome, path=axis_path)
    routing = route_variants(
        [row.source for row in manifest_rows],
        authority,
        on_rsid_conflict=options.on_rsid_conflict,
        n_workers=options.n_workers,
        label=label,
        # A CPRA build reads each row a harmoniser placed nowhere at its raw position, for
        # settlement to check against dbSNP (#542).
        readers=open_source if cpra is None else open_source_flagging_unplaced,
        cpra=None if cpra is None else CpraSettlement.noted(cpra.genome, _dbsnp_table(options)),
    )
    if isinstance(authority, FromReference) and cpra is None:
        # The routing drops the reference's ALIDs that only a lift onto an alt,
        # random or unplaced contig reaches (#376); the panel keeps none of them.
        panel_alids &= set(routing.alids)
    return routing, panel_alids


def _dbsnp_identity(options: _BuildOptions) -> dict[str, Any] | None:
    """The naming identity of the build's dbSNP table, which an extracted Variant Reference
    must name (`require_extracted_with`)."""
    named = options.dbsnp_input
    return None if named is None else cpra_dbsnp_identity(named.identity)


def _dbsnp_table(options: _BuildOptions) -> DbsnpRsids | None:
    """The dbSNP table settlement checks an unplaced row's raw position against (#542)."""
    return None if options.dbsnp_input is None else options.dbsnp_input.table


def _lift_and_partition(
    staged: StagedRelease,
    manifest_rows: list[ManifestRow],
    options: _BuildOptions,
) -> _SourceAxis:
    """Phase - routing and partition: open the Dense staging dir, route the
    sources, partition the routed variants into on-panel/off-panel, derive the
    provenance map and the Analyses, and build the fork-safe route table.

    Source coordinates the reference does not hold are not known until Pass 2;
    ``_finalise_reference_partition`` adds them to the shared axis there, so
    the table keeps every association it cannot place.
    """
    dense_dir, dense_staged = _open_dense_component(staged)
    routing, panel_alids = _route(manifest_rows, options)
    if routing.names.pending:
        log.info(
            "Single-pass build: Pass 1 harvest resolved %d on-reference rsid(s), the "
            "reference's own names winning",
            len(routing.names.rsid_by_alid),
        )
    if routing.keys_cpras:
        hg38_to_source: dict[str, str | None] = dict(routing.source_cpras())
        reached = routing.reached_cpras
    else:
        hg38_to_source = routing.source_alids()
        reached = routing.reached_alids
    partition = _partition_variants(reached, panel_alids, len(manifest_rows))
    analyses: list[Analysis] = [manifest_row_to_analysis(row) for row in manifest_rows]
    # Building the table consumes the routing's site map, which is freed before Pass 2.
    table = routing.table(
        [partition.panel_sorted, partition.shared_sorted], keep_unmatched=True
    )
    return _SourceAxis(
        dense_dir=dense_dir,
        dense_staged=dense_staged,
        partition=partition,
        analyses=analyses,
        hg38_to_source=hg38_to_source,
        names=routing.names,
        table=table,
        lifted_away=routing.lifted_away,
        lift_drops=routing.lift_drops,
        folds=not routing.placed_every_site,
        supplied=routing.supplied,
        cpra_drops=routing.drops_by_declaration,
        flags_unplaced=options.cpra is not None,
    )


def _write_dense_component_skeleton(staged: StagedRelease, axis: _SourceAxis) -> np.ndarray:
    """Write the dense row -> shared variant_index map, the Dense Component's one
    record of its variants: from format 0.3.0 it carries no Variant Table, sidecar or
    `analyses.tsv` of its own, and reads the shared ones through this map (#472).
    ``dense_to_shared`` is returned because the EAF survey samples both components on
    the shared axis through it and the query facade reads it back."""
    # Ascending: the panel keeps genomic order, so dense row i is shared row
    # dense_to_shared[i] -- the mapping validation checks against.
    dense_to_shared = (
        AlidIndex(axis.partition.shared_sorted)
        .lookup(axis.partition.panel_sorted)
        .astype(np.int32)
    )
    np.save(dense_to_shared_path(staged.path), dense_to_shared)
    return dense_to_shared


def _unknown_side_path(spill_dir: Path, col: int) -> Path:
    """The per-column side file holding raw keys for the hashed entries."""
    return spill_dir / f"{col}.unk.raw"


def _write_unknown_side_file(spill_dir: Path, col: int, raw_keys: list[str]) -> None:
    """Write a column's hashed raw keys, one per line, atomically.

    ``chrom:pos:ref:alt`` cannot contain a newline, so the line order is the
    side file's only structure and it parallels ``hashed_index`` exactly.
    """
    side = _unknown_side_path(spill_dir, col)
    tmp = side.with_name(side.name + ".tmp")
    tmp.write_text("\n".join(raw_keys) + "\n", encoding="utf-8")
    tmp.replace(side)


def _read_unknown_side_file(spill_dir: Path, col: int) -> list[str]:
    side = _unknown_side_path(spill_dir, col)
    if not side.exists():
        return []
    # Line by line: the whole file as one string next to its split lines would
    # double the peak in every key-table worker (ticket #222).
    with side.open(encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


@dataclass(frozen=True)
class _UnknownKeySpill:
    """One column's ``.unk.npz`` keys and the raw strings of its hashed half.

    Only the keys and the side-file strings are needed to resolve the
    build-wide table; the association arrays are left on disk until the fold
    (ticket #222), so this deliberately does not decode every row.
    """

    keys: np.ndarray
    hashed_values: np.ndarray
    hashed_raw: list[str]


def _load_unknown_key_spill(spill_dir: Path, col: int) -> _UnknownKeySpill | None:
    """Read one column's encoded keys and its validated hashed raw keys.

    The keys are uint64 by contract (issue #218) -- no pickle -- and
    ``validated_hashed_values`` refuses a side file that does not name every
    tagged row exactly once, or names a key that does not encode to its row, so
    a corrupt spill fails here rather than resolving a shorter, plausible key
    set. ``hashed_raw`` stays in side-file order, paired with ``hashed_values``.
    """
    path = spill_dir / f"{col}.unk.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        keys = data["keys"]
        hashed_index = data["hashed_index"]
    raw = _read_unknown_side_file(spill_dir, col)
    named = validated_hashed_values(keys, hashed_index, raw)
    return _UnknownKeySpill(keys=keys, hashed_values=named, hashed_raw=raw)


def _assembly_bit(assembly: str) -> int:
    """The key-table bit for a manifest row's normalised source assembly."""
    return HG38 if assembly == "hg38" else HG19


_KeyChunkTask = tuple[Path, tuple[int, ...], tuple[str, ...], Path]


def _summarise_key_chunk(task: _KeyChunkTask) -> Path:
    """The distinct off-reference keys of one chunk of columns (ticket #222).

    Each column becomes a ``KeyRun`` -- its distinct values, one assembly bit,
    and its hashed keys' check hashes, but no raw strings -- and
    ``merge_key_stream`` folds them in one at a time, so the worker holds its
    running distinct set and never every column's keys at once. The result is
    spilled to ``out`` and only the path crosses the pool boundary (see
    ``write_run``).
    """
    spill_dir, cols, assemblies, out = task
    write_run(merge_key_stream(_column_run_stream(spill_dir, cols, assemblies)), out)
    return out


def _column_run_stream(
    spill_dir: Path, cols: Sequence[int], assemblies: Sequence[str]
) -> Iterator[KeyRun]:
    """Each spilled column's key run, tagged with its assembly.

    A generator, so each column's run is released once ``merge_key_stream``
    has folded it in; the full per-association key array and the side file's
    strings never outlive the column's reduction to a run.
    """
    for col, assembly in zip(cols, assemblies, strict=True):
        run = _column_key_run(spill_dir, col, assembly)
        if run is None:
            continue
        yield run
        del run


def _column_key_run(spill_dir: Path, col: int, assembly: str) -> KeyRun | None:
    """One column's key run; ``None`` if it spilled no off-reference keys."""
    loaded = _load_unknown_key_spill(spill_dir, col)
    if loaded is None:
        return None
    checks = np.fromiter(
        (check_hash(raw) for raw in loaded.hashed_raw),
        dtype=np.uint64,
        count=len(loaded.hashed_raw),
    )
    return column_run(
        loaded.keys,
        loaded.hashed_values,
        checks,
        column=col,
        assembly_bit=_assembly_bit(assembly),
    )


def _key_chunk_tasks(
    spill_dir: Path, prepared: _PreparedBuild, n_workers: int
) -> list[_KeyChunkTask]:
    """Split the manifest's columns into a bounded number of worker chunks."""
    rows = prepared.manifest_rows
    n = len(rows)
    if n == 0:
        return []
    n_chunks = max(1, min(n, 4 * max(1, n_workers)))
    size = -(-n // n_chunks)
    tasks: list[_KeyChunkTask] = []
    for start in range(0, n, size):
        cols = tuple(range(start, min(start + size, n)))
        assemblies = tuple(rows[col].source_assembly for col in cols)
        tasks.append((spill_dir, cols, assemblies, spill_dir / f"keyrun.{start}.npz"))
    return tasks


def _merge_key_runs(prepared: _PreparedBuild, n_workers: int) -> KeyRun | None:
    """The build-wide distinct off-reference keys, merged in parallel.

    Workers return spill paths, so a pending result costs the parent nothing;
    each chunk is loaded only when its turn comes and ``merge_key_stream``
    releases it once merged. The parent never holds every worker result
    (ticket #222 review round 1) -- ``list(...)`` here would. A hash collision
    found by any merge is re-raised naming both raw keys.
    """
    tasks = _key_chunk_tasks(prepared.spill_dir, prepared, n_workers)
    if not tasks:
        return None
    paths = ordered_map(_summarise_key_chunk, tasks, n_workers)
    try:
        return merge_key_stream(_load_key_run(path) for path in paths)
    except HashedKeyCollision as collision:
        raise UnknownKeyEncodingError(
            _collision_message(prepared.spill_dir, collision)
        ) from collision


def _load_key_run(path: Path) -> KeyRun:
    """Read one worker's spilled key run and delete the spill."""
    run = read_run(path)
    path.unlink()
    return run


def _collision_message(spill_dir: Path, collision: HashedKeyCollision) -> str:
    """Name every raw key the two colliding columns hold for the shared value."""
    raws: list[str] = []
    for col in dict.fromkeys(collision.columns):
        loaded = _load_unknown_key_spill(spill_dir, col)
        if loaded is None:
            continue
        for value, raw in zip(loaded.hashed_values.tolist(), loaded.hashed_raw, strict=True):
            if value == collision.value and raw not in raws:
                raws.append(raw)
    if len(raws) == 2:
        return collision_message(raws[0], raws[1], collision.value)
    named = " and ".join(repr(raw) for raw in raws)
    return (
        f"hash collision between off-reference keys {named} (both encode to "
        f"{collision.value}); refusing to merge them"
    )


_HashedRawTask = tuple[Path, int, np.ndarray, np.ndarray]


def _column_hashed_raw(task: _HashedRawTask) -> list[str]:
    """The raw keys one column's side file holds for ``values``, verified.

    Each raw key must re-encode to its value (``validated_hashed_values``) and
    match the check hash the merge carried for it, so a side file that changed
    since the merge -- or a value the column never held -- fails loudly.
    """
    spill_dir, col, values, checks = task
    loaded = _load_unknown_key_spill(spill_dir, col)
    if loaded is None:
        raise UnknownKeyEncodingError(
            f"column {col}'s off-reference spill is gone; cannot read its hashed raw keys"
        )
    order = np.argsort(loaded.hashed_values, kind="stable")
    held = loaded.hashed_values[order]
    position = np.minimum(np.searchsorted(held, values), max(len(held) - 1, 0))
    if not len(held) or not np.array_equal(held[position], values):
        raise UnknownKeyEncodingError(
            f"column {col}'s side file lacks a hashed key the merge assigned to it"
        )
    raws = [loaded.hashed_raw[index] for index in order[position].tolist()]
    recomputed = np.fromiter(
        (check_hash(raw) for raw in raws), dtype=np.uint64, count=len(raws)
    )
    if not np.array_equal(recomputed, checks):
        raise UnknownKeyEncodingError(
            f"column {col}'s side file no longer matches the merged key checks"
        )
    return raws


def _fetch_hashed_raw(spill_dir: Path, merged: KeyRun, n_workers: int) -> np.ndarray:
    """The raw key of every distinct hashed key, from its lowest declaring column.

    One task per origin column, in parallel; each hashed key's string is read
    once, after the merge, instead of being carried through it. Returned as a
    ``RAW_KEY_DTYPE`` array parallel to ``merged.hashed_values``: it is kept
    through the fold as the canonical key of each value.
    """
    origin = merged.hashed_origin
    order = np.argsort(origin, kind="stable")
    cols, starts = np.unique(origin[order], return_index=True)
    bounds = [*starts.tolist(), len(order)]
    groups = [order[bounds[i] : bounds[i + 1]] for i in range(len(cols))]
    tasks = (
        (spill_dir, int(col), merged.hashed_values[group], merged.hashed_check[group])
        for col, group in zip(cols.tolist(), groups, strict=True)
    )
    raw = np.empty(len(origin), dtype=RAW_KEY_DTYPE)
    filled = np.zeros(len(origin), dtype=bool)
    for group, raws in zip(groups, ordered_map(_column_hashed_raw, tasks, n_workers), strict=True):
        raw[group] = np.array(raws, dtype=RAW_KEY_DTYPE)
        filled[group] = True
    if not bool(filled.all()):
        raise UnknownKeyEncodingError("a merged hashed key has no raw side-file key")
    return raw


@dataclass(frozen=True)
class _OffReferenceKeys:
    """The resolved off-reference keys, and the canonical raw key of every
    distinct hashed one -- which the fold checks each column's rows against."""

    resolved: ResolvedKeys
    canonical: CanonicalRawKeys

    @property
    def keys(self) -> np.ndarray:
        return self.resolved.keys

    @property
    def alids(self) -> list[str]:
        return self.resolved.alids

    @property
    def origins(self) -> list[str | None]:
        return self.resolved.origins


def _resolve_off_reference_keys(
    prepared: _PreparedBuild, options: _BuildOptions
) -> _OffReferenceKeys | None:
    """Resolve build-wide distinct off-reference keys to hg38 ALIDs, in parallel.

    Workers reduce column chunks to key runs; the parent merges them, reads
    the distinct hashed keys' raw strings, and resolves once per distinct key.
    ``None`` means no column spilled an off-reference key. The resolved keys
    can be empty (every key dropped); the canonical raw keys are returned
    either way, because every column's hashed rows must still be checked.
    """
    merged = _merge_key_runs(prepared, options.n_workers)
    if merged is None:
        return None
    distinct = DistinctKeys(
        values=merged.values,
        assembly_bits=merged.assembly_bits,
        hashed_values=merged.hashed_values,
        hashed_raw=_fetch_hashed_raw(prepared.spill_dir, merged, options.n_workers),
    )
    del merged
    resolved = resolve_keys(
        distinct,
        liftover_failure_threshold=options.liftover_failure_threshold,
        chain_file=options.chain_file,
    )
    canonical = CanonicalRawKeys(values=distinct.hashed_values, raw=distinct.hashed_raw)
    return _OffReferenceKeys(resolved=resolved, canonical=canonical)


def _unknown_origins(resolved: ResolvedKeys) -> dict[str, str | None]:
    """The source-build ALID each off-reference hg38 ALID came from (collisions blank)."""
    origins: dict[str, str | None] = {}
    for alid, origin in zip(resolved.alids, resolved.origins, strict=True):
        if alid not in origins:
            origins[alid] = origin
        elif origins[alid] != origin:
            origins[alid] = None
    return origins


def _merge_unknown_provenance(
    known: dict[str, str | None], resolved: ResolvedKeys
) -> dict[str, str | None]:
    """Fold the off-reference origins into the Pass 1 provenance map.

    A stored variant reached from two different source coordinates keeps no
    origin (issue #85); the off-reference side blanks exactly as Pass 1's does.
    """
    hg38_to_source = dict(known)
    for alid, origin in _unknown_origins(resolved).items():
        if alid in hg38_to_source and hg38_to_source[alid] != origin:
            hg38_to_source[alid] = None
        else:
            hg38_to_source[alid] = origin
    return hg38_to_source


@dataclass(frozen=True)
class _FoldUnplaced:
    """Why a column's rows no key resolved left the axis (`Gate.unplaced_off_axis`): the
    raw keys a lift placed where no Store row can be, with the reason each is counted
    under (#376, #410), those a lift collision
    dropped (#325), and the columns whose Analysis was lifted from hg19. A row of a
    collided key is `lift_collision` in those, and `lift_ambiguous` in a GRCh38 column."""

    lifted_away: LiftedAway = NO_LIFTED_AWAY
    lift_collided: frozenset[str] = frozenset()
    lifted_columns: frozenset[int] = frozenset()

    def drop(self, gate: Gate, col: int, keys: Sequence[str]) -> None:
        """Drop column ``col``'s rows named by ``keys``, each counted by its reason."""
        gate.unplaced_off_axis(
            keys, self.lifted_away, self.lift_collided, lifted=col in self.lifted_columns
        )


#: A fold no lift touched: each row no key resolved is `off_axis`.
_ALL_OFF_AXIS = _FoldUnplaced()


@dataclass(frozen=True)
class _FoldContext:
    """What every fold worker reads. ``record`` and ``shared_alids`` are where
    a column's fold-stage drops are written and the axis that names them."""

    spill_dir: Path
    table_keys: np.ndarray
    table_shared_index: np.ndarray
    canonical_values: np.ndarray
    canonical_raw: np.ndarray
    old_to_new: np.ndarray | None
    record: AdmissionRecord
    shared_alids: Sequence[str]
    marker_dir: Path | None = None
    unplaced: _FoldUnplaced = _ALL_OFF_AXIS


_fold_context: _FoldContext | None = None


#: The axes that fold under nothing: no off-reference key resolved, so no
#: column has an entry to rewrite -- only its unresolved rows to drop.
_EMPTY_KEY_TABLE = KeyTable(
    keys=np.empty(0, dtype=np.uint64), shared_index=np.empty(0, dtype=np.int64)
)
_EMPTY_CANONICAL = CanonicalRawKeys(
    values=np.empty(0, dtype=np.uint64), raw=np.empty(0, dtype=RAW_KEY_DTYPE)
)


@dataclass(frozen=True)
class _FoldInputs:
    """What the off-reference fold runs under: the one build-wide key table
    every column's keys are looked up in, the old->new shared-index remap, the
    canonical raw keys each hashed row is checked against, and the axis and
    provenance the fold leaves behind.

    Recorded whole, before the fold's first column (issue #227): the key table
    is resolved from *every* column's spill, so a fold resumed without it could
    not re-derive it from the columns that are left, and an association whose
    key only an already-folded column carried would be dropped in silence.
    """

    table: KeyTable
    old_to_new: np.ndarray | None
    canonical: CanonicalRawKeys
    off_panel: list[str]
    shared_sorted: list[str]
    dense_to_shared: np.ndarray
    hg38_to_source: dict[str, str | None]
    #: The raw keys the lift placed where no Store row can be, which the fold counts
    #: under the reason each carries and not as `off_axis` (#376, #410).
    lifted_away: LiftedAway = NO_LIFTED_AWAY
    #: The off-reference sites a lift collision dropped, by raw key (#325): the
    #: fold counts their rows as `lift_collision`, and the record names each.
    lift_drops: LiftDrops = LiftDrops()
    #: The coordinates of the keys the fold resolved, which Pass 2 read: what the
    #: origins it merges into ``hg38_to_source`` may name (#261). None on an axis read
    #: back from a checkpoint, whose map was checked before it was recorded.
    supplied: SuppliedCoordinates | None = None


def _folded_columns(state: CheckpointState | None) -> frozenset[int]:
    """The columns a checkpoint records as already folded.

    One file per column, written by the worker that folded it: the fold's
    results are yielded to the parent in order but computed ahead of that, so
    the parent's own progress is not the record of which columns are done.
    """
    if state is None:
        return frozenset()
    marker_dir = state.path / FOLD_DIR
    if not marker_dir.exists():
        return frozenset()
    return frozenset(int(path.stem) for path in marker_dir.glob("*.done"))


@dataclass(frozen=True)
class _FoldedOverflow:
    """One column's Overflow after the fold, and the duplicates it resolved.

    ``final`` is ``None`` when the existing spill stands as it is. The dropped
    rows are named by the shared Variant Index each reached.
    """

    final: Overflow | None
    conflicting: list[int]
    collapsed: int


def _combine_overflow(
    ex: Overflow | None, off: Overflow | None, needs_remap: bool
) -> _FoldedOverflow:
    """Combine existing Overflow and off-reference entries, each shared index's
    rows resolved by Admission's duplicate rule (`collapse_duplicates`, D5).

    Two raw keys the fold resolves to one ALID -- `A:G` and `G:A` -- or an
    off-reference entry reaching an index the column already holds, are rows
    of one (variant, Analysis). Rows that agree collapse
    to the first, existing ones first; rows that disagree are dropped. Each kept row
    keeps its own N (ADR 0117): the first row's, where rows collapse.
    """
    parts = [part for part in (ex, off) if part is not None]
    if not parts or (off is None and not needs_remap):
        return _FoldedOverflow(None, [], 0)
    joined = _joined_overflow(parts)
    index = joined[0]
    found = collapse_duplicates(index, joined[1], joined[2])
    return _FoldedOverflow(
        _overflow_rows(joined, found.keep), index[found.dropped].tolist(), found.collapsed
    )


def _joined_overflow(parts: Sequence[Overflow]) -> Overflow:
    """``parts``' rows, one after another."""
    index, z, se, eaf = (
        np.concatenate(arrays) for arrays in zip(*(part[:4] for part in parts), strict=True)
    )
    return index, z, se, eaf, _joined_sizes(parts)


def _overflow_rows(overflow: Overflow, keep: np.ndarray) -> Overflow:
    """The rows of ``overflow`` that ``keep`` selects, each with its own N."""
    index, z, se, eaf, n = overflow
    return index[keep], z[keep], se[keep], eaf[keep], None if n is None else n[keep]


def _joined_sizes(parts: Sequence[Overflow]) -> np.ndarray | None:
    """The N of ``parts``' rows concatenated, NaN for a part whose rows report none;
    None where no part's do."""
    if all(part[4] is None for part in parts):
        return None
    return np.concatenate([
        np.full(len(part[0]), np.nan) if part[4] is None else np.asarray(part[4], np.float64)
        for part in parts
    ])


def _load_fold_existing(ctx: _FoldContext, spill_dir: Path, col: int) -> Overflow | None:
    """Load existing overflow unless an empty fold leaves it unchanged."""
    if ctx.old_to_new is None and not len(ctx.table_keys):
        return None
    return load_overflow_spill(spill_dir, col, ctx.old_to_new)


def _load_off_reference(
    ctx: _FoldContext, spill_dir: Path, col: int
) -> tuple[Overflow | None, list[str]]:
    """Load, verify, and resolve off-reference associations with searchsorted.

    Returns the resolved rows, ``None`` when there are none, and the raw keys
    of the rows no off-reference key resolved: a failed lift, or a key the
    resolution dropped. Those rows reach no axis (D6).
    """
    unk_path = spill_dir / f"{col}.unk.npz"
    if not unk_path.exists():
        return None, []
    with np.load(unk_path) as data:
        keys = data["keys"]
        u_z, u_se, u_eaf = data["z"], data["se"], data["eaf"]
        hashed_index = data["hashed_index"]
        u_n = data["n"] if "n" in data.files else None
    canonical = CanonicalRawKeys(ctx.canonical_values, ctx.canonical_raw)
    raws = _verify_hashed_rows(spill_dir, col, keys, hashed_index, canonical)
    keep, shared = lookup_matched(ctx.table_keys, ctx.table_shared_index, keys)
    unresolved = _unresolved_keys(keys, hashed_index, raws, keep)
    if not len(keep):
        return None, unresolved
    sizes = None if u_n is None else u_n[keep]
    return (shared, u_z[keep], u_se[keep], u_eaf[keep], sizes), unresolved


def _unresolved_keys(
    keys: np.ndarray, hashed_index: np.ndarray, raws: list[str], keep: np.ndarray
) -> list[str]:
    """The raw keys of one column's rows outside ``keep``, in stream order: a
    packed key decodes from its bits, a hashed one is its side-file string."""
    missing = np.ones(len(keys), dtype=bool)
    missing[keep] = False
    at = np.flatnonzero(missing)
    if not len(at):
        return []
    raw_at = dict(zip(hashed_index.tolist(), raws, strict=True))
    hashed = is_hashed(keys[at])
    packed = iter(decode_packed(keys[at][~hashed]))
    return [
        raw_at[position] if is_raw else next(packed)
        for position, is_raw in zip(at.tolist(), hashed.tolist(), strict=True)
    ]


def _record_fold(
    ctx: _FoldContext, col: int, folded: _FoldedOverflow, unresolved: list[str]
) -> None:
    """Write what the fold dropped of one column's admitted rows as the
    Admission record's `fold` stage for that Analysis: its duplicates by ALID,
    and the rows no key resolved, by raw key and why (`_FoldUnplaced`, D6)."""
    alids = ctx.shared_alids
    with ctx.record.stage(ctx.record.analyses[col], "fold") as gate:
        gate.duplicates([alids[i] for i in folded.conflicting], folded.collapsed)
        ctx.unplaced.drop(gate, col, unresolved)


def _fold_column(col: int) -> int:
    """Fold one column's ``.unk.npz`` into its Overflow spill with shared indices.

    Remaps existing overflow entries if an axis shift occurred (old_to_new),
    verifies hashed keys against canonical raw keys (failing loudly on hash collision),
    looks up off-reference keys in the key table using sorted searchsorted, drops
    unresolved keys, and resolves the rows that share a Variant Index by D5
    (`_combine_overflow`). Records what it dropped in the Admission record's
    `fold` stage, then rewrites the Overflow spill by the one convention every
    rewrite follows (`replace_overflow_spill`: staged, marked, moved), and unlinks
    the off-reference spill only after the move.
    """
    assert _fold_context is not None
    ctx = _fold_context
    spill_dir = ctx.spill_dir
    unk_path = spill_dir / f"{col}.unk.npz"

    # With no remap (the all-keys-drop path), the existing overflow spill is
    # already on the final axis and must remain untouched.  Avoid reading it.
    ex = _load_fold_existing(ctx, spill_dir, col)
    off, unresolved = _load_off_reference(ctx, spill_dir, col)
    if ex is None and off is None and not unk_path.exists():
        _mark_folded(ctx, col)
        return col

    folded = _combine_overflow(ex, off, ctx.old_to_new is not None)
    _record_fold(ctx, col, folded, unresolved)
    if folded.final is not None:
        replace_overflow_spill(spill_dir, col, folded.final, ctx.marker_dir)
    else:
        _mark_folded(ctx, col)
    _unlink_off_reference(spill_dir, col)
    return col


def _unlink_off_reference(spill_dir: Path, col: int) -> None:
    """Remove a folded column's off-reference spill and its side file."""
    (spill_dir / f"{col}.unk.npz").unlink(missing_ok=True)
    _unknown_side_path(spill_dir, col).unlink(missing_ok=True)


def _finish_folded(spill_dir: Path, col: int) -> None:
    """Finish a column a previous run marked folded: move its staged spill, if the
    move was interrupted, and remove what it folded."""
    finish_overflow_spill(spill_dir, col)
    _unlink_off_reference(spill_dir, col)


def _mark_folded(ctx: _FoldContext, col: int) -> None:
    """Record that one column's fold is complete, when it wrote no spill.

    A column that rewrote its spill is marked by `replace_overflow_spill`, between
    the write and the move; one that wrote none is marked once it is done.
    """
    mark_column(ctx.marker_dir, col)


def _verify_hashed_rows(
    spill_dir: Path,
    col: int,
    keys: np.ndarray,
    hashed_index: np.ndarray,
    canonical: CanonicalRawKeys,
) -> list[str]:
    """Check each of one column's hashed rows carries its value's canonical raw
    key, and return the side file's raw keys, in ``hashed_index``'s order.

    The exact half of the build-wide collision guarantee (#218, ticket #222
    review round 2): the merge's check hash only filters, and two keys can
    collide on both hashes. The side file is already this column's to read,
    so the check costs no extra pass over the spills.
    """
    raws = _read_unknown_side_file(spill_dir, col)
    values = placed_hashed_values(keys, hashed_index, raws)
    canonical.verify(col, values, np.array(raws, dtype=RAW_KEY_DTYPE))
    return raws


def _fold_unknown_spills(
    spill_dir: Path,
    n_analyses: int,
    table: KeyTable,
    canonical: CanonicalRawKeys,
    old_to_new: np.ndarray | None,
    n_workers: int,
    *,
    record: AdmissionRecord,
    shared_alids: Sequence[str],
    marker_dir: Path | None = None,
    already_folded: frozenset[int] = frozenset(),
    unplaced: _FoldUnplaced = _ALL_OFF_AXIS,
) -> None:
    """Fold every column's ``.unk.npz`` into its ``.ovf.npz`` with shared indices.

    Runs across ``--n-workers`` workers via ``ordered_map``. With ``n_workers <= 1``
    it runs in-process on the serial path (ticket #223).
    Workers receive the key table, canonical raw keys, and remapping index as
    read-only arrays across the fork, with zero per-key Python objects or dicts.
    This function takes ownership of those arrays' mutability: it marks the
    caller-owned arrays read-only and deliberately leaves them read-only after
    returning.  Callers must not write them after handing them to the fold.
    Each column's overflow spill is written at most once, atomically.

    ``marker_dir`` (issue #227) makes each column's completion a file the
    worker writes, and ``already_folded`` the columns a previous run wrote one
    for: the two together are what lets an interrupted fold resume on the
    columns it has left, rather than re-remapping entries it already rewrote.

    Each column writes what it dropped to ``record``'s `fold` stage, naming a
    row by its ALID on ``shared_alids``, the axis the fold folds onto, and the rows no
    key resolved by why (``unplaced``).
    """
    table_keys, table_shared = table.keys, table.shared_index
    canonical_values, canonical_raw = canonical.values, canonical.raw
    shared = (table_keys, table_shared, canonical_values, canonical_raw)
    for array in (*shared, *(() if old_to_new is None else (old_to_new,))):
        array.flags.writeable = False

    global _fold_context
    _fold_context = _FoldContext(
        spill_dir=spill_dir,
        table_keys=table_keys,
        table_shared_index=table_shared,
        canonical_values=canonical_values,
        canonical_raw=canonical_raw,
        old_to_new=old_to_new,
        record=record,
        shared_alids=shared_alids,
        marker_dir=marker_dir,
        unplaced=unplaced,
    )
    pending = _resume_fold(spill_dir, n_analyses, already_folded)
    try:
        for _ in ordered_map(_fold_column, pending, n_workers):
            pass
    finally:
        _fold_context = None


def _resume_fold(spill_dir: Path, n_analyses: int, already_folded: frozenset[int]) -> list[int]:
    """Finish the columns a previous run marked folded, and return those left to fold."""
    for col in sorted(already_folded):
        _finish_folded(spill_dir, col)
    return [col for col in range(n_analyses) if col not in already_folded]


def _build_shared_key_table(
    prepared: _PreparedBuild, resolved: ResolvedKeys
) -> tuple[KeyTable, np.ndarray, AlidIndex, list[str], list[str]]:
    """Build key table and axis remapping index for resolved off-reference variants."""
    unknown_alids = set(resolved.alids)
    off_panel = sorted_alids(set(prepared.partition.off_panel_alids) | unknown_alids)
    panel = prepared.partition.panel_sorted
    shared_sorted = sorted_alids(set(panel) | set(off_panel))
    index = AlidIndex(shared_sorted)
    table = KeyTable(keys=resolved.keys, shared_index=index.lookup(resolved.alids))
    old_to_new = index.lookup(prepared.partition.shared_sorted)
    return table, old_to_new, index, off_panel, shared_sorted


def _refuse_off_reference_spills(spill_dir: Path) -> None:
    """Refuse a two-pass build's ``.unk`` spill rather than delete it unread.

    A two-pass axis is the sources' whole union, so Pass 2 drops and logs an
    unmatched row (`off_axis`, D6) and nothing folds one. A spill found here
    is rows no stage would count, so it is a defect.
    """
    stray = sorted(path.name for path in spill_dir.glob("*.unk.npz"))
    if stray:
        raise RuntimeError(
            f"a two-pass Hybrid build found {len(stray)} off-reference spill(s) "
            f"(first: {stray[0]}); Pass 2 drops and logs an unmatched row, so "
            "nothing folds them and their rows would be lost unrecorded"
        )


def _finalise_reference_partition(
    prepared: _PreparedBuild,
    options: _BuildOptions,
    state: CheckpointState | None = None,
) -> _PreparedBuild:
    """Add Pass 2-discovered off-reference variants to the shared axis.

    With ``--variant-reference`` the reference fixes the Dense axis and the
    routing for the variants it knows, but a study may observe variants the
    reference never listed. Those are off-reference and belong in the Ragged
    Overflow; they are unknown until Pass 2 streams them, so their shared
    indices -- and therefore the panel's mapping onto them -- are only
    computable now. A legacy ``--reference-panel`` build already knows its
    whole union before Pass 2 and is returned unchanged, and so is a build whose
    reference names no source keys and whose hg19 sources Pass 1 lifted (issue
    #260): its routing placed every source site (`_PreparedBuild.folds`).

    With a checkpoint (issue #227) the axis this computes is recorded before
    the fold's first column, and a resumed fold runs under exactly that record
    instead of resolving the keys again: the resolved key set comes from every
    column's spill, and the columns already folded have none left.

    The single-pass harvest's candidate map is finished here too (issue #255):
    an off-reference variant's ALID is the fold's resolution, so its rsid is
    attached through the same routing the association uses before the axis -- and
    the recorded rsid map -- is written.
    """
    if not prepared.folds:
        _refuse_off_reference_spills(prepared.spill_dir)
        _require_written_provenance(prepared, None, cpras=options.cpra is not None)
        _record_axis(state, prepared, None)
        return prepared
    recorded = _recorded_axis(state)
    fold = recorded if recorded is not None else _off_reference_fold_inputs(prepared, options)
    prepared = _merge_off_reference_rsids(prepared, fold)
    if recorded is not None:
        return _fold_recorded_axis(prepared, options, state, recorded)
    _require_written_provenance(prepared, fold)
    _record_axis(state, prepared, fold)
    if fold is None:
        return prepared
    return _fold_under(prepared, options, state, fold)


def _require_written_provenance(
    prepared: _PreparedBuild, fold: _FoldInputs | None, *, cpras: bool = False,
) -> None:
    """Refuse a ``source_alid`` map that names a coordinate no source supplied (#261).

    The map checked is the one the release writes: the fold's, which merges the
    off-reference variants' origins into Pass 1's, or Pass 1's where nothing folds. It
    is checked against what the sources supplied, recorded from the sites read: the
    routing's (`VariantRouting.supplied`) and the fold's resolved keys, which Pass 2
    read. The recorded map is checked before it is recorded, so a resumed run, which
    reads it back, writes a checked map."""
    if prepared.supplied is None or (fold is not None and fold.supplied is None):
        raise ValueError(
            "build-hybrid: the provenance about to be written has no record of the "
            "coordinates its sources supplied to be checked against (#261)"
        )
    if fold is None:
        check = require_observed_source_cpras if cpras else require_observed_provenance
        check(
            prepared.hg38_to_source, prepared.supplied, where="build-hybrid"
        )
        return
    assert fold.supplied is not None  # narrowed above
    require_observed_provenance(
        fold.hg38_to_source, prepared.supplied | fold.supplied, where="build-hybrid"
    )


def _fold_route(fold: _FoldInputs | None) -> Callable[[str], str | None] | None:
    """The ALID the fold resolved for an off-reference routing key, if any.

    The fold's key table is keyed by the encoded routing key, so a candidate is
    looked up exactly as its association was folded. ``None`` when nothing was
    folded. A named off-reference row with no usable association is not folded
    at all, so it has no entry and its name stays unspent (issue #255).
    """
    if fold is None or not len(fold.table.keys):
        return None
    shared_sorted = fold.shared_sorted
    alid_by_encoded = {
        int(value): shared_sorted[int(index)]
        for value, index in zip(
            fold.table.keys.tolist(), fold.table.shared_index.tolist(), strict=True
        )
    }

    def route(key: str) -> str | None:
        return alid_by_encoded.get(encode_key(key))

    return route


def _merge_off_reference_rsids(
    prepared: _PreparedBuild, fold: _FoldInputs | None
) -> _PreparedBuild:
    """Finish the harvested names over the final combined routing.

    The routing is the reference's for on-reference sites plus the fold's
    resolution for off-reference ones -- ONE map, ONE rekey in global
    `(rank, site)` order, ONE exact oracle over the merged result
    (`RoutedNames.finish`). That is what keeps a fold-routed name that sorts
    earlier from losing to a reference-routed one that sorts later (issue
    #255).

    A named off-reference row with no usable association anywhere is never
    folded, so its name is dropped with its variant: the single-pass axis is
    composed from the associations the build stores, and the two-pass axis drops
    such a variant after Pass 2 (#257), so the two axes and their names agree
    (spec §4).

    A fold runs only under a Variant Reference, whose names are always harvested
    (#258), so they are pending here; `RoutedNames.finish` refuses final ones
    rather than leave an Overflow row unnamed in silence.
    """
    # The shared table, the one that names a row (#472), is written from the
    # finished names, after this.
    return replace(prepared, names=prepared.names.finish(_fold_route(fold)))


def _fold_recorded_axis(
    prepared: _PreparedBuild,
    options: _BuildOptions,
    state: CheckpointState | None,
    fold: _FoldInputs,
) -> _PreparedBuild:
    """Fold this run's remaining columns under the axis the first run recorded.

    Nothing is resolved and nothing is measured here: the key table, the
    remap and the provenance are the first run's, which is the only way the
    columns folded after the interruption can land on the axis the ones before
    it did.
    """
    return _fold_under(prepared, options, state, fold)


def _fold_under(
    prepared: _PreparedBuild,
    options: _BuildOptions,
    state: CheckpointState | None,
    fold: _FoldInputs,
) -> _PreparedBuild:
    """Fold this run's columns under `fold`, then carry the axis it produced.

    The Dense row map this axis gives is saved to the release once, by the drop
    that follows (`_without_unassociated`), which leaves the final axis.
    """
    record = _admission_record(prepared, options, resume=True)
    # Found while resolving this run's off-reference keys; a recorded axis has none
    # to add, and the file its first run wrote stays.
    record.write_lift_collisions(fold.lift_drops.sources, keep_existing=True)
    _fold_unknown_spills(
        prepared.spill_dir,
        prepared.n_analyses,
        fold.table,
        fold.canonical,
        old_to_new=fold.old_to_new,
        n_workers=options.n_workers,
        record=record,
        shared_alids=fold.shared_sorted,
        marker_dir=_fold_marker_dir(state),
        already_folded=_folded_columns(state),
        unplaced=_FoldUnplaced(
            fold.lifted_away,
            fold.lift_drops.keys,
            frozenset(
                col
                for col, row in enumerate(prepared.manifest_rows)
                if row.source_assembly == "hg19"
            ),
        ),
    )
    # The fold's drops are each Analysis's too, so the summary is written again.
    record.finish()
    return _update_partition(
        prepared, fold.off_panel, fold.shared_sorted, fold.dense_to_shared, fold.hg38_to_source
    )


def _off_reference_fold_inputs(
    prepared: _PreparedBuild, options: _BuildOptions
) -> _FoldInputs | None:
    """Resolve the build's off-reference keys into the axis the fold runs under.

    ``None`` means no column spilled an off-reference key at all, so there is
    nothing to fold: the axis is Pass 1's partition and its provenance map.
    An empty but present resolution still folds -- every hashed row is checked
    exactly, and the fold then drops the unresolved rows as it always did.
    """
    off_reference = _resolve_off_reference_keys(prepared, options)
    if off_reference is None:
        return None
    resolved = off_reference.resolved
    # Named as the harvest's lift named each source: every reference is harvested
    # (#258), so a named source is never recorded blank.
    drops = prepared.lift_drops.found_by(resolved.lift_collisions)
    if not len(resolved.keys):
        return _FoldInputs(
            table=_EMPTY_KEY_TABLE,
            old_to_new=None,
            canonical=off_reference.canonical,
            off_panel=prepared.partition.off_panel_alids,
            shared_sorted=prepared.partition.shared_sorted,
            dense_to_shared=prepared.dense_to_shared,
            hg38_to_source=prepared.hg38_to_source,
            lifted_away=resolved.lifted_away,
            lift_drops=drops,
            supplied=SuppliedCoordinates.of_alids(resolved.origins),
        )
    table, old_to_new, index, off_panel, shared_sorted = _build_shared_key_table(
        prepared, resolved
    )
    dense_to_shared = index.lookup(prepared.partition.panel_sorted).astype(np.int32)
    log.info(
        "Single-pass build: %d off-reference variant(s) routed to the Ragged Overflow",
        len(off_panel) - prepared.partition.n_off_panel,
    )
    return _FoldInputs(
        table=table,
        old_to_new=old_to_new,
        canonical=off_reference.canonical,
        off_panel=off_panel,
        shared_sorted=shared_sorted,
        dense_to_shared=dense_to_shared,
        hg38_to_source=_merge_unknown_provenance(prepared.hg38_to_source, resolved),
        lifted_away=resolved.lifted_away,
        lift_drops=drops,
        supplied=SuppliedCoordinates.of_alids(resolved.origins),
    )


def _fold_marker_dir(state: CheckpointState | None) -> Path | None:
    """Where a fold records its per-column completions, or ``None`` without one.

    Created here rather than by the workers that write into it: those run in a
    forked pool, and a missing directory would be one ENOENT per column.
    """
    if state is None:
        return None
    marker_dir = state.path / FOLD_DIR
    marker_dir.mkdir(exist_ok=True)
    return marker_dir


def _record_axis(
    state: CheckpointState | None, prepared: _PreparedBuild, fold: _FoldInputs | None
) -> None:
    """Record the axis the fold is about to run under, before its first column.

    `None` for ``fold`` is the no-off-reference case: the axis is Pass 1's
    partition, and it is recorded all the same, because every phase after the
    fold reads it and none of them may re-derive it.
    """
    if state is None:
        return
    inputs = fold or _FoldInputs(
        table=_EMPTY_KEY_TABLE,
        old_to_new=None,
        canonical=_EMPTY_CANONICAL,
        off_panel=prepared.partition.off_panel_alids,
        shared_sorted=prepared.partition.shared_sorted,
        dense_to_shared=prepared.dense_to_shared,
        hg38_to_source=prepared.hg38_to_source,
    )
    # The dropped sources' identities first: the axis is resumable once axis.npz is
    # there, and a fold resumed without them would count the drops and never name them.
    write_lines(
        state.path / AXIS_LIFT_COLLISIONS,
        (
            "\t".join((*source, key))
            for source, key in zip(
                inputs.lift_drops.sources, inputs.lift_drops.spelled, strict=True
            )
        ),
    )
    save_npz(
        state.path / AXIS,
        keys=inputs.table.keys,
        shared_index=inputs.table.shared_index,
        old_to_new=(
            inputs.old_to_new if inputs.old_to_new is not None else np.empty(0, dtype=np.int64)
        ),
        canonical_values=inputs.canonical.values,
        dense_to_shared=inputs.dense_to_shared,
    )
    write_lines(state.path / AXIS_CANONICAL_RAW, inputs.canonical.raw.tolist())
    write_lines(state.path / AXIS_PANEL, prepared.partition.panel_sorted)
    write_lines(state.path / AXIS_OFF_PANEL, inputs.off_panel)
    write_lines(state.path / AXIS_SHARED, inputs.shared_sorted)
    write_lines(
        state.path / AXIS_LIFTED_AWAY,
        [f"{key}\t{reason}" for key, reason in sorted(inputs.lifted_away.items())],
    )
    write_str_map(state.path / PROVENANCE_SOURCE, inputs.hg38_to_source)
    write_str_map(state.path / PROVENANCE_RSID, prepared.names.rsid_by_alid)
    # A run resumed after the fold harvests nothing, so the count is kept here.
    _record_disputes(state, prepared.names)


def _recorded_axis(state: CheckpointState | None) -> _FoldInputs | None:
    """The axis an interrupted fold left behind, or ``None`` when there is none."""
    if state is None or not (state.path / AXIS).exists():
        return None
    arrays = load_npz(state.path / AXIS)
    old_to_new = arrays["old_to_new"]
    return _FoldInputs(
        table=KeyTable(keys=arrays["keys"], shared_index=arrays["shared_index"]),
        old_to_new=old_to_new if len(old_to_new) else None,
        canonical=CanonicalRawKeys(
            values=arrays["canonical_values"],
            raw=np.array(read_lines(state.path / AXIS_CANONICAL_RAW), dtype=RAW_KEY_DTYPE),
        ),
        off_panel=read_lines(state.path / AXIS_OFF_PANEL),
        shared_sorted=read_lines(state.path / AXIS_SHARED),
        dense_to_shared=arrays["dense_to_shared"].astype(np.int32),
        hg38_to_source=read_str_map(state.path / PROVENANCE_SOURCE),
        lifted_away=_recorded_lifted_away(state),
        lift_drops=_recorded_lift_drops(state),
    )


def _recorded_lifted_away(state: CheckpointState) -> dict[str, LiftedAwayReason]:
    """The raw keys the first run's lift placed where no Store row can be, each with
    its Admission reason (#376, #410)."""
    rows = [line.split("\t") for line in _recorded_lines(state, AXIS_LIFTED_AWAY)]
    bad = [row for row in rows if len(row) != 2]
    if bad:
        raise ValueError(
            f"{state.path / AXIS_LIFTED_AWAY}: {len(bad)} line(s) are not a key and a "
            f"reason (first: {bad[0]!r}); the record cannot say why their rows were dropped"
        )
    return {key: LiftedAwayReason(reason) for key, reason in rows}


def _recorded_lift_drops(state: CheckpointState) -> LiftDrops:
    """The sources the first run's lift dropped as a collision, with their identities (#325)."""
    rows = [line.split("\t") for line in _recorded_lines(state, AXIS_LIFT_COLLISIONS)]
    return LiftDrops.read_back((DroppedSource(*row[:3]) for row in rows), (row[3] for row in rows))


def _recorded_lines(state: CheckpointState, name: str) -> list[str]:
    """The lines the first run's lift recorded in ``name``: the keys it placed where no
    Store row can be (#376, #410), or the sources it dropped as a collision (#325).

    A recorded axis always has the file, empty when nothing was dropped; a missing
    one is refused, since reading it as empty would publish the rows uncounted."""
    path = state.path / name
    if not path.exists():
        raise ValueError(
            f"The checkpoint at {state.path} records an axis but not {path.name}, which "
            f"this build writes beside it: the record is torn or predates this build. "
            f"Start the build again with --checkpoint."
        )
    return read_lines(path)


def _update_partition(
    prepared: _PreparedBuild,
    off_panel: list[str],
    shared_sorted: list[str],
    dense_to_shared: np.ndarray,
    hg38_to_source: dict[str, str | None],
) -> _PreparedBuild:
    """Return prepared build updated with final shared partition and provenance."""
    partition = replace(
        prepared.partition,
        off_panel_alids=off_panel,
        shared_sorted=shared_sorted,
        n_off_panel=len(off_panel),
        n_shared=len(shared_sorted),
    )
    return replace(
        prepared,
        partition=partition,
        dense_to_shared=dense_to_shared,
        hg38_to_source=hg38_to_source,
    )


def _drop_unassociated(
    prepared: _PreparedBuild, options: _BuildOptions, state: CheckpointState | None = None
) -> _PreparedBuild:
    """Drop the off-panel variants no Analysis holds an association of (#257).

    Runs once the fold has left every Overflow spill on the build's final axis. A
    checkpointed build records the drop before any spill is remapped, and a resume
    takes the recorded one: the spills it would scan may be remapped already.
    """
    drop = None if state is None else read_drop(state.path)
    if drop is None:
        drop = find_unassociated(
            _overflow_spills(prepared),
            prepared.partition.n_shared,
            prepared.dense_to_shared,
            options.n_workers,
        )
        if state is not None:
            record_drop(state.path, drop)
    shared = prepared.partition.shared_sorted
    dropped = [shared[i] for i in drop.dropped.tolist()]
    if dropped:
        log.info(
            "%d off-panel variant(s) hold no association and leave the axis (e.g. %s)",
            len(dropped),
            dropped[0],
        )
        remap_overflow_spills(
            _overflow_spills(prepared), drop, options.n_workers,
            None if state is None else state.path,
        )
    _admission_record(prepared, options, resume=True).write_unassociated_variants(dropped)
    prepared = _without_unassociated(prepared, drop, prepared.names.without(dropped))
    if state is not None:
        # Read back only once the fold is marked, by `_recorded_prepared`.
        write_str_map(state.path / PROVENANCE_RSID, prepared.names.rsid_by_alid)
        _record_disputes(state, prepared.names)
    return prepared


def _record_disputes(state: CheckpointState, names: RoutedNames) -> None:
    """What the harvest found disputed, for a run resumed after the fold, which harvests
    nothing again: the counts, and the variants the disputed keys reached (ADR 0112 §7)."""
    write_json(state.path / RSID_CONFLICTS, names.conflicts.as_dict())
    write_json(state.path / RSID_DISPUTED, {"alids": sorted(names.reached_by_dispute)})


def _without_unassociated(
    prepared: _PreparedBuild, drop: UnassociatedDrop, names: RoutedNames
) -> _PreparedBuild:
    """``prepared`` on the axis without the variants ``drop`` dropped, carrying
    ``names``, which name none of them. The Dense row map is saved to the release
    here, once, for the axis every later phase reads."""
    partition = prepared.partition
    shared_sorted = drop.kept(partition.shared_sorted)
    gone = set(partition.shared_sorted) - set(shared_sorted)
    dense_to_shared = drop.remap(prepared.dense_to_shared, "the Dense row map").astype(np.int32)
    np.save(dense_to_shared_path(prepared.staged.path), dense_to_shared)
    updated = _update_partition(
        prepared,
        [alid for alid in partition.off_panel_alids if alid not in gone],
        shared_sorted,
        dense_to_shared,
        {alid: source for alid, source in prepared.hg38_to_source.items() if alid not in gone},
    )
    return replace(
        updated,
        partition=replace(updated.partition, n_without_association=len(gone)),
        names=names,
    )


def _overflow_spills(prepared: _PreparedBuild) -> OverflowSpills:
    """The build's Overflow spills: one per Analysis column, in its spill directory."""
    return OverflowSpills(prepared.spill_dir, prepared.n_analyses)


def _route_studies(
    prepared: _PreparedBuild,
    options: _BuildOptions,
) -> _RoutedSpills:
    """Phase - Pass 2: read each study once and route every association into
    the dense spill or the overflow spill, here or in a fork pool whose workers
    inherit the route table (`fork_each`). Returns the {column: analysis_id}
    map the EAF survey keys, the pass start time the band writer's progress
    reports from, and each Analysis's declared-score dispositions for the shared
    manifest (stores #175)."""
    if prepared.table is None:
        raise ValueError("Pass 2 needs the route table, which a resume past the fold drops")
    rows = prepared.manifest_rows
    analysis_index = {row.trait_id: i for i, row in enumerate(rows)}
    id_by_col = {i: row.trait_id for i, row in enumerate(rows)}
    n_analyses = len(rows)
    log.info("Pass 2: routing %d analyses (n_workers=%d)", n_analyses, options.n_workers)
    pass2_start = time.monotonic()
    record = _admission_record(prepared, options, resume=False)
    context = _Pass2Context(
        prepared.table,
        prepared.spill_dir,
        prepared.info_score_policies,
        prepared.maf_policies,
        record,
        (prepared.partition.panel_sorted, prepared.partition.shared_sorted),
        folds=prepared.folds,
        lifted_away=prepared.lifted_away,
        lift_collided=prepared.lift_drops.keys,
        cpra_drops=prepared.cpra_drops,
        flags_unplaced=prepared.flags_unplaced,
    )
    tasks = [(analysis_index[row.trait_id], row) for row in rows]
    left_out = _LeftOut.none(n_analyses)
    routed = fork_each(_route_column, context, tasks, options.n_workers)
    seen: set[str] = set()
    for i, (col, dense_left_out, overflow_left_out, collided) in enumerate(routed):
        left_out.dense[col], left_out.overflow[col] = dense_left_out, overflow_left_out
        seen |= collided
        log_progress("Pass 2", i + 1, n_analyses, pass2_start, f"last: {id_by_col[col]}", every=25)
    # What Pass 2 really dropped; a fold adds the drops it resolves itself.
    record.write_lift_collisions(
        prepared.lift_drops.among(seen), cpra_keys=options.cpra is not None,
    )
    return _RoutedSpills(
        id_by_col=id_by_col,
        pass2_start=pass2_start,
        info_counts=require_associations(record.finish().counts),
        left_out=left_out,
    )


def _admission_record(
    prepared: _PreparedBuild, options: _BuildOptions, *, resume: bool
) -> AdmissionRecord:
    """The build's Admission record, opened for its Analyses in Manifest Row order."""
    log.info("Admission record: %s", options.admission_record)
    return AdmissionRecord.open(
        options.admission_record,
        [row.trait_id for row in prepared.manifest_rows],
        command="build-hybrid",
        resume=resume,
    )


def _verify_eaf_orientation(
    prepared: _PreparedBuild,
    routed: _RoutedSpills,
    options: _BuildOptions,
) -> _EafEvidence:
    """Phase - EAF orientation (issue #115): check both components at once,
    sampled on the shared axis so an Analysis whose frequencies live mostly in
    the overflow is checked on the same footing as one sitting on the panel.
    The components are sampled separately and merged, so an Analysis present
    in both contributes up to twice the per-Analysis budget -- more evidence
    than asked for, never less."""
    with log_phase(log, "EAF survey and orientation verification"):
        with log_phase(log, "EAF site hashes"):
            shared_hashes = site_hashes(prepared.partition.shared_sorted)
        dense_survey = survey_eaf_spills(
            prepared.spill_dir,
            routed.id_by_col,
            prepared.partition.shared_sorted,
            shared_hashes,
            row_map=prepared.dense_to_shared,
            n_workers=options.n_workers,
        )
        overflow_survey = survey_eaf_spills(
            prepared.spill_dir,
            routed.id_by_col,
            prepared.partition.shared_sorted,
            shared_hashes,
            suffix=OVERFLOW_SUFFIX,
            index_key="variant_index",
            n_workers=options.n_workers,
        )
        observations = dense_survey.observations
        for analysis_id, off_panel in overflow_survey.observations.items():
            observations[analysis_id].update(off_panel)
        report = _orientation_report(
            observations, options, panel_frequencies=panel_frequency_ids(prepared.analyses)
        )
    return _EafEvidence(
        dense_survey=dense_survey,
        overflow_survey=overflow_survey,
        report=report,
    )


def _orientation_report(
    observations: Mapping[str, Mapping[str, float]], options: _BuildOptions,
    *, panel_frequencies: frozenset[str] = frozenset(),
) -> EafOrientationReport:
    """The orientation check, against `--eaf-reference` or the build's consensus; an
    Increment's against its release's EAF Baselines (ADR 0112 §3, D1). Either way an
    Analysis whose frequencies are the LD panel's is not checked (ADR 0123)."""
    target = options.increment_of
    if target is None:
        return verify_eaf_orientation(
            observations,
            eaf_reference=options.eaf_reference,
            eaf_reference_ancestry=options.eaf_reference_ancestry,
            allow_unverified=options.allow_unverified_eaf,
            keys_are_cpras=options.cpra is not None,
            panel_frequencies=panel_frequencies,
        )
    sites = sorted({
        alid for analysis_id, observed in observations.items()
        if analysis_id not in panel_frequencies for alid in observed
    })
    report = check_eaf_orientation(
        observations, reference=target.eaf_reference(sites), n_sites=len(sites),
        panel_frequencies=panel_frequencies,
    )
    enforce_eaf_orientation(report, allow_unverified=options.allow_unverified_eaf)
    return report


def _verify_effect_consistency(
    manifest_rows: Sequence[ManifestRow], policies: DeclaredPolicies, n_workers: int
) -> EffectConsistencyReport:
    """Check each Analysis's stored z against its source's own p-value (#510, ADR 0069).

    The first phase that reads a source: each one's first rows, read once more by
    the check itself, before the axis is lifted, partitioned or routed, so a build
    that refuses does so before its hours of routing.
    """
    return verify_effect_consistency(
        [
            ConsistencySource(
                row.source,
                AnalysisRules(
                    row.trait_id,
                    info=policies.info[row.trait_id],
                    maf=policies.maf[row.trait_id],
                ),
                policies.p_value_tests.get(row.trait_id),
            )
            for row in manifest_rows
        ],
        n_workers=n_workers,
    )


def _plan_joint_encoding(
    prepared: _PreparedBuild,
    evidence: _EafEvidence,
    options: _BuildOptions,
) -> _EncodingPlan:
    """Phase - one encoding plan for both components (issue #119, ADR 0037).
    The Dense Component and the Ragged Overflow partition one Analysis's
    associations, so a shared result contract needs a shared encoding: their
    measurements are combined rather than either one taken alone. Materialises
    the Dense zarr skeleton under the plan and returns the effective chunks.

    This is the only site that measures the plan, and `_plan_phase` calls it
    only when no plan is recorded: a resumed run reloads the frozen one, because
    the Dense bands already on disk were written under exactly those codes.
    """
    measured = _combined_eaf(prepared, evidence)
    encoding = (
        StoreEncoding.decide(EncodingMeasurements(n_analyses=prepared.n_analyses, eaf=measured))
        if options.increment_of is None
        # An Increment's plan is its release's, `eaf` exact (ADR 0112 §3, §5).
        else options.increment_of.encoding_for(measured.has_eaf)
    )
    log.info("Encoding plan: %s", encoding.to_manifest())
    effective_chunks = create_dense_zarr(
        prepared.dense_staged,
        prepared.partition.n_panel,
        prepared.n_analyses,
        options.chunk_shape,
        options.dtype,
        encoding,
    )
    return _EncodingPlan(encoding=encoding, effective_chunks=effective_chunks)


def _combined_eaf(prepared: _PreparedBuild, evidence: _EafEvidence) -> EafMeasurements:
    """Both components' EAF measurements, merged into the plan's one input.

    Only a run that is *measuring* the plan has surveys; a resumed run reloads
    the plan instead of re-measuring it (issue #227).
    """
    dense, overflow = evidence.dense_survey, evidence.overflow_survey
    if dense is None or overflow is None:
        raise RuntimeError(
            "the encoding plan cannot be measured without both components' EAF surveys"
        )
    return combine_eaf_measurements(
        [
            dense.measurements(
                n_cells=prepared.partition.n_panel * prepared.n_analyses,
                n_variants=prepared.partition.n_panel,
            ),
            overflow.measurements(
                n_cells=overflow.n_spill_cells, n_variants=prepared.partition.n_shared
            ),
        ]
    )


def _write_dense_component_bands(
    prepared: _PreparedBuild,
    plan: _EncodingPlan,
    pass2_start: float,
    options: _BuildOptions,
) -> _DenseWritten:
    """Phase - the Dense band write, reusing the dense builder's band-streamer
    and top-hit harvest."""
    all_rows, all_cols, all_z, all_se, column_has_eaf = write_dense_bands(
        prepared.dense_staged,
        prepared.spill_dir,
        prepared.partition.n_panel,
        prepared.n_analyses,
        plan.effective_chunks,
        pass2_start,
        plan.encoding,
        options.n_workers,
    )
    return _DenseWritten(
        all_rows=all_rows,
        all_cols=all_cols,
        all_z=all_z,
        all_se=all_se,
        column_has_eaf=column_has_eaf,
    )


def _assemble_overflow(
    prepared: _PreparedBuild,
    options: _BuildOptions,
    *,
    consume_spills: bool = True,
    overflow_n: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> _OverflowAssembled:
    """Phase - assemble the Ragged Overflow CSR from the per-column overflow
    spills, in analysis order so CSR offsets align with analysis_index; the Analyses
    ``overflow_n`` holds carry their rows' whole N as judged (ADR 0117)."""
    log.info("Assembling Ragged Overflow CSR from %d columns", prepared.n_analyses)
    csr, overflow_has_eaf = assemble_overflow_csr(
        prepared.spill_dir,
        prepared.n_analyses,
        prepared.partition.n_shared,
        n_workers=options.n_workers,
        consume_spills=consume_spills,
        overflow_n=overflow_n,
    )
    return _OverflowAssembled(csr=csr, overflow_has_eaf=overflow_has_eaf)


def _stamp_analyses(
    prepared: _PreparedBuild,
    dense: _DenseWritten,
    overflow: _OverflowAssembled,
    evidence: _EafEvidence,
) -> list[Analysis]:
    """Stamp each Analysis's eaf_scope (ADR 0036) and orientation columns.
    eaf_scope is the union of what the two components stored, so neither
    analyses.tsv may be written until both have been read."""
    return apply_build_evidence(
        apply_eaf_scope(prepared.analyses, dense.column_has_eaf | overflow.overflow_has_eaf),
        evidence.report,
        prepared.consistency,
    )


def _write_overflow_eaf_plane(
    prepared: _PreparedBuild,
    plan: _EncodingPlan,
    overflow: _OverflowAssembled,
) -> None:
    """Phase - write the Ragged Overflow's frequency half before the SE fit.

    The `eaf` plane's encoding is decided before the joint fit runs, so writing
    the plane here lets both the fit and its byte measurement read the
    frequencies a reader will get back, instead of each re-encoding every cell
    (issue #232). The write also creates the component's zarr group exactly
    once; the later SE flush adds to that group rather than replacing it. A
    build failing in between is discarded whole by the staged release, and the
    group it leaves carries no `completion_state` for a later phase to mistake
    for a finished component."""
    log.info(
        "Ragged Overflow eaf plane: writing %d associations", overflow.csr.n_associations
    )
    overflow.csr.write_eaf_plane(prepared.staged.path, plan.encoding)


def _fit_joint_se(
    prepared: _PreparedBuild,
    plan: _EncodingPlan,
    overflow: _OverflowAssembled,
    options: _BuildOptions,
) -> tuple[StoreEncoding, np.ndarray | None]:
    """Phase - one SE model and one decision across both components. They
    partition the same Analyses, so fitting or gating either in isolation
    could leave the shared manifest describing only half of the data it
    governs. The Dense row chunks fit, measure and rewrite across
    ``--n-workers`` (issue #221); the Overflow cells arrive as a streamed
    source that reads its frequencies back from the plane
    ``_write_overflow_eaf_plane`` already wrote (issue #232)."""
    dense_group = prepared.dense_staged.arrays(mode="a")
    return optimise_dense_se_joint(
        dense_group,
        plan.encoding,
        # A streamed source, not the materialised bundle: on OGS-00011 the flat
        # planes are 15,078,327,210 cells, and building them cost 85.8 bytes a
        # cell -- 1.29 TB on a 1,006 GB host (issue #228).
        overflow=overflow.csr.se_fit_source(),
        n_workers=options.n_workers,
        residual=options.increment_of is None,
        keep_exact=_keeps_exact_se(options),
    )


def _keeps_exact_se(options: _BuildOptions) -> bool:
    """Whether this build is an Increment that carries its exact SEs (`se_exact`)."""
    return options.increment_of is not None and options.increment_of.owes_exact_se


def _finish_dense_component(
    prepared: _PreparedBuild,
    dense: _DenseWritten,
    analyses: list[Analysis],
    encoding: StoreEncoding,
    evidence: _EafEvidence,
    options: _BuildOptions,
    cpra: CpraDeclarations | None,
) -> dict[str, Any]:
    """Phase - finish the Dense Component: top-hit index (after the SE decision --
    the index carries the values a query reads back) and manifest.json. It writes
    no `analyses.tsv` of its own (#472): the shared root's, written later, counts
    both components (issue #107)."""
    write_top_hit_indexes_for_store(
        prepared.dense_dir,
        dense.all_rows,
        dense.all_cols,
        dense.all_z,
        dense.all_se,
        encoding,
        n_workers=options.n_workers,
    )
    eaf_provenance = evidence.report.provenance(allow_unverified=options.allow_unverified_eaf)
    _write_dense_manifest(
        prepared.dense_staged,
        options.store_id,
        options.release_id,
        prepared.partition.n_panel,
        prepared.n_analyses,
        options.chain_file,
        options.dtype,
        options.chunk_shape,
        encoding=encoding,
        eaf_orientation=eaf_provenance,
        association_coverage=options.association_coverage,
        cpra=cpra,
    )
    return eaf_provenance


def _flush_overflow_component(
    staged: StagedRelease,
    csr: RaggedCSRWriter,
    encoding: StoreEncoding,
    se_coefficients: np.ndarray | None,
    n_shared: int,
    identity: ReleaseIdentity,
    *,
    exact_se: bool = False,
) -> int:
    """Flush the assembled overflow CSR's `n` plane, where the root's plan declares one
    (ADR 0117), and its SE half into the zarr group the eaf
    write created (with ``exact_se``, an Increment's `se_exact` too), build its
    top-hit index, and (ADR 0060) its by-variant index.
    The group already holds the frequency half; this adds to it rather than
    replacing it (issue #232).  Returns the overflow association count the
    shared manifest's provenance records.  Each step logs its start and elapsed
    time (issue #221)."""
    log.info("Ragged Overflow CSR flush: start (%d associations)", csr.n_associations)
    started = time.monotonic()
    csr.write_n_plane(staged.path, encoding)
    csr.flush_se(staged.path, encoding, se_coefficients=se_coefficients, exact_se=exact_se)
    log.info("Ragged Overflow CSR flush: done in %s", format_duration(time.monotonic() - started))
    n_overflow = csr.n_associations
    log.info("Building Ragged Overflow top-hit index")
    build_ragged_top_hit_indexes(staged.path, encoding=encoding, identity=identity)
    log.info("Building Ragged Overflow by-variant index (%d variants)", n_shared)
    build_variant_index(staged.path, n_axis=n_shared)
    return n_overflow


def _info_score_counts_fields(counts: AdmissionCounts) -> dict[str, int]:
    """One Analysis's admitted-row dispositions, as the store records them.

    The `associations_` prefix is load-bearing: the denominator is the
    associations the Analysis's Source Reader yielded after its own effect/SE
    admission, not the canonical rows the resolver's `canonical_rows_*`
    diagnostics count (stores #175). `associations_retained` is the rows the
    combined INFO-then-MAF rule admits, so it matches the resolver's
    `canonical_rows_retained` on the same population (stores #176).
    """
    info = counts.info
    return {
        "associations_observed": info.observed,
        "associations_retained": counts.admitted,
        "associations_below_threshold": info.below_threshold,
        "associations_missing": info.missing,
        "associations_malformed": info.malformed,
        "associations_nonfinite": info.nonfinite,
        "associations_out_of_range": info.out_of_range,
        "associations_usable": info.usable,
    }


def _info_score_provenance(
    prepared: _PreparedBuild, counts_by_id: Mapping[str, AdmissionCounts]
) -> dict[str, Any] | None:
    """The `provenance["info_score"]` block a store records (stores #175, #176).

    `None` when no Analysis's row carried an INFO policy -- an absent block
    means the manifest declared no policy at all, so a legacy table builds a
    manifest byte for byte as it did before this filter existed. When the block
    is written, every Analysis appears in table order, so the list is the whole
    table rather than only the rows a threshold dropped. A declared score with no
    usable value reports `no_usable_scores`; its rows are all retained.
    """
    policies = prepared.info_score_policies
    if all(policy.state is InfoScoreState.LEGACY_ABSENT for policy in policies.values()):
        return None
    return {
        "analyses": [
            {
                "analysis_id": row.trait_id,
                "info_score_state": declared_score_state(
                    policies[row.trait_id], counts_by_id[row.trait_id].info.usable
                ).value,
                "info_score_threshold": policies[row.trait_id].info_score_threshold,
                **_info_score_counts_fields(counts_by_id[row.trait_id]),
            }
            for row in prepared.manifest_rows
        ]
    }


def _maf_provenance(
    prepared: _PreparedBuild, counts_by_id: Mapping[str, AdmissionCounts]
) -> dict[str, Any] | None:
    """The `provenance["maf"]` block a store records (stores #176).

    `None` when no Analysis's row carried a numeric MAF threshold, so a table
    that never declares one builds exactly as it did before this filter
    existed. The counts are the associations the Source Reader yielded, the same
    population as the INFO block beside it; a row both filters would drop for a
    threshold is counted under INFO, not here. `associations_missing` counts the
    rows with no usable frequency, and under a `filtered` policy those are rows
    the build dropped (opengwasdb#331): it is not a retained-but-unjudged tally.
    """
    policies = prepared.maf_policies
    if all(policy.state is MafState.UNAVAILABLE for policy in policies.values()):
        return None
    return {
        "analyses": [
            {
                "analysis_id": row.trait_id,
                "maf_state": policies[row.trait_id].state.value,
                "maf_threshold": policies[row.trait_id].maf_threshold,
                "associations_below_threshold": counts_by_id[row.trait_id].maf_below_threshold,
                "associations_missing": counts_by_id[row.trait_id].maf_missing,
            }
            for row in prepared.manifest_rows
        ]
    }


def _write_shared_metadata(
    prepared: _PreparedBuild,
    components: _ComponentResult,
    options: _BuildOptions,
    n_overflow: int,
) -> None:
    """Phase - the shared union table and shared metadata: the Hybrid
    manifest (again before analyses.tsv), then the root variant axis
    and analyses.tsv whose Top-Hit Counts are the Dense Component's and Ragged
    Overflow's counts summed (ADR 0032). Write the shared axis first so its
    dbSNP counts and input identity accompany the manifest before any reader
    opens the release."""
    dbsnp_provenance = write_variant_table(
        prepared.staged.path,
        prepared.partition.shared_sorted,
        prepared.hg38_to_source,
        prepared.names.rsid_by_alid,
        cpras=components.cpra is not None,
        dbsnp=options.dbsnp_input,
    )
    collisions = _write_collision_record(prepared, components)
    _write_hybrid_manifest(
        prepared.staged,
        options.store_id,
        options.release_id,
        n_variants=prepared.partition.n_shared,
        n_analyses=prepared.n_analyses,
        n_panel=prepared.partition.n_panel,
        n_off_panel=prepared.partition.n_off_panel,
        n_overflow=n_overflow,
        chain_file=options.chain_file,
        chunk_shape=options.chunk_shape,
        dtype=options.dtype,
        encoding=components.encoding,
        eaf_provenance=components.eaf_provenance,
        info_score=_info_score_provenance(prepared, components.info_counts),
        maf=_maf_provenance(prepared, components.info_counts),
        variant_reference=(
            str(options.variant_reference) if options.variant_reference is not None else None
        ),
        column_map=column_map_provenance(prepared.manifest_rows),
        association_coverage=options.association_coverage,
        cpra=components.cpra,
        dbsnp_provenance=dbsnp_provenance,
        records=_build_records(prepared, options, collisions),
        sample_size=components.sample_size,
    )
    analyses = components.analyses
    if components.cpra is not None:  # a 0.4.0 build records each Observed MAF Floor (#568)
        analyses = with_release_floors(prepared.staged.path, analyses, options.n_workers)
    dense_counted = add_hit_counts(prepared.dense_dir, analyses)
    shared_analyses = add_hit_counts(prepared.staged.path, dense_counted)
    write_analyses_tsv(prepared.staged.path, shared_analyses)
    _require_written_axes(prepared, components)


def _write_collision_record(
    prepared: _PreparedBuild, components: _ComponentResult
) -> CollisionRecord | None:
    """Every 0.3-series build records its collided rows, none included, so a splice reads
    the record rather than inferring a collision (spec §2c, ADR 0112 §7); a 0.4.0 build
    records none. The rows are those of the map the shared table was just written from."""
    if components.cpra is not None:
        return None
    collisions = CollisionRecord.of(
        collided_rows(prepared.partition.shared_sorted, prepared.hg38_to_source))
    collisions.write(prepared.staged.path)
    return collisions


def _require_written_axes(prepared: _PreparedBuild, components: _ComponentResult) -> None:
    """The table just written must be the table the resolved map describes: a partial
    harvest loss, an off-reference row dropped from the write, or a table written from a
    stale map fails here, on the bytes a query reads, rather than being trusted from the
    map that produced them (issue #255). The Dense Component names its rows through
    `dense_to_shared` alone (#472): each must reach the shared row of its own panel
    variant."""
    if components.cpra is None:
        prepared.names.require_written(prepared.staged.path, prepared.partition.shared_sorted)
    require_panel_mapped(
        prepared.staged.path, prepared.dense_to_shared, prepared.partition.panel_sorted,
        cpras=components.cpra is not None,
    )


def _prepare_build(
    staged: StagedRelease,
    manifest_rows: list[ManifestRow],
    policies: DeclaredPolicies,
    options: _BuildOptions,
    consistency: EffectConsistencyReport,
    spill_dir: Path | None = None,
) -> _PreparedBuild:
    """Seam - preparation: lifting, partition/routing and the Dense skeleton,
    then the routing index and spill directory. Nothing here reads a spill;
    the returned record is the whole handoff to the spill-lifetime seam.

    ``spill_dir`` names where the spills go: a checkpointed build hands in its
    own directory, so a failure leaves them where the resume looks for them
    (issue #227), and everything else gets this invocation's private mkdtemp.
    """
    axis = _lift_and_partition(staged, manifest_rows, options)
    dense_to_shared = _write_dense_component_skeleton(staged, axis)
    if spill_dir is None:
        spill_dir = Path(
            mkdtemp(
                prefix=f".{options.out.name}.hybridspill.",
                dir=staged.path.parent,
            )
        )
    else:
        spill_dir.mkdir(parents=True, exist_ok=True)
    return _PreparedBuild(
        staged=staged,
        dense_dir=axis.dense_dir,
        dense_staged=axis.dense_staged,
        partition=axis.partition,
        manifest_rows=manifest_rows,
        info_score_policies=policies.info,
        maf_policies=policies.maf,
        analyses=axis.analyses,
        hg38_to_source=axis.hg38_to_source,
        names=axis.names,
        dense_to_shared=dense_to_shared,
        spill_dir=spill_dir,
        table=axis.table,
        n_analyses=len(manifest_rows),
        consistency=consistency,
        lifted_away=axis.lifted_away,
        lift_drops=axis.lift_drops,
        folds=axis.folds,
        supplied=axis.supplied,
        cpra_drops=axis.cpra_drops,
        flags_unplaced=axis.flags_unplaced,
    )


def _off_reference_spill_bytes(spill_dir: Path) -> tuple[int, int]:
    """``(encoded key bytes, raw side-file bytes)`` for a Pass 2 spill directory.

    Read after Pass 2 and before the ``.unk`` spills are folded away, so the peak
    scratch the off-reference keys cost is visible in the build log (issue #218).
    """
    encoded = side = 0
    for path in spill_dir.iterdir():
        if path.name.endswith(".unk.npz"):
            encoded += path.stat().st_size
        elif path.name.endswith(".unk.raw"):
            side += path.stat().st_size
    return encoded, side


def _build_components(
    prepared: _PreparedBuild,
    options: _BuildOptions,
    state: CheckpointState | None = None,
) -> tuple[_PreparedBuild, _ComponentResult]:
    """Seam - the spill-lifetime build: Pass 2 routing, EAF verification,
    joint encoding, the component writes (Dense bands, Overflow CSR, shared SE
    fit, Dense top hits/manifest/analyses.tsv). Returns the (possibly
    repartitioned) prepared build alongside the components, because a
    variant-reference build learns its off-reference variants only here.

    An ordinary build removes its private spills here. A checkpoint owns its
    spills until publication succeeds: the tail needs the Overflow plates again
    if finalisation or the atomic commit fails (issue #227).
    """
    spill_dir = prepared.spill_dir
    try:
        return _run_build_phases(prepared, options, state)
    finally:
        if state is None:
            shutil.rmtree(spill_dir, ignore_errors=True)


def _run_build_phases(
    prepared: _PreparedBuild,
    options: _BuildOptions,
    state: CheckpointState | None,
) -> tuple[_PreparedBuild, _ComponentResult]:
    """Walk the build's phases, re-entering at the one the checkpoint recorded.

    A phase whose completion the checkpoint records is reloaded from it; one it
    does not is computed, its product recorded and its marker set. The tail
    after the recorded phases runs wholesale either way. Without a checkpoint
    every phase is computed, which is the build this seam has always run.
    """
    routed = _pass2_phase(prepared, options, state)
    prepared = _fold_phase(prepared, options, state)
    evidence = _orientation_phase(prepared, routed, options, state)
    plan = _plan_phase(prepared, evidence, options, state)
    dense = _dense_bands_phase(prepared, plan, routed, options, state)
    return _tail_phase(prepared, routed, plan, dense, evidence, options, state)


def _pass2_phase(
    prepared: _PreparedBuild, options: _BuildOptions, state: CheckpointState | None
) -> _RoutedSpills:
    """Phase - Pass 2: route each study once, or reload the recorded routing.

    What a resume reloads is each Analysis's Admission counts (stores #175),
    which the shared manifest's `provenance.info_score` is written from and
    which nothing else can recover: they are what the sources yielded, not a
    function of the store. They are the Admission record's parts, which a
    resumed run keeps.
    """
    if state is not None and state.has("pass2"):
        return _recorded_routing(prepared, options, state)
    routed = _route_studies(prepared, options)
    _log_spill_bytes(prepared.spill_dir)
    if state is not None:
        _record_pass2_product(state, routed)
    return routed


def _log_spill_bytes(spill_dir: Path) -> None:
    """Log the off-reference scratch Pass 2 has just spilled (issue #218)."""
    encoded_bytes, side_bytes = _off_reference_spill_bytes(spill_dir)
    log.info(
        "Pass 2 off-reference spill: %.2f GiB encoded keys + %.2f GiB raw side files",
        encoded_bytes / 2**30,
        side_bytes / 2**30,
    )


def _record_pass2_product(state: CheckpointState, routed: _RoutedSpills) -> None:
    """Record Pass 2's product: its plates, with their sizes, so a resume can
    refuse a spill directory that lost one rather than build a store short of
    the associations it claims. Its Admission counts are the Admission record's;
    what it left out for an SE above `float16`'s range is recorded here, as
    nothing else can recover it (issue #338).
    """
    record_plates(state.path, (path.name for path in state.spill_dir.iterdir()))
    write_json(state.path / SE_OUT_OF_RANGE, routed.left_out.payload())
    mark_phase(state.path, "pass2")


def _recorded_routing(
    prepared: _PreparedBuild, options: _BuildOptions, state: CheckpointState
) -> _RoutedSpills:
    """Rebuild the routing records a resumed run does not route again: the
    counts are re-read from the Admission record's parts, and a record that
    lost one is refused; what Pass 2 left out for its SE, from the checkpoint."""
    record = _admission_record(prepared, options, resume=True)
    return _RoutedSpills(
        id_by_col={col: row.trait_id for col, row in enumerate(prepared.manifest_rows)},
        pass2_start=time.monotonic(),
        info_counts=require_associations(record.finish().counts),
        left_out=_LeftOut.from_payload(
            read_json(state.path / SE_OUT_OF_RANGE), prepared.n_analyses
        ),
    )


def _fold_phase(
    prepared: _PreparedBuild, options: _BuildOptions, state: CheckpointState | None
) -> _PreparedBuild:
    """Phase - the off-reference fold, or the axis a completed fold left.

    When the fold is recorded the incoming prepared build already carries the
    post-fold axis: `_resume_prepared` rebuilt it from the checkpoint rather
    than re-deriving it, so there is nothing left to fold. When it is not, the
    fold runs -- under the recorded axis if the interrupted run got as far as
    writing one, and under a freshly resolved one otherwise -- and then the
    off-panel variants it leaves with no association are dropped (#257).
    """
    if state is None:
        return _drop_unassociated(_finalise_reference_partition(prepared, options), options)
    if state.has("fold"):
        return prepared
    prepared = _finalise_reference_partition(prepared, options, state)
    prepared = _drop_unassociated(prepared, options, state)
    record_plates(
        state.path,
        [
            *(f"{col}.npz" for col in range(prepared.n_analyses)),
            *(overflow_spill_name(col) for col in range(prepared.n_analyses)),
            *_sample_size_plates(prepared.n_analyses),
        ],
    )
    mark_phase(state.path, "fold")
    return prepared


def _orientation_phase(
    prepared: _PreparedBuild,
    routed: _RoutedSpills,
    options: _BuildOptions,
    state: CheckpointState | None,
) -> _EafEvidence:
    """Phase - EAF orientation, or the report a resumed run reloads.

    The report is reloaded only when the plan it fed is recorded as well: a
    crash inside the plan phase leaves it to be measured again, and the plan is
    measured from these surveys, so they are recomputed on the spills that are
    still there. Recomputing the report is safe -- it is a pure function of the
    same retained frequencies -- and the recorded one is not rewritten.
    """
    if state is not None and state.has("orientation") and state.has("plan"):
        return _recorded_evidence(state)
    evidence = _verify_eaf_orientation(prepared, routed, options)
    if state is not None and not state.has("orientation"):
        write_json(state.path / ORIENTATION, _report_payload(evidence.report))
        mark_phase(state.path, "orientation")
    return evidence


def _recorded_evidence(state: CheckpointState) -> _EafEvidence:
    """The orientation report alone, which is all a resumed run still reads."""
    return _EafEvidence(
        dense_survey=None,
        overflow_survey=None,
        report=_report_from_payload(read_json(state.path / ORIENTATION)),
    )


def _plan_phase(
    prepared: _PreparedBuild,
    evidence: _EafEvidence,
    options: _BuildOptions,
    state: CheckpointState | None,
) -> _EncodingPlan:
    """Phase - the joint encoding plan, frozen before the first band write.

    The plan is measured from the data and the Dense bands are written under it,
    so a resumed run reloads it verbatim: re-measuring could choose different
    codes for cells already written, which no later check would catch. The order
    is what makes that safe -- the marker is set after the plan (and the Dense
    zarr skeleton it creates) is on disk, and the first band write happens after
    that, so a plan that has to be measured again has no bands to contradict.
    """
    if state is not None and state.has("plan"):
        return _recorded_plan(state, prepared.dense_staged.data_path)
    judged = _judge_sample_sizes(prepared, options)
    plan = _plan_joint_encoding(prepared, evidence, options)
    n_panel = prepared.partition.n_panel
    write_dense_grid(
        prepared.dense_staged.arrays(mode="a"), dense_columns(judged, n_panel), n_panel
    )
    plan = replace(
        plan, keeps_n=judged.flagged, sample_size=judged.provenance,
        overflow_n=overflow_whole(judged),
    )
    if state is not None:
        _record_plan(state, plan, prepared.dense_staged.data_path)
    return plan


def _record_plan(state: CheckpointState, plan: _EncodingPlan, dense_data: Path) -> None:
    """Record the plan, and its N: the Overflow N it judged, and the size of that record
    and of each file of the N grid it staged, which no later phase writes again."""
    save_overflow_whole(state.path / PLAN_SAMPLE_SIZES, plan.overflow_n)
    write_json(
        state.path / PLAN,
        {
            "encoding": plan.encoding.to_manifest(),
            "effective_chunks": list(plan.effective_chunks),
            "keeps_n": list(plan.keeps_n),
            "sample_size": plan.sample_size,
            "files": {
                "checkpoint": file_sizes(state.path, [state.path / PLAN_SAMPLE_SIZES]),
                "dense": file_sizes(dense_data, _staged_grid_files(dense_data)),
            },
        },
    )
    mark_phase(state.path, "plan")


def _staged_grid_files(dense_data: Path) -> list[Path]:
    """Every file of the Dense Component's staged N grid, under its `data.zarr`; none
    where no Analysis is flagged."""
    grid = dense_data / N_GRID_ARRAY
    return [path for path in grid.rglob("*") if path.is_file()] if grid.exists() else []


def _judge_sample_sizes(prepared: _PreparedBuild, options: _BuildOptions) -> SampleSizeJudgement:
    """Which Analyses keep their per-variant N, judged over both components' spills
    after the fold (ADR 0117), before anything is written under the plan: an N below 1
    stops the build here. An Increment keeps its own, which a splice carries (#587)."""
    partition = prepared.partition
    return judge_hybrid_sample_sizes(
        prepared.spill_dir, prepared.analyses, prepared.manifest_rows,
        (partition.panel_sorted, partition.shared_sorted), grid=options.cpra is not None,
    )


def _recorded_plan(state: CheckpointState, dense_data: Path) -> _EncodingPlan:
    """The plan a resumed run must write its remaining bands under, refused unless the
    N it staged and recorded are on disk as written and hold every kept Analysis."""
    recorded = read_json(state.path / PLAN)
    _require_recorded_n(state, dense_data, recorded)
    keeps_n = tuple(recorded["keeps_n"])
    record = state.path / PLAN_SAMPLE_SIZES
    overflow_n = load_overflow_whole(record)
    missing = sorted(set(keeps_n) - set(overflow_n))
    if missing:
        raise ValueError(
            f"The checkpoint's {record.name} at {record} holds no Overflow N for "
            f"analysis_index {missing[0]}, which its plan keeps: resumed, its Overflow "
            "cells would read as missing. Start the build again with --checkpoint."
        )
    return _EncodingPlan(
        encoding=StoreEncoding.from_manifest(recorded["encoding"]),
        effective_chunks=tuple(recorded["effective_chunks"]),
        keeps_n=keeps_n,
        sample_size=recorded.get("sample_size"),
        overflow_n=overflow_n,
    )


def _require_recorded_n(
    state: CheckpointState, dense_data: Path, recorded: Mapping[str, Any]
) -> None:
    """The plan's N record and staged N grid, each the size it was written at."""
    files = recorded.get("files")
    if not isinstance(files, dict):
        raise ValueError(
            f"The checkpoint at {state.path} records no sizes for its plan's N, so its "
            f"{PLAN_SAMPLE_SIZES} and staged N grid cannot be checked. Start the build "
            "again with --checkpoint."
        )
    require_file_sizes(state.path, state.path, files["checkpoint"], "the plan's Overflow N")
    require_file_sizes(state.path, dense_data, files["dense"], "the staged N grid")


def _dense_bands_phase(
    prepared: _PreparedBuild,
    plan: _EncodingPlan,
    routed: _RoutedSpills,
    options: _BuildOptions,
    state: CheckpointState | None,
) -> _DenseWritten:
    """Phase - the Dense band write, or the harvest a completed write left.

    The band write unlinks each column's dense spill once both its passes have
    read it, so its top-hit harvest has to be recorded: a resumed run cannot
    re-write the bands from spills that are gone, and the finish phase needs the
    candidates whether the bands were just written or written hours ago.
    """
    if state is not None and state.has("dense_bands"):
        return _recorded_hits(state)
    dense = _write_dense_component_bands(prepared, plan, routed.pass2_start, options)
    if state is not None:
        save_npz(
            state.path / HITS,
            all_rows=dense.all_rows,
            all_cols=dense.all_cols,
            all_z=dense.all_z,
            all_se=dense.all_se,
            column_has_eaf=dense.column_has_eaf,
        )
        record_plates(
            state.path, (overflow_spill_name(col) for col in range(prepared.n_analyses))
        )
        mark_phase(state.path, "dense_bands")
    return dense


def _recorded_hits(state: CheckpointState) -> _DenseWritten:
    """The Dense band write's own products, as the finish phase reads them."""
    arrays = load_npz(state.path / HITS)
    return _DenseWritten(
        all_rows=arrays["all_rows"],
        all_cols=arrays["all_cols"],
        all_z=arrays["all_z"],
        all_se=arrays["all_se"],
        column_has_eaf=arrays["column_has_eaf"],
    )


def _tail_phase(
    prepared: _PreparedBuild,
    routed: _RoutedSpills,
    plan: _EncodingPlan,
    dense: _DenseWritten,
    evidence: _EafEvidence,
    options: _BuildOptions,
    state: CheckpointState | None,
) -> tuple[_PreparedBuild, _ComponentResult]:
    """Phase - everything after the Dense band write, re-run wholesale.

    No marker, deliberately (issue #227): the CSR assembly, the frequency
    plane, the joint SE fit, the Dense finish and the Overflow flush are cheap
    beside the phases above once the spills and the plan are in hand, and each
    is idempotent over what a failed attempt left -- the frequency plane is
    recreated, zarr chunk writes and the top-hit tiers are replaced, the
    manifest and analyses are rewritten. The `.ovf` plates survive a
    checkpointed run precisely so the CSR can be re-assembled here.
    """
    overflow = _assemble_overflow(
        prepared, options, consume_spills=state is None, overflow_n=plan.overflow_n
    )
    analyses = _stamp_analyses(prepared, dense, overflow, evidence)
    if options.cpra is not None:  # a 0.4.0 build says what its N are (ADR 0117)
        analyses = with_sample_size_scopes(analyses, plan.keeps_n)
    _write_overflow_eaf_plane(prepared, plan, overflow)
    encoding, se_coefficients = _fit_joint_se(prepared, plan, overflow, options)
    left_out = routed.left_out
    # The Dense Component counts its own cells; the root both components, which
    # partition an Analysis's associations (issue #338, as ADR 0032's counts do).
    cpra = _hybrid_cpra_declarations(options.cpra, prepared.staged.path, routed.info_counts)
    dense_encoding, root_encoding = plan.components(encoding)
    eaf_provenance = _finish_dense_component(
        prepared, dense, with_se_out_of_range(analyses, left_out.dense), dense_encoding,
        evidence, options, cpra,
    )
    overflow_left_out = left_out.overflow + overflow.csr.se_out_of_range
    return prepared, _ComponentResult(
        csr=overflow.csr,
        encoding=root_encoding,
        sample_size=plan.sample_size,
        se_coefficients=se_coefficients,
        eaf_provenance=eaf_provenance,
        analyses=with_se_out_of_range(analyses, left_out.dense + overflow_left_out),
        info_counts=routed.info_counts,
        cpra=cpra,
    )


def _hybrid_cpra_declarations(
    cpra: CpraBuild | None, path: Path, counts: Mapping[str, AdmissionCounts],
) -> CpraDeclarations | None:
    if cpra is None:
        return None
    return replace(cpra.declared(counts), admission_counts_sha256=write_build_counts(path, counts))


def _finalise_store(
    prepared: _PreparedBuild,
    components: _ComponentResult,
    options: _BuildOptions,
) -> HybridBuildResult:
    """Seam - finalisation: flush the Overflow CSR and build its top-hit
    index, then write the Hybrid manifest and the shared union table/metadata
    that make the store complete, and construct the result."""
    n_overflow = _flush_overflow_component(
        prepared.staged,
        components.csr,
        components.encoding,
        components.se_coefficients,
        prepared.partition.n_shared,
        ReleaseIdentity(options.store_id, options.release_id),
        exact_se=_keeps_exact_se(options),
    )
    _write_shared_metadata(prepared, components, options, n_overflow)
    log.info(
        "Hybrid build complete: %d shared variants (%d panel + %d off-panel), "
        "%d analyses, %d overflow associations",
        prepared.partition.n_shared,
        prepared.partition.n_panel,
        prepared.partition.n_off_panel,
        prepared.n_analyses,
        n_overflow,
    )
    return HybridBuildResult(
        output_path=options.out,
        n_variants=prepared.partition.n_shared,
        n_analyses=prepared.n_analyses,
        n_panel=prepared.partition.n_panel,
        n_off_panel=prepared.partition.n_off_panel,
        n_overflow=n_overflow,
        rsid_conflicts=prepared.names.conflicts,
        n_off_panel_without_association=prepared.partition.n_without_association,
    )


# ── Public build entry point ─────────────────────────────────────────────────


def build_hybrid_from_vcf_manifest(
    manifest_path: str | Path, output_path: str | Path, *,
    reference_panel: str | Path | None = None, variant_reference: str | Path | None = None,
    chain_file: str | Path | None = None, store_id: str, release_id: str,
    liftover_failure_threshold: float = 0.01, chunk_shape: tuple[int, int] = DEFAULT_CHUNK_SHAPE,
    dtype: str = DEFAULT_DTYPE, overwrite: bool = False, n_workers: int = 1,
    eaf_reference: str | Path | None = None, eaf_reference_ancestry: str | None = None,
    allow_unverified_eaf: bool = False, source_reader_capability: str | None = None,
    source_assembly: str | None = None, checkpoint: bool = False, resume: bool = False,
    column_map: ColumnMap | str | Path | None = None, on_rsid_conflict: str = "refuse",
    association_coverage: AssociationCoverage | str = AssociationCoverage.GWAS,
    admission_record: str | Path | None = None,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
    increment_of: str | Path | None = None,
    source_record: Mapping[str, Any] | None = None,
) -> HybridBuildResult:
    """Build a Hybrid store from a manifest of GWAS-VCF files and a reference panel or
    precomputed variant reference. A thin orchestrator over three deep seams (issue #130):
    ``_prepare_build`` (axis source, partition/routing, Dense skeleton), the spill-lifetime
    ``_build_components`` (Pass 2 routing, EAF verification, joint encoding, component
    writes) and ``_finalise_store`` (overflow flush, shared metadata, result). The layout
    contracts hold: the staging context's atomicity, the collision/provenance rules, the
    disjoint-partition layout and the one encoding both components share (ADR 0037).

    ``byte_genome`` writes 0.4.0, keyed by CPRA and signed for ALT. The Dense
    axis is the Variant Reference, narrowed by a compatible ``reference_panel``
    if supplied. With only a panel, the two-pass build forms its union from the
    sources. Admitted variants outside the Dense axis go to Ragged Overflow.
    A CPRA build requires a derived dbSNP table to name its shared Variant
    Axis and supply its integer and alias indexes. In 0.3.0 a single-pass
    build harvests source names (#255, #258) and resolves conflicts under
    ``on_rsid_conflict`` (#306).

    An Increment uses its target's EAF Baselines and encoding.

    ``checkpoint=True`` opts the build into phase-granularity resume; ``resume=True``
    continues one from the checkpoint this call's ``output_path`` implies (issue #227;
    `_run_checkpointed_build`, `_resume_requested`), and a destination whose checkpoint is
    still there is refused unless ``overwrite=True`` discards it.

    ``association_coverage`` is a build input (issue #298): a Hybrid release can carry only
    ``gwas``, its default, because its missing cells already mean the source did not report
    the association and are what completion imputes (ADR 0064). Any other value is refused
    before a source is read. ``increment_of`` builds an Increment of that release, with
    ``source_record`` (ADR 0112 §3, `IncrementTarget`)."""
    options = _new_build_options(
        output_path=output_path, reference_panel=reference_panel,
        variant_reference=variant_reference, store_id=store_id, release_id=release_id,
        chain_file=chain_file, liftover_failure_threshold=liftover_failure_threshold,
        chunk_shape=chunk_shape, dtype=dtype, n_workers=n_workers,
        eaf_reference=eaf_reference, eaf_reference_ancestry=eaf_reference_ancestry,
        allow_unverified_eaf=allow_unverified_eaf, association_coverage=association_coverage,
        on_rsid_conflict=on_rsid_conflict, admission_record=admission_record,
        byte_genome=byte_genome, dbsnp=dbsnp,
        increment_of=increment_of, source_record=source_record,
    )
    defaults = _ManifestDefaults(
        source_reader_capability, source_assembly, as_column_map(column_map))
    return _dispatch_build(manifest_path, options, defaults, overwrite, checkpoint, resume)


def _new_build_options(
    *,
    output_path: str | Path,
    reference_panel: str | Path | None,
    variant_reference: str | Path | None,
    store_id: str,
    release_id: str,
    chain_file: str | Path | None,
    liftover_failure_threshold: float,
    chunk_shape: tuple[int, int],
    dtype: str,
    n_workers: int,
    eaf_reference: str | Path | None,
    eaf_reference_ancestry: str | None,
    allow_unverified_eaf: bool,
    association_coverage: AssociationCoverage | str,
    on_rsid_conflict: str,
    admission_record: str | Path | None = None,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
    increment_of: str | Path | None = None,
    source_record: Mapping[str, Any] | None = None,
) -> _BuildOptions:
    """The build's options, refusing a coverage no Hybrid release can carry.

    ``admission_record`` is the directory Association Admission writes its
    record to, ``<output_path>.admission`` unless named (#357).

    The coverage is ``gwas`` or nothing (issue #298), refused here rather than at
    the first phase that needs it, and before a single Manifest Row is read (ADR
    0064). The axis source is `_require_axis_source`'s to check: it runs at
    dispatch, which is also before any row is read.
    """
    return _BuildOptions(
        out=Path(output_path),
        reference_panel=reference_panel,
        variant_reference=variant_reference,
        store_id=store_id,
        release_id=release_id,
        chain_file=chain_file,
        liftover_failure_threshold=liftover_failure_threshold,
        chunk_shape=chunk_shape,
        dtype=dtype,
        n_workers=n_workers,
        eaf_reference=eaf_reference,
        eaf_reference_ancestry=eaf_reference_ancestry,
        allow_unverified_eaf=allow_unverified_eaf,
        on_rsid_conflict=RsidConflictPolicy(on_rsid_conflict),
        association_coverage=coverage_for_layout(
            association_coverage, PrimaryStorageLayout.HYBRID
        ),
        admission_record=admission_record_for(output_path, admission_record),
        byte_genome=byte_genome,
        dbsnp=dbsnp,
        **_axis_input_identities(variant_reference, reference_panel),
        increment_of=_increment_target(increment_of, source_record, eaf_reference, byte_genome),
    )


def _axis_input_identities(
    variant_reference: str | Path | None, reference_panel: str | Path | None
) -> dict[str, Any]:
    """The digests `provenance.build_inputs` records on every fresh build (ADR 0112 §3),
    taken once as the build starts, before it reads the files, with the identities they
    came from for a checkpoint to reuse."""
    identities = input_identities(
        {"variant_reference": variant_reference, "reference_panel": reference_panel}
    )
    return {
        "input_sha256": {
            name: identities[name]["sha256"] if name in identities else None
            for name in ("variant_reference", "reference_panel")
        },
        "input_identity": identities,
    }


def _increment_target(
    increment_of: str | Path | None,
    source_record: Mapping[str, Any] | None,
    eaf_reference: str | Path | None,
    byte_genome: str | Path | None,
) -> IncrementTarget | None:
    """The release an Increment is built for, or None. An `--eaf-reference` beside it is
    refused: an added Analysis is verified against SOURCE's EAF Baselines (D1)."""
    if increment_of is None:
        if source_record is not None:
            raise ValueError("--source-record attests SOURCE's facts for --increment-of only")
        return None
    if eaf_reference is not None:
        raise ValueError(
            f"--eaf-reference {eaf_reference}: an Increment's EAF orientation is verified "
            "against the release's EAF Baselines (ADR 0112 §3, D1), never another reference"
        )
    return IncrementTarget.open(increment_of, source_record, cpra=byte_genome is not None)


def _require_axis_source(options: _BuildOptions) -> None:
    """Refuse a build with no axis source.

    Either source harvests names, so ``--on-rsid-conflict`` governs both
    (issue #379), a reference that names its own variants included (#258).
    """
    if options.reference_panel is None and options.variant_reference is None:
        raise ValueError("build-hybrid needs --reference-panel or --variant-reference")


def _dispatch_build(
    manifest_path: str | Path,
    options: _BuildOptions,
    defaults: _ManifestDefaults,
    overwrite: bool,
    checkpoint: bool,
    resume: bool,
) -> HybridBuildResult:
    """Start a resumed, checkpointed or ordinary build from the same options."""
    _require_axis_source(options)
    if resume:
        _require_dbsnp_option(options.byte_genome, options.dbsnp)
        return _resume_requested(manifest_path, options, defaults, overwrite)
    options = _checked_build_options(options)
    return _run_checkpointed_build(manifest_path, options, defaults, overwrite, checkpoint)


def _require_dbsnp_option(
    byte_genome: str | Path | None, dbsnp: str | Path | None,
) -> None:
    """Refuse a CPRA route without the naming input, including an old checkpoint."""
    if (byte_genome is None) != (dbsnp is None):
        raise DbsnpError("a 0.4.0 Hybrid build requires --dbsnp with --byte-genome")


def _checked_build_options(options: _BuildOptions) -> _BuildOptions:
    """Check the axis and naming inputs before opening an Analysis."""
    _require_dbsnp_option(options.byte_genome, options.dbsnp)
    if options.reference_panel is not None:
        require_reference_version(options.reference_panel, cpras=options.byte_genome is not None)
    cpra = switched_build(options.byte_genome, options.variant_reference)
    if cpra is None or options.dbsnp is None:
        return replace(options, cpra=cpra)
    target = options.increment_of
    try:
        dbsnp_input = BuildDbsnp.open(
            options.dbsnp, sequence_digest=cpra.digest,
            source_provenance=None if target is None else target.provenance,
        )
        digests = {} if target is None else dbsnp_input_digests(dbsnp_input.table)
    except BaseException:
        cpra.genome.close()
        raise
    return replace(options, cpra=cpra, dbsnp_input=dbsnp_input, dbsnp_sha256=digests)


def _run_checkpointed_build(
    manifest_path: str | Path,
    options: _BuildOptions,
    defaults: _ManifestDefaults,
    overwrite: bool,
    checkpoint: bool,
) -> HybridBuildResult:
    """Run one build, keeping its phases in a checkpoint when asked to.

    The spill directory a checkpointed build uses is the checkpoint's own, so a
    failure leaves the spills where the resume looks for them, and the Staged
    Release work directory is retained inside the checkpoint instead of removed
    (issue #227).
    """
    manifest_rows, policies = _load_manifest(
        manifest_path,
        default_source_reader_capability=defaults.source_reader_capability,
        default_source_assembly=defaults.source_assembly,
        column_map=defaults.column_map,
    )
    _refuse_before_discarding(options, manifest_rows, overwrite)
    consistency = _verify_effect_consistency(manifest_rows, policies, options.n_workers)
    state = None
    if checkpoint:
        state = _open_checkpoint(manifest_path, options, defaults, overwrite)
        write_json(state.path / EFFECT_CONSISTENCY, consistency.payload())
    try:
        # The whole window is guarded, publication included: a commit that
        # loses a race still leaves a checkpoint, and the operator is told so.
        with OpenGWASDBStore.staging(
            options.out,
            overwrite=overwrite,
            retain_on_failure_to=None if state is None else state.staged_dir,
        ) as staged:
            prepared = _prepare_build(
                staged,
                manifest_rows,
                policies,
                options,
                consistency,
                None if state is None else state.spill_dir,
            )
            result = _run_and_publish(prepared, options, state)
    except BaseException:
        _log_failed_checkpoint(state)
        raise
    if state is not None:
        state.discard()
    return result


def _refuse_before_discarding(
    options: _BuildOptions, manifest_rows: Sequence[ManifestRow], overwrite: bool
) -> None:
    """Every Increment pin before anything is discarded (#522). A build that is not
    continuing a checkpoint must not orphan one in silence: refusing is the default,
    --overwrite the explicit discard."""
    _refuse_increment_pins(options, manifest_rows)
    if options.cpra is not None and options.increment_of is not None and overwrite:
        _require_same_cpra_checkpoint(options)
    _require_clear_checkpoint(options.out, overwrite)


def _require_same_cpra_checkpoint(options: _BuildOptions) -> None:
    checkpoint = checkpoint_dir_for(options.out)
    if not checkpoint.exists():
        return
    target = options.increment_of
    assert target is not None
    recorded = _read_params(checkpoint)
    target.require_identity(recorded.get("increment_of_identity"))
    if recorded.get("source_record") != target.record:
        raise PinError("The existing CPRA Increment checkpoint pins a different source record")


def _refuse_increment_pins(options: _BuildOptions, manifest_rows: Sequence[ManifestRow]) -> None:
    """Refuse, before a source is read, an Increment build that would not be pinned to
    its release (ADR 0112 §3): every build-time pin, setting and plan it does not share."""
    target = options.increment_of
    if target is None:
        return
    for written in (options.out.resolve(), options.admission_record.resolve()):
        if written.is_relative_to(target.path) or target.path.is_relative_to(written):
            raise PinError("Increment output and Admission Record must be outside its SOURCE")
    if options.cpra is not None and options.store_id != target.store_id:
        raise PinError("a CPRA Increment must use its SOURCE's Store ID")
    settings = {
        "chain_file": _chain_label(options.chain_file),
        "association_coverage": options.association_coverage.value,
        "reference_assembly": _REFERENCE_ASSEMBLY,
        "min_overlap": DEFAULT_MIN_OVERLAP,
        "min_variance": DEFAULT_MIN_VARIANCE,
        "allow_unverified": bool(options.allow_unverified_eaf),
    }
    found = target.refusals(_build_inputs(options, manifest_rows, None, None), settings)
    if found:
        raise PinError(
            f"--increment-of {target.path}: this build would not be pinned to it "
            f"(ADR 0112 §3): {'; '.join(found)}"
        )


def _build_inputs(
    options: _BuildOptions,
    manifest_rows: Sequence[ManifestRow],
    names: RoutedNames | None,
    collisions: CollisionRecord | None,
) -> dict[str, Any]:
    """The `provenance.build_inputs` block (`increment.build_inputs_record`); with no
    `names` and no `collisions` yet, before routing, it records neither."""
    if options.cpra is not None:
        assert options.dbsnp_input is not None
        return {
            "variant_reference_sha256": options.input_sha256["variant_reference"],
            "reference_panel_sha256": options.input_sha256["reference_panel"],
            "cpra_normal_form": options.cpra.declared({}).normal_form,
            "byte_genome_sha256": options.cpra.data_sha256,
            "dbsnp": cpra_dbsnp_identity(options.dbsnp_input.identity),
            "dbsnp_inputs": dict(options.dbsnp_sha256),
            "source_assembly": [
                {"analysis_id": row.trait_id, "source_assembly": row.source_assembly}
                for row in manifest_rows
            ],
        }
    return build_inputs_record(
        variant_reference_sha256=options.input_sha256.get("variant_reference"),
        reference_panel_sha256=options.input_sha256.get("reference_panel"),
        rsid_conflict_policy=options.on_rsid_conflict.value,
        assemblies=[(row.trait_id, row.source_assembly) for row in manifest_rows],
        disputed_keys=None if names is None else names.conflicts.n_keys,
        disputed_alids=() if names is None else names.reached_by_dispute,
        collisions=None if collisions is None else collisions.entry(),
    )


def _build_records(
    prepared: _PreparedBuild, options: _BuildOptions, collisions: CollisionRecord | None,
) -> dict[str, Any]:
    target = options.increment_of
    if options.cpra is not None and target is None:
        # Every fresh build records its axis inputs' digests (ADR 0112 §3), which an
        # Increment's attestation is held to; no other pin is taken for it.
        return {BUILD_INPUTS: {
            "variant_reference_sha256": options.input_sha256["variant_reference"],
            "reference_panel_sha256": options.input_sha256["reference_panel"],
        }}
    build_inputs = _build_inputs(options, prepared.manifest_rows, prepared.names, collisions)
    if collisions is None:
        build_inputs.pop(COLLISIONS, None)
    records = {BUILD_INPUTS: build_inputs}
    if target is not None:
        records[INCREMENT_OF] = target.as_record()
        if options.cpra is not None:
            records[INCREMENT_SOURCE] = {
                **target.pins.attested, "source_path": str(target.path),
            }
    return records


def _chain_label(chain_file: str | Path | None) -> str:
    """What a manifest records as the chain file."""
    return str(chain_file) if chain_file else BUILTIN_CHAIN_LABEL


def _run_and_publish(
    prepared: _PreparedBuild, options: _BuildOptions, state: CheckpointState | None
) -> HybridBuildResult:
    """Run the phase sequence over the open release, then finalise the store."""
    prepared, components = _build_components(prepared, options, state)
    return _finalise_store(prepared, components, options)


@dataclass(frozen=True)
class _ManifestDefaults:
    """The per-release manifest defaults the caller supplied, recorded with
    every other build parameter because they decide what each Manifest Row
    means -- and so what the store holds (issue #174)."""

    source_reader_capability: str | None
    source_assembly: str | None
    column_map: ColumnMap | None = None


def _column_map_param(column_map: ColumnMap | None) -> dict[str, str] | None:
    """What a checkpoint records about the build's Column Map (issue #281)."""
    if column_map is None:
        return None
    return {"spec": column_map.spec, **column_map.fingerprint()}


def _recorded_column_map(params: Mapping[str, Any]) -> ColumnMap | None:
    """The Column Map a checkpoint was built with, refused if it has changed since."""
    recorded = params.get("column_map")
    if recorded is None:
        return None
    column_map = load_column_map(recorded["spec"])
    if column_map.sha256 != recorded["sha256"]:
        raise ValueError(
            f"The checkpoint at {params['output_path']} was built through Column Map "
            f"{recorded['spec']} with sha256 {recorded['sha256']}, which has changed since. "
            "Resume it only with the map it was started with."
        )
    return column_map


# ── Checkpointed build and resume (issue #227) ──────────────────────────────


def _resume_requested(
    manifest_path: str | Path,
    options: _BuildOptions,
    defaults: _ManifestDefaults,
    overwrite: bool,
) -> HybridBuildResult:
    """Resume the checkpoint ``output_path`` implies, refusing a different request.

    The requested parameters are compared against the recorded ones before
    anything is read from the checkpoint: a resumed run writes into a store the
    first run configured, and a parameter that differs would mix records from
    one configuration with the rest of a store built under another.
    """
    checkpoint_dir = checkpoint_dir_for(options.out)
    recorded = _read_params(checkpoint_dir)
    if options.increment_of is not None:
        options.increment_of.require_identity(recorded.get("increment_of_identity"))
    require_matching_params(recorded, _build_params(manifest_path, options, defaults, overwrite))
    return resume_hybrid_build(checkpoint_dir, n_workers=options.n_workers)


def resume_hybrid_build(
    checkpoint_dir: str | Path, *, n_workers: int | None = None
) -> HybridBuildResult:
    """Resume an interrupted checkpointed Hybrid build from its checkpoint.

    Takes only the checkpoint directory (ADR 0023): every build parameter and
    every external input's identity rides in the ``build_params.json`` the first
    run wrote, so a resumed run cannot silently apply a different configuration
    than the records on disk were computed under. ``n_workers`` is the one
    exception and the only one -- a pure runtime knob no computed value depends
    on.

    Re-enters at the phase the checkpoint records as last complete, reloading
    the frozen encoding plan and the post-Pass-2 axis rather than re-measuring
    either, and re-running the tail wholesale. It publishes through the same
    Staged Release commit an uninterrupted build uses -- adopting the release
    the failed run left, rather than writing beside it -- and removes the
    checkpoint once the release is published.
    """
    path = Path(checkpoint_dir)
    params = _read_params(path)
    _require_unchanged_inputs(params)
    options = _checked_build_options(_options_from_params(params, n_workers))
    defaults = _ManifestDefaults(
        params.get("source_reader_capability"),
        params.get("source_assembly"),
        _recorded_column_map(params),
    )
    rows, policies = _load_manifest(
        params["manifest_path"],
        default_source_reader_capability=defaults.source_reader_capability,
        default_source_assembly=defaults.source_assembly,
        column_map=defaults.column_map,
    )
    _refuse_increment_pins(options, rows)
    state = _resumable_state(path, params, len(rows))
    consistency = _resumed_consistency(state, rows, policies, options.n_workers)
    try:
        with OpenGWASDBStore.staging(
            Path(params["output_path"]),
            overwrite=bool(params["overwrite"]),
            adopt=state.staged_dir,
            retain_on_failure_to=state.staged_dir,
        ) as staged:
            prepared = _resume_prepared(staged, rows, policies, options, state, consistency)
            result = _run_and_publish(prepared, options, state)
    except BaseException:
        _log_failed_checkpoint(state)
        raise
    state.discard()
    return result


def _resumable_state(path: Path, params: dict[str, Any], n_rows: int) -> CheckpointState:
    """The checkpoint's state, refused before its staged release is adopted when that
    release, a phase's plates or (after the fold) its dispute record is missing: a lost
    record is refused, not resumed."""
    state = CheckpointState(path=path, params=params, completed=completed_phases(path))
    if not state.staged_dir.exists():
        raise FileNotFoundError(
            f"The checkpoint at {path} holds no staged release to resume: "
            f"{state.staged_dir} is absent, so the Dense Component it had written "
            f"is gone. Start the build again with --checkpoint."
        )
    _require_intact_plates(state, n_rows)
    if state.has("fold"):
        _recorded_disputed(state, _recorded_rsid_conflicts(state))
    return state


def _read_params(checkpoint_dir: Path) -> dict[str, Any]:
    """A checkpoint's build parameters, as a resume compares and reloads them.

    A checkpoint written before ``on_rsid_conflict`` was a parameter (issue
    #306) records none. Every harvest that compared names before then refused
    a conflict, so that is what it records; a resume asking to drop is then a
    changed parameter, and refused like any other.
    """
    params = read_build_params(checkpoint_dir)
    params.setdefault("on_rsid_conflict", RsidConflictPolicy.REFUSE.value)
    _require_dbsnp_option(params.get("byte_genome"), params.get("dbsnp"))
    return params


def _resume_prepared(
    staged: StagedRelease,
    manifest_rows: list[ManifestRow],
    policies: DeclaredPolicies,
    options: _BuildOptions,
    state: CheckpointState,
    consistency: EffectConsistencyReport,
) -> _PreparedBuild:
    """The prepared build a resumed phase sequence re-enters with.

    Before the fold it is `_prepare_build`'s own output: the routing index and
    the pre-fold partition are pure functions of the recorded inputs, and the
    fold's own records are the checkpoint's. After the fold it is rebuilt from
    the recorded axis instead -- no Pass 1 and no measurement -- because the
    Dense rows and the Overflow plates are already keyed on that axis.
    """
    if state.has("fold"):
        prepared = _recorded_prepared(staged, manifest_rows, policies, state, consistency)
        # A checkpoint can predate the check of supplied axes in _route.
        if options.cpra is not None:
            require_axis_cpras(
                prepared.partition.shared_sorted, genome=options.cpra.genome,
                path=state.path / AXIS_SHARED,
            )
        return prepared
    return _prepare_build(
        staged, manifest_rows, policies, options, consistency, state.spill_dir
    )


def _resumed_consistency(
    state: CheckpointState,
    manifest_rows: Sequence[ManifestRow],
    policies: DeclaredPolicies,
    n_workers: int,
) -> EffectConsistencyReport:
    """The effect-consistency report the first run recorded before it prepared
    anything. A checkpoint written before builds ran the check (#510) records
    none: the check reads only the sources, so it is measured again, and recorded,
    rather than the resume failing on a file that run never wrote. A report recorded
    before the scan counts existed keeps its verdict and leaves them blank: the study
    files are not read again, for they may have changed since (ADR 0124)."""
    path = state.path / EFFECT_CONSISTENCY
    if path.exists():
        return EffectConsistencyReport.from_payload(read_json(path))
    consistency = _verify_effect_consistency(manifest_rows, policies, n_workers)
    write_json(path, consistency.payload())
    return consistency


def _recorded_prepared(
    staged: StagedRelease,
    manifest_rows: list[ManifestRow],
    policies: DeclaredPolicies,
    state: CheckpointState,
    consistency: EffectConsistencyReport,
) -> _PreparedBuild:
    """Rebuild the prepared build from the checkpoint's recorded axis alone.

    The routing index is deliberately empty: Pass 2 and the fold are its only
    readers, and both are recorded complete when this runs -- a run that
    reaches either re-derives it in `_prepare_build` instead. The Dense row map
    is saved from the record, once the recorded drop is applied
    (`_without_unassociated`), so the release being resumed carries the map the
    record's indices were built against rather than whatever it had left.
    """
    # The Dense Component's staging directory already exists -- it is the one
    # the interrupted run wrote its bands into -- so it is opened, not made.
    dense_dir, dense_staged = _open_dense_component(staged)
    panel = read_lines(state.path / AXIS_PANEL)
    off_panel = read_lines(state.path / AXIS_OFF_PANEL)
    shared_sorted = read_lines(state.path / AXIS_SHARED)
    dense_to_shared = load_npz(state.path / AXIS)["dense_to_shared"].astype(np.int32)
    drop = _recorded_drop(state)
    prepared = _PreparedBuild(
        staged=staged,
        dense_dir=dense_dir,
        dense_staged=dense_staged,
        partition=_VariantPartition(
            panel_sorted=panel,
            off_panel_alids=off_panel,
            shared_sorted=shared_sorted,
            n_panel=len(panel),
            n_off_panel=len(off_panel),
            n_shared=len(shared_sorted),
        ),
        manifest_rows=manifest_rows,
        info_score_policies=policies.info,
        maf_policies=policies.maf,
        analyses=[manifest_row_to_analysis(row) for row in manifest_rows],
        hg38_to_source=read_str_map(state.path / PROVENANCE_SOURCE),
        # The recorded map is already the routed one; the fold phase is not
        # re-entered on this path, so the names are final (issue #255).
        names=_recorded_names(state),
        dense_to_shared=dense_to_shared,
        spill_dir=state.spill_dir,
        table=None,
        n_analyses=len(manifest_rows),
        consistency=consistency,
    )
    # The names were recorded without the dropped variants; the axis was recorded
    # before the fold, with them.
    return _without_unassociated(prepared, drop, prepared.names)


def _recorded_drop(state: CheckpointState) -> UnassociatedDrop:
    """The variants a fold recorded complete dropped for holding no association (#257).

    Every fold since checkpoint format 9 records one, empty or not, so a missing one
    is a torn record, never a drop of nothing."""
    drop = read_drop(state.path)
    if drop is None:
        raise ValueError(
            f"The checkpoint at {state.path} recorded its fold but not {UNASSOCIATED}, "
            "the variants it dropped for holding no association (#257): the record is "
            "torn. Start the build again with --checkpoint."
        )
    return drop


def _recorded_rsid_conflicts(state: CheckpointState) -> RsidConflicts:
    """What the first run's harvest found named differently (issue #306).

    A checkpoint records ``on_rsid_conflict`` in its build parameters from the
    moment the option exists, and its fold writes the counts beside them; a
    resumed run past the fold does not harvest again. So a missing record is
    accepted only from a checkpoint whose parameters predate the option, whose
    counts are then unknown, never zero. From any other checkpoint it is lost
    evidence, and the resume is refused rather than publish a count it lacks.
    """
    path = state.path / RSID_CONFLICTS
    if path.exists():
        return RsidConflicts.from_dict(read_json(path))
    if "on_rsid_conflict" in read_build_params(state.path):
        raise FileNotFoundError(
            f"The checkpoint at {state.path} recorded its fold but holds no "
            f"{RSID_CONFLICTS}: the rsid conflict counts its harvest found are lost, and "
            "a run resumed after the fold does not harvest again. Start the build "
            "again with --checkpoint."
        )
    return RsidConflicts(RsidConflictPolicy.REFUSE, None)


def _recorded_names(state: CheckpointState) -> RoutedNames:
    """The routed names a fold recorded, its counts and the variants disputes reached."""
    conflicts = _recorded_rsid_conflicts(state)
    named = read_str_map(state.path / PROVENANCE_RSID).items()
    return RoutedNames({alid: rsid for alid, rsid in named if rsid}, conflicts,
                       reached_by_dispute=_recorded_disputed(state, conflicts))


def _recorded_disputed(state: CheckpointState, conflicts: RsidConflicts) -> frozenset[str]:
    """The variants the first run's disputed keys reached. A checkpoint that predates the
    record holds none: exact only where it counted no disputed key, and refused where
    it counted any, since a disputed blank would then read as an ordinary one (§7)."""
    path = state.path / RSID_DISPUTED
    if path.exists():
        return _whole_disputes(path, read_json(path).get("alids"), conflicts)
    if conflicts.n_keys:
        raise FileNotFoundError(
            f"The checkpoint at {state.path} counted {conflicts.n_keys} disputed rsid key(s) "
            f"but holds no {RSID_DISPUTED}: the variants they reached are lost, and a run "
            "resumed after the fold does not harvest again. Start the build again with "
            "--checkpoint."
        )
    return frozenset()


def _whole_disputes(path: Path, alids: Any, conflicts: RsidConflicts) -> frozenset[str]:
    """A recorded dispute list, refused where it is not a list of ALIDs, or where it holds
    fewer variants than the count says disputed keys reached (`n_variants`): a key no
    variant is routed to reaches none, so an empty list is whole only then (#522)."""
    if not isinstance(alids, list) or not all(isinstance(a, str) for a in alids):
        raise FileNotFoundError(f"{path}: alids is {alids!r:.60}, not a list of ALIDs; the "
                                "variants the disputes reached are lost. Build again.")
    reached = conflicts.n_variants
    if reached is not None and len(set(alids)) != reached:
        raise FileNotFoundError(
            f"{path} holds {len(set(alids))} variant(s), and the checkpoint counted "
            f"{reached} that disputed keys reached: the record is torn. Build again."
        )
    return frozenset(alids)


def _require_intact_plates(state: CheckpointState, n_analyses: int) -> None:
    """Refuse a checkpoint whose retained plates the phases still to run need.

    Which plates those are follows from the recorded phase: before the fold
    the `.unk` plates of the columns it has not folded (and every column's
    dense spill, which the band write reads), through the band write every
    column's dense spill, and after it the `.ovf` plates the CSR is re-assembled
    from. A plate the inventory never recorded is one that was not on disk when
    its phase completed, which is ordinary -- a column can spill no off-reference
    key at all -- so only recorded plates are checked.

    With no phase recorded there is nothing to check: Pass 2 writes every plate
    there is, over whatever the failed attempt left behind.
    """
    if not state.completed:
        return
    require_intact_plates(state.path, _plate_names(state, n_analyses))


def _plate_names(state: CheckpointState, n_analyses: int) -> list[str]:
    """The plates the phases after the recorded one will read: each column's Dense N
    (`_sample_size_plates`) until the plan has judged it and written the grid."""
    dense = [f"{col}.npz" for col in range(n_analyses)]
    sizes = [] if state.has("plan") else _sample_size_plates(n_analyses)
    if state.has("fold"):
        overflow = [overflow_spill_name(col) for col in range(n_analyses)]
        return overflow if state.has("dense_bands") else [*dense, *overflow, *sizes]
    return [*dense, *_unfolded_plates(state, n_analyses), *sizes]


def _unfolded_plates(state: CheckpointState, n_analyses: int) -> list[str]:
    """Before the fold is marked, what Pass 2 wrote and the fold has still to read: each
    unfolded column's `.unk` plates, and its Overflow spill until the fold or the drop
    after it rewrites it, which changes its size."""
    remapped = remapped_columns(state.path)
    plates: list[str] = []
    for col in _pending_columns(state, n_analyses):
        plates.extend((f"{col}.unk.npz", f"{col}.unk.raw"))
        if col not in remapped:
            plates.append(overflow_spill_name(col))
    return plates


def _sample_size_plates(n_analyses: int) -> list[str]:
    """Each column's Dense rows' N spill (`spill_column_sizes`), which the plan's judge
    reads with the Overflow's N its `.ovf` plate holds (ADR 0117): a column without one
    holds no N, so only a recorded one is required."""
    return [f"{col}{SAMPLE_SIZE_SPILL}" for col in range(n_analyses)]


def _pending_columns(state: CheckpointState, n_analyses: int) -> list[int]:
    """The columns an interrupted fold has still to fold."""
    folded = _folded_columns(state)
    return [col for col in range(n_analyses) if col not in folded]


def _require_unchanged_inputs(params: Mapping[str, Any]) -> None:
    """Refuse a checkpoint whose recorded inputs are no longer what they were.

    A resume's *parameters* come from the record, so there is nothing to compare
    them against -- but its inputs are still the operator's files, and a manifest
    edited or a reference rewritten between the two runs would have the resumed
    phases finish a store the first run's measured values no longer describe.
    """
    recorded = params.get("inputs", {})
    # The table's files are identified by its receipt, checked once (#536), not hashed.
    table = (dbsnp_input_identities(params["dbsnp"])
             if any(name.startswith("dbsnp/") for name in recorded) else {})
    for name, identity in sorted(recorded.items()):
        current = table.get(name) if name.startswith("dbsnp/") else input_identity(identity["path"])
        if current != identity:
            raise ValueError(
                f"The checkpoint at {params['output_path']} was built from a different "
                f"{name} ({identity['path']}), which has changed since. Resume it only "
                f"over the inputs it was built from, or start again with --checkpoint."
            )


def _require_clear_checkpoint(out: Path, overwrite: bool) -> None:
    """Refuse to build for a destination whose checkpoint is still there.

    Called by *every* build, checkpointed or not: a checkpoint is a release's
    only copy of a Dense Component it had already written -- hundreds of
    gigabytes at release scale -- so a build that is not the resume of it is
    either an explicit ``--overwrite`` or a refusal naming the function that
    continues it. Without a checkpoint directory this says nothing, so a plain
    build with nothing to resume behaves exactly as it always did.
    """
    require_fresh_destination(out, checkpoint_dir_for(out), overwrite, f"{RESUME_FUNCTION}()")


def _open_checkpoint(
    manifest_path: str | Path,
    options: _BuildOptions,
    defaults: _ManifestDefaults,
    overwrite: bool,
) -> CheckpointState:
    """Create the checkpoint a build that opted in writes its phases into,
    refusing a stale one first (`_require_clear_checkpoint`)."""
    _require_clear_checkpoint(options.out, overwrite)
    checkpoint_dir = checkpoint_dir_for(options.out)
    checkpoint_dir.mkdir(parents=True)
    params = _build_params(manifest_path, options, defaults, overwrite)
    write_build_params(checkpoint_dir, params)
    return CheckpointState(path=checkpoint_dir, params=params, completed=())


def _build_params(
    manifest_path: str | Path,
    options: _BuildOptions,
    defaults: _ManifestDefaults,
    overwrite: bool,
) -> dict[str, Any]:
    """The parameters and input identities a checkpoint records.

    The path of every external input, with its size, mtime and SHA-256: a
    checkpoint describes one build of one set of inputs, and a resume against
    an edited manifest or a rewritten reference would produce a store belonging
    to neither.
    """
    def _text(value: str | Path | None) -> str | None:
        return None if value is None else str(value)

    return {
        "manifest_path": str(Path(manifest_path)),
        "output_path": str(options.out.resolve()),
        "store_id": options.store_id,
        "release_id": options.release_id,
        "reference_panel": _text(options.reference_panel),
        "variant_reference": _text(options.variant_reference),
        "byte_genome": _text(options.byte_genome),
        "dbsnp": _text(options.dbsnp),
        "chain_file": _text(options.chain_file),
        "liftover_failure_threshold": options.liftover_failure_threshold,
        "chunk_shape": list(options.chunk_shape),
        "dtype": options.dtype,
        "n_workers": options.n_workers,
        "eaf_reference": _text(options.eaf_reference),
        "eaf_reference_ancestry": options.eaf_reference_ancestry,
        "allow_unverified_eaf": options.allow_unverified_eaf,
        "on_rsid_conflict": options.on_rsid_conflict.value,
        # Recorded so a resume cannot change what the release claims to retain
        # (#227, #298).
        "association_coverage": options.association_coverage.value,
        "admission_record": str(options.admission_record.resolve()),
        "overwrite": bool(overwrite),
        "source_reader_capability": defaults.source_reader_capability,
        "source_assembly": defaults.source_assembly,
        "column_map": _column_map_param(defaults.column_map),
        **_increment_params(options.increment_of),
        "inputs": {
            **input_identities(_input_paths(manifest_path, options), options.input_identity),
            # The table's files are identified by what derivation recorded (#536), not hashed.
            **({} if options.dbsnp is None else dbsnp_input_identities(options.dbsnp)),
        },
    }


def _increment_params(target: IncrementTarget | None) -> dict[str, Any]:
    """The SOURCE an Increment build is pinned to, as its checkpoint records it."""
    if target is None:
        return {"increment_of": None, "increment_of_identity": None, "source_record": None}
    return {"increment_of": str(target.path), "increment_of_identity": target.identity(),
            "source_record": target.record}


def _input_paths(
    manifest_path: str | Path, options: _BuildOptions
) -> dict[str, str | Path | None]:
    """Every external input a checkpoint records the identity of."""
    return {
        "manifest": manifest_path,
        "variant_reference": options.variant_reference,
        "reference_panel": options.reference_panel,
        "chain_file": options.chain_file,
        "eaf_reference": options.eaf_reference,
        "byte_genome": options.byte_genome,
        "byte_genome_sidecar": (
            None if options.byte_genome is None else sidecar_path(options.byte_genome)
        ),
    }


def _options_from_params(params: Mapping[str, Any], n_workers: int | None) -> _BuildOptions:
    """Rebuild the build options a checkpoint recorded.

    ``n_workers`` comes from the caller: it is the one parameter a resume may
    change (ADR 0023). ``association_coverage`` is read back, not defaulted: a
    resume continues the build a checkpoint recorded, and the coverage is part
    of what that build was (#298).
    """
    return _BuildOptions(
        out=Path(params["output_path"]),
        reference_panel=params["reference_panel"],
        variant_reference=params["variant_reference"],
        store_id=params["store_id"],
        release_id=params["release_id"],
        chain_file=params["chain_file"],
        liftover_failure_threshold=params["liftover_failure_threshold"],
        chunk_shape=tuple(params["chunk_shape"]),
        dtype=params["dtype"],
        n_workers=params["n_workers"] if n_workers is None else n_workers,
        eaf_reference=params["eaf_reference"],
        eaf_reference_ancestry=params["eaf_reference_ancestry"],
        allow_unverified_eaf=params["allow_unverified_eaf"],
        on_rsid_conflict=RsidConflictPolicy(params["on_rsid_conflict"]),
        association_coverage=AssociationCoverage(params["association_coverage"]),
        admission_record=Path(params["admission_record"]),
        byte_genome=params.get("byte_genome"),
        dbsnp=params.get("dbsnp"),
        input_sha256={
            name: params["inputs"][name]["sha256"] if name in params["inputs"] else None
            for name in ("variant_reference", "reference_panel")
        },
        increment_of=_recorded_target(params),
    )


def _recorded_target(params: Mapping[str, Any]) -> IncrementTarget | None:
    """The release a checkpointed Increment build was for, reopened at its path and held
    to the identity the checkpoint recorded (`IncrementTarget.require_identity`)."""
    target = _increment_target(
        params.get("increment_of"), params.get("source_record"), params["eaf_reference"],
        params.get("byte_genome"),
    )
    if target is not None:
        target.require_identity(params.get("increment_of_identity"))
    return target


def _log_failed_checkpoint(state: CheckpointState | None) -> None:
    """Name the checkpoint a failed build left and how to carry on from it.

    The failure itself propagates; this line is what tells an operator that
    hours of work are still on disk and what to type to use them.
    """
    if state is None:
        return
    log.error(
        "Hybrid build failed; its checkpoint is at %s. Resume it with "
        "%s(%r).",
        state.path,
        RESUME_FUNCTION,
        str(state.path),
    )


def _report_payload(report: EafOrientationReport) -> dict[str, Any]:
    """The orientation report, losslessly, for the checkpoint.

    `provenance()` rounds each correlation for the manifest -- provenance is not
    a computation input. A resumed run stamps every Analysis from this report,
    so it is recorded at full precision: a rounded value would put a different
    number in `analyses.tsv` than an uninterrupted build.
    """
    return {
        "method": report.method.value,
        "reference_id": report.reference_id,
        "reference_checksum": report.reference_checksum,
        "n_reference_variants": int(report.n_reference_variants),
        "n_sites": int(report.n_sites),
        "min_overlap": int(report.min_overlap),
        "min_variance": float(report.min_variance),
        "evidence": [
            {
                "analysis_id": item.analysis_id,
                "outcome": item.outcome.value,
                "n_overlap": int(item.n_overlap),
                "r": repr(float(item.r)),
                "stores_eaf": bool(item.stores_eaf),
                "note": item.note,
                "panel_frequencies": bool(item.panel_frequencies),
            }
            for item in report.evidence
        ],
    }


def _report_from_payload(payload: Mapping[str, Any]) -> EafOrientationReport:
    """The report `_report_payload` recorded, restored exactly."""
    return EafOrientationReport(
        method=EafOrientationMethod(payload["method"]),
        evidence=tuple(
            OrientationEvidence(
                analysis_id=item["analysis_id"],
                outcome=EafOrientationOutcome(item["outcome"]),
                n_overlap=int(item["n_overlap"]),
                r=float(item["r"]),
                note=item["note"],
                stores_eaf=bool(item["stores_eaf"]),
                # A checkpoint written before ADR 0123 marked no Analysis.
                panel_frequencies=bool(item.get("panel_frequencies", False)),
            )
            for item in payload["evidence"]
        ),
        reference_id=payload["reference_id"],
        reference_checksum=payload["reference_checksum"],
        n_reference_variants=int(payload["n_reference_variants"]),
        n_sites=int(payload["n_sites"]),
        min_overlap=int(payload["min_overlap"]),
        min_variance=float(payload["min_variance"]),
    )


def write_variant_table(
    store_path: Path,
    alids: list[str],
    hg38_to_source: dict[str, str | None],
    rsid_by_alid: dict[str, str],
    *,
    cpras: bool = False,
    dbsnp: BuildDbsnp | None = None,
    n_workers: int = 1,
) -> dict[str, Any] | None:
    """Write the shared Variant Table and return the dbSNP manifest provenance.

    Legacy builds pass their source's names. CPRA builds supply the prepared
    dbSNP input and write names on the root shared axis, looked up on ``n_workers``
    forked workers.
    """
    # A CPRA axis is written from its keys as held, split once (#537).
    rows = AxisRows(alids) if cpras else [
        CanonicalVariant(chromosome=chrom, position=int(pos), effect_allele=a1, other_allele=a2)
        for alid in alids
        for chrom, pos, a1, a2 in [alid.split(":")]
    ]
    source_alids = [hg38_to_source.get(alid) for alid in alids]
    return write_variant_axis(
        store_path, rows, rsid_by_alid, source_alids,
        series=CPRA_AXIS if cpras else ALID_AXIS, dbsnp=dbsnp, n_workers=n_workers,
    )


def require_panel_mapped(
    store_path: Path, dense_to_shared: np.ndarray, panel_alids: Sequence[str],
    *, cpras: bool = False,
) -> None:
    """Refuse a Hybrid whose `dense_to_shared` does not name, for each Dense Component
    row, the written shared row holding that row's variant.

    From format 0.3.0 the map is the Dense Component's only record of its variants
    (#472), so it is read back against the shared ALID sidecar just written, as the
    shared table is against its names (issue #255).
    """
    sidecar = (CpraSidecar if cpras else AlidSidecar).open(store_path)
    if sidecar is None:
        raise ValueError(f"{store_path}: the shared variant sidecar was not written")
    mapped = np.asarray(dense_to_shared, dtype=np.int64)
    faults = check_dense_to_shared(mapped, sidecar.n_rows, len(panel_alids))
    if faults:
        raise ValueError(f"{store_path}: " + "; ".join(faults))
    shared = zip(mapped.tolist(), sidecar.alids(mapped).tolist(), strict=True)
    for row, alid, held in misnamed_panel_rows(mapped, panel_alids, shared):
        raise ValueError(
            f"{store_path}: dense_to_shared maps Dense Component row {row} ({alid}) to "
            f"shared row {int(mapped[row])}, which holds {held or 'no row'}"
        )


def _write_dense_manifest(
    dense_staged: StagedRelease,
    store_id: str,
    release_id: str,
    n_variants: int,
    n_analyses: int,
    chain_file: str | Path | None,
    dtype: str,
    chunk_shape: tuple[int, int],
    encoding: StoreEncoding,
    association_coverage: AssociationCoverage,
    eaf_orientation: dict[str, Any] | None = None,
    cpra: CpraDeclarations | None = None,
) -> None:
    manifest = observed_only_release_manifest(
        PrimaryStorageLayout.DENSE,
        store_id=f"{store_id}-dense",
        release_id=release_id,
        encoding=encoding,
        association_coverage=association_coverage,
        reference_assembly=_REFERENCE_ASSEMBLY,
        provenance={
            "builder": "opengwasdb.v0.1_hybrid_dense_component",
            "chain_file": str(chain_file) if chain_file else BUILTIN_CHAIN_LABEL,
            "n_variants": n_variants,
            "n_analyses": n_analyses,
            "dense": dense_provenance_block(
                (n_variants, n_analyses), hint=chunk_shape, se_dtype=encoding.se.dtype
            ),
            **({"eaf_orientation": eaf_orientation} if eaf_orientation is not None else {}),
        },
        cpra=cpra,
    )
    dense_staged.write_manifest(manifest)


def _write_hybrid_manifest(
    staged: StagedRelease,
    store_id: str,
    release_id: str,
    n_variants: int,
    n_analyses: int,
    n_panel: int,
    n_off_panel: int,
    n_overflow: int,
    chain_file: str | Path | None,
    chunk_shape: tuple[int, int],
    dtype: str,
    encoding: StoreEncoding,
    association_coverage: AssociationCoverage,
    eaf_provenance: dict[str, Any] | None = None,
    info_score: dict[str, Any] | None = None,
    maf: dict[str, Any] | None = None,
    variant_reference: str | None = None,
    column_map: dict[str, str] | None = None,
    cpra: CpraDeclarations | None = None,
    dbsnp_provenance: dict[str, Any] | None = None,
    records: Mapping[str, Any] | None = None,
    sample_size: dict[str, Any] | None = None,
) -> None:
    provenance: dict[str, Any] = {
        "builder": (
            "opengwasdb.v0.1_hybrid_single_pass"
            if variant_reference is not None
            else "opengwasdb.v0.1_hybrid_vcf"
        ),
        "chain_file": str(chain_file) if chain_file else BUILTIN_CHAIN_LABEL,
        "n_variants": n_variants,
        "n_analyses": n_analyses,
        "hybrid": {
            "dense_component": DENSE_SUBDIR,
            "n_panel": n_panel,
            "n_off_panel": n_off_panel,
            "n_overflow_associations": n_overflow,
            "se_dtype": encoding.se.dtype,
            **dense_layout_records((n_panel, n_analyses), hint=chunk_shape),
        },
    }
    optional_blocks = {
        "eaf_orientation": eaf_provenance, "info_score": info_score, "maf": maf,
        "variant_reference": variant_reference, "column_map": column_map,
        "dbsnp": dbsnp_provenance, "sample_size": sample_size,
        **(records or {}),
    }
    provenance.update({key: value for key, value in optional_blocks.items() if value is not None})
    _write_stamped_manifest(
        staged, provenance, encoding=encoding, store_id=store_id, release_id=release_id,
        association_coverage=association_coverage, cpra=cpra,
    )


def _write_stamped_manifest(
    staged: StagedRelease,
    provenance: dict[str, Any],
    *,
    encoding: StoreEncoding,
    store_id: str,
    release_id: str,
    association_coverage: AssociationCoverage,
    cpra: CpraDeclarations | None,
) -> None:
    """The Hybrid root's manifest, with its by_variant record, stamped 0.3.1 where its
    provenance declares a collision record (spec §2c, §21.3)."""
    block = recorded_provenance(staged.path)
    if block is not None:
        provenance["ragged"] = {**provenance.get("ragged", {}), "by_variant": block}
    manifest = observed_only_release_manifest(
        PrimaryStorageLayout.HYBRID,
        encoding=encoding,
        store_id=store_id,
        release_id=release_id,
        association_coverage=association_coverage,
        reference_assembly=_REFERENCE_ASSEMBLY,
        provenance=provenance,
        cpra=cpra,
    )
    if declares_record(provenance):
        manifest = replace(manifest, format_version=COLLISION_RECORD_FORMAT_VERSION)
    staged.write_manifest(manifest)
