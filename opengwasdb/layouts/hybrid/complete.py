"""Hybrid Reference Completion — impute only the Dense Component (ADR 0026, issue 058).

The Dense Component's axis is the LD reference panel, so completing it is exactly
the dense completion problem: this reuses ``complete_dense_store`` **unchanged** on
``<store>/dense``. The Ragged Overflow Component is off-panel (no LD structure) and
is left observed-only — its associations are copied through untouched.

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
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from opengwasdb import top_hits
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.manifest import PANEL_FIELDS, panel_fields
from opengwasdb.completion.options import DEFAULT_OPTIONS, CompletionOptions
from opengwasdb.completion.reference_eaf import eaf_scope_holding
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
from opengwasdb.encoding.planes import write_dense_cells
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.encoding.se_counts import SeExceptionCounts
from opengwasdb.layouts.dense.build import write_analyses_tsv
from opengwasdb.layouts.dense.complete import complete_dense_store
from opengwasdb.layouts.dense.top_hits import build_top_hit_indexes as build_dense_top_hit_indexes
from opengwasdb.layouts.hybrid.build import require_panel_mapped, write_variant_table
from opengwasdb.layouts.ragged.by_variant import build_variant_index, with_variant_index
from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.model.analyses import (
    Analysis,
    read_analysis_records,
    reset_top_hit_counts,
    with_se_out_of_range,
)
from opengwasdb.store import completed_format_version
from opengwasdb.store.arrays import SE_EXACT, open_group_for_write
from opengwasdb.store.collisions import CollisionRecord, declares_record, recorded
from opengwasdb.store.open import (
    COMPLETED_DENSE_COMPONENT_COPIES,
    OpenGWASDBStore,
    StagedRelease,
    check_hybrid_component_format,
    check_writable_release_format,
    open_store,
)
from opengwasdb.store_reader.associations import Cells, CsrReader, DenseGridReader, Status
from opengwasdb.store_reader.encoding.plan import StoreEncoding
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.hybrid import DENSE_SUBDIR, dense_component_path, dense_to_shared_path
from opengwasdb.store_reader.manifest import StoreManifest, release_spaces
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.store_reader.stored import eaf_baseline, se_coefficients, sequence_arrays
from opengwasdb.store_reader.variant_axis import VariantRecord
from opengwasdb.variants.axis import sorted_alids

log = logging.getLogger(__name__)


class HybridCompletionError(RuntimeError):
    """A completed Hybrid release cannot be written as the format requires."""


__all__ = ["HybridCompletionError", "HybridCompletionResult", "complete_hybrid_store"]


@dataclass(frozen=True)
class HybridCompletionResult:
    output_path: Path
    n_variants: int
    n_analyses: int
    n_panel: int
    n_off_panel: int
    n_overflow: int
    n_imputed: int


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


@dataclass(frozen=True)
class _SourceOverflow:
    """The observed source's Ragged Overflow Component and shared axis, read
    once and shared by the crossover fold and the overflow rebuild.

    ``offsets`` partitions the flat association arrays (``variant_index``,
    ``z``, ``se``, ``eaf``) by Analysis; ``vi_to_record`` maps each overflow
    association's source shared-axis index to its record.
    """

    offsets: np.ndarray
    variant_index: np.ndarray
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    n_analyses: int
    vi_to_record: dict[int, VariantRecord]
    source_alid_by_alid: dict[str, str | None]
    rsid_by_alid: dict[str, str]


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
    Hybrid in a writable format, stamped as its features give -- before any
    work begins (ADR 0038 §4, spec §21.3)."""
    source = open_store(source_path)
    src_manifest = source.manifest
    check_writable_release_format(source)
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
    check_writable_release_format(dense)
    return source


def complete_hybrid_store(
    source_path: str | Path,
    dest_path: str | Path,
    panel: PanelSource,
    options: CompletionOptions = DEFAULT_OPTIONS,
) -> HybridCompletionResult:
    """Produce a Reference-Completed Hybrid store from an Observed-Only
    Hybrid source (ADR 0026, issue #058)."""
    src = Path(source_path)
    dst = Path(dest_path)
    source = _open_observed_hybrid_source(src)
    src_manifest = source.manifest
    collision_record = recorded(source)
    # The four phases below run inside the staging context, so a failure in
    # any of them leaves no partial release at `dst` (atomic staging).
    with OpenGWASDBStore.staging(dst, overwrite=options.overwrite) as staged:
        # Phase 1: complete the Dense Component via the dense pipeline.
        dense = _complete_dense_component(
            src,
            staged.path,
            panel,
            options,
        )
        # Phase 2: read the source overflow once, fold panel crossovers into
        # the completed component, and rebuild the shared union axis.
        overflow = _read_source_overflow(src)
        axis = _remap_shared_axis(dense, overflow, src, options.n_workers)
        # Phase 3: shared variant table/dense_to_shared map, then the
        # overflow CSR rebuilt on the remapped indices.
        analyses = _read_analyses(dense.dir)
        n_overflow, overflow_left_out = _write_shared_tables_and_overflow(
            staged, src, src_manifest, dense, axis, overflow, collision_record
        )
        # Phase 4: manifest, overflow top hits and the shared rollups.
        _finalize_completed_hybrid(
            staged, src_manifest, options.release_id,
            _root_analyses(src, analyses, overflow_left_out), axis, overflow, n_overflow,
            overflow_left_out,
        )

    return HybridCompletionResult(
        output_path=dst,
        n_variants=axis.n_shared,
        n_analyses=overflow.n_analyses,
        n_panel=axis.n_panel,
        n_off_panel=axis.n_off_panel,
        n_overflow=n_overflow,
        n_imputed=axis.n_imputed,
    )


# ── Phase 1: Dense completion ───────────────────────────────────────────────


def _complete_dense_component(
    src: Path,
    staged_path: Path,
    panel: PanelSource,
    options: CompletionOptions,
) -> _CompletedDense:
    """Run the dense reference-completion pipeline unchanged on the Dense
    Component, then read back the completed axis and plan it recorded.

    ``complete_dense_store`` derives the per-Analysis ancestry-match filter
    (ADR 0028) itself from the component's own analyses.tsv, so the filter is
    applied uniformly regardless of which pipeline entry point is used.
    """
    log.info("Completing Dense Component via the dense reference-completion pipeline")
    dense_dir = dense_component_path(staged_path)
    dense_result = complete_dense_store(
        dense_component_path(src),
        dense_dir,
        panel,
        replace(options, overwrite=True),
    )
    dense = open_store(dense_dir)
    dense_axis = dense.variant_axis(aliases=False)
    try:
        dense_alids = [r.alid for r in dense_axis.all()]
    finally:
        dense_axis.close()
    return _CompletedDense(
        dir=dense_dir,
        alids=dense_alids,
        # Dense row order, as the completed component's own axis names it.
        alid_to_row={alid: i for i, alid in enumerate(dense_alids)},
        # The plan `complete_dense_store` just wrote: the source's z/se plus
        # the `eaf_reference` completion added.
        encoding=dense.manifest.encoding,
        n_imputed=dense_result.n_imputed,
    )


# ── Phase 2: crossover fold + shared-axis rebuild ───────────────────────────


def _read_overflow_columns(
    src: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The source's Ragged Overflow as `offsets` and whole flat `variant_index`,
    `z`, `se` and `eaf` columns, read through the Association Reader a window
    at a time.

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
    for window in reader.windows():
        assert window.pos is not None
        rows = slice(int(window.pos[0]), int(window.pos[-1]) + 1)
        found = reader.read(window, expect_spaces=reader.spaces)
        variant_index[rows], z[rows], se[rows], eaf[rows] = (
            found.variant_index, found.z, found.se, found.eaf
        )
    exact = _exact_overflow_se(src, se)
    return reader.structure.offsets, variant_index, z, se if exact is None else exact, eaf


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


def _read_source_overflow(src: Path) -> _SourceOverflow:
    """Read the observed source's Ragged Overflow Component and shared axis
    once: the crossover fold and the overflow rebuild share these arrays."""
    offsets, variant_index, z, se, eaf = _read_overflow_columns(src)

    src_shared_axis = open_store(src).variant_axis(aliases=False)
    try:
        vi_to_record = src_shared_axis.by_indices(
            np.unique(variant_index).tolist(), expect_space=src_shared_axis.index_space
        )
        shared_all = src_shared_axis.all()
    finally:
        src_shared_axis.close()
    # Carry the observed store's rsids into the completed one (issue #109):
    # Reference Completion adds panel rows, it does not rename the rows the
    # source already named; completed-only rows get no rsid.
    return _SourceOverflow(
        offsets=offsets,
        variant_index=variant_index,
        z=z,
        se=se,
        eaf=eaf,
        n_analyses=len(offsets) - 1,
        vi_to_record=vi_to_record,
        source_alid_by_alid={r.alid: r.source_alid for r in shared_all},
        rsid_by_alid={r.alid: r.rsid for r in shared_all if r.rsid},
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
            [overflow.vi_to_record[int(v)].alid for v in overflow.variant_index],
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
    writes, per Analysis: how many are imputed and how many missing (#362), and their SE
    codes counted as the Dense pass counted them (#390), None for a plane with no
    residual SE."""

    imputed: np.ndarray
    missing: np.ndarray
    se: SeExceptionCounts | None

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
        return cls(
            np.bincount(analyses[imputed], minlength=overflow.n_analyses),
            np.bincount(analyses[status == Status.MISSING], minlength=overflow.n_analyses),
            se,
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
        analyses = _reclaimed(analyses, dense, src, overwritten.imputed)
        completion |= _less_overwritten(completion, overwritten, folded_se)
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
    folded_se: SeExceptionCounts | None,
) -> dict[str, Any]:
    """The completion record's totals less the cells the fold overwrote, and its
    `se_exceptions` less theirs plus the fold's own, for a residual SE (#362, #390)."""
    corrected: dict[str, Any] = {
        "n_imputed": int(completion["n_imputed"]) - int(overwritten.imputed.sum()),
        "n_missing_imputation_failed": (
            int(completion["n_missing_imputation_failed"]) - int(overwritten.missing.sum())
        ),
        # What the crossover overwrote, which a block's quality row still counts as an
        # attempt (spec §12): `completion.quality_counts` needs it to judge the row.
        "crossover_overwritten": {
            "n_imputed": overwritten.imputed.tolist(),
            "n_missing": overwritten.missing.tolist(),
        },
    }
    if overwritten.se is not None and folded_se is not None:
        record = corrected_se_exception_record(
            completion["se_exceptions"], overwritten.se, folded_se
        )
        report_se_exceptions(record, where="complete-hybrid")
        corrected["se_exceptions"] = record
    return corrected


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
    collision_record: CollisionRecord | None,
) -> tuple[int, np.ndarray]:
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
    source_by_alid = {a: overflow.source_alid_by_alid.get(a) for a in axis.alids}
    write_variant_table(staged.path, axis.alids, source_by_alid, overflow.rsid_by_alid)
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
        src, overflow.vi_to_record, axis.index, axis.n_shared
    )
    for ai in range(overflow.n_analyses):
        new_vi, z, se, eaf = _remapped_analysis_arrays(ai, overflow, axis)
        csr.add_analysis(
            new_vi, z, se, eaf=eaf, where=f"complete-hybrid, the Overflow {ai}",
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
    return csr.n_associations, csr.se_out_of_range


def _remapped_analysis_arrays(
    analysis_index: int,
    overflow: _SourceOverflow,
    axis: _SharedAxis,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """The rebuilt overflow arrays for one Analysis: its source associations
    remapped onto the completed shared axis with folded crossovers dropped,
    sorted ascending by shared index.

    ``eaf`` is None when the Analysis's slice carries no usable frequency, so
    the flat EAF array stays aligned with z/se whatever mix an Analysis has
    (ADR 0036); observed EAF itself survives the remap untouched.
    """
    s, e = int(overflow.offsets[analysis_index]), int(overflow.offsets[analysis_index + 1])
    empty: tuple[np.ndarray, np.ndarray, np.ndarray, None] = (
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.float32),
        None,
    )
    if e == s:
        return empty
    keep = ~axis.is_crossover[s:e]
    if not keep.any():
        return empty
    new_vi = np.array(
        [axis.index[overflow.vi_to_record[int(v)].alid] for v in overflow.variant_index[s:e][keep]],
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
    n_overflow: int,
    overflow_left_out: np.ndarray,
) -> None:
    """Write the reference-completed Hybrid manifest, the overflow top-hit
    index, and the shared analyses.tsv rollup over both components."""
    # The manifest precedes analyses.tsv: overview.html reads manifest.json
    # fresh from output_path for its header (ADR 0032).
    new_release = release_id or f"{src_manifest.release_id}-completed"
    _write_completed_manifest(
        staged,
        src_manifest,
        new_release,
        axis.n_shared,
        overflow.n_analyses,
        axis.n_panel,
        axis.n_off_panel,
        n_overflow,
        axis.n_imputed,
        # Read back from the component that did the imputation rather than
        # re-stamped from this function's arguments (issue #116: one panel
        # per completed store, recorded in `manifest.json`).
        dense_completion=_dense_completion_provenance(staged.path),
        overflow_left_out=overflow_left_out,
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
    _drop_dense_copies(staged.path, axis)

    log.info(
        "Hybrid completion complete: %d shared variants (%d panel + %d off-panel), "
        "%d imputed dense cells, %d overflow associations (observed-only)",
        axis.n_shared,
        axis.n_panel,
        axis.n_off_panel,
        axis.n_imputed,
        n_overflow,
    )


def _drop_dense_copies(staged_path: Path, axis: _SharedAxis) -> None:
    """Drop what a 0.3.0 Dense Component does not carry (#472): the Variant Table, its
    `.tbi`, the ALID, position and rsID sidecars, `analyses.tsv` and `overview.html`.

    The unchanged Dense completion wrote them, as it does for a standalone Dense
    release, and this completion read the completed panel from them. From here the
    shared table names every row, so the map must reach, for each completed Dense row,
    the shared row of its own variant; it is read back against the written shared
    ALID sidecar before anything is dropped.
    """
    dense_dir = dense_component_path(staged_path)
    require_panel_mapped(
        staged_path, np.load(dense_to_shared_path(staged_path)), axis.dense_alids
    )
    for name in sorted(COMPLETED_DENSE_COMPONENT_COPIES):
        (dense_dir / name).unlink()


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
) -> SeExceptionCounts | None:
    """Write every crossover association's real observed value into the
    completed Dense Component at ``(dense_row, analysis)``, marked
    ``imputed=0``, in place of whatever dense completion computed there.

    ``is_crossover`` is a boolean mask over the flat source-overflow
    association array (same order/length as ``overflow_alids``/``src_z``/
    ``src_se``/``src_eaf``); ``offsets`` partitions that flat array by analysis, exactly
    as the sequence's own ``offsets`` array does. What it overwrites is
    `_Overwritten`, read before this writes -- see the module docstring
    (issue #99). Returns the SEs it wrote, per Analysis, for a residual SE (#390).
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
    encoded_se = _write_crossover_cells(dense_dir, dense_encoding, row_idx, col_idx, values)
    return _fold_se_counts(encoded_se, col_idx, n_analyses, dense_encoding)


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
            imputed=np.zeros(len(row_idx), dtype=np.uint8),
        ),
        Placement.pairs(row_idx, col_idx, int(root["z"].shape[1])),
        where="complete-hybrid, a crossover fold",
        # Observations decoded from the Ragged source: exact under this plan too (#390).
        carried=np.ones(len(row_idx), dtype=bool),
    )
    _refuse_unjudged_crossovers(encoded.storable.se_out_of_range)
    write_dense_cells(root, dense_encoding, row_idx, col_idx, encoded)
    _fold_exact_se(root, row_idx, col_idx, values.se)
    se_codes: np.ndarray = encoded.se
    return se_codes


def _fold_exact_se(root: Any, rows: np.ndarray, cols: np.ndarray, se: np.ndarray) -> None:
    """An Increment's exact SEs (`se_exact`, #522) moved with the crossover observations
    they belong to; nothing for a Dense Component that carries none."""
    if SE_EXACT in root:
        root[SE_EXACT].set_coordinate_selection((rows, cols), se)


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
    n_overflow: int,
    n_imputed: int,
    dense_completion: Mapping[str, Any],
    overflow_left_out: np.ndarray,
) -> None:
    manifest = StoreManifest(
        # Preserved with the format version below: a completed release is
        # written into its source's arrays, so it is in its source's encoding.
        encoding=src_manifest.encoding,
        store_id=src_manifest.store_id,
        release_id=release_id,
        # The source's features -- see ADR 0038 §4 and the dense path, which
        # checked it writable before any work began -- and the count every
        # completion records: a 0.2.2 source completes to 0.2.3 (issue #338).
        format_version=completed_format_version(
            src_manifest.format_version,
            carries_regions=src_manifest.regions is not None,
            carries_collision_record=declares_record(src_manifest.provenance),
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
            overflow=n_overflow,
            imputed=n_imputed,
            dense_completion=dense_completion,
            left_out=LeftOut.from_provenance(dense_completion, n_analyses)
            + LeftOut.of(overflow_left_out, np.zeros_like(overflow_left_out)),
        ),
    )
    staged.write_manifest(manifest)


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
) -> dict[str, Any]:
    """A completed Hybrid release's provenance: the source's, restamped, with
    what the completion left out for an SE above `float16`'s range across both
    components: the Dense Component's parts and the rebuilt Overflow's (#338)."""
    return {
        **src_manifest.provenance,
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
        "completion": {
            **src_manifest.provenance.get("completion", {}),
            # The panel this release was completed against, at the top
            # level and not only inside the Dense Component: "one panel per
            # completed store" is load-bearing once `eaf_reference` holds
            # that panel's frequencies, so it is recorded where a reader of
            # the Hybrid store looks (issue #116).
            "method": dense_completion["method"],
            **panel_fields(dense_completion),
            "ancestry": dense_completion["ancestry"],
            "component_completed": "dense",
            "overflow_completion_state": "observed_only",
            "n_imputed_dense": imputed,
            SE_OUT_OF_RANGE_KEY: left_out.provenance(),
        },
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
    vi_to_record: Mapping[int, VariantRecord],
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
    for src_index, record in vi_to_record.items():
        new_index = new_shared_index.get(record.alid)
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
