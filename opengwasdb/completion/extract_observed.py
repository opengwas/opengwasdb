"""`extract-observed`: a Reference-Completed release's observed view, as an Observed-Only
release that can be completed again (ADR 0125).

One command for the two layouts a completion fills through a Dense grid. The grid is extracted
the same way in both (`completion.extract_dense`), and everything after it differs only in what
the layout keeps beside the grid:

* **Dense**: the grid is the release. Its axis is the rows the grid keeps.
* **Hybrid**: the grid is the Dense Component's. The Ragged Overflow is observed-only already,
  so its codes are carried as stored; the shared axis loses the rows neither component
  observes, and the Overflow's variant indices and `dense_to_shared` move with it. A
  crossover, an Overflow association completion moved onto a panel row, stays in the Dense
  Component: it is an observed cell there, and either component is a Hybrid's own.

The axis is named again from the release's dbSNP table, the Top-Hit Indexes, By-Variant Index,
Top-Hit Counts and observed MAF floors are rebuilt from what was written, and what a completion
alone records is left out. Clumps, a Rho Matrix and Indexed Variant Subsets describe the
completed planes, so none is carried: their own steps make them after the next completion.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.completion.extract_dense import (
    ExtractionError,
    ObservedRows,
    observed_rows,
    write_observed_grid,
)
from opengwasdb.completion.genome import completion_genome
from opengwasdb.completion.naming import completion_dbsnp
from opengwasdb.completion.se_out_of_range import LeftOut, carried_counts
from opengwasdb.layouts.dense.build import write_analyses_tsv
from opengwasdb.layouts.dense.top_hits import build_top_hit_indexes
from opengwasdb.layouts.hybrid.splice import carry_segments, rows_observed_by
from opengwasdb.layouts.hybrid.splice_cpra import cpra_origins, write_cpra_axis
from opengwasdb.layouts.ragged.by_variant import build_variant_index, with_variant_index
from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes
from opengwasdb.model.analyses import (
    Analysis,
    read_analysis_records,
    reset_top_hit_counts,
    with_se_out_of_range,
)
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.index_map import IndexMap
from opengwasdb.store.observed_maf_floor import with_release_floors
from opengwasdb.store.open import OpenGWASDBStore, StagedRelease, open_store
from opengwasdb.store.rewrite import copy_release
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import carries_cpra
from opengwasdb.store_reader.hybrid import (
    DENSE_SUBDIR,
    dense_component_path,
    dense_to_shared_path,
)
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.top_hits import add_hit_counts
from opengwasdb.variants.dbsnp_build import BuildDbsnp
from opengwasdb.version import __version__

__all__ = ["EXTRACTED_FROM", "ExtractionError", "ExtractionResult", "extract_observed"]

log = logging.getLogger(__name__)

#: `provenance.extracted_from`: the completed release this observed view was taken from.
EXTRACTED_FROM = "extracted_from"
#: The provenance a completion writes, which an Observed-Only release does not hold.
_COMPLETION_PROVENANCE = ("completion", "source_release_id")
_OVERFLOW = "ragged"
#: The Overflow's arrays that name variants, moved onto the kept axis; the rest are copied.
_OVERFLOW_MOVED = ("variant_index", "eaf_baseline")


@dataclass(frozen=True)
class ExtractionResult:
    output_path: Path
    release_id: str
    n_analyses: int
    n_variants: int
    n_variants_dropped: int
    n_dense_rows: int
    n_observed_dense: int
    n_overflow: int


def extract_observed(
    source_path: str | Path, dest_path: str | Path, *, byte_genome: str | Path,
    dbsnp: str | Path, release_id: str | None = None, n_workers: int = 1,
) -> ExtractionResult:
    """Write the observed view of the completed 0.4.0 Dense or Hybrid release at
    ``source_path`` as a new Observed-Only release at ``dest_path``. The source is only read,
    and a failure leaves nothing at the destination."""
    src, dst = Path(source_path), Path(dest_path)
    source = _checked_source(src)
    if dst.exists():
        raise ExtractionError(f"{dst} exists; an extraction never writes over a release")
    if dst.resolve().is_relative_to(src.resolve()):
        raise ExtractionError(f"{dst} lies in the source release {src}")
    named = release_id or f"{source.manifest.release_id}-observed"
    if named == source.manifest.release_id:
        raise ExtractionError(f"--release-id {named} is the source release's own")
    where = f"source release {src}"
    with completion_genome(source.manifest, byte_genome, source=where) as genome:
        naming = completion_dbsnp(
            source.manifest, genome, dbsnp, layout=source.manifest.primary_layout.value)
        assert naming is not None  # `_checked_source` takes a 0.4.0 release alone
        with OpenGWASDBStore.staging(dst) as staged:
            result = _Extraction(source, staged, named, naming, n_workers).run()
    return replace(result, output_path=dst)


def _checked_source(path: Path) -> OpenGWASDBStore:
    """The source opened, refused before any work unless it is a completed release whose
    imputed cells a Dense grid holds and scores."""
    source = open_store(path)
    manifest = source.manifest
    if not carries_cpra(manifest.format_version):
        raise ExtractionError(
            f"{path} is format_version={manifest.format_version!r}: only a 0.4.0 release's "
            "observed view is extracted")
    if manifest.completion_state is not CompletionState.REFERENCE_COMPLETED:
        raise ExtractionError(f"{path} is {manifest.completion_state.value}: it is an "
                              "observed view already")
    if manifest.primary_layout not in (PrimaryStorageLayout.DENSE, PrimaryStorageLayout.HYBRID):
        raise ExtractionError(f"{path} is {manifest.primary_layout.value}: only a Dense or a "
                              "Hybrid release completes a Dense grid")
    return source


def _identity(n: int) -> IndexMap:
    return IndexMap(np.arange(n, dtype=np.int64))


@dataclass(frozen=True)
class _Extraction:
    """One extraction into its staged release. `hybrid` is the one difference between the
    layouts: where the Dense grid is, and whether an Overflow shares its axis."""

    source: OpenGWASDBStore
    staged: StagedRelease
    release_id: str
    naming: BuildDbsnp
    n_workers: int

    @property
    def hybrid(self) -> bool:
        return self.source.manifest.primary_layout is PrimaryStorageLayout.HYBRID

    def _dense(self, release: Path) -> Path:
        return dense_component_path(release) if self.hybrid else release

    def run(self) -> ExtractionResult:
        started = time.monotonic()
        dense = self._dense(self.source.path)
        encoding = open_store(dense).manifest.encoding
        observed = observed_rows(dense, encoding, self.n_workers)
        if not observed.rows.n_after:
            raise ExtractionError(f"{dense} holds no observed cell")
        self._say("observed rows found", started)
        axis = self._shared_rows(observed.rows)
        if self.hybrid:
            copy_release(self.source.path, self.staged.path, self._left_out())
        target = self._dense(self.staged.path)
        target.mkdir(exist_ok=True)
        write_observed_grid(dense, target, encoding, observed, self.n_workers)
        self._say("Dense grid written", started)
        dbsnp = self._write_axis(axis)
        self._say("axis written", started)
        n_overflow = self._move_overflow(axis, observed.rows) if self.hybrid else 0
        self._write_manifests(axis, observed, dbsnp, n_overflow)
        self._index()
        self._say("indexes built", started)
        self._write_analyses()
        self._say("done", started)
        return ExtractionResult(
            self.staged.path, self.release_id, len(observed.cells), axis.n_after,
            axis.n_before - axis.n_after, observed.rows.n_after, int(observed.cells.sum()),
            n_overflow,
        )

    def _say(self, what: str, started: float) -> None:
        log.info("extract-observed: %s (%.0f s)", what, time.monotonic() - started)

    # ── the axis ──────────────────────────────────────────────────────────

    def _shared_rows(self, dense_rows: IndexMap) -> IndexMap:
        """The release's own axis: a Dense release's grid rows; a Hybrid's shared rows that
        a kept Dense row or an Overflow association names."""
        if not self.hybrid:
            return dense_rows
        root = self.source.path
        n_analyses = int(release_arrays(root)[_OVERFLOW]["offsets"].shape[0]) - 1
        with_axis = self.source.variant_axis(aliases=False)
        try:
            n_shared = int(with_axis.n_variants)
        finally:
            with_axis.close()
        keep, _ = rows_observed_by(root, np.ones(n_analyses, dtype=bool), n_shared,
                                   self.n_workers)
        keep[np.load(dense_to_shared_path(root))[dense_rows.kept]] = True
        return IndexMap.keeping(keep)

    def _write_axis(self, axis: IndexMap) -> dict[str, Any]:
        """The kept rows' CPRAs and source CPRAs, a window at a time, and the axis files the
        one writer makes of them, named from the release's dbSNP table."""
        keys: list[str] = []
        origins: list[str | None] = []
        for rows, cpras, sources in cpra_origins(self.source.path):
            held = axis.old_to_new[rows] >= 0
            keys.extend(cpras[held].tolist())
            origins.extend(sources[held].tolist())
        if len(keys) != axis.n_after:
            raise ExtractionError(f"{self.source.path}: its axis names {len(keys):,} of the "
                                  f"{axis.n_after:,} rows kept")
        return write_cpra_axis(self.staged.path, keys, origins, self.naming, self.n_workers)

    # ── the Overflow ──────────────────────────────────────────────────────

    def _left_out(self) -> frozenset[Path]:
        """What the copy of a Hybrid leaves out: the Dense Component, which the extraction
        writes, the axis, the Overflow's arrays that name variants, and what is derived."""
        ragged = Path("data.zarr") / _OVERFLOW
        axis = {Path(e.name) for e in self.source.path.iterdir()
                if e.name.startswith(("variants.tsv.gz", "variant_"))}
        return frozenset({
            Path(DENSE_SUBDIR), Path("data.zarr/top_hits"), ragged / "by_variant",
            *(ragged / name for name in _OVERFLOW_MOVED), *axis,
        })

    def _move_overflow(self, axis: IndexMap, dense_rows: IndexMap) -> int:
        """The Overflow and the Dense Component's row map, onto the kept shared rows. Dropping
        rows keeps their order, so each Analysis's segment stays sorted, and its codes, its
        offsets and its exact-value tables (keyed by association) are the source's bytes."""
        root, staged = self.source.path, self.staged.path
        ragged = release_arrays(root)[_OVERFLOW]
        if store_arrays.R2_PRED in ragged:
            raise ExtractionError(f"{root}: its Overflow holds imputed associations")
        offsets = np.asarray(ragged["offsets"][:], dtype=np.int64)
        carry_segments(root, staged, "variant_index", offsets, _identity(len(offsets) - 1),
                       mapped=axis.old_to_new, n_workers=self.n_workers)
        if "eaf_baseline" in ragged:
            held = ragged["eaf_baseline"]
            store_arrays.create_array(
                store_arrays.open_group_for_write(staged / "data.zarr" / _OVERFLOW, "a"),
                "eaf_baseline", ArrayRole.RAGGED_PER_VARIANT,
                data=np.asarray(held[:])[axis.kept], dtype=held.dtype,
                fill_value=held.fill_value, compressor=store_arrays.compressor_of(held),
            )
        shared = np.load(dense_to_shared_path(root))
        np.save(dense_to_shared_path(staged),
                axis.old_to_new[shared[dense_rows.kept]].astype(shared.dtype))
        build_variant_index(staged, n_axis=axis.n_after, n_workers=self.n_workers)
        return int(offsets[-1])

    # ── the records ───────────────────────────────────────────────────────

    def _write_manifests(
        self, axis: IndexMap, observed: ObservedRows, dbsnp: dict[str, Any], n_overflow: int
    ) -> None:
        """Every manifest the source holds, restated for its observed view. The root's comes
        first: from then the Dense Component reads the axis it shares (`shared_axis_root`)."""
        at = datetime.now(UTC).isoformat()
        root = self._observed_manifest(self.source.manifest, at, axis.n_after)
        root.provenance["dbsnp"] = dbsnp
        if not self.hybrid:
            self._state_layout(root.provenance, "dense", self.staged.path)
            self.staged.write_manifest(root)
            return
        dense = dense_component_path(self.staged.path)
        hybrid = {**root.provenance["hybrid"], "n_panel": observed.rows.n_after,
                  "n_off_panel": axis.n_after - observed.rows.n_after,
                  "n_overflow_associations": n_overflow}
        root.provenance["hybrid"] = hybrid
        self._state_layout(root.provenance, "hybrid", dense)
        ragged = {k: v for k, v in root.provenance.get("ragged", {}).items() if k != "by_variant"}
        root.provenance["ragged"] = with_variant_index(self.staged.path, ragged)
        self.staged.write_manifest(root)
        component = self._observed_manifest(
            StoreManifest.load(dense_component_path(self.source.path)), at, observed.rows.n_after)
        self._state_layout(component.provenance, "dense", dense)
        StagedRelease(dense).write_manifest(component)

    def _observed_manifest(self, held: StoreManifest, at: str, n_variants: int) -> StoreManifest:
        """``held`` as its observed view's: Observed-Only, with no panel frequency declared,
        and in its provenance the release it came from in place of the completion's record."""
        provenance = {k: v for k, v in held.provenance.items() if k not in _COMPLETION_PROVENANCE}
        if "n_variants" in provenance:
            provenance["n_variants"] = n_variants
        provenance[EXTRACTED_FROM] = {
            "release_id": held.release_id, "created_at": held.created_at,
            "opengwasdb_version": __version__,
        }
        return replace(
            held, release_id=self.release_id, created_at=at, clumps=None,
            completion_state=CompletionState.OBSERVED_ONLY, provenance=provenance,
            encoding=held.encoding.with_eaf_reference(False),
        )

    @staticmethod
    def _state_layout(provenance: dict[str, Any], block: str, dense: Path) -> None:
        """The layout the grid at ``dense`` was written in, in the block that records it."""
        attrs = dict(release_arrays(dense).attrs)
        layout = {k: attrs[k] for k in ("chunk_shape", "shard_shape", "compressor", "zarr_format")}
        provenance[block] = {**provenance.get(block, {}), **layout}

    def _index(self) -> None:
        dense = self._dense(self.staged.path)
        build_top_hit_indexes(dense, encoding=StoreManifest.load(dense).encoding,
                              n_workers=self.n_workers)
        if self.hybrid:
            build_ragged_top_hit_indexes(
                self.staged.path, encoding=StoreManifest.load(self.staged.path).encoding,
                n_workers=self.n_workers)

    def _write_analyses(self) -> None:
        """The source's Analyses, each less what its completion recorded, with the Top-Hit
        Counts and observed MAF floors of the release just written."""
        analyses = sorted(read_analysis_records(self.source.analyses_path),
                          key=lambda a: int(a.analysis_index))
        completion = self.source.manifest.provenance.get("completion", {})
        rows = reset_top_hit_counts(_uncompleted(analyses, completion, self.source))
        rows = with_release_floors(self.staged.path, rows, self.n_workers)
        _say_moved_floors(analyses, rows)
        rows = add_hit_counts(self._dense(self.staged.path), rows)
        if self.hybrid:
            rows = add_hit_counts(self.staged.path, rows)
        write_analyses_tsv(self.staged.path, rows)


def _uncompleted(
    analyses: list[Analysis], completion: Mapping[str, Any], source: OpenGWASDBStore
) -> list[Analysis]:
    """``analyses`` without the completion's columns, and with the fills it left missing for
    their SE taken off `n_missing_se_out_of_range`: a fill is nothing the source held."""
    counts = carried_counts(analyses, source.manifest.format_version, source=str(source.path))
    assert counts is not None  # a 0.4.0 release records one for every Analysis
    observed = counts - LeftOut.from_provenance(completion, len(analyses)).imputed
    if (observed < 0).any():
        raise ExtractionError(f"{source.path}: an Analysis records fewer SEs out of range than "
                              "its completion left missing")
    return with_se_out_of_range([
        replace(a, completed_against="", completion_median_pearson_r="",
                completion_n_imputed_total="", completion_n_missing_total="",
                completion_observed_maf_floor=None, completion_n_below_floor_total=None,
                completion_reference_n=None)
        for a in analyses
    ], observed)


def _say_moved_floors(before: list[Analysis], after: list[Analysis]) -> None:
    """Name the Analyses whose stored frequencies give another observed MAF floor than their
    completion used: one a splice coded again under another plan (`with_floor_columns`)."""
    moved = [a.analysis_id for a, b in zip(before, after, strict=True)
             if a.completion_observed_maf_floor
             and a.completion_observed_maf_floor != b.observed_maf_floor]
    if moved:
        log.warning("extract-observed: %d Analysis(es) store another observed MAF floor than "
                    "their completion used: %s", len(moved), ", ".join(moved[:10]))
