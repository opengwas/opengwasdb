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
of being silently shadowed by a lower-fidelity one. ``_Crossovers`` selects every
such crossover once the Dense pass has its completed axis, and the pass's band write
writes the real observed value into the completed Dense Component (marked
``imputed=0``, a genuine observation, not a guess) in place of whatever dense
completion computed there, before the band is written; the rebuilt overflow excludes
it -- so no association ever needs to choose between the two components, and no real
observation is ever discarded in favour of an estimate (issue #99).

The crossovers are written in the Dense output itself, not over it afterwards (#593):
every plane's shard is written once, and the pass builds its Top-Hit Index and counts
once, from the final cells. The fit never sees a crossover: the LD blocks read the
source's Dense grid alone, and have finished before any band is written. The band write
reads what each crossover replaces from its own codes before writing them, and the
Hybrid's records take those cells off the pass's totals (`_publish_crossover_records`).

A 0.4.0 completion checkpoints its Dense pass beside the destination and keeps it until the
Hybrid is published, so an interrupted one is resumed (`resume_hybrid_completion`, #569):
the Dense pass from its checkpointed blocks, then the phases above, unchanged.
"""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb import top_hits
from opengwasdb.admission.membership import read_membership_counts
from opengwasdb.build.ordered_pool import owned_pools
from opengwasdb.completion.checkpoint import (
    HYBRID_COMPLETION_KEY,
    SOURCE_IDENTITY_KEY,
    checkpoint_dir_for,
    checkpoint_options,
    destination_of,
    read_checkpoint_params,
    require_fresh_destination,
    require_recorded,
    source_identity,
)
from opengwasdb.completion.crossover_cells import (
    Column,
    CrossoverCells,
    CrossoverSpill,
    FileColumn,
    Observations,
    Overwritten,
)
from opengwasdb.completion.genome import CompletionGenome, completion_genome
from opengwasdb.completion.hybrid_checkpoint import (
    DERIVED_BINDINGS,
    Finalisation,
    RunLock,
    adopting,
    hand_back,
    recover_staging,
)
from opengwasdb.completion.keys import source_keys, source_records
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
    CellValues,
    log_se_out_of_range,
    storable,
)
from opengwasdb.encoding.banding import analysis_runs
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.dense.build import write_analyses_tsv
from opengwasdb.layouts.dense.complete import (
    CompletionResult,
    FloorSkips,
    check_resumed_pass,
    finalisation_bindings,
    resume_dense_pass,
    start_dense_completion,
)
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
    with_se_out_of_range,
)
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE
from opengwasdb.store.arrays import SE_EXACT
from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store.collisions import CollisionRecord, recorded
from opengwasdb.store.largest_sample_size import LargestSampleSizes, check_sample_sizes
from opengwasdb.store.observed_maf_floor import (
    FloorReader,
    ObservedMafFloors,
    below_floor_note,
    below_floor_total,
    recorded_floors,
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
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.associations import Associations, Cells, CsrReader
from opengwasdb.store_reader.encoding.plan import StoreEncoding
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
    the imputed count it reported, before the crossovers it wrote are taken off."""

    dir: Path
    alids: list[str]
    alid_to_row: dict[str, int]
    encoding: StoreEncoding
    n_imputed: int
    n_below_floor: int | None = None
    #: What judged the cells the Dense pass skipped below the floor (#565); None for 0.3.
    skips: FloorSkips | None = None
    #: What the crossovers the pass's band write wrote had replaced (#593).
    overwritten: Overwritten | None = None


@dataclass(frozen=True)
class _SourceOverflow:
    """The observed source's Ragged Overflow Component and shared axis, read
    once and shared by the crossovers the Dense pass writes and the overflow rebuild.

    ``offsets`` partitions the flat association arrays (``variant_index``,
    ``z``, ``se``, ``eaf``, and ``n`` where the Overflow keeps per-variant N) by
    Analysis; ``vi_to_key`` maps each overflow association's source shared-axis
    index to its key.
    """

    offsets: np.ndarray
    variant_index: Column
    z: Column
    se: Column
    eaf: Column
    n_analyses: int
    vi_to_key: dict[int, str]
    source_key_by_key: dict[str, str | None]
    rsid_by_alid: dict[str, str]
    #: Each association's stored N (NaN where it holds none), or None where the source's
    #: Overflow keeps no `n` plane (ADR 0117): carried through the rebuild and the fold.
    n: Column | None = None
    #: What the Dense pass reads of these associations, taken in the one decode (#593).
    record: _OverflowRecord = field(default_factory=lambda: _OverflowRecord(None, None))


@dataclass(frozen=True)
class _SharedAxis:
    """The completed store's shared union axis and the counts describing it.

    ``alids`` are in shared-index order: every completed Dense row plus every
    overflow variant that did not cross onto the extended panel. ``crossing`` says which
    source-overflow associations crossed (each Overflow variant's completed row), which the
    Dense pass wrote into the Dense Component and the overflow rebuild must not rewrite:
    asked an Analysis at a time, never held one an association. ``n_imputed`` is
    the corrected count, less the imputed cells the crossovers replaced.
    """

    alids: list[str]
    index: dict[str, int]
    dense_alids: list[str]
    crossing: _VariantRows
    #: Each Overflow variant's shared index, by its source shared-axis index (#599).
    shared: _VariantRows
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
    with (
        completion_genome(src_manifest, byte_genome, source=f"source release {src}") as genome,
        _held_destination(dst, genome) as lock,
    ):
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
            dense_pass, lock=lock,
        )


@contextmanager
def _held_destination(dst: Path, genome: CompletionGenome | None) -> Iterator[RunLock | None]:
    """A 0.4.0 completion's hold on its destination (`RunLock`), from before it may discard
    a checkpoint there (``--overwrite``) until its own is removed once it publishes (#594);
    a 0.3 one keeps no checkpoint, and stages as every release does."""
    if genome is None:
        yield None
        return
    lock = RunLock(checkpoint_dir_for(dst))
    lock.acquire()
    try:
        yield lock
    finally:
        lock.release()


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
    # The checkpoint as it is, symlinks resolved, once: every read, the adoption and the
    # removal once it publishes are of that directory, never of a link to it (#594 review).
    checkpoint = checkpoint_dir_for(destination_of(checkpoint_dir))
    # One run works a destination at a time, from before it reads the checkpoint until the
    # checkpoint is removed once it publishes: the destination is the one the checkpoint is
    # named for, so nothing is read before the lock that a run holding it could replace
    # (#594). The staged release an interrupted run left is adopted below.
    lock = RunLock(checkpoint)
    try:
        lock.acquire()
        params, record = _recorded_hybrid_completion(checkpoint)
        src, dst = Path(record["source_path"]), Path(record["dest_path"])
        source = _open_observed_hybrid_source(src)
        src_manifest = source.manifest
        require_recorded(record, SOURCE_IDENTITY_KEY, source_identity(src, src_manifest))
        panel = PanelSource(params["ld_dir"], params["ancestry"], params["ld_panel_id"])
        options = replace(
            checkpoint_options(params, n_workers), overwrite=bool(record["overwrite"]))
        where = f"source release {src}"
        with completion_genome(src_manifest, params.get("byte_genome"), source=where) as genome:
            naming = resume_completion_dbsnp(src_manifest, genome, params, layout="Hybrid")
            gated = _check_increment_completion(
                src_manifest, dst, panel, options, genome, naming, record["increment_of"]
            )
            # Its inputs held to the record, the staged release an interrupted run left is
            # found, to adopt (#594).
            adopt = recover_staging(checkpoint, dst, lock)
            return _complete_hybrid(
                src, dst, src_manifest, panel, options, genome, naming, recorded(source), gated,
                _ResumedPass(checkpoint, params), adopt=adopt, lock=lock,
            )
    finally:
        lock.release()


def _recorded_hybrid_completion(
    checkpoint: Path,
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    """The checkpoint's parameters and its Hybrid completion's record, read once, under the
    lock on the destination it is named for, which the record must name too."""
    params = read_checkpoint_params(checkpoint)
    record = params.get(HYBRID_COMPLETION_KEY)
    if not isinstance(record, Mapping):
        raise ValueError(
            f"{checkpoint} records no Hybrid completion ({HYBRID_COMPLETION_KEY}): a Dense "
            "completion's checkpoint is resumed with complete-dense-resume"
        )
    named = destination_of(checkpoint)
    if Path(record["dest_path"]).resolve() != named:
        raise ValueError(
            f"{checkpoint} records the destination {record['dest_path']}, not {named}, the "
            "one it is named for: it was moved or edited, and is not resumed"
        )
    return params, record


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
        overflow: _OverflowRecord, crossovers: _Crossovers, finalisation: Finalisation | None,
    ) -> CompletionResult:
        """Complete ``source``, the Dense Component, to ``dst`` from the start, its band
        write writing ``crossovers`` and its units recorded in ``finalisation`` (#594)."""
        return start_dense_completion(
            source, dst, panel, options, self.not_imputed.impute, genome, naming=naming,
            checkpoint_params=self.params, gated=gated, also_observed=overflow.floors,
            checkpoint_dir=self.checkpoint, also_stored=overflow.largest, crossovers=crossovers,
            finalisation=finalisation,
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
        overflow: _OverflowRecord, crossovers: _Crossovers, finalisation: Finalisation | None,
    ) -> CompletionResult:
        """Complete ``source``, the Dense Component, to ``dst`` from the checkpoint, its
        band write writing ``crossovers`` as a fresh pass does, each band once: a band
        recorded in ``finalisation`` (#594) is not written again, and one in flight when the
        run was interrupted is written whole. The resumed pass holds the checkpoint to the
        panel: an Increment's to the one its preflight gated (``gated``), not hashed again
        (#599), another's to the one it gates itself. ``panel`` is not read."""
        return resume_dense_pass(
            self.checkpoint, self.params, source, genome, naming, options, dst=dst,
            crossovers=crossovers, finalisation=finalisation, gated=gated,
        )

    def check(self, source: OpenGWASDBStore, genome: CompletionGenome | None,
              gated: BoundPanel | None) -> None:
        """The pass's inputs held to the checkpoint, as `run` holds them, where its record
        holds the Hybrid finished and only its publication is left (#594): the floors and
        largest N are the checkpoint's, so nothing is decoded to check them (#599), and an
        Increment's panel is the one its preflight gated (``gated``)."""
        check_resumed_pass(self.checkpoint, self.params, source, genome, gated)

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


@dataclass(frozen=True)
class _HybridRun:
    """What one Hybrid completion is given, which each of its phases reads."""

    src: Path
    dst: Path
    src_manifest: StoreManifest
    panel: PanelSource
    options: CompletionOptions
    genome: CompletionGenome | None
    naming: BuildDbsnp | None
    collision_record: CollisionRecord | None
    gated: BoundPanel | None
    dense_pass: _DensePass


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
    *,
    adopt: Path | None = None,
    lock: RunLock | None = None,
) -> HybridCompletionResult:
    """Complete the Hybrid in one staged release, published whole. A 0.4.0 completion
    records each unit after its LD blocks in its checkpoint as it finishes (#594,
    `completion.hybrid_checkpoint`); a resume adopts the staged release an interrupted
    run left (``adopt``), reuses every unit recorded, and replays the one it was in. Its
    caller holds the destination (``lock``) throughout, the checkpoint's removal included."""
    run = _HybridRun(src, dst, src_manifest, panel, options, genome, naming, collision_record,
                     gated, dense_pass)
    if dense_pass.checkpoint is not None and lock is None:
        raise RuntimeError("a checkpointed Hybrid completion runs holding its destination")
    result = _staged_hybrid(run, adopt, lock)
    dense_pass.published()
    return result


def _staged_hybrid(
    run: _HybridRun, adopt: Path | None, lock: RunLock | None,
) -> HybridCompletionResult:
    """The completion in its staged release, its record kept where it has one: the record
    names where an adopted release goes before it moves (`adopting`); every worker the run
    forks is joined before anything else lets go (`owned_pools`); on any failure, its
    commit's included, the staged release is kept once the record is begun (`hand_back`);
    and the record says what it is publishing before it does."""
    checkpoint = run.dense_pass.checkpoint
    on_adopt = None if checkpoint is None else partial(adopting, checkpoint)
    keep = None if checkpoint is None else partial(hand_back, checkpoint)
    with OpenGWASDBStore.staging(run.dst, overwrite=run.options.overwrite, adopt=adopt,
                                 on_adopt=on_adopt, hand_back=keep) as staged:
        fin = None if checkpoint is None or lock is None else (
            Finalisation(checkpoint, staged.path, lock, source=run.src))
        # Every pool the run opens is settled, its workers joined, before the staged
        # release is handed back or the destination let go, however the run ends (#594).
        with nullcontext() if fin is None else fin.retained(), owned_pools():
            result = _completed_hybrid(run, staged, fin)
            if fin is not None:
                fin.publishing()
    return result


def _completed_hybrid(
    run: _HybridRun, staged: StagedRelease, fin: Finalisation | None,
) -> HybridCompletionResult:
    """The completion's phases in ``staged``, each unit recorded in ``fin``."""
    if fin is not None and (finished := fin.reuse("hybrid")) is not None:
        return _finished_hybrid(run, staged, fin, finished)
    src, genome = run.src, run.genome
    if genome is not None and not (fin is not None and fin.started):
        _carry_admission_counts(src, staged.path)
    with _overflow_scratch(staged.path) as scratch:
        # Read the source overflow once, into the scratch: the crossovers the Dense pass
        # writes are its.
        overflow = _read_source_overflow(
            src, cpras=genome is not None, scratch=scratch, summarise=_summarises(run),
            n_workers=run.options.n_workers,
        )
        crossovers = _Crossovers.of(overflow, src, scratch)
        # Phase 1: complete the Dense Component via the dense pipeline, its band
        # write writing the panel crossovers (#593).
        dense = _complete_dense_component(
            src, staged.path, run.panel, run.options, genome, run.naming, run.gated,
            run.dense_pass, crossovers, fin,
        )
        axis, analyses, written = _hybrid_phases(run, staged, fin, dense, crossovers, overflow)
    # Phase 4: manifest, overflow top hits and the shared rollups.
    _finalize_completed_hybrid(
        staged, run.src_manifest, run.options.release_id,
        _root_analyses(src, analyses, written.left_out), axis, overflow, written,
        remove=Path.unlink if fin is None else partial(fin.set_aside, "hybrid"),
        n_workers=run.options.n_workers,
    )
    # The skips the crossovers left: one over a skipped cell takes it off (`_unskipped`).
    n_below_floor = None if dense.n_below_floor is None else below_floor_total(analyses)
    return _recorded_result(fin, HybridCompletionResult(
        output_path=run.dst, n_variants=axis.n_shared, n_analyses=overflow.n_analyses,
        n_panel=axis.n_panel, n_off_panel=axis.n_off_panel, n_overflow=written.n_associations,
        n_imputed=axis.n_imputed, n_below_floor=n_below_floor,
    ))


def _summarises(run: _HybridRun) -> bool:
    """Whether the Overflow's decode takes its floors and largest N: for a 0.4.0
    completion's start alone. A resume reads both from its checkpoint (#599)."""
    return run.genome is not None and isinstance(run.dense_pass, _StartedPass)


def _recorded_result(
    fin: Finalisation | None, result: HybridCompletionResult,
) -> HybridCompletionResult:
    """The Hybrid's unit recorded done with its result, which a resume past it reports."""
    if fin is not None:
        fin.complete("hybrid", {"result": {
            k: v for k, v in asdict(result).items() if k != "output_path"}})
    _say_done(result)
    return result


def _hybrid_phases(
    run: _HybridRun, staged: StagedRelease, fin: Finalisation | None, dense: _CompletedDense,
    crossovers: _Crossovers, overflow: _SourceOverflow,
) -> tuple[_SharedAxis, list[Analysis], _OverflowWrite]:
    """Phases 2 and 3, the first of the Hybrid's own unit after the Dense pass's (#594):
    the Analyses left Observed-Only recorded, the crossovers' records and the shared union
    axis rebuilt, then the shared variant table and map and the Overflow on them."""
    if fin is not None:
        fin.enter("hybrid")
    _record_not_imputed(dense.dir, run.dense_pass.not_imputed)
    axis = _remap_shared_axis(dense, crossovers, run.src)
    analyses = _read_analyses(dense.dir)
    written = _write_shared_tables_and_overflow(
        staged, run.src, run.src_manifest, dense, axis, overflow, run.naming,
        run.collision_record, scratch=crossovers.scratch, n_workers=run.options.n_workers,
    )
    return axis, analyses, written


def _say_done(result: HybridCompletionResult) -> None:
    print(
        f"Hybrid completion done: {result.n_imputed:,} imputed dense cells held after the "
        f"Overflow fold, {result.n_overflow:,} overflow associations"
        f"{below_floor_note(result.n_below_floor)}"
    )


def _finished_hybrid(
    run: _HybridRun, staged: StagedRelease, fin: Finalisation, finished: Mapping[str, Any],
) -> HybridCompletionResult:
    """A resume whose record holds the Hybrid finished, its publication all that is left
    (#594). Its staged files were held to the last marker as it was adopted
    (`Finalisation`); its parameters, package and record format are held to the record
    (`DERIVED_BINDINGS`: what it does not make again), and its inputs to the checkpoint as a
    resume that runs the Dense pass holds them. Its result is the one recorded."""
    dense_pass = run.dense_pass
    if not isinstance(dense_pass, _ResumedPass):
        raise RuntimeError("a Hybrid completion from the start has no finished record")
    fin.require_bindings(finalisation_bindings(dense_pass.checkpoint), derived=DERIVED_BINDINGS)
    dense_pass.check(open_store(dense_component_path(run.src)), run.genome, run.gated)
    result = HybridCompletionResult(output_path=run.dst, **finished["result"])
    _say_done(result)
    return result


#: Where a Hybrid completion keeps its decoded Overflow and its placed crossovers, in its
#: staged release (#593): discarded with the staging, and removed before it is published.
_OVERFLOW_SCRATCH = ".overflow-scratch"


@contextmanager
def _overflow_scratch(staged: Path) -> Iterator[Path]:
    """A directory in the staged release for the files the Overflow's decode and the
    crossovers' placement write, so that nothing one an association or a crossover is held
    in memory through the Dense pass's fit; removed once the Overflow is rebuilt. Its files
    are read a window at a time and never held mapped (`FileColumn`), so nothing is open
    when it is removed. A file that cannot be removed fails the completion before anything
    is published, never a release carrying a decoded column (#593 review); work that failed
    already keeps its own error, the staging discarded whole. A resume decodes the source
    again into its own staging: nothing here outlives the run that wrote it, and nothing in
    a checkpoint names it."""
    scratch = staged / _OVERFLOW_SCRATCH
    scratch.mkdir()
    try:
        yield scratch
    except BaseException:
        shutil.rmtree(scratch, ignore_errors=True)
        raise
    shutil.rmtree(scratch)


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
    crossovers: _Crossovers,
    fin: Finalisation | None = None,
) -> _CompletedDense:
    """Run the dense reference-completion pipeline on the Dense Component, its band
    write writing ``crossovers`` (#593), then read back the completed axis and plan it
    recorded.

    ``start_dense_completion`` derives the per-Analysis ancestry-match filter
    (ADR 0028) itself from the component's own analyses.tsv, so the filter is
    applied uniformly regardless of which pipeline entry point is used.
    """
    log.info("Completing Dense Component via the dense reference-completion pipeline")
    dense_dir = dense_component_path(staged_path)
    # Each Analysis's reference N is the largest N it stores in either component (#587),
    # and its floor of both (#565): the Overflow's, taken in its one decode (#593).
    overflow = crossovers.overflow.record
    dense_result = dense_pass.run(
        open_store(dense_component_path(src)),
        dense_dir,
        panel,
        # The crossovers replace some of this pass's imputed cells, so the total is the
        # Hybrid's to state, after it (#545). The pass never discards a checkpoint: only the
        # caller's --overwrite does, before it starts (`_StartedPass.of`).
        replace(options, report_totals=False),
        genome,
        naming,
        gated,
        overflow,
        crossovers,
        fin,
    )
    dense = open_store(dense_dir)
    # Its keys alone: the rest of each row is the Dense Component's own axis files', which
    # are dropped before publication (#593).
    with closing(dense.variant_axis(aliases=False)) as dense_axis:
        dense_alids = source_keys(dense_axis, cpra=genome is not None)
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
        overwritten=dense_result.overwritten,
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


def _floors_to_derive(src: Path) -> list[str] | None:
    """The Analyses' ids, in ``analysis_index`` order, where the source's `analyses.tsv`
    records no observed MAF floors (built before #568), whose Overflow floors (#565) the
    Overflow's decode derives; None where it records them, as a Hybrid build records each
    over both components, which the Dense pipeline reads (`start_dense_completion`'s
    ``also_observed``, the lower of the two)."""
    analyses = read_analysis_records(src / "analyses.tsv")
    if recorded_floors(analyses) is not None:
        return None
    return [a.analysis_id for a in analyses]


# ── Phase 2: crossover records + shared-axis rebuild ────────────────────────
# Since #593 the Dense pass writes the crossovers in its band write (`_Crossovers`); this
# phase checks what it wrote, corrects the records once and rebuilds the shared axis.


@dataclass(frozen=True)
class _OverflowColumns:
    """The source's Ragged Overflow as `offsets` and whole flat columns (`variant_index`,
    `z`, `se`, `eaf`, and `n` where it keeps an `n` plane, None otherwise), each a file's,
    mapped read-only; the variants its associations use (``used``, a byte a variant of the
    source axis up to the last one used, 1 where one is: never a Python set of every
    variant, #599); and what the Dense pass
    reads of them (`record`), all from one windowed decode."""

    offsets: np.ndarray
    variant_index: Column
    z: Column
    se: Column
    eaf: Column
    n: Column | None
    used: bytearray
    record: _OverflowRecord


#: The Overflow decode's window: the reader's scan window (None), or this many cells.
_DECODE_WINDOW: int | None = None
#: The windows a band of the Overflow's decode reads, in one worker (#599 review).
_DECODE_BAND_WINDOWS = 8
#: What a worker of the decode holds a cell of its window: the reader's decode of Z, SE,
#: EAF, N, the variant and the Analysis, its classification and the file writes' copies.
_DECODE_CELL_BYTES = 128


def _read_overflow_columns(
    src: Path, *, summarise: bool, scratch: Path, n_workers: int = 1,
) -> _OverflowColumns:
    """The source's Ragged Overflow, read through the Association Reader a window at a time,
    once, into files under ``scratch``: the columns, and, for a 0.4.0 completion
    (``summarise``), each Analysis's largest stored N (#587) and, where `analyses.tsv`
    records none, its Overflow's observed MAF floor (#565), taken from the windows the
    decode reads (#593), never in a pass of their own. Bands of whole windows run across
    ``n_workers`` forked workers (`banded_pass`, #599 review), each writing its rows of the
    columns where they belong and handing back its reductions, which the parent takes
    together; a worker holds one window at once. The windows are the reader's own,
    however the bands split them, so every value is the one-process decode's.

    D1: the Overflow is carried across, so the reader refuses a cell the
    presence rule calls invalid, as the Dense Component's completion refuses
    one of its own; the decode refuses an N code that is no sample size, which the largest
    N is never read from. The Overflow is observed by construction (ADR 0026), so it
    owes no imputed mask. An Increment's exact SEs (`ragged/se_exact`) replace the decoded
    ones window by window (`_exact_window`).
    """
    reader = _open_overflow(src)
    total = reader.structure.sequence_length
    offsets = np.asarray(reader.structure.offsets, dtype=np.int64)
    if reader.carries_n:
        _require_n_cells(src, total)
    _exact_plane(src, total)  # refused here, before any band; each worker opens its own
    summary = _OverflowSummary(
        len(offsets) - 1, _floors_to_derive(src) if summarise else None, summarise=summarise)
    columns = _ColumnFiles(scratch / "overflow", carries_n=reader.carries_n, n_rows=total)
    window = int(_DECODE_WINDOW or reader.structure.scan_window)
    step = window * _DECODE_BAND_WINDOWS
    bands = [(lo, min(lo + step, total)) for lo in range(0, total, step)]
    work = _OverflowDecode(str(src), offsets, window, columns.directory,
                           summary.floor_ids, summarise, held=reader)
    used = bytearray()
    read = 0
    for band in banded_pass(
        work, bands, n_workers, what="the Overflow's decode",
        band_bytes=_DECODE_CELL_BYTES * window + 64 * 1024**2,
        result_bytes=16 * len(offsets) + 16 * 1024**2,
    ):
        read += band.rows
        summary.take(band)
        _or_used(used, band.used, band.n_used)
    if read != total:
        raise HybridCompletionError(
            f"{src}: the Overflow's windows read {read:,} associations of {total:,}")
    return _OverflowColumns(offsets, *columns.columns(), used, summary.record())


def _open_overflow(src: Path) -> CsrReader:
    return CsrReader.open(
        src, source="complete-hybrid, the source's Ragged Overflow", requires_mask=False
    )


@dataclass(frozen=True)
class _DecodedBand:
    """What a band of the Overflow's decode hands its parent: the rows it read, its
    Analyses' smallest observed MAF (None where no floor is derived) and largest N (None
    where none is reduced), and the variants it used, packed a bit each (`np.packbits`)."""

    rows: int
    lowest: np.ndarray | None
    largest: np.ndarray | None
    used: np.ndarray
    n_used: int


class _OverflowDecode(OpensOnce):
    """A band of the Overflow's decode: its windows read through the Association Reader,
    which each process opens once, written to the columns' files at their own rows."""

    def __init__(self, src: str, offsets: np.ndarray, window: int, directory: Path,
                 floor_ids: tuple[str, ...] | None, summarise: bool, *,
                 held: CsrReader) -> None:
        self.src, self.offsets, self.window = src, offsets, window
        self.directory, self.floor_ids, self.summarise = directory, floor_ids, summarise
        #: The parent's reader, which a band run in the parent reads through; a forked
        #: worker opens its own (ADR 0056), and none is pickled.
        self.held = (os.getpid(), held)

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in super().__getstate__().items() if k != "held"}

    def _reader(self) -> tuple[CsrReader, Any]:
        src, total = Path(self.src), int(self.offsets[-1])
        pid, held = self.__dict__.get("held", (None, None))
        opened: tuple[CsrReader, Any] = self.opened(lambda: (
            held if pid == os.getpid() else _open_overflow(src), _exact_plane(src, total)))
        return opened

    def band(self, lo: int, hi: int) -> _DecodedBand:
        src = Path(self.src)
        reader, exact = self._reader()
        columns = _ColumnFiles.opened(self.directory, carries_n=reader.carries_n)
        summary = _OverflowSummary(len(self.offsets) - 1, self.floor_ids,
                                   summarise=self.summarise)
        used = bytearray()
        for start in range(lo, hi, self.window):
            cells = Cells.positions(
                np.arange(start, min(start + self.window, hi), dtype=np.int64))
            assert cells.pos is not None
            rows = slice(int(cells.pos[0]), int(cells.pos[-1]) + 1)
            found = reader.read(cells, expect_spaces=reader.spaces)
            se = found.se if exact is None else _exact_window(src, exact, rows, found.se)
            columns.write(rows.start, found.variant_index, found.z, se, found.eaf, found.n)
            _mark_used(used, found.variant_index)
            summary.add(np.searchsorted(self.offsets, cells.pos, side="right") - 1, found)
        return _DecodedBand(
            hi - lo,
            None if summary.floors is None else summary.floors.lowest(),
            summary.largest.largest if self.summarise else None,
            np.packbits(np.frombuffer(used, dtype=np.uint8)), len(used),
        )


def _or_used(used: bytearray, packed: np.ndarray, n: int) -> None:
    """Mark in ``used`` each variant a band marked (``packed``, ``n`` bytes unpacked)."""
    if not n:
        return
    if n > len(used):
        used.extend(bytes(n - len(used)))
    mine = np.frombuffer(used, dtype=np.uint8)[:n]
    np.bitwise_or(mine, np.unpackbits(packed, count=n), out=mine)


def _mark_used(used: bytearray, variant_index: np.ndarray) -> None:
    """Mark each variant a window's associations use in ``used``, grown to hold the last."""
    if not len(variant_index):
        return
    last = int(np.max(variant_index))
    if last >= len(used):
        used.extend(bytes(last + 1 - len(used)))
    np.frombuffer(used, dtype=np.uint8)[np.asarray(variant_index, dtype=np.int64)] = 1


class _OverflowSummary:
    """What a completion takes from the Overflow's decoded windows besides its columns: each
    Analysis's largest stored N, refused for a count no code spells whatever the
    completion, and recorded for a 0.4.0 one (``summarise``); and, where `analyses.tsv`
    records no floors, each one's observed MAF floor by `sequence_floors`'s rule."""

    def __init__(self, n_analyses: int, floor_ids: Iterable[str] | None, *,
                 summarise: bool) -> None:
        self.floor_ids = None if floor_ids is None else tuple(floor_ids)
        self.floors = None if self.floor_ids is None else FloorReader(self.floor_ids)
        self.largest = LargestSampleSizes(n_analyses)
        self.summarise = summarise

    def take(self, band: _DecodedBand) -> None:
        """A band's reductions, decoded in a worker: the smaller floor, the larger N."""
        if self.floors is not None and band.lowest is not None:
            self.floors.add_lowest(band.lowest)
        if self.summarise and band.largest is not None:
            self.largest.add_largest(band.largest)

    def add(self, analysis: np.ndarray, found: Associations) -> None:
        if self.floors is not None:
            self.floors.add_observed(analysis, found.z, found.eaf)
        if found.n is None:
            return
        if self.summarise:
            self.largest.add(analysis, found.n)
        else:  # a resume's checkpoint holds the largest N: refuse a bad N, reduce none
            check_sample_sizes(analysis, found.n)

    def record(self) -> _OverflowRecord:
        floors = None if self.floors is None else self.floors.floors()
        return _OverflowRecord(floors, self.largest.sizes() if self.summarise else None)


class _ColumnFiles:
    """The decoded Overflow's columns, appended a window at a time to files in
    ``directory`` and mapped back read-only once written: a column of 2.7 billion
    associations is a file, which the Dense pass's fit never holds."""

    def __init__(self, directory: Path, *, carries_n: bool, n_rows: int,
                 create: bool = True) -> None:
        self.directory = directory
        self.dtypes: dict[str, type] = {
            "variant_index": np.int32, "z": np.float32, "se": np.float32, "eaf": np.float32,
            **({"n": np.float64} if carries_n else {}),
        }
        self.n_rows = n_rows
        if not create:
            return
        directory.mkdir()
        for name, dtype in self.dtypes.items():
            with open(directory / f"{name}.bin", "xb") as handle:
                handle.truncate(n_rows * np.dtype(dtype).itemsize)

    @classmethod
    def opened(cls, directory: Path, *, carries_n: bool) -> _ColumnFiles:
        """The files a parent made, for a worker to write its rows of."""
        n_rows = (directory / "z.bin").stat().st_size // np.dtype(np.float32).itemsize
        return cls(directory, carries_n=carries_n, n_rows=n_rows, create=False)

    def write(self, start: int, variant_index: np.ndarray, z: np.ndarray, se: np.ndarray,
              eaf: np.ndarray, n: np.ndarray | None) -> None:
        """A window's rows, from ``start``: each band writes its own rows, so the files are
        written in any order, by any number of workers."""
        values = {"variant_index": variant_index, "z": z, "se": se, "eaf": eaf, "n": n}
        if ("n" in self.dtypes) != (n is not None):
            raise HybridCompletionError("a window of the Overflow read without its n")
        if start + len(variant_index) > self.n_rows:
            raise HybridCompletionError(
                f"a window of the Overflow at {start:,} runs past its {self.n_rows:,} rows")
        for name, dtype in self.dtypes.items():
            column: np.ndarray = np.asarray(values[name], dtype=dtype)
            if len(column) != len(variant_index):
                raise HybridCompletionError(f"a window of the Overflow's {name} of another length")
            with open(self.directory / f"{name}.bin", "r+b") as handle:
                handle.seek(start * column.itemsize)
                column.tofile(handle)

    def columns(self) -> tuple[Column, Column, Column, Column, Column | None]:
        """The columns written, each read back a window at a time (`FileColumn`): none held
        mapped, so none of their pages stays resident through the fit (#593 review)."""
        arrays = {name: FileColumn(self.directory / f"{name}.bin", dtype, self.n_rows)
                  for name, dtype in self.dtypes.items()}
        return (arrays["variant_index"], arrays["z"], arrays["se"], arrays["eaf"],
                arrays.get("n"))


def _require_n_cells(src: Path, total: int) -> None:
    """Refuse an `n` plane of other than one cell an association, as the Overflow's offsets
    count them, before a window is read."""
    cells = int(sequence_arrays(src)["n"].shape[0])
    if cells != total:
        raise ValueError(
            f"{src}: data.zarr/ragged/n has {cells} cells but offsets imply {total}"
        )


def _exact_plane(src: Path, total: int) -> Any | None:
    """The source Overflow's exact SEs (`ragged/se_exact`), which an Increment of a
    release whose `se` is `int8_residual` carries (ADR 0112 §3, #522), unread; None for
    every other source. Refused where it is not one SE an association."""
    group = release_arrays(src)["ragged"]
    if SE_EXACT not in group:
        return None
    plane = group[SE_EXACT]
    if tuple(plane.shape) != (total,):
        raise HybridCompletionError(
            f"{src}: ragged/{SE_EXACT} does not hold an SE exactly where ragged/se does")
    return plane


def _exact_window(src: Path, plane: Any, rows: slice, se: np.ndarray) -> np.ndarray:
    """A window's exact SEs, in place of the decoded `float16` ones, refused where they
    disagree with the plane on which cells hold an SE."""
    exact = np.asarray(plane[rows], dtype=np.float32)
    if exact.shape != se.shape or not np.array_equal(np.isnan(exact), np.isnan(se)):
        raise HybridCompletionError(
            f"{src}: ragged/{SE_EXACT} does not hold an SE exactly where ragged/se does")
    return exact


def _read_source_overflow(
    src: Path, *, cpras: bool, summarise: bool, scratch: Path, n_workers: int = 1,
) -> _SourceOverflow:
    """Read the observed source's Ragged Overflow Component and shared axis
    once: the crossovers and the overflow rebuild share these arrays, files in ``scratch``,
    and the Dense pass the summaries a 0.4.0 completion (``summarise``) takes in the same
    decode."""
    columns = _read_overflow_columns(
        src, summarise=summarise, scratch=scratch, n_workers=n_workers)
    used = columns.used
    vi_to_key: dict[int, str] = {}
    source_keys: dict[str, str | None] = {}
    rsids: dict[str, str] = {}
    with closing(open_store(src).variant_axis(aliases=False)) as axis:
        for row in source_records(axis, cpra=cpras):
            if row.variant_index < len(used) and used[row.variant_index]:
                vi_to_key[row.variant_index] = row.key
            source_keys[row.key] = row.source_key
            if row.rsid:
                rsids[row.key] = row.rsid
    return _SourceOverflow(
        offsets=columns.offsets,
        variant_index=columns.variant_index,
        z=columns.z,
        se=columns.se,
        eaf=columns.eaf,
        n_analyses=len(columns.offsets) - 1,
        vi_to_key=vi_to_key,
        source_key_by_key=source_keys,
        rsid_by_alid=rsids,
        n=columns.n,
        record=columns.record,
    )


@dataclass(frozen=True)
class _Selection:
    """What `_Crossovers.place` selected: each Overflow variant's completed row, which says
    whether an association crossed (``variants``, one a variant: no mask one an association
    is kept), how many did (``n_crossing``), per Analysis the crossovers `_stored_crossovers`
    leaves out (``left_out``), and the cells the Dense pass writes (``cells``: each one's
    completed row and its position in the Overflow, in files)."""

    variants: _VariantRows
    n_crossing: int
    left_out: np.ndarray
    cells: CrossoverCells


#: How many Overflow associations `_Crossovers.place` looks up at once: its temporaries
#: are this many, never one per association of the whole Overflow.
_PLACEMENT_CHUNK = 1 << 20


@dataclass
class _Crossovers:
    """The source Overflow's panel crossovers (issue #99), which the Dense pass places on
    its completed axis once it has built it and writes in its band write (#593): the
    selection, and the refusal of an N with nowhere to go, are made once, here, before any
    block runs. What was selected is kept for the phases after the pass (`selected`): the
    placed cells, in files under ``scratch``, whose observations stay in the Overflow's own
    until a band writes them, and a completed row for each Overflow variant."""

    overflow: _SourceOverflow
    #: The source Dense Component's plan, whose `n` grid column map the completed one keeps.
    dense_encoding: StoreEncoding
    #: Where the placed cells are written (`CrossoverSpill`).
    scratch: Path
    selection: _Selection | None = None

    @classmethod
    def of(cls, overflow: _SourceOverflow, src: Path, scratch: Path) -> _Crossovers:
        return cls(overflow, open_store(dense_component_path(src)).manifest.encoding, scratch)

    def place(self, row_of: Mapping[str, int]) -> CrossoverCells:
        """The crossovers on the completed axis whose row each key names (``row_of``):
        every Overflow association whose variant it holds, less those `_stored_crossovers`
        leaves out, each with its N's grid column and its position in the Overflow. Looked
        up a variant at a time and an `_PLACEMENT_CHUNK` of associations at a time, and
        written to files as they are found: nothing here is one an association or one a
        crossover."""
        overflow = self.overflow
        variants = _VariantRows.of(overflow.vi_to_key, row_of)
        observations = Observations(overflow.z, overflow.se, overflow.eaf, overflow.n)
        spill = CrossoverSpill(self.scratch / "crossovers", observations)
        left_out = np.zeros(overflow.n_analyses, dtype=np.int64)
        n_crossing = 0
        total = len(overflow.variant_index)
        for start in range(0, total if variants.any_crossing else 0, _PLACEMENT_CHUNK):
            chunk = overflow.variant_index[start:start + _PLACEMENT_CHUNK]
            # Each crossover's Analysis, from the offsets: an empty Analysis repeats one.
            at = start + np.flatnonzero(variants.crossing(chunk))
            n_crossing += len(at)
            analyses = np.searchsorted(overflow.offsets[1:], at, side="right").astype(np.int64)
            kept, out = _stored_crossovers(overflow, at, analyses)
            left_out += out
            at, analyses = at[kept], analyses[kept]
            n = np.full(len(at), np.nan) if overflow.n is None else overflow.n[at]
            spill.add(variants.rows(overflow.variant_index[at]), analyses,
                      _crossover_sample_sizes(self.dense_encoding, analyses, n), at)
        cells = spill.cells()
        self.selection = _Selection(variants, n_crossing, left_out, cells)
        return cells

    def selected(self) -> _Selection:
        if self.selection is None:
            raise HybridCompletionError("the Dense pass never placed the Overflow's crossovers")
        return self.selection


#: What `_VariantRows.table` holds for a source variant no Overflow association uses.
_UNUSED = -2


@dataclass(frozen=True)
class _VariantRows:
    """Each Overflow variant's row on another axis (``table``, by its source shared-axis
    index: -1 where that axis does not hold it, `_UNUSED` for a variant no Overflow
    association uses): the completed Dense row, or the completed shared index. Built a
    variant at a time, once (`of`); asked an association at a time by indexing, never a
    Python lookup one an association (#599): OGS-00011 asks 1.85 billion crossovers and
    881 million associations."""

    table: np.ndarray

    @property
    def any_crossing(self) -> bool:
        """Whether the completed axis holds any Overflow variant: with none, no association
        crosses, and placement reads nothing one an association."""
        return bool((self.table >= 0).any())

    @classmethod
    def of(cls, vi_to_key: Mapping[int, str], row_of: Mapping[str, int]) -> _VariantRows:
        variants = np.fromiter(vi_to_key, dtype=np.int64, count=len(vi_to_key))
        rows = np.fromiter((row_of.get(key, -1) for key in vi_to_key.values()),
                           dtype=np.int64, count=len(variants))
        table = np.full(int(variants.max()) + 1 if len(variants) else 0, _UNUSED, np.int64)
        table[variants] = rows
        return cls(table)

    def _lookup(self, variant_index: np.ndarray) -> np.ndarray:
        """Each of ``variant_index``'s row; refused for one the source's shared axis does
        not name, whose association has no variant to place."""
        vi = np.asarray(variant_index, dtype=np.int64)
        inside = (vi >= 0) & (vi < len(self.table))
        rows = np.full(len(vi), _UNUSED, dtype=np.int64)
        rows[inside] = self.table[vi[inside]]
        if (rows == _UNUSED).any():
            v = int(vi[np.flatnonzero(rows == _UNUSED)[0]])
            raise HybridCompletionError(
                f"an Overflow association's variant_index {v} is not on the source's shared axis"
            )
        return rows

    def crossing(self, variant_index: np.ndarray) -> np.ndarray:
        """Whether the completed axis holds each association's variant."""
        out = np.empty(len(variant_index), dtype=bool)
        for start in range(0, len(variant_index), _PLACEMENT_CHUNK):
            chunk = variant_index[start:start + _PLACEMENT_CHUNK]
            out[start:start + len(chunk)] = self._lookup(chunk) >= 0
        return out

    def rows(self, variant_index: np.ndarray) -> np.ndarray:
        """The rows of ``variant_index`` (-1 for one the other axis does not hold)."""
        return self._lookup(variant_index)


def _remap_shared_axis(dense: _CompletedDense, crossovers: _Crossovers, src: Path) -> _SharedAxis:
    """Bring the Dense Component's records to the crossovers its band write wrote, and
    rebuild the shared union axis (issue #99): an off-panel variant that became on-panel
    after completion holds its real observed value in the Dense Component (marked
    ``imputed=0``) and is excluded from the rebuilt overflow. The pass wrote every crossover
    it was given, each once, on the row the completed axis names (`_require_written`)."""
    selection = crossovers.selected()
    overwritten = _require_written(dense, selection, crossovers.overflow)
    n_reclaimed_imputed = _publish_crossover_records(dense, src, overwritten, selection.left_out)
    n_imputed = dense.n_imputed - n_reclaimed_imputed
    if selection.n_crossing:
        log.info(
            "%d off-panel association(s) crossed onto the newly-extended dense "
            "panel; written as real observations (%d had been imputed there, "
            "now corrected to the real value)",
            selection.n_crossing,
            n_reclaimed_imputed,
        )

    # Every Overflow association's variant: `vi_to_key` holds exactly the ones they use.
    union = sorted_alids(set(dense.alids) | set(crossovers.overflow.vi_to_key.values()))
    index = {alid: i for i, alid in enumerate(union)}
    return _SharedAxis(
        alids=union,
        index=index,
        dense_alids=dense.alids,
        crossing=selection.variants,
        shared=_VariantRows.of(crossovers.overflow.vi_to_key, index),
        n_shared=len(union),
        n_panel=len(dense.alids),
        n_off_panel=len(union) - len(dense.alids),
        n_imputed=n_imputed,
    )


def _require_written(
    dense: _CompletedDense, selection: _Selection, overflow: _SourceOverflow,
) -> Overwritten | None:
    """What the crossovers replaced, None for none; refused unless the pass wrote exactly
    the crossovers selected, at the rows its published axis gives their variants: one
    written twice, missed, or at another row is a wrong answer no count would show."""
    cells = selection.cells
    written = 0 if dense.overwritten is None else dense.overwritten.n_cells
    if written != len(cells):
        raise HybridCompletionError(
            f"the Dense pass wrote {written:,} crossover(s) of the {len(cells):,} selected"
        )
    # The published axis's rows, looked up again from its own keys, not the placement's.
    rows = _VariantRows.of(overflow.vi_to_key, dense.alid_to_row) if len(cells) else None
    for part in cells.chunks():
        assert rows is not None
        published = rows.rows(overflow.variant_index[cells.positions[part]])
        if not np.array_equal(published, cells.rows[part]):
            raise HybridCompletionError(
                "the completed Dense axis places a crossover at another row than its band "
                "write did"
            )
    return dense.overwritten if written else None


def _stored_crossovers(
    overflow: _SourceOverflow, at: np.ndarray, analyses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Which of the crossovers at Overflow positions ``at`` (of Analyses ``analyses``) the
    Dense pass writes, and per Analysis those it leaves out.

    A crossover is judged as any association is (`storable`): one whose SE is
    above `float16`'s range -- only a source before format 0.2.3 holds one -- is
    not an association a Store holds (issue #338). It is not written, so it
    replaces nothing: the Dense cell keeps what Dense completion put there,
    imputed or missing, as it would had the source never held the row. It is
    not in the rebuilt Overflow either, being a crossover, and it is counted.
    """
    n_analyses = overflow.n_analyses
    if not len(at):
        return np.zeros(0, dtype=bool), np.zeros(n_analyses, dtype=np.int64)
    kept = storable(
        CellValues(overflow.z[at], overflow.se[at], overflow.eaf[at]),
        analyses,
        n_analyses,
        where="complete-hybrid, the crossovers",
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    return kept.stored, kept.se_out_of_range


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


def _publish_crossover_records(
    dense: _CompletedDense, src: Path, overwritten: Overwritten | None, left_out: np.ndarray,
) -> int:
    """Bring the Dense Component's records to the cells the crossovers left, writing
    `analyses.tsv` once and the manifest once; return how many overwritten cells
    were imputed.

    A real Overflow observation replaces a completion attempt, and the Dense phase did
    not see the Overflow, so its records still count the imputed and missing cells the
    crossovers overwrote. Each is taken off once, from `Overwritten`, which the band
    write read from its own codes before it wrote the crossovers (#593): `analyses.tsv`'s
    imputed total, with `eaf_scope` derived again from what remains, and the manifest's
    `n_imputed` and `n_missing_imputation_failed` (spec §9). The `completion_quality`
    rows are left as completion wrote them: they are each block's attempts, and an
    overwritten cell is one of them (#362; spec §12). The `se_exceptions` record is the
    Dense pass's less the cells overwritten, plus the crossovers' own (#390). The crossovers
    `_stored_crossovers` left out are counted in the component's own count and its
    completion's `observed` part: each would have been a cell of it (#338, ADR 0068)."""
    if overwritten is None and not left_out.any():
        return 0
    store = open_store(dense.dir)
    analyses = _read_analyses(dense.dir)
    completion = dict(store.manifest.provenance["completion"])
    if overwritten is not None:
        analyses = _unskipped(_reclaimed(analyses, dense, src, overwritten.imputed), overwritten)
        completion |= _less_overwritten(completion, overwritten, floored=dense.skips is not None)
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
    completion: Mapping[str, Any], overwritten: Overwritten, *, floored: bool,
) -> dict[str, Any]:
    """The completion record's totals less the cells the crossovers overwrote, and its
    `se_exceptions` less theirs plus the crossovers' own, for a residual SE (#362, #390)."""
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
    if overwritten.se is not None and overwritten.written_se is not None:
        record = corrected_se_exception_record(
            completion["se_exceptions"], overwritten.se, overwritten.written_se
        )
        report_se_exceptions(record, where="complete-hybrid")
        corrected["se_exceptions"] = record
    return corrected


def _unskipped(analyses: list[Analysis], overwritten: Overwritten) -> list[Analysis]:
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
    *,
    scratch: Path,
    n_workers: int,
) -> _OverflowWrite:
    """Write the shared variant table and dense_to_shared map on the
    completed axis, then rebuild the overflow CSR on its remapped shared
    indices minus the folded crossovers: held in files under ``scratch``, never in
    memory, and written a region of whole shards at a time across ``n_workers``
    (`_SpilledWriter`, `RaggedCSRWriter.flush_regions`, #599). Returns the overflow association
    count, and per Analysis the rows the rebuild left out for an SE above
    `float16`'s range -- only a source before format 0.2.3 holds one (#338).

    Completion writes into the source's arrays in the source's encoding --
    never re-encoding data an operator asked only to complete (ADR 0038 §4).
    The completed Dense Component's analyses.tsv already carries
    completed_against; writing it back at the shared root is the one place
    Analysis metadata is written, not a second provenance carry.
    """
    dbsnp_provenance = _write_shared_tables(
        staged, src, src_manifest, axis, overflow, naming, collision_record
    )
    csr = _remapped_overflow(overflow, axis, scratch, n_workers)
    # The Ragged Overflow's per-variant baselines travel with its values
    # across the shared-axis remap (ADR 0037 §2): recomputing them from the
    # decoded frequencies would re-quantise every cell against a moved baseline.
    overflow_baseline = _remapped_overflow_baseline(
        src, overflow.vi_to_key, axis.index, axis.n_shared
    )
    with csr.mapped():
        csr.flush_regions(
            staged.path,
            src_manifest.encoding,
            eaf_baseline=overflow_baseline,
            se_coefficients=_shared_se_coefficients(dense.dir, src_manifest.encoding),
            exact_se=SE_EXACT in release_arrays(src)["ragged"],
            n_workers=n_workers,
        )
    build_variant_index(staged.path, n_axis=axis.n_shared, n_workers=n_workers)
    return _OverflowWrite(csr.n_associations, csr.se_out_of_range, dbsnp_provenance)


def _remapped_overflow(
    overflow: _SourceOverflow, axis: _SharedAxis, scratch: Path, n_workers: int
) -> _SpilledWriter:
    """The Overflow remapped onto the shared axis, held in files under ``scratch``: runs of
    Analyses remapped and spilled across the workers, each to files of its own, which the
    writer adopts in Analysis order (#599 review).

    Every Overflow cell is an observation decoded from the source, so it keeps the value it
    decodes to (#390): re-coded against the shared model, it is an exact exception where
    no code reaches it."""
    csr = _SpilledWriter(axis.n_shared, scratch / "rebuilt")
    runs = analysis_runs(overflow.offsets, _REMAP_RUN_ASSOCIATIONS)
    parts = scratch / "rebuilt-parts"
    parts.mkdir()
    for part in banded_pass(
        _RemapRun(overflow, axis, parts), runs, n_workers, what="the Overflow's remap",
        band_bytes=_REMAP_BYTES_A_CELL * _REMAP_RUN_ASSOCIATIONS + 64 * 1024**2,
        result_bytes=64 * 1024 + 64 * overflow.n_analyses,
    ):
        csr.adopt(part)
    return csr


def _write_shared_tables(
    staged: StagedRelease,
    src: Path,
    src_manifest: StoreManifest,
    axis: _SharedAxis,
    overflow: _SourceOverflow,
    naming: BuildDbsnp | None,
    collision_record: CollisionRecord | None,
) -> dict[str, Any] | None:
    """The shared variant table, the carried collision record and the dense_to_shared
    map on the completed axis; returns the table's dbSNP provenance."""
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
    return dbsnp_provenance


#: Where one Analysis's column was spilled: its file, byte offset, values and dtype.
_Spill = tuple[Path, int, int, np.dtype[Any]]


@dataclass(frozen=True)
class _SpilledPart:
    """What a worker's `_SpilledWriter` spilled of a run of Analyses (`part`), for the
    parent's writer to take on as its own (`adopt`): each Analysis's column spills, and the
    counts `RaggedCSRWriter.add_analysis` keeps of it."""

    spilled: dict[str, list[_Spill | None]]
    stored: list[int]
    se_out_of_range: list[int]
    imputed_out_of_range: list[int]


class _SpilledWriter(RaggedCSRWriter):
    """The Overflow rebuild's writer (a Hybrid completion's: every cell carried), each
    Analysis's held columns appended to files in ``directory`` as it is added, and read
    back mapped (`mapped`) for the flush: OGS-00011's 881 million associations are some
    21 GB held, never in memory at once (#599). The columns are what the writer would
    hold, byte for byte, so the flush writes what it would from memory. A run of Analyses
    spilled by a worker's writer of its own is taken on whole (`part`, `adopt`), its
    files read where that writer wrote them (#599 review)."""

    _COLUMNS = ("_variant_indices", "_zscores", "_ses", "_eafs", "_ns")

    def __init__(self, n_variants: int, directory: Path) -> None:
        super().__init__(n_variants, carried=True)
        directory.mkdir()
        self._directory = directory
        self._spilled: dict[str, list[_Spill | None]] = {name: [] for name in self._COLUMNS}
        self._bytes = dict.fromkeys(self._COLUMNS, 0)

    def add_analysis(self, *args: Any, **kwargs: Any) -> None:
        """`RaggedCSRWriter.add_analysis`, which holds one entry of every column per
        Analysis, each then moved to its file."""
        super().add_analysis(*args, **kwargs)
        for name in self._COLUMNS:
            held: list[Any] = getattr(self, name)
            column = held[-1]
            held[-1] = None
            if column is None:
                self._spilled[name].append(None)
                continue
            column = np.ascontiguousarray(column)
            path = self._directory / f"{name}.bin"
            with open(path, "ab") as handle:
                column.tofile(handle)
            self._spilled[name].append((path, self._bytes[name], len(column), column.dtype))
            self._bytes[name] += column.nbytes

    def part(self) -> _SpilledPart:
        """What this writer spilled, for another's `adopt`."""
        counts = np.diff(np.asarray(self._offsets, dtype=np.int64))
        return _SpilledPart({name: list(spills) for name, spills in self._spilled.items()},
                            [int(c) for c in counts], list(self._se_out_of_range),
                            list(self._imputed_out_of_range))

    def adopt(self, part: _SpilledPart) -> None:
        """Take on a worker's spilled Analyses after this writer's own, in order, as though
        each had been added here: the Overflow is observed, so none holds a mask."""
        n = len(part.stored)
        if any(len(spills) != n for spills in part.spilled.values()) or len(
                part.se_out_of_range) != n or len(part.imputed_out_of_range) != n:
            raise HybridCompletionError("a spilled part of the Overflow counts its Analyses "
                                        "otherwise in one column than another")
        for name in self._COLUMNS:
            self._spilled[name].extend(part.spilled[name])
            getattr(self, name).extend([None] * n)
        self._imputed.extend([None] * n)
        self._r2_codes.extend([None] * n)
        self._se_out_of_range.extend(part.se_out_of_range)
        self._imputed_out_of_range.extend(part.imputed_out_of_range)
        for stored in part.stored:
            self._offsets.append(self._offsets[-1] + stored)
        self._derived_baseline = None

    def _mapped_column(self, name: str, maps: list[np.memmap]) -> list[np.ndarray | None]:
        """Each Analysis's ``name`` column, a view of its file mapped read-only (in
        ``maps``, a map a file); None where the Analysis held none."""
        whole: dict[Path, np.memmap] = {}
        columns: list[np.ndarray | None] = []
        for at in self._spilled[name]:
            if at is None:
                columns.append(None)
                continue
            path, offset, count, dtype = at
            if count == 0:
                columns.append(np.empty(0, dtype=dtype))
                continue
            if path not in whole:
                whole[path] = np.memmap(path, dtype=np.uint8, mode="r")
                maps.append(whole[path])
            columns.append(whole[path][offset:offset + count * dtype.itemsize].view(dtype))
        return columns
    @contextmanager
    def mapped(self) -> Iterator[None]:
        """Inside, every held column is its file's, mapped read-only; after, none is held
        or open, so the scratch can be removed."""
        maps: list[np.memmap] = []
        try:
            for name in self._COLUMNS:
                setattr(self, name, self._mapped_column(name, maps))
            yield
        finally:
            # The last references to the maps: dropping them unmaps the files.
            for name in self._COLUMNS:
                setattr(self, name, [])
            maps.clear()


#: The associations a run of the Overflow's remap holds, about: whole Analyses, so a run
#: of one Analysis larger than this holds that Analysis.
_REMAP_RUN_ASSOCIATIONS = 20_000_000
#: What the remap holds a cell of its largest Analysis: the columns read (25 bytes), the
#: remap's keep mask, new indices and order, and `storable`'s judgement and copies.
_REMAP_BYTES_A_CELL = 96


class _RemapRun:
    """A run of the Overflow's Analyses remapped onto the shared axis and spilled by a
    `_SpilledWriter` of the run's own (`_SpilledPart`): what each held, written in the files
    a forked worker reads its columns from (`FileColumn`)."""

    def __init__(self, overflow: _SourceOverflow, axis: _SharedAxis, directory: Path) -> None:
        self.overflow, self.axis, self.directory = overflow, axis, directory

    def band(self, a0: int, a1: int) -> _SpilledPart:
        writer = _SpilledWriter(self.axis.n_shared, self.directory / f"{a0:07d}")
        for ai in range(a0, a1):
            new_vi, z, se, eaf, n = _remapped_analysis_arrays(ai, self.overflow, self.axis)
            writer.add_analysis(
                new_vi, z, se, eaf=eaf, n=n, where=f"complete-hybrid, the Overflow {ai}",
                phenotype_sd=PhenotypeSd.APPLIED,
            )
        return writer.part()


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
    variant_index = np.asarray(overflow.variant_index[s:e])
    keep = ~axis.crossing.crossing(variant_index)
    if not keep.any():
        return empty
    new_vi = axis.shared.rows(variant_index[keep]).astype(np.int32)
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
    remove: Callable[[Path], None] = Path.unlink,
    *,
    n_workers: int = 1,
) -> None:
    """Write the reference-completed Hybrid manifest, the overflow top-hit
    index (its scan across ``n_workers``), and the shared analyses.tsv rollup over both
    components. The Dense copies are
    taken away by ``remove`` (set aside under a finalisation record, #594)."""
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

    build_ragged_top_hit_indexes(
        staged.path, encoding=src_manifest.encoding, n_workers=n_workers)
    # Dense Component counts already live on `analyses` (read back from
    # complete_dense_store's already-completed output); add the Ragged
    # Overflow Component's counts on top -- the two partition an Analysis's
    # associations disjointly (ADR 0032).
    write_analyses_tsv(staged.path, top_hits.add_hit_counts(staged.path, analyses))
    # The completed Dense Component names its rows through the map alone (#472). The
    # root manifest was written above, so from here `shared_axis_root` reads the
    # component as one that shares the axis: the copies go next, and nothing between
    # opens it (the order `shared_axis_root` names).
    _drop_dense_copies(staged.path, axis, manifest.format_version, remove)

    log.info(
        "Hybrid completion complete: %d shared variants (%d panel + %d off-panel), "
        "%d imputed dense cells, %d overflow associations (observed-only)",
        axis.n_shared,
        axis.n_panel,
        axis.n_off_panel,
        axis.n_imputed,
        written.n_associations,
    )


def _drop_dense_copies(
    staged_path: Path, axis: _SharedAxis, version: str,
    remove: Callable[[Path], None] = Path.unlink,
) -> None:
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
        remove(dense_dir / name)
    if carries_cpra(version):
        # Before embedding, the strict reader can open the temporary Dense
        # Store on its own. Only the shared Variant Axis owns dbSNP in the result.
        manifest = StoreManifest.load(dense_dir)
        provenance = dict(manifest.provenance)
        del provenance["dbsnp"]
        StagedRelease(dense_dir).write_manifest(replace(manifest, provenance=provenance))


def _crossover_sample_sizes(
    dense_encoding: StoreEncoding, cols: np.ndarray, n: np.ndarray,
) -> np.ndarray:
    """Each crossover's column of the `n` grid its stored N goes to, -1 where it holds none.
    An Analysis without a column keeps no N, so its Overflow rows hold none either; one that
    does is refused, by Analysis, whether the Dense Component has a narrow grid or none:
    dropping it would lose the N the source kept. Judged before the Dense pass runs a block,
    so the refusal precedes any write."""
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
    return np.where(held, at, -1).astype(np.int64)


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
