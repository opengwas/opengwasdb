"""Calibration of variable-N Reference Completion with held-out observed associations
(opengwas/opengwasdb#595; protocol `notes/595-protocol.md` of the #579 orchestration).

For each selected Analysis and LD block of an Observed-Only release, a fifth of the
observed rows is hidden (`_variable_n_holdout.holdout`). The production completion
(`completion.block.run_block`) then imputes them through the pinned production Dense reader,
with the rows masked (`masking_reader`). This runs under the old reference-N rule
(`sample_size`) and the corrected one (the largest N stored over both components), on the
same holdouts. The fills are compared with the hidden truths (`_variable_n_holdout`'s
measures).

Nothing here changes the approved model: the fit, gate, score basis, floor, cap and tags are
production's. The default tolerances are the owner-approved ones (17 Dec 2026). The verdict is
offered for the owner to agree.

Evaluation of real Stores is gated (`evaluate`, `_variable_n_plan.load_plan` and
`verify_store`). The plan, drawn under `PROTOCOL_595`, is read once under its sha256 and
must be complete, approved and the protocol's, at the running committed engine revision;
each release, drawn again, must give the plan's content digests and selection. Until the owner
approves the inputs (protocol §11), the harness is exercised only on synthetic fixtures
(`tests/test_completion_calibration.py`), under a synthetic protocol passed to `main`.
"""

from __future__ import annotations

import argparse
import errno
import functools
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
from numpy.lib.recfunctions import repack_fields
from ogquery.associations.dense_n import DenseNGrid
from ogquery.associations.record import InvalidAssociations, State
from ogquery.associations.record import classify as classify_associations
from ogquery.encoding.codec import (
    EAF_BASELINE,
    EAF_REFERENCE,
    SE_COEFFICIENTS,
    EafExceptionTable,
    SeExceptionTable,
    SparseExactTable,
    StoreDecoder,
    positions_flat,
)
from ogquery.encoding.planes import DenseZPlane, RaggedEafPlane

from benchmarks._artifact import package_fingerprint
from benchmarks._calibration_shared import BINS, band_r2, git_rev, squared_correlation
from benchmarks._variable_n_holdout import (
    BATCHES_PER_WORKER,
    MIN_REGRESSION_TARGETS,
    OUTCOMES,
    SCHEMES,
    ClusterIndex,
    HeldOut,
    Tolerances,
    band_calibration,
    beta_by_maf,
    beta_summary,
    classify,
    cluster_interval,
    cluster_intervals,
    complete,
    effective_n_ratio,
    gate_evidence,
    holdout,
    holdout_rng,
    imputed_z_tilde,
    interval_coverage,
    masking_reader,
    se_ratio,
    signal_counts,
    strict_json,
    t6_evidence,
    true_z_tilde,
    uncertain,
    verdict,
    weighted_error,
    worst,
)
from benchmarks._variable_n_plan import (
    PROTOCOL_595,
    BlockInventory,
    Census,
    FrozenRegression,
    PlanRefused,
    Protocol,
    StoreProtocol,
    draw_selection,
    input_digests,
    load_plan,
    release_digest,
    require_coverage,
    require_redrawn,
)
from benchmarks._variable_n_supervise import RunLimit, run_supervised
from opengwasdb.admission.rules import minor_allele_frequencies, usable_frequencies
from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.completion import impute, ld_panel
from opengwasdb.completion.ancestry_filter import derive_impute_analysis_ids
from opengwasdb.completion.block import (
    REGION_CAP_BP,
    BlockReaderFactory,
    ObservedRead,
    ObservedReader,
    ScoringPlan,
    _capped_eigensystem,
    _complete_loaded_block,
    _Observed,
    _ReferenceScale,
    read_with_sample_sizes,
)
from opengwasdb.completion.checkpoint import BlockCompletionResult
from opengwasdb.completion.genome import CompletionGenome, completion_genome
from opengwasdb.completion.impute import impute_z_block, min_observed_points
from opengwasdb.completion.ld_panel import (
    BoundPanel,
    LDBlock,
    bound_cpra_panel,
    ceded_at_end,
    open_panel_indel_reference,
    panel_chromosomes,
    panel_tables,
)
from opengwasdb.completion.not_imputed import impute_set
from opengwasdb.completion.prepared_panel import cpra_blocks
from opengwasdb.completion.r2_score import sample_size_reference_n
from opengwasdb.encoding.r2_pred import R2_NONE, decode_r2
from opengwasdb.index.release_index import QUALITY_COUNTS, ReleaseIndex

# The pinned production Dense reader and row matching (protocol §3, decision D5): private
# to `layouts.dense.complete`, read here exactly as a completion reads them, and held to
# production by the parity test.
from opengwasdb.layouts.dense.complete import _match_source_rows
from opengwasdb.layouts.dense.complete import log as _dense_log
from opengwasdb.ld.format.cpra_panel import CpraPanelError
from opengwasdb.model.analyses import Analysis, read_analysis_records
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.model.ld_panel_files import (
    PanelInputChanged,
    PanelInputUnavailable,
    bound_panel_inputs,
)
from opengwasdb.store.grid_step import step_rows
from opengwasdb.store.largest_sample_size import LargestSampleSizes, larger_sample_sizes
from opengwasdb.store.observed_maf_floor import (
    FloorReader,
    ObservedMafFloors,
    below_floor,
    panel_maf,
    recorded_floors,
)
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.associations import Cells, CsrReader, DenseGridReader, Status
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MISSING
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import require_joinable
from opengwasdb.store_reader.hybrid import dense_component_path
from opengwasdb.store_reader.identity import chromosome_rank
from opengwasdb.store_reader.panel_axis import AnyVariantAxis
from opengwasdb.store_reader.stats import association_statistics
from opengwasdb.store_reader.stored import sequence_arrays

#: The two reference-N rules compared on identical holdouts: ``old``, every Analysis at its
#: ``sample_size``; ``corrected``, an Analysis that keeps per-variant N at its largest
#: stored N over both components (#587).
RULES = ("old", "corrected")
#: A pair (Analysis, block) with fewer eligible observed rows is not held out, and counted;
#: evaluation sets the protocol's (`Protocol.min_eligible`).
MIN_ELIGIBLE = PROTOCOL_595.min_eligible


@dataclass(frozen=True)
class StoreInput:
    """One Observed-Only release and the panel its production completion read."""

    label: str
    root: Path
    ld_dir: Path
    ancestry: str
    byte_genome: Path
    #: The Pan-UKB EUR cap (200); None for an uncapped panel (HGDP+1kGP).
    max_components: int | None
    min_cor: float = 0.7
    thresh: float = 0.9
    #: The Analyses production's completion leaves Observed-Only by name, with reasons
    #: (`not_imputed.impute_set`, `--not-imputed`); none named, the ancestry filter alone.
    not_imputed: Mapping[str, str] = field(default_factory=dict)
    #: Where the panel's verified digest is kept between commands (`VerifiedDigests`, #599):
    #: a command whose panel stands as it was hashed reads no file of it to hash it again.
    #: None hashes the panel whole, every time.
    panel_digests: Path | None = None


@dataclass
class BlockRun:
    """One block completed under one rule and scheme: production's result, the rows hidden
    and their truths, and the pairs not held out (analysis_index, eligible rows, reason):
    too few eligible rows, or too few tags left once masked (protocol §5)."""

    block: LDBlock
    rule: str
    scheme: str | None
    result: BlockCompletionResult
    held: list[HeldOut]
    ineligible: list[tuple[int, int, str]] = field(default_factory=list)
    #: Each completed Analysis's reference N and observed MAF floor under this rule.
    reference_n: dict[int, float] = field(default_factory=dict)
    floors: dict[int, float] = field(default_factory=dict)
    #: The Analyses whose fit returned none (`fits_returning_none`): no r, as production
    #: records a fit with an undefined r, but its own outcome (protocol §7).
    fit_none: set[int] = field(default_factory=set)
    #: Its hidden targets (`target_rows`), assembled in the worker that ran it where its
    #: fit asked for evidence (`Fit.block_set`).
    targets: np.ndarray | None = None


@contextmanager
def fits_returning_none(seen: Callable[[], None]) -> Iterator[None]:
    """Production's elastic net (`impute.elastic_net_impute`, which `impute_z_block` calls)
    watched while a block completes: ``seen`` is called each time it returns none. Its
    results pass through untouched; production records none and an undefined r alike."""
    real = impute.elastic_net_impute

    def watched(*args: Any, **kwargs: Any) -> np.ndarray | None:
        out = real(*args, **kwargs)
        if out is None:
            seen()
        return out

    impute.elastic_net_impute = watched
    try:
        yield
    finally:
        impute.elastic_net_impute = real


class Harness:
    """A release opened for holdouts: its Dense source, gated panel and genome, and each
    rule's scoring plan, built by the production owners."""

    def __init__(
        self, store: StoreInput, dense: Path, genome: CompletionGenome, bound: BoundPanel,
        analyses: list[Analysis], plans: dict[str, ScoringPlan], floors: ObservedMafFloors,
        floor_source: str, workers: int = 1, blocks: PanelBlocks | None = None,
    ) -> None:
        self.store, self.dense, self.genome, self.bound = store, dense, genome, bound
        self.blocks = blocks if blocks is not None else PanelBlocks(store, genome, bound)
        #: By block, each Analysis's peak |z| there where the plan's floors were derived,
        #: from the floors' own read of `z` (`release_values`): what `observed_peaks` gives.
        self.peak_table: dict[str, BlockPeaks] | None = None
        #: The blocks a plan fits (`_verified`), whose Z the redraw's peaks read is kept
        #: (`kept_z`, by block) and served to their fits (`_ServedZ`), never read again.
        self.keep_z: frozenset[str] = frozenset()
        self.kept_z: dict[str, _KeptZ] = {}
        #: Processes a pass over the release splits across (`plan --workers`).
        self.workers = workers
        #: Each Analysis's largest stored N over both components, by ``analysis_index``.
        self.largest: dict[int, float] = {}
        self.hybrid = dense != Path(store.root)
        self.analyses, self.plans, self.floors = analyses, plans, floors
        #: Where the floors came from (`_floors`): ``recorded`` or ``derived``.
        self.floor_source = floor_source
        self._index = {a.analysis_id: i for i, a in enumerate(analyses)}
        #: Pairs with fewer eligible rows are not held out (protocol §5); a plan may set it.
        self.min_eligible = MIN_ELIGIBLE
        self._fillable: dict[str, np.ndarray] = {}
        #: Blocks a later pass will fit again (`fit_all`'s ``keep``: E's blocks that are
        #: also S's), each kept as it was read, so that pass reads only what it lacks.
        self.retained: dict[str, _LoadedBlock] = {}

    def analysis_index(self, analysis_id: str) -> int:
        return self._index[analysis_id]

    def variant_level(self, ai: int) -> bool:
        return self.analyses[ai].sample_size_scope == "variant_level"

    def block_ids(self) -> list[str]:
        """Every block the gated panel declares, in chromosome order."""
        return self.blocks.block_ids()

    def _chromosome(self, chrom: str) -> tuple[dict[str, LDBlock], dict[str, frozenset[str]]]:
        return self.blocks.chromosome(chrom)

    def chromosome_block_ids(self, chrom: str) -> list[str]:
        """Every block of one chromosome, as production keys them."""
        return list(self._chromosome(chrom)[0])

    def fillable(self, block_id: str) -> np.ndarray:
        """The canonical identities (`fill_keys`' bytes) a block can fill for any Analysis:
        each row naming a variant, less those it cedes to the next block (`ceded_at_end`).
        A superset of what it fills: a floor, a gate or a region fills fewer."""
        if block_id not in self._fillable:
            blocks, ceded = self._chromosome(block_id.split("/", 1)[0])
            gone = ceded.get(block_id, frozenset())
            keys = [a for a in blocks[block_id].alids if a is not None and a not in gone]
            self._fillable[block_id] = (np.asarray(keys, dtype="S") if keys
                                        else np.empty(0, dtype="S1"))
        return self._fillable[block_id]

    def complete(
        self, analysis_ids: Sequence[str], block_ids: Sequence[str], rule: str,
        scheme: str | None, *, z_scale: float = 1.0,
    ) -> Iterator[BlockRun]:
        """Each block completed for ``analysis_ids`` under ``rule``, with ``scheme``'s
        holdout hidden (None: nothing hidden). ``z_scale`` multiplies every observed z, so
        z~ by the same factor with the weights unchanged: the gate's z-scale sensitivity
        (protocol §9), never an accuracy run."""
        if rule not in RULES:
            raise ValueError(f"reference-N rule {rule!r} is not one of {RULES}")
        selected = [self.analysis_index(a) for a in analysis_ids]
        plan = self.plans[rule]
        not_completed = [a for a, i in zip(analysis_ids, selected, strict=True)
                         if i not in plan.reference_n]
        if not_completed:
            raise ValueError(
                f"{self.store.label}: {not_completed} are not completed by production "
                "(ancestry filter): a holdout of them measures nothing production imputes"
            )
        yield from self.fit_all([Fit(tuple(analysis_ids), b, rule, scheme, z_scale)
                                 for b in block_ids])

    def fit_all(self, fits: Sequence[Fit], keep: Collection[str] = ()) -> list[BlockRun]:
        """Each of ``fits`` run, in their order, as `complete` runs one. A block named by
        several is read once for all of them (`_fit_block`): its eigensystem, and its
        observed rows of every Analysis they name and no other; and the blocks are split
        across the harness's workers (`ordered_map`'s forked pool). A block of ``keep`` is
        kept as read (`retained`); a block kept by an earlier pass is not read again, only
        its Analyses that pass did not read."""
        for fit in fits:
            if fit.rule not in RULES:
                raise ValueError(f"reference-N rule {fit.rule!r} is not one of {RULES}")
            plan = self.plans[fit.rule]
            not_completed = [a for a in fit.analysis_ids
                             if self.analysis_index(a) not in plan.reference_n]
            if not_completed:
                raise ValueError(
                    f"{self.store.label}: {not_completed} are not completed by production "
                    "(ancestry filter): a holdout of them measures nothing production imputes"
                )
        by_block: dict[str, list[int]] = {}
        for k, fit in enumerate(fits):
            by_block.setdefault(fit.block_id, []).append(k)
        # Prepared here once, across the workers, so no fit's worker prepares them again.
        self.blocks.prepare(by_block, self.workers)
        jobs = [(block_id, [fits[k] for k in ks], self.retained.pop(block_id, None),
                 block_id in keep) for block_id, ks in by_block.items()]
        runs: list[BlockRun | None] = [None] * len(fits)
        for (block_id, ks), (found, loaded) in zip(
                by_block.items(), ordered_map(_fit_block, jobs, self.workers, shared=self),
                strict=True):
            if loaded is not None:
                self.retained[block_id] = loaded
            for k, run in zip(ks, found, strict=True):
                runs[k] = run
        return [r for r in runs if r is not None]

    def position(self, block_id: str) -> tuple[int, int, int]:
        """A block's place in the genome: its chromosome's rank in the panel, its start and
        its end (the signal stratum's tie-break, protocol §5)."""
        chrom = block_id.split("/", 1)[0]
        block = self._chromosome(chrom)[0][block_id]
        ranks = {c: k for k, c in enumerate(panel_chromosomes(
            self.store.ld_dir, self.store.ancestry, self.bound.opened))}
        return ranks[chrom], int(block.start_bp), int(block.end_bp)

    def observed_peaks(
        self, analysis_ids: Sequence[str], block_ids: Sequence[str]
    ) -> dict[str, dict[str, float]]:
        """Each Analysis's largest observed |z| in each block, for the signal stratum
        (protocol §5), and no fit. Where the plan derived floors, from their own read of
        `z` (`peak_table`); otherwise the `z` plane alone, at the Analyses' columns and the
        blocks' rows grouped by source band (`read_peaks`), so a chunk blocks share is
        fetched once. Joined in block order, the one process's result."""
        index = {a: self.analysis_index(a) for a in analysis_ids}
        table = self.peak_table
        if table is not None and all(b in table for b in block_ids):
            found = {b: table[b].at(list(index.values())) for b in block_ids}
        else:
            found, kept = read_peaks(self, list(block_ids),
                                     np.asarray(list(index.values()), dtype=np.int64),
                                     self.keep_z)
            self.kept_z.update(kept)
        peaks: dict[str, dict[str, float]] = {a: {} for a in analysis_ids}
        for block_id in block_ids:
            for analysis_id, peak in zip(index, found[block_id].peaks(), strict=True):
                if peak is not None:
                    peaks[analysis_id][block_id] = peak
        return peaks

    def block_rows(self, block_ids: Sequence[str]) -> dict[str, np.ndarray]:
        """Each block's grid rows, matched as the completion's reader matches them."""
        return block_rows(self.blocks, self.dense, block_ids, self.workers)

    def _run(
        self, block: LDBlock, ceded: frozenset[str], selected: list[int], rule: str,
        scheme: str | None, z_scale: float, loaded: _LoadedBlock,
    ) -> BlockRun:
        scoring = self.plans[rule].block(block.block_id, selected)
        run = BlockRun(
            block, rule, scheme, BlockCompletionResult(block.block_id, []), [],
            reference_n={i: scoring.reference_n.of(i) for i in selected},
            floors={i: self.floors.of(i) for i in selected},
        )
        own_n = None if scheme is None else {ai: loaded.observed.own_n(ai) for ai in selected}
        eaf = block.eaf_for_a1()
        named = np.array([a is not None and a not in ceded for a in block.alids], dtype=bool)

        reading: list[int] = []

        def choose(blk: LDBlock, ai: int, read: ObservedRead) -> np.ndarray:
            # Production reads an Analysis, then fits it, before reading the next.
            reading[:] = [ai]
            if scheme is None:
                return np.empty(0, dtype=np.int64)
            ok = np.isfinite(read[0]) & np.isfinite(read[1]) & named & (eaf > 0) & (eaf < 1)
            has_n = None if own_n is None else own_n[ai]
            if has_n is not None:
                ok &= has_n
            eligible = np.flatnonzero(ok)
            if len(eligible) < self.min_eligible:
                run.ineligible.append((ai, len(eligible), "eligible rows"))
                return np.empty(0, dtype=np.int64)
            key = (self.store.label, self.analyses[ai].analysis_id, blk.block_id, scheme)
            held = holdout(eligible, scheme, holdout_rng(*key))
            if int(np.isfinite(read[0]).sum()) - len(held) < min_observed_points():
                run.ineligible.append((ai, len(eligible), "tags after masking"))
                return np.empty(0, dtype=np.int64)
            return held

        reader = _observed_reader(loaded.observed, block.block_id, scoring)
        if z_scale != 1.0:
            reader = _scaled(reader, z_scale)
        with fits_returning_none(lambda: run.fit_none.update(reading)):
            # `run_block` on the block's eigensystem, loaded once for every fit of it.
            result = _complete_loaded_block(
                block, *loaded.eigensystem, self.store.min_cor, REGION_CAP_BP,
                masking_reader(reader, choose, run.held), lambda _analysis: ceded, None,
                scoring, "positions",
            )
        rows = {q.analysis_index for q in result.quality_rows}
        if not rows:
            raise ValueError(
                f"LD block {block.block_id}: no completion row (an empty result); its pairs "
                "would drop out of every denominator"
            )
        missing = [self.analyses[ai].analysis_id for ai in selected if ai not in rows]
        if missing:
            raise ValueError(f"LD block {block.block_id}: no completion row for {missing}")
        if scheme is not None:
            reached = {h.analysis_index for h in run.held} | {i for i, *_ in run.ineligible}
            unread = [self.analyses[ai].analysis_id for ai in selected if ai not in reached]
            if unread:
                raise ValueError(f"LD block {block.block_id}: {unread} never reached the reader")
        run.result = result
        return run


class PanelBlocks:
    """The gated panel's blocks, each chromosome's loaded once a process (`chromosome`)."""

    def __init__(self, store: StoreInput, genome: CompletionGenome, bound: BoundPanel) -> None:
        self.store, self.genome, self.bound = store, genome, bound
        self._chromosomes: dict[str, tuple[dict[str, LDBlock], dict[str, frozenset[str]]]] = {}

    def block_ids(self) -> list[str]:
        """Every block the gated panel declares, in chromosome order."""
        ld, anc, opened = self.store.ld_dir, self.store.ancestry, self.bound.opened
        return [
            f"{chrom}/{table.stem}"
            for chrom in panel_chromosomes(ld, anc, opened)
            for table in panel_tables(ld, anc, chrom, opened)
        ]

    def chromosome(self, chrom: str) -> tuple[dict[str, LDBlock], dict[str, frozenset[str]]]:
        """A chromosome's blocks keyed as production keys them, and the variants each cedes
        to the next (`load`), prepared once a process."""
        if chrom not in self._chromosomes:
            self._chromosomes[chrom] = self.load(chrom)
        return self._chromosomes[chrom]

    def load(self, chrom: str) -> tuple[dict[str, LDBlock], dict[str, frozenset[str]]]:
        """A chromosome's blocks as `cpra_blocks` prepares them, and the variants each cedes
        to the next (`ceded_at_end`, over the whole chromosome as the planner does). On a
        CPRA-native panel each block's contract is checked here by its owner
        (`ld_panel._require_contract`), on the table this preparation parsed from the
        verified bytes: the gate's check, deferred to the process preparing it."""
        ld = Path(self.store.ld_dir)
        with open_panel_indel_reference(ld / self.store.ancestry) as indels:
            blocks = list(cpra_blocks(
                None, ld, self.store.ancestry, chrom, self.genome.handle,
                indel_reference=indels, panel=self.bound.opened,
            ))
        opened = self.bound.opened
        if opened.provenance is not None:
            for b in blocks:
                ld_panel._require_contract(opened.root, b.block_id, opened.provenance,
                                           list(b.snp_ids))
        return {b.block_id: b for b in blocks}, dict(ceded_at_end(blocks))

    def require_contracts(self) -> None:
        """Refuse a block the gated panel's manifest declares that no preparation checked
        (`load`): every block's contract is checked, as the gate checks them, before any
        block is read for the release."""
        opened = self.bound.opened
        if opened.provenance is None:
            return
        held = {b for blocks, _ in self._chromosomes.values() for b in blocks}
        missing = sorted(set(opened.provenance["blocks"]) - held)
        if missing:
            raise CpraPanelError(
                f"{opened.root}: block {missing[0]} is declared but was never prepared, so "
                f"its contract is unchecked ({len(missing)} block(s))")

    def prepare(self, block_ids: Iterable[str], workers: int) -> None:
        """The chromosomes of ``block_ids`` not yet prepared, prepared across ``workers``
        forked processes, a chromosome each (`_prepared_chromosome`), and kept here in the
        order the blocks name them: each chromosome's blocks and ceding are its own, so
        they are the one process's."""
        chroms = [c for c in dict.fromkeys(b.split("/", 1)[0] for b in block_ids)
                  if c not in self._chromosomes]
        for chrom, found in zip(chroms, ordered_map(_prepared_chromosome, chroms, workers,
                                                    shared=self), strict=True):
            self._chromosomes[chrom] = found

    def block(self, block_id: str) -> LDBlock:
        return self.chromosome(block_id.split("/", 1)[0])[0][block_id]


def _prepared_chromosome(
    blocks: PanelBlocks, chrom: str
) -> tuple[dict[str, LDBlock], dict[str, frozenset[str]]]:
    return blocks.load(chrom)


@dataclass(frozen=True)
class BlockPeaks:
    """A block's peak |z| per Analysis column: whether any of its rows holds a finite Z,
    and the largest |z| of them, NaN ignored (`np.fmax`)."""

    finite: np.ndarray
    largest: np.ndarray

    @classmethod
    def of(cls, z: np.ndarray, axis: int) -> BlockPeaks:
        """Over ``axis`` of a read of |z|: a block's rows, or its rows in one band."""
        return cls(np.isfinite(z).any(axis=axis), np.fmax.reduce(z, axis=axis))

    @classmethod
    def none(cls, width: int) -> BlockPeaks:
        return cls(np.zeros(width, dtype=bool), np.full(width, np.nan))

    def join(self, other: BlockPeaks) -> BlockPeaks:
        """The peaks over both reads' rows: a block's bands joined."""
        return BlockPeaks(self.finite | other.finite, np.fmax(self.largest, other.largest))

    def at(self, columns: Sequence[int]) -> BlockPeaks:
        return BlockPeaks(self.finite[columns], self.largest[columns])

    def peaks(self) -> list[float | None]:
        """Each column's peak, None where the block holds no finite Z of it: the largest
        |z| over the block's rows, as `np.nanmax` of them gives it."""
        return [float(v) if f else None for f, v in zip(self.finite, self.largest,
                                                         strict=True)]


def _joined(found: Iterable[Iterable[tuple[str, BlockPeaks]]]) -> dict[str, BlockPeaks]:
    """Each block's band peaks joined (`BlockPeaks.join`)."""
    out: dict[str, BlockPeaks] = {}
    for part in found:
        for block_id, peaks in part:
            out[block_id] = out[block_id].join(peaks) if block_id in out else peaks
    return out


@dataclass(frozen=True)
class Fit:
    """One completion a command asks of a block: its Analyses, rule, holdout scheme (None:
    nothing hidden) and z scale (`Harness.complete`)."""

    analysis_ids: tuple[str, ...]
    block_id: str
    rule: str
    scheme: str | None
    z_scale: float = 1.0
    #: Where set, the block set (R or S) its targets are evidence for, assembled in the
    #: fit's worker (`target_rows`) with each Analysis's class (``classes``, by index).
    block_set: str | None = None
    classes: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class _BlockObserved:
    """A block's observed Z and SE, rows by ``columns`` (each Analysis's place), and each of
    those Analyses' stored N where the source keeps it (None where it keeps no N): what
    production's reader reads of them (`_make_reader`), read once for every fit."""

    columns: dict[int, int]
    z: np.ndarray
    se: np.ndarray
    n: dict[int, np.ndarray] | None

    def with_columns(self, other: _BlockObserved) -> _BlockObserved:
        """These cells and ``other``'s, of Analyses these lack, read at the same rows."""
        width = self.z.shape[1]
        columns = {**self.columns, **{ai: width + j for ai, j in other.columns.items()}}
        n = (None if self.n is None and other.n is None
             else {**(self.n or {}), **(other.n or {})})
        return _BlockObserved(columns, np.hstack([self.z, other.z]),
                              np.hstack([self.se, other.se]), n)

    def own_n(self, ai: int) -> np.ndarray | None:
        """The rows holding ``ai``'s own stored N (None: no stored N to require): a target
        needs its own N (`_stored_n`)."""
        return None if self.n is None or ai not in self.n else np.isfinite(self.n[ai])


@dataclass(frozen=True)
class _KeptZ:
    """A block's decoded Z at its rows (sorted) and ``columns`` (sorted), rows by columns,
    as the redraw's peaks read it (`_band_peaks`): served to its fits (`_ServedZ`)."""

    rows: np.ndarray
    columns: np.ndarray
    z: np.ndarray


class _ServedZ(DenseZPlane):
    """The Z plane a fit's reader reads through: ``plane`` (its array and decoder), whose
    cross reads give the cells ``kept`` holds as kept and read only the rest, so the
    reader's own decode and judgement (`inspect`) run unchanged on Z read once."""

    def __init__(self, plane: DenseZPlane, kept: _KeptZ) -> None:
        super().__init__(plane.array, plane._codec, plane._group)
        self._plane, self._kept = plane, kept

    def block(
        self, row_indices: Sequence[int] | np.ndarray, col_indices: Sequence[int] | np.ndarray
    ) -> np.ndarray:
        kept = self._kept
        rows = np.asarray(row_indices, dtype=np.int64)
        cols = np.asarray(col_indices, dtype=np.int64)
        at = np.minimum(np.searchsorted(kept.rows, rows), len(kept.rows) - 1)
        held = np.isin(cols, kept.columns)
        if not len(kept.rows) or not np.array_equal(kept.rows[at], rows) or not held.any():
            return np.asarray(self._plane.block(row_indices, col_indices))
        out = np.empty((len(rows), len(cols)), dtype=kept.z.dtype)
        out[:, held] = kept.z[np.ix_(at, np.searchsorted(kept.columns, cols[held]))]
        if not held.all():
            out[:, ~held] = self._plane.block(rows.tolist(), cols[~held].tolist())
        return out


def _inspected(reader: DenseGridReader, cells: Cells, kept: _KeptZ | None) -> Any:
    """``reader``'s `inspect` of ``cells``, its Z served from ``kept`` where held."""
    if kept is None:
        return reader.inspect(cells, expect_spaces=reader.spaces)
    plane = reader._z
    reader._z = _ServedZ(plane, kept)
    try:
        return reader.inspect(cells, expect_spaces=reader.spaces)
    finally:
        reader._z = plane


@dataclass(frozen=True)
class _LoadedBlock:
    eigensystem: tuple[np.ndarray, np.ndarray]
    observed: _BlockObserved


#: Each worker's opened Dense source, by process and path (`_source`).
_SOURCES: dict[tuple[int, str], tuple[Any, DenseGridReader]] = {}


def _source(dense: Path) -> tuple[Any, DenseGridReader]:
    """The Dense source opened once a process, and its Association Reader."""
    key = (os.getpid(), str(dense))
    if key not in _SOURCES:
        store = open_store(dense)
        _SOURCES[key] = store, DenseGridReader.open(
            store.arrays(mode="r"), store.manifest.encoding, source=f"calibration {dense}")
    return _SOURCES[key]


def _read_observed(
    dense: Path, alids: list[str | None], analyses: list[int], kept: _KeptZ | None = None
) -> _BlockObserved:
    """``analyses``' observed Z and SE at a block's rows, read as production's reader reads
    every Analysis's (`_make_reader`: the rows `_match_source_rows` matches, the cells
    unjudged through `inspect`), its Z served from ``kept`` where the redraw kept it, and
    their stored N from the source's `n` grid as `_block_sample_sizes` reads it, at their
    columns alone."""
    store, reader = _source(dense)
    local, matched = _match_source_rows(store, alids)
    columns = np.asarray(analyses, dtype=np.int64)
    z = np.full((len(alids), len(columns)), np.nan, dtype=np.float64)
    se = np.full((len(alids), len(columns)), np.nan, dtype=np.float64)
    if local and len(columns):
        cells = _inspected(reader, Cells.cross(np.asarray(matched, dtype=np.int64), columns),
                           kept)
        # Cross reads come Analysis-major: each column's rows in turn.
        z[local, :] = np.asarray(cells.z).reshape(len(columns), len(matched)).T
        se[local, :] = np.asarray(cells.se).reshape(len(columns), len(matched)).T
    encoding = store.manifest.encoding
    n: dict[int, np.ndarray] | None = None
    if encoding.n_grid is not None:
        group = store.arrays(mode="r")
        grid = DenseNGrid(group, encoding.n_grid, int(group["z"].shape[0]),
                          source="the source")
        held = [int(ai) for ai in grid.analysis_index.tolist() if int(ai) in set(analyses)]
        sizes = np.full((len(alids), len(held)), np.nan, dtype=np.float64)
        if local and held:
            sizes[local, :] = grid.read(np.repeat(matched, len(held)),
                                        np.tile(held, len(matched))).reshape(len(matched),
                                                                             len(held))
        n = {ai: sizes[:, j] for j, ai in enumerate(held)}
    return _BlockObserved({int(ai): j for j, ai in enumerate(analyses)}, z, se, n)


def _observed_reader(
    observed: _BlockObserved, block_id: str, scoring: Any
) -> BlockReaderFactory:
    """Production's reader (`_make_reader`) over a block read once: the Analyses ``scoring``
    completes, each its Z and SE, with its stored N where the source keeps it
    (`read_with_sample_sizes`, which gives a tag missing N its reference N)."""

    def read(ai: int) -> ObservedRead:
        j = observed.columns[ai]
        if observed.n is None or ai not in observed.n:
            return observed.z[:, j], observed.se[:, j]
        return read_with_sample_sizes(ai, block_id, (observed.z[:, j], observed.se[:, j],
                                                     observed.n[ai]),
                                      scoring.reference_n, _dense_log)

    def factory(block: LDBlock, alids: list[str | None]) -> tuple[Iterable[int], ObservedReader]:
        return sorted(scoring.reference_n), read

    return factory


def _fit_block(
    harness: Harness, job: tuple[str, list[Fit], _LoadedBlock | None, bool]
) -> tuple[list[BlockRun], _LoadedBlock | None]:
    """One block's fits, in order, on one read of it: its eigensystem (production's,
    `_capped_eigensystem`) and its observed rows of every Analysis the fits name
    (`_read_observed`), or what an earlier pass kept of it (``prior``) and the Analyses it
    lacks. The read is handed back where it is to be kept."""
    block_id, fits, prior, keep = job
    blocks, ceded = harness._chromosome(block_id.split("/", 1)[0])
    block = blocks[block_id]
    analyses = sorted({harness.analysis_index(a) for f in fits for a in f.analysis_ids})
    kept = harness.kept_z.get(block_id)
    if prior is None:
        try:
            eigensystem = _capped_eigensystem(block, harness.store.thresh,
                                              harness.store.max_components)
        except (PanelInputChanged, PanelInputUnavailable, CpraPanelError):
            raise
        except Exception as exc:
            raise ValueError(f"LD block {block_id}: its eigensystem did not load ({exc}); "
                             "its pairs would drop out of every denominator") from exc
        loaded = _LoadedBlock(eigensystem,
                              _read_observed(harness.dense, block.alids, analyses, kept))
    else:
        lacking = [ai for ai in analyses if ai not in prior.observed.columns]
        loaded = prior if not lacking else _LoadedBlock(
            prior.eigensystem, prior.observed.with_columns(
                _read_observed(harness.dense, block.alids, lacking, kept)))
    gone = ceded.get(block_id, frozenset())
    runs = [harness._run(block, gone, [harness.analysis_index(a) for a in f.analysis_ids],
                         f.rule, f.scheme, f.z_scale, loaded) for f in fits]
    for f, run in zip(fits, runs, strict=True):
        if f.block_set is not None:  # assembled here, in the block's worker
            run.targets = target_rows(run, dict(f.classes), f.block_set,
                                      harness.store.min_cor)
    return runs, (loaded if keep else None)


def _scaled(make_reader: BlockReaderFactory, c: float) -> BlockReaderFactory:
    """``make_reader`` with every observed z multiplied by ``c``; SE and N unchanged."""

    def factory(
        block: LDBlock, alids: list[str | None]
    ) -> tuple[Iterable[int], ObservedReader]:
        indices, read = make_reader(block, alids)

        def scaled(ai: int) -> ObservedRead:
            arrays = read(ai)
            if len(arrays) == 3:
                return arrays[0] * c, arrays[1], arrays[2]
            return arrays[0] * c, arrays[1]

        return indices, scaled

    return factory


#: Where a Store's floors came from: its build's record in `analyses.tsv` (#568), or derived
#: from its stored frequencies (a release built before #568). No build records a largest N,
#: so a Store's is always derived (`release_values`).
FLOOR_SOURCES = ("recorded", "derived")


@dataclass(frozen=True)
class _Share:
    """One worker's share of a release's band pass: floors where they are derived, and each
    Analysis's largest stored N by ``analysis_index``."""

    floors: ObservedMafFloors | None
    largest: dict[int, float]
    #: Each block's peaks of every Analysis in the share's bands, where floors are derived
    #: with the blocks' rows (`_grid_share`).
    peaks: tuple[tuple[str, BlockPeaks], ...] = ()


def _codes_held(least: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Per Analysis, its least `n` code and its largest held code (the missing code where it
    holds none), side by side: all `LargestSampleSizes.add_codes` needs of a band to refuse
    an unreadable code and keep the largest N, so it sees two codes an Analysis, not one a
    cell."""
    return np.concatenate([least, np.where(held == 0, N_MISSING, held).astype(least.dtype)])


def _shard_shape(plane: Any) -> tuple[int, ...]:
    """A plane's shard shape, its chunk shape where it is not sharded."""
    return tuple(int(s) for s in (plane.shards or plane.chunks))


def _band_rows(plane: Any, width: int) -> int:
    """The rows a grid read takes at a time: the owner's step (`step_rows`) rounded up to a
    power-of-two count of inner chunks, at most a shard's. A shard's chunks lie in Morton
    order, so such a band, started at a shard's start or a multiple of itself, is one run of
    its chunks and fetches each once; any other fetches the gaps between them too. On one
    shard row of OGS-00011's z (335.7 MB stored for 96,000 rows), bands of 5,000 rows read
    518.9 MB, of 4,000 384.1 MB, of 8,000 336.4 MB."""
    inner, shard = int(plane.chunks[0]), _shard_shape(plane)[0]
    chunks = 1 << max(0, -(-step_rows(width) // inner) - 1).bit_length()
    return int(min(shard, chunks * inner))


def _grid_share(dense: str, ids: tuple[str, ...], floors_wanted: bool, shard: int,
                pieces: Sequence[tuple[str, np.ndarray]] = ()) -> _Share:
    """A Dense grid's ``shard``-th row of shards, read by band (`_band_rows`), each chunk
    once: where ``floors_wanted``, each Analysis's smallest MAF of its cells with a usable
    frequency and a Z (`grid_floors`' rule, by `FloorReader.add_grid`); and its `n` codes
    at their declared columns, each column's least and largest held code given to
    `LargestSampleSizes` (`grid_largest_sample_sizes`' answer, its codes refused as it
    refuses them). The shares joined are those owners' answers. ``pieces``, each block's
    rows in this row of shards, are given their peaks of every Analysis from the floors'
    own read of `z` (`BlockPeaks`), which no peak pass reads again."""
    store = open_store(dense)
    where = f"the band pass of {store.path}"
    arrays, encoding = store.arrays(mode="r"), store.manifest.encoding
    reader = DenseGridReader.open(arrays, encoding, source=where)
    width, total = reader.n_analyses, reader.n_variants
    rows_per = _shard_shape(arrays["z"])[0]
    first, stop = shard * rows_per, min((shard + 1) * rows_per, total)
    floors = FloorReader(ids) if floors_wanted else None
    largest = LargestSampleSizes(width)
    declared, plane = encoding.n_grid, None
    named = np.empty(0, dtype=np.int64)
    if declared is not None:
        named, plane = np.asarray(declared.analysis_index, np.int64), arrays[N_GRID_ARRAY]
        if tuple(plane.shape)[1:] != (len(named),):
            raise ValueError(f"{where}: data.zarr/n has shape {tuple(plane.shape)}, not one "
                             f"column per Analysis encoding.n_grid names ({len(named)})")
    peaks: list[tuple[str, BlockPeaks]] = []
    if floors is not None:
        step = _band_rows(arrays["z"], width)
        for r0 in range(first, stop, step):
            r1 = min(r0 + step, stop)
            found = reader.inspect(Cells.variants(np.arange(r0, r1, dtype=np.int64)),
                                   expect_spaces=reader.spaces).associations(where)
            z = np.asarray(found.z, dtype=np.float64).reshape(-1, width)
            for block_id, rows in pieces:
                held = rows[(rows >= r0) & (rows < r1)]
                if len(held):
                    peaks.append((block_id, BlockPeaks.of(np.abs(z[held - r0]), axis=0)))
            if found.eaf is not None:
                eaf = np.asarray(found.eaf, dtype=np.float64).reshape(-1, width)
                floors.add_grid(np.where(np.isnan(z), np.nan, eaf))
            elif not pieces:
                break
    if plane is not None:
        step = _band_rows(plane, len(named))
        for r0 in range(first, stop, step):
            codes = np.asarray(plane[r0:min(r0 + step, stop)])
            largest.add_codes(np.tile(named, 2), _codes_held(
                codes.min(axis=0), np.where(codes == N_MISSING, 0, codes).max(axis=0)),
                f"{where}: data.zarr/n, rows {r0}-")
    return _Share(None if floors is None else floors.floors(), largest.sizes(), tuple(peaks))


def _overflow_share(
    root: str, ids: tuple[str, ...], floors_wanted: bool, share: int, workers: int,
    baseline: np.ndarray | None = None,
) -> _Share:
    """A Hybrid Overflow's share, read once: the ``share``-th of ``workers`` contiguous runs
    of its chunks (`_chunk_run`; where floors are derived from a release with an EAF
    exception table, the runs its table's chunks cut, `_exception_run`), by band. Each
    band's `n` codes give each Analysis it holds its least and largest code (`_add_codes`,
    `sequence_largest_sample_sizes`' answer). Where ``floors_wanted``, its cells are
    decoded and judged as the owner's reader judges them (`_OverflowBands`), and each
    Analysis's least usable MAF there given to the floors' owner (`FloorReader.add_cells`,
    `sequence_floors`' rule): one value an Analysis a band, never one a cell.
    ``baseline``, the EAF baseline, is read once for every share by the caller (here where
    not given); the exception table is read forward a band at a time (`BandExceptions`),
    never whole."""
    group = sequence_arrays(root)
    offsets = np.asarray(group["offsets"][...], dtype=np.int64)
    total = int(offsets[-1])
    plane = group["n"] if "n" in group else None
    if plane is None and not floors_wanted:
        return _Share(None, {})
    if plane is not None and int(plane.shape[0]) != total:
        raise ValueError(f"{root}: data.zarr/ragged/n has {int(plane.shape[0])} cells but "
                         f"offsets imply {total}")
    largest = LargestSampleSizes(len(offsets) - 1)
    floors = FloorReader(ids) if floors_wanted else None
    chunk = int((plane if plane is not None else group["z"]).chunks[0])
    table = (EafExceptionTable.index_name, EafExceptionTable.value_name)
    exceptions: SparseExactTable = EafExceptionTable.empty()
    if floors_wanted and all(name in group for name in table):
        first, stop, exceptions = _exception_run(group[table[0]], group[table[1]], total,
                                                 chunk, share, workers)
    else:
        first, stop = _chunk_run(total, chunk, share, workers)
    bands = _OverflowBands(root, baseline, exceptions) if floors_wanted else None
    for start in range(first, stop, 8 * chunk):
        end = min(start + 8 * chunk, stop)
        analyses, starts = _spans(offsets, start, end)
        if plane is not None:
            _add_codes(largest, np.asarray(plane[start:end]), analyses, starts,
                       f"{root}: data.zarr/ragged/n, cells {start}-")
        if bands is not None and floors is not None:
            z, eaf = bands.read(start, end, analyses, starts)
            f = np.where(np.isnan(z), np.nan, np.asarray(eaf, dtype=np.float64))
            with np.errstate(invalid="ignore"):
                maf = np.where(usable_frequencies(f), minor_allele_frequencies(f), np.inf)
            least = np.minimum.reduceat(maf, starts)
            held = np.isfinite(least)
            # A usable MAF is its own usable minor frequency: the owner floors it as given.
            floors.add_cells(analyses[held], least[held])
    return _Share(None if floors is None else floors.floors(), largest.sizes())


def _spans(offsets: np.ndarray, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    """The Analyses holding cells of ``[start, end)``, and where each one's run of them
    starts in it: the spans a band's values are reduced over (`np.ufunc.reduceat`)."""
    first = int(np.searchsorted(offsets, start, side="right")) - 1
    last = int(np.searchsorted(offsets, end - 1, side="right")) - 1
    analyses = np.arange(first, last + 1, dtype=np.int64)
    starts = np.maximum(offsets[analyses], start) - start
    held = (np.minimum(offsets[analyses + 1], end) - start) > starts
    return analyses[held], starts[held]


def _add_codes(largest: LargestSampleSizes, codes: np.ndarray, analyses: np.ndarray,
               starts: np.ndarray, where: str) -> None:
    """A band's `n` codes, each Analysis's least and largest held code given to the owner
    (`LargestSampleSizes.add_codes`), which refuses an unreadable code."""
    largest.add_codes(np.tile(analyses, 2), _codes_held(
        np.minimum.reduceat(codes, starts),
        np.maximum.reduceat(np.where(codes == N_MISSING, 0, codes), starts)), where)


def _chunk_run(total: int, chunk: int, share: int, workers: int) -> tuple[int, int]:
    """The ``share``-th of ``workers`` contiguous runs of a sequence's chunks of ``chunk``
    cells, as ``[start, stop)`` cells: the runs tile the ``total`` cells, each from a chunk's
    start, so no chunk is read by two shares."""
    pieces = -(-total // chunk)
    return (min(pieces * share // workers * chunk, total),
            min(pieces * (share + 1) // workers * chunk, total))


class _InMemory:
    """An array read once and held, indexed as the owner's planes index a zarr array
    (``[a:b]``, ``.oindex[rows]``): the EAF baseline every band gathers from."""

    def __init__(self, values: np.ndarray) -> None:
        self.values, self.oindex = values, values
        self.shape, self.dtype = values.shape, values.dtype

    def __getitem__(self, key: Any) -> np.ndarray:
        return cast(np.ndarray, self.values[key])


def overflow_baseline(root: str) -> np.ndarray | None:
    """A Hybrid Overflow's EAF baseline, read whole, once (None: it has none)."""
    group = sequence_arrays(root)
    return np.asarray(group[EAF_BASELINE][...]) if EAF_BASELINE in group else None


def _exception_run(
    index: Any, value: Any, total: int, chunk: int, share: int, parts: int,
) -> tuple[int, int, BandExceptions]:
    """The ``share``-th of ``parts`` runs of an Overflow's ``total`` cells for the floor
    pass, cut by its EAF exception table (``index``, ``value``): the share holds the
    ``share``-th contiguous run of the table's inner chunks (`_chunk_run`), and its cells
    run from the plane chunk (``chunk`` cells) its first table chunk's first entry falls
    in to the one the next share's does, so the runs tile the cells along plane chunks.
    Its exceptions are read forward by band (`BandExceptions`) from the chunk holding its
    first cell's entry: where a table chunk holds at least a plane chunk's cells (both are
    200,000 in every Store), a table chunk is read by at most the two shares it borders,
    once by each, each share holding at least two table chunks, and a share past those holds no
    cells. An empty table cuts nothing, and the runs are the plane chunks'
    (`_chunk_run`)."""
    table = BandExceptions.of(index, value)
    n = table.n_chunks
    if n == 0:
        return (*_chunk_run(total, chunk, share, parts), table)
    parts = max(1, min(parts, n // 2))
    if share >= parts:
        return 0, 0, table
    a, b = n * share // parts, n * (share + 1) // parts
    if a == b:
        return 0, 0, table
    first, stop = table.edge(a, total, chunk), table.edge(b, total, chunk)
    table.start_at(a, first)
    return first, stop, table


@dataclass(frozen=True)
class BandExceptions(EafExceptionTable):
    """An EAF exception table read forward through a window of its inner chunks: a
    lookup (a band's positions, past the last band's) reads the chunks holding them and
    keeps only those that reach it, so the window holds about a band's entries, never the
    table (EUR's is 1.95 GB). Each lookup is the owner's (`SparseExactTable.lookup` over
    the window), which refuses a position with no entry."""

    index_zarr: Any = None
    value_zarr: Any = None
    #: ``window``: the held chunks' (index, value), in order; ``next``: the chunk to read
    #: next; ``indexes``: chunks whose index was read to place the run, not yet held.
    state: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, index: Any, value: Any) -> BandExceptions:
        table = cls(index=np.empty(0, dtype=np.int64), value=np.empty(0, dtype=np.float32),
                    index_zarr=index, value_zarr=value)
        table.state.update(window=[], next=0, indexes={})
        return table

    @property
    def n_chunks(self) -> int:
        return -(-int(self.index_zarr.shape[0]) // int(self.index_zarr.chunks[0]))

    def _index(self, k: int) -> np.ndarray:
        indexes = self.state["indexes"]
        if k not in indexes:
            size = int(self.index_zarr.chunks[0])
            indexes[k] = np.asarray(self.index_zarr[k * size:(k + 1) * size], dtype=np.int64)
        return cast(np.ndarray, indexes[k])

    def edge(self, k: int, total: int, chunk: int) -> int:
        """Where the run starting at table chunk ``k`` starts: the plane chunk its first
        entry falls in (0 for the first chunk, ``total`` past the last)."""
        if k == 0:
            return 0
        if k >= self.n_chunks:
            return total
        return int(self._index(k)[0]) // chunk * chunk

    def start_at(self, k: int, first: int) -> None:
        """Read from the chunk holding the first entry at or past cell ``first``: chunk
        ``k`` or, where its first entry is past ``first``, the one before it, and so on."""
        while k > 0 and int(self._index(k)[0]) > first:
            k -= 1
        self.state["indexes"] = {c: v for c, v in self.state["indexes"].items() if c >= k}
        self.state["next"] = k

    def held(self) -> int:
        """Entries the window holds."""
        return sum(len(i) for i, _ in self.state["window"])

    def lookup(self, positions: np.ndarray) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.int64)
        if not len(positions):
            return np.empty(0, dtype=np.float32)
        lo, hi = int(positions.min()), int(positions.max())
        window, size = self.state["window"], int(self.index_zarr.chunks[0])
        while (not window or window[-1][0][-1] < hi) and self.state["next"] < self.n_chunks:
            k = self.state["next"]
            index = self.state["indexes"].pop(k, None)
            if index is None:
                index = np.asarray(self.index_zarr[k * size:(k + 1) * size], dtype=np.int64)
            window.append((index, np.asarray(self.value_zarr[k * size:(k + 1) * size],
                                             dtype=np.float32)))
            self.state["next"] = k + 1
            while len(window) > 1 and window[0][0][-1] < lo:
                window.pop(0)
        while window and window[0][0][-1] < lo:
            window.pop(0)
        held = EafExceptionTable(
            index=np.concatenate([i for i, _ in window] or [np.empty(0, dtype=np.int64)]),
            value=np.concatenate([v for _, v in window] or [np.empty(0, dtype=np.float32)]))
        return held.lookup(positions)


def read_across(root: str, names: Sequence[str], workers: int) -> dict[str, np.ndarray]:
    """Whole arrays ``names`` of a Hybrid's Overflow, each read once, by contiguous chunk
    runs (`_chunk_run`, `BATCHES_PER_WORKER` a worker) across ``workers`` forked processes
    (`_array_run`), and joined in order. One process decoding EUR's EAF exception table,
    1.95 GB, took 417 s."""
    group = sequence_arrays(root)
    runs = workers * BATCHES_PER_WORKER
    items = [(name, *_chunk_run(int(group[name].shape[0]), int(group[name].chunks[0]), k,
                                runs))
             for name in names for k in range(runs)]
    read = list(ordered_map(_array_run, items, workers, shared=root))
    return {name: np.concatenate([r for (n, _, _), r in zip(items, read, strict=True)
                                  if n == name]) for name in names}


def _array_run(root: str, item: tuple[str, int, int]) -> np.ndarray:
    name, start, stop = item
    return np.asarray(sequence_arrays(root)[name][start:stop])


class _OverflowBands:
    """A Hybrid Overflow's cells by band, decoded and judged as its owner's reader decodes
    and judges them (`CsrReader.read`, `sequence_floors`' read) from the planes a floor
    needs: `z` and `se` (the owner's `classify`; a band holding any invalid cell, a partial
    one among them, is refused by the owner, `Inspection.associations`), and `eaf` through
    the owner's plane (`RaggedEafPlane`, its baseline and exception table held, not read
    again from the store), each band read once. `se` is decoded by the owner's codec
    (`StoreDecoder.decode_se`, as `RaggedSePlane.slice` decodes it) given each cell's
    Analysis from the band's spans, and given none where the SE is literal float16, which
    reads none: never one built per cell from the offsets."""

    def __init__(self, root: str, baseline: np.ndarray | None,
                 exceptions: SparseExactTable | None) -> None:
        self.reader = CsrReader.open(root, source=f"the band pass of {root}",
                                     requires_mask=False)
        if self.reader.mask_name is not None:
            raise ValueError(f"{root}: its Overflow has an imputed mask ({self.reader.mask_name})"
                             "; the harness reads Observed-Only releases only")
        self.root = root
        group = sequence_arrays(root)
        if baseline is None and EAF_BASELINE in group:
            baseline = overflow_baseline(root)
        manifest = open_store(root).manifest
        self.eaf = RaggedEafPlane(
            group["eaf"] if "eaf" in group else None,
            StoreDecoder(manifest.encoding, eaf_exceptions=(
                exceptions if exceptions is not None else EafExceptionTable.open(group))),
            group["variant_index"],
            baseline=None if baseline is None else _InMemory(baseline),
            reference=group[EAF_REFERENCE] if EAF_REFERENCE in group else None,
            group=group,
        )
        self.se = group["se"]
        self.residual_se = manifest.encoding.se.is_residual
        self.se_codec = StoreDecoder(manifest.encoding,
                                     se_exceptions=SeExceptionTable.open(group))
        self.coefficients = (np.asarray(group[SE_COEFFICIENTS][:], dtype=np.float32)
                             if self.residual_se else np.empty((0, 2)))

    def read(self, start: int, stop: int, analyses: np.ndarray,
             starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The cells ``[start, stop)``'s Z and EAF, refused as the owner refuses an invalid
        cell."""
        positions = Cells.positions(np.arange(start, stop, dtype=np.int64))
        z = self.reader.z(positions, expect_spaces=self.reader.spaces)
        eaf = self.eaf.read_slice(start, stop).values
        cells = (np.repeat(analyses, np.diff(np.append(starts, stop - start)))
                 if self.residual_se else np.empty(0, dtype=np.int64))
        se = self.se_codec.decode_se(
            np.asarray(self.se[start:stop]), eaf=np.asarray(eaf, dtype=np.float32),
            analysis_index=cells, coefficients=self.coefficients,
            positions=positions_flat(start))
        if np.any(classify_associations(z, se) > State.IMPUTED):
            # The owner's refusal, naming each invalid cell as `sequence_floors` does.
            self.reader.inspect(positions, expect_spaces=self.reader.spaces).associations(
                f"Ragged component {self.root}")
            raise AssertionError("classify refused a band the owner's read accepts")
        return z, eaf


class CellsRefused(ValueError):
    """The owner's refusal of a release's invalid cells (`InvalidAssociations`), its message
    whole: the cells it names, the first by variant and Analysis. The owner's exception is
    built from arrays and does not cross back from a forked worker (the pool breaks and
    the cells are lost), so a share raises this instead, however many workers there are."""


def _release_share(
    shared: tuple[str, str, tuple[str, ...], bool, int,
                  Mapping[int, list[tuple[str, np.ndarray]]], np.ndarray | None],
    item: tuple[str, int],
) -> _Share:
    root, dense, ids, floors_wanted, parts, pieces, baseline = shared
    part, share = item
    try:
        if part == "grid":
            return _grid_share(dense, ids, floors_wanted, share, pieces.get(share, ()))
        return _overflow_share(root, ids, floors_wanted, share, parts, baseline)
    except InvalidAssociations as exc:
        raise CellsRefused(str(exc)) from None


def release_values(
    root: Path, dense: Path, ids: Sequence[str], hybrid: bool, floors_wanted: bool,
    workers: int, block_rows: Mapping[str, np.ndarray] | None = None,
) -> tuple[ObservedMafFloors | None, dict[int, float], dict[str, BlockPeaks] | None]:
    """A release's derived values, in one band pass split over ``workers`` forked processes
    (`ordered_map`): each Analysis's largest stored N over both components
    (`grid_largest_sample_sizes`, `sequence_largest_sample_sizes`, joined by
    `larger_sample_sizes`) and, where ``floors_wanted`` (a release recording none, built
    before #568), its floor as production derives it (`release_floors`: a Hybrid's the lower
    of its grid's and its Overflow's, joined by `ObservedMafFloors.lower`). The grid's
    planes are read once, by row of shards in Morton-aligned bands (`_grid_share`); the
    Overflow by contiguous chunk run, its `z`, `eaf` and `n` once where floors are derived,
    else its `n` plane alone (`_overflow_share`). Where floors are derived with ``block_rows``, each
    block's peaks of every Analysis come from the same read of `z` (`BlockPeaks`)."""
    grid = open_store(dense).arrays(mode="r")["z"]
    shards = -(-int(grid.shape[0]) // _shard_shape(grid)[0])
    peaks_wanted = floors_wanted and block_rows is not None
    pieces = by_band(block_rows, _shard_shape(grid)[0]) if peaks_wanted and block_rows else {}
    # The Overflow's shares first, so the longest work starts first.
    parts = 4 * workers if hybrid else 0
    items = [("overflow", k) for k in range(parts)] + [("grid", k) for k in range(shards)]
    # Read once, across the workers, so the forked shares hold the parent's and none reads
    # them again.
    group = sequence_arrays(str(root)) if hybrid and floors_wanted else None
    baseline = (read_across(str(root), [EAF_BASELINE], workers)[EAF_BASELINE]
                if group is not None and EAF_BASELINE in group else None)
    shared = (str(root), str(dense), tuple(ids), floors_wanted, parts, pieces, baseline)
    shares = list(ordered_map(_release_share, items, workers, shared=shared))
    floors = (functools.reduce(ObservedMafFloors.lower,
                               [s.floors for s in shares if s.floors is not None])
              if floors_wanted else None)
    largest: dict[int, float] = {}
    for s in shares:
        largest = larger_sample_sizes(largest, s.largest)
    if not peaks_wanted or block_rows is None:
        return floors, largest, None
    found = _joined(s.peaks for s in shares)
    return floors, largest, {b: found.get(b, BlockPeaks.none(len(ids))) for b in block_rows}


def planned_floors(
    planned: Mapping[str, Any] | None, analyses: Sequence[Analysis], root: Path
) -> ObservedMafFloors:
    """The floors a plan derived for a release recording none (``floors``: ``source``
    ``derived`` and each Analysis's text in ``analysis_index`` order, `floor_text`), read
    back by the owner of recorded floors (`recorded_floors`). Refused (`PlanRefused`) where
    the plan records no derived floors, or not one per Analysis in the release's order:
    they are never derived again after the plan."""
    values = None if planned is None else planned.get("values")
    if planned is None or planned.get("source") != "derived" or values is None:
        raise PlanRefused(
            f"{root} records no observed MAF floors, and the plan records no derived floors "
            "for it: draw the plan again"
        )
    ids = [a.analysis_id for a in analyses]
    if [str(name) for name, _ in values] != ids:
        raise PlanRefused(f"{root}: the plan's floors are not its Analyses' in their order")
    return cast(ObservedMafFloors, recorded_floors(
        [replace(a, observed_maf_floor=str(text)) for a, (_, text) in zip(analyses, values,
                                                                          strict=True)]))


def planned_largest(
    planned: Mapping[str, Any] | None, analyses: Sequence[Analysis], root: Path
) -> dict[int, float]:
    """The largest stored N a plan derived (``largest``: ``source`` ``derived`` and each
    Analysis holding N with its largest, in ``analysis_index`` order), by
    ``analysis_index``. Refused (`PlanRefused`) where the plan records none, or names an
    Analysis the release does not hold, out of its order: it is never derived again after
    the plan."""
    values = None if planned is None else planned.get("values")
    if planned is None or planned.get("source") != "derived" or values is None:
        raise PlanRefused(f"{root}: the plan records no largest stored N: draw the plan again")
    index = {a.analysis_id: i for i, a in enumerate(analyses)}
    order = [index.get(str(name), -1) for name, _ in values]
    if -1 in order or order != sorted(set(order)):
        raise PlanRefused(f"{root}: the plan's largest N are not its Analyses' in their order")
    return {i: float(n) for i, (_, n) in zip(order, values, strict=True)}


@dataclass(frozen=True)
class _ReleaseValues:
    floors: ObservedMafFloors
    floor_source: str
    largest: dict[int, float]
    #: Each block's peaks, from the derived floors' read of `z` (`release_values`).
    peaks: dict[str, BlockPeaks] | None = None


def _release_values(
    root: Path, dense: Path, analyses: Sequence[Analysis], hybrid: bool,
    planned: Mapping[str, Any] | None, derive: bool, workers: int,
    block_rows: Callable[[], Mapping[str, np.ndarray]] | None = None,
) -> _ReleaseValues:
    """Production's floors and their source (`FLOOR_SOURCES`), and each Analysis's largest
    stored N. The floors the build recorded (#568) are read; otherwise, and for the largest
    N, the values are derived in one band pass (`release_values`) only where ``derive``
    (drawing a plan, or a replay's own inputs), else read from the plan (``planned``, its
    Store entry: `planned_floors`, `planned_largest`), never derived again after it. Never
    floored over a Hybrid's Dense Component alone. Floors derived take the blocks' peaks
    from the same read of `z` (``block_rows``, asked for only then)."""
    recorded = recorded_floors(analyses)
    if not derive:
        floors = (recorded if recorded is not None else planned_floors(
            None if planned is None else planned.get("floors"), analyses, root))
        largest = planned_largest(None if planned is None else planned.get("largest"),
                                  analyses, root)
        return _ReleaseValues(floors, "recorded" if recorded is not None else "derived",
                              largest)
    rows = block_rows() if recorded is None and block_rows is not None else None
    derived, largest, peaks = release_values(root, dense, [a.analysis_id for a in analyses],
                                             hybrid, recorded is None, workers, rows)
    if recorded is not None:
        return _ReleaseValues(recorded, "recorded", largest)
    return _ReleaseValues(cast(ObservedMafFloors, derived), "derived", largest, peaks)


@contextmanager
def open_harness(
    store: StoreInput, *, planned: Mapping[str, Any] | None = None,
    derive: bool = True, workers: int = 1,
) -> Iterator[Harness]:
    """``store`` opened as its production completion opens it. The genome is verified
    against the release, the panel is gated under its bound inputs, and each rule's
    `ScoringPlan` is read for the Analyses production imputes: the ancestry filter's, less
    those named not imputed (`impute_set`, which refuses a name it cannot honour). Floors a
    release does not record, and every largest N, are derived over ``workers`` processes
    where ``derive``, else read from the plan's Store entry ``planned``
    (`_release_values`)."""
    root = Path(store.root)
    release = open_store(root)
    if release.manifest.completion_state is not CompletionState.OBSERVED_ONLY:
        raise ValueError(
            f"{root} is {release.manifest.completion_state.value}: its observed cells include "
            "a completion's (a Hybrid's crossover), which were never tags; hold out on the "
            "Observed-Only release"
        )
    hybrid = release.manifest.primary_layout is PrimaryStorageLayout.HYBRID
    dense = dense_component_path(root) if hybrid else root
    source = open_store(dense)
    analyses = read_analysis_records(source.analyses_path)
    rows = read_analyses(source.analyses_path).rows
    # As the completion decides (`complete_hybrid_store`'s `_NotImputed.of`).
    impute = (impute_set(rows, store.ancestry, store.not_imputed) if store.not_imputed
              else derive_impute_analysis_ids(rows, store.ancestry))
    completed = [(i, a) for i, a in enumerate(analyses)
                 if impute is None or a.analysis_id in impute]
    with ExitStack() as stack:
        genome = stack.enter_context(
            completion_genome(source.manifest, store.byte_genome, source=f"calibration {root}")
        )
        if genome is None:
            raise ValueError(f"{root}: the harness reads 0.4.0 releases only")
        bound = bound_cpra_panel(store.ld_dir, store.ancestry, genome.handle,
                                 defer_contracts=True, verified=store.panel_digests)
        stack.enter_context(bound_panel_inputs(bound.inputs))
        blocks = PanelBlocks(store, genome, bound)
        # The gate's block contracts, checked across the workers as each chromosome is
        # prepared (`PanelBlocks.load`), before anything else reads the panel.
        blocks.prepare(blocks.block_ids(), workers)
        blocks.require_contracts()
        found = _release_values(
            root, dense, analyses, hybrid, planned, derive, workers,
            lambda: block_rows(blocks, dense, blocks.block_ids(), workers))
        plans = {
            "old": ScoringPlan.read(completed, bound.opened, found.floors, {}),
            "corrected": ScoringPlan.read(completed, bound.opened, found.floors, found.largest),
        }
        harness = Harness(store, dense, genome, bound, analyses, plans, found.floors,
                          found.floor_source, workers, blocks)
        harness.largest = found.largest
        harness.peak_table = found.peaks
        yield harness


def _workers(args: argparse.Namespace) -> int:
    """The command's ``--workers``, at least one process."""
    if args.workers < 1:
        raise PlanRefused(f"--workers {args.workers}: give at least one process")
    return int(args.workers)


_T = TypeVar("_T")


def _contiguous_runs(items: Sequence[_T], parts: int) -> list[tuple[_T, ...]]:
    """``items`` cut, in order, into at most ``parts`` contiguous runs of near-equal size:
    a worker's blocks lie together in the genome, and so in the grid's rows."""
    count = max(1, min(parts, len(items)))
    return [tuple(items[len(items) * k // count:len(items) * (k + 1) // count])
            for k in range(count)]


#: Each process's own Dense reader, by its pid and the grid's path: a forked worker opens
#: its own rather than use its parent's.
_Z_READERS: dict[tuple[int, str], tuple[OpenGWASDBStore, DenseGridReader]] = {}


def _z_reader(dense: Path) -> tuple[OpenGWASDBStore, DenseGridReader]:
    key = (os.getpid(), str(dense))
    if key not in _Z_READERS:
        store = open_store(dense)
        _Z_READERS[key] = store, DenseGridReader.open(
            store.arrays(mode="r"), store.manifest.encoding,
            source=f"the observed peaks of {store.path}")
    return _Z_READERS[key]


def _matched_rows(
    shared: tuple[PanelBlocks, Path], block_ids: Sequence[str]
) -> list[tuple[str, np.ndarray]]:
    """Each block's grid rows, matched as the completion's reader matches them
    (`_match_source_rows`)."""
    blocks, dense = shared
    store, _ = _z_reader(dense)
    return [(b, np.asarray(_match_source_rows(store, blocks.block(b).alids)[1],
                           dtype=np.int64)) for b in block_ids]


def block_rows(
    blocks: PanelBlocks, dense: Path, block_ids: Sequence[str], workers: int
) -> dict[str, np.ndarray]:
    """Each of ``block_ids``' grid rows (`_matched_rows`), its blocks split into contiguous
    runs across ``workers`` forked processes (`ordered_map`), loaded first in this one."""
    blocks.prepare(block_ids, workers)  # here once, so no worker prepares them again
    runs = _contiguous_runs(list(block_ids), 4 * workers)
    return {b: rows for found in ordered_map(_matched_rows, runs, workers,
                                             shared=(blocks, dense))
            for b, rows in found}


def by_band(
    rows: Mapping[str, np.ndarray], band: int
) -> dict[int, list[tuple[str, np.ndarray]]]:
    """Each block's rows cut at the grid's bands of ``band`` rows, by band index: what a
    read of one band gives each block."""
    out: dict[int, list[tuple[str, np.ndarray]]] = {}
    for block_id, found in rows.items():
        bands = found // band
        for k in np.unique(bands).tolist():
            out.setdefault(int(k), []).append((block_id, found[bands == k]))
    return out


def read_peaks(
    harness: Harness, block_ids: list[str], columns: np.ndarray,
    keep: Collection[str] = frozenset(),
) -> tuple[dict[str, BlockPeaks], dict[str, _KeptZ]]:
    """Each block's peaks at ``columns``: its rows grouped by the grid's shard rows
    (`by_band`), each band's `z` read once at the rows any block takes of it
    (`_band_peaks`), the bands split across the harness's workers in contiguous runs and
    each block's bands joined. A block with no row has none. The Z read of each block of
    ``keep`` is handed back too (`_KeptZ`), so its fits need not read it again."""
    store, _ = _z_reader(harness.dense)
    band = _shard_shape(store.arrays(mode="r")["z"])[0]
    bands = sorted(by_band(harness.block_rows(block_ids), band).items())
    runs = _contiguous_runs(bands, 4 * harness.workers)
    parts = list(ordered_map(_band_peaks, runs, harness.workers,
                             shared=(harness.dense, columns, frozenset(keep))))
    found = _joined([(b, peaks) for b, peaks, _ in part] for part in parts)
    pieces: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for part in parts:
        for b, _, piece in part:
            if piece is not None:
                pieces.setdefault(b, []).append(piece)
    order = np.argsort(columns, kind="stable")
    kept = {}
    for b, held in pieces.items():
        rows = np.concatenate([r for r, _ in held])
        z = np.concatenate([v for _, v in held], axis=1).T  # rows by columns
        by_row = np.argsort(rows, kind="stable")
        kept[b] = _KeptZ(rows[by_row], columns[order], z[np.ix_(by_row, order)])
    return {b: found.get(b, BlockPeaks.none(len(columns))) for b in block_ids}, kept


def _band_peaks(
    shared: tuple[Path, np.ndarray, frozenset[str]],
    bands: Sequence[tuple[int, list[tuple[str, np.ndarray]]]],
) -> list[tuple[str, BlockPeaks, tuple[np.ndarray, np.ndarray] | None]]:
    """Each band's |z| read once, of the `z` plane alone (`DenseGridReader.z`) at the
    ``columns`` and every row a block takes of the band, and each block's peaks there,
    with the Z read of each block of ``keep`` (its rows, and columns by rows)."""
    dense, columns, keep = shared
    _, reader = _z_reader(dense)
    out = []
    for _, pieces in bands:
        rows = np.unique(np.concatenate([r for _, r in pieces]))
        z = reader.z(Cells.cross(rows, columns), expect_spaces=reader.spaces).reshape(
            len(columns), len(rows))
        for b, r in pieces:
            mine = z[:, np.searchsorted(rows, r)]
            out.append((b, BlockPeaks.of(np.abs(mine), axis=1),
                        (r, mine) if b in keep else None))
    return out


# ── Evaluation (protocol §6-§9) ──────────────────────────────────────────────────────────

#: One hidden target under one rule and scheme: its truth, what became of it and its fill.
#: A structured row, so a target's columns cannot fall out of step. ``code`` is `R2_NONE`
#: for a target production did not fill; ``n_obs`` is the reference N for an Analysis
#: without N (protocol §7: its truth is its z).
TARGET_DTYPE = np.dtype([
    ("rule", "U9"), ("scheme", "U10"), ("block_set", "U1"), ("klass", "U1"),
    ("ai", np.int32), ("block_id", "U96"), ("row", np.int64),
    ("z_obs", np.float64), ("se_obs", np.float64), ("n_obs", np.float64),
    ("n_ref", np.float64), ("z_tilde_obs", np.float64), ("maf", np.float64),
    ("outcome", "U11"), ("fill_z", np.float64), ("fill_se", np.float64),
    ("code", np.uint8), ("pearson_r", np.float64),
    # Set once per target by `summarize` (`_derived`), never in a bootstrap draw.
    ("r2", np.float64), ("z_tilde_imp", np.float64), ("beta_imp", np.float64),
    ("beta_obs", np.float64),
])
#: The classes the verdict reads (variable N) and the controls, reported beside it.
GROUPS = {"variable_n": ("A", "B"), "controls": ("C",)}
#: Every group reported (protocol §6, the class matrix): the verdict's pool and the
#: controls, and classes A and B each apart from the pool, reported only.
REPORTED = {**GROUPS, "A": ("A",), "B": ("B",)}
#: Who T6 is judged on (protocol §8): stated with every result.
SIGNAL_POPULATION = (
    "T6: the corrected rule, classes A and B, full-N targets (n_obs / N_ref at least "
    "Tolerances.full_n), panel MAF at least Tolerances.maf_min, random (R) and signal (S) "
    "blocks together, each scheme on its own hits; every other cell is reported only"
)


def target_rows(
    run: BlockRun, classes: Mapping[int, str], block_set: str, min_cor: float
) -> np.ndarray:
    """One run's hidden targets (`TARGET_DTYPE`): each truth as read before it was hidden,
    on the reference-N scale (`true_z_tilde`), and what production made of it (`classify`):
    its fill, matched by block row, the floor it was skipped below (`below_floor`, on the
    panel frequency as production rounds it), or why it was not filled."""
    quality = {q.analysis_index: q for q in run.result.quality_rows}
    fills = run.result.fills
    eaf = run.block.eaf_for_a1()
    maf = panel_maf(eaf)
    parts: list[np.ndarray] = []
    for h in run.held:
        ai, rows, q = h.analysis_index, h.rows, quality[h.analysis_index]
        mine = fills[fills["analysis_index"] == ai]
        floor = run.floors[ai]
        below = rows[below_floor(eaf[rows], floor)] if floor is not None else rows[:0]
        outcome = classify(rows, mine["local_index"], below, q.pearson_r,
                           q.r2_pred_scoring is not None, min_cor, fit_none=ai in run.fit_none)
        part = np.zeros(len(rows), dtype=TARGET_DTYPE)
        part["rule"], part["scheme"], part["block_set"] = run.rule, run.scheme, block_set
        part["klass"], part["ai"], part["block_id"] = classes[ai], ai, run.block.block_id
        part["row"], part["z_obs"], part["se_obs"] = rows, h.z, h.se
        n_ref = run.reference_n[ai]
        part["n_obs"] = n_ref if h.n is None else h.n
        part["n_ref"] = n_ref
        part["z_tilde_obs"] = true_z_tilde(h.z, h.n, n_ref)
        part["maf"], part["outcome"] = maf[rows], outcome
        part["pearson_r"] = np.nan if q.pearson_r is None else q.pearson_r
        part["fill_z"], part["fill_se"], part["code"] = np.nan, np.nan, R2_NONE
        filled = np.flatnonzero(outcome == "filled")
        if len(filled):  # each filled target's fill, joined by its block row at once
            order = np.argsort(mine["local_index"], kind="stable")
            slot = np.searchsorted(mine["local_index"], rows[filled], sorter=order)
            at = order[np.minimum(slot, max(len(order) - 1, 0))] if len(order) else slot
            if not len(order) or not np.array_equal(mine["local_index"][at], rows[filled]):
                raise ValueError(f"{run.block.block_id}: a filled target has no fill")
            f = mine[at]
            part["fill_z"][filled], part["fill_se"][filled] = f["z"], f["se"]
            part["code"][filled] = f["r2_code"]
        parts.append(part)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=TARGET_DTYPE)


def control_mismatches(
    old: Sequence[BlockRun], corrected: Sequence[BlockRun], controls: Mapping[int, str]
) -> tuple[list[str], dict[str, int]]:
    """The controls (classes B and C, ``controls`` by Analysis index) whose fills or r differ
    between the rules on the same block and holdout, each a harness fault since neither rule
    changes their N; and, by class, how many control pairs were compared informatively: a
    defined r and a fill at a hidden target, the same under both rules. A pair with nothing
    held out, no r or no prediction at a hidden target compares nothing and is not counted.
    The two rules' holdouts must be the same pairs, or the runs are refused as unpaired."""
    out: list[str] = []
    compared = dict.fromkeys(sorted(set(controls.values())), 0)
    for a, b in zip(old, corrected, strict=True):
        held = {h.analysis_index: h.rows for h in a.held}
        if ((a.block.block_id, a.scheme) != (b.block.block_id, b.scheme)
                or {k: v.tobytes() for k, v in held.items()}
                != {h.analysis_index: h.rows.tobytes() for h in b.held}):
            raise ValueError(f"unpaired runs {a.block.block_id} {a.scheme}, {b.block.block_id}")
        qa = {q.analysis_index: q for q in a.result.quality_rows}
        qb = {q.analysis_index: q for q in b.result.quality_rows}
        for ai, klass in controls.items():
            fa = a.result.fills[a.result.fills["analysis_index"] == ai]
            fb = b.result.fills[b.result.fills["analysis_index"] == ai]
            if fa.tobytes() != fb.tobytes() or qa[ai] != qb[ai]:
                out.append(f"{a.block.block_id} {a.scheme} Analysis {ai}")
            r = qa[ai].pearson_r
            compared[klass] += bool(ai in held and r is not None and np.isfinite(r)
                                    and np.isin(fa["local_index"], held.get(ai, [])).any())
    return out, compared


def control_evidence(compared: Mapping[str, Mapping[str, int]]) -> bool | None:
    """Whether the controls showed the rules identical: True only once, in every scheme,
    pairs of both class B and class C were compared informatively (`control_mismatches`;
    a mismatch stops the run before here); else absent (None)."""
    shown = all(compared.get(s, {}).get(k, 0) > 0 for s in SCHEMES for k in ("B", "C"))
    return True if shown else None


def _clusters(t: np.ndarray) -> np.ndarray:
    return np.char.add(np.char.add(t["block_id"], "|"), t["ai"].astype(str))


def _strata(t: np.ndarray, tol: Tolerances) -> dict[str, np.ndarray]:
    """N strata by n_obs / N_ref (protocol §7): full-N, the verdict's (decision D2, owner
    ruling), then from 0.5, then below, reported only."""
    share = t["n_obs"] / t["n_ref"]
    return {"full": share >= tol.full_n, "mid": (share >= 0.5) & (share < tol.full_n),
            "low": share < 0.5}


#: The predicted-r2 range each gate past T1 and T2 judges (protocol §8), [lo, hi).
GATE_RANGES = {"T3": (0.5, 2.0), "T4": (0.8, 2.0), "T5_high": (0.8, 2.0),
               "T5_mid": (0.6, 0.8)}


def _derived(t: np.ndarray) -> np.ndarray:
    """``t`` with each target's derived columns set once: its predicted r2 (`decode_r2`)
    and imputed z~ (`imputed_z_tilde`) where filled, and its observed and imputed beta by
    the Store Reader's `association_statistics`."""
    t = t.copy()
    filled = t["outcome"] == "filled"
    t["r2"] = t["z_tilde_imp"] = t["beta_imp"] = np.nan
    t["r2"][filled] = decode_r2(t["code"][filled])
    t["z_tilde_imp"][filled] = imputed_z_tilde(t["fill_z"][filled], t["code"][filled])
    t["beta_imp"][filled] = association_statistics(t["fill_z"][filled],
                                                   t["fill_se"][filled]).beta
    t["beta_obs"] = association_statistics(t["z_obs"], t["se_obs"]).beta
    return t


#: The columns `_values` reads: all a bootstrap draw of the T measures gathers.
METRIC_COLUMNS = ("r2", "z_tilde_imp", "z_tilde_obs", "fill_se", "se_obs", "n_obs", "n_ref",
                  "beta_imp", "beta_obs")
#: What a draw of the signal counts gathers (`signal_counts`): filled, and both z.
SIGNAL_DTYPE = np.dtype([("filled", np.bool_), ("fill_z", np.float64), ("z_obs", np.float64)])


def _metrics(c: np.ndarray) -> np.ndarray:
    """The targets ``c`` (`_derived`) with `METRIC_COLUMNS` alone, packed: what a draw
    gathers, a seventh of a target row."""
    return repack_fields(c[list(METRIC_COLUMNS)])


def _signal_columns(c: np.ndarray) -> np.ndarray:
    """The targets ``c`` as `SIGNAL_DTYPE`: what a draw of their signal counts gathers."""
    out = np.empty(len(c), dtype=SIGNAL_DTYPE)
    out["filled"] = c["outcome"] == "filled"
    out["fill_z"], out["z_obs"] = c["fill_z"], c["z_obs"]
    return out


def _ranges(r2: np.ndarray, judged: Sequence[float]) -> dict[str, np.ndarray]:
    """Which of the scores ``r2`` each measure of `_values` reads: each judged band of T1
    (``over_<lo>``, its `BINS` interval) and each predicted-r2 range of `GATE_RANGES`."""
    out = {f"over_{lo}": (r2 >= lo) & (r2 < BINS[BINS.index(lo) + 1]) for lo in judged}
    out.update({g: (r2 >= lo) & (r2 < hi) for g, (lo, hi) in GATE_RANGES.items()})
    return out


def _values(
    c: np.ndarray, judged: Sequence[float], within: Mapping[str, np.ndarray] | None = None,
) -> dict[str, float | None]:
    """The T measures of the filled, common targets ``c`` (`_derived`): each judged band's
    overstatement (``over_<lo>``), their weighted mean error, median rho, beta slope and both
    interval coverages; None for each that does not exist. Each reads the targets of its
    band or range (``within``, by default `_ranges` of ``c``'s own scores)."""
    r2, imp = c["r2"], c["z_tilde_imp"]
    within = _ranges(r2, judged) if within is None else within
    out: dict[str, float | None] = {}
    sizes = []
    for lo in judged:
        m = within[f"over_{lo}"]
        predicted, achieved = band_r2(r2[m], imp[m], c["z_tilde_obs"][m]) if m.any() else (
            None, float("nan"))
        over = predicted - achieved if predicted is not None and np.isfinite(achieved) else None
        out[f"over_{lo}"] = over
        sizes.append((int(m.sum()), over))
    out["error"] = weighted_error(sizes)
    rho = se_ratio(c["fill_se"], r2, c["se_obs"], c["n_obs"], c["n_ref"])
    beta_imp, beta_obs = c["beta_imp"], c["beta_obs"]
    out["median_rho"] = float(np.median(rho[within["T3"]])) if within["T3"].any() else None
    out["slope"] = beta_summary(beta_imp[within["T4"]], beta_obs[within["T4"]])["slope"]
    for part, key in (("T5_high", "coverage_high"), ("T5_mid", "coverage_mid")):
        m = within[part]
        out[key] = interval_coverage(beta_imp[m], beta_obs[m], c["fill_se"][m])["share"]
    return out


def scheme_measures(
    t: np.ndarray, tol: Tolerances, scheme: str, production_share: Mapping[float, float] | None,
    rng: np.random.Generator | None, required: Collection[float] = (), workers: int = 1,
) -> dict[str, Any]:
    """T1-T5 for one scheme's targets ``t`` (one rule, group and stratum, random blocks):
    the measures on its filled targets at panel MAF from `Tolerances.maf_min`, beta by MAF
    bin over every filled target, and, for the verdict's cell (``rng`` given), an interval
    of each T measure over `Tolerances.bootstrap_draws` cluster-bootstrap draws and whether
    each failure is uncertain.

    Every gate is judged on its own targets only when they are enough (`gate_evidence`):
    each band of T1, and T3, T4 and each part of T5 on its predicted-r2 range
    (`GATE_RANGES`); fewer is inconclusive, never a pass or a fail. In the verdict's cell a
    gate passing at its point estimate is inconclusive unless its interval is `complete`.
    ``required`` names the bands that called for the extension (`band_calibration`).
    ``informative`` counts, by class, the targets that feed a judged gate (`informative`).
    """
    filled = t[t["outcome"] == "filled"]
    c = filled[filled["maf"] >= tol.maf_min]
    r2 = c["r2"]
    clusters = _clusters(c)
    bands = band_calibration(r2, c["z_tilde_imp"], c["z_tilde_obs"], clusters, c["ai"], tol,
                             scheme, production_share,
                             effective_n_ratio(c["code"], c["n_ref"], c["n_obs"]), required)
    judged = [b["lo"] for b in bands["bands"] if b["status"] in ("pass", "fail")]
    point = _values(c, judged)
    beta_imp, beta_obs = c["beta_imp"], c["beta_obs"]
    within = {g: (r2 >= lo) & (r2 < hi) for g, (lo, hi) in GATE_RANGES.items()}
    gates = {g: gate_evidence(clusters[m], c["ai"][m], tol) for g, m in within.items()}
    index = ClusterIndex(clusters)
    keys = [*(f"over_{lo}" for lo in judged), "error", "median_rho", "slope",
            "coverage_high", "coverage_mid"]
    draws = 0 if rng is None else tol.bootstrap_draws
    metrics = _metrics(c) if draws else c
    intervals = cluster_intervals(lambda p: _values(metrics[index.rows(p)], judged), keys,
                                  index.size, draws, rng or np.random.default_rng(0), workers)
    status = {
        "T1": bands["T1"], "T2": bands["T2"],
        "T3": _within(point["median_rho"], tol.se_ratio),
        "T4": _within(point["slope"], tol.beta_slope),
        "T5_high": _within(point["coverage_high"], (tol.coverage_high, 1.0)),
        "T5_mid": _within(point["coverage_mid"], (tol.coverage_mid, 1.0)),
    }
    for g, evidence in gates.items():
        if not evidence["enough"]:
            status[g] = "inconclusive"
    if rng is not None:
        needs = {"T1": [f"over_{lo}" for lo in judged], "T2": ["error"], "T3": ["median_rho"],
                 "T4": ["slope"], "T5_high": ["coverage_high"], "T5_mid": ["coverage_mid"]}
        for g, names in needs.items():
            if status[g] == "pass" and not all(complete(intervals[k]) for k in names):
                status[g] = "inconclusive"
    status["T5"] = worst([status["T5_high"], status["T5_mid"]])
    out = {
        "targets": int(len(t)), "filled": int(len(filled)), "common": int(len(c)),
        "clusters": index.size, "bands": bands["bands"], "extend": bands["extend"],
        "error": bands["error"], "median_rho": point["median_rho"],
        "beta": beta_summary(beta_imp[within["T4"]], beta_obs[within["T4"]]),
        "beta_by_maf": beta_by_maf(filled["beta_imp"], filled["beta_obs"], filled["maf"]),
        "coverage_high": interval_coverage(beta_imp[within["T5_high"]],
                                           beta_obs[within["T5_high"]],
                                           c["fill_se"][within["T5_high"]]),
        "coverage_mid": interval_coverage(beta_imp[within["T5_mid"]],
                                          beta_obs[within["T5_mid"]],
                                          c["fill_se"][within["T5_mid"]]),
        "gates": gates, **status, "intervals": intervals,
        "informative": informative(c, judged, gates),
    }
    out["uncertain"] = _uncertainty(out, intervals, tol, scheme, judged)
    return out


def informative(
    c: np.ndarray, judged: Sequence[float], gates: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """By class, how many of the targets ``c`` (filled, from the MAF floor) feed each gate
    judged on them: T1 (and T2) through a band judged pass or fail (``judged``), and T3, T4
    and each part of T5 through a predicted-r2 range with enough evidence (``gates``);
    ``any``, those feeding at least one. A target in a band reported only, sparse or
    undefined, or in a range too thin to judge, feeds none: it is a prediction, not
    evidence.

    ``estimable``: whether the class's own targets in those gates relate imputed to true
    values at all: an achieved r2 (`squared_correlation`, finite only where every value
    is) in some judged band on at least `MIN_REGRESSION_TARGETS` targets there, or a beta
    slope (`beta_summary`, the same floor) in T4's range when T4 is judged. No threshold
    of its own: a relationship with no residual degree of freedom shows nothing. One
    target, two (whose r2 is 1 whatever their signs), or targets all imputed alike give
    neither, so they feed the pool but show nothing of their class."""
    r2, klass = c["r2"], c["klass"]
    band = {lo: (r2 >= lo) & (r2 < BINS[BINS.index(lo) + 1]) for lo in judged}
    fed = {"T1": np.logical_or.reduce([np.zeros(len(c), dtype=bool), *band.values()])}
    for g, (lo, hi) in GATE_RANGES.items():
        fed[g] = (r2 >= lo) & (r2 < hi) & bool(gates[g]["enough"])
    fed["any"] = np.logical_or.reduce(list(fed.values()))

    def estimable(k: str) -> bool:
        mine = klass == k
        if any(np.sum(m) >= MIN_REGRESSION_TARGETS
               and np.isfinite(squared_correlation(c["z_tilde_imp"][m], c["z_tilde_obs"][m]))
               for m in (mine & b for b in band.values())):
            return True
        m = mine & fed["T4"]
        return beta_summary(c["beta_imp"][m], c["beta_obs"][m])["slope"] is not None

    return {k: {**{g: int(np.sum(m & (klass == k))) for g, m in fed.items()},
                "estimable": estimable(k)}
            for k in ("A", "B", "C")}


def control_contribution(
    t: np.ndarray, tol: Tolerances, scheme: str, full: np.ndarray, cell: Mapping[str, Any]
) -> dict[str, Any]:
    """Class C's `informative` entry for one scheme: its own targets (the corrected rule's,
    random blocks, full N ``full``, filled, from `Tolerances.maf_min`, as the verdict's
    cell reads its own) against the bands and gate ranges the verdict's cell ``cell``
    judges. C is never in that pool; this asks only whether its comparison is estimable
    there, as A's and B's must be (at least `MIN_REGRESSION_TARGETS` targets), so one
    matched control prediction shows nothing of its class. The identity check
    (`control_evidence`) is apart."""
    m = ((t["rule"] == "corrected") & (t["scheme"] == scheme) & (t["block_set"] == "R")
         & (t["klass"] == "C") & full & (t["outcome"] == "filled")
         & (t["maf"] >= tol.maf_min))
    judged = [b["lo"] for b in cell["bands"] if b["status"] in ("pass", "fail")]
    return informative(t[m], judged, cell["gates"])["C"]


def _minus(a: float | None, b: float | None) -> float | None:
    """``a - b``, None where either is."""
    return None if a is None or b is None else a - b


def _within(value: float | None, bounds: tuple[float, float]) -> str:
    if value is None:
        return "absent"
    return "pass" if bounds[0] <= value <= bounds[1] else "fail"


def _uncertainty(
    m: Mapping[str, Any], intervals: Mapping[str, Any], tol: Tolerances, scheme: str,
    judged: Sequence[float],
) -> dict[str, bool | None]:
    """For each failing T measure, whether its interval reaches its pass region (protocol
    §8, `uncertain`); a T with several failing parts is uncertain only if each is."""

    def label(parts: list[bool | None]) -> bool | None:
        return None if not parts or None in parts else all(parts)

    bands = {b["lo"]: b for b in m["bands"]}
    out: dict[str, bool | None] = {}
    if m["T1"] == "fail":
        out["T1"] = label([uncertain(intervals[f"over_{lo}"], -tol.under, bands[lo]["limit"])
                           for lo in judged if bands[lo]["status"] == "fail"])
    if m["T2"] == "fail":
        out["T2"] = uncertain(intervals["error"], None, tol.error[scheme])
    if m["T3"] == "fail":
        out["T3"] = uncertain(intervals["median_rho"], *tol.se_ratio)
    if m["T4"] == "fail":
        out["T4"] = uncertain(intervals["slope"], *tol.beta_slope)
    if m["T5"] == "fail":
        out["T5"] = label([
            uncertain(intervals[key], floor, None)
            for part, key, floor in (("T5_high", "coverage_high", tol.coverage_high),
                                     ("T5_mid", "coverage_mid", tol.coverage_mid))
            if m[part] == "fail"
        ])
    return out


def fill_coverage(t: np.ndarray) -> list[dict[str, Any]]:
    """Each (rule, scheme, block set, class)'s hidden targets by outcome, beside their
    denominator: fill coverage, apart from interval coverage."""
    out = []
    keys = sorted({(str(r["rule"]), str(r["scheme"]), str(r["block_set"]), str(r["klass"]))
                   for r in t})
    for rule, scheme, block_set, klass in keys:
        m = ((t["rule"] == rule) & (t["scheme"] == scheme) & (t["block_set"] == block_set)
             & (t["klass"] == klass))
        counts = {o: int(np.sum(t["outcome"][m] == o)) for o in OUTCOMES}
        if sum(counts.values()) != int(m.sum()):
            raise ValueError(f"{rule} {scheme} {block_set} {klass}: an outcome is unknown")
        out.append({"rule": rule, "scheme": scheme, "block_set": block_set, "class": klass,
                    "targets": int(m.sum()), **counts})
    return out


def signal_summary(
    t: np.ndarray, tol: Tolerances, draws: int, rng: np.random.Generator, workers: int = 1,
) -> dict[str, Any]:
    """Signal errors in every cell (rule, scheme, block set, group, N stratum) of the
    targets at panel MAF from `Tolerances.maf_min`, each with its denominators, and T6 as
    `SIGNAL_POPULATION` defines it, each scheme on its own, with an interval of each
    scheme's false share."""
    common = t[t["maf"] >= tol.maf_min]
    strata = _strata(common, tol)
    counts: dict[str, Any] = {}
    for rule in RULES:
        for scheme in SCHEMES:
            for block_set in ("R", "S"):
                for group, classes in GROUPS.items():
                    for stratum, in_stratum in strata.items():
                        m = ((common["rule"] == rule) & (common["scheme"] == scheme)
                             & (common["block_set"] == block_set)
                             & np.isin(common["klass"], classes) & in_stratum)
                        c = common[m]
                        counts[f"{rule}/{scheme}/{block_set}/{group}/{stratum}"] = signal_counts(
                            c["outcome"] == "filled", c["fill_z"], c["z_obs"], tol)
    verdict_rows: dict[str, Any] = {}
    intervals: dict[str, Any] = {}
    for scheme in SCHEMES:
        m = ((common["rule"] == "corrected") & (common["scheme"] == scheme)
             & np.isin(common["klass"], GROUPS["variable_n"]) & strata["full"])
        c = common[m]
        verdict_rows[scheme] = signal_counts(c["outcome"] == "filled", c["fill_z"],
                                             c["z_obs"], tol)
        index = ClusterIndex(_clusters(c))
        columns = _signal_columns(c) if draws else c

        def share(p: np.ndarray, c: np.ndarray = columns,
                  index: ClusterIndex = index) -> float | None:
            d = c[index.rows(p)]
            v = signal_counts(d["filled"], d["fill_z"], d["z_obs"], tol)
            return v["false_share"]

        intervals[scheme] = cluster_interval(share, index.size, draws, rng, workers)
    t6 = t6_evidence(verdict_rows, tol)
    for scheme, status in t6["by_scheme"].items():
        if status == "pass" and not complete(intervals[scheme]):
            t6["by_scheme"][scheme] = "inconclusive"
    t6["T6"] = worst(t6["by_scheme"].values())
    t6_uncertain = [uncertain(intervals[s], None, tol.false_hit_share)
                    for s, status in t6["by_scheme"].items() if status == "fail"]
    return {
        "population": SIGNAL_POPULATION, "counts": counts,
        "T6": {**t6, "counts": verdict_rows, "false_share_intervals": intervals,
               "uncertain": (None if not t6_uncertain or None in t6_uncertain
                             else all(t6_uncertain))},
    }


#: A target's identity, the same under both rules (the holdouts are identical).
PAIR_KEY = ("scheme", "block_set", "ai", "block_id", "row")
#: The paired accuracy measures, each a difference of `_values` on the same targets.
PAIRED_MEASURES = ("error", "median_rho", "slope", "coverage_high", "coverage_mid")


def paired_rules(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The old and corrected rules' targets, each the other's row for row: the same
    targets (`PAIR_KEY`) in the same order. The two rules hold out the same rows, so any
    target under one rule alone is a harness fault, refused."""
    old, new = (t[t["rule"] == r] for r in RULES)
    old = old[np.argsort(old, order=list(PAIR_KEY), kind="stable")]
    new = new[np.argsort(new, order=list(PAIR_KEY), kind="stable")]
    if len(old) != len(new) or not all(np.array_equal(old[k], new[k]) for k in PAIR_KEY):
        raise ValueError(
            f"the rules hold out different targets ({len(old)} old, {len(new)} corrected): "
            "a paired comparison of different targets is not one"
        )
    return old, new


def _difference(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    """Each key's old, corrected and corrected - old (None where either side has none)."""
    return {k: {"old": old[k], "corrected": new[k], "difference": _minus(new[k], old[k])}
            for k in old}


def paired_summary(
    t: np.ndarray, tol: Tolerances, draws: int, rng: np.random.Generator, workers: int = 1,
) -> dict[str, Any]:
    """Corrected against old on the same targets (protocol §6), by block set, scheme, group
    and N stratum. A target's stratum is its corrected one in both, so a target that a
    changed reference N moves between strata is compared with itself; how many moved, and
    where, is reported (``moved``). In each cell, each rule's fill coverage and signal
    counts (MAF from `Tolerances.maf_min`), and on random blocks the T measures of the
    targets both rules filled, each with its difference. The verdict's cell carries an
    interval of each difference, both rules drawn on the same clusters."""
    t = t[t["maf"] >= tol.maf_min]
    old, new = paired_rules(t)
    before, after = _strata(old, tol), _strata(new, tol)
    moved: dict[str, int] = {}
    for a in before:
        for b in after:
            count = int(np.sum(before[a] & after[b]))
            if a != b and count:
                moved[f"{a}->{b}"] = count
    cells: dict[str, Any] = {}
    for block_set in ("R", "S"):
        for scheme in SCHEMES:
            for group, classes in GROUPS.items():
                for stratum, in_stratum in after.items():
                    m = ((new["block_set"] == block_set) & (new["scheme"] == scheme)
                         & np.isin(new["klass"], classes) & in_stratum)
                    o, n = old[m], new[m]
                    cell: dict[str, Any] = {
                        "targets": int(m.sum()),
                        "fill": _difference(
                            {k: int(np.sum(o["outcome"] == k)) for k in OUTCOMES},
                            {k: int(np.sum(n["outcome"] == k)) for k in OUTCOMES}),
                        "signal": _difference(*(
                            signal_counts(x["outcome"] == "filled", x["fill_z"], x["z_obs"], tol)
                            for x in (o, n))),
                    }
                    if block_set == "R":
                        verdict_cell = (group, stratum) == ("variable_n", "full")
                        cell["accuracy"] = _paired_accuracy(
                            o, n, tol, scheme, draws if verdict_cell else 0, rng, workers)
                    cells[f"{block_set}/{scheme}/{group}/{stratum}"] = cell
    return {"moved": moved, "cells": cells}


def _band(r2: np.ndarray) -> np.ndarray:
    """Each predicted r2's band of `BINS`, by its lower edge."""
    edges = np.asarray(BINS)
    return edges[np.clip(np.searchsorted(edges, r2, side="right") - 1, 0, len(edges) - 2)]


def _band_values(c: np.ndarray) -> dict[str, float | None]:
    """Every measure of one band's targets ``c`` (`_derived`): its mean predicted and its
    achieved r2, overstatement, median rho, beta slope and interval coverage."""
    if not len(c):
        return dict.fromkeys(("predicted", "achieved", "overstatement", "median_rho", "slope",
                              "coverage"))
    predicted, achieved = band_r2(c["r2"], c["z_tilde_imp"], c["z_tilde_obs"])
    found = _finite(achieved)
    rho = se_ratio(c["fill_se"], c["r2"], c["se_obs"], c["n_obs"], c["n_ref"])
    return {"predicted": predicted, "achieved": found,
            "overstatement": None if found is None else predicted - found,
            "median_rho": float(np.median(rho)),
            "slope": beta_summary(c["beta_imp"], c["beta_obs"])["slope"],
            "coverage": interval_coverage(c["beta_imp"], c["beta_obs"], c["fill_se"])["share"]}


def _paired_accuracy(
    old: np.ndarray, new: np.ndarray, tol: Tolerances, scheme: str, draws: int,
    rng: np.random.Generator, workers: int = 1,
) -> dict[str, Any]:
    """The rules compared on the targets both filled, matched by identity (the rows are
    aligned, `paired_rules`), each measure on the targets in its own band or range under
    both rules: a band of `BINS` for the band-by-band comparison and T1, a range of
    `GATE_RANGES` for T3, T4 and each part of T5, apart. A target whose score moves it to
    another band is counted (``moved``, by band) and compared in neither band, so a band's
    difference is never of different targets; crossing a gate's edge inside one band (0.571
    to 0.630 crosses T5's 0.6) keeps it in its band and leaves it out of that gate alone.
    Band by band, every measure under each rule and their difference; then the T measures
    over the bands from 0.5 with enough evidence (`gate_evidence`, the same targets under
    both). With ``draws``, intervals of the T differences, the same clusters drawn for both
    rules."""
    both = (old["outcome"] == "filled") & (new["outcome"] == "filled")
    o, n = old[both], new[both]
    was, now = _band(o["r2"]), _band(n["r2"])
    same = was == now
    moved: dict[str, int] = {}
    for a, b in zip(was[~same], now[~same], strict=True):
        moved[f"{a}->{b}"] = moved.get(f"{a}->{b}", 0) + 1
    bands: dict[str, Any] = {}
    judged = []
    clusters = _clusters(n)
    for lo in BINS[:-1]:
        m = same & (now == lo)
        bands[str(lo)] = {"targets": int(m.sum()),
                          **_difference(_band_values(o[m]), _band_values(n[m]))}
        if lo >= 0.5 and gate_evidence(clusters[m], n["ai"][m], tol)["enough"]:
            judged.append(lo)
    x_in, y_in = _ranges(o["r2"], judged), _ranges(n["r2"], judged)
    common = {k: x_in[k] & y_in[k] for k in x_in}
    a, b = _values(o, judged, common), _values(n, judged, common)
    out: dict[str, Any] = {
        "targets": int(both.sum()), "common": int(same.sum()), "moved": moved,
        "judged_bands": judged, "bands": bands,
        "measures": _difference({k: a[k] for k in PAIRED_MEASURES},
                                {k: b[k] for k in PAIRED_MEASURES}),
    }
    index = ClusterIndex(clusters)
    om, nm = (_metrics(o), _metrics(n)) if draws else (o, n)

    def stat(p: np.ndarray) -> dict[str, float | None]:
        rows = index.rows(p)
        drawn = {k: v[rows] for k, v in common.items()}
        x, y = _values(om[rows], judged, drawn), _values(nm[rows], judged, drawn)
        return {k: _minus(y[k], x[k]) for k in PAIRED_MEASURES}

    out["intervals"] = (cluster_intervals(stat, PAIRED_MEASURES, index.size, draws, rng,
                                          workers) if draws else None)
    return out


def summarize(
    t: np.ndarray, tol: Tolerances, *, production: Mapping[str, Any],
    controls_identical: bool | None, inputs_approved: bool | None,
    ineligible: Sequence[tuple[str, str, str, int, str]], seed: int,
    required_bands: Mapping[str, Collection[float]] | None = None, workers: int = 1,
) -> dict[str, Any]:
    """One ancestry's results, the bootstrap draws across ``workers`` (`cluster_intervals`;
    the result is the one process's).
    - Fill coverage of every target, by outcome with its denominator, and every pair not
      held out, with its reason.
    - The measures of every cell (rule, scheme, group, N stratum) on random blocks; the
      verdict's cell is the corrected rule's variable-N classes at full N, per scheme.
    - Old against corrected on the same targets (`paired_summary`), every cell.
    - Signal errors in every cell, and T6 (`SIGNAL_POPULATION`).
    - By scheme and class, the verdict population's targets feeding each judged gate
      (``contribution``, `informative`): class A, whose reference N changed, and class B,
      whose did not, must each give an estimable comparison in a judged gate in every
      scheme, or the pooled gates say nothing of that class; and class C, the constant-N
      controls, outside the pool, by the same rule on the bands and ranges the verdict
      judges (`control_contribution`), apart from its identity check.
    - The offered verdict, naming its uncertain failures and unmet requirements, and which
      failures the controls share (not N-specific). ``required_bands`` (by scheme) are the
      verdict's bands that called for the extension, required since."""
    rng = np.random.default_rng([seed, 9])
    draws = tol.bootstrap_draws
    t = _derived(t)
    strata = _strata(t, tol)
    measures: dict[str, Any] = {}
    for rule in RULES:
        for scheme in SCHEMES:
            for group, classes in REPORTED.items():
                for stratum, in_stratum in strata.items():
                    m = ((t["rule"] == rule) & (t["scheme"] == scheme)
                         & (t["block_set"] == "R") & np.isin(t["klass"], classes) & in_stratum)
                    verdict_cell = (rule, group, stratum) == ("corrected", "variable_n", "full")
                    measures[f"{rule}/{scheme}/{group}/{stratum}"] = scheme_measures(
                        t[m], tol, scheme, production["share"], rng if verdict_cell else None,
                        (required_bands or {}).get(scheme, ()) if verdict_cell else (), workers)
    paired = paired_summary(t, tol, draws, rng, workers)
    signal = signal_summary(t, tol, draws, rng, workers)
    tests = ("T1", "T2", "T3", "T4", "T5")
    cells = [measures[f"corrected/{s}/variable_n/full"] for s in SCHEMES]
    evidence = {test: worst(c[test] for c in cells) for test in tests}
    evidence["T6"] = signal["T6"]["T6"]
    labels = {test: [c["uncertain"].get(test) for c in cells if c[test] == "fail"]
              for test in tests}
    labels["T6"] = [signal["T6"]["uncertain"]] if evidence["T6"] == "fail" else []
    unsure = [test for test, parts in labels.items() if parts and all(p is True for p in parts)]
    contribution = {s: {**measures[f"corrected/{s}/variable_n/full"]["informative"],
                        "C": control_contribution(t, tol, s, strata["full"],
                                                  measures[f"corrected/{s}/variable_n/full"])}
                    for s in SCHEMES}
    offered = verdict(evidence, controls_identical=controls_identical,
                      inputs_approved=inputs_approved,
                      tolerances_approved=tol.approval["approved"], uncertain=unsure,
                      requirements={f"class_{k.lower()}_informative": all(
                          c[k]["estimable"] for c in contribution.values()) for k in "ABC"})
    controls_fail = {test for test in tests
                     if worst(measures[f"corrected/{s}/controls/full"][test]
                              for s in SCHEMES) == "fail"}
    offered["parts"] = {p: worst(c[p] for c in cells) for p in ("T5_high", "T5_mid")}
    offered["not_n_specific"] = sorted(controls_fail & {
        test for test, status in evidence.items() if status == "fail"})
    return {
        "targets": int(len(t)), "fill_coverage": fill_coverage(t),
        "ineligible_pairs": [
            {"block_id": b, "scheme": s, "analysis": a, "eligible": n, "reason": why}
            for b, s, a, n, why in sorted(ineligible)
        ],
        "measures": measures, "contribution": contribution, "paired": paired,
        "signal": signal,
        "production": {
            "fills": production["fills"],
            "share": None if production["share"] is None
            else {str(k): v for k, v in production["share"].items()},
        },
        "verdict": offered,
    }


def _classes_of(harness: Harness, analyses: Mapping[str, Sequence[str]]) -> dict[int, str]:
    return {harness.analysis_index(a): klass for klass, ids in analyses.items() for a in ids}


def _production_codes(
    runs: Iterable[BlockRun], selected: Collection[int], signal: Mapping[int, Collection[str]],
) -> np.ndarray:
    """The codes of the fills production makes for ``selected`` with every tag, but for
    each Analysis's fills in its own signal blocks (``signal``, by Analysis index): those
    are signal-selected, S's alone, and never weigh a random-block band (an extension
    block can be one, `without_signal`)."""
    parts = []
    for r in runs:
        fills = r.result.fills
        keep = np.isin(fills["analysis_index"], list(selected))
        for ai, blocks in signal.items():
            if r.block.block_id in blocks:
                keep &= fills["analysis_index"] != ai
        parts.append(fills["r2_code"][keep])
    return np.concatenate(parts or [np.empty(0, dtype=np.uint8)])


def _production_share(codes: np.ndarray) -> dict[str, Any]:
    """Each band's share of the fills production makes with every tag (nothing hidden,
    `_production_codes`): how much a sparse band matters (protocol §8). With no fills the
    shares are undefined (None), never 0."""
    if not len(codes):
        return {"fills": 0, "share": None}
    r2 = decode_r2(codes)
    return {"fills": int(len(r2)),
            "share": {lo: float(np.mean((r2 >= lo) & (r2 < hi)))
                      for lo, hi in zip(BINS[:-1], BINS[1:], strict=True)}}


def extension_needed(summary: Mapping[str, Any]) -> bool:
    """Whether R is to be extended once (protocol §8, owner ruling of 17 Dec 2026): when the
    verdict's bands, under either scheme, hold a material sparse or undefined band from 0.5
    (`band_calibration`'s ``extend``), whatever any other band shows."""
    return any(summary["measures"][f"corrected/{s}/variable_n/full"]["extend"]
               for s in SCHEMES)


def triggering_bands(summary: Mapping[str, Any]) -> dict[str, list[float]]:
    """By scheme, the verdict's bands from 0.5 that called for the extension: material and
    sparse or undefined (`band_calibration`). They stay required after it."""
    return {s: [b["lo"] for b in summary["measures"][f"corrected/{s}/variable_n/full"]["bands"]
                if b["lo"] >= 0.5 and b["status"] in ("sparse", "undefined") and b["material"]]
            for s in SCHEMES}


def evaluate_store(
    harness: Harness, store: Mapping[str, Any], tol: Tolerances, *, seed: int,
    inputs_approved: bool, extension_blocks: int,
) -> dict[str, Any]:
    """One Store's holdouts on its random blocks R, under both rules and both schemes, and
    on its signal blocks, summarised. A material sparse band extends R once with the plan's
    predefined blocks E (protocol §8): E alone is run, and summarised with R's evidence,
    the bands that called for it still required. If one is still sparse it stays
    inconclusive. An E short of the protocol's ``extension_blocks`` is not the extension
    the protocol plans: it is not run, and the first summary, inconclusive, stands. A
    control whose answer differs between the rules stops the run (protocol §6)."""
    blocks = store["blocks"]
    if "E" not in blocks:
        raise ValueError(f"{harness.store.label}: the plan names no extension blocks (E)")
    # E's blocks the signal pass reads too are kept as read, through the extension decision.
    shared = set(blocks["E"]) & {b for bs in blocks["S"].values() for b in bs}
    try:
        first = collect_evidence(harness, store, list(blocks["R"]), signal=True,
                                 keep=shared if len(blocks["E"]) == extension_blocks else ())
        out = summarize_evidence(first, tol, seed=seed, inputs_approved=inputs_approved,
                                 required={}, workers=harness.workers)
        needed = extension_needed(out)
        planned = {"blocks": len(blocks["E"]), "planned": extension_blocks}
        if not needed or len(blocks["E"]) != extension_blocks:
            return {**out, "extension": {"needed": needed, "used": False, **planned}}
        required = triggering_bands(out)
        more = collect_evidence(harness, store, list(blocks["E"]), signal=False)
    finally:
        harness.retained.clear()
    out = summarize_evidence(joined(first, more), tol, seed=seed,
                             inputs_approved=inputs_approved, required=required,
                             workers=harness.workers)
    return {**out, "extension": {"needed": True, "used": True, **planned,
                                 "required_bands": required}}


@dataclass
class Evidence:
    """What blocks gave an evaluation: their hidden targets (`TARGET_DTYPE`), the pairs not
    held out, the controls compared by scheme (`control_mismatches`), production's fill
    codes with nothing hidden, and the signal pairs an extension left to S."""

    table: np.ndarray
    ineligible: set[tuple[str, str, str, int, str]]
    compared: dict[str, dict[str, int]]
    production: np.ndarray
    signal_in_extension: int = 0


def joined(a: Evidence, b: Evidence) -> Evidence:
    """``a`` and ``b`` together: their targets, pairs, comparisons and fills."""
    return Evidence(
        np.concatenate([a.table, b.table]), a.ineligible | b.ineligible,
        {s: {k: a.compared[s][k] + b.compared[s][k] for k in a.compared[s]} for s in SCHEMES},
        np.concatenate([a.production, b.production]),
        a.signal_in_extension + b.signal_in_extension,
    )


def collect_evidence(
    harness: Harness, store: Mapping[str, Any], random_blocks: list[str], *, signal: bool,
    keep: Collection[str] = (),
) -> Evidence:
    """``random_blocks`` held out for every selected Analysis under both rules and schemes;
    with ``signal``, each class-A Analysis's signal blocks S too. Without it (the
    extension), an Analysis's targets in one of its own signal blocks are left to S, which
    holds them already (`without_signal`), and so are its full-tag fills there, from the
    production share a sparse band is weighed by (`_production_codes`). The blocks of
    ``keep`` are kept as read for the extension (`Harness.fit_all`)."""
    classes = _classes_of(harness, store["analyses"])
    ids = [a for klass in ("A", "B", "C") for a in store["analyses"][klass]]
    # Every fit asked of these blocks, run at once so each block is read once for all.
    fits: list[Fit] = []

    known = tuple(sorted(classes.items()))

    def asked(analysis_ids: Sequence[str], blocks: Sequence[str], rule: str,
              scheme: str | None, block_set: str | None = None) -> range:
        start = len(fits)
        fits.extend(Fit(tuple(analysis_ids), b, rule, scheme, block_set=block_set,
                        classes=known if block_set else ()) for b in blocks)
        return range(start, len(fits))

    random_fits = {(rule, scheme): asked(ids, random_blocks, rule, scheme, "R")
                   for rule in RULES for scheme in SCHEMES}
    signal_fits = [asked([analysis_id], blocks, rule, scheme, "S")
                   for analysis_id, blocks in store["blocks"]["S"].items() if signal
                   for rule in RULES for scheme in SCHEMES]
    production_fits = asked(ids, random_blocks, "corrected", None)
    done = harness.fit_all(fits, keep)
    runs: dict[tuple[str, str], list[BlockRun]] = {
        key: [done[k] for k in ks] for key, ks in random_fits.items()}
    controls = {ai: klass for ai, klass in classes.items() if klass in ("B", "C")}
    compared: dict[str, dict[str, int]] = {}
    for scheme in SCHEMES:
        bad, compared[scheme] = control_mismatches(runs["old", scheme],
                                                   runs["corrected", scheme], controls)
        if bad:
            raise ValueError(
                f"{harness.store.label}: controls differ between the reference-N rules: "
                f"{bad[:5]}; neither rule changes their N, so the harness is at fault"
            )
    names = {ai: harness.analyses[ai].analysis_id for ai in classes}
    tables = [_assembled(r) for rs in runs.values() for r in rs]
    ineligible = {(r.block.block_id, str(r.scheme), names[ai], n, why)
                  for rs in runs.values() for r in rs for ai, n, why in r.ineligible}
    table = np.concatenate(tables) if tables else np.zeros(0, dtype=TARGET_DTYPE)
    dropped = 0
    if signal:
        parts = [table]
        for ks in signal_fits:
            for r in (done[k] for k in ks):
                parts.append(_assembled(r))
                ineligible |= {(r.block.block_id, str(r.scheme), names[ai], n, why)
                               for ai, n, why in r.ineligible}
        table = np.concatenate(parts)
    signal_pairs = {harness.analysis_index(a): b for a, b in store["blocks"]["S"].items()}
    if not signal:
        table, dropped = without_signal(table, signal_pairs)
    production = _production_codes((done[k] for k in production_fits), set(classes),
                                   signal_pairs)
    return Evidence(table, ineligible, compared, production, dropped)


def _assembled(run: BlockRun) -> np.ndarray:
    """``run``'s targets, as its worker assembled them (`Fit.block_set`)."""
    if run.targets is None:
        raise ValueError(f"{run.block.block_id}: a run's targets were not assembled")
    return run.targets


def summarize_evidence(
    evidence: Evidence, tol: Tolerances, *, seed: int, inputs_approved: bool,
    required: Mapping[str, Collection[float]], workers: int = 1,
) -> dict[str, Any]:
    """`summarize` of ``evidence``, with its control comparisons."""
    out = summarize(
        evidence.table, tol, production=_production_share(evidence.production),
        controls_identical=control_evidence(evidence.compared),
        inputs_approved=inputs_approved, ineligible=sorted(evidence.ineligible), seed=seed,
        required_bands=required, workers=workers,
    )
    return {**out, "controls_compared": evidence.compared,
            "signal_in_extension": evidence.signal_in_extension}


def without_signal(
    table: np.ndarray, signal: Mapping[int, Sequence[str]]
) -> tuple[np.ndarray, int]:
    """``table`` without each Analysis's targets in its own signal blocks (``signal``, by
    Analysis index): signal-selected, they are S's alone and never random-block evidence;
    and how many were left out."""
    mine = np.zeros(len(table), dtype=bool)
    for ai, blocks in signal.items():
        mine |= (table["ai"] == ai) & np.isin(table["block_id"], list(blocks))
    return table[~mine], int(mine.sum())


def gate_sensitivity(
    harness: Harness, classes: Mapping[str, Sequence[str]], block_ids: Sequence[str],
    scales: Sequence[float],
) -> dict[str, Any]:
    """Z2 of protocol §9, apart from accuracy: each pair's gate r with every observed z
    multiplied by each scale (corrected rule, nothing hidden), by class: how many pairs'
    gate decisions differ from scale 1, the change in r from scale 1 (its median, over
    pairs where both exist), and the pairs with no r."""
    if 1.0 not in scales:
        raise ValueError("the scales must include 1, the approved model")
    ids = [a for klass in ("A", "B", "C") for a in classes.get(klass, ())]
    klass_of = {harness.analysis_index(a): k for k, members in classes.items() for a in members}
    # Every scale's fits at once, so each block is read once for all of them.
    done = harness.fit_all([Fit(tuple(ids), b, "corrected", None, c)
                            for c in scales for b in block_ids])
    r: dict[float, dict[tuple[str, int], float | None]] = {}
    for j, c in enumerate(scales):
        r[c] = {
            (run.block.block_id, q.analysis_index): q.pearson_r
            for run in done[j * len(block_ids):(j + 1) * len(block_ids)]
            for q in run.result.quality_rows
        }

    def value(v: float | None) -> float | None:
        """A gate r that exists: None for none or NaN."""
        return v if v is not None and np.isfinite(v) else None

    def accepted(v: float | None) -> bool:
        r_value = value(v)
        return r_value is not None and r_value >= harness.store.min_cor

    base = r[1.0]
    by_class: dict[str, Any] = {}
    for klass in sorted(set(klass_of.values())):
        pairs = [k for k in base if klass_of[k[1]] == klass]
        by_scale = {}
        for c in scales:
            deltas = []
            for k in pairs:
                now, then = value(r[c][k]), value(base[k])
                if now is not None and then is not None:
                    deltas.append(now - then)
            by_scale[str(c)] = {
                "pairs": len(pairs),
                "accepted": sum(accepted(r[c][k]) for k in pairs),
                "undefined_r": sum(value(r[c][k]) is None for k in pairs),
                "flips_from_1": sum(accepted(r[c][k]) != accepted(base[k]) for k in pairs),
                "median_change_in_r": float(np.median(deltas)) if deltas else None,
                "change_undefined": len(pairs) - len(deltas),
            }
        by_class[klass] = by_scale
    return {"pairs": len(base), "by_class": by_class,
            "status": "z-scale sensitivity: not an accuracy result (protocol §9)"}


def refit_probe(
    path: Path, reference_ns: Sequence[float], scales: Sequence[float], weight_n: float
) -> list[float]:
    """Z1 of protocol §9: one dumped fit input (``z``, ``n``, ``vectors``, ``values``) refit as
    `dryrun/587-refn/refit.py` did, z~ and the weights by production's `_ReferenceScale`.
    The gate r at each reference N; at each scale of z with the weights fixed at
    ``weight_n``'s; and unweighted."""
    d = np.load(path, allow_pickle=False)
    z, n, vectors, values = d["z"], d["n"], d["vectors"], d["values"]
    placeholder = np.zeros(len(z))
    observed = _Observed(z, placeholder, placeholder, np.arange(len(z)))
    out = []
    for ref in reference_ns:
        scale = _ReferenceScale.of(observed, float(ref), n)
        out.append(impute_z_block(scale.z, vectors, values, min_cor=0.0,
                                  sample_weight=scale.weights)[1])
    fixed = _ReferenceScale.of(observed, float(weight_n), n).weights
    for c in scales:
        out.append(impute_z_block(z * c, vectors, values, min_cor=0.0, sample_weight=fixed)[1])
    out.append(impute_z_block(z, vectors, values, min_cor=0.0)[1])
    return [float(v) for v in out]


# ── The AFR regression (protocol §9 Z1 and Z3): replayed, never a verdict ──────────────

#: What every replay result says of itself.
REPLAY_STATUS = ("sensitivity, outcome-selected (protocol §9): it reproduces or explains the "
                 "AFR regression and is never a verdict or accuracy evidence")


def probe_refits(
    probe: Path, expected: Path, reference_ns: Sequence[float], weight_n: float,
    scales: Sequence[float],
) -> dict[str, Any]:
    """Z1's refits: each dumped fit input under ``probe`` (`refit_probe`) against the table
    `dryrun/587-refn/refit.py` printed (``expected``: per line the dump's name, its tags,
    its components, then r at each reference N, at each scale and unweighted), to its 3
    decimals. A dump or a line missing from the other side is a mismatch, recorded with
    both sides, an undefined r (the table's nan) as None, so a failed comparison is
    written too. Each dump's own refits (``refits``, None for no r), at ``reference_ns``
    first, are what `reproduced` reconciles with the r replayed on the dump's block."""
    table = {}
    for line in Path(expected).read_text().splitlines():
        if line.strip():
            name, tags, components, *values = line.split()
            table[name] = (int(tags), int(components), [float(v) for v in values])
    mismatched: list[dict[str, Any]] = []
    refits: dict[str, list[float | None]] = {}
    dumps = sorted(Path(probe).glob("*.npz"))
    for path in dumps:
        name = path.stem
        d = np.load(path, allow_pickle=False)
        ours = (int(np.isfinite(d["z"]).sum()), int(d["vectors"].shape[1]),
                [round(v, 3) for v in refit_probe(path, reference_ns, scales, weight_n)])
        theirs = table.pop(name, None)
        same = theirs is not None and ours[:2] == theirs[:2] and len(ours[2]) == len(
            theirs[2]) and all(a == b or (np.isnan(a) and np.isnan(b))
                               for a, b in zip(ours[2], theirs[2], strict=True))
        refits[name] = [_finite(v) for v in ours[2]]
        if not same:
            mismatched.append({"dump": name, "ours": [*ours[:2], refits[name]],
                               "expected": _table_row(theirs)})
    mismatched += [{"dump": name, "ours": None, "expected": _table_row(row)}
                   for name, row in table.items()]
    return {"dumps": len(dumps), "mismatched": mismatched, "reproduced": bool(dumps)
            and not mismatched, "reference_ns": [float(v) for v in reference_ns],
            "refits": refits}


def _table_row(row: tuple[int, int, list[float]] | None) -> list[Any] | None:
    """A refit table's line (tags, components, each r) for a strict JSON record: an
    undefined r (nan) is None."""
    return None if row is None else [row[0], row[1], [_finite(v) for v in row[2]]]


def production_quality(completed: Path) -> dict[tuple[str, str], tuple[float | None, int]]:
    """A completed release's `completion_quality`: each (Analysis id, block)'s r (None for
    none) and imputed count, read by the release index's own reads."""
    root = Path(completed)
    release = open_store(root)
    dense = (dense_component_path(root)
             if release.manifest.primary_layout is PrimaryStorageLayout.HYBRID else root)
    ids = [a.analysis_id for a in read_analysis_records(open_store(dense).analyses_path)]
    with ReleaseIndex(dense) as index:
        _, rows = index.completion_quality_copy()
        counts = index.completion_quality(QUALITY_COUNTS)
    # `SELECT *` follows the schema's column order: analysis, block, r, imputed (schema.py).
    out = {(ids[int(r[0])], str(r[1])): (None if r[2] is None else float(r[2]), int(r[3]))
           for r in rows}
    if {(ids[int(c[0])], str(c[1])): int(c[2]) for c in counts} != {
            k: v[1] for k, v in out.items()}:
        raise ValueError(f"{completed}: completion_quality's columns are not in schema order")
    return out


def _r_value(r: float | None) -> float | None:
    return r if r is not None and np.isfinite(r) else None


def gate_changes(
    old: Mapping[str, float | None], new: Mapping[str, float | None], min_cor: float
) -> dict[str, list[str]]:
    """Each block of an Analysis by what the corrected rule did to its gate: ``rejected``
    (old r passed, corrected r is under the gate), ``undefined_r`` (old r passed, corrected
    r none), ``admitted`` (old r did not pass, corrected r does), and ``unchanged``: the
    gate's decision the same, a block without r or under the gate under both rules
    included. Only the first two can lose old-rule fills, and do only where the old rule
    imputed some (`loss_population`, protocol §9, Z3)."""
    out: dict[str, list[str]] = {"rejected": [], "undefined_r": [], "admitted": [],
                                 "unchanged": []}
    for block in sorted(set(old) | set(new)):
        a, b = _r_value(old.get(block)), _r_value(new.get(block))
        passed_old = a is not None and a >= min_cor
        if passed_old and b is None:
            out["undefined_r"].append(block)
        elif passed_old and b is not None and b < min_cor:
            out["rejected"].append(block)
        elif not passed_old and b is not None and b >= min_cor:
            out["admitted"].append(block)
        else:
            out["unchanged"].append(block)
    return out


def _complete(side: Mapping[str, Any]) -> bool:
    """Whether one side of a stored difference (`compare_fills`' attribution) is attributed
    whole: no cell unassigned, ambiguous or unexamined."""
    return side["unassigned"] == 0 and side["ambiguous"] == 0 and side["unexamined"] == 0


def _unresolved(side: Mapping[str, Any]) -> list[str]:
    """The blocks one side of a stored difference cannot say are without a share of it:
    the candidates of its ambiguous and unexamined cells, and the blocks that can hold an
    unassigned one (``possible``)."""
    return sorted({b for part in ("candidates", "possible")
                   for b, n in side[part].items() if n > 0})


def _unattributed(side: Mapping[str, Any]) -> dict[str, Any]:
    """What one side of a stored difference leaves unattributed, as `loss_population` and
    `loss_holdouts` report it: its counts, candidates, possible owners and examples."""
    return {"unassigned": side["unassigned"], "ambiguous": side["ambiguous"],
            "unexamined": side["unexamined"],
            "candidates": dict(sorted(side["candidates"].items())),
            "possible": dict(sorted(side["possible"].items())),
            "examples": list(side["examples"])}


def loss_population(
    changes: Mapping[str, Sequence[str]], lost: Mapping[str, Any]
) -> dict[str, Any]:
    """The blocks of an Analysis whose old-rule fills the corrected rule lost (protocol §9,
    Z1's loss and Z3's population): its gate failed under the corrected rule (``changes``'
    ``rejected`` and ``undefined_r``, `gate_changes`) and stored fills of the old rule's
    release that the corrected rule's does not hold were filled there (``lost``, the loss
    side of `stored_fills`' attribution), with those counts. A gate change that lost no
    stored fill (``zero_loss``: no old fill, the candidates under the MAF floor, or only
    attempts a crossover overwrote, spec §12) is reported apart, never in the loss; so is
    a stored loss on a block whose gate did not fail (``lost_elsewhere``).

    A lost cell two replayed blocks filled (spec §12: agreeing fills of overlapping blocks
    are one stored cell), or one an attempted block that was not replayed could have filled
    (``unexamined``, `plausible_holders`), has no owner here: each candidate block is
    ``unresolved``, never ``zero_loss``, and no owner is chosen. So is a block that can
    hold a lost cell no replayed block filled (``possible``): its zero is not established.
    With any such cell the population is incomplete (``loss_complete`` false;
    ``unattributed`` says why, with counts, candidates and examples), and nothing reads it
    as a result (`loss_holdouts`, `reproduced`)."""
    failed = {kind: list(changes[kind]) for kind in ("rejected", "undefined_r")}
    counted = {b: int(n) for b, n in sorted(lost["blocks"].items()) if n > 0}
    unresolved = _unresolved(lost)
    return {
        "lost": {kind: [b for b in blocks if b in counted] for kind, blocks in failed.items()},
        "lost_cells": counted,
        "lost_elsewhere": sorted(b for b in counted
                                 if not any(b in blocks for blocks in failed.values())),
        "zero_loss": sorted(b for blocks in failed.values() for b in blocks
                            if b not in counted and b not in unresolved),
        "unresolved": unresolved,
        "loss_complete": _complete(lost),
        "unattributed": _unattributed(lost),
    }


def gain_population(
    changes: Mapping[str, Sequence[str]], gained: Mapping[str, Any]
) -> dict[str, Any]:
    """The blocks of an Analysis that gained fills (protocol §9: the regression "gained
    none"): those whose corrected-rule replay filled a stored fill of the corrected rule's
    release that the old rule's does not hold (``gained``, the gain side of `stored_fills`'
    attribution), whatever their gate did. An opening that gained nothing (``changes``'
    ``admitted``, `gate_changes`, with no such fill: the candidates under the MAF floor) is
    reported apart (``zero_gain``), never a gain. The candidates of a gained cell two
    blocks filled, or an unreplayed block could have, and the blocks that can hold a gained
    cell no block filled, are ``gain_unresolved``; with any such cell the gains are
    incomplete (``gain_complete`` false)."""
    won = sorted(b for b, n in gained["blocks"].items() if n > 0)
    unresolved = _unresolved(gained)
    return {"gained": won,
            "zero_gain": sorted(b for b in changes["admitted"]
                                if b not in won and b not in unresolved),
            "gain_unresolved": unresolved, "gain_complete": _complete(gained)}


def loss_holdouts(
    harness: Harness, analysis_id: str, population: Mapping[str, Any], tol: Tolerances,
) -> dict[str, Any]:
    """Z3 on an Analysis's loss population (`loss_population`): its holdouts on the blocks
    that lost stored fills (`rejected_block_holdouts`), only once that population is
    complete. An incomplete one is withheld, no block read: what it lacks is reported in
    its place (the unresolved blocks, unassigned, ambiguous and unexamined counts,
    candidates, possible owners and examples), since holdouts on part of the population
    would understate it."""
    if not population["loss_complete"]:
        return {"withheld": "the loss population is incomplete: a stored loss is unassigned, "
                            "ambiguous between blocks or could be filled by a block not "
                            "replayed, so Z3 is not run",
                "unresolved": list(population["unresolved"]), **population["unattributed"]}
    return rejected_block_holdouts(harness, analysis_id, population["lost"], tol)


def plausible_holders(
    replayed: Collection[str], attempted: Collection[str], gate_changed: Iterable[str],
    blocks_on: Callable[[str], Sequence[str]], fillable: Callable[[str], np.ndarray],
) -> dict[str, np.ndarray]:
    """Each block that could have filled a cell of one Analysis's stored difference, with
    the keys it can fill (``fillable``, `Harness.fillable`), for `compare_fills`: the
    ``replayed`` blocks the Analysis attempted (``attempted``: a `completion_quality` row
    with imputed attempts under either rule); every other attempted block on their
    chromosomes (``blocks_on``) that can fill a key a replayed block can, since an
    overlapping block (spec §12) can have filled the same cell, or dropped it by
    disagreeing, whatever its attempt count did; and the attempted blocks whose gate
    changed (``gate_changed``). A block the Analysis attempted nothing in filled nothing, so
    owns nothing. A cell held by none of them that a replay did not fill is unassigned."""
    held = set(attempted)
    out = {b: fillable(b) for b in sorted(replayed) if b in held}
    for chrom in sorted({b.split("/", 1)[0] for b in replayed}):
        mine = [fillable(b) for b in replayed if b.split("/", 1)[0] == chrom]
        keys = np.concatenate(mine) if mine else np.empty(0, dtype="S1")
        for block in blocks_on(chrom):
            if block in held and block not in replayed and np.isin(fillable(block), keys).any():
                out[block] = fillable(block)
    for block in sorted(set(gate_changed) & held):
        out.setdefault(block, fillable(block))
    return dict(sorted(out.items()))


#: What the replayed Analysis's and the controls' codes do on the control blocks (protocol
#: §9, Z1): "should rise for GCST90239668 and be identical for GCST90239674".
CONTROL_EXPECTED = {"analysis": "rose", "control": "identical"}


def quality_reconciliation(
    harness: Harness, analysis: str, controls: Sequence[str], completed: Mapping[str, Path],
    control_blocks: Sequence[str],
) -> dict[str, Any]:
    """Z1's second part: the public completion of ``analysis`` and ``controls`` with nothing
    hidden, under each rule, against that rule's completed release (``completed``), block
    for block: r and imputed count must be the release's (`compare_quality`). The blocks
    are those whose imputed count differs between the two releases for any of them (the AFR
    comparison's 18; r moves on every block of a rescaled Analysis), and the
    ``control_blocks`` (protocol §9: "18 + 3 blocks"). Also the releases' own account: each
    Analysis's blocks by gate change (`gate_changes`), those that lost stored fills
    (`loss_population`) and those that gained them (`gain_population`), each stored fill
    lost or gained attributed by variant identity to the block whose replay filled it,
    under the old rule or the corrected, and only where no attempted block that was not
    replayed could have filled it (`plausible_holders`; those blocks are named,
    ``unexamined_blocks``, and a cell they could fill is unexamined, never owned); the
    blocks whose count changed and its attempts under each rule, by block and in all
    (``attempts``, ``attempted``: `completion_quality`'s counts, a diagnostic, since a
    crossover can overwrite an attempt, spec §12); each Analysis's stored fills under both
    rules by variant identity, with that attribution (``stored``, `stored_fills`); on every
    block replayed whether each pair's codes rose, fell or stayed, target by target
    (`code_change`); by control block, each Analysis's codes; and each Analysis's replayed
    r by rule and block (``replayed``) beside its reference N under each rule. Whether that
    is the regression observed is `reproduced`'s."""
    analysis_ids = [analysis, *controls]
    quality = {rule: production_quality(completed[rule]) for rule in RULES}

    def counted(name: str) -> list[str]:
        keys = {b for (a, b) in (*quality["old"], *quality["corrected"]) if a == name}
        return sorted(b for b in keys if _count(quality["old"], name, b)
                      != _count(quality["corrected"], name, b))

    changed = sorted({b for name in analysis_ids for b in counted(name)})
    blocks = sorted(set(changed) | set(control_blocks))
    ours: dict[tuple[str, str, str], tuple[float | None, int]] = {}
    fills: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    replayed_keys: dict[str, dict[str, dict[str, np.ndarray]]] = {
        name: {rule: {} for rule in RULES} for name in analysis_ids}
    for rule in RULES:
        for run in harness.complete(analysis_ids, blocks, rule, None):
            for q in run.result.quality_rows:
                name = harness.analyses[q.analysis_index].analysis_id
                ours[rule, name, run.block.block_id] = (_r_value(q.pearson_r), int(q.n_imputed))
                mine = run.result.fills[run.result.fills["analysis_index"] == q.analysis_index]
                fills.setdefault((name, run.block.block_id), {})[rule] = mine
                if name in replayed_keys:
                    replayed_keys[name][rule][run.block.block_id] = fill_keys(run.block, mine)
    theirs = {(rule, a, b): q for rule in RULES for (a, b), q in quality[rule].items()}
    expected = [(rule, a, b) for rule in RULES for a in analysis_ids for b in blocks]
    compared = compare_quality(ours, theirs, expected)
    codes = {f"{a}|{b}": code_change(f["old"], f["corrected"])
             for (a, b), f in sorted(fills.items())}
    outcomes = {b: {a: codes.get(f"{a}|{b}") for a in analysis_ids} for b in control_blocks}
    changes, holders = {}, {}
    for name in analysis_ids:
        r = {rule: {b: q[0] for (a, b), q in quality[rule].items() if a == name}
             for rule in RULES}
        changes[name] = gate_changes(r["old"], r["corrected"], harness.store.min_cor)
        tried = {b for rule in RULES for (a, b), q in quality[rule].items()
                 if a == name and q[1] > 0}
        moved = [b for kind in ("rejected", "undefined_r", "admitted")
                 for b in changes[name][kind]]
        holders[name] = plausible_holders(blocks, tried, moved, harness.chromosome_block_ids,
                                          harness.fillable)
    stored = stored_fills(completed["old"], completed["corrected"], analysis_ids, replayed_keys,
                          holders)
    account = {}
    for name in analysis_ids:
        attempted = {rule: sum(q[1] for (a, _), q in quality[rule].items() if a == name)
                     for rule in RULES}
        attributed = stored[name]["attribution"]
        account[name] = {
            "blocks": changes[name],
            **loss_population(changes[name], attributed["lost"]),
            **gain_population(changes[name], attributed["gained"]),
            "unexamined_blocks": sorted(set(holders[name]) - set(blocks)),
            "attempts": {b: {rule: _count(quality[rule], name, b) for rule in RULES}
                         for b in counted(name)},
            "attempted": {**attempted,
                          "difference": attempted["corrected"] - attempted["old"]},
            "count_changed": counted(name),
        }
    replayed = {name: {rule: {b: ours[rule, name, b][0] for b in blocks
                              if (rule, name, b) in ours} for rule in RULES}
                for name in analysis_ids}
    reference_n = {name: {rule: harness.plans[rule].reference_n.sizes.get(
                              harness.analysis_index(name)) for rule in RULES}
                   for name in analysis_ids}
    return {"blocks": blocks, "changed": changed, **compared, "releases": account,
            "stored": stored, "codes": codes, "control_outcomes": outcomes, "replayed": replayed,
            "reference_n": reference_n}


def _count(quality: Mapping[tuple[str, str], tuple[float | None, int]], analysis: str,
           block: str) -> int:
    """A release's imputed count of one pair; a pair it records no row of imputed none."""
    return quality.get((analysis, block), (None, 0))[1]


#: How many cells of each side of a stored-fill difference a record names, beside its count.
FILL_EXAMPLES = 20
#: A cell's place in the variant order: its chromosome's rank (`chromosome_rank`) times
#: this, plus its position, which every assembly keeps below it.
_RANK_STRIDE = 2**32


def _completed_component(
    path: Path, analyses: Sequence[str]
) -> tuple[OpenGWASDBStore, dict[str, int]]:
    """The component of the release at ``path`` holding its imputed cells, and each of
    ``analyses``' columns there: a Dense release itself, or a Hybrid's Dense Component (its
    Overflow is observed by construction, ADR 0026, and a crossover is an observation).
    Refused (`PlanRefused`): a release not Reference-Completed, any other layout, or one
    without one of ``analyses``, never read as holding no fills."""
    store = open_store(path)
    if store.manifest.completion_state is not CompletionState.REFERENCE_COMPLETED:
        raise PlanRefused(f"{path}: not Reference-Completed, so it holds no stored fills")
    layout = store.manifest.primary_layout
    if layout is PrimaryStorageLayout.HYBRID:
        store = store.dense_component()
    elif layout is not PrimaryStorageLayout.DENSE:
        raise PlanRefused(f"{path}: a {layout.value} release's stored fills are not read here")
    ids = [a.analysis_id for a in read_analysis_records(store.analyses_path)]
    absent = [a for a in analyses if a not in ids]
    if absent:
        raise PlanRefused(f"{path}: holds no Analysis {', '.join(absent)}")
    return store, {a: ids.index(a) for a in analyses}


def imputed_cells(
    reader: DenseGridReader, axis: AnyVariantAxis, column: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The cells a completed component holds imputed in Analysis ``column``, a window of
    its Association Reader (``reader``) at a time (`DenseGridReader.windows`): per window,
    each cell's place in the variant order (`_RANK_STRIDE`) and its canonical identity as
    bytes, the CPRA (the ALID before 0.4.0), named by the release's own Variant Axis
    (``axis``). Only a window is held at once."""
    for window in reader.windows(Cells.analysis(column), expect_spaces=reader.spaces):
        found = reader.read(window, expect_spaces=reader.spaces)
        rows = np.asarray(found.variant_index, dtype=np.int64)[found.status == Status.IMPUTED]
        if not len(rows):
            continue
        ident = axis.identity_by_indices(rows, expect_space=reader.spaces.variant)
        key = ident["cpra"] if "cpra" in ident else ident["alid"]
        rank = np.array([chromosome_rank(str(c)) for c in ident["chromosome"]], dtype=np.int64)
        yield (rank * _RANK_STRIDE + np.asarray(ident["position"], dtype=np.int64),
               np.asarray([str(k) for k in key], dtype="S"))


def fill_keys(block: LDBlock, fills: np.ndarray) -> np.ndarray:
    """The canonical identity (`LDBlock.alids`: the CPRA, the ALID before 0.4.0) of each of a
    block's ``fills``, as bytes, the key `imputed_cells` gives a stored cell. A fill at a
    row the panel names nothing is refused: it could be attributed to no stored cell."""
    keys = [block.alids[int(i)] for i in fills["local_index"]]
    if any(k is None for k in keys):
        raise ValueError(f"LD block {block.block_id}: a fill at a row with no variant identity")
    return np.asarray(keys, dtype="S") if keys else np.empty(0, dtype="S1")


class _Replayed:
    """One rule's replayed fills of one Analysis by canonical identity (`compare_fills`):
    the block each key was filled in (-1 where two blocks filled it: ambiguous), and
    whether that rule's release holds it imputed; beside them the blocks that could have
    filled a cell (``holders``, `plausible_holders`), by the keys each can fill."""

    def __init__(self, by_block: Mapping[str, np.ndarray],
                 holders: Mapping[str, np.ndarray]) -> None:
        self.holders = {b: np.asarray(k, dtype="S") for b, k in sorted(holders.items())}
        self.names = sorted(by_block)
        self.by_block = {b: np.asarray(by_block[b], dtype="S") for b in self.names}
        parts = [self.by_block[b] for b in self.names]
        keys = np.concatenate(parts) if parts else np.empty(0, dtype="S1")
        owner = np.repeat(np.arange(len(parts)), [len(k) for k in parts])
        self.keys, first, count = np.unique(keys, return_index=True, return_counts=True)
        self.owner = np.where(count == 1, owner[first], -1)
        self.held = np.zeros(len(self.keys), dtype=bool)

    def find(self, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each of ``cells``' place among the keys, and whether it is one."""
        if not len(self.keys) or not len(cells):
            return np.zeros(len(cells), dtype=np.int64), np.zeros(len(cells), dtype=bool)
        common = np.promote_types(self.keys.dtype, cells.dtype)
        at = np.minimum(np.searchsorted(self.keys.astype(common), cells.astype(common)),
                        len(self.keys) - 1)
        return at, self.keys[at] == cells

    def attribute(self, record: dict[str, Any], cells: np.ndarray) -> None:
        """Add ``cells`` to ``record``: each to the block that filled it, else counted
        ``ambiguous`` (two did), ``unexamined`` (a plausible holder that was not replayed
        can fill it, whoever else did) or ``unassigned`` (no replayed block filled it). The
        blocks that filled an ambiguous or unexamined cell, and the unreplayed holders of
        an unexamined one, are counted among its ``candidates``, no owner chosen. The
        replayed holders of a cell no replay filled are counted among its ``possible``
        owners, whether it is unassigned or, as an unreplayed block can also hold it,
        unexamined: that it is unexamined never clears them. The first `FILL_EXAMPLES` of
        those cells are named."""
        at, hit = self.find(cells)
        # Unassigned first: owners are read only at a match, so an empty side is never
        # indexed.
        owner = np.full(len(cells), -2, dtype=np.int64)
        owner[hit] = self.owner[at[hit]]
        unmatched = owner == -2  # kept apart: an unexamined cell may also be unmatched
        within = {b: np.isin(cells, k) for b, k in self.holders.items()} if len(cells) else {}
        for name, inside in within.items():
            if name not in self.by_block:
                owner[inside] = -3
        for k in np.unique(owner[owner >= 0]).tolist():
            name = self.names[k]
            record["blocks"][name] = record["blocks"].get(name, 0) + int(np.sum(owner == k))
        record["unassigned"] += int(np.sum(owner == -2))
        record["ambiguous"] += int(np.sum(owner == -1))
        record["unexamined"] += int(np.sum(owner == -3))
        open_ = (owner == -1) | (owner == -3)
        tally = {"candidates": {b: int(np.isin(cells[open_], k).sum())
                                for b, k in self.by_block.items()},
                 "possible": {}}
        for name, inside in within.items():
            if name not in self.by_block:
                tally["candidates"][name] = int(np.sum(inside & (owner == -3)))
            else:
                tally["possible"][name] = int(np.sum(inside & unmatched))
        for part, counts in tally.items():
            for name, n in counts.items():
                if n:
                    record[part][name] = record[part].get(name, 0) + n
        room = FILL_EXAMPLES - len(record["examples"])
        record["examples"] += [c.decode() for c in cells[owner < 0][:room]]

    def hold(self, cells: np.ndarray) -> None:
        """Mark the replayed keys among ``cells``, a stretch the release holds imputed."""
        at, hit = self.find(cells)
        self.held[at[hit]] = True

    def not_held(self) -> tuple[dict[str, int], np.ndarray]:
        """By block, the replayed fills the release does not hold imputed, and those keys."""
        missing = self.keys[~self.held]
        counts = {b: int(np.isin(k, missing).sum()) for b, k in self.by_block.items()}
        return {b: n for b, n in counts.items() if n}, missing


def compare_fills(
    old: Iterable[tuple[np.ndarray, np.ndarray]], new: Iterable[tuple[np.ndarray, np.ndarray]],
    replayed: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    holders: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Two releases' stored imputed cells of one Analysis (each as `imputed_cells` streams
    them, in variant order, windows of its own) compared by canonical identity, never by
    row or block: how many each holds, the old ones the corrected still holds
    (``retained``), those it lost and those it gained, with the first `FILL_EXAMPLES` of
    each. A cell is compared once both streams have passed its place, so only the cells
    between their fronts are held. Refused (`PlanRefused`): a stream out of variant order
    or holding a key twice.

    With ``replayed`` (by rule, each block's replayed fills as `fill_keys` gives them) and
    ``holders`` (the blocks that could have filled a cell, `plausible_holders`; required
    with it, since a replay alone cannot say no other block filled a cell), the
    difference is also attributed (``attribution``): each lost cell to the block whose
    old-rule replay filled it and each gained cell to the corrected rule's, else counted
    unassigned, ambiguous or unexamined and named (`_Replayed.attribute`); and, by rule
    and block, the
    replayed fills that rule's release does not hold imputed (``not_held``: overwritten by
    a crossover's observation, or held missing, spec §12), the first `FILL_EXAMPLES` named.
    Only the replayed keys are kept beside the stream."""
    if replayed is not None and holders is None:
        raise ValueError("a replay's attribution needs the plausible owners of its cells "
                         "(plausible_holders), never the replayed blocks alone")
    owners = None if replayed is None or holders is None else {
        rule: _Replayed(replayed[rule], holders) for rule in RULES}
    streams = [iter(old), iter(new)]
    loc = [np.empty(0, dtype=np.int64)] * 2
    key = [np.empty(0, dtype="S1")] * 2
    front, live = [-1, -1], [True, True]
    out: dict[str, Any] = dict.fromkeys(("old", "corrected", "retained", "lost", "gained"), 0)
    out |= {"lost_examples": [], "gained_examples": []}
    if owners is not None:
        out["attribution"] = {side: {"blocks": {}, "unassigned": 0, "ambiguous": 0,
                                     "unexamined": 0, "examples": [], "candidates": {},
                                     "possible": {}}
                             for side in ("lost", "gained")}
    end = np.iinfo(np.int64).max
    while any(live):
        k = min((i for i in (0, 1) if live[i]), key=lambda i: front[i])
        chunk = next(streams[k], None)
        if chunk is None:
            live[k] = False
        elif len(chunk[0]):
            at, keys = chunk
            if at[0] < front[k] or np.any(np.diff(at) < 0):
                raise PlanRefused("a release's stored fills are not in variant order")
            front[k] = int(at[-1])
            loc[k], key[k] = np.concatenate([loc[k], at]), np.concatenate([key[k], keys])
        safe = min(front[i] if live[i] else end for i in (0, 1))
        cut = [int(np.searchsorted(loc[i], safe, side="left")) if safe < end else len(loc[i])
               for i in (0, 1)]
        _tally_fills(out, key[0][:cut[0]], key[1][:cut[1]], owners)
        loc = [loc[i][cut[i]:] for i in (0, 1)]
        key = [key[i][cut[i]:] for i in (0, 1)]
    if owners is not None:
        not_held = {rule: owners[rule].not_held() for rule in RULES}
        named = np.unique(np.concatenate([keys for _, keys in not_held.values()]))
        out["attribution"]["not_held"] = {
            **{rule: by_block for rule, (by_block, _) in not_held.items()},
            "examples": [c.decode() for c in named[:FILL_EXAMPLES]]}
    return out


def _tally_fills(out: dict[str, Any], old: np.ndarray, new: np.ndarray,
                 owners: Mapping[str, _Replayed] | None = None) -> None:
    """Add one stretch of the variant order to `compare_fills`' tally, attributed to the
    replayed blocks where ``owners`` gives them."""
    for side in (old, new):
        if np.unique(side).size != side.size:
            raise PlanRefused("a release holds a stored fill's key twice")
    lost, gained = np.setdiff1d(old, new), np.setdiff1d(new, old)
    out["old"] += int(old.size)
    out["corrected"] += int(new.size)
    out["retained"] += int(old.size - lost.size)
    out["lost"] += int(lost.size)
    out["gained"] += int(gained.size)
    for name, cells in (("lost_examples", lost), ("gained_examples", gained)):
        room = FILL_EXAMPLES - len(out[name])
        out[name] += [c.decode() for c in cells[:room]]
    if owners is not None:
        owners["old"].attribute(out["attribution"]["lost"], lost)
        owners["corrected"].attribute(out["attribution"]["gained"], gained)
        owners["old"].hold(old)
        owners["corrected"].hold(new)


def stored_fills(
    old: Path, new: Path, analyses: Sequence[str],
    replayed: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]] | None = None,
    holders: Mapping[str, Mapping[str, np.ndarray]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Each of ``analyses``' stored imputed cells in the old rule's completed release
    (``old``) against the corrected rule's (``new``), by canonical identity
    (`compare_fills`): what each release holds, which `completion_quality`'s attempt counts
    do not say (spec §12: a crossover overwrites an attempt the row still counts). With
    ``replayed`` (by Analysis, then rule and block, the replayed fills' keys) and
    ``holders`` (by Analysis, `plausible_holders`), each difference is attributed to its
    blocks. The two releases' keys must be joinable
    (`require_joinable`); each is opened once."""
    (a, cols_a), (b, cols_b) = (_completed_component(p, analyses) for p in (old, new))
    require_joinable(a, b)
    reads = [(DenseGridReader.open(s.arrays(mode="r"), s.manifest.encoding,
                                   source=f"the stored fills of {s.path}"),
              s.variant_axis(aliases=False)) for s in (a, b)]
    return {name: compare_fills(imputed_cells(*reads[0], cols_a[name]),
                                imputed_cells(*reads[1], cols_b[name]),
                                None if replayed is None else replayed[name],
                                None if holders is None else holders[name])
            for name in analyses}


def reproduced(
    quality: Mapping[str, Any], probe: Mapping[str, Any] | None, frozen: FrozenRegression,
) -> dict[str, Any]:
    """Whether the replay (``quality``, `quality_reconciliation`; ``probe``,
    `probe_refits`) reproduced the regression the comparison observed (``frozen``), each
    part named in ``checks``, never any change:
    - ``inventory``: the comparison's blocks and dumps are known by identity, an approved
      `BlockInventory`; without one each identity is unchecked, so nothing is reproduced
      and ``unverified`` says so;
    - ``quality_agrees``: every expected pair agreed with its release (`compare_quality`);
    - ``refits``: the probe refit, all of its ``probe_dumps`` dumps, to the table;
    - ``refits_replayed``: each dump the inventory's, and its refit at each reference N
      the r replayed on its own block under the rule of that N, to the table's 3 decimals
      (both none, or equal): the dumps are those blocks' fit inputs;
    - ``lost_blocks``: the blocks that lost the Analysis's stored fills, its gate failed
      (`loss_population`), are ``lost_blocks`` in number and the inventory's, and no stored
      fill was lost on a block whose gate did not fail, the population complete (no loss
      unassigned or ambiguous; otherwise no block count is judged, nor the next); a block
      whose attempts a crossover overwrote, so that it lost none, is not one of them,
      whatever its attempt counts;
    - ``undefined_blocks``: ``undefined_blocks`` of them have no r, the inventory's;
    - ``fills_attributed``: every stored fill the Analysis lost or gained is attributed to
      the one replayed block that filled it (`compare_fills`), none unassigned, ambiguous
      or unexamined (a block not replayed could have filled it), so the blocks account
      for the whole difference;
    - ``none_admitted``: no block gained fills (`gain_population`), the gains attributed
      whole; a gate opening that imputed nothing more is reported (``zero_gain``), never
      a gain;
    - ``fills_lost``: of the cells the old release stores imputed, exactly ``lost_cells``
      are not imputed in the corrected one, by variant identity (`stored_fills`), so every
      other is retained; attempts (``attempted``, ``attempts``) never stand in for them;
    - ``no_fill_gained``: the corrected release stores no imputed cell the old does not;
    - ``control_unchanged``: the control changed no block's attempt count;
    - ``control_fills_kept``: the control's stored fills are the same cells under both;
    - ``control_blocks``: the inventory's ``control_blocks`` control blocks, at least one,
      on each of which the Analysis's codes rose and every control's stayed
      (`CONTROL_EXPECTED`)."""
    account, outcomes = quality.get("releases", {}), quality.get("control_outcomes", {})
    stored = quality.get("stored", {})
    fills_a, fills_c = stored.get(frozen.analysis), stored.get(frozen.control)
    inv = frozen.inventory
    a, c = account.get(frozen.analysis), account.get(frozen.control)

    known = {} if inv is None else {"lost": inv.lost, "undefined": inv.undefined,
                                     "controls": inv.controls}

    def same(blocks: Iterable[str], role: str) -> bool:
        """The blocks are the inventory's of ``role``; unchecked (True) with none, where
        ``inventory`` fails instead."""
        return inv is None or sorted(blocks) == sorted(known[role])

    checks = {
        "inventory": inv is not None,
        "quality_agrees": quality.get("agree") is True,
        "refits": probe is not None and probe.get("reproduced") is True
        and probe.get("dumps") == frozen.probe_dumps,
        "refits_replayed": inv is None or _refits_replayed(quality, probe, frozen, inv),
    }
    if a is None:
        checks.update(dict.fromkeys(("lost_blocks", "undefined_blocks", "none_admitted"),
                                    False))
    else:
        undefined = a["lost"]["undefined_r"]
        lost = sorted([*a["lost"]["rejected"], *undefined])
        complete = a["loss_complete"] is True
        checks["lost_blocks"] = (complete and len(lost) == frozen.lost_blocks
                                 and not a["lost_elsewhere"]
                                 and same(lost, "lost"))
        checks["undefined_blocks"] = (complete and len(undefined) == frozen.undefined_blocks
                                      and same(undefined, "undefined"))
        checks["none_admitted"] = a["gain_complete"] is True and not a["gained"]
    checks["fills_attributed"] = fills_a is not None and _attributed(fills_a)
    checks["fills_lost"] = fills_a is not None and fills_a["lost"] == frozen.lost_cells
    checks["no_fill_gained"] = fills_a is not None and fills_a["gained"] == 0
    checks["control_fills_kept"] = (fills_c is not None and fills_c["lost"] == 0
                                    and fills_c["gained"] == 0)
    checks["control_unchanged"] = (c is not None and not c["count_changed"]
                                   and c["attempted"]["difference"] == 0)
    checks["control_blocks"] = (
        0 < len(outcomes) == frozen.control_blocks
        and same(outcomes, "controls")
        and all(len(by) > 1 and frozen.control in by and all(
            v == CONTROL_EXPECTED["analysis" if name == frozen.analysis else "control"]
            for name, v in by.items()) for by in outcomes.values()))
    unverified = [] if inv is not None else [
        "inventory: the protocol has no approved block inventory, so which blocks were lost "
        "and controlled, and which block each probe dump is of, are unchecked"]
    return {"checks": checks, "reproduced": all(checks.values()), "unverified": unverified}


def _attributed(fills: Mapping[str, Any]) -> bool:
    """Whether one Analysis's stored difference (`compare_fills`) is attributed whole: each
    lost and each gained cell to one replayed block, none unassigned, ambiguous or
    unexamined."""
    attribution = fills.get("attribution")
    return attribution is not None and all(
        _complete(attribution[side])
        and sum(attribution[side]["blocks"].values()) == fills[side]
        for side in ("lost", "gained"))


def _refits_replayed(
    quality: Mapping[str, Any], probe: Mapping[str, Any] | None, frozen: FrozenRegression,
    inv: BlockInventory,
) -> bool:
    """Whether every dump of the inventory, and no other, refit at each reference N to the r
    replayed on its block under the rule of that N, to 3 decimals (`reproduced`)."""
    dumps = dict(inv.dumps)
    if probe is None or sorted(probe.get("refits", {})) != sorted(dumps):
        return False
    replayed = quality.get("replayed", {}).get(frozen.analysis, {})
    ref_n = quality.get("reference_n", {}).get(frozen.analysis, {})
    for name, block in dumps.items():
        for k, n in enumerate(probe["reference_ns"]):
            rules = [rule for rule, v in ref_n.items() if v == n]
            if not rules:
                return False
            for rule in rules:
                if block not in replayed.get(rule, {}):
                    return False
                ours, refit = replayed[rule][block], probe["refits"][name][k]
                if (ours is None) != (refit is None) or (
                        ours is not None and round(ours, 3) != refit):
                    return False
    return True


def require_frozen(record: Mapping[str, Any], protocol: Protocol) -> FrozenRegression:
    """The protocol's frozen regression, refused (`PlanRefused`) unless a replay's inputs
    are of it: its Analysis and control, its count of control blocks (those of its
    inventory, where one is approved), a probe with its refit table, at its reference Ns
    and scales in its order, which is the order of the table's columns: a reversed order
    pairs each column with the other N or scale, so it is refused, never sorted away."""
    frozen = protocol.regression
    if frozen is None:
        raise PlanRefused(f"{protocol.name}: the protocol has no frozen regression to replay")
    problems = []
    if record["analysis"] != frozen.analysis:
        problems.append(f"analysis {record['analysis']}, not {frozen.analysis}")
    if frozen.control not in record["controls"]:
        problems.append(f"no control {frozen.control}")
    if len(record["control_blocks"]) != frozen.control_blocks:
        problems.append(f"{len(record['control_blocks'])} control blocks, not "
                        f"{frozen.control_blocks}")
    elif frozen.inventory is not None and sorted(record["control_blocks"]) != sorted(
            frozen.inventory.controls):
        problems.append(f"control blocks {record['control_blocks']}, not the inventory's "
                        f"{list(frozen.inventory.controls)}")
    if record["probe"] is None or record["refit"] is None:
        problems.append("no probe and refit table")
    if list(record["reference_n"] or []) != list(frozen.reference_ns):
        problems.append(f"reference N {record['reference_n']}, not {list(frozen.reference_ns)} "
                        "in that order")
    if list(record["scales"]) != list(frozen.scales):
        problems.append(f"scales {record['scales']}, not {list(frozen.scales)} in that order")
    if problems:
        raise PlanRefused(f"the replay's inputs are not the frozen regression's: {problems}")
    return frozen


def compare_quality(
    ours: Mapping[tuple[str, str, str], tuple[float | None, int]],
    theirs: Mapping[tuple[str, str, str], tuple[float | None, int]],
    expected: Sequence[tuple[str, str, str]],
) -> dict[str, Any]:
    """Each ``expected`` (rule, Analysis, block)'s r and imputed count, replayed (``ours``)
    against the release (``theirs``): r to 1e-9, none only against none. ``agree`` only
    when there are expected pairs, each is on both sides and none differs; a pair missing
    from either side is named, never passed over."""
    missing = [list(k) for k in expected if k not in ours or k not in theirs]
    mismatched = []
    for k in expected:
        if k in ours and k in theirs:
            (r, n), (r2, n2) = ours[k], (_r_value(theirs[k][0]), theirs[k][1])
            if n != n2 or (r is None) != (r2 is None) or (
                    r is not None and r2 is not None and abs(r - r2) > 1e-9):
                mismatched.append({"pair": list(k), "ours": [r, n], "release": [r2, n2]})
    return {"pairs": len(expected), "missing": missing, "mismatched": mismatched,
            "agree": bool(expected) and not missing and not mismatched}


def code_change(old: np.ndarray, new: np.ndarray) -> str:
    """What one pair's fill codes did from the old rule to the corrected, target by target
    (each fill's ``local_index``): ``no fills``, ``fills changed`` (not the same targets),
    ``identical``, ``rose``, ``fell`` or ``mixed``. Two targets trading codes is mixed."""
    if not len(old) and not len(new):
        return "no fills"
    o, n = (x[np.argsort(x["local_index"], kind="stable")] for x in (old, new))
    if not np.array_equal(o["local_index"], n["local_index"]):
        return "fills changed"
    a, b = o["r2_code"].astype(int), n["r2_code"].astype(int)
    if np.array_equal(a, b):
        return "identical"
    if np.all(b >= a):
        return "rose"
    return "fell" if np.all(b <= a) else "mixed"


def rejected_block_holdouts(
    harness: Harness, analysis_id: str, blocks: Mapping[str, Sequence[str]], tol: Tolerances,
) -> dict[str, Any]:
    """Z3: holdouts of one Analysis on the blocks its gate changed (``blocks`` by kind, as
    `gate_changes` names them), under both rules and schemes: each kind's fill coverage and,
    over its filled targets from `Tolerances.maf_min`, the predicted and achieved r2,
    interval coverage and beta slope, each with its count. Outcome-selected, so reported
    only, never judged."""
    classes = {harness.analysis_index(analysis_id): "A"}
    out: dict[str, Any] = {}
    for kind, ids in blocks.items():
        if not ids:
            out[kind] = {"blocks": 0}
            continue
        tables = [target_rows(run, classes, "R", harness.store.min_cor)
                  for rule in RULES for scheme in SCHEMES
                  for run in harness.complete([analysis_id], ids, rule, scheme)]
        t = _derived(np.concatenate(tables))
        cells = {}
        for rule in RULES:
            for scheme in SCHEMES:
                m = t[(t["rule"] == rule) & (t["scheme"] == scheme)]
                c = m[(m["outcome"] == "filled") & (m["maf"] >= tol.maf_min)]
                predicted, achieved = band_r2(c["r2"], c["z_tilde_imp"], c["z_tilde_obs"]) if len(
                    c) else (None, float("nan"))
                cells[f"{rule}/{scheme}"] = {
                    "targets": int(len(m)),
                    **{o: int(np.sum(m["outcome"] == o)) for o in OUTCOMES},
                    "accuracy_targets": int(len(c)), "predicted_r2": predicted,
                    "achieved_r2": _finite(achieved),
                    "coverage": interval_coverage(c["beta_imp"], c["beta_obs"], c["fill_se"]),
                    "beta": beta_summary(c["beta_imp"], c["beta_obs"]),
                }
        out[kind] = {"blocks": len(ids), "cells": cells}
    return out


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


# ── Plan (protocol §5) ───────────────────────────────────────────────────────────────────


def frozen_metadata(harness: Harness, analyses: Mapping[str, Sequence[str]]
                    ) -> dict[str, dict[str, Any]]:
    """The predeclared Analysis-level facts of each selected Analysis, as the release
    records them and before anything is hidden: its class, scope and ``sample_size``, its
    reference N under each rule (`ScoringPlan`) and its Observed MAF Floor. These are fixed
    metadata, read over all of an Analysis's rows as production reads them, never training
    inputs; a plan freezes them and evaluation draws them again (`verify_store`)."""
    out: dict[str, dict[str, Any]] = {}
    for klass, ids in analyses.items():
        for analysis_id in ids:
            ai = harness.analysis_index(analysis_id)
            a = harness.analyses[ai]
            out[analysis_id] = {
                "class": klass, "scope": a.sample_size_scope,
                "sample_size": sample_size_reference_n(a.sample_size),
                "reference_n": {r: float(harness.plans[r].reference_n.of(ai)) for r in RULES},
                "observed_maf_floor": harness.floors.get(ai),
            }
    return out


def census(harness: Harness) -> Census:
    """What the release offers a draw: each Analysis with its scope, sample_size, largest
    stored N over both components and whether production completes it; its blocks in genome
    order, with their positions; and the observed peaks, read when asked. A sample_size is
    read by production's own rule (`sample_size_reference_n`): blank, unreadable or not
    positive is none, which the draw leaves out with its reason."""
    reference = harness.plans["corrected"].reference_n
    rows = [
        (a.analysis_id, a.sample_size_scope, sample_size_reference_n(a.sample_size),
         reference.of(ai) if ai in reference and reference.known(ai) else None,
         ai in reference)
        for ai, a in enumerate(harness.analyses)
    ]
    blocks = harness.block_ids()
    harness.blocks.prepare(blocks, harness.workers)
    position = {b: harness.position(b) for b in blocks}
    return Census(rows, sorted(blocks, key=position.__getitem__), position,
                  harness.observed_peaks)


def make_plan_store(
    harness: Harness, rule: StoreProtocol, protocol: Protocol, store_no: int
) -> dict[str, Any]:
    """One Store's entry of a plan, **unapproved**, drawn under ``protocol``
    (`draw_selection`), with the model (``rule``), the content digests of its inputs, the
    panel's digest from its own gate, every Analysis's floor with where it came from
    (``floors``: ``source`` and ``values``, `_floors`; a derived one is never derived again
    after the plan) and the frozen metadata of every selected Analysis."""
    drawn = draw_selection(census(harness), rule, protocol, store_no)
    store = harness.store
    return {
        "label": store.label, "root": str(store.root), "ld_dir": str(store.ld_dir),
        "ancestry": store.ancestry, "byte_genome": str(store.byte_genome),
        "max_components": store.max_components, "min_cor": store.min_cor,
        "thresh": store.thresh, "approved": False,
        "inputs": input_digests(store.root, store.byte_genome, harness.workers),
        "panel_digest": harness.bound.opened.digest,
        "floors": {"source": harness.floor_source,
                   "values": [list(pair) for pair in harness.floors.texts()]},
        "largest": {"source": "derived",
                    "values": [[harness.analyses[i].analysis_id, n]
                               for i, n in sorted(harness.largest.items())]},
        "exclude": sorted(rule.exclude),
        "forced": {k: list(v) for k, v in rule.forced.items()},
        **drawn, "frozen": frozen_metadata(harness, drawn["analyses"]),
    }


def verify_store(
    harness: Harness, entry: Mapping[str, Any], rule: StoreProtocol, protocol: Protocol,
    store_no: int,
) -> None:
    """Refuse (`PlanRefused`) a release opened for evaluation unless the plan's entry is what
    it gives when drawn again (`require_redrawn`): its content, byte genome and panel, its
    exclusions, populations and selection, the frozen metadata and every block."""
    require_redrawn(entry, make_plan_store(harness, rule, protocol, store_no))


# ── Command line ─────────────────────────────────────────────────────────────────────────


def engine_revision() -> str:
    """The commit this code runs at and the fingerprint of the `opengwasdb` this process
    actually imported (`_artifact.package_fingerprint`, which may not be the checkout's),
    marked ``-dirty`` when the package or the benchmarks differ from the commit: a plan is
    drawn, and evaluated, only at a committed revision and the same imported code."""
    rev = git_rev()
    if not rev:
        return ""
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", "opengwasdb", "benchmarks"],
        capture_output=True, text=True, check=False, cwd=Path(__file__).resolve().parent.parent,
    ).stdout.strip()
    _, fingerprint = package_fingerprint()
    return f"{rev}+{fingerprint}" + ("-dirty" if changed else "")


#: Why the protocol's exclusions are not completed (protocol §5; owner ruling of 14 Dec
#: 2026, `not_imputed`): their `n` column counts studies.
EXCLUDED_REASON = "its n column counts studies, not samples (protocol §5)"


def _store_input(label: str, paths: Mapping[str, Any], rule: StoreProtocol,
                 panel_digests: Path | None = None) -> StoreInput:
    """A Store's input: its paths as given, its model as the protocol fixes it, and the
    protocol's exclusions named not imputed, as the production completion names them; its
    panel's verified digest kept in ``panel_digests``."""
    return StoreInput(label, Path(paths["root"]), Path(paths["ld_dir"]), rule.ancestry,
                      Path(paths["byte_genome"]), rule.max_components, rule.min_cor,
                      rule.thresh, dict.fromkeys(sorted(rule.exclude), EXCLUDED_REASON),
                      panel_digests)


def _panel_digests(args: argparse.Namespace) -> Path:
    """Where a command keeps its panels' verified digests: ``--panel-digests``, or
    ``panel-digests`` beside its ``--out``, so the commands of one run, written together,
    hash each panel once between them."""
    chosen = args.panel_digests or args.out.parent / "panel-digests"
    return Path(os.path.abspath(chosen))


@contextmanager
def _verified(
    entry: Mapping[str, Any], protocol: Protocol, workers: int = 1,
    panel_digests: Path | None = None,
) -> Iterator[Harness]:
    """A plan's Store opened and verified against the plan (`verify_store`), its passes
    (the redrawn peaks, the content hashes) split over ``workers``, its panel's verified
    digest kept in ``panel_digests``."""
    label = entry["label"]
    rule = protocol.stores[label]
    with open_harness(_store_input(label, entry, rule, panel_digests), planned=entry,
                      derive=False, workers=workers) as harness:
        # The redraw's peaks keep the Z of the blocks the plan fits, for their fits.
        blocks = entry["blocks"]
        harness.keep_z = frozenset([*blocks["R"], *blocks["E"],
                                    *(b for bs in blocks["S"].values() for b in bs)])
        verify_store(harness, entry, rule, protocol, _store_no(protocol, label))
        harness.min_eligible = protocol.min_eligible
        yield harness


def _store_no(protocol: Protocol, label: str) -> int:
    return list(protocol.stores).index(label) + 1


def evaluate_stores(
    entries: Sequence[Mapping[str, Any]], job: Callable[[Mapping[str, Any]], dict[str, Any]],
    hours: float, partial: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Each Store of a plan run in turn, ``job(entry)`` in a process of its own under its
    limit of ``hours`` (`run_supervised`, protocol §10), its result kept and a record,
    marked incomplete with the Stores still to come, handed to ``partial`` after each. A
    Store reaching its limit is stopped wherever it is, in its verification, a fit or its
    summary, and nothing it started outlives it: the record hands on the finished Stores
    and the aborted one by name (``aborted``), with no result of it, and the run stops
    (`RunLimit`). A Store that fails is named with its error (``failed``) and its error
    raised, the child's traceback a note."""
    stores: dict[str, Any] = {}
    labels = [str(e["label"]) for e in entries]
    for k, entry in enumerate(entries):
        so_far = {"stores": dict(stores), "complete": False, "pending": labels[k:]}
        try:
            stores[labels[k]] = run_supervised(job, (entry,), hours * 3600, label=labels[k])
        except RunLimit as exc:
            partial({**so_far, "aborted": {"store": labels[k], "reason": str(exc),
                                           "limit_hours": hours}})
            raise
        except Exception as exc:
            partial({**so_far, "failed": {"store": labels[k],
                                          "error": f"{type(exc).__name__}: {exc}"}})
            raise
        if k + 1 < len(entries):
            partial({"stores": dict(stores), "complete": False, "pending": labels[k + 1:]})
    return {"stores": stores, "complete": True, "pending": []}


def evaluate_planned_store(
    entry: Mapping[str, Any], protocol: Protocol, engine_rev: str, workers: int = 1,
    panel_digests: Path | None = None,
) -> dict[str, Any]:
    """One Store of a plan, opened and verified against it (`_verified`) and evaluated
    (`evaluate_store`): the job `evaluate_stores` runs in each Store's own process. That
    process imports the code afresh, so it is refused (`PlanRefused`), before the release
    is opened, unless it runs at the plan's ``engine_rev``: a checkout, commit or re-lock
    since the parent's check would otherwise evaluate it with other code."""
    _require_revision(entry, engine_rev)
    with _verified(entry, protocol, workers, panel_digests) as harness:
        return evaluate_store(harness, entry, protocol.tolerances, seed=protocol.seed,
                              inputs_approved=True, extension_blocks=protocol.extension_blocks)


def zscale_planned_store(
    entry: Mapping[str, Any], protocol: Protocol, engine_rev: str, scales: Sequence[float],
    workers: int = 1, panel_digests: Path | None = None,
) -> dict[str, Any]:
    """One Store of a plan, opened and verified against it (`_verified`), its z-scale
    sensitivity at ``scales`` (`gate_sensitivity`): the job `evaluate_stores` runs in each
    Store's own process for `zscale`, refused as `evaluate_planned_store` refuses one."""
    _require_revision(entry, engine_rev)
    with _verified(entry, protocol, workers, panel_digests) as harness:
        return gate_sensitivity(harness, entry["analyses"], entry["blocks"]["R"], scales)


def _require_revision(entry: Mapping[str, Any], engine_rev: str) -> None:
    """Refuse (`PlanRefused`) a Store's process not running at the plan's revision."""
    running = engine_revision()
    if running != engine_rev:
        raise PlanRefused(
            f"{entry['label']}: its process runs engine revision {running}, not the plan's "
            f"{engine_rev}: the checkout or environment changed after the run began")


def _evaluate(
    args: argparse.Namespace, protocol: Protocol, partial: Callable[[dict[str, Any]], None],
    guard: Callable[[DeclaredInputs], None], rev: str,
) -> dict[str, Any]:
    plan = load_plan(args.plan, args.plan_sha256, protocol, rev)
    guard(_plan_inputs(args.plan, plan["stores"], protocol))
    tol = protocol.tolerances
    bound = _approved(plan, "plan")

    def written(body: dict[str, Any]) -> None:
        partial({**body, "tolerances": tol.to_dict(), **bound})

    job = functools.partial(evaluate_planned_store, protocol=protocol,
                            engine_rev=plan["engine_rev"], workers=_workers(args),
                            panel_digests=_panel_digests(args))
    out = evaluate_stores(plan["stores"], job, protocol.store_hours, written)
    return {**out, "tolerances": tol.to_dict(), **bound}


def _approved(record: Mapping[str, Any], side: str) -> dict[str, Any]:
    """What a result records of the approved record it ran (a plan, or replay inputs),
    beside its sha256: the engine revision it was drawn at and the reference to the owner's
    approval given with its ``approved`` (None where none was given)."""
    return {f"{side}_engine_rev": record["engine_rev"],
            f"{side}_approval": record.get("approval")}


def _zscale(
    args: argparse.Namespace, protocol: Protocol, partial: Callable[[dict[str, Any]], None],
    guard: Callable[[DeclaredInputs], None], rev: str,
) -> dict[str, Any]:
    """Each Store's z-scale sensitivity in a process of its own under its limit, the record
    written as each finishes (`evaluate_stores`), as `evaluate` runs them."""
    plan = load_plan(args.plan, args.plan_sha256, protocol, rev)
    guard(_plan_inputs(args.plan, plan["stores"], protocol))
    scales = [float(c) for c in args.scales.split(",")]
    head: dict[str, Any] = {"status": "z-scale sensitivity: not an accuracy result",
                            **_approved(plan, "plan")}

    def written(body: dict[str, Any]) -> None:
        partial({**head, **body})

    job = functools.partial(zscale_planned_store, protocol=protocol,
                            engine_rev=plan["engine_rev"], scales=scales,
                            workers=_workers(args), panel_digests=_panel_digests(args))
    return {**head, **evaluate_stores(plan["stores"], job, protocol.store_hours, written)}


def replay_digests(record: Mapping[str, Any]) -> dict[str, Any]:
    """Every input a replay reads, bound by content: the Observed-Only release and byte
    genome (`input_digests`), both completed releases (`release_digest`), and, with a
    probe, each dumped fit input and the refit table."""
    out: dict[str, Any] = {
        "store": input_digests(Path(record["root"]), Path(record["byte_genome"])),
        **{f"completed_{r}": release_digest(Path(record["completed"][r])) for r in RULES},
    }
    if record["probe"] is not None:
        out["probe"] = {p.name: compute_file_sha256(p)
                        for p in sorted(Path(record["probe"]).glob("*.npz"))}
        out["refit"] = compute_file_sha256(Path(record["refit"]))
    return out


def _replay_inputs(args: argparse.Namespace, protocol: Protocol,
                   guard: Callable[[DeclaredInputs], None], rev: str) -> dict[str, Any]:
    """An **unapproved** record of a replay's inputs, drawn at a committed revision: the
    paths, the Analysis, controls and control blocks, the probe's reference Ns, and their
    content and panel digests. `replay` runs only once the owner approves it."""
    if not rev or rev.endswith("-dirty"):
        raise PlanRefused(f"engine revision {rev or 'unknown'}: record inputs at a commit")
    given = json.loads(Path(args.store).read_text())
    label = given["label"]
    if label not in protocol.stores:
        raise PlanRefused(f"{label}: the protocol has no Store {label}")
    completed = dict(item.split("=", 1) for item in args.completed)
    if sorted(completed) != sorted(RULES):
        raise ValueError(f"--completed must name each of {RULES} once")
    record: dict[str, Any] = {
        "approved": False, "engine_rev": rev, "label": label,
        **{k: str(given[k]) for k in ("root", "ld_dir", "byte_genome")},
        "analysis": args.analysis, "controls": list(args.control),
        "control_blocks": list(args.block), "completed": completed,
        "probe": None if args.probe is None else str(args.probe),
        "refit": None if args.refit is None else str(args.refit),
        "reference_n": None if args.reference_n is None
        else [float(v) for v in args.reference_n.split(",")],
        "weight_n": None if args.weight_n is None else float(args.weight_n),
        "scales": [float(v) for v in args.scales.split(",")],
    }
    require_frozen(record, protocol)
    guard(_replay_declared(args.store, record, protocol))
    record["digests"] = replay_digests(record)
    with open_harness(_store_input(label, record, protocol.stores[label],
                                   _panel_digests(args))) as harness:
        record["panel_digest"] = harness.bound.opened.digest
    return {"replay_inputs": record}


def load_replay(
    path: Path, sha256: str | None, protocol: Protocol, engine_rev: str
) -> dict[str, Any]:
    """The approved replay inputs at ``path``, refused (`PlanRefused`) unless its sha256 is
    ``sha256``, it is approved, drawn at the running ``engine_rev`` for a Store of the
    protocol, and every input still hashes to what it records."""
    record = read_replay(path, sha256, protocol, engine_rev)
    require_unchanged(path, record)
    return record


def read_replay(
    path: Path, sha256: str | None, protocol: Protocol, engine_rev: str
) -> dict[str, Any]:
    """`load_replay` short of hashing the inputs: the record at ``path``, its own sha256,
    approval, engine revision, Store and frozen regression checked."""
    data = Path(path).read_bytes()
    if not sha256 or hashlib.sha256(data).hexdigest() != sha256:
        raise PlanRefused(f"{path}: its sha256 is not the one given; replay the approved record")
    record = json.loads(data)["replay_inputs"]
    if record.get("approved") is not True:
        raise PlanRefused(f"{path}: the replay inputs are not approved by the owner")
    if record["engine_rev"] != engine_rev:
        raise PlanRefused(f"{path}: recorded at engine revision {record['engine_rev']}, not "
                          f"the running {engine_rev}")
    if record["label"] not in protocol.stores:
        raise PlanRefused(f"{record['label']}: the protocol has no Store {record['label']}")
    require_frozen(record, protocol)
    return record


def require_unchanged(path: Path, record: Mapping[str, Any]) -> None:
    """Refused (`PlanRefused`) unless every input of the replay record at ``path`` still
    hashes to what it records."""
    now = replay_digests(record)
    changed = sorted(k for k in set(now) | set(record["digests"])
                     if now.get(k) != record["digests"].get(k))
    if changed:
        raise PlanRefused(f"{path}: inputs changed since approval: {changed}")


def _replay(args: argparse.Namespace, protocol: Protocol,
            guard: Callable[[DeclaredInputs], None], rev: str) -> dict[str, Any]:
    """Z1 and Z3 on the approved comparison inputs (protocol §9, `load_replay`): the probe
    refits, the quality reconciliation against both completed releases, whether they
    reproduce the frozen regression (`reproduced`), and holdouts on the blocks whose
    old-rule fills the corrected rule lost, rejected or left without r
    (`loss_population`)."""
    record = read_replay(args.inputs, args.inputs_sha256, protocol, rev)
    guard(_replay_declared(args.inputs, record, protocol))
    require_unchanged(args.inputs, record)
    frozen = require_frozen(record, protocol)
    out: dict[str, Any] = {"status": REPLAY_STATUS, **_approved(record, "inputs"),
                           "inputs": record["digests"]}
    out["probe"] = probe_refits(Path(record["probe"]), Path(record["refit"]),
                                record["reference_n"], record["weight_n"], record["scales"])
    label = record["label"]
    with open_harness(_store_input(label, record, protocol.stores[label],
                                   _panel_digests(args))) as harness:
        if harness.bound.opened.digest != record["panel_digest"]:
            raise PlanRefused(f"{label}: the panel is not the one approved for the replay")
        harness.min_eligible = protocol.min_eligible
        quality = quality_reconciliation(
            harness, record["analysis"], record["controls"],
            {r: Path(p) for r, p in record["completed"].items()}, record["control_blocks"])
        out["quality"] = quality
        out["reproduction"] = reproduced(quality, out["probe"], frozen)
        out["z3"] = loss_holdouts(harness, record["analysis"],
                                  quality["releases"][record["analysis"]], protocol.tolerances)
    return out


def _plan(args: argparse.Namespace, protocol: Protocol,
          guard: Callable[[DeclaredInputs], None], rev: str) -> dict[str, Any]:
    """An unapproved plan of the Stores given (label, root, ld_dir, byte_genome each),
    drawn under ``protocol`` at a committed engine revision ``rev``."""
    if not rev or rev.endswith("-dirty"):
        raise PlanRefused(f"engine revision {rev or 'unknown'}: draw a plan at a commit")
    given = json.loads(Path(args.stores).read_text())
    require_coverage([paths["label"] for paths in given["stores"]], protocol)
    guard(_plan_inputs(args.stores, given["stores"], protocol))
    stores = []
    for paths in given["stores"]:
        label = paths["label"]
        rule = protocol.stores[label]
        with open_harness(_store_input(label, paths, rule, _panel_digests(args)),
                          workers=_workers(args)) as harness:
            stores.append(make_plan_store(harness, rule, protocol, _store_no(protocol, label)))
    return {
        "protocol": {"name": protocol.name, "document_sha256": protocol.document_sha256},
        "seed": protocol.seed, "min_eligible": protocol.min_eligible, "engine_rev": rev,
        "stores": stores,
    }


@dataclass(frozen=True)
class DeclaredInputs:
    """What a command reads, as its input document declares it: files it reads (the
    document itself, a byte genome, a refit table) and trees it reads within (a Store, a
    panel, a completed release, a probe's dumps). Its report may be none of them."""

    files: tuple[Path, ...]
    trees: tuple[Path, ...]


def _plan_inputs(document: Path, stores: Iterable[Mapping[str, Any]],
                 protocol: Protocol) -> DeclaredInputs:
    """A plan's (or ``--stores``') inputs: the document and each Store's paths, its panel's
    ancestry directory as it resolves among them."""
    stores = list(stores)
    return DeclaredInputs(
        (Path(document), *(Path(e["byte_genome"]) for e in stores)),
        (*(Path(e[k]) for e in stores for k in ("root", "ld_dir")),
         *(tree for e in stores for tree in _ancestry_trees(e, protocol))))


def _ancestry_trees(entry: Mapping[str, Any], protocol: Protocol) -> tuple[Path, ...]:
    """The panel directory a Store's completion reads, ``<ld_dir>/<ancestry>``, resolved: an
    input wherever a link in ``ld_dir`` puts it, outside ``ld_dir`` as it may be (final
    review, round 2: a digest cache beneath a linked `EUR` was written into the panel)."""
    label = entry["label"]
    if label not in protocol.stores:
        raise PlanRefused(f"{label}: the protocol has no Store {label}")
    return ((Path(entry["ld_dir"]) / protocol.stores[label].ancestry).resolve(),)


def _replay_declared(document: Path, record: Mapping[str, Any],
                     protocol: Protocol) -> DeclaredInputs:
    """A replay's inputs: its document, the Store's paths (its panel's ancestry directory
    as it resolves among them), both completed releases and, with a probe, its dumps and
    refit table."""
    files = [Path(document), Path(record["byte_genome"])]
    trees = [Path(record["root"]), Path(record["ld_dir"]), *_ancestry_trees(record, protocol),
             *(Path(p) for p in record["completed"].values())]
    if record.get("probe") is not None:
        trees.append(Path(record["probe"]))
    if record.get("refit") is not None:
        files.append(Path(record["refit"]))
    return DeclaredInputs(tuple(files), tuple(trees))


def check_destination(out: Path, inputs: DeclaredInputs) -> None:
    """Refuse ``out`` before any Store is opened, and again before each record replaces it:
    `PlanRefused` if, its path followed in filesystem order (`_resolve_in_order`), it ends
    at one of ``inputs``' files or within one of its trees, or any link followed on the way
    lies within one of its trees, wherever the path goes after it (a report never replaces
    what the run reads, protocol §10; a Store may hold linked directories, and a path that
    follows one has entered the Store); then as `replace_record` would refuse it, a
    directory it cannot open, write and search or an existing ``out`` it may not replace
    (`_refuse_unwritable`). A path that follows no link inside an input and ends outside
    every input, beside a Store or climbing out of one through ordinary directories, is
    written. The input trees are never listed."""
    refuse_within_inputs(out, inputs, "--out")
    os.close(os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY))
    if not os.access(out.parent, os.W_OK | os.X_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(out.parent))
    _refuse_unwritable(out)


def refuse_within_inputs(path: Path, inputs: DeclaredInputs, flag: str) -> None:
    """Refuse (`PlanRefused`) a path the run writes, ``path`` (its ``flag``: `--out`, or
    `--panel-digests`' directory), that, followed in filesystem order
    (`_resolve_in_order`), ends at one of ``inputs``' files or within one of its trees, or
    follows a link within one of its trees, wherever the path goes after it: a run never
    writes into what it reads (protocol §10). A panel's ancestry directory is among the
    trees as it resolves (`_ancestry_trees`), so a link to it is refused wherever it is."""
    files = {f.resolve() for f in inputs.files}
    trees = {tree.resolve() for tree in inputs.trees}
    end, followed = _resolve_in_order(path)
    if end in files:
        raise PlanRefused(f"{flag} {path} is an input of this run ({end})")
    for tree in trees:
        if end.is_relative_to(tree):
            raise PlanRefused(f"{flag} {path} lies within an input of this run ({tree})")
        for link in followed:
            if link.is_relative_to(tree):
                raise PlanRefused(f"{flag} {path} follows {link}, within an input of this "
                                  f"run ({tree})")


#: The links one path resolution follows before ``ELOOP`` (Linux's ``MAXSYMLINKS``).
_MAX_LINKS = 40


def _resolve_in_order(out: Path) -> tuple[Path, list[Path]]:
    """Where ``out`` ends, resolved, and the location of each link followed on the way,
    its components taken in filesystem order as the kernel takes them: a link's target
    replaces it where it is met (from the root, if absolute) and ``..`` climbs from the
    directory actually reached, never from the text before it. A link's location is its own
    path, every directory before it resolved. Only ``out``'s own components are examined;
    more links than the kernel follows (40) is ``ELOOP``, as opening it is."""
    here = Path("/")
    rest = list((Path.cwd() / out).parts[1:])
    followed: list[Path] = []
    while rest:
        part = rest.pop(0)
        if part == "..":
            here = here.parent
        elif (here / part).is_symlink():
            if len(followed) == _MAX_LINKS:
                raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(out))
            followed.append(here / part)
            target = Path(os.readlink(here / part))
            if target.is_absolute():
                here = Path("/")
            rest[:0] = target.parts[1 if target.is_absolute() else 0:]
        else:
            here = here / part
    return here, followed


def replace_record(out: Path, text: str) -> None:
    """``out`` replaced by ``text`` whole or not at all, and readable by no one but its owner
    from its first byte on, new or replacing: an unpublished research record is its
    creator's, and an operator shares a reviewed copy. Staged beside ``out`` in a file of a
    unique name `tempfile.mkstemp` creates, its mode set to 0600 on the descriptor before
    its first byte (whatever the umask: a 0400 stage would refuse the next snapshot),
    flushed and renamed over ``out`` with that mode; no mode, group or ACL is set after the
    write. The directory is opened for its flush before anything is staged, and an existing
    ``out`` the user may not write, or that is not a regular file, is refused as it stands;
    a write that fails before the rename (a full disk, a file-size limit) removes the stage
    and raises, ``out`` and the records in it as they were (protocol §10's partial record).
    The rename is the commit point: a directory flush that fails after it raises, the new
    record whole in place and its durability uncertain; nothing is rolled back."""
    directory = os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        _refuse_unwritable(out)
        fd, name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".writing", dir=out.parent)
        staged = Path(name)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(staged, out)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        os.fsync(directory)
    finally:
        os.close(directory)


def _refuse_unwritable(out: Path) -> None:
    """An existing ``out`` a rename would replace though a plain write would not: a file
    the user may not write (``EACCES``), and anything not a regular file, a directory
    (``EISDIR``) or a symbolic link, FIFO or device (``EINVAL``), whose replacement would
    put the record somewhere other than where the write would."""
    try:
        old = os.lstat(out)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(old.st_mode):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(out))
    if not stat.S_ISREG(old.st_mode):
        raise OSError(errno.EINVAL, "not a regular file: a record replaces one", str(out))
    if not os.access(out, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(out))


def main(argv: Sequence[str] | None = None, protocol: Protocol = PROTOCOL_595) -> None:
    """The command line. ``protocol`` is `PROTOCOL_595`, with its tolerances and bootstrap
    draws; only a test passes another, and none of them is offered on the command line."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="draw an unapproved plan under the protocol")
    plan.add_argument("--stores", type=Path, required=True,
                      help="JSON: {stores: [{label, root, ld_dir, byte_genome}]}")
    for name in ("evaluate", "zscale"):
        p = sub.add_parser(name)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--plan-sha256", required=True)
    for name in ("plan", "evaluate", "zscale"):
        sub.choices[name].add_argument(
            "--workers", type=int, required=True,
            help="processes a pass over a release splits across: its band pass, peaks and "
                 "content hashes")
    sub.choices["zscale"].add_argument("--scales", default="0.5,1,1.83,3")
    replay = sub.add_parser("replay-inputs",
                            help="record a replay's inputs, unapproved (protocol §9)")
    replay.add_argument("--store", type=Path, required=True,
                        help="JSON: {label, root, ld_dir, byte_genome} of the Observed-Only input")
    replay.add_argument("--analysis", required=True)
    replay.add_argument("--control", action="append", default=[])
    replay.add_argument("--completed", action="append", required=True,
                        help="old=<release> and corrected=<release>, completed from the input")
    replay.add_argument("--block", action="append", default=[], help="a control block")
    replay.add_argument("--probe", type=Path, help="a directory of dumped fit inputs (.npz)")
    replay.add_argument("--refit", type=Path, help="the table refit.py printed of them")
    replay.add_argument("--reference-n", help="the two reference Ns refit.py used, e.g. a,b")
    replay.add_argument("--weight-n", help="the reference N whose weights the scales hold")
    replay.add_argument("--scales", default="1,3,10")
    run_replay = sub.add_parser("replay", help="Z1 and Z3 of the AFR regression (protocol §9)")
    run_replay.add_argument("--inputs", type=Path, required=True)
    run_replay.add_argument("--inputs-sha256", required=True)
    for p in sub.choices.values():
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--panel-digests", type=Path,
                       help="where each panel's verified digest is kept between commands, "
                            "reused while its files stand as they were hashed (default: "
                            "panel-digests beside --out)")
    args = ap.parse_args(argv)
    started = datetime.now(UTC)
    # The revision the run is held to, fixed as it starts: the plan or inputs are checked
    # against it, each Store's process (`evaluate_planned_store`) and every record too.
    rev = engine_revision()
    if args.command == "replay-inputs" and not (
            args.probe and args.refit and args.reference_n and args.weight_n):
        ap.error("a replay reproduces the refits too: give --probe, --refit, --reference-n "
                 "and --weight-n")

    declared: list[DeclaredInputs] = []

    def guard(inputs: DeclaredInputs) -> None:
        check_destination(args.out, inputs)
        refuse_within_inputs(_panel_digests(args), inputs, "--panel-digests")
        declared.append(inputs)

    def write(body: dict[str, Any]) -> None:
        if not declared:
            raise RuntimeError(f"{args.command}: --out was never checked against its inputs")
        for inputs in declared:
            check_destination(args.out, inputs)
        now = engine_revision()
        if now != rev:
            raise PlanRefused(
                f"{args.out}: not written: the engine revision changed during the run, from "
                f"{rev} to {now}; its results may come from other code. Run it again")
        record = {
            "issue": "opengwas/opengwasdb#595", "command": args.command,
            "protocol": {"name": protocol.name, "document_sha256": protocol.document_sha256},
            "started": started.isoformat(timespec="seconds"),
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
            "engine_rev": rev,
            "plan_sha256": getattr(args, "plan_sha256", None),
            "plan_engine_rev": None, "plan_approval": None,
            "inputs_sha256": getattr(args, "inputs_sha256", None),
            "inputs_engine_rev": None, "inputs_approval": None,
            **body,
        }
        replace_record(args.out, strict_json(record) + "\n")
        print("wrote", args.out, file=sys.stderr)

    if args.command in ("evaluate", "zscale"):
        supervised = _evaluate if args.command == "evaluate" else _zscale
        write(supervised(args, protocol, write, guard, rev))
        return
    run = {"plan": _plan, "replay-inputs": _replay_inputs, "replay": _replay}[args.command]
    write(run(args, protocol, guard, rev))


if __name__ == "__main__":
    main()
