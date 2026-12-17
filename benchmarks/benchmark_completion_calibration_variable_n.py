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
`verify_frozen`). The plan, drawn under `PROTOCOL_595`, is read once under its sha256 and
must be complete, approved and the protocol's, at the running committed engine revision,
on the input files, panel and frozen Analysis metadata it recorded. Until the owner
approves the inputs (protocol §11), the harness is exercised only on synthetic fixtures
(`tests/test_completion_calibration.py`), under a synthetic protocol passed to `main`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks._calibration_shared import BINS, git_rev, squared_correlation
from benchmarks._variable_n_holdout import (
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
    effective_n_ratio,
    holdout,
    holdout_rng,
    imputed_z_tilde,
    interval_coverage,
    masking_reader,
    paired_difference,
    se_ratio,
    signal_counts,
    strict_json,
    t6_evidence,
    true_z_tilde,
    uncertain,
    verdict,
    worst,
)
from benchmarks._variable_n_plan import (
    PROTOCOL_595,
    PlanRefused,
    Protocol,
    StoreProtocol,
    analysis_classes,
    input_digests,
    load_plan,
    select_class,
    signal_blocks,
)
from opengwasdb.completion.ancestry_filter import derive_impute_analysis_ids
from opengwasdb.completion.block import (
    REGION_CAP_BP,
    BlockReaderFactory,
    ObservedRead,
    ObservedReader,
    ScoringPlan,
    _Observed,
    _ReferenceScale,
    run_block,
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
from opengwasdb.completion.prepared_panel import cpra_blocks
from opengwasdb.encoding.r2_pred import R2_NONE, decode_r2

# The pinned production Dense reader and row matching (protocol §3, decision D5): private
# to `layouts.dense.complete`, read here exactly as a completion reads them, and held to
# production by the parity test.
from opengwasdb.layouts.dense.complete import (
    _block_sample_sizes,
    _BlockTask,
    _make_reader,
    _match_source_rows,
    observed_maf_floor_of,
)
from opengwasdb.model.analyses import Analysis, read_analysis_records
from opengwasdb.model.ld_panel_files import bound_panel_inputs
from opengwasdb.store.largest_sample_size import (
    grid_largest_sample_sizes,
    larger_sample_sizes,
    sequence_largest_sample_sizes,
)
from opengwasdb.store.observed_maf_floor import (
    ObservedMafFloors,
    below_floor,
    panel_maf,
    recorded_floors,
)
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.hybrid import dense_component_path
from opengwasdb.store_reader.stats import association_statistics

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


class Harness:
    """A release opened for holdouts: its Dense source, gated panel and genome, and each
    rule's scoring plan, built by the production owners."""

    def __init__(
        self, store: StoreInput, dense: Path, genome: CompletionGenome, bound: BoundPanel,
        analyses: list[Analysis], plans: dict[str, ScoringPlan], floors: ObservedMafFloors,
    ) -> None:
        self.store, self.dense, self.genome, self.bound = store, dense, genome, bound
        self.hybrid = dense != Path(store.root)
        self.analyses, self.plans, self.floors = analyses, plans, floors
        self._index = {a.analysis_id: i for i, a in enumerate(analyses)}
        #: Pairs with fewer eligible rows are not held out (protocol §5); a plan may set it.
        self.min_eligible = MIN_ELIGIBLE
        self._chromosomes: dict[str, tuple[dict[str, LDBlock], dict[str, frozenset[str]]]] = {}
        self._stored: dict[str, dict[int, np.ndarray] | None] = {}

    def analysis_index(self, analysis_id: str) -> int:
        return self._index[analysis_id]

    def variant_level(self, ai: int) -> bool:
        return self.analyses[ai].sample_size_scope == "variant_level"

    def block_ids(self) -> list[str]:
        """Every block the gated panel declares, in chromosome order."""
        ld, anc, opened = self.store.ld_dir, self.store.ancestry, self.bound.opened
        return [
            f"{chrom}/{table.stem}"
            for chrom in panel_chromosomes(ld, anc, opened)
            for table in panel_tables(ld, anc, chrom, opened)
        ]

    def _chromosome(self, chrom: str) -> tuple[dict[str, LDBlock], dict[str, frozenset[str]]]:
        """A chromosome's blocks keyed as production keys them, and the variants each cedes
        to the next (`ceded_at_end`, over the whole chromosome as the planner does)."""
        if chrom not in self._chromosomes:
            ld = Path(self.store.ld_dir)
            with open_panel_indel_reference(ld / self.store.ancestry) as indels:
                blocks = list(cpra_blocks(
                    None, ld, self.store.ancestry, chrom, self.genome.handle,
                    indel_reference=indels, panel=self.bound.opened,
                ))
            self._chromosomes[chrom] = (
                {b.block_id: b for b in blocks}, dict(ceded_at_end(blocks))
            )
        return self._chromosomes[chrom]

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
        for block_id in block_ids:
            blocks, ceded = self._chromosome(block_id.split("/", 1)[0])
            yield self._run(blocks[block_id], ceded.get(block_id, frozenset()), selected,
                            rule, scheme, z_scale)

    def _task(self, block: LDBlock, ceded: frozenset[str], selected: list[int], rule: str
              ) -> _BlockTask:
        return _BlockTask(
            tsv_path=block.tsv_path, source_path=self.dense, min_cor=self.store.min_cor,
            thresh=self.store.thresh, checkpoint_path=Path("/nonexistent"), placement=None,
            ceded=ceded, scoring=self.plans[rule].block(block.block_id, selected),
            max_components=self.store.max_components, panel=self.bound.opened,
        )

    def observed_peaks(self, analysis_id: str, block_ids: Sequence[str]) -> dict[str, float]:
        """An Analysis's largest observed |z| in each block, read by the pinned reader, for
        the signal stratum (protocol §5): a read of every block named, and no fit."""
        ai = self.analysis_index(analysis_id)
        peaks: dict[str, float] = {}
        for block_id in block_ids:
            blocks, ceded = self._chromosome(block_id.split("/", 1)[0])
            block = blocks[block_id]
            task = self._task(block, ceded.get(block_id, frozenset()), [ai], "corrected")
            _, read = _make_reader(task)(block, block.alids)
            z = read(ai)[0]
            if np.isfinite(z).any():
                peaks[block_id] = float(np.nanmax(np.abs(z)))
        return peaks

    def _run(
        self, block: LDBlock, ceded: frozenset[str], selected: list[int], rule: str,
        scheme: str | None, z_scale: float = 1.0,
    ) -> BlockRun:
        task = self._task(block, ceded, selected, rule)
        scoring = task.scoring
        assert scoring is not None
        run = BlockRun(
            block, rule, scheme, BlockCompletionResult(block.block_id, []), [],
            reference_n={i: scoring.reference_n.of(i) for i in selected},
            floors={i: self.floors.of(i) for i in selected},
        )
        if block.block_id not in self._stored:
            self._stored[block.block_id] = self._stored_n(block.alids)
        stored = self._stored[block.block_id]
        eaf = block.eaf_for_a1()
        named = np.array([a is not None and a not in ceded for a in block.alids], dtype=bool)

        def choose(blk: LDBlock, ai: int, read: ObservedRead) -> np.ndarray:
            if scheme is None:
                return np.empty(0, dtype=np.int64)
            ok = np.isfinite(read[0]) & np.isfinite(read[1]) & named & (eaf > 0) & (eaf < 1)
            if stored is not None and ai in stored:
                ok &= np.isfinite(stored[ai])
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

        reader = _make_reader(task)
        if z_scale != 1.0:
            reader = _scaled(reader, z_scale)
        result = run_block(
            block.tsv_path, self.store.thresh, self.store.min_cor, REGION_CAP_BP,
            masking_reader(reader, choose, run.held),
            ceded=lambda _analysis: ceded, prepared=block, panel=self.bound.opened,
            scoring=scoring, max_components=self.store.max_components,
        )
        if result is None:
            raise ValueError(f"LD block {block.block_id} did not load (run_block gave None)")
        rows = {q.analysis_index for q in result.quality_rows}
        if not rows:
            raise ValueError(
                f"LD block {block.block_id}: its eigensystem did not load (run_block's empty "
                "result); its pairs would drop out of every denominator"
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

    def _stored_n(self, alids: list[str | None]) -> dict[int, np.ndarray] | None:
        """Each `variant_level` Analysis's stored N at the block's rows, before production's
        reader gives a tag missing N its reference N: a target needs its own."""
        source = open_store(self.dense)
        group = source.arrays(mode="r")
        matched = _match_source_rows(self.dense, alids)
        return _block_sample_sizes(
            group, source.manifest.encoding, int(group["z"].shape[0]), matched, len(alids)
        )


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


def _floors(root: Path, dense_store: OpenGWASDBStore, hybrid: bool) -> ObservedMafFloors:
    """Production's floors: a Dense release's (`observed_maf_floor_of`); a Hybrid's as its
    build recorded them over both components (#568). A Hybrid recording none is refused
    rather than floored over its Dense Component alone."""
    if not hybrid:
        return observed_maf_floor_of(dense_store)
    recorded = recorded_floors(read_analysis_records(root / "analyses.tsv"))
    if recorded is None:
        raise ValueError(f"{root}: a Hybrid whose analyses.tsv records no observed MAF floors")
    return recorded


@contextmanager
def open_harness(store: StoreInput) -> Iterator[Harness]:
    """``store`` opened as its production completion opens it. The genome is verified
    against the release, the panel is gated under its bound inputs, and each rule's
    `ScoringPlan` is read for the Analyses production imputes."""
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
    impute = derive_impute_analysis_ids(read_analyses(source.analyses_path).rows, store.ancestry)
    completed = [(i, a) for i, a in enumerate(analyses)
                 if impute is None or a.analysis_id in impute]
    floors = _floors(root, source, hybrid)
    largest = larger_sample_sizes(
        grid_largest_sample_sizes(source), sequence_largest_sample_sizes(root) if hybrid else None
    )
    with ExitStack() as stack:
        genome = stack.enter_context(
            completion_genome(source.manifest, store.byte_genome, source=f"calibration {root}")
        )
        if genome is None:
            raise ValueError(f"{root}: the harness reads 0.4.0 releases only")
        bound = bound_cpra_panel(store.ld_dir, store.ancestry, genome.handle)
        stack.enter_context(bound_panel_inputs(bound.inputs))
        plans = {
            "old": ScoringPlan.read(completed, bound.opened, floors, {}),
            "corrected": ScoringPlan.read(completed, bound.opened, floors, largest),
        }
        yield Harness(store, dense, genome, bound, analyses, plans, floors)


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
])
#: The classes the verdict reads (variable N) and the controls, reported beside it.
GROUPS = {"variable_n": ("A", "B"), "controls": ("C",)}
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
        at = {int(i): k for k, i in enumerate(mine["local_index"])}
        floor = run.floors[ai]
        below = rows[below_floor(eaf[rows], floor)] if floor is not None else rows[:0]
        outcome = classify(rows, mine["local_index"], below, q.pearson_r,
                           q.r2_pred_scoring is not None, min_cor)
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
        for k, row in enumerate(rows):
            if outcome[k] == "filled":
                f = mine[at[int(row)]]
                part["fill_z"][k], part["fill_se"][k], part["code"][k] = (
                    f["z"], f["se"], f["r2_code"])
        parts.append(part)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=TARGET_DTYPE)


def control_mismatches(
    old: Sequence[BlockRun], corrected: Sequence[BlockRun], controls: Mapping[int, str]
) -> tuple[list[str], dict[str, int]]:
    """The controls (classes B and C, ``controls`` by Analysis index) whose fills or r differ
    between the rules on the same block and holdout, each a harness fault since neither rule
    changes their N; and how many control pairs were compared, by class. Every control has
    a completion row under both rules (`Harness._run`), so none is compared as absent."""
    out: list[str] = []
    compared = dict.fromkeys(sorted(set(controls.values())), 0)
    for a, b in zip(old, corrected, strict=True):
        if (a.block.block_id, a.scheme) != (b.block.block_id, b.scheme):
            raise ValueError(f"unpaired runs {a.block.block_id} {a.scheme}, {b.block.block_id}")
        qa = {q.analysis_index: q for q in a.result.quality_rows}
        qb = {q.analysis_index: q for q in b.result.quality_rows}
        for ai, klass in controls.items():
            fa = a.result.fills[a.result.fills["analysis_index"] == ai]
            fb = b.result.fills[b.result.fills["analysis_index"] == ai]
            if fa.tobytes() != fb.tobytes() or qa[ai] != qb[ai]:
                out.append(f"{a.block.block_id} {a.scheme} Analysis {ai}")
            compared[klass] += 1
    return out, compared


def control_evidence(compared: Mapping[str, int]) -> bool | None:
    """Whether the controls showed the rules identical: True only once pairs of both class B
    and class C were compared (a mismatch stops the run before here); else absent (None)."""
    return True if compared.get("B", 0) > 0 and compared.get("C", 0) > 0 else None


def _clusters(t: np.ndarray) -> np.ndarray:
    return np.char.add(np.char.add(t["block_id"], "|"), t["ai"].astype(str))


def _strata(t: np.ndarray, tol: Tolerances) -> dict[str, np.ndarray]:
    """N strata by n_obs / N_ref (protocol §7): full-N, the verdict's (decision D2, owner
    ruling), then from 0.5, then below, reported only."""
    share = t["n_obs"] / t["n_ref"]
    return {"full": share >= tol.full_n, "mid": (share >= 0.5) & (share < tol.full_n),
            "low": share < 0.5}


def _values(c: np.ndarray, tol: Tolerances, scheme: str, judged: Sequence[float]
            ) -> dict[str, float | None]:
    """The T measures of the filled, common targets ``c``: each judged band's overstatement
    (``over_<lo>``), their weighted mean error, median rho, beta slope and both interval
    coverages; None for each that does not exist."""
    r2 = decode_r2(c["code"])
    imp = imputed_z_tilde(c["fill_z"], c["code"])
    out: dict[str, float | None] = {}
    total, weight = 0.0, 0
    for lo in judged:
        hi = BINS[BINS.index(lo) + 1]
        m = (r2 >= lo) & (r2 < hi)
        achieved = squared_correlation(imp[m], c["z_tilde_obs"][m])
        over = float(r2[m].mean()) - achieved if m.any() and np.isfinite(achieved) else None
        out[f"over_{lo}"] = over
        if over is None:
            total = float("nan")
        else:
            total += int(m.sum()) * abs(over)
            weight += int(m.sum())
    out["error"] = total / weight if weight and np.isfinite(total) else None
    rho = se_ratio(c["fill_se"], r2, c["se_obs"], c["n_obs"], c["n_ref"])
    beta_imp = association_statistics(c["fill_z"], c["fill_se"]).beta
    beta_obs = association_statistics(c["z_obs"], c["se_obs"]).beta
    mid, high, band6 = r2 >= 0.5, r2 >= 0.8, (r2 >= 0.6) & (r2 < 0.8)
    out["median_rho"] = float(np.median(rho[mid])) if mid.any() else None
    out["slope"] = beta_summary(beta_imp[high], beta_obs[high])["slope"]
    out["coverage_high"] = interval_coverage(beta_imp[high], beta_obs[high],
                                             c["fill_se"][high])["share"]
    out["coverage_mid"] = interval_coverage(beta_imp[band6], beta_obs[band6],
                                            c["fill_se"][band6])["share"]
    return out


def scheme_measures(
    t: np.ndarray, tol: Tolerances, scheme: str, production_share: Mapping[float, float] | None,
    draws: int, rng: np.random.Generator,
) -> dict[str, Any]:
    """T1-T5 for one scheme's targets ``t`` (one rule, group and stratum, random blocks):
    the measures on its filled targets at panel MAF from `Tolerances.maf_min`, beta by MAF
    bin over every filled target, and, with ``draws``, a cluster-bootstrap interval of each
    T measure and whether each failure is uncertain."""
    filled = t[t["outcome"] == "filled"]
    c = filled[filled["maf"] >= tol.maf_min]
    r2 = decode_r2(c["code"])
    imp = imputed_z_tilde(c["fill_z"], c["code"])
    clusters = _clusters(c)
    bands = band_calibration(r2, imp, c["z_tilde_obs"], clusters, c["ai"], tol, scheme,
                             production_share, effective_n_ratio(r2, c["n_ref"], c["n_obs"]))
    judged = [b["lo"] for b in bands["bands"] if b["status"] in ("pass", "fail")]
    point = _values(c, tol, scheme, judged)
    beta_imp = association_statistics(c["fill_z"], c["fill_se"]).beta
    beta_obs = association_statistics(c["z_obs"], c["se_obs"]).beta
    high, band6 = r2 >= 0.8, (r2 >= 0.6) & (r2 < 0.8)
    t5 = worst(
        "absent" if v is None else ("pass" if v >= floor else "fail")
        for v, floor in ((point["coverage_high"], tol.coverage_high),
                         (point["coverage_mid"], tol.coverage_mid))
    )
    index = ClusterIndex(clusters)
    keys = [*(f"over_{lo}" for lo in judged), "error", "median_rho", "slope",
            "coverage_high", "coverage_mid"]
    intervals = cluster_intervals(lambda p: _values(c[index.rows(p)], tol, scheme, judged), keys,
                           index.size, draws, rng)
    all_beta = (association_statistics(filled["fill_z"], filled["fill_se"]).beta,
                association_statistics(filled["z_obs"], filled["se_obs"]).beta)
    out = {
        "targets": int(len(t)), "filled": int(len(filled)), "common": int(len(c)),
        "clusters": index.size, "bands": bands["bands"], "extend": bands["extend"],
        "T1": bands["T1"], "T2": bands["T2"], "error": bands["error"],
        "median_rho": point["median_rho"], "T3": _within(point["median_rho"], tol.se_ratio),
        "beta": beta_summary(beta_imp[high], beta_obs[high]),
        "T4": _within(point["slope"], tol.beta_slope),
        "beta_by_maf": beta_by_maf(*all_beta, filled["maf"]),
        "coverage_high": interval_coverage(beta_imp[high], beta_obs[high], c["fill_se"][high]),
        "coverage_mid": interval_coverage(beta_imp[band6], beta_obs[band6],
                                          c["fill_se"][band6]),
        "T5": t5, "intervals": intervals,
    }
    out["uncertain"] = _uncertainty(out, intervals, tol, scheme, judged)
    return out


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
        parts = []
        if m["coverage_high"]["share"] is not None and (
                m["coverage_high"]["share"] < tol.coverage_high):
            parts.append(uncertain(intervals["coverage_high"], tol.coverage_high, None))
        if m["coverage_mid"]["share"] is not None and (
                m["coverage_mid"]["share"] < tol.coverage_mid):
            parts.append(uncertain(intervals["coverage_mid"], tol.coverage_mid, None))
        out["T5"] = label(parts)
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
    t: np.ndarray, tol: Tolerances, draws: int, rng: np.random.Generator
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

        def share(p: np.ndarray, c: np.ndarray = c, index: ClusterIndex = index
                  ) -> float | None:
            d = c[index.rows(p)]
            v = signal_counts(d["outcome"] == "filled", d["fill_z"], d["z_obs"], tol)
            return v["false_share"]

        intervals[scheme] = cluster_interval(share, index.size, draws, rng)
    t6 = t6_evidence(verdict_rows, tol)
    t6_uncertain = [uncertain(intervals[s], None, tol.false_hit_share)
                    for s, status in t6["by_scheme"].items() if status == "fail"]
    return {
        "population": SIGNAL_POPULATION, "counts": counts,
        "T6": {**t6, "counts": verdict_rows, "false_share_intervals": intervals,
               "uncertain": (None if not t6_uncertain or None in t6_uncertain
                             else all(t6_uncertain))},
    }


def _paired(
    t: np.ndarray, tol: Tolerances, measures: Mapping[str, Any], scheme: str, group: str,
    stratum: str, draws: int, rng: np.random.Generator,
) -> dict[str, Any]:
    """Corrected minus old for one scheme, group and stratum (protocol §6): every measure's
    difference, and, for the verdict's cell, intervals of the T measures' differences from
    the same cluster draws for both rules (the holdouts are identical)."""
    old, new = (measures[f"{r}/{scheme}/{group}/{stratum}"] for r in RULES)
    out: dict[str, Any] = {"difference": paired_difference(old, new)}
    if (group, stratum) != ("variable_n", "full") or draws < 1:
        return out
    cells = {}
    strata = _strata(t, tol)
    for rule in RULES:
        m = ((t["rule"] == rule) & (t["scheme"] == scheme) & (t["block_set"] == "R")
             & np.isin(t["klass"], GROUPS[group]) & strata[stratum]
             & (t["outcome"] == "filled") & (t["maf"] >= tol.maf_min))
        cells[rule] = t[m]
    universe = sorted(set(_clusters(cells["old"])) | set(_clusters(cells["corrected"])))
    index = {r: ClusterIndex(_clusters(cells[r]), universe) for r in RULES}
    keys = ["error", "median_rho", "slope", "coverage_high", "coverage_mid"]

    def judged(rule: str) -> list[float]:
        return [b["lo"] for b in measures[f"{rule}/{scheme}/{group}/{stratum}"]["bands"]
                if b["status"] in ("pass", "fail")]

    def stat(p: np.ndarray) -> dict[str, float | None]:
        a = _values(cells["old"][index["old"].rows(p)], tol, scheme, judged("old"))
        b = _values(cells["corrected"][index["corrected"].rows(p)], tol, scheme,
                    judged("corrected"))
        return {k: None if a[k] is None or b[k] is None else b[k] - a[k] for k in keys}

    out["intervals"] = cluster_intervals(stat, keys, len(universe), draws, rng)
    return out


def summarize(
    t: np.ndarray, tol: Tolerances, *, production: Mapping[str, Any],
    controls_identical: bool | None, inputs_approved: bool | None,
    ineligible: Sequence[tuple[str, str, str, int, str]], draws: int, seed: int,
) -> dict[str, Any]:
    """One ancestry's results.
    - Fill coverage of every target, by outcome with its denominator, and every pair not
      held out, with its reason.
    - The measures of every cell (rule, scheme, group, N stratum) on random blocks; the
      verdict's cell is the corrected rule's variable-N classes at full N, per scheme.
    - Old against corrected, paired, for every cell.
    - Signal errors in every cell, and T6 (`SIGNAL_POPULATION`).
    - The offered verdict, naming its uncertain failures, and which failures the controls
      share (not N-specific)."""
    rng = np.random.default_rng([seed, 9])
    strata = _strata(t, tol)
    measures: dict[str, Any] = {}
    for rule in RULES:
        for scheme in SCHEMES:
            for group, classes in GROUPS.items():
                for stratum, in_stratum in strata.items():
                    m = ((t["rule"] == rule) & (t["scheme"] == scheme)
                         & (t["block_set"] == "R") & np.isin(t["klass"], classes) & in_stratum)
                    verdict_cell = (rule, group, stratum) == ("corrected", "variable_n", "full")
                    measures[f"{rule}/{scheme}/{group}/{stratum}"] = scheme_measures(
                        t[m], tol, scheme, production["share"], draws if verdict_cell else 0,
                        rng)
    paired = {
        f"{scheme}/{group}/{stratum}": _paired(t, tol, measures, scheme, group, stratum,
                                               draws, rng)
        for scheme in SCHEMES for group in GROUPS for stratum in strata
    }
    signal = signal_summary(t, tol, draws, rng)
    tests = ("T1", "T2", "T3", "T4", "T5")
    cells = [measures[f"corrected/{s}/variable_n/full"] for s in SCHEMES]
    evidence = {test: worst(c[test] for c in cells) for test in tests}
    evidence["T6"] = signal["T6"]["T6"]
    labels = {test: [c["uncertain"].get(test) for c in cells if c[test] == "fail"]
              for test in tests}
    labels["T6"] = [signal["T6"]["uncertain"]] if evidence["T6"] == "fail" else []
    unsure = [test for test, parts in labels.items() if parts and all(p is True for p in parts)]
    offered = verdict(evidence, controls_identical=controls_identical,
                      inputs_approved=inputs_approved,
                      tolerances_approved=tol.approval["approved"], uncertain=unsure)
    controls_fail = {test for test in tests
                     if worst(measures[f"corrected/{s}/controls/full"][test]
                              for s in SCHEMES) == "fail"}
    offered["not_n_specific"] = sorted(controls_fail & {
        test for test, status in evidence.items() if status == "fail"})
    return {
        "targets": int(len(t)), "fill_coverage": fill_coverage(t),
        "ineligible_pairs": [
            {"block_id": b, "scheme": s, "analysis": a, "eligible": n, "reason": why}
            for b, s, a, n, why in sorted(ineligible)
        ],
        "measures": measures, "paired": paired, "signal": signal,
        "production": {
            "fills": production["fills"],
            "share": None if production["share"] is None
            else {str(k): v for k, v in production["share"].items()},
        },
        "verdict": offered,
    }


def _classes_of(harness: Harness, analyses: Mapping[str, Sequence[str]]) -> dict[int, str]:
    return {harness.analysis_index(a): klass for klass, ids in analyses.items() for a in ids}


def _production_share(runs: Iterable[BlockRun], selected: Collection[int]) -> dict[str, Any]:
    """Each band's share of the fills production makes with every tag (nothing hidden): how
    much a sparse band matters (protocol §8). With no fills the shares are undefined (None),
    never 0."""
    codes = np.concatenate([
        r.result.fills["r2_code"][np.isin(r.result.fills["analysis_index"], list(selected))]
        for r in runs
    ] or [np.empty(0, dtype=np.uint8)])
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


def evaluate_store(
    harness: Harness, store: Mapping[str, Any], tol: Tolerances, *, draws: int, seed: int,
    inputs_approved: bool,
) -> dict[str, Any]:
    """One Store's holdouts on its random blocks R, under both rules and both schemes, and
    on its signal blocks, summarised. A material sparse band extends R once with the plan's
    predefined blocks E (protocol §8). If the band is still sparse it stays inconclusive. A
    control whose answer differs between the rules stops the run (protocol §6)."""
    blocks = store["blocks"]
    if "E" not in blocks:
        raise ValueError(f"{harness.store.label}: the plan names no extension blocks (E)")
    first = _evaluate_blocks(harness, store, list(blocks["R"]), tol, draws=draws, seed=seed,
                             inputs_approved=inputs_approved)
    needed = extension_needed(first)
    if not (needed and blocks["E"]):
        return {**first, "extension": {"needed": needed, "used": False, "blocks": 0}}
    extended = _evaluate_blocks(harness, store, [*blocks["R"], *blocks["E"]], tol,
                                draws=draws, seed=seed, inputs_approved=inputs_approved)
    return {**extended, "extension": {"needed": True, "used": True,
                                      "blocks": len(blocks["E"])}}


def _evaluate_blocks(
    harness: Harness, store: Mapping[str, Any], random_blocks: list[str], tol: Tolerances, *,
    draws: int, seed: int, inputs_approved: bool,
) -> dict[str, Any]:
    classes = _classes_of(harness, store["analyses"])
    ids = [a for klass in ("A", "B", "C") for a in store["analyses"][klass]]
    min_cor = harness.store.min_cor
    runs: dict[tuple[str, str], list[BlockRun]] = {
        (rule, scheme): list(harness.complete(ids, random_blocks, rule, scheme))
        for rule in RULES for scheme in SCHEMES
    }
    controls = {ai: klass for ai, klass in classes.items() if klass in ("B", "C")}
    compared: dict[str, int] = {}
    for scheme in SCHEMES:
        bad, counted = control_mismatches(runs["old", scheme], runs["corrected", scheme],
                                          controls)
        if bad:
            raise ValueError(
                f"{harness.store.label}: controls differ between the reference-N rules: "
                f"{bad[:5]}; neither rule changes their N, so the harness is at fault"
            )
        for klass, n in counted.items():
            compared[klass] = compared.get(klass, 0) + n
    names = {ai: harness.analyses[ai].analysis_id for ai in classes}
    tables = [target_rows(r, classes, "R", min_cor) for rs in runs.values() for r in rs]
    ineligible = {(r.block.block_id, str(r.scheme), names[ai], n, why)
                  for rs in runs.values() for r in rs for ai, n, why in r.ineligible}
    for analysis_id, blocks in store["blocks"]["S"].items():
        for rule in RULES:
            for scheme in SCHEMES:
                for r in harness.complete([analysis_id], blocks, rule, scheme):
                    tables.append(target_rows(r, classes, "S", min_cor))
                    ineligible |= {(r.block.block_id, str(r.scheme), names[ai], n, why)
                                   for ai, n, why in r.ineligible}
    production = _production_share(
        harness.complete(ids, random_blocks, "corrected", None), set(classes)
    )
    out = summarize(
        np.concatenate(tables) if tables else np.zeros(0, dtype=TARGET_DTYPE), tol,
        production=production, controls_identical=control_evidence(compared),
        inputs_approved=inputs_approved, ineligible=sorted(ineligible), draws=draws,
        seed=seed,
    )
    return {**out, "controls_compared": compared}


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
    r: dict[float, dict[tuple[str, int], float | None]] = {}
    for c in scales:
        r[c] = {
            (run.block.block_id, q.analysis_index): q.pearson_r
            for run in harness.complete(ids, block_ids, "corrected", None, z_scale=c)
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


# ── Plan (protocol §5) ───────────────────────────────────────────────────────────────────


def frozen_metadata(harness: Harness, analyses: Mapping[str, Sequence[str]]
                    ) -> dict[str, dict[str, Any]]:
    """The predeclared Analysis-level facts of each selected Analysis, as the release
    records them and before anything is hidden: its class, scope and ``sample_size``, its
    reference N under each rule (`ScoringPlan`) and its Observed MAF Floor. A plan freezes
    them; evaluation refuses a release whose facts differ (`verify_frozen`)."""
    out: dict[str, dict[str, Any]] = {}
    for klass, ids in analyses.items():
        for analysis_id in ids:
            ai = harness.analysis_index(analysis_id)
            a = harness.analyses[ai]
            out[analysis_id] = {
                "class": klass, "scope": a.sample_size_scope,
                "sample_size": float(a.sample_size),
                "reference_n": {r: float(harness.plans[r].reference_n.of(ai)) for r in RULES},
                "observed_maf_floor": harness.floors.get(ai),
            }
    return out


def verify_frozen(harness: Harness, entry: Mapping[str, Any]) -> None:
    """Refuse (`PlanRefused`) a release opened for evaluation unless it is the one the plan
    was drawn on: the same input files, the same bound panel and, for every selected
    Analysis, the same frozen metadata."""
    label = entry["label"]
    found = input_digests(harness.store.root, harness.store.byte_genome, hybrid=harness.hybrid)
    if found != entry["inputs"]:
        raise PlanRefused(f"{label}: the release's input files are not the plan's")
    if harness.bound.inputs.version != entry["panel_version"]:
        raise PlanRefused(
            f"{label}: the LD panel is {harness.bound.inputs.version}, not the plan's "
            f"{entry['panel_version']}"
        )
    now = frozen_metadata(harness, entry["analyses"])
    changed = sorted(a for a in now if now[a] != entry["frozen"].get(a))
    if changed:
        raise PlanRefused(
            f"{label}: the frozen Analysis metadata of {changed} has changed since the plan "
            "was drawn"
        )


def make_plan_store(
    harness: Harness, rule: StoreProtocol, protocol: Protocol, store_no: int
) -> dict[str, Any]:
    """One Store's entry of a plan, **unapproved**, drawn under ``protocol``.
    - Its classes, by `select_class` under ``rule``'s allocation, forced Analyses and
      exclusions; "all" takes the whole class.
    - The protocol's random blocks R, from the autosomes.
    - Its extension blocks E, outside R, from the seed stream ``[seed, 1, store_no, 1]``
      (protocol §8).
    - Up to the protocol's signal blocks per class-A Analysis, outside R and E.
    - The model (``rule``), the input files' digests, the bound panel's version, and the
      frozen metadata of every selected Analysis.
    Only Analyses production completes are drawn."""
    reference = harness.plans["corrected"].reference_n
    rows = []
    for ai, a in enumerate(harness.analyses):
        if ai not in reference:
            continue
        largest = reference.of(ai) if reference.known(ai) else None
        rows.append((a.analysis_id, a.sample_size_scope, float(a.sample_size), largest))
    classes = analysis_classes(rows, rule.exclude)
    analyses: dict[str, list[str]] = {}
    shortfall: dict[str, int] = {}
    for k, klass in enumerate(("A", "B", "C")):
        allocation = rule.allocation[klass]
        if allocation == "all":
            analyses[klass], shortfall[klass] = sorted(a for a, _ in classes[klass]), 0
            continue
        drawn = select_class(classes[klass], allocation, set(rule.forced.get(klass, ())),
                             (protocol.seed, 0, store_no, k))
        analyses[klass], shortfall[klass] = sorted(drawn["selected"]), drawn["shortfall"]
    autosomal = [b for b in harness.block_ids() if b.split("/", 1)[0] not in ("X", "Y", "MT")]
    rng = np.random.default_rng([protocol.seed, 1, store_no])
    take = min(protocol.random_blocks, len(autosomal))
    random_blocks = sorted(rng.choice(autosomal, take, replace=False).tolist()) if take else []
    rest = [b for b in autosomal if b not in set(random_blocks)]
    rng = np.random.default_rng([protocol.seed, 1, store_no, 1])
    take = min(protocol.extension_blocks, len(rest))
    extension = sorted(rng.choice(rest, take, replace=False).tolist()) if take else []
    drawn_blocks = set(random_blocks) | set(extension)
    signal = {
        a: signal_blocks(harness.observed_peaks(a, autosomal), drawn_blocks,
                         protocol.signal_blocks)
        for a in analyses["A"]
    }
    store = harness.store
    return {
        "label": store.label, "root": str(store.root), "ld_dir": str(store.ld_dir),
        "ancestry": store.ancestry, "byte_genome": str(store.byte_genome),
        "max_components": store.max_components, "min_cor": store.min_cor,
        "thresh": store.thresh, "approved": False,
        "inputs": input_digests(store.root, store.byte_genome, hybrid=harness.hybrid),
        "panel_version": harness.bound.inputs.version,
        "exclude": sorted(rule.exclude),
        "forced": {k: list(v) for k, v in rule.forced.items()},
        "analyses": analyses, "frozen": frozen_metadata(harness, analyses),
        "shortfall": shortfall, "population": {k: len(v) for k, v in classes.items()},
        "blocks": {"R": random_blocks, "E": extension, "S": signal},
    }


# ── Command line ─────────────────────────────────────────────────────────────────────────


def engine_revision() -> str:
    """The commit this code runs at, marked ``-dirty`` when the package or the benchmarks
    differ from it: a plan is drawn, and evaluated, only at a committed revision."""
    rev = git_rev()
    if not rev:
        return ""
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", "opengwasdb", "benchmarks"],
        capture_output=True, text=True, check=False, cwd=Path(__file__).resolve().parent.parent,
    ).stdout.strip()
    return f"{rev}-dirty" if changed else rev


def _store_input(label: str, paths: Mapping[str, Any], rule: StoreProtocol) -> StoreInput:
    """A Store's input: its paths as given, its model as the protocol fixes it."""
    return StoreInput(label, Path(paths["root"]), Path(paths["ld_dir"]), rule.ancestry,
                      Path(paths["byte_genome"]), rule.max_components, rule.min_cor,
                      rule.thresh)


def _evaluate(args: argparse.Namespace, protocol: Protocol) -> dict[str, Any]:
    plan = load_plan(args.plan, args.plan_sha256, protocol, engine_revision())
    tol = Tolerances.from_json(args.tolerances) if args.tolerances else Tolerances()
    stores = {}
    for entry in plan["stores"]:
        rule = protocol.stores[entry["label"]]
        with open_harness(_store_input(entry["label"], entry, rule)) as harness:
            verify_frozen(harness, entry)
            harness.min_eligible = protocol.min_eligible
            stores[entry["label"]] = evaluate_store(
                harness, entry, tol, draws=args.bootstrap, seed=protocol.seed,
                inputs_approved=True,
            )
    return {"stores": stores, "tolerances": tol.to_dict()}


def _zscale(args: argparse.Namespace, protocol: Protocol) -> dict[str, Any]:
    plan = load_plan(args.plan, args.plan_sha256, protocol, engine_revision())
    scales = [float(c) for c in args.scales.split(",")]
    out: dict[str, Any] = {"status": "z-scale sensitivity: not an accuracy result"}
    for entry in plan["stores"]:
        rule = protocol.stores[entry["label"]]
        with open_harness(_store_input(entry["label"], entry, rule)) as harness:
            verify_frozen(harness, entry)
            out[entry["label"]] = gate_sensitivity(harness, entry["analyses"],
                                                   entry["blocks"]["R"], scales)
    return out


def _plan(args: argparse.Namespace, protocol: Protocol) -> dict[str, Any]:
    """An unapproved plan of the Stores given (label, root, ld_dir, byte_genome each),
    drawn under ``protocol`` at a committed engine revision."""
    rev = engine_revision()
    if not rev or rev.endswith("-dirty"):
        raise PlanRefused(f"engine revision {rev or 'unknown'}: draw a plan at a commit")
    given = json.loads(Path(args.stores).read_text())
    stores = []
    for paths in given["stores"]:
        label = paths["label"]
        if label not in protocol.stores:
            raise PlanRefused(f"{label}: the protocol has no Store {label}")
        rule = protocol.stores[label]
        store_no = list(protocol.stores).index(label) + 1
        with open_harness(_store_input(label, paths, rule)) as harness:
            stores.append(make_plan_store(harness, rule, protocol, store_no))
    return {
        "protocol": {"name": protocol.name, "document_sha256": protocol.document_sha256},
        "seed": protocol.seed, "min_eligible": protocol.min_eligible, "engine_rev": rev,
        "stores": stores,
    }


def main(argv: Sequence[str] | None = None, protocol: Protocol = PROTOCOL_595) -> None:
    """The command line. ``protocol`` is `PROTOCOL_595`; only a test passes another, and
    none is offered on the command line."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="draw an unapproved plan under the protocol")
    plan.add_argument("--stores", type=Path, required=True,
                      help="JSON: {stores: [{label, root, ld_dir, byte_genome}]}")
    for name in ("evaluate", "zscale"):
        p = sub.add_parser(name)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--plan-sha256", required=True)
    sub.choices["evaluate"].add_argument("--tolerances", type=Path)
    sub.choices["evaluate"].add_argument("--bootstrap", type=int, default=1000)
    sub.choices["zscale"].add_argument("--scales", default="0.5,1,1.83,3")
    for p in sub.choices.values():
        p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    started = datetime.now(UTC)
    run = {"plan": _plan, "evaluate": _evaluate, "zscale": _zscale}[args.command]
    body = run(args, protocol)
    record = {
        "issue": "opengwas/opengwasdb#595", "command": args.command,
        "protocol": {"name": protocol.name, "document_sha256": protocol.document_sha256},
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "engine_rev": engine_revision(), "plan_sha256": getattr(args, "plan_sha256", None),
        **body,
    }
    args.out.write_text(strict_json(record) + "\n")
    print("wrote", args.out, file=sys.stderr)


if __name__ == "__main__":
    main()
