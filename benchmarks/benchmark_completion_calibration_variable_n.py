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

Evaluation of real Stores is gated (`evaluate`):
- the plan must name every input as approved;
- its sha256 must be given and match;
- every input's manifest sha256 must match.

Nothing runs without all three. Until the owner approves the inputs (protocol §11), the
harness is exercised only on synthetic fixtures (`tests/test_completion_calibration.py`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks._variable_n_holdout import (
    BINS,
    OUTCOMES,
    SCHEMES,
    HeldOut,
    Tolerances,
    band_calibration,
    beta_summary,
    classify,
    holdout,
    holdout_rng,
    interval_coverage,
    masking_reader,
    reference_scale,
    se_ratio,
    signal_errors,
    verdict,
)
from benchmarks._variable_n_plan import (
    analysis_classes,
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
    run_block,
)
from opengwasdb.completion.checkpoint import BlockCompletionResult
from opengwasdb.completion.genome import CompletionGenome, completion_genome
from opengwasdb.completion.impute import impute_z_block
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
from opengwasdb.store.observed_maf_floor import ObservedMafFloors, recorded_floors
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.hybrid import dense_component_path
from opengwasdb.store_reader.stats import association_statistics

#: The two reference-N rules compared on identical holdouts: ``old``, every Analysis at its
#: ``sample_size``; ``corrected``, an Analysis that keeps per-variant N at its largest
#: stored N over both components (#587).
RULES = ("old", "corrected")
#: A pair (Analysis, block) with fewer eligible observed rows is not held out, and counted.
MIN_ELIGIBLE = 50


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
    and their truths, and the pairs too small to hold out (analysis_index, eligible)."""

    block: LDBlock
    rule: str
    scheme: str | None
    result: BlockCompletionResult
    held: list[HeldOut]
    ineligible: list[tuple[int, int]] = field(default_factory=list)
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
                run.ineligible.append((ai, len(eligible)))
                return np.empty(0, dtype=np.int64)
            key = (self.store.label, self.analyses[ai].analysis_id, blk.block_id, scheme)
            return holdout(eligible, scheme, holdout_rng(*key))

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
            raise ValueError(f"LD block {block.block_id} did not load")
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

#: The columns of a target table, one row per hidden target per rule and scheme.
COLUMNS = (
    "rule", "scheme", "block_set", "klass", "ai", "block_id", "z_obs", "se_obs", "n_obs",
    "n_ref", "eaf", "outcome", "fill_z", "fill_se", "code", "pearson_r",
)


def target_rows(
    run: BlockRun, harness: Harness, classes: Mapping[int, str], block_set: str
) -> dict[str, np.ndarray]:
    """One run's hidden targets with their truths, what became of each (`classify`) and,
    where filled, the fill. An Analysis without N is held at its reference N (``n_obs`` =
    ``n_ref``), so its truth is its z."""
    quality = {q.analysis_index: q for q in run.result.quality_rows}
    fills = run.result.fills
    eaf = run.block.eaf_for_a1()
    maf = np.minimum(eaf, 1.0 - eaf)
    parts: list[dict[str, np.ndarray]] = []
    for h in run.held:
        ai, rows = h.analysis_index, h.rows
        mine = fills[fills["analysis_index"] == ai]
        at = {int(i): k for k, i in enumerate(mine["local_index"])}
        below = rows[maf[rows] < run.floors[ai]]
        r = quality[ai].pearson_r
        outcome = classify(rows, mine["local_index"], below, r, harness.store.min_cor)
        k = np.array([at.get(int(i), -1) for i in rows])
        has = k >= 0
        n_ref = run.reference_n[ai]
        size = len(rows)
        fill_z, fill_se = np.full(size, np.nan), np.full(size, np.nan)
        code = np.zeros(size, dtype=np.int64)
        fill_z[has], fill_se[has], code[has] = (
            mine["z"][k[has]], mine["se"][k[has]], mine["r2_code"][k[has]]
        )
        parts.append({
            "rule": np.full(size, run.rule), "scheme": np.full(size, run.scheme),
            "block_set": np.full(size, block_set), "klass": np.full(size, classes[ai]),
            "ai": np.full(size, ai), "block_id": np.full(size, run.block.block_id),
            "z_obs": h.z, "se_obs": h.se,
            "n_obs": np.full(size, n_ref) if h.n is None else h.n,
            "n_ref": np.full(size, n_ref), "eaf": eaf[rows], "outcome": outcome,
            "fill_z": fill_z, "fill_se": fill_se, "code": code,
            "pearson_r": np.full(size, np.nan if r is None else r),
        })
    return {c: np.concatenate([p[c] for p in parts]) if parts else np.empty(0) for c in COLUMNS}


def control_mismatches(
    old: Sequence[BlockRun], corrected: Sequence[BlockRun], controls: Collection[int]
) -> list[str]:
    """The controls (classes B and C) whose fills or r differ between the rules on the same
    block and holdout: each is a harness fault, since neither rule changes their N."""
    out: list[str] = []
    for a, b in zip(old, corrected, strict=True):
        assert (a.block.block_id, a.scheme) == (b.block.block_id, b.scheme)
        qa = {q.analysis_index: q for q in a.result.quality_rows}
        qb = {q.analysis_index: q for q in b.result.quality_rows}
        for ai in controls:
            fa = a.result.fills[a.result.fills["analysis_index"] == ai]
            fb = b.result.fills[b.result.fills["analysis_index"] == ai]
            if fa.tobytes() != fb.tobytes() or qa.get(ai) != qb.get(ai):
                out.append(f"{a.block.block_id} {a.scheme} Analysis {ai}")
    return out


def _cat(tables: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    kept = [t for t in tables if len(t["rule"])]
    if not kept:
        return {c: np.empty(0) for c in COLUMNS}
    return {c: np.concatenate([t[c] for t in kept]) for c in COLUMNS}


def _bootstrap(
    stat: Callable[[np.ndarray], float | None], clusters: np.ndarray, draws: int,
    rng: np.random.Generator,
) -> list[float] | None:
    """A cluster bootstrap's 95% percentile interval of ``stat`` (a function of a row mask),
    resampling (Analysis, block) pairs; None with fewer than two pairs or no draws."""
    ids = np.unique(clusters)
    if len(ids) < 2 or draws < 1:
        return None
    rows = {c: np.flatnonzero(clusters == c) for c in ids}
    values = []
    for _ in range(draws):
        pick = np.concatenate([rows[c] for c in rng.choice(ids, len(ids), replace=True)])
        mask = np.zeros(len(clusters), dtype=bool)
        mask[pick] = True
        v = stat(mask)
        if v is not None and np.isfinite(v):
            values.append(v)
    if not values:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def _within(value: float | None, bounds: tuple[float, float]) -> str:
    if value is None or not np.isfinite(value):
        return "absent"
    return "pass" if bounds[0] <= value <= bounds[1] else "fail"


def _worst(statuses: Iterable[str]) -> str:
    order = ("fail", "inconclusive", "absent", "sparse", "pass")
    seen = list(statuses)
    return next((s for s in order if s in seen), "absent")


def scheme_measures(
    t: Mapping[str, np.ndarray], tol: Tolerances, scheme: str,
    production_share: Mapping[float, float] | None, draws: int, rng: np.random.Generator,
) -> dict[str, Any]:
    """T1-T5 for one scheme's filled targets ``t`` (already restricted to the verdict's
    rows), with cluster-bootstrap intervals."""
    s = reference_scale(t["fill_z"], t["code"], t["z_obs"], t["n_obs"], t["n_ref"])
    ok = ~s["zero_score"]
    clusters = np.char.add(np.char.add(t["block_id"].astype(str), "|"), t["ai"].astype(str))
    bands = band_calibration(s["r2"][ok], s["imp"][ok], s["obs"][ok], clusters[ok],
                             t["ai"][ok], tol, scheme, production_share)
    rho = se_ratio(t["fill_se"], s["r2"], t["se_obs"], t["n_obs"], t["n_ref"])
    # Beta as the Store Reader derives it from a stored z and SE (ADR 0104): the fill's
    # beta from its Z and SE, the truth's from the hidden z and SE.
    beta_imp = association_statistics(t["fill_z"], t["fill_se"]).beta
    beta_obs = association_statistics(t["z_obs"], t["se_obs"]).beta
    mid, high = ok & (s["r2"] >= 0.5), ok & (s["r2"] >= 0.8)
    band6 = ok & (s["r2"] >= 0.6) & (s["r2"] < 0.8)

    def median_rho(m: np.ndarray) -> float | None:
        return float(np.median(rho[m & mid])) if (m & mid).any() else None

    def slope(m: np.ndarray) -> float | None:
        out = beta_summary(beta_imp[m & high], beta_obs[m & high])["slope"]
        return None if out is None else float(out)

    def coverage(m: np.ndarray) -> float | None:
        out = interval_coverage(beta_imp[m], beta_obs[m], t["fill_se"][m])["share"]
        return None if out is None else float(out)

    every = np.ones(len(ok), dtype=bool)
    t3, t4 = median_rho(every), slope(every)
    high_cov, mid_cov = coverage(high), coverage(band6)
    t5 = _worst([
        "absent" if high_cov is None else ("pass" if high_cov >= tol.coverage_high else "fail"),
        "absent" if mid_cov is None else ("pass" if mid_cov >= tol.coverage_mid else "fail"),
    ])

    def error(m: np.ndarray) -> float | None:
        out = band_calibration(s["r2"][ok & m], s["imp"][ok & m], s["obs"][ok & m],
                               clusters[ok & m], t["ai"][ok & m], tol, scheme)["error"]
        return None if out is None else float(out)

    return {
        "targets": int(len(ok)), "zero_score": int(s["zero_score"].sum()), "bands": bands,
        "T1": bands["T1"], "T2": bands["T2"],
        "error_ci": _bootstrap(error, clusters, draws, rng),
        "median_rho": t3, "rho_ci": _bootstrap(median_rho, clusters, draws, rng),
        "T3": _within(t3, tol.se_ratio),
        "beta": beta_summary(beta_imp[high], beta_obs[high]),
        "slope_ci": _bootstrap(slope, clusters, draws, rng), "T4": _within(t4, tol.beta_slope),
        "coverage_high": interval_coverage(beta_imp[high], beta_obs[high], t["fill_se"][high]),
        "coverage_mid": interval_coverage(beta_imp[band6], beta_obs[band6], t["fill_se"][band6]),
        "coverage_high_ci": _bootstrap(lambda m: coverage(m & high), clusters, draws, rng),
        "T5": t5,
    }


def fill_coverage(t: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """Each (rule, scheme, block set, class)'s hidden targets by outcome, with the
    denominator: fill coverage, apart from interval coverage."""
    out = []
    keys = sorted({(str(r), str(s), str(b), str(k)) for r, s, b, k in
                   zip(t["rule"], t["scheme"], t["block_set"], t["klass"], strict=True)})
    for rule, scheme, block_set, klass in keys:
        m = ((t["rule"] == rule) & (t["scheme"] == scheme) & (t["block_set"] == block_set)
             & (t["klass"] == klass))
        counts = {o: int(np.sum(t["outcome"][m] == o)) for o in OUTCOMES}
        out.append({"rule": rule, "scheme": scheme, "block_set": block_set, "class": klass,
                    "targets": int(m.sum()), **counts})
    return out


def summarize(
    t: Mapping[str, np.ndarray], tol: Tolerances, *, production: Mapping[str, Any],
    controls_identical: bool | None, inputs_approved: bool | None, ineligible: int,
    draws: int, seed: int,
) -> dict[str, Any]:
    """One ancestry's results: fill coverage of every target; the verdict's measures (the
    corrected rule, random blocks, classes A and B, full-N targets at panel MAF from
    `Tolerances.maf_min`), per scheme; the same for the old rule, the controls and the
    lower-N strata, reported only; signal errors over random and signal blocks; and the
    offered verdict."""
    rng = np.random.default_rng([seed, 9])
    filled = t["outcome"] == "filled"
    maf = np.minimum(t["eaf"], 1.0 - t["eaf"])
    share = np.where(t["n_ref"] > 0, t["n_obs"] / t["n_ref"], np.nan)
    common = filled & (maf >= tol.maf_min)
    strata = {"full": share >= tol.full_n, "mid": (share >= 0.5) & (share < tol.full_n),
              "low": share < 0.5}

    def rows(rule: str, scheme: str, classes: tuple[str, ...], stratum: str) -> dict:
        m = (common & (t["rule"] == rule) & (t["scheme"] == scheme)
             & (t["block_set"] == "R") & np.isin(t["klass"], classes) & strata[stratum])
        return {c: t[c][m] for c in COLUMNS}

    measures: dict[str, Any] = {}
    for rule in RULES:
        for scheme in SCHEMES:
            for name, classes in (("variable_n", ("A", "B")), ("controls", ("C",))):
                for stratum in strata:
                    key = f"{rule}/{scheme}/{name}/{stratum}"
                    measures[key] = scheme_measures(
                        rows(rule, scheme, classes, stratum), tol, scheme, production["share"],
                        draws if (rule, name, stratum) == ("corrected", "variable_n", "full")
                        else 0, rng,
                    )
    corrected = t["rule"] == "corrected"
    signal = signal_errors(filled[corrected], t["fill_z"][corrected], t["z_obs"][corrected], tol)
    evidence = {
        test: _worst(measures[f"corrected/{s}/variable_n/full"][test] for s in SCHEMES)
        for test in ("T1", "T2", "T3", "T4", "T5")
    }
    evidence["T6"] = signal["T6"]
    offered = verdict(evidence, controls_identical=controls_identical,
                      inputs_approved=inputs_approved,
                      tolerances_approved=tol.approval["approved"])
    controls_fail = [
        test for test in ("T1", "T2", "T3", "T4", "T5")
        if _worst(measures[f"corrected/{s}/controls/full"][test] for s in SCHEMES) == "fail"
    ]
    offered["not_n_specific"] = sorted(set(controls_fail) & {
        test for test, status in evidence.items() if status == "fail"})
    return {
        "targets": int(len(t["rule"])), "ineligible_pairs": ineligible,
        "zero_scores": int(np.sum(filled & (t["code"] == 0))),
        "fill_coverage": fill_coverage(t), "measures": measures, "signal": signal,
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
    ] or [np.empty(0)])
    r2 = codes.astype(np.float64) / 254.0
    if not len(r2):
        return {"fills": 0, "share": None}
    return {"fills": int(len(r2)),
            "share": {lo: float(np.mean((r2 >= lo) & (r2 < hi)))
                      for lo, hi in zip(BINS[:-1], BINS[1:], strict=True)}}


def extension_needed(summary: Mapping[str, Any]) -> bool:
    """Whether R is to be extended once (protocol §8, owner ruling of 17 Dec 2026). That is
    when the verdict's T1 is inconclusive under either scheme: a sparse band from 0.5 holds
    a material share of production's fills."""
    return any(summary["measures"][f"corrected/{s}/variable_n/full"]["T1"] == "inconclusive"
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
    runs: dict[tuple[str, str], list[BlockRun]] = {
        (rule, scheme): list(harness.complete(ids, random_blocks, rule, scheme))
        for rule in RULES for scheme in SCHEMES
    }
    controls = [ai for ai, klass in classes.items() if klass in ("B", "C")]
    for scheme in SCHEMES:
        bad = control_mismatches(runs["old", scheme], runs["corrected", scheme], controls)
        if bad:
            raise ValueError(
                f"{harness.store.label}: controls differ between the reference-N rules: "
                f"{bad[:5]}; neither rule changes their N, so the harness is at fault"
            )
    tables = [target_rows(r, harness, classes, "R") for rs in runs.values() for r in rs]
    ineligible = {(r.block.block_id, r.scheme, ai) for rs in runs.values()
                  for r in rs for ai, _ in r.ineligible}
    for analysis_id, blocks in store["blocks"]["S"].items():
        for rule in RULES:
            for scheme in SCHEMES:
                for r in harness.complete([analysis_id], blocks, rule, scheme):
                    tables.append(target_rows(r, harness, classes, "S"))
                    ineligible |= {(r.block.block_id, r.scheme, ai) for ai, _ in r.ineligible}
    production = _production_share(
        harness.complete(ids, random_blocks, "corrected", None), set(classes)
    )
    return summarize(
        _cat(tables), tol, production=production,
        controls_identical=True if controls else None, inputs_approved=inputs_approved,
        ineligible=len(ineligible), draws=draws, seed=seed,
    )


def gate_sensitivity(
    harness: Harness, analysis_ids: Sequence[str], block_ids: Sequence[str],
    scales: Sequence[float],
) -> dict[str, Any]:
    """Z2 of protocol §9, apart from accuracy: each pair's gate r with every observed z
    multiplied by each scale (corrected rule, nothing hidden), and how many pairs' gate
    decisions differ from scale 1, with undefined r counted."""
    if 1.0 not in scales:
        raise ValueError("the scales must include 1, the approved model")
    r: dict[float, dict[tuple[str, int], float | None]] = {}
    for c in scales:
        r[c] = {
            (run.block.block_id, q.analysis_index): q.pearson_r
            for run in harness.complete(analysis_ids, block_ids, "corrected", None, z_scale=c)
            for q in run.result.quality_rows
        }

    def accepted(v: float | None) -> bool:
        return v is not None and np.isfinite(v) and v >= harness.store.min_cor

    base = r[1.0]
    return {
        "pairs": len(base),
        "by_scale": {
            str(c): {
                "accepted": sum(accepted(v) for v in r[c].values()),
                "undefined_r": sum(v is None or not np.isfinite(v) for v in r[c].values()),
                "flips_from_1": sum(accepted(r[c][k]) != accepted(base[k]) for k in base),
            }
            for c in scales
        },
        "status": "z-scale sensitivity: not an accuracy result (protocol §9)",
    }


def refit_probe(
    path: Path, reference_ns: Sequence[float], scales: Sequence[float], weight_n: float
) -> list[float]:
    """Z1 of protocol §9: one dumped fit input (``z``, ``n``, ``vectors``, ``values``) refit as
    `dryrun/587-refn/refit.py` did. The gate r at each reference N (z~ and weights for it);
    at each scale of z with the weights fixed at ``weight_n``; and unweighted."""
    d = np.load(path, allow_pickle=True)
    z, n, vectors, values = d["z"], d["n"], d["vectors"], d["values"]
    tags = np.isfinite(z)
    out = []
    for ref in reference_ns:
        zt = np.full_like(z, np.nan)
        zt[tags] = z[tags] * np.sqrt(ref / n[tags])
        w = np.zeros_like(z)
        w[tags] = np.minimum(1, n[tags] / ref)
        out.append(impute_z_block(zt, vectors, values, min_cor=0.0, sample_weight=w)[1])
    w = np.zeros_like(z)
    w[tags] = np.minimum(1, n[tags] / weight_n)
    for c in scales:
        out.append(impute_z_block(z * c, vectors, values, min_cor=0.0, sample_weight=w)[1])
    out.append(impute_z_block(z, vectors, values, min_cor=0.0)[1])
    return [float(v) for v in out]


# ── Plan (protocol §5) ───────────────────────────────────────────────────────────────────


def make_plan_store(
    harness: Harness, *, allocation: Mapping[str, Any], forced: Mapping[str, Collection[str]],
    exclude: Collection[str], n_random: int, k_signal: int, seed: int, store_no: int,
    n_extension: int = 40,
) -> dict[str, Any]:
    """One Store's entry of a plan, **unapproved**: its classes drawn by `select_class`,
    ``n_random`` autosomal random blocks and up to ``k_signal`` signal blocks per class-A
    Analysis. It also draws ``n_extension`` predefined extension blocks E, from the seed
    stream ``[seed, 1, store_no, 1]`` and outside R, for a material sparse band (protocol
    §8). Signal blocks lie outside R and E. Only Analyses production completes are drawn."""
    reference = harness.plans["corrected"].reference_n
    rows = []
    for ai, a in enumerate(harness.analyses):
        if ai not in reference:
            continue
        largest = reference.of(ai) if reference.known(ai) else None
        rows.append((a.analysis_id, a.sample_size_scope, float(a.sample_size), largest))
    classes = analysis_classes(rows, exclude)
    analyses: dict[str, list[str]] = {}
    shortfall: dict[str, int] = {}
    for k, klass in enumerate(("A", "B", "C")):
        drawn = select_class(classes[klass], allocation[klass], set(forced.get(klass, ())),
                             (seed, 0, store_no, k))
        analyses[klass], shortfall[klass] = sorted(drawn["selected"]), drawn["shortfall"]
    autosomal = [b for b in harness.block_ids() if b.split("/", 1)[0] not in ("X", "Y", "MT")]
    rng = np.random.default_rng([seed, 1, store_no])
    take = min(n_random, len(autosomal))
    random_blocks = sorted(rng.choice(autosomal, take, replace=False).tolist()) if take else []
    rest = [b for b in autosomal if b not in set(random_blocks)]
    rng = np.random.default_rng([seed, 1, store_no, 1])
    take = min(n_extension, len(rest))
    extension = sorted(rng.choice(rest, take, replace=False).tolist()) if take else []
    drawn = set(random_blocks) | set(extension)
    signal = {
        a: signal_blocks(harness.observed_peaks(a, autosomal), drawn, k_signal)
        for a in analyses["A"]
    }
    root = Path(harness.store.root)
    return {
        "label": harness.store.label, "root": str(root), "ld_dir": str(harness.store.ld_dir),
        "ancestry": harness.store.ancestry, "byte_genome": str(harness.store.byte_genome),
        "max_components": harness.store.max_components,
        "manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
        "approved": False, "analyses": analyses, "shortfall": shortfall,
        "population": {k: len(v) for k, v in classes.items()},
        "blocks": {"R": random_blocks, "E": extension, "S": signal},
    }


# ── Command line ─────────────────────────────────────────────────────────────────────────


def _git_rev() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=False, cwd=Path(__file__).resolve().parent)
    return out.stdout.strip()


def _store_input(entry: Mapping[str, Any]) -> StoreInput:
    return StoreInput(entry["label"], Path(entry["root"]), Path(entry["ld_dir"]),
                      entry["ancestry"], Path(entry["byte_genome"]), entry["max_components"])


def _evaluate(args: argparse.Namespace) -> dict[str, Any]:
    plan = load_plan(args.plan, args.plan_sha256)
    tol = Tolerances.from_json(args.tolerances) if args.tolerances else Tolerances()
    stores = {}
    for entry in plan["stores"]:
        with open_harness(_store_input(entry)) as harness:
            harness.min_eligible = int(plan.get("min_eligible", MIN_ELIGIBLE))
            stores[entry["label"]] = evaluate_store(
                harness, entry, tol, draws=args.bootstrap, seed=int(plan["seed"]),
                inputs_approved=True,
            )
    return {"stores": stores, "tolerances": tol.to_dict()}


def _zscale(args: argparse.Namespace) -> dict[str, Any]:
    plan = load_plan(args.plan, args.plan_sha256)
    scales = [float(c) for c in args.scales.split(",")]
    out: dict[str, Any] = {"status": "z-scale sensitivity: not an accuracy result"}
    for entry in plan["stores"]:
        ids = [a for klass in ("A", "B", "C") for a in entry["analyses"][klass]]
        with open_harness(_store_input(entry)) as harness:
            out[entry["label"]] = gate_sensitivity(harness, ids, entry["blocks"]["R"], scales)
    return out


def _plan(args: argparse.Namespace) -> dict[str, Any]:
    spec = json.loads(Path(args.spec).read_text())
    stores = []
    for k, entry in enumerate(spec["stores"], start=1):
        with open_harness(_store_input(entry)) as harness:
            stores.append(make_plan_store(
                harness, allocation=entry["allocation"], forced=entry.get("forced", {}),
                exclude=set(entry.get("exclude", ())), n_random=int(spec["random_blocks"]),
                k_signal=int(spec["signal_blocks"]), seed=int(spec["seed"]), store_no=k,
                n_extension=int(spec.get("extension_blocks", 40)),
            ))
    return {"protocol": spec.get("protocol"), "seed": int(spec["seed"]),
            "min_eligible": int(spec.get("min_eligible", MIN_ELIGIBLE)), "stores": stores}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="draw an unapproved plan from a spec")
    plan.add_argument("--spec", type=Path, required=True)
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
    body = {"plan": _plan, "evaluate": _evaluate, "zscale": _zscale}[args.command](args)
    record = {
        "issue": "opengwas/opengwasdb#595", "command": args.command,
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"), "git_rev": _git_rev(),
        "plan_sha256": getattr(args, "plan_sha256", None), **body,
    }
    args.out.write_text(json.dumps(record, indent=1, default=_json_default) + "\n")
    print("wrote", args.out, file=sys.stderr)


def _json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"{type(value).__name__} is not JSON")


if __name__ == "__main__":
    main()
