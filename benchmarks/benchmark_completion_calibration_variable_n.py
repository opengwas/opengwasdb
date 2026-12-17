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
production's. The tolerances are **proposed**. The verdict is offered for the owner to agree.

Evaluation of real Stores is gated (`evaluate`):
- the plan must name every input as approved;
- its sha256 must be given and match;
- every input's manifest sha256 must match.

Nothing runs without all three. Until the owner approves the inputs (protocol §11), the
harness is exercised only on synthetic fixtures (`tests/test_completion_calibration.py`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# The pinned production Dense reader and row matching (protocol §3, decision D5): private
# to `layouts.dense.complete`, read here exactly as a completion reads them, and held to
# production by the parity test.
from benchmarks._variable_n_holdout import HeldOut, holdout, holdout_rng, masking_reader
from opengwasdb.completion.ancestry_filter import derive_impute_analysis_ids
from opengwasdb.completion.block import REGION_CAP_BP, ObservedRead, ScoringPlan, run_block
from opengwasdb.completion.checkpoint import BlockCompletionResult
from opengwasdb.completion.genome import CompletionGenome, completion_genome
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
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.hybrid import dense_component_path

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
        self._chromosomes: dict[str, tuple[dict[str, LDBlock], dict[str, frozenset[str]]]] = {}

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
        scheme: str | None,
    ) -> Iterator[BlockRun]:
        """Each block completed for ``analysis_ids`` under ``rule``, with ``scheme``'s
        holdout hidden (None: nothing hidden)."""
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
                            rule, scheme)

    def _run(
        self, block: LDBlock, ceded: frozenset[str], selected: list[int], rule: str,
        scheme: str | None,
    ) -> BlockRun:
        scoring = self.plans[rule].block(block.block_id, selected)
        task = _BlockTask(
            tsv_path=block.tsv_path, source_path=self.dense, min_cor=self.store.min_cor,
            thresh=self.store.thresh, checkpoint_path=Path("/nonexistent"), placement=None,
            ceded=ceded, scoring=scoring, max_components=self.store.max_components,
            panel=self.bound.opened,
        )
        run = BlockRun(
            block, rule, scheme, BlockCompletionResult(block.block_id, []), [],
            reference_n={i: scoring.reference_n.of(i) for i in selected},
            floors={i: self.floors.of(i) for i in selected},
        )
        stored = self._stored_n(block.alids)
        eaf = block.eaf_for_a1()
        named = np.array([a is not None and a not in ceded for a in block.alids], dtype=bool)

        def choose(blk: LDBlock, ai: int, read: ObservedRead) -> np.ndarray:
            if scheme is None:
                return np.empty(0, dtype=np.int64)
            ok = np.isfinite(read[0]) & np.isfinite(read[1]) & named & (eaf > 0) & (eaf < 1)
            if stored is not None and ai in stored:
                ok &= np.isfinite(stored[ai])
            eligible = np.flatnonzero(ok)
            if len(eligible) < MIN_ELIGIBLE:
                run.ineligible.append((ai, len(eligible)))
                return np.empty(0, dtype=np.int64)
            key = (self.store.label, self.analyses[ai].analysis_id, blk.block_id, scheme)
            return holdout(eligible, scheme, holdout_rng(*key))

        result = run_block(
            block.tsv_path, self.store.thresh, self.store.min_cor, REGION_CAP_BP,
            masking_reader(_make_reader(task), choose, run.held),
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


def _floors(root: Path, dense_store: object, hybrid: bool) -> ObservedMafFloors:
    """Production's floors: a Dense release's (`observed_maf_floor_of`); a Hybrid's as its
    build recorded them over both components (#568). A Hybrid recording none is refused
    rather than floored over its Dense Component alone."""
    if not hybrid:
        return observed_maf_floor_of(dense_store)  # type: ignore[arg-type]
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
