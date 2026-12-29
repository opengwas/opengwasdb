"""Splice's proof (ADR 0112 §8b): the spliced axis held to SOURCE's and the Increment's, the
cell proof of every kept and added Analysis, Rho, the §7 names, the dropped-id and
pruned-ALID probes, and the answer proof. `release.py` runs it before it publishes, and
`--prove-only` runs it again on a release a splice wrote; it reads both releases and
writes nothing.
"""

from __future__ import annotations

import filecmp
import logging
import queue
import threading
import time
from collections.abc import Callable, Generator, Iterator, Mapping
from collections.abc import Set as AbstractSet
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from opengwasdb.admission.membership import AdmissionMembershipError, read_membership_counts
from opengwasdb.encoding.codec import (
    StoreCodec,
    decoded_se_differs,
    float16_se_spacing,
)
from opengwasdb.layouts.hybrid.increment import BUILD_INPUTS, PinError, require_splice_formats
from opengwasdb.model.analyses import COMPLETION_REFERENCE_N, SPLICE_OPTIONAL_COLUMNS
from opengwasdb.splice.cells import prove_cells
from opengwasdb.splice.cpra import cpra_origins, is_none
from opengwasdb.splice.overflow import prove_overflow_cells
from opengwasdb.splice.reference_n import filled_value
from opengwasdb.splice.release import (
    IndexMap,
    SpliceError,
    SplicePlan,
    SpliceProofError,
    _added_pairs,
    axis_file,
    kept_pairs,
    spliced_spaces,
)
from opengwasdb.store.arrays import mask_plane, observed_cells
from opengwasdb.store.collisions import COLLISIONS, CollisionRecord, CollisionRecordError, recorded
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import UnknownAnalysisError, read_analyses
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.format import CPRA_FORMAT_VERSION, UnsupportedFormatVersion
from opengwasdb.store_reader.guard import ReleaseIdentity
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.manifest import release_spaces
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.variants.axis import alid_record

log = logging.getLogger(__name__)

# ── the proof (§8b) ───────────────────────────────────────────────────────────


def prove_splice(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity, *, n_workers: int = 1,
    beside: Beside | None = None,
) -> dict[str, Any]:
    """The splice proof (§8b): the spliced axis held to SOURCE's first (`_require_axis`),
    then the cell proof, the dropped-id and pruned-ALID probes, and the answer proof;
    raises `SpliceProofError` naming every difference of them all. `identity` is the
    spliced release's, as splice minted it. The cell proof's Dense part is one banded pass
    over the three releases' grids, and its Overflow part one over spans of segments, each
    on ``n_workers`` (`splice_cells`, `splice_overflow`, #599). The answer proof runs on a
    thread of its own, beside the rest where memory holds both (`_walks_begun`). Returns
    the counts.

    ``beside`` (`validate`, `Beside`) runs here once the cells are proved, beside the answer
    walks still walking, as soon as memory holds it with them (`_Walks.room_for`). Each of
    the two fails the call by its own error, and a failure of both is the proof's, naming
    validate's beside it (`_failed_beside`): neither hides the other."""
    with _step("the shared axis"):
        _require_axis(plan, staged, identity)
    with _walks_begun(plan, staged, identity, n_workers) as walks:
        with _step("names and admission"):
            found = list(_prove_names(plan, staged)) if plan.hybrid else []
            found.extend(_prove_admission(plan, staged))
        with _step("the Dense cell proof"):
            dense = prove_cells(plan, staged, n_workers)
        found.extend(dense.kept)
        found.extend(dense.added if plan.add is not None else [])
        if plan.hybrid:
            with _step("the Overflow cell proof"):
                found.extend(_prove_overflow(plan, staged, identity, n_workers))
        else:
            found.extend(_prove_per_variant(plan, staged))
        with _step("Rho and the dropped and pruned probes"):
            found.extend(_prove_rho(plan, staged, n_workers))
            found.extend(_probe_dropped_and_pruned(plan, staged))
        if beside is not None:
            walks.room_for(VALIDATE_BYTES)
            with _step("validate, beside the answer walks"):
                beside()
        with _step("the answer proof, after the rest"), _failed_beside(beside):
            answers, differences = walks.verdict()
    found.extend(differences)
    with _failed_beside(beside):
        _refuse_differences(found)
    if beside is not None and beside.error is not None:
        raise beside.error
    return {
        "kept_analyses": plan.n_kept,
        "added_analyses": len(plan.added_ids),
        "dense_cells": dense.cells,
        "refused_ids": list(plan.dropped_only),
        "pruned_variants_absent": len(plan.removed_alids),
        "answer_proof": answers,
    }


def _prove_overflow(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity, n_workers: int,
) -> list[str]:
    """The Overflow cell proof's differences (`splice.overflow`)."""
    overflow = prove_overflow_cells(plan, staged, spliced_spaces(identity), n_workers)
    return [*overflow.kept, *(() if plan.add is None else (*overflow.added, *overflow.eaf))]


#: What `validate` holds while it runs beside the answer walks (`prove_splice`'s
#: ``beside``): on OGS-00011 at 32 workers, inside `--prove-only`, its process tree, the
#: proof's parent included, peaked at 49.8 GiB (53 GB, #599 round 14); here 56 GiB.
VALIDATE_BYTES = 56 * 2**30


class Beside:
    """What a caller runs beside the answer walks once the cells are proved (`prove_splice`'s
    ``beside``): `validate`, on the calling thread. Its result, or the error it raised,
    which `prove_splice` raises where the proof passed and names beside the proof's where
    it did not; and its wall time, `None` until it has run."""

    def __init__(self, run: Callable[[], Any]) -> None:
        self.run = run
        self.result: Any = None
        self.error: Exception | None = None
        self.seconds: float | None = None

    def __call__(self) -> None:
        started = time.perf_counter()
        try:
            self.result = self.run()
        except Exception as error:  # raised by `prove_splice`, after the walks have ended
            error.add_note("raised by validate, run beside the splice proof's answer walks")
            self.error = error
        self.seconds = round(time.perf_counter() - started, 3)


@contextmanager
def _failed_beside(beside: Beside | None) -> Iterator[None]:
    """A proof failure raised in the block, naming ``beside``'s failure too, if it failed:
    a note for any error, and in the message of a `SpliceError`, which the CLI prints as
    its message alone."""
    try:
        yield
    except Exception as error:
        if beside is None or beside.error is None:
            raise
        also = f"validate failed too: {type(beside.error).__name__}: {beside.error}"
        if isinstance(error, SpliceProofError):
            raise SpliceProofError(f"{error}; {also}", error.differences) from beside.error
        if isinstance(error, SpliceError):
            raise SpliceError(f"{error}; {also}") from beside.error
        error.add_note(also)
        raise


class _Walks:
    """The answer proof (`_answer_proof`) on a thread of its own (`_walks_begun`): begun at
    once, or when first waited on; the question sets it has judged, counted as each is;
    and its verdict, raised as the walks raised it.

    While it walks, this process's BLAS runs on one thread (`single_threaded_blas`), held
    from just before the thread starts until it has ended. Its walks fork pools beside the
    rest of the proof, and a fork while another thread runs a multi-threaded DGEMM -- Rho's
    sums (`rho._NullSums`) -- stops both for good in OpenBLAS's fork handler (28 Dec 2026).
    On OGS-00011 Rho's sums then take about 147 s on one thread, against 34 s on eight;
    begun after the cells, the walks cost Rho nothing."""

    def __init__(self, plan: SplicePlan, staged: Path, identity: ReleaseIdentity,
                 n_workers: int, beside: int) -> None:
        self._args = (plan, staged, identity, n_workers, beside)
        self._plan, self._n_workers = plan, n_workers
        self._judged = threading.Condition()
        self._done = 0
        self._ended = False
        self._verdict: list[tuple[Judged | None, BaseException | None]] = []
        self._thread = threading.Thread(target=self._run, name="answer proof", daemon=True)
        self._one_blas_thread = ExitStack()

    def begin(self) -> None:
        if not self._thread.is_alive() and not self._verdict:
            from opengwasdb.build.ordered_pool import single_threaded_blas

            self._one_blas_thread.enter_context(single_threaded_blas())
            try:
                self._thread.start()
            except BaseException:
                self._one_blas_thread.close()
                raise

    def _run(self) -> None:
        try:
            self._verdict.append((_answer_proof(*self._args, self._set_judged), None))
        except BaseException as error:  # raised again where the verdict is asked for
            if isinstance(error, Exception):
                error.add_note("raised by the splice proof's answer walks")
            self._verdict.append((None, error))
        finally:
            with self._judged:
                self._ended = True
                self._judged.notify_all()

    def _set_judged(self, kind: str) -> None:
        with self._judged:
            self._done += 1
            self._judged.notify_all()

    def room_for(self, held: int) -> None:
        """Wait, the walks begun, until no more question sets are left walking than memory
        holds beside ``held`` bytes more (`_sets_at_once`, read now), or the walks end."""
        self.begin()
        kinds = len(_kinds(self._plan))
        fit = _sets_at_once(self._plan, self._n_workers, held)
        with self._judged:
            log.info("validate waits for the answer walks until at most %d question set(s) "
                     "walk beside its %d MiB: %d of %d walking", fit, held >> 20,
                     kinds - self._done, kinds)
            self._judged.wait_for(lambda: self._ended or kinds - self._done <= fit)

    def verdict(self) -> Judged:
        self.begin()
        self._thread.join()
        found, error = self._verdict[0]
        if error is not None:
            raise error
        assert found is not None
        return found

    def join(self) -> None:
        if self._thread.is_alive():
            self._thread.join()
        self._one_blas_thread.close()


@contextmanager
def _walks_begun(plan: SplicePlan, staged: Path, identity: ReleaseIdentity,
                 n_workers: int) -> Iterator[_Walks]:
    """The answer proof on its own thread (`_Walks`), begun now where the budget holds its
    question sets beside the cell proof (`CELL_PROOF_WORKER_BYTES` a worker) as many at
    once as after it, so the cells are proved while the walks run (#599 round 7: on
    OGS-00011, ~18 min of cells before the walks); where it does not, begun when first
    waited on, after the cells: a set's pair takes longer than the cells, so sets in turns
    beside them cost more than the cells first. Its pairs' pool forks on that thread, which
    outlives it (`fork_pool`). A failure of the rest waits for the walks to end before it
    is raised."""
    beside = n_workers * CELL_PROOF_WORKER_BYTES
    alone, together = (_sets_at_once(plan, n_workers, held) for held in (0, beside))
    early = bool(together) and together >= alone
    if not early:
        log.info("the answer proof follows the cell proof: %d question set(s) at once beside "
                 "the cells' %d MiB, %d after them", together, beside >> 20, alone)
    walks = _Walks(plan, staged, identity, n_workers, beside if early else 0)
    if early:
        walks.begin()
    try:
        yield walks
    finally:
        walks.join()


def _sets_at_once(plan: SplicePlan, n_workers: int, beside: int) -> int:
    """How many question sets `_walk_pairs` would run at once beside the parent and
    ``beside`` bytes more, as `pool_workers` counts them, but 0 where not even one fits: a
    budget read here, to choose, never to size a pool (`_walk_pairs` sizes it)."""
    from opengwasdb.build.ordered_pool import RESULTS_HELD_PER_WORKER
    from opengwasdb.encoding.memory import (
        available_memory_bytes,
        memory_budget_bytes,
        resident_bytes,
        worker_bytes,
        workers_within_memory,
    )

    kinds = _kinds(plan)
    budget = memory_budget_bytes(available_memory_bytes())
    if budget is None:
        return 0
    room = budget - resident_bytes() - beside
    per_set = (worker_bytes(max(PAIR_BYTES[kind] for kind in kinds))
               + RESULTS_HELD_PER_WORKER * PAIR_RESULT_BYTES)
    if room < per_set:
        return 0
    return workers_within_memory(min(n_workers, len(kinds)), per_set, room)


@contextmanager
def _step(name: str) -> Iterator[None]:
    """A step of the proof, its wall time logged as it ends."""
    started = time.monotonic()
    yield
    log.info("proof step, %s: %.1f s", name, time.monotonic() - started)


def _prove_admission(plan: SplicePlan, staged: Path) -> Iterator[str]:
    if plan.admission is None:
        return
    try:
        actual = read_membership_counts(open_store(staged), plan.new_ids)
    except AdmissionMembershipError as exc:
        yield str(exc)
        return
    if actual.totals != plan.admission.totals or (
            plan.hybrid and actual.rows != plan.admission.rows):
        yield "Admission counts differ from the planned Analysis membership"


def _refuse_differences(found: list[str]) -> None:
    if found:
        raise SpliceProofError(
            f"the spliced release differs from its source under the maps in {len(found)} "
            f"place(s); first: {found[0]}", found,
        )


def _probe_dropped_and_pruned(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Each dropped id refused as unknown, never answered empty; each pruned ALID absent
    from the spliced axis, in one vectorised lookup (§8b)."""
    refused = _refused_analysis_ids(staged, plan.dropped_only)
    yield from (f"{aid}: answered, not refused" for aid in plan.dropped_only
                if aid not in refused)
    present = _present_alids(staged, list(plan.removed_alids))
    yield from (f"{alid}: pruned, but present" for alid in present)


def _refused_analysis_ids(path: Path, analysis_ids: tuple[str, ...]) -> set[str]:
    """IDs that both the Analysis and Top-Hit Queries refuse as unknown (§8b)."""
    refused = set()
    with open_store(path).query() as query:
        for analysis_id in analysis_ids:
            asks = (
                lambda aid=analysis_id: query.analysis(aid),
                lambda aid=analysis_id: query.top_hits(analysis_id=aid),
            )
            if all(_refused_as_unknown(ask) for ask in asks):
                refused.add(analysis_id)
    return refused


def _refused_as_unknown(ask: Callable[[], object]) -> bool:
    try:
        ask()
    except UnknownAnalysisError:
        return True
    return False


def _present_alids(path: Path, alids: list[str]) -> list[str]:
    """ALIDs still on the shared Variant Axis, whether or not they have associations."""
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        rows = axis.alid_index.search(alids) if alids else np.empty(0, dtype=np.int64)
    return [alid for alid, row in zip(alids, rows, strict=True) if row >= 0]


#: Pruned ALIDs asked as PheWAS questions, in a deterministic spread (§8b).
PRUNED_ASKED = 20


def answer_reference(plan: SplicePlan, identity: ReleaseIdentity) -> Any:
    """SOURCE's own question set (`ogquery.digests.reference_of`), its index maps put
    through the splice's (§8b): each kept `analysis_id` at its `analysis_map` image and
    each kept ALID at its `shared_map` image, in the spliced release's spaces. A dropped id
    is not among the spread's (the probes refuse it), and a spread of the pruned ALIDs joins
    the ALID probes, which SOURCE projected and the spliced release must both answer empty."""
    from dataclasses import replace

    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import reference_of

    with query_store(plan.source) as q:
        own = reference_of(q)
    dropped = set(plan.dropped)
    spaces = spliced_spaces(identity)
    return replace(
        own,
        analyses=_through(own.analyses, plan.analysis_map),
        variants=_through(own.variants, plan.shared_map),
        ids=[a for a in own.ids if a not in dropped],
        probed=[*own.probed, *(alid for alid in _pruned_spread(plan) if alid not in own.probed)],
        variant_space=spaces.variant,
        analysis_space=spaces.analysis,
    )


def _through(indices: Mapping[str, int], index_map: IndexMap) -> Mapping[str, int]:
    """Each key's index put through `index_map`, the keys it leaves out dropped, in order.

    A reference's ALID map (ogquery's `VariantKeys`, every variant of the release) stays
    one: mapped as arrays and built once, each walk's projector takes it as it is, where a
    dict of every ALID was encoded and indexed again by each (#599 round 6: 444 s of
    SOURCE's question set on OGS-00011)."""
    from ogquery.variant_keys import VariantKeys

    mapped = index_map.old_to_new
    if not isinstance(indices, VariantKeys):
        return {key: int(mapped[i]) for key, i in indices.items() if mapped[i] >= 0}
    whole = indices.as_dict()
    keys = np.empty(len(whole), dtype=object)
    keys[:] = list(whole)
    images = mapped[np.fromiter(whole.values(), dtype=np.int64, count=len(whole))]
    del whole
    kept = images >= 0
    return VariantKeys(keys[kept], images[kept])


def _pruned_spread(plan: Any) -> list[str]:
    """`PRUNED_ASKED` of the pruned ALIDs at positions spread evenly over the whole list,
    both ends included, in order; all of them where there are no more."""
    return _spread_of(list(plan.removed_alids))


def _spread_of(alids: list[str]) -> list[str]:
    """`PRUNED_ASKED` of `alids` at positions spread evenly over the whole list, both
    ends included, in order: the pruned ALIDs a drop asks, the new ones an add asks."""
    if not alids:
        return []
    at = np.unique(np.linspace(0, len(alids) - 1, min(len(alids), PRUNED_ASKED)).round())
    return [alids[int(i)] for i in at]


def _answer_proof(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity, n_workers: int = 1,
    beside: int = 0, judged: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """The answer proof (§8b, part 2), on an axis `_require_axis` has held to SOURCE's:
    SOURCE and the spliced release asked SOURCE's question set, each answer projected
    before any limit and compared as decoded arrays (`array_differences`), a pair at a time
    (`_walk_pairs`). Exactly, `eaf` included: no encoding plan is re-derived, so every kept
    code is carried byte for byte (ADR 0112 §13). Names apart: a kept variant's must be
    SOURCE's except at the rows the merge listed, in the state it listed (§7). The Clump
    counts are left to validation. An add's Analyses are asked the Increment's questions
    (`_AddedJudge`), in the same pass. Its counts, and every difference. ``judged`` is
    told each question set as its verdict is in (`_Walks`)."""
    kinds = _kinds(plan)
    verdicts = _walk_pairs(plan, staged, identity, kinds, n_workers, beside, judged)
    counts, differences = verdicts["source"]
    if plan.add is not None:
        counts["added"], added = verdicts["added"]
        differences = [*differences, *added]
        counts["differences"] = len(differences)
    return counts, differences


#: What one answer pair holds in its worker at its peak, by question set: its question set,
#: built where it runs, both releases open, each walk's workers and three answers of each
#: (`_judge_pair`, `_Ahead`). Measured on OGS-00011 (#599 round 7, ogquery 1691ec9), both
#: sets at once, each pair's two walks at once on 12 workers a walk, as the proportional set
#: size of each pair's process tree (its worker and its walks' workers): SOURCE's 63.0 GB
#: and the Increment's 59.2 GB (through its first 80 min) alone; in the end-to-end
#: rehearsal, its judge then comparing three pairs at once (more answers held than now),
#: 74.8 GB (69.7 GiB) and 68.9 GB. Each set at 72 GiB, above every one. The parent's own
#: pages are counted apart (`pool_workers`).
PAIR_BYTES = {"source": 72 * 2**30, "added": 72 * 2**30}
#: What the cell proof (`prove_cells`, `prove_overflow_cells`) holds beside its parent, a
#: worker: on OGS-00011 at 24 workers its tree's proportional set size rose from the
#: parent's 16.9 GB to 35.5 GB (#599 round 5), 0.78 GB a worker, here rounded up to 1 GiB.
CELL_PROOF_WORKER_BYTES = 2**30
#: What a pair's verdict holds in the parent: its counts and its differences.
PAIR_RESULT_BYTES = 2**20

#: A question set's verdict: its counts and its differences.
Judged = tuple[dict[str, Any], list[str]]


def _kinds(plan: SplicePlan) -> tuple[str, ...]:
    """The question sets the answer proof asks (`_walk_pairs`)."""
    return ("source", "added") if plan.add is not None else ("source",)


def _walk_pairs(plan: SplicePlan, staged: Path, identity: ReleaseIdentity,
                kinds: tuple[str, ...], n_workers: int, beside: int = 0,
                judged: Callable[[str], None] | None = None) -> dict[str, Judged]:
    """Each question set of ``kinds`` (``"source"``: SOURCE's, asked of SOURCE and the
    spliced release; ``"added"``: the Increment's, asked of the Increment and the spliced
    release) judged, as `Judged`: the two releases walked in lockstep
    (`ogquery.digests.projected_answers`), each pair of answers compared and let go of
    before the next is asked, so a walk holds one answer of each release at a time, never
    its whole answer set (~150 GB a release on OGS-00011, #599 fix round 1). The sets run at
    once, each in its own forked worker, as many as memory holds at `PAIR_BYTES` a set
    (`pool_workers`), beside the parent and the ``beside`` bytes it holds for what runs
    alongside (the cell proof, `_walks_begun`); a set's two walks run at once, each on
    its own thread (`_Ahead`), and each walk's reads on the set's share of ``n_workers``.
    Nothing but the verdicts comes back to the parent.

    The caller's heap is frozen out of the cyclic collector while the walks run
    (`gc.freeze`), and thawed after: a walk allocates a container per variant, and each
    full collection it triggers would traverse everything the caller holds (in a splice,
    everything its write built), and in a forked worker dirty those pages. On OGS-00011 the
    walk ran at 59k variants a second beside the write's heap, over 90% of it in
    collection, against 1.1M a second alone (#599 round 5). Frozen objects are still freed
    by their counts."""
    from opengwasdb.build.ordered_pool import ordered_map
    from opengwasdb.encoding.memory import collector_spared, pool_workers, resident_bytes

    at_once = pool_workers(n_workers, max(PAIR_BYTES[kind] for kind in kinds),
                           what="the splice's answer walks",
                           unit="question set", units=len(kinds),
                           result_bytes=PAIR_RESULT_BYTES,
                           parent_bytes=resident_bytes() + beside)
    shared = (plan, staged, identity, kinds, max(1, n_workers // at_once))
    log.info("the splice's answer walks: %d question set(s) at once, each of a set's two "
             "walks reading on %d worker(s)", at_once, shared[-1])
    verdicts: dict[str, Judged] = {}
    with collector_spared():
        for kind, verdict in zip(kinds, ordered_map(_judge_pair, range(len(kinds)), at_once,
                                                    shared=shared), strict=True):
            verdicts[kind] = verdict
            if judged is not None:
                judged(kind)
    return verdicts


def _increment_path(plan: SplicePlan) -> str:
    assert plan.add is not None, "only an add asks the Increment's question set"
    return str(plan.add.path)


def stated_reference_ns(plan: SplicePlan) -> dict[str, float]:
    """The reference N SOURCE's walk is asked at (`projected_answers`' ``reference_ns``), by
    kept `analysis_id`: where SOURCE records no `completion_reference_n`, each kept Analysis
    that is completed and `variant_level`, whose imputed rows ogquery refuses unread
    (`MissingSampleSize`: the release does not say which rule its completion applied), at
    the N its completion did apply, `sample_size` before #587, as the splice fills it
    (`filled_value`, its one owner; owner ruling, #599 fix round 2). Empty where SOURCE
    records the column. A row the fill leaves blank is not stated, and ogquery refuses it
    by name; so does ogquery a stated N the release contradicts, and the proof fails."""
    table = read_analyses(plan.source / "analyses.tsv")
    if COMPLETION_REFERENCE_N in table.fieldnames:
        return {}
    kept = set(plan.kept_ids)
    return {row["analysis_id"]: float(filled_value(row)) for row in table.rows
            if row["analysis_id"] in kept and row.get("sample_size_scope") == "variant_level"
            and filled_value(row)}


def _judge_pair(shared: tuple[SplicePlan, Path, ReleaseIdentity, tuple[str, ...], int],
                p: int) -> Judged:
    """Question set ``p`` of `_walk_pairs`: built here, asked of its two releases at once
    (`_Ahead`) and judged in lockstep, each walk's reads on ``workers``; each walk timed."""
    from opengwasdb.encoding.memory import collector_spared

    with collector_spared():  # this worker's own hold: its parent's passes are not its
        return _judged_pair(shared, p)


def _judged_pair(shared: tuple[SplicePlan, Path, ReleaseIdentity, tuple[str, ...], int],
                 p: int) -> Judged:
    """`_judge_pair`, inside the worker's hold on the frozen heap."""
    from opengwasdb.encoding.memory import refreeze_heap

    plan, staged, identity, kinds, workers = shared
    kind = kinds[p]
    started = time.monotonic()
    reference = (answer_reference if kind == "source" else _added_reference)(plan, identity)
    refreeze_heap()  # the question set, a whole-axis map, out of the walks' collections too
    built = time.monotonic() - started
    held, stated, judge = _held_and_judged(plan, staged, kind)
    clocks = [0.0, 0.0]
    walks = [_Ahead(_walk(path, reference, (2 * p + 1 + side, 2 * len(kinds), kind), clocks,
                          side, workers=workers,
                          reference_ns=(stated or None) if side == 0 else None))
             for side, path in enumerate((held, staged))]
    with closing(walks[0]), closing(walks[1]):
        for want, got in _lockstep(walks[0], walks[1], _subsets(held), _subsets(staged)):
            judge.take(want, got)
            want = got = None  # let go of before the next pair is asked
    counts, differences = judge.verdict(reference.probed)
    log.info("answer walks, %s's question set: built in %.1f s; %s walked in %.1f s, the "
             "spliced release in %.1f s; %.1f s in all; %d questions, %d differences%s",
             kind, built, held, clocks[0], clocks[1], time.monotonic() - started,
             counts["questions"], len(differences),
             f", first: {differences[0]}" if differences else "")
    return counts, differences


def _held_and_judged(plan: SplicePlan, staged: Path,
                     kind: str) -> tuple[Path, dict[str, float], _SourceJudge | _AddedJudge]:
    """A question set's release held to, the reference Ns its walk states, and its judge."""
    if kind == "source":
        return plan.source, stated_reference_ns(plan), _SourceJudge(plan, staged)
    return Path(_increment_path(plan)), {}, _AddedJudge(plan, staged)


def _walk(path: Path, reference: Any, walk: tuple[int, int, str], clocks: list[float],
          side: int, **options: Any) -> Generator[Any, None, None]:
    """`projected_answers` of the release at ``path``, the time spent in it added to
    ``clocks[side]``, and an error in it noted with its walk (`_judge_pair`)."""
    from opengwasdb.query import query_store
    from opengwasdb.store import query_digests

    k, of, kind = walk
    try:
        answers = query_digests.projected_answers(path, reference, query=query_store,
                                                  **options)
        try:
            answer = _first(answers, clocks, side, options.get("reference_ns"))
            while answer is not None:
                yield answer
                answer = None
                started = time.monotonic()
                answer = next(answers, None)
                clocks[side] += time.monotonic() - started
        finally:
            if isinstance(answers, Generator):
                answers.close()  # the release closes as the walk ends, here or early
    except Exception as error:
        error.add_note(f"answer walk {k} of {of}: {kind}, {path}")
        raise


#: The answers a walk makes ahead of its judge (`_Ahead`): with the one it is making and the
#: one the judge compares, a walk holds three at most.
AHEAD = 1


class _Ahead:
    """A walk (`_walk`) run on its own thread, its answers taken in order, so the two walks
    of a pair run at once rather than in turns: since ogquery asks a walk's questions on
    its workers (#599 round 7), a walk mostly waits on them, and the other's wait is spent
    beside it. A walk makes `AHEAD` answers ahead of its judge, and is held there until the
    judge takes one. An error in the walk is raised to the judge as the walk raised it, at
    the answer it would have been; closed, the walk ends at its next answer, and the thread
    that drove it closes it (its release with it), as the judge's thread waits for it."""

    _END = object()

    def __init__(self, walk: Generator[Any, None, None]) -> None:
        self._ready: queue.Queue[tuple[Any, BaseException | None]] = queue.Queue(AHEAD)
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(walk,), daemon=True,
                                         name="answer walk")
        self._thread.start()

    def _run(self, walk: Generator[Any, None, None]) -> None:
        try:
            for answer in walk:
                if not self._hand((answer, None)):
                    return
                answer = None  # let go of here: the judge holds it
            self._hand((self._END, None))
        except BaseException as error:  # raised again in the judge's thread
            self._hand((self._END, error))
        finally:
            walk.close()

    def _hand(self, item: tuple[Any, BaseException | None]) -> bool:
        """``item`` handed to the judge; False once the walk is closed."""
        while not self._closed.is_set():
            try:
                self._ready.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def __iter__(self) -> _Ahead:
        return self

    def __next__(self) -> Any:
        answer, error = self._ready.get()
        if error is not None:
            raise error
        if answer is self._END:
            self._ready.put((self._END, None))  # an exhausted walk stays exhausted
            raise StopIteration
        return answer

    def close(self) -> None:
        self._closed.set()
        while self._thread.is_alive():
            try:
                self._ready.get(timeout=0.1)
            except queue.Empty:
                continue
        self._thread.join()


def _first(answers: Iterator[Any], clocks: list[float], side: int,
           stated: Mapping[str, float] | None) -> Any:
    """A walk's first answer, which opens its release: where the walk states reference Ns
    (`stated_reference_ns`), ogquery refuses one the release contradicts as it opens, and
    the refusal is the proof's failure, by name."""
    started = time.monotonic()
    try:
        return next(answers, None)
    except ValueError as refused:
        if not stated:
            raise
        found = (f"SOURCE refuses the reference N its completion applied, as the splice "
                 f"states it ({len(stated)} kept Analyses, `sample_size` before #587): "
                 f"{refused}")
        raise SpliceProofError(found, [found]) from refused
    finally:
        clocks[side] += time.monotonic() - started


def _subsets(release: Path) -> frozenset[str]:
    """The Indexed Variant Subsets a release's question set asks through: ogquery's own
    list (`_subset_questions`), so the two walks' sets are known to differ only there."""
    from ogquery.indexed import list_indexed_subsets

    return frozenset(list_indexed_subsets(release))


def _lockstep(theirs: Iterator[Any], mine: Iterator[Any], their_subsets: frozenset[str],
              my_subsets: frozenset[str]) -> Iterator[tuple[Any, Any]]:
    """The two walks' answers, pair by pair: the same question of each. A release is asked
    through its own Indexed Variant Subsets, which the other may not carry (the Increment
    carries none): such an answer comes alone, its other side None, and the judge counts
    it (`_one_sided`). Any other answer out of step is refused."""
    want, got = next(theirs, None), next(mine, None)
    while want is not None or got is not None:
        # Each answer let go of before the next is asked: one of each release held.
        if _same_question(want, got):
            yield want, got
            want = got = None
            want, got = next(theirs, None), next(mine, None)
        elif _subset_only(want, my_subsets):
            yield want, None
            want = None
            want = next(theirs, None)
        elif _subset_only(got, their_subsets):
            yield None, got
            got = None
            got = next(mine, None)
        else:
            found = (f"the answer walks fell out of step: {_asked(want)} answered against "
                     f"{_asked(got)}; the two releases were asked one question set")
            raise SpliceProofError(found, [found])


def _same_question(want: Any, got: Any) -> bool:
    return (want is not None and got is not None
            and (want.section, want.name) == (got.section, got.name))


def _subset_only(answer: Any, others: frozenset[str]) -> bool:
    """Whether ``answer`` is asked through a subset the other release does not carry."""
    return (answer is not None and answer.section == "indexed_subsets"
            and answer.name.split("/", 1)[0] not in others)


def _asked(answer: Any) -> str:
    return "nothing" if answer is None else f"{answer.section}/{answer.name}"


def _one_sided(want: Any, got: Any) -> str | None:
    """An answer only one release gave, as `array_differences` names it; None for a pair."""
    alone = want if got is None else got if want is None else None
    return None if alone is None else f"{alone.section}/{alone.name}"


class _SourceJudge:
    """SOURCE's answers and the spliced release's, judged a pair at a time
    (`_answer_proof`): the numbers exactly (`array_differences`), a dropped N
    (`_set_aside_n`) and a filled reference N (`_filled_reference_n`) set aside, and each
    names answer held to SOURCE's against the merge's list (`_column_names`). A SOURCE
    keeping no N whose splice gains it from an add answers none where the spliced release
    answers each kept Analysis's `sample_size`: proved so and set aside, as a dropped N is.
    Both answers are in the spliced release's numbering (`answer_reference`), so either N
    is held to the spliced release's `sample_size`."""

    def __init__(self, plan: SplicePlan, staged: Path) -> None:
        self.plan = plan
        self.sizes = _sample_sizes(staged) if _dropped_every_n(plan, staged) else None
        self.gained = _sample_sizes(staged) if _gained_n(plan.source, staged) else None
        self.key = "cpra" if plan.source_format_version == CPRA_FORMAT_VERSION else "alid"
        self.listed = {(change["alid"], change["field"]): change["after"]
                       for change in plan.name_changes}
        self.numbers: list[str] = []
        self.set_aside: list[str] = []
        self.names: list[str] = []
        self.questions = 0
        #: The last answer's place and key column, which the names after it are keyed by.
        self.keyed: tuple[str, Any] = ("", None)

    def take(self, want: Any, got: Any) -> None:
        alone = _one_sided(want, got)
        if alone is not None:
            self.questions += want is not None
            self.numbers.append(alone)
        elif want.section == "names":
            self._names(want.name, want.answer, got.answer)
        else:
            self._numbers(want.section, want.name, want.answer, got.answer)

    def _names(self, name: str, theirs: Mapping[str, Any], mine: Mapping[str, Any]) -> None:
        """A names answer, keyed by the key column of the answer before it."""
        alids = self.keyed[1] if self.keyed[0] == name else None
        self.keyed = ("", None)
        self.names += [found for column, values in theirs.items()
                       for found in _column_names(name, column, alids, values,
                                                  mine.get(column), self.listed)]

    def _numbers(self, section: str, name: str, theirs: Any, mine: Any) -> None:
        from opengwasdb.store.query_digests import array_differences

        self.questions += 1
        self.keyed = (f"{section}/{name}",
                      theirs.get(self.key) if isinstance(theirs, Mapping) else None)
        theirs, mine = self._set_aside(section, name, theirs, mine)
        self.numbers += [d for d in array_differences({section: {name: theirs}},
                                                      {section: {name: mine}})
                         if not d.startswith("names/")]

    def _set_aside(self, section: str, name: str, theirs: Any, mine: Any) -> tuple[Any, Any]:
        """``theirs`` without a dropped N, and ``mine`` without a gained N or a filled
        reference N, each proved first (`_set_aside_n`, `_filled_reference_n`)."""
        if self.sizes is not None and _answers_n_only_in_source(theirs, mine):
            held = {name: theirs}
            self.set_aside += _set_aside_n(held, name, self.sizes, section, _DROPPED_N)
            theirs = held[name]
        if self.gained is not None and _answers_n_only_in_source(mine, theirs):
            held = {name: mine}
            self.set_aside += _set_aside_n(held, name, self.gained, section, _GAINED_KEPT_N)
            mine = held[name]
        if (section, name) == ("tables", "analyses_table") and self.plan.reference_n_fill:
            self.set_aside += _filled_reference_n(theirs, mine)
        if (section, name) == ("tables", "analyses_table"):
            self.set_aside += _blank_optional_columns(theirs, mine, "SOURCE")
        return theirs, mine

    def verdict(self, probed: list[str]) -> Judged:
        differences = [*sorted(self.numbers), *self.set_aside, *self.names]
        return {"questions": self.questions, "differences": len(differences),
                "pruned_alids_asked": len(set(probed) & set(self.plan.removed_alids)),
                }, differences


class _AddedJudge:
    """The Increment's answers and the spliced release's, judged a pair at a time
    (`_added_answer_proof`): `se` and `beta` within the residual plane's bound
    (`_se_answer`); where the Increment keeps no per-variant N and the spliced release does
    (SOURCE's, #587), each spliced `n` an added Analysis answers proved to be its
    `sample_size` and set aside (`_set_aside_n`), as SOURCE's is where the splice drops
    every N; and `eaf` within δ plus ρ, every answer's rounding (`_rounding`). ρ
    is known only once every answer is walked, so each pair is judged within δ plus its
    own ρ, which is no wider; a pair whose `eaf` differs there (or that is compared
    exactly, at a zero bound) keeps its two `eaf` arrays, and only those, to be judged
    again within the whole ρ (`verdict`). One pass: none on a sound splice."""

    def __init__(self, plan: SplicePlan, staged: Path) -> None:
        assert plan.add is not None
        self.plan = plan
        self.sizes = _sample_sizes(staged) if _gained_n(plan.add.path, staged) else None
        self.set_aside: list[str] = []
        self.delta, self.half = _half_step(plan.source), _se_half_step(plan.source)
        self.codec = StoreCodec(open_store(plan.add.path).manifest.encoding)
        self.rho = 0.0
        self.numbers: list[str] = []
        self.held: list[tuple[str, str, Any, Any]] = []
        self.questions = 0

    def take(self, want: Any, got: Any) -> None:
        alone = _one_sided(want, got)
        if alone is not None:
            # Its `eaf` is among those ρ is the rounding of, as in a pair.
            self.rho = max(self.rho, _rounding({"": {"": (want or got).answer}}))
            self.questions += want is not None
            if not alone.startswith(_NOT_THE_INCREMENTS):
                self.numbers.append(alone)
        elif want.section != "names":
            self._numbers(want.section, want.name, want.answer, got.answer)

    def _numbers(self, section: str, name: str, theirs: Any, got: Any) -> None:
        from opengwasdb.store.query_digests import array_differences

        self.questions += 1
        mine = self._held_to(section, name, theirs, got)
        ours, others = {section: {name: theirs}}, {section: {name: mine}}
        rho = max(_rounding(ours), _rounding(others))
        self.rho = max(self.rho, rho)
        if f"{section}/".startswith(_NOT_THE_INCREMENTS):
            return
        found = array_differences(ours, others, eaf_logit_tolerance=self.delta + rho)
        eaf = f"{section}/{name}/eaf"
        if _both_answer_eaf(theirs, mine) and (eaf in found or not self.delta + rho):
            self.held.append((section, name, theirs["eaf"], mine["eaf"]))
            found = [d for d in found if d != eaf]
        self.numbers += found

    def _held_to(self, section: str, name: str, theirs: Any, got: Any) -> Any:
        """The spliced answer ``got``, its `se` and `beta` the Increment's where they hold
        within the bound (`_se_answer`), and a gained N set aside, proved first."""
        mine = _se_answer(theirs, got, self.half, self.codec) if self.half else got
        if (section, name) == ("tables", "analyses_table"):
            mine = dict(mine)
            self.set_aside += _blank_optional_columns(theirs, mine, "the Increment")
        if self.sizes is not None and _answers_n_only_in_source(mine, theirs):
            held = {name: mine}
            self.set_aside += _set_aside_n(held, name, self.sizes, section, _GAINED_N)
            mine = held[name]
        return mine

    def verdict(self, probed: list[str]) -> Judged:
        from opengwasdb.store.query_digests import array_differences

        bound = self.delta + self.rho
        for section, name, theirs, mine in self.held:
            self.numbers += array_differences({section: {name: {"eaf": theirs}}},
                                              {section: {name: {"eaf": mine}}},
                                              eaf_logit_tolerance=bound)
        differences = [f"added: {d}" for d in [*sorted(self.numbers), *self.set_aside]]
        return {"questions": self.questions, "differences": len(differences),
                "eaf_delta": self.delta, "eaf_rounding": self.rho,
                "se_half_step": self.half,
                "new_alids_asked": len(set(probed) & set(self.plan.added_alids))}, differences


def _both_answer_eaf(theirs: Any, mine: Any) -> bool:
    return (isinstance(theirs, Mapping) and isinstance(mine, Mapping)
            and "eaf" in theirs and "eaf" in mine)


def _sample_sizes(release: Path) -> np.ndarray:
    """A release's `sample_size` by `analysis_index`, NaN where it has none."""
    return np.array([_sample_size(row) for row in read_analyses(
        release / "analyses.tsv").rows], dtype=np.float64)


def _gained_n(release: Path, staged: Path) -> bool:
    """Whether ``release`` (the Increment, or SOURCE) keeps no per-variant N and the
    spliced release does."""
    return _keeps_n(staged) and not _keeps_n(release)


def _keeps_n(release: Path) -> bool:
    """Whether ``release`` declares per-variant N: a Dense release in its `n` grid, a Hybrid's
    root in `encoding.n`, which its Dense Component's grid obliges it to (ADR 0117)."""
    encoding = open_store(release).manifest.encoding
    return encoding.n is not None or encoding.n_grid is not None


#: What `_set_aside_n` names a stored N one release answers and the other does not.
_DROPPED_N = "SOURCE answers a stored N the spliced release, keeping none, does not"
_GAINED_N = ("the spliced release answers a stored N for an added Analysis that the "
             "Increment, keeping none, does not")
_GAINED_KEPT_N = ("the spliced release answers a stored N for a kept Analysis that SOURCE, "
                  "keeping none, does not")


def _set_aside_n(
    answers: dict[str, Any], question: str, sizes: np.ndarray, section: str, held: str
) -> list[str]:
    """``answers[question]`` without its `n` and `n_basis`, where one release declares no
    N (ADR 0117: its answers have no such key) and the other keeps one: each row's `n`
    proved to be its Analysis's `sample_size` (``sizes``) on the `analysis_level` basis, or
    the answer is a difference, ``held`` saying what was held."""
    arrays = answers[question]
    answers[question] = {k: v for k, v in arrays.items() if k not in ("n", "n_basis")}
    if _n_is_sample_size(arrays, sizes):
        return []
    return [f"{section}/{question}/n: {held}"]


def _filled_reference_n(theirs: Mapping[str, Any], mine: dict[str, Any]) -> list[str]:
    """Where the splice filled `completion_reference_n` for a SOURCE that records none
    (`splice_reference_n`, #579), SOURCE's `analyses_table` answers no such column and the
    spliced release's does: each kept row's is proved to be the value SOURCE's own row
    implies (`filled_value`: its `sample_size` where it was completed, else blank) and set
    aside (popped from ``mine``). Any other value is a difference."""
    held = mine.pop(COMPLETION_REFERENCE_N, None)
    if held is None:
        return [f"tables/analyses_table/{COMPLETION_REFERENCE_N}: the splice filled none"]
    return [
        f"tables/analyses_table/{COMPLETION_REFERENCE_N}: analysis_index {int(i)} holds "
        f"{value!r}, and SOURCE's row implies {filled_value(row)!r}"
        for i, value, row in zip(theirs["analysis_index"], held, _fill_rows(theirs), strict=True)
        if (value or "") != filled_value(row)
    ]


def _blank_optional_columns(
    theirs: Mapping[str, Any], mine: dict[str, Any], side: str,
) -> list[str]:
    """Prove each optional column ``side`` lacks is blank in the spliced answer, then set
    it aside. Columns both record still go through the ordinary value comparison."""
    differences = []
    for column in SPLICE_OPTIONAL_COLUMNS:
        if column in theirs or column not in mine:
            continue
        held = mine.pop(column)
        differences.extend(
            f"tables/analyses_table/{column}: analysis_index {int(i)} holds {value!r}, and "
            f"{side} records no {column}"
            for i, value in zip(theirs["analysis_index"], held, strict=True) if value
        )
    return differences


def _fill_rows(table: Mapping[str, Any]) -> list[dict[str, str]]:
    """SOURCE's answered `analyses_table` as the rows `filled_value` reads."""
    return [
        {"completed_against": completed or "", "sample_size": "" if size is None else str(size)}
        for completed, size in zip(table["completed_against"], table["sample_size"], strict=True)
    ]


def _dropped_every_n(plan: SplicePlan, staged: Path) -> bool:
    return _keeps_n(plan.source) and not _keeps_n(staged)


def _answers_n_only_in_source(arrays: Any, theirs: Any) -> bool:
    return (isinstance(arrays, Mapping) and isinstance(theirs, Mapping)
            and "n" in arrays and "n" not in theirs)


def _n_is_sample_size(arrays: Mapping[str, Any], sizes: np.ndarray) -> bool:
    rows = np.asarray(arrays["analysis_index"], dtype=np.int64)
    basis = np.asarray(arrays.get("n_basis", np.full(len(rows), "analysis_level")))
    return np.array_equal(np.asarray(arrays["n"], dtype=np.float64), sizes[rows],
                          equal_nan=True) and bool(np.all(basis == "analysis_level"))


def _sample_size(row: Mapping[str, str]) -> float:
    value = row.get("sample_size", "")
    return float(value) if value not in ("", None) else float("nan")


def _column_names(
    key: str, column: str, alids: Any, values: Any, held: Any,
    listed: Mapping[tuple[str, str], Any],
) -> list[str]:
    """One name column's rows that are not SOURCE's and that the merge did not list."""
    if not _comparable(alids, values, held):
        return [f"names/{key}/{column}: not comparable row for row"]
    if not len(values):
        return []
    return [
        f"names/{key}/{column}: {alid} is {after!r}, SOURCE's {before!r}, and the merge "
        "listed no such change"
        for alid, before, after in zip(alids, values, held, strict=True)
        if before != after and listed.get((alid, column), before) != after
    ]


def _comparable(alids: Any, values: Any, held: Any) -> bool:
    """Whether a name column can be held to SOURCE's row for row: as long, and keyed by
    ALID wherever it has a row."""
    return held is not None and len(held) == len(values) and (alids is not None
                                                              or not len(values))


def _added_answer_proof(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity
) -> Judged:
    """The added and replaced Analyses asked the Increment's question set, every added id
    and a spread of the new variants among them, projected into the spliced numbering:
    the spliced release must answer as the Increment does, `eaf` within half the
    release's step in logit (§5, D2) plus ρ (`_rounding`), and, in an `int8_residual`
    release, `se` (and `beta`, ``z * se``) within half its `se` step in log plus the
    `float16` rounding the Increment's own answer holds (`_se_answer`, ruling 10); never
    as SOURCE did. Names are judged by the merge (§7), not here. The `eaf` tolerance is
    ogquery 0.8's `eaf_logit_tolerance`, the Increment's `eaf` being exact; `eaf_tolerance`
    is in frequency units, and is never given a logit bound (ADR 0112 §13). Walked alone,
    in this process; `_answer_proof` walks it beside SOURCE's set (`_AddedJudge`)."""
    return _walk_pairs(plan, staged, identity, ("added",), 1)["added"]


def _se_held(
    want: Mapping[str, Any], got: Mapping[str, Any], half: float, increment: StoreCodec
) -> dict[str, Any]:
    """`got`, each answer's `se` and `beta` the Increment's (`want`'s) wherever they hold
    it within the residual plane's bound (`codec.decoded_se_differs`; `beta`, ``z * se``,
    with its own `float32` rounding as well) and `z` is the Increment's exactly: so
    `array_differences` reports an SE, or a `beta`, past the bound, and nothing within it.
    `got` as it is where the plane is exact (`half` 0)."""
    if not half:
        return dict(got)
    return {section: questions if section == "names" or not isinstance(questions, Mapping)
            else {name: _se_answer(want.get(section, {}).get(name), answer, half, increment)
                  for name, answer in questions.items()}
            for section, questions in got.items()}


def _se_answer(theirs: Any, mine: Any, half: float, increment: StoreCodec) -> Any:
    """One answer, its `se` and `beta` the Increment's where they hold them (`_se_held`)."""
    comparable = (isinstance(theirs, Mapping) and isinstance(mine, Mapping)
                  and {"z", "se", "beta"} <= set(theirs) & set(mine))
    if not comparable or not _bytes_equal(np.asarray(theirs["z"]), np.asarray(mine["z"])):
        return mine
    # The Increment answers from its `float16` plane, the rounding of the exact value the
    # splice coded from (`se_exact`, #355): its answer carries that rounding as well.
    bound = half + _float16_rounding(np.asarray(theirs["se"]), increment)
    held = _se_holds(np.asarray(theirs["se"]), np.asarray(mine["se"]), bound) and _beta_holds(
        np.asarray(theirs["beta"]), np.asarray(mine["beta"]), bound)
    return {**mine, "se": theirs["se"], "beta": theirs["beta"]} if held else mine


def _float16_rounding(values: np.ndarray, increment: StoreCodec) -> np.ndarray:
    """The most `float16` rounding moved each of these held `float16` values from what it
    rounded, in log: half the `float16` spacing at the held value, over the smallest value
    that rounds to it; 0 where there is none. `increment` is the Increment's codec, which
    owns the rounding (`StoreCodec.float16_se`)."""
    held = np.abs(np.asarray(values, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        half_spacing = float16_se_spacing(increment.float16_se(held)) / 2.0
        out: np.ndarray = np.log1p(half_spacing / (held - half_spacing))
    return np.where(np.isfinite(out) & (held > 0), out, 0.0)


def _beta_holds(exact: np.ndarray, decoded: np.ndarray, half: float | np.ndarray) -> bool:
    """`beta`, ``z * se``, within the SE's bound, plus `exact`'s own `float32` rounding,
    and of the same sign."""
    if exact.dtype.kind != "f" or not np.array_equal(np.sign(exact), np.sign(decoded),
                                                     equal_nan=True):
        return False
    size = np.abs(exact).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.log1p(np.spacing(size).astype(np.float64) / size.astype(np.float64))
    return _se_holds(np.abs(exact), np.abs(decoded), half + np.nan_to_num(own, posinf=0.0))


def _se_holds(exact: np.ndarray, decoded: np.ndarray, half: float | np.ndarray) -> bool:
    return (exact.shape == decoded.shape and exact.dtype.kind == decoded.dtype.kind == "f"
            and not decoded_se_differs(exact, decoded, half).any())


def _bytes_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _rounding(answers: Mapping[str, Any]) -> float:
    """ρ: the largest rounding allowance of any `eaf` an answer decoded to `float32`, its
    own local spacing in logit (`codec.exact_eaf_allowance`, its largest read from one value
    where it can be: `largest_exact_eaf_allowance`). The answer proof's tolerance is D2's δ
    plus ρ: a decoded frequency is the coded logit rounded to `float32`, which the cell
    proof compares without rounding (§5, #522)."""
    from opengwasdb.encoding.codec import largest_exact_eaf_allowance

    return max([0.0, *map(largest_exact_eaf_allowance, _answered_eaf(answers))])


def _answered_eaf(answers: Mapping[str, Any]) -> Iterator[np.ndarray]:
    """Every floating `eaf` array among projected answers."""
    for section, questions in answers.items():
        if section == "names" or not isinstance(questions, Mapping):
            continue
        for answer in questions.values():
            values = answer.get("eaf") if isinstance(answer, Mapping) else None
            if values is not None and np.asarray(values).dtype.kind == "f":
                yield np.asarray(values)


#: The answers an added Analysis's are not held to the Increment's in (§8b): names, which
#: the merge decides (§7); Rho, whose added pairs cross the two releases, so no Increment
#: answer exists, and are recomputed by the cell proof instead; and the Indexed Variant
#: Subsets, which the Increment does not carry, whose planes are re-keyed copies of the
#: proven grid that `validate`'s subset rules judge.
_NOT_THE_INCREMENTS = ("names/", "rho/", "indexed_subsets/")


def _added_reference(plan: SplicePlan, identity: ReleaseIdentity) -> Any:
    """The Increment's own question set (`reference_of`), its maps put through the
    splice's: each added id at `n_kept` plus its Increment index, each of its ALIDs at its
    image on the spliced axis, in the spliced release's spaces; every added id asked, and
    a spread of the new variants joining the ALID probes (§8b)."""
    from dataclasses import replace

    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import reference_of

    assert plan.add is not None and plan.increment_map is not None
    with query_store(plan.add.path) as q:
        own = reference_of(q)
    spaces = spliced_spaces(identity)
    spread = _spread_of(list(plan.added_alids))
    return replace(
        own,
        analyses={aid: plan.n_kept + int(i) for aid, i in own.analyses.items()},
        variants=_through(own.variants, IndexMap(plan.increment_map)),
        ids=list(plan.added_ids),
        probed=[*own.probed, *(alid for alid in spread if alid not in own.probed)],
        variant_space=spaces.variant,
        analysis_space=spaces.analysis,
    )


#: Shared-axis rows compared at a time by `_axis_differences`.
_AXIS_BATCH = 1_000_000


def _axis_file_differences(source: Path, staged: Path) -> list[str]:
    """Each Variant Axis file of a Dense release that is not SOURCE's, byte for byte, one
    held by either release alone included (ADR 0125 §§1, 8)."""
    held = [{e.name for e in release.iterdir() if axis_file(e)} for release in (source, staged)]
    found = [f"{name}: held by one release alone" for name in sorted(held[0] ^ held[1])]
    return [*found, *(f"{name}: not SOURCE's bytes" for name in sorted(held[0] & held[1])
                      if not filecmp.cmp(source / name, staged / name, shallow=False))]


def _prove_per_variant(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """A Dense release's per-variant arrays: `on_panel` and `eaf_reference` SOURCE's bytes,
    and `eaf_baseline` SOURCE's where it has one, and elsewhere what this plan, read again
    from the Increment, fills (ADR 0125 §4)."""
    theirs, mine = (release_arrays(release) for release in (plan.source, staged))
    for name in ("on_panel", "eaf_reference", "eaf_baseline"):
        if (name in theirs) != (name in mine):
            yield f"{name}: held by one release alone"
        elif name in theirs:
            want = np.asarray(theirs[name][:])
            if name == "eaf_baseline" and plan.eaf_baseline is not None:
                want = np.where(np.isnan(want), plan.eaf_baseline, want).astype(want.dtype)
            yield from _per_variant_difference(name, want, np.asarray(mine[name][:]))


def _per_variant_difference(name: str, want: np.ndarray, got: np.ndarray) -> Iterator[str]:
    if want.shape != got.shape:
        yield f"{name}: {got.shape} where SOURCE's is {want.shape}"
    elif not _same(want, got):
        rows = np.flatnonzero(~((want == got) | ((want != want) & (got != got))))
        yield f"{name}: not SOURCE's" + (f", first at row {int(rows[0])}" if rows.size else "")


def _require_axis(plan: SplicePlan, staged: Path, identity: ReleaseIdentity) -> None:
    """Refuse, before anything opens the spliced release for a query, a shared axis that
    is not SOURCE's under `shared_map`, naming the first row that differs. The projection
    keeps only SOURCE's keys, so an ALID only the spliced axis holds, with no association,
    would otherwise answer no question and pass unseen; and a release whose axis and
    arrays disagree would be refused on open, masking which row (ADR 0112 §2, §13). A Dense
    release's axis is SOURCE's files (`_axis_file_differences`)."""
    if not plan.hybrid:
        differing = _axis_file_differences(plan.source, staged)
        if differing:
            raise SpliceProofError("the spliced release's Variant Axis is not SOURCE's: "
                                   f"{differing[0]}", differing)
        return
    if plan.source_format_version == CPRA_FORMAT_VERSION:
        source_dense = np.load(dense_to_shared_path(plan.source))
        spliced_dense = np.load(dense_to_shared_path(staged))
        if not np.array_equal(plan.shared_map.old_to_new[source_dense], spliced_dense):
            raise SpliceProofError("the spliced Dense Component map differs from SOURCE's",
                                   ["dense_to_shared: differs under shared_map"])
    found = _axis_difference(plan, staged, identity)
    if found is not None:
        raise SpliceProofError(
            f"the spliced release's shared axis is not SOURCE's under shared_map: {found}",
            [found],
        )


def _axis_difference(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity
) -> str | None:
    """The first row where the spliced axis's ALID is not its preimage's, SOURCE's under
    `shared_map` and, after an add, the Increment's under its map, or where either holds
    none; None where every row agrees. The length is the ALIDs the spliced sidecar holds,
    which must be the plan's; each release is read in its own space, `_AXIS_BATCH` rows at
    a time. The maps between them reach every spliced row (§2)."""
    spliced_space = spliced_spaces(identity).variant
    sides = [(plan.source, plan.shared_map.old_to_new, plan.source_spaces.variant)]
    if plan.add is not None and plan.increment_map is not None:
        sides.append((plan.add.path, plan.increment_map, release_spaces(plan.add.path).variant))
    with closing(open_store(staged).variant_axis(aliases=False)) as spliced:
        n_held, n_wanted = _sidecar_rows(spliced.alid_index, staged), plan.n_variants_after
        if n_held != n_wanted:
            return (f"shared axis: row {min(n_held, n_wanted)} is where they part: the spliced "
                    f"sidecar holds {n_held} ALIDs, the plan's axis {n_wanted}")
        for path, image, space in sides:
            found = _side_difference(spliced.alid_index, spliced_space, path, image, space)
            if found is not None:
                return found
    return None


def _side_difference(
    spliced: Any, spliced_space: Any, path: Path, image: np.ndarray, space: Any
) -> str | None:
    """The first of `path`'s rows whose image on the spliced axis holds another ALID."""
    held = np.flatnonzero(image >= 0)
    with closing(open_store(path).variant_axis(aliases=False)) as side:
        for lo in range(0, len(held), _AXIS_BATCH):
            rows = held[lo : lo + _AXIS_BATCH]
            want = list(side.alid_index.alids(rows, expect_space=space))
            got = list(spliced.alids(image[rows], expect_space=spliced_space))
            row = _first_misnamed(rows, got, want)
            if row is not None:
                return (f"shared axis: row {int(image[rows[row]])} is {got[row]!r}, "
                        f"{path.name}'s {want[row]!r} under its map")
    return None


def _sidecar_rows(index: Any, release: Path) -> int:
    """The ALIDs the release's 0.3.0 ALID sidecar holds; any other index is refused."""
    from opengwasdb.store_reader.alid_sidecar import AlidSidecar

    if not isinstance(index, AlidSidecar):
        raise SpliceError(f"{release}: its shared axis has no ALID sidecar to hold to SOURCE's")
    return int(index.n_rows)


def _first_misnamed(
    targets: np.ndarray, got: list[str | None], want: list[str | None]
) -> int | None:
    """The first position whose ALID `got` is not `want`'s, at SOURCE row `targets[i]`;
    a missing ALID on either side differs (`ogquery.hybrid.misnamed_panel_rows`)."""
    from opengwasdb.store_reader.hybrid import misnamed_panel_rows

    pairs = zip(np.asarray(targets).tolist(), want, strict=True)
    first = next(misnamed_panel_rows(np.asarray(targets), got, pairs), None)
    return None if first is None else int(first[0])


def prove_answers(plan: SplicePlan, staged: Path, identity: ReleaseIdentity,
                  n_workers: int = 1) -> dict[str, Any]:
    """The answer proof alone (`_answer_proof`), on an axis held to SOURCE's first
    (`_require_axis`), refusing any difference."""
    _require_axis(plan, staged, identity)
    answers, differences = _answer_proof(plan, staged, identity, n_workers)
    _refuse_differences(differences)
    return answers


def _same(want: np.ndarray, got: np.ndarray) -> bool:
    return want.shape == got.shape and want.tobytes() == got.tobytes()


_ProofInput = tuple[Path, np.ndarray, CollisionRecord | None]


def _prove_names(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Apply ADR 0112 §7 independently to the names and records on disk. The plan
    supplies the maps; the proof reads the records again."""
    if plan.source_format_version == CPRA_FORMAT_VERSION:
        yield from _prove_cpra_names(plan, staged)
        return
    inputs = _proof_inputs(plan)
    got_record = _proof_record(staged)
    sides = _sides(plan.n_variants_after, inputs)
    withheld = frozenset() if plan.add is None else _recorded_withheld(plan.add.path)
    source_withheld = _source_withheld(plan.source)
    collided = _collisions(sides, inputs)
    with closing(open_store(staged).variant_axis(aliases=False)) as axis:
        for any_record in axis.records():
            record = alid_record(any_record)
            row = record.variant_index
            theirs, mine = sides[row]
            want = _section_7(theirs, mine, withheld, source_withheld, row in collided)
            got = (record.rsid or "", record.source_alid or None)
            if got != want:
                yield (f"names: {record.alid} holds {got}, and §7 gives {want} from "
                       "SOURCE's, the Increment's and its withholding list")
    expected = _expected_collision_record(inputs, sides, collided)
    if not _same_collision_record(got_record, expected):
        yield f"{COLLISIONS}: the spliced record differs from the input records under §7"


def _prove_cpra_names(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Check retained naming and source loci, and the extended alias index (spec §4.0)."""
    if plan.add is not None:
        assert plan.increment_map is not None
        yield from _prove_cpra_union_names(plan, staged, plan.add.path, plan.increment_map)
        return
    mapped = plan.shared_map.old_to_new
    with (closing(open_store(plan.source).variant_axis(aliases=False)) as source,
          closing(open_store(staged).variant_axis(aliases=False)) as spliced):
        kept = (record for record in source.records() if mapped[record.variant_index] >= 0)
        for before, after in zip(kept, spliced.records(), strict=True):
            if (before.rsid != after.rsid or before["source_cpra"] != after["source_cpra"]):
                yield f"names: {before['cpra']} differs from SOURCE in rsID or source_cpra"
    yield from _prove_cpra_aliases((plan.source,), staged)


def _prove_cpra_union_names(
    plan: SplicePlan, staged: Path, increment: Path, increment_map: npt.NDArray[np.int64],
) -> Iterator[str]:
    from opengwasdb.splice.release import planned_cpra_union

    expected = np.asarray(planned_cpra_union(plan).origins, dtype=object)
    for rows, cpras, got in cpra_origins(staged):
        want = expected[rows] if rows[-1] < len(expected) else np.full(rows.size, None, object)
        for k in np.flatnonzero(_origins_differ(want, got)).tolist():
            yield f"names: {cpras[k]} has source_cpra {got[k]!r}, expected {want[k]!r}"
    yield from _prove_cpra_rsids(plan.source, staged, plan.shared_map.old_to_new)
    yield from _prove_cpra_rsids(increment, staged, increment_map)
    yield from _prove_cpra_aliases((plan.source, increment), staged)


def _origins_differ(want: np.ndarray, got: np.ndarray) -> np.ndarray:
    """Each row whose `source_cpra` is not the one expected, None matching None alone."""
    none_want, none_got = is_none(want), is_none(got)
    return np.asarray((none_want != none_got) | (~none_want & ~none_got & (want != got)))


def _prove_cpra_rsids(
    source: Path, staged: Path, image: npt.NDArray[np.int64],
) -> Iterator[str]:
    """Project each input's canonical rsIDs through the same CPRA map as its cells."""
    from opengwasdb.variants.rsid_files import RSID_INDEX_FILES

    source_vals, source_rows = [np.load(source / name) for name in RSID_INDEX_FILES]
    spliced_vals, spliced_rows = [np.load(staged / name) for name in RSID_INDEX_FILES]
    kept = image[source_rows] >= 0
    wanted = np.column_stack((source_vals[kept], image[source_rows[kept]]))
    present = np.isin(spliced_rows, image[image >= 0])
    actual = np.column_stack((spliced_vals[present], spliced_rows[present]))
    if not np.array_equal(wanted, actual):
        yield f"rsID index: canonical rsIDs differ from {source.name}'s under its map"


def _prove_cpra_aliases(sources: tuple[Path, ...], staged: Path) -> Iterator[str]:
    from opengwasdb.variants.dbsnp import alias_index
    from opengwasdb.variants.rsid_files import RSID_ALIAS_FILES, RSID_INDEX_FILES

    pairs = [np.column_stack([np.load(source / name) for name in RSID_ALIAS_FILES])
             for source in sources]
    combined = pairs[0] if len(pairs) == 1 else np.unique(np.concatenate(pairs), axis=0)
    merged, current = combined.T
    live = np.load(staged / RSID_INDEX_FILES[0])
    for name, expected in zip(RSID_ALIAS_FILES, alias_index(merged, current, live), strict=True):
        if not np.array_equal(np.load(staged / name), expected):
            yield f"{name}: the alias pairs differ from the input releases' live aliases"


def _proof_inputs(plan: SplicePlan) -> list[_ProofInput]:
    inputs = [(plan.source, plan.shared_map.old_to_new, _proof_record(plan.source))]
    if plan.add is not None and plan.increment_map is not None:
        increment = _proof_record(plan.add.path)
        if increment is None or increment.partial:
            raise SpliceError(f"{plan.add.path}: build_inputs records no whole {COLLISIONS}")
        inputs.append((plan.add.path, plan.increment_map, increment))
    return inputs


def _proof_record(path: Path) -> CollisionRecord | None:
    try:
        root = open_store(path)
        require_splice_formats(root)
        return recorded(root)
    except (CollisionRecordError, PinError, UnsupportedFormatVersion) as exc:
        raise SpliceError(str(exc)) from exc


def _different_origins(theirs: Any, mine: Any) -> bool:
    return bool(theirs and mine and theirs[2] and mine[2] and theirs[2] != mine[2])


def _expected_collision_record(
    inputs: list[_ProofInput], sides: list[list[Any]], collisions: set[int],
) -> CollisionRecord | None:
    """The proof's §7 record, from the mapped input records and its own name decisions."""
    _, source_map, source = inputs[0]
    if len(inputs) == 1 and source is None:
        return None
    collided = np.concatenate([
        np.fromiter(collisions, dtype=np.int64),
        *(image[record.collided] for _, image, record in inputs if record is not None),
    ])
    known = _expected_known_rows(source_map, source, sides)
    return CollisionRecord.of(collided[collided >= 0], known)


def _expected_known_rows(
    source_map: np.ndarray, source: CollisionRecord | None, sides: list[list[Any]],
) -> np.ndarray | None:
    if source is not None and not source.partial:
        return None
    new = np.fromiter((row for row, pair in enumerate(sides) if pair[0] is None), dtype=np.int64)
    if source is None or source.known is None:
        return new
    carried = source_map[source.known]
    return np.concatenate([new, carried[carried >= 0]])


def _same_collision_record(got: CollisionRecord | None, want: CollisionRecord | None) -> bool:
    if got is None or want is None:
        return got is want
    if not np.array_equal(got.collided, want.collided):
        return False
    if got.known is None or want.known is None:
        return got.known is want.known
    return np.array_equal(got.known, want.known)


def _sides(n_rows: int, inputs: list[_ProofInput]) -> list[list[Any]]:
    """Each spliced row's record on each side (`_named_rows`), None where a side lacks it."""
    sides: list[list[Any]] = [[None, None] for _ in range(n_rows)]
    for side, (path, image, _) in enumerate(inputs):
        for row, held in _named_rows(path, image):
            sides[row][side] = held
    return sides


def _dispute_record(path: Path) -> Mapping[str, Any] | None:
    """`build_inputs.rsid_disputes` as `path` records it (spec §2c), or None where it
    holds no list of variants."""
    record = open_store(path).manifest.provenance.get(BUILD_INPUTS, {}).get("rsid_disputes")
    if isinstance(record, Mapping) and isinstance(record.get("alids"), list):
        return record
    return None


def _recorded_withheld(increment: Path) -> frozenset[str]:
    """The variants the Increment's build recorded a dispute reaching: a build always
    records them, so a record without them is a failed proof, never "none"."""
    record = _dispute_record(increment)
    if record is None:
        raise SpliceError(f"{increment}: build_inputs records no rsid_disputes alids")
    return frozenset(record["alids"])


def _source_withheld(source: Path) -> frozenset[str] | None:
    """The variants SOURCE's record lists a dispute reaching, or None where its blanks
    cannot be told apart: no record (built before #522), or one whose kept rows'
    disputes are unknown (`kept_unknown`, a splice onto such a release)."""
    record = _dispute_record(source)
    if record is None or record.get("kept_unknown", False) is not False:
        return None
    return frozenset(record["alids"])


def _named_rows(path: Path, image: np.ndarray) -> Iterator[tuple[int, tuple[str, str, Any, int]]]:
    """Each row of `path`'s axis with an image: where, and its ALID, name, source_alid and
    row on `path`'s own axis."""
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        for any_record in axis.records():
            record = alid_record(any_record)
            if image[record.variant_index] >= 0:
                yield int(image[record.variant_index]), (
                    record.alid, record.rsid or "", record.source_alid or None,
                    int(record.variant_index))


def _collisions(sides: list[list[Any]], inputs: list[_ProofInput]) -> set[int]:
    """The new §7 collisions: competing values, or a value meeting a blank that
    the other release recorded as collided or that its observations suggest."""
    present, valued = _held_flags(sides)
    found = {row for row, (theirs, mine) in enumerate(sides) if _different_origins(theirs, mine)}
    for side, (path, _, record) in enumerate(inputs):
        rows = np.flatnonzero(present.all(axis=1) & valued[:, 1 - side] & ~valued[:, side])
        found.update(_collided_rows(sides, rows, side, path, record))
    return found


def _collided_rows(sides: list[list[Any]], rows: np.ndarray, side: int,
                   path: Path, record: CollisionRecord | None) -> list[int]:
    """Of `rows`, those whose none on `side` is a collision (`_collisions`): the record's
    where it decides the row; else, for a SOURCE without one or a row its partial record
    leaves unknown, inferred from observation."""
    own = np.array([sides[int(row)][side][3] for row in rows], dtype=np.int64)
    if len(own) == 0:
        return []
    collided, decided = _recorded_collided(record, own)
    unknown = ~decided
    if unknown.any():
        collided[unknown] = _observed(path, own[unknown])
    return [int(row) for row, flag in zip(rows, collided.tolist(), strict=True) if flag]


def _recorded_collided(
    record: CollisionRecord | None, own: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """For each of `own` (rows of `path`'s axis), whether its collision record holds a
    collision there, and whether the record decides the row (spec §2c)."""
    if record is None:
        return np.zeros(len(own), dtype=bool), np.zeros(len(own), dtype=bool)
    collided = np.isin(own, record.collided)
    if record.known is None:
        return collided, np.ones(len(own), dtype=bool)
    return collided, collided | np.isin(own, record.known)


def _held_flags(sides: list[list[Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Per row and side: whether the side holds the row, and whether with a `source_alid`."""
    present = np.array([[held is not None for held in pair] for pair in sides], dtype=bool)
    valued = np.array([[held is not None and held[2] is not None for held in pair]
                       for pair in sides], dtype=bool)
    return present.reshape(-1, 2), valued.reshape(-1, 2)


def _observed(path: Path, rows: np.ndarray) -> np.ndarray:
    """Whether `path` observed each of `rows` of its shared axis, read from its record:
    an Overflow association there (the `by_variant` counts), or a Dense cell held and not
    imputed (`_dense_observed`)."""
    if not rows.size:
        return np.zeros(0, dtype=bool)
    started = time.perf_counter()
    offsets = release_arrays(path)["ragged"]["by_variant"]["offsets"]
    bounds = np.asarray(offsets.get_coordinate_selection(np.concatenate([rows, rows + 1])))
    seen = bounds[len(rows):] > bounds[:len(rows)]
    shared = np.load(dense_to_shared_path(path))
    where = np.searchsorted(shared, rows)
    on = where < len(shared)
    on[on] = shared[where[on]] == rows[on]
    seen[on] |= _dense_observed(path, where[on])
    log.info("proof: whether %s observed %d row(s), read in %.1f s (%d observed)",
             path.name, len(rows), time.perf_counter() - started, int(seen.sum()))
    return seen


def _dense_observed(path: Path, rows: np.ndarray) -> np.ndarray:
    """Whether a cell of each Dense row of `rows` (ascending) is held and not imputed,
    read as many rows at a time as the decoded-band budget holds (`band_rows`)."""
    from opengwasdb.encoding.banding import band_rows

    grid = release_arrays(path / "dense")
    codec = StoreCodec(open_store(path / "dense").manifest.encoding)
    batch = band_rows(int(grid["z"].shape[1]), inner_chunk_of(grid["z"])[0])
    out = np.zeros(len(rows), dtype=bool)
    for lo in range(0, len(rows), batch):
        part = (rows[lo : lo + batch], slice(None))
        mask = mask_plane(grid)
        held = observed_cells(
            codec.missing_mask(grid["z"].get_orthogonal_selection(part)), mask,
            None if mask is None else grid[mask].get_orthogonal_selection(part),
        )
        out[lo : lo + batch] = held.any(axis=1)
    return out


def _section_7(theirs: Any, mine: Any, withheld: AbstractSet[str],
               source_withheld: AbstractSet[str] | None, collided: bool) -> tuple[str, Any]:
    if theirs is None or mine is None:
        held = theirs if theirs is not None else mine
        return held[1], held[2]
    return (_table_name(theirs[0], theirs[1], mine[1], withheld, source_withheld),
            _table_source_alid(theirs[2], mine[2], collided))


def _table_name(alid: str, source: str, increment: str, withheld: AbstractSet[str],
                source_withheld: AbstractSet[str] | None) -> str:
    """ADR 0112 §7's table for a row both releases hold, one row of it per branch: both
    name it, the same name stands and two names are withheld; only SOURCE names it, its
    name stands unless the Increment's build recorded a dispute reaching it; only the
    Increment names it, its name stands unless SOURCE's build recorded a dispute reaching
    it, or SOURCE records no disputes at all (its blank may be one); neither, blank."""
    if source and increment:
        return source if source == increment else ""
    if source:
        return "" if alid in withheld else source
    return increment if increment and _no_source_dispute(alid, source_withheld) else ""


def _no_source_dispute(alid: str, source_withheld: AbstractSet[str] | None) -> bool:
    """Whether SOURCE's build recorded its disputes and none reached `alid`: only then is
    its blank one no SOURCE source named (§7)."""
    return source_withheld is not None and alid not in source_withheld


def _table_source_alid(source: str | None, increment: str | None,
                       collided: bool) -> str | None:
    """ADR 0112 §7's `source_alid` table for a row both releases hold, one row of it per
    branch: the same value stands; two values, or a value against a none where that
    release observed the row (`collided`), are none (ADR 0105 §8); a value against a none
    at a panel-only row stands."""
    if source == increment:
        return source
    if collided or (source is not None and increment is not None):
        return None
    return source if increment is None else increment


def _prove_rho(plan: SplicePlan, staged: Path, n_workers: int) -> Iterator[str]:
    """Every kept pair is SOURCE's bytes; every pair an added Analysis is in is what the
    estimator gives again from the spliced planes, since no Increment answer exists to
    compare such a pair with (§8b)."""
    group = release_arrays(plan.grid(plan.source))
    if "rho" not in group:
        return
    spliced = release_arrays(plan.grid(staged))["rho"]
    pairs = kept_pairs(plan.analysis_map)
    held = {name: np.asarray(spliced[name][:]) for name in ("rho", "n_null")}
    for name in ("rho", "n_null"):
        want = np.asarray(group["rho"][name][:])[pairs]
        if not _same(want, held[name][: len(pairs)]):
            yield f"Rho {name}: the kept pairs are not the source's bytes"
    if plan.add is not None:
        rest = {name: values[len(pairs):] for name, values in held.items()}
        yield from _prove_added_pairs(plan, staged, group["rho"], spliced, rest, n_workers)


#: The Rho settings a spliced matrix must keep from SOURCE's (§4): its added pairs are
#: estimated, and proven, under SOURCE's, never under what the staged release says.
_RHO_SETTINGS = ("z_thresh", "min_nulls", "window_bp", "grid_n", "method", "observed_only")


def _prove_added_pairs(
    plan: SplicePlan, staged: Path, source: Any, spliced: Any, held: Mapping[str, np.ndarray],
    n_workers: int,
) -> Iterator[str]:
    """An added Analysis's pairs, recomputed with SOURCE's recorded settings at SOURCE's
    thinned rows; a staged matrix whose settings or rows are not SOURCE's is refused."""
    theirs, mine = dict(source.attrs), dict(spliced.attrs)
    differing = [key for key in _RHO_SETTINGS if theirs.get(key) != mine.get(key)]
    thinned = np.asarray(source["variant_index"][:])
    if not _same(thinned, np.asarray(spliced["variant_index"][:])):
        differing.append("variant_index")
    if differing:
        yield f"Rho settings: the spliced matrix's {', '.join(differing)} are not SOURCE's"
        return
    rho, n_null, _ = _added_pairs(plan, staged, thinned, theirs, n_workers)
    again = {"rho": rho.astype(held["rho"].dtype), "n_null": n_null.astype(held["n_null"].dtype)}
    for name, values in again.items():
        if not _same(values, held[name]):
            yield f"Rho {name}: an added Analysis's pairs are not the estimator's again"


def _half_step(source: Path) -> float:
    """Half the release's `eaf` step in logit (§5); 0 for an exact plane."""
    eaf = open_store(source).manifest.encoding.eaf
    return float(eaf.step) / 2.0 if eaf.is_residual else 0.0


def _se_half_step(source: Path) -> float:
    """Half the release's `se` step in log (ruling 10); 0 for a `float16` plane, which
    holds each added SE as the Increment does."""
    se = open_store(source).manifest.encoding.se
    return float(se.step) / 2.0 if se.is_residual else 0.0


__all__ = [
    "PRUNED_ASKED", "answer_reference", "prove_answers", "prove_splice", "stated_reference_ns",
]
