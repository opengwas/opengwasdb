"""`splice-release --add`: the proof of a splice, and the surgery it proves (ADR 0112 §8b,
#522, #599).

The splice is `replaced`, the seed with `a` replaced and `f`, `g` added, run once for the
module. The added Analyses' answer proof compares `eaf` within the release's half step in
logit, ogquery 0.8's `array_differences(eaf_logit_tolerance=)`; the cell proof and the
surgeries read each plane once across workers.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from ogquery.variant_keys import VariantKeys
from read_counts import OVERFLOW, counted_reads, rechunked
from splice_increments import (
    I_ONLY,
)
from splice_releases import SUBSET, copied, subset_list

from opengwasdb.encoding import banding
from opengwasdb.splice import overflow as splice_overflow
from opengwasdb.splice import proof as splice_proof
from opengwasdb.splice import release as splice
from opengwasdb.splice.proof import prove_splice
from opengwasdb.splice.release import (
    SpliceProofError,
    plan_splice,
)
from opengwasdb.store_reader.guard import ReleaseIdentity
from tests.splice_add_cases import ADDED, SPLICED, _manifest, _rewrite
from tests.splice_add_cases import replaced as replaced

# ── the splice (§2, §4, §5, §7, §8b) ─────────────────────────────────────────


def test_the_added_answer_proof_holds_the_increments_answers(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """§8b: every added id and the new variants asked of the Increment and the spliced
    release, `eaf` within half the release's step in logit (§5, D2). The tolerance is what
    lets them agree: at none, the residual-coded `eaf` differs from the Increment's exact
    one, so the comparison is not vacuous."""
    answers = replaced["report"]["proof"]["answer_proof"]["added"]
    assert answers["differences"] == 0 and answers["questions"] > 0
    assert answers["new_alids_asked"] == len(I_ONLY)
    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    manifest = _manifest(replaced["path"])
    identity = ReleaseIdentity(manifest["store_id"], manifest["release_id"])
    monkeypatch.setattr(splice_proof, "_half_step", lambda _source: 0.0)
    _, differences = splice_proof._added_answer_proof(plan, replaced["path"], identity)
    assert differences and all(d.startswith("added: ") for d in differences)
    assert any(d.endswith("/eaf") for d in differences), differences


def test_the_answer_proof_walks_each_pair_in_lockstep_and_answers_as_one_process(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SOURCE and the spliced release asked SOURCE's question set, and the Increment and the
    spliced release asked the Increment's, are walked in lockstep (`projected_answers`):
    each pair of answers compared and let go of before the next is asked, so a walk holds
    one answer at a time, never its release's whole answer set (#599: ~150 GB a walk on
    OGS-00011, which ran them one at a time). The two pairs run at once, each in its own
    forked worker, which builds its question set once; each walk's reads take the pair's
    share of the workers. The counts and the differences are the one process's, and a
    difference is still found."""
    import gc
    import os
    import threading
    import time
    import weakref

    from opengwasdb.store import query_digests

    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    manifest = _manifest(replaced["path"])
    identity = ReleaseIdentity(manifest["store_id"], manifest["release_id"])
    monkeypatch.setattr(splice_proof, "_half_step", lambda _source: 0.0)
    built = tmp_path / "built"
    built.mkdir()
    own = query_digests.reference_of

    def reference_of(q: Any, *args: Any, **kwargs: Any) -> Any:
        (built / f"{os.getpid()}-{time.monotonic_ns()}").touch()
        return own(q, *args, **kwargs)

    monkeypatch.setattr(query_digests, "reference_of", reference_of)
    # The reference's ALID map reaches the walks as the arrays `VariantKeys` holds, put
    # through the splice's map once a question set: never a dict of every ALID that each
    # walk's projector encodes again (#599 round 6: on OGS-00011, 101 s to make the dict
    # and 343 s in the two walks' projectors, re-encoding it and indexing it twice).
    encoded = tmp_path / "encoded"
    encoded.mkdir()
    of_mapping: Any = vars(VariantKeys)["of_mapping"].__func__

    def counted(cls: type[VariantKeys], mapping: Any) -> VariantKeys:
        if not isinstance(mapping, VariantKeys):
            (encoded / f"{os.getpid()}-{time.monotonic_ns()}").write_text(str(len(mapping)))
        found: VariantKeys = of_mapping(cls, mapping)
        return found

    monkeypatch.setattr(VariantKeys, "of_mapping", classmethod(counted))
    serial = splice_proof._answer_proof(plan, replaced["path"], identity)
    assert serial[1], "the stricter tolerance leaves a difference to find"
    # In one process, each question set is built once: SOURCE's, then the Increment's.
    assert [entry.name.split("-")[0] for entry in built.iterdir()] == [str(os.getpid())] * 2
    for entry in built.iterdir():
        entry.unlink()
    met = tmp_path / "met"
    met.mkdir()
    real = query_digests.projected_answers

    def held_numbers(answer: Any) -> list[Any]:
        # `eaf` apart: the added judge keeps a pair's `eaf` where it differs within the
        # pair's own ρ, to judge it again within the whole walk's (`_AddedJudge`), and the
        # tolerance here is left to differ.
        return [weakref.ref(values) for name, values in (
            answer.items() if isinstance(answer, dict) else ())
            if isinstance(values, np.ndarray) and values.dtype.kind in "fiu"
            and name not in ("variant_index", "analysis_index", "eaf")]

    # A walk's every collection would traverse the caller's heap (on OGS-00011 the 45-minute
    # write's: 17 times slower than the walk alone, #599 round 5) and its question set: both
    # are frozen out of collection (`gc.freeze`) while the walks run, and thawed after.
    callers = [object()]

    # A pair's two walks run at once, each on its own thread, not in turns (#599 round 7:
    # since ogquery answers on its workers, a walk mostly waits): each walk's first answer
    # is asked while the other's is, which turn-taking never does.
    rendezvous = threading.Barrier(2, timeout=30)

    def walked(path: Any, reference: Any, **kwargs: Any) -> Any:
        collected = {id(entry) for entry in gc.get_objects()}
        assert id(callers) not in collected and id(reference) not in collected, path
        (met / f"{os.getpid()}-{time.monotonic_ns()}").write_text(
            f"{Path(path).resolve()}\t{kwargs.get('workers')}")
        deadline = time.monotonic() + 60
        while len({e.name.split("-")[0] for e in met.iterdir()}) < 2 and (
                time.monotonic() < deadline) and kwargs.get("workers") != 4:
            os.sched_yield()
        rendezvous.wait()
        held: list[list[Any]] = []
        for item in real(path, reference, **kwargs):
            # Of the answers before this one, all but two were compared and let go of: the
            # one the judge compares and the one waiting for it. Three are held at most.
            assert all(ref() is None for refs in held[:-2] for ref in refs), (
                path, item.section, item.name)
            held = [*held[-2:], held_numbers(item.answer)]
            yield item

    monkeypatch.setattr(query_digests, "projected_answers", walked)
    # A fixture's question set is small: two fit whatever the host holds (`pool_workers`).
    monkeypatch.setattr(splice_proof, "PAIR_BYTES", {"source": 2**20, "added": 2**20})
    assert splice_proof._answer_proof(plan, replaced["path"], identity, 4) == serial
    assert gc.get_freeze_count() == 0
    assert not [entry.read_text() for entry in encoded.iterdir()], "a walk encoded a dict"
    walks = [(entry.name.split("-")[0], *entry.read_text().split("\t"))
             for entry in met.iterdir()]
    walkers = {pid for pid, _path, _workers in walks}
    assert len(walks) == 4 and len(walkers) == 2, walks
    assert str(os.getpid()) not in walkers
    # Each worker walks one pair, the spliced release and the release it is held to, and
    # each walk reads on the pair's share of the four workers.
    spliced = str(Path(replaced["path"]).resolve())
    for pid in walkers:
        paths = [path for p, path, _ in walks if p == pid]
        assert len(paths) == 2 and paths.count(spliced) == 1, walks
    assert {workers for _pid, _path, workers in walks} == {"2"}, walks
    builders = sorted(entry.name.split("-")[0] for entry in built.iterdir())
    assert sorted(walkers) == builders, (walkers, builders)
    # In one process as on workers: frozen while the walks run, and thawed after.
    assert splice_proof._answer_proof(plan, replaced["path"], identity, 1) == serial
    assert gc.get_freeze_count() == 0 and id(callers) in {id(o) for o in gc.get_objects()}
    # A read the spliced release refuses (§15) reaches the parent as the walk raised it,
    # naming the variant and Analysis, on four workers as on one (never
    # `BrokenProcessPool`, #599 review 2), noted with its walk.
    from ogquery.associations.record import InvalidAssociations

    def refused(path: Any, reference: Any, **kwargs: Any) -> Any:
        if Path(path) == Path(replaced["path"]):
            raise InvalidAssociations(f"Ragged Overflow of {path}", np.array([17]),
                                      np.array([2]), np.array([3]))
        return real(path, reference, **kwargs)

    monkeypatch.setattr(query_digests, "projected_answers", refused)
    errors = []
    for workers in (1, 4):
        with pytest.raises(InvalidAssociations) as caught:
            splice_proof._answer_proof(plan, replaced["path"], identity, workers)
        errors.append(caught.value)
    assert str(errors[1]) == str(errors[0]) and "variant 17, analysis 2" in str(errors[1])
    assert errors[1].__notes__ == errors[0].__notes__, errors[1].__notes__
    assert errors[1].__notes__[0].startswith("answer walk 2 of 4: source, ")


def test_the_cell_proof_refuses_an_added_cell_it_does_not_hold(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An added Analysis's z code moved in the spliced plane: the proof names it."""
    import zarr

    copy = copied(replaced["path"], tmp_path)
    plane = zarr.open_array(str(copy / "dense" / "data.zarr" / "z"), mode="r+")
    column = SPLICED.index("f")
    plane[0, column] = np.int16(int(plane[0, column]) + 7)
    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    monkeypatch.setattr(splice_proof, "_answer_proof", lambda *_args: ({}, []))
    manifest = _manifest(copy)
    with pytest.raises(SpliceProofError) as refused:
        prove_splice(plan, copy, ReleaseIdentity(manifest["store_id"], manifest["release_id"]))
    assert any(d.startswith("Dense z of added f at row 0") for d in refused.value.differences)


def test_the_cell_proof_names_an_added_overflow_eaf_not_coded_from_the_increment(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An added Overflow `eaf` code moved in the spliced release's last window: the proof
    names its ordinal, the first not coded from the Increment's exact value, as it did when
    it read every added row in one process (#599 fix round 1: the check runs in the
    windows that read those rows, two workers splitting them)."""
    import zarr

    from opengwasdb.splice import overflow as splice_overflow

    copy = copied(replaced["path"], tmp_path)
    ragged = zarr.open_group(str(copy / "data.zarr" / "ragged"), mode="r+")
    offsets = np.asarray(ragged["offsets"][:], dtype=np.int64)
    n_kept = len(SPLICED) - len(ADDED)
    codes = np.asarray(ragged["eaf"][:])
    rows = np.arange(int(offsets[n_kept]), int(offsets[-1]))
    if codes.dtype.kind == "i":
        rows = rows[(codes[rows] > -100) & (codes[rows] < 100)]
    assert len(rows) > 1, "the added segments hold coded frequencies"
    ordinal = int(rows[-1])
    moved = codes[ordinal] + (np.int8(20) if codes.dtype.kind == "i" else np.float32(0.25))
    ragged["eaf"][ordinal] = moved
    aid = SPLICED[int(np.searchsorted(offsets, ordinal, side="right")) - 1]
    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    monkeypatch.setattr(splice_proof, "_answer_proof", lambda *_args: ({}, []))
    monkeypatch.setattr(splice_overflow, "SPAN_ROWS", max(8, len(codes) // 3))
    manifest = _manifest(copy)
    with pytest.raises(SpliceProofError) as refused:
        prove_splice(plan, copy, ReleaseIdentity(manifest["store_id"], manifest["release_id"]),
                     n_workers=2)
    assert (f"Overflow eaf of added {aid} at ordinal {ordinal}: not coded from the "
            "Increment's value") in refused.value.differences


@pytest.mark.parametrize(("budget_gib", "beside"), [
    (40, True),   # both question sets at once beside the cells
    (30, False),  # both at once only without the cells: the cells go first
    (25, True),   # one at a time either way: beside the cells
    (9, False),   # not even one beside the cells
])
def test_the_answer_walks_run_beside_the_cells_only_where_that_costs_them_no_set(
    monkeypatch: pytest.MonkeyPatch, budget_gib: int, beside: bool,
) -> None:
    """The answer proof begins beside the cell proof only where memory holds its question
    sets there as many at once as it would after the cells (#599 round 7: on OGS-00011 a
    set's pair peaked at 63 GB; beside the cells only one fit, and the sets in turns took
    longer than the cells and the sets at once). While they walk, this process's BLAS runs
    on one thread: a walk's fork beside a multi-threaded DGEMM -- Rho's sums -- stopped both
    for good (review of 12c3f8d8); before they begin, and once they end, BLAS is as it was."""
    import threading
    from types import SimpleNamespace

    from threadpoolctl import threadpool_info, threadpool_limits

    from opengwasdb.encoding import memory

    def blas_threads() -> set[int]:
        return {i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"}

    gib = 2**30
    monkeypatch.setattr(memory, "available_memory_bytes", lambda *_: 4 * budget_gib * gib)
    monkeypatch.setattr(memory, "resident_bytes", lambda *_: 2 * gib)
    monkeypatch.setattr(splice_proof, "PAIR_BYTES", {"source": 12 * gib, "added": 10 * gib})
    monkeypatch.setattr(splice_proof, "CELL_PROOF_WORKER_BYTES", gib)
    ran: list[str] = []
    walking: list[set[int]] = []

    def answered(*_args: Any) -> tuple[dict[str, Any], list[str]]:
        ran.append(threading.current_thread().name)
        walking.append(blas_threads())
        return {}, []

    monkeypatch.setattr(splice_proof, "_answer_proof", answered)
    plan: Any = SimpleNamespace(add=object())
    with threadpool_limits(limits=4, user_api="blas"):
        assert blas_threads() == {4}, "fixture: BLAS on four threads"
        with splice_proof._walks_begun(plan, Path("staged"), Any, 8) as walks:
            # The cells' 8 GiB (8 workers) and a set's 12.5 GiB beside the parent's 2 GiB.
            assert ran == ([] if not beside else ran)
            # The cells' own BLAS, Rho's among it: on one thread only beside the walks.
            assert blas_threads() == ({1} if beside else {4})
            assert walks.verdict() == ({}, [])
        assert blas_threads() == {4}
    # Begun after the cells or beside them, on a thread of its own: validate runs beside it.
    assert ran == ["answer proof"], ran
    assert walking == [{1}]


@pytest.mark.parametrize(("budget_gib", "walking"), [
    (30, 1),  # validate and one question set: validate begins as SOURCE's set ends
    (20, 0),  # not even one beside validate: validate follows the walks
])
def test_validate_runs_beside_the_answer_walks_once_the_cells_are_proved(
    monkeypatch: pytest.MonkeyPatch, budget_gib: int, walking: int,
) -> None:
    """`validate` (`prove_splice`'s ``beside``) begins once the cells are proved, as soon as
    no more question sets are left walking than memory holds beside it, and runs while
    they walk on (#599: on OGS-00011 the Increment's set walked 32 min alone after the
    cells, and validate's 16 min followed the proof)."""
    import threading
    from types import SimpleNamespace

    from opengwasdb.encoding import memory

    gib = 2**30
    monkeypatch.setattr(memory, "available_memory_bytes", lambda *_: 4 * budget_gib * gib)
    monkeypatch.setattr(memory, "resident_bytes", lambda *_: 2 * gib)
    monkeypatch.setattr(splice_proof, "PAIR_BYTES", {"source": 12 * gib, "added": 12 * gib})
    monkeypatch.setattr(splice_proof, "CELL_PROOF_WORKER_BYTES", gib)
    monkeypatch.setattr(splice_proof, "VALIDATE_BYTES", 10 * gib)
    events: list[str] = []
    for step in ("_require_axis", "spliced_spaces"):
        monkeypatch.setattr(splice_proof, step, lambda *_args: None)
    for step in ("_prove_names", "_prove_admission", "_prove_rho",
                 "_probe_dropped_and_pruned"):
        monkeypatch.setattr(splice_proof, step, lambda *_args: iter(()))
    monkeypatch.setattr(splice_proof, "prove_cells", lambda *_args: (
        events.append("cells"), SimpleNamespace(kept=[], added=[], cells=0))[1])
    monkeypatch.setattr(splice_proof, "prove_overflow_cells", lambda *_args: SimpleNamespace(
        kept=[], added=[], eaf=[]))
    validating = threading.Event()

    def answered(*args: Any) -> tuple[dict[str, Any], list[str]]:
        judged = args[-1]
        events.append("source walked")
        judged("source")
        if walking:  # the Increment's set walks on beside validate
            assert validating.wait(30), "validate did not begin beside the walk"
        events.append("added walked")
        judged("added")
        return {"questions": 0}, []

    def validated() -> dict[str, Any]:
        events.append("validate")
        validating.set()
        return {"ok": True}

    monkeypatch.setattr(splice_proof, "_answer_proof", answered)
    plan: Any = SimpleNamespace(hybrid=True, add=object(), n_kept=1, added_ids=("f",),
                                dropped_only=(), removed_alids=())
    beside = splice_proof.Beside(validated)
    proof = prove_splice(plan, Path("staged"), Any, n_workers=8, beside=beside)
    assert proof["answer_proof"] == {"questions": 0}
    assert beside.result == {"ok": True} and beside.seconds is not None
    assert events.index("cells") < events.index("validate"), events
    assert events.index("source walked") < events.index("validate"), events
    assert (events.index("validate") < events.index("added walked")) == bool(walking), events


def test_the_cell_proof_reads_each_plane_of_three_releases_once_across_workers(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kept columns held to SOURCE's and the added ones to the Increment's come from one
    read of each spliced plane, never one read for each comparison; SOURCE's and the
    Increment's planes are read once too, and the bands are split across two workers. Each
    release is stored again in several row shards and column chunks, so a re-read cannot
    hide in one chunk; the plan is taken of the releases as built and pointed at the copies.
    The names proof and the Rho proof, which read observations and thinned rows of their
    own, stand down (#599: they are the pass's next consumers, not yet on it)."""
    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    copies = {name: rechunked(copied(release, tmp_path / name), (200, 4), (100, 2))
              for name, release in (("source", splice_seed), ("increment", splice_increment),
                                    ("spliced", replaced["path"]))}
    # Each release's EAF exception table, stored again in chunks of 8 entries, 32 a shard.
    tables = ("eaf_exception_index", "eaf_exception_value")
    for release in copies.values():
        rechunked(release, (32,), (8,), planes=tables)
        # Its Overflow, in chunks of 8 rows: the spliced release's first added row (1,797)
        # falls inside one, and the Increment's rows two windows map to share some.
        rechunked(release, (32,), (8,), planes=(*OVERFLOW, *tables),
                  group_path="data.zarr/ragged")
    held = {name: _stored(release, tables[0]) for name, release in copies.items()}
    assert held["spliced"] >= 4 * 8 and held["source"] >= 2 * 8, held
    assert plan.add is not None
    plan = replace(plan, source=copies["source"],
                   add=replace(plan.add, path=copies["increment"]))
    # The answer walks run beside the cell proof where memory holds both (#599 round 7:
    # ~18 min of cells, then the walks, on OGS-00011): the two meet as the cells begin.
    import threading

    beside = threading.Barrier(2, timeout=30)
    cells = splice_proof.prove_cells

    def answered(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], list[str]]:
        beside.wait()
        return {}, []

    def proved(*args: Any) -> Any:
        beside.wait()
        return cells(*args)

    monkeypatch.setattr(splice_proof, "_answer_proof", answered)
    monkeypatch.setattr(splice_proof, "prove_cells", proved)
    monkeypatch.setattr(splice_proof, "PAIR_BYTES", {"source": 2**20, "added": 2**20})
    monkeypatch.setattr(splice_proof, "CELL_PROOF_WORKER_BYTES", 2**20)
    monkeypatch.setattr(splice_proof, "_prove_names", lambda *_args: iter(()))
    monkeypatch.setattr(splice_proof, "_prove_rho", lambda *_args: iter(()))
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", banding.BYTES_PER_CELL * 7 * 100)
    monkeypatch.setattr(splice_overflow, "SPAN_ROWS", 400)
    manifest = _manifest(copies["spliced"])
    identity = ReleaseIdentity(manifest["store_id"], manifest["release_id"])
    looked_up = _counted_eaf_lookups(monkeypatch, tmp_path / "looked-up")
    with counted_reads(monkeypatch, tmp_path / "reads", rendezvous=2) as reads:
        proof = prove_splice(plan, copies["spliced"], identity, n_workers=2)
    # Each band resolves each excepted cell's key once: the decode's lookup, which the added
    # check shares, never a second lookup of the band's keys, kept columns included.
    excepted = sum(_excepted_cells(release) for release in copies.values())
    assert excepted, "the grids hold EAF exceptions to look up"
    assert looked_up() == excepted, (looked_up(), excepted)
    rows = int(zarr.open_array(str(copies["spliced"] / "dense" / "data.zarr" / "z")).shape[0])
    assert rows > 200, "the grid has several shards and bands to split"
    assert proof["dense_cells"] == rows * len(SPLICED)
    planes = tuple(f"dense/data.zarr/{plane}" for plane in ("z", "se", "eaf", "imputed"))
    for release in copies.values():
        reads.assert_once(release, planes, tol=1.0)
        assert len(reads.processes(release, "dense/data.zarr/z")) == 2, release
        # Each chunk of the EAF exception table is read once: the bands' entries are
        # streamed in row order, never looked up again by the decode or the added check.
        for table in tables:
            chunks = -(-_stored(release, table) // 8)
            assert reads.chunk_reads(release, f"dense/data.zarr/{table}") == {
                (c,): 1 for c in range(chunks)}, (release, table)
    # The Overflow: the spliced release's chunk holding the first added row is read once,
    # by the window holding kept rows and added ones both; a chunk of the Increment (or
    # SOURCE) two windows map to is read once, by the parent, and handed to both. Every
    # chunk SOURCE's kept segments touch, and the Increment's and spliced release's every
    # chunk, once; SOURCE's dropped `a` alone, never (#599 review 2: 1.0507 times the
    # stored `variant_index` on OGS-00011, from 1,019 Increment chunk reads of 970).
    offsets = np.asarray(zarr.open_array(
        str(copies["source"] / "data.zarr" / "ragged" / "offsets"))[:])
    first_kept = int(offsets[1])
    assert first_kept % 8 and int(_offsets(copies["spliced"])[3]) % 8, "cuts inside chunks"
    for name, release in copies.items():
        for plane in (f"data.zarr/ragged/{p}" for p in OVERFLOW):
            if not (release / plane).exists():
                continue
            rows = int(zarr.open_array(str(release / plane)).shape[0])
            first = first_kept // 8 if name == "source" else 0
            assert reads.chunk_reads(release, plane) == {
                (c,): 1 for c in range(first, -(-rows // 8))}, (name, plane)


def test_the_overflow_surgery_carries_the_kept_segments_across_workers(
    splice_seed: Path, splice_increment: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Overflow surgery writes each sequence's kept segments a window of whole output
    shards at a time across two workers (#599: 377 s on OGS-00011, four sequences of 881M
    in one process), and what it writes is what one process writes, array by array."""
    from opengwasdb.store.rewrite import copy_release
    from opengwasdb.store_reader.layout import ArrayRole

    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    source = copied(splice_seed, tmp_path / "source")
    rechunked(source, (32,), (8,), planes=OVERFLOW, group_path="data.zarr/ragged")
    assert plan.add is not None
    plan = replace(plan, source=source)
    monkeypatch.setattr(splice, "_SEGMENT_READ", 64)
    # The staged sequences in shards of 32 rows, 8-row chunks: several windows to split.
    create = splice.store_arrays.create_array

    def small_shards(group: Any, name: str, role: Any, **kwargs: Any) -> Any:
        if role is ArrayRole.ASSOCIATION_SEQUENCE and "data" not in kwargs:
            kwargs.update(inner_chunk=(8,), shards=(32,))
        return create(group, name, role, **kwargs)

    monkeypatch.setattr(splice.store_arrays, "create_array", small_shards)
    written = {}
    for n_workers in (1, 2):
        staged = tmp_path / f"staged-{n_workers}"
        copy_release(source, staged, splice._left_out(source))
        with counted_reads(monkeypatch, tmp_path / f"reads-{n_workers}", rendezvous=n_workers) \
                as reads:
            splice._splice_overflow(plan, source, staged, None, n_workers=n_workers)
        group = zarr.open_group(str(staged / "data.zarr" / "ragged"), mode="r")
        written[n_workers] = {name: np.asarray(group[name][...]) for name in OVERFLOW
                              if name in group}
    n_kept = int(zarr.open_array(str(staged / "data.zarr" / "ragged" / "offsets"))[-1])
    assert n_kept > 2 * 64, "the sequences span several windows"
    assert zarr.open_array(str(staged / "data.zarr" / "ragged" / "z")).shards == (32,)
    for name in ("variant_index", "z", "se", "eaf"):
        assert len(reads.processes(source, f"data.zarr/ragged/{name}")) == 2, name
    assert written[1].keys() == written[2].keys() and written[1]
    for name, values in written[1].items():
        assert np.array_equal(values, written[2][name], equal_nan=True), name
    # The whole surgery hands the by_variant index its workers too (#599 final review: the
    # round-9 splice spent 456 s indexing OGS-00011's 881M Overflow rows in one process),
    # and so do the added pairs' Rho, the subsets' rebuild and the proof's Rho (#599 workers
    # review: at --n-workers 32 the Hamilton splice spent 1,868 s in Rho, 3,652 s in hm3).
    from opengwasdb.layouts.dense import indexed_subsets, rho
    from opengwasdb.layouts.ragged import by_variant

    given: dict[str, list[int]] = {"by_variant": [], "rho": [], "subsets": []}

    def recorded(module: Any, name: str, key: str) -> None:
        original = getattr(module, name)

        def spy(*args: Any, **kwargs: Any) -> Any:
            given[key].append(kwargs["n_workers"])
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, spy)

    recorded(by_variant, "build_variant_index", "by_variant")
    recorded(rho, "_estimated_pairs", "rho")
    recorded(indexed_subsets, "_publish_subset", "subsets")
    phases = splice._Phases(plan)
    staged = tmp_path / "surgery"
    _, dense = splice._surgery(plan, staged, "spliced",
                               splice.lineage_entry(plan, reason=None, at="now"), phases,
                               None, n_workers=2)
    assert given == {"by_variant": [2], "rho": [2], "subsets": []}
    inputs = splice.PostInputs(
        None, {SUBSET: splice.SubsetInput(subset_list(tmp_path), "skip")})
    splice._post_steps(plan, staged, inputs, 2, phases, dense)
    assert given["subsets"] == [2]
    assert not list(splice_proof._prove_rho(plan, staged, 2))
    assert given["rho"] == [2, 2], "the proof re-estimates the added pairs on the workers"


def test_the_dense_surgery_reads_each_plane_once_across_workers_and_counts_its_cells(
    splice_seed: Path, splice_increment: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Dense surgery writes the spliced grid a shard row a band across two workers
    (#599: 8,588 s on OGS-00011, every plane in turn in one process): SOURCE's and the
    Increment's planes each read once, every chunk, SOURCE's EAF exception table streamed
    once in row order, never held whole; and the stored cells it reports are the spliced
    `z` cells that decode to a value, counted in the pass, not in a decode afterwards."""
    from ogquery.encoding.planes import DenseZPlane

    from opengwasdb.store.open import open_store
    from opengwasdb.store.rewrite import copy_release

    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    copies = {name: rechunked(copied(release, tmp_path / name), (200, 4), (100, 2))
              for name, release in (("source", splice_seed), ("increment", splice_increment))}
    tables = ("eaf_exception_index", "eaf_exception_value")
    rechunked(copies["source"], (32,), (8,), planes=tables)
    # SOURCE's recorded layout, as its rechunked planes now hold it: the spliced planes are
    # written in shards of 200 rows, so the grid's bands are several.
    def layout(manifest: dict[str, Any]) -> None:
        manifest["provenance"]["dense"].update(chunk_shape=[100, 2], shard_shape=[200, 4])

    _rewrite(copies["source"] / "dense" / "manifest.json", layout)
    assert plan.add is not None
    plan = replace(plan, source=copies["source"],
                   add=replace(plan.add, path=copies["increment"]))
    staged = tmp_path / "staged"
    copy_release(copies["source"], staged, splice._left_out(copies["source"]))
    with counted_reads(monkeypatch, tmp_path / "reads", rendezvous=2) as reads:
        surgery = splice._splice_dense(plan, copies["source"], staged, None, n_workers=2)
    z = zarr.open_array(str(staged / "dense" / "data.zarr" / "z"))
    assert int(z.shape[0]) > 200 and tuple(z.shards) == (200, 4), "several shard rows"
    for name, release in copies.items():
        planes = tuple(f"dense/data.zarr/{p}" for p in ("z", "se", "eaf", "imputed")
                       if (release / "dense" / "data.zarr" / p).exists())
        reads.assert_once(release, planes, tol=1.0)
        assert len(reads.processes(release, "dense/data.zarr/z")) == 2, name
    for table in tables:
        chunks = -(-_stored(copies["source"], table) // 8)
        assert chunks > 2 and reads.chunk_reads(
            copies["source"], f"dense/data.zarr/{table}") == {(c,): 1 for c in range(chunks)}
    group = zarr.open_group(str(staged / "dense" / "data.zarr"), mode="r")
    plane = DenseZPlane.open(group, open_store(staged / "dense").manifest.encoding)
    assert surgery.stored_cells == int(np.isfinite(plane.band(0, int(z.shape[0]))).sum()) > 0


def _offsets(release: Path) -> np.ndarray:
    return np.asarray(zarr.open_array(str(release / "data.zarr" / "ragged" / "offsets"))[:])


def _counted_eaf_lookups(monkeypatch: pytest.MonkeyPatch, where: Path) -> Any:
    """Count the keys every process asks an EAF exception table for on behalf of the Dense
    cell proof (`splice_cells`); returns the total."""
    import os
    import traceback

    from ogquery.encoding.codec import EafExceptionTable

    where.mkdir()
    own = EafExceptionTable.lookup

    def lookup(self: Any, positions: np.ndarray) -> np.ndarray:
        if any(frame.filename.endswith("splice/cells.py") for frame in traceback.extract_stack()):
            with open(where / str(os.getpid()), "a", encoding="utf-8") as out:
                out.write(f"{len(np.asarray(positions).reshape(-1))}\n")
        return own(self, positions)

    monkeypatch.setattr(EafExceptionTable, "lookup", lookup)
    return lambda: sum(int(n) for path in where.iterdir() for n in path.read_text().split())


def _excepted_cells(release: Path) -> int:
    """The cells of ``release``'s Dense `eaf` plane coded as an exception."""
    from ogquery.encoding.codec import EAF_EXCEPTION

    codes = np.asarray(zarr.open_array(str(release / "dense" / "data.zarr" / "eaf"))[:])
    return int(np.count_nonzero(codes.astype(np.int64) == EAF_EXCEPTION))


def _stored(release: Path, table: str) -> int:
    """The entries of ``release``'s Dense exact table ``table``; 0 where it holds none."""
    path = release / "dense" / "data.zarr" / table
    return int(zarr.open_array(str(path)).shape[0]) if path.exists() else 0
