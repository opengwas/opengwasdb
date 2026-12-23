"""`splice-release --add` and the collision record: a completion carries it, a splice merges
the kept and the added rows' records, and the plan and the proof refuse one malformed
(ADR 0112, #522).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from clump_stores import panel_rows
from splice_releases import SUBSET, answer_proof_stood_down, copied, subset_list

from opengwasdb.layouts.hybrid.splice import (
    SpliceError,
    SpliceProofError,
    plan_splice,
)
from opengwasdb.layouts.hybrid.splice_proof import prove_splice
from opengwasdb.store.collisions import COLLIDED_FILENAME, KNOWN_FILENAME
from opengwasdb.store_reader.guard import ReleaseIdentity
from tests.splice_add_cases import (
    EUR,
    _format_stamps,
    _make_legacy,
    _manifest,
    _planted_collisions,
    _record,
    _record_alids,
    _rewritten_sources,
    _source_names,
)
from tests.splice_add_cases import replaced as replaced

# ── the collision record ─────────────────────────────────────────────────────


def test_completion_carries_the_collision_record(splice_seed: Path, tmp_path: Path) -> None:
    """A build records its collided rows and its completion carries them, renumbered
    onto the completed axis by ALID (#522 fix rounds 10 and 11): two collisions planted
    in the seed's observed build come out at the same variants."""
    from clump_stores import Row, completion_panel

    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

    alids = {panel_rows()[5].alid, panel_rows()[-2].alid}
    observed = _planted_collisions(splice_seed.parent / "observed" / "observed.opengwasdb",
                                   tmp_path / "observed", alids)
    original = _record(observed).collided
    assert _record_alids(observed, original) == alids
    extra = Row("21", 100, "A", "C", 0.0)
    assert extra.alid not in _source_names(observed)
    panel = completion_panel(tmp_path / "ld_panel", extra=extra)
    completed = tmp_path / "completed.opengwasdb"
    complete_hybrid_store(observed, completed,
                          PanelSource(panel, ancestry="EUR"),
                          CompletionOptions(min_cor=0.0, release_id="carried"))
    assert extra.alid in _source_names(completed)
    assert _record_alids(completed, original) != alids, "a collided row must move"
    assert _format_stamps(completed) == ("0.3.1", "0.3.0")
    record = _record(completed)
    assert record.known is None and _record_alids(completed, record.collided) == alids
    assert _manifest(completed)["provenance"]["build_inputs"]["source_alid_collisions"] == {
        "n_rows": 2, "kept_unknown": False}


def test_a_legacy_hybrid_completion_keeps_030(splice_seed: Path, tmp_path: Path) -> None:
    from clump_stores import completion_panel

    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

    source = copied(splice_seed.parent / "observed" / "observed.opengwasdb", tmp_path / "legacy")
    _make_legacy(source)
    completed = tmp_path / "completed.opengwasdb"
    complete_hybrid_store(source, completed,
                          PanelSource(completion_panel(tmp_path / "ld_panel"), ancestry="EUR"),
                          CompletionOptions(min_cor=0.0, release_id="legacy"))
    assert _format_stamps(completed) == ("0.3.0", "0.3.0")
    assert _record(completed) is None


def test_a_recorded_source_merges_by_the_records(replaced: dict[str, Any]) -> None:
    """Both builds record their collisions, so the merge reads them, says so, and the
    spliced release records its own for the next splice (#522 fix round 10): none here,
    since neither build collided."""
    assert replaced["report"]["names"]["collisions"] == "recorded"
    record = _record(replaced["path"])
    assert record.collided.tolist() == [] and record.known is None


def test_the_merge_records_the_collisions_it_makes(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """Two builds that name one variant's source two ways collide at the merge: the row
    is none, and the spliced record holds it, though neither build's record does (#522
    fix round 11)."""
    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    alid = panel_rows()[5].alid
    increment, _ = _rewritten_sources(splice_increment, tmp_path / "i", {alid: "21:1:A:C"})
    destination = tmp_path / "spliced.opengwasdb"
    with answer_proof_stood_down():
        splice_release(splice_seed, destination, add=increment, drop=["a"], ld_stores=EUR,
                       indexed_subsets={SUBSET: SubsetInput(subset_list(splice_seed.parent),
                                                            "skip")})
    assert _record(splice_seed).collided.tolist() == _record(increment).collided.tolist() == []
    assert _record_alids(destination, _record(destination).collided) == {alid}


def test_a_drop_keeps_the_kept_rows_collisions(splice_seed: Path, tmp_path: Path) -> None:
    """A drop's record is SOURCE's at the rows it keeps, renumbered: a collision at a row
    only the dropped Analysis observed goes with the row (#522 fix round 11)."""
    from splice_releases import E_ONLY

    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    kept, pruned = panel_rows()[40].alid, E_ONLY[0].alid
    source = _planted_collisions(splice_seed, tmp_path / "b", {kept, pruned})
    destination = tmp_path / "dropped.opengwasdb"
    with answer_proof_stood_down():
        run = splice_release(source, destination, drop=["e"], ld_stores=EUR,
                             indexed_subsets={SUBSET: SubsetInput(
                                 subset_list(splice_seed.parent), "skip")})
    assert pruned in run.report["variants_removed"]
    assert _record_alids(destination, _record(destination).collided) == {kept}


def _break_collision_record(release: Path, fault: str, rows: Any = None) -> None:
    manifest = _manifest(release)
    inputs = manifest["provenance"]["build_inputs"]
    entry = inputs["source_alid_collisions"]
    path = release / COLLIDED_FILENAME
    if fault == "orphan":
        del inputs["source_alid_collisions"]
    elif fault == "null":
        inputs["source_alid_collisions"] = None
    elif fault == "no count":
        del entry["n_rows"]
    elif fault == "false count":
        entry["n_rows"] = True
    elif fault == "wrong count":
        entry["n_rows"] += 1
    elif fault == "missing file":
        path.unlink()
    elif fault == "unreadable":
        path.write_text("this is not a NumPy array")
    elif fault == "unexpected known":
        np.save(release / KNOWN_FILENAME, np.array([], dtype="<u4"))
    elif fault == "missing known":
        entry.update(kept_unknown=True, n_known=0)
    else:
        assert rows is not None
        np.save(path, rows)
        entry["n_rows"] = len(rows)
    (release / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize(("fault", "rows"), [
    ("orphan", None),
    ("null", None),
    ("no count", None),
    ("false count", None),
    ("wrong count", None),
    ("missing file", None),
    ("unreadable", None),
    ("unexpected known", None),
    ("missing known", None),
    ("shape", np.array([[0]], dtype="<u4")),
    ("dtype", np.array([], dtype=">u4")),
    ("descending", np.array([1, 0], dtype="<u4")),
    ("duplicate", np.array([0, 0], dtype="<u4")),
    ("outside axis", np.array([2**32 - 1], dtype="<u4")),
])
def test_a_drop_plan_refuses_a_malformed_collision_record(
    splice_seed: Path, tmp_path: Path, fault: str, rows: Any,
) -> None:
    source = copied(splice_seed, tmp_path)
    _break_collision_record(source, fault, rows)
    detail = ".*strictly ascending order" if fault in {"descending", "duplicate"} else ""
    with pytest.raises(SpliceError, match=f"source_alid_collisions{detail}"):
        plan_splice(source, drop=["a"])


@pytest.mark.parametrize("side", ["source", "increment"])
def test_an_add_plan_refuses_duplicate_collision_rows(
    splice_seed: Path, splice_increment: Path, tmp_path: Path, side: str
) -> None:
    source, increment = splice_seed, splice_increment
    if side == "source":
        source = damaged = copied(source, tmp_path)
    else:
        increment = damaged = copied(increment, tmp_path)
    _break_collision_record(damaged, "duplicate", np.array([0, 0], dtype="<u4"))
    with pytest.raises(SpliceError, match="source_alid_collisions.*strictly ascending order"):
        plan_splice(source, add=increment, drop=["a"])


@pytest.mark.parametrize(("side", "fault"), [
    ("source", "orphan"),
    ("increment", "no count"),
    ("staged", "wrong count"),
])
def test_the_proof_refuses_malformed_collision_records_it_reads_from_disk(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path,
    side: str, fault: str,
) -> None:
    source, increment, staged = splice_seed, splice_increment, replaced["path"]
    plan = plan_splice(source, add=increment, drop=["a"])
    damaged = copied({"source": source, "increment": increment, "staged": staged}[side], tmp_path)
    if side == "source":
        plan = replace(plan, source=damaged)
    elif side == "increment":
        assert plan.add is not None
        plan = replace(plan, add=replace(plan.add, path=damaged))
    else:
        staged = damaged
    _break_collision_record(damaged, fault)
    manifest = _manifest(staged)
    with pytest.raises(SpliceError, match="source_alid_collisions"):
        prove_splice(plan, staged, ReleaseIdentity(manifest["store_id"], manifest["release_id"]))


def test_the_proof_detects_a_well_formed_release_missing_its_collision_record(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    staged = copied(replaced["path"], tmp_path)
    _break_collision_record(staged, "orphan")
    (staged / COLLIDED_FILENAME).unlink()
    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    manifest = _manifest(staged)
    manifest["format_version"] = "0.3.0"
    (staged / "manifest.json").write_text(json.dumps(manifest))
    with answer_proof_stood_down(), pytest.raises(SpliceProofError,
                                                  match="source_alid_collisions"):
        prove_splice(plan, staged, ReleaseIdentity(manifest["store_id"], manifest["release_id"]))
