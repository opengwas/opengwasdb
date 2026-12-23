"""`splice-release --add` onto a legacy source: an attestation stands in for the pins it never
recorded, and what it could not tell apart is kept so (ADR 0112, #522).
"""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from clump_stores import panel_rows
from splice_increments import (
    I_ONLY,
    NAMED,
    increment_rows,
)
from splice_increments import analysis_answer as _answer
from splice_releases import SUBSET, answer_proof_stood_down, copied, subset_list
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid import splice
from opengwasdb.layouts.hybrid.increment import PINNED
from tests.splice_add_cases import (
    ADDED,
    EUR,
    _edited_one,
    _format_stamps,
    _make_legacy,
    _manifest,
    _planted_collisions,
    _record,
    _record_alids,
    _renamed,
    _source_names,
)

# ── exact-table merge (#522 fix 8) ───────────────────────────────────────────


@pytest.fixture(scope="module")
def legacy(
    splice_seed: Path, splice_increment: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """A SOURCE built before #522 recorded its pins (the seed, its `build_inputs` removed),
    `a` replaced from the Increment under the registry's attestation, through publication
    and `validate` (#522 fix round 2, 1). The Increment records a dispute reaching one of
    its variants, which the published release must keep (fix round 3, 2)."""
    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    root = tmp_path_factory.mktemp("legacy")
    recorded = _manifest(splice_seed)["provenance"]["build_inputs"]
    source = copied(splice_seed, root)
    _make_legacy(source)
    attested = {key: recorded[key] for key in PINNED} | {
        "source_assembly": "hg38", "attested_by": "the owner", "evidence": ["records/build.json"],
    }
    disputed = panel_rows()[25].alid

    def dispute(manifest: dict[str, Any]) -> None:
        manifest["provenance"]["build_inputs"]["rsid_disputes"] = {
            "n_keys": 1, "alids": [disputed]}

    increment = _edited_one(splice_increment, root / "i", "manifest.json", dispute)
    destination = root / "spliced.opengwasdb"
    with answer_proof_stood_down():  # proven again in full by a test below
        run = splice_release(source, destination, add=increment, drop=["a"],
                             source_record=attested, ld_stores=EUR,
                             indexed_subsets={SUBSET: SubsetInput(
                                 subset_list(splice_seed.parent), "skip")})
    return {"source": source, "path": destination, "record": attested, "report": run.report,
            "subset_list": subset_list(splice_seed.parent), "increment": increment,
            "disputed": disputed}


def test_an_attested_legacy_add_publishes_and_records_the_attestation_as_such(
    legacy: dict[str, Any]
) -> None:
    """The kept Analyses' assembly is the attestation's, recorded as attested, never as
    SOURCE's own build record; the added are the Increment's; the lineage holds the
    attested facts."""
    assert legacy["report"]["validate"]["ok"] is True
    provenance = _manifest(legacy["path"])["provenance"]
    records = {r["analysis_id"]: r for r in provenance["build_inputs"]["source_assembly"]}
    assert all(records[aid] == {"analysis_id": aid, "source_assembly": "hg38", "attested": True}
               for aid in ["b", "c", "d", "e"])
    assert all("attested" not in records[aid] for aid in ADDED)
    assert provenance["lineage"][-1]["source_record"] == legacy["record"]
    # SOURCE recorded no disputes: the Increment's are kept, their key count unknown, and
    # the kept rows' disputes are recorded as unknown.
    assert provenance["build_inputs"]["rsid_disputes"] == {
        "n_keys": None, "alids": [legacy["disputed"]], "kept_unknown": True}


def test_a_legacy_sources_blank_stays_blank_against_an_increment_name(
    legacy: dict[str, Any]
) -> None:
    """A SOURCE that records no disputes (built before #522) cannot say whether its blank
    was a withheld dispute or a variant no source named, so its blank stays blank against
    the Increment's name, listed, never filled (§7)."""
    from opengwasdb.store import open_store

    blank = list(NAMED)[1]
    with closing(open_store(legacy["path"]).variant_axis(aliases=False)) as axis:
        names = {record.alid: record.rsid for record in axis.records()}
    assert names[blank] is None
    assert legacy["report"]["names"]["kept_blank"] == [{"alid": blank, "increment": NAMED[blank]}]


def test_an_attested_legacy_add_is_proven_again_over_its_attestation(
    legacy: dict[str, Any]
) -> None:
    """`--prove-only`'s owner re-proves the genuine legacy splice, planning its pins with
    the same attestation."""
    from opengwasdb.layouts.hybrid.splice import SpliceRequest, prove_staged

    run = prove_staged(legacy["source"], legacy["path"], SpliceRequest(
        drop=["a"], add=legacy["increment"], source_record=legacy["record"], ld_stores=EUR,
        indexed_subsets=_legacy_subsets(legacy)))
    assert run.report["validate"]["ok"] is True


def test_a_legacy_030_add_uses_031_only_for_the_shared_collision_record(
    legacy: dict[str, Any], caplog: pytest.LogCaptureFixture,
) -> None:
    source, increment, result = (legacy[k] for k in ("source", "increment", "path"))
    assert _format_stamps(source) == ("0.3.0", "0.3.0")
    assert _format_stamps(increment) == ("0.3.1", "0.3.0")
    assert _format_stamps(result) == ("0.3.1", "0.3.0")
    info = CliRunner().invoke(app, ["info", str(result), "--format", "json"])
    assert info.exit_code == 0, info.output
    assert json.loads(info.stdout)["format_version"] == "0.3.1"
    with caplog.at_level("WARNING", logger="ogquery.format"):
        mine, theirs = _answer(result, "b"), _answer(source, "b")
        assert theirs, "the kept Analysis must have associations"
        assert mine.keys() == theirs.keys()
        for alid, cells in theirs.items():
            np.testing.assert_array_equal(list(mine[alid].values()), list(cells.values()))
    assert any("0.3.1" in entry.message and "not visible here" in entry.message
               for entry in caplog.records)


@pytest.fixture(scope="module")
def chained(splice_seed: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """I1 spliced into a legacy SOURCE, and I2 built for the result (#522 fix round 8, 1).
    SOURCE's blank (`blank`) may be a dispute its build withheld, and the row SOURCE and I1
    name two ways (`twice`) is withheld by the first merge: a union of B, I1 and I2 never
    takes I2's name at either (it withholds the first, and keeps B's first-come name at
    the second, against which a blank is difference 6 and I2's name is wrong). I1 also
    leaves a known blank and records two collisions, one at an I1-only ALID that a
    drop of `f` prunes."""
    from splice_increments import build_increment

    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    root = tmp_path_factory.mktemp("chained")
    blank, twice = list(NAMED)[1], panel_rows()[12].alid
    known_blank, pruned = (r.alid for r in I_ONLY)
    collision = panel_rows()[-2].alid
    recorded = _manifest(splice_seed)["provenance"]["build_inputs"]
    source = _renamed(splice_seed, root / "b", {twice: "rs800000001"})
    _make_legacy(source)
    attested = {key: recorded[key] for key in PINNED} | {
        "rsid_conflict_policy": "drop", "source_assembly": "hg38",
        "attested_by": "the owner", "evidence": ["records/build.json"]}
    subsets = {SUBSET: SubsetInput(subset_list(splice_seed.parent), "skip")}
    names, chain = {blank: "rs900000002", twice: "rs800000002"}, source
    rows = increment_rows()
    i1 = build_increment(
        root / "i1", source, {"f": rows["f"], "g": [r for r in rows["g"] if r.alid != pruned]},
        ancestry={"f": "EUR", "g": "EUR"},
        names={("f", alid): name for alid, name in names.items()},
        on_rsid_conflict="drop", source_record=attested)
    i1 = _planted_collisions(i1, root / "recorded-i1", {collision, pruned}, blank=known_blank)
    chain = root / "s1.opengwasdb"
    with answer_proof_stood_down():
        splice_release(source, chain, add=i1, ld_stores=EUR,
                       indexed_subsets=subsets, source_record=attested)
    i2 = build_increment(
        root / "i2", chain, {"m": rows["f"]}, ancestry={"m": "EUR"},
        names={("m", alid): name for alid, name in names.items()},
        on_rsid_conflict="drop", source_record=attested)
    def splice(destination: Path) -> Any:
        with answer_proof_stood_down():
            return splice_release(chain, destination, add=i2, ld_stores=EUR,
                                  indexed_subsets=subsets, source_record=attested)

    def drop(destination: Path, ids: list[str]) -> Any:
        with answer_proof_stood_down():
            return splice_release(chain, destination, drop=ids, ld_stores=EUR,
                                  indexed_subsets=subsets)

    return {"s1": chain, "i1": i1, "i2": i2, "blank": blank, "twice": twice,
            "known_blank": known_blank, "collision": collision, "pruned": pruned,
            "splice": splice, "drop": drop}


def test_a_chained_splice_keeps_what_a_legacy_source_could_not_tell_apart(
    chained: dict[str, Any], tmp_path: Path
) -> None:
    """The first splice's record says its kept rows' disputes are unknown and lists the
    row it withheld; the second keeps both blank against I2's names, and its record keeps
    the first's variants and its flag (#522 fix round 9, 2). Each of them keeps the
    shared 0.3.1 root stamp over a 0.3.0 Dense Component."""
    from opengwasdb.store import open_store

    disputes = _manifest(chained["s1"])["provenance"]["build_inputs"]["rsid_disputes"]
    assert disputes == {"n_keys": None, "alids": [chained["twice"]], "kept_unknown": True}
    _check_chained_collision_inputs(chained)
    spliced = tmp_path / "s2.opengwasdb"
    chained["splice"](spliced)
    for release in (chained["s1"], chained["i2"], spliced):
        assert _format_stamps(release) == ("0.3.1", "0.3.0")
    with closing(open_store(spliced).variant_axis(aliases=False)) as axis:
        held = {record.alid: record.rsid for record in axis.records()}
    assert (held[chained["blank"]], held[chained["twice"]]) == (None, None)
    assert _manifest(spliced)["provenance"]["build_inputs"]["rsid_disputes"] == disputes
    source_names = _source_names(spliced)
    assert source_names[chained["known_blank"]] == chained["known_blank"]
    assert source_names[chained["collision"]] is None
    assert source_names[chained["pruned"]] is None


def _check_chained_collision_inputs(chained: dict[str, Any]) -> None:
    """The first add carried I1's nonempty record, and I2 offers a name at each blank."""
    i1, i2, source = (chained[key] for key in ("i1", "i2", "s1"))
    blank, collision, pruned = (chained[key] for key in ("known_blank", "collision", "pruned"))
    i1_record, source_record = _record(i1), _record(source)
    assert _record_alids(i1, i1_record.collided) == {collision, pruned}
    assert _record_alids(source, source_record.collided) == {collision, pruned}
    assert source_record.known is not None
    assert _record_alids(source, source_record.known) == {blank, pruned}
    assert _source_names(source)[blank] is None
    offered = _source_names(i2)
    assert [offered[alid] for alid in (blank, collision, pruned)] == [blank, collision, pruned]
    # This is an off-panel association, so it records an observation for f.
    assert blank in _answer(source, "f")


def test_a_drop_keeps_a_records_unknown_kept_rows(
    chained: dict[str, Any], tmp_path: Path
) -> None:
    """A drop changes no name, so the record it writes says what SOURCE's said: its
    variants, and that its kept rows' disputes are unknown; only the key count is
    unknown too (#522 fix round 9, 3)."""
    run = chained["drop"](tmp_path / "dropped.opengwasdb", ["e", "f"])
    assert _manifest(run.destination)["provenance"]["build_inputs"]["rsid_disputes"] == {
        "n_keys": None, "alids": [chained["twice"]], "kept_unknown": True}
    assert chained["pruned"] in run.report["variants_removed"]
    record = _record(run.destination)
    assert record.known is not None
    assert _record_alids(run.destination, record.known) == {chained["known_blank"]}
    assert _record_alids(run.destination, record.collided) == {chained["collision"]}
    before = _record(chained["s1"])
    assert _record_alids(chained["s1"], before.known[:1]) == {chained["known_blank"]}
    assert before.known[0] != record.known[0], "the kept known row must move"


def test_a_merge_that_reads_an_incomplete_record_as_complete_fails_the_proof(
    chained: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The proof reads each dispute record itself, never through the merge's reader: a
    merge that ignores `kept_unknown` fills both rows with I2's names, and the proof
    refuses them."""
    from opengwasdb.layouts.hybrid.splice import SpliceProofError

    def complete(source: Any) -> frozenset[str]:
        return frozenset(source.manifest.provenance["build_inputs"]["rsid_disputes"]["alids"])

    monkeypatch.setattr(splice, "source_disputes", complete)
    with pytest.raises(SpliceProofError) as refused:
        chained["splice"](tmp_path / "s2.opengwasdb")
    named = {d.split()[1] for d in refused.value.differences if d.startswith("names: ")}
    assert named == {chained["blank"]}, refused.value.differences


def test_a_spliced_dispute_record_lists_every_withheld_row() -> None:
    """SOURCE's variants, the Increment's, and each row whose name the merge withheld (an
    rsID change to none), and no other change; `kept_unknown` where SOURCE recorded none
    or says its own kept rows are unknown, whose listed variants are kept all the same
    (#522 fix rounds 8 and 9)."""
    from opengwasdb.layouts.hybrid.splice_add import SourceDisputes, spliced_disputes

    changes = [{"alid": "21:1:A:G", "field": "rsid", "after": None},
               {"alid": "21:2:A:G", "field": "rsid", "after": "rs1"},
               {"alid": "21:3:A:G", "field": "source_alid", "after": None}]
    listed = frozenset({"21:9:A:G"})
    assert spliced_disputes(SourceDisputes(listed, False), frozenset({"21:8:A:G"}),
                            changes) == {
        "n_keys": None, "alids": ["21:1:A:G", "21:8:A:G", "21:9:A:G"], "kept_unknown": False}
    assert spliced_disputes(SourceDisputes(frozenset(), True), frozenset(), changes) == {
        "n_keys": None, "alids": ["21:1:A:G"], "kept_unknown": True}
    assert spliced_disputes(SourceDisputes(listed, True), frozenset(), changes) == {
        "n_keys": None, "alids": ["21:1:A:G", "21:9:A:G"], "kept_unknown": True}


@pytest.mark.parametrize("value", ["yes", None, 1])
def test_a_kept_unknown_that_is_not_true_or_false_is_refused(
    splice_seed: Path, tmp_path: Path, value: Any
) -> None:
    """Read any other way it would decide which blanks a splice fills by guesswork."""
    from opengwasdb.layouts.hybrid.splice_add import AddRefused, source_disputes
    from opengwasdb.store import open_store

    def unknown(manifest: dict[str, Any]) -> None:
        manifest["provenance"]["build_inputs"]["rsid_disputes"]["kept_unknown"] = value

    source = _edited_one(splice_seed, tmp_path, "manifest.json", unknown)
    with pytest.raises(AddRefused, match="kept_unknown is"):
        source_disputes(open_store(source))


def _legacy_subsets(legacy: dict[str, Any]) -> dict[str, Any]:
    from opengwasdb.layouts.hybrid.splice import SubsetInput

    return {SUBSET: SubsetInput(Path(legacy["subset_list"]), "skip")}


def test_prove_only_hands_an_adds_attestation_to_the_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI forwards `--source-record` with `--add --prove-only` (#522 fix 9): checked
    at the call, with the proof itself stubbed; the proof is the test above's."""
    from opengwasdb.layouts.hybrid import splice as splice_module

    seen: dict[str, Any] = {}

    def recorded(source: Any, destination: Any, request: Any, **_: Any) -> Any:
        seen["record"] = request.source_record
        return splice_module.SpliceRun(Path(destination), {"validate": {"ok": True}})

    monkeypatch.setattr(splice_module, "prove_staged", recorded)
    record = tmp_path / "source-record.json"
    record.write_text(json.dumps({"attested_by": "the owner", "source_assembly": "hg38"}))
    result = CliRunner().invoke(app, [
        "splice-release", str(tmp_path / "src"), str(tmp_path / "dst"), "--add",
        str(tmp_path / "inc"), "--source-record", str(record), "--prove-only",
    ])
    assert result.exit_code == 0, result.output
    assert seen["record"] == {"attested_by": "the owner", "source_assembly": "hg38"}


def test_an_added_analysis_with_no_eaf_has_no_budget_verdict() -> None:
    """The exception share is against ADR 0037's own budget (`encoding.EAF_EXCEPTION_BUDGET`);
    with no eaf cell there is no share, and no verdict either way (#522 fix 10)."""
    from types import SimpleNamespace

    from opengwasdb.encoding import EAF_EXCEPTION_BUDGET
    from opengwasdb.layouts.hybrid.splice_add import ExceptionShare

    share = ExceptionShare(np.array([0, 100]), np.array([0, 3]))
    plan = SimpleNamespace(added_ids=("x", "y"), added_se=None, add=SimpleNamespace(
        table=SimpleNamespace(rows=({"analysis_id": "x"}, {"analysis_id": "y"}))))
    report = splice._added_report(plan, share)
    assert report["budget"] == EAF_EXCEPTION_BUDGET
    assert report["analyses"]["x"]["over_budget"] is None
    assert report["analyses"]["y"]["over_budget"] is (0.03 > EAF_EXCEPTION_BUDGET)


# ── the collision record ─────────────────────────────────────────────────────


def test_a_legacy_source_reports_its_collisions_inferred(legacy: dict[str, Any]) -> None:
    """A SOURCE built before the collision record (here, no build_inputs at all) is merged
    by inference from observation, and the report says so. The spliced record keeps the
    Increment's collisions and decides the rows only it brought, leaving SOURCE's kept
    rows unknown, so a later splice infers only for those (#522 fix round 11)."""
    assert legacy["report"]["names"]["collisions"] == "inferred"
    record = _record(legacy["path"])
    assert record.collided.tolist() == [] and record.known is not None
    assert _record_alids(legacy["path"], record.known) == set(legacy["report"]["variants_added"])
    assert len(record.known) > 0
