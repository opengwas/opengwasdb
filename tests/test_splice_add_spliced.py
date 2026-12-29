"""`splice-release --add`: the splice an Increment's Analyses enter a release by (ADR 0112
§2, §4, §5, §7, §8b, #522).

The release is `splice_releases`' seed; the Increment is `splice_increments`' (`f`, `g`, and
a new `a`). One splice, run once through the command line for the module, replaces `a` and
adds `f` and `g`; `--prove-only` and the replace-everything splices run once each too.
Expected values are read from the seed or the Increment through the query surface, or are
literals; none comes from splice's code.
"""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from clump_stores import LD_STORE, panel_rows
from splice_increments import (
    I_ONLY,
    NAMED,
)
from splice_increments import analysis_answer as _answer
from splice_releases import SUBSET, copied, subset_list
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.splice import proof as splice_proof
from opengwasdb.splice.proof import prove_splice
from opengwasdb.splice.release import (
    SpliceProofError,
    plan_splice,
)
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.guard import ReleaseIdentity
from tests.splice_add_cases import (
    ADDED,
    DECLARED_INFO,
    DECLARED_MAF,
    DENSE,
    IDS,
    SOURCE_INFO,
    SOURCE_MAF,
    SPLICED,
    _edited,
    _edited_one,
    _manifest,
    _orientation,
    _renamed,
    _subsets,
)
from tests.splice_add_cases import replaced as replaced

# ── the splice (§2, §4, §5, §7, §8b) ─────────────────────────────────────────


def _replace_all_args(source: Path, destination: Path, increment: Path) -> list[str]:
    return [
        "splice-release", str(source), str(destination), "--drop", ",".join(IDS),
        "--add", str(increment), "--ld-store", f"EUR={LD_STORE}", *_subsets(source.parent),
    ]


@pytest.fixture(scope="module")
def declared_increment(splice_increment: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The Increment with MAF and INFO evidence declared for its Analyses (`DECLARED_MAF`,
    `DECLARED_INFO`)."""
    def declared(manifest: dict[str, Any]) -> None:
        manifest["provenance"].update(maf={"analyses": DECLARED_MAF},
                                      info_score={"analyses": DECLARED_INFO})

    return _edited_one(splice_increment, tmp_path_factory.mktemp("declared"), "manifest.json",
                       declared)


@pytest.fixture(scope="module")
def declared_seed(splice_seed: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The seed with `a`'s INFO and MAF policies declared (`SOURCE_INFO`, `SOURCE_MAF`)."""
    def declared(manifest: dict[str, Any]) -> None:
        manifest["provenance"].update(maf={"analyses": SOURCE_MAF},
                                      info_score={"analyses": SOURCE_INFO})

    return _edited_one(splice_seed, tmp_path_factory.mktemp("declared_seed") / "seed.opengwasdb",
                       "manifest.json", declared)


def _replaced_all(source: Path, increment: Path, destination: Path) -> Path:
    """Every Analysis of ``source`` dropped and ``increment``'s added, through the command
    line: planned with `--plan`, then written, proven and validated."""
    planned = CliRunner().invoke(app, [*_replace_all_args(source, destination, increment),
                                       "--plan"])
    assert planned.exit_code == 0, planned.output
    assert not destination.exists(), "--plan writes nothing"
    result = CliRunner().invoke(app, _replace_all_args(source, destination, increment))
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["proof"]["kept_analyses"] == 0
    assert report["proof"]["added_analyses"] == len(ADDED)
    return destination


@pytest.fixture(scope="module")
def replaced_all(
    splice_seed: Path, declared_increment: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Every SOURCE Analysis dropped and `declared_increment`'s added, once for the
    module."""
    return _replaced_all(splice_seed, declared_increment,
                         tmp_path_factory.mktemp("replace_all") / "spliced.opengwasdb")


@pytest.fixture(scope="module")
def replaced_all_declared(
    declared_seed: Path, splice_increment: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The other way round: every Analysis of `declared_seed`, the only ones declaring a
    policy, dropped, and the Increment's, which declare none, added."""
    return _replaced_all(declared_seed, splice_increment,
                         tmp_path_factory.mktemp("replace_declared") / "spliced.opengwasdb")


@pytest.mark.parametrize("damaged", ["missing", "different list digest"])
def test_prove_only_requires_the_rebuilt_subset_even_without_kept_analyses(
    splice_seed: Path, declared_increment: Path, replaced_all: Path, tmp_path: Path, damaged: str,
) -> None:
    destination = copied(replaced_all, tmp_path)
    subsets = zarr.open_group(str(destination / "dense/data.zarr/indexed_subsets"), mode="r+")
    assert int(subsets[SUBSET].attrs["resolved_count"]) > 0
    if damaged == "missing":
        del subsets[SUBSET]
    else:
        assert subsets[SUBSET].attrs["input_sha256"] != "0" * 64
        subsets[SUBSET].attrs["input_sha256"] = "0" * 64

    result = CliRunner().invoke(
        app, [*_replace_all_args(splice_seed, destination, declared_increment), "--prove-only"]
    )

    assert result.exit_code == 1, result.output
    assert "Indexed Variant Subset" in result.stderr and SUBSET in result.stderr
    if damaged == "different list digest":
        assert "input_sha256" in result.stderr


def test_prove_only_refuses_a_subset_rebuilt_from_different_alids(
    splice_seed: Path, declared_increment: Path, replaced_all: Path, tmp_path: Path,
) -> None:
    from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset

    destination = copied(replaced_all, tmp_path)
    group_path = destination / f"dense/data.zarr/indexed_subsets/{SUBSET}"
    subset = zarr.open_group(str(group_path), mode="r")
    original_index = np.asarray(subset["variant_index"][:])
    expected_digest = subset.attrs["input_sha256"]

    listing = tmp_path / "alternate.alid.txt"
    alids = subset_list(splice_seed.parent).read_text().splitlines()
    assert len(alids) > 1
    listing.write_text("\n".join(alids[1:]) + "\n")
    build_indexed_subset(
        destination, SUBSET, listing, reference_assembly="GRCh38",
        overwrite=True, overflow_only="skip",
        n_workers=1,
    )
    rebuilt = zarr.open_group(str(group_path), mode="r+")
    assert not np.array_equal(rebuilt["variant_index"][:], original_index)
    assert rebuilt.attrs["input_sha256"] != expected_digest
    rebuilt.attrs["input_sha256"] = expected_digest

    result = CliRunner().invoke(
        app, [*_replace_all_args(splice_seed, destination, declared_increment), "--prove-only"]
    )

    assert result.exit_code == 1, result.output
    assert f"Indexed Variant Subset {SUBSET}" in result.stderr
    assert "variant_index differs from the pinned ALIDs" in result.stderr


def test_prove_only_refuses_a_differently_identified_increment_with_the_same_answers(
    splice_seed: Path, declared_increment: Path, replaced_all: Path, tmp_path: Path,
) -> None:
    new_id = "same-answers-new-release"

    def restamp(manifest: dict[str, Any]) -> None:
        assert manifest["release_id"] != new_id
        manifest["release_id"] = new_id

    other = _edited(declared_increment, tmp_path, restamp)
    expected = _answer(declared_increment, "f")
    assert expected
    assert _answer(other, "f") == expected
    assert _manifest(replaced_all)["provenance"]["lineage"][-1]["increment_release_id"] == (
        _manifest(declared_increment)["release_id"]
    )

    result = CliRunner().invoke(
        app, [*_replace_all_args(splice_seed, replaced_all, other), "--prove-only"]
    )

    assert result.exit_code == 1, result.output
    assert "increment_release_id" in result.stderr
    assert "last lineage entry is not this request's" in result.stderr


def test_prove_only_refuses_lineage_that_differs_between_destination_manifests(
    splice_seed: Path, declared_increment: Path, replaced_all: Path, tmp_path: Path,
) -> None:
    destination = copied(replaced_all, tmp_path)
    dense_path = destination / "dense/manifest.json"
    dense = _manifest(destination, "dense/manifest.json")
    lineage = dense["provenance"]["lineage"]
    assert lineage == _manifest(destination)["provenance"]["lineage"]
    lineage[-1]["increment_release_id"] = "different-increment"
    dense_path.write_text(json.dumps(dense))

    result = CliRunner().invoke(
        app, [*_replace_all_args(splice_seed, destination, declared_increment), "--prove-only"]
    )

    assert result.exit_code == 1, result.output
    assert "manifest.json and dense/manifest.json disagree on provenance.lineage" in result.stderr


def _ids(release: Path) -> list[str]:
    rows = sorted(read_analyses(release / "analyses.tsv").rows,
                  key=lambda row: int(row["analysis_index"]))
    return [row["analysis_id"] for row in rows]


def test_added_analyses_follow_the_kept_in_the_increments_order(replaced: dict[str, Any]) -> None:
    assert _ids(replaced["path"]) == SPLICED
    report = replaced["report"]
    assert (report["added"], report["replaced"], report["dropped"]) == (ADDED, ["a"], ["a"])
    assert report["validate"]["ok"] is True


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


@pytest.mark.parametrize("analysis_id", ["f", "g", "a"])
def test_an_added_analysis_answers_as_the_increment_does(
    replaced: dict[str, Any], splice_increment: Path, splice_seed: Path, analysis_id: str
) -> None:
    """z, se and the status exactly, eaf within half the release's step in logit (§8b);
    the replaced `a` as the Increment's, never as SOURCE's."""
    half = 0.5 * _manifest(splice_seed)["encoding"]["eaf"]["residual_range"] / 127
    want, got = _answer(splice_increment, analysis_id), _answer(replaced["path"], analysis_id)
    assert set(got) == set(want) and len(want) > 400
    for alid, cell in want.items():
        assert {k: got[alid][k] for k in ("z", "se", "status")} == {
            k: cell[k] for k in ("z", "se", "status")}, alid
        assert abs(_logit(got[alid]["eaf"]) - _logit(cell["eaf"])) <= half + 1e-5, alid
    if analysis_id == "a":
        source = _answer(splice_seed, "a")
        assert all(source[alid]["z"] != got[alid]["z"] for alid in got if alid in source
                   and abs(source[alid]["z"]) > 0.01)


@pytest.mark.parametrize("analysis_id", ["b", "c", "d", "e"])
def test_a_kept_analysis_answers_exactly_as_the_source_did(
    replaced: dict[str, Any], splice_seed: Path, analysis_id: str
) -> None:
    assert _answer(replaced["path"], analysis_id) == _answer(splice_seed, analysis_id)


def test_new_variants_join_the_axis_in_its_order(
    replaced: dict[str, Any], splice_seed: Path
) -> None:
    """§2: the union axis. I's off-panel variants interleave with SOURCE's; the first
    sorts between two of E_ONLY's."""
    from opengwasdb.store import open_store
    from opengwasdb.variants.axis import sorted_alids

    report = replaced["report"]
    assert sorted(report["variants_added"]) == sorted(row.alid for row in I_ONLY)
    with closing(open_store(replaced["path"]).variant_axis(aliases=False)) as axis:
        spliced = [record.alid for record in axis.records()]
    with closing(open_store(splice_seed).variant_axis(aliases=False)) as axis:
        source = [record.alid for record in axis.records()]
    assert spliced == sorted_alids([*source, *(row.alid for row in I_ONLY)])
    assert report["n_variants_after"] == len(source) + len(I_ONLY)


def test_the_union_axis_maps_each_side_in_one_sort(
    splice_seed: Path, splice_increment: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """§2's union, a kept subset of SOURCE's rows and every Increment row, each mapped to
    its row of the `sorted_alids` order, as a by-string index maps it; built from one sort
    of the two sides together, its maps read off that sort's runs, never an index hashed and
    looked up a row at a time: OGS-00011's union took 760 s that way, 292 s of it lookups,
    318 s the sort, most of the splice's planning (#599 fix 2)."""
    from opengwasdb.layouts.hybrid import key_table
    from opengwasdb.splice import add as splice_add
    from opengwasdb.variants.axis import sorted_alids

    source, increment = (splice_add.held_alids(p).tolist() for p in (splice_seed, splice_increment))
    keep = np.arange(len(source)) % 3 != 1
    assert keep.sum() < len(source) and set(source) & set(increment), "a subset, overlapping"
    kept = [alid for alid, k in zip(source, keep, strict=True) if k]
    merged = sorted_alids([*kept, *increment])
    at = {alid: row for row, alid in enumerate(merged)}
    assert len(merged) > len(set(kept)) and len(merged) > len(set(increment))

    def unbuilt(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("an AlidIndex built for the union")

    monkeypatch.setattr(key_table, "AlidIndex", unbuilt)
    union = splice_add.union_axis(splice_seed, keep, splice_increment)
    assert union.n_after == len(merged)
    assert union.source_map.tolist() == [at[a] if k else -1
                                         for a, k in zip(source, keep, strict=True)]
    assert union.increment_map.tolist() == [at[a] for a in increment]
    assert union.added_alids == tuple(a for a in merged if a not in set(kept))
    # Two spellings of one variant are refused, never made two rows of the axis.
    sides = {splice_seed: np.array(["1:5:A:G", "1:9:A:G"], dtype=object),
             splice_increment: np.array(["chr1:5:A:G"], dtype=object)}
    monkeypatch.setattr(splice_add, "held_alids", sides.__getitem__)
    with pytest.raises(splice_add.AddRefused, match="'1:5:A:G' and 'chr1:5:A:G'"):
        splice_add.union_axis(splice_seed, np.ones(2, dtype=bool), splice_increment)


def test_names_at_the_merge(replaced: dict[str, Any]) -> None:
    """§7: a variant new to the release takes the Increment's name; a SOURCE blank no
    dispute of SOURCE's build reached takes the Increment's name too, as the union does,
    and is listed as a change; none is kept blank."""
    from opengwasdb.store import open_store

    new, blank = (alid for alid in NAMED)
    with closing(open_store(replaced["path"]).variant_axis(aliases=False)) as axis:
        names = {record.alid: record.rsid for record in axis.records()}
    assert names[new] == NAMED[new]
    assert names[blank] == NAMED[blank]
    assert replaced["report"]["names"]["kept_blank"] == []
    assert {"alid": blank, "field": "rsid", "before": None, "after": NAMED[blank],
            "increment": NAMED[blank], "reason": "only the Increment's sources named it"
            } in replaced["report"]["names"]["changed"]


def test_rho_carries_the_kept_pairs_and_records_the_overflow_only_added(
    replaced: dict[str, Any], splice_seed: Path
) -> None:
    """§4: kept pairs are SOURCE's bytes; `g`, observed only off the panel, is an
    Overflow-only Analysis."""
    import zarr

    from opengwasdb.layouts.dense.rho import packed_pair_index

    source = zarr.open_group(str(splice_seed / "dense" / "data.zarr" / "rho"), mode="r")
    spliced = zarr.open_group(str(replaced["path"] / "dense" / "data.zarr" / "rho"), mode="r")
    old = {aid: IDS.index(aid) for aid in ["b", "c", "d", "e"]}
    new = {aid: SPLICED.index(aid) for aid in SPLICED}
    for i, j in [("c", "b"), ("e", "d"), ("e", "b")]:
        want = np.asarray(source["rho"][:])[packed_pair_index(old[i], old[j])]
        got = np.asarray(spliced["rho"][:])[packed_pair_index(new[i], new[j])]
        assert want.tobytes() == got.tobytes()
    assert spliced["rho"].shape == (7 * 6 // 2,)
    assert new["g"] in spliced.attrs["overflow_only"]


def test_the_report_carries_each_added_verdict_and_exception_share(
    replaced: dict[str, Any], splice_increment: Path
) -> None:
    """§3, §5, §12.3: the EAF-orientation verdict each added Analysis got against the
    release's baselines, and its eaf exception share against ADR 0037's budget."""
    verdicts = {row["analysis_id"]: row["eaf_orientation"]
                for row in read_analyses(splice_increment / "analyses.tsv").rows}
    added = replaced["report"]["added_analyses"]
    assert added["budget"] == 0.02
    for aid in ADDED:
        assert added["analyses"][aid]["eaf_orientation"] == verdicts[aid] == "passed"
        assert added["analyses"][aid]["eaf_cells"] > 400
    # Every OUTLIER_EVERYth of f's EAFs is far from the release's baseline.
    assert added["analyses"]["f"]["eaf_exceptions"] > 0


def test_the_lineage_and_counts_record_the_increment(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path
) -> None:
    """§9: the entry names the Increment; the completion totals are the kept Analyses' and
    the Increment's (§13's delta: SOURCE's less the dropped columns', plus the
    Increment's)."""
    manifest = _manifest(replaced["path"])
    entry = manifest["provenance"]["lineage"][-1]
    assert entry["added"] == ADDED and entry["dropped"] == ["a"]
    assert entry["increment_release_id"] == _manifest(splice_increment)["release_id"]
    assert entry["source_record"] is None
    assert (entry["n_analyses_before"], entry["n_analyses_after"]) == (5, 7)
    dense = _manifest(replaced["path"], "dense/manifest.json")["provenance"]["completion"]
    source = _manifest(splice_seed, "dense/manifest.json")["provenance"]["completion"]
    added = _manifest(splice_increment, "dense/manifest.json")["provenance"]["completion"]
    # SOURCE's `a` holds no imputation-failed cell (test_splice_release.FAILED_HELD).
    assert dense["n_missing_imputation_failed"] == (
        source["n_missing_imputation_failed"] + added["n_missing_imputation_failed"])
    rows = read_analyses(replaced["path"] / "analyses.tsv").rows
    assert dense["n_imputed"] == sum(int(r["completion_n_imputed_total"]) for r in rows)
    orientation = manifest["provenance"]["eaf_orientation"]["analyses"]
    assert [row["analysis_id"] for row in orientation] == SPLICED


# ── provenance keeps both sides (#522 fix 3) ─────────────────────────────────


def test_added_orientation_evidence_carries_its_own_method_and_reference(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path
) -> None:
    """D1: an added Analysis was verified against the release's baselines, never by
    SOURCE's consensus; its record says so. The planned join keeps each retained
    Analysis's record exactly and the replacement's as the Increment wrote it (#597)."""
    written = _manifest(replaced["path"])["provenance"]["eaf_orientation"]["analyses"]
    records = {r["analysis_id"]: r for r in written}
    for aid in ADDED:
        assert (records[aid]["method"], records[aid]["reference_id"]) == (
            "reference_panel", f"release:{_manifest(splice_seed)['release_id']}")
    assert "method" not in records["b"]
    held = {r["analysis_id"]: r for r in _orientation(_manifest(splice_seed)["provenance"])}
    built = _manifest(splice_increment)["provenance"]["eaf_orientation"]
    added = {r["analysis_id"]: r for r in built["analyses"]}
    assert held["a"] != added["a"], "fixture: the replacement's record differs from SOURCE's"
    assert written == [*(held[aid] for aid in ("b", "c", "d", "e")), *(
        {**added[aid], "method": built["method"], "reference_id": built["reference_id"]}
        for aid in ADDED)]


@pytest.mark.parametrize("declared_by", ["the Increment", "SOURCE"])
def test_replacing_every_analysis_keeps_both_sides_evidence_and_validates(
    request: pytest.FixtureRequest, declared_by: str,
) -> None:
    """Every SOURCE Analysis dropped, the Increment's added, in one splice that passes full
    validation (the splice runs it): SOURCE's per-Analysis lists, emptied by the filter,
    still take the Increment's entries. A filter's block is the policies that survive
    (#597): the Increment's MAF and INFO evidence, which SOURCE never declared, survives
    with the added records, exactly; SOURCE's, all dropped, leaves no block where the
    Increment declares none, as a build declaring none writes none (spec §7a), never
    a block of reconstructed records with nothing declared."""
    by_increment = declared_by == "the Increment"
    source, increment = (("splice_seed", "declared_increment") if by_increment
                         else ("declared_seed", "splice_increment"))
    held = {side: _manifest(request.getfixturevalue(name))["provenance"]
            for side, name in (("SOURCE", source), ("the Increment", increment))}
    assert {name: name in held[declared_by] for name in ("maf", "info_score")} == {
        "maf": True, "info_score": True}, "fixture: one input declares both filters"
    assert not any(name in held[other] for name in ("maf", "info_score")
                   for other in held if other != declared_by), "fixture: the other none"
    replaced = request.getfixturevalue("replaced_all" if by_increment
                                       else "replaced_all_declared")
    provenance = _manifest(replaced)["provenance"]
    assert [r["analysis_id"] for r in provenance["eaf_orientation"]["analyses"]] == ADDED
    assert [r["analysis_id"] for r in provenance["build_inputs"]["source_assembly"]] == ADDED
    assert len(provenance["completion"]["se_out_of_range"]["imputed"]) == len(ADDED)
    if by_increment:
        assert provenance["maf"]["analyses"] == DECLARED_MAF
        assert provenance["info_score"]["analyses"] == DECLARED_INFO
    else:
        dense = _manifest(replaced, DENSE)["provenance"]
        assert not {"maf", "info_score"} & {*provenance, *dense}


@pytest.mark.parametrize("drop", ["a", "b"])
def test_a_drop_plans_a_filters_block_only_where_a_kept_policy_survives(
    declared_seed: Path, drop: str,
) -> None:
    """A drop's join keeps SOURCE's kept records exactly while one of them declares a
    policy, and omits the block where none does (#597, spec §7a): dropping `a`, the only
    Analysis declaring one, leaves no block, never one of `legacy_absent` records."""
    planned = plan_splice(declared_seed, drop=[drop]).provenance
    spliced = planned["manifest.json"].spliced
    if drop == "a":
        assert not {"maf", "info_score"} & set(spliced)
    else:
        assert spliced["info_score"]["analyses"] == [r for r in SOURCE_INFO
                                                     if r["analysis_id"] != "b"]
        assert spliced["maf"]["analyses"] == [r for r in SOURCE_MAF if r["analysis_id"] != "b"]


# ── §8b proves §7's names, and Rho under SOURCE's settings (#522 fix 5) ──────


@pytest.mark.parametrize("case", ["source blank left blank", "new name withheld",
                                  "unchanged named"])
def test_the_proof_holds_every_row_to_section_7s_names(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path,
    case: str,
) -> None:
    """A SOURCE blank the Increment names, no dispute of SOURCE's reaching it, takes the
    Increment's name; a variant only the Increment holds takes its name; a row neither
    names stays unnamed. Each written otherwise is refused, unchanged rows and
    Increment-only rows included."""
    new, blank = (alid for alid in NAMED)
    unnamed = panel_rows()[20].alid
    names = {"source blank left blank": {blank: None}, "new name withheld": {new: None},
             "unchanged named": {unnamed: "rs1"}}[case]
    copy = _renamed(replaced["path"], tmp_path, names)
    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    found = list(splice_proof._prove_names(plan, copy))
    alid = next(iter(names))
    assert len(found) == 1 and found[0].startswith(f"names: {alid}"), found
    assert list(splice_proof._prove_names(plan, replaced["path"])) == []


def test_added_rho_is_proven_under_sources_settings(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recomputed with the staged matrix's own settings, a wrong setting agrees with
    itself; the proof reads SOURCE's and refuses a staged one that differs."""
    import zarr

    copy = copied(replaced["path"], tmp_path)
    rho = zarr.open_group(str(copy / "dense" / "data.zarr" / "rho"), mode="r+")
    rho.attrs["window_bp"] = int(rho.attrs["window_bp"]) * 2
    plan = plan_splice(splice_seed, add=splice_increment, drop=["a"])
    monkeypatch.setattr(splice_proof, "_answer_proof", lambda *_args: ({}, []))
    manifest = _manifest(copy)
    with pytest.raises(SpliceProofError) as refused:
        prove_splice(plan, copy, ReleaseIdentity(manifest["store_id"], manifest["release_id"]))
    assert any(d.startswith("Rho settings: the spliced matrix's window_bp")
               for d in refused.value.differences), refused.value.differences


# ── no incomplete record passes (#522 fix round 2, item 3) ───────────────────


def test_the_proof_refuses_a_source_name_kept_where_the_increment_recorded_a_dispute(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """§7: SOURCE names a variant the Increment's build recorded a dispute reaching, and
    left blank: the spliced release withholds the name. One that keeps SOURCE's name is
    refused; ignoring the withholding list would pass it (#522 fix round 2, 6)."""
    alid = panel_rows()[25].alid

    def disputed(manifest: dict[str, Any]) -> None:
        manifest["provenance"]["build_inputs"]["rsid_disputes"] = {"n_keys": 1, "alids": [alid]}

    source = _renamed(splice_seed, tmp_path / "s", {alid: "rs555"})
    increment = _edited_one(splice_increment, tmp_path / "i", "manifest.json", disputed)
    plan = plan_splice(source, add=increment, drop=["a"])
    assert {c["alid"] for c in plan.name_changes if c["after"] is None} == {alid}
    kept = _renamed(replaced["path"], tmp_path / "kept", {alid: "rs555"})
    found = list(splice_proof._prove_names(plan, kept))
    assert len(found) == 1 and found[0].startswith(f"names: {alid}"), found
    assert list(splice_proof._prove_names(plan, replaced["path"])) == []
