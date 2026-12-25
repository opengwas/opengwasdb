"""`splice-release --add`: what an Increment must hold before its Analyses enter a release,
refused by name before anything is staged, and the steps around the splice (ADR 0112 §1,
§3, §11, #522, #597).

The release is `splice_releases`' seed; the Increment is `splice_increments`' (`f`, `g`, and
a new `a`), built with `build-hybrid --increment-of` and completed against the seed's own
LD panel. Each refusal test copies the Increment or the seed with one recorded fact
changed, so it reaches exactly the refusal it names. Expected values are read from the seed
or the Increment through the query surface, or are literals; none comes from splice's code.

The splice those refusals guard is `test_splice_add_spliced`'s, its proofs
`test_splice_add_proof`'s, a legacy source's `test_splice_add_legacy`'s, and the collision
record's `test_splice_add_collisions`' and `test_splice_add_collision_placement`'s.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from clump_stores import LD_STORE, panel_rows
from splice_increments import (
    FLIPPED,
    build_increment_observed,
    increment_rows,
)
from splice_releases import SUBSET, copied, subset_list
from typer.testing import CliRunner

from opengwasdb.build.eaf_orientation import EafOrientationError
from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid import splice, splice_add, splice_proof
from opengwasdb.layouts.hybrid.increment import PINNED, PinError
from opengwasdb.layouts.hybrid.splice import (
    SpliceError,
    plan_splice,
)
from opengwasdb.model.analyses import write_analyses
from opengwasdb.store.collisions import COLLIDED_FILENAME, COLLISION_FILENAMES
from opengwasdb.store_reader.analyses import read_analyses
from tests.splice_add_cases import (
    ADDED,
    DECLARED_INFO,
    DECLARED_MAF,
    DENSE,
    EUR,
    SOURCE_INFO,
    SOURCE_MAF,
    _edited,
    _edited_one,
    _manifest,
    _orientation,
    _rewrite,
    _subsets,
)

# ── the refusals before anything is staged (§1, §3, §11) ─────────────────────


def test_a_0_4_0_increment_into_a_0_3_release_is_refused_by_name(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """§11: the two sign their statistics for different alleles, a silent sign error. The
    gate comes first: this Increment would also fail every later check."""
    def at_0_4_0(manifest: dict[str, Any]) -> None:
        manifest["format_version"] = "0.4.0"

    increment = _edited(splice_increment, tmp_path, at_0_4_0)
    with pytest.raises(SpliceError, match=r"format_version 0\.4\.0.*0\.3\.0.*§11"):
        plan_splice(splice_seed, add=increment, drop=["a"])


def test_an_increment_completion_with_no_panel_identity_is_refused_by_name(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """Consequences: never `ld_panel_id`, matching ALIDs or panel EAF in its place."""
    def unrecorded(manifest: dict[str, Any]) -> None:
        del manifest["provenance"]["completion"]["ld_panel_digest"]

    increment = _edited(splice_increment, tmp_path, unrecorded)
    with pytest.raises(SpliceError, match=r"records no ld_panel_digest"):
        plan_splice(splice_seed, add=increment, drop=["a"])


@pytest.mark.parametrize("mode", [["--plan"], []], ids=["plan", "write"])
def test_a_destination_inside_the_increment_is_refused_before_anything_is_made(
    splice_seed: Path, splice_increment: Path, tmp_path: Path, mode: list[str]
) -> None:
    """§1: a splice never writes inside its inputs. DEST under a missing directory of the
    Increment is refused, by --plan and by the write, before any parent is made."""
    increment = copied(splice_increment, tmp_path)
    destination = increment / "missing" / "spliced.opengwasdb"
    result = CliRunner().invoke(app, [
        "splice-release", str(splice_seed), str(destination), "--drop", "a",
        "--add", str(increment), "--ld-store", f"EUR={LD_STORE}",
        *_subsets(splice_seed.parent), *mode,
    ])
    assert result.exit_code == 1, result.output
    assert "lies inside the Increment" in result.output
    assert not (increment / "missing").exists()


def test_an_added_id_already_held_and_not_dropped_is_refused(
    splice_seed: Path, splice_increment: Path
) -> None:
    with pytest.raises(SpliceError, match=r"already holds 'a'.*--drop"):
        plan_splice(splice_seed, add=splice_increment)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("build_rules", {"admission": "admission/15"}),
        ("reference_panel_sha256", "0" * 64),
        ("variant_reference_sha256", "0" * 64),
        ("rsid_conflict_policy", "drop"),
    ],
)
def test_an_increment_not_pinned_to_the_release_is_refused_by_name(
    splice_seed: Path, splice_increment: Path, tmp_path: Path, key: str, value: Any
) -> None:
    """§3, amended 29 Nov: the build's inputs, by digest, its rsID policy, and the rule
    sets that decide what it admits (#410, #325, #510, #257) are SOURCE's, or it is not
    one build's."""
    assert key in PINNED

    def other(manifest: dict[str, Any]) -> None:
        if "build_inputs" in manifest["provenance"]:
            manifest["provenance"]["build_inputs"][key] = value

    increment = _edited(splice_increment, tmp_path, other)
    with pytest.raises(SpliceError, match=rf"not an Increment of .*{key}: the Increment's"):
        plan_splice(splice_seed, add=increment, drop=["a"])


@pytest.mark.parametrize("key", [*PINNED, "rsid_disputes", "source_assembly",
                                 "source_alid_collisions"])
def test_an_increment_that_omits_a_pin_is_refused_by_name(
    splice_seed: Path, splice_increment: Path, tmp_path: Path, key: str
) -> None:
    """An absent pin is not a recorded null (SOURCE's `reference_panel_sha256` is null
    here), absent dispute evidence is not "no disputes", absent assembly records are not
    an empty list (#522 fix 2), and an absent collision record is not "none collided"
    (fix round 10): each is refused by name before anything is written."""
    def omit(manifest: dict[str, Any]) -> None:
        del manifest["provenance"]["build_inputs"][key]
        if key == "source_alid_collisions":
            manifest["format_version"] = "0.3.0"

    increment = _edited_one(splice_increment, tmp_path, "manifest.json", omit)
    if key == "source_alid_collisions":
        (increment / COLLIDED_FILENAME).unlink()
    with pytest.raises(SpliceError, match=rf"build_inputs records no {key}"):
        plan_splice(splice_seed, add=increment, drop=["a"])


@pytest.mark.parametrize("change", ["missing", "twice"])
def test_an_increment_needs_one_assembly_record_per_analysis(
    splice_seed: Path, splice_increment: Path, tmp_path: Path, change: str
) -> None:
    def records(manifest: dict[str, Any]) -> None:
        held = manifest["provenance"]["build_inputs"]["source_assembly"]
        held[:] = held[1:] if change == "missing" else [*held, held[0]]

    increment = _edited_one(splice_increment, tmp_path, "manifest.json", records)
    with pytest.raises(SpliceError, match=r"one source_assembly record per Analysis"):
        plan_splice(splice_seed, add=increment, drop=["a"])


def test_an_increment_whose_dense_panel_digest_differs_is_refused(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """Every pinned digest is compared, the Dense Component's as well as the root's."""
    def other(manifest: dict[str, Any]) -> None:
        manifest["provenance"]["completion"]["ld_panel_digest"] = "f" * 64

    increment = _edited_one(splice_increment, tmp_path, "dense/manifest.json", other)
    with pytest.raises(SpliceError, match=r"dense ld_panel_digest"):
        plan_splice(splice_seed, add=increment, drop=["a"])


def test_an_increment_build_refuses_its_pins_before_overwrite_discards_anything(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong pin is refused before `--overwrite` deletes the checkpoint it would
    replace (#522 fix 2)."""
    checkpoint = _crashed_increment(splice_seed, tmp_path / "i", monkeypatch)
    (checkpoint / "first-run.marker").write_text("the checkpoint --overwrite would replace\n")
    with pytest.raises(PinError, match=r"rsid_conflict_policy"):
        build_increment_observed(tmp_path / "i", splice_seed, {"f": increment_rows()["f"]},
                                 on_rsid_conflict="drop", overwrite=True, checkpoint=True)
    assert (checkpoint / "first-run.marker").exists()


def test_an_added_row_of_another_assembly_is_refused(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """§8a's mixed-assembly case: a union build drops a key declared under two assemblies,
    and a splice cannot find such keys afterwards."""
    def hg19(manifest: dict[str, Any]) -> None:
        if "build_inputs" in manifest["provenance"]:
            manifest["provenance"]["build_inputs"]["source_assembly"][0]["source_assembly"] = "hg19"

    increment = _edited(splice_increment, tmp_path, hg19)
    with pytest.raises(SpliceError, match=r"the Increment's 'f' is hg19, not the Store's GRCh38"):
        plan_splice(splice_seed, add=increment, drop=["a"])


def test_an_increment_built_for_another_release_is_refused(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """D1 verified it against another release's baselines."""
    def elsewhere(manifest: dict[str, Any]) -> None:
        if "increment_of" in manifest["provenance"]:
            manifest["provenance"]["increment_of"]["release_id"] = "another"

    increment = _edited(splice_increment, tmp_path, elsewhere)
    with pytest.raises(SpliceError, match=r"increment_of: the Increment was built for release"):
        plan_splice(splice_seed, add=increment, drop=["a"])


def test_an_increment_switching_the_ancestry_fallback_is_refused(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """§8a: an I whose rows carry no Assigned Ancestry into a release whose rows do. Its
    completion imputed every added Analysis, where a union build would impute none."""
    increment = copied(splice_increment, tmp_path)
    table = read_analyses(increment / "analyses.tsv")
    for row in table.rows:
        row["assigned_ancestry"] = ""
    write_analyses(increment / "analyses.tsv", table)
    with pytest.raises(SpliceError, match=r"switches the ancestry filter's fallback"):
        plan_splice(splice_seed, add=increment, drop=["a"])


def test_a_source_that_recorded_no_pins_needs_an_attestation(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """§3: where SOURCE recorded none, the only anchor is the registry's attestation. It
    stands for what SOURCE did not record, is refused where it contradicts what SOURCE
    did, and the lineage records exactly the attested facts used (§9)."""
    recorded = _manifest(splice_seed)["provenance"]["build_inputs"]

    def unrecorded(manifest: dict[str, Any]) -> None:
        manifest["provenance"].pop("build_inputs", None)
        manifest["format_version"] = "0.3.0"

    source = _edited(splice_seed, tmp_path, unrecorded)
    for name in COLLISION_FILENAMES:
        (source / name).unlink(missing_ok=True)
    with pytest.raises(SpliceError, match=r"SOURCE records no variant_reference_sha256.*attests"):
        plan_splice(source, add=splice_increment, drop=["a"])
    attested = {key: recorded[key] for key in PINNED} | {
        "source_assembly": "hg38", "attested_by": "the owner", "evidence": ["records/build.json"],
    }
    plan = plan_splice(source, add=splice_increment, drop=["a"], source_record=attested)
    assert plan.add is not None
    assert plan.add.pins.lineage_record() == attested
    with pytest.raises(SpliceError, match=r"attests ld_panel_digest .* and SOURCE records"):
        plan_splice(source, add=splice_increment, drop=["a"],
                    source_record=attested | {"ld_panel_digest": "0" * 64})


# ── the Increment's build (§3, §12.1) ─────────────────────────────────────────


def test_an_increment_records_its_release_and_its_pins(
    splice_seed: Path, splice_increment: Path
) -> None:
    """`--increment-of`: the release it was built for, the pins equal to SOURCE's, `z` and
    `se` coded as SOURCE codes them and `eaf` exact, and each Analysis verified against
    SOURCE's EAF Baselines (D1)."""
    source, increment = _manifest(splice_seed), _manifest(splice_increment)
    assert increment["provenance"]["increment_of"] == {
        "store_id": source["store_id"], "release_id": source["release_id"],
    }
    for key in PINNED:
        assert increment["provenance"]["build_inputs"][key] == source["provenance"][
            "build_inputs"][key], key
    assert increment["encoding"]["z"] == source["encoding"]["z"]
    assert increment["encoding"]["se"] == source["encoding"]["se"]
    assert increment["encoding"]["eaf"] == {"kind": "float32"}
    orientation = increment["provenance"]["eaf_orientation"]
    assert orientation["reference_id"] == f"release:{source['release_id']}"
    assert {row["analysis_id"]: row["outcome"] for row in orientation["analyses"]} == {
        aid: "passed" for aid in ADDED
    }


def test_an_increment_build_refuses_a_pin_it_does_not_share(
    splice_seed: Path, tmp_path: Path
) -> None:
    """Refused before a source is read: SOURCE was built under `refuse`."""
    with pytest.raises(PinError, match=r"rsid_conflict_policy: the Increment's 'drop'"):
        build_increment_observed(tmp_path, splice_seed, {"f": increment_rows()["f"]},
                                 on_rsid_conflict="drop")


def test_d1_an_added_analysis_reported_against_the_other_allele_is_refused(
    splice_seed: Path, tmp_path: Path
) -> None:
    """D1: an added Analysis whose EAF is anti-correlated with the release's EAF Baselines
    is refused at its build, the verdict §3 gives under any reference."""
    with pytest.raises(EafOrientationError, match=r"anti-correlated.*release:splice-rel"):
        build_increment_observed(tmp_path, splice_seed, {FLIPPED: panel_rows()})


def test_d1_an_added_analysis_too_small_to_verify_is_refused(
    splice_seed: Path, tmp_path: Path
) -> None:
    """Under `allow_unverified: false`, SOURCE's setting, an UNVERIFIED added Analysis is
    refused at its build (§3): 100 rows overlap fewer than the 500 the check needs."""
    with pytest.raises(EafOrientationError, match=r"could not be verified"):
        build_increment_observed(tmp_path, splice_seed, {"u": panel_rows()[:100]})


# ── a checkpointed Increment build pins a release, not a path (#522 fix 1) ────


def _crash_after_the_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    from opengwasdb.layouts.hybrid import build as hybrid_build

    def _explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated crash in the joint SE fit")

    monkeypatch.setattr(hybrid_build, "_fit_joint_se", _explode)


def _crashed_increment(
    source: Path, root: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A checkpointed Increment build of `f` for `source`, failed after its fold and
    orientation: the checkpoint directory it left."""
    from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for

    _crash_after_the_fold(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated crash"):
        build_increment_observed(root, source, {"f": increment_rows()["f"]}, checkpoint=True)
    monkeypatch.undo()
    checkpoint = checkpoint_dir_for(root / "observed.opengwasdb")
    assert (checkpoint / "fold.done").exists() and (checkpoint / "orientation.done").exists()
    return checkpoint


def test_a_resumed_increment_build_names_the_release_its_evidence_was_taken_against(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opengwasdb.layouts.hybrid.build import resume_hybrid_build

    source = copied(splice_seed, tmp_path)
    checkpoint = _crashed_increment(source, tmp_path / "i", monkeypatch)
    resume_hybrid_build(checkpoint)
    assert _manifest(tmp_path / "i" / "observed.opengwasdb")["provenance"]["increment_of"][
        "release_id"] == _manifest(splice_seed)["release_id"]


def test_a_resumed_increment_build_refuses_another_release_at_its_sources_path(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D1's evidence and the plan were taken against the release at that path when the
    build began; a newer release there now, its pins all the same, is not that release."""
    from opengwasdb.layouts.hybrid.build import resume_hybrid_build

    source = copied(splice_seed, tmp_path)
    checkpoint = _crashed_increment(source, tmp_path / "i", monkeypatch)

    def newer(manifest: dict[str, Any]) -> None:
        manifest["release_id"] = "splice-rel-2"

    for name in ("manifest.json", "dense/manifest.json"):
        manifest = _manifest(source, name)
        newer(manifest)
        (source / name).write_text(json.dumps(manifest))
    with pytest.raises(PinError, match=r"taken against release 'splice-rel'.*now holds "
                                       r"release 'splice-rel-2'"):
        resume_hybrid_build(checkpoint)


# ── provenance keeps both sides (#522 fix 3) ─────────────────────────────────


def _splice(source: Path, increment: Path, destination: Path, drop: list[str]) -> Path:
    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    splice_release(source, destination, add=increment, drop=drop, ld_stores=EUR,
                   indexed_subsets={SUBSET: SubsetInput(subset_list(source.parent), "skip")})
    return destination


#: The manifests the direct joins below stand for: a 0.4.0 Dense Component, whose crossover
#: record counts `n_below_floor` too, and a 0.3.1 root.
SCORED_DENSE = splice_add.ProvenanceManifest("dense/manifest.json", "0.4.0")

UNSCORED_ROOT = splice_add.ProvenanceManifest("manifest.json", "0.3.1")


#: Each filter's record of an Analysis whose release wrote no block: no policy declared,
#: no threshold, every count unknown (#522), every field its build writes.
REBUILT = {
    "maf": {"analysis_id": "b", "maf_state": "unavailable", "maf_threshold": None,
            "associations_below_threshold": None, "associations_missing": None},
    "info_score": {"analysis_id": "b", "info_score_state": "legacy_absent",
                   "info_score_threshold": None, "associations_observed": None,
                   "associations_retained": None, "associations_below_threshold": None,
                   "associations_missing": None, "associations_malformed": None,
                   "associations_nonfinite": None, "associations_out_of_range": None,
                   "associations_usable": None},
}


@pytest.mark.parametrize("block", list(REBUILT))
def test_increment_only_maf_evidence_is_rebuilt_for_the_kept(block: str) -> None:
    """Each kept Analysis's record, where SOURCE declared no MAF or INFO policy, is
    rebuilt from what the absent block means (`unavailable`, `legacy_absent`, no
    threshold), its counts unknown, never 0, as the whole record its build writes; the
    Increment's own records stay as they are."""
    from opengwasdb.layouts.hybrid.splice_add import Membership, appended_provenance

    declared = {"maf": DECLARED_MAF, "info_score": DECLARED_INFO}[block][:1]
    out = appended_provenance({}, {block: {"analyses": declared}}, Membership(("b",), ("f",)),
                              manifest=UNSCORED_ROOT)
    assert out[block]["analyses"] == [REBUILT[block], *declared]


@pytest.mark.parametrize("absent_on", ["SOURCE", "the Increment"])
def test_an_absent_crossover_record_is_one_of_zeros(absent_on: str) -> None:
    """A completion writes `crossover_overwritten` only where the fold overwrote a cell
    (`hybrid.complete._Overwritten.read`), so a side without it overwrote none: it is
    rebuilt as zeros under the other side's keys, `n_below_floor` included, and joined
    (#579). Any other indexed record one side lacks is still refused."""
    from opengwasdb.layouts.hybrid.splice_add import (
        AddRefused,
        Membership,
        appended_provenance,
    )

    held = {"n_imputed": [1], "n_missing": [2], "n_below_floor": [1]}
    ids = (Membership(("a", "b"), ("f",)) if absent_on == "SOURCE"
           else Membership(("a",), ("f", "g")))
    record = {"completion": {"crossover_overwritten": held}}
    kept, increment = ({}, record) if absent_on == "SOURCE" else (record, {})
    out = appended_provenance(kept, increment, ids, manifest=SCORED_DENSE)["completion"][
        "crossover_overwritten"]
    if absent_on == "SOURCE":
        assert out == {"n_imputed": [0, 0, 1], "n_missing": [0, 0, 2], "n_below_floor": [0, 0, 1]}
    else:
        assert out == {"n_imputed": [1, 0, 0], "n_missing": [2, 0, 0], "n_below_floor": [1, 0, 0]}
    counts = [0] * len(ids.added)
    left_out = {"completion": {"se_out_of_range": {"imputed": counts, "observed": counts}}}
    with pytest.raises(AddRefused, match="se_out_of_range: SOURCE and the Increment do not"):
        appended_provenance({}, left_out, ids, manifest=SCORED_DENSE)


@pytest.mark.parametrize("held", [
    None,
    {"n_imputed": [1], "n_missing": None, "n_below_floor": [1]},
    {"n_imputed": [1], "n_missing": [2, 3], "n_below_floor": [1]},
    {"n_imputed": [1], "n_missing": ["2"], "n_below_floor": [1]},
    {"n_imputed": [1], "n_missing": [-2], "n_below_floor": [1]},
    [1, 2, 1],
], ids=["null", "null-list", "too-long", "text", "negative", "not-a-mapping"])
@pytest.mark.parametrize("on", ["SOURCE", "the Increment"])
def test_a_crossover_record_held_but_malformed_is_refused(held: Any, on: str) -> None:
    """Only an absent `crossover_overwritten` key means zeros (#579, fix round 1): a record
    held as null, or one whose counts are not a non-negative integer per Analysis, is a lost
    or damaged record, not "nothing overwritten", and the add is refused by name."""
    from opengwasdb.layouts.hybrid.splice_add import (
        AddRefused,
        Membership,
        appended_provenance,
    )

    good = {"n_imputed": [1], "n_missing": [2], "n_below_floor": [1]}
    ids = Membership(("a",), ("f",))
    damaged = {"completion": {"crossover_overwritten": held}}
    intact = {"completion": {"crossover_overwritten": good}}
    absent: dict[str, Any] = {"completion": {}}
    for other in (intact, absent):
        kept, increment = (damaged, other) if on == "SOURCE" else (other, damaged)
        with pytest.raises(AddRefused, match="crossover_overwritten"):
            appended_provenance(json.loads(json.dumps(kept)), increment, ids,
                                manifest=SCORED_DENSE)


# ── provenance a splice cannot carry, refused before anything is staged (#597) ──


#: The writer's outcome for each seed Analysis (`AnalysisRepair`): `b` and `d` flagged, `e`
#: excluded, so it has no line; the counters each outcome sets, and no others.
REPAIRED = (("a", "raw_constant", {"rows_read": 41}),
            ("b", "flagged", {"rows_read": 50, "rows_routed": 47, "rows_matched": 45,
                              "rows_unmatched": 2}),
            ("c", "no_n_column", {}),
            ("d", "flagged", {"rows_read": 30, "rows_routed": 30, "rows_matched": 30}),
            ("e", "excluded", {}))


def _repair_record() -> dict[str, Any]:
    """SOURCE's `provenance.sample_size_repair` as `repair-sample-sizes` writes it."""
    from opengwasdb.store.sample_size_repair import AnalysisRepair, RepairInputs, _repair_record

    outcomes = [AnalysisRepair(aid, i, outcome, **counts)
                for i, (aid, outcome, counts) in enumerate(REPAIRED)]
    record = _repair_record(outcomes, RepairInputs(Path("m.tsv"), Path("g.2bit"), Path("d")),
                            "2026-12-13T00:00:00+00:00")
    assert record["flagged"] == ["b", "d"], "fixture: two flagged, one excluded"
    assert [line["analysis_id"] for line in record["analyses"]] == ["a", "b", "c", "d"]
    return record

ROOT = "manifest.json"


@pytest.fixture(scope="module")
def editable(
    splice_seed: Path, splice_increment: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    """Private copies of the seed and the Increment, whose manifests a case edits and
    restores (`_edited_in_place`); each plans as it is, so a case's refusal is its edit's.
    The records the cases change one field of are there to change."""
    root = tmp_path_factory.mktemp("editable")
    copies = {"SOURCE": copied(splice_seed, root / "source"),
              "the Increment": copied(splice_increment, root / "increment")}
    for release in copies.values():
        completion = _manifest(release, DENSE)["provenance"]["completion"]
        assert {"se_out_of_range", "crossover_overwritten"} <= set(completion), "fixture"
        assert _manifest(release, DENSE)["format_version"].startswith("0.3"), "unscored"
    plan_splice(copies["SOURCE"], drop=["a"])
    plan_splice(copies["SOURCE"], add=copies["the Increment"], drop=["a"])
    return copies


@contextmanager
def _edited_in_place(release: Path, name: str, edit: Callable[[dict[str, Any]], None]
                     ) -> Iterator[None]:
    path = release / name
    held = path.read_bytes()
    _rewrite(path, edit)
    try:
        yield
    finally:
        path.write_bytes(held)


Change = Callable[[dict[str, Any]], Any]


def _in(change: Change) -> Callable[[dict[str, Any]], None]:
    """An edit applying ``change`` to a manifest's `provenance`."""
    def edit(manifest: dict[str, Any]) -> None:
        change(manifest["provenance"])
    return edit


def _repair(change: Change) -> Callable[[dict[str, Any]], None]:
    """An edit giving a manifest the writer's repair record, then ``change`` to it alone."""
    def edit(manifest: dict[str, Any]) -> None:
        record = _repair_record()
        change(record)
        manifest["provenance"]["sample_size_repair"] = record
    return edit


def _completion(p: dict[str, Any]) -> dict[str, Any]:
    completion: dict[str, Any] = p["completion"]
    return completion


#: Each case: the input and manifest changed, one field of a valid record changed, the
#: refusal it meets, and whether the splice replaces `a` (an add) or only drops it. Every
#: one is planned, the drop-only plan where SOURCE's is enough.
UNCARRIED: dict[str, tuple[str, str, Callable[[dict[str, Any]], None], str, bool]] = {
    # The one that began the class (#522): an add cannot append an unknown keyed list.
    "unknown keyed": ("the Increment", ROOT, _in(lambda p: p.update(mystery={"analyses": [
        {"analysis_id": "f", "x": 1}]})), r"mystery/analyses holds per-Analysis records", True),
    # Indexed records, by their writers (LeftOut, the crossover's counts).
    "short counts": ("SOURCE", DENSE, _in(lambda p: _completion(p)["crossover_overwritten"]
                     .update(n_imputed=[6])), r"crossover_overwritten is .* each of its 5 ",
                     False),
    "short added counts": ("the Increment", DENSE, _in(lambda p: _completion(p)[
        "se_out_of_range"].update(observed=[0])), r"se_out_of_range does not hold one integer"
        r" per Analysis for each of its 3 ", True),
    "count part missing": ("SOURCE", ROOT, _in(lambda p: _completion(p)["se_out_of_range"]
                           .pop("imputed")), r"not the observed and imputed counts", False),
    # A 0.3 crossover counts no skips: a drop has no other side to disagree with.
    "count part added": ("SOURCE", DENSE, _in(lambda p: _completion(p)[
        "crossover_overwritten"].update(n_below_floor=[0] * 5)),
        r"not \['n_imputed', 'n_missing'\]", False),
    "counts null": ("SOURCE", DENSE, _in(lambda p: _completion(p).update(
        crossover_overwritten=None)), r"crossover_overwritten is None", False),
    "counts on the root": ("SOURCE", ROOT, _in(lambda p: _completion(p).update(
        crossover_overwritten={"n_imputed": [0] * 5, "n_missing": [0] * 5})),
        r"crossover_overwritten is written on the Dense Component only", False),
    "counts one side lacks": ("the Increment", DENSE, _in(lambda p: _completion(p).pop(
        "se_out_of_range")), r"se_out_of_range: SOURCE and the Increment do not hold", True),
    "enclosing block not a mapping": ("the Increment", ROOT, _in(lambda p: p.update(maf=[])),
                                      r"provenance maf is \[\], not the block that holds", True),
    # Checked before any planning read uses the block, at either input (#597).
    "completion null": ("SOURCE", DENSE, _in(lambda p: p.update(completion=None)),
                        r"SOURCE's dense/manifest\.json: provenance completion is None, not the "
                        "block that holds", False),
    "added completion null": ("the Increment", DENSE, _in(lambda p: p.update(completion=None)),
                              r"the Increment's dense/manifest\.json: provenance completion is "
                              "None, not the block that holds", True),
    # Known keyed lists: a list of records, each a distinct Analysis of its own input.
    "unkeyed list at a known path": ("SOURCE", ROOT, _in(lambda p: p.update(sample_size={
        "excluded": ["a"]})), r"sample_size/excluded: items \[0\] are not records", False),
    "keyed path not a list": ("the Increment", ROOT, _in(lambda p: p.update(sample_size={
        "excluded": {}})), r"sample_size/excluded is \{\}, not a list", True),
    "keyed row of another input": ("the Increment", ROOT, _in(lambda p: p.update(maf={
        "analyses": [{**DECLARED_MAF[0], "analysis_id": "b"}]})),
        r"maf/analyses names \['b'\], none of the Increment's Analyses", True),
    # A filter's record, as its build writes it: whole, its counts counts (#597).
    "policy record short": ("the Increment", ROOT, _in(lambda p: p.update(info_score={
        "analyses": [{k: v for k, v in DECLARED_INFO[0].items() if k != "associations_usable"}
                     ]})), r"info_score/analyses: 'f' holds .*, not exactly", True),
    "policy count not a count": ("SOURCE", ROOT, _in(lambda p: p.update(maf={"analyses": [
        {**SOURCE_MAF[1], "associations_missing": -1}]})),
        r"maf/analyses: 'b': \['associations_missing'\] are neither null nor", False),
    "keyed id not text": ("SOURCE", ROOT, _in(lambda p: _orientation(p)[0].update(
        analysis_id=["a"])), r"eaf_orientation/analyses names \[\['a'\]\], which are not", False),
    "keyed id twice": ("SOURCE", ROOT, _in(lambda p: _orientation(p).append(
        dict(_orientation(p)[0]))), r"names \['a'\] more than once: one analyses record", False),
    "keyed list in a list": ("SOURCE", ROOT, _in(lambda p: p.update(extension=[{"analyses": [
        {"analysis_id": "a"}]}])), r"extension/\[0\]/analyses holds per-Analysis records "
        r"splice does not know how to carry for a drop", False),
    # Positional counts under `completion`, and indices, wherever they are.
    "positional counts": ("the Increment", DENSE, _in(lambda p: _completion(p).update(
        extra_counts=[2, 5, 7])), r"completion/extra_counts holds counts by position", True),
    "nested positional counts": ("SOURCE", DENSE, _in(lambda p: _completion(p).update(
        extensions=[{"extra_counts": [8, 11, 1, 1, 1]}])),
        r"completion/extensions/\[0\]/extra_counts holds counts by position", False),
    "nested index": ("SOURCE", ROOT, _in(lambda p: p.update(extension=[
        {"detail": {"analysis_index": 1, "count": 7}}])),
        r"SOURCE's manifest\.json: provenance extension/\[0\]/detail names an analysis_index",
        False),
    "explicit index": ("the Increment", ROOT, _in(lambda p: p.update(mystery=[
        {"analysis_index": 0}])), r"the Increment's manifest\.json: provenance mystery/\[0\] "
        "names", True),
    "index in a keyed row": ("SOURCE", ROOT, _in(lambda p: _orientation(p)[1].update(
        analysis_index=1)), r"eaf_orientation/analyses/\[1\] names an analysis_index", False),
    # The repair writer's record (`record_faults`), its lines sparse.
    "repair outcome": ("SOURCE", ROOT, _repair(lambda r: r["analyses"][0].update(
        outcome=None)), r"analyses\[0\]: 'a': outcome None is none of", False),
    "repair counter of another outcome": ("SOURCE", ROOT, _repair(lambda r: r["analyses"][
        2].update(rows_read=5)), r"'c': no_n_column sets \['rows_read'\]", False),
    "repair cells unreached": ("SOURCE", ROOT, _repair(lambda r: r["analyses"][1].update(
        cells_unreached=2)), r"'b': flagged sets \['cells_unreached'\]", False),
    "repair counter text": ("SOURCE", ROOT, _repair(lambda r: r["analyses"][1].update(
        rows_matched="45")), r"'b': flagged sets \['rows_matched'\]", False),
    "repair line key missing": ("SOURCE", ROOT, _repair(lambda r: r["analyses"][3].pop(
        "rows_unmatched")), r"analyses\[3\]: .* does not hold exactly", False),
    "repair flags disagree": ("SOURCE", ROOT, _repair(lambda r: r.update(flagged=["b"])),
                              r"flagged \['b'\] is not .* \['b', 'd'\]", False),
    "repair flag not text": ("SOURCE", ROOT, _repair(lambda r: r["flagged"].__setitem__(0, [])),
                             r"flagged is \[\[\], 'd'\], not a list of analysis_ids", False),
    # The producer's bound: matched and unmatched rows are each among those routed.
    "repair matches beyond routed": ("SOURCE", ROOT, _repair(lambda r: r["analyses"][1].update(
        rows_routed=0)), r"'b': 45 matched and 2 unmatched rows exceed the 0 routed", False),
    "repair id twice": ("SOURCE", ROOT, _repair(lambda r: r["analyses"].append(
        dict(r["analyses"][0]))), r"analyses names \['a'\] more than once", False),
    "repair id not held": ("SOURCE", ROOT, _repair(lambda r: r["analyses"][0].update(
        analysis_id="z")), r"analyses names \['z'\], none of SOURCE's Analyses", False),
    "repair without flagged": ("SOURCE", ROOT, _repair(lambda r: r.pop("flagged")),
                               r"sample_size_repair is .*not a record holding exactly", False),
    "repair command": ("SOURCE", ROOT, _repair(lambda r: r.update(command="opengwasdb x")),
                       r"sample_size_repair command is 'opengwasdb x'", False),
    "repair version": ("SOURCE", ROOT, _repair(lambda r: r.update(opengwasdb_version=None)),
                       r"sample_size_repair opengwasdb_version is None", False),
    "repair inputs": ("SOURCE", ROOT, _repair(lambda r: r["inputs"].pop("dbsnp")),
                      r"sample_size_repair inputs is .*not the RepairInputs", False),
    "repair on the Dense Component": ("SOURCE", DENSE, _repair(lambda r: None),
                                      r"sample_size_repair is written on the root", False),
    "added repair": ("the Increment", ROOT, _repair(lambda r: None),
                     r"an Increment is built with its N", True),
}


def _splice_case(editable: dict[str, Path], destination: Path, adds: bool,
                 *, defer_proof: bool = False) -> None:
    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    source = editable["SOURCE"]
    splice_release(source, destination, drop=["a"], ld_stores=EUR,
                   add=editable["the Increment"] if adds else None, defer_proof=defer_proof,
                   indexed_subsets={SUBSET: SubsetInput(subset_list(source.parent), "skip")})


@pytest.mark.parametrize("case", list(UNCARRIED))
def test_an_unknown_per_analysis_record_is_refused_by_name(
    editable: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """A per-Analysis provenance record a splice cannot carry, filtered, renumbered and
    appended, is refused by the plan, before anything is staged, naming the input, its
    manifest and the path (ADR 0112 §4, #597): never carried stale or short."""
    from opengwasdb.store.open import OpenGWASDBStore

    side, name, edit, refusal, adds = UNCARRIED[case]

    def staged(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("staging began")

    monkeypatch.setattr(OpenGWASDBStore, "staging", staged)
    with _edited_in_place(editable[side], name, edit), pytest.raises(SpliceError, match=refusal):
        _splice_case(editable, tmp_path / "out.opengwasdb", adds)
    assert not any(tmp_path.iterdir())


#: An input's root provenance the join cannot carry, by side: the Increment's orientation
#: evidence short, the whole list gone, which nothing says how to rebuild (ADR 0112 §4), or
#: only the row of `f`, which owes one (spec §9.1); SOURCE's INFO evidence with its kept
#: `b`'s policy one no build writes, `filtered` at no threshold, which read as declared
#: would keep a block for a policy nothing declared (#597).
SHORT_EVIDENCE = {
    "whole list": ("the Increment", lambda p: p["eaf_orientation"].pop("analyses"),
                   "eaf_orientation.analyses holds per-Analysis records in one release and "
                   "none in the Increment"),
    "one required row": ("the Increment", lambda p: p["eaf_orientation"].update(analyses=[
        r for r in p["eaf_orientation"]["analyses"] if r["analysis_id"] != "f"]),
        "eaf_orientation.analyses holds no record for ['f'] of the Increment"),
    "invalid retained policy": ("SOURCE", lambda p: p.update(info_score={"analyses": [
        {**r, "info_score_state": "filtered"} if r["analysis_id"] == "b" else r
        for r in SOURCE_INFO]}),
        "info_score/analyses: 'b': info_score_state 'filtered' with info_score_threshold "
        "None, which allows ['legacy_absent', 'unavailable']"),
}


@pytest.mark.parametrize("short", list(SHORT_EVIDENCE))
@pytest.mark.parametrize("mode", [["--plan"], []], ids=["plan", "write"])
def test_a_keyed_list_one_input_lacks_is_refused_by_the_plan_before_staging(
    editable: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    mode: list[str], short: str,
) -> None:
    """The join itself is planned (#597): an Increment without the orientation evidence
    a spliced Analysis owes, the whole list or one row of it, or a kept Analysis's filter
    policy that its build would not write, is refused by `--plan` and by the write before
    anything is staged, never found out after hours of surgery, or never, under
    `--defer-proof`. The same command, unedited, plans."""
    from opengwasdb.store.open import OpenGWASDBStore

    increment = editable["the Increment"]
    assert _orientation(_manifest(editable["SOURCE"])["provenance"]), "fixture: SOURCE holds"
    owes = {r["analysis_id"]: (r["eaf_scope"], r["eaf_orientation"])
            for r in read_analyses(increment / "analyses.tsv").rows}
    assert owes["f"] == ("association", "passed"), "fixture: f owes orientation evidence"

    def staged(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("staging began")

    monkeypatch.setattr(OpenGWASDBStore, "staging", staged)
    destination = tmp_path / "out" / "spliced.opengwasdb"
    command = ["splice-release", str(editable["SOURCE"]), str(destination), "--drop", "a",
               "--add", str(increment), "--ld-store", f"EUR={LD_STORE}",
               *_subsets(editable["SOURCE"].parent)]
    control = CliRunner().invoke(app, [*command, "--plan"])
    assert control.exit_code == 0, control.output
    side, edit, refusal = SHORT_EVIDENCE[short]
    with _edited_in_place(editable[side], ROOT, _in(edit)):
        result = CliRunner().invoke(app, [*command, *mode])
    assert result.exit_code == 1, result.output
    assert refusal in " ".join(result.stderr.split())
    assert not (tmp_path / "out").exists()


#: The fact `_amended` folds in, which no input holds until it does.
AMENDMENT = {"catalogue": {"amended": "after planning"}}


def _amended(release: Path) -> None:
    """A fact folded into ``release``'s root manifest by the supported in-place write."""
    from opengwasdb.store.open import open_store

    open_store(release).amend_provenance(AMENDMENT)


def _dense_amended(release: Path) -> None:
    """`_amended`, to ``release``'s Dense Component's manifest."""
    _amended(release / "dense")


def _clumps_reinstated(release: Path) -> None:
    """What the in-place Clumps writer does to ``release``'s manifests
    (`clumps.write_clumps`): each stops declaring the Clumps, then declares the same Clumps
    again. The bytes are as they were; the files are new (#597)."""
    from opengwasdb.clumps import MANIFEST_KEY
    from opengwasdb.store.open import open_store

    holders = [(open_store(release / "dense"), _manifest(release, DENSE)[MANIFEST_KEY]),
               (open_store(release), _manifest(release)[MANIFEST_KEY])]
    for holder, _ in holders:
        holder.set_manifest_entry(MANIFEST_KEY, None)
    for holder, entry in holders:
        holder.set_manifest_entry(MANIFEST_KEY, entry)


def _gone(name: str) -> Callable[[Path], None]:
    return lambda release: (release / name).unlink()


def _prove_case(editable: dict[str, Path], destination: Path, adds: bool) -> None:
    """`--prove-only` of `_splice_case`'s request (`prove_staged`)."""
    from opengwasdb.layouts.hybrid.splice import SpliceRequest, SubsetInput, prove_staged

    source = editable["SOURCE"]
    prove_staged(source, destination, SpliceRequest(
        drop=["a"], add=editable["the Increment"] if adds else None, ld_stores=EUR,
        indexed_subsets={SUBSET: SubsetInput(subset_list(source.parent), "skip")}))


def _judged(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every provenance the add's checks and the names' dispute records read while
    ``monkeypatch`` holds: the Increment's schema and its indexed records beside SOURCE's
    (`refuse_unsupported_provenance`, `_paired_indexed`), SOURCE's pins (`source_pins`),
    and each input's `rsid_disputes` as the merge and the joined record read them
    (`SourceDisputes.of`, `recorded_disputes`), given a release, its manifest's."""
    seen: list[Any] = []

    def judging(real: Callable[..., Any]) -> Callable[..., Any]:
        def judged(*args: Any, **kwargs: Any) -> Any:
            for arg in args:
                held = getattr(getattr(arg, "manifest", None), "provenance", arg)
                if isinstance(held, Mapping):
                    seen.append(held)
            return real(*args, **kwargs)
        return judged

    for name in ("refuse_unsupported_provenance", "_paired_indexed", "source_pins"):
        monkeypatch.setattr(splice_add, name, judging(getattr(splice_add, name)))
    for owner in (splice, splice_add):
        monkeypatch.setattr(owner, "recorded_disputes", judging(owner.recorded_disputes))
    real_of = splice_add.SourceDisputes.of
    monkeypatch.setattr(splice_add.SourceDisputes, "of",
                        classmethod(lambda _cls, source: judging(real_of)(source)))
    return seen


def _began(what: str) -> Callable[..., Any]:
    def began(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"{what} began")
    return began


#: How the splice refuses an input changed once it read it: the join, as it is written
#: (`_unchanged_since_planned`), and the manifests it first read, while it plans and before
#: it publishes (`_require_unchanged_inputs`).
JOINED = "provenance changed after the splice was planned"

READ = "changed after the splice first read it"

REPLACED = "was replaced, its bytes unchanged, after the splice first read it"

GONE = "is gone since the splice first read it"

#: A manifest changed after it was planned: malformed on each input, and well formed
#: (a record the join would carry, changed), which no schema check would refuse; then a
#: fact amended into either input's live manifest (`amend_provenance`) while the splice
#: plans, once SOURCE is fingerprinted, once the Increment is first read, its root manifest
#: and its Dense Component's, and once the post steps' inputs are verified, a drop's as the
#: reviewers' (#597), SOURCE's once fingerprinted for an add too and once an add's names
#: are planned, before the join reads its dispute record, and once the staged copy no
#: longer reads it, a deferred proof's splice and a proven one's; then SOURCE's manifests
#: replaced with their own bytes, as the Clumps writer leaves them, and one gone; last
#: SOURCE amended while `--prove-only` proves a deferred splice written before it.
#: Each case: the input, its manifest, the change, the step it follows (SOURCE's
#: fingerprint, `release_fingerprint`; the Increment's first refusals, `_refuse_increment`;
#: the Indexed Subsets' verification, `_pinned_subset_lists`; the names, `_union`; the
#: plan, `preflight`; SOURCE's copy, `copy_release`; the stamped manifests' post steps,
#: `_post_steps`), whether the splice adds, whether it defers its proof, and the refusal.
WRITTEN: dict[str, tuple[str, str, Callable[[Path], None], str, bool, bool, str]] = {
    "SOURCE amended once fingerprinted, deferred": ("SOURCE", ROOT, _amended,
                                                    "release_fingerprint", False, True, READ),
    "SOURCE amended once fingerprinted, adding": ("SOURCE", ROOT, _amended,
                                                  "release_fingerprint", True, True, READ),
    "Increment amended once first read": ("the Increment", ROOT, _amended, "_refuse_increment",
                                          True, True, READ),
    "Increment Dense amended once first read": ("the Increment", DENSE, _dense_amended,
                                                "_refuse_increment", True, True, READ),
    "SOURCE amended once its subsets were verified": ("SOURCE", ROOT, _amended,
                                                      "_pinned_subset_lists", False, True, READ),
    "SOURCE amended once its names were planned": ("SOURCE", ROOT, _amended, "_union", True,
                                                   True, READ),
    "SOURCE malformed": ("SOURCE", ROOT, lambda r: _rewrite(r / ROOT, UNCARRIED[
        "keyed id not text"][2]), "preflight", True, False, JOINED),
    "Increment malformed": ("the Increment", DENSE, lambda r: _rewrite(r / DENSE, UNCARRIED[
        "short added counts"][2]), "preflight", True, False, JOINED),
    "Increment well formed": ("the Increment", ROOT, lambda r: _rewrite(r / ROOT, _in(
        lambda p: _orientation(p)[0].update(n_overlap=1))), "preflight", True, False, JOINED),
    "SOURCE amended after the copy, deferred": ("SOURCE", ROOT, _amended, "copy_release",
                                                False, True, READ),
    "SOURCE amended after the copy, proven": ("SOURCE", ROOT, _amended, "copy_release", True,
                                              False, READ),
    "Increment amended after the stamp, deferred": ("the Increment", ROOT, _amended,
                                                    "_post_steps", True, True, READ),
    "SOURCE Clumps reinstated after the copy, deferred": ("SOURCE", ROOT, _clumps_reinstated,
                                                          "copy_release", False, True,
                                                          REPLACED),
    "SOURCE Dense manifest gone after the stamp, deferred": ("SOURCE", DENSE, _gone(DENSE),
                                                             "_post_steps", False, True, GONE),
    "SOURCE amended once its subsets were verified, proving only": (
        "SOURCE", ROOT, _amended, "_pinned_subset_lists", False, True, READ),
}

#: The steps of the public plan, `preflight`'s post-step inputs included: a change after
#: one is refused before anything is staged, and by `--plan`.
PLANNING = frozenset({"release_fingerprint", "_refuse_increment", "_pinned_subset_lists",
                      "_union"})

#: The step after which a change is found as the reader's checks open SOURCE again: refused
#: then, before the add's checks judge anything.
REOPENED = frozenset({"release_fingerprint"})

#: The step after which a change finds the splice copied, not yet stamped: refused as it
#: stamps the join, before the post steps rebuild anything or a proof begins.
COPIED = frozenset({"copy_release"})

#: The cases made while `--prove-only` proves a deferred splice written unchanged: refused
#: as soon as its post steps' inputs are checked, before the proof begins, writing nothing.
PROVING = frozenset({"SOURCE amended once its subsets were verified, proving only"})

#: The changes that leave every byte of the manifests as it was: the splice holds the
#: files, not only their bytes; each is a change it refuses mid-splice and one it does not
#: once made before the splice reads (the control).
SAME_BYTES = frozenset({"SOURCE Clumps reinstated after the copy, deferred"})


@contextmanager
def _restored(release: Path) -> Iterator[None]:
    """``release``'s manifests' bytes put back after the case, the files' themselves kept
    as they are until then."""
    held = {name: (release / name).read_bytes() for name in (ROOT, DENSE)}
    try:
        yield
    finally:
        for name, data in held.items():
            (release / name).write_bytes(data)


def _plan_refused(editable: dict[str, Path], tmp_path: Path, adds: bool, refusal: str) -> None:
    """`splice-release --plan`, refused with ``refusal``, writing nothing."""
    source = editable["SOURCE"]
    command = ["splice-release", str(source), str(tmp_path / "plan" / "out.opengwasdb"),
               "--drop", "a", "--ld-store", f"EUR={LD_STORE}", *_subsets(source.parent),
               *(["--add", str(editable["the Increment"])] if adds else []), "--plan"]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 1, result.output
    assert re.search(refusal, " ".join(result.stderr.split())), result.stderr
    assert not (tmp_path / "plan").exists()


@pytest.mark.parametrize("case", list(WRITTEN))
def test_the_writer_writes_only_the_join_it_planned(
    editable: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """The plan makes the join and the writer writes it (#597): a manifest changed after
    it was planned, on either input, is refused as it is written, and nothing is
    published: never joined again by a second reading, short or stale. A legacy release's
    inputs are held to the manifests the splice first read, each before its first planning
    read, SOURCE's before its fingerprint: a fact amended into one while it plans is
    refused before anything is staged and by `--plan`, the post steps' inputs' checks
    included, never written under the fingerprint of the release before it, and one
    amended once it was copied, at the last step before publishing, with its proof deferred
    or not, never published without it (spec §20.1). They are held to the files, not only
    their bytes: a manifest replaced with the same bytes, as the Clumps writer leaves one,
    or gone, is refused, while the same replacement made before the splice reads changes
    nothing. The add's checks judge the manifests the splice read, never one amended since;
    a change once SOURCE is copied is refused as the join is stamped, before the post steps
    rebuild anything or a proof begins; and `--prove-only` refuses one as soon as it has
    checked its post steps' inputs, before its proof begins."""
    from opengwasdb.store.open import OpenGWASDBStore

    side, name, change, hook, adds, deferred, refusal = WRITTEN[case]
    assert _manifest(editable["SOURCE"])["format_version"].startswith("0.3"), "fixture: legacy"
    if case in SAME_BYTES:
        before = {n: (editable[side] / n).read_bytes() for n in (ROOT, DENSE)}
        with _restored(editable[side]):
            change(editable[side])
            assert before == {n: (editable[side] / n).read_bytes() for n in (ROOT, DENSE)}, \
                "fixture: the change keeps every byte"
            control = tmp_path / "control" / "out.opengwasdb"
            control.parent.mkdir()
            _splice_case(editable, control, adds, defer_proof=deferred)
        assert control.is_dir(), "a change made before the splice reads is no change to it"
    real = getattr(splice, hook)
    amended = []

    def changed_after_planning(*args: Any, **kwargs: Any) -> Any:
        done = real(*args, **kwargs)
        change(editable[side])
        amended.append(hook)
        return done

    run = tmp_path / "run"
    run.mkdir()
    if case in PROVING:
        _splice_case(editable, run / "out.opengwasdb", adds, defer_proof=True)
        written = {n: (run / "out.opengwasdb" / n).read_bytes() for n in (ROOT, DENSE)}
    monkeypatch.setattr(splice, hook, changed_after_planning)
    monkeypatch.setattr(splice_proof, "prove_splice", _began("the proof"))
    if case in PROVING:
        with _restored(editable[side]), \
                pytest.raises(SpliceError, match=rf"{side}'s {name} {refusal}"):
            _prove_case(editable, run / "out.opengwasdb", adds)
        assert amended, "the change was made"
        assert written == {n: (run / "out.opengwasdb" / n).read_bytes() for n in (ROOT, DENSE)}
        return
    judged = _judged(monkeypatch)
    if hook in PLANNING:
        monkeypatch.setattr(OpenGWASDBStore, "staging", _began("staging"))
        with _restored(editable[side]):
            _plan_refused(editable, tmp_path, adds, rf"{side}'s {name} {refusal}")
    if hook in COPIED:
        monkeypatch.setattr(splice, "_post_steps", _began("the post steps"))
    with _restored(editable[side]), \
            pytest.raises(SpliceError, match=rf"{side}'s {name} {refusal}"):
        _splice_case(editable, run / "out.opengwasdb", adds, defer_proof=deferred)
    assert amended, "the change was made"
    assert not any(run.iterdir()), "nothing published, nothing left staged"
    assert not [p for p in judged if p.get("catalogue") == AMENDMENT["catalogue"]], \
        "the add's checks and its names judge the manifests the splice read, never one " \
        "amended since"
    if hook in REOPENED:
        assert judged == [], "refused before the add's checks judge anything"


def _drop_deferred(source: Path, destination: Path, drop: list[str]) -> None:
    from opengwasdb.layouts.hybrid.splice import SubsetInput, splice_release

    splice_release(source, destination, drop=drop, ld_stores=EUR, defer_proof=True,
                   indexed_subsets={SUBSET: SubsetInput(subset_list(source.parent), "skip")})


# ── exact-table merge (#522 fix 8) ───────────────────────────────────────────


def test_an_add_with_no_new_entries_keeps_the_kept_buffers() -> None:
    """The one-buffer re-key (ADR 0112 §13) stays one buffer when nothing is added."""
    from opengwasdb.layouts.hybrid.splice_add import merged_entries

    keys, values = np.array([1, 5, 9], np.int64), np.array([0.1, 0.5, 0.9], np.float32)
    out = merged_entries((keys, values), (np.empty(0, np.int64), np.empty(0, np.float32)))
    assert out[0] is keys and out[1] is values


@pytest.mark.parametrize("kind", ["streamed", "encoded v3", "encoded v2"])
@pytest.mark.parametrize("n", [0, 1, 5, 199_999, 200_000, 200_001, 450_000])
def test_a_table_written_run_by_run_is_the_bytes_written_whole(
    n: int, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The banded surgery's table writer (`StreamedTable`, #599) writes the bytes
    `write_exact_table` writes from the whole table, metadata and shard, at every size
    around the inner chunk (200,000) and with a chunk all fill value, from runs of any
    length, one of them empty. So does an Indexed Variant Subset's (`EncodedTable`, #599
    workers review), compressed, in a Zarr v3 shard or v2 chunks; Blosc on one thread,
    whose output is then the same from one run to the next."""
    import numcodecs.blosc

    from opengwasdb.encoding.codec import write_exact_table
    from opengwasdb.store import arrays as store_arrays
    from opengwasdb.store.streamed_table import EncodedTable, StreamedTable
    from opengwasdb.store_reader.encoding.codec import EafExceptionTable
    from opengwasdb.store_reader.layout import ArrayRole

    monkeypatch.setattr(numcodecs.blosc, "use_threads", False)
    fmt = 2 if kind == "encoded v2" else 3
    compressor = None if kind == "streamed" else store_arrays.compressor()
    keys = np.arange(n, dtype=np.int64) * 3 + 1
    values = np.linspace(0.01, 0.99, n, dtype=np.float32)
    values[200_000:400_000] = 0.0
    whole = store_arrays.open_group_for_write(tmp_path / "whole.zarr", "w", zarr_format=fmt)
    write_exact_table(EafExceptionTable(index=keys, value=values), whole,
                      compressor=compressor, role=ArrayRole.EXCEPTION_TABLE)
    streamed = store_arrays.open_group_for_write(tmp_path / "streamed.zarr", "w",
                                                 zarr_format=fmt)
    table: Any = (
        StreamedTable(tmp_path / "streamed.zarr", EafExceptionTable, ArrayRole.EXCEPTION_TABLE)
        if kind == "streamed" else
        EncodedTable(streamed, tmp_path / "streamed.zarr", EafExceptionTable,
                     ArrayRole.EXCEPTION_TABLE, n, compressor))
    cuts = sorted({0, n, *np.random.default_rng(n).integers(0, n + 1, size=6).tolist()})
    for lo, hi in zip([0, *cuts], [*cuts, n], strict=True):
        table.add(keys[lo:hi], values[lo:hi])
    if kind == "streamed":
        table.finish(streamed)
    else:
        table.finish()

    def files(root: Path) -> dict[str, bytes]:
        return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
                if p.is_file()}

    assert files(tmp_path / "streamed.zarr") == files(tmp_path / "whole.zarr")
    column = tmp_path / "whole.zarr" / "eaf_exception_index"
    assert (n > 0) == any(p.is_file() and not p.name.startswith((".z", "zarr.json"))
                          for p in column.rglob("*")), "a chunk is written where an entry is"


def test_a_table_written_run_by_run_refuses_a_run_out_of_order(tmp_path: Path) -> None:
    from opengwasdb.store.streamed_table import StreamedTable
    from opengwasdb.store_reader.encoding.codec import EafExceptionTable
    from opengwasdb.store_reader.layout import ArrayRole

    table = StreamedTable(tmp_path, EafExceptionTable, ArrayRole.EXCEPTION_TABLE)
    table.add(np.array([4, 9]), np.array([0.1, 0.2], np.float32))
    with pytest.raises(ValueError, match="do not ascend"):
        table.add(np.array([9, 12]), np.array([0.3, 0.4], np.float32))
    table.discard()
    assert not list(tmp_path.iterdir())


def test_new_entries_merge_into_the_kept_order() -> None:
    from opengwasdb.layouts.hybrid.splice_add import merged_entries

    kept = (np.array([1, 5, 9], np.int64), np.array([1, 5, 9], np.float32))
    added = (np.array([0, 6, 7, 12], np.int64), np.array([0, 6, 7, 12], np.float32))
    keys, values = merged_entries(kept, added)
    assert keys.tolist() == [0, 1, 5, 6, 7, 9, 12]
    assert values.tolist() == [0, 1, 5, 6, 7, 9, 12]


# ── resume refuses what it cannot verify (#522 fix round 2, item 2) ──────────


def test_a_resume_refuses_a_checkpoint_that_pins_no_release(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Increment checkpoint whose recorded identity is missing is refused, never
    resumed unverified."""
    from opengwasdb.layouts.hybrid.build import resume_hybrid_build
    from opengwasdb.layouts.hybrid.checkpoint import BUILD_PARAMS, read_json, write_json

    checkpoint = _crashed_increment(copied(splice_seed, tmp_path), tmp_path / "i", monkeypatch)
    params = read_json(checkpoint / BUILD_PARAMS)
    params["increment_of_identity"] = None
    write_json(checkpoint / BUILD_PARAMS, params)
    with pytest.raises(PinError, match=r"records no identity"):
        resume_hybrid_build(checkpoint)


def test_a_resume_refuses_the_same_release_id_with_other_content(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fingerprint is checked as well as the release_id."""
    from opengwasdb.layouts.hybrid.build import resume_hybrid_build

    source = copied(splice_seed, tmp_path)
    checkpoint = _crashed_increment(source, tmp_path / "i", monkeypatch)
    (source / "added-in-place.txt").write_text("an addition that keeps the release_id\n")
    with pytest.raises(PinError, match=r"now holds release 'splice-rel' \(fingerprint"):
        resume_hybrid_build(checkpoint)


def test_a_non_residual_source_is_refused_before_overwrite_discards_anything(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SOURCE whose eaf is not residual-coded keeps no baselines for D1: a build-time
    refusal, made before `--overwrite` discards the checkpoint it would replace."""
    source = copied(splice_seed, tmp_path)
    checkpoint = _crashed_increment(source, tmp_path / "i", monkeypatch)
    for name in ("manifest.json", "dense/manifest.json"):
        manifest = _manifest(source, name)
        manifest["encoding"]["eaf"] = {"kind": "float32", **(
            {"reference": True} if manifest["encoding"]["eaf"].get("reference") else {})}
        (source / name).write_text(json.dumps(manifest))
    (checkpoint / "first-run.marker").write_text("the checkpoint --overwrite would replace\n")
    with pytest.raises(PinError, match=r"keeps no EAF Baselines"):
        build_increment_observed(tmp_path / "i", source, {"f": increment_rows()["f"]},
                                 overwrite=True, checkpoint=True)
    assert (checkpoint / "first-run.marker").exists()


# ── no incomplete record passes (#522 fix round 2, item 3) ───────────────────


def test_a_source_with_a_partial_assembly_list_is_refused(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    def partial(manifest: dict[str, Any]) -> None:
        manifest["provenance"]["build_inputs"]["source_assembly"].pop()

    source = _edited_one(splice_seed, tmp_path, "manifest.json", partial)
    with pytest.raises(SpliceError, match=r"SOURCE's build_inputs holds 4 source_assembly "
                                          r"record\(s\) for 5 Analyses"):
        plan_splice(source, add=splice_increment, drop=["a"])


def test_increment_dispute_evidence_without_its_count_is_refused(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    def uncounted(manifest: dict[str, Any]) -> None:
        del manifest["provenance"]["build_inputs"]["rsid_disputes"]["n_keys"]

    increment = _edited_one(splice_increment, tmp_path, "manifest.json", uncounted)
    with pytest.raises(SpliceError, match=r"build_inputs records no rsid_disputes n_keys"):
        plan_splice(splice_seed, add=increment, drop=["a"])


def test_an_increment_naming_no_store_is_refused(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    def storeless(manifest: dict[str, Any]) -> None:
        del manifest["provenance"]["increment_of"]["store_id"]

    increment = _edited_one(splice_increment, tmp_path, "manifest.json", storeless)
    with pytest.raises(SpliceError, match=r"increment_of: the Increment was built for store None"):
        plan_splice(splice_seed, add=increment, drop=["a"])


def test_a_completion_setting_missing_on_both_sides_is_refused(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """Absent on both is not equal: nothing then says the two completions agreed."""
    def unset(manifest: dict[str, Any]) -> None:
        manifest["provenance"]["completion"].pop("pca_thresh", None)

    source = _edited_one(splice_seed, tmp_path / "s", "dense/manifest.json", unset)
    increment = _edited_one(splice_increment, tmp_path / "i", "dense/manifest.json", unset)
    with pytest.raises(SpliceError, match=r"completion\.pca_thresh: recorded by neither"):
        plan_splice(source, add=increment, drop=["a"])


def test_an_add_onto_an_empty_kept_table_keeps_the_added_buffers() -> None:
    """Either side empty: the other is the table, no copy (#522 fix round 2, 9)."""
    from opengwasdb.layouts.hybrid.splice_add import merged_entries

    added = (np.array([2, 4], np.int64), np.array([0.2, 0.4], np.float32))
    out = merged_entries((np.empty(0, np.int64), np.empty(0, np.float32)), added)
    assert out[0] is added[0] and out[1] is added[1]


def test_the_merge_fills_one_output_in_bounded_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kept entries are placed a bounded chunk at a time, never with a table-length mask:
    with the chunk at 2, a 7-entry kept side merges correctly."""
    from opengwasdb.layouts.hybrid import splice_add

    monkeypatch.setattr(splice_add, "_MERGE_CHUNK", 2)
    kept = (np.array([1, 3, 5, 7, 9, 11, 13], np.int64), np.arange(7, dtype=np.float32))
    added = (np.array([0, 6, 14], np.int64), np.array([-1, -2, -3], np.float32))
    keys, values = splice_add.merged_entries(kept, added)
    assert keys.tolist() == [0, 1, 3, 5, 6, 7, 9, 11, 13, 14]
    assert values.tolist() == [-1, 0, 1, 2, -2, 3, 4, 5, 6, -3]


def test_an_attestation_does_not_excuse_a_partial_assembly_list(
    splice_seed: Path, splice_increment: Path, tmp_path: Path
) -> None:
    """SOURCE's assembly records, attested ones included, must still be one per Analysis:
    a partial list is refused even with `--source-record` (#522 fix round 3, 3)."""
    recorded = _manifest(splice_seed)["provenance"]["build_inputs"]

    def partial(manifest: dict[str, Any]) -> None:
        records = manifest["provenance"]["build_inputs"]["source_assembly"]
        records[:] = [{**r, "attested": True} for r in records[:-1]]

    source = _edited_one(splice_seed, tmp_path, "manifest.json", partial)
    attested = {key: recorded[key] for key in PINNED} | {
        "source_assembly": "hg38", "attested_by": "the owner"}
    with pytest.raises(SpliceError, match=r"holds 4 source_assembly record\(s\) for 5"):
        plan_splice(source, add=splice_increment, drop=["a"], source_record=attested)


def test_the_merge_never_allocates_scratch_beyond_a_chunk(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """The merge's peak allocation, measured by `tracemalloc` (numpy reports its buffers to
    it), is its output pair and at most a few chunks' scratch: any table-length mask,
    position array or copy, of either side, by any numpy call, would pass the bound
    (#522 fix round 3, 7; fix round 4, 7)."""
    import tracemalloc

    from opengwasdb.layouts.hybrid import splice_add

    chunk, n = 1_000, 1_000_000
    monkeypatch.setattr(splice_add, "_MERGE_CHUNK", chunk)
    kept = (np.arange(0, 2 * n, 2, dtype=np.int64), np.arange(n, dtype=np.float32))
    added = (np.arange(1, 2 * n, 2, dtype=np.int64), -np.arange(n, dtype=np.float32))
    output = 2 * n * (8 + 4)
    scratch = 32 * chunk * 8  # 256 KB: a quarter of one side's smallest table-length array
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        keys, values = splice_add.merged_entries(kept, added)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak - before <= output + scratch, f"peak {peak - before:,} bytes"
    assert np.array_equal(keys, np.arange(2 * n))
    assert np.array_equal(values[::2], kept[1]) and np.array_equal(values[1::2], added[1])


def test_a_literal_dotted_key_is_an_unknown_record() -> None:
    """Provenance paths are tuples throughout: a key spelled `build_inputs.source_assembly`
    is not that path, and its records are refused as unknown, never passed and dropped
    (#522 fix round 3, 8)."""
    from opengwasdb.layouts.hybrid.splice_add import (
        AddRefused,
        Membership,
        appended_provenance,
    )

    dotted = {"build_inputs.source_assembly": [{"analysis_id": "f", "source_assembly": "hg38"}]}
    with pytest.raises(AddRefused, match=r"provenance build_inputs\.source_assembly holds"):
        appended_provenance({}, dotted, Membership(("b",), ("f",)), manifest=UNSCORED_ROOT)


# ── observation readers past their first band (#522 fix round 9, 4) ──────────

#: The Dense rows one band holds under the shrunk budget.
OBSERVATION_BAND = 7


@pytest.fixture(scope="module")
def unobserved_edges(splice_seed: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The seed with every Dense cell emptied at alternate band edges' rows (the last row
    of a band and the first of the next, every other band), so a row either side of an
    edge is unobserved and its neighbour observed."""
    import zarr

    from opengwasdb.store_reader.encoding.plan import Z_MISSING

    copy = copied(splice_seed, tmp_path_factory.mktemp("edges"))
    z = zarr.open_group(str(copy / "dense" / "data.zarr"), mode="r+")["z"]
    assert np.dtype(z.dtype).kind == "i", "the seed's z is fixed-point"
    for edge in range(OBSERVATION_BAND, int(z.shape[0]), 4 * OBSERVATION_BAND):
        z[edge - 1 : edge + 1] = Z_MISSING
    return copy


def _observed_oracle(release: Path) -> np.ndarray:
    """Whether the release observed each shared row, from whole planes read at once."""
    from opengwasdb.encoding.codec import StoreCodec
    from opengwasdb.store import open_store
    from opengwasdb.store_reader.hybrid import dense_to_shared_path
    from opengwasdb.store_reader.release import release_arrays

    grid = release_arrays(release / "dense")
    codec = StoreCodec(open_store(release / "dense").manifest.encoding)
    held = ~codec.missing_mask(np.asarray(grid["z"][:])) & (np.asarray(grid["imputed"][:]) == 0)
    want = np.diff(np.asarray(release_arrays(release)["ragged"]["by_variant"]["offsets"][:])) > 0
    want[np.load(dense_to_shared_path(release))] |= held.any(axis=1)
    return want


@pytest.mark.parametrize("reader", ["merge", "proof"])
@pytest.mark.parametrize("asked", ["every row", "band edges"])
def test_the_observation_readers_hold_past_their_first_band(
    unobserved_edges: Path, monkeypatch: pytest.MonkeyPatch, reader: str, asked: str
) -> None:
    """The merge's and the proof's readers (`observed_at`, `_observed`) against a
    whole-plane oracle, the decoded-band budget shrunk so each reads many bands: every
    row, and only the rows either side of each band edge."""
    from opengwasdb.encoding import banding
    from opengwasdb.store_reader.arrays import inner_chunk_of
    from opengwasdb.store_reader.hybrid import dense_to_shared_path
    from opengwasdb.store_reader.release import release_arrays

    want = _observed_oracle(unobserved_edges)
    shared = np.load(dense_to_shared_path(unobserved_edges))
    z = release_arrays(unobserved_edges / "dense")["z"]
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES",
                        banding.BYTES_PER_CELL * int(z.shape[1]) * OBSERVATION_BAND)
    assert banding.band_rows(int(z.shape[1]), inner_chunk_of(z)[0]) == OBSERVATION_BAND
    assert len(shared) > 20 * OBSERVATION_BAND
    edges = np.arange(OBSERVATION_BAND, len(shared), OBSERVATION_BAND)
    rows = (np.arange(len(want)) if asked == "every row"
            else shared[np.sort(np.concatenate([edges - 1, edges]))])
    assert want[rows].any() and not want[rows].all(), "the edges hold both answers"
    read = splice_add.observed_at if reader == "merge" else splice_proof._observed
    assert read(unobserved_edges, rows).tolist() == want[rows].tolist()
