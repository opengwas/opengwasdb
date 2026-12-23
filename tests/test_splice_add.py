"""`splice-release --add`: an Increment's Analyses enter a release (ADR 0112 §1-§5, §7, §8b,
§11, #522).

The release is `splice_releases`' seed; the Increment is `splice_increments`' (`f`, `g`, and
a new `a`), built with `build-hybrid --increment-of` and completed against the seed's own
LD panel. One splice, run once through the command line for the module, replaces `a` and
adds `f` and `g`. Each refusal test copies the Increment or the seed with one recorded fact
changed, so it reaches exactly the refusal it names. Expected values are read from the seed
or the Increment through the query surface, or are literals; none comes from splice's code.

The added Analyses' answer proof compares `eaf` within the release's half step in logit,
ogquery 0.8's `array_differences(eaf_logit_tolerance=)`; the whole proof and `validate` run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from clump_stores import LD_STORE, panel_rows
from ogquery.variant_keys import VariantKeys
from read_counts import OVERFLOW, counted_reads, rechunked
from splice_increments import (
    FLIPPED,
    I_ONLY,
    NAMED,
    build_increment_observed,
    increment_rows,
)
from splice_increments import analysis_answer as _answer
from splice_releases import SUBSET, answer_proof_stood_down, copied, subset_list
from typer.testing import CliRunner

from opengwasdb.build.eaf_orientation import EafOrientationError
from opengwasdb.cli.main import app
from opengwasdb.encoding import banding
from opengwasdb.layouts.hybrid import splice, splice_add, splice_overflow, splice_proof
from opengwasdb.layouts.hybrid.increment import PINNED, PinError
from opengwasdb.layouts.hybrid.splice import (
    SpliceError,
    SpliceProofError,
    plan_splice,
)
from opengwasdb.layouts.hybrid.splice_proof import prove_splice
from opengwasdb.model.analyses import write_analyses
from opengwasdb.store.collisions import COLLIDED_FILENAME, COLLISION_FILENAMES, KNOWN_FILENAME
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.guard import ReleaseIdentity

IDS = ["a", "b", "c", "d", "e"]
ADDED = ["f", "g", "a"]
SPLICED = ["b", "c", "d", "e", "f", "g", "a"]
EUR = {"EUR": str(LD_STORE)}


def _edited(release: Path, directory: Path, edit: Callable[[dict[str, Any]], None]) -> Path:
    """A copy of `release` with `edit` applied to both of its manifests."""
    copy = copied(release, directory)
    for name in ("manifest.json", "dense/manifest.json"):
        path = copy / name
        manifest = json.loads(path.read_text())
        edit(manifest)
        path.write_text(json.dumps(manifest))
    return copy


def _manifest(release: Path, name: str = "manifest.json") -> dict[str, Any]:
    data: dict[str, Any] = json.loads((release / name).read_text())
    return data


def _format_stamps(release: Path) -> tuple[str, str]:
    return (_manifest(release)["format_version"],
            _manifest(release, "dense/manifest.json")["format_version"])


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


def _edited_one(release: Path, directory: Path, name: str,
                edit: Callable[[dict[str, Any]], None]) -> Path:
    """A copy of `release` with `edit` applied to its manifest `name` alone."""
    copy = copied(release, directory)
    manifest = _manifest(copy, name)
    edit(manifest)
    (copy / name).write_text(json.dumps(manifest))
    return copy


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


# ── the splice (§2, §4, §5, §7, §8b) ─────────────────────────────────────────


def _subsets(root: Path) -> list[str]:
    return ["--indexed-subset", f"{SUBSET}={subset_list(root)},skip"]


@pytest.fixture(scope="module")
def replaced(
    splice_seed: Path, splice_increment: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """The seed with `a` replaced and `f`, `g` added, through the command line, once for
    the module."""
    root = tmp_path_factory.mktemp("added")
    destination = root / "spliced.opengwasdb"
    result = CliRunner().invoke(app, [
        "splice-release", str(splice_seed), str(destination), "--drop", "a",
        "--add", str(splice_increment), "--ld-store", f"EUR={LD_STORE}",
        *_subsets(splice_seed.parent), "--reason", "increment: test",
    ])
    assert result.exit_code == 0, result.output
    return {"path": destination, "report": json.loads(result.stdout)}


def _replace_all_args(source: Path, destination: Path, increment: Path) -> list[str]:
    return [
        "splice-release", str(source), str(destination), "--drop", ",".join(IDS),
        "--add", str(increment), "--ld-store", f"EUR={LD_STORE}", *_subsets(source.parent),
    ]


#: The MAF evidence `declared_increment` declares for each added Analysis, which SOURCE never
#: declared.
DECLARED_MAF = [{"analysis_id": aid, "maf_state": "filtered", "maf_threshold": 0.01,
                 "associations_below_threshold": 3, "associations_missing": 1}
                for aid in ADDED]


def _info(aid: str, state: str, threshold: float | None, observed: int) -> dict[str, Any]:
    """One Analysis's INFO record, every field its build writes (`_info_score_provenance`):
    every row it observed scored where it declared a threshold, one below a positive one;
    none scored where it declared none."""
    below = 1 if state == "filtered" else 0
    return {"analysis_id": aid, "info_score_state": state, "info_score_threshold": threshold,
            "associations_observed": observed, "associations_retained": observed - below,
            "associations_below_threshold": below, "associations_missing": 0,
            "associations_malformed": 0, "associations_nonfinite": 0,
            "associations_out_of_range": 0,
            "associations_usable": 0 if threshold is None else observed}


#: The INFO evidence `declared_increment` declares too: `f` filtered at 0.8, `g` declaring
#: no policy, `a` its score unavailable.
DECLARED_INFO = [_info("f", "filtered", 0.8, 40), _info("g", "legacy_absent", None, 31),
                 _info("a", "unavailable", None, 29)]

#: The evidence `declared_seed`'s build declares: `a` alone a policy of each filter (its
#: INFO score unavailable, a `NaN` threshold; a MAF threshold), every other Analysis none.
SOURCE_INFO = [_info(aid, "unavailable" if aid == "a" else "legacy_absent", None, 20 + i)
               for i, aid in enumerate(IDS)]
SOURCE_MAF = [{"analysis_id": aid, "maf_state": "filtered" if aid == "a" else "unavailable",
               "maf_threshold": 0.05 if aid == "a" else None,
               "associations_below_threshold": 2 if aid == "a" else 0,
               "associations_missing": 0} for aid in IDS]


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
    from opengwasdb.layouts.hybrid import key_table, splice_add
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
            # Of the answers before this one, all but the judge's were compared and let go
            # of: the one waiting for the judge, the one it takes and those it compares
            # (`JUDGING`), the oldest of which it may be waiting for; a names answer between
            # them is let go of as it is taken.
            held = [refs for refs in held if any(ref() is not None for ref in refs)]
            assert len(held) <= splice_proof.JUDGING + 2, (path, item.section, item.name)
            held.append(held_numbers(item.answer))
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
    # In one process as on workers: frozen while the walks run, and thawed after. A judge
    # compares several pairs at once (#599 round 7: on OGS-00011 the Increment's judge was
    # busy 88% of its pair's time, its walks idle): its first comparison is still under way
    # as a later one begins, and the verdict is the same.
    compare = query_digests.array_differences
    under_way: list[int] = []
    overlapped: list[int] = []
    begun = threading.Event()  # a second comparison began while the first was under way

    def compared(*args: Any, **kwargs: Any) -> list[str]:
        under_way.append(1)
        if sum(under_way) > 1:
            begun.set()
        if len(under_way) == 1:
            begun.wait(10)
        overlapped.append(sum(under_way))
        found = compare(*args, **kwargs)
        under_way.append(-1)
        return found

    monkeypatch.setattr(query_digests, "array_differences", compared)
    assert splice_proof._answer_proof(plan, replaced["path"], identity, 1) == serial
    assert max(overlapped) >= 2, overlapped
    monkeypatch.setattr(query_digests, "array_differences", compare)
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

    from opengwasdb.layouts.hybrid import splice_overflow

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
    longer than the cells and the sets at once)."""
    import threading
    from types import SimpleNamespace

    from opengwasdb.encoding import memory

    gib = 2**30
    monkeypatch.setattr(memory, "available_memory_bytes", lambda *_: 4 * budget_gib * gib)
    monkeypatch.setattr(memory, "resident_bytes", lambda *_: 2 * gib)
    monkeypatch.setattr(splice_proof, "PAIR_BYTES", {"source": 12 * gib, "added": 10 * gib})
    monkeypatch.setattr(splice_proof, "CELL_PROOF_WORKER_BYTES", gib)
    ran: list[str] = []

    def answered(*_args: Any) -> tuple[dict[str, Any], list[str]]:
        ran.append(threading.current_thread().name)
        return {}, []

    monkeypatch.setattr(splice_proof, "_answer_proof", answered)
    plan: Any = SimpleNamespace(add=object())
    with splice_proof._answers_begun(plan, Path("staged"), Any, 8) as verdict:
        # The cells' 8 GiB (8 workers) and a set's 12.5 GiB beside the parent's 2 GiB.
        assert ran == ([] if not beside else ran)
        assert verdict() == ({}, [])
    assert ran == ["answer proof" if beside else threading.current_thread().name], ran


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
        if any(frame.filename.endswith("splice_cells.py") for frame in traceback.extract_stack()):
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


DENSE = "dense/manifest.json"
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


def _rewrite(path: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    manifest = json.loads(path.read_bytes())
    edit(manifest)
    path.write_text(json.dumps(manifest))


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


def _orientation(p: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = p["eaf_orientation"]["analyses"]
    return rows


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


# ── §8b proves §7's names, and Rho under SOURCE's settings (#522 fix 5) ──────


def _renamed(release: Path, directory: Path, names: dict[str, str | None]) -> Path:
    """A copy of `release` whose shared axis names the ALIDs of `names` as given."""
    from opengwasdb.variants.axis import write_variant_axis
    from opengwasdb.variants.normalise import CanonicalVariant

    copy = copied(release, directory)
    from opengwasdb.store import open_store

    with closing(open_store(copy).variant_axis(aliases=False)) as axis:
        records = list(axis.records())
    rsids = {r.alid: r.rsid for r in records if r.rsid}
    for alid, name in names.items():
        rsids.pop(alid, None)
        if name:
            rsids[alid] = name
    write_variant_axis(
        copy, [CanonicalVariant(r.chromosome, r.position, r.effect_allele, r.other_allele)
               for r in records], rsids, [r.source_alid for r in records])
    return copy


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


# ── exact-table merge (#522 fix 8) ───────────────────────────────────────────


def test_an_add_with_no_new_entries_keeps_the_kept_buffers() -> None:
    """The one-buffer re-key (ADR 0112 §13) stays one buffer when nothing is added."""
    from opengwasdb.layouts.hybrid.splice_add import merged_entries

    keys, values = np.array([1, 5, 9], np.int64), np.array([0.1, 0.5, 0.9], np.float32)
    out = merged_entries((keys, values), (np.empty(0, np.int64), np.empty(0, np.float32)))
    assert out[0] is keys and out[1] is values


@pytest.mark.parametrize("n", [0, 1, 5, 199_999, 200_000, 200_001, 450_000])
def test_a_table_written_run_by_run_is_the_bytes_written_whole(n: int, tmp_path: Path) -> None:
    """The banded surgery's table writer (`StreamedTable`, #599) writes the bytes
    `write_exact_table` writes from the whole table, metadata and shard, at every size
    around the inner chunk (200,000) and with a chunk all fill value, from runs of any
    length, one of them empty."""
    from opengwasdb.encoding.codec import write_exact_table
    from opengwasdb.layouts.hybrid.splice_table import StreamedTable
    from opengwasdb.store import arrays as store_arrays
    from opengwasdb.store_reader.encoding.codec import EafExceptionTable
    from opengwasdb.store_reader.layout import ArrayRole

    keys = np.arange(n, dtype=np.int64) * 3 + 1
    values = np.linspace(0.01, 0.99, n, dtype=np.float32)
    values[200_000:400_000] = 0.0
    whole = store_arrays.open_group_for_write(tmp_path / "whole.zarr", "w")
    write_exact_table(EafExceptionTable(index=keys, value=values), whole,
                      role=ArrayRole.EXCEPTION_TABLE)
    streamed = store_arrays.open_group_for_write(tmp_path / "streamed.zarr", "w")
    table = StreamedTable(tmp_path / "streamed.zarr", EafExceptionTable,
                          ArrayRole.EXCEPTION_TABLE)
    cuts = sorted({0, n, *np.random.default_rng(n).integers(0, n + 1, size=6).tolist()})
    for lo, hi in zip([0, *cuts], [*cuts, n], strict=True):
        table.add(keys[lo:hi], values[lo:hi])
    table.finish(streamed)

    def files(root: Path) -> dict[str, bytes]:
        return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
                if p.is_file()}

    assert files(tmp_path / "streamed.zarr") == files(tmp_path / "whole.zarr")
    assert (n > 0) == (tmp_path / "whole.zarr" / "eaf_exception_index" / "c" / "0").exists()


def test_a_table_written_run_by_run_refuses_a_run_out_of_order(tmp_path: Path) -> None:
    from opengwasdb.layouts.hybrid.splice_table import StreamedTable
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


def _make_legacy(release: Path) -> None:
    manifest = _manifest(release)
    del manifest["provenance"]["build_inputs"]
    manifest["format_version"] = "0.3.0"
    (release / "manifest.json").write_text(json.dumps(manifest))
    for name in COLLISION_FILENAMES:
        (release / name).unlink(missing_ok=True)


def _record(release: Path) -> Any:
    from opengwasdb.store import open_store
    from opengwasdb.store.collisions import recorded

    return recorded(open_store(release))


def _record_alids(release: Path, rows: Any) -> set[str]:
    """The ALIDs of `rows` of `release`'s shared axis."""
    from opengwasdb.store import open_store

    held = set(np.asarray(rows).tolist())
    with closing(open_store(release).variant_axis(aliases=False)) as axis:
        return {r.alid for r in axis.records() if r.variant_index in held}


def _source_names(release: Path) -> dict[str, str | None]:
    from opengwasdb.store import open_store

    with closing(open_store(release).variant_axis(aliases=False)) as axis:
        return {r.alid: r.source_alid for r in axis.records()}


def _rewritten_sources(release: Path, directory: Path,
                       sources: dict[str, str | None]) -> tuple[Path, list[Any]]:
    """A copy of `release` whose rows of `sources` name those source_alids, through the
    axis's one writer; with the copy's records as they were."""
    from opengwasdb.store import open_store
    from opengwasdb.variants.axis import write_variant_axis
    from opengwasdb.variants.normalise import CanonicalVariant

    copy = copied(release, directory)
    with closing(open_store(copy).variant_axis(aliases=False)) as axis:
        records = list(axis.records())
    write_variant_axis(
        copy, [CanonicalVariant(r.chromosome, r.position, r.effect_allele, r.other_allele)
               for r in records], {r.alid: r.rsid for r in records if r.rsid},
        [sources[r.alid] if r.alid in sources else r.source_alid
         for r in records])
    return copy, records


def _planted_collisions(
    release: Path, directory: Path, alids: set[str], *, blank: str | None = None,
) -> Path:
    """A copy of `release` whose sources collided at `alids`: each written with no
    source_alid, and recorded (the sidecar and its count), as a build records them."""
    from opengwasdb.store.collisions import CollisionRecord

    missing = alids if blank is None else alids | {blank}
    copy, records = _rewritten_sources(release, directory, dict.fromkeys(missing))
    record = CollisionRecord.of([r.variant_index for r in records if r.alid in alids])
    record.write(copy)
    manifest = _manifest(copy)
    manifest["provenance"]["build_inputs"]["source_alid_collisions"] = record.entry()
    (copy / "manifest.json").write_text(json.dumps(manifest))
    return copy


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


@pytest.mark.parametrize(("side", "artifact"), [
    ("source", "file"), ("increment", "entry"), ("staged", "file"), ("staged", "entry"),
    ("source", "root data"), ("increment", "dense data"),
    ("staged", "root data"), ("staged", "dense data"),
])
def test_splice_refuses_a_collision_record_misplaced_outside_the_hybrid_root(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path,
    side: str, artifact: str,
) -> None:
    source, increment, staged = splice_seed, splice_increment, replaced["path"]
    damaged = copied({"source": source, "increment": increment, "staged": staged}[side], tmp_path)
    dense = damaged / "dense"
    where = "dense"
    if artifact == "file":
        np.save(dense / COLLIDED_FILENAME, np.array([], dtype="<u4"))
    elif artifact.endswith("data"):
        holder = damaged if artifact == "root data" else dense
        np.save(holder / "data.zarr" / COLLIDED_FILENAME, np.array([], dtype="<u4"))
        where = "data.zarr/"
    else:
        manifest = _manifest(dense)
        manifest["provenance"].setdefault("build_inputs", {})["source_alid_collisions"] = {
            "n_rows": 0, "kept_unknown": False,
        }
        (dense / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SpliceError, match=f"{where}.*source_alid_collisions.*Hybrid"):
        if side == "staged":
            plan = plan_splice(source, add=increment, drop=["a"])
            manifest = _manifest(damaged)
            identity = ReleaseIdentity(manifest["store_id"], manifest["release_id"])
            prove_splice(plan, damaged, identity)
        else:
            plan_splice(damaged if side == "source" else source,
                        add=damaged if side == "increment" else increment, drop=["a"])


@pytest.mark.parametrize("component", ["", "dense"])
def test_validation_refuses_collision_files_under_data_zarr(
    splice_seed: Path, tmp_path: Path, component: str,
) -> None:
    from opengwasdb.validation import validate_store

    source = copied(splice_seed, tmp_path)
    path = source / component / "data.zarr" / COLLIDED_FILENAME
    np.save(path, np.array([], dtype="<u4"))
    result = validate_store(source)
    assert result.failed() == {"manifest.format_stamp"}
    assert any(f"data.zarr/{COLLIDED_FILENAME}" in error for error in result.errors)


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
