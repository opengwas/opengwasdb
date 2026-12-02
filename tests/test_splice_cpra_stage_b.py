"""Splice planning on writer-created CPRA Hybrid releases (ADR 0112 §11)."""

import gzip
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from ogquery.release import open_release
from ogquery.rsid_index import MissingRsidIndex
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid.increment import IncrementTarget, PinError
from opengwasdb.layouts.hybrid.splice import (
    SpliceError,
    SpliceRequest,
    SubsetInput,
    plan_splice,
    preflight,
    prove_staged,
    splice_release,
)
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.variants.rsid_files import RSID_ALIAS_FILES
from tests.pass2_fixtures import write_vcf
from tests.test_cpra_completion import write_panel
from tests.test_cpra_hybrid import _build_hybrid, write_study
from tests.test_cpra_hybrid import study as study

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


@pytest.fixture
def completed_hybrid(study: tuple[Path, Path, Path, Path], tmp_path: Path) -> Path:
    return _completed_hybrid(study, tmp_path)


@pytest.fixture(scope="module")
def built_completed_hybrid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One `completed_hybrid`, built once for tests that each change only a copy of it."""
    tmp = tmp_path_factory.mktemp("completed")
    return _completed_hybrid(write_study(tmp), tmp)


def _completed_hybrid(study: tuple[Path, Path, Path, Path], tmp_path: Path) -> Path:
    write_vcf(tmp_path / "overflow.vcf", [
        ("1", 100_011, "C", "T", -0.2, 0.1, 0.7),
        ("1", 100_015, "C", "A", 0.3, 0.1, 0.45),
    ])
    source = _build_hybrid(tmp_path, study)
    panel = write_panel(tmp_path / "ld-panel")
    completed = tmp_path / "completed"
    result = CliRunner().invoke(app, [
        "complete-hybrid", str(source), str(completed), "--ld-panel", str(panel),
        "--byte-genome", str(study[0]), "--dbsnp", str(tmp_path / "dbsnp" / "table"),
        "--release-id", "completed",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    return completed


def test_remove_plan_prunes_the_cpra_owned_only_by_the_dropped_analysis(
    completed_hybrid: Path,
) -> None:
    release = open_release(completed_hybrid)
    assert release.manifest.format_version == "0.4.0"
    owner_only = "1:100015:C:A"
    kept_panel = "1:100011:C:T"
    with release.query() as query:
        observed = query.lookup([owner_only], ["extra"])
        assert observed.count == 1
        assert float(observed["z"][0]) == pytest.approx(3.0, abs=1e-3)
        assert {row["cpra"] for row in query.variants([owner_only, kept_panel]).values()} == {
            owner_only, kept_panel,
        }

    plan = plan_splice(completed_hybrid, drop=("extra",))

    assert plan.source_release_id == "completed"
    assert plan.as_dict()["analysis_map"] == {"vcf": 0, "ssf": 1, "extra": None}
    assert plan.removed_alids == (owner_only,)
    assert plan.n_variants_after + 1 == plan.shared_map.n_before
    with release.query() as query:
        assert {row["cpra"] for row in query.variants([owner_only, kept_panel]).values()} == {
            owner_only, kept_panel,
        }


@pytest.fixture
def legacy_completed(study: tuple[Path, Path, Path, Path], tmp_path: Path) -> Path:
    axis = tmp_path / "legacy-axis.txt"
    axis.write_text("1:100003:C:T\n1:100011:C:T\n", encoding="utf-8")
    source = tmp_path / "legacy-observed"
    built = CliRunner().invoke(app, [
        "build-hybrid", str(study[1]), str(source), "--reference-panel", str(axis),
        "--store-id", "s", "--release-id", "legacy-observed",
        "--admission-record", str(tmp_path / "legacy-admission"),
    ])
    assert built.exit_code == 0, (built.output, built.exception)
    completed = tmp_path / "legacy-completed"
    panel = write_panel(tmp_path / "legacy-ld-panel")
    result = CliRunner().invoke(app, [
        "complete-hybrid", str(source), str(completed), "--ld-panel", str(panel),
        "--release-id", "legacy-completed",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    return completed


def test_legacy_remove_plan_keeps_the_existing_membership_mapping(legacy_completed: Path) -> None:
    # A 0.3-series Hybrid root carries its collision record, so it is stamped 0.3.1 (#522).
    assert open_release(legacy_completed).manifest.format_version == "0.3.1"
    assert open_release(legacy_completed).dense_component().manifest.format_version == "0.3.0"
    plan = plan_splice(legacy_completed, drop=("extra",))
    assert plan.as_dict()["analysis_map"] == {"vcf": 0, "ssf": 1, "extra": None}


@pytest.mark.parametrize("cpra_source", [False, True], ids=["legacy-source", "cpra-source"])
def test_add_plan_refuses_cross_series_inputs(
    legacy_completed: Path, completed_hybrid: Path, cpra_source: bool,
) -> None:
    paths = (completed_hybrid, legacy_completed)
    source, increment = paths if cpra_source else paths[::-1]
    with pytest.raises(SpliceError, match=r"never takes an Increment of another series"):
        plan_splice(source, add=increment)


def test_cpra_remove_write_and_proof_require_both_reference_inputs(
    completed_hybrid: Path, tmp_path: Path,
) -> None:
    destination = tmp_path / "not-written"
    with pytest.raises(SpliceError, match="requires --byte-genome and --dbsnp"):
        splice_release(completed_hybrid, destination, drop=("extra",))
    with pytest.raises(SpliceError, match="requires --byte-genome and --dbsnp"):
        prove_staged(completed_hybrid, destination, SpliceRequest(drop=("extra",)))
    # `--plan` checks every refusal the write meets (ADR 0112 §1), the reference pair too;
    # the map-only `plan_splice` still plans without them.
    plan = CliRunner().invoke(app, ["splice-release", str(completed_hybrid), str(destination),
                                    "--drop", "extra", "--plan"])
    assert plan.exit_code == 1, plan.output
    assert "requires --byte-genome and --dbsnp" in plan.output
    assert plan_splice(completed_hybrid, drop=("extra",)).dropped_only == ("extra",)
    assert not destination.exists()


def test_native_cpra_remove_and_prove_through_cli(
    completed_hybrid: Path, study: tuple[Path, Path, Path, Path], tmp_path: Path,
) -> None:
    source = open_release(completed_hybrid)
    with source.query() as query:
        assert query.lookup(["1:100015:C:A"], ["extra"]).count == 1
        expected = query.lookup(["1:100009:G:A"], ["vcf", "ssf"])
        assert expected.count > 0
    destination = tmp_path / "spliced"
    args = [
        "splice-release", str(completed_hybrid), str(destination), "--drop", "extra",
        "--byte-genome", str(study[0]), "--dbsnp", str(tmp_path / "dbsnp" / "table"),
    ]

    for mode in ([], ["--prove-only"]):
        result = CliRunner().invoke(app, [*args, *mode])
        assert result.exit_code == 0, (result.output, result.exception)
        receipt = json.loads(result.stdout)
        assert receipt["proof"]["refused_ids"] == ["extra"]
        assert receipt["proof"]["pruned_variants_absent"] == 1
        assert receipt["proof"]["answer_proof"]["questions"] > 0
        assert receipt["proof"]["answer_proof"]["differences"] == 0
        assert receipt["validate"]["ok"]
        skipped = {finding["rule"] for finding in receipt["validate"]["findings"]
                   if finding["severity"] == "skip"}
        assert not {"variant_table.ref_alt", "variant_table.indel_left_aligned",
                    "variant_table.rsid_dbsnp"} & skipped
    spliced = open_release(destination)
    assert spliced.manifest.format_version == "0.4.0"
    assert spliced.manifest.release_id != source.manifest.release_id
    assert spliced.manifest.provenance["lineage"][-1]["dropped"] == ["extra"]
    source_dbsnp = source.manifest.provenance["dbsnp"]
    assert spliced.manifest.provenance["dbsnp"]["build"] == source_dbsnp["build"]
    with spliced.query() as query:
        assert query.lookup(["1:100015:C:A"], ["vcf", "ssf"]).count == 0
        actual = query.lookup(["1:100009:G:A"], ["vcf", "ssf"])
        assert actual["z"].tolist() == expected["z"].tolist()


    for path in (destination / "manifest.json", destination / "dense/manifest.json"):
        data = json.loads(path.read_text())
        data["provenance"]["lineage"][-1]["cpra_reference_inputs"]["byte_genome"] = "wrong"
        path.write_text(json.dumps(data))
    refused = CliRunner().invoke(app, [*args, "--prove-only"])
    assert refused.exit_code == 1
    assert "cpra_reference_inputs differ" in refused.output


def test_cpra_splice_refuses_changed_naming_bytes_before_staging(
    completed_hybrid: Path, study: tuple[Path, Path, Path, Path], tmp_path: Path,
) -> None:
    table = tmp_path / "dbsnp" / "table"
    disputes = table / "disputes.tsv.gz"
    with gzip.open(disputes, "ab") as stream:
        stream.write(b"1:100004:CA:C\trs10,rs12\trs10\n")
    destination = tmp_path / "unwritten"
    # #536: the table is held to the size and mtime derivation recorded, on open.
    with pytest.raises(SpliceError, match=r"disputes\.tsv\.gz size is .*differs from the receipt"):
        splice_release(
            completed_hybrid, destination, drop=("extra",), byte_genome=study[0], dbsnp=table,
        )
    assert not destination.exists()


def test_info_exports_the_cpra_manifest_and_its_content_fingerprint(
    completed_hybrid: Path,
) -> None:
    manifest = json.loads((completed_hybrid / "manifest.json").read_text())
    args = ["info", str(completed_hybrid), "--format", "json"]
    result = CliRunner().invoke(app, [*args, "--fingerprint"])
    assert result.exit_code == 0, (result.output, result.exception)
    payload = json.loads(result.stdout)
    assert payload["cpra_normal_form"] == manifest["cpra_normal_form"]
    assert payload["provenance"] == manifest["provenance"]
    assert payload["fingerprint"] == release_fingerprint(completed_hybrid)
    assert payload["n_analyses"] == 3
    plain = CliRunner().invoke(app, args)
    assert plain.exit_code == 0
    assert "fingerprint" not in json.loads(plain.stdout)


def _rules_17(admission: dict[str, Any]) -> None:
    admission["rules"] = "admission/17"
    del admission["dropped"]["lift_rsid_disagrees"]


def _lift_rsid_uncounted(admission: dict[str, Any]) -> None:
    del admission["dropped"]["lift_rsid_disagrees"]


@pytest.mark.parametrize(("record", "message", "declared"), [
    (None, "requires a CPRA --source-record", None),
    ({"format_version": "0.3.1"}, "source-record format_version differs from SOURCE", None),
    # ADR 0112 §§3, 12: SOURCE's Admission rules are held to this writer's before ingest.
    ({}, "CPRA Admission rules differ from this writer's rules", _rules_17),
    # #543: an `admission/18` SOURCE built before lifted sites were checked against
    # dbSNP's placements counts no `lift_rsid_disagrees`, and admitted rows this one drops.
    ({}, r"admission/18 Admission declaration lacks lift_rsid_disagrees", _lift_rsid_uncounted),
], ids=["no-record", "other-format", "admission-17", "admission-18-before-543"])
def test_cpra_increment_target_requires_matching_attestation(
    built_completed_hybrid: Path, tmp_path: Path, record: dict[str, str] | None, message: str,
    declared: Callable[[dict[str, Any]], None] | None,
) -> None:
    completed_hybrid = Path(shutil.copytree(built_completed_hybrid, tmp_path / "completed"))
    if declared is not None:
        for component in (completed_hybrid, completed_hybrid / "dense"):
            path = component / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            declared(manifest["provenance"]["admission"])
            path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PinError, match=message):
        IncrementTarget.open(completed_hybrid, record)


def test_cpra_remove_plan_requires_the_writer_supplied_root_alias_index(
    completed_hybrid: Path,
) -> None:
    (completed_hybrid / RSID_ALIAS_FILES[0]).unlink()
    with pytest.raises(MissingRsidIndex, match=RSID_ALIAS_FILES[0]):
        plan_splice(completed_hybrid, drop=("extra",))


def test_cpra_remove_plan_refuses_a_newer_04_stamp(completed_hybrid: Path) -> None:
    for component in (completed_hybrid, completed_hybrid / "dense"):
        path = component / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["format_version"] = "0.4.1"
        path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SpliceError, match=r"format_version 0\.4\.1; splice supports"):
        plan_splice(completed_hybrid, drop=("extra",))


def test_cpra_preflight_uses_the_writer_subset_list_and_preserves_its_pin(
    completed_hybrid: Path, study: tuple[Path, Path, Path, Path], tmp_path: Path,
) -> None:
    listing = tmp_path / "hm3.cpra"
    keys = ("1:100003:T:C", "1:100011:C:T")
    raw = ("\n".join(keys) + "\n").encode()
    listing.write_bytes(raw)
    result = CliRunner().invoke(app, [
        "build-indexed-subset", str(completed_hybrid), "hm3", "--variant-list", str(listing),
        "--reference-assembly", "GRCh38", "--overflow-only", "skip",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    destination = tmp_path / "unwritten"
    subsets = {"hm3": SubsetInput(listing, "skip")}
    references = {"byte_genome": study[0], "dbsnp": tmp_path / "dbsnp" / "table"}
    request = SpliceRequest(drop=("extra",), indexed_subsets=subsets, **references)
    # Preflight checks the reference pair as the write does (ADR 0112 §1).
    with pytest.raises(SpliceError, match="requires --byte-genome and --dbsnp"):
        preflight(completed_hybrid, destination,
                  SpliceRequest(drop=("extra",), indexed_subsets=subsets))

    plan, inputs = preflight(completed_hybrid, destination, request)

    assert plan.subsets == ("hm3",)
    assert inputs.subset_lists["hm3"].alids == keys
    assert inputs.subset_lists["hm3"].sha256 == hashlib.sha256(raw).hexdigest()
    with pytest.raises(SpliceError, match="requires --byte-genome and --dbsnp"):
        splice_release(completed_hybrid, destination, drop=("extra",), indexed_subsets=subsets)
    assert not destination.exists()

    listing.write_bytes(raw + b"\n")
    with pytest.raises(SpliceError, match="not the input_sha256"):
        preflight(completed_hybrid, destination, request)
