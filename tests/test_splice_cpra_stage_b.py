"""Splice planning on writer-created CPRA Hybrid releases (ADR 0112 §11)."""

import gzip
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.release import open_release
from ogquery.rsid_index import MissingRsidIndex
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid.increment import IncrementTarget, PinError
from opengwasdb.splice.release import (
    SpliceError,
    SpliceRequest,
    SubsetInput,
    plan_splice,
    preflight,
    prove_staged,
    splice_release,
)
from opengwasdb.store.fingerprint import content_digest, release_fingerprint
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.variants.rsid_files import RSID_ALIAS_FILES
from tests.cli_output import normalize_cli_output
from tests.cpra_hybrid_cases import _build_hybrid, _study
from tests.pass2_fixtures import write_vcf
from tests.splice_releases import scores_of
from tests.test_cpra_completion import _project_on_the_first_eigenvector, write_panel

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


#: Where `_seed` puts each input and release, relative to its directory.
_STUDY = ("grch38.bytes", "build.tsv", "panel.variant-ref.tsv.gz", "extract.tsv")


@pytest.fixture(scope="module")
def _seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The study, its completed CPRA Hybrid (`completed`) and its legacy completed
    Hybrid (`legacy-completed`), built once for the module; a test gets a copy."""
    root = tmp_path_factory.mktemp("cpra-splice")
    study = _study(root)
    assert study == tuple(root / name for name in _STUDY)
    write_vcf(root / "overflow.vcf", [
        ("1", 100_011, "C", "T", -0.2, 0.1, 0.7),
        ("1", 100_015, "C", "A", 0.3, 0.1, 0.45),
    ])
    source = _build_hybrid(root, study)
    with pytest.MonkeyPatch.context() as patch:
        # The fit's own projection, so the completion imputes: a score to carry (#562).
        _project_on_the_first_eigenvector(patch)
        _cli("complete-hybrid", str(source), str(root / "completed"),
             "--ld-panel", str(write_panel(root / "ld-panel")), "--byte-genome", str(study[0]),
             "--dbsnp", str(root / "dbsnp" / "table"), "--release-id", "completed")
    axis = root / "legacy-axis.txt"
    axis.write_text("1:100003:C:T\n1:100011:C:T\n", encoding="utf-8")
    _cli("build-hybrid", str(study[1]), str(root / "legacy-observed"),
         "--reference-panel", str(axis), "--store-id", "s", "--release-id", "legacy-observed",
         "--admission-record", str(root / "legacy-admission"))
    _cli("complete-hybrid", str(root / "legacy-observed"), str(root / "legacy-completed"),
         "--ld-panel", str(write_panel(root / "legacy-ld-panel")),
         "--release-id", "legacy-completed")
    return root


def _dense_completion(release: Path) -> dict[str, Any]:
    """The Dense Component's `provenance.completion`."""
    manifest = json.loads((release / "dense" / "manifest.json").read_text(encoding="utf-8"))
    completion: dict[str, Any] = manifest["provenance"]["completion"]
    return completion


def _cli(*args: str) -> None:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, (result.output, result.exception)


@pytest.fixture
def study(_seed: Path, tmp_path: Path) -> tuple[Path, ...]:
    """A private copy of `_seed`'s directory, at `tmp_path`: the study's inputs."""
    shutil.copytree(_seed, tmp_path, dirs_exist_ok=True)
    return tuple(tmp_path / name for name in _STUDY)


@pytest.fixture
def completed_hybrid(study: tuple[Path, ...], tmp_path: Path) -> Path:
    return tmp_path / "completed"


def test_a_scored_hybrid_s_imputed_cells_are_not_observations_to_the_splice(
    completed_hybrid: Path,
) -> None:
    """The splice names a variant observed only where some Analysis observed it: a cell whose
    `r2_pred` code is not 255 is a fill, read through the one predicate (#562)."""
    from opengwasdb.splice.add import observed_at
    from opengwasdb.splice.proof import _observed
    from opengwasdb.variants.axis import VariantAxis

    keys = ["1:100003:T:C", "1:100016:A:G", "1:100021:A:G"]  # observed, then the two filled
    axis = VariantAxis(completed_hybrid)
    try:
        rows = [axis.by_identifier(key) for key in keys]
        assert all(record is not None for record in rows)
        shared = np.array([int(record.variant_index) for record in rows if record is not None])
    finally:
        axis.close()
    with open_release(completed_hybrid).query() as query:
        found = query.lookup(keys, ["vcf"])
        assert list(found["association_status"]) == ["observed", "imputed", "imputed"], (
            "fixture: the two filled variants hold an imputed cell, the first an observed one")
        assert all(0 < r2 < 1 for r2 in found["r2_pred"][1:]), "fixture: codes 1-254"
    assert observed_at(completed_hybrid, shared).tolist() == [True, False, False]
    assert _observed(completed_hybrid, np.sort(shared)).tolist() == [True, False, False]


@pytest.mark.parametrize("planted", ["imputed", "r2_pred"])
def test_a_completed_0_4_0_hybrid_refuses_a_mask_where_its_component_holds_none(
    completed_hybrid: Path, planted: str,
) -> None:
    """The pinned reader refuses such a component at opening (`manifest.loads`); these rules
    are the backstop for a reader that opens it. A Hybrid's Dense Component, a Dense release
    of its own, may not carry `imputed` (`completion.score_required`); its Overflow, observed
    by construction, carries neither mask (`csr.observed_only`)."""
    from opengwasdb.store.open import open_store
    from opengwasdb.validation.rule import Kind, Severity, Target
    from opengwasdb.validation.rules import completion, csr
    from opengwasdb.validation.run import evaluate

    def refused(rule_name: str, rules: Any, target: Target) -> list[str]:
        rule = next(r for r in rules if r.name == rule_name)
        return [f.message for f in evaluate([rule], [target]).findings
                if f.severity is Severity.ERROR]

    dense_store, root = open_store(completed_hybrid / "dense"), open_store(completed_hybrid)
    dense = dense_store.arrays(mode="r+")
    overflow = root.arrays(mode="r+")["ragged"]
    assert "r2_pred" in dense and not {"imputed", "r2_pred"} & set(overflow), "fixture"
    dense_target = Target(Kind.GRID, "data.zarr", dense_store, group=dense)
    overflow_target = Target(Kind.CSR, "data.zarr/ragged", root, group=overflow)
    assert refused("completion.score_required", completion.CHECKS, dense_target) == []
    assert refused("csr.observed_only", csr.RULES, overflow_target) == []

    for group in (dense, overflow):
        if planted not in group:
            group.create_array(planted, shape=group["z"].shape, dtype="uint8", fill_value=0)
    assert bool(refused("completion.score_required", completion.CHECKS, dense_target)) == (
        planted == "imputed")
    assert refused("csr.observed_only", csr.RULES, overflow_target), "an Overflow holds no mask"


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
def legacy_completed(study: tuple[Path, ...], tmp_path: Path) -> Path:
    return tmp_path / "legacy-completed"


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
    completed_hybrid: Path, study: tuple[Path, ...], tmp_path: Path,
) -> None:
    source = open_release(completed_hybrid)
    with source.query() as query:
        assert query.lookup(["1:100015:C:A"], ["extra"]).count == 1
        expected = query.lookup(["1:100009:G:A"], ["vcf", "ssf"])
        assert expected.count > 0
    skips = {row["analysis_id"]: row["completion_n_below_floor_total"]
             for row in read_analyses(completed_hybrid / "analyses.tsv").rows}
    failed = _dense_completion(completed_hybrid)["n_missing_imputation_failed"]
    assert (skips, failed) == ({"vcf": "0", "ssf": "0", "extra": "4"}, 5), (
        "fixture: extra skips four targets below its floor and fails none; ssf fails five")
    kept_scores = scores_of(completed_hybrid, ["vcf", "ssf"])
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
    # Dropping extra takes none of the failures with it: its missing cells are skips (#565).
    assert _dense_completion(destination)["n_missing_imputation_failed"] == 5
    source_dbsnp = source.manifest.provenance["dbsnp"]
    assert spliced.manifest.provenance["dbsnp"]["build"] == source_dbsnp["build"]
    with spliced.query() as query:
        assert query.lookup(["1:100015:C:A"], ["vcf", "ssf"]).count == 0
        actual = query.lookup(["1:100009:G:A"], ["vcf", "ssf"])
        assert actual["z"].tolist() == expected["z"].tolist()
    # Every remaining cell keeps its status, score and effective N (§15.1, #562).
    assert scores_of(destination, ["vcf", "ssf"]) == kept_scores


    for path in (destination / "manifest.json", destination / "dense/manifest.json"):
        data = json.loads(path.read_text())
        data["provenance"]["lineage"][-1]["cpra_reference_inputs"]["byte_genome"] = "wrong"
        path.write_text(json.dumps(data))
    refused = CliRunner().invoke(app, [*args, "--prove-only"])
    assert refused.exit_code == 1
    assert "cpra_reference_inputs differ" in refused.output


def test_a_deferred_proof_splices_without_proving_and_prove_only_proves_it_later(
    completed_hybrid: Path, study: tuple[Path, ...], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--defer-proof` (#579; the owner's ruling of 12 Dec: no full validation after a
    targeted repair) writes the spliced release without the splice proof or `validate`: the
    report says each is deferred, and so does the lineage entry. `--prove-only` is
    unchanged and proves it afterwards. It is refused beside --plan or --prove-only."""
    from opengwasdb.splice import proof as splice_proof
    from opengwasdb.splice import release as splice

    destination = tmp_path / "spliced"
    args = [
        "splice-release", str(completed_hybrid), str(destination), "--drop", "extra",
        "--byte-genome", str(study[0]), "--dbsnp", str(tmp_path / "dbsnp" / "table"),
    ]
    calls: list[str] = []
    with monkeypatch.context() as spy:
        for owner, name in ((splice_proof, "prove_splice"),
                            (splice, "require_valid_staged_release")):
            real = getattr(owner, name)
            spy.setattr(owner, name, lambda *a, _n=name, _r=real, **k: (calls.append(_n),
                                                                          _r(*a, **k))[1])
        result = CliRunner().invoke(app, [*args, "--defer-proof"])
    assert result.exit_code == 0, (result.output, result.exception)
    receipt = json.loads(result.stdout)
    assert (receipt["proof"], receipt["validate"]) == ("deferred", "deferred")
    assert calls == [], "neither the proof nor validate ran"
    assert "proof" not in {phase["name"] for phase in receipt["phases"]}
    for path in (destination / "manifest.json", destination / "dense/manifest.json"):
        assert json.loads(path.read_text())["provenance"]["lineage"][-1]["proof"] == "deferred"
    proved = CliRunner().invoke(app, [*args, "--prove-only"])
    assert proved.exit_code == 0, (proved.output, proved.exception)
    assert json.loads(proved.stdout)["proof"]["answer_proof"]["differences"] == 0
    assert json.loads(proved.stdout)["validate"]["ok"]
    import typer.rich_utils as rich_utils

    reason = ("--defer-proof defers a splice's own proof; --plan writes nothing and "
              "--prove-only is the proof, so neither takes it")
    for coloured in (False, True):
        with monkeypatch.context() as terminal:
            # Typer reads both at import: force Rich's coloured, narrow terminal, the form
            # CI's runner takes, where the option name is split across lines (#597).
            terminal.setattr(rich_utils, "FORCE_TERMINAL", coloured)
            terminal.setattr(rich_utils, "MAX_WIDTH", 60)
            for mode in ("--plan", "--prove-only"):
                refused = CliRunner().invoke(app, [*args, "--defer-proof", mode])
                assert refused.exit_code == 2, (mode, refused.output)
                assert ("\x1b[" in refused.output) is coloured, repr(refused.output)
                assert reason in normalize_cli_output(refused.output), (mode, refused.output)
                if coloured:
                    assert reason not in refused.output, "the raw form is split or styled"


def test_a_source_amended_as_the_last_fingerprint_walk_ends_is_refused(
    completed_hybrid: Path, study: tuple[Path, ...], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last check before a 0.4.0 splice publishes, or `--prove-only` passes, is each
    input's manifests as the splice first read them, after every fingerprint walk (#597):
    a fact amended into SOURCE as the last walk ends, once that walk has read its
    manifest, refuses both, and the deferred write publishes nothing, never a release
    whose lineage names the fingerprint of the release before it."""
    from opengwasdb.splice import release as splice
    from opengwasdb.store.open import open_store

    source = completed_hybrid.resolve()
    written = tmp_path / "written"
    args = ["splice-release", str(completed_hybrid), "--drop", "extra",
            "--byte-genome", str(study[0]), "--dbsnp", str(tmp_path / "dbsnp" / "table")]
    ordinary = CliRunner().invoke(app, [*args[:2], str(written), *args[2:], "--defer-proof"])
    assert ordinary.exit_code == 0, (ordinary.output, ordinary.exception)
    real = splice.release_fingerprint
    for mode, destination in (("--prove-only", written), ("--defer-proof", tmp_path / "out")):
        walks: list[str] = []

        def amended_as_it_ends(path: Any, _mode: str = mode, _walks: list[str] = walks) -> Any:
            walked = real(path)
            if Path(path).resolve() == source:
                _walks.append(str(path))
                if len(_walks) == 2:  # the plan's, then the last one's
                    open_store(source).amend_provenance({"catalogue": {"amended": _mode}})
            return walked

        with monkeypatch.context() as patched:
            patched.setattr(splice, "release_fingerprint", amended_as_it_ends)
            result = CliRunner().invoke(app, [*args[:2], str(destination), *args[2:], mode])
        assert len(walks) == 2, "SOURCE was amended as the last walk ended"
        assert result.exit_code == 1, (mode, result.output)
        assert "SOURCE's manifest.json changed after the splice first read it" in " ".join(
            result.stderr.split()), (mode, result.stderr)
    assert not (tmp_path / "out").exists(), "nothing published"


def test_dropping_an_analysis_with_a_fill_left_out_for_its_se_keeps_the_failures_right(
    study: tuple[Path, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fill whose SE is above float16's range is left missing (#338), and Dense counts that
    cell among its failures. Dropping its Analysis takes exactly its failures with it, that
    cell among them (#565 fix round 2): `vcf`'s three fills all left out, the source's
    eight failures are `ssf`'s five once `vcf` is dropped, and the splice validates."""
    from opengwasdb.completion import block

    real = block.imputed_se
    monkeypatch.setattr(block, "imputed_se", lambda *a, **k: np.asarray(real(*a, **k)) * 1e9)
    _project_on_the_first_eigenvector(monkeypatch)
    source, completed = tmp_path / "hybrid.opengwasdb", tmp_path / "left-out"
    _cli("complete-hybrid", str(source), str(completed),
         "--ld-panel", str(tmp_path / "ld-panel"), "--byte-genome", str(study[0]),
         "--dbsnp", str(tmp_path / "dbsnp" / "table"), "--release-id", "left-out")
    recorded = _dense_completion(completed)
    assert recorded["se_out_of_range"]["imputed"] == [3, 0, 0], "fixture: vcf's fills left out"
    assert recorded["n_missing_imputation_failed"] == 8, "fixture: counted as failures"
    monkeypatch.undo()

    spliced = tmp_path / "spliced"
    result = CliRunner().invoke(app, [
        "splice-release", str(completed), str(spliced), "--drop", "vcf",
        "--byte-genome", str(study[0]), "--dbsnp", str(tmp_path / "dbsnp" / "table"),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["validate"]["ok"]
    assert _dense_completion(spliced)["n_missing_imputation_failed"] == 5


def test_cpra_splice_refuses_changed_naming_bytes_before_staging(
    completed_hybrid: Path, study: tuple[Path, ...], tmp_path: Path,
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
    # A CPRA Hybrid's Dense Component shares the root's rsid index, and `info` opens it on
    # its own all the same: the registry digests it by path (opengwasdb-stores#627).
    dense = CliRunner().invoke(
        app, ["info", str(completed_hybrid / "dense"), "--format", "json", "--content-digest"]
    )
    assert dense.exit_code == 0, (dense.output, dense.exception)
    component = json.loads(dense.stdout)
    assert "cpra_normal_form" in component, "fixture: the component is a CPRA release"
    assert (component["primary_layout"], component["release_id"]) == ("dense", "completed")
    assert component["content_digest"] == content_digest(completed_hybrid / "dense")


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
    completed_hybrid: Path, record: dict[str, str] | None, message: str,
    declared: Callable[[dict[str, Any]], None] | None,
) -> None:
    # `completed_hybrid` is this test's own copy, so it is changed in place.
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
    completed_hybrid: Path, study: tuple[Path, ...], tmp_path: Path,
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
