"""CPRA splice through the same Build and Completion entry points as the Registry."""

import json
import shutil
from pathlib import Path

import pytest
from ogquery.cpra_query import RsidAliasWarning
from ogquery.genome import ByteGenome
from ogquery.release import open_release
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid.increment import cpra_dbsnp_identity
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.variants.dbsnp_build import dbsnp_input_paths
from tests.cli_output import normalize_cli_output
from tests.cpra_genome import contig
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.pass2_fixtures import write_vcf
from tests.splice_releases import answer_proof_stood_down
from tests.test_cpra_hybrid import _HEADER, _VCF, _row
from tests.test_cpra_panel_completion import _digest, native_panel


def _cli(*args: str) -> str:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, (result.output, result.exception)
    return result.stdout


def _source_record(source: Path, reference: Path, dbsnp: Path, output: Path) -> Path:
    manifest = open_release(source).manifest
    provenance = manifest.provenance
    output.write_text(json.dumps({
        "format_version": manifest.format_version,
        "store_id": manifest.store_id,
        "release_id": manifest.release_id,
        "source_fingerprint": release_fingerprint(source),
        "cpra_normal_form": manifest.cpra_normal_form_entry,
        "dbsnp": cpra_dbsnp_identity(provenance["dbsnp"]),
        "dbsnp_inputs": {key: compute_file_sha256(path)
                        for key, path in dbsnp_input_paths(dbsnp).items()},
        "source_assembly": "GRCh38",
        "variant_reference_sha256": compute_file_sha256(reference),
        "reference_panel_sha256": None,
        "ld_panel_digest": provenance["completion"]["ld_panel_digest"],
        "attested_by": "fixture",
        "evidence": {"fixture": "native CPRA add"},
    }))
    return output


@pytest.fixture
def completed_pair(_seed: Path, tmp_path: Path) -> tuple[Path, Path, Path, list[str]]:
    """A private copy, at `tmp_path`, of `_seed`'s directory: SOURCE, the Increment, the
    attestation and the reference pair."""
    shutil.copytree(_seed, tmp_path, dirs_exist_ok=True)
    references = ["--byte-genome", str(tmp_path / "genome"),
                  "--dbsnp", str(tmp_path / "dbsnp" / "table")]
    return tmp_path / "source", tmp_path / "increment", tmp_path / "source.json", references


@pytest.fixture(scope="module")
def _seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A completed CPRA SOURCE of four Analyses and a completed Increment of one, built
    once for the module through the Registry's commands, against a CPRA-native panel."""
    tmp_path = tmp_path_factory.mktemp("cpra-add")
    genome = primary_genome(tmp_path / "genome")
    dbsnp = dbsnp_writer_table(tmp_path / "dbsnp", genome)
    panel = native_panel(tmp_path / "ld-panel", _digest(genome))
    sequence = contig()
    common = [("1", pos, sequence[pos - 1], "A" if sequence[pos - 1] != "A" else "C",
               0.38, 0.1, 0.1 + 0.02 * (pos % 35)) for pos in range(101_000, 101_520)]
    common.append(("1", 100_003, "T", "C", 0.5, 0.1, 0.2))
    inc_vcf = write_vcf(tmp_path / "increment.vcf", sorted([
        *common,
        ("1", 100_013, "C", "T", -0.9, 0.1, 0.4),
        ("1", 100_023, "C", "T", 0.2, 0.1, 0.3),  # The Byte Genome's REF here is G.
    ], key=lambda row: row[1]))
    source_rows = sorted(common, key=lambda row: row[1])
    bad_source_rows = [
        ("1", 100_023, "C", "T", 0.2, 0.1, 0.3),
        ("1", 100_024, "C", "T", 0.2, 0.1, 0.3),
    ]
    sources = [
        write_vcf(tmp_path / f"base-{i}.vcf", [
            (chrom, pos, ref, alt, effect, se, af + i * 0.002)
            for chrom, pos, ref, alt, effect, se, af in sorted(
                source_rows + (bad_source_rows if i == 1 else []), key=lambda row: row[1]
            )
        ])
        for i in range(4)
    ]
    source_input = tmp_path / "source.tsv"
    source_input.write_text(
        _HEADER + "".join(_row(f"base-{i}", path, _VCF) for i, path in enumerate(sources)),
        encoding="utf-8",
    )
    inc_input = tmp_path / "increment.tsv"
    inc_input.write_text(_HEADER + _row("added", inc_vcf, _VCF), encoding="utf-8")
    axis = tmp_path / "axis.tsv.gz"
    reference = ["--byte-genome", str(genome), "--dbsnp", str(dbsnp)]
    _cli("extract-variant-reference", str(source_input), "--output-path", str(axis), *reference[:2])
    build = [*reference, "--variant-reference", str(axis), "--store-id", "fixture"]
    complete = [*reference, "--ld-panel", str(panel), "--min-cor", "0"]
    source = tmp_path / "source"
    observed = tmp_path / "source.observed"
    _cli("build-hybrid", str(source_input), str(observed), *build, "--release-id", "base-observed",
         "--admission-record", str(tmp_path / "base-admission"))
    _cli("complete-hybrid", str(observed), str(source), *complete, "--release-id", "base-complete")
    record = _source_record(source, axis, dbsnp, tmp_path / "source.json")
    observed_inc = tmp_path / "increment.observed"
    increment = tmp_path / "increment"
    _cli("build-hybrid", str(inc_input), str(observed_inc), *build, "--release-id", "inc-observed",
         "--admission-record", str(tmp_path / "inc-admission"), "--increment-of", str(source),
         "--source-record", str(record))
    _cli("complete-hybrid", str(observed_inc), str(increment), *complete,
         "--release-id", "inc-complete", "--increment-of", str(source))
    assert (record, reference) == (tmp_path / "source.json", [
        "--byte-genome", str(genome), "--dbsnp", str(tmp_path / "dbsnp" / "table")])
    return tmp_path


def test_native_cpra_add_writes_signed_overflow_and_proves_both_inputs(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
) -> None:
    source, increment, record, references = completed_pair
    original = release_fingerprint(source), release_fingerprint(increment)
    destination = tmp_path / "spliced"
    cpra = "1:100013:C:T"
    with open_release(source).query() as query:
        assert not query.variants([cpra])
        held = query.lookup(["1:100003:T:C"], ["base-0"])
        assert held.count == 1
    args = ["splice-release", str(source), str(destination), "--add", str(increment), *references,
            "--source-record", str(record)]
    plan = json.loads(_cli(*args, "--plan"))
    assert plan["variants_added"] == [cpra]
    assert not destination.exists()

    for mode in ([], ["--prove-only"]):
        receipt = json.loads(_cli(*args, *mode))
        proof = receipt["proof"]["answer_proof"]
        assert proof["differences"] == proof["added"]["differences"] == 0
        assert proof["added"]["new_alids_asked"] == 1
        assert receipt["validate"]["ok"]
    assert original == (release_fingerprint(source), release_fingerprint(increment))
    release = open_release(destination)
    source_dropped = open_release(source).manifest.provenance["admission"]["dropped"]
    increment_dropped = open_release(increment).manifest.provenance["admission"]["dropped"]
    assert source_dropped["ref_mismatch"] == 2 and increment_dropped["ref_mismatch"] == 1
    expected_dropped = {reason: count + increment_dropped[reason]
                        for reason, count in source_dropped.items()}
    for component in (release, release.dense_component()):
        assert component.manifest.provenance["admission"]["dropped"] == expected_dropped
    lineage = release.manifest.provenance["lineage"][-1]
    assert (lineage["source_fingerprint"], lineage["increment_fingerprint"]) == original
    with release.query() as query:
        with pytest.warns(RsidAliasWarning):
            assert [(row["cpra"], row["rsid"]) for row in query.variants(["rs101"]).values()] == [
                (cpra, "rs14"),
            ]
        added = query.lookup([cpra], ["added"])
        assert added.count == 1
        assert added["z"].tolist() == pytest.approx([-9.0], abs=0.01)
        kept = query.lookup(["1:100003:T:C"], ["base-0"])
        assert kept["z"].tolist() == held["z"].tolist()
        assert kept["eaf"].tolist() == held["eaf"].tolist()

    _prove_refuses_tampering(args, increment, destination)


def _prove_refuses_tampering(args: list[str], increment: Path, destination: Path) -> None:
    manifest_path = increment / "manifest.json"
    original = manifest_path.read_text()
    manifest = json.loads(original)
    manifest["provenance"]["fixture_note"] = "changed after writing the splice"
    manifest_path.write_text(json.dumps(manifest))
    changed_increment = CliRunner().invoke(app, [*args, "--prove-only"])
    assert changed_increment.exit_code == 1
    assert "increment_fingerprint differ" in changed_increment.output
    manifest_path.write_text(original)

    for component in (destination, destination / "dense"):
        path = component / "manifest.json"
        data = json.loads(path.read_text())
        data["provenance"]["admission"]["dropped"]["ref_mismatch"] = 0
        path.write_text(json.dumps(data))
    changed_totals = CliRunner().invoke(app, [*args, "--prove-only"])
    assert changed_totals.exit_code == 1
    assert "per-Analysis Admission counts differ from totals" in changed_totals.output


def test_an_attested_axis_digest_is_held_to_sources_recorded_one(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
) -> None:
    """SOURCE's build recorded its Variant Reference's SHA-256 (ADR 0112 §3), so an
    attestation giving another is refused before the Increment build reads a source."""
    source, _increment, record, references = completed_pair
    recorded = open_release(source).manifest.provenance["build_inputs"]
    attested = json.loads(record.read_text())
    assert recorded["variant_reference_sha256"] == attested["variant_reference_sha256"]
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({**attested, "variant_reference_sha256": "0" * 64}))
    output = tmp_path / "refused.observed"
    result = CliRunner().invoke(app, [
        "build-hybrid", str(tmp_path / "increment.tsv"), str(output), *references,
        "--variant-reference", str(tmp_path / "axis.tsv.gz"), "--store-id", "fixture",
        "--release-id", "refused", "--admission-record", str(tmp_path / "refused-admission"),
        "--increment-of", str(source), "--source-record", str(wrong),
    ])
    assert result.exit_code != 0
    # Rich boxes and wraps the usage error at the console's width, with colour on a CI
    # terminal: the diagnostic is matched with ANSI and box framing collapsed.
    diagnostic = "CPRA --source-record variant_reference_sha256 differs from SOURCE's build_inputs"
    assert diagnostic in normalize_cli_output(result.output)
    assert not output.exists()


@pytest.mark.parametrize("linked", ["panel", "ancestry"])
def test_an_increment_completes_against_the_panel_its_preflight_gated(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, linked: str,
) -> None:
    """SOURCE's native panel is named through a link, at the panel's root or at its ancestry,
    which is pointed at another valid native panel on the same genome once the Increment's
    preflight has gated the first against SOURCE's digest. The Dense Component reads only the
    files of the panel the preflight gated: through the root's link, which the gate resolved, it
    completes against them and records SOURCE's digest; through the ancestry's, where they are
    gone, it is refused. No file of the other panel is opened either way."""
    from opengwasdb.completion import ld_panel
    from opengwasdb.layouts.hybrid import complete as hybrid

    source, _increment, _record, references = completed_pair
    gated, genome = tmp_path / "ld-panel", tmp_path / "genome"
    other = native_panel(tmp_path / "other-panel", _digest(genome), shift=50_000)
    with ByteGenome.open(genome) as handle:
        assert ld_panel.panel_digest(other, "EUR", handle) != ld_panel.panel_digest(
            gated, "EUR", handle
        )
    named, link = (
        (tmp_path / "linked-panel", tmp_path / "linked-panel") if linked == "panel"
        else (tmp_path / "linked-root", tmp_path / "linked-root" / "EUR")
    )
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(gated if linked == "panel" else gated / "EUR", target_is_directory=True)
    opened = tmp_path / "opened.log"
    real_opener = ld_panel.panel_file_opener

    def logged(path: str, flags: int) -> int:
        with opened.open("a") as log:  # a file, so a forked worker's opens are counted too
            log.write(f"{Path(path).resolve()}\n")
        return real_opener(path, flags)

    monkeypatch.setattr(ld_panel, "panel_file_opener", logged)
    dense = hybrid._complete_dense_component

    def retargeted(*args: object, **kwargs: object) -> object:
        link.unlink()
        link.symlink_to(other if linked == "panel" else other / "EUR", target_is_directory=True)
        return dense(*args, **kwargs)

    monkeypatch.setattr(hybrid, "_complete_dense_component", retargeted)
    out = tmp_path / "again"
    result = CliRunner().invoke(app, [
        "complete-hybrid", str(tmp_path / "increment.observed"), str(out), *references,
        "--ld-panel", str(named), "--min-cor", "0", "--release-id", "inc-complete",
        "--increment-of", str(source),
    ])
    paths = [Path(line) for line in opened.read_text().splitlines()]
    assert [p for p in paths if p.is_relative_to(gated.resolve()) and p.suffix == ".tsv"]
    assert not [p for p in paths if p.is_relative_to(other.resolve())]
    if linked == "ancestry":
        assert result.exit_code != 0 and not (out / "manifest.json").exists()
        assert "LD panel changed" in str(result.exception), result.exception
        return
    assert result.exit_code == 0, (result.output, result.exception)
    digests = [
        json.loads((path / "manifest.json").read_text())["provenance"]["completion"]
        ["ld_panel_digest"] for path in (source, out / "dense")
    ]
    assert digests[0] == digests[1]


@pytest.mark.parametrize("mode", [["--plan"], []], ids=["plan", "write"])
def test_native_cpra_destination_inside_the_increment_is_refused_before_anything_is_made(
    completed_pair: tuple[Path, Path, Path, list[str]], mode: list[str],
) -> None:
    """ADR 0112 §1: DEST under a missing directory of the Increment is refused, by --plan
    and by the write, before any parent is made; neither input changes."""
    source, increment, record, references = completed_pair
    before = release_fingerprint(source), release_fingerprint(increment)
    destination = increment / "missing" / "spliced"
    result = CliRunner().invoke(app, [
        "splice-release", str(source), str(destination), *references, "--drop", "base-1",
        "--add", str(increment), "--source-record", str(record), *mode,
    ])
    assert result.exit_code == 1, result.output
    assert "lies inside the Increment" in result.output
    assert not (increment / "missing").exists()
    assert before == (release_fingerprint(source), release_fingerprint(increment))


def test_native_cpra_splice_restates_admission_for_current_membership(
    completed_pair: tuple[Path, Path, Path, list[str]], tmp_path: Path,
) -> None:
    """Each splice restates SOURCE's and the Increment's Admission counts for the
    Analyses it holds, for a drop, a drop with an add, and a drop of that. The answer
    proof is stood down: `test_native_cpra_add_writes_signed_overflow_and_proves_both_
    inputs` proves it, through the write and `--prove-only`."""
    source, increment, record, references = completed_pair
    with answer_proof_stood_down():
        _restates_admission(source, increment, record, references, tmp_path)


def _restates_admission(
    source: Path, increment: Path, record: Path, references: list[str], tmp_path: Path,
) -> None:
    original = release_fingerprint(source), release_fingerprint(increment)
    assert open_release(source).manifest.provenance["admission"]["dropped"]["ref_mismatch"] == 2
    assert open_release(increment).manifest.provenance["admission"]["dropped"]["ref_mismatch"] == 1
    assert (source / "admission-counts.json").read_bytes() == (
        tmp_path / "source.observed" / "admission-counts.json"
    ).read_bytes()
    assert (increment / "admission-counts.json").read_bytes() == (
        tmp_path / "increment.observed" / "admission-counts.json"
    ).read_bytes()
    for addition in ([], ["--add", str(increment), "--source-record", str(record)]):
        # `--plan` refuses, as the write does, without SOURCE's reference pair (ADR 0112 §1).
        unplanned = tmp_path / "unplanned"
        refused = CliRunner().invoke(app, ["splice-release", str(source), str(unplanned),
                                           "--drop", "base-1", *addition, "--plan"])
        assert refused.exit_code == 1, refused.output
        assert "requires --byte-genome and --dbsnp" in refused.output
        assert not unplanned.exists()
    for name, addition, count in (
        ("drop", [], 0),
        ("mixed", ["--add", str(increment), "--source-record", str(record)], 1),
    ):
        destination = tmp_path / name
        args = ["splice-release", str(source), str(destination), *references, "--drop", "base-1",
                *addition]
        receipt = json.loads(_cli(*args))
        assert receipt["validate"]["ok"]
        release = open_release(destination)
        for component in (release, release.dense_component()):
            assert component.manifest.provenance["admission"]["dropped"]["ref_mismatch"] == count
        records = json.loads((destination / "admission-counts.json").read_text())["analyses"]
        assert records == {
            **dict.fromkeys(("base-0", "base-2", "base-3"), {}),
            **({"added": {"ref_mismatch": 1}} if name == "mixed" else {}),
        }
    again = tmp_path / "successive-drop"
    _cli("splice-release", str(tmp_path / "mixed"), str(again), *references, "--drop", "added")
    assert open_release(again).manifest.provenance["admission"]["dropped"]["ref_mismatch"] == 0
    assert original == (release_fingerprint(source), release_fingerprint(increment))
    corrupt = tmp_path / "corrupt"
    shutil.copytree(source, corrupt)
    _refuses_bad_membership_inputs(corrupt, references, tmp_path / "unwritten")


def _refuses_bad_membership_inputs(source: Path, references: list[str], destination: Path) -> None:
    args = ["splice-release", str(source), str(destination), *references,
            "--drop", "base-1", "--plan"]
    summary = source / "admission-counts.json"
    payload = json.loads(summary.read_text())
    payload["analyses"]["other"] = payload["analyses"].pop("base-0")
    summary.write_text(json.dumps(payload))
    fault = CliRunner().invoke(app, args)
    assert fault.exit_code == 1
    assert "SHA-256 differs from the manifest Admission digest" in fault.output

    for component in (source, source / "dense"):
        manifest = component / "manifest.json"
        raw = json.loads(manifest.read_text())
        raw["provenance"]["admission_counts_sha256"] = compute_file_sha256(summary)
        manifest.write_text(json.dumps(raw))
    fault = CliRunner().invoke(app, args)
    assert fault.exit_code == 1 and "must name each current Analysis once" in fault.output

    summary.unlink()
    for component in (source, source / "dense"):
        manifest = component / "manifest.json"
        raw = json.loads(manifest.read_text())
        del raw["provenance"]["admission_counts_sha256"]
        manifest.write_text(json.dumps(raw))
    fault = CliRunner().invoke(app, args)
    assert fault.exit_code == 1
    assert "cannot establish Admission counts for the kept Analyses" in fault.output
    assert not destination.exists()
