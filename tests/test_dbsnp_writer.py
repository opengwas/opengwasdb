"""Build a Hybrid against a real derived dbSNP table and read its shared axis."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.cpra_query import RsidAliasWarning
from ogquery.genome import ByteGenome
from ogquery.release import open_release
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.completion.genome import CompletionGenome
from opengwasdb.completion.naming import completion_dbsnp
from opengwasdb.layouts.hybrid import build as hybrid
from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for
from opengwasdb.store.open import RSID_ALIAS_FILES, RSID_INDEX_FILES
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.dbsnp import SNV_RSID, DbsnpError, DbsnpRsids
from opengwasdb.variants.dbsnp_build import BuildDbsnp
from opengwasdb.variants.reference import CPRA_MARKER
from tests.cli_output import normalize_cli_output
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.pass2_fixtures import write_vcf

_CPRAS = ["1:100003:T:C", "1:100003:T:G", "1:100009:G:A", "1:100011:C:T"]
_RULES = (
    "hybrid.component", "manifest.dbsnp", "variant_table.ref_alt",
    "variant_table.indel_left_aligned", "variant_table.rsid_integer_index",
    "variant_table.rsid_alias_index", "variant_table.rsid_dbsnp",
)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path, Path]:
    work = tmp_path_factory.mktemp("dbsnp-writer")
    genome = primary_genome(work / "genome.bytes")
    table = dbsnp_writer_table(work / "dbsnp", genome)
    source = write_vcf(work / "observed.vcf", [
        ("1", 100_003, "T", "C", 0.4, 0.1, 0.2),
        ("1", 100_003, "T", "G", -0.5, 0.1, 0.2),
        ("1", 100_009, "G", "A", 0.3, 0.1, 0.7),
        ("1", 100_011, "C", "T", -0.3, 0.1, 0.2),
    ])
    original = source.read_text(encoding="utf-8")
    for i, cpra in enumerate(_CPRAS):
        chromosome, position, ref, alt = cpra.split(":")
        old = f"{chromosome}\t{position}\t.\t{ref}\t{alt}\t"
        assert original.count(old) == 1
        original = original.replace(old, f"{chromosome}\t{position}\trs{900+i}\t{ref}\t{alt}\t")
    source.write_text(original, encoding="utf-8")
    manifest = work / "analyses.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_reader_capability\tsource_assembly\n"
        f"trait\t{source}\ttrait\t10000\tsd\tdeclared_standardised\topengwasdb.gwas-vcf\thg38\n",
        encoding="utf-8",
    )
    panel = work / "panel.txt"
    panel.write_text(CPRA_MARKER + "\n".join(_CPRAS[:3]) + "\n", encoding="utf-8")
    found = DbsnpRsids(table).lookup(_CPRAS)
    # 1:100011:C:T is given rs12 and rs13: the lowest names it (ADR 0110 §1).
    assert found.rsid.tolist() == [10, 10, 0, 12]
    assert found.disputed.tolist() == [False, False, False, True]
    return genome, manifest, panel, table


def _build_args(target: Path, manifest: Path, panel: Path, genome: Path) -> list[str]:
    return [
        "build-hybrid", str(manifest), str(target), "--variant-reference", str(panel),
        "--byte-genome", str(genome), "--store-id", "test", "--release-id", "stage-b",
        "--admission-record", str(target.with_suffix(".admission")),
    ]


def _manifest(path: Path) -> dict[str, Any]:
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def named_source(
    tmp_path_factory: pytest.TempPathFactory, inputs: tuple[Path, Path, Path, Path],
) -> Path:
    genome, manifest, panel, table = inputs
    target = tmp_path_factory.mktemp("named-source") / "hybrid.opengwasdb"
    args = _build_args(target, manifest, panel, genome)
    result = CliRunner().invoke(app, [*args, "--dbsnp", str(table)])
    assert result.exit_code == 0, (result.output, result.exception)
    return target


def test_hybrid_writes_names_from_derived_dbsnp_on_shared_axis(
    named_source: Path, inputs: tuple[Path, Path, Path, Path],
) -> None:
    genome, _manifest_path, _panel, table = inputs
    target = named_source
    metadata = _manifest(target)
    assert metadata["format_version"] == "0.4.0"
    dense = target / "dense"
    assert "dbsnp" not in _manifest(dense)["provenance"]
    with gzip.open(target / "variants.tsv.gz", "rt", encoding="utf-8") as stream:
        rows = [line.rstrip("\n").split("\t") for line in stream][1:]
    assert [row[5] for row in rows] == _CPRAS
    assert [row[6] for row in rows] == ["rs10", "rs10", ".", "rs12"]
    sidecars = {
        RSID_INDEX_FILES[0]: ("<u4", [10, 10, 12]),
        RSID_INDEX_FILES[1]: ("<i4", [0, 1, 3]),
        RSID_ALIAS_FILES[0]: ("<u4", [100]),
        RSID_ALIAS_FILES[1]: ("<u4", [10]),
    }
    for filename, (dtype, expected) in sidecars.items():
        actual = np.load(target / filename)
        assert actual.dtype.str == dtype
        assert actual.tolist() == expected
        assert not (dense / filename).exists()

    recorded = metadata["provenance"]["dbsnp"]
    assert recorded["build"] == "157"
    assert recorded["reference"] == "GRCh38.p14"
    assert recorded["variants"] == {"named": 3, "absent": 1, "disputed": 1}
    assert recorded["aliases"] == 1
    reference = metadata["cpra_normal_form"]["sequence"]
    assert recorded["table"]["sequence_digest"] == reference["digest"]
    dbsnp_snapshot = DbsnpRsids(table).provenance["dbsnp"]
    for role in ("vcf", "merged"):
        assert recorded[role]["name"] == Path(dbsnp_snapshot[role]["path"]).name
        for key in ("bytes", "md5", "sha256"):
            assert recorded[role][key] == dbsnp_snapshot[role][key]

    with open_release(target).query() as query:
        direct = query.variants(["rs10"])
        with pytest.warns(RsidAliasWarning, match="identifier=rs100 rsid=rs10"):
            alias = query.variants(["rs100"])
        disputed = query.variants(["rs12"])
        # rs13, dropped at the CPRA rs12 names, is no name and no alias: it finds nothing.
        assert query.variants(["rs13", "rs14", "rs101", "rs900", "rs902"]) == {}
    assert [(row["cpra"], row["rsid"]) for row in disputed.values()] == [(_CPRAS[3], "rs12")]
    assert alias == direct
    assert [(row["cpra"], row["rsid"]) for row in direct.values()] == [
        (key, "rs10") for key in _CPRAS[:2]
    ]

    checked = validate_store(target, rules=list(_RULES), byte_genome=genome, dbsnp=table)
    assert checked.ok, checked.findings
    assert not checked.skipped, checked.findings


def test_hybrid_cli_refuses_missing_dbsnp_before_reading_source(
    tmp_path: Path, inputs: tuple[Path, Path, Path, Path],
) -> None:
    genome, _manifest_path, panel, _table = inputs
    target = tmp_path / "refused.opengwasdb"
    args = _build_args(target, tmp_path / "absent.tsv", panel, genome)
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    message = normalize_cli_output(result.output)
    assert "--dbsnp" in message and "absent.tsv" not in message
    assert not list(tmp_path.iterdir())


def test_hybrid_refuses_a_table_derived_on_another_sequence_before_a_source(
    tmp_path: Path, inputs: tuple[Path, Path, Path, Path],
) -> None:
    original, _manifest, panel, table = inputs
    genome = primary_genome(tmp_path / "wrong.bytes", changed=True)
    target = tmp_path / "refused.opengwasdb"
    with ByteGenome.open(original) as left, ByteGenome.open(genome) as right:
        table_digest, supplied_digest = left.digest(), right.digest()
    assert table_digest != supplied_digest
    with pytest.raises(DbsnpError, match="Byte Genome sequence digest") as raised:
        hybrid.build_hybrid_from_vcf_manifest(
            tmp_path / "absent.tsv", target, variant_reference=panel, byte_genome=genome,
            dbsnp=table, store_id="test", release_id="stage-b",
        )
    assert table_digest in str(raised.value) and supplied_digest in str(raised.value)
    assert not target.exists()
    assert not checkpoint_dir_for(target).exists()


@pytest.mark.parametrize(("role", "changes"), [
    ("vcf", {"current": 15}), ("merged", {"alias": 102}),
])
def test_completion_dbsnp_admission_compares_the_source_file_hashes(
    tmp_path: Path, inputs: tuple[Path, Path, Path, Path],
    named_source: Path, role: str, changes: dict[str, int],
) -> None:
    genome, _manifest_path, _panel, table = inputs
    source = _manifest(named_source)["provenance"]
    sequence_digest = source["reference_sequence"]["digest"]
    same = BuildDbsnp.open(table, sequence_digest=sequence_digest, source_provenance=source)
    assert same.identity[role]["sha256"] == source["dbsnp"][role]["sha256"]

    foreign = dbsnp_writer_table(tmp_path / "foreign", genome, **changes)
    different = BuildDbsnp.open(foreign, sequence_digest=sequence_digest)
    expected = source["dbsnp"][role]["sha256"]
    found = different.identity[role]["sha256"]
    assert expected != found
    with pytest.raises(DbsnpError, match=f"{role} SHA-256") as raised:
        BuildDbsnp.open(foreign, sequence_digest=sequence_digest, source_provenance=source)
    assert expected in str(raised.value) and found in str(raised.value)


def _interrupted_build(
    args: list[str], target: Path, monkeypatch: pytest.MonkeyPatch,
) -> Path:
    def stop(*_args: object) -> None:
        raise OSError("synthetic interruption before writing the shared axis")

    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "_write_shared_metadata", stop)
        result = CliRunner().invoke(app, [*args, "--checkpoint"])
        assert isinstance(result.exception, OSError)
    checkpoint = checkpoint_dir_for(target)
    assert (checkpoint / "staged").is_dir()
    return checkpoint


def test_resuming_hybrid_refuses_a_moved_mtime_and_a_replaced_table_before_adopting_the_stage(
    tmp_path: Path, inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    genome, manifest, panel, table = inputs
    copied = tmp_path / "dbsnp-copy"
    shutil.copytree(table, copied)
    target = tmp_path / "resumed.opengwasdb"
    args = [*_build_args(target, manifest, panel, genome), "--dbsnp", str(copied)]

    checkpoint = _interrupted_build(args, target, monkeypatch)
    assert not target.exists()

    payload = copied / SNV_RSID
    stat = payload.stat()
    before = payload.read_bytes()
    # The file's mtime moved (#536: the table is identified by size and mtime, and the
    # SHA-256 derivation recorded, not re-hashed).
    os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    with pytest.raises((ValueError, DbsnpError), match=rf"{SNV_RSID} mtime_ns is"):
        hybrid.resume_hybrid_build(checkpoint)
    assert checkpoint.is_dir() and not target.exists()

    # A different table at the same path, every receipt of it consistent: its recorded
    # SHA-256 differs from the one the checkpoint pinned.
    changed = bytearray(before)
    changed[-1] ^= 1
    payload.write_bytes(changed)
    receipt = json.loads((copied / "provenance.json").read_text())
    receipt["outputs"][SNV_RSID]["sha256"] = hashlib.sha256(changed).hexdigest()
    receipt["outputs"][SNV_RSID]["mtime_ns"] = payload.stat().st_mtime_ns
    (copied / "provenance.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=r"different dbsnp/(provenance\.json|snv_rsid\.npy) "):
        hybrid.resume_hybrid_build(checkpoint)
    assert checkpoint.is_dir() and not target.exists()

    (copied / "provenance.json").write_bytes((table / "provenance.json").read_bytes())
    original = (table / "provenance.json").stat()
    os.utime(copied / "provenance.json", ns=(original.st_atime_ns, original.st_mtime_ns))
    payload.write_bytes(before)
    os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    result = CliRunner().invoke(app, [*args, "--resume"])
    assert result.exit_code == 0, (result.output, result.exception)
    named = _manifest(target)["provenance"]["dbsnp"]["variants"]
    assert named == {"named": 3, "absent": 1, "disputed": 1}
    assert not checkpoint.exists()


def _table_version(version: object) -> Any:
    def edit(source: dict[str, Any]) -> None:
        if version is None:
            del source["dbsnp"]["table"]["format_version"]
        else:
            source["dbsnp"]["table"]["format_version"] = version

    return edit


def _dbsnp_build(build: str) -> Any:
    def edit(source: dict[str, Any]) -> None:
        source["dbsnp"]["build"] = build

    return edit


@pytest.mark.parametrize("entry", ["completion", "increment"])
@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_dbsnp_build("158"), "build is '157'.*names '158'"),
        # A Store named from a version-1 table (`cpra-rsids-v3`, disputes withheld), or one
        # recording no version, is not completed or extended with a version-2 table.
        (_table_version(1), "format_version 2, but the source Store was named from "
                            "format_version 1"),
        (_table_version(None), "format_version 2, but the source Store was named from "
                               "format_version none"),
        # Equal to 2 in Python, and not a JSON integer: not a version.
        (_table_version(2.0), "format_version 2, but the source Store was named from "
                              "format_version 2.0"),
    ],
    ids=["build", "version-1", "no-version", "version-2.0"],
)
def test_completion_dbsnp_admission_refuses_changed_build_metadata(
    inputs: tuple[Path, Path, Path, Path], named_source: Path, entry: str, edit: Any,
    message: str,
) -> None:
    """Reference Completion (`completion_dbsnp`) and a Hybrid Increment (`BuildDbsnp.open`
    with its target's provenance, as `build-hybrid --increment-of` opens it) both hold the
    table to the identity the source Store recorded, its table version included."""
    _genome, _manifest_path, _panel, table = inputs
    source = _manifest(named_source)["provenance"]
    assert source["dbsnp"]["build"] == "157"
    assert source["dbsnp"]["table"]["format_version"] == 2
    digest = source["reference_sequence"]["digest"]
    changed = json.loads(json.dumps(source))
    edit(changed)
    assert json.dumps(changed) != json.dumps(source)  # as JSON: 2.0 == 2 in Python

    recorded = StoreManifest.from_dict(_manifest(named_source))

    def admit(provenance: dict[str, Any]) -> BuildDbsnp | None:
        if entry == "completion":
            with ByteGenome.open(_genome) as handle:
                genome = CompletionGenome(handle, _genome, digest)
                manifest = replace(recorded, provenance=provenance)
                return completion_dbsnp(manifest, genome, table, layout="Hybrid")
        return BuildDbsnp.open(table, sequence_digest=digest, source_provenance=provenance)

    assert admit(source) is not None
    with pytest.raises(DbsnpError, match=message):
        admit(changed)


def test_hybrid_library_refuses_missing_dbsnp_before_reading_source(
    tmp_path: Path, inputs: tuple[Path, Path, Path, Path],
) -> None:
    genome, _manifest_path, panel, _table = inputs
    target = tmp_path / "refused.opengwasdb"
    with pytest.raises(DbsnpError, match="requires --dbsnp"):
        hybrid.build_hybrid_from_vcf_manifest(
            tmp_path / "absent.tsv", target, variant_reference=panel, byte_genome=genome,
            store_id="test", release_id="stage-b", checkpoint=True,
        )
    assert not list(tmp_path.iterdir())


def test_resume_refuses_pre_dbsnp_cpra_checkpoint_before_mutation(
    tmp_path: Path, inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    genome, manifest, panel, table = inputs
    target = tmp_path / "s.opengwasdb"
    target.mkdir()
    marker = target / "previous"
    marker.write_bytes(b"the previous destination")
    args = _build_args(target, manifest, panel, genome)
    checkpoint = _interrupted_build(
        [*args, "--dbsnp", str(table), "--overwrite"], target, monkeypatch,
    )
    path = checkpoint / "build_params.json"
    params = json.loads(path.read_text(encoding="utf-8"))
    assert params.pop("dbsnp") == str(table)
    params["inputs"] = {
        key: frozen for key, frozen in params["inputs"].items() if not key.startswith("dbsnp/")
    }
    path.write_text(json.dumps(params), encoding="utf-8")
    before = {file: file.read_bytes() for file in checkpoint.rglob("*") if file.is_file()}
    assert len(before) > 1
    with pytest.raises(DbsnpError, match="requires --dbsnp"):
        hybrid.resume_hybrid_build(checkpoint)
    assert {file: file.read_bytes() for file in checkpoint.rglob("*") if file.is_file()} == before
    assert list(target.iterdir()) == [marker]
    assert marker.read_bytes() == b"the previous destination"


def test_resume_accepts_legacy_hybrid_checkpoint_without_dbsnp(
    tmp_path: Path, inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _genome, manifest, _panel, _table = inputs
    panel = tmp_path / "legacy-panel.txt"
    panel.write_text("1:100003:C:T\n1:100003:G:T\n1:100009:A:G\n", encoding="utf-8")
    target = tmp_path / "legacy.opengwasdb"
    args = [
        "build-hybrid", str(manifest), str(target), "--variant-reference", str(panel),
        "--store-id", "legacy", "--release-id", "legacy",
        "--admission-record", str(target.with_suffix(".admission")),
    ]
    checkpoint = _interrupted_build(args, target, monkeypatch)
    path = checkpoint / "build_params.json"
    params = json.loads(path.read_text(encoding="utf-8"))
    assert params.pop("dbsnp") is None
    path.write_text(json.dumps(params), encoding="utf-8")
    hybrid.resume_hybrid_build(checkpoint)
    release = _manifest(target)
    # A 0.3-series Hybrid root carries its collision record: 0.3.1 (#522, spec §2c).
    assert release["format_version"] == "0.3.1"
    assert "dbsnp" not in release["provenance"]
    assert not checkpoint.exists()
