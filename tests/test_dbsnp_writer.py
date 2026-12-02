"""Build a Hybrid against a real derived dbSNP table and read its shared axis."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from ogquery.genome import ByteGenome
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.completion.genome import CompletionGenome
from opengwasdb.completion.naming import completion_dbsnp
from opengwasdb.layouts.hybrid import build as hybrid
from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.variants.dbsnp import DbsnpError, DbsnpRsids
from opengwasdb.variants.dbsnp_build import BuildDbsnp
from opengwasdb.variants.reference import CPRA_MARKER
from tests.cli_output import normalize_cli_output
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.pass2_fixtures import write_vcf

_CPRAS = ["1:100003:T:C", "1:100003:T:G", "1:100009:G:A", "1:100011:C:T"]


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
