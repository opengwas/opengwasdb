"""Dense writers use one derived dbSNP table for the exact stored CPRA axis (#524)."""

from pathlib import Path
from typing import Any

import pytest
from ogquery.cpra_query import RsidAliasWarning
from ogquery.release import open_release
from typer.testing import CliRunner

from opengwasdb.build.observed import build_dense_observed_from_manifest
from opengwasdb.cli.main import app
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.dbsnp import DbsnpError
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp
from tests.test_cpra_build_dense import _manifest


@pytest.mark.parametrize(("build", "options"), [
    (build_dense_observed_from_manifest, {"reference_assembly": "GRCh38"}),
    (build_dense_from_vcf_manifest, {}),
])
@pytest.mark.parametrize("wrong_sequence", [False, True])
def test_dense_build_refuses_incompatible_dbsnp_before_reading_sources(
    build: Any, options: dict[str, str], wrong_sequence: bool, tmp_path: Path,
) -> None:
    dst = tmp_path / "previous"
    dst.mkdir()
    marker = dst / "old"
    marker.write_bytes(b"keep the original")
    genome = primary_genome(tmp_path / "genome.bytes")
    table = None
    if wrong_sequence:
        table = study_dbsnp(primary_genome(tmp_path / "other.bytes", changed=True))

    with pytest.raises(DbsnpError, match="sequence digest" if wrong_sequence else "--dbsnp"):
        build(
            tmp_path / "absent.tsv", dst, store_id="dense", release_id="new",
            overwrite=True, byte_genome=genome, dbsnp=table, **options,
        )

    assert list(dst.iterdir()) == [marker] and marker.read_bytes() == b"keep the original"


def test_tsv_cli_writes_dbsnp_names_and_names_a_dispute_by_its_lowest(tmp_path: Path) -> None:
    genome = primary_genome(tmp_path / "genome.bytes")
    table = study_dbsnp(genome)
    dst = tmp_path / "dense"
    result = CliRunner().invoke(app, [
        "build-dense", str(dst), "--manifest", str(_manifest(tmp_path)),
        "--store-id", "dense", "--release-id", "named", "--reference-assembly", "GRCh38",
        "--admission-record", str(tmp_path / "admission"), "--byte-genome", str(genome),
        "--dbsnp", str(table),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    release = open_release(dst)
    assert release.manifest.provenance["dbsnp"]["variants"] == {
        "named": 3, "absent": 2, "disputed": 0,
    }
    with release.query() as query:
        with pytest.warns(RsidAliasWarning, match="identifier=rs100 rsid=rs10"):
            assert list(query.variants(["rs100"]).values())[0]["cpra"] == "1:100003:T:C"
        assert [r["rsid"] for r in query.variants(["rs12"]).values()] == ["rs12"]
        assert not query.variants(["rs13"])
    verdict = validate_store(dst, byte_genome=genome, dbsnp=table)
    assert verdict.ok, verdict.errors
    assert "variant_table.rsid_dbsnp" not in verdict.skipped
