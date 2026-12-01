"""Small Stage A resources for writer and reader witnesses."""

from __future__ import annotations

import bz2
import json
from pathlib import Path

import pysam
import pytest
from ogquery.genome import write_byte_genome

from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.dbsnp import derive_dbsnp_rsids
from tests.cpra_genome import contig


def primary_genome(
    path: Path, *, changed: bool = False, chr2: str | bytes = "ACGT",
) -> Path:
    bases = contig()
    if changed:
        bases = "C" + bases[1:]
    return write_byte_genome(
        path,
        [
            ("1", [bases]), ("2", [chr2]), ("3", [contig()]),
            *((contig_name, ["ACGT"]) for contig_name in [*map(str, range(4, 23)), "X", "Y", "MT"]),
        ],
        assembly="GRCh38",
        provenance={"fixture": "dbsnp_writer"},
    )


def dbsnp_writer_table(
    path: Path, genome: Path, *, alias: int = 100, current: int = 10,
    include_study_sites: bool = True,
) -> Path:
    path.mkdir()
    vcf = path / "dbsnp.vcf"
    study_rows = (
        f"NC_000001.11\t100003\trs{current}\tT\tC,G\t.\t.\tdbSNPBuildID=157\n"
        "NC_000001.11\t100011\trs12\tC\tT\t.\t.\tdbSNPBuildID=157\n"
        "NC_000001.11\t100011\trs13\tC\tT\t.\t.\tdbSNPBuildID=157\n"
        "NC_000001.11\t100013\trs14\tC\tT\t.\t.\tdbSNPBuildID=157\n"
    )
    vcf.write_text(
        "##fileformat=VCFv4.2\n##dbSNP_BUILD_ID=157\n##reference=GRCh38.p14\n"
        '##INFO=<ID=dbSNPBuildID,Number=1,Type=Integer,Description="First build">\n'
        "##contig=<ID=NC_000001.11>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        + (study_rows if include_study_sites else "")
        + "NC_000001.11\t100016\trs16\tA\tG\t.\t.\tdbSNPBuildID=157\n",
        encoding="utf-8",
    )
    zipped = Path(pysam.tabix_index(str(vcf), preset="vcf"))
    merged = path / "merged.json.bz2"
    links = [
        {"refsnp_id": str(alias), "merged_snapshot_data": {"merged_into": [str(current)]}},
        {"refsnp_id": "116", "merged_snapshot_data": {"merged_into": ["16"]}},
        {"refsnp_id": "101", "merged_snapshot_data": {"merged_into": ["14"]}},
    ]
    merged.write_bytes(bz2.compress("".join(json.dumps(link) + "\n" for link in links).encode()))
    output = path / "table"
    derive_dbsnp_rsids(
        zipped, merged, genome, output, command="test", version="test", commit="test", workers=1
    )
    return output


def study_dbsnp(genome: Path) -> Path:
    """Derive the named study table once beside its immutable fixture Genome."""
    directory = genome.with_suffix(".test-dbsnp")
    table = directory / "table"
    if table.exists():
        return table
    return dbsnp_writer_table(directory, genome)


def assert_named_axis_validates(store: Path, genome: Path, table: Path) -> None:
    """Check the writer's exact relation and persisted indexes against both inputs."""
    result = validate_store(
        store, byte_genome=genome, dbsnp=table,
        rules=[
            "manifest.dbsnp", "variant_table.rsid_integer_index", "variant_table.rsid_alias_index",
            "variant_table.rsid_dbsnp",
        ],
    )
    assert result.ok and not result.skipped, result.findings


def run_ragged_writer(args: list[str], genome: Path | None, table_root: Path) -> None:
    """Exercise the real CLI with the matching naming input when the fixture is CPRA."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    if genome is not None:
        table = dbsnp_writer_table(table_root, genome)
        args += ["--byte-genome", str(genome), "--dbsnp", str(table)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")
