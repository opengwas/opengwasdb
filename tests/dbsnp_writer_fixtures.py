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


def run_ragged_writer(
    args: list[str], genome: Path | None, table_root: Path, table: Path | None = None,
) -> None:
    """Exercise the real CLI with the matching naming input when the fixture is CPRA: the
    dbSNP table ``table``, else `dbsnp_writer_table`'s."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    if genome is not None:
        table = table or dbsnp_writer_table(table_root, genome)
        args += ["--byte-genome", str(genome), "--dbsnp", str(table)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


#: #543's cases: hg19 chr3 sites, each T/C at a GRCh38 `T` (the identity chain lifts chr3
#: onto itself), with the rsid its source carries and where this table places that rsid.
#: ``(hg19 position, source rsid, dropped as lift_rsid_disagrees)``.
LIFT_RSID_CASES = [
    (20_001, "rs9001", True),  # placed at 3:170001, 150,000 bp away
    (20_005, "rs9002", False),  # placed at 3:70005, 50,000 bp away
    (20_009, "rs9003", True),  # placed on chr1 alone
    (20_013, "rs9004", True),  # merged into rs9014, placed at 3:170013
    (20_017, "rs9050", True),  # listed, and dropped, at the dispute 3:170017:T:C alone
    (20_021, "rs9006", False),  # not in dbSNP
    (20_025, ".", False),  # no rsid
    (20_029, "rs9008", False),  # placed at its own site, as T/G
    (20_033, "rs9009", False),  # placed at its own CPRA
    (20_037, "rs9010", True),  # placed at 3:120037, exactly 100,000 bp away
    (20_041, "rs9011", False),  # placed at 3:120040, 99,999 bp away
    (20_045, "rs\u00b2", False),  # names no rs identifier: `rs` and a superscript two
    # rs9001 in Arabic-Indic digits: no rs identifier, so never read as the far rs9001
    (20_049, "rs\u0669\u0660\u0660\u0661", False),
    # More digits than any rsid has (4,301, past `int`'s string limit): no rs identifier
    (20_053, "rs" + "9" * 4_301, False),
]
#: dbSNP's records for them: ``(contig, position, rsid, REF, ALT)``, REF the genome's.
_LIFT_RSID_RECORDS = [
    ("NC_000001.11", 20_009, "rs9003", "T", "C"),
    ("NC_000003.12", 20_029, "rs9008", "T", "G"),
    ("NC_000003.12", 20_033, "rs9009", "T", "C"),
    ("NC_000003.12", 70_005, "rs9002", "T", "C"),
    ("NC_000003.12", 120_037, "rs9010", "T", "C"),
    ("NC_000003.12", 120_040, "rs9011", "A", "G"),
    ("NC_000003.12", 170_001, "rs9001", "T", "C"),
    ("NC_000003.12", 170_013, "rs9014", "T", "C"),
    ("NC_000003.12", 170_017, "rs9015", "T", "C"),
    ("NC_000003.12", 170_017, "rs9050", "T", "C"),
]


def lift_rsid_dbsnp(path: Path, genome: Path) -> Path:
    """A dbSNP table placing #543's rsids as `LIFT_RSID_CASES` says (on `primary_genome`,
    whose chr1 and chr3 read `T` at every position ``p`` with ``p - 1`` divisible by 4)."""
    path.mkdir()
    vcf = path / "dbsnp.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n##dbSNP_BUILD_ID=157\n##reference=GRCh38.p14\n"
        '##INFO=<ID=dbSNPBuildID,Number=1,Type=Integer,Description="First build">\n'
        "##contig=<ID=NC_000001.11>\n##contig=<ID=NC_000003.12>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        + "".join(
            f"{contig}\t{pos}\t{rsid}\t{ref}\t{alt}\t.\t.\tdbSNPBuildID=157\n"
            for contig, pos, rsid, ref, alt in _LIFT_RSID_RECORDS
        ),
        encoding="utf-8",
    )
    zipped = Path(pysam.tabix_index(str(vcf), preset="vcf"))
    merged = path / "merged.json.bz2"
    link = {"refsnp_id": "9004", "merged_snapshot_data": {"merged_into": ["9014"]}}
    merged.write_bytes(bz2.compress((json.dumps(link) + "\n").encode()))
    output = path / "table"
    derive_dbsnp_rsids(
        zipped, merged, genome, output, command="test", version="test", commit="test", workers=1
    )
    return output
