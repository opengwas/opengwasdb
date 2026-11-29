"""`opengwasdb to-cpra` (#518): a TSV in, the same TSV with CPRA, REF, ALT, effect_is_alt and
status out; the per-status summary on stderr and in `--json`.

The genome is the ogquery test genome; every cell is worked by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ogquery.genome import write_byte_genome
from typer.testing import CliRunner, Result

from opengwasdb.cli.main import app

#: Contig 1 by 1-based position: 1 G 2 A 3 T 4 C 5 A 6 A 7 A 8 A 9 G 10 T ... 28 T.
CONTIG_1 = "GATCAAAAGTCACACAGGTTACGTACGT"

HEADER = ["chr", "pos", "a1", "a2", "REF", "note"]
#: One row of each status (and the GRCh38-only ones).
ROWS = [
    ("1", "1", "A", "G", "", "ok"),
    ("chr1", "7", "AA", "A", "AA", "ok"),
    ("1", "1", "A", "G", "A", "ref_mismatch"),
    ("1", "1", "C", "T", "", "allele_not_reference"),
    ("1", "7", "AA", "A", "", "indel_unresolved"),
    ("1", "29", "A", "C", "", "off_sequence"),
    ("chrUn", "5", "A", "C", "", "contig_not_primary"),
    ("1", "5", "A", "N", "", "invalid_allele"),
]


@pytest.fixture(scope="module")
def genome_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_byte_genome(
        tmp_path_factory.mktemp("g") / "g.bytes", [("1", [CONTIG_1])],
        assembly="GRCh38", provenance={"source": "test_to_cpra_cli"},
    )


def _table(path: Path, header: list[str] = HEADER, rows: list[tuple[str, ...]] = ROWS) -> Path:
    path.write_text("\n".join("\t".join(r) for r in [tuple(header), *rows]) + "\n")
    return path


def _run(*args: str) -> Result:
    return CliRunner().invoke(app, ["to-cpra", *args])


def test_one_row_of_each_status(tmp_path: Path, genome_path: Path) -> None:
    table = _table(tmp_path / "in.tsv")
    result = _run(str(table), "--byte-genome", str(genome_path), "--ref-column", "REF",
                  "--json", str(tmp_path / "s.json"))
    assert result.exit_code == 0, result.output
    lines = [line.split("\t") for line in result.stdout.splitlines()]
    assert lines[0] == [*HEADER, "cpra", "ref", "alt", "effect_is_alt", "status"]
    got = {row[5]: row[6:] for row in lines[1:]}
    # The first two rows are both "ok" notes: they are rows 1 and 2.
    assert lines[1][6:] == ["1:1:G:A", "G", "A", "true", "ok"]
    assert lines[2][6:] == ["1:4:CA:C", "CA", "C", "false", "ok"]
    assert got["ref_mismatch"] == ["", "", "", "", "ref_mismatch"]
    for status in ("allele_not_reference", "indel_unresolved", "off_sequence",
                   "contig_not_primary", "invalid_allele"):
        assert got[status] == ["", "", "", "", status]
    expected = {"ok": 2, "ref_mismatch": 1, "allele_not_reference": 1, "indel_unresolved": 1,
                "off_sequence": 1, "contig_not_primary": 1, "invalid_allele": 1, "lift_failed": 0}
    summary = json.loads((tmp_path / "s.json").read_text())
    assert summary["status"] == expected
    assert summary["rows"] == 8 and summary["assembly"] == "GRCh38"
    for status, n in expected.items():
        assert any(status in line and str(n) in line for line in result.stderr.splitlines())


def test_the_columns_are_named_by_options(tmp_path: Path, genome_path: Path) -> None:
    table = _table(
        tmp_path / "in.tsv", ["CHROM", "BP", "EA", "OA"], [("1", "1", "A", "G")]
    )
    out = tmp_path / "out.tsv"
    result = _run(str(table), "--byte-genome", str(genome_path), "--chr-column", "CHROM",
                  "--pos-column", "BP", "--a1-column", "EA", "--a2-column", "OA",
                  "--output", str(out), "--prefix", "ogdb_")
    assert result.exit_code == 0, result.output
    assert out.read_text().splitlines() == [
        "CHROM\tBP\tEA\tOA\togdb_cpra\togdb_ref\togdb_alt\togdb_effect_is_alt\togdb_status",
        "1\t1\tA\tG\t1:1:G:A\tG\tA\ttrue\tok",
    ]
    # An existing output is never overwritten.
    again = _run(str(table), "--byte-genome", str(genome_path), "--chr-column", "CHROM",
                 "--pos-column", "BP", "--a1-column", "EA", "--a2-column", "OA",
                 "--output", str(out))
    assert again.exit_code != 0 and "never overwritten" in again.output


@pytest.mark.parametrize(
    ("options", "named"),
    [
        ([], "'chr'"),  # the default names are not the table's
        (["--chr-column", "chr", "--pos-column", "position"], "'position'"),
        (["--ref-column", "REF"], "'REF'"),
    ],
)
def test_a_missing_column_refuses(
    tmp_path: Path, genome_path: Path, options: list[str], named: str
) -> None:
    table = _table(tmp_path / "in.tsv", ["CHROM", "pos", "a1", "a2"], [("1", "1", "A", "G")])
    if options and options[0] == "--chr-column":
        options = ["--chr-column", "CHROM", *options[2:]]
    result = _run(str(table), "--byte-genome", str(genome_path), *options)
    assert result.exit_code == 1
    assert "error:" in result.stderr and (named in result.stderr or "'chr'" in result.stderr)
    assert result.stdout == ""


def test_a_bad_position_and_a_ragged_row_refuse(tmp_path: Path, genome_path: Path) -> None:
    bad = _table(tmp_path / "a.tsv", ["chr", "pos", "a1", "a2"], [("1", "x", "A", "G")])
    result = _run(str(bad), "--byte-genome", str(genome_path))
    assert result.exit_code == 1 and "a.tsv:2" in result.stderr
    ragged = tmp_path / "b.tsv"
    ragged.write_text("chr\tpos\ta1\ta2\n1\t1\tA\n")
    result = _run(str(ragged), "--byte-genome", str(genome_path))
    assert result.exit_code == 1 and "b.tsv:2" in result.stderr


def test_a_column_the_tool_adds_must_not_collide(tmp_path: Path, genome_path: Path) -> None:
    table = _table(tmp_path / "in.tsv", ["chr", "pos", "a1", "a2", "status"],
                   [("1", "1", "A", "G", "x")])
    result = _run(str(table), "--byte-genome", str(genome_path))
    assert result.exit_code == 1 and "--prefix" in result.stderr


def test_the_byte_genome_is_required_and_must_be_grch38(tmp_path: Path, genome_path: Path) -> None:
    table = _table(tmp_path / "in.tsv", ["chr", "pos", "a1", "a2"], [("1", "1", "A", "G")])
    assert _run(str(table)).exit_code == 2
    assert _run(str(table), "--byte-genome", str(tmp_path / "none")).exit_code == 1
    other = write_byte_genome(tmp_path / "o.bytes", [("1", [CONTIG_1])], assembly="GRCh37",
                              provenance={})
    result = _run(str(table), "--byte-genome", str(other))
    assert result.exit_code == 1 and "not GRCh38" in result.stderr


def test_grch37_lifts(tmp_path: Path, genome_path: Path) -> None:
    chain = tmp_path / "t.chain"
    chain.write_text("chain 1000 chr1 28 + 0 28 chr1 28 + 0 28 1\n28\n\n")
    table = _table(tmp_path / "in.tsv", ["chr", "pos", "a1", "a2"],
                   [("1", "1", "A", "G"), ("3", "1", "A", "G")])
    result = _run(str(table), "--byte-genome", str(genome_path), "--assembly", "GRCh37",
                  "--chain-file", str(chain))
    assert result.exit_code == 0, result.output
    rows = [line.split("\t") for line in result.stdout.splitlines()[1:]]
    assert [r[-1] for r in rows] == ["ok", "lift_failed"]
    assert rows[0][4:] == ["1:1:G:A", "G", "A", "true", "ok"]


def test_a_gzipped_table_is_read(tmp_path: Path, genome_path: Path) -> None:
    import gzip

    plain = _table(tmp_path / "in.tsv", ["chr", "pos", "a1", "a2"], [("1", "1", "A", "G")])
    zipped = tmp_path / "in.tsv.gz"
    zipped.write_bytes(gzip.compress(plain.read_bytes()))
    result = _run(str(zipped), "--byte-genome", str(genome_path))
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[1].split("\t")[4:] == ["1:1:G:A", "G", "A", "true", "ok"]


def test_the_ref_column_may_be_the_a2_column(tmp_path: Path, genome_path: Path) -> None:
    # A source's REF is its other allele: `ref` is a2 and the declaration both.
    table = _table(tmp_path / "in.tsv", ["chr", "pos", "alt", "ref"], [("1", "1", "A", "G")])
    result = _run(str(table), "--byte-genome", str(genome_path), "--a1-column", "alt",
                  "--a2-column", "ref", "--ref-column", "ref", "--prefix", "ogdb_")
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[1].split("\t")[4:] == ["1:1:G:A", "G", "A", "true", "ok"]
    # ... but one column cannot be both the chromosome and the position.
    clash = _run(str(table), "--byte-genome", str(genome_path), "--pos-column", "chr",
                 "--a1-column", "alt", "--a2-column", "ref")
    assert clash.exit_code == 1 and "two roles" in clash.stderr
