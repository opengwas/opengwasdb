"""`opengwasdb to-cpra` (#518): a TSV in, the same TSV with CPRA, REF, ALT, effect_is_alt and
status out; the per-status summary on stderr and in `--json`.

The genome is the ogquery test genome; every cell is worked by hand.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest
from ogquery.genome import write_byte_genome
from typer.testing import CliRunner, Result

from opengwasdb.cli.main import app
from tests.cli_output import normalize_cli_output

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


#: The table below has the columns CHROM, pos, a1, a2; each case names one the table lacks.
_NAMED = "its columns are CHROM, pos, a1, a2. Name them with --chr-column"


def test_a_missing_column_refuses(tmp_path: Path, genome_path: Path) -> None:
    """The default names are not the table's."""
    table = _table(tmp_path / "in.tsv", ["CHROM", "pos", "a1", "a2"], [("1", "1", "A", "G")])
    result = _run(str(table), "--byte-genome", str(genome_path))
    assert result.exit_code == 1
    assert result.stderr.startswith("error: ")
    assert f"no column 'chr' (the chr column); {_NAMED}" in result.stderr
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
    assert result.exit_code == 1
    assert result.stderr == "error: the target genome declares 'GRCh37'; expected GRCh38\n"
    assert result.stdout == ""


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


def test_a_bad_row_after_a_chunk_reports_a_failure_on_stdout_mode(
    tmp_path: Path, genome_path: Path,
) -> None:
    table = _table(tmp_path / "in.tsv", rows=[*ROWS[:2], ("1", "x", "A", "G", "", "bad")])
    result = _run(str(table), "--byte-genome", str(genome_path), "--chunk-rows", "2",
                  "--ref-column", "REF", "--prefix", "aligned_")
    assert result.exit_code == 1
    assert result.stderr == f"error: {table}:4: position 'x' is not an integer\n"
    header, first, second = result.stdout.splitlines()
    assert header.endswith("\taligned_status")
    assert first.endswith("\t1:1:G:A\tG\tA\ttrue\tok")
    assert second.endswith("\t1:4:CA:C\tCA\tC\tfalse\tok")


def test_a_failed_tsv_publication_leaves_the_completed_summary(
    tmp_path: Path, genome_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The TSV's link fails after the summary is published, and so does its staging
    directory's cleanup: both are reported, and the summary stays."""
    table = _table(tmp_path / "in.tsv")
    out, summary = tmp_path / "out.tsv", tmp_path / "summary.json"
    link, rmdir = os.link, os.rmdir
    tsv_staging: Path | None = None

    def fail_tsv_link(source: Path, dest: Path) -> None:
        nonlocal tsv_staging
        if dest == out:
            assert json.loads(summary.read_text())["rows"] == len(ROWS)
            tsv_staging = source.parent
            raise PermissionError(errno.EACCES, "Permission denied")
        link(source, dest)

    def fail_staging_rmdir(path: str, *, dir_fd: int | None = None) -> None:
        if path == str(tsv_staging):
            raise OSError(errno.EIO, "Input/output error", path)
        rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "link", fail_tsv_link)
    monkeypatch.setattr(os, "rmdir", fail_staging_rmdir)
    result = _run(str(table), "--byte-genome", str(genome_path), "--output", str(out),
                  "--json", str(summary))
    assert result.exit_code == 1
    assert result.stdout == ""
    assert tsv_staging is not None
    assert set(tmp_path.iterdir()) == {table, summary, tsv_staging}
    assert json.loads(summary.read_text())["output"] == str(out)
    assert result.stderr == (
        f"error: could not publish {out}: Permission denied. "
        f"This run already published the JSON summary at {summary}. "
        "To retry, choose unused paths for --output and --json. Staging cleanup failed: "
        f"[Errno 5] Input/output error: '{tsv_staging}'\n"
    )


def test_named_outputs_must_resolve_to_different_destinations(
    tmp_path: Path, genome_path: Path,
) -> None:
    table = _table(tmp_path / "in.tsv")
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    result = _run(str(table), "--byte-genome", str(genome_path),
                  "--output", str(tmp_path / "aligned"), "--json", str(alias / "aligned"))
    assert result.exit_code != 0
    assert "--output and --json must name different destinations" in normalize_cli_output(result.output)
    assert set(tmp_path.iterdir()) == {table, alias}


