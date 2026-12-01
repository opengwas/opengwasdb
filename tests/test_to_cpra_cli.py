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
from ogquery.genome import ByteGenome, write_byte_genome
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


def _stderr_counts(stderr: str) -> dict[str, int]:
    """The summary's ``status  count`` lines, parsed whole: `10` is never `0`."""
    counts: dict[str, int] = {}
    for line in stderr.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            counts[parts[0]] = int(parts[1])
    return counts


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
    assert _stderr_counts(result.stderr) == expected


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


#: The table below has the columns CHROM, pos, a1, a2; each case names one the table lacks.
_NAMED = "its columns are CHROM, pos, a1, a2. Name them with --chr-column"


@pytest.mark.parametrize(
    ("options", "diagnostic"),
    [
        # the default names are not the table's
        ([], f"no column 'chr' (the chr column); {_NAMED}"),
        (["--chr-column", "CHROM", "--pos-column", "position"],
         f"no column 'position' (the pos column); {_NAMED}"),
        (["--chr-column", "CHROM", "--ref-column", "REF"],
         f"no column 'REF' (the ref column); {_NAMED}"),
        (["--pos-column", "position", "--ref-column", "REF"],
         f"no column 'chr' (the chr column), 'position' (the pos column), 'REF' (the ref "
         f"column); {_NAMED}"),
    ],
)
def test_a_missing_column_refuses(
    tmp_path: Path, genome_path: Path, options: list[str], diagnostic: str
) -> None:
    table = _table(tmp_path / "in.tsv", ["CHROM", "pos", "a1", "a2"], [("1", "1", "A", "G")])
    result = _run(str(table), "--byte-genome", str(genome_path), *options)
    assert result.exit_code == 1
    assert result.stderr.startswith("error: ")
    assert diagnostic in result.stderr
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


@pytest.mark.parametrize("token", ["", ".", "NA", "na", " . "])
def test_the_clis_missing_ref_tokens_declare_nothing(
    tmp_path: Path, genome_path: Path, token: str
) -> None:
    # A source table's empty, `.` and `NA` cells mean no REF: an indel then has no answer
    # and an SNV takes its REF from the genome. The library refuses `.` and `NA` (it takes
    # None or an empty string: tests/test_naming.py), so the CLI's reading is its own.
    table = _table(tmp_path / "in.tsv", ["chr", "pos", "a1", "a2", "REF"],
                   [("1", "1", "A", "G", token), ("1", "7", "AA", "A", token)])
    result = _run(str(table), "--byte-genome", str(genome_path), "--ref-column", "REF")
    assert result.exit_code == 0, result.output
    rows = [line.split("\t") for line in result.stdout.splitlines()[1:]]
    assert [r[-1] for r in rows] == ["ok", "indel_unresolved"]


def test_the_chunk_size_changes_nothing(tmp_path: Path, genome_path: Path) -> None:
    rows = [r[:5] for r in ROWS] * 5  # 40 rows, every status, in an order a chunk edge splits
    table = _table(tmp_path / "in.tsv", HEADER[:5], rows)
    outputs = {}
    summaries = {}
    for size in (1, 3, 7, 40, 1000):
        out = tmp_path / f"out{size}.tsv"
        result = _run(str(table), "--byte-genome", str(genome_path), "--ref-column", "REF",
                      "--chunk-rows", str(size), "--output", str(out))
        assert result.exit_code == 0, result.output
        outputs[size] = out.read_bytes()
        summaries[size] = _stderr_counts(result.stderr)
    assert len(set(outputs.values())) == 1
    assert len(outputs[1].splitlines()) == 41
    assert all(summary == summaries[1000] for summary in summaries.values())
    assert summaries[1000]["ok"] == 10 and summaries[1000]["lift_failed"] == 0
    assert sum(summaries[1000].values()) == 40


def test_a_bad_row_after_a_chunk_leaves_no_named_output(
    tmp_path: Path, genome_path: Path,
) -> None:
    table = _table(tmp_path / "in.tsv", rows=[*ROWS[:2], ("1", "x", "A", "G", "", "bad")])
    unrelated = tmp_path / ".to-cpra-unrelated"
    unrelated.write_text("someone else's work")
    before = set(tmp_path.iterdir())
    out = tmp_path / "out.tsv"
    summary = tmp_path / "summary.json"
    result = _run(str(table), "--byte-genome", str(genome_path), "--chunk-rows", "2",
                  "--output", str(out), "--json", str(summary))
    assert result.exit_code == 1
    assert result.stderr == f"error: {table}:4: position 'x' is not an integer\n"
    assert result.stdout == ""
    assert set(tmp_path.iterdir()) == before
    assert unrelated.read_text() == "someone else's work"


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


@pytest.mark.parametrize("destination", ["out.tsv", "summary.json"])
def test_a_concurrent_writer_keeps_its_destination(
    tmp_path: Path, genome_path: Path, monkeypatch: pytest.MonkeyPatch, destination: str,
) -> None:
    table = _table(tmp_path / "in.tsv")
    out, summary = tmp_path / "out.tsv", tmp_path / "summary.json"
    winner = tmp_path / destination
    open_genome = ByteGenome.open

    def open_after_competing_write(path: Path) -> ByteGenome:
        with winner.open("x") as handle:
            handle.write("another writer's result")
        return open_genome(path)

    monkeypatch.setattr(ByteGenome, "open", open_after_competing_write)
    result = _run(str(table), "--byte-genome", str(genome_path), "--output", str(out),
                  "--json", str(summary))
    assert result.exit_code == 1
    assert winner.read_text() == "another writer's result"
    expected_files = {table, winner}
    if winner == out:
        assert json.loads(summary.read_text())["rows"] == len(ROWS)
        expected_files.add(summary)
    assert set(tmp_path.iterdir()) == expected_files
    assert "never overwritten" in result.stderr


@pytest.mark.parametrize("cleanup_fails", [False, True], ids=["cleaned", "cleanup-fails"])
def test_a_failed_tsv_publication_leaves_the_completed_summary(
    tmp_path: Path, genome_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup_fails: bool,
) -> None:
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
    if cleanup_fails:
        monkeypatch.setattr(os, "rmdir", fail_staging_rmdir)
    result = _run(str(table), "--byte-genome", str(genome_path), "--output", str(out),
                  "--json", str(summary))
    assert result.exit_code == 1
    assert result.stdout == ""
    assert tsv_staging is not None
    expected_paths = {table, summary}
    cleanup_diagnostic = ""
    if cleanup_fails:
        expected_paths.add(tsv_staging)
        cleanup_diagnostic = (
            f" Staging cleanup failed: [Errno 5] Input/output error: '{tsv_staging}'"
        )
    assert set(tmp_path.iterdir()) == expected_paths
    assert json.loads(summary.read_text())["output"] == str(out)
    assert result.stderr == (
        f"error: could not publish {out}: Permission denied. "
        f"This run already published the JSON summary at {summary}. "
        f"To retry, choose unused paths for --output and --json.{cleanup_diagnostic}\n"
    )


@pytest.mark.parametrize("during_link", [False, True], ids=["old-rollback-window", "tsv-link"])
def test_a_competing_summary_replacement_is_preserved(
    tmp_path: Path, genome_path: Path, monkeypatch: pytest.MonkeyPatch, during_link: bool,
) -> None:
    table = _table(tmp_path / "in.tsv")
    out, summary = tmp_path / "out.tsv", tmp_path / "summary.json"
    replacement = tmp_path / "replacement.json"
    replacement.write_text('{"owner": "competing writer"}\n')
    link, lstat = os.link, Path.lstat

    def claim_tsv_before_link(source: Path, dest: Path) -> None:
        if dest == out:
            out.write_text("another writer's TSV")
            if during_link:
                replacement.replace(summary)
        link(source, dest)

    def replace_after_inode_check(path: Path) -> os.stat_result:
        stat = lstat(path)
        if path == summary and not during_link:
            # Yield the old inode, as if the competing writer ran just after lstat.
            replacement.replace(summary)
        return stat

    monkeypatch.setattr(os, "link", claim_tsv_before_link)
    monkeypatch.setattr(Path, "lstat", replace_after_inode_check)
    result = _run(str(table), "--byte-genome", str(genome_path), "--output", str(out),
                  "--json", str(summary))
    assert result.exit_code == 1
    # Without a public inode check the replacement has yet to move. Either writer's
    # complete summary must survive at the destination if it reached that path.
    actual = json.loads(summary.read_text())
    if replacement.is_file():
        assert actual["rows"] == len(ROWS)
    else:
        assert actual == {"owner": "competing writer"}
    assert out.read_text() == "another writer's TSV"


@pytest.mark.parametrize("destination", ["out.tsv", "summary.json"])
def test_a_dangling_destination_symlink_is_preserved(
    tmp_path: Path, genome_path: Path, destination: str,
) -> None:
    table = _table(tmp_path / "in.tsv")
    out, summary = tmp_path / "out.tsv", tmp_path / "summary.json"
    link, missing = tmp_path / destination, tmp_path / "missing-target"
    link.symlink_to(missing)
    result = _run(str(table), "--byte-genome", str(genome_path), "--output", str(out),
                  "--json", str(summary))
    assert result.exit_code != 0
    assert link.readlink() == missing
    assert set(tmp_path.iterdir()) == {table, link}
    assert "never overwritten" in result.output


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


def test_an_invalid_summary_destination_leaves_no_tsv(tmp_path: Path, genome_path: Path) -> None:
    table = _table(tmp_path / "in.tsv")
    summary = tmp_path / "missing-directory" / "summary.json"
    result = _run(str(table), "--byte-genome", str(genome_path),
                  "--output", str(tmp_path / "out.tsv"), "--json", str(summary))
    assert result.exit_code == 1
    assert "missing-directory" in result.stderr
    assert set(tmp_path.iterdir()) == {table}


def test_success_publishes_both_tsv_and_summary(tmp_path: Path, genome_path: Path) -> None:
    table = _table(tmp_path / "in.tsv")
    out, summary = tmp_path / "out.tsv", tmp_path / "summary.json"
    result = _run(str(table), "--byte-genome", str(genome_path), "--output", str(out),
                  "--json", str(summary), "--ref-column", "REF", "--prefix", "aligned_")
    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert out.read_text().splitlines()[1].endswith("\t1:1:G:A\tG\tA\ttrue\tok")
    assert json.loads(summary.read_text())["output"] == str(out)
    assert set(tmp_path.iterdir()) == {table, out, summary}
