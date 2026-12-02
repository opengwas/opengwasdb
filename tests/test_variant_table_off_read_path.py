"""On format 0.3.0 the Store Reader never reads `variants.tsv.gz` (#469).

A 0.2 release names a row's rsID, and answers `variants_table()`, from its BGZF Variant
Table, which loads pysam. From 0.3.0 the sidecars answer: the ALID sidecar names each
row, its ALID spells the chromosome, position and alleles, and the rsID index, inverted,
names its rsID (`opengwasdb.store_reader.rsid_index`). The table ships as a convenience.

The fixture -- the one-source Ragged release (`one_source_releases`) -- is given rsIDs
that plant each case a row can be in (`PLANTED`): a row naming none, two rows naming one
rsID, and a row whose cell names several, as a GWAS-VCF `ID` column can. Its 0.3.0 form
must answer `variants_table()` and resolved rows exactly as its 0.2.3 form
(`format_0_2_3.as_0_2_3`) does, column by column. In a fresh interpreter, with the table
and its `.tbi` unreadable, the `query-*` commands answer on 0.3.0 without importing pysam.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from format_0_2_3 import as_0_2_3, components
from rsid_releases import rsid_names, with_rsids
from variant_info_answers import answers

from opengwasdb.query import query_store
from opengwasdb.store_reader.rsid_index import MalformedRsidIndex, MissingRsidIndex, RsidIndex
from opengwasdb.validation import validate_store

#: The rsID cell planted at each of a release's first four rows; every later row `i`
#: names ``rs{1000 + i}``. Row 0 names none (``None``, the table's ``.``).
PLANTED = (None, "rs77", "rs77", "rs11;rs12")

FIXTURE = "one_source_ragged"


@pytest.fixture(scope="module")
def planted(
    range_releases: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, tuple[Path, Path]]:
    """The fixture, planted (`PLANTED`), as ``(0.3.0, its 0.2.3 form)``. Never written to."""
    root = tmp_path_factory.mktemp("planted")
    current = Path(shutil.copytree(range_releases["ragged"], root / "0.3.0"))
    with_rsids(current, planted=PLANTED)
    legacy = as_0_2_3(Path(shutil.copytree(current, root / "0.2.3")))
    return {FIXTURE: (current, legacy)}


def test_the_fixture_plants_each_case_a_row_can_be_in(planted):
    """A row naming no rsID, two naming one, one naming several: in the 0.2.3 table,
    and in rows the resolved answers reach."""
    _, legacy = planted[FIXTURE]
    with query_store(legacy) as q:
        table = q.variants_table()
    alids = [table[key]["alid"] for key in sorted(table)]
    rsids = [table[key]["rsid"] for key in sorted(table)]
    assert rsids[: len(PLANTED)] == list(PLANTED)
    expected = rsid_names(alids, PLANTED)
    assert rsids == [expected.get(alid) for alid in alids]
    resolved = answers(legacy)
    assert resolved["top_hits"] and resolved["lookup"], "an empty answer would compare nothing"
    reached = {
        row["rsid"]
        for shape, rows in resolved.items()
        if shape != "variants_table"
        for row in rows
    }
    assert {"'.'", "'rs77'", "'rs11;rs12'"} <= reached, reached


def test_0_3_0_answers_the_variant_table_and_resolved_rows_as_0_2_3(planted):
    current, legacy = planted[FIXTURE]
    ours, theirs = answers(current), answers(legacy)
    assert ours.keys() == theirs.keys()
    for shape in theirs:
        assert ours[shape] == theirs[shape], shape
    assert len(ours["variants_table"]) >= len(PLANTED)


def _unreadable_tables(release: Path) -> list[Path]:
    """Make every component's `variants.tsv.gz` and `.tbi` unreadable; return them. A
    0.3.0 Hybrid's Dense Component carries neither (#472): it reads the shared table's."""
    locked = []
    for directory in components(release):
        for name in ("variants.tsv.gz", "variants.tsv.gz.tbi"):
            path = directory / name
            if directory.name == "dense" and directory != release:
                assert not path.exists(), path
                continue
            assert path.exists(), path
            path.chmod(0)
            locked.append(path)
    return locked


def _run_unreadable(release: Path, argv: list[str]) -> subprocess.CompletedProcess[str]:
    """Run `argv` in a fresh interpreter with every Variant Table of `release` unreadable."""
    locked = _unreadable_tables(release)
    with pytest.raises(PermissionError):
        locked[0].open("rb")  # the subprocess cannot read the table either
    try:
        return subprocess.run([sys.executable, *argv], capture_output=True, text=True)
    finally:
        for path in locked:
            path.chmod(0o644)


CLI = r"""
import contextlib, io, json, sys
from opengwasdb.cli.main import app

out = {}
for argv in json.loads(sys.argv[1]):
    written = io.StringIO()
    with contextlib.redirect_stdout(written):
        try:
            app(argv, prog_name="opengwasdb")
        except SystemExit as exit:
            code = exit.code or 0
        else:
            code = 0
    out[argv[0]] = {"code": code, "stdout": written.getvalue()}
HEAVY = ("pysam", "sqlite3", "pandas", "scipy")
print(json.dumps({"answers": out, "loaded": [m for m in HEAVY if m in sys.modules]}))
"""


def test_every_cli_query_on_0_3_0_reads_no_variant_table_and_no_pysam(planted, tmp_path: Path):
    """`opengwasdb query-*` loads no pysam on 0.3.0: Reference Completion's modules, which
    do, are imported by the `complete-*` commands alone. Nor sqlite3, pandas or scipy,
    which the builders, resolvers, validation and `overview.html` load: each command
    imports those on use (#450). The five commands run in one fresh interpreter, which
    loads nothing a command could have loaded for another."""
    release = Path(shutil.copytree(planted[FIXTURE][0], tmp_path / FIXTURE))
    with query_store(release) as q:
        table = q.variants_table()
        analysis_id = q.analyses_table()[0]["analysis_id"]
    first, last = table[0], table[len(table) - 1]
    asked = {
        "query-phewas": [first["alid"]],
        "query-range-phewas": [first["chromosome"], "1", "500000000"],
        "query-analysis": [analysis_id],
        "query-lookup": [f"{first['alid']},rs77,{last['alid']}", analysis_id],
        "query-top-hits": ["--threshold", "5e-4"],  # a stored tier: every layout answers (#483)
    }
    argvs = [[command, str(release), *args, "--variant-info"] for command, args in asked.items()]
    out = _run_unreadable(release, ["-c", CLI, json.dumps(argvs)])
    assert out.returncode == 0, out.stderr[-3000:]
    found = json.loads(out.stdout)
    assert found["answers"].keys() == asked.keys()
    for command, answer in found["answers"].items():
        assert answer["code"] == 0, (command, out.stderr[-3000:])
        assert answer["stdout"].count("\n") > 1, (command, "a query that answered nothing")
    assert "\trs77\t" in found["answers"]["query-lookup"]["stdout"], "the planted rsID"
    assert found["loaded"] == [], "a 0.3.0 CLI query loaded pysam, sqlite3, pandas or scipy"


def test_a_0_3_0_release_without_its_rsid_index_is_refused(planted, tmp_path: Path):
    """On 0.3.0 the rsID index is how a row's rsID is named: without it every row would
    read as naming none, so the release is refused, not read."""
    release = Path(shutil.copytree(planted[FIXTURE][0], tmp_path / "release"))
    (release / "variant_rsid_rows.npy").unlink()
    with pytest.raises(MissingRsidIndex, match="variant_rsid_rows.npy"):
        query_store(release)


def _index(names: list[str | None]) -> RsidIndex:
    """The rsID index a writer would make of one name (or none) per row."""
    named = [(name, row) for row, name in enumerate(names) if name is not None]
    keys = np.array([name for name, _ in named], dtype="|S24")
    rows = np.array([row for _, row in named], dtype="int32")
    order = np.argsort(keys, kind="stable")
    return RsidIndex(keys[order], rows[order])


def test_scanned_and_inverted_rows_name_the_same_rsids():
    asked = [0, 7, 7, 3]
    names = [None if i % 7 == 0 else f"rs{i % 13}" for i in range(200)]
    expected = [names[i] for i in asked]
    assert _index(names).rsids(np.array(asked), 200).tolist() == expected
    inverted = _index(names)
    inverted.rsids(np.arange(200), 200)  # past `_SCANNED_ROWS`: inverts, and keeps it
    assert inverted.inverted
    assert inverted.rsids(np.array(asked), 200).tolist() == expected


def test_an_index_naming_a_row_twice_is_refused():
    width = 200  # past `_SCANNED_ROWS`: the inverting path
    index = RsidIndex(np.array([b"rs1", b"rs2"], dtype="|S24"), np.array([4, 4], dtype="int32"))
    with pytest.raises(MalformedRsidIndex, match="row 4 twice"):
        index.rsids((np.arange(width) + 4) % 200, 200)


def _swap_two_rows_names(release: Path) -> None:
    """Swap the rows of the first two distinct rsIDs in the release's rsID index, so
    every rsID still counts once and two rows are named by each other's rsID."""
    names = np.load(release / "variant_rsid_bytes.npy")
    rows = np.load(release / "variant_rsid_rows.npy")
    first, second = 0, int(np.flatnonzero(names != names[0])[0])
    rows[[first, second]] = rows[[second, first]]
    np.save(release / "variant_rsid_rows.npy", rows)


def test_an_rsid_index_naming_rows_otherwise_than_the_table_fails_on_0_3_0(
    planted, tmp_path: Path
):
    """The index still holds one entry per rsID in the table, so `rsid_index`, which
    counts them, passes; on 0.3.0, which names rows from the index, `rsid_rows` fails."""
    release = Path(shutil.copytree(planted[FIXTURE][0], tmp_path / "r"))
    assert validate_store(release).ok
    _swap_two_rows_names(release)

    result = validate_store(release)

    assert result.failed() == {"variant_table.rsid_rows"}, result.errors
    [error] = result.errors
    assert "the rsID index names 2 row(s) otherwise than variants.tsv.gz" in error, error


def test_the_writer_refuses_an_rsid_the_index_cannot_hold(tmp_path: Path):
    """The 0.2 series kept such an rsID in the table and out of the index; on 0.3.0 the
    index alone names a row's rsID, so it would vanish from every answer."""
    from opengwasdb.store_reader.alid import RSID_WIDTH
    from opengwasdb.variants.axis import UnindexableRsidError, write_variant_axis
    from opengwasdb.variants.normalise import CanonicalVariant

    variants = [CanonicalVariant("1", 100, "A", "G"), CanonicalVariant("1", 200, "C", "T")]
    wide = "rs1;rs2;rs3;rs4;rs5;rs6;rs7"
    assert len(wide.encode()) > RSID_WIDTH

    with pytest.raises(UnindexableRsidError, match=r"1 variant\(s\) .* first, 1:200:C:T"):
        write_variant_axis(tmp_path, variants, {variants[0].alid: "rs1", variants[1].alid: wide})
    assert list(tmp_path.iterdir()) == [], "nothing is written"


# ── variant-only reads (#484): `variant_count()`, `variants()`, `variants_in_range()` ──
# Each is `variants_table()` filtered by brute force.


def _names(row: dict[str, Any]) -> set[str]:
    """Every identifier a row answers to: its ALID and its rsID cell, whole -- the axis
    indexes a cell as one name, as `lookup` has always read it, on both versions."""
    return {row["alid"], *([row["rsid"]] if row["rsid"] else [])}


def _asked(table: dict[int, dict[str, Any]]) -> list[str]:
    """ALIDs and rsIDs spread over the table, the planted multi-allelic ones, and misses."""
    keys = sorted(table)
    spread = [table[k] for k in keys[:: max(1, len(keys) // 7)]]
    return [
        *(r["alid"] for r in spread),
        *(r["rsid"] for r in spread if r["rsid"]),
        "rs77",  # two rows
        "rs11;rs12",  # a cell naming two rsIDs
        "rs0",
        "1:1:A:C",
    ]


def test_each_read_is_the_variants_table_filtered_by_brute_force(planted):
    with query_store(planted[FIXTURE][0]) as q:
        table = q.variants_table()
        assert q.variant_count() == len(table) >= len(PLANTED)

        asked = _asked(table)
        got = q.variants(asked)
        want = {k: row for k, row in table.items() if _names(row) & set(asked)}
        assert got == want
        assert len([r for r in got.values() if r["rsid"] == "rs77"]) == 2, (
            "a multi-allelic rsID gives every row"
        )
        assert any(r["rsid"] == "rs11;rs12" for r in got.values()), "an rsID of a several-rsID cell"
        assert q.variants(["rs0", "1:1:A:C"]) == {}, "unknown identifiers are absent"
        assert q.variants([]) == {}
        assert list(got) == sorted(got)

        chromosomes = sorted({r["chromosome"] for r in table.values()})
        absent = next(c for c in ("Y", "MT", "X") if c not in chromosomes)
        first, last = table[0], table[len(table) - 1]
        ranges = [
            (first["chromosome"], first["position"], first["position"]),  # one position
            (last["chromosome"], last["position"], 10**9),  # to the chromosome's edge
            (first["chromosome"], 1, 10**9),  # a whole chromosome
            (chromosomes[-1], 1, 1),  # nothing there
            (absent, 1, 10**9),  # a chromosome the release lacks
            (first["chromosome"], 10, 5),  # end before start
        ]
        for chromosome, start, end in ranges:
            got = q.variants_in_range(chromosome, start, end)
            want = {
                k: row
                for k, row in table.items()
                if row["chromosome"] == chromosome and start <= row["position"] <= end
            }
            assert got == want, (chromosome, start, end)
            assert list(got) == sorted(got)
        assert q.variants_in_range(first["chromosome"], first["position"], first["position"])
        assert q.variants_in_range(absent, 1, 10**9) == {}


