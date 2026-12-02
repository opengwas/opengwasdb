"""`query --format json` carries the record's `eaf` and status, as RFC 8259 JSON.

Each row is the association record (spec §19) keyed by index: a cell that is not
there is `null`, and `association_status` says the association is `missing`;
±inf is the string `"Infinity"`/`"-Infinity"`, because it is a value (spec §15)
that RFC 8259 has no token for (issue #394).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from test_ragged_residual_completion import RaggedResidualScenario
from typer.testing import CliRunner, Result

import opengwasdb.cli.main as cli
from opengwasdb.cli.main import _emit_json, app
from opengwasdb.store_reader.associations import Associations
from opengwasdb.store_reader.stats import association_statistics

#: A row is the record's mapping, key by key (spec §19), with `log10_p` beside
#: `pval` because `pval` underflows to 0.0 (ADR 0104).
JSON_KEYS = {
    "variant_index", "analysis_index", "z", "se", "beta", "pval", "log10_p", "eaf",
    "association_status",
}

#: The keys the Store Reader derives rather than reads (ADR 0104).
DERIVED = ("beta", "pval", "log10_p")


def _derived(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Each row's derived values, checked against `association_statistics`, then
    the row without them."""
    z = np.array([row["z"] for row in rows], dtype=np.float64)
    se = np.array([row["se"] for row in rows], dtype=np.float64)
    stats = association_statistics(z, se)
    for i, row in enumerate(rows):
        for key in DERIVED:
            assert row[key] == float(getattr(stats, key)[i]), (i, key)
    return [{k: v for k, v in row.items() if k not in DERIVED} for row in rows]


def _strict(output: str) -> list[dict[str, object]]:
    """Parse `output` as RFC 8259, refusing the tokens it has no room for."""

    def refuse(token: str) -> object:
        raise AssertionError(f"{token} is not an RFC 8259 token")

    return json.loads(output, parse_constant=refuse)


def _rows(command: str, store: Path, *args: str) -> list[dict[str, object]]:
    result = CliRunner().invoke(app, [command, str(store), *args, "--format", "json"])
    assert result.exit_code == 0, result.output
    return _strict(result.output)


@pytest.fixture(scope="module")
def dense_store(dense_fixture_store: Path) -> Path:
    """The shared fixture Store, which every command in this module only reads."""
    return dense_fixture_store


@pytest.mark.parametrize(
    ("command", "args"),
    [
        ("query-phewas", ("rs1",)),
        ("query-range-phewas", ("1", "1", "400")),
        ("query-analysis", ("a1",)),
        ("query-lookup", ("rs1,rs3", "a1,a2")),
        ("query-top-hits", ()),
    ],
)
def test_every_query_command_returns_the_record(
    dense_store: Path, command: str, args: tuple[str, ...]
) -> None:
    rows = _rows(command, dense_store, *args)
    assert rows, f"{command} must return rows for this to mean anything"
    for row in rows:
        assert set(row) == JSON_KEYS, command


def test_the_rows_keep_the_values_they_printed_before(dense_store: Path) -> None:
    """The four keys the CLI printed before this change keep their names and
    their values, with `eaf` and `association_status` added beside them.

    This Store's cells are all present and finite and it has no frequency plane,
    so the rows are the old ones exactly, with `"eaf": null` on each."""
    assert _derived(_rows("query-phewas", dense_store, "rs1")) == [
        {
            "variant_index": 0,
            "analysis_index": 0,
            "z": 2.0,
            "se": 0.0999755859375,
            "eaf": None,
            "association_status": "observed",
        },
        {
            "variant_index": 0,
            "analysis_index": 1,
            "z": 6.0,
            "se": 0.199951171875,
            "eaf": None,
            "association_status": "observed",
        },
    ]


def test_a_missing_cell_is_null_and_the_status_says_why(
    residual_ragged_scenario: RaggedResidualScenario,
) -> None:
    """One sequence holding observed, imputed and missing rows, so a `null` can be
    read against a value in the same output."""
    rows = _rows("query-analysis", residual_ragged_scenario.completed, "a")
    first: dict[str, dict[str, object]] = {}
    for row in rows:
        first.setdefault(str(row["association_status"]), row)
    assert set(first) == {"observed", "imputed", "missing"}
    missing = first["missing"]
    assert missing["z"] is None
    assert missing["se"] is None
    assert missing["eaf"] is None
    for status in ("observed", "imputed"):
        assert first[status]["z"] is not None, status
        assert first[status]["se"] is not None, status


def test_an_imputed_row_carries_the_reference_eaf_beside_an_observed_null(
    panel_only_eaf_ragged_store: Path,
) -> None:
    """This release has no association-frequency plane, only the Reference EAF, so
    an observed cell's `eaf` is unavailable and an imputed one's is the panel's
    (spec §9, ADR 0036). A `null` therefore says the frequency is not available,
    not that the association is: `association_status` says that."""
    rows = _rows("query-analysis", panel_only_eaf_ragged_store, "a1")
    observed = [row for row in rows if row["association_status"] == "observed"]
    imputed = [row for row in rows if row["association_status"] == "imputed"]
    assert observed and imputed, "the fixture must hold both for this to mean anything"
    assert all(row["eaf"] is None for row in observed)
    assert [row["eaf"] for row in imputed] == [pytest.approx(0.4, abs=1e-6)]


def test_an_infinite_se_keeps_its_value_and_its_sign(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An SE above `float16`'s range is stored `+inf` beside a finite Z (spec §15,
    issue #338): a present cell, which may not print as the `null` a missing one
    prints as. The record is the one every reader returns."""
    _emit_json(
        Associations.from_decoded(
            0,
            0,
            z=np.array([2.0, 3.0, np.nan], dtype=np.float32),
            se=np.array([np.inf, -np.inf, np.nan], dtype=np.float32),
            eaf=np.array([0.25, np.nan, np.nan], dtype=np.float32),
            imputed=np.array([0, 1, 0], dtype=np.uint8),
        )
    )
    rows = _strict(capsys.readouterr().out)
    assert [row["se"] for row in rows] == ["Infinity", "-Infinity", None]
    # The SE is a value; what would be derived from it is not (ADR 0068, 0104).
    for key in DERIVED:
        assert [row[key] for row in rows] == [None, None, None], key
    assert [row["z"] for row in rows] == [2.0, 3.0, None]
    assert [row["association_status"] for row in rows] == ["observed", "imputed", "missing"]
    assert rows[0]["eaf"] == 0.25


def test_n_keeps_its_integer_form(capsys: pytest.CaptureFixture[str]) -> None:
    """ADR 0067's `n` rides the row as an integer, `null` where the build stored
    none, and a NaN there must not reach JSON, which has no token for it."""
    _emit_json(
        {
            "variant_index": np.array([0, 1], dtype=np.int32),
            "analysis_index": np.array([0, 0], dtype=np.int32),
            "z": np.array([2.0, 6.0], dtype=np.float32),
            "se": np.array([0.5, 0.25], dtype=np.float32),
            "eaf": np.array([np.nan, 0.25], dtype=np.float32),
            "n": np.array([100.0, np.nan], dtype=np.float64),
            "association_status": np.array(["observed", "observed"], dtype=object),
        }
    )
    rows = _derived(_strict(capsys.readouterr().out))
    assert rows[0] == {
        "variant_index": 0,
        "analysis_index": 0,
        "z": 2.0,
        "se": 0.5,
        "eaf": None,
        "association_status": "observed",
        "n": 100,
    }
    assert rows[1]["n"] is None
    assert rows[1]["eaf"] == 0.25


def test_a_nan_that_escapes_the_row_mapping_stops_the_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`allow_nan=False`: a value the mapping did not turn into `null` stops the
    command rather than printing a token no JSON parser reads."""
    monkeypatch.setattr(cli, "_json_cell", float)
    result = {
        "variant_index": np.array([0], dtype=np.int32),
        "analysis_index": np.array([0], dtype=np.int32),
        "z": np.array([np.nan], dtype=np.float32),
        "se": np.array([0.5], dtype=np.float32),
        "eaf": np.array([np.nan], dtype=np.float32),
        "association_status": np.array(["missing"], dtype=object),
    }
    with pytest.raises(ValueError, match="Out of range float values"):
        _emit_json(result)


# --- a 0.4.0 Store: misses and aliases are reported, and rows name the CPRA (#544) ---------

#: Hand-worked from `test_cpra_build_dense._ROWS` and `dbsnp_writer_table`: Analysis `a`
#: holds 1:100003:T:C (rs10), 1:100009:G:A (no rsid), 1:100011:C:T (rs12, rs13),
#: 1:100013:C:T (rs14); `b` holds 1:100015:C:A. dbSNP merged rs101 into rs14.
STORED_CPRAS = {
    "1:100003:T:C", "1:100009:G:A", "1:100011:C:T", "1:100013:C:T", "1:100015:C:A",
}


@pytest.fixture(scope="module")
def cpra_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from test_cpra_build_dense import _build

    from tests.dbsnp_writer_fixtures import primary_genome

    tmp = tmp_path_factory.mktemp("cpra-query")
    store = _build(tmp, primary_genome(tmp / "grch38.bytes"))
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"].startswith("0.4"), manifest["format_version"]
    return store


def _run(*args: str, **kwargs: object) -> Result:
    return CliRunner().invoke(app, [*args], **kwargs)


def _diagnostics(stderr: str) -> list[dict[str, object]]:
    lines = [line for line in stderr.splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


@pytest.mark.parametrize(
    ("asked", "reason", "cpra"),
    [
        ("1:100020:A:C", "cpra_absent", None),  # a SNV the Store lacks, in either spelling
        ("1:100011:T:C", "swapped_alleles", "1:100011:C:T"),  # the stored row, REF-second
        ("rs16", "rsid_absent", None),  # in dbSNP, but at a site this Store does not hold
        ("rs99999999999", "rsid_absent", None),  # not an rsid dbSNP has
    ],
)
def test_a_miss_is_named_on_stderr_and_the_command_fails(
    cpra_store: Path, asked: str, reason: str, cpra: str | None
) -> None:
    result = _run("query-phewas", str(cpra_store), asked, "--format", "json")
    assert result.exit_code == 1, (result.stdout, result.stderr)
    assert result.stdout.strip() == "[]"
    [miss] = _diagnostics(result.stderr)
    assert (miss["kind"], miss["identifier"], miss["reason"], miss["cpra"]) == (
        "variant_miss", asked, reason, cpra,
    )
    assert miss["variant_index"] is None or reason == "swapped_alleles"
    text = _run("query-phewas", str(cpra_store), asked)
    assert text.exit_code == 1
    assert asked in text.stderr and reason in text.stderr


def test_a_partial_miss_answers_the_rest_and_exits_zero(cpra_store: Path) -> None:
    result = _run("query-lookup", str(cpra_store), "rs10,rs16", "a", "--format", "json")
    assert result.exit_code == 0, result.stderr
    assert [row["variant_index"] for row in _strict(result.stdout)] == [
        _strict(_run("query-phewas", str(cpra_store), "rs10", "--format", "json").stdout)[0][
            "variant_index"
        ]
    ]
    [miss] = _diagnostics(result.stderr)
    assert (miss["identifier"], miss["reason"]) == ("rs16", "rsid_absent")


def test_a_merged_rsid_is_answered_and_reported_as_an_alias(cpra_store: Path) -> None:
    result = _run("query-phewas", str(cpra_store), "rs101", "--format", "json")
    assert result.exit_code == 0, result.stderr
    rows = _strict(result.stdout)
    assert [(row["cpra"], row["rsid"]) for row in rows] == [("1:100013:C:T", "rs14")]
    [alias] = _diagnostics(result.stderr)
    assert alias == {
        "kind": "rsid_alias", "identifier": "rs101", "rsid": "rs14",
        "release_id": alias["release_id"],
    }
    assert alias["release_id"] == "r1"


def test_a_non_canonical_spelling_of_a_stored_cpra_is_answered_not_absent(
    cpra_store: Path,
) -> None:
    """`chr`-prefixed and lower-case name 1:100003:T:C, as the reader resolves them (#544)."""
    result = _run("query-phewas", str(cpra_store), "chr1:100003:t:c", "--format", "json")
    assert result.exit_code == 0 and result.stderr == "", (result.stdout, result.stderr)
    assert {row["cpra"] for row in _strict(result.stdout)} == {"1:100003:T:C"}
    # The spelling asked is kept in a diagnostic: a non-canonical spelling of an absent CPRA.
    absent = _run("query-phewas", str(cpra_store), "chr1:100020:a:c", "--format", "json")
    assert absent.exit_code == 1
    assert _diagnostics(absent.stderr)[0]["identifier"] == "chr1:100020:a:c"


def test_a_found_variant_prints_no_diagnostic(cpra_store: Path) -> None:
    result = _run("query-phewas", str(cpra_store), "1:100003:T:C", "--format", "json")
    assert result.exit_code == 0 and result.stderr == ""
    assert {row["cpra"] for row in _strict(result.stdout)} == {"1:100003:T:C"}


def test_diagnostics_follow_the_order_asked_and_repeats_are_each_reported(
    cpra_store: Path,
) -> None:
    asked = "rs101,rs16,rs101,1:100020:A:C,rs16"
    result = _run("query-lookup", str(cpra_store), asked, "a", "--format", "json")
    assert result.exit_code == 0, result.stderr
    assert [(d["kind"], d["identifier"], d.get("reason", d.get("rsid"))) for d in
            _diagnostics(result.stderr)] == [
        ("rsid_alias", "rs101", "rs14"),
        ("variant_miss", "rs16", "rsid_absent"),
        ("rsid_alias", "rs101", "rs14"),
        ("variant_miss", "1:100020:A:C", "cpra_absent"),
        ("variant_miss", "rs16", "rsid_absent"),
    ]
    # The text form is the same lines, in the same order, in ogquery's `describe()` words.
    text = _run("query-lookup", str(cpra_store), asked, "a").stderr.splitlines()
    assert [line.split(":")[0] for line in text] == [
        "rsid merged", "variant not found", "rsid merged", "variant not found",
        "variant not found",
    ]
    assert "cpra_normal_form=(alleles=ref_alt, signed_for=alt, indels=left_aligned" in text[3]


#: The columns and the CPRAs each command prints on the 0.4.0 fixture, worked from
#: `STORED_CPRAS` and the Analyses' rows (`test_cpra_build_dense._ROWS`).
TSV_HEADER_0_4_0 = [
    "analysis_id", "analysis_label", "rsid", "chromosome", "position", "cpra", "ref", "alt",
    "z", "se", "beta", "p", "eaf", "association_status",
]
COMMANDS_0_4_0 = [
    ("query-phewas", ("1:100003:T:C",), {"1:100003:T:C"}),
    ("query-range-phewas", ("1", "100000", "100020"), STORED_CPRAS),
    ("query-analysis", ("a",), STORED_CPRAS - {"1:100015:C:A"}),
    ("query-lookup", ("rs10,1:100015:C:A", "a,b"), {"1:100003:T:C", "1:100015:C:A"}),
    ("query-top-hits", ("--threshold", "5e-06"), {"1:100003:T:C"}),
]


@pytest.mark.parametrize(("command", "args", "cpras"), COMMANDS_0_4_0)
def test_0_4_0_tsv_names_the_cpra_and_the_rsid(
    cpra_store: Path, command: str, args: tuple[str, ...], cpras: set[str]
) -> None:
    result = _run(command, str(cpra_store), *args)
    assert result.exit_code == 0, result.stderr
    header, *rows = [line.split("\t") for line in result.stdout.strip("\n").split("\n")]
    assert header == TSV_HEADER_0_4_0
    named = [dict(zip(header, row, strict=True)) for row in rows]
    assert {row["cpra"] for row in named} == cpras
    for row in named:
        chromosome, position, ref, alt = row["cpra"].split(":")
        assert (row["chromosome"], row["position"], row["ref"], row["alt"]) == (
            chromosome, position, ref, alt,
        )
    by_cpra = {row["cpra"]: row["rsid"] for row in named}
    assert by_cpra["1:100003:T:C"] == "rs10"
    # No rsid is `.`, the Variant Table's marker, as on 0.3.0.
    assert by_cpra.get("1:100009:G:A", ".") == "."


@pytest.mark.parametrize(("command", "args", "cpras"), COMMANDS_0_4_0)
def test_0_4_0_json_rows_carry_the_cpra_and_the_rsid(
    cpra_store: Path, command: str, args: tuple[str, ...], cpras: set[str]
) -> None:
    rows = _rows(command, cpra_store, *args)
    assert {row["cpra"] for row in rows} == cpras
    assert all(set(row) == JSON_KEYS | {"cpra", "rsid"} for row in rows)
    by_cpra = {row["cpra"]: row["rsid"] for row in rows}
    assert by_cpra["1:100003:T:C"] == "rs10"
    assert by_cpra.get("1:100009:G:A") is None
