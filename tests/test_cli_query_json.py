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
from typer.testing import CliRunner, Result

import opengwasdb.cli.main as cli
from opengwasdb.cli.main import _emit_json, app
from opengwasdb.store_reader.associations import Associations
from opengwasdb.store_reader.stats import association_statistics
from tests.cli_output import SCORED_TSV_TAIL, tsv_records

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

#: Hand-worked from `cpra_stores.DENSE_STUDY_ROWS` and `dbsnp_writer_table`: Analysis `a`
#: holds 1:100003:T:C (rs10), 1:100009:G:A (no rsid), 1:100011:C:T (rs12, rs13),
#: 1:100013:C:T (rs14); `b` holds 1:100015:C:A. dbSNP merged rs101 into rs14.
STORED_CPRAS = {
    "1:100003:T:C", "1:100009:G:A", "1:100011:C:T", "1:100013:C:T", "1:100015:C:A",
}


def _run(*args: str, **kwargs: object) -> Result:
    return CliRunner().invoke(app, [*args], **kwargs)


def _diagnostics(stderr: str) -> list[dict[str, object]]:
    lines = [line for line in stderr.splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


@pytest.mark.parametrize(
    ("asked", "reason", "cpra"),
    [
        # No variant at this chromosome and position, in either spelling (ogquery#65).
        ("1:100020:A:C", "position_absent", None),
        # A variant at this position (1:100003:T:C), with other alleles (ogquery#65).
        ("1:100003:A:G", "cpra_absent", None),
        ("1:100011:T:C", "swapped_alleles", "1:100011:C:T"),  # the stored row, REF-second
        ("rs16", "rsid_absent", None),  # in dbSNP, but at a site this Store does not hold
        ("rs99999999999", "rsid_absent", None),  # not an rsid dbSNP has
    ],
)
@pytest.mark.parametrize(
    "command", [("query-phewas",), ("query-lookup",)], ids=["phewas", "lookup"]
)
def test_a_miss_is_named_on_stderr_and_the_command_fails(
    cpra_dense_store: Path, command: tuple[str, ...], asked: str, reason: str, cpra: str | None
) -> None:
    # `query-lookup` takes the Analyses beside the identifiers; `a` holds none of these.
    scope = ("a",) if command == ("query-lookup",) else ()
    result = _run(*command, str(cpra_dense_store), asked, *scope, "--format", "json")
    assert result.exit_code == 1, (result.stdout, result.stderr)
    assert result.stdout.strip() == "[]"
    [miss] = _diagnostics(result.stderr)
    assert (miss["kind"], miss["identifier"], miss["reason"], miss["cpra"]) == (
        "variant_miss", asked, reason, cpra,
    )
    assert miss["variant_index"] is None or reason == "swapped_alleles"
    text = _run(*command, str(cpra_dense_store), asked, *scope)
    assert text.exit_code == 1
    assert asked in text.stderr and reason in text.stderr


def test_a_partial_miss_answers_the_rest_and_exits_zero(cpra_dense_store: Path) -> None:
    result = _run("query-lookup", str(cpra_dense_store), "rs10,rs16", "a", "--format", "json")
    assert result.exit_code == 0, result.stderr
    assert [row["variant_index"] for row in _strict(result.stdout)] == [
        _strict(_run("query-phewas", str(cpra_dense_store), "rs10", "--format", "json").stdout)[0][
            "variant_index"
        ]
    ]
    [miss] = _diagnostics(result.stderr)
    assert (miss["identifier"], miss["reason"]) == ("rs16", "rsid_absent")


def test_a_merged_rsid_is_answered_and_reported_as_an_alias(cpra_dense_store: Path) -> None:
    result = _run("query-phewas", str(cpra_dense_store), "rs101", "--format", "json")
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
    cpra_dense_store: Path,
) -> None:
    """`chr`-prefixed and lower-case name 1:100003:T:C, as the reader resolves them (#544)."""
    result = _run("query-phewas", str(cpra_dense_store), "chr1:100003:t:c", "--format", "json")
    assert result.exit_code == 0 and result.stderr == "", (result.stdout, result.stderr)
    assert {row["cpra"] for row in _strict(result.stdout)} == {"1:100003:T:C"}
    # The spelling asked is kept in a diagnostic: a non-canonical spelling of an absent CPRA.
    absent = _run("query-phewas", str(cpra_dense_store), "chr1:100020:a:c", "--format", "json")
    assert absent.exit_code == 1
    assert _diagnostics(absent.stderr)[0]["identifier"] == "chr1:100020:a:c"


def test_a_found_variant_prints_no_diagnostic(cpra_dense_store: Path) -> None:
    result = _run("query-phewas", str(cpra_dense_store), "1:100003:T:C", "--format", "json")
    assert result.exit_code == 0 and result.stderr == ""
    assert {row["cpra"] for row in _strict(result.stdout)} == {"1:100003:T:C"}


def test_diagnostics_follow_the_order_asked_and_repeats_are_each_reported(
    cpra_dense_store: Path,
) -> None:
    asked = "rs101,rs16,rs101,1:100020:A:C,rs16"
    result = _run("query-lookup", str(cpra_dense_store), asked, "a", "--format", "json")
    assert result.exit_code == 0, result.stderr
    assert [(d["kind"], d["identifier"], d.get("reason", d.get("rsid"))) for d in
            _diagnostics(result.stderr)] == [
        ("rsid_alias", "rs101", "rs14"),
        ("variant_miss", "rs16", "rsid_absent"),
        ("rsid_alias", "rs101", "rs14"),
        ("variant_miss", "1:100020:A:C", "position_absent"),
        ("variant_miss", "rs16", "rsid_absent"),
    ]
    # The text form is the same lines, in the same order, in ogquery's `describe()` words.
    text = _run("query-lookup", str(cpra_dense_store), asked, "a").stderr.splitlines()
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


#: Two hits of one Analysis on 1:100003 (z = 5, p = 5.7e-7) and 1:100011 (z = 4.5, p = 6.8e-6):
#: the first is in the 5e-6 tier, the second only in the 5e-4 tier.
THRESHOLD_ROWS = {
    "a": [
        ("1", 100_003, "C", "T", 0.5, 0.1, 0.2),
        ("1", 100_011, "T", "C", 0.45, 0.1, 0.7),
    ],
}


@pytest.fixture(scope="module")
def threshold_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.cpra_stores import dense_study
    from tests.dbsnp_writer_fixtures import primary_genome

    root = tmp_path_factory.mktemp("threshold")
    return dense_study(root, primary_genome(root / "grch38.bytes"), rows_by_analysis=THRESHOLD_ROWS)


@pytest.mark.parametrize(
    ("threshold", "cpras"),
    [
        # None is stored: the 5e-4 tier, cut at 1e-5, keeps both. The 5e-6 tier holds only the
        # first, so a reader that took a tighter tier than the tightest covering one fails here.
        ("1e-05", {"1:100003:T:C", "1:100011:C:T"}),
        ("1e-07", set()),  # the 5e-6 tier, cut at 1e-7: its one hit is not that strong
    ],
)
def test_a_top_hit_threshold_a_stored_tier_covers_is_answered_and_cut(
    threshold_store: Path, threshold: str, cpras: set[str]
) -> None:
    """Spec §18 (ogquery 0.15, #59; #584): a threshold selects the tightest stored tier at or
    above it and cuts there. Under ogquery 0.13 both were refused."""
    result = _run("query-top-hits", str(threshold_store), "--threshold", threshold,
                  "--format", "json")
    assert result.exit_code == 0, result.stderr
    assert {row["cpra"] for row in _strict(result.stdout)} == cpras


@pytest.mark.parametrize(("command", "args", "cpras"), COMMANDS_0_4_0)
def test_0_4_0_tsv_names_the_cpra_and_the_rsid(
    cpra_dense_store: Path, command: str, args: tuple[str, ...], cpras: set[str]
) -> None:
    result = _run(command, str(cpra_dense_store), *args)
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
    cpra_dense_store: Path, command: str, args: tuple[str, ...], cpras: set[str]
) -> None:
    result = _run(command, str(cpra_dense_store), *args, "--format", "json")
    assert result.exit_code == 0, result.output
    rows = _strict(result.stdout)
    assert {row["cpra"] for row in rows} == cpras
    # The record's keys (spec §19), `log10_p` beside `pval` (ADR 0104), then the 0.4.0 two.
    record = {
        "variant_index", "analysis_index", "z", "se", "beta", "pval", "log10_p", "eaf",
        "association_status",
    }
    assert all(set(row) == record | {"cpra", "rsid"} for row in rows)
    by_cpra = {row["cpra"]: row["rsid"] for row in rows}
    assert by_cpra["1:100003:T:C"] == "rs10"
    assert by_cpra.get("1:100009:G:A") is None


# --- a 0.4.0 Reference-Completed Store: each row's score and effective N (spec §19) ---------


@pytest.fixture(scope="module")
def scored_dense_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`cpra_dense_store`'s study, completed so that Analysis a's 1:100016:A:G and
    1:100021:A:G are imputed, each with a score (`test_cpra_completion`'s projection)."""
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.dense.complete import complete_dense_store
    from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp
    from tests.test_cpra_builds import build_study
    from tests.test_cpra_completion import _project_on_the_first_eigenvector, write_panel

    work = tmp_path_factory.mktemp("scored-dense-json")
    observed = build_study(work / "observed", primary_genome(work / "grch38.bytes"))
    completed = work / "completed.opengwasdb"
    with pytest.MonkeyPatch.context() as patch:
        _project_on_the_first_eigenvector(patch)
        complete_dense_store(
            observed, completed, PanelSource(write_panel(work / "panel"), "EUR"),
            CompletionOptions(min_cor=0), byte_genome=work / "grch38.bytes",
            dbsnp=study_dbsnp(work / "grch38.bytes"),
        )
    return completed


#: Each command that prints associations, asked of `scored_dense_store` so that its answer
#: holds an imputed row: (command, arguments, ogquery's question of the same rows).
SCORED_COMMANDS = [
    ("query-phewas", ("1:100016:A:G",), lambda q: q.phewas("1:100016:A:G")),
    (
        "query-range-phewas", ("1", "100000", "100030"),
        lambda q: q.range_phewas("1", 100_000, 100_030),
    ),
    ("query-analysis", ("a",), lambda q: q.analysis("a")),
    (
        "query-lookup", ("1:100016:A:G,1:100003:T:C", "a,b"),
        lambda q: q.lookup(["1:100016:A:G", "1:100003:T:C"], ["a", "b"]),
    ),
]
# `query-top-hits` is asked of a Ragged release, whose imputed hit reaches a tier:
# `test_ragged_sample_size.test_both_ragged_orders_and_the_top_hits_agree_on_status_score_and_n`.


@pytest.mark.parametrize(("command", "args", "ask"), SCORED_COMMANDS)
def test_0_4_0_completed_json_rows_carry_r2_pred_and_effective_n(
    scored_dense_store: Path, command: str, args: tuple[str, ...], ask
) -> None:
    """Spec §19: on a 0.4.0 Reference-Completed release every command that prints
    associations adds `r2_pred` and `effective_n`, the reader's own values on an imputed
    row and `null` on any other; the TSV as the two columns just before
    `association_status`, which stays last (#556), `.` on any other row."""
    from ogquery.release import open_release

    result = _run(command, str(scored_dense_store), *args, "--format", "json")
    assert result.exit_code == 0, (result.output, result.exception)
    rows = _strict(result.stdout)
    with open_release(scored_dense_store).query() as query:
        record = ask(query)
    assert len(rows) == record.count
    imputed = 0
    for k, row in enumerate(rows):
        assert {"r2_pred", "effective_n"} <= set(row)
        if row["association_status"] == "imputed":
            imputed += 1
            assert row["r2_pred"] == float(record["r2_pred"][k])
            assert row["effective_n"] == float(record["effective_n"][k])
            assert 0 < row["r2_pred"] < 1 and row["effective_n"] > 0
        else:
            assert row["r2_pred"] is None and row["effective_n"] is None
    assert imputed, f"fixture: {command} answers an imputed row"

    for variant_info in ([], ["--variant-info"]):
        printed = _run(command, str(scored_dense_store), *args, *variant_info)
        assert printed.exit_code == 0, (printed.output, printed.exception)
        header, records = tsv_records(printed.stdout)
        assert header[-4:] == ["eaf", *SCORED_TSV_TAIL], header
        assert len(records) == record.count
        for k, tsv_row in enumerate(records):
            for key in ("r2_pred", "effective_n"):
                value = float(record[key][k])
                assert tsv_row[key] == ("." if np.isnan(value) else repr(value)), (k, key)


def test_a_0_3_completed_release_prints_neither_score_key(
    digest_releases: dict[str, Path],
) -> None:
    """A 0.3-series Reference-Completed release keeps `imputed` and has no score: its
    JSON rows carry neither `r2_pred` nor `effective_n`, and its TSV has neither column."""
    from ogquery.release import open_release

    store = digest_releases["dense_completed"]
    with open_release(store).query() as query:
        ids = [str(row["analysis_id"]) for row in query.analyses_table().values()]
    printed = []
    for analysis in ids:
        result = _run("query-analysis", str(store), analysis, "--format", "json")
        assert result.exit_code == 0, (result.output, result.exception)
        printed.extend(_strict(result.stdout))
    assert any(row["association_status"] == "imputed" for row in printed), "fixture: completed"
    assert not any({"r2_pred", "effective_n"} & set(row) for row in printed)
    for variant_info in ([], ["--variant-info"]):
        tsv = _run("query-analysis", str(store), ids[0], *variant_info)
        assert tsv.exit_code == 0, (tsv.output, tsv.exception)
        header, _ = tsv_records(tsv.stdout)
        assert header[-1] == "association_status" and not {"r2_pred", "effective_n"} & set(header)


#: SHA-256 of each 0.3 Reference-Completed digest release's `query-analysis` TSV, every
#: Analysis in turn, without and with `--variant-info`, as printed before #556 placed the
#: 0.4.0 score columns: a 0.3 release's TSV is byte-unchanged by them.
_TSV_0_3_SHA256 = {
    ("dense_completed", False):
        "9253123dee2d14f5f51375b2e280e516ba2e90b2b6144709083698198cfcb3c7",
    ("dense_completed", True):
        "33e1b78e28e1e45fbca570a1e81458004ce8c1dfb7264da49f37c62126a7e6d1",
    ("ragged_completed", False):
        "3821b4ba01b95506fccdb86cc9c283d36d6f9b2de91f1e7ac659ea132215cda3",
    ("ragged_completed", True):
        "d6d4724c40225c3c3495ccc77ff6a8b42d22ed6a550ff3b11737102d871e9217",
    ("hybrid_completed", False):
        "d363f98e0f8f716a8475bc7474233ac012e59f268d80254070e23edad3c3fb83",
    ("hybrid_completed", True):
        "7550abc3a9e8759e00207e9bea94f5d889d42b58a61c7042f7d8f4d338bd72e7",
}


@pytest.mark.parametrize(("release", "variant_info"), sorted(_TSV_0_3_SHA256))
def test_a_0_3_completed_release_s_tsv_is_byte_unchanged(
    digest_releases: dict[str, Path], release: str, variant_info: bool,
) -> None:
    """The 0.4.0 score columns' place (spec §19) touches no 0.3 release's TSV: each Analysis's
    `query-analysis` output is the bytes it was, its last column `association_status`."""
    import hashlib

    from ogquery.release import open_release

    store = digest_releases[release]
    with open_release(store).query() as query:
        ids = [str(row["analysis_id"]) for row in query.analyses_table().values()]
    digest = hashlib.sha256()
    for analysis in ids:
        tsv = _run("query-analysis", str(store), analysis, *(["--variant-info"] * variant_info))
        assert tsv.exit_code == 0, (tsv.output, tsv.exception)
        header, records = tsv_records(tsv.stdout)
        assert header[-1] == "association_status" and records, "fixture: rows to pin"
        digest.update(tsv.stdout.encode())
    assert digest.hexdigest() == _TSV_0_3_SHA256[release, variant_info], digest.hexdigest()
