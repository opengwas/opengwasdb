"""Selected-Analysis queries through a named Indexed Variant Subset (issue #265).

Issue #264 built the storage artifact; this module pins the query contract ADR
0053 specifies on top of it. A Dense selected-Analysis query may name a subset
and must then answer from it -- same six parallel arrays, same meanings, dtypes,
allele orientation, finite Z/SE filtering and Store ordering as filtering the
ordinary ``analysis()`` result to the subset's Variant Indices.

The fixture is the same rich one ``test_indexed_subsets`` uses, because the
equivalence it asserts is only meaningful if the release actually reaches a
missing cell, a Z overflow, an SE exception and an EAF exception, and the
subset carries them. Those are asserted before anything is asserted about the
query result.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from test_indexed_subsets import (
    EAF_EXCEPTION_VARIANT,
    MISSING_VARIANT,
    N_ANALYSES,
    OVERFLOW_VARIANT,
    SE_EXCEPTION_VARIANT,
    _build,
    alid,
    build_rich_store,
)
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.query import query_store
from opengwasdb.store_reader.indexed import open_indexed_subset

#: The subset's variant slots, chosen so the index carries every class the query
#: path has to decode: overflow, missing, EAF exception, SE exception and two
#: ordinary finite cells. Store order is ascending, so the list is not sorted.
_SUBSET_VARIANTS = [
    SE_EXCEPTION_VARIANT,
    OVERFLOW_VARIANT,
    200,
    MISSING_VARIANT,
    EAF_EXCEPTION_VARIANT,
    42,
]
_SUBSET_ALIDS = [alid(v) for v in _SUBSET_VARIANTS]
#: beta and pval are derived from z and se (ADR 0104).
_RESULT_KEYS = {
    "variant_index", "analysis_index", "z", "se", "beta", "pval", "eaf", "association_status"
}


def _write_alid_list(path: Path, alids: list[str]) -> Path:
    path.write_text("\n".join(alids) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def indexed_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The rich Observed-Only Dense release with one ``hm3`` subset built."""
    tmp = tmp_path_factory.mktemp("indexed_query")
    store = build_rich_store(tmp / "rich.opengwasdb")
    _build(store, "hm3", _write_alid_list(tmp / "hm3.alid.txt", _SUBSET_ALIDS))
    return store


def _analyse(store: Path, analysis_id: str, **kwargs: object) -> dict[str, np.ndarray]:
    with query_store(store) as query:
        return query.analysis(analysis_id, **kwargs)


def _ordinary_filtered(ordinary: dict[str, np.ndarray], variants: np.ndarray) -> dict:
    keep = np.isin(ordinary["variant_index"], variants)
    return {key: value[keep] for key, value in ordinary.items()}


def _assert_results_equal(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> None:
    assert left.keys() == right.keys() == _RESULT_KEYS
    for key in left:
        a, b = np.asarray(left[key]), np.asarray(right[key])
        assert a.dtype == b.dtype, f"{key}: dtypes differ ({a.dtype} != {b.dtype})"
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), f"{key} differs"


def _invoke(store: Path, *args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["query-analysis", str(store), *args])
    return result.exit_code, result.output


def test_indexed_equals_ordinary_filtered_for_every_field_and_dtype(
    indexed_store: Path,
) -> None:
    subset = open_indexed_subset(indexed_store, "hm3")
    assert subset.n_subset_variants == len(_SUBSET_VARIANTS)
    assert subset.n_z_overflow > 0 and subset.n_se_exceptions > 0 and subset.n_eaf_exceptions > 0
    first = _analyse(indexed_store, "a0", indexed_subset="hm3")
    variants = set(first["variant_index"].tolist())
    assert {OVERFLOW_VARIANT, SE_EXCEPTION_VARIANT, EAF_EXCEPTION_VARIANT} <= variants, (
        "the special cells must survive the fast path"
    )
    assert MISSING_VARIANT not in variants, "a missing cell must be filtered out like ordinary"

    for analysis_index in range(N_ANALYSES):
        for observed_only in (False, True):
            analysis_id = f"a{analysis_index}"
            ordinary = _analyse(indexed_store, analysis_id, observed_only=observed_only)
            indexed = _analyse(
                indexed_store, analysis_id, observed_only=observed_only, indexed_subset="hm3"
            )
            expected = _ordinary_filtered(ordinary, subset.variant_index)
            assert len(expected["z"]) > 0, "the filtered ordinary result must be non-empty"
            _assert_results_equal(indexed, expected)


def test_cli_help_does_not_misstate_indexed_subset_support() -> None:
    """The shipped CLI help must describe Dense support, not Observed-Only Dense.

    Reference-Completed Dense has been supported since #266, so the build
    command description and the `--indexed-subset` option help are user-facing
    contract text; a stale "Observed-Only Dense only" would tell users that a
    valid release shape cannot be indexed.
    """
    runner = CliRunner()
    build_help = runner.invoke(app, ["build-indexed-subset", "--help"])
    query_help = runner.invoke(app, ["query-analysis", "--help"])
    assert build_help.exit_code == 0, build_help.output
    assert query_help.exit_code == 0, query_help.output

    assert "Observed-Only Dense only" not in build_help.output
    assert "Observed-Only Dense only" not in query_help.output
    assert "Indexed Variant Subset for a Dense store" in build_help.output
    assert "Dense-only" in query_help.output


def test_cli_tsv_schema_is_unchanged_and_rows_match_the_subset(indexed_store: Path) -> None:
    def tsv_rows(*args: str) -> list[list[str]]:
        code, output = _invoke(indexed_store, "a0", *args, "--format", "tsv")
        assert code == 0, output
        return list(csv.reader(output.splitlines(), delimiter="\t"))

    without = tsv_rows()
    with_selector = tsv_rows("--indexed-subset", "hm3")
    assert without[0] == with_selector[0], "the TSV header must not change"
    subset = open_indexed_subset(indexed_store, "hm3")
    ordinary_rows = {row[4]: row for row in without[1:]}  # alid is column 4
    expected = [
        ordinary_rows[alid(v)]
        for v in subset.variant_index.tolist()
        if alid(v) in ordinary_rows
    ]
    assert with_selector[1:] == expected, (
        "TSV rows must be the ordinary rows restricted to the subset, in Store order"
    )
    assert len(with_selector) > 1, "the selector must return rows for this to mean anything"
