"""The query commands write `n_basis` beside `n` for a Dense or Hybrid release that keeps
per-variant N (opengwas/ogquery#66), as TSV and as JSON, and keep a non-whole
`sample_size` fallback as it is."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from opengwasdb.cli.main import _emit_json, app
from opengwasdb.query import query_store
from tests.cli_output import tsv_records

RELEASES = Path(__file__).resolve().parent / "store_reader_contract" / "0.4.0" / "releases"
#: The releases that keep `b`'s N: observed, and completed from them (#587).
KEEPS_N = ("dense_observed", "hybrid_observed", "dense_completed", "hybrid_completed")
#: `a` is `analysis_level`; `b` is `variant_level`: the grid's literal N (9,000-9,800)
#: where a cell holds one, its `sample_size` where none is stored.
BASES = {"a": {"analysis_level"}, "b": {"stored", "fallback"}}


def _invoke(*argv: str) -> str:
    result = CliRunner().invoke(app, list(argv))
    assert result.exit_code == 0, result.output
    return result.stdout


def _expected(release: Path, analysis: str) -> list[tuple[float, str]]:
    answer = query_store(release).analysis(analysis)
    return [(float(n), str(basis)) for n, basis in zip(answer["n"], answer["n_basis"],
                                                         strict=True)]


@pytest.mark.parametrize("name", KEEPS_N)
@pytest.mark.parametrize("analysis", sorted(BASES))
def test_the_tsv_writes_n_basis_beside_n(name: str, analysis: str) -> None:
    release = RELEASES / name
    header, rows = tsv_records(_invoke("query-analysis", str(release), analysis))
    at = header.index("eaf")
    assert header[at + 1 : at + 3] == ["n", "n_basis"], header
    assert header[-1] == "association_status"
    want = _expected(release, analysis)
    assert [(float(row["n"]), row["n_basis"]) for row in rows] == want
    assert {basis for _, basis in want} == BASES[analysis]


@pytest.mark.parametrize("name", KEEPS_N)
@pytest.mark.parametrize("analysis", sorted(BASES))
def test_the_json_writes_n_basis_beside_n(name: str, analysis: str) -> None:
    release = RELEASES / name
    rows = json.loads(_invoke("query-analysis", str(release), analysis, "--format", "json"))
    want = _expected(release, analysis)
    assert [(float(row["n"]), row["n_basis"]) for row in rows] == want
    assert all(isinstance(row["n"], int) for row in rows)


@pytest.mark.parametrize("name", ["ragged_observed", "ragged_completed"])
def test_a_release_without_n_writes_neither(name: str) -> None:
    release = RELEASES / name
    header, _ = tsv_records(_invoke("query-analysis", str(release), "a"))
    rows = json.loads(_invoke("query-analysis", str(release), "a", "--format", "json"))
    assert not {"n", "n_basis"} & set(header)
    assert rows and not any({"n", "n_basis"} & set(row) for row in rows)


def test_a_non_whole_sample_size_fallback_is_kept_as_given(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A `fallback` or `analysis_level` row's `n` is the Analysis's `sample_size`, which
    need not be whole: JSON writes it as given, never rounded; a whole one stays an integer,
    and a missing one `null`."""
    _emit_json(
        {
            "variant_index": np.array([0, 1, 2], dtype=np.int32),
            "analysis_index": np.array([0, 0, 0], dtype=np.int32),
            "z": np.array([2.0, 3.0, 4.0], dtype=np.float32),
            "se": np.array([0.5, 0.5, 0.5], dtype=np.float32),
            "eaf": np.array([0.25, 0.25, 0.25], dtype=np.float32),
            "n": np.array([12345.5, 9000.0, math.nan], dtype=np.float64),
            "n_basis": np.array(["fallback", "stored", "fallback"], dtype=object),
            "association_status": np.array(["observed"] * 3, dtype=object),
        }
    )
    rows = json.loads(capsys.readouterr().out)
    assert [row["n"] for row in rows] == [12345.5, 9000, None]
    assert isinstance(rows[1]["n"], int)
    assert [row["n_basis"] for row in rows] == ["fallback", "stored", "fallback"]
