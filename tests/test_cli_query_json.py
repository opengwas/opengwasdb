"""`query --format json` carries the record's `eaf` and status, as RFC 8259 JSON.

Each row is the association record (spec §19) keyed by index: a cell that is not
there is `null`, and `association_status` says the association is `missing`;
±inf is the string `"Infinity"`/`"-Infinity"`, because it is a value (spec §15)
that RFC 8259 has no token for (issue #394).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import opengwasdb.cli.main as cli
from opengwasdb.cli.main import _emit_json
from opengwasdb.store_reader.associations import Associations
from opengwasdb.store_reader.stats import association_statistics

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
