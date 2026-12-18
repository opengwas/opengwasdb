from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.model.analyses import (
    REQUIRED_COLUMNS,
    ColumnClass,
    classify_column,
    sample_size_scope_of,
    to_json_schema,
    validate_analyses,
)
from opengwasdb.model.enums import SampleSizeScope
from opengwasdb.store_reader.analyses import AnalysesTable

_MINIMAL_ROW = {
    "analysis_id": "ieu-a-7",
    "stored_effect_scale": "log_or",
    "sample_size_kind": "case_control",
    "sample_size_scope": "analysis_level",
    "sample_size": "184305",
    "original_effect_scale": "log_or",
    "original_sd_method": "binary_trait",
    "ancestry_assignment_method": "source_trusted_no_af",
    "n_cases": "60801",
    "n_controls": "123504",
}


def _table(fieldnames: list[str], rows: list[dict[str, str]]) -> AnalysesTable:
    return AnalysesTable(fieldnames=tuple(fieldnames), rows=tuple(rows))


def test_validate_accepts_a_conforming_row():
    table = _table(list(_MINIMAL_ROW.keys()), [dict(_MINIMAL_ROW)])

    assert validate_analyses(table) == []


def test_validate_rejects_out_of_vocabulary_value():
    row = {**_MINIMAL_ROW, "stored_effect_scale": "z_score"}
    table = _table(list(row.keys()), [row])

    errors = validate_analyses(table)

    assert len(errors) == 1
    assert "ieu-a-7" in errors[0]
    assert "stored_effect_scale" in errors[0]
    assert "z_score" in errors[0]


def test_validate_rejects_missing_required_column():
    fieldnames = [c for c in _MINIMAL_ROW if c != "sample_size_scope"]
    row = {k: v for k, v in _MINIMAL_ROW.items() if k != "sample_size_scope"}
    table = _table(fieldnames, [row])

    errors = validate_analyses(table)

    assert len(errors) == 1
    assert "sample_size_scope" in errors[0]


def test_validate_rejects_blank_value_in_a_present_required_column():
    row = {**_MINIMAL_ROW, "sample_size_scope": ""}
    table = _table(list(row.keys()), [row])

    errors = validate_analyses(table)

    assert len(errors) == 1
    assert "ieu-a-7" in errors[0]
    assert "sample_size_scope" in errors[0]


def test_validate_requires_case_control_counts_for_log_or():
    row = {k: v for k, v in _MINIMAL_ROW.items() if k not in ("n_cases", "n_controls")}
    table = _table(list(row.keys()), [row])

    errors = validate_analyses(table)

    assert len(errors) == 2
    assert any("no n_cases" in e for e in errors)
    assert any("no n_controls" in e for e in errors)


def test_classify_column_shared_core():
    assert classify_column("stored_effect_scale") is ColumnClass.SHARED_CORE
    assert classify_column("ancestry_prop_EUR") is ColumnClass.SHARED_CORE
    assert classify_column("ancestry_prop_AFR") is ColumnClass.SHARED_CORE


def test_classify_column_store_only():
    assert classify_column("completion_median_pearson_r") is ColumnClass.STORE_ONLY
    assert classify_column("completed_against") is ColumnClass.STORE_ONLY


def test_classify_column_registry_only():
    assert classify_column("checksum") is ColumnClass.REGISTRY_ONLY
    # A genuinely unknown column still classifies as registry-only, matching
    # the superset property: this module does not need to know every
    # registry build-input column name in advance.
    assert classify_column("some_future_registry_column") is ColumnClass.REGISTRY_ONLY


def test_to_json_schema_encodes_the_superset_property():
    schema = to_json_schema()

    assert schema["additionalProperties"] is True
    assert set(REQUIRED_COLUMNS) <= schema["properties"].keys()
    assert schema["required"] == list(REQUIRED_COLUMNS)
    assert "log_or" in schema["properties"]["stored_effect_scale"]["enum"]
    assert "sd" in schema["properties"]["stored_effect_scale"]["enum"]


@pytest.mark.parametrize(
    ("stored", "scope"),
    [
        (None, SampleSizeScope.ANALYSIS_LEVEL),
        ([np.nan, np.nan], SampleSizeScope.ANALYSIS_LEVEL),
        ([5000.0, 5000.0, 5000.0], SampleSizeScope.ANALYSIS_LEVEL),
        ([5000.0, 5001.0], SampleSizeScope.VARIANT_LEVEL),
        ([5000.0, np.nan, 5000.0], SampleSizeScope.VARIANT_LEVEL),
    ],
    ids=["no-n", "all-missing", "constant", "varies", "missing-among-present"],
)
def test_an_analysis_is_variant_level_exactly_when_its_stored_n_varies(
    stored: list[float] | None, scope: SampleSizeScope
) -> None:
    """Any variation flags it, a missing N among present ones included: one N that does
    not describe every row is not an Analysis-level N (ADR 0117, spec §8)."""
    values = None if stored is None else np.array(stored)
    assert sample_size_scope_of(values) is scope
