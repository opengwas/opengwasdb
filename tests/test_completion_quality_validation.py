"""Completion's quality counts describe stored cells, not merely planned fills (#361)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from shutil import copytree

import pytest
from test_completion_long_alids import LONG, _dense

from opengwasdb.validation import validate_store

RULE = "completion.quality_counts"


@pytest.fixture(scope="module")
def quality_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _dense(tmp_path_factory.mktemp("quality"), LONG)


@pytest.fixture
def completed(quality_seed: Path, tmp_path: Path) -> Path:
    return copytree(quality_seed, tmp_path / "completed.opengwasdb")


def test_a_quality_count_that_is_not_a_non_negative_integer_fails_the_rule_alone(
    completed: Path,
) -> None:
    """The rule reads each row's counts and refuses one it cannot (#362)."""
    with sqlite3.connect(completed / "index.sqlite") as db:
        db.execute("UPDATE completion_quality SET n_imputed = 1.5")

    result = validate_store(completed, rules={RULE})

    assert result.failed() == {RULE}, result.errors


def test_a_selected_count_rule_cannot_pass_without_its_quality_table(completed: Path) -> None:
    with sqlite3.connect(completed / "index.sqlite") as db:
        db.execute("DROP TABLE completion_quality")
    result = validate_store(completed, rules={RULE})
    assert result.failed() == {RULE}, result.errors
    assert "cannot be counted" in result.errors[0]
