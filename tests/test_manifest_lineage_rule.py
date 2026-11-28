"""The validation rule `manifest.lineage` (spec §2b, §20.0; ADR 0109 §9, #521).

The release under test is a copy of `splice_releases`' seed with a lineage entry written by
hand: one that says the release is its parent less `x` and `y`, which it never held. Every
case edits that entry and reads what the rule says; none needs a splice.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from splice_releases import copied

from opengwasdb.validation import validate_store
from opengwasdb.validation.rule import failed_words


def _entry() -> dict[str, Any]:
    return {
        "source_release_id": "parent", "source_fingerprint": {"sha256": "0" * 64},
        "increment_release_id": None, "added": [], "dropped": ["x", "y"],
        "n_analyses_before": 7, "n_analyses_after": 5, "source_record": None,
        "reason": "test", "at": "2026-11-28T00:00:00+00:00", "tool": "test",
        "opengwasdb_version": "0", "opengwasdb_git_hash": None,
    }


@pytest.fixture
def lineaged(splice_seed: Path, tmp_path: Path) -> Callable[[dict[str, Any]], list[str]]:
    """Write a lineage entry into a copy of the seed, and return the rule's errors."""
    copy = copied(splice_seed, tmp_path)
    path = copy / "manifest.json"
    manifest = json.loads(path.read_text())

    def errors(entry: dict[str, Any]) -> list[str]:
        manifest["provenance"]["lineage"] = [entry]
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        result = validate_store(copy, rules=["manifest.lineage"])
        crashed = [e for e in result.errors if e.startswith(failed_words(Exception()))]
        assert not crashed, crashed
        return result.errors

    return errors


def test_an_entry_that_holds_to_the_release_passes(lineaged: Any) -> None:
    assert lineaged(_entry()) == []


def test_counts_that_do_not_hold_are_named(lineaged: Any) -> None:
    errors = lineaged({**_entry(), "n_analyses_after": 4})
    assert any("analyses.tsv holds 5" in e for e in errors), errors
    errors = lineaged({**_entry(), "dropped": ["x", "b"]})
    assert any("'b'" in e and "still holds" in e for e in errors), errors


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("n_analyses_before", "7"),
        ("n_analyses_after", 5.0),
        ("n_analyses_after", True),
        ("dropped", "xy"),
        ("added", None),
        ("dropped", ["x", 2]),
    ],
)
def test_a_malformed_field_is_a_named_finding_never_a_crash(
    lineaged: Any, key: str, value: Any
) -> None:
    errors = lineaged({**_entry(), key: value})
    assert any(key in e and ("integer" in e or "list of analysis_id" in e) for e in errors), (
        errors
    )
