"""A test marked `realdata` or `acceptance` outside its directory is refused (CONTRIBUTING.md).

Both marks are deselected by the default tier, and the directories' conftests add them by
location, so a test that carries one anywhere else runs in no tier. `tests/ld/tier_markers.py`
finds such a test and `tests/conftest.py` makes it a collection error."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.ld.tier_markers import misplaced, refuse_misplaced, unasked

ROOT = Path(__file__).resolve().parent


def item(path: str, *marks: str) -> SimpleNamespace:
    return SimpleNamespace(
        path=ROOT / path,
        nodeid=path,
        get_closest_marker=lambda name: name if name in marks else None,
        iter_markers=lambda: iter(SimpleNamespace(name=name) for name in marks),
    )


def test_a_test_in_its_own_directory_carries_its_mark_without_complaint() -> None:
    items = [item("realdata/test_a.py", "realdata"), item("acceptance/test_b.py", "acceptance")]
    assert misplaced(items, ROOT) == []


def test_a_misplaced_test_is_a_collection_error_naming_it() -> None:
    with pytest.raises(pytest.UsageError, match="not under tests/realdata/"):
        refuse_misplaced([item("test_x.py", "realdata")], ROOT)


def _dropped(expression: str) -> list[str]:
    items = [item("realdata/a.py", "ld", "realdata"), item("acceptance/b.py", "ld", "acceptance")]
    items.append(item("test_c.py", "ld"))
    return [i.nodeid for i in unasked(items, expression)]


# What the hook takes out. An item it keeps may still be deselected by pytest's own `-m`.
BOTH = ["realdata/a.py", "acceptance/b.py"]


@pytest.mark.parametrize(
    ("expression", "dropped"),
    [("", BOTH), ("realdata", [])],
)
def test_a_tier_is_kept_only_when_the_run_s_m_needs_it(expression: str, dropped: list[str]) -> None:
    assert _dropped(expression) == dropped
