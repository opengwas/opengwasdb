"""`store.convert.require_valid_staged_release`: the one publish gate a staged release passes
(issue #164), shared by convert, the rewrite to 0.3.0 and splice (#521)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from opengwasdb.store import convert
from opengwasdb.validation.rule import Finding, Severity, ValidationResult


class _Refused(Exception):
    pass


def _validated(monkeypatch: pytest.MonkeyPatch, result: ValidationResult) -> dict[str, Any]:
    """Stand `validate_store` in with `result`, and record what it was asked."""
    asked: dict[str, Any] = {}

    def validate_store(path: Path, **kwargs: Any) -> ValidationResult:
        asked.update(path=path, **kwargs)
        return result

    monkeypatch.setattr(convert, "validate_store", validate_store)
    return asked


def test_it_validates_with_the_ld_stores_and_returns_the_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The verdict is what `validate --format json` prints, so a caller that reports it
    (splice, ADR 0112 §12) runs no second `validate`."""
    warning = Finding(rule="r", target="t", severity=Severity.WARNING, message="careful")
    asked = _validated(monkeypatch, ValidationResult(findings=(warning,)))
    verdict = convert.require_valid_staged_release(
        tmp_path, tmp_path / "out", ld_stores={"EUR": "ld"}, ld_stores_y={"EUR": "y"},
        ld_stores_mt={"EUR": "mt"}, n_workers=3
    )
    assert asked == {
        "path": tmp_path, "ld_stores": {"EUR": "ld"}, "ld_stores_y": {"EUR": "y"},
        "ld_stores_mt": {"EUR": "mt"}, "n_workers": 3,
    }
    assert verdict == {"ok": True, "errors": [], "warnings": ["careful"],
                       "findings": [warning.as_dict()]}


def test_a_failing_release_is_refused_and_its_errors_go_where_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    error = Finding(rule="r", target="t", severity=Severity.ERROR, message="broken")
    _validated(monkeypatch, ValidationResult(findings=(error,)))
    stream = io.StringIO()
    with pytest.raises(_Refused, match="1 validation error"):
        convert.require_valid_staged_release(
            tmp_path, tmp_path / "out", error=_Refused, what="spliced", stream=stream
        )
    assert stream.getvalue() == "  ERROR broken\n"
