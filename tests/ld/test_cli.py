"""`opengwasdb ld`: its exit statuses, its place under the engine CLI, and its refusal of the
`OGLD_*` variables it replaces (#457)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import store_copies

from opengwasdb.ld import cli, env

STORE = store_copies.TEST_STORE


def test_a_store_that_breaks_a_rule_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = store_copies.copy_store(tmp_path / "broken")
    victim = next(p for p in sorted(broken.rglob("c")) if p.is_dir() and "partners" in p.parts)
    shutil.rmtree(victim)
    assert cli.main(["validate", str(broken)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_a_refusal_exits_2_and_names_the_command(capsys: pytest.CaptureFixture[str]) -> None:
    # k = 10 (the default) with no PC File is refused before anything is read.
    argv = [
        "build", "out", "--pgen", "x.pgen", "--keep", "k", "--panel-id", "p", "--ancestry", "a",
        "--genotype-source", "g", "--r-scale", "511", "--t-partner", "0.01",
        "--byte-genome", "g.bytes",
    ]  # fmt: skip
    assert cli.main(argv) == 2
    assert capsys.readouterr().err.startswith("opengwasdb ld build: ")


# ------------------------------------------------------------------ the old variable names


@pytest.mark.parametrize(
    ("old", "new"),
    [("OGLD_KEEP", "OPENGWASDB_LD_KEEP")],
)
def test_an_old_variable_is_refused_by_the_cli_naming_its_replacement(
    old: str, new: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(old, "x")
    assert cli.main(["info", str(STORE)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("opengwasdb ld info: ") and f"{old} is now {new}" in err
    assert err.count("is now") == 1 and len(err.splitlines()) == 1, "reported once"


def test_the_new_name_is_read_and_the_old_one_is_not_a_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENGWASDB_LD_KEEP", raising=False)
    assert env.read("OPENGWASDB_LD_KEEP", "dflt") == "dflt"
    monkeypatch.setenv("OPENGWASDB_LD_KEEP", "mine")
    assert env.read("OPENGWASDB_LD_KEEP", "dflt") == "mine"
    with pytest.raises(ValueError, match="not an OPENGWASDB_LD_"):
        env.read("HOME", "")
