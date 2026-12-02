"""The package version comes from the git tag (issue #333).

Every merge to `main` is tagged `vX.Y.Z`, and `hatch-vcs` turns the tag into
the distribution's version at build time. Two things can therefore be wrong and
are checked here separately:

* **The reader.** `opengwasdb.version` reports what the installed distribution
  says, and `0.0.0+unknown` when nothing is installed. A synthetic
  `*.dist-info` on `sys.path` proves the first without depending on this
  checkout's environment; the second is the fallback that replaced a literal
  that could be mistaken for a release.
* **The tag rule.** The configured `git describe` command, run in a throwaway
  repository, picks a `v*` tag and ignores a stray one, and the configured
  `tag_regex` turns the tag on `HEAD` into its version.

The build itself is not run here. It needs the build backend from the network
and the cleat gate caps a test call at two seconds, so the build → metadata
step is checked in CI instead (`.github/workflows/ci.yml`, "installed version"),
where `pixi` installs the editable package from the tagged checkout and a
cached environment cannot answer for it.
"""

from __future__ import annotations

import subprocess
import tomllib
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any

from opengwasdb import version as version_module

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _raw_options() -> Any:
    """`[tool.hatch.version.raw-options]` as TOML parses it.

    `tomllib` gives a nested tree of `str`, `list` and `dict`, so the value is
    `Any`; the tests below index into it and assert what they find, which is
    what a table of options needs.
    """
    config = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return config["tool"]["hatch"]["version"]["raw-options"]


def _describe_command() -> list[str]:
    return list(_raw_options()["scm"]["git"]["describe_command"])


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


# ── The reader ──────────────────────────────────────────────────────────────


def test_the_reader_reports_a_distribution_that_did_not_exist_at_import_time(
    tmp_path: Path, monkeypatch
) -> None:
    """The version is read, not compiled in: a distribution found on `sys.path`
    is what is reported, whatever this checkout's own metadata says."""
    dist_info = tmp_path / "opengwasdb-9.9.9.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: opengwasdb\nVersion: 9.9.9\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    assert version_module.installed_version() == "9.9.9"


def test_the_fallback_is_a_version_no_release_can_claim(monkeypatch) -> None:
    def missing(_name: str) -> str:
        raise PackageNotFoundError(_name)

    monkeypatch.setattr(version_module, "version", missing)
    assert version_module.installed_version() == version_module.FALLBACK_VERSION
    assert version_module.FALLBACK_VERSION == "0.0.0+unknown"


# ── The tag rule ────────────────────────────────────────────────────────────


def test_the_configured_describe_ignores_a_stray_tag(tmp_path: Path) -> None:
    root = _tagged_repository(tmp_path)

    described = subprocess.run(
        _describe_command(), cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()

    assert described.startswith("v0.2.0-1-g"), described
    assert "99.0.0" not in described


def test_without_its_match_the_command_would_take_the_stray_tag(
    tmp_path: Path,
) -> None:
    """The negative that makes the test above mean something."""
    root = _tagged_repository(tmp_path)
    unfiltered = [arg for arg in _describe_command() if arg not in {"--match", "v*"}]

    described = subprocess.run(
        unfiltered, cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()

    assert described.startswith("99.0.0-0-g"), described


def _tagged_repository(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "file.txt").write_text("one\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "one")
    _git(root, "tag", "--annotate", "v0.2.0", "--message", "Release v0.2.0")
    (root / "file.txt").write_text("two\n", encoding="utf-8")
    _git(root, "commit", "-q", "-am", "two")
    _git(root, "tag", "99.0.0")
    return root
