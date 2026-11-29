"""`scripts/check_distributions.py` and `scripts/smoke_test_installed.py` (#438).

The archive checks run on small archives built here, shaped as hatchling shapes
them, so each defect a real build can carry -- a dropped resource, a stray
file, a bloated source archive, two versions, the wrong licence -- is put in
one at a time and must be named. CI runs both scripts on the real build; the
smoke test's own checks need an installed wheel, so only the two that must
refuse the developer's editable install are exercised here.
"""

from __future__ import annotations

import io
import re
import tarfile
import zipfile
from pathlib import Path

import pytest
from script_modules import load_script

import opengwasdb

check_distributions = load_script("check_distributions")
smoke = load_script("smoke_test_installed")

REPO = Path(__file__).resolve().parent.parent
VERSION = "1.2.3"
LICENCE = b"the licence text\n"
EXPRESSION = "LicenseRef-Test"
URLS = {"Repository": "https://example.org/repo", "Issues": "https://example.org/issues"}
PACKAGE_FILES = {
    "opengwasdb/__init__.py": b"",
    "opengwasdb/readers/column_maps/gwas-ssf.toml": b"[map]\n",
}
EXPECTED = check_distributions.Expected(
    tracked=frozenset(PACKAGE_FILES),
    sdist_top_level=frozenset(
        {"PKG-INFO", "pyproject.toml", ".gitignore", "opengwasdb", "README.md", "LICENSE"}
    ),
    licence_expression=EXPRESSION,
    licence_text=LICENCE,
    project_urls=URLS,
    requirements={"ogquery": frozenset({">=0.5", "<0.6"})},
)


def _metadata(
    version: str = VERSION,
    expression: str = EXPRESSION,
    requires: tuple[str, ...] = ("numpy<2.5,>=2.0", "ogquery<0.6,>=0.5"),
) -> bytes:
    lines = [
        "Metadata-Version: 2.4",
        "Name: opengwasdb",
        f"Version: {version}",
        f"License-Expression: {expression}",
        "License-File: LICENSE",
    ]
    lines += [f"Project-URL: {label}, {url}" for label, url in URLS.items()]
    lines += [f"Requires-Dist: {requirement}" for requirement in requires]
    return ("\n".join(lines) + "\n\n").encode()


def _sdist_files(version: str = VERSION) -> dict[str, bytes]:
    return {
        **PACKAGE_FILES,
        "PKG-INFO": _metadata(version),
        "pyproject.toml": b"",
        "README.md": b"",
        "LICENSE": LICENCE,
    }


def _wheel_files(version: str = VERSION) -> dict[str, bytes]:
    info = f"opengwasdb-{version}.dist-info"
    return {
        **PACKAGE_FILES,
        f"{info}/METADATA": _metadata(version),
        f"{info}/WHEEL": b"",
        f"{info}/RECORD": b"",
        f"{info}/licenses/LICENSE": LICENCE,
    }


def _write(
    dist: Path,
    sdist: dict[str, bytes],
    wheel: dict[str, bytes],
    version: str = VERSION,
    wheel_version: str | None = None,
) -> Path:
    dist.mkdir(exist_ok=True)
    with tarfile.open(dist / f"opengwasdb-{version}.tar.gz", "w:gz") as tar:
        for name, content in sdist.items():
            member = tarfile.TarInfo(f"opengwasdb-{version}/{name}")
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
    wheel_name = f"opengwasdb-{wheel_version or version}-py3-none-any.whl"
    with zipfile.ZipFile(dist / wheel_name, "w") as archive:
        for name, content in wheel.items():
            archive.writestr(name, content)
    return dist


def _problems(
    tmp_path: Path,
    sdist: dict[str, bytes] | None = None,
    wheel: dict[str, bytes] | None = None,
    required: str | None = None,
) -> list[str]:
    dist = _write(tmp_path / "dist", sdist or _sdist_files(), wheel or _wheel_files())
    result: list[str] = check_distributions.check(dist, EXPECTED, required)
    return result


def test_archives_holding_what_the_repository_says_pass(tmp_path: Path) -> None:
    dist = _write(tmp_path / "dist", _sdist_files(), _wheel_files())
    sdist, wheel = check_distributions.find_archives(dist)
    # The fixture is the shape being judged: a resource beside the code, in both.
    assert (
        "opengwasdb/readers/column_maps/gwas-ssf.toml"
        in check_distributions.read_wheel(wheel).files
    )
    assert (
        "opengwasdb/readers/column_maps/gwas-ssf.toml"
        in check_distributions.read_sdist(sdist).files
    )
    assert check_distributions.check(dist, EXPECTED, VERSION) == []


def test_a_wheel_that_dropped_a_resource_is_refused(tmp_path: Path) -> None:
    wheel = _wheel_files()
    del wheel["opengwasdb/readers/column_maps/gwas-ssf.toml"]
    assert _problems(tmp_path, wheel=wheel) == [
        f"opengwasdb-{VERSION}-py3-none-any.whl: missing "
        "opengwasdb/readers/column_maps/gwas-ssf.toml"
    ]


def test_a_package_file_git_does_not_track_is_refused(tmp_path: Path) -> None:
    sdist = {**_sdist_files(), "opengwasdb/scratch.py": b""}
    assert _problems(tmp_path, sdist=sdist) == [
        f"opengwasdb-{VERSION}.tar.gz: not tracked by git: opengwasdb/scratch.py"
    ]


def test_repository_content_in_the_source_archive_is_refused(tmp_path: Path) -> None:
    sdist = {**_sdist_files(), "docs/benchmark-output/report.html": b"<html>"}
    assert _problems(tmp_path, sdist=sdist) == [
        f"opengwasdb-{VERSION}.tar.gz: unexpected top-level entry docs"
    ]


def test_a_stray_wheel_file_is_refused(tmp_path: Path) -> None:
    wheel = {**_wheel_files(), "tests/test_x.py": b""}
    assert _problems(tmp_path, wheel=wheel) == [
        f"opengwasdb-{VERSION}-py3-none-any.whl: unexpected file tests/test_x.py"
    ]


def test_archives_of_two_versions_are_refused(tmp_path: Path) -> None:
    dist = _write(tmp_path / "dist", _sdist_files(), _wheel_files("1.2.4"), wheel_version="1.2.4")
    assert check_distributions.check(dist, EXPECTED) == [
        "the archives disagree on the version: ['1.2.3', '1.2.4']"
    ]


def test_archives_not_of_the_required_version_are_refused(tmp_path: Path) -> None:
    assert _problems(tmp_path, required="1.2.4") == [
        "the archives are version 1.2.3, not the required 1.2.4"
    ]


def test_a_licence_text_that_is_not_the_repository_s_is_refused(tmp_path: Path) -> None:
    sdist = {**_sdist_files(), "LICENSE": b"MIT\n"}
    assert _problems(tmp_path, sdist=sdist) == [
        f"opengwasdb-{VERSION}.tar.gz: LICENSE is not the repository's LICENSE"
    ]


def test_a_declared_licence_that_is_not_pyproject_s_is_refused(tmp_path: Path) -> None:
    info = f"opengwasdb-{VERSION}.dist-info/METADATA"
    wheel = {**_wheel_files(), info: _metadata(expression="MIT")}
    assert _problems(tmp_path, wheel=wheel) == [
        f"opengwasdb-{VERSION}-py3-none-any.whl: License-Expression is 'MIT', "
        f"pyproject.toml declares {EXPRESSION!r}"
    ]


def _wheel_requiring(*requires: str) -> dict[str, bytes]:
    files = _wheel_files()
    files[f"opengwasdb-{VERSION}.dist-info/METADATA"] = _metadata(requires=requires)
    return files


def test_a_wheel_that_does_not_require_ogquery_is_refused(tmp_path: Path) -> None:
    problems = _problems(tmp_path, wheel=_wheel_requiring("numpy<2.5,>=2.0"))
    assert problems == ["opengwasdb-1.2.3-py3-none-any.whl: Requires-Dist has no ogquery"]


def test_a_wheel_requiring_another_range_of_ogquery_is_refused(tmp_path: Path) -> None:
    problems = _problems(tmp_path, wheel=_wheel_requiring("ogquery>=0.6"))
    assert len(problems) == 1
    assert "ogquery ['>=0.6'] is not pyproject.toml's ['<0.6', '>=0.5']" in problems[0]


@pytest.mark.parametrize(
    "marker",
    [
        'python_version < "3.12"',
        'python_version<"3.12"',
        'extra=="dev"',
        "extra == 'dev'",
        'sys_platform == "win32"',
    ],
)
def test_a_marked_ogquery_does_not_count_as_the_dependency(tmp_path: Path, marker: str) -> None:
    """The right range behind an environment marker is no dependency for an install that the
    marker excludes, so a wheel that declares it only so is refused, however the marker is
    spelled."""
    wheel = _wheel_requiring(f"ogquery>=0.5,<0.6; {marker}")
    problems = _problems(tmp_path, wheel=wheel)
    assert problems == [
        "opengwasdb-1.2.3-py3-none-any.whl: Requires-Dist has no unconditional ogquery "
        f"(only `ogquery>=0.5,<0.6; {marker}`)"
    ]


def test_anything_but_one_sdist_and_one_wheel_is_refused(tmp_path: Path) -> None:
    dist = _write(tmp_path / "dist", _sdist_files(), _wheel_files())
    (dist / "opengwasdb-1.2.2.tar.gz").write_bytes(b"")
    with pytest.raises(check_distributions.DistributionError, match="exactly one"):
        check_distributions.find_archives(dist)


#: The comment that marks epic #525's git pin of ogquery as temporary (pyproject.toml).
_TEMPORARY_PIN = "TEMPORARY (epic #525)"


def _ogquery_pin(pyproject: str) -> tuple[str, frozenset[str]]:
    """The comment block directly above `[project]`'s unconditional ogquery requirement,
    and that requirement's specifiers."""
    lines = pyproject.splitlines()
    (at,) = [i for i, line in enumerate(lines) if line.strip().startswith('"ogquery>')]
    above = []
    for line in reversed(lines[:at]):
        if not line.strip().startswith("#"):
            break
        above.append(line)
    _name, specifiers = check_distributions._requirement_parts(lines[at].strip().strip('",'))
    return "\n".join(reversed(above)), specifiers


def _ogquery_pin_problem(pyproject: str) -> str | None:
    """What is wrong with the ogquery range `pyproject.toml` declares, or None.

    A release pin is the normal form, ``>=M.m,<M.(m+1)``. Epic #525 pins ogquery by git
    until ogquery's release at the epic's end, and a git build is versioned
    ``M.m.(p+1).devN``, which ``>=M.m`` would also admit from a stale release; so
    while the comment at the pin says it is temporary under the epic, and only then,
    the floor is ``>=M.m.p.dev0`` instead. Nothing else passes."""
    comment, specifiers = _ogquery_pin(pyproject)
    temporary = _TEMPORARY_PIN in comment
    floors = [s.removeprefix(">=") for s in specifiers if s.startswith(">=")]
    ceilings = [s.removeprefix("<") for s in specifiers if s.startswith("<") and s[1] != "="]
    if len(specifiers) != 2 or len(floors) != 1 or len(ceilings) != 1:
        return f"ogquery {sorted(specifiers)} is not one floor and one ceiling"
    floor = re.fullmatch(r"(\d+)\.(\d+)\.\d+\.dev0" if temporary else r"(\d+)\.(\d+)", floors[0])
    if floor is None:
        form = "M.m.p.dev0, as the temporary pin" if temporary else "M.m, a release's"
        return f"ogquery's floor {floors[0]} is not {form}"
    major, minor = int(floor[1]), int(floor[2])
    if ceilings[0] != f"{major}.{minor + 1}":
        return f"ogquery's ceiling {ceilings[0]} is not {major}.{minor + 1}"
    return None


_RELEASE_COMMENT = "  # 0.6 the index-space guard (opengwas/ogquery#13).\n"
_TEMPORARY_COMMENT = (
    "  # TEMPORARY (epic #525): pinned by git to ogquery's integration branch until its\n"
    "  # release at the end of the epic.\n"
)


def _pyproject(comment: str, requirement: str) -> str:
    return f'dependencies = [\n{comment}  "{requirement}",\n  "numpy>=2.0,<2.5",\n]\n'


@pytest.mark.parametrize(
    ("comment", "requirement", "problem"),
    [
        (_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7", None),
        (_RELEASE_COMMENT, "ogquery>=0.7,<0.8", None),
        (_RELEASE_COMMENT, "ogquery>=0.6.1.dev0,<0.7", "floor 0.6.1.dev0 is not M.m, a release's"),
        (_TEMPORARY_COMMENT.replace("#525", "#999"), "ogquery>=0.6.1.dev0,<0.7",
         "floor 0.6.1.dev0 is not M.m, a release's"),
        (_TEMPORARY_COMMENT, "ogquery>=0.7,<0.8", "floor 0.7 is not M.m.p.dev0"),
        (_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev3,<0.7", "floor 0.6.1.dev3 is not M.m.p.dev0"),
        (_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.8", "ceiling 0.8 is not 0.7"),
        (_RELEASE_COMMENT, "ogquery>=0.7,<1.0", "ceiling 1.0 is not 0.8"),
        (_RELEASE_COMMENT, "ogquery>=0.7", "is not one floor and one ceiling"),
        ("", "ogquery>=0.7,<0.8", None),
    ],
)
def test_the_ogquery_pin_is_a_release_s_unless_marked_temporary_under_epic_525(
    comment: str, requirement: str, problem: str | None
) -> None:
    """The temporary git-pin floor passes only beside the comment that marks it so; a
    release's range passes only without it; nothing else passes."""
    pyproject = _pyproject(comment, requirement)
    assert _ogquery_pin(pyproject)[0] == comment.rstrip("\n")
    found = _ogquery_pin_problem(pyproject)
    if problem is None:
        assert found is None
    else:
        assert found is not None and problem in found


def test_the_repository_expects_its_resources_licence_and_urls() -> None:
    expected = check_distributions.expected_from_repository(REPO)
    assert "opengwasdb/readers/column_maps/gwas-ssf.toml" in expected.tracked
    assert expected.licence_expression == "GPL-3.0-only"
    pyproject = (REPO / "pyproject.toml").read_text()
    assert expected.requirements == {"ogquery": _ogquery_pin(pyproject)[1]}
    assert _ogquery_pin_problem(pyproject) is None
    assert expected.licence_text.lstrip().startswith(b"GNU GENERAL PUBLIC LICENSE\n")
    assert expected.sdist_top_level == {
        "PKG-INFO",
        "pyproject.toml",
        ".gitignore",
        "opengwasdb",
        "README.md",
        "LICENSE",
    }
    assert set(expected.project_urls) >= {"Repository", "Issues", "Documentation"}


def test_the_smoke_test_refuses_a_package_imported_from_a_checkout() -> None:
    # Under Pixi the package is this checkout's, installed editable: exactly
    # what the smoke test exists to tell apart from an installed wheel.
    assert Path(opengwasdb.__file__).resolve().is_relative_to(REPO)
    with pytest.raises(smoke.SmokeTestFailure, match="a checkout is on the import path"):
        smoke.check_import_location()


def test_the_smoke_test_refuses_a_version_other_than_the_built_one() -> None:
    with pytest.raises(smoke.SmokeTestFailure, match="the wheel was built as 0.0.1"):
        smoke.check_version("0.0.1")


def test_the_smoke_test_expects_what_the_checkout_returns_and_documents(tmp_path: Path) -> None:
    # CI runs the smoke test only on a built wheel, and not on a required
    # check, so a change to the query output once left it expecting rows the
    # package no longer returned (#466's `beta`), and publishing would have
    # failed. Run its tiny-Store check here against this checkout's command,
    # and hold getting-started.md to the same rows.
    rows = smoke.EXPECTED_PHEWAS.splitlines()
    assert rows[0].startswith("analysis_id\t") and len(rows) == 3
    documented = (REPO / "docs" / "getting-started.md").read_text()
    assert smoke.EXPECTED_PHEWAS in documented
    smoke.check_tiny_store(smoke.installed_command(), REPO / "docs" / "examples" / "tiny", tmp_path)
