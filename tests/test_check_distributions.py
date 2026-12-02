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
import tomllib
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


#: The marker of an epic's temporary git pin of ogquery: the exact phrase, naming the epic,
#: opening a comment line of the block above `[project]`'s ogquery requirement (pyproject.toml).
#: Epic #525 used it first (e760b0da), and #526 for #538's reader.
_TEMPORARY_MARKER = re.compile(r"\s*#\s*TEMPORARY \(epic #\d+\)")
#: What a temporary pin pins: an ogquery commit, by its full hash (`rev`) or by a branch.
_OGQUERY_GIT = "https://github.com/opengwas/ogquery"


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


def _locked_ogquery(lock: str) -> tuple[str, str]:
    """The source and version `pixi.lock` records for ogquery's package entry."""
    lines = lock.splitlines()
    (at,) = [i for i, line in enumerate(lines) if line == "  name: ogquery"]
    source, version = lines[at - 1], lines[at + 1]
    if not source.startswith("- pypi: ") or not version.startswith("  version: "):
        raise ValueError(f"pixi.lock's ogquery entry is not shaped as expected: {source!r}")
    return source.removeprefix("- pypi: "), version.removeprefix("  version: ")


def _ogquery_pin_problem(pyproject: str, lock: str) -> str | None:
    """What is wrong with how `pyproject.toml` and `pixi.lock` pin ogquery, or None.

    A release pin is the normal form: `[project]` requires ``>=M.m,<M.(m+1)``, and pixi
    pins that same range, not a git source. An epic may pin ogquery by git until its
    release, and a git build is versioned ``M.m.p.devN``; so while the marker opens a line
    of the comment at the requirement, and only then, pixi must pin an ogquery commit by
    git -- by `rev`, its full hash, or by `branch` -- the lock must hold a build of exactly
    that ref, and the floor must be that build's own ``M.m.p.dev0``, which no older build
    and no stale release satisfies. Nothing else passes."""
    comment, specifiers = _ogquery_pin(pyproject)
    temporary = any(_TEMPORARY_MARKER.match(line) for line in comment.splitlines())
    pixi = tomllib.loads(pyproject)["tool"]["pixi"]["pypi-dependencies"]["ogquery"]
    floors = [s.removeprefix(">=") for s in specifiers if s.startswith(">=")]
    ceilings = [s.removeprefix("<") for s in specifiers if s.startswith("<") and s[1] != "="]
    if len(specifiers) != 2 or len(floors) != 1 or len(ceilings) != 1:
        return f"ogquery {sorted(specifiers)} is not one floor and one ceiling"
    floor = floors[0]
    problem = (
        _temporary_pin_problem(floor, pixi, lock) if temporary
        else _release_pin_problem(floor, specifiers, pixi)
    )
    if problem is not None:
        return problem
    major, minor = (int(part) for part in floor.split(".")[:2])
    if ceilings[0] != f"{major}.{minor + 1}":
        return f"ogquery's ceiling {ceilings[0]} is not {major}.{minor + 1}"
    return None


def _temporary_pin_problem(floor: str, pixi: dict[str, object], lock: str) -> str | None:
    if str(pixi.get("git", "")).removesuffix(".git") != _OGQUERY_GIT:
        return f"the temporary pin {pixi} is not a git pin of {_OGQUERY_GIT}"
    refs = [(kind, str(pixi[kind])) for kind in ("rev", "branch") if kind in pixi]
    if len(refs) != 1:
        return f"the temporary pin {pixi} names neither one rev nor one branch"
    kind, ref = refs[0]
    if kind == "rev" and not re.fullmatch(r"[0-9a-f]{40}", ref):
        return f"the temporary pin's rev {ref!r} is not a full commit hash"
    source, version = _locked_ogquery(lock)
    built = f"git+{_OGQUERY_GIT}.git?{kind}={ref.replace('/', '%2F')}#"
    if not source.startswith(built) or (kind == "rev" and not source.endswith(f"#{ref}")):
        return f"pixi.lock's ogquery is {source}, not a build of {kind} {ref}"
    build = re.fullmatch(r"(\d+\.\d+\.\d+)\.dev\d+(\+[0-9a-z.]+)?", version)
    if build is None:
        return f"pixi.lock's ogquery {version} is not a git build's version"
    if floor != f"{build[1]}.dev0":
        return f"ogquery's floor {floor} is not the locked build's {build[1]}.dev0"
    return None


def _release_pin_problem(
    floor: str, specifiers: frozenset[str], pixi: dict[str, object]
) -> str | None:
    if not re.fullmatch(r"\d+\.\d+", floor):
        return f"ogquery's floor {floor} is not M.m, a release's"
    if "git" in pixi:
        return f"ogquery is pinned by git ({pixi}) with no {_TEMPORARY_MARKER.pattern} marker"
    pinned = check_distributions._requirement_parts(f"ogquery{pixi.get('version', '')}")[1]
    if pinned != specifiers:
        return f"pixi pins ogquery {sorted(pinned)}, not [project]'s {sorted(specifiers)}"
    return None


_RELEASE_COMMENT = "  # 0.6 the index-space guard (opengwas/ogquery#13).\n"
_TEMPORARY_COMMENT = (
    "  # TEMPORARY (epic #525): pinned by git to ogquery's integration branch until its\n"
    "  # release at the end of the epic.\n"
)
_GIT_PIN = (
    '{ git = "https://github.com/opengwas/ogquery.git", branch = "orch/525-cpra", '
    'extras = ["genotype"] }'
)
_GIT_BUILD = "0.6.1.dev11+g945737c8f"
_REV = "945737c8ffadc31d44984d9a4b6d4eb3c0f6a15b"
_REV_PIN = (
    f'{{ git = "https://github.com/opengwas/ogquery.git", rev = "{_REV}", '
    'extras = ["genotype"] }'
)
_REV_SOURCE = f"git+https://github.com/opengwas/ogquery.git?rev={_REV}#{_REV}"
_GIT_SOURCE = (
    "git+https://github.com/opengwas/ogquery.git?branch=orch%2F525-cpra#945737c8ffadc31d4498"
)


def _release_pin(spec: str) -> str:
    return f'{{ version = "{spec}", extras = ["genotype"] }}'


def _pin_files(
    comment: str, requirement: str, pixi: str = _GIT_PIN, version: str = _GIT_BUILD,
    source: str = _GIT_SOURCE,
) -> tuple[str, str]:
    pyproject = (
        f'[project]\ndependencies = [\n{comment}  "{requirement}",\n  "numpy>=2.0,<2.5",\n]\n\n'
        f"[tool.pixi.pypi-dependencies]\nogquery = {pixi}\n"
    )
    lock = f"- pypi: {source}\n  name: ogquery\n  version: {version}\n  requires_dist:\n"
    return pyproject, lock


_RELEASED = {"pixi": _release_pin(">=0.7,<0.8"), "version": "0.7.0",
             "source": "https://files.pythonhosted.org/ogquery-0.7.0-py3-none-any.whl"}


@pytest.mark.parametrize(
    ("files", "problem"),
    [
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7"), None),
        (_pin_files(_RELEASE_COMMENT, "ogquery>=0.7,<0.8", **_RELEASED), None),
        (_pin_files("", "ogquery>=0.7,<0.8", **_RELEASED), None),
        # The temporary floor, or a git pin, without the marker.
        (_pin_files(_RELEASE_COMMENT, "ogquery>=0.6.1.dev0,<0.7"),
         "floor 0.6.1.dev0 is not M.m, a release's"),
        (_pin_files(_RELEASE_COMMENT, "ogquery>=0.7,<0.8"), "is pinned by git"),
        # Any epic's marker, and a pin by rev, the full commit hash its build was locked from.
        (_pin_files(_TEMPORARY_COMMENT.replace("#525", "#526"), "ogquery>=0.6.1.dev0,<0.7"),
         None),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7", pixi=_REV_PIN,
                    source=_REV_SOURCE), None),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7", pixi=_REV_PIN),
         f"not a build of rev {_REV}"),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7",
                    pixi=_REV_PIN.replace(_REV, _REV[:12]), source=_REV_SOURCE),
         "is not a full commit hash"),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7", pixi=_REV_PIN,
                    source=_REV_SOURCE.replace(f"#{_REV}", "#" + "0" * 40)),
         f"not a build of rev {_REV}"),
        (_pin_files(_TEMPORARY_COMMENT.replace("#525", "#issue"), "ogquery>=0.6.1.dev0,<0.7"),
         "floor 0.6.1.dev0 is not M.m, a release's"),
        (_pin_files("  # Not TEMPORARY (epic #525) any more.\n", "ogquery>=0.6.1.dev0,<0.7"),
         "floor 0.6.1.dev0 is not M.m, a release's"),
        (_pin_files("  # See below. TEMPORARY (epic #525)\n", "ogquery>=0.6.1.dev0,<0.7"),
         "floor 0.6.1.dev0 is not M.m, a release's"),
        # A temporary floor that is not the locked build's.
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.0.dev0,<0.7"),
         "floor 0.6.0.dev0 is not the locked build's 0.6.1.dev0"),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.99.dev0,<0.7"),
         "floor 0.6.99.dev0 is not the locked build's 0.6.1.dev0"),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev3,<0.7"),
         "floor 0.6.1.dev3 is not the locked build's 0.6.1.dev0"),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.7,<0.8"),
         "floor 0.7 is not the locked build's 0.6.1.dev0"),
        # The temporary pin somewhere else.
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7",
                    pixi=_GIT_PIN.replace("orch/525-cpra", "main")),
         "not a build of branch main"),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7",
                    pixi=_GIT_PIN.replace("opengwas/ogquery", "someone/ogquery")),
         "is not a git pin of https://github.com/opengwas/ogquery"),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7",
                    pixi=_release_pin(">=0.6.1.dev0,<0.7")),
         "is not a git pin of https://github.com/opengwas/ogquery"),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7",
                    source=_GIT_SOURCE.replace("orch%2F525-cpra", "main")),
         "not a build of branch orch/525-cpra"),
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.7", version="0.6.1"),
         "0.6.1 is not a git build's version"),
        # Ranges that are no pin's.
        (_pin_files(_TEMPORARY_COMMENT, "ogquery>=0.6.1.dev0,<0.8"), "ceiling 0.8 is not 0.7"),
        (_pin_files(_RELEASE_COMMENT, "ogquery>=0.7,<1.0",
                    **{**_RELEASED, "pixi": _release_pin(">=0.7,<1.0")}),
         "ceiling 1.0 is not 0.8"),
        (_pin_files(_RELEASE_COMMENT, "ogquery>=0.7", **_RELEASED),
         "is not one floor and one ceiling"),
        (_pin_files(_RELEASE_COMMENT, "ogquery>=0.7,<0.8", **{**_RELEASED, "pixi":
                    _release_pin(">=0.6,<0.8")}), "pixi pins ogquery ['<0.8', '>=0.6']"),
    ],
)
def test_the_ogquery_pin_is_a_release_s_unless_marked_temporary_under_an_epic(
    files: tuple[str, str], problem: str | None
) -> None:
    """The temporary git pin passes only beside an epic's marker, on the commit or branch the
    lock built, with the locked build's floor; a release's range passes only without it,
    pinned the same by pixi; nothing else passes."""
    pyproject, lock = files
    assert _locked_ogquery(lock)[1] in {_GIT_BUILD, "0.7.0", "0.6.1"}
    found = _ogquery_pin_problem(pyproject, lock)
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
    assert _ogquery_pin_problem(pyproject, (REPO / "pixi.lock").read_text()) is None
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
