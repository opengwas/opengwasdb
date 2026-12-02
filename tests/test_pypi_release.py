"""`scripts/pypi_release.py`: what PyPI is owed, and recovering it (#439).

The index is a dictionary here wherever the question is a rule -- which tags,
which files, which conflicts -- and a real HTTP server where the question is
how an answer is read, because "404 means no files, anything else is an
error" is exactly what a stubbed fetch would get wrong unnoticed. The GitHub
Release's copy goes through a stub `gh` on `PATH`, as `tests/test_release.py`
does.

The recovery cases are #437's acceptance criteria: after the GitHub Release but
before PyPI, after a partial upload, and a conflicting file.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from script_modules import load_script

# `pypi_release` imports its sibling `release`, which must be loaded first.
load_script("release")
pypi = load_script("pypi_release")

TAGS = {"v0.11.0": "a" * 40, "v0.12.0": "b" * 40, "v0.12.1": "c" * 40, "v0.13.0": "d" * 40}


def _names(version: str) -> tuple[str, str]:
    names: tuple[str, str] = pypi.distribution_names(version)
    return names


def _dist(tmp_path: Path, version: str) -> tuple[Path, dict[str, str]]:
    """A directory holding `version`'s two archives, and their sha256s."""
    dist = tmp_path / f"dist-{version}"
    dist.mkdir()
    hashes = {}
    for name in _names(version):
        content = f"the verified bytes of {name}".encode()
        (dist / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    return dist, hashes


class Index:
    """An index as a dictionary: (version) -> {filename: sha256}."""

    def __init__(self, held: dict[str, dict[str, str]] | None = None) -> None:
        self.held = held or {}
        self.asked: list[tuple[str, str]] = []

    def __call__(self, index: str, version: str) -> dict[str, str]:
        self.asked.append((index, version))
        return dict(self.held.get(version, {}))


def _owed(index: Index, first: str | None = "v0.12.0", **kwargs: object) -> list[str]:
    owed = pypi.plan(TAGS, index="pypi", first=first, lookup=index, **kwargs)
    return [release.tag for release in owed]


# ── The boundary ────────────────────────────────────────────────────────────


# ── Recovery ────────────────────────────────────────────────────────────────


def test_a_partial_upload_is_finished_with_only_the_missing_file(tmp_path: Path) -> None:
    dist, hashes = _dist(tmp_path, "0.12.1")
    sdist, wheel = _names("0.12.1")
    index = Index({"0.12.0": {}, "0.12.1": {sdist: hashes[sdist]}})
    (owed,) = [
        r
        for r in pypi.plan(TAGS, index="pypi", first="v0.12.1", lookup=index)
        if r.tag == "v0.12.1"
    ]
    assert owed.held == [sdist]
    upload = tmp_path / "upload"
    assert pypi.stage(dist, "0.12.1", index("pypi", "0.12.1"), upload) == [wheel]
    assert sorted(path.name for path in upload.iterdir()) == [wheel]


def test_a_conflicting_file_on_the_index_stops_the_run(tmp_path: Path) -> None:
    dist, hashes = _dist(tmp_path, "0.12.0")
    sdist, _ = _names("0.12.0")
    other = {sdist: "0" * 64}
    assert hashes[sdist] != other[sdist]
    with pytest.raises(pypi.ReleaseError, match="never replaced"):
        pypi.stage(dist, "0.12.0", other, tmp_path / "upload")
    assert not (tmp_path / "upload").exists()
    waits: list[float] = []
    with pytest.raises(pypi.ReleaseError, match="never replaced"):
        pypi.confirm(
            dist,
            "0.12.0",
            index="pypi",
            attempts=5,
            interval=1,
            lookup=Index({"0.12.0": other}),
            sleep=waits.append,
        )
    assert waits == []  # a difference in content is never waited out


def test_a_file_no_release_builds_on_the_index_stops_the_plan() -> None:
    index = Index({"0.12.0": {"opengwasdb-0.12.0-cp312-cp312-linux_x86_64.whl": "1" * 64}})
    with pytest.raises(pypi.ReleaseError, match="which no release builds"):
        _owed(index)


# ── Reading the index over HTTP ─────────────────────────────────────────────


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, tuple[int, bytes]]]:
    """A local index answering each path from a dictionary, 404 otherwise."""
    routes: dict[str, tuple[int, bytes]] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, body = routes.get(self.path, (404, b"not found"))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setitem(pypi.INDEXES, "pypi", f"http://127.0.0.1:{server.server_port}")
    yield routes
    server.shutdown()


def test_an_index_error_is_not_read_as_no_files(served: dict[str, tuple[int, bytes]]) -> None:
    served["/pypi/opengwasdb/0.12.0/json"] = (503, b"unavailable")
    with pytest.raises(pypi.ReleaseError, match="HTTP 503"):
        pypi.index_files("pypi", "0.12.0")
    served["/pypi/opengwasdb/0.12.0/json"] = (200, b'{"info": {}}')
    with pytest.raises(pypi.ReleaseError, match="did not list files"):
        pypi.index_files("pypi", "0.12.0")


# ── The GitHub Release's copy, through a stub `gh` ──────────────────────────


@pytest.fixture
def release_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A `gh` whose one Release's assets live in a directory, and that logs calls."""
    assets = tmp_path / "release-assets"
    assets.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(
        f"""#!{sys.executable}
import json, os, shutil, sys
from pathlib import Path
assets = Path(os.environ["FAKE_ASSETS"])
args = sys.argv[1:]
with open(os.environ["FAKE_GH_LOG"], "a") as handle:
    handle.write(" ".join(args) + "\\n")
if args[:2] == ["release", "view"]:
    print(json.dumps({{"assets": [{{"name": p.name}} for p in sorted(assets.iterdir())]}}))
elif args[:2] == ["release", "upload"]:
    for path in args[3:args.index("--repo")]:
        if (assets / Path(path).name).exists():
            sys.exit("asset already exists")
        shutil.copy(path, assets)
elif args[:2] == ["release", "download"]:
    name = args[args.index("--pattern") + 1]
    shutil.copy(assets / name, args[args.index("--dir") + 1])
else:
    sys.exit("unexpected gh invocation: " + " ".join(args))
""",
        encoding="utf-8",
    )
    (bin_dir / "gh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_ASSETS", str(assets))
    monkeypatch.setenv("FAKE_GH_LOG", str(tmp_path / "gh.log"))
    return assets


def test_a_release_holding_half_the_pair_is_refused(tmp_path: Path, release_gh: Path) -> None:
    dist, _ = _dist(tmp_path, "0.12.0")
    sdist, _ = _names("0.12.0")
    (release_gh / sdist).write_bytes((dist / sdist).read_bytes())
    with pytest.raises(pypi.ReleaseError, match="delete the partial asset"):
        pypi.store("v0.12.0", "0.12.0", dist, "o/r")
    with pytest.raises(pypi.ReleaseError, match="delete the partial asset"):
        pypi.fetch_stored("v0.12.0", "0.12.0", tmp_path / "retry", "o/r")


# ── The command line ────────────────────────────────────────────────────────


