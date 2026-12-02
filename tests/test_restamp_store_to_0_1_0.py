"""Tests for scripts/restamp_store_to_0_1_0.py (issue #143).

The format reset renumbered the store format and deleted every pre-release
decoder. It did not change the bytes a build writes, so a `3.0` release already
holds exactly what `0.1.0` describes -- which is what lets `ukb-b` (13h30m to
rebuild, issue #148) be restamped instead of rebuilt. `0.1`, `1.0` and `2.0` are
genuinely different encodings, and the tool refuses them.

The restamp derives a **new release**: a Store Release is immutable, so the
source is never written, the destination is published from a staging directory
only once the restamped copy validates as a 0.1.0 release, and a failure at any
point leaves the source exactly as it was and nothing at the destination
(spec §21.4, issues #156, #164).

The fixture builds a release the current way and stamps it *back* to 3.0. That
inverse is only a legitimate way to make a pre-reset store because the stamp
really is the whole difference -- the claim the tool rests on -- so each test
first establishes that the store it starts from is one this build refuses.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest
from format_0_2_3 import follow_stamp

from opengwasdb.store.open import open_store
from opengwasdb.store_reader.format import UnsupportedFormatVersion
from opengwasdb.validation import validate_store

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "restamp_store_to_0_1_0.py"
_spec = importlib.util.spec_from_file_location("restamp_store_to_0_1_0", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
restamp_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(restamp_module)


def _stamp(store: Path, version: str, *, encoding_version: int | None = None) -> None:
    manifest_path = store / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = version
    if encoding_version is not None:
        manifest["encoding"]["version"] = encoding_version
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    follow_stamp(store)


@pytest.fixture
def pre_reset_store(dense_store_path: Path, tmp_path: Path) -> Path:
    """A release stamped `3.0`: what every store on disk is, until restamped.

    Its arrays must be the **v2** bytes a `3.0`/`0.1.0` release holds, or the
    restamp's central claim -- that a stamp is all that is needed -- is not what
    is being tested.  The builders write 0.2.0 from #247, so the fixture is
    re-laid out as v2 (`legacy_fixtures.relayout_dense_as_0_1_0`).

    Meaningful only if it is genuinely unreadable to this build, which is
    asserted here rather than assumed -- a fixture this build could open would
    make every assertion below vacuous.
    """
    from legacy_fixtures import relayout_dense_as_0_1_0

    store = relayout_dense_as_0_1_0(dense_store_path, tmp_path / "pre-reset.opengwasdb")
    assert validate_store(store).ok
    _stamp(store, "3.0")
    with pytest.raises(UnsupportedFormatVersion):
        open_store(store)
    return store


def _fingerprint(path: Path, *, exclude: tuple[str, ...] = ()) -> dict[str, bytes]:
    """Content of every file under ``path``, keyed by relative name."""
    return {
        str(file.relative_to(path)): file.read_bytes()
        for file in path.rglob("*")
        if file.is_file() and file.name not in exclude
    }


def test_restamp_publishes_a_0_1_0_release_and_leaves_the_source_untouched(
    pre_reset_store: Path, tmp_path: Path
) -> None:
    before = _fingerprint(pre_reset_store)
    destination = tmp_path / "restamped.opengwasdb"

    assert restamp_module.restamp(pre_reset_store, destination) == 0

    # The source is byte-for-byte what it was: the tool read it and never wrote
    # into it (spec §21.4).
    assert _fingerprint(pre_reset_store) == before
    # Published only once the restamped copy validated; no staging directory
    # (unique per invocation) is left behind.
    assert destination.exists()
    assert list(tmp_path.glob(".restamped.opengwasdb.tmp*")) == []

    manifest = open_store(destination).manifest
    assert manifest.format_version == "0.1.0"
    assert validate_store(destination).ok


def test_only_a_3_0_release_is_restampable(dense_store_path: Path, tmp_path: Path) -> None:
    """Every other version is rebuilt, not restamped: `0.1`, `1.0` and `2.0`
    hold different bytes, and `0.1.0` is already current. Refused against the
    source, before anything is copied."""
    _stamp(dense_store_path, "2.0")
    destination = tmp_path / "restamped.opengwasdb"

    with pytest.raises(SystemExit, match="rebuilt"):
        restamp_module.restamp(dense_store_path, destination)

    assert not destination.exists()


def test_a_restamped_store_that_fails_validation_is_not_published(
    pre_reset_store: Path, tmp_path: Path
) -> None:
    """The gate that makes the restamp sound rather than asserted: the staged
    copy is validated as a 0.1.0 release, and one that needed more than a stamp
    is discarded rather than published."""
    shutil.rmtree(pre_reset_store / "data.zarr" / "se")
    before = _fingerprint(pre_reset_store)
    destination = tmp_path / "restamped.opengwasdb"

    with pytest.raises(restamp_module.RestampError, match="does not validate is never published"):
        restamp_module.restamp(pre_reset_store, destination)

    assert not destination.exists()
    assert list(tmp_path.glob(".restamped.opengwasdb.tmp*")) == []
    assert _fingerprint(pre_reset_store) == before


