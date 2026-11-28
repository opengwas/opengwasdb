"""A Store Release's content fingerprint (`store.fingerprint`, ADR 0109 §9, #521)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from splice_releases import RHO_MIN_NULLS, RHO_WINDOW_BP, copied

from opengwasdb.store.fingerprint import FingerprintError, release_fingerprint


def test_the_fingerprint_is_stable_and_sees_a_post_addition(
    splice_seed: Path, tmp_path: Path
) -> None:
    from opengwasdb.layouts.dense.rho import build_dense_rho

    copy = copied(splice_seed, tmp_path)
    before = release_fingerprint(copy)
    assert release_fingerprint(copy) == before
    assert before["algorithm"] == "opengwasdb-release-fingerprint-v1"
    shutil.rmtree(copy / "dense" / "data.zarr" / "rho")
    without = release_fingerprint(copy)
    assert without != before
    build_dense_rho(copy, window_bp=RHO_WINDOW_BP * 10, min_nulls=RHO_MIN_NULLS)
    assert release_fingerprint(copy) not in (before, without)


def test_the_fingerprint_sees_a_same_size_metadata_edit(
    splice_seed: Path, tmp_path: Path
) -> None:
    copy = copied(splice_seed, tmp_path)
    before = release_fingerprint(copy)
    table = copy / "analyses.tsv"
    text = table.read_text(encoding="utf-8")
    edited = text.replace("\tb\tb\t", "\tb\tB\t", 1)
    assert edited != text and len(edited) == len(text)
    table.write_text(edited, encoding="utf-8")
    assert release_fingerprint(copy)["sha256"] != before["sha256"]


def test_a_directory_the_scan_cannot_read_is_refused_by_name(tmp_path: Path) -> None:
    """A partial inventory is not a fingerprint: a directory the walk cannot list is
    refused, naming it, never skipped."""
    release = tmp_path / "release"
    hidden = release / "data.zarr" / "z"
    hidden.mkdir(parents=True)
    (release / "manifest.json").write_text("{}\n")
    (hidden / "c0").write_bytes(b"\0" * 8)
    os.chmod(hidden, 0)
    try:
        assert not os.access(hidden, os.R_OK), "fixture: the directory is unreadable"
        with pytest.raises(FingerprintError, match=str(hidden)):
            release_fingerprint(release)
    finally:
        os.chmod(hidden, 0o755)


def test_a_link_to_a_directory_is_listed_by_its_target(tmp_path: Path) -> None:
    """The walk does not follow a symbolic link to a directory; the fingerprint lists it
    by its path and target, so pointing it elsewhere changes the fingerprint."""
    release = tmp_path / "release"
    release.mkdir()
    (release / "manifest.json").write_text("{}\n")
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
    link = release / "dense"
    link.symlink_to(tmp_path / "one", target_is_directory=True)
    before = release_fingerprint(release)
    link.unlink()
    link.symlink_to(tmp_path / "two", target_is_directory=True)
    assert release_fingerprint(release)["sha256"] != before["sha256"]
    assert before["n_files"] == 2
