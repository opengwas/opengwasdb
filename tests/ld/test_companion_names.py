"""A store's companion is checked under the names of its recorded version (ADR 0111 §2; #462).

A CPRA store's companion is `variants/cpra_mmap`, a sorted store's `variants/alid_mmap`. Which
one validation reads is decided by the recorded `format_version`, never by which directories
exist: a CPRA store that has lost its `variants/cpra` column still has its companion checked,
and a sorted store with a stray `variants/cpra/` directory still has its own.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import build_fixtures as fx
import pytest
import zarr
from store_copies import TEST_STORE

import opengwasdb.ld
from opengwasdb.ld.store import layout
from opengwasdb.ld.store.assembly import derive_alid_mmap
from opengwasdb.ld.store.validation import recorded_index_names


def test_a_cpra_store_missing_its_column_keeps_its_companion_names(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    _, built = fx.test_panel_build(0, tmp_path_factory)
    store = shutil.copytree(built, tmp_path / "store")
    assert (store / "variants" / "cpra_mmap").is_dir()
    shutil.rmtree(store / "variants" / "cpra")
    findings = opengwasdb.ld.validate(store)
    assert any("variants/cpra" in f.where for f in findings["envelope.arrays"]), "loudly missing"
    root = zarr.open_group(str(store), mode="r")
    names = recorded_index_names(root.attrs["ld_store"])
    assert names == layout.CPRA_INDEX, "the version names them, not the directories"
    companion = layout.alid_companion(root, names)
    assert companion is not None and companion.path.parent.name == "cpra_mmap"


def test_a_stray_cpra_directory_does_not_redirect_a_sorted_store_s_companion(
    tmp_path: Path,
) -> None:
    store = shutil.copytree(TEST_STORE, tmp_path / "store")
    derive_alid_mmap(store)
    assert (store / "variants" / "alid_mmap").is_dir()
    (store / "variants" / "cpra").mkdir()
    assert not opengwasdb.ld.validate(store)["alid_index.count"]
    keys = next((store / "variants" / "alid_mmap").glob("*/keys.bin"))
    keys.write_bytes(b"\0" * keys.stat().st_size)
    found = opengwasdb.ld.validate(store)["alid_index.count"]
    assert any("alid_mmap" in f.where for f in found), "its own companion is checked"
