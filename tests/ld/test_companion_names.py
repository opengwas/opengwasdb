"""A store's companion is checked under the names of its recorded version (ADR 0111 §2; #462).

A CPRA store's companion is `variants/cpra_mmap`, a sorted store's `variants/alid_mmap`. Which
one validation reads is decided by the recorded `format_version`, never by which directories
exist: a CPRA store that has lost its `variants/cpra` column still has its companion checked,
and a sorted store with a stray `variants/cpra/` directory still has its own.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import build_fixtures as fx
import numpy as np
import pytest
import zarr
from store_copies import TEST_STORE

import opengwasdb.ld
from opengwasdb.ld.format import REncoding
from opengwasdb.ld.store import layout
from opengwasdb.ld.store.assembly import derive_alid_index, derive_alid_mmap
from opengwasdb.ld.store.validation import index_names_of, store_form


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
    names = index_names_of(store_form(root.attrs["ld_store"], kind="ld_store", location="s"))
    assert names == layout.CPRA_INDEX, "the form names them, not the directories"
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


def test_a_store_whose_form_cannot_be_read_gets_no_companion_directory(tmp_path: Path) -> None:
    # A store with no provenance has no form: the companion is refused before anything is made,
    # never derived under the sorted names by default (#462's review, round 2).
    store = shutil.copytree(TEST_STORE, tmp_path / "store")
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    del document["attributes"]["ld_store"]
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="form is unknown"):
        derive_alid_mmap(store)
    assert not (store / "variants" / "alid_mmap").exists()
    assert not (store / "variants" / "cpra_mmap").exists()


def test_derive_alid_index_refuses_a_cpra_store_by_name(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    _, built = fx.test_panel_build(0, tmp_path_factory)
    root = zarr.open_group(str(shutil.copytree(built, tmp_path / "store")), mode="r+")
    variants = root["variants"]
    assert isinstance(variants, zarr.Group)
    with pytest.raises(ValueError, match="no `alid` column"):
        derive_alid_index(variants, variants.create_group("another_index"))


def test_provenance_refuses_a_producer_who_disagrees_with_the_table() -> None:
    from store_copies import sourced

    from opengwasdb.ld.store.assembly import Cutter, Tally, provenance

    cutter = Cutter(
        np.array([1, 2]), {"21": (0, 2)}, (3_000_000, 10_000_000), REncoding(511),
        n=771, k=10, t_partner=0.01,
    )
    with pytest.raises(ValueError, match="this table is CPRA, and the producer gives none"):
        provenance(sourced(), cutter, 2, Tally(), names=layout.CPRA_INDEX)
