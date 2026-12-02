"""Local companion behavior, held to the table and independently decoded canonical bytes
(opengwas/ogld#47)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr
from test_alid_index import WIDTH_ROWS, built, written


def test_writer_and_derivation_publish_identical_canonical_bytes(tmp_path: Path) -> None:
    from ld_script_modules import load_script

    # A build of its own: what is compared is the payloads the writer published at `finish`.
    store = built(tmp_path / "store", WIDTH_ROWS)
    companion = store / "variants/alid_mmap"
    root = json.loads((store / "zarr.json").read_text())
    pointer = root["attributes"]["alid_mmap"]
    built_generation = companion / pointer["generation"]
    before = {p.name: p.read_bytes() for p in built_generation.iterdir()}
    assert set(before) == {"keys.bin", "rows.i32le", "manifest.json"}
    canonical = zarr.open_group(store, mode="r")
    assert before["keys.bin"] == np.asarray(canonical["variants/alid_index/alid"][:]).tobytes()
    assert (
        before["rows.i32le"]
        == np.asarray(canonical["variants/alid_index/row"][:], dtype="<i4").tobytes()
    )
    assert len(before["rows.i32le"]) == 12, "three fitting rows, two over-width rows"
    del root["attributes"]["alid_mmap"]
    (store / "zarr.json").write_text(json.dumps(root))
    # Retain a completed but unpublished generation, as after a crash before pointer publication.
    script = load_script("derive_alid_mmap")
    assert script.derive(store) == 3
    after_root = json.loads((store / "zarr.json").read_text())
    after = companion / after_root["attributes"]["alid_mmap"]["generation"]
    assert {p.name: p.read_bytes() for p in after.iterdir()} == before
    assert script.derive(store) == 3, "retrying publication is idempotent"
    import shutil

    copied = Path(shutil.copytree(store, tmp_path / "copied"))
    shutil.rmtree(copied / "variants/alid_mmap")
    copied_root = json.loads((copied / "zarr.json").read_bytes())
    del copied_root["attributes"]["alid_mmap"]
    (copied / "zarr.json").write_text(json.dumps(copied_root))
    assert script.derive(copied) == 3
    assert {p.name: p.read_bytes() for p in generation(copied).iterdir()} == before


def generation(store: Path) -> Path:
    root = json.loads((store / "zarr.json").read_bytes())
    return store / "variants/alid_mmap" / root["attributes"]["alid_mmap"]["generation"]


def assert_companion_diagnostic(store: Path, message: str, concrete: str) -> None:
    assert str(store) in message
    assert generation(store).name in message
    assert concrete in message


def republish(store: Path, manifest: dict) -> None:
    """An independently edited self-consistent representation, bypassing the real producer."""
    import hashlib

    before = generation(store)
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    (before / "manifest.json").write_bytes(raw)
    before.rename(before.parent / digest)
    path = store / "zarr.json"
    root = json.loads(path.read_bytes())
    root["attributes"]["alid_mmap"] = {"generation": digest}
    path.write_text(json.dumps(root))


def test_validation_rejects_self_consistent_wrong_rows(tmp_path: Path) -> None:
    import hashlib

    from opengwasdb.ld.store.validation import validate

    store = written(tmp_path / "store")
    directory = generation(store)
    rows = np.frombuffer((directory / "rows.i32le").read_bytes(), dtype="<i4").copy()
    assert len(set(rows)) == 3, "swap real, distinct rows without changing range or uniqueness"
    rows[[0, 1]] = rows[[1, 0]]
    (directory / "rows.i32le").write_bytes(rows.tobytes())
    manifest = json.loads((directory / "manifest.json").read_bytes())
    manifest["payloads"]["rows.i32le"] = hashlib.sha256(rows.tobytes()).hexdigest()
    republish(store, manifest)
    from opengwasdb.ld.store import layout

    root = zarr.open_group(store, mode="r")
    assert layout.alid_companion(root, layout.SORTED_INDEX) is not None, (
        "integrity/content binding do not prove correspondence for a hand-forged generation"
    )
    findings = validate(store)
    assert findings["alid_index.count"], "self-consistent hashes do not prove canonical rows"
    assert_companion_diagnostic(store, findings["alid_index.count"][0].message, "rows.i32le")


def test_a_source_change_during_derivation_names_the_store_generation_and_file(
    tmp_path: Path, monkeypatch
) -> None:
    import shutil

    from ogquery.ld.format import InputError

    from opengwasdb.ld.store import assembly

    store = written(tmp_path / "store")
    root = zarr.open_group(store, mode="r+")
    del root.attrs["alid_mmap"]
    shutil.rmtree(store / "variants/alid_mmap")
    write = assembly._write_alid_payloads

    def changing(root, partial, names):
        count = write(root, partial, names)
        array = zarr.open_array(store / "variants/alid_index/row", mode="r+")
        array.attrs["changed"] = True
        return count

    monkeypatch.setattr(assembly, "_write_alid_payloads", changing)
    with pytest.raises(InputError) as stopped:
        assembly.derive_alid_mmap(store)
    message = str(stopped.value)
    assert str(store) in message
    generations = [p for p in (store / "variants/alid_mmap").iterdir() if len(p.name) == 64]
    assert len(generations) == 1, "a complete generation exists but is not published"
    assert generations[0].name in message
    assert "variants/alid_index/row/zarr.json" in message
    assert "changed during companion derivation" in message
    assert "alid_mmap" not in zarr.open_group(store, mode="r").attrs


@pytest.mark.parametrize(
    ("publication", "damage"),
    [("writer", "permuted-rows"), ("derive", "trailing-rows"), ("derive", "wrong-count")],
)
def test_a_noncanonical_builder_never_publishes_a_pointer(
    tmp_path: Path, monkeypatch, publication: str, damage: str
) -> None:
    from ld_script_modules import load_script
    from ogquery.ld.format import InputError
    from ogquery.ld.store import StoreReader
    from test_alid_index import without_companion

    from opengwasdb.ld.store import assembly

    store = tmp_path / "store"
    prior = None
    if publication == "derive":
        written(store)
        without_companion(store)
        prior = (store / "zarr.json").read_bytes()
    build_payloads = assembly._write_alid_payloads

    def corrupted(root, partial, names):
        count = build_payloads(root, partial, names)
        payload = partial / "rows.i32le"
        rows = np.frombuffer(payload.read_bytes(), dtype="<i4").copy()
        assert len(set(rows)) == 3, "permutation must exchange real, distinct canonical rows"
        if damage == "permuted-rows":
            rows[[0, 1]] = rows[[1, 0]]
            payload.write_bytes(rows.tobytes())
        elif damage == "trailing-rows":
            payload.write_bytes(rows.tobytes() + b"x")
        else:
            return count - 1
        return count

    monkeypatch.setattr(assembly, "_write_alid_payloads", corrupted)
    derive = load_script("derive_alid_mmap").derive

    def publish(out: Path) -> object:
        return derive(out) if publication == "derive" else built(out, WIDTH_ROWS)

    with pytest.raises(InputError, match="companion") as stopped:
        publish(store)
    document = json.loads((store / "zarr.json").read_bytes())
    assert "alid_mmap" not in document["attributes"], "a bad generation is never published"
    if prior is not None:
        assert (store / "zarr.json").read_bytes() == prior, "derivation preserves prior root state"
    assert StoreReader.open(store).rows_of(["22:200:A:C", "22:300:A:G"]).tolist() == [2, 4]
    candidates = [p for p in (store / "variants/alid_mmap").iterdir() if len(p.name) == 64]
    assert len(candidates) == 1, "the failed generation is complete but unpublished"
    assert str(store) in str(stopped.value)
    assert candidates[0].name in str(stopped.value)
    assert ("manifest.json" if damage == "wrong-count" else "rows.i32le") in str(stopped.value)


@pytest.mark.parametrize("stage", ["keys.bin"])
def test_failed_publication_is_unpublished_and_restartable(
    tmp_path: Path, monkeypatch, stage: str
) -> None:
    import shutil

    from ogquery.ld.store import StoreReader

    from opengwasdb.ld.store import assembly
    from opengwasdb.ld.store.assembly import derive_alid_mmap

    store = written(tmp_path / "store")
    expected = {p.name: p.read_bytes() for p in generation(store).iterdir()}
    root = zarr.open_group(store, mode="r+")
    del root.attrs["alid_mmap"]
    shutil.rmtree(store / "variants/alid_mmap")
    real_write = assembly._durable_bytes
    real_payloads = assembly._write_alid_payloads
    real_replace = assembly.os.replace

    def fail_write(path, raw):
        if path.name == stage:
            raise OSError("publication interrupted")
        return real_write(path, raw)

    def fail_payloads(root, partial, names):
        if stage == "keys.bin":
            (partial / "keys.bin").write_bytes(b"partial")
            raise OSError("publication interrupted")
        return real_payloads(root, partial, names)

    def fail_replace(source, destination):
        if stage == "replace":
            assert source.name == ".alid-mmap-root.partial"
            assert "alid_mmap" not in json.loads((store / "zarr.json").read_bytes())["attributes"]
            raise OSError("publication interrupted")
        return real_replace(source, destination)

    monkeypatch.setattr(assembly, "_durable_bytes", fail_write)
    monkeypatch.setattr(assembly, "_write_alid_payloads", fail_payloads)
    monkeypatch.setattr(assembly.os, "replace", fail_replace)
    with pytest.raises(OSError, match="interrupted"):
        derive_alid_mmap(store)
    assert "alid_mmap" not in json.loads((store / "zarr.json").read_bytes())["attributes"]
    assert StoreReader.open(store).rows_of(["22:200:A:C"]).tolist() == [2]
    monkeypatch.undo()
    assert derive_alid_mmap(store) == 3
    assert {p.name: p.read_bytes() for p in generation(store).iterdir()} == expected
    assert StoreReader.open(store).rows_of(["22:200:A:C"]).tolist() == [2]
