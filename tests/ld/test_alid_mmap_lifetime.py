"""The companion bundle's ownership boundary, using actual file mappings (ADR 0098;
opengwas/ogld#47)."""

from __future__ import annotations

import mmap
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import zarr
from ogquery.ld.format import InputError

# The companion's reader is ogquery's (opengwas/ogquery#2): patches go where the reads look.
from ogquery.ld.store import StoreReader, layout
from ogquery.ld.store import variants as variants_module
from ogquery.ld.store.variants import _MappedAlids
from test_alid_index import written


class ObservedLock:
    """Notify the second caller before it blocks, making close/release races deterministic."""

    def __init__(self, waiting: threading.Event) -> None:
        self.lock = threading.Lock()
        self.attempts = 0
        self.waiting = waiting

    def __enter__(self) -> None:
        self.attempts += 1
        if self.attempts == 2:
            self.waiting.set()
        self.lock.acquire()

    def __exit__(self, *args: object) -> None:
        self.lock.release()


def test_open_and_row_based_reads_do_not_hash_the_companion(tmp_path: Path, monkeypatch) -> None:
    store = written(tmp_path / "store")
    hashed = []
    sha256 = layout.file_sha256

    def recording(path):
        hashed.append(path)
        return sha256(path)

    monkeypatch.setattr(layout, "file_sha256", recording)
    reader = StoreReader.open(store)
    np.testing.assert_array_equal(reader.pair_r(np.array([2, 4])), np.eye(2))
    assert reader.region_r(2, 5).shape == (3, 3)
    assert not hashed, "opening and row-based matrix/region reads must not verify ALID payloads"
    reader.close()
    assert not hashed, "closing before lookup must not attach"
    # Witness: the recording is what a reader's attachment calls, so its silence above means
    # something (a patch on a module the reader never consults would stay silent too).
    witness = StoreReader.open(store)
    assert witness.rows_of(["22:200:A:C"]).tolist() == [2]
    assert hashed, "a fitting lookup hashes the companion through the patched file_sha256"
    witness.close()


def test_only_wide_queries_do_not_attach_until_a_fitting_query(tmp_path: Path, monkeypatch) -> None:
    store = written(tmp_path / "store")
    names = np.asarray(zarr.open_group(store, mode="r")["variants/alid"][:]).tolist()
    assert len(names[1].encode()) > 32
    reader = StoreReader.open(store)

    def forbidden(path):
        raise AssertionError(f"wide-only lookup hashed {path}")

    monkeypatch.setattr(layout, "file_sha256", forbidden)
    assert reader.rows_of([names[1], names[1]]).tolist() == [1, 1]
    assert reader._variant_table._alid_mmap is None
    # Witness: a fitting lookup reaches the forbidden hash, so the wide-only one above did not.
    with pytest.raises(InputError) as refused:  # the reader refuses a failed attachment
        reader.rows_of(["22:200:A:C"])
    assert "wide-only lookup hashed" in str(refused.value.__cause__)
    reader.close()


def test_concurrent_first_lookups_verify_and_attach_once(tmp_path: Path, monkeypatch) -> None:
    reader = StoreReader.open(written(tmp_path / "store"))
    verify = layout.alid_companion
    calls = []
    # No deadline on any wait: the four lookups meet at the barrier whatever the runner's speed,
    # and a real deadlock is pytest-timeout's to report, not a race against a stopwatch.
    ready = threading.Barrier(4)

    def checked(root, names):
        calls.append(root)
        return verify(root, names)

    def lookup():
        ready.wait()
        return reader.rows_of(["22:200:A:C", "absent", "22:200:A:C"]).tolist()

    monkeypatch.setattr(layout, "alid_companion", checked)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(lookup) for _ in range(4)]
        assert [f.result() for f in futures] == [[2, -1, 2]] * 4
    assert len(calls) == 1
    assert reader._variant_table._alid_mmap is not None
    assert len(reader._variant_table._alid_mmap._maps) == 2
    reader.close()


def test_failed_first_verification_is_not_retried_even_after_repair(
    tmp_path: Path, monkeypatch
) -> None:
    store = written(tmp_path / "store")
    reader = StoreReader.open(store)
    assert reader._variant_table._alid_mmap is None
    pointer = reader._root.attrs[layout.ALID_MMAP_ATTR]
    payload = store / "variants/alid_mmap" / pointer["generation"] / "keys.bin"
    before = payload.read_bytes()
    assert before
    payload.write_bytes(before[:-1])
    verify = layout.alid_companion
    calls = []

    def checked(root, names):
        calls.append(root)
        return verify(root, names)

    monkeypatch.setattr(layout, "alid_companion", checked)
    with pytest.raises(InputError) as first:
        reader.rows_of(["22:200:A:C"])
    payload.write_bytes(before)
    with pytest.raises(InputError) as later:
        reader.rows_of(["22:200:A:C"])
    assert str(first.value) == str(later.value)
    assert str(store) in str(first.value)
    assert pointer["generation"] in str(first.value)
    assert "keys.bin" in str(first.value)
    assert len(calls) == 1, "a failed commitment cannot become a successful retry or fallback"
    assert reader._variant_table._alid_mmap is None
    reader.close()


def test_close_waits_for_first_attachment_and_releases_every_mapping(
    tmp_path: Path, monkeypatch
) -> None:
    reader = StoreReader.open(written(tmp_path / "store"))
    verify = layout.alid_companion
    construct = variants_module._MappedAlids
    entered, unblock, closing = (threading.Event() for _ in range(3))
    mappings = []

    def checked(root, names):
        entered.set()
        unblock.wait()  # the test releases the attachment once it has observed close waiting
        return verify(root, names)

    def constructed(companion):
        bundle = construct(companion)
        mappings.extend(bundle._maps)
        return bundle

    monkeypatch.setattr(reader._variant_table, "_alid_lock", ObservedLock(closing))
    monkeypatch.setattr(layout, "alid_companion", checked)
    monkeypatch.setattr(variants_module, "_MappedAlids", constructed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        lookup = pool.submit(reader.rows_of, ["22:200:A:C"])
        try:
            assert entered.wait(), "a lookup holds the companion's attachment open"
            close = pool.submit(reader.close)
            assert closing.wait(), "close has reached the first-use ownership lock"
            assert not close.done(), "close waits on the first-use ownership lock"
        finally:
            unblock.set()
        if lookup.exception() is None:
            assert lookup.result().tolist() == [2]
        else:
            # Close may win between attachment and the actual mapped search.
            with pytest.raises(InputError, match="released"):
                lookup.result()
        close.result()
    assert len(mappings) == 2
    assert all(mapped.closed for mapped in mappings)
    reader.close()


@pytest.mark.parametrize("failure_at", ["keys-open", "keys-map", "rows-open", "rows-map"])
def test_failed_construction_closes_maps_with_a_retained_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_at: str
) -> None:
    store = written(tmp_path / "store")
    companion = layout.alid_companion(zarr.open_group(store, mode="r"), layout.SORTED_INDEX)
    assert companion is not None
    real_open, real_map = Path.open, mmap.mmap
    acquired: list[mmap.mmap] = []
    attempts = 0
    failure = OSError("companion attachment failed")

    def opening(path: Path, *args, **kwargs):
        if path == companion.path / (
            "keys.bin" if failure_at == "keys-open" else "rows.i32le"
        ) and failure_at.endswith("open"):
            raise failure
        return real_open(path, *args, **kwargs)

    def mapping(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if failure_at == ("keys-map" if attempts == 1 else "rows-map"):
            raise failure
        mapped = real_map(*args, **kwargs)
        acquired.append(mapped)
        return mapped

    monkeypatch.setattr(Path, "open", opening)
    monkeypatch.setattr(variants_module.mmap, "mmap", mapping)
    # Keeping both the bundle and exception alive rules out collection as the cleanup mechanism.
    bundle = object.__new__(_MappedAlids)
    with pytest.raises(InputError, match="attachment failed") as stopped:
        bundle.__init__(companion)
    assert stopped.value.__cause__ is failure
    assert str(store) in str(stopped.value)
    assert companion.path.name in str(stopped.value)
    assert ("keys.bin" if failure_at.startswith("keys") else "rows.i32le") in str(stopped.value)
    assert stopped.value.__traceback__ is not None
    assert len(acquired) == (1 if failure_at.startswith("rows") else 0)
    assert all(mapped.closed for mapped in acquired), "failed attachment must release immediately"
    bundle.release()
    bundle.release()
    assert all(mapped.closed for mapped in acquired)


def test_lookup_results_survive_idempotent_release(tmp_path: Path) -> None:
    store = written(tmp_path / "store")
    reader = StoreReader.open(store)
    assert reader._variant_table._alid_mmap is None
    public = reader.rows_of(["22:200:A:C", "22:300:A:G", "absent", "22:200:A:C"])
    bundle = reader._variant_table._alid_mmap
    assert bundle is not None
    mappings = tuple(bundle._maps)
    assert len(mappings) == 2
    assert all(not mapped.closed for mapped in mappings)
    keys = np.array([b"22:200:A:C", b"22:300:A:G", b"absent", b"22:200:A:C"], dtype="S32")
    returned = bundle.lookup(keys)
    assert returned.tolist() == public.tolist() == [2, 4, -1, 2]
    bundle.release()
    bundle.release()
    assert all(mapped.closed for mapped in mappings)
    assert returned.tolist() == public.tolist() == [2, 4, -1, 2]
    returned[0] = 99
    assert public.tolist() == [2, 4, -1, 2]
    with pytest.raises(InputError, match="released"):
        bundle.lookup(keys)
    with pytest.raises(InputError, match="released"):
        reader.rows_of(["22:200:A:C"])


def test_reader_close_releases_mappings_and_keeps_returned_rows(tmp_path: Path) -> None:
    reader = StoreReader.open(written(tmp_path / "store"))
    assert reader._variant_table._alid_mmap is None
    rows = reader.rows_of(["22:200:A:C", "22:300:A:G"])
    bundle = reader._variant_table._alid_mmap
    assert bundle is not None
    mappings = tuple(bundle._maps)
    assert len(mappings) == 2
    assert all(not mapped.closed for mapped in mappings)
    reader.close()
    reader.close()
    assert all(mapped.closed for mapped in mappings)
    assert rows.tolist() == [2, 4]
    with pytest.raises(InputError, match="released"):
        reader.rows_of(["22:200:A:C"])


def test_release_waits_for_a_lookup_then_closes_its_mappings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = StoreReader.open(written(tmp_path / "store"))
    reader.rows_of(["22:200:A:C"])
    bundle = reader._variant_table._alid_mmap
    assert bundle is not None
    mappings = tuple(bundle._maps)
    assert len(mappings) == 2
    entered, unblock, releasing = (threading.Event() for _ in range(3))
    search = np.searchsorted

    def held_search(*args, **kwargs):
        entered.set()
        unblock.wait()  # the test releases the search once it has observed release waiting
        return search(*args, **kwargs)

    monkeypatch.setattr(bundle, "_lock", ObservedLock(releasing))
    monkeypatch.setattr(variants_module.np, "searchsorted", held_search)
    with ThreadPoolExecutor(max_workers=2) as workers:
        lookup = workers.submit(bundle.lookup, np.array([b"22:200:A:C"], dtype="S32"))
        try:
            assert entered.wait(), "lookup holds its mapping before teardown starts"
            release = workers.submit(bundle.release)
            assert releasing.wait(), "release has reached the same ownership lock"
            assert not release.done()
            assert all(not mapped.closed for mapped in mappings)
        finally:
            unblock.set()
        assert lookup.result().tolist() == [2]
        release.result()
    assert all(mapped.closed for mapped in mappings)
    bundle.release()


def test_replaced_descriptor_file_is_refused_and_releases_prior_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    store = written(tmp_path / "store")
    companion = layout.alid_companion(zarr.open_group(store, mode="r"), layout.SORTED_INDEX)
    assert companion is not None
    row_path = companion.path / "rows.i32le"
    replacement = row_path.with_suffix(".replacement")
    replacement.write_bytes(row_path.read_bytes())
    assert replacement.stat().st_ino != row_path.stat().st_ino
    os.replace(replacement, row_path)
    real_map = mmap.mmap
    acquired = []

    def mapping(*args, **kwargs):
        mapped = real_map(*args, **kwargs)
        acquired.append(mapped)
        return mapped

    monkeypatch.setattr(variants_module.mmap, "mmap", mapping)
    with pytest.raises(InputError, match="changed before mapping") as stopped:
        _MappedAlids(companion)
    assert str(store) in str(stopped.value)
    assert companion.path.name in str(stopped.value)
    assert "rows.i32le" in str(stopped.value)
    assert len(acquired) == 1, "the keys were mapped before the replaced rows were encountered"
    assert acquired[0].closed
