"""Unit tests for the sorted off-reference key table (ticket #222).

The table replaces two per-association Python dicts with a sorted ``uint64``
key array; these tests pin the lookup the fold uses, the assembly/liftover
rules that decide which distinct keys resolve, and the ALID index that maps
them onto the shared axis without a dict. The build-wide merge that produces
the distinct keys is pinned below: a key run carries no raw strings, so the
build-wide hash guarantee rests on each hashed key's check hash, and a
collision or an unpaired spill is refused.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence

import numpy as np
import pytest

from opengwasdb.layouts.hybrid import key_runs, key_table
from opengwasdb.layouts.hybrid.key_table import (
    HG19,
    HG38,
    DistinctKeys,
    KeyTable,
    resolve_keys,
)
from opengwasdb.layouts.hybrid.unknown_keys import (
    HASH_TAG,
    UnknownKeyEncodingError,
    encode_key,
    is_hashed,
)


def _distinct(*declared: tuple[str, int]) -> DistinctKeys:
    """Distinct keys from ``(raw key, assembly bits)`` pairs, as the merge
    would hand them to ``resolve_keys``: sorted, hashed raw keys attached."""
    by_value = {encode_key(raw): (raw, bits) for raw, bits in declared}
    values = np.array(sorted(by_value), dtype=np.uint64)
    hashed = values[is_hashed(values)]
    return DistinctKeys(
        values=values,
        assembly_bits=np.array([by_value[v][1] for v in values.tolist()], dtype=np.int8),
        hashed_values=hashed,
        hashed_raw=np.array(
            [by_value[v][0] for v in hashed.tolist()], dtype=key_table.RAW_KEY_DTYPE
        ),
    )


def test_key_table_lookup_reports_matches_and_misses() -> None:
    """The fold trusts only ``matched``; a miss must not silently read a
    neighbour's shared index."""
    table = KeyTable(
        keys=np.array([1, 3, 5], dtype=np.uint64),
        shared_index=np.array([10, 11, 12], dtype=np.int64),
    )
    index, matched = table.lookup(np.array([3, 4, 1], dtype=np.uint64))
    np.testing.assert_array_equal(matched, [True, False, True])
    np.testing.assert_array_equal(index[matched], [11, 10])


def test_key_table_lookup_of_an_empty_table_is_all_misses() -> None:
    table = KeyTable(
        keys=np.empty(0, dtype=np.uint64), shared_index=np.empty(0, dtype=np.int64)
    )
    index, matched = table.lookup(np.array([1, 2], dtype=np.uint64))
    np.testing.assert_array_equal(matched, [False, False])
    np.testing.assert_array_equal(index, [0, 0])


def test_resolve_keys_drops_a_key_declared_on_two_assemblies() -> None:
    resolved = resolve_keys(
        _distinct(("1:5:A:G", HG19 | HG38), ("1:6:A:G", HG38)),
        liftover_failure_threshold=1.0,
        chain_file=None,
    )
    assert resolved.alids == ["1:6:A:G"], "only the single-assembly key may resolve"


def _length_hashes(strings: Sequence[str]) -> np.ndarray:
    """A deliberately colliding hash: every string of one length shares it."""
    return np.array([len(value) for value in strings], dtype=np.uint64)


def test_alid_index_returns_axis_positions_in_query_order() -> None:
    axis = ["1:5:A:G", "1:9:C:T", "2:1:A:C", "X:3:G:T"]
    index = key_table.AlidIndex(axis)
    np.testing.assert_array_equal(
        index.lookup(["X:3:G:T", "1:5:A:G", "2:1:A:C"]), [3, 0, 2]
    )
    assert index.lookup([]).tolist() == []


def test_alid_index_refuses_an_absent_alid_whose_hash_matches_the_axis(monkeypatch) -> None:
    """A hash hit alone must not be trusted: an ALID off the axis that happens
    to share another's hash would otherwise silently take that ALID's index."""
    monkeypatch.setattr(key_table, "_string_hashes", _length_hashes)
    index = key_table.AlidIndex(["1:5:A:G", "10:5:A:G"])
    assert index.lookup(["10:5:A:G"]).tolist() == [1], "the fixture's hashes must be distinct"
    with pytest.raises(UnknownKeyEncodingError, match="11:5:A:G"):
        index.lookup(["11:5:A:G"])


def test_alid_index_collision_allocates_only_colliding_buckets_never_whole_axis(
    monkeypatch,
) -> None:
    """Review round 2 major: AlidIndex must handle only colliding buckets,
    never allocate a whole-axis dict."""
    axis = [f"1:{i}:A:G" for i in range(50)]

    def _mock_hashes(strings: Sequence[str]) -> np.ndarray:
        hashes = []
        for s in strings:
            if s in ("1:3:A:G", "1:7:A:G"):
                hashes.append(42)
            else:
                hashes.append(1000 + int(s.split(":")[1]))
        return np.array(hashes, dtype=np.uint64)

    monkeypatch.setattr(key_table, "_string_hashes", _mock_hashes)
    index = key_table.AlidIndex(axis)
    assert index.n_bucketed == 2
    assert not hasattr(index, "_fallback")
    assert set(index._bucket_members.keys()) == {"1:3:A:G", "1:7:A:G"}
    queries = ["1:7:A:G", "1:0:A:G", "1:3:A:G", "1:49:A:G"]
    np.testing.assert_array_equal(index.lookup(queries), [7, 0, 3, 49])

    def _mock_hashes_with_absent(strings: Sequence[str]) -> np.ndarray:
        hashes = []
        for s in strings:
            if s in ("1:3:A:G", "1:7:A:G", "1:absent:A:G"):
                hashes.append(42)
            else:
                hashes.append(1000 + int(s.split(":")[1]))
        return np.array(hashes, dtype=np.uint64)

    monkeypatch.setattr(key_table, "_string_hashes", _mock_hashes_with_absent)
    with pytest.raises(UnknownKeyEncodingError, match="1:absent:A:G"):
        index.lookup(["1:absent:A:G"])


def test_lookup_matched_duplicate_and_unsorted_query_keys() -> None:
    table = KeyTable(
        keys=np.array([10, 20, 50], dtype=np.uint64),
        shared_index=np.array([100, 200, 500], dtype=np.int64),
    )
    keys = np.array([50, 10, 20, 10], dtype=np.uint64)
    keep, shared = table.lookup_matched(keys)
    np.testing.assert_array_equal(keep, [0, 1, 2, 3])
    np.testing.assert_array_equal(shared, [500, 100, 200, 100])


# ── the build-wide key-run merge ─────────────────────────────────────────────

TAG = int(HASH_TAG)


def test_column_run_refuses_a_collision_inside_one_column() -> None:
    value = TAG | 7
    with pytest.raises(key_runs.HashedKeyCollision) as excinfo:
        key_runs.column_run(
            np.array([value, value], dtype=np.uint64),
            np.array([value, value], dtype=np.uint64),
            np.array([11, 12], dtype=np.uint64),
            column=2,
            assembly_bit=key_runs.HG38,
        )
    assert excinfo.value.columns == (2, 2)


def test_hashed_key_collision_survives_the_pool_boundary() -> None:
    """A worker's collision is pickled back to the parent, which reads the two
    columns' raw keys to name them; the fields must survive the trip."""
    restored = pickle.loads(pickle.dumps(key_runs.HashedKeyCollision(TAG | 7, (3, 8))))
    assert isinstance(restored, UnknownKeyEncodingError)
    assert (restored.value, restored.columns) == (TAG | 7, (3, 8))


def test_run_spill_refuses_arrays_that_do_not_pair_up(tmp_path) -> None:
    path = tmp_path / "keyrun.0.npz"
    np.savez(
        path,
        values=np.array([1, 2], dtype=np.uint64),
        assembly_bits=np.array([key_runs.HG38], dtype=np.int8),
        hashed_values=np.empty(0, dtype=np.uint64),
        hashed_check=np.empty(0, dtype=np.uint64),
        hashed_origin=np.empty(0, dtype=np.int32),
    )
    with pytest.raises(UnknownKeyEncodingError, match="refusing to merge it"):
        key_runs.read_run(path)


