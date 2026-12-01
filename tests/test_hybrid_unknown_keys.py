"""Unit tests for the uint64 off-reference key encoding (ticket #218).

The encoding is the whole point of the ticket: a lossless packed SNV, a tagged
hash for everything else, and a raw-key side file only for the hashed keys.
These tests pin the round-trip, the tag separation, and the two loud refusals
(collision, out-of-range hash) the spill format depends on.
"""

from __future__ import annotations

import numpy as np
import pytest
from unknown_key_oracle import encode_keys

from opengwasdb.layouts.hybrid import unknown_keys
from opengwasdb.layouts.hybrid.unknown_keys import (
    HASH_TAG,
    MAX_POSITION,
    UnknownKeyEncodingError,
    decode_keys,
    encode_key,
    hashed_lookup,
    is_hashed,
    unpack_key,
)

CANONICAL_CHROMOSOMES = [str(number) for number in range(1, 23)] + ["X", "Y", "MT"]


def test_packed_snv_round_trips_at_the_maximum_position() -> None:
    """Every canonical #216 label packs at the largest 28-bit position, and
    decodes back to exactly the raw key the worker saw."""
    for chromosome in CANONICAL_CHROMOSOMES:
        for ref, alt in (("A", "C"), ("C", "G"), ("G", "T"), ("T", "A")):
            key = f"{chromosome}:{MAX_POSITION}:{ref}:{alt}"
            value = encode_key(key)
            assert value & HASH_TAG == 0, key
            assert unpack_key(value) == key


def test_packed_snv_round_trips_at_position_one() -> None:
    """Position 1 is inside the field; position 0 is not (below)."""
    key = "1:1:A:G"
    assert unpack_key(encode_key(key)) == key


def test_mixed_column_round_trips_in_row_order() -> None:
    keys = ["1:5:A:C", "1:6:A:AT", "X:7:G:T", "1:8:AA:A"]
    encoded = encode_keys(keys)

    assert encoded.values.dtype == np.uint64
    assert encoded.hashed_index.tolist() == [1, 3]
    assert encoded.hashed_raw == ["1:6:A:AT", "1:8:AA:A"]
    assert decode_keys(encoded.values, encoded.hashed_index, encoded.hashed_raw) == keys


def test_non_ascii_position_digits_are_hashed_not_lossily_parsed() -> None:
    """``str.isdigit()`` accepts non-ASCII digits that ``int()`` parses, so
    accepting them would pack the key under a different position than the raw
    key names. They must hash and keep their raw string instead."""
    key = "1:\uff11\uff12:A:G"  # fullwidth 12
    encoded = encode_keys([key])
    assert is_hashed(encoded.values)[0]
    assert decode_keys(encoded.values, encoded.hashed_index, encoded.hashed_raw) == [key]


def test_hash_outside_the_63_bit_region_is_refused_not_truncated(monkeypatch) -> None:
    for value in (1 << 63, -1):
        monkeypatch.setattr(unknown_keys, "_stable_hash", lambda key, value=value: value)
        with pytest.raises(UnknownKeyEncodingError, match="outside the 63-bit hash region"):
            encode_key("1:1:A:AT")


def test_missing_side_entry_fails_loudly() -> None:
    encoded = encode_keys(["1:5:A:AT"])
    with pytest.raises(UnknownKeyEncodingError, match="side file"):
        decode_keys(encoded.values, encoded.hashed_index, [])


def test_hashed_lookup_rejects_a_duplicated_row() -> None:
    encoded = encode_keys(["1:5:A:AT", "1:6:A:GA"])
    with pytest.raises(UnknownKeyEncodingError, match="hashed row"):
        hashed_lookup(encoded.values, np.array([0, 0]), encoded.hashed_raw)


def test_hashed_lookup_rejects_two_swapped_side_entries() -> None:
    """Swapping two genuine raw keys keeps every tagged row covered, so only
    re-deriving each key's encoding can prove the side file pairs the right key
    with the right row. Without that check the spill decodes to the two keys in
    the wrong order, attaching each row's statistics to the other variant."""
    encoded = encode_keys(["1:5:A:AT", "1:6:A:GA"])
    swapped = list(reversed(encoded.hashed_raw))

    with pytest.raises(UnknownKeyEncodingError, match="encodes to"):
        hashed_lookup(encoded.values, encoded.hashed_index, swapped)
    with pytest.raises(UnknownKeyEncodingError, match="encodes to"):
        decode_keys(encoded.values, encoded.hashed_index, swapped)


def test_unpacking_a_hashed_value_is_refused() -> None:
    with pytest.raises(UnknownKeyEncodingError, match="hashed key"):
        unpack_key(encode_key("1:5:A:AT"))


