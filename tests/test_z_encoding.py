"""Fixed-point `z` encoding: the plan, the codec, and the overflow table.

Issue #114 / ADR 0037 §1. The unit-level half of the change -- the layout
round-trips live in `test_z_encoding_layouts.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.encoding import StoreCodec, ZOverflowBuilder
from opengwasdb.store_reader.encoding.codec import ZOverflowTable
from opengwasdb.store_reader.encoding.plan import (
    Z_OVERFLOW,
    EncodingMeasurements,
    StoreEncoding,
    UnsupportedEncoding,
)
from opengwasdb.store_reader.stats import log10_p_two_sided


def _codec(values: np.ndarray) -> tuple[StoreCodec, np.ndarray]:
    """Encode `values` at flat positions 0..n and return a decoding codec + codes."""
    encoding = StoreEncoding.decide(EncodingMeasurements(n_analyses=1))
    builder = ZOverflowBuilder()
    codes = StoreCodec(encoding).encode_z(
        values, positions=np.arange(len(values)), overflow=builder
    )
    return StoreCodec(encoding, z_overflow=builder.table()), codes


# ── The plan ────────────────────────────────────────────────────────────────


def test_reader_rejects_an_encoding_kind_it_does_not_implement():
    payload = StoreEncoding.decide(EncodingMeasurements(n_analyses=1)).to_manifest()
    payload["z"]["kind"] = "int8_fixed"
    with pytest.raises(UnsupportedEncoding, match="int8_fixed"):
        StoreEncoding.from_manifest(payload)


# ── Round trip ──────────────────────────────────────────────────────────────


def test_a_non_finite_statistic_fails_loudly_rather_than_being_stored():
    with pytest.raises(ValueError, match="non-finite"):
        _codec(np.array([1.0, np.inf], dtype=np.float64))


def test_decoding_an_out_of_range_cell_without_its_table_raises():
    encoding = StoreEncoding.decide(EncodingMeasurements(n_analyses=1))
    codes = np.array([Z_OVERFLOW], dtype=np.int16)
    with pytest.raises(ValueError, match="overflow"):
        StoreCodec(encoding).decode_z(codes, positions=np.arange(1))


def test_an_overflow_table_missing_the_cell_it_is_asked_for_raises():
    codec = StoreCodec(
        StoreEncoding.decide(EncodingMeasurements(n_analyses=1)),
        z_overflow=ZOverflowTable(
            index=np.array([7], dtype=np.int64), value=np.array([47.8], dtype=np.float32)
        ),
    )
    with pytest.raises(ValueError, match="overflow"):
        codec.decode_z(np.array([Z_OVERFLOW], dtype=np.int16), positions=np.array([3]))


# ── What the encoding is for ────────────────────────────────────────────────


def test_worst_case_p_error_across_the_representable_range_stays_under_two_percent():
    encoding = StoreEncoding.decide(EncodingMeasurements(n_analyses=1))
    # Half a quantisation step is the worst a round-to-nearest can do.
    edge = np.array([5.0, 10.0, 20.0, encoding.z.max_representable])
    shifted = edge + 0.5 / encoding.z.scale
    ratio = np.abs(log10_p_two_sided(edge) - log10_p_two_sided(shifted))
    assert np.max(ratio) < np.log10(1.02)


# ── The overflow table ──────────────────────────────────────────────────────


def test_a_table_entry_refuses_positions_and_values_of_different_lengths():
    """An exact-value table pairs one value with one flat position: a short
    value array would leave entries without a value, or drop values, in the
    table a reader decodes the cell from (issue #392)."""
    builder = ZOverflowBuilder()
    with pytest.raises(
        ValueError,
        match=r"the z overflow table: positions of length 3 and values of length 1 "
        r"must be parallel",
    ):
        builder.add(np.array([9, 2, 5]), np.array([40.0]))
    assert len(builder) == 0


