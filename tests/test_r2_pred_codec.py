"""The r2_pred score codec (epic #556, ADR 0116): one byte per imputed cell,
``code = clip(round(r2 × 254), 0, 254)``, ``code / 254`` back, 255 for no score."""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.encoding.r2_pred import (
    R2_DROPPED,
    R2_NONE,
    R2_SCALE,
    decode_r2,
    dropped_codes,
    encode_r2,
    imputed_from_codes,
    stored_scores,
)

EVERY_SCORED_CODE = np.arange(0, 255, dtype=np.uint8)


def test_the_constants_are_the_contract_s() -> None:
    assert (R2_NONE, R2_SCALE) == (255, 254)


def test_each_code_is_a_stored_score_dropped_or_none() -> None:
    """Every byte is one of: `R2_NONE` (not imputed), `R2_DROPPED` (a fill completion drops,
    never stored) or a score from 1 to 254 a fill is stored with."""
    codes = np.arange(256, dtype=np.uint8)
    assert R2_DROPPED == 0
    assert np.flatnonzero(dropped_codes(codes)).tolist() == [R2_DROPPED]
    assert np.flatnonzero(stored_scores(codes)).tolist() == list(range(1, R2_SCALE + 1))
    assert np.flatnonzero(imputed_from_codes(codes) == 0).tolist() == [R2_NONE]


def test_every_code_from_0_to_254_round_trips_through_decode_then_encode() -> None:
    assert len(EVERY_SCORED_CODE) == 255 and EVERY_SCORED_CODE[-1] == 254
    decoded = decode_r2(EVERY_SCORED_CODE)
    assert np.isfinite(decoded).all()
    assert decoded[0] == 0.0 and decoded[-1] == 1.0
    again = encode_r2(decoded)
    assert again.dtype == np.uint8
    np.testing.assert_array_equal(again, EVERY_SCORED_CODE)


def test_a_score_encodes_to_its_nearest_step() -> None:
    # 0.5 × 254 = 127; 0.8 × 254 = 203.2 -> 203; 0.9 × 254 = 228.6 -> 229;
    # 1/508 × 254 = 0.5 rounds half to even -> 0, 3/508 × 254 = 1.5 -> 2.
    scores = [0.5, 0.8, 0.9, 1 / 508, 3 / 508]
    np.testing.assert_array_equal(encode_r2(scores), [127, 203, 229, 0, 2])


def test_out_of_range_scores_clip_and_255_is_never_produced() -> None:
    scores = np.array([-0.5, -1e-9, 1.0 + 1e-9, 1.002, 2.0, 1e300, -1e300])
    codes = encode_r2(scores)
    np.testing.assert_array_equal(codes, [0, 0, 254, 254, 254, 254, 0])
    dense = encode_r2(np.linspace(-1.0, 3.0, 40_001))
    assert dense.max() == 254 and R2_NONE not in dense


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_score_is_refused_not_encoded(bad: float) -> None:
    with pytest.raises(ValueError, match="not finite"):
        encode_r2([0.5, bad])


def test_255_decodes_to_nan_beside_scored_codes() -> None:
    decoded = decode_r2(np.array([R2_NONE, 127, R2_NONE, 254], dtype=np.uint8))
    assert np.isnan(decoded[[0, 2]]).all()
    np.testing.assert_array_equal(decoded[[1, 3]], [127 / 254, 1.0])
    assert np.isnan(decode_r2(R2_NONE))


@pytest.mark.parametrize(("code", "error"), [(256, ValueError), (-1, ValueError), (0.5, TypeError)])
def test_a_code_outside_the_byte_is_refused(code: float, error: type[Exception]) -> None:
    with pytest.raises(error):
        decode_r2(np.array([code]))


def test_the_engine_and_ogquery_agree_on_the_score_constants_and_every_decode() -> None:
    """The seam between the two repositories (#556): one codec on each side of the file.

    Every one of the 256 codes decodes to the same float64, NaN matching NaN, and the
    constants are equal. ogquery is the pinned reader, so this fails when either side moves.
    """
    from ogquery.encoding import plan as reader

    assert (R2_NONE, R2_SCALE) == (reader.R2_NONE, reader.R2_SCALE)
    codes = np.arange(256, dtype=np.uint8)
    ours, theirs = decode_r2(codes), reader.decode_r2(codes)
    assert ours.dtype == theirs.dtype == np.float64
    assert np.array_equal(ours, theirs, equal_nan=True)
    assert np.isnan(ours[R2_NONE]) and not np.isnan(ours[:R2_NONE]).any()
