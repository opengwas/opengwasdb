"""The r2_pred score codec (epic #556, ADR 0116).

A Reference-Completed 0.4.0 Store holds, per imputed cell, the predicted r2 of
its fill as one byte: ``code = clip(round(r2 × 254), 0, 254)``, read back as
``code / 254``. Code 255 (`R2_NONE`) holds no score: an observed cell, an empty
cell, or a 0.3-series completion's fill, which is never scored. Code 0 (`R2_DROPPED`)
is a fill whose score rounds to 0, which completion drops.

This module is the one definition every layer encodes and decodes with. ogquery
carries the same constants and decode, and a test holds the two equal. Decoding
maps 255 to NaN and never divides it, so a reader cannot mistake the sentinel
for an r2 of 255/254.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "R2_DROPPED",
    "R2_NONE",
    "R2_SCALE",
    "decode_r2",
    "dropped_codes",
    "encode_r2",
    "imputed_from_codes",
    "score_plane_problem",
    "stored_scores",
]

#: The code of a cell that holds no score; never produced by `encode_r2`.
R2_NONE = 255
#: The code of an r2 of 1: the step is ``1 / R2_SCALE``.
R2_SCALE = 254
#: The code of a fill whose score rounds to 0: completion drops it, so no plane holds it.
R2_DROPPED = 0


def encode_r2(r2: ArrayLike) -> np.ndarray:
    """Each score's ``uint8`` code, ``clip(round(r2 × 254), 0, 254)``.

    A score outside [0, 1] clips to the nearest end. A non-finite score has no
    code and is refused: encoding it would put a made-up score in a Store.
    Rounding is NumPy's, half to even.
    """
    scores = np.asarray(r2, dtype=np.float64)
    bad = ~np.isfinite(scores)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum()):,} r2 score(s) are not finite (first {scores[bad].flat[0]!r}); "
            "a score is encoded only when it was computed"
        )
    codes: np.ndarray = np.clip(np.rint(scores * R2_SCALE), 0, R2_SCALE).astype(np.uint8)
    return codes


def decode_r2(code: ArrayLike) -> np.ndarray:
    """Each code's score, ``code / 254`` as float64; NaN where the code is 255.

    A code is an integer from 0 to 255; anything else is refused, not read.
    """
    codes = np.asarray(code)
    if not np.issubdtype(codes.dtype, np.integer):
        raise TypeError(f"r2 codes are integers from 0 to 255, not {codes.dtype}")
    outside = (codes < 0) | (codes > R2_NONE)
    if outside.any():
        raise ValueError(f"r2 code {codes[outside].flat[0]} is outside 0 to 255")
    scored = codes != R2_NONE
    decoded: np.ndarray = np.full(codes.shape, np.nan, dtype=np.float64)
    decoded[scored] = codes[scored] / R2_SCALE
    return decoded


def imputed_from_codes(codes: ArrayLike) -> np.ndarray:
    """The one imputed predicate for a component that scores its fills: a cell is imputed
    where its `r2_pred` code is not `R2_NONE`. Compared to the sentinel, never decoded.

    It lives here, below the layouts and the validation both, so neither rereads the
    sentinel for itself (`validation.scans` re-exports it)."""
    imputed: np.ndarray = (np.asarray(codes) != R2_NONE).astype(np.uint8)
    return imputed


def dropped_codes(codes: ArrayLike) -> np.ndarray:
    """Where a code is `R2_DROPPED`: a fill completion drops, which no stored cell holds."""
    dropped: np.ndarray = np.asarray(codes) == R2_DROPPED
    return dropped


def stored_scores(codes: ArrayLike) -> np.ndarray:
    """Where a code is a score a fill may be stored with, 1 to 254: neither `R2_NONE`, which
    reads as an observed cell, nor `R2_DROPPED`, a fill completion drops."""
    codes = np.asarray(codes)
    stored: np.ndarray = (codes != R2_NONE) & (codes != R2_DROPPED)
    return stored


def score_plane_problem(array: Any) -> str | None:
    """What is wrong with an `r2_pred` array's stored type, if anything (spec §15.1): it is
    `uint8` with fill value `R2_NONE`. Judged on the stored array, before any code is read,
    so no copy is ever narrowed into a value it does not hold."""
    if array.dtype != np.uint8:
        return f"is {array.dtype}, not uint8"
    if int(array.fill_value) != R2_NONE:
        return f"has fill value {array.fill_value}, not {R2_NONE}"
    return None
