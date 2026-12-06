"""The r2_pred score codec (epic #556, ADR 0114).

A Reference-Completed 0.4.0 Store holds, per imputed cell, the predicted r2 of
its fill as one byte: ``code = clip(round(r2 × 254), 0, 254)``, read back as
``code / 254``. Code 255 (`R2_NONE`) holds no score: an observed cell, an empty
cell, or (in the completion kernel until #558 scores fills) a fill not scored.

This module is the one definition every layer encodes and decodes with. ogquery
carries the same constants and decode, and a test holds the two equal. Decoding
maps 255 to NaN and never divides it, so a reader cannot mistake the sentinel
for an r2 of 255/254.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["R2_NONE", "R2_SCALE", "decode_r2", "encode_r2"]

#: The code of a cell that holds no score; never produced by `encode_r2`.
R2_NONE = 255
#: The code of an r2 of 1: the step is ``1 / R2_SCALE``.
R2_SCALE = 254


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
