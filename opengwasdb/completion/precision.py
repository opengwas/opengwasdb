"""The precision of an imputed cell, from its r2_pred code (epic #556, ADR 0116).

Ruling 3 of the epic's handoff: an accepted fill at panel EAF ``p``, with
``h = 2p(1 − p)`` and ``r = decode_r2(code)``, has

- ``SE = s / sqrt(h × reference_n × r)``, where ``s`` is the median, over the
  block's observed tags with 0 < p < 1, of ``se × sqrt(h × n)``, and ``n`` is
  the tag's source N where a Ragged N plane exists and ``reference_n``
  otherwise (`se_scale_s`);
- ``effective_n = reference_n × r``.

``reference_n`` is the largest N an Analysis that keeps per-variant N stores, and every
other Analysis's recorded ``sample_size`` (ruling 2, amended for #587). The SE
is computed from the decoded code, never the raw score, so the stored SE and
the reader's ``effective_n`` agree up to the SE codec's step. Without an N
plane ``imputed_se`` is ``scalar_n_se / sqrt(r)``.

``s`` is ADR 0029's SE-scale median, owned by `opengwasdb.build.phenotype_sd`;
`se_scale_s` names it for completion and adds nothing to it.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from opengwasdb.build.phenotype_sd import se_scale_constant, usable_sample_sizes
from opengwasdb.encoding.r2_pred import R2_SCALE, decode_r2

__all__ = ["effective_n", "imputed_se", "se_scale_s"]


def se_scale_s(se: np.ndarray, af: np.ndarray, n: float | np.ndarray) -> float:
    """The block's SE scale ``s``: the median of ``se × sqrt(2pq × n)`` over the
    tags with finite se, finite af and 0 < af < 1. NaN when no tag qualifies.

    ``n`` is the reference N, or one N per tag (its source N, the reference N
    where it has none). A qualifying tag's N that is not finite and positive is
    refused (`opengwasdb.build.phenotype_sd.se_scale_samples`).
    """
    return se_scale_constant(np.asarray(se, dtype=np.float64), np.asarray(af, dtype=np.float64), n)


def imputed_se(s: float, af: ArrayLike, reference_n: ArrayLike, code: ArrayLike) -> np.ndarray:
    """Each fill's SE, ``s / sqrt(2pq × reference_n × decode_r2(code))``.

    NaN where af is not within (0, 1), where the code is 255 (no score), and
    where it is 0: a score of 0 carries no information, and a code-0 fill is
    dropped, so it has no SE rather than an infinite one.
    """
    p = np.asarray(af, dtype=np.float64)
    r = decode_r2(code)
    information = 2.0 * p * (1.0 - p) * _reference_n(reference_n) * r
    usable = np.isfinite(p) & (p > 0) & (p < 1) & (r > 0)
    se: np.ndarray = np.full(np.broadcast(p, r, information).shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(s, np.sqrt(information), out=se, where=usable)
    return se


def effective_n(reference_n: ArrayLike, code: ArrayLike) -> np.ndarray:
    """Each fill's effective sample size, ``reference_n × code / 254``; NaN where
    the code is 255, which is never divided.

    Multiplied, then divided, in float64: one rounding, the canonical form the
    reader computes (ogquery#35), so the two agree exactly. ``reference_n ×
    decode_r2(code)`` rounds twice and can differ in the last bit.
    """
    n = _reference_n(reference_n)
    scored = ~np.isnan(decode_r2(code))  # checks the codes, and finds the 255s
    n, codes, scored = np.broadcast_arrays(n, np.asarray(code), scored)
    result: np.ndarray = np.full(n.shape, np.nan)
    result[scored] = n[scored] * codes[scored] / R2_SCALE
    return result


def _reference_n(reference_n: ArrayLike) -> np.ndarray:
    """``reference_n`` as float64, refused unless finite and positive throughout."""
    n = np.asarray(reference_n, dtype=np.float64)
    bad = ~usable_sample_sizes(n)
    if bad.any():
        raise ValueError(
            f"reference_n {n[bad].flat[0]!r} is not finite and positive: it is the "
            "Analysis's recorded sample_size, which a fill needs"
        )
    return n
