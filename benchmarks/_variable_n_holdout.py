"""The variable-N calibration harness's pieces (#595, `notes/595-protocol.md`).

Held-out observed associations are hidden from the production completion, which then
imputes them. Each comparison here reads only fills and truths, never the production code
that made them. The driver is `benchmark_completion_calibration_variable_n.py`.

Every tolerance here is **proposed** (protocol §8, decision D1), not approved. A verdict is
offered for the owner to agree, never asserted.
"""

from __future__ import annotations

import hashlib

import numpy as np

#: The share of a pair's eligible observed rows hidden (protocol §3; the #579 precedent).
HOLDOUT_FRACTION = 0.2
#: A contiguous holdout's window, in consecutive eligible rows.
RUN = 40
SCHEMES = ("scattered", "contiguous")


def holdout_rng(*parts: str) -> np.random.Generator:
    """The generator of one holdout, seeded by its key alone (store, Analysis, block,
    scheme), so a pair's targets do not depend on the order pairs are drawn in."""
    digest = hashlib.sha256("|".join(parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def holdout(eligible: np.ndarray, scheme: str, rng: np.random.Generator) -> np.ndarray:
    """``ceil(HOLDOUT_FRACTION x len(eligible))`` of the ``eligible`` block rows (sorted, in
    position order), sorted.

    ``scattered``: drawn uniformly without replacement. ``contiguous``: the eligible rows,
    in order, cut into windows of `RUN` from a random offset, windows drawn without
    replacement until enough rows are held, the last trimmed so the count is exact.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"holdout scheme {scheme!r} is not one of {SCHEMES}")
    eligible = np.asarray(eligible, dtype=np.int64)
    if len(eligible) < 2:
        raise ValueError(
            f"{len(eligible)} eligible row(s): a holdout needs tags left beside its targets"
        )
    want = int(np.ceil(HOLDOUT_FRACTION * len(eligible)))
    if scheme == "scattered":
        return np.sort(rng.choice(eligible, want, replace=False))
    offset = int(rng.integers(0, RUN))
    edges = np.unique(np.clip(np.arange(offset - RUN, len(eligible) + RUN, RUN), 0, len(eligible)))
    windows = [eligible[lo:hi] for lo, hi in zip(edges[:-1], edges[1:], strict=True) if hi > lo]
    held: list[np.ndarray] = []
    count = 0
    for k in rng.permutation(len(windows)):
        take = windows[k][: want - count]
        held.append(take)
        count += len(take)
        if count == want:
            break
    return np.sort(np.concatenate(held))
