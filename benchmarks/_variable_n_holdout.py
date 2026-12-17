"""The variable-N calibration harness's pieces (#595, `notes/595-protocol.md`).

Held-out observed associations are hidden from the production completion, which then
imputes them. Each comparison here reads only fills and truths, never the production code
that made them. The driver is `benchmark_completion_calibration_variable_n.py`.

Every tolerance here is **proposed** (protocol §8, decision D1), not approved. A verdict is
offered for the owner to agree, never asserted.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from opengwasdb.completion.block import BlockReaderFactory, ObservedRead
from opengwasdb.completion.ld_panel import LDBlock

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


@dataclass(frozen=True)
class HeldOut:
    """One Analysis's hidden rows in one block, and their observed Z, SE and N (None for an
    Analysis read without N) as read before they were hidden: the truths."""

    block_id: str
    analysis_index: int
    rows: np.ndarray
    z: np.ndarray
    se: np.ndarray
    n: np.ndarray | None


#: Which rows of an Analysis's read of a block to hide: (block, analysis_index, read).
ChooseTargets = Callable[[LDBlock, int, ObservedRead], np.ndarray]


def masking_reader(
    make_reader: BlockReaderFactory, choose: ChooseTargets, held: list[HeldOut]
) -> BlockReaderFactory:
    """``make_reader`` with the rows ``choose`` names hidden: NaN in Z, SE and N, so the
    completion sees them as unobserved and imputes them. Each non-empty hiding is appended
    to ``held`` with its truths. Nothing else of the read changes, and a read with nothing
    to hide is production's own."""

    def factory(block: LDBlock, alids: list[str | None]) -> tuple[Iterable[int], object]:
        indices, read = make_reader(block, alids)

        def masked(ai: int) -> ObservedRead:
            arrays = read(ai)
            rows = np.asarray(choose(block, ai, arrays), dtype=np.int64)
            z, se = arrays[0], arrays[1]
            n = arrays[2] if len(arrays) == 3 else None
            if not np.isfinite(z[rows]).all():
                raise ValueError(
                    f"LD block {block.block_id}, Analysis {ai}: a hidden row was not observed"
                )
            if len(rows) == 0:
                return arrays
            held.append(HeldOut(
                block.block_id, ai, rows, z[rows].copy(), se[rows].copy(),
                None if n is None else n[rows].copy(),
            ))
            out = tuple(np.array(a, dtype=np.float64, copy=True) for a in arrays)
            for a in out:
                a[rows] = np.nan
            return out  # type: ignore[return-value]

        return indices, masked

    return factory  # type: ignore[return-value]
