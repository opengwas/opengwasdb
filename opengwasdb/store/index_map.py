"""Where each row of an axis goes when some of its rows leave: the one map a rewrite that
drops Analyses (`layouts.hybrid.splice`) or variants (`completion.extract_observed`) moves
every array through."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["IndexMap"]


@dataclass(frozen=True)
class IndexMap:
    """Old index -> new, -1 where the index has no image. Monotone on the kept, so a kept
    sequence stays in order and a sorted key stays sorted after it is mapped."""

    old_to_new: np.ndarray

    @classmethod
    def keeping(cls, keep: np.ndarray) -> IndexMap:
        """The map that keeps the `True` entries of `keep`, in order."""
        keep = np.asarray(keep, dtype=bool)
        mapped = np.full(len(keep), -1, dtype=np.int64)
        mapped[keep] = np.arange(int(keep.sum()), dtype=np.int64)
        return cls(mapped)

    @property
    def n_before(self) -> int:
        return len(self.old_to_new)

    @property
    def kept(self) -> np.ndarray:
        """The old indices kept, ascending: new index `i` is old `kept[i]`."""
        return np.flatnonzero(self.old_to_new >= 0)

    @property
    def n_after(self) -> int:
        return int((self.old_to_new >= 0).sum())

    def first_moved(self) -> int:
        """The first new index whose old index differs: every new index before it is its own
        old one, so a column or segment before it is unchanged."""
        kept = self.kept
        moved = np.flatnonzero(kept != np.arange(len(kept)))
        return int(moved[0]) if moved.size else len(kept)
