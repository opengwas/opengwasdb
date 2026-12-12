"""Overflow variants that hold no stored association leave the Hybrid axis (#257).

The Ragged Overflow holds each Analysis's observed associations for the variants off
the Dense Component's axis, so an Overflow variant with none of them is not a variant
the Store holds. A two-pass build (`--reference-panel`) finds such variants in Pass 1's
union, which reads every source row before Association Admission judges it: a variant
whose every row is unusable (`SE=0`, a blank effect) is on its axis. A single-pass
build (`--variant-reference`) discovers its off-reference variants from the rows it
admits, so it never sees one -- save where its fold meets two spellings of a variant
that disagree and drops both, or a reference is narrowed by a panel. The owner ruled
(27 Nov 2026) that such a variant is on neither build's axis.

So after the fold, every Overflow spill is read for the Variant Indices it holds, the
off-panel ones no spill holds are dropped (`find_unassociated`), and the spills are
remapped onto the axis without them (`remap_overflow_spills`). A row on a dropped
variant would be a defect, and is refused.

Checkpointed (issue #227): the drop is recorded before the first spill is remapped,
and each column is rewritten as the fold rewrites one (`replace_overflow_spill`:
staged, marked, moved), so an interrupted remap resumes on the columns it has left,
finishes the move of one it had marked, and never remaps a column twice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.layouts.hybrid.checkpoint import load_npz, save_npz
from opengwasdb.layouts.hybrid.overflow_spills import (
    OverflowSpills,
    finish_overflow_spill,
    load_overflow_spill,
    overflow_spill,
    replace_overflow_spill,
)

__all__ = [
    "UNASSOCIATED",
    "UNASSOCIATED_RULES",
    "UnassociatedDrop",
    "find_unassociated",
    "read_drop",
    "record_drop",
    "remap_overflow_spills",
]

#: The drop's rule, recorded in every Hybrid build's `build_inputs` (ADR 0112 §3): it
#: moves when what leaves the axis changes (#257).
UNASSOCIATED_RULES = "unassociated_off_panel/1"

#: The checkpoint's record of the drop: ``old_to_new`` over the pre-drop axis.
UNASSOCIATED = "unassociated.npz"
#: The checkpoint's per-column marks of a spill rewritten under the drop.
_MARKS = "unassociated"


@dataclass(frozen=True)
class UnassociatedDrop:
    """The axis without its association-less Overflow variants.

    ``old_to_new`` holds, per Variant Index of the axis the spills were written on,
    its index on the axis without them, and ``-1`` where it is dropped.
    """

    old_to_new: np.ndarray

    @property
    def dropped(self) -> np.ndarray:
        """The pre-drop Variant Indices dropped, ascending."""
        return np.flatnonzero(self.old_to_new < 0)

    def kept(self, alids: Sequence[str]) -> list[str]:
        """``alids``, one per pre-drop Variant Index, less the dropped ones."""
        if len(alids) != len(self.old_to_new):
            raise ValueError(
                f"the drop was measured over {len(self.old_to_new)} variant(s), "
                f"and this axis holds {len(alids)}"
            )
        return [alid for alid, new in zip(alids, self.old_to_new.tolist(), strict=True)
                if new >= 0]

    def remap(self, index: np.ndarray, where: str) -> np.ndarray:
        """``index`` on the axis without the dropped variants; refuses one dropped."""
        new: np.ndarray = self.old_to_new[index]
        if (new < 0).any():
            raise RuntimeError(
                f"{where} holds {int((new < 0).sum())} row(s) on a variant dropped for "
                "holding no association: the scan that found it unheld missed them"
            )
        return new


def _held(spill_dir: Path, col: int) -> np.ndarray | None:
    """The distinct Variant Indices one column's Overflow spill holds."""
    path = overflow_spill(spill_dir, col)
    if not path.exists():
        return None
    with np.load(path) as data:
        held: np.ndarray = np.unique(data["variant_index"].astype(np.int64))
    return held


def find_unassociated(
    spills: OverflowSpills, n_shared: int, dense_to_shared: np.ndarray, n_workers: int
) -> UnassociatedDrop:
    """The off-panel variants of an ``n_shared``-row axis, whose Dense rows are
    ``dense_to_shared``, that no column's Overflow spill holds a row of."""
    held = np.zeros(n_shared, dtype=bool)
    held[np.asarray(dense_to_shared, dtype=np.int64)] = True
    columns = range(spills.n_analyses)
    for index in ordered_map(_held, columns, n_workers, shared=spills.spill_dir):
        if index is not None:
            held[index] = True
    old_to_new = np.full(n_shared, -1, dtype=np.int64)
    old_to_new[held] = np.arange(int(held.sum()), dtype=np.int64)
    return UnassociatedDrop(old_to_new)


@dataclass(frozen=True)
class _Remap:
    spill_dir: Path
    drop: UnassociatedDrop
    marker_dir: Path | None
    marked: frozenset[int]


def _remap_column(remap: _Remap, col: int) -> int:
    """Rewrite one column's Overflow spill on the axis without the dropped variants;
    a column a previous run marked only has its move finished."""
    if col in remap.marked:
        finish_overflow_spill(remap.spill_dir, col)
        return col
    overflow = load_overflow_spill(remap.spill_dir, col, remap.drop.old_to_new)
    if overflow is not None:
        replace_overflow_spill(remap.spill_dir, col, overflow, remap.marker_dir)
    return col


def remapped_columns(checkpoint: Path) -> frozenset[int]:
    """The columns whose Overflow spill a checkpointed remap has rewritten (or marked,
    its move still to finish)."""
    marker_dir = checkpoint / _MARKS
    if not marker_dir.exists():
        return frozenset()
    return frozenset(int(path.stem) for path in marker_dir.glob("*.done"))


def remap_overflow_spills(
    spills: OverflowSpills, drop: UnassociatedDrop, n_workers: int,
    checkpoint: Path | None = None,
) -> None:
    """Remap every column's Overflow spill, resuming a checkpointed remap."""
    marker_dir = None
    marked: frozenset[int] = frozenset()
    if checkpoint is not None:
        marked = remapped_columns(checkpoint)
        marker_dir = checkpoint / _MARKS
        marker_dir.mkdir(exist_ok=True)
    remap = _Remap(spills.spill_dir, drop, marker_dir, marked)
    columns = range(spills.n_analyses)
    for _ in ordered_map(_remap_column, columns, n_workers, shared=remap):
        pass


def record_drop(checkpoint: Path, drop: UnassociatedDrop) -> None:
    """Record the drop before any spill is remapped under it."""
    save_npz(checkpoint / UNASSOCIATED, old_to_new=drop.old_to_new)


def read_drop(checkpoint: Path) -> UnassociatedDrop | None:
    """The drop a checkpoint recorded, or ``None`` before one is."""
    path = checkpoint / UNASSOCIATED
    if not path.exists():
        return None
    return UnassociatedDrop(load_npz(path)["old_to_new"].astype(np.int64))
