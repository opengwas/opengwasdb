"""Rules that hold an Increment's exact SEs, `se_exact`, to what they are (spec §2c,
ADR 0109 §3, #522).

`se_exact` exists so a splice can code each added SE into an `int8_residual` release from
the value a union build codes from, never a `float16` rounding (#355). It is right only
where each of these holds, each a rule: only an Increment carries it (a release recording
`provenance.increment_of`); it is `float32`, and the shape of `se`; `se` is a `float16`
plane; it holds no infinite value; the `se` plane is its `float16` rounding, bit for bit;
and the two hold an SE at exactly the same cells. The first four read metadata and are
checks, registered before the association scan so its folds stand on them, each after
only what it reads; the rest fold over that scan's blocks
(`Block.se_exact`), so `se_exact` is read once, a block at a time, under the scan's budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opengwasdb.encoding import StoreCodec
from opengwasdb.store.arrays import SE_EXACT
from opengwasdb.validation.rule import Check, Fold, Kind, Rule, Target
from opengwasdb.validation.rules.associations import VALUES_AFTER
from opengwasdb.validation.rules.csr import ARRAYS
from opengwasdb.validation.rules.encoding import plan_label
from opengwasdb.validation.rules.release import REQUIRED
from opengwasdb.validation.scans import ASSOCIATIONS, Block

#: The provenance key an Increment records (`layouts.hybrid.increment.INCREMENT_OF`),
#: spelt here because validation reads a release, not the build that wrote it.
INCREMENT_OF = "increment_of"

SHAPE = "se_exact.shape"
DTYPE = "se_exact.dtype"


def _carries(target: Target) -> bool:
    return SE_EXACT in target.group


def _beside_float16(target: Target) -> bool:
    """Whether `se_exact` sits beside a `float16` `se` plane, where its cells mean SEs."""
    return _carries(target) and not target.encoding.se.is_residual


def _release_provenance(target: Target) -> dict[str, object]:
    """The provenance of the release a target belongs to: the root's, whose manifest an
    Increment records `increment_of` in."""
    release = target
    while release.parent is not None:
        release = release.parent
    return dict(release.store.manifest.provenance)


def increment_only(target: Target) -> list[str]:
    """`se_exact` appears only in an Increment."""
    if INCREMENT_OF in _release_provenance(target):
        return []
    return [f"{plan_label(target)}/{SE_EXACT}: only an Increment carries exact SEs, and "
            f"this release records no provenance.{INCREMENT_OF} (spec §2c)"]


def shape(target: Target) -> list[str]:
    """`se_exact` has `se`'s shape, one exact SE per cell: read otherwise, a cell would be
    compared with another cell's SE."""
    exact, se = tuple(target.group[SE_EXACT].shape), tuple(target.group["se"].shape)
    if exact == se:
        return []
    return [f"{plan_label(target)}/{SE_EXACT}: shape {exact}, and se's is {se}"]


def dtype(target: Target) -> list[str]:
    """`se_exact` is `float32`: a `float16` copy of `se` would pass every value rule and
    hand a splice the rounding #355 forbids."""
    found = np.dtype(target.group[SE_EXACT].dtype)
    if found == np.float32:
        return []
    return [f"{plan_label(target)}/{SE_EXACT}: dtype {found}, not float32"]


@dataclass(frozen=True)
class Apart:
    """How many cells a fold found wrong, and the flat position of the first."""

    count: int = 0
    first: int | None = None

    def __add__(self, other: Apart) -> Apart:
        return Apart(self.count + other.count,
                     self.first if self.first is not None else other.first)

    @classmethod
    def at(cls, offset: int, bad: np.ndarray) -> Apart:
        return cls(int(bad.size), offset + int(bad[0]) if bad.size else None)


def _pair(block: Block) -> tuple[np.ndarray, np.ndarray]:
    """The block's stored `se` and its `se_exact`, cell for cell, flat."""
    exact = block.se_exact
    if exact is None:
        raise ValueError("the association scan read no se_exact beside se")
    return np.asarray(block.se_codes).ravel(), np.asarray(exact).ravel()


def se_plane(target: Target) -> list[str]:
    """`se_exact` sits beside a `float16` `se` plane only: beside a residual plane's codes
    its cells mean nothing. Read from the declared plan alone."""
    if not target.encoding.se.is_residual:
        return []
    return [f"{plan_label(target)}/{SE_EXACT}: exact SEs sit beside a float16 se plane "
            "only, and this one is int8_residual"]


def _not_rounded(target: Target, block: Block) -> Apart:
    """Cells where `se` is not `float16(se_exact)`, bit for bit."""
    se, exact = _pair(block)
    held = np.flatnonzero(np.isfinite(exact))
    rounded = StoreCodec(target.encoding).float16_se(exact[held]).view(np.uint16)
    return Apart.at(block.offset, held[rounded != se[held].view(np.uint16)])


def _judge_rounded(target: Target, apart: Apart) -> list[str]:
    """`se` is `float16(se_exact)` wherever `se_exact` holds an SE."""
    if not apart.count:
        return []
    return [f"{plan_label(target)}/se: {apart.count} cell(s) where it is not the float16 of "
            f"se_exact (first at flat position {apart.first})"]


def _held_apart(_target: Target, block: Block) -> Apart:
    se, exact = _pair(block)
    return Apart.at(block.offset, np.flatnonzero(np.isnan(se.astype(np.float32))
                                                 != np.isnan(exact)))


def _judge_missingness(target: Target, apart: Apart) -> list[str]:
    """`se_exact` and a `float16` `se` hold an SE at exactly the same cells."""
    if not apart.count:
        return []
    return [f"{plan_label(target)}: se_exact and se do not hold an SE at the same cells, "
            f"{apart.count} apart (first at flat position {apart.first})"]


def _infinite(_target: Target, block: Block) -> Apart:
    _se, exact = _pair(block)
    return Apart.at(block.offset, np.flatnonzero(np.isinf(exact)))


def _judge_finite(target: Target, apart: Apart) -> list[str]:
    """`se_exact` holds no `±inf`: an SE is finite, or absent (NaN)."""
    if not apart.count:
        return []
    return [f"{plan_label(target)}/{SE_EXACT}: {apart.count} infinite value(s) (first at "
            f"flat position {apart.first})"]


_KINDS = Kind.GRID | Kind.CSR
_FOLDS_AFTER = (*VALUES_AFTER, SHAPE, DTYPE)

#: The metadata rules, registered before the association scan's first fold.
CHECKS: tuple[Rule, ...] = (
    Check(name="se_exact.increment_only", kinds=_KINDS, after=(REQUIRED,), when=_carries,
          run=increment_only),
    # Not after the plan rules: one rides the association scan, and a check asking for it
    # before the scan's pass would have it read alone, a second read of what it reads.
    Check(name=SHAPE, kinds=_KINDS, after=(REQUIRED, ARRAYS), when=_carries, run=shape),
    Check(name=DTYPE, kinds=_KINDS, after=(REQUIRED, ARRAYS), when=_carries, run=dtype),
    Check(name="se_exact.se_plane", kinds=_KINDS, after=(REQUIRED,), when=_carries,
          run=se_plane),
)

#: The value rules, folds over the association scan.
FOLDS: tuple[Rule, ...] = (
    Fold(name="se_exact.rounds_to_se", kinds=_KINDS, after=_FOLDS_AFTER, when=_beside_float16,
         scan=ASSOCIATIONS, zero=Apart(), measure=_not_rounded, judge=_judge_rounded),
    Fold(name="se_exact.missingness", kinds=_KINDS, after=_FOLDS_AFTER, when=_beside_float16,
         scan=ASSOCIATIONS, zero=Apart(), measure=_held_apart, judge=_judge_missingness),
    Fold(name="se_exact.finite", kinds=_KINDS, after=_FOLDS_AFTER, when=_carries,
         scan=ASSOCIATIONS, zero=Apart(), measure=_infinite, judge=_judge_finite),
)
