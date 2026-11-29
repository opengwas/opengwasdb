"""Rules that hold an Increment's exact SEs, `se_exact`, to what they are (spec §2c,
ADR 0109 §3, #522).

`se_exact` exists so a splice can code each added SE into an `int8_residual` release from
the value a union build codes from, never a `float16` rounding (#355). It is right only
where three things hold, each a rule: only an Increment carries it (a release recording
`provenance.increment_of`); the `se` plane is its `float16` rounding, bit for bit; and the
two hold an SE at exactly the same cells. A grid is read a stored row band at a time and
a sequence a fixed run of cells at a time, so neither is ever held whole.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from opengwasdb.encoding import StoreCodec
from opengwasdb.store.arrays import SE_EXACT
from opengwasdb.validation.rule import Check, Kind, Rule, Target
from opengwasdb.validation.rules.csr import ARRAYS
from opengwasdb.validation.rules.encoding import PLAN, plan_label
from opengwasdb.validation.rules.release import REQUIRED

#: The provenance key an Increment records (`layouts.hybrid.increment.INCREMENT_OF`),
#: spelt here because validation reads a release, not the build that wrote it.
INCREMENT_OF = "increment_of"

#: Cells of a sequence read at a time.
_RUN = 1 << 22


def _carries(target: Target) -> bool:
    return SE_EXACT in target.group


def _release_provenance(target: Target) -> dict[str, object]:
    """The provenance of the release a target belongs to: the root's, whose manifest an
    Increment records `increment_of` in."""
    release = target
    while release.parent is not None:
        release = release.parent
    return dict(release.store.manifest.provenance)


def increment_only(target: Target) -> Iterator[str]:
    """`se_exact` appears only in an Increment."""
    if INCREMENT_OF not in _release_provenance(target):
        yield (f"{plan_label(target)}/{SE_EXACT}: only an Increment carries exact SEs, and "
               f"this release records no provenance.{INCREMENT_OF} (spec §2c)")


def _pairs(target: Target) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """`(first flat position, se, se_exact)`, a stored row band or run at a time."""
    se, exact = target.group["se"], target.group[SE_EXACT]
    if se.ndim == 1:
        for lo in range(0, int(se.shape[0]), _RUN):
            yield lo, np.asarray(se[lo : lo + _RUN]), np.asarray(exact[lo : lo + _RUN])
        return
    rows = int(se.shards[0] if se.shards else se.chunks[0])
    width = int(se.shape[1])
    for r0 in range(0, int(se.shape[0]), rows):
        yield (r0 * width, np.asarray(se[r0 : r0 + rows]).ravel(),
               np.asarray(exact[r0 : r0 + rows]).ravel())


def _first(found: int | None, at: np.ndarray, start: int) -> int | None:
    return found if found is not None or not at.size else start + int(at[0])


def rounds_to_se(target: Target) -> Iterator[str]:
    """`se` is `float16(se_exact)`, bit for bit, wherever `se_exact` holds an SE."""
    if target.encoding.se.is_residual:
        yield (f"{plan_label(target)}/{SE_EXACT}: exact SEs sit beside a float16 se plane "
               "only, and this one is int8_residual")
        return
    codec, apart, first = StoreCodec(target.encoding), 0, None
    for start, se, exact in _pairs(target):
        held = np.flatnonzero(np.isfinite(exact))
        rounded = codec.float16_se(exact[held]).view(np.uint16)
        bad = held[rounded != np.asarray(se[held]).view(np.uint16)]
        apart, first = apart + int(bad.size), _first(first, bad, start)
    if apart:
        yield (f"{plan_label(target)}/se: {apart} cell(s) where it is not the float16 of "
               f"se_exact (first at flat position {first})")


def missingness(target: Target) -> Iterator[str]:
    """`se_exact` and `se` hold an SE at exactly the same cells."""
    apart, first = 0, None
    for start, se, exact in _pairs(target):
        bad = np.flatnonzero(np.isnan(np.asarray(se, dtype=np.float32)) != np.isnan(exact))
        apart, first = apart + int(bad.size), _first(first, bad, start)
    if apart:
        yield (f"{plan_label(target)}: se_exact and se do not hold an SE at the same cells, "
               f"{apart} apart (first at flat position {first})")


RULES: tuple[Rule, ...] = tuple(
    Check(name=name, kinds=Kind.GRID | Kind.CSR, after=(REQUIRED, ARRAYS, *PLAN),
          when=_carries, run=run)
    for name, run in (
        ("se_exact.increment_only", increment_only),
        ("se_exact.rounds_to_se", rounds_to_se),
        ("se_exact.missingness", missingness),
    )
)
