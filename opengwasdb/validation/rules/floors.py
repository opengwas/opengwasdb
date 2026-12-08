"""`analyses.observed_maf_floor`: each recorded Observed MAF Floor is the stored frequencies'
(#568, store-format spec §7a, §12.2, §20.0).

A 0.4.0 build records each Analysis's Observed MAF Floor in `analyses.tsv`, the smallest
minor allele frequency among its stored observed associations with a usable frequency, so a
Reference Completion reads it rather than passing over every frequency before any block
runs. The completion trusts what it reads: verifying it there would need the very pass the
record saves. This rule is the check. It is a fold over the association scan `validate`
already makes, so it costs no extra read: each block adds the smallest MAF of each
Analysis's observed cells, by the owner's own derivation (`observed_maf_floor.FloorReader`),
and the total is held to the record, exactly, as text and value are one float64.

What fails, each Analysis by name:

- a recorded floor that is not the minimum (too high skips targets the Analysis's own
  observations reach; too low imputes ones they do not);
- a blank where the Analysis stores a usable frequency, or a floor where it stores none;
- a recorded value that is no minor allele frequency.

The column is an Observed-Only release's: a completed release does not carry it, and its
`completion_observed_maf_floor` (#565) is `completion.below_floor`'s to judge. That one is
not held to the completed release's own observations, which may differ from its source's
by a plan's step: a Hybrid's crossover codes an Overflow observation under the Dense plan,
and a splice an Increment's frequencies under SOURCE's (measured: 0.1 stored as
0.100122 under `int8_residual`). Imputed cells are not observations, so they are not
counted wherever the column is found. A Hybrid's Analysis is one Analysis over two
components: its floor is the lower of its Dense Component's and its Overflow's, so the
first component's minima wait on the release and the second's pass judges both (as
`associations.z_plausible` sums its counts). A release built before #568 records no
floor, and is not judged.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from opengwasdb.model.analyses import OBSERVED_MAF_FLOOR
from opengwasdb.store.observed_maf_floor import FloorReader, floor_text, floor_value
from opengwasdb.store_reader.enums import PrimaryStorageLayout
from opengwasdb.validation.rule import Rule, Target
from opengwasdb.validation.rules.associations import frequencies, value_fold
from opengwasdb.validation.scans import Block

__all__ = ["RULE", "RULES", "Lowest"]

RULE = "analyses.observed_maf_floor"

#: Where a Hybrid's first-judged component leaves its minima for the second.
_WAITING = "observed_maf_floor/first_component"


@dataclass(frozen=True)
class Lowest:
    """Each Analysis's smallest observed MAF so far, ``inf`` where it has none; adding two
    keeps the lower of each. The empty one is the fold's zero, before any block is read."""

    maf: np.ndarray

    def __add__(self, other: Lowest) -> Lowest:
        if not self.maf.size:
            return other
        if not other.maf.size:
            return self
        return Lowest(np.minimum(self.maf, other.maf))


def _records_a_floor(target: Target) -> bool:
    """Whether the release this target belongs to records an Observed MAF Floor (#568): one
    built before records none, and is not judged."""
    release = target.outer_release()
    if not release.store.analyses_path.exists():
        return False  # the analyses.tsv rules report a release without one
    return OBSERVED_MAF_FLOOR in release.analyses.fieldnames


def _measure(target: Target, block: Block) -> Lowest:
    """The block's smallest observed MAF of each Analysis, by the owner's derivation: a
    cell with a Z, not imputed, and a usable frequency."""
    floors = FloorReader([""] * block.n_analyses)
    eaf = frequencies(target, block)
    if eaf is None:
        return Lowest(floors.lowest())
    observed = ~block.z_missing
    if block.imputed is not None:
        observed &= block.imputed != 1
    if block.analysis is None:
        floors.add_grid(np.where(observed, eaf, np.nan))
    else:
        floors.add_cells(block.analysis[observed], np.asarray(eaf)[observed])
    return Lowest(floors.lowest())


def _judge(target: Target, total: Lowest) -> Iterator[str]:
    """A standalone component's Analyses on its own minima; a Hybrid's on the lower of
    both components', judged when the second component's pass ends."""
    root = target.outer_release()
    if root.layout is PrimaryStorageLayout.HYBRID:
        waiting = root.forget(_WAITING)
        if waiting is None:
            root.remember(_WAITING, lambda: total)
            return
        total = total + waiting
    table = root.analyses
    for row in table.rows:
        try:
            index = int(row.get("analysis_index", ""))
        except ValueError:
            continue  # a malformed row is the analyses.analysis_index rule's
        lowest = float(total.maf[index]) if index < total.maf.size else np.inf
        yield from _judged(
            row.get("analysis_id", ""), row.get(OBSERVED_MAF_FLOOR) or "", lowest
        )


def _judged(name: str, text: str, lowest: float) -> Iterator[str]:
    """What is wrong with one Analysis's recorded floor ``text``, against ``lowest``."""
    value = floor_value(text)
    if value is None:
        yield (
            f"analysis {name!r} has {OBSERVED_MAF_FLOOR}={text!r}, which is not a frequency: "
            "a build records the smallest MAF of its stored frequencies, or a blank (spec §7a)"
        )
    elif np.isnan(value):
        if np.isfinite(lowest):
            yield (
                f"analysis {name!r} records a blank {OBSERVED_MAF_FLOOR}, but the smallest "
                f"MAF of its stored observed frequencies is {floor_text(lowest)}; blank is an "
                "Analysis with no usable frequency (spec §7a)"
            )
    elif value != lowest:
        stored = (
            f"the smallest MAF of its stored observed frequencies is {floor_text(lowest)}"
            if np.isfinite(lowest)
            else "it stores no observed association with a usable frequency"
        )
        yield (
            f"analysis {name!r} records {OBSERVED_MAF_FLOOR}={text}, but {stored}: a 0.4.0 "
            "completion reads the recorded floor and skips or fills targets by it (spec §12.2)"
        )


RULES: tuple[Rule, ...] = (
    value_fold(
        RULE,
        Lowest(np.empty(0)),
        _measure,
        _judge,
        when=_records_a_floor,
    ),
)
