"""`analyses.observed_maf_floor`: each recorded Observed MAF Floor is the stored frequencies'
(#568, store-format spec §7a, §12.2, §20.0).

A 0.4.0 build records each Analysis's Observed MAF Floor in `analyses.tsv`, the smallest
minor allele frequency among its stored observed associations with a usable frequency, so a
Reference Completion reads it rather than passing over every frequency before any block
runs. The completion trusts a recorded value that is a frequency: verifying it there would
need the very pass the record saves. This rule is the check, on both sides of a completion.
It is a fold over the association scan `validate` already makes, so it costs no extra read:
each block adds the smallest MAF of each Analysis's observed cells (a cell with a Z, not
imputed), by the owner's own derivation (`observed_maf_floor.FloorReader`).

On an **Observed-Only** release the total is held to `observed_maf_floor`, exactly, as text
and value are one float64. Each Analysis fails by name for:

- a recorded floor that is not the minimum (too high skips targets the Analysis's own
  observations reach; too low imputes ones they do not);
- a blank where the Analysis stores a usable frequency, or a floor where it stores none;
- a recorded value that is no minor allele frequency.

On a **completed** 0.4.0 release, which carries no `observed_maf_floor` (§7a; one that does
fails), each completed Analysis's `completion_observed_maf_floor`, the floor its completion
read or derived, is held to the same minimum over the release's observed cells, so a wrong
recorded floor a completion trusted is caught on the release it published. A Dense or
Ragged completion keeps its source's observed codes as stored, so there the two are equal
exactly. A Hybrid's completion may have coded observations again: its crossover codes an
Overflow observation under the Dense Component's plan, and a splice codes an Increment's
frequencies under SOURCE's. There the floor may differ from the minimum by the decode error
of that plan and no more: half an `int8_residual` step in logit units
(`EafEncoding.worst_case_relative_error`), and the `float32` rounding of the decode; none
under a `float32` plan, which stores the frequency exactly. A blank
`completion_observed_maf_floor` (an Analysis the completion gave no fill) and a value that
is no frequency are `completion.below_floor`'s.

A Hybrid's Analysis is one Analysis over two components: its floor is the lower of its
Dense Component's and its Overflow's, so the first component's minima wait on the release
and the second's pass judges both (as `associations.z_plausible` sums its counts). A
release recording neither column (built before #568, or completed before #565) is not
judged.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from opengwasdb.model.analyses import COMPLETION_OBSERVED_MAF_FLOOR, OBSERVED_MAF_FLOOR
from opengwasdb.store.observed_maf_floor import FloorReader, floor_text, floor_value
from opengwasdb.store_reader.encoding.codec import expit, logit
from opengwasdb.store_reader.enums import PrimaryStorageLayout
from opengwasdb.validation.rule import Rule, Target
from opengwasdb.validation.rules.associations import frequencies, value_fold
from opengwasdb.validation.rules.variants import is_0_4_0
from opengwasdb.validation.scans import Block, completed

__all__ = ["RULE", "RULES", "Lowest"]

RULE = "analyses.observed_maf_floor"

#: Where a Hybrid's first-judged component leaves its minima for the second.
_WAITING = "observed_maf_floor/first_component"


@dataclass(frozen=True)
class Lowest:
    """Each Analysis's smallest observed MAF so far, ``inf`` where it has none; adding two
    keeps the lower of each, as `ObservedMafFloors.lower` does (an Analysis absent from one
    side keeps the other's, absent from both stays absent). ``slack`` is the decode error,
    in logit units, of the plan its components code a frequency under: the larger of two
    components'. The empty one is the fold's zero, before any block is read."""

    maf: np.ndarray
    slack: float = 0.0

    def __add__(self, other: Lowest) -> Lowest:
        slack = max(self.slack, other.slack)
        if not self.maf.size:
            return Lowest(other.maf, slack)
        if not other.maf.size:
            return Lowest(self.maf, slack)
        return Lowest(np.minimum(self.maf, other.maf), slack)


def _judges_a_floor(target: Target) -> bool:
    """Whether the release this target belongs to records an Observed MAF Floor (#568), or is
    a completed 0.4.0 release recording the floor its completion applied (#565): one recording
    neither is not judged."""
    release = target.outer_release()
    if not release.store.analyses_path.exists():
        return False  # the analyses.tsv rules report a release without one
    fields = release.analyses.fieldnames
    if OBSERVED_MAF_FLOOR in fields:
        return True
    return completed(release) and is_0_4_0(release) and COMPLETION_OBSERVED_MAF_FLOOR in fields


def _slack(target: Target) -> float:
    """The decode error, in logit units, of the plan this component codes a frequency under:
    half an `int8_residual` step (the codec's own bound), none for `float32`."""
    eaf = target.encoding.eaf
    return float(eaf.worst_case_relative_error) if eaf.is_residual else 0.0


def _measure(target: Target, block: Block) -> Lowest:
    """The block's smallest observed MAF of each Analysis, by the owner's derivation: a
    cell with a Z, not imputed, and a usable frequency."""
    floors = FloorReader([""] * block.n_analyses)
    eaf = frequencies(target, block)
    if eaf is None:
        return Lowest(floors.lowest(), _slack(target))
    observed = ~block.z_missing
    if block.imputed is not None:
        observed &= block.imputed != 1
    if block.analysis is None:
        floors.add_grid(np.where(observed, eaf, np.nan))
    else:
        floors.add_cells(block.analysis[observed], np.asarray(eaf)[observed])
    return Lowest(floors.lowest(), _slack(target))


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
    if completed(root):
        yield from _judge_completed(root, total)
        return
    for name, index, row in _rows(root):
        yield from _judged(name, row.get(OBSERVED_MAF_FLOOR) or "", _lowest(total, index))


def _rows(root: Target) -> Iterator[tuple[str, int, dict[str, str]]]:
    """Each row of the release's `analyses.tsv`, with its id and `analysis_index`."""
    for row in root.analyses.rows:
        try:
            index = int(row.get("analysis_index", ""))
        except ValueError:
            continue  # a malformed row is the analyses.analysis_index rule's
        yield row.get("analysis_id", ""), index, row


def _lowest(total: Lowest, index: int) -> float:
    return float(total.maf[index]) if index < total.maf.size else np.inf


def _judge_completed(root: Target, total: Lowest) -> Iterator[str]:
    """A completed release carries no `observed_maf_floor` (§7a), and each completed
    Analysis's `completion_observed_maf_floor` is the smallest MAF of its observed cells:
    exactly, or within the decode error of the plan a Hybrid's completion coded them again
    under."""
    if OBSERVED_MAF_FLOOR in root.analyses.fieldnames:
        yield (
            f"{root.store.analyses_path.name} of a completed release carries "
            f"{OBSERVED_MAF_FLOOR}, which only an Observed-Only release records: a completion "
            f"drops it and records the floor it applied as {COMPLETION_OBSERVED_MAF_FLOOR} "
            "(spec §7a)"
        )
    slack = total.slack if root.layout is PrimaryStorageLayout.HYBRID else 0.0
    for name, index, row in _rows(root):
        value = floor_value(row.get(COMPLETION_OBSERVED_MAF_FLOOR) or "")
        if value is None or np.isnan(value):
            continue  # completion.below_floor's: no frequency, or no fill to judge
        lowest = _lowest(total, index)
        if not _within(value, lowest, slack):
            yield _applied_unlike_observed(name, value, lowest, slack)


def _within(floor: float, lowest: float, slack: float) -> bool:
    """Whether ``lowest``, the release's observed minimum, is ``floor`` as a decode under a
    plan with this ``slack`` can give it back: the same, under none; else within ``slack``
    logit units of it, widened by the decode's `float32` rounding."""
    if floor == lowest or not np.isfinite(lowest) or slack == 0.0 or floor <= 0.0:
        return bool(floor == lowest)
    at = logit(np.array([floor]))[0]
    low, high = expit(np.array([at - slack, at + slack]))
    low -= float(np.spacing(np.float32(low)))
    high += float(np.spacing(np.float32(high)))
    return bool(low <= lowest <= high)


def _applied_unlike_observed(name: str, value: float, lowest: float, slack: float) -> str:
    stored = (
        f"the smallest MAF of its observed associations in this release is {floor_text(lowest)}"
        if np.isfinite(lowest)
        else "this release stores no observed association of it with a usable frequency"
    )
    allowed = (
        "" if slack == 0.0 else
        f", more than the {slack!r} logit units its plan's decode can move a frequency"
    )
    return (
        f"analysis {name!r} was completed with {COMPLETION_OBSERVED_MAF_FLOOR}="
        f"{floor_text(value)}, but {stored}{allowed}: its completion skipped or filled targets "
        "by a floor its observations do not have, as a wrong recorded observed_maf_floor "
        "gives it (spec §12.2)"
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
        when=_judges_a_floor,
    ),
)
