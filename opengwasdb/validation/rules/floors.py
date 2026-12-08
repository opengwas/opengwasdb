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
recorded floor a completion trusted is caught on the release it published. Every
completion carries its source's observations code for code (a Hybrid crossover too:
`carried`, #390), so there the two are equal exactly. Only a splice codes observations
again: an added Analysis's frequencies under SOURCE's plan (ADR 0112 §5), which the
release records in each `provenance.lineage` entry's `added` (`recoded_analyses`). For
such an Analysis each component's minimum may differ from its source's by that
component's plan's decode error and no more: half an `int8_residual` step in logit units
(`EafEncoding.worst_case_relative_error`), none under `float32`, plus the decoded
frequency's own `float32` rounding (`codec.exact_eaf_allowance`;
`holds_applied_floor`). A blank
`completion_observed_maf_floor` (an Analysis the completion gave no fill) and a value that
is no frequency are `completion.below_floor`'s.

A Hybrid's Analysis is one Analysis over two components: its floor is the lower of its
Dense Component's and its Overflow's, so the first component's minima, with its plan's
decode error, wait on the release and the second's pass judges both (as
`associations.z_plausible` sums its counts). A release recording neither column (built
before #568, or completed before #565) is not judged.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from opengwasdb.encoding.codec import eaf_logits_agree, exact_eaf_allowance
from opengwasdb.model.analyses import COMPLETION_OBSERVED_MAF_FLOOR, OBSERVED_MAF_FLOOR
from opengwasdb.store.observed_maf_floor import FloorReader, floor_text, floor_value
from opengwasdb.store_reader.encoding.codec import logit
from opengwasdb.store_reader.enums import PrimaryStorageLayout
from opengwasdb.validation.rule import Rule, Target
from opengwasdb.validation.rules.associations import frequencies, value_fold
from opengwasdb.validation.rules.variants import is_0_4_0
from opengwasdb.validation.scans import Block, completed

__all__ = ["RULE", "RULES", "Lowest", "holds_applied_floor", "recoded_analyses"]

RULE = "analyses.observed_maf_floor"

#: Where a Hybrid's first-judged component leaves its minima for the second.
_WAITING = "observed_maf_floor/first_component"


@dataclass(frozen=True)
class Lowest:
    """Each Analysis's smallest observed MAF so far, ``inf`` where it has none; adding two
    keeps the lower of each, as `ObservedMafFloors.lower` does (an Analysis absent from one
    side keeps the other's, absent from both stays absent). ``slack`` is the decode error,
    in logit units, of the plan this component codes a frequency under, which a splice's
    added cells may differ by (`holds_applied_floor`). The empty one is the fold's zero,
    before any block is read."""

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
    """A standalone component's Analyses on its own minima; a Hybrid's on both components'
    minima, judged when the second component's pass ends."""
    root = target.outer_release()
    parts: tuple[Lowest, ...] = (total,)
    if root.layout is PrimaryStorageLayout.HYBRID:
        waiting = root.forget(_WAITING)
        if waiting is None:
            root.remember(_WAITING, lambda: total)
            return
        parts = (waiting, total)
    if completed(root):
        yield from _judge_completed(root, parts)
        return
    for name, index, row in _rows(root):
        yield from _judged(name, row.get(OBSERVED_MAF_FLOOR) or "", _lowest(parts, index))


def _rows(root: Target) -> Iterator[tuple[str, int, dict[str, str]]]:
    """Each row of the release's `analyses.tsv`, with its id and `analysis_index`."""
    for row in root.analyses.rows:
        try:
            index = int(row.get("analysis_index", ""))
        except ValueError:
            continue  # a malformed row is the analyses.analysis_index rule's
        yield row.get("analysis_id", ""), index, row


def _at(part: Lowest, index: int) -> float:
    return float(part.maf[index]) if index < part.maf.size else np.inf


def _lowest(parts: Sequence[Lowest], index: int) -> float:
    """An Analysis's smallest observed MAF over every component."""
    return min(_at(part, index) for part in parts)


def recoded_analyses(lineage: object) -> frozenset[str]:
    """The Analyses whose observations a splice coded again, by the release's own record:
    each `provenance.lineage` entry names the Analyses its splice added (spec §2b), whose
    frequencies it coded under SOURCE's plan (ADR 0112 §5), and those cells stay so coded
    through every later splice. Every other observation is carried code for code, a
    Hybrid crossover's included (`carried`, #390), so it decodes as its source stored it."""
    entries = lineage if isinstance(lineage, list) else []
    return frozenset(
        aid for entry in entries if isinstance(entry, dict)
        for aid in entry.get("added") or () if isinstance(aid, str)
    )


def _judge_completed(root: Target, parts: Sequence[Lowest]) -> Iterator[str]:
    """A completed release carries no `observed_maf_floor` (§7a), and each completed
    Analysis's `completion_observed_maf_floor` is the smallest MAF of its observed cells:
    exactly, but for an Analysis a splice added, whose each component's cells may differ by
    that component's plan's decode error (`holds_applied_floor`)."""
    yield from _carried_observed_floor(root)
    recoded = recoded_analyses(root.store.manifest.provenance.get("lineage"))
    for name, index, row in _rows(root):
        value = floor_value(row.get(COMPLETION_OBSERVED_MAF_FLOOR) or "")
        if value is None or np.isnan(value):
            continue  # completion.below_floor's: no frequency, or no fill to judge
        minima = [(_at(part, index), part.slack if name in recoded else 0.0) for part in parts]
        if not holds_applied_floor(value, minima):
            yield _applied_unlike_observed(name, value, _lowest(parts, index), name in recoded)


def _carried_observed_floor(root: Target) -> Iterator[str]:
    """A completed release carrying `observed_maf_floor`, which §7a says it drops."""
    if OBSERVED_MAF_FLOOR in root.analyses.fieldnames:
        yield (
            f"{root.store.analyses_path.name} of a completed release carries "
            f"{OBSERVED_MAF_FLOOR}, which only an Observed-Only release records: a completion "
            f"drops it and records the floor it applied as {COMPLETION_OBSERVED_MAF_FLOOR} "
            "(spec §7a)"
        )


def holds_applied_floor(floor: float, minima: Sequence[tuple[float, float]]) -> bool:
    """Whether ``floor`` is the smallest MAF of observations a release holds as ``minima``:
    each component's observed minimum and the decode error, in logit units, of the plan
    that coded its cells again (0 where none did, so the floor must be its minimum
    exactly). A component's source minimum is within that error of its own, plus the
    `float32` rounding of the decoded frequency, which the codec owns
    (`exact_eaf_allowance`) and which is the frequency's, not its complement's: it is taken
    at both alleles of the smaller of the two MAFs, where it is largest. So ``floor``, the
    lowest of the components' source minima, agrees with one of them (`eaf_logits_agree`)
    and is above none by more than its error."""
    held = _held(minima)
    if not held:
        return False
    if not 0.0 < floor <= 0.5 or all(slack == 0.0 for _, slack in held):
        return floor == min(lowest for lowest, _ in held)
    agrees, above = zip(*(_compared(floor, lowest, slack) for lowest, slack in held), strict=True)
    return any(agrees) and not any(above)


def _held(minima: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The components that hold an observation of the Analysis with a usable frequency."""
    return [(lowest, slack) for lowest, slack in minima if np.isfinite(lowest)]


def _compared(floor: float, lowest: float, slack: float) -> tuple[bool, bool]:
    """Whether ``floor`` agrees with one component's source minimum, as its own ``lowest``
    and its plan's ``slack`` place it, and whether it is above every value that minimum
    could have been."""
    if slack == 0.0:
        return floor == lowest, floor > lowest
    nearer = min(floor, lowest)
    rounding = float(exact_eaf_allowance(np.array([nearer, 1.0 - nearer])).max())
    a, b = logit(np.array([floor])), logit(np.array([lowest]))
    agrees = bool(eaf_logits_agree(a, np.array([slack]), b, np.array([rounding]))[0])
    return agrees, bool(a[0] - b[0] > slack + rounding)


def _applied_unlike_observed(name: str, value: float, lowest: float, recoded: bool) -> str:
    stored = (
        f"the smallest MAF of its observed associations in this release is {floor_text(lowest)}"
        if np.isfinite(lowest)
        else "this release stores no observed association of it with a usable frequency"
    )
    allowed = (
        ", further than a splice's coding it again under the release's plan can move it"
        if recoded else ""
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
