"""Each Analysis's observed MAF floor: a 0.4.0 Reference Completion imputes no target
rarer than the Analysis's own observed associations (#565, ADR 0116 decision 4, spec §12.2).

The owner ruled on 7 Dec 2026, from #563's completion of OGS-00027 (eQTLGen) on the
composite EUR panel, which carries Pan-UKB down to an allele count of 50: 84.7% of its
imputed cells sat at panel MAF below 1%, below anything eQTLGen publishes, where held-out
calibration cannot reach, and the nearest proxy calibrated poorly (coverage 0.84, beta slope
0.52). So an Analysis's **floor** is the smallest minor allele frequency, ``min(f, 1 - f)``,
over its observed associations with a usable frequency (`usable_frequencies`, the rule the
declared MAF filter judges a row's frequency by), and a target whose panel MAF is below it
gets no fill: it is not a fill, not a missing cell, and the Analysis's view at it is what it
was before completion. A target at the floor is kept.

This module owns the floor and the gate; the shared kernel (`completion.block`) calls them,
and each layout supplies only its Analyses' observed frequencies (`FloorReader`). A 0.3
completion reads no frequency and has no floor, so its output is unchanged.

An Analysis with no usable observed frequency has no floor. None is assumed for it: it is
refused, by name, where it would receive fills (`ObservedMafFloors.of`), as an Analysis
without a reference N is (`r2_score.ReferenceSampleSizes`), and one that receives none
completes without it.

A frequency is compared as the release stores it. An imputed cell's EAF is the panel's, one
``float32`` per variant (`completion.reference_eaf`), and an observed one is the Store's own,
so the gate rounds the panel's frequency to ``float32`` before it takes the minor allele's
(`panel_maf`): `validate` then judges a stored imputed cell against the recorded floor and
reaches the kernel's answer exactly (`completion.below_floor`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from opengwasdb.admission.rules import usable_frequencies
from opengwasdb.model.analyses import Analysis

__all__ = [
    "FLOORS_KEY",
    "FloorReader",
    "ObservedMafFloorMissing",
    "ObservedMafFloors",
    "below_floor",
    "below_floor_note",
    "below_floor_total",
    "floor_text",
    "minor_allele_frequencies",
    "panel_maf",
    "with_floor_columns",
]

#: The `build_params.json` key binding a 0.4.0 checkpoint to its Analyses' floors.
FLOORS_KEY = "analysis_observed_maf_floors"


class ObservedMafFloorMissing(ValueError):
    """An Analysis that has fills to fit has no usable observed frequency to floor them by."""


def minor_allele_frequencies(eaf: np.ndarray) -> np.ndarray:
    """``min(f, 1 - f)`` of each frequency, in float64."""
    f = np.asarray(eaf, dtype=np.float64)
    maf: np.ndarray = np.minimum(f, 1.0 - f)
    return maf


def panel_maf(panel_eaf: np.ndarray) -> np.ndarray:
    """Each panel frequency's MAF, at the ``float32`` the release stores it in
    (`completion.reference_eaf`); NaN where the panel gives none."""
    return minor_allele_frequencies(np.asarray(panel_eaf, dtype=np.float32))


def below_floor(panel_eaf: np.ndarray, floor: float) -> np.ndarray:
    """Which targets are rarer in the panel than ``floor``: panel MAF strictly below it.
    A target the panel gives no frequency is not below it (the kernel drops it, as it
    drops every target whose beta cannot be computed)."""
    with np.errstate(invalid="ignore"):
        below: np.ndarray = panel_maf(panel_eaf) < floor
    return below


def floor_text(floor: float | None) -> str:
    """A floor as `analyses.tsv` and a checkpoint record it: the shortest text that reads
    back as the same float64, blank where there is none."""
    return "" if floor is None else repr(float(floor))


@dataclass(frozen=True)
class ObservedMafFloors:
    """Each Analysis's floor by ``analysis_index``, or, for one with no usable observed
    frequency, its name; and ``ids``, every Analysis's id in ``analysis_index`` order,
    which the checkpoint's record names (`record`)."""

    floors: Mapping[int, float]
    #: ``analysis_index`` -> ``analysis_id`` of each Analysis with no usable frequency.
    without: Mapping[int, str]
    ids: tuple[str, ...] = field(default=(), compare=False)

    def known(self, analysis: int) -> bool:
        """Whether ``analysis`` has a floor."""
        return analysis in self.floors

    def of(self, analysis: int) -> float:
        """``analysis``'s floor; refused, by name, where it has none."""
        if analysis in self.floors:
            return self.floors[analysis]
        name = self.without.get(analysis, str(analysis))
        raise ObservedMafFloorMissing(
            f"Analysis {name} has fills to fit but no observed association with a usable "
            "frequency, so its observed MAF floor is unknown: a 0.4.0 completion imputes no "
            "target rarer than an Analysis's own observed associations (spec §12.2). Record "
            "its frequencies, or leave it out of the completion (its ancestry)"
        )

    def get(self, analysis: int) -> float | None:
        """``analysis``'s floor, None where it has none."""
        return self.floors.get(analysis)

    def subset(self, analyses: Iterable[int]) -> ObservedMafFloors:
        """The floors of ``analyses`` only, without the ids (a block task's share)."""
        wanted = set(analyses)
        return ObservedMafFloors(
            {a: f for a, f in self.floors.items() if a in wanted},
            {a: name for a, name in self.without.items() if a in wanted},
        )

    def lower(self, other: ObservedMafFloors) -> ObservedMafFloors:
        """The floors of one set of Analyses observed in two places (a Hybrid's Dense
        Component and its Overflow): each the lower of the two, absent only where both are."""
        indices = {*self.floors, *self.without, *other.floors, *other.without}
        floors = {
            a: min(f for f in (self.floors.get(a), other.floors.get(a)) if f is not None)
            for a in indices if a in self.floors or a in other.floors
        }
        without = {a: self.without.get(a) or other.without[a] for a in indices - set(floors)}
        return ObservedMafFloors(floors, without, self.ids or other.ids)

    def record(self) -> dict[str, Any]:
        """What a checkpoint binds (`FLOORS_KEY`): each Analysis's id and floor as text
        (`floor_text`), in ``analysis_index`` order, and their SHA-256."""
        floors = [[name, floor_text(self.get(i))] for i, name in enumerate(self.ids)]
        text = json.dumps(floors, separators=(",", ":"))
        return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "analyses": floors}


class FloorReader:
    """Accumulates each Analysis's observed MAF floor from its observed frequencies, read
    by a layout in any order and in any number of pieces: a Dense grid by row band
    (`add_grid`), a sequence by run of cells (`add_cells`)."""

    def __init__(self, ids: Iterable[str]) -> None:
        self.ids = tuple(ids)
        self._floor = np.full(len(self.ids), np.inf)

    def add_grid(self, eaf: np.ndarray) -> None:
        """A band of a grid's observed EAF, rows by Analyses (NaN where not observed)."""
        f = np.asarray(eaf, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            maf = np.where(usable_frequencies(f), minor_allele_frequencies(f), np.inf)
        if maf.size:
            np.minimum(self._floor, maf.min(axis=0), out=self._floor)

    def add_cells(self, analysis: np.ndarray, eaf: np.ndarray) -> None:
        """Observed cells of a sequence: each one's ``analysis_index`` and EAF."""
        f = np.asarray(eaf, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            usable = usable_frequencies(f)
        np.minimum.at(
            self._floor, np.asarray(analysis, dtype=np.int64)[usable],
            minor_allele_frequencies(f[usable]),
        )

    def floors(self) -> ObservedMafFloors:
        finite = np.isfinite(self._floor)
        return ObservedMafFloors(
            {int(i): float(self._floor[i]) for i in np.flatnonzero(finite)},
            {int(i): self.ids[i] for i in np.flatnonzero(~finite)},
            self.ids,
        )


def with_floor_columns(
    analysis: Analysis, floors: ObservedMafFloors | None, index: int, rollup: Any,
    completed: bool,
) -> Analysis:
    """``analysis`` with its `analyses.tsv` record of its observed MAF floor (#565): the
    floor, blank where it was not completed or has none, and its blocks' skips below it
    (``rollup``'s, `completion_quality_rollup`); neither column for a 0.3 completion
    (``floors`` None), which has no floor."""
    if floors is None:
        return replace(
            analysis, completion_observed_maf_floor=None, completion_n_below_floor_total=None
        )
    if rollup.n_below_floor_total is None:
        raise AssertionError("a 0.4.0 completion_quality table counts the skips by the floor")
    return replace(
        analysis,
        completion_observed_maf_floor=floor_text(floors.get(index) if completed else None),
        completion_n_below_floor_total=rollup.n_below_floor_total,
    )


def below_floor_total(analyses: Iterable[Analysis]) -> int | None:
    """The targets every Analysis's blocks skipped below its observed MAF floor, from the
    records `with_floor_columns` wrote; None for a 0.3 completion's, which record none."""
    totals = [a.completion_n_below_floor_total for a in analyses]
    if any(total is None for total in totals):
        return None
    return sum(int(total or 0) for total in totals)


def below_floor_note(n_below_floor: int | None) -> str:
    """The completion summary's count of targets its blocks skipped below their Analysis's
    observed MAF floor (#565), for 0.4.0 only. A Dense cell skipped is missing on a panel
    row, so it is among the imputation-failed cells as well."""
    return "" if n_below_floor is None else (
        f", {n_below_floor:,} target(s) skipped below an Analysis's observed MAF floor"
    )
