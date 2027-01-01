"""Splice's `se` for an add into an `int8_residual` release (ADR 0112 §3-§5, ruling 10, #522).

An added Analysis is coded into SOURCE's residual SE plane rather than refused. The
Increment carries each SE exactly, as `se_exact` (`float32`, the source's own value, beside
its `float16` `se` plane, which is that value rounded, #355), as it carries `eaf` exactly,
and the coding happens here, at the splice, once, from `se_exact`: that is where the
frequency every residual is coded and decoded against first exists, because it is the
spliced release's, decoded from codes made against SOURCE's EAF Baselines
(`AddedDense.decoded_eaf`, `AddedOverflow.decoded_eaf`).
An Increment build has no such frequency, so a fit taken there would be against values no
reader of the spliced release decodes.

- **The fit.** Each added Analysis's own `se_coefficients` row, from its own observed
  Dense and Overflow cells, as a build fits it (a build has no imputed cell, and
  completion never refits), by the build's owner (`encoding.se.fit_each_analysis`: its sums and
  `solve_log_se`). An Analysis with an SE and no frequency at a cell, or too few or
  degenerate cells to fit, is refused by name, as a build's plane would fall back.
- **The gates**, a build's per-Analysis tests under SOURCE's frozen `residual_range`, never
  re-chosen: the share of its *observed* SEs that are exact exceptions within
  `SE_EXCEPTION_BUDGET`, as a build, which has no imputed cell, measures it; and the worst
  relative error of its decoded SEs within `SE_RELATIVE_ERROR_BUDGET`, on every cell the
  plane codes, imputed ones included (ogquery's constants). Imputed exceptions are held
  exactly and recorded, never refused, as a Reference Completion records them (#301).
  An out-of-range residual is an exception, as in any build. The
  plane-wide byte comparison against `float16` does not apply: the plane exists.
  Measured by the encoder and the Store Reader's decoder, on the cells as written.

Everything here runs while the splice is planned, so a refusal comes before anything is
written. The Dense grid is walked twice, each a banded pass across the workers that reads
each of the Increment's planes once: to sum the fit, and with it to fill the EAF Baseline
where a Dense SOURCE has none (`sum_grid`, ADR 0125 §4), then to measure the gates. Kept
Analyses are untouched: their codes are carried and their coefficient rows filtered, as for a
drop. The Dense manifest's `completion.se_exceptions` record, a completion's count of the
release's Dense SEs held as exceptions, gains each added Analysis's entry, counted from these
codes (`completion_se_exceptions`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from opengwasdb.encoding.se import AnalysisFits, fit_from_sums, fit_sums
from opengwasdb.encoding.se_counts import SeExceptionCounts
from opengwasdb.splice.add import AddedDense, AddedOverflow, AddRefused
from opengwasdb.store.banded_pass import banded_pass

#: One batch of an added Analysis's cells: exact SEs, the frequencies a reader decodes at
#: them, each cell's added Analysis, and, for a Dense band, its imputed mask.
Cells = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]


@dataclass(frozen=True)
class AddedSe:
    """Each added Analysis's `se_coefficients` row and the gate measurements it passed."""

    residual_range: float
    #: `(n_added, 2)` `float32`, in the Increment's order.
    coefficients: np.ndarray
    #: Per added Analysis, in the Increment's order: its fit and its measurements.
    analyses: tuple[dict[str, Any], ...]
    #: Per added Analysis: its Dense SEs and exceptions, as `completion.se_exceptions`
    #: records them (`completion.se_exceptions.se_exception_record`).
    completion: tuple[dict[str, Any], ...] = ()

    def record(self) -> dict[str, Any]:
        """The splice report's and the lineage entry's record of the fit (§9)."""
        from opengwasdb.store_reader.encoding.plan import (
            SE_EXCEPTION_BUDGET,
            SE_RELATIVE_ERROR_BUDGET,
        )

        return {"residual_range": self.residual_range, "exception_budget": SE_EXCEPTION_BUDGET,
                "relative_error_budget": SE_RELATIVE_ERROR_BUDGET,
                "analyses": [dict(entry) for entry in self.analyses]}


#: What a planning band holds at its peak, an added cell: its frequency, mask and exact SE as
#: read, the decoded frequency, and the coder's `float64` scratch.
BYTES_PER_ADDED_CELL = 64


@dataclass(frozen=True)
class GridSums:
    """What the first pass over the added grid finds (`sum_grid`): each band's sums of the
    SE fit, none where the release's `se` is exact, and the spliced release's whole EAF
    Baseline, None where it keeps none."""

    bands: tuple[Any, ...]
    baseline: np.ndarray | None


def sum_grid(dense: AddedDense, *, fit: bool, n_workers: int) -> GridSums:
    """One banded pass over the added Analyses' grid, on up to `n_workers`: the sums their
    SE fits are solved from, where the plane is residual (``fit``), and the EAF Baseline
    those SEs' frequencies are coded against, filled where SOURCE has none and ``dense``
    fills it (`AddedDense.baseline_rows`)."""
    bands = list(_passed(_Sums(dense, fit), dense, n_workers, "the added Analyses' SE fit"))
    rows = [baseline for _, baseline in bands if baseline is not None]
    return GridSums(tuple(sums for sums, _ in bands if sums is not None),
                    np.concatenate(rows) if rows else None)


def _passed(work: Any, dense: AddedDense, n_workers: int, what: str) -> Iterator[Any]:
    bands = list(dense.bands())
    height = max((r1 - r0 for r0, r1 in bands), default=0)
    return banded_pass(work, bands, n_workers, what=what,
                       band_bytes=BYTES_PER_ADDED_CELL * height * dense.n_added)


@dataclass(frozen=True)
class _Sums:
    """One band of `sum_grid`."""

    dense: AddedDense
    fit: bool

    def band(self, r0: int, r1: int) -> tuple[Any, np.ndarray | None]:
        baseline = self.dense.baseline_rows(r0, r1)
        if not self.fit:
            return None, baseline
        se, eaf, analysis, imputed = _grid_cells(self.dense, r0, r1)
        return fit_sums((se, eaf, analysis, np.asarray(imputed != 1)), self.dense.n_added), baseline


def fit_added_se(
    ids: Sequence[str], encoding: Any, dense: AddedDense, overflow: AddedOverflow | None,
    baseline: np.ndarray | None, *, sums: GridSums, n_workers: int = 1,
) -> AddedSe:
    """Fit and gate every added Analysis (module docstring), from the grid's ``sums``; and,
    for a Hybrid, its ``overflow``, with `baseline` the spliced Overflow's per-variant
    `eaf_baseline`, as the surgery writes it. Refused, by name, for each Analysis that
    cannot be coded or fails a gate."""
    from opengwasdb.completion.se_exceptions import se_exception_record

    n = len(ids)
    beside = [] if overflow is None else list(_overflow_cells(overflow, baseline))
    fits = fit_from_sums(
        [*sums.bands, *(fit_sums((se, eaf, ai, None), n) for se, eaf, ai, _ in beside)], n)
    _refuse_unfittable(ids, fits)
    measured = _Measured.zeros(n)
    for band in _passed(_Measures(dense, encoding, fits.coefficients), dense, n_workers,
                        "the added Analyses' SE gates"):
        measured.merge(band)
    measured.merge(_Measured.of(encoding, fits.coefficients, beside, n))
    _refuse_gates(ids, measured, float(encoding.se.residual_range))
    return AddedSe(float(encoding.se.residual_range), fits.coefficients,
                   tuple(measured.entries(ids, fits.coefficients)),
                   tuple(se_exception_record(measured.dense, list(ids))["analyses"]))


#: What each `completion.se_exceptions` entry counts (`se_exception_record`).
_COUNTED = ("n_se", "n_exceptions", "n_imputed_se", "n_imputed_exceptions")


def se_exception_entries(record: Any) -> list[dict[str, Any]]:
    """A `completion.se_exceptions` record's per-Analysis entries, or a refusal: a record
    whose `analyses` is not a list of entries carrying an `analysis_id` and every count
    cannot be filtered or joined, and its `over_budget` cannot be taken again."""
    entries = record.get("analyses") if isinstance(record, Mapping) else None
    if not isinstance(entries, list) or not all(
            isinstance(e, Mapping) and {"analysis_id", *_COUNTED} <= set(e) for e in entries):
        raise AddRefused(
            "provenance completion.se_exceptions is malformed: its analyses is not a list of "
            f"entries with an analysis_id and {', '.join(_COUNTED)} ({str(entries)[:80]}), so "
            "a splice cannot carry it (ADR 0112 §4)")
    return entries


def completion_se_exceptions(record: Any) -> dict[str, Any]:
    """A `completion.se_exceptions` record, filtered or joined, with its budget verdict
    taken again over every entry it now holds: an added Analysis over the budget is
    listed, and a dropped one is not (#301). A malformed record is refused."""
    from opengwasdb.completion.se_exceptions import se_exception_record

    entries = se_exception_entries(record)
    counts = SeExceptionCounts(*(
        np.array([entry[key] for entry in entries], dtype=np.int64)
        for key in _COUNTED))
    return se_exception_record(counts, [entry["analysis_id"] for entry in entries])


@dataclass(frozen=True)
class _Measures:
    """One band of the gates' pass: its cells coded and measured (`_Measured`)."""

    dense: AddedDense
    encoding: Any
    coefficients: np.ndarray

    def band(self, r0: int, r1: int) -> _Measured:
        return _Measured.of(self.encoding, self.coefficients,
                            [_grid_cells(self.dense, r0, r1)], self.dense.n_added)


def _grid_cells(dense: AddedDense, r0: int, r1: int) -> Cells:
    """Every added cell of the grid's rows `[r0, r1)`, with the frequency the spliced
    release will decode there."""
    return (dense.se_values(r0, r1), dense.decoded_eaf(r0, r1), dense.columns(r0, r1),
            dense.imputed(r0, r1))


def _overflow_cells(overflow: AddedOverflow, baseline: np.ndarray | None) -> Iterator[Cells]:
    """Every added Overflow association, as `_grid_cells`."""
    if len(overflow.variant_index):
        yield overflow.se_values(), overflow.decoded_eaf(baseline), overflow.segments(), None


def _refuse_unfittable(ids: Sequence[str], fits: AnalysisFits) -> None:
    """An added Analysis no residual plane can hold: an SE at a cell with no frequency,
    which a residual cell is coded and decoded against (ADR 0037 §3), or too few or
    degenerate cells for `solve_log_se`."""
    found = [f"{aid}: {int(n)} of its SEs have no EAF at their cell, and an int8_residual "
             "se is coded against each cell's EAF (ADR 0037 §3)"
             for aid, n in zip(ids, fits.without_eaf, strict=True) if n]
    found += [f"{aid}: its SEs cannot be fitted (too few cells, or degenerate frequencies)"
              for aid, ok, n in zip(ids, fits.fitted, fits.without_eaf, strict=True)
              if not ok and not n]
    if found:
        raise AddRefused("the release's se is int8_residual, and an added Analysis cannot "
                         "be coded into it (ADR 0112 §3, ruling 10): " + "; ".join(found))


@dataclass(frozen=True)
class _Measured:
    """Per added Analysis: its SEs, the exact exceptions among them, and the worst
    relative error of a decoded SE against the Increment's exact one."""

    cells: np.ndarray
    exceptions: np.ndarray
    worst: np.ndarray
    #: The Dense cells alone, as completion counts them (`SeExceptionCounts`).
    dense: SeExceptionCounts

    @classmethod
    def zeros(cls, n: int) -> _Measured:
        return cls(np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.float64),
                   SeExceptionCounts.zeros(n))

    def merge(self, other: _Measured) -> None:
        """Add another band's counts, and keep the worse error of each Analysis, a NaN
        above any, in place."""
        self.cells[:] += other.cells
        self.exceptions[:] += other.exceptions
        np.maximum(self.worst, other.worst, out=self.worst)
        self.dense.merge(other.dense)

    @classmethod
    def of(cls, encoding: Any, coefficients: np.ndarray, batches: Iterable[Cells], n: int
           ) -> _Measured:
        out = cls.zeros(n)
        for se, eaf, analysis_index, imputed in batches:
            codes = out._add(encoding, coefficients, se, eaf, np.asarray(analysis_index, np.int64))
            if imputed is not None:
                _refuse_flags(imputed)
                out.dense.add(codes, np.asarray(analysis_index, np.int64), imputed)
        return out

    def _add(self, encoding: Any, coefficients: np.ndarray, se: np.ndarray, eaf: np.ndarray,
             analysis_index: np.ndarray) -> np.ndarray:
        """One batch, coded by the encoder and read back by the Store Reader's decoder;
        its codes."""
        from opengwasdb.encoding.codec import SeExceptionBuilder, StoreCodec
        from opengwasdb.store_reader.encoding.codec import StoreDecoder
        from opengwasdb.store_reader.encoding.plan import SE_EXCEPTION

        made, positions = SeExceptionBuilder(), np.arange(se.size).reshape(se.shape)
        codes = StoreCodec(encoding).encode_se(
            se, eaf=eaf, analysis_index=analysis_index, coefficients=coefficients,
            positions=positions, exceptions=made)
        decoded = StoreDecoder(encoding, se_exceptions=made.table()).decode_se(
            codes, eaf=eaf, analysis_index=analysis_index, coefficients=coefficients,
            positions=positions)
        present = np.isfinite(se)
        np.add.at(self.cells, analysis_index[present], 1)
        np.add.at(self.exceptions, analysis_index[codes == SE_EXCEPTION], 1)
        held = present & (se > 0)
        error = np.abs(np.asarray(decoded, np.float64)[held] / se[held] - 1.0)
        np.maximum.at(self.worst, analysis_index[held], error)
        return np.asarray(codes)

    def fractions(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.cells > 0, self.exceptions / np.maximum(self.cells, 1), 0.0)

    def observed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each Analysis's observed SEs, the exact exceptions among them, and their share:
        what a build, which has no imputed cell, holds to its budget."""
        cells = self.cells - self.dense.n_imputed_se
        exceptions = self.exceptions - self.dense.n_imputed_exceptions
        return cells, exceptions, np.where(cells > 0, exceptions / np.maximum(cells, 1), 0.0)

    def entries(self, ids: Sequence[str], coefficients: np.ndarray) -> Iterator[dict[str, Any]]:
        fractions = self.fractions()
        observed, observed_exceptions, observed_fractions = self.observed()
        for i, aid in enumerate(ids):
            yield {"analysis_id": aid,
                   "se_coefficients": [float(x) for x in coefficients[i]],
                   "se_cells": int(self.cells[i]), "se_exceptions": int(self.exceptions[i]),
                   "se_exception_fraction": float(fractions[i]),
                   "se_observed_cells": int(observed[i]),
                   "se_observed_exceptions": int(observed_exceptions[i]),
                   "se_observed_exception_fraction": float(observed_fractions[i]),
                   "se_worst_relative_error": float(self.worst[i])}


def _refuse_flags(imputed: np.ndarray) -> None:
    """A mask value other than 0 and 1, which `validate` refuses but a plan runs without: it
    would count as observed, and widen the share the exception budget holds."""
    if imputed.size and imputed.max() > 1:
        raise AddRefused(
            f"the Increment's imputed mask holds {int(imputed.max())}, which is neither 0 "
            "(observed) nor 1 (imputed), so its observed SEs cannot be counted (ADR 0112 §5)")


def _refuse_gates(ids: Sequence[str], measured: _Measured, residual_range: float) -> None:
    """Each added Analysis over a build's per-Analysis SE gate, by name, gate and value. A
    value that is not within its budget fails, a NaN included, as a build's `_decide_se`
    fails one."""
    from opengwasdb.store_reader.encoding.plan import (
        SE_EXCEPTION_BUDGET,
        SE_RELATIVE_ERROR_BUDGET,
    )

    cells, exceptions, fractions = measured.observed()
    found = [f"{aid}: {int(exceptions[i])} of its {int(cells[i])} observed SEs are "
             f"exact exceptions, a fraction of {fractions[i]:.6g}, over SE_EXCEPTION_BUDGET "
             f"({SE_EXCEPTION_BUDGET})"
             for i, aid in enumerate(ids) if not fractions[i] <= SE_EXCEPTION_BUDGET]
    found += [f"{aid}: its worst relative SE error is {measured.worst[i]:.6g}, over "
              f"SE_RELATIVE_ERROR_BUDGET ({SE_RELATIVE_ERROR_BUDGET})"
              for i, aid in enumerate(ids) if not measured.worst[i] <= SE_RELATIVE_ERROR_BUDGET]
    if found:
        raise AddRefused(
            f"the release's se is int8_residual at its frozen residual_range {residual_range}, "
            "and an added Analysis fails a build's SE gate under it (ADR 0112 §3, ruling 10): "
            + "; ".join(found))


__all__ = ["AddedSe", "GridSums", "completion_se_exceptions", "fit_added_se",
           "se_exception_entries", "sum_grid"]
