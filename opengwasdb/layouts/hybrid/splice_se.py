"""Splice's `se` for an add into an `int8_residual` release (ADR 0109 §3-§5, ruling 10, #522).

An added Analysis is coded into SOURCE's residual SE plane rather than refused. The
Increment carries each SE exactly (`float16`), as it carries `eaf` exactly, and the coding
happens here, at the splice, once: that is where the frequency every residual is coded and
decoded against first exists, because it is the spliced release's, decoded from codes
made against SOURCE's EAF Baselines (`AddedDense.decoded_eaf`, `AddedOverflow.decoded_eaf`).
An Increment build has no such frequency, so a fit taken there would be against values no
reader of the spliced release decodes.

- **The fit.** Each added Analysis's own `se_coefficients` row, from its own observed
  Dense and Overflow cells, as a build fits it (a build has no imputed cell, and
  completion never refits), by the build's owner (`encoding.se.fit_each_analysis`: its sums and
  `solve_log_se`). An Analysis with an SE and no frequency at a cell, or too few or
  degenerate cells to fit, is refused by name, as a build's plane would fall back.
- **The gates**, a build's per-Analysis tests under SOURCE's frozen `residual_range`, never
  re-chosen: the share of its SEs that are exact exceptions within `SE_EXCEPTION_BUDGET`,
  and the worst relative error of its decoded SEs within `SE_RELATIVE_ERROR_BUDGET`
  (ogquery's constants), measured on every cell the plane codes, imputed ones included.
  An out-of-range residual is an exception, as in any build. The
  plane-wide byte comparison against `float16` does not apply: the plane exists.
  Measured by the encoder and the Store Reader's decoder, on the cells as written.

Everything here runs while the splice is planned, so a refusal comes before anything is
written. Kept Analyses are untouched: their codes are carried and their coefficient rows
filtered, as for a drop. The Dense manifest's `completion.se_exceptions` record, a
completion's count of the release's Dense SEs held as exceptions, gains each added
Analysis's entry, counted from these codes (`completion_se_exceptions`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from opengwasdb.encoding.se import AnalysisFits, fit_each_analysis
from opengwasdb.encoding.se_counts import SeExceptionCounts
from opengwasdb.layouts.hybrid.splice_add import AddedDense, AddedOverflow, AddRefused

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


def fit_added_se(
    ids: Sequence[str], encoding: Any, dense: AddedDense, overflow: AddedOverflow,
    baseline: np.ndarray | None,
) -> AddedSe:
    """Fit and gate every added Analysis (module docstring); `baseline` is the spliced
    Overflow's per-variant `eaf_baseline`, as the surgery writes it. Refused, by name, for
    each Analysis that cannot be coded or fails a gate."""
    from opengwasdb.completion.se_exceptions import se_exception_record

    fits = fit_each_analysis(
        ((se, eaf, ai, None if imputed is None else imputed != 1)
         for se, eaf, ai, imputed in _cells(dense, overflow, baseline)), len(ids))
    _refuse_unfittable(ids, fits)
    measured = _Measured.of(encoding, fits.coefficients, _cells(dense, overflow, baseline),
                            len(ids))
    _refuse_gates(ids, measured, float(encoding.se.residual_range))
    return AddedSe(float(encoding.se.residual_range), fits.coefficients,
                   tuple(measured.entries(ids, fits.coefficients)),
                   tuple(se_exception_record(measured.dense, list(ids))["analyses"]))


def completion_se_exceptions(record: Any) -> Any:
    """A joined `completion.se_exceptions` record with its budget verdict taken again over
    every entry it now holds, so an added Analysis over the budget is listed (#301)."""
    from opengwasdb.completion.se_exceptions import se_exception_record

    if not isinstance(record, dict) or not isinstance(record.get("analyses"), list):
        return record
    entries = record["analyses"]
    counts = SeExceptionCounts(*(
        np.array([entry[key] for entry in entries], dtype=np.int64)
        for key in ("n_se", "n_exceptions", "n_imputed_se", "n_imputed_exceptions")))
    return se_exception_record(counts, [entry["analysis_id"] for entry in entries])


def _cells(dense: AddedDense, overflow: AddedOverflow, baseline: np.ndarray | None
           ) -> Iterator[Cells]:
    """Every added cell, Dense band by band and then the Overflow, with the frequency the
    spliced release will decode there."""
    for r0, r1 in dense.bands():
        yield (dense.se_values(r0, r1), dense.decoded_eaf(r0, r1), dense.columns(r0, r1),
               dense.imputed(r0, r1))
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
                         "be coded into it (ADR 0109 §3, ruling 10): " + "; ".join(found))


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
    def of(cls, encoding: Any, coefficients: np.ndarray, batches: Iterable[Cells], n: int
           ) -> _Measured:
        out = cls(np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.float64),
                  SeExceptionCounts.zeros(n))
        for se, eaf, analysis_index, imputed in batches:
            codes = out._add(encoding, coefficients, se, eaf, np.asarray(analysis_index, np.int64))
            if imputed is not None:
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

    def entries(self, ids: Sequence[str], coefficients: np.ndarray) -> Iterator[dict[str, Any]]:
        fractions = self.fractions()
        for i, aid in enumerate(ids):
            yield {"analysis_id": aid,
                   "se_coefficients": [float(x) for x in coefficients[i]],
                   "se_cells": int(self.cells[i]), "se_exceptions": int(self.exceptions[i]),
                   "se_exception_fraction": float(fractions[i]),
                   "se_worst_relative_error": float(self.worst[i])}


def _refuse_gates(ids: Sequence[str], measured: _Measured, residual_range: float) -> None:
    """Each added Analysis over a build's per-Analysis SE gate, by name, gate and value. A
    value that is not within its budget fails, a NaN included, as a build's `_decide_se`
    fails one."""
    from opengwasdb.store_reader.encoding.plan import (
        SE_EXCEPTION_BUDGET,
        SE_RELATIVE_ERROR_BUDGET,
    )

    fractions = measured.fractions()
    found = [f"{aid}: {int(measured.exceptions[i])} of its {int(measured.cells[i])} SEs are "
             f"exact exceptions, a fraction of {fractions[i]:.6g}, over SE_EXCEPTION_BUDGET "
             f"({SE_EXCEPTION_BUDGET})"
             for i, aid in enumerate(ids) if not fractions[i] <= SE_EXCEPTION_BUDGET]
    found += [f"{aid}: its worst relative SE error is {measured.worst[i]:.6g}, over "
              f"SE_RELATIVE_ERROR_BUDGET ({SE_RELATIVE_ERROR_BUDGET})"
              for i, aid in enumerate(ids) if not measured.worst[i] <= SE_RELATIVE_ERROR_BUDGET]
    if found:
        raise AddRefused(
            f"the release's se is int8_residual at its frozen residual_range {residual_range}, "
            "and an added Analysis fails a build's SE gate under it (ADR 0109 §3, ruling 10): "
            + "; ".join(found))


__all__ = ["AddedSe", "completion_se_exceptions", "fit_added_se"]
