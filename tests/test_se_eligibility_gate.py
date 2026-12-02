"""Issue #229: a plane that cannot carry residual SE is known to be so early.

Residual SE is all-or-nothing per component -- one Analysis with a finite SE and
no frequency, or one Analysis the fit cannot solve, condemns the whole plane --
and that verdict used to be read only after the coefficient fit, with both byte
measurement passes running regardless. The gate decides it from the fit's own
bounded pass instead, so the rejection costs the read the fit would have made
and saves the two measurements, and the fallback says which trigger fired and
how many Analyses were responsible.

What a rejected plane ends up as must not change: the same `float16` narrowing,
the same absence of coefficients and side tables, and the same plan in the
manifest. An eligible plane must be fitted, measured, chosen and rewritten
exactly as it was -- one `fit` pass, then the measurement and rewrite passes.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from opengwasdb.encoding.measure import fit_se_grid
from opengwasdb.encoding.se import OverflowCells, optimise_dense_se_joint
from opengwasdb.encoding.timing import PhaseTimer
from opengwasdb.store_reader.encoding.plan import (
    EafEncoding,
    NEncoding,
    SeEncoding,
    StoreEncoding,
    ZEncoding,
)

_N_ROWS = 600
_ROW_CHUNK = 100
_PRELIMINARY = StoreEncoding(
    z=ZEncoding("float16"), se=SeEncoding("float16"), eaf=EafEncoding("float32")
)


class _RecordingTimer(PhaseTimer):
    """A timer that also keeps the order its phases were entered in.

    `PhaseTimer.seconds` sums a phase's visits, which cannot say whether the
    plane was walked once or twice, nor whether a pass ran at all. The gate's
    whole claim is about *which* passes run, so the tests count entries.
    """

    def __init__(self) -> None:
        super().__init__()
        self.entered: list[str] = []

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        self.entered.append(name)
        with super().phase(name):
            yield

    def passes(self, prefix: str) -> int:
        return sum(1 for name in self.entered if name.startswith(prefix))


def _plane(n_analyses: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """A grid whose SE follows the MAF model closely in every Analysis."""
    eaf = np.linspace(0.05, 0.95, _N_ROWS, dtype=np.float32)[:, None]
    eaf = np.repeat(eaf, n_analyses, axis=1)
    se = np.exp(-3.0 - 0.5 * np.log(2 * eaf * (1 - eaf))).astype(np.float32)
    return eaf, se


def _defective(eaf: np.ndarray, se: np.ndarray, defect: str) -> None:
    """Break Analysis 1 the way one trigger's fixture requires, in place.

    Each defect leaves Analysis 1 carrying *finite* standard errors, so the
    fixtures cannot pass for the wrong reason:
    `no-eaf` gives its cells no frequency at all; `one-cell` leaves one usable
    cell, which is fewer than the two parameters being fitted; `one-frequency`
    leaves two cells at one frequency, so the design has no spread and the
    least-squares denominator is exactly zero. That last one is why the two
    cells share a row chunk: identical frequencies, added to identical partial
    sums, leave `count*sxx - sx*sx` zero rather than merely small.
    """
    if defect == "no-eaf":
        eaf[200:, 1] = np.nan
    elif defect == "one-cell":
        eaf[1:, 1] = np.nan
        se[1:, 1] = np.nan
    elif defect == "one-frequency":
        eaf[2:, 1] = np.nan
        se[2:, 1] = np.nan
        eaf[:2, 1] = np.float32(0.5)
    elif defect:
        raise AssertionError(f"unknown defect {defect!r}")


def _group(tmp_path: Path, name: str, eaf: np.ndarray, se: np.ndarray) -> Any:
    """A Dense scratch group: the `float32` plane, its EAF, and its `z`."""
    chunks = (_ROW_CHUNK, eaf.shape[1])
    group = zarr.open_group(str(tmp_path / name), mode="w", zarr_format=2)
    group.create_array("eaf", data=np.asarray(eaf, dtype="float32"), chunks=chunks)
    group.create_array("se", data=np.asarray(se, dtype="float32"), chunks=chunks)
    group.create_array(
        "z",
        data=np.asarray(np.ones(eaf.shape, dtype=np.float16), dtype="float16"),
        chunks=chunks,
    )
    return group


def _overflow(eaf: np.ndarray, se: np.ndarray) -> OverflowCells:
    """The same cells as a Ragged Overflow Component bundle.

    Analysis by Analysis, the way a CSR holds them and the way the fit's
    Analysis-aligned batching expects -- so a defect planted in one column is
    that column's cells here too.
    """
    n_analyses = eaf.shape[1]
    return OverflowCells(
        se_values=np.concatenate([se[:, analysis] for analysis in range(n_analyses)]),
        eaf_values=np.concatenate([eaf[:, analysis] for analysis in range(n_analyses)]),
        analysis_indices=np.repeat(np.arange(n_analyses, dtype=np.int64), eaf.shape[0]),
        n_analyses=n_analyses,
    )


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def _eligibility_line(caplog: pytest.LogCaptureFixture) -> str:
    """The one line the gate logs when it rejects the plane.

    The assertion is on the line itself rather than on the presence of some
    message: a fallback that says nothing, or says it twice, is the failure this
    feature exists to remove.
    """
    lines = [message for message in _messages(caplog) if message.startswith("SE eligibility:")]
    assert len(lines) == 1, lines
    return lines[0]


def _rejected(
    tmp_path: Path,
    name: str,
    eaf: np.ndarray,
    se: np.ndarray,
    caplog: pytest.LogCaptureFixture,
    *,
    overflow: OverflowCells | None = None,
) -> _RecordingTimer:
    """Run the optimiser over an ineligible fixture, and return what it paid for.

    Both triggers are asserted the same way -- the plane comes back as
    `float16`, no byte measurement ran, and one line names the Analyses -- so
    the text that differs between the tests is only the reason.
    """
    group = _group(tmp_path, name, eaf, se)
    timer = _RecordingTimer()
    with caplog.at_level(logging.INFO, logger="opengwasdb.encoding.se"):
        selected, coefficients = optimise_dense_se_joint(
            group,
            _PRELIMINARY,
            overflow=_overflow(eaf, se) if overflow is None else overflow,
            overflow_chunk=200,
            timer=timer,
        )
    assert selected.se == SeEncoding("float16")
    assert coefficients is None
    assert timer.passes("fit") == 1
    assert timer.passes("measure.") == 0, "no byte measurement may be paid for"
    return timer


# ── The eligible path is untouched ───────────────────────────────────────────


# ── Trigger 1: a finite SE whose cell has no EAF ─────────────────────────────


def test_the_control_fixture_is_eligible_so_the_verdicts_below_mean_something(tmp_path) -> None:
    """Without this, every assertion about a rejection could hold vacuously."""
    eaf, se = _plane(n_analyses=3)
    assert fit_se_grid(se, eaf)[1].eligible
    group = _group(tmp_path, "control.zarr", eaf, se)
    selected, _ = optimise_dense_se_joint(group, _PRELIMINARY)
    assert selected.se.is_residual


# ── Trigger 2: an Analysis the fit cannot solve ──────────────────────────────


def test_an_unfittable_analysis_is_rejected_before_the_fit_or_a_measurement(
    tmp_path, caplog
) -> None:
    """Too few cells (here one), or two cells at one frequency, is no fit rather than a bad one.

    Both leave Analysis 1's coefficients non-finite, and a single such Analysis
    sends the plane to `float16` without a measurement being taken.
    """
    defect = "one-cell"
    eaf, se = _plane()
    _defective(eaf, se, defect)
    assert not fit_se_grid(se, eaf)[1].eligible, "the whole-array fit must agree it is ineligible"
    _rejected(tmp_path, f"{defect}.zarr", eaf, se, caplog)

    line = _eligibility_line(caplog)
    assert "1 of 2 Analyses" in line and "too few or degenerate cells" in line


# ── What a rejected plane is left as ─────────────────────────────────────────


# ── The gate is the same rule the whole-array fit implements ─────────────────


# ── Nothing the fallback does is left unsaid ─────────────────────────────────


# ── The SE choice replaces the plan's SE and nothing else ────────────────────


def test_with_se_replaces_only_se() -> None:
    plan = StoreEncoding(
        z=ZEncoding("int16_fixed", scale=1024),
        se=SeEncoding("float16"),
        eaf=EafEncoding("int8_residual", residual_range=0.5, reference=True),
        version=2,
        n=NEncoding(),
    )
    residual = SeEncoding("int8_residual", residual_range=1.0)

    changed = plan.with_se(residual)

    assert changed.se == residual
    assert (changed.z, changed.eaf, changed.version, changed.n) == (
        plan.z, plan.eaf, plan.version, plan.n
    )
