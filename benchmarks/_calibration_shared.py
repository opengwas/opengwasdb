"""The measures the Reference Completion calibration benchmarks share (#579, #595).

One owner of the predicted-r2 bands, the MAF bins, the squared correlation, a band's
predicted against achieved r2, the slope of true on imputed values and the producing
revision. `benchmark_completion_calibration.py`
(#579) and the variable-N harness (`_variable_n_holdout.py`, #595) both import them, so a
band edge or a correlation cannot differ between their results.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

#: Bands of predicted r2 (the last edge above 1, so a score of 1 falls in the top band).
BINS = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01)
#: Bins of panel minor allele frequency.
MAF_BINS = (0.0, 0.001, 0.01, 0.05, 0.51)


def squared_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """The squared Pearson correlation of ``x`` and ``y``. NaN where none exists, with fewer
    than two values or either without variance (`constant`), as numpy's corrcoef gives it."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2 or constant(x) or constant(y):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1] ** 2)


def constant(x: np.ndarray) -> bool:
    """Whether every value of ``x`` is the same: no variance, so no correlation or slope on
    it. Read from the values, not from `np.std`, which rounding leaves above 0 for equal
    values (240 of 0.1 give 1.4e-17)."""
    return bool(np.ptp(x) == 0)


def band_r2(predicted: np.ndarray, imputed: np.ndarray, truth: np.ndarray
            ) -> tuple[float, float]:
    """A band's mean predicted r2 and its achieved r2, the `squared_correlation` of its
    imputed and true values: calibration's two sides, whose difference each gate reads."""
    return float(np.mean(predicted)), squared_correlation(imputed, truth)


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """The ordinary least-squares slope of ``y`` on ``x``."""
    return float(np.polyfit(x, y, 1)[0])


def git_rev() -> str:
    """The commit of the benchmark code running: blank outside a git checkout."""
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=False, cwd=Path(__file__).resolve().parent)
    return out.stdout.strip()
