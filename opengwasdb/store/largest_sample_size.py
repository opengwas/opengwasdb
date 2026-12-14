"""Each Analysis's largest stored N: the reference N a 0.4.0 completion scales an Analysis
that keeps per-variant N to (#587, owner ruling of 14 December 2026; ADR 0116 decision 2).

An Analysis's `sample_size` is not always about its largest tag N. OGS-00033's GCST90239668
records 99,432 and stores N of 1,286 to 29,612: fitted at `z~ = z sqrt(sample_size / n)`, its
imputed Z were inflated about 1.86-fold. So an Analysis that keeps N, in a Dense grid's
column or a Ragged release's or Hybrid Overflow's `n` plane, is completed at the largest N
it stores; every other Analysis at its `sample_size`, as before.

Nothing a release records says what that largest N is, and the Observed-Only releases a
completion reads were written before this ruling, so it is read here, from the codes,
once, before any block runs: about 5 minutes for OGS-00011's 13.7 million by 955 grid and
under one for its 2.7 billion-cell Overflow plane, read a chunk's height at a time (a
taller read is several times slower in zarr 3's copy into the output). A code that is
neither a sample size nor the missing code is refused, by Analysis, never read as one.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from opengwasdb.store.open import OpenGWASDBStore
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MAX, N_MISSING
from opengwasdb.store_reader.stored import sequence_arrays

__all__ = [
    "grid_largest_sample_sizes",
    "larger_sample_sizes",
    "sequence_largest_sample_sizes",
]

#: How many plane cells a sequence read takes at once.
_SEQUENCE_STEP = 1_000_000


def grid_largest_sample_sizes(store: OpenGWASDBStore) -> dict[int, float]:
    """Each `variant_level` Analysis's largest N in a Dense grid's `n` (a Dense release's, or
    a Hybrid's Dense Component's), by `analysis_index`; none for a grid that keeps no N, or a
    column holding none."""
    declared = store.manifest.encoding.n_grid
    if declared is None:
        return {}
    grid = store.arrays(mode="r")[N_GRID_ARRAY]
    columns = list(declared.analysis_index)
    if tuple(grid.shape)[1:] != (len(columns),):
        raise ValueError(
            f"{store.path}: data.zarr/n has shape {tuple(grid.shape)}, not one column per "
            f"Analysis encoding.n_grid names ({len(columns)})"
        )
    largest = np.zeros(len(columns), dtype=np.int64)
    step = int(grid.chunks[0])
    for start in range(0, int(grid.shape[0]), step):
        codes = np.asarray(grid[start:start + step])
        _refuse_unreadable(codes, f"{store.path}: data.zarr/n, rows {start}-", columns)
        np.maximum(largest, _sizes(codes).max(axis=0, initial=0), out=largest)
    return {index: float(n) for index, n in zip(columns, largest.tolist(), strict=True) if n}


def sequence_largest_sample_sizes(path: str | Path) -> dict[int, float]:
    """Each Analysis's largest N in the `n` plane of the release at ``path`` (a Ragged
    release's sequence, or a Hybrid's Overflow), by `analysis_index`; none where the release
    keeps no plane, or the Analysis holds no N in it."""
    group = sequence_arrays(path)
    if "n" not in group:
        return {}
    plane = group["n"]
    offsets = np.asarray(group["offsets"][...], dtype=np.int64)
    total = int(offsets[-1])
    if int(plane.shape[0]) != total:
        raise ValueError(
            f"{path}: data.zarr/ragged/n has {int(plane.shape[0])} cells but offsets imply {total}"
        )
    largest = np.zeros(len(offsets) - 1, dtype=np.int64)
    for start in range(0, total, _SEQUENCE_STEP):
        stop = min(start + _SEQUENCE_STEP, total)
        codes = np.asarray(plane[start:stop])
        # Each cell's Analysis: the last whose slice starts at or before it.
        analysis = np.searchsorted(offsets, np.arange(start, stop), side="right") - 1
        _refuse_unreadable(codes, f"{path}: data.zarr/ragged/n, cells {start}-", analysis)
        np.maximum.at(largest, analysis, _sizes(codes))
    return {int(index): float(largest[index]) for index in np.flatnonzero(largest)}


def larger_sample_sizes(
    first: Mapping[int, float], second: Mapping[int, float] | None
) -> dict[int, float]:
    """Each Analysis's larger N of two components (a Hybrid's Dense grid and its Overflow)."""
    merged = dict(first)
    for index, n in (second or {}).items():
        merged[index] = max(n, merged.get(index, n))
    return merged


def _sizes(codes: np.ndarray) -> np.ndarray:
    """The codes as counts, 0 where missing."""
    return np.where(codes == N_MISSING, 0, codes).astype(np.int64)


def _refuse_unreadable(codes: np.ndarray, where: str, analyses: object) -> None:
    """Refuse a code that is neither a sample size, 1 to `N_MAX`, nor the missing code."""
    bad = (codes == 0) | ((codes > N_MAX) & (codes != N_MISSING))
    if bad.any():
        at = np.argwhere(bad)[0]
        index = np.asarray(analyses)[at[-1]] if codes.ndim == 2 else np.asarray(analyses)[at[0]]
        raise ValueError(
            f"{where}: analysis_index {int(index)} holds code {int(codes[tuple(at)])}, which is "
            "no sample size: validate the release before completing it"
        )
