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

from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store.open import OpenGWASDBStore
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MAX, N_MISSING
from opengwasdb.store_reader.stored import sequence_arrays

__all__ = [
    "LargestSampleSizes",
    "band_largest",
    "check_sample_sizes",
    "grid_largest_sample_sizes",
    "grid_sizes",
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
        np.maximum(largest, band_largest(codes, f"{store.path}: data.zarr/n, rows {start}-",
                                         columns), out=largest)
    return grid_sizes(columns, largest)


def band_largest(codes: np.ndarray, where: str, columns: object) -> np.ndarray:
    """The largest N in each column of a band of a Dense grid's `n` codes (rows by the
    grid's columns, ``columns`` their `analysis_index`), 0 where a column holds none; a code
    that is no sample size is refused, by Analysis (``where`` names the band). What a
    banded pass over the grid hands each band to (`observed_maf_floor.grid_observations`);
    the parent takes the larger of each band's."""
    _refuse_unreadable(codes, where, columns)
    largest: np.ndarray = _sizes(codes).max(axis=0, initial=0)
    return largest


def grid_sizes(columns: list[int], largest: np.ndarray) -> dict[int, float]:
    """Each grid column's largest N by `analysis_index`, none for a column holding none."""
    return {index: float(n) for index, n in zip(columns, largest.tolist(), strict=True) if n}


def sequence_largest_sample_sizes(path: str | Path, *, n_workers: int = 1) -> dict[int, float]:
    """Each Analysis's largest N in the `n` plane of the release at ``path`` (a Ragged
    release's sequence, or a Hybrid's Overflow), by `analysis_index`; none where the release
    keeps no plane, or the Analysis holds no N in it. Read in bands of `_SEQUENCE_STEP`
    cells (five of the plane's 200,000-cell chunks) across ``n_workers`` forked workers
    (`banded_pass`, #599 review); the parent takes the larger of each band's, which is the
    serial read's whatever the split."""
    group = sequence_arrays(path)
    if "n" not in group:
        return {}
    offsets = np.asarray(group["offsets"][...], dtype=np.int64)
    total = int(offsets[-1])
    if int(group["n"].shape[0]) != total:
        raise ValueError(
            f"{path}: data.zarr/ragged/n has {int(group['n'].shape[0])} cells but offsets "
            f"imply {total}"
        )
    step = max(int(_SEQUENCE_STEP), 1)
    bands = [(start, min(start + step, total)) for start in range(0, total, step)]
    n_analyses = len(offsets) - 1
    largest = np.zeros(n_analyses, dtype=np.int64)
    for band in banded_pass(
        _SequenceBand(str(path), offsets), bands, n_workers,
        what="the largest N of a sequence's n plane", band_bytes=_SEQUENCE_CELL_BYTES * step,
        result_bytes=8 * n_analyses,
    ):
        np.maximum(largest, band, out=largest)
    return {int(index): float(largest[index]) for index in np.flatnonzero(largest)}


#: What a band of the sequence holds a cell: its `uint32` code, its Analysis and its count
#: (`int64` each), and the maximum's scratch.
_SEQUENCE_CELL_BYTES = 32


class _SequenceBand(OpensOnce):
    """One band of a sequence's `n` plane: each Analysis's largest N in cells ``[start,
    stop)``, refused where a code is no sample size (`LargestSampleSizes.add_codes`)."""

    def __init__(self, path: str, offsets: np.ndarray) -> None:
        self.path = path
        self.offsets = offsets

    def band(self, start: int, stop: int) -> np.ndarray:
        plane = self.opened(lambda: sequence_arrays(self.path)["n"])
        # Each cell's Analysis: the last whose slice starts at or before it.
        analysis = np.searchsorted(self.offsets, np.arange(start, stop), side="right") - 1
        largest = LargestSampleSizes(len(self.offsets) - 1)
        largest.add_codes(analysis, np.asarray(plane[start:stop]),
                          f"{self.path}: data.zarr/ragged/n, cells {start}-")
        return largest.largest


class LargestSampleSizes:
    """Accumulates each Analysis's largest stored N over a sequence read in any number of
    pieces: as codes (`add_codes`, `sequence_largest_sample_sizes`), or as the counts a
    decode of the sequence reads anyway (`add`, a Hybrid completion's one decode of its
    Overflow, #593), each refused where it is no sample size, never read as one."""

    def __init__(self, n_analyses: int) -> None:
        self._largest = np.zeros(n_analyses, dtype=np.int64)

    def add_codes(self, analysis: np.ndarray, codes: np.ndarray, where: str) -> None:
        """Cells' `n` codes, and each one's ``analysis_index``."""
        _refuse_unreadable(codes, where, analysis)
        np.maximum.at(self._largest, analysis, _sizes(codes))

    def add(self, analysis: np.ndarray, n: np.ndarray) -> None:
        """Cells' decoded N (``float64``, NaN where a cell holds none: what the Store Reader
        decodes a code to, exactly), and each one's ``analysis_index``, each refused as
        `check` refuses it."""
        counts, held = check_sample_sizes(analysis, n)
        np.maximum.at(
            self._largest, np.asarray(analysis, dtype=np.int64),
            np.where(held, counts, 0).astype(np.int64),
        )

    def add_largest(self, largest: np.ndarray) -> None:
        """Each Analysis's largest N from another reading (`largest`, 0 for none): how a
        pass's parent takes its workers' bands."""
        np.maximum(self._largest, np.asarray(largest, dtype=np.int64), out=self._largest)

    @property
    def largest(self) -> np.ndarray:
        """Each Analysis's largest N so far, 0 where it holds none, by `analysis_index`."""
        return self._largest

    def sizes(self) -> dict[int, float]:
        """Each Analysis's largest N by `analysis_index`; none for one that holds none."""
        largest = self._largest
        return {int(index): float(largest[index]) for index in np.flatnonzero(largest)}


def check_sample_sizes(analysis: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cells' decoded N as counts, and which hold one, refusing by Analysis a count that is
    no code's, 1 to `N_MAX` whole, as its code would be: what a decode that takes no largest
    N (a Hybrid completion's resume, #599 review) still refuses."""
    counts = np.asarray(n, dtype=np.float64)
    held = ~np.isnan(counts)
    bad = held & ((counts < 1) | (counts > N_MAX) | (counts != np.floor(counts)))
    if bad.any():
        at = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"analysis_index {int(np.asarray(analysis)[at])} holds N {counts[at]!r}, which "
            "is no sample size: validate the release before completing it"
        )
    return counts, held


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
