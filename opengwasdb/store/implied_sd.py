"""The SD an Analysis's stored SEs imply, measured from a release's own observed cells
(opengwasdb-stores#643, ADR 0122 §2a).

A source can say its effects are in SD Units when they are not: OGS-00009 declares every
Analysis `declared_standardised`, and its SEs show linear models on 0/1 outcomes and on
raw category codes. `rescale-effects` therefore measures the scale before it corrects one,
by the estimator a build uses (ADR 0029, `build.phenotype_sd.estimate_phenotype_sd`, the
source-MAF tier): the median of ``se * sqrt(2 f (1 - f) N)`` over the Analysis's own
cells, its dispersion the MAD of the same values, and N its `sample_size`.

- **Observed cells only.** An imputed cell's SE is a constant times the observed median
  (`completion.block`, ADR 0116), so it is no evidence of it; the Association Reader's
  `observed_only` read is the one that tells them apart.
- **A bounded sample, read once.** A build draws at most `DEFAULT_EVIDENCE_SAMPLE` rows per
  Analysis; so does this. The Dense grid is read in windows one inner chunk high, in an
  order that spreads any prefix of them evenly along the genome (a van der Corput order),
  each window read once for every Analysis still short, across the builders' fork pool
  (`store.banded_pass`), until each holds the bound or the grid is exhausted. Each
  Analysis's first `DEFAULT_EVIDENCE_SAMPLE` usable cells, in that order, are its sample.
- **A Hybrid is measured on its Dense Component**: its on-panel cells, which a Dense read
  serves, are a sample of the same Analysis. A Ragged release has no grid, and is refused.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.build.phenotype_sd import (
    DEFAULT_EVIDENCE_SAMPLE,
    estimate_phenotype_sd,
    has_usable_sample_size,
)
from opengwasdb.model.enums import OriginalSdMethod
from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.associations import Cells, DenseGridReader
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout

__all__ = ["METHOD", "ImpliedSd", "ImpliedSdRefusal", "NoGrid", "measure_implied_sds"]

#: The tier a measured SD is recorded under: the release's EAF on an observed cell is the
#: source's, as the build's source-MAF tier reads it.
METHOD = OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF

#: Windows read in the first round, before any Analysis is known to be short: enough for
#: an Analysis observed at a third of a grid's rows to reach the bound at 1,000 rows a window.
_FIRST_ROUND = 64


class ImpliedSdRefusal(Exception):
    """A release whose cells cannot be measured: no grid, or no usable sample size."""


class NoGrid(ImpliedSdRefusal):
    """A release of a layout with no grid (Ragged): no Analysis of it can be measured, and
    each that a run would measure is refused by name (`reason`)."""

    def __init__(self, layout: str, release: Path) -> None:
        super().__init__(f"{release} is a {layout} release: it has no grid to measure an "
                         "implied SD on")
        self.layout, self.release = layout, release

    @property
    def reason(self) -> str:
        return f"a {self.layout} release has no grid to measure an implied SD on"

    def __reduce__(self) -> tuple[type[NoGrid], tuple[str, Path]]:
        return (type(self), (self.layout, self.release))


@dataclass(frozen=True)
class ImpliedSd:
    """One Analysis's measured SD, its dispersion and how many cells it is a median of."""

    sd: float
    dispersion: float
    cells: int

    def as_dict(self) -> dict[str, Any]:
        return {"sd": self.sd, "dispersion": self.dispersion, "cells": self.cells}


def measure_implied_sds(
    release: Path, sample_sizes: Mapping[int, float], n_workers: int = 1
) -> dict[int, ImpliedSd]:
    """The implied SD of each Analysis ``sample_sizes`` names (by `analysis_index`, with
    its N), from ``release``'s observed cells (module docstring). An Analysis with no
    usable cell has a NaN SD and 0 cells: the caller judges it."""
    if not _require_usable(sample_sizes):
        return {}
    component = _grid_component(release)
    z = open_store(component).arrays()["z"]
    order = _spread_windows(int(z.shape[0]), inner_chunk_of(z)[0])
    samples = {index: _Sample() for index in sample_sizes}
    taken = 0
    while taken < len(order) and not _all_full(samples):
        windows = order[taken : taken + max(_FIRST_ROUND, taken)]
        taken += len(windows)
        _read_round(component, windows, samples, n_workers)
    return {index: samples[index].estimate(sample_sizes[index]) for index in sample_sizes}


def _require_usable(sample_sizes: Mapping[int, float]) -> bool:
    """Whether there is anything to measure; a refusal naming each Analysis with no N."""
    unusable = sorted(index for index, n in sample_sizes.items() if not has_usable_sample_size(n))
    if unusable:
        raise ImpliedSdRefusal(f"Analyses {unusable} have no usable sample_size to measure by")
    return bool(sample_sizes)


def _all_full(samples: Mapping[int, _Sample]) -> bool:
    return all(sample.full for sample in samples.values())


def _read_round(
    component: Path, windows: Sequence[tuple[int, int]], samples: Mapping[int, _Sample],
    n_workers: int,
) -> None:
    """One round: ``windows`` read once each across the workers, for every Analysis still
    short of the bound, each one's usable cells added to its sample in window order."""
    short = tuple(sorted(index for index, sample in samples.items() if not sample.full))
    for columns in banded_pass(
        _Window(str(component), short), windows, n_workers,
        what="the implied SD's sample of the grid",
        band_bytes=_window_bytes(windows, len(short)),
        result_bytes=8 * max(hi - lo for lo, hi in windows) * len(short),
    ):
        for index, (se, eaf) in columns.items():
            samples[index].add(se, eaf)


def _grid_component(release: Path) -> Path:
    """The release, or a Hybrid's Dense Component: where its grid is."""
    layout = open_store(release).manifest.primary_layout
    if layout is PrimaryStorageLayout.DENSE:
        return release
    if layout is PrimaryStorageLayout.HYBRID:
        return release / "dense"
    raise NoGrid(layout.value, release)


def _spread_windows(n_rows: int, height: int) -> list[tuple[int, int]]:
    """Every window of ``height`` rows, in van der Corput order: each prefix spreads its
    windows evenly over the grid, so a sample of the first few is not one chromosome's."""
    starts = range(0, n_rows, height)
    bits = max(1, (len(starts) - 1).bit_length())
    keyed = sorted(starts, key=lambda start: int(f"{start // height:0{bits}b}"[::-1], 2))
    return [(start, min(start + height, n_rows)) for start in keyed]


def _window_bytes(windows: Sequence[tuple[int, int]], n_columns: int) -> int:
    """What a worker holds for one window: its cells of four planes as stored, and their
    decoded `z`, `se`, `eaf` and classification beside them (about 40 bytes a cell)."""
    return 40 * max((hi - lo for lo, hi in windows), default=0) * max(n_columns, 1)


@dataclass
class _Sample:
    """One Analysis's evidence so far: its usable cells' SEs and EAFs, in window order."""

    se: list[np.ndarray] = field(default_factory=list)
    eaf: list[np.ndarray] = field(default_factory=list)
    held: int = 0

    @property
    def full(self) -> bool:
        return self.held >= DEFAULT_EVIDENCE_SAMPLE

    def add(self, se: np.ndarray, eaf: np.ndarray) -> None:
        room = DEFAULT_EVIDENCE_SAMPLE - self.held
        if room > 0 and len(se):
            self.se.append(se[:room])
            self.eaf.append(eaf[:room])
            self.held += min(room, len(se))

    def estimate(self, sample_size: float) -> ImpliedSd:
        if not self.held:
            return ImpliedSd(math.nan, math.nan, 0)
        found = estimate_phenotype_sd(
            METHOD, sample_size, se=np.concatenate(self.se), af=np.concatenate(self.eaf))
        return ImpliedSd(found.sd, found.dispersion, self.held)


@dataclass(frozen=True)
class _Window(OpensOnce):
    """One window of the grid's rows across the Analyses being measured: each one's
    observed cells that the estimator can use, as `float64` SE and EAF in row order. The
    rule is `build.phenotype_sd.se_scale_samples`' (a finite SE, an EAF strictly within
    (0, 1)), which the estimator applies again: kept here so the bound counts usable cells."""

    component: str
    columns: tuple[int, ...] = ()

    def reader(self) -> DenseGridReader:
        opened: DenseGridReader = self.opened(self._open)
        return opened

    def band(self, r0: int, r1: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        reader = self.reader()
        found = reader.read(Cells.cross(np.arange(r0, r1), self.columns), observed_only=True,
                            expect_spaces=reader.spaces)
        se = np.asarray(found.se, dtype=np.float64)
        eaf = np.asarray(found.eaf, dtype=np.float64)
        usable = np.isfinite(se) & np.isfinite(eaf) & (eaf > 0) & (eaf < 1)
        analysis = np.asarray(found.analysis_index)[usable]
        order = np.argsort(analysis, kind="stable")
        analysis, se, eaf = analysis[order], se[usable][order], eaf[usable][order]
        edges = np.searchsorted(analysis, self.columns + (np.iinfo(np.int64).max,))
        out = {}
        for i, index in enumerate(self.columns):
            lo, hi = int(edges[i]), int(edges[i + 1])
            out[index] = (se[lo:hi], eaf[lo:hi])
        return out

    def _open(self) -> DenseGridReader:
        release = open_store(Path(self.component))
        return DenseGridReader.open(
            release.arrays(), release.manifest.encoding,
            source=f"Dense grid of {release.path}",
            requires_mask=release.manifest.completion_state is CompletionState.REFERENCE_COMPLETED,
        )
