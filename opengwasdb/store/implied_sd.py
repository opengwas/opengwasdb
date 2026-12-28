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
  The side tables a window's decode looks cells up in (EAF and SE exceptions, the Z
  overflow) are read by chunk, each chunk once for the whole measurement, and each window
  handed its entries (`store.exception_runs`).
- **A Hybrid is measured on its Dense Component**: its on-panel cells, which a Dense read
  serves, are a sample of the same Analysis. A Ragged release has no grid, and is refused.
- **Or at each cell's own N** (`own_n`, `correct_sd`): an Analysis whose recorded
  `sample_size` its per-variant N contradict is measured by the same estimator with each
  cell's stored N (`encoding.n_grid`, ADR 0117) in place of that one figure, over its
  observed cells that hold one, the grid's codes read in the same window as the planes.
  The same cells are measured at its `sample_size` as well (`ImpliedSd.at_sample_size`),
  so a reviewer sees both. An Analysis whose per-variant N the release does not keep is
  measured so at one N a reviewer typed (`typed_n`), over all its observed cells. Measured
  so, only cells whose minor allele frequency reaches ``maf_min`` count (`correct_sd`'s
  floor, ADR 0122 decision 27): the bound is on those, and every usable cell read up to the
  last of them is measured too (`ImpliedSd.all_frequencies`), so a reviewer sees where
  rarer variants' SEs disagree with their N.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.build.phenotype_sd import (
    DEFAULT_EVIDENCE_SAMPLE,
    estimate_at_each_n,
    estimate_phenotype_sd,
    has_usable_sample_size,
)
from opengwasdb.model.enums import OriginalSdMethod
from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store.exception_runs import Run, SideTables, band_tables
from opengwasdb.store.largest_sample_size import check_sample_sizes
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.associations import Cells, DenseGridReader
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MISSING
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout

__all__ = [
    "METHOD", "ImpliedSd", "ImpliedSdRefusal", "NoGrid", "StoredN", "grid_n_analyses",
    "measure_implied_sds",
]  # fmt: skip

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
class StoredN:
    """The stored N an implied SD measured at each cell's own N used: least, median, most."""

    min: int
    median: float
    max: int

    def as_dict(self) -> dict[str, Any]:
        return {"min": self.min, "median": self.median, "max": self.max}


#: The minor allele frequency bands an SD measured at each cell's own N is measured in too
#: (`ImpliedSd.by_band`): above `correct_sd`'s floor, a tenth wide, the last holding 0.5.
FREQUENCY_BANDS: tuple[tuple[float, float], ...] = ((0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5))


@dataclass(frozen=True)
class ImpliedSd:
    """One Analysis's measured SD, its dispersion and how many cells it is a median of;
    where it was measured at each cell's own stored N, the N it used (`n`) and the same
    cells measured at the Analysis's `sample_size` (`at_sample_size`); where only cells
    above a minor allele frequency counted, that floor (`maf_min`) and every usable cell of
    the same windows measured at its own N (`all_frequencies`), and the same cells in each
    of the `FREQUENCY_BANDS` (`by_band`), where frequencies that are a panel's are judged
    by how flat it is."""

    sd: float
    dispersion: float
    cells: int
    n: StoredN | None = None
    at_sample_size: ImpliedSd | None = None
    maf_min: float | None = None
    all_frequencies: ImpliedSd | None = None
    by_band: tuple[ImpliedSd, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Its measurement, with the N it used where that was each cell's own and the
        frequency floor it kept to; not its other measurements, which a caller records
        beside it."""
        found: dict[str, Any] = {"sd": self.sd, "dispersion": self.dispersion,
                                 "cells": self.cells}
        if self.n is not None:
            found["n"] = self.n.as_dict()
        if self.maf_min is not None:
            found["maf_min"] = self.maf_min
        return found


def measure_implied_sds(
    release: Path, sample_sizes: Mapping[int, float], n_workers: int = 1,
    own_n: Collection[int] = (), typed_n: Mapping[int, int] | None = None,
    maf_min: float = 0.0,
) -> dict[int, ImpliedSd]:
    """The implied SD of each Analysis ``sample_sizes`` names (by `analysis_index`, with
    its N), from ``release``'s observed cells (module docstring); of those ``own_n`` names,
    at each cell's own stored N, over the cells that hold one; of those ``typed_n`` names,
    at the N it gives, as if each cell had stored it; and those two over the cells whose
    minor allele frequency is at least ``maf_min`` (all frequencies beside). An Analysis
    with no usable cell has a NaN SD and 0 cells: the caller judges it."""
    typed = dict(typed_n or {})
    if not _require_usable(sample_sizes):
        return {}
    component = _grid_component(release)
    store = open_store(component)
    group = store.arrays()
    z = group["z"]
    columns = _grid_columns(store, sorted(own_n))
    order = _spread_windows(int(z.shape[0]), inner_chunk_of(z)[0])
    samples = _samples(sample_sizes, set(columns) | set(typed), typed, maf_min)
    tables = SideTables(component, group, int(z.shape[1]), n_workers)
    taken = 0
    while taken < len(order) and not _all_full(samples):
        windows = order[taken : taken + max(_FIRST_ROUND, taken)]
        taken += len(windows)
        _read_round(component, windows, samples, columns, n_workers, tables)
    return {index: samples[index].estimate(sample_sizes[index]) for index in sample_sizes}


def _samples(
    sample_sizes: Mapping[int, float], own: set[int], typed: Mapping[int, int], maf_min: float
) -> dict[int, _Sample]:
    """An empty sample for each Analysis: of those measured at their own N (``own``), the N
    typed for it if one was, and the frequency floor."""
    return {index: _Sample(own_n=True, typed_n=typed.get(index), maf_min=maf_min)
            if index in own else _Sample() for index in sample_sizes}


def grid_n_analyses(release: Path) -> frozenset[int] | None:
    """The Analyses whose per-variant N ``release``'s grid keeps (`encoding.n_grid`, its Dense
    Component's for a Hybrid), by `analysis_index`; None for a layout with no grid."""
    try:
        component = _grid_component(release)
    except NoGrid:
        return None
    declared = open_store(component).manifest.encoding.n_grid
    return frozenset() if declared is None else frozenset(map(int, declared.analysis_index))


def _grid_columns(store: Any, own_n: Sequence[int]) -> dict[int, int]:
    """Each of ``own_n``'s column in the grid's `n`, by `analysis_index`; refused for one
    whose per-variant N the grid does not keep, which no caller measures so."""
    if not own_n:
        return {}
    declared = store.manifest.encoding.n_grid
    kept = [] if declared is None else [int(index) for index in declared.analysis_index]
    missing = sorted(set(own_n) - set(kept))
    if missing:
        raise ImpliedSdRefusal(
            f"{store.path} keeps no per-variant N for Analyses {missing} (encoding.n_grid)"
        )
    return {index: kept.index(index) for index in own_n}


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
    grid_columns: Mapping[int, int], n_workers: int, tables: SideTables,
) -> None:
    """One round: ``windows`` read once each across the workers, for every Analysis still
    short of the bound, each one's usable cells added to its sample in window order; the
    grid's `n` codes of those measured at their own N (``grid_columns``) read in the same
    window. The side tables a decode looks cells up in are read first, each chunk once for
    every window of the round (`SideTables`), and each window handed its runs of them."""
    short = tuple(sorted(index for index, sample in samples.items() if not sample.full))
    with_n = tuple((index, grid_columns[index]) for index in short if index in grid_columns)
    runs = tables.runs(windows, short)
    for columns in banded_pass(
        _Window(str(component), short, with_n), windows, n_workers,
        what="the implied SD's sample of the grid",
        band_bytes=_window_bytes(windows, len(short)),
        result_bytes=24 * max(hi - lo for lo, hi in windows) * len(short),
        attach=lambda r0, r1: runs.pop((r0, r1)),
    ):
        for index, (se, eaf, n) in columns.items():
            samples[index].add(se, eaf, n)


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
    """What a worker holds for one window: its cells of four planes and the `n` codes as
    stored, and their decoded `z`, `se`, `eaf`, N and classification beside them (about 56
    bytes a cell)."""
    return 56 * max((hi - lo for lo, hi in windows), default=0) * max(n_columns, 1)


@dataclass
class _Sample:
    """One Analysis's evidence so far: its usable cells' SEs, EAFs and, where it is measured
    at its own N (``own_n``), stored N, in window order; the N typed for it, where it was
    (``typed_n``), in place of each cell's."""

    own_n: bool = False
    typed_n: int | None = None
    #: The least minor allele frequency a cell counts at; every usable cell is kept, up to
    #: the last that counts.
    maf_min: float = 0.0
    se: list[np.ndarray] = field(default_factory=list)
    eaf: list[np.ndarray] = field(default_factory=list)
    n: list[np.ndarray] = field(default_factory=list)
    held: int = 0

    @property
    def full(self) -> bool:
        return self.held >= DEFAULT_EVIDENCE_SAMPLE

    def add(self, se: np.ndarray, eaf: np.ndarray, n: np.ndarray) -> None:
        """A window's usable cells, up to the one that fills the bound on counted cells."""
        room = DEFAULT_EVIDENCE_SAMPLE - self.held
        if room <= 0 or not len(se):
            return
        counted = np.cumsum(_common(eaf, self.maf_min))
        cut = int(np.searchsorted(counted, room)) + 1 if counted[-1] > room else len(se)
        self.se.append(se[:cut])
        self.eaf.append(eaf[:cut])
        self.n.append(n[:cut] if self.typed_n is None else np.full(cut, float(self.typed_n)))
        self.held += min(room, int(counted[-1]))

    def estimate(self, sample_size: float) -> ImpliedSd:
        if not self.held:
            return ImpliedSd(math.nan, math.nan, 0)
        se, eaf = np.concatenate(self.se), np.concatenate(self.eaf)
        if not self.own_n:
            found = estimate_phenotype_sd(METHOD, sample_size, se=se, af=eaf)
            return ImpliedSd(found.sd, found.dispersion, self.held)
        n = np.concatenate(self.n)
        every = _at_own_n(se, eaf, n)
        common = _common(eaf, self.maf_min)
        se, eaf, n = se[common], eaf[common], n[common]
        found = estimate_phenotype_sd(METHOD, sample_size, se=se, af=eaf)
        recorded = ImpliedSd(found.sd, found.dispersion, self.held)
        own = _at_own_n(se, eaf, n)
        return ImpliedSd(own.sd, own.dispersion, own.cells, own.n, recorded,
                         self.maf_min, every, _by_band(se, eaf, n))


def _common(eaf: np.ndarray, maf_min: float) -> np.ndarray:
    """Which cells' minor allele frequency is at least ``maf_min``."""
    common: np.ndarray = np.minimum(eaf, 1.0 - eaf) >= maf_min
    return common


def _by_band(se: np.ndarray, eaf: np.ndarray, n: np.ndarray) -> tuple[ImpliedSd, ...]:
    """These cells' implied SD in each of the `FREQUENCY_BANDS`, each at its own N."""
    maf = np.minimum(eaf, 1.0 - eaf)
    last = len(FREQUENCY_BANDS) - 1
    found = []
    for band, (low, high) in enumerate(FREQUENCY_BANDS):
        inside = (maf >= low) & ((maf <= high) if band == last else (maf < high))
        found.append(_at_own_n(se[inside], eaf[inside], n[inside]))
    return tuple(found)


def _at_own_n(se: np.ndarray, eaf: np.ndarray, n: np.ndarray) -> ImpliedSd:
    """The implied SD of these cells, each at its own N, with the N it used."""
    if not len(se):
        return ImpliedSd(math.nan, math.nan, 0)
    found = estimate_at_each_n(se, eaf, n)
    return ImpliedSd(found.sd, found.dispersion, len(se),
                     StoredN(int(n.min()), float(np.median(n)), int(n.max())))


@dataclass(frozen=True)
class _Window(OpensOnce):
    """One window of the grid's rows across the Analyses being measured: each one's
    observed cells that the estimator can use, as `float64` SE, EAF and stored N in row
    order (N NaN for an Analysis not measured at its own). The rule is
    `build.phenotype_sd.se_scale_samples`' (a finite SE, an EAF strictly within (0, 1)),
    which the estimator applies again, and, for an Analysis measured at its own N
    (``with_n``: its `analysis_index` and its column of the grid's `n`), a stored N: kept
    here so the bound counts usable cells."""

    component: str
    columns: tuple[int, ...] = ()
    with_n: tuple[tuple[int, int], ...] = ()

    def reader(self) -> tuple[DenseGridReader, Any]:
        opened: tuple[DenseGridReader, Any] = self.opened(self._open)
        return opened

    def band(
        self, r0: int, r1: int, *runs: Run | None
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The window's usable cells, by Analysis; decoded against ``runs``, the window's
        entries of the grid's side tables, read once for its round (`SideTables`)."""
        reader, grid = self.reader()
        band_tables(reader, runs)
        found = reader.read(Cells.cross(np.arange(r0, r1), self.columns), observed_only=True,
                            expect_spaces=reader.spaces)
        se = np.asarray(found.se, dtype=np.float64)
        eaf = np.asarray(found.eaf, dtype=np.float64)
        analysis = np.asarray(found.analysis_index, dtype=np.int64)
        n = self._stored_n(grid, r0, r1, np.asarray(found.variant_index, np.int64), analysis)
        usable = np.isfinite(se) & np.isfinite(eaf) & (eaf > 0) & (eaf < 1)
        usable &= ~np.isin(analysis, [index for index, _ in self.with_n]) | np.isfinite(n)
        analysis = analysis[usable]
        order = np.argsort(analysis, kind="stable")
        analysis = analysis[order]
        se, eaf, n = (values[usable][order] for values in (se, eaf, n))
        edges = np.searchsorted(analysis, self.columns + (np.iinfo(np.int64).max,))
        out = {}
        for i, index in enumerate(self.columns):
            lo, hi = int(edges[i]), int(edges[i + 1])
            out[index] = (se[lo:hi], eaf[lo:hi], n[lo:hi])
        return out

    def _stored_n(
        self, grid: Any, r0: int, r1: int, rows: np.ndarray, analysis: np.ndarray
    ) -> np.ndarray:
        """Each read cell's stored N, NaN where its Analysis is not measured at its own or
        its cell holds none; a code that is no sample size refuses, by Analysis."""
        n = np.full(len(rows), np.nan)
        if not self.with_n:
            return n
        indices, places = (np.asarray(part, dtype=np.int64) for part in zip(*self.with_n,
                                                                              strict=True))
        codes = np.asarray(grid.get_orthogonal_selection((slice(r0, r1), places)))
        slot = np.full(int(max(analysis.max(initial=0), indices.max())) + 1, -1)
        slot[indices] = np.arange(len(indices))
        mine = slot[analysis]
        held = mine >= 0
        cell = codes[rows[held] - r0, mine[held]]
        decoded = np.where(cell == N_MISSING, np.nan, cell.astype(np.float64))
        check_sample_sizes(analysis[held], decoded)
        n[held] = decoded
        return n

    def _open(self) -> tuple[DenseGridReader, Any]:
        release = open_store(Path(self.component))
        group = release.arrays()
        reader = DenseGridReader.open(
            group, release.manifest.encoding,
            source=f"Dense grid of {release.path}",
            requires_mask=release.manifest.completion_state is CompletionState.REFERENCE_COMPLETED,
        )
        return reader, group[N_GRID_ARRAY] if self.with_n else None
