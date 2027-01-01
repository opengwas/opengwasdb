"""The encoding plan of a Ragged build that stands alone, decided a band at a time (#644).

A Ragged build fits its `se` against itself alone, where a Hybrid's two components share a
fit (`opengwasdb.encoding.se`). `RaggedCSRWriter.eaf_measurements` and `se_measurements`
answer the same questions from the whole component held as several concatenated arrays,
about 440 bytes an association on a GTEx tissue: 40 GB for one tissue, and 4 TB for fifty.
Here each pass reads bands of the writer's cells across forked workers, and the parent
folds what they return, in order.

The answers are the whole-component ones, bit for bit: a frequency's exceptions are counted
against the same baselines; an Analysis's sums are added in the one order, because no band
splits an Analysis where they are fitted; and each candidate's bytes are measured in the
chunks its plane will be written in, because every band there is whole chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding.association_codec import AssociationCodec, Placement
from opengwasdb.encoding.codec import StoreCodec, se_residual_codes
from opengwasdb.encoding.measure import (
    eaf_exception_counts,
    eaf_measurements_of,
    packed_chunk_bytes,
    solve_log_se,
)
from opengwasdb.encoding.memory import pool_workers
from opengwasdb.encoding.se import SideTableCost, fit_sums, packed_coefficients
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store_reader.encoding.plan import (
    SE_EXCEPTION_BUDGET,
    SE_RANGE_CANDIDATES,
    EafMeasurements,
    EncodingMeasurements,
    SeEncoding,
    SeMeasurements,
    StoreEncoding,
)
from opengwasdb.store_reader.layout import ASSOCIATION_SEQUENCE_CHUNK

#: Cells one band aims to hold, and what its worker holds a cell of it: its five planes, the
#: frequency's round trip, and the candidates' codes and masks.
BAND_CELLS = 1 << 24
_BYTES_PER_CELL = 160
#: An exception a band returns: a position, a value and an Analysis.
_BYTES_PER_EXCEPTION = 20


@dataclass(frozen=True)
class OwnPlan:
    """A Ragged build's plan, and its `se` model where the plan codes residuals."""

    encoding: StoreEncoding
    se_coefficients: np.ndarray | None


def decide_own_plan(csr: RaggedCSRWriter, *, n_plane: bool, n_workers: int = 1) -> OwnPlan:
    """One encoding plan for the build ``csr`` holds (ADR 0037, issue #119).

    `eaf` is measured from the frequencies held, and is `absent` where there are none. `se`
    may take the residual coding where every association carries a frequency (ADR 0037 §3),
    but not beside an `n` plane (``n_plane``), so the fit is not run for one: that is the
    BESD builder's choice for eQTLGen's per-pair N (ADR 0067 §4).
    """
    bands = _Bands(csr, csr.offsets, csr.derive_eaf_baseline(n_workers), n_workers)
    eaf = bands.eaf_measurements()
    preliminary = StoreEncoding.decide(EncodingMeasurements(n_analyses=csr.n_analyses, eaf=eaf))
    coefficients, se = (None, None) if n_plane else bands.fit(preliminary)
    encoding = StoreEncoding.decide(EncodingMeasurements(
        n_analyses=csr.n_analyses, eaf=eaf, se=se, n_plane=n_plane,
    ))
    return OwnPlan(encoding, coefficients if encoding.se.is_residual else None)


@dataclass(frozen=True)
class _Bands:
    """The cells a plan is decided from, and how they are read."""

    csr: RaggedCSRWriter
    offsets: np.ndarray
    baseline: np.ndarray
    n_workers: int

    def workers(self, n_bands: int, what: str, result_bytes: int) -> int:
        largest = max(BAND_CELLS, int(np.diff(self.offsets).max(initial=0)))
        return pool_workers(
            self.n_workers, _BYTES_PER_CELL * min(largest, self.csr.n_associations),
            what=what, unit="band of cells", units=n_bands, result_bytes=result_bytes,
        )

    def flat(self) -> list[tuple[int, int]]:
        """Bands of whole chunks, which cut through Analyses."""
        step = max(BAND_CELLS // ASSOCIATION_SEQUENCE_CHUNK, 1) * ASSOCIATION_SEQUENCE_CHUNK
        total = self.csr.n_associations
        return [(lo, min(lo + step, total)) for lo in range(0, total, step)]

    def exception_bytes(self) -> int:
        """The most a band's exceptions hold: the budget's share of it for each candidate, and
        every cell of the two Analyses its ends may cut, which rule nothing out."""
        cut = min(2 * int(np.diff(self.offsets).max(initial=0)), BAND_CELLS)
        share = int(SE_EXCEPTION_BUDGET * BAND_CELLS)
        return _BYTES_PER_EXCEPTION * len(SE_RANGE_CANDIDATES) * (share + cut)

    def whole_analyses(self, lo: int, hi: int, first: int, n: int) -> np.ndarray:
        """Which of Analyses ``[first, first + n)`` have every cell in ``[lo, hi)``."""
        whole: np.ndarray = (self.offsets[first : first + n] >= lo) & (
            self.offsets[first + 1 : first + n + 1] <= hi
        )
        return whole

    def analyses(self) -> list[tuple[int, int]]:
        """Runs of whole Analyses, each about a band of cells, or one Analysis if larger."""
        runs, first = [], 0
        while first < self.csr.n_analyses:
            limit = int(self.offsets[first]) + BAND_CELLS
            last = int(np.searchsorted(self.offsets, limit, side="right")) - 1
            last = min(max(last, first + 1), self.csr.n_analyses)
            runs.append((first, last))
            first = last
        return runs

    def eaf_measurements(self) -> EafMeasurements:
        bands = self.flat()
        found = ordered_map(
            _eaf_band, bands, self.workers(len(bands), "EAF measurement", 1024), shared=self
        )
        return eaf_measurements_of(
            found, n_cells=self.csr.n_associations, n_variants=self.csr.n_variants
        )

    def fit(self, encoding: StoreEncoding) -> tuple[np.ndarray | None, SeMeasurements]:
        """Each Analysis's `log(se)` model and what each candidate range costs, measured
        against the frequencies a reader decodes under ``encoding``."""
        runs = self.analyses()
        codec = _round_trip_codec(encoding, self.baseline)
        sums = np.zeros((5, self.csr.n_analyses))
        eligible = True
        fitted = ordered_map(
            _fit_run, runs, self.workers(len(runs), "SE fit", 64 * self.csr.n_analyses),
            shared=(self, codec),
        )
        for (first, last), found in zip(runs, fitted, strict=True):
            eligible = eligible and found.complete
            sums[:, first:last] = found.sums
        coefficients, solved = solve_log_se(*sums)
        if not (eligible and solved):
            # No candidate can be chosen, so none is measured: the plane is `float16`.
            return None, SeMeasurements()
        return coefficients, self._measured(codec, coefficients)

    def _measured(self, codec: AssociationCodec, coefficients: np.ndarray) -> SeMeasurements:
        bands = self.flat()
        cost = _SeCost.empty(self.csr.n_analyses)
        workers = self.workers(
            len(bands), "SE measurement", self.exception_bytes()
        )
        measured = ordered_map(_measure_band, bands, workers, shared=(self, codec, coefficients))
        for band in measured:
            cost.add(band)
        return cost.measurements(coefficients)


def _round_trip_codec(encoding: StoreEncoding, baseline: np.ndarray) -> AssociationCodec:
    """What the frequencies are stored through; the SEs are what is being fitted."""
    return AssociationCodec(
        encoding.with_se(SeEncoding("float16")),
        eaf_baseline=baseline if encoding.eaf.is_residual else None,
    )


def _eaf_band(bands: _Bands, band: tuple[int, int]) -> tuple[int, dict[float, int]]:
    variants, eaf = bands.csr.held(bands.offsets, *band, "variant_index", "eaf")
    return eaf_exception_counts(variants, eaf, bands.baseline)


class _Decoded(NamedTuple):
    """A band's SEs, each one's Analysis, and the frequency a reader decodes beside it."""

    se: np.ndarray
    eaf: np.ndarray
    analysis_index: np.ndarray


def _decoded(bands: _Bands, codec: AssociationCodec, lo: int, hi: int) -> _Decoded:
    variants, se, eaf = bands.csr.held(bands.offsets, lo, hi, "variant_index", "se", "eaf")
    analyses = bands.csr.analyses_of(bands.offsets, lo, hi)
    at = Placement.sequence(lo, variants, analyses, bands.csr.n_analyses)
    back = codec.round_trip_eaf(eaf, at, where="the Ragged build's SE fit")
    return _Decoded(se, back, analyses)


class _RunSums(NamedTuple):
    sums: np.ndarray
    #: Whether every SE of the run has a frequency beside it.
    complete: bool


def _fit_run(shared: tuple[_Bands, AssociationCodec], run: tuple[int, int]) -> _RunSums:
    """The least-squares sums of Analyses ``[first, last)``, whole."""
    bands, codec = shared
    first, last = run
    cells = _decoded(bands, codec, int(bands.offsets[first]), int(bands.offsets[last]))
    found = fit_sums((cells.se, cells.eaf, cells.analysis_index - first, None), last - first)
    return _RunSums(
        np.stack([found.counts.astype(np.float64), found.sx, found.sy, found.sxx, found.sxy]),
        not found.without_eaf.any(),
    )


class _BandCost(NamedTuple):
    """One band's `float16` bytes, and each candidate's code bytes and exceptions. A
    candidate one of its whole Analyses rules out has that Analysis's share in
    ``ruled_out`` instead: its exceptions can be every cell, and nothing asks for them."""

    float_bytes: int
    first: int
    finite: np.ndarray
    code_bytes: dict[float, int]
    exceptions: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]
    ruled_out: dict[float, float]


def _measure_band(
    shared: tuple[_Bands, AssociationCodec, np.ndarray], band: tuple[int, int]
) -> _BandCost:
    bands, codec, coefficients = shared
    lo, hi = band
    cells = _decoded(bands, codec, lo, hi)
    first = int(cells.analysis_index[0])
    finite = np.bincount(cells.analysis_index[np.isfinite(cells.se)] - first)
    whole = bands.whole_analyses(lo, hi, first, len(finite)) & (finite > 0)
    code_bytes, exceptions, ruled_out = {}, {}, {}
    for candidate in SE_RANGE_CANDIDATES:
        codes, exceptional = se_residual_codes(
            cells.se, cells.eaf, cells.analysis_index, coefficients, candidate / 127.0
        )
        at = np.flatnonzero(exceptional)
        counts = np.bincount(cells.analysis_index[at] - first, minlength=len(finite))
        worst = float(np.max(counts[whole] / finite[whole], initial=0.0))
        if worst > SE_EXCEPTION_BUDGET:
            ruled_out[candidate] = worst
            continue
        code_bytes[candidate] = _plane_bytes(codes)
        exceptions[candidate] = (at + lo, cells.se[at], cells.analysis_index[at])
    return _BandCost(
        _plane_bytes(StoreCodec(codec.plan).float16_se(cells.se)), first, finite, code_bytes,
        exceptions, ruled_out,
    )


def _plane_bytes(values: np.ndarray) -> int:
    """A band of an association plane's bytes, in the chunks it is stored in."""
    compressor, chunk = store_arrays.compressor(), ASSOCIATION_SEQUENCE_CHUNK
    return sum(
        packed_chunk_bytes(compressor, values[lo : lo + chunk], (chunk,), 0)
        for lo in range(0, len(values), chunk)
    )


@dataclass
class _SeCost:
    """The bands' costs, added in flat order: an exception table's bytes depend on it."""

    float_bytes: int
    finite: np.ndarray
    code_bytes: dict[float, int]
    tables: dict[float, SideTableCost]
    ruled_out: dict[float, float]

    @classmethod
    def empty(cls, n_analyses: int) -> _SeCost:
        compressor = store_arrays.compressor()
        return cls(
            0, np.zeros(n_analyses, dtype=np.int64), dict.fromkeys(SE_RANGE_CANDIDATES, 0),
            {c: SideTableCost(compressor, n_analyses) for c in SE_RANGE_CANDIDATES}, {},
        )

    def add(self, band: _BandCost) -> None:
        self.float_bytes += band.float_bytes
        self.finite[band.first : band.first + len(band.finite)] += band.finite
        for candidate, share in band.ruled_out.items():
            self.ruled_out[candidate] = max(share, self.ruled_out.get(candidate, 0.0))
            self.tables.pop(candidate, None)
        for candidate, table in self.tables.items():
            self.code_bytes[candidate] += band.code_bytes[candidate]
            table.add(*band.exceptions[candidate])

    def measurements(self, coefficients: np.ndarray) -> SeMeasurements:
        """`fit_se`'s measurements: an Analysis's worst share of exceptions decides, never
        a pooled one (issue #118). A candidate ruled out has a share over the budget, and
        no bytes: it was not measured further."""
        model_bytes = packed_coefficients(store_arrays.compressor(), coefficients)
        carrying = self.finite > 0
        fractions, sizes = dict(self.ruled_out), {}
        for candidate, table in self.tables.items():
            counts, table_bytes = table.finish()
            fractions[candidate] = float(
                np.max(counts[carrying] / self.finite[carrying], initial=0.0)
            )
            sizes[candidate] = self.code_bytes[candidate] + model_bytes + table_bytes
        return SeMeasurements(
            eligible=True,
            exception_fraction=fractions,
            worst_relative_error={
                c: float(np.expm1(c / 127.0 / 2.0)) for c in SE_RANGE_CANDIDATES
            },
            compressed_bytes=sizes,
            float16_compressed_bytes=self.float_bytes,
        )

