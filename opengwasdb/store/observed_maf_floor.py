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

This module owns the floor and the gate; the shared kernel (`completion.block`) calls them.
The floor is derived here alone, from the frequencies a release stores (`FloorReader`, by
`grid_floors` for a Dense grid and `sequence_floors` for an association sequence), and
recorded where a 0.4.0 build writes `analyses.tsv` (`observed_maf_floor`, #568), so a
completion reads it (`recorded_floors`) rather than passing over every frequency first. A
source built before #568 records none, and its completion derives the floors here as #565
did. `validate` holds a recorded floor to the stored frequencies (`analyses.observed_maf_floor`).
It lives in the Store Release envelope's layer, below the builders that record it. A 0.3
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

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.admission.rules import minor_allele_frequencies, usable_frequencies
from opengwasdb.encoding.banding import BYTES_PER_CELL
from opengwasdb.model.analyses import OBSERVED_MAF_FLOOR, Analysis, read_analysis_records
from opengwasdb.store.banded_pass import OpensOnce, banded_pass, grid_bands
from opengwasdb.store.largest_sample_size import band_largest, grid_sizes
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.associations import Cells, CsrReader, DenseGridReader
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, StoreEncoding
from opengwasdb.store_reader.enums import PrimaryStorageLayout
from opengwasdb.store_reader.guard import ReleaseIdentity

__all__ = [
    "FLOORS_KEY",
    "FloorReader",
    "GridObservations",
    "ObservedMafFloorMissing",
    "ObservedMafFloors",
    "below_floor",
    "below_floor_note",
    "below_floor_total",
    "floor_text",
    "floor_value",
    "grid_floors",
    "grid_observations",
    "panel_maf",
    "recorded_floors",
    "release_floors",
    "sequence_floors",
    "with_floor_columns",
    "with_release_floors",
    "with_sequence_floors",
]

#: The `build_params.json` key binding a 0.4.0 checkpoint to its Analyses' floors.
FLOORS_KEY = "analysis_observed_maf_floors"


class ObservedMafFloorMissing(ValueError):
    """An Analysis that has fills to fit has no usable observed frequency to floor them by."""


def panel_maf(panel_eaf: np.ndarray) -> np.ndarray:
    """Each panel frequency's MAF, in float64, of the ``float32`` the release stores it in
    (`completion.reference_eaf`); NaN where the panel gives none."""
    stored = np.asarray(panel_eaf, dtype=np.float32).astype(np.float64)
    return minor_allele_frequencies(stored)


def below_floor(panel_eaf: np.ndarray, floor: float | np.ndarray) -> np.ndarray:
    """Which targets are rarer in the panel than ``floor``: panel MAF strictly below it.
    A target the panel gives no frequency is not below it (the kernel drops it, as it
    drops every target whose beta cannot be computed; `validate` fails an imputed cell that
    stores none, `completion.imputed_eaf`). ``floor`` may be one per target, as `validate`
    judges a band of several Analyses' cells; a NaN floor judges nothing below it."""
    with np.errstate(invalid="ignore"):
        below: np.ndarray = panel_maf(panel_eaf) < floor
    return below


def floor_text(floor: float | None) -> str:
    """A floor as `analyses.tsv` and a checkpoint record it: the shortest text that reads
    back as the same float64, blank where there is none."""
    return "" if floor is None else repr(float(floor))


def floor_value(text: str) -> float | None:
    """A floor `floor_text` wrote, read back as the same float64: NaN for a blank, None for
    anything that is no minor allele frequency (not a number in [0, 0.5])."""
    if not text:
        return float("nan")
    try:
        floor = float(text)
    except ValueError:
        return None
    return floor if 0.0 <= floor <= 0.5 else None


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
        floors = dict(other.floors)
        for analysis, floor in self.floors.items():
            floors[analysis] = min(floor, floors.get(analysis, floor))
        names = {**other.without, **self.without}
        without = {a: name for a, name in names.items() if a not in floors}
        return ObservedMafFloors(floors, without, self.ids or other.ids)

    def texts(self) -> list[tuple[str, str]]:
        """Each Analysis's id and floor as text (`floor_text`), in ``analysis_index`` order:
        what a checkpoint binds (`FLOORS_KEY`, `checkpoint.analysis_record`)."""
        return [(name, floor_text(self.get(i))) for i, name in enumerate(self.ids)]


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

    def add_observed(self, analysis: np.ndarray, z: np.ndarray, eaf: np.ndarray) -> None:
        """A run of a sequence's cells as a reader decodes them: each one's
        ``analysis_index``, Z and EAF. A cell's frequency counts where it has a Z, so a
        missing cell (`Status.MISSING`) floors nothing, whatever frequency it carries:
        `sequence_floors`'s rule, and a Hybrid completion's, which takes its Overflow's
        floors in its one decode (#593)."""
        self.add_cells(analysis, np.where(np.isnan(z), np.nan, eaf))

    def add_lowest(self, lowest: np.ndarray) -> None:
        """Each Analysis's smallest MAF from another reading (`lowest`, ``inf`` for none):
        how a pass's parent takes its workers' bands."""
        np.minimum(self._floor, np.asarray(lowest, dtype=np.float64), out=self._floor)

    def lowest(self) -> np.ndarray:
        """Each Analysis's smallest MAF so far, ``inf`` where it has none: what `validate`
        adds up a block at a time (`analyses.observed_maf_floor`)."""
        return self._floor.copy()

    def floors(self) -> ObservedMafFloors:
        finite = np.isfinite(self._floor)
        return ObservedMafFloors(
            {int(i): float(self._floor[i]) for i in np.flatnonzero(finite)},
            {int(i): self.ids[i] for i in np.flatnonzero(~finite)},
            self.ids,
        )


def grid_floors(
    store: OpenGWASDBStore, ids: Sequence[str], n_workers: int = 1
) -> ObservedMafFloors:
    """Each Analysis's observed MAF floor over a Dense grid's observed cells (a Dense
    release's, or a Hybrid's Dense Component's), read a band of rows at a time through the
    Association Reader: the smallest MAF of its cells with a usable frequency and a Z, none
    for one with no such cell. ``ids`` are the Analyses' ids in ``analysis_index`` order.
    One banded pass across ``n_workers`` (`grid_observations`)."""
    found = grid_observations(store, ids, floors=True, largest=False, n_workers=n_workers).floors
    assert found is not None
    return found


@dataclass(frozen=True)
class GridObservations:
    """What one pass over a Dense grid reads of each Analysis's observations: its observed
    MAF floors (None where the pass was not asked for them: a release recording its own,
    #568) and, by `analysis_index`, the largest N each `variant_level` column stores (#587)."""

    floors: ObservedMafFloors | None
    largest: dict[int, float]


def grid_observations(
    store: OpenGWASDBStore, ids: Sequence[str], *, floors: bool, largest: bool = True,
    n_workers: int = 1,
) -> GridObservations:
    """A Dense grid's observed MAF floors (where ``floors``: the frequencies, by `FloorReader`'s
    rule, of every cell with a Z) and its `n` columns' largest N (`largest_sample_size`), in
    one banded pass across ``n_workers`` forked workers (`store.banded_pass`, #599): each band
    reads the planes it needs once, `z`, `se` and `eaf` through the Association Reader where
    floors are derived, and `n` as codes, and hands them to both consumers; the parent takes
    the lowest and the largest of the bands' (both exact, whatever the bands' order). A
    completion reads both before any block runs, and binds them in its checkpoint, so a
    resume reads neither again (`completion.checkpoint`). Without ``largest`` (a build
    recording its floors alone) the `n` grid is not read, and ``largest`` is empty."""
    work = _GridBand(str(store.path), floors, largest)
    reader, n_grid, columns = work.opened(work.open)
    n_rows, width = reader.n_variants, reader.n_analyses
    bands = grid_bands(n_rows, width, inner_chunk_of(store.arrays(mode="r")["z"])[0])
    height = max((r1 - r0 for r0, r1 in bands), default=0)
    lowest = np.full(width, np.inf)
    maxima = np.zeros(len(columns), dtype=np.int64)
    for band_lowest, band_large in banded_pass(
        work, bands, n_workers, what="the observed MAF floors and largest N",
        band_bytes=(BYTES_PER_CELL * width if floors else 0) * height
        + 16 * height * len(columns),
        result_bytes=8 * (width + len(columns)),
    ):
        if band_lowest is not None:
            np.minimum(lowest, band_lowest, out=lowest)
        if band_large is not None:
            np.maximum(maxima, band_large, out=maxima)
    found = None
    if floors:
        reading = FloorReader(ids)
        reading.add_lowest(lowest)
        found = reading.floors()
    return GridObservations(found, grid_sizes(columns, maxima) if n_grid is not None else {})


@dataclass(frozen=True)
class _GridBand(OpensOnce):
    """One band of `grid_observations`, in whichever process runs it."""

    path: str
    floors: bool
    #: Whether the band reads the `n` grid for its columns' largest N.
    largest: bool = True

    def open(self) -> tuple[DenseGridReader, Any, list[int]]:
        store = open_store(self.path)
        group = store.arrays(mode="r")
        reader = DenseGridReader.open(
            group, store.manifest.encoding, source=f"the observed MAF floors of {self.path}"
        )
        declared = store.manifest.encoding.n_grid
        if declared is None or not self.largest:
            return reader, None, []
        grid = group[N_GRID_ARRAY]
        columns = [int(c) for c in declared.analysis_index]
        if tuple(grid.shape)[1:] != (len(columns),):
            raise ValueError(
                f"{self.path}: data.zarr/n has shape {tuple(grid.shape)}, not one column per "
                f"Analysis encoding.n_grid names ({len(columns)})"
            )
        return reader, grid, columns

    def band(self, r0: int, r1: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Rows ``[r0, r1)``: each Analysis's smallest usable MAF among its cells with a Z
        (``inf`` for none; None where floors are not derived) and each `n` column's largest
        N (None for a grid that keeps none)."""
        reader, grid, columns = self.opened(self.open)
        lowest = None
        if self.floors:
            n = reader.n_analyses
            cells = reader.inspect(
                Cells.variants(np.arange(r0, r1, dtype=np.int64)), expect_spaces=reader.spaces,
            ).associations(f"the observed MAF floors of {self.path}")
            reading = FloorReader(["" for _ in range(n)])
            if cells.eaf is not None:  # a grid storing no frequency floors nothing
                eaf = cells.eaf.reshape(-1, n).astype(np.float64)
                eaf[np.isnan(cells.z.reshape(-1, n))] = np.nan
                reading.add_grid(eaf)
            lowest = reading.lowest()
        largest = None if grid is None else band_largest(
            np.asarray(grid[r0:r1]), f"{self.path}: data.zarr/n, rows {r0}-", columns
        )
        return lowest, largest


#: A sequence's floor window: the reader's scan window (None), or this many cells.
_SEQUENCE_WINDOW: int | None = None
#: The windows a band of `sequence_floors` reads, in one worker.
_SEQUENCE_BAND_WINDOWS = 8
#: What a worker holds a cell of its window: the reader's decode of Z, SE, EAF, N, the
#: variant and the Analysis.
_SEQUENCE_CELL_BYTES = 64


def sequence_floors(
    open_reader: Callable[[], CsrReader], ids: Sequence[str], n_workers: int = 1
) -> ObservedMafFloors:
    """Each Analysis's observed MAF floor over a sequence's observed rows (a Ragged
    release's, or a Hybrid's Overflow), read a window at a time: the smallest MAF of its rows
    with a usable frequency and a Z, none for one with no such row. ``ids`` are the
    Analyses' ids in ``analysis_index`` order. Bands of whole windows run across
    ``n_workers`` forked workers (`banded_pass`, #599 review round 2), each opening its own
    reader (``open_reader``); the parent takes the lowest of the bands', which is the serial
    read's whatever the split."""
    reader = open_reader()
    floors = FloorReader(ids)
    offsets = np.asarray(reader.structure.offsets, dtype=np.int64)
    total = int(offsets[-1])
    window = int(_SEQUENCE_WINDOW or reader.structure.scan_window)
    step = window * _SEQUENCE_BAND_WINDOWS
    work = _SequenceFloorBand(open_reader, offsets, window, len(ids))
    object.__setattr__(work, "_opened", (os.getpid(), reader))  # a band run here reads it
    for lowest in banded_pass(
        work, [(lo, min(lo + step, total)) for lo in range(0, total, step)], n_workers,
        what="the observed MAF floors of a sequence",
        band_bytes=_SEQUENCE_CELL_BYTES * window, result_bytes=8 * len(ids),
    ):
        floors.add_lowest(lowest)
    return floors.floors()


class _SequenceFloorBand(OpensOnce):
    """A band of `sequence_floors`: each Analysis's smallest MAF in cells ``[lo, hi)``."""

    def __init__(self, open_reader: Callable[[], CsrReader], offsets: np.ndarray,
                 window: int, n_analyses: int) -> None:
        self.open_reader, self.offsets = open_reader, offsets
        self.window, self.n_analyses = window, n_analyses

    def band(self, lo: int, hi: int) -> np.ndarray:
        reader = self.opened(self.open_reader)
        floors = FloorReader(["" for _ in range(self.n_analyses)])
        for start in range(lo, hi, self.window):
            cells = Cells.positions(np.arange(start, min(start + self.window, hi),
                                              dtype=np.int64))
            assert cells.pos is not None
            found = _window_frequencies(reader, start, min(start + self.window, hi))
            if found is None:  # a sequence storing no frequency floors nothing
                break
            analysis = np.searchsorted(self.offsets, cells.pos, side="right") - 1
            floors.add_observed(analysis, *found)
        return floors.lowest()


def _window_frequencies(
    reader: CsrReader, start: int, stop: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """The Z and EAF of the sequence's cells ``[start, stop)``, as the reader decodes a run
    of them (`CsrReader.read` of a run of positions reads these slices), and no other
    plane: a floor reads neither an SE nor an N (#599 review round 3). None for a sequence
    storing no frequency."""
    structure = reader.structure
    if not structure.can_report_frequencies:
        return None
    return (structure.z_slice(start, stop),
            structure.eaf_slice_read(start, stop, want_imputed=True).values)


def release_floors(
    path: str | Path, ids: Sequence[str] | None = None, n_workers: int = 1
) -> ObservedMafFloors:
    """Each Analysis's observed MAF floor over every association the release at ``path``
    stores, in any layout: a Hybrid's the lower of its Dense Component's and its Overflow's,
    as an Analysis's floor is of all it observes. ``ids`` default to its `analyses.tsv`'s; a
    build passes them before it has written one. Each pass runs across ``n_workers``."""
    store = open_store(path)
    if ids is None:
        ids = [a.analysis_id for a in read_analysis_records(store.analyses_path)]
    layout = store.manifest.primary_layout
    if layout is PrimaryStorageLayout.DENSE:
        return grid_floors(store, ids, n_workers)
    source = f"the observed MAF floors of {store.path}"
    if layout is PrimaryStorageLayout.RAGGED:
        return sequence_floors(partial(CsrReader.open, store.path, source=source), ids, n_workers)
    overflow = sequence_floors(
        partial(CsrReader.open, store.path, source=source, requires_mask=False), ids, n_workers
    )
    return grid_floors(store.dense_component(), ids, n_workers).lower(overflow)


def recorded_floors(analyses: Sequence[Analysis]) -> ObservedMafFloors | None:
    """The floors a release's `analyses.tsv` records (#568), by ``analysis_index``; None
    where it records none, a release built before #568, whose floors are derived instead. A
    blank is an Analysis with no usable frequency. A recorded value that is no minor allele
    frequency is refused by name, never read as no floor or derived again in its place."""
    if all(a.observed_maf_floor is None for a in analyses):
        return None
    floors: dict[int, float] = {}
    without: dict[int, str] = {}
    for index, analysis in enumerate(analyses):
        text = analysis.observed_maf_floor or ""
        floor = floor_value(text)
        if floor is None:
            raise ValueError(
                f"Analysis {analysis.analysis_id} records {OBSERVED_MAF_FLOOR}={text!r}, which "
                "is no minor allele frequency: its build records the smallest MAF of its "
                "stored frequencies, or a blank (spec §7a). Validate the release"
            )
        if np.isnan(floor):
            without[index] = analysis.analysis_id
        else:
            floors[index] = floor
    return ObservedMafFloors(floors, without, tuple(a.analysis_id for a in analyses))


def _with_observed_floors(
    analyses: Sequence[Analysis], floors: ObservedMafFloors
) -> list[Analysis]:
    """``analyses`` with each one's `observed_maf_floor` recorded (#568), blank where it has
    none."""
    return [
        replace(analysis, observed_maf_floor=floor_text(floors.get(index)))
        for index, analysis in enumerate(analyses)
    ]


def with_release_floors(
    path: str | Path, analyses: Sequence[Analysis], n_workers: int = 1
) -> list[Analysis]:
    """``analyses`` with the floors a 0.4.0 Dense or Hybrid build records (#568): derived
    from the frequencies the release it is writing at ``path`` stores, once its arrays and
    manifest are written, so the record is of exactly what a completion would read; across
    the build's ``n_workers``."""
    return _with_observed_floors(
        analyses, release_floors(path, [a.analysis_id for a in analyses], n_workers)
    )


def with_sequence_floors(
    path: str | Path, analyses: Sequence[Analysis], encoding: StoreEncoding,
    identity: ReleaseIdentity, n_workers: int = 1,
) -> list[Analysis]:
    """``analyses`` with the floors a 0.4.0 Ragged build records (#568), derived from the
    sequence it has written at ``path``: before its manifest, so read under the build's own
    ``encoding`` and ``identity``, as its top-hit indexes are; across ``n_workers``."""
    reader = partial(
        CsrReader.open, path, encoding, source=f"the observed MAF floors of {path}",
        requires_mask=False, identity=identity,
    )
    return _with_observed_floors(
        analyses, sequence_floors(reader, [a.analysis_id for a in analyses], n_workers)
    )


def with_floor_columns(
    analysis: Analysis, floors: ObservedMafFloors | None, index: int, below: int | None,
    completed: bool,
) -> Analysis:
    """``analysis`` with its `analyses.tsv` record of its observed MAF floor (#565): the
    floor, blank where it was not completed or has none, and ``below``, the targets its
    blocks skipped below it that the release leaves alone, each counted once; neither
    column for a 0.3 completion (``floors`` None), which has no floor. A 0.4.0 completed
    release does not carry its source's `observed_maf_floor` (#568): that is an Observed-Only
    release's record of what it stores, for its completion to read, and a completed release
    is no completion's source. Its `completion_observed_maf_floor` is that floor, the one
    the completion read (or derived, for a source built before #568), where it completed
    the Analysis. A splice codes an added Analysis's frequencies again under SOURCE's plan,
    which may move its stored minimum by the plan's half step, so the column would no
    longer be what the release stores."""
    if floors is None:
        return replace(
            analysis, completion_observed_maf_floor=None, completion_n_below_floor_total=None
        )
    if below is None:
        raise AssertionError("a 0.4.0 completion counts the targets it skipped below a floor")
    return replace(
        analysis,
        observed_maf_floor=None,
        completion_observed_maf_floor=floor_text(floors.get(index) if completed else None),
        completion_n_below_floor_total=str(int(below)),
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
