"""Validation at one worker and at several, on clean and corrupted releases (#315).

The helpers of `test_validation_workers`: the releases' corruptions, the cases each
is run as, and a recorder of which band each forked worker read and when.

Every case's release is narrowed until its grid spans more bands than two a worker,
and says so before anything is asserted about it: a grid read in one or two bands
would pass at any worker count whatever the reduction did. Corruptions sit in bands
the parent does not read, so a worker meets them.
"""

from __future__ import annotations

import functools
import multiprocessing
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from shutil import copytree
from typing import Any

import numpy as np
import pytest
import zarr
from eaf_tables import EXCEPTION_EVERY, rewrite_primary_table
from pool_budget import pin_fork_floor
from validation_bands import band_rows

from opengwasdb.store import open_store
from opengwasdb.store_reader.encoding.codec import EAF_EXCEPTION_INDEX, EAF_EXCEPTION_VALUE
from opengwasdb.store_reader.encoding.plan import EAF_EXCEPTION
from opengwasdb.validation import run, scans, validate_store
from opengwasdb.validation.rule import Kind, ValidationOptions
from opengwasdb.validation.validate import release_targets

#: The pool every equality is taken at: the parent's band, then two or more a worker.
WORKERS = 3
#: The fewest bands a fixture's grid may span.
MIN_BANDS = 2 * WORKERS + 1


def _grid_path(store: Path) -> Path:
    """Where the release's Dense planes are: a Hybrid's Dense Component's."""
    nested = store / "dense" / "data.zarr"
    return nested if nested.exists() else store / "data.zarr"


def _grid(store: Path) -> zarr.Group:
    return zarr.open_group(str(_grid_path(store)), mode="r+")


def _narrow(monkeypatch: pytest.MonkeyPatch, store: Path, rows: int) -> None:
    """Bands of `rows` rows of the release's grid."""
    width = int(_grid(store)["z"].shape[1])
    band_rows(monkeypatch, rows, width)


def _bands(store: Path, kind: Kind = Kind.GRID) -> list[int]:
    """How many bands each Dense grid of the release is read in; with ``kind``
    `Kind.CSR`, how many windows each association sequence is."""
    targets = release_targets(open_store(store), ValidationOptions())
    try:
        return [scans._association_blocks(t) for t in targets if t.kind is kind]
    finally:
        for target in targets:
            target.close()


def _report(store: Path, n_workers: int) -> list[tuple[str, str, str, str, tuple[str, ...]]]:
    findings = validate_store(store, n_workers=n_workers).findings
    return [(f.rule, f.severity.value, f.target, f.message, f.reasons) for f in findings]


def _failed(report: list[tuple[str, str, str, str, tuple[str, ...]]]) -> set[str]:
    return {rule for rule, severity, *_rest in report if severity == "error"}


# ── Corruptions, each in a band the parent does not read ─────────────────────


def _table(store: Path) -> tuple[np.ndarray, np.ndarray]:
    root = _grid(store)
    return (
        np.asarray(root[EAF_EXCEPTION_INDEX][:], dtype=np.int64),
        np.asarray(root[EAF_EXCEPTION_VALUE][:], dtype=np.float32),
    )


def table_entry_dropped(position: int) -> Callable[[Path], None]:
    """The primary table loses the entry for one exception cell."""

    def corrupt(store: Path) -> None:
        positions, values = _table(store)
        keep = positions != position
        assert not keep.all(), f"the table must describe position {position}"
        rewrite_primary_table(store, positions[keep], values[keep])

    return corrupt


def eaf_cells_undecodable(*cells: tuple[int, int]) -> Callable[[Path], None]:
    """Each cell's frequency coded as an exception the table holds no entry for, so its
    band's EAF -- and the SE decoded against it -- cannot be decoded, in words naming
    that band's cell."""

    def corrupt(store: Path) -> None:
        eaf = _grid(store)["eaf"]
        codes = np.asarray(eaf[:])
        width = codes.shape[1]
        positions, values = _table(store)
        for row, analysis in cells:
            codes[row, analysis] = EAF_EXCEPTION
        eaf[:] = codes
        keep = ~np.isin(positions, [row * width + analysis for row, analysis in cells])
        rewrite_primary_table(store, positions[keep], values[keep])

    return corrupt


@dataclass(frozen=True)
class Case:
    """A seed, what is done to a copy of it, its band rows, and the rules it must fail."""

    seed: str
    corrupt: Callable[[Path], None]
    rows: int
    fails: frozenset[str] = frozenset()
    table_page: int | None = None
    #: A band whose worker is held until another band has been read, so the two
    #: finish out of band order.
    slow: tuple[int, int] | None = None
    #: A sequence's case: its windows' cells, where ``rows`` is a grid's (#599 round 10).
    cells: int | None = None
    #: Rows of each window of its variant-centric index, when the index is read in more
    #: than one (#599 round 11).
    index_rows: int | None = None

    @property
    def kind(self) -> Kind:
        return Kind.GRID if self.cells is None else Kind.CSR


#: The rich seed keeps 20 rows for tests that pin an exception in its second band; the
#: small seed needs only seven or eight bands to fill the two-result window.
RICH, SMALL = 20, 570
#: A band whose EAF, so its SE, cannot be decoded: the plane and its table disagree,
#: and the subset's table is no longer the release's remapped.
_UNDECODABLE = frozenset(
    {"associations.decodable", "side_tables.eaf_exceptions", "subsets.indexed"}
)
#: An exception cell of the small seed in a worker's band: every twentieth variant's,
#: in its second Analysis.
_SMALL_EXCEPTION = 3_000 * 2 + 1
assert 3_000 % EXCEPTION_EVERY == 0

def sequence_cell_repeated(cell: int) -> Callable[[Path], None]:
    """Cell ``cell`` of the sequence given the variant of the cell before it, both in one
    Analysis: a break in `variant_index` order (`csr.segment_order`)."""

    def corrupt(store: Path) -> None:
        variant = zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r+")["variant_index"]
        codes = np.asarray(variant[:])
        assert codes[cell] > codes[cell - 1], "in order before the corruption"
        codes[cell] = codes[cell - 1]
        variant[:] = codes

    return corrupt


def index_rows_swapped(row: int) -> Callable[[Path], None]:
    """Index rows ``row - 1`` and ``row``, one variant's two Analyses, given each other's
    Analysis: the variant's run falls from Analysis 1 to 0 (`by_variant.order`)."""

    def corrupt(store: Path) -> None:
        index = zarr.open_group(str(store / "data.zarr" / "ragged" / "by_variant"), mode="r+")
        bounds = np.asarray(index["offsets"][:])
        variant = np.searchsorted(bounds, [row - 1, row], side="right") - 1
        analysis = np.asarray(index["analysis_index"][:])
        assert variant[0] == variant[1] and analysis[row - 1] < analysis[row], "one run, in order"
        analysis[[row - 1, row]] = analysis[[row, row - 1]]
        index["analysis_index"][:] = analysis

    return corrupt


#: The residual Ragged release's windows: 100 of its 1,208 cells, so a break at cell 300,
#: inside its first Analysis (cells 0 to 603), is the first cell of a window a worker reads
#: and only the cell before it, the driver's, shows it.
WINDOW, _EDGE = 100, 300
_INDEX_WINDOW, _INDEX_EDGE = 101, 303

CASES: dict[str, Case] = {
    "residual-ragged-break-at-a-window-edge": Case(
        "residual_ragged", sequence_cell_repeated(_EDGE), 0,
        frozenset({"csr.segment_order", "by_variant.counts"}),
        cells=WINDOW,
    ),
    # Its index in windows of 101 rows, a variant's run of two straddling the edge at row
    # 303: only the last row of one window against the first of the next shows the break.
    "residual-ragged-index-break-at-a-window-edge": Case(
        "residual_ragged", index_rows_swapped(_INDEX_EDGE), 0,
        frozenset({"by_variant.order"}),
        cells=WINDOW, index_rows=_INDEX_WINDOW,
    ),
    "small-entry-dropped": Case(
        "small_seed", table_entry_dropped(_SMALL_EXCEPTION), SMALL, _UNDECODABLE,
        table_page=64,
    ),
    # Two bands whose SE cannot be decoded, each for its own cell; the earlier one
    # finishes last. Added in the order the workers finished, the report would name
    # the later band's cell.
    "rich-two-undecodable-bands": Case(
        "rich_seed", eaf_cells_undecodable((20, 1), (110, 2)), RICH, _UNDECODABLE,
        slow=(1, 5),
    ),
}


class _Finished:
    """Which band each worker read, in the order they finished, across the fork pool.

    It records one pass: the driver's read of the first band starts it again.
    """

    def __init__(self, n_bands: int) -> None:
        context = multiprocessing.get_context("fork")
        self.count = context.Value("i", 0)
        self.order = context.Array("i", n_bands)
        self.pids = context.Array("i", n_bands)
        self.events = [context.Event() for _ in range(n_bands)]

    def start(self) -> None:
        """Forget the last pass: its order, who read what, and which bands were read."""
        with self.count.get_lock():
            self.count.value = 0
        for band, event in enumerate(self.events):
            self.pids[band] = 0
            event.clear()

    def finished(self, band: int) -> None:
        with self.count.get_lock():
            self.order[self.count.value] = band
            self.count.value += 1
        self.pids[band] = os.getpid()
        self.events[band].set()

    def wait_for(self, band: int) -> None:
        assert self.events[band].wait(timeout=60), f"band {band} was never read"


def _reads_bands(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    finished: _Finished,
    *,
    slow: int | None = None,
    after: int = 0,
    unreadable: frozenset[int] = frozenset(),
) -> None:
    """Every band records who finished it, and when: once its folds and riders have
    measured it, so its outcome is ready to go back. Band `slow`, in a worker, is
    read only once band `after` has finished, and each band in `unreadable` fails
    to read with its own words, finishing there."""
    read = scans.GridSplit.read
    read = getattr(read, "__wrapped__", read)
    measure = getattr(run._measured, "__wrapped__", run._measured)
    driver = os.getpid()

    @functools.wraps(read)
    def recorded(self: scans.GridSplit, unit: scans.GridBand) -> scans.Block:
        band = unit.r0 // rows
        if band == 0:  # the driver's first read: a pass begins
            finished.start()
        if band == slow and os.getpid() != driver:
            finished.wait_for(after)
        if band in unreadable:
            finished.finished(band)
            raise OSError(f"band {band}'s chunks cannot be read")
        return read(self, unit)

    @functools.wraps(measure)
    def measured(*args: object) -> object:
        outcome = measure(*args)
        block = args[-1]
        if isinstance(block, scans.Block) and block.analysis is None:  # a Dense band
            finished.finished(block.offset // block.n_analyses // rows)
        return outcome

    monkeypatch.setattr(scans.GridSplit, "read", recorded)
    monkeypatch.setattr(run, "_measured", measured)


def worker_floor_pinned() -> object:
    """An autouse fixture holding a worker's floor at a fixture's size, so the host's
    memory never stands between a test and the workers it counts on (`pool_budget`)."""

    @pytest.fixture(autouse=True)
    def _fixture_sized_workers(monkeypatch: pytest.MonkeyPatch) -> None:
        pin_fork_floor(monkeypatch)

    return _fixture_sized_workers


def cases_of(*seeds: str) -> object:
    """A `case` fixture over the cases built on `seeds`: a copy of the case's seed,
    corrupted, and narrowed into its bands."""

    @pytest.fixture(params=sorted(name for name, case in CASES.items() if case.seed in seeds))
    def case(
        request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[Path, Case]:
        chosen = CASES[request.param]
        store = copytree(request.getfixturevalue(chosen.seed), tmp_path / "store.opengwasdb")
        chosen.corrupt(store)
        if chosen.cells is None:
            _narrow(monkeypatch, store, chosen.rows)
        else:
            _windows(monkeypatch, chosen.cells, tmp_path / "windows", chosen.index_rows)
        if chosen.table_page is not None:
            monkeypatch.setattr(scans, "SPAN_PAGE", chosen.table_page)
        if chosen.slow is not None:
            slow, after = chosen.slow
            finished = _Finished(max(_bands(store)))
            _reads_bands(monkeypatch, chosen.rows, finished, slow=slow, after=after)
        return store, chosen

    return case


def _windows(
    monkeypatch: pytest.MonkeyPatch, cells: int, readers: Path, index_rows: int | None = None
) -> None:
    """Windows of ``cells`` cells of each sequence, and of ``index_rows`` rows of its index
    where given; each read of one is written to ``readers``, one line a read naming the
    process and the window, the index's to ``readers`` beside it, suffixed ``-index``."""
    from opengwasdb.validation.rules import by_variant

    monkeypatch.setattr(scans, "window_cells", lambda _chunk, _working=None: cells)
    if index_rows is not None:
        monkeypatch.setattr(by_variant, "_WINDOW", index_rows)
    for split, written in ((scans.SequenceSplit, readers),
                           (by_variant.IndexSplit, readers.with_name(f"{readers.name}-index"))):
        monkeypatch.setattr(split, "read", _recording(split.read, written))


def _recording(read: Callable[[Any, Any], Any], written: Path) -> Callable[[Any, Any], Any]:
    def recorded(split: Any, unit: Any) -> Any:
        line = f"{os.getpid()}\t{split.describe(unit)}\n".encode()
        out = os.open(written, os.O_WRONLY | os.O_APPEND | os.O_CREAT)  # one line, whole
        try:
            os.write(out, line)
        finally:
            os.close(out)
        return read(split, unit)

    return recorded


def _reads(written: Path) -> list[tuple[int, str]]:
    """What `_recording` wrote: each read's process and window, in the order written."""
    lines = written.read_text().splitlines() if written.exists() else []
    return [(int(pid), window) for pid, window in (line.split("\t", 1) for line in lines)]


def _assert_each_window_read_once(serial: list[tuple[int, str]],
                                  spread: list[tuple[int, str]], what: str) -> None:
    """No window read twice, by any two processes, and every window one process read
    read again on the workers; those after the first by a worker."""
    twice = sorted(w for w, k in Counter(window for _, window in spread).items() if k > 1)
    assert not twice, f"{what}: read more than once: {twice}"
    assert {w for _, w in serial} <= {w for _, w in spread}, (what, serial, spread)
    assert {pid for pid, _ in spread} - {os.getpid()}, f"workers must read the {what}"


def assert_the_same_report(store: Path, chosen: Case) -> None:
    """The case's release spans its bands, fails what it must, and reports the same at
    one worker and at `WORKERS`; a sequence's windows past the first are read by
    workers."""
    bands = _bands(store, chosen.kind)
    assert bands and min(bands) >= MIN_BANDS, f"each must span {MIN_BANDS} blocks: {bands}"

    readers = store.parent / "windows"
    indexed = readers.with_name("windows-index")
    readers.unlink(missing_ok=True)
    indexed.unlink(missing_ok=True)
    serial = _report(store, 1)
    alone = {path: _reads(path) for path in (readers, indexed)}
    readers.unlink(missing_ok=True)
    indexed.unlink(missing_ok=True)
    spread = _report(store, WORKERS)

    assert _failed(spread) == chosen.fails, spread
    assert spread == serial
    if chosen.kind is Kind.CSR:
        _assert_each_window_read_once(alone[readers], _reads(readers), "sequence's windows")
    if chosen.index_rows is not None:
        assert len(alone[indexed]) >= MIN_BANDS, alone[indexed]
        _assert_each_window_read_once(alone[indexed], _reads(indexed), "index's windows")
