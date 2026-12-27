"""The streamed reads value rules fold over: a component's associations, a block at a time.

`ASSOCIATIONS` reads a Dense grid as row bands and an association sequence -- a
Ragged release's, or a Hybrid's Overflow -- as windows of consecutive cells. Every
plane is read once per block, as stored codes, and decoded from those codes: SE
from the block's own EAF read, EAF with the panel's frequency on imputed cells.
Every rule that judges values folds over the same blocks, so a component's planes
are read once however many rules there are (issue #254 bounds each block's
decoded size).

SE and Z are decoded on first use, so a plane that cannot be decoded reaches only
the rules that read it (`Unreadable`).

The EAF exception table is streamed once per pass too (`TablePages`): each block
takes its span of the sorted table as it decodes, and every rule that reads the
table -- the plan rule, the side-table rule and the Indexed Variant Subset check --
watches the same pages go by (issue #314).

Every fold measures a `Block`: `GridSplit.read` makes one from a grid band,
`_Sequence.window` from a run of a sequence, and `Block.of` from arrays a test holds.

A Dense grid's pass can be read apart (`GridSplit`, issue #315): the process
driving the pass cuts each band's span of the table from its one read of it, and a
forked worker reads the band's planes from that alone. An association sequence's
pass is read in one process.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import BrokenExecutor
from contextlib import closing
from dataclasses import dataclass, field
from functools import cached_property, partial
from typing import Any, NamedTuple

import numpy as np

from opengwasdb.build.ordered_pool import carried, ordered_map, uncarried
from opengwasdb.encoding.banding import BYTES_PER_CELL, band_limits, band_rows, window_cells
from opengwasdb.encoding.codec import StoreCodec
from opengwasdb.encoding.memory import pool_workers
from opengwasdb.encoding.r2_pred import imputed_from_codes as imputed_from_codes
from opengwasdb.encoding.r2_pred import score_plane_problem as score_plane_problem
from opengwasdb.store.arrays import R2_PRED, SE_COEFFICIENTS, SE_EXACT
from opengwasdb.store_reader.arrays import array_length, inner_chunk_of
from opengwasdb.store_reader.associations import Tally, non_canonical
from opengwasdb.store_reader.associations.record import State, states
from opengwasdb.store_reader.encoding.codec import (
    EAF_BASELINE,
    EAF_REFERENCE,
    EafExceptionTable,
    SeExceptionTable,
    SparseExactTable,
    ZOverflowTable,
    positions_flat,
)
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, EafBaselineError
from opengwasdb.store_reader.encoding.planes import (
    DenseEafPlane,
    DenseSePlane,
    DenseZPlane,
    RaggedEafPlane,
)
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.stored import optional_array
from opengwasdb.validation.rule import (
    Kind,
    PoolFailure,
    Scan,
    Split,
    Target,
    Unreadable,
    WorkerLost,
    failed_words,
)

log = logging.getLogger(__name__)

# Dense validation decodes several raw, float32/float64 and boolean views of a
# cell at once, so its bands come from the shared decoded-byte budget
# (`opengwasdb.encoding.banding`), which the Top-Hit scan reads too.


def per_variant(target: Target, name: str) -> np.ndarray:
    """A per-variant array beside the planes, read once for every rule and band that needs it.

    `eaf_baseline` and `eaf_reference` hold one value per variant (tens of MB on the
    largest Store), so holding one whole costs less than reading it once to check
    it and again, a band at a time, to decode the plane.
    """
    return target.remember(
        name, lambda: np.asarray(target.group[name][:], dtype=np.float32), until=SCAN_NAME
    )


#: The association scan's name: what its folds alone read is held until its pass ends.
SCAN_NAME = "associations"


class Undecodable(Unreadable):
    """A block whose planes the declared plan cannot decode; the message says which."""


#: Entries of a side table one page of a pass's read takes.  A Dense band of
#: OGS-00011's grid marks about 239,000 cells, so one page covers a band and its
#: tail carries into the next; the table itself is 1,136,991,041 entries, 12.7 GiB
#: of `int64` and `float32`.
SPAN_PAGE = 262_144

#: Watches every page of a side table a pass reads: its first entry's ordinal, then
#: the page's positions and values.
TableWatcher = Callable[[int, np.ndarray, np.ndarray], None]


class PageWatcher:
    """A watcher that judges a page wherever it is read: `part` in any process, its
    parts joined in table order where the pass is driven (`join`). A table whose every
    watcher is one is read on the run's workers when no block takes its pages: a riding
    check read alone (#599 round 13). Called, it judges a page in place."""

    def part(self, start: int, positions: np.ndarray, values: np.ndarray) -> Any:
        raise NotImplementedError

    def join(self, part: Any) -> None:
        raise NotImplementedError

    def __call__(self, start: int, positions: np.ndarray, values: np.ndarray) -> None:
        self.join(self.part(start, positions, values))


@dataclass(frozen=True)
class _PageFailed:
    """What a worker could not do with a page, in words: read it, or judge it."""

    words: str


class TablePages:
    """A sorted side table, read once per pass, in order, a page at a time.

    A block's cells are one contiguous range of flat positions and the table is
    sorted by them, so the entries a block's cells can name start where the
    previous block's ended: `take` hands each block its span, reading pages only as
    the blocks reach them, and holds one page at most.  Every rule that reads the
    table watches the same pages go by (`watch`), so however many rules read it the
    table is streamed once per pass -- where the scan's lookup, the side-table rule,
    the plan rule and the Indexed Variant Subset check each streamed it before, one
    of them once per band (issue #314).  `finish` reads what no block reached:
    entries past the last cell, which a watcher of the whole table still sees.

    A table that is not sorted is read the same way: each page is still read once,
    in order, and a watcher still sees every entry, so the plan rule names the
    disorder however the spans fall.
    """

    def __init__(
        self,
        group: Any,
        table_type: type[SparseExactTable],
        reopen: Callable[[], Any] | None = None,
    ) -> None:
        self.table_type = table_type
        self.index_array = group[table_type.index_name]
        self.value_array = group[table_type.value_name]
        #: How a forked worker opens the group for itself; None where none can.
        self._reopen = reopen
        self._pid = os.getpid()
        self.total = array_length(self.index_array)
        #: The table's inner chunk: a page is whole chunks of it (`_next_page`).
        self.chunk = int(inner_chunk_of(self.index_array)[0])
        #: Entries handed to blocks, in order.
        self.taken = 0
        #: Entries read from the table, and the pages they came in.
        self.read = 0
        self.pages = 0
        #: Whether every page has been read, so a watcher has seen the whole table.
        self.complete = False
        self.watchers: list[TableWatcher] = []
        self._page_index = np.empty(0, dtype=np.int64)
        self._page_value = np.empty(0, dtype=np.float32)

    def watch(self, watcher: TableWatcher) -> None:
        """Hand `watcher` every page from the first; one that raises is handed no more."""
        if self.read:
            raise ValueError("a watcher must see a side table from its first page")
        self.watchers.append(watcher)

    def saw_all(self, watcher: TableWatcher) -> bool:
        """Whether `watcher` was handed every page of the table, and is still watching."""
        return self.complete and watcher in self.watchers

    def take(self, until: int) -> tuple[np.ndarray, np.ndarray]:
        """Every entry with a position below `until` that no block has taken yet."""
        index_parts: list[np.ndarray] = []
        value_parts: list[np.ndarray] = []
        while True:
            below = int(np.searchsorted(self._page_index, until, side="left"))
            if below:
                index_parts.append(self._page_index[:below])
                value_parts.append(self._page_value[:below])
                self._page_index = self._page_index[below:]
                self._page_value = self._page_value[below:]
                self.taken += below
            if len(self._page_index) or self.read >= self.total:
                break
            self._page_index, self._page_value = self._next_page()
        return (
            np.concatenate(index_parts) if index_parts else np.empty(0, dtype=np.int64),
            np.concatenate(value_parts) if value_parts else np.empty(0, dtype=np.float32),
        )

    def finish(self, n_workers: int = 1, what: str = "a side table") -> None:
        """Read the pages no block reached, for the watchers of the whole table.

        Where several pages remain and every watcher judges a page where it is read
        (`PageWatcher`), they are read on up to ``n_workers`` forked workers and joined
        in table order: a riding check read alone, which no block hands a page (#599
        round 13: OGS-00011's Dense table, 24 GB, read in the driver in 110 s). A page a
        worker cannot read fails the read as it would here; the pool's own failure
        fails the run (`PoolFailure`)."""
        pages = self._pages_left()
        if (n_workers > 1 and len(pages) > 1 and self._reopen is not None and self.watchers
                and all(isinstance(w, PageWatcher) for w in self.watchers)):
            self._finish_on(pages, n_workers, what)
        while self.read < self.total:
            self._next_page()
        self.complete = True

    def _pages_left(self) -> list[tuple[int, int]]:
        """The pages `_next_page` would read from here, as entry ranges."""
        page = self._page_entries()
        return [(lo, min(lo + page, self.total)) for lo in range(self.read, self.total, page)]

    def _page_entries(self) -> int:
        # Whole inner chunks where a page holds one: a page ending inside a chunk read it
        # again with the next (262,144 over 200,000 read OGS-00011's table ~1.8 times; #599).
        return SPAN_PAGE // self.chunk * self.chunk if SPAN_PAGE >= self.chunk else SPAN_PAGE

    def _finish_on(self, pages: list[tuple[int, int]], n_workers: int, what: str) -> None:
        width = int(self.index_array.dtype.itemsize) + int(self.value_array.dtype.itemsize)
        workers = pool_workers(n_workers, 3 * self._page_entries() * width, what=what,
                               unit="page", units=len(pages), result_bytes=4_096)
        if workers <= 1:
            return
        watchers = list(self.watchers)
        results = ordered_map(_page_parts, pages, workers, shared=self)
        with closing(results):
            for at, (start, stop) in enumerate(pages):
                try:
                    parts = next(results)
                except BrokenExecutor as exc:
                    died = _page_awaited(what, "a forked worker died", at, pages)
                    raise WorkerLost(died) from exc
                except Exception as exc:  # the pool's own failure: a page's comes back as words
                    failed = f"the worker pool failed ({exc!r})"
                    raise PoolFailure(_page_awaited(what, failed, at, pages)) from exc
                if isinstance(parts, _PageFailed):  # the read failed, as it would have here
                    raise ValueError(f"{what}: entries {start:,} to {stop:,}: {parts.words}")
                self.read, self.pages = stop, self.pages + 1
                for watcher, part in zip(watchers, parts, strict=True):
                    self._join(watcher, part)

    def _join(self, watcher: Any, part: Any) -> None:
        if watcher not in self.watchers:
            return
        try:
            if isinstance(part, _PageFailed):
                raise ValueError(part.words)
            watcher.join(part)
        except Exception:  # that rule reads the table for itself instead
            self.watchers.remove(watcher)

    def page(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        """Entries ``[start, stop)``, read through this process's own handle."""
        if os.getpid() != self._pid and self._reopen is not None:
            group = self._reopen()
            self.index_array = group[self.table_type.index_name]
            self.value_array = group[self.table_type.value_name]
            self._pid = os.getpid()
        index = np.asarray(self.index_array[start:stop], dtype=np.int64)
        value = np.asarray(self.value_array[start:stop], dtype=np.float32)
        return index, value

    @property
    def bytes_read(self) -> int:
        """The bytes of positions and values the pass has read: each entry once."""
        width = int(self.index_array.dtype.itemsize) + int(self.value_array.dtype.itemsize)
        return self.read * width

    def _next_page(self) -> tuple[np.ndarray, np.ndarray]:
        start = self.read
        stop = min(start + self._page_entries(), self.total)
        index, value = self.page(start, stop)
        self.read, self.pages = stop, self.pages + 1
        for watcher in list(self.watchers):
            try:
                watcher(start, index, value)
            except Exception:  # that rule reads the table for itself instead
                self.watchers.remove(watcher)
        return index, value


def _page_parts(table: TablePages, page: tuple[int, int]) -> list[Any] | _PageFailed:
    """A worker's read of one page, judged by each watcher (`PageWatcher.part`); what it
    could not read, or a watcher could not judge, comes back in words."""
    start, stop = page
    try:
        index, value = table.page(start, stop)
    except Exception as exc:  # the read's failure, sent as words: it must cross the pipe
        return _PageFailed(f"{type(exc).__name__}: {exc}")
    parts: list[Any] = []
    for watcher in table.watchers:
        try:
            if not isinstance(watcher, PageWatcher):
                raise TypeError("the watcher judges no page apart")
            parts.append(watcher.part(start, index, value))
        except Exception as exc:  # that rule reads the table for itself instead
            parts.append(_PageFailed(f"{type(exc).__name__}: {exc}"))
    return parts


def _page_awaited(what: str, failed: str, at: int, pages: list[tuple[int, int]]) -> str:
    start, stop = pages[at]
    return (f"{what}: {failed} while reading the table's remaining pages, waiting for "
            f"entries {start:,} to {stop:,} (page {at + 1} of {len(pages)})")


#: Where a pass keeps the EAF exception table it streams, for the blocks and watchers.
EAF_TABLE = f"{SCAN_NAME}/eaf_exception_table"


def eaf_table(target: Target) -> TablePages | None:
    """The component's EAF exception table, streamed once for this pass.

    None where the plan codes no exception or the group carries no table; a plan
    rule says which.
    """
    group = target.group
    if not target.encoding.eaf.is_residual:
        return None
    if EafExceptionTable.index_name not in group or EafExceptionTable.value_name not in group:
        return None
    reopen = target.reopen if target.reopens else None
    return target.remember(
        EAF_TABLE, lambda: TablePages(group, EafExceptionTable, reopen), until=SCAN_NAME
    )


def _finish_tables(target: Target) -> None:
    """Read the rest of the table the pass streamed, for the rules watching all of it."""
    table: TablePages | None = target.recalled(EAF_TABLE)
    if table is None:
        return
    table.finish(target.options.n_workers, what=f"{target.label}: eaf exception table")
    log.info(
        "%s: eaf exception table read once, %d of %d entries (%d bytes) in %d pages",
        target.label,
        table.read,
        table.total,
        table.bytes_read,
        table.pages,
    )


def _span_codec(encoding: Any, span: tuple[np.ndarray, np.ndarray]) -> StoreCodec:
    """A codec whose exception table is one block's span: every entry its cells can name.

    Raises `ValueError` for a span that is not sorted and unique, or not parallel,
    which the plan rule reports as the table's own defect.
    """
    return StoreCodec(encoding, eaf_exceptions=EafExceptionTable(index=span[0], value=span[1]))


@dataclass(frozen=True, eq=False)
class Block:
    """Cells of one component, every plane read once, as codes and decoded.

    A Dense band is `rows x n_analyses`; a sequence window is a run of cells,
    with each cell's `analysis` and `variant`, and the cell before it in
    `previous`. `offset` is the flat position of the first cell, the key the
    exact-value side tables use. `eaf` is None where the component holds no
    frequency; `eaf_undecodable` says the plane could not be decoded here, which
    the exception-table rule explains. `mask` is the stored `imputed` plane as
    read, whatever the Completion State; `imputed` is the cells the release flags
    imputed, which only a Reference-Completed component's mask does. `se`, `z`
    and `n_codes` are read or decoded on first use: a sequence window's `n_codes` are its
    cells', and a Dense band's its rows of the `n` grid, `rows x k` for the `k` Analyses
    `encoding.n_grid` names (ADR 0117).
    """

    offset: int
    n_analyses: int
    z_codes: np.ndarray
    se_codes: np.ndarray
    z_missing: np.ndarray
    eaf_codes: np.ndarray | None = None
    eaf: np.ndarray | None = None
    eaf_undecodable: bool = False
    imputed: np.ndarray | None = None
    mask: np.ndarray | None = None
    #: The stored `r2_pred` codes, when the component carries that plane; `imputed` and
    #: `mask` are then derived from them as `code != R2_NONE`, never by decoding.
    r2_codes: np.ndarray | None = None
    on_panel: np.ndarray | None = None
    analysis: np.ndarray | None = None
    variant: np.ndarray | None = None
    #: The `(analysis, variant)` of the cell before a window, when there is one.
    previous: tuple[int, int] | None = None
    #: Decode `z_codes` and `se_codes`; a block built from values holds them as codes.
    z_decoder: Callable[[np.ndarray], np.ndarray] | None = field(default=None, repr=False)
    se_decoder: Callable[[np.ndarray], np.ndarray] | None = field(default=None, repr=False)
    #: Reads the block's `n` codes, when the component holds a sample-size plane or grid.
    read_n: Callable[[], np.ndarray] | None = field(default=None, repr=False)
    #: Reads the block's exact SEs, when the component carries `se_exact` (an
    #: Increment's, spec §2c).
    read_se_exact: Callable[[], np.ndarray] | None = field(default=None, repr=False)
    #: The EAF exception table's entries this block's cells can name -- its span of
    #: the sorted table, as the pass's one read of it handed it over -- and how many
    #: entries the pass had handed out once it did. None where the plan codes none.
    eaf_span: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    eaf_taken: int = 0
    rows: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", int(self.z_codes.shape[0]))

    @classmethod
    def of(
        cls,
        z: np.ndarray,
        se: np.ndarray,
        *,
        offset: int = 0,
        imputed: np.ndarray | None = None,
        eaf: np.ndarray | None = None,
        on_panel: np.ndarray | None = None,
        r2_codes: np.ndarray | None = None,
    ) -> Block:
        """A band from decoded arrays, its codes the values themselves: for tests.

        Its stored mask is `imputed`, as a completed component's is; given `r2_codes`
        instead, the mask is derived from them as a scan derives it.
        """
        z = np.asarray(z, dtype=np.float32)
        se = np.asarray(se, dtype=np.float32)
        mask = None if imputed is None else np.asarray(imputed)
        codes = None if r2_codes is None else np.asarray(r2_codes, dtype=np.uint8)
        if codes is not None:
            mask = imputed_from_codes(codes)
        return cls(
            offset=offset,
            n_analyses=int(z.shape[1]),
            z_codes=z,
            se_codes=se,
            z_missing=np.isnan(z),
            eaf_codes=None if eaf is None else np.asarray(eaf, dtype=np.float32),
            eaf=None if eaf is None else np.asarray(eaf, dtype=np.float32),
            imputed=mask,
            mask=mask,
            r2_codes=codes,
            on_panel=None if on_panel is None else np.asarray(on_panel),
        )

    @cached_property
    def z(self) -> np.ndarray:
        """The block's decoded Z, from the codes it holds, decoded on first use."""
        if self.z_decoder is None:
            return np.asarray(self.z_codes, dtype=np.float32)
        return self.z_decoder(self.z_codes)

    @cached_property
    def se(self) -> np.ndarray:
        """The block's decoded SE, decoded on first use; `Undecodable` when it cannot be."""
        if self.se_decoder is None:
            return np.asarray(self.se_codes, dtype=np.float32)
        return self.se_decoder(self.se_codes)

    @cached_property
    def n_codes(self) -> np.ndarray | None:
        """The block's stored sample sizes, read on first use; None without a plane."""
        return None if self.read_n is None else self.read_n()

    @cached_property
    def se_exact(self) -> np.ndarray | None:
        """The block's exact SEs, read on first use; None without `se_exact`."""
        return None if self.read_se_exact is None else self.read_se_exact()

    @cached_property
    def tally(self) -> Tally:
        """The block's cells under the presence rule (spec §15, ADR 0070), counted once."""
        se_missing = np.isnan(self.se)
        odd = non_canonical(self.se, se_missing)
        if np.issubdtype(self.z_codes.dtype, np.floating):
            odd |= non_canonical(self.z_codes)
        return Tally.of(self.z_missing, se_missing, self.imputed, odd)

    def per_analysis(self, mask: np.ndarray) -> np.ndarray:
        """How many cells `mask` holds in each Analysis."""
        if self.analysis is not None:
            held: np.ndarray = np.bincount(
                self.analysis[np.asarray(mask, dtype=bool)], minlength=self.n_analyses
            ).astype(np.int64)
            return held
        counts: np.ndarray = np.asarray(mask).sum(axis=0, dtype=np.int64)
        return counts

    @cached_property
    def observed(self) -> np.ndarray:
        """Where the block holds an observed association (spec §15 `states`): present, and
        not flagged imputed. Judged once for every rule that counts them."""
        held: np.ndarray = (
            states(self.z_missing, np.isnan(self.se), self.imputed) == State.OBSERVED
        )
        return held

    @cached_property
    def imputed_cells(self) -> np.ndarray:
        """Per Analysis, the cells the release flags imputed here: counted once for every
        rule that compares them."""
        if self.imputed is None:
            return np.zeros(self.n_analyses, dtype=np.int64)
        return self.per_analysis(self.imputed == 1)

    @cached_property
    def missing_cells(self) -> np.ndarray:
        """Per Analysis, the cells this block holds no Z at: counted once for every rule
        that compares them."""
        return self.per_analysis(self.z_missing)

    def locate(self, cells: CellIndex) -> tuple[np.ndarray, np.ndarray]:
        """The cells of `cells` this block holds: their indices, and where they sit here.

        Returns the indices into `cells` of the cells this block holds and, for each,
        its index into the block's flattened arrays. Found from the cells' row order,
        so a band's share costs what the band holds, not the whole index.
        """
        if self.analysis is not None:
            return self._locate_in_sequence(cells)
        r0 = self.offset // self.n_analyses
        order, sorted_rows = cells.by_row
        # Bounds of the rows' own dtype: searched for with Python ints, numpy would copy
        # every row of the tier to `int64` first -- 1.12 GB a call for OGS-00011's
        # 140,478,063-cell tier, which each band's folds search several times.
        bounds = np.asarray((r0, r0 + self.rows), dtype=sorted_rows.dtype)
        lo, hi = np.searchsorted(sorted_rows, bounds)
        found = np.arange(lo, hi, dtype=np.int64) if order is None else order[lo:hi]
        flat = (cells.rows[found].astype(np.int64) - r0) * self.n_analyses + cells.cols[found]
        return found, flat

    @cached_property
    def _keys(self) -> tuple[np.ndarray | None, np.ndarray]:
        """The window's `(analysis, variant)` keys in ascending order, and how to undo it.

        A sound sequence holds them ascending already; one whose segments are out of
        order (which `csr.segment_order` reports) is sorted here so a lookup is still
        exact.
        """
        assert self.analysis is not None and self.variant is not None
        keys = _cell_keys(self.analysis, self.variant)
        if len(keys) < 2 or bool(np.all(keys[1:] > keys[:-1])):
            return None, keys
        order = np.argsort(keys, kind="stable")
        return order, keys[order]

    def _locate_in_sequence(self, cells: CellIndex) -> tuple[np.ndarray, np.ndarray]:
        order, keys = self._keys
        if len(keys) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        wanted = cells.keys
        lo, hi = np.searchsorted(wanted, (keys[0], keys[-1]))
        hi = int(np.searchsorted(wanted, keys[-1], side="right"))
        candidates = np.arange(lo, hi, dtype=np.int64)
        slots = np.minimum(np.searchsorted(keys, wanted[candidates]), len(keys) - 1)
        matched = keys[slots] == wanted[candidates]
        local = slots[matched] if order is None else order[slots[matched]]
        return candidates[matched], local.astype(np.int64)

    def positions(self, mask: np.ndarray) -> np.ndarray:
        """The flat positions of the cells `mask` holds."""
        found: np.ndarray = np.flatnonzero(np.asarray(mask)).astype(np.int64) + self.offset
        return found


def _cell_keys(analysis: np.ndarray, variant: np.ndarray) -> np.ndarray:
    """One sortable key per cell: Analysis-major, then variant, as a sequence is held."""
    keys: np.ndarray = (analysis.astype(np.uint64) << np.uint64(32)) | variant.astype(np.uint64)
    return keys


class CellIndex:
    """Cells named by `(variant, Analysis)`, arranged once to be found block by block."""

    def __init__(self, rows: np.ndarray, cols: np.ndarray) -> None:
        self.rows = rows
        self.cols = cols

    @cached_property
    def keys(self) -> np.ndarray:
        """The cells' `(Analysis, variant)` keys, ascending for a sound tier."""
        return _cell_keys(self.cols, self.rows)

    @cached_property
    def by_row(self) -> tuple[np.ndarray | None, np.ndarray]:
        """The cells' order by variant row, and their rows in that order.

        The order is None for cells already held by row, which then need no copy.
        """
        rows = self.rows
        if len(rows) < 2 or bool(np.all(rows[1:] >= rows[:-1])):
            return None, rows
        order = np.argsort(rows, kind="stable").astype(np.uint32)
        return order, rows[order]


class _RowWindow:
    """One band of a plane already in memory, read in the plane's own row numbers.

    The plane decoders read `array[r0:r1]` and the array's shape; this answers
    both from the band the scan holds, so a decode reads nothing a second time.
    """

    def __init__(self, band: np.ndarray, r0: int, shape: tuple[int, ...]) -> None:
        self._band = band
        self._r0 = r0
        self.shape = shape

    def __getitem__(self, rows: slice) -> np.ndarray:
        return self._band[rows.start - self._r0 : rows.stop - self._r0]


class _Opened(NamedTuple):
    """Every array a band reads, as one process opened them: the grid's group, its
    planes, and the side tables its codecs look exceptions up in."""

    group: Any
    z: Any
    se: Any
    eaf: Any | None
    imputed: Any | None
    r2: Any | None
    se_exact: Any | None
    eaf_codec: StoreCodec
    se_codec: StoreCodec
    z_codec: StoreCodec
    #: The per-variant N grid, where the plan declares one (ADR 0117).
    n_grid: Any | None

    @classmethod
    def of(cls, group: Any, encoding: Any) -> _Opened:
        return cls(
            group,
            group["z"],
            group["se"],
            group["eaf"] if "eaf" in group else None,
            group["imputed"] if "imputed" in group else None,
            group[R2_PRED] if R2_PRED in group else None,
            group[SE_EXACT] if SE_EXACT in group else None,
            StoreCodec(encoding, eaf_exceptions=EafExceptionTable.open(group)),
            StoreCodec(encoding, se_exceptions=SeExceptionTable.open(group)),
            StoreCodec(encoding, z_overflow=ZOverflowTable.open(group)),
            None if encoding.n_grid is None else optional_array(group, N_GRID_ARRAY),
        )


@dataclass(frozen=True)
class GridBand:
    """One band of a Dense grid as a worker reads it (issue #315).

    Its rows, and its span of the EAF exception table -- every entry its cells can
    name -- cut from the pass's one read of the table where the pass is driven,
    with how many entries the pass had handed out once it was cut.
    """

    r0: int
    r1: int
    span: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    taken: int = 0


class _DenseGrid:
    """What every band of one Dense grid shares: arrays, codecs and per-variant vectors.

    The per-variant vectors and the SE coefficients are read once, where the pass is
    driven, and a forked worker inherits them as numbers. Every array a band reads
    -- the planes, and the side tables the codecs look exceptions up in -- a worker
    opens for itself after the fork, through the array seam, and the target's group
    with them (issue #315, ADR 0056).
    """

    def __init__(
        self, target: Target, on_panel: np.ndarray | None, completed: bool
    ) -> None:
        group = target.group
        encoding = target.encoding
        self.encoding, self.on_panel = encoding, on_panel
        # The mask is read for the panel substitution whenever it is there, but only a
        # completed grid's mask flags imputed cells.
        self.completed = completed
        self._target = target
        self._opened, self._pid = _Opened.of(group, encoding), os.getpid()
        self.baseline = per_variant(target, "eaf_baseline") if "eaf_baseline" in group else None
        self.reference = (
            per_variant(target, "eaf_reference") if "eaf_reference" in group else None
        )
        self.decodes_eaf = holds_frequencies(target)
        # Each band takes its span of the exception table from the pass's one read of
        # it, rather than looking the table up again (issue #314).
        self.eaf_table = None if self._opened.eaf is None else eaf_table(target)
        self.coefficients = (
            np.asarray(group["se_coefficients"][:], dtype=np.float32)
            if encoding.se.is_residual
            else None
        )
        self.missing = StoreCodec(encoding).missing_mask
        z = self._opened.z
        self.shape = (int(z.shape[0]), int(z.shape[1]))

    @property
    def opened(self) -> _Opened:
        """Every array a band reads, as this process opened them: a forked worker
        opens its own, and reads nothing through the driver's handles."""
        if os.getpid() != self._pid:
            group = self._target.reopen()
            self._opened, self._pid = _Opened.of(group, self.encoding), os.getpid()
        return self._opened

    @property
    def group(self) -> Any:
        return self.opened.group

    @property
    def eaf_codec(self) -> StoreCodec:
        return self.opened.eaf_codec

    @property
    def se_codec(self) -> StoreCodec:
        return self.opened.se_codec

    @property
    def z_codec(self) -> StoreCodec:
        return self.opened.z_codec

    def units(self, limits: Iterable[tuple[int, int]]) -> Iterator[GridBand]:
        """Each band `limits` names, with its span of the table cut from the pass's read."""
        for r0, r1 in limits:
            if self.eaf_table is None:
                yield GridBand(r0, r1)
            else:
                span = self.eaf_table.take(r1 * self.shape[1])
                yield GridBand(r0, r1, span, self.eaf_table.taken)

    def read(self, band: GridBand) -> Block:
        """The band's planes, read as codes and decoded from them, in this process."""
        r0, r1, span = band.r0, band.r1, band.span
        opened = self.opened
        z_codes = np.asarray(opened.z[r0:r1])
        se_codes = np.asarray(opened.se[r0:r1])
        eaf_codes = None if opened.eaf is None else np.asarray(opened.eaf[r0:r1])
        imputed, r2_codes = _read_mask(opened.imputed, opened.r2, r0, r1)
        eaf, failure = self._eaf(eaf_codes, imputed, r0, r1, span)
        return Block(
            offset=r0 * self.shape[1],
            n_analyses=self.shape[1],
            se_codes=se_codes,
            **_read_planes(self, z_codes, eaf_codes, (eaf, failure), imputed, r2_codes),
            on_panel=None if self.on_panel is None else self.on_panel[r0:r1],
            z_decoder=partial(self._z, r0, r1),
            se_decoder=partial(_dense_band_se, self, eaf=eaf, eaf_failure=failure, r0=r0, r1=r1),
            read_se_exact=None if opened.se_exact is None else partial(self._se_exact, r0, r1),
            read_n=None if opened.n_grid is None else partial(self._n_grid, r0, r1),
            eaf_span=span,
            eaf_taken=band.taken,
        )

    def _n_grid(self, r0: int, r1: int) -> np.ndarray:
        """One band's rows of the N grid, read in this process."""
        grid = self.opened.n_grid
        assert grid is not None
        return np.asarray(grid[r0:r1])

    def _se_exact(self, r0: int, r1: int) -> np.ndarray:
        """One band's exact SEs, read in this process."""
        plane = self.opened.se_exact
        assert plane is not None
        return np.asarray(plane[r0:r1])

    def _z(self, r0: int, r1: int, codes: np.ndarray) -> np.ndarray:
        """One band's Z, decoded from the codes the band holds."""
        return DenseZPlane(_RowWindow(codes, r0, self.shape), self.z_codec).band(r0, r1)

    def _eaf(
        self,
        codes: np.ndarray | None,
        imputed: np.ndarray | None,
        r0: int,
        r1: int,
        span: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray | None, ValueError | None]:
        """The band's decoded frequencies, from the codes it holds, or why they cannot be.

        `span` is the band's share of the exception table, which is every entry its
        cells can name. A decode that cannot resolve a cell is not reported from
        here: the exception-table rule says exactly which cell and why.
        """
        if not self.decodes_eaf:
            return None, None
        try:
            codec = self.eaf_codec if span is None else _span_codec(self.encoding, span)
        except ValueError as exc:
            return None, exc
        plane = DenseEafPlane(
            None if codes is None else _RowWindow(codes, r0, self.shape),
            codec,
            baseline=self.baseline,
            reference=self.reference,
            imputed=None if imputed is None else _RowWindow(imputed, r0, self.shape),
            group=self.group,
        )
        try:
            return plane.band(r0, r1), None
        except ValueError as exc:
            return None, exc


def _read_planes(
    source: _DenseGrid | _Sequence,
    z_codes: np.ndarray,
    eaf_codes: np.ndarray | None,
    decoded_eaf: tuple[np.ndarray | None, Exception | None],
    imputed: np.ndarray | None,
    r2_codes: np.ndarray | None = None,
) -> dict[str, Any]:
    """The `Block` fields a band and a window fill alike, from the planes they read.

    The mask is kept as stored, and as the cells flagged imputed only where the
    component is Reference-Completed.
    """
    eaf, failure = decoded_eaf
    return {
        "z_codes": z_codes,
        "z_missing": source.missing(z_codes),
        "eaf_codes": eaf_codes,
        "eaf": eaf,
        "eaf_undecodable": failure is not None,
        "imputed": imputed if source.completed else None,
        "mask": imputed,
        "r2_codes": r2_codes,
    }


def _read_mask(
    imputed: Any | None, r2: Any | None, lo: int, hi: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """One window of the component's imputed mask, and of its `r2_pred` codes if it has them.

    The one imputed predicate: a component carrying `r2_pred` has imputed cells where the
    code is not `R2_NONE`, compared to the sentinel and never decoded. Every rule that
    reads `Block.imputed` then judges either form. A stored `imputed` plane is read as
    stored, so a component carrying both is judged on its `imputed` here and refused by
    the rule that names the pair.
    """
    codes = None if r2 is None else np.asarray(r2[lo:hi])
    if imputed is not None:
        return np.asarray(imputed[lo:hi]), codes
    if codes is None:
        return None, None
    return imputed_from_codes(codes), codes


def _dense_band_se(
    grid: _DenseGrid,
    codes: np.ndarray,
    *,
    eaf: np.ndarray | None,
    eaf_failure: ValueError | None,
    r0: int,
    r1: int,
) -> np.ndarray:
    """One band's SE, decoded from its codes against the band's own EAF read.

    A residual plane is decoded against the frequency, so when the band's
    frequency cannot be decoded neither can its SE, for the same reason, and the
    read stops there.
    """
    if grid.encoding.se.is_residual and eaf_failure is not None:
        raise Undecodable(f"cannot decode se: {eaf_failure}") from eaf_failure
    plane = DenseSePlane(
        _RowWindow(codes, r0, grid.shape), grid.se_codec, None, grid.coefficients, grid.group
    )
    try:
        return plane.band(r0, r1, eaf=eaf)
    except ValueError as exc:
        raise Undecodable(f"cannot decode se: {exc}") from exc


def holds_frequencies(target: Target) -> bool:
    """Whether the component has frequencies to decode: an `eaf` plane, or a panel's."""
    return "eaf" in target.group or bool(target.encoding.eaf.reference)


def completed(target: Target) -> bool:
    """Whether the component's mask flags imputed cells: a Reference-Completed one's does."""
    return target.store.manifest.completion_state is CompletionState.REFERENCE_COMPLETED


def cell_count(offsets: np.ndarray) -> int:
    """How many cells a sequence holds, from its segment bounds: one formula for it."""
    return int(offsets[-1]) if len(offsets) else 0


def _grid_limits(target: Target) -> Iterator[tuple[int, int]]:
    """A Dense grid's bands, by row, under the decoded-byte budget."""
    z = target.group["z"]
    return band_limits(int(z.shape[0]), int(z.shape[1]), inner_chunk_of(z)[0])


def _sequence_limits(target: Target) -> Iterator[tuple[int, int]]:
    """A sequence's windows, by cell, under the same budget counted in cells."""
    step = window_cells(inner_chunk_of(target.group["z"])[0])
    n_cells = cell_count(sequence_offsets(target))
    return ((lo, min(lo + step, n_cells)) for lo in range(0, n_cells, step))


class _Banding(NamedTuple):
    """How one layout of associations is read: where its blocks are, and how it makes them.

    Bounds and blocks are one entry per layout, and both the count `_association_blocks`
    reports and the blocks `_blocks` reads take them from the same entry: a pass cannot
    describe blocks it does not take, and adding a layout is one entry, not two (issue
    #308).
    """

    limits: Callable[[Target], Iterator[tuple[int, int]]]
    blocks: Callable[[Target, Iterator[tuple[int, int]]], Iterator[Block]]
    #: The blocks as units forked workers read (issue #315); None reads the layout's
    #: pass in one process.
    split: Callable[[Target, Iterator[tuple[int, int]]], Split[Block]] | None = None


_BANDING: dict[Kind, _Banding] = {
    Kind.GRID: _Banding(
        _grid_limits,
        lambda target, limits: _dense_blocks(target, limits),
        lambda target, limits: GridSplit(target, limits),
    ),
    Kind.CSR: _Banding(
        _sequence_limits,
        lambda target, limits: _sequence_blocks(target, limits),
        lambda target, limits: SequenceSplit(target, limits),
    ),
}


def _dense_blocks(target: Target, limits: Iterable[tuple[int, int]]) -> Iterator[Block]:
    """The bands `limits` names, read as the grid's own chunks.

    Through the same split a pass's workers read them by (issue #315): one process
    reading every band reads exactly the bands the workers would.
    """
    split = GridSplit(target, limits)
    for band in split.units():
        yield split.read(band)


#: The per-Analysis totals one band's outcome carries, at most: one for each fold
#: that counts per Analysis, with room to spare.
RESULT_TOTALS = 16


class GridSplit(Split[Block]):
    """A Dense grid's bands as units a forked worker reads alone (issue #315).

    The pass's driver cuts each band's span of the EAF exception table from its one
    read of the table, so the table is still read once a pass, in order, and every
    rule watching it sees each page there; a worker is handed only its band's span.
    A worker holds one band at a time, which the decoded-band budget bounds (#254).
    """

    def __init__(self, target: Target, limits: Iterable[tuple[int, int]]) -> None:
        group = target.group
        on_panel = None
        if "on_panel" in group:
            on_panel = target.remember(
                "on_panel", lambda: np.asarray(group["on_panel"][:]), until=SCAN_NAME
            )
        self.limits = limits
        self.grid = _DenseGrid(target, on_panel, completed(target))

    @property
    def unit_bytes(self) -> int:
        """A band's decoded budget, its rows at `BYTES_PER_CELL` a cell. A band
        peaked at 54.7 and 56.2 bytes a cell on OGS-00011's Dense Component and
        OGS-00009 (#315), inside the 96 that budget allows; the worker's floor
        beside it is `pool_workers`'."""
        return self._rows() * self.grid.shape[1] * BYTES_PER_CELL

    @property
    def result_bytes(self) -> int:
        """A band's outcome as the driving process holds it: a few totals per
        Analysis for each fold, and the band's share of the EAF exception table."""
        n_variants, n_analyses = self.grid.shape
        table = self.grid.eaf_table
        entries = 0 if table is None else table.total
        bands = max(-(-n_variants // max(self._rows(), 1)), 1)
        return RESULT_TOTALS * 8 * n_analyses + 12 * -(-entries // bands)

    def _rows(self) -> int:
        n_variants, n_analyses = self.grid.shape
        rows = band_rows(n_analyses, inner_chunk_of(self.grid.opened.z)[0])
        return min(rows, max(n_variants, 1))

    def units(self) -> Iterator[GridBand]:
        return self.grid.units(self.limits)

    def read(self, unit: GridBand) -> Block:
        return self.grid.read(unit)

    def describe(self, unit: GridBand) -> str:
        return f"rows {unit.r0:,} to {unit.r1:,}"


def _split(target: Target) -> Split[Block] | None:
    """The target's pass as units workers read, from its layout's entry in `_BANDING`."""
    banding = _BANDING.get(target.kind)
    if banding is None or banding.split is None:
        return None
    return banding.split(target, banding.limits(target))


# --- an association sequence, a window of consecutive cells at a time ---


def release_rows(target: Target) -> int:
    """The rows of the Store Variant Table the target's cells address, read once.

    A Ragged release's own table; for a Hybrid, the table both components share.
    """
    release = target
    while release.parent is not None:
        release = release.parent
    return release.remember("n_variants_shared", lambda: release.variant_axis.n_variants)


def sequence_offsets(target: Target) -> np.ndarray:
    """A sequence's `offsets`, which bound each Analysis's segment, read once per run."""
    return target.remember(
        "offsets", lambda: np.asarray(target.group["offsets"][:], dtype=np.int64)
    )


def analyses_of(offsets: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """The Analysis holding each cell of `[lo, hi)`, from the segments' bounds."""
    if hi <= lo:
        return np.empty(0, dtype=np.int32)
    first = int(np.searchsorted(offsets, lo, side="right")) - 1
    last = int(np.searchsorted(offsets, hi - 1, side="right")) - 1
    held = np.diff(np.clip(offsets[first : last + 2], lo, hi))
    found: np.ndarray = np.repeat(np.arange(first, last + 1, dtype=np.int32), held)
    return found


class _Held:
    """A per-variant array already in memory, read the way a plane reads a Zarr array."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def __getitem__(self, key: slice) -> np.ndarray:
        return self._values[key]

    @property
    def oindex(self) -> np.ndarray:
        return self._values


def _parallel(group: Any, name: str, n_cells: int) -> Any:
    """An optional array beside the sequence, when it has one entry per cell, else None.

    A length that disagrees with `offsets` is a rule's finding; read anyway, it
    would hand each cell another association's value.
    """
    if name not in group:
        return None
    array = group[name]
    return array if array_length(array) == n_cells else None


class _Sequence:
    """What every window of one association sequence shares: arrays, codecs, side vectors.

    What the plan decodes with -- codecs, side tables, coefficients, per-variant
    vectors -- is opened on first decode, not here. A rule that reads only
    `offsets` and `variant_index` runs after fewer rules than one that reads values,
    so a plan the value rules are skipped over must not stop the windows it reads.
    """

    def __init__(self, target: Target) -> None:
        group = target.group
        encoding = target.encoding
        self.target, self.group, self.encoding = target, group, encoding
        self.offsets = sequence_offsets(target)
        self.n_cells = cell_count(self.offsets)
        self.n_analyses = max(len(self.offsets) - 1, 0)
        self.shape = (self.n_cells,)
        self.completed = completed(target)
        self.z, self.se_array, self.variant_index = group["z"], group["se"], group["variant_index"]
        self.imputed = _parallel(group, "imputed", self.n_cells)
        self.r2_array = _parallel(group, R2_PRED, self.n_cells)
        self.n_array = _parallel(group, "n", self.n_cells) if encoding.n is not None else None
        self.se_exact = group[SE_EXACT] if SE_EXACT in group else None
        self.decodes_eaf = holds_frequencies(target)
        self.eaf_array = group["eaf"] if "eaf" in group else None
        self.missing = StoreCodec(encoding).missing_mask
        overflow = target.layout is PrimaryStorageLayout.HYBRID
        self.se_label = "Ragged Overflow se" if overflow else "data.zarr/ragged/se"

    @cached_property
    def baseline(self) -> _Held | None:
        return _held(self.target, EAF_BASELINE)

    @cached_property
    def reference(self) -> _Held | None:
        return _held(self.target, EAF_REFERENCE)

    @cached_property
    def eaf_codec(self) -> StoreCodec:
        return StoreCodec(self.encoding, eaf_exceptions=EafExceptionTable.open(self.group))

    @cached_property
    def eaf_table(self) -> TablePages | None:
        """The exception table each window takes its span of, opened on first decode."""
        return eaf_table(self.target)

    @cached_property
    def se_codec(self) -> StoreCodec:
        return StoreCodec(self.encoding, se_exceptions=SeExceptionTable.open(self.group))

    @cached_property
    def z_codec(self) -> StoreCodec:
        return StoreCodec(self.encoding, z_overflow=ZOverflowTable.open(self.group))

    @cached_property
    def coefficients(self) -> np.ndarray:
        return _coefficients(self.target)

    def unit(self, lo: int, hi: int, previous: tuple[int, int] | None) -> SequenceWindow:
        """The window ``[lo, hi)`` as a worker reads it: its span of the EAF exception
        table, taken from the pass's one read of it where the pass is driven (issue #314),
        and how many entries the pass had handed out once it was."""
        span, failure = self._span(hi)
        return SequenceWindow(lo, hi, previous, span, carried(failure), self._taken())

    def last_cell(self, hi: int) -> tuple[int, int]:
        """The Analysis and variant of cell ``hi - 1``: the cell before the next window."""
        analysis = analyses_of(self.offsets, hi - 1, hi)
        return int(analysis[-1]), int(np.asarray(self.variant_index[hi - 1 : hi])[-1])

    def _span(self, hi: int) -> tuple[tuple[np.ndarray, np.ndarray] | None, Exception | None]:
        """Every entry of the exception table cells before ``hi`` can name, or why the
        table cannot be read: a window whose frequencies it does not decode takes none."""
        if not self.decodes_eaf or self.eaf_array is None:
            return None, None
        try:
            table = self.eaf_table
            return (None if table is None else table.take(hi)), None
        except (ValueError, EafBaselineError, KeyError) as exc:
            return None, exc

    def window(self, unit: SequenceWindow) -> Block:
        """The window's planes, read as codes and decoded from them, in this process."""
        lo, hi, previous = unit.lo, unit.hi, unit.previous
        z_codes = np.asarray(self.z[lo:hi])
        variant = np.asarray(self.variant_index[lo:hi])
        imputed, r2_codes = _read_mask(self.imputed, self.r2_array, lo, hi)
        eaf_codes = None if self.eaf_array is None else np.asarray(self.eaf_array[lo:hi])
        eaf, failure = self._eaf(eaf_codes, variant, imputed, (lo, hi), unit)
        analysis = analyses_of(self.offsets, lo, hi)
        return Block(
            offset=lo,
            n_analyses=self.n_analyses,
            se_codes=np.asarray(self.se_array[lo:hi]),
            **_read_planes(self, z_codes, eaf_codes, (eaf, failure), imputed, r2_codes),
            analysis=analysis,
            variant=variant,
            previous=previous,
            z_decoder=partial(self._z, lo),
            se_decoder=partial(
                _sequence_window_se, self, eaf=eaf, eaf_failure=failure, analysis=analysis, lo=lo
            ),
            read_n=None if self.n_array is None else partial(self._n, lo, hi),
            read_se_exact=None if self.se_exact is None else partial(self._se_exact, lo, hi),
            eaf_span=unit.span,
            eaf_taken=unit.taken,
        )

    def _taken(self) -> int:
        """The table entries the pass has handed to windows so far, if it read any."""
        table: TablePages | None = self.__dict__.get("eaf_table")
        return 0 if table is None else table.taken

    def _z(self, lo: int, codes: np.ndarray) -> np.ndarray:
        return self.z_codec.decode_z(codes, positions=positions_flat(lo))

    def _n(self, lo: int, hi: int) -> np.ndarray:
        assert self.n_array is not None
        return np.asarray(self.n_array[lo:hi])

    def _se_exact(self, lo: int, hi: int) -> np.ndarray:
        assert self.se_exact is not None
        return np.asarray(self.se_exact[lo:hi])

    def _eaf(
        self,
        codes: np.ndarray | None,
        variant: np.ndarray,
        imputed: np.ndarray | None,
        bounds: tuple[int, int],
        unit: SequenceWindow,
    ) -> tuple[np.ndarray | None, Exception | None]:
        """The window's decoded frequencies, from the codes it holds, or why they cannot be.

        A mask whose length disagrees with `offsets` is not read, so a plan that
        substitutes the panel's frequency cannot be decoded either; the mask's own
        rule says why. A side array the plan names and the group lacks is a plan
        rule's finding, and leaves the window's frequencies undecodable here.

        The window's span of the exception table, every entry its cells can name, was
        taken from the pass's one read of it where the pass is driven (`unit`), and is
        left on the block for the side-table rule (issue #314).
        """
        if not self.decodes_eaf:
            return None, None
        failure = uncarried(unit.failure)
        if failure is not None:
            return None, failure
        lo, hi = bounds
        try:
            span = unit.span
            codec = self.eaf_codec if span is None else _span_codec(self.encoding, span)
            plane = RaggedEafPlane(
                None if codes is None else _RowWindow(codes, lo, self.shape),
                codec,
                _RowWindow(variant, lo, self.shape),
                baseline=self.baseline,
                reference=self.reference,
                imputed=None if imputed is None else _RowWindow(imputed, lo, self.shape),
                group=self.group,
            )
            return plane.slice(lo, hi), None
        except (ValueError, EafBaselineError, KeyError) as exc:
            return None, exc


def _coefficients(target: Target) -> np.ndarray:
    """A residual SE plane's per-Analysis fit, held for every window."""
    if not target.encoding.se.is_residual:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(target.group[SE_COEFFICIENTS][:], dtype=np.float32)


def _held(target: Target, name: str) -> _Held | None:
    return _Held(per_variant(target, name)) if name in target.group else None


def _sequence_window_se(
    sequence: _Sequence,
    codes: np.ndarray,
    *,
    eaf: np.ndarray | None,
    eaf_failure: Exception | None,
    analysis: np.ndarray,
    lo: int,
) -> np.ndarray:
    """One window's SE, decoded from its codes against the window's own EAF read.

    A residual plane is predicted from the frequency, so when the window's
    frequency cannot be decoded neither can its SE, for the same reason.
    """
    label = sequence.se_label
    if sequence.encoding.se.is_residual and eaf_failure is not None:
        raise Undecodable(
            f"{label} cannot be decoded under the declared plan: {eaf_failure}"
        ) from eaf_failure
    frequencies = np.full(len(codes), np.nan, dtype=np.float32) if eaf is None else eaf
    try:
        return sequence.se_codec.decode_se(
            codes,
            eaf=frequencies,
            analysis_index=analysis,
            coefficients=sequence.coefficients,
            positions=positions_flat(lo),
        )
    except ValueError as exc:
        raise Undecodable(f"{label} cannot be decoded under the declared plan: {exc}") from exc


def _sequence_blocks(target: Target, limits: Iterable[tuple[int, int]]) -> Iterator[Block]:
    """The windows `limits` names, each carrying the Analysis and variant of the cell
    before it, so a rule about consecutive cells sees across a window's edge.

    Through the same split a pass's workers read them by (#599 round 10): one process
    reading every window reads exactly the windows the workers would.
    """
    split = SequenceSplit(target, limits)
    for unit in split.units():
        yield split.read(unit)


@dataclass(frozen=True)
class SequenceWindow:
    """One window of an association sequence as a worker reads it (#599 round 10).

    Its cells; the Analysis and variant of the cell before it, read where the pass is
    driven; its span of the EAF exception table cut from the pass's one read of the table,
    or why the table could not be read (`ordered_pool.carried`, so it crosses to a worker
    whole); and how many entries the pass had handed out once it was cut.
    """

    lo: int
    hi: int
    previous: tuple[int, int] | None
    span: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    failure: Any = None
    taken: int = 0


class SequenceSplit(Split[Block]):
    """A sequence's windows as units a forked worker reads alone (#599 round 10, as
    `GridSplit` a grid's bands, issue #315).

    The pass's driver cuts each window's span of the EAF exception table from its one read
    of the table, in order, and reads the cell before it; a worker opens the sequence's
    arrays for itself, after the fork, and reads only its window's cells. The per-variant
    vectors are read once, where the pass is driven, and inherited.
    """

    def __init__(self, target: Target, limits: Iterable[tuple[int, int]]) -> None:
        self.target, self.limits = target, limits
        self._sequence, self._pid = _Sequence(target), os.getpid()

    @property
    def sequence(self) -> _Sequence:
        """The sequence as this process opened it: a forked worker opens its own."""
        if os.getpid() != self._pid:
            self.target.reopen()
            self._sequence, self._pid = _Sequence(self.target), os.getpid()
        return self._sequence

    @property
    def unit_bytes(self) -> int:
        """A window's decoded budget: its cells at `BYTES_PER_CELL` a cell."""
        return self._cells() * BYTES_PER_CELL

    @property
    def result_bytes(self) -> int:
        """A window's outcome as the driving process holds it: a few totals per Analysis
        for each fold, and the window's share of the EAF exception table."""
        sequence = self._sequence
        table = sequence.__dict__.get("eaf_table")
        entries = 0 if table is None else table.total
        windows = max(-(-sequence.n_cells // max(self._cells(), 1)), 1)
        return RESULT_TOTALS * 8 * sequence.n_analyses + 12 * -(-entries // windows)

    def _cells(self) -> int:
        cells = window_cells(inner_chunk_of(self._sequence.z)[0])
        return min(cells, max(self._sequence.n_cells, 1))

    def units(self) -> Iterator[SequenceWindow]:
        sequence = self.sequence
        before: int | None = None
        for lo, hi in self.limits:
            previous = None if before is None else sequence.last_cell(before)
            yield sequence.unit(lo, hi, previous)
            before = hi

    def read(self, unit: SequenceWindow) -> Block:
        return self.sequence.window(unit)

    def describe(self, unit: SequenceWindow) -> str:
        return f"cells {unit.lo:,} to {unit.hi:,}"


def _blocks(target: Target) -> Iterator[Block]:
    """Every block of a component, from the entry its layout has in `_BANDING`."""
    banding = _BANDING.get(target.kind)
    if banding is not None:
        yield from banding.blocks(target, banding.limits(target))


def _read_failure(_target: Target, exc: Exception) -> str:
    if isinstance(exc, Undecodable):
        return str(exc)
    return failed_words(exc)


def _association_blocks(target: Target) -> int:
    """How many blocks `_blocks` will read for `target`, before a cell is read.

    The runner reports progress against this count, so an operator watching a
    multi-hour validation sees how far through the planes it is (issue #308). It
    counts the bounds `_blocks` reads from, and nothing else: no second formula for a
    band or a window can drift from the one the read uses.
    """
    banding = _BANDING.get(target.kind)
    return 0 if banding is None else sum(1 for _ in banding.limits(target))


ASSOCIATIONS: Scan[Block] = Scan(
    SCAN_NAME,
    _blocks,
    _read_failure,
    _association_blocks,
    finish=_finish_tables,
    split=_split,
)
