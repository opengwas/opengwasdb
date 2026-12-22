"""Splice's Overflow cell proof (ADR 0112 §8b) on the banded pass (#599): every kept
Overflow segment reads as SOURCE's, its variants through `shared_map`, every added one as
the Increment's, and every added `eaf` code holds the Increment's exact value, in windows
of the spliced release's rows across the workers (`store.banded_pass`).

A window is whole inner chunks of the spliced sequence, at most `SPAN_ROWS` rows; a long
Analysis is split across windows, and a window may hold kept rows and added ones both, so
no spliced chunk is read by two. A window reads the SOURCE and Increment rows it compares
as runs, each Analysis's rows one, those sharing a chunk one (`_Layout.spans`): never a
chunk only a dropped Analysis's segment holds, and no more input rows than `SPAN_ROWS`
(a window that would decode more is halved). It decodes them as the Store Reader does,
with the Store Reader's planes (`RaggedEafPlane`, `RaggedSePlane`, `classify`), from the
codes held (`RowWindow`). Each chunk of each Overflow plane of the three releases is read
once (OGS-00011's counts are in ADR 0112 §8b). Four things are read once for the whole
pass rather than once a window:

- the input chunks two windows read, read by the parent before the workers fork and
  inherited by them (`_Windows.shared`);

- the per-variant `eaf_baseline` (and `eaf_reference`) each release's EAF decode gathers,
  read in the parent and inherited by the forked workers: a window's variants reach almost
  every chunk of it, so a window that gathered its own read it whole (~150 MB a window on
  OGS-00011, fix round 1);
- the EAF exception tables, streamed in row order by the parent (validation's `TablePages`)
  and handed to each window as its run of entries;
- the Increment's exact `eaf`, compared code by code in the window that reads it, where it
  was read whole, all 193.9M added rows in one process (`_added_overflow_eaf`, fix round 1).

Before #599 each Analysis was read alone, twice, in one process (about 45 minutes on
OGS-00011, `reports/perfaudit.md` row 12). The messages, and their order, are the
per-Analysis ones: the parent gathers which plane of which Analysis differs in any window.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from opengwasdb.encoding.codec import (
    StoreCodec,
    coded_cells_differ,
    exception_values,
)
from opengwasdb.layouts.hybrid.splice_cells import (
    Run,
    TableRuns,
    bytes_differ,
    cells_differ,
    held_table,
)
from opengwasdb.store.arrays import SE_EXACT
from opengwasdb.store.banded_pass import OpensOnce, RowWindow, banded_pass
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.encoding.codec import EafExceptionTable, ZOverflowTable
from opengwasdb.store_reader.encoding.plan import EAF_EXCEPTION
from opengwasdb.store_reader.guard import CellSpaces, require_cells
from opengwasdb.store_reader.manifest import release_spaces
from opengwasdb.store_reader.release import release_arrays

if TYPE_CHECKING:
    from opengwasdb.layouts.hybrid.splice import SplicePlan

__all__ = ["SPAN_ROWS", "OverflowProof", "prove_overflow_cells"]

#: The most spliced Overflow rows a window holds, in whole inner chunks: with the rows it
#: maps to, about 130 bytes a row decoded, so ~0.5 GB a worker.
SPAN_ROWS = 4_000_000

#: Decoded bytes a window's row costs a worker: both sides' `variant_index` (8), `z`, `se`,
#: `eaf` (4 each), status (1) and `n` (8), with the decode's temporaries.
_ROW_BYTES = 64

KEPT, ADDED = "kept", "added"
#: The planes a kept segment is compared on, in the order its differences are named.
_KEPT_PLANES = ("variant_index", "z", "se", "eaf", "status", "n")
#: The planes an added segment is compared on, in order (`eaf` is `_eaf_differs`').
_ADDED_PLANES = ("variant_index", "z", "se", "status")
#: The stored Overflow planes a window reads, where the release holds them.
_PLANES = ("variant_index", "z", "se", "eaf", "n")


@dataclass(frozen=True)
class OverflowProof:
    """The Overflow cell proof's differences: the kept segments', the added ones', and the
    added `eaf` codes' (the first not coded from the Increment's value)."""

    kept: list[str]
    added: list[str]
    eaf: list[str] = field(default_factory=list)


def prove_overflow_cells(
    plan: SplicePlan, staged: Path, spaces: CellSpaces, n_workers: int = 1
) -> OverflowProof:
    """§8b's Overflow cell proof of ``staged`` (module docstring), on ``n_workers``. SOURCE
    is read in SOURCE's spaces and the spliced release in its own (`spaces`), so a reader
    of the wrong release refuses rather than answers (ogquery#13)."""
    require_cells(release_spaces(plan.source), plan.source_spaces, "SOURCE's Overflow")
    require_cells(release_spaces(staged), spaces, "the spliced release's Overflow")
    work = _OverflowWork.of(plan, staged)
    windows = work.layout.windows()
    found = _Found(work.layout.unequal(), work.layout.n_kept)
    if windows:
        planned = _Windows(work, windows)
        # Read here, before the workers fork, and inherited by them as `held` is.
        work = replace(work, handed=planned.shared())
        for result in banded_pass(
            work, windows, n_workers, what="the splice's Overflow cell proof",
            band_bytes=_ROW_BYTES * planned.widest, attach=planned.attach,
        ):
            found.add(result)
    return OverflowProof(found.kept(work.kept_ids), found.added(work.added_ids),
                         found.eaf(work))


@dataclass(frozen=True)
class _Layout:
    """Where each spliced Overflow row comes from: its Analysis, and that Analysis's
    segment in SOURCE (a kept one) or the Increment (an added one)."""

    staged: np.ndarray
    source: np.ndarray
    increment: np.ndarray | None
    kept: np.ndarray
    n_kept: int
    chunk: int
    #: Each input's inner chunk of rows: "source", and "increment" for an add.
    input_chunks: Mapping[str, int]

    def windows(self) -> list[tuple[int, int]]:
        """The spliced rows in whole chunks, `SPAN_ROWS` at most, and no more input rows to
        decode than `SPAN_ROWS` (`input_rows`): a window whose kept rows lie either side of
        dropped Analyses' segments may still hold too many, and is halved, in whole
        chunks, until it does not or is one chunk. A window may hold kept rows and added
        ones both, so no chunk of the spliced rows is read by two (#599 review 2: the cut
        at the first added row read the chunk holding it twice)."""
        total = int(self.staged[-1])
        if total <= 0:
            return []
        step = max(self.chunk, SPAN_ROWS // self.chunk * self.chunk)
        todo = [(a, min(a + step, total)) for a in reversed(range(0, total, step))]
        windows = []
        while todo:
            a, b = todo.pop()
            chunks = -(-(b - a) // self.chunk)
            if chunks > 1 and self.input_rows(a, b) > SPAN_ROWS:
                middle = a + chunks // 2 * self.chunk
                todo += [(middle, b), (a, middle)]
                continue
            windows.append((a, b))
        return windows

    def lengths(self) -> tuple[np.ndarray, np.ndarray]:
        """Each spliced Analysis's segment length, and its input's."""
        mine = np.diff(self.staged)
        theirs = np.diff(self.source)[self.kept]
        if self.increment is not None:
            theirs = np.concatenate([theirs, np.diff(self.increment)])
        return mine, theirs[: len(mine)]

    def unequal(self) -> set[int]:
        """The spliced Analyses whose segment is not as long as their input's: each is
        named whole, by the parent, and no window compares its rows."""
        mine, theirs = self.lengths()
        held = min(len(mine), len(theirs))
        unequal = np.flatnonzero(mine[:held] != theirs[:held]).tolist()
        return {*unequal, *range(held, len(mine))}

    def rows(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Each spliced row of ``[a, b)``'s Analysis, and the row it maps to in its input:
        SOURCE's for a kept Analysis, the Increment's for an added one."""
        x = np.arange(a, b, dtype=np.int64)
        k = np.searchsorted(self.staged[1:], x, side="right").astype(np.int64)
        return k, self._starts(k) + (x - self.staged[k])

    def _starts(self, k: np.ndarray) -> np.ndarray:
        """Where each of Analyses ``k``'s segment starts in its input."""
        added = k >= self.n_kept
        start = np.zeros(len(k), dtype=np.int64)
        start[~added] = self.source[self.kept[k[~added]]]
        if self.increment is not None and added.any():
            at = np.minimum(k[added] - self.n_kept, len(self.increment) - 1)
            start[added] = self.increment[at]
        return start

    def spans(self, a: int, b: int) -> dict[str, np.ndarray]:
        """The input rows window ``[a, b)`` compares, by input (``"source"``,
        ``"increment"``), as runs ``[lo, hi)`` of shape (n, 2): each Analysis's rows one
        interval, those sharing a chunk of their input one run, so a run reads each chunk
        it touches once and no chunk only rows the window does not compare are in: a
        dropped Analysis's segment between two kept ones is not read (#599 review 2: one
        4M-row window of OGS-00011 decoded 65.0M SOURCE rows). Analyses `unequal` names
        are compared by no window."""
        k = np.arange(int(np.searchsorted(self.staged[1:], a, side="right")),
                      int(np.searchsorted(self.staged[1:], b - 1, side="right")) + 1)
        k = k[~np.isin(k, list(self.unequal()))]
        lo, hi = np.maximum(a, self.staged[k]), np.minimum(b, self.staged[k + 1])
        k, lo, hi = k[hi > lo], lo[hi > lo], hi[hi > lo]
        start = self._starts(k) + (lo - self.staged[k])
        added = k >= self.n_kept
        sides = {"source": ~added, **({} if self.increment is None else {"increment": added})}
        return {side: _runs(start[held], start[held] + (hi - lo)[held],
                            self.input_chunks[side])
                for side, held in sides.items() if held.any()}

    def input_rows(self, a: int, b: int) -> int:
        """The input rows window ``[a, b)`` decodes: its `spans`' rows."""
        return sum(int((runs[:, 1] - runs[:, 0]).sum()) for runs in self.spans(a, b).values())


def _runs(lo: np.ndarray, hi: np.ndarray, chunk: int) -> np.ndarray:
    """Intervals ``[lo, hi)`` as runs of rows, those sharing a chunk of ``chunk`` rows one."""
    if not len(lo):
        return np.empty((0, 2), dtype=np.int64)
    order = np.argsort(lo, kind="stable")
    lo, hi = lo[order], hi[order]
    reach = np.maximum.accumulate(hi)
    begins = np.ones(len(lo), dtype=bool)
    begins[1:] = lo[1:] // chunk > (reach[:-1] - 1) // chunk
    at = np.flatnonzero(begins)
    return np.stack([lo[at], np.maximum.reduceat(hi, at)], axis=1).astype(np.int64)


class _Windows:
    """The windows as the parent hands them out, in order (`banded_pass`'s ``attach``),
    each with its run of each EAF exception table (`TableRuns`), and the input chunks two
    windows read (`shared`). Without those each window read the chunk at its edge and
    the next read it again: 1,019 reads of the Increment's 970 `variant_index` chunks on
    OGS-00011 (#599 review 2)."""

    def __init__(self, work: _OverflowWork, windows: list[tuple[int, int]]) -> None:
        self.work = work
        self.spans = [work.layout.spans(a, b) for a, b in windows]
        self.index = {window: i for i, window in enumerate(windows)}
        self.widest = max(b - a + sum(int((r[:, 1] - r[:, 0]).sum()) for r in spans.values())
                          for (a, b), spans in zip(windows, self.spans, strict=True))
        self.tables = TableRuns(work.paths(), ragged=True)

    def _chunks(self, spans: Mapping[str, np.ndarray]) -> Iterable[tuple[str, int]]:
        """The input chunks ``spans`` touch."""
        for side, runs in spans.items():
            size = self.work.layout.input_chunks[side]
            for lo, hi in runs.tolist():
                for chunk in range(lo // size, (hi - 1) // size + 1):
                    yield side, chunk

    def attach(self, a: int, b: int) -> tuple[dict[str, Run]]:
        """Window ``[a, b)``'s exception-table runs."""
        untils = {"staged": b, **{side: int(runs[:, 1].max())
                                  for side, runs in self.spans[self.index[a, b]].items()}}
        return self.tables.take_rows(untils)

    def shared(self) -> Mapping[str, _Handed]:
        """Each input chunk two windows read, read once, by input and first row: each plane
        a window's decode reads of it, read at once, in threads (the parent's reads,
        serial, held the workers back on a cold page cache: ~1,200 of them on OGS-00011,
        about one a window and plane)."""
        from concurrent.futures import ThreadPoolExecutor

        seen: dict[tuple[str, int], int] = {}
        shared = sorted({key for i, spans in enumerate(self.spans)
                         for key in self._chunks(spans) if seen.setdefault(key, i) != i})
        handed: dict[str, dict[int, Mapping[str, np.ndarray]]] = {}
        with ThreadPoolExecutor(max_workers=_SHARED_READERS) as pool:
            for (side, chunk), read in zip(shared, pool.map(self._read, shared), strict=True):
                handed.setdefault(side, {})[chunk * self.work.layout.input_chunks[side]] = read
        return handed

    def _read(self, key: tuple[str, int]) -> dict[str, np.ndarray]:
        """Chunk ``key`` (input, chunk) of the input's planes a window's decode reads."""
        side, chunk = key
        group = release_arrays(Path(self.work.paths()[side]))["ragged"]
        size = self.work.layout.input_chunks[side]
        names = [*_PLANES, *self.work.extra(side)]
        return {name: np.asarray(group[name][chunk * size:(chunk + 1) * size])
                for name in names if name in group}


#: The threads `_Windows.shared` reads the shared chunks in.
_SHARED_READERS = 16


#: The input chunks handed to a window, by their first row: each plane's rows of it.
_Handed = Mapping[int, Mapping[str, np.ndarray]]


@dataclass(frozen=True)
class _OverflowWork(OpensOnce):
    """One window of the Overflow proof, in whichever process runs it (`banded_pass`)."""

    source: str
    staged: str
    increment: str | None
    layout: _Layout
    mapped: np.ndarray
    increment_map: np.ndarray | None
    kept_ids: tuple[str, ...]
    added_ids: tuple[str, ...]
    half: float
    #: Each release's per-variant arrays, read once, here, and inherited by the workers.
    held: Mapping[str, Mapping[str, np.ndarray]]
    #: The input chunks two windows read, read once, here, and inherited (`_Windows`).
    handed: Mapping[str, _Handed] = field(default_factory=dict)

    @classmethod
    def of(cls, plan: SplicePlan, staged: Path) -> _OverflowWork:
        from opengwasdb.layouts.hybrid.splice_proof import _se_half_step

        kept = np.asarray(plan.analysis_map.kept, dtype=np.int64)
        paths = {"source": plan.source, "staged": staged,
                 **({} if plan.add is None else {"increment": Path(plan.add.path)})}
        layout = _laid_out(paths, kept, plan.n_kept)
        return cls(
            source=str(plan.source), staged=str(staged),
            increment=None if plan.add is None else str(plan.add.path), layout=layout,
            mapped=np.asarray(plan.shared_map.old_to_new),
            increment_map=None if plan.increment_map is None else np.asarray(plan.increment_map),
            kept_ids=tuple(plan.analysis_ids[int(old)] for old in kept),
            added_ids=tuple(plan.added_ids),
            half=_se_half_step(plan.source) if plan.add is not None else 0.0,
            held={name: _per_variant(p) for name, p in paths.items()},
        )

    def paths(self) -> dict[str, str]:
        return {"source": self.source, "staged": self.staged,
                **({} if self.increment is None else {"increment": self.increment})}

    def _open(self) -> dict[str, _Sequence]:
        return {name: _Sequence(path, self.held[name], self.layout)
                for name, path in self.paths().items()}

    def extra(self, side: str) -> tuple[str, ...]:
        """The planes beyond `_PLANES` a window decodes of input ``side``: the
        Increment's exact `se` where it carries them (#355)."""
        return (SE_EXACT,) if side == "increment" and self.half else ()

    def band(self, a: int, b: int, runs: Mapping[str, Run] | None = None) -> _Result:
        """Window ``[a, b)``'s differences: which plane of which spliced Analysis. Its
        kept rows are compared with SOURCE's, its added ones with the Increment's, each
        input read as the window's `spans`, the chunks it shares with another window
        taken from `handed`."""
        opened = self.opened(self._open)
        runs, handed = runs or {}, self.handed
        k, rows = self.layout.rows(a, b)
        keep = ~np.isin(k, list(self.layout.unequal()))
        k, rows, ordinals = k[keep], rows[keep], np.arange(a, b, dtype=np.int64)[keep]
        if not len(rows):
            return _Result()
        mine = _picked(opened["staged"].decode(a, b, runs.get("staged")), ordinals - a)
        spans = self.layout.spans(a, b)
        added = k >= self.layout.n_kept
        found = _Result()
        if not added.all():
            theirs = _mapped(opened["source"], rows[~added], spans["source"],
                             runs.get("source"), handed=handed.get("source"))
            found.kept = _kept_differs(theirs, _picked(mine, ~added), self.mapped, k[~added])
        if added.any():
            theirs = _mapped(opened["increment"], rows[added], spans["increment"],
                             runs.get("increment"), self.extra("increment"),
                             handed.get("increment"))
            ours = _picked(mine, added)
            found.added = _added_differs(theirs, ours, self, k[added])
            found.eaf = self._eaf_differs(theirs, ours, opened["staged"], ordinals[added], runs)
        return found

    def _eaf_differs(self, theirs: Mapping[str, np.ndarray], mine: Mapping[str, np.ndarray],
                     staged: _Sequence, ordinals: np.ndarray,
                     runs: Mapping[str, Run]) -> tuple[int, bool] | None:
        """The first added row whose stored `eaf` is not coded from the Increment's exact
        value, by its spliced ordinal, and whether the spliced release holds no `eaf`
        while the Increment holds a frequency; None where every row holds it."""
        values = theirs.get("raw:eaf")
        values = (np.full(len(ordinals), np.nan, np.float32) if values is None
                  else values.astype(np.float32))
        codes = mine.get("raw:eaf")
        if codes is None:
            return (int(ordinals[0]), True) if np.isfinite(values).any() else None
        if not staged.encoding.eaf.is_residual:
            bad = bytes_differ(values, codes.astype(np.float32))
        else:
            baseline = staged.baseline_at(mine["raw:variant_index"])
            exceptions = np.full(len(codes), np.nan, np.float32)
            excepted = codes.astype(np.int64) == EAF_EXCEPTION
            if excepted.any():
                run = runs.get("staged") or (np.empty(0, np.int64), np.empty(0, np.float32))
                exceptions[excepted] = exception_values(*run, ordinals[excepted])
            bad = coded_cells_differ(values, codes, baseline, float(staged.encoding.eaf.step),
                                     exceptions)
        first = np.flatnonzero(bad)[:1]
        return (int(ordinals[first[0]]), False) if len(first) else None


def _laid_out(paths: Mapping[str, Path], kept: np.ndarray, n_kept: int) -> _Layout:
    """The releases' Overflow segments and inner chunks of rows, as a `_Layout`."""
    offsets, chunks = {}, {}
    for name, path in paths.items():
        group = release_arrays(path)["ragged"]
        offsets[name] = np.asarray(group["offsets"][:], np.int64)
        chunks[name] = int(inner_chunk_of(group["variant_index"])[0])
    return _Layout(offsets["staged"], offsets["source"], offsets.get("increment"), kept,
                   n_kept, chunks.pop("staged"), chunks)


@dataclass
class _Result:
    """A window's findings: (spliced Analysis, plane) pairs that differ, kept or added,
    and its first added `eaf` difference (`_OverflowWork._eaf_differs`)."""

    kept: set[tuple[int, str]] = field(default_factory=set)
    added: set[tuple[int, str]] = field(default_factory=set)
    eaf: tuple[int, bool] | None = None


def _picked(decoded: Mapping[str, np.ndarray], at: np.ndarray) -> dict[str, np.ndarray]:
    """Rows ``at`` of each decoded plane."""
    return {name: values[at] for name, values in decoded.items()}


def _mapped(sequence: _Sequence, rows: np.ndarray, spans: np.ndarray, run: Run | None,
            extra: Iterable[str] = (), handed: _Handed | None = None) -> dict[str, np.ndarray]:
    """An input's rows ``rows``, read as the runs ``spans`` that hold them (`_Layout.spans`),
    each decoded once, the chunks ``handed`` taken from it."""
    parts = [sequence.decode(int(lo), int(hi), run, extra, handed) for lo, hi in spans]
    decoded = parts[0] if len(parts) == 1 else {
        name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    base = np.concatenate(([0], np.cumsum(spans[:, 1] - spans[:, 0])[:-1]))
    at = np.searchsorted(spans[:, 0], rows, side="right") - 1
    return _picked(decoded, base[at] + rows - spans[at, 0])


def _kept_differs(theirs: Mapping[str, np.ndarray], mine: Mapping[str, np.ndarray],
                  mapped: np.ndarray, k: np.ndarray) -> set[tuple[int, str]]:
    """The kept Analyses whose rows of the window differ from SOURCE's, by plane: each
    row's stored bytes (`n` NaN-equal), its variant mapped through `shared_map`."""
    found: set[tuple[int, str]] = set()
    for name in _KEPT_PLANES:
        want, got = theirs[name], mine[name]
        if name == "variant_index":
            want = mapped[want].astype(got.dtype)
        if name == "n":
            bad = ~((want == got) | (np.isnan(want) & np.isnan(got)))
        else:
            bad = _bytes_unequal(want, got)
        found.update((int(a), name) for a in np.unique(k[bad]).tolist())
    return found


def _added_differs(theirs: Mapping[str, np.ndarray], mine: Mapping[str, np.ndarray],
                   work: _OverflowWork, k: np.ndarray) -> set[tuple[int, str]]:
    """The added Analyses whose rows of the window differ from the Increment's: the
    variants through the Increment's map, `z`, `se` (its exact SEs where it carries them,
    #355) and the status, as `cells_differ` holds them."""
    assert work.increment_map is not None
    found: set[tuple[int, str]] = set()
    for name in _ADDED_PLANES:
        got = mine[name]
        if name == "variant_index":
            bad = _bytes_unequal(work.increment_map[theirs[name]].astype(got.dtype), got)
        else:
            ours = theirs[f"raw:{SE_EXACT}"] if name == "se" and work.half else theirs[name]
            bad = np.asarray(cells_differ(name, ours, got, work.half))
        found.update((int(a), name) for a in np.unique(k[bad]).tolist())
    return found


def _bytes_unequal(want: np.ndarray, got: np.ndarray) -> np.ndarray:
    """Which rows' stored bytes differ."""
    if want.dtype != got.dtype:
        return np.ones(len(got), dtype=bool)
    bits = f"u{want.dtype.itemsize}"
    return np.asarray(want.view(bits) != got.view(bits))


class _Found:
    """The windows' findings, gathered in the parent and named per Analysis, in order."""

    def __init__(self, unequal: Iterable[int], n_kept: int) -> None:
        self.unequal = set(unequal)
        self.n_kept = n_kept
        self.kept_found: set[tuple[int, str]] = set()
        self.added_found: set[tuple[int, str]] = set()
        self.first_eaf: tuple[int, bool] | None = None

    def add(self, result: _Result) -> None:
        self.kept_found |= result.kept
        self.added_found |= result.added
        if result.eaf is not None and (self.first_eaf is None or result.eaf < self.first_eaf):
            self.first_eaf = result.eaf

    def kept(self, ids: tuple[str, ...]) -> list[str]:
        """Each kept Analysis's differing planes, in Analysis and plane order; one whose
        segment is not as long as SOURCE's differs on every plane."""
        found = []
        for k, aid in enumerate(ids):
            for name in _KEPT_PLANES:
                if k in self.unequal or (k, name) in self.kept_found:
                    found.append(f"Overflow {name} of {aid}: its segment differs from the "
                                 "source's" if name != "n" else
                                 f"Overflow n of {aid}: its segment's N differs from the source's")
        return found

    def added(self, ids: tuple[str, ...]) -> list[str]:
        """Each added Analysis's differences; its variants differing, those alone."""
        found = []
        for j, aid in enumerate(ids):
            k = self.n_kept + j
            if k in self.unequal or (k, "variant_index") in self.added_found:
                found.append(f"Overflow variant_index of added {aid}: not the Increment's segment")
                continue
            found.extend(f"Overflow {name} of added {aid}: its segment differs from the "
                         "Increment's" for name in _ADDED_PLANES[1:]
                         if (k, name) in self.added_found)
        return found

    def eaf(self, work: _OverflowWork) -> list[str]:
        """The first added `eaf` code not coded from the Increment's value, or the
        spliced release holding no `eaf` while the Increment holds a frequency."""
        if self.first_eaf is None:
            return []
        ordinal, unheld = self.first_eaf
        if unheld:
            return ["Overflow eaf: the Increment's frequencies are not held"]
        segment = int(np.searchsorted(work.layout.staged, ordinal, side="right") - 1)
        return [f"Overflow eaf of added {work.added_ids[segment - work.layout.n_kept]} at "
                f"ordinal {ordinal}: not coded from the Increment's value"]


def _per_variant(path: Path) -> dict[str, np.ndarray]:
    """A release's Overflow per-variant arrays its EAF decode gathers, read whole, once."""
    group = release_arrays(path)["ragged"]
    return {name: np.asarray(group[name][:], dtype=np.float32)
            for name in ("eaf_baseline", "eaf_reference") if name in group}


class _HeldGather:
    """A per-variant array held whole, read as a plane gathers it (`[a:b]`, `.oindex`)."""

    def __init__(self, values: np.ndarray) -> None:
        self.values = values
        self.shape = values.shape
        self.oindex = values

    def __getitem__(self, key: Any) -> np.ndarray:
        return np.asarray(self.values[key])


class _Sequence:
    """One release's Overflow as a process opened it: its planes, and its decode."""

    def __init__(self, path: str, held: Mapping[str, np.ndarray], layout: _Layout) -> None:
        group = release_arrays(Path(path))["ragged"]
        self.group, self.path = group, path
        self.encoding = open_store(Path(path)).manifest.encoding
        self.rows = int(group["variant_index"].shape[0])
        self.offsets = np.asarray(group["offsets"][:], dtype=np.int64)
        self.held = {name: _HeldGather(values) for name, values in held.items()}
        self.z_codec = StoreCodec(self.encoding, z_overflow=held_table(ZOverflowTable, group))
        self.windowed = EafExceptionTable.open(group)
        names = [*_PLANES, *(n for n in (SE_EXACT,) if n in group)]
        self.arrays = {name: group[name] for name in names if name in group}
        self.side = {name: group[name] for name in
                     ("se_coefficients", "se_exception_index", "se_exception_value")
                     if name in group}

    def baseline_at(self, variants: np.ndarray) -> np.ndarray:
        baseline = self.held.get("eaf_baseline")
        if baseline is None:
            return np.full(len(variants), np.nan, np.float32)
        return baseline.values[np.asarray(variants, dtype=np.int64)]

    def decode(self, lo: int, hi: int, run: Run | None, extra: Iterable[str] = (),
               handed: _Handed | None = None) -> dict[str, np.ndarray]:
        """Rows ``[lo, hi)``, each plane read once and decoded as the Store Reader's
        `CsrReader.read` decodes them, and the raw `variant_index`, `eaf` and ``extra``;
        the rows of a chunk ``handed`` holds are taken from it, not read."""
        from ogquery.encoding.codec import positions_flat

        wanted = {*_PLANES, *extra}
        raw = {name: _rows_of(array, name, lo, hi, handed or {})
               for name, array in self.arrays.items() if name in wanted}
        eaf, se = self._eaf_se(raw, lo, hi, run)
        z = np.asarray(self.z_codec.decode_z(raw["z"], positions=positions_flat(lo)), np.float32)
        n = (self.z_codec.decode_n(raw["n"]) if "n" in raw and self.encoding.n is not None
             else np.full(hi - lo, np.nan))
        variants = raw["variant_index"].astype(np.int32)
        return {"variant_index": variants, "z": z, "se": se, "eaf": eaf,
                "status": self._state(z, se, variants, lo, hi),
                "n": np.asarray(n, dtype=np.float64),
                **{f"raw:{name}": raw[name] for name in ("variant_index", "eaf", *extra)
                   if name in raw}}

    def _eaf_se(self, raw: Mapping[str, np.ndarray], lo: int, hi: int,
                run: Run | None) -> tuple[np.ndarray, np.ndarray]:
        """Rows ``[lo, hi)``'s `eaf` and `se`, decoded by the Store Reader's planes from the
        codes held, the baseline gathered from the held per-variant arrays."""
        from ogquery.encoding.planes import RaggedEafPlane, RaggedSePlane

        windows = {name: RowWindow(values, lo, (self.rows,)) for name, values in raw.items()}
        table = _run_table(run, self.windowed)
        eaf_plane = RaggedEafPlane(
            windows.get("eaf"), StoreCodec(self.encoding, eaf_exceptions=table),
            windows["variant_index"], baseline=self.held.get("eaf_baseline"),
            reference=self.held.get("eaf_reference"), group=self.group)
        eaf = np.asarray(eaf_plane.read_slice(lo, hi).values, np.float32)
        se = RaggedSePlane({**self.side, "se": windows["se"], "offsets": self.offsets,
                            "variant_index": windows["variant_index"]},
                           self.encoding, eaf_plane).slice(lo, hi, eaf=eaf)
        return eaf, np.asarray(se, np.float32)

    def _state(self, z: np.ndarray, se: np.ndarray, variants: np.ndarray, lo: int,
               hi: int) -> np.ndarray:
        """Each row's status, as the read classifies it; a row §15 forbids is refused, as
        the read refuses it (`InvalidAssociations`)."""
        from ogquery.associations.record import InvalidAssociations, State, classify

        state = classify(z, se, None)
        if np.any(state > State.IMPUTED):
            analysis = np.searchsorted(self.offsets[1:], np.arange(lo, hi), side="right")
            raise InvalidAssociations(f"Ragged Overflow of {self.path}", variants, analysis,
                                      state)
        return np.asarray(state)


def _rows_of(array: Any, name: str, lo: int, hi: int, handed: _Handed) -> np.ndarray:
    """Rows ``[lo, hi)`` of plane ``name``: those of a chunk ``handed`` holds from it, the
    rest read, each stretch between them in one read."""
    parts = [np.asarray(array[at:end]) if start is None
             else np.asarray(handed[start][name][at - start:end - start])
             for at, end, start in _stretches(lo, hi, handed, name)]
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _stretches(lo: int, hi: int, handed: _Handed,
               name: str) -> list[tuple[int, int, int | None]]:
    """``[lo, hi)`` as stretches ``(at, end, start)``: of the chunk ``handed`` holds from
    row ``start``, or (``start`` None) to be read."""
    stretches: list[tuple[int, int, int | None]] = []
    at = lo
    for start in sorted(handed):
        end = min(hi, start + len(handed[start][name]))
        if end <= at or start >= hi:
            continue
        if start > at:
            stretches.append((at, start, None))
        stretches.append((max(at, start), end, start))
        at = end
    return [*stretches, *([(at, hi, None)] if at < hi or not stretches else [])]


def _run_table(run: Run | None, windowed: Any) -> Any:
    """The window's run of the EAF exception table, held, where it is sorted and unique;
    else the table on disk."""
    if run is not None:
        try:
            return EafExceptionTable(index=run[0], value=run[1])
        except ValueError:
            pass
    return windowed
