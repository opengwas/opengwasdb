"""Splice's Overflow cell proof (ADR 0112 §8b) on the banded pass (#599): every kept
Overflow segment reads as SOURCE's, its variants through `shared_map`, and every added one
as the Increment's, read through the Store Reader's association reader as a query reads
them, spans of Analyses at a time across the workers (`store.banded_pass`).

A span is consecutive Analyses of one input, at most `SPAN_ROWS` rows unless one Analysis
holds more, read with its image in the spliced release as one run of each plane
(`CsrReader.read` of an `analyses` span). Before #599 each Analysis was read alone, twice,
in one process, and each read gathered the whole per-variant `eaf_baseline` again: about
45 minutes on OGS-00011 (`reports/perfaudit.md`, row 12), now once a span. The comparisons
and their messages are the per-Analysis ones, in Analysis order.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from opengwasdb.layouts.hybrid.splice_cells import cells_differ
from opengwasdb.store.arrays import SE_EXACT
from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.guard import CellSpaces
from opengwasdb.store_reader.manifest import release_spaces
from opengwasdb.store_reader.release import release_arrays

if TYPE_CHECKING:
    from opengwasdb.layouts.hybrid.splice import SplicePlan

__all__ = ["SPAN_ROWS", "OverflowProof", "prove_overflow_cells"]

#: The most Overflow rows of one input a span holds, unless one Analysis holds more: with
#: its image, about 60 bytes a row decoded on each side, so ~0.5 GB a worker.
SPAN_ROWS = 4_000_000

#: Decoded bytes a span's row costs a worker: both sides' `variant_index` (8), `z`, `se`,
#: `eaf` (4 each), status (1) and `n` (8), with the decode's temporaries.
_ROW_BYTES = 64


@dataclass(frozen=True)
class OverflowProof:
    """The Overflow cell proof's differences: the kept segments', the added ones'."""

    kept: list[str]
    added: list[str]


def prove_overflow_cells(
    plan: SplicePlan, staged: Path, spaces: CellSpaces, n_workers: int = 1
) -> OverflowProof:
    """§8b's Overflow cell proof of ``staged`` (module docstring), on ``n_workers``. An
    old index is read in SOURCE's spaces and its image in the spliced release's (`spaces`),
    so a reader of the wrong release refuses rather than answers (ogquery#13)."""
    kept = np.asarray(plan.analysis_map.kept, dtype=np.int64)
    source = _offsets(plan.source)
    spans = [(KEPT, a, b, int(source[kept[b - 1] + 1] - source[kept[a]]))
             for a, b in _spans(kept, source)]
    if plan.add is not None:
        added, offsets = np.arange(len(plan.added_ids), dtype=np.int64), _offsets(plan.add.path)
        spans += [(ADDED, a, b, int(offsets[b] - offsets[a])) for a, b in _spans(added, offsets)]
    if not spans:
        return OverflowProof([], [])
    work = _OverflowWork.of(plan, staged, spaces)
    widest = max(rows for *_, rows in spans)
    found: dict[str, list[str]] = {KEPT: [], ADDED: []}
    for side, differences in banded_pass(
        work, [(_SIDES.index(side) * _SIDE_STEP + a, b) for side, a, b, _ in spans], n_workers,
        what="the splice's Overflow cell proof", band_bytes=2 * _ROW_BYTES * widest,
    ):
        found[side].extend(differences)
    return OverflowProof(found[KEPT], found[ADDED])


KEPT, ADDED = "kept", "added"
_SIDES = (KEPT, ADDED)
#: A span's first index is offset by its side's (`_SIDES`) multiple of this, so a band of
#: the pass, two integers, names the side too.
_SIDE_STEP = 1 << 40


def _offsets(release: Path) -> np.ndarray:
    return np.asarray(release_arrays(release)["ragged"]["offsets"][:], dtype=np.int64)


def _spans(analyses: np.ndarray, offsets: np.ndarray) -> list[tuple[int, int]]:
    """``analyses`` (ascending input indices) cut into spans ``[first, stop)`` of their
    positions: consecutive input indices only, at most `SPAN_ROWS` rows unless one
    Analysis holds more."""
    spans: list[tuple[int, int]] = []
    first = 0
    for k in range(1, len(analyses) + 1):
        if k < len(analyses):
            a, b = int(analyses[first]), int(analyses[k])
            joined = b == int(analyses[k - 1]) + 1
            if joined and int(offsets[b + 1] - offsets[a]) <= SPAN_ROWS:
                continue
        spans.append((first, k))
        first = k
    return spans


@dataclass(frozen=True)
class _OverflowWork(OpensOnce):
    """One span of the Overflow proof, in whichever process runs it (`banded_pass`)."""

    source: str
    staged: str
    increment: str | None
    kept: np.ndarray
    mapped: np.ndarray
    increment_map: np.ndarray | None
    kept_ids: tuple[str, ...]
    added_ids: tuple[str, ...]
    n_kept: int
    half: float
    source_spaces: CellSpaces
    spaces: CellSpaces

    @classmethod
    def of(cls, plan: SplicePlan, staged: Path, spaces: CellSpaces) -> _OverflowWork:
        from opengwasdb.layouts.hybrid.splice_proof import _se_half_step

        kept = np.asarray(plan.analysis_map.kept, dtype=np.int64)
        return cls(
            source=str(plan.source), staged=str(staged),
            increment=None if plan.add is None else str(plan.add.path),
            kept=kept, mapped=np.asarray(plan.shared_map.old_to_new),
            increment_map=None if plan.increment_map is None else np.asarray(plan.increment_map),
            kept_ids=tuple(plan.analysis_ids[int(old)] for old in kept),
            added_ids=tuple(plan.added_ids), n_kept=plan.n_kept,
            half=_se_half_step(plan.source) if plan.add is not None else 0.0,
            source_spaces=plan.source_spaces, spaces=spaces,
        )

    def _open(self) -> dict[str, Any]:
        opened: dict[str, Any] = {"source": _reader(self.source), "staged": _reader(self.staged)}
        if self.increment is not None:
            opened["increment"] = _reader(self.increment)
            opened["own"] = release_spaces(Path(self.increment))
            ragged = release_arrays(Path(self.increment))["ragged"]
            opened["exact"] = ragged[SE_EXACT] if self.half else None
            opened["offsets"] = np.asarray(ragged["offsets"][:], dtype=np.int64)
        return opened

    def band(self, first: int, stop: int) -> tuple[str, list[str]]:
        """One span's differences: (its side, the differences in Analysis order)."""
        from ogquery.associations.cells import Cells

        side = _SIDES[first // _SIDE_STEP]
        first -= _SIDES.index(side) * _SIDE_STEP
        opened = self.opened(self._open)
        if side == KEPT:
            old = self.kept[first:stop]
            want = opened["source"].read(Cells.analyses(int(old[0]), int(old[-1]) + 1),
                                         expect_spaces=self.source_spaces)
            got = opened["staged"].read(Cells.analyses(first, stop), expect_spaces=self.spaces)
            n = stop - first
            return side, list(self._kept(_cut(want, int(old[0]), n), _cut(got, first, n), first))
        want = opened["increment"].read(Cells.analyses(first, stop), expect_spaces=opened["own"])
        got = opened["staged"].read(Cells.analyses(self.n_kept + first, self.n_kept + stop),
                                    expect_spaces=self.spaces)
        n = stop - first
        return side, list(self._added(_cut(want, first, n), _cut(got, self.n_kept + first, n),
                                      first, opened))

    def _kept(self, theirs: list[dict[str, np.ndarray]], mine: list[dict[str, np.ndarray]],
              first: int) -> Iterator[str]:
        """Each kept Analysis's segment against SOURCE's (the per-Analysis rules)."""
        for k, (w, g) in enumerate(zip(theirs, mine, strict=True)):
            aid = self.kept_ids[first + k]
            vi = self.mapped[np.asarray(w["variant_index"])].astype(g["variant_index"].dtype)
            if not _same(vi, g["variant_index"]):
                yield f"Overflow variant_index of {aid}: its segment differs from the source's"
            for name in ("z", "se", "eaf", "status"):
                if not _same(w[name], g[name]):
                    yield f"Overflow {name} of {aid}: its segment differs from the source's"
            if not np.array_equal(w["n"], g["n"], equal_nan=True):
                yield f"Overflow n of {aid}: its segment's N differs from the source's"

    def _added(self, theirs: list[dict[str, np.ndarray]], mine: list[dict[str, np.ndarray]],
               first: int, opened: dict[str, Any]) -> Iterator[str]:
        """Each added Analysis's segment against the Increment's: `z`, `se` and the status
        exactly, `se` against its exact SEs where it carries them (#355)."""
        assert self.increment_map is not None
        offsets, exact = opened["offsets"], opened["exact"]
        for k, (w, g) in enumerate(zip(theirs, mine, strict=True)):
            j = first + k
            aid = self.added_ids[j]
            vi = self.increment_map[w["variant_index"]].astype(g["variant_index"].dtype)
            if not _same(vi, g["variant_index"]):
                yield f"Overflow variant_index of added {aid}: not the Increment's segment"
                continue
            held = None if exact is None else np.asarray(exact[offsets[j]:offsets[j + 1]])
            for name in ("z", "se", "status"):
                ours = held if name == "se" and held is not None else w[name]
                if cells_differ(name, ours, g[name], self.half).any():
                    yield (f"Overflow {name} of added {aid}: its segment differs from the "
                           "Increment's")


def _reader(release: str) -> Any:
    """A Hybrid's Overflow, read as the query facade reads it: observed by construction,
    so with no imputed mask (ADR 0026)."""
    from ogquery.associations.csr import CsrReader

    path = Path(release)
    return CsrReader.open(path, open_store(path).manifest.encoding,
                          source=f"Ragged Overflow of {path}", requires_mask=False)


def _cut(found: Any, first: int, n_analyses: int) -> list[dict[str, np.ndarray]]:
    """A span's read, of the ``n_analyses`` from ``first``, cut into their segments, in
    order, each plane as read; `n` NaN where none is stored, a release without an `n`
    plane holding none (#587)."""
    planes = {name: np.asarray(getattr(found, name))
              for name in ("variant_index", "z", "se", "eaf", "status")}
    n = getattr(found, "n", None)
    planes["n"] = (np.full(len(planes["z"]), np.nan) if n is None
                   else np.asarray(n, dtype=np.float64))
    analysis = np.asarray(found.analysis_index, dtype=np.int64)
    bounds = np.searchsorted(analysis, first + np.arange(n_analyses + 1), side="left")
    return [{name: values[bounds[k]:bounds[k + 1]] for name, values in planes.items()}
            for k in range(n_analyses)]


def _same(want: np.ndarray, got: np.ndarray) -> bool:
    return want.shape == got.shape and want.tobytes() == got.tobytes()
