"""Splice's Dense cell proof (ADR 0112 §8b) in one banded pass (#599): every kept column of
every Dense plane decodes to SOURCE's, every added column holds the Increment's, and every
kept `n` grid column holds SOURCE's codes, from one read of each plane of the three
releases, a band of rows at a time, across the workers (`store.banded_pass`).

A band reads each release's planes once, as codes, and decodes them from those codes
(`RowWindow`): the `eaf` decode takes the band's imputed mask from the read the mask
comparison holds, a residual `se` decode the band's decoded `eaf`, and the added
comparison the spliced release's band the kept one read. Before #599 the kept and added
comparisons each read the spliced planes, the mask was read twice, and both ran in one
process (OGS-00011 projected 5 h; the audit's floor is 3 min).

A difference is named as it was: the first cell of each plane in each stored shard of rows
(`SOURCE`'s mask shard for a kept cell, by its row in the shard; the Increment's for an
added one, by its row; the spliced `n` grid's for N, the first shard alone). A band never
spans two shards (`grid_bands`' cuts), and the parent keeps each shard's first.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from opengwasdb.encoding.banding import BYTES_PER_CELL
from opengwasdb.encoding.codec import StoreCodec, coded_cells_differ, decoded_se_differs
from opengwasdb.splice.sample_size import KeptGrid, kept_grid
from opengwasdb.store.arrays import SE_EXACT, mask_plane
from opengwasdb.store.banded_pass import OpensOnce, RowWindow, banded_pass, grid_bands
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.encoding.codec import (
    EafExceptionTable,
    SeExceptionTable,
    ZOverflowTable,
)
from opengwasdb.store_reader.encoding.plan import EAF_EXCEPTION, N_GRID_ARRAY
from opengwasdb.store_reader.release import release_arrays

if TYPE_CHECKING:
    from opengwasdb.splice.release import SplicePlan

__all__ = ["CellProof", "Run", "TableRuns", "bytes_differ", "cells_differ", "held_table",
           "prove_cells"]


@dataclass(frozen=True)
class CellProof:
    """The Dense cell proof's findings: the kept differences (each plane's, then N's), the
    added ones, and the cells compared."""

    kept: list[str]
    added: list[str]
    cells: int


def prove_cells(plan: SplicePlan, staged: Path, n_workers: int = 1) -> CellProof:
    """§8b's Dense cell proof of ``staged`` (module docstring), on ``n_workers``."""
    grid_problems, grid = kept_grid(plan, staged)
    rows = _rows(plan, staged)
    if isinstance(rows, str):
        return CellProof([rows, *grid_problems], [], 0)
    work = _CellWork.of(plan, staged, grid, rows)
    bands = grid_bands(rows, work.width, work.row_chunk, cuts=work.cuts)
    height = max((r1 - r0 for r0, r1 in bands), default=0)
    found = _Findings()
    for band in banded_pass(work, bands, n_workers, what="the splice's Dense cell proof",
                            band_bytes=BYTES_PER_CELL * height * work.width,
                            attach=TableRuns(work.paths()).take):
        found.add(band)
    n_added = len(plan.added_ids)
    cells = rows * plan.n_kept + (rows * n_added if plan.add is not None else 0)
    return CellProof([*found.kept(work), *grid_problems, *found.grid(work)],
                     found.added(), cells)


def _rows(plan: SplicePlan, staged: Path) -> int | str:
    """The Dense rows every release holds (the build's axis, §2), or why they do not."""
    held = {"SOURCE": plan.source, "the spliced release": staged}
    if plan.add is not None:
        held["the Increment"] = Path(plan.add.path)
    rows = {name: int(release_arrays(plan.grid(path))["z"].shape[0])
            for name, path in held.items()}
    if len(set(rows.values())) != 1:
        return f"Dense: the grids hold {rows} rows"
    return rows["SOURCE"]


class TableRuns:
    """Each grid's EAF exception table (``paths``, each a grid's own), streamed once in the
    parent, in row order, by validation's `TablePages`: each band is handed the run of
    entries its rows can name, and no worker looks the table up (#599 fix round 1; a
    windowed lookup bisected the 2.02e9-entry table on each band, 13 inner chunks, for the
    decode and again for the added check, ~25 MB a band on OGS-00011). ``ragged`` streams
    the Overflow's tables, of releases, whose positions are rows of the sequence, not cells of
    a grid."""

    def __init__(self, paths: Mapping[str, str], *, ragged: bool = False) -> None:
        from opengwasdb.validation.scans import TablePages

        self.pages: dict[str, tuple[Any, int]] = {}
        for name, path in paths.items():
            held = release_arrays(Path(path))
            group = held["ragged"] if ragged else held
            if EafExceptionTable.index_name in group and EafExceptionTable.value_name in group:
                width = 1 if ragged else int(group["z"].shape[1])
                self.pages[name] = (TablePages(group, EafExceptionTable), width)

    def take(self, r0: int, r1: int) -> tuple[dict[str, Run]]:
        """The entries of each grid's table at a cell of rows ``[r0, r1)``: those below the
        band's end that no band before it took (bands are handed out in row order)."""
        return self.take_rows({name: r1 for name in self.pages})

    def take_rows(self, untils: Mapping[str, int]) -> tuple[dict[str, Run]]:
        """The entries of each named table below its row in ``untils`` that no band before
        took."""
        return ({name: pages.take(untils[name] * width)
                 for name, (pages, width) in self.pages.items() if name in untils},)


#: A band's run of an exact table: its positions and values (`TableRuns.take`).
Run = tuple[np.ndarray, np.ndarray]


class _Grid:
    """One release's Dense grid as a process opened it: the arrays a band reads, and the
    codecs it decodes them with."""

    def __init__(self, path: str) -> None:
        group = release_arrays(Path(path))
        encoding = open_store(Path(path)).manifest.encoding
        self.group, self.encoding = group, encoding
        self.mask = mask_plane(group)
        self.shape = (int(group["z"].shape[0]), int(group["z"].shape[1]))
        self.z_codec = StoreCodec(encoding, z_overflow=held_table(ZOverflowTable, group))
        self.se_codec = StoreCodec(encoding, se_exceptions=held_table(SeExceptionTable, group))
        self.windowed = EafExceptionTable.open(group)
        self.eaf_table: Any = self.windowed
        self.coefficients = (np.asarray(group["se_coefficients"][:], dtype=np.float32)
                             if encoding.se.is_residual else None)
        names = ["z", "se", "eaf", self.mask, "eaf_baseline", "eaf_reference"]
        self.arrays = {name: group[name] for name in names if name and name in group}
        self._extra: dict[str, Any] = {}

    def read(self, r0: int, r1: int, extra: Iterable[str] = (),
             run: Run | None = None) -> dict[str, np.ndarray]:
        """Rows ``[r0, r1)``: each plane decoded as the query facade decodes it (`z`, `se`,
        `eaf`) and the mask as stored, from one read of each, and the raw `eaf` codes and
        any ``extra`` arrays as stored. With ``run``, the band's entries of the EAF
        exception table (`TableRuns`), the decode and `eaf_table` look them up there."""
        raw = self._raw(r0, r1, extra)
        held = {name: RowWindow(values, r0, self.shape if values.ndim == 2 else (self.shape[0],))
                for name, values in raw.items()}
        self.eaf_table = _Resolved(self._run_table(run))
        decoded = self._decoded(held, r0, r1)
        if self.mask is not None:
            decoded[self.mask] = raw[self.mask]
        return {**{f"raw:{name}": values for name, values in raw.items()}, **decoded}

    def _run_table(self, run: Run | None) -> Any:
        """The table this band's lookups go to: its run, held, where it was handed one that
        is sorted and unique; else the table on disk, which names the defect as before."""
        if run is not None:
            try:
                return EafExceptionTable(index=run[0], value=run[1])
            except ValueError:
                pass
        return self.windowed

    def _raw(self, r0: int, r1: int, extra: Iterable[str]) -> dict[str, np.ndarray]:
        """Rows ``[r0, r1)`` of each array the band reads, as stored, one read each."""
        raw = {name: np.asarray(array[r0:r1]) for name, array in self.arrays.items()}
        for name in extra:
            if name not in self._extra:
                self._extra[name] = self.group[name]
            raw[name] = np.asarray(self._extra[name][r0:r1])
        return raw

    def _decoded(self, held: Mapping[str, RowWindow], r0: int, r1: int) -> dict[str, Any]:
        """`z`, `se` and `eaf` of rows ``[r0, r1)`` decoded from the codes ``held``."""
        from ogquery.encoding.planes import DenseEafPlane, DenseSePlane, DenseZPlane

        eaf_codec = StoreCodec(self.encoding, eaf_exceptions=self.eaf_table)
        eaf = DenseEafPlane(
            held.get("eaf"), eaf_codec, baseline=held.get("eaf_baseline"),
            reference=held.get("eaf_reference"),
            imputed=None if self.mask is None else held[self.mask], group=self.group,
            scored=self.mask == "r2_pred",
        ).band(r0, r1)
        se = DenseSePlane(held["se"], self.se_codec, None, self.coefficients, self.group).band(
            r0, r1, eaf=eaf if self.encoding.se.is_residual else None)
        return {"z": DenseZPlane(held["z"], self.z_codec).band(r0, r1), "se": se, "eaf": eaf}

    @property
    def planes(self) -> list[str]:
        """The planes compared, in the proof's order: `z`, `se`, `eaf`, then the mask."""
        return ["z", "se", "eaf", *([self.mask] if self.mask else [])]


@dataclass(frozen=True)
class _CellWork(OpensOnce):
    """One band of the cell proof, in whichever process runs it (`banded_pass`)."""

    #: The grids themselves (`SplicePlan.grid`), never the releases that hold them.
    source: str
    staged: str
    increment: str | None
    kept: np.ndarray
    kept_ids: tuple[str, ...]
    added_ids: tuple[str, ...]
    #: The stored shard heights differences are named by: SOURCE's mask's, the
    #: Increment's mask's.
    kept_rows: int
    added_rows: int
    #: Half the release's `se` step in log, 0 for an exact plane (ruling 10).
    half: float
    grid: KeptGrid | None
    n_rows: int
    width: int
    row_chunk: int
    cuts: tuple[int, ...] = field(default=())

    @classmethod
    def of(cls, plan: SplicePlan, staged: Path, grid: KeptGrid | None, rows: int) -> _CellWork:
        increment = None if plan.add is None else Path(plan.add.path)
        grids = [release_arrays(plan.grid(path)) for path in (plan.source, staged, increment)
                 if path is not None]
        kept_rows, added_rows, cuts = _cuts(grids, grid)
        se = open_store(plan.source).manifest.encoding.se
        width = sum(int(g["z"].shape[1]) for g in grids)
        return cls(
            source=str(plan.grid(plan.source)), staged=str(plan.grid(staged)),
            increment=None if increment is None else str(plan.grid(increment)),
            kept=np.asarray(plan.analysis_map.kept, dtype=np.int64),
            kept_ids=tuple(plan.kept_ids), added_ids=tuple(plan.added_ids),
            kept_rows=kept_rows, added_rows=added_rows,
            half=float(se.step) / 2.0 if se.is_residual else 0.0, grid=grid, n_rows=rows,
            width=width,
            row_chunk=inner_chunk_of(grids[1]["z"])[0], cuts=cuts,
        )

    def paths(self) -> dict[str, str]:
        """Each grid the band reads, by the name `_open` holds it under."""
        return {"source": self.source, "staged": self.staged,
                **({} if self.increment is None else {"increment": self.increment})}

    def _open(self) -> dict[str, Any]:
        opened: dict[str, Any] = {"source": _Grid(self.source), "staged": _Grid(self.staged)}
        if self.increment is not None:
            opened["increment"] = _Grid(self.increment)
            opened["exact"] = SE_EXACT if self.half else None
            opened["encoding"] = opened["staged"].encoding
        return opened

    def band(self, r0: int, r1: int, runs: Mapping[str, Run] | None = None,
             ) -> list[tuple[str, int, str, str]]:
        """This band's findings: (`kept`, `added` or `n`, the shard, the plane, the text),
        each grid's EAF exceptions looked up in ``runs``, the band's run of each table."""
        grids = self.opened(self._open)
        runs = runs or {}
        source, staged = grids["source"], grids["staged"]
        n_grid = () if self.grid is None else (N_GRID_ARRAY,)
        theirs = source.read(r0, r1, n_grid, runs.get("source"))
        mine = staged.read(r0, r1, n_grid, runs.get("staged"))
        found = self._kept(source.planes, theirs, mine, r0, r1)
        if self.grid is not None:
            found += self._grid(theirs, mine, r0)
        if self.increment is not None:
            exact = () if grids["exact"] is None else (grids["exact"],)
            added = grids["increment"].read(r0, r1, exact, runs.get("increment"))
            found += self._added(grids["increment"].planes, added, mine, grids, r0)
        return found

    def _kept(self, planes: list[str], theirs: Mapping[str, np.ndarray],
              mine: Mapping[str, np.ndarray], r0: int, r1: int) -> list[tuple[str, int, str, str]]:
        shard = r0 // self.kept_rows
        s0 = shard * self.kept_rows
        rows = min(s0 + self.kept_rows, self.n_rows) - s0
        found = []
        for name in planes:
            want, got = theirs[name][:, self.kept], mine[name][:, : len(self.kept)]
            if not _same(want, got):
                found.append(("kept", shard, name, self._first(want, got, r0 - s0, rows)))
        return found

    def _first(self, want: np.ndarray, got: np.ndarray, offset: int, rows: int) -> str:
        """The first cell whose stored bytes differ, named by its Analysis and its row in
        the shard; or, where the shapes differ, the shapes of the shard's band."""
        if want.shape != got.shape or want.dtype != got.dtype:
            return (f"shape {(rows, *got.shape[1:])} {got.dtype}, the source's kept "
                    f"{(rows, *want.shape[1:])} {want.dtype}")
        bits = f"u{want.dtype.itemsize}"
        row, col = (int(x) for x in np.argwhere(want.view(bits) != got.view(bits))[0])
        return (f"{self.kept_ids[col]} at row {offset + row}: {got[row, col]!r}, the source's "
                f"{want[row, col]!r}")

    def _grid(self, theirs: Mapping[str, np.ndarray], mine: Mapping[str, np.ndarray],
              r0: int) -> list[tuple[str, int, str, str]]:
        assert self.grid is not None
        want = theirs[f"raw:{N_GRID_ARRAY}"][:, list(self.grid.columns)]
        got = mine[f"raw:{N_GRID_ARRAY}"][:, : len(self.grid.columns)]
        if np.array_equal(want, got):
            return []
        return [("n", r0 // self.grid.shard_rows, N_GRID_ARRAY, "")]

    def _added(self, planes: list[str], theirs: Mapping[str, np.ndarray],
               mine: Mapping[str, np.ndarray], grids: Mapping[str, Any],
               r0: int) -> list[tuple[str, int, str, str]]:
        n_kept = len(self.kept)
        found = []
        for name in planes:
            got = mine[name][:, n_kept:]
            exact = grids["exact"]
            want = theirs[f"raw:{exact}"] if name == "se" and exact else theirs[name]
            bad = (self._eaf_differs(theirs, mine, grids, r0) if name == "eaf"
                   else cells_differ(name, want, got, self.half))
            if bad.any():
                row, col = (int(x) for x in np.argwhere(bad)[0])
                found.append(("added", r0 // self.added_rows, name,
                              f"Dense {name} of added {self.added_ids[col]} at row {r0 + row}: "
                              f"{got[row, col]!r}, the Increment's {want[row, col]!r}"))
        return found

    def _eaf_differs(self, theirs: Mapping[str, np.ndarray], mine: Mapping[str, np.ndarray],
                     grids: Mapping[str, Any], r0: int) -> np.ndarray:
        """The added cells whose stored `eaf` does not hold the Increment's exact value:
        absent where it is not, an exception other than it, or a code more than 0.5 from
        the coder's quotient (`codec.coded_cells_differ`, §8b)."""
        n_kept, n_added = len(self.kept), len(self.added_ids)
        rows = len(mine["z"])
        values = (theirs["raw:eaf"].astype(np.float32) if "raw:eaf" in theirs
                  else np.full((rows, n_added), np.nan, np.float32))
        if "raw:eaf" not in mine:
            return np.asarray(np.isfinite(values))
        codes = mine["raw:eaf"][:, n_kept:]
        encoding = grids["encoding"]
        if not encoding.eaf.is_residual:
            return bytes_differ(values, codes.astype(np.float32))
        baseline = mine["raw:eaf_baseline"].astype(np.float32)
        exceptions = _exceptions(grids["staged"].eaf_table, mine["raw:eaf"], r0, n_kept)
        return coded_cells_differ(
            values, codes, np.broadcast_to(baseline[:, None], codes.shape),
            float(encoding.eaf.step), exceptions,
        )


class _Resolved:
    """A band's EAF exception table, keeping what the decode resolved: the decode looks each
    excepted cell up once (`StoreCodec.decode_eaf`), and the added check takes its values
    from here (`resolved`), never looking a key up again (#599 fix round 3: a staged
    OGS-00011 band resolved its 1,750 keys twice, the second time kept columns included)."""

    def __init__(self, table: Any) -> None:
        self.table = table
        self.keys: list[np.ndarray] = []
        self.values: list[np.ndarray] = []

    def lookup(self, positions: np.ndarray) -> np.ndarray:
        values = np.asarray(self.table.lookup(positions))
        self.keys.append(np.asarray(positions, dtype=np.int64).reshape(-1))
        self.values.append(values.reshape(-1))
        return values

    def resolved(self, keys: np.ndarray) -> np.ndarray:
        """Each of ``keys``' value as the decode resolved it; NaN where it resolved none."""
        held = np.concatenate(self.keys) if self.keys else np.empty(0, np.int64)
        values = (np.concatenate(self.values).astype(np.float32) if self.values
                  else np.empty(0, np.float32))
        order = np.argsort(held, kind="stable")
        held, values = held[order], values[order]
        at = np.minimum(np.searchsorted(held, keys), max(len(held) - 1, 0))
        out = np.full(len(keys), np.nan, np.float32)
        hit = (held[at] == keys) if len(held) else np.zeros(len(keys), dtype=bool)
        out[hit] = values[at[hit]]
        return out


def _exceptions(table: Any, codes: np.ndarray, r0: int, first: int = 0) -> np.ndarray:
    """The exact value the exception table holds at each excepted cell of columns
    ``first:`` of a band of whole rows from ``r0``, NaN elsewhere and where it holds none
    (then the cell differs).

    ``table`` is the band's (`_Resolved`): the values the decode resolved, so nothing is
    looked up again and no kept column at all. A table that is not, the table itself, its
    excepted cells of those columns looked up as one span."""
    width = codes.shape[1]
    part = np.asarray(codes)[:, first:]
    out = np.full(part.shape, np.nan, dtype=np.float32)
    excepted = part.astype(np.int64) == EAF_EXCEPTION
    if excepted.any():
        rows, columns = np.nonzero(excepted)
        keys = (r0 + rows.astype(np.int64)) * width + first + columns
        if isinstance(table, _Resolved):
            out[rows, columns] = table.resolved(keys)
            return out
        try:
            out[rows, columns] = table.lookup(keys)
        except ValueError:
            pass
    return out


#: The most entries of an exact table a process holds whole (`held_table`): ~48 MB.
HELD_TABLE_ENTRIES = 4_000_000


def held_table(kind: Any, group: Any) -> Any:
    """A grid's exact table (`ZOverflowTable`, `SeExceptionTable`): held whole where it is
    at most `HELD_TABLE_ENTRIES`, else windowed (`SparseExactTable.open`). A windowed
    lookup reads at least one inner chunk of the table, 200,000 entries on OGS-00011,
    whatever it needs: its 482,617-entry `z` overflow table was read ~29,000 times over,
    175 GB, once a band (#599)."""
    held = kind.index_name in group and int(group[kind.index_name].shape[0]) <= HELD_TABLE_ENTRIES
    return kind.read(group) if held else kind.open(group)


def _cuts(grids: list[Any], grid: KeptGrid | None) -> tuple[int, int, tuple[int, ...]]:
    """The shard heights differences are named by, SOURCE's mask's and the Increment's (1
    without one), and every row a band must not span: those, and the `n` grid's shards."""
    kept_rows = _mask_rows(grids[0])
    added = [_mask_rows(grids[2])] if len(grids) > 2 else []
    named = [] if grid is None else [grid.shard_rows]
    return kept_rows, (added or [1])[0], (kept_rows, *added, *named)


def _mask_rows(group: Any) -> int:
    """The stored shard height of a grid's imputed mask: the rows a difference is named by."""
    return _shard_rows(group[mask_plane(group) or "imputed"])


def _shard_rows(array: Any) -> int:
    return int(array.shards[0] if array.shards else array.chunks[0])


def _same(want: np.ndarray, got: np.ndarray) -> bool:
    return want.shape == got.shape and want.tobytes() == got.tobytes()


class _Findings:
    """The bands' findings, kept as the serial proof named them: each plane's first in each
    shard, kept and added, and the first shard whose N differs."""

    def __init__(self) -> None:
        self._kept: dict[tuple[int, str], str] = {}
        self._added: dict[tuple[int, str], str] = {}
        self._grid: list[int] = []

    def add(self, band: list[tuple[str, int, str, str]]) -> None:
        for side, shard, name, text in band:
            if side == "n":
                self._grid.append(shard)
            else:
                held = self._kept if side == "kept" else self._added
                held.setdefault((shard, name), text)

    def kept(self, work: _CellWork) -> list[str]:
        """Each plane's first kept difference in each of SOURCE's shards, in shard order."""
        out = []
        for shard, name in sorted(self._kept, key=_plane_order):
            s0 = shard * work.kept_rows
            s1 = min(s0 + work.kept_rows, work.n_rows)
            out.append(f"Dense {name}, rows {s0}-{s1}: {self._kept[(shard, name)]}")
        return out

    def added(self) -> list[str]:
        """Each plane's first added difference in each of the Increment's shards."""
        return [self._added[key] for key in sorted(self._added, key=_plane_order)]

    def grid(self, work: _CellWork) -> list[str]:
        """The first of the spliced grid's shards where a kept column's N differs."""
        if not self._grid or work.grid is None:
            return []
        s0 = min(self._grid) * work.grid.shard_rows
        return [f"Dense n, rows {s0}-{min(s0 + work.grid.shard_rows, work.n_rows)}: a kept "
                "column's N differs from the source's"]


#: The order the proof compares a band's planes in.
_PLANES = ("z", "se", "eaf", "imputed", "r2_pred")


def _plane_order(key: tuple[int, str]) -> tuple[int, int]:
    return key[0], _PLANES.index(key[1])


def cells_differ(name: str, want: np.ndarray, got: np.ndarray, half: float) -> np.ndarray:
    """Each added cell of plane `name` not holding the Increment's: `se` by `se_differs`,
    every other plane by its bytes."""
    return se_differs(want, got, half) if name == "se" else bytes_differ(want, got)


def se_differs(want: np.ndarray, got: np.ndarray, half: float) -> np.ndarray:
    """Each added SE not holding the Increment's: its bytes, from an exact plane; from a
    residual one, decoded within `half` a step in log (`codec.decoded_se_differs`)."""
    if not half or want.shape != got.shape:
        return bytes_differ(want, got)
    return np.asarray(decoded_se_differs(want, got, half))


def bytes_differ(want: np.ndarray, got: np.ndarray) -> np.ndarray:
    """Each cell whose stored bytes differ; every cell, where the shapes do."""
    if want.shape != got.shape or want.dtype != got.dtype:
        return np.ones(np.broadcast_shapes(want.shape, got.shape) if want.ndim == got.ndim
                       else want.shape, dtype=bool)
    bits = f"u{want.dtype.itemsize}"
    return np.asarray(want.view(bits) != got.view(bits))
