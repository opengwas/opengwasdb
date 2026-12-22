"""The variant-centric (`by_variant/`) index of a Ragged component (ADR 0060).

The Analysis-sorted CSR answers a per-Analysis question in O(1) and a
per-variant one only by reading the whole `variant_index`.  ADR 0060 decides a
`ragged/by_variant/` CSR duplicate ordered `(variant_index, analysis_index)`, so
a variant's rows are contiguous and a variant range's rows are contiguous.

This module is that index's one implementation:

* `build_variant_index` writes it, bounded in memory, by a **counting sort by
  variant** over the finished Analysis-sorted component;
* `ByVariantReader` -- the Store Reader's (`opengwasdb.store_reader.by_variant`,
  #464), re-exported here for opengwasdb-stores -- reads a variant's (or a
  variant range's) row block and decodes it with the same `StoreDecoder` a
  query would use;
* `add_variant_index` is the in-place augment path for an existing 0.2.0
  release, with the install and the manifest/consolidated-metadata refresh
  ordered so an interrupted run leaves either no index or a complete one.

Nothing here decodes or re-encodes a statistic: the index copies the stored
codes (`z`, `se`, `eaf`, `imputed` or `r2_pred`, and `n` where the component carries
per-association sample sizes, ADR 0067) and re-keys only what is keyed on the flat
CSR ordinal -- `analysis_index` (derived from the source `offsets`) and the
three exception/overflow tables.  The per-variant `eaf_baseline`, the
`eaf_reference` and the `se_coefficients` are shared, never duplicated
(ADR 0060), so a re-keyed exception table is the only thing a decode needs
beyond the copied codes.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.encoding.codec import require_parallel
from opengwasdb.model.files import replace_durably
from opengwasdb.model.manifest import normalise_coverage
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store_reader import layout as store_layout
from opengwasdb.store_reader.arrays import array_length
from opengwasdb.store_reader.by_variant import (
    BY_VARIANT_GROUP,
    OPTIONAL_CELL_ARRAYS,
    VariantIndexError,
    has_variant_index,
)

# Re-exported: opengwasdb-stores imports ByVariantReader from here.
from opengwasdb.store_reader.by_variant import ByVariantReader as ByVariantReader
from opengwasdb.store_reader.csr import RAGGED_ZARR_PATH
from opengwasdb.store_reader.encoding.codec import (
    EAF_EXCEPTION_INDEX,
    EAF_EXCEPTION_VALUE,
    SE_EXCEPTION_INDEX,
    SE_EXCEPTION_VALUE,
    Z_OVERFLOW_INDEX,
    Z_OVERFLOW_VALUE,
)
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.stored import sequence_arrays

log = logging.getLogger(__name__)

#: Destination rows one build band spans: one Ragged sequence **shard**.  A band
#: is written as whole shards, so a band that is not a whole number of them would
#: be a read-modify-write of the shard it ends inside (#249).  One shard is the
#: smallest whole-shard unit, and bounds the working set to about 0.9 GB of
#: codes at OGS-00011's widest dtype.
BAND_ROWS = store_layout.RAGGED_SEQUENCE_SHARD_ELEMENTS

#: The associations one run of the build's cells holds, about: the unit its counting,
#: partitioning and re-keying run in across the workers (#599 review), whole chunks of the
#: source's planes, so no two runs read one chunk (`_cell_runs`).
_RUN_ASSOCIATIONS = 50_000_000
#: What a run's worker holds an association of the window it reads: its codes, its
#: variant index, Analysis and destination, and its record (`_record_dtype`, 26 bytes at
#: most).
_RUN_BYTES_A_CELL = 64
#: The source planes a run reads, where the component holds them.
_READ_PLANES = ("variant_index", "z", "se", "eaf", "imputed", store_arrays.R2_PRED, "n")

#: The cell-keyed exception tables, by the name a `by_variant/` leaf drops the
#: component prefix to.  Each is keyed on the flat CSR ordinal, so the index's
#: copy must be re-keyed to the by-variant ordinal.
_EXCEPTION_TABLES: tuple[tuple[str, str, str], ...] = (
    ("z", Z_OVERFLOW_INDEX, Z_OVERFLOW_VALUE),
    ("eaf", EAF_EXCEPTION_INDEX, EAF_EXCEPTION_VALUE),
    ("se", SE_EXCEPTION_INDEX, SE_EXCEPTION_VALUE),
)

#: Destination array name -> spill-record field name.  `imputed` is stored in
#: the record as `imp` because the record packs 1 byte a cell and the longer
#: name would invite a dtype mismatch with the source's `uint8` mask; a 0.4.0
#: completion's `r2_pred` codes (spec §15.1) as `r2`, for the same reason.
_PAYLOAD_FIELDS: dict[str, str] = {
    "z": "z",
    "se": "se",
    "eaf": "eaf",
    "imputed": "imp",
    store_arrays.R2_PRED: "r2",
    "n": "n",
}

@dataclass(frozen=True)
class VariantIndexResult:
    """What one index build produced, for a caller's provenance and the artifact."""

    n_axis: int
    n_rows: int
    elapsed_seconds: float
    peak_rss_bytes: int
    disk_bytes: int

    def provenance(self) -> dict[str, Any]:
        """The `provenance.ragged.by_variant` block a manifest records."""
        return {
            "group": BY_VARIANT_GROUP,
            "n_axis": self.n_axis,
            "n_rows": self.n_rows,
        }


def _peak_rss_bytes() -> int:
    """This process's **peak** RSS, in bytes.

    `VmHWM` is the process's own high-water mark: unlike `ru_maxrss` it does not
    inherit the ~2 GiB a `pixi run` launcher hands a Python process, and unlike
    a `statm` sample after the build it is not the *current* RSS -- the build's
    arrays have been freed by the time the result is assembled, so a current
    sample under-reports a 9.9 GiB build as the process's baseline (review
    round 4, finding 1).
    """
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError(
        "VmHWM is not in /proc/self/status; the build's peak RSS cannot be reported"
    )


def _directory_bytes(path: Path) -> int:
    """Bytes on disk of a directory tree, as `du` would count it."""
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _read_offsets(source: Any) -> np.ndarray:
    """The component's Analysis offsets, as int64, with their length checked."""
    offsets = np.asarray(source["offsets"][:], dtype=np.int64)
    if offsets.size < 2 or offsets[0] != 0 or np.any(np.diff(offsets) < 0):
        raise ValueError(
            "ragged/offsets must start at 0 and be non-decreasing; the index's "
            "counting sort reads the source's own offsets to assign analyses"
        )
    return offsets


def _cell_arrays(source: Any) -> list[str]:
    """The cell-keyed arrays to duplicate, in creation order, present ones only."""
    names = ["analysis_index"]
    names.extend(name for name in ("z", "se", *OPTIONAL_CELL_ARRAYS) if name in source)
    return names


def _has_imputed(source: Any) -> bool:
    return "imputed" in source


def _record_dtype(source: Any) -> np.dtype:
    """The fixed-width spill record one cell is partitioned as.

    `dest` is the destination ordinal **relative to its band**, which fits in
    int32 because a band is one 50,000,000-row shard.  The statistic fields keep
    the source plane's own dtype, so the spill is a copy of the stored codes.
    """
    fields: list[tuple[str, Any]] = [
        ("dest", "<i4"),
        ("ai", "<i4"),
        ("z", np.dtype(source["z"].dtype)),
        ("se", np.dtype(source["se"].dtype)),
    ]
    if "eaf" in source:
        fields.append(("eaf", np.dtype(source["eaf"].dtype)))
    if _has_imputed(source):
        fields.append(("imp", "u1"))
    if store_arrays.R2_PRED in source:
        fields.append(("r2", "u1"))
    if "n" in source:
        fields.append(("n", np.dtype(source["n"].dtype)))
    return np.dtype(fields, align=False)


def _destination_ordinals(variant_index: np.ndarray, next_destination: np.ndarray) -> np.ndarray:
    """Each cell's destination ordinal, consuming one slot per cell.

    `variant_index` is non-decreasing across the component and strictly
    increasing within each Analysis's segment (§11), so equal variants form
    runs: legitimately across two Analyses that both hold the variant, and only
    at a defect inside one segment. A run of `L` cells of variant `v` takes the
    next `L` destination ordinals after `next_destination[v]`.  Within a variant
    the source order is ascending Analysis, which is exactly the `(variant,
    analysis)` order the index requires, so no comparison sort is needed -- the
    counting sort is this running cursor.
    """
    length = len(variant_index)
    if length == 0:
        return np.empty(0, dtype=np.int64)
    change = np.empty(length, dtype=bool)
    change[0] = True
    np.not_equal(variant_index[1:], variant_index[:-1], out=change[1:])
    run_starts = np.flatnonzero(change)
    run_variants = variant_index[run_starts].astype(np.int64)
    run_lengths = np.diff(np.append(run_starts, length))
    bases = next_destination[run_variants]
    within = np.arange(length, dtype=np.int64) - np.repeat(run_starts, run_lengths)
    next_destination[run_variants] = bases + run_lengths
    return np.repeat(bases, run_lengths) + within


def _band_file(spill_dir: Path, band: int, run: int) -> Path:
    return spill_dir / f"band-{band:05d}-{run:09d}.bin"


def _counts_file(spill_dir: Path, run: int) -> Path:
    return spill_dir / f"counts-{run:09d}.npy"


def _cursor_file(spill_dir: Path, run: int) -> Path:
    return spill_dir / f"cursor-{run:09d}.npy"


class _Run(OpensOnce):
    """What a pass over a run of the Analyses opens: the component, once a process."""

    def __init__(self, ragged_path: Path, offsets: np.ndarray, spill_dir: Path,
                 window: int = BAND_ROWS) -> None:
        self.ragged_path, self.offsets, self.spill_dir = str(ragged_path), offsets, spill_dir
        #: The cells a run reads at a time: whole chunks of every plane (`_cell_runs`).
        self.window = window

    def source(self) -> Any:
        # As the build opens it: the group it writes its index into (read here only).
        return self.opened(lambda: store_arrays.open_group_for_write(self.ragged_path, "a"))


class _CountRun(_Run):
    """Rows per variant in a run of the Analyses, saved for the parent (`_counts_file`)."""

    def __init__(self, ragged_path: Path, offsets: np.ndarray, spill_dir: Path,
                 n_axis: int, window: int) -> None:
        super().__init__(ragged_path, offsets, spill_dir, window)
        self.n_axis = n_axis

    def band(self, c0: int, c1: int) -> None:
        source = self.source()
        counts = np.zeros(self.n_axis, dtype=np.int64)
        for lo in range(c0, c1, self.window):
            window = np.asarray(source["variant_index"][lo:min(lo + self.window, c1)],
                                dtype=np.int64)
            counts += np.bincount(window, minlength=self.n_axis)
        np.save(_counts_file(self.spill_dir, c0), counts)


def _cursors(spill_dir: Path, runs: list[tuple[int, int]], n_axis: int) -> np.ndarray:
    """The index's offsets from the runs' counts, and each run's first destination per
    variant (`_cursor_file`): the offsets, past every earlier run's rows of the variant."""
    by_offsets = np.zeros(n_axis + 1, dtype=np.int64)
    for a0, _ in runs:
        by_offsets[1:] += np.load(_counts_file(spill_dir, a0))
    np.cumsum(by_offsets, out=by_offsets)
    cursor = by_offsets[:-1].copy()
    for a0, _ in runs:
        np.save(_cursor_file(spill_dir, a0), cursor)
        counts = _counts_file(spill_dir, a0)
        cursor += np.load(counts)
        counts.unlink()
    return by_offsets


class _PartitionRun(_Run):
    """A run of the cells split into the bands' spill files of its own, and its share of
    each exception table re-keyed: the tables, read once by the parent, are inherited.

    Read a window of whole chunks at a time, each plane once, and each Analysis's share
    sliced from the window, its Analysis from the offsets (#599 review round 2): read an
    Analysis at a time, a chunk two Analyses share was read for each."""

    def __init__(self, ragged_path: Path, offsets: np.ndarray, spill_dir: Path,
                 record: np.dtype, tables: list[tuple[str, str, str, np.ndarray, np.ndarray]],
                 window: int) -> None:
        super().__init__(ragged_path, offsets, spill_dir, window)
        self.record, self.tables = record, tables

    def band(self, c0: int, c1: int) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
        source = self.source()
        cursor = np.load(_cursor_file(self.spill_dir, c0))
        rekeyed_index: list[list[np.ndarray]] = [[] for _ in self.tables]
        rekeyed_value: list[list[np.ndarray]] = [[] for _ in self.tables]
        handles: dict[int, Any] = {}
        try:
            for lo in range(c0, c1, self.window):
                hi = min(lo + self.window, c1)
                analysis = _cell_analyses(self.offsets, lo, hi)
                destination = _window_destinations(
                    np.asarray(source["variant_index"][lo:hi], dtype=np.int32), analysis, cursor
                )
                _partition_window(source, lo, hi, analysis, destination, self.record,
                                  lambda band: _opened_band(handles, self.spill_dir, band, c0))
                _rekey_window(self.tables, rekeyed_index, rekeyed_value, lo, hi, destination)
        finally:
            for handle in handles.values():
                handle.close()
        _cursor_file(self.spill_dir, c0).unlink()
        return rekeyed_index, rekeyed_value


def _cell_analyses(offsets: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Each cell's `analysis_index` in ``[lo, hi)``: the last Analysis whose slice starts at
    or before it, an empty Analysis's slice starting where the next one's does."""
    return (np.searchsorted(offsets, np.arange(lo, hi, dtype=np.int64), side="right") - 1
            ).astype(np.int32)


def _window_destinations(
    variant_index: np.ndarray, analysis: np.ndarray, cursor: np.ndarray
) -> np.ndarray:
    """A window's destination ordinals, an Analysis's share of it at a time in order
    (`_destination_ordinals`): a variant's runs are counted within one Analysis's segment."""
    if len(analysis) == 0:
        return np.empty(0, dtype=np.int64)
    edges = [0, *(np.flatnonzero(np.diff(analysis)) + 1).tolist(), len(analysis)]
    return np.concatenate([_destination_ordinals(variant_index[a:b], cursor)
                           for a, b in zip(edges[:-1], edges[1:], strict=True)])


def _cell_runs(
    offsets: np.ndarray, source: Any, associations: int
) -> tuple[list[tuple[int, int]], int]:
    """Consecutive runs ``[c0, c1)`` of the component's cells, each about ``associations``
    of them, and the window a run reads at a time, about `BAND_ROWS`: both whole chunks of
    every plane a run reads (`_READ_PLANES`), so no chunk is read twice."""
    total = int(offsets[-1])
    chunk = int(np.lcm.reduce([int(source[name].chunks[0]) for name in _READ_PLANES
                               if name in source]))
    step = max(chunk, int(associations) // chunk * chunk)
    window = max(chunk, BAND_ROWS // chunk * chunk)
    return [(start, min(start + step, total)) for start in range(0, total, step)], window


def _opened_band(handles: dict[int, Any], spill_dir: Path, band: int, run: int) -> Any:
    """The run's spill file of ``band``, opened on its first cell."""
    if band not in handles:
        handles[band] = _band_file(spill_dir, band, run).open("wb")
    return handles[band]


def _read_source_exception_tables(
    source: Any,
) -> list[tuple[str, str, str, np.ndarray, np.ndarray]]:
    """The component's exception tables as `(label, index name, value name, index, value)`.

    Held whole because the index must hold them whole to write the re-keyed
    copy: at OGS-00011 the largest is the 180,396,687-entry EAF exception table,
    about 2.1 GB of int64 index plus float32 value.
    """
    tables: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
    for label, index_name, value_name in _EXCEPTION_TABLES:
        if index_name not in source:
            continue
        index = np.asarray(source[index_name][:], dtype=np.int64)
        value = np.asarray(source[value_name][:], dtype=np.float32)
        tables.append((label, index_name, value_name, index, value))
    return tables


def _partition_window(
    source: Any,
    start: int,
    stop: int,
    analysis: np.ndarray,
    destination: np.ndarray,
    record: np.dtype,
    handle: Any,
) -> None:
    """Partition a window of cells, each of its ``analysis``, into the band spill files,
    ``handle(band)`` each, in cell order."""
    band = (destination // BAND_ROWS).astype(np.int64)
    payload = {
        "ai": analysis,
        "z": np.asarray(source["z"][start:stop]),
        "se": np.asarray(source["se"][start:stop]),
    }
    if "eaf" in source:
        payload["eaf"] = np.asarray(source["eaf"][start:stop])
    if _has_imputed(source):
        payload["imp"] = np.asarray(source["imputed"][start:stop])
    if store_arrays.R2_PRED in source:
        payload["r2"] = np.asarray(source[store_arrays.R2_PRED][start:stop])
    if "n" in source:
        payload["n"] = np.asarray(source["n"][start:stop])
    for b in np.unique(band):
        mask = band == b
        chunk = np.empty(int(mask.sum()), dtype=record)
        chunk["dest"] = (destination[mask] - int(b) * BAND_ROWS).astype(np.int32)
        for name, values in payload.items():
            chunk[name] = values[mask]
        chunk.tofile(handle(int(b)))


def _rekey_window(
    source_tables: list[tuple[str, str, str, np.ndarray, np.ndarray]],
    rekeyed_index: list[list[np.ndarray]],
    rekeyed_value: list[list[np.ndarray]],
    start: int,
    stop: int,
    destination: np.ndarray,
) -> None:
    """Re-key the exception cells in `[start, stop)` to their by-variant ordinals.

    An exception is only a cell that happens to carry an exact value, so it is
    re-keyed from the same destination ordinals the partition computed.  Each
    window's slice is appended to a list and concatenated once at the end, not
    concatenated per window: the latter copies O(windows x E) (review round 1,
    finding 14).
    """
    for slot, (_label, _index_name, _value_name, index, value) in enumerate(source_tables):
        lo = int(np.searchsorted(index, start, side="left"))
        hi = int(np.searchsorted(index, stop, side="left"))
        if lo == hi:
            continue
        positions = index[lo:hi]
        rekeyed_index[slot].append(destination[positions - start])
        rekeyed_value[slot].append(value[lo:hi])


def _write_index_arrays(source: Any, index: Any, by_offsets: np.ndarray, n_rows: int) -> None:
    """Create every `by_variant/` array: offsets, the codes and the mask."""
    compressor = store_arrays.compressor()
    store_arrays.create_array(
        index,
        "offsets",
        ArrayRole.RAGGED_PER_VARIANT,
        data=by_offsets,
        dtype=np.int64,
        compressor=compressor,
        hint=store_arrays.BY_VARIANT_OFFSETS_CHUNK,
    )
    store_arrays.create_array(
        index,
        "analysis_index",
        ArrayRole.ASSOCIATION_SEQUENCE,
        shape=(n_rows,),
        dtype=np.int32,
        fill_value=0,
        compressor=compressor,
    )
    for name in ("z", "se", *OPTIONAL_CELL_ARRAYS):
        if name in source:
            store_arrays.create_array(
                index,
                name,
                ArrayRole.ASSOCIATION_SEQUENCE,
                shape=(n_rows,),
                dtype=source[name].dtype,
                fill_value=source[name].fill_value,
                compressor=compressor,
            )


def _band_order(cells: np.ndarray, band: int, start: int, stop: int) -> np.ndarray:
    """The order that puts a band's cells on its rows, refusing a band whose cells do not
    fill each of its rows ``[start, stop)`` exactly once."""
    if len(cells) != stop - start:
        raise ValueError(
            f"by_variant band {band} holds {len(cells)} cells but its destination "
            f"range [{start}, {stop}) has {stop - start} rows; the index would read "
            "a fill value where an association belongs"
        )
    order = np.argsort(cells["dest"].astype(np.int64), kind="stable")
    filled = cells["dest"][order].astype(np.int64)
    if not np.array_equal(filled, np.arange(stop - start, dtype=np.int64)):
        raise ValueError(
            f"by_variant band {band} does not place exactly one cell on every row; "
            "the destination ordinals are not a permutation of the band, so the "
            "index would hold a duplicated or missing association"
        )
    return order


class _WriteBand(_Run):
    """A band of the index, assembled from its runs' spill files in run order and written
    as whole shards, which no other band's worker writes."""

    def __init__(self, ragged_path: Path, offsets: np.ndarray, spill_dir: Path,
                 record: np.dtype, group_name: str, runs: list[tuple[int, int]]) -> None:
        super().__init__(ragged_path, offsets, spill_dir)
        self.record, self.group_name, self.runs = record, group_name, runs

    def band(self, band: int, _next: int) -> None:
        index = self.opened(lambda: store_arrays.open_group_for_write(
            self.ragged_path, "a")[self.group_name])
        n_rows = int(self.offsets[-1])
        start = band * BAND_ROWS
        stop = min(start + BAND_ROWS, n_rows)
        paths = [p for a0, _ in self.runs
                 if (p := _band_file(self.spill_dir, band, a0)).exists()]
        parts = [np.fromfile(path, dtype=self.record) for path in paths]
        cells = np.concatenate(parts) if parts else np.empty(0, dtype=self.record)
        order = _band_order(cells, band, start, stop)
        index["analysis_index"][start:stop] = cells["ai"][order]
        for array_name, field in _PAYLOAD_FIELDS.items():
            if array_name in index:
                index[array_name][start:stop] = cells[field][order]
        for path in paths:
            path.unlink()


def _write_rekeyed_tables(
    index: Any,
    source_tables: list[tuple[str, str, str, np.ndarray, np.ndarray]],
    rekeyed_index: list[list[np.ndarray]],
    rekeyed_value: list[list[np.ndarray]],
) -> None:
    """Write the re-keyed exception tables, uncompressed, beside the copied codes.

    A table's positions and values are one exact value each, so the two are
    judged parallel before the sort can quietly keep only as many values as
    there are positions. They need not match the component's cell count: a
    table holds the exceptions, not the cells (issue #392).
    """
    # Every table is judged before any is written, so a malformed later one
    # leaves no half-written index behind.
    judged: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for (_label, index_name, value_name, _index, _value), index_parts, value_parts in zip(
        source_tables, rekeyed_index, rekeyed_value, strict=True
    ):
        positions = (
            np.concatenate(index_parts) if index_parts else np.empty(0, dtype=np.int64)
        )
        values = (
            np.concatenate(value_parts) if value_parts else np.empty(0, dtype=np.float32)
        )
        require_parallel(
            (("positions", positions), ("values", values)),
            where=f"re-keyed exception table at {index_name}",
        )
        order = np.argsort(positions, kind="stable")
        positions, values = positions[order], values[order]
        if len(positions) > 1 and np.any(positions[1:] == positions[:-1]):
            raise ValueError(
                f"the re-keyed exception table at {index_name} holds a cell twice; the "
                "source table is keyed by flat ordinal and cannot address one cell twice"
            )
        judged.append((index_name, value_name, positions, values))
    for index_name, value_name, positions, values in judged:
        store_arrays.create_array(
            index,
            index_name,
            ArrayRole.RAGGED_EXCEPTION_TABLE,
            data=positions,
            dtype=np.int64,
            compressor=None,
            overwrite=True,
        )
        store_arrays.create_array(
            index,
            value_name,
            ArrayRole.RAGGED_EXCEPTION_TABLE,
            data=values,
            dtype=np.float32,
            compressor=None,
            overwrite=True,
        )


def build_variant_index(
    store_path: str | Path,
    *,
    n_axis: int,
    group_name: str = BY_VARIANT_GROUP,
    spill_dir: str | Path | None = None,
    n_workers: int = 1,
) -> VariantIndexResult:
    """Write the by-variant index of the Ragged component at `store_path`.

    Bounded in memory: neither the component's codes nor its `variant_index`
    is ever held whole.  The build is four passes -- count rows per variant,
    partition cells into band-sized spill files, assemble each band, write the
    re-keyed tables -- and holds only the `n_axis + 1` offsets, one band's cells
    and the (small) exception tables.

    Its runs of Analyses (counted, partitioned and re-keyed) and its bands (assembled
    and written, whole shards each) run across ``n_workers`` forked workers (#599
    review); the index is the one-process build's, byte for byte.

    `group_name` lets the augment path build into `by_variant.building` before an
    atomic rename; a builder passes the default and writes in place inside the
    staged release, which a failure discards whole.
    """
    ragged_path = Path(store_path) / RAGGED_ZARR_PATH
    started = time.monotonic()
    temporary_spill = spill_dir is None
    spill = Path(spill_dir) if spill_dir is not None else _default_spill_dir(store_path)
    spill.mkdir(parents=True, exist_ok=True)
    try:
        n_axis_result, n_rows = _build(
            ragged_path, n_axis=int(n_axis), group_name=group_name, spill=spill,
            n_workers=n_workers,
        )
    finally:
        if temporary_spill:
            shutil.rmtree(spill, ignore_errors=True)
    return VariantIndexResult(
        n_axis=n_axis_result,
        n_rows=n_rows,
        elapsed_seconds=time.monotonic() - started,
        peak_rss_bytes=_peak_rss_bytes(),
        disk_bytes=_directory_bytes(ragged_path / group_name),
    )


def _default_spill_dir(store_path: str | Path) -> Path:
    """A spill directory beside the release, never inside its documented envelope."""
    store = Path(store_path)
    return store.parent / f".{store.name}.byvariant-spill"


def _checked_offsets(source: Any, n_axis: int, group_name: str) -> np.ndarray:
    """The component's offsets, refusing a component whose variant indices they do not
    cover, an empty axis, or a stale group (`_refuse_a_stale_group`)."""
    offsets = _read_offsets(source)
    n_associations = int(offsets[-1])
    if array_length(source["variant_index"]) != n_associations:
        raise ValueError(
            f"ragged/variant_index has {array_length(source['variant_index'])} entries but "
            f"offsets imply {n_associations}; the index cannot be built over a "
            "component whose parallel arrays disagree"
        )
    if n_axis <= 0:
        raise ValueError(f"the variant axis length must be positive, got {n_axis}")
    _refuse_a_stale_group(source, group_name)
    return offsets


def _partitioned(
    work: _PartitionRun, runs: list[tuple[int, int]], n_workers: int, run_bytes: int
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    """The runs partitioned into their bands' spill files across the workers, and each
    exception table's re-keyed parts, in run order."""
    rekeyed_index: list[list[np.ndarray]] = [[] for _ in work.tables]
    rekeyed_value: list[list[np.ndarray]] = [[] for _ in work.tables]
    for run_index, run_value in banded_pass(
        work, runs, n_workers, what="the by-variant index's partition", band_bytes=run_bytes,
    ):
        for slot, parts in enumerate(run_index):
            rekeyed_index[slot].extend(parts)
        for slot, parts in enumerate(run_value):
            rekeyed_value[slot].extend(parts)
    return rekeyed_index, rekeyed_value


def _build(
    ragged_path: Path, *, n_axis: int, group_name: str, spill: Path, n_workers: int = 1,
) -> tuple[int, int]:
    """The four-pass build, opening the component and writing the group: the runs counted,
    then partitioned and re-keyed, and the bands written, each pass across the workers."""
    source = store_arrays.open_group_for_write(ragged_path, "a")
    offsets = _checked_offsets(source, n_axis, group_name)
    n_associations = int(offsets[-1])
    runs, window = _cell_runs(offsets, source, _RUN_ASSOCIATIONS)
    largest = max((c1 - c0 for c0, c1 in runs), default=0)
    run_bytes = _RUN_BYTES_A_CELL * min(largest, window) + 16 * n_axis
    log.info("by_variant: counting %d associations over %d variants in %d runs",
             n_associations, n_axis, len(runs))
    for _ in banded_pass(_CountRun(ragged_path, offsets, spill, n_axis, window), runs, n_workers,
                         what="the by-variant index's count", band_bytes=run_bytes):
        pass
    by_offsets = _cursors(spill, runs, n_axis)
    index = store_arrays.create_group(source, group_name, replace=True)
    _write_index_arrays(source, index, by_offsets, n_associations)
    del by_offsets
    record = _record_dtype(source)
    n_bands = max(1, -(-n_associations // BAND_ROWS))
    log.info("by_variant: partitioning into %d bands", n_bands)
    source_tables = _read_source_exception_tables(source)
    rekeyed_index, rekeyed_value = _partitioned(
        _PartitionRun(ragged_path, offsets, spill, record, source_tables, window), runs, n_workers,
        run_bytes,
    )
    log.info("by_variant: assembling bands")
    for _ in banded_pass(
        _WriteBand(ragged_path, offsets, spill, record, group_name, runs),
        [(band, band + 1) for band in range(n_bands)], n_workers,
        what="the by-variant index's bands", band_bytes=3 * record.itemsize * BAND_ROWS,
    ):
        pass
    _write_rekeyed_tables(index, source_tables, rekeyed_index, rekeyed_value)
    return n_axis, n_associations


def _refuse_a_stale_group(source: Any, group_name: str) -> None:
    """Refuse to build into a group that already exists; the augment does otherwise."""
    if group_name in source:
        raise ValueError(
            f"ragged/{group_name} already exists; a variant index is written once, and "
            "an existing one must be removed deliberately (the augment command refuses "
            "to overwrite without --force)"
        )


# ── reading ──────────────────────────────────────────────────────────────────


def recorded_provenance(store_path: str | Path) -> dict[str, Any] | None:
    """The `provenance.ragged.by_variant` block a release should record, or `None`.

    Read from the group's own `offsets` rather than threaded through every
    builder, so a manifest written after the index cannot disagree with it and
    a builder that skipped the index records no block.  Two entries are read:
    the axis length and the row count, both cheap.
    """
    if not has_variant_index(store_path):
        return None
    offsets = sequence_arrays(store_path)[BY_VARIANT_GROUP]["offsets"]
    return {
        "group": BY_VARIANT_GROUP,
        "n_axis": array_length(offsets) - 1,
        "n_rows": int(offsets[-1]),
    }


def with_variant_index(store_path: str | Path, ragged: dict[str, Any]) -> dict[str, Any]:
    """`ragged` provenance with the by-variant block added when the index exists."""
    block = recorded_provenance(store_path)
    return ragged if block is None else {**ragged, "by_variant": block}


# ── augmenting an existing release ───────────────────────────────────────────


def component_n_axis(store_path: str | Path) -> int:
    """The variant axis length the index at `store_path` is keyed on.

    The store's own union table for a standalone Ragged or a Hybrid release --
    a Hybrid Overflow indexes the **shared** axis, not an off-axis rank
    (ADR 0060).
    """
    from opengwasdb.store.open import open_store

    axis = open_store(store_path).variant_axis(aliases=False)
    try:
        return int(axis.n_variants)
    finally:
        axis.close()


def add_variant_index(
    store_path: str | Path,
    *,
    force: bool = False,
    spill_dir: str | Path | None = None,
) -> VariantIndexResult:
    """Add the by-variant index to an existing 0.2 Ragged or Hybrid release.

    The release is written in place.  The group is built under
    `by_variant.building`, renamed into place, and only then are the manifest and
    any consolidated-metadata record refreshed.  The install is **ordered, not
    atomic**: each rename is atomic but the sequence is not, so a process killed
    between them leaves a state `_recover_interrupted_install` settles on the
    next run -- a leftover build is dropped, a half-finished swap is completed
    or undone.  A failed run restores the previous group, the previous manifest
    and any consolidated record; a `--force` rebuild builds the new index before
    the old one is removed, so a failed rebuild leaves the old index in place.
    """
    store, ragged, target = _augment_target(store_path, force)
    n_axis = component_n_axis(store.path)
    manifest = Path(store_path) / "manifest.json"
    manifest_backup = manifest.with_name("manifest.json.variant-index.bak")
    shutil.copy2(manifest, manifest_backup)
    suspended = _suspend_consolidated_metadata(store.data_path)
    installed = False
    try:
        result = build_variant_index(
            store.path,
            n_axis=n_axis,
            group_name=f"{BY_VARIANT_GROUP}.building",
            spill_dir=spill_dir,
        )
        _install_group(ragged)
        installed = True
        _record_index_in_manifest(store_path, result)
    except BaseException:
        _roll_back_build(ragged, installed=installed)
        if manifest_backup.exists():
            os.replace(manifest_backup, manifest)
        _restore_consolidated_metadata(suspended)
        raise
    manifest_backup.unlink(missing_ok=True)
    shutil.rmtree(ragged / f"{BY_VARIANT_GROUP}{_OLD_SUFFIX}", ignore_errors=True)
    _refresh_consolidated_metadata(store.data_path, suspended)
    return result


#: The suffix an index being replaced is renamed to while the new one is swapped in.
_OLD_SUFFIX = ".variant-index.old"


def _recover_interrupted_install(ragged: Path) -> None:
    """Settle the states a process killed mid-augment can leave.

    A leftover `.building` group is incomplete by definition and dropped.  A
    leftover `.old` means a swap was in progress: if the target is present the
    swap finished and the backup is stale; otherwise the process died between
    the two renames and the backup is the whole previous index.
    """
    building = ragged / f"{BY_VARIANT_GROUP}.building"
    old = ragged / f"{BY_VARIANT_GROUP}{_OLD_SUFFIX}"
    target = ragged / BY_VARIANT_GROUP
    if building.exists():
        shutil.rmtree(building, ignore_errors=True)
    if not old.exists():
        return
    if target.exists():
        shutil.rmtree(old, ignore_errors=True)
    else:
        os.replace(old, target)


def _augment_target(store_path: str | Path, force: bool) -> tuple[Any, Path, Path]:
    """Open the release and settle the preconditions for an in-place augment."""
    from opengwasdb.store.open import (
        WRITTEN_FORMAT_VERSIONS,
        check_hybrid_component_format,
        check_release_format_stamp,
        open_store,
    )
    from opengwasdb.store_reader.enums import PrimaryStorageLayout
    from opengwasdb.store_reader.format import UnsupportedFormatVersion

    store = open_store(store_path)
    # Any release this build writes: 0.2.1 adds a region table and 0.2.2 spells an
    # indel's ALID reference first (ADR 0079), neither the layout the index is in.
    if store.manifest.format_version not in WRITTEN_FORMAT_VERSIONS:
        raise VariantIndexError(
            f"{store_path}: format_version is {store.manifest.format_version!r}; the index "
            f"is added to a release this build writes ({', '.join(WRITTEN_FORMAT_VERSIONS)}). "
            "Convert a 0.1.0 release first with scripts/convert_store_to_0_2_0.py."
        )
    try:
        check_release_format_stamp(store, source=str(store.manifest_path))
        if store.manifest.primary_layout is PrimaryStorageLayout.HYBRID:
            dense = store.dense_component()
            check_hybrid_component_format(store, dense, source=str(dense.manifest_path))
            check_release_format_stamp(dense, source=str(dense.manifest_path))
    except UnsupportedFormatVersion as exc:
        raise VariantIndexError(str(exc)) from exc
    ragged = store.data_path / "ragged"
    if not ragged.exists():
        raise VariantIndexError(f"{store_path}: the release has no Ragged component")
    _recover_interrupted_install(ragged)
    target = ragged / BY_VARIANT_GROUP
    if target.exists() and not force:
        raise VariantIndexError(
            f"{store_path}: ragged/{BY_VARIANT_GROUP} already exists; pass --force to "
            "rebuild it"
        )
    return store, ragged, target


def _install_group(ragged: Path) -> None:
    """Rename the built group into place, keeping the replaced one as a backup.

    The renamed-aside previous index is left for the caller to delete only after
    the manifest rewrite succeeds, so a failure can restore it.
    """
    building = ragged / f"{BY_VARIANT_GROUP}.building"
    target = ragged / BY_VARIANT_GROUP
    old = ragged / f"{BY_VARIANT_GROUP}{_OLD_SUFFIX}"
    if target.exists():
        os.replace(target, old)
    os.replace(building, target)


def _roll_back_build(ragged: Path, *, installed: bool) -> None:
    """Undo an interrupted augment: drop the new build, restore the replaced index."""
    building = ragged / f"{BY_VARIANT_GROUP}.building"
    target = ragged / BY_VARIANT_GROUP
    old = ragged / f"{BY_VARIANT_GROUP}{_OLD_SUFFIX}"
    shutil.rmtree(building, ignore_errors=True)
    if old.exists():
        shutil.rmtree(target, ignore_errors=True)
        os.replace(old, target)
    elif installed:
        # A fresh index was installed but the restored manifest does not claim it.
        shutil.rmtree(target, ignore_errors=True)


def _record_index_in_manifest(store_path: str | Path, result: VariantIndexResult) -> None:
    """Rewrite `manifest.json`'s provenance in place, atomically and durably
    (`model.files.replace_durably`)."""
    path = Path(store_path) / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    provenance = dict(data.get("provenance", {}))
    ragged = dict(provenance.get("ragged", {}))
    ragged["by_variant"] = result.provenance()
    provenance["ragged"] = ragged
    data["provenance"] = provenance
    # In-place, so the release keeps whatever it declared -- written in the
    # vocabulary this build writes, never the retired `full` (#298).
    normalise_coverage(data)
    replace_durably(path, json.dumps(data, indent=2) + "\n")


def _suspend_consolidated_metadata(data_path: Path) -> list[tuple[str, str]]:
    """Take every consolidated record out of the way so the write seam allows the build.

    The seam refuses *any* write beneath a record (it cannot keep one up to
    date).  The augment path is the one writer that promises to refresh it, so
    it removes the record first and puts a regenerated one back once the group
    and manifest are complete.  A Zarr v2 record is its own ``.zmetadata`` file
    and is renamed aside; a Zarr v3 record lives inside the group's own
    ``zarr.json``, so that file is copied and rewritten **without** the
    ``consolidated_metadata`` key rather than removed (removing it would delete
    the group's metadata too).
    """
    suspended: list[tuple[str, str]] = []
    # Backups live in the release directory, not inside `data.zarr`: a stray
    # file under the store's root pollutes zarr's own tree walk.
    backup_dir = data_path.parent / ".variant-index-backup"
    for record in store_arrays.consolidated_metadata_records(data_path):
        if record.name == "zarr.json":
            backup_dir.mkdir(exist_ok=True)
            backup = backup_dir / f"{len(suspended)}-{record.name}"
            shutil.copy2(record, backup)
            data = json.loads(record.read_text(encoding="utf-8"))
            data.pop("consolidated_metadata", None)
            temporary = record.with_name(f"{record.name}.variant-index.tmp")
            temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, record)
        else:
            backup = record.with_name(f"{record.name}.variant-index.bak")
            os.replace(record, backup)
        suspended.append((str(record), str(backup)))
    return suspended


def _restore_consolidated_metadata(suspended: list[tuple[str, str]]) -> None:
    for record, backup in suspended:
        os.replace(backup, record)


def _refresh_consolidated_metadata(data_path: Path, suspended: list[tuple[str, str]]) -> None:
    """Re-consolidate every suspended group, then drop the backups.

    Re-consolidating regenerates the record from the live metadata, so the
    refreshed record describes the new `by_variant` group the install added --
    atomically with the manifest rewrite that ran just before it.
    """
    if not suspended:
        return
    for record, backup in suspended:
        group_dir = Path(record).parent
        zarr_format = 3 if Path(record).name == "zarr.json" else 2
        store_arrays.consolidate_group_metadata(group_dir, zarr_format=zarr_format)
        Path(backup).unlink(missing_ok=True)
    backup_dir = Path(suspended[0][1]).parent
    if backup_dir.name == ".variant-index-backup" and not any(backup_dir.iterdir()):
        backup_dir.rmdir()
