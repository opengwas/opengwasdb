"""`opengwasdb repair-sample-sizes`: write per-variant N into a 0.4.0 Store Release built
without it (#588, epic #579, spec §21.4, ADR 0118).

A release built before #585/#586 holds every association of its sources but not their
rows' N. A rebuild of OGS-00011 takes 39 h; this re-reads only the Analyses whose source
N varies and adds what the N-aware builder would have written, in a copy of the release
whose every other file is proven unchanged, then swapped in.

- **Refused before anything is written**: a Reference-Completed release (a completion
  made without N is stale, and must be redone after the repair), one that already
  carries N, one before 0.4.0, and one with a stale artefact beside it that this command
  does not own. Inputs are the build's own: its manifest, Byte Genome, dbSNP table and
  Variant Reference, each held to the digest the release recorded.
- **One read per source.** An Analysis whose reader names no N column, or whose manifest
  says the column is not a sample size, is not read. Every other source is read once,
  its batches spilled to disk; a source whose N is the same on every row it yields
  stores the same N at every cell, so it stops there, once that N is judged as the
  builder judges it (below 1, or under 1% of the Analysis's `sample_size`, refuses).
- **The grid read once** (#599): the stored cells of every Analysis whose source names
  an N column are read in one banded pass over the Dense grid on the run's workers
  (`store.banded_pass`), each band's spilled, and an Analysis's join reads its own back:
  never its whole chunk column once an Analysis. Whether a source's N varies is known
  only once it is read, so the pass reads the cells of those whose N proves constant too.
- **Each cell's row, by key and z** (plan 588-join): every row is keyed as a build keys
  it (`variants.cpra.settle_sites`, against the release's Byte Genome), looked up among
  the release's CPRAs, and held to the cell it meets (`validation.fidelity.compare_cells`).
  A cell's row is the first that agrees, in source order (ADR 0072); a row that meets a
  cell but disagrees is another spelling, or one the build dropped, and is counted. A
  stored cell no row agrees with refuses the Analysis, naming it: no N is guessed. A
  GRCh38 source only: a lifted one's rows are not at their stored positions.
- **Judged and written as the builder judges and writes** (`layouts.dense.sample_size`):
  scope over the stored rows' source N, rounding, the N-below-1 refusal, provenance. Each
  flagged Analysis's whole counts are spilled to disk, `uint32`, beside the staged copy,
  and the grid is written a row band at a time, so memory never holds it whole.
- **Staged and swapped** (`store.swap.ReleaseSwap`): the release is copied (a reflink
  where the filesystem shares blocks, `rewrite.copy_release`), the copy written, stamped
  as a new release (a fresh `release_id`, `provenance.sample_size_repair` and a
  `provenance.lineage` entry), held to what the repair writes (every other file's size
  and modification time unchanged; owner, 12 Dec), and swapped in. Every run first
  settles what an interrupted one left. ``into`` writes the repaired copy to a new path
  and swaps nothing; only it accepts a subset of Analyses.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import resource
import shutil
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, replace
from datetime import UTC, datetime
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from ogquery.cpra import DECLARED_REF_CODES

from opengwasdb.admission import Gate
from opengwasdb.admission.declared import declared_rules
from opengwasdb.admission.rules import AnalysisRules
from opengwasdb.build.cpra_build import CpraBuild, named_build
from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding.banding import BYTES_PER_CELL
from opengwasdb.encoding.codec import encode_sample_sizes
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.build_manifest import (
    ManifestRow,
    manifest_row_to_analysis,
    read_manifest,
)
from opengwasdb.layouts.dense.routed_read import open_analysis_reader
from opengwasdb.layouts.hybrid.sample_size import (
    DENSE,
    OVERFLOW,
    component_encodings,
    write_dense_grid,
)
from opengwasdb.layouts.ragged.by_variant import build_variant_index, component_n_axis
from opengwasdb.layouts.ragged.zarr_csr import write_sample_size_plane
from opengwasdb.model.analyses import write_analysis_columns
from opengwasdb.model.enums import SampleSizeScope
from opengwasdb.model.sample_size import (
    SampleSizeSource,
    StoredSampleSizes,
    judge_sample_sizes,
    with_sample_size_scopes,
)
from opengwasdb.readers.interface import (
    AssociationBatch,
    SourceReader,
    StreamTally,
    association_batches,
    reader_declaration,
)
from opengwasdb.store.arrays import open_group_for_write
from opengwasdb.store.banded_pass import OpensOnce, banded_pass, grid_bands
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store.rewrite import copy_release, stamp_manifests
from opengwasdb.store.swap import (
    ReleaseSwap,
    publish_staged,
    recover_interrupted_release_swap,
    swap_release,
)
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.associations import Cells, DenseGridReader
from opengwasdb.store_reader.associations import present as present_cells
from opengwasdb.store_reader.by_variant import BY_VARIANT_GROUP
from opengwasdb.store_reader.csr import RAGGED_ZARR_PATH
from opengwasdb.store_reader.encoding.plan import (
    N_MISSING,
    NGridEncoding,
    StoreEncoding,
)
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import carries_cpra
from opengwasdb.validation.fidelity import compare_cells
from opengwasdb.variants.cpra import (
    CpraGenome,
    SnvSites,
    SourceSite,
    settle_sites,
    settle_snvs,
)
from opengwasdb.variants.dbsnp_build import BuildDbsnp, cpra_dbsnp_identity
from opengwasdb.version import __version__

log = logging.getLogger(__name__)

#: The command, as it names its staged copy, its backup and its spill beside a release.
OPERATION = "repair-sample-sizes"


class SampleSizeRepairRefusal(Exception):
    """A release or an input the repair will not act on; nothing was written."""


@dataclass(frozen=True)
class RepairInputs:
    """The build's own inputs, as its command named them (`records/build.json`'s argv):
    each is held to the digest the release recorded before any source is read."""

    manifest: Path
    byte_genome: Path
    dbsnp: Path
    variant_reference: Path | None = None
    chain_file: Path | None = None
    source_reader_capability: str | None = None
    source_assembly: str | None = None


#: The counts `AnalysisRepair.record` writes in each Analysis's line, each a non-negative
#: integer (spec §21.4): what a reader of the record, a splice among them, holds it to.
RECORD_COUNTERS = ("rows_read", "rows_routed", "rows_matched", "rows_unmatched", "cells_unreached")

#: Each `AnalysisRepair.outcome` and the counters it may set (`_repair_analysis`, `_judged`);
#: every other counter is 0, `cells_unreached` always (spec §21.4). `AnalysisRepair` holds
#: itself to this, and so does a reader of the record (`record_faults`).
OUTCOME_COUNTERS: Mapping[str, tuple[str, ...]] = {
    "no_n_column": (),
    "excluded": (),
    "raw_constant": ("rows_read",),
    "stored_constant": ("rows_read", "rows_routed", "rows_matched", "rows_unmatched"),
    "flagged": ("rows_read", "rows_routed", "rows_matched", "rows_unmatched"),
}

#: The outcome `_repair_record` writes no line for: an Analysis whose manifest opts its N
#: column out is not examined.
UNRECORDED = "excluded"

#: `provenance.sample_size_repair`'s command, and its keys as `_stamp` writes them.
COMMAND = f"opengwasdb {OPERATION}"
RECORD_KEYS = frozenset({"command", "opengwasdb_version", "inputs", "flagged", "analyses", "at"})


@dataclass(frozen=True)
class AnalysisRepair:
    """What the repair found for one Analysis (`RepairRun.analyses`)."""

    analysis_id: str
    analysis_index: int
    #: `no_n_column`, `excluded`, `raw_constant`, `stored_constant` or `flagged`.
    outcome: str
    rows_read: int = 0
    rows_routed: int = 0
    rows_matched: int = 0
    rows_unmatched: int = 0
    cells_unreached: int = 0
    seconds: float = 0.0
    #: The Analysis's `provenance.sample_size.analyses` entry, where it is flagged.
    entry: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Only an outcome's own counters are set, each a non-negative integer
        (`OUTCOME_COUNTERS`), and no more rows matched and unmatched than were routed, as
        the join counts them (`_Found`: the agreeing rows, one per cell, and the
        disagreeing, are among those keyed): a record that says otherwise is not what was
        found."""
        counted = _counted_by(self.analysis_id, self.outcome)
        wrong = [c for c in RECORD_COUNTERS if not _counts_as(getattr(self, c), c in counted)]
        if wrong:
            raise ValueError(f"{self.analysis_id!r}: {self.outcome} sets {wrong} as "
                             f"{[getattr(self, c) for c in wrong]}; it counts only "
                             f"{list(counted)}, each a non-negative integer")
        if self.rows_matched + self.rows_unmatched > self.rows_routed:
            raise ValueError(f"{self.analysis_id!r}: {self.rows_matched} matched and "
                             f"{self.rows_unmatched} unmatched rows exceed the "
                             f"{self.rows_routed} routed; each is a routed row that agreed "
                             "with the cell it met or did not (`_Found`)")

    @classmethod
    def from_record(cls, line: Any) -> AnalysisRepair:
        """The finding a line of `provenance.sample_size_repair.analyses` records, held to
        what `record` writes: its keys, a written outcome, its counters; else ValueError."""
        keys = {"analysis_id", "outcome", *RECORD_COUNTERS}
        if not isinstance(line, Mapping) or set(line) != keys:
            raise ValueError(f"{line!r:.120} does not hold exactly {sorted(keys)}")
        if not isinstance(line["analysis_id"], str) or line["outcome"] == UNRECORDED:
            raise ValueError(f"{line!r:.120}: no line names an Analysis so, or is {UNRECORDED}")
        # A line records no `analysis_index` (an index is valid only in its release).
        return cls(line["analysis_id"], -1, line["outcome"],
                   **{counter: line[counter] for counter in RECORD_COUNTERS})

    @property
    def flagged(self) -> bool:
        return self.outcome == "flagged"

    def record(self) -> dict[str, Any]:
        """Its line of `provenance.sample_size_repair.analyses`."""
        return {
            "analysis_id": self.analysis_id,
            "outcome": self.outcome,
            **{counter: getattr(self, counter) for counter in RECORD_COUNTERS},
        }


def _counted_by(analysis_id: str, outcome: Any) -> tuple[str, ...]:
    counted = OUTCOME_COUNTERS.get(outcome) if isinstance(outcome, str) else None
    if counted is None:
        raise ValueError(f"{analysis_id!r}: outcome {outcome!r} is none of "
                         f"{sorted(OUTCOME_COUNTERS)}")
    return counted


def _counts_as(value: Any, counted: bool) -> bool:
    """A counter holds a non-negative integer, 0 where its outcome does not count it."""
    return type(value) is int and value >= 0 and (counted or value == 0)


@dataclass(frozen=True)
class RepairRun:
    """What one run did, for the CLI and the report."""

    store: str
    destination: str
    seconds: float
    recovered: str | None
    analyses: list[AnalysisRepair]
    copy: dict[str, Any] = field(default_factory=dict)
    release_id: str | None = None
    peak_rss_bytes: int = 0

    @property
    def flagged(self) -> list[str]:
        return [a.analysis_id for a in self.analyses if a.flagged]

    def as_dict(self) -> dict[str, Any]:
        return {
            "store": self.store,
            "destination": self.destination,
            "release_id": self.release_id,
            "seconds": round(self.seconds, 3),
            "recovered": self.recovered,
            "flagged": self.flagged,
            "copy": self.copy,
            "peak_rss_bytes": self.peak_rss_bytes,
            "analyses": [{**a.record(), "seconds": round(a.seconds, 3)} for a in self.analyses],
        }


# ── The read: one pass over a source, served to Pass 1 and Pass 2 ──────────────────


class ReadOnce:
    """One source read once, its batches spilled to ``spill`` as read, then replayed a
    batch at a time to the key join. Held in memory: one batch, and whether its N vary
    (`raw_varies`). ``close`` removes the spill."""

    def __init__(self, reader: SourceReader, spill: Path) -> None:
        self._reader = reader
        self._spill = spill
        self.tally = StreamTally()
        batches = association_batches(reader, self.tally)
        if batches is None:
            raise SampleSizeRepairRefusal(
                f"{type(reader).__name__} reads no association batches; the repair reads "
                "each source once, as batches (#318)"
            )
        sizes = _RawSizes()
        with spill.open("wb") as out:
            for batch in batches:
                pickle.dump(batch, out, protocol=pickle.HIGHEST_PROTOCOL)
                sizes.add(batch)
        self.n_rows = sizes.rows
        self.raw_varies = sizes.varies
        self.raw_constant = sizes.constant
        self.reference_declared = reader_declaration(reader)

    @property
    def sample_size_column(self) -> str | None:
        return self._reader.sample_size_column

    def stream_association_batches(
        self, tally: StreamTally | None = None
    ) -> Iterator[AssociationBatch]:
        if tally is not None:
            tally.faults = self.tally.faults
            tally.frequencies = self.tally.frequencies
            tally.indel_rows_kept_by_hm_code = self.tally.indel_rows_kept_by_hm_code
        with self._spill.open("rb") as spilled:
            while True:
                try:
                    batch = pickle.load(spilled)
                except EOFError:
                    return
                yield batch

    def close(self) -> None:
        self._spill.unlink(missing_ok=True)


class _RawSizes:
    """Whether a source's N, over every row its reader yields, vary at all, judged a
    batch at a time: if not, the rows it stores hold the same N, so it is
    `analysis_level` unread further."""

    def __init__(self) -> None:
        self.rows = 0
        self._present = 0
        self._first: float | None = None
        self._differs = False

    def add(self, batch: AssociationBatch) -> None:
        self.rows += len(batch)
        if batch.n is None:
            return
        n = np.asarray(batch.n, np.float64)
        present = n[~np.isnan(n)]
        if not len(present):
            return
        if self._first is None:
            self._first = float(present[0])
        self._present += len(present)
        self._differs = self._differs or bool(np.any(present != self._first))

    @property
    def varies(self) -> bool:
        return self._present > 0 and (self._present != self.rows or self._differs)

    @property
    def constant(self) -> float | None:
        """The one N every row holds, where they do not vary; None where none holds one."""
        return None if self.varies else self._first


# ── Where an Analysis's cells are, and how its N is written: a layout's sink ──────


@dataclass(frozen=True)
class StoredCells:
    """One Analysis's stored cells across a release's components, ascending by shared
    variant index: each cell's component (``part``), its place there (a grid row, or a
    CSR position), and its decoded z and SE. ``row`` is the cell's row as the judge
    numbers a component's (`StoredSampleSizes`): a Dense grid row, or an Overflow cell's
    Variant Index."""

    shared: np.ndarray
    part: np.ndarray
    place: np.ndarray
    z: np.ndarray
    se: np.ndarray
    row: np.ndarray


class SampleSizeSink(Protocol):
    """A layout's reading of an Analysis's stored cells and its writing of their N: the
    one seam between the repair and a layout (#588). The Dense sink is the Dense grid's;
    a Hybrid's adds its Ragged Overflow's `n` plane (#586)."""

    def encodings(self) -> tuple[StoreEncoding, ...]:
        """The plan of each component, in `StoredCells.part` order."""
        ...

    def read_cells(self, columns: Sequence[int], spill_dir: Path,
                   n_workers: int) -> SampleSizeSink:
        """The sink, the Dense grid's stored cells of ``columns`` read once, in bands,
        across ``n_workers``, and spilled under ``spill_dir`` (`_DenseCells`), for
        `stored` to read an Analysis's back."""
        ...

    def stored(self, analysis_index: int) -> StoredCells:
        """The Analysis's stored cells in the source release, of those `read_cells` read."""
        ...

    def writes(self) -> tuple[str, ...]:
        """The files `write` adds or changes, as patterns relative to the release."""
        ...

    def spill(self, spill_dir: Path, analysis_index: int, rows: Sequence[np.ndarray],
              whole: Sequence[np.ndarray], places: Sequence[np.ndarray]) -> None:
        """Spill one flagged Analysis's judged whole counts, per component: its rows as
        the judge numbered them, and the place each is stored at."""
        ...

    def write(self, staged: Path, flagged: Sequence[int], spill_dir: Path,
              n_workers: int = 1) -> None:
        """Write the N of the ``flagged`` Analyses into the staged copy, and declare it."""
        ...


@dataclass(frozen=True)
class DenseSink:
    """The Dense grid of a Dense release, or of a Hybrid's Dense Component
    (``component``), whose rows map to the shared axis through ``to_shared``."""

    release: Path
    component: Path
    encoding: StoreEncoding
    n_rows: int
    to_shared: np.ndarray | None = None
    #: The stored cells `read_cells` spilled, None until it has.
    cells: _SpilledCells | None = None

    def encodings(self) -> tuple[StoreEncoding, ...]:
        return (self.encoding,)

    def read_cells(self, columns: Sequence[int], spill_dir: Path, n_workers: int) -> DenseSink:
        return replace(self, cells=_read_dense_cells(self, columns, spill_dir, n_workers))

    def stored(self, analysis_index: int) -> StoredCells:
        if self.cells is None:
            raise RuntimeError(f"{self.component}: the Dense cells were not read (read_cells)")
        held, z, se = self.cells.column(analysis_index)
        shared = held if self.to_shared is None else self.to_shared[held].astype(np.int64)
        return StoredCells(shared, np.zeros(len(held), np.int8), held, z, se, held)

    def writes(self) -> tuple[str, ...]:
        """The `n` grid's array, under the component (the release, or a Hybrid's Dense
        Component), and the component's manifest."""
        within = self.component.relative_to(self.release).as_posix()
        prefix = "" if within == "." else f"{within}/"
        return (f"{prefix}data.zarr/n/*", f"{prefix}manifest.json")

    def spill(self, spill_dir: Path, analysis_index: int, rows: Sequence[np.ndarray],
              whole: Sequence[np.ndarray], places: Sequence[np.ndarray]) -> None:
        column = np.full(self.n_rows, N_MISSING, dtype=np.uint32)
        column[places[DENSE]] = encode_sample_sizes(whole[DENSE])
        _save(spill_dir / f"{analysis_index}.dense.npy", column)

    def write(self, staged: Path, flagged: Sequence[int], spill_dir: Path,
              n_workers: int = 1) -> None:
        component = staged / self.component.relative_to(self.release)
        self.write_grid(component, flagged, spill_dir)
        _declare_n_grid(component / "manifest.json", flagged)

    def write_grid(self, component: Path, flagged: Sequence[int], spill_dir: Path) -> None:
        """The flagged Analyses' spilled columns, memory-mapped, as the component's `n`
        grid (#586's `write_dense_grid`, which reads them a row band at a time)."""
        columns = [np.load(spill_dir / f"{index}.dense.npy", mmap_mode="r") for index in flagged]
        group = OpenGWASDBStore(component, open_store(component).manifest).arrays(mode="a")
        write_dense_grid(group, columns, self.n_rows)


@dataclass(frozen=True)
class _SpilledCells:
    """The stored cells of a Dense grid's ``columns`` (`analysis_index`, ascending), as one
    banded pass read them (`_read_dense_cells`): band ``b`` (rows ``bands[b]``) spilled
    under ``directory``, column after column, each one's present rows ascending: its rows
    (`uint32`), and its z and SE as the Association Reader decodes them (``dtypes``), a raw
    file a plane, so a column's slice of a band is one read at an offset; ``counts[b, k]``
    cells of column ``k`` in band ``b``."""

    directory: Path
    columns: np.ndarray
    bands: tuple[tuple[int, int], ...]
    counts: np.ndarray
    dtypes: tuple[str, str]

    def column(self, analysis_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One column's present rows (`int64`), z and SE (`float64`), read back a band at
        a time, as `DenseGridReader.inspect` of the whole column gives them."""
        k = self._place(analysis_index)
        offsets = self.counts[:, :k].sum(axis=1)
        parts = [self._read(r0, int(offsets[b]), int(self.counts[b, k]))
                 for b, (r0, _) in enumerate(self.bands) if self.counts[b, k]]
        if not parts:
            return np.empty(0, np.int64), np.empty(0), np.empty(0)
        return (np.concatenate([p[0] for p in parts]).astype(np.int64),
                np.concatenate([p[1] for p in parts]).astype(np.float64),
                np.concatenate([p[2] for p in parts]).astype(np.float64))


    def _place(self, analysis_index: int) -> int:
        k = int(np.searchsorted(self.columns, analysis_index))
        if k == len(self.columns) or int(self.columns[k]) != analysis_index:
            raise RuntimeError(f"Analysis {analysis_index}'s Dense cells were not read")
        return k

    def _read(self, r0: int, lo: int, count: int) -> tuple[np.ndarray, ...]:
        """``count`` cells from the ``lo``-th of band ``r0``'s files, one read a plane."""
        planes = (("rows", np.dtype(np.uint32)), ("z", np.dtype(self.dtypes[0])),
                  ("se", np.dtype(self.dtypes[1])))
        return tuple(np.fromfile(self.directory / f"{r0}.{name}", dtype=dtype, count=count,
                                 offset=lo * dtype.itemsize) for name, dtype in planes)


@dataclass(frozen=True)
class _DenseCells(OpensOnce):
    """One band of `_read_dense_cells`: rows ``[r0, r1)`` of the grid's ``columns``, read
    once through the Association Reader (`inspect`, every plane a cross read of the
    band's chunks), and each column's present cells (`present`) spilled, a file a plane."""

    component: str
    encoding: StoreEncoding
    columns: np.ndarray
    directory: str

    def band(self, r0: int, r1: int) -> tuple[np.ndarray, str, str]:
        grid = self.opened(self._open)
        found = grid.inspect(Cells.cross(np.arange(r0, r1, dtype=np.int64), self.columns),
                             expect_spaces=grid.spaces)
        shape = (len(self.columns), r1 - r0)
        z, se = np.asarray(found.z).reshape(shape), np.asarray(found.se).reshape(shape)
        if not np.array_equal(np.asarray(found.variant_index).reshape(shape)[:, 0],
                              np.full(len(self.columns), r0)):
            raise RuntimeError(f"{self.component}: rows {r0}-{r1} were not read column-major")
        held = present_cells(z, se)
        _, rows = np.nonzero(held)  # column-major: each column's rows, ascending
        for name, values in (("rows", (rows + r0).astype(np.uint32)), ("z", z[held]),
                             ("se", se[held])):
            path = Path(self.directory) / f"{r0}.{name}"
            values.tofile(path.with_name(path.name + ".tmp"))
            path.with_name(path.name + ".tmp").replace(path)
        counts: np.ndarray = held.sum(axis=1).astype(np.int64)
        return counts, z.dtype.str, se.dtype.str

    def _open(self) -> DenseGridReader:
        store = open_store(Path(self.component))
        return DenseGridReader.open(store.arrays(mode="r"), self.encoding,
                                    source=f"Dense grid {self.component}")


def _read_dense_cells(
    sink: DenseSink, columns: Sequence[int], spill_dir: Path, n_workers: int
) -> _SpilledCells:
    """The stored cells of the grid's ``columns``, read in one banded pass across
    ``n_workers`` forked workers (`store.banded_pass`, #599) and spilled under
    ``spill_dir``: every chunk the columns share read once, never once per Analysis.
    On OGS-00011 at 32 workers, the 1,558 columns read for N took one 293 s pass reading
    127 GiB, at 54 GiB peak PSS, where the 955 flagged Analyses read one by one would take
    about 1,340 s and 7.0 TiB (64 of them: 90 s, 482 GiB), and an Analysis reads its cells
    back in about 1 s. On disk, 12 bytes a present cell (its row, its `float32` z and SE):
    138 GB there, removed with the run's spill."""
    if sink.n_rows >= 2**32:
        raise SampleSizeRepairRefusal(f"{sink.component}: {sink.n_rows} rows spill as uint32")
    wanted = np.asarray(sorted(columns), dtype=np.int64)
    spill_dir.mkdir(parents=True, exist_ok=True)
    z = open_store(sink.component).arrays(mode="r")["z"]
    bands = grid_bands(sink.n_rows, len(wanted), inner_chunk_of(z)[0]) if len(wanted) else []
    work = _DenseCells(str(sink.component), sink.encoding, wanted, str(spill_dir))
    height = max((r1 - r0 for r0, r1 in bands), default=0)
    results = list(banded_pass(work, bands, n_workers, what="the repair's stored Dense cells",
                               band_bytes=BYTES_PER_CELL * height * len(wanted),
                               result_bytes=8 * len(wanted)))
    dtypes = {(z, se) for _, z, se in results} or {("<f4", "<f4")}
    if len(dtypes) != 1:
        raise RuntimeError(f"{sink.component}: bands decoded z and SE as {sorted(dtypes)}")
    held = np.asarray([counts for counts, _, _ in results],
                      dtype=np.int64).reshape(len(bands), len(wanted))
    return _SpilledCells(spill_dir, wanted, tuple(bands), held, dtypes.pop())


def _declare_n_grid(manifest_path: Path, flagged: Sequence[int]) -> None:
    """The component's plan, `encoding.n_grid` declaring its columns (ADR 0117)."""
    if not flagged:
        return
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["encoding"]["n_grid"] = NGridEncoding(tuple(flagged)).to_manifest()
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _save(path: Path, values: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, values)
    tmp.replace(path)


@dataclass(frozen=True)
class HybridSink:
    """A Hybrid release's cells: its Dense Component's grid, whose rows map to the
    shared axis through `dense_to_shared.npy`, and its root's Ragged Overflow, one CSR
    row per association. Writing the Overflow's `n` plane is #586's writer's."""

    release: Path
    dense: DenseSink
    root_encoding: StoreEncoding

    def encodings(self) -> tuple[StoreEncoding, ...]:
        return (self.dense.encoding, self.root_encoding)

    def read_cells(self, columns: Sequence[int], spill_dir: Path, n_workers: int) -> HybridSink:
        """Its Dense Component's cells read once (`DenseSink.read_cells`); an Analysis's
        Overflow cells, one run of the CSR each, are read with it (`stored`)."""
        return replace(self, dense=self.dense.read_cells(columns, spill_dir, n_workers))

    def stored(self, analysis_index: int) -> StoredCells:
        dense = self.dense.stored(analysis_index)
        overflow = _overflow_cells(self.release, self.root_encoding, analysis_index)
        parts = [dense, overflow]
        shared = np.concatenate([p.shared for p in parts])
        order = np.argsort(shared, kind="stable")
        if len(shared) and np.any(np.diff(shared[order]) == 0):
            raise SampleSizeRepairRefusal(
                f"{self.release}: Analysis {analysis_index} has a variant stored in both "
                "its Dense Component and its Overflow"
            )
        joined = [
            np.concatenate([getattr(p, name) for p in parts])[order]
            for name in ("part", "place", "z", "se", "row")
        ]
        return StoredCells(shared[order], *joined)

    def writes(self) -> tuple[str, ...]:
        """The Dense Component's grid, the Overflow's `n` plane, and its by-variant copy,
        rebuilt whole (`build_variant_index`)."""
        return (
            *self.dense.writes(), f"{RAGGED_ZARR_PATH}/n/*",
            f"{RAGGED_ZARR_PATH}/{BY_VARIANT_GROUP}/*",
        )

    def spill(self, spill_dir: Path, analysis_index: int, rows: Sequence[np.ndarray],
              whole: Sequence[np.ndarray], places: Sequence[np.ndarray]) -> None:
        """The Dense Component's column as a Dense release's (`DenseSink.spill`), and the
        Overflow's cells by CSR position."""
        self.dense.spill(spill_dir, analysis_index, rows, whole, places)
        path = spill_dir / f"{analysis_index}.overflow.npz"
        tmp = path.with_name(f"{analysis_index}.overflow.tmp.npz")
        np.savez(tmp, place=places[OVERFLOW], whole=whole[OVERFLOW])
        tmp.replace(path)

    def write(self, staged: Path, flagged: Sequence[int], spill_dir: Path,
              n_workers: int = 1) -> None:
        """#586's writers, as `build-hybrid` calls them: the Dense Component's grid, the
        Overflow's plane and its by-variant copy rebuilt from it on ``n_workers``, and each
        component's half of the plan (`component_encodings`)."""
        if not flagged:
            return
        dense = staged / self.dense.component.relative_to(self.release)
        self.dense.write_grid(dense, flagged, spill_dir)
        _write_overflow_plane(staged, flagged, spill_dir, n_workers)
        dense_plan, root_plan = component_encodings(self.root_encoding, flagged)
        _set_encoding(dense / "manifest.json", dense_plan)
        _set_encoding(staged / "manifest.json", root_plan)


class _OverflowCodes(Mapping[int, np.ndarray]):
    """Each flagged Analysis's Overflow segment of `n` codes, built from its spill when
    asked: missing at every CSR row but its stored cells."""

    def __init__(self, spill_dir: Path, flagged: Sequence[int], offsets: np.ndarray) -> None:
        self._dir, self._flagged, self._offsets = spill_dir, list(flagged), offsets
        self._held = set(self._flagged)
        #: The last segment built: the writer asks for a segment once per region it spans.
        self._last: tuple[int, np.ndarray] | None = None

    def __getitem__(self, index: int) -> np.ndarray:
        if index not in self._held:
            raise KeyError(index)
        if self._last is None or self._last[0] != index:
            self._last = (index, self._segment(index))
        return self._last[1]

    def _segment(self, index: int) -> np.ndarray:
        start, stop = int(self._offsets[index]), int(self._offsets[index + 1])
        segment = np.full(stop - start, N_MISSING, dtype=np.uint32)
        with np.load(self._dir / f"{index}.overflow.npz") as data:
            segment[data["place"] - start] = encode_sample_sizes(data["whole"])
        return segment

    def __iter__(self) -> Iterator[int]:
        return iter(self._flagged)

    def __len__(self) -> int:
        return len(self._flagged)


def _write_overflow_plane(
    staged: Path, flagged: Sequence[int], spill_dir: Path, n_workers: int = 1
) -> None:
    """The Overflow's `n` plane (`write_sample_size_plane`), then its by-variant copy
    rebuilt from it (`build_variant_index`, on ``n_workers``), as `build-hybrid` writes
    them."""
    root = open_group_for_write(staged / RAGGED_ZARR_PATH, "a")
    offsets = np.asarray(root["offsets"][:], dtype=np.int64)
    write_sample_size_plane(root, offsets, _OverflowCodes(spill_dir, flagged, offsets))
    n_axis = component_n_axis(staged)
    shutil.rmtree(staged / RAGGED_ZARR_PATH / BY_VARIANT_GROUP)
    build_variant_index(staged, n_axis=n_axis, spill_dir=spill_dir / "by-variant",
                        n_workers=n_workers)


def _set_encoding(manifest_path: Path, plan: StoreEncoding) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["encoding"] = plan.to_manifest()
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


#: Each process's Overflow reader, by its pid and release: opened once a process, never
#: once an Analysis, and a forked worker's never its parent's.
_OVERFLOW_READERS: dict[tuple[int, str], Any] = {}


def _overflow_reader(release: Path, encoding: StoreEncoding) -> Any:
    from ogquery.associations.csr import CsrReader

    key = (os.getpid(), str(release))
    if key not in _OVERFLOW_READERS:
        _OVERFLOW_READERS[key] = CsrReader.open(release, encoding,
                                                source=f"Overflow of {release}")
    return _OVERFLOW_READERS[key]


def _overflow_cells(release: Path, encoding: StoreEncoding, analysis_index: int) -> StoredCells:
    """One Analysis's present Overflow rows, its one run of the CSR (the Overflow is held
    Analysis by Analysis, so its chunks are shared only at a run's two ends): each one's
    CSR position is its place."""
    reader = _overflow_reader(release, encoding)
    found = reader.inspect(Cells.analysis(analysis_index), expect_spaces=reader.spaces)
    z, se = np.asarray(found.z, np.float64), np.asarray(found.se, np.float64)
    held = np.flatnonzero(present_cells(z, se))
    start = int(reader.structure.offsets[analysis_index])
    shared = np.asarray(found.variant_index, np.int64)[held]
    return StoredCells(
        shared, np.ones(len(held), np.int8), start + held, z[held], se[held], shared
    )


def sink_for(release: OpenGWASDBStore) -> SampleSizeSink:
    """The release's layout's sink; a layout the repair cannot write is refused."""
    layout = release.manifest.primary_layout
    if layout is PrimaryStorageLayout.DENSE:
        return DenseSink(
            release.path, release.path, release.manifest.encoding, _grid_rows(release)
        )
    if layout is PrimaryStorageLayout.HYBRID:
        component = release.dense_component()
        dense = DenseSink(
            release.path, component.path, component.manifest.encoding, _grid_rows(component),
            np.load(component.path / "dense_to_shared.npy").astype(np.int64),
        )
        return HybridSink(release.path, dense, release.manifest.encoding)
    raise SampleSizeRepairRefusal(
        f"{release.path} is a {layout.value} release; the repair writes Dense and Hybrid ones"
    )


def _grid_rows(component: OpenGWASDBStore) -> int:
    """The Dense grid's rows, as its `z` plane holds them."""
    return int(component.arrays(mode="r")["z"].shape[0])


# ── Refusals before anything is written ─────────────────────────────────────────


def refuse_unrepairable(path: Path) -> OpenGWASDBStore:
    """The release at ``path``, opened, unless the repair will not touch it (module
    docstring): its stamp and completion state are read from its manifest as written,
    before the Store Reader opens it, which refuses either in other words."""
    try:
        raw = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SampleSizeRepairRefusal(f"{path}: no readable manifest.json ({exc})") from exc
    version = str(raw.get("format_version"))
    if not carries_cpra(version):
        raise SampleSizeRepairRefusal(
            f"{path} is format {version}; only a 0.4.0 release holds per-variant N "
            "(ADR 0117), so rebuild it at 0.4.0"
        )
    if raw.get("completion_state") == CompletionState.REFERENCE_COMPLETED.value:
        raise SampleSizeRepairRefusal(
            f"{path} is Reference-Completed: N changes the imputed SEs, so a completion "
            "made without N is stale. Repair its Observed-Only release, then complete that "
            "again"
        )
    release = open_store(path)
    _refuse_carried_n(release)
    return release


def _refuse_carried_n(release: OpenGWASDBStore) -> None:
    carried = _carried_n(release)
    if carried:
        raise SampleSizeRepairRefusal(
            f"{release.path} already carries per-variant N ({', '.join(carried)}); the "
            "repair writes it into a release built without it"
        )


def _carried_n(release: OpenGWASDBStore) -> list[str]:
    """Each sign that a release holds per-variant N already."""
    manifests = [release]
    if release.manifest.primary_layout is PrimaryStorageLayout.HYBRID:
        manifests.append(release.dense_component())
    found = [
        f"{store.path.name}'s encoding.{key}"
        for store in manifests
        for key, value in (("n_grid", store.manifest.encoding.n_grid),
                           ("n", store.manifest.encoding.n))
        if value is not None
    ]
    if "sample_size" in release.manifest.provenance:
        found.append("provenance.sample_size")
    scopes = {row.get("sample_size_scope") for row in read_analyses(release.analyses_path).rows}
    if SampleSizeScope.VARIANT_LEVEL.value in scopes:
        found.append("a variant_level Analysis")
    return found


def refuse_stale_beside(target: Path, swap: ReleaseSwap) -> None:
    """Refuse a sibling of ``target`` named for it (``.{name}.*``) that this command does
    not own: another tool's staging, checkpoint or backup, which only its owner can say
    is dead. A release lock under a parent's `.release-locks/` naming a live process
    refuses too; one naming a dead process is ignored, and the log says so."""
    owned = {path.name for path in swap.owned()} | {f".{target.name}.{OPERATION}.spill"}
    stale = sorted(
        entry.name for entry in target.parent.iterdir()
        if entry.name.startswith(f".{target.name}.") and entry.name not in owned
    )
    if stale:
        raise SampleSizeRepairRefusal(
            f"beside {target} lie {', '.join(stale)}, which {OPERATION} does not own; "
            "their owner must remove them first"
        )
    for lock in _release_locks(target):
        _judge_lock(lock)


def _release_locks(target: Path) -> list[Path]:
    store_id = _store_id(target)
    return [
        parent / ".release-locks" / f"{store_id}.lock"
        for parent in (target.parent, target.parent.parent)
        if store_id and (parent / ".release-locks" / f"{store_id}.lock").is_file()
    ]


def _store_id(target: Path) -> str | None:
    try:
        return str(json.loads((target / "manifest.json").read_text(encoding="utf-8"))["store_id"])
    except (OSError, KeyError, ValueError):
        return None


def _judge_lock(lock: Path) -> None:
    """Refuse a release lock whose process is alive; say so where it is dead."""
    words = lock.read_text(encoding="utf-8").replace(",", " ").split()
    pid = int(words[1]) if len(words) > 1 and words[0] == "pid" and words[1].isdigit() else None
    if pid is None:
        raise SampleSizeRepairRefusal(f"{lock} names no pid; inspect it and remove it")
    if _alive(pid):
        raise SampleSizeRepairRefusal(f"{lock} is held by the live process {pid}")
    log.warning("ignoring the stale release lock %s: its process %d is not running", lock, pid)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ── The build's inputs, held to what the release recorded ───────────────────────


def _require_recorded_inputs(
    release: OpenGWASDBStore, inputs: RepairInputs, cpra: CpraBuild, naming: BuildDbsnp
) -> None:
    """Refuse an input whose digest differs from the one the release recorded."""
    provenance = release.manifest.provenance
    recorded = provenance.get("reference_sequence", {})
    faults = []
    if (recorded.get("digest"), recorded.get("sha256")) != (cpra.digest, cpra.data_sha256):
        faults.append(f"--byte-genome {inputs.byte_genome} is not the Byte Genome it recorded")
    if cpra_dbsnp_identity(provenance.get("dbsnp", {})) != cpra_dbsnp_identity(naming.identity):
        faults.append(f"--dbsnp {inputs.dbsnp} is not the dbSNP table it recorded")
    faults.extend(_reference_faults(provenance, inputs.variant_reference))
    if faults:
        raise SampleSizeRepairRefusal(f"{release.path}: " + "; ".join(faults))


def _reference_faults(provenance: Mapping[str, Any], given: Path | None) -> list[str]:
    from opengwasdb.layouts.hybrid.checkpoint import input_identity

    recorded = provenance.get("build_inputs", {}).get("variant_reference_sha256")
    named = provenance.get("variant_reference")
    if given is None:
        return ["it was built with a Variant Reference; give it"] if recorded or named else []
    if recorded is None:
        return [f"it records no Variant Reference digest to hold {given} to"]
    if input_identity(given)["sha256"] != recorded:
        return [f"--variant-reference {given} is not the Variant Reference it recorded"]
    return []


def _manifest_rows(
    release: OpenGWASDBStore, inputs: RepairInputs
) -> tuple[dict[int, ManifestRow], dict[str, AnalysisRules]]:
    """The build manifest's rows by `analysis_index`, held to the release's Analyses."""
    rows = read_manifest(
        inputs.manifest, default_source_reader_capability=inputs.source_reader_capability,
        default_source_assembly=inputs.source_assembly,
    )
    rules = declared_rules(
        inputs.manifest, {row.trait_id: row.source_reader_capability for row in rows}
    )
    held = {r["analysis_id"]: int(r["analysis_index"])
            for r in read_analyses(release.analyses_path).rows}
    named = {row.trait_id for row in rows}
    if named != set(held):
        raise SampleSizeRepairRefusal(
            f"{inputs.manifest} names {len(named)} Analyses and {release.path} holds "
            f"{len(held)}; {len(named ^ set(held))} differ: it is not this release's manifest"
        )
    return {held[row.trait_id]: row for row in rows}, rules



# ── One Analysis: read, key, match, prove, judge, spill ─────────────────────────


@dataclass(frozen=True)
class _Context:
    """What every worker reads, inherited at fork."""

    rows: Mapping[int, ManifestRow]
    rules: Mapping[str, AnalysisRules]
    cpra: CpraBuild
    sink: SampleSizeSink
    axis_path: Path
    spill_dir: Path


def _reader(context: _Context, row: ManifestRow) -> tuple[Gate, SourceReader]:
    """The Analysis's source reader, under its Admission's gate, as the build opened it."""
    gate = Gate(context.rules[row.trait_id].judging_positions_on(row.source_assembly))
    return gate, open_analysis_reader(row.source, gate, flags_unplaced=True)


def _reads_n(context: _Context, index: int) -> bool:
    """Whether the Analysis's source is read for its N (`_repair_analysis`): its manifest
    does not opt its column out, and its reader names one. Only these Analyses' stored
    cells are read (`SampleSizeSink.read_cells`)."""
    row = context.rows[index]
    return not row.sample_size_exclusion_reason and (
        _reader(context, row)[1].sample_size_column is not None)


def _repair_analysis(context: _Context, index: int) -> AnalysisRepair:
    started = time.perf_counter()
    row = context.rows[index]
    if row.sample_size_exclusion_reason:
        return AnalysisRepair(row.trait_id, index, "excluded")
    gate, reader = _reader(context, row)
    if reader.sample_size_column is None:
        return AnalysisRepair(row.trait_id, index, "no_n_column")
    read = ReadOnce(reader, context.spill_dir / f"{index}.batches")
    try:
        if not read.raw_varies:
            _judge_constant(context, row, read)
            return AnalysisRepair(row.trait_id, index, "raw_constant", rows_read=read.n_rows)
        matched = _matched(context, row, index, read, gate)
    finally:
        read.close()
    outcome = _judged(context, row, index, matched)
    return replace(outcome, rows_read=read.n_rows, seconds=time.perf_counter() - started)


def _judge_constant(context: _Context, row: ManifestRow, read: ReadOnce) -> None:
    """A source whose every row holds one N, judged as the builder judges the N its cells
    store, every one of them that one N (`judge_sample_sizes`): below 1, or under 1% of
    the Analysis's `sample_size`, it refuses the repair as it refuses a build. A column
    the manifest says is no sample size never reaches here (`excluded`); one no row
    reports an N in holds none to judge, as in the build."""
    if read.raw_constant is None:
        return
    others = len(context.sink.encodings()) - 1
    stored = [StoredSampleSizes(np.zeros(1, np.int64), np.array([read.raw_constant])),
              *[StoredSampleSizes.none()] * others]
    _judge(row, {0: stored}, read.sample_size_column,
           [[f"(each of its {read.n_rows})"], *[[]] * others])


def _judge(
    row: ManifestRow, stored: Mapping[int, Sequence[StoredSampleSizes]], column: str | None,
    keys: Sequence[Sequence[str]],
) -> Any:
    """`judge_sample_sizes` of one Analysis, its refusal the repair's: nothing is written
    and the command exits 1, naming the Analysis and the row as a build would."""
    try:
        return judge_sample_sizes(
            stored, [manifest_row_to_analysis(row)],
            {row.trait_id: SampleSizeSource(row.file_path, column, "")}, keys,
        )
    except ValueError as refusal:
        raise SampleSizeRepairRefusal(f"{refusal}; nothing was swapped") from refusal


@dataclass(frozen=True)
class _Matched:
    """An Analysis's stored cells, each with the source row that is its: ``cell``
    indexes the stored cells, and ``n`` and ``cpras`` are each chosen row's N and CPRA.
    ``rows_keyed`` rows met a stored cell by key, of which ``rows_disagreeing`` did not
    agree with its z and SE (another spelling, or a row the build dropped)."""

    cpras: list[str]
    n: np.ndarray
    cell: np.ndarray
    stored: StoredCells
    rows_keyed: int
    rows_disagreeing: int
    column: str | None


def _matched(
    context: _Context, row: ManifestRow, index: int, read: ReadOnce, gate: Gate
) -> _Matched:
    """Each stored cell's source row, found by key and proved by its statistics (plan
    588-join): every row keyed as the build keys it (`settle_sites`), looked up among the
    release's CPRAs, and held to the cell it meets (`compare_cells`). Only rows the
    Analysis's Admission keeps are candidates (``gate``, as Pass 2 judges each batch):
    a row it dropped can agree with a cell another row holds. A cell's row is the first
    that agrees, in source order (ADR 0072). A cell no row agrees with refuses
    the Analysis: nothing is guessed."""
    if row.source_assembly != "hg38":
        raise SampleSizeRepairRefusal(
            f"Analysis {row.trait_id!r} is {row.source_assembly}: the repair keys a source's "
            "rows at their own positions, so it reads GRCh38 sources only"
        )
    stored = context.sink.stored(index)
    sidecar = _sidecar(context.axis_path)
    found = _Found()
    offset = 0
    for batch in read.stream_association_batches():
        admitted = np.asarray(gate.admit(batch), dtype=bool)
        _join_batch(context, row, read, batch, offset, stored, sidecar, found, admitted)
        offset += len(batch)
    cell, rows, n, cpras = found.first_per_cell()
    _require_every_cell(row.trait_id, stored, cell, sidecar)
    return _Matched(
        cpras, n, cell, stored, found.keyed, found.disagreeing, read.sample_size_column
    )


class _Found:
    """The rows that agree with the cell they meet, gathered batch by batch."""

    def __init__(self) -> None:
        self.keyed = 0
        self.disagreeing = 0
        self._parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def add(self, rows: np.ndarray, cells: np.ndarray, n: np.ndarray, cpras: np.ndarray,
            keyed: int) -> None:
        self.keyed += keyed
        self.disagreeing += keyed - len(rows)
        self._parts.append((rows, cells, n, cpras))

    def first_per_cell(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Each cell met, once, by the first agreeing row in source order (ADR 0072):
        ascending by cell, each cell's index, its row, its N and its CPRA."""
        columns = [
            np.concatenate([part[k] for part in self._parts]) if self._parts
            else np.empty(0, dtype=dtype)
            for k, dtype in enumerate((np.int64, np.int64, np.float64, object))
        ]
        rows, cells, n, cpras = columns
        order = np.lexsort((rows, cells))
        rows, cells, n, cpras = rows[order], cells[order], n[order], cpras[order]
        first = np.r_[True, cells[1:] != cells[:-1]] if len(cells) else np.zeros(0, bool)
        return cells[first], rows[first], n[first], [str(c) for c in cpras[first]]


def _join_batch(
    context: _Context, row: ManifestRow, read: ReadOnce, batch: AssociationBatch,
    offset: int, stored: StoredCells, sidecar: Any, found: _Found, admitted: np.ndarray,
) -> None:
    """Key one batch's rows, meet them with the stored cells, and keep each that agrees
    with the cell it meets, its z signed for ALT and its SE over the phenotype SD."""
    cpras, to_alt = _keys(batch, read.reference_declared, context.cpra.genome)
    formed = np.flatnonzero([cpra is not None for cpra in cpras.tolist()])
    shared = np.full(len(batch), -1, dtype=np.int64)
    if len(formed):
        shared[formed] = sidecar.rows_of(cpras[formed].tolist())
    cell = _cells_of(shared, stored.shared)
    met = np.flatnonzero((cell >= 0) & admitted)
    z = np.asarray(batch.z, np.float64)[met] * to_alt[met]
    se = PhenotypeSd.dividing_by(row.se_divisor).standardised(
        np.asarray(batch.se, dtype=np.float32)[met], 0, 1
    )
    agrees = np.zeros(len(met), dtype=bool)
    cells = cell[met]
    for part, encoding in enumerate(context.sink.encodings()):
        mine = np.flatnonzero(stored.part[cells] == part)
        at = cells[mine]
        agrees[mine] = compare_cells(
            encoding, stored.z[at], stored.se[at], z[mine], se[mine]
        ).agrees
    kept = met[agrees]
    n = np.full(len(batch), np.nan) if batch.n is None else np.asarray(batch.n, np.float64)
    found.add(offset + kept, cell[kept], n[kept], cpras[kept], keyed=len(met))


def _keys(
    batch: AssociationBatch, declared_by_reader: bool | None, genome: CpraGenome
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's CPRA (None where its site forms none), as a build keys it, and the sign
    that turns the row's z into its CPRA's ALT's. Its `alt` is its effect allele and its
    `ref` the other, declared the reference where the reader or the row says so; SNVs
    are settled in bulk (`settle_snvs`), every other site once (`settle_sites`). A
    reader signs z for the row's A1 (`alid_alleles`): its `ref` where the two differ in
    length or `ref` sorts first, else its `alt`."""
    size = len(batch)
    chrom = np.asarray(batch.chromosome, dtype=object)
    position = np.asarray(batch.position, dtype=np.int64)
    effect = np.asarray(batch.alt, dtype=object).astype(str)
    other = np.asarray(batch.ref, dtype=object).astype(str)
    declared = _declarations(batch, declared_by_reader)
    cpras = np.full(size, None, dtype=object)
    effect_is_alt = np.zeros(size, dtype=bool)
    snv = _snvs(effect, other)
    if snv.any():
        verdicts = settle_snvs(SnvSites(
            chrom[snv], position[snv],
            np.frombuffer("".join(effect[snv]).encode("ascii"), dtype=np.uint8),
            np.frombuffer("".join(other[snv]).encode("ascii"), dtype=np.uint8),
            np.where(declared[snv], DECLARED_REF_CODES["a2"], DECLARED_REF_CODES[None]
                     ).astype(np.uint8),
            np.zeros(int(snv.sum()), dtype=bool),
        ), genome=genome)
        cpras[snv], effect_is_alt[snv] = verdicts.cpra, verdicts.effect_is_alt
    rest = np.flatnonzero(~snv)
    sites = [
        SourceSite(str(chrom[i]), int(position[i]), str(effect[i]), str(other[i]),
                   declared="other" if declared[i] else None, lifted=False)
        for i in rest.tolist()
    ]
    settled = settle_sites(sites, genome=genome)
    for i, site in zip(rest.tolist(), sites, strict=True):
        verdict = settled[site]
        cpras[i], effect_is_alt[i] = verdict.cpra, bool(verdict.effect_is_alt)
    ref, alt = np.char.upper(other.astype(str)), np.char.upper(effect.astype(str))
    ref_is_a1 = (np.char.str_len(ref) != np.char.str_len(alt)) | (ref < alt)
    toward_effect = np.where(ref_is_a1, -1.0, 1.0)
    return cpras, toward_effect * np.where(effect_is_alt, 1.0, -1.0)


def _declarations(batch: AssociationBatch, declared_by_reader: bool | None) -> np.ndarray:
    """Whether each row declares its `ref` the genome's reference: its own declaration
    (`AssociationBatch.declared`), else its reader's for every row."""
    if batch.declared is not None:
        return np.asarray(batch.declared, dtype=bool)
    if declared_by_reader is None:
        raise SampleSizeRepairRefusal(
            "a batch whose rows declare nothing, from a reader that declares nothing: a "
            "0.4.0 build refuses such a row (#517), so no release holds it"
        )
    return np.full(len(batch), declared_by_reader, dtype=bool)


def _snvs(effect: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Which rows are SNVs as `settle_sites` judges them: one base of A, C, G or T each."""
    bases = frozenset("ACGTacgt")
    return np.fromiter(
        (e in bases and o in bases for e, o in zip(effect.tolist(), other.tolist(), strict=True)),
        dtype=bool, count=len(effect),
    )


def _sidecar(axis_path: Path) -> Any:
    from ogquery.cpra_sidecar import CpraSidecar

    sidecar = CpraSidecar.open(axis_path)
    if sidecar is None:
        raise SampleSizeRepairRefusal(f"{axis_path} carries no CPRA sidecar")
    return sidecar


def _require_every_cell(
    analysis_id: str, stored: StoredCells, cell: np.ndarray, sidecar: Any
) -> None:
    """Refuse an Analysis any of whose stored cells no source row agrees with, naming the
    first: its N would have to be guessed."""
    missing = np.setdiff1d(np.arange(len(stored.shared)), cell)
    if not len(missing):
        return
    first = int(missing[0])
    (cpra,) = sidecar.alids(np.asarray([stored.shared[first]]))
    raise SampleSizeRepairRefusal(
        f"Analysis {analysis_id!r}: {len(missing)} of its {len(stored.shared)} stored cells "
        f"meet no source row whose key, z and SE agree (first: variant {cpra}, stored "
        f"z={stored.z[first]:.6g} se={stored.se[first]:.6g}); its N is not guessed, and "
        "nothing was swapped"
    )


def _cells_of(shared: np.ndarray, stored_shared: np.ndarray) -> np.ndarray:
    """Each row's stored cell (its position in the stored cells), -1 where none."""
    at = np.searchsorted(stored_shared, shared)
    clipped = np.minimum(at, max(len(stored_shared) - 1, 0))
    hit = (shared >= 0) & (at < len(stored_shared))
    if len(stored_shared):
        hit &= stored_shared[clipped] == shared
    return np.where(hit, at, -1)


def _judged(context: _Context, row: ManifestRow, index: int, matched: _Matched) -> AnalysisRepair:
    """The matched rows' N judged as the builder judges them, across every component
    (`judge_sample_sizes`), and, where they vary, spilled as whole counts per component."""
    rows = np.arange(len(matched.cell))
    found = AnalysisRepair(
        row.trait_id, index, "stored_constant", rows_routed=matched.rows_keyed,
        rows_matched=len(rows), rows_unmatched=matched.rows_disagreeing, cells_unreached=0,
    )
    parts = _component_sizes(matched, rows, len(context.sink.encodings()))
    judged = _judge(row, {0: [part.sizes for part in parts]}, matched.column,
                    [part.names for part in parts])
    if not judged.flagged:
        return found
    context.sink.spill(
        context.spill_dir, index, judged.rows[0], judged.whole[0],
        [part.places for part in parts],
    )
    assert judged.provenance is not None
    return replace(found, outcome="flagged", entry=judged.provenance["analyses"][0])


@dataclass(frozen=True)
class _ComponentSizes:
    """One component's matched rows: their N as the judge reads them, their CPRAs by
    row for its refusal, and where each is stored."""

    sizes: StoredSampleSizes
    names: Sequence[str]
    places: np.ndarray


def _component_sizes(matched: _Matched, rows: np.ndarray, n_parts: int) -> list[_ComponentSizes]:
    """``rows`` (matched, in stored-cell order) split by the component that stores them."""
    cells = matched.cell[rows]
    stored = matched.stored
    parts = []
    for part in range(n_parts):
        mine = stored.part[cells] == part
        held = stored.row[cells][mine]
        names = [matched.cpras[i] for i in rows[mine].tolist()]
        parts.append(_ComponentSizes(
            StoredSampleSizes(held, matched.n[rows][mine]), _RowNames(held, names),
            stored.place[cells][mine],
        ))
    return parts


class _RowNames(Sequence[str]):
    """A component's rows' CPRAs, indexed by row, as a refusal names a row."""

    def __init__(self, rows: np.ndarray, names: list[str]) -> None:
        self._rows, self._names = rows, names

    def __getitem__(self, row: Any) -> Any:
        return self._names[int(np.searchsorted(self._rows, int(row)))]

    def __len__(self) -> int:
        return int(self._rows[-1]) + 1 if len(self._rows) else 0


# ── The run ──────────────────────────────────────────────────────────────────────


def repair_sample_sizes(
    store_path: str | Path,
    inputs: RepairInputs,
    *,
    into: str | Path | None = None,
    analyses: Sequence[str] | None = None,
    n_workers: int = 1,
    prove_only: bool = False,
) -> RepairRun:
    """Repair the release at ``store_path`` (module docstring); ``into`` writes the
    repaired copy there instead and swaps nothing, and only it takes ``analyses``.
    ``prove_only`` reads, routes, proves and judges every Analysis, spilling beside the
    release, and stages, writes and swaps nothing: what a run would flag, and whether
    every row meets its cell, before a copy is made."""
    started = time.perf_counter()
    source = Path(store_path).resolve()
    mode = _Mode(into=into is not None, prove_only=prove_only)
    mode.refuse_subset(analyses)
    target = source if into is None else Path(into).resolve()
    swap = ReleaseSwap(target, OPERATION)
    landed, recovered = _settle_last_run(swap)
    if landed and not mode.into:
        # The last run died after its swap, before removing the original: it is done.
        return RepairRun(str(source), str(target), time.perf_counter() - started, recovered, [])
    if mode.into and target.exists():
        raise SampleSizeRepairRefusal(f"--into {target} exists; nothing was written")
    release = refuse_unrepairable(source)
    refuse_stale_beside(target, swap)
    run = _run(release, inputs, swap, analyses, n_workers, mode)
    return replace(run, seconds=time.perf_counter() - started, recovered=recovered)


@dataclass(frozen=True)
class _Mode:
    """How a run ends: swapped in, published at ``into``, or proven and left unwritten."""

    into: bool
    prove_only: bool

    def refuse_subset(self, analyses: Sequence[str] | None) -> None:
        """A subset is never swapped into a release: it is published elsewhere or proven."""
        if analyses is not None and not (self.into or self.prove_only):
            raise SampleSizeRepairRefusal(
                "--analyses repairs a subset, which is never swapped into a release: give "
                "--into"
            )


def _settle_last_run(swap: ReleaseSwap) -> tuple[bool, str | None]:
    """Whether the last run's swap had landed, and what settling what it left did."""
    landed = swap.release.exists() and swap.backup.exists() and not swap.staged.exists()
    recovered = recover_interrupted_release_swap(swap)
    if recovered:
        log.warning("%s", recovered)
    _discard_spill(swap.release)
    return landed, recovered


def _spill_dir(target: Path) -> Path:
    return target.with_name(f".{target.name}.{OPERATION}.spill")


def _discard_spill(target: Path) -> None:
    shutil.rmtree(_spill_dir(target), ignore_errors=True)


def _run(
    release: OpenGWASDBStore, inputs: RepairInputs, swap: ReleaseSwap,
    analyses: Sequence[str] | None, n_workers: int, mode: _Mode,
) -> RepairRun:
    spill_dir = _spill_dir(swap.release)
    spill_dir.mkdir()
    try:
        with named_build(inputs.byte_genome, inputs.dbsnp, inputs.variant_reference) as (
            cpra, naming,
        ):
            assert cpra is not None and naming is not None
            _require_recorded_inputs(release, inputs, cpra, naming)
            context = _context(release, inputs, cpra, spill_dir)
            selected = _selected(context, analyses)
            context = _with_cells_read(context, selected, n_workers)
            outcomes = list(ordered_map(_repair_analysis, selected, n_workers, shared=context))
        if mode.prove_only:
            return RepairRun(str(release.path), str(swap.release), 0.0, None, outcomes,
                             peak_rss_bytes=_peak_rss())
        return _publish(release, swap, outcomes, context, inputs, mode, n_workers)
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)


def _with_cells_read(context: _Context, selected: list[int], n_workers: int) -> _Context:
    """``context``, its sink holding the stored cells of every selected Analysis whose
    source is read for its N (`_reads_n`), read once in one banded pass (#599)."""
    reads = list(ordered_map(_reads_n, selected, n_workers, shared=context))
    columns = [index for index, read in zip(selected, reads, strict=True) if read]
    sink = context.sink.read_cells(columns, context.spill_dir / "cells", n_workers)
    return replace(context, sink=sink)


def _context(
    release: OpenGWASDBStore, inputs: RepairInputs, cpra: CpraBuild, spill_dir: Path,
) -> _Context:
    rows, rules = _manifest_rows(release, inputs)
    return _Context(rows, rules, cpra, sink_for(release), release.path, spill_dir)


def _selected(context: _Context, analyses: Sequence[str] | None) -> list[int]:
    """The `analysis_index` of each Analysis to examine: all, or those named."""
    by_id = {row.trait_id: index for index, row in context.rows.items()}
    if analyses is None:
        return sorted(by_id.values())
    unknown = [a for a in analyses if a not in by_id]
    if unknown:
        raise SampleSizeRepairRefusal(f"--analyses names {', '.join(unknown)}, not in the release")
    return sorted(by_id[a] for a in analyses)


@dataclass(frozen=True)
class _Copied:
    seconds: float
    bytes_consumed: int


def _staged_copy(release: Path, staged: Path) -> _Copied:
    """The release copied to ``staged``, a reflink where the filesystem can: the free
    space the copy consumed says whether it fell back to a full copy."""
    if staged.exists():
        raise SampleSizeRepairRefusal(f"{staged} exists; a copy is never written over another")
    free = shutil.disk_usage(release.parent).free
    started = time.perf_counter()
    copy_release(release, staged)
    return _Copied(time.perf_counter() - started, free - shutil.disk_usage(release.parent).free)


def _publish(
    release: OpenGWASDBStore, swap: ReleaseSwap, outcomes: list[AnalysisRepair],
    context: _Context, inputs: RepairInputs, mode: _Mode, n_workers: int,
) -> RepairRun:
    """Stage the copy, write it on ``n_workers``, stamp it, hold it to what the repair
    writes, and swap or publish it."""
    flagged = [o.analysis_index for o in outcomes if o.flagged]
    copied = _staged_copy(release.path, swap.staged)
    try:
        before = _inventory(swap.staged)
        context.sink.write(swap.staged, flagged, context.spill_dir, n_workers)
        release_id = _stamp(release, swap.staged, outcomes, context, inputs)
        _require_only_written(swap.staged, before, context.sink.writes())
    except Exception:
        shutil.rmtree(swap.staged, ignore_errors=True)
        raise
    if mode.into:
        publish_staged(swap)
    else:
        swap_release(swap)
    return RepairRun(
        str(release.path), str(swap.release), 0.0, None, outcomes,
        copy={"seconds": round(copied.seconds, 3), "bytes_consumed": copied.bytes_consumed},
        release_id=release_id, peak_rss_bytes=_peak_rss(),
    )


#: What a repair writes in any release, beside its sink's arrays (`SampleSizeSink.writes`):
#: each manifest, for the plan and provenance; `analyses.tsv`, for the scopes; and the
#: overview page that shows them.
STAMPED = ("manifest.json", "analyses.tsv", "overview.html")


def _inventory(store: Path) -> dict[str, tuple[int, int]]:
    """Every file of ``store``: its path, size and modification time (ns)."""
    found = {}
    for path in store.rglob("*"):
        if path.is_file():
            stat = path.stat()
            found[path.relative_to(store).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return found


def _require_only_written(
    staged: Path, before: Mapping[str, tuple[int, int]], writes: Sequence[str]
) -> None:
    """Refuse a staged copy in which a file the repair does not write was added, changed
    or removed: the repair writes N and its metadata and leaves every other byte of the
    release as it was, so full validation is not needed (owner, 12 Dec)."""
    after = _inventory(staged)
    touched = sorted(
        path for path in set(before) | set(after) if before.get(path) != after.get(path)
    )
    allowed = (*STAMPED, *writes)
    stray = [path for path in touched if not any(fnmatch(path, pattern) for pattern in allowed)]
    if stray:
        raise SampleSizeRepairRefusal(
            f"{staged}: the repair changed {len(stray)} file(s) it does not write "
            f"({', '.join(stray)}); nothing was swapped"
        )


def _peak_rss() -> int:
    """The largest resident set of this process or any child it waited for, in bytes."""
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return int(max(own, children)) * 1024


def _stamp(
    release: OpenGWASDBStore, staged: Path, outcomes: list[AnalysisRepair],
    context: _Context, inputs: RepairInputs,
) -> str:
    """The staged copy's metadata: each Analysis's scope, `provenance.sample_size`, the
    repair's own record and lineage entry, and a fresh `release_id` on every manifest."""
    from opengwasdb.overview import refresh_overview_html

    flagged = {o.analysis_index for o in outcomes if o.flagged}
    _write_scopes(staged / "analyses.tsv", flagged, context.rows)
    sample_size = _sample_size_provenance(context, outcomes)
    lineage = _lineage_entry(release, outcomes)
    now = datetime.now(UTC).isoformat()
    record = _repair_record(outcomes, inputs, now)
    release_id = f"{release.manifest.store_id}-n-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"

    def edit(path: Path, data: dict[str, Any]) -> None:
        provenance = data.setdefault("provenance", {})
        provenance["lineage"] = [*provenance.get("lineage", []), {**lineage, "at": now}]
        if path.parent == staged:
            if sample_size is not None:
                provenance["sample_size"] = sample_size
            provenance["sample_size_repair"] = record

    stamp_manifests(staged, release_id, now, edit)
    refresh_overview_html(staged, read_analyses(staged / "analyses.tsv"))
    return release_id


def _write_scopes(table: Path, flagged: set[int], rows: Mapping[int, ManifestRow]) -> None:
    """`sample_size_scope` as `with_sample_size_scopes` gives it (spec §8): `variant_level`
    for a flagged Analysis, `analysis_level` for every other."""
    ordered = sorted(rows)
    scoped = with_sample_size_scopes([manifest_row_to_analysis(rows[i]) for i in ordered], flagged)
    by_id = {analysis.analysis_id: analysis.sample_size_scope for analysis in scoped}
    write_analysis_columns(table, {"sample_size_scope": [
        str(by_id[r["analysis_id"]]) for r in read_analyses(table).rows
    ]})


def _sample_size_provenance(
    context: _Context, outcomes: list[AnalysisRepair]
) -> dict[str, Any] | None:
    """`provenance.sample_size` as the builder writes it: the flagged Analyses' entries,
    in `analysis_index` order, and each Analysis whose manifest opts its column out."""
    excluded = [
        {"analysis_id": row.trait_id, "reason": row.sample_size_exclusion_reason}
        for _, row in sorted(context.rows.items())
        if row.sample_size_exclusion_reason
    ]
    entries = [o.entry for o in sorted(outcomes, key=lambda o: o.analysis_index) if o.entry]
    return {"analyses": entries, "excluded": excluded} if entries or excluded else None


def _lineage_entry(release: OpenGWASDBStore, outcomes: list[AnalysisRepair]) -> dict[str, Any]:
    """The `provenance.lineage` entry (spec §2b): no Analysis added or dropped."""
    from opengwasdb.store.convert import installed_commit
    from opengwasdb.store.fingerprint import release_fingerprint

    n = len(read_analyses(release.analyses_path).rows)
    return {
        "source_release_id": release.manifest.release_id,
        "source_fingerprint": release_fingerprint(release.path),
        "increment_release_id": None,
        "added": [],
        "dropped": [],
        "n_analyses_before": n,
        "n_analyses_after": n,
        "source_record": None,
        "reason": f"per-variant N written into {sum(o.flagged for o in outcomes)} Analyses",
        "tool": f"opengwasdb {OPERATION}",
        "opengwasdb_version": __version__,
        "opengwasdb_git_hash": installed_commit(),
    }


def _repair_record(
    outcomes: list[AnalysisRepair], inputs: RepairInputs, at: str
) -> dict[str, Any]:
    """`provenance.sample_size_repair`: the command, its engine, its inputs, per Analysis
    read what it found, and when (spec §21.4); `record_faults` reads it back."""
    return {
        "command": COMMAND,
        "opengwasdb_version": __version__,
        "inputs": {k: None if v is None else str(v) for k, v in vars(inputs).items()},
        "flagged": [o.analysis_id for o in outcomes if o.flagged],
        "analyses": [o.record() for o in outcomes if o.outcome != UNRECORDED],
        "at": at,
    }


def record_faults(record: Any) -> list[str]:
    """What a stored `provenance.sample_size_repair` holds that `_repair_record` does not
    write: its keys, command, engine version, inputs (`RepairInputs`), each line
    (`AnalysisRepair.from_record`), and `flagged`, the lines whose outcome is `flagged`, in
    their order. Which Analyses they name is the reader's to check."""
    if not isinstance(record, Mapping) or set(record) != RECORD_KEYS:
        return [f"is {record!r:.120}, not a record holding exactly {sorted(RECORD_KEYS)}"]
    faults = [*_header_faults(record), *_inputs_faults(record["inputs"])]
    lines, unread = _read_lines(record["analyses"])
    faults += unread
    return [*faults, *_flagged_faults(record["flagged"], lines, judged=not faults)]


def _header_faults(record: Mapping[str, Any]) -> list[str]:
    return [f"{key} is {record[key]!r:.80}" for key, ok in (
        ("command", record["command"] == COMMAND),
        ("opengwasdb_version", _named(record["opengwasdb_version"])),
        ("at", _named(record["at"])),
        ("analyses", isinstance(record["analyses"], list)),
    ) if not ok]


def _named(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _inputs_faults(inputs: Any) -> list[str]:
    """`inputs` as `_repair_record` writes `RepairInputs`: each field, a path as text, an
    optional one null where the run had none."""
    required = {f.name: f.default is MISSING for f in fields(RepairInputs)}
    if isinstance(inputs, Mapping) and set(inputs) == set(required) and all(
            isinstance(inputs[k], str) or (inputs[k] is None and not needed)
            for k, needed in required.items()):
        return []
    return [f"inputs is {inputs!r:.160}, not the RepairInputs it was run with"]


def _read_lines(analyses: Any) -> tuple[list[AnalysisRepair], list[str]]:
    lines: list[AnalysisRepair] = []
    faults: list[str] = []
    for i, line in enumerate(analyses if isinstance(analyses, list) else ()):
        try:
            lines.append(AnalysisRepair.from_record(line))
        except ValueError as exc:
            faults.append(f"analyses[{i}]: {exc}")
    return lines, faults


def _flagged_faults(flagged: Any, lines: list[AnalysisRepair], *, judged: bool) -> list[str]:
    """`flagged`: text ids, and, where the lines were read whole (``judged``), those of the
    lines whose outcome is `flagged`, in their order."""
    if not isinstance(flagged, list) or not all(isinstance(aid, str) for aid in flagged):
        return [f"flagged is {flagged!r:.120}, not a list of analysis_ids"]
    expected = [line.analysis_id for line in lines if line.flagged]
    if judged and flagged != expected:
        return [f"flagged {flagged!r:.120} is not the lines whose outcome is flagged, "
                f"{expected!r:.120}"]
    return []


__all__ = [
    "COMMAND",
    "OPERATION",
    "OUTCOME_COUNTERS",
    "RECORD_COUNTERS",
    "RECORD_KEYS",
    "UNRECORDED",
    "AnalysisRepair",
    "DenseSink",
    "ReadOnce",
    "RepairInputs",
    "RepairRun",
    "SampleSizeRepairRefusal",
    "SampleSizeSink",
    "StoredCells",
    "refuse_stale_beside",
    "record_faults",
    "refuse_unrepairable",
    "repair_sample_sizes",
    "sink_for",
]
