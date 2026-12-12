"""`opengwasdb repair-sample-sizes`: write per-variant N into a 0.4.0 Store Release built
without it (#588, epic #579, spec §21.4, ADR 0118).

A release built before #585/#586 holds every association of its sources but not their
rows' N. A rebuild of OGS-00011 takes 39 h; this re-reads only the Analyses whose source
N varies and adds what the N-aware builder would have written, in a copy of the release
that is validated and then swapped in.

- **Refused before anything is written**: a Reference-Completed release (a completion
  made without N is stale, and must be redone after the repair), one that already
  carries N, one before 0.4.0, and one with a stale artefact beside it that this command
  does not own. Inputs are the build's own: its manifest, Byte Genome, dbSNP table and
  Variant Reference, each held to the digest the release recorded.
- **One read per source.** An Analysis whose reader names no N column, or whose manifest
  says the column is not a sample size, is not read. Every other source is read once,
  into memory; a source whose N is the same on every row it yields stores the same N at
  every cell, so it stops there. The rest are routed, admitted and matched from that one
  read.
- **Routed as the build did** (`layouts.dense.routed_read`): the source's sites are
  routed under the release's own Variant Reference, Byte Genome and dbSNP table, and its
  rows admitted under its manifest's rules. The Analysis's Admission counts must equal
  those the release recorded, or the run stops: that is the proof the routing reproduced
  the build's.
- **Every matched row is proven** (`validation.fidelity.compare_cells`): its z and SE
  against its stored cell. One disagreement stops the run, naming the Analysis, the
  variant and both values. A routed row with no stored cell, and a stored cell no row
  reached, are counted per Analysis; more than 0.1% of an Analysis's rows so stops it.
- **Judged and written as the builder judges and writes** (`layouts.dense.sample_size`):
  scope over the stored rows' source N, rounding, the N-below-1 refusal, provenance. Each
  flagged Analysis's whole counts are spilled to disk, `uint32`, beside the staged copy,
  and the grid is written a row band at a time, so memory never holds it whole.
- **Staged and swapped** (`store.swap.ReleaseSwap`): the release is copied (a reflink
  where the filesystem shares blocks, `rewrite.copy_release`), the copy written, stamped
  as a new release (a fresh `release_id`, `provenance.sample_size_repair` and a
  `provenance.lineage` entry), validated, and swapped in. Every run first settles what an
  interrupted one left. ``into`` writes the repaired copy to a new path and swaps
  nothing; only it accepts a subset of Analyses.
"""

from __future__ import annotations

import json
import logging
import os
import resource
import shutil
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from opengwasdb.admission import Gate
from opengwasdb.admission.declared import declared_rules
from opengwasdb.admission.duplicates import record_duplicates
from opengwasdb.admission.record import ADMISSION_RULES
from opengwasdb.admission.rules import AdmissionCounts, AnalysisRules
from opengwasdb.build.cpra_build import CpraBuild, named_build
from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding.association_codec import CellValues, storable
from opengwasdb.encoding.codec import encode_sample_sizes
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.build_manifest import (
    ManifestRow,
    manifest_row_to_analysis,
    read_manifest,
)
from opengwasdb.layouts.dense.routed_read import open_analysis_reader, route_analysis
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
from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE
from opengwasdb.model.sample_size import (
    SampleSizeJudgement,
    SampleSizeSource,
    StoredSampleSizes,
    judge_sample_sizes,
    with_sample_size_scopes,
)
from opengwasdb.readers.interface import (
    AssociationBatch,
    SourceReader,
    SourceVariant,
    StreamTally,
    association_batches,
    reader_declaration,
)
from opengwasdb.store.arrays import compressor, create_array, open_group_for_write
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store.rewrite import copy_release, stamp_manifests
from opengwasdb.store.swap import (
    ReleaseSwap,
    publish_staged,
    recover_interrupted_release_swap,
    swap_release,
)
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.associations import Cells, DenseGridReader
from opengwasdb.store_reader.associations import present as present_cells
from opengwasdb.store_reader.by_variant import BY_VARIANT_GROUP
from opengwasdb.store_reader.csr import RAGGED_ZARR_PATH
from opengwasdb.store_reader.encoding.plan import (
    N_GRID_ARRAY,
    N_MISSING,
    NGridEncoding,
    StoreEncoding,
)
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import carries_cpra
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.validation.fidelity import CellComparison, compare_cells
from opengwasdb.variants.axis import sorted_alids
from opengwasdb.variants.dbsnp_build import BuildDbsnp, cpra_dbsnp_identity
from opengwasdb.variants.routing import FromReference, LiftedUnion, RoutedColumn, route_variants
from opengwasdb.variants.routing.cpra import CpraSettlement
from opengwasdb.variants.routing.route import routing_authority
from opengwasdb.version import __version__

log = logging.getLogger(__name__)

#: The command, as it names its staged copy, its backup and its spill beside a release.
OPERATION = "repair-sample-sizes"

#: An Analysis whose rows fail to meet a stored cell, or whose cells no row reaches, more
#: often than this stops the run (the owner's bar, #588): routing did not reproduce it.
UNMATCHED_LIMIT = 0.001

#: The rows of one Dense grid band the writer holds at once: one shard's height (ADR 0117).
BAND_ROWS = 100_000


class SampleSizeRepairRefusal(Exception):
    """A release or an input the repair will not act on; nothing was written."""


class CellMismatch(SampleSizeRepairRefusal):
    """A source row whose z or SE disagrees with its stored cell: nothing was swapped."""


@dataclass(frozen=True)
class RepairInputs:
    """The build's own inputs, as its command named them (`records/build.json`'s argv):
    each is held to the digest the release recorded before any source is read."""

    manifest: Path
    byte_genome: Path
    dbsnp: Path
    variant_reference: Path | None = None
    chain_file: Path | None = None
    #: The build's Admission Record, for a release that carries no `admission-counts.json`
    #: (a Dense one); None looks beside the release (`admission_record_for`).
    admission_record: Path | None = None
    source_reader_capability: str | None = None
    source_assembly: str | None = None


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

    @property
    def flagged(self) -> bool:
        return self.outcome == "flagged"

    def record(self) -> dict[str, Any]:
        """Its line of `provenance.sample_size_repair.analyses`."""
        return {
            "analysis_id": self.analysis_id,
            "outcome": self.outcome,
            "rows_read": self.rows_read,
            "rows_routed": self.rows_routed,
            "rows_matched": self.rows_matched,
            "rows_unmatched": self.rows_unmatched,
            "cells_unreached": self.cells_unreached,
        }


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
    """One source read once into memory, then served to both of a routing's passes:
    Pass 1 reads its sites (`stream_variants`) and Pass 2 its association batches, each
    as the reader yielded them, its tally replayed into each pass's own."""

    def __init__(self, reader: SourceReader) -> None:
        self._reader = reader
        self.tally = StreamTally()
        batches = association_batches(reader, self.tally)
        if batches is None:
            raise SampleSizeRepairRefusal(
                f"{type(reader).__name__} reads no association batches; the repair reads "
                "each source once, as batches (#318)"
            )
        self.batches: list[AssociationBatch] = list(batches)
        self.reference_declared = reader_declaration(reader)
        self.path = getattr(reader, "path", None)

    @property
    def sample_size_column(self) -> str | None:
        return self._reader.sample_size_column

    @property
    def n_rows(self) -> int:
        return sum(len(batch) for batch in self.batches)

    def opened(self, _spec: object) -> SourceReader:
        """The reader factory a routing's Pass 1 is handed: this read, whatever it asks.
        It serves the projections a routing reads (`stream_variants` and the batches),
        not the whole protocol."""
        return cast(SourceReader, self)

    def stream_association_batches(
        self, tally: StreamTally | None = None
    ) -> Iterator[AssociationBatch]:
        if tally is not None:
            tally.faults = self.tally.faults
            tally.frequencies = self.tally.frequencies
            tally.indel_rows_kept_by_hm_code = self.tally.indel_rows_kept_by_hm_code
        yield from self.batches

    def stream_variants(self) -> Iterator[SourceVariant]:
        """Each row's site, its declaration, and an unplaced row's own rsid, as Pass 1
        reads them (`union._buffer_pass1_variant`)."""
        for batch in self.batches:
            yield from _batch_variants(batch)

    def raw_sample_sizes(self) -> np.ndarray:
        """Every row's N as the reader yielded it, NaN where it reported none."""
        parts = [
            np.full(len(b), np.nan) if b.n is None else np.asarray(b.n, np.float64)
            for b in self.batches
        ]
        return np.concatenate(parts) if parts else np.empty(0)


def _batch_variants(batch: AssociationBatch) -> Iterator[SourceVariant]:
    declared = batch.declared
    unplaced = batch.unplaced
    rsids = batch.unplaced_rsid
    for i in range(len(batch)):
        flagged = bool(unplaced[i]) if unplaced is not None else False
        yield SourceVariant(
            str(batch.chromosome[i]), int(batch.position[i]), str(batch.ref[i]),
            str(batch.alt[i]),
            rsid=str(rsids[i]) if flagged and rsids is not None else "",
            declared=None if declared is None else bool(declared[i]),
            unplaced=flagged,
        )


def _raw_varies(n: np.ndarray) -> bool:
    """Whether a source's N, over every row its reader yields, vary at all: if not, the
    rows it stores hold the same N, so it is `analysis_level` unread further."""
    present = n[~np.isnan(n)]
    if not len(present):
        return False
    return len(present) != len(n) or bool(np.any(present != present[0]))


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

    def stored(self, analysis_index: int) -> StoredCells:
        """The Analysis's stored cells in the source release."""
        ...

    def spill(self, spill_dir: Path, analysis_index: int, rows: Sequence[np.ndarray],
              whole: Sequence[np.ndarray], places: Sequence[np.ndarray]) -> None:
        """Spill one flagged Analysis's judged whole counts, per component: its rows as
        the judge numbered them, and the place each is stored at."""
        ...

    def write(self, staged: Path, flagged: Sequence[int], spill_dir: Path) -> None:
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

    def encodings(self) -> tuple[StoreEncoding, ...]:
        return (self.encoding,)

    def stored(self, analysis_index: int) -> StoredCells:
        store = open_store(self.component)
        grid = DenseGridReader.open(
            store.arrays(mode="r"), self.encoding, source=f"Dense grid {self.component}"
        )
        rows = np.arange(self.n_rows, dtype=np.int64)
        found = grid.inspect(Cells.cross(rows, [analysis_index]), expect_spaces=grid.spaces)
        z, se = np.asarray(found.z, np.float64), np.asarray(found.se, np.float64)
        held = np.flatnonzero(present_cells(z, se))
        shared = held if self.to_shared is None else self.to_shared[held].astype(np.int64)
        return StoredCells(shared, np.zeros(len(held), np.int8), held, z[held], se[held], held)

    def spill(self, spill_dir: Path, analysis_index: int, rows: Sequence[np.ndarray],
              whole: Sequence[np.ndarray], places: Sequence[np.ndarray]) -> None:
        column = np.full(self.n_rows, N_MISSING, dtype=np.uint32)
        column[places[DENSE]] = encode_sample_sizes(whole[DENSE])
        _save(spill_dir / f"{analysis_index}.dense.npy", column)

    def write(self, staged: Path, flagged: Sequence[int], spill_dir: Path) -> None:
        component = staged / self.component.relative_to(self.release)
        write_banded_grid(component, flagged, spill_dir)
        _declare_n_grid(component / "manifest.json", flagged)


def write_banded_grid(component: Path, flagged: Sequence[int], spill_dir: Path) -> None:
    """Write the flagged Analyses' spilled columns as the component's `n` grid, a band of
    `BAND_ROWS` rows at a time, laid out as `write_sample_size_grid` lays it out (the
    role's chunks and shards, `N_MISSING` fill): no more than one band is held."""
    if not flagged:
        return
    columns = [np.load(spill_dir / f"{index}.dense.npy", mmap_mode="r") for index in flagged]
    n_rows = len(columns[0])
    group = OpenGWASDBStore(component, open_store(component).manifest).arrays(mode="a")
    array = create_array(
        group, N_GRID_ARRAY, ArrayRole.DENSE_SAMPLE_SIZE_GRID,
        shape=(n_rows, len(flagged)), dtype=np.uint32, fill_value=N_MISSING,
        compressor=compressor(),
    )
    for start in range(0, n_rows, BAND_ROWS):
        stop = min(start + BAND_ROWS, n_rows)
        array[start:stop, :] = np.stack([column[start:stop] for column in columns], axis=1)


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

    def spill(self, spill_dir: Path, analysis_index: int, rows: Sequence[np.ndarray],
              whole: Sequence[np.ndarray], places: Sequence[np.ndarray]) -> None:
        path = spill_dir / f"{analysis_index}.hybrid.npz"
        tmp = path.with_name(f"{analysis_index}.hybrid.tmp.npz")
        np.savez(
            tmp, dense_rows=rows[DENSE], dense_whole=whole[DENSE],
            overflow_place=places[OVERFLOW], overflow_whole=whole[OVERFLOW],
        )
        tmp.replace(path)

    def write(self, staged: Path, flagged: Sequence[int], spill_dir: Path) -> None:
        """#586's writers, as `build-hybrid` calls them: the Dense Component's grid, the
        Overflow's plane and its by-variant copy rebuilt from it, and each component's
        half of the plan (`component_encodings`)."""
        if not flagged:
            return
        _refuse_whole_grid(self.dense.n_rows, len(flagged))
        dense = staged / self.dense.component.relative_to(self.release)
        judged = SampleSizeJudgement(
            tuple(flagged), _SpilledHybrid(spill_dir, "rows"),
            _SpilledHybrid(spill_dir, "whole"), None,
        )
        write_dense_grid(_writable(dense), judged, self.dense.n_rows)
        _write_overflow_plane(staged, flagged, spill_dir)
        dense_plan, root_plan = component_encodings(self.root_encoding, flagged)
        _set_encoding(dense / "manifest.json", dense_plan)
        _set_encoding(staged / "manifest.json", root_plan)


#: The most a Dense Component's `n` grid may take in memory: #586's `write_dense_grid`
#: holds it whole, and OGS-00011's would be 13.7 million rows by every flagged Analysis.
DENSE_GRID_BYTES_LIMIT = 4 << 30


def _refuse_whole_grid(n_rows: int, n_flagged: int) -> None:
    held = n_rows * n_flagged * 4
    if held > DENSE_GRID_BYTES_LIMIT:
        raise SampleSizeRepairRefusal(
            f"the Dense Component's n grid is {n_rows:,} rows by {n_flagged} flagged "
            f"Analyses, {held / 2**30:.1f} GiB, which `write_dense_grid` holds whole; it "
            f"needs a writer that takes it a row band at a time (#586), beyond "
            f"{DENSE_GRID_BYTES_LIMIT / 2**30:.0f} GiB"
        )


class _SpilledHybrid(Mapping[int, tuple[np.ndarray, np.ndarray]]):
    """Each flagged Analysis's spilled ``field`` (`rows` or `whole`), per component, read
    from its spill when asked: what `write_dense_grid` reads of a judgement."""

    def __init__(self, spill_dir: Path, field: str) -> None:
        self._dir, self._field = spill_dir, field

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self._dir / f"{index}.hybrid.npz") as data:
            if self._field == "rows":
                return data["dense_rows"], data["overflow_place"]
            return data["dense_whole"], data["overflow_whole"]

    def __iter__(self) -> Iterator[int]:
        return (int(p.name.split(".")[0]) for p in sorted(self._dir.glob("*.hybrid.npz")))

    def __len__(self) -> int:
        return len(list(self._dir.glob("*.hybrid.npz")))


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
        with np.load(self._dir / f"{index}.hybrid.npz") as data:
            segment[data["overflow_place"] - start] = encode_sample_sizes(data["overflow_whole"])
        return segment

    def __iter__(self) -> Iterator[int]:
        return iter(self._flagged)

    def __len__(self) -> int:
        return len(self._flagged)


def _write_overflow_plane(staged: Path, flagged: Sequence[int], spill_dir: Path) -> None:
    """The Overflow's `n` plane (`write_sample_size_plane`), then its by-variant copy
    rebuilt from it (`build_variant_index`), as `build-hybrid` writes them."""
    root = open_group_for_write(staged / RAGGED_ZARR_PATH, "a")
    offsets = np.asarray(root["offsets"][:], dtype=np.int64)
    write_sample_size_plane(root, offsets, _OverflowCodes(spill_dir, flagged, offsets))
    n_axis = component_n_axis(staged)
    shutil.rmtree(staged / RAGGED_ZARR_PATH / BY_VARIANT_GROUP)
    build_variant_index(staged, n_axis=n_axis, spill_dir=spill_dir / "by-variant")


def _writable(component: Path) -> Any:
    return OpenGWASDBStore(component, open_store(component).manifest).arrays(mode="a")


def _set_encoding(manifest_path: Path, plan: StoreEncoding) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["encoding"] = plan.to_manifest()
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _overflow_cells(release: Path, encoding: StoreEncoding, analysis_index: int) -> StoredCells:
    """One Analysis's present Overflow rows: each one's CSR position is its place."""
    from ogquery.associations.csr import CsrReader

    reader = CsrReader.open(release, encoding, source=f"Overflow of {release}")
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


def recorded_admission(release: OpenGWASDBStore, inputs: RepairInputs) -> dict[str, dict[str, int]]:
    """Each Analysis's Admission drops as the build recorded them: the release's own
    `admission-counts.json` (a Hybrid's), else the build's Admission Record beside it."""
    from opengwasdb.admission import admission_record_for

    own = release.path / ADMISSION_COUNTS_FILE
    if own.is_file():
        data = json.loads(own.read_text(encoding="utf-8"))
        rules, counts = data["rules"], data["analyses"]
    else:
        record = admission_record_for(release.path, inputs.admission_record) / "admission.json"
        if not record.is_file():
            raise SampleSizeRepairRefusal(
                f"{release.path} carries no {ADMISSION_COUNTS_FILE} and no Admission Record "
                f"lies at {record.parent}: nothing shows the routing reproduces the build"
            )
        data = json.loads(record.read_text(encoding="utf-8"))
        rules = data["rules"]
        counts = {entry["analysis_id"]: entry["dropped"] for entry in data["analyses"]}
    if rules != ADMISSION_RULES:
        raise SampleSizeRepairRefusal(
            f"{release.path} was admitted under {rules}, and this engine admits under "
            f"{ADMISSION_RULES}: the two would drop other rows"
        )
    return {aid: {k: int(v) for k, v in drops.items() if v} for aid, drops in counts.items()}


# ── One Analysis: read, route, admit, match, prove, judge, spill ────────────────


@dataclass(frozen=True)
class _Context:
    """What every worker reads, inherited at fork."""

    rows: Mapping[int, ManifestRow]
    rules: Mapping[str, AnalysisRules]
    authority: LiftedUnion | FromReference
    cpra: CpraBuild
    naming: BuildDbsnp
    admission: Mapping[str, Mapping[str, int]]
    sink: SampleSizeSink
    axis_path: Path
    spill_dir: Path


def _repair_analysis(context: _Context, index: int) -> AnalysisRepair:
    started = time.perf_counter()
    row = context.rows[index]
    if row.sample_size_exclusion_reason:
        return AnalysisRepair(row.trait_id, index, "excluded")
    rules = context.rules[row.trait_id].judging_positions_on(row.source_assembly)
    gate = Gate(rules)
    reader = open_analysis_reader(row.source, gate, flags_unplaced=True)
    if reader.sample_size_column is None:
        return AnalysisRepair(row.trait_id, index, "no_n_column")
    read = ReadOnce(reader)
    if not _raw_varies(read.raw_sample_sizes()):
        return AnalysisRepair(row.trait_id, index, "raw_constant", rows_read=read.n_rows)
    matched = _matched(context, row, index, read, gate)
    outcome = _judged(context, row, index, matched)
    return replace(outcome, rows_read=read.n_rows, seconds=time.perf_counter() - started)


@dataclass(frozen=True)
class _Matched:
    """An Analysis's stored routed rows, each at its cell: ``cell`` indexes the stored
    cells (-1 where the row meets none), and ``n`` each row's source N."""

    cpras: list[str]
    n: np.ndarray
    cell: np.ndarray
    stored: StoredCells
    rows_routed: int
    column: str | None


def _matched(
    context: _Context, row: ManifestRow, index: int, read: ReadOnce, gate: Gate
) -> _Matched:
    routed, axis = _routed(context, row, read, gate)
    _require_reproduced(row.trait_id, gate.counts, context.admission.get(row.trait_id, {}))
    placed = routed.placed[0]
    kept = storable(
        CellValues(placed.z, placed.se, placed.eaf), 0, 1, where=f"repair {row.trait_id}",
        phenotype_sd=PhenotypeSd.dividing_by(row.se_divisor),
    ).stored
    cpras = [axis[i] for i in placed.index[kept].tolist()]
    n = np.full(len(cpras), np.nan) if placed.n is None else np.asarray(placed.n[kept], float)
    stored = context.sink.stored(index)
    cell = _cells_of(_shared_rows(context.axis_path, cpras), stored.shared)
    _prove(context.sink, row, stored, cell, cpras, placed.z[kept], placed.se[kept])
    return _Matched(cpras, n, cell, stored, len(placed.index), read.sample_size_column)


def _routed(
    context: _Context, row: ManifestRow, read: ReadOnce, gate: Gate
) -> tuple[RoutedColumn, list[str]]:
    """Route one source as the build routed it: its sites under the release's own
    authority and settlement, onto the CPRAs they reach, and its rows admitted by
    ``gate``, which counts what the table dropped as the build counted it."""
    routing = route_variants(
        [row.source], context.authority, n_workers=1, readers=read.opened,
        label="Sample-size repair",
        cpra=CpraSettlement.noted(context.cpra.genome, context.naming.table),
    )
    axis = sorted_alids(routing.reached_cpras)
    table = routing.table([axis], keep_unmatched=True)
    routed = route_analysis(table, read.opened(row.source), gate)
    record_duplicates(gate, routed.placed[0], axis)
    gate.unplaced_unmatched(
        routed.unmatched, routing.lifted_away, routing.lift_drops.keys,
        lifted=row.source_assembly == "hg19", cpra_drops=routing.drops_by_declaration,
    )
    return routed, axis


def _require_reproduced(
    analysis_id: str, counts: AdmissionCounts, recorded: Mapping[str, int]
) -> None:
    """The routing reproduced the build's only if it admitted and dropped the same rows."""
    found = {reason.value: n for reason, n in counts.dropped.items() if n}
    if found != dict(recorded):
        differ = sorted(k for k in set(found) | set(recorded) if found.get(k) != recorded.get(k))
        shown = ", ".join(f"{k} {found.get(k, 0)} (built {recorded.get(k, 0)})" for k in differ)
        raise SampleSizeRepairRefusal(
            f"Analysis {analysis_id!r}: routing its source again does not reproduce the "
            f"build's Admission: {shown}. Its cells cannot be matched to its rows"
        )


def _shared_rows(axis_path: Path, cpras: Sequence[str]) -> np.ndarray:
    from ogquery.cpra_sidecar import CpraSidecar

    sidecar = CpraSidecar.open(axis_path)
    if sidecar is None:
        raise SampleSizeRepairRefusal(f"{axis_path} carries no CPRA sidecar")
    return np.asarray(sidecar.rows_of(list(cpras)), dtype=np.int64)


def _cells_of(shared: np.ndarray, stored_shared: np.ndarray) -> np.ndarray:
    """Each row's stored cell (its position in the stored cells), -1 where none."""
    at = np.searchsorted(stored_shared, shared)
    clipped = np.minimum(at, max(len(stored_shared) - 1, 0))
    hit = (shared >= 0) & (at < len(stored_shared))
    if len(stored_shared):
        hit &= stored_shared[clipped] == shared
    return np.where(hit, at, -1)


def _prove(
    sink: SampleSizeSink, row: ManifestRow, stored: StoredCells, cell: np.ndarray,
    cpras: Sequence[str], z: np.ndarray, se: np.ndarray,
) -> None:
    """Hold every matched row to its cell; stop at the first that disagrees."""
    at = np.flatnonzero(cell >= 0)
    cells = cell[at]
    for part, encoding in enumerate(sink.encodings()):
        mine = at[stored.part[cells] == part]
        standardised = PhenotypeSd.dividing_by(row.se_divisor).standardised(
            np.asarray(se[mine], dtype=np.float32), 0, 1
        )
        compared = compare_cells(
            encoding, stored.z[cell[mine]], stored.se[cell[mine]], z[mine], standardised
        )
        if len(compared.disagreeing):
            raise _mismatch(row.trait_id, compared, stored, cell, mine, cpras, z, se)


def _mismatch(
    analysis_id: str, compared: CellComparison, stored: StoredCells, cell: np.ndarray,
    mine: np.ndarray, cpras: Sequence[str], z: np.ndarray, se: np.ndarray,
) -> CellMismatch:
    first = int(compared.disagreeing[0])
    row = int(mine[first])
    held = int(cell[row])
    return CellMismatch(
        f"Analysis {analysis_id!r}, variant {cpras[row]}: the store holds z="
        f"{stored.z[held]:.6g} se={stored.se[held]:.6g}, and the source row gives z="
        f"{z[row]:.6g} se={se[row]:.6g} (expected stored z={compared.z_ref[first]:.6g} "
        f"se={compared.se_ref[first]:.6g}); {len(compared.disagreeing)} cell(s) disagree. "
        "Nothing was swapped"
    )


def _judged(context: _Context, row: ManifestRow, index: int, matched: _Matched) -> AnalysisRepair:
    """The matched rows' N judged as the builder judges them, across every component
    (`judge_sample_sizes`), and, where they vary, spilled as whole counts per component."""
    hit = matched.cell >= 0
    unmatched, unreached = int((~hit).sum()), len(matched.stored.shared) - int(hit.sum())
    _require_matched(row.trait_id, len(matched.cpras), unmatched, unreached)
    rows = np.flatnonzero(hit)
    rows = rows[np.argsort(matched.cell[rows], kind="stable")]
    found = AnalysisRepair(
        row.trait_id, index, "stored_constant", rows_routed=matched.rows_routed,
        rows_matched=len(rows), rows_unmatched=unmatched, cells_unreached=unreached,
    )
    parts = _component_sizes(matched, rows, len(context.sink.encodings()))
    judged = judge_sample_sizes(
        {0: [part.sizes for part in parts]}, [manifest_row_to_analysis(row)],
        {row.trait_id: SampleSizeSource(row.file_path, matched.column, "")},
        [part.names for part in parts],
    )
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


def _require_matched(analysis_id: str, routed: int, unmatched: int, unreached: int) -> None:
    """Stop where more than `UNMATCHED_LIMIT` of an Analysis's rows meet no cell, or of
    its cells meet no row: its routing did not reproduce the build's."""
    if unmatched + unreached > UNMATCHED_LIMIT * max(routed, 1):
        raise SampleSizeRepairRefusal(
            f"Analysis {analysis_id!r}: {unmatched} of its {routed} stored rows meet no "
            f"stored cell and {unreached} of its cells meet no row, more than "
            f"{UNMATCHED_LIMIT:.1%}; its routing does not reproduce the build's"
        )


# ── The run ──────────────────────────────────────────────────────────────────────


def repair_sample_sizes(
    store_path: str | Path,
    inputs: RepairInputs,
    *,
    into: str | Path | None = None,
    analyses: Sequence[str] | None = None,
    n_workers: int = 1,
    validate: bool = True,
    prove_only: bool = False,
) -> RepairRun:
    """Repair the release at ``store_path`` (module docstring); ``into`` writes the
    repaired copy there instead and swaps nothing, and only it takes ``analyses``.
    ``prove_only`` reads, routes, proves and judges every Analysis, spilling beside the
    release, and stages, writes and swaps nothing: what a run would flag, and whether
    every row meets its cell, before a copy is made."""
    started = time.perf_counter()
    source = Path(store_path).resolve()
    mode = _Mode(into=into is not None, validate=validate, prove_only=prove_only)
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
    validate: bool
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
            context = _context(release, inputs, cpra, naming, spill_dir)
            outcomes = list(ordered_map(
                _repair_analysis, _selected(context, analyses), n_workers, shared=context,
            ))
        if mode.prove_only:
            return RepairRun(str(release.path), str(swap.release), 0.0, None, outcomes,
                             peak_rss_bytes=_peak_rss())
        return _publish(release, swap, outcomes, context, inputs, mode)
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)


def _context(
    release: OpenGWASDBStore, inputs: RepairInputs, cpra: CpraBuild, naming: BuildDbsnp,
    spill_dir: Path,
) -> _Context:
    rows, rules = _manifest_rows(release, inputs)
    authority = routing_authority(
        inputs.variant_reference, inputs.chain_file, 0.01, cpras=True,
        dbsnp=cpra_dbsnp_identity(naming.identity),
    )
    return _Context(
        rows, rules, authority, cpra, naming, recorded_admission(release, inputs),
        sink_for(release), release.path, spill_dir,
    )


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
    context: _Context, inputs: RepairInputs, mode: _Mode,
) -> RepairRun:
    """Stage the copy, write it, stamp it, validate it, and swap or publish it."""
    flagged = [o.analysis_index for o in outcomes if o.flagged]
    copied = _staged_copy(release.path, swap.staged)
    try:
        context.sink.write(swap.staged, flagged, context.spill_dir)
        release_id = _stamp(release, swap.staged, outcomes, context, inputs)
        if mode.validate:
            _require_valid(swap.staged, swap.release)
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


def _require_valid(staged: Path, destination: Path) -> None:
    from opengwasdb.store.convert import require_valid_staged_release

    require_valid_staged_release(
        staged, destination, error=SampleSizeRepairRefusal, what="repaired"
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
    record = _repair_record(outcomes, inputs)
    now = datetime.now(UTC).isoformat()
    release_id = f"{release.manifest.store_id}-n-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"

    def edit(path: Path, data: dict[str, Any]) -> None:
        provenance = data.setdefault("provenance", {})
        provenance["lineage"] = [*provenance.get("lineage", []), {**lineage, "at": now}]
        if path.parent == staged:
            if sample_size is not None:
                provenance["sample_size"] = sample_size
            provenance["sample_size_repair"] = {**record, "at": now}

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


def _repair_record(outcomes: list[AnalysisRepair], inputs: RepairInputs) -> dict[str, Any]:
    """`provenance.sample_size_repair`: the command, its engine, and per Analysis read
    what it found (spec §21.4)."""
    return {
        "command": f"opengwasdb {OPERATION}",
        "opengwasdb_version": __version__,
        "inputs": {k: None if v is None else str(v) for k, v in vars(inputs).items()},
        "flagged": [o.analysis_id for o in outcomes if o.flagged],
        "analyses": [o.record() for o in outcomes if o.outcome != "excluded"],
    }


__all__ = [
    "OPERATION",
    "UNMATCHED_LIMIT",
    "AnalysisRepair",
    "CellMismatch",
    "DenseSink",
    "ReadOnce",
    "RepairInputs",
    "RepairRun",
    "SampleSizeRepairRefusal",
    "SampleSizeSink",
    "StoredCells",
    "recorded_admission",
    "refuse_stale_beside",
    "refuse_unrepairable",
    "repair_sample_sizes",
    "sink_for",
    "write_banded_grid",
]
