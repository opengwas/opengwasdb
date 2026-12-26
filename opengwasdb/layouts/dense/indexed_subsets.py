"""Indexed Variant Subsets for Dense stores (ADR 0061, issue #264).

An **Indexed Variant Subset** is a named, optional, rebuildable query index over
a caller-supplied set of canonical variant keys.  It holds every Analysis's full
available statistics -- Z, SE and EAF with each plane's exception/overflow
dependencies -- laid out Analysis-major so a single-Analysis read is a
sequential run of chunks.  It is *derived, non-authoritative* data: deleting it
changes no association and no metadata, and it does not move `format_version`.

This module owns the whole physical contract, so no caller or test has to know
the Zarr layout:

* the writer (`build_indexed_subset`) and its atomic publication;
* the read seam (`open_indexed_subset`, `IndexedSubset.decode_analysis`), which
  is the Store Reader's (`opengwasdb.store_reader.indexed`, #464);
* the standalone validation rules (`validate_indexed_subsets`).

Three decisions are load-bearing and worth stating where they are implemented:

1. **The index copies the primary planes' stored codes, it does not re-encode
   decoded values.**  A decoded `int8_residual` EAF is the result of an `expit`,
   and re-encoding it through `logit` can land on a neighbouring code at a step
   boundary -- a value that is plausible, wrong, and exactly the class of defect
   ADR 0061 asks validation to catch.  Copying the codes and remapping the
   side-table positions makes the decoded index cell *identical* to the primary
   cell by construction.
2. **The EAF baseline is the primary baseline subset to the subset's variants.**
   A freshly computed subset baseline would decode a single-Analysis variant to
   its own value, not the release's.  The stored baseline here is the release's,
   so a copied residual code still means what it meant.
3. **Analysis-major planes, one Analysis per shard.**  A query for one Analysis
   reads that Analysis's shards and no other's; the build pays for it by
   rewriting shards band by band.

Query integration (#265) lives in the Store Reader's query facade, which reads
the seam and applies the ordinary selected-Analysis result contract to it.

A Reference-Completed release (#266) adds two dependencies the Observed-Only
index does not need, and neither may be inferred from another Analysis:

4. **The imputed mask is copied per cell, Analysis-major.**  Association Status
   is per cell, not per Analysis: one Analysis completed against the panel can
   be imputed at a variant where another was never completed, and an observed
   cell keeps `observed` even inside a completed Analysis.  A reader that
   inferred imputation from an Analysis-level flag would label an observed cell
   imputed, or an imputed cell observed (#266).
5. **The subset's `eaf_reference` is the primary per-variant panel frequency
   restricted to the subset's variants.**  Decoding an imputed cell substitutes
   it through the same codec the primary plane uses, so an imputed cell reads
   the panel's value and an observed cell whose source reported none stays NaN
   -- never the panel's (ADR 0037 §4).
6. **A Hybrid root's Overflow-only requests are refused by default and counted
   when skipped.**  An Indexed Variant Subset indexes the Dense Component, so an
   identifier only the shared/Overflow axis carries cannot be indexed; under
   ``--overflow-only skip`` it is left out and its count and a sample are
   recorded beside the absent count, never folded into it (issue #324, ADR 0065).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import os
import secrets
import shutil
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import zarr
from ogquery.cpra_query import SWAPPED_ALLELES, VariantMiss, parse_cpra

from opengwasdb.encoding import StoreCodec
from opengwasdb.encoding.r2_pred import (
    R2_DROPPED,
    R2_NONE,
    dropped_codes,
    imputed_from_codes,
    score_plane_problem,
)
from opengwasdb.encoding.timing import log_phase, log_progress, progress_every
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.arrays import R2_PRED, SE_COEFFICIENTS
from opengwasdb.store.banded_pass import OpensOnce, banded_pass
from opengwasdb.store.open import (
    DestinationExistsError,
    destination_lock,
    directory_lock,
    open_store,
    staged_named_group,
)
from opengwasdb.store.streamed_table import EncodedTable
from opengwasdb.store_reader import layout as store_layout
from opengwasdb.store_reader.alid import parse_canonical_alid
from opengwasdb.store_reader.arrays import array_length, inner_chunk_of
from opengwasdb.store_reader.assembly import normalise_build
from opengwasdb.store_reader.associations.record import State, Tally
from opengwasdb.store_reader.encoding.codec import (
    EAF_BASELINE,
    EAF_EXCEPTION_INDEX,
    EAF_EXCEPTION_VALUE,
    EAF_REFERENCE,
    Z_OVERFLOW_INDEX,
    Z_OVERFLOW_VALUE,
    EafExceptionTable,
    SeExceptionTable,
    StoreDecoder,
    ZOverflowTable,
    positions_at,
    positions_rows_cols,
)
from opengwasdb.store_reader.encoding.plan import SE_MISSING, StoreEncoding, expected_mask_array
from opengwasdb.store_reader.encoding.planes import DenseEafPlane, DenseSePlane, DenseZPlane
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import (
    ALID_SIDECAR_FORMAT_VERSION,
    carries_cpra,
    zarr_format_for_version,
)
from opengwasdb.store_reader.hybrid import dense_component_path
from opengwasdb.store_reader.indexed import (
    _SE_EXCEPTION_INDEX,
    _SE_EXCEPTION_VALUE,
    _SUBSET_ORDER,
    ATTR_ABSENT_COUNT,
    ATTR_BUILDER_VERSION,
    ATTR_CREATED_AT,
    ATTR_ENCODING,
    ATTR_INPUT_SHA256,
    ATTR_N_ANALYSES,
    ATTR_N_SUBSET_VARIANTS,
    ATTR_NAME,
    ATTR_ORDER,
    ATTR_OVERFLOW_ONLY_COUNT,
    ATTR_OVERFLOW_ONLY_SAMPLE,
    ATTR_PROFILE,
    ATTR_REFERENCE_ASSEMBLY,
    ATTR_REQUESTED_COUNT,
    ATTR_RESOLVED_COUNT,
    ATTR_SCHEMA,
    ATTR_SOURCE_FORMAT_VERSION,
    ATTR_SOURCE_RELEASE_ID,
    ATTR_SOURCE_STORE_ID,
    FULL_STATISTIC_PROFILE,
    INDEXED_SUBSET_SCHEMA_VERSION,
    INDEXED_SUBSETS_GROUP,
    OVERFLOW_ONLY_SAMPLE_SIZE,
    IndexedSubsetError,
    _array_layout_findings,
    _codec,
    _expected_arrays,
    _missing_required_attrs,
    _overflow_only_record,
    _parse_subset_encoding,
    _plane_shape_findings,
    _source_identity_mismatches,
    encoding_mismatch,
    indexed_subset_namespace_path,
    is_valid_indexed_subset_name,
    list_indexed_subsets,
    parse_indexed_subset_name,
    stale_subset_findings,
)

# Re-exported: opengwasdb-stores opens a subset through this module.
from opengwasdb.store_reader.indexed import open_indexed_subset as open_indexed_subset
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.panel_axis import AnyVariantAxis
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.variants.normalise import canonical_alid
from opengwasdb.version import installed_version

log = logging.getLogger(__name__)

#: Target band cell count for the build **writer**.  The variant band is the
#: index's physical write unit (a v2 chunk or a v3 shard) and this budget sizes
#: the Analysis tile within it.  The default is exactly one v2 output chunk times
#: one representative primary Analysis read unit (65,536 x 1,000 = 65,536,000
#: cells), so a v2 build decodes each primary file once rather than once per
#: tile.  A smaller budget is honoured: the writer re-reads the source instead
#: of materialising more than ``max(band_cells, write_unit * read_unit)`` cells
#: (`_tile_bound`: a tile is never narrower than one primary inner chunk).  This is a
#: writer-source-block input, not an RSS acceptance target.  The CLI exposes it
#: as `--band-cells`.
DEFAULT_BAND_CELLS = 65_536_000

#: Target band cell count for the standalone **exhaustive** validation pass.
#: It decodes and compares float32 planes, so its band is kept at the historical
#: 4,000,000 cells and is deliberately independent of the writer default: a
#: writer that reads 1,000-Analysis source blocks must not make the validation
#: pass hold 65.5M decoded cells.  The build's own publication gate is sampled
#: and does not use this.
EXHAUSTIVE_VALIDATION_BAND_CELLS = 4_000_000

#: Exception-table entries one bounded read of a primary side table holds.  A
#: full-size Store's EAF exception table is hundreds of millions of entries in one
#: Zarr v3 shard -- 237,027,522 on OGS-00016, 1,136,991,041 on OGS-00011 -- so
#: reading it whole costs 2.7 GiB and 12.7 GiB of resident memory.  Its inner
#: chunks are 200,000 entries, which Zarr reads as byte ranges, so the table can
#: be walked a window at a time instead (issue #387).  About 96 MB: the same
#: window `WindowedExactTable` scatters over.
EXCEPTION_TABLE_WINDOW = 8_000_000

#: The build's publication gate validates the structural invariants exhaustively
#: and a bounded deterministic sample of decoded cells.  Standalone `validate`
#: uses the exhaustive mode below, which decodes every cell (#270).
VALIDATION_MODE_SAMPLED = "sampled"
VALIDATION_MODE_EXHAUSTIVE = "exhaustive"

#: The build-time decoded sample's fixed budget.  It is small and independent of
#: the matrix: a safety net against systemic, ordering and output-geometry
#: corruption, not a substitute for the exhaustive standalone audit (#270).
SAMPLE_ANALYSES = 16
SAMPLE_RANDOM_PER_ANALYSIS = 8
#: Physical output write-unit boundaries (a v2 chunk or a v3 shard) and a
#: separate, smaller inner-chunk spread, so a v3 index whose whole subset is one
#: shard still samples its inner geometry.
SAMPLE_SHARD_ANCHORS = 8
SAMPLE_INNER_ANCHORS = 4
SAMPLE_GLOBAL_RANDOM = 32

#: Zarr's own metadata filenames.  They are a group's own record of itself, not
#: namespace entries, so the namespace walk skips them (a v3 group's
#: `zarr.json`, a v2 group's `.zgroup`/`.zattrs`/`.zarray`/`.zmetadata`).
_ZARR_METADATA_NAMES = frozenset({"zarr.json", ".zgroup", ".zattrs", ".zarray", ".zmetadata"})


class VariantListError(IndexedSubsetError, ValueError):
    """A variant list is malformed, duplicated, or matches nothing."""


class IndexedSubsetAssemblyError(IndexedSubsetError, ValueError):
    """The requested Reference Assembly is not the Store Release's."""


class IndexedSubsetExistsError(IndexedSubsetError, FileExistsError):
    """A published subset already occupies the destination name."""


class IndexedSubsetValidationError(IndexedSubsetError):
    """A staged subset failed validation and must not be published."""


@dataclass(frozen=True)
class VariantList:
    """A parsed variant key list and the checksum of the bytes it came from."""

    path: Path
    sha256: str
    alids: tuple[str, ...]

    @property
    def requested(self) -> int:
        return len(self.alids)


@dataclass(frozen=True)
class ResolvedVariantList:
    """A variant list resolved against one Store Release's Variant Index.

    ``variant_index`` is sorted and unique in Store order regardless of the
    input order.  ``absent`` counts requested keys the store does not carry;
    they are never treated as matches.
    """

    variant_index: np.ndarray
    requested: int
    resolved: int
    absent: int


class OverflowOnlyPolicy(StrEnum):
    """What a Hybrid-root build does with a key only the Overflow axis carries.

    An Indexed Variant Subset indexes the Dense Component's on-panel variants
    (#271), and a key present in the shared union table but absent from that
    component is a request the index cannot answer.  ``refuse`` fails the build
    and names them, which is what this project does with a request whose
    plausible answer would be an incomplete one; ``skip`` leaves them out and
    records the count and a sample, so the omission is counted rather than
    silent (issue #324).
    """

    REFUSE = "refuse"
    SKIP = "skip"


@dataclass(frozen=True)
class OverflowOnly:
    """The requested keys one build left out because only the Overflow carries them.

    ``alids`` holds every skipped key in variant-list order. ``sample`` is the
    deterministic first `OVERFLOW_ONLY_SAMPLE_SIZE` of them, which is what the
    group records and the command reports.  ``refuse`` skips nothing, and a
    Dense root has no Overflow axis, so both record a count of 0 -- a count that
    was taken, not one that was unknown.
    """

    policy: OverflowOnlyPolicy
    alids: tuple[str, ...] = ()

    @property
    def count(self) -> int:
        return len(self.alids)

    @property
    def sample(self) -> tuple[str, ...]:
        return self.alids[:OVERFLOW_ONLY_SAMPLE_SIZE]

    def as_dict(self) -> dict[str, Any]:
        """The JSON form a build result and the CLI summary carry."""
        return {
            "policy": self.policy.value,
            "n_overflow_only": self.count,
            "sample": list(self.sample),
        }


@dataclass(frozen=True)
class IndexedSubsetBuild:
    """What one successful `build_indexed_subset` published.

    ``write_seconds`` and ``validate_seconds`` split the staged publish into the
    construction pass and the publication gate (#270).  ``validation_mode`` is
    the mode the gate used (``sampled`` for a build), and the sample fields name
    the deterministic decoded sample so a reader can reproduce it.
    """

    name: str
    path: Path
    n_analyses: int
    n_subset_variants: int
    requested_count: int
    resolved_count: int
    absent_count: int
    overflow_only: OverflowOnly
    input_sha256: str
    write_seconds: float = 0.0
    validate_seconds: float = 0.0
    validation_mode: str = VALIDATION_MODE_EXHAUSTIVE
    sample_strategy: str = ""
    sample_seed: int = 0
    sample_cells: int = 0
    band_cells_effective: int = 0
    physical_write_unit: int = 0
    source_read_unit: int = 0
    max_materialized_cells: int = 0
    max_materialized_bytes: int = 0
    materialized_plane_cells: Mapping[str, int] = field(default_factory=dict)
    materialized_plane_bytes: Mapping[str, int] = field(default_factory=dict)
    materialized_plane_dtypes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _WriteStats:
    """What one chunk-aligned write materialised, for the declared invariant.

    ``band_cells_effective`` is ``max(band_cells, write_unit * read_unit)`` -- the bound
    the writer enforces (`_tile_bound`) -- and ``max_materialized_cells``/``_bytes`` are the largest
    source block it actually held, so a build records both the invariant and the
    measurement.  The per-plane cells, derived bytes and dtype are recorded so a
    reader can recompute each buffer from the other two (#270 review).
    """

    physical_write_unit: int
    source_read_unit: int
    band_cells_effective: int
    max_materialized_cells: int
    max_materialized_bytes: int
    materialized_plane_cells: Mapping[str, int]
    materialized_plane_bytes: Mapping[str, int]
    materialized_plane_dtypes: Mapping[str, str]


@dataclass(frozen=True)
class _SamplePlan:
    """One build's deterministic decoded sample and the facts that produced it."""

    analyses: np.ndarray
    slots: np.ndarray
    seed: int
    strategy: str

    @property
    def cells(self) -> int:
        return int(len(self.analyses))


@dataclass(frozen=True)
class _SubsetPlan:
    """Everything a prepared build needs to stage and publish its group."""

    store_path: Path
    name: str
    manifest: StoreManifest
    input_sha256: str
    resolved: ResolvedVariantList
    overflow_only: OverflowOnly
    root: Any
    n_analyses: int
    n_variants: int
    fmt: int
    #: The array that holds the release's imputed cells (`imputed`, or 0.4.0's `r2_pred`), or
    #: None for an Observed-Only release.
    mask: str | None
    attrs: dict[str, Any]


# ── Input contract ──────────────────────────────────────────────────────────


def _is_staging_name(name: str) -> bool:
    """Whether a namespace entry is a staging/replacement directory.

    A staging group is `.{name}.tmp.{token}` and a mid-swap replacement is
    `.{name}.old`; both start with a dot and neither is a published index.
    """
    return name.startswith(".")


def _variant_list_identity(format_version: str) -> str:
    return "CPRA" if carries_cpra(format_version) else "ALID"


def read_variant_list(
    path: str | Path, *, format_version: str = ALID_SIDECAR_FORMAT_VERSION,
) -> VariantList:
    """Parse keys in the release's format and retain the digest of the list bytes."""
    list_path = Path(path)
    sha256, lines = _read_variant_keys(list_path, _variant_list_identity(format_version))
    return VariantList(path=list_path, sha256=sha256, alids=tuple(lines))


def _read_variant_keys(path: Path, identity: str) -> tuple[str, dict[str, int]]:
    """Read canonical keys in file order, retaining line numbers for lookup failures."""
    raw = path.read_bytes()
    lines: dict[str, int] = {}
    for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        candidate = line.strip()
        if not candidate:
            continue
        try:
            canonical = (
                parse_cpra(candidate).cpra
                if identity == "CPRA"
                else _canonical_alid_or_none(candidate)
            )
        except ValueError as exc:
            raise VariantListError(f"{path}:{number}: {exc}") from exc
        if canonical is None:
            raise VariantListError(f"{path}:{number}: {candidate!r} is not a canonical ALID")
        if canonical in lines:
            raise VariantListError(f"{path}:{number}: duplicate {identity} {canonical!r}")
        lines[canonical] = number
    return hashlib.sha256(raw).hexdigest(), lines


def _canonical_alid_or_none(candidate: str) -> str | None:
    """`candidate` in canonical form, or None when it is not a canonical ALID."""
    parsed = parse_canonical_alid(candidate)
    if parsed is None:
        return None
    # An indel's order is its meaning (its reference first, ADR 0079), so either
    # order is canonical; alleles of one length must be sorted.
    canonical = canonical_alid(
        parsed.chromosome, parsed.position, parsed.effect_allele, parsed.other_allele
    )
    return canonical if canonical == candidate else None


def resolve_variant_list(
    store_path: str | Path, alids: tuple[str, ...] | list[str]
) -> ResolvedVariantList:
    """Resolve canonical ALIDs to sorted, unique Store Variant Indices.

    Absent ALIDs are dropped and counted, never substituted.  The result is in
    Store order, because the Variant Index is the store's axis and the index's
    arrays are written against the store's order.
    """
    with closing(open_store(store_path).variant_axis(aliases=False)) as axis:
        return _resolved_variant_list(len(alids), axis.indices_by_identifiers(alids))


def _resolved_variant_list(requested: int, indices: np.ndarray) -> ResolvedVariantList:
    unique = np.unique(np.asarray(indices, dtype=np.int64))
    return ResolvedVariantList(
        variant_index=unique,
        requested=requested,
        resolved=len(unique),
        absent=requested - len(unique),
    )


# ── Build ───────────────────────────────────────────────────────────────────


def _check_assembly(manifest: StoreManifest, requested: str) -> str:
    declared = normalise_build(manifest.reference_assembly)
    wanted = normalise_build(requested)
    if declared != wanted:
        raise IndexedSubsetAssemblyError(
            f"requested Reference Assembly {requested!r} ({wanted}) does not match "
            f"this Store Release's {manifest.reference_assembly!r} ({declared}); an "
            "Indexed Variant Subset is only meaningful against the assembly its "
            "Variant Index was built on"
        )
    return wanted


def _physical_write_unit(array: Any) -> int:
    """The variant-axis width at which one write covers one whole store file.

    A Zarr v3 array is sharded: one compressed file per shard, so a write that
    covers part of a shard is a read-modify-write of the whole shard (the
    partial-shard defect #249 fixed for Ragged).  A Zarr v2 array has one file
    per inner chunk.  The output band is therefore the shard where there is
    one, and the inner chunk otherwise; an index plane written on its inner
    chunk in a v3 store would re-encode every shard once per inner chunk.
    """
    shards = getattr(array, "shards", None)
    return max(1, int(shards[1])) if shards is not None else max(1, int(array.chunks[1]))


def _source_read_unit(array: Any) -> int:
    """The primary plane's Analysis-axis read unit, for source-aligned tiling: its inner
    chunk, the unit a read decodes, sharded or not (`inner_chunk_of`).

    A tile that is a whole multiple of this decodes each primary chunk once; a tile that
    is not decodes a chunk it straddles once for every tile it is in (#599 workers review:
    62-Analysis tiles over OGS-00011's 64-wide chunks selected 2,416,648 chunks a plane for
    hm3, 1,208,272 of them distinct).
    """
    return max(1, int(inner_chunk_of(array)[1]))


def _output_write_bands(n_subset: int, write_unit: int) -> list[tuple[int, int]]:
    """Subset-variant bands aligned to the index's physical write unit.

    Each band is a whole store file (a v2 chunk or a v3 shard) along the variant
    axis, so the writer encodes every output file exactly once (#270).  A
    zero-variant subset has no bands; returning an empty list rather than a
    zero-stride ``range`` keeps a caller from crashing on an index that
    validation separately rejects as empty.
    """
    if n_subset <= 0:
        return []
    unit = max(1, int(write_unit))
    return [(start, min(start + unit, n_subset)) for start in range(0, n_subset, unit)]


def _analysis_tiles(
    n_analyses: int, write_unit: int, band_cells: int, read_unit: int
) -> list[tuple[int, int]]:
    """Analysis tiles that bound a write band's memory.

    A band of ``write_unit`` variants times a tile of Analyses stays within
    ``band_cells`` where one primary read unit fits: the tile is the largest whole
    multiple of the primary's Analysis-axis read unit that does, and never less than
    one unit, so no primary chunk is decoded by two tiles (`_source_read_unit`). The
    true bound is therefore ``max(band_cells, write_unit * read_unit)`` -- one output
    unit by one read unit when the budget is smaller -- independent of the subset's
    length (`_tile_bound`).
    """
    if n_analyses <= 0:
        return []
    write_unit = max(1, int(write_unit))
    unit = max(1, min(int(read_unit), n_analyses))
    tile = max(1, int(band_cells) // write_unit) // unit * unit
    tile = min(max(tile, unit), n_analyses)
    return [(start, min(start + tile, n_analyses)) for start in range(0, n_analyses, tile)]


def _tile_bound(n_analyses: int, write_unit: int, band_cells: int, read_unit: int) -> int:
    """The most cells one tile of `_analysis_tiles` holds: ``band_cells``, or one output
    unit by one primary read unit where that is more."""
    unit = max(1, min(int(read_unit), n_analyses))
    return max(int(band_cells), max(1, int(write_unit)) * unit)


def flat_row(key: np.ndarray, width: int) -> np.ndarray:
    """The row of each flat key of a side table over a grid `width` columns wide: a
    primary table's key is ``variant * n_analyses + analysis`` (spec §6a), a subset's
    ``analysis * n_subset + slot``. The subset remap and splice's re-key read keys by
    `flat_row`, `flat_column` and `flat_key` (#521)."""
    return key // width


def flat_column(key: np.ndarray, width: int) -> np.ndarray:
    """The column of each flat key (`flat_row`)."""
    return key % width


def flat_key(row: np.ndarray, column: np.ndarray, width: int) -> np.ndarray:
    """The flat key of cell `(row, column)` in a grid `width` columns wide (`flat_row`)."""
    key: np.ndarray = row * width + column
    return key


def _remap_side_window(
    source_index: np.ndarray,
    source_value: np.ndarray,
    subset: np.ndarray,
    n_analyses: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-key a run of a primary side table into the Analysis-major subset layout, in the
    run's order (`_by_key` sorts the runs' keys once).

    A primary cell's flat position is ``variant * n_analyses + analysis``; the
    subset's is ``analysis * n_subset + slot``.  Positions whose variant is not
    in the subset are dropped -- they are not cells this index holds.
    """
    index = np.asarray(source_index, dtype=np.int64)
    value = np.asarray(source_value, dtype=np.float32)
    if len(index) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    slots = _subset_slots(index, subset, n_analyses)
    hit = _subset_side_table_hits(index, slots, subset, n_analyses)
    return flat_key(flat_column(index, n_analyses)[hit], slots[hit], len(subset)), value[hit]


@dataclass(frozen=True)
class _SideWindows(OpensOnce):
    """A primary side table's entries at the subset's variants, a window of entries a
    band: re-keyed into the subset's layout (`_remap_side_window`) for the writer, or as
    the primary keys them (``rekeyed`` False) for validation (`_subset_eaf_cells`). Each
    worker reads its own window of the table, never the whole of it (OGS-00011's EAF
    exception table is 2,020,464,803 entries, 24 GB as read and four times that as its
    slots, hits and keys were held at once, #599 post)."""

    release: str
    names: tuple[str, str]
    subset: np.ndarray
    n_analyses: int
    rekeyed: bool = True
    #: Where a re-keyed window's entries are spilled, sorted by key, for the parent to
    #: merge (`_spilled_runs`); the window's entries come back to the parent unspilled
    #: where it is empty.
    spill: str = ""

    def band(self, lo: int, hi: int) -> Any:
        root = self.opened(lambda: release_arrays(Path(self.release)))
        index_name, value_name = self.names
        if not self.rekeyed:
            return _primary_window(root, self.names, lo, hi, self.subset, self.n_analyses)
        entries = _remap_side_window(root[index_name][lo:hi], root[value_name][lo:hi],
                                     self.subset, self.n_analyses)
        if not self.spill:
            return entries
        keys, values = _by_key(*entries)
        if len(keys):
            run = Path(self.spill) / f"{lo:020d}"
            np.save(f"{run}.keys.npy", keys)
            np.save(f"{run}.values.npy", values)
        return lo, len(keys)


#: What one entry of a side table's window costs its worker: the key and value read, their
#: slot, row and column, the hit mask and the re-keyed key.
_SIDE_ENTRY_BYTES = 8 + 4 + 8 + 8 + 8 + 1 + 8


def _by_key(index: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A re-keyed table's entries sorted by key, stably: entries in table order give the
    table a whole-table re-key gives, however they were cut into runs."""
    order = np.argsort(index, kind="stable")
    return index[order], value[order]


def _remap_side_table(
    source_index: np.ndarray, source_value: np.ndarray, subset: np.ndarray, n_analyses: int
) -> tuple[np.ndarray, np.ndarray]:
    """A primary side table held whole, re-keyed into the subset layout and sorted by key:
    what validation expects of a subset's table."""
    return _by_key(*_remap_side_window(source_index, source_value, subset, n_analyses))


def _side_windows(
    work: _SideWindows, length: int, n_workers: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """``work``'s windows (`EXCEPTION_TABLE_WINDOW`) of a table of ``length`` entries,
    across ``n_workers`` forked workers, each window's kept entries in table order."""
    windows = [(lo, min(lo + EXCEPTION_TABLE_WINDOW, length))
               for lo in range(0, length, EXCEPTION_TABLE_WINDOW)]
    return list(banded_pass(
        work, windows, n_workers, what=f"the subset's {work.names[0]}",
        band_bytes=_SIDE_ENTRY_BYTES * EXCEPTION_TABLE_WINDOW,
        result_bytes=12 * EXCEPTION_TABLE_WINDOW))


def _joined(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Windows' kept entries, one table in table order."""
    if not parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    return (np.concatenate([part[0] for part in parts]),
            np.concatenate([part[1] for part in parts]))


def _spilled_runs(
    work: _SideWindows, length: int, n_workers: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """A primary side table of ``length`` entries re-keyed into the subset layout: its
    windows (`EXCEPTION_TABLE_WINDOW`) across ``n_workers`` forked workers, each window's
    kept entries sorted by key, stably, in its worker and spilled to ``work.spill``; the
    runs, mapped from there and never read in, in table order (`_merged_runs`)."""
    windows = [(lo, min(lo + EXCEPTION_TABLE_WINDOW, length))
               for lo in range(0, length, EXCEPTION_TABLE_WINDOW)]
    spilled = list(banded_pass(
        work, windows, n_workers, what=f"the subset's {work.names[0]}",
        band_bytes=(_SIDE_ENTRY_BYTES + _SORTED_ENTRY_BYTES) * EXCEPTION_TABLE_WINDOW,
        result_bytes=16))
    return [(np.load(f"{run}.keys.npy", mmap_mode="r"),
             np.load(f"{run}.values.npy", mmap_mode="r"))
            for run in (Path(work.spill) / f"{lo:020d}" for lo, n in spilled if n)]


#: What one entry costs a window's worker to sort and spill: its order, and the key and
#: value it sorts.
_SORTED_ENTRY_BYTES = 8 + 8 + 4


def _merged_runs(
    runs: list[tuple[np.ndarray, np.ndarray]], budget: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Runs each sorted by key, stably, merged into one table in key order, a range of keys
    at a time holding at most ``budget`` entries (`_key_ranges`): each range's slices of
    the runs, in run order, sorted stably (`_by_key`). Equal keys keep run order, then
    their order within the run, so the table is the one the runs' entries joined in table
    order and sorted once give, at a bound of ``budget`` entries however large it is
    (#599 workers review: the hm3 subset's 29.5 M EAF exceptions were sorted whole in the
    parent, and a subset covering OGS-00011's axis would hold its 2.02 G, 60 GiB)."""
    runs = [(keys, values) for keys, values in runs if len(keys)]
    lo, hi = _key_span([keys for keys, _ in runs])
    for a, b in _key_ranges([keys for keys, _ in runs], lo, hi, budget):
        yield _by_key(*_joined([_key_range(keys, values, a, b) for keys, values in runs]))


def _key_span(runs: list[np.ndarray]) -> tuple[int, int]:
    """The keys ``[lo, hi)`` sorted, non-empty ``runs`` span; ``(0, 0)`` for none."""
    if not runs:
        return 0, 0
    return min(int(keys[0]) for keys in runs), max(int(keys[-1]) for keys in runs) + 1


def _key_range(
    keys: np.ndarray, values: np.ndarray, a: int, b: int
) -> tuple[np.ndarray, np.ndarray]:
    """A sorted run's entries with keys in ``[a, b)``, read in from where it is mapped."""
    i, j = np.searchsorted(keys, [a, b])
    return np.asarray(keys[i:j]), np.asarray(values[i:j])


def _key_ranges(
    runs: list[np.ndarray], lo: int, hi: int, budget: int
) -> Iterator[tuple[int, int]]:
    """Ranges of keys ``[a, b)`` that cover ``[lo, hi)`` in order, each holding at most
    ``budget`` of the sorted ``runs``' entries, or a single key: halved until they do."""
    pending = [(lo, hi)] if lo < hi else []
    while pending:
        a, b = pending.pop()
        held = sum(int(np.diff(np.searchsorted(keys, [a, b]))[0]) for keys in runs)
        if held <= budget or b - a == 1:
            if held:
                yield a, b
            continue
        middle = a + (b - a) // 2
        pending.extend([(middle, b), (a, middle)])


def _subset_slots(
    index: np.ndarray, subset: np.ndarray, n_analyses: int
) -> np.ndarray:
    """Where each primary cell's variant sits in the subset's Variant Index."""
    slots: np.ndarray = np.searchsorted(subset, flat_row(index, n_analyses))
    return slots


def _subset_side_table_hits(
    index: np.ndarray, slots: np.ndarray, subset: np.ndarray, n_analyses: int
) -> np.ndarray:
    """Which of a primary side table's cells sit at a variant the subset holds.

    A slot the search found can hold a different variant, so it is the match
    itself that decides.  The writer's remap and the validator's read of it ask
    this one question, so they ask it here.
    """
    in_bounds = slots < len(subset)
    slot = np.full(len(index), 0, dtype=np.int64)
    slot[in_bounds] = slots[in_bounds]
    hit: np.ndarray = subset[slot] == flat_row(index, n_analyses)
    hit[~in_bounds] = False
    return hit


def _read_side(root: Any, name: str) -> np.ndarray:
    return np.asarray(root[name][:], dtype=np.int64 if name.endswith("index") else np.float32)


def _release_mask(manifest: StoreManifest) -> str | None:
    """The array that holds this release's imputed cells, by ogquery's rule: `r2_pred` for a
    0.4.0 Reference-Completed release, `imputed` for an earlier one, None where it is
    Observed-Only."""
    return expected_mask_array(
        manifest.completion_state is CompletionState.REFERENCE_COMPLETED, manifest.format_version
    )


def _mask_array(group: Any) -> Any | None:
    """The mask array a group (the release's data group, or a subset) stores, or None."""
    name = store_arrays.mask_plane(group)
    return None if name is None else group[name]


def _create_subset_arrays(
    group: Any,
    encoding: StoreEncoding,
    codec: StoreCodec,
    n_analyses: int,
    n_subset: int,
    *,
    mask: str | None,
) -> tuple[Any, Any, Any | None, Any | None]:
    """Create the Analysis-major statistic planes, filled with each plane's marker.

    A Reference-Completed release additionally gains the mask its release stores (`mask`:
    `imputed`, or 0.4.0's `r2_pred` score, fill `R2_NONE`), which is per cell: Association
    Status is not an Analysis-level fact (#266).
    """
    comp = store_arrays.compressor()
    z = store_arrays.create_array(
        group,
        "z",
        ArrayRole.INDEXED_SUBSET_PLANE,
        shape=(n_analyses, n_subset),
        dtype=encoding.z.dtype,
        fill_value=codec.z_fill_value,
        compressor=comp,
    )
    se = store_arrays.create_array(
        group,
        "se",
        ArrayRole.INDEXED_SUBSET_PLANE,
        shape=(n_analyses, n_subset),
        dtype=encoding.se.dtype,
        fill_value=codec.se_fill_value,
        compressor=comp,
    )
    eaf = None
    if not encoding.eaf.is_absent:
        eaf = store_arrays.create_array(
            group,
            "eaf",
            ArrayRole.INDEXED_SUBSET_PLANE,
            shape=(n_analyses, n_subset),
            dtype=encoding.eaf.dtype,
            fill_value=codec.eaf_fill_value,
            compressor=comp,
        )
    imputed = None
    if mask is not None:
        imputed = store_arrays.create_array(
            group,
            mask,
            ArrayRole.INDEXED_SUBSET_PLANE,
            shape=(n_analyses, n_subset),
            dtype="uint8",
            fill_value=R2_NONE if mask == R2_PRED else 0,
            compressor=comp,
        )
    return z, se, eaf, imputed


def _plane_units(
    target: Any, source: Any, subset: np.ndarray, n_analyses: int, band_cells: int
) -> list[tuple[int, int, int, int]]:
    """One primary plane's copy into the index as units ``(start, stop, a0, a1)``: the
    subset's variants ``[start, stop)`` of Analyses ``[a0, a1)``, a whole output file along
    the variant axis (`_output_write_bands`) and a tile of Analyses within the band budget
    (`_analysis_tiles`), so no two units write one output file.

    Refuses a unit above the declared bound, so the invariant cannot drift silently.
    """
    write_unit = _physical_write_unit(target)
    read_unit = _source_read_unit(source)
    bound = _tile_bound(n_analyses, write_unit, band_cells, read_unit)
    units = [
        (start, stop, a0, a1)
        for start, stop in _output_write_bands(len(subset), write_unit)
        for a0, a1 in _analysis_tiles(n_analyses, write_unit, band_cells, read_unit)
    ]
    for start, stop, a0, a1 in units:
        cells = (stop - start) * (a1 - a0)
        if cells > bound:
            raise IndexedSubsetError(
                f"Indexed Variant Subset writer materialised {cells} source cells in "
                f"one band, above the declared bound of {bound} (band_cells="
                f"{band_cells}, physical write unit={write_unit}, read unit={read_unit})"
            )
    return units


@dataclass(frozen=True)
class _PlaneCopy(OpensOnce):
    """The planes' copy into the staged index, a unit a band (`_plane_units`, numbered in
    plane order): each worker reads its unit's cells of the primary plane and writes its
    own output files, so the planes are decoded across the workers, not by one process
    (5,331 s for hm3 on OGS-00011, one process, #599 post)."""

    paths: _SubsetPaths
    planes: tuple[str, ...]
    subset: np.ndarray
    units: np.ndarray

    def band(self, lo: int, hi: int) -> list[tuple[int, int]]:
        sources, targets = self.opened(self._open)
        done = []
        for plane, start, stop, a0, a1 in self.units[lo:hi].tolist():
            rows = self.subset[start:stop]
            targets[plane][a0:a1, start:stop] = np.asarray(sources[plane].oindex[rows, a0:a1]).T
            done.append((plane, (stop - start) * (a1 - a0)))
        return done

    def _open(self) -> tuple[list[Any], list[Any]]:
        root = release_arrays(self.paths.release)
        staged = store_arrays.open_group_for_write(self.paths.staged, "a",
                                                   zarr_format=self.paths.fmt)
        return [root[name] for name in self.planes], [staged[name] for name in self.planes]


#: What one cell of a plane-copy unit costs its worker, per byte of the plane's code: the
#: cells read, their transpose and the encoded output, with room for the decoded chunks.
_COPY_BYTES_PER_CODE_BYTE = 4


def _copy_plane_bands(
    targets: Mapping[str, Any],
    root: Any,
    subset: np.ndarray,
    n_analyses: int,
    band_cells: int,
    paths: _SubsetPaths,
    n_workers: int,
) -> tuple[int, list[tuple[str, int, str]]]:
    """Copy every plane (``targets``, by name, each the primary plane of its name) across
    ``n_workers`` forked workers, and return the largest block and each (plane, cells,
    dtype)."""
    names = tuple(targets)
    units = np.array([
        (plane, *unit) for plane, name in enumerate(names)
        for unit in _plane_units(targets[name], root[name], subset, n_analyses, band_cells)
    ], dtype=np.int64).reshape(-1, 5)
    cells = np.zeros(len(names), dtype=np.int64)
    itemsize = max((np.dtype(root[name].dtype).itemsize for name in names), default=1)
    largest = int(((units[:, 2] - units[:, 1]) * (units[:, 4] - units[:, 3])).max(initial=0))
    work = _PlaneCopy(paths, names, subset, units)
    for done in banded_pass(work, [(i, i + 1) for i in range(len(units))], n_workers,
                            what="the subset's planes",
                            band_bytes=_COPY_BYTES_PER_CODE_BYTE * itemsize * largest):
        for plane, held in done:
            cells[plane] = max(cells[plane], held)
    buffers = [(name, int(cells[i]), str(np.dtype(root[name].dtype)))
               for i, name in enumerate(names)]
    return int(cells.max(initial=0)), buffers


@dataclass(frozen=True)
class _SubsetPaths:
    """Where a build's forked workers open what they read and write: the release's data
    group (`release_arrays`) and the staged subset group, of Zarr format ``fmt``."""

    release: Path
    staged: Path
    fmt: int


@dataclass(frozen=True)
class _TableWalk:
    """A release whose side tables a build's gate walks across ``n_workers`` workers."""

    release: Path
    n_workers: int


@dataclass(frozen=True)
class _SideSource:
    """The release a side table is re-keyed from, and the workers its windows run on."""

    root: Any
    paths: _SubsetPaths
    n_workers: int


def _remap_and_write(
    group: Any,
    source: _SideSource,
    table_type: type[Any],
    index_name: str,
    value_name: str,
    subset: np.ndarray,
    n_analyses: int,
) -> None:
    """Re-key one primary side table and write it beside the indexed planes: its windows
    re-keyed and sorted across the workers and spilled beside the staged group
    (`_spilled_runs`), then merged a bounded range of keys at a time (`_merged_runs`)
    into the table as `write_exact_table` writes it (`EncodedTable`). The parent holds at
    most `EXCEPTION_TABLE_WINDOW` entries, whatever the subset's size."""
    staged = source.paths.staged
    with tempfile.TemporaryDirectory(dir=staged, prefix=f".{index_name}.runs-") as spill:
        work = _SideWindows(str(source.paths.release), (index_name, value_name), subset,
                            n_analyses, spill=spill)
        runs = _spilled_runs(work, array_length(source.root[index_name]), source.n_workers)
        table = EncodedTable(group, staged, table_type, ArrayRole.EXCEPTION_TABLE,
                             sum(len(keys) for keys, _ in runs), store_arrays.compressor())
        try:
            for keys, values in _merged_runs(runs, EXCEPTION_TABLE_WINDOW):
                table.add(keys, values)
            table.finish()
        except BaseException:
            table.discard()
            raise
        finally:
            del runs


def _write_z_side_tables(
    group: Any, source: _SideSource, encoding: StoreEncoding, subset: np.ndarray,
    n_analyses: int,
) -> None:
    if not encoding.z.is_fixed_point:
        return
    _remap_and_write(
        group, source, ZOverflowTable, Z_OVERFLOW_INDEX, Z_OVERFLOW_VALUE, subset, n_analyses
    )


def _write_eaf_side_tables(
    group: Any, source: _SideSource, encoding: StoreEncoding, subset: np.ndarray,
    n_analyses: int,
) -> None:
    root = source.root
    if encoding.eaf.reference:
        # The panel frequency is per variant and identical for every Analysis
        # imputed there, so the subset's copy is the primary's restricted to the
        # subset's variants -- not one recomputed from the subset (#266).
        store_arrays.create_array(
            group,
            EAF_REFERENCE,
            ArrayRole.PER_VARIANT,
            data=np.asarray(root[EAF_REFERENCE].oindex[subset], dtype=np.float32),
            dtype="float32",
            compressor=store_arrays.compressor(),
            hint=store_layout.INDEXED_SUBSET_CHUNK,
        )
    if not encoding.eaf.is_residual:
        return
    baseline = np.asarray(root[EAF_BASELINE].oindex[subset], dtype=np.float32)
    store_arrays.create_array(
        group,
        EAF_BASELINE,
        ArrayRole.PER_VARIANT,
        data=baseline,
        dtype="float32",
        compressor=store_arrays.compressor(),
        hint=store_layout.INDEXED_SUBSET_CHUNK,
    )
    _remap_and_write(
        group,
        source,
        EafExceptionTable,
        EAF_EXCEPTION_INDEX,
        EAF_EXCEPTION_VALUE,
        subset,
        n_analyses,
    )


def _write_se_side_tables(
    group: Any, source: _SideSource, encoding: StoreEncoding, subset: np.ndarray,
    n_analyses: int,
) -> None:
    if not encoding.se.is_residual:
        return
    store_arrays.create_array(
        group,
        SE_COEFFICIENTS,
        ArrayRole.SE_COEFFICIENTS,
        data=np.asarray(source.root[SE_COEFFICIENTS][:], dtype=np.float32),
        dtype="float32",
        compressor=store_arrays.compressor(),
    )
    _remap_and_write(
        group,
        source,
        SeExceptionTable,
        _SE_EXCEPTION_INDEX,
        _SE_EXCEPTION_VALUE,
        subset,
        n_analyses,
    )


def write_indexed_subset_group(
    group: Any,
    root: Any,
    encoding: StoreEncoding,
    subset: np.ndarray,
    n_analyses: int,
    attrs: dict[str, Any],
    band_cells: int,
    *,
    mask: str | None,
    paths: _SubsetPaths,
    n_workers: int,
) -> _WriteStats:
    """Write one complete Indexed Variant Subset group from the primary planes.

    Every array a published subset holds is created here; validation compares
    what this wrote against the primaries, and a caller never assembles the
    group by hand.  The planes are copied one output store file at a time,
    plane by plane, so each compressed chunk or shard is encoded once and peak
    memory is one band of one plane rather than the subset matrix (#270).

    Returns the invariant and the measured maximum source block for the build
    result: ``max_materialized <= max(band_cells, write_unit * read_unit)`` (`_tile_bound`).

    ``mask`` is the array the release's Completion State and format say hold its imputed
    cells (`_release_mask`), passed in rather than re-derived from the presence of a primary
    array: a Reference-Completed index must carry that mask, and an Observed-Only one none.

    The planes' units and the side tables' windows run across ``n_workers`` forked workers
    (`store.banded_pass`, each pool capped by memory), which open the release and the staged
    group at ``paths``; the arrays are created here first, and what is written is the
    one-process build's, array for array (#599 post).
    """
    subset = np.asarray(subset, dtype=np.int64)
    n_subset = len(subset)
    codec = StoreCodec(encoding)
    store_arrays.create_array(
        group,
        "variant_index",
        ArrayRole.INDEXED_SUBSET_VARIANT_INDEX,
        data=subset.astype("int32"),
        dtype="int32",
        compressor=store_arrays.compressor(),
    )
    z_target, se_target, eaf_target, imputed_target = _create_subset_arrays(
        group, encoding, codec, n_analyses, n_subset, mask=mask
    )
    targets = {"z": z_target, "se": se_target}
    if eaf_target is not None:
        targets["eaf"] = eaf_target
    if imputed_target is not None and mask is not None:
        targets[mask] = imputed_target
    max_materialized, buffers = _copy_plane_bands(
        targets, root, subset, n_analyses, band_cells, paths, n_workers)
    source = _SideSource(root, paths, n_workers)
    _write_z_side_tables(group, source, encoding, subset, n_analyses)
    _write_eaf_side_tables(group, source, encoding, subset, n_analyses)
    _write_se_side_tables(group, source, encoding, subset, n_analyses)
    group.attrs.update(attrs)
    return _write_stats(z_target, root["z"], n_analyses, band_cells, max_materialized, buffers)


def _write_stats(
    z_target: Any,
    z_source: Any,
    n_analyses: int,
    band_cells: int,
    max_materialized: int,
    buffers: list[tuple[str, int, str]],
) -> _WriteStats:
    """The declared band invariant and the measured per-plane raw buffers."""
    write_unit = _physical_write_unit(z_target)
    read_unit = _source_read_unit(z_source)
    cells = {name: count for name, count, _dtype in buffers}
    dtypes = {name: dtype for name, _count, dtype in buffers}
    byte_sizes = {
        name: count * np.dtype(dtype).itemsize for name, count, dtype in buffers
    }
    return _WriteStats(
        physical_write_unit=write_unit,
        source_read_unit=max(1, min(read_unit, n_analyses)),
        band_cells_effective=_tile_bound(n_analyses, write_unit, band_cells, read_unit),
        max_materialized_cells=max_materialized,
        max_materialized_bytes=max(byte_sizes.values(), default=0),
        materialized_plane_cells=MappingProxyType(cells),
        materialized_plane_bytes=MappingProxyType(byte_sizes),
        materialized_plane_dtypes=MappingProxyType(dtypes),
    )


def _check_layout(manifest: StoreManifest, root: Any) -> None:
    """Refuse anything but a Dense Store Release an index can reproduce.

    Observed-Only and Reference-Completed Dense are both supported (#264,
    #266).  Ragged and Hybrid remain explicit failures (ADR 0061).  A
    Reference-Completed release must carry its per-cell mask (`imputed`, or 0.4.0's
    `r2_pred`): without it the index cannot reproduce Association Status, so it is
    refused here rather than written incompletely.
    """
    if manifest.primary_layout is not PrimaryStorageLayout.DENSE:
        raise IndexedSubsetError(
            "Indexed Variant Subsets are Dense-only (ADR 0061); this release's "
            f"primary_layout is {manifest.primary_layout.value!r}"
        )
    if manifest.completion_state is CompletionState.OBSERVED_ONLY:
        if manifest.encoding.eaf.reference:
            raise IndexedSubsetError(
                "this Observed-Only release declares reference EAF, which an "
                "Observed-Only index does not carry; refusing rather than writing an "
                "index that cannot reproduce the release's ordinary result"
            )
        return
    if _release_mask(manifest) not in root:
        raise IndexedSubsetError(
            "this Reference-Completed release carries no per-cell imputed mask; an "
            "Indexed Variant Subset cannot reproduce Association Status without it"
        )


def _build_attributes(
    name: str,
    manifest: StoreManifest,
    input_sha256: str,
    resolved: ResolvedVariantList,
    n_analyses: int,
    n_subset: int,
    overflow_only: OverflowOnly,
) -> dict[str, Any]:
    return {
        ATTR_SCHEMA: INDEXED_SUBSET_SCHEMA_VERSION,
        ATTR_NAME: name,
        ATTR_PROFILE: FULL_STATISTIC_PROFILE,
        ATTR_ENCODING: manifest.encoding.to_manifest(),
        ATTR_REFERENCE_ASSEMBLY: normalise_build(manifest.reference_assembly),
        ATTR_SOURCE_STORE_ID: manifest.store_id,
        ATTR_SOURCE_RELEASE_ID: manifest.release_id,
        ATTR_SOURCE_FORMAT_VERSION: manifest.format_version,
        ATTR_N_ANALYSES: int(n_analyses),
        ATTR_N_SUBSET_VARIANTS: int(n_subset),
        ATTR_INPUT_SHA256: input_sha256,
        ATTR_REQUESTED_COUNT: int(resolved.requested),
        ATTR_RESOLVED_COUNT: int(resolved.resolved),
        ATTR_ABSENT_COUNT: int(resolved.absent),
        ATTR_OVERFLOW_ONLY_COUNT: int(overflow_only.count),
        ATTR_OVERFLOW_ONLY_SAMPLE: list(overflow_only.sample),
        ATTR_BUILDER_VERSION: installed_version(),
        ATTR_CREATED_AT: dt.datetime.now(dt.UTC).isoformat(),
        ATTR_ORDER: _SUBSET_ORDER,
    }


def _resolve_build_target(store_path: Path) -> tuple[Path, StoreManifest, Path | None]:
    """The release the index physically belongs to, and its Hybrid root if any.

    A Dense release is its own target.  A Hybrid release's target is its
    self-contained Dense Component (``<root>/dense``), returned with the root so
    the variant-list check can distinguish an overflow-only key from one truly
    absent from the shared union table (issue #271).  A Ragged release is
    returned unchanged and refused by `_check_layout` with the existing
    Dense-only message.
    """
    release = open_store(store_path)
    if release.manifest.primary_layout is PrimaryStorageLayout.HYBRID:
        dense_path = dense_component_path(store_path)
        try:
            dense_manifest = open_store(dense_path).manifest
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise IndexedSubsetError(
                f"Hybrid release {store_path} has no readable Dense Component at "
                f"{dense_path}: {exc}"
            ) from exc
        return dense_path, dense_manifest, store_path
    return store_path, release.manifest, None


def _matched_keys(axis: AnyVariantAxis, variant_index: np.ndarray) -> set[str]:
    """Read canonical keys back in the axis that resolved their Variant Indices.

    The Store Reader knows the axis's identity column and handles legacy
    rows that require a table read.
    """
    if len(variant_index) == 0:
        return set()
    identity = axis.identity_by_indices(
        np.asarray(variant_index, dtype=np.int64), expect_space=axis.index_space
    )
    key = "cpra" if axis.keys_are_cpra else "alid"
    if identity is not None:
        return {str(identifier) for identifier in identity[key]}
    return {
        str(record[key])
        for record in axis.by_indices(variant_index, expect_space=axis.index_space).values()
    }


def _off_panel_candidates(
    axis: AnyVariantAxis, dense_path: Path, keys: list[str], dense_resolved: ResolvedVariantList,
) -> list[str]:
    """Requested keys the Dense Component does not carry, in variant-list order.

    A count mismatch would make the Overflow receipt unreliable.
    """
    dense_keys = _matched_keys(axis, dense_resolved.variant_index)
    if len(dense_keys) != dense_resolved.resolved:
        raise IndexedSubsetError(
            f"internal error resolving the variant list against Dense Component "
            f"{dense_path}: {dense_resolved.resolved} Variant Indices resolved but "
            f"{len(dense_keys)} distinct keys were read back; refusing to guess "
            "which requested variants are on-panel"
        )
    return [key for key in keys if key not in dense_keys]


def _refuse_swapped_alleles(
    misses: tuple[VariantMiss, ...], list_path: Path, lines: Mapping[str, int],
) -> None:
    """Catch a REF-second legacy spelling before it can be counted as absent (§10b)."""
    for miss in misses:
        if miss.reason == SWAPPED_ALLELES:
            raise VariantListError(
                f"{list_path}:{lines[miss.identifier]}: {miss.identifier!r} has swapped "
                f"REF and ALT. The Store row is {miss.cpra!r}; align the list to CPRA first."
            )


def _resolve_on_axes(
    dense_path: Path, hybrid_root: Path | None, list_path: Path, lines: Mapping[str, int],
) -> tuple[ResolvedVariantList, tuple[str, ...]]:
    """Resolve panel-local membership and use the owning axis to classify misses.

    A Hybrid root owns the shared axis, including variants only the Overflow
    holds. A direct nested-Dense build owns only the panel-local scope.
    """
    keys = list(lines)
    with closing(open_store(dense_path).variant_axis(aliases=False)) as axis:
        lookup = axis.resolve_identifiers(keys)
        resolved = _resolved_variant_list(len(keys), lookup.indices)
        if hybrid_root is None:
            _refuse_swapped_alleles(lookup.misses, list_path, lines)
            return resolved, ()
        candidates = _off_panel_candidates(axis, dense_path, keys, resolved)
    if not candidates:
        return resolved, ()
    with closing(open_store(hybrid_root).variant_axis(aliases=False)) as shared_axis:
        lookup = shared_axis.resolve_identifiers(candidates)
        _refuse_swapped_alleles(lookup.misses, list_path, lines)
        overflow = _matched_keys(shared_axis, lookup.indices)
    return resolved, tuple(key for key in candidates if key in overflow)


def _refuse_overflow(hybrid_root: Path | None, overflow: tuple[str, ...], identity: str) -> None:
    preview = ", ".join(repr(key) for key in overflow[:5])
    suffix = f" (and {len(overflow) - 5} more)" if len(overflow) > 5 else ""
    raise IndexedSubsetError(
        f"{len(overflow)} requested canonical {identity}(s) belong only to the shared/overflow "
        f"axis of Hybrid release {hybrid_root} and cannot be indexed by its Dense "
        f"Component's Indexed Variant Subset: {preview}{suffix}. An Indexed Variant "
        "Subset indexes the Dense Component's on-panel variants only; remove these "
        f"{identity}s, pass --overflow-only skip to leave them out and count them, or query "
        "them through the ordinary hybrid association path"
    )


def _resolve_inputs(
    target_path: Path,
    manifest: StoreManifest,
    variant_list_path: str | Path,
    reference_assembly: str,
    hybrid_root: Path | None,
    overflow_only: OverflowOnlyPolicy,
) -> tuple[str, ResolvedVariantList, OverflowOnly]:
    """Check the assembly and resolve the list against the owning release.

    On a Hybrid root the list is resolved against the nested Dense Component and
    any requested key that belongs only to the shared/overflow axis is refused,
    or under ``overflow_only=skip`` left out and counted separately (#271,
    #324).  A key absent from the shared union table is still counted and
    recorded as absent, because the shared table makes that distinction
    observable; the skipped count is recorded beside it, never folded into it.
    """
    _check_assembly(manifest, reference_assembly)
    identity = _variant_list_identity(manifest.format_version)
    list_path = Path(variant_list_path)
    sha256, lines = _read_variant_keys(list_path, identity)
    resolved, overflow = _resolve_on_axes(target_path, hybrid_root, list_path, lines)
    if overflow:
        if overflow_only is OverflowOnlyPolicy.REFUSE:
            _refuse_overflow(hybrid_root, overflow, identity)
        if len(overflow) > resolved.absent:
            raise IndexedSubsetError(
                f"internal error resolving the variant list against Dense Component "
                f"{target_path}: {len(overflow)} {identity}s were classified as "
                f"overflow-only but only {resolved.absent} of the requested {identity}s "
                "were not resolved; refusing to guess which counts they belong to"
            )
        resolved = replace(resolved, absent=resolved.absent - len(overflow))
        log.warning(
            "%d of %d requested %ss belong only to the shared/overflow axis and "
            "were not indexed (--overflow-only skip)",
            len(overflow), resolved.requested, identity,
        )
    if resolved.resolved == 0:
        raise VariantListError(
            f"variant list {list_path} names no Store variants; an Indexed "
            "Variant Subset with no variants is not a valid index"
        )
    if resolved.absent:
        log.warning(
            "%d of %d requested %ss are absent from this Store Release and were not indexed",
            resolved.absent, resolved.requested, identity,
        )
    return sha256, resolved, OverflowOnly(overflow_only, overflow)


def _prepare_subset(
    store_path: str | Path,
    subset_name: str,
    variant_list_path: str | Path,
    reference_assembly: str,
    band_cells: int,
    overflow_only: OverflowOnlyPolicy,
) -> _SubsetPlan:
    """Validate the whole input contract and open the release, before any write."""
    store_path = Path(store_path)
    name = parse_indexed_subset_name(subset_name)
    if band_cells <= 0:
        raise IndexedSubsetError(f"band_cells must be positive, got {band_cells}")
    target_path, manifest, hybrid_root = _resolve_build_target(store_path)
    input_sha256, resolved, overflow = _resolve_inputs(
        target_path,
        manifest,
        variant_list_path,
        reference_assembly,
        hybrid_root,
        overflow_only,
    )
    root = release_arrays(target_path)
    _check_layout(manifest, root)
    n_analyses = int(root["z"].shape[1])
    n_variants = int(root["z"].shape[0])
    attrs = _build_attributes(
        name,
        manifest,
        input_sha256,
        resolved,
        n_analyses,
        len(resolved.variant_index),
        overflow,
    )
    return _SubsetPlan(
        store_path=target_path,
        name=name,
        manifest=manifest,
        input_sha256=input_sha256,
        resolved=resolved,
        overflow_only=overflow,
        root=root,
        n_analyses=n_analyses,
        n_variants=n_variants,
        fmt=zarr_format_for_version(manifest.format_version, source=f"release at {target_path}"),
        mask=_release_mask(manifest),
        attrs=attrs,
    )


def _ensure_indexed_subset_namespace(store_path: Path, fmt: int) -> None:
    """Create the optional namespace group, serialised against other creators.

    Namespace creation is a write to ``data.zarr``, so it must not race: two
    first-time builds for different names would otherwise both observe the
    namespace absent and both create it (#264 review).  The lock is the
    ``data.zarr`` inode -- a directory every creator shares -- and is released
    before the staged build takes the namespace's own publication lock, so the
    two locks are never nested.
    """
    data_path = store_path / "data.zarr"
    try:
        with directory_lock(data_path):
            root = store_arrays.open_group_for_write(data_path, "a", zarr_format=fmt)
            store_arrays.require_group(root, INDEXED_SUBSETS_GROUP)
    except IndexedSubsetError:
        raise
    except Exception as exc:
        raise IndexedSubsetError(
            f"could not create the indexed-subset namespace in {data_path}: {exc}"
        ) from exc


def _publish_subset(
    plan: _SubsetPlan, overwrite: bool, band_cells: int, *, n_workers: int
) -> IndexedSubsetBuild:
    """Stage, validate and atomically publish one prepared subset."""
    dest = plan.store_path / "data.zarr" / INDEXED_SUBSETS_GROUP / plan.name
    _ensure_indexed_subset_namespace(plan.store_path, plan.fmt)
    write_seconds = 0.0
    validate_seconds = 0.0
    write_stats = _WriteStats(
        0,
        0,
        max(int(band_cells), 1),
        0,
        0,
        MappingProxyType({}),
        MappingProxyType({}),
        MappingProxyType({}),
    )
    try:
        with staged_named_group(dest, overwrite=overwrite) as work:
            staged = store_arrays.open_group_for_write(
                work, "w", zarr_format=plan.fmt
            )
            started = time.perf_counter()
            write_stats = write_indexed_subset_group(
                staged,
                plan.root,
                plan.manifest.encoding,
                plan.resolved.variant_index,
                plan.n_analyses,
                plan.attrs,
                band_cells,
                mask=plan.mask,
                paths=_SubsetPaths(plan.store_path, Path(work), plan.fmt),
                n_workers=n_workers,
            )
            write_seconds = time.perf_counter() - started
            started = time.perf_counter()
            sample = _validate_staged(plan, work, n_workers)
            validate_seconds = time.perf_counter() - started
    except DestinationExistsError as exc:
        raise IndexedSubsetExistsError(str(exc)) from exc
    return _published_build(
        plan, dest, sample, write_stats, write_seconds, validate_seconds
    )


def _published_build(
    plan: _SubsetPlan,
    dest: Path,
    sample: _SamplePlan | None,
    write_stats: _WriteStats,
    write_seconds: float,
    validate_seconds: float,
) -> IndexedSubsetBuild:
    """The result record for one published group, from what the build measured."""
    return IndexedSubsetBuild(
        name=plan.name,
        path=dest,
        n_analyses=plan.n_analyses,
        n_subset_variants=int(len(plan.resolved.variant_index)),
        requested_count=plan.resolved.requested,
        resolved_count=plan.resolved.resolved,
        absent_count=plan.resolved.absent,
        overflow_only=plan.overflow_only,
        input_sha256=plan.input_sha256,
        write_seconds=write_seconds,
        validate_seconds=validate_seconds,
        validation_mode=VALIDATION_MODE_SAMPLED,
        sample_strategy="" if sample is None else sample.strategy,
        sample_seed=0 if sample is None else sample.seed,
        sample_cells=0 if sample is None else sample.cells,
        band_cells_effective=write_stats.band_cells_effective,
        physical_write_unit=write_stats.physical_write_unit,
        source_read_unit=write_stats.source_read_unit,
        max_materialized_cells=write_stats.max_materialized_cells,
        max_materialized_bytes=write_stats.max_materialized_bytes,
        materialized_plane_cells=dict(write_stats.materialized_plane_cells),
        materialized_plane_bytes=dict(write_stats.materialized_plane_bytes),
        materialized_plane_dtypes=dict(write_stats.materialized_plane_dtypes),
    )


def build_indexed_subset(
    store_path: str | Path,
    subset_name: str,
    variant_list_path: str | Path,
    *,
    reference_assembly: str,
    overwrite: bool = False,
    band_cells: int = DEFAULT_BAND_CELLS,
    overflow_only: str = OverflowOnlyPolicy.REFUSE.value,
    n_workers: int,
) -> IndexedSubsetBuild:
    """Build, validate and atomically publish one Indexed Variant Subset.

    `store_path` is a Dense release or a Hybrid release. For a Hybrid release
    the target is its self-contained Dense Component, so the index is stored at
    `<root>/dense/data.zarr/indexed_subsets/<name>` and covers only that
    component's on-panel variants; a requested key that exists only on the
    shared/overflow axis is refused (issue #271).

    ``overflow_only`` decides that last case: ``refuse`` (the default) fails the
    build and names the keys; ``skip`` leaves them out and records their count
    and a sample beside the absent count (issue #324).  A Dense release has no
    overflow axis, so the option is accepted there and changes nothing.

    The input contract (canonical ALIDs through 0.3, normalized REF:ALT
    CPRAs from 0.4, an explicit matching Reference Assembly, a nonempty match)
    is enforced before any group is created; the
    build then stages a unique sibling, validates it against the primary planes,
    and publishes it under the namespace's advisory lock (ADR 0043). The planes and side
    tables are written across ``n_workers`` forked workers, each pool capped by memory
    (`write_indexed_subset_group`).
    """
    policy = _overflow_only_policy(overflow_only)
    plan = _prepare_subset(
        store_path,
        subset_name,
        variant_list_path,
        reference_assembly,
        band_cells,
        policy,
    )
    return _publish_subset(plan, overwrite=overwrite, band_cells=band_cells,
                           n_workers=n_workers)


def _overflow_only_policy(value: str | OverflowOnlyPolicy) -> OverflowOnlyPolicy:
    """The requested policy, or a failure naming every accepted value."""
    try:
        return OverflowOnlyPolicy(value)
    except ValueError as exc:
        accepted = ", ".join(policy.value for policy in OverflowOnlyPolicy)
        raise IndexedSubsetError(
            f"overflow_only must be one of {accepted}; got {value!r}"
        ) from exc


def _validate_staged(plan: _SubsetPlan, work: Path, n_workers: int) -> _SamplePlan | None:
    """Validate the freshly written group before it may be published.

    The publication gate is **sampled**: the structural invariants are checked
    exhaustively and a bounded deterministic sample of decoded cells is
    compared.  The returned plan names that sample so the build result records
    it.  Standalone ``validate`` stays exhaustive (#270).
    """
    staged = store_arrays.open_group(work)
    errors: list[str] = []
    context = _SubsetValidation(
        plan.store_path,
        plan.root,
        plan.manifest,
        plan.n_variants,
        plan.n_analyses,
        plan.fmt,
        walk=_TableWalk(plan.store_path, n_workers),
    )
    sample = _validate_one_indexed_subset(
        context, plan.name, staged, errors, exhaustive=False
    )
    if errors:
        raise IndexedSubsetValidationError(
            f"staged Indexed Variant Subset {plan.name!r} failed validation and was not "
            "published: " + "; ".join(errors)
        )
    return sample


def remove_indexed_subset(store_path: str | Path, subset_name: str) -> bool:
    """Delete one published subset group, returning whether it existed.

    `store_path` may be a Dense release or a Hybrid root; a Hybrid root resolves
    to its nested Dense Component (issue #271).  Removing a derived index changes
    no authoritative data; a release with none
    is valid (ADR 0061).  The removal takes the namespace's publication lock
    and first renames the group aside, so it can never interleave with a commit
    of the same name and a reader never sees a half-deleted group: the published
    name disappears atomically and the bytes are then reclaimed.  The rename
    bypasses zarr's own delete guard, so a group under consolidated metadata is
    refused before it -- the record would keep listing the removed group and
    the next open would read it.
    """
    name = parse_indexed_subset_name(subset_name)
    store_path = Path(store_path)
    # A Hybrid root keeps its subsets under the nested Dense Component; resolve
    # once here so removal names the release root and not `<root>/dense` (#271).
    namespace_dir = indexed_subset_namespace_path(store_path)
    if not namespace_dir.is_dir():
        return False
    dest = namespace_dir / name
    with destination_lock(dest):
        if not dest.is_dir():
            return False
        # A raw rename bypasses zarr's own delete guard, so it repeats the
        # consolidated-metadata refusal here: a record would keep listing the
        # removed group and the next open would read it (#264 review).
        store_arrays.refuse_under_consolidated_metadata(
            dest, f"deleting indexed subset {name!r} in", wiped=True
        )
        doomed = namespace_dir / f".{name}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        os.replace(dest, doomed)
    shutil.rmtree(doomed, ignore_errors=True)
    return True


# ── Read seam ───────────────────────────────────────────────────────────────


def subset_identity_mismatches(store_path: str | Path) -> list[str]:
    """Every way a published subset of `store_path` is stale for the release it sits in:
    its recorded identity or its encoding (`stale_subset_findings`, which the reader and
    `subsets.indexed` refuse by), or an encoding block that cannot be read.

    `store_path` is a Dense release, or a Hybrid's Dense Component, which holds its own
    subsets."""
    path = Path(store_path)
    manifest = StoreManifest.load(path)
    found: list[str] = []
    for name in list_indexed_subsets(path):
        attrs = dict(release_arrays(path)[INDEXED_SUBSETS_GROUP][name].attrs)
        encoding = _parse_subset_encoding(name, attrs, found)
        if encoding is None:
            found.extend(_source_identity_mismatches(name, attrs, manifest))
        else:
            found.extend(stale_subset_findings(name, attrs, encoding, manifest))
    return found


def restamp_indexed_subsets(
    store_path: str | Path, *, release_id: str, format_version: str
) -> tuple[str, ...]:
    """Record a derived release's identity in each subset it carries unchanged; return
    their names.

    A subset is a non-authoritative derived artifact that records the release it was
    built from, so a reader can refuse one built from another (ADR 0061). A derived
    release that changes neither the Store Variant Indices nor a stored code -- the
    0.3.0 rewrite (#467-#472) -- holds the same subset of the same cells, so the subset
    is renamed to it, not rebuilt: its `source_release_id` and `source_format_version`
    become the new release's. So is one whose SEs `rescale-effects` rescaled with the
    primary planes' (ADR 0122). Everything else it records is kept. Nothing proves here
    that the cells are unchanged; the caller's proof and `subsets.indexed`, which
    compares every decoded cell with the primary planes, do.
    """
    path = Path(store_path)
    names = list_indexed_subsets(path)
    for name in names:
        # Opened to add to it, in the Zarr format the release's version is stored in;
        # one under a consolidated-metadata record is refused, as every write is.
        group = store_arrays.open_group_for_write(
            indexed_subset_namespace_path(path) / name,
            "a",
            zarr_format=zarr_format_for_version(format_version),
        )
        group.attrs.update(
            {ATTR_SOURCE_RELEASE_ID: release_id, ATTR_SOURCE_FORMAT_VERSION: format_version}
        )
    return names


# ── Validation seam ─────────────────────────────────────────────────────────


def _check_array_layouts(
    name: str, group: Any, zarr_format: int, errors: list[str]
) -> None:
    """Append every off-format inner chunk or shard of one subset."""
    for finding in _array_layout_findings(group, zarr_format):
        errors.append(f"indexed subset {name!r} {finding}")


@dataclass(frozen=True)
class _SubsetValidation:
    """The release-level facts every per-subset validation rule needs."""

    store_path: Path
    root: Any
    manifest: StoreManifest
    n_variants: int
    n_analyses: int
    zarr_format: int
    #: Where a build's gate walks the release's side tables across its workers; None for
    #: standalone validation, which walks them in the process it runs in.
    walk: _TableWalk | None = None

    @property
    def namespace_dir(self) -> Path:
        return self.store_path / "data.zarr" / INDEXED_SUBSETS_GROUP


def validate_indexed_subsets(
    store_path: str | Path,
    root: Any,
    manifest: StoreManifest,
    n_variants: int,
    n_analyses: int,
    errors: list[str],
    *,
    exhaustive: bool = True,
    rides: Mapping[str, SubsetRide] | None = None,
) -> None:
    """Validate the optional `data.zarr/indexed_subsets` namespace, if present.

    A release with no `indexed_subsets` namespace remains valid and unchanged.
    When the namespace is present every entry must be a published
    subset: a staging/replacement directory, an unknown name, a file or a group
    whose decoded values disagree with the primary planes all fail rather than
    being ignored.

    ``exhaustive`` is the default and is what standalone `validate` uses: every
    indexed cell is decoded and compared.  The build's publication gate calls
    this family of rules with ``exhaustive=False``, which keeps every structural
    invariant exhaustive and compares a bounded deterministic decoded sample
    (#270).

    `rides` holds each subset's share of the association scan's pass, by name: what
    it read of the primary for that subset, so the comparison reads only the index
    (issue #314). A subset without one reads the primary for itself.
    """
    context = _SubsetValidation(
        Path(store_path),
        root,
        manifest,
        n_variants,
        n_analyses,
        zarr_format_for_version(
            manifest.format_version, source=f"release at {store_path}"
        ),
    )
    if INDEXED_SUBSETS_GROUP not in root:
        _report_absent_namespace(context.namespace_dir, errors)
        return
    namespace = root[INDEXED_SUBSETS_GROUP]
    if not isinstance(namespace, zarr.Group):
        errors.append(f"data.zarr/{INDEXED_SUBSETS_GROUP} is not a group")
        return
    # Each entry is judged on its own findings: a defect in one subset says
    # nothing about another, so it must not stop that one's value comparison.
    for entry in _namespace_entries(context.namespace_dir):
        found: list[str] = []
        # The rule's cost is dominated by the value comparison, which is minutes of
        # decoding on a genome-wide release; the entry's phase says which subset that
        # was (issue #308).
        with log_phase(log, f"Indexed Variant Subset {entry!r}"):
            _validate_namespace_entry(
                context, namespace, entry, found, exhaustive=exhaustive,
                ride=None if rides is None else rides.get(entry),
            )
        errors.extend(found)


def _report_absent_namespace(namespace_dir: Path, errors: list[str]) -> None:
    """A directory with no Zarr group behind it is a malformed namespace."""
    if namespace_dir.exists():
        errors.append(
            f"{namespace_dir} exists but is not a Zarr group; the indexed-subset "
            "namespace is malformed"
        )


def _namespace_entries(namespace_dir: Path) -> list[str]:
    """Every entry in the namespace directory, excluding Zarr's own metadata."""
    if not namespace_dir.is_dir():
        return []
    return sorted(
        entry.name for entry in namespace_dir.iterdir() if entry.name not in _ZARR_METADATA_NAMES
    )


def _validate_namespace_entry(
    context: _SubsetValidation,
    namespace: Any,
    entry: str,
    errors: list[str],
    *,
    exhaustive: bool = True,
    ride: SubsetRide | None = None,
) -> None:
    """Judge one namespace entry and validate it when it is a published group."""
    if _is_staging_name(entry):
        errors.append(
            f"temporary indexed-subset entry {entry!r} is not a published index; a "
            "staging or replacement directory left by an interrupted build must be removed"
        )
        return
    if not is_valid_indexed_subset_name(entry):
        errors.append(
            f"unexpected entry {entry!r} in the indexed-subset namespace; a subset name "
            "must start with a letter or digit and contain only letters, digits, '.', '_' "
            "and '-'"
        )
        return
    member = _namespace_member(namespace, entry, errors)
    if member is None:
        return
    if not isinstance(member, zarr.Group):
        errors.append(f"indexed-subset entry {entry!r} is not a group")
        return
    _validate_one_indexed_subset(
        context, entry, member, errors, exhaustive=exhaustive, ride=ride
    )


def _namespace_member(namespace: Any, entry: str, errors: list[str]) -> Any:
    """Open one namespace member, or report that it is not a Zarr group."""
    try:
        return namespace[entry]
    except Exception:
        errors.append(
            f"indexed-subset entry {entry!r} is not a Zarr group; the namespace holds "
            "only published subset groups"
        )
        return None


def _array_keys(group: Any) -> list[str]:
    """The array members of a subset group."""
    return [key for key in group.keys() if isinstance(group[key], zarr.Array)]


def _subset_preconditions_ok(
    name: str, group: Any, attrs: dict[str, Any], errors: list[str]
) -> bool:
    """The group is non-empty and records the attributes every rule reads."""
    if not _array_keys(group):
        errors.append(
            f"indexed subset {name!r} is an explicit empty group with no arrays; a "
            "published subset must carry at least its variant_index and statistic planes"
        )
        return False
    missing = _missing_required_attrs(attrs)
    if missing:
        errors.append(
            f"indexed subset {name!r} is missing attributes: {', '.join(missing)}"
        )
        return False
    return True


def _validate_one_indexed_subset(
    context: _SubsetValidation,
    name: str,
    group: Any,
    errors: list[str],
    *,
    exhaustive: bool,
    ride: SubsetRide | None = None,
) -> _SamplePlan | None:
    """Every rule one published Indexed Variant Subset must satisfy.

    The structural invariants are always exhaustive.  Decoded Z/SE/EAF and
    Association Status are compared for every cell when ``exhaustive`` is set
    (standalone `validate`) and over a bounded deterministic sample otherwise
    (the build's publication gate).  The sample plan is returned in the sampled
    case so the build result can record it (#270).
    """
    attrs = dict(group.attrs)
    prepared = _validate_subset_structure(context, name, group, attrs, errors)
    if prepared is None:
        return None
    declared, subset = prepared
    ride = _fitting_ride(context, name, group, declared, subset, ride)
    # Cheap, high-value invariants that stay exhaustive even on the sampled
    # build path: the side tables are small, so their remapping and the
    # per-variant baselines are compared in full rather than sampled.  The EAF
    # exception cells that check keeps are what the value comparison decodes the
    # primary plane with, so the table is read once here and not again per band
    # (issue #387).
    eaf_cells = _check_side_tables_against_primary(
        name, group, context.root, declared, subset, context.n_analyses, errors, ride,
        walk=context.walk,
    )
    _eaf_reference_error(
        name, group, context.root, subset, declared, errors,
        primary=None if ride is None else ride.reference,
    )
    if errors:
        return None
    if exhaustive:
        _compare_indexed_values(
            name, context.root, group, declared, subset, context.n_analyses, errors,
            eaf_cells=eaf_cells, ride=ride,
        )
        return None
    sample = _validation_sample(
        attrs,
        context.n_analyses,
        len(subset),
        _physical_write_unit(group["z"]),
        int(group["z"].chunks[1]),
    )
    _compare_indexed_sample(
        name, context.root, group, declared, subset, sample, errors, eaf_cells=eaf_cells
    )
    return sample


def _fitting_ride(
    context: _SubsetValidation, name: str, group: Any, declared: StoreEncoding,
    subset: np.ndarray, ride: SubsetRide | None,
) -> SubsetRide | None:
    """Only use digests of this subset; say when identity forces a fresh read."""
    if ride is not None and not ride.fits(
        group, context.root, declared, subset, context.n_analyses
    ):
        log.warning(
            "indexed subset %r: the pass digested a different subset; "
            "comparing all units cell by cell against the primary planes",
            name,
        )
        return None
    return ride


def _validate_subset_structure(
    context: _SubsetValidation,
    name: str,
    group: Any,
    attrs: dict[str, Any],
    errors: list[str],
) -> tuple[StoreEncoding, np.ndarray] | None:
    """The exhaustive structural rules, and the resolved Variant Index.

    Returns the declared encoding and the sorted Variant Index, or None when a
    finding already rules the group out.
    """
    if not _subset_preconditions_ok(name, group, attrs, errors):
        return None
    declared = _read_declared_encoding(name, attrs, context.manifest, errors)
    if declared is None:
        return None
    mask = _release_mask(context.manifest)
    _check_identity_attrs(name, attrs, context.manifest, context.n_analyses, errors)
    if errors:
        return None
    if not _check_subset_arrays(name, group, declared, mask, errors):
        return None
    n_subset = _check_variant_index(name, group, attrs, context.n_variants, errors)
    if n_subset is None:
        return None
    if not _check_plane_shapes(
        name, group, declared, context.n_analyses, n_subset, mask, errors
    ):
        return None
    _check_array_layouts(name, group, context.zarr_format, errors)
    _validate_subset_side_tables(name, group, declared, n_subset, context.n_analyses, errors)
    if errors:
        return None
    subset = np.asarray(group["variant_index"][:], dtype=np.int64)
    return declared, subset


def _read_declared_encoding(
    name: str, attrs: dict[str, Any], manifest: StoreManifest, errors: list[str]
) -> StoreEncoding | None:
    """The schema, profile and encoding a group declares, or None with findings."""
    if int(attrs[ATTR_SCHEMA]) != INDEXED_SUBSET_SCHEMA_VERSION:
        errors.append(
            f"indexed subset {name!r} declares schema {attrs[ATTR_SCHEMA]!r}, not "
            f"{INDEXED_SUBSET_SCHEMA_VERSION}"
        )
        return None
    if str(attrs[ATTR_PROFILE]) != FULL_STATISTIC_PROFILE:
        errors.append(
            f"indexed subset {name!r} declares statistic_profile "
            f"{attrs[ATTR_PROFILE]!r}, not {FULL_STATISTIC_PROFILE!r}"
        )
    declared = _parse_subset_encoding(name, attrs, errors)
    if declared is None:
        return None
    mismatch = encoding_mismatch(name, declared, manifest)
    if mismatch is not None:
        errors.append(mismatch)
        return None
    return declared


def _check_identity_attrs(
    name: str,
    attrs: dict[str, Any],
    manifest: StoreManifest,
    n_analyses: int,
    errors: list[str],
) -> None:
    """The recorded name, source identity, Analysis count and counts add up."""
    if str(attrs[ATTR_NAME]) != name:
        errors.append(f"indexed subset {name!r} records its name as {attrs[ATTR_NAME]!r}")
    errors.extend(_source_identity_mismatches(name, attrs, manifest))
    if int(attrs[ATTR_N_ANALYSES]) != n_analyses:
        errors.append(
            f"indexed subset {name!r} declares {attrs[ATTR_N_ANALYSES]} Analyses but "
            f"analyses.tsv has {n_analyses}"
        )
    requested = int(attrs[ATTR_REQUESTED_COUNT])
    resolved = int(attrs[ATTR_RESOLVED_COUNT])
    absent = int(attrs[ATTR_ABSENT_COUNT])
    overflow_only, _sample, findings = _overflow_only_record(name, attrs)
    errors.extend(findings)
    if requested != resolved + absent + overflow_only:
        errors.append(
            f"indexed subset {name!r} records requested={requested}, resolved={resolved}, "
            f"absent={absent}, overflow_only={overflow_only}, which do not add up"
        )


def _non_array_keys(group: Any, keys: list[str]) -> list[str]:
    """Members that are groups, not arrays -- never a valid index array."""
    return sorted(key for key in keys if not isinstance(group[key], zarr.Array))


def _unknown_array_keys(group: Any, keys: list[str], expected: frozenset[str]) -> list[str]:
    """Array members this format does not define."""
    return sorted(
        key for key in keys if isinstance(group[key], zarr.Array) and key not in expected
    )


def _check_subset_arrays(
    name: str, group: Any, encoding: StoreEncoding, mask: str | None, errors: list[str]
) -> bool:
    """The group's array members are exactly the ones its encoding defines."""
    expected = _expected_arrays(encoding, mask=mask)
    keys = list(group.keys())
    problems = [
        ("groups", "unexpected", _non_array_keys(group, keys)),
        ("arrays", "unexpected", _unknown_array_keys(group, keys, expected)),
        ("arrays", "missing", sorted(key for key in expected if key not in group)),
    ]
    for noun, kind, found in problems:
        if found:
            what = "carries unexpected" if kind == "unexpected" else "is missing required"
            errors.append(f"indexed subset {name!r} {what} {noun}: {', '.join(found)}")
    return not any(found for _, _, found in problems)


def _check_variant_index_attrs(
    name: str, attrs: dict[str, Any], n_subset: int, errors: list[str]
) -> None:
    """The recorded subset-variant count and axis order match the array."""
    if int(attrs[ATTR_N_SUBSET_VARIANTS]) != n_subset:
        errors.append(
            f"indexed subset {name!r} declares {attrs[ATTR_N_SUBSET_VARIANTS]} subset "
            f"variants but its variant_index holds {n_subset}"
        )
    if str(attrs[ATTR_ORDER]) != _SUBSET_ORDER:
        errors.append(
            f"indexed subset {name!r} declares order {attrs[ATTR_ORDER]!r}, not "
            f"{_SUBSET_ORDER!r}"
        )


def _check_variant_index_values(
    name: str, variant_index: np.ndarray, n_variants: int, errors: list[str]
) -> None:
    """The Variant Indices are sorted ascending, unique and in bounds."""
    if len(variant_index) and np.any(variant_index[1:] <= variant_index[:-1]):
        errors.append(
            f"indexed subset {name!r} variant_index is not sorted ascending and unique"
        )
    if len(variant_index) and (
        int(variant_index.min()) < 0 or int(variant_index.max()) >= n_variants
    ):
        errors.append(
            f"indexed subset {name!r} variant_index is out of bounds [0, {n_variants})"
        )


def _check_variant_index(
    name: str, group: Any, attrs: dict[str, Any], n_variants: int, errors: list[str]
) -> int | None:
    """The subset's Variant Indices are int32, sorted, unique and in bounds."""
    dtype = str(group["variant_index"].dtype)
    if dtype != "int32":
        errors.append(
            f"indexed subset {name!r} variant_index has dtype {dtype}, not int32"
        )
        return None
    variant_index = np.asarray(group["variant_index"][:], dtype=np.int64)
    n_subset = len(variant_index)
    if n_subset == 0:
        errors.append(
            f"indexed subset {name!r} contains no variants; an Indexed Variant Subset "
            "must cover at least one Store variant"
        )
        return None
    _check_variant_index_attrs(name, attrs, n_subset, errors)
    _check_variant_index_values(name, variant_index, n_variants, errors)
    return None if errors else n_subset


def _check_plane_shapes(
    name: str,
    group: Any,
    encoding: StoreEncoding,
    n_analyses: int,
    n_subset: int,
    mask: str | None,
    errors: list[str],
) -> bool:
    """Each plane spans ``(n_analyses, n_subset)`` in its declared dtype."""
    expected_shape = (n_analyses, n_subset)
    encodings: dict[str, Any] = {
        "z": encoding.z,
        "se": encoding.se,
        "eaf": encoding.eaf,
    }
    for plane, declared in encodings.items():
        _check_one_plane_shape(name, group, plane, declared, expected_shape, errors)
    if mask is not None:
        _check_imputed_shape(name, group, mask, expected_shape, errors)
    return not errors


def _check_one_plane_shape(
    name: str,
    group: Any,
    plane: str,
    declared: Any,
    expected_shape: tuple[int, int],
    errors: list[str],
) -> None:
    """One statistic plane's shape and dtype, when the index carries it."""
    if plane not in group:
        return
    for finding in _plane_shape_findings(group, plane, declared, expected_shape):
        errors.append(f"indexed subset {name!r} {finding}")


def _check_imputed_shape(
    name: str, group: Any, mask: str, expected_shape: tuple[int, int], errors: list[str]
) -> None:
    """The Reference-Completed index's status mask (`imputed`, or 0.4.0's `r2_pred`) has the
    plane shape and dtype."""
    actual = tuple(int(size) for size in group[mask].shape)
    if actual != expected_shape:
        errors.append(
            f"indexed subset {name!r} {mask} shape {actual} does not match {expected_shape}"
        )
    if mask == R2_PRED:
        # The score plane's stored type and fill are the plane's own contract (spec §15.1).
        problem = score_plane_problem(group[mask])
        if problem is not None:
            errors.append(f"indexed subset {name!r} {mask} {problem}")
    elif str(group[mask].dtype) != "uint8":
        errors.append(
            f"indexed subset {name!r} {mask} has dtype {group[mask].dtype}, not uint8"
        )


def _validate_subset_side_tables(
    name: str,
    group: Any,
    encoding: StoreEncoding,
    n_subset: int,
    n_analyses: int,
    errors: list[str],
) -> None:
    n_cells = n_analyses * n_subset
    if encoding.z.is_fixed_point:
        _check_table(name, "z overflow", ZOverflowTable.read(group), n_cells, errors)
    if encoding.se.is_residual:
        coefficients = np.asarray(group[SE_COEFFICIENTS][:], dtype=np.float32)
        if coefficients.shape != (n_analyses, 2):
            errors.append(
                f"indexed subset {name!r} se_coefficients shape {coefficients.shape} is "
                f"not {(n_analyses, 2)}"
            )
        _check_table(name, "se exception", SeExceptionTable.read(group), n_cells, errors)
    if encoding.eaf.is_residual:
        baseline = np.asarray(group[EAF_BASELINE][:], dtype=np.float32)
        if len(baseline) != n_subset:
            errors.append(
                f"indexed subset {name!r} eaf_baseline has {len(baseline)} entries but "
                f"the subset has {n_subset} variants"
            )
        _check_table(name, "eaf exception", EafExceptionTable.read(group), n_cells, errors)
    if encoding.eaf.reference:
        reference = np.asarray(group[EAF_REFERENCE][:], dtype=np.float32)
        if len(reference) != n_subset:
            errors.append(
                f"indexed subset {name!r} eaf_reference has {len(reference)} entries but "
                f"the subset has {n_subset} variants"
            )


def _check_table(name: str, what: str, table: Any, n_cells: int, errors: list[str]) -> None:
    if len(table.index) != len(table.value):
        errors.append(
            f"indexed subset {name!r} {what} table has {len(table.index)} positions but "
            f"{len(table.value)} values"
        )
        return
    if len(table.index) and (table.index.min() < 0 or table.index.max() >= n_cells):
        errors.append(
            f"indexed subset {name!r} {what} table positions are outside [0, {n_cells})"
        )
    if len(table.index) > 1 and np.any(table.index[1:] <= table.index[:-1]):
        errors.append(f"indexed subset {name!r} {what} table is not sorted and unique")


def _check_side_tables_against_primary(
    name: str,
    group: Any,
    root: Any,
    encoding: StoreEncoding,
    subset: np.ndarray,
    n_analyses: int,
    errors: list[str],
    ride: SubsetRide | None = None,
    *,
    walk: _TableWalk | None = None,
) -> EafExceptionTable | None:
    """The index's small side tables are exactly the primary's, remapped.

    Exhaustive even on the sampled build path: the tables are O(exception
    count) or O(n_subset), not O(n_analyses * n_subset), and a wrong remap
    would move a decoded cell plausibly and wrongly (#270).  The full decoded
    matrix comparison is what sampling replaces; this is not.

    Returns the subset's EAF exception cells keyed by the *primary's* flat
    positions, or None when the plan codes no exceptions.  That read is what the
    value comparison needs too, so it is handed them instead of making its own
    (issue #387).  `ride` holds the primary's baseline and exception cells at the
    subset's variants from the association scan's pass, which read both already
    (issue #314).
    """
    eaf_cells = None
    if encoding.z.is_fixed_point:
        _check_remapped_table(
            name, "z overflow", group, root,
            Z_OVERFLOW_INDEX, Z_OVERFLOW_VALUE, subset, n_analyses, errors,
        )
    if encoding.se.is_residual:
        expected_coefficients = np.asarray(root[SE_COEFFICIENTS][:], dtype=np.float32)
        actual_coefficients = np.asarray(group[SE_COEFFICIENTS][:], dtype=np.float32)
        if not np.array_equal(actual_coefficients, expected_coefficients):
            errors.append(
                f"indexed subset {name!r} se_coefficients disagree with the primary release"
            )
        _check_remapped_table(
            name, "se exception", group, root,
            _SE_EXCEPTION_INDEX, _SE_EXCEPTION_VALUE, subset, n_analyses, errors,
        )
    if encoding.eaf.is_residual:
        eaf_cells = _check_eaf_side_tables(
            name, group, root, subset, n_analyses, errors, ride, walk=walk)
    return eaf_cells


def _check_eaf_side_tables(
    name: str, group: Any, root: Any, subset: np.ndarray, n_analyses: int,
    errors: list[str], ride: SubsetRide | None, *, walk: _TableWalk | None = None,
) -> EafExceptionTable | None:
    """A residual EAF plane's baseline and exception table are the primary's, remapped."""
    expected_baseline = None if ride is None else ride.baseline
    if expected_baseline is None:
        expected_baseline = np.asarray(root[EAF_BASELINE].oindex[subset], dtype=np.float32)
    actual_baseline = np.asarray(group[EAF_BASELINE][:], dtype=np.float32)
    if not np.array_equal(actual_baseline, expected_baseline, equal_nan=True):
        errors.append(
            f"indexed subset {name!r} eaf_baseline disagrees with the primary release"
        )
    return _check_eaf_exceptions(
        name, group, root, subset, n_analyses, errors,
        cells=None if ride is None else ride.cells(), walk=walk,
    )


def _check_eaf_exceptions(
    name: str,
    group: Any,
    root: Any,
    subset: np.ndarray,
    n_analyses: int,
    errors: list[str],
    *,
    cells: tuple[np.ndarray, np.ndarray] | None = None,
    walk: _TableWalk | None = None,
) -> EafExceptionTable | None:
    """The index's EAF exception table is the primary's, remapped, in one bounded pass.

    Returns the cells themselves, keyed by the *primary's* flat positions, which
    is what the value comparison decodes the primary plane with: the cells the
    subset holds are the only ones it can reach, so it never looks the table up
    again (issue #387). None when the tables disagree, so no value is compared
    against a table the index does not reproduce.

    Each failure ends with the subset's one finding and nothing returned: an
    entry judged with no comparison at all says more than the tables' contents
    do.

    `cells` are those same cells as the association scan's one read of the table
    kept them, page by page (issue #314); without them the table is walked here.
    """
    if array_length(root[EAF_EXCEPTION_INDEX]) != array_length(
        root[EAF_EXCEPTION_VALUE]
    ):
        # Positions and values that are not parallel are not a table an index can
        # be the remapping of. Comparing the two lengths once says so; a window
        # with no hit in it never looks at the values at all.
        errors.append(_remapped_table_message(name, "eaf exception"))
        return None
    primary_index, primary_value = (
        _subset_eaf_cells(root, subset, n_analyses, walk) if cells is None else cells
    )
    expected_index, expected_value = _remap_side_table(
        primary_index, primary_value, subset, n_analyses
    )
    error = _remapped_table_error(
        name, "eaf exception", group, EAF_EXCEPTION_INDEX, EAF_EXCEPTION_VALUE,
        expected_index, expected_value,
    )
    if error is not None:
        errors.append(error)
        return None
    try:
        return EafExceptionTable(index=primary_index, value=primary_value)
    except ValueError:
        # A primary table that is not sorted and unique is not one an index can be
        # the remapping of, and a table that cannot be built must not abort the
        # entries still to be judged.
        errors.append(_remapped_table_message(name, "eaf exception"))
        return None


def _subset_eaf_cells(
    root: Any, subset: np.ndarray, n_analyses: int, walk: _TableWalk | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The primary's EAF exception cells at the subset's variants, in one bounded pass.

    The table is walked one `EXCEPTION_TABLE_WINDOW` at a time rather than read
    whole.  It is a single Zarr v3 shard of hundreds of millions of entries, so
    `[:]` is 12.7 GiB of `int64` on OGS-00011 and its remapping held several
    copies of that at once; the shard's inner chunks are 200,000 entries and
    Zarr reads them as byte ranges, so the same bytes stream through in windows
    of about 96 MB and what is kept is the subset's own cells. A build's publication gate
    walks them across its workers (``walk``, `_SideWindows`): one process walked
    OGS-00011's 2.02 G entries in 425 s (#599 post).
    """
    entries = array_length(root[EAF_EXCEPTION_INDEX])
    names = (EAF_EXCEPTION_INDEX, EAF_EXCEPTION_VALUE)
    if walk is not None and walk.n_workers > 1:
        work = _SideWindows(str(walk.release), names, subset, n_analyses, rekeyed=False)
        return _joined(_side_windows(work, entries, walk.n_workers))
    return _joined([
        _primary_window(root, names, start, min(start + EXCEPTION_TABLE_WINDOW, entries),
                        subset, n_analyses)
        for start in range(0, entries, EXCEPTION_TABLE_WINDOW)
    ])


def _primary_window(
    root: Any, names: tuple[str, str], start: int, stop: int, subset: np.ndarray,
    n_analyses: int,
) -> tuple[np.ndarray, np.ndarray]:
    """A window of a primary side table's entries at the subset's variants, keyed as the
    primary keys them; its values are read only where it holds one."""
    window_index = np.asarray(root[names[0]][start:stop], dtype=np.int64)
    slots = _subset_slots(window_index, subset, n_analyses)
    hit = _subset_side_table_hits(window_index, slots, subset, n_analyses)
    if not np.any(hit):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    return window_index[hit], np.asarray(root[names[1]][start:stop], dtype=np.float32)[hit]



def _check_remapped_table(
    name: str,
    what: str,
    group: Any,
    root: Any,
    index_name: str,
    value_name: str,
    subset: np.ndarray,
    n_analyses: int,
    errors: list[str],
) -> None:
    """One exception/overflow table must equal the primary's remapped table."""
    expected_index, expected_value = _remap_side_table(
        _read_side(root, index_name), _read_side(root, value_name), subset, n_analyses
    )
    error = _remapped_table_error(
        name, what, group, index_name, value_name, expected_index, expected_value
    )
    if error is not None:
        errors.append(error)


def _remapped_table_error(
    name: str,
    what: str,
    group: Any,
    index_name: str,
    value_name: str,
    expected_index: np.ndarray,
    expected_value: np.ndarray,
) -> str | None:
    """The finding for a table that is not the primary's remapping, or None."""
    if np.array_equal(_read_side(group, index_name), expected_index) and np.array_equal(
        _read_side(group, value_name), expected_value, equal_nan=True
    ):
        return None
    return _remapped_table_message(name, what)


def _remapped_table_message(name: str, what: str) -> str:
    """What a table that is not the primary's remapping is reported as."""
    return (
        f"indexed subset {name!r} {what} table is not the primary release's remapped "
        "table; the index is stale or corrupt"
    )


@dataclass
class _DecodeContext:
    """The primary and indexed decoders one validation pass reuses."""

    codec: StoreDecoder
    z_plane: DenseZPlane
    se_plane: DenseSePlane
    eaf_plane: DenseEafPlane
    coefficients: np.ndarray
    baseline: np.ndarray | None
    primary_imputed: Any | None
    #: Whether the release stores `r2_pred` score codes (0.4.0), not `imputed` flags.
    scored: bool = False


def _open_decode_context(
    name: str,
    group: Any,
    root: Any,
    encoding: StoreEncoding,
    errors: list[str],
    *,
    eaf_cells: EafExceptionTable | None = None,
) -> _DecodeContext | None:
    """Open every decoder, or report that the index cannot be decoded at all.

    `eaf_cells` is the primary's EAF exception cells for this subset, already
    read by `_check_side_tables_against_primary`; the plane consults it instead
    of a view that would read the whole table again for every band (#387).
    """
    try:
        codec = _codec(group, encoding)
        z_plane = DenseZPlane.open(root, encoding)
        se_plane = DenseSePlane.open(root, encoding)
        # Opened even when the index carries no `eaf` array: a release whose
        # source reported no frequency still has imputed cells with the panel's
        # (issue #113), and those are exactly the values a naive skip would drop.
        eaf_plane = DenseEafPlane.open(root, encoding, exceptions=eaf_cells)
    except Exception as exc:
        errors.append(f"indexed subset {name!r} cannot be decoded: {exc}")
        return None
    coefficients = (
        np.asarray(group[SE_COEFFICIENTS][:], dtype=np.float32)
        if encoding.se.is_residual
        else np.empty((0, 2), dtype=np.float32)
    )
    baseline = (
        np.asarray(group[EAF_BASELINE][:], dtype=np.float32)
        if encoding.eaf.is_residual
        else None
    )
    primary_imputed = _mask_array(root)
    return _DecodeContext(
        codec, z_plane, se_plane, eaf_plane, coefficients, baseline, primary_imputed,
        scored=store_arrays.mask_plane(root) == R2_PRED,
    )


def _validation_sample(
    attrs: Mapping[str, Any],
    n_analyses: int,
    n_subset: int,
    write_unit: int,
    inner_chunk: int,
) -> _SamplePlan:
    """A deterministic, bounded, stratified sample of index cells to decode.

    The sample covers the four corners; the slot before, at and last-of each
    anchored **physical write-unit** boundary (a v2 chunk or a v3 shard) and,
    separately, a smaller spread of **inner-chunk** boundaries; a spread of
    Analyses including the first and last; and input-checksum-seeded cells.  The
    two boundary sets are kept separate so a v3 index whose whole subset is one
    shard still samples its inner geometry.  It is deliberately bounded and
    independent of the matrix, so it catches the systemic, ordering and
    output-geometry corruption a sample can catch and may miss an isolated cell;
    the exhaustive standalone `validate` audit is what rules that out (#270).
    """
    seed = int.from_bytes(
        hashlib.sha256(str(attrs[ATTR_INPUT_SHA256]).encode("utf-8")).digest()[:8],
        "big",
    )
    rng = np.random.default_rng(seed)
    analysis_axis = _sample_analysis_axis(n_analyses)
    shard_starts = _sample_anchor_starts(n_subset, write_unit, SAMPLE_SHARD_ANCHORS)
    # The inner spread stays inside one physical write unit, so at least some of
    # its boundaries are distinct from the write-unit boundaries (a v3 shard is
    # many inner chunks).
    inner_span = min(int(n_subset), max(1, int(write_unit)))
    inner_starts = _sample_anchor_starts(inner_span, inner_chunk, SAMPLE_INNER_ANCHORS)
    cells = _sample_cell_list(
        n_analyses,
        n_subset,
        analysis_axis,
        shard_starts,
        int(write_unit),
        inner_starts,
        int(inner_chunk),
        rng,
    )
    sample_analyses, sample_slots = _dedupe_cells(cells)
    strategy = _sample_strategy(analysis_axis, shard_starts, inner_starts)
    return _SamplePlan(
        analyses=sample_analyses, slots=sample_slots, seed=seed, strategy=strategy
    )


def _sample_strategy(
    analysis_axis: np.ndarray, shard_starts: np.ndarray, inner_starts: np.ndarray
) -> str:
    """The human-readable sample strategy, with correct singular/plural."""
    analysis_label = _counted(
        len(analysis_axis), "evenly spaced Analysis", "evenly spaced Analyses"
    )
    shard_label = _counted(
        len(shard_starts), "physical write-unit boundary", "physical write-unit boundaries"
    )
    inner_label = _counted(
        len(inner_starts), "inner-chunk boundary", "inner-chunk boundaries"
    )
    return (
        "corners + "
        f"{analysis_label} + "
        f"{shard_label} + "
        f"{inner_label} + "
        f"{SAMPLE_RANDOM_PER_ANALYSIS} checksum-seeded cells per Analysis + "
        f"{SAMPLE_GLOBAL_RANDOM} checksum-seeded cells across Analyses"
    )


def _counted(count: int, singular: str, plural: str) -> str:
    """`<count> <singular|plural>`, so a one-boundary sample reads correctly."""
    return f"{count} {singular if count == 1 else plural}"


def _sample_analysis_axis(n_analyses: int) -> np.ndarray:
    """A bounded spread of Analysis indices, including the first and last."""
    return np.unique(
        np.linspace(
            0,
            max(n_analyses - 1, 0),
            num=min(SAMPLE_ANALYSES, max(n_analyses, 1)),
            dtype=np.int64,
        )
    )


def _sample_anchor_starts(n_subset: int, unit: int, cap: int) -> np.ndarray:
    """Up to `cap` evenly spread multiples of `unit` below `n_subset`."""
    unit = max(1, int(unit))
    starts = np.arange(0, max(n_subset, 1), unit, dtype=np.int64)
    if len(starts) > cap:
        picks = np.unique(np.linspace(0, len(starts) - 1, num=cap, dtype=np.int64))
        starts = starts[picks]
    return starts


def _add_boundary_cells(
    add: Any, analysis: int, n_subset: int, start: int, unit: int
) -> None:
    """The slot before a boundary, the first slot on it and the unit's last slot."""
    add(analysis, int(start) - 1)
    add(analysis, int(start))
    add(analysis, min(int(start) + int(unit), n_subset) - 1)


def _sample_cell_list(
    n_analyses: int,
    n_subset: int,
    analysis_axis: np.ndarray,
    shard_starts: np.ndarray,
    shard_unit: int,
    inner_starts: np.ndarray,
    inner_unit: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """The bounded, stratified cell list before deduplication."""
    cells: list[tuple[int, int]] = []

    def add(analysis: int, slot: int) -> None:
        if 0 <= analysis < n_analyses and 0 <= slot < n_subset:
            cells.append((int(analysis), int(slot)))

    # First/last cells on both axes.
    for analysis in (0, n_analyses - 1):
        for slot in (0, n_subset - 1):
            add(analysis, slot)
    for analysis in analysis_axis:
        _add_analysis_cells(
            add,
            int(analysis),
            n_subset,
            shard_starts,
            shard_unit,
            inner_starts,
            inner_unit,
            rng,
        )
    # Seeded cells over arbitrary Analyses, independent of the axis spread.
    random_analyses = rng.integers(0, n_analyses, size=SAMPLE_GLOBAL_RANDOM)
    random_slots = rng.integers(0, n_subset, size=SAMPLE_GLOBAL_RANDOM)
    for analysis, slot in zip(random_analyses, random_slots, strict=True):
        add(int(analysis), int(slot))
    return cells


def _add_analysis_cells(
    add: Any,
    analysis: int,
    n_subset: int,
    shard_starts: np.ndarray,
    shard_unit: int,
    inner_starts: np.ndarray,
    inner_unit: int,
    rng: np.random.Generator,
) -> None:
    """The endpoints, boundary cells and seeded slots of one Analysis."""
    for slot in (0, n_subset - 1):
        add(analysis, slot)
    for start in shard_starts:
        _add_boundary_cells(add, analysis, n_subset, int(start), shard_unit)
    for start in inner_starts:
        _add_boundary_cells(add, analysis, n_subset, int(start), inner_unit)
    for slot in rng.integers(0, n_subset, size=SAMPLE_RANDOM_PER_ANALYSIS):
        add(analysis, int(slot))


def _dedupe_cells(cells: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate cells, preserving the deterministic order."""
    seen: set[tuple[int, int]] = set()
    analyses: list[int] = []
    slots: list[int] = []
    for analysis, slot in cells:
        if (analysis, slot) not in seen:
            seen.add((analysis, slot))
            analyses.append(analysis)
            slots.append(slot)
    return np.asarray(analyses, dtype=np.int64), np.asarray(slots, dtype=np.int64)


def _compare_indexed_values(
    name: str,
    root: Any,
    group: Any,
    encoding: StoreEncoding,
    subset: np.ndarray,
    n_analyses: int,
    errors: list[str],
    *,
    eaf_cells: EafExceptionTable | None = None,
    ride: SubsetRide | None = None,
) -> None:
    """Stream decoded index bands and compare every one to the primary planes.

    Standalone ``validate`` only (#270): every decoded indexed Z, SE and EAF
    must equal its authoritative primary-plane cell; the imputed mask and
    reference EAF must equal the release's own; and missingness must agree
    within the index before the values are compared.  The build's publication
    gate uses the bounded sample in `_compare_indexed_sample` instead.

    Each comparison logs a progress line with an ETA: `subsets.indexed` spent 11,030 s
    of OGS-00009's 16,974 s validation here, so its bands are what an operator wants to
    watch (issue #308).

    `ride` is this subset's share of the association scan's pass, whose digests
    stand in for the primary planes, so the planes are not read a second time; a
    unit they cannot vouch for is compared cell by cell as before (issue #314).
    """
    context = _open_decode_context(
        name, group, root, encoding, errors, eaf_cells=eaf_cells
    )
    if context is None:
        return
    bands, tiles = _comparison_units(group, len(subset), n_analyses)
    walk = _Walk(f"Indexed Variant Subset {name!r} comparison", len(bands) * len(tiles))
    with log_phase(log, walk.label):
        if ride is not None:
            log.info(
                "%s: against the association scan's digests of the primary planes", walk.label
            )
        try:
            message = _walk_units(
                name, (context, group, encoding), subset, (bands, tiles), ride, walk
            )
        finally:
            # A digest that never matches would show only as lost time: say so.
            if ride is not None:
                log.info("%s: %s", walk.label, ride.fallback_line(walk.reached, walk.total))
        if message is not None:
            errors.append(message)


class _Walk:
    """How far the comparison has walked its units, for its progress lines."""

    def __init__(self, label: str, total: int) -> None:
        self.label, self.total = label, total
        self.started = time.monotonic()
        self.reached = self.done = 0

    def compared(self) -> None:
        self.done += 1
        log_progress(
            log, self.label, self.done, self.total, self.started,
            every=progress_every(self.total),
        )


def _walk_units(
    name: str,
    decoding: tuple[_DecodeContext, Any, StoreEncoding],
    subset: np.ndarray,
    units: tuple[list[tuple[int, int]], list[tuple[int, int]]],
    ride: SubsetRide | None,
    walk: _Walk,
) -> str | None:
    """Each unit in the comparison's order: vouched for by the pass's digests, or
    compared cell by cell. The first finding ends the walk and is returned."""
    context, group, encoding = decoding
    bands, tiles = units
    for w, (start, stop) in enumerate(bands):
        for t, (a0, a1) in enumerate(tiles):
            walk.reached += 1
            unit = _Unit(start, stop, a0, a1)
            if ride is None or not ride.vouches(w, t, context, group, encoding, unit):
                message = _compare_indexed_band(
                    name, context, group, encoding, subset, start, stop, a0, a1
                )
                if message is not None:
                    return message
            walk.compared()
    return None


def _comparison_units(
    group: Any, n_subset: int, n_analyses: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The units the exhaustive comparison walks, in its order: index write bands by
    Analysis tiles.

    Read the index in its own physical write units and tile the Analysis axis so
    each compressed output chunk (v2) or shard (v3) is decoded exactly once, while
    peak memory is one band of one plane.  The Analysis tile is the budget-derived
    one rather than the primary's read unit: validation decodes to float32, so a
    source-aligned 65,536-variant band held ~1.9 GB on the 20k probe (measured) and
    was no faster.  The comparison reports the first unit that disagrees, so these
    units, in this order, are part of what it reports.
    """
    write_unit = _physical_write_unit(group["z"])
    bands = _output_write_bands(n_subset, write_unit)
    tiles = _analysis_tiles(n_analyses, write_unit, EXHAUSTIVE_VALIDATION_BAND_CELLS, 1)
    return bands, tiles


# ── One pass: the comparison rides the association scan (issue #314) ──────


@dataclass(frozen=True)
class _Unit:
    """One unit of the exhaustive comparison: index slots `[start, stop)` by
    Analyses `[a0, a1)`."""

    start: int
    stop: int
    a0: int
    a1: int


#: The planes a cell's digest covers, folded in this order: what the cell-by-cell
#: comparison compares, decoded Z, SE and EAF and the stored imputed mask.
_PLANES = ("z", "se", "eaf", "imputed")
_FMIX_ONE = np.uint64(0xFF51AFD7ED558CCD)
_FMIX_TWO = np.uint64(0xC4CEB9FE1A85EC53)
_FMIX_SHIFT = np.uint64(33)


def _fmix(x: np.ndarray) -> np.ndarray:
    """MurmurHash3's 64-bit finaliser: every bit of the input moves every bit out."""
    x = x ^ (x >> _FMIX_SHIFT)
    x = x * _FMIX_ONE
    x = x ^ (x >> _FMIX_SHIFT)
    x = x * _FMIX_TWO
    mixed: np.ndarray = x ^ (x >> _FMIX_SHIFT)
    return mixed


def _value_bits(values: np.ndarray) -> np.ndarray:
    """Each cell's value as the cell-by-cell comparison tells values apart.

    `np.array_equal(..., equal_nan=True)` holds every NaN equal and -0 equal to 0,
    so both are folded to one bit pattern first; any other difference in a value
    is a difference in its bits.
    """
    v = np.asarray(values)
    if v.dtype.kind == "f":
        v = v + v.dtype.type(0)
        v = np.where(np.isnan(v), v.dtype.type(np.nan), v)
        bits: np.ndarray = v.view(np.dtype(f"u{v.dtype.itemsize}")).astype(np.uint64)
        return bits
    if v.dtype.kind in "biu":
        return v.astype(np.uint64)
    raise TypeError(f"no digest of a {v.dtype} plane")


def _cell_digests(keys: np.ndarray, planes: list[np.ndarray], run_key: int) -> np.ndarray:
    """One 64-bit digest per cell: of its key under the run's, then of each plane's
    value there.

    Each step is a bijection of the digest so far, so a change to one value of one
    cell always changes that cell's digest, and so its unit's sum. The cell's key --
    its Analysis and slot -- makes a value moved to another cell a change too.
    """
    digest = _fmix(np.asarray(keys, dtype=np.int64).astype(np.uint64) ^ np.uint64(run_key))
    for plane in planes:
        digest = _fmix(digest ^ _value_bits(plane))
    return digest


def run_key() -> int:
    """The key one validation run digests every cell under, drawn once per run.

    `_fmix` is public and invertible, so with a fixed key a corruption whose digests
    collide could be built in advance; drawn at random each run, it cannot. Nothing a
    run reports depends on it: a key changes only which digests two different units
    would share, about 2^-64 of them.
    """
    return secrets.randbits(64)


def _ride_facts(group: Any, root: Any, encoding: StoreEncoding) -> tuple[bool, ...]:
    """What decides which planes the comparison compares: whether the index and the
    release each report frequencies, and each carries an imputed mask."""
    reference = bool(encoding.eaf.reference)
    return (
        "eaf" in group or reference,
        store_arrays.mask_plane(group) is not None,
        "eaf" in root or reference,
        store_arrays.mask_plane(root) is not None,
    )


def _digest_planes(
    facts: tuple[bool, ...], encoding: StoreEncoding
) -> tuple[tuple[str, ...], bool]:
    """The planes a cell's digest covers, and whether every unit fails before them.

    Those are the planes the cell-by-cell comparison compares. An index that
    reports frequencies beside a release that cannot, a residual SE with no index
    frequency to decode it against, and an index mask beside a release with none
    each fail every unit, so every unit is compared cell by cell and the first
    says why.
    """
    index_eaf, index_mask, primary_eaf, primary_mask = facts
    planes = tuple(
        plane
        for plane, compared in zip(_PLANES, (True, True, index_eaf, index_mask), strict=True)
        if compared
    )
    every = (
        (index_eaf and not primary_eaf)
        or (encoding.se.is_residual and not index_eaf)
        or (index_mask and not primary_mask)
    )
    return planes, every


@dataclass(frozen=True)
class SeenRows:
    """What one band of primary rows adds to a subset's digests (issue #315).

    The band's rows and the subset slots `[s0, s1)` they hold; then either each
    unit's sum over those slots, one row per index write band from the first the
    slots reach, or that the band could not be digested.
    """

    r0: int
    r1: int
    n_analyses: int
    s0: int
    s1: int
    sums: np.ndarray | None = None
    undigested: bool = False


class SubsetRide:
    """One Indexed Variant Subset's share of the association scan's pass (issue #314).

    The exhaustive comparison read the primary planes again for every unit it
    compared -- an index write band by a tile of Analyses -- so on OGS-00009 it spent
    11,030 s of a 16,974 s validation decoding bands the scan had decoded already.
    Now the scan hands each of its bands to `see`, which folds the subset's cells in
    it into one digest per comparison unit: a 64-bit digest of every cell's key and
    decoded values, summed over the unit. The comparison reads only the index,
    digests the same cells of it the same way, and compares the two (`vouches`).

    A unit whose digests differ, that either side could not decode, or whose index
    is wrong on its own is compared cell by cell by `_compare_indexed_band`, in the
    order the comparison has always walked, so the finding, its words and the unit
    it names are the ones it always reported. A change to one value of one cell
    always changes its unit's digest; a unit in which several cells or planes differ
    is missed only if the two sums collide, about 2^-64 per unit under a key drawn
    once per run (`run_key`), so the guarantee is probabilistic, as the owner ruled
    on 12 Nov 2026.

    The pass also hands it the release's EAF exception table, a page at a time
    (`watch`), from which it keeps the subset's own cells, and the subset's share of
    the per-variant arrays: what the side-table checks compare the index against.
    """

    def __init__(
        self, subset: np.ndarray, group: Any, root: Any, encoding: StoreEncoding,
        n_analyses: int, key: int,
    ) -> None:
        self.subset = subset
        self.key = key
        self.n_analyses = n_analyses
        self.n_rows = int(root["z"].shape[0])
        self.encoding = encoding
        self.bands, self.tiles = _comparison_units(group, len(subset), n_analyses)
        self.facts = _ride_facts(group, root, encoding)
        self.planes, every = _digest_planes(self.facts, encoding)
        shape = (len(self.bands), len(self.tiles))
        self.digests = np.zeros(shape, dtype=np.uint64)
        self.suspect = np.full(shape, every, dtype=bool)
        self.rows_seen = 0
        self.broken = False
        #: Units compared cell by cell, by why the digests could not vouch for them.
        self.fell_back: Counter[str] = Counter()
        self.baseline: np.ndarray | None = None
        self.reference: np.ndarray | None = None
        #: Whether the pass's read of the table handed `watch` every page.
        self.saw_table: Any = None
        self._band_stops = np.asarray([stop for _start, stop in self.bands], dtype=np.int64)
        self._tile_starts = np.asarray([a0 for a0, _a1 in self.tiles], dtype=np.int64)
        self._analysis_keys = np.arange(n_analyses, dtype=np.int64) * len(subset)
        self._cells: list[tuple[np.ndarray, np.ndarray]] = []
        self._cells_seen = 0

    def part(self, r0: int, r1: int, n_analyses: int, plane: Any) -> SeenRows:
        """What primary rows `[r0, r1)` add to the digests of the units they fall in,
        without adding it.

        `plane(name)` is the band's decoded plane, or raises where the band cannot
        be decoded; the units it holds are then compared cell by cell, which meets
        the same failure in its own words.

        Made wherever the band was decoded -- a validation pass's forked worker, say
        (issue #315) -- under the key the ride was made with, which is the run's,
        drawn once where the pass is driven. `join` adds it there, in row order.
        """
        s0, s1 = (int(edge) for edge in np.searchsorted(self.subset, (r0, r1)))
        seen = SeenRows(r0, r1, n_analyses, s0, s1)
        if s1 == s0 or bool(self.suspect.all()):
            return seen
        local = self.subset[s0:s1] - r0
        try:
            values = [np.asarray(plane(name))[local] for name in self.planes]
        except Exception:  # the cell-by-cell comparison meets it, in its own words
            return replace(seen, undigested=True)
        keys = np.arange(s0, s1, dtype=np.int64)[:, None] + self._analysis_keys[None, :]
        return replace(seen, sums=self._unit_sums(s0, s1, _cell_digests(keys, values, self.key)))

    def join(self, seen: SeenRows) -> None:
        """Add rows a `part` saw to the digests, refusing rows out of order.

        Each band's rows follow the last band's: a digest sums whatever is added to
        it, so rows added twice or skipped would vouch for a unit the pass never
        read whole.
        """
        if (seen.r0, seen.n_analyses) != (self.rows_seen, self.n_analyses):
            self.broken = True
            raise ValueError(f"primary rows from {seen.r0} after {self.rows_seen} were read")
        self.rows_seen = seen.r1
        if seen.undigested:
            for w in self._bands_over(seen.s0, seen.s1):
                self.suspect[w, :] = True
            return
        if seen.sums is not None:
            first = self._bands_over(seen.s0, seen.s1).start
            self.digests[first : first + len(seen.sums)] += seen.sums

    def _unit_sums(self, s0: int, s1: int, cells: np.ndarray) -> np.ndarray:
        """Slots `[s0, s1)`'s cell digests summed into each unit they fall in, one row
        per index write band from the first they reach."""
        over = self._bands_over(s0, s1)
        sums = np.zeros((len(over), len(self.tiles)), dtype=np.uint64)
        for row, w in enumerate(over):
            start, stop = self.bands[w]
            per_analysis = cells[max(start, s0) - s0 : min(stop, s1) - s0].sum(
                axis=0, dtype=np.uint64
            )
            sums[row] = np.add.reduceat(per_analysis, self._tile_starts)
        return sums

    def _bands_over(self, s0: int, s1: int) -> range:
        """The index write bands that slots `[s0, s1)` fall in."""
        first = int(np.searchsorted(self._band_stops, s0, side="right"))
        last = int(np.searchsorted(self._band_stops, s1 - 1, side="right"))
        return range(first, last + 1)

    def watch(self, start: int, index: np.ndarray, value: np.ndarray) -> None:
        """Keep the subset's cells of one page of the release's EAF exception table."""
        if start != self._cells_seen:
            raise ValueError(f"table page at entry {start} after {self._cells_seen} entries")
        slots = _subset_slots(index, self.subset, self.n_analyses)
        hit = _subset_side_table_hits(index, slots, self.subset, self.n_analyses)
        if np.any(hit):
            self._cells.append((index[hit], value[hit]))
        self._cells_seen += len(index)

    def cells(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The subset's cells of the release's table, if the pass read all of it."""
        if self.saw_table is None or not self.saw_table():
            return None
        if not self._cells:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        return (
            np.concatenate([index for index, _value in self._cells]),
            np.concatenate([value for _index, value in self._cells]),
        )

    def fits(
        self, group: Any, root: Any, encoding: StoreEncoding, subset: np.ndarray,
        n_analyses: int,
    ) -> bool:
        """Whether the pass digested this subset, every row of it, the way the
        comparison now reads it; if not, the comparison reads the primary itself."""
        return (
            not self.broken
            and self.rows_seen == self.n_rows
            and encoding == self.encoding
            and n_analyses == self.n_analyses
            and np.array_equal(subset, self.subset)
            and _comparison_units(group, len(subset), n_analyses) == (self.bands, self.tiles)
            and _ride_facts(group, root, encoding) == self.facts
        )

    def vouches(
        self,
        w: int,
        t: int,
        context: _DecodeContext,
        group: Any,
        encoding: StoreEncoding,
        unit: _Unit,
    ) -> bool:
        """Whether unit `(w, t)` of the index holds what the pass read of the primary.

        A unit it cannot vouch for is counted by why, for the comparison's log line.
        """
        if self.suspect[w, t]:
            self.fell_back[_UNDIGESTED] += 1
            return False
        digest = _index_digest(
            context, group, encoding, (self.planes, self.key), len(self.subset), unit
        )
        if digest is None:
            self.fell_back[_INDEX_ALONE] += 1
            return False
        if digest != int(self.digests[w, t]):
            self.fell_back[_DISAGREED] += 1
            return False
        return True

    def fallback_line(self, reached: int, total: int) -> str:
        """How many units were compared cell by cell, and why, of those reached."""
        fell = sum(self.fell_back.values())
        why = ", ".join(f"{self.fell_back[reason]} {reason}" for reason in _FALLBACKS)
        return (
            f"{fell} of {reached} units compared cell by cell ({why}); {total} units "
            "in all"
        )


#: Why a unit is compared cell by cell rather than vouched for by its digests.
_DISAGREED = "whose digests disagreed"
_UNDIGESTED = "the pass could not digest"
_INDEX_ALONE = "the index could not be digested alone"
_FALLBACKS = (_DISAGREED, _UNDIGESTED, _INDEX_ALONE)


def _index_digest(
    context: _DecodeContext,
    group: Any,
    encoding: StoreEncoding,
    digested: tuple[tuple[str, ...], int],
    n_subset: int,
    unit: _Unit,
) -> int | None:
    """The index's digest of one unit, made as the pass made the primary's.

    None for a unit the index alone says is wrong, or that cannot be read or
    decoded: the cell-by-cell comparison then says what it always said.
    """
    try:
        values = _index_unit_values(context, group, encoding, n_subset, unit)
        if values is None:
            return None
        keys = (
            np.arange(unit.a0, unit.a1, dtype=np.int64)[:, None] * n_subset
            + np.arange(unit.start, unit.stop, dtype=np.int64)[None, :]
        )
        planes, key = digested
        cells = _cell_digests(keys, [values[plane] for plane in planes], key)
        return int(cells.sum(dtype=np.uint64))
    except Exception:  # the cell-by-cell comparison meets it, in its own words
        return None


def _index_unit_values(
    context: _DecodeContext, group: Any, encoding: StoreEncoding, n_subset: int, unit: _Unit
) -> dict[str, np.ndarray] | None:
    """One unit of the index, decoded as the cell-by-cell comparison decodes it, or
    None where the index is wrong without the primary's help: an undecodable
    frequency, Z and SE missing apart, or a mask that is no mask."""
    start, stop, a0, a1 = unit.start, unit.stop, unit.a0, unit.a1
    index_z_raw = np.asarray(group["z"][a0:a1, start:stop])
    index_se_raw = np.asarray(group["se"][a0:a1, start:stop])
    index_eaf, eaf_error = _decode_index_eaf("", context, group, encoding, start, stop, a0, a1)
    if eaf_error is not None:
        return None
    if _missingness_error("", context, index_z_raw, index_se_raw, encoding):
        return None
    index_imputed = _index_imputed_band(group, start, stop, a0, a1)
    if index_imputed is not None and _index_mask_error(
        "", context, encoding, (index_z_raw, index_se_raw, index_imputed)
    ):
        return None
    cols = np.arange(a0, a1)
    positions = positions_rows_cols(cols, np.arange(start, stop), n_subset)
    values = {
        "z": context.codec.decode_z(index_z_raw, positions=positions),
        "se": _decode_index_se(context, index_se_raw, index_eaf, encoding, cols, positions),
    }
    if index_eaf is not None:
        values["eaf"] = index_eaf
    if index_imputed is not None:
        values["imputed"] = index_imputed
    return values


def subset_rides(root: Any, encoding: StoreEncoding, n_analyses: int) -> dict[str, SubsetRide]:
    """A ride for every published subset a pass over `root`'s planes can digest.

    An entry that is not a readable published group, or whose Variant Index is not
    strictly ascending inside the grid, gets none: its validation finds out why,
    and reads for itself if it gets as far as comparing values.
    """
    rides: dict[str, SubsetRide] = {}
    if INDEXED_SUBSETS_GROUP not in root:
        return rides
    namespace = root[INDEXED_SUBSETS_GROUP]
    key = run_key()
    for entry in sorted(namespace.group_keys()):
        if _is_staging_name(entry) or not is_valid_indexed_subset_name(entry):
            continue
        try:
            ride = _ride(namespace[entry], root, encoding, n_analyses, key)
        except Exception:  # its validation says what is wrong with it
            continue
        if ride is not None:
            rides[entry] = ride
    return rides


def _ride(
    group: Any, root: Any, encoding: StoreEncoding, n_analyses: int, key: int
) -> SubsetRide | None:
    """A ride for one subset, unless its Variant Index is not strictly ascending
    inside the grid, which the pass could not digest it by."""
    subset = np.asarray(group["variant_index"][:], dtype=np.int64)
    n_rows = int(root["z"].shape[0])
    if len(subset) and (subset[0] < 0 or subset[-1] >= n_rows or np.any(np.diff(subset) <= 0)):
        return None
    return SubsetRide(subset, group, root, encoding, n_analyses, key)


def _compare_indexed_band(
    name: str,
    context: _DecodeContext,
    group: Any,
    encoding: StoreEncoding,
    subset: np.ndarray,
    start: int,
    stop: int,
    a0: int,
    a1: int,
) -> str | None:
    """One band's decoded equality checks; the first failure's message, or None."""
    n_subset = len(subset)
    rows = subset[start:stop]
    cols = np.arange(a0, a1)
    positions = positions_rows_cols(cols, np.arange(start, stop), n_subset)
    index_z_raw = np.asarray(group["z"][a0:a1, start:stop])
    index_se_raw = np.asarray(group["se"][a0:a1, start:stop])
    primary_eaf = (
        context.eaf_plane.read_block(rows, cols).values
        if context.eaf_plane.can_report_frequencies
        else None
    )
    primary_z = context.z_plane.block(rows, cols)
    primary_se = context.se_plane.block(rows, cols, eaf=primary_eaf)
    index_eaf, eaf_error = _decode_index_eaf(
        name, context, group, encoding, start, stop, a0, a1
    )
    if eaf_error is not None:
        return eaf_error
    def imputed_check() -> str | None:
        return _imputed_band_error(
            name, context, group, index_z_raw, index_se_raw, encoding, rows, start, stop, a0, a1
        )

    cells = (index_z_raw, index_se_raw, index_eaf, primary_z, primary_eaf, primary_se, positions)
    return _compare_decoded_cells(name, context, encoding, cells, cols, imputed_check)


def _compare_decoded_cells(
    name: str,
    context: _DecodeContext,
    encoding: StoreEncoding,
    cells: tuple[Any, ...],
    cols: np.ndarray,
    imputed_check: Any,
) -> str | None:
    """The decoded equality checks shared by an exhaustive band and the sample."""
    index_z_raw, index_se_raw, index_eaf, primary_z, primary_eaf, primary_se, positions = cells
    return (
        _missingness_error(name, context, index_z_raw, index_se_raw, encoding)
        or imputed_check()
        or _z_band_error(name, context, index_z_raw, primary_z, positions)
        or _eaf_band_error(name, index_eaf, primary_eaf)
        or _se_band_error(
            name,
            context,
            index_se_raw,
            index_eaf,
            primary_se,
            encoding,
            cols,
            positions,
        )
    )


def _decode_index_eaf(
    name: str,
    context: _DecodeContext,
    group: Any,
    encoding: StoreEncoding,
    start: int,
    stop: int,
    a0: int,
    a1: int,
) -> tuple[np.ndarray | None, str | None]:
    """Decode one band's indexed EAF, with an error string when it cannot be.

    The index's own `imputed` mask and `eaf_reference` are used, so a corrupt
    reference or status that changes a decoded frequency is caught by the
    comparison against the primary rather than papered over with the primary's
    own values.
    """
    has_eaf = "eaf" in group
    if not has_eaf and not encoding.eaf.reference:
        return None, None
    n_subset = int(group["z"].shape[1])
    tile = a1 - a0
    positions = positions_rows_cols(np.arange(a0, a1), np.arange(start, stop), n_subset)
    if has_eaf:
        codes = np.asarray(group["eaf"][a0:a1, start:stop])
        baseline_cells = (
            None
            if context.baseline is None
            else context.baseline[start:stop][None, :].repeat(tile, axis=0)
        )
    else:
        codes = np.full((tile, stop - start), np.nan, dtype=np.float32)
        baseline_cells = None
    reference_values = (
        np.asarray(group[EAF_REFERENCE][start:stop], dtype=np.float32)
        if EAF_REFERENCE in group
        else None
    )
    return _decode_index_eaf_codes(
        name, context, codes, baseline_cells, reference_values,
        _index_imputed_band(group, start, stop, a0, a1), positions,
    )


def _decode_index_eaf_codes(
    name: str,
    context: _DecodeContext,
    codes: np.ndarray,
    baseline: np.ndarray | None,
    reference_values: np.ndarray | None,
    imputed: np.ndarray | None,
    positions: Any,
) -> tuple[np.ndarray | None, str | None]:
    """Decode index EAF codes through the index's own codec, or report why not.

    ``reference_values`` is the per-variant panel frequency (1-D) or None; it is
    broadcast to the codes' shape so a band and a point sample share this path.
    """
    reference = (
        None if reference_values is None else np.broadcast_to(reference_values, codes.shape)
    )
    try:
        decoded = context.codec.decode_eaf(
            codes,
            baseline=baseline,
            positions=positions,
            imputed=_as_flags(context, imputed),
            reference=reference,
        )
    except Exception as exc:
        return None, f"indexed subset {name!r} eaf cannot be decoded: {exc}"
    return decoded, None


def _as_flags(context: _DecodeContext, mask: np.ndarray | None) -> np.ndarray | None:
    """The 0/1 imputed flags a stored mask says: itself under 0.3.x, 1 where an `r2_pred`
    code is not `R2_NONE` under 0.4.0. The EAF decoder reads flags, never a score."""
    if mask is None or not context.scored:
        return mask
    return imputed_from_codes(mask)


def _index_imputed_band(
    group: Any, start: int, stop: int, a0: int, a1: int
) -> np.ndarray | None:
    """The index's own `imputed` band, or None on an Observed-Only index."""
    mask = _mask_array(group)
    if mask is None:
        return None
    return np.asarray(mask[a0:a1, start:stop], dtype=np.uint8)


def _imputed_band_error(
    name: str,
    context: _DecodeContext,
    group: Any,
    index_z_raw: np.ndarray,
    index_se_raw: np.ndarray,
    encoding: StoreEncoding,
    rows: np.ndarray,
    start: int,
    stop: int,
    a0: int,
    a1: int,
) -> str | None:
    """Whether the index's Association Status mask is well-formed and authoritative."""
    index_imputed = _index_imputed_band(group, start, stop, a0, a1)
    if index_imputed is None:
        return None
    primary_cells = (
        None
        if context.primary_imputed is None
        else np.asarray(context.primary_imputed.oindex[rows, a0:a1]).T
    )
    return _imputed_mask_message(
        name, context, index_z_raw, index_se_raw, encoding, index_imputed, primary_cells
    )


def _imputed_mask_message(
    name: str,
    context: _DecodeContext,
    index_z_raw: np.ndarray,
    index_se_raw: np.ndarray,
    encoding: StoreEncoding,
    index_imputed: np.ndarray,
    primary_cells: np.ndarray | None,
) -> str | None:
    """The well-formedness and authority checks shared by the band and sample paths.

    Three silent-wrong-answer classes in one rule: an imputed cell that is
    missing is an invalid state (spec §15), an imputed mask that does not match
    the primary labels observed cells imputed and vice versa, and a non-0/1
    value is not a mask at all.  Each is refused rather than decoded.
    """
    malformed = _index_mask_error(
        name, context, encoding, (index_z_raw, index_se_raw, index_imputed)
    )
    if malformed is not None:
        return malformed
    if primary_cells is None:
        return f"indexed subset {name!r} carries an imputed mask but the release has none"
    if not np.array_equal(index_imputed, primary_cells):
        return (
            f"indexed subset {name!r} imputed mask disagrees with the primary release; "
            "the index is stale or corrupt"
        )
    return None


def _index_mask_error(
    name: str, context: _DecodeContext, encoding: StoreEncoding, cells: tuple[np.ndarray, ...]
) -> str | None:
    """What is wrong with the index's mask on its own: values that are not 0 or 1 (a score
    copy: a code 0), or a missing cell marked imputed. Neither needs the primary to say.

    `cells` is the band's index codes, `(z, se, imputed)`.
    """
    index_z_raw, index_se_raw, index_imputed = cells
    if context.scored:
        if dropped_codes(index_imputed).any():
            return (
                f"indexed subset {name!r} r2_pred holds a code of {R2_DROPPED}, which no fill "
                "carries"
            )
        index_imputed = imputed_from_codes(index_imputed)
    se_missing = (
        index_se_raw == SE_MISSING if encoding.se.is_residual else np.isnan(index_se_raw)
    )
    tally = Tally.of(context.codec.missing_mask(index_z_raw), se_missing, index_imputed)
    if tally.flags_not_binary:
        return f"indexed subset {name!r} imputed mask contains values other than 0 and 1"
    if tally.imputed_z_missing or tally.imputed_se_missing:
        return f"indexed subset {name!r} marks a missing Z/SE cell imputed"
    return None


def _eaf_reference_error(
    name: str,
    group: Any,
    root: Any,
    subset: np.ndarray,
    encoding: StoreEncoding,
    errors: list[str],
    *,
    primary: np.ndarray | None = None,
) -> None:
    """The subset's reference EAF must be the release's restricted to its variants.

    `primary` is the release's reference at the subset's variants when the
    association scan already holds it (issue #314); otherwise it is read here.
    """
    if not encoding.eaf.reference:
        return
    index_reference = np.asarray(group[EAF_REFERENCE][:], dtype=np.float32)
    if primary is None:
        primary = np.asarray(root[EAF_REFERENCE].oindex[subset], dtype=np.float32)
    if not np.array_equal(index_reference, primary, equal_nan=True):
        errors.append(
            f"indexed subset {name!r} eaf_reference disagrees with the primary release; "
            "the index is stale or corrupt"
        )


def _missingness_error(
    name: str,
    context: _DecodeContext,
    index_z_raw: np.ndarray,
    index_se_raw: np.ndarray,
    encoding: StoreEncoding,
) -> str | None:
    """Whether the index's own Z and SE missing markers agree, cell for cell."""
    se_missing = (
        index_se_raw == SE_MISSING
        if encoding.se.is_residual
        else np.isnan(index_se_raw)
    )
    if Tally.of(context.codec.missing_mask(index_z_raw), se_missing).count(State.PARTIAL):
        return f"indexed subset {name!r} Z/SE missingness disagrees within the index"
    return None


def _z_band_error(
    name: str,
    context: _DecodeContext,
    index_z_raw: np.ndarray,
    primary_z: np.ndarray,
    positions: Any,
) -> str | None:
    try:
        index_z = context.codec.decode_z(index_z_raw, positions=positions)
    except Exception as exc:
        return f"indexed subset {name!r} z cannot be decoded: {exc}"
    if not np.array_equal(index_z.T, primary_z, equal_nan=True):
        return (
            f"indexed subset {name!r} z values differ from the primary plane; the index "
            "is stale or corrupt"
        )
    return None


def _eaf_band_error(
    name: str, index_eaf: np.ndarray | None, primary_eaf: np.ndarray | None
) -> str | None:
    if index_eaf is None:
        return None
    if primary_eaf is None or not np.array_equal(index_eaf.T, primary_eaf, equal_nan=True):
        return (
            f"indexed subset {name!r} eaf values differ from the primary plane; the index "
            "is stale or corrupt"
        )
    return None


def _se_band_error(
    name: str,
    context: _DecodeContext,
    index_se_raw: np.ndarray,
    index_eaf: np.ndarray | None,
    primary_se: np.ndarray,
    encoding: StoreEncoding,
    cols: np.ndarray,
    positions: Any,
) -> str | None:
    if encoding.se.is_residual and index_eaf is None:
        return f"indexed subset {name!r} se cannot be decoded without its eaf plane"
    index_se = _decode_index_se(context, index_se_raw, index_eaf, encoding, cols, positions)
    if not np.array_equal(index_se.T, primary_se, equal_nan=True):
        return (
            f"indexed subset {name!r} se values differ from the primary plane or cannot "
            "be decoded; the index is stale or corrupt"
        )
    return None


def _decode_index_se(
    context: _DecodeContext,
    index_se_raw: np.ndarray,
    index_eaf: np.ndarray | None,
    encoding: StoreEncoding,
    cols: np.ndarray,
    positions: Any,
) -> np.ndarray:
    """The index's own SE cells, decoded against the index's own frequencies.

    A residual plane needs `index_eaf`; the caller has already said so when it is
    missing.
    """
    if encoding.se.is_residual:
        assert index_eaf is not None
        analysis_index = np.asarray(cols, dtype=np.int64)
        if index_se_raw.ndim == 2:
            # A band is (Analysis, slot); the sample is a flat run of cells.
            analysis_index = np.broadcast_to(analysis_index[:, None], index_se_raw.shape)
        decoded: np.ndarray = context.codec.decode_se(
            index_se_raw,
            eaf=index_eaf,
            analysis_index=analysis_index,
            coefficients=context.coefficients,
            positions=positions,
        )
        return decoded
    plain: np.ndarray = context.codec.decode_se(
        index_se_raw,
        eaf=np.empty(0, dtype=np.float32),
        analysis_index=np.empty(0, dtype=np.int64),
        coefficients=np.empty((0, 2), dtype=np.float32),
        positions=positions,
    )
    return plain


# ── Sampled publication gate (#270) ─────────────────────────────────────────


def _points(array: Any, analyses: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """The pointwise cells `(analyses[i], slots[i])` of an index array."""
    return np.asarray(array.vindex[analyses, slots])


def _index_imputed_points(
    group: Any, analyses: np.ndarray, slots: np.ndarray
) -> np.ndarray | None:
    """The index's own `imputed` cells for the sample, or None without one."""
    mask = _mask_array(group)
    if mask is None:
        return None
    return np.asarray(mask.vindex[analyses, slots], dtype=np.uint8)


def _imputed_points_error(
    name: str,
    context: _DecodeContext,
    group: Any,
    variants: np.ndarray,
    sample: _SamplePlan,
    encoding: StoreEncoding,
    index_z_raw: np.ndarray,
    index_se_raw: np.ndarray,
) -> str | None:
    """The sample's Association Status mask, well-formed and authoritative."""
    index_imputed = _index_imputed_points(group, sample.analyses, sample.slots)
    if index_imputed is None:
        return None
    primary_cells = (
        None
        if context.primary_imputed is None
        else np.asarray(
            context.primary_imputed.vindex[variants, sample.analyses], dtype=np.uint8
        )
    )
    return _imputed_mask_message(
        name, context, index_z_raw, index_se_raw, encoding, index_imputed, primary_cells
    )


def _decode_index_eaf_points(
    name: str,
    context: _DecodeContext,
    group: Any,
    encoding: StoreEncoding,
    sample: _SamplePlan,
    positions: Any,
) -> tuple[np.ndarray | None, str | None]:
    """Decode the sample's indexed EAF from the index's own tables."""
    has_eaf = "eaf" in group
    if not has_eaf and not encoding.eaf.reference:
        return None, None
    if has_eaf:
        codes = _points(group["eaf"], sample.analyses, sample.slots)
        baseline = (
            None
            if context.baseline is None
            else np.asarray(context.baseline[sample.slots], dtype=np.float32)
        )
    else:
        codes = np.full(sample.cells, np.nan, dtype=np.float32)
        baseline = None
    reference_values = (
        np.asarray(group[EAF_REFERENCE][sample.slots], dtype=np.float32)
        if EAF_REFERENCE in group
        else None
    )
    return _decode_index_eaf_codes(
        name, context, codes, baseline, reference_values,
        _index_imputed_points(group, sample.analyses, sample.slots), positions,
    )


def _compare_indexed_sample(
    name: str,
    root: Any,
    group: Any,
    encoding: StoreEncoding,
    subset: np.ndarray,
    sample: _SamplePlan,
    errors: list[str],
    *,
    eaf_cells: EafExceptionTable | None = None,
) -> None:
    """Decode and compare a bounded deterministic sample of index cells.

    The build's publication gate (#270): the structural invariants and the
    small side tables are checked exhaustively elsewhere, and here the decoded
    Z/SE/EAF and Association Status of the sample's cells are compared against
    the primary planes.  The sample covers first/last cells, physical output
    boundaries, a spread of Analyses and checksum-seeded cells; an isolated
    unsampled corruption can pass this gate by design and is left to the
    exhaustive standalone audit.
    """
    context = _open_decode_context(
        name, group, root, encoding, errors, eaf_cells=eaf_cells
    )
    if context is None:
        return
    if sample.cells == 0:
        errors.append(f"indexed subset {name!r} validation sample is empty")
        return
    view = _sample_decoded_view(name, context, group, encoding, subset, sample, errors)
    if view is None:
        return
    cells, cols, imputed_check = view
    message = _compare_decoded_cells(name, context, encoding, cells, cols, imputed_check)
    if message is not None:
        errors.append(message + " (sampled cell)")


def _sample_decoded_view(
    name: str,
    context: _DecodeContext,
    group: Any,
    encoding: StoreEncoding,
    subset: np.ndarray,
    sample: _SamplePlan,
    errors: list[str],
) -> tuple[tuple[Any, ...], np.ndarray, Any] | None:
    """Gather the sample's index and primary decoded cells for comparison.

    Returns the ``(cells, cols, imputed_check)`` triple `_compare_decoded_cells`
    needs, or None after reporting a decode failure.
    """
    variants = subset[sample.slots]
    n_subset = len(subset)
    positions = positions_at(sample.analyses * n_subset + sample.slots)
    index_z_raw = _points(group["z"], sample.analyses, sample.slots)
    index_se_raw = _points(group["se"], sample.analyses, sample.slots)
    primary_eaf = (
        context.eaf_plane.read_points(variants, sample.analyses).values
        if context.eaf_plane.can_report_frequencies
        else None
    )
    index_eaf, eaf_error = _decode_index_eaf_points(
        name, context, group, encoding, sample, positions
    )
    if eaf_error is not None:
        errors.append(eaf_error)
        return None
    primary_z = context.z_plane.points(variants, sample.analyses)
    primary_se = context.se_plane.points(variants, sample.analyses, eaf=primary_eaf)
    def imputed_check() -> str | None:
        return _imputed_points_error(
            name, context, group, variants, sample, encoding, index_z_raw, index_se_raw
        )

    cells = (index_z_raw, index_se_raw, index_eaf, primary_z, primary_eaf, primary_se, positions)
    return cells, sample.analyses, imputed_check
