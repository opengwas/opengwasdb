"""The Observed-View Check: does a Reference-Completed Store reproduce its source? (issue #289)

Reference completion replaces an Observed-Only Store with the completed Store
built from it, and the Observed-Only one is then deleted (stores ADR 0037).
That swap is only safe if every observed association survived completion
unchanged, and nothing about a completed Store says so on its face: a shifted
row map, a re-encoded cell or an imputed value written over an observation all
leave a Store that validates and answers queries. This re-derives the claim
from the two Stores' arrays.

Two parts, as the ADR specifies:

* **Exhaustive axis check.** Every source variant is found in the completed
  axis by its ALID or CPRA, in the same order, and both Stores list the same Analyses in
  the same order. Without that the cell comparison would line up the wrong rows.
* **Sampled cell check.** Whole source chunk-rows across all Analyses, because a
  Dense read costs a whole chunk however few cells it uses. The sample is a
  seeded uniform draw plus deliberate strata (`STRATA`). In each chunk-row, each
  source-observed cell has identical decoded Z, SE and EAF and is not marked
  imputed; no source-missing cell is observed; no inserted panel row carries an
  observed cell.
* **Exact accounting of what completion left out (issue #338).** A source
  release before format 0.2.3 may hold an SE above 65,504, which completion
  does not carry: the cell is missing and unflagged in the completed Store, and
  set aside here rather than counted as a lost observation. Each Analysis's
  completed `n_missing_se_out_of_range` must equal the two parts the completion
  records in `provenance.completion.se_out_of_range` -- source cells it left out,
  and fills it left missing -- plus its source's count where that is known (0.2.3
  or later, never read as 0 where it is not). A sample finds only some
  of the first part, so the cells it finds bound it from below, and equal it
  where the sample covered every source cell.

The verdict records the seed, so a check is reproducible from its record, and
the counts, so a pass is a measured zero and not an absence of output. A tally for a
part the check did not compare is `null` and never 0: nothing was inspected there, and
a zero would read as a clean census of cells nobody read (issue #375). A
refusal (`ObservedViewRefused`) is a different outcome from a failure: nothing
was checked, so there is no verdict to keep.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from opengwasdb.completion.se_out_of_range import LeftOut, carried_counts, counted
from opengwasdb.encoding.codec import se_above_bound
from opengwasdb.encoding.r2_pred import (
    dropped_codes,
    imputed_from_codes,
    score_plane_problem,
)
from opengwasdb.layouts.dense.complete import completion_band_rows
from opengwasdb.model.analyses import Analysis, read_analysis_records
from opengwasdb.store.arrays import R2_PRED
from opengwasdb.store.open import OpenGWASDBStore, open_store, records_se_out_of_range
from opengwasdb.store_reader.alid_index import UNINDEXED, AlidIndex, open_alid_index
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.associations import Cells, DenseGridReader, State, Tally, present
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import CpraNormalFormMismatch, carries_cpra, require_joinable
from opengwasdb.store_reader.hybrid import check_dense_to_shared
from opengwasdb.store_reader.panel_axis import AnyVariantAxis, PanelVariantAxis
from opengwasdb.variants.axis import alid_record

__all__ = [
    "FAILING_COUNTERS",
    "STRATA",
    "ObservedViewRefused",
    "ObservedViewVerdict",
    "check_observed_view",
]

STRATA = ("random", "chrom_edge", "final_partial", "writer_band_boundary")

# These fail the check when nonzero. `missing_now_imputed` and `inserted_rows`
# are what completion is *for*, so they are reported but never failures.
FAILING_COUNTERS = (
    "z_mismatch",
    "se_mismatch",
    "eaf_mismatch",
    "observed_marked_imputed",
    "observed_missing_in_child",
    "missing_became_observed",
    "inserted_observed_cells",
    "imputed_mask_invalid",
    "z_se_missingness_mismatch",
    "non_canonical_marker",
    "se_out_of_range_miscounted",
    "se_out_of_range_unaccounted",
)
#: The accounting's failing counters, which every layout's check decides per
#: Analysis over its whole sample (issue #338, `se_out_of_range_accounting`).
SE_OUT_OF_RANGE_FAILING = ("se_out_of_range_miscounted", "se_out_of_range_unaccounted")
_INFORMATIONAL_COUNTERS = (
    "missing_now_imputed",
    "inserted_rows",
    "parent_rows_without_finite",
    "infinite_cells",
    "se_out_of_range_left_out",
)
_TOTAL_KEYS = ("cells_compared", "parent_observed", *FAILING_COUNTERS, *_INFORMATIONAL_COUNTERS)
_DIFF_PLANES = ("z", "se", "eaf")
_CHROMOSOME_WIDTH = 32  # the ALID search index's byte width, which bounds a prefix of it


class ObservedViewRefused(ValueError):
    """The pair cannot be checked: nothing was compared, so no verdict exists."""


@dataclass(frozen=True)
class ObservedViewVerdict:
    """What the check found. `record` is the JSON verdict, verbatim."""

    record: dict[str, Any]

    @property
    def passed(self) -> bool:
        return bool(self.record["passed"])

    @property
    def failures(self) -> list[str]:
        return list(self.record["failures"])


class _Cells(NamedTuple):
    """Decoded statistics of a row band; a plane's missing marker is missing (spec §15).

    `flags` is the band's imputed mask when the read carried one: 0.3.x's stored `imputed`, or,
    for a 0.4.0 target, 1 where its `r2_pred` code is not 255. `codes` is that raw `r2_pred`
    band, None under 0.3.x's flags (spec §20.4).
    """

    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    flags: np.ndarray | None = None
    codes: np.ndarray | None = None

    def marker_tally(self) -> Tally:
        """Its cells counted by their two markers, through the shared rule (ADR 0070).

        The imputed flag is not consulted: `PARTIAL` and `NON_CANONICAL` are decided by
        the markers alone. The second is what `isnan` cannot say -- a NaN other than the
        canonical one is a marker no reader accepts, not a missing cell (issue #373).
        """
        return Tally.of_decoded(self.z, self.se)


class _Planes:
    """One Store's Dense grid, opened once for reading."""

    def __init__(self, store: OpenGWASDBStore) -> None:
        root = store.arrays(mode="r")
        self.z_array = root["z"]
        self.reader = DenseGridReader.open(
            root, store.manifest.encoding, source=f"Dense Store Release {store.path}"
        )
        #: What is wrong with a scored grid's `r2_pred` as stored (`score_plane_problem`),
        #: judged before the reader narrows a copy of it; None where nothing is.
        self.score_problem = (
            score_plane_problem(root[R2_PRED]) if self.reader.scored else None
        )

    @property
    def has_imputed(self) -> bool:
        return self.reader.has_imputed

    def read(self, r0: int, r1: int) -> _Cells:
        """Rows `[r0, r1)` of every Analysis, decoded, with the imputed mask read with them.

        Every cell, invalid ones included: the check counts what a query would refuse.
        """
        found = self.reader.inspect(
            Cells.variants(np.arange(r0, r1)), expect_spaces=self.reader.spaces
        )
        shape = (r1 - r0, self.n_analyses)
        z, se, eaf = found.z.reshape(shape), found.se.reshape(shape), found.eaf.reshape(shape)
        if found.flags is None:
            return _Cells(z, se, eaf)
        raw = found.flags.reshape(shape)
        if not self.reader.scored:
            return _Cells(z, se, eaf, raw)
        # A 0.4.0 completed grid stores scores: a cell is imputed where its code is not
        # `R2_NONE`, compared to it and never decoded.
        return _Cells(z, se, eaf, imputed_from_codes(raw), raw)

    @property
    def n_rows(self) -> int:
        return int(self.z_array.shape[0])

    @property
    def n_analyses(self) -> int:
        return int(self.z_array.shape[1])


@dataclass(frozen=True)
class _AxisMap:
    """Where each source row sits in the completed axis."""

    source_to_target: np.ndarray  # int64, -1 where the ALID was not found
    chromosome: np.ndarray  # one |S32 name per source row
    unmapped: int
    order_preserved: bool
    source_unindexed: int
    target_unindexed: int

    @property
    def ok(self) -> bool:
        return self.unmapped == 0 and self.order_preserved

    def record(self, n_source: int, n_target: int) -> dict[str, Any]:
        return {
            "parent_rows_unmapped": self.unmapped,
            "order_preserved": self.order_preserved,
            "n_parent": n_source,
            "n_child": n_target,
            "parent_rows_unindexed": self.source_unindexed,
            "child_rows_unindexed": self.target_unindexed,
        }


def check_observed_view(
    source_path: str | Path,
    target_path: str | Path,
    *,
    seed: int,
    n_random: int = 1000,
    ld_panel: str | Path | None = None,
    ancestry: str | None = None,
) -> ObservedViewVerdict:
    """Compare an Observed-Only Store with the Reference-Completed one made from it.

    Both Stores must have one layout, which picks the check: Dense here, Hybrid
    in `observed_view_hybrid` (issue #295), Ragged in `observed_view_ragged`
    (issue #296). Raises `ObservedViewRefused` when
    the pair cannot be checked (a mixed-layout pair, a layout the check does not
    support, a source that is not Observed-Only, a target that is not
    Reference-Completed, or a Store whose arrays do not agree with its own
    axis). A mismatch is not an error: it is a verdict with `passed` false.

    `seed` is required so that every verdict can be reproduced from its record.
    `n_random` chunk-rows are drawn uniformly; a grid with fewer is sampled in
    full (a Hybrid pair also compares `n_random` Overflow Analyses; a Ragged pair
    samples `n_random` Analyses). `ld_panel` and `ancestry` belong to a Ragged pair
    alone, whose retained regions are rebuilt from them and from the source's
    `regions.tsv`: a Dense or Hybrid pair given either is refused, not ignored.
    """
    if n_random < 0:
        raise ValueError(f"n_random must be >= 0, got {n_random}")
    source, target = Path(source_path), Path(target_path)
    parent, child = _open_pair_releases(source, target)
    layout = child.manifest.primary_layout
    # The layout dispatch: one entry per layout. A layout's own module is
    # imported here, not at the top, because it imports this one's helpers.
    if layout is PrimaryStorageLayout.RAGGED:
        from opengwasdb.validation.observed_view_ragged import check_ragged

        return check_ragged(
            source, target, seed=seed, n_random=n_random, ld_panel=ld_panel, ancestry=ancestry
        )
    if ld_panel is not None or ancestry is not None:
        raise ObservedViewRefused(
            "--ld-panel and --ancestry are only for a Ragged pair, "
            f"not a {_LAYOUT_NAMES[layout]} one"
        )
    return _check_grid_pair(parent, child, seed=seed, n_random=n_random)


def _check_grid_pair(
    parent: OpenGWASDBStore, child: OpenGWASDBStore, *, seed: int, n_random: int
) -> ObservedViewVerdict:
    """Dispatch Dense and Hybrid checks with the same CPRA index preflight."""
    cpras = carries_cpra(parent.manifest.format_version)
    source, target = parent.path, child.path
    try:
        if cpras:
            _require_cpra_index(parent)
            _require_cpra_index(child)
        if parent.manifest.primary_layout is PrimaryStorageLayout.DENSE:
            return _check_dense(source, target, seed=seed, n_random=n_random)

        from opengwasdb.validation.observed_view_hybrid import check_hybrid

        return check_hybrid(source, target, seed=seed, n_random=n_random)
    except ObservedViewRefused:
        raise
    except (OSError, ValueError, KeyError, IndexError) as exc:
        if not cpras:
            raise
        raise ObservedViewRefused(
            f"cannot check the CPRA pair {source} and {target}: {exc}"
        ) from exc


def _open_pair_releases(
    source_path: Path, target_path: Path
) -> tuple[OpenGWASDBStore, OpenGWASDBStore]:
    """Refuse incompatible layouts or a CPRA join across different normal forms (§21.2)."""
    source = _open_checked(source_path, "source", CompletionState.OBSERVED_ONLY)
    target = _open_checked(target_path, "target", CompletionState.REFERENCE_COMPLETED)
    layout = target.manifest.primary_layout
    if source.manifest.primary_layout is not layout:
        raise ObservedViewRefused(
            f"source store {source_path} is not {_LAYOUT_NAMES[layout]} "
            f"(primary_layout={source.manifest.primary_layout.value}) as target store "
            f"{target_path} is; a mixed-layout pair cannot be checked"
        )
    if any(carries_cpra(store.manifest.format_version) for store in (source, target)):
        try:
            require_joinable(source, target)
        except CpraNormalFormMismatch as exc:
            raise ObservedViewRefused(str(exc)) from exc
    return source, target


def _require_cpra_index(store: OpenGWASDBStore) -> None:
    """Check the root index once before any component or row joins through it."""
    try:
        with closing(store.variant_axis(aliases=False)) as axis:
            root = axis.shared if isinstance(axis, PanelVariantAxis) else axis
            problem = next(root.alid_index.problems(root.n_variants, root.n_variants), None)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        raise ObservedViewRefused(f"cannot read the CPRA sidecar of {store.path}: {exc}") from exc
    if problem is not None:
        raise ObservedViewRefused(f"invalid CPRA sidecar of {store.path}: {problem}")


_LAYOUT_NAMES = {
    PrimaryStorageLayout.DENSE: "Dense",
    PrimaryStorageLayout.RAGGED: "Ragged",
    PrimaryStorageLayout.HYBRID: "Hybrid",
}


def _check_dense(
    source_path: Path, target_path: Path, *, seed: int, n_random: int
) -> ObservedViewVerdict:
    started = time.time()
    pair = _open_pair(source_path, target_path)
    analyses = _analyses_record(pair)
    axis = _map_axis(pair.source_path, pair.target_path, pair.parent.n_rows, pair.child.n_rows)
    chunk_rows = int(inner_chunk_of(pair.parent.z_array)[0])
    band_rows = completion_band_rows(
        _shard_rows(pair.child.z_array), int(pair.child.z_array.shape[1]))
    record = _header_record(pair, seed, n_random, analyses, axis, (chunk_rows, band_rows))
    axis_seconds = time.time() - started
    if axis.ok and analyses["identical"]:
        sampled, found = _sample_and_compare(
            axis, pair.parent, pair.child, (chunk_rows, band_rows), seed, n_random,
            leaves_out=leaves_out(pair.source, pair.target),
        )
        exact = sampled["bands_checked"] == record["geometry"]["n_parent_chunk_rows"]
        counters, accounting = se_out_of_range_accounting(
            pair.source, pair.target, found, np.full(len(found), exact)
        )
        sampled["totals"].update(counters)
        record.update(sampled)
        record["se_out_of_range"] = accounting
    else:
        # Rows that do not line up would only be compared against the wrong
        # rows, so sampling is skipped and the verdict says why it failed.
        record.update(_unsampled_record())
        record["se_out_of_range"] = None
    record["failures"] = _failures(record, axis)
    record["passed"] = not record["failures"]
    record["seconds"] = {
        "axis": round(axis_seconds, 1),
        "total": round(time.time() - started, 1),
    }
    return ObservedViewVerdict(record)


@dataclass(frozen=True)
class _Pair:
    """Both Stores, opened and found checkable."""

    source_path: Path
    target_path: Path
    source: OpenGWASDBStore
    target: OpenGWASDBStore
    parent: _Planes
    child: _Planes


def _open_pair(source_path: Path, target_path: Path) -> _Pair:
    source = _open_checked(source_path, "source", CompletionState.OBSERVED_ONLY)
    target = _open_checked(target_path, "target", CompletionState.REFERENCE_COMPLETED)
    parent, child = _Planes(source), _Planes(target)
    _refuse_if_incoherent(source_path, parent, "source")
    _refuse_if_incoherent(target_path, child, "target")
    if not child.has_imputed:
        raise ObservedViewRefused(
            f"target store {target_path} has no imputed mask (`r2_pred` from 0.4.0, else "
            "`imputed`) to check"
        )
    if child.score_problem is not None:
        raise ObservedViewRefused(
            f"target store {target_path}: its {R2_PRED} {child.score_problem} (§15.1)"
        )
    return _Pair(source_path, target_path, source, target, parent, child)


def _header_record(
    pair: _Pair,
    seed: int,
    n_random: int,
    analyses: dict[str, Any],
    axis: _AxisMap,
    geometry: tuple[int, int],
) -> dict[str, Any]:
    chunk_rows, band_rows = geometry
    return {
        "seed": seed,
        "n_random": n_random,
        "source": _store_record(pair.source, pair.source_path),
        "target": _store_record(pair.target, pair.target_path),
        "analyses": analyses,
        "axis": axis.record(pair.parent.n_rows, pair.child.n_rows),
        "geometry": {
            "parent_chunk_rows": chunk_rows,
            "n_parent_chunk_rows": -(-pair.parent.n_rows // chunk_rows),
            "completion_band_rows": band_rows,
        },
    }


def _open_checked(path: Path, role: str, wanted: CompletionState) -> OpenGWASDBStore:
    try:
        store = open_store(path)
    except (OSError, ValueError, KeyError) as exc:
        raise ObservedViewRefused(f"cannot open {role} store {path}: {exc}") from exc
    state = store.manifest.completion_state
    if state is not wanted:
        raise ObservedViewRefused(
            f"{role} store {path} is not {_STATE_NAMES[wanted]} (completion_state={state.value})"
        )
    return store


_STATE_NAMES = {
    CompletionState.OBSERVED_ONLY: "Observed-Only",
    CompletionState.REFERENCE_COMPLETED: "Reference-Completed",
}


def _refuse_if_incoherent(path: Path, planes: _Planes, role: str) -> None:
    """A Store whose planes and variant axis disagree cannot be mapped row for row."""
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        n_axis = axis.n_variants
        if isinstance(axis, PanelVariantAxis) and axis.keys_are_cpra:
            mapped = axis.dense_to_shared
            if mapped.ndim != 1 or mapped.dtype != np.dtype("<i4"):
                raise ObservedViewRefused(f"{path}: dense_to_shared must be a 1-d int32 map")
            faults = check_dense_to_shared(mapped, axis.shared.n_variants, planes.n_rows)
            if faults:
                raise ObservedViewRefused(f"{path}: {'; '.join(faults)}")
    if n_axis != planes.n_rows:
        raise ObservedViewRefused(
            f"{role} store {path} lists {n_axis} variants but its z plane has "
            f"{planes.n_rows} rows"
        )
    if planes.n_rows == 0:
        raise ObservedViewRefused(f"{role} store {path} has no variants to check")


def _store_record(store: OpenGWASDBStore, path: Path) -> dict[str, str]:
    manifest = store.manifest
    return {
        "store_id": manifest.store_id,
        "release_id": manifest.release_id,
        "path": str(path),
    }


def _analyses_record(pair: _Pair) -> dict[str, Any]:
    source_ids = [
        a.analysis_id for a in read_analysis_records(pair.source_path / "analyses.tsv")
    ]
    target_ids = [
        a.analysis_id for a in read_analysis_records(pair.target_path / "analyses.tsv")
    ]
    columns_agree = (
        pair.parent.n_analyses == len(source_ids) and pair.child.n_analyses == len(target_ids)
    )
    return {
        "n_parent": len(source_ids),
        "n_child": len(target_ids),
        "identical": source_ids == target_ids and columns_agree,
    }


def _shard_rows(z_array: Any) -> int:
    """The variant-axis height of a completed plane's shard, which the writer's bands use."""
    shards = getattr(z_array, "shards", None)
    return int(shards[0]) if shards is not None else int(inner_chunk_of(z_array)[0])


# --- the exhaustive axis map ------------------------------------------------


#: Source rows mapped at a time: their keys are Python strings while they are mapped.
_MAP_WINDOW = 1_000_000


class _AxisRows:
    """One Store's exact keys, through the reader's versioned ALID or CPRA index.

    Only the legacy fixed-width index can leave keys unindexed. Its Variant Table
    supplies those ALIDs in full (#127).
    """

    def __init__(self, path: Path, n_rows: int) -> None:
        self._path = path
        store = open_store(path)
        # The axis stays open as long as this object reads its index: closing it
        # releases the index's memory maps, and a read after that raises (ogquery 0.2).
        self._axis: AnyVariantAxis | None = None
        if store.shared_root is not None:
            # From 0.3.0 the Dense Component sees the shared index in panel rows (#472).
            self._axis = store.variant_axis(aliases=False)
            self._index: AlidIndex = self._axis.alid_index
        else:
            self._index = open_alid_index(path, store.manifest.format_version)
        try:
            self.unindexed = self._index.unindexed_rows(n_rows)
        except BaseException:
            self.close()  # nobody holds this object to close it
            raise
        self._scanned: dict[int, str] | None = None

    def close(self) -> None:
        """Release the axis the index reads through, where it holds one."""
        if self._axis is not None:
            self._axis.close()

    def __enter__(self) -> _AxisRows:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def keys(self, rows: np.ndarray) -> np.ndarray:
        """The index's keys, with old unindexed ALIDs recovered from the Variant Table."""
        # In ogquery the same index interface reads ALIDs or CPRAs by format.
        keys = self._index.alids(rows, expect_space=self._index.index_space)
        missing = [k for k, key in enumerate(keys) if key is None]
        if missing:
            scanned = self._scanned_alids()
            keys[missing] = [scanned[int(rows[k])] for k in missing]
        return keys

    def rows_of(self, keys: Sequence[str | None]) -> np.ndarray:
        """Each key's row, or -1 for an absent or unnamed key."""
        found = np.full(len(keys), -1, dtype=np.int64)
        named = [k for k, key in enumerate(keys) if key is not None]
        if named:
            asked = [str(keys[k]) for k in named]
            found[np.asarray(named, dtype=np.int64)] = self._search(asked)
        return found

    def _search(self, asked: list[str]) -> np.ndarray:
        """The index's answer, with each `UNINDEXED` ALID found in the table, or -1."""
        rows = np.asarray(self._index.search(asked), dtype=np.int64)
        unindexed = np.flatnonzero(rows == UNINDEXED).tolist()
        if unindexed:
            by_alid = {alid: row for row, alid in self._scanned_alids().items()}
            for k in unindexed:
                rows[k] = by_alid.get(asked[k], -1)
        return np.asarray(np.maximum(rows, -1), dtype=np.int64)

    def _scanned_alids(self) -> dict[int, str]:
        """The ALID of every row the index leaves out, read from the table once."""
        if self._scanned is None:
            self._scanned = {}
            if self.unindexed.size:
                with closing(open_store(self._path).variant_axis(aliases=False)) as axis:
                    records = axis.by_indices(
                        self.unindexed.tolist(), expect_space=axis.index_space
                    )
                self._scanned = {row: alid_record(record).alid for row, record in records.items()}
        return self._scanned


def _map_axis(source_path: Path, target_path: Path, n_source: int, n_target: int) -> _AxisMap:
    """Map every source row to its row in the completed axis, exactly (`_AxisRows`)."""
    mapped = np.full(n_source, -1, dtype="int64")
    chromosome = np.zeros(n_source, dtype=f"S{_CHROMOSOME_WIDTH}")
    with _AxisRows(source_path, n_source) as source, _AxisRows(target_path, n_target) as target:
        for start in range(0, n_source, _MAP_WINDOW):
            rows = np.arange(start, min(start + _MAP_WINDOW, n_source), dtype=np.int64)
            keys = source.keys(rows)
            mapped[rows] = target.rows_of(keys.tolist())
            chromosome[rows] = [_chromosome_bytes(key.partition(":")[0]) for key in keys]
        source_unindexed, target_unindexed = int(source.unindexed.size), int(target.unindexed.size)
    found = mapped >= 0
    return _AxisMap(
        source_to_target=mapped,
        chromosome=chromosome,
        unmapped=int((~found).sum()),
        order_preserved=bool(np.all(np.diff(mapped[found]) > 0)),
        source_unindexed=source_unindexed,
        target_unindexed=target_unindexed,
    )


def _chromosome_bytes(name: str) -> bytes:
    encoded = name.encode("utf-8")
    if len(encoded) > _CHROMOSOME_WIDTH:
        raise ValueError(f"chromosome name {name!r} is wider than {_CHROMOSOME_WIDTH} bytes")
    return encoded


# --- the sample -------------------------------------------------------------


def _choose_bands(
    axis: _AxisMap, *, chunk_rows: int, band_rows: int, n_target: int, seed: int, n_random: int
) -> dict[int, set[str]]:
    """Source chunk-rows to compare, each with the strata that chose it.

    The draw order is part of the record: `default_rng(seed)` is used for the
    random stratum only, so a given seed picks the same chunk-rows however the
    deliberate strata are defined.
    """
    n_source = len(axis.source_to_target)
    n_bands = -(-n_source // chunk_rows)
    bands: dict[int, set[str]] = {}

    def add(band: int, stratum: str) -> None:
        bands.setdefault(int(band), set()).add(stratum)

    rng = np.random.default_rng(seed)
    for band in rng.choice(n_bands, size=min(n_random, n_bands), replace=False):
        add(band, "random")
    chrom = axis.chromosome
    starts = np.flatnonzero(np.r_[True, chrom[1:] != chrom[:-1]])
    ends = np.r_[starts[1:] - 1, n_source - 1]
    for first, last in zip(starts.tolist(), ends.tolist(), strict=True):
        add(first // chunk_rows, "chrom_edge")
        add(last // chunk_rows, "chrom_edge")
    add(n_bands - 1, "final_partial")
    for boundary in range(band_rows, n_target, band_rows):
        # The chunk-rows whose spans hold the child rows either side of the boundary.
        for child_row in (boundary - 1, boundary):
            add(_span_owner(axis.source_to_target, child_row, chunk_rows, n_bands),
                "writer_band_boundary")
    return bands


def _span_owner(source_to_target: np.ndarray, child_row: int, chunk_rows: int, n_bands: int) -> int:
    """The chunk-row whose span holds `child_row`: the first whose last row maps at or after it.

    Rows past the last source row belong to the final chunk-row.
    """
    first_source = int(np.searchsorted(source_to_target, child_row))
    return min(first_source // chunk_rows, n_bands - 1)


def _child_span(source_to_target: np.ndarray, r0: int, r1: int, n_child: int) -> tuple[int, int]:
    """Child rows `[c0, c1)` of the chunk-row of source rows `[r0, r1)`.

    The spans partition the child axis: a span starts after the previous chunk-row's
    last mapped row and ends at its own, the first starts at row 0 and the last runs
    to the end. Every child row, inserted ones included, is then in exactly one
    chunk-row's span, so sampling the whole grid examines the whole child.
    """
    c0 = 0 if r0 == 0 else int(source_to_target[r0 - 1]) + 1
    c1 = n_child if r1 == len(source_to_target) else int(source_to_target[r1 - 1]) + 1
    return c0, c1


def _sample_and_compare(
    axis: _AxisMap,
    parent: _Planes,
    child: _Planes,
    geometry: tuple[int, int],
    seed: int,
    n_random: int,
    *,
    leaves_out: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    """The sampled chunk-rows' record, and per Analysis the source cells they found
    that completion left out for an SE above 65,504 (issue #338). The accounting's
    two counters are 0 here: the caller decides them from the whole sample."""
    chunk_rows, band_rows = geometry
    bands = _choose_bands(
        axis, chunk_rows=chunk_rows, band_rows=band_rows, n_target=child.n_rows,
        seed=seed, n_random=n_random,
    )
    totals = dict.fromkeys(_TOTAL_KEYS, 0)
    max_diff = dict.fromkeys(_DIFF_PLANES, 0.0)
    listing: list[dict[str, Any]] = []
    dirty: list[int] = []
    found = np.zeros(parent.n_analyses, dtype=np.int64)
    for band in sorted(bands):
        r0, r1 = band * chunk_rows, min((band + 1) * chunk_rows, parent.n_rows)
        span = _child_span(axis.source_to_target, r0, r1, child.n_rows)
        counts, diffs, left_out = _check_band(
            axis.source_to_target[r0:r1], (r0, r1), span, parent, child, leaves_out
        )
        found += left_out
        for key in totals:
            totals[key] += counts[key]
        for plane in _DIFF_PLANES:
            max_diff[plane] = max(max_diff[plane], diffs[plane])
        if any(counts[key] for key in FAILING_COUNTERS):
            dirty.append(band)
        listing.append(
            {"band": band, "parent_rows": [r0, r1], "strata": sorted(bands[band])}
        )
    return {
        "bands_checked": len(bands),
        "bands_by_stratum": {s: sum(s in strata for strata in bands.values()) for s in STRATA},
        "bands": listing,
        "bands_with_mismatch": dirty,
        "totals": totals,
        "max_abs_diff": max_diff,
    }, found


def se_out_of_range_accounting(
    source: OpenGWASDBStore,
    target: OpenGWASDBStore,
    found: np.ndarray,
    exact: np.ndarray,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Whether the completed Store's `n_missing_se_out_of_range` is exactly what
    its completion left out, plus its source's count where that is known (issue
    #338, ADR 0068).

    `found` is, per Analysis, the source cells the check found left out for an SE
    above 65,504; `exact` marks the Analyses whose every source cell it compared.
    Returns the two failing counters and the record that explains them:

    * `se_out_of_range_miscounted` -- Analyses whose completed count is not both
      recorded parts plus its source's where that is known (`counted`), or is
      blank, or whose parts are not recorded. A count is never read as 0 where it
      is unknown.
    * `se_out_of_range_unaccounted` -- source cells found left out beyond the
      recorded `observed` part, and, where `exact`, cells of that part not found.

    A target before format 0.2.3 records no count and left nothing out: every
    cell found is unaccounted.

    A 0.3.0 Hybrid's Dense Component records no count of its own (#472): the
    Hybrid's `analyses.tsv` counts both components, and the Hybrid's own accounting
    judges it. The component's parts are still its own, so only what it left out is
    accounted here, against its `observed` part; nothing is miscounted unless its
    parts cannot be read.
    """
    n = len(found)
    if not records_se_out_of_range(target.manifest.format_version):
        return (
            {"se_out_of_range_miscounted": 0, "se_out_of_range_unaccounted": int(found.sum())},
            {"recorded": False, "found": _named(target, found)},
        )
    if target.shared_root is not None:
        return _component_accounting(source, target, found, exact)
    parts, carried, problems = _recorded_parts(source, target, n)
    recorded = _recorded_counts(_analyses_of(target))
    expected = counted(carried, parts.total).tolist()
    wrong = np.ones(n, dtype=bool)
    if not problems and len(recorded) == n:
        wrong = np.array([got != want for got, want in zip(recorded, expected, strict=True)])
    over = np.maximum(found - parts.observed, 0)
    under = np.where(exact, np.maximum(parts.observed - found, 0), 0)
    return (
        {
            "se_out_of_range_miscounted": int(wrong.sum()),
            "se_out_of_range_unaccounted": int(over.sum() + under.sum()),
        },
        {
            "recorded": True,
            "source_counts": None if carried is None else carried.tolist(),
            "problems": problems,
            "found": _named(target, found),
            "every_source_cell_compared": bool(np.all(exact)),
            "miscounted": sorted(_named(target, wrong.astype(np.int64))),
        },
    )


def _component_accounting(
    source: OpenGWASDBStore, target: OpenGWASDBStore, found: np.ndarray, exact: np.ndarray
) -> tuple[dict[str, int], dict[str, Any]]:
    """`se_out_of_range_accounting` for a Dense Component with no count of its own."""
    n = len(found)
    parts, _carried, problems = _recorded_parts(source, target, n)
    over = np.maximum(found - parts.observed, 0)
    under = np.where(exact, np.maximum(parts.observed - found, 0), 0)
    return (
        {
            "se_out_of_range_miscounted": n if problems else 0,
            "se_out_of_range_unaccounted": int(over.sum() + under.sum()),
        },
        {
            "recorded": "by the Hybrid release, for both components",
            "problems": problems,
            "found": _named(target, found),
            "every_source_cell_compared": bool(np.all(exact)),
        },
    )


def _recorded_parts(
    source: OpenGWASDBStore, target: OpenGWASDBStore, n: int
) -> tuple[LeftOut, np.ndarray | None, list[str]]:
    """The target's recorded parts and its source's carried count (`None` where it
    is unknown, `carried_counts`), and why either could not be read (an empty list
    when both were)."""
    problems: list[str] = []
    parts = LeftOut.none(n)
    try:
        parts = LeftOut.from_provenance(target.manifest.provenance.get("completion", {}), n)
    except ValueError as exc:
        problems.append(str(exc))
    carried: np.ndarray | None = None
    try:
        carried = carried_counts(
            _analyses_of(source), source.manifest.format_version, source=f"source {source.path}"
        )
    except ValueError as exc:
        problems.append(str(exc))
    return parts, carried, problems


def _analyses_of(store: OpenGWASDBStore) -> list[Analysis]:
    """The release's Analyses: a 0.3.0 Dense Component's are its Hybrid's (#472)."""
    return read_analysis_records(store.analyses_path)


def _recorded_counts(analyses: list[Analysis]) -> list[int | None]:
    """Each Analysis's recorded count, None where it is blank: unknown, never 0."""
    return [
        int(a.n_missing_se_out_of_range) if a.n_missing_se_out_of_range.isdigit() else None
        for a in analyses
    ]


def _named(store: OpenGWASDBStore, counts: np.ndarray) -> dict[str, int]:
    """The non-zero entries of a per-Analysis count, by `analysis_id`."""
    ids = [a.analysis_id for a in _analyses_of(store)]
    return {ids[i]: int(counts[i]) for i in np.flatnonzero(counts).tolist() if i < len(ids)}


def leaves_out(source: OpenGWASDBStore, target: OpenGWASDBStore) -> bool:
    """Whether completing `source` into `target` left out each association whose SE
    is above 65,504: a source before format 0.2.3, which may hold one, completed by
    a package that writes 0.2.3 (issue #338). A later source holds none -- one that
    does is invalid, and a check reads its cell as any other -- and an earlier
    target was written by a completion that carried every cell."""
    return not records_se_out_of_range(source.manifest.format_version) and (
        records_se_out_of_range(target.manifest.format_version)
    )


def above_the_bound(cells: _Cells) -> np.ndarray:
    """Cells holding an SE above 65,504, `+inf` included: what a release before
    format 0.2.3 may hold and its completion leaves out (issue #338)."""
    return se_above_bound(cells.se)


def _unsampled_record() -> dict[str, Any]:
    """The sample was skipped, so nothing it would have counted is zero.

    `bands_checked` is 0 because no chunk-row was read; every tally the sample would
    have filled -- the strata, `totals` and `max_abs_diff` -- is `null`, a value nobody
    measured rather than a measured zero (issue #375). The keys stay, so a record's shape
    does not depend on whether the sample ran.
    """
    return {
        "bands_checked": 0,
        "bands_by_stratum": dict.fromkeys(STRATA),
        "bands": [],
        "bands_with_mismatch": [],
        "totals": dict.fromkeys(_TOTAL_KEYS),
        "max_abs_diff": dict.fromkeys(_DIFF_PLANES),
    }


def _failures(record: Mapping[str, Any], axis: _AxisMap) -> list[str]:
    failures = []
    if axis.unmapped:
        failures.append("parent_rows_unmapped")
    if not axis.order_preserved:
        failures.append("order_not_preserved")
    if not record["analyses"]["identical"]:
        failures.append("analyses_mismatch")
    failures.extend(name for name in FAILING_COUNTERS if record["totals"][name])
    return failures


# --- one chunk-row ----------------------------------------------------------


def _check_band(
    rows: np.ndarray,
    source_rows: tuple[int, int],
    span: tuple[int, int],
    parent: _Planes,
    child: _Planes,
    leaves_out: bool,
) -> tuple[dict[str, int], dict[str, float], np.ndarray]:
    """Compare one source chunk-row with the completed span it owns (see `_child_span`)."""
    (r0, r1), (c0, c1) = source_rows, span
    found = child.read(c0, c1)
    assert found.flags is not None  # checked before sampling began
    return _compare(parent.read(r0, r1), found, found.flags, rows - c0, leaves_out)


def _invalid_codes(cells: _Cells) -> int:
    """The `r2_pred` codes a 0.4.0 target cannot hold (spec §15.1, §20.4): a code of 0, which
    no fill carries, or a code other than 255 on a cell whose Z or SE is missing."""
    if cells.codes is None:
        return 0
    missing = ~present(cells.z, cells.se)
    scored = imputed_from_codes(cells.codes).astype(bool)
    return int((dropped_codes(cells.codes) | (scored & missing)).sum())


def _compare(
    parent: _Cells,
    child: _Cells,
    raw_imputed: np.ndarray,
    local: np.ndarray,
    leaves_out: bool = False,
) -> tuple[dict[str, int], dict[str, float], np.ndarray]:
    """The cell checks. `local` maps each source row to its row within the span.

    Missingness and the imputed mask's domain are checked *before* cells are
    classified, so a cell that is neither observed nor missing, or neither imputed
    nor not, is a counted failure rather than being read as the nearest category.
    A cell completion `leaves_out` (`_left_out`) is set aside and returned per Analysis.
    """
    imputed = raw_imputed.astype(np.uint8)
    mapped = _Cells(child.z[local], child.se[local], child.eaf[local])
    mapped_imputed = imputed[local]
    child_observed = _observed(mapped)
    left_out = _left_out(parent, child_observed, mapped_imputed, leaves_out)
    observed = _observed(parent) & ~left_out
    inserted = np.ones(len(imputed), dtype=bool)
    inserted[local] = False
    on_inserted = _observed(_Cells(child.z[inserted], child.se[inserted], child.eaf[inserted]))
    parent_markers, child_markers = parent.marker_tally(), child.marker_tally()
    counts = {
        "cells_compared": int(parent.z.size),
        "parent_observed": int(observed.sum()),
        "imputed_mask_invalid": (
            int(((raw_imputed != 0) & (raw_imputed != 1)).sum()) + _invalid_codes(child)
        ),
        "z_se_missingness_mismatch": (
            parent_markers.count(State.PARTIAL) + child_markers.count(State.PARTIAL)
        ),
        "non_canonical_marker": (
            parent_markers.count(State.NON_CANONICAL)
            + child_markers.count(State.NON_CANONICAL)
        ),
        "infinite_cells": count_infinite_cells(parent) + count_infinite_cells(child),
        "observed_marked_imputed": int((mapped_imputed[observed] != 0).sum()),
        "observed_missing_in_child": int((~child_observed[observed]).sum()),
        "missing_became_observed": int((child_observed & ~observed & (mapped_imputed == 0)).sum()),
        "missing_now_imputed": int((child_observed & ~observed & (mapped_imputed == 1)).sum()),
        "inserted_rows": int(inserted.sum()),
        "inserted_observed_cells": int((on_inserted & (imputed[inserted] == 0)).sum()),
        "parent_rows_without_finite": int((~observed.any(axis=1)).sum()),
        "se_out_of_range_left_out": int(left_out.sum()),
        # Decided per Analysis over the whole sample (`se_out_of_range_accounting`).
        "se_out_of_range_miscounted": 0,
        "se_out_of_range_unaccounted": 0,
    }
    diffs: dict[str, float] = {}
    for plane in _DIFF_PLANES:
        counts[f"{plane}_mismatch"], diffs[plane] = _plane_difference(
            getattr(parent, plane)[observed], getattr(mapped, plane)[observed]
        )
    return counts, diffs, left_out.sum(axis=0).astype(np.int64)


def _left_out(
    parent: _Cells, child_observed: np.ndarray, child_imputed: np.ndarray, leaves_out: bool
) -> np.ndarray:
    """Source cells whose SE is above 65,504 that the completed Store holds missing and
    unflagged: the ones a completion that `leaves_out` did not carry (issue #338). One
    the completed Store holds otherwise is compared as any observed cell is."""
    if not leaves_out:
        return np.zeros(np.shape(parent.z), dtype=bool)
    left: np.ndarray = (
        _observed(parent) & above_the_bound(parent) & ~child_observed & (child_imputed == 0)
    )
    return left


def _observed(cells: _Cells) -> np.ndarray:
    """An observed cell has a present Z and SE; EAF is carried, not what makes it observed.

    Present is the complement of the plane's missing marker, which is NaN once
    decoded (spec §15, ADR 0038 §6). Deliberately not `isfinite`: an infinite
    value is a value, and a cell holding one is compared like any other rather
    than read as missing -- which is what failed a completion that reproduced
    its source's eight infinite SE cells (issue #337). A non-canonical marker is
    a NaN too, so such a cell is missing here as well; it is counted apart, as the
    invalid state it is (`non_canonical_marker`), because a read refuses it rather
    than answering (spec §15, issue #373).
    """
    observed: np.ndarray = present(cells.z, cells.se)
    return observed


def count_infinite_cells(cells: _Cells) -> int:
    """Cells whose Z or SE is present and infinite: reported, never a failure (issue #337)."""
    return int((np.isinf(cells.z) | np.isinf(cells.se)).sum())


def _plane_difference(parent: np.ndarray, child: np.ndarray) -> tuple[int, float]:
    """Cells that differ, NaN-equal, and the largest gap where both sides are finite.

    A NaN against a number is a mismatch the count carries and the gap cannot,
    so `max_abs_diff` of 0.0 never stands in for agreement: `passed` and the
    counts decide that. An infinite value is compared as it is -- `inf == inf`
    agrees and `inf` against a number does not -- and the `inf - inf` the gap
    arithmetic would warn about is silenced here rather than reaching `stderr`.
    """
    equal = (parent == child) | (np.isnan(parent) & np.isnan(child))
    with np.errstate(invalid="ignore"):
        gap = np.abs(parent.astype(np.float64) - child.astype(np.float64))
    gap = gap[np.isfinite(gap)]
    return int((~equal).sum()), float(gap.max()) if gap.size else 0.0
