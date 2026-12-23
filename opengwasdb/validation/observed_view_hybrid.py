"""The Observed-View Check on a Hybrid Store (issue #295, stores ADR 0037).

A Hybrid release holds its observations in two components over one shared
variant axis: the Dense Component, whose axis is the panel, and the Ragged
Overflow, which holds every observation off it. `complete-hybrid` completes the
Dense Component and rebuilds the Overflow on the completed shared axis. When the
LD panel extends the Dense axis, an Overflow association at a variant the panel
added moves into the Dense Component as an observed cell (`imputed == 0`) and
leaves the Overflow: a **crossover** (issue #99). Neither component survives
completion unchanged, so the two cannot be checked apart. This compares the
Store's observed view across both by ALID or CPRA.

* **Axes, exhaustively.** The Dense Components' axes and the shared axes are
  mapped as the Dense check maps one (`_map_axis`), and every completed Dense
  row must be on the completed shared axis. Every source Dense row must be
  mapped. A source shared row need not be: completion may leave out a row that
  no Analysis observes (stores#478). Such a row is **dropped**, the verdict
  lists it (`dropped_alids` or `dropped_cpras`), and an association on one fails the check
  (`associations_on_dropped_rows`).
* **Every crossover.** `complete-hybrid` records none, so they are derived from
  the axes: a source Overflow association whose key identifies a Dense row of the
  completed Store. Each must be an observed, unflagged Dense cell holding what
  the Dense Component's own encoding gives for the source value -- the value
  encoded and decoded with that codec, which is exact and still differs from a
  moved or altered value. A crossover is coded against the Dense Component's
  baseline, not the Overflow's, so bit-identity with the source is not the rule.
* **The Dense Component, sampled.** The Dense check, unchanged: seeded
  chunk-rows and strata over the components' own geometry. Crossover cells are
  set aside for the check above; they are the only observed, unflagged cells an
  inserted row may hold.
* **The Overflow, sampled and counted.** Every association of a seeded sample
  of Analyses is matched in both directions with bit-identical Z, SE and EAF.
  Over every Analysis, the completed Overflow holds the source's count less its
  crossovers, none of its associations is at a Dense variant, and none is
  marked imputed.
* **What completion left out, exactly (issue #338).** A source before format
  0.2.3 may hold an SE above 65,504. Completion does not carry such an
  association: an Overflow row is dropped, and a crossover is not folded, so
  its Dense cell keeps what Dense completion put there. Both are found over
  every Analysis; the Dense Component's own are sampled. The root's count and
  the Dense Component's are each held to their source's plus the parts their
  completions record (`se_out_of_range_accounting`).
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from opengwasdb.encoding import StoreCodec
from opengwasdb.encoding.association_codec import AssociationCodec, CellValues, Placement
from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.layouts.dense.complete import completion_band_rows
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.associations import Cells, CsrReader, State
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.format import carries_cpra
from opengwasdb.store_reader.hybrid import dense_component_path
from opengwasdb.validation.observed_view import (
    _DIFF_PLANES,
    FAILING_COUNTERS,
    SE_OUT_OF_RANGE_FAILING,
    ObservedViewRefused,
    ObservedViewVerdict,
    _analyses_record,
    _AxisMap,
    _AxisRows,
    _Cells,
    _header_record,
    _map_axis,
    _observed,
    _open_checked,
    _Pair,
    _plane_difference,
    _Planes,
    _refuse_if_incoherent,
    _sample_and_compare,
    _shard_rows,
    _unsampled_record,
    above_the_bound,
    count_infinite_cells,
    leaves_out,
    se_out_of_range_accounting,
)

__all__ = ["CROSSOVER_FAILING", "OVERFLOW_FAILING", "check_hybrid"]

# The Overflow's counters over the sampled Analyses, and over every Analysis.
OVERFLOW_FAILING = (
    "z_mismatch",
    "se_mismatch",
    "eaf_mismatch",
    "observed_missing_in_child",
    "missing_became_observed",
    "z_se_missingness_mismatch",
    "non_canonical_marker",
)
_OVERFLOW_INFORMATIONAL = (
    "parent_associations",
    "crossovers",
    "child_associations",
    "infinite_cells",
    "se_out_of_range_left_out",
)
_EVERY_ANALYSIS_FAILING = (
    "observed_in_both",
    "imputed_cells",
    "analyses_count_mismatch",
    # A source association on a shared row the completed axis left out (stores#478).
    "associations_on_dropped_rows",
)
# How many dropped shared rows a verdict names; it always counts them all.
_DROPPED_LISTED = 1000
CROSSOVER_FAILING = (
    "z_mismatch",
    "se_mismatch",
    "eaf_mismatch",
    "observed_marked_imputed",
    "observed_missing_in_child",
    "z_se_missingness_mismatch",
    "non_canonical_marker",
    # A crossover completion left out for its SE, yet an observed Dense cell (#338).
    "left_out_but_observed",
)


def check_hybrid(
    source_path: Path, target_path: Path, *, seed: int, n_random: int
) -> ObservedViewVerdict:
    """Compare an Observed-Only Hybrid Store with the `complete-hybrid` output made from it.

    `n_random` is both the Dense Component's random chunk-rows and the Overflow's
    sampled Analyses; each is drawn with its own `default_rng(seed)`.
    """
    started = time.time()
    pair = _open_hybrid_pair(source_path, target_path)
    analyses = _analyses_record(pair.dense)
    analyses["identical"] = analyses["identical"] and pair.overflow_widths_agree(
        analyses["n_parent"]
    )
    axes = _HybridAxes.map(pair)
    chunk_rows = int(inner_chunk_of(pair.dense.parent.z_array)[0])
    band_rows = completion_band_rows(
        _shard_rows(pair.dense.child.z_array), int(pair.dense.child.z_array.shape[1]))
    geometry = (chunk_rows, band_rows)
    record = _header_record(pair.dense, seed, n_random, analyses, axes.dense, geometry)
    dense = {"axis": record.pop("axis"), "geometry": record.pop("geometry")}
    cpras = carries_cpra(pair.dense.target.manifest.format_version)
    overflow = {"axis": axes.overflow_record(cpras=cpras), **pair.association_counts()}
    axis_seconds = time.time() - started
    if axes.ok and analyses["identical"]:
        sides = _compare_both(pair, axes, geometry, seed, n_random)
    else:
        # Rows that do not line up would only be compared against the wrong rows.
        sides = _unchecked()
    dense.update(sides.dense)
    overflow.update(sides.overflow)
    record = {"layout": "hybrid", **record}
    record["components"] = {"dense": dense, "overflow": overflow}
    record["crossovers"] = sides.crossovers
    record["se_out_of_range"] = sides.accounting
    record["failures"] = _failures(record, axes)
    record["passed"] = not record["failures"]
    record["seconds"] = {"axis": round(axis_seconds, 1), "total": round(time.time() - started, 1)}
    return ObservedViewVerdict(record)


# --- opening the pair -------------------------------------------------------


@dataclass(frozen=True)
class _Overflow:
    """One Store's Ragged Overflow and the shared axis its variant indices point into."""

    reader: CsrReader
    offsets: np.ndarray
    imputed: Any  # the zarr array, or None: an Overflow is observed-only (ADR 0026)
    n_shared: int

    def segment(self, analysis: int) -> tuple[int, int]:
        return int(self.offsets[analysis]), int(self.offsets[analysis + 1])

    def variant_indices(self, analysis: int, role: str) -> np.ndarray:
        """One Analysis's shared-axis indices, refused if any falls off the axis."""
        rows = self.reader.structure.variant_index(*self.segment(analysis))
        indices = np.asarray(rows, dtype=np.int64)
        if indices.size and (indices.min() < 0 or indices.max() >= self.n_shared):
            raise ObservedViewRefused(
                f"the {role} store's Overflow holds a variant index outside its "
                f"{self.n_shared}-variant shared axis (Analysis {analysis})"
            )
        return indices


@dataclass(frozen=True)
class _HybridPair:
    """Both Hybrid Stores, opened and found checkable.

    `dense` is the roots paired with their Dense Components' planes, which is the
    shape the Dense check's helpers take.
    """

    dense: _Pair
    child_component: OpenGWASDBStore
    parent_overflow: _Overflow
    child_overflow: _Overflow

    def overflow_widths_agree(self, n_analyses: int) -> bool:
        return all(
            len(side.offsets) == n_analyses + 1
            for side in (self.parent_overflow, self.child_overflow)
        )

    def association_counts(self) -> dict[str, int]:
        return {
            "n_parent_associations": int(self.parent_overflow.offsets[-1]),
            "n_child_associations": int(self.child_overflow.offsets[-1]),
        }


def _open_hybrid_pair(source_path: Path, target_path: Path) -> _HybridPair:
    source = _open_checked(source_path, "source", CompletionState.OBSERVED_ONLY)
    target = _open_checked(target_path, "target", CompletionState.REFERENCE_COMPLETED)
    parent = _Planes(_open_component(source, "source", CompletionState.OBSERVED_ONLY))
    child_component = _open_component(target, "target", CompletionState.REFERENCE_COMPLETED)
    child = _Planes(child_component)
    _refuse_if_incoherent(dense_component_path(source_path), parent, "source Dense Component")
    _refuse_if_incoherent(dense_component_path(target_path), child, "target Dense Component")
    if not child.has_imputed:
        raise ObservedViewRefused(
            f"the Dense Component of target store {target_path} has no imputed mask "
            "(`r2_pred` from 0.4.0, else `imputed`) to check"
        )
    return _HybridPair(
        _Pair(source_path, target_path, source, target, parent, child),
        child_component,
        _open_overflow(source, "source"),
        _open_overflow(target, "target"),
    )


def _open_component(store: OpenGWASDBStore, role: str, wanted: CompletionState) -> OpenGWASDBStore:
    path = dense_component_path(store.path)
    component = _open_checked(path, f"{role} Dense Component", wanted)
    layout = component.manifest.primary_layout
    if layout is not PrimaryStorageLayout.DENSE:
        raise ObservedViewRefused(
            f"the {role} Dense Component {path} is not Dense (primary_layout={layout.value})"
        )
    return component


def _open_overflow(store: OpenGWASDBStore, role: str) -> _Overflow:
    try:
        # Observed by construction (ADR 0026): an Overflow never carries an imputed mask.
        reader = CsrReader.open(
            store.path,
            store.manifest.encoding,
            source=f"the Overflow of {role} store {store.path}",
            requires_mask=False,
        )
        group = store.arrays(mode="r")["ragged"]
    except (OSError, ValueError, KeyError) as exc:
        raise ObservedViewRefused(
            f"cannot open the Overflow of {role} store {store.path}: {exc}"
        ) from exc
    with closing(store.variant_axis(aliases=False)) as axis:
        n_shared = axis.n_variants
    offsets = np.asarray(group["offsets"][:], dtype=np.int64)
    imputed = group["imputed"] if "imputed" in group else None
    return _Overflow(reader, offsets, imputed, n_shared)


# --- the exhaustive axis maps -----------------------------------------------


@dataclass(frozen=True)
class _HybridAxes:
    """The three exact axis maps the comparison stands on.

    `dense`: source Dense rows into completed Dense rows. `shared`: source shared
    rows into completed shared rows, -1 for a dropped row. `dense_in_shared`:
    completed Dense rows into the completed shared axis, from which
    `dense_row_of_shared` (each completed shared row's Dense row, or -1) and
    `inserted` (completed Dense rows no source Dense row maps to) follow.
    `dropped_keys` names the first `_DROPPED_LISTED` dropped shared rows.
    """

    dense: _AxisMap
    shared: _AxisMap
    dense_in_shared: _AxisMap
    dense_row_of_shared: np.ndarray
    inserted: np.ndarray
    dropped_keys: list[str]

    @classmethod
    def map(cls, pair: _HybridPair) -> _HybridAxes:
        source, target = pair.dense.source_path, pair.dense.target_path
        n_parent, n_child = pair.dense.parent.n_rows, pair.dense.child.n_rows
        n_shared = pair.child_overflow.n_shared
        dense = _map_axis(dense_component_path(source), dense_component_path(target), n_parent,
                          n_child)
        shared = _map_axis(source, target, pair.parent_overflow.n_shared, n_shared)
        dense_in_shared = _map_axis(dense_component_path(target), target, n_child, n_shared)
        dense_row_of_shared = np.full(n_shared, -1, dtype=np.int64)
        on_shared = dense_in_shared.source_to_target >= 0
        dense_row_of_shared[dense_in_shared.source_to_target[on_shared]] = np.flatnonzero(on_shared)
        inserted = np.ones(n_child, dtype=bool)
        inserted[dense.source_to_target[dense.source_to_target >= 0]] = False
        return cls(dense, shared, dense_in_shared, dense_row_of_shared, inserted,
                   _dropped_keys(source, shared))

    @property
    def ok(self) -> bool:
        """Whether the parts can be compared: a dropped shared row does not stop them."""
        return self.dense.ok and self.shared.order_preserved and self.dense_in_shared.ok

    def completed_rows(self, source_shared: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each source shared row's completed shared row and completed Dense row.

        Both are -1 for a dropped row, and the Dense row is -1 for a row off the
        completed Dense axis.
        """
        shared = self.shared.source_to_target[source_shared]
        dense = np.where(shared >= 0, self.dense_row_of_shared[shared], -1)
        return shared, dense

    def overflow_record(self, *, cpras: bool) -> dict[str, Any]:
        record = self.shared.record(
            len(self.shared.source_to_target), len(self.dense_row_of_shared)
        )
        record["child_dense_rows_unshared"] = self.dense_in_shared.unmapped
        record["child_dense_order_preserved"] = self.dense_in_shared.order_preserved
        record["dropped_cpras" if cpras else "dropped_alids"] = self.dropped_keys
        return record


def _dropped_keys(source_path: Path, shared: _AxisMap) -> list[str]:
    """The keys of the first `_DROPPED_LISTED` unmapped source shared rows."""
    rows = np.flatnonzero(shared.source_to_target < 0)[:_DROPPED_LISTED]
    if not rows.size:
        return []
    with _AxisRows(source_path, len(shared.source_to_target)) as axis:
        return [str(key) for key in axis.keys(rows)]


# --- the comparison ---------------------------------------------------------


class _Sides(NamedTuple):
    dense: dict[str, Any]
    overflow: dict[str, Any]
    crossovers: dict[str, Any]
    #: The root's accounting of what completion left out for an SE above 65,504.
    accounting: dict[str, Any] | None


def _compare_both(
    pair: _HybridPair,
    axes: _HybridAxes,
    geometry: tuple[int, int],
    seed: int,
    n_random: int,
) -> _Sides:
    crossovers, every_analysis, overflow_left_out = _scan_overflows(pair, axes)
    crossover_record, crossovers_left_out = _check_crossovers(pair, crossovers)
    on_inserted = axes.inserted[crossovers.rows]
    child = _CrossoversSetAside(
        pair.child_component, crossovers.rows[on_inserted], crossovers.cols[on_inserted]
    )
    dense, dense_found = _sample_and_compare(
        axes.dense, pair.dense.parent, child, geometry, seed, n_random,
        leaves_out=leaves_out(pair.dense.source, pair.dense.target),
    )
    dense["totals"]["crossover_cells"] = child.set_aside
    exact = np.full(len(dense_found), dense["bands_checked"] == -(-pair.dense.parent.n_rows
                                                                    // geometry[0]))
    # The Dense Component counts its own cells, the crossovers it was not given among
    # them; the root both components (issue #338).
    counters, dense["se_out_of_range"] = se_out_of_range_accounting(
        open_store(dense_component_path(pair.dense.source_path)), pair.child_component,
        dense_found + crossovers_left_out, exact,
    )
    dense["totals"].update(counters)
    root_counters, accounting = se_out_of_range_accounting(
        pair.dense.source, pair.dense.target,
        dense_found + crossovers_left_out + overflow_left_out, exact,
    )
    overflow = _sample_overflow(pair, axes, seed, n_random)
    overflow["all_analyses"] = every_analysis
    return _Sides(dense, overflow, crossover_record, {**accounting, "totals": root_counters})


def _unchecked() -> _Sides:
    """All three parts, with every tally `null`: no cell was inspected, so none is zero.

    `analyses_checked` and `bands_checked` are 0 because nothing was read; the counters,
    the strata and the largest gaps are `null`, a value nobody measured (issue #375).
    `crossovers.n` and `rows` are `null` too, because the crossovers are derived from the
    axes that did not line up.
    """
    overflow = {
        "analyses_checked": 0,
        "analyses": [],
        "analyses_with_mismatch": [],
        "totals": dict.fromkeys((*_OVERFLOW_INFORMATIONAL, *OVERFLOW_FAILING)),
        "max_abs_diff": dict.fromkeys(_DIFF_PLANES),
        "all_analyses": dict.fromkeys(_EVERY_ANALYSIS_FAILING),
    }
    dense = _unsampled_record()
    dense["totals"]["crossover_cells"] = None
    crossovers = {
        "n": None,
        "rows": None,
        "totals": dict.fromkeys(_CROSSOVER_KEYS),
        "max_abs_diff": dict.fromkeys(_DIFF_PLANES),
        "reencoding_max_abs_diff": dict.fromkeys(_DIFF_PLANES),
    }
    dense["se_out_of_range"] = None
    return _Sides(dense, overflow, crossovers, None)


def _failures(record: Mapping[str, Any], axes: _HybridAxes) -> list[str]:
    failures = _axis_failures(axes)
    if not record["analyses"]["identical"]:
        failures.append("analyses_mismatch")
    dense, overflow = record["components"]["dense"], record["components"]["overflow"]
    for prefix, counts, names in (
        ("dense", dense["totals"], FAILING_COUNTERS),
        ("overflow", overflow["totals"], OVERFLOW_FAILING),
        ("overflow", overflow["all_analyses"], _EVERY_ANALYSIS_FAILING),
        ("crossovers", record["crossovers"]["totals"], CROSSOVER_FAILING),
    ):
        failures.extend(f"{prefix}.{name}" for name in names if counts[name])
    accounting = record["se_out_of_range"]
    if accounting is not None:
        failures.extend(
            f"root.{name}" for name in SE_OUT_OF_RANGE_FAILING if accounting["totals"][name]
        )
    return failures


def _axis_failures(axes: _HybridAxes) -> list[str]:
    failures = []
    if axes.dense.unmapped:
        failures.append("dense.parent_rows_unmapped")
    # A dropped shared row is not a failure; an association on one is (`_scan_overflows`).
    for name, axis in (("dense", axes.dense), ("overflow", axes.shared)):
        if not axis.order_preserved:
            failures.append(f"{name}.order_not_preserved")
    if not axes.dense_in_shared.ok:
        failures.append("overflow.child_dense_rows_not_on_shared_axis")
    return failures


# --- every Analysis: crossovers, counts, the partition ----------------------


class _Crossovers(NamedTuple):
    """Every crossover: its completed Dense cell, and the source Overflow's values."""

    rows: np.ndarray
    cols: np.ndarray
    source: _Cells


def _scan_overflows(
    pair: _HybridPair, axes: _HybridAxes
) -> tuple[_Crossovers, dict[str, int], np.ndarray]:
    """Read both Overflows' variant indices once, Analysis by Analysis.

    Each source association is a crossover when its completed shared row is a
    completed Dense row. The completed Overflow must then hold the source's count
    less those, and less the rows completion left out for an SE above 65,504,
    none at a Dense variant, and none marked imputed. Those rows are returned per
    Analysis. Only a source before format 0.2.3 can hold one, so only such a
    source's SEs are read: a later one's are 0 by its format, which `validate`
    holds it to.
    """
    parent, child = pair.parent_overflow, pair.child_overflow
    counts = dict.fromkeys(_EVERY_ANALYSIS_FAILING, 0)
    found: list[tuple[np.ndarray, np.ndarray, _Cells]] = []
    n_analyses = len(parent.offsets) - 1
    left_out = np.zeros(n_analyses, dtype=np.int64)
    read_ses = leaves_out(pair.dense.source, pair.dense.target)
    for analysis in range(n_analyses):
        shared_rows, dense_rows = axes.completed_rows(parent.variant_indices(analysis, "source"))
        counts["associations_on_dropped_rows"] += int((shared_rows < 0).sum())
        crossing = np.flatnonzero(dense_rows >= 0)
        if crossing.size:
            found.append((dense_rows[crossing], np.full(crossing.size, analysis),
                          _values_at(parent.reader, parent.segment(analysis)[0] + crossing)))
        if read_ses:
            lo, _ = parent.segment(analysis)
            kept = np.flatnonzero(dense_rows < 0)
            left_out[analysis] = int(above_the_bound(_values_at(parent.reader, lo + kept)).sum())
        child_indices = child.variant_indices(analysis, "target")
        counts["observed_in_both"] += int((axes.dense_row_of_shared[child_indices] >= 0).sum())
        counts["analyses_count_mismatch"] += int(
            child_indices.size != len(dense_rows) - crossing.size - left_out[analysis]
        )
        counts["imputed_cells"] += _imputed_in(child, analysis)
    return _gather_crossovers(found), counts, left_out


def _values_at(reader: CsrReader, positions: np.ndarray) -> _Cells:
    found = reader.inspect(Cells.positions(positions), expect_spaces=reader.spaces)
    return _Cells(found.z, found.se, found.eaf)


def _imputed_in(overflow: _Overflow, analysis: int) -> int:
    if overflow.imputed is None:
        return 0
    lo, hi = overflow.segment(analysis)
    return int(np.count_nonzero(overflow.imputed[lo:hi]))


def _gather_crossovers(found: list[tuple[np.ndarray, np.ndarray, _Cells]]) -> _Crossovers:
    if not found:
        none = np.empty(0, dtype=np.int64)
        empty = np.empty(0, dtype=np.float32)
        return _Crossovers(none, none, _Cells(empty, empty, empty))
    rows = np.concatenate([rows for rows, _, _ in found]).astype(np.int64)
    cols = np.concatenate([cols for _, cols, _ in found]).astype(np.int64)
    order = np.lexsort((cols, rows))
    source = _Cells(
        *(np.concatenate([getattr(cells, p) for _, _, cells in found])[order] for p in _DIFF_PLANES)
    )
    return _Crossovers(rows[order], cols[order], source)


# --- every crossover against the completed Dense Component ------------------


class _Tally:
    """Counters, and the largest gaps, summed over pieces of one comparison."""

    def __init__(self, keys: tuple[str, ...]) -> None:
        self.totals = dict.fromkeys(keys, 0)
        self.max_abs_diff = dict.fromkeys(_DIFF_PLANES, 0.0)

    def add_planes(self, parent: _Cells, child: _Cells) -> bool:
        """Count each plane's differing cells; whether any differed."""
        differed = False
        for plane in _DIFF_PLANES:
            n, gap = _plane_difference(getattr(parent, plane), getattr(child, plane))
            self.totals[f"{plane}_mismatch"] += n
            self.max_abs_diff[plane] = max(self.max_abs_diff[plane], gap)
            differed = differed or n > 0
        return differed

    def record(self) -> dict[str, Any]:
        return {"totals": self.totals, "max_abs_diff": self.max_abs_diff}


# The crossover counters, which the crossover check and the unchecked record share.
_CROSSOVER_KEYS = (*CROSSOVER_FAILING, "infinite_cells", "se_out_of_range_left_out")


def _crossover_tally() -> _Tally:
    # `infinite_cells` is informational: a crossover is compared as it is, and an
    # infinite value is a value (issue #337).
    return _Tally(_CROSSOVER_KEYS)


def _check_crossovers(
    pair: _HybridPair, crossovers: _Crossovers
) -> tuple[dict[str, Any], np.ndarray]:
    """Compare every crossover with its completed Dense cell, one completed chunk-row at a time.

    A chunk-row is read whole across its Analyses, as a Dense read costs whatever
    it touches. `reencoding_max_abs_diff` is how far the Dense codec moved the
    source values; it is informational, as moving them is what the codec does.

    A crossover whose SE is above 65,504 is one a completion at format 0.2.3 or
    later does not fold (issue #338): its Dense cell is Dense completion's, imputed
    or missing, and must not hold an observed one. Those are returned per Analysis.
    """
    child = pair.dense.child
    codec = _DenseCodec.of(pair.child_component)
    tally, shift = _crossover_tally(), _crossover_tally()
    n_analyses = pair.dense.child.n_analyses
    left_out_by_analysis = np.zeros(n_analyses, dtype=np.int64)
    unfolded = leaves_out(pair.dense.source, pair.dense.target)
    for lo, hi in _runs_by_chunk_row(crossovers.rows, int(inner_chunk_of(child.z_array)[0])):
        rows, cols = crossovers.rows[lo:hi], crossovers.cols[lo:hi]
        source = _Cells(*(getattr(crossovers.source, p)[lo:hi] for p in _DIFF_PLANES))
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        band = child.read(r0, r1)
        assert band.flags is not None  # refused when the pair was opened
        imputed = band.flags[rows - r0, cols]
        found = _Cells(*(getattr(band, p)[rows - r0, cols] for p in _DIFF_PLANES))
        left = above_the_bound(source) if unfolded else np.zeros(len(rows), dtype=bool)
        if left.any():
            left_out_by_analysis += _tally_unfolded(tally, cols, found, imputed, left, n_analyses)
            kept = np.flatnonzero(~left)
            rows, cols, imputed = rows[kept], cols[kept], imputed[kept]
            source, found = _cells_at(source, kept), _cells_at(found, kept)
            if not len(rows):
                continue
        expected = codec.round_trip(rows, cols, source)
        tally.totals["observed_missing_in_child"] += int((~_observed(found)).sum())
        tally.totals["observed_marked_imputed"] += int((imputed != 0).sum())
        tally.totals["infinite_cells"] += count_infinite_cells(source) + count_infinite_cells(found)
        # A crossover is the one kind of cell the Dense part cannot check: it is set
        # aside there (`_CrossoversSetAside`), so the paired-marker rule and the marker
        # payloads are enforced here or nowhere (issue #337, issue #373, spec §15).
        source_markers, found_markers = source.marker_tally(), found.marker_tally()
        tally.totals["z_se_missingness_mismatch"] += (
            source_markers.count(State.PARTIAL) + found_markers.count(State.PARTIAL)
        )
        tally.totals["non_canonical_marker"] += (
            source_markers.count(State.NON_CANONICAL) + found_markers.count(State.NON_CANONICAL)
        )
        tally.add_planes(expected, found)
        shift.add_planes(source, expected)
    return {
        "n": len(crossovers.rows),
        "rows": len(np.unique(crossovers.rows)),
        **tally.record(),
        "reencoding_max_abs_diff": shift.max_abs_diff,
    }, left_out_by_analysis


def _tally_unfolded(
    tally: _Tally,
    cols: np.ndarray,
    found: _Cells,
    imputed: np.ndarray,
    left: np.ndarray,
    n_analyses: int,
) -> np.ndarray:
    """Count the crossovers completion did not fold (`left`), and those whose Dense
    cell is nonetheless observed and unflagged; return them per Analysis."""
    tally.totals["se_out_of_range_left_out"] += int(left.sum())
    tally.totals["left_out_but_observed"] += int(
        (_observed(_cells_at(found, np.flatnonzero(left))) & (imputed[left] == 0)).sum()
    )
    by_analysis: np.ndarray = np.bincount(cols[left], minlength=n_analyses)
    return by_analysis


def _runs_by_chunk_row(rows: np.ndarray, chunk_rows: int) -> Iterator[tuple[int, int]]:
    """`[lo, hi)` runs of the row-sorted `rows` that fall in one chunk-row."""
    if not rows.size:
        return
    chunk = rows // chunk_rows
    starts = np.flatnonzero(np.r_[True, chunk[1:] != chunk[:-1]])
    ends = np.r_[starts[1:], rows.size]
    yield from zip(starts.tolist(), ends.tolist(), strict=True)


class _DenseCodec(NamedTuple):
    """What a completed Dense Component stores for a value: encoded, then decoded.

    The crossover fold writes each value through the Dense Component's
    `AssociationCodec`; this asks the same codec, without writing.
    """

    codec: AssociationCodec
    n_analyses: int

    @classmethod
    def of(cls, component: OpenGWASDBStore) -> _DenseCodec:
        root = component.arrays(mode="r")
        encoding = component.manifest.encoding
        return cls(AssociationCodec.of_component(root, encoding), int(root["z"].shape[1]))

    def round_trip(self, rows: np.ndarray, cols: np.ndarray, values: _Cells) -> _Cells:
        """Each crossover's source value as the Dense Component reads it back.

        A crossover with one of Z and SE missing is one the fold refuses and the
        tally counts (spec §15). It is still compared statistic by statistic: its
        Z as the plane holds it, and its SE beside a stand-in Z. A crossover with
        both missing is a missing cell, and round-trips as one.

        A crossover whose SE is above 65,504 is compared here only where completion
        carried it (`_check_crossovers` sets aside the ones it left out): as a fold
        before format 0.2.3 wrote it, its SE as a `float16` plane holds it and its
        other statistics beside a stand-in SE, since the codec now leaves such an
        association out (issue #338).
        """
        z_gone, se_gone = np.isnan(values.z), np.isnan(values.se)
        z_only, se_only = se_gone & ~z_gone, z_gone & ~se_gone
        big = above_the_bound(values)
        paired = CellValues(
            np.where(z_only, np.nan, np.where(se_only, np.float32(0.0), values.z)),
            np.where(big, np.float32(1.0), values.se),
            values.eaf,
        )
        back = self.codec.round_trip(
            paired,
            Placement.pairs(rows, cols, self.n_analyses),
            where="check-observed-view, a crossover",
        )
        z = np.where(
            z_only,
            StoreCodec(self.codec.plan).quantise_z(values.z),
            np.where(z_gone, np.float32(np.nan), back.z),
        ).astype(np.float32)
        held = StoreCodec(self.codec.plan).float16_se(values.se).astype(np.float32)
        return _Cells(z, np.where(big, held, back.se).astype(np.float32), back.eaf)


class _CrossoversSetAside(_Planes):
    """The completed Dense planes, with the crossover cells on inserted rows read as missing.

    The Dense check counts an observed, unflagged cell on an inserted row as
    `inserted_observed_cells`. A crossover is exactly that, and is compared on
    its own (`_check_crossovers`), so the Dense comparison is handed the
    completed Store without it. `set_aside` counts the cells withheld.
    """

    def __init__(self, store: OpenGWASDBStore, rows: np.ndarray, cols: np.ndarray) -> None:
        super().__init__(store)
        self._rows, self._cols = rows, cols  # sorted by row
        self.set_aside = 0

    def read(self, r0: int, r1: int) -> _Cells:
        cells = super().read(r0, r1)
        lo, hi = np.searchsorted(self._rows, [r0, r1])
        local = (self._rows[lo:hi] - r0, self._cols[lo:hi])
        for plane in (cells.z, cells.se, cells.eaf):
            plane[local] = np.nan
        if cells.codes is not None and cells.flags is not None:
            # A crossover's score goes with its Z and SE: a code on a cell the Dense view now
            # holds missing would be counted a malformed mask there, when it is the crossover
            # check's (`crossovers.observed_marked_imputed`, spec §20.4).
            cells.codes[local] = R2_NONE
            cells.flags[local] = 0
        self.set_aside += int(hi - lo)
        return cells


# --- the sampled Overflow ---------------------------------------------------


def _sample_overflow(
    pair: _HybridPair, axes: _HybridAxes, seed: int, n_random: int
) -> dict[str, Any]:
    """Every association of `n_random` seeded Analyses, matched in both directions."""
    n_analyses = len(pair.parent_overflow.offsets) - 1
    rng = np.random.default_rng(seed)
    chosen = sorted(
        int(a) for a in rng.choice(n_analyses, size=min(n_random, n_analyses), replace=False)
    )
    tally = _Tally((*_OVERFLOW_INFORMATIONAL, *OVERFLOW_FAILING))
    dirty = []
    for analysis in chosen:
        if _compare_analysis(pair, axes, analysis, tally):
            dirty.append(analysis)
    return {
        "analyses_checked": len(chosen),
        "analyses": chosen,
        "analyses_with_mismatch": dirty,
        **tally.record(),
    }


def _compare_analysis(pair: _HybridPair, axes: _HybridAxes, analysis: int, tally: _Tally) -> bool:
    """One Analysis's Overflow, source against completed; whether anything failed.

    Source crossovers are left to `_check_crossovers`, and completed associations
    at a Dense variant to `observed_in_both`, so neither is counted twice.
    """
    parent = _segment(pair.parent_overflow, analysis)
    child = _segment(pair.child_overflow, analysis)
    keys, dense_rows = axes.completed_rows(parent.variant_index)
    crossing = dense_rows >= 0
    # An association on a dropped row is counted over every Analysis
    # (`associations_on_dropped_rows`), so it is not counted again here.
    kept = np.flatnonzero(~crossing & (keys >= 0))
    off_dense = np.flatnonzero(axes.dense_row_of_shared[child.variant_index] < 0)
    p, c = _match(keys[kept], child.variant_index[off_dense])
    p, c = kept[p], off_dense[c]
    # A row the completed Overflow lacks whose SE is above 65,504 is one completion
    # left out (issue #338), which `_scan_overflows` accounts for over every Analysis.
    unmatched = np.setdiff1d(kept, p)
    left_out = 0
    if leaves_out(pair.dense.source, pair.dense.target):
        left_out = int(above_the_bound(_cells_at(parent.cells, unmatched)).sum())
    parent_markers, child_markers = parent.cells.marker_tally(), child.cells.marker_tally()
    counts = {
        "parent_associations": len(keys),
        "crossovers": int(crossing.sum()),
        "child_associations": len(child.variant_index),
        "se_out_of_range_left_out": left_out,
        "observed_missing_in_child": len(kept) - len(p) - left_out,
        "missing_became_observed": len(off_dense) - len(c),
        "z_se_missingness_mismatch": (
            parent_markers.count(State.PARTIAL) + child_markers.count(State.PARTIAL)
        ),
        "non_canonical_marker": (
            parent_markers.count(State.NON_CANONICAL)
            + child_markers.count(State.NON_CANONICAL)
        ),
        # Present-but-infinite cells on both sides: reported, never a failure (issue #337).
        "infinite_cells": count_infinite_cells(parent.cells) + count_infinite_cells(child.cells),
    }
    for key, value in counts.items():
        tally.totals[key] += value
    differed = tally.add_planes(_cells_at(parent.cells, p), _cells_at(child.cells, c))
    return differed or any(counts[name] for name in OVERFLOW_FAILING if name in counts)


class _Segment(NamedTuple):
    variant_index: np.ndarray
    cells: _Cells


def _segment(overflow: _Overflow, analysis: int) -> _Segment:
    found = overflow.reader.inspect(
        Cells.analysis(analysis), expect_spaces=overflow.reader.spaces
    )
    return _Segment(
        np.asarray(found.variant_index, dtype=np.int64), _Cells(found.z, found.se, found.eaf)
    )


def _cells_at(cells: _Cells, index: np.ndarray) -> _Cells:
    return _Cells(cells.z[index], cells.se[index], cells.eaf[index])


def _match(parent: np.ndarray, child: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices pairing equal keys, the k-th occurrence in one with the k-th in the other.

    A writer accepts an Analysis holding one variant twice, so a key alone is not
    an identity; its occurrence rank makes it one.
    """
    _, p, c = np.intersect1d(
        _ranked(parent), _ranked(child), assume_unique=True, return_indices=True
    )
    return p, c


def _ranked(keys: np.ndarray) -> np.ndarray:
    """Each key with its occurrence rank among equal keys, packed into one int64."""
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    rank = np.arange(len(keys)) - np.searchsorted(ordered, ordered, side="left")
    packed = np.empty(len(keys), dtype=np.int64)
    packed[order] = (ordered.astype(np.int64) << 32) | rank
    return packed
