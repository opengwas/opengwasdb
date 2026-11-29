"""Splice: Analyses leave a published Hybrid Store Release, renumbered and proven (ADR 0109).

`opengwasdb splice-release SOURCE DESTINATION --drop ID[,ID...]` writes a **new** Store Release
of the same Store without the named Analyses: physically, with `analysis_index` renumbered and
no tombstone (ADR 0109 ruling 3). This module is the one owner of splice; the add direction
(#522) extends it, and calls the same surgery.

What a drop does, in one staged pass (`splice_release`):

1. **Refuse** before anything is staged (§1, §3; `preflight`, which `--plan` runs and
   stops after): a destination that is the source, lies in it or exists; a source that is
   not a Reference-Completed Hybrid at 0.3.0; a `--drop` id the source does not hold, named
   twice, or one that would leave no Analysis; a drop that switches the ancestry filter's
   fallback; a Rho Matrix it cannot carry; a kept Analysis without its completion counts;
   and every missing or mismatched post-step input: an `--ld-store` for each ancestry the
   source's Clumps mapped and no other, matching the identity they recorded; an
   `--indexed-subset` for each subset the source carries, whose list is the one it recorded
   and whose policy is one.
2. **Fingerprint** the source (`store.fingerprint.release_fingerprint`, §9), before reading it.
3. **Map** (§2): `analysis_map`, old `analysis_index` to new, the kept in their order; and
   `shared_map`, old shared row to new, which leaves out every off-panel variant only dropped
   Analyses observe (§6). Both are monotone integer arrays (`IndexMap`). The Dense row map is
   the identity.
4. **Stage** a reflinked copy of the source (`store.rewrite.copy_release`), leaving out what is
   rebuilt, and rewrite through the maps (§4): Dense columns code for code
   (`carry_columns`), exception tables re-keyed (`rekey_flat_table`, `rekey_ordinal_table`),
   Overflow segments (`carry_segments`) and its per-variant baseline (`scatter_onto_axis`), the
   shared axis and its sidecars (`variants.axis.write_variant_axis`), `dense_to_shared`, the
   Rho Matrix re-packed byte for byte, `completion_quality`, `analyses.tsv` and both manifests
   with a `provenance.lineage` entry (spec §2b).
5. **Rebuild** what is derived, by its owners: `by_variant`, both components' Top-Hit tiers,
   the Top-Hit Counts (ADR 0107), the Clumps, each Indexed Variant Subset, the overview.
6. **Prove** (§8b): every kept Analysis decodes to the source's values, cell for cell, in
   every plane and Overflow segment; every kept Rho pair is the source's bytes; SOURCE's own
   question set, projected through the maps (`answer_reference`), answers the same on both
   releases; every dropped id is refused by the reader, never answered empty; every pruned
   ALID is absent. An index read from SOURCE is read in SOURCE's spaces and its image in
   the new release's (ogquery#13).
   Then `validate`, in full, with the `--ld-store` mapping
   (`store.convert.require_valid_staged_release`). Any failure discards the staging
   directory; the source is never written. Progress goes to stderr: a caller's stdout is
   the report's alone.

`prove_staged` (`--prove-only`) runs step 6 again on a release a splice already wrote, with
no surgery.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.completion.ancestry_filter import imputes_every_analysis
from opengwasdb.encoding.codec import coded_cells_differ, exception_values, write_exact_table
from opengwasdb.layouts.dense.indexed_subsets import flat_column, flat_key, flat_row
from opengwasdb.layouts.dense.rho import packed_pair_index, packed_pairs
from opengwasdb.layouts.hybrid.complete import scatter_onto_axis
from opengwasdb.layouts.hybrid.splice_add import (
    AddedDense,
    AddedOverflow,
    AddRefused,
    AddSide,
    ExceptionShare,
    UnionAxis,
    increment_holds,
    merge_axes,
    merged_entries,
    plan_add,
    recorded_disputes,
    refuse_fallback,
    union_axis,
)
from opengwasdb.layouts.ragged.zarr_csr import analyses_spanning
from opengwasdb.model.analyses import write_analyses
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.convert import (
    installed_commit,
    refuse_destination,
    require_valid_staged_release,
)
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.store.open import INDEX_FILENAME, OpenGWASDBStore, open_store
from opengwasdb.store.rewrite import copy_release, stamp_manifests, write_completion_quality
from opengwasdb.store_reader.analyses import AnalysesTable, read_analyses
from opengwasdb.store_reader.encoding.codec import (
    EafExceptionTable,
    SeExceptionTable,
    SparseExactTable,
    ZOverflowTable,
)
from opengwasdb.store_reader.enums import PrimaryStorageLayout
from opengwasdb.store_reader.guard import (
    ANALYSIS,
    VARIANT,
    CellSpaces,
    IndexSpace,
    ReleaseIdentity,
)
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.layout import ArrayRole, shard_layout
from opengwasdb.store_reader.manifest import release_spaces
from opengwasdb.store_reader.release import release_arrays
from opengwasdb.version import __version__

#: The one `format_version` splice reads and writes (ADR 0109 §9, §11).
SPLICE_FORMAT_VERSION = "0.3.0"

#: What the lineage entry names as the tool (spec §2b).
TOOL = "opengwasdb splice-release"

#: Each exact-value table, by its index array's name: the plane it serves is re-keyed with it.
_EXACT_TABLES: Mapping[str, type[SparseExactTable]] = {
    "z_overflow_index": ZOverflowTable,
    "eaf_exception_index": EafExceptionTable,
    "se_exception_index": SeExceptionTable,
}

#: Entries of a flat-keyed table read at a time while it is re-keyed.
_TABLE_READ = 50_000_000

#: Overflow associations gathered at a time for one output shard.
_SEGMENT_READ = 50_000_000

#: Variants whose Analyses are gathered at a time while the orphans are found.
_ORPHAN_BATCH = 1_000_000

#: A release's derived groups, rebuilt after the surgery, and its `index.sqlite`, rewritten
#: from the source's: the copy leaves them out, so nothing is copied to be deleted.
_REBUILT = (
    "dense/index.sqlite",
    "data.zarr/top_hits",
    "data.zarr/ragged/by_variant",
    "dense/data.zarr/top_hits",
    "dense/data.zarr/rho",
    "dense/data.zarr/indexed_subsets",
)


class SpliceError(Exception):
    """A refusal. An `Exception`, so `OpenGWASDBStore.staging` discards the staging directory."""


class SpliceProofError(SpliceError):
    """The spliced release does not answer as its source does under the maps (§8b).
    `differences` names every one; the message shows the first."""

    def __init__(self, message: str, differences: list[str]) -> None:
        super().__init__(message)
        self.differences = differences


@dataclass(frozen=True)
class SubsetInput:
    """One Indexed Variant Subset's inputs, which the subset does not record (§4): its variant
    list, whose sha256 must be the recorded `input_sha256`, and its overflow-only policy."""

    variant_list: Path
    overflow_only: str


# ── the index maps (§2) ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class IndexMap:
    """Old index -> new, -1 where the index has no image. Monotone on the kept, so a kept
    sequence stays in order and a sorted key stays sorted after it is mapped."""

    old_to_new: np.ndarray

    @classmethod
    def keeping(cls, keep: np.ndarray) -> IndexMap:
        """The map that keeps the `True` entries of `keep`, in order."""
        keep = np.asarray(keep, dtype=bool)
        mapped = np.full(len(keep), -1, dtype=np.int64)
        mapped[keep] = np.arange(int(keep.sum()), dtype=np.int64)
        return cls(mapped)

    @property
    def n_before(self) -> int:
        return len(self.old_to_new)

    @property
    def kept(self) -> np.ndarray:
        """The old indices kept, ascending: new index `i` is old `kept[i]`."""
        return np.flatnonzero(self.old_to_new >= 0)

    @property
    def n_after(self) -> int:
        return int((self.old_to_new >= 0).sum())

    def first_moved(self) -> int:
        """The first new index whose old index differs: every new index before it is its own
        old one, so a column or segment before it is unchanged."""
        kept = self.kept
        moved = np.flatnonzero(kept != np.arange(len(kept)))
        return int(moved[0]) if moved.size else len(kept)


# ── the plan and its refusals (§1, §3) ────────────────────────────────────────


@dataclass(frozen=True)
class SplicePlan:
    """What a splice will do, computed before anything is written (`plan_splice`)."""

    source: Path
    source_release_id: str
    source_fingerprint: dict[str, Any]
    analysis_ids: tuple[str, ...]
    dropped: tuple[str, ...]
    analysis_map: IndexMap
    shared_map: IndexMap
    removed_alids: tuple[str, ...]
    n_dense: int
    #: `n_missing_off_panel` restated from the kept rows, None where SOURCE states none.
    n_missing_off_panel: int | None
    #: The imputed cells the kept Analyses hold, the sum of their
    #: `completion_n_imputed_total` (#362); None where SOURCE's Dense manifest states none.
    n_imputed_held: int | None
    #: The imputation-failed cells the dropped Analyses hold, counted from their own Dense
    #: columns (`_failed_dropped`); None where SOURCE's Dense manifest states no total.
    n_failed_dropped: int | None
    #: The Rho Matrix's Overflow-only Analyses, renumbered; None where SOURCE has no Rho.
    rho_overflow_only: tuple[int, ...] | None
    clumped: bool
    subsets: tuple[str, ...]
    #: What SOURCE's indices are scoped to (ogquery#13): an index read from SOURCE is read
    #: back from SOURCE in these spaces, never in the spliced release's.
    source_spaces: CellSpaces
    #: The spliced shared axis's length: SOURCE's kept rows, and an add's new ones.
    n_variants_after: int = 0
    #: What an add brings (`splice_add.plan_add`); None for a drop.
    add: AddSide | None = None
    #: The Increment's shared rows on the spliced axis (§2); None for a drop.
    increment_map: np.ndarray | None = None
    #: The ALIDs new to the release: rows only the Increment holds.
    added_alids: tuple[str, ...] = ()
    #: Every row whose name or `source_alid` the merge changes, and every SOURCE blank it
    #: kept against an Increment name (§7, §12.3).
    name_changes: tuple[dict[str, Any], ...] = ()
    kept_blanks: tuple[dict[str, Any], ...] = ()
    #: The Increment's completion totals the manifests add to the kept ones.
    increment_counts: Mapping[str, int | None] = field(default_factory=dict)

    @property
    def store_id(self) -> str:
        return self.source_spaces.analysis.identity.store_id

    @property
    def kept_ids(self) -> list[str]:
        return [self.analysis_ids[int(i)] for i in self.analysis_map.kept]

    @property
    def added_ids(self) -> tuple[str, ...]:
        return () if self.add is None else self.add.ids

    @property
    def n_kept(self) -> int:
        return self.analysis_map.n_after

    @property
    def n_analyses_after(self) -> int:
        """The spliced release's Analyses: the kept, then the added (§2)."""
        return self.n_kept + len(self.added_ids)

    @property
    def dropped_only(self) -> tuple[str, ...]:
        """The dropped ids the Increment does not re-add: the only ones a reader of the
        spliced release refuses (§8b)."""
        return tuple(aid for aid in self.dropped if aid not in set(self.added_ids))

    @property
    def new_ids(self) -> list[str]:
        """Every `analysis_id` of the spliced release, by its new `analysis_index`."""
        return [*self.kept_ids, *self.added_ids]

    def phases(self) -> list[dict[str, str]]:
        """The work, phase by phase, in the order `splice_release` runs it."""
        work = _phase_work(self)
        return [{"name": name, "work": work[name]} for name in _PHASES if name in work]

    def as_dict(self) -> dict[str, Any]:
        mapped = self.analysis_map.old_to_new
        return {
            "source": str(self.source),
            "source_release_id": self.source_release_id,
            "source_fingerprint": self.source_fingerprint,
            "increment_release_id": None if self.add is None else self.add.release_id,
            "added": list(self.added_ids),
            "replaced": [] if self.add is None else list(self.add.replaced),
            "dropped": list(self.dropped),
            "analysis_map": {
                aid: (int(mapped[i]) if mapped[i] >= 0 else None)
                for i, aid in enumerate(self.analysis_ids)
            },
            "n_analyses_before": self.analysis_map.n_before,
            "n_analyses_after": self.n_analyses_after,
            "n_variants_before": self.shared_map.n_before,
            "n_variants_after": self.n_variants_after,
            "shared_map": {
                "n_before": self.shared_map.n_before,
                "n_after": self.n_variants_after,
                "n_removed": self.shared_map.n_before - self.shared_map.n_after,
                "n_added": len(self.added_alids),
            },
            "variants_added": list(self.added_alids),
            "variants_removed": list(self.removed_alids),
            "names": {"changed": list(self.name_changes), "kept_blank": list(self.kept_blanks)},
            "phases": self.phases(),
        }


#: Every phase a splice can run, in order (`SplicePlan.phases`).
_PHASES = (
    "copy", "dense", "overflow", "shared_axis", "by_variant", "tables", "rho", "tiers",
    "recount", "clumps", "indexed_subsets", "overview", "proof", "validate",
)


def _phase_work(plan: SplicePlan) -> dict[str, str]:
    """What each phase the plan runs does: a phase SOURCE gives nothing to is left out."""
    amap, smap = plan.analysis_map, plan.shared_map
    n_added = len(plan.added_ids)
    adds = f"; append the Increment's {n_added}, eaf coded under SOURCE's plan" if n_added else ""
    work = {
        "copy": "reflink SOURCE into the staging directory, less what is rewritten",
        "dense": f"carry {amap.n_after} of {amap.n_before} columns of every Dense plane, "
                 f"rewriting from column {amap.first_moved()}{adds}; re-key its exception "
                 "tables",
        "overflow": f"carry {amap.n_after} Overflow segments{adds}, re-key their exception "
                    "tables, move the per-variant arrays through shared_map",
        "shared_axis": f"write the shared axis less {smap.n_before - smap.n_after} rows and "
                       f"with {len(plan.added_alids)} new, every sidecar and dense_to_shared",
        "by_variant": "rebuild the by_variant index",
        "rho": "carry the kept Rho pairs, byte for byte"
               + (f"; estimate the {n_added} added Analyses' pairs" if n_added else ""),
        "tables": "renumber completion_quality and analyses.tsv; stamp both manifests with "
                  "the lineage entry",
        "tiers": "rebuild both components' Top-Hit tiers",
        "recount": "recount the Top-Hit Counts",
        "clumps": "re-clump the 5e-8 tier against the --ld-store mapping",
        "indexed_subsets": f"rebuild {', '.join(plan.subsets)} from each --indexed-subset",
        "overview": "write overview.html",
        "proof": "decode every kept cell against SOURCE's"
                 + (" and every added one against the Increment's" if n_added else "")
                 + "; refuse each dropped id; look up each pruned ALID",
        "validate": "validate the staged release in full, with the --ld-store mapping",
    }
    left_out = {"rho": plan.rho_overflow_only is None, "clumps": not plan.clumped,
                "indexed_subsets": not plan.subsets}
    return {name: does for name, does in work.items() if not left_out.get(name, False)}


def plan_splice(
    source: str | Path,
    *,
    add: str | Path | None = None,
    drop: Sequence[str] = (),
    source_record: Mapping[str, Any] | None = None,
) -> SplicePlan:
    """Check every refusal a splice of `source` meets, and compute its maps (§1, §2, §3).

    Writes nothing. `source_record` is the registry's attestation (§3, §12): an add's
    pins use what SOURCE did not record, and its lineage entry records exactly that (§9).
    A drop builds nothing against SOURCE's Variant Reference, so it uses none of it."""
    path = Path(source).resolve()
    fingerprint = release_fingerprint(path)
    root = _refuse_source(path)
    table = _analyses_in_order(root)
    ids = tuple(row["analysis_id"] for row in table.rows)
    side = None if add is None else _added(root, table, Path(add).resolve(), drop, source_record)
    dropped = _refuse_drop(ids, drop, adding=side is not None)
    keep = ~np.isin(np.array(ids, dtype=object), np.array(dropped, dtype=object))
    if side is None:
        _refuse_fallback_change(table.rows, keep)
    else:
        _as_refusal(refuse_fallback, table.rows, keep, side.table.rows)
    analysis_map = IndexMap.keeping(keep)
    shared_map, removed = _shared_map(root, analysis_map, None if side is None else side.path)
    union = {} if side is None else _union(path, shared_map, side)
    return SplicePlan(
        source=path,
        source_release_id=root.manifest.release_id,
        source_fingerprint=fingerprint,
        analysis_ids=ids,
        dropped=dropped,
        analysis_map=analysis_map,
        shared_map=union.pop("shared_map", shared_map),
        removed_alids=removed,
        n_dense=len(np.load(dense_to_shared_path(path), mmap_mode="r")),
        n_missing_off_panel=_with_added(_missing_off_panel(path, table.rows, keep), side,
                                        "completion_n_missing_total"),
        n_imputed_held=_with_added(_imputed_held(path, table.rows, keep), side,
                                   "completion_n_imputed_total"),
        n_failed_dropped=_failed_dropped(path, ids, np.flatnonzero(~keep)),
        rho_overflow_only=_carried_rho(path, analysis_map),
        clumped=_recorded_ld_stores(root) is not None,
        subsets=tuple(sorted(_held_subsets(path))),
        source_spaces=release_spaces(path),
        n_variants_after=union.pop("n_variants_after", shared_map.n_after),
        add=side,
        **union,
    )


def _as_refusal(check: Any, *args: Any) -> Any:
    """`check(*args)`, its `AddRefused` raised as the `SpliceError` a splice refuses with."""
    try:
        return check(*args)
    except AddRefused as exc:
        raise SpliceError(str(exc)) from exc


def _added(
    root: OpenGWASDBStore, table: AnalysesTable, increment: Path, drop: Sequence[str],
    record: Mapping[str, Any] | None,
) -> AddSide:
    """The Increment, after every refusal it meets before anything is staged: the version
    gate and its panel identity (`_refuse_increment`), then the id rules and the pins
    (`splice_add.plan_add`)."""
    added = _refuse_increment(increment)
    _refuse_unheld(tuple(row["analysis_id"] for row in table.rows), tuple(drop), adding=True)
    side: AddSide = _as_refusal(plan_add, root, table.rows, added, _analyses_in_order(added),
                                drop, record)
    return side


def _union(path: Path, shared_map: IndexMap, side: AddSide) -> dict[str, Any]:
    """The spliced axis after an add (§2), each side's map onto it, and the names at the
    merge (§7), whose refusals are the plan's."""
    union = union_axis(path, shared_map.old_to_new >= 0, side.path)
    merged = _as_refusal(
        lambda: merge_axes(
            path, side.path, union, disputed=recorded_disputes(open_store(side.path)),
            refuse=side.pins.values["rsid_conflict_policy"] == "refuse",
        )
    )
    return {
        "shared_map": IndexMap(union.source_map), "increment_map": union.increment_map,
        "n_variants_after": union.n_after, "added_alids": union.added_alids,
        "name_changes": tuple(merged.changes), "kept_blanks": tuple(merged.kept_blanks),
        "increment_counts": _increment_counts(side),
    }


def _with_added(kept: int | None, side: AddSide | None, column: str) -> int | None:
    """A kept total and, for an add, the Increment's own (`_kept_total`, every row)."""
    if kept is None or side is None:
        return kept
    rows = side.table.rows
    return kept + _kept_total(side.path, rows, np.ones(len(rows), dtype=bool), column, column)


def _increment_counts(side: AddSide) -> dict[str, int | None]:
    """The Increment's own `n_missing_imputation_failed`, which the spliced total adds."""
    completion = _manifest(side.path / "dense" / "manifest.json")["provenance"].get(
        "completion", {}
    )
    return {"n_missing_imputation_failed": completion.get("n_missing_imputation_failed")}


def spliced_spaces(identity: ReleaseIdentity) -> CellSpaces:
    """The spaces of the spliced release, from the identity splice minted for it, never
    from a reader of it: an index the maps carry into it is checked against these."""
    return CellSpaces(IndexSpace(identity, VARIANT), IndexSpace(identity, ANALYSIS))


def _manifest(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _missing_off_panel(
    path: Path, rows: Sequence[Mapping[str, str]], keep: np.ndarray
) -> int | None:
    """The Dense manifest's `n_missing_off_panel` for the kept Analyses: the sum of their
    `completion_n_missing_total`, each of which must be a count. None where the manifest
    states no such count. A blank one is refused, never counted as 0."""
    completion = _manifest(path / "dense" / "manifest.json")["provenance"].get("completion", {})
    if "n_missing_off_panel" not in completion:
        return None
    return _kept_total(path, rows, keep, "completion_n_missing_total", "n_missing_off_panel")


def _imputed_held(
    path: Path, rows: Sequence[Mapping[str, str]], keep: np.ndarray
) -> int | None:
    """The Dense manifest's `n_imputed` for the kept Analyses: the imputed cells each holds,
    its `completion_n_imputed_total` (#362; spec §12). A block's `completion_quality` row is
    its attempts, and one a crossover overwrote is an attempt the release no longer holds,
    so the rows are not summed. None where the manifest states no such count."""
    completion = _manifest(path / "dense" / "manifest.json")["provenance"].get("completion", {})
    if "n_imputed" not in completion:
        return None
    return _kept_total(path, rows, keep, "completion_n_imputed_total", "n_imputed")


def _failed_dropped(path: Path, ids: Sequence[str], dropped: np.ndarray) -> int | None:
    """The imputation-failed cells the `dropped` Analyses hold: on-panel cells their own
    Dense columns hold missing, less the imputed cells completion left out for their SE
    (#338), which are on-panel and missing too. The Dense manifest's
    `n_missing_imputation_failed` is restated as SOURCE's less this (owner's ruling,
    #522): kept columns are carried unchanged and a pruned variant is off-panel, where
    nothing is imputed, so the delta is exact whenever SOURCE's total is. Only the dropped
    columns are read. None where the manifest states no total.

    A dropped Analysis with an *observed* cell left out is refused: such a cell is missing
    in the planes like an imputation-failed one, a crossover's may sit on a panel row, and
    nothing records which, so the delta would be a guess."""
    from ogquery.encoding.planes import DenseZPlane

    from opengwasdb.completion.se_out_of_range import LeftOut

    completion = _manifest(path / "dense" / "manifest.json")["provenance"].get("completion", {})
    if "n_missing_imputation_failed" not in completion:
        return None
    try:
        left_out = LeftOut.from_provenance(completion, len(ids))
    except ValueError as error:
        raise SpliceError(f"{path / 'dense' / 'manifest.json'}: {error}") from error
    unsplit = [ids[int(a)] for a in dropped if left_out.observed[int(a)]]
    if unsplit:
        raise SpliceError(
            f"{', '.join(map(repr, unsplit))} left out observed cells for their SE "
            "(provenance.completion.se_out_of_range): in the planes they are missing like "
            "imputation-failed cells, and nothing records which are on a panel row, so "
            "n_missing_imputation_failed cannot be restated without them"
        )
    group = release_arrays(path / "dense")
    on_panel = np.asarray(group["on_panel"][:]) == 1
    z = DenseZPlane.open(group, open_store(path / "dense").manifest.encoding)
    return sum(
        int(np.isnan(z.column(int(a))[on_panel]).sum()) - int(left_out.imputed[int(a)])
        for a in dropped
    )


def _kept_total(
    path: Path, rows: Sequence[Mapping[str, str]], keep: np.ndarray, column: str, key: str
) -> int:
    """The sum of `column` over the kept rows, each of which must be a count: a blank one
    is refused, never counted as 0."""
    kept = [row for row, k in zip(rows, keep, strict=True) if k]
    uncounted = [row["analysis_id"] for row in kept if not str(row.get(column) or "").isdigit()]
    if uncounted:
        raise SpliceError(
            f"{path / 'analyses.tsv'} gives no {column} for "
            f"{', '.join(map(repr, uncounted))}; the spliced manifest restates "
            f"{key} from the kept Analyses' counts, and a missing one is not 0"
        )
    return sum(int(row[column]) for row in kept)


def _carried_rho(path: Path, analysis_map: IndexMap) -> tuple[int, ...] | None:
    """The kept Overflow-only Analyses of SOURCE's Rho Matrix, renumbered, after refusing
    a matrix splice cannot carry (§4): one estimated under another `grid_n` or `method`,
    which `write_rho_group` would restamp, or one whose `overflow_only` record ogquery's
    reader refuses (`recorded_overflow_only`). None where SOURCE has no Rho."""
    from opengwasdb.layouts.dense.rho import RHO_GRID_N, RHO_METHOD
    from opengwasdb.store_reader.rho import recorded_overflow_only

    group = release_arrays(path / "dense")
    if "rho" not in group:
        return None
    rho = group["rho"]
    attrs = dict(rho.attrs)
    where = path / "dense" / "data.zarr" / "rho"
    if attrs.get("grid_n") != RHO_GRID_N or attrs.get("method") != RHO_METHOD:
        raise SpliceError(
            f"{where} was estimated with grid_n {attrs.get('grid_n')} and method "
            f"{attrs.get('method')!r}, and this package writes {RHO_GRID_N} and "
            f"{RHO_METHOD!r}; its kept pairs cannot be carried under another record"
        )
    try:
        recorded = recorded_overflow_only(rho, analysis_map.n_before, str(where))
    except ValueError as exc:
        raise SpliceError(str(exc)) from exc
    mapped = analysis_map.old_to_new
    return tuple(int(mapped[i]) for i in sorted(recorded) if mapped[i] >= 0)


def _held_subsets(path: Path) -> dict[str, Any]:
    """The Indexed Variant Subsets SOURCE carries, by name."""
    group = release_arrays(path / "dense")
    return dict(group["indexed_subsets"].groups()) if "indexed_subsets" in group else {}


@dataclass(frozen=True)
class SpliceRequest:
    """What a splice is asked to do, as `splice_release` takes it: the Analyses to add or
    drop, the registry's attestation, and the post steps' inputs."""

    drop: Sequence[str] = ()
    add: str | Path | None = None
    source_record: Mapping[str, Any] | None = None
    ld_stores: Mapping[str, str | Path] | None = None
    indexed_subsets: Mapping[str, SubsetInput] | None = None


def preflight(
    source: str | Path, destination: str | Path, request: SpliceRequest
) -> tuple[SplicePlan, PostInputs]:
    """Every refusal a splice meets, before anything is staged, and its plan (§1): a
    destination that is the source, lies in it or exists, then `plan_splice`, then the
    post steps' inputs. `--plan` prints the plan and stops here."""
    source_path, destination_path = Path(source).resolve(), Path(destination).resolve()
    refuse_destination(source_path, destination_path, error=SpliceError, named="DESTINATION")
    plan = plan_splice(
        source_path, add=request.add, drop=request.drop, source_record=request.source_record
    )
    return plan, refuse_post_inputs(source_path, request.ld_stores, request.indexed_subsets)


def _refuse_source(path: Path) -> OpenGWASDBStore:
    """The source, opened, after refusing anything but a Reference-Completed Hybrid whose
    two manifests are both `SPLICE_FORMAT_VERSION` (§1 *Scope*, §9)."""
    if not (path / "manifest.json").is_file():
        raise SpliceError(f"{path}: no manifest.json; this is not a Store Release")
    root = open_store(path)
    manifest = root.manifest
    if manifest.primary_layout is not PrimaryStorageLayout.HYBRID:
        raise SpliceError(
            f"{path} is a {manifest.primary_layout.value} release; splice takes a Hybrid "
            "release only (ADR 0109 §1)"
        )
    if manifest.completion_state.value != "reference_completed":
        raise SpliceError(
            f"{path} is {manifest.completion_state.value}; splice takes a Reference-Completed "
            "Hybrid only (ADR 0109 §1)"
        )
    for component in (root, root.dense_component()):
        version = component.manifest.format_version
        if version != SPLICE_FORMAT_VERSION:
            raise SpliceError(
                f"{component.path / 'manifest.json'}: format_version {version}; splice reads "
                f"and writes {SPLICE_FORMAT_VERSION} only (ADR 0109 §9, §11)"
            )
    return root


def _refuse_increment(path: Path) -> OpenGWASDBStore:
    """The Increment, opened, after the version gate and the refusals any SOURCE meets:
    a Reference-Completed Hybrid at `SPLICE_FORMAT_VERSION` (§1, §11), whose completion
    records the panel it read (Consequences)."""
    for name in ("manifest.json", "dense/manifest.json"):
        manifest = path / name
        version = _manifest(manifest).get("format_version") if manifest.is_file() else None
        if version is not None and version != SPLICE_FORMAT_VERSION:
            raise SpliceError(
                f"{manifest}: the Increment is format_version {version}, and SOURCE is "
                f"{SPLICE_FORMAT_VERSION}: a release never takes an Increment of another "
                "format, whose statistics may be signed for other alleles, a silent sign "
                "error (ADR 0109 §11, #517)"
            )
    root = _refuse_source(path)
    for component in (root, root.dense_component()):
        completion = component.manifest.provenance.get("completion", {})
        if not completion.get("ld_panel_digest"):
            raise SpliceError(
                f"{component.path / 'manifest.json'}: the Increment's completion records no "
                "ld_panel_digest, so the panel it read cannot be pinned to SOURCE's; neither "
                "ld_panel_id nor matching ALIDs or panel EAF stand in for it (ADR 0109 §3, "
                "Consequences)"
            )
    return root


def _analyses_in_order(root: OpenGWASDBStore) -> AnalysesTable:
    """The root's `analyses.tsv`, its rows in `analysis_index` order, which must be 0..n-1."""
    table = read_analyses(root.analyses_path)
    rows = sorted(table.rows, key=lambda row: int(row["analysis_index"]))
    indices = [int(row["analysis_index"]) for row in rows]
    if indices != list(range(len(rows))):
        raise SpliceError(
            f"{root.analyses_path}: analysis_index is not 0..{len(rows) - 1}; a table that "
            "does not number its Analyses is not spliced"
        )
    return AnalysesTable(fieldnames=table.fieldnames, rows=tuple(rows))


def _refuse_drop(
    ids: Sequence[str], drop: Sequence[str], *, adding: bool = False
) -> tuple[str, ...]:
    """The `--drop` ids, after refusing one named twice or not held, and a splice with
    nothing to do or nothing left (§3). An add needs no `--drop`."""
    dropped = tuple(drop)
    if not dropped and not adding:
        raise SpliceError("no --drop id and no --add: there is nothing to splice")
    twice = sorted({aid for aid in dropped if dropped.count(aid) > 1})
    if twice:
        raise SpliceError(f"--drop names {', '.join(twice)} more than once")
    _refuse_unheld(ids, dropped, adding=adding)
    return dropped


def _refuse_unheld(ids: Sequence[str], dropped: tuple[str, ...], *, adding: bool = False) -> None:
    """A `--drop` id SOURCE does not hold is refused; so is dropping every Analysis, unless
    the splice adds (`adding`), where what is left is checked with the Increment."""
    held = set(ids)
    unknown = [aid for aid in dropped if aid not in held]
    if unknown:
        raise SpliceError(
            f"the source does not hold {', '.join(map(repr, unknown))}; a --drop id must be "
            "one of its analysis_ids"
        )
    if len(dropped) == len(ids) and not adding:
        raise SpliceError(
            f"dropping all {len(ids)} Analyses would leave no Analysis; a release holds at "
            "least one"
        )


def _refuse_fallback_change(rows: Sequence[Mapping[str, str]], keep: np.ndarray) -> None:
    """Refuse a drop that switches whether completion imputes every Analysis (§3): a
    rebuild of the kept Analyses would then impute a different set of them."""
    before = imputes_every_analysis(rows)
    after = imputes_every_analysis(row for row, kept in zip(rows, keep, strict=True) if kept)
    if before != after:
        raise SpliceError(
            "the drop switches the ancestry filter's fallback "
            f"({'on' if after else 'off'}): {'none' if after else 'some'} of the kept "
            "Analyses carry assigned_ancestry, so a rebuild of them would impute a different "
            "set of Analyses than the source did (ADR 0109 §3)"
        )


def _shared_map(
    root: OpenGWASDBStore, analysis_map: IndexMap, increment: Path | None = None
) -> tuple[IndexMap, tuple[str, ...]]:
    """`shared_map` after a drop, and the ALIDs it removes: every off-panel row a dropped
    Analysis observes and no kept Analysis does (§6), less any the Increment holds, which
    stays, named by both releases (§7). A Dense row never leaves."""
    ragged = release_arrays(root.path)["ragged"]
    offsets = np.asarray(ragged["offsets"][:], dtype=np.int64)
    dropped = np.flatnonzero(analysis_map.old_to_new < 0)
    candidates = _observed_rows(ragged["variant_index"], offsets, dropped)
    dense_rows = np.load(dense_to_shared_path(root.path), mmap_mode="r")
    candidates = np.setdiff1d(candidates, np.asarray(dense_rows), assume_unique=False)
    pruned = candidates[~_kept_observes(ragged["by_variant"], candidates, analysis_map)]
    with closing(root.variant_axis(aliases=False)) as axis:
        n_shared = int(axis.n_variants)
        found = axis.identity_by_indices(pruned, expect_space=release_spaces(root.path).variant)
        removed = tuple(str(a) for a in found["alid"])
    if increment is not None and removed:
        held = increment_holds(increment, removed)
        pruned, removed = pruned[~held], tuple(a for a, h in zip(removed, held, strict=True)
                                               if not h)
    keep = np.ones(n_shared, dtype=bool)
    keep[pruned] = False
    return IndexMap.keeping(keep), removed


def _observed_rows(variant_index: Any, offsets: np.ndarray, analyses: np.ndarray) -> np.ndarray:
    """The shared rows `analyses`' Overflow segments observe, sorted and unique."""
    parts = [np.empty(0, dtype=np.int64)]
    for a in analyses:
        lo, hi = int(offsets[a]), int(offsets[a + 1])
        for start in range(lo, hi, _SEGMENT_READ):
            parts.append(np.asarray(variant_index[start : min(hi, start + _SEGMENT_READ)]))
    return np.unique(np.concatenate(parts).astype(np.int64))


def _kept_observes(by_variant: Any, rows: np.ndarray, analysis_map: IndexMap) -> np.ndarray:
    """For each of `rows`, whether a kept Analysis has an Overflow association there: read
    from the release's `by_variant` index, each row's Analyses (spec §11.1)."""
    offsets = np.asarray(by_variant["offsets"][:], dtype=np.int64)
    out = np.zeros(len(rows), dtype=bool)
    for lo in range(0, len(rows), _ORPHAN_BATCH):
        batch = rows[lo : lo + _ORPHAN_BATCH]
        starts, counts = offsets[batch], offsets[batch + 1] - offsets[batch]
        at = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
        analyses = np.asarray(by_variant["analysis_index"].get_coordinate_selection(at))
        kept = (analysis_map.old_to_new[analyses] >= 0).astype(np.int64)
        firsts = np.cumsum(counts) - counts
        out[lo : lo + len(batch)] = np.add.reduceat(kept, firsts) > 0 if len(at) else False
    return out


# ── the post steps' inputs: refused before anything is staged (§3, §4) ────────


#: The identity a Clumps group records for each LD Store, compared with the one given.
_LD_IDENTITY_KEYS = (
    "name", "kind", "format_version", "samples_sha256", "provenance_sha256",
    "reference_assembly", "n", "k", "t_far", "t_partner", "near_bp", "far_bp", "r_scale", "r2",
)


@dataclass(frozen=True)
class PostInputs:
    """What the post steps need that the release does not record: the clumping LD Stores
    (None where the source has no Clumps) and each subset's list and policy."""

    ld_stores: dict[str, str] | None
    subsets: dict[str, SubsetInput]


def refuse_post_inputs(
    source: str | Path,
    ld_stores: Mapping[str, str | Path] | None,
    indexed_subsets: Mapping[str, SubsetInput] | None,
) -> PostInputs:
    """Refuse a missing or mismatched `--ld-store` or `--indexed-subset` (§3, §4)."""
    root = open_store(Path(source))
    return PostInputs(
        ld_stores=_clumping_stores(root, {k: str(v) for k, v in (ld_stores or {}).items()}),
        subsets=_subset_inputs(root, dict(indexed_subsets or {})),
    )


def _recorded_ld_stores(root: OpenGWASDBStore) -> dict[str, dict[str, Any]] | None:
    """The `ld_stores` the source's Clumps record, or None where it has no Clumps."""
    manifest = json.loads((root.path / "manifest.json").read_text(encoding="utf-8"))
    if "clumps" not in manifest:
        return None
    tier = release_arrays(root.path / "dense")
    attrs = dict(tier["top_hits"]["p_5e_08"]["clumps"]["default"].attrs)["clumps"]
    return dict(attrs["ld_stores"])


def _clumping_stores(root: OpenGWASDBStore, given: dict[str, str]) -> dict[str, str] | None:
    """The `--ld-store` mapping, once each recorded ancestry has one whose identity is the
    recorded one, and no other ancestry is mapped: a kept row is clumped again against
    exactly what the source's Clumps were (ADR 0106 §4)."""
    from opengwasdb.clumps import close_ld_stores, open_ld_stores

    recorded = _recorded_ld_stores(root)
    if recorded is None:
        if given:
            raise SpliceError(f"--ld-store {', '.join(given)}: the source has no Clumps")
        return None
    missing = sorted(set(recorded) - set(given))
    if missing:
        raise SpliceError(
            f"the source's Clumps were made against an LD Store for {', '.join(missing)}; give "
            + " ".join(f"--ld-store {a}=PATH" for a in missing)
        )
    extra = sorted(set(given) - set(recorded))
    if extra:
        raise SpliceError(
            f"--ld-store {', '.join(extra)}: the source's Clumps mapped no LD Store for it, so "
            "a re-clump with it would not be the source's clumping"
        )
    opened = open_ld_stores(given, reference_assembly=root.manifest.reference_assembly)
    try:
        for ancestry, mapped in opened.items():
            _refuse_other_identity(ancestry, recorded[ancestry], mapped.identity)
    finally:
        close_ld_stores(opened)
    return given


def _refuse_other_identity(
    ancestry: str, recorded: Mapping[str, Any], given: Mapping[str, Any]
) -> None:
    differing = [key for key in _LD_IDENTITY_KEYS if recorded.get(key) != given.get(key)]
    if differing:
        raise SpliceError(
            f"--ld-store {ancestry}={given.get('location')} is not the LD Store the source's "
            f"Clumps recorded for {ancestry}: {', '.join(differing)} differ (ADR 0106 §4)"
        )


def _subset_inputs(root: OpenGWASDBStore, given: dict[str, SubsetInput]) -> dict[str, SubsetInput]:
    """Each subset's input, once every subset the source carries has one whose list is the
    recorded `input_sha256` and whose policy can rebuild it (§4)."""
    from opengwasdb.layouts.dense.indexed_subsets import read_variant_list

    held = _held_subsets(root.path)
    _refuse_unmatched_subsets(sorted(held), sorted(given))
    for name, subset in held.items():
        attrs = dict(subset.attrs)
        _refuse_policy(name, given[name].overflow_only, attrs)
        listed = read_variant_list(given[name].variant_list)
        if listed.sha256 != attrs["input_sha256"]:
            raise SpliceError(
                f"--indexed-subset {name}: {given[name].variant_list} has sha256 "
                f"{listed.sha256}, not the input_sha256 {attrs['input_sha256']} the subset "
                "recorded when it was built"
            )
    return given


def _refuse_policy(name: str, given: str, attrs: Mapping[str, Any]) -> None:
    """Refuse an overflow-only policy that is not one, or that could not have built the
    subset SOURCE holds, naming the subset."""
    from opengwasdb.layouts.dense.indexed_subsets import OverflowOnlyPolicy

    try:
        policy = OverflowOnlyPolicy(given)
    except ValueError as exc:
        raise SpliceError(
            f"--indexed-subset {name}: overflow-only policy {given!r} is not one of "
            f"{', '.join(p.value for p in OverflowOnlyPolicy)}"
        ) from exc
    if policy is OverflowOnlyPolicy.REFUSE and int(attrs.get("overflow_only_count", 0)):
        raise SpliceError(
            f"--indexed-subset {name}: policy refuse, but the subset was built skipping "
            f"{attrs['overflow_only_count']} overflow-only ALIDs, so it was not built so"
        )


def _refuse_unmatched_subsets(held: list[str], given: list[str]) -> None:
    missing = [name for name in held if name not in given]
    if missing:
        raise SpliceError(
            "the source carries Indexed Variant Subset(s) the splice must rebuild; give "
            + " ".join(f"--indexed-subset {n}=LIST,POLICY" for n in missing)
        )
    extra = [name for name in given if name not in held]
    if extra:
        raise SpliceError(f"--indexed-subset {', '.join(extra)}: the source carries no such subset")


# ── the surgery: written for both directions and any Store Encoding (§4, §11) ─


def carry_columns(
    source: Any,
    group: Any,
    name: str,
    columns: np.ndarray,
    *,
    chunk: Sequence[int],
    shard: Sequence[int],
    first_moved: int = 0,
    width: int | None = None,
) -> Any:
    """Write `source[:, columns]` as `group[name]`, code for code, under the recorded
    `chunk`/`shard` layout clipped to the new shape, as `validate` judges it (spec §10a).

    Where the staged array already has that layout it is resized in place, and only the
    shard columns from the one holding `first_moved` on are rewritten: the shards before it
    stay the reflinked source's bytes. Otherwise a fresh array is written whole. `width`,
    for an add, is the new column count: the columns after the carried ones are the
    caller's to write (`splice_add.AddedDense`)."""
    role = store_arrays.role_for_array_path(name)
    if role is None:
        raise SpliceError(f"{name}: no Store array role; splice does not know how to carry it")
    shape = (int(source.shape[0]), len(columns) if width is None else width)
    inner = tuple(min(int(c), d) for c, d in zip(chunk, shape, strict=True))
    shards = shard_layout(
        role, shape, inner_chunk=inner, dense_shard=(int(shard[0]), int(shard[1]))
    )
    target, start = _column_target(source, group, name, role, shape, inner, shards, first_moved)
    if start >= len(columns):
        return target
    lo, hi = int(columns[start]), int(columns[-1]) + 1
    for r0 in range(0, shape[0], shards[0]):
        r1 = min(r0 + shards[0], shape[0])
        band = np.asarray(source[r0:r1, lo:hi])
        target[r0:r1, start : len(columns)] = band[:, columns[start:] - lo]
    return target


def _column_target(
    source: Any, group: Any, name: str, role: Any, shape: tuple[int, int],
    inner: tuple[int, ...], shards: tuple[int, ...], first_moved: int,
) -> tuple[Any, int]:
    """The array `carry_columns` writes into, and the first column it must write."""
    held = group[name] if name in group else None
    if held is not None and tuple(held.chunks) == inner and tuple(held.shards or ()) == shards:
        held.resize(shape)
        return held, first_moved // shards[1] * shards[1]
    target = store_arrays.create_array(
        group, name, role, shape=shape, dtype=source.dtype, fill_value=source.fill_value,
        compressor=store_arrays.compressor_of(source), inner_chunk=inner, shards=shards,
        overwrite=True,
    )
    return target, 0


def rekey_flat_table(
    index: Any, value: Any, n_before: int, analysis_map: IndexMap, n_after: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """A Dense exact-value table re-keyed: a kept key `v·n + a` becomes `v·n′ + A(a)`, a
    dropped column's entries leave (spec §6a). `A` is monotone, so the order holds. `n′`
    is the kept count, or `n_after` where an add appends columns."""
    n_after = analysis_map.n_after if n_after is None else n_after

    def rekey(old: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mapped = analysis_map.old_to_new[flat_column(old, n_before)]
        kept = mapped >= 0
        return flat_key(flat_row(old[kept], n_before), mapped[kept], n_after), kept

    return _rekeyed(index, value, rekey)


def rekey_ordinal_table(
    index: Any, value: Any, offsets: np.ndarray, new_offsets: np.ndarray, analysis_map: IndexMap
) -> tuple[np.ndarray, np.ndarray]:
    """An Overflow exact-value table re-keyed by ordinal (spec §11): an entry of a kept
    segment moves with its segment, a dropped segment's entries leave."""

    def rekey(old: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        segment = np.searchsorted(offsets, old, side="right") - 1
        mapped = analysis_map.old_to_new[segment]
        kept = mapped >= 0
        return new_offsets[mapped[kept]] + (old[kept] - offsets[segment[kept]]), kept

    return _rekeyed(index, value, rekey)


def _rekeyed(index: Any, value: Any, rekey: Any) -> tuple[np.ndarray, np.ndarray]:
    """`index` and `value` streamed through `rekey(old) -> (new keys, kept mask)`, in
    `_TABLE_READ` slices, into one preallocated output: a table is written whole (its one
    shard holds it all), so it is held once, never twice (1.16e9 entries on OGS-00011)."""
    n = int(index.shape[0])
    keys, values = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.float32)
    cursor = 0
    for lo in range(0, n, _TABLE_READ):
        hi = min(lo + _TABLE_READ, n)
        new, kept = rekey(np.asarray(index[lo:hi], dtype=np.int64))
        keys[cursor : cursor + len(new)] = new
        values[cursor : cursor + len(new)] = np.asarray(value[lo:hi], dtype=np.float32)[kept]
        cursor += len(new)
    return keys[:cursor], values[:cursor]


def kept_offsets(offsets: np.ndarray, analysis_map: IndexMap) -> np.ndarray:
    """The CSR offsets of the kept segments, in their new order."""
    kept = analysis_map.kept
    lengths = offsets[kept + 1] - offsets[kept]
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


def carry_segments(
    source: Any, group: Any, name: str, offsets: np.ndarray, analysis_map: IndexMap,
    *, transform: Any = None, length: int | None = None,
) -> Any:
    """Write the kept Overflow segments of the sequence `source` as `group[name]`, in their
    new order, one whole output shard at a time; `transform` maps each value (a
    `variant_index` through `shared_map`), else the codes are carried as stored. `length`,
    for an add, is the new sequence's: what follows the kept segments is the caller's."""
    new_offsets = kept_offsets(offsets, analysis_map)
    total = int(new_offsets[-1])
    target = store_arrays.create_array(
        group, name, ArrayRole.ASSOCIATION_SEQUENCE, shape=(total if length is None else length,),
        dtype=source.dtype, fill_value=source.fill_value,
        compressor=store_arrays.compressor_of(source), overwrite=True,
    )
    step = max(int((target.shards or target.chunks)[0]), 1)
    step *= max(1, _SEGMENT_READ // step)
    for out_lo in range(0, total, step):
        out_hi = min(out_lo + step, total)
        values = _gather_segments(source, offsets, new_offsets, analysis_map, out_lo, out_hi)
        target[out_lo:out_hi] = values if transform is None else transform(values)
    return target


def _gather_segments(
    source: Any, offsets: np.ndarray, new_offsets: np.ndarray, analysis_map: IndexMap,
    out_lo: int, out_hi: int,
) -> np.ndarray:
    """The new sequence's `[out_lo, out_hi)`, read from the kept segments it spans."""
    kept = analysis_map.kept
    parts = []
    for new in analyses_spanning(new_offsets, out_lo, out_hi, len(kept)):
        seg_lo, seg_hi = max(out_lo, int(new_offsets[new])), min(out_hi, int(new_offsets[new + 1]))
        old = int(offsets[kept[new]]) + seg_lo - int(new_offsets[new])
        parts.append(np.asarray(source[old : old + seg_hi - seg_lo]))
    return np.concatenate(parts) if parts else np.empty(0, dtype=source.dtype)


# ── the components, rewritten through the maps ────────────────────────────────


def _splice_dense(
    plan: SplicePlan, source: Path, staged: Path, share: ExceptionShare | None = None
) -> None:
    """The Dense Component's planes (column surgery), exact-value tables (re-keyed) and
    per-Analysis arrays (filtered); an add's columns after the kept (`AddedDense`).
    Per-variant arrays are carried: the Dense axis is fixed by the build's inputs (§2)."""
    src = release_arrays(source / "dense")
    dst = store_arrays.open_group_for_write(staged / "dense" / "data.zarr", "a")
    layout = json.loads((source / "dense" / "manifest.json").read_text(encoding="utf-8"))
    recorded = layout["provenance"]["dense"]
    added = None if plan.add is None else AddedDense(
        plan.add.path, src, open_store(source).manifest.encoding, plan.n_kept,
        plan.n_analyses_after, share or ExceptionShare.none(len(plan.added_ids)),
    )
    for name in sorted(src.array_keys()):
        array = src[name]
        role = store_arrays.role_for_array_path(name)
        if role in (ArrayRole.DENSE_STATISTIC_PLANE,
                    ArrayRole.DENSE_IMPUTED_MASK):
            target = carry_columns(array, dst, name, plan.analysis_map.kept,
                                   chunk=recorded["chunk_shape"], shard=recorded["shard_shape"],
                                   first_moved=plan.analysis_map.first_moved(),
                                   width=plan.n_analyses_after)
            if added is not None:
                added.append(name, target, int(target.shards[0] if target.shards
                                               else target.chunks[0]))
        elif name in _EXACT_TABLES:
            _splice_dense_table(plan, name, src, dst, role, added)
        else:
            _carry_other(name, array, role, dst, plan.analysis_map)


def _splice_dense_table(
    plan: SplicePlan, name: str, src: Any, dst: Any, role: Any, added: AddedDense | None
) -> None:
    """A Dense exact-value table re-keyed onto the spliced grid, with an add's new
    entries merged in key order."""
    kept = rekey_flat_table(src[name], src[_value_name(name)], plan.analysis_map.n_before,
                            plan.analysis_map, n_after=plan.n_analyses_after)
    keys, values = kept if added is None else merged_entries(
        kept, _as_refusal(added.entries, name))
    _write_table(dst, name, keys, values, role)


def _value_name(index_name: str) -> str:
    return _EXACT_TABLES[index_name].value_name


def _write_table(
    group: Any, index_name: str, keys: np.ndarray, values: np.ndarray, role: Any
) -> None:
    """`keys` and `values` are `_rekeyed`'s int64 and float32 buffers, written as they are:
    no copy, so the table is held once (ADR 0109 §13)."""
    write_exact_table(_EXACT_TABLES[index_name](index=keys, value=values), group, role=role)


def _carry_other(name: str, array: Any, role: Any, group: Any, analysis_map: IndexMap) -> None:
    """An array that is neither a plane nor an index table: a per-Analysis one is filtered,
    a value table goes with its index, a per-variant one is carried; anything else is
    refused, never copied unexamined. (`se_coefficients` exists only under a residual
    `se`, into which no add is spliced, §3.)"""
    roles = ArrayRole
    if role is roles.SE_COEFFICIENTS:
        store_arrays.create_array(
            group, name, role, data=np.asarray(array[:])[analysis_map.kept], dtype=array.dtype,
            compressor=store_arrays.compressor_of(array), overwrite=True,
        )
        return
    if name in {t.value_name for t in _EXACT_TABLES.values()}:
        return
    if role in (roles.PER_VARIANT, roles.DENSE_ON_PANEL):
        return
    raise SpliceError(f"dense/data.zarr/{name}: splice does not know how to carry it")


@dataclass(frozen=True)
class _Overflow:
    """One splice's Overflow surgery: SOURCE's CSR, the staged group, the offsets before
    and after, where the kept segments end, and an add's segments (`AddedOverflow`)."""

    plan: SplicePlan
    src: Any
    dst: Any
    offsets: np.ndarray
    new_offsets: np.ndarray
    kept_total: int
    added: AddedOverflow | None


def _splice_overflow(
    plan: SplicePlan, source: Path, staged: Path, share: ExceptionShare | None = None
) -> int:
    """The Overflow CSR (segment surgery), an add's segments after the kept, and its
    tables and per-variant baseline (§4); returns its association count."""
    src = release_arrays(source)["ragged"]
    dst = store_arrays.open_group_for_write(staged / "data.zarr" / "ragged", "a")
    offsets = np.asarray(src["offsets"][:], dtype=np.int64)
    new_offsets = kept_offsets(offsets, plan.analysis_map)
    added = None if plan.add is None or plan.increment_map is None else AddedOverflow(
        plan.add.path, open_store(source).manifest.encoding, plan.increment_map, plan.n_kept,
        share or ExceptionShare.none(len(plan.added_ids)),
    )
    surgery = _Overflow(plan, src, dst, offsets,
                        new_offsets if added is None else added.offsets_after(new_offsets),
                        int(new_offsets[-1]), added)
    for name in sorted(src.array_keys(), key=_overflow_order):
        _splice_overflow_array(surgery, name)
    total = int(surgery.new_offsets[-1])
    dst.attrs.update({"n_analyses": plan.n_analyses_after, "n_associations": total})
    return total


def _overflow_order(name: str) -> tuple[int, str]:
    """The order the Overflow's arrays are written in: `offsets`, `variant_index`, then
    the per-variant baseline (a row's holders are read from the spliced `variant_index`),
    the other sequences (an added `eaf` is coded against that baseline), then the tables
    (an added `eaf`'s exceptions are its coding's)."""
    role = store_arrays.role_for_array_path(f"ragged/{name}")
    rank = {"offsets": 0, "variant_index": 1}.get(name)
    if rank is None:
        ranks = {ArrayRole.RAGGED_PER_VARIANT: 2, ArrayRole.ASSOCIATION_SEQUENCE: 3}
        rank = ranks.get(role, 4 if name in _EXACT_TABLES else 5) if role is not None else 5
    return rank, name


def _splice_overflow_array(surgery: _Overflow, name: str) -> None:
    roles = ArrayRole
    plan, array = surgery.plan, surgery.src[name]
    role = store_arrays.role_for_array_path(f"ragged/{name}")
    if name == "offsets":
        store_arrays.create_array(
            surgery.dst, name, ArrayRole.ASSOCIATION_OFFSETS, data=surgery.new_offsets,
            dtype=array.dtype, compressor=store_arrays.compressor_of(array), overwrite=True,
        )
    elif role is roles.ASSOCIATION_SEQUENCE:
        _splice_sequence(surgery, name, array)
    elif name in _EXACT_TABLES:
        keys, values = rekey_ordinal_table(array, surgery.src[_value_name(name)],
                                           surgery.offsets, surgery.new_offsets,
                                           plan.analysis_map)
        if surgery.added is not None:
            more = _as_refusal(surgery.added.entries, name, surgery.kept_total)
            keys, values = np.concatenate([keys, more[0]]), np.concatenate([values, more[1]])
        _write_table(surgery.dst, name, keys, values, role)
    elif role is roles.RAGGED_PER_VARIANT:
        _remap_overflow_per_variant(surgery, name, array, role)
    else:
        _carry_other(name, array, role, surgery.dst, plan.analysis_map)


def _splice_sequence(surgery: _Overflow, name: str, array: Any) -> None:
    """One association sequence: the kept segments in their new order, `variant_index`
    through `shared_map`; then an add's, coded under SOURCE's plan."""
    mapped = surgery.plan.shared_map.old_to_new
    transform = (lambda v: mapped[v].astype(array.dtype)) if name == "variant_index" else None
    target = carry_segments(array, surgery.dst, name, surgery.offsets, surgery.plan.analysis_map,
                            transform=transform, length=int(surgery.new_offsets[-1]))
    if surgery.added is not None:
        baseline = (np.asarray(surgery.dst["eaf_baseline"][:], dtype=np.float32)
                    if "eaf_baseline" in surgery.dst else None)
        target[surgery.kept_total:] = surgery.added.values(
            name, surgery.kept_total, baseline).astype(array.dtype)


def _remap_overflow_per_variant(surgery: _Overflow, name: str, array: Any, role: Any) -> None:
    """A per-shared-row Overflow array moved through `shared_map`; a row left with no
    Overflow association takes NaN in the baseline, as a build leaves it, and an add's
    rows SOURCE left without one take the Increment's (§4)."""
    plan = surgery.plan
    smap = plan.shared_map
    values = scatter_onto_axis(np.asarray(array[:]), smap.old_to_new, plan.n_variants_after,
                               np.nan)
    if name == "eaf_baseline":
        held = np.asarray(surgery.dst["variant_index"][:])
        kept_rows = np.unique(held[: surgery.kept_total])
        if surgery.added is not None:
            values = surgery.added.baseline(values, kept_rows)
        else:
            observed = np.zeros(plan.n_variants_after, dtype=bool)
            observed[kept_rows] = True
            values[~observed] = np.nan
    store_arrays.create_array(
        surgery.dst, name, role, data=values.astype(array.dtype), dtype=array.dtype,
        compressor=store_arrays.compressor_of(array), overwrite=True,
    )


def _write_shared_axis(plan: SplicePlan, source: Path, staged: Path) -> None:
    """The shared axis less the pruned rows, and with an add's new ones, every sidecar
    written by the axis's one writer, and `dense_to_shared` moved through `shared_map`
    (§4). A drop changes no name: each kept row keeps its rsID and `source_alid`; an add
    names each row by §7's table (`splice_add.merge_axes`)."""
    from opengwasdb.variants.axis import write_variant_axis
    from opengwasdb.variants.normalise import CanonicalVariant

    mapped = plan.shared_map.old_to_new
    if plan.add is not None:
        _write_union_axis(plan, staged)
        dense_to_shared = np.load(dense_to_shared_path(source))
        np.save(dense_to_shared_path(staged),
                mapped[dense_to_shared].astype(dense_to_shared.dtype))
        return
    variants: list[CanonicalVariant] = []
    rsids: dict[str, str] = {}
    source_alids: list[str | None] = []
    with closing(open_store(source).variant_axis(aliases=False)) as axis:
        for record in axis.records():
            if mapped[record.variant_index] < 0:
                continue
            variants.append(CanonicalVariant(record.chromosome, record.position,
                                             record.effect_allele, record.other_allele))
            if record.rsid:
                rsids[record.alid] = record.rsid
            source_alids.append(record.source_alid)
    if len(variants) != plan.shared_map.n_after:
        raise SpliceError(f"{source}: the shared axis read {len(variants)} kept rows, the map "
                          f"{plan.shared_map.n_after}")
    write_variant_axis(staged, variants, rsids, source_alids)
    dense_to_shared = np.load(dense_to_shared_path(source))
    np.save(dense_to_shared_path(staged), mapped[dense_to_shared].astype(dense_to_shared.dtype))


def _write_union_axis(plan: SplicePlan, staged: Path) -> None:
    """The union axis, named at the merge (§7); its changes are the plan's, refused or
    listed before anything was staged, and must come out the same."""
    from opengwasdb.variants.axis import write_variant_axis

    assert plan.add is not None and plan.increment_map is not None
    union = UnionAxis(plan.shared_map.old_to_new, plan.increment_map, plan.n_variants_after,
                      plan.added_alids)
    merged = _as_refusal(lambda: merge_axes(
        plan.source, plan.add.path, union, disputed=recorded_disputes(open_store(plan.add.path)),
        refuse=plan.add.pins.values["rsid_conflict_policy"] == "refuse",
    ))
    if tuple(merged.changes) != plan.name_changes:
        raise SpliceError("the names at the merge differ from the plan's; nothing is written "
                          "that the plan did not list")
    write_variant_axis(staged, merged.variants, merged.rsids, merged.source_alids)


def _splice_rho(plan: SplicePlan, source: Path, staged: Path) -> None:
    """The Rho Matrix's kept pairs, re-packed byte for byte, never re-estimated (§4), with
    its kept Overflow-only Analyses renumbered (`plan_splice` refused one it cannot carry);
    an add's pairs estimated from the spliced planes at the matrix's thinned rows and
    appended, its Overflow-only Analyses recorded (`rho.estimate_added_pairs`)."""
    from opengwasdb.layouts.dense.rho import write_rho_group

    if plan.rho_overflow_only is None:
        return
    rho = release_arrays(source / "dense")["rho"]
    attrs = dict(rho.attrs)
    pairs = kept_pairs(plan.analysis_map)
    thinned = np.asarray(rho["variant_index"][:])
    values, n_null = np.asarray(rho["rho"][:])[pairs], np.asarray(rho["n_null"][:])[pairs]
    overflow_only = list(plan.rho_overflow_only)
    if plan.add is not None:
        new, new_n, alone = _added_pairs(plan, staged, thinned, attrs)
        values = np.concatenate([values.astype(np.float64), new])
        n_null = np.concatenate([n_null.astype(np.int64), new_n])
        overflow_only += [i for i in alone if i >= plan.n_kept]
    write_rho_group(
        staged / "dense", values, n_null, thinned,
        z_thresh=attrs["z_thresh"], min_nulls=attrs["min_nulls"], window_bp=attrs["window_bp"],
        n_analyses=plan.n_analyses_after, overflow_only=overflow_only,
    )


def _added_pairs(
    plan: SplicePlan, staged: Path, thinned: np.ndarray, attrs: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The pairs an added Analysis is in, estimated from the spliced planes."""
    from opengwasdb.layouts.dense.rho import estimate_added_pairs

    return estimate_added_pairs(staged, thinned, plan.n_kept, z_thresh=attrs["z_thresh"],
                                min_nulls=attrs["min_nulls"])


def kept_pairs(analysis_map: IndexMap) -> np.ndarray:
    """The packed positions of the kept pairs, in the new triangle's order (`rho.py`'s
    `packed_pairs` and `packed_pair_index`)."""
    kept = analysis_map.kept.astype(np.int64)
    rows, cols = packed_pairs(len(kept))
    return packed_pair_index(kept[rows], kept[cols])


def _splice_quality(plan: SplicePlan, staged: Path) -> None:
    """Write the staged release's `index.sqlite`: the source's `completion_quality`, read
    through the Store Reader, with the dropped rows removed and the kept renumbered (§4),
    by the rewrite's writer (`write_completion_quality`). The copy left the file out.
    A row is a block's attempts (#362), so no count is restated from the rows."""
    schema, rows = _quality_rows(plan.source)
    added_rows: list[tuple[Any, ...]] = []
    if plan.add is not None:
        added_schema, added_rows = _quality_rows(plan.add.path)
        if added_schema != schema:
            raise SpliceError(f"{plan.add.path}: its completion_quality schema is not SOURCE's")
    mapped = plan.analysis_map.old_to_new

    def renumber(columns: list[str], rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
        at = columns.index("analysis_index")
        kept = [(*row[:at], int(mapped[row[at]]), *row[at + 1 :])
                for row in rows if mapped[row[at]] >= 0]
        return kept + [(*row[:at], plan.n_kept + int(row[at]), *row[at + 1 :])
                       for row in added_rows]

    write_completion_quality(staged / "dense" / INDEX_FILENAME, schema, rows, edit=renumber)


def _quality_rows(release: Path) -> tuple[list[str], list[tuple[Any, ...]]]:
    """A release's `completion_quality`, read through the Store Reader; refused where it
    holds none, as a Reference-Completed release does."""
    from opengwasdb.index.release_index import ReleaseIndex

    with ReleaseIndex(release / "dense") as index:
        schema, rows = index.completion_quality_copy()
    if not schema:
        raise SpliceError(
            f"{release / 'dense' / INDEX_FILENAME} holds no completion_quality, which a "
            "Reference-Completed release holds; its counts cannot be restated"
        )
    return schema, rows


def _splice_analyses(plan: SplicePlan, staged: Path) -> AnalysesTable:
    """`analyses.tsv` with the kept rows renumbered and an add's rows after them, each with
    its own EAF-orientation evidence (§3); counts are recounted later (§4). A column
    SOURCE carries and the Increment does not is left blank for its post step to fill."""
    table = _analyses_in_order(open_store(plan.source))
    added = () if plan.add is None else plan.add.table.rows
    held = [table.rows[int(old)] for old in plan.analysis_map.kept] + list(added)
    rows = []
    for new, source_row in enumerate(held):
        row = {name: source_row.get(name, "") for name in table.fieldnames}
        row["analysis_index"] = str(new)
        rows.append(row)
    kept = AnalysesTable(fieldnames=table.fieldnames, rows=tuple(rows))
    write_analyses(staged / "analyses.tsv", kept)
    return kept


# ── the manifests and the lineage entry (§4, §9) ─────────────────────────────


def lineage_entry(plan: SplicePlan, *, reason: str | None, at: str) -> dict[str, Any]:
    """The `provenance.lineage` entry a splice appends (spec §2b). `source_record` holds
    only the attested facts the splice used (§9): a drop uses none (§12)."""
    return {
        "source_release_id": plan.source_release_id,
        "source_fingerprint": plan.source_fingerprint,
        "increment_release_id": None if plan.add is None else plan.add.release_id,
        "added": list(plan.added_ids),
        "dropped": list(plan.dropped),
        "n_analyses_before": plan.analysis_map.n_before,
        "n_analyses_after": plan.n_analyses_after,
        "source_record": None if plan.add is None else plan.add.pins.lineage_record(),
        "reason": reason,
        "at": at,
        "tool": TOOL,
        "opengwasdb_version": __version__,
        "opengwasdb_git_hash": installed_commit(),
    }


@dataclass(frozen=True)
class _Counts:
    """The new release's counts that its manifests restate."""

    n_overflow: int
    missing_off_panel: int | None
    imputed: int | None
    failed_dropped: int | None
    #: The Increment's own `n_missing_imputation_failed` (an add), else 0.
    failed_added: Any = 0


def _stamp_manifests(
    plan: SplicePlan, staged: Path, release_id: str, entry: dict[str, Any], counts: _Counts
) -> None:
    """Both manifests, by the rewrite's stamper (`stamp_manifests`): the new `release_id`
    and `created_at`, the counts recomputed, the per-Analysis provenance lists filtered,
    and the lineage entry appended (§4, §9)."""
    kept_ids = set(plan.kept_ids)

    def edit(path: Path, data: dict[str, Any]) -> None:
        provenance = _kept_provenance(data.get("provenance", {}), plan, kept_ids)
        if plan.add is not None:
            provenance = _added_provenance(provenance, plan, path.relative_to(staged))
        provenance["n_analyses"] = plan.n_analyses_after
        provenance["lineage"] = [*provenance.get("lineage", []), entry]
        _unknown_dispute_count(provenance)
        if path == staged / "manifest.json":
            _root_counts(provenance, plan, counts)
        else:
            _dense_counts(provenance, counts)
        data["provenance"] = provenance

    stamp_manifests(staged, release_id, entry["at"], edit)


#: Provenance blocks whose lists are indexed by `analysis_index`, not keyed by id: the
#: crossover's overwritten attempts (#362) among them.
_INDEXED_BLOCKS = frozenset({"se_out_of_range", "crossover_overwritten"})


def _kept_provenance(value: Any, plan: SplicePlan, kept_ids: set[str], key: str = "") -> Any:
    """`value` with every per-Analysis list filtered to the kept: a list of records keyed by
    `analysis_id`, and the lists of `_INDEXED_BLOCKS`, indexed by `analysis_index`."""
    if isinstance(value, dict):
        return _kept_block(value, plan, kept_ids, key)
    if _per_analysis_records(value):
        return [item for item in value if item["analysis_id"] in kept_ids]
    return value


def _kept_block(value: dict[str, Any], plan: SplicePlan, kept_ids: set[str], key: str) -> Any:
    if key in _INDEXED_BLOCKS:
        return {k: _indexed(v, plan) for k, v in value.items()}
    return {k: _kept_provenance(v, plan, kept_ids, k) for k, v in value.items()}


def _per_analysis_records(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(
        isinstance(item, dict) and "analysis_id" in item for item in value
    )


def _indexed(values: Any, plan: SplicePlan) -> list[Any]:
    if not isinstance(values, list) or len(values) != plan.analysis_map.n_before:
        raise SpliceError(
            f"a per-Analysis provenance list holds {values!r:.80} for "
            f"{plan.analysis_map.n_before} Analyses; it is not filtered by guesswork"
        )
    return [values[int(i)] for i in plan.analysis_map.kept]


def _unknown_dispute_count(provenance: dict[str, Any]) -> None:
    """`rsid_disputes.n_keys` is null after a splice, a drop included: a count of one
    build's disputed keys, which no merge of builds' records restates (spec §2c)."""
    from opengwasdb.layouts.hybrid.increment import BUILD_INPUTS

    disputes = provenance.get(BUILD_INPUTS, {}).get("rsid_disputes")
    if isinstance(disputes, dict):
        disputes["n_keys"] = None


def _added_provenance(provenance: dict[str, Any], plan: SplicePlan, name: Path) -> dict[str, Any]:
    """`provenance` (SOURCE's, filtered to the kept) with the Increment's per-Analysis
    entries appended (§4), and the variants either build recorded a dispute reaching
    (§7): a later splice withholds a name at them too."""
    from opengwasdb.layouts.hybrid.increment import BUILD_INPUTS
    from opengwasdb.layouts.hybrid.splice_add import Membership, appended_provenance

    assert plan.add is not None
    theirs = _manifest(plan.add.path / name).get("provenance", {})
    verified = theirs.get("eaf_orientation") or {}
    out: dict[str, Any] = _as_refusal(lambda: appended_provenance(
        provenance, theirs, Membership(tuple(plan.kept_ids), plan.added_ids),
        orientation={key: verified[key] for key in ("method", "reference_id") if key in verified},
    ))
    inputs = out.get(BUILD_INPUTS)
    if isinstance(inputs, dict) and isinstance(inputs.get("rsid_disputes"), dict):
        alids = {*inputs["rsid_disputes"].get("alids", ()),
                 *theirs.get(BUILD_INPUTS, {}).get("rsid_disputes", {}).get("alids", ())}
        inputs["rsid_disputes"] = {"n_keys": None, "alids": sorted(alids)}
    return out


def _root_counts(provenance: dict[str, Any], plan: SplicePlan, counts: _Counts) -> None:
    provenance["n_variants"] = plan.n_variants_after
    hybrid = provenance["hybrid"]
    hybrid["n_off_panel"] = plan.n_variants_after - plan.n_dense
    hybrid["n_overflow_associations"] = counts.n_overflow
    by_variant = provenance.get("ragged", {}).get("by_variant")
    if by_variant is not None:
        by_variant.update({"n_axis": plan.n_variants_after, "n_rows": counts.n_overflow})
    completion = provenance.get("completion", {})
    if "n_imputed_dense" in completion:
        if counts.imputed is None:
            raise SpliceError(
                "the root manifest states n_imputed_dense and the Dense manifest no n_imputed: "
                "the kept Analyses' imputed cells are restated from one, never guessed"
            )
        completion["n_imputed_dense"] = counts.imputed


def _dense_counts(provenance: dict[str, Any], counts: _Counts) -> None:
    completion = provenance.get("completion", {})
    for key, value in (
        ("n_imputed", counts.imputed),
        ("n_missing_off_panel", counts.missing_off_panel),
    ):
        if key in completion:
            completion[key] = value
    if "n_missing_imputation_failed" in completion:
        completion["n_missing_imputation_failed"] = _less_failed(
            completion["n_missing_imputation_failed"], counts.failed_dropped
        ) + _added_failed(counts.failed_added)


def _added_failed(total: Any) -> int:
    """The Increment's `n_missing_imputation_failed`, which the spliced total adds; one
    that is not a count is refused, never taken as 0."""
    if not isinstance(total, int) or isinstance(total, bool):
        raise SpliceError(
            f"the Increment's n_missing_imputation_failed is {total!r}: the spliced release "
            "adds it to SOURCE's, and it may not be guessed"
        )
    return total


def _less_failed(total: Any, dropped: int | None) -> int:
    """SOURCE's `n_missing_imputation_failed` less the dropped Analyses' (`_failed_dropped`);
    a total that is not a count, or one the dropped columns exceed, is refused."""
    if dropped is None or not isinstance(total, int) or isinstance(total, bool):
        raise SpliceError(
            f"n_missing_imputation_failed is {total!r}: the spliced release restates it as "
            "SOURCE's count less the dropped Analyses', and neither may be guessed"
        )
    if dropped > total:
        raise SpliceError(
            f"the dropped Analyses hold {dropped:,} imputation-failed cells, more than "
            f"SOURCE's n_missing_imputation_failed ({total:,}): SOURCE's count is wrong"
        )
    return total - dropped


# ── the post steps, each by its owner (§4) ────────────────────────────────────


def _rebuild_tiers(staged: Path, n_workers: int) -> None:
    from opengwasdb.layouts.dense.top_hits import build_top_hit_indexes
    from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes

    build_top_hit_indexes(staged / "dense", n_workers=n_workers)
    build_ragged_top_hit_indexes(staged, n_workers=n_workers)


def _rebuild_subsets(staged: Path, subsets: Mapping[str, SubsetInput], assembly: str) -> None:
    from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset

    for name, subset in sorted(subsets.items()):
        build_indexed_subset(staged, name, subset.variant_list, reference_assembly=assembly,
                             overflow_only=subset.overflow_only)


# ── the proof (§8b) ───────────────────────────────────────────────────────────


def prove_splice(plan: SplicePlan, staged: Path, identity: ReleaseIdentity) -> dict[str, Any]:
    """The splice proof (§8b): the spliced axis held to SOURCE's first (`_require_axis`),
    then the cell proof, the dropped-id and pruned-ALID probes, and the answer proof;
    raises `SpliceProofError` naming every difference of them all. `identity` is the
    spliced release's, as splice minted it. Returns the counts."""
    _require_axis(plan, staged, identity)
    found: list[str] = []
    cells = _prove_dense(plan, staged, found)
    found.extend(_prove_overflow(plan, staged, spliced_spaces(identity)))
    if plan.add is not None:
        cells += _prove_added_dense(plan, staged, found)
        found.extend(_prove_added_overflow(plan, staged, spliced_spaces(identity)))
    found.extend(_prove_rho(plan, staged))
    found.extend(_prove_names(plan, staged))
    found.extend(_probe_dropped_and_pruned(plan, staged))
    answers, differences = _answer_proof(plan, staged, identity)
    found.extend(differences)
    _refuse_differences(found)
    return {
        "kept_analyses": plan.n_kept,
        "added_analyses": len(plan.added_ids),
        "dense_cells": cells,
        "refused_ids": list(plan.dropped_only),
        "pruned_variants_absent": len(plan.removed_alids),
        "answer_proof": answers,
    }


def _refuse_differences(found: list[str]) -> None:
    if found:
        raise SpliceProofError(
            f"the spliced release differs from its source under the maps in {len(found)} "
            f"place(s); first: {found[0]}", found,
        )


def _probe_dropped_and_pruned(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Each dropped id refused as unknown, never answered empty; each pruned ALID absent
    from the spliced axis, in one vectorised lookup (§8b)."""
    from opengwasdb.store.query_digests import present_alids, refused_analysis_ids

    refused = refused_analysis_ids(staged, list(plan.dropped_only))
    yield from (f"{aid}: answered, not refused" for aid in plan.dropped_only
                if aid not in refused)
    present = present_alids(staged, list(plan.removed_alids))
    yield from (f"{alid}: pruned, but present" for alid in present)


#: Pruned ALIDs asked as PheWAS questions, in a deterministic spread (§8b).
PRUNED_ASKED = 20


def answer_reference(plan: SplicePlan, identity: ReleaseIdentity) -> Any:
    """SOURCE's own question set (`ogquery.digests.reference_of`), its index maps put
    through the splice's (§8b): each kept `analysis_id` at its `analysis_map` image and
    each kept ALID at its `shared_map` image, in the spliced release's spaces. A dropped id
    is not among the spread's (the probes refuse it), and a spread of the pruned ALIDs joins
    the ALID probes, which SOURCE projected and the spliced release must both answer empty."""
    from dataclasses import replace

    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import reference_of

    with query_store(plan.source) as q:
        own = reference_of(q)
    dropped = set(plan.dropped)
    spaces = spliced_spaces(identity)
    return replace(
        own,
        analyses=_through(own.analyses, plan.analysis_map),
        variants=_through(own.variants, plan.shared_map),
        ids=[a for a in own.ids if a not in dropped],
        probed=[*own.probed, *(alid for alid in _pruned_spread(plan) if alid not in own.probed)],
        variant_space=spaces.variant,
        analysis_space=spaces.analysis,
    )


def _through(indices: Mapping[str, int], index_map: IndexMap) -> dict[str, int]:
    """Each key's index put through `index_map`, the keys it leaves out dropped."""
    mapped = index_map.old_to_new
    return {key: int(mapped[i]) for key, i in indices.items() if mapped[i] >= 0}


def _pruned_spread(plan: Any) -> list[str]:
    """`PRUNED_ASKED` of the pruned ALIDs at positions spread evenly over the whole list,
    both ends included, in order; all of them where there are no more."""
    return _spread_of(list(plan.removed_alids))


def _spread_of(alids: list[str]) -> list[str]:
    """`PRUNED_ASKED` of `alids` at positions spread evenly over the whole list, both
    ends included, in order: the pruned ALIDs a drop asks, the new ones an add asks."""
    if not alids:
        return []
    at = np.unique(np.linspace(0, len(alids) - 1, min(len(alids), PRUNED_ASKED)).round())
    return [alids[int(i)] for i in at]


def _answer_proof(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity
) -> tuple[dict[str, Any], list[str]]:
    """The answer proof (§8b, part 2), on an axis `_require_axis` has held to SOURCE's:
    SOURCE and the spliced release asked SOURCE's question set, each answer projected
    before any limit (`ogquery.digests.projected_arrays`) and compared as decoded arrays
    (`array_differences`). Exactly, `eaf` included: no encoding plan is re-derived, so
    every kept code is carried byte for byte (ADR 0109 §13). Names apart: a kept variant's
    must be SOURCE's except at the rows the merge listed, in the state it listed (§7). The
    Clump counts are left to validation. An add's Analyses are asked the Increment's
    questions (`_added_answer_proof`). Its counts, and every difference."""
    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import array_differences, projected_arrays

    reference = answer_reference(plan, identity)
    want = projected_arrays(plan.source, reference, query=query_store)
    got = projected_arrays(staged, reference, query=query_store)
    differences = [d for d in array_differences(want, got) if not d.startswith("names/")]
    differences += _name_differences(want, got, plan)
    asked = sum(len(answers) for section, answers in want.items() if section != "names")
    counts: dict[str, Any] = {
        "questions": asked,
        "differences": len(differences),
        "pruned_alids_asked": len(set(reference.probed) & set(plan.removed_alids)),
    }
    if plan.add is not None:
        counts["added"], added = _added_answer_proof(plan, staged, identity)
        differences += added
        counts["differences"] = len(differences)
    return counts, differences


def _name_differences(
    want: Mapping[str, Any], got: Mapping[str, Any], plan: SplicePlan
) -> list[str]:
    """Each asked variant whose name or `source_alid` is not SOURCE's, unless the merge
    listed that change and the spliced release holds what it listed (§7, §8b)."""
    listed = {(change["alid"], change["field"]): change["after"] for change in plan.name_changes}
    found: list[str] = []
    for key, columns in want.get("names", {}).items():
        section, name = key.split("/", 1)
        alids = want[section][name].get("alid")
        theirs = got.get("names", {}).get(key, {})
        for column, values in columns.items():
            found.extend(_column_names(key, column, alids, values, theirs.get(column), listed))
    return found


def _column_names(
    key: str, column: str, alids: Any, values: Any, held: Any,
    listed: Mapping[tuple[str, str], Any],
) -> list[str]:
    """One name column's rows that are not SOURCE's and that the merge did not list."""
    if not _comparable(alids, values, held):
        return [f"names/{key}/{column}: not comparable row for row"]
    if not len(values):
        return []
    return [
        f"names/{key}/{column}: {alid} is {after!r}, SOURCE's {before!r}, and the merge "
        "listed no such change"
        for alid, before, after in zip(alids, values, held, strict=True)
        if before != after and listed.get((alid, column), before) != after
    ]


def _comparable(alids: Any, values: Any, held: Any) -> bool:
    """Whether a name column can be held to SOURCE's row for row: as long, and keyed by
    ALID wherever it has a row."""
    return held is not None and len(held) == len(values) and (alids is not None
                                                              or not len(values))


def _added_answer_proof(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity
) -> tuple[dict[str, Any], list[str]]:
    """The added and replaced Analyses asked the Increment's question set, every added id
    and a spread of the new variants among them, projected into the spliced numbering:
    the spliced release must answer as the Increment does, `eaf` within half the
    release's step in logit (§5, D2), never as SOURCE did. Names are judged by the
    merge (§7), not here. The tolerance is ogquery 0.8's `eaf_logit_tolerance`, the
    Increment's `eaf` being exact; `eaf_tolerance` is in frequency units, and is never
    given a logit bound (ADR 0109 §13)."""
    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import array_differences, projected_arrays

    reference = _added_reference(plan, identity)
    assert plan.add is not None
    want = projected_arrays(plan.add.path, reference, query=query_store)
    got = projected_arrays(staged, reference, query=query_store)
    delta, rho = _half_step(plan.source), max(_rounding(want), _rounding(got))
    differences = [
        f"added: {d}" for d in array_differences(want, got, eaf_logit_tolerance=delta + rho)
        if not d.startswith(_NOT_THE_INCREMENTS)
    ]
    asked = sum(len(answers) for section, answers in want.items() if section != "names")
    return {"questions": asked, "differences": len(differences), "eaf_delta": delta,
            "eaf_rounding": rho,
            "new_alids_asked": len(set(reference.probed) & set(plan.added_alids))}, differences


def _rounding(answers: Mapping[str, Any]) -> float:
    """ρ: the largest rounding allowance of any `eaf` an answer decoded to `float32`, its
    own local spacing in logit (`codec.exact_eaf_allowance`). The answer proof's
    tolerance is D2's δ plus ρ: a decoded frequency is the coded logit rounded to
    `float32`, which the cell proof compares without rounding (§5, #522)."""
    from opengwasdb.encoding.codec import exact_eaf_allowance

    found = [0.0]
    for values in _answered_eaf(answers):
        allowance = exact_eaf_allowance(values)
        found.append(float(allowance.max()) if allowance.size else 0.0)
    return max(found)


def _answered_eaf(answers: Mapping[str, Any]) -> Iterator[np.ndarray]:
    """Every floating `eaf` array among projected answers."""
    for section, questions in answers.items():
        if section == "names" or not isinstance(questions, Mapping):
            continue
        for answer in questions.values():
            values = answer.get("eaf") if isinstance(answer, Mapping) else None
            if values is not None and np.asarray(values).dtype.kind == "f":
                yield np.asarray(values)


#: The answers an added Analysis's are not held to the Increment's in (§8b): names, which
#: the merge decides (§7); Rho, whose added pairs cross the two releases, so no Increment
#: answer exists, and are recomputed by the cell proof instead; and the Indexed Variant
#: Subsets, which the Increment does not carry, whose planes are re-keyed copies of the
#: proven grid that `validate`'s subset rules judge.
_NOT_THE_INCREMENTS = ("names/", "rho/", "indexed_subsets/")


def _added_reference(plan: SplicePlan, identity: ReleaseIdentity) -> Any:
    """The Increment's own question set (`reference_of`), its maps put through the
    splice's: each added id at `n_kept` plus its Increment index, each of its ALIDs at its
    image on the spliced axis, in the spliced release's spaces; every added id asked, and
    a spread of the new variants joining the ALID probes (§8b)."""
    from dataclasses import replace

    from opengwasdb.query import query_store
    from opengwasdb.store.query_digests import reference_of

    assert plan.add is not None and plan.increment_map is not None
    with query_store(plan.add.path) as q:
        own = reference_of(q)
    spaces = spliced_spaces(identity)
    spread = _spread_of(list(plan.added_alids))
    return replace(
        own,
        analyses={aid: plan.n_kept + int(i) for aid, i in own.analyses.items()},
        variants=_through(own.variants, IndexMap(plan.increment_map)),
        ids=list(plan.added_ids),
        probed=[*own.probed, *(alid for alid in spread if alid not in own.probed)],
        variant_space=spaces.variant,
        analysis_space=spaces.analysis,
    )


#: Shared-axis rows compared at a time by `_axis_differences`.
_AXIS_BATCH = 1_000_000


def _require_axis(plan: SplicePlan, staged: Path, identity: ReleaseIdentity) -> None:
    """Refuse, before anything opens the spliced release for a query, a shared axis that
    is not SOURCE's under `shared_map`, naming the first row that differs. The projection
    keeps only SOURCE's keys, so an ALID only the spliced axis holds, with no association,
    would otherwise answer no question and pass unseen; and a release whose axis and
    arrays disagree would be refused on open, masking which row (ADR 0109 §2, §13)."""
    found = _axis_difference(plan, staged, identity)
    if found is not None:
        raise SpliceProofError(
            f"the spliced release's shared axis is not SOURCE's under shared_map: {found}",
            [found],
        )


def _axis_difference(
    plan: SplicePlan, staged: Path, identity: ReleaseIdentity
) -> str | None:
    """The first row where the spliced axis's ALID is not its preimage's, SOURCE's under
    `shared_map` and, after an add, the Increment's under its map, or where either holds
    none; None where every row agrees. The length is the ALIDs the spliced sidecar holds,
    which must be the plan's; each release is read in its own space, `_AXIS_BATCH` rows at
    a time. The maps between them reach every spliced row (§2)."""
    spliced_space = spliced_spaces(identity).variant
    sides = [(plan.source, plan.shared_map.old_to_new, plan.source_spaces.variant)]
    if plan.add is not None and plan.increment_map is not None:
        sides.append((plan.add.path, plan.increment_map, release_spaces(plan.add.path).variant))
    with closing(open_store(staged).variant_axis(aliases=False)) as spliced:
        n_held, n_wanted = _sidecar_rows(spliced.alid_index, staged), plan.n_variants_after
        if n_held != n_wanted:
            return (f"shared axis: row {min(n_held, n_wanted)} is where they part: the spliced "
                    f"sidecar holds {n_held} ALIDs, the plan's axis {n_wanted}")
        for path, image, space in sides:
            found = _side_difference(spliced.alid_index, spliced_space, path, image, space)
            if found is not None:
                return found
    return None


def _side_difference(
    spliced: Any, spliced_space: Any, path: Path, image: np.ndarray, space: Any
) -> str | None:
    """The first of `path`'s rows whose image on the spliced axis holds another ALID."""
    held = np.flatnonzero(image >= 0)
    with closing(open_store(path).variant_axis(aliases=False)) as side:
        for lo in range(0, len(held), _AXIS_BATCH):
            rows = held[lo : lo + _AXIS_BATCH]
            want = list(side.alid_index.alids(rows, expect_space=space))
            got = list(spliced.alids(image[rows], expect_space=spliced_space))
            row = _first_misnamed(rows, got, want)
            if row is not None:
                return (f"shared axis: row {int(image[rows[row]])} is {got[row]!r}, "
                        f"{path.name}'s {want[row]!r} under its map")
    return None


def _sidecar_rows(index: Any, release: Path) -> int:
    """The ALIDs the release's 0.3.0 ALID sidecar holds; any other index is refused."""
    from opengwasdb.store_reader.alid_sidecar import AlidSidecar

    if not isinstance(index, AlidSidecar):
        raise SpliceError(f"{release}: its shared axis has no ALID sidecar to hold to SOURCE's")
    return int(index.n_rows)


def _first_misnamed(
    targets: np.ndarray, got: list[str | None], want: list[str | None]
) -> int | None:
    """The first position whose ALID `got` is not `want`'s, at SOURCE row `targets[i]`;
    a missing ALID on either side differs (`ogquery.hybrid.misnamed_panel_rows`)."""
    from opengwasdb.store_reader.hybrid import misnamed_panel_rows

    pairs = zip(np.asarray(targets).tolist(), want, strict=True)
    first = next(misnamed_panel_rows(np.asarray(targets), got, pairs), None)
    return None if first is None else int(first[0])


def prove_answers(plan: SplicePlan, staged: Path, identity: ReleaseIdentity) -> dict[str, Any]:
    """The answer proof alone (`_answer_proof`), on an axis held to SOURCE's first
    (`_require_axis`), refusing any difference."""
    _require_axis(plan, staged, identity)
    answers, differences = _answer_proof(plan, staged, identity)
    _refuse_differences(differences)
    return answers


def _decoded_planes(release: Path) -> dict[str, Any]:
    from ogquery.encoding.planes import DenseEafPlane, DenseSePlane, DenseZPlane

    store = open_store(release / "dense")
    group = release_arrays(release / "dense")
    encoding = store.manifest.encoding
    # `eaf` with or without a physical plane: an imputed cell reads the panel's EAF
    # (`eaf_reference`) either way, and that is an answer the splice must keep (§8b).
    return {
        "z": DenseZPlane.open(group, encoding), "se": DenseSePlane.open(group, encoding),
        "eaf": DenseEafPlane.open(group, encoding), "imputed": group["imputed"],
    }


def _prove_dense(plan: SplicePlan, staged: Path, found: list[str]) -> int:
    """Every kept column of every Dense plane decodes to the source's, band by band."""
    source, spliced = _decoded_planes(plan.source), _decoded_planes(staged)
    kept = plan.analysis_map.kept
    n_rows, rows = int(source["imputed"].shape[0]), int(source["imputed"].shards[0] or 1)
    cells = 0
    for r0 in range(0, n_rows, rows):
        r1 = min(r0 + rows, n_rows)
        for name in source:
            want = _band(source[name], r0, r1)[:, kept]
            got = _band(spliced[name], r0, r1)[:, : len(kept)]
            if not _same(want, got):
                found.append(f"Dense {name}, rows {r0}-{r1}: {_first_cell(want, got, plan)}")
        cells += (r1 - r0) * len(kept)
    return cells


def _band(plane: Any, r0: int, r1: int) -> np.ndarray:
    return np.asarray(plane.band(r0, r1) if hasattr(plane, "band") else plane[r0:r1])


def _same(want: np.ndarray, got: np.ndarray) -> bool:
    return want.shape == got.shape and want.tobytes() == got.tobytes()


def _first_cell(want: np.ndarray, got: np.ndarray, plan: SplicePlan) -> str:
    """The first cell whose stored bytes differ, named by its Analysis and row."""
    if want.shape != got.shape or want.dtype != got.dtype:
        return f"shape {got.shape} {got.dtype}, the source's kept {want.shape} {want.dtype}"
    as_bits = f"u{want.dtype.itemsize}"
    row, col = (int(x) for x in np.argwhere(want.view(as_bits) != got.view(as_bits))[0])
    return (f"{plan.kept_ids[col]} at row {row}: {got[row, col]!r}, the source's "
            f"{want[row, col]!r}")


def _prove_overflow(plan: SplicePlan, staged: Path, spaces: CellSpaces) -> Iterator[str]:
    """Every kept Overflow segment reads as the source's, through the Store Reader's
    association reader, its variants through `shared_map`. An old index is read in
    SOURCE's spaces and its image in the spliced release's (`spaces`), so a reader of
    the wrong release refuses rather than answers (ogquery#13)."""
    from ogquery.associations.cells import Cells

    source, spliced = _overflow_reader(plan.source), _overflow_reader(staged)
    mapped = plan.shared_map.old_to_new
    for new, old in enumerate(plan.analysis_map.kept):
        want = source.read(Cells.analysis(int(old)), expect_spaces=plan.source_spaces)
        got = spliced.read(Cells.analysis(new), expect_spaces=spaces)
        aid = plan.analysis_ids[int(old)]
        vi = mapped[np.asarray(want.variant_index)].astype(np.asarray(got.variant_index).dtype)
        if not _same(vi, np.asarray(got.variant_index)):
            yield f"Overflow variant_index of {aid}: its segment differs from the source's"
        for name in ("z", "se", "eaf", "status"):
            if not _same(np.asarray(getattr(want, name)), np.asarray(getattr(got, name))):
                yield f"Overflow {name} of {aid}: its segment differs from the source's"


def _overflow_reader(release: Path) -> Any:
    """A Hybrid's Overflow, read as the query facade reads it: observed by construction,
    so with no imputed mask (ADR 0026)."""
    from ogquery.associations.csr import CsrReader

    return CsrReader.open(
        release, open_store(release).manifest.encoding,
        source=f"Ragged Overflow of {release}", requires_mask=False,
    )


def _prove_names(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Every spliced row's rsID and `source_alid` against §7's result, from each
    release's own record and the Increment's withholding list, not from the merge that
    wrote them: a row only one release holds keeps that release's; a row both hold keeps
    SOURCE's name unless the Increment names it otherwise or its dispute reached it, then
    is blank, and keeps SOURCE's blank; a `source_alid` the two disagree on is none."""
    expected = _expected_names(plan)
    with closing(open_store(staged).variant_axis(aliases=False)) as axis:
        for record in axis.records():
            want = expected[record.variant_index]
            got = (record.rsid or "", record.source_alid or None)
            if got != want:
                yield (f"names: {record.alid} holds {got}, and §7 gives {want} from "
                       "SOURCE's, the Increment's and its withholding list")


def _expected_names(plan: SplicePlan) -> list[tuple[str, str | None]]:
    """§7's `(rsID, source_alid)` for each spliced row (`_prove_names`)."""
    sides: list[list[Any]] = [[None, None] for _ in range(plan.n_variants_after)]
    maps = [(plan.source, plan.shared_map.old_to_new)]
    if plan.add is not None and plan.increment_map is not None:
        maps.append((plan.add.path, plan.increment_map))
    for side, (path, image) in enumerate(maps):
        for row, held in _named_rows(path, image):
            sides[row][side] = held
    withheld = set() if plan.add is None else recorded_disputes(open_store(plan.add.path))
    return [_section_7(theirs, mine, withheld) for theirs, mine in sides]


def _named_rows(path: Path, image: np.ndarray) -> Iterator[tuple[int, tuple[str, str, Any]]]:
    """Each row of `path`'s axis with an image: where, and its ALID, name, source_alid."""
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        for record in axis.records():
            if image[record.variant_index] >= 0:
                yield int(image[record.variant_index]), (
                    record.alid, record.rsid or "", record.source_alid or None)


def _section_7(theirs: Any, mine: Any, withheld: AbstractSet[str]) -> tuple[str, Any]:
    if theirs is None or mine is None:
        _, name, source_alid = theirs if theirs is not None else mine
        return name, source_alid
    return _kept_name(theirs[0], theirs[1], mine[1], withheld), (
        theirs[2] if theirs[2] == mine[2] else None)


def _kept_name(alid: str, before: str, offered: str, withheld: AbstractSet[str]) -> str:
    """SOURCE's name where the Increment names it the same, or leaves it blank and no
    dispute of its reached it; blank otherwise, and a SOURCE blank stays blank (§7)."""
    keeps = offered == before or (not offered and alid not in withheld)
    return before if before and keeps else ""


def _prove_rho(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Every kept pair is SOURCE's bytes; every pair an added Analysis is in is what the
    estimator gives again from the spliced planes, since no Increment answer exists to
    compare such a pair with (§8b)."""
    group = release_arrays(plan.source / "dense")
    if "rho" not in group:
        return
    spliced = release_arrays(staged / "dense")["rho"]
    pairs = kept_pairs(plan.analysis_map)
    held = {name: np.asarray(spliced[name][:]) for name in ("rho", "n_null")}
    for name in ("rho", "n_null"):
        want = np.asarray(group["rho"][name][:])[pairs]
        if not _same(want, held[name][: len(pairs)]):
            yield f"Rho {name}: the kept pairs are not the source's bytes"
    if plan.add is not None:
        rest = {name: values[len(pairs):] for name, values in held.items()}
        yield from _prove_added_pairs(plan, staged, group["rho"], spliced, rest)


#: The Rho settings a spliced matrix must keep from SOURCE's (§4): its added pairs are
#: estimated, and proven, under SOURCE's, never under what the staged release says.
_RHO_SETTINGS = ("z_thresh", "min_nulls", "window_bp", "grid_n", "method", "observed_only")


def _prove_added_pairs(
    plan: SplicePlan, staged: Path, source: Any, spliced: Any, held: Mapping[str, np.ndarray]
) -> Iterator[str]:
    """An added Analysis's pairs, recomputed with SOURCE's recorded settings at SOURCE's
    thinned rows; a staged matrix whose settings or rows are not SOURCE's is refused."""
    theirs, mine = dict(source.attrs), dict(spliced.attrs)
    differing = [key for key in _RHO_SETTINGS if theirs.get(key) != mine.get(key)]
    thinned = np.asarray(source["variant_index"][:])
    if not _same(thinned, np.asarray(spliced["variant_index"][:])):
        differing.append("variant_index")
    if differing:
        yield f"Rho settings: the spliced matrix's {', '.join(differing)} are not SOURCE's"
        return
    rho, n_null, _ = _added_pairs(plan, staged, thinned, theirs)
    again = {"rho": rho.astype(held["rho"].dtype), "n_null": n_null.astype(held["n_null"].dtype)}
    for name, values in again.items():
        if not _same(values, held[name]):
            yield f"Rho {name}: an added Analysis's pairs are not the estimator's again"


def _prove_added_dense(plan: SplicePlan, staged: Path, found: list[str]) -> int:
    """Every added column of every Dense plane holds the Increment's: `z`, `se` and
    `imputed` exactly, `eaf` coded from the Increment's exact value, its code within 0.5
    of the coder's quotient in float64 (`codec.coded_cells_differ`), never compared as
    decoded `float32` frequencies (§8b)."""
    assert plan.add is not None
    increment, spliced = _decoded_planes(plan.add.path), _decoded_planes(staged)
    eaf = _AddedEaf.dense(plan, staged)
    n_rows = int(increment["imputed"].shape[0])
    rows = int(increment["imputed"].shards[0] or 1)
    for r0 in range(0, n_rows, rows):
        r1 = min(r0 + rows, n_rows)
        for name in increment:
            got = _band(spliced[name], r0, r1)[:, plan.n_kept :]
            want = _band(increment[name], r0, r1)
            bad = eaf.differs(r0, r1) if name == "eaf" else _bytes_differ(want, got)
            if bad.any():
                row, col = (int(x) for x in np.argwhere(bad)[0])
                found.append(f"Dense {name} of added {plan.added_ids[col]} at row {r0 + row}: "
                             f"{got[row, col]!r}, the Increment's {want[row, col]!r}")
    return n_rows * len(plan.added_ids)


@dataclass(frozen=True)
class _AddedEaf:
    """An added Analysis's `eaf` as the spliced release stores it, beside the exact
    `float32` values the Increment holds (§5, §8b)."""

    codes: Any
    values: Any
    baseline: np.ndarray | None
    exceptions: tuple[np.ndarray, np.ndarray]
    encoding: Any
    n_kept: int
    n_after: int

    @classmethod
    def dense(cls, plan: SplicePlan, staged: Path) -> _AddedEaf:
        assert plan.add is not None
        group, held = release_arrays(staged / "dense"), release_arrays(plan.add.path / "dense")
        return cls(
            codes=group["eaf"] if "eaf" in group else None,
            values=held["eaf"] if "eaf" in held else None,
            baseline=(np.asarray(group["eaf_baseline"][:], np.float32)
                      if "eaf_baseline" in group else None),
            exceptions=_table(group, "eaf_exception_index"),
            encoding=open_store(staged).manifest.encoding, n_kept=plan.n_kept,
            n_after=plan.n_analyses_after,
        )

    def differs(self, r0: int, r1: int) -> np.ndarray:
        """The added cells of rows `[r0, r1)` that do not hold the Increment's value."""
        n_added = self.n_after - self.n_kept
        values = (np.asarray(self.values[r0:r1], np.float32) if self.values is not None
                  else np.full((r1 - r0, n_added), np.nan, np.float32))
        if self.codes is None:
            return np.asarray(np.isfinite(values))
        codes = np.asarray(self.codes[r0:r1, self.n_kept :])
        if not self.encoding.eaf.is_residual:
            return _bytes_differ(values, codes.astype(np.float32))
        rows = np.arange(r0, r1, dtype=np.int64)[:, None]
        keys = rows * self.n_after + self.n_kept + np.arange(n_added, dtype=np.int64)[None, :]
        assert self.baseline is not None
        return coded_cells_differ(
            values, codes, np.broadcast_to(self.baseline[r0:r1, None], codes.shape),
            float(self.encoding.eaf.step), exception_values(*self.exceptions, keys),
        )


def _table(group: Any, index_name: str) -> tuple[np.ndarray, np.ndarray]:
    """An exact-value table's index and values; empty where the group holds none."""
    if index_name not in group:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    return (np.asarray(group[index_name][:], np.int64),
            np.asarray(group[index_name.replace("_index", "_value")][:], np.float32))


def _prove_added_overflow(plan: SplicePlan, staged: Path, spaces: CellSpaces) -> Iterator[str]:
    """Every added Overflow segment reads as the Increment's, its variants through the
    Increment's map: `z`, `se` and the status exactly, `eaf` coded from the Increment's
    exact value (`codec.coded_cells_differ`, §8b)."""
    from ogquery.associations.cells import Cells

    assert plan.add is not None and plan.increment_map is not None
    increment, spliced = _overflow_reader(plan.add.path), _overflow_reader(staged)
    own = release_spaces(plan.add.path)
    for j, aid in enumerate(plan.added_ids):
        want = increment.read(Cells.analysis(j), expect_spaces=own)
        got = spliced.read(Cells.analysis(plan.n_kept + j), expect_spaces=spaces)
        vi = plan.increment_map[np.asarray(want.variant_index)]
        held = np.asarray(got.variant_index)
        if not _same(vi.astype(held.dtype), held):
            yield f"Overflow variant_index of added {aid}: not the Increment's segment"
            continue
        for name in ("z", "se", "status"):
            if _bytes_differ(np.asarray(getattr(want, name)), np.asarray(getattr(got, name))).any():
                yield f"Overflow {name} of added {aid}: its segment differs from the Increment's"
    yield from _added_overflow_eaf(plan, staged)


def _added_overflow_eaf(plan: SplicePlan, staged: Path) -> Iterator[str]:
    """Each added segment's stored `eaf` against the Increment's exact values."""
    assert plan.add is not None
    group, held = release_arrays(staged)["ragged"], release_arrays(plan.add.path)["ragged"]
    encoding = open_store(staged).manifest.encoding
    if "eaf" not in group:
        if "eaf" in held and np.isfinite(np.asarray(held["eaf"][:], np.float32)).any():
            yield "Overflow eaf: the Increment's frequencies are not held"
        return
    offsets = np.asarray(group["offsets"][:], np.int64)
    first = int(offsets[plan.n_kept])
    codes = np.asarray(group["eaf"][first:])
    values = (np.asarray(held["eaf"][:], np.float32) if "eaf" in held
              else np.full(len(codes), np.nan, np.float32))
    if not encoding.eaf.is_residual:
        bad = _bytes_differ(values, codes.astype(np.float32))
    else:
        variants = np.asarray(group["variant_index"][first:], np.int64)
        baseline = np.asarray(group["eaf_baseline"][:], np.float32)[variants]
        exceptions = exception_values(*_table(group, "eaf_exception_index"),
                                      first + np.arange(len(codes), dtype=np.int64))
        bad = coded_cells_differ(values, codes, baseline, float(encoding.eaf.step), exceptions)
    for ordinal in np.flatnonzero(bad)[:1]:
        segment = int(np.searchsorted(offsets, first + ordinal, side="right") - 1)
        yield (f"Overflow eaf of added {plan.added_ids[segment - plan.n_kept]} at ordinal "
               f"{first + int(ordinal)}: not coded from the Increment's value")


def _half_step(source: Path) -> float:
    """Half the release's `eaf` step in logit (§5); 0 for an exact plane."""
    eaf = open_store(source).manifest.encoding.eaf
    return float(eaf.step) / 2.0 if eaf.is_residual else 0.0


def _bytes_differ(want: np.ndarray, got: np.ndarray) -> np.ndarray:
    """Each cell whose stored bytes differ; every cell, where the shapes do."""
    if want.shape != got.shape or want.dtype != got.dtype:
        return np.ones(np.broadcast_shapes(want.shape, got.shape) if want.ndim == got.ndim
                       else want.shape, dtype=bool)
    bits = f"u{want.dtype.itemsize}"
    return np.asarray(want.view(bits) != got.view(bits))


# ── the operation ─────────────────────────────────────────────────────────────


@dataclass
class SpliceRun:
    """What one splice did: the published path and the report the registry records (§12)."""

    destination: Path
    report: dict[str, Any] = field(default_factory=dict)


class _Phases:
    """Each phase's wall time, logged to stderr as it ends (stdout is the report's alone)
    and kept for the report beside the work the plan gave it."""

    def __init__(self, plan: SplicePlan) -> None:
        self.planned = {phase["name"]: phase for phase in plan.phases()}
        self.run: list[dict[str, Any]] = []

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if name not in self.planned:
            raise SpliceError(f"phase {name!r} is not in the plan; the plan is the work")
        started = time.perf_counter()
        yield
        seconds = round(time.perf_counter() - started, 3)
        self.run.append({**self.planned[name], "seconds": seconds})
        print(f"  {name}: {seconds:.1f}s", file=sys.stderr, flush=True)


def splice_release(
    source: str | Path,
    destination: str | Path,
    *,
    add: str | Path | None = None,
    drop: Sequence[str] = (),
    source_record: Mapping[str, Any] | None = None,
    ld_stores: Mapping[str, str | Path] | None = None,
    indexed_subsets: Mapping[str, SubsetInput] | None = None,
    reason: str | None = None,
    n_workers: int = 1,
) -> SpliceRun:
    """Write the release `source` less `drop` to `destination` (module docstring)."""
    started = time.perf_counter()
    destination_path = Path(destination).resolve()
    plan, inputs = preflight(source, destination_path, SpliceRequest(
        drop=drop, add=add, source_record=source_record, ld_stores=ld_stores,
        indexed_subsets=indexed_subsets,
    ))
    phases = _Phases(plan)
    with OpenGWASDBStore.staging(destination_path) as staged:
        release_id = str(uuid.uuid4())
        entry = lineage_entry(plan, reason=reason, at=datetime.now(UTC).isoformat())
        added = _surgery(plan, staged.path, release_id, entry, phases)
        post = _post_steps(staged.path, inputs, n_workers, phases)
        with phases.phase("proof"):
            proof = prove_splice(plan, staged.path, ReleaseIdentity(plan.store_id, release_id))
        with phases.phase("validate"):
            verdict = require_valid_staged_release(
                staged.path, destination_path, error=SpliceError, what="spliced",
                n_workers=n_workers, ld_stores=inputs.ld_stores, stream=sys.stderr,
            )
    report = {
        **plan.as_dict(), "release_id": release_id, "destination": str(destination_path),
        "added_analyses": added, "proof": proof, "validate": verdict, "post_steps": post,
        "elapsed_s": round(time.perf_counter() - started, 3), "phases": phases.run,
    }
    return SpliceRun(destination_path, report)


def prove_staged(
    source: str | Path, destination: str | Path, request: SpliceRequest, *, n_workers: int = 1
) -> SpliceRun:
    """Prove a release a splice already wrote, against SOURCE and the request it was written
    for, without the surgery (`splice-release --prove-only`): the splice proof (§8b) and
    `validate`. It refuses a destination whose last lineage entry is not this request's
    over this SOURCE, fingerprint included, and writes nothing."""
    started = time.perf_counter()
    destination_path = Path(destination).resolve()
    plan = plan_splice(
        source, add=request.add, drop=request.drop, source_record=request.source_record
    )
    inputs = refuse_post_inputs(plan.source, request.ld_stores, request.indexed_subsets)
    identity = _spliced_by(plan, destination_path)
    phases = _Phases(plan)
    with phases.phase("proof"):
        proof = prove_splice(plan, destination_path, identity)
    with phases.phase("validate"):
        verdict = _validated(destination_path, inputs, n_workers)
    report = {
        **plan.as_dict(), "release_id": identity.release_id,
        "destination": str(destination_path), "proof": proof, "validate": verdict,
        "elapsed_s": round(time.perf_counter() - started, 3), "phases": phases.run,
    }
    return SpliceRun(destination_path, report)


def _spliced_by(plan: SplicePlan, destination: Path) -> ReleaseIdentity:
    """The identity of the release at `destination`, once its last lineage entry is the
    one this plan's splice wrote: SOURCE's `release_id` and fingerprint, the same drop."""
    manifest, entry = _last_lineage(destination)
    wanted = {"source_release_id": plan.source_release_id, "added": list(plan.added_ids),
              "source_fingerprint": plan.source_fingerprint, "dropped": list(plan.dropped)}
    differing = sorted(key for key, value in wanted.items() if entry.get(key) != value)
    if differing or manifest.get("store_id") != plan.store_id:
        raise SpliceError(
            f"{destination}'s last lineage entry is not this request's over {plan.source}: "
            f"{', '.join(differing) or 'store_id'} differ"
        )
    return ReleaseIdentity(manifest["store_id"], manifest["release_id"])


def _last_lineage(destination: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The manifest at `destination` and its last lineage entry; refused where it has none."""
    if not (destination / "manifest.json").is_file():
        raise SpliceError(f"{destination}: no manifest.json; --prove-only proves a release a "
                          "splice wrote")
    manifest = _manifest(destination / "manifest.json")
    entries = manifest.get("provenance", {}).get("lineage") or [None]
    entry = entries[-1] if isinstance(entries, list) else None
    if not isinstance(entry, dict):
        raise SpliceError(f"{destination} records no provenance.lineage: no splice wrote it")
    return manifest, entry


def _validated(release: Path, inputs: PostInputs, n_workers: int) -> dict[str, Any]:
    """`validate`, in full, with the `--ld-store` mapping (`validation_verdict`); its
    verdict, or a refusal naming the count, each error on stderr. Not a publish gate: the
    release is already there, so nothing is said to be removed."""
    from opengwasdb.store.convert import validation_verdict

    verdict = validation_verdict(
        release, ld_stores=inputs.ld_stores, n_workers=n_workers, stream=sys.stderr
    )
    if not verdict["ok"]:
        raise SpliceError(f"{release} has {len(verdict['errors'])} validation error(s)")
    return verdict


def _surgery(
    plan: SplicePlan, staged: Path, release_id: str, entry: dict[str, Any], phases: _Phases
) -> dict[str, Any]:
    """Copy the source, and rewrite every structure through the maps (§4). Returns each
    added Analysis's `eaf` exception share and EAF-orientation verdict (§5, §12.3)."""
    from opengwasdb.layouts.ragged.by_variant import build_variant_index

    share = ExceptionShare.none(len(plan.added_ids))
    with phases.phase("copy"):
        copy_release(plan.source, staged, _left_out(plan.source))
    with phases.phase("dense"):
        _splice_dense(plan, plan.source, staged, share)
    with phases.phase("overflow"):
        n_overflow = _splice_overflow(plan, plan.source, staged, share)
    with phases.phase("shared_axis"):
        _write_shared_axis(plan, plan.source, staged)
    with phases.phase("by_variant"):
        build_variant_index(staged, n_axis=plan.n_variants_after)
    with phases.phase("tables"):
        _splice_quality(plan, staged)
        _splice_analyses(plan, staged)
        counts = _Counts(n_overflow, plan.n_missing_off_panel, plan.n_imputed_held,
                         plan.n_failed_dropped,
                         plan.increment_counts.get("n_missing_imputation_failed", 0))
        _stamp_manifests(plan, staged, release_id, entry, counts)
    # After the manifests: an add's pairs are estimated from the staged release, read as
    # the release it now is.
    if plan.rho_overflow_only is not None:
        with phases.phase("rho"):
            _splice_rho(plan, plan.source, staged)
    return _added_report(plan, share)


def _added_report(plan: SplicePlan, share: ExceptionShare) -> dict[str, Any]:
    """Each added Analysis's `eaf` exception share, against ADR 0037's budget, which it is
    reported against and never held to (§5, ADR 0078), and the EAF-orientation verdict
    its build reached against SOURCE's baselines (§3). An Analysis with no `eaf` cell has
    no share, and no verdict on the budget."""
    from opengwasdb.encoding import EAF_EXCEPTION_BUDGET

    if plan.add is None:
        return {}
    shares = share.report(plan.added_ids)
    for row in plan.add.table.rows:
        entry = shares[row["analysis_id"]]
        entry.update({
            "over_budget": (None if entry["eaf_exception_share"] is None
                            else entry["eaf_exception_share"] > EAF_EXCEPTION_BUDGET),
            "eaf_orientation": row.get("eaf_orientation", ""),
            "eaf_orientation_r": row.get("eaf_orientation_r", ""),
            "eaf_orientation_n": row.get("eaf_orientation_n", ""),
        })
    return {"budget": EAF_EXCEPTION_BUDGET, "analyses": shares}


def _left_out(source: Path) -> frozenset[Path]:
    """What the copy leaves out: the derived groups, the Overflow's arrays and the shared
    axis's files, each rewritten from the source."""
    ragged = source / "data.zarr" / "ragged"
    paths = {Path(p) for p in _REBUILT if (source / p).exists()}
    paths |= {Path("data.zarr/ragged") / e.name for e in ragged.iterdir() if e.is_dir()}
    paths |= {Path(e.name) for e in source.iterdir() if _axis_file(e)}
    return frozenset(paths)


def _axis_file(entry: Path) -> bool:
    """A file of the shared axis that `write_variant_axis` writes: the Variant Table, its
    index, and every `variant_*.npy` sidecar."""
    if entry.name.startswith("variants.tsv.gz"):
        return True
    return entry.name.startswith("variant_") and entry.suffix == ".npy"


def _post_steps(
    staged: Path, inputs: PostInputs, n_workers: int, phases: _Phases
) -> dict[str, Any]:
    """Every derived structure rebuilt by its owner, and the post-step counts (§12)."""
    from opengwasdb.clumps import clump_store
    from opengwasdb.overview import write_overview_html
    from opengwasdb.store.top_hit_counts import recount_top_hits

    with phases.phase("tiers"):
        _rebuild_tiers(staged, n_workers)
    with phases.phase("recount"):
        recount_top_hits(staged)
    clumped = None
    if inputs.ld_stores is not None:
        with phases.phase("clumps"):
            clumped = clump_store(staged, inputs.ld_stores)
    if inputs.subsets:
        with phases.phase("indexed_subsets"):
            assembly = open_store(staged).manifest.reference_assembly
            _rebuild_subsets(staged, inputs.subsets, assembly)
    with phases.phase("overview"):
        write_overview_html(staged, read_analyses(staged / "analyses.tsv"))
    rows = read_analyses(staged / "analyses.tsv").rows
    counts: dict[str, Any] = {
        "n_associations": _stored_associations(staged),
        "n_top_hits": sum(int(r["n_hits_5e8"] or 0) for r in rows),
    }
    if clumped is not None:
        counts.update(n_loci_5e8=clumped.n_loci_5e8, n_unclumped_5e8=clumped.n_unclumped_5e8)
    return counts


def _stored_associations(staged: Path) -> int:
    """The release's stored associations: its Overflow's, and every Dense cell holding a
    value, observed or imputed."""
    from ogquery.encoding.planes import DenseZPlane

    group = release_arrays(staged / "dense")
    plane = DenseZPlane.open(group, open_store(staged / "dense").manifest.encoding)
    n_rows, rows = plane.shape[0], int(group["z"].shards[0] or 1)
    dense = sum(int(np.isfinite(plane.band(r0, min(r0 + rows, n_rows))).sum())
                for r0 in range(0, n_rows, rows))
    ragged = release_arrays(staged)["ragged"]
    return dense + int(ragged.attrs["n_associations"])


__all__ = [
    "SPLICE_FORMAT_VERSION",
    "IndexMap",
    "PostInputs",
    "SpliceError",
    "SplicePlan",
    "SpliceProofError",
    "SpliceRequest",
    "SpliceRun",
    "SubsetInput",
    "carry_columns",
    "carry_segments",
    "kept_offsets",
    "kept_pairs",
    "lineage_entry",
    "plan_splice",
    "preflight",
    "answer_reference",
    "prove_answers",
    "prove_splice",
    "prove_staged",
    "spliced_spaces",
    "refuse_post_inputs",
    "rekey_flat_table",
    "rekey_ordinal_table",
    "splice_release",
]
