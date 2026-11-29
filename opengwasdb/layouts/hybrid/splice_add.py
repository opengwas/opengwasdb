"""Splice's add direction: an Increment's Analyses enter a release (ADR 0109 §1-§5, §7, #522).

`splice.py` owns the operation and its drop; this module is what an add brings to it:

- **The refusals** an Increment meets before anything is staged (`plan_add`): the version
  gate, the panel identity, the id rules, every pin of §3's table (`increment.pin_mismatches`
  and the completion's, encoding's and axes' records), and the ancestry fallback.
- **The union axis** (§2): SOURCE's kept shared axis and the Increment's, merged in
  `variants.axis.sorted_alids` order, and each side's monotone map onto it, by `AlidIndex`.
- **The names at the merge** (§7, `merged_names`), decided per ALID from each release's
  final name and the Increment's record of the variants its disputes reached.
- **The new cells**, coded under SOURCE's plan and against its EAF Baselines, never a
  re-derived one (§5): `z`, `se` and `imputed` carried code for code (the plans are pinned
  equal), `eaf` quantised once from the Increment's exact `float32`.

A Dense row SOURCE leaves without an `eaf_baseline` keeps none: no record a release holds
tells a reference row from one completion added, so an added cell there is held exactly,
as an exception, which is what a union build holds on a panel-added row and within half a
step of what it holds on a reference row (ADR 0109 §4, amended by #522). An Overflow row
SOURCE leaves without one takes the median of the Increment's frequencies there, which is
the union's (§4).
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.completion.ancestry_filter import imputes_every_analysis
from opengwasdb.layouts.hybrid.increment import (
    BUILD_INPUTS,
    INCREMENT_OF,
    SourcePins,
    missing_inputs,
    pin_mismatches,
    source_pins,
)
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.analyses import AnalysesTable
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.manifest import release_spaces
from opengwasdb.store_reader.release import release_arrays

#: The completion's settings an Increment's must equal, beside its panel digest (§3).
_COMPLETION_SETTINGS = ("ancestry", "method", "min_cor", "pca_thresh")

#: The orientation check's settings an Increment's must equal (§3).
_ORIENTATION_SETTINGS = ("min_overlap", "min_variance", "allow_unverified")


class AddRefused(ValueError):
    """An Increment `plan_add` refuses; `splice.py` raises it as a `SpliceError`."""


@dataclass(frozen=True)
class IndexImage:
    """An axis's rows mapped onto another, -1 where a row has no image: the union axis's
    two maps (§2) and a drop's, read as one shape by the surgery."""

    old_to_new: np.ndarray

    @property
    def kept(self) -> np.ndarray:
        return np.flatnonzero(self.old_to_new >= 0)


@dataclass(frozen=True)
class AddSide:
    """What an add brings to a splice (`plan_add`, `union_maps`)."""

    path: Path
    release_id: str
    #: The Increment's `analysis_id`s, in its `analysis_index` order: they follow the kept.
    ids: tuple[str, ...]
    #: The added ids SOURCE holds and `--drop` names (§1).
    replaced: tuple[str, ...]
    pins: SourcePins
    table: AnalysesTable


def plan_add(
    source: OpenGWASDBStore,
    source_rows: Sequence[Mapping[str, str]],
    increment: OpenGWASDBStore,
    increment_table: AnalysesTable,
    drop: Sequence[str],
    record: Mapping[str, Any] | None,
) -> AddSide:
    """The add's refusals (§1, §3), in the order a request meets them; the Increment
    itself is already opened by `splice._refuse_increment` (the version gate, the scope,
    the panel identity)."""
    ids = tuple(row["analysis_id"] for row in increment_table.rows)
    held = {row["analysis_id"] for row in source_rows}
    _refuse_unnamed_replace(ids, held, drop)
    pins = _source_pins(source, record)
    found = _recorded_inputs(increment, ids)
    found += [*_pins(source, increment, pins), *_planes(source, increment)] if not found else []
    found.extend(_columns(source_rows, increment_table))
    if found:
        raise AddRefused(
            f"{increment.path} is not an Increment of {source.path} (ADR 0109 §3): "
            + "; ".join(found)
        )
    return AddSide(
        path=increment.path, release_id=increment.manifest.release_id, ids=ids,
        replaced=tuple(aid for aid in ids if aid in held), pins=pins, table=increment_table,
    )


def _recorded_inputs(increment: OpenGWASDBStore, ids: Sequence[str]) -> list[str]:
    """Each fact the Increment's `build_inputs` must record and does not (§3)."""
    inputs = increment.manifest.provenance.get(BUILD_INPUTS)
    if not isinstance(inputs, Mapping):
        return ["the Increment records no build_inputs: it was not built for a splice"]
    return missing_inputs(inputs, ids)


def _refuse_unnamed_replace(ids: Sequence[str], held: set[str], drop: Sequence[str]) -> None:
    clashing = [aid for aid in ids if aid in held and aid not in drop]
    if clashing:
        raise AddRefused(
            f"the source already holds {', '.join(map(repr, clashing))}: an added Analysis "
            "whose analysis_id it holds is a replace, which --drop must name too (ADR 0109 §1)"
        )


def _source_pins(source: OpenGWASDBStore, record: Mapping[str, Any] | None) -> SourcePins:
    try:
        return source_pins(source.manifest.provenance, record)
    except ValueError as exc:
        raise AddRefused(str(exc)) from exc


def _pins(source: OpenGWASDBStore, increment: OpenGWASDBStore, pins: SourcePins) -> list[str]:
    """§3's recorded pins: the build's (`pin_mismatches`), the panel's, the plan's and
    the release the Increment names as its own."""
    mine, theirs = increment.manifest, source.manifest
    found = pin_mismatches(pins, mine.provenance[BUILD_INPUTS],
                           reference_assembly=theirs.reference_assembly)
    named = mine.provenance.get(INCREMENT_OF, {})
    if named.get("release_id") != theirs.release_id:
        found.append(
            f"increment_of: the Increment was built for release {named.get('release_id')!r}, "
            f"and SOURCE is {theirs.release_id!r}: its orientation was verified against "
            "another release's baselines"
        )
    found.extend(_equal("", {
        "reference_assembly": (mine.reference_assembly, theirs.reference_assembly),
        "association_coverage": (mine.association_coverage, theirs.association_coverage),
        "chain_file": (mine.provenance.get("chain_file"), theirs.provenance.get("chain_file")),
        "ld_panel_digest": (mine.provenance.get("completion", {}).get("ld_panel_digest"),
                            pins.values["ld_panel_digest"]),
    }))
    dense = (increment.dense_component().manifest.provenance,
             source.dense_component().manifest.provenance)
    found.extend(_equal("dense ", {"ld_panel_digest": (
        dense[0].get("completion", {}).get("ld_panel_digest"),
        dense[1].get("completion", {}).get("ld_panel_digest") or pins.values["ld_panel_digest"],
    )}))
    found.extend(_settings("completion", *dense, _COMPLETION_SETTINGS))
    found.extend(_settings("eaf_orientation", mine.provenance, theirs.provenance,
                           _ORIENTATION_SETTINGS))
    return found


def _equal(prefix: str, pairs: Mapping[str, tuple[Any, Any]]) -> Iterator[str]:
    for key, (mine, theirs) in pairs.items():
        if mine != theirs:
            yield f"{prefix}{key}: the Increment's {mine!r}, SOURCE's {theirs!r}"


def _settings(
    block: str, mine: Mapping[str, Any], theirs: Mapping[str, Any], keys: Sequence[str]
) -> Iterator[str]:
    """`keys` of each release's `block`: the Dense manifest's completion settings."""
    a, b = mine.get(block, {}), theirs.get(block, {})
    yield from _equal(f"{block}.", {key: (a.get(key), b.get(key)) for key in keys})


def _planes(source: OpenGWASDBStore, increment: OpenGWASDBStore) -> list[str]:
    """The plan (§3, §5): `z` and `se` SOURCE's, so their codes are carried; `eaf` exact
    in the Increment; a residual `se` or an absent `eaf` in SOURCE refused for an add;
    and the Dense axes, `eaf_reference` and `on_panel` identical, the pinned inputs'
    consistency check (§3)."""
    mine, theirs = increment.manifest.encoding, source.manifest.encoding
    found = list(_equal("encoding.", {
        "z": (mine.z.to_manifest(), theirs.z.to_manifest()),
        "se": (mine.se.kind, theirs.se.kind),
    }))
    if mine.eaf.kind not in ("float32", "absent"):
        found.append(f"encoding.eaf: the Increment's is {mine.eaf.kind}, not exact (float32)")
    if theirs.se.is_residual:
        found.append("encoding.se: SOURCE's is int8_residual, which no added Analysis can be "
                     "coded into (ADR 0037 §3)")
    if theirs.eaf.is_absent and not mine.eaf.is_absent:
        found.append("encoding.eaf: SOURCE stores no eaf, and the Increment carries one, "
                     "which would be dropped silently")
    found.extend(_same_dense(source.path, increment.path))
    return found


def _same_dense(source: Path, increment: Path) -> Iterator[str]:
    """The Dense axes ALID for ALID (through `dense_to_shared` and each shared ALID
    sidecar), and `eaf_reference` and `on_panel` bitwise (§3)."""
    alids = [_dense_alids(path) for path in (source, increment)]
    if len(alids[0]) != len(alids[1]) or not np.array_equal(alids[0], alids[1]):
        differs = np.flatnonzero(alids[0][: len(alids[1])] != alids[1][: len(alids[0])])
        row = int(differs[0]) if differs.size else min(len(alids[0]), len(alids[1]))
        yield (f"the Dense axes differ from row {row} (SOURCE {len(alids[0])} rows, the "
               f"Increment {len(alids[1])}): they were not built from one Variant Reference "
               "and reference panel, or completed against one panel")
        return
    held = [release_arrays(path / "dense") for path in (source, increment)]
    for name in ("eaf_reference", "on_panel"):
        found = _same_array(name, held[0], held[1])
        if found:
            yield found


def _same_array(name: str, theirs: Any, mine: Any) -> str | None:
    """Why the two Dense groups' per-variant `name` arrays differ, or None."""
    if (name in theirs) != (name in mine):
        return f"dense {name}: one release holds it and the other does not"
    if name in theirs and np.asarray(theirs[name][:]).tobytes() != np.asarray(
            mine[name][:]).tobytes():
        return f"dense {name}: the Increment's is not SOURCE's, bit for bit"
    return None


def _dense_alids(path: Path) -> np.ndarray:
    rows = np.load(dense_to_shared_path(path))
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        return np.asarray(
            axis.alid_index.alids(rows, expect_space=release_spaces(path).variant), dtype=object
        )


def _columns(source_rows: Sequence[Mapping[str, str]], table: AnalysesTable) -> list[str]:
    """An `analyses.tsv` column the Increment carries and SOURCE does not: a splice would
    drop it, or carry a column no kept row fills."""
    held = set(source_rows[0]) if source_rows else set()
    extra = [name for name in table.fieldnames if name not in held]
    return [f"analyses.tsv: the Increment carries {', '.join(extra)}, which SOURCE does not"] \
        if extra else []


def refuse_fallback(
    source_rows: Sequence[Mapping[str, str]],
    keep: np.ndarray,
    added_rows: Sequence[Mapping[str, str]],
) -> None:
    """Refuse an add whose final membership changes whether completion imputes every
    Analysis (§3): from SOURCE's, or from the Increment's, which its completion followed
    alone. Where none switches, each added Analysis was imputed as a union build would."""
    final = [row for row, kept in zip(source_rows, keep, strict=True) if kept] + list(added_rows)
    every = {name: imputes_every_analysis(rows) for name, rows in (
        ("SOURCE", source_rows), ("the Increment", added_rows), ("the spliced release", final)
    )}
    if len(set(every.values())) > 1:
        detail = ", ".join(f"{name} {'imputes every Analysis' if on else 'filters by ancestry'}"
                           for name, on in every.items())
        raise AddRefused(
            f"the splice switches the ancestry filter's fallback ({detail}): a union build "
            "would impute a different set of Analyses than SOURCE's and the Increment's "
            "completions did (ADR 0109 §3)"
        )


def read_table(root: OpenGWASDBStore) -> AnalysesTable:
    """`root`'s `analyses.tsv` in `analysis_index` order, which must be 0..n-1."""
    from opengwasdb.store_reader.analyses import read_analyses

    table = read_analyses(root.analyses_path)
    rows = sorted(table.rows, key=lambda row: int(row["analysis_index"]))
    if [int(row["analysis_index"]) for row in rows] != list(range(len(rows))):
        raise AddRefused(f"{root.analyses_path}: analysis_index is not 0..{len(rows) - 1}")
    return AnalysesTable(fieldnames=table.fieldnames, rows=tuple(rows))


def manifest_of(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


# ── the union axis (§2) ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class UnionAxis:
    """The spliced shared axis after an add: SOURCE's kept rows and the Increment's,
    merged in `sorted_alids` order (§2), with each side's monotone map onto it."""

    source_map: np.ndarray
    increment_map: np.ndarray
    n_after: int
    #: The ALIDs new to the release: rows only the Increment holds.
    added_alids: tuple[str, ...]


def held_alids(path: Path) -> np.ndarray:
    """Every ALID of `path`'s shared axis, in axis order."""
    with closing(open_store(path).variant_axis(aliases=False)) as axis:
        n = int(axis.n_variants)
        return np.asarray(
            axis.alid_index.alids(np.arange(n), expect_space=release_spaces(path).variant),
            dtype=object,
        )


def increment_holds(increment: Path, alids: Sequence[str]) -> np.ndarray:
    """For each of `alids`, whether the Increment's shared axis holds it."""
    with closing(open_store(increment).variant_axis(aliases=False)) as axis:
        rows = axis.alid_index.search(list(alids)) if len(alids) else np.empty(0, np.int64)
    return np.asarray(rows) >= 0


def union_axis(source: Path, keep: np.ndarray, increment: Path) -> UnionAxis:
    """The union of SOURCE's kept rows (`keep`, over its shared axis) and the Increment's
    axis, ordered by `variants.axis.sorted_alids`, the axis's one order (§11), and each
    side's rows mapped onto it by `AlidIndex`, which confirms every hit by its string."""
    from opengwasdb.layouts.hybrid.key_table import AlidIndex
    from opengwasdb.variants.axis import sorted_alids

    kept = held_alids(source)[keep]
    added_side = held_alids(increment)
    merged = sorted_alids([*kept.tolist(), *added_side.tolist()])
    index = AlidIndex(merged)
    source_map = np.full(len(keep), -1, dtype=np.int64)
    source_map[keep] = index.lookup(kept.tolist())
    increment_map = index.lookup(added_side.tolist()).astype(np.int64)
    new = np.ones(len(merged), dtype=bool)
    new[source_map[keep]] = False
    return UnionAxis(source_map, increment_map, len(merged),
                     tuple(merged[int(i)] for i in np.flatnonzero(new)))


# ── the names at the merge (§7) ──────────────────────────────────────────────


@dataclass
class MergedAxis:
    """The spliced axis's rows, names and `source_alid`s, and every row whose name or
    `source_alid` the merge changed from SOURCE's, or whose SOURCE blank it kept (§7)."""

    variants: list[Any]
    rsids: dict[str, str]
    source_alids: list[str | None]
    changes: list[dict[str, Any]]
    kept_blanks: list[dict[str, Any]]


def merge_axes(
    source: Path, increment: Path, union: UnionAxis, *, disputed: frozenset[str], refuse: bool
) -> MergedAxis:
    """Each row of the union axis, named as §7's table says: decided per ALID from each
    release's final name and the Increment's record of the variants its disputes reached
    (`disputed`). Under `refuse`, two names for one variant are refused, as the union
    build would refuse them."""
    from opengwasdb.variants.normalise import CanonicalVariant

    rows: list[list[Any]] = [[None, None] for _ in range(union.n_after)]
    for side, (path, image) in enumerate(((source, union.source_map),
                                          (increment, union.increment_map))):
        with closing(open_store(path).variant_axis(aliases=False)) as axis:
            for record in axis.records():
                if image[record.variant_index] >= 0:
                    rows[int(image[record.variant_index])][side] = record
    merged = MergedAxis([], {}, [], [], [])
    for theirs, mine in rows:
        held = theirs if theirs is not None else mine
        merged.variants.append(CanonicalVariant(held.chromosome, held.position,
                                                held.effect_allele, held.other_allele))
        name = _merged_name(theirs, mine, held.alid in disputed, refuse, merged)
        if name:
            merged.rsids[held.alid] = name
        merged.source_alids.append(_merged_source_alid(theirs, mine, merged))
    return merged


def _merged_name(theirs: Any, mine: Any, disputed: bool, refuse: bool, merged: MergedAxis) -> str:
    """One row's name (§7's table); a change from SOURCE's, and a SOURCE blank kept
    against an Increment name, are listed on `merged`."""
    if theirs is None or mine is None:
        return _name(_held(theirs, mine))
    before, offered = _name(theirs), _name(mine)
    if not before:
        _kept_blank(theirs.alid, offered, merged)
        return ""
    if offered == before or not (offered or disputed):
        return before
    reason = _withheld(theirs.alid, before, offered, refuse)
    merged.changes.append({"alid": theirs.alid, "field": "rsid", "before": before,
                           "after": None, "increment": offered or None, "reason": reason})
    return ""


def _held(theirs: Any, mine: Any) -> Any:
    """The one release's record, where only one holds the row."""
    return theirs if theirs is not None else mine


def _name(record: Any) -> str:
    return str(record.rsid or "")


def _kept_blank(alid: str, offered: str, merged: MergedAxis) -> None:
    """A SOURCE blank stays blank against an Increment name, and is listed (§7)."""
    if offered:
        merged.kept_blanks.append({"alid": alid, "increment": offered})


def _withheld(alid: str, before: str, offered: str, refuse: bool) -> str:
    """Why SOURCE's name `before` is withheld at `alid`; two names under `refuse` are
    refused, as the union build would refuse them."""
    if not offered:
        return "the Increment's build recorded a dispute reaching it"
    if refuse:
        raise AddRefused(
            f"{alid} is {before} in SOURCE and {offered} in the Increment, both built "
            "under --on-rsid-conflict refuse: a union build would refuse it (ADR 0109 §7)"
        )
    return "the Increment names it otherwise"


def _merged_source_alid(theirs: Any, mine: Any, merged: MergedAxis) -> str | None:
    """One row's `source_alid`: none where the two releases disagree, the sidecar's
    collided state (ADR 0105 §8)."""
    if theirs is None or mine is None:
        return _source_alid(_held(theirs, mine))
    if _source_alid(theirs) == _source_alid(mine):
        return _source_alid(theirs)
    merged.changes.append({"alid": theirs.alid, "field": "source_alid",
                           "before": theirs.source_alid, "after": None,
                           "increment": mine.source_alid,
                           "reason": "two source variants collided onto one row"})
    return None


def _source_alid(record: Any) -> str | None:
    return record.source_alid or None


def recorded_disputes(increment: OpenGWASDBStore) -> frozenset[str]:
    """The variants the Increment's build recorded a dispute reaching (§7, §12.1); a
    record that holds none is refused, never read as "no disputes" (`plan_add` refuses it
    first)."""
    disputes = increment.manifest.provenance.get(BUILD_INPUTS, {}).get("rsid_disputes")
    if not isinstance(disputes, Mapping) or not isinstance(disputes.get("alids"), list):
        raise AddRefused(f"{increment.path}: build_inputs records no rsid_disputes alids")
    return frozenset(disputes["alids"])


# ── the manifests: SOURCE's lists filtered, the Increment's appended (§4) ─────


def appended_provenance(
    kept: Any, increment: Any, *, indexed: frozenset[str], key: str = "", where: str = ""
) -> Any:
    """`kept` (SOURCE's provenance, its per-Analysis lists already filtered) with the
    Increment's per-Analysis entries appended at the same place: a list of records keyed
    by `analysis_id`, and the lists of the `indexed` blocks. Any other value is SOURCE's.
    A per-Analysis list SOURCE keeps and the Increment does not is refused, never left
    short."""
    if isinstance(kept, dict):
        theirs = increment if isinstance(increment, dict) else {}
        if key in indexed:
            return {k: _joined(v, theirs.get(k), f"{where}.{k}") for k, v in kept.items()}
        return {k: appended_provenance(v, theirs.get(k), indexed=indexed, key=k,
                                       where=f"{where}.{k}" if where else k)
                for k, v in kept.items()}
    if _records(kept):
        return _joined(kept, increment, where)
    return kept


def _records(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(
        isinstance(item, dict) and "analysis_id" in item for item in value
    )


def _joined(kept: Any, increment: Any, where: str) -> list[Any]:
    if not isinstance(increment, list):
        raise AddRefused(
            f"provenance {where} holds a per-Analysis list in SOURCE and none in the "
            "Increment: the added Analyses' entries cannot be appended (ADR 0109 §4)"
        )
    return [*kept, *increment]


# ── the new cells, coded under SOURCE's plan (§4, §5) ────────────────────────


@dataclass
class ExceptionShare:
    """Each added Analysis's `eaf` cells and the exceptions among them (§5): reported
    against ADR 0037's budget, never enforced, as completion does (ADR 0078)."""

    cells: np.ndarray
    exceptions: np.ndarray

    @classmethod
    def none(cls, n: int) -> ExceptionShare:
        return cls(np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64))

    def add(self, columns: np.ndarray, values: np.ndarray, codes: np.ndarray,
            encoding: Any) -> None:
        """Count the EAF-bearing cells of `columns` and those coded as exceptions."""
        from opengwasdb.store_reader.encoding.plan import EAF_EXCEPTION

        bearing = np.isfinite(np.asarray(values, dtype=np.float64))
        exceptional = bearing & (np.asarray(codes) == EAF_EXCEPTION) if encoding.eaf.is_residual \
            else np.zeros_like(bearing)
        np.add.at(self.cells, columns[bearing], 1)
        np.add.at(self.exceptions, columns[exceptional], 1)

    def report(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        return {
            aid: {"eaf_cells": int(c), "eaf_exceptions": int(e),
                  "eaf_exception_share": (round(int(e) / int(c), 6) if c else None)}
            for aid, c, e in zip(ids, self.cells, self.exceptions, strict=True)
        }


class AddedDense:
    """The Increment's Dense columns, as the spliced planes take them: `z`, `se` and
    `imputed` code for code (the plans are pinned equal), `eaf` coded once under SOURCE's
    plan against its `eaf_baseline`, and the exact-value entries of the new columns."""

    def __init__(self, increment: Path, source: Any, encoding: Any, n_kept: int,
                 n_after: int, share: ExceptionShare) -> None:
        from opengwasdb.encoding.codec import EafExceptionBuilder, StoreCodec

        self.held = release_arrays(increment / "dense")
        self.n_added = int(self.held["z"].shape[1])
        self.n_kept, self.n_after, self.encoding = n_kept, n_after, encoding
        self.codec = StoreCodec(encoding)
        self.baseline = (np.asarray(source["eaf_baseline"][:], dtype=np.float32)
                         if "eaf_baseline" in source else None)
        self.eaf_exceptions = EafExceptionBuilder()
        self.share = share

    def append(self, name: str, target: Any, step: int) -> None:
        """Write the Increment's columns of plane `name` after the kept, a band of `step`
        rows at a time."""
        n_rows = int(target.shape[0])
        for r0 in range(0, n_rows, step):
            r1 = min(r0 + step, n_rows)
            target[r0:r1, self.n_kept:] = self._band(name, r0, r1)

    def _band(self, name: str, r0: int, r1: int) -> np.ndarray:
        if name != "eaf":
            return np.asarray(self.held[name][r0:r1])
        shape = (r1 - r0, self.n_added)
        values = (np.asarray(self.held["eaf"][r0:r1], dtype=np.float32) if "eaf" in self.held
                  else np.full(shape, np.nan, dtype=np.float32))
        rows = np.repeat(np.arange(r0, r1, dtype=np.int64)[:, None], self.n_added, axis=1)
        columns = np.repeat(np.arange(self.n_added, dtype=np.int64)[None, :], r1 - r0, axis=0)
        baseline = None if self.baseline is None else np.repeat(
            self.baseline[r0:r1, None], self.n_added, axis=1)
        codes = self.codec.encode_eaf(
            values, baseline=baseline, exceptions=self.eaf_exceptions,
            positions=rows * self.n_after + self.n_kept + columns,
        )
        self.share.add(columns.ravel(), values.ravel(), codes.ravel(), self.encoding)
        return codes

    def entries(self, index_name: str) -> tuple[np.ndarray, np.ndarray]:
        """The new columns' entries of the exact-value table `index_name`, keyed on the
        spliced grid: the Increment's own `z` entries re-keyed, and the `eaf` exceptions
        `append` made. A table the Increment holds entries in that SOURCE's plan has no
        place for is refused."""
        keys, values = _held_entries(self.held, index_name, self.eaf_exceptions, "dense")
        if index_name == "eaf_exception_index":
            return keys, values
        rows, columns = keys // self.n_added, keys % self.n_added
        return rows * self.n_after + self.n_kept + columns, values


def _held_entries(
    held: Any, index_name: str, made: Any, component: str
) -> tuple[np.ndarray, np.ndarray]:
    """The entries of exact-value table `index_name` an add brings: the `eaf` exceptions
    its coding made (`made`), or the Increment's own `z` entries as it keyed them. Any
    other table the Increment holds entries in has no place in SOURCE's plan: refused."""
    if index_name == "eaf_exception_index":
        table = made.table()
        return np.asarray(table.index, np.int64), np.asarray(table.value, np.float32)
    if index_name not in held:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    keys = np.asarray(held[index_name][:], dtype=np.int64)
    if index_name != "z_overflow_index" and len(keys):
        raise AddRefused(f"the Increment's {component} {index_name} holds entries SOURCE's "
                         "plan has no place for")
    return keys, np.asarray(held[index_name.replace("_index", "_value")][:], dtype=np.float32)


def merged_entries(
    kept: tuple[np.ndarray, np.ndarray], added: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """A Dense table's kept entries and the new columns', in key order: the two
    interleave row by row, so they are sorted together (spec §6a)."""
    keys = np.concatenate([kept[0], added[0]])
    values = np.concatenate([kept[1], added[1]])
    order = np.argsort(keys, kind="stable")
    return keys[order], values[order]


class AddedOverflow:
    """The Increment's Overflow segments, as the spliced CSR takes them, after the kept
    (§4): `variant_index` through `increment_map`, `z` and `se` code for code, `eaf`
    coded once under SOURCE's plan against the spliced per-variant baseline."""

    def __init__(self, increment: Path, encoding: Any, increment_map: np.ndarray,
                 n_kept_analyses: int, share: ExceptionShare) -> None:
        from opengwasdb.encoding.codec import EafExceptionBuilder, StoreCodec

        self.held = release_arrays(increment)["ragged"]
        self.offsets = np.asarray(self.held["offsets"][:], dtype=np.int64)
        self.variant_index = increment_map[np.asarray(self.held["variant_index"][:], np.int64)]
        self.codec, self.encoding = StoreCodec(encoding), encoding
        self.eaf_exceptions = EafExceptionBuilder()
        self.n_kept_analyses, self.share = n_kept_analyses, share

    def offsets_after(self, kept: np.ndarray) -> np.ndarray:
        """The spliced CSR offsets: the kept segments', then the Increment's."""
        return np.concatenate([kept, kept[-1] + self.offsets[1:]]).astype(np.int64)

    def eaf_values(self) -> np.ndarray:
        return (np.asarray(self.held["eaf"][:], dtype=np.float32) if "eaf" in self.held
                else np.full(len(self.variant_index), np.nan, dtype=np.float32))

    def baseline(self, moved: np.ndarray, kept_rows: np.ndarray) -> np.ndarray:
        """The spliced per-variant baseline: SOURCE's moved onto the new axis, NaN on a
        row no kept association holds; where that leaves NaN, the median of the
        Increment's frequencies there (a union build's); NaN on a row no association
        holds (§4)."""
        from opengwasdb.encoding.codec import eaf_baseline_from_pairs

        out = np.asarray(moved, dtype=np.float32).copy()
        held = np.zeros(len(out), dtype=bool)
        held[kept_rows] = True
        out[~held] = np.nan
        fill = eaf_baseline_from_pairs(self.variant_index, self.eaf_values(), len(out))
        out = np.where(np.isnan(out), fill, out).astype(np.float32)
        held[self.variant_index] = True
        out[~held] = np.nan
        return out

    def values(self, name: str, kept_total: int, baseline: np.ndarray | None) -> np.ndarray:
        """The Increment's whole sequence `name`, as the spliced CSR stores it from
        ordinal `kept_total` on."""
        if name == "variant_index":
            return self.variant_index
        if name != "eaf":
            return np.asarray(self.held[name][:])
        values = self.eaf_values()
        codes: np.ndarray = self.codec.encode_eaf(
            values, baseline=None if baseline is None else baseline[self.variant_index],
            exceptions=self.eaf_exceptions,
            positions=kept_total + np.arange(len(values), dtype=np.int64),
        )
        segment = np.searchsorted(self.offsets, np.arange(len(values)), side="right") - 1
        self.share.add(segment, values, codes, self.encoding)
        return codes

    def entries(self, index_name: str, kept_total: int) -> tuple[np.ndarray, np.ndarray]:
        """The new segments' entries of the exact-value table `index_name`, keyed by
        spliced ordinal: they follow every kept entry, so the table stays sorted."""
        keys, values = _held_entries(self.held, index_name, self.eaf_exceptions, "Overflow")
        if index_name == "eaf_exception_index":
            return keys, values
        return kept_total + keys, values
