"""`opengwasdb rescale-effects`: put a wrongly scaled Analysis on its true Stored Effect
Scale without rebuilding it (opengwasdb-stores#643, ADR 0122, spec §21.4).

A source's scale is declared, not measured, so a build can store an Analysis on the wrong
one: log odds divided by a "phenotype SD" that a case-control trait does not have, or the
betas of a linear model on 0/1 labelled log odds. Each is one constant factor per Analysis
on beta and SE. Z is the source's own and right, so P, the Top-Hit membership, Clumps and
Rho are right too, and beta is ``z * se`` (spec §6): multiplying the stored SE corrects the
release. An imputed cell takes the same factor, because completion computes its SE as a
constant times the median of the Analysis's observed SEs (`completion.block`, ADR 0116).

- **The factor is never typed.** The table says *why* the scale is wrong (`Basis`), and the
  factor is computed from the release's own `original_sd` and the case and control counts.
- **Every stored SE.** The release's arrays are walked, and each named `se` is rescaled by
  its layout: the Dense grid, the Overflow in both orders, each Top-Hit tier, and each
  Indexed Variant Subset. An SE stored any other way (a residual plane, an exception table,
  an `se` this module does not know) refuses the release: a copy missed would answer one
  question on the old scale and another on the new.
- **Refused before anything is written**: an Analysis the release does not hold, one already
  rescaled (a second run would apply the factor twice), and a basis its metadata contradicts.
- **Judged as it is written**: a rescaled SE that overflows the plane, becomes 0, or falls
  below its normal range where the stored one did not, refuses the run. Each shard is
  written whole and read back against what was meant, cells of other Analyses included.
- **Staged and swapped** as `repair-sample-sizes` is (`store.release_edit`,
  `store.swap.ReleaseSwap`): the copy is stamped as a new release, with
  `provenance.effect_rescale` and a `provenance.lineage` entry, and held to what the command
  writes (every other file unchanged). ``into`` writes it to a new path and swaps nothing.

One pass, each shard read once, across the builders' fork pool; only a shard holding a
rescaled Analysis is written.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding.memory import pool_workers
from opengwasdb.layouts.dense.indexed_subsets import (
    restamp_indexed_subsets,
    subset_identity_mismatches,
)
from opengwasdb.model.analyses import write_analysis_columns
from opengwasdb.model.enums import (
    SD_RESCALING_METHODS,
    OriginalSdMethod,
    SampleSizeKind,
    StoredEffectScale,
)
from opengwasdb.store import release_edit
from opengwasdb.store.arrays import open_group_for_write, require_whole_shard_write
from opengwasdb.store.convert import installed_commit, manifest_paths
from opengwasdb.store.open import open_store
from opengwasdb.store.rewrite import stamp_manifests
from opengwasdb.store.swap import (
    ReleaseSwap,
    publish_staged,
    recover_interrupted_release_swap,
    swap_release,
)
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.arrays import open_group
from opengwasdb.version import __version__

log = logging.getLogger(__name__)

#: The command, as it names its staged copy and its backup beside a release.
OPERATION = "rescale-effects"
COMMAND = f"opengwasdb {OPERATION}"

#: The provenance key, on the root manifest only.
RECORD = "effect_rescale"


class EffectRescaleRefusal(Exception):
    """A release or a table the command will not act on; the release was not changed."""


class Basis(StrEnum):
    """Why an Analysis's stored scale is wrong, which fixes its factor."""

    #: A log odds or log hazard effect the build divided by `original_sd`: times that SD.
    UNDO_SD = "undo_sd"
    #: The effect of a linear model on a 0/1 outcome, on the outcome's own scale before any
    #: `original_sd` the build divided by: that SD undone, times ``1 / (k (1 - k))`` with
    #: ``k`` the proportion of cases. The usual first-order conversion to log odds.
    LINEAR_0_1 = "linear_0_1"
    #: The numbers are right and only the label is wrong: 1.
    LABEL_ONLY = "label_only"


_BASES = frozenset(basis.value for basis in Basis)
_LOG_SCALES = (StoredEffectScale.LOG_OR.value, StoredEffectScale.LOG_HAZARD.value)

#: The `analyses.tsv` columns a rescale may set.
SCALE_COLUMNS = (
    "stored_effect_scale", "original_effect_scale", "original_sd", "original_sd_method",
    "original_sd_dispersion", "sample_size_kind", "n_cases", "n_controls",
)  # fmt: skip

#: The table's columns; the counts may be blank where the release already holds them.
TABLE_COLUMNS = (
    "analysis_id", "basis", "stored_effect_scale", "n_cases", "n_controls", "source", "reason",
)  # fmt: skip

RECORD_KEYS = frozenset({"command", "analyses"})
LINE_KEYS = frozenset({
    "analysis_id", "basis", "factor", "from", "to", "source", "reason", "opengwasdb_version", "at",
})

_LINE_TEXT = ("analysis_id", "source", "reason", "opengwasdb_version", "at")


# ── The table, judged against the release ─────────────────────────────────────


@dataclass(frozen=True)
class Rescale:
    """One Analysis's correction: its factor and its scale columns before and after."""

    analysis_id: str
    analysis_index: int
    basis: Basis
    factor: float
    before: Mapping[str, str]
    after: Mapping[str, str]
    source: str
    reason: str

    def record(self, at: str) -> dict[str, Any]:
        """Its line of `provenance.effect_rescale.analyses`."""
        return {
            "analysis_id": self.analysis_id,
            "basis": self.basis.value,
            "factor": self.factor,
            "from": dict(self.before),
            "to": dict(self.after),
            "source": self.source,
            "reason": self.reason,
            "opengwasdb_version": __version__,
            "at": at,
        }


def read_table(path: Path) -> list[dict[str, str]]:
    """The reviewed table's rows, its columns and ids checked."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != TABLE_COLUMNS:
            raise EffectRescaleRefusal(f"{path}: its columns are not {', '.join(TABLE_COLUMNS)}")
        rows = [_stripped(row) for row in reader]
    _require_one_row_each(path, rows)
    return rows


def _require_one_row_each(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    if not rows:
        raise EffectRescaleRefusal(f"{path} names no Analysis")
    named = Counter(row["analysis_id"] for row in rows)
    twice = sorted(aid for aid, times in named.items() if times > 1)
    if twice:
        raise EffectRescaleRefusal(f"{path} names {', '.join(twice)} more than once")


def _stripped(row: Mapping[str, str | None]) -> dict[str, str]:
    return {key: (value or "").strip() for key, value in row.items()}


def plan_rescales(
    rows: Sequence[Mapping[str, str]], held: Sequence[Mapping[str, str]], done: set[str]
) -> list[Rescale]:
    """Each table row judged against the release's `analyses.tsv` rows (``held``) and the
    Analyses it records as already rescaled (``done``); every fault is reported at once."""
    by_id = {row["analysis_id"]: (index, row) for index, row in enumerate(held)}
    plans, faults = [], []
    for row in rows:
        aid = row["analysis_id"]
        if aid not in by_id:
            faults.append(f"{aid!r} is not in the release")
        elif aid in done:
            faults.append(f"{aid!r} was rescaled already ({RECORD}); its factor is applied once")
        else:
            try:
                plans.append(_judged(row, *by_id[aid]))
            except ValueError as exc:
                faults.append(f"{aid!r}: {exc}")
    if faults:
        raise EffectRescaleRefusal("; ".join(faults))
    return sorted(plans, key=lambda plan: plan.analysis_index)


def _judged(row: Mapping[str, str], index: int, held: Mapping[str, str]) -> Rescale:
    _require_vocabulary(row)
    basis, target = Basis(row["basis"]), row["stored_effect_scale"]
    counts = {key: row[key] or held.get(key, "") for key in ("n_cases", "n_controls")}
    if target in _LOG_SCALES:
        _require_counts(counts, target)
    factor = _FACTOR[basis](target, held, counts)
    before = {key: held.get(key, "") for key in SCALE_COLUMNS}
    after = {**before, **counts, **_scale_columns(target, held)}
    if after == before and factor == 1.0:
        raise ValueError("nothing to correct: neither its values nor its label would change")
    return Rescale(row["analysis_id"], index, basis, factor, before, after,
                   row["source"], row["reason"])


def _require_vocabulary(row: Mapping[str, str]) -> None:
    if row["basis"] not in _BASES:
        raise ValueError(f"basis {row['basis']!r} is none of {sorted(_BASES)}")
    if row["stored_effect_scale"] not in {scale.value for scale in StoredEffectScale}:
        raise ValueError(f"stored_effect_scale {row['stored_effect_scale']!r} is not a scale")
    if not (row["source"] and row["reason"]):
        raise ValueError("a correction states its source and its reason")


def _require_counts(counts: Mapping[str, str], target: str) -> None:
    for key, value in counts.items():
        if not value.isdigit() or int(value) < 1:
            raise ValueError(f"{target} needs a positive whole {key}, not {value!r}")


def _undo_sd(target: str, held: Mapping[str, str], _counts: Mapping[str, str]) -> float:
    if target not in _LOG_SCALES:
        raise ValueError(f"undo_sd gives log odds or a log hazard, not {target!r}")
    divided_by = _divided_by(held)
    if divided_by is None:
        raise ValueError(
            f"undo_sd: its original_sd_method {held.get('original_sd_method', '')!r} "
            "divided nothing"
        )
    return divided_by


def _linear_0_1(target: str, held: Mapping[str, str], counts: Mapping[str, str]) -> float:
    if target != StoredEffectScale.LOG_OR.value:
        raise ValueError(f"linear_0_1 gives log odds only, not {target!r}")
    scale, divided_by = held.get("stored_effect_scale", ""), _divided_by(held)
    if divided_by is None and scale != StoredEffectScale.LOG_OR.value:
        raise ValueError(
            f"linear_0_1: a {scale!r} Analysis no SD divided is not on its outcome's 0/1 scale"
        )
    cases, controls = int(counts["n_cases"]), int(counts["n_controls"])
    k = cases / (cases + controls)
    return (divided_by or 1.0) / (k * (1.0 - k))


def _label_only(_target: str, _held: Mapping[str, str], _counts: Mapping[str, str]) -> float:
    return 1.0


#: What the stored SE is multiplied by, for each basis, from the target scale, the release's
#: own row and the counts; ValueError where that row contradicts the basis.
_FACTOR: Mapping[Basis, Callable[[str, Mapping[str, str], Mapping[str, str]], float]] = {
    Basis.UNDO_SD: _undo_sd,
    Basis.LINEAR_0_1: _linear_0_1,
    Basis.LABEL_ONLY: _label_only,
}


def _divided_by(held: Mapping[str, str]) -> float | None:
    """The `original_sd` the build divided this Analysis's SE by; None where it divided by
    none (spec §7)."""
    if held.get("original_sd_method", "") not in {m.value for m in SD_RESCALING_METHODS}:
        return None
    try:
        sd = float(held.get("original_sd", ""))
    except ValueError:
        sd = math.nan
    if not (math.isfinite(sd) and sd > 0):
        raise ValueError(f"original_sd {held.get('original_sd', '')!r} is no SD to undo")
    return sd


def _scale_columns(target: str, held: Mapping[str, str]) -> dict[str, str]:
    """The scale columns a build would have written for ``target``: a log scale has no
    phenotype SD, and SD Units that nothing divided arrived so."""
    columns = {
        "stored_effect_scale": target, "original_effect_scale": target,
        "original_sd": "", "original_sd_dispersion": "",
        "original_sd_method": OriginalSdMethod.BINARY_TRAIT.value,
    }  # fmt: skip
    if target == StoredEffectScale.SD.value:
        return {**columns, "original_sd_method": OriginalSdMethod.DECLARED_STANDARDISED.value}
    if held.get("sample_size_kind", "") in ("", SampleSizeKind.TOTAL.value):
        columns["sample_size_kind"] = SampleSizeKind.CASE_CONTROL.value
    return columns


# ── Every stored SE, found and placed by its layout ───────────────────────────


class Layout(StrEnum):
    """How an `se` array says which Analysis an element is."""

    GRID = "grid"  # [variant, analysis]: the Dense plane
    ROWS = "rows"  # [analysis, variant]: an Indexed Variant Subset
    SEGMENTS = "segments"  # 1-D, each Analysis's run by the sibling `offsets`: the Overflow
    LISTED = "listed"  # 1-D, each element's Analysis in the sibling `analysis_index`


@dataclass(frozen=True)
class SeArray:
    """One stored SE array: its Zarr group, its path there, and its layout."""

    group: str  # relative to the release
    path: str  # within the group
    layout: Layout
    shape: tuple[int, ...]
    unit: tuple[int, ...]  # what is written whole: a shard, or a chunk where unsharded
    itemsize: int

    @property
    def files(self) -> str:
        """The pattern of the files a rescale may write."""
        return f"{self.group}/{self.path}/c/*"

    def sibling(self, name: str) -> str:
        return f"{self.path.rpartition('/')[0]}/{name}".lstrip("/")


def se_arrays(release: Path) -> list[SeArray]:
    """Every array of ``release`` that stores an SE, or a refusal where one is stored in a
    way a factor cannot be applied to."""
    found: list[SeArray] = []
    unknown: list[str] = []
    for group_dir in sorted(path for path in release.rglob("data.zarr") if path.is_dir()):
        name = group_dir.relative_to(release).as_posix()
        group = open_group(group_dir)
        for path in _se_paths(group_dir):
            placed = _placed(name, path, group)
            if placed is None:
                unknown.append(f"{name}/{path}")
            else:
                found.append(placed)
    if unknown:
        raise EffectRescaleRefusal(
            f"{release} stores an SE in {', '.join(unknown)}, which {OPERATION} cannot rescale "
            "in place (it rescales floating-point SE only)"
        )
    if not found:
        raise EffectRescaleRefusal(f"{release} stores no SE")
    return found


def _se_paths(group_dir: Path) -> Iterator[str]:
    """Every array of a Zarr group whose name says it holds an SE, or a beta, which no
    release stores: `se`, and a residual plane's `se_*`."""
    for meta in sorted(group_dir.rglob("zarr.json")):
        leaf = meta.parent.name
        if leaf not in ("se", "beta") and not leaf.startswith("se_"):
            continue
        if json.loads(meta.read_text(encoding="utf-8")).get("node_type") == "array":
            yield meta.parent.relative_to(group_dir).as_posix()


def _placed(name: str, path: str, group: Any) -> SeArray | None:
    """The array at ``path``, with its layout; None where it is not one a factor applies to."""
    array = group[path]
    layout = _layout_of(path, group)
    if path.rpartition("/")[2] != "se" or layout is None or array.dtype.kind != "f":
        return None
    return SeArray(name, path, layout, tuple(map(int, array.shape)),
                   tuple(map(int, array.shards or array.chunks)), int(array.dtype.itemsize))


def _layout_of(path: str, group: Any) -> Layout | None:
    parent, ndim = path.rpartition("/")[0], group[path].ndim
    if ndim == 2:
        if not parent:
            return Layout.GRID
        return Layout.ROWS if parent.startswith("indexed_subsets/") else None
    # The Overflow by variant carries both; `analysis_index` is what names its elements.
    if f"{parent}/analysis_index" in group:
        return Layout.LISTED
    return Layout.SEGMENTS if f"{parent}/offsets" in group else None


@dataclass(frozen=True)
class Written:
    """What one unit's rescale did."""

    array: int
    cells: int
    bytes_read: int
    #: By `analysis_index`, how many rescaled SEs the plane cannot hold as the stored one was
    #: held.
    lost: Mapping[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Work:
    """What every worker holds: the staged release, its SE arrays, the element type its SEs
    are rounded in, and each rescaled Analysis's factor by `analysis_index`."""

    staged: Path
    arrays: Sequence[SeArray]
    rounded_as: np.dtype
    factors: Mapping[int, float]

    def by_index(self, n_analyses: int) -> np.ndarray:
        out = np.ones(n_analyses, dtype=np.float64)
        out[list(self.factors)] = list(self.factors.values())
        return out


Unit = tuple[int, tuple[tuple[int, int], ...]]
Span = tuple[int, int]


def _units(work: _Work) -> Iterator[Unit]:
    """Each array's write units that can hold a rescaled Analysis: by column or row where the
    layout says so, by the Overflow's offsets, and every unit of a listed array."""
    for number, array in enumerate(work.arrays):
        spans = [_spans(*axis) for axis in zip(array.shape, array.unit, strict=True)]
        if array.layout is not Layout.LISTED:
            axis = 1 if array.layout is Layout.GRID else 0
            starts, stops = _held_ranges(work, array)
            spans[axis] = [span for span in spans[axis] if _touches(span, starts, stops)]
        for region in product(*spans):
            yield number, region


def _spans(size: int, step: int) -> list[Span]:
    return [(lo, min(lo + step, size)) for lo in range(0, size, step)]


def _held_ranges(work: _Work, array: SeArray) -> tuple[np.ndarray, np.ndarray]:
    """Where each rescaled Analysis's elements lie along the axis that places Analyses."""
    indices = np.asarray(sorted(work.factors))
    if array.layout is Layout.SEGMENTS:
        offsets = _offsets(work, array)
        return offsets[indices], offsets[indices + 1]
    return indices, indices + 1


def _touches(span: Span, starts: np.ndarray, stops: np.ndarray) -> bool:
    """Whether any non-empty range meets ``span``."""
    return bool(np.any((starts < span[1]) & (stops > span[0]) & (stops > starts)))


def _offsets(work: _Work, array: SeArray) -> np.ndarray:
    group = open_group(work.staged / array.group)
    return np.asarray(group[array.sibling("offsets")][:], dtype=np.int64)


def _rescale_unit(work: _Work, unit: Unit) -> Written:
    """One unit read, its rescaled Analyses' SEs multiplied, written whole and read back."""
    number, region = unit
    array = work.arrays[number]
    selection = tuple(slice(lo, hi) for lo, hi in region)
    group = open_group_for_write(work.staged / array.group, mode="a")
    se = group[array.path]
    block = np.asarray(se[selection])
    done = Written(number, 0, block.nbytes)
    cells, lost = _apply(work, array, group, region, block)
    if lost:
        return replace(done, lost=lost)
    if not cells:
        return done
    require_whole_shard_write(se, selection)
    se[selection] = block
    back = np.asarray(se[selection])
    if not np.array_equal(_bits(back), _bits(block)):
        raise EffectRescaleRefusal(f"{array.group}/{array.path} {region}: read back otherwise")
    return replace(done, cells=cells)


def _bits(block: np.ndarray) -> np.ndarray:
    """The block's bytes as integers, so a NaN equals itself."""
    return np.ascontiguousarray(block).view(f"u{block.dtype.itemsize}")


def _apply(
    work: _Work, array: SeArray, group: Any, region: tuple[tuple[int, int], ...],
    block: np.ndarray,
) -> tuple[int, dict[int, int]]:
    """Rescale ``block`` in place; the cells rescaled, and by Analysis those the plane cannot
    hold."""
    cells = 0
    lost: dict[int, int] = {}
    for where, named, factor in _places(work, array, group, region):
        stored = block[where]
        new, bad = rescaled(stored, factor, work.rounded_as)
        block[where] = new
        cells += int(np.count_nonzero(~np.isnan(stored)))
        if bad.any():
            whose = np.broadcast_to(named, stored.shape)[bad]
            for index, count in zip(*np.unique(whose, return_counts=True), strict=True):
                lost[int(index)] = lost.get(int(index), 0) + int(count)
    return cells, lost


Place = tuple[Any, Any, Any]


def _places(
    work: _Work, array: SeArray, group: Any, region: tuple[Span, ...]
) -> Iterator[Place]:
    """The elements of a unit to rescale, as an index into it, with the `analysis_index` and
    the factor of each (both broadcast to the elements)."""
    if array.layout is Layout.SEGMENTS:
        return _segment_places(work, group[array.sibling("offsets")], region[0])
    if array.layout is Layout.LISTED:
        return _listed_places(work, group[array.sibling("analysis_index")], region[0])
    return _grid_places(work, 1 if array.layout is Layout.GRID else 0, region)


def _segment_places(work: _Work, offsets: Any, span: Span) -> Iterator[Place]:
    bounds, (lo, hi) = np.asarray(offsets[:], dtype=np.int64), span
    for index, factor in work.factors.items():
        start, stop = max(int(bounds[index]), lo), min(int(bounds[index + 1]), hi)
        if start < stop:
            yield slice(start - lo, stop - lo), index, factor


def _listed_places(work: _Work, analysis_index: Any, span: Span) -> Iterator[Place]:
    named = np.asarray(analysis_index[span[0]:span[1]])
    here = np.isin(named, list(work.factors))
    if here.any():
        by_index = work.by_index(max(int(named.max()), *work.factors) + 1)
        yield here, named[here], by_index[named[here]]


def _grid_places(work: _Work, axis: int, region: tuple[Span, ...]) -> Iterator[Place]:
    lo, hi = region[axis]
    held = np.asarray([index for index in work.factors if lo <= index < hi])
    factors = np.asarray([work.factors[int(index)] for index in held])
    if axis:
        yield (slice(None), held - lo), held, factors
    else:
        yield (held - lo,), held[:, None], factors[:, None]


def rescaled(
    stored: np.ndarray, factor: Any, rounded_as: np.dtype
) -> tuple[np.ndarray, np.ndarray]:
    """``stored`` SEs times ``factor``, rounded once as the SE plane holds them, and a mask of
    those it cannot hold as the stored one was held: no longer finite, 0, or below the
    type's normal range where the stored SE was within it.

    A Top-Hit tier holds each SE as `float32`, at the plane's own value; rounding it as the
    plane does keeps the copies equal, so a tier SE that is not a plane value is refused."""
    wide = stored.astype(np.float64)
    with np.errstate(over="ignore", under="ignore"):
        new = (wide * factor).astype(rounded_as).astype(stored.dtype)
        off_plane = stored.astype(rounded_as).astype(np.float64) != wide
    tiny = float(np.finfo(rounded_as).tiny)
    held = np.isfinite(wide) & (wide > 0)
    bad = held & (~np.isfinite(new) | (new == 0) | ((new < tiny) & (wide >= tiny)) | off_plane)
    return new, bad


# ── The run ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RescaleRun:
    """What one run did, for the CLI."""

    store: str
    destination: str
    analyses: list[Rescale]
    seconds: float = 0.0
    recovered: str | None = None
    release_id: str | None = None
    #: Per SE array: its path, layout, cells rescaled and units read.
    arrays: list[dict[str, Any]] = field(default_factory=list)
    bytes_read: int = 0
    copy: dict[str, Any] = field(default_factory=dict)
    peak_rss_bytes: int = 0

    def as_dict(self) -> dict[str, Any]:
        analyses = [
            {"analysis_id": a.analysis_id, "basis": a.basis.value, "factor": a.factor,
             "from": dict(a.before), "to": dict(a.after)}
            for a in self.analyses
        ]
        return {**vars(self), "seconds": round(self.seconds, 3), "analyses": analyses}


def rescale_effects(
    store_path: str | Path, table: str | Path, *, into: str | Path | None = None,
    n_workers: int = 1, plan_only: bool = False,
) -> RescaleRun:
    """Rescale the Analyses ``table`` names in the release at ``store_path`` (module
    docstring). ``into`` writes the corrected copy there and swaps nothing; ``plan_only``
    computes every factor and finds every SE array, and writes nothing."""
    started = time.perf_counter()
    source = Path(store_path).resolve()
    target = source if into is None else Path(into).resolve()
    if plan_only:
        run = _planned(source, target, Path(table)).run
    else:
        run = _settle_and_write(source, target, Path(table), n_workers)
    return replace(run, seconds=time.perf_counter() - started,
                   peak_rss_bytes=release_edit.peak_rss())


def _settle_and_write(source: Path, target: Path, table: Path, n_workers: int) -> RescaleRun:
    swap = ReleaseSwap(target, OPERATION)
    landed = target.exists() and swap.backup.exists() and not swap.staged.exists()
    recovered = recover_interrupted_release_swap(swap)
    if recovered:
        log.warning("%s", recovered)
    if landed and target == source:
        # The last run died after its swap, before removing the original: it is done.
        return RescaleRun(str(source), str(target), [], recovered=recovered)
    if target != source and target.exists():
        raise EffectRescaleRefusal(f"--into {target} exists; nothing was written")
    planned = _planned(source, target, table)
    release_edit.refuse_stale_beside(target, swap, EffectRescaleRefusal)
    return replace(_publish(planned, swap, n_workers), recovered=recovered)


@dataclass(frozen=True)
class _Planned:
    """A run judged and not yet written: its report so far, the SE arrays, and the lines the
    release already records."""

    run: RescaleRun
    arrays: list[SeArray]
    lines: list[Mapping[str, Any]]


def _planned(source: Path, target: Path, table: Path) -> _Planned:
    """Everything the command refuses before it writes."""
    if not (source / "manifest.json").is_file():
        raise EffectRescaleRefusal(f"{source} is not a Store Release")
    release = open_store(source)
    lines = _recorded_lines(source, release.manifest.provenance.get(RECORD))
    held = read_analyses(release.analyses_path).rows
    plans = plan_rescales(read_table(table), held, {line["analysis_id"] for line in lines})
    arrays = se_arrays(source)
    stale = [fault for holder in _subset_holders(source)
             for fault in subset_identity_mismatches(holder)]
    if stale:
        raise EffectRescaleRefusal(f"{source}: {'; '.join(stale)}; rebuild or remove it first")
    listed = [{"array": f"{a.group}/{a.path}", "layout": a.layout.value} for a in arrays]
    return _Planned(RescaleRun(str(source), str(target), plans, arrays=listed), arrays, lines)


def _recorded_lines(source: Path, record: Any) -> list[Mapping[str, Any]]:
    if record is None:
        return []
    faults = record_faults(record)
    if faults:
        raise EffectRescaleRefusal(f"{source}: provenance {RECORD} {'; '.join(faults)}")
    return list(record["analyses"])


def _publish(planned: _Planned, swap: ReleaseSwap, n_workers: int) -> RescaleRun:
    """Stage the copy, rescale it, stamp it, hold it to what the command writes, and swap or
    publish it."""
    run, source = planned.run, Path(planned.run.store)
    try:
        copied = release_edit.staged_copy(source, swap.staged, EffectRescaleRefusal)
        before = release_edit.inventory(swap.staged)
        written = _write(run, swap.staged, planned.arrays, n_workers)
        release_id = _stamp(source, swap.staged, run.analyses, planned.lines)
        release_edit.require_only_written(
            swap.staged, before, [*(a.files for a in planned.arrays), *_metadata_files(source)],
            EffectRescaleRefusal,
        )
    except BaseException:
        shutil.rmtree(swap.staged, ignore_errors=True)
        raise
    if swap.release == source:
        swap_release(swap)
    else:
        publish_staged(swap)
    return replace(
        run, release_id=release_id, arrays=_counted(run.arrays, written),
        bytes_read=sum(w.bytes_read for w in written),
        copy={"seconds": round(copied.seconds, 3), "bytes_consumed": copied.bytes_consumed},
    )


def _counted(
    arrays: Sequence[Mapping[str, Any]], written: Sequence[Written]
) -> list[dict[str, Any]]:
    """Each array's entry with the cells rescaled in it and the units of it read."""
    by_array = [[w for w in written if w.array == number] for number in range(len(arrays))]
    return [{**entry, "cells": sum(w.cells for w in mine), "units": len(mine)}
            for entry, mine in zip(arrays, by_array, strict=True)]


def _metadata_files(release: Path) -> list[str]:
    """Each manifest and `analyses.tsv` of ``release``, a Hybrid's Dense Component's own among
    them, and each Indexed Variant Subset's attributes, which name the release it belongs to."""
    paths = [*manifest_paths(release), *release.rglob("analyses.tsv"),
             *release.glob("**/data.zarr/indexed_subsets/*/zarr.json")]
    return [path.relative_to(release).as_posix() for path in paths]


def _write(
    run: RescaleRun, staged: Path, arrays: Sequence[SeArray], n_workers: int
) -> list[Written]:
    """Every unit rescaled across the workers; a rescaled SE its plane cannot hold refuses."""
    factors = {a.analysis_index: a.factor for a in run.analyses if a.factor != 1.0}
    if not factors:
        return []
    plane = min(arrays, key=lambda a: a.itemsize)
    work = _Work(staged, arrays, np.dtype(f"f{plane.itemsize}"), factors)
    units = list(_units(work))
    unit_bytes = max((_unit_bytes(work, unit) for unit in units), default=0)
    workers = pool_workers(
        n_workers, unit_bytes, what=OPERATION, unit="SE shard", units=len(units), result_bytes=0
    )
    written = list(ordered_map(_rescale_unit, units, workers, shared=work))
    _refuse_lost(run, arrays, written)
    return written


def _refuse_lost(
    run: RescaleRun, arrays: Sequence[SeArray], written: Sequence[Written]
) -> None:
    """Refuse the run, naming every Analysis with an SE its true scale puts beyond what the
    release can hold: a build leaves such an association out and counts it (spec §15, ADR
    0068), which only a rebuild of the Analysis does."""
    lost: dict[int, dict[str, int]] = {}
    for done in written:
        for index, count in done.lost.items():
            by_array = lost.setdefault(index, {})
            name = f"{arrays[done.array].group}/{arrays[done.array].path}"
            by_array[name] = by_array.get(name, 0) + count
    if not lost:
        return
    names = {plan.analysis_index: plan.analysis_id for plan in run.analyses}
    said = "; ".join(
        f"{names[index]} ({', '.join(f'{n} in {name}' for name, n in sorted(found.items()))})"
        for index, found in sorted(lost.items())
    )
    raise EffectRescaleRefusal(
        f"{len(lost)} Analysis(es) have rescaled SEs that are not values the release can hold: "
        f"{said}; leave them out of the table and rebuild them. Nothing was swapped"
    )


def _unit_bytes(work: _Work, unit: Unit) -> int:
    """What rescaling a unit holds: its SEs twice (as written and read back) and, for the
    elements rescaled, their double-precision products; a 1-D unit's Analyses beside them."""
    array = work.arrays[unit[0]]
    cells = math.prod(hi - lo for lo, hi in unit[1])
    if array.layout in (Layout.GRID, Layout.ROWS):
        lo, hi = unit[1][1 if array.layout is Layout.GRID else 0]
        share = sum(lo <= index < hi for index in work.factors) / max(hi - lo, 1)
        return int(cells * (2 * array.itemsize + 32 * share))
    return cells * (2 * array.itemsize + 32)


def _stamp(
    source: Path, staged: Path, plans: Sequence[Rescale], lines: Sequence[Mapping[str, Any]]
) -> str:
    """The staged copy's metadata: each Analysis's scale columns, the record, a lineage entry
    on every manifest, and a fresh `release_id`."""
    from opengwasdb.overview import refresh_overview_html
    from opengwasdb.store.fingerprint import release_fingerprint

    by_id = {plan.analysis_id: plan.after for plan in plans}
    for table in sorted(staged.rglob("analyses.tsv")):
        rows = read_analyses(table).rows
        write_analysis_columns(table, {
            column: [by_id.get(row["analysis_id"], row).get(column, "") for row in rows]
            for column in SCALE_COLUMNS
        })
    rows = read_analyses(staged / "analyses.tsv").rows
    now = datetime.now(UTC)
    store_id = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["store_id"]
    release_id = f"{store_id}-s-{now:%Y%m%dT%H%M%SZ}"
    entry: dict[str, Any] = {
        "source_release_id": open_store(source).manifest.release_id,
        "source_fingerprint": release_fingerprint(source),
        "increment_release_id": None,
        "added": [],
        "dropped": [],
        "n_analyses_before": len(rows),
        "n_analyses_after": len(rows),
        "source_record": None,
        "reason": f"effect scale corrected for {len(plans)} Analyses",
        "tool": COMMAND,
        "opengwasdb_version": __version__,
        "opengwasdb_git_hash": installed_commit(),
        "at": now.isoformat(),
    }
    record = {"command": COMMAND,
              "analyses": [*lines, *(plan.record(now.isoformat()) for plan in plans)]}

    def edit(path: Path, data: dict[str, Any]) -> None:
        provenance = data.setdefault("provenance", {})
        provenance["lineage"] = [*provenance.get("lineage", []), entry]
        if path.parent == staged:
            provenance[RECORD] = record

    stamp_manifests(staged, release_id, now.isoformat(), edit)
    for holder in _subset_holders(staged):
        # No Variant Index moves, so a subset is still this release's cells: it is renamed to
        # it, as a rewrite's are (ADR 0061), or the Store Reader would call it stale.
        version = json.loads((holder / "manifest.json").read_text(encoding="utf-8"))
        restamp_indexed_subsets(
            holder, release_id=release_id, format_version=str(version["format_version"])
        )
    refresh_overview_html(staged, read_analyses(staged / "analyses.tsv"))
    return release_id


def _subset_holders(release: Path) -> list[Path]:
    """The release's or its Dense Component's directory, where it holds a subset."""
    return [path.parent for path in manifest_paths(release)
            if (path.parent / "data.zarr" / "indexed_subsets").is_dir()]


def record_faults(record: Any) -> list[str]:
    """What a stored `provenance.effect_rescale` holds that this command does not write.
    Which Analyses its lines name is the reader's to check."""
    if not isinstance(record, Mapping) or set(record) != RECORD_KEYS:
        return [f"is {record!r:.120}, not a record holding exactly {sorted(RECORD_KEYS)}"]
    faults = [] if record["command"] == COMMAND else [f"command is {record['command']!r:.80}"]
    if not isinstance(record["analyses"], list):
        return [*faults, f"analyses is {record['analyses']!r:.80}, not a list"]
    for i, line in enumerate(record["analyses"]):
        if not _is_line(line):
            faults.append(f"analyses[{i}] is {line!r:.160}, not a line {COMMAND} writes")
    return faults


def _is_line(line: Any) -> bool:
    return isinstance(line, Mapping) and set(line) == LINE_KEYS and all((
        line["basis"] in _BASES,
        type(line["factor"]) is float and 0 < line["factor"] < math.inf,
        *(isinstance(line[side], Mapping) and set(line[side]) == set(SCALE_COLUMNS)
          for side in ("from", "to")),
        *(isinstance(line[key], str) and bool(line[key]) for key in _LINE_TEXT),
    ))


__all__ = [
    "COMMAND",
    "OPERATION",
    "RECORD",
    "TABLE_COLUMNS",
    "Basis",
    "EffectRescaleRefusal",
    "Rescale",
    "RescaleRun",
    "record_faults",
    "rescale_effects",
    "rescaled",
    "se_arrays",
]
