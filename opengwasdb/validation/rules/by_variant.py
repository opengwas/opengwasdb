"""Rules for a sequence's variant-centric index, `ragged/by_variant/` (spec §11.1, ADR 0074).

The index holds every association of a Ragged component -- a Ragged release's
sequence or a Hybrid's Overflow -- again, sorted by variant, so a lookup by
variant reads one contiguous run (ADR 0060). It is a second copy, so each rule
here is one way the copy could disagree with the Analysis-sorted sequence while
reading as plausible: a run whose bounds are wrong, an Analysis it does not
have, a variant holding a different number of rows, rows out of order inside a
variant, a member present on one side only, a layout its role does not decide,
and codes that differ. The index's own arrays are read through `BY_VARIANT`, a
window at a time. The per-variant counts fold over the association scan, which
already holds every cell's variant, so the sequence is not read again.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterator
from typing import Any

import numpy as np

from opengwasdb.store.arrays import (
    MASK_PLANES,
    R2_PRED,
    inner_chunk_hint_for_path,
    mask_plane,
    role_for_array_path,
)
from opengwasdb.store_reader.arrays import array_length, inner_chunk_of
from opengwasdb.store_reader.encoding import codec as enc_codec
from opengwasdb.store_reader.encoding import plan as enc_plan
from opengwasdb.store_reader.format import parse_format_version
from opengwasdb.store_reader.layout import chunk_layout, shard_layout
from opengwasdb.validation.rule import (
    Check,
    Fold,
    Kind,
    Ride,
    Rider,
    Rule,
    Scan,
    Skip,
    Split,
    Target,
)
from opengwasdb.validation.rules.csr import ARRAYS, LENGTHS
from opengwasdb.validation.rules.encoding import PLAN
from opengwasdb.validation.scans import ASSOCIATIONS, Block, release_rows, sequence_offsets

#: The index's group, beside the sequence it indexes.
GROUP = "by_variant"
#: The rule every other rule here runs after: the index is there to be judged.
PRESENT = "by_variant.present"
#: The rule the index's runs are read after: they bound every row.
OFFSETS = "by_variant.offsets"
#: Index rows one window holds (issue #254).
_WINDOW = 1_000_000
#: What a worker holds a window row by while it reads and measures it: the row's Analysis,
#: position and variant as `int64`, and each copied plane's codes and hashes as 64-bit
#: words, with their temporaries (#599 round 11).
_BYTES_A_ROW = 128
#: What every message here names: the component the index belongs to.
_LABEL = "data.zarr/ragged"


def _block(target: Target) -> Any:
    """The manifest's record of the index: `provenance.ragged.by_variant`."""
    return target.store.manifest.provenance.get("ragged", {}).get("by_variant")


def _index(target: Target) -> Any:
    return target.group[GROUP]


def _n_assoc(target: Target) -> int:
    return int(sequence_offsets(target)[-1])


def index_offsets(target: Target) -> np.ndarray:
    """The index's per-variant run bounds, read once for the run."""
    return target.remember(
        "by_variant/offsets", lambda: np.asarray(_index(target)["offsets"][:], dtype=np.int64)
    )


#: The format from which every Ragged component carries the index (spec §11.1).
_REQUIRED_FROM = (0, 2, 0)


def present(target: Target) -> Iterator[str]:
    """Every Ragged component carries the variant-centric index, in format 0.2.0.

    A 0.1.0 component may lack it (spec §11.1, #380): the index did not exist
    when those releases were built. Its absence there is a skip, with that reason,
    not a pass, and one it does carry is judged like any other. A manifest that
    records an index the release does not carry is wrong in any format.
    """
    if GROUP in target.group:
        return
    if _block(target) is not None:
        yield (
            f"{_LABEL}: the manifest records provenance.ragged.by_variant but the release "
            f"carries no {GROUP} group; the index it describes is absent"
        )
        return
    version = target.store.manifest.format_version
    if parse_format_version(version) < _REQUIRED_FROM:
        raise Skip(
            f"a format {version} component need not carry the variant-centric index (spec §11.1)"
        )
    yield (
        f"{_LABEL}: carries no {GROUP} group; a Ragged component must "
        f"carry the variant-centric index (ADR 0060)"
    )


def provenance(target: Target) -> Iterator[str]:
    """The manifest records the index, and describes the index that is there."""
    block = _block(target)
    if block is None:
        yield (
            f"{_LABEL}/{GROUP}: the release carries a variant index but its "
            "manifest records no provenance.ragged.by_variant block"
        )
        return
    n_axis, n_assoc = release_rows(target), _n_assoc(target)
    if int(block.get("n_axis", -1)) != n_axis or int(block.get("n_rows", -1)) != n_assoc:
        yield (
            f"{_LABEL}: provenance.ragged.by_variant records "
            f"n_axis={block.get('n_axis')!r} n_rows={block.get('n_rows')!r} but the index "
            f"holds {n_axis} variants over {n_assoc} rows"
        )


def offsets(target: Target) -> Iterator[str]:
    """The runs span `[0, n_assoc)` over the variant axis, and every column is that long."""
    index = _index(target)
    bounds = index_offsets(target)
    n_axis, n_assoc = release_rows(target), _n_assoc(target)
    if len(bounds) != n_axis + 1:
        yield (
            f"{_LABEL}/{GROUP}/offsets has {len(bounds)} entries but the variant "
            f"axis is {n_axis} (expected {n_axis + 1})"
        )
    elif int(bounds[0]) != 0 or int(bounds[-1]) != n_assoc:
        yield (
            f"{_LABEL}/{GROUP}/offsets does not span [0, {n_assoc}) "
            f"(starts {int(bounds[0])}, ends {int(bounds[-1])})"
        )
    elif np.any(np.diff(bounds) < 0):
        yield f"{_LABEL}/{GROUP}/offsets is not non-decreasing"
    else:
        yield from _column_lengths(index, n_assoc)


def _column_lengths(index: Any, n_assoc: int) -> Iterator[str]:
    # The mask planes are columns too: a trailing code is a cell the index does not hold.
    for name in ("z", "se", "analysis_index", *(m for m in MASK_PLANES if m in index)):
        if array_length(index[name]) != n_assoc:
            yield (
                f"{_LABEL}/{GROUP}/{name} has {array_length(index[name])} "
                f"entries but the component has {n_assoc} associations"
            )
            return


def members(target: Target) -> Iterator[str]:
    """`eaf`, the imputed mask (`imputed` or `r2_pred`) and `n` are on both sides or neither."""
    index = _index(target)
    for name in ("eaf", *MASK_PLANES, "n"):
        if (name in index) != (name in target.group):
            yield (
                f"{_LABEL}/{GROUP}/{name} is present on one side only; the "
                "component and its variant index must carry the same members"
            )


def layout(target: Target) -> Iterator[str]:
    """Every `by_variant/` array carries the role's decided inner chunk and shard.

    ADR 0060: the index adds no role and no shard policy, and the offsets array's
    1,000-element inner-chunk hint is part of its recorded layout. A conversion
    that reproduced a different chunk from a build would be a layout divergence a
    reader cannot see.
    """
    index = _index(target)
    errors: list[str] = []
    for name in sorted(index.array_keys()):
        _validate_one_index_array(index, name, errors, _LABEL)
    yield from errors


# --- the index's rows, a window at a time ---


@dataclasses.dataclass(frozen=True)
class IndexWindow:
    """One window of the index's rows: each row's Analysis and variant, and the index rows
    it holds, `[lo, hi)`. A rule about consecutive rows compares across a window's edge
    as its measures are added, in window order (`Order`), so no window carries the row
    before it and none is read twice."""

    analysis: np.ndarray
    variant: np.ndarray
    lo: int = 0
    hi: int = 0


def _window_limits(n_rows: int) -> Iterator[tuple[int, int]]:
    """Every window of an index of `n_rows` rows: the one place its size is set."""
    for lo in range(0, n_rows, _WINDOW):
        yield lo, min(lo + _WINDOW, n_rows)


def _n_windows(target: Target) -> int:
    """How many windows `_index_windows` reads for `target`, before a row is read."""
    return sum(1 for _ in _window_limits(_n_assoc(target)))


def _index_windows(target: Target) -> Iterator[IndexWindow]:
    """The index's `analysis_index`, read `_WINDOW` rows at a time, never whole, through
    the split its pass's workers read it by: one process reads the windows they would."""
    split = IndexSplit(target)
    for unit in split.units():
        yield split.read(unit)


@dataclasses.dataclass(frozen=True)
class IndexRows:
    """One window of the index as a worker reads it: its rows, `[lo, hi)`."""

    lo: int
    hi: int


class IndexSplit(Split[IndexWindow]):
    """The index's windows as units a forked worker reads alone (#599 round 11, as
    `SequenceSplit` a sequence's windows).

    The driver hands out bounds only; a worker opens the index for itself after the fork
    and reads its window's `analysis_index`, and its riders read their planes over the
    same rows. The run bounds (`index_offsets`) are read once, where the pass is driven,
    and inherited.
    """

    def __init__(self, target: Target) -> None:
        self.target, self._pid = target, os.getpid()

    @property
    def unit_bytes(self) -> int:
        return min(_WINDOW, max(_n_assoc(self.target), 1)) * _BYTES_A_ROW

    @property
    def result_bytes(self) -> int:
        """A window's outcome: a few totals for each fold and each rider's digest."""
        return 4_096

    def units(self) -> Iterator[IndexRows]:
        for lo, hi in _window_limits(_n_assoc(self.target)):
            yield IndexRows(lo, hi)

    def read(self, unit: IndexRows) -> IndexWindow:
        if os.getpid() != self._pid:
            self.target.reopen()
            self._pid = os.getpid()
        analysis = np.asarray(_index(self.target)["analysis_index"][unit.lo : unit.hi],
                              dtype=np.int64)
        rows = np.arange(unit.lo, unit.hi, dtype=np.int64)
        variant = np.searchsorted(index_offsets(self.target), rows, side="right") - 1
        return IndexWindow(analysis, variant, unit.lo, unit.hi)

    def describe(self, unit: IndexRows) -> str:
        return f"index rows {unit.lo:,} to {unit.hi:,}"


BY_VARIANT: Scan[IndexWindow] = Scan(
    "by_variant", _index_windows, total=_n_windows, split=IndexSplit
)


@dataclasses.dataclass(frozen=True)
class Span:
    """The lowest and highest Analysis named so far."""

    lowest: int = np.iinfo(np.int64).max
    highest: int = np.iinfo(np.int64).min

    def __add__(self, other: Span) -> Span:
        return Span(min(self.lowest, other.lowest), max(self.highest, other.highest))


def _span(_target: Target, window: IndexWindow) -> Span:
    return Span(int(window.analysis.min()), int(window.analysis.max()))


def _judge_span(target: Target, span: Span) -> Iterator[str]:
    """Every row names one of the component's Analyses."""
    n_analyses = len(sequence_offsets(target)) - 1
    if _n_assoc(target) and (span.lowest < 0 or span.highest >= n_analyses):
        yield f"{_LABEL}/{GROUP}/analysis_index is outside the component's {n_analyses} Analyses"


@dataclasses.dataclass(frozen=True)
class Order:
    """Rows whose Analysis falls within their variant's run, and the `(variant, analysis)`
    of the first and last row measured: two windows added in order compare across their
    edge, the last row of one with the first of the next, wherever each was read."""

    n: int = 0
    first: tuple[int, int] | None = None
    last: tuple[int, int] | None = None

    def __add__(self, other: Order) -> Order:
        if other.first is None or other.last is None:
            return self
        if self.last is None:
            return Order(self.n + other.n, other.first, other.last)
        edge = int(self.last[0] == other.first[0] and other.first[1] < self.last[1])
        return Order(self.n + other.n + edge, self.first, other.last)


def _decreasing(_target: Target, window: IndexWindow) -> Order:
    analysis, variant = window.analysis, window.variant
    found = int(np.count_nonzero((variant[1:] == variant[:-1]) & (analysis[1:] < analysis[:-1])))
    if not len(variant):
        return Order(found)
    ends = (int(variant[0]), int(analysis[0])), (int(variant[-1]), int(analysis[-1]))
    return Order(found, *ends)


def _judge_order(_target: Target, total: Order) -> Iterator[str]:
    """Within each variant's run, the rows' Analyses are non-decreasing."""
    if total.n:
        yield f"{_LABEL}/{GROUP}/analysis_index is not non-decreasing within a variant's block"


# --- each variant's run against the sequence, over the association scan ---


@dataclasses.dataclass(frozen=True)
class Histogram:
    """How many cells of the sequence each variant holds, added up window by window.

    A window's measure holds its variants and how many cells each has; the total
    holds one count per variant, filled in place as each window is added, so it
    never costs more than one entry per variant. The zero holds nothing, and is
    never written to.
    """

    counts: np.ndarray | None = None
    values: np.ndarray | None = None
    multiplicity: np.ndarray | None = None
    n_axis: int = 0

    def __add__(self, other: Histogram) -> Histogram:
        counts = self.counts if self.counts is not None else np.zeros(other.n_axis, np.int64)
        if other.values is not None and other.multiplicity is not None:
            np.add.at(counts, other.values, other.multiplicity)
        return Histogram(counts)


def _variant_counts(target: Target, block: Block) -> Histogram:
    """The window's cells per variant. A variant outside the axis is not counted: it
    holds no index run, so the disagreement is reported against the run it lacks."""
    assert block.variant is not None
    n_axis = release_rows(target)
    variant = block.variant[(block.variant >= 0) & (block.variant < n_axis)]
    values, multiplicity = np.unique(variant, return_counts=True)
    return Histogram(None, values.astype(np.int64), multiplicity.astype(np.int64), n_axis)


def _judge_counts(target: Target, total: Histogram) -> Iterator[str]:
    """Every variant holds as many index rows as the sequence holds cells."""
    bounds = index_offsets(target)
    held = np.diff(bounds)
    counts = total.counts if total.counts is not None else np.zeros(len(held), dtype=np.int64)
    if not np.array_equal(held, counts):
        differing = int(np.argmax(held != counts))
        yield (
            f"{_LABEL}/{GROUP}/offsets: variant {differing} holds "
            f"{int(bounds[differing + 1] - bounds[differing])} rows but the "
            f"Analysis-sorted planes hold {int(counts[differing])}"
        )


def sample(target: Target) -> Iterator[str]:
    """Sampled cells of the index hold the codes the sequence holds (spec §11.1)."""
    errors: list[str] = []
    _validate_variant_index_sample(
        target.group,
        _index(target),
        sequence_offsets(target),
        index_offsets(target),
        target.encoding,
        _n_assoc(target),
        errors,
        _LABEL,
    )
    yield from errors


def _code_differs(a: Any, b: Any) -> bool:
    """True when stored codes a and b differ, treating NaN == NaN."""
    if a == b:
        return False
    try:
        return not (np.isnan(a) and np.isnan(b))
    except (TypeError, ValueError):
        return True


def _sample_non_empty_variants(by_offsets: np.ndarray, sample_variants: int) -> np.ndarray:
    """Deterministic selection of non-empty variant indices for sampled validation."""
    widths = np.diff(by_offsets)
    non_empty = np.where(widths > 0)[0]
    if len(non_empty) <= sample_variants:
        return non_empty
    rng = np.random.default_rng(0)
    chosen = rng.choice(non_empty, size=sample_variants - 2, replace=False)
    return np.unique(np.concatenate([[non_empty[0], non_empty[-1]], chosen]))


def _check_z_overflow(
    root: Any, index: Any, b_z: Any, tag: str, s_idx: int, src_idx: int
) -> str | None:
    if b_z != enc_plan.Z_OVERFLOW:
        return None
    idx_v = enc_codec.ZOverflowTable.open(index).lookup(np.array([s_idx]))
    src_v = enc_codec.ZOverflowTable.open(root).lookup(np.array([src_idx]))
    return f"{tag} z overflow value != Analysis-sorted table" if idx_v != src_v else None


def _check_eaf_exception(
    root: Any, index: Any, b_eaf: Any, tag: str, s_idx: int, src_idx: int
) -> str | None:
    if b_eaf != enc_plan.EAF_EXCEPTION:
        return None
    idx_v = enc_codec.EafExceptionTable.open(index).lookup(np.array([s_idx]))
    src_v = enc_codec.EafExceptionTable.open(root).lookup(np.array([src_idx]))
    return f"{tag} eaf exception value != Analysis-sorted table" if idx_v != src_v else None


def _check_se_exception(
    root: Any, index: Any, b_se: Any, tag: str, s_idx: int, src_idx: int
) -> str | None:
    if b_se != enc_plan.SE_EXCEPTION:
        return None
    idx_v = enc_codec.SeExceptionTable.open(index).lookup(np.array([s_idx]))
    src_v = enc_codec.SeExceptionTable.open(root).lookup(np.array([src_idx]))
    return f"{tag} se exception value != Analysis-sorted table" if idx_v != src_v else None


def _check_cell_exceptions(
    root: Any,
    index: Any,
    encoding: enc_plan.StoreEncoding,
    b_z: Any,
    b_se: Any,
    b_eaf: Any,
    tag: str,
    s_idx: int,
    src_idx: int,
) -> str | None:
    """Validate exception-table values at an exception cell; returns an error string or None."""
    if encoding.z.is_fixed_point:
        err = _check_z_overflow(root, index, b_z, tag, s_idx, src_idx)
        if err is not None:
            return err
    if encoding.eaf.is_residual and b_eaf is not None:
        err = _check_eaf_exception(root, index, b_eaf, tag, s_idx, src_idx)
        if err is not None:
            return err
    if encoding.se.is_residual:
        return _check_se_exception(root, index, b_se, tag, s_idx, src_idx)
    return None


def _check_cell_codes(
    root: Any,
    b_z: Any,
    b_se: Any,
    b_eaf: Any,
    b_imp: Any,
    tag: str,
    src_idx: int,
    b_n: Any = None,
) -> str | None:
    """Compare raw stored codes for equality, returning an error string on mismatch."""
    if _code_differs(b_z, root["z"][src_idx]):
        return f"{tag} z code {b_z!r} != source {root['z'][src_idx]!r}"
    if _code_differs(b_se, root["se"][src_idx]):
        return f"{tag} se code {b_se!r} != source {root['se'][src_idx]!r}"
    for name, code in (("eaf", b_eaf), ("n", b_n)):
        if code is not None and _code_differs(code, root[name][src_idx]):
            return f"{tag} {name} code {code!r} != source {root[name][src_idx]!r}"
    return _check_mask_code(root, b_imp, tag, src_idx)


def _check_mask_code(root: Any, b_imp: Any, tag: str, src_idx: int) -> str | None:
    """The imputed mask's code in the copy against the source's, whichever plane holds it."""
    mask = mask_plane(root)
    if b_imp is not None and mask is not None and b_imp != root[mask][src_idx]:
        return f"{tag} {mask} {b_imp!r} != source {root[mask][src_idx]!r}"
    return None


@dataclasses.dataclass(frozen=True)
class _SampledCell:
    """One index row of a sampled variant, with the codes it holds."""

    variant: int
    analysis: int
    #: The row's position in the index, which its exception tables are keyed by.
    ordinal: int
    codes: tuple[Any, Any, Any, Any, Any]


#: The index columns a sampled cell's codes are read from, in its `codes` order.


def _index_columns(root: Any, index: Any, rows: np.ndarray) -> dict[str, np.ndarray]:
    """The index's columns at `rows`, each read once. `eaf`, `imputed` and `n` are
    read only where both sides hold them, since only then are they compared."""
    shared = [name for name in ("eaf", *MASK_PLANES, "n") if name in index and name in root]
    return {
        name: np.asarray(index[name].oindex[rows])
        for name in ("analysis_index", "z", "se", *shared)
    }


def _codes_at(columns: dict[str, np.ndarray], k: int) -> tuple[Any, Any, Any, Any, Any]:
    held = {name: columns[name][k] for name in columns}
    mask = mask_plane(held)
    code = None if mask is None else held[mask]
    return held["z"], held["se"], held.get("eaf"), code, held.get("n")


def _sampled_cells(
    root: Any, index: Any, by_offsets: np.ndarray, variants: list[int]
) -> list[_SampledCell]:
    """Every index row of each sampled variant, in sampled-variant order."""
    bounds = [(int(by_offsets[v]), int(by_offsets[v + 1])) for v in variants]
    rows = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in bounds])
    columns = _index_columns(root, index, rows)
    analyses = columns["analysis_index"].astype(np.int32)
    cells: list[_SampledCell] = []
    for v, (s, e) in zip(variants, bounds, strict=True):
        for row in range(s, e):
            k = len(cells)
            cells.append(_SampledCell(v, int(analyses[k]), row, _codes_at(columns, k)))
    return cells


def _source_positions(
    root: Any, offsets: np.ndarray, cells: list[_SampledCell]
) -> dict[tuple[int, int], int]:
    """Where each sampled cell sits in the Analysis-sorted planes, or -1 where it is not.

    Each Analysis's segment is read once, for every sampled variant it holds,
    rather than once for each.
    """
    wanted: dict[int, list[int]] = {}
    for cell in cells:
        wanted.setdefault(cell.analysis, []).append(cell.variant)
    found: dict[tuple[int, int], int] = {}
    for a, variants in wanted.items():
        cs, ce = int(offsets[a]), int(offsets[a + 1])
        src_vi = np.asarray(root["variant_index"][cs:ce], dtype=np.int32)
        for v in variants:
            pos = int(np.searchsorted(src_vi, v))
            held = pos < len(src_vi) and src_vi[pos] == v
            found[(v, a)] = cs + pos if held else -1
    return found


class _Gathered:
    """The sequence's codes at the sampled cells, each plane read once, not a cell at a time.

    Indexed as the sequence is, `gathered["z"][position]`, and each code comes back
    as the 0-d array a single-cell Zarr read returns, so a finding names a code in
    exactly the words it always has.
    """

    _PLANES = ("z", "se", "eaf", "n", *MASK_PLANES)

    def __init__(self, root: Any, positions: list[int]) -> None:
        wanted = np.asarray(sorted(set(positions)), dtype=np.int64)
        self._where = {int(p): i for i, p in enumerate(wanted)}
        self._codes = {
            name: np.asarray(root[name].oindex[wanted])
            for name in self._PLANES
            if name in root and len(wanted)
        }

    def __contains__(self, name: str) -> bool:
        return name in self._codes

    def __getitem__(self, name: str) -> _GatheredPlane:
        return _GatheredPlane(self._codes[name], self._where)


class _GatheredPlane:
    def __init__(self, codes: np.ndarray, where: dict[int, int]) -> None:
        self._codes, self._where = codes, where

    def __getitem__(self, position: int) -> np.ndarray:
        return np.asarray(self._codes[self._where[position]])


def _validate_one_cell(
    root: Any,
    gathered: _Gathered,
    index: Any,
    encoding: enc_plan.StoreEncoding,
    label: str,
    cell: _SampledCell,
    src_pos: int,
) -> str | None:
    v, a = cell.variant, cell.analysis
    if src_pos < 0:
        return (
            f"{label}/{GROUP}: variant {v} in Analysis {a} is missing "
            "from the Analysis-sorted planes"
        )
    tag = f"{label}/{GROUP}: (variant={v}, analysis={a})"
    b_z, b_se, b_eaf, b_imp, b_n = cell.codes
    err = _check_cell_codes(gathered, b_z, b_se, b_eaf, b_imp, tag, src_pos, b_n)
    if err is not None:
        return err
    return _check_cell_exceptions(
        root, index, encoding, b_z, b_se, b_eaf, tag, cell.ordinal, src_pos
    )


def _validate_variant_index_sample(
    root: Any,
    index: Any,
    offsets: np.ndarray,
    by_offsets: np.ndarray,
    encoding: enc_plan.StoreEncoding,
    n_assoc: int,
    errors: list[str],
    label: str,
    *,
    sample_variants: int = 100,
) -> None:
    """Sampled cell comparison: cells in `by_variant` match the Analysis-sorted planes.

    The first disagreement, in sampled-variant order, is the one reported.
    """
    if n_assoc == 0:
        return
    variants = [int(v) for v in _sample_non_empty_variants(by_offsets, sample_variants)]
    cells = _sampled_cells(root, index, by_offsets, variants)
    positions = _source_positions(root, offsets, cells)
    gathered = _Gathered(root, [p for p in positions.values() if p >= 0])
    for cell in cells:
        err = _validate_one_cell(
            root, gathered, index, encoding, label, cell, positions[(cell.variant, cell.analysis)]
        )
        if err is not None:
            errors.append(err)
            return


def _validate_one_index_array(index: Any, name: str, errors: list[str], label: str) -> None:
    """One `by_variant/` array's inner chunk and shard against its role policy."""
    path = f"ragged/by_variant/{name}"
    role = role_for_array_path(path)
    if role is None:
        errors.append(f"{label}/{path}: no ArrayRole is registered for this path")
        return
    array = index[name]
    shape = tuple(int(size) for size in array.shape)
    expected = chunk_layout(role, shape, hint=inner_chunk_hint_for_path(path))
    if tuple(inner_chunk_of(array)) != expected:
        errors.append(
            f"{label}/{path}: inner chunk {tuple(inner_chunk_of(array))} != the "
            f"role policy's {expected}"
        )
    expected_shard = shard_layout(role, shape, inner_chunk=expected)
    if array.shards is not None and tuple(int(s) for s in array.shards) != expected_shard:
        errors.append(
            f"{label}/{path}: shard {tuple(int(s) for s in array.shards)} != the "
            f"role policy's {expected_shard}"
        )


_INDEXED = (PRESENT, OFFSETS)

#: The rules about the index's own arrays, which read nothing of the sequence's.
CHECKS: tuple[Rule, ...] = (
    Check(name=PRESENT, kinds=Kind.CSR, after=(ARRAYS,), run=present),
    Check(name="by_variant.provenance", kinds=Kind.CSR, after=(PRESENT, LENGTHS), run=provenance),
    Check(name=OFFSETS, kinds=Kind.CSR, after=(PRESENT, LENGTHS), run=offsets),
    Check(name="by_variant.members", kinds=Kind.CSR, after=(PRESENT,), run=members),
    Check(name="by_variant.layout", kinds=Kind.CSR, after=(PRESENT,), run=layout),
    Fold(
        name="by_variant.analyses",
        kinds=Kind.CSR,
        after=_INDEXED,
        scan=BY_VARIANT,
        zero=Span(),
        measure=_span,
        judge=_judge_span,
    ),
    Fold(
        name="by_variant.order",
        kinds=Kind.CSR,
        after=_INDEXED,
        scan=BY_VARIANT,
        zero=Order(),
        measure=_decreasing,
        judge=_judge_order,
    ),
)

#: What `_mix` multiplies a cell's Analysis by before adding its variant.
_ANALYSIS_STRIDE = np.uint64(0x9E3779B97F4A7C15)


def _mix(x: np.ndarray) -> np.ndarray:
    """SplitMix64's finaliser over ``uint64`` values, wrapping, element-wise."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return np.asarray(x ^ (x >> np.uint64(31)), dtype=np.uint64)


def _cells_digest(analysis: np.ndarray, variant: np.ndarray, codes: np.ndarray) -> int:
    """The wrapping sum of one hash per cell of `(Analysis, variant, code)`: the same for
    the same cells in any order. A code is hashed by its value as `float64`, NaN as one NaN,
    so a plane's missing code is one code whichever copy holds it."""
    values = np.asarray(codes).astype(np.float64)
    values = np.where(np.isnan(values), np.nan, values)
    key = _mix(
        np.asarray(analysis).astype(np.uint64) * _ANALYSIS_STRIDE
        + np.asarray(variant).astype(np.uint64)
    )
    return int(np.sum(_mix(key ^ values.view(np.uint64)), dtype=np.uint64))


@dataclasses.dataclass(frozen=True)
class PlaneDigest:
    """Per plane, the order-independent digest of every cell's code (`_cells_digest`)."""

    sums: tuple[tuple[str, int], ...] = ()

    def __add__(self, other: PlaneDigest) -> PlaneDigest:
        merged = dict(self.sums)
        for name, value in other.sums:
            merged[name] = (merged.get(name, 0) + value) % 2**64
        return PlaneDigest(tuple(sorted(merged.items())))


def _copied_planes(target: Target) -> tuple[str, ...]:
    """The per-association planes both the sequence and its index hold, whose codes the
    index must copy: `n` and the mask plane (`imputed` or `r2_pred`)."""
    index = _index(target)
    return tuple(p for p in ("n", *MASK_PLANES) if p in target.group and p in index)


def _sequence_codes(block: Block, plane: str) -> np.ndarray | None:
    """One block's stored codes of `plane`, as the scan read them."""
    if plane == "n":
        return block.n_codes  # the block's one read of it, which `sample_size` shares
    return block.r2_codes if plane == R2_PRED else block.mask


def _sequence_digest(target: Target, block: Block) -> PlaneDigest:
    assert block.analysis is not None and block.variant is not None
    sums = []
    for plane in _copied_planes(target):
        codes = _sequence_codes(block, plane)
        if codes is not None:
            sums.append((plane, _cells_digest(block.analysis, block.variant, codes)))
    return PlaneDigest(tuple(sorted(sums)))


def _window_digest(target: Target, planes: tuple[str, ...], window: IndexWindow) -> PlaneDigest:
    """The digest of one index window's copied planes, read over the window's rows."""
    index = _index(target)
    return PlaneDigest(tuple(sorted(
        (p, _cells_digest(window.analysis, window.variant, index[p][window.lo : window.hi]))
        for p in planes
    )))


def _index_digest(target: Target) -> PlaneDigest:
    """The same digest of the index's rows, read a window at a time, never whole: what
    `by_variant.planes` reads for itself where it rode no whole pass of the index."""
    total, planes = PlaneDigest(), _copied_planes(target)
    if not planes:
        return total
    for window in _index_windows(target):
        total = total + _window_digest(target, planes, window)
    return total


#: Where the index's pass leaves its digest for `by_variant.planes`.
_INDEX_DIGEST = "by_variant.planes/index"


class _IndexDigest(Rider[IndexWindow]):
    """The index's digest, taken in the windows its own pass reads (#599 round 11).

    A window's part is made wherever the window was read, over the same rows, so each
    copied plane is read once a window and `analysis_index` once in all. The parts are
    joined in window order; once they reach the index's last row the digest is left for
    the rule, and a pass that stops short leaves nothing.
    """

    def __init__(self, target: Target, planes: tuple[str, ...]) -> None:
        self.target, self.planes, self.n_rows = target, planes, _n_assoc(target)
        self.total, self.next = PlaneDigest(), 0

    def part(self, block: IndexWindow) -> tuple[int, int, PlaneDigest]:
        return block.lo, block.hi, _window_digest(self.target, self.planes, block)

    def join(self, part: tuple[int, int, PlaneDigest]) -> None:
        lo, hi, digest = part
        if lo != self.next:
            raise ValueError(f"index rows {lo:,} to {hi:,} do not follow row {self.next:,}")
        self.total, self.next = self.total + digest, hi
        if hi == self.n_rows:
            total = self.total
            self.target.remember(_INDEX_DIGEST, lambda: total)


def _board_index_digest(target: Target) -> Rider[IndexWindow] | None:
    planes = _copied_planes(target)
    return _IndexDigest(target, planes) if planes else None


def _judge_planes(target: Target, sequence: PlaneDigest) -> Iterator[str]:
    """The index holds each association's `n` and mask codes as the sequence does: every
    row, where `by_variant.sample` compares a sample (spec §11.1)."""
    ridden: PlaneDigest | None = target.forget(_INDEX_DIGEST)
    held = dict((ridden if ridden is not None else _index_digest(target)).sums)
    for plane, digest in sequence.sums:
        if held.get(plane) != digest:
            yield (
                f"{_LABEL}/{GROUP}/{plane}: its codes are not the Analysis-sorted planes' "
                f"for the same associations ({_LABEL}/{plane})"
            )


#: The rule holding each variant's run to the sequence, over its one read.
COUNTS: Rule = Fold(
    name="by_variant.counts",
    kinds=Kind.CSR,
    after=(ARRAYS, LENGTHS, *PLAN, *_INDEXED),
    scan=ASSOCIATIONS,
    zero=Histogram(),
    measure=_variant_counts,
    judge=_judge_counts,
)

#: The index's copies of `n` and the mask plane held to the sequence's, every row of
#: them, once each variant's run holds as many rows as the sequence holds cells.
PLANES: Rule = Fold(
    name="by_variant.planes",
    kinds=Kind.CSR,
    after=(ARRAYS, LENGTHS, *PLAN, *_INDEXED, "by_variant.counts"),
    scan=ASSOCIATIONS,
    zero=PlaneDigest(),
    measure=_sequence_digest,
    judge=_judge_planes,
    ride=Ride(BY_VARIANT, _board_index_digest),
)

#: The sampled comparison, once every rule about the index's shape has passed, and
#: the sequence's exact-value tables, which it compares the index's against, agree
#: with the cells the sequence marks.
SAMPLE: Rule = Check(
    name="by_variant.sample",
    kinds=Kind.CSR,
    after=(
        *_INDEXED,
        "by_variant.provenance",
        "by_variant.members",
        "by_variant.layout",
        "by_variant.analyses",
        "by_variant.order",
        "by_variant.counts",
        "side_tables.z_overflow",
        "side_tables.eaf_exceptions",
        "side_tables.se_exceptions",
    ),
    run=sample,
)
