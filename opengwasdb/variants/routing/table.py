"""Pass 2's lookup: each source key's place on the Variant Index, fork-safe.

A `RouteTable` is built once, in the parent, from a routing's site map and
the axes a build stores. It holds numpy arrays and one ``bytes`` only -- each
Routing Key as a sorted ``uint64`` (`IntegerKeyCodec`), a parallel target,
axis and re-orientation array, and the full keys of the entries whose integer
is a hash -- so a forked Pass 2 worker searches it without touching the
per-element reference counts a dict or an object array would copy page by
page (issue 043 item 2). A hash only narrows the search: a hashed row is
matched to an entry only when their full Routing Keys are equal (issue #316).

`RouteTable.route_reader` routes one Analysis: from its reader's own
association batches where it offers them (#318), and otherwise from its
associations, read one at a time into fixed-size batches
(`RouteTable.route_column`), so a worker never holds a genome-wide source as
Python lists. Either way it returns each axis's rows with each index's
duplicates resolved
(`collapse_duplicates`): rows that agree collapse to the first, and rows that
disagree are all dropped, since no row says which is right (ADR 0072, D5). An
indel's ALID spells its reference allele first (ADR 0079), so an insertion and
a deletion at one position reach two places.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np

from opengwasdb.readers import orientation
from opengwasdb.readers.interface import (
    AssociationBatch,
    ReaderAssociation,
    SourceReader,
    StreamTally,
    association_batches,
    batched,
    declared_batches,
    reader_declaration,
    reader_label,
    said_declarations,
)
from opengwasdb.variants.routing import keys as routing_keys
from opengwasdb.variants.routing.cpra import (
    ADMITS,
    ADMITS_UNPLACED,
    CHANGED,
    DROPS,
    verdict_column,
)
from opengwasdb.variants.routing.keys import (
    IntegerKeyCodec,
    IntegerKeys,
    KeyHash,
    SourceKey,
    hash_tagged,
    raw_site_key,
    routing_key,
    split_raw_site_key,
)
from opengwasdb.variants.routing.unplaced import rsid_number

log = logging.getLogger(__name__)

# A reader's associations are read into fixed-size batches so a worker never
# materialises a whole (genome-wide) source as Python lists at once -- peak
# per-worker memory is one batch of columns plus the accumulated matched rows
# (issue 043).
_RESOLVE_BATCH = 250_000

#: Sites encoded at a time while a table is built, so the parent never holds
#: a genome's sites as four more lists at once.
_ENCODE_BATCH = 1 << 20


def _empty_index() -> np.ndarray:
    return np.empty(0, dtype=np.int64)


def _empty_stat() -> np.ndarray:
    return np.empty(0, dtype=np.float32)


#: Says which rows of one batch to route; True keeps a row.
Admit = Callable[[AssociationBatch], np.ndarray]


@dataclass(frozen=True)
class Placed:
    """One axis's rows for one Analysis, each index's duplicates resolved.

    ``index`` is a position on that axis, in the stream order of the kept
    rows. ``z`` and ``eaf`` follow the stored alleles; ``se`` is the
    source's. An index more than one association reached keeps the first of
    them when all agree on z and SE, and ``collapsed`` counts the rest. When
    they disagree none is kept: ``conflicting`` holds those indices, and
    ``dropped`` the index of every row dropped for them, in stream order.
    ``n`` is each kept row's own sample size, NaN where it reports none, and None where
    no row routed reports one (ADR 0117): a swap leaves it as it is, and an index whose
    rows collapse keeps its first row's, as its frequency is kept.
    """

    index: np.ndarray
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    conflicting: np.ndarray = field(default_factory=_empty_index)
    dropped: np.ndarray = field(default_factory=_empty_index)
    collapsed: int = 0
    n: np.ndarray | None = None


@dataclass(frozen=True)
class Unmatched:
    """The associations no axis holds, in stream order, by the coordinate each
    was routed by.

    Kept only by a table built with ``keep_unmatched``; otherwise empty, and
    only counted. Not deduplicated, and in the reader's orientation.
    ``chromosome``, ``position``, ``ref`` and ``alt`` are each row's, as its
    batch held them, the alleles as the source spells them. `keys` spells each
    row as its Routing Key, formed when first asked for: a Hybrid fold encodes
    an off-reference row from its fields (`unknown_keys.encode_fields`) and
    forms a key only for a row it hashes or names (#318). `conflicting` names
    the keys more than one kept association reached with a different z or SE,
    by `collapse_duplicates`' rule, as `Placed.conflicting` names an axis's
    indices; all their rows are still here. `n` is each row's own sample size, NaN where
    it reports none, and None where no row reports one (ADR 0117): an off-reference row a
    Hybrid fold places keeps it, as a placed row does (`Placed.n`).
    """

    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    chromosome: Sequence[str]
    position: Sequence[int]
    ref: Sequence[str]
    alt: Sequence[str]
    #: Each row's declaration, where its batch said it (`AssociationBatch.declared`):
    #: what a 0.4.0 build counts a dropped row of a tuple routed per declaration by.
    declared: np.ndarray | None = None
    n: np.ndarray | None = None

    def __post_init__(self) -> None:
        # A row's statistics read against another row's coordinate would
        # spill an association under the wrong key, so a ragged one is refused.
        lengths = {len(values) for values in vars(self).values() if values is not None}
        if len(lengths) != 1:
            raise ValueError(f"unmatched rows hold {sorted(lengths)} values across their fields")

    @classmethod
    def none(cls) -> Unmatched:
        """No association: what a column that keeps no unmatched row holds."""
        empty = _empty_stat()
        return cls(empty, empty, empty, chromosome=[], position=[], ref=[], alt=[])

    def __len__(self) -> int:
        return len(self.z)

    def key_at(self, row: int) -> str:
        """Row ``row``'s Routing Key."""
        site = (self.chromosome[row], self.position[row], self.ref[row], self.alt[row])
        return routing_key(site)

    @cached_property
    def keys(self) -> list[str]:
        """Each row's Routing Key, in order."""
        return [self.key_at(row) for row in range(len(self))]

    def raw_keys_of(self, wanted: Collection[str]) -> frozenset[str]:
        """The rows whose Routing Key is in ``wanted``, each as ``chrom:pos:ref:alt``
        the way its source spells it: the identity of the row a gate dropped, which
        its case-folded Routing Key does not keep (#325)."""
        return frozenset(
            raw_site_key(
                (self.chromosome[row], int(self.position[row]), self.ref[row], self.alt[row])
            )
            for row, key in enumerate(self.keys)
            if key in wanted
        )

    @cached_property
    def conflicting(self) -> list[str]:
        return _conflicting_keys(self.keys, (self.z, self.se))

    def split(self, wanted: Collection[str]) -> tuple[Unmatched, Unmatched]:
        """The rows whose Routing Key is in ``wanted``, and the rest, each in stream
        order. A key is formed only for a row at a position some wanted key names, so
        a fold's rows stay unkeyed (#318)."""
        positions = np.fromiter(
            {int(key.split(":", 2)[1]) for key in wanted}, dtype=np.int64, count=-1
        )
        near = np.flatnonzero(np.isin(np.asarray(self.position, dtype=np.int64), positions))
        hit = np.zeros(len(self), dtype=bool)
        hit[[row for row in near.tolist() if self.key_at(row) in wanted]] = True
        if not hit.any():
            return Unmatched.none(), self
        return self._rows(np.flatnonzero(hit)), self._rows(np.flatnonzero(~hit))

    def _rows(self, rows: np.ndarray) -> Unmatched:
        picked = rows.tolist()
        return Unmatched(
            self.z[rows], self.se[rows], self.eaf[rows],
            chromosome=[self.chromosome[row] for row in picked],
            position=[self.position[row] for row in picked],
            ref=[self.ref[row] for row in picked],
            alt=[self.alt[row] for row in picked],
            declared=None if self.declared is None else self.declared[rows],
            n=None if self.n is None else self.n[rows],
        )


@dataclass(frozen=True)
class RoutedColumn:
    """One Analysis routed: a `Placed` per axis, and what no axis holds; and, on a CPRA
    table, how many of its placed rows are declared rows of a lifted SNV whose REF was
    taken from GRCh38 (``lift_reference_changed``, #540), before duplicates resolve.

    ``hm_unplaced`` names, as the reader spelt each, the rows its harmoniser placed
    nowhere that did not check out against dbSNP, or that reach a CPRA an ordinary row of
    the column is placed at: dropped before Association Admission judged them, as every
    such row was before (#542). ``hm_unplaced_verified`` counts the rest that admission
    kept, placed, before duplicates resolve."""

    placed: tuple[Placed, ...]
    unmatched: Unmatched
    n_unmatched: int
    lift_reference_changed: int = 0
    hm_unplaced: tuple[str, ...] = ()
    hm_unplaced_verified: int = 0


@dataclass(frozen=True)
class Duplicates:
    """How one stream's rows for repeated places resolve.

    ``keep`` holds the positions kept, in stream order: each place's first row,
    unless the place conflicts. ``conflicting`` holds, sorted, the places whose
    rows disagree on z or SE, and ``dropped`` the position of every row at
    one, in stream order. ``collapsed`` counts the rows that agreed with the
    row their place kept and so are not kept as rows of their own.
    """

    keep: np.ndarray
    conflicting: np.ndarray
    dropped: np.ndarray
    collapsed: int


def collapse_duplicates(
    place: np.ndarray, z: np.ndarray, se: np.ndarray, code: np.ndarray | None = None
) -> Duplicates:
    """Resolve the rows that share a place: agreeing ones collapse, conflicting ones go.

    Rows agree when z and SE are equal, NaN agreeing with NaN, and, where `code` is given (a
    0.4.0 fill's r2_pred code), the codes are equal too: a fill's score is part of what it
    says, so no code is kept by arrival order. The frequency is
    annotation, not the finding (ADR 0036), so a pair that differs only there
    is one association, and its first row's frequency is kept. A place whose
    rows disagree keeps none of them, because nothing in the rows says which
    is right (ADR 0072, D5). An insertion and a deletion at one position are
    two places, since an indel's ALID spells its reference allele first (ADR
    0079).
    """
    # One stable sort finds the repeated places; only their rows are compared,
    # so a column with few duplicates costs what last-wins cost, not a gather
    # of every row (#357: ~340 MB a worker on a 21 M-row FinnGen column).
    n = len(place)
    order = np.argsort(place, kind="stable")
    ordered = place[order]
    repeats = ordered[1:] == ordered[:-1]
    if not repeats.any():
        return Duplicates(np.arange(n), place[:0], np.empty(0, dtype=np.intp), 0)
    shared = np.zeros(n, dtype=bool)
    shared[1:] |= repeats
    shared[:-1] |= repeats
    at = np.flatnonzero(shared)
    rows, places = order[at], ordered[at]
    starts = np.concatenate(([True], places[1:] != places[:-1]))
    group = np.cumsum(starts) - 1
    firsts = rows[starts]  # the stable sort keeps each place's rows in stream order
    conflicted = _disagreeing(group, rows, firsts, z, se, code)
    dropped = np.sort(rows[conflicted[group]])
    keep = np.ones(n, dtype=bool)
    keep[rows] = False
    keep[firsts[~conflicted]] = True
    collapsed = len(rows) - len(dropped) - int((~conflicted).sum())
    return Duplicates(np.flatnonzero(keep), places[starts][conflicted], dropped, collapsed)


def _disagreeing(
    group: np.ndarray,
    rows: np.ndarray,
    firsts: np.ndarray,
    z: np.ndarray,
    se: np.ndarray,
    code: np.ndarray | None = None,
) -> np.ndarray:
    """Per place, whether any of its rows disagrees with its first on z, SE or code."""
    origin = firsts[group]
    agrees = _equal(z[rows], z[origin]) & _equal(se[rows], se[origin])
    if code is not None:
        agrees &= code[rows] == code[origin]
    disagreeing = np.zeros(len(firsts), dtype=bool)
    disagreeing[group[~agrees]] = True
    return disagreeing


def _equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    same: np.ndarray = (a == b) | (np.isnan(a) & np.isnan(b))
    return same


def _placed(
    index: np.ndarray, z: np.ndarray, se: np.ndarray, eaf: np.ndarray, *,
    n: np.ndarray | None = None,
) -> Placed:
    """One axis's rows with each index's duplicates resolved, and the conflicts named.
    A row's N goes where the row goes (ADR 0117)."""
    if len(index) == 0:
        return Placed(index, z, se, eaf, n=n)
    found = collapse_duplicates(index, z, se)
    keep = found.keep
    return Placed(
        index[keep], z[keep], se[keep], eaf[keep],
        found.conflicting, index[found.dropped], found.collapsed,
        None if n is None else n[keep],
    )


def _joined_sizes(parts: list[tuple[np.ndarray, ...]], sizes: list[np.ndarray | None]) -> (
    np.ndarray | None
):
    """One axis's N across its parts, NaN for a part whose batch reported none; None where
    no part's did, so a source with no N costs its route nothing (ADR 0117)."""
    if all(size is None for size in sizes):
        return None
    return np.concatenate([
        np.full(len(part[0]), np.nan) if size is None else size
        for part, size in zip(parts, sizes, strict=True)
    ])


def _declared_rows(rows: list[AssociationBatch]) -> np.ndarray | None:
    """``rows``' declarations, None unless every batch declares its rows."""
    said = [batch.declared for batch in rows if batch.declared is not None]
    return np.concatenate(said).astype(bool) if said and len(said) == len(rows) else None


def _batch_sizes(rows: list[AssociationBatch]) -> np.ndarray | None:
    """``rows``' N, NaN for a batch that reports none; None where none does."""
    sizes = [None if batch.n is None else np.asarray(batch.n, np.float64) for batch in rows]
    return _joined_sizes([(np.asarray(batch.z),) for batch in rows], sizes)


class _Collected:
    """One column's matched parts per axis, and its unmatched rows."""

    def __init__(self, n_axes: int, keep_unmatched: bool) -> None:
        self.parts: list[list[tuple[np.ndarray, ...]]] = [[] for _ in range(n_axes)]
        #: Each part's rows' own N, None for a part whose batch reported none (ADR 0117).
        self.sizes: list[list[np.ndarray | None]] = [[] for _ in range(n_axes)]
        self.keep_unmatched = keep_unmatched
        self.unmatched_rows: list[AssociationBatch] = []
        self.unmatched_parts: list[tuple[np.ndarray, ...]] = []
        self.n_unmatched = 0
        self.n_reference_changed = 0
        self.hm_unplaced: list[str] = []
        self.n_unplaced_verified = 0

    def add_placed(
        self, axis: int, part: tuple[np.ndarray, ...], n: np.ndarray | None = None
    ) -> None:
        if len(part[0]):
            self.parts[axis].append(part)
            self.sizes[axis].append(n)

    def occupied(self) -> list[np.ndarray]:
        """Each axis's targets the rows placed so far reach, sorted and distinct."""
        return [np.unique(_joined(parts, (_empty_index(),))[0]) for parts in self.parts]

    def add_unmatched(self, rows: AssociationBatch, part: tuple[np.ndarray, ...]) -> None:
        if len(part[0]):
            self.unmatched_rows.append(rows)
            self.unmatched_parts.append(part)

    def _unmatched(self, statistics: tuple[np.ndarray, ...]) -> Unmatched:
        """The rows no axis holds, with their coordinates, declarations and N."""
        z, se, eaf = _joined(self.unmatched_parts, statistics)
        rows = self.unmatched_rows
        chromosome, position, ref, alt = (
            _chained([getattr(batch, name) for batch in rows])
            for name in ("chromosome", "position", "ref", "alt")
        )
        return Unmatched(
            z, se, eaf, chromosome=chromosome, position=position, ref=ref, alt=alt,
            declared=_declared_rows(rows), n=_batch_sizes(rows),
        )

    def column(self) -> RoutedColumn:
        statistics = (_empty_stat(), _empty_stat(), _empty_stat())
        placed = tuple(
            _placed(*_joined(parts, (_empty_index(), *statistics)), n=_joined_sizes(parts, sizes))
            for parts, sizes in zip(self.parts, self.sizes, strict=True)
        )
        unmatched = self._unmatched(statistics)
        return RoutedColumn(
            placed=placed, unmatched=unmatched, n_unmatched=self.n_unmatched,
            lift_reference_changed=self.n_reference_changed,
            hm_unplaced=tuple(self.hm_unplaced),
            hm_unplaced_verified=self.n_unplaced_verified,
        )


def _chained(parts: list[Any]) -> Any:
    """One column of the unmatched rows, joined across their batches: an array
    where every batch held one, else a list."""
    if parts and all(isinstance(part, np.ndarray) for part in parts):
        return np.concatenate(parts)
    return [value for part in parts for value in part]


def _conflicting_keys(keys: list[str], statistics: tuple[np.ndarray, np.ndarray]) -> list[str]:
    """The repeated keys whose rows disagree, by the rule placed indices meet,
    in the order each first appeared.

    A column's unmatched keys are nearly always distinct, so the common case
    costs one set; only a repeat numbers the keys to compare their rows.
    """
    if len(set(keys)) == len(keys):
        return []
    number: dict[str, int] = {}
    codes = np.fromiter(
        (number.setdefault(key, len(number)) for key in keys), dtype=np.int64, count=len(keys)
    )
    by_code = list(number)
    conflicting = collapse_duplicates(codes, *statistics).conflicting
    return [by_code[int(code)] for code in conflicting]


def _joined(
    parts: list[tuple[np.ndarray, ...]], empty: tuple[np.ndarray, ...]
) -> tuple[np.ndarray, ...]:
    """Join a column's parts array by array, or ``empty`` when there are none."""
    if not parts:
        return empty
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


def _admitted(admit: Admit, batch: AssociationBatch) -> np.ndarray:
    """``admit``'s keep mask for one batch: a boolean array with one entry per row.

    Nothing else is coerced into one. A NaN or a number is not a decision to
    keep a row, so a mask that is not boolean is refused rather than read.
    """
    keep = admit(batch)
    if not isinstance(keep, np.ndarray) or keep.dtype != np.bool_:
        got = keep.dtype if isinstance(keep, np.ndarray) else type(keep).__name__
        raise TypeError(f"admit must return a boolean array, not {got}")
    if keep.shape != (len(batch),):
        raise ValueError(
            f"admit returned a mask of shape {keep.shape} for a batch of {len(batch)} row(s)"
        )
    return keep


class _KeyIndex:
    """A table's Routing Keys as sorted integers (`IntegerKeyCodec`), and the
    full keys of the entries whose integer is a hash.

    The full keys are one ``bytes`` and its offsets, in table order, rather than
    an object a key: a forked worker comparing them would otherwise raise every
    key's reference count, and copy each page it sits on (issue 043 item 2).
    """

    def __init__(
        self,
        codec: IntegerKeyCodec,
        values: np.ndarray,
        hashed_at: np.ndarray,
        hashed_keys: bytes,
        offsets: np.ndarray,
    ) -> None:
        self.codec = codec
        self.values = values
        self._hashed_at = hashed_at
        self._hashed_keys = hashed_keys
        self._offsets = offsets

    def __len__(self) -> int:
        return len(self.values)

    def full_keys(self, positions: np.ndarray) -> list[bytes]:
        """The full Routing Keys of the hashed entries at ``positions``."""
        slot = np.searchsorted(self._hashed_at, positions)
        held = slot < len(self._hashed_at)
        if not (held.all() and np.array_equal(self._hashed_at[slot], positions)):
            raise RuntimeError("route table: a hashed key's entry holds no full key")
        data = self._hashed_keys
        starts, stops = self._offsets[slot].tolist(), self._offsets[slot + 1].tolist()
        return [data[start:stop] for start, stop in zip(starts, stops, strict=True)]

    def find(self, encoded: IntegerKeys) -> tuple[np.ndarray, np.ndarray]:
        """Whether each row's key is in the table, and its position there."""
        values = self.values
        at = np.minimum(np.searchsorted(values, encoded.values), len(values) - 1)
        matched = encoded.known & (values[at] == encoded.values)
        if len(encoded.hashed):
            self._confirm(encoded, at, matched)
        return matched, at

    def _confirm(self, encoded: IntegerKeys, at: np.ndarray, matched: np.ndarray) -> None:
        """Match each hashed row only to an entry whose full Routing Key is its own.

        The entries sharing a row's integer are adjacent, so each row walks
        them from the first until one holds its key, or none is left. Two
        keys a hash sends to one integer therefore never trade rows, and a key
        whose integer some other key holds stays unmatched.
        """
        rows = encoded.hashed
        value = encoded.values[rows]
        place = at[rows]
        pending = matched[rows]
        found = np.zeros(len(rows), dtype=bool)
        last = len(self.values) - 1
        while pending.any():
            walking = np.flatnonzero(pending)
            stored = self.full_keys(place[walking])
            same = np.fromiter(
                (key == encoded.full[i] for key, i in zip(stored, walking.tolist(), strict=True)),
                dtype=bool,
                count=len(walking),
            )
            found[walking[same]] = True
            rest = walking[~same]
            more = place[rest] < last
            place[rest] += more
            pending[:] = False
            pending[rest] = more & (self.values[place[rest]] == value[rest])
        matched[rows] = found
        at[rows] = place


class RouteEntry(NamedTuple):
    """One routing entry: the place its rows go (``target`` on axis ``axis``), whether
    Pass 2 flips them (``swap``), and, on a CPRA routing, whether the source's effect
    allele is its CPRA's ALT (``effect_is_alt``, spec §5; None on a 0.3 routing)."""

    target: int
    axis: int
    swap: bool
    effect_is_alt: bool | None


def _effect_is_alt_of(
    sites: Sequence[SourceKey], effect_is_alt: Mapping[SourceKey, bool]
) -> np.ndarray:
    """Each placed site's ``effect_is_alt``, in ``sites``' order; a site without one is a
    routing that lost it, refused."""
    missing = [site for site in sites if site not in effect_is_alt]
    if missing:
        raise ValueError(
            f"{len(missing)} routed site(s) carry no effect_is_alt (first: {missing[0]}); "
            "every entry of a CPRA routing carries one (spec §5)"
        )
    return np.fromiter((effect_is_alt[site] for site in sites), dtype=bool, count=len(sites))


class RouteTable:
    """Source routing keys -> a place on one of a build's axes.

    Built by `VariantRouting.table`. Every array is numpy, so a fork-pool
    worker inherits the table without copying it.
    """

    def __init__(
        self,
        keys: _KeyIndex,
        target: np.ndarray,
        axis: np.ndarray | None,
        swaps: np.ndarray,
        *,
        n_axes: int,
        keep_unmatched: bool,
        effect_is_alt: np.ndarray | None = None,
        verdicts: np.ndarray | None = None,
        unplaced_names: Mapping[str, frozenset[int]] | None = None,
    ) -> None:
        self._keys = keys
        self._verdicts = verdicts
        self._unplaced_names: Mapping[str, frozenset[int]] = unplaced_names or {}
        self._target = target
        self._axis = axis
        self._swaps = swaps
        self._effect_is_alt = effect_is_alt
        self._n_axes = n_axes
        self._keep_unmatched = keep_unmatched

    @classmethod
    def build(
        cls,
        site_alid: Mapping[SourceKey, str],
        reoriented: Collection[SourceKey],
        axes: Sequence[Sequence[str]],
        *,
        keep_unmatched: bool,
        effect_is_alt: Mapping[SourceKey, bool] | None = None,
        verdicts: Callable[[SourceKey], int] | None = None,
        unplaced_names: Mapping[str, frozenset[int]] | None = None,
        drops: Collection[tuple[str, bool]] = (),
    ) -> RouteTable:
        """Place every routed site on the first axis that holds its ALID.

        ``verdicts``, on a CPRA routing (#517), gives each site's verdict under each
        declaration it was sighted under (`declaration_verdicts`): a row is placed only
        where its own declaration admits its site, one its declaration drops matches
        nothing and is counted under its own reason, and one whose declaration Pass 1
        never read there is refused. ``drops``, the Routing Key and declaration of each
        sighting that placed nothing under its declaration (the keys of
        `VariantRouting.drops_by_declaration`), adds its drop to the entry a placed
        spelling of its key has (#554): a key's verdict is every sighting's of it.

        ``effect_is_alt``, on a CPRA routing (#517), says for each site whether its
        effect allele is its CPRA's ALT; each entry carries it beside its flip (spec §5).
        ``unplaced_names`` is `unplaced.UnplacedRoutes.names` (#542, `_without_unverified`).

        A site whose ALID no axis holds is left out, so its associations are
        unmatched. Two sites one routing key spells -- one site written in two
        cases -- must reach the same place with the same orientation: otherwise
        which one a lookup finds would depend on insertion order, and an
        association would be misplaced in silence. The keys the integer cannot
        spell exactly are hashed by `keys.key_hash`.
        """
        _refuse_unbuildable_axes(axes)
        indices = [{alid: i for i, alid in enumerate(axis)} for axis in axes]
        sites, targets, axis_ids, swapped = _placed_sites(site_alid, reoriented, indices)
        del indices
        keys, order = _indexed(sites, routing_keys.key_hash)
        alt = None if effect_is_alt is None else _effect_is_alt_of(sites, effect_is_alt)[order]
        target, axis, swaps = _in_key_order(order, targets, axis_ids, swapped)

        def key_at(at: int) -> bytes:
            return routing_key(sites[order[at]]).encode()

        _refuse_folded_conflicts(keys, target, axis, swaps, key_at)
        table = cls(
            keys, target, axis, swaps, n_axes=len(axes), keep_unmatched=keep_unmatched,
            effect_is_alt=alt,
            verdicts=None if verdicts is None else _folded_verdicts(
                keys, _verdict_column(sites, order, verdicts), key_at, drops
            ),
            unplaced_names=unplaced_names,
        )
        log.info(
            "Pass 2 lookup: %d variant keys, %d of them hashed and matched on the full key, "
            "%d re-oriented by the lift",
            len(keys), int(hash_tagged(keys.values).sum()), int(swaps.sum()),
        )
        return table

    def __len__(self) -> int:
        return len(self._keys)

    def entry(self, site: SourceKey) -> RouteEntry | None:
        """The routing entry Pass 2 finds ``site``'s rows by, or None where it has none."""
        chrom, pos, ref, alt = site
        found, at = self._keys.find(self._keys.codec.encode([chrom], [pos], [ref], [alt]))
        if not found[0]:
            return None
        place = int(at[0])
        return RouteEntry(
            int(self._target[place]),
            0 if self._axis is None else int(self._axis[place]),
            bool(self._swaps[place]),
            None if self._effect_is_alt is None else bool(self._effect_is_alt[place]),
        )

    def route_reader(
        self,
        reader: SourceReader,
        tally: StreamTally,
        *,
        admit: Admit | None = None,
        imputation_scores: bool = True,
    ) -> RoutedColumn:
        """Route one Analysis from its Source Reader, filling ``tally``.

        From the reader's own association batches where it offers them
        (`association_batches`, #318), else from its associations one at a
        time (`route_column`). The two hold the same rows, so the column, and
        what ``admit`` judges of it, does not depend on which is read.
        """
        batches = association_batches(reader, tally)
        if batches is None:
            batches = batched(
                reader.stream_associations(tally), rows=_RESOLVE_BATCH,
                scores=admit is not None and imputation_scores,
            )
        require = None if self._verdicts is None else reader_label(reader)
        return self.route_batches(
            declared_batches(batches, reader_declaration(reader), require=require), admit=admit
        )

    def route_column(
        self,
        associations: Iterable[ReaderAssociation],
        *,
        admit: Admit | None = None,
        imputation_scores: bool = True,
    ) -> RoutedColumn:
        """Route one Analysis's associations, read one at a time into batches.

        `route_batches` over `batched`. ``imputation_scores=False`` says the
        Analysis declared no score, so its rows' scores are not collected and
        each batch carries them as undeclared, which is what such a reader
        yields anyway; with no ``admit`` nothing reads them.
        """
        scores = admit is not None and imputation_scores
        return self.route_batches(
            batched(associations, rows=_RESOLVE_BATCH, scores=scores), admit=admit
        )

    def route_batches(
        self, batches: Iterable[AssociationBatch], *, admit: Admit | None = None
    ) -> RoutedColumn:
        """Route one Analysis's associations, batch by batch, onto the axes.

        ``admit``, given, judges each batch before it is matched and returns a
        keep mask; a refused row reaches no axis and is not counted unmatched.
        Without it every row is routed. A key a reverse-strand lift re-oriented
        has its z negated and its EAF complemented, so both follow the stored
        alleles (issue #284, spec §4-5). Nothing here depends on where one
        batch ends and the next begins.
        """
        collected = _Collected(self._n_axes, self._keep_unmatched)
        held: list[AssociationBatch] = []
        for batch in batches:
            if self._verdicts is not None:  # a 0.4.0 table: each row says its own (#517)
                batch = said_declarations(batch, "this batch's reader")
            batch, unplaced = _split_unplaced(self._without_unverified(batch, collected))
            held.extend(unplaced)
            self._admit_and_match(batch, admit, collected)
        if held:
            self._match_unplaced(held, admit, collected)
        return collected.column()

    def _admit_and_match(
        self, batch: AssociationBatch, admit: Admit | None, collected: _Collected
    ) -> None:
        """``admit``'s rows of ``batch``, matched into ``collected``."""
        if admit is not None and len(batch):
            batch = batch.take(_admitted(admit, batch))
        if len(batch):
            self._match(batch, collected)

    def _match_unplaced(
        self, held: list[AssociationBatch], admit: Admit | None, collected: _Collected
    ) -> None:
        """The rows its harmoniser placed nowhere that checked out (``held``), matched
        once every ordinary row of the column is (#542). One whose CPRA holds an ordinary
        row of the column is dropped as `hm_unplaced` before `admit` judges it: it never
        meets that row in duplicate resolution, so it can neither replace its EAF nor take
        it down as a conflict. Between such rows the duplicate rule is the usual one."""
        occupied = collected.occupied()
        for batch in held:
            taken = self._beside(batch, occupied)
            collected.hm_unplaced.extend(
                _source_key(batch, row) for row in np.flatnonzero(taken).tolist()
            )
            self._admit_and_match(batch.take(~taken), admit, collected)

    def _beside(self, batch: AssociationBatch, occupied: list[np.ndarray]) -> np.ndarray:
        """Per row of ``batch``: whether its entry's target is one of ``occupied``'s, the
        sorted targets of each axis an ordinary row of the column is placed at."""
        matched, place = self._find(batch.chromosome, batch.position, batch.ref, batch.alt)
        place = np.where(matched, place, 0)
        target = self._target[place].astype(np.int64)
        axis = np.zeros(len(batch), dtype=np.int64) if self._axis is None else self._axis[place]
        taken = np.zeros(len(batch), dtype=bool)
        for axis_id, targets in enumerate(occupied):
            on = matched & (axis == axis_id)
            taken[on] = np.isin(target[on], targets)
        return taken

    def _match(self, batch: AssociationBatch, collected: _Collected) -> None:
        """Look one batch up and add its rows to ``collected``, order kept."""
        if len(self._keys) == 0:
            matched = np.zeros(len(batch), dtype=bool)
            position = _empty_index()
        else:
            matched, place = self._find(batch.chromosome, batch.position, batch.ref, batch.alt)
            if self._verdicts is not None:
                admitted, changed, verified = self._admitted(batch, matched, place)
                matched &= admitted
                collected.n_reference_changed += changed
                collected.n_unplaced_verified += verified
            position = place[matched]
        z = batch.z.astype(np.float32)
        se = batch.se.astype(np.float32)
        eaf = batch.eaf.astype(np.float32)
        matched_rows = (z[matched], se[matched], eaf[matched])
        n = None if batch.n is None else np.asarray(batch.n, dtype=np.float64)[matched]
        self._collect_matched(position, matched_rows, collected, n)
        unmatched = ~matched
        collected.n_unmatched += int(unmatched.sum())
        if self._keep_unmatched:
            # The rows' own fields, not their Routing Keys: a key is a string
            # a row, and most unmatched rows never need one (#318).
            collected.add_unmatched(
                batch.take(unmatched), (z[unmatched], se[unmatched], eaf[unmatched])
            )

    def _collect_matched(
        self,
        position: np.ndarray,
        statistics: tuple[np.ndarray, np.ndarray, np.ndarray],
        collected: _Collected,
        n: np.ndarray | None = None,
    ) -> None:
        """Re-orient the matched rows a lift swapped, then split them by axis.

        A swap is signed by the Source Reader's own rule (`swap`, ADR 0076); a row's N
        (``n``) is the same for either allele, and goes with it unchanged (ADR 0117).
        """
        z, se, eaf = statistics
        swapped = self._swaps[position]
        if swapped.any():
            z, eaf = orientation.swap(swapped, z, eaf)
        target = self._target[position].astype(np.int64)
        if self._axis is None:
            collected.add_placed(0, (target, z, se, eaf), n)
            return
        axis = self._axis[position]
        for axis_id in range(self._n_axes):
            on_axis = axis == axis_id
            collected.add_placed(
                axis_id, (target[on_axis], z[on_axis], se[on_axis], eaf[on_axis]),
                None if n is None else n[on_axis],
            )


    def _find(
        self, chroms: Sequence[str], poss: Sequence[int], refs: Sequence[str],
        alts: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Whether each row's Routing Key has an entry, and where: the one lookup every
        row is matched by, case-folded as the keys are."""
        found: tuple[np.ndarray, np.ndarray] = self._keys.find(
            self._keys.codec.encode(chroms, poss, refs, alts)
        )
        return found

    def _without_unverified(
        self, batch: AssociationBatch, collected: _Collected
    ) -> AssociationBatch:
        """``batch`` less its rows a harmoniser placed nowhere that do not check out, each
        named in ``collected`` to be dropped as `hm_unplaced` before Association Admission
        judges it, as every such row was before (#542). A row checks out where its key's
        entry routes such rows (`ADMITS_UNPLACED`) and its own rsid is none, or one of the
        rs numbers that keep a row of that key (`unplaced_names`): each row is judged on
        its own. A table that settled no site against dbSNP (a 0.3 one) refuses such a
        row: its reader flagged it unasked."""
        if batch.unplaced is None or not batch.unplaced.any():
            return batch
        at = np.flatnonzero(batch.unplaced).tolist()
        if self._verdicts is None:
            raise ValueError(
                f"{_source_key(batch, at[0])}: a row its harmoniser placed nowhere reached "
                "a route table that settled no site against dbSNP (#542)"
            )
        dropped = self._not_checked_out(batch, at, self._verdicts)
        collected.hm_unplaced.extend(_source_key(batch, row) for row in dropped)
        keep = np.ones(len(batch), dtype=bool)
        keep[dropped] = False
        return batch.take(keep)

    def _not_checked_out(
        self, batch: AssociationBatch, at: list[int], verdicts: np.ndarray
    ) -> list[int]:
        """The rows ``at`` (each one a harmoniser placed nowhere) that do not check out
        (`_without_unverified`)."""
        rsids = batch.unplaced_rsid
        if rsids is None:
            raise ValueError(
                f"{_source_key(batch, at[0])}: a batch flags rows a harmoniser placed nowhere "
                "but carries no rsid for them, so none can be judged on its own (#542)"
            )
        sites = [_site(batch, row) for row in at]
        checked = zip(at, sites, self._routes_unplaced(verdicts, sites), strict=True)
        return [
            row for row, site, routed in checked
            if not (routed and self._names_row(site, rsids[row]))
        ]

    def _routes_unplaced(self, verdicts: np.ndarray, sites: list[SourceKey]) -> list[bool]:
        """Whether each of ``sites``' entries routes the rows a harmoniser placed nowhere
        (`ADMITS_UNPLACED`); a site with no entry routes none."""
        routed = np.zeros(len(sites), dtype=bool)
        if len(self._keys):
            found, place = self._find(
                [site[0] for site in sites], [site[1] for site in sites],
                [site[2] for site in sites], [site[3] for site in sites],
            )
            routed[found] = (verdicts[place[found]] & ADMITS_UNPLACED) != 0
        return routed.tolist()

    def _names_row(self, site: SourceKey, rsid: str) -> bool:
        """Whether a row of ``site`` its harmoniser placed nowhere, carrying ``rsid``,
        checks out on its key's entry: it carries none, or one of the key's names."""
        if not rsid:
            return True
        number = rsid_number(rsid)
        return number is not None and number in self._unplaced_names.get(routing_key(site), ())

    def _admitted(
        self, batch: AssociationBatch, matched: np.ndarray, place: np.ndarray
    ) -> tuple[np.ndarray, int, int]:
        """The matched rows whose own declaration admits the site their key routes (#517),
        how many of them are declared rows of a site whose REF was taken from GRCh38
        (`CHANGED`, #540): the rows a build counts `lift_reference_changed`, and how many
        are rows its harmoniser placed nowhere whose site checked out against dbSNP
        (`ADMITS_UNPLACED`, #542): the rows it counts `hm_unplaced_verified`.
        A row its declaration drops is left unmatched, to be counted under its own
        reason; a row whose reader does not say its declaration, or whose declaration
        Pass 1 never read at its site, is refused: no row takes another's verdict. An
        unplaced row's declaration is its own (`AssociationBatch.unplaced`), never the
        undeclared one its source states."""
        def key(row: int) -> str:
            chrom, pos = batch.chromosome[row], batch.position[row]
            return raw_site_key((chrom, pos, batch.ref[row], batch.alt[row]))

        at = np.flatnonzero(matched)
        said = np.where(np.asarray(batch.declared)[at], ADMITS[True], ADMITS[False])
        if batch.unplaced is not None:
            said = np.where(np.asarray(batch.unplaced)[at], ADMITS_UNPLACED, said)
        verdict = self._verdicts[place[at]] if self._verdicts is not None else said
        admits = (verdict & said) != 0
        unread = ~admits & ((verdict & (said << 2)) == 0)
        if unread.any():
            row = int(at[np.flatnonzero(unread)[0]])
            raise ValueError(
                f"{key(row)}: no source was read under this row's declaration at its site "
                "in Pass 1, so it has no verdict of its own; Pass 1 and Pass 2 read one "
                "declaration per row (spec §4.0, #517)"
            )
        kept = matched.copy()
        kept[at[~admits]] = False
        changed = admits & (said == ADMITS[True]) & ((verdict & CHANGED) != 0)
        verified = admits & (said == ADMITS_UNPLACED)
        return kept, int(np.count_nonzero(changed)), int(np.count_nonzero(verified))


def _refuse_unbuildable_axes(axes: Sequence[Sequence[str]]) -> None:
    """Refuse axes `RouteTable.build` cannot place on: none, or one too long for int32."""
    if not axes or max(len(axis) for axis in axes) >= np.iinfo(np.int32).max:
        raise ValueError("a route table needs one or more axes, each shorter than int32")


def _split_unplaced(
    batch: AssociationBatch,
) -> tuple[AssociationBatch, list[AssociationBatch]]:
    """``batch``'s ordinary rows, and its rows a harmoniser placed nowhere, as a batch of
    their own where it has any (`RouteTable._match_unplaced`)."""
    if batch.unplaced is None or not batch.unplaced.any():
        return batch, []
    unplaced = np.asarray(batch.unplaced, dtype=bool)
    return batch.take(~unplaced), [batch.take(unplaced)]


def _site(batch: AssociationBatch, row: int) -> SourceKey:
    """Row ``row`` of ``batch`` as its source spells it."""
    return batch.chromosome[row], int(batch.position[row]), batch.ref[row], batch.alt[row]


def _source_key(batch: AssociationBatch, row: int) -> str:
    """Row ``row`` of ``batch`` as its source spells it, ``chrom:pos:ref:alt``: how a
    dropped row is logged (`raw_site_key`)."""
    return raw_site_key(_site(batch, row))


def _verdict_column(
    sites: Sequence[SourceKey], order: np.ndarray, verdicts: Callable[[SourceKey], int]
) -> np.ndarray:
    """Each table position's site's verdicts (`declaration_verdicts`), in key order."""
    return verdict_column(verdicts, [sites[i] for i in order.tolist()])


def _folded_verdicts(
    keys: _KeyIndex, column: np.ndarray, key_at: Callable[[int], bytes],
    drops: Collection[tuple[str, bool]] = (),
) -> np.ndarray:
    """``column`` with each Routing Key's verdicts combined across its spellings (#517).

    Two sites one key spells after case folding are one entry to a lookup, which finds
    either; each declaration's verdict is the union of theirs, so the row's own verdict
    does not depend on which is found. A spelling that placed nothing is one of its
    key's spellings too: each of ``drops`` (a Routing Key and the declaration a sighting
    of it was dropped under) joins its key's entry, where a placed spelling gives it one
    (#554), so a row of that spelling is dropped under its own reason, as it is where no
    other spelling was placed. One spelling that admits a declaration and another that
    drops it cannot both stand: refused, as `_refuse_folded_conflicts` refuses two
    places. Only the entries that can conflict are checked: each folded group's, and
    each a drop was added to; one placed spelling's own verdicts never do.

    Spellings of one key on GRCh38 settle alike under one declaration (§4.0 upper-cases
    alleles first), so a native source never meets the refusal. Two hg19 sources can:
    their case-variant spellings lift to one CPRA, and #543 drops one by its own distant
    rsid (`lift_rsid_disagrees`) while the other admits the same declaration. That build
    is refused; before #554 the dropped spelling's rows were placed, in silence, through
    the other spelling's entry."""
    checked = [_add_drops(keys, column, drops)]
    for group in _folded_groups(keys):
        column[group] = np.bitwise_or.reduce(column[group])
        checked.append(group)
    at = np.concatenate(checked)
    verdicts = column[at]
    conflicting = np.zeros(len(at), dtype=bool)
    for declared in (True, False):
        conflicting |= ((verdicts & ADMITS[declared]) != 0) & ((verdicts & DROPS[declared]) != 0)
    if conflicting.any():
        key = key_at(int(at[conflicting].min())).decode()
        raise ValueError(
            f"source key {key} has conflicting verdicts after case folding: one spelling "
            "admits a declaration another drops (spec §4.0, #517)"
        )
    return column


def _add_drops(
    keys: _KeyIndex, column: np.ndarray, drops: Collection[tuple[str, bool]]
) -> np.ndarray:
    """Each of ``drops``' declaration's drop (`DROPS`) added, in place, to the entry its
    Routing Key has, if any, and the positions it was added at: only the sightings that
    placed nothing are looked up, never every entry. A key with no entry is left with
    none: its rows are unmatched, and counted under the same reason
    (`Gate.unplaced_unmatched`)."""
    held = list(drops)
    if not held or not len(keys):
        return np.zeros(0, dtype=np.intp)
    chroms, poss, refs, alts = zip(*(split_raw_site_key(key) for key, _ in held), strict=True)
    found, at = keys.find(keys.codec.encode(chroms, poss, refs, alts))
    bits = np.fromiter(
        (DROPS[declared] for _, declared in held), dtype=column.dtype, count=len(held)
    )
    np.bitwise_or.at(column, at[found], bits[found])
    return np.unique(at[found])


def _folded_groups(keys: _KeyIndex) -> Iterator[np.ndarray]:
    """The table positions of each Routing Key two or more entries spell: adjacent equal
    integers that spell their alleles exactly, and, within a run of equal hashed integers,
    the entries whose full keys are equal."""
    values = keys.values
    same = np.flatnonzero(values[1:] == values[:-1])
    for run in np.split(same, np.flatnonzero(np.diff(same) != 1) + 1):
        if not len(run):
            continue
        at = np.arange(int(run[0]), int(run[-1]) + 2)
        if not hash_tagged(values[at[:1]])[0]:
            yield at
            continue
        by_key: dict[bytes, list[int]] = {}
        for position, key in zip(at.tolist(), keys.full_keys(at), strict=True):
            by_key.setdefault(key, []).append(position)
        yield from (np.asarray(group) for group in by_key.values() if len(group) > 1)


def _in_key_order(
    order: np.ndarray,
    targets: list[int],
    axis_ids: list[int] | None,
    swaps: list[bool],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """The table's parallel arrays, in its keys' order.

    Each list is emptied once its array exists, so a genome-scale table does
    not hold both forms at its peak.
    """
    target = np.array(targets, dtype=np.int32)
    targets.clear()
    swap = np.array(swaps, dtype=bool)
    swaps.clear()
    axis = None if axis_ids is None else np.array(axis_ids, dtype=np.int8)[order]
    return target[order], axis, swap[order]


def _columns_of(
    sites: Sequence[SourceKey],
) -> tuple[list[str], list[int], list[str], list[str]]:
    """Sites as their four columns: chromosome, position, ref and alt."""
    if not sites:
        return [], [], [], []
    chroms, poss, refs, alts = (list(column) for column in zip(*sites, strict=True))
    return chroms, poss, refs, alts


def _indexed(sites: list[SourceKey], key_hash: KeyHash) -> tuple[_KeyIndex, np.ndarray]:
    """The sites' keys, sorted, and the order that sorts them (a stable sort).

    Encoded a batch at a time; the hashed entries' full keys are then laid
    out in table order, so the entry at a position finds its key by one
    search of the hashed positions.
    """
    codec = IntegerKeyCodec((site[0] for site in sites), key_hash)
    values = np.empty(len(sites), dtype=np.uint64)
    hashed_rows: list[np.ndarray] = []
    full: list[bytes] = []
    for start in range(0, len(sites), _ENCODE_BATCH):
        batch = sites[start : start + _ENCODE_BATCH]
        encoded = codec.encode(*_columns_of(batch))
        values[start : start + len(batch)] = encoded.values
        hashed_rows.append(encoded.hashed + start)
        full.extend(encoded.full)
    order = np.argsort(values, kind="stable")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    hashed_at = rank[np.concatenate(hashed_rows)] if hashed_rows else _empty_index()
    del rank
    by_place = np.argsort(hashed_at)
    keys = [full[i] for i in by_place.tolist()]
    del full
    offsets = np.zeros(len(keys) + 1, dtype=np.int64)
    np.cumsum(np.fromiter(map(len, keys), dtype=np.int64, count=len(keys)), out=offsets[1:])
    return _KeyIndex(codec, values[order], hashed_at[by_place], b"".join(keys), offsets), order


def _refuse_folded_conflicts(
    keys: _KeyIndex,
    target: np.ndarray,
    axis: np.ndarray | None,
    swaps: np.ndarray,
    key_at: Callable[[int], bytes],
) -> None:
    """Refuse two entries of one Routing Key that reach different places or
    orientations.

    Equal integers that spell their alleles exactly are one key, so adjacent
    ones are compared directly. Equal hashed integers may be different keys,
    so each run of them is compared by its full keys.
    """
    values = keys.values
    same = values[1:] == values[:-1]
    if not same.any():
        return
    differ = (target[1:] != target[:-1]) | (swaps[1:] != swaps[:-1])
    if axis is not None:
        differ |= axis[1:] != axis[:-1]
    hashed = hash_tagged(values[1:])
    exact = np.flatnonzero(same & ~hashed & differ)
    if len(exact):
        _refuse(key_at(int(exact[0]) + 1))
    pairs = np.flatnonzero(same & hashed)
    for run in np.split(pairs, np.flatnonzero(np.diff(pairs) != 1) + 1):
        if len(run):
            _refuse_hashed_run(keys, int(run[0]), int(run[-1]) + 2, target, axis, swaps)


def _refuse_hashed_run(
    keys: _KeyIndex,
    start: int,
    stop: int,
    target: np.ndarray,
    axis: np.ndarray | None,
    swaps: np.ndarray,
) -> None:
    """`_refuse_folded_conflicts` for the entries ``[start, stop)``, which share
    one hashed integer."""
    first: dict[bytes, int] = {}
    at = np.arange(start, stop)
    for position, key in zip(at.tolist(), keys.full_keys(at), strict=True):
        earlier = first.setdefault(key, position)
        if (
            target[earlier] != target[position]
            or swaps[earlier] != swaps[position]
            or (axis is not None and axis[earlier] != axis[position])
        ):
            _refuse(key)


def _refuse(key: bytes) -> None:
    raise ValueError(f"source key {key!r} maps to conflicting variants after case folding")


def _placed_sites(
    site_alid: Mapping[SourceKey, str],
    reoriented: Collection[SourceKey],
    indices: list[dict[str, int]],
) -> tuple[list[SourceKey], list[int], list[int] | None, list[bool]]:
    """Each placeable site, its target, axis (with more than one) and swap."""
    sites: list[SourceKey] = []
    targets: list[int] = []
    axis_ids: list[int] | None = [] if len(indices) > 1 else None
    swaps: list[bool] = []
    for site, alid in site_alid.items():
        axis_id = 0
        target = None
        for index in indices:
            target = index.get(alid)
            if target is not None:
                break
            axis_id += 1
        if target is None:
            continue
        sites.append(site)
        targets.append(target)
        if axis_ids is not None:
            axis_ids.append(axis_id)
        swaps.append(site in reoriented)
    return sites, targets, axis_ids, swaps
