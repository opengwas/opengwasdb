"""Join immutable chromosome outputs behind StoreWriter (ADR 0101).

A source is a closed store of one chromosome, as an import closes each, or of several, such as a
published Store whose autosomes a Pan-UKB X import is joined onto (ADR 0109, #519 R3). Every
source is only read: its variant rows are copied and its component files hard-linked."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import zarr
from ogquery.ld.store.reader import StoreReader

from opengwasdb.ld.format import REncoding, Sourced
from opengwasdb.ld.format.geometry import chromosome_ranges, chromosome_ranges_from_counts
from opengwasdb.ld.store import layout
from opengwasdb.ld.store.assembly import Cutter, Tally
from opengwasdb.variants.normalise import chromosome_rank

#: What every closed chromosome of a join must share, dotted, the ones a refusal most often names
#: first: a mismatch in any is refused naming it, the store and both values.
_SHARED: Final = (
    "reference_assembly",
    "panel.n",
    "adjustment.k",
    "encoding.r_scale",
    "adjustment.covariates",
    "encoding",
    "near_bp",
    "far_bp",
    "t_far",
    "t_partner",
)


def _at(record: dict[str, Any], key: str) -> Any:
    node: Any = record
    for part in key.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    return node


def _compatible(first: _Closed, other: _Closed) -> None:
    for key in _SHARED:
        theirs, mine = _at(first.record, key), _at(other.record, key)
        if mine != theirs:
            raise ValueError(
                f"{other.path}: closed chromosome {other.name} disagrees on {key}: {mine!r}, and "
                f"{theirs!r} in {first.path} (chromosome {first.name})"
            )


@dataclass(frozen=True)
class _Closed:
    """One closed chromosome of a join: its name, the store that holds it (alone or with others),
    that store's opened root and record, and its rows there."""

    name: str
    path: Path
    root: zarr.Group
    record: dict[str, Any]
    start: int
    stop: int


def joined(
    location: Path,
    paths: Sequence[Path],
    sourced: Sourced,
) -> tuple[zarr.Group, Cutter, dict[str, tuple[int, int]], Tally]:
    """Retain chromosome-local component coordinates; only variant row ranges shift."""
    if location.exists():
        raise FileExistsError(f"{location} exists: a store is never written over another")
    if not paths:
        raise ValueError("no closed chromosomes to join")
    records = _records(paths)
    first = records[0].record
    _source_matches(sourced, records)
    # Import here avoids a writer/joining import cycle; all public entry is StoreWriter.join.
    from opengwasdb.ld.store.writer import write_variant_table

    with StoreReader.open(records[0].path) as reader:
        variants = reader.variants(np.arange(records[0].start, records[0].stop, dtype=np.int64))
    ranges_out = chromosome_ranges_from_counts((c.name, c.stop - c.start) for c in records)
    out = write_variant_table(location, variants, chromosome_ranges(variants.chrom))
    table = out["variants"]
    assert isinstance(table, zarr.Group)
    tally = _link_chromosomes(out, location, table, ranges_out, records)
    table.attrs["chromosomes"] = layout.chromosomes_record(ranges_out)
    position = table["position"]
    assert isinstance(position, zarr.Array)
    cutter = Cutter(
        np.asarray(position[:], dtype=np.int64),
        ranges_out,
        (first["near_bp"], first["far_bp"]),
        REncoding.of(first["encoding"]),
        n=first["panel"]["n"],
        k=first["adjustment"]["k"],
        t_partner=first["t_partner"],
    )
    return out, cutter, ranges_out, tally


def _link_chromosomes(
    out: zarr.Group,
    location: Path,
    table: zarr.Group,
    ranges_out: dict[str, tuple[int, int]],
    records: list[_Closed],
) -> Tally:
    """Each closed chromosome's variant rows appended, and its component files hard-linked: a
    source store is only read. Each source store's counts are added once, however many
    chromosomes it gives."""
    tally = Tally()
    counted: set[Path] = set()
    for closed in records:
        start, stop = ranges_out[closed.name]
        if start:
            source = closed.root["variants"]
            assert isinstance(source, zarr.Group)
            _append(table, source, start, stop - start, closed.start)
        for component in ("near", "far", layout.PARTNERS):
            out.require_group(component)
            shutil.copytree(
                closed.path / component / closed.name,
                location / component / closed.name,
                copy_function=os.link,
            )
        if closed.path not in counted:
            counted.add(closed.path)
            for key in ("near_pairs", "far_candidates", "far_pairs", "partner_entries"):
                setattr(tally, key, getattr(tally, key) + closed.record["counts"][key])
    return tally


def _source_matches(sourced: Sourced, records: list[_Closed]) -> None:
    for closed in records:
        record, path = closed.record, closed.path
        for key in ("panel", "adjustment", "reference_assembly"):
            if record[key] != dict(sourced)[key]:
                raise ValueError(f"{path}: closed chromosome disagrees with source {key}")
        if not _filters_match(record["variant_filters"], dict(sourced["variant_filters"])):
            raise ValueError(f"{path}: closed chromosome disagrees with source variant_filters")
        if record["source"]["kind"] != sourced["source"]["kind"]:
            raise ValueError(f"{path}: closed chromosome disagrees with source kind")


def _filters_match(closed: dict[str, Any], joined: dict[str, Any]) -> bool:
    """A closed store's filters are the joined store's but for what it holds: a store of the
    autosomes alone says `autosomes_only` and has no `ploidy`, while the join of it with X does
    not and has one (ADR 0109, #519 R3). Its own `ploidy`, if any, is the joined one's for the
    non-autosomes it holds. `provenance.ploidy` then holds the joined record to the store."""

    def settings(filters: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in filters.items() if k not in ("autosomes_only", "ploidy")}

    if settings(closed) != settings(joined):
        return False
    own, theirs = closed.get("ploidy"), joined.get("ploidy")
    if own is None:
        return closed.get("autosomes_only") is True
    if not isinstance(theirs, dict) or not set(own["chromosomes"]) <= set(theirs["chromosomes"]):
        return False

    def but_chromosomes(ploidy: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in ploidy.items() if k != "chromosomes"}

    return closed.get("autosomes_only") is False and but_chromosomes(own) == but_chromosomes(theirs)


def _records(paths: Sequence[Path]) -> list[_Closed]:
    """Every closed chromosome of `paths`, in chromosome order: a path is a store holding one or
    more, each held by one store only."""
    records: list[_Closed] = []
    seen: dict[str, Path] = {}
    for path in paths:
        root = zarr.open_group(str(path), mode="r")
        record = cast(dict[str, Any], root.attrs["ld_store"])
        table = root["variants"]
        assert isinstance(table, zarr.Group)
        for name, start, stop in layout.chromosomes_listed(table.attrs["chromosomes"]):
            if name in seen:
                raise ValueError(f"{path}: chromosome {name} is also closed in {seen[name]}")
            seen[name] = path
            records.append(_Closed(name, path, root, record, start, stop))
    records.sort(key=lambda closed: chromosome_rank(closed.name))
    for closed in records:
        _compatible(records[0], closed)
    return records


def _append(target: zarr.Group, source: zarr.Group, first: int, count: int, at: int) -> None:
    """Copy `count` rows of `source` from row `at` to `target` from row `first`, strings a bounded
    slice at a time, not a genome-wide fixed-width array."""
    for name in target.array_keys():
        array = target[name]
        original = source[name]
        assert isinstance(array, zarr.Array)
        assert isinstance(original, zarr.Array)
        array.resize((first + count,))
        for start in range(0, count, layout.SIDE[1]):
            stop = min(count, start + layout.SIDE[1])
            array[first + start : first + stop] = original[at + start : at + stop]
