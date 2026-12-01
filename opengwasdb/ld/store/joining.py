"""Join immutable chromosome outputs behind StoreWriter (ADR 0101).

A source is a closed store of one chromosome, as an import closes each, or of several, such as a
published Store whose autosomes a Pan-UKB X import is joined onto (ADR 0109, #519 R3). Every
source is only read: its variant rows are copied and its component files hard-linked."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import zarr
from ogquery.format import CpraNormalForm
from ogquery.ld.format import InputError
from ogquery.ld.format.identity import LD_CPRA_SINCE, SORTED_FORM, stored_form
from ogquery.ld.store.reader import StoreReader
from ogquery.ld.store.tables import CpraVariants

from opengwasdb.ld.format import REncoding, Sourced, lookup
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


#: Which side of a comparison holds which value, as a refusal names them: `record`'s, then
#: `reference`'s (or `sourced`'s, or the joined filters').
Sides = tuple[str, str]
_CLOSED: Final[Sides] = ("the closed store", "the joined store's provenance")


def _differ(key: str, mine: object, theirs: object, sides: Sides) -> str:
    return f"{key}: {sides[0]} has {mine!r}, {sides[1]} {theirs!r}"


def shared_problem(
    record: Mapping[str, Any], reference: Mapping[str, Any], sides: Sides
) -> str | None:
    """The first of `_SHARED` on which `record` differs from `reference`, naming each side's
    value: the one rule for whether two stores' chromosomes may be joined. A producer judging a
    store before it writes anything, as `ld import --join-onto` does, asks this too."""
    for key in _SHARED:
        mine, theirs = lookup(record, key), lookup(reference, key)
        if mine != theirs:
            return _differ(key, mine, theirs, sides)
    return None


#: What every closed chromosome must share with the joined store's own provenance (`sourced`).
_SOURCE: Final = ("panel", "adjustment", "reference_assembly", "source.kind")


def source_problem(
    record: Mapping[str, Any], sourced: Mapping[str, Any], sides: Sides = _CLOSED
) -> str | None:
    """How a closed store's record disagrees with the joined store's provenance, if it does:
    one Source Panel, one adjustment, one assembly and one source kind, and `variant_filters`
    reconciled only as ruled (`_filters_problem`). Each names its key and both values."""
    for key in _SOURCE:
        mine, theirs = lookup(record, key), lookup(sourced, key)
        if mine != theirs:
            return _differ(key, mine, theirs, sides)
    filters = lookup(record, "variant_filters")
    joined_filters = lookup(sourced, "variant_filters")
    if not isinstance(filters, Mapping) or not isinstance(joined_filters, Mapping):
        return _differ("variant_filters", filters, joined_filters, sides)
    return _filters_problem(filters, joined_filters, sides)


def _filters_problem(
    closed: Mapping[str, Any], joined: Mapping[str, Any], sides: Sides = _CLOSED
) -> str | None:
    """How a closed store's `variant_filters` differ from the joined store's other than as ruled
    (ADR 0109, #519 R3): only `autosomes_only` and `ploidy.chromosomes` may differ, and only as
    the chromosomes held say. A store of the autosomes alone has no `ploidy` and says
    `autosomes_only` true; one holding X, Y or MT says false, and its `ploidy` is the joined one's
    but for `chromosomes`, which are among the joined ones'. `provenance.ploidy` then holds the
    joined record to the joined store."""
    for key in sorted({*closed, *joined} - {"autosomes_only", "ploidy"}):
        if closed.get(key) != joined.get(key):
            return _differ(f"variant_filters.{key}", closed.get(key), joined.get(key), sides)
    own, theirs = closed.get("ploidy"), joined.get("ploidy")
    if own is None:
        if closed.get("autosomes_only") is not True:
            return (
                f"variant_filters.autosomes_only: {closed.get('autosomes_only')!r} with no "
                "ploidy record, which only a store of the autosomes alone has, and it says true"
            )
        return None
    return _ploidy_problem(closed.get("autosomes_only"), own, theirs, sides)


def _ploidy_problem(autosomes_only: object, own: Any, theirs: Any, sides: Sides) -> str | None:
    if autosomes_only is not False:
        return f"variant_filters.autosomes_only: {autosomes_only!r} beside a ploidy record"
    if not isinstance(own, Mapping) or not isinstance(theirs, Mapping):
        return _differ("variant_filters.ploidy", own, theirs, sides)
    held, joined_held = own.get("chromosomes", []), theirs.get("chromosomes", [])
    if not set(held) <= set(joined_held):
        return f"variant_filters.ploidy.chromosomes: {held!r}, not among {joined_held!r}"
    for key in sorted({*own, *theirs} - {"chromosomes"}):
        if own.get(key) != theirs.get(key):
            return _differ(f"variant_filters.ploidy.{key}", own.get(key), theirs.get(key), sides)
    return None


def _compatible(first: _Closed, other: _Closed) -> None:
    sides = (f"chromosome {other.name}'s store", f"chromosome {first.name}'s store")
    problem = shared_problem(other.record, first.record, sides)
    if problem is not None:
        raise ValueError(
            f"{other.path}: closed chromosome {other.name} disagrees with {first.path} "
            f"(chromosome {first.name}) on {problem}"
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


def _sourced_form(sourced: Sourced) -> CpraNormalForm:
    """The form the joined store will record: its producer's `cpra_normal_form`, read by the one
    parser a store's is (`stored_form`), or the sorted form where it gives none."""
    entry = dict(sourced).get("cpra_normal_form")
    if entry is None:
        return SORTED_FORM
    record = {
        "format_version": ".".join(map(str, LD_CPRA_SINCE)),
        "reference_assembly": sourced["reference_assembly"],
        "cpra_normal_form": entry,
    }
    try:
        return stored_form(record, since=LD_CPRA_SINCE, location="the joined store")
    except InputError as refused:
        raise ValueError(str(refused)) from refused


def _forms_match(
    output: CpraNormalForm, records: list[_Closed]
) -> None:
    """Every closed chromosome's form equals the joined store's (ADR 0108 §9; #462): keys and
    signs from one normal form, on one sequence, or the join is refused naming the input. A
    same-assembly chromosome formed against another genome, or a sorted one beside CPRA ones,
    would otherwise be published under one digest."""
    for closed in records:
        try:
            form = stored_form(closed.record, since=LD_CPRA_SINCE, location=str(closed.path))
        except InputError as refused:
            raise ValueError(str(refused)) from refused
        if form != output:
            raise ValueError(
                f"{closed.path}: chromosome {closed.name} is of the form {form.describe()}, and "
                f"the joined store's is {output.describe()}: a store holds one form (ADR 0108 §9)"
            )


def joined(
    location: Path,
    paths: Sequence[Path],
    sourced: Sourced,
) -> tuple[zarr.Group, Cutter, dict[str, tuple[int, int]], Tally, layout.IndexNames]:
    """Retain chromosome-local component coordinates; only variant row ranges shift. Every
    input's form must be the one `sourced` records, before anything is copied."""
    if location.exists():
        raise FileExistsError(f"{location} exists: a store is never written over another")
    if not paths:
        raise ValueError("no closed chromosomes to join")
    records = _records(paths)
    first = records[0].record
    _source_matches(sourced, records)
    _forms_match(_sourced_form(sourced), records)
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
    return out, cutter, ranges_out, tally, layout.index_names(isinstance(variants, CpraVariants))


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
            _link_tree(closed.path / component / closed.name, location / component / closed.name)
        if closed.path not in counted:
            counted.add(closed.path)
            for key in ("near_pairs", "far_candidates", "far_pairs", "partner_entries"):
                setattr(tally, key, getattr(tally, key) + closed.record["counts"][key])
    return tally


def _source_matches(sourced: Sourced, records: list[_Closed]) -> None:
    for closed in records:
        problem = source_problem(closed.record, cast(Mapping[str, Any], sourced))
        if problem is not None:
            raise ValueError(
                f"{closed.path}: closed chromosome {closed.name} disagrees with the joined "
                f"store's provenance on {problem}"
            )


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


def _link_tree(source: Path, target: Path) -> None:
    """`source`'s files hard-linked under `target`, in directories made new, at the default mode.

    No mode is copied: a published source's directories are read-only, and a copied mode would
    leave the joined store's directories so too, which a retry cannot remove. Its files are not
    copied either but shared, one inode each, so no file of `target` is ever `chmod`-ed: that
    would change the source's. It fails loudly: a directory it cannot walk raises, where
    `os.walk` would skip it, and a symlink, file or directory, is refused by path, since it
    would be followed or linked as a link (review of round 3)."""
    for root, dirs, files in os.walk(source, onerror=_raise):
        here = Path(root)
        for name in (*dirs, *files):
            if (here / name).is_symlink():
                raise ValueError(f"{here / name}: a symlink in a closed store; a join links files")
        made = target / here.relative_to(source)
        made.mkdir(parents=True, exist_ok=False)
        for name in files:
            os.link(here / name, made / name, follow_symlinks=False)


def _raise(error: OSError) -> None:
    """`os.walk`'s error, raised, where os.walk would skip the path."""
    raise error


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
