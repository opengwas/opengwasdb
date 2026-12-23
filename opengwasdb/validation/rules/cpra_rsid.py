"""The rsid rules of a 0.4.0 release: dbSNP's integer rsid index and alias index (spec §4.0,
§20.0a; issue #524, ADR 0110).

`variant_table.rsid_integer_index` and `variant_table.rsid_alias_index` take the place of
0.3.0's string index rules, which are not judged on 0.4.0; both read the index files
themselves, since a row's rsid is the index's alone (§4.0). `variant_table.rsid_dbsnp`
joins a sample of the rows to the dbSNP table `validate --dbsnp PATH` names. A release
whose build wrote no rsid index fails the first two, since each requires both files of its
pair to be present (§20.0a); it is not skipped.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from opengwasdb.store.open import RSID_ALIAS_FILES, RSID_INDEX_FILES
from opengwasdb.validation.rule import Check, Fold, Kind, Rule, Skip, Target
from opengwasdb.validation.rules.cpra_manifest import CPRA_NORMAL_FORM
from opengwasdb.validation.rules.cpra_reference import SAMPLE_ROWS, sample
from opengwasdb.validation.rules.release import REQUIRED
from opengwasdb.validation.rules.variants import VARIANT_TABLE, TableBlock, own_0_4_0_table
from opengwasdb.variants.dbsnp import DbsnpRsids, UnreadableDbsnpRsids

RSID_INTEGER_INDEX: Final = "variant_table.rsid_integer_index"
RSID_ALIAS_INDEX: Final = "variant_table.rsid_alias_index"

INDEX_FILES: Final = RSID_INDEX_FILES
ALIAS_FILES: Final = RSID_ALIAS_FILES
_INDEX_DTYPES: Final = (np.dtype("<u4"), np.dtype("<i4"))
_ALIAS_DTYPES: Final = (np.dtype("<u4"), np.dtype("<u4"))
_NAMED: Final = 3

_Array = npt.NDArray[np.integer]


def _load(path: Path, dtype: np.dtype[np.generic]) -> _Array | str:
    """One of a pair's files, or the words that say why it is not what §4.0 gives."""
    if not path.is_file():
        if path.exists() or path.is_symlink():
            return f"{path.name} is not a regular file"
        return f"{path.name} is missing"
    try:
        array = np.lib.format.open_memmap(path, mode="r")
    except (OSError, ValueError, EOFError) as exc:
        return f"{path.name} cannot be read: {exc}"
    if array.ndim != 1:
        return f"{path.name} has {array.ndim} dimensions, not one"
    if array.dtype != dtype:
        return f"{path.name} is {array.dtype.str}, not {dtype.str}"
    loaded: _Array = array
    return loaded


def _pair(
    root: Path, names: tuple[str, str], dtypes: tuple[np.dtype[np.generic], np.dtype[np.generic]]
) -> tuple[tuple[_Array, _Array] | None, list[str]]:
    """Both files of a pair, one-dimensional, of their dtypes and of one length; or the
    faults that say which is not."""
    loaded = [_load(root / name, dtype) for name, dtype in zip(names, dtypes, strict=True)]
    faults = [item for item in loaded if isinstance(item, str)]
    if faults:
        return None, faults
    first, second = (item for item in loaded if not isinstance(item, str))
    if len(first) != len(second):
        return None, [f"{names[0]} has {len(first)} entries but {names[1]} has {len(second)}"]
    return (first, second), []


def _first(where: npt.NDArray[np.bool_]) -> int:
    return int(np.flatnonzero(where)[0])


def _index_order_faults(numbers: _Array, rows: _Array, n_rows: int) -> Iterator[str]:
    """The index's rs numbers rise and are at least 1, its rows rise within one rs number,
    and each is a row of the release, once."""
    if len(numbers) and int(numbers.min()) < 1:
        yield f"entry {_first(numbers < 1)} of variant_rsid_index.npy is rs0, which is no rsid"
    falling = numbers[1:] < numbers[:-1]
    if falling.any():
        at = _first(falling) + 1
        yield (
            f"variant_rsid_index.npy falls at entry {at}: rs{int(numbers[at])} after "
            f"rs{int(numbers[at - 1])}"
        )
    tied = (numbers[1:] == numbers[:-1]) & (rows[1:] <= rows[:-1])
    if tied.any():
        at = _first(tied) + 1
        yield (
            f"variant_rsid_index_rows.npy does not rise at entry {at}, within "
            f"rs{int(numbers[at])}: "
            f"row {int(rows[at])} after row {int(rows[at - 1])}"
        )
    outside = (rows < 0) | (rows >= n_rows)
    if outside.any():
        at = _first(outside)
        yield (
            f"entry {at} of variant_rsid_index_rows.npy is row {int(rows[at])}, not a row of the "
            f"release (0 to {n_rows - 1})"
        )
    elif len(np.unique(rows)) != len(rows):
        yield "variant_rsid_index_rows.npy names a row more than once"


@dataclass
class _Index:
    """The rsid index of a release, and what is wrong with it."""

    numbers: _Array | None = None
    rows: _Array | None = None
    faults: list[str] = field(default_factory=list)
    reported_fault: bool = False
    #: Each row's rs number, 0 for a row the index does not name; only where it is sound.
    inverse: npt.NDArray[np.uint32] | None = None
    #: Both folds measure each block in turn, so they can share its comparison.
    last_naming: tuple[int, _Naming] | None = None


def rsid_index(target: Target) -> _Index:
    """The release's rsid index, read once for the run (`Target.remember`)."""
    return target.remember("rsid_integer_index", lambda: _read_index(target))


def _read_index(target: Target) -> _Index:
    n_rows = target.variant_axis.n_variants
    pair, faults = _pair(target.store.path, INDEX_FILES, _INDEX_DTYPES)
    if pair is None:
        return _Index(faults=faults)
    numbers, rows = pair
    found = _Index(numbers, rows, list(_index_order_faults(numbers, rows, n_rows)))
    if not found.faults:
        inverse = np.zeros(n_rows, dtype=np.uint32)
        inverse[np.asarray(rows, dtype=np.int64)] = numbers
        found.inverse = inverse
    return found


def _table_numbers(block: TableBlock) -> npt.NDArray[np.int64]:
    """Each row's rs number as the table gives it: 0 for `.`, -1 for a cell that is no rsid."""
    numbers = np.zeros(len(block.records), dtype=np.int64)
    for k, record in enumerate(block.records):
        cell = record.rsid
        if cell is None:
            continue
        digits = cell[2:]
        numbers[k] = (
            int(digits) if cell.startswith("rs") and digits.isascii() and digits.isdigit() else -1
        )
    return numbers


@dataclass(frozen=True)
class _Naming:
    """How many rows the index names otherwise than the table does, and the first."""

    differing: int = 0
    first: str = ""

    def __add__(self, other: _Naming) -> _Naming:
        return _Naming(self.differing + other.differing, self.first or other.first)


def _naming(target: Target, block: TableBlock) -> _Naming:
    """Each row's rsid as the inverted index names it against the table's cell."""
    index = rsid_index(target)
    if index.inverse is None:
        return _Naming()
    if index.last_naming is None or index.last_naming[0] != block.start:
        index.last_naming = (block.start, _compare_naming(index.inverse, block))
    return index.last_naming[1]


def _compare_naming(inverse: npt.NDArray[np.uint32], block: TableBlock) -> _Naming:
    held = max(min(len(block.records), len(inverse) - block.start), 0)
    named = inverse[block.start : block.start + held].astype(np.int64)
    wrong = np.flatnonzero(named != _table_numbers(block)[:held])
    if not len(wrong):
        return _Naming()
    k = int(wrong[0])
    cell = block.records[k].rsid
    return _Naming(
        len(wrong),
        f"row {block.start + k}: the index names rs{int(named[k])}, variants.tsv.gz {cell!r}",
    )


def _judge_index(target: Target, total: _Naming) -> Iterator[str]:
    index = rsid_index(target)
    index.reported_fault = bool(index.faults or total.differing)
    yield from index.faults
    yield from _naming_faults(total)


def _naming_faults(total: _Naming) -> Iterator[str]:
    if total.differing:
        yield (
            f"the rsid index, inverted, names {total.differing} row(s) otherwise than "
            f"variants.tsv.gz does; first, {total.first}"
        )


def _alias_order_faults(merged: _Array, current: _Array) -> Iterator[str]:
    for name, values in zip(ALIAS_FILES, (merged, current), strict=True):
        if len(values) and int(values.min()) < 1:
            yield f"entry {_first(values < 1)} of {name} is rs0, which is no rsid"
    rising = merged[1:] <= merged[:-1]
    if rising.any():
        at = _first(rising) + 1
        yield (
            f"variant_rsid_alias_merged.npy does not strictly rise at entry {at}: "
            f"rs{int(merged[at])} after rs{int(merged[at - 1])}"
        )


def _in(values: _Array, held: _Array) -> npt.NDArray[np.bool_]:
    """Whether each of `values` is in `held`, which rises: the index is judged for its
    membership only once its order holds (`_index_order_faults`). A binary search of it,
    where `np.isin` sorted both, the index's 49.9 million entries twice a run, 86 s of the
    driver's on OGS-00011 (#599 round 11)."""
    values, held = np.asarray(values), np.asarray(held)
    if not len(held):
        return np.zeros(len(values), dtype=bool)
    at = np.searchsorted(held, values)
    return np.asarray((at < len(held)) & (held[np.minimum(at, len(held) - 1)] == values))


def _alias_membership_faults(
    target: Target, merged: _Array, current: _Array, total: _Naming
) -> Iterator[str]:
    index = rsid_index(target)
    if index.numbers is None:
        yield (
            f"the {len(merged)} alias(es) cannot be checked against the rsid index, which is "
            f"absent or unreadable ({INDEX_FILES[0]} and {INDEX_FILES[1]}: see "
            "variant_table.rsid_integer_index): every alias's current rsid must be in it"
        )
        return
    # A selected alias rule can run on its own. Skip only when the integer rule
    # already reported the defect, so the selection cannot accept a broken index.
    if index.reported_fault:
        raise Skip(RSID_INTEGER_INDEX)
    if index.faults:
        yield (
            "alias membership cannot be checked against a malformed rsid index: "
            f"{index.faults[0]}"
        )
        return
    if total.differing:
        yield from _naming_faults(total)
        return
    unheld = ~_in(current, index.numbers)
    if unheld.any():
        at = _first(unheld)
        yield (
            f"alias rs{int(merged[at])} -> rs{int(current[at])}: the current rsid is not in "
            "variant_rsid_index.npy, so the alias finds no row"
        )
    named = _in(merged, index.numbers)
    if named.any():
        at = _first(named)
        yield (
            f"alias rs{int(merged[at])} -> rs{int(current[at])}: the merged rsid is in "
            "variant_rsid_index.npy, so a name is also an alias"
        )


def _judge_alias(target: Target, total: _Naming) -> Iterator[str]:
    pair, faults = _pair(target.store.path, ALIAS_FILES, _ALIAS_DTYPES)
    if pair is None:
        yield from faults
        return
    faults = list(_alias_order_faults(*pair))
    if faults:
        yield from faults
        return
    index = rsid_index(target)
    readable_index_fault = index.numbers is not None and bool(index.faults)
    if total.differing or len(pair[0]) or readable_index_fault:
        yield from _alias_membership_faults(target, *pair, total)


def _dbsnp_table(target: Target) -> tuple[DbsnpRsids | None, list[str]]:
    path = target.options.dbsnp
    if path is None:
        raise Skip("not run: validate was given no derived dbSNP table (--dbsnp PATH)")
    try:
        table = DbsnpRsids(Path(path))
    except UnreadableDbsnpRsids as exc:
        return None, [f"the dbSNP table cannot be read: {exc}"]
    return table, list(_table_identity_faults(target, table))


def _table_identity_faults(target: Target, table: DbsnpRsids) -> Iterator[str]:
    """The table is the dbSNP release the release's rsids were joined from."""
    named = target.store.manifest.provenance["dbsnp"]
    recorded = table.provenance.get("dbsnp", {})
    pairs = (
        ("vcf sha256", recorded.get("vcf", {}).get("sha256"), named["vcf"]["sha256"]),
        ("merged sha256", recorded.get("merged", {}).get("sha256"), named["merged"]["sha256"]),
        (
            "sequence digest",
            table.provenance.get("byte_genome", {}).get("sequence_digest"),
            named["table"]["sequence_digest"],
        ),
        # Version 1 withheld a disputed CPRA and version 2 names it (ADR 0110 §1).
        ("format_version", table.provenance.get("format_version"),
         named["table"].get("format_version")),
    )
    for what, held, wanted in pairs:
        if held != wanted:
            yield (
                f"the dbSNP table's {what} is {held}, but the release's provenance.dbsnp "
                f"names {wanted}: not the table it was named from"
            )


def _row_cpras(target: Target, rows: _Array) -> list[str]:
    axis = target.variant_axis
    return [str(c) for c in axis.identity_by_indices(rows, expect_space=axis.index_space)["cpra"]]


def _sampled_faults(
    target: Target, table: DbsnpRsids, inverse: npt.NDArray[np.uint32]
) -> list[str]:
    everything = np.arange(len(inverse), dtype=np.int64)
    rows = sample(everything, SAMPLE_ROWS, target.options.fidelity_seed)
    faults: list[str] = []
    for start in range(0, len(rows), 50_000):
        window = rows[start : start + 50_000]
        cpras = _row_cpras(target, window)
        looked = table.lookup(cpras)
        expected = np.where(looked.named, looked.rsid, 0).astype(np.int64)
        held = inverse[window].astype(np.int64)
        for k in np.flatnonzero(expected != held).tolist():
            faults.append(
                f"row {int(window[k])}: {cpras[k]} has rs{int(held[k])} in the index, "
                f"but dbSNP's is rs{int(expected[k])}"
            )
    return faults


def rsid_dbsnp(target: Target) -> Iterator[str]:
    """Each sampled row's rsid is dbSNP's for its CPRA, and the alias index is the table's
    pairs whose current rsid is in the rsid index."""
    table, faults = _dbsnp_table(target)
    yield from faults
    index = rsid_index(target)
    if table is None or faults or index.inverse is None or index.numbers is None:
        return
    found = _sampled_faults(target, table, index.inverse)
    if found:
        yield (
            f"{len(found)} sampled row(s) name an rsid that is not dbSNP's for their CPRA; "
            f"first: {'; '.join(found[:_NAMED])}"
        )
    yield from _alias_pairs_in(target, table, index)


def _alias_pairs_in(target: Target, table: DbsnpRsids, index: _Index) -> Iterator[str]:
    assert index.numbers is not None
    pair, faults = _pair(target.store.path, ALIAS_FILES, _ALIAS_DTYPES)
    yield from faults
    if pair is None:
        return
    keep = _in(table.merged_current_rsid, index.numbers)
    wanted = (np.asarray(table.merged_rsid[keep]), np.asarray(table.merged_current_rsid[keep]))
    held = (np.asarray(pair[0]), np.asarray(pair[1]))
    if len(wanted[0]) != len(held[0]) or any(
        not np.array_equal(a, b) for a, b in zip(wanted, held, strict=True)
    ):
        yield (
            f"the alias index holds {len(held[0])} pair(s), but dbSNP's table has "
            f"{len(wanted[0])} whose current rsid is in the rsid index: it is not exactly them"
        )


_INTEGER_INDEX_RULE = Fold(
    name=RSID_INTEGER_INDEX,
    kinds=Kind.RELEASE,
    when=own_0_4_0_table,
    after=(REQUIRED,),
    scan=VARIANT_TABLE,
    zero=_Naming(),
    measure=_naming,
    judge=_judge_index,
)

RULES: dict[str, Rule] = {
    RSID_INTEGER_INDEX: _INTEGER_INDEX_RULE,
    RSID_ALIAS_INDEX: replace(_INTEGER_INDEX_RULE, name=RSID_ALIAS_INDEX, judge=_judge_alias),
    "variant_table.rsid_dbsnp": Check(
        name="variant_table.rsid_dbsnp",
        kinds=Kind.RELEASE,
        when=own_0_4_0_table,
        after=(REQUIRED, CPRA_NORMAL_FORM, "manifest.dbsnp", RSID_INTEGER_INDEX, RSID_ALIAS_INDEX),
        run=rsid_dbsnp,
    ),
}
