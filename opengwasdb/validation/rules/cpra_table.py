"""The Store Variant Table rules of a 0.4.0 release: its CPRA keys (spec §4.0, §20.0a).

A 0.4.0 row's key is its CPRA, `chrom:pos:REF:ALT`, normal by shape and named once. These
folds ride the one streamed read of the table that `variants.VARIANT_TABLE` makes, and take
the place of the 0.3 folds that name an ALID, a `source_alid` or a string rsID (which
`variants` no longer judges on 0.4.0); the rules that read a sequence are `cpra_reference`'s.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from concurrent.futures import BrokenExecutor
from dataclasses import dataclass, field, replace
from typing import Final

import numpy as np
from ogquery.cpra_query import parse_cpra
from ogquery.identity import VariantNormalisationError

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding.memory import pool_workers
from opengwasdb.store_reader.source_alid_sidecar import SourceAlidSidecar
from opengwasdb.store_reader.variant_axis import AnyVariantRecord, CpraVariantRecord
from opengwasdb.validation.rule import Fold, Kind, PoolFailure, Rule, Target, WorkerLost
from opengwasdb.validation.rules.release import REQUIRED
from opengwasdb.validation.rules.variants import (
    VARIANT_TABLE,
    TableBlock,
    identity,
    own_0_4_0_table,
    records_a_lift,
    sidecar_rows,
    unreadable_lift,
)

#: The table's own indel rows, remembered by `cpra_shape` for `variant_table.indel_left_aligned`
#: to sample from: the one read of the table finds them, and no rule reads it again.
INDEL_ROWS_KEY: Final = "cpra_indel_rows"


def shape_fault(cpra: str) -> str | None:
    """Why `cpra` is not a CPRA normal by shape (spec §4.0), or None where it is.

    ogquery's `parse_cpra` is the one judge of a primary contig's canonical label, a position
    of at least 1, REF and ALT non-empty, A/C/G/T only and different, and `trim_alleles`
    leaving it unchanged (it names the trimmed form); its answer is the CPRA itself where
    the text is already in that form, so a spelling it would respell (`chr1`, a lower-case
    base) is not.
    """
    try:
        parsed = parse_cpra(cpra)
    except VariantNormalisationError as exc:
        return str(exc)
    return None if parsed.cpra == cpra else f"it is spelt {cpra!r}, a normal CPRA {parsed.cpra!r}"


@dataclass(frozen=True)
class _CpraRows:
    """How many rows a block held, how many the sidecar names by another CPRA, and how
    many the table's own columns contradict, with the first of each."""

    rows: int = 0
    differing: int = 0
    first: str = ""
    misfielded: int = 0
    first_misfielded: str = ""

    def __add__(self, other: _CpraRows) -> _CpraRows:
        return _CpraRows(
            self.rows + other.rows,
            self.differing + other.differing,
            self.first or other.first,
            self.misfielded + other.misfielded,
            self.first_misfielded or other.first_misfielded,
        )


def _cpra_record(record: AnyVariantRecord) -> CpraVariantRecord:
    """The 0.4.0 row a block of a 0.4.0 table holds."""
    if not isinstance(record, CpraVariantRecord):
        raise TypeError(
            f"variant {record.variant_index} is not a 0.4.0 row: {type(record).__name__}"
        )
    return record


def _misfielded(record: AnyVariantRecord) -> bool:
    """Whether the row's `chromosome`, `position`, `ref` or `alt` are not its CPRA's."""
    row = _cpra_record(record)
    fields = (row.chromosome, str(row.position), row.ref, row.alt)
    return tuple(row.cpra.split(":")) != fields


def _cpra_rows(target: Target, block: TableBlock) -> _CpraRows:
    """Each row's CPRA in the sidecar against the table's, and the table's four columns
    against that CPRA's four fields; a row past the sidecar's end counts by its row count
    (`_judge_cpra_sidecar`)."""
    named = sidecar_rows(target, block)
    n_rows = named.rows
    misfielded = [k for k, r in enumerate(block.records) if _misfielded(r)]
    first_misfielded = ""
    if misfielded:
        k = misfielded[0]
        row = _cpra_record(block.records[k])
        first_misfielded = (
            f"row {block.start + k}: CPRA {row.cpra!r} but chromosome {row.chromosome!r}, "
            f"position {row.position!r}, ref {row.ref!r}, alt {row.alt!r}"
        )
    return _CpraRows(n_rows, named.differing, named.first, len(misfielded), first_misfielded)


def _judge_cpra_sidecar(target: Target, total: _CpraRows) -> Iterator[str]:
    """The CPRA sidecar names every row by the CPRA the table gives it, and is itself
    ordered (spec §4.0): its offsets, order and keys, as 0.3.0's ALID sidecar's are."""
    problems = list(target.variant_axis.alid_index.problems(total.rows, total.rows))
    yield from problems
    if not problems and total.differing:
        yield (
            f"the CPRA sidecar names {total.differing} row(s) by another CPRA than "
            f"variants.tsv.gz does; first, {total.first}"
        )
    if total.misfielded:
        yield (
            f"{total.misfielded} row(s) of variants.tsv.gz have a chromosome, position, ref or "
            f"alt that is not their CPRA's own field; first, {total.first_misfielded}"
        )


@dataclass(frozen=True)
class _Shape:
    """How many rows are not normal by shape, the first, and the table's indel rows."""

    n_rows: int = 0
    first: str = ""
    indels: tuple[np.ndarray[tuple[int], np.dtype[np.int64]], ...] = field(default_factory=tuple)

    def __add__(self, other: _Shape) -> _Shape:
        return _Shape(
            self.n_rows + other.n_rows, self.first or other.first, self.indels + other.indels
        )


def _is_indel(cpra: str) -> bool:
    parts = cpra.split(":")
    return len(parts) == 4 and len(parts[2]) != len(parts[3])


def _shape(_target: Target, block: TableBlock) -> _Shape:
    """Each row whose CPRA is not normal by shape, and which rows of the block are indels."""
    n_rows, first = 0, ""
    indels: list[int] = []
    for offset, record in enumerate(block.records):
        cpra = identity(record)
        fault = shape_fault(cpra)
        if fault is not None:
            n_rows += 1
            first = first or f"row {block.start + offset}: {cpra!r}, {fault}"
        elif _is_indel(cpra):
            indels.append(block.start + offset)
    return _Shape(n_rows, first, (np.asarray(indels, dtype=np.int64),))


def _judge_shape(target: Target, total: _Shape) -> Iterator[str]:
    indels = np.concatenate(total.indels) if total.indels else np.zeros(0, dtype=np.int64)
    target.remember(INDEL_ROWS_KEY, lambda: indels)
    if total.n_rows:
        yield (
            f"{total.n_rows} row(s) of variants.tsv.gz hold a CPRA that is not well-formed and "
            f"normal by shape (spec §4.0); first, {total.first}"
        )


#: The top bits of a hash's first word that say which partition it is kept in: each
#: partition is sorted on its own, on the run's workers (#599 round 11).
_PARTITION_BITS = 8
_PARTITIONS = 1 << _PARTITION_BITS
#: What sorting one partition holds a row by: its hash and row, the sort's order and the
#: sorted copy, and the comparisons.
_SORT_BYTES_A_ROW = 96
#: The hashes one worker is forked for: a few seconds' sort (OGS-00011's 49.9 million
#: take 24). A table of fewer is sorted where the pass is driven, whatever the run's
#: workers: a splice validates on every usable CPU, and a fork each would outweigh it.
_ROWS_A_SORT_WORKER = 2_000_000

#: One partition's hashes and their rows, each in row order.
_Part = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class _Hashes:
    """Every row's 128-bit hash of its CPRA, with its row, kept by the hash's top bits in
    `_PARTITIONS` partitions, each in row order.

    A block's measure holds its own rows' partitions (`block`), cut wherever the block was
    read; the total holds a list of them per partition, filled in place as each block is
    added, so the zero holds nothing and is never written to. Sorted a partition at a
    time, in partition order, the hashes fall in the order one sort of them all puts them
    in, ties in row order.
    """

    parts: tuple[list[_Part], ...] | None = None
    block: tuple[_Part, ...] = ()

    def __add__(self, other: _Hashes) -> _Hashes:
        parts = self.parts if self.parts is not None else tuple([] for _ in range(_PARTITIONS))
        for held, more in zip(parts, other.block, strict=False):
            if len(more[1]):
                held.append(more)
        return _Hashes(parts)


def _hash(cpra: str) -> tuple[int, int]:
    digest = hashlib.blake2b(cpra.encode(), digest_size=16).digest()
    return int.from_bytes(digest[:8], "little"), int.from_bytes(digest[8:], "little")


def _hashes(_target: Target, block: TableBlock) -> _Hashes:
    """The hash of each row's CPRA, two uint64 columns, and its row, cut into partitions."""
    n = len(block.records)
    pairs = np.array([_hash(identity(record)) for record in block.records], dtype=np.uint64)
    pairs = pairs.reshape(n, 2)
    rows = np.arange(block.start, block.start + n, dtype=np.int64)
    prefix = (pairs[:, 0] >> np.uint64(64 - _PARTITION_BITS)).astype(np.intp)
    order = np.argsort(prefix, kind="stable")
    cuts = np.searchsorted(prefix[order], np.arange(1, _PARTITIONS))
    keys, at = np.split(pairs[order], cuts), np.split(rows[order], cuts)
    return _Hashes(block=tuple(zip(keys, at, strict=True)))


def _repeated_rows(keys: np.ndarray, rows: np.ndarray) -> list[tuple[int, int]]:
    """Each pair of rows, `(first, second)`, whose 128-bit hashes are equal: neighbours in
    a stable sort of the hashes, so every row of a run is paired with the first."""
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    ordered = keys[order]
    same = np.flatnonzero((ordered[1:] == ordered[:-1]).all(axis=1)) + 1
    pairs = []
    for at in same.tolist():
        first = at - 1
        while first > 0 and (ordered[first - 1] == ordered[at]).all():
            first -= 1
        pairs.append((int(rows[order[first]]), int(rows[order[at]])))
    return pairs


def _partition_repeats(parts: tuple[list[_Part], ...], p: int) -> list[tuple[int, int]]:
    """Partition `p`'s repeated pairs, in the order its sorted hashes put them."""
    held = parts[p]
    if not held:
        return []
    keys = np.concatenate([keys for keys, _rows in held])
    return _repeated_rows(keys, np.concatenate([rows for _keys, rows in held]))


def _repeats(target: Target, total: _Hashes) -> list[tuple[int, int]]:
    """Every repeated pair, partition by partition in partition order, so in the order one
    sort of every hash puts them; the partitions are sorted on the run's workers."""
    parts = total.parts
    if parts is None:
        return []
    workers = _sort_workers(target, parts)
    if workers <= 1:
        return [pair for p in range(_PARTITIONS) for pair in _partition_repeats(parts, p)]
    return _sorted_on(parts, workers)


def _sorted_on(parts: tuple[list[_Part], ...], workers: int) -> list[tuple[int, int]]:
    """`_repeats` on `workers` forked workers. The pool's own failure -- a worker killed,
    for memory say, or a fork the host refused -- fails the run, naming the partition it
    was waiting for: it says nothing about the Store, so it is no finding (ADR 0074)."""
    pairs: list[tuple[int, int]] = []
    waiting = 0
    try:
        for found in ordered_map(_partition_repeats, range(_PARTITIONS), workers, shared=parts):
            pairs.extend(found)
            waiting += 1
    except BrokenExecutor as exc:
        raise WorkerLost(_sort_failed("a forked worker died", waiting)) from exc
    except Exception as exc:  # the pool's own failure: the sort reads nothing of the Store
        raise PoolFailure(_sort_failed(f"the worker pool failed ({exc!r})", waiting)) from exc
    return pairs


def _sort_failed(what: str, waiting: int) -> str:
    return (
        f"variant_table.cpra_unique: {what} while sorting the CPRA hashes, waiting for "
        f"partition {waiting} of {_PARTITIONS}; no finding is made of a sort that never ended"
    )


def _sort_workers(target: Target, parts: tuple[list[_Part], ...]) -> int:
    """The workers the partitions are sorted on: one each `_ROWS_A_SORT_WORKER` hashes, no
    more than the run's, as many as memory holds the largest partition's sort."""
    sizes = [sum(len(rows) for _keys, rows in held) for held in parts]
    workers = min(target.options.n_workers, -(-sum(sizes) // _ROWS_A_SORT_WORKER))
    if workers <= 1:
        return 1
    return pool_workers(
        workers, max(max(sizes), 1) * _SORT_BYTES_A_ROW, what="variant_table.cpra_unique",
        unit="partition", units=_PARTITIONS, result_bytes=4_096,
    )


def _confirmed(target: Target, pairs: list[tuple[int, int]]) -> list[tuple[int, int, str]]:
    """The pairs whose two rows hold one CPRA as text, read from the table once more: a
    hash that matches is not yet a repeat, and this runs only where one does."""
    wanted = {row for pair in pairs for row in pair}
    held: dict[int, str] = {}
    for row, record in enumerate(target.variant_axis.written_table_records()):
        if row in wanted:
            held[row] = identity(record)
        if len(held) == len(wanted):
            break
    return [(a, b, held[a]) for a, b in pairs if held.get(a) == held.get(b)]


def _judge_repeats(target: Target, total: _Hashes) -> Iterator[str]:
    """No two rows hold one CPRA, however far apart they are (spec §20.0a): exact over the
    whole table, by sorting every row's 128-bit hash and then confirming a match as text."""
    pairs = _repeats(target, total)
    for first, second, cpra in _confirmed(target, pairs)[:1]:
        yield (
            f"two rows of variants.tsv.gz hold one CPRA, {cpra!r} is held by rows {first} and "
            f"{second}: a lookup by it would answer one and hide the other"
        )


@dataclass(frozen=True)
class _SourceCpraRows:
    """How many rows the table counts, how many the sidecar says were sourced, how many
    it gives another row's locus (state 2), and the first row it names otherwise than the
    table does."""

    n_rows: int = 0
    n_sourced: int = 0
    n_other: int = 0
    differing: int = 0
    first: str = ""

    def __add__(self, other: _SourceCpraRows) -> _SourceCpraRows:
        return _SourceCpraRows(
            self.n_rows + other.n_rows,
            self.n_sourced + other.n_sourced,
            self.n_other + other.n_other,
            self.differing + other.differing,
            self.first or other.first,
        )


def _sidecar(target: Target) -> SourceAlidSidecar:
    sidecar = target.variant_axis.source_alid_sidecar
    if sidecar is None:
        raise ValueError("a 0.4.0 Variant Axis opened without its source_cpra sidecar")
    return sidecar


def _source_rows(target: Target, block: TableBlock) -> _SourceCpraRows:
    """Each row's `source_cpra` in the sidecar against the table's (`SourceAlidSidecar.differing`,
    the layout being 0.3.0's); a row past the sidecar's end counts by its row count."""
    sidecar = _sidecar(target)
    records = block.records
    start, stop = block.start, block.start + len(records)
    sources = [_cpra_record(r).source_cpra for r in records]
    differing = sidecar.differing(
        start, sources, [identity(r) for r in records], expect_space=sidecar.index_space
    )
    first = ""
    if differing:
        row = differing[0]
        first = (
            f"row {row}: the sidecar holds state {int(sidecar.state[row])}, variants.tsv.gz "
            f"{sources[row - start]!r} for CPRA {identity(records[row - start])!r}"
        )
    held = max(min(len(records), len(sidecar.state) - start), 0)
    n_other = int(np.count_nonzero(np.asarray(sidecar.state[start : start + held]) == 2))
    sourced = sidecar.sourced(start, stop, expect_space=sidecar.index_space)
    return _SourceCpraRows(len(records), sourced, n_other, len(differing), first)


def _judge_source_cpra_sidecar(target: Target, total: _SourceCpraRows) -> Iterator[str]:
    sidecar = _sidecar(target)
    problems = list(sidecar.problems(total.n_rows))
    yield from problems
    if not problems and total.differing:
        yield (
            f"the source_cpra sidecar names {total.differing} row(s) otherwise than "
            f"variants.tsv.gz does, so variants_table() and resolved rows would give another "
            f"source_cpra; first, {total.first}"
        )


def _judge_source_cpra(target: Target, total: _SourceCpraRows) -> Iterator[str]:
    """A lifted release has an observed row with a `source_cpra`, and an unlifted one has no
    row naming another locus than its own CPRA (spec §4.0)."""
    unreadable = unreadable_lift(target)
    if unreadable:
        yield unreadable.replace("source_alid", "source_cpra")
    elif records_a_lift(target):
        if total.n_rows and not total.n_sourced:
            yield (
                f"manifest.json records a liftover but none of the {total.n_rows} rows of "
                "variants.tsv.gz carries a source_cpra: a build or Reference Completion dropped "
                "the lift's provenance (#449) -- rebuild the release from source"
            )
    elif total.n_other:
        yield (
            f"manifest.json records no liftover, but {total.n_other} row(s) of the source_cpra "
            "sidecar name a locus other than their own CPRA (state 2): a GRCh38 source's row "
            "names its own CPRA (spec §4.0)"
        )


_RULES: tuple[Rule, ...] = (
    Fold(
        name="variant_table.cpra_sidecar",
        kinds=Kind.RELEASE,
        after=(REQUIRED,),
        scan=VARIANT_TABLE,
        zero=_CpraRows(),
        measure=_cpra_rows,
        judge=_judge_cpra_sidecar,
    ),
    Fold(
        name="variant_table.source_cpra_sidecar",
        kinds=Kind.RELEASE,
        after=(REQUIRED,),
        scan=VARIANT_TABLE,
        zero=_SourceCpraRows(),
        measure=_source_rows,
        judge=_judge_source_cpra_sidecar,
    ),
    Fold(
        name="variant_table.cpra_shape",
        kinds=Kind.RELEASE,
        after=(REQUIRED,),
        witnesses=("contig_not_primary",),
        scan=VARIANT_TABLE,
        zero=_Shape(),
        measure=_shape,
        judge=_judge_shape,
    ),
    Fold(
        name="variant_table.cpra_unique",
        kinds=Kind.RELEASE,
        after=(REQUIRED,),
        scan=VARIANT_TABLE,
        zero=_Hashes(),
        measure=_hashes,
        judge=_judge_repeats,
    ),
    Fold(
        name="variant_table.source_cpra",
        kinds=Kind.RELEASE,
        after=(REQUIRED,),
        scan=VARIANT_TABLE,
        zero=_SourceCpraRows(),
        measure=_source_rows,
        judge=_judge_source_cpra,
    ),
)

#: Each rule of this module, and the 0.3 rule it stands in the place of in §20.0's table
#: (`splice`), which `variants.RULES` no longer judges on 0.4.0.
_AFTER: Final = {
    "variant_table.alid_sidecar": ("variant_table.cpra_sidecar",),
    "variant_table.source_alid_sidecar": ("variant_table.source_cpra_sidecar",),
    "variant_table.indel_order": ("variant_table.cpra_shape", "variant_table.cpra_unique"),
    "variant_table.source_alid": ("variant_table.source_cpra",),
}

_BY_NAME: Final = {rule.name: replace(rule, when=own_0_4_0_table) for rule in _RULES}


def splice(rules: tuple[Rule, ...], more: dict[str, tuple[Rule, ...]]) -> tuple[Rule, ...]:
    """`rules` with this module's folds, and `more` (other modules' rules), each placed
    straight after the rule §20.0a says it stands in the place of."""
    placed: list[Rule] = []
    for rule in rules:
        placed.append(rule)
        placed.extend(_BY_NAME[name] for name in _AFTER.get(rule.name, ()))
        placed.extend(more.get(rule.name, ()))
    return tuple(placed)
