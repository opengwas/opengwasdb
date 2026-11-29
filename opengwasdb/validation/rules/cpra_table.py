"""The Store Variant Table rules of a 0.4.0 release: its CPRA keys (spec §4.0, §20.0a).

A 0.4.0 row's key is its CPRA, `chrom:pos:REF:ALT`, normal by shape and named once. These
folds ride the one streamed read of the table that `variants.VARIANT_TABLE` makes, and take
the place of the 0.3 folds that name an ALID, a `source_alid` or a string rsID (which
`variants` no longer judges on 0.4.0); the rules that read a sequence are `cpra_reference`'s.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Final

import numpy as np
from ogquery.cpra import trim_alleles
from ogquery.identity import VALID_BASES, normalise_chromosome

from opengwasdb.store_reader.identity import is_primary_contig
from opengwasdb.store_reader.source_alid_sidecar import SourceAlidSidecar
from opengwasdb.store_reader.variant_axis import AnyVariantRecord, CpraVariantRecord
from opengwasdb.validation.rule import Fold, Kind, Rule, Target
from opengwasdb.validation.rules.release import REQUIRED
from opengwasdb.validation.rules.variants import (
    VARIANT_TABLE,
    TableBlock,
    identity,
    is_0_4_0,
    records_a_lift,
    sidecar_rows,
    unreadable_lift,
)

#: The table's own indel rows, remembered by `cpra_shape` for `variant_table.indel_left_aligned`
#: to sample from: the one read of the table finds them, and no rule reads it again.
INDEL_ROWS_KEY: Final = "cpra_indel_rows"

_DECIMAL: Final = re.compile(r"[1-9][0-9]*")


def shape_fault(cpra: str) -> str | None:
    """Why `cpra` is not a CPRA normal by shape (spec §4.0), or None where it is.

    A primary contig's canonical label, a position of at least 1 spelt without a sign or
    a leading zero, REF and ALT non-empty, A/C/G/T only and different, and
    `trim_alleles` leaving it unchanged (a failure names the trimmed form).
    """
    parts = cpra.split(":")
    if len(parts) != 4:
        return "it is not chrom:pos:REF:ALT"
    chromosome, position_text, ref, alt = parts
    if not is_primary_contig(chromosome) or _label(chromosome) != chromosome:
        return f"{chromosome!r} is not a primary contig's canonical label"
    if not _DECIMAL.fullmatch(position_text):
        return f"the position {position_text!r} is not a decimal number of at least 1"
    return _allele_fault(chromosome, int(position_text), ref, alt)


def _allele_fault(chromosome: str, position: int, ref: str, alt: str) -> str | None:
    """`shape_fault`'s judgement of the alleles, the place being well-formed."""
    for name, allele in (("REF", ref), ("ALT", alt)):
        if not allele or not set(allele) <= VALID_BASES:
            return f"{name} {allele!r} is empty or holds a base other than A, C, G and T"
    if ref == alt:
        return "REF and ALT are the same"
    trimmed = trim_alleles(position, ref, alt)
    if trimmed != (position, ref, alt):
        return f"trim_alleles leaves {chromosome}:{trimmed[0]}:{trimmed[1]}:{trimmed[2]}"
    return None


def _label(chromosome: str) -> str | None:
    try:
        return normalise_chromosome(chromosome)
    except ValueError:
        return None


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


@dataclass(frozen=True)
class _Repeats:
    """The first CPRA two rows hold, and the last row of the block, for the next to compare."""

    first: str = ""
    last: tuple[int, str] | None = None

    def __add__(self, other: _Repeats) -> _Repeats:
        return _Repeats(self.first or other.first, other.last or self.last)


def _repeats(_target: Target, block: TableBlock) -> _Repeats:
    """The first CPRA held by two rows of the block, and by the row before it.

    The table is sorted by CPRA, so a repeat sits beside its twin; a block holds its
    repeats in a set, whatever their order, and the row before it carries the comparison
    across its start. (A table whose rows are out of order fails `variant_table.cpra_sidecar`,
    whose keys must strictly rise.)
    """
    seen: dict[str, int] = {}
    if block.previous is not None:
        seen[identity(block.previous)] = block.start - 1
    for offset, record in enumerate(block.records):
        cpra, row = identity(record), block.start + offset
        if cpra in seen:
            return _Repeats(f"{cpra!r} is held by rows {seen[cpra]} and {row}")
        seen[cpra] = row
    return _Repeats()


def _judge_repeats(_target: Target, total: _Repeats) -> Iterator[str]:
    if total.first:
        yield (
            f"two rows of variants.tsv.gz hold one CPRA, {total.first}: a lookup by it would "
            "answer one and hide the other"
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


def _own_0_4_0_table(rule: Rule) -> Rule:
    """`rule`, judging only a 0.4.0 release that carries its own Variant Table: never a
    Hybrid's Dense Component, whose rows the shared table names (#472)."""
    return replace(rule, when=lambda target: is_0_4_0(target) and not target.shares_variant_axis)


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
        zero=_Repeats(),
        measure=_repeats,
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

_BY_NAME: Final = {rule.name: _own_0_4_0_table(rule) for rule in _RULES}


def splice(rules: tuple[Rule, ...], more: dict[str, tuple[Rule, ...]]) -> tuple[Rule, ...]:
    """`rules` with this module's folds, and `more` (other modules' rules), each placed
    straight after the rule §20.0a says it stands in the place of."""
    placed: list[Rule] = []
    for rule in rules:
        placed.append(rule)
        placed.extend(_BY_NAME[name] for name in _AFTER.get(rule.name, ()))
        placed.extend(more.get(rule.name, ()))
    return tuple(placed)
