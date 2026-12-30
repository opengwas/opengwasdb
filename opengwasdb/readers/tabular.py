"""Shared mechanics for canonical tabular summary-statistics readers.

How GWAS-SSF, FinnGen and a Column Map's translation are read: their header
indexing, cell parsing and effect rules, and the column-projected scans the
annotation stages and Pass 1 read. The rows they parse are presented by
`opengwasdb.readers.rows`, re-exported here.
"""

from __future__ import annotations

import csv
import gzip
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Protocol, cast, runtime_checkable

import numpy as np
import pandas as pd

import opengwasdb.readers.columnar as columnar
from opengwasdb.readers.effect_source import (
    EffectSourceKind,
    RowCells,
    RowStatistics,
    UnsignedZScoreError,
    resolve_effect_source,
    resolve_sample_size_column,
    row_statistics,
)
from opengwasdb.readers.interface import (
    ImputationScore,
    ImputationScoreStatus,
    ReferenceAllele,
    SourceVariant,
    parse_imputation_score,
)
from opengwasdb.readers.rows import (
    DEFAULT_CHUNK_ROWS,
    MetricsChunk,
    SourceRow,
    TabularMetricsRow,
    extract_at_sites,
    metrics_chunks_from_rows,
    stream_associations,
    stream_variants,
)
from opengwasdb.stats import MISSING_STATISTICS, Z_975, inverse_normal_denominators, parse_af
from opengwasdb.store_reader.identity import (
    VariantNormalisationError,
    normalise_allele,
    normalise_chromosome,
)
from opengwasdb.variants.normalise import (
    UndeclaredReference,
    alid_allele_arrays,
    alid_alleles,
    identity_base,
    undeclared_reference,
)
from opengwasdb.variants.rsid import normalise_rsid

if TYPE_CHECKING:
    # Only ever a signature annotation here; the value itself comes from the
    # caller's resolved effect source (issue #215).
    from opengwasdb.readers.effect_source import EffectSource

_VALID_DISTINCT_ALLELE_CODES = frozenset(
    (ref, alt) for ref in b"ACGT" for alt in b"ACGT" if ref != alt
)
_SINGLE_ALLELE_TEXT = {bytes((code,)): chr(code) for code in b"ACGTacgt"}


def parse_finite_float(value: str | None) -> float | None:
    if value is None or value.strip() in MISSING_STATISTICS:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def parse_effect(value: str | None) -> float | None:
    """An effect cell: `parse_finite_float`'s value, or an infinite one.

    `parse_finite_float` reads an infinite number as absent, which is right for
    a statistic but not for an effect: an infinite effect is reported, and
    Association Admission drops its row as `z_nonfinite` (D4), not as
    `effect_missing`. Only a cell that is not a finite number is parsed twice.
    """
    finite = parse_finite_float(value)
    if finite is not None or value is None:
        return finite
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isinf(parsed) else None


def parse_positive_float(value: str | None) -> float | None:
    parsed = parse_finite_float(value)
    return parsed if parsed is not None and parsed > 0.0 else None


__all__ = [
    "EVERY_ROW_REFERENCE",
    "NO_REFERENCE",
    "DeclaredReference",
    "MetricsProjectionColumns",
    "declared_reference",
    "SourcePath",
    "TabularSource",
    "SourceRow",
    "TabularMetricsRow",
    "VariantProjectionColumns",
    "extract_at_sites",
    "open_binary",
    # Re-exported: the readers built on this module import their column
    # parsing from here, but the allele-frequency rule itself is shared with
    # every other source path (ADR 0036), so it lives in opengwasdb.stats.
    "parse_af",
    "parse_finite_float",
    "parse_positive_float",
    "DEFAULT_CHUNK_ROWS",
    "MetricsChunk",
    "metrics_chunks_from_rows",
    "project_source_variant",
    "stream_projected_metric_chunks",
    "stream_projected_metrics",
    "stream_projected_variants",
    "stream_associations",
    "stream_variants",
    "unplaced_rsid",
]


@runtime_checkable
class TabularSource(Protocol):
    """A tabular source read through something other than its own file's bytes.

    A Column Map's translation of a provider file is one (issue #281): the
    projections below read the canonical columns it presents, exactly as they
    read a GWAS-SSF file from disk. `str()` names the source in every error.

    `reference` is what the source's rows declare of their alleles. The source
    is a translation of another format, so GWAS-SSF's own declaration does not
    stand for it.
    """

    @property
    def reference(self) -> ReferenceAllele:
        """Which allele the rows declare the genome's reference."""
        ...

    def open_binary(self) -> IO[bytes]:
        """The source's bytes, decompressed, header first."""
        ...


#: What every scan in this module reads: a file on disk, or a translated source.
SourcePath = str | Path | TabularSource


def open_binary(path: SourcePath) -> IO[bytes]:
    """One source's decompressed bytes; `.gz`/`.bgz` files are gunzipped."""
    if isinstance(path, TabularSource):
        return path.open_binary()
    if str(path).endswith((".gz", ".bgz")):
        return cast(IO[bytes], gzip.open(path, "rb"))
    return open(path, "rb")


@dataclass(frozen=True)
class DeclaredReference:
    """Which rows of a tabular source declare their `ref` the genome's reference allele.

    A tabular source's `ref` is its other allele, beside an `alt` effect
    allele. An indel is placed only on a row that declares it, since its ALID
    spells the reference first (ADR 0079); every other indel names no ALID
    and is dropped (`UndeclaredReference`). ``every_row`` is a format that
    declares it of every row: a `ref_alt_effect_is_alt` Column Map. Otherwise a
    row declares it where its ``column`` cell is one of ``codes``, for a format
    whose rows declare it one by one: a GWAS-SSF file whose main columns are
    harmonised, by its harmoniser code (`opengwasdb.readers.gwas_ssf`). A row
    too short to reach the column declares nothing.
    """

    every_row: bool = False
    column: bytes | None = None
    codes: frozenset[bytes] = frozenset()
    #: The fault an undeclared indel is recorded under, naming why it is
    #: undeclared (a GWAS-SSF layout); the generic one for every other source.
    fault: type[UndeclaredReference] = UndeclaredReference
    #: The ``column`` cells of rows its harmoniser placed nowhere: such a row names
    #: no variant, whatever its main columns say, and is dropped (#410).
    unplaced: frozenset[bytes] = frozenset()
    #: The ``column`` cells of A/T and C/G SNVs whose strand nothing in the source tells, so
    #: that which allele the row's effect is of cannot be said: always dropped (ADR 0127).
    unstranded: frozenset[bytes] = frozenset()
    #: Whether an unplaced row is yielded, flagged `unplaced`, at its raw position rather
    #: than dropped (`flagged`): only for a build that keeps it where dbSNP names the
    #: CPRA that position forms and drops it as `hm_unplaced` otherwise (#542).
    flags_unplaced: bool = False

    def flagged(self) -> DeclaredReference:
        """This declaration, its unplaced rows yielded flagged rather than dropped
        (`flags_unplaced`); itself where it names no unplaced row (#542)."""
        return replace(self, flags_unplaced=True) if self.unplaced else self

    @property
    def by_row(self) -> bool:
        """Whether rows declare it one by one, by their ``column`` cell being one of
        ``codes``; a reader says it of none or of every row otherwise
        (`interface.reader_declaration`, #517)."""
        return not self.every_row and self.column is not None and bool(self.codes)

    def said_by_row(self, row: Mapping[str, str | None]) -> bool | None:
        """`of_row`, for a format whose rows say it one by one (`by_row`); None where
        the reader says it of every row instead."""
        return self.of_row(row) if self.by_row else None

    @property
    def column_name(self) -> str | None:
        """``column`` as a header name, or ``None``."""
        return None if self.column is None else self.column.decode("utf-8")

    def of_cell(self, cell: bytes | str | None) -> bool:
        """Whether a row whose ``column`` cell is ``cell`` declares its `ref` the reference."""
        if self.every_row:
            return True
        if cell is None:
            return False
        if isinstance(cell, str):
            cell = cell.encode("utf-8")
        return cell.strip() in self.codes

    def of_row(self, row: Mapping[str, str | None]) -> bool:
        """`of_cell` of a row read as a mapping of header names to cells."""
        name = self.column_name
        return self.every_row or (name is not None and self.of_cell(row.get(name)))

    @property
    def refused(self) -> frozenset[bytes]:
        """The ``column`` cells of rows that name no variant as they stand: `unplaced`
        and `unstranded`."""
        return self.unplaced | self.unstranded

    def unplaced_cell(self, cell: bytes | str | None) -> bool:
        """Whether a row whose ``column`` cell is ``cell`` is one its harmoniser placed
        nowhere (`unplaced`)."""
        return _is_one_of(cell, self.unplaced)

    def refused_cell(self, cell: bytes | str | None) -> bool:
        """Whether a row whose ``column`` cell is ``cell`` is one of `refused`."""
        return _is_one_of(cell, self.refused)

    def unstranded_row(self, row: Mapping[str, str | None]) -> bool:
        """Whether a row read as a mapping of header names to cells is `unstranded`."""
        name = self.column_name
        return name is not None and _is_one_of(row.get(name), self.unstranded)

    def unplaced_row(self, row: Mapping[str, str | None]) -> bool:
        """`unplaced_cell` of a row read as a mapping of header names to cells."""
        name = self.column_name
        return name is not None and self.unplaced_cell(row.get(name))

    def index(self, indexes: Mapping[bytes, int]) -> int | None:
        """Where a header holds ``column``, or ``None`` when it holds none."""
        return None if self.column is None or self.every_row else indexes.get(self.column)


def _is_one_of(cell: bytes | str | None, cells: frozenset[bytes]) -> bool:
    if not cells or cell is None:
        return False
    return (cell.encode("utf-8") if isinstance(cell, str) else cell).strip() in cells


#: A source that declares no reference: none of its indels names an ALID.
NO_REFERENCE = DeclaredReference()
#: A source whose every row's `ref` is the reference.
EVERY_ROW_REFERENCE = DeclaredReference(every_row=True)


def declared_reference(reference: ReferenceAllele) -> DeclaredReference:
    """A format's one declaration for every row, as a `DeclaredReference`."""
    return EVERY_ROW_REFERENCE if reference is ReferenceAllele.REF else NO_REFERENCE


@dataclass(frozen=True)
class VariantProjectionColumns:
    """Provider column names needed by a variant-only tabular scan.

    `alias_separator` is set when an alias cell may list several identifiers --
    FinnGen's `rsids` (issue #281) -- and the first is the row's rsid.
    `reference` is which rows declare their `ref` the reference, and has no
    default: a scan that forgot it would drop every indel, or place one by a
    guessed order.
    """

    chromosome: tuple[bytes, ...]
    position: bytes
    ref: bytes
    alt: bytes
    aliases: tuple[bytes, ...] = ()
    alias_separator: str | None = None
    reference: DeclaredReference = field(kw_only=True)


@dataclass(frozen=True)
class MetricsProjectionColumns:
    """Provider column names needed by a metrics-only tabular scan (issue #207).

    Identity columns are required. `frequency` and `standard_error` are
    optional on purpose: a harmonised file that reports `odds_ratio` instead of
    `beta` still names every variant, and ancestry assignment reads only
    frequencies -- refusing the whole file over a column one of the two stages
    never reads would throw away the other stage's evidence with it.

    The effect column is deliberately *not* declared here. It is resolved from
    the header by :func:`opengwasdb.readers.effect_source.resolve_effect_source`
    (issue #213), because `beta` and `odds_ratio` are two permitted spellings
    of the same thing and the file -- not the provider declaration -- says which
    one it used.

    `effect_fallback`, `ci_lower`, `ci_upper` and `p_value` are the *recovery*
    columns (stores #176): the second effect column and the precision columns a
    row is read from when its own `beta`/`standard_error` are empty. They are
    declared and read only by the GWAS-SSF reader — FinnGen's projection must
    not change — and `None` means the caller has not declared that column, so
    the projection neither reads it nor interprets anything from its presence.
    """

    chromosome: tuple[bytes, ...]
    position: bytes
    ref: bytes
    alt: bytes
    frequency: bytes
    standard_error: bytes
    effect_fallback: bytes | None = None
    ci_lower: bytes | None = None
    ci_upper: bytes | None = None
    p_value: bytes | None = None
    #: Which rows declare their `ref` the reference (`VariantProjectionColumns`).
    reference: DeclaredReference = field(kw_only=True)


@dataclass(frozen=True)
class _ResolvedProjection:
    chromosome: int
    position: int
    ref: int
    alt: int
    first_alias: int | None
    second_alias: int | None
    last_required: int
    split_limit: int
    declaration: DeclaredReference
    reference: int | None
    alias_separator: str | None = None

    def declares(self, row: list[bytes]) -> bool:
        """Whether ``row`` declares its `ref` the reference."""
        return self.declaration.of_cell(self._reference_cell(row))

    def unplaced(self, row: list[bytes]) -> bool:
        """Whether ``row`` is one its harmoniser placed nowhere (#410)."""
        return self.declaration.unplaced_cell(self._reference_cell(row))

    def refused(self, row: list[bytes]) -> bool:
        """Whether ``row`` names no variant this read may yield, by its harmoniser code:
        a row it placed nowhere, unless flagged, or one of unknown strand."""
        cell = self._reference_cell(row)
        flagged = self.declaration.flags_unplaced and self.declaration.unplaced_cell(cell)
        return self.declaration.refused_cell(cell) and not flagged

    def _reference_cell(self, row: list[bytes]) -> bytes | None:
        index = self.reference
        return row[index] if index is not None and index < len(row) else None


def _normalise_projected_chromosome(value: bytes) -> str:
    stripped = value.strip()
    if stripped in _FAST_AUTOSOMES:
        return stripped.decode("ascii")
    return normalise_chromosome(value.decode("utf-8"))


def _validate_projected_alleles(ref_bytes: bytes, alt_bytes: bytes) -> tuple[str, str]:
    ref = ref_bytes.decode("utf-8")
    alt = alt_bytes.decode("utf-8")
    ref_code = ref_bytes[0] & 0xDF if len(ref_bytes) == 1 else 0
    alt_code = alt_bytes[0] & 0xDF if len(alt_bytes) == 1 else 0
    if ref_code in b"ACGT" and alt_code in b"ACGT" and ref_code != alt_code:
        return ref, alt
    if normalise_allele(ref) == normalise_allele(alt):
        raise VariantNormalisationError("effect and other alleles are identical")
    return ref, alt


def project_source_variant(
    chromosome_bytes: bytes,
    position_bytes: bytes,
    ref_bytes: bytes,
    alt_bytes: bytes,
    rsid: str,
    *,
    other_is_reference: bool,
) -> SourceVariant | None:
    """Validate projected identity fields without constructing an orientation.

    Numeric chromosomes and single-base alleles are the common production path.
    Less common labels and long alleles fall back to the same normalizers used
    by full association parsing, while parity tests protect the observable
    reader contract (issue #179). An indel is a variant only where the row
    declares its `ref` the reference (``other_is_reference``, ADR 0079), as
    `orient_to_canonical` rules.
    """
    try:
        chromosome = _normalise_projected_chromosome(chromosome_bytes)
        position = int(position_bytes)
        if position <= 0:
            raise VariantNormalisationError(f"invalid position {position_bytes!r}")
        ref_code = ref_bytes[0] & 0xDF if len(ref_bytes) == 1 else 0
        alt_code = alt_bytes[0] & 0xDF if len(alt_bytes) == 1 else 0
        if (ref_code, alt_code) in _VALID_DISTINCT_ALLELE_CODES:
            ref = _SINGLE_ALLELE_TEXT[ref_bytes]
            alt = _SINGLE_ALLELE_TEXT[alt_bytes]
        else:
            ref, alt = _validate_projected_alleles(ref_bytes, alt_bytes)
            if undeclared_reference(alt, ref, other_is_reference=other_is_reference):
                return None
    except (UnicodeDecodeError, ValueError, VariantNormalisationError):
        return None

    # Frozen dataclass initialization performs five guarded assignments; at
    # 21M rows that costs seconds. Validation is complete, so one dictionary
    # update preserves the exact public value without five guarded writes.
    variant = object.__new__(SourceVariant)
    object.__setattr__(
        variant,
        "__dict__",
        {
            "chromosome": chromosome,
            "position": position,
            "ref": ref,
            "alt": alt,
            "rsid": rsid,
            # The row's own declaration, which a 0.4.0 build settles its site under (#517).
            "declared": other_is_reference,
        },
    )
    return variant


def _first_named_index(indexes: dict[bytes, int], names: tuple[bytes, ...]) -> int | None:
    for name in names:
        if name in indexes:
            return indexes[name]
    return None


def _alias_pair(
    indexes: dict[bytes, int], names: tuple[bytes, ...]
) -> tuple[int | None, int | None]:
    aliases = [indexes.get(name) for name in names[:2]]
    aliases += [None] * (2 - len(aliases))
    return aliases[0], aliases[1]


def _header_identity(
    header: list[bytes],
    columns: VariantProjectionColumns | MetricsProjectionColumns,
) -> tuple[dict[bytes, int], tuple[int, int, int, int]] | None:
    """A header's column index and its four required identity column indexes.

    ``None`` when the header does not name all four, which is the one thing both
    projections cannot proceed without; everything else each reads is its own
    business. Sharing this is what keeps "which columns a scan needs" stated
    once rather than once per projection.
    """
    indexes = {name: index for index, name in enumerate(header)}
    chromosome = _first_named_index(indexes, columns.chromosome)
    position = indexes.get(columns.position)
    ref = indexes.get(columns.ref)
    alt = indexes.get(columns.alt)
    if chromosome is None or position is None or ref is None or alt is None:
        return None
    return indexes, (chromosome, position, ref, alt)


def _resolve_projection(
    header: list[bytes], columns: VariantProjectionColumns
) -> _ResolvedProjection | None:
    found = _header_identity(header, columns)
    if found is None:
        return None
    indexes, (chromosome, position, ref, alt) = found
    aliases = _alias_pair(indexes, columns.aliases)
    reference = columns.reference.index(indexes)
    selected = (chromosome, position, ref, alt) + tuple(
        index for index in (*aliases, reference) if index is not None
    )
    last_selected = max(selected)
    return _ResolvedProjection(
        chromosome=chromosome,
        position=position,
        ref=ref,
        alt=alt,
        first_alias=aliases[0],
        second_alias=aliases[1],
        last_required=max(chromosome, position, ref, alt),
        split_limit=last_selected + (last_selected < len(header) - 1),
        declaration=columns.reference,
        reference=reference,
        alias_separator=columns.alias_separator,
    )


def _alias_cell(row: list[bytes], index: int | None, separator: str | None) -> str:
    """One alias cell's identifier: the first of a list when the cell lists several."""
    if index is None or index >= len(row):
        return ""
    value = row[index].decode("utf-8")
    if separator is not None:
        value = value.split(separator, 1)[0]
    return value.strip()


def _fallback_rsid(
    row: list[bytes],
    first_alias: int | None,
    second_alias: int | None,
    separator: str | None = None,
) -> str:
    """The first alias cell that names an rs identifier, normalised (issue #306)."""
    for index in (first_alias, second_alias):
        candidate = normalise_rsid(_alias_cell(row, index, separator))
        if candidate:
            return candidate
    return ""


def unplaced_rsid(cells: Iterable[str]) -> str:
    """The rsid a row its harmoniser placed nowhere carries (#542): the first of its alias
    ``cells`` that is not missing, normalised where it names an rs identifier
    (`normalise_rsid`) and otherwise as written, or "" where every one is missing.

    An ordinary row's cell that names no rs identifier names nothing (`_fallback_rsid`).
    Such a row's cell is what it is judged on, so one that is there but cannot be read
    (``RS16``, a bare ``16``) is kept, for Variant Routing to drop the row as
    `hm_unplaced`, rather than read as absent."""
    for cell in cells:
        value = cell.strip()
        if value not in MISSING_STATISTICS:
            return normalise_rsid(value) or value
    return ""


def _header_cells(header_line: bytes) -> list[bytes]:
    """A header line's column names, unquoting a quoted header (issue #179)."""
    header = header_line.rstrip(b"\r\n").split(b"\t")
    if b'"' in header_line:
        fields = next(csv.reader([header_line.decode("utf-8")], delimiter="\t"))
        header = [field.encode("utf-8") for field in fields]
    return header


def _missing_columns(path: SourcePath, expected: tuple[bytes, ...]) -> ValueError:
    """The loud failure for a file that does not name the columns a scan needs."""
    names = ", ".join(name.decode("ascii") for name in expected)
    return ValueError(f"{path}: missing required variant columns; expected {names}")


def _required_projection(
    path: SourcePath,
    header_line: bytes,
    columns: VariantProjectionColumns,
) -> _ResolvedProjection:
    projection = _resolve_projection(_header_cells(header_line), columns)
    if projection is not None:
        return projection
    raise _missing_columns(
        path,
        (b"/".join(columns.chromosome), columns.position, columns.ref, columns.alt),
    )


def _projected_variant(
    row: list[bytes],
    projection: _ResolvedProjection,
) -> tuple[SourceVariant, ...]:
    if projection.refused(row):
        return ()
    unplaced = projection.unplaced(row)
    try:
        if unplaced:
            rsid = unplaced_rsid(
                _alias_cell(row, index, projection.alias_separator)
                for index in (projection.first_alias, projection.second_alias)
            )
        else:
            rsid = _fallback_rsid(
                row, projection.first_alias, projection.second_alias,
                projection.alias_separator,
            )
    except UnicodeDecodeError:
        return ()
    variant = project_source_variant(
        row[projection.chromosome],
        row[projection.position],
        row[projection.ref],
        row[projection.alt],
        rsid,
        other_is_reference=projection.declares(row),
    )
    if variant is None:
        return ()
    if unplaced:
        object.__setattr__(variant, "unplaced", True)
    return (variant,)


def stream_projected_variants(
    path: SourcePath,
    columns: VariantProjectionColumns,
) -> Iterator[SourceVariant]:
    """Stream header-indexed identity fields without parsing statistics."""
    with open_binary(path) as fh:
        projection = _required_projection(path, fh.readline(), columns)
        last_required = projection.last_required
        split_limit = projection.split_limit
        for line in fh:
            row = line.split(b"\t", split_limit)
            if b'"' in line:
                fields = next(csv.reader([line.decode("utf-8")], delimiter="\t"))
                row = [field.encode("utf-8") for field in fields]
            row[-1] = row[-1].rstrip(b"\r\n")
            if len(row) <= last_required:
                continue
            yield from _projected_variant(row, projection)


# The common unprefixed spellings can skip decoding while returning exactly
# the same explicit canonical labels as `normalise_chromosome` (ADR 0052).
_FAST_AUTOSOMES = frozenset(str(number).encode() for number in range(1, 23))
_FAST_CHROMOSOME_SPELLINGS = (
    *(str(number) for number in range(1, 27)),
    "X",
    "x",
    "Y",
    "y",
    "M",
    "m",
    "MT",
    "mt",
)
_FAST_CHROMOSOMES: dict[bytes, str] = {
    spelling.encode(): normalise_chromosome(spelling)
    for spelling in _FAST_CHROMOSOME_SPELLINGS
}


@dataclass(frozen=True)
class _ResolvedMetricsProjection:
    chromosome: int
    position: int
    ref: int
    alt: int
    frequency: int | None
    effect: int | None
    effect_source: EffectSource | None
    effect_fallback: int | None
    ci_lower: int | None
    ci_upper: int | None
    p_value: int | None
    standard_error: int | None
    sample_size: int | None
    imputation_score: int | None
    last_identity: int
    split_limit: int
    #: Which rows declare their `ref` the reference, and where its cell is.
    declaration: DeclaredReference
    reference: int | None

    @property
    def effect_kind(self) -> EffectSourceKind | None:
        """The resolved effect kind, for call sites that need only that."""
        return None if self.effect_source is None else self.effect_source.kind


def _metrics_projection_indexes(
    header: list[bytes], columns: MetricsProjectionColumns, score_column: str | None = None
) -> _ResolvedMetricsProjection | None:
    found = _header_identity(header, columns)
    if found is None:
        return None
    indexes, (chromosome, position, ref, alt) = found
    effect_source = resolve_effect_source(header)
    optional = _optional_metric_indexes(indexes, header, columns, effect_source, score_column)
    last_identity = max(chromosome, position, ref, alt)
    last_selected = max(
        [last_identity, *(index for index in optional.values() if index is not None)]
    )
    return _ResolvedMetricsProjection(
        chromosome=chromosome,
        position=position,
        ref=ref,
        alt=alt,
        effect_source=effect_source,
        last_identity=last_identity,
        split_limit=last_selected + (last_selected < len(header) - 1),
        frequency=optional["frequency"],
        effect=optional["effect"],
        effect_fallback=optional["effect_fallback"],
        ci_lower=optional["ci_lower"],
        ci_upper=optional["ci_upper"],
        p_value=optional["p_value"],
        standard_error=optional["standard_error"],
        sample_size=optional["sample_size"],
        imputation_score=optional["imputation_score"],
        declaration=columns.reference,
        reference=optional["reference"],
    )


def _optional_metric_indexes(
    indexes: dict[bytes, int],
    header: list[bytes],
    columns: MetricsProjectionColumns,
    effect_source: EffectSource | None,
    score_column: str | None,
) -> dict[str, int | None]:
    """Every column this projection reads that its identity does not name.

    `None` is how an absent column reaches the row-wise projection, so this is
    where "the file does not carry it", "the caller did not declare it" and
    "nothing needs it" become the same fact -- and it is why each of those
    answers is written down once, here, rather than inline per column.
    """
    return {
        "frequency": indexes.get(columns.frequency),
        "effect": _primary_effect_index(indexes, effect_source),
        "effect_fallback": _fallback_effect_index(indexes, columns, effect_source),
        "ci_lower": _optional_index(indexes, columns.ci_lower),
        "ci_upper": _optional_index(indexes, columns.ci_upper),
        "p_value": _optional_index(indexes, columns.p_value),
        "standard_error": indexes.get(columns.standard_error),
        "sample_size": _sample_size_index(indexes, header, effect_source),
        "imputation_score": resolve_imputation_score_column(header, score_column),
        "reference": columns.reference.index(indexes),
    }


def _primary_effect_index(
    indexes: dict[bytes, int], effect_source: EffectSource | None
) -> int | None:
    """The resolved effect column's index, looked up by its verbatim spelling."""
    if effect_source is None:
        return None
    return indexes.get(effect_source.column_name.encode("utf-8"))


def _fallback_effect_index(
    indexes: dict[bytes, int], columns: MetricsProjectionColumns, effect_source: EffectSource | None
) -> int | None:
    """The second effect column, when the caller declared it and the file names one.

    The recovery columns are read only when the caller declared them: which
    spelling the file uses for its second effect column is
    `resolve_effect_source`'s answer, and a projection that declared none must
    behave exactly as it did before stores #176.
    """
    if columns.effect_fallback is None or effect_source is None:
        return None
    if effect_source.fallback_column_name is None:
        return None
    return indexes.get(effect_source.fallback_column_name.encode("utf-8"))


def _sample_size_index(
    indexes: dict[bytes, int], header: list[bytes], effect_source: EffectSource | None
) -> int | None:
    """The per-row sample size, read only when a z-score derivation needs it.

    A beta or odds-ratio file never pays for the lookup or its ambiguity rule.
    """
    if effect_source is None or effect_source.kind is not EffectSourceKind.Z_SCORE:
        return None
    sample_size_name = resolve_sample_size_column(header)
    if sample_size_name is None:
        return None
    return indexes.get(sample_size_name.encode("utf-8"))


def _optional_index(indexes: dict[bytes, int], name: bytes | None) -> int | None:
    """The index of a declared optional column, or `None` when undeclared/absent."""
    return None if name is None else indexes.get(name)


def resolve_imputation_score_column(header: list[bytes], column_name: str | None) -> int | None:
    """Resolve an explicitly declared name, refusing stripped-name collisions."""
    if column_name is None:
        return None
    exact = column_name.encode("utf-8")
    matches = [i for i, name in enumerate(header) if name.strip() == exact]
    if len(matches) != 1 or header[matches[0]] != exact:
        raise ValueError(
            f"imputation score column {column_name!r} must occur exactly once "
            "with its declared spelling (no padded duplicates)"
        )
    return matches[0]


def _required_metrics_projection(
    path: SourcePath,
    header_line: bytes,
    columns: MetricsProjectionColumns,
    score_column: str | None = None,
) -> _ResolvedMetricsProjection:
    projection = _metrics_projection_indexes(_header_cells(header_line), columns, score_column)
    if projection is None:
        raise _missing_columns(
            path,
            (b"/".join(columns.chromosome), columns.position, columns.ref, columns.alt),
        )
    return projection


def _metrics_cell(row: list[bytes], index: int | None) -> bytes:
    """One cell, or ``b""`` when its column is absent or the row stops short.

    A short row is how a truncated file presents itself. Reading the unsplit
    remainder `split` leaves in the final slot instead would turn a missing cell
    into a plausible one.
    """
    if index is None or index >= len(row):
        return b""
    return row[index]


def _metrics_float(
    cell: bytes, parse: Callable[[str | None], float | None]
) -> float | None:
    """A cell parsed by the shared per-format rule, absent cells included."""
    return parse(cell.decode("utf-8") if cell else None)


def _metrics_allele(cell: bytes) -> str:
    """One normalised allele, via the single-base fast path where it applies.

    `normalise_allele` remains the rule: the fast path (`identity_base`) covers
    exactly the cells it would return unchanged (one base, either case,
    stripped), and everything else -- indels, empty cells, non-ACGT -- is
    handed to it.
    """
    fast = identity_base(cell)
    if fast is not None:
        return fast
    return normalise_allele(cell.decode("utf-8"))


def _metrics_chromosome(cell: bytes) -> str:
    """One normalised chromosome label, fast path first."""
    fast = _FAST_CHROMOSOMES.get(cell.strip())
    return fast if fast is not None else normalise_chromosome(cell.decode("utf-8"))


def _metrics_identity(
    row: list[bytes], projection: _ResolvedMetricsProjection
) -> tuple[str, int, str, str, str, bool] | None:
    """``(chromosome, position, ref, alt, alid, flipped)``, or ``None``.

    ``None`` is the row naming no canonical variant at all -- an unusable
    position or allele pair -- which is the same row `_iter_rows` drops. A cell
    that is not decodable is *not* such a row: it raises, as the full-row parser
    raises, rather than quietly shrinking the file's evidence.
    """
    if projection.declaration.refused_cell(_metrics_cell(row, projection.reference)):
        return None
    ref_cell = row[projection.ref]
    alt_cell = row[projection.alt]
    try:
        position = int(row[projection.position])
        if position <= 0:
            return None
        chromosome = _metrics_chromosome(row[projection.chromosome])
        effect = _metrics_allele(alt_cell)
        other = _metrics_allele(ref_cell)
    except (ValueError, VariantNormalisationError):
        return None
    if effect == other:
        return None
    declared = projection.declaration.of_cell(_metrics_cell(row, projection.reference))
    if undeclared_reference(effect, other, other_is_reference=declared):
        return None
    a1, a2 = alid_alleles(other, effect)
    alid = f"{chromosome}:{position}:{a1}:{a2}"
    ref = ref_cell.decode("utf-8")
    alt = alt_cell.decode("utf-8")
    return chromosome, position, ref, alt, alid, effect != a1


def _project_metrics_row(
    row: list[bytes], projection: _ResolvedMetricsProjection
) -> TabularMetricsRow | None:
    identity = _metrics_identity(row, projection)
    if identity is None:
        return None
    chromosome, position, ref, alt, alid, flipped = identity
    effect = _projected_effect(row, projection)
    return TabularMetricsRow(
        chromosome=chromosome,
        position=position,
        ref=ref,
        alt=alt,
        alid=alid,
        flipped=flipped,
        af_alt=_metrics_float(_metrics_cell(row, projection.frequency), parse_af),
        beta=effect.beta,
        se=effect.se,
        imputation_score=(
            parse_imputation_score(
                _metrics_cell(row, projection.imputation_score).decode("utf-8"),
                declared=True,
            )
            if projection.imputation_score is not None
            else ImputationScore()
        ),
        effect_from_odds_ratio_fallback=effect.effect_from_odds_ratio_fallback,
        se_from_ci=effect.se_from_ci,
        se_from_p_value=effect.se_from_p_value,
        p_value=_metrics_float(_metrics_cell(row, projection.p_value), parse_finite_float),
    )


def _projected_effect(
    row: list[bytes], projection: _ResolvedMetricsProjection
) -> RowStatistics:
    """One row's ``(beta, se)`` and its provenance, from the row's own columns.

    The cells are read through the shared parsers and handed to the one
    row-wise rule (`effect_source.row_statistics`), so this projection and the
    full-row parser cannot answer differently about the same row (stores #176).
    A z-score source is untouched: the rule derives both statistics from the
    row's own EAF and sample size (issue #215).
    """
    return row_statistics(
        projection.effect_source,
        RowCells(
            effect=_metrics_float(_metrics_cell(row, projection.effect), parse_finite_float),
            odds_ratio=_metrics_float(
                _metrics_cell(row, projection.effect_fallback), parse_finite_float
            ),
            standard_error=_metrics_float(
                _metrics_cell(row, projection.standard_error), parse_finite_float
            ),
            ci_lower=_metrics_float(
                _metrics_cell(row, projection.ci_lower), parse_finite_float
            ),
            ci_upper=_metrics_float(
                _metrics_cell(row, projection.ci_upper), parse_finite_float
            ),
            p_value=_metrics_float(_metrics_cell(row, projection.p_value), parse_finite_float),
            frequency=_metrics_float(_metrics_cell(row, projection.frequency), parse_af),
            sample_size=_metrics_float(
                _metrics_cell(row, projection.sample_size), parse_finite_float
            ),
        ),
    )


def _metrics_fields(line: bytes, split_limit: int) -> list[bytes]:
    """One line's cells, without splitting a tail nothing reads.

    `split` leaves the unsplit remainder in the final slot, so every cell before
    `split_limit` is clean. A line carrying a quote is re-split through the csv
    parser, the only thing that unquotes a cell -- the same fallback the variant
    projection uses (issue #179).
    """
    row = line.split(b"\t", split_limit)
    if b'"' in line:
        row = [
            cell.encode("utf-8")
            for cell in next(csv.reader([line.decode("utf-8")], delimiter="\t"))
        ]
    row[-1] = row[-1].rstrip(b"\r\n")
    return row


def require_signed_z_score(path: SourcePath, column_name: str) -> None:
    """Refuse a z-score column that carries no negative value.

    A signed z has both directions; a `|z|` or chi-square statistic has the same
    magnitude with no sign, and reading it as signed would give every derived
    effect the wrong direction (issue #215). The column is read until a negative
    value proves it signed -- before any row is yielded, because a prefix cannot
    prove a column is signed and a partially consumed stream must not look
    plausible. A column with no negative value is read to the end and refused.

    A column with no usable value at all is not *unsigned* -- it is unusable,
    and every row drops for that reason. Only a column that has values and none
    of them negative is refused.

    This is the file-reading half of the guard; the scale policy that decides
    *whether* a z-score source is admissible at all lives with the reader
    (`GwasSsfReader`), which is where `stored_effect_scale` is known.
    """
    with ExitStack() as stack:
        frames = pd.read_csv(
            _pandas_input(path, stack),
            sep="\t",
            usecols=[column_name],
            # The same missing-value vocabulary and float rule the projections
            # use, so a value this guard sees is a value they would see. Without
            # "round_trip" a pandas before 3.1 reads `-0.0000000000000000001` as
            # `-0.0`, which is not negative, and refuses a signed column (#579).
            keep_default_na=False,
            na_values={column_name: _MISSING_TOKENS},
            chunksize=DEFAULT_CHUNK_ROWS,
            engine="c",
            float_precision="round_trip",
        )
        signs = _column_signs(stack.enter_context(frames), column_name)
    if signs == "unsigned":
        raise UnsignedZScoreError(
            f"{path}: z-score column {column_name!r} carries no negative value; "
            "an unsigned statistic is not a signed z"
        )


def _column_signs(frames: Iterable[pd.DataFrame], column_name: str) -> str:
    """`"signed"` at the first negative value, else `"unsigned"` or `"empty"`.

    `"empty"` is a column with no finite value at all, which is unusable rather
    than unsigned.
    """
    seen = False
    for frame in frames:
        column = frame[column_name]
        values = (
            column.to_numpy(dtype="float64", copy=False)
            if column.dtype.kind == "f"
            else _floats_from_text(column)
        )
        finite = np.isfinite(values)
        if not finite.any():
            continue
        seen = True
        if bool((values[finite] < 0.0).any()):
            return "signed"
    return "unsigned" if seen else "empty"


def _pandas_input(path: SourcePath, stack: ExitStack) -> str | Path | IO[bytes]:
    """What `pd.read_csv` reads: the file itself, or a translated source's stream.

    A file is handed to pandas by name, exactly as before issue #281; a
    translated source is opened here and closed with `stack`.
    """
    if isinstance(path, TabularSource):
        return stack.enter_context(path.open_binary())
    return path


def stream_projected_metrics(
    path: SourcePath, columns: MetricsProjectionColumns, *, score_column: str | None = None
) -> Iterator[TabularMetricsRow]:
    """Stream every row's variant identity and statistics, column-projected.

    The hot path for issue #207's one-pass resolver: a genome-wide file is read
    once per Analysis and only its identity and statistics columns are ever
    wanted, so they are indexed in the header and read by position rather than
    materialising a dict per row. Rows naming no usable variant are dropped, as
    the full-row parser drops them; everything else is yielded in file order.
    """
    with open_binary(path) as fh:
        projection = _required_metrics_projection(path, fh.readline(), columns, score_column)
        for line in fh:
            row = _metrics_fields(line, projection.split_limit)
            if len(row) <= projection.last_identity:
                continue
            projected = _project_metrics_row(row, projection)
            if projected is not None:
                yield projected


#: The largest position an ``int64`` column can carry. A source naming a larger
#: one is refused rather than wrapped: the row-wise projection has no such
#: bound, so this is the one coordinate the two paths disagree about, and it is
#: eleven orders of magnitude beyond the longest human chromosome.
_MAX_POSITION = 2**63 - 1

#: Single-base codes for the strand-ambiguity test, keyed by the *verbatim*
#: upper-cased cell, because that is what `is_palindromic` is given row-wise.
_PALINDROME_CODES = {"A": 1, "T": 2, "C": 3, "G": 4}
_PALINDROME_PAIRS = ((1, 2), (2, 1), (3, 4), (4, 3))

_STATISTIC_FIELDS = (
    "frequency",
    "effect",
    "effect_fallback",
    "ci_lower",
    "ci_upper",
    "p_value",
    "standard_error",
    "sample_size",
)
_PROJECTED_FIELDS = (
    "chromosome", "position", "ref", "alt", *_STATISTIC_FIELDS, "imputation_score", "reference",
)
_MISSING_TOKENS = sorted(MISSING_STATISTICS)

def _projected_column_names(
    header: list[bytes], projection: _ResolvedMetricsProjection
) -> dict[str, str]:
    """Each projected field's own header name; fields the file lacks are absent.

    `read_csv` selects columns by name, so a header that repeats a projected
    name would let pandas mangle one of them and hand back one column's values
    under another column's name -- a wrong answer with nothing to see. It raises
    here instead.
    """
    names: dict[str, str] = {}
    for field_name in _PROJECTED_FIELDS:
        index: int | None = getattr(projection, field_name)
        if index is None:
            continue
        cell = header[index]
        if header.count(cell) != 1:
            raise ValueError(
                f"projected column {cell.decode('utf-8', 'replace')!r} appears "
                f"{header.count(cell)} times in the header; it must be unique"
            )
        names[field_name] = cell.decode("utf-8")
    return names


def _category_arrays(
    column: pd.Series, normalise: Callable[[str], str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row normalised label, single-base code, and validity.

    Normalisation runs once per *category* rather than once per row, which is the
    whole reason the identity columns are read as categoricals: a genome-wide
    source has millions of rows and a few tens of thousands of distinct allele
    strings. The rule applied is the shared `normalise_*` function itself, not a
    re-spelling of it, so the two projections cannot drift apart.
    """
    categories = columnar.spellings(column)
    normalised = np.empty(len(categories), dtype=object)
    base = np.zeros(len(categories), dtype=np.int8)
    valid = np.zeros(len(categories), dtype=bool)
    for index, text in enumerate(categories.tolist()):
        base[index] = _PALINDROME_CODES.get(text.upper(), 0)
        try:
            normalised[index] = normalise(text)
        except VariantNormalisationError:
            normalised[index] = ""
            continue
        valid[index] = True
    codes = column.cat.codes.to_numpy()
    if codes.min(initial=0) < 0:
        # `keep_default_na=False` is what makes this unreachable: a cell the
        # source omits arrives as the empty category, which `normalise_*`
        # rejects on its own. Indexing with -1 would instead silently pick the
        # last category, which is a wrong allele wearing a right one's name.
        raise ValueError(
            f"{column.name!r} has a missing category despite keep_default_na=False"
        )
    return normalised[codes], base[codes], valid[codes]


def _positions_from_text(column: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """`int()` per cell, for a column that is not wholly integer literals."""
    position = np.zeros(len(column), dtype="int64")
    valid = np.zeros(len(column), dtype=bool)
    for index, cell in enumerate(column.to_numpy(dtype=object)):
        try:
            value = int(cell)
        except (TypeError, ValueError):
            continue
        if 0 < value <= _MAX_POSITION:
            position[index] = value
            valid[index] = True
    return position, valid


def _position_arrays(column: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Per-row position and validity, under `int()`'s own grammar.

    `to_numeric` reports an integer dtype exactly when every cell is a plain
    integer literal, which is what a `base_pair_location` column ordinarily is
    and is all the checking that case needs. Anything else -- one `1e5`, one
    `100.5`, one empty cell -- falls back to `int()` per cell, because a float
    parser accepts positions the row-wise projection drops and would put a
    variant at a coordinate no row of the source names.
    """
    converted = pd.to_numeric(column, errors="coerce")
    if converted.dtype.kind not in "iu":
        return _positions_from_text(column)
    position = converted.to_numpy(dtype="int64")
    return position, (position > 0) & (position <= _MAX_POSITION)


def _floats_from_text(column: pd.Series) -> np.ndarray:
    """`float()` per cell -- the row-wise rule -- for a column pandas left as text.

    Reached only when a statistic column carries a token that is neither a
    number nor one of `MISSING_STATISTICS`, which is a malformed source rather than an
    ordinary one. `to_numeric` would be the vectorised answer and is not used:
    it is a digit less accurate than `float()` on a long decimal, and a
    statistic that differs from the row-wise projection in its last place is
    exactly the difference nothing downstream would report.
    """
    values = np.full(len(column), np.nan)
    for index, cell in enumerate(column.to_numpy(dtype=object)):
        try:
            values[index] = float(cell)
        except (TypeError, ValueError):
            continue
    return values


def _statistic_array(
    frame: pd.DataFrame, name: str | None, usable: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """One statistic column as float64, every unusable value `NaN`.

    A column the file does not carry is all-`NaN` rather than missing, which is
    what the row-wise projection reports for it too: `_metrics_cell` hands an
    absent column the same empty cell it hands a short row.
    """
    if name is None:
        return np.full(len(frame), np.nan)
    column = frame[name]
    values = (
        column.to_numpy(dtype="float64", copy=False)
        if column.dtype.kind == "f"
        else _floats_from_text(column)
    )
    return np.where(usable(values), values, np.nan)


def _palindromic(effect: np.ndarray, other: np.ndarray) -> np.ndarray:
    """`is_palindromic`, over two arrays of single-base codes."""
    ambiguous = np.zeros(effect.shape, dtype=bool)
    for first, second in _PALINDROME_PAIRS:
        ambiguous |= (effect == first) & (other == second)
    return ambiguous


@dataclass(frozen=True)
class _EffectArrays:
    """One block's effect and precision arrays, and each row's provenance.

    The array counterpart of `opengwasdb.readers.effect_source.RowStatistics`:
    `beta`/`se` are the values the row-wise projection reports for the same
    rows, and the three flags say which columns supplied them (stores #176).
    """

    beta: np.ndarray
    se: np.ndarray
    effect_from_odds_ratio_fallback: np.ndarray
    se_from_ci: np.ndarray
    se_from_p_value: np.ndarray


def _effect_usable(effect_kind: EffectSourceKind | None) -> Callable[[np.ndarray], np.ndarray]:
    """The row-wise usability rule for the resolved effect kind, as an array rule.

    `effect_source._row_effect` requires an `odds_ratio` to be positive and
    finite before taking its log and a `beta` only to be finite, so the blocked
    path applies the same bounds here; a value that fails them is as absent here
    as it is there.
    """
    if effect_kind is EffectSourceKind.ODDS_RATIO:
        return lambda values: np.isfinite(values) & (values > 0.0)
    return np.isfinite


def _z_score_arrays(
    frame: pd.DataFrame, names: dict[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    """``(beta, se)`` derived from a signed z, EAF and per-row N (issue #215).

    The usability rules mirror `derive_z_score_effect`: a finite z, an EAF in
    `(0, 1)` and a positive N. Every unusable input is already `NaN`, so the
    expression is `NaN` for that row and `beta`/`se` stay absent -- never a
    substituted frequency or a study-level N.
    """
    z = _statistic_array(frame, names.get("effect"), np.isfinite)
    af = _statistic_array(
        frame, names.get("frequency"), lambda v: np.isfinite(v) & (v > 0.0) & (v < 1.0)
    )
    n = _statistic_array(frame, names.get("sample_size"), lambda v: np.isfinite(v) & (v > 0.0))
    # A `NaN` anywhere propagates through the whole expression; `errstate` only
    # keeps numpy from warning about it, it does not change the answer.
    with np.errstate(invalid="ignore", divide="ignore"):
        se = 1.0 / np.sqrt(2.0 * af * (1.0 - af) * (n + z * z))
        beta = z * se
    usable = np.isfinite(se)
    return np.where(usable, beta, np.nan), np.where(usable, se, np.nan)


def _projected_effect_arrays(
    frame: pd.DataFrame, names: dict[str, str], effect_source: EffectSource | None
) -> _EffectArrays:
    """One block's ``(beta, se)`` arrays, from the resolved effect source.

    The array counterpart of `opengwasdb.readers.effect_source.row_statistics`:
    the same rules, applied a column at a time. The blocked path is what the
    resolver counts build-eligible rows from, so a difference here and there is
    a difference between what a build retains and what its record reports; the
    parity tests assert the two answer identically, row for row.
    """
    kind = None if effect_source is None else effect_source.kind
    size = len(frame)
    if kind is EffectSourceKind.Z_SCORE:
        beta, se = _z_score_arrays(frame, names)
        absent = np.zeros(size, dtype=bool)
        return _EffectArrays(beta, se, absent, absent, absent)
    beta = _statistic_array(frame, names.get("effect"), _effect_usable(kind))
    odds_ratio = np.full(size, np.nan)
    if kind is EffectSourceKind.ODDS_RATIO:
        # Every value that survived `_effect_usable` is positive, so the only
        # `NaN`s entering `log` are already-absent ones, which stay absent.
        odds_ratio = beta
        beta = np.log(beta)
    effect_fallback = np.zeros(size, dtype=bool)
    if kind is EffectSourceKind.BETA and "effect_fallback" in names:
        # The second effect column, read only where the row's own beta is not:
        # the file's `odds_ratio` beside a `beta` that is empty on every row.
        fallback = _statistic_array(
            frame, names["effect_fallback"], lambda v: np.isfinite(v) & (v > 0.0)
        )
        effect_fallback = ~np.isfinite(beta) & np.isfinite(fallback)
        odds_ratio = np.where(effect_fallback, fallback, np.nan)
        beta = np.where(effect_fallback, np.log(fallback), beta)
    reported = _statistic_array(
        frame, names.get("standard_error"), lambda v: np.isfinite(v) & (v > 0.0)
    )
    se_ci, usable_ci = _confidence_interval_arrays(frame, names, beta, odds_ratio)
    se_p, usable_p = _p_value_arrays(frame, names, beta)
    reported_usable = np.isfinite(reported)
    se_from_ci = ~reported_usable & usable_ci
    se_from_p_value = ~reported_usable & ~usable_ci & usable_p
    se = np.where(
        reported_usable,
        reported,
        np.where(se_from_ci, se_ci, np.where(se_from_p_value, se_p, np.nan)),
    )
    return _EffectArrays(beta, se, effect_fallback, se_from_ci, se_from_p_value)


def _confidence_interval_arrays(
    frame: pd.DataFrame, names: dict[str, str], beta: np.ndarray, odds_ratio: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(se, usable)`` derived from the row's 95% interval, on the row's own scale.

    `_se_from_confidence_interval`'s array form. The scale is chosen per row, by
    whether that row's effect came from an `odds_ratio` at all, so a file that
    spells its effect two ways and uses both is read correctly in both.
    """
    lower = _statistic_array(frame, names.get("ci_lower"), np.isfinite)
    upper = _statistic_array(frame, names.get("ci_upper"), np.isfinite)
    ordered = np.isfinite(lower) & np.isfinite(upper) & (lower < upper)
    on_log_scale = (
        ordered
        & np.isfinite(odds_ratio)
        & (lower > 0.0)
        & (odds_ratio >= lower)
        & (odds_ratio <= upper)
    )
    on_linear_scale = (
        ordered
        & ~np.isfinite(odds_ratio)
        & np.isfinite(beta)
        & (beta >= lower)
        & (beta <= upper)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        # Only the selected branch's value is kept; the other is evaluated for
        # every row, which `errstate` stops from warning about the rows whose
        # bounds are not on that scale at all.
        log_se = (np.log(upper) - np.log(lower)) / (2.0 * Z_975)
        linear_se = (upper - lower) / (2.0 * Z_975)
        se = np.where(on_log_scale, log_se, np.where(on_linear_scale, linear_se, np.nan))
    return se, np.isfinite(se) & (se > 0.0)


def _p_value_arrays(
    frame: pd.DataFrame, names: dict[str, str], beta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(se, usable)`` derived from the row's two-sided p-value.

    `_se_from_p_value`'s array form: ``|beta| / -Φ⁻¹(p / 2)``, with `p = 1`,
    `p = 0`, `p > 1` and an effect of exactly zero all unusable. `neg_log_10_p`
    is deliberately never read (stores #176).
    """
    p_value = _statistic_array(frame, names.get("p_value"), np.isfinite)
    usable = (
        np.isfinite(p_value)
        & (p_value > 0.0)
        & (p_value < 1.0)
        & np.isfinite(beta)
        & (beta != 0.0)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        # 0.5 is a placeholder for rows the rule already refuses; its quantile
        # is finite, so nothing but the mask decides whether a value is kept.
        denominator = inverse_normal_denominators(np.where(usable, p_value, 0.5))
        se = np.abs(beta) / denominator
    return se, usable & np.isfinite(se) & (se > 0.0)


def _score_arrays(frame: pd.DataFrame, name: str | None) -> tuple[np.ndarray, np.ndarray]:
    if name is None:
        return (
            np.full(len(frame), np.nan),
            np.full(len(frame), ImputationScoreStatus.UNDECLARED, dtype=object),
        )
    scores = [
        parse_imputation_score(str(cell), declared=True)
        for cell in frame[name].to_numpy(dtype=object)
    ]
    return (
        np.array([_or_nan(score.value) for score in scores], dtype="float64"),
        np.array([score.status for score in scores], dtype=object),
    )


def _projected_chunk(
    frame: pd.DataFrame,
    names: dict[str, str],
    effect_source: EffectSource | None,
    declaration: DeclaredReference,
) -> MetricsChunk:
    """One block's projection, reduced to the rows naming a canonical variant."""
    chromosome, _, chromosome_ok = _category_arrays(
        frame[names["chromosome"]], normalise_chromosome
    )
    alt, alt_base, alt_ok = _category_arrays(frame[names["alt"]], normalise_allele)
    other, other_base, other_ok = _category_arrays(frame[names["ref"]], normalise_allele)
    position, position_ok = _position_arrays(frame[names["position"]])

    # An indel is spelt reference first, and named only where its row declares
    # its `ref` the reference (`alid_allele_arrays`, ADR 0079).
    first, second, indel = alid_allele_arrays(other, alt)
    declared = _declared_rows(frame, names, declaration)
    keep = (
        chromosome_ok & position_ok & alt_ok & other_ok & (alt != other) & (~indel | declared)
        & ~_refused_rows(frame, names, declaration)
    )
    text = np.where(position_ok, position, 0).astype(str).astype(object)
    effect = _projected_effect_arrays(frame, names, effect_source)
    scores, statuses = _score_arrays(frame, names.get("imputation_score"))
    return MetricsChunk(
        alid=(chromosome + ":" + text + ":" + first + ":" + second)[keep],
        flipped=(alt != first)[keep],
        palindromic=_palindromic(alt_base, other_base)[keep],
        af_alt=_statistic_array(
            frame, names.get("frequency"), lambda v: np.isfinite(v) & (v > 0.0) & (v < 1.0)
        )[keep],
        beta=effect.beta[keep],
        se=effect.se[keep],
        imputation_score=scores[keep],
        imputation_score_status=statuses[keep],
        effect_from_odds_ratio_fallback=effect.effect_from_odds_ratio_fallback[keep],
        se_from_ci=effect.se_from_ci[keep],
        se_from_p_value=effect.se_from_p_value[keep],
        p_value=_statistic_array(frame, names.get("p_value"), np.isfinite)[keep],
    )


def _declared_rows(
    frame: pd.DataFrame, names: dict[str, str], declaration: DeclaredReference
) -> np.ndarray:
    """Per row, whether it declares its `ref` the reference (`DeclaredReference`)."""
    if declaration.every_row:
        return np.ones(len(frame), dtype=bool)
    if "reference" not in names:
        return np.zeros(len(frame), dtype=bool)
    cells = frame[names["reference"]].astype(str).str.strip().str.encode("utf-8")
    declared: np.ndarray = cells.isin(declaration.codes).to_numpy(dtype=bool)
    return declared


def _refused_rows(
    frame: pd.DataFrame, names: dict[str, str], declaration: DeclaredReference
) -> np.ndarray:
    """Per row, whether its harmoniser code names no variant (`DeclaredReference.refused`)."""
    if not declaration.refused or "reference" not in names:
        return np.zeros(len(frame), dtype=bool)
    cells = frame[names["reference"]].astype(str).str.strip().str.encode("utf-8")
    refused: np.ndarray = cells.isin(declaration.refused).to_numpy(dtype=bool)
    return refused


def _category_columns(names: dict[str, str]) -> list[str]:
    """The projected columns `_category_arrays` judges once per distinct cell."""
    return [names[field] for field in ("chromosome", "ref", "alt")]


def _metric_frame_reader(
    path: str | Path | IO[bytes], names: dict[str, str], chunk_rows: int
) -> pd.io.parsers.TextFileReader:
    """The chunked pandas reader for one metrics projection.

    The position keeps its source text: pandas would happily read `1e5` and
    `100.5` as numbers, and `int()` -- the rule the row-wise projection applies
    -- rejects both, so the literal is the only thing that can be checked
    against it. Missing values are `MISSING_STATISTICS` and nothing else, per column:
    pandas' own default token list would turn a chromosome spelled `NA` -- which
    the row-wise projection keeps -- into a dropped row, while a statistic has
    exactly the missing spellings `parse_finite_float` accepts.
    """
    dtypes: dict[str, str] = {names["position"]: "str"}
    for text_field in ("imputation_score", "reference"):
        if text_field in names:
            dtypes[names[text_field]] = "str"
    dtypes.update(dict.fromkeys(_category_columns(names), columnar.TEXT))
    return pd.read_csv(
        path,
        sep="\t",
        usecols=list(names.values()),
        dtype=dtypes,
        keep_default_na=False,
        na_values={
            names[field]: _MISSING_TOKENS for field in _STATISTIC_FIELDS if field in names
        },
        # `float()` is correctly rounded and pandas' default converter is not;
        # on a real source that is a one-in-a-hundred-thousand row whose
        # frequency differs from the row-wise projection in its last place.
        float_precision="round_trip",
        chunksize=chunk_rows,
        engine="c",
    )


def stream_projected_metric_chunks(
    path: SourcePath,
    columns: MetricsProjectionColumns,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    score_column: str | None = None,
) -> Iterator[MetricsChunk]:
    """Stream the projection `stream_projected_metrics` produces, by block.

    Row-for-row and field-for-field identical to the row-wise projection --
    `tests/test_projected_metric_chunks.py` holds that bar -- and about twice as
    quick on a genome-wide source, because allele and chromosome normalisation
    run once per distinct string rather than once per row, and the statistics
    are parsed a column at a time (issue #209).

    Two differences are deliberate. A byte that is not valid UTF-8 fails the
    whole block, where the row-wise path drops only that row when the byte lands
    in an identity cell: both refuse to invent a value, and `resolve_analysis`
    turns this one into a per-Analysis error rather than a quietly shorter file.
    A header that repeats a projected column name raises, for the reason
    `_projected_column_names` gives.

    `chunk_rows` bounds memory, not semantics: the projection of a source does
    not depend on how it is blocked, which is what the parity tests assert.
    """
    with open_binary(path) as fh:
        header_line = fh.readline()
    projection = _required_metrics_projection(path, header_line, columns, score_column)
    names = _projected_column_names(_header_cells(header_line), projection)
    with ExitStack() as stack:
        frames = _metric_frame_reader(_pandas_input(path, stack), names, chunk_rows)
        for frame in stack.enter_context(frames):
            columnar.categorical(frame, _category_columns(names))
            yield _projected_chunk(frame, names, projection.effect_source, projection.declaration)


def _or_nan(value: float | None) -> float:
    return math.nan if value is None else value
