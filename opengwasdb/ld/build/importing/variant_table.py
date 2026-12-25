"""Pan-UKB's variant tables, decoded without Hail (#516, ADR 0121).

A release's `variant.ht` is a Hail 0.2.64 table of the matrix's rows, in matrix order, cut into
partitions: each row its GRCh37 locus, two alleles, rsid, ALT frequency and matrix index. Its
bytes are Hail's `TypedCodecSpec` over an LZ4 stream, as `_CODEC` pins it: LEB128 integers, a
length before each string, and a byte of missing bits before each struct or array holding a field
that may be missing. The partitions are named with their row counts and key bounds in the table's
metadata, so one chromosome is read from its own partitions, each checked against both.
"""

from __future__ import annotations

import io
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Final

from ogquery.ld.format import InputError

from opengwasdb.ld.build.importing.lift import SourceVariant
from opengwasdb.ld.build.importing.parts import _block, optional_module

#: The row encoding this decoder reads: another is refused, never guessed at.
_CODEC: Final = (
    "+EBaseStruct{locus:EBaseStruct{contig:+EBinary,position:+EInt32},alleles:EArray[EBinary],"
    "rsid:EBinary,AF:+EFloat64,idx:+EInt64}"
)
_CONTIGS: Final = (*(str(number) for number in range(1, 23)), "X", "Y", "MT")
_RSID_MISSING: Final = 4


@dataclass(frozen=True)
class Partition:
    """One partition: its file, its first matrix row, its row count and its first and last keys'
    places (contig rank, position), both inclusive."""

    name: str
    first: int
    rows: int
    start: tuple[int, int]
    end: tuple[int, int]


class _Bytes:
    """A partition's decompressed bytes, read forward; past the end is refused."""

    def __init__(self, data: bytes) -> None:
        lz4, stream, blocks = optional_module("lz4.block"), io.BytesIO(data), []
        while (block := _block(stream, lz4)) is not None:
            blocks.append(block)
        self._data, self._at = b"".join(blocks), 0

    def take(self, count: int) -> bytes:
        self._at += count
        if self._at > len(self._data):
            raise ValueError("truncated Hail variant table")
        return self._data[self._at - count : self._at]

    def byte(self) -> int:
        return self.take(1)[0]

    def integer(self) -> int:
        value = shift = 0
        while True:
            byte = self.byte()
            value |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                return value

    def text(self) -> str:
        return self.take(self.integer()).decode()

    @property
    def spent(self) -> bool:
        return self._at == len(self._data)


def sample_size(globals_part: bytes, ancestry: str) -> int:
    """The samples the release's LD was computed on, as its globals record beside `ancestry`: one
    row of two fields, neither of which may be missing, so no missing bits precede them."""
    read = _Bytes(globals_part)
    if read.byte() != 1:
        raise ValueError("Pan-UKB variant table: it has no globals")
    n, population = read.integer(), read.text()
    if read.byte() != 0 or not read.spent:
        raise ValueError("Pan-UKB variant table: its globals hold more than n and a population")
    if population != ancestry:
        raise InputError(f"Pan-UKB variant table is of {population!r}, not {ancestry!r}")
    return n


def partitions(table: Mapping[str, Any], rows: Mapping[str, Any], n_rows: int) -> list[Partition]:
    """The table's partitions from its two metadata documents, refused unless they hold the
    matrix's `n_rows` rows in the encoding this module reads."""
    if rows["_codecSpec"]["_eType"] != _CODEC:
        raise InputError(f"Pan-UKB variant table is encoded as {rows['_codecSpec']['_eType']}")
    counts = table["components"]["partition_counts"]["counts"]
    firsts = [0, *accumulate(counts)]
    if firsts[-1] != n_rows:
        raise InputError(f"Pan-UKB variant table holds {firsts[-1]} rows, its matrix {n_rows}")
    return [
        Partition(name, first, count, _place(bound["start"]), _place(bound["end"]))
        for name, first, count, bound in zip(
            rows["_partFiles"], firsts[:-1], counts, rows["_jRangeBounds"], strict=True
        )
    ]


def _place(key: Mapping[str, Any]) -> tuple[int, int]:
    return _CONTIGS.index(key["locus"]["contig"]), int(key["locus"]["position"])


def of_chromosome(found: list[Partition], chrom: str) -> list[Partition]:
    """The partitions that may hold rows on `chrom`; one may straddle two chromosomes."""
    rank = _CONTIGS.index(chrom)
    return [p for p in found if p.rows and p.start[0] <= rank <= p.end[0]]


def read_partition(partition: Partition, data: bytes) -> list[SourceVariant]:
    """The partition's rows, refused, naming it, unless they are the count, the matrix rows and
    the key range its metadata records, in order."""
    try:
        rows = _rows(_Bytes(data))
    except (ValueError, IndexError) as corrupt:
        raise ValueError(f"{partition.name}: {corrupt}") from corrupt
    if [row.index for row in rows] != list(
        range(partition.first, partition.first + partition.rows)
    ):
        raise ValueError(f"{partition.name}: its rows are not the matrix rows its metadata counts")
    places = [(_CONTIGS.index(row.chrom), row.position) for row in rows]
    if places != sorted(places) or not (partition.start <= places[0] <= places[-1]
                                        <= partition.end):
        raise ValueError(f"{partition.name}: its rows are not in the key range its metadata names")
    return rows


def _rows(read: _Bytes) -> list[SourceVariant]:
    """Every row: a byte 1 before each, 0 after the last, and nothing past it."""
    rows = []
    while (more := read.byte()) == 1:
        rows.append(_row(read))
    if more != 0 or not read.spent:
        raise ValueError("Hail variant table does not end where its rows do")
    return rows


def _row(read: _Bytes) -> SourceVariant:
    missing = read.byte()
    if missing & ~_RSID_MISSING:
        raise ValueError("a Hail variant row misses its locus or its alleles")
    contig, position = read.text(), read.integer()
    if read.integer() != 2 or read.byte() != 0:
        raise ValueError(f"{contig}:{position} is not biallelic")
    ref, alt = read.text(), read.text()
    if not missing & _RSID_MISSING:
        read.text()
    frequency: float = struct.unpack("<d", read.take(8))[0]
    return SourceVariant(read.integer(), contig, position, ref, alt, frequency)


__all__ = ["Partition", "of_chromosome", "partitions", "read_partition", "sample_size"]
