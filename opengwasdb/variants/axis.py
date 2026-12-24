"""Writing the tabix-backed Store Variant Axis.

`VariantAxis` -- every variant question a query asks -- is the Store Reader's
(`opengwasdb.store_reader.variant_axis`, #464). It reads the 0.2.x BGZF/tabix
Variant Table through `opengwasdb.variants.legacy_table`. This module's
`VariantAxis` is that one, opened with the table, for the opengwasdb code (and
opengwasdb-stores) that constructs an axis from a Store path.
"""

from __future__ import annotations

import json
import logging
import struct
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import batched, repeat
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from opengwasdb.store_reader import variant_axis as reader_axis
from opengwasdb.store_reader.alid import (
    RSID_DTYPE,
    RSID_WIDTH,
    is_indexable_rsid,
)

# Re-exported: opengwasdb-stores imports it from here.
from opengwasdb.store_reader.alid import parse_canonical_alid as parse_canonical_alid
from opengwasdb.store_reader.alid_sidecar import ALID_SIDECAR_FILENAMES, write_alid_sidecar
from opengwasdb.store_reader.cpra_sidecar import (
    CPRA_SIDECAR_FILENAMES,
    SOURCE_CPRA_SIDECAR_FILENAMES,
)
from opengwasdb.store_reader.guard import ReleaseIdentity
from opengwasdb.store_reader.identity import normalise_chromosome
from opengwasdb.store_reader.position_sidecar import write_position_sidecar
from opengwasdb.store_reader.source_alid_sidecar import (
    SOURCE_ALID_SIDECAR_FILENAMES,
    write_source_alid_sidecar,
)
from opengwasdb.store_reader.variant_axis import (
    AnyVariantRecord,
    VariantRecord,
    variant_rsid_bytes_path,
    variant_rsid_rows_path,
)

# Re-exported: opengwasdb-stores imports these three from here.
from opengwasdb.store_reader.variant_axis import variant_alid_bytes_path as variant_alid_bytes_path
from opengwasdb.store_reader.variant_axis import variant_alid_rows_path as variant_alid_rows_path
from opengwasdb.store_reader.variant_axis import variant_table_path as variant_table_path
from opengwasdb.variants.legacy_table import TabixVariantTable, variant_table_lines
from opengwasdb.variants.normalise import CanonicalVariant, chromosome_sort_key, key_columns

if TYPE_CHECKING:
    import sqlite3

    from opengwasdb.variants.dbsnp_build import BuildDbsnp

log = logging.getLogger(__name__)

VARIANT_AXIS_FORMAT = "tabix_tsv_v1"
VARIANT_HEADER = (
    "#chromosome\tposition\tvariant_index\teffect_allele\tother_allele\talid\trsid"
    "\tsource_alid\n"
)
#: The 0.4.0 Variant Table's header (spec §4.0, §21.5): `ref`, `alt`, `cpra` and `source_cpra`
#: stand where 0.3's `effect_allele`, `other_allele`, `alid` and `source_alid` stood.
CPRA_VARIANT_HEADER = (
    "#chromosome\tposition\tvariant_index\tref\talt\tcpra\trsid\tsource_cpra\n"
)


@dataclass(frozen=True)
class AxisSeries:
    """What a format series' variant axis is called and holds (spec §21.5): the Variant
    Table's header, the key sidecar's and the source sidecar's files (each one layout,
    under each series' names), and whether it writes 0.3's rsid index. A 0.4.0 axis
    (`CPRA_AXIS`) writes dbSNP's integer and alias indexes when supplied, and
    its keys must be unique and in spec §4.0's order."""

    header: str
    key_files: tuple[str, ...]
    source_files: tuple[str, ...]
    rsid_index: bool


#: The 0.3 series' axis: ALIDs, `source_alid` and the rsid index.
ALID_AXIS = AxisSeries(
    VARIANT_HEADER, ALID_SIDECAR_FILENAMES, SOURCE_ALID_SIDECAR_FILENAMES, rsid_index=True
)
#: Format 0.4.0's axis: CPRAs and `source_cpra`, and dbSNP rsids (spec §4.0, §21.5).
CPRA_AXIS = AxisSeries(
    CPRA_VARIANT_HEADER, CPRA_SIDECAR_FILENAMES, SOURCE_CPRA_SIDECAR_FILENAMES, rsid_index=False
)

def alid_sort_key(alid: str) -> tuple[tuple[int, str], int, str, str]:
    """The order of a Variant Index: chromosome rank, position, then the two alleles."""
    chrom, pos_str, a1, a2 = alid.split(":")
    return (chromosome_sort_key(chrom), int(pos_str), a1, a2)


def sorted_alids(alids: Iterable[str]) -> list[str]:
    """Sort unique ALIDs by ``(chromosome_sort_key, position, a1, a2)``.

    Exactly equivalent to ``sorted(set(alids), key=alid_sort_key)``, ties in the same
    order, but built for genome-scale axes: no ALID is split, nor its key built, one at a
    time in Python (`alid_order`). A union of OGS-00011's ~50M ALIDs took 318 s with a
    Python key a row (#599 fix 2).
    """
    unique = list(set(alids))
    if not unique:
        return []
    return [unique[i] for i in alid_order(alid_text(unique)).tolist()]


def alid_text(alids: Sequence[str]) -> np.ndarray:
    """ALIDs as numpy's variable-width strings, which `alid_order` parses."""
    from numpy.dtypes import StringDType

    return np.array(alids, dtype=StringDType())


def alid_order(text: np.ndarray) -> np.ndarray:
    """The stable order of ALIDs ``text`` (`alid_text`) by `alid_sort_key`, as indices."""
    return AlidKeys.of(text).order()


@dataclass(frozen=True)
class AlidKeys:
    """ALIDs' `alid_sort_key`, as arrays: the chromosome's place and the position as one
    integer, then the two alleles.

    The fields are parsed by numpy's string ufuncs and each chromosome spelling is
    normalised and ranked once (#593), so no ALID is split in Python. An ALID of other than
    four fields, or whose position is not an integer, is refused."""

    major: np.ndarray
    first: np.ndarray
    second: np.ndarray

    @classmethod
    def of(cls, text: np.ndarray) -> AlidKeys:
        from numpy.dtypes import StringDType

        sep = np.array(":", dtype=StringDType())
        chrom, one, rest = np.strings.partition(text, sep)
        pos, two, rest = np.strings.partition(rest, sep)
        first, three, second = np.strings.partition(rest, sep)
        del rest
        # Three separators found, and none left in the second allele: four fields.
        short = (np.strings.str_len(one) + np.strings.str_len(two)
                 + np.strings.str_len(three)) != 3
        bad = np.flatnonzero(short | (np.strings.find(second, sep) >= 0))
        if len(bad):
            raise ValueError(f"ALID {str(text[int(bad[0])])!r} is not "
                             "chromosome:position:allele:allele")
        del one, two, three
        try:
            positions = pos.astype(np.int64)
        except ValueError as exc:
            raise ValueError(f"an ALID's position is not an integer: {exc}") from exc
        del pos
        if positions.size and (positions.min() < 0 or positions.max() >= _POSITION_LIMIT):
            raise ValueError("an ALID's position is outside 0 .. 2**40")
        return cls(_chromosome_places(chrom) * _POSITION_LIMIT + positions, first, second)

    def order(self) -> np.ndarray:
        """The stable order by the key: stable sorts by the second allele, the first, then
        the place and position, so the last decides and the earlier break its ties."""
        order = np.argsort(self.second, kind="stable")
        order = order[np.argsort(self.first[order], kind="stable")]
        return order[np.argsort(self.major[order], kind="stable")]

    def tied(self, rows: np.ndarray) -> np.ndarray:
        """Whether each adjacent pair of ``rows`` (indices) holds one key: the alleles
        compared only where the place and position are one."""
        a, b = rows[:-1], rows[1:]
        tied = np.asarray(self.major[a] == self.major[b])
        at = np.flatnonzero(tied)
        a, b = a[at], b[at]
        tied[at] = (self.first[a] == self.first[b]) & (self.second[a] == self.second[b])
        return tied


#: Positions sort as one integer with the chromosome's place: above any real position.
_POSITION_LIMIT = 1 << 40


def _chromosome_places(chrom: np.ndarray) -> np.ndarray:
    """Each row's chromosome's place in `alid_sort_key`'s order (its rank, then its
    canonical spelling), each spelling normalised and ranked once: equal places for
    spellings `alid_sort_key` holds equal. Rows in axis order hold a spelling in long runs,
    each placed once (OGS-00011's union: ~100 runs of 90M rows); rows in any other order
    are placed through the distinct spellings, as integers."""
    begins = np.flatnonzero(np.concatenate(([True], chrom[1:] != chrom[:-1])))
    if len(begins) <= min(_PLACED_RUNS, len(chrom) // 16):
        heads = [str(spelling) for spelling in chrom[begins].tolist()]
        spellings = sorted(set(heads))
        place = dict(zip(spellings, _places(spellings), strict=True))
        lengths = np.diff(np.append(begins, len(chrom)))
        return np.repeat(np.array([place[h] for h in heads], dtype=np.int64), lengths)
    width = max(int(np.strings.str_len(chrom).max()), 1)
    spelt = chrom.astype(f"S{width}")
    if width <= 8:  # unique as one integer each: ~10x a byte string's sort
        padded = np.zeros(len(spelt), dtype="S8")
        padded[:] = spelt
        codes, spelling_of = np.unique(padded.view("<u8"), return_inverse=True)
        spelt_once = codes.astype("<u8").view("S8")
    else:
        spelt_once, spelling_of = np.unique(spelt, return_inverse=True)
    places = _places([spelling.decode() for spelling in spelt_once.tolist()])
    return places[np.asarray(spelling_of).reshape(-1)]


#: The most runs of one spelling `_chromosome_places` places one at a time; it does so
#: only where they average 16 rows or more.
_PLACED_RUNS = 100_000


def _places(spellings: Sequence[str]) -> np.ndarray:
    """Each of ``spellings``' place in `alid_sort_key`'s order, each normalised once."""
    keyed = []
    for spelling in spellings:
        canonical = normalise_chromosome(spelling)
        keyed.append((chromosome_sort_key(canonical)[0], canonical))
    rank = {key: at for at, key in enumerate(sorted(set(keyed)))}
    return np.array([rank[key] for key in keyed], dtype=np.int64)


@dataclass(frozen=True)
class AxisRows:
    """An axis's rows, held as their keys (`CanonicalVariant.alid`'s spelling,
    ``chrom:pos:first:second``: a 0.3 row's effect and other allele, a 0.4.0 row's REF and
    ALT), in row order. Each row's chromosome, position and two alleles are read from its
    key once (`key_columns`), never given beside it, so the table, the key index and the
    position index restate the one key (#537). A key of other than four fields, or whose
    position is not spelt as the integer it reads as, is refused, before
    `write_variant_axis` writes any file. `write_variant_axis` writes from these, so a
    build that holds its keys writes them as held, never as one object a row."""

    key: Sequence[str]
    chromosome: list[str] = field(init=False)
    position: list[int] = field(init=False)
    first: list[str] = field(init=False)
    second: list[str] = field(init=False)

    def __post_init__(self) -> None:
        chromosome, spelt, first, second = key_columns(self.key)
        for name, column in (
            ("chromosome", chromosome), ("position", _positions(self.key, spelt)),
            ("first", first), ("second", second),
        ):
            object.__setattr__(self, name, column)

    def __len__(self) -> int:
        return len(self.key)

    @classmethod
    def of_variants(cls, variants: Sequence[CanonicalVariant]) -> AxisRows:
        return cls([variant.alid for variant in variants])


def _positions(keys: Sequence[str], spelt: list[str]) -> list[int]:
    """Each key's position, refused unless spelt as the integer it reads as."""
    positions = list(map(int, spelt))
    if list(map(str, positions)) != spelt:
        at = next(i for i, p in enumerate(positions) if str(p) != spelt[i])
        raise ValueError(f"{keys[at]!r}: position {spelt[at]!r} is not spelt as an integer")
    return positions


def write_variant_axis(
    store_path: str | Path,
    variants: list[CanonicalVariant] | AxisRows,
    rsid_by_alid: Mapping[str, str],
    source_alids: Sequence[str | None] | None = None,
    *,
    series: AxisSeries = ALID_AXIS,
    dbsnp: BuildDbsnp | None = None,
    n_workers: int = 1,
) -> dict[str, Any] | None:
    """Write the Store Variant Table, its tabix index, and the sidecars beside it: the
    ALID sidecar (`opengwasdb.store_reader.alid_sidecar`), the position sidecar
    (`opengwasdb.store_reader.position_sidecar`), the `source_alid` sidecar
    (`opengwasdb.store_reader.source_alid_sidecar`) and the rsid index: the axis's one
    writer, which every build and completion path calls. A Hybrid's nested Dense
    Component carries none from 0.3.0 (#472): a Hybrid completion writes one for it,
    as the unchanged Dense completion does, and drops it once the shared table and
    `dense_to_shared.npy` are written. Each sidecar's own one writer is its codec's
    (`write_alid_sidecar`, `write_position_sidecar`, `write_source_alid_sidecar`),
    which this calls and the rewrite to 0.3.0 calls directly.

    ``variants`` is the axis's rows: one `CanonicalVariant` each, or their columns
    (`AxisRows`), which a build holding its keys gives so no row becomes an object.

    ``source_alids`` (optional, parallel to ``variants``) records the source-
    assembly canonical ALID that each row was lifted from — provenance back to
    the original dataset. Pass ``None`` (or per-row ``None``/``""``) for
    ambiguous (collided) rows and rows no source observed; the table's column is
    written as ``"."`` there, and the sidecar's value is empty.

    ``series`` is the format series' axis (`AxisSeries`): a 0.4.0 build passes
    `CPRA_AXIS`, each variant's alleles its REF and ALT (so its key is its CPRA) and each
    ``source_alids`` entry its `source_cpra`, and the same files are written under
    §21.5's names. A supplied ``dbsnp`` names that axis and gives the caller its
    manifest provenance. Until all #524 callers have migrated, a CPRA axis
    without that input writes an unnamed Variant Table without rsid sidecars.
    ``dbsnp``'s lookup runs on ``n_workers`` forked workers (`BuildDbsnp.lookup`).
    """

    rows = variants if isinstance(variants, AxisRows) else AxisRows.of_variants(variants)
    if source_alids is not None and len(source_alids) != len(rows):
        raise ValueError(
            f"source_alids has {len(source_alids)} entries but there are {len(rows)} variants"
        )
    store = Path(store_path)
    # Before any file is written: a 0.3.0 Store Reader names a row's rsID from the rsID
    # index alone (#469), so an rsID the index cannot hold would be lost from every
    # answer while the table still showed it; a 0.4.0 axis holds no source's rsID at all.
    _refuse_rsids(series, rows, rsid_by_alid)
    if dbsnp is None:
        _write_axis_files(store, rows, rsid_by_alid, source_alids, series)
        if series.rsid_index:
            _write_rsid_index(store, rows.key, rsid_by_alid)
        return None
    if series != CPRA_AXIS:
        raise ValueError("dbSNP rsids require a 0.4.0 Variant Axis")
    names = dbsnp.lookup(rows.key, n_workers)
    _write_axis_files(store, rows, rsid_by_alid, source_alids, series, dbsnp_rsids=names.rsids,
                      n_workers=n_workers)
    return dbsnp.write_indexes(store, names)


def _write_axis_files(
    store: Path,
    rows: AxisRows,
    rsid_by_alid: Mapping[str, str],
    source_alids: Sequence[str | None] | None,
    series: AxisSeries,
    *,
    dbsnp_rsids: npt.NDArray[np.uint32] | None = None,
    n_workers: int = 1,
) -> None:
    """Write the table and key, source and position sidecars for either series; the table
    deflated on ``n_workers`` threads (`_write_bgzf_table`)."""
    sources: list[str | None] = (
        list(source_alids) if source_alids is not None else [None] * len(rows)
    )
    _write_key_sidecars(store, series, rows.key, sources, lambda: _write_table(
        store, rows, rsid_by_alid, source_alids, series.header, dbsnp_rsids=dbsnp_rsids,
        n_workers=n_workers,
    ))
    # The position sidecar (format 0.3.0, #468, ADR 0105 §6): every row's position and
    # each chromosome's rows, which answer a range without tabix. It refuses rows out
    # of genomic order, as tabix does, and chromosomes out of the canonical order.
    write_position_sidecar(
        store, rows.chromosome, rows.position, chromosome_key=chromosome_sort_key,
    )


def _write_key_sidecars(
    store: Path,
    series: AxisSeries,
    keys: Sequence[str],
    sources: list[str | None],
    write_table: Callable[[], None],
) -> None:
    """The source sidecar, then the table (``write_table``), then the key sidecar, under
    ``series``' names.

    The `source_alid` sidecar (format 0.3.0, #470, ADR 0105 §8) holds each row's
    pre-liftover key, which the Store Reader returns without reading the table; a row's
    state says whether it is none, its own key or another, held whole. Written first: it
    refuses a value the table's column could not hold as the sidecar does. The
    variable-length key sidecar (format 0.3.0, #467, ADR 0105) holds every key, however
    long, by row and by search. The 0.2 series' fixed-width pair
    (`variant_alid_bytes.npy`/`variant_alid_rows.npy`) left out each ALID wider than 32
    bytes and is no longer written."""
    write_source_alid_sidecar(store, sources, keys, filenames=series.source_files)
    write_table()
    write_alid_sidecar(store, keys, filenames=series.key_files)


class UnsortedCpraAxis(ValueError):
    """CPRAs a 0.4.0 axis was asked to write out of spec §4.0's row order, or twice."""


def _refuse_rsids(
    series: AxisSeries, rows: AxisRows, rsid_by_alid: Mapping[str, str]
) -> None:
    """The rsid policy of ``series``' axis, before any file is written: a 0.3 axis refuses
    an rsID its index cannot hold (`_refuse_unindexable_rsids`); a 0.4.0 axis, whose
    rsids are dbSNP's (#524), refuses any source's, and keys out of §4.0's order."""
    if series.rsid_index:
        _refuse_unindexable_rsids(rows.key, rsid_by_alid)
        return
    if any(rsid_by_alid.values()):
        raise ValueError(
            "a 0.4.0 Variant Table names no source's rsid: its rsids are dbSNP's, joined on "
            "the CPRA (#524, spec §4.0)"
        )
    _refuse_unsorted(rows)


def _refuse_unsorted(rows: AxisRows) -> None:
    """Refuse CPRAs out of spec §4.0's row order or repeated: a sidecar written from them
    would answer one row of a repeated CPRA and hide the other. The order is
    `alid_sort_key`'s, compared as columns: each chromosome's rank among the axis's own
    (by `chromosome_sort_key`), then position, and only at a repeated position the two
    alleles."""
    if len(rows) < 2:
        return
    label_key = {label: chromosome_sort_key(label) for label in dict.fromkeys(rows.chromosome)}
    rank_of = {key: rank for rank, key in enumerate(sorted(set(label_key.values())))}
    rank = np.fromiter(
        (rank_of[label_key[label]] for label in rows.chromosome), np.int64, len(rows)
    )
    position = np.asarray(rows.position, dtype=np.int64)
    same_rank = rank[1:] == rank[:-1]
    rises = (rank[1:] > rank[:-1]) | (same_rank & (position[1:] > position[:-1]))
    tied = np.flatnonzero(same_rank & (position[1:] == position[:-1]))
    fallen = [
        row for row in tied.tolist()
        if not (rows.first[row], rows.second[row]) < (rows.first[row + 1], rows.second[row + 1])
    ]
    late = np.flatnonzero(~rises)
    late = late[~np.isin(late, tied)]
    bad = min([*fallen, *late[:1].tolist()], default=None)
    if bad is not None:
        row = bad + 1
        raise UnsortedCpraAxis(
            f"row {row}'s CPRA {rows.key[row]} does not follow row {row - 1}'s "
            f"{rows.key[row - 1]} in spec §4.0's order (chromosome, position, REF, ALT), "
            "or repeats it"
        )


def carried_source_alids(
    source_variants: Iterable[reader_axis.VariantRecord], variants: Sequence[CanonicalVariant]
) -> list[str | None]:
    """Each of ``variants``' `source_alid`, carried from the source release's rows.

    The one owner of how Reference Completion keeps provenance (#449): an observed row
    keeps the ALID its build recorded, and a row added from the panel (which no source
    observed) or one the build left blank stays ``None``, written as ``.``. Hybrid
    completion builds the same list inline and could call this.
    """
    by_alid = {row.alid: row.source_alid for row in source_variants if row.source_alid}
    return [by_alid.get(variant.alid) for variant in variants]


def _write_table(
    store: Path,
    rows: AxisRows,
    rsid_by_alid: Mapping[str, str],
    source_alids: Sequence[str | None] | None,
    header: str = VARIANT_HEADER,
    *,
    dbsnp_rsids: npt.NDArray[np.uint32] | None = None,
    n_workers: int = 1,
) -> None:
    """`variants.tsv.gz` (`_write_bgzf_table`) and its tabix index, under ``header``
    (a 0.4.0 table's columns stand where 0.3's do, §21.5).

    From format 0.3.0 no query reads either (#469): they are a convenience restating the
    sidecars, for tabix, bedtools and R (spec §1.1). The 0.2 series' `variant_offsets.npy`,
    each row's BGZF offset, is not written.
    """
    sources: Iterable[str | None] = (
        source_alids if source_alids is not None else repeat(None, len(rows))
    )
    lines = (
        f"{chromosome}\t{position}\t{variant_index}\t{first}\t{second}\t{key}\t{rsid}\t"
        f"{source or '.'}\n"
        for variant_index, (chromosome, position, first, second, key, rsid, source) in enumerate(
            zip(rows.chromosome, rows.position, rows.first, rows.second, rows.key,
                _rsid_cells(rows, rsid_by_alid, dbsnp_rsids), sources, strict=True)
        )
    )
    _write_bgzf_table(variant_table_path(store), header, lines, n_workers)


def _rsid_cells(
    rows: AxisRows, rsid_by_alid: Mapping[str, str],
    dbsnp_rsids: npt.NDArray[np.uint32] | None,
) -> Iterable[str]:
    """Each row's rsid cell: dbSNP's name for it where a table named the axis, otherwise
    the one the build supplied, ``.`` for none."""
    if dbsnp_rsids is None:
        return (rsid_by_alid.get(key) or "." for key in rows.key)
    return (f"rs{number}" if number else "." for number in dbsnp_rsids.tolist())


def _write_bgzf_table(
    table_path: Path, header: str, rows: Iterable[str], n_workers: int = 1
) -> None:
    """Write a Variant Table, ``header`` then ``rows``, as BGZF, and index it with htslib.

    The blocks are htslib's: the stream cut every `_BGZF_BLOCK` bytes, each deflated
    alone, raw, at zlib's default level, then the end-of-file block; the bytes are the
    ones `pysam.BGZFile` writes. They are deflated on ``n_workers`` threads (zlib lets go
    of the GIL while it deflates) and written in order (#599: htslib's one thread took
    146 s of OGS-00011's splice axis, 3.4 GB of lines; the threads take 16 s at 24)."""
    pending: deque[Future[bytes]] = deque()
    stream = bytearray(header.encode("utf-8"))
    with table_path.open("wb") as out, ThreadPoolExecutor(max(1, n_workers)) as pool:
        for batch in batched(rows, _TABLE_BATCH_LINES):
            stream += "".join(batch).encode("utf-8")
            whole = len(stream) // _BGZF_BLOCK * _BGZF_BLOCK
            for at in range(0, whole, _BGZF_BLOCK):
                pending.append(pool.submit(_bgzf_block, bytes(stream[at : at + _BGZF_BLOCK])))
            del stream[:whole]
            while len(pending) > 4 * max(1, n_workers):
                out.write(pending.popleft().result())
        if stream:
            pending.append(pool.submit(_bgzf_block, bytes(stream)))
        while pending:
            out.write(pending.popleft().result())
        out.write(_BGZF_EOF)
    _index_table(table_path)


def _bgzf_block(data: bytes) -> bytes:
    """One BGZF block of ``data``, as htslib writes it: a gzip member with the `BC` extra
    field giving its size, raw deflate at zlib's default level, then CRC32 and length."""
    deflate = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15, 8,
                               zlib.Z_DEFAULT_STRATEGY)
    body = deflate.compress(data) + deflate.flush()
    head = struct.pack("<4BI2BH2BHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, len(body) + 25)
    return head + body + struct.pack("<II", zlib.crc32(data), len(data))


#: The Variant Table lines `_write_bgzf_table` encodes at a time.
_TABLE_BATCH_LINES = 65_536

#: The uncompressed bytes of a BGZF block: htslib's `BGZF_BLOCK_SIZE`, 0xff00.
_BGZF_BLOCK = 0xFF00

#: The empty block that ends every BGZF file (the SAM specification, §4.1.2).
_BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


def _index_table(table_path: Path) -> None:
    """(Re)write the tabix index of the Variant Table at `table_path`."""
    import pysam  # on use: importing the axis module, as every query does, loads no htslib

    pysam.tabix_index(
        str(table_path),
        seq_col=0,
        start_col=1,
        end_col=1,
        meta_char="#",
        zerobased=False,
        force=True,
    )


def rewrite_source_alid_column(
    store_path: str | Path, source_alid: Callable[[int, str, str | None], str | None]
) -> int:
    """Rewrite the Variant Table's `source_alid` column in place, row by row, and its
    tabix index; return the rows written.

    `source_alid(variant_index, alid, held)` names each row's value from the one the
    table holds (None for the blank, ``.``, in either); every other column is copied as
    the table holds it. A seven-column table, written before the column, gains it. The
    legacy conversion's one write of the table (#492): it gives an unlifted 0.2.0
    release's rows their own ALID, which the `source_alid` sidecar is then written from,
    as from any table.
    """
    import pysam

    table_path = variant_table_path(Path(store_path))
    staged = table_path.with_name(table_path.name + ".rewriting")
    n_rows = 0
    with pysam.BGZFile(str(staged), "w", None) as handle:
        handle.write(VARIANT_HEADER.encode("utf-8"))
        for line in variant_table_lines(table_path):
            fields = line.rstrip("\n").split("\t")
            held = fields[7] if len(fields) > 7 and fields[7] != "." else None
            value = source_alid(int(fields[2]), fields[5], held) or "."
            handle.write(("\t".join([*fields[:7], value]) + "\n").encode("utf-8"))
            n_rows += 1
    staged.replace(table_path)
    _index_table(table_path)
    return n_rows


class UnindexableRsidError(ValueError):
    """A variant's rsID is too wide for the rsID index, which names a 0.3.0 row's rsID."""


def _refuse_unindexable_rsids(keys: Sequence[str], rsid_by_alid: Mapping[str, str]) -> None:
    """Refuse a variant whose rsID the rsID index cannot hold (`is_indexable_rsid`).

    The 0.2 series left such an rsID out of the index and kept it in the table, so it
    was shown but not found by name. From 0.3.0 the Store Reader names every row's rsID
    from the index (#469), so it would be shown nowhere, while the table kept it: a
    wrong answer that looks right. None of the four releases measured holds one
    (OGS-00003, -00004, -00007, -00025: 41,789,333 named rows, all `rs` and digits).
    """
    wide = [
        (alid, rsid)
        for alid in keys
        if (rsid := rsid_by_alid.get(alid)) and not is_indexable_rsid(rsid)
    ]
    if wide:
        alid, rsid = wide[0]
        raise UnindexableRsidError(
            f"{len(wide)} variant(s) name an rsID wider than the rsID index's {RSID_WIDTH} "
            f"bytes, which a 0.3.0 release cannot name a row by; first, {alid} named "
            f"{rsid!r}. Shorten or drop such names at the source"
        )


def _write_rsid_index(
    store: Path, keys: Sequence[str], rsid_by_alid: Mapping[str, str]
) -> None:
    """Write the mmap'd rsid search index alongside the ALID one (issue #109).

    Written here, in the one function every builder and every completion path
    already calls, rather than in each builder: rsids reached
    `variants.tsv.gz` for years while nothing indexed them, so `by_identifier`
    returned None for every rsid -- an empty result indistinguishable from a
    real "no association." Deriving the index from the same `rsid_by_alid`
    the table rows are written from makes the two impossible to disagree.

    An rsid that does not fit `RSID_WIDTH` is never stored truncated, which would make
    it resolve *another* variant's lookup; `write_variant_axis` refuses one before this
    runs (`_refuse_unindexable_rsids`).

    Rows with no rsid are omitted, so a store whose source carries none writes
    a pair of empty arrays -- present but matching nothing, which is the
    honest answer to "does this store know rs123?" Sorted by rsid bytes with
    row order preserved within a run of equal rsids (stable sort), so the
    several rows one rsid can name (multi-allelic site, or one position stored
    under both allele orders) come back in ascending variant_index.
    """
    rows = [
        (rsid, index)
        for index, alid in enumerate(keys)
        if (rsid := rsid_by_alid.get(alid))
    ]
    rsid_bytes = np.array([rsid for rsid, _ in rows], dtype=RSID_DTYPE)
    rsid_rows = np.array([index for _, index in rows], dtype="int32")
    order = np.argsort(rsid_bytes, kind="stable")
    np.save(variant_rsid_bytes_path(store), rsid_bytes[order])
    np.save(variant_rsid_rows_path(store), rsid_rows[order])


class VariantAxis(reader_axis.VariantAxis):
    """The Store Reader's `VariantAxis`, constructed from a Store path alone.

    What it adds is the construction: it opens the Store's 0.2.x Variant Table
    (`TabixVariantTable`) itself, so a caller -- a builder, completion,
    validation, opengwasdb-stores' audit -- writes ``VariantAxis(path)`` as it
    always has. `aliases` is an open `index.sqlite` connection the caller keeps,
    for a Store whose rsids may only be named in `variant_aliases`.

    The ALID index it opens is the one the release's `format_version` carries
    (`alid_index_kind`), read from its `manifest.json`. A directory with no manifest
    -- an axis a test or a build step has just written -- must say which version it
    is in `format_version`, and which release it numbers in `identity` (ogquery#13);
    nothing is guessed from the files present.
    """

    def __init__(
        self,
        store_path: str | Path,
        aliases: sqlite3.Connection | None = None,
        *,
        format_version: str | None = None,
        identity: ReleaseIdentity | None = None,
    ):
        super().__init__(
            store_path,
            TabixVariantTable(store_path, aliases),
            format_version=format_version or _declared_format_version(Path(store_path)),
            identity=identity,
        )


def _declared_format_version(store: Path) -> str:
    """The `format_version` `store`'s manifest declares; refused when it has none."""
    manifest = store / "manifest.json"
    if not manifest.exists():
        raise ValueError(
            f"{store} has no manifest.json to say which ALID index it carries; "
            "pass format_version= for a bare Variant Axis directory"
        )
    return str(json.loads(manifest.read_text(encoding="utf-8"))["format_version"])


class NotAnAlidRecord(TypeError):
    """A 0.4.0 release's `CpraVariantRecord` reached code that reads the 0.3 series'
    `VariantRecord` (its ALID, its `source_alid`): the release is of the wrong series."""


def alid_record(record: AnyVariantRecord) -> VariantRecord:
    """``record`` as the 0.3 series' `VariantRecord`, which every caller of it reads (its
    `alid`, its `source_alid`): ogquery types a record by either series, and a 0.4.0
    release's `CpraVariantRecord` names neither, so one is refused, never read as an ALID
    (#517)."""
    if not isinstance(record, VariantRecord):
        raise NotAnAlidRecord(
            f"variant {getattr(record, 'variant_index', '?')} is a "
            f"{type(record).__name__}: this code reads a 0.3-series release's ALIDs, and "
            "the release is of format 0.4.0 or later"
        )
    return record

