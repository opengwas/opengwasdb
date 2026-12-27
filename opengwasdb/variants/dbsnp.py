"""dbSNP's rsids, joined on the CPRA: the owner of the rsid a 0.4.0 Store gives a variant (#524).

A 0.4.0 Store names each variant by the rsid dbSNP gives its CPRA, never by a source's
own name (ADR 0110). This module derives, once per dbSNP release, the build input every
build joins on, and reads it back:

- **the CPRA → rsid table**, one row per dbSNP (site, ALT) on the 25 primary contigs,
  each CPRA formed by ogquery's `to_cpra` with dbSNP's REF declared (dbSNP's REF is
  GRCh38's). SNVs are checked in bulk through `ByteGenome.bases`, which gives the verdict
  `to_cpra` would; every other row goes through `to_cpra` itself, once per distinct
  (position, REF, ALT). A CPRA dbSNP gives two or more current rsids is a **dispute**:
  the lowest rs number names it, the others are dropped there (not aliases), and it is
  listed with the rsid chosen (ADR 0110 §1, as amended 1 Dec 2026). A row `to_cpra`
  does not return `ok` for is counted by status and listed, and so is a row it
  respells: dbSNP's VCF is normalised, so a respelling is a finding, not a repair.
- **the merged → current rsid pairs**, from dbSNP's `refsnp-merged.json.bz2`, each merge
  chain followed to the rsid it ends at (`resolve_merges`).

**The layout** (`DbsnpRsids` reads it, `derive_dbsnp_rsids` writes it). Keys sort and
join exactly; none is a hash. A CPRA's contig is coded by `chromosome_rank` (1–22, X 23,
Y 24, MT 25), so every table runs in the Variant Table's order (§4.0: chromosome,
position, REF, ALT bytewise):

- SNVs: ``snv_key.npy`` (uint64, ``code << 36 | pos << 4 | REF << 2 | ALT``, bases coded
  A 0, C 1, G 2, T 3), strictly rising, and ``snv_rsid.npy``;
- every other CPRA: ``other_site.npy`` (uint64, ``code << 32 | pos``),
  ``other_alleles_utf8.npy`` / ``other_alleles_offsets.npy`` (``REF:ALT`` in ASCII; ``:``
  sorts before every base, so its bytes sort as (REF, ALT) does), strictly rising by
  (site, alleles), and ``other_rsid.npy``;
- ``merged_rsid.npy`` (strictly rising) and ``merged_current_rsid.npy``;
- ``disputes.tsv.gz`` (each disputed CPRA, its rsids and the one chosen),
  ``not_formed.tsv.gz`` and ``respelt.tsv.gz``, every row listed;
- ``provenance.json``: the dbSNP files' checksums (the VCF, its index and the merged
  history), the byte genome's sequence digest, every count (the records dropped on each
  contig that is not primary among them), each output file's SHA-256, and the
  derivation's command, version, commit and wall time.

Every array is one-dimensional, of the dtype `TABLE_DTYPES` names; `DbsnpRsids` refuses a
table that is not, or whose keys are not in the order its binary search assumes. Each
packed key field is refused, never masked, when a value does not fit it.

rsids are stored as uint32 (`RSID_DTYPE`, ADR 0110's width); a larger rs number is
refused (`RsidTooWide`), never truncated.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import warnings
import zlib
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from ogquery.cpra import (
    DECLARED_REF_CODES,
    CpraResult,
    CpraStatus,
    format_cpra,
    to_cpra,
    to_cpra_snvs,
    trim_alleles,
)
from ogquery.genome import ByteGenome
from ogquery.identity import VALID_BASES, chromosome_rank

from opengwasdb.build.ordered_pool import fork_pool

#: dbSNP's RefSeq accessions for GRCh38's 25 primary contigs, and their CPRA labels.
#: Every other contig (patches, alts, unplaced scaffolds) names no CPRA and is dropped.
PRIMARY_ACCESSIONS: Final[dict[str, str]] = {
    "NC_000001.11": "1",
    "NC_000002.12": "2",
    "NC_000003.12": "3",
    "NC_000004.12": "4",
    "NC_000005.10": "5",
    "NC_000006.12": "6",
    "NC_000007.14": "7",
    "NC_000008.11": "8",
    "NC_000009.12": "9",
    "NC_000010.11": "10",
    "NC_000011.10": "11",
    "NC_000012.12": "12",
    "NC_000013.11": "13",
    "NC_000014.9": "14",
    "NC_000015.10": "15",
    "NC_000016.10": "16",
    "NC_000017.11": "17",
    "NC_000018.10": "18",
    "NC_000019.10": "19",
    "NC_000020.11": "20",
    "NC_000021.9": "21",
    "NC_000022.11": "22",
    "NC_000023.11": "X",
    "NC_000024.10": "Y",
    "NC_012920.1": "MT",
}

#: The width of every stored rsid (ADR 0110): dbSNP 157's largest is 2,552,305,714.
RSID_DTYPE: Final = np.dtype("<u4")
RSID_MAX: Final[int] = int(np.iinfo(RSID_DTYPE).max)

FORMAT_NAME: Final = "opengwasdb-dbsnp-rsids"
#: The table format this engine derives and reads. Version 1 (``cpra-rsids-v3`` and
#: before) withheld a disputed CPRA; version 2 names it by its lowest rsid (ADR 0110 §1,
#: #541). A Store records the version it was named from (``provenance.dbsnp.table``), and
#: the version selects what its ``variants.disputed`` counts (spec §4.0).
FORMAT_VERSION: Final = 2

BASE_CODE: Final[dict[str, int]] = {"A": 0, "C": 1, "G": 2, "T": 3}
_ASCII_BASES: Final = np.frombuffer(b"ACGT", dtype=np.uint8)

#: How many SNVs one `to_cpra_snvs` call settles: it spells a CPRA string for each one it
#: forms, and a contig holds up to ~120 M, which strings for all at once would hold in
#: ~10 GB a worker.
_SNV_CHUNK: Final = 1 << 22

#: The columns `bcftools query` prints for each dbSNP record.
QUERY_FORMAT: Final = "%POS\\t%ID\\t%REF\\t%ALT\\t%INFO/dbSNPBuildID\\n"

#: How many examples of each count `provenance.json` names.
EXAMPLES: Final = 20

SNV_KEY = "snv_key.npy"
SNV_RSID = "snv_rsid.npy"
OTHER_SITE = "other_site.npy"
OTHER_ALLELES_UTF8 = "other_alleles_utf8.npy"
OTHER_ALLELES_OFFSETS = "other_alleles_offsets.npy"
OTHER_RSID = "other_rsid.npy"
MERGED_RSID = "merged_rsid.npy"
MERGED_CURRENT_RSID = "merged_current_rsid.npy"
DISPUTES = "disputes.tsv.gz"
NOT_FORMED = "not_formed.tsv.gz"
RESPELT = "respelt.tsv.gz"
PROVENANCE = "provenance.json"
#: The provenance field naming the engine version that scanned the table's order at
#: derivation; a table that has it is opened without that scan (#536).
ORDER_VERIFIED = "order_verified"

#: Each array file's dtype; `DbsnpRsids` refuses any other.
TABLE_DTYPES: Final[dict[str, np.dtype[Any]]] = {
    SNV_KEY: np.dtype("<u8"),
    SNV_RSID: RSID_DTYPE,
    OTHER_SITE: np.dtype("<u8"),
    OTHER_ALLELES_UTF8: np.dtype("u1"),
    OTHER_ALLELES_OFFSETS: np.dtype("<u8"),
    OTHER_RSID: RSID_DTYPE,
    MERGED_RSID: RSID_DTYPE,
    MERGED_CURRENT_RSID: RSID_DTYPE,
}


class DbsnpError(ValueError):
    """dbSNP's files, or the table derived from them, are not what this module reads."""


class MalformedDbsnpRecord(DbsnpError):
    """A dbSNP record whose fields do not parse: its format changed, and nothing is guessed."""


class RsidTooWide(DbsnpError):
    """An rs number past `RSID_MAX`: the width ADR 0110 chose no longer holds it."""


class UnreadableDbsnpRsids(DbsnpError):
    """A derived table that is missing a file, of another format, or inconsistent."""


# --- keys ----------------------------------------------------------------------------

#: Each packed field's width in bits. A value that does not fit its field is refused,
#: never masked: a position of 2**32 + 4 would otherwise pack as position 4.
POSITION_BITS: Final = 32
SNV_CODE_BITS: Final = 64 - 36
BASE_BITS: Final = 2

#: The contig code of each CPRA label: only GRCh38's 25 primary contigs form a CPRA.
CODE_OF_LABEL: Final[dict[str, int]] = {
    label: chromosome_rank(label) for label in PRIMARY_ACCESSIONS.values()
}
LABEL_OF_CODE: Final[dict[int, str]] = {code: label for label, code in CODE_OF_LABEL.items()}


def _fitted(values: npt.ArrayLike, bits: int, field_name: str) -> npt.NDArray[np.uint64]:
    """``values`` as uint64, refused (`DbsnpError`) unless each fits ``bits`` bits."""
    signed = np.asarray(values, dtype=np.int64)
    if signed.size and (int(signed.min()) < 0 or int(signed.max()) >= 1 << bits):
        raise DbsnpError(f"a {field_name} outside 0..2**{bits} - 1 does not fit its key field")
    return signed.astype(np.uint64)


def snv_keys(
    code: npt.ArrayLike, pos: npt.ArrayLike, ref: npt.ArrayLike, alt: npt.ArrayLike
) -> npt.NDArray[np.uint64]:
    """The SNV key of each (contig code, position, REF code, ALT code); a value that does
    not fit its field is refused."""
    c = _fitted(code, SNV_CODE_BITS, "contig code")
    p = _fitted(pos, POSITION_BITS, "position")
    r, a = (_fitted(v, BASE_BITS, "base code") for v in (ref, alt))
    keys: npt.NDArray[np.uint64] = (
        (c << np.uint64(36)) | (p << np.uint64(4)) | (r << np.uint64(2)) | a
    )
    return keys


def site_keys(code: npt.ArrayLike, pos: npt.ArrayLike) -> npt.NDArray[np.uint64]:
    """The site key of each (contig code, position); a value that does not fit its field
    is refused."""
    c = _fitted(code, 64 - POSITION_BITS, "contig code")
    p = _fitted(pos, POSITION_BITS, "position")
    return (c << np.uint64(POSITION_BITS)) | p


def _snv_key_sites(
    keys: npt.NDArray[np.uint64],
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
    """The (contig code, position) each SNV key encodes (`snv_keys`)."""
    return keys >> np.uint64(36), (keys >> np.uint64(4)) & np.uint64(0xFFFFFFFF)


def _site_key_sites(
    keys: npt.NDArray[np.uint64],
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
    """The (contig code, position) each site key encodes (`site_keys`)."""
    return keys >> np.uint64(POSITION_BITS), keys & np.uint64(0xFFFFFFFF)


def alleles_key(ref: str, alt: str) -> bytes:
    """The ``REF:ALT`` bytes a CPRA that is not an SNV is keyed by at its site: the one
    encoder the derivation writes and the lookup searches with. ``:`` sorts before every
    base, so these bytes sort as (REF, ALT) does."""
    return f"{ref}:{alt}".encode("ascii")


def split_cpra(cpra: str) -> tuple[int, int, str, str]:
    """``(contig code, position, REF, ALT)`` of a CPRA; `DbsnpError` if it is not one: a
    contig off the 25 primary labels, a position that is not a decimal of at least 1
    without a leading zero, or one past the key's field, or an allele not A/C/G/T."""
    fields = cpra.split(":")
    if len(fields) != 4:
        raise DbsnpError(f"{cpra!r} is not a CPRA, chrom:pos:REF:ALT")
    chrom, pos, ref, alt = fields
    if chrom not in CODE_OF_LABEL:
        raise DbsnpError(f"{cpra!r}: contig {chrom!r} is not a primary CPRA label")
    for allele in (ref, alt):
        if not allele or not set(allele) <= VALID_BASES:
            raise DbsnpError(f"{cpra!r}: allele {allele!r} is not A/C/G/T")
    return CODE_OF_LABEL[chrom], _cpra_position(cpra, pos), ref, alt


def _cpra_position(cpra: str, pos: str) -> int:
    """A CPRA's position: a decimal of at least 1, no leading zero, that fits its field."""
    if not (pos.isascii() and pos.isdigit()) or pos[0] == "0":
        raise DbsnpError(f"{cpra!r}: position {pos!r} is not a decimal of at least 1")
    if int(pos) >= 1 << POSITION_BITS:
        raise DbsnpError(f"{cpra!r}: position {pos} does not fit a {POSITION_BITS}-bit key")
    return int(pos)


def cpra_of_snv_key(key: int) -> str:
    """The CPRA an SNV key encodes, spelt by ogquery's `format_cpra`."""
    code, pos = (int(v[0]) for v in _snv_key_sites(np.array([key], dtype=np.uint64)))
    return format_cpra(LABEL_OF_CODE[code], pos, "ACGT"[(key >> 2) & 3], "ACGT"[key & 3])


def dbsnp_spelling(label: str, pos: int, ref: str, alt: str) -> str:
    """How dbSNP's VCF spells a row, ``label:POS:REF:ALT`` as the record gives it, for the
    lists of rows not formed or respelt. It is not a CPRA, and nothing joins on it: the
    row's CPRA, where it has one, is ogquery's (`format_cpra`)."""
    return f"{label}:{pos}:{ref}:{alt}"


#: More digits than any rsid has (an unsigned 64-bit integer's 20): an ``rsN`` with more
#: is no rs identifier, and is never handed to `int`, which refuses past 4,300 digits.
RS_DIGITS_MAX: Final = 20


def parse_rsid(identifier: str) -> int:
    """The rs number of dbSNP's ``rsN``, refused (`MalformedDbsnpRecord`, `RsidTooWide`)
    unless it is one rs identifier that `RSID_DTYPE` holds. N is ASCII digits alone, at
    most `RS_DIGITS_MAX` of them: `int` reads other scripts' digits too, so Arabic-Indic
    one-two would be rs12."""
    digits = identifier[2:]
    if (
        not identifier.startswith("rs") or not (digits.isascii() and digits.isdigit())
        or digits[0] == "0" or len(digits) > RS_DIGITS_MAX
    ):
        raise MalformedDbsnpRecord(f"{identifier!r} is not one rs identifier, rsN")
    rsid = int(digits)
    if rsid > RSID_MAX:
        raise RsidTooWide(f"rs{rsid} is wider than {RSID_DTYPE} holds (at most {RSID_MAX})")
    return rsid


# --- the counts ----------------------------------------------------------------------


@dataclass
class Tally:
    """Counts by name, with the first `EXAMPLES` examples of each."""

    counts: Counter[str] = field(default_factory=Counter)
    examples: dict[str, list[Any]] = field(default_factory=lambda: defaultdict(list))

    def add(self, name: str, example: Any = None, n: int = 1) -> None:
        self.counts[name] += n
        if example is not None and len(self.examples[name]) < EXAMPLES:
            self.examples[name].append(example)

    def update(self, other: Tally) -> None:
        for name, n in other.counts.items():
            self.counts[name] += n
        for name, items in other.examples.items():
            room = EXAMPLES - len(self.examples[name])
            self.examples[name].extend(items[: max(room, 0)])

    def as_dict(self) -> dict[str, Any]:
        return {
            "counts": dict(sorted(self.counts.items())),
            "examples": {k: v for k, v in sorted(self.examples.items()) if v},
        }


# --- one contig ----------------------------------------------------------------------


@dataclass
class ContigTable:
    """One contig's CPRA → rsid rows, sorted and without disputes, and what was left out."""

    label: str
    snv_key: npt.NDArray[np.uint64]
    snv_rsid: npt.NDArray[np.uint32]
    other_site: npt.NDArray[np.uint64]
    other_alleles: list[bytes]
    other_rsid: npt.NDArray[np.uint32]
    seen_rsids: npt.NDArray[np.uint32]
    tally: Tally
    disputes: list[str]
    not_formed: list[str]
    respelt: list[str]
    build_max_rsid: dict[str, int]


def _malformed(ref: str, alt: str) -> str | None:
    """Why a dbSNP (REF, ALT) pair cannot be a CPRA's alleles, or None if it can be."""
    if alt == ".":
        return "alt_missing"
    if not set(ref) <= VALID_BASES or not set(alt) <= VALID_BASES:
        return "allele_not_acgt"
    if ref == alt:
        return "alleles_equal"
    return None


_SNV_DTYPES: Final[dict[str, str]] = {"pos": "q", "ref": "B", "alt": "B", "rsid": "I"}


def _snv_columns() -> dict[str, array[int]]:
    return {name: array(code) for name, code in _SNV_DTYPES.items()}


def _append_snv(columns: dict[str, array[int]], pos: int, ref: str, alt: str, rsid: int) -> None:
    columns["pos"].append(pos)
    columns["ref"].append(BASE_CODE[ref])
    columns["alt"].append(BASE_CODE[alt])
    columns["rsid"].append(rsid)


class _ContigReader:
    """Accumulates one contig's dbSNP records, then forms and sorts their CPRAs."""

    def __init__(self, label: str, genome: ByteGenome) -> None:
        self.label = label
        self.code = chromosome_rank(label)
        self.genome = genome
        self.tally = Tally()
        # Compact columns: a contig holds up to ~120 M rows, which lists of ints would
        # hold at ~36 bytes a value.
        self.snv = _snv_columns()
        self.formed_snv = _snv_columns()
        self.others: list[tuple[int, str, str, int, bool]] = []
        self.formed_other: list[tuple[int, bytes, int]] = []
        self.seen = array("I")
        self.not_formed: list[str] = []
        self.respelt: list[str] = []
        self.disputes: list[str] = []
        self.build_max: dict[str, int] = {}
        self._ok_snvs = np.zeros(0, dtype=bool)
        self._to_cpra = lru_cache(maxsize=1 << 16)(self._form)

    def _form(self, pos: int, ref: str, alt: str) -> CpraResult:
        """`to_cpra` with dbSNP's REF declared; memoised, for a row a record repeats."""
        return to_cpra(self.label, pos, ref, alt, sequence=self.genome, declared_ref="a1")

    def add(self, line: str) -> None:
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 5 or not fields[0].isdigit():
            raise MalformedDbsnpRecord(f"{self.label}: unreadable record {line!r}")
        pos_text, identifier, ref, alt_field, build = fields
        rsid, pos = parse_rsid(identifier), int(pos_text)
        self.seen.append(rsid)
        if rsid > self.build_max.get(build, 0):
            self.build_max[build] = rsid
        self.tally.add("records")
        alts = alt_field.split(",")
        for alt in alts:
            self._allele(pos, ref, alt, rsid, len(alts) > 1)

    def _allele(self, pos: int, ref: str, alt: str, rsid: int, multi: bool) -> None:
        self.tally.add("rows")
        problem = _malformed(ref, alt)
        if problem is not None:
            self._not_formed(problem, pos, ref, alt, rsid)
        elif len(ref) == 1 and len(alt) == 1:
            _append_snv(self.snv, pos, ref, alt, rsid)
        else:
            self.others.append((pos, ref, alt, rsid, multi))

    def _not_formed(self, status: str, pos: int, ref: str, alt: str, rsid: int) -> None:
        spelling = dbsnp_spelling(self.label, pos, ref, alt)
        self.tally.add(f"not_formed.{status}", [spelling, f"rs{rsid}"])
        self.not_formed.append(f"{status}\t{spelling}\trs{rsid}")

    def finish(self) -> ContigTable:
        self._settle_snvs()
        self._settle_others()
        snv_key, snv_rsid = self._collapse_snvs()
        site, alleles, other_rsid = self._collapse_others()
        return ContigTable(
            self.label,
            snv_key,
            snv_rsid,
            site,
            alleles,
            other_rsid,
            np.frombuffer(self.seen, dtype=RSID_DTYPE),
            self.tally,
            self.disputes,
            self.not_formed,
            self.respelt,
            self.build_max,
        )

    def _settle_snvs(self) -> None:
        """Each SNV's verdict with dbSNP's REF declared, from ogquery's `to_cpra_snvs`,
        which gives row for row `to_cpra`'s answer; `_SNV_CHUNK` rows a call."""
        pos = np.frombuffer(self.snv["pos"], dtype=np.int64)
        ref = np.frombuffer(self.snv["ref"], dtype=np.uint8)
        alt_codes = np.frombuffer(self.snv["alt"], dtype=np.uint8)
        status = np.empty(len(pos), dtype=object)
        for start in range(0, len(pos), _SNV_CHUNK):
            end = start + _SNV_CHUNK
            answer = to_cpra_snvs(
                self.label,
                pos[start:end],
                _ASCII_BASES[ref[start:end]],
                _ASCII_BASES[alt_codes[start:end]],
                np.full(len(pos[start:end]), DECLARED_REF_CODES["a1"], dtype=np.uint8),
                genome=self.genome,
            )
            status[start:end] = answer.status
        ok = status == CpraStatus.OK
        self.tally.add(f"status.{CpraStatus.OK}", n=int(ok.sum()))
        for i in np.flatnonzero(~ok).tolist():
            alt = self.snv["alt"][i]
            self._not_formed(
                str(status[i]), int(pos[i]), "ACGT"[ref[i]], "ACGT"[alt], self.snv["rsid"][i]
            )
        self._ok_snvs = ok

    def _settle_others(self) -> None:
        """Every row that is not a plain SNV, through `to_cpra`, once per distinct row."""
        for pos, ref, alt, rsid, multi in self.others:
            result = self._to_cpra(pos, ref, alt)
            if result.status is not CpraStatus.OK:
                self._not_formed(str(result.status), pos, ref, alt, rsid)
                continue
            self.tally.add(f"status.{CpraStatus.OK}")
            self._note_respelling(pos, ref, alt, rsid, multi, result)
            assert result.pos is not None and result.ref is not None and result.alt is not None
            self._keep_formed(result.pos, result.ref, result.alt, rsid)

    def _note_respelling(
        self, pos: int, ref: str, alt: str, rsid: int, multi: bool, result: CpraResult
    ) -> None:
        """Count a row `to_cpra` respelt, by why: a multi-allelic record's shared padding
        trimmed (expected of a split), a biallelic record trimmed, or an indel shifted."""
        if (result.pos, result.ref, result.alt) == (pos, ref, alt):
            return
        if (result.pos, result.ref, result.alt) != trim_alleles(pos, ref, alt):
            kind = "shifted"
        else:
            kind = "split_trimmed" if multi else "trimmed"
        spelling = dbsnp_spelling(self.label, pos, ref, alt)
        self.tally.add(f"respelt.{kind}", [spelling, result.cpra, f"rs{rsid}"])
        self.respelt.append(f"{kind}\t{spelling}\t{result.cpra}\trs{rsid}")

    def _keep_formed(self, pos: int, ref: str, alt: str, rsid: int) -> None:
        if len(ref) == 1 and len(alt) == 1:
            _append_snv(self.formed_snv, pos, ref, alt, rsid)
        else:
            self.formed_other.append((pos, alleles_key(ref, alt), rsid))

    def _collapse_snvs(self) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32]]:
        ok = self._ok_snvs
        columns = {
            name: np.concatenate(
                [
                    np.frombuffer(self.snv[name], dtype=np.dtype(dtype))[ok].astype(np.int64),
                    np.frombuffer(self.formed_snv[name], dtype=np.dtype(dtype)).astype(np.int64),
                ]
            )
            for name, dtype in _SNV_DTYPES.items()
        }
        keys = snv_keys(self.code, columns["pos"], columns["ref"], columns["alt"])
        keys, rsids, disputed = collapse(keys, columns["rsid"].astype(RSID_DTYPE), self.tally)
        for key, names in disputed:
            self._dispute(cpra_of_snv_key(key), names)
        return keys, rsids

    def _dispute(self, cpra: str, names: list[int]) -> None:
        """List a disputed CPRA with its rsids (sorted) and the one chosen, the lowest, and
        count it resolved and the others dropped."""
        line = f"{cpra}\t{','.join(f'rs{r}' for r in names)}\trs{names[0]}"
        self.disputes.append(line)
        self.tally.add("disputes.resolved", line.split("\t"))
        self.tally.add("disputes.rsids_dropped", n=len(names) - 1)

    def _collapse_others(
        self,
    ) -> tuple[npt.NDArray[np.uint64], list[bytes], npt.NDArray[np.uint32]]:
        rows = sorted(self.formed_other)
        positions: list[int] = []
        alleles: list[bytes] = []
        rsids: list[int] = []
        for (pos, pair), group in groupby(rows, key=lambda row: (row[0], row[1])):
            names = sorted({row[2] for row in group})
            if len(names) > 1:
                ref, alt = pair.decode("ascii").split(":")
                self._dispute(format_cpra(self.label, pos, ref, alt), names)
            positions.append(pos)
            alleles.append(pair)
            rsids.append(names[0])
        self.tally.add("duplicates_collapsed", n=len(rows) - len(set(rows)))
        return (
            site_keys(np.full(len(positions), self.code), np.asarray(positions, np.int64)),
            alleles,
            np.asarray(rsids, dtype=RSID_DTYPE),
        )


def collapse(
    keys: npt.NDArray[np.uint64], rsids: npt.NDArray[np.uint32], tally: Tally
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint32], list[tuple[int, list[int]]]]:
    """``keys`` sorted, one row per key: a key given one rsid more than once keeps one row
    (counted `duplicates_collapsed`), and a key given two or more rsids (a dispute) is
    named by the lowest and returned with all its rsids, sorted (ADR 0110 §1). The rule is
    per key: an rsid dropped at one key still names another it alone is given."""
    order = np.lexsort((rsids, keys))
    keys, rsids = keys[order], rsids[order]
    distinct = np.ones(len(keys), dtype=bool)
    distinct[1:] = (keys[1:] != keys[:-1]) | (rsids[1:] != rsids[:-1])
    tally.add("duplicates_collapsed", n=int(len(keys) - distinct.sum()))
    keys, rsids = keys[distinct], rsids[distinct]
    first = np.ones(len(keys), dtype=bool)
    first[1:] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, len(keys)))
    disputed = [
        (int(keys[s]), rsids[s : s + c].tolist())
        for s, c in zip(starts, counts, strict=True)
        if c > 1
    ]
    # Rows of one key are sorted by rsid, so each key's first row holds its lowest.
    return keys[starts], rsids[starts], disputed


def derive_contig(label: str, lines: Iterable[str], genome: ByteGenome) -> ContigTable:
    """One primary contig's table, from `bcftools query` lines in `QUERY_FORMAT`."""
    reader = _ContigReader(label, genome)
    for line in lines:
        reader.add(line)
    return reader.finish()


def _bcftools() -> str:
    path = shutil.which("bcftools")
    if path is None:
        raise DbsnpError("bcftools is not on PATH; the dev environment provides it")
    return path


def bcftools_query(vcf: Path, regions: str, query_format: str) -> Iterator[str]:
    """``vcf``'s records in ``regions`` (bcftools' ``-r``), as `bcftools query` prints
    ``query_format``, exit-checked: a failed query raises rather than end a short stream.

    Its stderr goes to a temporary file, as the GWAS-VCF reader's streamer sends it, so a
    query that writes more diagnostics than a pipe holds cannot stall while its stdout
    is read."""
    command = [_bcftools(), "query", "-r", regions, "-f", query_format, str(vcf)]
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errors:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1 << 20
        ) as process:
            assert process.stdout is not None
            yield from process.stdout
            returncode = process.wait()
        if returncode != 0:
            errors.seek(0)
            message = errors.read().strip() or "no diagnostic"
            raise DbsnpError(f"bcftools query on {vcf} ({regions[:80]}) failed: {message}")


def contig_lines(vcf: Path, accession: str) -> Iterator[str]:
    """``vcf``'s records on ``accession``, as `bcftools query` prints `QUERY_FORMAT`."""
    yield from bcftools_query(vcf, accession, QUERY_FORMAT)


def index_contigs(vcf: Path) -> list[str]:
    """Every contig ``vcf``'s index holds records on, in the index's order, as htslib's
    ``tabix -l`` lists them (it ships beside bcftools)."""
    tabix = shutil.which("tabix")
    if tabix is None:
        raise DbsnpError("tabix is not on PATH; the dev environment provides it with bcftools")
    result = subprocess.run([tabix, "-l", str(vcf)], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        message = result.stderr.strip() or "no diagnostic"
        raise DbsnpError(f"{vcf}: no readable tabix index: {message}")
    return result.stdout.split()


def count_excluded_records(vcf: Path) -> dict[str, int]:
    """How many records ``vcf`` holds on each contig that is not primary: every one is
    dropped, so the count is persisted, not left to be worked out from outside."""
    others = [c for c in index_contigs(vcf) if c not in PRIMARY_ACCESSIONS]
    counts: dict[str, int] = dict.fromkeys(others, 0)
    if others:
        for line in bcftools_query(vcf, ",".join(others), "%CHROM\\n"):
            counts[line.rstrip("\n")] += 1
    return counts


# --- the merged rsids ----------------------------------------------------------------


def read_merge_links(
    lines: Iterable[str],
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint32], Tally]:
    """Every merge dbSNP's `refsnp-merged.json` records, as (merged, target) rs numbers.

    A record's ``refsnp_id`` merged into its ``merged_snapshot_data.merged_into``, and each
    of its ``dbsnp1_merges`` merged into it. A record naming other than one target
    (``refused.targets_not_one``), or naming rs0, which is no rsid (``refused.target_zero``),
    is refused: its link points at 0, which `resolve_merges` refuses, with every chain
    through it."""
    merged: list[int] = []
    target: list[int] = []
    tally = Tally()
    for line in lines:
        record = json.loads(line)
        rsid = int(record["refsnp_id"])
        into = record["merged_snapshot_data"]["merged_into"]
        tally.add("records")
        if len(into) != 1:
            tally.add("refused.targets_not_one", [f"rs{rsid}", into])
        elif int(into[0]) == 0:
            tally.add("refused.target_zero", [f"rs{rsid}", into])
        merged.append(rsid)
        target.append(int(into[0]) if len(into) == 1 else 0)
        for older in record.get("dbsnp1_merges", []):
            tally.add("dbsnp1_merges")
            merged.append(int(older["merged_rsid"]))
            target.append(rsid)
    for value in (max(merged, default=0), max(target, default=0)):
        if value > RSID_MAX:
            raise RsidTooWide(f"merged history names rs{value}, past {RSID_MAX}")
    return np.asarray(merged, RSID_DTYPE), np.asarray(target, RSID_DTYPE), tally


def resolve_merges(
    merged: npt.NDArray[np.uint32], target: npt.NDArray[np.uint32], tally: Tally
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint32]]:
    """Each merged rsid's current rsid, sorted by merged: a chain ``a → b → c`` gives
    ``a → c`` and ``b → c``, so an alias is one search (ADR 0110). A chain of any length
    is followed to its end.

    Refused, counted under ``refused.*`` and left out: a merged rsid recorded with two
    different targets (``branched``), a chain reaching a refused rsid (``via_refused``),
    and one on a cycle or leading into one (``cycle``), which never ends."""
    order = np.lexsort((target, merged))
    merged, target = merged[order], target[order]
    first = np.ones(len(merged), dtype=bool)
    first[1:] = merged[1:] != merged[:-1]
    keep = first | (target != np.roll(target, 1))
    merged, target = merged[keep], target[keep]
    repeat = np.zeros(len(merged), dtype=bool)
    repeat[1:] = merged[1:] == merged[:-1]
    branched = np.isin(merged, merged[repeat])
    tally.add("refused.branched", n=int(np.unique(merged[branched]).size))
    merged, target = merged[~repeat], np.where(branched[~repeat], 0, target[~repeat])
    refused_at_start = target == 0
    current, state, hops = follow_chains(merged, target)
    tally.add("chains_followed", n=int(((state == _ENDED) & (hops > 1)).sum()))
    tally.add("refused.cycle", n=int((state == _CYCLE).sum()))
    tally.add("refused.via_refused", n=int(((state == _REFUSED) & ~refused_at_start).sum()))
    good = state == _ENDED
    return merged[good], current[good].astype(RSID_DTYPE)


_ENDED, _REFUSED, _CYCLE = 1, 2, 3


def follow_chains(
    merged: npt.NDArray[np.uint32], target: npt.NDArray[np.uint32]
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.int8], npt.NDArray[np.int64]]:
    """Each link (``merged`` strictly rising, one ``target`` each, 0 for a refused link)
    followed to where its chain ends: (the rsid it ends at, its state, its links).

    A link is settled when its target is: one whose target is not itself merged ends
    there, one whose target is 0 is refused, and each pass then settles every link whose
    target's link was settled the pass before. Every chain that ends is settled by the
    pass its length names, so when a pass settles nothing, every link left is on a cycle
    or leads into one (``_CYCLE``); no length is capped."""
    count = len(merged)
    state = np.zeros(count, dtype=np.int8)
    current = target.copy()
    hops = np.ones(count, dtype=np.int64)
    onward = _member(target, merged)
    state[target == 0] = _REFUSED
    state[(target != 0) & ~onward] = _ENDED
    pending = np.flatnonzero(state == 0)
    successor = np.searchsorted(merged, target[pending])
    while len(pending):
        settled = state[successor] != 0
        if not settled.any():
            state[pending] = _CYCLE
            break
        rows, via = pending[settled], successor[settled]
        state[rows] = state[via]
        current[rows] = current[via]
        hops[rows] = hops[via] + 1
        pending, successor = pending[~settled], successor[~settled]
    return current, state, hops


def keep_resolvable_merges(
    merged: npt.NDArray[np.uint32],
    current: npt.NDArray[np.uint32],
    *,
    live: npt.NDArray[np.uint32],
    named: npt.NDArray[np.uint32],
    tally: Tally,
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint32]]:
    """The pairs an alias index can use: a merged rsid that is itself live in dbSNP's VCF
    (``live``, sorted) is a name, not an alias (``dropped.merged_rsid_live``), and a
    current rsid the CPRA table does not give (``named``, sorted) finds no variant
    (``dropped.current_not_named``)."""
    is_live = _member(merged, live)
    tally.add("dropped.merged_rsid_live", n=int(is_live.sum()))
    not_named = ~is_live & ~_member(current, named)
    tally.add("dropped.current_not_named", n=int(not_named.sum()))
    keep = ~is_live & ~not_named
    return merged[keep], current[keep]


def _member(values: npt.NDArray[Any], sorted_set: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    if not len(sorted_set):
        return np.zeros(len(values), dtype=bool)
    at = np.minimum(np.searchsorted(sorted_set, values), len(sorted_set) - 1)
    return np.asarray(sorted_set[at] == values)


# --- a Store's indexes ---------------------------------------------------------------


def rsid_index(
    rsids: npt.NDArray[np.uint32], named: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.int32]]:
    """A Store's integer rsid index (spec §4.0): the rsid of every named row, sorted, and
    each one's row (int32, as the CPRA sidecar's order is); rows of one rsid in row order."""
    if len(named) > np.iinfo(np.int32).max:
        raise DbsnpError(f"{len(named)} rows: an rsid index row is an int32")
    rows = np.flatnonzero(named).astype(np.int32)
    values = rsids[rows].astype(RSID_DTYPE)
    order = np.argsort(values, kind="stable")
    return values[order], rows[order]


def alias_index(
    merged: npt.NDArray[np.uint32],
    current: npt.NDArray[np.uint32],
    store_rsids: npt.NDArray[np.uint32],
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint32]]:
    """A Store's alias index (spec §4.0): dbSNP's merged → current pairs whose current rsid
    names a row of the Store (``store_rsids``, sorted), sorted by merged."""
    keep = _member(current, store_rsids)
    return merged[keep], current[keep]


# --- reading the derived table -------------------------------------------------------


@dataclass(frozen=True)
class RsidLookup:
    """dbSNP's rsid for each CPRA asked: ``rsid[i]`` holds a name exactly where
    ``named[i]``; elsewhere it is 0, which names nothing. ``disputed[i]`` marks a CPRA
    dbSNP gives several current rsids, named by the lowest of them (ADR 0110 §1): every
    disputed CPRA is named."""

    rsid: npt.NDArray[np.uint32]
    named: npt.NDArray[np.bool_]
    disputed: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class NamesAt:
    """`DbsnpRsids.names_at`'s answer: dbSNP's name for each CPRA asked (``found``), the
    rsid each asked rsid was merged into (``merged``, none for one never merged), and the
    rsids each disputed CPRA's dispute lists (``listed``)."""

    cpras: Sequence[str]
    found: RsidLookup
    merged: Mapping[int, int]
    listed: Mapping[str, frozenset[int]]

    def current(self, number: int) -> int:
        """``number``'s current rsid: the one it was merged into, else itself."""
        return self.merged.get(number, number)

    def is_dbsnps(self, i: int, number: int, *, alias_of_listed: bool) -> bool:
        """Whether ``number`` is dbSNP's for the ``i``-th CPRA asked (ADR 0110 §1): the
        rsid dbSNP names it by, one merged into that, or one its dispute lists there. With
        ``alias_of_listed``, one merged into a listed rsid is too; a rule that keeps a row
        only on dbSNP's word (#542) asks without it, one that drops a row only on it (#543)
        with it."""
        if not self.found.named[i]:
            return False
        if int(self.found.rsid[i]) in (number, self.current(number)):
            return True
        listed = self.listed.get(self.cpras[i], frozenset())
        return number in listed or (alias_of_listed and self.current(number) in listed)


#: Each key a verified table's receipt holds for every file, and its JSON type (#536).
RECEIPT_KEYS: Final[tuple[tuple[str, type], ...]] = (("bytes", int), ("mtime_ns", int),
                                                     ("sha256", str))


def receipt_problems(root: Path, provenance: dict[str, Any], *, strict: bool) -> list[str]:
    """How the files under ``root`` differ from the receipt in ``provenance["outputs"]``
    (size and mtime in ns), the one comparison every path makes (#536).

    ``strict`` (a table with ``order_verified``) also requires every file the reader
    consumes to have a receipt, and every receipt to hold all of `RECEIPT_KEYS`; otherwise
    a key a legacy receipt lacks is not compared. An edit that kept size and mtime is not
    found here: `validate_reference` hashes."""
    outputs = provenance.get("outputs")
    if not isinstance(outputs, dict):
        return [f"{PROVENANCE} records no outputs"]
    names = {*outputs, *((*TABLE_DTYPES, DISPUTES) if strict else ())}
    return [
        problem for name in sorted(names)
        for problem in _file_receipt_problems(root, name, outputs.get(name), strict)
    ]


def _file_receipt_problems(root: Path, name: str, entry: object, strict: bool) -> list[str]:
    """How one file under ``root`` differs from its receipt ``entry``."""
    if not isinstance(entry, dict):
        return [f"{name} has no receipt"]
    missing = [f"{name} receipt lacks {key}" for key, kind in RECEIPT_KEYS
               if strict and type(entry.get(key)) is not kind]
    return [*missing, *_stat_problems(root / name, name, entry)]


def _stat_problems(file: Path, name: str, entry: dict[str, Any]) -> list[str]:
    try:
        stat = file.stat()
    except OSError as exc:
        return [f"{name} is unreadable: {exc}"]
    return [
        f"{name} {label} is {found}, derivation recorded {entry[key]}"
        for label, key, found in (("size", "bytes", stat.st_size),
                                  ("mtime_ns", "mtime_ns", stat.st_mtime_ns))
        if key in entry and found != entry[key]
    ]


def receipt_refusal(root: Path, problems: list[str]) -> UnreadableDbsnpRsids:
    """The refusal naming the first of ``problems`` from `receipt_problems`."""
    return UnreadableDbsnpRsids(
        f"{root}: {problems[0]}: the table differs from the receipt derivation recorded "
        "(changed after derivation, copied without its mtimes, or an incomplete receipt). "
        "Restore it, or derive the table again"
    )


class DbsnpRsids:
    """A derived CPRA → rsid table, memory-mapped read-only (`derive_dbsnp_rsids` writes it)."""

    def __init__(self, path: Path, *, recheck: bool = False) -> None:
        """Open the table. One derived with `order_verified` is trusted for its order once
        every file's recorded size and mtime match; an older one is scanned in full, with a
        warning. ``recheck`` scans in full whatever the provenance says, and leaves the
        receipt to the caller (`validate_reference` reports it with every other finding)."""
        self.path = path
        try:
            self.provenance: dict[str, Any] = json.loads((path / PROVENANCE).read_text())
        except (OSError, ValueError) as exc:
            raise UnreadableDbsnpRsids(f"{path}: no readable {PROVENANCE}: {exc}") from exc
        self._check_format()
        self.verified = ORDER_VERIFIED in self.provenance
        if self.verified and not recheck:  # before any file is read
            problems = receipt_problems(path, self.provenance, strict=True)
            if problems:
                raise receipt_refusal(path, problems)
        self.snv_key = self._load(SNV_KEY)
        self.snv_rsid = self._load(SNV_RSID)
        self.other_site = self._load(OTHER_SITE)
        self.other_alleles_utf8 = self._load(OTHER_ALLELES_UTF8)
        self.other_alleles_offsets = self._load(OTHER_ALLELES_OFFSETS)
        self.other_rsid = self._load(OTHER_RSID)
        self.merged_rsid = self._load(MERGED_RSID)
        self.merged_current_rsid = self._load(MERGED_CURRENT_RSID)
        self._check_lengths()
        if not self.verified:
            warnings.warn(
                f"{path}: this dbSNP table records no order_verified, so its order is "
                "scanned in full on every open (about 18 s) and its files hashed by every "
                "checkpoint. Derive it again with this engine (derive-dbsnp-rsids)",
                stacklevel=2,
            )
        if recheck or not self.verified:
            self._check_order()
        self.disputes, self._listed = self._read_disputes()
        self._listed_checked = False
        self._listed_by_rsid: dict[int, set[Placement]] | None = None

    def _check_format(self) -> None:
        """Refuse a table of another format, or of a version other than the integer
        `FORMAT_VERSION`, naming the version found: a version-1 table withheld disputes."""
        kind = self.provenance.get("format")
        if kind != FORMAT_NAME:
            raise UnreadableDbsnpRsids(f"{self.path}: format {kind!r}, not {FORMAT_NAME!r}")
        if "format_version" not in self.provenance:
            raise UnreadableDbsnpRsids(
                f"{self.path}: declares no format_version; this engine reads {FORMAT_VERSION}"
            )
        version = self.provenance["format_version"]
        if type(version) is not int or version != FORMAT_VERSION:
            raise UnreadableDbsnpRsids(
                f"{self.path}: {FORMAT_NAME} format_version {version!r}; this engine reads "
                f"{FORMAT_VERSION}. Version 1 withheld a disputed CPRA (ADR 0110 §1): derive "
                "the table again with this engine"
            )

    def _read_disputes(self) -> tuple[dict[str, int], dict[str, frozenset[int]]]:
        """Each disputed CPRA and the rsid chosen for it, and every rsid its line lists,
        refused unless every line lists two or more distinct rsids and names their numeric
        least as the one chosen, and no CPRA is listed twice (ADR 0110 §1)."""
        disputes: dict[str, int] = {}
        listed: dict[str, frozenset[int]] = {}
        with gzip.open(self.path / DISPUTES, "rt", encoding="ascii") as stream:
            for line in stream:
                fields = line.rstrip("\n").split("\t")
                dispute = _dispute_line(fields)
                if dispute is None:
                    raise UnreadableDbsnpRsids(
                        f"{self.path}: {DISPUTES} line {line.rstrip()!r}: a dispute must list "
                        "two or more distinct rsids and name their least as the one chosen "
                        "(ADR 0110 §1)"
                    )
                if fields[0] in disputes:
                    raise UnreadableDbsnpRsids(
                        f"{self.path}: {DISPUTES}: {fields[0]} is listed twice, so which rsid "
                        "names it is not one answer"
                    )
                disputes[fields[0]], listed[fields[0]] = dispute
        return disputes, listed

    def _load(self, name: str) -> npt.NDArray[Any]:
        """``name``, refused unless it is a one-dimensional array of the table's dtype."""
        try:
            array: npt.NDArray[Any] = np.load(self.path / name, mmap_mode="r")
        except (OSError, ValueError) as exc:
            raise UnreadableDbsnpRsids(f"{self.path}: {name} is unreadable: {exc}") from exc
        if array.dtype != TABLE_DTYPES[name] or array.ndim != 1:
            raise UnreadableDbsnpRsids(
                f"{self.path}: {name} is {array.dtype} of {array.ndim} dimensions,"
                f" not one-dimensional {TABLE_DTYPES[name]}"
            )
        return array

    def _check_lengths(self) -> None:
        pairs = (
            (len(self.snv_key), len(self.snv_rsid), SNV_RSID),
            (len(self.other_site), len(self.other_rsid), OTHER_RSID),
            (len(self.other_site) + 1, len(self.other_alleles_offsets), OTHER_ALLELES_OFFSETS),
            (len(self.merged_rsid), len(self.merged_current_rsid), MERGED_CURRENT_RSID),
        )
        for expected, found, name in pairs:
            if expected != found:
                raise UnreadableDbsnpRsids(f"{self.path}: {name} has {found} rows, not {expected}")
        offsets = self.other_alleles_offsets
        if int(offsets[0]) != 0 or int(offsets[-1]) != len(self.other_alleles_utf8):
            raise UnreadableDbsnpRsids(
                f"{self.path}: {OTHER_ALLELES_OFFSETS} does not span {OTHER_ALLELES_UTF8}"
            )

    def _check_order(self) -> None:
        """Refuse a table a binary search would silently miss rows of: keys that do not
        rise strictly, offsets that fall, or an rsid of 0, which names nothing."""
        problem = table_order_problem(
            self.snv_key,
            self.other_site,
            self.other_alleles_utf8,
            self.other_alleles_offsets,
            self.merged_rsid,
        )
        for name, values in (
            (SNV_RSID, self.snv_rsid),
            (OTHER_RSID, self.other_rsid),
            (MERGED_RSID, self.merged_rsid),
            (MERGED_CURRENT_RSID, self.merged_current_rsid),
        ):
            if len(values) and int(values.min()) == 0:
                problem = problem or f"{name} holds rs0, which names nothing"
        if problem is not None:
            raise UnreadableDbsnpRsids(f"{self.path}: {problem}")

    def lookup(self, cpras: Sequence[str]) -> RsidLookup:
        """dbSNP's rsid for each CPRA, joined exactly on its key."""
        rsid = np.zeros(len(cpras), dtype=RSID_DTYPE)
        named = np.zeros(len(cpras), dtype=bool)
        split = [split_cpra(c) for c in cpras]
        snv = np.array([len(r) == 1 and len(a) == 1 for _, _, r, a in split], dtype=bool)
        for which, find in (
            (np.flatnonzero(snv), self._find_snvs),
            (np.flatnonzero(~snv), self._find_others),
        ):
            hits, values = find([split[i] for i in which.tolist()])
            named[which[hits]] = True
            rsid[which[hits]] = values
        return RsidLookup(rsid, named, self._disputed(cpras, rsid, named))

    def _disputed(
        self, cpras: Sequence[str], rsid: npt.NDArray[np.uint32], named: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.bool_]:
        """Which of ``cpras`` are disputed, refused unless the table holds each one's
        chosen rsid for it, and no other (ADR 0110 §1)."""
        chosen = np.array([self.disputes.get(c, 0) for c in cpras], dtype=np.int64)
        disputed: npt.NDArray[np.bool_] = chosen != 0
        wrong = np.flatnonzero(disputed & (rsid.astype(np.int64) != chosen))
        if len(wrong):
            at = int(wrong[0])
            held = f"rs{int(rsid[at])}" if named[at] else "none"
            raise UnreadableDbsnpRsids(
                f"{self.path}: {cpras[at]} is listed disputed, named rs{int(chosen[at])}, but "
                f"the table holds {held} for it (ADR 0110 §1)"
            )
        return disputed

    def _find_snvs(
        self, rows: list[tuple[int, int, str, str]]
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.uint32]]:
        """Which of ``rows`` (SNVs) the table holds, and their rsids."""
        if not rows or not len(self.snv_key):
            return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=RSID_DTYPE)
        keys = snv_keys(
            [r[0] for r in rows],
            [r[1] for r in rows],
            [BASE_CODE[r[2]] for r in rows],
            [BASE_CODE[r[3]] for r in rows],
        )
        at = np.minimum(np.searchsorted(self.snv_key, keys), len(self.snv_key) - 1)
        hits = np.flatnonzero(np.asarray(self.snv_key[at]) == keys)
        return hits, np.asarray(self.snv_rsid[at[hits]], dtype=RSID_DTYPE)

    def _find_others(
        self, rows: list[tuple[int, int, str, str]]
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.uint32]]:
        """Which of ``rows`` (not SNVs) the table holds, and their rsids: a site's
        rows are found by one search, then compared on their ``REF:ALT`` bytes."""
        sites = site_keys([r[0] for r in rows], [r[1] for r in rows])
        low = np.searchsorted(self.other_site, sites, side="left").tolist()
        high = np.searchsorted(self.other_site, sites, side="right").tolist()
        hits: list[int] = []
        values: list[int] = []
        for i, (row, start, end) in enumerate(zip(rows, low, high, strict=True)):
            wanted = alleles_key(row[2], row[3])
            found = [j for j in range(start, end) if self._alleles(j) == wanted]
            if found:
                hits.append(i)
                values.append(int(self.other_rsid[found[0]]))
        return np.asarray(hits, dtype=np.intp), np.asarray(values, dtype=RSID_DTYPE)

    def _alleles(self, row: int) -> bytes:
        return alleles_at(self.other_alleles_utf8, self.other_alleles_offsets, row)

    def merged_into(self, rsids: Iterable[int]) -> dict[int, int]:
        """Each of ``rsids`` dbSNP merged into another, with the current rsid it was merged
        into (the table's merged pairs, sorted by the merged rsid); an rsid never merged
        has no entry. An rsid outside the table's `RSID_DTYPE` range was merged into
        nothing: it is never narrowed onto another rsid."""
        wanted = _in_rsid_range({int(rsid) for rsid in rsids}).astype(np.int64)
        merged = self.merged_rsid
        if not len(wanted) or not len(merged):
            return {}
        at = np.minimum(np.searchsorted(merged, wanted), len(merged) - 1)
        hit = np.asarray(merged[at]).astype(np.int64) == wanted
        current = np.asarray(self.merged_current_rsid[at[hit]]).astype(np.int64)
        return dict(zip(wanted[hit].tolist(), current.tolist(), strict=True))

    def names_at(self, cpras: Sequence[str], rsids: Iterable[int]) -> NamesAt:
        """What dbSNP says of ``cpras`` and ``rsids`` at once (`NamesAt`): each CPRA looked
        up exactly (`lookup`), each rsid's merge (`merged_into`), and each disputed CPRA's
        listed rsids (`listed_at`)."""
        found = self.lookup(cpras)
        listed = {cpras[i]: self.listed_at(cpras[i])
                  for i in np.flatnonzero(found.disputed).tolist()}
        return NamesAt(cpras, found, self.merged_into(rsids), listed)

    def listed_at(self, cpra: str) -> frozenset[int]:
        """Every rsid `disputes.tsv.gz` lists at ``cpra``, the one chosen and those dropped
        there (ADR 0110 §1); none where dbSNP does not dispute it. A table that does not
        name some disputed CPRA by its chosen rsid is refused (`_checked_listed`)."""
        return self._checked_listed().get(cpra, frozenset())

    def placements(self, rsids: Iterable[int]) -> dict[int, frozenset[Placement]]:
        """Where dbSNP places each of ``rsids``, as the (contig code, position) of each CPRA
        the table names by it, and of each CPRA `disputes.tsv.gz` lists it at: a name dropped
        at a disputed CPRA is still dbSNP's for it (ADR 0110 §1). An rsid the table places
        nowhere has none. The table is keyed by CPRA, so this reads every rsid it holds
        once (`_rows_naming`): ask for every rsid wanted in one call. An rsid outside the
        table's `RSID_DTYPE` range is in no table, and has none: it is never narrowed onto
        another rsid."""
        asked = {int(rsid) for rsid in rsids}
        found: dict[int, set[Placement]] = {rsid: set() for rsid in asked}
        wanted = _in_rsid_range(asked)
        if len(wanted):
            self._add_placements_of(found, wanted)
        return {rsid: frozenset(places) for rsid, places in found.items()}

    def _add_placements_of(self, found: dict[int, set[Placement]], wanted: np.ndarray) -> None:
        """Add to ``found`` each CPRA the table names by one of ``wanted`` (sorted, of
        `RSID_DTYPE`), in one read of the SNV and of the other rsid column, and each CPRA
        `disputes.tsv.gz` lists one of ``found``'s rsids at."""
        rows = _rows_naming(self.snv_rsid, wanted)
        _add_placements(
            found, np.asarray(self.snv_rsid[rows]),
            *_snv_key_sites(np.asarray(self.snv_key[rows], dtype=np.uint64)),
        )
        rows = _rows_naming(self.other_rsid, wanted)
        _add_placements(
            found, np.asarray(self.other_rsid[rows]),
            *_site_key_sites(np.asarray(self.other_site[rows], dtype=np.uint64)),
        )
        for rsid, places in self._listed_places().items():
            if rsid in found:
                found[rsid] |= places

    def nearest_placements(
        self,
        rsids: Sequence[int],
        chromosomes: Sequence[str],
        positions: Sequence[int],
        *,
        known: dict[int, frozenset[Placement]] | None = None,
    ) -> NearestPlacements:
        """For each ``rsids[i]``, whether dbSNP places it anywhere, and how far its nearest
        placement on ``chromosomes[i]`` (a CPRA's contig label) is from ``positions[i]``
        (`placements`). A merged-away rsid is followed to its current one, and placed where
        either is. ``known`` holds placements already read, and is given those this call
        reads, so a caller asking again reads the table only for rsids it has not asked."""
        if not len(rsids) == len(chromosomes) == len(positions):
            raise ValueError("each rsid needs its own chromosome and position")
        numbers = [int(rsid) for rsid in rsids]
        merged = self.merged_into(numbers)
        read = self._placements_known({*numbers, *merged.values()}, known)
        held = np.zeros(len(numbers), dtype=bool)
        distance = np.full(len(numbers), -1, dtype=np.int64)
        for i, (rsid, label, position) in enumerate(
            zip(numbers, chromosomes, positions, strict=True)
        ):
            places = read[rsid] | read.get(merged.get(rsid, -1), frozenset())
            held[i] = bool(places)
            distance[i] = _nearest(places, _contig_code(label), int(position))
        return NearestPlacements(held, distance)

    def _placements_known(
        self, rsids: set[int], known: dict[int, frozenset[Placement]] | None,
    ) -> dict[int, frozenset[Placement]]:
        """``known`` (or a new map) given the placements of each of ``rsids`` it lacks."""
        read = {} if known is None else known
        missing = rsids - read.keys()
        if missing:
            read.update(self.placements(missing))
        return read

    def _checked_listed(self) -> dict[str, frozenset[int]]:
        """Every disputed CPRA's listed rsids, once each disputed CPRA has been looked up,
        as `lookup` checks one it is asked for. A dispute names an rsid at a CPRA the table
        names by it (ADR 0110 §1): a table that does not name one by its chosen rsid, or
        names it by none, is refused, never read as listing rsids, or placing them, where
        the table holds nothing (#542, #543). Checked once per table opened."""
        if not self._listed_checked:
            self.lookup(list(self._listed))
            self._listed_checked = True
        return self._listed

    def _listed_places(self) -> dict[int, set[Placement]]:
        """Each rsid `disputes.tsv.gz` lists, and the places of the CPRAs it lists it at
        (`_checked_listed`)."""
        if self._listed_by_rsid is None:
            by_rsid: dict[int, set[Placement]] = defaultdict(set)
            for cpra, names in self._checked_listed().items():
                code, position, _ref, _alt = split_cpra(cpra)
                for rsid in names:
                    by_rsid[rsid].add((code, position))
            self._listed_by_rsid = dict(by_rsid)
        return self._listed_by_rsid


#: Where dbSNP places an rsid: a CPRA's contig code (`CODE_OF_LABEL`) and position.
Placement = tuple[int, int]


def _contig_code(label: str) -> int:
    """The contig code of a primary CPRA contig label; any other is refused."""
    code = CODE_OF_LABEL.get(label)
    if code is None:
        raise DbsnpError(f"{label!r} is not a primary CPRA contig label")
    return code


def _nearest(places: frozenset[Placement], code: int, position: int) -> int:
    """How far the nearest of ``places`` on contig ``code`` is from ``position``; -1 where
    none is on it."""
    return min((abs(at - position) for on, at in places if on == code), default=-1)

#: How many of a table's rsids `_rows_naming` reads at a time: 64 MB of uint32.
_SCAN_CHUNK: Final = 1 << 24
#: The low bits of an rsid `_rows_naming` filters on first, through a table of 2**bits
#: flags that fits a core's cache; a value whose flag is set is then searched for.
_SCAN_BUCKET_BITS: Final = 22


@dataclass(frozen=True)
class NearestPlacements:
    """`DbsnpRsids.nearest_placements`' answer: ``held[i]``, whether dbSNP places the i-th
    rsid (or the rsid it was merged into) anywhere, and ``distance[i]``, in bases, from the
    asked position to its nearest placement on the asked contig, -1 where none is on it."""

    held: npt.NDArray[np.bool_]
    distance: npt.NDArray[np.int64]


def _rows_naming(
    values: npt.NDArray[np.uint32], wanted: npt.NDArray[np.uint32]
) -> npt.NDArray[np.intp]:
    """The rows of ``values`` (a table's rsid column) holding any of ``wanted`` (sorted),
    in row order: each chunk is filtered by its values' low bits, and only the values that
    pass are searched for."""
    mask = (1 << _SCAN_BUCKET_BITS) - 1
    flags = np.zeros(1 << _SCAN_BUCKET_BITS, dtype=bool)
    flags[wanted & mask] = True
    hits: list[npt.NDArray[np.intp]] = []
    for start in range(0, len(values), _SCAN_CHUNK):
        chunk = np.asarray(values[start : start + _SCAN_CHUNK])
        maybe = np.flatnonzero(flags[chunk & mask])
        if len(maybe):
            candidates = chunk[maybe]
            at = np.minimum(np.searchsorted(wanted, candidates), len(wanted) - 1)
            hits.append(start + maybe[wanted[at] == candidates])
    return np.concatenate(hits) if hits else np.zeros(0, dtype=np.intp)


def _in_rsid_range(rsids: Iterable[int]) -> npt.NDArray[np.uint32]:
    """``rsids`` a table's `RSID_DTYPE` can hold, sorted and narrowed to it; any other is
    in no table, and is never narrowed onto another rsid (#543)."""
    return np.array(sorted(r for r in rsids if 0 < r <= RSID_MAX), dtype=RSID_DTYPE)


def _add_placements(
    found: dict[int, set[Placement]],
    rsids: npt.NDArray[np.uint32],
    codes: npt.NDArray[np.uint64],
    positions: npt.NDArray[np.uint64],
) -> None:
    for rsid, code, position in zip(
        rsids.tolist(), codes.tolist(), positions.tolist(), strict=True
    ):
        found[rsid].add((code, position))


def _dispute_line(fields: list[str]) -> tuple[int, frozenset[int]] | None:
    """The chosen rs number of a `disputes.tsv.gz` line (CPRA, rsids, chosen) and every
    rs number it lists, or None unless it has those three fields, two or more distinct
    rsids, and the chosen is their least."""
    if len(fields) != 3:
        return None
    try:
        listed = [parse_rsid(name) for name in fields[1].split(",")]
        chosen = parse_rsid(fields[2])
    except DbsnpError:
        return None
    return (chosen, frozenset(listed)) if len(set(listed)) > 1 and chosen == min(listed) else None


def alleles_at(utf8: npt.NDArray[np.uint8], offsets: npt.NDArray[np.uint64], row: int) -> bytes:
    """Row ``row``'s ``REF:ALT`` in a utf8/offsets pair."""
    return bytes(utf8[int(offsets[row]) : int(offsets[row + 1])])


# --- the derivation ------------------------------------------------------------------


@dataclass(frozen=True)
class _ContigJob:
    accession: str
    label: str
    vcf: Path
    genome: Path
    part: Path


def _write_lines(path: Path, lines: Iterable[str]) -> None:
    """``lines`` gzipped with no timestamp or file name in its header, so one input
    derives the same bytes every time."""
    with (
        open(path, "wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as packed,
        io.TextIOWrapper(packed, encoding="ascii") as stream,
    ):
        for line in lines:
            stream.write(line + "\n")


def write_contig_part(table: ContigTable, part: Path) -> dict[str, Any]:
    """One contig's table written under ``part``; returns its counts."""
    part.mkdir(parents=True)
    np.save(part / SNV_KEY, table.snv_key)
    np.save(part / SNV_RSID, table.snv_rsid)
    np.save(part / OTHER_SITE, table.other_site)
    np.save(part / OTHER_RSID, table.other_rsid)
    np.save(part / OTHER_ALLELES_UTF8, np.frombuffer(b"".join(table.other_alleles), np.uint8))
    lengths = np.fromiter((len(a) for a in table.other_alleles), np.uint64)
    offsets = np.concatenate([np.zeros(1, np.uint64), np.cumsum(lengths, dtype=np.uint64)])
    np.save(part / OTHER_ALLELES_OFFSETS, offsets)
    np.save(part / "seen_rsid.npy", sorted_unique([table.seen_rsids]))
    _write_lines(part / DISPUTES, table.disputes)
    _write_lines(part / NOT_FORMED, table.not_formed)
    _write_lines(part / RESPELT, table.respelt)
    return {"label": table.label, "tally": table.tally, "build_max_rsid": table.build_max_rsid}


def _derive_contig_job(job: _ContigJob) -> dict[str, Any]:
    started = time.monotonic()
    with ByteGenome.open(job.genome) as genome:
        table = derive_contig(job.label, contig_lines(job.vcf, job.accession), genome)
    result = write_contig_part(table, job.part)
    result["seconds"] = round(time.monotonic() - started, 1)
    return result


def _merge_job(
    merged_json: Path,
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint32], Tally]:
    with bz2.open(merged_json, "rt", encoding="utf-8") as stream:
        merged, target, tally = read_merge_links(stream)
    current_merged, current = resolve_merges(merged, target, tally)
    return current_merged, current, tally


def file_checksums(path: Path) -> dict[str, Any]:
    """``path``'s size, MD5 and SHA-256, read once."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 24):
            md5.update(chunk)
            sha.update(chunk)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "md5": md5.hexdigest(),
        "sha256": sha.hexdigest(),
    }


def _require_md5(checksums: dict[str, Any]) -> None:
    """Refuse a dbSNP file whose MD5 is not the one NCBI's ``.md5`` beside it gives."""
    beside = Path(checksums["path"] + ".md5")
    if not beside.exists():
        return
    recorded = beside.read_text().split()[0]
    if recorded != checksums["md5"]:
        raise DbsnpError(f"{checksums['path']}: md5 {checksums['md5']}, NCBI's is {recorded}")


def _dbsnp_header(vcf: Path) -> dict[str, str]:
    result = subprocess.run(
        [_bcftools(), "view", "-h", str(vcf)], capture_output=True, text=True, check=True
    )
    wanted = ("dbSNP_BUILD_ID", "reference", "fileDate", "source")
    header = {}
    for line in result.stdout.splitlines():
        name, _, value = line.removeprefix("##").partition("=")
        if name in wanted:
            header[name] = value
    return header


def _concatenate(parts: list[Path], name: str, out: Path) -> int:
    arrays = [np.load(p / name, mmap_mode="r") for p in parts]
    total = sum(len(a) for a in arrays)
    dtype = arrays[0].dtype
    target = np.lib.format.open_memmap(out / name, mode="w+", dtype=dtype, shape=(total,))
    at = 0
    for piece in arrays:
        target[at : at + len(piece)] = piece
        at += len(piece)
    target.flush()
    del target
    return total


def _concatenate_offsets(parts: list[Path], out: Path) -> None:
    pieces, base = [np.zeros(1, dtype=np.uint64)], np.uint64(0)
    for part in parts:
        offsets = np.load(part / OTHER_ALLELES_OFFSETS)
        pieces.append(offsets[1:] + base)
        base = base + offsets[-1]
    np.save(out / OTHER_ALLELES_OFFSETS, np.concatenate(pieces).astype(np.uint64))


def _concatenate_lines(parts: list[Path], name: str, out: Path) -> None:
    with open(out / name, "wb") as target:
        for part in parts:
            with open(part / name, "rb") as source:
                shutil.copyfileobj(source, target)  # concatenated gzip members are one file


def assemble(parts: list[Path], out: Path) -> dict[str, int]:
    """The contigs' parts, in contig order, as the table's files under ``out``."""
    rows = {
        name: _concatenate(parts, name, out)
        for name in (SNV_KEY, SNV_RSID, OTHER_SITE, OTHER_RSID, OTHER_ALLELES_UTF8)
    }
    _concatenate_offsets(parts, out)
    for name in (DISPUTES, NOT_FORMED, RESPELT):
        _concatenate_lines(parts, name, out)
    return {"snv_rows": rows[SNV_KEY], "other_rows": rows[OTHER_SITE]}


def sorted_unique(pieces: list[npt.NDArray[np.uint32]]) -> npt.NDArray[np.uint32]:
    """The distinct values of ``pieces``, sorted, by one in-place sort: numpy 2's
    `np.unique` hashes, which over dbSNP's 1.4 billion rsids took 30 minutes and 60 GB."""
    values = np.concatenate(pieces)
    values.sort()
    if not len(values):
        return values
    distinct = np.empty(len(values), dtype=bool)
    distinct[0] = True
    np.not_equal(values[1:], values[:-1], out=distinct[1:])
    return values[distinct]


#: How many values `_rises` compares at once, so a check of a memory-mapped array of a
#: billion keys holds a bounded temporary.
_RISE_CHUNK: Final = 1 << 26


def _rises(values: npt.NDArray[Any], *, strictly: bool) -> bool:
    """Whether each value is above (``strictly``) or at least the one before it."""
    for start in range(0, max(len(values) - 1, 0), _RISE_CHUNK):
        piece = np.asarray(values[start : start + _RISE_CHUNK + 1])
        ahead, behind = piece[1:], piece[:-1]
        if not bool(np.all(ahead > behind if strictly else ahead >= behind)):
            return False
    return True


def _strictly_rising(values: npt.NDArray[Any]) -> bool:
    return _rises(values, strictly=True)


#: How many same-site row pairs `table_order_problem` compares at once.
_ORDER_CHUNK: Final = 1 << 20


def _window(
    utf8: npt.NDArray[np.uint8],
    offsets: npt.NDArray[np.uint64],
    rows: npt.NDArray[np.intp],
    window: int,
) -> npt.NDArray[np.uint64]:
    """Bytes ``8 * window`` to ``8 * window + 8`` of each row's ``REF:ALT``, zero-padded
    past its end, as big-endian integers: rows order as their windows do, taken in turn,
    because 0 sorts before ``:`` and every base."""
    starts = np.asarray(offsets[rows], dtype=np.int64) + 8 * window
    ends = np.asarray(offsets[rows + 1], dtype=np.int64)
    at = starts[:, None] + np.arange(8, dtype=np.int64)
    gathered = np.asarray(utf8[np.minimum(at, max(len(utf8) - 1, 0))], dtype=np.uint8)
    padded = np.where(at < ends[:, None], gathered, np.uint8(0)).astype(np.uint8)
    return np.ascontiguousarray(padded).view(">u8").ravel().astype(np.uint64)


def _first_unrising(
    utf8: npt.NDArray[np.uint8], offsets: npt.NDArray[np.uint64], rows: npt.NDArray[np.intp]
) -> int | None:
    """The first of ``rows`` whose ``REF:ALT`` is not below the next row's, or None:
    each pair is compared 8 bytes at a time until a window tells them apart, or both end
    level (equal bytes, which do not rise strictly)."""
    bad: list[int] = []
    window = 0
    while len(rows):
        left, right = _window(utf8, offsets, rows, window), _window(utf8, offsets, rows + 1, window)
        tied = left == right
        ends = np.asarray(offsets[rows + 1], dtype=np.int64) - np.asarray(
            offsets[rows], dtype=np.int64
        )
        ends_next = np.asarray(offsets[rows + 2], dtype=np.int64) - np.asarray(
            offsets[rows + 1], dtype=np.int64
        )
        level = tied & (np.maximum(ends, ends_next) <= 8 * (window + 1))
        bad.extend(rows[(left > right) | level].tolist())
        rows = rows[tied & ~level]
        window += 1
    return min(bad) if bad else None


def table_order_problem(
    snv_key: npt.NDArray[np.uint64],
    other_site: npt.NDArray[np.uint64],
    utf8: npt.NDArray[np.uint8],
    offsets: npt.NDArray[np.uint64],
    merged_rsid: npt.NDArray[np.uint32],
) -> str | None:
    """Why a table is not in the order its lookup searches, or None: SNV keys and merged
    rsids rise strictly, sites never fall, offsets never fall, and a site's rows rise
    strictly by their ``REF:ALT`` bytes."""
    checks = (
        (_strictly_rising(snv_key), f"{SNV_KEY} does not rise strictly"),
        (_strictly_rising(merged_rsid), f"{MERGED_RSID} does not rise strictly"),
        (_never_falls(other_site), f"{OTHER_SITE} falls"),
        (_never_falls(offsets), f"{OTHER_ALLELES_OFFSETS} falls"),
    )
    for holds, problem in checks:
        if not holds:
            return problem
    return _site_alleles_problem(other_site, utf8, offsets)


def _never_falls(values: npt.NDArray[Any]) -> bool:
    return _rises(values, strictly=False)


def _site_alleles_problem(
    other_site: npt.NDArray[np.uint64], utf8: npt.NDArray[np.uint8], offsets: npt.NDArray[np.uint64]
) -> str | None:
    """Why a site's rows do not rise strictly by their ``REF:ALT`` bytes, or None."""
    shared = np.concatenate(
        [
            start + np.flatnonzero(piece[1:] == piece[:-1])
            for start in range(0, max(len(other_site) - 1, 1), _RISE_CHUNK)
            for piece in [np.asarray(other_site[start : start + _RISE_CHUNK + 1])]
        ]
    )
    for start in range(0, len(shared), _ORDER_CHUNK):
        row = _first_unrising(utf8, offsets, shared[start : start + _ORDER_CHUNK])
        if row is not None:
            return f"rows {row} and {row + 1} of one site are not in REF:ALT order"
    return None


@dataclass(frozen=True)
class DerivedRsids:
    """Where `derive_dbsnp_rsids` wrote, and what its provenance records."""

    path: Path
    provenance: dict[str, Any]


def derive_dbsnp_rsids(
    vcf: Path,
    merged_json: Path,
    byte_genome: Path,
    output: Path,
    *,
    command: str,
    version: str,
    commit: str,
    workers: int = 8,
) -> DerivedRsids:
    """Derive the CPRA → rsid table and the merged pairs from dbSNP into ``output``.

    ``output`` must not exist: the table is written beside it under a temporary name and
    renamed into place only once it is complete and passes the reader's checks, so
    nothing is overwritten and no partial table is ever published under its name. The
    provenance records ``commit`` (the code's own revision, ``""`` if unknown), the
    inputs' checksums with the VCF's index, and every output file's SHA-256."""
    if os.path.lexists(output):
        raise FileExistsError(f"{output}: a derived dbSNP table is never overwritten")
    index = _vcf_index(vcf)
    started = time.monotonic()
    genome_record = _genome_record(byte_genome)
    partial = output.parent / f".{output.name}.partial-{os.getpid()}"
    partial.mkdir(parents=True)
    jobs = _contig_jobs(vcf, byte_genome, partial / "parts")
    with fork_pool(workers) as pool:
        checks = [pool.submit(file_checksums, p) for p in (vcf, index, merged_json)]
        merges = pool.submit(_merge_job, merged_json)
        excluded = pool.submit(count_excluded_records, vcf)
        contigs = list(pool.map(_derive_contig_job, jobs))
        inputs = _checked(checks)
        merged, current, merge_tally = merges.result()
        excluded_counts = excluded.result()
    provenance = _finish(partial, jobs, contigs, merged, current, merge_tally)
    with fork_pool(workers) as pool:
        outputs = _output_checksums(pool, partial)
    provenance.update(
        {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "rsid_dtype": RSID_DTYPE.str,
            "dbsnp": {
                **_dbsnp_header(vcf),
                **dict(zip(("vcf", "vcf_index", "merged"), inputs, strict=True)),
            },
            "excluded_contigs": _excluded_record(excluded_counts),
            "byte_genome": genome_record,
            "outputs": outputs,
            ORDER_VERIFIED: {"engine_version": version},
            "command": command,
            "opengwasdb_version": version,
            "opengwasdb_commit": commit,
            "seconds": round(time.monotonic() - started, 1),
        }
    )
    (partial / PROVENANCE).write_text(json.dumps(provenance, indent=1, sort_keys=True) + "\n")
    _check_staged(partial, provenance)  # the one order scan, before publication
    os.rename(partial, output)
    return DerivedRsids(output, provenance)


def validate_reference(path: Path, *, workers: int = 8) -> list[str]:
    """Every problem found re-checking the table at ``path`` against its provenance (#536).

    Re-hashes each recorded file, compares size and mtime with the open's own comparison,
    and re-runs the order scan the open skips; it is what finds an edit that kept a file's
    size and mtime. A finding never stops the others. It never writes. A table that
    records no ``outputs`` is refused outright."""
    try:
        provenance = json.loads((path / PROVENANCE).read_text())
    except (OSError, ValueError) as exc:
        return [f"{path}: no readable {PROVENANCE}: {exc}"]
    outputs = provenance.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        return [f"{path}: {PROVENANCE} records no outputs to check"]
    problems = receipt_problems(path, provenance, strict=ORDER_VERIFIED in provenance)
    problems += _hash_problems(path, outputs, workers)
    if ORDER_VERIFIED not in provenance:
        problems.append(f"{PROVENANCE}: records no {ORDER_VERIFIED}; derive the table again")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            DbsnpRsids(path, recheck=True)
    except (OSError, EOFError, ValueError, zlib.error) as exc:  # UnreadableDbsnpRsids included
        problems.append(f"open and order scan: {exc}")
    return problems + _gzip_problems(path, outputs)


def _hash_problems(path: Path, outputs: dict[str, Any], workers: int) -> list[str]:
    """Each present file whose SHA-256 is not the one its receipt records, or that cannot
    be read to be hashed."""
    names = [n for n in sorted(outputs) if (path / n).is_file()]
    with ThreadPoolExecutor(max_workers=workers) as pool:  # hashlib releases the GIL
        sums = list(pool.map(lambda n: _sha256_or_error(path / n), names))
    found = []
    for name, (sha, error) in zip(names, sums, strict=True):
        recorded = outputs[name].get("sha256") if isinstance(outputs[name], dict) else None
        if error is not None:
            found.append(f"{name} is unreadable: {error}")
        elif sha != recorded:
            found.append(f"{name}: SHA-256 {sha}, derivation recorded {recorded}")
    return found


def _sha256_or_error(file: Path) -> tuple[str | None, OSError | None]:
    try:
        return _sha256(file), None
    except OSError as exc:
        return None, exc


def _gzip_problems(path: Path, outputs: dict[str, Any]) -> list[str]:
    """Each recorded gzip file that does not decompress to its end."""
    found = []
    for name in sorted(n for n in outputs if n.endswith(".gz") and (path / n).is_file()):
        try:
            with gzip.open(path / name, "rb") as stream:
                while stream.read(1 << 20):
                    pass
        except (OSError, EOFError, zlib.error) as exc:
            found.append(f"{name} is unreadable: {exc}")
    return found


def _sha256(file: Path) -> str:
    sha = hashlib.sha256()
    with file.open("rb") as stream:
        while chunk := stream.read(1 << 24):
            sha.update(chunk)
    return sha.hexdigest()


def _check_staged(partial: Path, provenance: dict[str, Any]) -> None:
    """Refuse to publish a table whose receipt, held to its files as every open will, has
    a finding (the receipt writer is checked, not trusted), or whose order is not sound
    (the one scan, #536)."""
    problems = receipt_problems(partial, provenance, strict=True)
    if problems:
        raise DbsnpError(f"{partial}: the derivation's own receipt is wrong: {problems[0]}")
    DbsnpRsids(partial, recheck=True)


def _genome_record(byte_genome: Path) -> dict[str, Any]:
    """The byte genome's identity, refused unless it holds all 25 primary contigs."""
    with ByteGenome.open(byte_genome) as genome:
        missing = [c for c in PRIMARY_ACCESSIONS.values() if c not in genome.contigs]
        if missing:
            raise DbsnpError(f"{byte_genome} holds no {', '.join(missing)}: a CPRA needs all 25")
        return {
            "path": str(byte_genome),
            "assembly": genome.assembly,
            "sequence_digest": genome.digest(),
        }


def _excluded_record(counts: dict[str, int]) -> dict[str, Any]:
    return {
        "records": sum(counts.values()),
        "contigs": len(counts),
        "records_by_contig": dict(sorted(counts.items())),
    }


def _vcf_index(vcf: Path) -> Path:
    """The ``.tbi`` (or ``.csi``) beside ``vcf``: `bcftools query -r` reads it, so it is
    checksummed with the VCF."""
    for suffix in (".tbi", ".csi"):
        index = vcf.with_name(vcf.name + suffix)
        if index.exists():
            return index
    raise DbsnpError(f"{vcf}: no .tbi or .csi index beside it")


def _output_checksums(pool: ProcessPoolExecutor, out: Path) -> dict[str, dict[str, Any]]:
    """Each output file's size and SHA-256 (the provenance cannot name its own)."""
    names = sorted(p.name for p in out.iterdir() if p.name != PROVENANCE)
    sums = dict(zip(names, pool.map(file_checksums, [out / n for n in names]), strict=True))
    return {
        n: {"bytes": c["bytes"], "mtime_ns": (out / n).stat().st_mtime_ns, "sha256": c["sha256"]}
        for n, c in sums.items()
    }


def _contig_jobs(vcf: Path, genome: Path, parts: Path) -> list[_ContigJob]:
    """One job per primary contig, longest first, so the pool's tail is short."""
    jobs = [
        _ContigJob(accession, label, vcf, genome, parts / f"{chromosome_rank(label):02d}")
        for accession, label in PRIMARY_ACCESSIONS.items()
    ]
    return sorted(jobs, key=lambda j: (j.label in ("MT", "Y"), chromosome_rank(j.label)))


def _checked(checks: list[Future[dict[str, Any]]]) -> list[dict[str, Any]]:
    inputs = [c.result() for c in checks]
    for record in inputs:
        _require_md5(record)
    return inputs


def _finish(
    partial: Path,
    jobs: list[_ContigJob],
    contigs: list[dict[str, Any]],
    merged: npt.NDArray[np.uint32],
    current: npt.NDArray[np.uint32],
    merge_tally: Tally,
) -> dict[str, Any]:
    """Assemble the parts, keep the merges an alias can use, and gather the counts."""
    parts = sorted((j.part for j in jobs), key=lambda p: p.name)
    rows = assemble(parts, partial)
    live = sorted_unique([np.load(p / "seen_rsid.npy") for p in parts])
    named = sorted_unique(
        [np.load(partial / SNV_RSID, mmap_mode="r"), np.load(partial / OTHER_RSID, mmap_mode="r")]
    )
    merged, current = keep_resolvable_merges(
        merged, current, live=live, named=named, tally=merge_tally
    )
    np.save(partial / MERGED_RSID, merged)
    np.save(partial / MERGED_CURRENT_RSID, current)
    shutil.rmtree(partial / "parts")
    tally, build_max = Tally(), Counter[str]()
    for result in contigs:
        tally.update(result["tally"])
        for build, rsid in result["build_max_rsid"].items():
            build_max[build] = max(build_max[build], rsid)
    return {
        "disputes": {
            "resolved": tally.counts["disputes.resolved"],
            "rsids_dropped": tally.counts["disputes.rsids_dropped"],
        },
        "rows": {
            **rows,
            "merged_pairs": int(len(merged)),
            "named_rsids": int(len(named)),
            "live_rsids": int(len(live)),
        },
        "rs_range": {"min": int(live[0]), "max": int(live[-1])} if len(live) else {},
        "max_rsid_by_dbsnp_build": dict(sorted(build_max.items())),
        "derivation": tally.as_dict(),
        "merges": merge_tally.as_dict(),
        "contig_seconds": {r["label"]: r["seconds"] for r in contigs},
    }
