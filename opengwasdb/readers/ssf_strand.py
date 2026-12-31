"""The strand a harmonised GWAS-SSF file's alleles are on, settled from the file's own rows.

EBI's harmoniser lifts a study to GRCh38 and does not keep the strand its chain gives. Where
GRCh38 runs against GRCh37 (`opengwasdb.variants.strand_turns`) an ordinary SNV still says
so, since its alleles match the genome only once complemented (`hm_code` 12 or 13). An A/T
or C/G SNV reads the same on either strand, so the harmoniser gives it the strand most of
the file is on, and its effect and frequency land on the other allele (ADR 0127). The
ordinary SNVs beside it in the same turned stretch were lifted with it, and say its strand.

`stranded` gives a harmonised file as a source whose bytes hold every SNV's alleles on
GRCh38's forward strand. A file's four projections each read those bytes, so no two can
orient a row differently. Only allele cells and harmoniser codes change, each to a cell of
its own length:

- an A/T or C/G SNV in a turned stretch is put on the strand its neighbours say, or, with
  none, the one the file's other turned stretches do, unless a lift can reach it on either;
- where the file's own frequencies contradict that, they decide instead (`_Found._by_frequency`);
- one whose strand cannot be told is given code 9, the harmoniser's own "strand unknown",
  which a reader drops (`DeclaredReference.unstranded`); one the harmoniser gave that code
  and whose neighbours do say is given code 5;
- in the layout that keeps the study's own alleles in its main columns, every SNV on the
  reverse strand is complemented: as they stand, neither allele is the genome's. One whose
  alleles are its `hm_*` ones already is left, and so is one X shares with Y.

A file can hold frequencies the study did not report, borrowed from a panel and marked so
row by row (`frequency_source`). Such a one was looked up for the allele as it was spelt, so
it says nothing of the strand, and goes to one minus itself where the allele is turned.

Outside a turned stretch the harmoniser's own strand stands. The changes are found in one
read of the file before the one that applies them, since the older layout's rows are in no
order and a row's neighbours may follow it; they are kept for the process's next read, and
for a build's other passes where it asks (`kept_between_passes`).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import os
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache, lru_cache
from pathlib import Path
from typing import IO, Any, cast

import numpy as np

from opengwasdb.readers.interface import ReferenceAllele
from opengwasdb.store_reader.identity import VariantNormalisationError, normalise_chromosome
from opengwasdb.variants.strand_turns import (
    CHROMOSOMES,
    JOINED_WITHIN,
    SPAN,
    StrandTurns,
    grch38,
)
from opengwasdb.variants.turned_frequencies import turned_frequencies

__all__ = ["StrandedSource", "kept_between_passes", "open_file", "stranded"]

#: How many ordinary SNVs near a row, in its own bin of a turned stretch and one on each
#: side, say its strand; and how many across a file's turned stretches say how it was lifted.
MIN_NEIGHBOURS, MIN_IN_FILE = 3, 20
BIN = 10_000
#: The share of ordinary SNVs on the reverse strand at which a turned stretch is on the
#: forward strand, or the reverse; and at which the file was lifted without its strand.
#: Across 850 files of OGS-00011, 32 and 33 every such file had a share of 0.8 or more, and
#: nearly every other one 0.6 or less.
FORWARD, REVERSE = 0.1, 0.9
FILE_LIFTED = 0.65
#: In a file lifted so, the share that puts a row's own neighbourhood on the reverse strand.
REVERSE_IN_LIFTED = 0.5
#: How many of a file's SNVs its frequencies must judge to be heard, and the share of its
#: ordinary ones they must fit.
MIN_JUDGED, HEARD = 20, 0.9
#: The share of the judged A/T and C/G SNVs an answer must fit to stand for the rest: one
#: that puts most on the forward strand, or on the reverse. In a file that nothing turned,
#: any that are turned show a study mixed of several (GCST90704631: 2.5% of the judged, 9%
#: of the rest). In a turned one a few sites are out in every file, at the stretches' edges.
FITS_FORWARD, FITS_REVERSE = 0.98, 0.95

#: How much of a file is parsed at once: small enough to stay in cache.
_BLOCK = 1 << 22
_TAB, _LF, _QUOTE, _BLANK = 9, 10, 34, 32
#: Clears the bit that makes an ASCII letter lower case.
_UPPER = np.uint8(0xDF)
#: Per byte: the base's number in either case, or 4; and its complement, its case kept.
_BASE = np.full(256, 4, dtype=np.uint8)
_COMPLEMENT = np.arange(256, dtype=np.uint8)
for _base, _other in ("AT", "TA", "CG", "GC", "at", "ta", "cg", "gc"):
    _BASE[ord(_base)] = "ACGT".index(_base.upper())
    _COMPLEMENT[ord(_base)] = ord(_other)
#: Per harmoniser code, what it says: an ordinary SNV on the forward strand or the reverse,
#: an A/T or C/G one put on the reverse, or one whose strand it could not tell.
_CODES = 100
_ORDINARY, _REVERSE, _UNKNOWN = (np.zeros(_CODES, dtype=bool) for _ in range(3))
_ORDINARY[[10, 11, 12, 13]] = True
_REVERSE[[3, 4, 7, 8, 12, 13]] = True
_UNKNOWN[[9, 17, 18]] = True
_COLUMNS = ("chromosome", "base_pair_location", "other_allele", "effect_allele", "hm_code")
_FREQUENCY = "effect_allele_frequency"
#: The pseudoautosomal regions on GRCh38's X, 1-based inclusive.
_SHARED_ON_X = ((10_001, 2_781_479), (155_701_383, 156_030_895))
#: The columns only some files have, each read where it is: the frequency and whose it is, and
#: the alleles as the older layout's harmoniser spelt them.
_SOURCE = "frequency_source"
_HARMONISED = ("hm_other_allele", "hm_effect_allele")
#: How the harmoniser placed a row: `lo` lifted it over, `rs` looked its rsid up.
_PLACED = "hm_coordinate_conversion"
#: What `_SOURCE` says of the study's own frequency: in its own column, or in another's.
_REPORTED, _OTHER_COLUMN = b"reported", b"source:"


def open_file(path: str | Path) -> IO[bytes]:
    """A GWAS-SSF file's bytes: only `.gz` is gunzipped (`.bgz` is not)."""
    return cast(IO[bytes], gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb"))


@dataclass(frozen=True)
class StrandedSource:
    """A harmonised GWAS-SSF file whose bytes put every SNV on GRCh38's forward strand.

    A `TabularSource`, so whatever scans a file scans it. ``own_alleles`` is the layout
    whose main columns hold the study's own alleles beside `hm_*` ones.
    """

    path: str | Path
    names: tuple[str, ...]
    own_alleles: bool

    @property
    def reference(self) -> ReferenceAllele:
        """Undeclared for the file as a whole: each row says its own, by `hm_code`."""
        return ReferenceAllele.UNDECLARED

    def __str__(self) -> str:
        return str(self.path)

    def open_binary(self) -> IO[bytes]:
        state = os.stat(self.path)
        changes = _changes(self, state.st_size, state.st_mtime_ns)
        fh = cast(io.BufferedIOBase, open_file(self.path))
        return cast(IO[bytes], io.BufferedReader(_Changed(fh, changes), 1 << 20))


def stranded(path: str | Path) -> StrandedSource | None:
    """``path`` with its SNVs' strands settled, or ``None`` for a file with no harmoniser
    code, whose alleles are the study's and say nothing of a lift."""
    with open_file(path) as fh:
        header = fh.readline().decode("utf-8")
    names = tuple(next(csv.reader([header.rstrip("\r\n")], delimiter="\t"), []))
    if not set(_COLUMNS) <= set(names):
        return None
    return StrandedSource(path, names, "hm_effect_allele" in names)


@dataclass(frozen=True)
class _Changes:
    """The bytes of a file to replace: where each is in it, in order, and what it becomes."""

    offsets: np.ndarray
    values: np.ndarray


class _Changed(io.RawIOBase):
    """A file's bytes with `_Changes` made as they are read."""

    def __init__(self, fh: io.BufferedIOBase, changes: _Changes) -> None:
        self._fh, self._changes, self._at, self._next = fh, changes, 0, 0

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        self._fh.close()
        super().close()

    def readinto(self, buffer: Any) -> int:
        view = np.frombuffer(buffer, dtype=np.uint8)
        held = self._fh.readinto(view)
        offsets = self._changes.offsets
        end = int(np.searchsorted(offsets, self._at + held))
        now = slice(self._next, end)
        view[offsets[now] - self._at] = self._changes.values[now]
        self._at, self._next = self._at + held, end
        return int(held)


@lru_cache(maxsize=2)
def _changes(source: StrandedSource, size: int, mtime_ns: int) -> _Changes:
    """What `StrandedSource` changes in its file. ``size`` and ``mtime_ns`` are the file's,
    so one rewritten in place is read again."""
    kept = None
    if _KEPT is not None:
        name = f"{os.path.realpath(source.path)}\0{size}\0{mtime_ns}"
        kept = _KEPT / f"{hashlib.sha256(name.encode()).hexdigest()}.npz"
        if kept.is_file():
            with np.load(kept) as held:
                return _Changes(held["offsets"], held["values"])
    found = _Found(source.own_alleles)
    for offset, text in _blocks(source):
        found.add(offset, _Rows.read(text, source))
    changes = found.changes()
    if kept is not None:
        with tempfile.NamedTemporaryFile(dir=kept.parent, delete=False) as fh:
            np.savez(fh, offsets=changes.offsets, values=changes.values)
        os.replace(fh.name, kept)
    return changes


#: Where `_changes` are kept for other processes, inherited by the workers a build forks.
_KEPT: Path | None = None


@contextmanager
def kept_between_passes() -> Iterator[None]:
    """Settle each file's strands once for every process forked inside, however many pools
    read it: a build reads a source in more than one pass, each with workers of its own."""
    global _KEPT
    before = _KEPT
    with tempfile.TemporaryDirectory(prefix="opengwasdb-strands-") as held:
        _KEPT = Path(held)
        try:
            yield
        finally:
            _KEPT = before


def _blocks(source: StrandedSource) -> Iterator[tuple[int, np.ndarray]]:
    """The file's rows after its header, in blocks of whole lines, each with its offset."""
    with open_file(source.path) as fh:
        offset, carry = len(fh.readline()), b""
        while block := fh.read(_BLOCK):
            data = carry + block
            cut = data.rfind(b"\n") + 1
            if cut:
                yield offset, np.frombuffer(data, dtype=np.uint8, count=cut)
            offset, carry = offset + cut, data[cut:]
        if carry:
            yield offset, np.frombuffer(carry + b"\n", dtype=np.uint8)


@dataclass(frozen=True)
class _Turned:
    """The turned stretches, and the bins that hold any of one: a quick refusal for the
    many rows that lie in none."""

    turns: StrandTurns
    bins: np.ndarray
    #: Per stretch, the slot its place 0 would have. A slot is a bin of a run of stretches
    #: `JOINED_WITHIN` of each other, once for the turned ones and once for the either ones,
    #: numbered on from the last run's with an empty slot between.
    first: np.ndarray
    n_slots: int

    def slots(self, places: np.ndarray) -> np.ndarray:
        """The slot of each place, for places a stretch holds."""
        found: np.ndarray = self.first[self.turns.at(places)] + places // BIN
        return found

    def either(self, places: np.ndarray) -> np.ndarray:
        """Whether a lift can have reached each place on either strand, likewise."""
        found: np.ndarray = self.turns.either[self.turns.at(places)]
        return found

    def hold(self, places: np.ndarray) -> np.ndarray:
        """The rows, of ``places``, that a turned stretch holds."""
        near = np.flatnonzero(self.bins[places // BIN])
        held: np.ndarray = near[self.turns.hold(places[near])]
        return held


@cache
def _turned() -> _Turned:
    turns = grch38()
    # A place below the first chromosome's is a row that names none.
    bins = np.zeros(len(CHROMOSOMES) * SPAN // BIN, dtype=bool)
    for start, end in zip(turns.starts, turns.ends, strict=True):
        bins[start // BIN : end // BIN + 1] = True
    opens = np.append(True, turns.starts[1:] - turns.ends[:-1] > JOINED_WITHIN)
    run = np.cumsum(opens) - 1
    first_bin = turns.starts[opens] // BIN
    width = turns.ends[np.append(opens[1:], True)] // BIN - first_bin + 2
    slot = np.cumsum(2 * width) - 2 * width
    first = slot[run] + turns.either * width[run] - first_bin[run]
    return _Turned(turns, bins, first, int(2 * width.sum()))


def _shared(places: np.ndarray) -> np.ndarray:
    """The rows where X and Y are one sequence. The harmoniser's code is not of the genome's
    alleles there, but the study's are: at 5,917 of 5,924 ordinary SNVs it said to complement,
    in 1,662 files, and at 5 of 2.3 million elsewhere."""
    x = places - CHROMOSOMES.index("X") * SPAN
    held: np.ndarray = np.zeros(len(places), dtype=bool)
    for start, end in _SHARED_ON_X:
        held |= (x >= start) & (x <= end)
    return held


@dataclass
class _Rows:
    """A block's rows as far as a strand needs them, each array one entry a row."""

    text: np.ndarray
    place: np.ndarray
    code: np.ndarray
    #: Where the harmoniser code's cell starts and ends, and each one-base allele is.
    hm: tuple[np.ndarray, np.ndarray]
    alleles: tuple[np.ndarray, np.ndarray]
    #: SNVs of two bases, and the A/T and C/G ones among them.
    snv: np.ndarray
    palindrome: np.ndarray
    #: Where the effect allele's frequency starts and ends, in a file that gives one.
    frequency: _Cells | None
    #: Rows whose frequency is not the study's, and ordinary SNVs whose main alleles are the
    #: harmoniser's, so were complemented already where its code says it had to.
    borrowed: np.ndarray
    spelt: np.ndarray
    #: Rows the harmoniser says it lifted over.
    lifted: np.ndarray

    @classmethod
    def read(cls, text: np.ndarray, source: StrandedSource) -> _Rows:
        # The last of a repeated name, as `csv.DictReader` holds it.
        at = {name: i for i, name in enumerate(source.names)}
        extra = [name for name in (_FREQUENCY, _SOURCE, _PLACED, *_HARMONISED) if name in at]
        wanted = [*_COLUMNS, *extra]
        cells = _columns(text, [at[name] for name in wanted], source)
        for name, (start, _) in zip(_COLUMNS, cells, strict=False):
            _refuse_quoted(text[start], source, name)
        chromosome, position, (other, other_end), (effect, effect_end), hm = cells[:5]
        also = dict(zip(extra, cells[5:], strict=True))
        first, second = _BASE[text[other]], _BASE[text[effect]]
        snv = (other_end - other == 1) & (effect_end - effect == 1) & (first != second)
        snv &= (first < 4) & (second < 4)
        code = _number(text, *hm, digits=2)
        palindrome = snv & (first + second == 3)
        none = np.zeros(len(snv), dtype=bool)
        return cls(
            text, _places(text, chromosome, position), code, hm, (other, effect), snv,
            palindrome, also.get(_FREQUENCY),
            ~_says_study(text, also[_SOURCE]) if _SOURCE in also else none,
            snv & ~palindrome & _same_pair(
                text, (first, second), [also.get(name) for name in _HARMONISED]),
            _lifted(text, also.get(_PLACED), none),
        )

    def fits(self, at: np.ndarray, turned: np.ndarray) -> np.ndarray:
        """Rows ``at``: whether each one's frequency is its effect allele's, once those
        ``turned`` are complemented (`TurnedFrequencies.fits`)."""
        if self.frequency is None:
            return np.full(len(at), -1, dtype=np.int8)
        table = turned_frequencies()
        found = np.full(len(at), -1, dtype=np.int8)
        held = np.flatnonzero(np.isin(self.place[at], table.places) & ~self.borrowed[at])
        rows = at[held]
        effect = self.text[self.alleles[1][rows]]
        effect = np.where(turned[held], _COMPLEMENT[effect], effect) & _UPPER
        start, end = self.frequency
        cells = [self.text[a:b].tobytes() for a, b in zip(start[rows], end[rows], strict=True)]
        eaf = np.array([_float(cell) for cell in cells], dtype=np.float64)
        found[held] = table.fits(self.place[rows], effect, eaf)
        return found

    def other_s_frequency(self, row: int, offset: int, number: int) -> np.ndarray:
        """The bytes that make ``row``'s frequency its other allele's (`_Found.borrowed`),
        written to as many decimals as it has; missing where its cell cannot hold that."""
        if self.frequency is None:
            return np.empty((3, 0), dtype=np.int64)
        start, end = (int(part[row]) for part in self.frequency)
        cell = self.text[start:end].tobytes()
        value = _float(cell)
        if not np.isfinite(value):
            return np.empty((3, 0), dtype=np.int64)
        turned = b"%.*f" % (len(cell.partition(b".")[2]), 1 - value)
        if b"e" in cell.lower() or len(turned) != len(cell):
            turned = b"NA".ljust(len(cell))[: len(cell)]
        at = np.arange(start, end, dtype=np.int64) + offset
        return np.stack([np.full(len(at), number), at, np.frombuffer(turned, dtype=np.uint8)])


@dataclass
class _Found:
    """What a file's rows say of their strands, gathered over its blocks."""

    own_alleles: bool
    #: Ordinary SNVs in each bin's turned stretches: on the reverse strand, and in all.
    counts: np.ndarray = field(
        default_factory=lambda: np.zeros((2, _turned().n_slots), dtype=np.int32)
    )
    #: Bytes to change whatever the neighbours say: ``(offset, value)`` pairs of arrays.
    settled: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    #: The A/T and C/G SNVs in turned stretches, one row each: slot, whether it
    #: can be on either strand, code, whether its
    #: frequency fits the forward strand (`_Rows.fits`), the offsets of its two alleles and
    #: of its code's cell, that cell's width, and the alleles' complements.
    waiting: list[np.ndarray] = field(default_factory=list)
    #: The bytes that make each waiting row's borrowed frequency the other allele's: the row's
    #: number among those waiting, where the byte is, and what it becomes.
    borrowed: list[np.ndarray] = field(default_factory=list)
    n_waiting: int = 0
    #: The ordinary SNVs there whose frequency is not their effect allele's, and is.
    ordinary_fits: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.int64))

    def add(self, offset: int, rows: _Rows) -> None:
        turned = _turned().hold(rows.place)
        ordinary = turned[rows.snv[turned] & _ORDINARY[rows.code[turned]]
                          & ~rows.palindrome[turned]]
        bins = _turned().slots(rows.place[ordinary])
        np.add.at(self.counts[0], bins[_REVERSE[rows.code[ordinary]]], 1)
        np.add.at(self.counts[1], bins, 1)
        study_s = _REVERSE[rows.code] & self.own_alleles & ~rows.spelt & ~_shared(rows.place)
        fits = rows.fits(ordinary, study_s[ordinary])
        self.ordinary_fits += np.bincount(fits[fits >= 0], minlength=2)
        waiting = turned[rows.palindrome[turned] & (rows.code[turned] > 0)]
        start, end = rows.hm
        other, effect = rows.alleles
        self.waiting.append(np.stack([
            _turned().slots(rows.place[waiting]), _turned().either(rows.place[waiting]),
            rows.lifted[waiting], rows.code[waiting],
            rows.fits(waiting, _REVERSE[rows.code[waiting]] & (not self.own_alleles)),
            offset + other[waiting], offset + effect[waiting],
            offset + start[waiting], (end - start)[waiting],
            _COMPLEMENT[rows.text[other[waiting]]], _COMPLEMENT[rows.text[effect[waiting]]],
        ]).astype(np.int64))
        for i in np.flatnonzero(rows.borrowed[waiting]).tolist():
            number = self.n_waiting + i
            self.borrowed.append(rows.other_s_frequency(int(waiting[i]), offset, number))
        self.n_waiting += len(waiting)
        if self.own_alleles:
            reverse = rows.snv & study_s
            reverse[waiting] = False
            for allele in rows.alleles:
                at = allele[reverse]
                self.settled.append((offset + at, _COMPLEMENT[rows.text[at]]))

    def changes(self) -> _Changes:
        bins, on_either, lifted, code, fits, other, effect, cell, width, *turned_to = (
            np.concatenate([*self.waiting, np.empty((11, 0), dtype=np.int64)], axis=1)
        )
        given, either = _REVERSE[code], on_either > 0
        strands = self._strands(bins, either, lifted > 0, given & ~_UNKNOWN[code])
        reverse, told = self._by_frequency(fits, either, *strands)
        # The older layout's main columns are the study's; the other's were already turned
        # where the harmoniser put the row on the reverse strand.
        turn = told & (reverse if self.own_alleles else reverse != given)
        changed = [*self.settled]
        for at, value in zip((other, effect), turned_to, strict=True):
            changed.append((at[turn], value[turn]))
        for rows, digit in ((~told & ~_UNKNOWN[code], "9"), (told & _UNKNOWN[code], "5")):
            # A one-digit code, in a cell of the width of the one it replaces.
            last = cell[rows] + width[rows] - 1
            changed.append((cell[rows], np.full(len(last), _BLANK)))
            changed.append((last, np.full(len(last), ord(digit))))
        row, at, value = np.concatenate([*self.borrowed, np.empty((3, 0), dtype=np.int64)], axis=1)
        changed.append((at[turn[row]], value[turn[row]]))
        offsets, values = (np.concatenate(part) for part in zip(*changed, strict=True))
        order = np.argsort(offsets, kind="stable")
        return _Changes(offsets[order], values[order].astype(np.uint8))

    def _strands(
        self, bins: np.ndarray, either: np.ndarray, row_lifted: np.ndarray, given: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per waiting row: whether it is on the reverse strand, and whether that can be
        told. ``given`` is the strand its harmoniser gave it. How the file was lifted says
        nothing of a row a lift can put on ``either``: its neighbours do, or nothing does,
        unless the row was not lifted and the file's others are as they were given."""
        reverse, near = (_with_neighbours(part)[bins] for part in self.counts)
        in_file = int(self.counts[1].sum())
        file_share = self.counts[0].sum() / in_file if in_file >= MIN_IN_FILE else np.nan
        lifted, forward = file_share >= FILE_LIFTED, file_share <= FORWARD
        few = near < MIN_NEIGHBOURS
        share = reverse / np.maximum(near, 1)
        most = np.where(either | (not lifted), REVERSE, REVERSE_IN_LIFTED)
        on_reverse = ~few & (share >= most)
        on_forward = ~few & (share <= FORWARD)
        # With no neighbours to ask, the file's other turned stretches say: all were lifted
        # alike. A file lifted with its strand leaves the harmoniser's answer standing.
        strand = on_reverse | (few & ((lifted & ~either) | given))
        stands = forward & ~(either & row_lifted)
        told = on_reverse | on_forward | (few & ((lifted & ~either) | stands))
        return strand, told

    def _by_frequency(
        self, fits: np.ndarray, either: np.ndarray, reverse: np.ndarray, told: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """`_strands`' answer, held to the file's own frequencies. ``fits`` is per waiting
        row whether its frequency fits the forward strand, or -1.

        They are heard where they are of the alleles the file says: at its ordinary SNVs,
        whose alleles are sure. Each row they judge takes its own; the rest keep the
        neighbours' answer where the judged ones bear it out, or else take the one strand
        that fits the judged, or are not told, as those on ``either`` strand are not."""
        judged = fits >= 0
        heard = self.ordinary_fits
        if min(judged.sum(), heard.sum()) < MIN_JUDGED or heard[1] < HEARD * heard.sum():
            return reverse, told
        own = fits == 0
        both = judged & told
        if both.sum() < MIN_JUDGED or not _stands(reverse[both], own[both]):
            most = np.full(len(fits), own[judged].mean() > 0.5)
            reverse, told = most, ~either & _stands(most[judged], own[judged])
        return np.where(judged, own, reverse), told | judged


def _stands(answer: np.ndarray, own: np.ndarray) -> bool:
    """Whether an ``answer`` of who is on the reverse strand fits the judged rows' ``own``."""
    least = FITS_REVERSE if answer.mean() > 0.5 else FITS_FORWARD
    return bool((answer == own).mean() >= least)


def _with_neighbours(counts: np.ndarray) -> np.ndarray:
    """Each bin's count with the bin's on either side in its stretch (`_Turned.slots`)."""
    summed = counts.copy()
    summed[1:] += counts[:-1]
    summed[:-1] += counts[1:]
    return summed


#: A column's cells: where each row's starts and ends, its padding left out.
_Cells = tuple[np.ndarray, np.ndarray]


def _columns(text: np.ndarray, wanted: Sequence[int], source: StrandedSource) -> list[_Cells]:
    """Where each of a block's rows holds each ``wanted`` column. A row too short to reach
    one has an empty cell there."""
    breaks = np.flatnonzero((text == _TAB) | (text == _LF))
    width = len(source.names)
    newline = text[breaks] == _LF
    rows = np.count_nonzero(newline)
    regular = len(breaks) == rows * width and bool(newline[width - 1 :: width].all())
    last = np.arange(width - 1, len(breaks), width) if regular else np.flatnonzero(newline)
    first = np.concatenate([[0], last[:-1] + 1])
    cells = []
    for column in wanted:
        at = first + column
        held = True if regular else at <= last
        at = at if regular else np.minimum(at, last)
        end = breaks[at]
        start = breaks[at - 1] + 1
        if column == 0:
            start[0] = 0
        start = start if held is True else np.where(held, start, end)
        cells.append(_trimmed(text, start, end))
    return cells


def _refuse_quoted(first: np.ndarray, source: StrandedSource, column: str) -> None:
    """Refuse a cell whose ``first`` byte is a quote."""
    if (first == _QUOTE).any():
        raise ValueError(
            f"{source}: a quoted {column} cell: the strand of a harmonised "
            "GWAS-SSF file's rows is settled on plain cells (ADR 0127)"
        )


def _says_study(text: np.ndarray, source: _Cells) -> np.ndarray:
    """Per row: whether its `_SOURCE` cell says its frequency is the study's own."""
    start, end = source
    whole = _starts_with(text, start, end, _REPORTED) & (end - start == len(_REPORTED))
    says: np.ndarray = whole | _starts_with(text, start, end, _OTHER_COLUMN)
    return says


def _lifted(text: np.ndarray, placed: _Cells | None, none: np.ndarray) -> np.ndarray:
    """The rows whose ``placed`` cell says the harmoniser lifted them over."""
    return none if placed is None else _starts_with(text, *placed, b"lo")


def _starts_with(text: np.ndarray, start: np.ndarray, end: np.ndarray, word: bytes) -> np.ndarray:
    held: np.ndarray = end - start >= len(word)
    for i, letter in enumerate(word):
        rows = np.flatnonzero(held)
        held[rows] = text[start[rows] + i] == letter
    return held


def _same_pair(
    text: np.ndarray, pair: tuple[np.ndarray, np.ndarray], harmonised: Sequence[_Cells | None]
) -> np.ndarray:
    """Per row: whether the two bases of ``pair`` are its ``harmonised`` ones, in either order."""
    bases = []
    for cells in harmonised:
        if cells is None:
            return np.zeros(len(pair[0]), dtype=bool)
        start, end = cells
        bases.append(np.where(end - start == 1, _BASE[text[np.minimum(start, len(text) - 1)]], 4))
    (first, second), (other, effect) = pair, bases
    same: np.ndarray = ((first == other) & (second == effect)) | (
        (first == effect) & (second == other))
    return same


def _float(cell: bytes) -> float:
    """A cell's number, or NaN for one that holds none."""
    try:
        return float(cell)
    except ValueError:
        return float("nan")


def _trimmed(text: np.ndarray, start: np.ndarray, end: np.ndarray) -> _Cells:
    """The cells with the blanks at each end left out, as every reader strips them."""
    while (rows := np.flatnonzero((text[end - 1] <= _BLANK) & (start < end))).size:
        end[rows] -= 1
    while (rows := np.flatnonzero((text[start] <= _BLANK) & (start < end))).size:
        start[rows] += 1
    return start, end


def _number(text: np.ndarray, start: np.ndarray, end: np.ndarray, *, digits: int) -> np.ndarray:
    """Each cell read as a whole number of at most ``digits`` digits, or 0."""
    width = end - start
    plain = (width > 0) & (width <= digits)
    value = np.zeros(len(width), dtype=np.int64)
    for place in range(int(width.max(initial=0, where=plain))):
        digit = text[end - 1 - place] - np.uint8(ord("0"))
        held = place < width
        plain &= (digit <= 9) | ~held
        value += np.where(held, digit, 0).astype(np.int64) * 10**place
    return np.where(plain, value, 0)


def _places(text: np.ndarray, chromosome: _Cells, position: _Cells) -> np.ndarray:
    """Per row: its place among the turned stretches' (`StrandTurns`), or 0 for none."""
    start, end = chromosome
    width = end - start
    packed = np.zeros(len(width), dtype=np.int64)
    short = width <= 5
    for place in range(int(width.max(initial=0, where=short))):
        packed |= np.where(place < width, text[end - 1 - place], 0).astype(np.int64) << 8 * place
    packed[~short] = 0
    changes = np.flatnonzero(np.diff(packed)) + 1
    runs = np.concatenate([[0], changes, [len(packed)]])
    numbers = np.array([_chromosome(int(name)) for name in packed[runs[:-1]]], dtype=np.int64)
    number = np.repeat(numbers, np.diff(runs))
    base = _number(text, *position, digits=9)
    return np.where((number >= 0) & (base > 0), number * SPAN + base, 0)


@cache
def _chromosome(packed: int) -> int:
    """The number of the chromosome a packed cell names, or -1 for one that is not primary."""
    name = packed.to_bytes(8, "big").lstrip(b"\0").decode("latin-1")
    try:
        return CHROMOSOMES.index(normalise_chromosome(name))
    except (VariantNormalisationError, ValueError):
        return -1
