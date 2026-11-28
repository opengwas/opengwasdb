"""An indel's VCF normal form against the release assembly (issue #479, ADR 0108 §1, §5).

`normalise_indel` trims an indel's shared bases and shifts it left while the base
before it equals its moved sequence's last base, keeping VCF's padding base: what
`bcftools norm -f` does, by the published algorithm (Tan, Abecasis and Kang 2015,
"Unified representation of genetic variants"). An unanchored delins, whose alleles
share no first base once trimmed, is trimmed and not shifted. At a contig's first
base nothing lies to the left, so the first base stays the anchor.

The sequence comes through `ReferenceSequence`; `FastaSequence` reads an indexed
FASTA lazily. A sequence's identity is `digest()`, defined once in
`FastaSequence.digest` and in ADR 0108 §7 in the same words.

Nothing here is called from an ALID call site yet: that is slice 5 of ADR 0108's
sketch, after #300.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import pysam

from opengwasdb.store_reader.identity import (
    VALID_BASES,
    InvalidAllele,
    VariantNormalisationError,
    chromosome_sort_key,
    is_primary_contig,
    normalise_chromosome,
)

#: How many bases a left shift reads at a time: one fetch covers every repeat the
#: #479 measurement met (none moved an indel further than 1,999 bases), in a few reads.
_LEFT_WINDOW = 256

#: How many bases `FastaSequence.digest` reads at a time.
_DIGEST_CHUNK = 1 << 24


class NotAnIndel(ValueError):
    """Alleles of one length: an SNV or a substitution, which no reference moves."""


class ReferenceAlleleMismatch(ValueError):
    """An indel's declared reference is not what the sequence carries at its position.

    ADR 0108 §2: such an indel is dropped and counted (`indel_reference_mismatch`),
    never kept unnormalised and never respelt to fit."""


class ContigNotHeld(ValueError):
    """The sequence holds no primary contig of that name."""


class PositionOutsideContig(ValueError):
    """A span that does not lie wholly inside its contig."""


class UnreadableReferenceBase(ValueError):
    """A shift reached a base that is not A, C, G or T (an `N`), which no ALID can spell."""


class UnindexedFasta(FileNotFoundError):
    """A FASTA without its `.fai` index, which this module never writes beside it."""


class ReferenceSequence(Protocol):
    """The release assembly's sequence, as `normalise_indel` reads it."""

    def fetch(self, chrom: str, start: int, end: int) -> str:
        """Bases ``[start, end)`` (0-based, half-open) of ``chrom``, upper-cased.

        ``chrom`` is an ALID's chromosome label (spec §4). Raises `ContigNotHeld` for a
        contig the sequence does not hold and `PositionOutsideContig` for a span that
        leaves it."""
        ...

    def digest(self) -> str:
        """The sequence's identity (`FastaSequence.digest`)."""
        ...


def normalise_indel(
    chrom: str, pos: int, ref: str, alt: str, *, sequence: ReferenceSequence
) -> tuple[int, str, str]:
    """The indel ``chrom:pos:ref:alt`` in VCF normal form: ``(pos, ref, alt)``.

    ``ref`` is the declared reference allele and must be what ``sequence`` carries at
    ``pos`` (`ReferenceAlleleMismatch` otherwise); ``ref`` and ``alt`` are spelt as an
    identity is (upper-case A/C/G/T, `identity_allele`). Shared trailing bases are
    dropped, and the indel shifts left while its last bases agree, taking the base
    before it as the new padding base; then shared leading bases are dropped down to
    one. ``ref`` stays the reference allele throughout.
    """
    _require_indel(ref, alt)
    if pos < 1:
        raise PositionOutsideContig(f"{chrom}:{pos}:{ref}:{alt}: a position is 1-based")
    carried = sequence.fetch(chrom, pos - 1, pos - 1 + len(ref))
    if carried != ref:
        raise ReferenceAlleleMismatch(
            f"{chrom}:{pos}:{ref}:{alt}: the reference sequence carries {carried!r} there, "
            f"not the declared reference {ref!r} (ADR 0108 §2)"
        )
    pos, ref, alt = _shift_left(_LeftBases(sequence, chrom), pos, ref, alt)
    return _trim_leading(pos, ref, alt)


def _require_indel(ref: str, alt: str) -> None:
    for allele in (ref, alt):
        if not allele or not set(allele) <= VALID_BASES:
            raise InvalidAllele(f"unsupported allele {allele!r}: an indel's alleles are A/C/G/T")
    if len(ref) == len(alt):
        raise NotAnIndel(f"{ref}/{alt} are one length: not an indel")


def _shift_left(left: _LeftBases, pos: int, ref: str, alt: str) -> tuple[int, str, str]:
    """Drop shared trailing bases, padding from the left whenever an allele empties."""
    while ref[-1] == alt[-1] and (min(len(ref), len(alt)) > 1 or pos > 1):
        ref, alt = ref[:-1], alt[:-1]
        if not ref or not alt:
            pos -= 1
            base = left.base(pos)
            ref, alt = base + ref, base + alt
    return pos, ref, alt


def _trim_leading(pos: int, ref: str, alt: str) -> tuple[int, str, str]:
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt, pos = ref[1:], alt[1:], pos + 1
    return pos, ref, alt


class _LeftBases:
    """The bases to an indel's left, read a window at a time as a shift needs them."""

    def __init__(self, sequence: ReferenceSequence, chrom: str) -> None:
        self._sequence = sequence
        self._chrom = chrom
        self._start = 0  # 1-based position of self._bases[0]
        self._bases = ""

    def base(self, pos: int) -> str:
        if not self._start <= pos < self._start + len(self._bases):
            start = max(1, pos - _LEFT_WINDOW + 1)
            self._bases = self._sequence.fetch(self._chrom, start - 1, pos)
            self._start = start
        base = self._bases[pos - self._start]
        if base not in VALID_BASES:
            raise UnreadableReferenceBase(
                f"{self._chrom}:{pos}: a left shift reached {base!r}, which no ALID can spell"
            )
        return base


class FastaSequence:
    """An indexed FASTA (plain, or bgzipped with its `.gzi`), read lazily through pysam.

    Only primary-assembly contigs are held (`is_primary_contig`), under the ALID's
    chromosome labels: `chr1` and `1` are both contig `1`, `chrM` is `MT`. Two FASTA
    records naming one label are refused. The `.fai` index must already exist: pysam
    would otherwise write one beside the FASTA, and a release's FASTA is read-only.
    A pysam handle does not survive a fork; open one per worker.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not Path(f"{self.path}.fai").is_file():
            raise UnindexedFasta(
                f"{self.path}: no {self.path.name}.fai beside it; index the FASTA first "
                "(`samtools faidx`, or `pysam.faidx`)"
            )
        self._fasta = pysam.FastaFile(str(self.path))
        self._names: dict[str, str] = {}
        for name in self._fasta.references:
            if not is_primary_contig(name):
                continue
            label = normalise_chromosome(name)
            if label in self._names:
                raise ValueError(
                    f"{self.path}: records {self._names[label]!r} and {name!r} are both "
                    f"contig {label}"
                )
            self._names[label] = name
        self._digest: str | None = None

    def close(self) -> None:
        """Close the FASTA; `contextlib.closing` makes a handle a context manager."""
        self._fasta.close()

    @property
    def contigs(self) -> tuple[str, ...]:
        """The primary contigs held, by label, in the variant order."""
        return tuple(sorted(self._names, key=chromosome_sort_key))

    def length(self, chrom: str) -> int:
        return int(self._fasta.get_reference_length(self._name(chrom)))

    def fetch(self, chrom: str, start: int, end: int) -> str:
        name = self._name(chrom)
        length = int(self._fasta.get_reference_length(name))
        if not 0 <= start <= end <= length:
            raise PositionOutsideContig(
                f"{chrom}:{start + 1}-{end}: outside contig {chrom}, which is {length} bases "
                f"in {self.path}"
            )
        return str(self._fasta.fetch(name, start, end)).upper()

    def digest(self) -> str:
        """The SHA-256, in lower-case hex, of one ASCII line per primary contig the
        FASTA holds, in the variant order (1-22, X, Y, MT): the contig's ALID
        chromosome label (spec §4), a tab, its length in bases, a tab, the lower-case
        hex SHA-256 of its upper-cased sequence, and a newline. Line wrapping,
        compression, case, contig naming (`chr1` or `1`) and contigs off the primary
        assembly do not enter it.

        Read once per handle, then cached: about 3 GB for GRCh38."""
        if self._digest is None:
            lines = hashlib.sha256()
            for label in self.contigs:
                length = self.length(label)
                contig = hashlib.sha256()
                for start in range(0, length, _DIGEST_CHUNK):
                    contig.update(
                        self.fetch(label, start, min(start + _DIGEST_CHUNK, length)).encode("ascii")
                    )
                lines.update(f"{label}\t{length}\t{contig.hexdigest()}\n".encode("ascii"))
            self._digest = lines.hexdigest()
        return self._digest

    def _name(self, chrom: str) -> str:
        try:
            name = self._names.get(normalise_chromosome(chrom))
        except VariantNormalisationError:
            name = None
        if name is None:
            raise ContigNotHeld(
                f"{self.path} holds no primary contig {chrom!r}; it holds {', '.join(self.contigs)}"
            )
        return name
