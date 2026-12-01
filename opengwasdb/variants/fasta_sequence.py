"""The release assembly's sequence, read from an indexed FASTA (issue #479, ADR 0108 §9).

`FastaSequence` is the `ReferenceSequence` (`ogquery.cpra`) of an indexed FASTA, and
defines a sequence's identity, `digest()`, in ADR 0108 §9's words; it raises ogquery's
`ContigNotHeld` and `PositionOutsideContig`, as the byte genome does. pysam is imported
when a FASTA is opened, so importing this module loads no htslib. ADR 0108 §7 ships CPRA
formation's reference as a memory-mapped byte genome read with numpy (`ogquery.genome`,
#517); this reader is how the engine reads the FASTA that genome is derived from
(`opengwasdb byte-genome`), and how the bcftools verification reads GRCh38.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ogquery.cpra import ContigNotHeld, PositionOutsideContig

from opengwasdb.store_reader.identity import (
    VariantNormalisationError,
    chromosome_sort_key,
    is_primary_contig,
    normalise_chromosome,
)

#: How many bases `FastaSequence.digest` reads at a time.
_DIGEST_CHUNK = 1 << 24


class UnindexedFasta(FileNotFoundError):
    """A FASTA without its `.fai` index, which this module never writes beside it."""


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
        import pysam  # on use: importing this module loads no htslib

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
        FASTA holds, in the variant order (1-22, X, Y, MT): the contig's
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
