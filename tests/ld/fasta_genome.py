"""A Byte Genome from a fixture FASTA, for the Pan-UKB import's tests (#462).

The import forms every lifted row's CPRA against a Byte Genome (ADR 0108 §7). Its fixtures carry
small FASTAs (`tests/ld/data/panukb/tiny.fa`, `reference.fa.gz`, and the chrX one a test writes);
this writes each as a Byte Genome once, through ogquery's own writer, so the import reads the same
bases its FASTA reader used to.
"""

from __future__ import annotations

import atexit
import gzip
import hashlib
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Final

from ogquery.genome import write_byte_genome
from ogquery.identity import normalise_chromosome

_DIRECTORY: Final = Path(tempfile.mkdtemp(prefix="fasta-genome-"))
# Every pytest worker imports this; a directory left behind is up to 1.6 GB.
atexit.register(shutil.rmtree, _DIRECTORY, True)
_MADE: dict[str, Path] = {}


def _contigs(fasta: Path) -> Iterator[tuple[str, list[str]]]:
    opened = gzip.open(fasta, "rt") if fasta.suffix == ".gz" else fasta.open()
    with opened as stream:
        label, lines = None, []
        for line in stream:
            if line.startswith(">"):
                if label is not None:
                    yield label, ["".join(lines)]
                label, lines = normalise_chromosome(line[1:].split()[0]), []
            else:
                lines.append(line.strip())
        if label is not None:
            yield label, ["".join(lines)]


def fasta_genome(fasta: Path) -> Path:
    """The Byte Genome of `fasta`'s contigs, written once per distinct FASTA."""
    key = hashlib.sha256(fasta.read_bytes()).hexdigest()
    if key not in _MADE:
        _MADE[key] = write_byte_genome(
            _DIRECTORY / f"{key}.bytes",
            list(_contigs(fasta)),
            assembly="GRCh38",
            provenance={"test": str(fasta.name)},
        )
    return _MADE[key]
