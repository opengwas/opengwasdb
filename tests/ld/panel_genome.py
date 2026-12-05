"""A Byte Genome for a test fileset, made from its own pvar (ld-store §2, format 0.3.0; #462).

An LD build forms every record's CPRA against a Byte Genome (ADR 0108 §7), and CI has no
GRCh38. A test build is given the genome its fileset's own records imply: each record's REF
written at its span, and `N` everywhere else. So every record whose REF is its pvar's forms its
CPRA unchanged, an indel already left-aligned stays where it is, and a left shift that would
reach a base no record names is `off_sequence`, as it is at a gap in GRCh38. Where two records
disagree on a base, the shorter REF is written and the other record's REF is not the genome's,
as it would not be on GRCh38.

`genome_for` caches by the records the pvars place, so the Test Panel's genome is written once a
session, a test that rewrites a pvar's other columns shares the genome of the records it keeps,
and one that moves or rewrites a REF gets its own. Its digest is not GRCh38's, which no test needs.
`with_base` writes a copy with one base changed, for a record the genome must not carry.

On the IEU node the Test Panel's CPRAs against the installed GRCh38 Byte Genome equal those
against this genome (`test_panel_genome_matches_grch38`, realdata).
"""

from __future__ import annotations

import atexit
import hashlib
import importlib
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Final

import numpy as np
from ogquery.genome import write_byte_genome
from ogquery.identity import is_primary_contig, normalise_chromosome

from opengwasdb.variants.normalise import chromosome_rank

_DIRECTORY: Final = Path(tempfile.mkdtemp(prefix="panel-genome-"))
# Every pytest worker imports this; a directory left behind is up to 1.6 GB.
atexit.register(shutil.rmtree, _DIRECTORY, True)
_MADE: dict[str, Path] = {}
#: Bases past the last record each contig keeps, so a span near its end is inside the contig.
_TAIL: Final = 64


def _pvar_of(pgen: Path) -> Path:
    plain = pgen.with_suffix(".pvar")
    return plain if plain.exists() else pgen.with_suffix(".pvar.zst")


def _lines(pvar: Path) -> Iterable[str]:
    data = pvar.read_bytes()
    if pvar.suffix == ".zst":
        data = bytes(importlib.import_module("numcodecs").Zstd().decode(data))
    for line in data.decode().splitlines():
        if line and not line.startswith("#"):
            yield line


def records(pgens: Sequence[Path]) -> list[tuple[str, int, str]]:
    """Every record's (chromosome, position, REF) on a primary contig, from the pvars."""
    out = []
    for pgen in pgens:
        for line in _lines(_pvar_of(pgen)):
            chrom, pos, _, ref = (line.split("\t") + ["", "", "", ""])[:4]
            try:
                label, position = normalise_chromosome(chrom), int(pos)
            except ValueError:
                continue  # a record the build refuses, which names it; the genome need not
            if is_primary_contig(label) and ref:
                out.append((label, position, ref.upper()))
    return out


def write_genome(path: Path, placed: Sequence[tuple[str, int, str]]) -> Path:
    """The Byte Genome at `path` holding each (chromosome, position, REF) at its span, `N`
    elsewhere; where two disagree, the shorter REF's bases."""
    by_contig: dict[str, list[tuple[int, str]]] = {}
    # Shorter REFs first: where two synthetic records overlap and disagree (a fixture that spaces
    # its records closer than its indels are long), the SNV keeps its base and the indel is the
    # record the genome does not carry, dropped as `ref_mismatch` like any such record.
    for chrom, pos, ref in sorted(placed, key=lambda r: len(r[2])):
        by_contig.setdefault(chrom, []).append((pos, ref))
    contigs = []
    for chrom in sorted(by_contig, key=chromosome_rank):
        spans = by_contig[chrom]
        length = max(pos + len(ref) for pos, ref in spans) + _TAIL
        bases = np.full(length, ord("N"), dtype=np.uint8)
        for pos, ref in spans:
            at = slice(pos - 1, pos - 1 + len(ref))
            given = np.frombuffer(ref.encode(), dtype=np.uint8)
            held = bases[at]
            clash = (held != ord("N")) & (held != given)
            if not clash.any():
                bases[at] = given
        contigs.append((chrom, [bases.tobytes()]))
    if not contigs:
        # A fixture whose every record the build refuses before it forms a CPRA (a PAR label,
        # say): a genome holds at least one contig, and none of these records reads it.
        contigs.append(("1", [b"N" * _TAIL]))
    return write_byte_genome(path, contigs, assembly="GRCh38", provenance={"test": "panel_genome"})


def genome_for(pgens: Sequence[Path]) -> Path:
    """The Byte Genome the pvars of `pgens` imply, written once per distinct set of records: a
    genome is its records' REFs alone, so pvars that differ only in other columns share one."""
    placed = records(pgens)
    key = hashlib.sha256(repr(sorted(placed)).encode()).hexdigest()
    if key not in _MADE:
        _MADE[key] = write_genome(_DIRECTORY / f"{key}.bytes", placed)
    return _MADE[key]


def with_base(pgens: Sequence[Path], chrom: str, pos: int, base: str, path: Path) -> Path:
    """`genome_for(pgens)`'s genome written at `path` with the base at `chrom:pos` set to
    `base`: a record there no longer carries its REF."""
    placed = [r for r in records(pgens) if (r[0], r[1]) != (chrom, pos)]
    return write_genome(path, [*placed, (chrom, pos, base)])
