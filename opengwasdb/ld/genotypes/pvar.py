"""A pvar's header and records as the build and a Genotype Store's validation both read them
(build-inputs §2): one owner below both, so validation judges a fileset by the chromosomes its
pvar names exactly as the build did (#538, ADR 0113 decisions 2 and 3)."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from pathlib import Path
from typing import Final

from ogquery.ld.format import InputError

from opengwasdb.store_reader.identity import (
    AUTOSOMES,
    VariantNormalisationError,
    normalise_chromosome,
)
from opengwasdb.variants.ploidy import NON_AUTOSOMES

#: The columns every pvar needs (build-inputs §2); FILTER and INFO are judged where they are read.
REQUIRED_COLUMNS: Final = ("#CHROM", "POS", "ID", "REF", "ALT")
#: The chromosomes a build holds (ADR 0109): the autosomes, X, Y and MT.
BUILT: Final = frozenset((*AUTOSOMES, *NON_AUTOSOMES))
#: Labels that name a pseudoautosomal region apart from X: plink's `XY` (numeric `25`) and
#: plink2's `--split-par` `PAR1`/`PAR2`. A PAR variant is kept on X (ADR 0109, D3).
_PAR_LABELS: Final = frozenset({"XY", "PAR1", "PAR2", "25", "chrXY", "chr25"})


def pvar_lines(pvar: Path) -> Iterator[tuple[int, str]]:
    """A pvar's lines with their 1-based line numbers, `##` meta lines dropped; a `.pvar.zst`
    is decompressed whole."""
    if pvar.suffix == ".zst":
        # numcodecs, a dependency already, decodes plink2's .pvar.zst; it ships no type stubs.
        zstd = importlib.import_module("numcodecs").Zstd()
        lines: Iterator[str] = iter(bytes(zstd.decode(pvar.read_bytes())).decode().splitlines())
    else:
        lines = (line.rstrip("\n") for line in pvar.open())
    return ((n, line) for n, line in enumerate(lines, 1) if not line.startswith("##"))


def pvar_records(pvar: Path, panel: str) -> tuple[dict[str, int], Iterator[tuple[int, str]]]:
    """A pvar's header columns, by name, and its record lines after it, numbered."""
    lines = pvar_lines(pvar)
    return columns(next(lines, (1, ""))[1].split("\t"), pvar, panel), lines


def pvar_chromosomes(pvar: Path, panel: str) -> list[tuple[str, str]]:
    """Each distinct CHROM label of the pvar's records, in the order first met, with the ID of
    the record it is first met on: a fileset's chromosomes, read from its pvar alone, before any
    genotype is decoded or any variant filtered (#538, ADR 0113 decision 3)."""
    at, lines = pvar_records(pvar, panel)
    chrom, ident = at["#CHROM"], at["ID"]
    seen: dict[str, str] = {}
    for number, line in lines:
        record = fields(line, number, len(at), pvar, panel)
        if record[chrom] not in seen:
            seen[record[chrom]] = record[ident]
    return list(seen.items())


def fields(line: str, number: int, columns: int, pvar: Path, panel: str) -> list[str]:
    """One record's fields; a record with more or fewer than its header's columns is refused,
    since either could be a field moved into the wrong column (a REF read as an ALT)."""
    found = line.split("\t")
    if len(found) != columns:
        raise InputError(
            f"panel {panel}: {pvar.name} line {number} has {len(found)} fields where its "
            f"header has {columns}"
        )
    return found


def columns(header: list[str], pvar: Path, panel: str) -> dict[str, int]:
    """Each column's index; the columns every pvar needs must be there (build-inputs §2)."""
    missing = [name for name in REQUIRED_COLUMNS if name not in header]
    if missing:
        raise InputError(
            f"panel {panel}: {pvar.name} needs the columns {' '.join(REQUIRED_COLUMNS)} FILTER; "
            f"it has no {', '.join(missing)} (build-inputs §2)"
        )
    return {name: header.index(name) for name in header}




def chromosome_of(label: str, record: str, panel: str) -> str:
    """The engine's label of a record's chromosome: an autosome, X, Y or MT (build-inputs §2;
    ADR 0109). A PAR label is refused before the label is normalised: plink's numeric `25` is XY,
    which ADR 0052's alias table would otherwise read as MT."""
    if label in _PAR_LABELS:
        raise InputError(
            f"panel {panel}: record {record} is on chromosome {label}, a pseudoautosomal label; "
            "a PAR variant is kept on X with its X position (ADR 0109, D3): convert without "
            "plink2's --split-par, and with chromosome names, not plink's numeric codes"
        )
    try:
        name = normalise_chromosome(label)
    except VariantNormalisationError as refused:
        raise InputError(f"panel {panel}: record {record}: {refused}") from refused
    if name not in BUILT:
        raise InputError(
            f"panel {panel}: record {record} is on chromosome {label}; a build holds the "
            "autosomes, X, Y and MT only (build-inputs §2)"
        )
    return name


def fileset_chromosomes(pvar: Path, panel: str) -> list[str]:
    """The chromosomes a fileset holds, by its pvar's CHROM labels as the build names them
    (`chromosome_of`), in the order first met: what it holds, whatever the filters kept of it."""
    return [chromosome_of(label, first, panel) for label, first in pvar_chromosomes(pvar, panel)]


__all__ = [
    "BUILT", "REQUIRED_COLUMNS", "chromosome_of", "columns", "fields", "fileset_chromosomes",
    "pvar_chromosomes", "pvar_lines", "pvar_records",
]
