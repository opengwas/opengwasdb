"""Which allele of a BESD file set's indels is the reference, as a build is told it (ADR 0129).

A `.esi` names an effect allele and another, and neither as the genome's reference, so its
indels are dropped (`indel_reference_undeclared`, ADR 0079). A build that knows better
names a table of them: a tab-separated file, gzipped or not, whose header names at least
`chromosome`, `position`, `ref` and `alt`; other columns are ignored.

* Each row is one indel **in the file set's own assembly**, its position and alleles as the
  `.esi` spells them, with the reference allele under `ref`.
* An indel whose reference is not known is **omitted**, and stays dropped.
* A row that is no indel, or that contradicts another about one pair of alleles, fails the
  read naming the line, as do a column named twice and a cell with a space in it: the table
  decides an effect's sign, so it is never guessed at.

The table says which allele the reference is and nothing else. The build still checks that
allele against GRCh38, and drops the row where the genome does not carry it.
"""

from __future__ import annotations

import gzip
import hashlib
import io
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from opengwasdb.store_reader.identity import (
    VariantNormalisationError,
    identity_allele,
    normalise_chromosome,
)
from opengwasdb.variants.normalise import allele_fault

#: The columns an indel reference table must name, in its header.
INDEL_REFERENCE_COLUMNS = ("chromosome", "position", "ref", "alt")

#: An indel by its place and its two alleles, sorted: what a `.esi` row can say of it.
_IndelKey = tuple[str, int, str, str]


class IndelReferenceError(ValueError):
    """The table cannot be read as one reference allele per indel."""


@dataclass(eq=False)
class IndelReferences:
    """An indel reference table, held whole: `reference_of` answers for a `.esi` row."""

    path: Path
    _references: dict[_IndelKey, str] = field(init=False, default_factory=dict)
    _sha256: str = field(init=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        content = self.path.read_bytes()  # read once, so the digest is of what is parsed
        self._sha256 = hashlib.sha256(content).hexdigest()
        for line_no, chromosome, position, ref, alt in _iter_rows(self.path, content):
            key = _key(chromosome, position, ref, alt)
            if self._references.setdefault(key, ref) != ref:
                raise IndelReferenceError(
                    f"{self.path}:{line_no}: {chromosome}:{position} {ref}/{alt} is given both "
                    "alleles as its reference; an indel whose reference is not known is "
                    "omitted from the table (ADR 0129)"
                )

    def __len__(self) -> int:
        return len(self._references)

    def reference_of(self, chromosome: str, position: int, a1: str, a2: str) -> str | None:
        """The reference allele of the indel ``a1``/``a2``, or ``None`` where the table
        names none. ``chromosome`` is `normalise_chromosome`'s."""
        return self._references.get(
            _key(chromosome, position, identity_allele(a1), identity_allele(a2))
        )

    def provenance(self, matched: int, undeclared: int) -> dict[str, Any]:
        """The `provenance.indel_references` block: the table, how many of the `.esi`'s
        indel rows it names, and how many it leaves undeclared."""
        return {
            "path": str(self.path),
            "sha256": self._sha256,
            "n_indels": len(self),
            "n_esi_rows_declared": matched,
            "n_esi_rows_undeclared": undeclared,
        }


def effect_is_reference(
    references: IndelReferences | None, chromosome: str, position: int, a1: str, a2: str
) -> bool | None:
    """Whether ``references`` names ``a1``, a `.esi` row's effect allele, its indel's
    reference; ``None`` for alleles of one length, or an indel it does not name."""
    if references is None or len(a1) == len(a2):
        return None
    reference = references.reference_of(chromosome, position, a1, a2)
    return None if reference is None else reference == identity_allele(a1)


def _key(chromosome: str, position: int, one: str, other: str) -> _IndelKey:
    return chromosome, position, min(one, other), max(one, other)


def _iter_rows(path: Path, content: bytes) -> Iterator[tuple[int, str, int, str, str]]:
    """`(line number, chromosome, position, ref, alt)` for every row of ``path``, whose
    bytes are ``content``, checked as it is read."""
    text = gzip.decompress(content) if path.name.endswith(".gz") else content
    with io.TextIOWrapper(io.BytesIO(text), encoding="utf-8", newline="") as handle:
        names = handle.readline().rstrip("\r\n").split("\t")
        columns = _columns(names, path)
        for line_no, line in enumerate(handle, start=2):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != len(names):
                raise IndelReferenceError(
                    f"{path}:{line_no}: {len(fields)} columns, where the header names {len(names)}"
                )
            yield line_no, *_parsed([fields[column] for column in columns], path, line_no)


def _columns(names: list[str], path: Path) -> list[int]:
    wrong = [name for name in INDEL_REFERENCE_COLUMNS if names.count(name) != 1]
    if wrong:
        raise IndelReferenceError(
            f"{path}: header lacks or repeats {wrong}; an indel reference table names each "
            f"of {', '.join(INDEL_REFERENCE_COLUMNS)} once (ADR 0129)"
        )
    return [names.index(name) for name in INDEL_REFERENCE_COLUMNS]


def _parsed(cells: list[str], path: Path, line_no: int) -> tuple[str, int, str, str]:
    """One row's cells, or the build stops naming the line."""
    chromosome, position, ref, alt = cells
    if any(cell != "".join(cell.split()) for cell in cells):
        raise IndelReferenceError(f"{path}:{line_no}: a cell holds a space: {cells}")
    ref, alt = _indel_alleles(ref, alt, path, line_no)
    if not (position.isascii() and position.isdigit()) or int(position) < 1:
        raise IndelReferenceError(f"{path}:{line_no}: position {position!r} is not a position")
    try:
        return normalise_chromosome(chromosome), int(position), ref, alt
    except VariantNormalisationError as refused:
        raise IndelReferenceError(f"{path}:{line_no}: {refused}") from refused


def _indel_alleles(ref: str, alt: str, path: Path, line_no: int) -> tuple[str, str]:
    """One row's alleles as identity spells them, refused unless they are an indel's."""
    fault = allele_fault(ref, alt)
    if fault is not None:
        raise IndelReferenceError(f"{path}:{line_no}: {fault}")
    if len(ref) == len(alt):
        raise IndelReferenceError(
            f"{path}:{line_no}: {ref}/{alt} is no indel; the genome itself says which of two "
            "alleles of one length is the reference"
        )
    return identity_allele(ref), identity_allele(alt)
