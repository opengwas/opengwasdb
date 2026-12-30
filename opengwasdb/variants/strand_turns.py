"""Where GRCh37 and GRCh38 run in opposite directions (ADR 0127).

GRCh38 turned some stretches of GRCh37 round, chiefly on chromosomes 1, 9, 10, 15 and 22.
A variant lifted across one changes strand, and only a lift that says so (the UCSC chain
does) leaves its alleles right. An A/T or C/G SNV gives no sign when it was not.

The table is package data, `grch38-strand-turns.tsv` beside this module, derived once from
UCSC's hg19ToHg38 chain by `derive` (`scripts/derive_grch38_strand_turns.py` writes it, and
its header names the chain and its checksum), so nothing that reads it needs the chain.
"""

from __future__ import annotations

import gzip
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final

import numpy as np

from opengwasdb.store_reader.identity import normalise_chromosome

__all__ = ["CHROMOSOMES", "StrandTurns", "derive", "grch38"]

#: The primary contigs in the order `StrandTurns` numbers them.
CHROMOSOMES: Final = (*(str(n) for n in range(1, 23)), "X", "Y", "MT")
#: Room for one chromosome's positions in one ordered number: GRCh38's longest is 249 Mb.
SPAN: Final = 1_000_000_000
TABLE: Final = Path(__file__).with_name("grch38-strand-turns.tsv")
#: The committed table's sha256: one that lost a row is refused, never read as fewer turns.
TABLE_SHA256: Final = "f1b51840fae0ede54b062657ab886153f90f65bd353449a9f05e5e81bd74a688"
#: Turned blocks this close are one stretch: a chain breaks at every small indel.
JOINED_WITHIN: Final = 1_000


@dataclass(frozen=True)
class StrandTurns:
    """The turned stretches, each as its first and last place, sorted.

    A place is ``chromosome number * SPAN + position``, the number counted in `CHROMOSOMES`.
    """

    starts: np.ndarray
    ends: np.ndarray

    def hold(self, places: np.ndarray) -> np.ndarray:
        """Per place: whether a turned stretch holds it."""
        at = np.searchsorted(self.starts, places, side="right") - 1
        held: np.ndarray = (at >= 0) & (places <= self.ends[np.maximum(at, 0)])
        return held


def grch38() -> StrandTurns:
    """GRCh38's stretches that run against GRCh37, from the committed table."""
    return _read(TABLE, TABLE_SHA256)


@cache
def _read(path: Path, sha256: str) -> StrandTurns:
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != sha256:
        raise ValueError(
            f"{path}: sha256 {found}, but the strand-turn table recorded is {sha256}: a table "
            "that lost a stretch would leave its variants on the wrong strand, so it is not "
            "read; re-derive it with scripts/derive_grch38_strand_turns.py"
        )
    header, *rows = [
        line.split("\t") for line in data.decode().splitlines() if not line.startswith("#")
    ]
    if header != ["contig", "start", "end"]:
        raise ValueError(f"{path}: header {header} is not contig, start, end")
    first = np.array([CHROMOSOMES.index(contig) * SPAN for contig, _, _ in rows], dtype=np.int64)
    starts, ends = (np.array([int(row[i]) for row in rows], dtype=np.int64) for i in (1, 2))
    return StrandTurns(first + starts, first + ends)


def derive(chain: Path) -> list[tuple[str, int, int]]:
    """The stretches of a UCSC over-chain's target assembly that its source reaches on the
    reverse strand, 1-based and inclusive, blocks within `JOINED_WITHIN` bases joined.

    Only chains between primary contigs count: a Store holds no other.
    """
    stretches: list[tuple[int, int, int]] = []
    for number, start, end in sorted(_turned_blocks(chain)):
        if stretches and stretches[-1][0] == number and start - stretches[-1][2] <= JOINED_WITHIN:
            stretches[-1] = (number, stretches[-1][1], max(end, stretches[-1][2]))
        else:
            stretches.append((number, start, end))
    return [(CHROMOSOMES[number], start, end) for number, start, end in stretches]


def _turned_blocks(chain: Path) -> Iterator[tuple[int, int, int]]:
    """Each aligned block of the chains that turn: its target's chromosome number, first
    and last position."""
    turned: tuple[int, int] | None = None
    at = 0
    with gzip.open(chain, "rt", encoding="ascii") as fh:
        for fields in filter(None, map(str.split, fh)):
            if fields[0] == "chain":
                turned, at = _turned_target(fields), int(fields[10])
                continue
            length = int(fields[0])
            if turned:
                number, size = turned
                yield number, size - at - length + 1, size - at
            at += length + (int(fields[2]) if len(fields) == 3 else 0)


def _turned_target(fields: list[str]) -> tuple[int, int] | None:
    """The chromosome number and length of the target of a chain that turns between two
    primary contigs, or ``None`` for any other chain, from its header's ``fields``."""
    source, target = _primary(fields[2]), _primary(fields[7])
    if fields[9] != "-" or source is None or target is None:
        return None
    return CHROMOSOMES.index(target), int(fields[8])


def _primary(contig: str) -> str | None:
    """A chain's contig as a Store names it, or ``None`` for one that is not primary."""
    if "_" in contig:
        return None
    name = normalise_chromosome(contig)
    return name if name in CHROMOSOMES else None
