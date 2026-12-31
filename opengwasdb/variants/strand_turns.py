"""Where GRCh37 and GRCh38 run in opposite directions (ADR 0127).

GRCh38 turned some stretches of GRCh37 round, chiefly on chromosomes 1, 9, 10, 15 and 22.
A variant lifted across one changes strand, and only a lift that says so (the UCSC chain
does) leaves its alleles right. An A/T or C/G SNV gives no sign when it was not.

A place can be reached on both strands, from two places of GRCh37, and which one a lift took
is the lift's choice: UCSC's chains and Ensembl's differ there. Such a stretch is held as
*either*. One that only a turning chain reaches is held as turned, and one that only a
straight chain reaches is not held at all.

The table is package data, `grch38-strand-turns.tsv` beside this module, derived once from
UCSC's hg19ToHg38 chains and Ensembl's GRCh37_to_GRCh38 ones by `derive`
(`scripts/derive_grch38_strand_turns.py` writes it, and its header names both files and their
checksums), so nothing that reads it needs a chain.
"""

from __future__ import annotations

import gzip
import hashlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final

import numpy as np

from opengwasdb.store_reader.identity import normalise_chromosome

__all__ = ["CHROMOSOMES", "StrandTurns", "Stretch", "derive", "grch38"]

#: The primary contigs in the order `StrandTurns` numbers them.
CHROMOSOMES: Final = (*(str(n) for n in range(1, 23)), "X", "Y", "MT")
#: Room for one chromosome's positions in one ordered number: GRCh38's longest is 249 Mb.
SPAN: Final = 1_000_000_000
TABLE: Final = Path(__file__).with_name("grch38-strand-turns.tsv")
#: The committed table's sha256: one that lost a row is refused, never read as fewer turns.
TABLE_SHA256: Final = "41e46629a341a11f994e1a97166501c359011d2ad2b167b49bf3615854ba293c"
#: Blocks this close are one stretch where no chain reaches between them: a chain breaks at
#: every small indel.
JOINED_WITHIN: Final = 1_000
#: What the table says of a stretch: only turned chains reach it, or straight ones do too.
HEADER: Final = ["contig", "start", "end", "strand"]
REVERSE, EITHER = "reverse", "either"


@dataclass(frozen=True)
class StrandTurns:
    """The turned stretches, each as its first and last place, sorted.

    A place is ``chromosome number * SPAN + position``, the number counted in `CHROMOSOMES`.
    """

    starts: np.ndarray
    ends: np.ndarray
    #: Per stretch: whether GRCh37 reaches it on the forward strand too.
    either: np.ndarray

    def at(self, places: np.ndarray) -> np.ndarray:
        """The number of the stretch each place is in, for places a stretch holds."""
        found: np.ndarray = np.searchsorted(self.starts, places, side="right") - 1
        return found

    def hold(self, places: np.ndarray) -> np.ndarray:
        """Per place: whether a turned stretch holds it."""
        at = self.at(places)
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
    if header != HEADER:
        raise ValueError(f"{path}: header {header} is not {', '.join(HEADER)}")
    return _turns(rows)


def _turns(rows: Sequence[Sequence[str]]) -> StrandTurns:
    contigs, starts, ends, strands = zip(*rows, strict=True)
    first = np.array([CHROMOSOMES.index(contig) * SPAN for contig in contigs], dtype=np.int64)
    return StrandTurns(
        first + np.array(starts, dtype=np.int64), first + np.array(ends, dtype=np.int64),
        np.array(strands) == EITHER,
    )


#: A stretch: its contig, its first and last position, and `REVERSE` or `EITHER`.
Stretch = tuple[str, int, int, str]


def derive(ucsc: Path, ensembl: Path) -> list[Stretch]:
    """The stretches of GRCh38 that GRCh37 reaches on the reverse strand, 1-based and
    inclusive, by two sets of chains.

    A stretch is turned where one set's chains reach it on the reverse strand alone and the
    other's do too, or do not reach it; and either where any chain reaches it on the forward
    strand as well. Blocks within `JOINED_WITHIN` bases are joined over a gap no chain
    reaches. Only chains between primary contigs count: a Store holds no other.
    """
    places, reached = _coverage([_blocks(ucsc), _blocks(ensembl)])
    stretches: list[tuple[int, int, bool]] = []
    joins = False
    for start, end, (turned, straight) in zip(places[:-1], places[1:], reached, strict=True):
        if not turned:
            joins = joins and not straight and end - start <= JOINED_WITHIN
            continue
        if joins and stretches[-1][2] == straight:
            stretches[-1] = (stretches[-1][0], int(end) - 1, straight)
        else:
            stretches.append((int(start), int(end) - 1, bool(straight)))
        joins = True
    return [
        (CHROMOSOMES[start // SPAN], start % SPAN, end % SPAN, EITHER if straight else REVERSE)
        for start, end, straight in stretches
    ]


#: A block of a chain in the target: its first and last place, and whether the chain turns.
_Block = tuple[int, int, bool]


def _coverage(chains: Sequence[Iterable[_Block]]) -> tuple[np.ndarray, np.ndarray]:
    """The places at which the blocks reaching the target change, and between each and the
    next, whether any turned block reaches it and whether any straight one does."""
    blocks = [block for each in chains for block in each]
    first, last = (np.array([block[i] for block in blocks], dtype=np.int64) for i in (0, 1))
    turned = np.array([block[2] for block in blocks], dtype=bool)
    places = np.unique(np.concatenate([first, last + 1]))
    change = np.zeros((len(places), 2), dtype=np.int64)
    np.add.at(change, (np.searchsorted(places, first), np.where(turned, 0, 1)), 1)
    np.add.at(change, (np.searchsorted(places, last + 1), np.where(turned, 0, 1)), -1)
    return places, np.cumsum(change, axis=0)[:-1] > 0


def _blocks(chain: Path) -> Iterator[_Block]:
    """Each aligned block of a chain file between two primary contigs."""
    target: tuple[int, int, bool] | None = None
    at = 0
    with gzip.open(chain, "rt", encoding="ascii") as fh:
        for fields in filter(None, map(str.split, fh)):
            if fields[0] == "chain":
                target, at = _target(fields), int(fields[10])
                continue
            length = int(fields[0])
            if target:
                number, size, turned = target
                start = size - at - length if turned else at
                yield number * SPAN + start + 1, number * SPAN + start + length, turned
            at += length + (int(fields[2]) if len(fields) == 3 else 0)


def _target(fields: list[str]) -> tuple[int, int, bool] | None:
    """The chromosome number and length of a chain's target, and whether the chain turns,
    from its header's ``fields``; ``None`` for one not between two primary contigs."""
    source, target = _primary(fields[2]), _primary(fields[7])
    if source is None or target is None:
        return None
    return CHROMOSOMES.index(target), int(fields[8]), fields[9] == "-"


def _primary(contig: str) -> str | None:
    """A chain's contig as a Store names it, or ``None`` for one that is not primary."""
    if "_" in contig:
        return None
    name = normalise_chromosome(contig)
    return name if name in CHROMOSOMES else None
