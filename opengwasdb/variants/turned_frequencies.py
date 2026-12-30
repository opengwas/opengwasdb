"""SNVs whose alleles a study's own frequency tells apart, where GRCh38 runs against GRCh37
(ADR 0127).

An A/T or C/G SNV reads the same on either strand, so its frequency is the only thing in its
row that says which allele is which. It says so in a study of any ancestry where one allele
is the rarer in all: those are the SNVs held here, from the five ancestry groups of HGDP and
1000 Genomes, which were called on GRCh38 and never lifted. Some ordinary SNVs are held too.
Their alleles say their strand, so they show whether a study's frequencies are of the allele
it says.

The table is package data, `grch38-turned-frequencies.tsv` beside this module.
`scripts/derive_grch38_turned_frequencies.py` writes it from the groups' LD Stores.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final

import numpy as np

from opengwasdb.variants.strand_turns import CHROMOSOMES, SPAN, grch38

__all__ = ["TurnedFrequencies", "select", "turned_frequencies"]

TABLE: Final = Path(__file__).with_name("grch38-turned-frequencies.tsv")
#: The committed table's sha256: one that changed is refused, never read as other SNVs.
TABLE_SHA256: Final = "f4be8f7246dd560399f65d54915e3ee6dca6b26ba90e893d53c9a19f4edfc4f0"
HEADER: Final = ["contig", "position", "ref", "alt", "lowest", "highest"]
#: How far from a half an allele's frequency is, in every ancestry group, for an SNV to be
#: held; and in a study, for it to say which allele it is of.
TELLS_BEYOND: Final = 0.1
_PALINDROMES = frozenset({"AT", "TA", "CG", "GC"})
#: One ordinary SNV in this many is held: about as many as there are A/T and C/G ones.
ORDINARY_KEPT: Final = 6


@dataclass(frozen=True)
class TurnedFrequencies:
    """The SNVs, sorted by place (`strand_turns.StrandTurns`)."""

    places: np.ndarray
    #: The alternate allele's ASCII byte, and whether it is the rarer in every group.
    alt: np.ndarray
    alt_is_rarer: np.ndarray

    def fits(self, places: np.ndarray, effect: np.ndarray, eaf: np.ndarray) -> np.ndarray:
        """Per row: 1 where ``eaf`` is a frequency its ``effect`` allele (an upper-case
        ASCII byte) can have, 0 where only the other allele can, and -1 where nothing
        tells, as at a place not held here."""
        at = np.minimum(np.searchsorted(self.places, places), len(self.places) - 1)
        with np.errstate(invalid="ignore"):
            told = (self.places[at] == places) & (np.abs(eaf - 0.5) > TELLS_BEYOND)
            told &= (eaf >= 0) & (eaf <= 1)
            effect_is_rarer = (effect == self.alt[at]) == self.alt_is_rarer[at]
            fits = (eaf < 0.5) == effect_is_rarer
        return np.where(told, fits, -1).astype(np.int8)


@cache
def turned_frequencies() -> TurnedFrequencies:
    """The committed table."""
    return _read(TABLE, TABLE_SHA256)


def _read(path: Path, sha256: str) -> TurnedFrequencies:
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != sha256:
        raise ValueError(
            f"{path}: sha256 {found}, but the table recorded is {sha256}: an SNV read with "
            "another's frequency would turn a study's effects round, so it is not read; "
            "re-derive it with scripts/derive_grch38_turned_frequencies.py"
        )
    lines = [line for line in data.decode().splitlines() if not line.startswith("#")]
    header, *rows = csv.reader(lines, delimiter="\t")
    if header != HEADER:
        raise ValueError(f"{path}: header {header} is not {', '.join(HEADER)}")
    places = [CHROMOSOMES.index(contig) * SPAN + int(at) for contig, at, *_ in rows]
    return TurnedFrequencies(
        np.array(places, dtype=np.int64),
        np.array([ord(row[3]) for row in rows], dtype=np.uint8),
        np.array([float(row[5]) < 0.5 for row in rows], dtype=bool),
    )


#: One ancestry group's SNVs: each one's place, ``ref + alt``, and the alternate's frequency.
Group = tuple[np.ndarray, Sequence[str], np.ndarray]
#: An SNV held: its place, ``ref + alt``, and the alternate's lowest and highest frequency.
Told = tuple[int, str, float, float]


def select(groups: Sequence[Group]) -> list[Told]:
    """The SNVs of a turned stretch every one of ``groups`` holds with the same allele the
    rarer, by more than `TELLS_BEYOND`: place, ``ref + alt``, lowest and highest frequency.
    A place holding two SNVs is left out, and all but one in `ORDINARY_KEPT` of the ordinary
    ones."""
    lone = [
        (place, *next(iter(held.items()))) for place, held in _by_place(groups).items()
        if len(held) == 1
    ]
    told = [
        (place, alleles, min(found), max(found)) for place, alleles, found in sorted(lone)
        if len(found) == len(groups) and _one_is_rarer(found)
    ]
    return _thinned(told)


def _thinned(told: list[Told]) -> list[Told]:
    """Every A/T and C/G SNV of ``told``, and one in `ORDINARY_KEPT` of the others."""
    ordinary = [row for row in told if row[1] not in _PALINDROMES]
    return sorted([row for row in told if row[1] in _PALINDROMES] + ordinary[::ORDINARY_KEPT])


def _by_place(groups: Sequence[Group]) -> dict[int, dict[str, list[float]]]:
    """Each turned place's SNVs, and each one's frequency in the groups that hold it."""
    turns = grch38()
    seen: dict[int, dict[str, list[float]]] = {}
    for places, alleles, frequency in groups:
        for i in np.flatnonzero(turns.hold(places)).tolist():
            if len(alleles[i]) == 2:
                at = seen.setdefault(int(places[i]), {})
                at.setdefault(alleles[i], []).append(float(frequency[i]))
    return seen


def _one_is_rarer(found: Sequence[float]) -> bool:
    """Whether the same allele is the rarer at every frequency, by `TELLS_BEYOND`."""
    return max(found) < 0.5 - TELLS_BEYOND or min(found) > 0.5 + TELLS_BEYOND
