"""How many copies of a chromosome a sample carries, by position and sex (ADR 0109; #519).

Each variant lies in one **ploidy zone**:

- `DIPLOID`: the autosomes, and X's two pseudoautosomal regions (PARs): two copies in everyone.
- `X_HEMIZYGOUS`: X outside the PARs: two copies in a female, one in a male.
- `Y_MALE`: Y outside the PARs: one copy, in males only.
- `MT`: one copy in everyone.

The PARs are GRCh38's, as the GRC publishes them, inclusive. A PAR variant is kept on `X` with
its X position (ADR 0109, decision D3; ADR 0052 already has no PAR identity), so a position
inside one of Y's PARs is refused rather than given a zone: a source carrying one has placed a
PAR variant on Y.

This module is the one owner of those boundaries: the LD Store builder counts alleles by zone
(`opengwasdb.ld.build.alleles`), and completion refuses a panel block that crosses a boundary
(`opengwasdb.completion.ld_panel`), because one block must have one ploidy model.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Final

import numpy as np
import numpy.typing as npt

from opengwasdb.store_reader.identity import AUTOSOMES

__all__ = [
    "MALE_X_CODING",
    "HAPLOID_ZONES",
    "NON_AUTOSOMES",
    "X_PARS",
    "Y_PARS",
    "PloidyError",
    "Zone",
    "span_zone",
    "zones",
]


class Zone(IntEnum):
    """A position's ploidy zone (module docstring)."""

    DIPLOID = 0
    X_HEMIZYGOUS = 1
    Y_MALE = 2
    MT = 3


#: GRCh38's pseudoautosomal regions on X, 1-based inclusive: PAR1 and PAR2.
X_PARS: Final = ((10_001, 2_781_479), (155_701_383, 156_030_895))
#: The same regions on Y. Their variants are kept on X, so none is placed on Y.
Y_PARS: Final = ((10_001, 2_781_479), (56_887_903, 57_217_415))

#: How a male's one copy of non-PAR X is written in the dosages r is computed on: as a
#: homozygote, 0 or 2 (owner ruling D1, 28 November 2026; ADR 0109).
MALE_X_CODING: Final = "0/2"

#: The canonical labels off the autosomes, each with a ploidy of its own: what a build holds
#: beyond 1-22, what `variant_filters.ploidy` names, and where a panel block must keep one zone.
NON_AUTOSOMES: Final = ("X", "Y", "MT")
#: The zones with one copy in each sample that has the chromosome: Y and MT, whose MAC floor is
#: the haploid one (ADR 0109).
HAPLOID_ZONES: Final = (Zone.Y_MALE, Zone.MT)
#: The non-autosomes that get a Store of their own, holding one alone (ADR 0109, decision 5 and
#: D5): Y and MT. Each clumps against its own store beside the ancestry's LD Store, and a build of
#: either alone borrows the main Store's PC Check. X is in the ancestry's LD Store.
OWN_STORE: Final = ("Y", "MT")


class PloidyError(ValueError):
    """A chromosome label or position that has no ploidy zone."""


def _in_pars(
    positions: npt.NDArray[np.int64], pars: tuple[tuple[int, int], ...]
) -> npt.NDArray[np.bool_]:
    inside = np.zeros(len(positions), dtype=np.bool_)
    for start, end in pars:
        inside |= (positions >= start) & (positions <= end)
    return inside


def zones(chromosome: str, positions: npt.ArrayLike) -> npt.NDArray[np.int8]:
    """Each position's `Zone` on the canonical `chromosome` (`1`-`22`, `X`, `Y`, `MT`), as int8
    codes that compare equal to the `Zone` members."""
    at = np.asarray(positions, dtype=np.int64)
    if chromosome in AUTOSOMES:
        return np.full(len(at), Zone.DIPLOID, dtype=np.int8)
    if chromosome == "MT":
        return np.full(len(at), Zone.MT, dtype=np.int8)
    if chromosome == "X":
        return np.where(_in_pars(at, X_PARS), Zone.DIPLOID, Zone.X_HEMIZYGOUS).astype(np.int8)
    if chromosome == "Y":
        placed = _in_pars(at, Y_PARS)
        if placed.any():
            raise PloidyError(
                f"Y:{int(at[placed][0])} is inside one of Y's pseudoautosomal regions; a PAR "
                "variant is kept on X with its X position (ADR 0109, D3), never placed on Y"
            )
        return np.full(len(at), Zone.Y_MALE, dtype=np.int8)
    raise PloidyError(
        f"chromosome {chromosome!r} is not a canonical label (1-22, X, Y, MT): normalise it "
        "before asking its ploidy (ADR 0052)"
    )


def _refuse_y_par_span(start: int, end: int) -> None:
    """A Y span holding one of Y's PARs, whose variants are kept on X, is refused."""
    for first, last in Y_PARS:
        if start <= last and first <= end:
            raise PloidyError(
                f"Y:{start}-{end} spans Y's pseudoautosomal region {first:,}-{last:,}, whose "
                "variants are kept on X (ADR 0109, D3); a Y span must lie between Y's PARs"
            )


def span_zone(chromosome: str, start: int, end: int) -> Zone:
    """The one zone every position from `start` to `end` (inclusive) lies in; a span that
    crosses a pseudoautosomal boundary is refused, since it would mix two ploidy models, and so
    is a Y span that holds one of Y's PARs, where no Y variant is placed."""
    if chromosome == "Y":
        _refuse_y_par_span(start, end)
    pars = X_PARS if chromosome == "X" else ()
    near = [p for first, last in pars for p in (first - 1, first, last, last + 1)]
    edges = np.array([start, end, *(p for p in near if start <= p <= end)])
    found = set(zones(chromosome, edges).tolist())
    if len(found) > 1:
        raise PloidyError(
            f"{chromosome}:{start}-{end} crosses a pseudoautosomal boundary (PAR1 "
            f"{X_PARS[0][0]:,}-{X_PARS[0][1]:,}, PAR2 {X_PARS[1][0]:,}-{X_PARS[1][1]:,}); a span "
            "must lie in one ploidy zone (ADR 0109)"
        )
    return Zone(found.pop())
