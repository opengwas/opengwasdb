"""The alignment tool, library form: a user's table spelt as a Store spells it (#518).

`to_cpra` takes a table's columns (chromosome, position, ``a1`` the user's effect allele,
``a2`` and optionally the table's REF) and answers each row's CPRA, REF, ALT,
``effect_is_alt`` and status, as ogquery's `align` does for GRCh38 (ADR 0108 §7: ogquery
owns every CPRA's spelling, so this tool and a Store print one string). Nothing here
forms a CPRA.

The guarantee is per site: each row is spelt as a Store would spell that site. Whether a
build keeps the row also depends on the other rows it sees (two source sites a lift puts on
one GRCh38 site are judged together, spec §4.0), which a table cannot show, so there is no
status for it. ``ref`` takes None or an empty string for "none declared"; the CLI's table
cells also read `.` and `NA` so, but here they are a REF that is neither allele.

For ``assembly="GRCh37"`` the rows are lifted to GRCh38 first, by the engine's own lift
(the chain's blocks, `project_indel_span`'s placement through `lift_batch`): an indel is
placed by its REF span, a substitution by its whole span, an SNV by its base, and a
reverse-strand block reverse-complements the alleles, which is the lift's projection and
not a guess at the user's strand. A row the lift drops (the chain places it nowhere, or
on a contig that is not primary, or an indel it cannot re-anchor) is `LIFT_FAILED`. The
lifted row is then aligned on GRCh38 like any other, so a lifted REF the genome
contradicts is `ref_mismatch` and a lifted span on a gap is `off_sequence`, with one
exception a Store makes too (#540, spec §4.0): a lifted SNV whose declared REF GRCh38 does
not carry, but whose other allele it does, is aligned again with that allele declared, so
it is spelt with REF taken from GRCh38, as a Store keeps it, not `ref_mismatch`. The
effect allele stays the user's ``a1`` throughout: ``effect_is_alt`` says whether it is ALT.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

import numpy as np
import numpy.typing as npt
from ogquery.align import AlignGenome, Alignment, AlignStatus, align, declared_reference
from ogquery.identity import (
    VariantNormalisationError,
    is_primary_contig,
    normalise_allele,
)

#: A GRCh37 row the lift dropped. It is the one status `align` does not have: ogquery
#: reads GRCh38 only.
LIFT_FAILED: Final = "lift_failed"

#: Every status `to_cpra` can give, `align`'s and this tool's own.
STATUSES: Final = (*(status.value for status in AlignStatus), LIFT_FAILED)

if TYPE_CHECKING:
    from opengwasdb.build.liftover import LiftedRow

ASSEMBLIES: Final = ("GRCh38", "GRCh37")

Column = Sequence[str] | npt.NDArray[np.object_]
Refs = Sequence[str | None] | npt.NDArray[np.object_] | None


class UnsupportedAssembly(ValueError):
    """A reference assembly this tool does not align from or to."""


class AlignmentGenome(AlignGenome, Protocol):
    """An alignment reader that declares the reference assembly of its sequence."""

    @property
    def assembly(self) -> str:
        """The target assembly, including for an in-memory reader."""
        ...


def require_grch38_target(genome: AlignmentGenome) -> None:
    """Validate the target independently of the input table's assembly."""
    assembly = getattr(genome, "assembly", None)
    if assembly is None:
        raise UnsupportedAssembly("the target genome must declare GRCh38 as its assembly")
    if assembly != "GRCh38":
        raise UnsupportedAssembly(f"the target genome declares {assembly!r}; expected GRCh38")


class StatusTally:
    """The rows each status holds, counted in one pass over any number of alignments (a
    table aligned in chunks), every one of `STATUSES` named (0 where none)."""

    def __init__(self) -> None:
        self._held = dict.fromkeys(STATUSES, 0)

    def add(self, alignment: Alignment) -> None:
        """Count ``alignment``'s rows; a status outside `STATUSES` is a `KeyError`."""
        for status, n in Counter(alignment.status.tolist()).items():
            self._held[str(status)] += n

    def counts(self) -> dict[str, int]:
        return dict(self._held)

    @property
    def rows(self) -> int:
        return sum(self._held.values())


def status_counts(alignment: Alignment) -> dict[str, int]:
    """How many rows hold each status, every one of `STATUSES` named (0 where none)."""
    tally = StatusTally()
    tally.add(alignment)
    return tally.counts()


def to_cpra(
    genome: AlignmentGenome,
    chrom: Column,
    pos: npt.ArrayLike,
    a1: Column,
    a2: Column,
    ref: Refs = None,
    *,
    assembly: str = "GRCh38",
    chain_file: str | Path | None = None,
) -> Alignment:
    """Align a table to ``genome``: `ogquery.align.align`'s answer for a GRCh38 table,
    with `LIFT_FAILED` for a GRCh37 row the lift drops. The genome must declare
    ``assembly="GRCh38"``, whether it is a Byte Genome or another `AlignmentGenome`.
    The ``assembly`` argument describes the input table's coordinates.

    ``chain_file`` is the hg19→hg38 chain a GRCh37 lift reads (pyliftover's builtin where
    None). It is refused for GRCh38, where nothing is lifted."""
    if assembly not in ASSEMBLIES:
        raise UnsupportedAssembly(f"{assembly!r}: this tool aligns {' or '.join(ASSEMBLIES)}")
    require_grch38_target(genome)
    if assembly == "GRCh38":
        if chain_file is not None:
            raise ValueError("a chain file lifts GRCh37; GRCh38 is not lifted")
        return align(genome, chrom, pos, a1, a2, ref)
    return _from_grch37(genome, chrom, pos, a1, a2, ref, chain_file)


def _from_grch37(
    genome: AlignGenome,
    chrom: Column,
    pos: npt.ArrayLike,
    a1: Column,
    a2: Column,
    ref: Refs,
    chain_file: str | Path | None,
) -> Alignment:
    """A GRCh37 table, lifted row by row and then aligned on GRCh38."""
    from opengwasdb.build.liftover import lift_batch, off_primary_keys

    positions = np.asarray(pos)
    if positions.dtype.kind not in "iu":
        raise TypeError(f"pos must be integers, not {positions.dtype}")
    n = len(chrom)
    # What needs no lift is settled first: a row ogquery would refuse on any assembly.
    sites, settled = _sites(chrom, positions, a1, a2, ref, n)
    batch = lift_batch(
        list(dict.fromkeys(site.source for site in sites.values())),
        from_build="hg19", to_build="hg38", chain_file=chain_file, sequence=genome,
    )
    # A site the chain put on an alt, random or unplaced contig is a drop (#376): ogquery
    # would call it `contig_not_primary`, which says the table's contig is wrong, not the lift.
    off = set(off_primary_keys(batch.rows))
    rows = [
        (i, batch.rows[site.source])
        for i, site in sites.items()
        if site.source in batch.rows and site.source not in off
    ]
    lifted_chrom = [row.chromosome for _, row in rows]
    lifted = _lifted_table(rows, sites)
    positions = np.asarray([row.position for _, row in rows], dtype=np.int64)
    answer = align(genome, lifted_chrom, positions, lifted[0], lifted[1], lifted[2])
    return _merged(n, settled, sites, rows, _reference_changed(genome, lifted_chrom, positions,
                                                               lifted, answer))


def _reference_changed(
    genome: AlignGenome,
    chrom: list[str],
    pos: npt.NDArray[np.int64],
    lifted: tuple[list[str], list[str], list[str | None]],
    answer: Alignment,
) -> Alignment:
    """``answer``, with each lifted SNV whose declared REF GRCh38 does not carry aligned
    again with its other allele declared: where GRCh38 carries that one, the row is spelt
    as a Store keeps it (#540, spec §4.0); elsewhere it stays `ref_mismatch`."""
    a1, a2, ref = lifted
    again = _declared_snv_mismatches(answer, lifted)
    if not again:
        return answer
    other = [a2[i] if ref[i] == a1[i] else a1[i] for i in again]
    retried = align(
        genome, [chrom[i] for i in again], pos[again], [a1[i] for i in again],
        [a2[i] for i in again], other,
    )
    ok = np.flatnonzero(retried.status == AlignStatus.OK)
    return _replaced(answer, np.asarray(again, dtype=np.intp)[ok], retried, ok)


def _declared_snv_mismatches(
    answer: Alignment, lifted: tuple[list[str], list[str], list[str | None]]
) -> list[int]:
    """The rows of ``answer`` that are lifted SNVs whose declared REF GRCh38 does not
    carry: the only shape a Store keeps with REF taken from GRCh38 (#540)."""
    a1, a2, ref = lifted
    return [
        i for i, status in enumerate(answer.status.tolist())
        if status is AlignStatus.REF_MISMATCH and len(a1[i]) == len(a2[i]) == 1
        and ref[i] is not None
    ]


def _replaced(
    answer: Alignment, at: npt.NDArray[np.intp], retried: Alignment, ok: npt.NDArray[np.intp]
) -> Alignment:
    """``answer`` with its rows ``at`` taken from ``retried``'s rows ``ok``."""
    if not len(at):
        return answer
    names = ("cpra", "ref", "alt", "effect_is_alt", "status")
    columns = {name: getattr(answer, name).copy() for name in names}
    for name in names:
        columns[name][at] = getattr(retried, name)[ok]
    return Alignment(**columns)


class _Site:
    """One input row that needs the lift: the tuple the lift takes (an indel's REF first)
    and which of ``a1``, ``a2`` the table declares the reference."""

    __slots__ = ("declared", "source")

    def __init__(self, source: tuple[str, int, str, str], declared: str | None) -> None:
        self.source = source
        self.declared = declared


def _sites(
    chrom: Column, pos: npt.NDArray[np.integer], a1: Column, a2: Column, ref: Refs, n: int
) -> tuple[dict[int, _Site], dict[int, AlignStatus]]:
    """The rows that go to the lift, and the status of every row that cannot: a contig no
    primary assembly holds, an allele ogquery refuses, an indel with no declared reference."""
    columns = {"a1": a1, "a2": a2, "pos": pos, **({} if ref is None else {"ref": ref})}
    for name, column in columns.items():
        if len(column) != n:
            raise ValueError(f"{name} holds {len(column)} rows and chrom {n}: one row each")
    sites: dict[int, _Site] = {}
    settled: dict[int, AlignStatus] = {}
    for i in range(n):
        declared = None if ref is None else ref[i]
        verdict = _prelift(str(chrom[i]), int(pos[i]), a1[i], a2[i], declared)
        if isinstance(verdict, AlignStatus):
            settled[i] = verdict
        else:
            sites[i] = verdict
    return sites, settled


def _prelift(
    chrom: str, pos: int, a1: str, a2: str, ref: str | None
) -> _Site | AlignStatus:
    """One row's site for the lift, or the status it has without one."""
    if not is_primary_contig(chrom):
        return AlignStatus.CONTIG_NOT_PRIMARY
    try:
        first, second = normalise_allele(a1), normalise_allele(a2)
        declared = declared_reference(first, second, ref)
    except VariantNormalisationError:
        return AlignStatus.INVALID_ALLELE
    if first == second:  # the same allele twice: no variant, wherever the chain puts it
        return AlignStatus.INVALID_ALLELE
    if len(first) == len(second):
        return _Site((chrom, pos, first, second), declared)
    if declared is None:
        return AlignStatus.INDEL_UNRESOLVED
    if declared == "a2":
        first, second = second, first  # an indel is lifted REF first
    return _Site((chrom, pos, first, second), declared)


def _lifted_table(
    rows: Sequence[tuple[int, LiftedRow]], sites: dict[int, _Site]
) -> tuple[list[str], list[str], list[str | None]]:
    """The lifted rows' ``a1``, ``a2`` and REF, as GRCh38 reads them.

    A lifted SNV or substitution keeps the table's order (the lift projects ``a1`` and
    ``a2`` as they were); a lifted indel comes back REF first, so ``a1`` is whichever of
    the two the table declared the reference."""
    a1s: list[str] = []
    a2s: list[str] = []
    refs: list[str | None] = []
    for i, row in rows:
        site = sites[i]
        first, second = row.effect_allele, row.other_allele
        indel = len(first) != len(second)
        if indel and site.declared == "a2":
            first, second = second, first
        a1s.append(first)
        a2s.append(second)
        if site.declared is None:
            refs.append(None)
        elif indel:
            refs.append(row.effect_allele)
        else:
            refs.append(first if site.declared == "a1" else second)
    return a1s, a2s, refs


def _merged(
    n: int,
    settled: dict[int, AlignStatus],
    sites: dict[int, _Site],
    rows: Sequence[tuple[int, LiftedRow]],
    answer: Alignment,
) -> Alignment:
    """Every input row's answer: ``settled`` before the lift, ``answer`` after it, and
    `LIFT_FAILED` for a row the lift dropped."""
    cpra = np.full(n, None, dtype=object)
    ref = np.full(n, None, dtype=object)
    alt = np.full(n, None, dtype=object)
    effect = np.full(n, None, dtype=object)
    status = np.full(n, LIFT_FAILED, dtype=object)
    for i, why in settled.items():
        status[i] = why
    at = np.asarray([i for i, _ in rows], dtype=np.intp)
    if len(at):
        cpra[at], ref[at], alt[at] = answer.cpra, answer.ref, answer.alt
        effect[at], status[at] = answer.effect_is_alt, answer.status
    unaccounted = set(range(n)) - set(settled) - set(sites)
    if unaccounted:
        raise AssertionError(f"{len(unaccounted)} rows are neither settled nor sent to the lift")
    return Alignment(cpra, ref, alt, effect, status)
