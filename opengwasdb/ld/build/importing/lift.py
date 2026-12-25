"""GRCh37 to GRCh38 with explicit allele and measurement losses (ADR 0101), keyed by CPRA.

Each Pan-UKB row is lifted by its REF span (`opengwasdb.variants.span_lift`; ADR 0108 §3): an
indel by `project_indel_span`, which places, re-anchors, checks and normalises it; an SNV or a
substitution by `span_in_one_block`, reverse-complemented on a `-` block, then `to_cpra` with the
source's REF declared. Both read the Byte Genome. Pan-UKB's REF is declared, so the CPRA's ALT is
the source's ALT: r and AF are for ALT as published, and nothing is negated (`sign` is +1). A row
the lift or the genome refuses is dropped and counted under its reason (ld-store §2, format
0.3.0; ADR 0111)."""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any, Final, TextIO

import numpy as np
import numpy.typing as npt
from ogquery.cpra import CpraResult, CpraStatus, ReferenceSequence, format_cpra, to_cpra
from ogquery.identity import is_primary_contig, normalise_chromosome
from ogquery.ld.store import CpraVariants

from opengwasdb.ld.build.importing.matrix import IntArray
from opengwasdb.ld.build.importing.parts import optional_module
from opengwasdb.ld.format import NEAR_BP
from opengwasdb.ld.store import layout
from opengwasdb.store_reader.identity import AUTOSOMES
from opengwasdb.variants.axis import alid_sort_key
from opengwasdb.variants.ploidy import Zone, zones
from opengwasdb.variants.span_lift import (
    BlockLookup,
    ProjectedIndel,
    SpanDrop,
    project_indel_span,
    pyliftover_blocks,
    reverse_complement,
    span_in_one_block,
)

# The published Pan-UKB LD band: pairs further apart than this in GRCh37 are not measured.
SOURCE_BAND_BP: Final = 10_000_000


@dataclass(frozen=True)
class SourceVariant:
    index: int
    chrom: str
    position: int
    ref: str
    alt: str
    af: float


#: The chromosomes Pan-UKB published LD for: the autosomes and non-PAR X (ADR 0101, ADR 0109).
_IMPORTED = frozenset(AUTOSOMES) | {"X"}


def text_input(path: Path) -> TextIO:
    """The export and FASTA may be plain text or gzip/BGZF."""
    return gzip.open(path, "rt") if path.suffix in (".gz", ".bgz") else path.open()


def variant_chromosomes(path: Path) -> Iterator[tuple[str, list[SourceVariant]]]:
    """Stream Hail's chromosome-contiguous export without retaining genome-wide row objects."""
    seen: set[str] = set()
    for name, rows in groupby(_variant_rows(path), key=lambda row: row.chrom):
        if name in seen:
            raise ValueError(f"{path}: chromosome {name} is not contiguous in the Hail export")
        seen.add(name)
        yield name, list(rows)


def _variant_rows(path: Path) -> Iterator[SourceVariant]:
    indices: set[int] = set()
    with text_input(path) as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            chrom, position = row["locus"].split(":")
            if chrom not in _IMPORTED:
                raise ValueError(f"{path}: unsupported chromosome {chrom}")
            alleles = json.loads(row["alleles"])
            if len(alleles) != 2:
                raise ValueError(f"{path}: row {row['idx']} is not biallelic")
            index = int(row["idx"])
            if index < 0 or index in indices or int(position) < 1:
                raise ValueError(f"{path}: duplicate/invalid index or position at {row['idx']}")
            indices.add(index)
            yield SourceVariant(
                index, chrom, int(position), alleles[0], alleles[1], float(row["AF"])
            )


@dataclass(frozen=True)
class Lifted:
    variants: CpraVariants
    index: IntArray
    source_position: IntArray
    sign: IntArray
    negative_strand: npt.NDArray[np.bool_]

    def __len__(self) -> int:
        return len(self.index)

    @property
    def cpra(self) -> npt.NDArray[np.str_]:
        return self.variants.cpra

    def select(self, mask: npt.NDArray[np.bool_]) -> Lifted:
        v = self.variants
        return Lifted(
            CpraVariants(
                v.chrom[mask],
                v.position[mask],
                v.cpra[mask],
                v.ref[mask],
                v.alt[mask],
                v.alt_frequency[mask],
            ),
            self.index[mask],
            self.source_position[mask],
            self.sign[mask],
            self.negative_strand[mask],
        )


#: Why a lifted row has no CPRA beyond the span lift's own reasons (`SpanDrop`): it lands on
#: another chromosome, inside X's PARs, or has a frequency the store cannot hold; or its CPRA is
#: shared with another lifted row (every member is dropped, as opengwas/ogld#89 measured).
INTO_OTHER_CHROMOSOME: Final = "liftover_other_chromosome"
#: A base of the row's REF span that several chains place: ambiguous, a named loss (ADR 0101),
#: never settled by the highest-scoring chain.
AMBIGUOUS: Final = "liftover_ambiguous"
INTO_PAR: Final = "liftover_into_par"
INVALID_FREQUENCY: Final = "invalid_frequency"
COLLISION: Final = "liftover_identity_collision"


@dataclass(frozen=True)
class LiftedVariant:
    chrom: str
    position: int
    cpra: str
    ref: str
    alt: str
    alt_frequency: float
    source_row: int
    source_position: int
    negative_strand: bool


def _alt_frequency(af: float) -> float | str:
    """Pan-UKB's AF is ALT's, and the CPRA's ALT is the source's ALT; refused where the store's
    float32 cannot hold it inside (0, 1)."""
    if not np.isfinite(af) or not 0 < af < 1:
        return INVALID_FREQUENCY
    stored = layout.FREQUENCY_DTYPE(af)
    if not 0 < stored < 1:
        return INVALID_FREQUENCY
    # float64 is returned: the writer applies this same cast (astype(layout.FREQUENCY_DTYPE)).
    return af


def _project_substitution(
    blocks: BlockLookup, genome: ReferenceSequence, row: SourceVariant
) -> ProjectedIndel | str:
    """An SNV's or substitution's REF span placed in one chain block (`span_in_one_block`),
    reverse-complemented on a `-` block, then its CPRA with REF declared: GRCh38 must carry the
    projected REF (`lift_reference_mismatch`, ADR 0108 ruling 2), and a substitution is
    trimmed."""
    placed = span_in_one_block(blocks, "chr" + row.chrom, row.position, len(row.ref))
    if placed is None:
        return SpanDrop.LIFT_UNMAPPED.value
    target, start, strand = placed
    if not is_primary_contig(target):
        return SpanDrop.LIFT_OFF_PRIMARY.value
    ref, alt = row.ref, row.alt
    if strand == "-":
        ref, alt = reverse_complement(ref), reverse_complement(alt)
    chrom = normalise_chromosome(target)
    return _formed(to_cpra(chrom, start, ref, alt, sequence=genome, declared_ref="a1"), strand)


def _formed(result: CpraResult, strand: str) -> ProjectedIndel | str:
    """A placed SNV's or substitution's CPRA, or its loss: a REF GRCh38 does not carry, or a span
    off its A/C/G/T."""
    if result.status is CpraStatus.REF_MISMATCH:
        return SpanDrop.LIFT_REFERENCE_MISMATCH.value
    if result.status is not CpraStatus.OK:
        return SpanDrop.ALLELE_NOT_REFERENCE.value
    assert result.chrom and result.pos and result.ref and result.alt
    return ProjectedIndel(result.chrom, result.pos, result.ref, result.alt, strand)


@dataclass(frozen=True)
class _Lift:
    """A chain as the import asks it: the block holding a position (`span_lift`'s lookup), and
    how many chains place a position, which a span lift alone would not see."""

    blocks: BlockLookup
    placings: Callable[[str, int], int]

    @classmethod
    def of(cls, engine: Any) -> _Lift:
        def placings(chrom: str, position0: int) -> int:
            return len(engine.convert_coordinate(chrom, position0) or [])

        return cls(pyliftover_blocks(engine), placings)

    def ambiguous(self, row: SourceVariant) -> bool:
        """Whether a base of `row`'s REF span is placed by more than one chain."""
        start = row.position - 1
        return any(
            self.placings("chr" + row.chrom, p) > 1 for p in range(start, start + len(row.ref))
        )


def _project(lift: _Lift, genome: ReferenceSequence, row: SourceVariant) -> ProjectedIndel | str:
    """Where `row` lands on GRCh38 as a CPRA, or the reason it does not."""
    if lift.ambiguous(row):
        return AMBIGUOUS
    blocks = lift.blocks
    if len(row.ref) != len(row.alt):
        projected = project_indel_span(
            blocks, genome, "chr" + row.chrom, row.position, row.ref, row.alt
        )
        return projected.value if isinstance(projected, SpanDrop) else projected
    return _project_substitution(blocks, genome, row)


def _target(row: SourceVariant, lift: _Lift, genome: ReferenceSequence) -> LiftedVariant | str:
    projected = _project(lift, genome, row)
    if isinstance(projected, str):
        return projected
    if projected.chromosome != row.chrom:
        return INTO_OTHER_CHROMOSOME
    if row.chrom == "X" and zones("X", [projected.position])[0] == Zone.DIPLOID:
        # The source's X is non-PAR, its r hemizygous in males: never put it on a diploid PAR
        # variant (ADR 0109).
        return INTO_PAR
    frequency = _alt_frequency(row.af)
    if isinstance(frequency, str):
        return frequency
    return LiftedVariant(
        chrom=row.chrom,
        position=projected.position,
        cpra=format_cpra(projected.chromosome, projected.position, projected.ref, projected.alt),
        ref=projected.ref,
        alt=projected.alt,
        alt_frequency=frequency,
        source_row=row.index,
        source_position=row.position,
        negative_strand=projected.strand == "-",
    )


def _targets(
    rows: list[SourceVariant], lift: _Lift, genome: ReferenceSequence
) -> tuple[list[LiftedVariant], Counter[str]]:
    kept: list[LiftedVariant] = []
    losses: Counter[str] = Counter()
    for row in rows:
        got = _target(row, lift, genome)
        if isinstance(got, str):
            losses[got] += 1
        else:
            kept.append(got)
    return kept, losses


def _without_collisions(kept: list[LiftedVariant]) -> tuple[list[LiftedVariant], int]:
    multiplicity = Counter(row.cpra for row in kept)
    unique = [row for row in kept if multiplicity[row.cpra] == 1]
    return unique, len(kept) - len(unique)


def lift_variants(
    rows: list[SourceVariant], chain: Path, genome: ReferenceSequence
) -> tuple[Lifted, dict[str, int]]:
    """One chromosome's rows lifted to GRCh38 CPRAs against `genome`, and the losses by reason.
    Every member of a CPRA collision is dropped, as in opengwas/ogld#89's measured prototype."""
    if not rows or len({row.chrom for row in rows}) != 1:
        raise ValueError("liftover needs one nonempty chromosome")
    return lifted_table(*RowLift(chain, genome).project(rows))


class RowLift:
    """A chain and a genome opened once, projecting a chromosome's rows a piece at a time (a
    worker process each); `lifted_table` makes the pieces one table."""

    def __init__(self, chain: Path, genome: ReferenceSequence) -> None:
        self._lift = _Lift.of(optional_module("pyliftover").LiftOver(str(chain)))
        self._genome = genome

    def project(self, rows: list[SourceVariant]) -> tuple[list[LiftedVariant], Counter[str]]:
        """Each row's place on GRCh38, and the losses by reason; collisions are not yet found."""
        return _targets(rows, self._lift, self._genome)


def lifted_table(
    kept: list[LiftedVariant], losses: Counter[str]
) -> tuple[Lifted, dict[str, int]]:
    """One chromosome's projected rows as a table in CPRA order. Every member of a CPRA collision
    is dropped and counted, so `kept` must be the whole chromosome's: two pieces can collide."""
    unique, collisions = _without_collisions(kept)
    losses[COLLISION] = collisions
    unique.sort(key=lambda row: alid_sort_key(row.cpra))
    return _table(unique), dict(losses)


def _variants(rows: list[LiftedVariant]) -> CpraVariants:
    return CpraVariants(
        np.array([row.chrom for row in rows], dtype=str),
        np.array([row.position for row in rows], dtype=np.int64),
        np.array([row.cpra for row in rows], dtype=str),
        np.array([row.ref for row in rows], dtype=str),
        np.array([row.alt for row in rows], dtype=str),
        np.array([row.alt_frequency for row in rows], dtype=np.float64),
    )


def _table(rows: list[LiftedVariant]) -> Lifted:
    return Lifted(
        _variants(rows),
        np.array([row.source_row for row in rows], dtype=np.int64),
        np.array([row.source_position for row in rows], dtype=np.int64),
        # r is for ALT as published: no row is negated.
        np.ones(len(rows), dtype=np.int64),
        np.array([row.negative_strand for row in rows], dtype=bool),
    )


def drop_displaced(name: str, table: Lifted, *, target: int, cap: int) -> tuple[Lifted, int]:
    """Drop smaller displaced segments until the complete radius reaches `target`
    (opengwas/ogld#99).

    Ties drop the segment holding the window's lowest GRCh37 position. A zero cap
    refuses with the radius reached (the Near Band text only if it has a hole); a
    positive cap names the segment that cannot be sacrificed. `far_distance` remains the
    sole radius measurement.
    """
    if far_distance(table.source_position, table.variants.position) >= target:
        return table, 0
    order = np.argsort(table.variants.position, kind="stable")
    source = table.source_position[order]
    position = table.variants.position[order]
    keep = _surviving(name, source, position, target, cap)
    radius = far_distance(source[keep], position[keep])
    if radius < target:
        _refuse_radius(name, radius, target)
    selected = np.zeros(len(table), dtype=bool)
    selected[order] = keep
    return table.select(selected), len(table) - int(np.count_nonzero(keep))


def _surviving(
    name: str, source: IntArray, position: IntArray, target: int, cap: int
) -> npt.NDArray[np.bool_]:
    offset_jumps = np.abs(np.diff(source - position)) > 100_000
    segments = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(offset_jumps)])
    keep = np.ones(len(source), dtype=bool)
    while True:
        rows = np.flatnonzero(keep)
        extremes = _first_displaced(source[rows], position[rows], target)
        if extremes is None:
            return keep
        low, high = (segments[rows[extreme]] for extreme in extremes)
        low_count = int(np.count_nonzero(keep & (segments == low)))
        high_count = int(np.count_nonzero(keep & (segments == high)))
        drop = keep & (segments == (low if low_count <= high_count else high))
        if int(np.count_nonzero(drop)) > cap:
            _refuse_cap(name, source, position, drop, keep, cap, target)
        keep &= ~drop


def _first_displaced(source: IntArray, position: IntArray, target: int) -> tuple[int, int] | None:
    """The GRCh37 min/max rows of the first target-radius window outside the source band."""
    start = np.searchsorted(position, position - target, side="left")
    stop = np.arange(len(position), dtype=np.int64)
    low = _range_extreme(source, start, stop, minimum=True)
    high = _range_extreme(source, start, stop, minimum=False)
    bad = np.flatnonzero(source[high] - source[low] > SOURCE_BAND_BP)
    if not len(bad):
        return None
    first = int(bad[0])
    return int(low[first]), int(high[first])


def _range_extreme(source: IntArray, low: IntArray, high: IntArray, *, minimum: bool) -> IntArray:
    """Sparse-table range queries, vectorised across every target window."""
    levels = [np.arange(len(source), dtype=np.int64)]
    step = 1
    while 2 * step <= len(source):
        previous = levels[-1]
        current = previous.copy()
        current[: len(source) - step] = _pick_extreme(
            source, previous[: len(source) - step], previous[step:], minimum=minimum
        )
        levels.append(current)
        step *= 2
    width = high - low + 1
    powers = np.floor(np.log2(width)).astype(np.int64)
    result = np.empty(len(low), dtype=np.int64)
    for power in np.unique(powers):
        at = powers == power
        level = levels[int(power)]
        reach = 1 << int(power)
        result[at] = _pick_extreme(
            source,
            level[low[at]],
            level[high[at] - reach + 1],
            minimum=minimum,
        )
    return result


def _pick_extreme(source: IntArray, left: IntArray, right: IntArray, *, minimum: bool) -> IntArray:
    choose_left = source[left] <= source[right] if minimum else source[left] >= source[right]
    return np.where(choose_left, left, right)


def _refuse_radius(name: str, radius: int, target: int) -> None:
    """The Near Band text only when the Near Band really has a hole (far_bp is inclusive)."""
    if radius < NEAR_BP:
        raise ValueError(f"chromosome {name}: liftover leaves holes in the Near Band")
    raise ValueError(
        f"chromosome {name}: liftover reaches a complete radius of {radius}, "
        f"short of target {target}"
    )


def _refuse_cap(
    name: str,
    source: IntArray,
    position: IntArray,
    drop: npt.NDArray[np.bool_],
    keep: npt.NDArray[np.bool_],
    cap: int,
    target: int,
) -> None:
    if cap == 0:
        _refuse_radius(name, far_distance(source[keep], position[keep]), target)
    count = int(np.count_nonzero(drop))
    raise ValueError(
        f"chromosome {name}: displaced segment has {count} variants, over cap {cap}; "
        f"GRCh37 {int(source[drop].min())}-{int(source[drop].max())}, "
        f"GRCh38 {int(position[drop].min())}-{int(position[drop].max())}, "
        f"needed for target {target}"
    )


def _start_within(target: IntArray, i: int, distance: int, start: int) -> int:
    while start < i and target[start] < target[i] - distance:
        start += 1
    return start


def _add_extreme(queue: deque[int], source: IntArray, i: int, start: int, minimum: bool) -> None:
    while queue and queue[0] < start:
        queue.popleft()
    while queue and ((source[queue[-1]] >= source[i]) == minimum):
        queue.pop()
    queue.append(i)


def _complete(source: IntArray, target: IntArray, distance: int) -> bool:
    low: deque[int] = deque()
    high: deque[int] = deque()
    start = 0
    for i in range(len(target)):
        start = _start_within(target, i, distance, start)
        _add_extreme(low, source, i, start, True)
        _add_extreme(high, source, i, start, False)
        if source[high[0]] - source[low[0]] > SOURCE_BAND_BP:
            return False
    return True


def far_distance(source: IntArray, target: IntArray) -> int:
    """Largest target radius containing no pair outside the published 10 Mb source band."""
    lo, hi = 0, SOURCE_BAND_BP
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _complete(source, target, mid):
            lo = mid
        else:
            hi = mid - 1
    return lo
