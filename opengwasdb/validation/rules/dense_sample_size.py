"""Rules about a Dense component's per-variant N grid (ADR 0117, ADR 0074).

Every rule here is one way the `n` grid could read as plausible sample sizes while
being wrong: a grid the plan does not declare, or of another shape, so a reader
following the plan reads none or the wrong rows; a column given to an Analysis that
says its N is one figure, or none given to one that says its N varies, so a reader
presents the wrong one; a code that is neither a count nor the missing code; a column
holding no N at all, which reads exactly like an Analysis without one; and an N where the
Analysis has no association, which a reader would present beside nothing. One rule,
`sample_size.largest_n`, reads every N a release keeps, its grid's and its sequence's
plane's alike: an Analysis whose largest N is under 1% of its `sample_size` holds a column
that is no sample size (#587), as a build now refuses (`refuse_under_share`).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from opengwasdb.model.enums import SampleSizeScope
from opengwasdb.model.sample_size import under_share
from opengwasdb.store_reader.encoding.plan import (
    N_GRID_ARRAY,
    N_MAX,
    N_MISSING,
    NGridEncoding,
)
from opengwasdb.store_reader.format import parse_format_version
from opengwasdb.validation.rule import Check, Fold, Kind, Rule, Target
from opengwasdb.validation.rules.associations import VALUES_AFTER
from opengwasdb.validation.rules.csr import is_overflow, is_ragged
from opengwasdb.validation.rules.release import REQUIRED
from opengwasdb.validation.rules.sample_size import LENGTH, holds_plane, invalid_codes
from opengwasdb.validation.scans import ASSOCIATIONS, Block

DECLARATION = "dense_sample_size.declaration"
SCOPE = "dense_sample_size.scope"

#: The first format whose Dense component may carry the grid.
_GRID_FORMAT = (0, 4, 0)


def _grid_format(target: Target) -> bool:
    """Whether the release is of a format whose Dense grid may carry an N grid; the
    scope rule judges only those, as a 0.3 `variant_level` says N varies, not held."""
    return parse_format_version(target.store.manifest.format_version) >= _GRID_FORMAT


def declaration(target: Target) -> Iterator[str]:
    """A grid `encoding.n_grid` declares is there, in a 0.4.0 release, `uint32`, one row
    per variant and one column per Analysis it names, each an Analysis of the component.
    An `n` array nothing declares is the plan's fault, `encoding.n`'s."""
    if N_GRID_ARRAY not in target.group:
        yield "data.zarr declares encoding.n_grid but carries no n grid (ADR 0117)"
    else:
        yield from _declared_grid(target)


def _declared_grid(target: Target) -> Iterator[str]:
    """A declared, present grid's format, dtype, shape and column map."""
    declared = target.encoding.n_grid
    assert declared is not None
    if not _grid_format(target):
        yield (
            f"a release of format_version {target.store.manifest.format_version} declares "
            "encoding.n_grid, which only 0.4.0 carries (ADR 0117)"
        )
    yield from _grid_array(target, declared)
    z = target.group["z"]
    beyond = [index for index in declared.analysis_index if index >= int(z.shape[1])]
    if beyond:
        yield (
            f"encoding.n_grid names analysis_index {beyond}, beyond the component's "
            f"{int(z.shape[1])} Analyses"
        )


def _grid_array(target: Target, declared: NGridEncoding) -> Iterator[str]:
    """The declared grid's dtype, fill value and shape."""
    grid, z = target.group[N_GRID_ARRAY], target.group["z"]
    if str(grid.dtype) != declared.dtype:
        yield (
            f"data.zarr/n has dtype {grid.dtype} but the manifest declares "
            f"{declared.kind} ({declared.dtype})"
        )
    if grid.fill_value != N_MISSING:
        yield (
            f"data.zarr/n has fill_value {grid.fill_value}, not the missing code {N_MISSING}: "
            "a chunk never written would read as that N rather than as none (spec §6a)"
        )
    expected = (int(z.shape[0]), len(declared.analysis_index))
    if tuple(int(size) for size in grid.shape) != expected:
        yield (
            f"data.zarr/n has shape {tuple(grid.shape)} but the component's {expected[0]} "
            f"variants and the {expected[1]} Analyses encoding.n_grid names make {expected}"
        )


_VARIANT_LEVEL = SampleSizeScope.VARIANT_LEVEL.value


def scope(target: Target) -> Iterator[str]:
    """A column of the grid is exactly a `variant_level` Analysis (spec §8), both ways: a
    column for an `analysis_level` Analysis is an N a reader would never present, and a
    `variant_level` Analysis with no column says its N varies while holding none."""
    declared = target.encoding.n_grid
    columns = set() if declared is None else set(declared.analysis_index)
    scopes = {
        int(row["analysis_index"]): (row.get("analysis_id", ""), row.get("sample_size_scope", ""))
        for row in target.analyses.rows
    }
    yield from _columns_unflagged(columns, scopes)
    yield from _flagged_without_column(columns, scopes)


def _columns_unflagged(
    columns: set[int], scopes: dict[int, tuple[str, str]]
) -> Iterator[str]:
    for index in sorted(columns):
        analysis, declared_scope = scopes.get(index, ("", ""))
        if declared_scope != _VARIANT_LEVEL:
            yield (
                f"encoding.n_grid gives analysis {analysis!r} (analysis_index {index}) a "
                f"column of the n grid, but it declares sample_size_scope={declared_scope!r}; "
                f"an Analysis with a per-variant N is {_VARIANT_LEVEL} (spec §8)"
            )


def _flagged_without_column(
    columns: set[int], scopes: dict[int, tuple[str, str]]
) -> Iterator[str]:
    for index, (analysis, declared_scope) in sorted(scopes.items()):
        if declared_scope == _VARIANT_LEVEL and index not in columns:
            yield (
                f"analysis {analysis!r} declares sample_size_scope={_VARIANT_LEVEL}, but "
                "encoding.n_grid gives it no column of the n grid, so the Store holds none "
                "of the N it says vary (spec §8)"
            )


def _declares_grid(target: Target) -> bool:
    return target.encoding.n_grid is not None


def holds_grid(target: Target) -> bool:
    """Whether a Dense grid declares and carries the N grid."""
    return target.encoding.n_grid is not None and N_GRID_ARRAY in target.group


def _holds_n(target: Target) -> bool:
    """Whether the codes fold reads this target: a grid that carries the N grid, or a
    Hybrid's Overflow that carries an `n` plane, whose N an empty column may be in."""
    if target.kind is Kind.CSR:
        return is_overflow(target) and holds_plane(target)
    return holds_grid(target)


#: The declaration rules, which the code fold reads after.
CHECKS: tuple[Rule, ...] = (
    Check(
        name=DECLARATION, kinds=Kind.GRID, when=_declares_grid, after=(REQUIRED,),
        run=declaration,
    ),
    # The scope rule reads only the declared column map, never the array, so it judges
    # it even where the declaration rule refuses the array.
    Check(name=SCOPE, kinds=Kind.GRID, when=_grid_format, after=(REQUIRED,), run=scope),
)


@dataclass(frozen=True)
class Held:
    """Each column's cells holding an N (a grid's, or for a Hybrid's Overflow each
    Analysis's); the cells holding nonsense, and those holding an N where the Analysis has
    no association: how many, and the first one's variant row and column. The Overflow's
    nonsense is `sample_size.codes`'s to report."""

    per_column: np.ndarray = field(default_factory=lambda: np.zeros((), dtype=np.int64))
    n_invalid: int = 0
    first_invalid: tuple[int, int] | None = None
    n_unassociated: int = 0
    first_unassociated: tuple[int, int] | None = None

    def __add__(self, other: Held) -> Held:
        return Held(
            self.per_column + other.per_column,
            self.n_invalid + other.n_invalid,
            _first(self.first_invalid, other.first_invalid),
            self.n_unassociated + other.n_unassociated,
            _first(self.first_unassociated, other.first_unassociated),
        )


def _first(a: tuple[int, int] | None, b: tuple[int, int] | None) -> tuple[int, int] | None:
    return a if a is not None else b


def _first_cell(block: Block, invalid: np.ndarray) -> tuple[int, int] | None:
    """The variant row and grid column of a band's first invalid cell, if any."""
    if not invalid.any():
        return None
    row, column = np.unravel_index(int(np.argmax(invalid)), invalid.shape)
    return block.offset // block.n_analyses + int(row), int(column)


def _held(target: Target, block: Block) -> Held:
    if target.kind is Kind.CSR:
        codes = block.n_codes
        if codes is None:
            return Held()
        return Held(block.per_analysis(~invalid_codes(codes) & (codes != N_MISSING)))
    grid = block.n_codes
    declared = target.encoding.n_grid
    if grid is None or declared is None:
        return Held()
    bad = invalid_codes(grid)
    sizes = ~bad & (grid != N_MISSING)
    # The grid's columns are its Analyses' cells: an N beside no association is none of
    # theirs (spec §6a).
    unassociated = sizes & block.z_missing[:, list(declared.analysis_index)]
    return Held(
        np.count_nonzero(sizes, axis=0).astype(np.int64),
        int(np.count_nonzero(bad)),
        _first_cell(block, bad),
        int(np.count_nonzero(unassociated)),
        _first_cell(block, unassociated),
    )


#: Where a Hybrid's first-judged component leaves what it held for the second.
_WAITING = "dense_sample_size.codes/first_component"


def _judge_codes(target: Target, total: Held) -> Iterator[str]:
    """Every code is a sample size or the missing code, and every column holds a size,
    in the grid or, for a Hybrid's, in its Overflow. A Hybrid's columns are judged when
    the second component's pass ends, on what both passes held (ADR 0117): the Overflow's
    plane is read only by its own pass, never a segment at a time here (spec §20)."""
    if target.kind is Kind.GRID:
        yield from _judge_cells(total)
        if not _overflow_read(target):
            yield from _judge_empty(target, total, None)
            return
    root = target.outer_release()
    waiting = root.forget(_WAITING)
    if waiting is None:
        root.remember(_WAITING, lambda: (target, total))
        return
    parts = {target.kind: (target, total), waiting[0].kind: waiting}
    grid, held = parts[Kind.GRID]
    yield from _judge_empty(grid, held, parts[Kind.CSR][1].per_column)


def _overflow_read(target: Target) -> bool:
    """Whether this grid is a Hybrid's Dense Component whose Overflow this fold reads."""
    if not target.is_component:
        return False
    root = target.outer_release()
    return any(child.kind is Kind.CSR and _holds_n(child) for child in root.children)


def _judge_cells(total: Held) -> Iterator[str]:
    """Every code of the grid is a sample size or the missing code, and none sits beside
    no association."""
    if total.n_invalid and total.first_invalid is not None:
        row, column = total.first_invalid
        yield (
            f"data.zarr/n holds {total.n_invalid} cell(s) that are neither a sample size from "
            f"1 to {N_MAX} nor the missing code {N_MISSING} (first at variant row {row}, "
            f"column {column})"
        )
    if total.n_unassociated and total.first_unassociated is not None:
        row, column = total.first_unassociated
        yield (
            f"data.zarr/n holds {total.n_unassociated} sample size(s) where the Analysis has "
            f"no association, which hold the missing code (first at variant row {row}, "
            f"column {column}; spec §6a)"
        )


def _judge_empty(target: Target, total: Held, overflow: np.ndarray | None) -> Iterator[str]:
    """Every grid column holds a size, or its Analysis holds one in ``overflow``, the
    Hybrid's Overflow's count of N per Analysis (None for a Dense release)."""
    empty = _empty_columns(target, total, overflow)
    if empty:
        yield (
            f"data.zarr/n holds no sample size at all for analysis_index {empty}; a column "
            "of missing codes reads exactly like an Analysis without one, and no build "
            "writes it (ADR 0117)"
        )


def _empty_columns(target: Target, total: Held, overflow: np.ndarray | None) -> list[int]:
    """The analysis_index of each grid column that holds no sample size, where the
    Analysis has none in a Hybrid's Overflow either: a flagged Analysis whose N is all off
    its Dense Component's panel has an empty column (ADR 0117)."""
    declared = target.encoding.n_grid
    assert declared is not None
    held = np.zeros(len(declared.analysis_index), dtype=np.int64) + total.per_column
    empty = [declared.analysis_index[j] for j in np.flatnonzero(held == 0).tolist()]
    if overflow is None or not overflow.ndim:
        return empty
    return [index for index in empty if index >= len(overflow) or not overflow[index]]


@dataclass(frozen=True)
class Largest:
    """Each Analysis's largest stored N so far, by `analysis_index`; 0 where it holds none."""

    per_analysis: np.ndarray = field(default_factory=lambda: np.zeros((), dtype=np.int64))

    def __add__(self, other: Largest) -> Largest:
        return Largest(np.maximum(self.per_analysis, other.per_analysis))


def _keeps_n(target: Target) -> bool:
    """Whether the largest-N fold reads this target: a grid that carries the N grid, or a
    Ragged release's or a Hybrid's Overflow's `n` plane."""
    if target.kind is Kind.CSR:
        return (is_ragged(target) or is_overflow(target)) and holds_plane(target)
    return holds_grid(target)


def _largest(target: Target, block: Block) -> Largest:
    """The largest N each Analysis holds in a band: of its grid column, or its cells of a
    sequence window. A code that is no sample size is `codes`' to report, and is skipped."""
    codes = block.n_codes
    if codes is None:
        return Largest()
    sizes = np.where(invalid_codes(codes) | (codes == N_MISSING), 0, codes).astype(np.int64)
    out = np.zeros(block.n_analyses, dtype=np.int64)
    if target.kind is Kind.CSR:
        assert block.analysis is not None, "a sequence window names each cell's Analysis"
        np.maximum.at(out, block.analysis, sizes)
        return Largest(out)
    declared = target.encoding.n_grid
    if declared is None or not sizes.size:
        return Largest(out)
    out[list(declared.analysis_index)] = sizes.max(axis=0)
    return Largest(out)


#: Where the first of a Hybrid's two components holding N leaves its largest N.
_LARGEST_WAITING = "sample_size.largest_n/first_component"


def _judge_largest(target: Target, total: Largest) -> Iterator[str]:
    """Each Analysis's largest N, over every component of its release that keeps N, is at
    least 1% of its `sample_size` (#587). A Hybrid whose two components both keep N is
    judged when the second's pass ends, on both."""
    root = target.outer_release()
    if _both_components_keep_n(root):
        waiting = root.forget(_LARGEST_WAITING)
        if waiting is None:
            root.remember(_LARGEST_WAITING, lambda: total)
            return
        total = total + waiting
    yield from _under_share(target, total.per_analysis)


def _both_components_keep_n(root: Target) -> bool:
    """Whether two of the release's targets keep N this fold reads: a Hybrid's Dense grid
    and its Overflow's plane."""
    readers = [t for t in _descendants(root) if t.kind in (Kind.GRID, Kind.CSR) and _keeps_n(t)]
    return len(readers) == 2


def _descendants(target: Target) -> Iterator[Target]:
    for child in target.children:
        yield child
        yield from _descendants(child)


def _under_share(target: Target, largest: np.ndarray) -> Iterator[str]:
    """One finding per Analysis whose largest N is under 1% of its usable `sample_size`."""
    for row in target.analyses.rows:
        index = int(row["analysis_index"])
        held = int(largest[index]) if largest.ndim and index < len(largest) else 0
        if held and under_share(held, row.get("sample_size", "")):
            yield (
                f"analysis {row.get('analysis_id', '')!r} keeps a per-variant N whose largest "
                f"is {held}, under 1% of its sample_size {row.get('sample_size')}: the column "
                "it was read from is no sample size, which a build refuses unless the "
                "manifest's sample_size_column_exclusion_reason says so (#587, ADR 0117)"
            )


#: The value rules, which read the grid, and a Ragged release's or a Hybrid's Overflow
#: plane, in the association scan's one pass over each.
RULES: tuple[Rule, ...] = (
    Fold(
        name="dense_sample_size.codes",
        kinds=Kind.GRID | Kind.CSR,
        when=_holds_n,
        after=(*VALUES_AFTER, DECLARATION, LENGTH),
        scan=ASSOCIATIONS,
        zero=Held(),
        measure=_held,
        judge=_judge_codes,
    ),
    Fold(
        name="sample_size.largest_n",
        kinds=Kind.GRID | Kind.CSR,
        when=_keeps_n,
        after=(*VALUES_AFTER, DECLARATION, LENGTH),
        scan=ASSOCIATIONS,
        zero=Largest(),
        measure=_largest,
        judge=_judge_largest,
    ),
)
