"""A Dense component's per-variant N grid (ADR 0117).

An Analysis whose stored row N varies at all is `sample_size_scope=variant_level`
(`sample_size_scope_of`), and keeps that N in a narrow `[n_variants x k]` grid, `n`, one
column per such Analysis, mapped to its `analysis_index` by the plan's `n_grid`. Every
other Analysis stores none and costs nothing: its `sample_size` says all there is.

The N judged and stored are those of the cells the build stores, after normalisation and
admission: a row Admission drops, or a cell left out for its SE, takes its N with it.
Whether they vary is judged on the source's N, before rounding: 1000.1 and 1000.4 vary,
and store 1000 twice. A fractional N is then rounded to the nearest whole count, half to
even, and counted; an N below 1 is not a sample size, and stops the build, naming the
Analysis and the row (ADR 0117).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from opengwasdb.encoding.codec import (
    WholeSampleSizes,
    encode_sample_sizes,
    whole_sample_sizes,
)
from opengwasdb.model.analyses import Analysis, sample_size_scope_of
from opengwasdb.model.enums import SampleSizeScope
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MISSING, NGridEncoding
from opengwasdb.store_reader.layout import ArrayRole


@dataclass(frozen=True)
class SampleSizeSource:
    """Where one Analysis's N comes from: its source and the column its reader read N
    from, None where it has none; or why its N column is not a sample size, from the
    manifest's `sample_size_column_exclusion_reason`, "" where it is one."""

    source_file: str
    column: str | None = None
    exclusion_reason: str = ""


@dataclass(frozen=True)
class SampleSizeGrid:
    """The grid a build writes: its flagged Analyses' columns and their whole counts
    (NaN missing), and the provenance block that says where each came from."""

    analysis_index: tuple[int, ...]
    values: np.ndarray
    provenance: dict[str, Any] | None

    @property
    def encoding(self) -> NGridEncoding | None:
        """The plan's `n_grid`, or None where no Analysis is flagged."""
        return NGridEncoding(self.analysis_index) if self.analysis_index else None


def sample_size_grid(
    columns: Mapping[int, np.ndarray],
    stored: np.ndarray,
    analyses: Sequence[Analysis],
    sources: Mapping[str, SampleSizeSource],
    keys: Sequence[str],
) -> SampleSizeGrid:
    """The grid of the Analyses whose stored N varies.

    ``columns`` holds, by `analysis_index`, the N of each Analysis that read any, NaN
    where its row had none; ``stored`` is the `[variants x analyses]` mask of the cells
    the Store holds, and an N off it is dropped with its cell. ``keys`` name the rows, for
    a refusal; ``sources`` give each Analysis's N source, by id.
    """
    kept: list[int] = []
    values: list[np.ndarray] = []
    entries: list[dict[str, Any]] = []
    for index, held in _held_sample_sizes(columns, stored):
        analysis, cells = analyses[index], stored[:, index]
        _refuse_below_one(held, analysis.analysis_id, keys)
        if _varies(held, cells):
            whole = whole_sample_sizes(held)
            kept.append(index)
            values.append(whole.values)
            entries.append(_provenance_entry(analysis, sources[analysis.analysis_id], cells, whole))
    grid = (
        np.stack(values, axis=1) if values else np.empty((stored.shape[0], 0), dtype=np.float64)
    )
    return SampleSizeGrid(tuple(kept), grid, _provenance(entries, analyses, sources))


def varying_sample_sizes(columns: Mapping[int, np.ndarray], stored: np.ndarray) -> list[int]:
    """The `analysis_index` of each Analysis whose stored N vary, as `sample_size_grid`
    judges them, without rounding, refusing or storing any: what a 0.3-series build, which
    holds no grid, refuses rather than drop (ADR 0117)."""
    return [
        index for index, held in _held_sample_sizes(columns, stored)
        if _varies(held, stored[:, index])
    ]


def _held_sample_sizes(
    columns: Mapping[int, np.ndarray], stored: np.ndarray
) -> Iterator[tuple[int, np.ndarray]]:
    """Each Analysis's N at the cells the Store holds, NaN elsewhere, by `analysis_index`."""
    for index in sorted(columns):
        yield index, np.where(stored[:, index], columns[index], np.nan)


def _varies(held: np.ndarray, cells: np.ndarray) -> bool:
    """Whether the source's N vary, before rounding, over the cells the Analysis stores: a
    row it has no cell at is no row of its own missing an N."""
    return sample_size_scope_of(held[cells]) is SampleSizeScope.VARIANT_LEVEL


def _provenance(
    entries: list[dict[str, Any]],
    analyses: Sequence[Analysis],
    sources: Mapping[str, SampleSizeSource],
) -> dict[str, Any] | None:
    """`provenance.sample_size`: the flagged Analyses' entries, and each Analysis whose
    manifest says its N column is not a sample size; None where there is neither."""
    excluded = [
        {"analysis_id": a.analysis_id, "reason": sources[a.analysis_id].exclusion_reason}
        for a in analyses
        if a.analysis_id in sources and sources[a.analysis_id].exclusion_reason
    ]
    return {"analyses": entries, "excluded": excluded} if entries or excluded else None


def _provenance_entry(
    analysis: Analysis, source: SampleSizeSource, cells: np.ndarray, whole: WholeSampleSizes
) -> dict[str, Any]:
    """One flagged Analysis's `provenance.sample_size.analyses` entry (spec §8). Its
    `declared_sample_size_scope` is the manifest's, which its rows override: null where
    the manifest declares none."""
    n_rows = int(np.count_nonzero(cells))
    return {
        "analysis_id": analysis.analysis_id,
        "declared_sample_size_scope": analysis.sample_size_scope or None,
        "source_file": source.source_file,
        "column": source.column,
        "n_rows": n_rows,
        "n_missing": n_rows - int(np.count_nonzero(~np.isnan(whole.values))),
        "n_rounded": whole.n_rounded,
        "max_rounding": whole.max_rounding,
    }


def _refuse_below_one(held: np.ndarray, analysis_id: str, keys: Sequence[str]) -> None:
    """An N below 1 is no sample size, rounded or not (ADR 0117, spec §7a): the build
    stops, naming the row, unless the manifest says the column is not one."""
    below = np.flatnonzero(held < 1)
    if len(below):
        row = int(below[0])
        raise ValueError(
            f"Analysis {analysis_id!r}: row {keys[row]} holds N {float(held[row])!r}, below "
            f"1, which is no sample size ({len(below)} such row(s)). If the column is not "
            "one, say so in the manifest's sample_size_column_exclusion_reason (ADR 0117)"
        )


def with_sample_size_scopes(analyses: Sequence[Analysis], grid: SampleSizeGrid) -> list[Analysis]:
    """Each Analysis's `sample_size_scope` as the grid says: `variant_level` for a column
    of it, `analysis_level` for every other (spec §8). `sample_size` is kept as given.

    What the stored N show decides, over a manifest's `analysis_level`, which a generator
    writes for every Analysis without reading its rows. A manifest's `variant_level` for
    an Analysis whose stored N do not vary is a claim no column of the grid would back,
    so the build stops rather than drop it or store it unbacked.
    """
    flagged = set(grid.analysis_index)
    unbacked = [
        a.analysis_id
        for index, a in enumerate(analyses)
        if a.sample_size_scope == SampleSizeScope.VARIANT_LEVEL.value and index not in flagged
    ]
    if unbacked:
        raise ValueError(
            f"Analyses {', '.join(unbacked)} declare sample_size_scope=variant_level, but "
            "their stored rows hold no varying N for a Dense Store to keep (ADR 0117)"
        )
    return [
        replace(
            analysis,
            sample_size_scope=(
                SampleSizeScope.VARIANT_LEVEL if index in flagged
                else SampleSizeScope.ANALYSIS_LEVEL
            ).value,
        )
        for index, analysis in enumerate(analyses)
    ]


def write_sample_size_grid(group: Any, grid: SampleSizeGrid) -> None:
    """Write the grid as `n`, `uint32` codes (`encode_sample_sizes`), laid out by its role:
    `[1000, 64]` chunks in `[100000, 1024]` shards (ADR 0117). Nothing where no Analysis
    is flagged."""
    if not grid.analysis_index:
        return
    create_array(
        group,
        N_GRID_ARRAY,
        ArrayRole.DENSE_SAMPLE_SIZE_GRID,
        data=encode_sample_sizes(grid.values),
        fill_value=N_MISSING,
        compressor=compressor(),
    )
