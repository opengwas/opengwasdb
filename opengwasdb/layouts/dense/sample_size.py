"""A Dense component's per-variant N grid (ADR 0117).

An Analysis whose stored row N varies at all is `sample_size_scope=variant_level`, and
keeps that N in a narrow `[n_variants x k]` grid, `n`, one column per such Analysis,
mapped to its `analysis_index` by the plan's `n_grid`. Every other Analysis stores none
and costs nothing: its `sample_size` says all there is.

Which Analyses vary, the rounding, the N-below-1 refusal and the provenance block are the
model's (`opengwasdb.model.sample_size`), the one judge every layout calls; this module
lays a Dense component's judged N out as its grid and writes it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.encoding.codec import encode_sample_sizes
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.sample_size import (
    SampleSizeJudgement,
    SampleSizeSource,
    StoredSampleSizes,
    judge_sample_sizes,
    varies,
    with_sample_size_scopes,
)
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MISSING, NGridEncoding
from opengwasdb.store_reader.layout import ArrayRole

__all__ = [
    "SampleSizeGrid",
    "SampleSizeSource",
    "StoredSampleSizes",
    "dense_sample_sizes",
    "grid_of",
    "holds_sample_size",
    "read_spilled_sample_sizes",
    "sample_size_grid",
    "spill_sample_sizes",
    "varying_sample_sizes",
    "write_sample_size_codes",
    "write_sample_size_grid",
]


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


def dense_sample_sizes(
    stored: Mapping[int, StoredSampleSizes],
    n_variants: int,
    analyses: Sequence[Analysis],
    sources: Mapping[str, SampleSizeSource],
    keys: Sequence[str],
    *,
    grid: bool,
) -> tuple[list[Analysis], SampleSizeGrid]:
    """A Dense build's N: its Analyses with the scopes their stored N give them, and the
    grid of those whose N vary (ADR 0117). The one entry point of every Dense builder.

    ``stored`` holds, by `analysis_index`, the stored rows' N of each Analysis that read
    any; ``keys`` name the grid's ``n_variants`` rows, for a refusal; ``sources`` give each
    Analysis's N source, by id. Only a release that holds a grid (``grid``, 0.4.0) keeps
    one: a 0.3-series build writes its Analyses as they came and no grid, and is refused
    where an Analysis's N vary, rather than dropping them.
    """
    if not grid:
        varying = varying_sample_sizes(stored)
        if varying:
            flagged = ", ".join(analyses[i].analysis_id for i in varying)
            raise ValueError(
                f"Analyses {flagged} hold a per-variant N, which only a 0.4.0 release "
                "stores (ADR 0117); build with --byte-genome and --dbsnp"
            )
        return list(analyses), SampleSizeGrid((), np.empty((n_variants, 0)), None)
    sizes = sample_size_grid(stored, n_variants, analyses, sources, keys)
    return with_sample_size_scopes(analyses, sizes.analysis_index), sizes


def sample_size_grid(
    stored: Mapping[int, StoredSampleSizes],
    n_variants: int,
    analyses: Sequence[Analysis],
    sources: Mapping[str, SampleSizeSource],
    keys: Sequence[str],
) -> SampleSizeGrid:
    """The grid of the Analyses whose stored N varies, as `dense_sample_sizes` reads its
    arguments: each such Analysis's whole counts at its stored rows, NaN elsewhere."""
    judged = judge_sample_sizes(
        {index: (sizes,) for index, sizes in stored.items()}, analyses, sources, (keys,)
    )
    return grid_of(judged, n_variants)


def grid_of(judged: SampleSizeJudgement, n_variants: int, *, component: int = 0) -> SampleSizeGrid:
    """A Dense grid from a judgement: each flagged Analysis's whole counts in
    ``component`` (a Hybrid's Dense Component is its first) at its rows there, NaN at
    every other of the ``n_variants``."""
    values: list[np.ndarray] = []
    for index in judged.flagged:
        column = np.full(n_variants, np.nan)
        column[judged.rows[index][component]] = judged.whole[index][component]
        values.append(column)
    grid = np.stack(values, axis=1) if values else np.empty((n_variants, 0), dtype=np.float64)
    return SampleSizeGrid(judged.flagged, grid, judged.provenance)


def varying_sample_sizes(stored: Mapping[int, StoredSampleSizes]) -> list[int]:
    """The `analysis_index` of each Analysis whose stored N vary, as `sample_size_grid`
    judges them, without rounding, refusing or storing any."""
    return [index for index in sorted(stored) if varies(stored[index].n)]


#: The name, after its column's index, of the file a column's stored N is spilled to.
SAMPLE_SIZE_SPILL = ".sample_size.npz"


def spill_sample_sizes(
    spill_dir: Path, col_idx: int, rows: np.ndarray, n: np.ndarray, column: str | None
) -> None:
    """Spill the N of the rows a column stores, in row order, and the source column they
    were read from (``column``), beside the column's spill (ADR 0117). The caller spills
    only a column some row of which holds an N (`holds_sample_size`), so a source with
    none spills nothing."""
    order = np.argsort(rows, kind="stable")
    tmp = spill_dir / f"{col_idx}.sample_size.tmp.npz"
    np.savez(tmp, rows=rows[order], n=n[order], column=np.array(column or ""))
    tmp.replace(spill_dir / f"{col_idx}{SAMPLE_SIZE_SPILL}")


def holds_sample_size(*n: np.ndarray | None) -> bool:
    """Whether any row of any of ``n`` (None: a part with no N) holds an N."""
    return any(part is not None and not bool(np.isnan(part).all()) for part in n)


def read_spilled_sample_sizes(
    spill_dir: Path, col_idx: int
) -> tuple[StoredSampleSizes, str | None] | None:
    """A column's spilled N (`spill_sample_sizes`) and the source column they came from;
    None where it spilled none."""
    path = spill_dir / f"{col_idx}{SAMPLE_SIZE_SPILL}"
    if not path.exists():
        return None
    with np.load(path) as data:
        return StoredSampleSizes(data["rows"], data["n"]), str(data["column"]) or None


def write_sample_size_grid(group: Any, grid: SampleSizeGrid) -> None:
    """Write the grid as `n`, `uint32` codes (`encode_sample_sizes`), laid out by its role:
    `[1000, 64]` chunks in `[100000, 1024]` shards (ADR 0117). Nothing where no Analysis
    is flagged."""
    if not grid.analysis_index:
        return
    write_sample_size_codes(group, encode_sample_sizes(grid.values))


def write_sample_size_codes(group: Any, codes: np.ndarray) -> None:
    """Write a grid's `uint32` codes, one column per flagged Analysis, as `n`
    (`write_sample_size_grid`); nothing where it has no column."""
    if not codes.shape[1]:
        return
    create_array(
        group,
        N_GRID_ARRAY,
        ArrayRole.DENSE_SAMPLE_SIZE_GRID,
        data=codes,
        fill_value=N_MISSING,
        compressor=compressor(),
    )
