"""A Hybrid Store Release's per-variant N, across its two components (ADR 0117, #586).

An Analysis keeps its N when its stored N varies over every row it stores, whichever
component holds the row: an Analysis whose Dense N is one figure and whose Overflow N
another varies. The judge is the model's (`judge_sample_sizes`), handed each Analysis's
Dense rows and its Overflow rows as two components. A flagged Analysis then has a column
of the Dense Component's `n` grid and its cells in the Ragged Overflow's `n` plane, every
other Analysis's Overflow cells holding the missing code.

Each component declares its own half of the plan: the Dense Component `encoding.n_grid`,
the root (the Overflow) `encoding.n`, and both only where an Analysis is flagged
(`component_encodings`). `provenance.sample_size` is the root's, over both.

Pass 2 spills a column's Dense rows' N beside its Dense spill (`spill_column_sizes`), and
its Overflow rows' N inside its Overflow spill (`overflow_spills`), which the fold and the
drop after it rewrite with their rows. The judge reads them back an Analysis at a time,
after the fold, so the build holds the N of its flagged Analyses alone.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.encoding.codec import encode_sample_sizes
from opengwasdb.layouts.build_manifest import ManifestRow
from opengwasdb.layouts.dense.sample_size import (
    SAMPLE_SIZE_SPILL,
    holds_sample_size,
    read_spilled_sample_sizes,
    spill_sample_sizes,
    write_dense_grid,
)
from opengwasdb.layouts.hybrid.overflow_spills import overflow_spill
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.sample_size import (
    SampleSizeJudgement,
    SampleSizeSource,
    StoredSampleSizes,
    judge_sample_sizes,
    refuse_unkept,
    varies,
)
from opengwasdb.store_reader.encoding.plan import (
    N_MISSING,
    NEncoding,
    NGridEncoding,
    StoreEncoding,
)

__all__ = [
    "DENSE",
    "OVERFLOW",
    "component_encodings",
    "dense_columns",
    "judge_hybrid_sample_sizes",
    "load_overflow_whole",
    "overflow_whole",
    "save_overflow_whole",
    "spill_column_sizes",
    "write_dense_grid",
]

#: Each component's place in a Hybrid judgement: the Dense Component, then the Overflow.
DENSE, OVERFLOW = 0, 1


def spill_column_sizes(
    spill_dir: Path,
    col: int,
    dense: tuple[np.ndarray, np.ndarray | None],
    others: Sequence[np.ndarray | None],
    column: str | None,
) -> None:
    """Spill one column's Dense rows (``dense``: their rows and N) and the source column
    its N was read from, where any row the column stores, in either component
    (``others``: its Overflow's and off-reference rows' N), holds one. A column with no N
    spills nothing; one whose N is all off the panel spills no Dense row, and still
    names its column."""
    rows, n = dense
    if not holds_sample_size(n, *others):
        return
    sizes = np.full(len(rows), np.nan) if n is None else n
    spill_sample_sizes(spill_dir, col, rows, sizes, column)


class _SpilledSizes(Mapping[int, tuple[StoredSampleSizes, StoredSampleSizes]]):
    """Each column's N as the spills hold it after the fold, read when it is asked for: the
    Dense rows' and the Overflow rows', by `analysis_index`. Only a column that spilled
    an N (`spill_column_sizes`) is a key."""

    def __init__(self, spill_dir: Path, n_analyses: int) -> None:
        self._spill_dir = spill_dir
        self._columns = [
            col for col in range(n_analyses)
            if (spill_dir / f"{col}{SAMPLE_SIZE_SPILL}").exists()
        ]
        self.column_names: dict[int, str | None] = {}

    def __getitem__(self, col: int) -> tuple[StoredSampleSizes, StoredSampleSizes]:
        spilled = read_spilled_sample_sizes(self._spill_dir, col)
        if spilled is None:
            raise KeyError(col)
        dense, self.column_names[col] = spilled
        return dense, _overflow_sizes(self._spill_dir, col)

    def __iter__(self) -> Iterator[int]:
        return iter(self._columns)

    def __len__(self) -> int:
        return len(self._columns)


def _overflow_sizes(spill_dir: Path, col: int) -> StoredSampleSizes:
    """One column's Overflow rows' N, in Variant Index order, NaN where a row has none."""
    path = overflow_spill(spill_dir, col)
    if not path.exists():
        return StoredSampleSizes.none()
    with np.load(path) as data:
        rows = data["variant_index"].astype(np.int64)
        n = data["n"] if "n" in data.files else np.full(len(rows), np.nan)
    return StoredSampleSizes.sorted(rows, n)


def judge_hybrid_sample_sizes(
    spill_dir: Path,
    analyses: Sequence[Analysis],
    manifest_rows: Sequence[ManifestRow],
    names: tuple[Sequence[str], Sequence[str]],
    *,
    grid: bool,
) -> SampleSizeJudgement:
    """Judge every Analysis's spilled N over both components together (the model's
    judge): which keep it, their rows and whole counts per component, and the provenance
    block. An N below 1 in either component stops the build, naming the row by its
    variant: ``names`` are the Dense Component's rows' and the shared axis's.

    Only a release that holds a grid (``grid``, 0.4.0) keeps N: a 0.3-series build keeps
    none and judges nothing else, and is refused where an Analysis's N varies, rather
    than dropping them (ADR 0117 decision 9)."""
    stored = _SpilledSizes(spill_dir, len(analyses))
    if not grid:
        refuse_unkept(
            [index for index in stored if varies(*(part.n for part in stored[index]))],
            [analysis.analysis_id for analysis in analyses],
            "only a 0.4.0 release stores (ADR 0117); build with --byte-genome and --dbsnp",
        )
        return SampleSizeJudgement((), {}, {}, None)
    return judge_sample_sizes(stored, analyses, _Sources(manifest_rows, stored), names)


class _Sources(Mapping[str, SampleSizeSource]):
    """Each Analysis's N source by id, the column named as its spill named it, read once
    the judge has read that spill."""

    def __init__(self, rows: Sequence[ManifestRow], stored: _SpilledSizes) -> None:
        self._rows = {row.trait_id: (col, row) for col, row in enumerate(rows)}
        self._stored = stored

    def __getitem__(self, analysis_id: str) -> SampleSizeSource:
        col, row = self._rows[analysis_id]
        return SampleSizeSource(
            row.file_path, self._stored.column_names.get(col), row.sample_size_exclusion_reason
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)


def dense_columns(judged: SampleSizeJudgement, n_panel: int) -> list[np.ndarray]:
    """Each flagged Analysis's Dense Component column, for `write_dense_grid`: its Dense
    rows' whole counts coded as they are stored, 4 bytes a cell, the missing code at
    every other of the ``n_panel`` rows. A flagged Analysis whose N is all in the
    Overflow has a column of missing codes."""
    columns = []
    for index in judged.flagged:
        column = np.full(n_panel, N_MISSING, dtype=np.uint32)
        column[judged.rows[index][DENSE]] = encode_sample_sizes(judged.whole[index][DENSE])
        columns.append(column)
    return columns


def overflow_whole(judged: SampleSizeJudgement) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Each kept Analysis's Overflow rows and their whole N, as the judgement rounded
    them, by `analysis_index`: what the Overflow CSR stores (`assemble_overflow_csr`)."""
    return {
        index: (judged.rows[index][OVERFLOW], judged.whole[index][OVERFLOW])
        for index in judged.flagged
    }


def save_overflow_whole(path: Path, kept: Mapping[int, tuple[np.ndarray, np.ndarray]]) -> None:
    """Record ``kept`` (`overflow_whole`) at ``path``, for a resume past the plan."""
    arrays: dict[str, Any] = {}
    for index, (rows, whole) in kept.items():
        arrays[f"rows_{index}"], arrays[f"whole_{index}"] = rows, whole
    np.savez(path, **arrays)


def load_overflow_whole(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """What `save_overflow_whole` recorded at ``path``."""
    with np.load(path) as data:
        indices = sorted(int(name.split("_", 1)[1]) for name in data.files
                         if name.startswith("rows_"))
        return {i: (data[f"rows_{i}"], data[f"whole_{i}"]) for i in indices}


def component_encodings(
    encoding: StoreEncoding, flagged: Sequence[int]
) -> tuple[StoreEncoding, StoreEncoding]:
    """The plan each component declares, from the one plan both share and the flagged
    Analyses: the Dense Component's with `n_grid` and no `n`, the root's (the Overflow's)
    with `n` and no `n_grid`; each without either where no Analysis is flagged."""
    keeps = bool(flagged)
    dense = replace(encoding, n=None, n_grid=NGridEncoding(tuple(flagged)) if keeps else None)
    root = replace(encoding, n=NEncoding() if keeps else None, n_grid=None)
    return dense, root
