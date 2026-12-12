"""The Hybrid Ragged Overflow, assembled from its Pass 2 spills.

A spill holds what Pass 2's `storable` returned for each column
(`build._stored_parts`): rows already divided by the Analysis's phenotype SD
(ADR 0084). This is therefore a writer of cells already standardised, and says
so with `PhenotypeSd.APPLIED`; dividing again would standardise them twice. It
lives apart from `build.py`, which reads source rows, because only a module on
the stored-cell allowlist may name `APPLIED`
(`tests/test_phenotype_sd_standardisation.py`), and it reads no source row.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter

__all__ = [
    "OVERFLOW_SUFFIX",
    "Overflow",
    "OverflowSpills",
    "assemble_overflow_csr",
    "finish_overflow_spill",
    "load_overflow_spill",
    "mark_column",
    "overflow_spill",
    "overflow_spill_name",
    "replace_overflow_spill",
    "spill_arrays",
    "staged_overflow_spill",
]

#: What names a column's Overflow spill beside its Dense one, `{col}.npz`.
OVERFLOW_SUFFIX = ".ovf"

#: One column's Overflow: `variant_index`, `z`, `se`, `eaf`, parallel, and each row's own
#: N (NaN where it reports none), or None where no row of the column reports one (ADR 0117).
Overflow = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]


def overflow_spill_name(col: int) -> str:
    """The name of column ``col``'s Overflow spill: the one place it is spelt."""
    return f"{col}{OVERFLOW_SUFFIX}.npz"


def overflow_spill(spill_dir: str | Path, col: int) -> Path:
    """Column ``col``'s Overflow spill in ``spill_dir``."""
    return Path(spill_dir) / overflow_spill_name(col)


def staged_overflow_spill(spill_dir: str | Path, col: int) -> Path:
    """Where a rewrite of column ``col``'s Overflow spill waits, whole, to be moved
    over it (`replace_overflow_spill`)."""
    return Path(spill_dir) / f"{col}{OVERFLOW_SUFFIX}.staged.npz"


@dataclass(frozen=True)
class OverflowSpills:
    """A build's Overflow spills: one per Analysis column, in ``spill_dir``."""

    spill_dir: Path
    n_analyses: int


def load_overflow_spill(
    spill_dir: str | Path, col: int, old_to_new: np.ndarray | None = None
) -> Overflow | None:
    """Column ``col``'s Overflow spill, ``None`` when it has none, its
    `variant_index` read through ``old_to_new`` when the axis it was written on has
    since changed. A row ``old_to_new`` sends nowhere (``-1``) is refused: an axis
    that left out a variant a row holds would put the row on another variant."""
    path = overflow_spill(spill_dir, col)
    if not path.exists():
        return None
    with np.load(path) as data:
        index = data["variant_index"].astype(np.int64)
        z, se, eaf = data["z"], data["se"], data["eaf"]
        n = data["n"] if "n" in data.files else None
    if old_to_new is not None:
        index = old_to_new[index]
        if (index < 0).any():
            raise RuntimeError(
                f"{path} holds {int((index < 0).sum())} row(s) on a variant the new "
                "axis does not hold: the axis left out a variant that holds an association"
            )
    return index, z, se, eaf, n


def spill_arrays(overflow: Overflow) -> dict[str, Any]:
    """One column's Overflow as its spill names its arrays: `n` only where a row has one."""
    index, z, se, eaf, n = overflow
    arrays = {"variant_index": index, "z": z, "se": se, "eaf": eaf}
    return arrays if n is None else {**arrays, "n": n}


def mark_column(marker_dir: Path | None, col: int) -> None:
    """Record that column ``col``'s step is done, where a checkpoint keeps the marks."""
    if marker_dir is not None:
        (marker_dir / f"{col}.done").touch()


def replace_overflow_spill(
    spill_dir: Path, col: int, overflow: Overflow, marker_dir: Path | None
) -> None:
    """Rewrite column ``col``'s Overflow spill, resumably: the one convention every
    rewrite of a spill follows (the fold, and the drop after it).

    The new spill is written whole beside the old one (temp then rename), the column
    is marked, and only then is it moved over the old one. A resume never rewrites a
    marked column -- reading it again would apply the change twice -- and finishes an
    interrupted move instead (`finish_overflow_spill`). Without a checkpoint
    (``marker_dir`` None) there is nothing to resume, and the order is the same.
    """
    staged = staged_overflow_spill(spill_dir, col)
    tmp = staged.with_name(f"{staged.stem}.tmp.npz")
    try:
        np.savez(tmp, **spill_arrays(overflow))
        tmp.replace(staged)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    mark_column(marker_dir, col)
    finish_overflow_spill(spill_dir, col)


def finish_overflow_spill(spill_dir: Path, col: int) -> None:
    """Move a marked column's staged spill over its Overflow spill, if a rewrite was
    interrupted between its mark and its move; otherwise nothing is left to do."""
    staged = staged_overflow_spill(spill_dir, col)
    if staged.exists():
        staged.replace(overflow_spill(spill_dir, col))


@dataclass(frozen=True)
class _OverflowColumn:
    """One Analysis's overflow spill, read, sorted and ready for the CSR.

    `eaf` is ``None`` when the column carries no finite frequency, which is
    what the writer turns into an all-NaN row (ADR 0036).
    """

    variant_index: np.ndarray
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray | None


def _assemble_overflow_column(task: tuple[int, str]) -> _OverflowColumn | None:
    """Load and sort one ``.ovf.npz`` column. Runs in a forked worker.

    Returns `None` for a column with no spill file. The spill is *not* deleted
    here: the parent deletes it once the column has been added to the CSR, so a
    failure partway through combination cannot lose a spill that was never
    used.
    """
    col, spill_dir = task
    path = overflow_spill(spill_dir, col)
    if not path.exists():
        return None
    with np.load(path) as data:
        vi = data["variant_index"].astype(np.int32)
        z = data["z"].astype(np.float32)
        se = data["se"].astype(np.float32)
        eaf = data["eaf"].astype(np.float32)
    # Sort by variant_index for consistent within-analysis ordering (matches
    # the ragged BESD builder and lets top-hit CSR cross-validation searchsort).
    order = np.argsort(vi, kind="stable")
    has_eaf = bool(np.isfinite(eaf).any())
    return _OverflowColumn(
        variant_index=vi[order],
        z=z[order],
        se=se[order],
        eaf=eaf[order] if has_eaf else None,
    )


def _judged_sizes(
    col: int, judged: tuple[np.ndarray, np.ndarray], variant_index: np.ndarray
) -> np.ndarray:
    """A kept column's whole N as the judgement rounded them, once (ADR 0117), refused
    unless the judgement's rows are the ones its spill holds, in Variant Index order."""
    rows, whole = judged
    if not np.array_equal(np.asarray(rows, dtype=np.int64), variant_index.astype(np.int64)):
        raise ValueError(
            f"column {col}: the judged Overflow N covers {len(rows)} row(s), not the "
            f"{len(variant_index)} its spill holds; an N out of step would sit under "
            "another variant"
        )
    return np.asarray(whole, dtype=np.float64)


def assemble_overflow_csr(
    spill_dir: Path,
    n_analyses: int,
    n_variants: int,
    n_workers: int = 1,
    *,
    consume_spills: bool = True,
    overflow_n: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[RaggedCSRWriter, np.ndarray]:
    """Assemble the overflow CSR from per-column ``.ovf.npz`` spills, in analysis
    order (so CSR offsets align with analysis_index).

    Also returns a per-column bool array saying which Analyses carried an EAF
    into the *overflow* component. An Analysis can have EAF off-panel and none
    on it, so `eaf_scope` is the union of this and the Dense Component's own
    answer, never either alone (ADR 0036).

    The columns are independent, so `n_workers` > 1 loads and sorts them through
    `ordered_map`, which keeps only a bounded number of results in flight, and
    the parent adds them to the CSR in analysis order. `n_workers <= 1` is the
    serial path.

    ``consume_spills=False`` keeps each plate after it has been added (issue
    #227): the build tail that a checkpoint re-runs wholesale re-assembles the
    CSR, and the assembled writer lives only in memory, so the plates are its
    only durable input. The plates are read and combined identically either
    way -- the two differ in what is left on disk, not in what is written.

    ``overflow_n`` holds, by `analysis_index`, each Analysis that keeps its per-variant N
    (ADR 0117), its Overflow rows and their whole N as the judgement rounded them
    (`overflow_whole`): the CSR takes those, never rounding the spill's again, and every
    other Analysis gives none, whose cells the `n` plane holds as missing.
    """
    csr = RaggedCSRWriter(n_variants)
    column_has_eaf = np.zeros(n_analyses, dtype=bool)
    kept = overflow_n or {}
    tasks = ((col, str(spill_dir)) for col in range(n_analyses))
    for col, result in enumerate(ordered_map(_assemble_overflow_column, tasks, n_workers)):
        if result is None:
            if col in kept:
                _judged_sizes(col, kept[col], np.empty(0, dtype=np.int64))
            csr.add_analysis(
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float32),
                phenotype_sd=PhenotypeSd.APPLIED,
            )
            continue
        column_has_eaf[col] = result.eaf is not None
        n = _judged_sizes(col, kept[col], result.variant_index) if col in kept else None
        csr.add_analysis(
            result.variant_index, result.z, result.se, eaf=result.eaf, n=n,
            phenotype_sd=PhenotypeSd.APPLIED,
        )
        if consume_spills:
            overflow_spill(spill_dir, col).unlink()
    return csr, column_has_eaf
