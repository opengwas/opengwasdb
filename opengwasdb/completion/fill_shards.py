"""Completion's fill shards and its duplicate rule, shared by Dense and Ragged.

A block checkpoint records each fill by its block row, and its block's ALIDs once, because
the union variant axis is built by the parent. Phase 3 resolves the block's ALIDs to axis
rows once a block, gathers each fill's, and writes
each fill as a compact ``(row, analysis, z, se, r2_code)`` record to a shard file on
disk, so it never holds every fill of every block in memory (1954e5d; issue
#424). The layouts differ only in the key a fill is sharded by, the unit each
writes in: Dense writes the completed grid a variant-row band at a time
(`by_row_band`), Ragged writes its association sequence an Analysis at a time
(`by_analysis_batch`).

A cell two blocks fill is resolved by Association Admission's duplicate rule
(D5, ADR 0072) in one place, `apply_fill_batch`: fills that agree on z, SE and r2_pred
code are one fill, and fills that disagree are all dropped, leaving the cell missing
(`clear_conflicted`), every dropped fill logged by `log_dropped` (D8). The
block that starts at a shared endpoint alone fills it (`shared_endpoints`), so
two fills reach a cell only where two blocks overlap elsewhere.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.completion.checkpoint import (
    ALID_DTYPE,
    QUALITY_BELOW_FLOOR,
    QUALITY_N_OBSERVED,
    QUALITY_SCORING,
    is_long,
    scoring_method,
)
from opengwasdb.completion.schema import (
    N_BELOW_FLOOR,
    N_OBSERVED,
    R2_PRED_SCORING,
    has_floor_column,
)
from opengwasdb.encoding import association_codec
from opengwasdb.encoding.association_codec import CellValues
from opengwasdb.encoding.memory import pool_workers
from opengwasdb.encoding.r2_pred import R2_DROPPED, R2_NONE, stored_scores
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.variants.routing import collapse_duplicates

log = logging.getLogger(__name__)

#: ``r2_code`` is the fill's r2_pred code (`opengwasdb.encoding.r2_pred`), as
#: its block checkpoint recorded it (``f_r2``).
FILL_RECORD_DTYPE = np.dtype(
    [("row", np.int32), ("ai", np.int32), ("z", np.float32), ("se", np.float32),
     ("r2_code", np.uint8)]
)
FILL_RECORD_READ_COUNT = 5_000_000

#: The imputed-band value of a cell two fills disagree on, until the band's
#: fills are all applied and the cell is left missing.
CONFLICTED = 2

_QUALITY_BATCH_SIZE = 100_000

#: The shard each fill record goes to, from its axis rows and Analysis indices.
ShardKey = Callable[[np.ndarray, np.ndarray], np.ndarray]

#: ``(analysis_index, block_id, pearson_r, n_imputed, n_missing, n_below_floor,
#: n_observed, r2_pred_scoring)``; the last two a 0.4.0 table's alone (#587).
_QualityRow = tuple[int, str, float | None, int, int, int, int, str | None]

#: One checkpoint's resolved fills: ``(rows, ai, z, se, r2_code)``.
_Fills = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def by_row_band(band_rows: int) -> ShardKey:
    """Shard by variant-row band: Dense writes its grid `band_rows` rows at a time."""

    def key(rows: np.ndarray, _ai: np.ndarray) -> np.ndarray:
        return rows // band_rows

    return key


def by_row_band_and_column(band_rows: int, columns: int, n_analyses: int) -> ShardKey:
    """Shard by variant-row band and column shard: Dense writes a band's columns a part at a
    time (whole column shards of ``columns`` Analyses each), and each part reads the shards
    of its own columns alone. A band's shards are numbered from ``band * column_shards``
    (`band_column_shard`); a record keeps its order within its shard."""
    shards = column_shards(n_analyses, columns)

    def key(rows: np.ndarray, ai: np.ndarray) -> np.ndarray:
        keys: np.ndarray = (rows // band_rows) * shards + ai // columns
        return keys

    return key


def column_shards(n_analyses: int, columns: int) -> int:
    """How many column shards of ``columns`` Analyses ``n_analyses`` takes."""
    return max(-(-n_analyses // columns), 1)


def band_column_shard(band: int, column_shard: int, n_analyses: int, columns: int) -> int:
    """The shard `by_row_band_and_column` keys a band's column shard by."""
    return band * column_shards(n_analyses, columns) + column_shard


def by_analysis_batch(batch_of: np.ndarray) -> ShardKey:
    """Shard by Analysis batch: Ragged writes its sequence an Analysis at a time,
    and `batch_of[analysis]` is the batch whose shard holds that Analysis's fills."""

    def key(_rows: np.ndarray, ai: np.ndarray) -> np.ndarray:
        batches: np.ndarray = batch_of[ai]
        return batches

    return key


class UnionMap(NamedTuple):
    """The union ALID → row lookup, each half sorted by ALID: the ALIDs of
    `ALID_WIDTH` bytes or fewer in a fixed-width array, those longer in another
    as wide as the longest. Neither is cut, so two ALIDs that share their first
    64 bytes are two keys."""

    alids: np.ndarray
    rows: np.ndarray
    long_alids: np.ndarray
    long_rows: np.ndarray

    def resolve(self, d: Any, prefix: str = "f") -> np.ndarray:
        """The union row of each fill of one checkpoint (or each of its records ``prefix``
        names), ``-1`` where no row has its ALID: its block row (``{prefix}_local``) of the
        block's keys, each resolved once (`block_rows`), never once a record (#599)."""
        local: np.ndarray = d[f"{prefix}_local"]
        rows: np.ndarray = self.block_rows(d)[local]
        return rows

    def block_rows(self, d: Any) -> np.ndarray:
        """The union row of each row of one checkpoint's block (`checkpoint.block_key_arrays`),
        ``-1`` where no row has its ALID (or the row names none)."""
        rows = _lookup(self.alids, self.rows, d["b_alid"])
        long_at: np.ndarray = d["b_long_at"]
        rows[long_at] = _lookup(self.long_alids, self.long_rows, d["b_long_alid"])
        return rows


def _lookup(keys: np.ndarray, key_rows: np.ndarray, queries: np.ndarray) -> np.ndarray:
    rows = np.full(len(queries), -1, dtype=np.int64)
    if len(keys) and len(queries):
        idx = np.minimum(np.searchsorted(keys, queries), len(keys) - 1)
        hit = keys[idx] == queries
        rows[hit] = key_rows[idx[hit]]
    return rows


def sorted_union_map(new_alid_to_idx: dict[str, int]) -> UnionMap:
    """The union ALID → row lookup, sorted by ALID, so checkpoint fills (which
    record ALIDs, not rows) resolve to union rows by binary search."""
    # The lists hold references to the axis's own strings, not copies: the axis
    # has tens of millions of ALIDs and only a few thousand are long.
    long_ = [a for a in new_alid_to_idx if is_long(a.encode("utf-8"))]
    long_set = set(long_)
    short = [a for a in new_alid_to_idx if a not in long_set]
    return UnionMap(*_sorted_keys(short, new_alid_to_idx, ALID_DTYPE),
                    *_sorted_keys(long_, new_alid_to_idx, None))


def _sorted_keys(
    alids: list[str], rows_of: dict[str, int], dtype: str | None
) -> tuple[np.ndarray, np.ndarray]:
    """``alids`` as byte strings of ``dtype`` (the longest's width if ``None``),
    sorted, with their rows."""
    encoded = np.fromiter((a.encode("utf-8") for a in alids), dtype=dtype or f"S{_longest(alids)}",
                          count=len(alids))
    rows = np.fromiter((rows_of[a] for a in alids), dtype=np.int32, count=len(alids))
    order = np.argsort(encoded, kind="stable")
    return encoded[order], rows[order]


def _longest(alids: list[str]) -> int:
    return max((len(a.encode("utf-8")) for a in alids), default=1)


def fill_shard_path(fill_shard_dir: Path, band_index: int) -> Path:
    return fill_shard_dir / f"band-{band_index:06d}.bin"


def iter_fill_records(path: Path) -> Iterator[np.ndarray]:
    if not path.exists():
        return
    with open(path, "rb") as fh:
        while True:
            records = np.fromfile(fh, dtype=FILL_RECORD_DTYPE, count=FILL_RECORD_READ_COUNT)
            if len(records) == 0:
                break
            yield records


def insert_completion_quality_batch(db: Any, batch: list[_QualityRow]) -> None:
    """Insert ``batch``; a table without `N_BELOW_FLOOR` (a 0.3 completion's) takes the
    rows without it, and refuses a row that counts a target below a floor it cannot hold."""
    if not batch:
        return
    if has_floor_column(db):
        db.executemany(
            "INSERT INTO completion_quality "
            f"(analysis_index, block_id, pearson_r, n_imputed, n_missing, {N_BELOW_FLOOR}, "
            f"{N_OBSERVED}, {R2_PRED_SCORING}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            batch,
        )
    else:
        floored = [row for row in batch if row[5]]
        if floored:
            raise ValueError(
                f"Analysis {floored[0][0]}, LD block {floored[0][1]}: {floored[0][5]:,} "
                "target(s) below its observed MAF floor, which a 0.3 completion has none of"
            )
        db.executemany(
            "INSERT INTO completion_quality "
            "(analysis_index, block_id, pearson_r, n_imputed, n_missing) "
            "VALUES (?, ?, ?, ?, ?)",
            [row[:5] for row in batch],
        )
    db.commit()


#: What one checkpoint's resolution holds beside the fork's floor
#: (`FORK_FLOOR_BYTES`, which `pool_workers` adds), per byte of checkpoint. A fill is
#: 17 bytes on disk since #599 (its block row, Analysis, z, SE and r2_pred code), loaded
#: whole; the gather of its row and the mask take 9, the resolved fills (rows narrowed
#: to `int32`) and their shard key 25, and pickling them back to the parent 50: about
#: 101 bytes a fill, under 6 per byte of checkpoint. Rounded up to 7.
_RESOLVE_BYTES_PER_CHECKPOINT_BYTE = 7
#: What the parent holds of one checkpoint's result until it appends it: 25
#: bytes a fill of records and shard key, pickled and unpickled, against the
#: 17 a fill takes in the checkpoint.
_RESULT_BYTES_PER_FILL = 50
_CHECKPOINT_BYTES_PER_FILL = 17


def resolve_unit_bytes(largest_checkpoint: int) -> int:
    """Bytes a checkpoint-merge worker holds for the largest checkpoint, beside
    the fork's floor."""
    return _RESOLVE_BYTES_PER_CHECKPOINT_BYTE * largest_checkpoint


def resolve_result_bytes(largest_checkpoint: int) -> int:
    """Bytes the parent holds of one resolved checkpoint, for the largest."""
    return largest_checkpoint * _RESULT_BYTES_PER_FILL // _CHECKPOINT_BYTES_PER_FILL


@dataclass(frozen=True)
class _ShardPlan:
    """What resolving any checkpoint reads: made by the parent and inherited by
    the pool's workers, so the union map is never pickled (#200, story 21)."""

    union: UnionMap
    n_variants: int
    shard_key: ShardKey
    impute_mask: np.ndarray | None
    floored: bool = False


@dataclass(frozen=True)
class _ResolvedCheckpoint:
    """One checkpoint's completion_quality rows and its fills, resolved and keyed,
    and per Analysis the fills it left missing for an SE above `float16`'s range."""

    quality: list[_QualityRow]
    fills: _Fills | None
    shard_ids: np.ndarray | None
    left_out: dict[int, int]


def _resolve_checkpoint(plan: _ShardPlan, ckpt: Path) -> _ResolvedCheckpoint:
    """Read one checkpoint and resolve its fills; runs in a pool worker."""
    with np.load(ckpt, allow_pickle=False) as d:
        _require_r2_codes(d, ckpt)
        quality = _checkpoint_quality_rows(d, plan.impute_mask, floored=plan.floored)
        fills = _resolved_fills(d, plan.union, plan.n_variants, plan.impute_mask)
    fills, quality, left_out = _without_se_out_of_range(fills, quality, ckpt)
    shard_ids = None if fills is None else plan.shard_key(fills[0], fills[1])
    return _ResolvedCheckpoint(quality, fills, shard_ids, left_out)


def _require_r2_codes(d: Any, ckpt: Path) -> None:
    """Refuse a checkpoint whose fills do not each carry one ``uint8`` r2_pred code
    (``f_r2``, ADR 0116 decision 9), an empty one included. A wider code is never
    narrowed: 257 would read as 1."""
    if "f_r2" not in d.files:
        raise ValueError(f"{ckpt} holds no f_r2: its fills carry no r2_pred code")
    codes, fills = d["f_r2"], d["f_local"]
    if codes.dtype != np.uint8:
        raise ValueError(f"{ckpt}: f_r2 is {codes.dtype}, not uint8")
    if codes.shape != fills.shape:
        raise ValueError(
            f"{ckpt}: f_r2 has shape {codes.shape}; its {fills.size:,} fill(s) need "
            f"{fills.shape}, one code per fill"
        )


def _without_se_out_of_range(
    fills: _Fills | None,
    quality: list[_QualityRow],
    ckpt: Path,
) -> tuple[
    _Fills | None,
    list[_QualityRow],
    dict[int, int],
]:
    """The fills a Store holds, the block's quality rows counting them, and per
    Analysis how many it left missing (issue #338).

    `storable` judges the fills, as it judges every cell a writer holds (ADR
    0077): one whose SE is above the largest a `float16` plane holds is an
    association no Store of this format holds, so it is left missing here, where
    a candidate fill becomes the release's -- as the ancestry filter is -- and the
    block's `completion_quality` row counts it missing, not imputed. Dropped
    later, at the write, the table and the arrays would disagree.
    """
    if fills is None:
        return None, quality, {}
    rows, ai, z, se, r2_code = fills
    n_analyses = int(ai.max()) + 1 if ai.size else 0
    judged = association_codec.storable(  # fills are imputed in SD Units: never standardised
        CellValues(z, se), ai, n_analyses, where=f"{ckpt}, the fills",
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    if judged.stored.all():
        return fills, quality, {}
    counts = judged.se_out_of_range
    left_out = {int(a): int(counts[a]) for a in np.flatnonzero(counts)}
    adjusted = []
    for row in quality:
        k = left_out.get(row[0], 0)
        adjusted.append(
            row if not k else (*row[:3], row[3] - k, row[4] + k, *row[5:])
        )
    unaccounted = set(left_out) - {row[0] for row in quality}
    if unaccounted or any(row[3] < 0 for row in adjusted):
        raise ValueError(
            f"{ckpt}: fills left missing for an SE above float16's range are not "
            f"among the imputed cells the block's completion_quality rows count "
            f"(Analyses {sorted(left_out)})"
        )
    keep = judged.stored
    return (rows[keep], ai[keep], z[keep], se[keep], r2_code[keep]), adjusted, left_out


def shard_checkpoint_fills(
    blocks_dir: Path,
    staged: Any,
    union: UnionMap,
    n_variants: int,
    shard_key: ShardKey,
    impute_mask: np.ndarray | None = None,
    n_workers: int = 1,
    *,
    floored: bool = False,
) -> tuple[Path, int, dict[int, int]]:
    """Resolve checkpoint fills into raw shard files, one per `shard_key` value.

    ``floored`` is a 0.4.0 completion's: its checkpoints' rows count the targets below
    each Analysis's observed MAF floor, and one that does not is refused (#565).

    Checkpoints store fill rows by ALID because the union variant axis is built
    by the parent. This pass resolves those ALIDs once, writes compact
    ``(row, analysis, z, se, r2_code)`` records to per-shard files, and streams
    completion_quality directly into SQLite.

    The checkpoints are read and resolved across ``n_workers`` (#321); the
    parent takes them back in checkpoint-name order and is the one writer of
    the shard files and the table, so both hold exactly what one process
    writes, in the same order.

    ``impute_mask`` (bool per analysis; ``None`` = impute all) is applied here,
    because this is where a worker's *candidate* fills become the release's.
    The blocks are imputed for every Analysis and the ancestry-match filter
    (ADR 0028) is decided afterwards, so a nonmatching Analysis arrives with
    both fills and completion-quality rows. Dropping only the fills, later, at
    the write, left ``completion_quality`` -- and through it ``analyses.tsv``'s
    ``completion_n_imputed_total`` and ``eaf_scope`` -- counting cells the
    release does not contain. Filtered once, here, the table and the arrays
    cannot disagree. So is a fill whose SE is above 65,504 (issue #338,
    `_without_se_out_of_range`), counted per Analysis index in the third value.
    """
    fill_shard_dir = staged.path / "fill_shards"
    if fill_shard_dir.exists():
        shutil.rmtree(fill_shard_dir)
    fill_shard_dir.mkdir()

    quality_count = 0
    quality_batch: list[_QualityRow] = []
    left_out: dict[int, int] = {}
    checkpoints = sorted(blocks_dir.glob("*.npz"))
    plan = _ShardPlan(union, n_variants, shard_key, impute_mask, floored)
    workers = _resolve_workers(checkpoints, n_workers)

    with staged.index_connection() as dst_db:
        for resolved in ordered_map(_resolve_checkpoint, checkpoints, workers, shared=plan):
            for analysis, count in resolved.left_out.items():
                left_out[analysis] = left_out.get(analysis, 0) + count
            quality_count += len(resolved.quality)
            _take_resolved(resolved, quality_batch, dst_db, fill_shard_dir)

        insert_completion_quality_batch(dst_db, quality_batch)

    return fill_shard_dir, quality_count, left_out


def _take_resolved(
    resolved: _ResolvedCheckpoint, quality_batch: list[_QualityRow], dst_db: Any,
    fill_shard_dir: Path,
) -> None:
    """One resolved checkpoint's quality rows into the batch, written once it is full, and
    its fills into the shard files."""
    quality_batch.extend(resolved.quality)
    if len(quality_batch) >= _QUALITY_BATCH_SIZE:
        insert_completion_quality_batch(dst_db, quality_batch)
        quality_batch.clear()
    if resolved.fills is not None:
        assert resolved.shard_ids is not None
        _append_to_shards(fill_shard_dir, resolved.fills, resolved.shard_ids)


def _resolve_workers(checkpoints: list[Path], n_workers: int) -> int:
    """The checkpoint merge's worker count: a worker holds a few times its
    checkpoint, the largest of which bounds them all."""
    largest = max((ckpt.stat().st_size for ckpt in checkpoints), default=0)
    return pool_workers(
        n_workers,
        resolve_unit_bytes(largest),
        what="Checkpoint merge",
        unit=f"checkpoint of up to {largest >> 20:,} MiB",
        units=len(checkpoints),
        result_bytes=resolve_result_bytes(largest),
    )


def _checkpoint_quality_rows(
    d: Any, impute_mask: np.ndarray | None, *, floored: bool
) -> list[_QualityRow]:
    """One checkpoint's completion_quality rows, the filtered-out Analyses' left out.

    A 0.4.0 checkpoint (``floored``) that does not count its targets below the floor
    (``q_nfloor``, #565) is refused: a count it does not hold is never taken to be zero. A
    0.3 checkpoint counts none and holds none, as it always has; one that holds the count
    was written by a 0.4.0 completion and is refused."""
    bid = str(d["block_id"][0])
    held = QUALITY_BELOW_FLOOR in d.files
    if held != floored:
        raise ValueError(
            f"the checkpoint of LD block {bid} holds no {QUALITY_BELOW_FLOOR}: it was written "
            "before completion counted the targets below each Analysis's observed MAF floor. "
            "Restart the completion with --overwrite"
            if floored else
            f"the checkpoint of LD block {bid} holds {QUALITY_BELOW_FLOOR}, which a 0.4.0 "
            "completion writes and a 0.3 one cannot resume. Restart the completion with "
            "--overwrite"
        )
    zeros = np.zeros(len(d["q_ai"]), dtype=np.int32)
    below, observed, scoring = (
        (d[QUALITY_BELOW_FLOOR], *_audit_arrays(d, bid)) if floored else (zeros, zeros, zeros)
    )
    return [
        (int(ai), bid, None if not np.isfinite(p) else float(p), int(ni), int(nm), int(nf),
         int(no), scoring_method(int(sc)))
        for ai, p, ni, nm, nf, no, sc in zip(
            d["q_ai"], d["q_pearson"], d["q_nimp"], d["q_nmiss"], below, observed, scoring,
            strict=True,
        )
        if impute_mask is None or impute_mask[int(ai)]
    ]


def _audit_arrays(d: Any, bid: str) -> tuple[np.ndarray, np.ndarray]:
    """A 0.4.0 checkpoint's ``q_nobs`` and ``q_scoring`` (#587); refused by name where it
    holds neither, never read as no tags and no score."""
    missing = [name for name in (QUALITY_N_OBSERVED, QUALITY_SCORING) if name not in d.files]
    if missing:
        raise ValueError(
            f"the checkpoint of LD block {bid} holds no {', '.join(missing)}: it was written "
            "before completion recorded each row's observed tags and scoring method (#587). "
            "Restart the completion with --overwrite"
        )
    return d[QUALITY_N_OBSERVED], d[QUALITY_SCORING]


def _resolved_fills(
    d: Any,
    union: UnionMap,
    n_variants: int,
    impute_mask: np.ndarray | None,
) -> _Fills | None:
    """One checkpoint's fills as ``(rows, ai, z, se, r2_code)``: each ALID resolved to its
    union row, those no row names and the filtered-out Analyses' dropped."""
    if not len(d["f_local"]):
        return None

    resolved = union.resolve(d)
    matched = resolved >= 0
    if not matched.any():
        return None

    rows = resolved[matched].astype(np.int32, copy=False)
    in_bounds = (rows >= 0) & (rows < n_variants)
    if not in_bounds.any():
        return None

    rows = rows[in_bounds]
    ai = d["f_ai"][matched].astype(np.int32, copy=False)[in_bounds]
    z = d["f_z"][matched].astype(np.float32, copy=False)[in_bounds]
    se = d["f_se"][matched].astype(np.float32, copy=False)[in_bounds]
    r2_code = d["f_r2"][matched][in_bounds]
    if impute_mask is not None:
        keep = impute_mask[ai]
        if not keep.any():
            return None
        rows, ai, z, se, r2_code = rows[keep], ai[keep], z[keep], se[keep], r2_code[keep]
    return rows, ai, z, se, r2_code


def _append_to_shards(
    fill_shard_dir: Path,
    fills: _Fills,
    shard_ids: np.ndarray,
) -> None:
    """Append each fill's record to the shard file its key names."""
    rows, ai, z, se, r2_code = fills
    for shard_index in np.unique(shard_ids):
        selected = shard_ids == shard_index
        records = np.empty(int(selected.sum()), dtype=FILL_RECORD_DTYPE)
        records["row"] = rows[selected]
        records["ai"] = ai[selected]
        records["z"] = z[selected]
        records["se"] = se[selected]
        records["r2_code"] = r2_code[selected]
        with open(fill_shard_path(fill_shard_dir, int(shard_index)), "ab") as fh:
            records.tofile(fh)


class FillScores(NamedTuple):
    """A 0.4.0 writer's score band, and the r2_pred code of each fill in the batch.

    Built with `judged`, the one place a fill's score is judged for writing."""

    band: np.ndarray
    code: np.ndarray

    @classmethod
    def judged(cls, band: np.ndarray, fills: np.ndarray, where: str) -> FillScores:
        """``fills``' codes beside ``band``, refused unless every fill carries a stored score
        (`stored_scores`, spec §15.1): a fill with `R2_NONE` would read as an observed cell,
        with a statistic the source never held, and one with `R2_DROPPED` is a fill the
        kernel drops, so either is a defect upstream. ``where`` names the batch."""
        if "r2_code" not in (fills.dtype.names or ()):
            raise ValueError(
                f"{where}: the fills carry no r2_pred code, which a 0.4.0 completion writes "
                "beside every fill; a cell stored without one would read as observed"
            )
        codes = fills["r2_code"]
        bad = ~stored_scores(codes)
        if bad.any():
            first = int(np.flatnonzero(bad)[0])
            at = ", ".join(
                f"{label} {int(fills[field][first]):,}"
                for field, label in (("row", "row"), ("ai", "Analysis"))
                if field in (fills.dtype.names or ())
            )
            raise ValueError(
                f"{where}: {int(bad.sum()):,} fill(s) carry no usable r2_pred code (first: "
                f"{at + ', ' if at else ''}code {int(codes[first])}); a 0.4.0 fill carries a "
                f"code from 1 to {R2_NONE - 1}, since {R2_NONE} would read as observed and "
                f"{R2_DROPPED} is dropped (spec §15.1)"
            )
        return cls(band, codes)


def apply_fill_batch(
    zb: np.ndarray,
    sb: np.ndarray,
    imputed_band: np.ndarray,
    lr: np.ndarray,
    ai: np.ndarray,
    z: np.ndarray,
    se: np.ndarray,
    tally: np.ndarray | None = None,
    *,
    scores: FillScores | None = None,
) -> int:
    """Apply one batch of fill records; returns the net count of cells filled,
    and adds it per Analysis to ``tally`` where one is given (Ragged counts its final
    mask separately and gives none).

    ``scores`` is a 0.4.0 writer's score band with the batch's codes, as one argument so one
    cannot arrive without the other: each cell a fill opens takes the fill's code. Fills agree
    only when z, SE and code are all equal (spec §12), so a cell holds one code or none.

    A cell is a target while the source leaves it missing: unfilled, filled
    by an earlier record, or already in conflict. The batch's own repeats are
    resolved first; a kept fill then fills an open cell, or is compared with
    the fill the cell holds.
    """
    state = imputed_band[lr, ai]
    target = (state > 0) | ~np.isfinite(zb[lr, ai])
    lr, ai, z, se, state = lr[target], ai[target], z[target], se[target], state[target]
    code = None if scores is None else scores.code[target]
    if not len(lr):
        return 0
    found = collapse_duplicates(lr.astype(np.int64) * zb.shape[1] + ai, z, se, code)
    filled = -_mark_conflicted(imputed_band, lr[found.dropped], ai[found.dropped], tally)
    k = found.keep
    lr, ai, z, se, state = lr[k], ai[k], z[k], se[k], state[k]
    open_ = state == 0
    zb[lr[open_], ai[open_]] = z[open_]
    sb[lr[open_], ai[open_]] = se[open_]
    if scores is not None and code is not None:
        scores.band[lr[open_], ai[open_]] = code[k][open_]
    imputed_band[lr[open_], ai[open_]] = 1
    filled += int(open_.sum())
    if tally is not None:
        tally += np.bincount(ai[open_], minlength=len(tally))
    held = state == 1
    disagree = held & ((zb[lr, ai] != z) | (sb[lr, ai] != se))
    if scores is not None and code is not None:
        disagree |= held & (scores.band[lr, ai] != code[k])
    return filled - _mark_conflicted(imputed_band, lr[disagree], ai[disagree], tally)


def _mark_conflicted(
    imputed_band: np.ndarray, lr: np.ndarray, ai: np.ndarray, tally: np.ndarray | None
) -> int:
    """Mark these cells conflicted; returns how many had been counted filled, and
    takes them off ``tally`` per Analysis where one is given."""
    if not len(lr):
        return 0
    n_analyses = imputed_band.shape[1]
    rows, cols = np.divmod(np.unique(lr.astype(np.int64) * n_analyses + ai), n_analyses)
    was_filled = imputed_band[rows, cols] == 1
    if tally is not None:
        tally -= np.bincount(cols[was_filled], minlength=len(tally))
    imputed_band[rows, cols] = CONFLICTED
    return int(was_filled.sum())


def clear_conflicted(
    zb: np.ndarray, sb: np.ndarray, imputed_band: np.ndarray, conflicted: np.ndarray
) -> None:
    """Leave each cell whose fills disagree missing: no z, no SE, not imputed (D5)."""
    zb[conflicted] = np.nan
    sb[conflicted] = np.nan
    imputed_band[conflicted] = 0


def log_dropped(what: str, rows: Iterable[tuple[int, str, float, float]]) -> int:
    """Log every row D5 drops, one line each (D8), as ``(analysis, variant, z,
    se)``; returns how many.

    D8 logs each row dropped for a reason other than a declared filter, and a
    completion writes no Admission record (ADR 0072), so its log is where those
    rows are named, all of them. A fill either layout drops and an observed row
    Ragged completion drops (`what`) break the same rule and get the same line.
    """
    n_rows = 0
    for analysis, variant, z, se in rows:
        log.warning(
            "Analysis %d: dropped %s %s (z=%r, se=%r): duplicate_conflicting",
            analysis, what, variant, z, se,
        )
        n_rows += 1
    return n_rows


# ── Skips below the observed MAF floor (#565) ───────────────────────────────

#: One target a 0.4.0 block skipped below its Analysis's observed MAF floor, as the merge
#: resolved it: its union row and its Analysis.
SKIP_RECORD_DTYPE = np.dtype([("row", np.int32), ("ai", np.int32)])


def skip_shard_path(fill_shard_dir: Path, shard: int) -> Path:
    """The file one shard's skip records are in, beside its fills."""
    return fill_shard_dir / f"skips_{shard:06d}.bin"


def read_skip_records(path: Path) -> np.ndarray:
    """A shard's skip records; none where its blocks skipped none."""
    if not path.exists():
        return np.empty(0, dtype=SKIP_RECORD_DTYPE)
    return np.fromfile(path, dtype=SKIP_RECORD_DTYPE)


def shard_checkpoint_skips(
    blocks_dir: Path, fill_shard_dir: Path, union: UnionMap, shard_key: ShardKey,
) -> None:
    """Resolve each checkpoint's skipped cells (``s_``, `checkpoint._skip_arrays`) into
    skip shards beside the fill shards, keyed as they are.

    Each Analysis's records in a checkpoint are as many as its row counts
    (``q_nfloor``), and each names a variant of the axis: a block's skips are what its
    rows count, so a disagreement, or a skip the axis has no row for, fails the merge.
    """
    for ckpt in sorted(blocks_dir.glob("*.npz")):
        with np.load(ckpt, allow_pickle=False) as d:
            rows, ai = _resolved_skips(d, union, ckpt)
        if len(rows):
            ids = shard_key(rows, ai)
            for shard in np.unique(ids):
                selected = ids == shard
                records = np.empty(int(selected.sum()), dtype=SKIP_RECORD_DTYPE)
                records["row"], records["ai"] = rows[selected], ai[selected]
                with open(skip_shard_path(fill_shard_dir, int(shard)), "ab") as fh:
                    records.tofile(fh)


def _resolved_skips(d: Any, union: UnionMap, ckpt: Path) -> tuple[np.ndarray, np.ndarray]:
    """One checkpoint's skipped cells as ``(rows, ai)``, checked against its rows' counts."""
    if "s_ai" not in d.files:
        raise ValueError(f"{ckpt} records no skipped cells (s_ai): it cannot be merged")
    ai = d["s_ai"].astype(np.int32, copy=False)
    counted = np.zeros(int(max(ai.max(initial=-1), d["q_ai"].max(initial=-1))) + 1, np.int64)
    np.add.at(counted, d["q_ai"], d[QUALITY_BELOW_FLOOR])
    recorded = np.bincount(ai, minlength=len(counted))
    if not np.array_equal(recorded, counted):
        first = int(np.flatnonzero(recorded != counted)[0])
        raise ValueError(
            f"{ckpt}: Analysis {first} has {int(recorded[first]):,} skipped cell(s) recorded "
            f"but its rows count {int(counted[first]):,} below its observed MAF floor"
        )
    rows = union.resolve(d, "s") if len(ai) else np.empty(0, dtype=np.int64)
    if (rows < 0).any():
        raise ValueError(
            f"{ckpt}: a skipped cell names a variant the completed axis does not hold"
        )
    return rows.astype(np.int32), ai


class OwnedRowFrequencies(NamedTuple):
    """Per axis row, the panel MAF each Dense block that owns it judged it by (`float32`,
    NaN where none), one array per owner slot: the first owner's, the second's, and so on.
    A variant two blocks share past an endpoint is owned by both
    (`ld_panel.shared_endpoints`), and blocks that overlap further own their shared rows
    as many times as they overlap: every owner is recorded (#565 fix round 2)."""

    slots: tuple[np.ndarray, ...]

    def rare_owners(self, rows: np.ndarray, floors: np.ndarray) -> np.ndarray:
        """How many of each row's owners judged it below each Analysis's floor (``floors``,
        NaN for none): ``(len(rows), len(floors))``."""
        counts = np.zeros((len(rows), len(floors)), dtype=np.int16)
        with np.errstate(invalid="ignore"):
            for slot in self.slots:
                counts += slot[rows][:, None] < floors[None, :]
        return counts

    def skipped(self, rows: np.ndarray, floors: np.ndarray) -> np.ndarray:
        """Whether some owner judged each ``rows[k]`` below ``floors[k]``."""
        judged = np.zeros(len(rows), dtype=bool)
        with np.errstate(invalid="ignore"):
            for slot in self.slots:
                judged |= slot[rows] < floors
        return judged

    def lowest(self, r0: int, r1: int) -> np.ndarray:
        """Each row's lowest judged panel MAF over its owners, NaN where none owns it."""
        lowest = np.full(r1 - r0, np.nan, dtype=np.float32)
        for slot in self.slots:
            lowest = np.fmin(lowest, slot[r0:r1])
        return lowest

    def judged(self, row: int) -> tuple[float, ...]:
        """The panel MAF each of ``row``'s owners judged it by."""
        return tuple(float(slot[row]) for slot in self.slots if not np.isnan(slot[row]))


def owned_row_frequencies(
    blocks_dir: Path, union: UnionMap, n_variants: int
) -> OwnedRowFrequencies:
    """Each Dense checkpoint's owned positions (``p_``, `checkpoint._skip_arrays`),
    resolved to the axis rows each block owns, every owner of a row in a slot of its own."""
    slots: list[np.ndarray] = []
    owners = np.zeros(n_variants, dtype=np.int64)
    for ckpt in sorted(blocks_dir.glob("*.npz")):
        rows, maf = _owned_positions(ckpt, union)
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]]) if len(rows) else rows
        rank = np.arange(len(rows)) - np.repeat(starts, np.diff(np.r_[starts, len(rows)]))
        slot = owners[rows] + rank
        while len(rows) and len(slots) <= int(slot.max()):
            slots.append(np.full(n_variants, np.nan, dtype=np.float32))
        for k, frequencies in enumerate(slots):
            frequencies[rows[slot == k]] = maf[slot == k]
        np.add.at(owners, rows, 1)
    return OwnedRowFrequencies(tuple(slots))


def _owned_positions(ckpt: Path, union: UnionMap) -> tuple[np.ndarray, np.ndarray]:
    """One checkpoint's owned axis rows, sorted, and the panel MAF it judged each by."""
    with np.load(ckpt, allow_pickle=False) as d:
        if "p_maf" not in d.files:
            raise ValueError(f"{ckpt} records no owned positions (p_maf): it cannot be merged")
        maf = d["p_maf"]
        rows = union.resolve(d, "p") if len(maf) else np.empty(0, dtype=np.int64)
    held = rows >= 0
    order = np.argsort(rows[held], kind="stable")
    return rows[held][order], maf[held][order]
