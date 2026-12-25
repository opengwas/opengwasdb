"""Dense pairwise Rho Matrix: distance-thinned nulls, pleiodb-style CML estimator.

Rho is the correlation between two Analyses' statistics under the null
(sample overlap x phenotypic correlation) -- see issues/prd-dense-rho-matrix.md
and docs/adr/0025-dense-rho-matrix.md. The estimator mirrors pleiodb's
``estimate_rho_cml`` (truncated bivariate-normal conditional MLE, ADR 0025
"Estimator"): sufficient statistics on the shared both-null subset, minimised
against a precomputed normalising-constant grid.

Opt-in, add-in-place (same pattern as ``top_hits.py``): a built Dense store gains
a ``data.zarr/rho`` group; nothing else changes. A Hybrid release's Rho Matrix is its
Dense Component's, over that component's grid (#496): the builder is given the Hybrid
release and builds in ``dense/data.zarr/rho``, and records the Overflow-only Analyses,
those with no observed association in the component, which have no Rho. A Ragged
release has none (no shared variant axis to thin; owner, 25 Nov 2026).
"""

from __future__ import annotations

import math
from concurrent.futures import as_completed
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar  # type: ignore[import-untyped]
from scipy.stats import multivariate_normal  # type: ignore[import-untyped]

from opengwasdb.build.ordered_pool import single_threaded_fork_pool
from opengwasdb.encoding.banding import BYTES_PER_CELL
from opengwasdb.encoding.codec import require_parallel
from opengwasdb.encoding.memory import pool_workers, resident_bytes
from opengwasdb.layouts.dense.constants import (
    DEFAULT_RHO_MIN_NULLS,
    DEFAULT_RHO_WINDOW_BP,
    DEFAULT_RHO_Z_THRESH,
)
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.banded_pass import OpensOnce, banded_pass, grid_bands
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.associations.dense import DenseGridReader
from opengwasdb.store_reader.associations.record import InvalidAssociations, State, states
from opengwasdb.store_reader.encoding.codec import (
    StoreDecoder,
    ZOverflowTable,
    positions_rows_cols,
)
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.hybrid import hybrid_root_of
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.panel_axis import PanelVariantAxis
from opengwasdb.store_reader.rho import OVERFLOW_ONLY_ATTR

RHO_METHOD = "pleiodb-cml"

RHO_GRID_N = 2000
_RHO_BOUNDS = (-1.0 + 1e-6, 1.0 - 1e-6)


class RhoBuildPathError(ValueError):
    """`build_dense_rho` was given a release it does not build a Rho Matrix for: a Hybrid's
    Dense Component (it is built from the Hybrid release) or a Ragged release (none)."""


# ── Distance-thinned variant selection (PRD "Independent variant selection") ─


def select_thinned_variants(
    chromosomes: np.ndarray, positions: np.ndarray, window_bp: int
) -> np.ndarray:
    """First variant per fixed-width genomic window, per chromosome.

    ``chromosomes``/``positions`` must be in the store's own row order, which
    is already sorted by ``(chromosome_sort_key, position)`` -- so distance
    thinning is a single left-to-right scan for the first row of each new
    window, with no separate genome-wide sort or LD panel needed.
    """
    n = len(chromosomes)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    chromosomes = np.asarray(chromosomes)
    bucket = np.asarray(positions, dtype=np.int64) // int(window_bp)
    new_window = np.empty(n, dtype=bool)
    new_window[0] = True
    new_window[1:] = (chromosomes[1:] != chromosomes[:-1]) | (bucket[1:] != bucket[:-1])
    return np.nonzero(new_window)[0].astype(np.int32)


def _axis_placements(release: OpenGWASDBStore) -> tuple[np.ndarray, np.ndarray]:
    """Each Variant Axis row's chromosome and position, in row order, for
    `select_thinned_variants`. From format 0.3.0 they are the position sidecar's columns,
    each row labelled by the chromosome slice holding it, as a number; a Hybrid's Dense
    Component reads the shared axis's sidecar at each of its rows' shared rows
    (`dense_to_shared`, #472). On the 0.2 series they are the Variant Table's records.
    Thinning OGS-00011's 24.4 million rows from records spent 300 s and 12 GiB building
    one Python object a row before Rho read the grid (#599 post)."""
    with closing(release.variant_axis(aliases=False)) as axis:
        shared = axis.shared if isinstance(axis, PanelVariantAxis) else axis
        sidecar = shared.position_sidecar
        if sidecar is None:
            records = axis.all()
            return (np.array([r.chromosome for r in records]),
                    np.array([r.position for r in records], dtype=np.int64))
        offsets = _tiling_offsets(release, sidecar, shared.n_variants)
        if not isinstance(axis, PanelVariantAxis):
            chromosomes = np.repeat(np.arange(offsets.size - 1, dtype=np.int32),
                                    np.diff(offsets))
            return chromosomes, np.asarray(sidecar.positions, dtype=np.int64)
        rows = _component_rows(release, axis, shared.n_variants)
        chromosomes = (np.searchsorted(offsets, rows, side="right") - 1).astype(np.int32)
        return chromosomes, np.asarray(sidecar.positions[rows], dtype=np.int64)


def _tiling_offsets(release: OpenGWASDBStore, sidecar: Any, n_shared: int) -> np.ndarray:
    """The position sidecar's chromosome offsets, refused unless they tile the shared
    axis's `n_shared` rows with its positions: a row left out would be thinned unlabelled."""
    offsets = np.asarray(sidecar.offsets, dtype=np.int64)
    tiles = (sidecar.n_rows == n_shared and offsets.size > 0 and offsets[0] == 0
             and offsets[-1] == n_shared and not bool((np.diff(offsets) < 0).any()))
    if not tiles:
        raise ValueError(
            f"{release.path}: the position sidecar's {sidecar.n_rows} positions and "
            f"chromosome offsets {offsets[:1].tolist()}..{offsets[-1:].tolist()} do not "
            f"tile the Variant Axis's {n_shared} rows")
    return offsets


def _component_rows(release: OpenGWASDBStore, axis: PanelVariantAxis, n_shared: int
                    ) -> np.ndarray:
    """A Dense Component's shared row of each of its rows, refused unless there is one a
    row and each is on the shared axis."""
    rows = np.asarray(axis.dense_to_shared, dtype=np.int64)
    if rows.size != axis.n_variants or (rows.size and (rows.min() < 0 or rows.max() >= n_shared)):
        raise ValueError(
            f"{release.path}: the Dense Component's {rows.size} shared rows do not "
            f"name its {axis.n_variants} rows within the shared axis's {n_shared}")
    return rows


# ── pleiodb CML estimator (ADR 0025 "Estimator") ─────────────────────────────


def _box_probability(z_thresh: float, rho: float) -> float:
    """Pr(|X| < z_thresh, |Y| < z_thresh) for a standard bivariate normal
    (X, Y) with correlation ``rho`` -- the CML normalising constant."""
    rho = float(np.clip(rho, *_RHO_BOUNDS))
    z = float(z_thresh)
    mvn = multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
    return float(mvn.cdf([z, z]) - mvn.cdf([-z, z]) - mvn.cdf([z, -z]) + mvn.cdf([-z, -z]))


@lru_cache(maxsize=16)
def _cached_rho_grid(z_thresh: float, grid_n: int) -> tuple[np.ndarray, np.ndarray]:
    rho_grid = np.linspace(_RHO_BOUNDS[0], _RHO_BOUNDS[1], grid_n)
    log_p_grid = np.array([math.log(_box_probability(z_thresh, r)) for r in rho_grid])
    return rho_grid, log_p_grid


def compute_rho_grid(z_thresh: float, grid_n: int = RHO_GRID_N) -> tuple[np.ndarray, np.ndarray]:
    """Precompute (or fetch the cached) log normalising-constant grid keyed on
    ``z_thresh`` (``_GRID_N`` points spanning the open interval (-1, 1)). Pure
    function of its inputs, so cached process-wide -- a Dense build calls this
    once per (z_thresh, grid_n) regardless of how many pairs it estimates."""
    return _cached_rho_grid(float(z_thresh), int(grid_n))


def _neg_log_likelihood(
    rho: float,
    A: float,
    B: float,
    C: float,
    n: int,
    rho_grid: np.ndarray,
    log_p_grid: np.ndarray,
) -> float:
    """Truncated-bivariate-normal NLL for sufficient stats (A, B, C, n), up to
    an additive constant that does not depend on ``rho``."""
    log_p = float(np.interp(rho, rho_grid, log_p_grid))
    denom = 2.0 * (1.0 - rho * rho)
    return 0.5 * n * math.log(1.0 - rho * rho) + (A - 2.0 * rho * B + C) / denom + n * log_p


def _estimate_rho_from_stats(
    A: float,
    B: float,
    C: float,
    n: int,
    min_nulls: int,
    rho_grid: np.ndarray,
    log_p_grid: np.ndarray,
) -> float:
    if n < min_nulls:
        return float("nan")
    result = minimize_scalar(
        _neg_log_likelihood,
        bounds=_RHO_BOUNDS,
        method="bounded",
        args=(A, B, C, n, rho_grid, log_p_grid),
    )
    return float(result.x)


def estimate_rho_cml(
    z_j: np.ndarray,
    z_k: np.ndarray,
    z_thresh: float = DEFAULT_RHO_Z_THRESH,
    min_nulls: int = DEFAULT_RHO_MIN_NULLS,
) -> float:
    """Conditional-MLE Rho between two Z-score vectors (pleiodb ``rho.py``).

    Uses variants where both are finite and both are non-significant
    (``|z| < z_thresh``). NaN when fewer than ``min_nulls`` such variants exist.
    """
    z_j = np.asarray(z_j, dtype=np.float64)
    z_k = np.asarray(z_k, dtype=np.float64)
    mask = (
        np.isfinite(z_j) & np.isfinite(z_k) & (np.abs(z_j) < z_thresh) & (np.abs(z_k) < z_thresh)
    )
    n = int(mask.sum())
    if n < min_nulls:
        return float("nan")
    zj, zk = z_j[mask], z_k[mask]
    A = float(np.dot(zj, zj))
    B = float(np.dot(zj, zk))
    C = float(np.dot(zk, zk))
    rho_grid, log_p_grid = compute_rho_grid(z_thresh)
    return _estimate_rho_from_stats(A, B, C, n, min_nulls, rho_grid, log_p_grid)


# ── Batched sufficient statistics over all pairs ─────────────────────────────


def _open_grid(release: OpenGWASDBStore) -> tuple[Any, DenseGridReader]:
    """Open the Dense grid through the Store Reader and attach its Association Reader.

    The Association Reader requires an imputed mask for Reference-Completed grids
    (spec §15)."""
    root = release.arrays()
    reader = DenseGridReader.open(
        root,
        release.manifest.encoding,
        source=f"Dense grid of {release.path}",
        requires_mask=release.manifest.completion_state is CompletionState.REFERENCE_COMPLETED,
    )
    return root, reader


@dataclass(frozen=True)
class _ThinnedBand:
    """What one band of the grid gives the Rho pass: which Analyses it observes at any of
    its rows, and every Analysis's observed Z at its thinned rows (NaN where not observed),
    as the Association Reader decodes it (`float32`)."""

    observed: np.ndarray
    z: np.ndarray


@dataclass(frozen=True)
class _RhoBand(OpensOnce):
    """One band of the Rho pass (`_thinned_statistics`): its rows of the `z` plane read
    once, with the mask's where the grid is Reference-Completed, and nothing else. A cell is
    observed as the Association Reader classes it (`states`): present and not imputed. One
    whose mask is invalid, or that is imputed and missing, is refused as the reader refuses
    it (`InvalidAssociations`); SE is not read, so a cell whose SE alone is missing is the
    validator's to find."""

    component: str
    thinned: np.ndarray
    mask: str | None
    scored: bool
    source: str

    def band(self, r0: int, r1: int) -> _ThinnedBand:
        z, flags, decoder = self.opened(self._open)
        codes = np.asarray(z[r0:r1])
        n_analyses = codes.shape[1]
        missing = decoder.missing_mask(codes)
        mask = None if flags is None else np.asarray(flags[r0:r1])
        state = states(missing, missing, mask, scored=self.scored)
        self._refuse_invalid(state, r0)
        observed = state == State.OBSERVED
        lo, hi = np.searchsorted(self.thinned, [r0, r1])
        rows = np.asarray(self.thinned[lo:hi], dtype=np.int64)
        values = decoder.decode_z(
            codes[rows - r0], positions=positions_rows_cols(rows, np.arange(n_analyses),
                                                            n_analyses))
        values[~observed[rows - r0]] = np.nan
        return _ThinnedBand(observed.any(axis=0), values)

    def _refuse_invalid(self, state: np.ndarray, r0: int) -> None:
        bad = state > State.IMPUTED
        if np.any(bad):
            rows, cols = np.nonzero(bad)
            raise InvalidAssociations(self.source, rows + r0, cols, state[bad])

    def _open(self) -> tuple[Any, Any, StoreDecoder]:
        release = open_store(Path(self.component))
        group = release.arrays(mode="r")
        decoder = StoreDecoder(release.manifest.encoding, z_overflow=ZOverflowTable.open(group))
        return group["z"], None if self.mask is None else group[self.mask], decoder


#: The thinned rows the parent gathers before it adds their products to the sums: a few
#: thousand, so each product is one large BLAS call, its rows held no longer than that.
_SUMMED_ROWS = 4096


@dataclass
class _NullSums:
    """The pairwise sufficient statistics (`_pairwise_sufficient_statistics`) summed over
    the thinned rows a few thousand at a time, as the bands deliver them. Every observed
    null Z of a fixed-point plane at a power-of-two scale (the default, 1024) is a multiple
    of a power of two, and its squares and products sum exactly in float64 (a null's
    numerator below 2^10 at the default threshold, a sum's below 2^53 for 2^33 rows), so
    these sums are bit for bit those of the whole thinned matrix at once, in any order."""

    n_analyses: int
    z_thresh: float
    held: list[np.ndarray] = field(default_factory=list)
    a: np.ndarray | None = None
    b: np.ndarray | None = None
    n: np.ndarray | None = None

    def add(self, z: np.ndarray) -> None:
        if len(z):
            self.held.append(z)
        if sum(len(part) for part in self.held) >= _SUMMED_ROWS:
            self.flush()

    def flush(self) -> None:
        if not self.held:
            return
        z = np.concatenate(self.held).astype(np.float64)
        self.held = []
        mask = np.isfinite(z) & (np.abs(z) < self.z_thresh)
        a, b, _, n = _pairwise_sufficient_statistics(np.where(mask, z, 0.0), mask)
        if self.a is None or self.b is None or self.n is None:
            self.a, self.b, self.n = a, b, n
        else:
            self.a += a
            self.b += b
            self.n += n

    def totals(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(A, B, C, n), as `_pairwise_sufficient_statistics` gives them."""
        self.flush()
        if self.a is None or self.b is None or self.n is None:
            empty = np.zeros((self.n_analyses, self.n_analyses))
            return empty, empty.copy(), empty.copy(), empty.astype(np.int64)
        return self.a, self.b, self.a.T, self.n


def _thinned_statistics(
    release: OpenGWASDBStore, reader: DenseGridReader, thinned_rows: np.ndarray, *,
    z_thresh: float, n_workers: int,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """The thinned rows' pairwise sufficient statistics (`_NullSums`), and which Analyses
    are observed anywhere in the grid, from one banded pass over its `z` plane (and its
    mask) across ``n_workers`` forked workers (`store.banded_pass`, #599): never the
    driver decoding Z, SE and EAF at the thinned rows, then reading the grid again for the
    Analyses they did not show observed, nor the whole thinned matrix held at once (at
    OGS-00011's 200,000 thinned rows and 3,317 Analyses, 5.3 GB). The thinned rows touch
    every inner chunk of the plane, so it is read whole either way, once."""
    z = release.arrays(mode="r")["z"]
    n_analyses = reader.n_analyses
    bands = grid_bands(reader.n_variants, n_analyses, inner_chunk_of(z)[0])
    work = _RhoBand(str(release.path), np.asarray(thinned_rows, dtype=np.int64),
                    reader.mask_name, reader.scored, f"Dense grid of {release.path}")
    height = max((r1 - r0 for r0, r1 in bands), default=0)
    thinned_per_band = max((int(np.diff(np.searchsorted(thinned_rows, [r0, r1]))[0])
                            for r0, r1 in bands), default=0)
    sums = _NullSums(n_analyses, z_thresh)
    observed = np.zeros(n_analyses, dtype=bool)
    for band in banded_pass(work, bands, n_workers, what="the Rho Matrix's thinned rows",
                            band_bytes=BYTES_PER_CELL * height * n_analyses,
                            result_bytes=(4 * thinned_per_band + 1) * n_analyses):
        observed |= band.observed
        sums.add(band.z)
    return sums.totals(), observed


def _pairwise_sufficient_statistics(
    z_nulls_zeroed: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(A, B, C, n) matrices for every Analysis pair via batched dot products.

    ``A[j, k] = sum_v mask[v,j] * mask[v,k] * z[v,j]**2`` -- analysis j's own
    sum-of-squares, restricted to the pair's *shared* null set; ``C = A.T`` is
    the same restricted to analysis k. ``B[j, k] = sum_v z[v,j] * z[v,k]``
    over the shared null set (``z_nulls_zeroed`` is already zero outside each
    column's own null set, so the product is automatically zero unless both
    are null). ``n[j, k]`` is the shared null-variant support count.
    """
    m = mask.astype(np.float64)
    z2_masked = (z_nulls_zeroed**2) * mask
    A = z2_masked.T @ m
    C = A.T
    B = z_nulls_zeroed.T @ z_nulls_zeroed
    n = np.rint(m.T @ m).astype(np.int64)
    return A, B, C, n


# ── Per-pair MLE, optionally parallelised over pairs (ADR 0023 pattern) ──────

def _estimate_pairs_batch(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    n: np.ndarray,
    min_nulls: int,
    rho_grid: np.ndarray,
    log_p_grid: np.ndarray,
) -> np.ndarray:
    out = np.empty(len(A), dtype=np.float64)
    for i in range(len(A)):
        out[i] = _estimate_rho_from_stats(
            float(A[i]), float(B[i]), float(C[i]), int(n[i]), min_nulls, rho_grid, log_p_grid
        )
    return out


def _estimate_pairs_worker(
    task: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray],
) -> np.ndarray:
    A, B, C, n, min_nulls, rho_grid, log_p_grid = task
    return _estimate_pairs_batch(A, B, C, n, min_nulls, rho_grid, log_p_grid)


#: What one pair costs a batch's worker: its A, B, C and support, sent pickled and
#: unpickled, and its estimate.
_PAIR_BATCH_BYTES_PER_PAIR = 2 * 4 * 8 + 8

#: What one pair costs the parent beside what it holds when the pool starts: its batch's
#: A, B, C and support pickled for the worker, its estimate returned, and the estimates
#: joined. Each batch is a view of the flattened pairs, never a copy (#599 workers review:
#: the copies and the results, up to 294 MiB at OGS-00011's 5.5M pairs, were uncounted).
_PAIR_PARENT_BYTES_PER_PAIR = 4 * 8 + 8 + 8


def _estimate_all_pairs(
    A_flat: np.ndarray,
    B_flat: np.ndarray,
    C_flat: np.ndarray,
    n_flat: np.ndarray,
    z_thresh: float,
    min_nulls: int,
    n_workers: int,
) -> np.ndarray:
    """Per-pair MLE over every flattened pair. ``n_workers`` is a pure runtime
    knob -- the serial and parallel paths share the same per-pair function and
    the same precomputed grid, so they produce identical results. The pairs are cut
    into ``n_workers`` contiguous batches, run on as many workers as memory holds beside
    the parent's own buffers (`pool_workers`, `_PAIR_PARENT_BYTES_PER_PAIR`, #599: every
    usable CPU is the command's default)."""
    rho_grid, log_p_grid = compute_rho_grid(z_thresh)
    n_chunks = min(n_workers, len(A_flat))
    if n_chunks > 1:
        batch = -(-len(A_flat) // n_chunks)
        n_workers = pool_workers(
            n_chunks, _PAIR_BATCH_BYTES_PER_PAIR * batch + rho_grid.nbytes + log_p_grid.nbytes,
            what="the Rho Matrix's per-pair MLE", unit="batch of pairs", units=n_chunks,
            result_bytes=np.dtype(np.float64).itemsize * batch,
            parent_bytes=resident_bytes() + _PAIR_PARENT_BYTES_PER_PAIR * len(A_flat),
        )
    if n_workers <= 1 or len(A_flat) == 0:
        return _estimate_pairs_batch(
            A_flat, B_flat, C_flat, n_flat, min_nulls, rho_grid, log_p_grid
        )

    # `np.array_split`'s contiguous batches, as slices: views, not copies.
    size, extra = divmod(len(A_flat), n_chunks)
    edges = [i * size + min(i, extra) for i in range(n_chunks + 1)]
    tasks = [
        (A_flat[a:b], B_flat[a:b], C_flat[a:b], n_flat[a:b], min_nulls, rho_grid, log_p_grid)
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    results: list[np.ndarray | None] = [None] * len(tasks)
    # One BLAS thread a worker, set before they fork (`single_threaded_fork_pool`).
    with single_threaded_fork_pool(n_workers) as pool:
        futures = {pool.submit(_estimate_pairs_worker, task): i for i, task in enumerate(tasks)}
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
    return np.concatenate(results)  # type: ignore[arg-type]


# ── Storage (PRD "Storage") ───────────────────────────────────────────────────


def packed_pairs(n_analyses: int) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of the packed strict lower triangle, in stored order: pair `k` is
    `(rows[k], cols[k])`, `rows[k] > cols[k]`, row-major (`np.tril_indices(n, k=-1)`)."""
    rows, cols = np.tril_indices(n_analyses, k=-1)
    return rows.astype(np.int64), cols.astype(np.int64)


def packed_pair_index(i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Where pair `(i, j)`, `i > j`, sits in the packed triangle (`packed_pairs`):
    `i(i-1)/2 + j`. Splice carries the kept pairs by it (#521)."""
    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    position: np.ndarray = i * (i - 1) // 2 + j
    return position


def write_rho_group(
    store_path: str | Path,
    rho_packed: np.ndarray,
    n_null_packed: np.ndarray,
    variant_index: np.ndarray,
    *,
    z_thresh: float,
    min_nulls: int,
    window_bp: int,
    n_analyses: int,
    overflow_only: list[int] | None = None,
) -> None:
    """Write the packed strict-lower-triangle ``rho``/``n_null`` arrays plus
    provenance into ``data.zarr/rho``, replacing any existing group.

    `overflow_only` is a Hybrid Dense Component's Overflow-only Analyses, recorded as
    the `overflow_only` attribute; None, for a standalone Dense release, records none.

    The two packed arrays are one cell list -- a pair's estimate and the null
    count it was measured on -- so they are judged parallel before the group
    exists. ``variant_index`` is per variant and not one of them (issue #392).
    """
    require_parallel(
        (("rho", rho_packed), ("n_null", n_null_packed)), where="rho group"
    )
    root = store_arrays.open_group_for_write(Path(store_path) / "data.zarr", "a")
    group = store_arrays.create_group(root, "rho")
    comp = store_arrays.compressor()

    store_arrays.create_array(
        group,
        "rho",
        ArrayRole.RHO_ARRAY,
        data=rho_packed.astype("float16"),
        compressor=comp,
    )
    store_arrays.create_array(
        group,
        "n_null",
        ArrayRole.RHO_ARRAY,
        data=n_null_packed.astype("int32"),
        compressor=comp,
    )
    store_arrays.create_array(
        group,
        "variant_index",
        ArrayRole.RHO_ARRAY,
        data=variant_index.astype("int32"),
        compressor=comp,
    )
    group.attrs["z_thresh"] = float(z_thresh)
    group.attrs["min_nulls"] = int(min_nulls)
    group.attrs["grid_n"] = RHO_GRID_N
    group.attrs["window_bp"] = int(window_bp)
    group.attrs["n_variants_used"] = int(len(variant_index))
    group.attrs["observed_only"] = True
    group.attrs["method"] = RHO_METHOD
    group.attrs["n_analyses"] = int(n_analyses)
    if overflow_only is not None:
        group.attrs[OVERFLOW_ONLY_ATTR] = [int(i) for i in overflow_only]


# ── Build entry point ────────────────────────────────────────────────────────


def _rho_component(store_path: str | Path) -> tuple[OpenGWASDBStore, bool]:
    """The release whose grid a Rho Matrix for `store_path` is built over, and whether it
    is a Hybrid's Dense Component.

    A Dense release is its own. A Hybrid release's is its Dense Component (#496). The
    path is judged where it leads: a Hybrid's Dense Component, however it is named --
    `dense/`, a symlink, `dense/data.zarr/..` -- is refused, naming the Hybrid release
    to give instead, so a component's matrix is never built without its Overflow-only
    Analyses recorded; and a Ragged release, which has none, is refused.
    (`indexed_subsets._resolve_build_target` accepts the nested path, as spec §10b
    requires of an Indexed Variant Subset, so it cannot carry this policy.)
    """
    resolved = Path(store_path).resolve()
    hybrid = hybrid_root_of(resolved)
    if hybrid is not None:
        raise RhoBuildPathError(
            f"{store_path} is the Dense Component of the Hybrid release {hybrid}: its Rho "
            f"Matrix is built from the Hybrid release, `opengwasdb build-dense-rho {hybrid}`"
        )
    release = open_store(resolved)
    layout = release.manifest.primary_layout
    if layout is PrimaryStorageLayout.HYBRID:
        return release.dense_component(), True
    if layout is not PrimaryStorageLayout.DENSE:
        raise RhoBuildPathError(
            f"{store_path} is a {layout.value.capitalize()} release: a Rho Matrix is built "
            "for a Dense release or a Hybrid release's Dense Component only"
        )
    return release, False


def build_dense_rho(
    store_path: str | Path,
    *,
    window_bp: int = DEFAULT_RHO_WINDOW_BP,
    z_thresh: float = DEFAULT_RHO_Z_THRESH,
    min_nulls: int = DEFAULT_RHO_MIN_NULLS,
    n_workers: int,
) -> None:
    """(Re)build the pairwise Rho Matrix for a Dense release, or for a Hybrid release's
    Dense Component, in place (`_rho_component`).

    Distance-thins the grid's own variant axis to approximately independent
    variants, estimates Rho for every Analysis pair with the pleiodb CML
    estimator on their shared observed non-significant Z-scores, and writes
    ``data.zarr/rho`` -- the same add-in-place pattern as the top-hit index. A Hybrid's
    Dense Component is read through the shared Variant Axis from format 0.3.0 (#472) and
    through its own Variant Table on 0.2, and records its Overflow-only Analyses.
    """
    release, is_component = _rho_component(store_path)
    _, reader = _open_grid(release)
    n_analyses = reader.n_analyses

    chromosomes, positions = _axis_placements(release)
    thinned_rows = select_thinned_variants(chromosomes, positions, window_bp)

    rho_flat, n_flat, found = _estimated_pairs(
        release, reader, thinned_rows, 0, z_thresh=z_thresh, min_nulls=min_nulls,
        n_workers=n_workers, overflow_only=is_component,
    )
    overflow_only = found if is_component else None

    write_rho_group(
        release.path,
        rho_flat,
        n_flat,
        thinned_rows,
        z_thresh=z_thresh,
        min_nulls=min_nulls,
        window_bp=window_bp,
        n_analyses=n_analyses,
        overflow_only=overflow_only,
    )


def estimate_added_pairs(
    store_path: str | Path,
    thinned_rows: np.ndarray,
    first_added: int,
    *,
    z_thresh: float,
    min_nulls: int,
    n_workers: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Rho for every pair an Analysis from `first_added` on is in, in the packed
    triangle's order after the pairs before it, estimated as `build_dense_rho` estimates
    every pair, at the matrix's own `thinned_rows`; their `n_null`; and those of them that
    are Overflow-only. A splice appends these to the kept pairs it carries byte for byte,
    so no kept pair is re-estimated (ADR 0112 §4, #522)."""
    release, _ = _rho_component(store_path)
    _, reader = _open_grid(release)
    return _estimated_pairs(
        release, reader, np.asarray(thinned_rows, dtype=np.int64),
        first_added, z_thresh=z_thresh, min_nulls=min_nulls, n_workers=n_workers,
    )


def _estimated_pairs(
    release: OpenGWASDBStore, reader: DenseGridReader, thinned_rows: np.ndarray, first: int,
    *, z_thresh: float, min_nulls: int, n_workers: int, overflow_only: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The one estimation pipeline both `build_dense_rho` and a splice's added pairs run:
    the thinned rows' sufficient statistics and every Analysis's presence, from one banded
    pass over the grid on ``n_workers`` (`_thinned_statistics`); the pairs from row `first`
    of the packed triangle on estimated, their `n_null`, and the Overflow-only Analyses from
    `first` on, those observed nowhere in the grid (none before `first`, and none unless
    `overflow_only`)."""
    (A, B, C, n), observed = _thinned_statistics(
        release, reader, thinned_rows, z_thresh=z_thresh, n_workers=n_workers)
    alone: list[int] = []
    if overflow_only:
        observed[:first] = True
        alone = [int(i) for i in np.flatnonzero(~observed)]
    rows, cols = packed_pairs(reader.n_analyses)
    if first:
        rows, cols = rows[rows >= first], cols[rows >= first]
    n_null = n[rows, cols]
    rho = _estimate_all_pairs(
        A[rows, cols], B[rows, cols], C[rows, cols], n_null, z_thresh, min_nulls, n_workers
    )
    return rho, n_null, alone


# ── Query reader (facade support, PRD "Query API") ──────────────────────────


