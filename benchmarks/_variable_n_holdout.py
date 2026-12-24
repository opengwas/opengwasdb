"""The variable-N calibration harness's pieces (#595, `notes/595-protocol.md`).

Held-out observed associations are hidden from the production completion, which then
imputes them. Each comparison here reads only fills and truths, never the production code
that made them. The driver is `benchmark_completion_calibration_variable_n.py`.

The default tolerances are the ones the owner approved on 17 Dec 2026 (decision D1,
`RULING`). Any other value is recorded as not approved, and a verdict reached under it is
never PASS. A verdict is offered for the owner to agree, never asserted.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np

from benchmarks._calibration_shared import (
    BINS,
    MAF_BINS,
    band_r2,
    constant,
    ols_slope,
    squared_correlation,
)
from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.completion.block import (
    BlockReaderFactory,
    ObservedRead,
    ObservedReader,
    _Observed,
    _ReferenceScale,
)
from opengwasdb.completion.ld_panel import LDBlock
from opengwasdb.completion.precision import effective_n
from opengwasdb.encoding.r2_pred import R2_DROPPED, R2_NONE, decode_r2
from opengwasdb.store_reader.stats import z_critical

#: The share of a pair's eligible observed rows hidden (protocol §3; the #579 precedent).
HOLDOUT_FRACTION = 0.2
#: A contiguous holdout's window, in consecutive eligible rows.
RUN = 40
SCHEMES = ("scattered", "contiguous")


def holdout_rng(*parts: str) -> np.random.Generator:
    """The generator of one holdout, seeded by its key alone (store, Analysis, block,
    scheme), so a pair's targets do not depend on the order pairs are drawn in."""
    digest = hashlib.sha256("|".join(parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def holdout(eligible: np.ndarray, scheme: str, rng: np.random.Generator) -> np.ndarray:
    """``ceil(HOLDOUT_FRACTION x len(eligible))`` of the ``eligible`` block rows (sorted, in
    position order), sorted.

    ``scattered``: drawn uniformly without replacement. ``contiguous``: the eligible rows,
    in order, cut into windows of `RUN` from a random offset, windows drawn without
    replacement until enough rows are held, the last trimmed so the count is exact.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"holdout scheme {scheme!r} is not one of {SCHEMES}")
    eligible = np.asarray(eligible, dtype=np.int64)
    if len(eligible) < 2:
        raise ValueError(
            f"{len(eligible)} eligible row(s): a holdout needs tags left beside its targets"
        )
    want = int(np.ceil(HOLDOUT_FRACTION * len(eligible)))
    if scheme == "scattered":
        return np.sort(rng.choice(eligible, want, replace=False))
    offset = int(rng.integers(0, RUN))
    edges = np.unique(np.clip(np.arange(offset - RUN, len(eligible) + RUN, RUN), 0, len(eligible)))
    windows = [eligible[lo:hi] for lo, hi in zip(edges[:-1], edges[1:], strict=True) if hi > lo]
    held: list[np.ndarray] = []
    count = 0
    for k in rng.permutation(len(windows)):
        take = windows[k][: want - count]
        held.append(take)
        count += len(take)
        if count == want:
            break
    return np.sort(np.concatenate(held))


@dataclass(frozen=True)
class HeldOut:
    """One Analysis's hidden rows in one block, and their observed Z, SE and N (None for an
    Analysis read without N) as read before they were hidden: the truths."""

    block_id: str
    analysis_index: int
    rows: np.ndarray
    z: np.ndarray
    se: np.ndarray
    n: np.ndarray | None


#: Which rows of an Analysis's read of a block to hide: (block, analysis_index, read).
ChooseTargets = Callable[[LDBlock, int, ObservedRead], np.ndarray]


def masking_reader(
    make_reader: BlockReaderFactory, choose: ChooseTargets, held: list[HeldOut]
) -> BlockReaderFactory:
    """``make_reader`` with the rows ``choose`` names hidden: NaN in Z, SE and N, so the
    completion sees them as unobserved and imputes them. Each non-empty hiding is appended
    to ``held`` with its truths. Nothing else of the read changes, and a read with nothing
    to hide is production's own."""

    def factory(
        block: LDBlock, alids: list[str | None]
    ) -> tuple[Iterable[int], ObservedReader]:
        indices, read = make_reader(block, alids)

        def masked(ai: int) -> ObservedRead:
            arrays = read(ai)
            rows = np.asarray(choose(block, ai, arrays), dtype=np.int64)
            z, se = arrays[0], arrays[1]
            n = arrays[2] if len(arrays) == 3 else None
            if not np.isfinite(z[rows]).all():
                raise ValueError(
                    f"LD block {block.block_id}, Analysis {ai}: a hidden row was not observed"
                )
            if len(rows) == 0:
                return arrays
            held.append(HeldOut(
                block.block_id, ai, rows, z[rows].copy(), se[rows].copy(),
                None if n is None else n[rows].copy(),
            ))
            z, se = _hidden(z, rows), _hidden(se, rows)
            return (z, se) if n is None else (z, se, _hidden(n, rows))

        return indices, masked

    return factory


def _hidden(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """A float64 copy of ``values`` with ``rows`` set to NaN."""
    out = np.array(values, dtype=np.float64, copy=True)
    out[rows] = np.nan
    return out


# ── Comparisons (protocol §7-§8): fills and truths only ─────────────────────────────────

#: What became of each hidden target (protocol §7, fill coverage), every one counted:
#: filled; skipped below the Analysis's observed MAF floor; unfilled as its pair's r is
#: under the gate; unfilled with no r from a fit (``no_r``); unfilled as the fit itself
#: returned none (``fit_none``), which production records as no r too, so the harness
#: watches the fit; or dropped, scored but code 0 or not a storable Z and SE, which
#: production removes before its rows.
OUTCOMES = ("filled", "below_floor", "gate", "no_r", "fit_none", "dropped")


#: The owner's approval of the proposed tolerances (decision D1), 17 Dec 2026.
RULING = (
    "approved by the owner on 17 Dec 2026: "
    "https://github.com/opengwas/opengwasdb/issues/595#issuecomment-7814335688"
)


@dataclass(frozen=True)
class Tolerances:
    """The tolerances of protocol §8 and its bootstrap draws. The defaults are the
    owner-approved ones (decision D1, `RULING`). Only a protocol sets them (the command line
    offers none), and every result records them with their `approval`."""

    #: T1: overstatement (predicted - achieved) for bands from 0.8, and from 0.5 to 0.8;
    #: understatement in either.
    over_high: float = 0.05
    over_mid: float = 0.10
    under: float = 0.10
    #: T2: the target-weighted mean |achieved - predicted| over evaluated bands from 0.5.
    error: Mapping[str, float] = field(
        default_factory=lambda: {"scattered": 0.05, "contiguous": 0.08}
    )
    #: T3: median rho for predicted from 0.5.
    se_ratio: tuple[float, float] = (0.90, 1.20)
    #: T4: slope of observed on imputed beta, predicted from 0.8.
    beta_slope: tuple[float, float] = (0.90, 1.10)
    #: T5: interval coverage, predicted from 0.8, and from 0.6 to 0.8.
    coverage_high: float = 0.92
    coverage_mid: float = 0.80
    #: T6: false imputed hits as a share of imputed hits, judged on at least this many.
    false_hit_share: float = 0.05
    min_imputed_hits: int = 20
    hit_p: float = 5e-8
    null_p: float = 1e-5
    #: A band is judged only with this many targets, pairs and Analyses; else sparse.
    min_band_targets: int = 200
    min_band_clusters: int = 5
    min_band_analyses: int = 3
    #: A sparse band holding this share of production-shaped fills makes T1 inconclusive.
    sparse_production_share: float = 0.05
    #: Verdict targets: n_obs / N_ref at least this (decision D2), panel MAF at least this.
    full_n: float = 0.9
    maf_min: float = 0.01
    #: The cluster-bootstrap draws every interval is taken over (protocol §8).
    bootstrap_draws: int = 1000

    @property
    def approval(self) -> dict[str, Any]:
        """Whether these are the approved tolerances, and the fields that differ if not."""
        differs = sorted(
            f.name for f in fields(self) if getattr(self, f.name) != getattr(_APPROVED, f.name)
        )
        return {"approved": not differs, "differs": differs, "ruling": RULING}

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["error"] = dict(self.error)
        out["approval"] = self.approval
        return out


_APPROVED = Tolerances()


def classify(
    rows: np.ndarray, filled: np.ndarray, below: np.ndarray, pearson_r: float | None,
    scored: bool, min_cor: float, *, fit_none: bool,
) -> np.ndarray:
    """Each hidden target's `OUTCOMES`, from production's result for its pair: its fill
    rows (``filled``), the rows its floor skipped (``below``), its r, whether its fills
    were scored and whether its fit returned none (``fit_none``). A pair at or above the
    gate that production did not score is no outcome production has, and is refused."""
    if pearson_r is None or not np.isfinite(pearson_r):
        rest = "fit_none" if fit_none else "no_r"
    elif pearson_r < min_cor:
        rest = "gate"
    elif scored:
        rest = "dropped"
    else:
        raise ValueError(
            f"r {pearson_r} passes the gate at {min_cor} but production left the pair "
            "unscored: no recorded outcome explains its unfilled targets"
        )
    out = np.full(len(rows), rest, dtype="<U11")
    out[np.isin(rows, below)] = "below_floor"
    out[np.isin(rows, filled)] = "filled"
    return out


def imputed_z_tilde(fill_z: np.ndarray, code: np.ndarray) -> np.ndarray:
    """A fill's imputed z~, its Z over sqrt(r2) since Z = z~ sqrt(r2) (ADR 0116 d3), r2
    decoded by `decode_r2`. Production writes no fill of code 0 (`R2_DROPPED`) or 255
    (`R2_NONE`): one here is refused, never divided by."""
    code = np.asarray(code)
    bad = (code == R2_DROPPED) | (code == R2_NONE)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} fill(s) carry r2 code {int(code[bad][0])}, which production "
            "never writes: the result is not a 0.4.0 completion's"
        )
    return np.asarray(fill_z, dtype=np.float64) / np.sqrt(decode_r2(code))


def true_z_tilde(z: np.ndarray, n: np.ndarray | None, reference_n: float) -> np.ndarray:
    """A hidden truth on the reference-N scale, as the fit puts a tag there
    (`block._ReferenceScale`): z sqrt(N_ref / n); an Analysis read without N is its z."""
    z = np.asarray(z, dtype=np.float64)
    placeholder = np.zeros(len(z))
    observed = _Observed(z, placeholder, placeholder, np.arange(len(z)))
    scaled: np.ndarray = _ReferenceScale.of(observed, float(reference_n), n).z
    return scaled


def effective_n_ratio(code: np.ndarray, n_ref: np.ndarray, n_obs: np.ndarray) -> np.ndarray:
    """A fill's effective N, production's (`precision.effective_n` of its reference N and
    code), over the N its truth was observed at (protocol §7)."""
    ratio: np.ndarray = effective_n(n_ref, code) / np.asarray(n_obs, dtype=np.float64)
    return ratio


def gate_evidence(clusters: np.ndarray, analyses: np.ndarray, tol: Tolerances
                  ) -> dict[str, Any]:
    """Whether a gate's targets (one per entry of ``clusters``, with their ``analyses``) are
    enough to judge it: at least `Tolerances.min_band_targets` targets over
    `min_band_clusters` Analysis x block pairs and `min_band_analyses` Analyses (protocol
    §8). Every gate is held to it, a band of T1 and each part of T5 alike."""
    out = {"targets": int(len(clusters)), "clusters": int(len(np.unique(clusters))),
           "analyses": int(len(np.unique(analyses)))}
    out["enough"] = (out["targets"] >= tol.min_band_targets
                     and out["clusters"] >= tol.min_band_clusters
                     and out["analyses"] >= tol.min_band_analyses)
    return out


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def weighted_error(bands: Iterable[tuple[int, float | None]]) -> float | None:
    """T2: the target-weighted mean |overstatement| of the judged bands, each ``(targets,
    overstatement)``; None without a band, or where a band's overstatement is none."""
    total, weight = 0.0, 0
    for n, over in bands:
        if over is None:
            return None
        total += n * abs(over)
        weight += n
    return total / weight if weight else None


def band_calibration(
    r2: np.ndarray, imp: np.ndarray, obs: np.ndarray, clusters: np.ndarray,
    analyses: np.ndarray, tol: Tolerances, scheme: str,
    production_share: Mapping[float, float] | None, n_ratio: np.ndarray | None = None,
    required: Collection[float] = (),
) -> dict[str, Any]:
    """Achieved r2, the squared correlation of imputed and true z~, by band of predicted r2
    (T1), and their target-weighted mean error over the bands judged from 0.5 (T2).

    A band with too few targets, pairs or Analyses is ``sparse``; one with enough but no
    correlation (a series without variance) is ``undefined``. Neither is judged nor enters
    T2. Either, from 0.5, is material unless production's share of it (``production_share``
    by band ``lo``) is known and under `Tolerances.sparse_production_share`: None or a band
    not recorded is unknown, so material. A material band makes T1 inconclusive unless
    another band fails, and calls for the extension (``extend``) whatever the others show.
    Bands below 0.5 are reported only. ``n_ratio`` adds each band's median
    `effective_n_ratio`. A band in ``required`` (one that called for the extension) is
    material whatever its share: a redraw never makes its evidence optional."""
    bands: list[dict[str, Any]] = []
    failed, extend = False, False
    for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
        m = (r2 >= lo) & (r2 < hi)
        evidence = gate_evidence(clusters[m], analyses[m], tol)
        band: dict[str, Any] = {
            "lo": lo, "hi": min(hi, 1.0), "n": evidence["targets"],
            "clusters": evidence["clusters"], "analyses": evidence["analyses"],
            "predicted": None, "achieved": None,
        }
        if n_ratio is not None:
            band["median_effective_n_ratio"] = (
                float(np.median(n_ratio[m])) if m.any() else None
            )
        sparse = not evidence["enough"]
        achieved = None
        if m.any():
            band["predicted"], found = band_r2(r2[m], imp[m], obs[m])
            achieved = None if sparse else _finite_or_none(found)
        if sparse or achieved is None:
            band["status"] = "sparse" if sparse else "undefined"
            share = None if production_share is None else production_share.get(lo)
            band["material"] = (lo in required or share is None
                                or share >= tol.sparse_production_share)
            extend |= lo >= 0.5 and band["material"]
            bands.append(band)
            continue
        band["achieved"] = achieved
        over = band["predicted"] - achieved
        band["overstatement"] = over
        band["sqrt_achieved_over_predicted"] = (
            float(np.sqrt(achieved / band["predicted"])) if band["predicted"] > 0 else None
        )
        if lo < 0.5:
            band["status"] = "reported"
        else:
            limit = tol.over_high if lo >= 0.8 else tol.over_mid
            band["limit"] = limit
            band["status"] = "pass" if (over <= limit and -over <= tol.under) else "fail"
            failed |= band["status"] == "fail"
        bands.append(band)
    error = weighted_error((b["n"], b["overstatement"]) for b in bands
                           if b["status"] in ("pass", "fail"))
    t1 = ("fail" if failed else "inconclusive" if extend
          else "pass" if error is not None else "absent")
    if error is None:
        t2 = "absent"
    else:
        t2 = "pass" if error <= tol.error[scheme] else "fail"
    return {"bands": bands, "error": error, "T1": t1, "T2": t2, "extend": extend}


def se_ratio(
    se_imp: np.ndarray, r2: np.ndarray, se_obs: np.ndarray, n_obs: np.ndarray,
    n_ref: np.ndarray,
) -> np.ndarray:
    """rho = SE_imp sqrt(r2) / (SE_obs sqrt(n_obs / N_ref)): 1 where the imputed and observed
    SE agree once both are put on the reference-N scale (protocol §7)."""
    return (np.asarray(se_imp) * np.sqrt(r2)) / (
        np.asarray(se_obs) * np.sqrt(np.asarray(n_obs) / np.asarray(n_ref))
    )


#: The fewest targets a regression of true on imputed values has a residual degree of
#: freedom on: two points fit any line exactly, and any two distinct pairs have a squared
#: correlation of 1, whatever their sign. Below it a slope or correlation shows nothing.
MIN_REGRESSION_TARGETS = 3


def beta_summary(beta_imp: np.ndarray, beta_obs: np.ndarray) -> dict[str, Any]:
    """The OLS slope of observed on imputed beta, their r2, and the relative RMSE; None for
    each where the regression does not exist: fewer than `MIN_REGRESSION_TARGETS` targets,
    or imputed betas all equal (`constant`), which no slope is fitted through."""
    n = int(len(beta_imp))
    none = {"n": n, "slope": None, "r2": None, "relative_rmse": None}
    if n < MIN_REGRESSION_TARGETS or constant(beta_imp):
        return none
    scale = np.sqrt(np.mean(beta_obs**2))
    return {
        "n": n,
        "slope": ols_slope(beta_imp, beta_obs),
        "r2": _finite_or_none(squared_correlation(beta_imp, beta_obs)),
        "relative_rmse": (
            float(np.sqrt(np.mean((beta_imp - beta_obs) ** 2)) / scale) if scale > 0 else None
        ),
    }


def beta_by_maf(
    beta_imp: np.ndarray, beta_obs: np.ndarray, maf: np.ndarray
) -> list[dict[str, Any]]:
    """`beta_summary` in each of the shared `MAF_BINS` of panel MAF (protocol §7)."""
    out = []
    for lo, hi in zip(MAF_BINS[:-1], MAF_BINS[1:], strict=True):
        m = (maf >= lo) & (maf < hi)
        out.append({"lo": lo, "hi": min(hi, 0.5), **beta_summary(beta_imp[m], beta_obs[m])})
    return out


def interval_coverage(
    beta_imp: np.ndarray, beta_obs: np.ndarray, se_imp: np.ndarray
) -> dict[str, Any]:
    """The share of targets with |beta_imp - beta_obs| <= 1.96 SE_imp (ADR 0116's
    coverage): interval coverage, apart from fill coverage. None of no targets."""
    covered = int(np.sum(np.abs(beta_imp - beta_obs) <= 1.96 * se_imp))
    n = int(len(beta_imp))
    return {"covered": covered, "n": n, "share": covered / n if n else None}


def signal_counts(
    filled: np.ndarray, z_fill: np.ndarray, z_obs: np.ndarray, tol: Tolerances
) -> dict[str, Any]:
    """False imputed hits (imputed p < `hit_p`, observed p > `null_p`) over imputed hits,
    and missed hits (observed p < `hit_p`, imputed p > `null_p` or not filled) over observed
    hits, each with its denominator; a share without one is None."""
    hit, null = z_critical(tol.hit_p), z_critical(tol.null_p)
    z_fill = np.where(filled, z_fill, 0.0)
    imputed_hit = filled & (np.abs(z_fill) > hit)
    observed_hit = np.abs(z_obs) > hit
    false = imputed_hit & (np.abs(z_obs) < null)
    missed = observed_hit & (~filled | (np.abs(z_fill) < null))
    out: dict[str, Any] = {
        "targets": int(len(z_obs)), "imputed_hits": int(imputed_hit.sum()),
        "false_hits": int(false.sum()), "observed_hits": int(observed_hit.sum()),
        "missed_hits": int(missed.sum()),
    }
    out["false_share"] = (
        out["false_hits"] / out["imputed_hits"] if out["imputed_hits"] else None
    )
    out["missed_share"] = (
        out["missed_hits"] / out["observed_hits"] if out["observed_hits"] else None
    )
    return out


def t6_evidence(by_scheme: Mapping[str, Mapping[str, Any]], tol: Tolerances) -> dict[str, Any]:
    """T6 for each scheme on its own counts (R and S together): inconclusive under
    `Tolerances.min_imputed_hits` imputed hits, else whether false hits are at most
    `Tolerances.false_hit_share` of them; T6 itself the worst scheme's. One scheme's hits
    never stand in for the other's."""
    status = {}
    for scheme in SCHEMES:
        counts = by_scheme[scheme]
        if counts["imputed_hits"] < tol.min_imputed_hits:
            status[scheme] = "inconclusive"
        else:
            share = counts["false_hits"] / counts["imputed_hits"]
            status[scheme] = "pass" if share <= tol.false_hit_share else "fail"
    return {"by_scheme": status, "T6": worst(status.values())}


#: Statuses from worst to best: a verdict reads the first present.
_ORDER = ("fail", "inconclusive", "absent", "pass")


def worst(statuses: Iterable[str]) -> str:
    """The worst of ``statuses`` (`_ORDER`); absent where there are none."""
    seen = set(statuses)
    unknown = seen - set(_ORDER)
    if unknown:
        raise ValueError(f"unknown status {sorted(unknown)}")
    return next((s for s in _ORDER if s in seen), "absent")


# ── Uncertainty: a cluster bootstrap over (Analysis, block) pairs (protocol §8) ──────────


class ClusterIndex:
    """The rows of each cluster of a table, so a draw of clusters (with repeats) is a draw
    of their rows, each cluster's as often as it was drawn."""

    def __init__(self, clusters: np.ndarray, universe: Sequence[Any] | None = None) -> None:
        clusters = np.asarray(clusters)
        self.ids = list(np.unique(clusters)) if universe is None else list(universe)
        order = np.argsort(clusters, kind="stable")
        keys, starts = np.unique(clusters[order], return_index=True)
        ends = [*starts[1:].tolist(), len(order)] if len(keys) else []
        bounds = dict(zip(keys.tolist(), zip(starts.tolist(), ends, strict=True), strict=True))
        empty = np.empty(0, dtype=np.int64)
        self._members = [
            order[slice(*bounds[c])] if c in bounds else empty for c in
            (k.item() if hasattr(k, "item") else k for k in self.ids)
        ]

    @property
    def size(self) -> int:
        return len(self.ids)

    def position(self, cluster: Any) -> int:
        return self.ids.index(cluster)

    def rows(self, picks: np.ndarray) -> np.ndarray:
        """The rows of the drawn clusters ``picks`` (positions in `ids`), repeats kept."""
        if not len(picks):
            return np.empty(0, dtype=np.int64)
        return np.concatenate([self._members[int(k)] for k in picks])


#: Batches a worker is given of a pass's draws (`cluster_intervals`), so that a slow batch
#: does not hold the others' workers idle at the end.
BATCHES_PER_WORKER = 4


def cluster_intervals(
    stat: Callable[[np.ndarray], Mapping[str, float | None]], keys: Sequence[str],
    n_clusters: int, draws: int, rng: np.random.Generator, workers: int = 1,
) -> dict[str, dict[str, Any] | None]:
    """The 95% percentile interval of each of ``keys`` of ``stat`` over the same ``draws``
    cluster bootstrap draws, each ``n_clusters`` cluster positions drawn with replacement
    and given to ``stat``. A draw where a key's statistic does not exist (``undefined``) or
    is not finite (``nonfinite``) is counted for it; the bounds are of the rest, and the
    interval is ``complete`` only when every planned draw gave the statistic. No draw is
    made again or replaced. None for every key with fewer than two clusters or no draws.
    The draws are made here, in order, from ``rng``, and their statistics computed across
    ``workers`` forked processes (`drawn_statistics`), so the result is one process's."""
    if n_clusters < 2 or draws < 1:
        return dict.fromkeys(keys)
    values: dict[str, list[float]] = {k: [] for k in keys}
    undefined = dict.fromkeys(keys, 0)
    for got in drawn_statistics(stat, n_clusters, draws, rng, workers):
        for k in keys:
            v = got[k]
            if v is None:
                undefined[k] += 1
            elif np.isfinite(v):
                values[k].append(float(v))
    out: dict[str, dict[str, Any] | None] = {}
    for k in keys:
        kept = values[k]
        out[k] = {"draws": draws, "undefined": undefined[k],
                  "nonfinite": draws - undefined[k] - len(kept),
                  "complete": len(kept) == draws,
                  "lo": float(np.percentile(kept, 2.5)) if kept else None,
                  "hi": float(np.percentile(kept, 97.5)) if kept else None}
    return out


def drawn_statistics(
    stat: Callable[[np.ndarray], Mapping[str, float | None]], n_clusters: int, draws: int,
    rng: np.random.Generator, workers: int,
) -> list[Mapping[str, float | None]]:
    """``stat`` of each of ``draws`` draws of ``n_clusters`` cluster positions, in draw
    order. Each draw's positions come from ``rng`` here, in order, as one process draws
    them, repeats kept; with several ``workers`` the draws are computed in batches
    (`BATCHES_PER_WORKER` a worker) by forked processes inheriting ``stat``."""
    if workers <= 1:
        return [stat(rng.integers(0, n_clusters, n_clusters)) for _ in range(draws)]
    picks = np.stack([rng.integers(0, n_clusters, n_clusters) for _ in range(draws)])
    size = -(-draws // (workers * BATCHES_PER_WORKER))
    batches = [picks[k:k + size] for k in range(0, draws, size)]
    return [got for batch in ordered_map(_draw_batch, batches, workers, shared=stat)
            for got in batch]


def _draw_batch(
    stat: Callable[[np.ndarray], Mapping[str, float | None]], picks: np.ndarray
) -> list[Mapping[str, float | None]]:
    return [stat(p) for p in picks]


def complete(interval: Mapping[str, Any] | None) -> bool:
    """Whether an interval stands: drawn, every planned draw giving its statistic."""
    return interval is not None and interval["complete"] is True


def cluster_interval(
    stat: Callable[[np.ndarray], float | None], n_clusters: int, draws: int,
    rng: np.random.Generator, workers: int = 1,
) -> dict[str, Any] | None:
    """`cluster_intervals` of one statistic."""
    return cluster_intervals(lambda p: {"v": stat(p)}, ["v"], n_clusters, draws, rng,
                             workers)["v"]


def uncertain(
    interval: Mapping[str, Any] | None, low: float | None, high: float | None
) -> bool | None:
    """Whether a failing measure's interval reaches its pass region [``low``, ``high``]
    (None: unbounded on that side), so the failure is uncertain (protocol §8); None
    without a `complete` interval. The failure itself stands either way."""
    if not complete(interval):
        return None
    assert interval is not None
    lo = -np.inf if low is None else low
    hi = np.inf if high is None else high
    return bool(interval["hi"] >= lo and interval["lo"] <= hi)


def strict_json(record: object) -> str:
    """``record`` as JSON with no NaN or infinity: a measure that does not exist is null,
    and a non-finite number reaching here is a fault, refused (`json.dumps` allow_nan)."""
    try:
        return json.dumps(record, indent=1, allow_nan=False, default=_json_default)
    except ValueError as exc:
        raise ValueError(f"a result is not strict JSON (a NaN or infinity): {exc}") from exc


def _json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"{type(value).__name__} is not JSON")


#: The measures a PASS needs, every one of them.
REQUIRED = ("T1", "T2", "T3", "T4", "T5", "T6")


def verdict(
    evidence: Mapping[str, str], *, controls_identical: bool | None,
    inputs_approved: bool | None, tolerances_approved: bool | None,
    uncertain: Sequence[str], requirements: Mapping[str, bool | None] | None = None,
) -> dict[str, Any]:
    """The verdict offered for one ancestry: FAIL where any measure fails, naming the
    failures whose interval reaches their pass region (``uncertain``); PASS only where every
    `REQUIRED` measure passes, the controls were shown identical under both rules, the
    inputs were approved, the tolerances are the approved ones and every other of the
    evidence's ``requirements`` holds; INCONCLUSIVE otherwise (absent, sparse, undefined or
    inconclusive), naming each requirement unmet (``unmet``)."""
    needs = {"controls_identical": controls_identical, "inputs_approved": inputs_approved,
             "tolerances_approved": tolerances_approved, **(requirements or {})}
    unmet = sorted(k for k, v in needs.items() if v is not True)
    missing = [t for t in REQUIRED if t not in evidence]
    if any(v == "fail" for v in evidence.values()):
        out = "FAIL"
    elif missing or any(evidence[t] != "pass" for t in REQUIRED) or unmet:
        out = "INCONCLUSIVE"
    else:
        out = "PASS"
    return {
        "verdict": out, "evidence": dict(evidence), "absent": missing, "unmet": unmet,
        "uncertain": sorted(uncertain) if out == "FAIL" else [],
        "controls_identical": controls_identical, "inputs_approved": inputs_approved,
        "tolerances_approved": tolerances_approved,
        "status": "offered for the owner's agreement",
    }
