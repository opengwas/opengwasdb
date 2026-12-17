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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.completion.block import BlockReaderFactory, ObservedRead, ObservedReader
from opengwasdb.completion.ld_panel import LDBlock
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

#: Predicted-r2 bands, the #579 calibration's (`benchmark_completion_calibration.BINS`).
BINS = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01)
#: What became of each hidden target.
OUTCOMES = ("filled", "below_floor", "gate", "undefined_r", "not_scored")
#: The step of an r2_pred code (spec: an r2 of 1 is code 254); computed here, not decoded
#: by the code under test.
_R2_STEP = 254.0


#: The owner's approval of the proposed tolerances (decision D1), 17 Dec 2026.
RULING = (
    "approved by the owner on 17 Dec 2026: "
    "https://github.com/opengwas/opengwasdb/issues/595#issuecomment-7814335688"
)


@dataclass(frozen=True)
class Tolerances:
    """The tolerances of protocol §8. The defaults are the owner-approved ones (decision D1,
    `RULING`). They are configurable, and every result records them with their `approval`."""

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

    @property
    def approval(self) -> dict[str, Any]:
        """Whether these are the approved tolerances, and the fields that differ if not."""
        differs = sorted(
            f.name for f in fields(self) if getattr(self, f.name) != getattr(_APPROVED, f.name)
        )
        return {"approved": not differs, "differs": differs, "ruling": RULING}

    @classmethod
    def from_json(cls, path: Path) -> Tolerances:
        """Tolerances from a JSON object of fields, as `to_dict` writes it; its recorded
        `approval` is ignored and recomputed."""
        data = json.loads(Path(path).read_text())
        data.pop("approval", None)
        for key in ("se_ratio", "beta_slope"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["error"] = dict(self.error)
        out["approval"] = self.approval
        return out


_APPROVED = Tolerances()


def classify(
    rows: np.ndarray, filled: np.ndarray, below: np.ndarray, pearson_r: float | None,
    min_cor: float,
) -> np.ndarray:
    """Each hidden target's `OUTCOMES`: filled; skipped below the Analysis's floor; or,
    unfilled, by the pair's r: below ``min_cor`` the gate, None or NaN undefined, else a fill
    production did not keep (its code 0, or not a storable Z and SE)."""
    out = np.full(len(rows), "not_scored", dtype="<U11")
    if pearson_r is None or not np.isfinite(pearson_r):
        out[:] = "undefined_r"
    elif pearson_r < min_cor:
        out[:] = "gate"
    out[np.isin(rows, below)] = "below_floor"
    out[np.isin(rows, filled)] = "filled"
    return out


def reference_scale(
    fill_z: np.ndarray, code: np.ndarray, z_obs: np.ndarray, n_obs: np.ndarray,
    n_ref: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fills and truths on the reference-N scale (protocol §7). The fit's imputed z~ is a
    fill's Z over sqrt(r2), since Z = z~ sqrt(r2) (ADR 0116 d3); the truth's
    z~ = z sqrt(N_ref / n). A fill scored 0 has no z~ and is flagged, never divided by."""
    r2 = np.asarray(code, dtype=np.float64) / _R2_STEP
    zero = r2 <= 0
    imp = np.full(len(r2), np.nan)
    imp[~zero] = np.asarray(fill_z, dtype=np.float64)[~zero] / np.sqrt(r2[~zero])
    obs = np.asarray(z_obs, dtype=np.float64) * np.sqrt(np.asarray(n_ref) / np.asarray(n_obs))
    return {"r2": r2, "imp": imp, "obs": obs, "zero_score": zero}


def _r2(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1] ** 2)


def band_calibration(
    r2: np.ndarray, imp: np.ndarray, obs: np.ndarray, clusters: np.ndarray,
    analyses: np.ndarray, tol: Tolerances, scheme: str,
    production_share: Mapping[float, float] | None = None,
) -> dict[str, Any]:
    """Achieved r2, the squared correlation of imputed and true z~, by band of predicted r2
    (T1), and their target-weighted mean error over the bands from 0.5 (T2). A band with
    too few targets, pairs or Analyses is ``sparse`` and outside T2. A sparse band from 0.5
    makes T1 inconclusive unless production's share of it (``production_share`` by band
    ``lo``) is known and under `Tolerances.sparse_production_share`. An unknown share counts
    as material: None (production made no fills) or a band not recorded. Bands below 0.5 are
    reported only."""
    bands: list[dict[str, Any]] = []
    total, weight, t1 = 0.0, 0, "pass"
    for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
        m = (r2 >= lo) & (r2 < hi)
        band: dict[str, Any] = {
            "lo": lo, "hi": min(hi, 1.0), "n": int(m.sum()),
            "clusters": int(len(np.unique(clusters[m]))),
            "analyses": int(len(np.unique(analyses[m]))),
        }
        if (band["n"] < tol.min_band_targets or band["clusters"] < tol.min_band_clusters
                or band["analyses"] < tol.min_band_analyses):
            band["status"] = "sparse"
            share = None if production_share is None else production_share.get(lo)
            material = share is None or share >= tol.sparse_production_share
            if lo >= 0.5 and material and t1 != "fail":
                t1 = "inconclusive"
            bands.append(band)
            continue
        band["predicted"] = float(r2[m].mean())
        band["achieved"] = _r2(imp[m], obs[m])
        over = band["predicted"] - band["achieved"]
        band["overstatement"] = over
        if lo < 0.5:
            band["status"] = "reported"
        else:
            limit = tol.over_high if lo >= 0.8 else tol.over_mid
            band["status"] = "pass" if (over <= limit and -over <= tol.under) else "fail"
            if band["status"] == "fail":
                t1 = "fail"
            total += band["n"] * abs(over)
            weight += band["n"]
        bands.append(band)
    error = total / weight if weight else None
    if error is None:
        t2 = "absent"
        t1 = "absent" if t1 == "pass" else t1
    else:
        t2 = "pass" if error <= tol.error[scheme] else "fail"
    return {"bands": bands, "error": error, "T1": t1, "T2": t2}


def se_ratio(
    se_imp: np.ndarray, r2: np.ndarray, se_obs: np.ndarray, n_obs: np.ndarray,
    n_ref: np.ndarray,
) -> np.ndarray:
    """rho = SE_imp sqrt(r2) / (SE_obs sqrt(n_obs / N_ref)): 1 where the imputed and observed
    SE agree once both are put on the reference-N scale (protocol §7)."""
    return (np.asarray(se_imp) * np.sqrt(r2)) / (
        np.asarray(se_obs) * np.sqrt(np.asarray(n_obs) / np.asarray(n_ref))
    )


def beta_summary(beta_imp: np.ndarray, beta_obs: np.ndarray) -> dict[str, Any]:
    """The OLS slope of observed on imputed beta, their r2, and the relative RMSE."""
    n = int(len(beta_imp))
    if n < 3 or np.std(beta_imp) == 0:
        return {"n": n, "slope": None, "r2": None, "relative_rmse": None}
    return {
        "n": n,
        "slope": float(np.polyfit(beta_imp, beta_obs, 1)[0]),
        "r2": _r2(beta_imp, beta_obs),
        "relative_rmse": float(
            np.sqrt(np.mean((beta_imp - beta_obs) ** 2)) / np.sqrt(np.mean(beta_obs**2))
        ),
    }


def interval_coverage(
    beta_imp: np.ndarray, beta_obs: np.ndarray, se_imp: np.ndarray
) -> dict[str, Any]:
    """The share of targets with |beta_imp - beta_obs| <= 1.96 SE_imp (ADR 0116's
    coverage): interval coverage, apart from fill coverage."""
    covered = int(np.sum(np.abs(beta_imp - beta_obs) <= 1.96 * se_imp))
    n = int(len(beta_imp))
    return {"covered": covered, "n": n, "share": covered / n if n else None}


def signal_errors(
    filled: np.ndarray, z_fill: np.ndarray, z_obs: np.ndarray, tol: Tolerances
) -> dict[str, Any]:
    """False imputed hits (imputed p < `hit_p`, observed p > `null_p`) over imputed hits,
    and missed hits (observed p < `hit_p`, imputed p > `null_p` or not filled) over observed
    hits. T6 judges the false share, and is inconclusive on too few imputed hits."""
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
    if out["imputed_hits"] < tol.min_imputed_hits:
        out["T6"] = "inconclusive"
    else:
        share = out["false_hits"] / out["imputed_hits"]
        out["false_hit_share"] = share
        out["T6"] = "pass" if share <= tol.false_hit_share else "fail"
    return out


#: The measures a PASS needs, every one of them.
REQUIRED = ("T1", "T2", "T3", "T4", "T5", "T6")


def verdict(
    evidence: Mapping[str, str], *, controls_identical: bool | None,
    inputs_approved: bool | None, tolerances_approved: bool | None,
) -> dict[str, Any]:
    """The verdict offered for one ancestry: FAIL where any measure fails; PASS only where
    every `REQUIRED` measure passes, the controls were identical under both rules, the
    inputs were approved and the tolerances are the approved ones; INCONCLUSIVE otherwise
    (absent, sparse or inconclusive)."""
    missing = [t for t in REQUIRED if t not in evidence]
    if any(v == "fail" for v in evidence.values()):
        out = "FAIL"
    elif (missing or any(evidence[t] != "pass" for t in REQUIRED)
          or controls_identical is not True or inputs_approved is not True
          or tolerances_approved is not True):
        out = "INCONCLUSIVE"
    else:
        out = "PASS"
    return {
        "verdict": out, "evidence": dict(evidence), "absent": missing,
        "controls_identical": controls_identical, "inputs_approved": inputs_approved,
        "tolerances_approved": tolerances_approved,
        "status": "offered for the owner's agreement",
    }
