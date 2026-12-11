"""Calibration of Reference Completion on the Pan-UKB EUR panel: fit size, r2_pred basis,
imputed beta and their costs (opengwasdb#579).

On real Dense Store Releases and real composite EUR panel blocks (OGL-00007), each sampled
Analysis's observed variants in a block are split: 20% held out as targets, the rest kept
as tags. The held-out targets are imputed with the production fit (`impute_z_block`) at 200
and at 500 eigenvectors, and with every component the block keeps at 90% variance (`full`:
the fit before opengwasdb#573 capped it). Each is scored with r2_pred:

- `r95`: the score before #579, on the block's 95%-variance basis (`SCORE_VARIANCE`);
- `r200`, `r500`, `rfull`: the same basis cut to the fit's components, raw;
- `r200c`, `r500c`, `rfullc`: those, with each row's variance rescaled to the 95% basis's.

The imputed beta is the production formula, `beta = z_imp * s / sqrt(2pq * N)` with `s`
the tags' SE scale (`se_scale_s`), `p` the panel frequency and `N` the Analysis's
`sample_size`; the true beta is the held-out observation's `z * se`. Every fit and score
is timed single-threaded. Half the Analyses hold out scattered variants and half
contiguous runs of 40, which leave real gaps.

The output JSON holds only aggregates: calibration by band, accuracy gains, beta accuracy by
MAF, 2D histograms for the figures, per Analysis x block timings, and (with `--rates`)
each running completion's observed rate from its checkpoint. The report
`docs/benchmark-output/opengwasdb_579_completion_calibration.qmd` reads it.

    pixi run -e dev python benchmarks/benchmark_completion_calibration.py \\
        --store OGS-00009=/data/opengwasdb/stores-0.4.0/OGS-00009 \\
        --store OGS-00017=/data/opengwasdb/stores-0.4.0/OGS-00017 \\
        --blocks 40 --analyses 16 --nproc 24 \\
        --out docs/benchmark-output/opengwasdb_579_completion_calibration.json

A Store root must hold `store.opengwasdb` and a completion checkpoint
(`.store.opengwasdb.partial.checkpoint`) whose `cpra-panel/` holds the prepared blocks.
"""

from __future__ import annotations

import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
import csv
import dataclasses
import json
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

import opengwasdb
import opengwasdb.layouts.dense.complete as dc
from opengwasdb.completion.impute import impute_z_block
from opengwasdb.completion.ld_panel import load_ld_eigenvectors
from opengwasdb.completion.precision import se_scale_s
from opengwasdb.completion.prepared_panel import read_prepared_block
from opengwasdb.completion.r2_score import predicted_r2, score_basis

PANEL = Path(
    "/data/opengwasdb/reference/panukb-hgdp1kgp-cpra-eur-ld-f22266a1/panel/EUR/cpra_panel.json"
)
CHECKPOINT = ".store.opengwasdb.partial.checkpoint"
#: The LD variance r2_pred's basis retained before #579 scored it on the fit's components.
SCORE_VARIANCE = 0.95
FITS = ("200", "500", "full")
SCORES = ("r95", "rfullc", "rfull", "r500c", "r500", "r200c", "r200")
BINS = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01)
MAF_BINS = (0.0, 0.001, 0.01, 0.05, 0.51)
K90_BINS = (0, 300, 600, 1000, 1500, 100_000)
SHARE_BINS = (0.0, 0.2, 0.35, 0.5, 0.7, 1.01)
RUN = 40


def _components(fit: str, available: int, k90: int) -> int:
    """How many leading components fit ``fit`` keeps of ``available``: all of the 90%
    eigensystem's for ``full``, else at most its size."""
    return k90 if fit == "full" else min(int(fit), available)


HOLDOUT = 0.2
CASES_MIN = 1000
HIST_BINS = 100
SAIGE_BAND = (-1.06, -0.94)


# --------------------------------------------------------------------------- per block


def _holdout(obs: np.ndarray, j: int, rng: np.random.Generator) -> np.ndarray:
    """Scattered for even Analyses, contiguous runs of `RUN` observed variants for odd."""
    want = max(1, int(len(obs) * HOLDOUT))
    if j % 2 == 0:
        return np.sort(rng.choice(obs, want, replace=False))
    mask = np.zeros(len(obs), dtype=bool)
    while mask.sum() < want:
        start = int(rng.integers(0, max(1, len(obs) - RUN)))
        mask[start : start + RUN] = True
    return obs[mask]


def _timed(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def _block_inputs(store: Path, name: str, analyses: np.ndarray, panel_n: dict[str, int]) -> Any:
    block = read_prepared_block(store / CHECKPOINT / "cpra-panel" / name)
    v90, e90 = load_ld_eigenvectors(block, 0.9)
    v95, e95 = load_ld_eigenvectors(block, SCORE_VARIANCE)
    e90, e95 = block.oriented_eigenvectors(e90), block.oriented_eigenvectors(e95)
    pn = panel_n[name.removesuffix(".npz")]
    bases = {"r95": score_basis(v95, e95, pn)}
    for k in FITS:
        kk = _components(k, len(v95), len(v90))
        bases[f"r{k}"] = score_basis(v95[:kk], e95[:, :kk].copy(), pn)
    release = store / "store.opengwasdb"
    local, src = dc._match_source_rows(release, block.alids)
    st = dc.open_store(release)
    reader = dc.DenseGridReader.open(st.arrays(mode="r"), st.manifest.encoding, source=dc._SOURCE)
    cells = reader.inspect(dc.Cells.variants(src), expect_spaces=reader.spaces)
    z = np.full((len(block.alids), len(analyses)), np.nan)
    se = np.full_like(z, np.nan)
    z[local, :] = dc._by_row(cells.z, reader.n_analyses)[:, analyses]
    se[local, :] = dc._by_row(cells.se, reader.n_analyses)[:, analyses]
    # The production-shaped timing gets its own bases: their tag-set memo then holds only
    # the block's production tag sets, as a completion's does (PR #577).
    production = {k: dataclasses.replace(b) for k, b in bases.items()}
    return block.eaf_for_a1(), v90, e90, bases, z, se, production


def _production_timing(zj: np.ndarray, v90: np.ndarray, e90: np.ndarray, bases: Any) -> Any:
    """What a completion pays for one Analysis in a block: the fit on every observed tag
    imputing every unobserved row, and the score of every unobserved row. ``tagset_new``
    is False when an earlier Analysis in this block had the same tags, whose factor the
    score then reuses; a completion without the memo (before PR #577) pays the new cost."""
    obs = np.flatnonzero(np.isfinite(zj))
    unobs = np.flatnonzero(~np.isfinite(zj))
    timing: dict[str, Any] = {
        "tagset_new": (obs.astype(np.int64).tobytes(), None) not in bases["r95"].solved,
        "n_targets_prod": len(unobs),
    }
    for k in FITS:
        kk = _components(k, len(v90), len(v90))
        _, timing[f"prod_fit{k}_s"] = _timed(impute_z_block, zj, e90[:, :kk], v90[:kk], min_cor=0.7)
    for key in ("r95", *(f"r{k}" for k in FITS)):
        _, timing[f"prod_score{key[1:]}_s"] = _timed(predicted_r2, bases[key], obs, unobs, None)
    return timing


def _one_analysis(j: int, ai: int, args: tuple[Any, ...], nref: float, seed: int) -> Any:
    eaf, v90, e90, bases, z, se, production = args
    zj = z[:, j]
    obs = np.flatnonzero(np.isfinite(zj))
    if len(obs) < 50:
        return None
    held = _holdout(obs, j, np.random.default_rng(seed * 100_003 + ai))
    tags = np.setdiff1d(obs, held)
    masked = zj.copy()
    masked[held] = np.nan
    rec: dict[str, Any] = {"z": zj[held], "beta_true": zj[held] * se[held, j], "p": eaf[held]}
    timing: dict[str, Any] = _production_timing(zj, v90, e90, production)
    s = se_scale_s(se[tags, j], eaf[tags], nref)
    h = 2.0 * eaf[held] * (1.0 - eaf[held])
    for k in FITS:
        kk = _components(k, len(v90), len(v90))
        (pred, _), timing[f"fit{k}_s"] = _timed(
            impute_z_block, masked, e90[:, :kk], v90[:kk], min_cor=0.7
        )
        rec[f"imp{k}"] = np.full(len(held), np.nan) if pred is None else pred[held]
        with np.errstate(invalid="ignore", divide="ignore"):
            rec[f"beta{k}"] = rec[f"imp{k}"] * s / np.sqrt(h * nref)
    for key in ("r95", *(f"r{k}" for k in FITS)):
        rec[key], timing[f"score{key[1:]}_s"] = _timed(predicted_r2, bases[key], tags, held, None)
    full = bases["r95"]
    for k in FITS:
        sub = bases[f"r{k}"]
        rec[f"r{k}c"] = np.clip(rec[f"r{k}"] / sub.d[held] * full.d[held], 0.0, None)
    timing.update(n_rows=len(zj), n_tags=len(tags), k90=len(v90), k95=full.w.shape[1])
    return rec, timing


def run_block(job: tuple[str, str, list[int], dict[int, float], dict[str, int], int]) -> Any:
    store, name, analyses, nref, panel_n, seed = job
    t0 = time.perf_counter()
    inputs = _block_inputs(Path(store), name, np.array(analyses), panel_n)
    recs, timings = [], []
    for j, ai in enumerate(analyses):
        out = _one_analysis(j, ai, inputs, nref[ai], seed)
        if out is None:
            continue
        rec, timing = out
        n = len(rec["z"])
        rec.update(
            ai=np.full(n, ai),
            runs=np.full(n, j % 2),
            k90=np.full(n, timing["k90"]),
            tag_share=np.full(n, timing["n_tags"] / timing["n_rows"]),
        )
        recs.append(rec)
        timings.append({"block": name, "analysis_index": ai, **timing})
    merged = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]} if recs else None
    return name, merged, timings, time.perf_counter() - t0


# --------------------------------------------------------------------------- aggregates


def _r2(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1] ** 2)


def calibration(d: dict[str, np.ndarray], fit: int, score: str, sel: np.ndarray) -> dict[str, Any]:
    """Achieved r2 (squared correlation of imputed and true z) in bands of predicted r2."""
    imp, z, r = d[f"imp{fit}"][sel], d["z"][sel], d[score][sel]
    ok = np.isfinite(imp) & np.isfinite(z) & np.isfinite(r)
    imp, z, r = imp[ok], z[ok], r[ok]
    bands, err, n_err, err_low, n_low = [], 0.0, 0, 0.0, 0
    for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
        m = (r >= lo) & (r < hi)
        n = int(m.sum())
        band: dict[str, Any] = {"lo": lo, "hi": min(hi, 1.0), "n": n}
        if n >= 30:
            band.update(predicted=float(r[m].mean()), achieved=_r2(imp[m], z[m]))
            gap = abs(band["achieved"] - band["predicted"])
            err, n_err = err + n * gap, n_err + n
            if hi <= 0.8:
                err_low, n_low = err_low + n * gap, n_low + n
        bands.append(band)
    return {
        "bands": bands,
        "error": err / max(n_err, 1),
        "error_below_0_8": err_low / n_low if n_low else None,
        "n_below_0_8": n_low,
        "mean_predicted": float(r.mean()),
        "achieved": _r2(imp, z),
        "n": int(len(r)),
    }


def gains(d: dict[str, np.ndarray]) -> dict[str, Any]:
    """Fit 500 against fit 200, and the full fit beside them, per (block, Analysis) pair, by
    the block's LD complexity and the Analysis's coverage. Pairs are those both capped fits
    filled; the full fit's r2 is over its own fills there (NaN where it filled none)."""
    key = d["block"] * 1_000_000 + d["ai"]
    both = np.isfinite(d["imp200"]) & np.isfinite(d["imp500"])
    pairs = []
    for k in np.unique(key):
        m = (key == k) & both
        if m.sum() < 100:
            continue
        z = d["z"][m]
        pairs.append(
            (
                d["k90"][m][0],
                d["tag_share"][m][0],
                _r2(d["imp200"][m], z),
                _r2(d["imp500"][m], z),
                int(m.sum()),
                _r2(d["impfull"][m][full], z[full])
                if (full := np.isfinite(d["impfull"][m])).sum() >= 100
                else np.nan,
            )
        )
    a = np.array(pairs, dtype=float)
    k90, share, r200, r500, n, rfull = a.T
    gain = r500 - r200

    def by(values: np.ndarray, edges: tuple[float, ...]) -> list[dict[str, Any]]:
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            s = (values >= lo) & (values < hi)
            if s.sum() >= 5:
                rows.append(
                    {
                        "lo": lo,
                        "hi": hi,
                        "pairs": int(s.sum()),
                        "fit200": float(np.average(r200[s], weights=n[s])),
                        "fit500": float(np.average(r500[s], weights=n[s])),
                        "gain": float(np.average(gain[s], weights=n[s])),
                        **_full_columns(rfull[s], r500[s], n[s]),
                    }
                )
        return rows

    return {
        "pairs": len(a),
        "median_gain": float(np.median(gain)),
        "share_gain_below_0_01": float(np.mean(gain < 0.01)),
        "by_k90": by(k90, K90_BINS),
        "by_tag_share": by(share, SHARE_BINS),
        "corr_gain_k90_x_share": float(np.corrcoef(gain, k90 * share)[0, 1]),
    }


def _full_columns(rfull: np.ndarray, r500: np.ndarray, n: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(rfull)
    if not ok.any():
        return {"full_pairs": 0}
    return {
        "full_pairs": int(ok.sum()),
        "fitfull": float(np.average(rfull[ok], weights=n[ok])),
        "gain_full_over_500": float(np.average(rfull[ok] - r500[ok], weights=n[ok])),
    }


def _hist(x: np.ndarray, y: np.ndarray, lim: float) -> list[list[int]]:
    counts, _, _ = np.histogram2d(x, y, bins=HIST_BINS, range=[[-lim, lim], [-lim, lim]])
    return counts.astype(int).tolist()


def _against_truth(fit: str, x: np.ndarray, t: np.ndarray) -> dict[str, Any]:
    """r2 and slope of true on imputed beta over the targets ``fit`` filled."""
    f = np.isfinite(x)
    return {
        f"n_fit{fit}": int(f.sum()),
        f"r2_fit{fit}": _r2(x[f], t[f]),
        f"slope_true_on_fit{fit}": float(np.polyfit(x[f], t[f], 1)[0]),
    }


def beta_accuracy(d: dict[str, np.ndarray], sel: np.ndarray) -> dict[str, Any]:
    """Imputed against true beta: by MAF, and 2D histograms of the MAF >= 1% targets."""
    maf = np.minimum(d["p"], 1.0 - d["p"])
    ok = sel & np.isfinite(d["beta200"]) & np.isfinite(d["beta500"]) & np.isfinite(d["beta_true"])
    by_maf = []
    for lo, hi in zip(MAF_BINS[:-1], MAF_BINS[1:], strict=True):
        m = ok & (maf >= lo) & (maf < hi)
        if m.sum() < 100:
            continue
        row: dict[str, Any] = {"lo": lo, "hi": min(hi, 0.5), "n": int(m.sum())}
        for k in FITS:
            row.update(_against_truth(k, d[f"beta{k}"][m], d["beta_true"][m]))
        row["r2_fit200_fit500"] = _r2(d["beta200"][m], d["beta500"][m])
        by_maf.append(row)
    common = ok & (maf >= 0.01)
    t = d["beta_true"][common]
    lim = float(
        np.percentile(np.abs(np.concatenate([d["beta200"][common], d["beta500"][common], t])), 99.9)
    )
    out: dict[str, Any] = {
        "by_maf": by_maf,
        "common": {"n": int(common.sum()), "lim": lim},
        "saige_band_share": float(np.mean((t > SAIGE_BAND[0]) & (t < SAIGE_BAND[1]))),
        "hist": {
            **{
                f"true_vs_fit{k}": _hist(t[f], x[f], lim)
                for k in FITS
                if (f := np.isfinite(x := d[f"beta{k}"][common])).any()
            },
            "fit200_vs_fit500": _hist(d["beta200"][common], d["beta500"][common], lim),
        },
    }
    for k in FITS:
        out["common"].update(_against_truth(k, d[f"beta{k}"][common], t))
    out["common"]["r2_fit200_fit500"] = _r2(d["beta200"][common], d["beta500"][common])
    return out


def timing_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Seconds per Analysis x block. ``prod_score*_new_s`` are the scores of tag sets not
    seen before in the block: what every Analysis paid before PR #577's memo."""
    keys = [k for k in rows[0] if k.endswith("_s")]
    new = [r for r in rows if r["tagset_new"]]
    out: dict[str, Any] = {"pairs": len(rows), "tagset_new_share": len(new) / len(rows)}
    columns = [(k, k, rows) for k in keys]
    columns += [
        (k.removesuffix("_s") + "_new_s", k, new) for k in keys if k.startswith("prod_score")
    ]
    for name, k, subset in columns:
        v = np.array([r[k] for r in subset])
        out[name] = {
            q: float(np.percentile(v, p)) for q, p in (("p10", 10), ("median", 50), ("p90", 90))
        }
        out[name]["mean"] = float(v.mean())
    for k in ("k90", "k95", "n_rows", "n_tags", "n_targets_prod"):
        v = np.array([r[k] for r in rows])
        out[k] = {
            "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)),
        }
    return out


def checkpoint_rate(root: Path) -> dict[str, Any] | None:
    """A completion's observed rate: blocks its checkpoint holds over the span they took."""
    blocks = root / CHECKPOINT / "blocks"
    if not blocks.is_dir():
        return None
    times = sorted(p.stat().st_mtime for p in blocks.iterdir())
    if len(times) < 3:
        return None
    hours = (times[-1] - times[0]) / 3600
    params = json.loads((root / CHECKPOINT / "build_params.json").read_text())
    return {
        "blocks_total": sum(1 for _ in (root / CHECKPOINT / "cpra-panel").glob("*/*.npz")),
        "blocks_done": len(times),
        "first": datetime.fromtimestamp(times[0], UTC).isoformat(timespec="minutes"),
        "last": datetime.fromtimestamp(times[-1], UTC).isoformat(timespec="minutes"),
        "blocks_per_hour": (len(times) - 1) / hours,
        "max_components": params.get("max_components"),
    }


# --------------------------------------------------------------------------- driver


def _store_jobs(
    root: Path, n_blocks: int, n_analyses: int, seed: int, panel_n: dict[str, int]
) -> Any:
    cpra = root / CHECKPOINT / "cpra-panel"
    names = sorted(str(p.relative_to(cpra)) for p in cpra.glob("*/*.npz"))
    names = [n for n in names if n.split("/")[0] not in ("X", "Y", "MT")]
    if len(names) < n_blocks:
        raise SystemExit(
            f"{root}: {len(names)} autosomal panel blocks under {cpra}, not {n_blocks}"
        )
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(names, n_blocks, replace=False).tolist())
    rows = list(csv.DictReader((root / "store.opengwasdb" / "analyses.tsv").open(), delimiter="\t"))
    picked = np.sort(rng.choice(len(rows), n_analyses, replace=False)).tolist()
    nref = {int(r["analysis_index"]): float(r["sample_size"]) for r in rows}
    cases = {int(r["analysis_index"]): float(r["n_cases"] or "nan") for r in rows}
    meta = [
        {
            "analysis_index": a,
            "analysis_id": rows[a]["analysis_id"],
            "sample_size": nref[a],
            "n_cases": None if np.isnan(cases[a]) else cases[a],
        }
        for a in picked
    ]
    jobs = [(str(root), name, picked, nref, panel_n, seed) for name in chosen]
    return chosen, meta, cases, jobs


def run_store(
    label: str, root: Path, args: argparse.Namespace, panel_n: dict[str, int]
) -> dict[str, Any]:
    chosen, meta, cases, jobs = _store_jobs(root, args.blocks, args.analyses, args.seed, panel_n)
    print(f"{label}: {len(chosen)} blocks x {len(meta)} Analyses", flush=True)
    parts, timings = [], []
    with ProcessPoolExecutor(args.nproc) as pool:
        for name, merged, block_timings, dt in pool.map(run_block, jobs):
            print(
                f"  {name}: {0 if merged is None else len(merged['z'])} targets, {dt:.0f}s",
                flush=True,
            )
            if merged is not None:
                merged["block"] = np.full(len(merged["z"]), chosen.index(name))
                parts.append(merged)
            timings += block_timings
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    everything = np.ones(len(d["z"]), dtype=bool)
    schemes = {"all": everything, "scattered": d["runs"] == 0, "runs": d["runs"] == 1}
    case_n = np.array([cases[int(a)] for a in d["ai"]])
    subsets = {"all": everything}
    if np.any(case_n < CASES_MIN):
        subsets[f"cases_ge_{CASES_MIN}"] = ~(case_n < CASES_MIN)
        subsets[f"cases_lt_{CASES_MIN}"] = case_n < CASES_MIN
    return {
        "label": label,
        "root": str(root),
        "blocks": chosen,
        "analyses": meta,
        "targets": int(len(d["z"])),
        "median_tag_share": float(np.median(d["tag_share"])),
        "calibration": {
            scheme: {f"fit{f}": {s: calibration(d, f, s, sel) for s in SCORES} for f in FITS}
            for scheme, sel in schemes.items()
        },
        "gains": gains(d),
        "beta": {name: beta_accuracy(d, sel) for name, sel in subsets.items()},
        "timings": timing_summary(timings),
        "rate": checkpoint_rate(root),
    }


def _git_rev() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parent,
    )
    return out.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", action="append", required=True, help="LABEL=STORE_ROOT")
    ap.add_argument("--rates", action="append", default=[], help="LABEL=STORE_ROOT, rate only")
    ap.add_argument("--blocks", type=int, default=40)
    ap.add_argument("--analyses", type=int, default=16)
    ap.add_argument("--seed", type=int, default=601)
    ap.add_argument("--nproc", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    panel = json.loads(PANEL.read_text())["cpra_panel"]
    panel_n = {k: int(v["n"]) for k, v in panel["blocks"].items()}
    started = datetime.now(UTC)
    stores = [
        run_store(lbl, Path(p), args, panel_n) for lbl, p in (s.split("=", 1) for s in args.store)
    ]
    rates = {lbl: checkpoint_rate(Path(p)) for lbl, p in (s.split("=", 1) for s in args.rates)}
    result = {
        "issue": "opengwas/opengwasdb#579",
        "started": started.isoformat(timespec="minutes"),
        "finished": datetime.now(UTC).isoformat(timespec="minutes"),
        "opengwasdb": opengwasdb.__version__,
        "git_rev": _git_rev(),
        "host": platform.node(),
        "load_average_at_start": os.getloadavg(),
        "nproc": args.nproc,
        "seed": args.seed,
        "holdout": HOLDOUT,
        "run_length": RUN,
        "panel": {
            "manifest": str(PANEL),
            "blocks": len(panel["blocks"]),
            "empty_blocks": len(panel["empty_blocks"]),
        },
        "fits": list(FITS),
        "score_variance": SCORE_VARIANCE,
        "stores": stores,
        "rates": rates,
    }
    args.out.write_text(json.dumps(result, separators=(",", ":")))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
