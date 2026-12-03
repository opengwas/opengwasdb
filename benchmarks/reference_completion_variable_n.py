"""Compare the block kernel with SSimp equations on a matched eQTLGen holdout."""

import argparse
import csv
import hashlib
import json
import logging
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pgenlib
from ogquery.genome import ByteGenome
from scipy.linalg import cho_factor, cho_solve, eigvalsh

from opengwasdb.completion.block import complete_block_for_analysis, panel_positions
from opengwasdb.completion.ld_panel import (
    load_block,
    load_ld_eigenvectors,
    open_panel_indel_reference,
)
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.associations import Cells, CsrReader

MODES = ("none", "dep", "ind")
THRESHOLDS = (0.90, 0.95, 0.99)


def candidates(store, panel):
    with (store / "analyses.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    blocks = {
        str(chrom): sorted(
            (int(path.stem.split("-")[0]), int(path.stem.split("-")[1]), path)
            for path in (panel / str(chrom)).glob("*.tsv")
        )
        for chrom in range(1, 23)
    }
    return [a for a in rows if a["trait_chr"] in blocks and a["trait_bp"]], blocks


def match(block, axis, obs):
    keys = block.alids
    slots = np.array([i for i, k in enumerate(keys) if k is not None], dtype=np.int64)
    rows = axis.alid_index.search([keys[i] for i in slots])
    v, bi, oi = np.intersect1d(rows, obs.variant_index, return_indices=True)
    valid = (v >= 0) & np.isfinite(obs.n[oi]) & np.isfinite(obs.z[oi]) & np.isfinite(obs.se[oi])
    return slots[bi[valid]], oi[valid]


def holdout(n, rng):
    shuffled = rng.permutation(len(n))
    ordered = shuffled[np.argsort(n[shuffled], kind="stable")]
    low, high = np.array_split(ordered, 5)[::4]
    parts = [rng.choice(group, max(5, len(group) // 5), replace=False) for group in (low, high)]
    labels = np.zeros(len(n), dtype=np.int8)
    labels[parts[0]], labels[parts[1]] = 1, 2
    return labels


def genotypes(pgen, chrom, keys, slot_pos):
    stem = pgen / f"chr{chrom}"
    with (
        closing(pgenlib.PvarReader(str(stem.with_suffix(".pvar.zst")).encode())) as var,
        closing(pgenlib.PgenReader(str(stem.with_suffix(".pgen")).encode())) as gen,
    ):
        total = var.get_variant_ct()
        assert total == gen.get_variant_ct()
        wanted = {
            key.encode(): idx
            for idx, key in enumerate(keys)
            if key is not None and all(len(allele) == 1 for allele in key.split(":")[-2:])
        }
        max_pos = int(slot_pos.max())
        min_pos = int(slot_pos.min())
        low, high = 0, total
        while low < high:
            mid = (low + high) // 2
            if var.get_variant_pos(mid) < min_pos:
                low = mid + 1
            else:
                high = mid
        pgen_rows, our_rows = [], []
        for row in range(low, total):
            pos = var.get_variant_pos(row)
            if pos > max_pos:
                break
            if var.get_allele_ct(row) != 2:
                continue
            ref, alt = var.get_allele_code(row, 0), var.get_allele_code(row, 1)
            key = b":".join((chrom.encode(), str(pos).encode(), ref, alt))
            if key in wanted:
                pgen_rows.append(row)
                our_rows.append(wanted.pop(key))
        call = np.empty((len(pgen_rows), gen.get_raw_sample_ct()), dtype=np.int8)
        gen.read_list(np.asarray(pgen_rows, dtype=np.uint32), call)
    available = call >= 0
    n_called = available.sum(axis=1)
    keep = n_called >= 0.9 * call.shape[1]
    index = np.asarray(our_rows)[keep]
    call = call[keep]
    available = available[keep]
    mean = np.where(available, call, 0).sum(axis=1) / n_called[keep]
    centered = np.where(available, call - mean[:, None], 0.0)
    norms = np.linalg.norm(centered, axis=1)
    segregating = norms > 0
    return (
        index[segregating],
        centered[segregating] / norms[segregating, None],
        mean[segregating] / 2,
    )


def ssimp_scores(train_g, test_g, train_n, z, target_freq):
    # Block-matched implementation of the SSimp source's shrinkage, missingness,
    # conditional Z and finite-reference quality correction.
    nref = train_g.shape[1]
    nmax = train_n.max()
    lam = 2 / np.sqrt(nref)
    eigen = eigvalsh(train_g.T @ train_g)[::-1]
    peff = np.searchsorted(np.cumsum(eigen), 0.995 * len(train_g)) + 1
    tag_ld = (1 - lam) * (train_g @ train_g.T)
    c = (1 - lam) * (test_g @ train_g.T)
    cross_scale = np.sqrt(train_n / nmax)
    results = {}
    for mode in MODES:
        started = time.perf_counter()
        if mode == "none":
            cov, cross = tag_ld.copy(), c
        elif mode == "dep":
            covariance_multiplier = np.minimum.outer(train_n, train_n)
            covariance_multiplier /= np.maximum.outer(train_n, train_n)
            np.sqrt(covariance_multiplier, out=covariance_multiplier)
            cov, cross = tag_ld * covariance_multiplier, c * cross_scale
        else:
            cov, cross = tag_ld * cross_scale[:, None] * cross_scale, c * cross_scale
        np.fill_diagonal(cov, 1.0)
        factor = cho_factor(cov, overwrite_a=True, check_finite=False)
        raw_z = cross @ cho_solve(factor, z, check_finite=False)
        q = np.einsum("ij,ji->i", cross, cho_solve(factor, cross.T, check_finite=False))
        valid = peff < q * (nref - 1.0)
        adjusted = np.zeros(len(q))
        if np.any(valid):
            adjusted[valid] = 1 - (1 - q[valid]) * (nref - 1.0) / (nref - peff - 1.0)
        with np.errstate(divide="ignore"):
            se = 1 / np.sqrt(2 * target_freq * (1 - target_freq) * nmax * adjusted)
        results[mode] = (raw_z, se, adjusted, time.perf_counter() - started)
    return results


def spectral_ridge(block, eigensystem, slots, tag, test, z, nref):
    """The regularized LD predictor restricted to the baseline's eigenvectors."""
    values, vectors = eigensystem
    basis = block.oriented_eigenvectors(vectors)[slots] * np.sqrt(np.maximum(values, 0))
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    train = basis[tag]
    gram = train.T @ train
    shrinkage = 2 / np.sqrt(nref)
    gram.flat[:: len(gram) + 1] += shrinkage / (1 - shrinkage)
    return basis[test] @ cho_solve(
        cho_factor(gram, check_finite=False), train.T @ z, check_finite=False
    )


def current_scores(block, eigensystem, positions, slots, tag, test, z, se):
    values, vectors = eigensystem
    z_dense = np.full(block.n_ld_snps, np.nan)
    se_dense = np.full_like(z_dense, np.nan)
    z_dense[slots[tag]], se_dense[slots[tag]] = z, se
    started = time.perf_counter()
    result = complete_block_for_analysis(
        z_dense,
        se_dense,
        block.eaf_for_a1(),
        positions,
        block.oriented_eigenvectors(vectors),
        values,
        min_cor=0.7,
    )
    elapsed = time.perf_counter() - started
    z_pred = np.full(test.sum(), np.nan)
    se_pred = np.full_like(z_pred, np.nan)
    _, at, fills = np.intersect1d(slots[test], result.fills["local_index"], return_indices=True)
    z_pred[at] = result.fills["z"][fills]
    se_pred[at] = result.fills["se"][fills]
    return z_pred, se_pred, result.pearson_r, elapsed


def measure(store, panel, pgen, genome_path, seed, n_analyses):
    analyses, blocks = candidates(store, panel)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(analyses), n_analyses, replace=False)
    source = CsrReader.open(store)
    records, details = [], []
    with (
        ByteGenome.open(genome_path) as genome,
        closing(open_store(store).variant_axis(aliases=False)) as axis,
        open_panel_indel_reference(panel) as indels,
    ):
        for index in chosen:
            analysis = analyses[index]
            bp, chrom = int(analysis["trait_bp"]), analysis["trait_chr"]
            path = next((p for start, end, p in blocks[chrom] if start <= bp < end), None)
            if path is None:
                continue
            block = load_block(path, genome=genome, indel_reference=indels)
            if block is None:
                continue
            obs = source.read(
                Cells.analysis(int(analysis["analysis_index"])), expect_spaces=source.spaces
            )
            if obs.n is None:
                raise ValueError("The holdout needs a source release with per-association N")
            slots, rows = match(block, axis, obs)
            if len(rows) < 100:
                continue
            labels = holdout(obs.n[rows], rng)
            positions = panel_positions(block)
            usable, g, freq = genotypes(
                pgen, chrom, [block.alids[i] for i in slots], positions[slots]
            )
            slots, rows, labels = slots[usable], rows[usable], labels[usable]
            tag, test = labels == 0, labels > 0
            if tag.sum() < 100 or not test.any():
                continue
            train, target = rows[tag], rows[test]
            z, se, n = obs.z[train].astype(np.float64), obs.se[train], obs.n[train]
            modes = ssimp_scores(g[tag], g[test], n, z, freq[test])
            result = dict(
                block=block.block_id,
                n=obs.n[target],
                tag_max_n=n.max(),
                stratum=labels[test],
                source_z=obs.z[target],
                source_se=obs.se[target],
            )
            timings, fit = {}, {}
            for threshold in THRESHOLDS:
                key = f"current_{threshold:.2f}"
                eigen = load_ld_eigenvectors(block, threshold)
                pred_z, pred_se, fit[key], timings[key] = current_scores(
                    block, eigen, positions, slots, tag, test, z, se
                )
                result[f"{key}_z"], result[f"{key}_se"] = pred_z, pred_se
                if threshold == THRESHOLDS[0]:
                    result["spectral_ridge_z"] = spectral_ridge(
                        block, eigen, slots, tag, test, z, g.shape[1]
                    )
            for mode, (pred_z, pred_se, _, seconds) in modes.items():
                result[f"ssimp_{mode}_z"], result[f"ssimp_{mode}_se"] = pred_z, pred_se
                timings[f"ssimp_{mode}"] = seconds
            records.append(pd.DataFrame(result))
            details.append(
                dict(
                    analysis=analysis["analysis_id"],
                    block=block.block_id,
                    tags=int(tag.sum()),
                    masked=int(test.sum()),
                    fit=fit,
                    seconds=timings,
                )
            )
            print(f"{block.block_id}: {tag.sum()} tags, {test.sum()} masked", flush=True)
    if not records:
        raise ValueError("The selected Analyses had no eligible holdouts")
    return pd.concat(records, ignore_index=True), details


def summarize(scores, details):
    methods = [f"current_{t:.2f}" for t in THRESHOLDS]
    methods += [f"ssimp_{mode}" for mode in MODES] + ["spectral_ridge"]
    subsets = {
        "all": scores,
        "bottom_quintile": scores[scores.stratum == 1],
        "top_quintile": scores[scores.stratum == 2],
        "below_half_largest_tag_n": scores[scores.n < 0.5 * scores.tag_max_n],
    }
    summary = {}
    for label, subset in subsets.items():
        results = {}
        for name in methods:
            delta = subset[f"{name}_z"] - subset.source_z
            valid = np.isfinite(delta)
            values = {"z_fills": int(valid.sum())}
            if valid.any():
                values["z_rmse"] = float(np.sqrt(np.mean(delta[valid] ** 2)))
            if f"{name}_se" in subset:
                se = subset[f"{name}_se"]
                finite = np.isfinite(se)
                values["finite_se"] = int(finite.sum())
                if finite.any():
                    values["median_se_ratio"] = float(
                        np.median(se[finite] / subset.source_se[finite])
                    )
            results[name] = values
        summary[label] = {"targets": len(subset), "methods": results}

    baseline_key = "current_0.90"
    baseline_fit = [block["fit"][baseline_key] for block in details]
    fit = [value for value in baseline_fit if value is not None and np.isfinite(value)]
    squared_error = (scores[f"{baseline_key}_z"] - scores.source_z) ** 2
    full_ld_error = (scores.ssimp_none_z - scores.source_z) ** 2
    paired = (full_ld_error - squared_error).groupby(scores.block).mean()
    return dict(
        groups=summary,
        blocks=details,
        default_fit_range=[min(fit), max(fit)] if fit else None,
        full_ld_blocks_with_lower_mse=int((paired < 0).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--pgen", required=True, type=Path)
    parser.add_argument("--byte-genome", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--n-analyses", type=int, default=24)
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    started = time.perf_counter()
    scores, details = measure(
        args.store, args.panel, args.pgen, args.byte_genome, args.seed, args.n_analyses
    )
    result = summarize(scores, details)
    manifest = (args.store / "manifest.json").read_bytes()
    result.update(
        store_id=json.loads(manifest)["store_id"],
        store_manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        seed=args.seed,
        sampled_analyses=args.n_analyses,
        wall_seconds=time.perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
