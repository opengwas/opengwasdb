#!/usr/bin/env python3
"""#519 / epic #526: real-data checks of chrX in the joined Pan-UKB EUR LD Store. Read only.

    pixi run -e dev python benchmarks/benchmark_519_x_ld_checks.py \
        --output docs/benchmark-output/opengwasdb_519_x_ld_checks.json

Inputs (all read only; nothing is written under /data/opengwasdb/stores or ld-stores):
  NEW    /data/opengwasdb/ld-stores/panukb-EUR-X-k15/panukb-EUR-X-k15.store
  SOURCE /data/opengwasdb/ld-stores/panukb-EUR-k15/panukb-EUR-k15.store
  Stores /data/opengwasdb/stores/OGS-000{11,17,...}/store.opengwasdb (5e-8 tier, via `Tiers`)

Measures: (1) autosomal r and proxies identical to SOURCE; (2) X rows of each EUR Analysis
clumped through `LDStore.clump` (absent share, clumps, lead-member r spot checks); (3) PAR
and non-PAR neighbour r against the autosomes'; (4) warm time per query, X against autosomes.
Seeded (--seed). No plink2 yardstick: the Pan-UKB genotypes are not on this host.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ogquery.ld.query.ldstore import LDStore
from ogquery.ld.query.ldstore import open as open_ld

from benchmarks import _artifact
from opengwasdb.clumps import Tiers, ancestries, tier_components
from opengwasdb.store import open_store

NEW = "/data/opengwasdb/ld-stores/panukb-EUR-X-k15/panukb-EUR-X-k15.store"
SOURCE = "/data/opengwasdb/ld-stores/panukb-EUR-k15/panukb-EUR-k15.store"
STORES = Path("/data/opengwasdb/stores")
CANDIDATES = ["OGS-00011", "OGS-00017", "OGS-00032", "OGS-00006", "OGS-00009", "OGS-00012",
              "OGS-00027"]
#: The engine clumps at kb 10,000 (ADR 0106 §2), which both panukb stores refuse
#: (`window_over_far`: far_bp is 8,032,456). The read-only API is asked at 8,000 kb instead;
#: `refusal_at_engine_kb` records the refusal itself.
CLUMP_KB = 8_000
PANUKB_VARIANTS = Path("/data/opengwasdb/reference/panukb-ld-eur-chrX/variants-X.tsv.bgz")
CHAIN = Path("/data/opengwasdb/reference/liftover/hg19ToHg38.over.chain.gz")
FASTA = Path("/data/opengwasdb/reference/grch38/hg38.fa.gz")
PARS = [(10001, 2781479), (155701383, 156030895)]
AUTOSOMES = [str(c) for c in range(1, 23)]
CHROM_LEN = {"1": 248e6, "2": 242e6, "3": 198e6, "4": 190e6, "5": 181e6, "6": 170e6,
             "7": 159e6, "8": 145e6, "9": 138e6, "10": 133e6, "11": 135e6, "12": 133e6,
             "13": 114e6, "14": 107e6, "15": 102e6, "16": 90e6, "17": 83e6, "18": 80e6,
             "19": 58e6, "20": 64e6, "21": 46e6, "22": 50e6}


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(a, b, equal_nan=True)) if a.dtype.kind == "f" else bool(
        np.array_equal(a, b))


def common_in(store: LDStore, chrom: str, start: int, stop: int, k: int,
              rng: np.random.Generator) -> list[str]:
    v = store.variants_in(chrom, start, stop)
    ok = np.flatnonzero((v.a1_frequency > 0.05) & (v.a1_frequency < 0.95))
    if len(ok) < k:
        return []
    return [str(v.alid[i]) for i in np.sort(rng.choice(ok, k, replace=False))]


def autosomal_pairs(new: LDStore, old: LDStore, rng: np.random.Generator) -> dict[str, Any]:
    pairs = compared = nan_equal_cells = differing = unstored = 0
    far_pairs = 0
    sets = []
    while pairs < 1000:
        chrom = str(rng.choice(AUTOSOMES))
        pos = int(rng.uniform(1e6, CHROM_LEN[chrom] - 1e7))
        far = len(sets) % 2 == 1
        a = common_in(new, chrom, pos, pos + 1_000_000, 5, rng)
        # a far set draws half of its variants 4.5-7.5 Mb away: beyond near_bp (3 Mb)
        b = common_in(new, chrom, pos + 4_500_000, pos + 5_500_000, 5, rng) if far else []
        names = a + b
        if len(a) < 5 or (far and len(b) < 5):
            continue
        sets.append(names)
        mn, mo = new.matrix(names), old.matrix(names)
        n = len(names)
        upper = np.triu_indices(n, 1)
        compared += 1
        pairs += len(upper[0])
        if far:
            far_pairs += 25
        x, y = mn.r[upper], mo.r[upper]
        unstored += int(np.isnan(x).sum())
        differing += int((~((x == y) | (np.isnan(x) & np.isnan(y)))).sum())
        nan_equal_cells += int((np.isnan(x) & np.isnan(y)).sum())
        if mn.absent != mo.absent or not same(mn.variants.alid, mo.variants.alid):
            differing += 1
    return {"pairs": pairs, "request_sets": compared, "far_pairs_in_sets": far_pairs,
            "pairs_unstored_in_both": nan_equal_cells, "pairs_unstored_in_new": unstored,
            "pairs_differing": differing, "seed_sets_first": sets[:2]}


def autosomal_proxies(new: LDStore, old: LDStore, rng: np.random.Generator) -> dict[str, Any]:
    names: list[str] = []
    while len(names) < 200:
        chrom = str(rng.choice(AUTOSOMES))
        pos = int(rng.uniform(1e6, CHROM_LEN[chrom] - 1e7))
        names += common_in(new, chrom, pos, pos + 2_000_000, 2, rng)
    names = names[:200]
    pn, po = new.proxies(names, kb=3000), old.proxies(names, kb=3000)
    equal = all(same(getattr(pn, f), getattr(po, f))
                for f in ("query", "proxy", "r", "r2", "distance")) and pn.absent == po.absent
    return {"queries": len(names), "proxy_rows_new": len(pn), "proxy_rows_source": len(po),
            "absent": len(pn.absent), "identical": equal}


def tiers_of(name: str) -> tuple[Any, Tiers, list[str]] | None:
    release = open_store(STORES / name / "store.opengwasdb")
    ancs = ancestries(release)
    return release, Tiers.read(release, tier_components(release, len(ancs))), ancs


def x_clumping(new: LDStore, rng: np.random.Generator) -> dict[str, Any]:
    out: dict[str, Any] = {"stores": {}}
    spot: list[dict[str, Any]] = []
    absent_names: list[tuple[str, int]] = []
    for name in CANDIDATES:
        release, tiers, ancs = tiers_of(name)
        ident = tiers.identity
        x_ident = int((ident.chromosome == "X").sum())
        entry: dict[str, Any] = {"format": release.manifest.format_version,
                                 "x_identities": x_ident, "ancestries": sorted(set(ancs))}
        out["stores"][name] = entry
        if not x_ident:
            continue
        if sorted(set(ancs)) != ["EUR"]:
            entry["clumped"] = False
            entry["why"] = "Assigned Ancestry is not EUR throughout"
            continue
        rows = absent = ambiguous = imputed = 0
        clumps = analyses = 0
        seconds = 0.0
        sizes = []
        for i in range(len(ancs)):
            part = tiers.slice(i)
            if not len(part.identity):
                continue
            on_x = ident.chromosome[part.identity] == "X"
            if not on_x.any():
                continue
            analyses += 1
            rows += int(on_x.sum())
            imputed += int((part.imputed & on_x).sum())
            amb = ~part.imputed & on_x & ident.ambiguous[part.identity]
            ambiguous += int(amb.sum())
            given = np.flatnonzero(~part.imputed & on_x & ~amb)
            names = ident.sorted_alid[part.identity[given]]
            score = part.abs_z[given]
            started = time.perf_counter()
            found = new.clump(list(names), score, r2=new.t_far, kb=CLUMP_KB)
            seconds += time.perf_counter() - started
            gone = set(found.absent)
            absent += len(gone)
            absent_names += [(str(n), int(ident.position[part.identity[g]]))
                             for n, g in zip(names, given, strict=True) if n in gone][:50]
            leads = np.unique(found.lead[~np.isin(found.alid, list(gone))]) if len(gone) \
                else np.unique(found.lead)
            clumps += len(leads)
            sizes.append(len(found.alid))
            members = np.flatnonzero((found.lead != found.alid)
                                     & ~np.isin(found.alid, list(gone)))
            if len(members) and len(spot) < 400:
                for m in rng.choice(members, min(4, len(members)), replace=False):
                    spot.append({"store": name, "analysis": i, "lead": str(found.lead[m]),
                                 "member": str(found.alid[m]), "r_clump": float(found.r[m])})
        entry.update({"clumped": True, "analyses_with_x_rows": analyses, "x_rows": rows,
                      "imputed": imputed, "ambiguous": ambiguous,
                      "absent_from_ld_store": absent,
                      "absent_share": absent / max(rows - imputed - ambiguous, 1),
                      "clumps": clumps, "clump_seconds_total": round(seconds, 3)})
    # spot checks: matrix r of each lead-member pair against the r the clump reported
    bad = 0
    for s in spot:
        m = new.matrix([s["lead"], s["member"]])
        s["r_matrix"] = float(m.r[0, 1])
        s["r2"] = s["r_clump"] ** 2
        bad += int(not (s["r_matrix"] == s["r_clump"]))
    out["spot_checks"] = {"pairs": len(spot), "clump_r_differs_from_matrix_r": bad,
                          "min_r2": min((s["r2"] for s in spot), default=None),
                          "sample": spot[:10]}
    reasons = {"position_held_other_alleles": 0, "position_not_held": 0, "in_par": 0}
    for _n, pos in absent_names:
        if any(a <= pos <= b for a, b in PARS):
            reasons["in_par"] += 1
        if new.count_in("X", pos, pos) > 0:
            reasons["position_held_other_alleles"] += 1
        else:
            reasons["position_not_held"] += 1
    out["absent_reasons_sample"] = {"n": len(absent_names), **reasons,
                                    "first": [n for n, _ in absent_names[:10]]}
    return out


def chain_x_blocks() -> np.ndarray:
    """hg19ToHg38's chrX-to-chrX blocks as rows (hg38 start, hg38 end, hg19 start, strand), 0-based,
    half open, in forward hg38 coordinates (a `-` chain's blocks are flipped)."""
    blocks: list[tuple[int, int, int, int]] = []
    with gzip.open(CHAIN, "rt") as stream:
        head: list[str] | None = None
        t = q = 0
        for line in stream:
            f = line.split()
            if not f:
                head = None
            elif f[0] == "chain":
                head = f if (f[2] == "chrX" and f[7] == "chrX") else None
                if head:
                    t, q = int(head[5]), int(head[10])
            elif head:
                size = int(f[0])
                if head[9] == "+":
                    blocks.append((q, q + size, t, 1))
                else:
                    size_q = int(head[8])
                    blocks.append((size_q - q - size, size_q - q, t, -1))
                if len(f) == 3:
                    t += size + int(f[1])
                    q += size + int(f[2])
    return np.array(blocks, dtype=np.int64)


def hg19_of(position: int, blocks: np.ndarray) -> list[int]:
    """The 1-based hg19 positions the chain places at hg38 `position` (several chains may).
    A `-` block runs the other way, so its t is read from the block's far end."""
    p0 = position - 1
    hit = blocks[(blocks[:, 0] <= p0) & (p0 < blocks[:, 1])]
    return [int(b[2] + ((p0 - b[0]) if b[3] > 0 else (b[1] - 1 - p0))) + 1 for b in hit]


def absent_reasons(names: list[str], positions: np.ndarray) -> dict[str, Any]:
    """Sort each absent non-PAR X hit by Pan-UKB's own list, after the importer's lift:
    in no list row / in a row the lift dropped / in a row the lift kept (a defect unless it
    is one of the displaced or collision drops, which are counted apart)."""
    from collections import Counter

    from opengwasdb.ld.build.importing import lift as importer

    lifter = importer.optional_module("pyliftover").LiftOver(str(CHAIN))
    reference = importer._reference(FASTA, "X")
    kept: Counter[str] = Counter()
    kept_at: dict[str, int] = {}
    at_target: dict[int, list[str]] = {}
    source_positions: set[int] = set()
    n_rows = n_lost = 0
    reasons: Counter[str] = Counter()
    for _, rows in importer.variant_chromosomes(PANUKB_VARIANTS):
        for row in rows:
            n_rows += 1
            source_positions.add(row.position)
            mapped = importer._mapped(row, lifter)
            got = importer._target(row, lifter, reference)
            if not isinstance(mapped, str):
                at_target.setdefault(mapped[0] + 1, []).append(
                    got if isinstance(got, str) else "lifted")
            if isinstance(got, str):
                n_lost += 1
                reasons[got] += 1
            else:
                kept[got.alid] += 1
                kept_at[got.alid] = got.position
    blocks = chain_x_blocks()
    out: Counter[str] = Counter()
    detail: Counter[str] = Counter()
    for name, position in zip(names, positions, strict=True):
        position = int(position)
        if name in kept:
            key = ("lifted_but_identity_collision" if kept[name] > 1
                   else "lifted_and_kept_still_absent")
        elif any(r != "lifted" for r in at_target.get(position, [])):
            key = "in_list_dropped_by_lift"
            detail.update(r for r in at_target[position] if r != "lifted")
        elif position in at_target:
            key = "lifted_at_position_other_alleles_still_absent"
        elif any(q in source_positions for q in hg19_of(position, blocks)):
            key = "in_list_dropped_by_lift"
            detail["liftover_missing_or_ambiguous_at_source_position"] += 1
        else:
            key = "not_in_panukb_list"
        out[key] += 1
    return {"source_rows": n_rows, "source_rows_not_lifted": n_lost,
            "source_loss_reasons": dict(reasons), "absent_non_par_hits": len(names),
            "categories": dict(out), "dropped_by_lift_reasons": dict(detail)}


def x_absent_split(new: LDStore) -> dict[str, Any]:
    """Every distinct X variant of the 5e-8 tiers (OGS-00011): PAR or not, held or absent."""
    _, tiers, _ = tiers_of("OGS-00011")
    ident = tiers.identity
    on_x = ident.chromosome == "X"
    pos, names = ident.position[on_x], ident.sorted_alid[on_x]
    par = np.zeros(len(pos), dtype=bool)
    for a, b in PARS:
        par |= (pos >= a) & (pos <= b)
    held = new.has(list(names))
    gone = pos[~held & ~par]
    classified = absent_reasons([str(n) for n in names[~held & ~par]], gone)
    return {"classification_of_absent_non_par": classified,
            "x_variants": int(on_x.sum()), "in_par": int(par.sum()),
            "absent": int((~held).sum()), "absent_in_par": int((~held & par).sum()),
            "absent_non_par": int((~held & ~par).sum()),
            "absent_non_par_position_not_held": int(sum(new.count_in("X", int(q), int(q)) == 0
                                                        for q in gone)),
            "absent_non_par_5mb_bins_top3": sorted(
                ((int(b) * 5, int(c)) for b, c in zip(*np.unique(gone // 5_000_000,
                                                                  return_counts=True),
                                                      strict=True)),
                key=lambda t: -t[1])[:3]}


def neighbour_r(store: LDStore, chrom: str, lo: int, hi: int, n: int,
                rng: np.random.Generator) -> dict[str, Any]:
    """|r| of the adjacent common-variant pairs within 1 kb of n random windows."""
    r_all: list[float] = []
    tries = 0
    while len(r_all) < n and tries < n * 20:
        tries += 1
        pos = int(rng.uniform(lo, hi))
        v = store.variants_in(chrom, pos, pos + 20_000)
        ok = np.flatnonzero((v.a1_frequency > 0.1) & (v.a1_frequency < 0.9))
        if len(ok) < 2:
            continue
        pair = ok[:2]
        if v.position[pair[1]] - v.position[pair[0]] > 1000:
            continue
        m = store.matrix([str(v.alid[pair[0]]), str(v.alid[pair[1]])])
        if not np.isnan(m.r[0, 1]):
            r_all.append(abs(float(m.r[0, 1])))
    a = np.array(r_all)
    return {"pairs": len(a), "median_abs_r": float(np.median(a)) if len(a) else None,
            "share_abs_r_gt_0.9": float((a > 0.9).mean()) if len(a) else None,
            "share_abs_r_gt_0.5": float((a > 0.5).mean()) if len(a) else None,
            "max_abs_r": float(a.max()) if len(a) else None}


def par_and_ploidy(new: LDStore, rng: np.random.Generator) -> dict[str, Any]:
    prov = dict(new.provenance)
    ploidy = prov["variant_filters"]["ploidy"]
    held = [int(new.count_in("X", a, b)) for a, b in PARS]
    nonpar = [int(new.count_in("X", PARS[0][1] + 1, PARS[1][0] - 1))]
    par_proxy: dict[str, Any] = {}
    for k, (a, b) in enumerate(PARS):
        v = new.variants_in("X", a, b)
        ok = np.flatnonzero((v.a1_frequency > 0.05) & (v.a1_frequency < 0.95))
        pick = [str(v.alid[i]) for i in ok[:: max(len(ok) // 50, 1)][:50]]
        p = new.proxies(pick, kb=3000) if pick else None
        par_proxy[f"par{k + 1}"] = {"queried": len(pick), "absent": len(p.absent) if p else None,
                                     "proxy_rows": len(p) if p else None}
    return {"ploidy_record": {k: ploidy[k] for k in ("chromosomes", "male_x_coding",
                                                     "x_pars_grch38")},
            "variants_in_par1_par2": held, "variants_nonpar_x": nonpar,
            "par_proxies": par_proxy,
            "neighbours_x_nonpar": neighbour_r(new, "X", 3_000_000, 154_000_000, 300, rng),
            "neighbours_x_par1": neighbour_r(new, "X", *PARS[0], 100, rng),
            "neighbours_autosomal_chr6": neighbour_r(new, "6", 1_000_000, 150_000_000, 300, rng),
            "neighbours_autosomal_chr11": neighbour_r(new, "11", 1_000_000, 130_000_000, 300,
                                                      rng)}


def cost(new: LDStore, rng: np.random.Generator) -> dict[str, Any]:
    def region(chrom: str, lo: int, hi: int, k: int) -> list[list[str]]:
        sets: list[list[str]] = []
        while len(sets) < k:
            pos = int(rng.uniform(lo, hi))
            s = common_in(new, chrom, pos, pos + 2_000_000, 20, rng)
            if s:
                sets.append(s)
        return sets

    targets = {"X": region("X", 3_000_000, 150_000_000, 40),
               "autosomes": [s for c in ("2", "5", "8", "12", "17") for s in
                             region(c, 2_000_000, int(CHROM_LEN[c] - 1e7), 8)]}
    out: dict[str, Any] = {}
    for label, sets in targets.items():
        for op in ("matrix", "proxies", "clump"):
            def run(s: list[str], op: str = op) -> None:
                if op == "matrix":
                    new.matrix(s)
                elif op == "proxies":
                    new.proxies(s, kb=3000)
                else:
                    new.clump(s, np.arange(len(s), dtype=float), r2=new.t_far, kb=CLUMP_KB)
            for s in sets:  # first pass: cold chunks
                run(s)
            times = []
            for s in sets:  # second pass: warm
                t = time.perf_counter()
                run(s)
                times.append(time.perf_counter() - t)
            out[f"{label}_{op}_ms_per_query_warm_median"] = round(1000 * float(np.median(times)), 2)
            out[f"{label}_{op}_ms_per_query_warm_p90"] = round(
                1000 * float(np.percentile(times, 90)), 2)
        out[f"{label}_sets"] = len(sets)
    out["variants_per_query"] = 20
    return out


def _refusal(store: LDStore) -> str:
    try:
        store.clump([], np.empty(0), r2=store.t_far, kb=10_000)
    except Exception as exc:  # the Refusal text is the record
        return f"{type(exc).__name__}: {exc}"
    return "accepted"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=519)
    args = parser.parse_args()
    header = _artifact.artifact_header(Path(__file__).name, sys.argv[1:])
    rng = np.random.default_rng(args.seed)
    result: dict[str, Any] = {"header": header, "seed": args.seed, "new": NEW, "source": SOURCE}
    with _artifact.LoadSampler(period_s=60) as load, open_ld(NEW) as new, open_ld(SOURCE) as old:
        result["refusal_at_engine_kb"] = {
            label: _refusal(store) for label, store in (("new", new), ("source", old))}
        result["clump_kb_used"] = CLUMP_KB
        result["clump_kb_note"] = (
            f"kb {CLUMP_KB} is a measurement window, not `opengwasdb clump`'s fixed 10,000, "
            "which both Stores refuse (window_over_far; ADR 0106 section 2)")
        result["new_n_variants_x"] = int(new.count_in("X", 1, 200_000_000))
        result["autosomal_pairs"] = autosomal_pairs(new, old, rng)
        result["autosomal_proxies"] = autosomal_proxies(new, old, rng)
        result["x_clumping"] = x_clumping(new, rng)
        result["x_absent_split_ogs00011"] = x_absent_split(new)
        result["par_and_ploidy"] = par_and_ploidy(new, rng)
        result["cost"] = cost(new, rng)
    result["load_samples"] = load.samples
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({k: result[k] for k in ("autosomal_pairs", "autosomal_proxies")},
                     default=str)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
