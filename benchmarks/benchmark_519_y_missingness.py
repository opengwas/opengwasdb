#!/usr/bin/env python3
"""How many chrY variants stay complete if males with high Y missingness are excluded (#519).

    pixi run -e dev python benchmarks/benchmark_519_y_missingness.py \
        --output docs/benchmark-output/opengwasdb_519_y_missingness.json

Stage 3 of #519 measured plink2 `--geno 0` keeping 183 of 5,708 PASS MAC >= 10 chrY variants in
EUR unrelated males: one male with a missing call at a site drops it. This asks whether dropping
the few males who miss most (option (c)) buys the variants back, and whether the missing calls
sit in samples or in sites. It follows the conversion's rule (`opengwasdb/ld/build/haploid.py`)
independently, with bcftools and numpy rather than plink2: PASS, biallelic records, unrelated
males (keep file with gnomAD's sex karyotype XY, read by `scripts/ld/make_sex_file.karyotypes`,
which writes the conversion's sex file), a haploid male's call kept, a
heterozygous or `.` call missing (`--set-invalid-haploid-missing`), complete variants only
(`--geno 0`), MAC is plink2's minor allele count, haploid, over the males kept.

bcftools reads the source once for every ancestry's males; numpy does the rest. It reproduces
stage 3's 183 of 5,708 first and exits non-zero, writing no JSON, if EUR does not give those.
Uses 4 bcftools threads. Also splits the missing calls by cause and per 1 Mb bin, and measures the
site-then-male exclusion grid (#519 fix round 1).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shlex
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks._artifact import artifact_header
from benchmarks._karyotypes import sex_codes
from opengwasdb.ld.build.alleles import FEMALE, MALE
from opengwasdb.ld.build.record import sha256

REFERENCE = Path("/data/opengwasdb/reference/hgdp1kgp-hg38/source")
VCF = REFERENCE / "gnomad.genomes.v3.1.2.hgdp_tgp.chrY.vcf.bgz"
META = REFERENCE / "gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz"
KEEP = Path("/data/opengwasdb/work/ogld/keep")
SCRATCH = Path("/data/opengwasdb/work/orchestrate/opengwasdb-526/scratch/519-ymiss")
ANCESTRIES = ("AFR", "AMR", "EAS", "EUR", "SAS")
MAC_MIN = 10
THRESHOLDS = (None, 0.20, 0.10, 0.05, 0.02, 0.01, 0.0)
ABOVE = (0.01, 0.02, 0.05, 0.10, 0.20)
STAGE3 = {"EUR": {"males": 333, "pass": 174509, "mac10": 5708, "complete": 183}}
#: A call is REF or ALT, or one of three missing causes, all negative (`calls < 0` is "missing").
REF, ALT, DOT, HET, OTHER = 0, 1, -1, -2, -3
REF_TOKENS = ("0", "0/0", "0|0")
ALT_TOKENS = ("1", "1/1", "1|1")
DOT_TOKENS = (".", "./.", ".|.")
HET_TOKENS = ("0/1", "1/0", "0|1", "1|0")
CAUSES = {"dot": DOT, "heterozygous": HET, "other": OTHER}
BIN = 1_000_000
#: The X-transposed region on GRCh38, about chrY:2.9-6.6 Mb (the owner's brief).
XTR = (2_900_000, 6_600_000)
SITE_CUTS = (0.01, 0.02, 0.05, 0.10)
MALE_CUTS = (0.02, 0.05, 0.10)
CACHE = "chrY.pass.calls.v3.npz"
#: Bump with any change to `decode` or the sites `extract` keeps; the cache refuses another.
DECODE_RULES = "1: REF/ALT/DOT/HET/OTHER tokens; PASS, -m2 -M2; keep sites with >= MAC_MIN ALT"
GRID_RULE = (
    "Percentages are over the PASS biallelic sites with MAC >= 10 (plink2 minor allele count) "
    "across all of the ancestry's unrelated males. Order: (1) drop sites whose bad calls exceed "
    "s of those males; (2) drop males whose bad calls exceed m of the REMAINING sites; (3) "
    "--geno 0 (no missing call of any cause) and MAC >= 10 over the males kept. 'bad' is any "
    "missing call (grid_any_missing) or a heterozygous call only (grid_heterozygous_only)."
)


def read_ids(path: Path) -> list[str]:
    return [x for x in path.read_text().split("\n")[1:] if x]


def males() -> dict[str, list[str]]:
    """Each ancestry's unrelated males: its keep file's samples whose karyotype is XY (SEX 1,
    by `make_sex_file.karyotypes`); a kept sample of any other karyotype than XX or XY stops it."""
    sex = sex_codes(META)
    found: dict[str, list[str]] = {}
    for ancestry in ANCESTRIES:
        kept = read_ids(KEEP / f"{ancestry}.keep")
        unknown = [i for i in kept if sex.get(i) not in (MALE, FEMALE)]
        if unknown:
            raise SystemExit(
                f"{ancestry}: {len(unknown)} kept sample(s) of unknown sex: {unknown[:3]}"
            )
        found[ancestry] = [i for i in kept if sex[i] == MALE]
    return found


def header_order(wanted: set[str]) -> list[str]:
    """The wanted samples in the VCF's column order, which is the order `bcftools query` prints."""
    out = subprocess.run(
        ["bcftools", "query", "-l", str(VCF)], capture_output=True, text=True, check=True
    )
    order = [s for s in out.stdout.split("\n") if s in wanted]
    absent = sorted(wanted - set(order))
    if absent:
        raise SystemExit(f"{len(absent)} kept male(s) absent from the VCF: {absent[:3]}")
    return order


def decode(tokens: np.ndarray) -> np.ndarray:
    """GT strings to REF / ALT / DOT / HET / OTHER. HET is missing too, as plink2 sets it under
    `--set-invalid-haploid-missing`; OTHER is anything not listed (a half-missing `./1`)."""
    calls = np.full(tokens.shape, OTHER, dtype=np.int8)
    calls[np.isin(tokens, REF_TOKENS)] = REF
    calls[np.isin(tokens, ALT_TOKENS)] = ALT
    calls[np.isin(tokens, DOT_TOKENS)] = DOT
    calls[np.isin(tokens, HET_TOKENS)] = HET
    return calls


def stream(samples_file: Path, threads: int) -> Iterator[tuple[int, np.ndarray]]:
    view = [
        "bcftools",
        "view",
        "--threads",
        str(threads),
        "-S",
        str(samples_file),
        "-f",
        "PASS",
        "-m2",
        "-M2",
        "-Ou",
        str(VCF),
    ]
    command = "set -o pipefail; " + shlex.join(view) + " | bcftools query -f '%POS\\t[%GT\\t]\\n' -"
    with subprocess.Popen(
        ["bash", "-c", command], stdout=subprocess.PIPE, text=True, bufsize=1 << 20
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            first, _, rest = line.rstrip("\t\n").partition("\t")
            yield int(first), np.array(rest.split("\t"))
        if proc.wait() != 0:
            raise SystemExit("bcftools failed")


def vcf_sha256() -> str:
    return str(json.loads(Path(f"{VCF}.provenance.json").read_text())["sha256"])


def load_cache(cache: Path, order: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
    """The cached extraction, refused unless it was made from this VCF, these males in this
    order and these decode rules."""
    found = np.load(cache)
    for key, want in (
        ("vcf_sha256", vcf_sha256()),
        ("decode_rules", DECODE_RULES),
        ("order", order),
    ):
        if list(np.atleast_1d(found[key]).astype(str)) != list(np.atleast_1d(want)):
            raise SystemExit(f"{cache}: stale ({key} differs); delete it to re-extract")
    return found["calls"], found["pos"], int(found["pass_sites"])


def extract(order: list[str], threads: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Calls (sites x samples) and positions at PASS biallelic sites with >= MAC_MIN ALT calls
    overall, the PASS record count, and whether the cache was used. A site below that cannot
    reach a minor count of MAC_MIN in any subset."""
    cache = SCRATCH / CACHE
    if cache.exists():
        return (*load_cache(cache, order), True)
    rows, positions, total = [], [], 0
    for pos, tokens in stream(SCRATCH / "males.ids", threads):
        total += 1
        if len(tokens) != len(order):
            raise SystemExit(f"{len(tokens)} columns, expected {len(order)}")
        calls = decode(tokens)
        if int((calls == ALT).sum()) >= MAC_MIN:
            rows.append(calls)
            positions.append(pos)
    matrix = np.array(rows, dtype=np.int8)
    pos_array = np.array(positions, dtype=np.int64)
    np.savez(
        cache,
        calls=matrix,
        pos=pos_array,
        pass_sites=total,
        order=np.array(order),
        vcf_sha256=vcf_sha256(),
        decode_rules=DECODE_RULES,
    )
    return matrix, pos_array, total, False


def minor_allele_count(calls: np.ndarray) -> np.ndarray:
    """plink2's MAC per site: the smaller of the REF and ALT haploid counts among the called.
    Stage 3's 5,708 is this one; counting ALT alone gives 5,715 (7 sites with REF < 10)."""
    return np.minimum((calls == ALT).sum(axis=1), (calls == REF).sum(axis=1))


def complete_sites(calls: np.ndarray) -> int:
    """Sites with no missing call and MAC >= MAC_MIN among these samples (`--geno 0`, haploid)."""
    if calls.shape[1] == 0:
        return 0
    full = (calls >= 0).all(axis=1)
    return int((full & (minor_allele_count(calls) >= MAC_MIN)).sum())


def quantiles(values: np.ndarray) -> dict[str, float]:
    keys = {"min": 0, "q25": 25, "median": 50, "q75": 75, "q90": 90, "q95": 95, "max": 100}
    return {k: round(float(np.percentile(values, q)), 6) for k, q in keys.items()}


def metadata(ids: set[str]) -> dict[str, dict[str, Any]]:
    csv.field_size_limit(1 << 30)
    found: dict[str, dict[str, Any]] = {}
    with gzip.open(META, "rt") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["s"] in ids:
                project = json.loads(row["hgdp_tgp_meta"])["project"]
                depth = json.loads(row["gnomad_sex_imputation"])["chrY_mean_dp"]
                coverage = json.loads(row["bam_metrics"])["mean_coverage"]
                found[row["s"]] = {
                    "project": project,
                    "chrY_mean_dp": depth,
                    "mean_coverage": coverage,
                }
    if set(found) != ids:
        raise SystemExit(f"{len(ids - set(found))} males without metadata")
    return found


def concentration(
    calls: np.ndarray, miss: np.ndarray, samples: list[str], meta: dict[str, Any]
) -> dict[str, Any]:
    """Where the missing calls fall: by male (and cohort, depth) and by site."""
    missing = calls < 0
    per_site = missing.sum(axis=1) / calls.shape[1]
    total = int(missing.sum())
    order = np.argsort(-miss)
    top = max(1, len(samples) // 10)
    by_project: dict[str, dict[str, Any]] = {}
    for project in sorted({meta[s]["project"] for s in samples}):
        idx = np.array([i for i, s in enumerate(samples) if meta[s]["project"] == project])
        by_project[project] = {
            "males": len(idx),
            "mean_missingness": round(float(miss[idx].mean()), 6),
            "median_missingness": round(float(np.median(miss[idx])), 6),
            "share_of_missing_calls": round(float(missing[:, idx].sum() / total), 4)
            if total
            else 0.0,
        }
    depth = np.array([meta[s]["chrY_mean_dp"] for s in samples], dtype=float)
    cover = np.array([meta[s]["mean_coverage"] for s in samples], dtype=float)
    return {
        "sites": int(calls.shape[0]),
        "missing_calls": total,
        "share_of_missing_calls_in_worst_10pct_of_males": round(
            float(missing[:, order[:top]].sum() / total), 4
        )
        if total
        else 0.0,
        "sites_with_any_missing": int((per_site > 0).sum()),
        "site_missingness": quantiles(per_site),
        "sites_missing_in_over_half_of_males": int((per_site > 0.5).sum()),
        "by_project": by_project,
        "spearman_missingness_vs_chrY_mean_dp": spearman(miss, depth),
        "spearman_missingness_vs_mean_coverage": spearman(miss, cover),
    }


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4)


def causes(calls: np.ndarray, pos: np.ndarray) -> dict[str, Any]:
    """Every missing call by cause, and the missing calls per 1 Mb bin with the het rate inside
    and outside the X-transposed region."""
    missing = int((calls < 0).sum())
    count = {name: int((calls == code).sum()) for name, code in CAUSES.items()}
    share = {n: round(c / missing, 4) if missing else 0.0 for n, c in count.items()}
    bins = []
    for b in np.unique(pos // BIN):
        rows = calls[pos // BIN == b]
        bins.append(
            {
                "start_mb": int(b),
                "sites": int(rows.shape[0]),
                "missing_per_call": round(float((rows < 0).mean()), 4),
                **{f"{n}_per_call": round(float((rows == c).mean()), 4) for n, c in CAUSES.items()},
            }
        )
    inside = (pos >= XTR[0]) & (pos < XTR[1])
    zone = {}
    for label, mask in (("x_transposed", inside), ("elsewhere", ~inside)):
        rows = calls[mask]
        zone[label] = {
            "sites": int(rows.shape[0]),
            "heterozygous_calls": int((rows == HET).sum()),
            "heterozygous_per_call": round(float((rows == HET).mean()), 4) if rows.size else None,
            "missing_per_call": round(float((rows < 0).mean()), 4) if rows.size else None,
        }
    return {
        "missing_calls": missing,
        "calls": int(calls.size),
        "counts": count,
        "shares": share,
        "x_transposed_mb": [XTR[0] / BIN, XTR[1] / BIN],
        "by_zone": zone,
        "per_mb": bins,
    }


def grid(calls: np.ndarray, bad: Any) -> dict[str, Any]:
    """Drop sites whose `bad` calls exceed s of the males, then males whose `bad` calls exceed
    m of the remaining sites, then `--geno 0` (no missing call of any cause) and MAC >= MAC_MIN
    over the males kept."""
    rows = []
    for s in SITE_CUTS:
        sites = calls[bad(calls).mean(axis=1) <= s]
        for m in MALE_CUTS:
            males = bad(sites).mean(axis=0) <= m if sites.shape[0] else np.zeros(0, bool)
            rows.append(
                {
                    "max_site_missingness": s,
                    "max_male_missingness": m,
                    "sites_remaining": int(sites.shape[0]),
                    "males_kept": int(males.sum()),
                    "complete_variants_mac10": complete_sites(sites[:, males]),
                }
            )
    return {"rule": GRID_RULE, "rows": rows}


def analyse(
    calls: np.ndarray, pos: np.ndarray, samples: list[str], meta: dict[str, Any]
) -> dict[str, Any]:
    mac = minor_allele_count(calls)
    universe = calls[mac >= MAC_MIN]
    upos = pos[mac >= MAC_MIN]
    miss = (universe < 0).mean(axis=0)
    rows = []
    for t in THRESHOLDS:
        keep = np.ones(len(samples), bool) if t is None else miss <= t
        kept = universe[:, keep]
        kept_mac = minor_allele_count(kept)
        rows.append(
            {
                "max_male_missingness": t,
                "males_kept": int(keep.sum()),
                "males_excluded": int((~keep).sum()),
                "complete_variants_mac10": complete_sites(kept),
                "variants_with_mac10_among_kept": int((kept_mac >= MAC_MIN).sum()),
            }
        )
    return {
        "males": len(samples),
        "pass_mac10_sites": int(universe.shape[0]),
        "complete_with_all_males": complete_sites(universe),
        "male_missingness": quantiles(miss),
        "males_above": {f"{int(t * 100)}%": int((miss > t).sum()) for t in ABOVE},
        "thresholds": rows,
        "concentration": concentration(universe, miss, samples, meta),
        "causes": causes(universe, upos),
        "grid_any_missing": grid(universe, lambda c: c < 0),
        "grid_heterozygous_only": grid(universe, lambda c: c == HET),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 4:
        raise SystemExit("--threads must be 1 to 4 (the node is shared)")
    header = artifact_header("benchmarks/benchmark_519_y_missingness.py", sys.argv[1:])
    SCRATCH.mkdir(parents=True, exist_ok=True)
    by_ancestry = males()
    wanted = {s for v in by_ancestry.values() for s in v}
    if sum(map(len, by_ancestry.values())) != len(wanted):
        raise SystemExit("an unrelated male is in two keep files")
    order = header_order(wanted)
    (SCRATCH / "males.ids").write_text("".join(f"{s}\n" for s in order))
    calls, pos, pass_sites, cached = extract(order, args.threads)
    column = {s: i for i, s in enumerate(order)}
    meta = metadata(wanted)
    result: dict[str, Any] = {}
    for ancestry in ANCESTRIES:  # all five are analysed, then EUR is checked against stage 3
        samples = by_ancestry[ancestry]
        result[ancestry] = analyse(calls[:, [column[s] for s in samples]], pos, samples, meta)
    eur, expect = result["EUR"], STAGE3["EUR"]
    got = {
        "males": eur["males"],
        "pass": pass_sites,
        "mac10": eur["pass_mac10_sites"],
        "complete": eur["complete_with_all_males"],
    }
    if got != expect:
        raise SystemExit(f"stage 3 not reproduced: got {got}, expected {expect}")
    record = {
        **header,
        "cache_used": cached,
        "grid_rule": GRID_RULE,
        "inputs": {
            "chrY_vcf": {
                "path": str(VCF),
                "sha256": json.loads(Path(f"{VCF}.provenance.json").read_text())["sha256"],
            },
            "chrY_tbi": {
                "path": f"{VCF}.tbi",
                "sha256": json.loads(Path(f"{VCF}.tbi.provenance.json").read_text())["sha256"],
            },
            "sample_meta": {
                "path": str(META),
                "sha256": sha256(META),
                "provenance": "none on disk; sha256 computed",
            },
            "karyotypes": "scripts/ld/make_sex_file.karyotypes on sample_meta (XY male, XX "
            "female)",
            "keep_files": {
                a: {"path": str(KEEP / f"{a}.keep"), "sha256": sha256(KEEP / f"{a}.keep")}
                for a in ANCESTRIES
            },
        },
        "rules": (
            "PASS, biallelic; unrelated males (XY); het or '.' = missing (split by cause); "
            "MAC = plink2 minor "
            "allele count (min of haploid REF, ALT) over males kept >= 10; complete = no "
            "missing call among males kept; grid: drop sites missing in > s of males, then "
            "males missing > m of the remaining sites, then --geno 0 and MAC"
        ),
        "pass_records": pass_sites,
        "stage3_reproduction": {"expected": expect, "got": got},
        "ancestries": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
