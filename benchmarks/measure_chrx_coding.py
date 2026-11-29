#!/usr/bin/env python3
"""How the coding of males' non-PAR chrX genotypes changes r (#519).

The owner's decision on #519: before any LD reference covers chrX, measure r on
the same pairs three ways and rule on the coding. The three ways are

* ``male02``: everyone, a male's hemizygous allele counted as 0 or 2 (as if
  homozygous diploid);
* ``male01``: everyone, a male's allele counted as 0 or 1;
* ``female``: females only, 0/1/2.

Two more codings put sex in as a covariate, as the LD Store's PC Adjustment
could: ``male01_sex`` and ``male02_sex`` centre each sex on its own mean before
r. A fifth set, ``subset02``, is a control: a random mixed-sex subset as large as
the female set, coded ``male02``. Its difference from ``male02`` is what sampling
alone does to r at the female sample size, so a ``female`` difference no larger
than it is noise, not coding.

r is plain Pearson r of allele counts over the samples in each set (no PCs),
with a missing call mean-imputed within that set, as the completion panel's
constructor does. Variants are kept when they are biallelic, reach the minor
allele count floor counted over X chromosomes (a male once), and are not
constant in any of the four sets, so every set scores the same pairs.

A male call is read as hemizygous whatever the file's spelling: ``1`` (gnomAD's
unphased VCF) and ``1|1`` (the phased v2 BCF, which writes males as homozygous
diploid) both mean one ALT allele. A male heterozygous call or a female
haploid call is refused by name: either means the input is not what this
measurement assumes.

  SOURCE=/data/opengwasdb/reference/hgdp1kgp-hg38/source
  pixi run -e dev python benchmarks/measure_chrx_coding.py \\
      --bcf <slice>.bcf \\
      --sample-meta "$SOURCE/gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz" \\
      --keep /data/opengwasdb/work/ogld/keep/EUR.keep \\
      --label phased_v2 --out docs/benchmark-output/opengwasdb_519_chrx_coding/phased_v2.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
CODINGS = ("male01", "male01_sex", "male02_sex", "female", "subset02")
SEX_CENTRED = {"male01_sex": "male01", "male02_sex": "male02"}
R2_STRATA = (0.0, 0.01, 0.1, 0.5, 0.8)
QUANTILES = (0.5, 0.9, 0.99, 0.999, 1.0)


class UnexpectedCall(ValueError):
    """A genotype call this measurement's hemizygous-male model does not cover."""


def read_samples(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text().splitlines())
    return [line.split()[0] for line in lines if line and not line.startswith("#")]


def read_sex(path: Path) -> dict[str, str]:
    """Sample → gnomAD's imputed sex karyotype, from the HGDP+1kGP subset's sample metadata."""
    csv.field_size_limit(1 << 30)
    with gzip.open(path, "rt") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        return {
            row["s"]: json.loads(row["gnomad_sex_imputation"] or "{}").get("sex_karyotype", "")
            for row in rows
        }


def allele_count(call: str, *, male: bool) -> float:
    """ALT alleles on X chromosomes: a male's one X counts once, a female's two each."""
    alleles = call.replace("|", "/").split("/")
    if "." in alleles:
        return float("nan")
    values = [int(a) for a in alleles]
    if male:
        if len(set(values)) != 1:
            raise UnexpectedCall(f"male heterozygous call {call!r} in non-PAR chrX")
        return float(values[0])
    if len(values) != 2:
        raise UnexpectedCall(f"female haploid call {call!r}")
    return float(sum(values))


def read_counts(bcf: Path, samples: list[str], males: BoolArray) -> tuple[list[str], FloatArray]:
    """X-allele counts, variants × samples, from a biallelic BCF."""
    query = subprocess.run(
        [
            "bcftools",
            "query",
            "-s",
            ",".join(samples),
            "-f",
            "%CHROM:%POS:%REF:%ALT[\t%GT]\n",
            str(bcf),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    ids: list[str] = []
    rows: list[list[float]] = []
    for line in query.stdout.splitlines():
        fields = line.split("\t")
        if "," in fields[0]:
            raise UnexpectedCall(f"multiallelic record {fields[0]}; pass a biallelic slice")
        ids.append(fields[0])
        rows.append([allele_count(c, male=bool(m)) for c, m in zip(fields[1:], males, strict=True)])
    return ids, np.asarray(rows, dtype=np.float64)


def centred(dosage: FloatArray) -> FloatArray:
    """Rows mean-imputed and centred (variants × samples)."""
    means = np.nanmean(dosage, axis=1, keepdims=True)
    return np.asarray(np.where(np.isnan(dosage), means, dosage) - means)


def standardised(dosage: FloatArray, groups: BoolArray | None = None) -> FloatArray:
    """Rows centred (within each group when given: sex as a covariate) and scaled to unit norm."""
    x = centred(dosage)
    if groups is not None:
        for member in (groups, ~groups):
            x[:, member] = centred(x[:, member])
    return np.asarray(x / np.sqrt((x * x).sum(axis=1, keepdims=True)))


def not_constant(dosage: FloatArray) -> BoolArray:
    means = np.nanmean(dosage, axis=1, keepdims=True)
    filled = np.where(np.isnan(dosage), means, dosage)
    return np.asarray(filled.max(axis=1) > filled.min(axis=1))


def coded_sets(counts: FloatArray, males: BoolArray, subset: BoolArray) -> dict[str, FloatArray]:
    doubled = np.where(males[None, :], 2 * counts, counts)
    return {
        "male02": doubled,
        "male01": counts,
        "female": counts[:, ~males],
        "subset02": doubled[:, subset],
    }


def minor_allele_count(counts: FloatArray, males: BoolArray) -> FloatArray:
    called = ~np.isnan(counts)
    chromosomes = (called * np.where(males, 1, 2)[None, :]).sum(axis=1)
    alt = np.nansum(counts, axis=1)
    return np.asarray(np.minimum(alt, chromosomes - alt))


def pair_r(z: FloatArray) -> FloatArray:
    upper = np.triu_indices(z.shape[0], k=1)
    return np.asarray((z @ z.T)[upper])


def summarise(diff: FloatArray) -> dict[str, float]:
    magnitude = np.abs(diff)
    out = {f"abs_q{q:g}": float(np.quantile(magnitude, q)) for q in QUANTILES}
    out["mean_signed"] = float(diff.mean())
    return out


def stratified(reference: FloatArray, others: dict[str, FloatArray]) -> list[dict[str, object]]:
    strata = []
    for floor in R2_STRATA:
        mask = reference**2 >= floor
        row: dict[str, object] = {"r2_male02_at_least": floor, "n_pairs": int(mask.sum())}
        for name, r in others.items():
            row[name] = summarise(r[mask] - reference[mask]) if mask.any() else None
        strata.append(row)
    return strata


def measure(
    bcf: Path, samples: list[str], sex: dict[str, str], mac: int, seed: int
) -> dict[str, object]:
    kept = [s for s in samples if sex.get(s) in ("XX", "XY")]
    refused = sorted(set(samples) - set(kept))
    males = np.asarray([sex[s] == "XY" for s in kept])
    rng = np.random.default_rng(seed)
    subset = np.zeros(len(kept), dtype=bool)
    subset[rng.choice(len(kept), size=int((~males).sum()), replace=False)] = True
    ids, counts = read_counts(bcf, kept, males)
    sets = coded_sets(counts, males, subset)
    keep = minor_allele_count(counts, males) >= mac
    for dosage in sets.values():
        keep &= not_constant(dosage)
    r = {name: pair_r(standardised(dosage[keep])) for name, dosage in sets.items()}
    r |= {name: pair_r(standardised(sets[base][keep], males)) for name, base in SEX_CENTRED.items()}
    return {
        "bcf": str(bcf),
        "region": f"{ids[0]} .. {ids[-1]}" if ids else None,
        "n_samples": len(kept),
        "n_males": int(males.sum()),
        "n_females": int((~males).sum()),
        "samples_without_xx_or_xy": refused,
        "n_records": len(ids),
        "mac_floor": mac,
        "n_variants": int(keep.sum()),
        "n_pairs": int(r["male02"].size),
        "missing_call_rate_retained": float(np.isnan(counts[keep]).mean()),
        "subset02_seed": seed,
        "strata": stratified(r["male02"], {name: r[name] for name in CODINGS}),
        "female_minus_male01": summarise(r["female"] - r["male01"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bcf", type=Path, required=True)
    parser.add_argument(
        "--sample-meta",
        type=Path,
        required=True,
        help="gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz",
    )
    parser.add_argument("--keep", type=Path, required=True)
    parser.add_argument("--mac", type=int, default=50)
    parser.add_argument("--seed", type=int, default=519)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {"label": args.label, "keep": str(args.keep), "sample_meta": str(args.sample_meta)}
    result |= measure(
        args.bcf, read_samples(args.keep), read_sex(args.sample_meta), args.mac, args.seed
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
