"""The LD build's input scripts at their seams, with no PCA run and no plink2 (review round 2 of
ogld#5, standards a6; #519).

- `scripts/ld/make_pcs.py`: the fields of the PC Check record it writes, over every chromosome.
- `scripts/ld/make_keeps.py`: each HGDP+1kGP panel's keep file is its unrelated samples.
- `scripts/ld/realdata/clump_rule.py`: the rule that explains a disagreement with plink2 refuses a
  pair it cannot judge rather than read it as no correlation.
- `scripts/ld/make_sex_file.py`: plink2's `--update-sex` file from gnomAD's imputed karyotype.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ld_script_modules import SCRIPTS, load_script

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
make_pcs = load_script("make_pcs")

N = 100


def settings(tmp_path: Path) -> object:
    return make_pcs.Settings(
        tmp_path / "work", tmp_path / "out", tmp_path, tmp_path, 2_000_000, Path("plink2"), 1, 1, 1
    )


def genotypes(seed: int, rows: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """`rows` variants every 25 kb, the first quarter rare (MAF < 0.05), for N samples."""
    rng = np.random.default_rng(seed)
    freq = np.where(np.arange(rows) < rows // 4, 0.01, rng.uniform(0.1, 0.5, rows))
    return np.arange(1, rows + 1) * 25_000, rng.binomial(2, freq[:, None], (rows, N)).astype(
        np.int8
    )


def test_the_scan_record_holds_every_field_over_every_chromosome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = settings(tmp_path)
    s.out.mkdir()
    rng = np.random.default_rng(2)
    iids = [f"s{i}" for i in range(N)]
    lines = ["#IID\t" + "\t".join(f"PC{k}" for k in range(1, 21))]
    lines += [iid + "\t" + "\t".join(f"{x:.6f}" for x in rng.standard_normal(20)) for iid in iids]
    (s.out / "EUR.eigenvec").write_text("\n".join(lines) + "\n")

    def scan(s: object, panel: str, chrom: int, pgen: Path, keep: Path) -> tuple[list[str], object]:
        pos, g = genotypes(chrom, rows=120)
        return iids, make_pcs.pc_check.windows(np.full(len(pos), str(chrom)), pos, g)

    monkeypatch.setattr(make_pcs, "_scan_chromosome", scan)
    (s.work / "EUR").mkdir(parents=True)
    record = make_pcs._scan_panel(s, "EUR", {c: Path(f"chr{c}") for c in range(1, 23)})
    assert list(record) == [
        "window_bp", "step_bp", "min_share", "max_ratio", "windows", "scan", "dropped", "null",
        "kept", "covariates", "k_target", "k_min", "k",
    ]  # fmt: skip
    # 3 Mb a chromosome, common from 0.775 Mb: windows start there and 2 Mb on, so two each.
    assert record["windows"] == 44, "the windows of all 22 chromosomes, merged"
    assert [e["pc"] for e in record["scan"]] == [f"PC{k}" for k in range(1, 21)]
    fields = {"pc", "window", "window_share", "rest_share", "ratio", "local"}
    assert all(fields | {"window_null_q99", "rest_null_q99"} == set(e) for e in record["scan"])
    assert (record["k_target"], record["k_min"]) == (10, 5)


# ------------------------------------------------------------------

# `scripts/ld/make_keeps.py`: each HGDP+1kGP panel's keep file is its unrelated samples (owner,
# 10 November 2026; ADR 0088, decision 11), on literal rows of gnomAD v3.1.2's sample metadata.


make_keeps = load_script("make_keeps")

#: gnomAD's metadata as the script reads it: `s`, then columns, `relatedness_inference` a JSON
#: object whose `related` is the maximal-independent-set flag.
HEADER = ["s", "project_meta", "relatedness_inference", "sample_filters"]


def metadata(tmp_path: Path, related: dict[str, bool]) -> Path:
    out = tmp_path / "meta.tsv.bgz"
    rows = ["\t".join(HEADER)]
    for iid, flag in related.items():
        inference = {"related_samples": [], "related": flag}
        rows.append("\t".join([iid, "{}", json.dumps(inference), "{}"]))
    with gzip.open(out, "wt") as handle:
        handle.write("\n".join(rows) + "\n")
    return out


def pc_file(directory: Path, panel: str, iids: list[str]) -> None:
    lines = ["#IID\tPC1\tPC2", *(f"{iid}\t0.1\t-0.2" for iid in iids)]
    (directory / f"{panel}.eigenvec").write_text("\n".join(lines) + "\n")


def test_a_keep_file_is_the_panel_s_unrelated_samples_in_its_pc_file_s_order(
    tmp_path: Path,
) -> None:
    meta = metadata(tmp_path, {"NA2": False, "NA1": True, "HG3": False, "XX9": False})
    (tmp_path / "pcs").mkdir()
    pc_file(tmp_path / "pcs", "EUR", ["NA2", "NA1", "HG3"])
    argv = ["--pcs", str(tmp_path / "pcs"), "--meta", str(meta), "--out", str(tmp_path / "keep")]
    make_keeps.main([*argv, "--panel", "EUR"])
    keep = tmp_path / "keep" / "EUR.keep"
    # NA1 is related, and XX9, in the metadata, is no EUR sample.
    assert keep.read_text() == "#IID\nNA2\nHG3\n"
    first = keep.read_bytes()
    make_keeps.main([*argv, "--panel", "EUR"])
    assert keep.read_bytes() == first, "the same inputs write the same bytes"


# ------------------------------------------------------------------

# `scripts/ld/realdata/clump_rule.py`: the rule that explains a disagreement with plink2 (ogld#6).
#
# The realdata tier and the acceptance run call it on real stores; these tests give it small
# matrices whose answer is known, and the ones that must fail are watched failing: a pair outside
# the encoding's band is refused, not explained.


rule = load_script("realdata/clump_rule")

E511 = 1 / (2 * 511)


def three_variants(stored_r: float, true_r2: float) -> dict[str, object]:
    """Variants 0, 1, 2 in order of strength; only the pair (0, 1) is judged differently."""
    r_hat = np.array([[1, stored_r, 0.0], [stored_r, 1, 0.9], [0.0, 0.9, 1]])
    truth = np.array([[1, true_r2, 0.0], [true_r2, 1, 0.81], [0.0, 0.81, 1]])
    return {
        "order": [0, 1, 2],
        "position": np.array([100, 200, 300]),
        "r_hat": r_hat,
        "true_r2": truth,
        "window_bp": 1000,
        "max_error": E511,
    }


def test_an_unstored_pair_inside_the_window_is_refused_not_read_as_no_correlation() -> None:
    data = three_variants(0.1000092, 0.0099992)
    data["r_hat"] = np.array([[1, np.nan, 0.0], [np.nan, 1, 0.9], [0.0, 0.9, 1]])
    with pytest.raises(rule.OutsideBand, match="not stored"):
        rule.explain(r2=0.01, **data)


# ------------------------------------------------------------------

# `scripts/ld/make_sex_file.py` (#519, ADR 0109): plink2's `--update-sex` file of every
# HGDP+1kGP sample, from gnomAD v3.1.2's imputed sex karyotype, on literal metadata rows.


make_sex_file = load_script("make_sex_file")

SEX_HEADER = ["s", "bam_metrics", "gnomad_sex_imputation", "relatedness_inference"]


def sex_metadata(tmp_path: Path, karyotypes: dict[str, str | None]) -> Path:
    out = tmp_path / "meta.tsv.bgz"
    rows = ["\t".join(SEX_HEADER)]
    for iid, karyotype in karyotypes.items():
        imputed = "" if karyotype is None else json.dumps({"sex_karyotype": karyotype})
        rows.append("\t".join([iid, "{}", imputed, "{}"]))
    with gzip.open(out, "wt") as handle:
        handle.write("\n".join(rows) + "\n")
    return out


def test_xy_is_male_xx_female_and_any_other_karyotype_unknown(tmp_path: Path) -> None:
    meta = sex_metadata(
        tmp_path,
        {"M1": "XY", "F1": "XX", "A1": "ambiguous", "K1": "XXY", "T1": "X", "N1": None},
    )
    out = tmp_path / "sex.tsv"
    make_sex_file.main(["--meta", str(meta), "--out", str(out)])
    # plink2's codes: 1 male, 2 female, 0 unknown; a build refuses an unknown sex on X or Y.
    assert out.read_text() == "#IID\tSEX\nM1\t1\nF1\t2\nA1\t0\nK1\t0\nT1\t0\nN1\t0\n"
