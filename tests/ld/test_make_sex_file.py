"""`scripts/ld/make_sex_file.py` (#519, ADR 0109): plink2's `--update-sex` file of every
HGDP+1kGP sample, from gnomAD v3.1.2's imputed sex karyotype, on literal metadata rows."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from ld_script_modules import SCRIPTS, load_script

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
make_sex_file = load_script("make_sex_file")

HEADER = ["s", "bam_metrics", "gnomad_sex_imputation", "relatedness_inference"]


def metadata(tmp_path: Path, karyotypes: dict[str, str | None]) -> Path:
    out = tmp_path / "meta.tsv.bgz"
    rows = ["\t".join(HEADER)]
    for iid, karyotype in karyotypes.items():
        imputed = "" if karyotype is None else json.dumps({"sex_karyotype": karyotype})
        rows.append("\t".join([iid, "{}", imputed, "{}"]))
    with gzip.open(out, "wt") as handle:
        handle.write("\n".join(rows) + "\n")
    return out


def test_xy_is_male_xx_female_and_any_other_karyotype_unknown(tmp_path: Path) -> None:
    meta = metadata(
        tmp_path,
        {"M1": "XY", "F1": "XX", "A1": "ambiguous", "K1": "XXY", "T1": "X", "N1": None},
    )
    out = tmp_path / "sex.tsv"
    make_sex_file.main(["--meta", str(meta), "--out", str(out)])
    # plink2's codes: 1 male, 2 female, 0 unknown; a build refuses an unknown sex on X or Y.
    assert out.read_text() == "#IID\tSEX\nM1\t1\nF1\t2\nA1\t0\nK1\t0\nT1\t0\nN1\t0\n"
