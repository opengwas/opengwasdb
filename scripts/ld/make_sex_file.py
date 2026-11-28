#!/usr/bin/env python3
"""Write plink2's `--update-sex` file for every HGDP+1kGP sample (#519, ADR 0109).

A build of X outside the PARs, or of Y, needs every kept sample's sex (build-inputs §2), and the
phased v2 BCFs carry none. gnomAD v3.1.2's sample metadata does: `gnomad_sex_imputation`'s
`sex_karyotype`. `XY` is male (1) and `XX` female (2); any other karyotype (`X`, `XXY`, `XYY`,
`ambiguous`) or none is unknown (0), which a build refuses for a kept sample rather than guess.
No unrelated keep file holds one (checked 28 November 2026: every kept sample is XX or XY).

    pixi run -e dev python scripts/ld/make_sex_file.py [--meta M] [--out F]

Writes `#IID SEX`, one row per sample in the metadata's order (default
`$OPENGWASDB_LD_KEEP/sex.tsv`).
`scripts/ld/build_hgdp1kgp.py` passes it to plink2 when it converts X.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

from test_panel.roots import META_NAME, root

from opengwasdb.ld.build.alleles import FEMALE, MALE, UNKNOWN

#: gnomAD's karyotype to plink's SEX code; the codes are `alleles`', their one owner.
CODES = {"XY": MALE, "XX": FEMALE}
SEX_NAME = "sex.tsv"


def karyotypes(meta: Path) -> list[tuple[str, str]]:
    """(IID, SEX code) for every sample of gnomAD's metadata, in its order."""
    csv.field_size_limit(1 << 30)
    with gzip.open(meta, "rt") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        found = []
        for row in rows:
            imputed = json.loads(row["gnomad_sex_imputation"] or "{}")
            found.append((row["s"], CODES.get(imputed.get("sex_karyotype"), UNKNOWN)))
    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--meta", type=Path, help=f"default: $OPENGWASDB_LD_REFERENCE/{META_NAME}")
    parser.add_argument("--out", type=Path, help=f"default: $OPENGWASDB_LD_KEEP/{SEX_NAME}")
    args = parser.parse_args(argv)
    meta = args.meta or root("OPENGWASDB_LD_REFERENCE") / META_NAME
    out = args.out or root("OPENGWASDB_LD_KEEP") / SEX_NAME
    lines = ["#IID\tSEX", *(f"{iid}\t{code}" for iid, code in karyotypes(meta))]
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
