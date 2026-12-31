#!/usr/bin/env python3
"""Write `opengwasdb/variants/grch38-strand-turns.tsv` from two sets of chains (ADR 0127).

    pixi run -e dev python scripts/derive_grch38_strand_turns.py \\
        /data/opengwasdb/reference/liftover/hg19ToHg38.over.chain.gz \\
        /data/opengwasdb/reference/liftover/GRCh37_to_GRCh38.chain.gz

The first is UCSC's, the second Ensembl's
(https://ftp.ensembl.org/pub/assembly_mapping/homo_sapiens/). The table holds one row per
stretch of GRCh38 that GRCh37 reaches on the reverse strand, and whether it reaches it on the
forward one too (`opengwasdb.variants.strand_turns.derive`). Its header names the chains and
their sha256; the table's own, which this prints, is recorded in the package
(`TABLE_SHA256`), whose loader refuses any other table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.variants.strand_turns import EITHER, HEADER, JOINED_WITHIN, TABLE, derive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ucsc", type=Path, help="UCSC hg19ToHg38.over.chain.gz")
    parser.add_argument("ensembl", type=Path, help="Ensembl GRCh37_to_GRCh38.chain.gz")
    parser.add_argument("--out", type=Path, default=TABLE)
    args = parser.parse_args()
    stretches = derive(args.ucsc, args.ensembl)
    lines = [
        "# Stretches of GRCh38 that GRCh37 reaches on the reverse strand, 1-based inclusive;",
        "# `either` where it reaches them on the forward strand too. Derived from",
        f"# UCSC {args.ucsc.name}, sha256 {compute_file_sha256(args.ucsc)},",
        f"# and Ensembl {args.ensembl.name}, sha256 {compute_file_sha256(args.ensembl)},",
        "# by scripts/derive_grch38_strand_turns.py (opengwasdb.variants.strand_turns.derive):",
        f"# blocks within {JOINED_WITHIN} bases with nothing between them are one stretch.",
        "\t".join(HEADER),
        *("\t".join(map(str, stretch)) for stretch in stretches),
    ]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for either in (False, True):
        held = [end - start + 1 for _, start, end, s in stretches if (s == EITHER) is either]
        print(f"{args.out}: {len(held)} {'either' if either else 'turned'}, {sum(held)} bases")
    print(f"sha256 {compute_file_sha256(args.out)}: record it as TABLE_SHA256 in")
    print("opengwasdb/variants/strand_turns.py")


if __name__ == "__main__":
    main()
