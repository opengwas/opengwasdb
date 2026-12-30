#!/usr/bin/env python3
"""Write `opengwasdb/variants/grch38-strand-turns.tsv` from UCSC's chain (ADR 0127).

    pixi run -e dev python scripts/derive_grch38_strand_turns.py \\
        /data/opengwasdb/reference/liftover/hg19ToHg38.over.chain.gz

The table holds one row per stretch of GRCh38 that GRCh37 reaches on the reverse strand
(`opengwasdb.variants.strand_turns.derive`). Its header names the chain and the chain's
sha256; the table's own, which this prints, is recorded in the package (`TABLE_SHA256`),
whose loader refuses any other table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.variants.strand_turns import JOINED_WITHIN, TABLE, derive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("chain", type=Path, help="UCSC hg19ToHg38.over.chain.gz")
    parser.add_argument("--out", type=Path, default=TABLE)
    args = parser.parse_args()
    stretches = derive(args.chain)
    lines = [
        "# Stretches of GRCh38 that GRCh37 reaches on the reverse strand, 1-based inclusive.",
        f"# Derived from UCSC {args.chain.name}, sha256 {compute_file_sha256(args.chain)},",
        "# by scripts/derive_grch38_strand_turns.py (opengwasdb.variants.strand_turns.derive):",
        f"# blocks within {JOINED_WITHIN} bases of each other are one stretch.",
        "contig\tstart\tend",
        *(f"{contig}\t{start}\t{end}" for contig, start, end in stretches),
    ]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bases = sum(end - start + 1 for _, start, end in stretches)
    digest = compute_file_sha256(args.out)
    print(f"{args.out}: {len(stretches)} stretches, {bases} bases, sha256 {digest}")
    print("record the sha256 as TABLE_SHA256 in opengwasdb/variants/strand_turns.py")


if __name__ == "__main__":
    main()
