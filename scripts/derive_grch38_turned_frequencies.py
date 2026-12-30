#!/usr/bin/env python3
"""Write `opengwasdb/variants/grch38-turned-frequencies.tsv` from LD Stores (ADR 0127).

    pixi run -e dev python scripts/derive_grch38_turned_frequencies.py \\
        /data/opengwasdb/ld-stores/OGL-0000[1-5]/*.store

The LD Stores are HGDP and 1000 Genomes', one an ancestry group, each holding its variants'
frequencies in samples called on GRCh38. The table's header names them; its sha256, which
this prints, is recorded in the package (`TABLE_SHA256`), whose loader refuses any other.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zarr

from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.variants.strand_turns import CHROMOSOMES, SPAN
from opengwasdb.variants.turned_frequencies import (
    HEADER,
    ORDINARY_KEPT,
    TABLE,
    TELLS_BEYOND,
    Group,
    select,
)


def _group(store: Path) -> Group:
    """An LD Store's single-base variants: place, ``ref + alt``, the alternate's frequency."""
    variants = zarr.open_group(store, mode="r")["variants"]
    cpra = [str(name).split(":") for name in variants["cpra"][:]]
    number = {contig: i for i, contig in enumerate(CHROMOSOMES)}
    places = np.array([number[c] * SPAN + int(p) for c, p, _, _ in cpra], dtype=np.int64)
    return places, [ref + alt for _, _, ref, alt in cpra], variants["alt_frequency"][:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stores", type=Path, nargs="+", help="one LD Store an ancestry group")
    parser.add_argument("--out", type=Path, default=TABLE)
    args = parser.parse_args()
    with ProcessPoolExecutor(len(args.stores)) as pool:
        rows = select(list(pool.map(_group, args.stores)))
    lines = [
        "# SNVs where GRCh38 runs against GRCh37, with one allele the rarer in every ancestry",
        f"# group: its frequency below {0.5 - TELLS_BEYOND} in each. Every A/T and C/G one, and",
        f"# one in {ORDINARY_KEPT} of the others. Derived from",
        f"# {', '.join(store.name for store in args.stores)}",
        "# (HGDP and 1000 Genomes, called on GRCh38) by",
        "# scripts/derive_grch38_turned_frequencies.py; lowest and highest are the alternate's.",
        "\t".join(HEADER),
    ]
    for place, alleles, lowest, highest in rows:
        contig, position = CHROMOSOMES[place // SPAN], place % SPAN
        cells = [contig, str(position), *alleles, f"{lowest:.4f}", f"{highest:.4f}"]
        lines.append("\t".join(cells))
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{args.out}: {len(rows)} SNVs, sha256 {compute_file_sha256(args.out)}")
    print("record the sha256 as TABLE_SHA256 in opengwasdb/variants/turned_frequencies.py")


if __name__ == "__main__":
    main()
