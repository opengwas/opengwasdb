#!/usr/bin/env python3
"""Export chrM of gnomAD v3.1.2's HGDP+1kGP sparse MatrixTable as a dense VCF (#519, ADR 0109).

MT comes from the sparse MatrixTable (owner ruling, 28 November 2026): the dense one's chrM
partition holds no chrM rows. The sparse table holds chrM in local-allele gVCF form (`LGT`,
`LA`, `LAD`, reference blocks through `END`). This script does the format conversion only:

1. the one partition holding chrM, mirrored into `reference/` with its provenance;
2. `sparse_split_multi`, then `densify`, so every sample has an entry at every site, a
   reference block's entry carrying the block's `DP`;
3. biallelic records only;
4. `GT`, `AD` and `DP` exported, nothing else.

The hard calls (ADR 0109 decision 12) are made from that VCF by `convert_y_mt.py mt-calls`,
under test in the pixi environment. Hail is not in that environment, so this runs under a Hail
install (the one #88 set up), with at most 8 local cores:

    /data/opengwasdb/work/ogld/scratch/88/env/hail/bin/python scripts/ld/export_mt_dense_vcf.py \\
        <sparse chrM partition .mt> <out.vcf.bgz> <tmp dir>
"""

from __future__ import annotations

import sys

import hail as hl


def main(source: str, out: str, tmp: str) -> None:
    hl.init(
        master="local[8]",
        tmp_dir=tmp,
        log=f"{tmp}/hail.log",
        quiet=True,
        default_reference="GRCh38",
    )
    mt = hl.read_matrix_table(source)
    # The mirror holds the last partition's files only, the one with chrM rows.
    mt = mt._filter_partitions([mt.n_partitions() - 1])
    mt = mt.filter_rows(mt.locus.contig == "chrM")
    mt = hl.experimental.sparse_split_multi(mt, filter_changed_loci=True)
    mt = hl.experimental.densify(mt)
    mt = mt.filter_rows(hl.len(mt.alleles) == 2)
    mt = mt.select_rows().select_entries("GT", "AD", "DP")
    mt = mt.select_globals()
    hl.export_vcf(mt, out, tabix=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
