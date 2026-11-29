# chrX male coding: r three ways (#519)

`benchmarks/measure_chrx_coding.py` output. Region chrX:30,000,000–31,600,000 (non-PAR),
665 unrelated EUR (`/data/opengwasdb/work/ogld/keep/EUR.keep`; 333 XY, 332 XX by gnomAD's
`sex_karyotype`), MAC ≥ 50 counted over X chromosomes.

| File | Input | Variants | Pairs | Missing |
|---|---|---:|---:|---:|
| `phased_v2.json` | gnomAD HGDP+1kGP phased v2 `hgdp1kgp_chrX_non_par.full.shapeit5_rare.bcf` (the LD Store source; males written `0\|0`/`1\|1`) | 2,429 | 2,948,806 | 0 |
| `gnomad_unphased.json` | gnomAD v3.1.2 `hgdp_tgp.chrX.vcf.bgz`, PASS (the completion-panel source; males haploid) | 3,332 | 5,549,446 | 4.6% |

Each `strata` row gives |Δr| quantiles and the mean signed Δr against `male02` (males 0/2) for
`male01`, `male01_sex`/`male02_sex` (each sex centred on its own mean), `female` (females only)
and `subset02` (a random mixed-sex subset as large as the female set, 0/2: the sampling-noise
control).

Phased v2, all pairs: `male01` q99 0.422, mean +0.087; `male01_sex` q99 0.063; `male02_sex`
q99 0.004; `female` q99 0.125 against the control's 0.102.

## Reproducing the slices

Both were read by HTTP range through the remote tabix/CSI index (no full download), with
`EUR.ids` the keep file's IIDs:

```bash
P=https://storage.googleapis.com/gcp-public-data--gnomad/resources/hgdp_1kg/phased_haplotypes_v2
bcftools view -r chrX:30000000-31600000 -S EUR.ids -m2 -M2 \
    $P/hgdp1kgp_chrX_non_par.full.shapeit5_rare.bcf -Ou \
  | bcftools annotate -x INFO,^FORMAT/GT -Ou | bcftools view -c 1 -Ob -o phased.bcf

G=https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/vcf/genomes
bcftools view -r chrX:30000000-31600000 -S EUR.ids -f PASS -m2 -M2 \
    $G/gnomad.genomes.v3.1.2.hgdp_tgp.chrX.vcf.bgz -Ou \
  | bcftools annotate -x INFO,^FORMAT/GT -Ou | bcftools view -c 1 -Ob -o unphased.bcf
```

(The unphased slice was fetched as two ranges, 30.0–30.6 and 30.6–31.6 Mb, and joined with
`bcftools concat -a`.) bcftools 1.24.
