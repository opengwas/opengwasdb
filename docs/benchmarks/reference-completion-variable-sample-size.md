# Reference Completion with variable sample size

**eQTLGen holdout, 3 December 2026.** In the low-sample-size tail, OpenGWASDB's current Z imputer beat both overlap-adjusted SSimp variants. The regularized full-LD comparator with overlap adjustment disabled had the lowest error in that tail and overall. This supports using SSimp as an offline benchmark and keeping the current kernel as the production default while testing targeted improvements.

## Holdout design

The pilot used 24 autosomal gene–LD-block pairs from the observed-only eQTLGen Store Release OGS-00027, format 0.4.0, and the HGDP+1kGP EUR reference panel. In each block it masked around one fifth of the variants in each of the bottom and top published sample-size quintiles. The comparison used 5,853 masked SNVs callable in the panel and scored the same variants for each method. The SSimp comparator reproduced the block equations on genotype LD from that panel. Published N was available for the tags. The imputer was blind to target N, which defined the evaluation strata. [SSimp implementation](https://github.com/zkutalik/ssimp_software/blob/4f77106ea29019072f5a78b4e9524ea811eb5a59/src/ssimp.cc#L1514)

## Prediction error

| Method | Z RMSE, all 5,853 targets | Z RMSE, 584 targets below half the largest tag N |
| --- | ---: | ---: |
| OpenGWASDB, 90% LD variance retained | 0.771 | 1.293 |
| OpenGWASDB, 95% LD variance retained | 0.748 | 1.259 |
| OpenGWASDB, 99% LD variance retained | 0.743 | 1.200 |
| SSimp equations, overlap adjustment disabled | **0.664** | **1.184** |
| SSimp equations, maximum overlap | 0.755 | 1.494 |
| SSimp equations, independent missingness | 0.729 | 1.432 |

The full-LD comparator reduced overall Z RMSE by 14% and improved mean squared error in 23 of 24 blocks. Applying its regularized predictor to the current 90% LD eigenspace gave 0.781 RMSE, suggesting that the retained LD information explains much of the gap in this pilot. The overlap modes estimate a full-sample Z. The benchmark scores against the published Z at the target's actual N, so interpret the comparison as prediction of those published statistics. [SSimp method](https://doi.org/10.1371/journal.pgen.1007371)

All 24 blocks passed the current in-sample fit gate, with Pearson r from 0.918 to 0.996. For targets below half the largest tag N, the current kernel's median SE was 58% of the published SE. The SSimp comparators reached 64–71% among their finite SEs. The fit gate measures the agreement of fitted Z on retained observed variants. The SE results describe a separate source of error. [Z fit gate and scalar-N SE](../../opengwasdb/completion/impute.py)

## Implications for Reference Completion

Dense and Ragged completion call the same block kernel, so variant-level N variation in the source can affect both layouts. A broader holdout should test 95% retained LD variance as a modest tuning change and compare Z and SE error by N and allele frequency. Ragged CSR assembly can preserve the reported N of observed associations and write `N_MISSING` for imputed rows. Any change to Z or SE estimation belongs in the shared kernel. [Dense block reader](../../opengwasdb/layouts/dense/complete.py) · [ADR 0067](../adr/0067-per-association-sample-size-and-besd-allele-frequency.md)

## Reproduction

The kernel was measured at OpenGWASDB commit `2ae3490e`. The [measurement harness](../../benchmarks/reference_completion_variable_n.py) uses seed 67. The [result record](../benchmark-output/reference-completion-variable-sample-size.json) contains the Store manifest digest, per-block fit and timing, and metrics by N stratum. Run on an IEU compute node with the observed release and panel available.

```bash
env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  pixi run -e dev python benchmarks/reference_completion_variable_n.py \
  --store /data/opengwasdb/stores-0.4.0/OGS-00027/store.opengwasdb \
  --panel /data/opengwasdb/reference/hgdp1kgp-hg38/panel/EUR \
  --pgen /data/opengwasdb/reference/hgdp1kgp-hg38/pgen/EUR \
  --byte-genome /data/opengwasdb/reference/grch38/GRCh38.primary.bytes \
  --output docs/benchmark-output/reference-completion-variable-sample-size.json
```
