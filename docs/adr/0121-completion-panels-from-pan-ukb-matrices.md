# Completion panels from Pan-UKB's published LD matrices

**Status: Proposed (25 Dec 2026).** Issue [#516](https://github.com/opengwas/opengwasdb/issues/516).
It adds a source to [ADR 0114](0114-cpra-native-completion-panels.md) §4's generator, beside
[ADR 0115](0115-ld-store-panel-blocks-and-composite-panels.md)'s, and uses
[ADR 0120](0120-finished-panels-joined-by-chromosome.md)'s join.

## Context

The owner ruled (25 Dec 2026, opengwasdb-stores#628) that AFR and EAS are completed once, on panels
whose autosomes come from Pan-UKB. On 40 random blocks each, r² on held-out associations rose from
0.663 to 0.835 for AFR and from 0.821 to 0.857 for EAS against the HGDP+1kGP panels (#516). Pan-UKB
publishes for each ancestry the covariance of its adjusted dosages between variants within 10 Mb
on GRCh37, and a table of those variants, and no genotypes.

#516 named two routes: completion reading an LD Store, or a builder making blocks from matrices.
The EUR panel takes its blocks from an LD Store (ADR 0115), which rounds r to 1/2047 and enters
unstored pairs past the Near Band as 0.

## Decision

1. **A block is read from the matrix itself** (`panukb_source.PanukbMatrixSource`, kind
   `panukb_matrix`): r is the covariance over the root of its two variances, at float64. No r is
   rounded, masked or filled, so the block carries no `quantisation`. No LD Store of the ancestry
   is needed first.
2. **Every pair must have been measured.** A block is refused where the release has no matrix
   block for it, where a covariance is not finite or is exactly 0 (how the release stores a pair
   past its band), where a variance is not positive, or where an eigenvalue lies below −1e-6.
3. **The variant table is decoded natively** (`importing.variant_table`), one encoding pinned and
   any other refused. Each partition is checked against the row count, matrix rows and key range
   its metadata records. Hail is not needed, and only a chromosome's own partitions are fetched.
4. **A chromosome is lifted whole, then cut into blocks**, so two variants landing on one CPRA are
   found wherever they lie. Of a block's rows at the MAC floor, those outside the 10 Mb window that
   holds the most are dropped and counted: a segment GRCh38 moved, whose pairs with the rest were
   never measured.
5. **The panel is built a chromosome at a time** (`opengwasdb ld panukb-panel`), the next one's
   parts fetched while one is generated, and each one's deleted once its panel passes the gate. A
   build is resumed by running it again; a finished chromosome of another release, chain or block
   set is refused. The chromosomes are then joined (ADR 0120).
6. **Autosomes only.** Pan-UKB's non-PAR X frequencies weigh a male twice (ADR 0115), and X, Y and
   MT come from the ancestry's HGDP+1kGP panel by `panel-join`.

7. **SAS is read from Pan-UKB's CSA group** (28 Dec 2026). Pan-UKB has one Central/South Asian
   group. The panel says SAS, as Stores and the HGDP+1kGP panel it is joined with do, and its
   source's id says `UKBB.CSA.ldadj`. Asking for CSA is refused: that panel could be neither joined
   nor completed against.

## Consequences

- AFR (n = 6,637): 1,580 blocks, 17,399,827 rows, 215 GB, from 17,836 parts (about 2.2 TB), in 10.6
  hours at 12 blocks × 4 threads and 8 downloads. EAS (n = 2,709): 1,120 blocks, 7,964,038 rows,
  6,557 parts (about 0.8 TB). At most two chromosomes' parts are held at once.
- The command reproduced EAS chr22 (16 blocks, 106,966 rows) byte for byte against the scripts the
  full panels were built with, at the same `--threads`.
- No AFR block had a pair at exactly 0, and the least eigenvalue of any was −1.3e-12.
- 173 AFR rows and 149 EAS rows were dropped as displaced, in three and two blocks.
- **Pan-UKB AFR lacks 12.3% of the HGDP+1kGP AFR panel's autosomal variants**, 11.6% of those at MAF
  ≥ 5%, about 70% of them indels. They cannot be imputed from it.
- `r2_pred` is still overstated below about 0.8 on contiguous holdouts (#602). Scoring on held-out
  panel samples needs genotypes, so it cannot be used with this source.
- An LD Store of these ancestries, which clumping and proxies would read, is not made here.
