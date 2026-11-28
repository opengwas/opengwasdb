# X, Y and MT in every LD reference, with their ploidy

## Status

Accepted. Issue [#519](https://github.com/opengwas/opengwasdb/issues/519), under epic #367. The
owner ruled D1–D7 on 28 November 2026 (the ticket's comment of that date), from the stage-1 plan
and measurement. This ADR records those rulings, the measurement behind D1, and how the engine
applies them.

What this ADR changes in other documents:

- [ADR 0088](0088-build-inputs.md) decision 9, "Only autosomes are built", is **superseded**.
- [ADR 0052](0052-canonicalise-non-autosomal-chromosome-labels.md) is narrowed for builder inputs.
  A pgen's numeric `25` is plink's XY, not MT, so the builder refuses it. A PAR variant stays on
  `X`, which ADR 0052 already implied by having no PAR identity.
- `docs/spec/build-inputs.md`:
  - §1 gains `mac_min_haploid`.
  - §2 gains Chromosome names, Ploidy and Sex.
  - §6 describes the MAC filter over allele copies.
- `docs/spec/ld-store.md`:
  - §1: the builder builds X, Y and MT.
  - §7: `variant_filters.autosomes_only` and `variant_filters.ploidy`.
  - §12: a new rule, `provenance.ploidy`.
- `docs/spec/store-format.md` §13: X, Y and MT panel blocks lie in one ploidy zone.

## Context

Every LD reference held only chromosomes 1–22: the completion panels (UKB EUR, HGDP+1kGP), the
HGDP+1kGP LD and Genotype Stores, and the Pan-UKB LD Store. GWAS Stores do hold X, Y and MT
associations. Those got no LD, no proxies, no clumping and no completion. That was honest
(`absent`, `uncovered`), but it was a gap.

Three facts made ploidy the design question:

- A male carries one copy of X outside the pseudoautosomal regions (PARs).
- Only males carry Y.
- Everyone carries one copy of MT.

The engine counted alleles as 2 × samples, and its PC Adjustment pools samples. Both are wrong
when copies differ by sex, and wrong silently.

### The measurement (D1)

Measured with `benchmarks/measure_chrx_coding.py`; output in
`docs/benchmark-output/opengwasdb_519_chrx_coding/`. The data are 665 unrelated EUR samples (333
XY, 332 XX by gnomAD's sex karyotype), chrX:30.0–31.6 Mb (non-PAR), MAC ≥ 50, plain Pearson r.
On the phased v2 slice (2,429 variants, 2,948,806 pairs, no missing calls), |Δr| against males
coded 0/2:

| coding | q50 | q99 | max | mean Δr |
|---|---:|---:|---:|---:|
| males 0/1 | 0.063 | 0.422 | 0.797 | +0.087 |
| males 0/1, sex a covariate | 0.016 | 0.063 | 0.127 | −0.001 |
| males 0/2, sex a covariate | 0.000 | 0.004 | 0.011 | 0.000 |
| females only | 0.033 | 0.125 | 0.266 | −0.002 |
| control: a random mixed-sex 332, 0/2 | 0.025 | 0.102 | 0.225 | −0.002 |

The unphased gnomAD slice (3,332 variants, 4.6% missing calls) gives the same picture.

**Why males 0/1 is biased.** A male's mean dosage is p and a female's is 2p, so pooling them adds a
between-sex covariance to every pair. Under 0/2 both sexes have mean 2p, and sex adds nothing.

## Decision

1. **D1: a male's one copy of non-PAR X is coded 0/2.** It is written as a homozygote. This is
   what the phased v2 BCFs already hold: 0 male hets in 3.18 M male calls on the slice. r is
   computed on those dosages unchanged.

   What changes is what an allele is (`opengwasdb.ld.build.alleles`):
   - A one-copy sample's ALT count is its dosage / 2.
   - A record's allele total is the kept samples' copies.
   - The MAC filter and `a1_frequency` count over copies.

   A one-copy sample holding any dosage but 0 or 2 is refused, naming the record and the sample.

2. **Ploidy zones** (`opengwasdb.variants.ploidy`, the one owner of the boundaries). Each position
   is in one zone:

   | zone | where | copies |
   |---|---|---|
   | diploid | autosomes; X's PARs (GRCh38 PAR1 X:10,001–2,781,479, PAR2 X:155,701,383–156,030,895) | two in everyone |
   | X-hemizygous | X outside the PARs | two in a female, one in a male |
   | Y | Y outside its PARs | one, in males only |
   | MT | MT | one in everyone |

3. **D3: a PAR variant is kept on `X`**, with its X position, in its own blocks.
   - A Y position inside Y's PARs is refused.
   - The builder refuses a PAR label: plink's `XY` or numeric `25`, and plink2's `--split-par`
     `PAR1`/`PAR2`.
   - X conversion runs without `--split-par`. The three phased v2 X BCFs (PAR1, non-PAR, PAR2) are
     concatenated in that order into one X fileset.

4. **Sex** comes from the psam's `SEX` column (1 male, 2 female). It is converted from gnomAD's
   `sex_karyotype` (`scripts/ld/make_sex_file.py`, plink2 `--update-sex`).
   - X outside the PARs needs every kept sample's sex.
   - A sample with none, or two psams that disagree, is refused.
   - Every sample in the five unrelated keeps is XX or XY: AFR 273/335, AMR 172/169, EAS 325/399,
     EUR 332/333, SAS 250/422.

5. **Y is built from a males-only keep file, and clumps against it.**
   - An LD Store has one sample axis and one n, and t_far depends on n, so a mixed keep is refused.
   - A **Y Store** is therefore its own LD Store: chromosome Y alone, from the ancestry's males.
   - `opengwasdb clump` takes it per ancestry beside the ancestry's LD Store (`--ld-store-y
     ANCESTRY=PATH`). An Analysis's Y rows go to the Y Store at r2 = its t_far, every other row to
     the LD Store. A clump never crosses a chromosome, so the two never meet (store-format §18.1).
   - A Y Store is refused for an ancestry with no LD Store, when its ploidy record is not
     chromosomes `["Y"]` with no female, and when its `r_scale` is not its ancestry's LD Store's
     (an Analysis's r codes keep one scale).
   - The `clumps` attribute records it under `ld_stores_y`; `clumps.structure`, `clumps.greedy`
     and `clumps.reclump` (`validate --ld-store-y`) hold it.
   - Until a Y Store is built, Y rows clump `absent`: the LD Store holds no Y.
   - The owner kept clumping Y in this ticket (stage-3 brief, 28 November 2026).

6. **D5: PCs stay autosomal.**
   - The PC Check scans the autosomes only.
   - The covariates chosen there are regressed out of every chromosome, X, Y and MT included.

7. **D6: MAC floors.**
   - Y and MT: `mac_min_haploid`, 10 by default.
   - Autosomes and X: `mac_min` (20 for LD Stores, as before; 50 in the completion panels).

8. **Provenance and the new rule.** A build holding X, Y or MT records:
   - `variant_filters.autosomes_only` false;
   - `variant_filters.ploidy`: the chromosomes, the sex counts, `male_x_coding` `"0/2"`, the PARs
     and `mac_min_haploid`.

   `provenance.ploidy` holds the record to what the store holds. It is the rule that names an X
   counted by diploid arithmetic, which passes every other rule. Holding X, Y or MT is **not** an
   LD Store format version change. No array's dtype, encoding or meaning moves (ld-store §13), and
   the format always named `X`, `Y` and `MT`.

9. **D4: blocks for completion panels.**
   - About 85 non-PAR X blocks, cut from the HapMap2 map that Eagle ships with X
     (`reference/genetic-map/eagle-hapmap2-hg38/original/genetic_map_hg38_withX.txt.gz`; the
     derived `HapMap2.tsv.gz` and pyrho have no X). One set serves every ancestry.
   - One block each for PAR1, PAR2, Y and MT.
   - A completion refuses, on reading it, a block whose extent crosses a PAR boundary, because the
     2·EAF·(1 − EAF) SE scale cancels only within one ploidy model.
   - The panel's `EAF` on X, Y and MT is over allele copies.

10. **D7: the UKB EUR completion panel stays autosomal.** Rebuilding it needs UK Biobank
    individual genotypes. EUR chrX LD comes from Pan-UKB's chrX through the LD Stores.

11. **Pan-UKB's chrX is accepted as 0/2.** Pan-UKB published chrX LD, non-PAR only: 791,246 EUR
    variants. The evidence on its coding:
    - Its code (`atgu/ukbb_pan_ancestry` `compute_ld_matrix.py` L242–258) unions chrX's UKB v3
      imputed BGEN dosages, where males are diploid (Hail's `import_bgen` admits ploidy 2 only),
      unchanged into the matrix.
    - It regresses out sex, age, age², age×sex, age²×sex and PC1–10.
    - Its LD page (`website/docs/ld.md` L19) says males are coded 0/1, which no published code
      implements.

    The import therefore records `male_x_coding` 0/2, with the evidence beside it. Our measurement
    shows 0/2 with and without sex as a covariate agree to |Δr| ≤ 0.011. A variant that lifts into
    a GRCh38 PAR is lost and counted (`liftover_into_par`).

12. **D2: MT is hard calls from the gnomAD v3.1.2 HGDP+1kGP callset.**
    - ALT where the alt-read fraction is ≥ 0.95, REF where it is ≤ 0.05, at depth ≥ 10.
    - A reference block with depth ≥ 10 is REF.
    - A heteroplasmic call is missing.

    The ruling named the dense MatrixTable, but **its chrM partition holds no chrM rows**. Its last
    partition's bound ends at chrM:16,556, yet its 13,028 rows are all chrY. The sparse MatrixTable
    of the same callset does hold chrM: 9,106 rows, 5,282 with ALT alleles, in local-allele gVCF
    form. Which table MT comes from is put back to the owner (#519 stage 2 report).

## Considered options

- **Males 0/1 without a covariate**: biased (table). Rejected.
- **Males 0/1 with sex as a covariate**: unbiased, and needs sex in every Q. It differs from 0/2 by
  q99 0.063. Rejected for the simpler 0/2, which needs no covariate and is the phased v2 encoding.
- **Females only**: unbiased but noisier than an equal random subset (q99 0.125 against 0.102), and
  it halves n. Rejected.
- **Females on Y coded 0**: a default for data that does not exist. It would cluster zeros into
  spurious r. Rejected; Y is males only.
- **A per-chromosome sample axis in one LD Store**: needs an ogquery format change (n and t_far per
  chromosome). Deferred.

## Consequences

- `opengwasdb ld build` builds X, Y and MT. `BuildInputs` gains `mac_min_haploid` and the CLI
  gains `--mac-min-haploid`, both public API changes. `scripts/ld/build_hgdp1kgp.py` converts X.
- The Pan-UKB importer reads X (`lift.IMPORTED`) and records its ploidy.
- **Y has no complete genotype input yet.** gnomAD's unphased chrY VCF has 4.3% missing calls, the
  builder refuses missing calls (ADR 0088 decision 2), and phased v2 has no Y. Building Y needs
  either a conversion that drops variants with a missing call or Y phasing. That is an owner
  decision.
- **MT LD Store**: likewise, heteroplasmic calls are missing. A conversion that keeps only complete
  variants (plink2 `--geno 0`) is the plan's proposal.
- `opengwasdb clump` and `validate` gain `--ld-store-y`; the `clumps` attribute gains
  `ld_stores_y` (store-format §18.1). No release carried Clumps yet, so no release is affected.
- Out of this repository: opengwasdb-stores `tools/ld-panel/` (sex into membership,
  `--update-sex`, PAR on X, per-copy EAF and MAC, X/Y/MT regions, `int(chrom)` fixes); and ogquery
  (the `VariantFilters` TypedDict gains `ploidy`). Neither is a format version change.
