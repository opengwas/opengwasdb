# X, Y and MT in every LD reference, with their ploidy

## Status

Accepted. Issue [#519](https://github.com/opengwas/opengwasdb/issues/519), under epic #367.

Each decision below is marked with who took it:

- **Ruled by the owner.** D1–D7 (the ticket's comment of 28 November 2026, on the stage-1 plan
  and measurement), and the stage-3 rulings of the same day: MT comes from the sparse
  MatrixTable; Y and MT keep complete variants only (`--geno 0`), with the drops counted and
  recorded.
- **Taken by the orchestrator.** Accepted at the stage-2 review: keeping the LD Store format
  version (decision 8); recording Pan-UKB's chrX as 0/2 (decision 11); MT's depth floor
  (decision 12, which the owner may veto); clumping Y in this ticket (decision 5).
- **Taken in implementation**, open to review: where sex comes from (decision 4), the zones'
  bounds (decision 2), the Y Store's refusals (decision 5).

What this ADR changes in other documents:

- [ADR 0088](0088-build-inputs.md) decision 9, "Only autosomes are built", is **superseded**.
- [ADR 0052](0052-canonicalise-non-autosomal-chromosome-labels.md) is narrowed for builder inputs.
  A pgen's numeric `25` is plink's XY, not MT, so the builder refuses it. A PAR variant stays on
  `X`, which ADR 0052 already implied by having no PAR identity.
- `docs/spec/build-inputs.md`:
  - §1 gains `mac_min_haploid`.
  - §2 gains Chromosome names, Ploidy and Sex.
  - §6 describes the MAC filter over allele copies.
  - §10 gains the X, Y and MT conversions.
- `docs/spec/ld-store.md`:
  - §1: the builder builds X, Y and MT.
  - §7: `variant_filters.autosomes_only` and `variant_filters.ploidy`.
  - §12: a new rule, `provenance.ploidy`.
- `docs/spec/store-format.md`:
  - §13: X, Y and MT panel blocks lie in one ploidy zone.
  - §18.1: the Y Store, and the `clumps` attribute's `ld_stores_y`.
- `CONTEXT.md` gains **Y Store**.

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

### Inputs

Downloaded on the owner's approval (downloads I1–I4, 28 November 2026). Every file has
`<file>.provenance.json` (or, for a directory, `provenance.json`) beside it with its URL, UTC
time, bytes, the bucket's checksum and its SHA-256, each verified on arrival.

| input | URL | bytes | SHA-256 |
|---|---|---:|---|
| I1 gnomAD v3.1.2 HGDP+1kGP chrX VCF | `https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/vcf/genomes/gnomad.genomes.v3.1.2.hgdp_tgp.chrX.vcf.bgz` | 146,476,442,460 | `09e550c5b8a47371040a40e9b319a4f9f63bc0ffd50d032e76bbe2986bb882f4` |
| its `.tbi` | the same, `.tbi` | 165,061 | `819651eab3e36e045a121a338fc80f40630d611bfb576e133391821b96d977b7` |
| I1 chrY VCF | `…/gnomad.genomes.v3.1.2.hgdp_tgp.chrY.vcf.bgz` | 9,043,196,841 | `c12f77c711410dde1b08179fb70aab1c431d758adff215e0c1f2d1aad9069880` |
| its `.tbi` | the same, `.tbi` | 17,198 | `ef52556228d1d3af6417eb4166e25239320da8c509b353ee97401cc7b96b3495` |
| I2 phased v2 chrX non-PAR BCF | `https://storage.googleapis.com/gcp-public-data--gnomad/resources/hgdp_1kg/phased_haplotypes_v2/hgdp1kgp_chrX_non_par.full.shapeit5_rare.bcf` | 974,955,175 | `d3701b6fdb9969d86f2cfcb8b1848b5d75343dec66ef48591d99f18a3160891c` |
| its `.csi` | the same, `.csi` | 106,751 | `2346c3a1ffd50055f09fa508ff8d2efb1a7a4d75a25676847bd2d90eccabbcef` |
| I2 PAR1 BCF | `…/hgdp1kgp_chrX_par1.shapeit5_common.bcf` | 23,611,448 | `4d74f8b1cc4b5697e488223a87d67bc9d2d4782d7564cba5fd96be70a01fe681` |
| its `.csi` | the same, `.csi` | 1,856 | `188475ec41b87a1055f386ee7697f072d51aeb40b9212878a7fa5d52aca088eb` |
| I2 PAR2 BCF | `…/hgdp1kgp_chrX_par2.shapeit5_common.bcf` | 1,470,122 | `a858c3a0616bf4fde8372cc8b84146a78ebc5413c12bae9397983ade10034ec8` |
| its `.csi` | the same, `.csi` | 362 | `d38a1ee3d6244334e88cfbedee32fd839561e40827a136930c62695f04d1647f` |
| I3 sparse MatrixTable, chrM partition | `gs://gcp-public-data--gnomad/release/3.1.2/mt/genomes/gnomad.genomes.v3.1.2.hgdp_1kg_subset_sparse.mt/` (metadata, globals, cols and the last partition) | 233,384,527 in 27 files | each file's in `provenance.json`; that file's own `22b8e06024ba9c9c92c70600b385b0ae0b664b8f22491301c55038e18758a0ed` |
| I4 Pan-UKB EUR LD, chrX parts | `https://pan-ukb-us-east-1.s3.us-east-1.amazonaws.com/ld_release/UKBB.EUR.ldadj.bm/parts/` (block row and column ≥ 5,656) | 325,637,003,759 in 2,714 parts | each part's receipt in `parts/.sha256/`; `metadata.json` `80090e3ffe90add91d5f917d3cbd25b80ff125e6f76c973b8cce004b4e718d2d`, the listing `2d397f43820f82eab31607610dd065e61fd931c5a6af3d244fe33aee179f5c79` |
| I4 chrX variant table (exported) | `scripts/ld/export_panukb_variants.py --chromosomes X` | 13,371,785 (791,246 rows) | `1bfa703b9d1c9abfd5bedc241a958d2f2ff4e079e4c9c3e3dd3116d207e1194d` |

I1 and I3 are under `/data/opengwasdb/reference/hgdp1kgp-hg38/source/`, I2 under
`/data/opengwasdb/work/ogld/phased_v2/`, and I4 under `/data/opengwasdb/reference/panukb-ld-eur-chrX/`.
The dense MatrixTable the first D2 ruling named was probed and not kept: its chrM partition's
13,028 rows are all chrY (decision 12).

## Decision

1. **D1: a male's one copy of non-PAR X is coded 0/2.** *Ruled by the owner.* It is written as a
   homozygote. This is what the phased v2 BCFs already hold: 0 male hets in 3.18 M male calls on
   the slice. r is computed on those dosages unchanged.

   What changes is what an allele is (`opengwasdb.ld.build.alleles`):
   - A one-copy sample's ALT count is its dosage / 2.
   - A record's allele total is the kept samples' copies.
   - The MAC filter and `a1_frequency` count over copies.

   A one-copy sample holding any dosage but 0 or 2 is refused, naming the record and the sample.

2. **Ploidy zones** (`opengwasdb.variants.ploidy`, the one owner of the boundaries and of the
   non-autosome set). *Taken in implementation.* Each position is in one zone:

   | zone | where | copies |
   |---|---|---|
   | diploid | autosomes; X's PARs (GRCh38 PAR1 X:10,001–2,781,479, PAR2 X:155,701,383–156,030,895) | two in everyone |
   | X-hemizygous | X outside the PARs | two in a female, one in a male |
   | Y | Y outside its PARs | one, in males only |
   | MT | MT | one in everyone |

3. **D3: a PAR variant is kept on `X`**, with its X position, in its own blocks. *Ruled by the
   owner.*
   - A Y position inside Y's PARs is refused.
   - The builder refuses a PAR label: plink's `XY` or numeric `25`, and plink2's `--split-par`
     `PAR1`/`PAR2`.
   - X conversion runs without `--split-par`. The three phased v2 X BCFs (PAR1, non-PAR, PAR2) are
     concatenated in that order into one X fileset.

4. **Sex** comes from the psam's `SEX` column (1 male, 2 female), read by the psam reader the
   build's IIDs come from (`ld/build/inputs.psam_column`). *Taken in implementation.* It is
   converted from gnomAD's `sex_karyotype` (`scripts/ld/make_sex_file.py`, plink2
   `--update-sex`).
   - X outside the PARs needs every kept sample's sex.
   - A sample with none, or two psams that disagree, is refused.
   - Every sample in the five unrelated keeps is XX or XY: AFR 273/335, AMR 172/169, EAS 325/399,
     EUR 332/333, SAS 250/422.

5. **Y is built from a males-only keep file, and clumps against it.** The males-only keep is
   *taken in implementation*; clumping Y in this ticket was *taken by the orchestrator* (the
   stage-3 brief).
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

6. **D5: PCs stay autosomal.** *Ruled by the owner.*
   - The PC Check scans the autosomes only.
   - The covariates chosen there are regressed out of every chromosome, X, Y and MT included.

7. **D6: MAC floors.** *Ruled by the owner.*
   - Y and MT: `mac_min_haploid`, 10 by default.
   - Autosomes and X: `mac_min` (20 for LD Stores, as before; 50 in the completion panels).

8. **Provenance and the new rule; the format version stays.** The record and the rule are *taken
   in implementation*; keeping the format version is *taken by the orchestrator* (stage-2 review:
   the reviewer judged it defensible). A build holding X, Y or MT records:
   - `variant_filters.autosomes_only` false;
   - `variant_filters.ploidy`: the chromosomes, the sex counts, `male_x_coding` `"0/2"`, the PARs
     and `mac_min_haploid`.

   `provenance.ploidy` holds the record to what the store holds. It is the rule that names an X
   counted by diploid arithmetic, which passes every other rule. Holding X, Y or MT is **not** an
   LD Store format version change. No array's dtype, encoding or meaning moves (ld-store §13), and
   the format always named `X`, `Y` and `MT`. A builder before #519 could not write X.

9. **D4: blocks for completion panels.** *Ruled by the owner.*
   - About 85 non-PAR X blocks, cut from the HapMap2 map that Eagle ships with X
     (`reference/genetic-map/eagle-hapmap2-hg38/original/genetic_map_hg38_withX.txt.gz`; the
     derived `HapMap2.tsv.gz` and pyrho have no X). One set serves every ancestry.
   - One block each for PAR1, PAR2, Y and MT.
   - A completion refuses, on reading it, a block whose extent crosses a PAR boundary, because the
     2·EAF·(1 − EAF) SE scale cancels only within one ploidy model.
   - The panel's `EAF` on X, Y and MT is over allele copies.

10. **D7: the UKB EUR completion panel stays autosomal.** *Ruled by the owner.* Rebuilding it
    needs UK Biobank individual genotypes. EUR chrX LD comes from Pan-UKB's chrX through the LD
    Stores.

11. **Pan-UKB's chrX is accepted as 0/2.** *Taken by the orchestrator* (stage-2 review). Pan-UKB
    published chrX LD, non-PAR only: 791,246 EUR variants. The evidence on its coding, pinned to
    `atgu/ukbb_pan_ancestry` commit `2dea609c1daf3db374f0fd95c7c99f0647a3df36` (its `master` on 28
    November 2026):
    - Its code, `compute_ld_matrix.py` L242–258 (last changed in `ca9a04cd`), unions chrX's UKB
      v3 imputed BGEN dosages, where males are diploid (Hail's `import_bgen` admits ploidy 2
      only), unchanged into the matrix.
    - It regresses out sex, age, age², age×sex, age²×sex and PC1–10.
    - Its LD page, `website/docs/ld.md` L19 (last changed in `09f8594a`), says males are coded
      0/1, which no published code implements.

    The import therefore records `male_x_coding` 0/2, with the evidence beside it. Our measurement
    shows 0/2 with and without sex as a covariate agree to |Δr| ≤ 0.011. A variant that lifts into
    a GRCh38 PAR is lost and counted (`liftover_into_par`).

12. **D2: MT is hard calls from the gnomAD v3.1.2 HGDP+1kGP callset's sparse MatrixTable.**
    *Ruled by the owner*, except the depth floor, which is *taken by the orchestrator; the owner
    may veto it*.
    - The first ruling named the dense MatrixTable, but **its chrM partition holds no chrM rows**:
      its last partition's bound ends at chrM:16,556, yet its 13,028 rows are all chrY. The owner
      then ruled the sparse MatrixTable of the same callset (I3), which holds chrM in local-allele
      gVCF form: 9,106 rows, 5,746 biallelic after `sparse_split_multi`.
    - `scripts/ld/export_mt_dense_vcf.py` (Hail) densifies it to a VCF of `GT`, `AD` and `DP`;
      `scripts/ld/convert_y_mt.py mt-calls` makes the haploid calls.
    - ALT where the alt-read fraction is ≥ 0.95, REF where it is ≤ 0.05 (the ruling), at depth ≥ 10
      (the floor). A reference block of depth ≥ 10 is REF. A heteroplasmic entry, one below the
      floor and one with no reads are missing.
    - On the whole callset (4,151 samples × 5,746 records): 127,254 ALT, 63,307 REF by fraction,
      18,064,196 REF by reference block, 6,371 heteroplasmic, 5,590,518 with no reads. **The depth
      floor drops 0 calls.**
    - **949 samples have no chrM call at all** (828 HGDP, 111 `LP6005441`, 9 `SS6`, 1 `CHMI`). The
      unrelated keeps hold 97 of them in AFR, 0 in AMR, 227 in EAS, 151 in EUR and 176 in SAS.

13. **Y and MT keep complete variants only.** *Ruled by the owner.* `scripts/ld/convert_y_mt.py`
    converts each in two plink2 passes: every variant, then `--geno 0`, writing the variant IDs
    the second dropped and their count to `<prefix>.dropped.json`.
    - Y: from the unphased chrY VCF (I1), the panel's kept males only, `--update-sex`, and
      `--set-invalid-haploid-missing`, so a heterozygous call in a male becomes missing and its
      variant is dropped, never refused by the build.
    - MT: from the hard calls (decision 12), every kept sample.
    - Because of the 949 uncovered samples, `--geno 0` over the full unrelated keep drops every
      MT variant in AFR, EAS, EUR and SAS. Without them, the complete records at MAC ≥ 10 are AFR
      227, AMR 107, EAS 128, EUR 94 and SAS 167. Which keep MT uses is put back to the owner
      (#519 stage-3 report).

## Considered options

- **Males 0/1 without a covariate**: biased (table). Rejected.
- **Males 0/1 with sex as a covariate**: unbiased, and needs sex in every Q. It differs from 0/2 by
  q99 0.063. Rejected for the simpler 0/2, which needs no covariate and is the phased v2 encoding.
- **Females only**: unbiased but noisier than an equal random subset (q99 0.125 against 0.102), and
  it halves n. Rejected.
- **Females on Y coded 0**: a default for data that does not exist. It would cluster zeros into
  spurious r. Rejected; Y is males only.
- **A per-chromosome sample axis in one LD Store**: needs an ogquery format change (n and t_far per
  chromosome). Deferred; the Y Store does the same job without one.

## Consequences

- `opengwasdb ld build` builds X, Y and MT. `BuildInputs` gains `mac_min_haploid` and the CLI
  gains `--mac-min-haploid`, both public API changes. `scripts/ld/build_hgdp1kgp.py` converts X,
  and `scripts/ld/convert_y_mt.py` Y and MT.
- The Pan-UKB importer reads X (`lift.IMPORTED`) and records its ploidy.
- `opengwasdb clump` and `validate` gain `--ld-store-y`; the `clumps` attribute gains
  `ld_stores_y` (store-format §18.1). No release carried Clumps yet, so no release is affected.
- The kept samples' sex reaches `variant_set()` through its `Settings`: moving it into the samples
  argument changes two pinned public signatures, which is the owner's call (#519 stage-3 report).
- Remaining, each needing the owner's approval with its cost: the X/PAR/Y/MT blocks generator and
  the opengwasdb-stores `tools/ld-panel/` changes (sex into membership, `--update-sex`, PAR on X,
  per-copy EAF and MAC, X/Y/MT regions, `int(chrom)` fixes); ogquery's `VariantFilters` TypedDict
  gaining `ploidy` (typing only); the conversions, reference panels and LD Store builds; and the
  real-data checks, such as completion's held-out z on X, Y and MT once the panels are built.
  None is a format version change.
