# X, Y and MT in every LD reference, with their ploidy

> **Partly superseded by [ADR 0113](0113-one-genotype-store-holds-y-and-mt.md)**, for Genotype
> Stores only: decisions 5 (Y, and MT, in a Store of their own) and 14 (HGDP+1kGP's Y and MT ship
> as Genotype Stores of their own), and the deferred "per-chromosome sample axis" under
> *Considered options*. A Genotype Store of format 0.3.0 holds the autosomes, X, Y and MT, each
> chromosome read from its own sample mask with its own n and t_far. Both decisions stand for LD
> Stores, which keep one sample axis, and `--ld-store-y` and `--ld-store-mt` stay. Decisions 6,
> 7 and 13 stand unchanged.

> **Decision 9 (D4) is amended (6 December 2026, issue #428): PAR1 is 16 blocks of about equal
> panel-row counts, on one frozen boundary set, not one block.** PAR2, Y and MT stay one block
> each. See [Amendment: PAR1 is 16 blocks](#amendment-par1-is-16-blocks-issue-428); the text of
> decision 9 below is kept as the record of what it replaced.

## Status

Accepted. Issue [#519](https://github.com/opengwas/opengwasdb/issues/519), under epic #526, in
PR #527 and PR #529 (MT Stores, the borrowed PC Check and the Pan-UKB X join).

Each decision below is marked with who took it:

- **Ruled by the owner.** D1–D7 (the ticket's comment of 28 November 2026, on the stage-1 plan
  and measurement), and the later rulings of the same day: MT comes from the sparse
  MatrixTable; Y and MT keep complete variants only (`--geno 0`), with the drops counted and
  recorded in provenance; MT's keep is the unrelated keep less the samples with no chrM call; Y
  drops sites missing in more than 5% of the males, then males missing more than 2% of the
  remaining sites (decision 13); and the LD builder's two signatures change (stage 3b).
- **Taken by the orchestrator.** Accepted at the stage-2 review: keeping the LD Store format
  version (decision 8); recording Pan-UKB's chrX as 0/2 (decision 11); MT's depth floor
  (decision 12, which the owner may veto); clumping Y in this ticket (decision 5). Later: the Y
  rule's universe and order, as its measurement's review clarified them (decision 13), and that
  a `clumps` attribute without `ld_stores_y` is valid (decision 5). On 28 November 2026: the
  HGDP+1kGP X, Y and MT references ship as Genotype Stores, so a Y Store may be one (decision
  14). On 29 November 2026: a completion panel's Y and MT are converted from the run's own
  unrelated keep, and the AMR panel gets Y and MT (decision 15); and MT clumps against an MT
  Store of its own, as Y does, with `ld_stores_mt` always written and optional when read
  (decision 5). And, on 29 November 2026, that panukb-EUR-X-k15 holds non-PAR X only, with
  the measured consequences (the note under Inputs).
- **Ruled by the owner, 29 November 2026:** a Store of Y or MT alone records the ancestry's
  main Store's passed PC Check in place of running one (decision 6); and, choosing option B of
  the R3 costing, Pan-UKB EUR's X reaches a Store Release by an X import joined onto the
  published autosomes, read only (decision 11).
- **Ruled by the owner, 6 December 2026** (issue #428, on the PAR1 split experiment): PAR1 is
  split into 16 blocks on one boundary set for every panel, and all five completion panels are
  regenerated in full (decision 9, amended).
- **Taken in implementation**, open to review: where sex comes from (decision 4), the zones'
  bounds (decision 2), the Y Store's refusals, the `ld_stores_y` key and that the step always
  writes it (decision 5), the conversion's owner and subcommands and where its drops go in
  provenance (decision 13), `males`/`females` null when sex is unknown (decision 8), and that a
  Y or MT row without its store is marked absent rather than given to the LD Store (decision 5).

What this ADR changes in other documents:

- [ADR 0088](0088-build-inputs.md) decision 9, "Only autosomes are built", is **superseded**.
- [ADR 0052](0052-canonicalise-non-autosomal-chromosome-labels.md) is narrowed for builder inputs.
  A pgen's numeric `25` is plink's XY, not MT, so the builder refuses it. A PAR variant stays on
  `X`, which ADR 0052 already implied by having no PAR identity.
- `docs/spec/build-inputs.md`:
  - §1 gains `mac_min_haploid`.
  - §2 gains Chromosome names, Ploidy and Sex.
  - §6 describes the MAC filter over allele copies.
  - §10 gains the X, Y and MT conversions, and the Y and MT rules.
- `docs/spec/ld-store.md`:
  - §1: the builder builds X, Y and MT.
  - §7: `variant_filters.autosomes_only` and `variant_filters.ploidy`, with `conversions`; and
    `adjustment.pc_check_from`, a borrowed PC Check's Store (decision 6).
  - §12: a new rule, `provenance.ploidy`.
- `docs/spec/store-format.md`:
  - §13: X, Y and MT panel blocks lie in one ploidy zone.
  - §18.1: the Y Store and the MT Store, and the `clumps` attribute's `ld_stores_y` and
    `ld_stores_mt`, either of which may be absent.
- `CONTEXT.md` gains **Y Store** and **MT Store**.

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

- **panukb-EUR-X-k15 holds X non-PAR only** (*taken by the orchestrator*, 29 November 2026, from
  the x-checks measurement, `docs/benchmark-output/opengwasdb_519_x_ld_checks.json`). Pan-UKB
  published chrX's non-PAR variants alone (I4's 791,246 rows), with no PAR, Y or MT, and nothing
  in the Store's provenance said so. The joined Store holds 783,987 X variants and none in
  PAR1 (10,001–2,781,479) or PAR2 (155,701,383–156,030,895).
  - EUR PAR LD comes from HGDP+1kGP EUR (R2), not from this Store.
  - A PAR row clumps `absent` against the Pan-UKB Store, never r = 0: all 336 PAR hits of
    OGS-00011's 5e-8 tier were `absent`.
  - The 1,263 non-PAR X hits of that tier that are `absent` are explained by Pan-UKB's list and
    the lift, row by row on the rows' own hg19 positions and alleles: 673 are in no row of it;
    545 are in a row the lift dropped (476 `allele_mismatch`, 69 `liftover_missing_or_ambiguous`);
    42 are at a position a Pan-UKB row lifted to, with other alleles; and 3 are at a Pan-UKB
    position, with other alleles. None is a variant Pan-UKB listed, the lift kept and the
    Store lacks. A first count, by inverting the chain, said 745 in no row; it could not invert
    a position outside every chain block, and the reviewer's recount corrected it.
  - OGS-00003 (GRCh38, as OGS-00011 is), whose X hits are 18.3% absent against OGS-00011's
    5.5% non-PAR, classifies the same way: of 3,219 absent non-PAR variants, 2,224 are in no
    Pan-UKB row, 887 in a row the lift dropped (693 `allele_mismatch`, 194
    `liftover_missing_or_ambiguous`), 96 at a lifted row's position and 12 at a Pan-UKB
    position, with other alleles; none lifted and kept. OGS-00005's 3 absent rows are in no row.
  - The Pan-UKB Stores refuse `opengwasdb clump`'s fixed kb 10,000 (`window_over_far`: far_bp
    is 8,032,456; ADR 0106 §2). It is a pre-existing limit of panukb-EUR-k15, a loud refusal,
    and no published Clumps group maps either Store. The JSON's kb 8,000 clumps are a
    measurement window, not `opengwasdb clump`'s.

## Decision

1. **D1: a male's one copy of non-PAR X is coded 0/2.** *Ruled by the owner.* It is written as a
   homozygote. This is what the phased v2 BCFs already hold: 0 male hets in 3.18 M male calls on
   the slice. r is computed on those dosages unchanged.

   What changes is what an allele is (`opengwasdb.ld.build.alleles`):
   - A one-copy sample's ALT count is its dosage / 2.
   - A record's allele total is the kept samples' copies.
   - The MAC filter and `a1_frequency` count over copies.

   A one-copy sample holding any dosage but 0 or 2 is refused, naming the record and the sample.
   A pgen made by `conversion.convert_x` (decision 3) holds no male non-PAR heterozygote: its
   site was dropped (the 1 December 2026 clarification under decision 3), so this refusal cannot
   fire for it. The one-copy refusal stays for a pgen made by any other route.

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
   - X conversion splits the PARs off and merges them back (`opengwasdb.ld.build.conversion.
     x_steps`), as opengwasdb-stores' panel materialisation does. plink2 refuses a chrX source
     holding PAR variants without `--split-par` (the final review's c1; this ADR first said X
     converts without it). So: convert with `--split-par hg38`; then
     `--set-invalid-haploid-missing` while the PARs are split off, so that only a male's
     heterozygote outside them is set missing (and then refused by the build, §7 of
     build-inputs); then `--merge-par`, which puts the PARs back on `X` with their X positions.
     plink2's hg38 bounds are `X_PARS` (`tests/ld/test_x_conversion.py`, real plink2).
   - On EUR's phased-v2 PAR1 BCF, 102,148 records went in and 102,148 variants on `X` came out,
     none relabelled, with 1,427,481 male PAR heterozygous calls kept. Record by record, the
     output's POS, REF and ALT equal the source's, in order: all 102,148, and all 123,394 for
     PAR1 with a non-PAR slice concatenated. A 1 Mb non-PAR slice
     (21,246 records) holds no male heterozygote, so nothing was set missing (#519 round 8).
   - The three phased v2 X BCFs (PAR1, non-PAR, PAR2) are concatenated in that order into one X
     fileset before conversion.
   - **Clarification, 1 December 2026 (owner ruling, #526 stage 1): a non-PAR X variant with any
     male heterozygous call among the kept samples is dropped during conversion, and each drop is
     recorded.** The first R2 EUR build refused 36 missing chrX genotypes: male HGDP01371 is
     heterozygous (`0|1`) at 36 non-PAR sites, which `--set-invalid-haploid-missing` made missing
     and build-inputs §7 refuses. Across the five unrelated keeps there are 143 such calls in 8
     males, each at a different site (EUR 36, AFR 13, EAS 94, AMR 0, SAS 0). So, as for Y and
     MT's complete-variant rule, the site goes and every sample stays on X; no genotype is
     invented. `convert_x` writes the dropped sites and the males that caused them, with the
     count, to `<fileset>.x-male-het.json`, and the last step carries `--exclude`, so an X
     fileset stamped before this rule is converted again. A male's PAR heterozygote is kept (the
     PARs are diploid), and a call missing in the source is neither dropped nor filled. The
     record is beside the fileset, and the build carries its `dropped` count, a hash of the sites
     and the samples they were found among into the Store's `variant_filters.ploidy.conversions`
     (the owner's ruling on the same day: a Store lacking sites without saying so is the silent
     error). A build from an X fileset with no drop record is refused.
     Non-PAR is the engine's (`X_PARS`, as this ADR defines the PARs), not plink2's split: plink2
     also treats X:1-10,000 and X:156,030,896 onward as PAR, so a male's heterozygote there is
     found by position and dropped too. Records are compared by row, since IDs may repeat; a
     dropped ID shared with a clean record stops the conversion.
   - **Clarification, 3 December 2026 (owner ruling, #526 / stores#575): in X conversion a
     record duplicated by CPRA ID is kept once when every copy is byte-identical, and every copy
     is dropped when any copy differs; both are recorded.** The AFR one-Store build refused
     `X:36494023:ACTT:A` twice in one Variant Set (build-inputs §6). The phased v2 X source
     holds four variants twice as identical record pairs (X:19598229:TTTTATTTATTTA:T,
     X:19598229:TTTTATTTATTTATTTATTTA:T, X:36494023:ACTT:A, X:36494024:CTTCT:C), which every
     panel's X fileset carried (EUR built only because they fall below its MAC floor); the
     autosome sources have none. X's first step now carries plink2 `--rm-dup exclude-mismatch
     list` on the `@:#:$r:$a` IDs, so it runs before the male-heterozygote step and a duplicate
     can no longer reach that step's shared-ID refusal (kept as a guard). The record is a
     sidecar, `<fileset>.x-duplicates.json` (`record.x_duplicates_record`): `XDrops` is a Store
     format type with exactly its keys, so carrying these counts in it would move
     `format_version`. The sidecar holds the kept-once and dropped IDs and their counts (zero
     of each when none); it does not reach the Store's provenance. An X fileset stamped before
     this is converted again, its first command having changed.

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
   - A **Y Store** is therefore its own store: chromosome Y alone, from the ancestry's males. It
     is an LD Store **or a Genotype Store** (decision 14); `clump` opens either through ogquery's
     `open`, and records its `kind` in `ld_stores_y`.
   - `opengwasdb clump` takes it per ancestry beside the ancestry's LD Store (`--ld-store-y
     ANCESTRY=PATH`). An Analysis's Y rows go to the Y Store at r2 = its t_far, every other row to
     the LD Store. A clump never crosses a chromosome, so the two never meet (store-format §18.1).
   - A Y Store is refused for an ancestry with no LD Store, when its ploidy record is not
     chromosomes `["Y"]` with no female, and when its `r_scale` is not its ancestry's LD Store's
     (an Analysis's r codes keep one scale).
   - The `clumps` attribute records it under `ld_stores_y`; `clumps.structure`, `clumps.greedy`
     and `clumps.reclump` (`validate --ld-store-y`) hold it. The key and its shape are *taken in
     implementation*. The step always writes it, `{}` when no Y Store was given.
   - **An absent `ld_stores_y` is valid** (*taken by the orchestrator*, 28 November 2026, as
     ogquery reads the key, optional): 15 published Stores (OGS-00006, 00009, 00011–00017,
     00024–00027, 00032 and 00033) carry Clumps from before #519, without it. It means the group
     was clumped with no Y Store, so its Y rows are absent, and `clumps.greedy` holds that no Y
     row of an ancestry without a recorded Y Store is clumped.
   - Until a Y Store is built, Y rows clump `absent`: the LD Store holds no Y.
   - **MT clumps the same way** (*taken by the orchestrator*, 29 November 2026). MT's keep is
     the unrelated keep less the samples with no chrM call (decision 13), another sample axis,
     so MT cannot sit in the ancestry's LD Store either. An **MT Store** holds chromosome MT
     alone, from that keep, of either sex. `opengwasdb clump --ld-store-mt ANCESTRY=PATH` takes
     it; the `clumps` attribute records it under `ld_stores_mt`, always written (`{}` when
     none) and optional when read; and the three rules hold it as they hold `ld_stores_y`
     (`validate --ld-store-mt`). It is refused for an ancestry with no LD Store, when its ploidy
     record is not chromosomes `["MT"]`, and when its `r_scale` is not its ancestry's LD
     Store's.
   - **One owner.** Y and MT are one code path parameterised by the chromosome
     (`opengwasdb.clumps.HaploidChromosome`): the opening, the judging (males-only for Y
     alone), the routing of rows, the attribute and the rules.
   - **A Y or MT row goes to its store alone** (*taken in implementation*). Without one it is
     marked absent and is not given to the LD Store, so the step agrees with `clumps.greedy`,
     which allows no clumped Y or MT row without its store. An `--ld-store` whose ploidy
     record names Y or MT is refused, naming the store, the chromosome and `--ld-store-y` or
     `--ld-store-mt`: its rows would otherwise go quietly absent where 0.29.0 clumped them
     (standards review of round 1). This changes no result for Y or MT: no LD Store holds Y or MT: all six under `/data/opengwasdb/ld-stores/` (the five HGDP+1kGP v2 Genotype Stores and panukb-EUR-k15) record `autosomes_only` true and hold chromosomes 1–22 alone (verified 29 November 2026).
   - A completion block of Y that spans one of Y's PARs is refused, as one across an X PAR
     boundary is (`ploidy.span_zone`).

6. **D5: PCs stay autosomal.** *Ruled by the owner.*
   - The PC Check scans the autosomes only.
   - The covariates chosen there are regressed out of every chromosome, X, Y and MT included.
   - **A Store of Y or MT alone borrows the main Store's check.** *Ruled by the owner, 29
     November 2026* (#519). Such a Store has no autosomal window, so the PC Check cannot run on
     it: a real EUR Y build stopped with "the PC Check found no 4 Mb window". Y and MT regress
     out the same autosomal PCs (k = 10). In place of running the check, a build of Y alone or
     MT alone is given the ancestry's main Store (`BuildInputs.
     pc_check_from`, `opengwasdb ld build --pc-check-from`) and records that Store's passed
     check, never a fresh result:
     - `adjustment.pc_check` is the main Store's record, `adjustment.covariates` the PCs it
       chose, read from this build's PC File, and `adjustment.pc_check_from` names the Store:
       its kind, panel, ancestry, `samples_sha256`, `format_version` and `provenance_sha256`.
     - The main Store's PC File SHA-256, `k_target`, `k_min` and ancestry must be this build's;
       each mismatch is refused, naming the field.
     - Refused as lenders: a Store that ran no check (k = 0, or an import), one whose recorded
       check did not pass (fewer than `k_min` PCs kept, or covariates not the first kept), and
       one whose check is itself borrowed. "Passed" is the PC Check's own rule
       (`pc_check.choose`), its one owner. Refused as borrowers: any build whose chromosomes
       are not exactly Y or exactly MT (X alone included, which the ruling does not name), and
       a build at k = 0.
     - `provenance.complete` holds `pc_check_from` to its shape, and to a check and a PC File
       beside it. The rule, the record's keys and the refusals are *taken in implementation*.

7. **D6: MAC floors.** *Ruled by the owner.*
   - Y and MT: `mac_min_haploid`, 10 by default.
   - Autosomes and X: `mac_min` (20 for LD Stores, as before; 50 in the completion panels).

8. **Provenance and the new rule; the format version stays.** The record and the rule are *taken
   in implementation*; keeping the format version is *taken by the orchestrator* (stage-2 review:
   the reviewer judged it defensible). A build holding X, Y or MT records:
   - `variant_filters.autosomes_only` false;
   - `variant_filters.ploidy`: the chromosomes, the sex counts, `male_x_coding` `"0/2"`, the PARs
     and `mac_min_haploid`. The sex counts are null, not 0, when the psam does not give every
     kept sample's sex: a build of MT needs none, and 0 would read as "no males".
   - for a fileset made by the Y or MT conversion (decision 13), `variant_filters.ploidy.
     conversions`: its counts and hashes by the pgen's name. A Y or MT fileset with no
     conversion record is refused, naming the file: made any other way, it carries no record of
     the owner's rule or its drops. A fileset converted for other samples than the build keeps
     is refused.

   `opengwasdb.ld.format` re-exports `ogquery.ld.format.Ploidy`, which defines the
   shared fields used by `provenance.ploidy` and clumping. The builder uses
   `BuildPloidy`, which extends that type with the optional `conversions` record.

   `provenance.ploidy` holds the record to what the store holds. It is the rule that names an X
   counted by diploid arithmetic, which passes every other rule. Holding X, Y or MT is **not** an
   LD Store format version change. No array's dtype, encoding or meaning moves (ld-store §13), and
   the format always named `X`, `Y` and `MT`. A builder before #519 could not write X.

9. **D4: blocks for completion panels.** *Ruled by the owner.*
   - About 85 non-PAR X blocks, cut from the HapMap2 map that Eagle ships with X
     (`reference/genetic-map/eagle-hapmap2-hg38/original/genetic_map_hg38_withX.txt.gz`; the
     derived `HapMap2.tsv.gz` and pyrho have no X). One set serves every ancestry.
   - One block each for PAR1, PAR2, Y and MT. *(Amended for PAR1, issue #428: 16 blocks. See the
     amendment below.)*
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

    **How X reaches a Store Release** (*the owner chose option B*, 29 November 2026, from the
    costing in #519's MT report). The importer cannot append X to panukb-EUR-k15's import, whose
    work directory is gone. So X is imported alone (`variants-X.tsv.bgz`, its 2,714 parts) and
    joined, by `opengwasdb ld import --join-onto`, onto the published autosomes, read only and
    by hard links, into a new Store at a new path (build-inputs §12). X is written at the
    autosomes' far_bp, 8,032,456, not its own radius. The mechanism, its refusals and the merged
    provenance are *taken in implementation*. The join owns the rule for whether two stores
    match (`joining.shared_problem`, `joining.source_problem`): the import asks it of the
    published Store before planning, so a mismatch, a `variant_filters` sub-field included, is
    refused with its field and both values before X is read. The join makes its directories new
    and writable and never copies a mode: the published Store's directories are read-only, and
    its files, shared inodes, are never `chmod`-ed. The real import and join are gated on the owner's
    approval. A Store clumped against panukb-EUR-k15 is clumped again against the new one,
    whose `provenance_sha256` differs.

12. **D2: MT is hard calls from the gnomAD v3.1.2 HGDP+1kGP callset's sparse MatrixTable.**
    *Ruled by the owner*, except the depth floor, which is *taken by the orchestrator; the owner
    may veto it*.
    - The first ruling named the dense MatrixTable, but **its chrM partition holds no chrM rows**:
      its last partition's bound ends at chrM:16,556, yet its 13,028 rows are all chrY. The owner
      then ruled the sparse MatrixTable of the same callset (I3), which holds chrM in local-allele
      gVCF form: 9,106 rows, 5,746 biallelic after `sparse_split_multi`.
    - `scripts/ld/export_mt_dense_vcf.py` (Hail) densifies it to a VCF of `GT`, `AD` and `DP`;
      `opengwasdb ld mt-calls` (`opengwasdb.ld.build.mt_calls`) makes the haploid calls, and
      records the samples with no call at any record (`samples_without_any_call`). A record
      whose FORMAT lacks `GT`, `AD` or `DP` is refused, naming it, never read as missing.
    - ALT where the alt-read fraction is ≥ 0.95, REF where it is ≤ 0.05 (the ruling), at depth ≥ 10
      (the floor). A reference block of depth ≥ 10 is REF. A heteroplasmic entry, one below the
      floor and one with no reads are missing.
    - On the whole callset (4,151 samples × 5,746 records): 127,254 ALT, 63,307 REF by fraction,
      18,064,196 REF by reference block, 6,371 heteroplasmic, 5,590,518 with no reads. **The depth
      floor drops 0 calls.**
    - **949 samples have no chrM call at all** (828 HGDP, 111 `LP6005441`, 9 `SS6`, 1 `CHMI`). The
      unrelated keeps hold 97 of them in AFR, 0 in AMR, 227 in EAS, 151 in EUR and 176 in SAS.

13. **Y and MT keep complete variants only, by the owner's rules.** *Ruled by the owner*; the Y
    rule's universe and order were clarified by the orchestrator from its measurement's review.
    No value is ever filled in.
    - **Y**, from the unphased chrY VCF (I1): the ancestry's unrelated males (SEX 1; a kept
      sample of unknown sex is refused), converted with `--update-sex` and
      `--set-invalid-haploid-missing`, so a heterozygous male call is missing. Then, in this
      order:
      1. the universe: PASS sites with MAC ≥ 10 across all those males, MAC being the minor
         haploid count over the males called;
      2. sites missing in more than **5%** of those males are dropped;
      3. males missing more than **2%** of the *remaining* sites are dropped;
      4. complete variants only (`--geno 0`) with MAC ≥ 10 over the males kept.

      Every male misses 7–50% of the universe (median about 11%), so `--geno 0` alone keeps
      AFR 485, AMR 661, EAS 60, EUR 183 and SAS 16 variants, and cutting males first (plink2's
      `--mind` before `--geno`) keeps no EUR male. With the rule: AFR 981, AMR 894, EAS 1,515,
      EUR 905 and SAS 1,157 complete variants; males dropped AMR 2%, AFR 18%, EUR 21%, EAS 33%,
      SAS 33% (`benchmarks/benchmark_519_y_missingness.py`, measured at commit `d849c7e3`). The
      conversion reproduces EUR: 174,509 PASS records, 5,708 in the universe, 2,208 sites cut,
      69 of 333 males cut, 2,165 incomplete, 430 below MAC 10, **905 variants from 264 males**.
    - **MT**, from the hard calls (decision 12): the ancestry's unrelated keep **less the
      samples with no chrM call** (`samples_without_any_call`), then complete variants only with
      MAC ≥ 10. Without that keep, `--geno 0` drops every MT variant in AFR, EAS, EUR and SAS.
      With it: AFR 227, AMR 107, EAS 128, EUR 94 (514 samples; reproduced by the conversion) and
      SAS 167.
    - **One owner**, *taken in implementation*: `opengwasdb.ld.build.haploid`, run as
      `opengwasdb ld convert Y|MT`, which opengwasdb-stores' panel materialisation and
      `scripts/ld/build_hgdp1kgp.py` both call. plink2 converts every record, the rule is
      applied to its calls in numpy (allele copies by `alleles.counts`), and a second plink2
      pass writes the kept variants and samples with `--geno 0 --mac 10` again; plink2 must keep
      exactly what the rule kept, or the conversion stops. The plink2 command and the stamps are
      `opengwasdb.ld.build.conversion`'s, moved there from the recipe scripts. A fileset is
      reused only when its stamp holds today's inputs: the commands, source, keep, plink2 version,
      the rule with its thresholds (5%, 2%, MAC 10) and step order, the engine's version, and Y's
      sex file or MT's `samples_without_any_call`; any change forces a re-conversion.
    - **Recorded:** the effective keep (`<prefix>.keep`, which the Y or MT Store is built with)
      and every step's drops (the records not PASS and those below the universe's MAC by count;
      sites cut, males cut by IID, incomplete and below-MAC variants by ID; MT's uncovered
      samples by IID) in `<prefix>.conversion.json`. Its counts and hashes, never an IID, reach
      the built Store's provenance (decision 8).

14. **HGDP+1kGP's X, Y and MT references ship as Genotype Stores.** *Taken by the orchestrator*
    (28 November 2026). og-dev-hub ADR 0006 retired the HGDP+1kGP LD Stores, so these
    references are Genotype Stores (ADR 0100), built by `opengwasdb ld build --genotypes` from the
    same filesets and the same provenance (`variant_filters.ploidy` included). Pan-UKB EUR's chrX
    is an LD Store, imported (decision 11).
    - A Y Store is therefore an LD Store or a Genotype Store holding Y from males (decision 5).
      `--ld-store-y` takes either, and the Y Store's refusals are the same for both.
    - `tests/ld/test_clump_y.py` clumps Y against a males-only Genotype Store through
      `_clump_slice`, as `LDStore.clump` on it directly gives.
    - The builds themselves are opengwasdb-stores' (R2).

15. **Where a completion panel's Y and MT come from, and which panels get them.** *Taken by the
    orchestrator* (29 November 2026). These rulings are applied in opengwasdb-stores, not this
    package.
    - A completion panel's Y and MT are converted (decision 13) from the run's own unrelated
      keep (`ogld/keep`).
    - The AMR panel gets Y and MT, as the other four do.

## Amendment: PAR1 is 16 blocks (issue #428)

**What decision 9 missed.** One block for PAR1 gives a block of 11,003–18,164 panel rows, 2.77 Mb
of high recombination, larger than any autosomal block. In all five completion panels (AFR, AMR,
EAS and SAS from #428, EUR from #539) PAR1 had the highest components/n of any block, 0.91–0.94,
against at most 0.88 on the autosomes and 0.24–0.50 for the median non-PAR X block. Completion
could not use it:

- **Calibration** (genotype-held-out, production `complete_block_for_analysis` at min_cor 0.7, 20
  replicates): the gate passed **0–15%** of whole-PAR1 replicates, 0% in AFR. Each ancestry's 20
  autosomal blocks passed 93–99%.
- **Real data:** the AFR test completion refused PAR1 for all 9 observing Analyses. The EAS test
  completion accepted it for 10 of 30 and wrote 117,422 PAR1 cells, at held-out median r **0.397**.

**The owner's decision (6 December 2026).** "Split PAR1 into 16 pieces", with "one boundary set for
every panel", frozen in the regions file, and all five panels regenerated in full. So:

- **PAR1 is 16 contiguous blocks**, cut at equal counts of the union of the five panels' PAR1 row
  positions (20,832). They give 564–1,220 rows a block in each panel. The blocks do not share
  boundary positions: each starts one past the previous block's end.
  - The boundaries are frozen, not derived. opengwasdb-stores
    `tools/ld-panel/make_non_autosomal_regions.py` writes them as `PAR1_BLOCKS`.
  - They do not come from the HapMap2 map, which has no PAR1 point below 233 kb and is nearly flat
    over PAR1's densest stretch. Cut from the map, PAR1 left one weak block, at r 0.69–0.86.
- **The regions file** `ld_regions_non_autosomal_hg38.tsv` goes from 89 blocks (sha256
  `1ad80ecf…`) to 104 (`79009f45…`). Every non-PAR1 row is unchanged.
- **PAR2, Y and MT stay one block each.** PAR2 calibrated at 100% gate pass and r 0.96–0.99 whole.
- **A PAR1 block still lies in one ploidy zone**, as decision 9's PAR-boundary refusal requires.

**The evidence** (issue #428, the owner-ruling comment of 6 December 2026, from the epic #526
PAR1 split experiment):
- **Calibration of the 16 blocks:** gate pass **97–100%** in all five ancestries.
  - Median held-out r: EUR 0.938, AFR 0.863, AMR 0.922, EAS 0.946 and SAS 0.932, against the
    ancestries' autosomal references of 0.951, 0.864, 0.930, 0.925 and 0.947.
  - Every block's median r is at least 0.776. Components/n is 0.42–0.67.
- **Real data:** an EAS X-only panel with the split, on the same 30 Analyses.
  - Held-out r rose from 0.397 to 0.577, and the gate pass rate from 0.507 to 0.859.
  - The one densely observed Analysis scored 0.862, against 0.846 on its own chr22.

**Rejected:**
- **8 or 12 blocks.** Weaker: the worst block scored 0.67 in AFR at 8, and 0.75 at 12.
- **24 blocks.** Its blocks (358–818 rows) are smaller than any autosomal block. The calibration
  also flatters small blocks, because it never puts a signal's LD partners across a cut.
- **Per-ancestry boundaries.** No better (0.858–0.948), and the pipeline uses one shared file.
- **Refusing PAR1 in completion.** It loses every PAR1 fill, while real Stores observe PAR1.

**Costs.**
- Every panel generated from the old file records its sha256 in `rules.regions`, so every
  panel's digest changes, and all five are regenerated in full. The generator has no block reuse.
- A completion run against an old digest must be rerun to record the new one.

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
  gains `--mac-min-haploid`, both public API changes. `BuildInputs` gains `pc_check_from` and
  the CLI `--pc-check-from` (decision 6), additions: a Y or MT build at k > 0 that was refused
  for want of a window now runs given the main Store. `scripts/ld/build_hgdp1kgp.py` converts X,
  Y and MT, Y and MT through `opengwasdb.ld.build.haploid`.
- **Public API changes approved by the owner (28 November 2026, stage 3b):**
  `variant_set(filesets, settings, samples: alleles.Sexes)`, whose samples argument carries the
  kept samples' sex in place of a count, and `variant_filters(mac_min, info_min, ploidy)`, whose
  `ploidy` is now typed `Ploidy`. `alleles.counts` takes missing dosages.
- **New CLI subcommands:** `opengwasdb ld convert Y|MT` and `opengwasdb ld mt-calls` (decision 13).
  This is a CLI surface change for opengwasdb-stores' documentation too.
- The Pan-UKB importer reads X (`importing/lift.py`) and records its ploidy. `ImportInputs`
  gains `join_onto` and `opengwasdb ld import` gains `--join-onto` (decision 11), additions;
  `StoreWriter.join` accepts a closed store of several chromosomes and names the field of any
  mismatch.
- `opengwasdb clump` and `validate` gain `--ld-store-y` and `--ld-store-mt`; the `clumps`
  attribute gains `ld_stores_y` and `ld_stores_mt` (store-format §18.1). 15 published Stores
  carry Clumps without them; they stay valid (decision 5), so no release is affected.
  `opengwasdb clump`'s JSON output gains `ld_stores_y` and `ld_stores_mt`, a CLI output change
  for opengwasdb-stores' documentation. `compute_clumps`, `write_clumps` and `group_attribute`
  require `mt_stores` as they require `y_stores`.
- Remaining, each needing the owner's approval with its cost:
  - the X/PAR/Y/MT blocks generator and the opengwasdb-stores `tools/ld-panel/` changes (sex into
    membership, `--update-sex`, PAR on X, per-copy EAF and MAC, X/Y/MT regions, `int(chrom)`
    fixes);
  - the engine's ogquery pin (`<0.6`), which knows neither `ploidy` nor `ld_stores_mt`. It moves
    with epic #508's run (0.6.0 is #508's breaking index-space release), to a release with both:
    `VariantFilters.ploidy` shipped in ogquery v0.7.0, `ld_stores_mt` (ogquery#26) in v0.9.0;
  - the opengwasdb-stores docs and recipes for `clump --ld-store-mt`, `ld build --pc-check-from`
    and `ld import --join-onto`;
  - the R1–R3 builds: the conversions, reference panels and LD, Genotype, Y and MT Store builds
    (R1, R2; Y and MT borrowing the published EUR main Store's check), and the Pan-UKB X import
    and join (R3, its runbook owner-gated);
  - after the join, re-clumping every Store clumped against panukb-EUR-k15, whose
    `provenance_sha256` the joined Store does not share;
  - the real-data checks, such as clumping and proxies on X, Y and MT, and completion's held-out
    z, once the panels are built.

  None is a format version change.
