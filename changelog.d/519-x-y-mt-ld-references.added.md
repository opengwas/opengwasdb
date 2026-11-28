- **LD Stores build X, Y and MT, with their ploidy (issue #519, ADR 0109).**
  - **What builds.** `opengwasdb ld build` now builds X, including its pseudoautosomal regions
    (PARs), Y and MT. It no longer refuses every record off chromosomes 1–22.
  - **How alleles are counted.** A male's one copy of non-PAR X is coded 0/2. The MAC filter and
    `a1_frequency` count allele copies, so a male counts once. r is unchanged.
  - **Measurement behind the 0/2 coding.** On 665 EUR samples and 2.95 M pairs, males coded 0/1
    instead shift r by +0.087 on average (q99 |Δr| 0.42).
  - **What the build needs.**
    - Sex: the psam's `SEX` column. A missing sex on X is refused.
    - Y: a males-only keep file. A female in the keep file is refused.
    - Hemizygous calls: a heterozygous call in a one-copy sample is refused, naming the record
      and the sample.
    - PAR labels: a PAR variant stays on `X`. `XY`, `PAR1`, `PAR2` and plink's numeric `25` are
      refused.
  - **PC Check.** It scans the autosomes only.
  - **API changes.**
    - `BuildInputs` gains `mac_min_haploid`, 10 by default, the MAC floor on Y and MT.
    - `opengwasdb ld build` gains `--mac-min-haploid`.
  - **Provenance and validation.**
    - A store holding X, Y or MT records `variant_filters.autosomes_only` false and a
      `variant_filters.ploidy` object.
    - A new validation rule, `provenance.ploidy`, holds that record to the chromosomes the store
      holds.
    - The LD Store format version is unchanged.
  - **Pan-UKB import.** The importer now reads chrX. A variant that lifts into a GRCh38 PAR is
    lost and counted under `liftover_into_par`.
  - **Completion.** A completion now refuses a panel block whose extent crosses a PAR boundary.
  - **Clumping Y.** `opengwasdb clump --ld-store-y ANCESTRY=PATH` clumps an Analysis's Y rows
    against its ancestry's Y Store, a males-only LD Store of Y; every other row still goes to
    `--ld-store`. The `clumps` attribute records it under `ld_stores_y` (`{}` when none is given),
    and `opengwasdb validate --ld-store-y` re-clumps with it. Without a Y Store, Y rows are
    marked absent, as before.
  - **Scripts.**
    - `scripts/ld/build_hgdp1kgp.py` converts X from phased v2's PAR1, non-PAR and PAR2 BCFs,
      concatenated, with `--update-sex`.
    - The new `scripts/ld/make_sex_file.py` writes that sex file from gnomAD's sex karyotype.
    - The new `scripts/ld/convert_y_mt.py` converts Y (a panel's males, from gnomAD's unphased
      chrY VCF) and MT (haploid hard calls from the sparse MatrixTable's reads, exported by
      `scripts/ld/export_mt_dense_vcf.py`) to complete variants only, plink2 `--geno 0`, and
      records the variants it dropped and their count in `<prefix>.dropped.json`.
