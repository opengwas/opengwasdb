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
  - **API additions.**
    - `BuildInputs` gains `mac_min_haploid`, 10 by default, the MAC floor on Y and MT.
    - `opengwasdb ld build` gains `--mac-min-haploid`.
    - `alleles.counts` takes missing dosages (NaN): a missing one is left out of both the ALT
      count and the allele total.
    - The incompatible changes (`variant_set`, `variant_filters`, the clumps functions'
      `y_stores`) are in this issue's `breaking` note.
  - **New CLI subcommands.**
    - `opengwasdb ld convert Y|MT --source --keep --out --panel [--sex] [--plink2] [--threads]
      [--memory]` converts Y or MT to a pgen fileset of complete variants by the owner's rules,
      writing the effective keep (`OUT.keep`) and what each step dropped
      (`OUT.conversion.json`), and printing the counts. A fileset is converted again whenever
      its stamp's inputs change: the commands, source, keep, plink2 version, the rule's
      thresholds and step order, the engine's version, and the sex file or MT's uncovered
      samples. A `--plink2` that is not an executable file is refused (exit 2).
      - **Y**: the keep file's males (a kept sample of unknown sex is refused); the PASS sites
        with MAC ≥ 10 across them; sites missing in more than 5% of those males dropped; then
        males missing more than 2% of the remaining sites; then complete variants with MAC ≥ 10
        over the males kept. EUR: 264 of 333 males, 905 variants.
      - **MT**: the keep file less the samples with no chrM call, then complete variants with
        MAC ≥ 10. EUR: 514 samples, 94 variants.
    - `opengwasdb ld mt-calls --dense --out` makes MT's haploid hard calls from the sparse
      MatrixTable's reads; a record whose FORMAT lacks `GT`, `AD` or `DP` is refused, naming it.
      The same input gives the same bytes (the gzip header holds mtime 0 and no file name), so
      a later `ld convert MT` reuses its fileset.
  - **Provenance and validation.**
    - A store holding X, Y or MT records `variant_filters.autosomes_only` false and a
      `variant_filters.ploidy` object.
    - A new validation rule, `provenance.ploidy`, holds that record to the chromosomes the store
      holds.
    - A build from a converted Y or MT fileset records the conversion's counts, its effective
      keep's SHA-256 and its samples' hash under `variant_filters.ploidy.conversions`. A Y or MT
      fileset with no conversion record is refused, naming the file, and so is a fileset
      converted for other samples than the build keeps.
    - A store whose psam gives no sex (an MT build, which needs none) records `males` and
      `females` null, not 0.
    - The LD Store format version is unchanged.
  - **Pan-UKB import.** The importer now reads chrX. A variant that lifts into a GRCh38 PAR is
    lost and counted under `liftover_into_par`.
  - **Completion.** A completion now refuses a panel block whose extent crosses a PAR boundary.
  - **Clumping Y.** `opengwasdb clump --ld-store-y ANCESTRY=PATH` clumps an Analysis's Y rows
    against its ancestry's Y Store, a males-only LD Store or Genotype Store of Y (HGDP+1kGP's
    are Genotype Stores); every other row still goes to
    `--ld-store`. The `clumps` attribute records it under `ld_stores_y` (`{}` when none is given),
    and `opengwasdb validate --ld-store-y` re-clumps with it. Without a Y Store, Y rows are
    marked absent, as before. A `clumps` attribute without `ld_stores_y`, as the 15 published
    Stores clumped before this change have, is valid: their Y rows are absent, which
    `clumps.greedy` checks.
  - **Ploidy zones.** A Y span that holds one of Y's PARs is refused, as a span across an X PAR
    boundary is.
  - **Scripts.**
    - `scripts/ld/build_hgdp1kgp.py` converts X from phased v2's PAR1, non-PAR and PAR2 BCFs,
      concatenated, with `--update-sex`, by `opengwasdb.ld.build.conversion.convert_x`: plink2
      refuses a chrX source holding PAR variants without `--split-par`, so the PARs are split
      off (`--split-par hg38`), a male's heterozygote outside them is set missing, and they are
      merged back onto X (`--merge-par`). On EUR's PAR1 BCF all 102,148 records stay on X, and
      its males' PAR heterozygotes are kept.
    - The new `scripts/ld/make_sex_file.py` writes that sex file from gnomAD's sex karyotype.
    - `scripts/ld/build_hgdp1kgp.py convert` also converts Y and MT, through
      `opengwasdb.ld.build.haploid`, the conversion's one owner; it gains `--chrom`.
    - The plink2 conversion command, running plink2 and the stamps moved from
      `scripts/ld/test_panel/tools.py` into `opengwasdb.ld.build.conversion`; a failed plink2
      now raises `ToolFailed` (exit 2 from the CLI). A source whose `.complete` is not ADR 0088's
      JSON is hashed rather than refused with a JSON error.
