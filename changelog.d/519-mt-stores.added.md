- **MT clumps against an MT Store of its own, as Y does (issue #519, ADR 0109 decision 5).**
  MT is built from its own keep (the unrelated keep less the samples with no chrM call), so it
  cannot sit in an ancestry's LD Store. `opengwasdb clump --ld-store-mt ANCESTRY=PATH` gives an
  ancestry an MT Store, an LD Store or Genotype Store of chromosome MT alone, of either sex; its
  Analyses' MT rows are clumped against it, every other row still against `--ld-store`. The
  `clumps` attribute records it under `ld_stores_mt` (always written, `{}` when none is given;
  optional when read), and `opengwasdb validate --ld-store-mt` re-clumps with it. An MT Store is
  refused for an ancestry with no `--ld-store`, when its ploidy record is not chromosomes
  `["MT"]`, and when its `r_scale` is not its ancestry's LD Store's. Without one, MT rows are
  marked absent, and `clumps.greedy` fails a group that clumps an MT row with no MT Store
  recorded. Y and MT share one code path (`opengwasdb.clumps.HaploidChromosome`,
  `open_haploid_ld_stores`); `--ld-store-y`, `ld_stores_y` and `open_y_ld_stores` are
  unchanged.
