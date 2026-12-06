- **Each chromosome's own Store records its own `variant_filters` in `ld import` and
  `ld convert-legacy` (#532).** In an import or conversion holding X beside the autosomes, every
  chromosome's Store was finished with the whole genome's filters: `autosomes_only` false and
  X's `ploidy`. `provenance.ploidy` (ld-store §12) refused each autosome after its rows were
  written. The 3 December 2026 conversion lost 10 h this way, on chromosome 4. Now each
  chromosome's Store records the filters over itself alone, and the joined Store records the
  genome's, as the join expects (ADR 0109). An import of the autosomes alone, or of X alone, is
  unchanged.
