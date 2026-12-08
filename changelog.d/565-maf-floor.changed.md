- **A 0.4.0 Reference Completion imputes no target rarer than the Analysis's own
  observed associations (#565, epic #556).** The owner ruled on 7 Dec 2026, after #563
  found that 84.7% of OGS-00027's (eQTLGen's) imputed cells on the composite EUR panel sat
  at panel MAF below 1%, where eQTLGen publishes nothing and no held-out calibration can
  reach (the nearest proxy covered 0.843 with a beta slope of 0.516). Each Analysis's
  **observed MAF floor** is the smallest `min(f, 1 − f)` over its observed associations
  with a usable frequency, a Hybrid's over both its components. A target whose panel MAF
  is below it is skipped in Dense, Ragged and a Hybrid's Dense Component: no cell, no row,
  no score, and no failed imputation (a Dense manifest's `n_missing_imputation_failed`
  excludes it, and so does the one a Hybrid splice restates); a target at the floor is
  kept, and a missing row a Ragged source stored at a skipped one is carried as it stands.
  A Hybrid's `crossover_overwritten` gains `n_below_floor`, the skipped cells its crossover
  overwrote. A Hybrid splice that drops an Analysis no longer takes its fills left out for
  their SE off its failures twice, which restated `n_missing_imputation_failed` too low. An Analysis with no usable frequency is refused,
  by name (`ObservedMafFloorMissing`), where it would receive fills. `analyses.tsv` gains
  `completion_observed_maf_floor` and `completion_n_below_floor_total` after
  `completion_n_missing_total` (the total counting each skipped target once),
  `index.sqlite`'s `completion_quality` gains `n_below_floor` (each block's skips, as
  attempts), and the `complete-dense`, `complete-ragged` and `complete-hybrid` JSON
  summaries gain `n_below_floor` (absent from a 0.3 completion's, which is unchanged). A 0.4.0 checkpoint binds
  the floors (`analysis_observed_maf_floors`); a resume whose floors changed, or whose
  checkpoint records none, is refused, so a 0.4.0 completion begun before this version
  restarts; a 0.3 checkpoint is unchanged and resumes as before. An interrupted 0.4.0 Hybrid
  is resumed with `complete-hybrid-resume` (#569), which binds the floors of the whole
  Analysis, Overflow included. `validate` fails an imputed cell below its Analysis's recorded floor, or
  imputed cells beside a blank floor (`completion.below_floor`), an imputed cell with no
  EAF (`completion.imputed_eaf`), a Dense record counting a skip as a failure
  (`completion.failed_total`), a skip total its quality rows cannot hold
  (`completion.below_floor_total`), and a 0.4.0 `completion_quality` without
  `n_below_floor` (`completion.quality_table`). A 0.3 completion is unchanged. Spec §7a, §12, §12.1, §12.2
  and §20.0; ADR 0116 decision 4 amended. There is still no `r2_pred` threshold.
