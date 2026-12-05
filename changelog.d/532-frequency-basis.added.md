- **A 0.3.0 Pan-UKB LD Store records its frequency basis (#532, for #539).** The owner ruled on
  2 Dec 2026 that both `opengwasdb ld import` and `opengwasdb ld convert-legacy` record it. Each
  writes `frequency` into the Store's `source.description`. The record holds Pan-UKB's basis,
  `dosage_mean_over_2n`: mean dosage / 2, with a male's non-PAR X coded 0/2, so it counts twice.
  It also holds n = 420,542 (`panel.n`) and the producer code's URL and commit. A reader can bound
  X's minor allele count from it. `opengwasdb ld validate` (`provenance.complete`) refuses a 0.3.0
  `ld_matrix` Store that lacks it, names an unknown basis, or gives another n (ld-store §7, §12).
