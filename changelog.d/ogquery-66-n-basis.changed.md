- **The query commands write `n_basis` beside `n` for a Dense or Hybrid release that keeps
  per-variant N (opengwas/ogquery#66, ADR 0117).** As TSV, `n_basis` is the column after
  `n`, before `r2_pred`, `effective_n` and `association_status`; as JSON, each row adds an
  `n_basis` key. It says where the row's `n` came from: `stored` (the release's per-variant
  N), `analysis_level` (an Analysis whose `sample_size_scope` is `analysis_level`, carrying
  its `sample_size`) or `fallback` (a `variant_level` Analysis with no N stored for the row,
  carrying its `sample_size`). An `n` that is not a whole count, a non-whole `sample_size`,
  is written as it is in JSON instead of rounded down to an integer. A Ragged release's `n`
  and a release without N are written as before.
