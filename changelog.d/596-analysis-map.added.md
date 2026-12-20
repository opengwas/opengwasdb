- **`opengwasdb info --format json --analysis-map` prints `analysis_map`: each Analysis's
  `analysis_id` and `analysis_index`, in `analysis_index` order (#596,
  opengwas/opengwasdb-stores#626).** It lets the registry check public ids against physical
  Analysis positions, a renumbering splice's included, without reading `analyses.tsv`
  itself. The order is the physical one whatever the table's row order; ids are printed as
  written, indices as integers. It reads the table `n_analyses` already counts and nothing
  more. A table whose `analysis_index` values are not exactly `0..n-1`, or whose
  `analysis_id`s repeat or are blank, whose header names either column twice, or that holds
  no Analysis, is refused by name, exit 1,
  nothing on stdout, with or without `--content-digest`. The flag is opt-in and refused
  without `--format json`; `info` without it is unchanged.
