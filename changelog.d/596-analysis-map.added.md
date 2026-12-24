- **`opengwasdb info --format json --analysis-map` prints `analysis_map`: each Analysis's
  `analysis_id` and `analysis_index`, in `analysis_index` order (#596,
  opengwas/opengwasdb-stores#626).** It lets the registry check public ids against physical
  Analysis positions, a renumbering splice's included, without reading `analyses.tsv`
  itself. The order is the physical one whatever the table's row order; ids are printed as
  written, indices as integers. It reads the table `n_analyses` already counts and opens no
  file `info` does not already open. A table is refused by name, exit 1, nothing on stdout,
  with or without `--content-digest`, when its `analysis_index` values are not exactly
  `0..n-1`; its `analysis_id`s repeat or are blank; its header names either column twice;
  a record is cut short (fewer cells than the header, as a copy interrupted inside the
  last id leaves); it holds no Analysis; it is not UTF-8 text (a copy cut inside a
  multi-byte id); or it holds other than the count the manifest records apart from it: on
  a spliced release the `n_analyses_after` its last lineage entry records, otherwise the
  builder's `provenance.n_analyses`. A manifest that records neither has no map. The flag
  is opt-in and refused without `--format json`; `info` without it is unchanged.
