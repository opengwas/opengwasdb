- **`--format json` query output carries `r2_pred` and `effective_n` on a 0.4.0
  Reference-Completed release (epic #556, spec §19).** `query-analysis`, `query-phewas`,
  `query-range-phewas`, `query-lookup` and `query-top-hits` add both keys to every row, on
  Dense, Ragged and Hybrid alike: the decoded score and `sample_size × code / 254` on an
  imputed row, `null` on any other. ogquery answered both; the CLI dropped them. A release
  before 0.4.0, and an Observed-Only 0.4.0 one, prints neither key. The resolved TSV output
  is unchanged.
