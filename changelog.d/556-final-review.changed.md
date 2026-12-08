- **Query output carries `r2_pred` and `effective_n` on a 0.4.0 Reference-Completed
  release (epic #556, spec §19).** `query-analysis`, `query-phewas`, `query-range-phewas`,
  `query-lookup` and `query-top-hits` add both to every row, on Dense, Ragged and Hybrid
  alike: the decoded score and `sample_size × code / 254` on an imputed row. Under
  `--format json` they are two keys, `null` on any other row; the resolved TSV adds them
  as columns just before `association_status`, which stays the last column (after `n`
  where the release has one: `… eaf [n] r2_pred effective_n association_status`), `.` on
  any other row. ogquery answered both; the CLI dropped them. A release before 0.4.0, and
  an Observed-Only 0.4.0 one, prints neither, and its TSV is byte-unchanged.
