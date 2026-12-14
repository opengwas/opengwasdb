Every builder and the sample-size repair refuse an N column whose largest N is under 1% of
the Analysis's `sample_size` (a count of studies, as GCST011071–011086's `n` holds), naming
the Analysis, its largest N and its `sample_size`, unless the manifest's
`sample_size_column_exclusion_reason` says the column is not a sample size. `validate`'s
new `sample_size.largest_n` rule fails a release already written with such a column.
