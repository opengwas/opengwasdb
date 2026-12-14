Every builder and the sample-size repair refuse an N column whose largest N is under 1% of
the Analysis's `sample_size` (a count of studies, as GCST011071–011086's `n` holds), naming
the Analysis, its largest N and its `sample_size`, unless the manifest's
`sample_size_column_exclusion_reason` says the column is not a sample size. `validate`'s
new `sample_size.largest_n` rule fails a release already written with such a column.

A 0.4.0 Reference Completion (Dense, Hybrid, Ragged) scales an Analysis that keeps
per-variant N to the largest N it stores, not to its `sample_size` (`reference_n`, from
which the fit's `z̃`, the imputed beta and SE, and `effective_n` follow); every other
Analysis completes as before. The completed `analyses.tsv` records each completed
Analysis's reference N in a new column, `completion_reference_n`, which ogquery states
`effective_n` from. The CPRA checkpoint format moves from 8 to 9, so a checkpoint started
before is refused by name and the completion restarts.
