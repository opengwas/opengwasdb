A 0.4.0 Hybrid Store Release keeps its sources' per-variant N (ADR 0117, #586).
`build-hybrid` judges each Analysis's N once over both components, so an Analysis whose
Dense N is one figure and whose Overflow N another is `variant_level`; it keeps the N of
its Dense rows as a column of the Dense Component's `n` grid and of its Overflow rows in
the root's `n` plane, through liftover, duplicate collapse, Admission and the
off-reference fold. The Dense Component declares `encoding.n_grid`, the root
`encoding.n`, and `ogdb validate` checks the pair. `analyses.tsv` now reads
`analysis_level` where `sample_size_scope` was blank. A 0.3-series Hybrid, or an
Increment, whose Analyses would keep N is refused rather than dropping them.
