A 0.4.0 Hybrid Store Release keeps its sources' per-variant N (ADR 0117, #586).
`build-hybrid` judges each Analysis's N once over both components, so an Analysis whose
Dense N is one figure and whose Overflow N another is `variant_level`; it keeps the N of
its Dense rows as a column of the Dense Component's `n` grid and of its Overflow rows in
the root's `n` plane, through liftover, duplicate collapse, Admission and the
off-reference fold. The Dense Component declares `encoding.n_grid`, the root
`encoding.n`, and `ogdb validate` checks the pair. `analyses.tsv` now reads
`analysis_level` where `sample_size_scope` was blank. A 0.3-series Hybrid whose Analyses
would keep N is refused rather than dropping them; an Increment (`build-hybrid
--increment-of`) keeps its own Analyses' N, as #587 describes.

A 0.4.0 `build-ragged-ssf` release keeps the same N by the same rules: each `variant_level`
Analysis's rows' N in the `n` plane (`encoding.n`), its first row's where a site's rows
collapse; every other Analysis's cells hold the missing code, and a release with no varying N
declares no plane. Its `analyses.tsv` reads `analysis_level` where `sample_size_scope` was
blank, and its manifest honours `sample_size_column_exclusion_reason`.

`complete-dense`, `complete-hybrid` and `splice-release` take a release that keeps per-variant N
and keep its N in what they write (#587): a completion fits each tag at its stored N, and a
splice carries each kept and added Analysis's N.

A `build-hybrid --checkpoint` record is now format 13: it inventories each column's spilled N, so a
resume refuses a checkpoint that lost one, by name, and refuses a format-12 checkpoint, whose
spills hold no N, rather than publish its Analyses as keeping none.

Every `n` plane is made by one writer, `write_sample_size_plane`, which a build's flush, a
Ragged completion's flush by regions and a repair in place all call, and whose plane
(`create_sample_size_plane`) and refusal of a code 0 a splice uses to write its plane, kept and
added segments alike, in windows of whole shards across its workers; it refuses a segment of
float N or holding the code 0, which it would otherwise have cast and stored. A splice adding
N to a SOURCE that keeps none writes its first plane, every kept segment the missing code.

`validate` takes a Hybrid's Overflow N, for an empty Dense `n` grid column, from the association
scan's own pass over the Overflow's plane, rather than reading a segment for each empty column.

A `build-hybrid --checkpoint` resume also refuses, by name, an Overflow spill lost before the fold,
and past the plan a lost or torn staged N grid or `plan_sample_sizes.npz`, or a plan record
missing a kept Analysis's Overflow N.
