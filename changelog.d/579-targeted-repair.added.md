`complete-hybrid --not-imputed FILE` leaves the named Analyses Observed-Only inside a
completed Hybrid, each with its reason (a JSON object of `analysis_id` to reason): no imputed
cell, `completed_against` and `completion_reference_n` blank. Both manifests record them in
`provenance.completion.not_imputed`, a resume keeps them, and `validate` reads that record
as the evidence for their missing cells, refusing a named Analysis that was completed (#579;
the owner's ruling of 14 Dec 2026: an Analysis whose `n` column counts studies is not
completed).

`splice-release` can replace Analyses of a 0.4.0 release completed before the reference-N
ruling with an Increment completed after it. It fills `completion_reference_n` for the kept
rows from what their completion applied, each completed row's `sample_size`, and records that
in the lineage entry; an Increment that records no reference N where SOURCE does is refused.
It carries `completion.not_imputed`, and reads a side's absent `crossover_overwritten` as
zeros, where it refused the add. `--defer-proof` writes the release without the proof and
`validate` (both reported `deferred`, and recorded in the lineage entry); `--prove-only`
proves it later.
