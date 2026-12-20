**A completed 0.4.0 Dense or Hybrid release's observed `n` falls back to the Analysis's
`sample_size`, never its `completion_reference_n`, and a reader refuses an imputed row
whose reference N is blank, malformed or unrecorded** (#597, opengwas/ogquery#66, epic
#579). The fallback is ogquery ADR 0006 §2, as applied to ogquery#66; the refusal follows
the owner's ruling of 17 December 2026 on the proof a reference N's reuse requires. The
reference N is `effective_n`'s alone. A release without `completion_reference_n` gives
`sample_size` as the reference N only where it keeps no per-variant N, or for an
`analysis_level` Analysis. An imputed row of an Analysis that keeps per-variant N in such a
release is refused: a missing column does not say which rule its completion applied, and
positive evidence of it must be validated independently (#596), which opengwasdb does not
do yet. A recorded value must be spelt as `spell_reference_n` spells it: a whole count
for an Analysis that keeps per-variant N, and the shortest round-tripping decimal of a
fractional `analysis_level` `sample_size`, as Python's `repr` writes it (`10000.5`; `1e-05`
below 0.0001). Spec §7a, §8, §12.2 and §19, and ADR 0116, say
so.

The Store Reader contract bundle 0.4.0 moves to version 9, regenerated with that reader:
in `dense_completed` and `hybrid_completed`, every `n` of `b`'s that held 9,800 holds
10,000, and nothing else in any answer moves. Its generator builds the 0.4.0 releases as by
software of version `store-reader-contract` (`pinned_version`), so the completion panel's
digest, which hashes the version the panel records, and the Ragged releases' Clumps
record, are the same bytes whatever opengwasdb is installed.
