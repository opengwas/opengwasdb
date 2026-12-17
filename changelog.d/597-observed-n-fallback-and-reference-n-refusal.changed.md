**A completed 0.4.0 Dense or Hybrid release's observed `n` falls back to the Analysis's
`sample_size`, never its `completion_reference_n`, and a reader refuses an imputed row
whose reference N is blank, malformed or unrecorded** (#597, opengwas/ogquery#66, epic
#579; owner decision of 17 December 2026). The reference N is `effective_n`'s alone. A
release without `completion_reference_n` gives `sample_size` as the reference N only where
it keeps no per-variant N, or for an `analysis_level` Analysis. An imputed row of an
Analysis that keeps per-variant N in such a release is refused, since a missing column
does not say which rule its completion applied. Spec §7a, §8, §12.2 and §19, and ADR 0116,
say so.

The Store Reader contract bundle 0.4.0 moves to version 9, regenerated with that reader:
in `dense_completed` and `hybrid_completed`, every `n` of `b`'s that held 9,800 holds
10,000, and nothing else in any answer moves.
