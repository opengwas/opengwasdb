- **Each Analysis's Observed MAF Floor is recorded when its 0.4.0 Observed-Only release
  is built, so a Reference Completion reads it instead of deriving it first (#568, epic
  #556).** The owner ruled on 8 Dec 2026, after #565's completion of OGS-00009 spent
  3,520 s passing over every observed frequency before any LD block ran. `build-dense`,
  `build-dense-vcf`, `build-ragged-ssf`, `build-ragged-besd` and `build-hybrid` with
  `--byte-genome` write `analyses.tsv`'s new `observed_maf_floor` column, after
  `eaf_orientation_n`: the smallest `min(f, 1 − f)` of each Analysis's stored observed
  frequencies, a Hybrid's over both its components, derived from the release it has just
  written by the same owner completion uses (now `opengwasdb/store/observed_maf_floor.py`,
  moved from `completion/`). An Analysis with no usable frequency records it blank. A
  completion of a source recording the column reads it and runs no pre-pass; one of a
  0.4.0 source built before this version derives the floors as before, to the same
  result; a recorded value that is not a minor allele frequency is refused by name. A
  completed release drops `observed_maf_floor` and keeps `completion_observed_maf_floor`,
  the floor it applied. `validate` fails a recorded floor that is not the stored
  frequencies' minimum, by Analysis (`analyses.observed_maf_floor`); on a completed
  release the same rule holds each completed Analysis's `completion_observed_maf_floor`
  to its observed frequencies there (exactly, but for an Analysis a splice added, which
  may differ by its plan's decode error), so a completion that trusted a wrong recorded floor
  fails validation, and it fails a completed release that carries `observed_maf_floor`. 0.3.x builds and
  completions are unchanged, and `format_version` does not move: the column is derived and
  rebuildable (spec §21.1). Spec §7a, §12.1, §12.2, §20.0 and §21.1, ADR 0116 and
  CONTEXT.md say so.
