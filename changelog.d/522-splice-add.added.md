- **`opengwasdb ld-panel-digest PATH --ancestry ANCESTRY` prints an LD panel's digest**
  (issue #522, ADR 0109 §12.6): the one a completion against that panel records as
  `provenance.completion.ld_panel_digest`, from the same function, so the two always agree.
  The registry attests it in a splice's `--source-record` for a release completed before
  completion recorded it; it is never a build-time record. A panel with no chromosome
  directories for the ancestry is refused rather than digested as nothing.
- **`splice-release --add INCREMENT` adds an Increment's Analyses to a Hybrid release**
  (issue #522, ADR 0109): in one staged pass, the kept Analyses carried code for code and
  the Increment's appended after them, `z`, `se` and `imputed` as coded, `eaf` coded once
  under the release's plan against its EAF Baselines; the shared axis the union of the two,
  each row named by §7's merge; Rho's kept pairs carried and the added ones estimated;
  every derived structure rebuilt. A replace (`--drop X --add I` where I holds X) is one
  splice. Before staging it refuses, by name, an Increment of another `format_version`,
  one whose completion records no `ld_panel_digest`, an id rule broken, every §3 pin not
  shared with SOURCE (its Variant Reference and reference panel by digest, rsID policy,
  build rules, each row's assembly, completion panel and settings, Store Encoding, Dense
  axis, `eaf_reference`, `on_panel`), an Increment built for another release, and a
  change in the ancestry fallback. Its proof decodes every added cell against the
  Increment's (`eaf` within half the release's step in logit) and asks every added id the
  Increment's questions. The report gives each added Analysis's `eaf` exception share and
  orientation verdict.
- **`build-hybrid --increment-of SOURCE [--source-record FILE]` builds an Increment**
  (issue #522, ADR 0109 §3): refused before a source is read where it would not be pinned
  to SOURCE; its plan is SOURCE's `z` and `se` with `eaf` exact; each Analysis's EAF
  orientation is verified against SOURCE's EAF Baselines (D1). **Every** Hybrid build now
  records `provenance.build_inputs`: the sha256 of its Variant Reference and reference
  panel, its rsID policy, its build rules (`admission/16`, `effect_consistency/1`,
  `unassociated_off_panel/1`), each Analysis's effective assembly, and the variants its
  rsID disputes reached.
- **`ogquery>=0.8,<0.9`** (issue #522): ogquery 0.8.0's `array_differences(eaf_logit_tolerance=)`
  compares two releases' `eaf` within a bound in logit, ADR 0109 §5's D2, which a splice's
  proof of an added Analysis uses. 0.8 carries 0.7's Genotype Store ploidy
  (opengwas/ogquery#21).
