# A completed release gives back its observed view

## Status

**Proposed**, 29 December 2026. The owner, Gibran Hemani (`explodecomputer`), asked for the
ability to complete a published Store again, for Dense and Hybrid Stores, with the Dense
operation shared by both. The rules below are the implementation's and await their ruling.

## Context

Every completion refuses a source that is not Observed-Only, and a published completion
replaces its Observed-Only source, which is then deleted (opengwasdb-stores ADR 0037). So a
better LD panel, or another component cap, costs a build from the study files: 33 hours and
1.5 TB read for OGS-00013, before a completion of 6.

The completed release already holds what that build would make. Completion copies each
observed cell's codes, and marks each fill with an `r2_pred` score (§15.1). Checked on
OGS-00015: all 2,096,322,688 observed associations of its archived Observed-Only release are
in the completed one, with the same stored Z, SE and EAF. What is not there is 1,873 variants
no Analysis observed.

## Decision

1. **`extract-observed SOURCE DEST`** writes a Reference-Completed 0.4.0 Dense or Hybrid
   release's observed view as a new Observed-Only release. `complete-dense` and
   `complete-hybrid` take it as they take a build's; neither changes.
2. **One Dense operation.** A completion imputes a Dense grid only: a Dense release's own, or
   a Hybrid's Dense Component's. `completion.extract_dense` works on a grid and knows no
   layout. `completion.extract_observed` adds what a layout keeps beside it. A new operation
   on completed cells should be written the same way.
3. **A cell is observed where it holds a Z and `r2_pred` is 255.** Its codes are copied, never
   decoded and coded again. Every other cell takes each plane's missing marker.
4. **A row no Analysis observes is dropped.** That removes the panel's own rows. It also drops
   a variant the first build kept although nothing observed it; the panel brings back those
   it holds.
5. **A crossover stays where completion moved it.** In a Hybrid the panel's rows join the
   Dense axis, and Overflow associations on them move into the Dense Component as observed
   cells. They are extracted from there. The associations are the first build's; the split
   between components is the completed release's.
6. **What describes the completed planes is not carried**: Clumps, a Rho Matrix, Indexed
   Variant Subsets, the completion's provenance and its `analyses.tsv` columns. Top-Hit
   Indexes and counts, the By-Variant Index and `observed_maf_floor` are rebuilt.
7. **An array with no rule here is refused by name**, so a plane added later is never lost
   in silence.
8. `provenance.extracted_from` names the release the view was taken from. `format_version`
   does not move: the key is optional and a reader ignores it.

## Consequences

- `check-observed-view DEST SOURCE` proves the view against the release it came from, as it
  proves a completion against its source.
- It repairs nothing. A wrong observed value is carried, so a source or build defect still
  needs a build or a repair.
- Ragged is refused: a Ragged completion writes fills among its associations, and those
  Stores build in under half an hour.
- 0.3-series releases are refused: they mark fills without a score, and none is in use.
- Whether a published Store may be completed again this way is opengwasdb-stores' decision,
  an amendment of its ADR 0037.
