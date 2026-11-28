- **`opengwasdb ld-panel-digest PATH --ancestry ANCESTRY` prints an LD panel's digest**
  (issue #522, ADR 0109 §12.6): the one a completion against that panel records as
  `provenance.completion.ld_panel_digest`, from the same function, so the two always agree.
  The registry attests it in a splice's `--source-record` for a release completed before
  completion recorded it; it is never a build-time record. A panel with no chromosome
  directories for the ancestry is refused rather than digested as nothing.
- **`splice-release --add INCREMENT` runs its first refusals** (issue #522, ADR 0109 §3,
  §11): an Increment of another `format_version` (a 0.4.0 one into a 0.3.0 release, which
  would sign its statistics for other alleles), one that is not a Reference-Completed
  Hybrid, one whose completion records no `ld_panel_digest`, and an added `analysis_id`
  SOURCE already holds that `--drop` does not name (a replace names it in both) are each
  refused by name. The add's surgery is not built yet, and a request that passes every
  refusal is refused as such.
