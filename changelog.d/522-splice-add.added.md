- **`opengwasdb ld-panel-digest PATH --ancestry ANCESTRY` prints an LD panel's digest**
  (issue #522, ADR 0109 §12.6): the one a completion against that panel records as
  `provenance.completion.ld_panel_digest`, from the same function, so the two always agree.
  The registry attests it in a splice's `--source-record` for a release completed before
  completion recorded it; it is never a build-time record. A panel with no chromosome
  directories for the ancestry is refused rather than digested as nothing.
