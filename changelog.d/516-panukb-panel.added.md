- **`opengwasdb ld panukb-panel` generates a completion panel of an ancestry's autosomes from
  Pan-UKB's published LD matrix (issue #516, ADR 0121).** It fetches only the matrix parts the
  blocks need, a chromosome at a time, deletes each chromosome's once its panel is made, and
  resumes when run again. No Hail and no LD Store is needed. A pair Pan-UKB did not measure is
  refused, never filled. X, Y and MT come from another panel through `panel-join`.
