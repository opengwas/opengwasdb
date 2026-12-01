- **CPRA-native completion panels (#535, ADR 0114).** `opengwasdb ld panel OUT --genotypes STORE
  --blocks REGIONS --ancestry ANC` generates a completion panel from a CPRA Genotype Store: each
  block's rows are its CPRAs with ALT frequencies, its eigenvectors signed for ALT, and its CPRA key
  sidecar in a 0.4.0 Store's layout; rows below MAC 50 (autosomes, X) or 10 (Y, MT) are dropped and
  no block may cross a PAR boundary. `cpra_panel.json` records the Byte Genome's sequence digest,
  each source Store's kind, id and digest, and each block's source, and is an input of the panel's
  #327 digest. A 0.4.0 completion reads such a panel as written, with no row flipped and none
  unplaced, after one check that its genome digest is the completion's (a mismatch is refused,
  naming both), and records `ld_panel_format`, `ld_panel_sequence_digest` and `ld_panel_sources`
  in `provenance.completion`. `validate` gains `completion.ld_panel_genome`. Panels keyed on read
  (ADR 0111 §6) complete as before.
