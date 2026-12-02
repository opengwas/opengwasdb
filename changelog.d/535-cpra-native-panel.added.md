- **CPRA-native completion panels (#535, ADR 0114).** `opengwasdb ld panel OUT --genotypes STORE
  --blocks REGIONS --ancestry ANC` generates a completion panel from a CPRA Genotype Store. Each
  block's rows are its CPRAs with ALT frequencies, and its key sidecar is in a 0.4.0 Store's
  layout. Its eigensystem is taken from the SVD of the block's standardised, PC-adjusted ALT
  dosages, read on its chromosome's sample mask through ogquery's
  `GenotypeReader.adjusted_dosages`, so no r is rounded, masked or set to zero. Rows below MAC 50
  (autosomes, X) or 10 (Y, MT) are dropped, and no block may cross a PAR boundary.
  `cpra_panel.json` records:
  - the Byte Genome's sequence digest;
  - each source Store's kind, id, path and canonical provenance digest;
  - for each block: its source, n, MAC floors, rank and stored components.

  It is an input of the panel's #327 digest.

  A 0.4.0 Dense or Ragged completion opens such a panel once, before reading any block. It
  refuses a genome digest other than its own (naming both), and any block the provenance does not
  declare or that lacks its files. It then reads rows as written, with no row flipped and none
  unplaced, and refuses, never skips, a block whose table, key sidecar or eigenvectors are
  missing or disagree. It records `ld_panel_format`, `ld_panel_sequence_digest` and
  `ld_panel_sources` in `provenance.completion`, and a Hybrid repeats them in its release record.

  `validate` gains `completion.ld_panel_genome`: a CPRA-native completion must record all three
  fields, with the release's own genome digest. Panels keyed on read (ADR 0111 §6) complete as
  before.
