- **CPRA-native completion panels (#535, ADR 0114).** `opengwasdb ld panel OUT --genotypes STORE
  --blocks REGIONS --ancestry ANC` generates a completion panel from a one-Store Genotype Store of format 0.3.0 or later (#538); an
  older store is refused, naming its format. Each
  block's rows are its CPRAs with ALT frequencies, and its key sidecar is in a 0.4.0 Store's
  layout. Its eigensystem is taken from the SVD of the block's standardised, PC-adjusted ALT
  dosages, read on its chromosome's sample mask through ogquery's
  `GenotypeReader.adjusted_dosages`, so no r is rounded, masked or set to zero. Rows below MAC 50
  (autosomes, X) or 10 (Y, MT) are dropped, the count taken from the decoded calls as the build
  counts it (a dosage count of 49.75 misses 50; X's sexes from every psam), and no block may
  cross a PAR boundary. A panel is
  built in a staged directory of its own, passed through the completion gate there, and published
  whole only once it passes: a refused panel is never left at the destination.
  `cpra_panel.json` records:
  - the Byte Genome's sequence digest;
  - each source Store's kind, id, path and canonical provenance digest;
  - for each block: its source, n, MAC floors, rank, stored components, and its two files' sizes
    and SHA-256s.

  It is an input of the panel's #327 digest.

  A 0.4.0 Dense or Ragged completion passes such a panel through one gate, before reading any
  block; the gate is the only place a panel's #327 digest is computed (a Hybrid Increment's
  preflight and `opengwasdb ld-panel-digest`, which gains `--byte-genome` for a native panel,
  included). It refuses another ancestry's panel, and a genome digest other than its own (naming
  both), before hashing anything; then any file that is not exactly one the manifest records,
  with its size and SHA-256; then a block that is not the block declared though its bytes hash as
  recorded (its rows, key sidecar, eigenvector count and share of eigenvalue mass), naming the
  first. A panel with no manifest is refused, before hashing, if any of its tables is in the
  native format. A native block loads only with the inventory the gate verified, every production
  caller passing it; without it a native table, known from its header's CPRA columns in any
  order before it is parsed, is refused, never skipped. Its chromosomes and blocks are the ones the verified manifest declares,
  so one deleted after the gate is refused when it loads, read under the root the gate resolved
  once, and given only for the ancestry the gate opened. The manifest is read on every open, never cached, and the genome is
  compared once per join, by the gate. Each file a load opens is hashed as it is read against the
  verified manifest, so a file swapped after the gate is refused; a panel named through a linked ancestry
  directory, or by a relative path, is read as named. A Hybrid Increment's preflight gates the
  panel once under its bound inputs, and its Dense Component reads that same panel. Rows are read as written, with
  no row flipped and none unplaced, and a block whose eigenvectors cannot be read, or cannot reach
  the truncation asked for, is refused, never skipped. A resume whose checkpoint lost the panel's
  lineage is refused. It records `ld_panel_format`, `ld_panel_sequence_digest` and
  `ld_panel_sources` in `provenance.completion`, and a Hybrid repeats them in its release record.

  `validate` gains `completion.ld_panel_genome`: a CPRA-native completion must record its five
  panel fields and all three, each source with its digest, with the release's own genome digest.
  ogquery's `GenotypeReader` gains `dosages` and `chromosome_iids`, and its `adjusted_dosages`
  refuses a store before 0.3.0: pinned by git, temporarily, to ogquery `071d8f1`, those reads
  merged with ogquery 0.12.0 (`>=0.12.1.dev0,<0.13`), until it is released. Panels keyed on read (ADR 0111 §6)
  complete as before.

  Behaviour change for panels keyed on read: a block table whose header is readable but whose
  data holds an invalid UTF-8 byte now raises `UnicodeDecodeError` when its header is probed,
  where it was warned of and skipped (`None`). Louder, as this project prefers.
