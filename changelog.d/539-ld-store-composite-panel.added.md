- **Completion panels from an LD Store, and composite panels (#539, ADR 0115).** `opengwasdb ld
  panel OUT --ld-store STORE --blocks REGIONS --ancestry ANC` generates a CPRA-native panel from
  a CPRA LD Store (format 0.3.0): each block's eigensystem is that of its stored r. A block whose
  rows lie past the store's Near Band (3 Mb), or with any pair the store holds no r for, is
  refused, never zero-filled. Negative eigenvalues the r quantisation makes are set to 0 and
  recorded in the block's `quantisation` (`r_scale`, `negative_eigenvalues`, `negative_mass`);
  one past m/(2s) is refused as no correlation. With `--genotypes` too, the panel is the EUR
  composite: the autosomes and non-PAR X from the LD Store, PAR1, PAR2, Y and MT from the
  Genotype Store. A composite is refused before any block is read when its sources record
  different Byte Genomes (naming both), a source is given twice, a block crosses a PAR boundary,
  or two blocks overlap past a shared endpoint. `cpra_panel.json` lists every source with each
  block's, `rules.ld` by source kind, and `rules.regions` (each regions file and its SHA-256);
  the CLI prints the sources. The completion gate is unchanged but for checking a block's
  `quantisation` record where present.
