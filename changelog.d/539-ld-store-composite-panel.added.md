- **Completion panels from an LD Store, and composite panels (#539, ADR 0115).** `opengwasdb ld
  panel OUT --ld-store STORE --blocks REGIONS --ancestry ANC` generates a CPRA-native panel from
  a CPRA LD Store (format 0.3.0): each block's eigensystem is that of its stored r. A pair within
  the store's Near Band (3 Mb) with no r is refused; one past it, up to `far_bp`, that the store
  holds no r for enters as 0 and is counted (`unstored_far_pairs`), and so does one past `far_bp`,
  never measured, counted apart (`unmeasured_beyond_far_bp`); a block on a chromosome the store
  lacks is refused, naming it. Negative eigenvalues within the bound rounding and that fill allow
  are set to 0 and recorded in the block's required `quantisation` (`scale`, `unstored_far_pairs`,
  `unmeasured_beyond_far_bp`, `negative_eigenvalues`, `negative_mass`, and that mass's share of
  the trace, `negative_mass_share`); one past it is refused. A
  row's MAC is over the copies the store records: on non-PAR X 2·females + males, or, from a
  store recording Pan-UKB's frequency basis (#532), its lower bound min(f, 1 − f)·n; a store that
  records neither is refused there, and its non-PAR X `EAF` is written as stored, the source's
  record naming its basis (`non_par_x_eaf_basis`). A count is taken as a whole one only within
  one float32 step of its stored frequency. `rules.ld` states the method as done: the near
  refusal, both fills and the clipping. Every block, a composite's PAR crossings included, is
  checked against every refusal its span, source and rows can meet before any is decomposed,
  and every block refused is named at once.
  With `--genotypes` too, the panel is the EUR composite: the autosomes and non-PAR X from the LD
  Store, PAR1, PAR2, Y and MT from the Genotype Store. A panel is refused before any block is read when a source records another
  ancestry or Byte Genome (naming both) or is given twice; a composite also when two blocks
  overlap past a shared endpoint. `--jobs N` decomposes N blocks at
  once in worker processes. `cpra_panel.json` lists every source with each block's, `rules.ld` by
  source kind, and `rules.regions` (each regions file and the SHA-256 of the one read its blocks
  came from); the CLI prints the sources. The gate requires and checks an LD Store block's
  `quantisation`, and refuses one on any other block. `python -m
  opengwasdb.ld.build.panel_regions PANEL_DIR OUT` writes the regions file of a legacy panel's
  autosomal blocks (the UKB EUR panel's: 1,357 blocks).
