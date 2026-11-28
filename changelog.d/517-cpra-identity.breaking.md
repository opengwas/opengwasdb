- **CPRA formation is ogquery's, and the engine forms its 0.4.0 keys through it (issue
  #517, epic #525, ADR 0108 §7).** `opengwasdb.variants.left_align` is gone: its
  normal form (`trim_alleles`, `normalise_indel`) and its errors are
  `ogquery.cpra`'s, and `FastaSequence` raises ogquery's `ContigNotHeld` and
  `PositionOutsideContig`. ogquery is pinned by git to its CPRA work
  (opengwas/ogquery#14) until the epic's release.
