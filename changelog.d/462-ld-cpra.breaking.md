LD Stores and completion panels take the CPRA identity (#462, ADR 0111). Every LD build and
Pan-UKB import now writes **LD Store format 0.3.0**: variants keyed by their CPRA, formed by
ogquery's `to_cpra` against the GRCh38 Byte Genome, and r signed for ALT. The columns are `cpra`,
`ref`, `alt` and `alt_frequency`, the key index is `variants/cpra_index`, the count is
`counts.cpras_left_out`, the companion is `variants/cpra_mmap`, and the store records
`cpra_normal_form`. A Genotype Store build writes its format 0.2.0, with the same identity. Older
stores still read and validate as their own version.

- **Breaking:** `opengwasdb ld build` and `ld import` require `--byte-genome`, and `BuildInputs`
  and `ImportInputs` take `byte_genome`; `ld import` loses `--fasta`.
- The import lifts each row by its REF span (`span_lift`), and its loss classes take the span
  lift's names.
- An insertion and a deletion at one site are two variants. On HGDP+1kGP EUR chr22 the build
  keeps 120,713 variants against the sorted build's 119,632: the 1,081 extra are all deletions
  that build dropped. Over 1,000 pairs, r is equal (484) or negated exactly (516), with no
  other difference.
- **Clumping** refuses a release and an LD Store whose keys or signs differ
  (`require_ld_joinable`, ADR 0108 §9): a 0.4.0 release needs a 0.3.0 store on its sequence, and
  a 0.3 release a sorted one. `clump` accepts 0.4.0 releases.
- **Completion** keys panel rows by CPRA for a 0.4.0 source (`ld_panel.load_block(genome=…)`),
  flipping a row whose `EA` is its REF.
- `opengwasdb.ld.format.Ploidy` is ogquery's.
