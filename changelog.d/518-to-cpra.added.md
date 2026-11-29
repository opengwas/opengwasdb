- **`opengwasdb to-cpra` spells a user's variant table as a Store does (#518).** It reads a TSV
  (columns named by `--chr-column`, `--pos-column`, `--a1-column`, `--a2-column` and an optional
  `--ref-column`) and writes it back with `cpra`, `ref`, `alt`, `effect_is_alt` (whether `a1`, the
  user's effect allele, is ALT) and `status` added, on the `--byte-genome` (required): ogquery's
  `align` forms every CPRA, so the string is the one a 0.4.0 Store is keyed by. A row it cannot
  align has a status (`ref_mismatch`, `allele_not_reference`, `indel_unresolved`,
  `off_sequence`, `contig_not_primary`, `invalid_allele`) and empty cells: nothing is guessed or
  complemented. `--assembly GRCh37` lifts first with the engine's own lift (`--chain-file`, or
  pyliftover's builtin) and gives a row it drops `lift_failed`. The per-status counts go to
  stderr and to `--json PATH`; a missing column, a non-integer position or a ragged row refuses.
  The library form is `opengwasdb.variants.naming.to_cpra`.
