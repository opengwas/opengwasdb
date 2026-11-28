- **CPRA formation is ogquery's, and the engine forms its 0.4.0 keys through it (issue
  #517, epic #525, ADR 0108 §7).** `opengwasdb.variants.left_align` is gone: its
  normal form (`trim_alleles`, `normalise_indel`) and its errors are
  `ogquery.cpra`'s, and `FastaSequence` raises ogquery's `ContigNotHeld` and
  `PositionOutsideContig`. ogquery is pinned by git to its CPRA work
  (opengwas/ogquery#14) until the epic's release.
- **`opengwasdb derive-byte-genome FASTA OUTPUT` derives the byte genome CPRA
  formation reads REF from (issue #517, ogquery ADR 0003).** It reads every primary
  contig of an indexed FASTA through `FastaSequence`, writes it with ogquery's
  `write_byte_genome`, and records the FASTA's path, SHA-256 and sequence digest, the
  command, the package version and the time in the sidecar. Nothing is published
  until the digest computed from the written bytes is the FASTA's, and an existing
  file is never overwritten. GRCh38's, from
  `/data/opengwasdb/reference/grch38/GRCh38.primary.fa.gz`, is
  `GRCh38.primary.bytes` beside it: 3,088,286,401 bases, sequence digest
  `263979d2…789e258`, derived in 62 s.
- **Association Admission's rule set is `admission/17` (issue #517, spec §4.0).** It
  appends five reasons after `past_contig_end`, each counted and logged by source
  key: `ref_mismatch`, `allele_not_reference`, `indel_reference_mismatch`,
  `lift_reference_mismatch` and `contig_not_primary`, the rows of a site that forms
  no CPRA. `opengwasdb.variants.cpra` names each site's reason through ogquery's
  `to_cpra`.
- **Variant Routing routes to CPRAs, signed for ALT, when given the byte genome (issue
  #517, spec §4.0, §5).** `route_variants(..., cpra=CpraSettlement(genome,
  declares_reference))` settles every placed site once, after the lift and its
  collision rule, and each routing entry carries the flip that signs the site's rows
  for ALT: the reader's own (for the 0.3 A1) composed with the site's
  (`readers.orientation.routed_swap`), a reverse-strand lift's alleles read on
  GRCh38's strand. A site that forms no CPRA is dropped and counted under its
  `admission/17` reason, as a lift's drops are. No builder passes it yet.
- **A CPRA build lifts an indel by its span (issue #517, ADR 0108 §3).**
  `span_lift.project_indel_span` places an indel's REF span in one chain block, both
  ends, reverse-complements it on a reverse-strand block, checks the projected REF
  against GRCh38 and re-anchors it on the base to its left; the CPRA owner then
  left-shifts it. A span the chain breaks is `lift_unmapped`, one on an alt contig
  `lift_off_primary`, a REF GRCh38 does not carry `lift_reference_mismatch`. Without
  a byte genome (a 0.3 build) an hg19 indel still refuses the lift.
- **The union's SNVs are settled in bulk** (`variants.cpra_bulk.settle_snvs`):
  `to_cpra`'s 160 SNV answers tabulated once and looked up with numpy.
