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
  declarations))` settles every placed site once for each declaration it was sighted
  under, after the lift and its collision rule, and each routing entry carries whether
  the site's effect allele is ALT (`RouteTable.entry`) beside the flip that signs its
  rows for ALT: the reader's own (for the 0.3 A1) composed with the site's
  (`readers.orientation.routed_swap`), a reverse-strand lift's alleles read on
  GRCh38's strand. A site that forms no CPRA is dropped and counted under its
  `admission/17` reason (`variants.cpra.CpraDrop`, mapped from every `to_cpra` status),
  as a lift's drops are. A builder notes how each source declares each site
  (`SiteDeclarations`), and a site the declarations name none for is refused
  (`UndeclaredSighting`). A tuple one source declares and another does not, admitted
  under one and dropped under the other (or admitted two ways), is refused
  (`DeclarationsDisagree`) until Pass 2's rows carry their declaration; one both drop
  is routed nowhere, its rows counted under the declared sighting's reason, and each
  sighting's reason is kept by declaration (`VariantRouting.drops_by_declaration`). A CPRA routing names its keys `cpras`, `reached_cpras` and `observed_cpras`, and
  refuses `alids`, `reached_alids` and `observed_alids`; a 0.3 routing the reverse.
  `canonical_cpra` and `SourceSite` take the declaration and the lift with no default.
  No builder passes it yet.
- **A CPRA build lifts an indel by its span (issue #517, ADR 0108 §3).**
  `span_lift.project_indel_span` places an indel's REF span in one chain block, both
  ends, reverse-complements it on a reverse-strand block and re-anchors it on the base
  to its left (`place_indel_span`), then has ogquery's `to_cpra` check the projected
  REF against GRCh38 and left-shift it, in that order. A build's lift stops at the
  placement, on which a lift collision is judged, so two spellings of one indel placed
  apart meet at one CPRA; the CPRA owner checks and normalises each when its site is
  settled. A span the chain breaks is `lift_unmapped`, one on an alt contig
  `lift_off_primary`, a REF GRCh38 does not carry `lift_reference_mismatch`, a span
  with no base to re-anchor on `allele_not_reference` (`SpanDrop`), and the reason
  reaches Admission. An SNV or substitution the chain places nowhere is
  `lift_unmapped` too, not `off_axis` (spec §4.1). A build's lift places a
  multi-base substitution by the same block rule as an indel
  (`span_lift.span_in_one_block`: both ends in one block of one chain), so a span
  across two chains that meet with no gap, which every base mapping side by side let
  through, is not placed. Without a byte genome (a 0.3 build)
  an hg19 indel still refuses the lift.
- **The union's SNVs are settled in bulk** (`variants.cpra.settle_snvs`): ogquery's
  `to_cpra_snvs`, once per primary contig, reads each distinct position once and
  answers as `to_cpra` does; every CPRA is spelt by ogquery (`format_cpra`).
- **A file's SHA-256 has one owner, `opengwasdb.model.digests.compute_file_sha256`**
  (re-exported from `build.resolve_manifest`), which the byte genome's provenance calls.
- **`variants.axis.alid_record`** narrows ogquery's `VariantRecord | CpraVariantRecord`
  to the 0.3 series' record at each caller that reads an ALID, refusing a 0.4.0 record
  (`NotAnAlidRecord`) rather than reading a CPRA as one.
