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
  (`UndeclaredSighting`). A tuple one source declares and another does not is routed
  per declaration: each source's rows are admitted or dropped under their own
  sighting's verdict, and counted per source. Where one declaration admits and the
  other drops, the entry routes the first and holds the second's rows off it
  (`RouteTable`'s blocked places), each counted under its own reason
  (`VariantRouting.drops_by_declaration`, read by `Gate.unplaced_unmatched`); where
  both drop, each declaration's rows are counted under their own reason.
  `DeclarationsDisagree` is retired; two admissions that differ, which no input
  produces, are refused (`AdmittedTwoWays`). A Pass 2 row's declaration is its batch's
  (`AssociationBatch.declared`) or its reader's of every row
  (`readers.interface.reader_declaration`: GWAS-VCF and FinnGen declare, BESD, an
  association TSV and an unharmonised GWAS-SSF file do not, a Column Map by its
  convention); Pass 1 notes each site's from `SourceVariant.declared` (a tabular row's
  own, a harmonised GWAS-SSF row by its `hm_code`) or its reader's, through the
  union's shards. A CPRA routing names its keys `cpras`, `reached_cpras` and `observed_cpras`, and
  refuses `alids`, `reached_alids` and `observed_alids`; a 0.3 routing the reverse.
  `canonical_cpra` and `SourceSite` take the declaration and the lift with no default.
- **`build-dense-vcf --byte-genome PATH` writes format 0.4.0 (issue #517, spec §2,
  §4.0, §5, §21.5).** The Byte Genome is opened and verified (`ByteGenome.verify`)
  once, before a source is read (`build.cpra_build.open_cpra_build`); the build routes
  to CPRAs, signs every statistic and EAF for ALT, and writes the Variant Table with
  `ref`, `alt`, `cpra` and `source_cpra` columns, the `variant_cpra_*` and
  `variant_source_cpra_*` sidecars and the position sidecar
  (`variants.axis.write_variant_axis(series=CPRA_AXIS)`, the one axis writer), and no
  rsid index (#524 adds dbSNP's); `lift_collisions.tsv` names its targets `target_cpra`.
  Its manifest is stamped 0.4.0 and declares `cpra_normal_form`,
  `provenance.reference_sequence` and `provenance.admission` (every `admission/17`
  reason, summed over the Analyses), with spec §2's JSON types. A GRCh38 row's
  `source_cpra` is its own CPRA, a lifted row's the source's locus with the allele
  whose projection is REF first; one several placements reached, the first in
  `(rank, site)` order. The EAF orientation check is ALT-oriented: the release's
  frequencies are correlated as they are, with each other and with the Reference EAF's
  frequency of each CPRA's ALT (spec §9.1). Every row is admitted or dropped under its
  own reader's declaration; a reader that gives none is refused, by name. A harmonised
  GWAS-SSF file says each Pass 2 row's own, by its `hm_code` (10 or 11 declare its
  `other_allele` the reference, any other code nothing): `SourceRow.declared` and
  `ReaderAssociation.declared` carry it on the per-row reader, `columnar.Columns` on the
  columns, and `interface.batched` onto the batch, a row that says nothing kept as None
  and refused (`DeclaredReference.by_row`, `said_by_row`). **Temporary (epic #525):** without `--byte-genome` the build
  writes 0.3.0 as before, byte for byte; this is a recorded deviation from spec §21.3
  and §2, and the epic's last engine slice retires 0.3.0 writing and makes the option
  required.
- **`build-dense --byte-genome PATH` writes format 0.4.0 (issue #517, spec §4.0).**
  The genome is verified before a source is read, and `--reference-assembly` must then
  be GRCh38. After each row's gate has judged it (its position first), every site the
  rows name is settled once through the core's owner
  (`variants.routing.cpra.settle_rows`, over `settle_placement`), each row under its
  own reader's declaration (an association TSV declares none, so REF is the genome's
  and an indel forms nothing); a row whose site forms no CPRA is dropped under its
  `admission/17` reason, and the rest are re-keyed by CPRA and signed for ALT before
  their duplicates are resolved, so two spellings of one variant meet. Each row is its
  own `source_cpra`; the manifest declares the three 0.4.0 entries. The release checks
  ALT frequencies against peer consensus when at least three Analyses carry EAF and
  records the result (§9.1). Without the option it writes 0.3.0 as before (the same
  temporary switch).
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
- **Variant Reference version 2 is written and read (issue #517, spec §4.0).** An input whose first
  line is `#opengwasdb-variant-reference	2` (`reference.CPRA_MARKER`) keys every row by a
  CPRA: an artifact's columns are version 1's with `alid` as `cpra` and `a1`, `a2` as
  `ref`, `alt`, and no `rsid`; a plain list holds one CPRA a line. Each key must be well
  formed and normal by shape (`ogquery.cpra_query.parse_cpra`), or the input is refused
  naming its row; an SNV keeps its REF:ALT order. `read_variant_reference`,
  `iter_reference_alids` and `require_reference_version` take `cpras`: a 0.4.0 build
  reads version 2 alone and refuses version 1 and an undeclared input (a plain list or
  a Store Variant Table) as `UnsupportedReferenceVersion`; a 0.3 build refuses version
  2. `extract-variant-reference --byte-genome` writes the settled source routes with
  `reoriented_keys` naming the source effects that are REF. Extraction regroups settled
  sites in disk-backed windows so indels shifted across source windows share one artifact
  row. A completed V2 artifact replaces the destination atomically, preserving any
  existing reference if extraction fails. Dense VCF and Hybrid verify routes against
  their own source declarations and validate every retained supplied key against the
  Byte Genome, including panel rows with no source observation. Hybrid also checks the
  recorded axis on checkpoint resume.
- **`build-hybrid --byte-genome PATH` writes format 0.4.0.** A version-2 Variant Reference
  or panel supplies its Dense axis. Usable off-panel associations reach the shared axis
  in Ragged Overflow. Both manifests declare the same CPRA normal form, reference sequence
  and Admission totals. A checkpoint records the Byte Genome and its sidecar and retains
  the Overflow spills until publication, so an interrupted finalisation can resume.
- **`build-ragged-ssf --byte-genome PATH` writes format 0.4.0 (issue #517, spec §4.0,
  §5).** The genome is verified before a source is read. Each Analysis's admitted rows
  (after the lift, which now places an hg19 indel by its span against the genome) are
  settled through the core's owner, each distinct row once across the build
  (`variants.routing.cpra.HeldSettlement`, over `settle_rows`), each under its own
  row's declaration (`ReaderBatch.declared`, a harmonised file's `hm_code`, else its
  reader's): a row that forms no CPRA is dropped under its `admission/17` reason, the
  rest are keyed by CPRA and signed for ALT, a lifted row's reverse-strand re-orientation
  counted once (`layouts.ragged.cpra_rows`), before duplicates are resolved. A GRCh38
  row's `source_cpra` is its own CPRA, a lifted one's its source locus, REF's allele
  first, the first in `(rank, site)` order; `lift_collisions.tsv` names `target_cpra`.
  The EAF check is ALT-oriented (`eaf_orientation.load_check_reference`). Without the
  option it writes 0.3.0 (the temporary switch).
- **`build-ragged-besd --byte-genome PATH` writes format 0.4.0 (issue #517, spec §4.0,
  §5).** Each ESI row that reaches the axis is settled once, on GRCh38's strand after
  any lift, undeclared (a `.esi`'s A1 and A2 name no reference); a row that forms no
  CPRA leaves the axis and every probe's row at it is counted under its `admission/17`
  reason. The axis is keyed by CPRA in spec §4.0's order, and its flip is
  `readers.orientation.flipped_for_alt`, so every probe's z and the stored `.esi`
  frequency (`besd_eaf`, checked against the reference's ALT frequency) are signed for
  ALT. A lifted row's `source_cpra` is its `.esi` locus, REF's allele first, and
  the lift-collision ledger names settled targets as CPRAs. A
  `--variant-reference` must be version 2, and the lift's allele check reads it so.
- **One switch.** `build.cpra_build.switched_build(byte_genome, variant_reference)` opens
  and verifies the genome and checks the reference's version for every builder, and
  carries the one `TEMPORARY (epic #525)` marker (`build_vcf._switch` is gone).
- **`validate` judges a 0.4.0 release** by spec §20.0a, which now sits in §20.0's table:
  `manifest.cpra_normal_form`, `.reference_sequence`, `.cpra_admission` and `.dbsnp`, and
  `variant_table.cpra_sidecar`, `.source_cpra_sidecar`, `.cpra_shape`, `.cpra_unique`,
  `.source_cpra`, `.ref_alt`, `.indel_left_aligned` and #524's `.rsid_integer_index`,
  `.rsid_alias_index` and `.rsid_dbsnp`. The 0.3 rules that name an ALID, a `source_alid` or
  a string rsID are not judged on 0.4.0; 0.2 and 0.3 releases are judged as before. A 0.4.0
  release's closed envelope holds the `variant_cpra_*` and `variant_source_cpra_*` files
  and never the ALID names. `validate --byte-genome PATH` runs the sampled REF and
  left-alignment checks (1,000,000 rows, 100,000 indels, seeded by `--fidelity-seed`);
  `validate --dbsnp PATH` runs `variant_table.rsid_dbsnp`; without either, its rules are
  recorded as not run. The validator opens a release without the Store Reader's refusal of
  its `cpra_normal_form` declarations, so each fault is reported by its own rule rather than
  by `manifest.loads`. A release stamped 0.4.0 without `cpra_normal_form`, or an earlier one
  carrying it, fails `manifest.format_stamp`. A 0.4.0 release the builders write today, with
  no rsid index yet, fails `manifest.dbsnp`, `variant_table.rsid_integer_index` and
  `variant_table.rsid_alias_index` until #524's stage B writes it.
- **`validate` review fixes (round 1).** `manifest.cpra_normal_form` is ogquery's parser's
  verdict, so a 0.4.0 manifest on GRCh37 fails it; `variant_table.cpra_unique` is exact over
  the whole table, not per block; `variant_table.rsid_alias_index` fails when the rsid index
  it checks against is absent; `manifest.dbsnp` runs after `manifest.reference_sequence`.
  Reference Completion of a 0.4.0 source is refused saying it is not built yet, not with a
  false stamp complaint. Spec §20.1 gains `--dbsnp` and drops "specified for 0.4.0".
- **`complete-dense --byte-genome PATH` completes a 0.4.0 source to 0.4.0 (issue #517,
  spec §2, §13 "Completing a 0.4.0 release", §21.4).** The panel's rows are keyed by CPRA
  once against the Byte Genome and reused by the planner, workers and reference EAF writer.
  Each row is placed for ALT: a row whose `EA` is its CPRA's REF has its
  eigenvector row negated and its frequency complemented, so imputed z, SE and EAF are for
  ALT. Completion unions CPRAs, so a panel indel spelt otherwise than a source's is the
  source's variant and is not imputed beside it (ADR 0108 §10). The completed release is
  stamped 0.4.0, written under 0.4.0's names (`CPRA_AXIS`, no rsid), and keeps its source's
  `cpra_normal_form`, `provenance.reference_sequence` and `provenance.admission`;
  `provenance.completion.panel_snvs_unplaced` and `panel_indels.unplaced` count the 0.4.0
  reasons (`allele_not_reference`, `ref_mismatch`, `off_sequence`,
  `reference_not_an_allele`). A 0.4.0 source without `--byte-genome`, a Byte Genome whose
  sequence digest is not the source's (naming both), and, with `--byte-genome`, a source
  older than 0.4.0 (rebuild it at 0.4.0) are refused before anything is written
  (`completion.genome`). `complete-dense-resume` verifies the genome and checks the recorded
  source identity, sequence digest and panel digest before reusing 0.4.0 snapshots or
  fills. Dense rejects checkpoint reuse after detecting a panel change during
  completion or resume, including a retargeted ancestry or chromosome link.
  Transient LD archive or Tabix I/O errors retain the active panel identity
  check for a retry, including errors reported by a worker during shutdown.
  An interrupted shutdown requires a restart if a block worker's outcome is
  still unknown. Malformed LD archives can fall back to a usable LD matrix.
  Repeated ALT frequencies that agree at float32 precision retain their
  reference EAF, including frequencies expressed as exact decimal REF complements.
  Reference Completion retains its existing imputation method. Under ALT orientation,
  the cubic rescaler can change imputed z even after aligning both releases to the
  same allele. In a 100-cell OGS-00003 comparison, the largest observed change was
  0.058 and one z near zero crossed zero. The two builds imputed the same 2,916,759 cells.
  `refuse_completion_of_0_4_0` is gone. **Temporary (epic #525):** without `--byte-genome`
  a source older than 0.4.0 completes to 0.3.0 as before; `complete-ragged` and
  `complete-hybrid` take the option and refuse every 0.4.0 source until a 0.4.0 Ragged or
  Hybrid builder exists to complete (`CpraCompletionNotBuilt`).
