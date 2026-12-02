- **A lifted hg19 SNV whose GRCh38 reference base is the source's other allele is kept,
  re-signed, not dropped as `lift_reference_mismatch` (#540, the owner's ruling on #367
  D1, ADR 0108 ruling 2's note).** The reference base changed between assemblies at
  about 0.23% of a UK Biobank Analysis's sites; the variant did not. A 0.4.0 build now
  forms such a site's CPRA with REF taken from GRCh38, exactly as for a site declaring
  the other allele, so its z is negated and its EAF complemented where the effect
  allele is now REF. Every builder that settles a lift applies it (Dense VCF, Hybrid,
  Ragged GWAS-SSF; a BESD `.esi` declares no reference, so never had the drop), and
  `to-cpra --assembly GRCh37` spells such a row as a Store keeps it, not `ref_mismatch`
  (HNF1B's `17:36093022`, REF A, is `17:37733029:G:A`). A lifted SNV GRCh38 carries
  neither allele of, and a lifted substitution or indel, stay `lift_reference_mismatch`.
- **The Admission rule set is `admission/18` (ADR 0072).** Its reasons are
  `admission/17`'s, in their positions, but it admits these rows and counts them per
  Analysis as `lift_reference_changed` in the Admission record (`admission.json`). The
  count is of rows routed to the site's CPRA, taken before duplicates are resolved: two
  rows of one Analysis that conflict there count two and are then both dropped as
  `duplicate_conflicting`, so the count can exceed the cells stored. An `admission/17`
  record has no such count and reads back as unrecorded, never as 0; no `admission/18`
  summary is written from its parts, and a Hybrid checkpoint holding them (format 9) is
  refused at resume (checkpoint format 10): start the build again. An `admission/17`
  Hybrid's shared counts are read against the rule set it records, so it is consistent,
  but `splice-release` refuses it, as a source or an addition: a splice writes
  `admission/18`'s record and never mixes the two.
- **`validate` fails a 0.4.0 release built under `admission/17`**
  (`manifest.lift_reference_changed`, spec §20.0a): it dropped every such SNV, 25,067
  rows over OGS-00009's two UK Biobank Analyses. A build also refuses a
  `lift_reference_mismatch` SNV whose GRCh38 base is either allele
  (`LiftMismatchCarriesAllele`), naming the Analysis and the site as its source spells it:
  in Dense VCF, Hybrid and Ragged builds, a Ragged lift collision's settlement, and
  `extract-variant-reference`, whose parallel workers return the refusal whole.
