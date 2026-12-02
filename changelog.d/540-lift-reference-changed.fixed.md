- **A lifted hg19 SNV whose GRCh38 reference base is the source's other allele is kept,
  re-signed, not dropped as `lift_reference_mismatch` (#540, the owner's ruling on #367
  D1, ADR 0108 ruling 2's note).** The reference base changed between assemblies at
  about 0.23% of a UK Biobank Analysis's sites; the variant did not. A 0.4.0 build now
  forms such a site's CPRA with REF taken from GRCh38, exactly as for a site declaring
  the other allele, so its z is negated and its EAF complemented where the effect
  allele is now REF. Its rows are counted per Analysis as `lift_reference_changed` in
  the Admission record (`admission.json`), not under any drop reason; the rule set's
  reasons are unchanged. A lifted SNV GRCh38 carries neither allele of, and a lifted
  substitution or indel, stay `lift_reference_mismatch`, and a build now refuses a
  `lift_reference_mismatch` SNV whose GRCh38 base is either allele
  (`LiftMismatchCarriesAllele`). Every builder that settles a lift applies it (Dense
  VCF, Hybrid, Ragged GWAS-SSF; a BESD `.esi` declares no reference, so never had the
  drop).
