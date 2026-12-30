- **A/T and C/G SNVs in EBI-harmonised files are read on the right strand (issue #367,
  ADR 0127).** EBI's lift from GRCh37 discards the strand. Where GRCh38 runs the other way,
  an A/T or C/G SNV was stored with its effect and frequency on the other allele. The reader
  now settles each from the ordinary SNVs beside it and the file's own frequencies, and
  drops one whose strand nothing tells (`hm_unplaced`). A release built before this must be built again or repaired.
- **SNVs on the reverse strand of an `hm_*`-layout file are kept.** Their main-column alleles
  are the study's own, and they were dropped as `allele_not_reference`.
