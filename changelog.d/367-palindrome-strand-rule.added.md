- **`validate` finds Analyses whose A/T and C/G SNVs are on the wrong allele (issue #367,
  ADR 0127).** `associations.palindrome_strand` compares their frequencies with the panel's
  where GRCh38 runs against GRCh37, and flags an Analysis with more than 5% reversed. It is an
  error from `format_version` 0.2.2, so OGS-00011, OGS-00032 and OGS-00033 fail until they are
  repaired.
