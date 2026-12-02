- **A version-2 Variant Reference is extracted against the build's dbSNP table, and keeps
  and drops what a build with it does (#367, #542, #543).** `extract-variant-reference
  --byte-genome` now requires `--dbsnp`. Extraction leaves out a lifted site whose source
  rsid dbSNP places 100 kb or more away (`lift_rsid_disagrees`), and gives a key only
  `hm_code` 14–16 rows reached its own CPRA where that checks out against dbSNP, as
  `build-dense-vcf` and `build-hybrid` do. Before, an artifact extracted without the
  table put the far lifts on a Dense axis with no association, and lost the verified
  unplaced rows as `hm_unplaced`. The artifact names its table on a `#dbsnp` line after
  its marker. A 0.4.0 build refuses an artifact that names another table, or none,
  before it reads a source: `build-dense-vcf` and `build-hybrid`, and `build-ragged-besd`,
  which reads the artifact only to check its lifted alleles. Extract any earlier
  version-2 artifact again. No Store recipe uses an extracted
  artifact today.
