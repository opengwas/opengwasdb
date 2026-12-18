- **A GWAS-VCF compressed by gzip rather than bgzip reads again when it declares
  FORMAT `SS` (#585).** Reading each row's `SS` as the source spells it went through
  `bcftools reheader`, which refuses an ordinary gzip file, so `build-dense-vcf` and
  every other read of such a source failed. The reader now recognises ordinary gzip by
  its first bytes, as htslib does, and streams it through Python's own gzip into
  `reheader` in the same single pass, keeping every `SS` as written (`1000001` and
  `1000002` stay apart); bcftools is still the only tool it needs. BGZF and plain
  sources are read as before. A truncated or corrupt source fails the read naming the
  file, with gzip's own diagnostic, and a read stopped early stops every process.
