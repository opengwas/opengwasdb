- **A GWAS-VCF compressed by gzip rather than bgzip reads again when it declares
  FORMAT `SS` (#585).** Reading each row's `SS` as the source spells it went through
  `bcftools reheader`, which refuses an ordinary gzip file, so `build-dense-vcf` and
  every other read of such a source failed. The reader now recognises ordinary gzip by
  its first bytes, as htslib does, and streams it into `reheader` in the same single
  pass through a small isolated Python step built on zlib's gzip wrapper, keeping every
  `SS` as written (`1000001` and `1000002` stay apart); bcftools is still the only tool
  it needs. Every gzip member is checked as htslib checks it (header checksum, reserved
  flags, data checksum and length), members may follow one another, and padding or
  stray bytes after the last are refused, as before. A damaged source fails the read
  naming the file and zlib's reason; a read stopped early, or one that cannot start,
  stops every process it started. BGZF and plain sources are read as before.
