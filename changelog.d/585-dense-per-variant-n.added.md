- **A Dense Store keeps its sources' per-variant N (#585, ADR 0117).** A 0.4.0 Dense
  build reads each row's own sample size from a GWAS-SSF, Column Map or association TSV
  source (an association TSV's optional `n`/`sample_size` column), and an Analysis whose
  source N vary at all is `sample_size_scope=variant_level`, with its N in a new
  `uint32` grid, `data.zarr/n`, of those Analyses only, declared by `encoding.n_grid`.
  Every other Analysis is now `analysis_level`, where a 0.4.0 `build-dense` left the
  column blank; a 0.3-series build writes it as before, and refuses an Analysis whose N
  vary rather than drop them. A non-whole N is rounded half to even, so a stored N is
  within 0.5 of its source's, and `provenance.sample_size` records where each came from
  and what was rounded. An N below 1 stops the build, naming the row; a build manifest's
  new `sample_size_column_exclusion_reason` says a source's N column is not a sample
  size, and that Analysis's reader then neither resolves nor parses that column. Every
  other source's N column is now resolved, so a header naming it twice is refused.
  `build-dense-vcf` does the same with a GWAS-VCF's FORMAT `SS`, where its header
  declares it, through the same rules; a header without `SS` gives no N. `SS` is read as
  the file spells it, not as htslib's 32-bit float, and a cell that is neither `.` nor a
  finite number stops the build, naming the record. Every Source Reader now names the
  column it reads N from (`SourceReader.sample_size_column`).
  `format_version` stays 0.4.0: a reader that does not know `n_grid` reads such a
  release as before. `ogdb validate` checks the grid (`dense_sample_size.*`), and refuses
  `encoding.n_grid` on a Ragged release or a Hybrid's Ragged Overflow.
