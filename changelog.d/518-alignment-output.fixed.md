- **Alignment requires a target genome declared as GRCh38 (issue #518).** Each named output is
  staged and published exclusively. If TSV publication fails after the JSON summary is
  published, the summary stays in place and the error names both paths. Stdout streams in
  chunks, so callers must check the exit status before using it as a complete table. GRCh37
  lift accepts mitochondrial chain keys `chrM` and `chrMT` and keeps canonical precedence for
  other chromosome aliases.
