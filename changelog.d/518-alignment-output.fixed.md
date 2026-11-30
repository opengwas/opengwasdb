- **Alignment requires a target genome declared as GRCh38 (issue #518).** Each named output is
  staged and published exclusively. If TSV publication fails after the JSON summary is
  published, the summary stays in place and the error names both paths, with retry instructions
  and any staging cleanup error. The summary's `output` field records the requested TSV path or
  `null` for stdout. Callers must check the exit status in either output mode. GRCh37 lift accepts
  mitochondrial chain keys `chrM` and `chrMT` and keeps canonical precedence for other chromosome
  aliases.
