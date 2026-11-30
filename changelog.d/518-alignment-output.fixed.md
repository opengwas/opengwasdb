- **Alignment requires a target genome declared as GRCh38 (issue #518).** Named TSV and
  JSON outputs are staged and published without replacing existing paths. Stdout streams in
  chunks, so callers must check the exit status before using it as a complete table. GRCh37
  lift accepts custom mitochondrial chains keyed by `chrM` or `chrMT`.
