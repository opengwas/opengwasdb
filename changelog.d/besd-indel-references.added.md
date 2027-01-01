- **`build-ragged-besd --indel-references <table>` keeps a BESD file set's indels (ADR 0129).** A
  `.esi` does not say which allele is the reference, so every indel was dropped. A table of
  `chromosome`, `position`, `ref` and `alt`, in the source's own build, now names them. Each named
  reference is checked against GRCh38, after the lift where there is one, and the indel is
  normalised and signed for ALT as any declared indel is. An indel the table omits is still dropped.
  A build that names no table is unchanged. The table needs `--byte-genome`.
