- **0.4.0 Dense releases use dbSNP names (#524, ADR 0110).**
  Both Dense builders and `complete-dense` require the matching derived table
  via `--dbsnp` alongside `--byte-genome`. Reference Completion names the
  expanded Variant Axis, including panel-only variants, and checks the pinned
  table before resuming. The temporary 0.3.0 path keeps its existing names.
