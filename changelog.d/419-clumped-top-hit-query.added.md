- **`opengwasdb query-top-hits --clump` returns Clump membership and provenance
  (issue #419, ADR 0106).**
  Scope the query with `--analysis-id`. The command reads stored Clumps when eligible and can
  compute them against an explicit LD Store or Assigned Ancestry defaults, including Y and MT
  Stores. JSON and TSV report the shared lead Variant Index, signed r, Clump status, source and
  LD Store identity for each row.
