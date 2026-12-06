- **`opengwasdb ld convert-legacy` converts a legacy A1-signed Pan-UKB LD Store to a CPRA Store
  once (#532).** The owner ruled (1 Dec 2026) that Pan-UKB EUR is converted, not reimported. The
  converted Store's rows are the importer's own lift of the same export, chain and Byte Genome,
  so it is a source import in identity; each code the donor holds is reused, re-signed from its
  A1 to the CPRA's ALT, with each shared row's sign established from the donor's own alleles
  against the pinned Byte Genome, and every pair the donor cannot answer (a row it lacks, a pair entering
  the radius, a Bound entering the Near Band) comes from a source part verified on local disk.
  A missing or unpinned part, a binding that is not the donor's, a row whose alleles do not
  form its CPRA, a Byte Genome of another sequence, and a donor on another genome or radius are
  refused before any Store is written. `--plan-only` writes the plan and names the parts still
  to fetch. The donor's radius, Near Band and scale are
  kept, and the provenance names the donor and every part read (ld-store §7). On a worked
  fixture the converted Store is byte-identical to a source import at the donor's radius.
