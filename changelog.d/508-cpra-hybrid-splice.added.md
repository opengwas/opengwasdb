- **Splice Analyses into and out of a Reference-Completed format 0.4.0 Hybrid** (#508,
  ADR 0112). `build-hybrid --increment-of RELEASE --source-record FILE --byte-genome …
  --dbsnp …` builds a 0.4.0 Increment against a CPRA source record, using the completed
  SOURCE's encoding, reference inputs and EAF Baseline; `complete-hybrid --increment-of
  RELEASE` completes it against SOURCE's verified LD panel. `splice-release --drop` and
  `--add` then take SOURCE's verified `--byte-genome` and derived `--dbsnp` table with its
  recorded Clumping and Indexed Variant Subset inputs, keep every kept association, join
  dbSNP on the resulting CPRA axis to rebuild the rsID and alias indexes, rebuild the
  Clumps and Indexed Variant Subsets, and record the Increment's fingerprint for
  `--prove-only`. An Increment must be of its SOURCE's series: a 0.3-series one is refused
  by a 0.4.0 SOURCE, and the other way about. `--plan` refuses a 0.4.0 drop or add
  without the reference pair, as the write and `--prove-only` do.
- A 0.4.0 Hybrid build writes a compact, checksummed summary of Association Admission's
  rejection counts by Analysis. Completion preserves it, and a splice and `--prove-only`
  hold the resulting release's totals to it and to both manifests. A partial removal from
  a release whose counts are unknown requires rebuilding that release first.
- Every 0.4.0 Hybrid build records its Variant Reference and reference panel SHA-256 in
  `provenance.build_inputs` (ADR 0112 §3), hashed once as it starts and reused by its
  checkpoint; an Increment's attested digests are held to them. A 0.4.0 release built
  before this keeps the attestation in their place.
