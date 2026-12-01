- **A CPRA dbSNP gives several current rsids is named by the lowest; the others are
  dropped (issue #541, ADR 0110 §1 amended by the owner's ruling of 1 Dec 2026).** A
  dispute was withheld, leaving 103,843 dbSNP 157 CPRAs unnamed (rs9630785 at
  `18:45983506:G:A`, rs6603786 at `1:1252613:C:G`). `derive-dbsnp-rsids` now names each
  by its lowest rsid, lists it in `disputes.tsv.gz` with the rsid chosen, and records
  `disputes.resolved` and `disputes.rsids_dropped` in `provenance.json` and its
  summary (whose `disputes` is now that object, not a count). A dropped rsid is no
  alias and finds nothing; a merged rsid still resolves. A table derived under the old
  rule refuses to open, and `provenance.dbsnp.variants.disputed` is 0. Re-derive the
  table (`cpra-rsids-v4`) before building.
