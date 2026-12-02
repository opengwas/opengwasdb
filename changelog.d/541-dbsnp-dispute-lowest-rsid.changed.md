- **A CPRA dbSNP gives several current rsids is named by the lowest; the others are
  dropped (issue #541, ADR 0110 §1 amended by the owner's ruling of 1 Dec 2026).** A
  dispute was withheld, leaving 103,843 dbSNP 157 CPRAs unnamed (rs9630785 at
  `18:45983506:G:A`, rs6603786 at `1:1252613:C:G`). `derive-dbsnp-rsids` now names each
  by its lowest rsid, lists it in `disputes.tsv.gz` with the rsid chosen, records
  `disputes.resolved` and `disputes.rsids_dropped` in `provenance.json`; its JSON summary
  keeps `disputes` as an integer, now the CPRAs resolved, and adds `rsids_dropped`. The
  table declares **format version 2**. Builds refuse any other version, naming the one found; a 0.4.0 Store
  records the version (`provenance.dbsnp.table.format_version: 2`), and under it
  `variants.disputed` counts variants named by the lowest rsid, a subset of `named`.
  Reference Completion, Hybrid Increments and splices refuse a table of another version
  than their source's, and `validate --dbsnp` compares it. A dropped rsid is no alias
  and finds nothing; a merged rsid still resolves. Reading a version-2 Store needs
  ogquery 0.11.0. Re-derive the table (`cpra-rsids-v4`) before building.
