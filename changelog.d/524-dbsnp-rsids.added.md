- **dbSNP's rsids, joined on the CPRA (issue #524, ADR 0110).** `opengwasdb
  derive-dbsnp-rsids VCF MERGED_JSON OUTPUT --byte-genome PATH` derives, once per dbSNP
  release, the table a 0.4.0 build names its variants from: one row per dbSNP (site,
  ALT) on GRCh38's 25 primary contigs, each CPRA formed by ogquery's `to_cpra` with
  dbSNP's REF declared, keyed exactly (SNVs as one uint64, every other CPRA by site and
  `REF:ALT` bytes) and sorted in the Variant Table's order; and dbSNP's merged → current
  rsid pairs, each merge chain of any length followed to the rsid it ends at (a branch, a
  cycle or a merge into rs0 is refused and counted). A CPRA dbSNP gives two current rsids
  is withheld and listed, and every row that forms no CPRA, or that dbSNP spells
  otherwise, is counted by status and listed. rsids are uint32; a wider rs number is
  refused, never truncated, and so is a key field a value does not fit. The table's
  `provenance.json` records the dbSNP files' and the VCF index's checksums, the records
  dropped on each contig that is not primary, each output file's SHA-256 and the commit
  that derived it; one input derives the same bytes. `opengwasdb.variants.dbsnp` owns the
  derivation, the lookup (`DbsnpRsids`, which refuses to open a table its binary search
  would misread) and a Store's integer rsid and alias indexes (`rsid_index`,
  `alias_index`), which stage B of #524 wires into the builders. ogquery is pinned
  meanwhile to `e6305116` on its integration branch `orch/525-cpra`, the commit the core
  lane pins.
