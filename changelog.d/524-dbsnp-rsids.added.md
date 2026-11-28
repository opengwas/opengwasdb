- **dbSNP's rsids, joined on the CPRA (issue #524, ADR 0109).** `opengwasdb
  derive-dbsnp-rsids VCF MERGED_JSON OUTPUT --byte-genome PATH` derives, once per dbSNP
  release, the table a 0.4.0 build names its variants from: one row per dbSNP (site,
  ALT) on GRCh38's 25 primary contigs, each CPRA formed by ogquery's `to_cpra` with
  dbSNP's REF declared, keyed exactly (SNVs as one uint64, every other CPRA by site and
  `REF:ALT` bytes) and sorted in the Variant Table's order; and dbSNP's merged → current
  rsid pairs, each merge chain followed to the rsid it ends at. A CPRA dbSNP gives two
  current rsids is withheld and listed, and every row that forms no CPRA, or that dbSNP
  spells otherwise, is counted by status and listed. rsids are uint32; a wider rs number
  is refused, never truncated. `opengwasdb.variants.dbsnp` owns the derivation, the
  lookup (`DbsnpRsids`) and a Store's integer rsid and alias indexes (`rsid_index`,
  `alias_index`), which stage B of #524 wires into the builders. ogquery is pinned to its
  integration branch `orch/525-cpra` meanwhile.
