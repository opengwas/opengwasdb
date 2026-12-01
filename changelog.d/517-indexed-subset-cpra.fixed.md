- **Indexed Variant Subsets resolve CPRAs on format 0.4 Stores (issue #517, ADR 0061).**
  `build-indexed-subset` reads normalized REF:ALT keys, reports swapped alleles that
  name a Store variant, and accounts for Hybrid Overflow requests separately from
  genuine misses. Format 0.3 and earlier still use canonical ALIDs.
