- **0.4.0 Hybrid builds name variants from dbSNP (#524, ADR 0110).**
  Give `build-hybrid` the derived `--dbsnp` table with `--byte-genome`.
  The shared Variant Axis records the table's rsids and merged aliases
  in integer indexes, and the root manifest records the dbSNP input and
  naming counts.
