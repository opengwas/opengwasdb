- **A query on a 0.4.0 Store says why a variant gave no rows, and its TSV and JSON output name the CPRA (#544).** The
  query commands now print each miss and each rsid alias to stderr, one line each (a JSON object under
  `--format json`): a CPRA not stored (`cpra_absent`), a swapped CPRA that names the stored spelling
  (`swapped_alleles`), an absent indel (`indel_absent`), an rsid in neither the Store's index nor its alias index
  (`rsid_absent`), and a merged rsid answered by its current one (`rsid_alias`). `query-phewas` and `query-lookup` exit 1
  when every identifier asked missed; a partial miss exits 0. The 0.4.0 TSV and JSON no longer raise `KeyError: 'alid'`:
  the TSV drops the `alid`, `effect_allele` and `other_allele` columns for `rsid`, `cpra`, `ref` and `alt`
  (`.` for no rsid), and JSON rows add `cpra` and `rsid`. A 0.3.0 Store's output is unchanged. Spec §4.0 and §19.
