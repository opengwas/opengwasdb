- **`opengwasdb splice-release SOURCE DESTINATION --drop ID[,ID…]` removes Analyses from a
  published Hybrid Store Release (issue #521, ADR 0112).** It writes a new release of the
  same Store, with a fresh `release_id` and a `provenance.lineage` entry naming the source
  and its content fingerprint (spec §2b). Dropped Analyses leave physically:
  `analysis_index` is renumbered, Dense columns and Overflow segments are carried code for
  code, exception tables are re-keyed, kept Rho pairs are carried byte for byte, and an
  off-panel variant only the dropped Analyses observed leaves the shared axis with every
  sidecar renumbered. The tiers, Top-Hit Counts, Clumps, `by_variant`, each Indexed
  Variant Subset and the overview are rebuilt by their owners. It publishes only after
  every kept Analysis decodes to the source's values cell for cell, the source's own
  question set, projected through the maps (ogquery 0.6's `projected_arrays`), answers
  exactly the same on both releases once the new shared axis is found to be the source's
  under the map, every dropped id is refused as unknown, and `validate` passes; the source
  is never written. `--prove-only` runs those proofs and `validate` again on a release the
  same request already spliced, without the surgery, and refuses a `--reason`. A missing or
  mismatched `--ld-store` or `--indexed-subset` (or an unknown subset policy), an existing
  destination, an id not held or named twice, a drop that leaves nothing or switches the
  ancestry filter's fallback, a Rho Matrix it cannot carry, and a kept Analysis without
  its completion counts are refused before anything is staged. `--plan` runs every one of
  those refusals, prints the maps and the phases of work, and writes nothing. stdout is
  one JSON object, the report the registry records; progress goes to stderr. `--add` is
  #522's and is refused.
- **`opengwasdb info --format json` prints `provenance` and `n_analyses`, and with
  `--fingerprint` the release's content fingerprint** (ADR 0112 §9, §12), so the registry
  can check a splice's parent through `info` alone.
- **A new validation rule, `manifest.lineage`,** holds a spliced release's last lineage
  entry to its `analyses.tsv`, and names a malformed count or id list (spec §20.0).
- Every engine read that takes an index names the index space it came from (ogquery's
  index-space guard, opengwas/ogquery#13), so an index cached from another release is
  refused rather than read as whichever Analysis or variant holds it there.
  `opengwasdb.store_reader.guard` re-exports ogquery's guard.
