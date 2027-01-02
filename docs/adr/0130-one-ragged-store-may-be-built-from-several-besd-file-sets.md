# One Ragged Store may be built from several BESD file sets

## Status

**Proposed**, for the owner's decision (issue #644). It adds to ADR 0067 §4 (the `.esi`'s
frequencies) and ADR 0129. Nothing changes for a build of one file set, and `format_version`
does not move.

## Context

A QTL release is often one BESD file set a tissue: the same probes, mostly the same variants,
and each tissue's own samples. GTEx v10's cis-eQTLs are 50 such sets, 1,244,054 Analyses. Built
apart they are 50 Stores, and a PheWAS of one variant reads all of them.

`build-ragged-besd` took one prefix. The sets could not be merged before it: one `.esi` holds one
frequency a variant, and each tissue's is its own.

## Decision

1. **`build-ragged-besd <table> --file-sets`** builds one Ragged Observed-Only Store from the
   sets a TSV names: `besd_prefix`, `tissue` and, optionally, `indel_references` (ADR 0129). A
   relative path is the table's folder's. A column it does not know, a blank cell, an absent file
   and a prefix named twice are refused.
2. **Each set is read as a build of it alone reads it**: its own axis, its own collisions dropped,
   its own indels' references, its own probes admitted. So what one set drops, another may keep.
   The Store's axis is the union of the sets'.
3. **Each association stores its own set's frequency.** The orientation check runs once a set,
   over that set's frequencies, against a reference read once for all of them, and a set that
   fails it stops the build, by name. Each Analysis's
   evidence is its own set's.
4. **An Analysis is `<probe>::<tissue>`**, or joined by `--id-separator`: a Store registry may
   refuse a colon in an id. An id two sets hold is refused, naming both: they are
   never merged. One `--analyses` table covers every set, and a row whose `tissue` is not its
   set's is refused.
5. **It is for 0.4.0 builds on GRCh38.** `--tissue`, `--indel-references`, `--sample-size-table`,
   a lift and a Variant Reference are refused beside `--file-sets`: each is one set's.
6. **`provenance.source_besd_file_sets`** lists the sets in the table's order, each with its
   prefix, tissue, the sha256 of its three files, what it contributed and its orientation outcome,
   in place of `source_besd_prefix`. A file that changes while it is read stops the build.
7. **The sets are read side by side**, as many as a quarter of available memory holds, each
   leaving its associations on disk beside the staged release. The parent maps them. Everything
   after is bounded by bands, so memory does not grow with the number of sets' associations.

## Consequences

- `z`, the variants and the Top Hits of an Analysis are exactly those of its set's own Store.
  Its SE and frequency are the same to the encoding's stated precision (spec §6a) and not bit for
  bit: a variant's `eaf_baseline` is the median over every tissue, where one set's is the
  frequency itself, so a frequency becomes a coded residual. Over GTEx Whole_Blood's
  153,132,976 associations, in a Store shared with Liver, the largest differences were 0.001 in
  a frequency and 0.8% of an SE; `z` and all 3,349,513 Top Hits were equal.
- The build needs scratch space beside the Store: 16 bytes an association, 150 GB for the 50
  eQTL sets.
- One Analysis with too few associations to fit an SE model puts the whole Store's `se` in
  `float16`, as it does one set's. It costs size and no accuracy.
- `manifest.json` holds an orientation record an Analysis (spec §9.1), 417 bytes each where no
  reference is given: 519 MB for the 1,244,054 Analyses, which took 6.6 s and 2.1 GB of memory to
  open. This decision does not change that; a smaller record would be a format decision.
- Per-variant sample sizes are not read for several sets.
