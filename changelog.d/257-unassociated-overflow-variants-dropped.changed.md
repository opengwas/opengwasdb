- **A Hybrid build keeps no off-panel variant that holds no association (issue
  #257).** A two-pass `build-hybrid --reference-panel` read every source row into
  Pass 1's union before Association Admission judged it, so a variant off the panel
  whose every row was unusable (`SE=0`, a blank effect or SE) was stored on the
  shared axis with its rsid and no association, while a single-pass
  `--variant-reference` build of the same sources left it out; both validated. The
  owner ruled (27 Nov 2026) that such a variant is on neither axis. Every Hybrid
  build now drops, once Pass 2 and the fold have placed every association, each
  off-panel variant no Analysis holds an association of, and remaps the Overflow.
  Two single-pass cases that kept such a variant are caught too: a fold that
  dropped both rows of a variant spelled in two disagreeing allele orders, and a
  `--variant-reference` narrowed by a `--reference-panel`, whose reference rows off
  the panel that no Analysis observes were kept on the Overflow axis. The two
  build modes now write identical variant tables and arrays from the same sources
  and panel. `validate` warns of a release that holds such a variant
  (`hybrid.overflow_associated`, with the count): a warning, since `format_version`
  did not move and an older release cannot be told apart. The dropped ALIDs
  are listed in `unassociated_variants.tsv` beside the Admission record, and the
  build's JSON summary gains `n_off_panel_without_association`; no Analysis's
  Admission counts change. `rsid_conflicts.n_variants` no longer counts a dropped
  variant. **A Store rebuilt with this version loses those association-less rows**
  from `variants.tsv.gz`. On chromosome 22 of the eight OGS-00011 Analyses with
  the most `se_unusable` drops (declared MAF floor 0.005), the two-pass build held
  87,892 such variants, 98.8% of its 88,956 off-panel axis, every one named; it
  now holds 1,064, as the single-pass build always did, and the two builds' tables
  and arrays are identical. Chromosome 22 of OGS-00004's nine Analyses holds none,
  and its Stores are unchanged. A Hybrid checkpoint is now format 9, with the changes in this release; one of an
  earlier format is refused and its build starts again.
