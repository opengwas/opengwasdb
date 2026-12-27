- **A Store says when an Analysis's allele frequencies are the LD panel's (#609, ADR 0123).**
  A study that reports no frequency may be given the LD panel's (opengwasdb-stores#640).
  Those agree with any panel of their ancestry by construction, so the EAF orientation check
  passed them whatever the study's effect direction: a test build of one study and three
  panel-filled copies recorded `passed` for all four. A build or resolve manifest may now carry
  `eaf_source`, `study` or `reference_panel` (blank means `study`; any other value is refused,
  naming the Analysis), and every builder copies it into `analyses.tsv`. A `reference_panel`
  Analysis is recorded `unverified` under any baseline, joins no consensus, and does not need
  `allow_unverified`. `resolve-analyses` makes no ancestry fit for it: the manifest's
  `assigned_ancestry` stands (`source_trusted_no_af`), or it is Unassigned; and its phenotype
  SD is `estimated_from_reference_maf`, from its file's frequencies. `validate` refuses
  `passed`, `af_assigned` or `estimated_from_source_maf` beside `reference_panel`
  (`analyses.eaf_source`) and reports panel Analyses apart (`eaf_orientation.panel_frequencies`).
  `audit-eaf-orientation` does not read a panel Analysis and lists it under
  `panel_frequencies`. `assign-ancestry` reads `eaf_source` and `assigned_ancestry` from a
  source manifest, reads no panel source, and keeps the column in the Catalogue;
  `calibrate-ancestry` leaves such a row as it is. `estimate-phenotype-sd` takes a panel
  row's reference-tier frequencies from its own file. A variant only panel Analyses hold no
  longer takes a place in a Ragged build's orientation sample, and an ordinary Analysis is
  sampled by the same rule beside one as alone, and a resumed Hybrid build
  keeps the panel marker. A splice keeps the column from whichever side records it. `build-ragged-besd` refuses
  `reference_panel`. The column is additive: `format_version` does not move, and a manifest
  without it builds the Store it built before.
