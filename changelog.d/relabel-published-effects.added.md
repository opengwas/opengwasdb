- **`rescale-effects` sets a published Analysis's effect labels (ADR 0128).** Its table may name
  `effect_unit`, `effect_type`, `effect_exposure`, `effect_exposure_unit` and
  `effect_derivation` on any row but `sample_size_only`'s: a label stated is set, a blank keeps
  what the release holds. The new basis `labels_only` sets labels and moves no cell. `undo_sd`
  and `label_only` may give `source_units`, with its `effect_unit`. An `undo_sd` or `label_only`
  row to a log scale may say `unknown` in both count cells, where the case counts are not known.
  `correct_sd` and `undo_estimate` refuse an Analysis whose `effect_type` is an interaction's.
