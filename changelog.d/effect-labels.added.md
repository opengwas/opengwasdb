- **An Analysis says what its effect means (ADR 0128, opengwasdb-stores ADR 0047).** Five
  optional columns, in a build manifest and `analyses.tsv`: `effect_type` (`additive`,
  `interaction`, `main_effect_in_interaction_model`), `effect_exposure` and
  `effect_exposure_unit` for the model's exposure, `effect_derivation` (`direct`, `mtag`,
  `genomic_sem`), and `effect_unit`. A blank means not known, never `additive` or `direct`. A
  new Stored Effect Scale, `source_units`, holds a trait whose SD is not known, in the unit
  `effect_unit` names and with `original_sd_method=unavailable`; an older engine's `validate`
  refuses a Store that uses it. A `log_or` or `log_hazard` Analysis may lack case counts where
  its `sample_size_kind` is stated and is not `case_control`. Builds refuse, and `validate`
  reports (`analyses.effect_labels`), labels that contradict each other or the scale. The
  columns are additive: `format_version` does not move, and a manifest without them builds the
  Store it built before. `rescale-effects` does not set them yet.
