- **The r2_pred contract for 0.4.0 Reference Completion (#557, epic #556, ADR 0116).**
  A Reference-Completed 0.4.0 component holds `r2_pred`, a `uint8` score per cell, in
  place of the `imputed` mask: `code = clip(round(r2 × 254), 0, 254)`, read as `code / 254`,
  and 255 for no score. A query adds `r2_pred` and `effective_n` (the Analysis's
  `sample_size` × `r2_pred`). The engine adds `opengwasdb.encoding.r2_pred` (`R2_NONE`; `R2_DROPPED`, 0, the
  code of a fill completion drops; `encode_r2`; `decode_r2`, where 255 decodes to NaN; and
  the predicates `imputed_from_codes`, `dropped_codes`, `stored_scores` and
  `score_plane_problem`) and `opengwasdb.completion.precision`
  (`se_scale_s`, `imputed_se`, `effective_n`). `se_scale_samples` and `se_scale_constant`
  take an optional scalar or per-tag `n`, and return exactly what they did without one.
  The spec (§12.2, §15.1, §19, §21.5) and `docs/store-format-compatibility.md` record the
  schema, its calibration by r2 band and its LD-mismatch limitation. A 0.4.0
  Reference-Completed `imputed` was never published, and it is refused.
- **Completion checkpoints move to format 6 (0.4.0) and format 4 (0.3).** Every fill now
  carries its `r2_pred` code through the block checkpoints and fill shards, so a resume
  refuses a checkpoint written before this change, naming the format it found (for example
  "CPRA checkpoint format 5; this version needs 6"; a 0.3 completion's format-3 checkpoint
  is refused naming format 3). Restart such a completion with `--overwrite`. A 0.3
  completion's fills carry 255, meaning not scored, and the Stores it writes keep their
  bytes.
