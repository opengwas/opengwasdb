- **`rescale-effects` corrects an SD a build estimated at the wrong sample size
  (opengwasdb-stores#647, ADR 0122 amended).** A new basis, `correct_sd`, takes an Analysis
  labelled `sd` whose `original_sd` was estimated from source frequencies at a recorded
  `sample_size` that its per-variant N contradict, and divides its SE by the SD its own
  observed cells imply at each one's stored N (`encoding.n_grid`), read in the same bounded
  pass as `divide_sd`, over cells of a minor allele frequency of at least 10% only (rarer
  variants' SEs can be far larger than their N explain; the floor is recorded, and the SD
  over every frequency is reported beside it). `original_sd` becomes the old one times that SD and its dispersion
  the new measurement's; `sample_size` stands. A table with a `correct_sd` row adds a
  `stored_n_evidence` column saying why the stored N, not the recorded total, is the
  study's, and one that says effective, Neff or BOLT is refused. A row is refused, beside
  every other fault, where the release keeps no per-variant N for it or its N column was
  opted out and the table types no `n` (a whole N, for such an Analysis only, measured by
  as if every cell stored it and recorded as typed; it must be a number its evidence states
  and fewer people than the release records for the study), its SD came from a panel's frequencies or any other method, its label names an
  interaction or joint test, the SD at its own N is within 5% of 1, or the estimate is too
  sparse or unstable. `--plan` and the record line give the SD at the stored N and at the
  recorded total; the line's `implied_sd` adds `n`, the stored N it used. The measurement
  reads each chunk of a grid's EAF and SE exception tables and Z overflow once, by one
  worker, where each sampled window read them again (701 MB for 17 MB on six windows of
  OGS-00011): planning the 112 took 75.5 s cold, against 116.9 s.
