- **`rescale-effects` corrects an Analysis declared standardised that was not, and rescales
  `int8_residual` SE planes (opengwasdb-stores#643, ADR 0122 amended).** `linear_0_1` now
  accepts a row labelled `sd`/`declared_standardised` that no build divided, once the SD its
  own observed cells imply is within 15% of `sqrt(k (1 - k))`; a new basis, `divide_sd`,
  divides such an Analysis by that implied SD and records it as a build that estimated it
  would (`estimated_from_source_maf`), refusing one within 5% of 1 or whose dispersion fails
  the build's 0.5 bound. A `divide_sd` row must state, in a new `source_unit` column, the unit
  its source measured the trait in (none, or one that says SD, standardised or rank, is
  refused); it becomes the row's `original_effect_scale` and is recorded. The implied SD is
  measured by the build's estimator from at most 20,000 observed cells an Analysis, never
  typed; a row with panel frequencies (`eaf_source = reference_panel`) or no usable N is
  refused, beside every other fault. A count the table gives must equal the release's where
  it holds one. A residual plane's intercepts move by `log(factor)` and its exceptions are
  multiplied; its codes are not written. No rescaled SE may exceed 65,504: a `float32`
  exception or tier is judged as it is multiplied, and a residual plane's predicted cells by
  a bound from its model and every frequency a cell can decode from, each array reduced once
  across the workers, at the plan. A run holds its destination by a lock from recovery
  through publication, refusing a second run to it; a stage is removed only where that
  lock's record proves a run of the command made it, and a source at the stage path is
  refused. An `--into` run that died before publishing is restarted by the next. A Ragged
  release's rows that would be measured are refused by Analysis. `--plan` prints each implied SD, and a record line
  carries it as `implied_sd` (with `source_unit` on a `divide_sd` line). On OGS-00009 (2,514
  Analyses) `--plan` took 30.7 s at 32 workers, and rescaling 2,243 of them on a scratch copy
  67.6 s.
