- **`rescale-effects` corrects an Analysis declared standardised that was not, and rescales
  `int8_residual` SE planes (opengwasdb-stores#643, ADR 0122 amended).** `linear_0_1` now
  accepts a row labelled `sd`/`declared_standardised` that no build divided, once the SD its
  own observed cells imply is within 15% of `sqrt(k (1 - k))`; a new basis, `divide_sd`,
  divides such an Analysis by that implied SD and records it as a build that estimated it
  would (`estimated_from_source_maf`), refusing one within 5% of 1 or whose dispersion fails
  the build's 0.5 bound. The implied SD is measured by the build's estimator from at most
  20,000 observed cells an Analysis, never typed. A residual plane's intercepts move by
  `log(factor)` and its exceptions are multiplied; its codes are not written. `--plan` prints
  each implied SD, and a record line carries it as `implied_sd`. On OGS-00009 (2,514
  Analyses) `--plan` took 19.6 s at 32 workers, and rescaling 2,243 of them on a scratch copy
  67.6 s.
