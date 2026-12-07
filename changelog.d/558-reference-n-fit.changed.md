- **A 0.4.0 Reference Completion fits on the reference-N scale and scores every
  fill (issue #558, epic #556, ADR 0116).** Each imputed cell's beta is now on the
  scale of its Analysis's recorded `sample_size`: a tag with its own N enters the
  fit as `z·sqrt(N_ref/n)`, and the elastic net is weighted by `min(1, n/N_ref)`;
  the polynomial rescale after it is unchanged (a Ragged source's `n` plane gives each
  tag its N). Without a per-tag N, as in every Dense and Hybrid completion, the fit is
  bit-identical to before. Every fill now carries an r2_pred code,
  scored on the block's LD at 95% retained variance shrunk by `2/sqrt(panel n)`, and
  `beta = z·s/sqrt(2pq·N_ref)`, `SE = s/sqrt(2pq·N_ref·r2)` with one `s`, and
  `Z = beta/SE`, so a 0.4.0 completion stores a larger SE and smaller |Z| for a
  poorly predicted cell than before; a fill whose code is 0 is dropped. The panel's
  sample count is each block's `n` in a CPRA-native panel's `cpra_panel.json`
  (ADR 0114), as its gate verified it, or each block's `n_individuals` in a panel
  keyed on read's `<block>.provenance.json`; **a block whose panel records neither
  is refused**, before any block runs, as is a block whose eigenvectors cannot
  reach 95% of its variance. A 0.4.0 completion of a panel keyed on read binds
  those block provenance files as panel inputs and its `ld_panel_digest` hashes
  them, so it differs from a 0.3 completion's of the same panel; `ld-panel-digest`
  prints it given `--byte-genome`. A 0.3 completion's panel inputs and digest are
  unchanged; its block checkpoints carry each fill's code (format 4), so one written by an
  earlier version is refused by name and the completion restarts. A 0.4.0 completion also refuses, by name, an
  Analysis whose `sample_size` is blank or not positive once it reaches an LD block where
  that Analysis has fills to fit, and writes no release; an Analysis that receives no
  fills completes without one. Its checkpoint records each Analysis's `sample_size`, so
  resuming after `analyses.tsv` changes one (a blank filled in or moved included) is
  refused, naming the Analyses, and the completion restarts with `--overwrite`: the
  checkpoint's fills were fitted at the old reference N. `complete-dense`, `complete-ragged` and `complete-hybrid`
  gain `--r2-gram-cache`, a panel Gram cache that scores faster; one its builder wrote
  gives the direct path's codes, to rounding. A cache is bound to its block by its
  provenance and its diagonal, not every entry: one that is not ready, or does not name
  and match the block's archive SHA-256, variance target and sample count (and its rank,
  row variance and matrix diagonal), is refused, but its off-diagonal entries are not
  checked, so a cache changed only there is accepted and gives other codes. An older
  completion refuses a cache. A checkpoint records
  the cache's absolute path. A 0.3 completion is unchanged: same fit, same scalar
  SE, no score.
