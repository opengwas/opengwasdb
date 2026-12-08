- **An interrupted 0.4.0 `complete-hybrid` is resumed with the new
  `complete-hybrid-resume CHECKPOINT_DIR` (#569, epic #556).** The owner ruled on
  8 Dec 2026. A 0.4.0 Hybrid completion now checkpoints its Dense pass beside its
  destination, at `.{name}.checkpoint`, rather than in the staged release an interrupted
  run discards. The checkpoint records the Hybrid source, destination, `--overwrite`,
  `--increment-of` and the dbSNP files it pins, and it is kept until the Hybrid is
  published. The resume reopens all of it. It completes the Dense Component from the LD
  blocks already checkpointed, then runs the crossover fold and the Overflow carry-through,
  writing the same release an uninterrupted run writes. The floors it holds the checkpoint
  to are the whole Analysis's, Overflow included: recorded by the build (#568), or derived
  over both components for an older source. A changed Hybrid source, Dense Component,
  panel, Gram cache, sample size, Observed MAF Floor or dbSNP file is refused by name, by
  the same checks the Dense resume makes. `complete-hybrid` refuses to start where such a
  checkpoint exists: resume it, or discard it with `--overwrite`. `complete-dense-resume`
  now refuses a Hybrid's checkpoint by name, because it would publish the Dense Component
  without the crossover or the Overflow. It names `complete-hybrid-resume` for a
  checkpoint written by this version. For one left in a staged release by an earlier
  version, or by a 0.3 completion, it says to run `complete-hybrid` again. A 0.3 Hybrid
  completion is otherwise unchanged and has no resume. Spec §12.1 says so.
