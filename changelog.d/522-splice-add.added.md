- **`opengwasdb ld-panel-digest PATH --ancestry ANCESTRY` prints an LD panel's digest**
  (issue #522, ADR 0112 §12.6): the one a completion against that panel records as
  `provenance.completion.ld_panel_digest`, from the same function, so the two always agree.
  The registry attests it in a splice's `--source-record` for a release completed before
  completion recorded it; it is never a build-time record. A panel with no chromosome
  directories for the ancestry is refused rather than digested as nothing.
- Hybrid roots with a collision record use Store format **0.3.1**. A 0.3.0 Hybrid
  without a collision record can receive a 0.3.1 Increment and keeps 0.3.0 after a
  drop. The nested Dense Component remains 0.3.0. (Issue #522, ADR 0112.)
- **Add Analyses to a published Hybrid release without rebuilding it** (issue #522, ADR
  0112). Build the new Analyses as an Increment of that release, complete it against the
  release's LD panel, then splice it in:

  ```
  opengwasdb build-hybrid NEW.tsv inc-obs --increment-of RELEASE [--source-record FILE] …
  opengwasdb complete-hybrid inc-obs inc --ld-panel … --ancestry …
  opengwasdb splice-release RELEASE NEW_RELEASE --add inc [--drop ID …] \
      [--source-record FILE] --plan        # then without --plan
  ```

  The new release keeps the Store id. Its kept Analyses answer as before, save that §7
  may withhold a variant's name the two builds disagree on, and that every Analysis is
  clumped again. Each added Analysis answers as the Increment did, its `eaf` within half
  the release's step in **logit** space. `--drop X --add I` where I holds X replaces X in
  one splice. An Increment built from other inputs, under other build rules or rsID
  policy, for another release, or completed against another panel is refused before
  anything is written, naming what differs. A release built before this version records
  none of these: give its facts as the registry's attestation, `--source-record FILE`, to
  both the Increment's build and the splice, and the new release records them as
  attested. The report lists every name the merge changed and each added Analysis's
  EAF-orientation verdict and `eaf` exception share. The new release records every
  variant whose name may be a withheld dispute, and says so where it built on a release
  that recorded none, so a later splice into it keeps those names blank; a `source_alid`
  one release left empty at a variant it observed stays empty, a collision.

  A release whose `se` is `int8_residual` takes an add too (ADR 0112, ruling 10): each
  added Analysis gets its own `se_coefficients` row, fitted from its own cells, and must
  pass a build's SE gates under the release's range (exceptions within 2% of its SEs, worst
  relative SE error within 1%), or the add is refused before anything is written, naming
  it, the gate and the value; an added Analysis with no EAF at an SE's cell is refused. Its
  SEs answer within half the release's `se` step, in **log** space, of the Increment's
  exact ones; the fit and measurements are in the report and the lineage entry (`se_fit`).
  The Increment of such a release carries its SEs exactly (`se_exact`, beside its
  `float16` plane), so every added exception holds the source's value: rebuild an
  Increment made before this version, which the splice refuses.
- **Every `build-hybrid` records `provenance.build_inputs`** (spec §2c): the digests of
  the inputs it read, its rsID policy and build rules, each Analysis's assembly, the
  variants its rsID disputes reached, and the count of rows two source origins collided
  onto (`source_alid_collisions`), whose rows a new sidecar beside the Variant Table holds
  (`variant_source_alid_collisions.npy`) and `validate` holds to the axis. Nothing a
  release answers changes. A splice reads the collision record to tell a collided
  `source_alid` from one no source observed; onto a release built before it, the splice
  infers them for that release's rows, keeps the Increment's, and its report says
  `"inferred"`.
- **`ogquery>=0.8,<0.9`** (issue #522): ogquery 0.8.0's `array_differences(eaf_logit_tolerance=)`
  compares two releases' `eaf` within a bound in logit, ADR 0112 §5's D2, which a splice's
  proof of an added Analysis uses. 0.8 carries 0.7's Genotype Store ploidy
  (opengwas/ogquery#21).
- `splice-release` requires each Y and MT Store recorded in SOURCE's Clumps, using
  `--ld-store-y ANCESTRY=PATH` and `--ld-store-mt ANCESTRY=PATH` alongside
  `--ld-store`. It checks the pinned identities before staging and uses the same
  references to rebuild Clumps and validate the splice, including with `--prove-only`.
