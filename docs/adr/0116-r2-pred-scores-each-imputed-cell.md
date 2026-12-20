# A Reference-Completed 0.4.0 Store scores each imputed cell with r2_pred

## Status

Accepted. Epic [#556](https://github.com/opengwas/opengwasdb/issues/556); this ADR lands with
its first ticket, [#557](https://github.com/opengwas/opengwasdb/issues/557), which defines the
shared contract the later tickets build on.

- **Ruled by the owner, 6 December 2026** (#556): decisions 1 to 6, the epic's six rulings.
  They are settled and are not reopened in review.
- **Ruled by the orchestrator, 6 December 2026** (#557): decisions 7, 8 and 9; decision 10,
  taken in implementation, accepted at #557's review round 1, as is the 0.3 path in
  decision 6 (decided on #558).
- **Taken in implementation, 6 December 2026** (#558): decision 11, where the kernel finds
  what the rulings name.
- **Amended in place, 7 December 2026** (#565): decision 4 and the considered options. The
  owner ruled a per-Analysis observed MAF floor after #563's real-data evidence; decision 4
  had said there is no MAF floor. This ADR was unreleased, so it is amended rather than
  superseded. There is still no `r2_pred` threshold.
- **Amended in place, 8 December 2026** (#568): decision 4 and the consequences. The owner
  ruled that each Analysis's floor is recorded when its Observed-Only release is built, so a
  completion reads it rather than deriving it in a pass over every observed frequency first
  (3,520 s on OGS-00009). Still unreleased, so amended in place.
- **Amended in place, 10 December 2026** (#579): decision 11's score basis. The owner ruled
  that every Pan-UKB EUR completion fits on at most 200 components (`max_components`) and
  that each fill's r2_pred is scored on the components the fit keeps, not on the block's
  95% eigensystem; a better fit is deferred. With the fit capped at 200, fills the 95% basis
  scored 0.8–0.9 achieved 0.51 on UK Biobank and 0.29 on FinnGen
  (`docs/benchmark-output/opengwasdb_579_completion_calibration.html`). The Gram cache, which
  existed to make the 95% score cheap, is removed with it. Amended in place, as the earlier
  amendments were: the nine 0.4.0 releases completed before it say so by recording no
  `r2_pred_basis` (Consequences).

- **Amended in place, 13 December 2026** (#587, epic #579): decision 3's `n` covers the
  per-variant N a Dense release or a Hybrid's Dense Component keeps (ADR 0117), by the
  same code path Ragged completion uses: the fit and the score weight each tag by
  `a = min(1, n / reference_n)`, and an Analysis that keeps no N completes bit for bit as
  before. The completed release keeps the N (spec §12.2). Each `completion_quality`
  row records `n_observed`, the tags the fit was given, and `r2_pred_scoring`, the score's
  method (`exact`, the only one; NULL where none was scored), so a block scored any other
  way could be told apart. The CPRA checkpoint format moves from 7 to 8, and a format-7
  checkpoint, fitted at `reference_n` and counting neither, is refused by name. Still
  unreleased, so amended in place.

- **Amended in place, 14 December 2026** (#587, epic #579, owner ruling): decision 2's
  reference N, for an Analysis that keeps per-variant N (a Ragged `n` plane, a Dense or
  Hybrid Dense Component `n` grid column), is **the largest N it stores**, over every
  component, not its `sample_size`; for every other Analysis nothing changes. The fit's
  `z̃ = z × sqrt(reference_n / n)` puts the imputed Z on the `reference_n` scale, which
  assumed `sample_size` was about the Analysis's largest tag N. On real data it often is not:
  OGS-00033's GCST90239668 records 99,432 and stores N of 1,286 to 29,612 (median 28,753), so
  its imputed Z were inflated about 1.86-fold, its imputed hits at 5e-8 rose from 78 to 926,
  and 491 of them lay more than 1 Mb from any observed hit. Of OGS-00011's 955 flagged
  Analyses, 128 have their largest N under 0.9 × `sample_size` and 45 under 0.5; 11 have it
  above 1.1 ×, where `a` was capped at 1 below the top tags. The largest N is read from the
  stored codes at the completion's start (`store.largest_sample_size`; about 5 minutes on
  OGS-00011), since no release records it. `effective_n = reference_n × r` follows, so the
  completed release records each completed Analysis's reference N in a new `analyses.tsv`
  column, `completion_reference_n`, which ogquery states `effective_n` from where it is
  positive (it read `sample_size` before, and a release without the column still reads
  so). *Superseded in part, 17 December 2026 (below): a release without the column reads
  `sample_size` as the reference N only where both rules give it.* The CPRA checkpoint
  format moves from 8 to 9.

- **Amended in place, 14 December 2026** (#579, owner rulings): two consequences of the
  amendment above, for the targeted repair of OGS-00011, which replaces its affected
  Analyses by a splice instead of completing every Analysis again.
  - A release completed before the ruling records no `completion_reference_n`, and its
    reference N was each Analysis's `sample_size`. A splice adding an Increment completed
    under the ruling writes the column for SOURCE's kept rows from exactly that: a kept
    completed row's `sample_size`, blank otherwise. It computes nothing from the cells, and
    its lineage entry names the rows. The reverse case is refused (ADR 0112, amended).
    *Superseded in part, 17 December 2026 (below):* the column's absence alone does not show
    that a release was completed before the ruling (#579). For a kept `analysis_level`
    Analysis the fill is the reference N under either rule. For a kept Analysis that keeps
    per-variant N it rests on that absence alone, so it is not evidence of the rule its
    completion applied: positive evidence must be validated independently (#596), and
    opengwasdb does not check it yet.
  - An Analysis whose `n` column counts studies has no `sample_size` that describes it, so
    it is not completed at all (owner, 14 Dec): `complete-hybrid --not-imputed` leaves
    named Analyses Observed-Only, each with its reason in `provenance.completion.not_imputed`,
    blank `completed_against` and `completion_reference_n` (spec §12).

- **Clarified, 17 December 2026** (#597, opengwas/ogquery#66, epic #579): how a reader uses
  the recorded reference N. The fallback is ogquery ADR 0006 §2, as the orchestrator applied
  it to ogquery#66; the refusal follows the owner's ruling of 17 December on the proof a
  reference N's reuse requires.
  - `completion_reference_n` is `effective_n`'s alone. A row's observed `n` that falls back to
    the Analysis's figure is its `sample_size`, as ogquery ADR 0006 §2 says. Bundle 8's
    expected answers had read the reference N there, because the reader that wrote them did.
    Contract bundle 0.4.0 version 9 is regenerated with the corrected reader, and only `n`
    moves (spec §19).
  - A missing column alone is no evidence of which rule a completion applied (#579). So
    without it a reader takes `sample_size` as the reference N only where both rules give
    it: the release keeps no per-variant N, or the Analysis is `analysis_level`.
  - An imputed row of an Analysis that keeps per-variant N in such a release is refused.
    Reusing a reference N for one needs positive evidence of the rule its completion
    applied, validated independently of the column's absence (#596); a splice's fill from
    `sample_size` is not that evidence, and opengwasdb does not check it yet. So is an
    imputed row whose recorded value is blank, cut short or not spelt as the writer spells
    it (`spell_reference_n`: a whole count for an Analysis that keeps per-variant N, the
    shortest round-tripping decimal of a fractional `analysis_level` `sample_size`, as `repr`
    writes it, `1e-05` below 0.0001), or
    whose `effective_n` would overflow (spec §7a, §8, §12.2).

What this ADR changes in other documents:

- `docs/spec/store-format.md`: §12.1's binding of the
  observed MAF floors (#565), §7a's floor columns (#565) and `observed_maf_floor` (#568), §12.2 (new), §15 and §15.1 (new), §19, §8, §20.0's `analyses.observed_maf_floor` and §21.1 (#568), the component
  table of §1.1, the chunk table of §10a, §10b's arrays, §11.1's By-Variant Index table and
  §21.5's table. The spec states the schema before the code writes it: the epic's lanes land
  on one integration branch, and nothing is released until all of them are in.
- `docs/store-format-compatibility.md`: 0.4.0 `imputed` never published and refused; the
  block checkpoint formats.
- `CONTEXT.md`: **r2_pred Score** and **Effective N**.
- [ADR 0029](0029-standardise-continuous-effects-via-phenotype-sd.md): its SE-scale median
  (`se_scale_samples`) gains an optional sample size per tag. Without one its output is
  unchanged, so nothing ADR 0029 decided moves.

## Context

A 0.3-series Reference-Completed Store marks each imputed cell with a boolean `imputed` mask
and gives it an SE as if the cell had been observed in the whole sample: the scalar-N SE,
`s / sqrt(2pq)` with `s` the median of `se × sqrt(2pq)` over the block's observed tags. That
SE ignores how well the panel predicts the target, so a poorly tagged fill reads as precise.
It also ignores per-variant N: Ragged completion refused a source with an N plane, and a fit
on raw Z makes imputed betas too large wherever the tags' N differ.

No 0.4.0 Store is Reference-Completed yet. All 14 under `/data/opengwasdb/stores-0.4.0` were
Observed-Only when this was checked, on 6 December 2026. So the 0.4.0 schema can still change
without a version move.

## Decision

1. **Scope: Dense, Ragged and Hybrid** (owner). This includes 0.4.0 `complete-hybrid` and the
   0.4.0 Hybrid splice.

2. **Reference N is the Analysis's recorded `sample_size`** (owner), whatever its
   `sample_size_kind` (total, case_control, effective or variant_level), **or, for an
   Analysis that keeps per-variant N, the largest N it stores** (amended 14 December 2026,
   above). There is no new column, and the case-control scale cancels out of the SE. Completion refuses, by name, an
   Analysis that would receive fills while its `sample_size` is blank or not positive. All
   30,545 Analyses in the 14 0.4.0 Stores have one. For eQTLGen it equals the largest
   observed tag N in all 24 Analyses sampled.

3. **The precision model** (owner, calibrated below). For an accepted fill at panel EAF `p`,
   `h = 2p(1 − p)` and `r = decode(code)`:
   - the kernel fits on the reference-N scale: each tag enters as
     `z̃ = z × sqrt(reference_n / n)`, `s̃e = se × sqrt(n / reference_n)`, and the elastic net
     weights it by `a = min(1, n / reference_n)`. `n` is the tag's source N where a Ragged N
     plane exists, or a Dense or Hybrid Dense Component keeps the Analysis's column of its
     `n` grid (#587, amended below), and `reference_n` otherwise, so without one the fit is
     today's. The rest of
     the kernel (`poly_rescale`, the gate, the clamp and the region cap) is unchanged and
     runs on `z̃`;
   - `beta = z̃_imp × s / sqrt(h × reference_n)`, not divided by the score (dividing by r2
     made calibration worse: slope 0.88);
   - `SE = s / sqrt(h × reference_n × r)`, with `s` the median, over the block's observed
     tags with 0 < p < 1, of `se × sqrt(h × n)`, `n` as above. Without an N plane this is the
     scalar-N SE divided by `sqrt(r)`;
   - `Z = beta / SE` and `effective_n = reference_n × r`;
   - the SE is computed from the decoded code, never the raw score, so the stored SE and the
     reader's `effective_n` agree up to the SE codec's step.

4. **A per-Analysis observed MAF floor, and no r2_pred emission threshold** (owner; the floor
   ruled 7 December 2026, #565, amending the 6 December "no MAF floor"). Users filter on
   `r2_pred` as on an imputation INFO score, and the spec documents the calibration by band.
   An Analysis's **observed MAF floor** is the smallest `min(f, 1 − f)` over its observed
   associations with a usable frequency; a target whose panel MAF is below it is skipped,
   with no cell, no row and no score, and counted apart from the missing and the failed
   imputations (spec §12.2). An
   Analysis with no usable observed frequency is refused, by name, where it would receive
   fills. The evidence is #563's: on the composite EUR panel, which carries Pan-UKB down to
   an allele count of 50, 84.7% of OGS-00027's (eQTLGen's) imputed cells sat at panel MAF
   below 1%, where eQTLGen publishes nothing, so no held-out calibration could reach them,
   and the harness's nearest proxy, its 2,172 targets at panel MAF below 1%, covered 0.843
   with a beta slope of 0.516. The floor bounds completion to the frequencies the Analysis
   itself was measured at.
   The floor is recorded at build time (owner, 8 December 2026, #568): every 0.4.0 builder
   writes it to `analyses.tsv` as `observed_maf_floor`, derived by the same owner from the
   frequencies it stored, and a completion reads it, deriving it as before only for a source
   built before then. A completed release drops that column and records the floor it
   applied as `completion_observed_maf_floor`.

5. **The score is not rescaled** (owner). Panel shrinkage caps it at `1 − 2/sqrt(panel n)`:
   0.928 on the 771-sample HGDP+1kGP EUR panel the calibration used, which makes the SE about
   4–5% conservative for perfectly tagged targets. Production EUR completion uses #526's
   composite panel (Pan-UKB for the autosomes and non-PAR X), whose cap is near 1.

6. **The format stays 0.4.0** (owner). 0.3-series readers and writers keep `imputed`. A 0.4.0
   Reference-Completed component that carries `imputed`, or carries no `r2_pred`, is refused
   on opening. The 0.3 completion path stays byte-identical: today's SE, and fills that
   carry 255 (orchestrator, on #558).

7. **The code** (orchestrator). `code = clip(round(r2 × 254), 0, 254)`, `decode = code / 254`,
   and 255 (`R2_NONE`) is no score. **255 decodes to NaN**, and decoding never divides it, so
   no reader can read the sentinel as a score of 255/254; ogquery decodes the same way
   (ogquery#35). A score that is not finite is refused, never encoded. A fill whose code is 0
   is dropped. The array is `r2_pred`, `uint8`, fill value 255, wherever 0.4.0 had `imputed`,
   with the same shape, chunks and alignment. A cell is imputed when its code is not 255 and
   Z and SE are present. It is invalid when its code is not 255 and Z or SE is missing, or
   when its code is 0. `effective_n` is computed as `reference_n × code / 254`, multiplied
   then divided in float64, the reader's form, so engine and reader agree exactly (ruled at
   ogquery#35's review). One module defines the code for every layer
   (`opengwasdb/encoding/r2_pred.py`), and one the precision helpers
   (`opengwasdb/completion/precision.py`: `se_scale_s`, `imputed_se`, `effective_n`).

8. **`s` is ADR 0029's median, not a second one** (orchestrator).
   `opengwasdb.build.phenotype_sd.se_scale_samples` takes an optional scalar or per-tag `n`,
   applies its validity mask once, and returns exactly what it returned before when `n` is
   not given. A tag's N that is used must be finite and positive, or the helper raises: a
   caller gives a tag with no source N the reference N, never a guess.

9. **Fills carry their code from the kernel to the writer** (orchestrator). Every fill dtype
   (`PREPARED_FILL_DTYPE`, `BLOCK_FILL_DTYPE`, `FILL_RECORD_DTYPE`) has a `uint8` `r2_code`,
   kept through the block checkpoints (`f_r2`) and the fill shards. Since #558 a 0.4.0
   completion scores every fill; a 0.3 completion's carry 255, meaning not scored. The
   writer tickets refuse a 0.4.0 fill whose code is 255, because a 255 cell with Z and SE present would read as observed. The CPRA
   block checkpoint format moves from 5 to 6, and a resume refuses an older one, naming the
   format it found and the one it needs. A format-6 checkpoint also records what the fit
   read of the Analysis table, each Analysis's id and recorded `sample_size` in
   `analysis_index` order with their SHA-256, because its fills were fitted, scored and
   scaled at those reference N; a resume whose table records others is refused, naming each
   Analysis whose `sample_size` changed, and the completion restarts (the final review,
   round 2, which found a resume with a moved blank writing fills fitted at the old N).
   Format 6 is new in this release, so the binding moves no published format. A 0.3 fit
   reads no `sample_size`, so a 0.3 checkpoint records none.

10. **The 0.3 block checkpoint format moves from 3 to 4** (orchestrator, review round 1).
    The 0.3 completion shares the kernel and the checkpoint writer, so its checkpoints carry
    `f_r2` too, though a 0.3 Store holds no score. A format-3 checkpoint has no `f_r2`. Reading one
    would mean making up its codes, so a resume refuses it, as it refuses every other format.
    The cost is that a 0.3 completion interrupted before this change starts again.
    `imputed_se` is NaN at code 0 rather than infinite, because such a fill is dropped. Every
    checkpoint, an empty one included, must hold `f_r2` as `uint8`, one code per fill; one
    without it, of another dtype or of another shape (a scalar included) is refused by name,
    and a wider code is never narrowed.

11. **Where the kernel finds what the rulings name** (#558, in implementation; revised at
    review round 1, where the orchestrator ruled on each).
    - *Panel n* is each block's own sample count, from the record its panel's kind keeps
      (ruled at review round 1b): a CPRA-native panel's `cpra_panel.json`,
      `blocks[<block id>].n` (ADR 0114), taken from the manifest the panel's one gate
      verified (`OpenedPanel`), never read a second time; a panel keyed on read's
      `<block>.provenance.json`, `n_individuals`, the record the calibration used (771 on
      the HGDP+1kGP EUR panel). One owner reads both (`PanelSampleCounts.of_panel`), once,
      before any block runs; a block whose panel has neither record, or whose record is not
      an integer of at least five, is refused rather than given an assumed n. A block's
      provenance is an input of a 0.4.0 completion of a panel keyed on read only: the
      inventory's owner (`ld_panel_files.panel_input_files`) lists the inputs of the
      completion's format, and the digest, the bound inputs and the checkpoint's version
      are of that one list (review round 2). A 0.4.0 completion binds and hashes each
      record; a 0.3 completion reads none, so its inventory and digest are the ones it had
      before, and every 0.3 completion keeps its bytes. Its block checkpoints are format 4
      (¶10), so a 0.3 checkpoint left by the code before this release (format 3) is refused
      by name, and that completion restarts (corrected at the final review: an earlier
      draft said it resumes).
    - *The score's basis is the fit's components* (owner, 10 December 2026, #579; it was
      the block's 95% eigensystem, required). The fill is predicted from the components the
      Z fit kept, at `thresh` and capped at `max_components`, so the score is scored on
      those, its rows signed as the fit's are. On the Pan-UKB EUR panel with the fit capped
      at 200, the score's calibration error is 0.012 on UK Biobank and 0.037 on FinnGen on
      the fit's components, against 0.105 and 0.240 on the 95% basis. A block's Analyses with
      the same tags and weights share its factor (stores#601). Fills are scored this way
      from CPRA checkpoint format 7, and a format-6 checkpoint is refused, so no release
      holds both scores; a 0.4.0 completion records `r2_pred_basis: "fit_components"`.
    - *Refusals come before work, where the input says enough.* An Analysis without a positive
      `sample_size` is refused, by name, at the first block where it has fills to fit (a
      missing row it owns, and the four observed tags the fit's polynomial rescale needs,
      `impute.min_observed_points`), and no release is written; one
      that receives no fills completes without it, as §12.2 says (the final review, which
      found the earlier rule, refusing every Analysis to be completed before the
      destination was claimed, refused Ragged Analyses whose regions meet no panel block); a block with no panel n once the gate has read the manifest, before any
      block runs.
    - *One `s` for beta and SE.* `beta = z~_imp × s / sqrt(2pq × N_ref)` with
      `s = se_scale_s(se, p, n)`, the same `s` the SE is computed from. Without a per-tag
      N the elastic net is called exactly as before (no `sample_weight`), so the fit's
      output is the 0.3 kernel's bit for bit, and each fill's beta matches the 0.3 kernel's
      to 1e-15 relative, not bit for bit: the one `s` orders the arithmetic differently
      (accepted at review round 1b). The stored Z and SE change by design.
    - *Only the elastic net is weighted* (decision 3: the rest of the kernel, `poly_rescale`
      included, is unchanged and runs on `z~`). A weighted rescale was tried at review round
      1 and not accepted: it changes a calibrated method. Through the engine kernel on the
      eQTLGen holdout below, the unweighted rescale reproduces the calibration's weighted
      rows exactly; weighting the rescale moved the degraded slope from 0.998 to 1.003 and
      the relative RMSE from 0.293 to 0.292, and left the real-tag rows the same to three
      decimals.
    - *A 0.4.0 Dense block completes only the Analyses the release keeps fills of* (the
      ancestry-match filter, ADR 0028), since only those have a reference N. Their fills
      and quality rows were dropped at the merge before, so the release is unchanged.

## Evidence

The prototypes, their commands, data paths and per-target rows are in the epic's handoff,
`/data/opengwasdb/work/reference-completion-variable-n/` (`README.md`, `measurements.md`,
`prototypes/`, `results/`). None of it is committed here.

**Coverage by r2 band** (`prototypes/calibrate_ragged.py`). eQTLGen, the saved holdout's 24
Analyses, seed and masks: 6,002 masked targets, the production kernel at 0.90 retained
variance, the score at 0.95 with tag-N weights. Coverage is the share of
`|beta_imp − beta_true| ≤ 1.96 × SE_imp`:

| SE | all | r2 ≥ 0.8 (86%) | 0.6–0.8 (13%) | < 0.6 (2%) | true N < ½ max |
| --- | --- | --- | --- | --- | --- |
| today's (as if fully observed) | 0.936 | 0.965 | 0.788 | 0.606 | 0.706 |
| **decision 3** | **0.945** | **0.968** | **0.823** | **0.706** | **0.726** |
| decision 3 with an unweighted score | 0.944 | 0.968 | 0.816 | 0.679 | 0.719 |

This table predates the reference-N fit, so its beta is a raw-Z fit's; the SE rows are
unaffected. At r2 ≥ 0.8 the median SE relative to the source SE is 1.035, and the slope of
true on imputed beta is 1.01.

**Dense** (`prototypes/calibrate_dense.py`). UKB OGS-00009, 16 Analyses (8 case-control, 8
continuous) over 64 random blocks, 28,499 targets: beta slope 1.00, SE 1.048× the source's,
coverage 0.999, case-control as continuous. The blocks are mostly null (26 targets at
|Z| > 5).

**The reference-N fit** (`prototypes/calibrate_scale.py`, rows in
`results/scale-test-eqtlgen.tsv.gz`). *Real* uses the source tags unchanged; eQTLGen's tags
are nearly uniform in N. *Degraded* replaces a random half of the tags with a 10% subsample of
the same cohort: `z' = √0.1·z + √0.9·ε`, `n' = n/10`. Targets are those every fit filled.

| Tags | Fit | targets | beta slope (true on imputed) | relative RMSE | coverage |
| --- | --- | --- | --- | --- | --- |
| real | today (raw Z) | 6,002 | 1.011 | 0.342 | 0.945 |
| real | z̃ | 6,002 | 1.005 | 0.333 | 0.950 |
| real | **z̃, weighted by a** | 6,002 | 1.005 | 0.340 | 0.947 |
| degraded | today (raw Z) | 3,642 | **0.627** | 0.675 | 0.805 |
| degraded | z̃ | 3,642 | 0.979 | 0.308 | 0.927 |
| degraded | **z̃, weighted by a** | 3,642 | **0.998** | **0.293** | 0.929 |

With mixed tag N, a raw-Z fit makes imputed betas about a third too large: the slope of true
on imputed beta is 0.627, of imputed on true 1.346, and the median |imputed|/|true| is 1.26.
(The handoff's first draft said "37% low", reversing the direction.) The reference-N
scale removes the bias, and weighting by tag precision gives the lowest error.

**Known limitation: LD mismatch.** At low r2 the error grows with |Z|: below r2 0.8, coverage
is 0.87 at |Z| ≤ 2 and 0.36 at |Z| of 10–30. That is LD mismatch between the panel and the
cohort, which no N-based SE can absorb. Fills at r2 ≥ 0.8 cover 0.88–0.97 up to |Z| of 30.

## Considered options

- **Keep `imputed` beside a new score.** Two arrays would say one thing twice, and could
  disagree. The score's sentinel already says which cells are imputed.
- **Store the score as `float16` or `float32`.** One byte holds it in steps of 1/254, finer
  than the calibration resolves, in half or a quarter of the bytes.
- **Rescale the score, or set a score threshold.** Ruled out by decisions 4 and 5: a
  threshold hides cells a user could filter for themselves, and rescaling would change what
  the number means between panels.
- **No MAF floor** (decision 4 as first ruled, 6 December 2026). Overturned on 7 December
  (#565): the score is calibrated only where held-out observations exist, and a source with
  a MAF threshold of its own has none below it. A user could not filter out what no one had
  measured, and the rare targets were most of what one Analysis gained (#563).
- **A fixed panel-MAF floor, or a quantile of the Analysis's frequencies.** A constant would
  be tuned to one Store; a quantile would discard frequencies the Analysis did measure. The
  floor is the Analysis's own minimum, which needs no tuning. Whether Stores that publish
  rare variants also need a fixed floor is measured on one of them in #565, and is a
  decision of its own.
- **An LD-mismatch term in the SE, SSimp's Z kernel, or the Z fit at 95% variance.** Out of
  the epic's scope; each is a method change of its own.
- **Read a format-3 checkpoint with code 255 for every fill.** True for a 0.3 Store, which
  stores no score, but it is a default for data the checkpoint does not hold. Refused, as
  decision 10 says.

## Consequences

- A 0.4.0 query of a Reference-Completed release returns `r2_pred` and `effective_n` (spec
  §19), and a user can weigh or filter imputed rows by them.
- A 0.4.0 completion imputes no target rarer in the panel than its Analysis's observed
  associations (decision 4). `analyses.tsv` records each Analysis's floor and how many
  targets it skipped below it, each once; `completion_quality` the skips per block, as
  attempts; a Dense manifest's `n_missing_imputation_failed` none of them.
  `completion.below_floor` fails a release holding an imputed cell below a recorded floor,
  or imputed cells beside a blank one, `completion.imputed_eaf` an imputed cell with no
  frequency to judge, and `completion.failed_total` a record that counts a skip as a failure.
  On OGS-00027 this removes most imputed cells (#563).
- Each 0.4.0 Observed-Only release records its Analyses' floors (#568), and
  `analyses.observed_maf_floor` fails one that is not its stored frequencies' minimum. The
  completion trusts the record, so it skips the pass over every observed frequency before its
  first block; `validate` is what checks it, in the scan it already makes, on the source and
  again on the completed release, whose `completion_observed_maf_floor` it holds to the
  release's observed frequencies (#568 fix round 1), so a wrong floor a completion trusted
  is not published silently. The column moves
  no `format_version`: it is derived and rebuildable, and a release without it completes the
  same (spec §21.1).
- An imputed SE with r2 below about 0.37 becomes an exact SE exception under `int8_residual`,
  which costs bytes, not accuracy.
- A strong imputed signal at a low score can be LD mismatch rather than association; the spec
  says so (§12.2).
- The `imputed` Association Status, `n_imputed` counts, provenance names and spec prose keep
  their names. Only the stored mask array, and the code that reads or writes it, change.
- Resuming a completion begun before #557 is refused for both checkpoint series: start it
  again.
- Nine 0.4.0 releases were completed on 9 December 2026 with r2_pred on the 95% basis
  (OGS-00006, 00013, 00014, 00015, 00024, 00025, 00026, 00032 and 00033, each fitted at 0.9
  uncapped; a Hybrid records both on its Dense Component). They record no `r2_pred_basis`
  there, which is how a reader tells them apart; their
  scores overstate poorly tagged fills (on Pan-UKB EUR with an uncapped fit, calibration
  error below 0.8 was 0.148 on the 95% basis against 0.076 on the fit's). Completing them
  again rescores them. A completion stopped before #579 restarts with `--overwrite`: its
  format-6 checkpoint is refused (#579).
- `--r2-gram-cache`, `CompletionOptions.r2_gram_cache` and the cache's checkpoint fields are
  removed (#579). A checkpoint that names a cache is format 6, refused as above.
