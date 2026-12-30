# A wrong Stored Effect Scale is corrected by rescaling the stored SE

## Status

Accepted by the owner on 27 December 2026
([#610](https://github.com/opengwas/opengwasdb/pull/610)). Issue [opengwasdb-stores#643](https://github.com/opengwas/opengwasdb-stores/issues/643);
the registry half is opengwasdb-stores ADR 0046 §10
([#646](https://github.com/opengwas/opengwasdb-stores/pull/646)). The owner, Gibran Hemani
(`explodecomputer`), asked on 26 December 2026 for the Analyses to be transformed in place
rather than rebuilt. The rest is this ADR's. Implemented by
`opengwasdb.store.effect_rescale` and `opengwasdb rescale-effects`.

Amended on 27 December 2026 (decisions 8 to 20, below; 13 to 20 after review): an Analysis
declared standardised that no build divided, and a residual SE plane. The owner asked that day for OGS-00009's binary
traits to be converted in place to log odds, and approved `divide_sd` for its 397 ordered-category and
count traits (opengwasdb-stores#643). Its 256 continuous traits are not to be changed. The release itself
needs the owner's separate approval.

Amended on 28 December 2026 (decisions 21 to 27, below): an SD a build estimated at a recorded
`sample_size` that the Analysis's per-variant N contradict. The owner decided that day that 75
of OGS-00011's published quantitative Analyses are corrected in place by the sample size the Store
holds for each variant (opengwasdb-stores#647); the limits are this change's.

Amended on 29 December 2026 (decisions 29 to 34, below): an estimated SD undone, a recorded N
corrected, and a second rescale of one Analysis. The owner approved 129 OGS-00011 studies for it
on 29 December 2026, and the final table of 367, those 129 among them, on 30 December 2026.
Publishing the corrected release needs the owner's separate approval.

## Context

An Analysis's Stored Effect Scale is declared in its build manifest, and nothing tests it
against the source. In OGS-00011, 240 of 3,317 Analyses look mislabelled:

- 146 log odds or log hazard Analyses were declared `sd`, so the build divided them by an
  estimated "phenotype SD" that the trait does not have;
- 94 linear models on a 0/1 outcome were stored as log odds, or as SD Units.

In each, beta and SE are off by one constant factor. Z is the source's own, so P, Top-Hit
membership, Clumps and Rho are right.

A Store holds `z` and `se`, and beta is `z * se` (spec §6). An imputed cell's SE is a
constant times `s`, the median of the Analysis's observed `se * sqrt(2pq n)`
(`completion.block`, ADR 0116), and its Z does not depend on `s`. So one factor on every
stored SE of an Analysis, observed and imputed, gives what a rebuild on the true scale would.

## Decision

1. **Stored SE is multiplied; nothing else is computed.** The release's arrays are walked, and
   every array named `se` is rescaled by its layout: the Dense grid, the Overflow in both
   orders, each Top-Hit tier, each Indexed Variant Subset. An SE stored in any other form (an
   array this command does not know) refuses the release. A copy missed would answer one
   question on the old scale and another on the new. (An `int8_residual` plane was refused
   here until decision 11.)
2. **The factor is computed, never typed.** The reviewed table gives a **basis**, and the
   factor comes from the release's own metadata:

   | Basis | Means | Factor |
   |---|---|---|
   | `undo_sd` | log odds or log hazard, divided by `original_sd` | `original_sd` |
   | `linear_0_1` | a linear model on a 0/1 outcome | `original_sd / (k (1 - k))`, with `original_sd` 1 where the build divided by none, and `k` the proportion of cases |
   | `label_only` | the numbers are right, the label is not | 1 |

   A basis the metadata contradicts is refused, such as `undo_sd` where no SD was divided by.
   `linear_0_1` is the usual first-order conversion, and is approximate.
3. **The scale columns become what a build on the true scale writes**: the two scale columns,
   `original_sd` and its method and dispersion, `sample_size_kind`, `n_cases` and `n_controls`.
   A log scale needs both counts.
4. **Once.** A linear Analysis labelled log odds is labelled log odds afterwards, so its row
   cannot show that it was corrected. `provenance.effect_rescale` records each one, and an
   Analysis it names is refused.
5. **Judged as written.** An SE that overflows, becomes 0 or leaves the type's normal range
   refuses the run, once every shard is judged, so each such Analysis is named together. A Top-Hit tier's `float32` SE is rounded as the plane's `float16` is, so
   the copies stay equal. Each shard is written whole and read back.
6. **A new release, staged and swapped**, as ADR 0118's repair is, through the same code
   (`store.release_edit`, `store.swap`). Every file the command does not write is held to its
   size and modification time, so the whole release is not validated again. Each Indexed
   Variant Subset is restamped with the new `release_id`, or the Store Reader would call it
   stale. Unlike that repair, a Reference-Completed release is accepted.
7. **A splice carries the record** (ADR 0112 §4): its lines are a sparse per-Analysis list on
   the root manifest, filtered to the kept. An Increment holding one is refused.

## Considered options

- **Rebuild the 240, as a splice's replacements.** The same answer, at the cost of reading and
  completing 240 sources again. It remains the route where Z is wrong.
- **Relabel only.** Beta and SE stay wrong, and no Stored Effect Scale means SD Units of a 0/1
  outcome.
- **Accept a factor in the table.** One mistyped factor is a silent wrong answer.
- **Rescale a residual SE plane through its coefficients.** Possible, by adding `log(factor)`
  to each Analysis's intercept and rescaling its exceptions. Left out at first: no release that
  needed correcting had one. Taken by decision 11, for OGS-00009.

## Consequences

- SE is rounded twice. Three Analyses of OGS-00011 (15.8 million observed cells) had stored SE
  times `original_sd`, rounded again, within 0.09% of the source's SE. A build's own rounding
  is within 0.05%.
- On a copy of OGS-00011 (3,317 Analyses, 193 GB), rescaling 238 Analyses took 2 min 22 s at 32
  workers, and 5 min 47 s with the host busier, with a 1.2 GB peak a process: 166 GB of SE read once, 2.67 billion stored SEs
  rescaled, 47 GB written (26 December 2026, with placeholder counts: a trial of the command,
  not a correction). A rebuild of that Store took about 40 h.
- Two of the 240 cannot be rescaled. A failed fit in each has an SE of about 6e4, six cells in
  all, that the true scale puts above 65,504, the most `float16` holds. A build leaves such an
  association out and counts it (ADR 0068). The run refuses, naming every such Analysis at once,
  and each is rebuilt instead.
- The command trusts the review. It cannot tell that a study was log odds; it checks only that
  the table and the release agree.

## Amendment, 27 December 2026: an Analysis declared standardised that was not

### Context

OGS-00009 (UK Biobank `ukb-b`, Dense, 2,514 Analyses) declares every Analysis `sd` with
`original_sd_method = declared_standardised`, because its source files say `units: SD`. Nothing
divided its SEs. Its SEs say the label is wrong for most of them: measured from the release's
own observed cells (decision 10), the 1,846 binary traits imply an SD of `sqrt(k (1 - k))`, a
linear model on 0/1 (the ratio is 0.919 to 1.004, median 1.0006), and the 412 ordered
categorical traits are on their raw codes (implied SD 0.05 to 165). Its SE plane is
`int8_residual`, which decision 1 refused. `linear_0_1` refused such a row too, rightly by its
rule then: a row labelled SD Units that no build divided claims a scale `linear_0_1` cannot
undo, unless the cells say otherwise.

The owner, Gibran Hemani, asked on 27 December 2026 for OGS-00009's binary traits to be
converted in place to log odds, and approved `divide_sd` (decision 9) for the 397 ordered-category
and count traits it accepts, in the same release; the 256 continuous traits stay as they are
(opengwasdb-stores#643). The engineering limits below, accuracy among them, were set in review of
this change and are not the owner's rulings.

### Decision

8. **`linear_0_1` accepts a row declared standardised that no build divided**, with the same
   factor, `1 / (k (1 - k))` (decision 2's, with `original_sd` 1), **once its cells agree**:
   the Analysis's implied SD must be within 15% of `sqrt(k (1 - k))`. A source that did
   standardise a 0/1 outcome implies 1, and dividing it by `k (1 - k)` would be wrong by
   `sqrt(k (1 - k))`. The basis keeps its name: the conversion is the same, and its record line
   says what was undone, its `from` columns (`declared_standardised`, no `original_sd`: nothing
   was divided) and its `implied_sd` (the outcome was on its 0/1 scale).
9. **`divide_sd`**, a new basis, to `sd`: the factor is `1 / s`, with `s` the SD the
   Analysis's observed cells imply (decision 10). The table never carries `s`. The row becomes
   what a build that estimated it writes: `original_sd` is `s` to six significant figures, the
   factor is `1 /` that value (so a later `undo_sd` is its exact inverse),
   `original_sd_method` is `estimated_from_source_maf` and `original_sd_dispersion` is the
   measured dispersion. Only a row labelled `sd` and `declared_standardised` is accepted, and it
   is refused where `s` is within 5% of 1 (nothing to undo), where the dispersion is above 0.5
   (the build's own `unstable_implied_sd` bound), or where fewer than 100 observed cells give it.
10. **The implied SD is measured by the build's estimator** (`estimate_phenotype_sd`, the
    source-MAF tier: the median of `se * sqrt(2 f (1 - f) N)`, the dispersion their MAD), with
    N the Analysis's `sample_size`, over its **observed cells only** (an imputed cell's SE is a
    constant times this median, ADR 0116, so it is no evidence), and over at most 20,000 cells
    an Analysis, the build's bound. The Dense grid is read in windows one inner chunk high, in
    van der Corput order so any prefix of them is spread along the genome, each window read
    once for every Analysis still short, across the fork pool (`store.banded_pass`). A Hybrid
    is measured on its Dense Component; a Ragged release has no grid, and each of its rows a
    basis would measure is refused by name. Every refusal is reported together, by Analysis.
11. **A residual plane is rescaled through its coefficients**: the codes do not change; each
    rescaled Analysis's intercept in every `se_coefficients` (the plane's, each Indexed Variant
    Subset's, the Overflow's) moves by `log(factor)`, and each of its exact exceptions is
    multiplied, so every cell decodes times the factor. The intercept is `float32`: the run is
    refused for an Analysis whose factor it cannot carry within 5e-7 (the Top-Hit rule allows a
    copy 1e-6 from its plane). Top-Hit SEs, `float32` beside a residual plane, are multiplied and
    rounded to `float32`.
12. **A record line may carry `implied_sd`** (`sd`, `dispersion`, `cells`), where its basis read
    the cells: a `linear_0_1` line whose guard read them, and every `divide_sd` line, which also
    carries `source_unit` (decision 15). A reader accepts those three shapes and no other.
13. **No SE past the format's bound.** A release holds no SE above 65,504 (spec §15). A rescaled
    floating-point SE, a Top-Hit tier's or a residual plane's `float32` exception included, is
    judged against it as it is multiplied, and the run refused naming each Analysis, as the
    `float16` path is. A residual plane's predicted cells are bounded without decoding one
    (`store.se_bound`): a predicted code is at most 127, and a predicted cell's frequency is
    one of a `float32` plane's own values, within the EAF codes' range of its variant's
    `eaf_baseline` (observed), its `eaf_reference` (imputed) or in `eaf_exception_value`, so
    `log(2 f (1 - f))` is at least its value at the most extreme of them. A residual end is
    rounded to `float32` as a reader rounds a cell; one that rounds to 0 or 1 stands for the
    cells just inside it and becomes the nearest `float32` inside. An array of frequencies of
    a kind the bound cannot classify makes it infinite. Each array is reduced once to its
    extrema, in whole inner chunks across the fork pool, an array two planes share included.
    An Analysis whose bound, times a factor above 1, crosses 65,504 is refused at the plan,
    with every other fault.
14. **Counts the release holds are not restated otherwise.** Where `analyses.tsv` holds
    `n_cases` or `n_controls`, the table's must be blank or equal: OGS-00009's heart attack was
    offered, in a review's probe, with 8,554 cases where the release holds 10,693, which would have inflated its
    effects by 24%.
15. **`divide_sd` needs the unit its source measured the trait in**, in a `source_unit` column
    the table adds for it (and refuses on any other basis). The numbers cannot tell a trait in
    raw units from one rank-normalised before its model: decision 9's 5% guard passes 79 of
    OGS-00009's rank-normalised traits, and would have multiplied standing height's effects by
    1.586. A unit that is missing, or says SD, standardised, z-score, rank or normalised, is
    refused. It becomes the row's free-text `original_effect_scale` (§7) and is recorded on the
    line: the result is per SD as estimated from the study's own SEs, of a trait measured in
    that unit.
16. **Frequencies from a panel are not measured.** A row whose `eaf_source` is
    `reference_panel` is refused before either measurement: the build would estimate its SD by
    `estimated_from_reference_maf`, not the source-MAF tier decision 9 records.
17. **Every row that cannot be measured is refused with the rest**, a missing N included,
    rather than stopping the plan at the first.
18. **An interrupted `--into` restarts.** A run that writes a new release and dies before
    publishing leaves its staged copy alone; the next removes it (`store.swap`'s
    `recover_interrupted_publish`), where the swap's recovery, expecting an original beside
    it, refused.
19. **A run holds its destination from recovery through publication** (`store.swap`'s
    `held_for_run`): an exclusive `flock` on `.<name>.rescale-effects.lock` beside the
    destination, one per destination, so runs to others in the directory go on. A second run
    is refused at once, naming the first, rather than queued behind it. The parent-directory
    lock (`destination_lock`) still covers each rename. Two overlapping `--into` runs had
    shared the stage path: the second removed the first's stage and the first published the
    second's copy under its own success.
20. **A stage is removed only with proof this command made it.** The lock's file records a
    stage before one is made and is cleared once it is published, swapped or removed; it
    outlives a run that dies with a stage. Recovery removes a stage or backup only where a dead
    holder's record says so, and refuses anything else at those paths, untouched. A source at
    the stage, backup or lock path is refused before anything is settled: recovery had removed
    a valid release given as the source there. `repair-sample-sizes` (`ReleaseSwap` with
    `recover_interrupted_release_swap`) and the array swaps of `repair` and `reencode`
    (`recover_interrupted_swap`) have the same fault; they are not changed here.

### Considered options

- **A new basis name for decision 8** (say, `linear_0_1_declared`). Rejected: the factor is
  the same `1 / (k (1 - k))` with no SD undone, and two names for one conversion invite a
  table that picks the wrong one. What differs is the guard, which the row's state selects.
- **Take `s` from the table, measured by the reviewer.** Rejected for the reason decision 2
  gives for a typed factor. The table's reviewer measured OGS-00009 from the VCFs (a MAF 0.05
  to 0.95 filter); the engine's estimate is within -0.3% and +0.9% of theirs.
- **Read every observed cell.** Not needed: a build draws 20,000, and the median of 20,000 is
  as good as the median of 9.8 million for this purpose. Reading OGS-00009's planes whole is
  hours (validation's association scan); the sample is seconds.
- **A relative dispersion check** (MAD over the median). It would judge a trait recorded in
  large units as it does one in small; but it is not the check a build applies, and this
  amendment does not change that check. See Consequences.
- **Decode every residual cell to judge the bound (decision 13).** Exact, and about 35 minutes
  on OGS-00009 at 32 workers (its frequencies decode at about 1 µs a cell), for a correction
  that takes about a minute. The bound reads 1-D arrays: 2.7 s on OGS-00009 and 1.9 s on
  OGS-00016 at 32 workers, no worker above 0.26 GiB; its largest value on OGS-00009 is 105,
  1/600th of 65,504. It is an upper bound: an Analysis whose bound crosses may hold no cell
  that does, and is refused all the same.
- **Wait on a held destination** rather than refuse (decision 19). Rejected: a run can hold
  one for minutes, and a second that waits silently and then finds the destination published
  is refused anyway.
- **Transform OGS-00009's 494.7-million-entry exception shard in bounded runs** and verify it
  in bands, and **coalesce the measurement's exception reads by chunk** across windows. Not
  taken in review: the whole correction takes 68 seconds and 7.6 GB.

### Consequences

- `--plan` on OGS-00009 (2,514 Analyses: 1,846 `linear_0_1`, 668 `divide_sd`, its 412 ordered
  categorical rows stating `ordered category code` and its 256 continuous ones no unit) took
  30.7 s at 32 workers, with a 2.5 GB peak, reading at most 20,000 observed cells an Analysis
  and each residual plane's frequencies for decision 13. It refused 271 `divide_sd` rows: the
  256 continuous ones for want of a `source_unit` (decision 15), 14 ordered ones standardised
  already, and one whose dispersion is 0.554 (`ukb-b-3291`, tea intake, implied SD 166: 0.3% of
  it). No `linear_0_1` row was refused, no count contradicted the release, and no bound crossed
  65,504. Without them, 2,243 Analyses planned in 34 s: binary factors 4.0 to 21,046 (median
  146), ordered categorical 0.012 to 19 (median 1.5). OGS-00011's approved table (224 rows,
  `undo_sd` and `linear_0_1`) still plans whole, in 5.5 s.
- Rescaling those 2,243 on a reflinked scratch copy of OGS-00009 took 67.6 s at 32 workers,
  read 2.26 GB, and peaked at 7.6 GB: the one shard holding all 494,694,278 exceptions is read,
  multiplied, written and read back whole by one worker (see Considered options).
- **Accuracy is the plane's own half step**, accepted in review of this change. A residual plane stores
  each SE to within half its step of the source's (`exp(step / 2)`: 0.197% at
  `residual_range` 0.5), and a rescale multiplies that error, adding none: ten rescaled
  OGS-00009 Analyses (about 5,000 observed cells each), against their source VCFs times the
  factor, are within 0.197%, as the original release is against its source, and at most
  3.1e-7 from the original release's SE times the factor.
- **The 5% guard does not find every standardised Analysis.** BOLT-LMM's SEs are smaller than
  a linear regression's by its power gain, so 79 of OGS-00009's 256 rank-normalised continuous
  traits imply 0.59 to 0.95 and pass it. They are in SD Units, and `divide_sd` would be wrong
  for them: decision 15 asks the table for the source's unit, which no reviewer can state for
  them. By the same gain, a `divide_sd` factor puts an ordered categorical trait on the scale a
  build that estimated its SD from these SEs would have used, which is not the trait's own SD.
  The owner approved the quantitative basis for the ordered-category and count traits only.
- **The dispersion check is in the trait's units**, as the build's is: a trait in large units
  is refused at a relative spread a small one passes (tea intake, above).
- SE is rounded once more, at most half a `float32` step of the intercept on a residual plane,
  and as decision 5 says on a `float16` one.

## Amendment, 28 December 2026: an SD estimated at the wrong sample size

### Context

A build estimates an Analysis's phenotype SD (ADR 0029, the source-MAF tier) with its
recorded `sample_size`, even where the source has an N per variant. In OGS-00011 that
scalar contradicts the file's own N for 155 published quantitative Analyses
(`n-published-verdicts.tsv`, opengwasdb-stores#647), so each was divided by an SD that is
off by about `sqrt(sample_size / n)`. Measured from the release's own cells at each one's
stored N, the stored effects of GCST90012043 have an SD of 0.33 where 1 is right. Z, P and
Top Hits are unaffected.

The owner, Gibran Hemani, decided on 28 December 2026 (opengwasdb-stores#647) that the 75
whose file N is right are corrected in place, using the sample size the Store holds for
each variant, with `sample_size` left as recorded; that the 30 whose recorded total is
right are left; and that those still unclear are left and named in the erratum unless a
paper settles them. The limits below were set in this change, not by the owner.

Measured since, by the data session's count: 37 more published studies, among 533 judged
free of other faults, are over 10% off at their own N, and so are 22 of the 202 testable
Analyses of the splice that follows, their recorded total being the largest n while most
variants have far fewer (GIANT's waist and BMI studies record 322,154 against a typical
233,524). The plan is one in-place correction, after that splice, of the 69, the 22 and
those of the 37 found sound, so `correct_sd` must work on a spliced Store.

### Decision

21. **`correct_sd`**, a new basis, to `sd`: the factor is `original_sd / (original_sd s)`,
    with `s` the SD the Analysis's observed cells imply by decision 10's estimator, read in
    the same bounded pass, with each cell's own stored N (`encoding.n_grid`, ADR 0117, read
    in the same windows as the planes) in place of `sample_size`, over the cells that hold
    one and whose minor allele frequency is at least 10% (decision 27)
    (`build.phenotype_sd.estimate_at_each_n`, the median of `se * sqrt(2 f (1 - f) n)`).
    `original_sd s` is written to six significant figures, and the factor divides the old
    `original_sd` by that figure, so a later `undo_sd` is exact. `original_sd_dispersion`
    becomes the new measurement's, in the trait's units (`original_sd` times its MAD);
    `original_sd_method`, `original_effect_scale` and `sample_size` stand. The table never
    carries `s`.
22. **It is refused, by Analysis and with every other fault**, where the release keeps no
    per-variant N for the Analysis (its stored N do not vary, so it is `analysis_level`)
    and the table types none (decision 26), where its N column was opted out
    (`provenance.sample_size.excluded`, named with its reason) and no N is typed, where its `original_sd_method` is not `estimated_from_source_maf` (an SD from
    a panel's frequencies included), where its `eaf_source` is `reference_panel`, where
    `s` is within 5% of 1, where the dispersion in the trait's units exceeds 0.5, or where
    fewer than 100 cells give it. The 5% is the estimate's own reproducibility: OGS-00011's
    800 `variant_level` Analyses estimated from source frequencies, measured again at their
    recorded `sample_size` (1 by construction), are within 5% of 1 for 94%, within 1% for 87%.
    Measured as decision 27 measures, at each one's own N above 10% frequency, a limit of
    5% would let 298 of those 800 (37%) be corrected and one of 10% 183 (23%); the 115
    between hold none of the 106 of the 112 published studies the probe covers, whose
    nearest is 10.05% from 1 (GCST90435416). The 183 are not the studies the command can
    correct: 106 are those listed, 66 are refused by their interaction labels (decision
    24), and 11 have no reviewed row (GCST007429, GCST007431, GCST007432, GCST007436,
    GCST90239649, GCST90239661, GCST90239667, GCST90239670, GCST90267578, GCST90435417,
    GCST90672019; GCST007431's verdict is that its recorded N is right). Six of the 66 say
    "main effect" (GCST90624167 to GCST90624172, blood pressure by short or long sleep): their
    source's notes give the main genetic effect of the 1 df GxE model, `Y ~ G + E + G x E`,
    whose SE depends on how common the exposure is as well, so the label rule refuses them
    rightly. The same cells at the recorded `sample_size`
    lie beyond 5% for 167 (21%) and beyond 10% for 78 (10%): above 10% frequency the
    recorded N no longer gives 1 by construction, the build having taken every frequency.
    The 5% stands: a 10% limit would refuse GCST90013422, whose typed N gives 0.947
    (decision 26), 5.3% from 1, while its source's own factor agrees with this one to
    0.03%. The limit refuses; it chooses nothing: only a reviewed row is corrected.
23. **The table states its evidence** in `stored_n_evidence`, a column after `source_unit`
    (and refused on any other basis): why the stored N, not the recorded total, is the
    study's. Loh's BOLT-LMM studies put the effective N in their file's `n`, and there the
    stored N is the wrong one; the numbers alone cannot always tell. A row without it, or
    whose evidence says effective, Neff or BOLT, is refused. It is recorded.
24. **An interaction or joint test is refused** where its `analysis_label` says so
    (`interaction`, `2df`, `joint test`, `GxE`; 169 of OGS-00011's labels, none of them a
    body joint): an interaction term's SE also depends on how common the exposure is, so
    the SD its cells imply proves nothing about the trait's.
25. **Both SDs are reported.** The same cells are measured at `sample_size` too, and
    `--plan` and the record line carry both: the line's `implied_sd` adds `n` (the least,
    median and most stored N it used), and the line adds `implied_sd_at_sample_size` and
    `stored_n_evidence`. A reader tells this fourth shape from decision 12's three by its
    basis, and refuses an `implied_sd` with `n` on any other.
26. **A typed N, for an Analysis whose release keeps none per variant.** Where every row of
    its file holds one N, ADR 0117 stores no per-variant N, and six of the 75 are so. The
    table may then give that N in `n`, a column after `stored_n_evidence`: a whole number
    of people, refused where the release keeps per-variant N for the Analysis (it is then
    measured at its own), where it is no whole number, and on any other basis. Its
    Analysis's observed cells are measured as if each stored it, with decision 21's
    estimator and decision 22's limits; an Analysis whose N column was opted out may be
    given one too. The line records it as typed (`n`, a string), and its `implied_sd`'s
    `n` is that N least, median and most, which a reader holds it to. The typed N must be
    a number its row's `stored_n_evidence` states (with or without thousands separators,
    never a decimal's digits), and no more people than the release records for the study:
    its `sample_size`, and its `n_cases` and `n_controls` together where it holds both.
    GCST90013422 typed 39,410, twice the 19,705 its evidence states, planned 0.747 where
    1.056 is right, past both limits; it is refused, as half of it is. Below the total,
    the fault corrected is the N the SD was estimated at. Equal to it, the N stands and
    the fault is the frequencies the SD was estimated over, and the evidence must say so
    (frequency, rare, MAF): GCST90824165 (HIV set-point viral load) has no n column and a
    right total, 10,723, and its SD of 1.41977 was pulled up by rare variants' SEs; typed
    10,723, it plans 0.942195 above 10% frequency on the live OGS-00011, against the data
    session's 0.94341 (-0.13%). Above the total is a recorded total to correct instead,
    and is refused. **What this cannot
    catch:** a typed N its evidence states that is not the file's one N (another figure
    the evidence quotes below the total, such as a cohort's or a case count); evidence
    that misreads the file; or a file whose one N is not the N its model used (decision
    23's effective N). The command never reads the source file: a typed N is as right as
    the reviewer's reading of it, which is why the evidence is recorded beside it.
27. **Only cells of a minor allele frequency of at least 10% are measured.** This departs
    from the build's estimator (decision 10, ADR 0029), which takes every frequency, on
    purpose. In some studies rarer variants have SEs far larger than their N explains
    (Surendran's three, about five times below 5% frequency, by the data session's
    tracing), and they pull the median up; above 10% the SD is 1.00 at every N. Measured
    over all variants above 1%, seven of the published studies would be under-corrected by
    5 to 10% (the data session's figure). In the Store, the SD over every frequency of the
    same windows exceeds the one above 10% by more than 5% for 10 of the 112, by 7.5% at
    most (GCST005348). The bound of 20,000 cells counts the cells above the floor; every
    usable cell read up to the last of them is measured too, at its own N, and reported
    beside it (`implied_sd_all_frequencies`, on `--plan` and the line), so a reviewer sees
    where the two disagree. The floor is recorded on the line (`implied_sd.maf_min`,
    `0.1`). An Analysis with fewer than 100 cells above it is refused. `divide_sd` and
    `linear_0_1` keep the build's estimator.
28. **Frequencies from a panel are measured where the panel is the study's ancestry's and
    the SD is flat.** By the orchestrator's ruling of 28 December 2026, which carries out the
    owner's approval that day to correct the 22 spliced studies, a `correct_sd` row whose SD a
    build estimated from a panel's frequencies (`estimated_from_reference_maf`, its
    `eaf_source` `reference_panel`, ADR 0123) is measured from the cells that hold them, as
    decision 16 otherwise refuses, on three conditions: the release records the panel it was
    completed on (`provenance.completion`'s `ld_panel_id` and `ancestry`) and its ancestry
    is the study's `assigned_ancestry`; the row's `stored_n_evidence` names that panel and
    ancestry; and the SD is flat across the minor allele frequency bands 10–20%, 20–30%,
    30–40% and 40–50%, each within 2% of the SD over them all and from at least 100 cells.
    Where a panel's frequencies differ from the study's, the SD they imply drifts with
    frequency; flat, the ratio to the SD estimated at the recorded total no longer depends
    on them. The bands, and the limit, are on the line (`implied_sd_by_frequency`) beside
    the panel (`frequency_panel`), and a reader holds each band to the limit. Of the 106
    published OGS-00011 studies corrected from their own frequencies, the bands depart from
    the SD by a median of 0.56% and 25 by over 2% (4.9% at most); ieu-a-1006 and ieu-a-29,
    read from their files on OGL-00007 (Pan-UKB EUR), by 0.3% and 0.15%. The tier,
    `estimated_from_reference_maf`, stands. Every other panel-frequency row is refused as
    before. ieu-a-29's own source is in SD scores against an external growth reference (van
    der Valk 2015, PMC4447786), so its right correction undoes the build's division, a
    basis this command does not have (`undo_sd` gives log scales only); see Consequences.

### Considered options

- **Estimate from per-variant N at resolve.** The lasting fix: a build would then never
  write the wrong SD. It changes `resolve_manifest.py` and `resolve.py`, on which the
  registry's receipts rest, and the SD of every Store built since: of the 533 published
  studies the data session judged free of other faults, 37 are over 10% off at their own
  N, and so are 22 of the splice's 202 testable Analyses. It is the next engine change
  after the splice, which goes ahead on 0.47.0 unchanged.
- **Take the factor from the verdict file** (`recorded_over_right_sd`). Rejected for decision
  2's reason; it is the yardstick the result is compared with.
- **Leave an `analysis_level` Analysis uncorrected.** The Store does not hold its one file
  N (ADR 0117 keeps none for an N that does not vary). Rejected for decision 26: the N is
  typed, with its evidence, and measured by the same estimator and limits.

### Consequences

- **ieu-a-29 is not corrected by `correct_sd`.** Its paper standardised birth length with
  Growth Analyser into sex- and gestational-age-adjusted SD scores against the North-European
  1991 reference, and its betas are SD scores; the paper gives no SD in cm, so OpenGWAS's
  unit "SD (cm)" and SD of 1.96 are its metadata alone. The build divided those betas by an
  SD of 1.1999 estimated at the recorded total; the right factor is that 1.1999, back to SD
  scores, where `correct_sd` would give 1.1354, the SD its cells imply at their own N being
  1.0567. That 5.7% is within the estimator's reach on a trait whose SD is 1 by
  construction: EGG's birth weight, z-scored within each study, measures 0.956 (ieu-a-27)
  and 0.993 (ieu-a-1083) by the same estimator on the same panel. Until a basis that undoes
  an estimated SD to `sd` exists, it stays uncorrected and is named in the erratum.
- **With the floor of decision 27**, `--plan` on the live OGS-00011 of the 112 published
  studies (the 75 and the 37, each with its stated evidence; the six of one N typed), 28
  December 2026, at 32 workers: all 112 plan, at factors 0.649 to 3.170, within -0.26% to
  +0.55% (median +0.01%) of the factor the source file itself gives above 10% frequency at
  its own per-variant N (`manifest_sd / own_common`, `n-common.tsv`). Each measured 20,000
  cells above the floor, from at least 25,164 read; the largest dispersion in the trait's
  units is 0.050. GCST90012043 goes from an `original_sd` of 3.388 to 1.069, GCST004488
  from 0.665 to 1.025, GCST90013422 (typed 19,705) from 1.119 to 1.059. Cold, on a host
  at load 130, planning took 18 min 28 s; the same table again took 2 min 42 s; the
  parent peaked at 0.44 GB.
- **The side tables are read once.** A window's decode looked its cells up in the EAF
  and SE exception tables and the Z overflow through the reader's lazy tables, which
  bisected each table on disk in every worker and read the same chunks again for every
  window: on six windows of the first round, 701 MB of exception chunks for 17 MB that
  held them (N2 review, round 1). Now each round's chunks are found from the ends of
  those already read, read whole by one worker each, the entries of the Analyses still
  measured kept, and each window handed its own (`store.exception_runs`); a test counts
  every chunk read once, by one worker, and none by a window's worker. For the 112 (16
  workers, 28 December 2026), each plan read every one of the EAF table's 10,103 chunks
  once (the sparse Surendran studies' late rounds sample the whole grid), at the same
  factors to the last digit: 75.5 s with OGS-00011's 176 GiB evicted from the page cache
  and 64.4 to 105.9 s warm (host load 34 to 93), against 116.9 s evicted and 128.4 to
  153.8 s warm before (load 50 to 54); the parent's peak went from 0.48 to 1.06 GB.
- Before the floor, at every frequency (the figures below), on scratch tables built from
  the verdict file (opengwasdb-stores#647), at 32 workers on a shared host:
  - **The 75 "file n right"**: 69 plan; their factors, 0.643 to 3.077, are within -0.96% to
    +1.41% (median +0.57%) of each one's `recorded_over_right_sd`, the factor the source
    file gives with its own per-variant N. Measured at the recorded `sample_size` the same
    cells give 0.980 to 1.003, as they should. The other 6 hold one N on every row, so the
    release keeps none for them, and are refused (GCST90013422 among them: its file gives
    1.06 at its N and 1.12 at the recorded total). Planning took 83 s, of which 40 s is the
    measurement's 128 windows (cold chunk reads in the Association Reader); the parent
    peaked at 0.3 GB.
  - **The same 6, each given its file's one N (decision 26)**, plan too: factors 1.054 to
    2.101, within -0.22% to 0.00% of `recorded_over_right_sd`, the recorded `sample_size`
    giving 1.000 to 1.002 on the same cells, dispersion at most 0.016. GCST90013422 measures
    0.949 at 19,705, so its `original_sd` goes from 1.119 to 1.061. Planning them took 28 s.
  - **The 30 "recorded right"**: 29 are refused, 22 for holding no per-variant N and 7 as
    interaction tests; GCST007431 would plan, at a factor of 0.897. Its stored N is the
    wrong one by its verdict, so only a reviewer's `stored_n_evidence` stops it.
  - **The 50 "unclear"**: 43 are refused (13 hold no per-variant N, 29 are interaction tests,
    GCST90446645 measures 0.984 at its own N); 7 would plan, at 0.897 to 1.301.
- The SD at each cell's own N is steadier: GCST90012043's dispersion is 0.021 at its stored
  N and 0.253 at the recorded 21,758.
- A full scratch rescale on a reflinked copy of OGS-00011, the 216 approved rows and the 69
  together (285 Analyses), before the floor (which changes the factors, not the write),
  took 16 min 22 s at 32 workers with the host's load at 45 to 95
  (the 238-row trial of 26 December took 2 min 22 s to 5 min 47 s), read 166.6 GB of SE once,
  rescaled 3.44 billion SEs and peaked at 1.25 GB a process; the copy was then deleted.
- Ten of them, before the floor, against their sources (GCST004488, GCST005314, GCST006679, GCST90011996,
  GCST90012030, GCST90012043, GCST90012050, GCST90012055, GCST90012061, GCST90012079; about
  3,500 to 4,000 observed cells each, sampled from the source and found by CPRA): the
  rescaled SE over the source's SE divided by the SD the whole source gives at its own
  per-variant N has a median of 0.9937 to 1.0082, and its 1st to 99th percentiles lie within
  0.07% of that median; |beta| alike. The offset is the estimate's: 20,000 on-panel cells
  of the Dense Component against every row of the source.
- An Analysis a splice added, its index after SOURCE's, is measured by its own column of the
  spliced Dense grid, and every SE it has, Dense, imputed and Overflow alike, takes the
  factor (`tests/test_effect_rescale.py`).

## Amendment, 29 December 2026: an estimated SD undone, the recorded N, a second rescale

### Context

The owner approved undoing the build's division for 129 OGS-00011 studies whose effects
were per SD at their source (opengwasdb-stores#643): a build had estimated an SD for each
and divided by it, so each is stored per SD of an SD. Nineteen
`analysis_level` studies record a sample size their papers contradict, and six of the
129 (ieu-a-792 to 797) are among them. Some of the 129 were rescaled already (GCST90239655
by `correct_sd`, whose listed SD of 1.24335 the correction of the 114 moved to 1.10438), and
the command refused a second line for any Analysis. The fixed table headers could not hold
the new columns. ieu-a-29 (above) has the same fault, but is not among the 129. The
orchestrator's rulings of 29 December 2026 settle what follows. Effects in their source's own
units, and the interaction studies that need them, are not part of this amendment.

Since then the owner approved 238 more on the same evidence (30 December 2026), 367 in all. The
counts of the 129 below are those the limits were set from. Over the 367, 294 imply an SD within
15% of 1, and 73 rest on an argument from the numbers. Rehearsed on a private copy of OGS-00011
(16 workers, 299 s, 3.9 GB peak), all 4,251,427,747 finite SE cells of the 367 are the old value
times the factor in the stored type, the other 94,881,458,851 are unchanged, and the effects
agree with the published files of all 367.

### Decision

29. **`undo_estimate`**, a new basis, to `sd` only: the factor is the release's own
    `original_sd`, for an Analysis labelled `sd` whose `original_sd_method` says a build
    estimated it (`estimated_from_source_maf`, `estimated_from_reference_maf`,
    `estimated_from_beta_distribution`); an SD the source gave is the study's, and is
    refused. The row states the SD it undoes (`sd_to_undo`), refused unless it is the
    release's, so a list kept from before a correction cannot undo an SD the cells no longer
    carry. The columns become what a build of a source per SD writes: `declared_standardised`,
    `original_sd` and its dispersion blank, `original_effect_scale` `sd`.
30. **Evidence that it was per SD**: the source's wording (`source_unit`, which must say SD,
    standardised, z-score, rank or normalised), or, where the paper has none, an argument from
    its numbers (`numeric_argument`, which must state one), never both; thirty of the 129 rest
    on numbers alone. The line records which.
31. **A guard of 15%, with a stated reason beyond it.** The undone cells, measured above 10%
    frequency at each cell's own N or at the one N the row ends with, must imply an SD within
    `UNDONE_WITHIN` (0.15) of 1, or the row says why not (`beyond_tolerance`), which the line
    records; a reason where none is needed is refused. 102 of the 129 are within it, 66
    within 5%; a trio model's conditioning raises an SE without the effect being on another
    scale (GCST90275192 implies 2.14). An interaction or joint test is refused, as decision
    24 refuses it for `correct_sd`.
32. **The recorded N on any row, and `sample_size_only`.** A row of an Analysis whose
    `sample_size_scope` is not `variant_level` may record its `sample_size`, whole, stated in
    its `sample_size_evidence`, and its `sample_size_kind`; `completion_reference_n` moves
    with it where the release holds it. An `analysis_level` Analysis's imputed beta and SE
    do not depend on its N, which cancels from both (`completion.precision`), so no cell
    moves. The N is applied before the factor is judged: a row is measured at it, and a
    `correct_sd` row's typed `n` must equal it; an `undo_estimate` row of an Analysis without
    per-variant N whose N is no whole number is refused, having none to be measured at.
    `sample_size_only`, factor 1, does only this, and keeps the scale and the counts. One
    table carries both kinds of row, in one step.
33. **A second rescale follows the line it names.** An Analysis whose cells a line rescaled
    is refused, as before, unless its row names in `follows` the `at` of its last line; the
    same table run again then names a line that is no longer last, and is refused as the
    guard against a factor applied twice always refused it. The release's row must be what
    its lines wrote, each column as the last line that wrote it left it. A row of a basis
    that moves no cell (`label_only`, `sample_size_only`) is never a second rescale: it needs
    no `follows`, and is refused one. In the record each later line starts from the one
    before it, and a line of a basis that moves cells carries `follows` exactly where it
    rescales again; a splice keeps such a chain (`CHAINED_RECORDS`) and refuses a broken
    one, by the record's own check, and the command holds the record it would write to that
    check before it writes a cell, so it never publishes one no later run could read
    (independent review of 6276b5b5, 30 December 2026).
34. **A table's optional columns are named, not placed**: any of them, in any order, each
    once; an unknown or repeated column is refused, naming it, and each is refused on a row
    whose basis does not read it.

### Considered options

- **Leave the Stored Effect Scale blank beside a blank method** (spec §7: not standardised,
  scale unknown). Rejected: the unit is known, a blank fails the registry contract
  (`REQUIRED_COLUMNS`), and a rebuild's resolver takes a blank as `sd` and would divide again
  (`resolve_manifest.py`).
- **`label_only` to `sd`** after a manual SE edit. Rejected: it writes no factor, so the
  record would not say what was multiplied.
- **Rebuild the 129 and the 19 from their sources.** Rejected: OGS-00011 is repaired in place
  (expensive Stores are repaired, not rebuilt), and the factor is exact.

### Consequences

- ieu-a-29 now has a basis that undoes its estimated SD; it is not among the 129 the owner
  approved, so it stays uncorrected until a reviewed table lists it.
- A record may name an Analysis more than once; every reader of it goes by `record_faults`.

## Amendment, 30 December 2026: an SD that is known, not measured

### Context

OGS-00011 and OGS-00033 hold interaction Analyses (a variant by sex, by depressive symptoms, by
fish oil use) whose SE a build divided by an SD it estimated from their cells. That estimate
assumes a main effect's SE. An interaction's SE also depends on how common its exposure is, so
the SD it implies is about the trait's over the exposure's, and dividing by it left the effects
in no unit. Every basis that could undo it measures the same cells, and so refuses an
interaction (decisions 24 and 31). What is known is the trait's SD: its authors standardised it,
or it is published, by them or by another study of the trait.

The owner ruled on 30 December 2026 that an Analysis is converted only with a published SD, or
one measured from a matching study, and that how it was obtained is recorded
(opengwasdb-stores ADR 0047, decision 2).

### Decision

35. **`known_sd`**, a new basis, `sd` to `sd`: the factor is the release's `original_sd`, or 1
    where no build divided it, over the `trait_sd` its row states. It reads no cell, so an
    interaction, a joint test and an Analysis with panel frequencies are all accepted.
36. **The row states its evidence**, `trait_sd_evidence`, which must hold the number itself, so
    that a typed SD and the words it came from cannot disagree. `1` is a trait the study
    standardised before its model, and its evidence is the study's wording.
37. **It writes what a build given that SD writes**: `declared_standardised` and no SD for `1`,
    else `source_provided` and the SD. An SD from a matching study is `source_provided` too: the
    vocabulary separates an SD that was given from one estimated from the release, and the
    record's evidence says who gave it.
38. **Refused** off the `sd` scale, and for an Analysis whose source provided its SD already.
    The record's check recomputes the factor and the columns from `trait_sd`.

### Considered options

- **Let `undo_estimate` take an interaction.** Rejected: its guard measures cells that are no
  evidence here, so it would need a reason beyond its tolerance on every row, and it cannot give
  an SD other than 1.
- **Label them `source_units` instead.** Kept for a trait whose SD nobody states. Where it is
  known, per SD is the scale the rest of the Store is on.
- **A new `original_sd_method` for a matching study's SD.** Rejected: a format change for a fact
  the record already holds.

### Consequences

- A wrong `trait_sd` is not caught by any measurement. The reviewed table is the guard.
