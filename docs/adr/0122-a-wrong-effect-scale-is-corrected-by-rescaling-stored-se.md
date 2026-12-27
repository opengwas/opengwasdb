# A wrong Stored Effect Scale is corrected by rescaling the stored SE

## Status

Accepted by the owner on 27 December 2026
([#610](https://github.com/opengwas/opengwasdb/pull/610)). Issue [opengwasdb-stores#643](https://github.com/opengwas/opengwasdb-stores/issues/643);
the registry half is opengwasdb-stores ADR 0046 §10
([#646](https://github.com/opengwas/opengwasdb-stores/pull/646)). The owner, Gibran Hemani
(`explodecomputer`), asked on 26 December 2026 for the Analyses to be transformed in place
rather than rebuilt. The rest is this ADR's. Implemented by
`opengwasdb.store.effect_rescale` and `opengwasdb rescale-effects`.

Amended on 27 December 2026 (decisions 8 to 12, below): an Analysis declared standardised
that no build divided, and a residual SE plane. The owner asked that day for OGS-00009's binary
traits to be converted in place to log odds; the basis for its quantitative traits is built
for the owner's review, and is not approved.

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
converted in place to log odds.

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
    is measured on its Dense Component; a Ragged release has no grid, and is refused. Every
    refusal is reported together, by Analysis.
11. **A residual plane is rescaled through its coefficients**: the codes do not change; each
    rescaled Analysis's intercept in every `se_coefficients` (the plane's, each Indexed Variant
    Subset's, the Overflow's) moves by `log(factor)`, and each of its exact exceptions is
    multiplied, so every cell decodes times the factor. The intercept is `float32`: the run is
    refused for an Analysis whose factor it cannot carry within 5e-7 (the Top-Hit rule allows a
    copy 1e-6 from its plane). Top-Hit SEs, `float32` beside a residual plane, are multiplied and
    rounded to `float32`.
12. **A record line may carry `implied_sd`** (`sd`, `dispersion`, `cells`), where its basis read
    the cells; a reader accepts a line with it or without it.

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

### Consequences

- `--plan` on OGS-00009 (2,514 Analyses: 1,846 `linear_0_1`, 668 `divide_sd`) took 19.6 s at
  32 workers, with a 1.6 GB peak, reading at most 20,000 observed cells an Analysis. It refused
  192 `divide_sd` rows: 191 standardised already (177 continuous, 14 ordered categorical), and
  one whose dispersion is 0.554 (`ukb-b-3291`, tea intake, implied SD 166: 0.3% of it). No
  `linear_0_1` row was refused. Without them, 2,323 Analyses planned in 25.8 s: binary factors
  4.0 to 21,046 (median 145), ordered categorical 0.012 to 19 (median 1.5).
- **The 5% guard does not find every standardised Analysis.** BOLT-LMM's SEs are smaller than
  a linear regression's by its power gain, so 79 of OGS-00009's 256 rank-normalised continuous
  traits imply 0.59 to 0.95 and pass it. They are in SD Units, and `divide_sd` would be wrong
  for them; the table must leave them out. By the same gain, a `divide_sd` factor puts an
  ordered categorical trait on the scale a build that estimated its SD from these SEs would
  have used, which is not the trait's own SD. The quantitative basis is for the owner's review.
- **The dispersion check is in the trait's units**, as the build's is: a trait in large units
  is refused at a relative spread a small one passes (tea intake, above).
- SE is rounded once more, at most half a `float32` step of the intercept on a residual plane,
  and as decision 5 says on a `float16` one.
