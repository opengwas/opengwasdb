# A wrong Stored Effect Scale is corrected by rescaling the stored SE

## Status

Accepted by the owner on 27 December 2026
([#610](https://github.com/opengwas/opengwasdb/pull/610)). Issue [opengwasdb-stores#643](https://github.com/opengwas/opengwasdb-stores/issues/643);
the registry half is opengwasdb-stores ADR 0046 §10
([#646](https://github.com/opengwas/opengwasdb-stores/pull/646)). The owner, Gibran Hemani
(`explodecomputer`), asked on 26 December 2026 for the Analyses to be transformed in place
rather than rebuilt. The rest is this ADR's. Implemented by
`opengwasdb.store.effect_rescale` and `opengwasdb rescale-effects`.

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
   `int8_residual` plane and its exceptions, or an array this command does not know) refuses
   the release. A copy missed would answer one question on the old scale and another on the new.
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
  to each Analysis's intercept and rescaling its exceptions. Left out: no release that needs
  correcting has one.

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
