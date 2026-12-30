# An Analysis says what its effect means

## Status

**Accepted.** opengwasdb-stores
[ADR 0047](https://github.com/opengwas/opengwasdb-stores/blob/main/docs/adr/0047-effects-carry-a-scale-a-type-and-a-derivation.md),
accepted by the owner, Gibran Hemani (`explodecomputer`), on 30 December 2026, holds the
decisions this implements: three separate fields and their values, `log_or` without case
counts, unknown stored as missing, and no Analysis left out by default. The rest here is
implementation: the column names, which combinations are refused, how a missing count is
marked, and that `format_version` does not move.

## Context

A Store labels each Analysis's beta `sd`, `log_or` or `log_hazard`. That does not say when
beta is an interaction, when a trait's SD is unknown, or when the effects come from MTAG. About
151 of the 39,796 published Analyses are such, and nothing in the Store says which.

## Decision

1. **One new scale, `source_units`**, for a trait whose SD is not known. Its unit is spelt in
   `effect_unit`, and its `original_sd_method` is `unavailable`, which every other scale still
   refuses. Its SEs are stored undivided.
2. **Four more columns**: `effect_type`, `effect_exposure`, `effect_exposure_unit` and
   `effect_derivation`. Spec §7b holds their values and rules.
3. **Blank is not known.** Neither a builder nor a reader takes it for `additive` or `direct`.
4. **A missing case count is marked by `sample_size_kind`.** A log-scale Analysis with neither
   count must state a kind other than `case_control`. So a count somebody forgot is still
   refused, and no new column is needed.
5. **The columns are additive.** `format_version` does not move, and a manifest without them
   builds the Store it built before. A Store that uses `source_units` fails an older engine's
   `validate`, which does not know the value.
6. **One check serves manifest and Store** (`model.effect_labels`), so a build refuses what
   `validate` reports.
7. **A signed z cannot give an effect in source units.** The derived beta is per SD, so the
   reader refuses it, as it does for the log scales.

## Consequences

- Imputation, Top Hits, Clumps, Rho and P read Z, or scale the SE by a constant of the
  Analysis's own, so none of them depends on the unit.
- An SE is held as a `float16` or by a model fitted to the Analysis's own SEs. A trait in a
  very large or very small unit can pass the `float16` range; a build already counts what is
  lost to the upper end (`n_missing_se_out_of_range`). Choosing a unit that keeps SEs near 1
  is the manifest producer's.
- A joint test's P is not beta/SE. `effect_consistency_reason=joint_test_p_value` already says
  so per Analysis, so no label repeats it.
- A published Store is relabelled by `rescale-effects` (ADR 0122, spec §21.4), not rebuilt. Any
  of its rows may state labels, and `labels_only` sets them alone, moving no cell. `undo_sd`
  and `label_only` may give `source_units`. Nothing takes an Analysis out of `source_units`:
  that needs an SD, and none is known. Unknown case counts are said (`unknown`), never left
  blank, so a count somebody forgot is still refused.
- `resolve-analyses` needs no change: a `source_units` row declares `unavailable`, for which it
  estimates no SD.

## Considered options

- **One `as_reported` scale.** Rejected by the owner: it does not say what the number means.
- **A column saying the counts are missing.** Rejected: it could contradict `sample_size_kind`,
  which already says whether the N is a case-control one.
- **Reading a blank type as `additive`.** Rejected: interactions were found by their labels, so
  an unlabelled one is likely, and the Store would state something nobody checked.
