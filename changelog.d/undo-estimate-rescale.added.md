- **`rescale-effects` undoes an SD a build estimated, corrects a recorded N, and allows a
  second rescale that names the line it follows (opengwasdb-stores#643, ADR 0122 amended).**
  A new basis, `undo_estimate`, multiplies an Analysis labelled `sd` by the SD a build
  estimated and divided it by (its own `original_sd`, which the table's `sd_to_undo` must
  equal) and labels it `declared_standardised`, on the source's wording (`source_unit`) or an
  argument from its numbers (`numeric_argument`); its undone cells must imply an SD within
  15% of 1 or the row states why (`beyond_tolerance`). Any row of an Analysis that is not
  `variant_level` may record its `sample_size`, stated in its `sample_size_evidence`, with
  its `sample_size_kind`, moving `completion_reference_n` with it; a new basis,
  `sample_size_only`, does only that and moves no cell. An Analysis rescaled already may be
  rescaled again only by a row whose `follows` names the `at` of its last line; the record
  then chains its lines, and a splice keeps such a chain. A table's optional columns may come
  in any order; an unknown or repeated column is refused, naming it.
