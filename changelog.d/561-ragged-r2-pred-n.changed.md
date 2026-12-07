`complete-ragged` completes a 0.4.0 Ragged source with a per-association `n` plane (eQTLGen)
instead of refusing it; a 0.3 source with one is still refused. Each observed row keeps its
source N exactly, and each imputed row holds the missing code. Each block is fitted with every
tag's source N; a tag whose N the plane holds missing gets the Analysis's `sample_size`, and
each (Analysis, LD block) that does so logs how many tags. A 0.4.0 Ragged completion writes
`r2_pred` (fill 255) in place of `imputed`, in the CSR rows, the by-variant copy and the
Top-Hit tiers, so ogquery reads `r2_pred` and `effective_n` on its imputed rows. Beside an `n`
plane the SE stays `float16`, imputed SEs included. `validate` refuses an imputed row whose `n`
is not the missing code (`sample_size.imputed_missing`), and a 0.4.0 Ragged component carrying
`imputed` (`completion.score_required`). `check-observed-view` reads a 0.4.0 Ragged target's
`r2_pred`, refuses one carrying `imputed` or no `r2_pred`, and counts an invalid code once. It
holds each observed row's `n` to the source's exactly, a new failing counter `n_mismatch` in the
Ragged verdict's `totals` (0 on a pair without an `n` plane). On every layout it refuses a 0.4.0
target whose `r2_pred` is not stored as `uint8` with fill value 255, judged before any code is
read, so a wider plane is never narrowed into a code it does not hold. It reads the
Analysis-sorted sequence only; `validate` holds the variant-centric copy to it, every row's `n`
and mask codes included, by a new rule, `by_variant.planes` (`by_variant.sample` compared a
sample of 100 variants), and refuses a by-variant score plane that is not `uint8` with fill 255
(`completion.r2_pred_dtype`). A 0.3.x Ragged completion is unchanged.
