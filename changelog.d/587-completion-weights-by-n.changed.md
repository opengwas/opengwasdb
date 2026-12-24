`complete-dense` and `complete-hybrid` complete a 0.4.0 release that keeps per-variant N
(ADR 0117), where they refused it (#587). Each `variant_level` Analysis's tags are fitted and
scored at their stored N, as `complete-ragged` already fits a Ragged `n` plane's: the tags
enter on the reference-N scale and the elastic net and the r2_pred score weight each by
`a = min(1, n / reference_n)` (ADR 0116 decision 3, spec §12.2). An Analysis that keeps no N
completes exactly as before. The completed release keeps the N: a Dense release's, or a
Hybrid Dense Component's, `n` grid on the completed axis, with the missing code at every
imputed cell, and a Hybrid's rebuilt Overflow `n` plane; a crossover takes its N into the
Dense grid. `complete-dense` no longer copies the source's `encoding.n_grid` without the grid.

Each 0.4.0 `completion_quality` row now records `n_observed`, the Analysis's observed tags in
the LD block (all given to its fit), and `r2_pred_scoring`, how its fills were scored
(`exact`, or NULL where none were); `validate` refuses a row whose audit disagrees with its
counts. Releases completed earlier have neither column and still validate. A CPRA
checkpoint from before this release (format 7 or older; the format is now 10, #599) is
refused by name, since its fills were fitted without each tag's N.

`splice-release` and `build-hybrid --increment-of` carry per-variant N, where they refused a
release that keeps it: an Increment keeps its own Analyses' N, and a splice carries each kept
and added `variant_level` Analysis's Dense grid column and Overflow `n` segment, re-indexed (the
`n` plane in windows of whole shards across the splice's workers, as its other sequences are,
#599), and proves them against SOURCE and the Increment. A splice that drops every Analysis keeping N
publishes a release declaring none.
