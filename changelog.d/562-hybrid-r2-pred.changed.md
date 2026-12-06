`complete-hybrid` writes `r2_pred` (fill 255) in the 0.4.0 Dense Component in place of
`imputed`; the Ragged Overflow stays mask-less, observed by construction. A panel crossover
folded from the Overflow into the Dense Component is an observation: code 255, no score. The
0.4.0 Hybrid splice (`splice-release --add`, `--drop` and its proof) carries `r2_pred` and
reads a cell as imputed where its code is not 255. `completion.score_required` now covers every
layout, and no longer keeps a set of them. `check-observed-view` on a 0.4.0 Hybrid names a
present crossover that carries a code `crossovers.observed_marked_imputed`. A 0.3.x Hybrid
completion and splice are unchanged.
Clumping reads a 0.4.0 Top-Hit tier's `r2_pred` codes as imputed only where the code is not 255;
it had cast the raw codes to boolean, marking every row of a completed 0.4.0 Store imputed.
