`complete-hybrid` writes each panel crossover in the Dense pass's band write, in the one
write of each shard, and builds the Dense Top-Hit Index and counts once, from the final
cells (#593). Before, the Hybrid folded the crossovers in after the Dense pass, rewriting
every touched shard of `z`, SE, EAF, `r2_pred` and the `n` grid and building the index a
second time. The release is the same, cell for cell, record for record. A crossover N
with no `n` grid column, or a crossover on a row the source's Dense grid holds, is now
refused before any LD block runs. Placing the crossovers makes no array as long as the
Overflow but the bit each association needs, and holds 24 bytes a crossover through the
fit: each observation stays in the Overflow's own arrays until its band writes it.
`benchmark_hybrid_finalisation.py compare --ticket 593` holds a candidate to the frozen
baseline on #593's criteria, with the parent's and the band workers' shard write bytes
apart, and `paired` judges a rerun of the baseline's own code and a candidate's in turn.
