`complete-hybrid` writes each panel crossover in the Dense pass's band write, in the one
write of each shard, and builds the Dense Top-Hit Index and counts once, from the final
cells (#593). Before, the Hybrid folded the crossovers in after the Dense pass, rewriting
every touched shard of `z`, SE, EAF, `r2_pred` and the `n` grid and building the index a
second time. The release is the same, cell for cell, record for record. A crossover N
with no `n` grid column, or a crossover on a row the source's Dense grid holds, is now
refused before any LD block runs. During the LD fit, memory no longer grows with the
number of Overflow associations or crossovers: the decoded Overflow and the placed
crossovers are written to files in the staged release (about 24 bytes per association
plus 24 bytes per crossover; for example, about 66 GB for 2.7 billion associations), and
removed before it is published. These files are read a window at a time, never kept
mapped, so none of their pages is resident when the fit starts. If they cannot be removed,
the completion fails and publishes nothing. Each band finds its own crossovers by Analysis
and row, and gathers their observations when it writes them.
`benchmark_hybrid_finalisation.py compare --ticket 593` holds a candidate to the frozen
baseline on #593's criteria, with the parent's and the band workers' shard write bytes
apart, and `paired` judges a rerun of the baseline's own code and a candidate's in turn.
`prepass` times the frozen code's Overflow pre-pass on the generated worlds, and `charged`
adds its worst duration back to the candidate before judging, so #593 takes no credit for
the pass it removed.
`complete-hybrid` reads its source's Overflow once: each Analysis's largest stored N and,
for a source recording no observed MAF floors (built before #568), its Overflow's floor are
taken in the decode the completion makes anyway, not in passes of their own over the `n`
plane and every frequency. The answers are the same; a damaged N code is refused as before.
The union of a Hybrid's Dense and Overflow axes normalises and ranks each chromosome
spelling once, not once a row (`sorted_alids`, the same order).
After its Dense pass, the Hybrid reads the completed Dense axis's keys from its key index
alone, not every row's coordinates, alleles and source CPRA (about 1.3 s less on a
549,000-row axis).
At one worker, Dense completion's LD pass opens its source once for all its blocks rather
than twice a block; each block still opens and closes its own variant axis, so no index
pages stay resident across the pass.
