- **An A/T or C/G SNV is no longer turned where a lift can reach it on either strand (issue #367,
  ADR 0127).** 0.57.0 and 0.57.1 took such a place for a turned one and reversed effects that were
  right, at about 1% of the SNVs a panel can judge. The strand-turn table now comes from both
  UCSC's and Ensembl's chains and marks those stretches `either`: only the SNVs beside one, or the
  study's own frequencies, settle it, and one nothing settles is dropped, as is one the
  harmoniser says it lifted in a file otherwise given as it stood. Stretches that only
  Ensembl's chains turn are now covered. Build again any private Store built with them.
- **An ordinary SNV X shares with Y keeps the study's alleles** in the `hm_*` layout, where its code
  is not of the genome's.
- **`associations.palindrome_strand` also flags a variant most Analyses hold on the other
  allele.** A strand settled wrongly at one place is too few SNVs to flag any one Analysis.
- **A Hybrid build checkpoint of format 14 is refused**, since its spills may hold the old reader's
  alleles.
