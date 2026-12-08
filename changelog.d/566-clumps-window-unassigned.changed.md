- **Stored Clumps use an 8,000 kb window, and `opengwasdb clump --unassigned-ancestry ANCESTRY`
  clumps Unassigned Analyses (opengwas/opengwasdb#566, ADR 0106 as amended 7 Dec 2026).** The
  Pan-UKB EUR + X CPRA LD Store reaches only 8,032,456 bp and refused the 10,000 kb window, so
  EUR could not be clumped against it. On the whole 5e-8 tier of OGS-00009 (EUR) and OGS-00013
  (AFR), 8,000 kb gives 9 and 33 more loci than 10,000 kb (76,830 vs 76,821; 67,428 vs
  67,395), in 8 of 2,514 and 12 of 1,368 Analyses. Releases clumped at 10,000 kb stay valid
  and are judged at the window they record. The new option is explicit and recorded in the
  `clumps` attribute as `unassigned_as`; `analyses.tsv` keeps the blank ancestry, and without
  the option nothing changes. A package before this one refuses Clumps written by it
  (`clumps.structure`). The 0.4.0 Releases' recipes are to pass `--unassigned-ancestry EUR`
  (opengwas/opengwasdb-stores#601).
