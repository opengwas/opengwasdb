- **The 0.4.0 Store Reader contract bundle carries Clumps, its Byte Genome and local LD
  (issue #576; bundle 2).** Its world now writes genotypes (200 samples, formulas of each
  row, MT haploid at a 150-sample Effective Keep), from which an LD Store of 1, 2 and X and
  a Genotype Store of 1, 2, X and MT are built and committed in `0.4.0/ld/`, beside the
  genotype filesets the Genotype Store pins; the completion panel is generated from them
  as the EUR composite is, and every release's 5e-8 tier is clumped against the Genotype
  Store: `a` has Clumps of two rows on chromosome 1, X and MT, one of one, and one absent
  row; `b` two of one; `c`, now Unassigned, is not clumped. The Byte Genome every release
  was built against is committed raw in `0.4.0/genome/` (1.0 MB: the site contigs are now
  as short as their sites allow). MT's t_far (0.140, n 150) differs from the other
  chromosomes' (0.105, n 200). The contract test checks the genome against every release,
  both stores against each other and every release, and every Clump against the Genotype
  Store; its tests that read genotypes are marked `genotype`, for ogquery to skip on
  Windows. `contract-check` compares the new directories too.
