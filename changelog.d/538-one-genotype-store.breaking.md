- **One Genotype Store per ancestry holds the autosomes, X, Y and MT: Genotype Store format
  0.3.0 (#538, ADR 0113, superseding ADR 0109 decisions 5 and 14 for Genotype Stores).**
  `opengwasdb ld build --genotypes` given the main pgens and the Y and MT filesets
  `opengwasdb ld convert` made, with the ancestry's unrelated keep, writes one Store. Its sample
  axis is the keep; each chromosome is read from its own sample mask -- every kept sample for the
  autosomes and X, the Y and MT conversions' Effective Keeps for Y and MT -- with its own
  covariate basis (the Store's autosomal PCs restricted to the mask; ADR 0109, D5), n and t_far.
  A restricted basis that is not of full rank over its mask's samples (a PC constant there, or
  a combination of the others, judged on the centred, column-scaled PCs) refuses the build,
  naming the fileset, its Effective Keep and the PCs; no PC is dropped. Every full-axis basis --
  the autosomes', X's and every LD Store's -- is numpy's QR of the intercept and the PCs exactly
  as before.
  Provenance records `sample_masks` and `chromosomes`, each fileset its `mask`, and `basis.npy`
  stacks one basis per mask. A new rule, `genotypes.masks`, holds them to the store. On the Test
  Panel fixture, LD on Y and MT from the one Store equals LD from today's separate Y and MT
  Stores code for code, and the autosomes' equals the main Store's. A fileset read for fewer
  samples than the keep that holds any chromosome but Y or MT is refused by its pvar's
  chromosomes, before a call is decoded (`passes.require_fileset_chromosomes`), so one whose
  variants the filters would all drop is never left out in silence; a Y fileset, masked or not,
  whose samples are not all males by the psams' SEX is refused there too, naming the keep.
  `genotypes.masks` also checks the masks against their sources, not the record alone: the
  fileset that sets the axis reads its psam in its own order, Y's mask holds only the psams'
  males, MT's only samples with a call at every MT row, every X, Y or MT fileset by its pinned
  pvar's chromosomes (a whole-axis one, and one whose every variant was filtered out, too) has
  a recorded conversion of its own chromosome whose Effective Keep is its mask's digest, a
  masked fileset whose pinned pvar names any autosome or X is refused, and
  each chromosome's males and females are its mask's by the psams' SEX (null exactly when one
  of its samples' sex is unknown); mask indexes, counts, a chromosome's males and females and
  its floors must be whole numbers, indexes in range. A Genotype Store build reading an X, Y or
  MT fileset whose variants all fail the filters, with no other X, Y or MT kept, is refused: such
  a Store records no ploidy, so the fileset's conversion would reach no record (an LD Store
  build of the same inputs builds the autosomes, as before). An LD Store build
  refuses a
  fileset read for fewer samples than its keep. Genotype Stores of 0.1.0 and 0.2.0, the interim
  EUR main, Y and MT Stores included, still read, validate and clump. Needs ogquery's 0.3.0
  Genotype Store reader. **Breaking:** a package before this one refuses a 0.3.0 Genotype Store;
  `record.conversions` takes each pgen's `samples_sha256`, and `SidecarWriter` takes `masks` and
  `chromosome_masks`. New: `opengwasdb.ld.genotypes.mask`, `variant_set.masked_variant_set`,
  `passes.Plan.masks`, `sexes_of` and `masked_pgens`, `passes.fileset_covariates` and
  `require_fileset_chromosomes`, `adjust.dependent_pcs` and `RESOLVED`, `record.require_recorded`,
  and `opengwasdb.ld.genotypes.pvar`, the one reader of a pvar's header, records and chromosomes
  for the build and validation (`pvar_chromosomes`, `fileset_chromosomes`, `chromosome_of`, moved
  from `build.inputs` and `build.variant_set`), and
  `alleles.Sexes.subset`, and `alleles.require_males`' `keep`; `alleles.MALE` and `FEMALE`, and the psam SEX read, are ogquery's.
  Clumping reads Y and MT from the one Store: given as an ancestry's `--ld-store`, a 0.3.0
  Genotype Store holding them clumps its Y and MT rows at each chromosome's t_far, and
  `ld_stores_y` and `ld_stores_mt` record it with that chromosome's n and t_far
  (`clumps.held_haploid`). `--ld-store-y` and `--ld-store-mt` stay for LD Stores and Genotype
  Stores before 0.3.0, and for a 0.3.0 Genotype Store of Y or MT alone beside an LD Store without
  them (EUR's Y and MT beside Pan-UKB's LD Store); another store given beside a 0.3.0 Store holding
  that chromosome is refused, the same path accepted. A CLI help change for opengwasdb-stores'
  documentation. Requires ogquery's Genotype Store 0.3.0 reader, which also judges a request on a
  masked chromosome by its own t_far and judges a fileset's subset and order before it casts them:
  pinned by git, temporarily, to ogquery `9dc7374`
  (`>=0.10.1.dev0,<0.11`) until it is released.
