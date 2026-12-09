`clump` and `validate` accept a Genotype Store of format 0.3.0 that holds Y or MT among other
chromosomes as `--ld-store-y` or `--ld-store-mt`, read through that chromosome's own sample mask,
and code a Y or MT Store's r at its ancestry's LD Store's `r_scale`, rounded away from zero. EUR's
Y and MT rows can now be clumped against the HGDP+1kGP EUR Genotype Store beside Pan-UKB, which
both refused before (opengwas/opengwasdb-stores#601).
