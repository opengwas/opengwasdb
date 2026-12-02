X conversion (`opengwasdb.ld.build.conversion.convert_x`) now drops a non-PAR X variant at which a kept male is heterozygous, instead of setting the call missing for the build to refuse (ADR 0109, owner ruling 1 Dec 2026). Every sample stays; the dropped sites and the males that caused them are recorded in `<fileset>.x-male-het.json`; an X fileset converted before this is converted again.

A Genotype Store built from a converted X fileset records the drop in `variant_filters.ploidy.conversions` (`XDrops`: count, a hash of the sites, the samples), and a build from an X fileset with no drop record is refused.

Non-PAR is decided by the engine's PAR bounds (so a male's heterozygote at X:10,000 or X:156,030,896 is dropped too), records are compared by row, a build refuses every X fileset without a whole drop record, and a cached X conversion is redone when its record is missing or incomplete.
