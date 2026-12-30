- **Three faults in reading a harmonised file's strand (issue #367, ADR 0127).** A frequency
  borrowed from a panel (`frequency_source`) no longer tells an A/T or C/G SNV's strand, and
  follows its allele when that is turned. An SNV already complemented in the `hm_*` layout is
  not complemented again. An SNV's neighbours are those of its own turned stretch only. Build
  again any private Store built with 0.57.0 from such files.
- **A Hybrid build settles each harmonised file's strands once**, not once in each pass.
- **A Hybrid build checkpoint of format 13 is refused**, since its spills may hold the old
  reader's alleles. The build starts again.
- **`associations.palindrome_strand` is skipped, not passed**, on a release in which it can
  judge no SNV.
