- **A lifted multi-base substitution is placed by its span and reverse-complemented
  on a reverse-strand chain block (issue #479).** The lift placed it by its first
  base and complemented its alleles without reversing them, so hg19 `2:1000:AC:GT`
  on a reverse-strand block was stored at the image of its first base with `TG`
  and `CA`, a variant the target does not carry. Its last base must now land on
  the same contig and strand, the substitution's length away in the strand's
  direction, or the substitution is not placed and counts as a lift failure.
  The reverse complement is the one projection every lift calls
  (`project_lifted_alleles`), and the span rule is shared with the LD import's
  lift (`opengwasdb.variants.span_lift`), so the resolver, the builders, the
  lift check and the LD import agree (ADR 0108 §3).
