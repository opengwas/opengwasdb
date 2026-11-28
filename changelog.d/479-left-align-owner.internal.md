- **`opengwasdb.variants.left_align` is the owner of a variant's VCF normal form
  (issue #479, ADR 0108 §2).** `trim_alleles` drops the bases two alleles share,
  trailing then leading, so the substitution `CC`/`TC` is the SNV `C`/`T`;
  `normalise_indel` trims an indel and shifts it left against a
  `ReferenceSequence`, as `bcftools norm -f` does, and refuses a declared
  reference the sequence does not carry. The module is pure (no pysam), as
  ogquery, which takes it over in #517's first slice, requires. Beside it,
  `opengwasdb.variants.fasta_sequence.FastaSequence` reads an indexed FASTA
  lazily and names its sequence by a digest that ignores compression, case, line
  width and contig naming (ADR 0108 §9). Nothing calls either yet: no stored key
  changes until format 0.4.0.
