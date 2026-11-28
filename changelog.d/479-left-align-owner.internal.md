- **`opengwasdb.variants.left_align` is the owner of an indel's VCF normal form
  (issue #479, ADR 0108).** `normalise_indel` trims an indel and shifts it left
  against a `ReferenceSequence`, as `bcftools norm -f` does, and refuses a
  declared reference the sequence does not carry; `FastaSequence` reads an
  indexed FASTA lazily and names its sequence by a digest that ignores
  compression, case, line width and contig naming. Nothing calls it yet: no ALID
  changes until format 0.3.1.
