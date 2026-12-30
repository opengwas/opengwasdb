# A harmonised GWAS-SSF file is read on GRCh38's forward strand

## Status

**Proposed**, 30 December 2026. The owner, Gibran Hemani (`explodecomputer`), asked for the
repair to be written that day, including the rows the reader wrongly dropped. No published
Store changes by it: each needs its own approval.

## Context

GRCh38 runs against GRCh37 in 879 stretches, 12.5 Mb, chiefly on chromosomes 1, 9, 10, 15
and 22. A variant lifted across one must have its alleles complemented. EBI's harmoniser
lifts a GRCh37 study to GRCh38 and discards the strand. An ordinary SNV recovers: its alleles
match the genome only once complemented, and `hm_code` 12 or 13 says so. An A/T or C/G SNV
matches either way, so the harmoniser gives it the strand most of the file is on, and its
effect and frequency land on the other allele. Most of OGS-00011, OGS-00032 and OGS-00033 is
affected (opengwasdb#367).

The older `hm_*` layout has a second fault, which is this reader's. Its main columns hold the
study's own alleles, so a row with code 12 or 13 names neither of the genome's, and was
dropped as `allele_not_reference`. An A/T or C/G SNV of code 9, whose strand the harmoniser
could not tell, was kept as it stood.

The ordinary SNVs in a turned stretch were lifted with their neighbours, so they say which
strand those are on. Over about 850 files, stored frequencies against the panel's showed
reversed A/T and C/G SNVs inside the turned stretches and almost none outside them.

## Decision

1. **The reader settles the strand before it reads a row.** `readers.ssf_strand` gives a file
   with `hm_code` as a source whose bytes hold every SNV on the forward strand. All four
   projections read those bytes, so none can orient a row differently.
2. **In a turned stretch, the ordinary SNVs near an A/T or C/G SNV say its strand**, whatever
   the harmoniser gave it: at least 3 in the same stretches, within its 10 kb bin and the bin
   on each side. At least 90% reverse, or 10% or less, is an answer.
3. **A file whose turned stretches are at least 65% reverse was lifted without its strand.**
   In such a file half is enough, and an SNV with no neighbours is on the reverse strand. In a
   file at 10% or less, one with no neighbours keeps the harmoniser's strand.
4. **An SNV whose strand none of this tells is dropped**, and so is one of code 9, 17 or 18
   outside the turned stretches. Its effect may be of either allele. It is logged and counted
   as `hm_unplaced`, which is now a row the harmoniser could not place *or orient*. No reason
   is added and the Admission rule set does not move, so a release without such a source can
   still be spliced.
5. **An ordinary SNV on the reverse strand in the `hm_*` layout is complemented**, not dropped.
6. **The stretches are package data**, derived from UCSC's hg19ToHg38 chain and checked by
   sha256, as the assembly gaps are.
7. **`associations.palindrome_strand` checks the result** by frequency, which the reader does
   not see. It flags an Analysis with more than 5% of its judged SNVs on the other allele.

## Consequences

- On 77 real files, the A/T and C/G SNVs a panel frequency can judge went from 27,661 wrong of
  33,488 to 661, with 188 dropped. A file already on GRCh38 is unchanged.
- **Some files mislead their neighbours**, and the rule cannot see it. In GCST90654627 the
  ordinary SNVs are reversed and the A/T and C/G ones are not, so the reader makes 203 of its
  SNVs wrong. In GCST90483488 the submitter had complemented the ordinary ones alone, so its
  reversed SNVs stay reversed. The validation rule names both kinds. They need a decision for
  the study, by its frequencies.
- An Analysis whose source gives no frequency is settled by the reader but cannot be checked
  by the rule, since its stored frequency is the panel's.
- A study first reported on GRCh36 is judged on GRCh37's stretches. Eight reversed SNVs were
  seen outside them.
- Each process parses a harmonised file once more. For 3.5 million rows that is 3.5 s, half of
  it decompression, beside 10 s for the quickest projection.
- A release built before this holds what the old reader gave it. It must be built again from
  its sources, or repaired.
