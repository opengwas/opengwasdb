# A harmonised GWAS-SSF file is read on GRCh38's forward strand

## Status

**Accepted** by the owner, Gibran Hemani (`explodecomputer`), on 30 December 2026, including
that an SNV whose strand nothing settles is dropped. The owner approved rebuilding and
publishing OGS-00032 and OGS-00033 on it the same day. OGS-00011 needs its own approval.

## Context

GRCh38 runs against GRCh37 over some 14 Mb, chiefly on chromosomes 1, 9, 10, 15 and 22. A variant lifted across one must have its alleles complemented. EBI's harmoniser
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
   the harmoniser gave it: at least 3 within its 10 kb bin and the bin on each side, in the
   same run of stretches and on stretches of the same kind, turned or `either`. A run is
   stretches each within 1 kb of the next, so one of its SNVs may be further off than that.
   Another run, however near, says nothing: it may be on the other strand. At least 90%
   reverse, or 10% or less, is an answer.
3. **A file whose turned stretches are at least 65% reverse was lifted without its strand.**
   In such a file half is enough, and an SNV with no neighbours is on the reverse strand. In a
   file at 10% or less, one with no neighbours keeps the harmoniser's strand.

   **Not where a lift can take either strand.** GRCh37 reaches 4.5 Mb of those 14 Mb on both
   strands, from two places, and UCSC's chains and Ensembl's choose differently there. Such a
   stretch is held as `either`. Its SNVs' neighbours are its own ordinary SNVs, never the turned
   ones', at least 90% must agree, and an SNV with none is not told, unless the file's others are at 10% or less and
   `hm_coordinate_conversion` does not say this one was lifted. Where only a forward chain
   reaches, the stretch is not a turned one, though turned blocks lie on both sides.
4. **The study's own frequencies overrule the neighbours.** The package holds 1,352 SNVs of
   the turned stretches with one allele the rarer in all five ancestry groups of HGDP and 1000
   Genomes. 743 are A/T or C/G, and a study's frequency says which allele each is of. Where at
   least 20 are judged, and the file's frequencies fit its ordinary SNVs, whose alleles are
   sure:
   - each judged SNV takes the strand its own frequency fits;
   - the others keep the neighbours' answer if it fits 95% of the judged ones, or 98% where it
     puts most on the forward strand;
   - else they take the one strand that fits as many, and with none they are not told. Nor
     then is any in an `either` stretch, whatever its neighbours say: the file has shown that
     its neighbours mislead.

   A frequency the study did not report is not counted. `frequency_source` marks one borrowed
   from a panel, row by row. It was looked up for the allele as the file spells it, so it
   always fits the forward strand. Where the reader turns that allele, the frequency goes to
   one minus itself.
5. **An SNV whose strand none of this tells is dropped**, and so is one of code 9, 17 or 18
   outside the turned stretches. Its effect may be of either allele. It is logged and counted
   as `hm_unplaced`, which is now a row the harmoniser could not place *or orient*. No reason
   is added and the Admission rule set does not move, so a release without such a source can
   still be spliced.
6. **An ordinary SNV on the reverse strand in the `hm_*` layout is complemented**, not dropped.
   One whose alleles are its `hm_*` ones already is left: a copy with borrowed frequencies has
   complemented it and kept its code. So is one in the regions X shares with Y. There the code is
   not of the genome's alleles and the study's are: at 5,917 of 5,924 such rows in 1,662 files,
   against 5 of 2.3 million elsewhere.
7. **The stretches and the frequencies are package data**, derived from UCSC's hg19ToHg38
   chains and Ensembl's GRCh37_to_GRCh38 ones, and from the groups' LD Stores, and checked by sha256, as the assembly gaps are.
8. **`associations.palindrome_strand` checks the result** against the release's panel. It
   flags an Analysis with more than 5% of its judged SNVs on the other allele, and a variant
   that most of its judged Analyses, 20 or more, hold on the other allele. It is skipped,
   not passed, on a release in which it can judge none by a study's own frequency.

## Consequences

- A private rebuild of OGS-00032 reversed 362,238 observed Dense cells, dropped 6,924 whose
  strand nothing told, and changed no other cell it shares with the published release. The
  288 Analyses the rule reported fell to none. The Overflow was not compared.
- On 53 real files, 14,240 of 16,599 A/T and C/G SNVs were on the wrong allele and 225 of
  15,766 are now, with 893 dropped. These are judged by the release's panel, and leave out the
  SNVs the package holds. A file already on GRCh38 is unchanged.
- **About 5% of OGS-00011's studies needed the frequencies.** In GCST90841465
  the ordinary SNVs are reversed and the A/T and C/G ones are not. In GCST90483488 half of
  them are, as if it joined studies lifted differently: those no frequency judges are dropped,
  right ones with wrong.
- An Analysis whose source gives no frequency is settled by its neighbours alone. It cannot be
  checked by the rule either, since its stored frequency is the panel's.
- A study first reported on GRCh36 is judged on GRCh37's stretches. Eight reversed SNVs were
  seen outside them.
- A harmonised file is parsed once more in each process that reads it, and once in all for a
  Hybrid build, whose passes share what the first found. For 8.8 million rows that is 6.7 s,
  more than half of it decompression.
- **0.57.0 had three faults here, found by independent review.** It counted borrowed
  frequencies as the study's, complemented a second time the SNVs a copy had complemented, and
  let a stretch's neighbours vote across its edge. The last moved a few variants in 259 of
  OGS-00032's 369 sources and 113 of OGS-00033's 193. No Store was published with it.
- **0.57.1 still turned SNVs that were right**, found by independent review of a private rebuild
  of OGS-00032. Its table was UCSC's turned blocks alone, joined over what lay between, so a
  place a lift can reach on either strand, or on the forward one only, was taken for turned. It
  also missed what only Ensembl's chains turn, such as 7:142.3-142.5 Mb. The ordinary SNVs show
  what the chains mean: in 60 files lifted without their strand, 99.7% are reversed where both
  sets turn or UCSC's does alone, 98% where Ensembl's does alone, and half where UCSC's do both.
  Over 860 files of OGS-00011, 32 and 33, judged by each Analysis's panel, 503,967 of 663,630
  SNVs came on the wrong allele. 0.57.1 left 5,453 there and this leaves 695 of 636,828, with
  8.4% of all dropped, against 8.6%. Two more files are not scored: GCST010776 and GCST90654628
  are of mixed ancestry, so one group's panel does not tell their alleles.
- **Neighbours are asked across a run, not only within 1 kb.** For an SNV in an `either`
  stretch the choice trades a few wrong for many dropped. Over those files, with 2.2 million
  such SNVs and 636,828 judged: asking the run leaves 39 `either` SNVs wrong of 35,719, a rate
  of 0.11%, the same as in the turned stretches. Asking only stretches within 1 kb of its own
  leaves 28 of 29,799 and drops 20,315 more. Asking only its own drops 70,000 more. Asking
  every SNV within 1 kb of its stretch is worse than any, 118 wrong: a run's disagreement is
  what drops the doubtful ones.
- **An `either` SNV's neighbours are not kept in a file whose frequencies do not bear its
  neighbours out.** They are wrong in 27 of 2,690.
- **What is left is mostly the sources'.** One consortium's files hold the same few SNVs on the
  other allele, though 200 neighbours of each agree on its strand.
- A release built before this holds what the old reader gave it. It must be built again from
  its sources, or repaired.
