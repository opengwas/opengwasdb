# Indel ALIDs are trimmed and left-aligned against the release assembly

**Status: Proposed** (27 Nov 2026). Nothing here is built. The owner rules on each
decision below. The build follows in epic #367's run with a new `format_version`,
after #300's routing work in `opengwasdb.variants` has landed (the owner's decision of
27 Nov on #479).

Issue [#479](https://github.com/opengwas/opengwasdb/issues/479), under epic #367. It
would amend [ADR 0079](0079-indel-alids-spell-the-reference-allele-first.md) (§1 the
ALID, §3 after a lift, §6 panels), supersede
[ADR 0089](0089-variant-identity.md)'s "the engine does neither", and give
[ADR 0017](0017-long-allele-normalisation-and-hashing.md)'s first sentence the meaning
its clarification of 27 Nov withdrew. LD Stores follow it (#462), and so does ogquery
(#450). The numbers are measured by `benchmarks/measure_indel_normalisation.py`; its
output is `docs/benchmark-output/opengwasdb_479_indel_normalisation.json`.

## Context

An ALID, `chr:pos:A1:A2`, is formed from the alleles as the source spells them,
upper-cased and nothing else (spec §4). An indel can be spelt more than one way: at
another position in a repeat, or with extra shared bases (`TA`/`TAA` for `T`/`TA`).
Each spelling is its own ALID, so two sources reporting one indel never join, and one
Store can hold the same indel twice. No error is raised. The spec, CONTEXT.md and ADR
0017 said alleles were trimmed and left-aligned. No code did either, and #479's first
commit corrected them.

### How often (question 1)

Every published Store at format 0.2.2 or later (20 Stores), the five indel-reference
tables beside the LD panels (ADR 0079 §6), and the Pan-UKB GRCh37 variant index lifted
by the engine's own `lifted_rows`. The indels of each were normalised by
`bcftools norm -f GRCh38 -m-any -c w` (bcftools 1.24). The FASTA is the one the LD
import lifts with, `/data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz` (UCSC
hg38, sha256 `c1dd8706…527d4`). The script derives a copy of the 25 primary contigs,
named as Stores name them and upper-cased (sha256 `a586c536…9dfca9`). Measured at
`ef123316`.

Seven of the Stores (OGS-00009 and OGS-00012 to -17) were converted from 0.2.0
by `rewrite-release --convert-legacy`. They still sort their indels, and each records
`variant_table.indel_order` as a deviation. Respelling and merging do not depend on
which allele comes first, so their counts stand. Their genome readings below are left
out.

| source | indels a source observed | respelt | % | merges (ALIDs lost) |
|---|---:|---:|---:|---:|
| OGS-00003 FinnGen R13 pilot (GWAS-VCF) | 1,944,298 | 0 | 0 | 0 |
| OGS-00017 FinnGen R13 (GWAS-VCF, sorted) | 1,847,870 | 0 | 0 | 0 |
| OGS-00004 Hybrid GWAS-SSF (gnomAD axis) | 3,373,064 | 1,074 | 0.032 | 575 |
| OGS-00005 Hybrid GWAS-SSF (gnomAD axis) | 3,486,042 | 6 | 0.000 | 0 |
| OGS-00011 Hybrid GWAS-SSF EUR | 6,471,726 | 7,770 | 0.120 | 2,974 |
| OGS-00032 Hybrid GWAS-SSF EAS | 3,193,783 | 3,923 | 0.123 | 2,303 |
| OGS-00033 Hybrid GWAS-SSF AFR | 5,088,852 | 3,596 | 0.071 | 2,134 |
| OGS-00012 to -16 MVP (Dense, sorted) | 5,977,107 | 1,295 | 0.022 | 73 |
| **all twelve** | **31,382,742** | **17,664** | **0.056** | **8,059** |
| UKB EUR panel table, settled | 592,020 | 0 | 0 | 0 |
| HGDP+1kGP panel tables, settled (4) | 7,139,403 | 11 | 0.000 | 0 |
| Pan-UKB GRCh37, lifted (forward strand) | 1,743,958 | 2,654 | 0.152 | 1,119 |

Of the 17,664 Store respellings, 13,930 are a shift along a repeat and 3,734 a trim.
Examples: `1:35020471:TA:TAA` → `1:35020471:T:TA` (trim);
`1:7392894:A:AATCA` → `1:7392870:G:GATCA` (shift, and OGS-00004 also holds the
second ALID, so the two merge); `1:8220163:A:AAAAAAAAAAAAA` → `1:8220156:T:TAAAAAAAAAAAA`.
Stores that only Reference Completion filled with indels (OGS-00001, -06, -24 to -26)
hold 0 to 3 respellings each.

Five findings follow:

- **The size is small but not zero.** GWAS-VCF sources (FinnGen) and the panels are
  already left-aligned. The GWAS-SSF Hybrids carry nearly all of it: their harmonised
  sources are not left-aligned. Normalising gains 8,746 variant joins summed over 325
  pairs of sources, at most 854 for one pair (OGS-00005 with Pan-UKB). Within the Stores
  it merges 8,059 ALIDs into others.
- **Completion adds a second row for an observed indel.** 121 merge groups, in the MVP
  Stores and the Hybrids, are one variant spelt once by a source and once by the panel.
  OGS-00013 holds `1:5499546:T:TAGAT` and `1:5499526:A:AAGAT`, one insertion.
  Completion placed the panel's spelling as a variant of its own beside the observed
  one, and ADR 0072's D5 never saw the pair because the ALIDs differ. Whether it also
  imputed cells for the Analyses that observed the other spelling was not read here;
  nothing in completion would have stopped it.
- **Substitutions need trimming too.** 6,416 equal-length substitutions share a first or
  last base, 6,367 of them in OGS-00011: `1:1948942:CC:TC` is the SNV
  `1:1948942:C:T`, and `1:1875912:AAGTTA:TAGTTA` is `1:1875912:A:T`. They never join
  the SNV. Trimming them needs no reference.
- **A declared reference is almost always the genome's.** Of 23,557,765 declared indels
  in the reference-first Stores, GRCh38 contradicts 17 (bcftools' `REF_MISMATCH` agrees).
  The sorted MVP Stores show 8 to 21 each, where the anchor base is not GRCh38's
  (`1:206412644:C:CT` in OGS-00013).
- **A lift is where it goes wrong.** Of the 1,743,958 Pan-UKB indels on forward-strand
  chain blocks, GRCh38 contradicts the projected reference at 379 (0.022%), and 2,654
  respell (0.15%), almost three times the Stores' 0.056%. Of 1,456 on reverse-strand
  blocks, GRCh38 contradicts 729 (50.1%). `project_lifted_alleles` complements an
  indel's alleles without reversing them, and the chain places its first base, which is
  the last on that strand; the other 727 fit GRCh38 only where the misplaced spelling
  happens to be an equivalent one. Example: an hg19 deletion projects to
  `1:143895947:ATAATT:A`, which GRCh38 does not carry. No published Store holds a lifted
  indel: OGS-00009's ukb-b source holds none, and the GWAS-VCF reader refuses an indel
  under a lift (ADR 0044). `lifted_rows` itself has no such guard.

## Decision (proposed)

### 1. The normal form: VCF's left shift, and trimming (question 2)

An indel's ALID is **trimmed and left-aligned** against the release's Reference
Assembly, as `bcftools norm -f` does it. Shared trailing bases are dropped, then shared
leading bases down to one anchor base, then the indel is shifted left while the anchor
base equals the moved sequence's last base. A1 stays the declared reference (ADR 0079).
An equal-length substitution is trimmed to its differing span, reference-free, and one
that trims to one base is the SNV, sorted as SNVs are.

Considered: **SPDI/VRS full justification**, which widens an indel across its whole
repeat. Of the 23,557,748 declared indels the FASTA agrees with, 87% can move right
at least one base: only 1,182,751 insertions, 1,968,730 deletions and 23 complex
indels cannot, and 2,044 complex indels (no shared anchor base) were not rolled. Full
justification would therefore respell about 87% of indel ALIDs, widening them by a
median of 11 to 20 bases; three widen by 501 to 1,999. The left shift respells 0.056%.
Left-shifted VCF is what nearly every source on the host already writes, so an ALID read
off a VCF stays the ALID. A fully justified ALID would not be a VCF record at all, since
its alleles span the repeat. **Recommended: left shift.**

### 2. The reference, and a lift (question 3)

**The sequence is the release assembly's.** A build reads one FASTA, named by its sha256
in the release's provenance. Every indel ALID is normalised against it, and an indel
whose declared reference the FASTA contradicts is **dropped and counted**
(`indel_reference_mismatch`). It is never kept unnormalised and never respelt to fit.
On sources already on the release assembly that is 17 of 23.6 M declared indels.

**After a lift**, ADR 0079 §3's projection is replaced by the LD import's
(`opengwasdb.ld.build.importing.lift`), which places the span (both ends, one block,
one strand) and reverse-complements on a reverse-strand block. That leaves the anchor
base on the right, so the projection is then trimmed, re-anchored and left-aligned on
GRCh38, which the LD import does not do, and checked against it. A projection GRCh38
contradicts is dropped as `lift_reference_mismatch`: 379 of 1.74 M forward-strand
Pan-UKB indels. So the reference in an ALID is always GRCh38's, never the source
assembly's.

**Identity stays (Reference Assembly, ALID).** An indel's ALID is assembly-bound:
moving to T2T or a pangenome is a lift plus re-normalisation, and it may turn a GRCh38
deletion into an insertion. No identity is claimed across assemblies. When the reference
allele is the minor allele, nothing changes: A1 is the reference, not the major allele.

### 3. Undeclared indels stay dropped (questions 4 and 5)

A genome lookup can orient an anchored indel only when exactly one reading fits: an
insertion whose inserted bases do not repeat the bases after it. A deletion always fits
both readings (its anchor is its first base). So does any insertion of a tandem copy.
Of the declared indels:

| | indels | % |
|---|---:|---:|
| the genome alone orients it (an insertion of a non-repeating sequence) | 2,549,739 | 10.8 |
| both readings fit: every deletion, and insertions of a tandem copy | 21,005,908 | 89.2 |
| of which the source declares an insertion | 8,840,904 | 42.1 of those |

A rule "the long allele fits the genome, so it is a deletion" would misread 42.1%. On
the UKB panel's settled indels it would misread 26.1%, and 38.8% to 45.3% Store by Store.
Of the panels' unsettled indels, the genome would settle 240 of UKB's 56,372, and none
of HGDP+1kGP's 2,675,816.

**Recommended: keep dropping an undeclared indel (ADR 0079 §2).** Considered:
**recover the 10.8% the genome settles**, recorded as `indel_reference_from_genome`.
Each one is right whenever the source's coordinates and alleles are, but the rule is
only as good as the source. The sources it would apply to (BESD, unharmonised GWAS-SSF,
`effect_and_other` maps) are the ones that say least about their alleles. It would also
recover only insertions, which skews a Store's indels. Neither flanking sequence nor an
ancestral allele settles a both-fit indel: the flanks are the repeat, and an ancestral
allele says which state is older, not which allele the source called the reference.

### 4. SPDI and VRS at the edges (question 6)

Neither identifier is stored. **SPDI** (`NC_000001.11:pos0:del:ins`) can be computed
from a left-shifted ALID with no reference once the indel's right roll is known. **VRS
2.0** Alleles (`ga4gh:VA.…`) need the fully justified state and the chromosome's
refget digest, a table of 25 constants per assembly. Both are computed in ogquery
(#450), behind an optional extra, when an interoperability consumer asks for them.
Considered: **store the roll** (a `uint16` per indel row, under 2,000 measured), so
export needs no FASTA. Deferred until there is a consumer.

### 5. One owner (question 7)

`opengwasdb.variants` owns it, in a new module `opengwasdb/variants/left_align.py`
(layer 0). A `ReferenceSequence` protocol (`fetch(chrom, start, end) -> str`) with a
pysam `FastaFile` implementation, and `normalise_indel(seq, chrom, pos, ref, alt) ->
(pos, ref, alt)`, memoised per distinct indel. `trim_substitution` is reference-free.
`orient_to_canonical` and `canonical_alid` take the sequence as a required keyword, as
`other_is_reference` was made required, so a caller that forgets it fails to type-check
and at run time. The LD build (`ld/build/variant_set.py`, `ld/build/importing/lift.py`),
completion's `canonical_panel_alid`/`indel_key`, and Variant Reference extraction call
the same function. `sorted_spelling` is retired with #462. The import lift's own FASTA
reader (`_reference`) gives way to the protocol.

### 6. Format and rebuild (question 8)

**`format_version` 0.3.1**, the compatible remainder, as 0.2.2 was for reference-first
indels (spec §21.1). The arrays are 0.3.0's; only some indel ALIDs and positions differ,
and the release records `provenance.reference_sequence` (path, sha256, assembly). A
package that knows only 0.3.0 reads a 0.3.1 Store correctly and warns that it is newer.

- **Rebuild, never rewrite.** A normalised ALID can move a row, and a merge makes two
  rows one, which ADR 0072's D5 must judge per Analysis from the source rows. So a
  0.3.0 Store gets 0.3.1 only by a rebuild from its sources. `rewrite-release` and the
  converter keep writing 0.3.0. Epic #367 rebuilds every Store after its fixes, so this
  costs nothing extra if it lands first.
- **Completion refuses a source older than 0.3.1.** Otherwise it would place normalised
  panel indels beside un-normalised observed ones: the 121 groups above.
- **New Validation Rules** (spec §20.0): `variant_table.indel_trimmed`, reference-free,
  judged on every 0.3.1 release; and `variant_table.indel_left_aligned`, judged when
  `validate --reference-fasta` names a FASTA whose sha256 is the release's.
- **Admission** gains `indel_reference_mismatch` and `lift_reference_mismatch`. The rule
  set's version moves.

Considered: **0.4.0, the incompatible series.** ALIDs and positions are not an encoding
change, and 0.2.2 set the precedent. But a package that knows only 0.3.0, joining a
0.3.0 and a 0.3.1 Store, misses the respelt indels in silence. The newer-version warning
is the only signal. The owner may prefer a series move for that reason.

## Implementation sketch

1. `opengwasdb/variants/left_align.py`: `ReferenceSequence`, `FastaSequence`,
   `normalise_indel`, `trim_substitution`. Tested against `bcftools norm -f` on a FASTA
   built in the test, at the repeats `CA:CAA`, `C:CA`, `ACA:AA`, `TCA:TGA`, and on the
   committed examples above.
2. Wire it into `orient_to_canonical` and `canonical_alid` (normalise.py), and into the
   two hot paths a contract test holds to them: `oriented_alid` and
   `alid_allele_arrays`. The second needs the indel rows mapped through the memo.
3. The 27 files of the #479 survey that form an ALID pass the sequence through: readers
   (`gwas_vcf`, `gwas_ssf`, `finngen`, `tabular`, `association_tsv`, `besd`, `fake`),
   routing (`extract`, `keys`, `lift`), `build/liftover.py`, `build/eaf_orientation.py`,
   `build/phenotype_sd_pipeline.py`, `layouts/hybrid/key_table.py`,
   `layouts/dense/indexed_subsets.py`, `layouts/ragged/build_besd.py`,
   `variants/reference.py`, `validation/validate.py`, `completion/ld_panel.py`, the LD
   build and store validation, and `scripts/ld/*`.
4. Replace `project_lifted_alleles` for indels with the span-aware projection (Decision
   2), shared by `build/liftover.py` and the LD import.
5. A required `--reference-fasta` on every build command, and on `complete-*`. A build
   without it fails before reading a source. Its sha256 goes into the release's
   provenance.
6. ogquery: `0.3.1` in `SUPPORTED_FORMAT_VERSIONS` and `WRITTEN_FORMAT_VERSIONS`, and
   `NORMALISED_INDELS_SINCE`. A lookup of an untrimmed indel ALID refuses, naming the
   trimmed one. That is reference-free. ogquery cannot left-shift a query ALID without
   a FASTA, so a query spelt off-position is absent. Its documentation says so, and
   `ogdb normalise-alid --reference-fasta` gives the normal form.
7. LD Stores (#462) take reference-first and normalised together, in one LD Store
   format step. The HGDP+1kGP and UKB panels respell 0 to 3 indels each. The Pan-UKB
   import respells 2,654, and must take the span-aware lift.
8. Spec §4, §20.0 and §21, CONTEXT.md (ALID), `docs/store-format-compatibility.md`, ADR
   0079 (amended), ADR 0089 (superseded on this point), and the sibling repository's
   query walkthrough, which shows indel ALIDs.

## Decisions needed

1. Normal form: VCF left shift (recommended) or SPDI/VRS full justification.
2. Drop an indel whose declared reference GRCh38 contradicts (recommended), at build and
   after a lift; and replace the lift's projection of indels with the span-aware one.
3. Undeclared indels: keep dropping (recommended), or recover the 10.8% the genome
   settles.
4. SPDI/VRS: computed in ogquery on demand (recommended), with or without a stored roll.
5. Format: 0.3.1 (recommended) or 0.4.0; rebuild only; completion refuses older sources.
6. Trim equal-length substitutions to SNVs in the same step (recommended).

## Consequences (if accepted)

- Every build reads a GRCh38 FASTA. The host has none under `/data/opengwasdb/reference`,
  so one is installed there with its checksum first.
- About 0.06% of indel ALIDs change in a rebuilt Store, more after a lift, and some
  thousands merge per GWAS-SSF Hybrid. Their D5 outcomes are counted in the Admission
  Record.
- A query by an off-position indel ALID still finds nothing, now by a stated rule rather
  than by accident.
- Completion stops adding a panel row for an indel a source observed under another
  spelling.
