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

An ALID, `chr:pos:A1:A2`, is formed from the alleles as the source spells them, after
whitespace stripping, upper-casing and the A/C/G/T check, and after a lift at the
position the lift projects them to (spec §4). Nothing trims or left-aligns them. An
indel can be spelt more than one way: at another position in a repeat, or with extra
shared bases (`TA`/`TAA` for `T`/`TA`). Each spelling is its own ALID, so two sources
reporting one indel never join, and one Store can hold the same indel twice. No error
is raised. The spec and ADR 0017 said alleles were trimmed and left-aligned (CONTEXT.md
already said there was no left alignment); #479's first commit corrected them.

### What was measured (question 1)

Every published Store at format 0.2.2 or later (20 Stores), the five indel-reference
tables beside the LD panels (ADR 0079 §6), the Pan-UKB GRCh37 variant index lifted by
the engine's own `lifted_rows`, and the indels the Admission Records of nine GRCh38
GWAS-SSF Stores logged as dropped for an undeclared reference (seven logged any).
The FASTA is the one the LD import lifts with,
`/data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz` (UCSC hg38, sha256
`c1dd8706…527d4`); the script derives a copy of the 25 primary contigs, named as Stores
name them and upper-cased (sha256 `a586c536…9dfca9`). Indels are normalised by
`bcftools norm -f <GRCh38> -m-any -c e` (bcftools 1.24), and independently by the
script's own left shift, which agrees with bcftools on all 52,071,674 simple indels
normalised. The script reads every source through the package's owners
(`canonical_alid`, `iter_variant_records`, `_open_indel_reference`,
`canonical_panel_alid`, `variant_chromosomes`, `lifted_rows`). Measured at `739f8759`.

Rows are classed by what each Store records (ADR 0105 §8), not by a blank `source_alid`
alone:

- **observed**: a source spelt the row;
- **completion-added**: blank, in a Store whose blank rows number exactly
  `provenance.completion.n_variants_new` (every completed Dense and Ragged Store), or,
  for OGS-00009, whose provenance a 0.2.0 conversion lost, absent from its archived
  observed-only predecessor (which holds no indel);
- **no-source**: blank in a Hybrid, whose completion fills cells but adds no rows: a
  Variant Reference row no source observed. A sample of 1,000 per Hybrid (all 612 in
  OGS-00011), read through the Store Reader, holds imputed cells only.

Seven Stores (OGS-00009, OGS-00012 to -17) were converted from 0.2.0 by
`rewrite-release --convert-legacy` and still sort their indels; each records
`variant_table.indel_order` as a deviation. Their A1 is not the reference, so they are
reported apart: each indel is normalised under a reading GRCh38 allows, and the
13,494,767 rows both readings fit were normalised both ways, giving the same unordered
pair every time.

**Reference-first Stores, observed indels**

| Store | indels | REF mismatch | respelt | % | merges (ALIDs collapsing) |
|---|---:|---:|---:|---:|---:|
| OGS-00003 FinnGen R13 pilot (GWAS-VCF) | 1,944,298 | 0 | 0 | 0 | 0 |
| OGS-00004 Hybrid GWAS-SSF (gnomAD axis) | 3,373,064 | 0 | 1,074 | 0.032 | 575 |
| OGS-00005 Hybrid GWAS-SSF (gnomAD axis) | 3,486,042 | 1 | 6 | 0.000 | 0 |
| OGS-00011 Hybrid GWAS-SSF EUR | 6,471,726 | 10 | 7,770 | 0.120 | 2,974 |
| OGS-00032 Hybrid GWAS-SSF EAS | 3,193,783 | 1 | 3,923 | 0.123 | 2,303 |
| OGS-00033 Hybrid GWAS-SSF AFR | 5,088,852 | 5 | 3,596 | 0.071 | 2,134 |
| **all six** | **23,557,765** | **17** | **16,369** | **0.069** | **7,986** |

Of the 16,369 respellings, 12,635 move the position, 1,690 only trim shared bases, and
2,044 are unanchored delins (2,041 in OGS-00011) that bcftools re-anchors, for example
`1:2922900:GAGAAC:GGAGT` → `1:2922901:AGAAC:GAGT`. A shift: `1:7392894:A:AATCA` →
`1:7392870:G:GATCA`, and OGS-00004 holds both spellings, so they merge. A trim:
`1:35020471:TA:TAA` → `1:35020471:T:TA`. A merge counts distinct pre-normalisation ALIDs
collapsing onto one: 7,893 groups.

**Elsewhere**

| source | indels normalised | respelt | % |
|---|---:|---:|---:|
| sorted Stores, observed (OGS-00012 to -17; 80 REF mismatches excluded) | 7,824,897 | 1,295 | 0.017 |
| completion-added rows, every completed Store | 10,650,315 | 11 | 0.000 |
| no-source rows, three Hybrids | 565,029 | 4 | 0.001 |
| panel tables, settled (UKB EUR and 4 HGDP+1kGP) | 7,731,423 | 11 | 0.000 |
| Pan-UKB, lifted, forward-strand blocks (379 REF mismatches excluded) | 1,743,579 | 2,654 | 0.152 |

### Findings

- **The size is small but not zero.** FinnGen (GWAS-VCF), the panels, and the panel
  rows completion adds are already left-aligned. The GWAS-SSF Hybrids carry nearly all
  of it. Normalising gains 2,070 variant joins summed over the 55 pairs of
  reference-first Stores and panels, at most 310 for one pair (OGS-00005 with OGS-00032:
  `10:101235752:GG:G` in OGS-00032 is OGS-00005's `10:101235751:TG:T`). With the lifted
  Pan-UKB index, 6,971 over 66 pairs, at most 857. Joins are counted on reference-first
  ALIDs, so an insertion and the deletion of one sequence stay two variants (ADR 0079 §1).
- **Completion imputes a variant that a source observed under another spelling.** This is
  a silent error in published Stores. In 121 merge groups across seven Stores, one row
  is observed and the other is completion-added or no-source. Completion unions exact
  ALIDs only, so it fills the panel's spelling beside the observed one, and ADR 0072's
  D5 never sees the pair. Read through the Store Reader, **70,256 Analysis-variant pairs
  hold both an observed and an imputed cell for one indel**. OGS-00013 rows 93727
  (`1:5499546:T:TAGAT`, observed in all 1,368 Analyses) and 93723 (`1:5499526:A:AAGAT`,
  imputed in 1,351 of them) are one insertion.

  | Store | groups | Analyses with both an observed and an imputed cell |
  |---|---:|---:|
  | OGS-00013 | 29 | 39,336 |
  | OGS-00014 | 26 | 21,390 |
  | OGS-00012 | 3 | 4,992 |
  | OGS-00015 | 15 | 3,555 |
  | OGS-00032 | 35 | 556 |
  | OGS-00033 | 12 | 355 |
  | OGS-00011 | 1 | 72 |

- **A declared reference is almost always the genome's.** GRCh38 contradicts 17 of the
  23,557,765 declared indels. Excluded and listed in the artifact, as are the 80 in
  the sorted MVP Stores (`1:206412644:C:CT` in OGS-00013, whose anchor base GRCh38
  does not carry).
- **A lift is where it goes wrong.** Of the 1,743,958 Pan-UKB indels on forward-strand
  chain blocks, GRCh38 contradicts the projected reference at 379 (0.022%), and 2,654 of
  the rest respell (0.152%), twice the Stores' rate. Of the 1,456 on reverse-strand
  blocks, GRCh38 contradicts the projected reference at 729 (50.1%). `lifted_rows`
  places an indel by its first base alone, which on that strand is the last base of the
  span, and complements its alleles without reversing them. For example, an hg19
  deletion projects to `1:143895947:ATAATT:A`, which GRCh38 does not carry. The other
  727 only carry a REF GRCh38 agrees with; that does not show they are the source's
  variant. No published Store holds a lifted indel (the ukb-b source of OGS-00009 has
  none; the GWAS-VCF reader refuses an indel under a lift, ADR 0044), but `lifted_rows`
  itself has no guard.

## Decision (proposed)

### 1. The normal form: VCF's left shift (question 2)

An indel's ALID is **trimmed and left-aligned** against the release's Reference
Assembly, as `bcftools norm -f` does it. Shared trailing bases are dropped, then shared
leading bases down to one anchor base, then the indel shifts left while the base before
it equals its moved sequence's last base. A1 stays the declared reference (ADR 0079).

Compared on one row set, the 23,557,748 REF-matching observed indels of the
reference-first Stores:

| normal form | respelt | % | widened |
|---|---:|---:|---:|
| VCF left shift | 16,369 | 0.069 | 0 |
| SPDI/VRS full justification | 20,406,267 | 86.6 | 20,404,200 |

Full justification spans the whole repeat, so it widens 86.6% of indels. Among the
widened ones (here over the Stores' observed and no-source rows), the median widening is
11 to 20 bases, and three widen by 501 to 1,999. The 2,044 unanchored delins are not
shifted by either form; bcftools re-anchors them, and they are listed in the artifact.
Left-shifted VCF is what nearly every source on the host already writes, so an ALID
read off a VCF stays the ALID. A fully justified ALID would not be a VCF record.
**Recommended: left shift.**

### 2. The reference, and a lift (question 3)

**The sequence is the release assembly's.** A build reads one FASTA, named by its
sha256 in the release's provenance. Every indel ALID is normalised against it, and an
indel whose declared reference the FASTA does not carry is **dropped and counted**
(`indel_reference_mismatch`): 17 of 23.6 M declared indels on GRCh38 sources. It is
never kept unnormalised and never respelt to fit.

**A lift projects an indel's span, not its first base.** Today `lifted_rows` maps one
base and, on a reverse-strand block, complements the alleles without reversing them.
The projection must instead:

1. map both ends of the reference allele's span, and require one chain block and one
   strand for both (the LD import's `_span` checks chromosome, strand and distance, not
   block identity);
2. reverse-complement the alleles on a reverse-strand block;
3. re-anchor on GRCh38, since reversal puts the anchor base on the right;
4. check the projected REF against GRCh38, dropping a contradiction as
   `lift_reference_mismatch` (379 of 1.74 M forward-strand Pan-UKB indels);
5. then trim and left-align, as for any indel.

REF agreement shows only that the REF matches; the end-and-block check is what ties
the projection to the source's variant. So the reference in an ALID is always
GRCh38's.

**Identity stays (Reference Assembly, ALID).** An indel's ALID is bound to its
assembly. Moving to T2T or a pangenome is a lift plus re-normalisation, and it may turn
a GRCh38 deletion into an insertion. No identity is claimed across assemblies. When the
reference allele is the minor one, nothing changes: A1 is the reference, not the major
allele.

### 3. Undeclared indels stay dropped (questions 4 and 5)

A genome lookup orients an anchored indel only when exactly one reading fits: an
insertion whose inserted bases do not repeat the bases after it. A deletion always fits
both readings, and so does an insertion of a tandem copy.

**On the rows actually dropped**, the distinct keys seven Admission Records logged as
undeclared indels. Nearly all the keys the genome orients are insertions; 956 are
unanchored.

| Store (reason) | keys | genome orients | % | both fit | fit neither |
|---|---:|---:|---:|---:|---:|
| OGS-00006 (`indel_ssf_unharmonised`) | 594,623 | 39,397 | 6.6 | 555,226 | 0 |
| OGS-00024 to -26 (`indel_ssf_unharmonised`) | 412,177 | 38,219 | 9.3 | 373,958 | 0 |
| OGS-00032 (`hm_columns`, `hm_code`) | 706,066 | 99,146 | 14.0 | 597,399 | 9,456 |
| OGS-00033 (`hm_columns`, `hm_code`) | 777,857 | 59,650 | 7.7 | 706,950 | 11,257 |
| OGS-00011 (`hm_columns`, `hm_code`) | 7,698,198 | 468,078 | 6.1 | 4,738,905 | 2,267,194 |

In OGS-00011's `hm_columns` layout, 29.5% of logged keys fit neither reading, and
224,021 lie off the primary contigs. The key there carries the study's alleles, so it
is not a reliable GRCh38 locus.

**On declared rows**, for comparison: of the 23,557,748 declared indels the genome
alone would orient 2,549,739 (10.8%), and 21,005,908 (89.2%) fit both readings. Of
those, 42.1% are insertions, which a rule "the long allele fits, so it is a deletion"
would misread: 26.1% on the UKB panel's settled indels, and 38.8% to 45.3% Store by
Store. Of the panels' unsettled indels, the genome would orient 240 of UKB's 56,372, and
none of HGDP+1kGP's 2,675,816.

**Recommended: keep dropping an undeclared indel (ADR 0079 §2).** Considered: recover
the 6.1% to 14.0% of dropped keys (by Store) the genome orients, recorded as
`indel_reference_from_genome`. Each would be right whenever the source's coordinates
and alleles are, but those sources say least about their alleles. A recovery that
returns only insertions also skews a Store's indels. Neither flanking sequence nor an
ancestral allele settles a both-fit indel: the flanks are the repeat, and an ancestral
allele says which state is older, not which allele the source called the reference.

### 4. SPDI and VRS at the edges (question 6)

Neither identifier is stored. **SPDI** can be computed from a left-shifted ALID; its
canonical (fully justified) form also needs the indel's right roll. **VRS 2.0** Alleles
(`ga4gh:VA.…`) need the fully justified state and the chromosome's refget digest, a
table of 25 constants per assembly. Both are computed in ogquery (#450), behind an
optional extra that reads a FASTA, when an interoperability consumer asks for them.
Considered: **store the roll** (a `uint16` per indel row; none measured above 1,999), so
that export needs no FASTA. Deferred until there is a consumer.

### 5. One owner (question 7)

`opengwasdb.variants` owns it, in a new module `opengwasdb/variants/left_align.py`
(layer 0): a `ReferenceSequence` protocol (`fetch(chrom, start, end) -> str`) with a
pysam `FastaFile` implementation, and `normalise_indel(seq, chrom, pos, ref, alt) ->
(pos, ref, alt)`, memoised per distinct indel. `orient_to_canonical` and `canonical_alid`
take the sequence as a required keyword, as `other_is_reference` was made required, so
a caller that forgets it fails at type-check and at run time. **Store ALIDs and panel
ALIDs go through the same function**: completion's `canonical_panel_alid`/`indel_key`,
the LD build (`ld/build/variant_set.py`, `ld/build/importing/lift.py`), and Variant
Reference extraction. Completion then unions normalised ALIDs, so it no longer imputes a
variant observed under another spelling (the 121 groups above). `sorted_spelling`
retires with #462. The import lift's own FASTA reader (`_reference`) gives way to the
protocol.

### 6. Format and rebuild (question 8)

**`format_version` 0.4.0, a new series.** A 0.3 reader that meets a 0.3.1 release
logs ogquery's generic newer-remainder warning (`check_format_version`) and reads it as
0.3.0. It then exact-matches ALIDs, so a join between a normalised Store and a 0.3.0
Store, or a lookup by a source's un-normalised spelling, misses the shifted keys in
silence. That is ADR 0105 §2's case: a reader that would miss lookups while treating
the release as fully understood is an incompatible change under spec §21.1, so the
series moves. A package without 0.4 refuses a 0.4.0 release by name. The 0.2.2
precedent (reference-first indels as a patch) is not followed. No compatibility
mechanism within 0.3 makes the miss loud: a manifest field an old reader ignores
changes nothing for that reader.

- **Rebuild, never rewrite.** A normalised ALID can move a row, and a merge makes two
  rows one, which ADR 0072's D5 must judge per Analysis from the source rows. So a 0.3
  Store reaches 0.4.0 only by a rebuild from its sources. `rewrite-release` and the
  converter keep writing 0.3.0. Epic #367 rebuilds every Store after its fixes, so this
  costs nothing extra if it lands first.
- **Completion refuses a source older than 0.4.0.** Otherwise it would place normalised
  panel indels beside un-normalised observed ones.
- **New Validation Rules** (spec §20.0): `variant_table.indel_trimmed`, reference-free,
  judged on every 0.4.0 release; and `variant_table.indel_left_aligned`, judged when
  `validate --reference-fasta` names a FASTA whose sha256 is the release's.
- **Admission** gains `indel_reference_mismatch` and `lift_reference_mismatch`, and the
  rule set's version moves.
- The release records `provenance.reference_sequence` (path, sha256, assembly).

## Implementation sketch

1. `opengwasdb/variants/left_align.py`: `ReferenceSequence`, `FastaSequence`,
   `normalise_indel`. Tested against `bcftools norm -f` on a FASTA built in the test, at
   the repeats `CA:CAA`, `C:CA`, `ACA:AA`, `TCA:TGA`, an unanchored delins, and the
   examples above.
2. Wire it into `orient_to_canonical` and `canonical_alid` (normalise.py), and into the
   two hot paths a contract test holds to them, `oriented_alid` and `alid_allele_arrays`
   (the second maps indel rows through the memo).
3. The 27 files of the #479 survey that form an ALID pass the sequence through: readers
   (`gwas_vcf`, `gwas_ssf`, `finngen`, `tabular`, `association_tsv`, `besd`, `fake`),
   routing (`extract`, `keys`, `lift`), `build/liftover.py`, `build/eaf_orientation.py`,
   `build/phenotype_sd_pipeline.py`, `layouts/hybrid/key_table.py`,
   `layouts/dense/indexed_subsets.py`, `layouts/ragged/build_besd.py`,
   `variants/reference.py`, `validation/validate.py`, `completion/ld_panel.py`, the LD
   build and store validation, and `scripts/ld/*`.
4. The span-aware projection of Decision 2 in `build/liftover.py`, shared with the LD
   import, with a guard in `lifted_rows` until it lands.
5. `--reference-fasta` on every build that can form an indel ALID, and on
   `complete-*`. A build without it fails before reading a source, and the FASTA's
   sha256 goes into the release's provenance.
6. ogquery: the 0.4 series in `SUPPORTED_FORMAT_VERSIONS` and `WRITTEN_FORMAT_VERSIONS`.
   A lookup of an untrimmed indel ALID is refused, naming the trimmed one, which needs
   no reference. ogquery cannot left-shift without a FASTA, so a trimmed indel ALID the
   release does not hold is reported absent with a diagnostic, not as a bare absence:
   "indel ALIDs are left-aligned from format 0.4.0; `ogdb normalise-alid
   --reference-fasta` gives the normal form".
7. LD Stores (#462) take reference-first and normalised indels together, in one LD
   Store format step. The panels respell 0 to 3 indels each; the Pan-UKB import respells
   2,654 and must take the span-aware lift.
8. Spec §4, §20.0 and §21, CONTEXT.md (ALID), `docs/store-format-compatibility.md`,
   ADR 0079 (amended), ADR 0089 (superseded on this point), and the sibling repository's
   query walkthrough, which shows indel ALIDs.

## Decisions needed

1. Normal form: VCF left shift (recommended) or SPDI/VRS full justification.
2. A declared reference GRCh38 does not carry: drop it (recommended), at build and after
   a lift. The lift projects an indel's span as Decision 2 lists.
3. Undeclared indels: keep dropping them (recommended), or recover the 6.1% to 14.0%
   of dropped keys (by Store) the genome orients.
4. SPDI/VRS: computed in ogquery on demand (recommended), with or without a stored roll.
5. Format: 0.4.0 (recommended), rebuilt only; completion refuses older sources.
6. The completion error above: repair or erratum for the seven published Stores, beside
   the rebuild.

## Further proposals (outside the main decision)

These are separate from normalising indels, and each needs its own ruling.

- **Trim equal-length substitutions.** A substitution whose alleles share a first or
  last base is an SNV in disguise and never joins it: `1:1948942:CC:TC` is
  `1:1948942:C:T`. Trimming needs no reference. The first stage of #479 counted 6,416
  such rows, 6,367 of them in OGS-00011, at `ef123316`; the current artifact does not
  measure them.
- **Require a FASTA for an SNV-only build too.** Decision 5 requires one only where an
  indel ALID can be formed. Requiring it everywhere would make every release record its
  sequence; it costs a 3 GB file on every builder.

## Consequences (if accepted)

- Every indel-forming build reads a GRCh38 FASTA. The host has none under
  `/data/opengwasdb/reference`, so one is installed there with its checksum first.
- About 0.07% of a reference-first Store's indel ALIDs change in a rebuild, more after a
  lift, and a few thousand merge per GWAS-SSF Hybrid. Their D5 outcomes are counted in
  the Admission Record.
- A lookup by an off-position indel ALID still finds nothing, now with a diagnostic.
- Completion stops imputing an indel a source observed under another spelling.
- A 0.3 package refuses 0.4.0 Stores by name; mixed 0.3/0.4 joins are impossible
  without an upgrade.
