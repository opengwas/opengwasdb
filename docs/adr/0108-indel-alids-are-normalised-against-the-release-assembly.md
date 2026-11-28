# Indel ALIDs are trimmed and left-aligned against the release assembly

**Status: Accepted** (27 Nov 2026). The owner ruled on each decision on 27 Nov
(Rulings, below). Nothing here is built yet: the build follows in epic #367's run as
`format_version` 0.3.1, after #300's routing work in `opengwasdb.variants` has landed.
One section is open: the owner's alternative spelling, alphabetical alleles with an
I/D flag (below), measured for a decision; it changes no ruling.

Issue [#479](https://github.com/opengwas/opengwasdb/issues/479), under epic #367. It
amends [ADR 0079](0079-indel-alids-spell-the-reference-allele-first.md) (§1 the
ALID, §3 after a lift, §6 panels), supersedes
[ADR 0089](0089-variant-identity.md)'s "the engine does neither", and gives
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
  variant. No published Store holds a lifted indel: the ukb-b source of OGS-00009 has
  none. The GWAS-VCF reader's one-row path refuses an indel under a lift (ADR 0044),
  but a two-pass build routes one through `lifted_rows`, which has no guard, and three
  test files pin such lifts, one of them the reverse-strand spelling
  `2:999001:T:TA` for hg19 `2:1000:A:AT` (found by #479's first build round).

## Decision

The owner ruled on each question on 27 Nov 2026. The rulings are listed at the end
(Rulings); each section below states what was ruled and why.

### 1. The normal form: VCF's left shift (question 2)

An indel's ALID is **trimmed and left-aligned** against the release's Reference
Assembly, as `bcftools norm -f` does it. Shared trailing bases are dropped, then shared
leading bases down to one anchor base, then the indel shifts left while the base before
it equals its moved sequence's last base. VCF's padding base is kept. A1 stays the
declared reference (ADR 0079). An SNV keeps its alphabetical sort (ADR 0079 §1) and
needs no reference.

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
**Ruled: left shift.**

### 2. The reference, and a lift (question 3)

**The sequence is the release assembly's.** A build reads one FASTA. Every indel ALID
is normalised against it, and an indel whose declared reference the FASTA does not
carry is **dropped and counted** (`indel_reference_mismatch`): 17 of 23.6 M declared
indels on GRCh38 sources. It is never kept unnormalised and never respelt to fit.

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
GRCh38's. **Ruled as stated.**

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

**Ruled: keep dropping an undeclared indel (ADR 0079 §2).** Considered: recover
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
table of 25 constants per assembly. **Ruled: both are computed on demand in ogquery
(#450), behind an optional extra that reads a FASTA**, when an interoperability consumer
asks for them. The roll (a `uint16` per indel row; none measured above 1,999) is not
stored.

### 5. One owner (question 7)

`opengwasdb.variants` owns it, in a new module `opengwasdb/variants/left_align.py`
(layer 0): a `ReferenceSequence` protocol (`fetch(chrom, start, end) -> str`,
`digest() -> str`) with an indexed-FASTA implementation, `FastaSequence`, and
`normalise_indel(chrom, pos, ref, alt, *, sequence) -> (pos, ref, alt)`, which raises
`ReferenceAlleleMismatch` for a declared reference the sequence does not carry. Its
callers memoise it per distinct indel. `orient_to_canonical` and `canonical_alid` take the sequence as a required
keyword, as `other_is_reference` was made required, so a caller that forgets it fails
at type-check and at run time. **Store ALIDs and panel ALIDs go through the same
function**: completion's `canonical_panel_alid`/`indel_key`, the LD build
(`ld/build/variant_set.py`, `ld/build/importing/lift.py`), and Variant Reference
extraction. Completion then unions normalised ALIDs, so it no longer imputes a variant
observed under another spelling (the 121 groups above). `sorted_spelling` retires with
#462. The import lift's own FASTA reader (`_reference`, which scans a plain gzip FASTA
for one whole chromosome) gives way to the protocol with #462, when the LD import also
takes an indexed FASTA; `FastaSequence` needs a `.fai` and never writes one.

The span projection of Decision 2 has its own owner beside it,
`opengwasdb/variants/span_lift.py` (layer 0): `project_indel_span(blocks, seq, chrom,
pos, ref, alt)`, over a chain-block lookup that returns the block holding a position, so
both ends can be required to share one. `build/liftover.py`'s `lifted_rows` and the LD
import's `lift.py` both call it; neither keeps its own indel projection.

### 6. Format 0.3.1 (question 8)

**Ruled: `format_version` 0.3.1, the compatible remainder,** against the recommendation
of 0.4.0, by 0.2.2's precedent (reference-first indels as a patch). A Store reaches it
only by a rebuild:

- **Rebuild, never rewrite.** A normalised ALID can move a row, and a merge makes two
  rows one, which ADR 0072's D5 must judge per Analysis from the source rows. So a 0.3.0
  Store reaches 0.3.1 only by a rebuild from its sources. `rewrite-release` and the
  converter keep writing 0.3.0 and 0.2.0. Epic #367 rebuilds every Store after its
  fixes, so this costs nothing extra.
- **Completion refuses a source older than 0.3.1.** Otherwise it would place normalised
  panel indels beside un-normalised observed ones. A package that predates 0.3.1 already
  refuses to complete a 0.3.1 source, as newer than it writes (spec §21.3).
- **The stamp.** `format_version_for` gains the left-aligned feature: a release whose
  indel ALIDs are normalised is 0.3.1, and one stamped 0.3.1 without the
  `alid_normal_form` entry (§7) disagrees with itself, which `manifest.format_stamp`
  fails.
- **New Validation Rules** (spec §20.0): `manifest.alid_normal_form`, the entry present
  and in its vocabulary on every 0.3.1 release; `variant_table.indel_trimmed`,
  reference-free, judged on every 0.3.1 release; and `variant_table.indel_left_aligned`,
  judged when `validate --reference-fasta` names a FASTA whose sequence digest is the
  release's.
- **Admission** gains `indel_reference_mismatch` and `lift_reference_mismatch`, and the
  rule set's version moves.
- The release records `provenance.reference_sequence` (path, file sha256, assembly).

ADR 0105 §2's rule asks whether a reader that does not know the change would miss
lookups while treating the release as understood. One that predates 0.3.1 would, for a
join across the two formats. Under 0.3.1 that is paid for by §7: a package that knows
0.3.1 makes every such join loud, and one that predates it is warned only generically.
That is the cost the owner accepted.

### 7. A mixed-version join is loud

A 0.3.0 Store joined with a 0.3.1 one must never silently miss a shifted indel. The
Store Reader is single-release: it never sees a join, which happens in completion, in
clumping against an LD Store, or in a user's own code over two releases' answers. What
every join has in common is that it opens two releases in one process, or carries ALIDs
from one release to a lookup in another. The mechanism is built on those two points.

**The fact: a manifest entry, `alid_normal_form`, required from 0.3.1.**

```json
"alid_normal_form": {
  "indels": "left_aligned",
  "sequence": {"assembly": "GRCh38", "digest": "<sha256 of the primary contigs' sequences>"}
}
```

- `indels` is a controlled vocabulary. 0.3.1 writes `left_aligned`. A release without
  the entry has its form derived from its stamp: `reference_first` from 0.2.2 to 0.3.0,
  `sorted` before 0.2.2, and `sorted` too for a converted release whose
  `provenance.converted_from.deviations` lists `variant_table.indel_order`
  (OGS-00009, OGS-00012 to -17). The derivation is one function of the Store Reader's,
  so no caller reads the stamp for it.
- `sequence.digest` is `ReferenceSequence.digest()`, a digest of the sequence, not of
  the FASTA file, so one sequence recompressed or re-wrapped gives one digest. It is
  defined, in these words in `FastaSequence.digest` too, as: The SHA-256, in
  lower-case hex, of one ASCII line per primary contig the FASTA holds, in the variant
  order (1-22, X, Y, MT): the contig's ALID chromosome label (spec §4), a tab, its
  length in bases, a tab, the lower-case hex SHA-256 of its upper-cased sequence, and
  a newline. Line wrapping, compression, case, contig naming (`chr1` or `1`) and
  contigs off the primary assembly do not enter it. For the LD import's UCSC hg38
  (sha256 `c1dd8706…527d4`) it is `263979d2…789e258`, computed both through
  `FastaSequence` and from the gzip source
  (`docs/benchmark-output/opengwasdb_479_left_align_verification.json`, where
  `normalise_indel` also agrees with bcftools on 10,000 Store indels). Left alignment is relative to a sequence, so two left-aligned releases normalised
  against different sequences are different forms. The file's sha256 stays in
  `provenance.reference_sequence`.
- A field and not the stamp alone, because LD Stores have their own format series and
  #462 gives them the same entry, so one comparison serves a Store Release against an
  LD Store; because the sequence is not in the stamp; and because spec §21.2 requires
  manifest-based feature discovery.
- A 0.3.1 release without the entry, or with a value outside the vocabulary, is
  refused at open (§21.2's unknown-vocabulary rule) and fails `validate`.

**The owners, all in ogquery's Store Reader, because every reader opens through it.**

1. `ogquery.format.AlidNormalForm` and `alid_normal_form(manifest)`: the form of a
   release or an LD Store, from the entry or the stamp. `StoreRelease.alid_normal_form`
   and the LD Store reader expose it.
2. `ogquery.format.require_joinable(a, b)`: raises `AlidNormalFormMismatch` when two
   forms differ, naming both releases, both forms, and the remedy (rebuild the older
   Store). There is no override. **Every join the package makes calls it before
   comparing a key**: completion against its panel and indel-reference tables,
   clumping (`opengwasdb.clumps.open_ld_stores`), the source-fidelity check, and any
   ogquery query that takes two releases.
3. **At open**, `open_release` and the LD Store's open record each opened release's
   form in a process-wide registry. Opening a release whose form differs from one
   already open in the process issues `MixedAlidNormalForms`, a `UserWarning`
   subclass, through `warnings.warn` and the log, naming both releases and both forms,
   once per pair of forms. It warns rather than refuses because opening two releases is
   not a join: `validate` over many Stores, the catalogue generators in
   `opengwasdb-stores`. A caller that joins makes it an error with
   `warnings.simplefilter("error", MixedAlidNormalForms)`. `ogdb`'s commands that
   open more than one release do so.
4. **An indel miss is never bare.** A lookup by an ALID string carries no form, so a
   join through a file, with one release open per process, is caught here. On a 0.3.1
   release, an untrimmed indel ALID is refused, naming the trimmed one (reference-free).
   On any release, an indel ALID that is absent is reported absent with a diagnostic
   naming the release's form: "indel ALIDs here are left-aligned against GRCh38
   (`<digest>`); an ALID from a release of another form may be spelt otherwise", or,
   on a 0.3.0 release, "indel ALIDs here are spelt as their source gave them".
   Answers (`Associations`) carry their release's form, so a tool joining two answers
   can call `require_joinable` on them.

The same check catches a join that is silent today: a converted Store that sorts its
indels against a reference-first one, where every deletion misses. Opening OGS-00013
beside OGS-00011 warns once this lands, before either is rebuilt.

**What an older package does.** A package that reads the 0.3 series but predates 0.3.1
(opengwasdb from the release epic #450 merged as, and every ogquery release that holds
the Store Reader to date) opens a 0.3.1 release with its generic newer-remainder
warning, logged at WARNING: "declares format_version=0.3.1, a newer compatible version
than this build knows (0.3.0). Reading it as that: anything added after it is not
visible here". It ignores `alid_normal_form`, as it ignores any manifest entry it does
not know (ADR 0034's superset rule), and exact-matches ALIDs. So it never opens a 0.3.1
Store unwarned, but the warning names no cause and stops no join: such a package
joining a 0.3.0 Store with a 0.3.1 one misses the shifted indels. It cannot damage a
Store: its completion refuses a 0.3.1 source as newer than it writes, and its `validate`
warns that the package must be upgraded. A package before the 0.3 series refuses both
Stores by series.

**Nothing in a 0.3.1 release can make that package louder.** Its warning's text is in
its own code. The only stronger lever is a manifest value outside its vocabulary, which
makes it refuse the release outright (§21.2): that is a series move under another name,
and §21.0 keeps that lever for vocabulary changes. It is not used. What a release can
do:

- the opengwasdb and ogquery releases that ship 0.3.1 raise their floors together
  (opengwasdb's `ogquery` pin, and `opengwasdb-stores`' requirement), so an environment
  upgraded for one gets both;
- `opengwasdb-stores`' catalogue and query walkthrough say that joining a 0.3.1 Store
  with an older one needs the package that knows 0.3.1;
- epic #367 rebuilds the published Stores together, so a 0.3.0 Store stays published
  beside a 0.3.1 one only for the length of the rebuild, or where a Store is not rebuilt.

**This is the cost of 0.3.1, and the precedent accepted it.** A package that reads the
0.2 series to 0.2.1 joins a 0.2.0 Store, which sorts its indels, with a 0.2.2 one,
reference-first, behind the same generic warning (spec §21.2), and misses every
deletion. Here the miss is smaller: 16,369 of 23.6 M observed indels in the
reference-first Stores respell (0.069%), and 2,070 joins over 55 Store/panel pairs
change.

### 8. The completion error is cleared by the rebuild

**Ruled: no repair and no erratum.** The seven Stores whose completion imputed an indel
a source observed under another spelling (121 groups, 70,256 Analysis-variant pairs
holding both an observed and an imputed cell; Findings) keep them until epic #367's
rebuild. The rebuild normalises panel and Store ALIDs through one function (§5), so
completion unions one spelling of each indel and imputes no observed one. Re-running
`benchmarks/measure_indel_normalisation.py` on the rebuilt Stores must find no merge
group holding an observed and a completion-added row. §7's check does not catch this
error, which is inside one release.

## Implementation sketch

1. **The sequence.** A GRCh38 FASTA of the 25 primary contigs installed under
   `/data/opengwasdb/reference` with its file sha256 and sequence digest recorded.
2. **`opengwasdb/variants/left_align.py`**: `ReferenceSequence` (with `digest()`),
   `FastaSequence`, `normalise_indel`. Tested against `bcftools norm -f` on a FASTA
   built in the test, at the repeats `CA:CAA`, `C:CA`, `ACA:AA`, `TCA:TGA`, an unanchored
   delins, and the examples above.
3. **ogquery's Store Reader** (§7), in an ogquery release before any 0.3.1 Store is
   written: `AlidNormalForm`, `alid_normal_form`, `require_joinable`,
   `AlidNormalFormMismatch`, `MixedAlidNormalForms` and the registry in `open_release`
   and the LD Store's open; 0.3.1 in `SUPPORTED_FORMAT_VERSIONS` and
   `WRITTEN_FORMAT_VERSIONS`, and `format_version_for`'s left-aligned feature; the
   untrimmed-indel refusal and the indel-miss diagnostic; `Associations` carrying the
   form. opengwasdb's `ogquery` floor moves to it.
4. **`opengwasdb/variants/span_lift.py`**: the span projection of Decision 2, called by
   `lifted_rows` and the LD import's `lift.py`. Until it lands, `lifted_rows` refuses an
   indel.
5. **Wire the normaliser** into `orient_to_canonical` and `canonical_alid`
   (normalise.py), and into the two hot paths a contract test holds to them,
   `oriented_alid` and `alid_allele_arrays` (the second maps indel rows through the
   memo). The 27 files of the #479 survey that form an ALID pass the sequence through:
   readers (`gwas_vcf`, `gwas_ssf`, `finngen`, `tabular`, `association_tsv`, `besd`,
   `fake`), routing (`extract`, `keys`, `lift`), `build/liftover.py`,
   `build/eaf_orientation.py`, `build/phenotype_sd_pipeline.py`,
   `layouts/hybrid/key_table.py`, `layouts/dense/indexed_subsets.py`,
   `layouts/ragged/build_besd.py`, `variants/reference.py`, `validation/validate.py`,
   `completion/ld_panel.py`, the LD build and store validation, and `scripts/ld/*`.
6. **Builds and completion write 0.3.1.** `--reference-fasta` on every build that can
   form an indel ALID, and on `complete-*`; a build without it fails before reading a
   source. The release records `alid_normal_form` and `provenance.reference_sequence`.
   Completion's panel keys go through the same normaliser and completion refuses a
   source older than 0.3.1. Admission gains `indel_reference_mismatch` and
   `lift_reference_mismatch`; `validate` gains §6's three rules.
7. **The package's joins call `require_joinable`**: completion, `clumps.open_ld_stores`,
   the source-fidelity check; `ogdb` commands that open more than one release make
   `MixedAlidNormalForms` an error.
8. **LD Stores (#462)** take reference-first and normalised indels together, in one LD
   Store format step, with the `alid_normal_form` entry. The panels respell 0 to 3
   indels each; the Pan-UKB import respells 2,654 and takes the span lift.
9. **Docs**: spec §2 (the entry), §4, §20.0 and §21 (0.3.1 in §21.1's table as a patch,
   with §7's cost), CONTEXT.md (ALID), `docs/store-format-compatibility.md` (the row
   lands with the build that writes 0.3.1, not with this ADR), ADR 0079 (amended),
   ADR 0089 (superseded on this point), and the sibling repository's catalogue and query
   walkthrough.
10. **Rebuild** every Store in epic #367's run, and re-run the measurement on the
    rebuilt Stores: no respelling, and no mixed observed/completion-added group.

## Alternative considered: alphabetical alleles with an I/D flag (owner, 27 Nov) -- open

**Open.** The rulings stand. This records the owner's question of 27 Nov and its
measurement, for a decision.

The scheme sorts an indel's alleles alphabetically, as an SNV's are, so A1 (the
effect allele) is the alphabetically first allele of every variant. A fifth field
carries the reference fact that allele order carries today: `1:1000:A:AGG:I` (the
reference is the shorter allele, `A`), `1:1000:A:AGG:D` (the longer, `AGG`).
Left-shift normalisation (§1) still runs underneath. Measured by
`benchmarks/measure_indel_flag_scheme.py`, through the readers of §Context, on its 20
Stores and 5 panel tables, at `dd68171a`
(`docs/benchmark-output/opengwasdb_479_indel_flag_scheme.json`).

**What it respells.** Every indel ALID gains the field: 27,722,373 indel rows in the
13 reference-first Stores. The flag is defined on every one, the 2,111 unanchored
delins and the 3,734 rows whose alleles are both longer than one base included,
because an indel's alleles always differ in length. It is undefined only for alleles
of one length: the 6,444 equal-length substitutions (6,395 in OGS-00011) keep four
fields, as SNVs do. Nothing is lost: every row converts back to its reference-first
ALID, and no two rows of a Store take one scheme ALID.

**A1 flips.** A row's allele order changes, so its A1 flips and its statistics are
re-signed, exactly when its reference sorts second: every anchored deletion (its
shorter allele sorts first) and 1,101 unanchored delins.

| Store (reference-first) | indels | A1 flips | % | observed indels | observed flips |
|---|---:|---:|---:|---:|---:|
| OGS-00001 | 16,102 | 7,632 | 47.4 | 0 | 0 |
| OGS-00003 | 1,944,298 | 1,071,568 | 55.1 | 1,944,298 | 1,071,568 |
| OGS-00004 | 3,373,064 | 1,646,356 | 48.8 | 3,373,064 | 1,646,356 |
| OGS-00005 | 3,486,042 | 1,704,650 | 48.9 | 3,486,042 | 1,704,650 |
| OGS-00006 | 471,223 | 325,947 | 69.2 | 0 | 0 |
| OGS-00011 | 6,472,338 | 3,503,302 | 54.1 | 6,471,726 | 3,503,074 |
| OGS-00024 | 2,210,189 | 1,083,469 | 49.0 | 0 | 0 |
| OGS-00025 | 415,581 | 197,419 | 47.5 | 0 | 0 |
| OGS-00026 | 486,484 | 232,841 | 47.9 | 0 | 0 |
| OGS-00032 | 3,401,773 | 1,729,169 | 50.8 | 3,193,783 | 1,640,327 |
| OGS-00033 | 5,445,279 | 2,778,362 | 51.0 | 5,088,852 | 2,600,140 |
| **all 13** | **27,722,373** | **14,280,715** | **51.5** | **23,557,765** | **12,166,115** |

OGS-00007 and OGS-00027 hold no indel. Rows a Ragged Store's completion added count as
indels and not as observed. The seven sorted Stores (OGS-00009, -12 to -17) flip no A1:
their alleles are already alphabetical. But their rows do not say which allele is the
reference, and GRCh38 alone settles the flag for only 1,380,866 of their 14,875,713
indels (9.3%); 13,494,767 fit both readings and 80 neither. They need the rebuild
either way.

**Panels.** A settled panel indel's sorted pair (its table's `allele1`, `allele2`)
with the flag its `reference` column gives is the scheme ALID of the Store's spelling:
all 7,731,423 settled indels of the five tables agree, with no failed round trip. The
2,732,188 unsettled ones get no flag, as today they get no reference-first ALID. Every
one of the 143 Store/Store and Store/panel pairs among the reference-first sources
shares the same variants in both spellings (68,246,570 in all). The difference is on the LD side. Under
reference-first, an LD Store's A1 flips, and its r is re-signed, for 3,841,243 of the
panels' settled indels, their deletions (#462). Under the scheme an LD Store keeps the
sorted A1 it has, and gains the flag.

**SPDI and VRS: exact.** The flag names the reference (the shorter allele under `I`,
the longer under `D`), so `(pos, ref, alt)`, and from it SPDI and VRS, follow as from a
reference-first ALID. The round trip above is that recovery, on every row. SNVs and
equal-length substitutions carry no reference in either spelling; SPDI reads theirs
from the FASTA, as it would today.

**Prefix twins: the flag is all that separates two variants.** An insertion and the
deletion of the same sequence at one site, `1:50481:G:GGT` and `1:50481:GGT:G`, become
`1:50481:G:GGT:I` and `1:50481:G:GGT:D`. A consumer that keeps four fields reads them
as one variant, the defect ADR 0079 fixed. The reference-first Stores hold 2,111,987
such sites, 4,223,974 rows (15.2% of their indel rows). Under reference-first the two
differ in their first four fields, so no truncation merges them.

**What it changes, by consumer.**

- **ALID grammar (spec §4) and parsing.** An ALID would have four fields for an SNV
  or a substitution and five for an indel. The alternative is a fifth field on every
  ALID, which renames every SNV too. Today's reader takes exactly four:
  - ogquery's `parse_canonical_alid` returns `None` for a five-field identifier, so a
    lookup by one is not read as an ALID;
  - `_identity_of` splits a stored ALID into four columns, which silently drops the
    flag from an answer holding only indels, and fails on one that mixes the two
    shapes.
- **ogquery.** The parser, identity splitting, routing keys and the ALID sidecar's
  lookups take the new grammar. `spells_indel_reference_first` and
  `refuse_reference_first_indel` change meaning.
- **Format and the 0.3.1 mechanism.** Changing the shape of every indel ALID and the
  sign of half the indel statistics is incompatible under spec §21.1: a 0.3 reader
  would misread it. So the scheme is a new series, 0.4.0, which a package without it
  refuses by name. It is not the 0.3.1 ruled for normalisation, and §7's mechanism,
  which keeps the 0.3 grammar, does not cover it.
- **Stores.** A rebuild, re-signing 12,166,115 observed indel rows (51.6%) in the
  reference-first Stores, where left alignment moves 16,369 and re-signs none.
- **LD Stores (#462).** Smaller under the scheme: they keep their sorted A1 and add the
  flag from the panel's reference, and re-sign no r. Under reference-first, #462
  re-signs r for the panels' 3.84 M deletions.
- **Completion's panel keys.** `indel_key`'s sorted pair plus the `reference` column
  is already the scheme ALID, so `canonical_panel_alid`'s respelling would go. Under
  reference-first it stays.
- **Clients and `opengwasdb-stores`.** Every parser, regex and join on
  `chr:pos:a1:a2` changes, and one that ignores a fifth field merges the prefix twins
  silently. In exchange, A1 is alphabetical for every variant. Under reference-first a
  client applies two rules (an SNV's alleles sorted, an indel's reference first), and
  both can be read from the ALID alone.

**Recommendation: keep reference-first, and do not adopt the flag.**

1. The scheme puts the reference fact in a field a consumer can drop, and dropping it
   is silent: 2.11 M sites in today's Stores would merge an insertion with its
   deletion. Reference-first carries the same fact in the allele order, which every
   four-field consumer keeps.
2. It re-signs about half of all indel statistics (14.28 M rows) for no gain in
   identity: all 143 joins are unchanged, and SPDI and VRS are exact either way.
3. It needs a new ALID grammar and a new series, 0.4.0, against ruling 5's 0.3.1.

Its advantages are real: one A1 rule for every variant, panel keys used as they are,
and the largest, LD Stores keeping their A1 (3.84 M r values not re-signed). The LD
cost belongs to #462, which can weigh re-signing r against keeping the panels' sorted
order inside the LD Store and spelling ALIDs reference-first where they are read.

**Decision for the owner.**

- **(a) Keep reference-first, as ruled** (recommended).
- **(b) Adopt the scheme as format 0.4.0.** That means a new ALID grammar in spec §4,
  ogquery and the clients; a Store rebuild re-signing 14.28 M indel rows; and a rule
  that makes a dropped flag loud where it can, such as a reader refusing a four-field
  indel ALID. No rule reaches a client's own truncation.

## Rulings (27 Nov 2026)

1. Normal form: **VCF left shift** (trim, then left-shift against GRCh38, keeping VCF's
   padding base). SNVs keep the alphabetical sort, with no reference needed.
2. Lifts and REF: an indel whose declared reference GRCh38 does not carry is **dropped
   and counted**. Indels lift by their **span**: both ends in one chain block,
   reverse-complemented on reverse-strand blocks, re-anchored, REF-checked against
   GRCh38, then normalised.
3. Undeclared indels: **keep dropping them**.
4. SPDI/VRS: **computed on demand in ogquery**, behind a FASTA-reading extra; the roll is
   not stored.
5. Format: **0.3.1**, against the recommendation of 0.4.0, with §7's mechanism making a
   mixed-version join loud in every package that knows 0.3.1, and its stated cost in one
   that does not.
6. The completion error: **no repair or erratum**; the rebuild, with one normaliser for
   panel and Store ALIDs, clears it (§8).
7. The further proposals below **stay outside this decision**.

## Further proposals (outside this decision)

These are separate from normalising indels; neither is ruled here.

- **Trim equal-length substitutions.** A substitution whose alleles share a first or
  last base is an SNV in disguise and never joins it: `1:1948942:CC:TC` is
  `1:1948942:C:T`. Trimming needs no reference. The first stage of #479 counted 6,416
  such rows, 6,367 of them in OGS-00011, at `ef123316`; the current artifact does not
  measure them.
- **Require a FASTA for an SNV-only build too.** §6 requires one only where an indel
  ALID can be formed. Requiring it everywhere would make every release record its
  sequence; it costs a 3 GB file on every builder.

## Consequences

- Every indel-forming build reads a GRCh38 FASTA. The host has none under
  `/data/opengwasdb/reference`, so one is installed there with its checksum first.
- About 0.07% of a reference-first Store's indel ALIDs change in a rebuild, more after a
  lift, and a few thousand merge per GWAS-SSF Hybrid. Their D5 outcomes are counted in
  the Admission Record.
- A lookup by an off-position indel ALID still finds nothing, now with a diagnostic
  naming the release's form.
- Completion stops imputing an indel a source observed under another spelling, once the
  seven affected Stores are rebuilt; until then they hold the 70,256 pairs.
- A package that knows 0.3.1 refuses a join across normal forms in its own code, and
  warns by name when a process opens releases of two forms, sorted converted Stores
  included. A package that predates 0.3.1 reads a 0.3.1 Store behind its generic
  warning, and misses shifted indels in a mixed join (§7).
