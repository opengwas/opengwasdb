# Every variant is keyed by its CPRA: normalised REF:ALT on GRCh38, signed for ALT

**Status: Accepted (27 Nov 2026), revised 28 Nov 2026.**

- **27 Nov.** The owner ruled that indel ALIDs are trimmed and left-aligned against
  GRCh38 at `format_version` 0.3.1, and that SNVs keep their alphabetical alleles
  (Rulings, below).
- **28 Nov** ([#517](https://github.com/opengwas/opengwasdb/issues/517)). The owner
  widened the rule. **Every** variant's key, SNVs and substitutions included, is the
  normalised VCF representation on GRCh38, `chrom:pos:REF:ALT`. Every statistic is
  signed for ALT: the effect allele is ALT, and EAF is the ALT frequency. The format
  is **0.4.0**.
- **28 Nov, on the measurement.** These rulings follow from the measurement:
  - a row whose alleles do not include the GRCh38 base is dropped, never complemented;
  - an undeclared indel stays dropped (ruling 3 stands);
  - an equal-length substitution is trimmed first.
- **28 Nov, owner, on #517.** The key is named **CPRA**, not ALID: ALID named the
  alphabetical scheme this replaces. The docs, CONTEXT.md, the spec and 0.4.0's names
  (manifest keys, the variant-table column and file names) say CPRA; code identifiers
  are renamed in #517's slices as each is touched. CPRA formation lives in **ogquery**,
  against a memory-mapped byte genome (§7).
- **1 Dec, owner, on [#367](https://github.com/opengwas/opengwasdb/issues/367) (D1;
  [#540](https://github.com/opengwas/opengwasdb/issues/540)).** A lifted SNV whose
  GRCh38 base is the source's other allele is **kept**, with REF taken from GRCh38 and
  its statistics re-signed. Ruling 2 is narrowed for SNVs only (the note after the list
  below).
- **1 Dec, owner, on [#367](https://github.com/opengwas/opengwasdb/issues/367) (D7;
  [#542](https://github.com/opengwas/opengwasdb/issues/542)).** A GWAS-SSF row whose
  `hm_code` is 14, 15 or 16 is **kept** where its raw GRCh38 position and rsid check
  out against dbSNP (the note after the list below).

*Clarification, 28 Nov 2026 (#517's contract slice); the decision is unchanged.* Where
Implementation item 1 says spec "§9 (signed for ALT)", it means spec **§5**, Allele
orientation and signed statistics. Spec §9, EAF and INFO metadata, changes too, because
EAF becomes ALT's frequency. Both are written in the spec, with §2, §4.0, §20.0a and §21.

*Settled past this ADR, 28 Nov 2026 (#517's contract slice, on the owner's rulings).*
The spec settles six points this ADR leaves open or states otherwise. Where the two
differ, the spec holds.

- **Resolved rows carry no `effect_allele`.** §9 item 4 and Implementation item 5
  ("effect = ALT in `resolve_rows`") have every resolved row carry `effect_allele`, ALT
  on a 0.4.0 release. The owner's query contract (above: "no per-row orientation
  flag") rules otherwise. A 0.4.0 row carries `ref`, `alt` and `cpra`, and no
  `effect_allele`. The release states ALT once, in `cpra_normal_form.signed_for`, and
  an `Associations` answer carries that form (spec §19). A 0.3 release's rows keep
  `effect_allele`.
- **`variant_table.cpra_shape`, not `variant_table.indel_trimmed`** (§8). Trimming
  applies to SNVs and substitutions too (§2), so the reference-free rule judges every
  row and is named for that (spec §20.0a).
- **One option, `--byte-genome PATH`.** §8's `validate --reference` is
  `validate --byte-genome`. The same option gives the Byte Genome to every build, every
  `complete-*` and #518's `to-cpra`. A reference is always a Byte Genome, so §8's "(or a
  FASTA)" is withdrawn. A 0.4.0 build and every `complete-*` refuse to run without it
  (spec §2).
- **`lift_reference_mismatch` for lifted SNVs and substitutions.** Ruling 2 extends the
  lifted indel's REF check to them. A lifted SNV or substitution whose declared REF,
  projected, GRCh38 does not carry is dropped and counted as `lift_reference_mismatch`.
  §3's `ref_mismatch` is for a native row. *Narrowed 1 Dec 2026 for SNVs* (the note
  below): a lifted SNV whose GRCh38 REF is the source's other allele is kept, with REF
  taken from GRCh38 and its statistics re-signed. A lifted SNV whose projected REF
  disagrees with GRCh38 and whose other allele does too is still dropped, and so is
  every lifted substitution and indel whose projected REF disagrees.
- **`contig_not_primary`** (owner, 28 Nov). A GRCh38 source row on a contig other than
  the 25 primary ones (`chrUn_…`, alt or random) is dropped and counted under this new
  Admission reason, logged as `allele_not_reference` is, because a CPRA exists only on
  the primary contigs. So `admission/17` adds five reasons, not §8's four.
- **A declared substitution is checked untrimmed** (§3: "nothing is kept unchecked").
  Its whole declared REF is compared with GRCh38's span at its position, and only then
  trimmed. `CC`/`TC` with `CC` declared, at a genome `CA`, is `ref_mismatch`. An
  undeclared one is trimmed first (ruling 9).

*Clarification, 1 Dec 2026 (the owner's ruling on #367, D1; implemented by #540).* The
0.4.0 shakedown found that ruling 2's extension to SNVs dropped real variants. In
ukb-b-10001, 12,068 of 12,109 `lift_reference_mismatch` drops have the GRCh38 base equal
to the hg19 ALT. In ukb-b-10753 the figure is 12,999 of 13,058. That is about 0.23% of
each hg19 Analysis: the reference base changed between assemblies, and the variant did
not. HNF1B's observed z of 6.6 was imputed as 5.16, and 39 such drops at chr17 ~74.85 Mb
pushed one LD block across the completion gate.

So a lifted **SNV** whose declared REF, projected, GRCh38 does not carry, but whose
other allele GRCh38 does, is formed with REF taken from GRCh38. It goes through
`to_cpra` with the other allele declared, exactly as a native site that declares that
allele. Its effect allele's position (REF or ALT) signs its statistics for the
resulting ALT, as for any row (spec §5). Its rows are admitted and counted
`lift_reference_changed` in the Admission record, not dropped. The rule set's reasons
are unchanged, but what it admits and counts changed, so it is `admission/18` (ADR
0072's amendment of 2 Dec 2026), and `validate` fails a 0.4.0 release built under
`admission/17` (`manifest.lift_reference_changed`). `to-cpra --assembly GRCh37` spells
such a row as a Store keeps it.

What stays dropped as `lift_reference_mismatch`:

- a lifted SNV GRCh38 carries neither allele of (about 41 an Analysis);
- a lifted substitution or indel whose projected REF disagrees with GRCh38, even where
  GRCh38 carries its other allele. The ruling names SNVs, and for an indel the other
  allele as REF turns an insertion into a deletion. A lifted substitution or indel whose
  projected REF agrees is formed as before.

A build refuses a `lift_reference_mismatch` SNV whose GRCh38 base is either of its
alleles (`LiftMismatchCarriesAllele`), so a settlement that drops one again fails.

The LD import's lift (`opengwasdb.ld.build.importing.lift._project_substitution`)
**should follow** but is **not changed here**:

- Why it should follow: Pan-UKB's GRCh37 REF changes at the same sites. A CPRA a GWAS
  Store now holds would otherwise be missing from the LD Store that completes it.
- What the change is: its rows would take sign −1 and the complemented frequency. The
  `sign` the matrix writer already multiplies by (`importing.matrix.correlation`) is the
  mechanism.
- Why not here: it changes the LD Store's loss record (ld-store §2, ADR 0111), and #526
  is rebuilding those LD Stores now. It follows under #526 (the orchestrator's ruling of
  2 Dec 2026).

*Clarification, 1 Dec 2026 (the owner's ruling on #367, D7; implemented by #542).* A
row of an older GWAS Catalog harmonised file whose `hm_code` is 14, 15 or 16 was dropped
as `hm_unplaced` by every build (#410): its harmoniser placed it nowhere, and its
main-column position may be GRCh37 or on a scaffold. Most of those positions are right:
the 0.4.0 shakedown of OGS-00032 found 228 such rows on chr21–22, in two Analyses, every
one carrying an rsid. A 0.4.0 Dense or Hybrid build now reads such a row at its raw
position and, once ordinary routing is final, settles the CPRA it forms as an
undeclared site's, with the Byte Genome this ADR's §7 names, so it never changes how
another row is routed (round-1 ruling on #542, 2 Dec 2026), nor another row's admission
or value, nor whether the build succeeds (round-2 ruling): where there is doubt, the row
is dropped. It keeps the row only where its source is on GRCh38, dbSNP names that CPRA,
every ordinary declaration of its Routing Key routes there unblocked (or none sighted
it), no version-2 Variant Reference freezes the key otherwise, no ordinary row of its
own Analysis is placed at that CPRA, and the row's own rsid cell is empty or names an
rsid dbSNP's for that CPRA (the rsid it names it by, one merged into that one, or one
its dispute lists, ADR 0110); each row is judged on its own. The check is dbSNP's, not
the genome's alone, because a GRCh37 SNV position lands on a GRCh38 base matching one of its alleles
by chance often enough to be no evidence. Kept rows are counted `hm_unplaced_verified`
in the Admission record; this is part of `admission/18` (ADR 0072's amendment of 2 Dec
2026), and `manifest.lift_reference_changed`'s finding on an `admission/17` release says
so. A Ragged build, which settles no site, still drops them all. Spec §4.0, §4.1.

*Clarification, 2 Dec 2026 (the owner's ruling on #543, epic #367 D6).* A lifted site is
projected by the chain alone, and the chain and dbSNP's own remapping sometimes
disagree: of a 78-row sample of lifted rows whose source rsid dbSNP 157 places elsewhere,
checked against NCBI, half were a wrong lift and a tenth a segmental duplication. So once
a lifted site's CPRA is settled, a 0.4.0 build looks its source rsid up in its dbSNP
table and drops the site as `lift_rsid_disagrees` where the nearest place dbSNP gives
that rsid (its own CPRAs, those a dispute lists it at, and its current rsid's if it was
merged away, ADR 0110) is 100,000 bp or more away, or only on another chromosome. An
rsid dbSNP does not place, no rsid, an rsid placed at the site's own position with other
alleles, and anything nearer are kept; a GRCh38 source is never asked. A Dense or Hybrid
build asks once per site, with the first rsid its sources name it by; a Ragged build
asks per row. This is part of `admission/18` (ADR 0072's amendment of 2 Dec 2026).
Spec §4.0.

In this ADR, **ALID** names today's key, `chr:pos:A1:A2` (SNVs alphabetical, indels
reference-first since 0.2.2), and **CPRA** the 0.4.0 key.

The revision supersedes ruling 5 (0.3.1) and the alphabetical SNV rule. The 27 Nov
spelling and the owner's I/D-flag spelling stay below as alternatives considered, with
their numbers. Nothing is built yet: the build is #517's done-when (Implementation,
below), after #300's routing work in `opengwasdb.variants` has landed. #518, the tool
that aligns a user's own table, builds on its owner.

Issues [#479](https://github.com/opengwas/opengwasdb/issues/479) and #517, under epic
#367. This ADR:

- supersedes [ADR 0079](0079-indel-alids-spell-the-reference-allele-first.md)'s ALID
  (§1, reference-first indels, alphabetical SNVs, signed for A1), and amends its §3
  (after a lift) and §6 (panels);
- supersedes [ADR 0089](0089-variant-identity.md)'s "the engine does neither";
- gives [ADR 0017](0017-long-allele-normalisation-and-hashing.md)'s first sentence the
  meaning its clarification of 27 Nov withdrew.

LD Stores follow it (#462), and ogquery owns CPRA formation (§7). The numbers come
from three scripts, each named with its output where it is used:

- `benchmarks/measure_indel_normalisation.py` (indels, stage 1);
- `benchmarks/measure_indel_flag_scheme.py` (the I/D flag);
- `benchmarks/measure_ref_alt.py` (REF:ALT for every variant).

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


### What REF:ALT changes (measured 28 Nov, before the build)

`benchmarks/measure_ref_alt.py` at `b82d4595`, from a clean tree, on the 20 published
Stores (`docs/benchmark-output/opengwasdb_517_ref_alt.json`; 6 min, 7 workers). Every
row, read through the Variant Table's owner, is put against the GRCh38 base or span at
its position.

Today a statistic is signed for the ALID's first allele, A1: an SNV's alphabetically
first allele, a reference-first Store's declared indel reference, a sorted Store's
alphabetically first indel allele. Under REF:ALT it is signed for ALT. So:

- a row whose **A2 is REF** is **respelt**: its alleles swap, and A1 becomes ALT, so its
  sign stands;
- a row whose **A1 is REF** keeps its ALID string (bar an indel's left shift) and is
  **re-signed**: its statistics referred to REF and now refer to ALT.

Every indel of a reference-first Store is re-signed; about half of every Store's SNVs
are respelt and the other half re-signed.

| Store | indel spelling | variants | SNVs | SNVs respelt | variants re-signed | % | Analyses | strand flips | neither | indel REF mismatch |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OGS-00001 | ref-first | 118,103 | 102,001 | 50,759 | 67,343 | 57.0 | 10 | 1 | 0 | 0 |
| OGS-00003 | ref-first | 21,327,043 | 19,382,745 | 9,689,464 | 11,637,579 | 54.6 | 10 | 0 | 0 | 0 |
| OGS-00004 | ref-first | 23,726,262 | 20,353,197 | 10,189,707 | 13,536,546 | 57.1 | 9 | 8 | 0 | 0 |
| OGS-00005 | ref-first | 18,483,436 | 14,997,394 | 7,720,573 | 10,762,859 | 58.2 | 10 | 3 | 0 | 1 |
| OGS-00006 | ref-first | 12,058,872 | 11,587,649 | 5,791,700 | 6,267,172 | 52.0 | 1,400 | 0 | 0 | 0 |
| OGS-00007 | ref-first | 159,816 | 159,816 | 80,225 | 79,586 | 49.8 | 10 | 5 | 0 | 0 |
| OGS-00009 | sorted | 11,191,070 | 10,541,407 | 5,269,825 | 5,309,732 | 47.4 | 2,514 | 58 | 30 | 0 |
| OGS-00011 | ref-first | 47,920,732 | 41,441,999 | 20,466,863 | 26,922,637 | 56.2 | 3,245 | 490,145 | 36,905 | 10 |
| OGS-00012 | sorted | 20,548,967 | 19,254,615 | 9,627,229 | 9,716,880 | 47.3 | 1,669 | 0 | 12 | 0 |
| OGS-00013 | sorted | 40,200,979 | 36,184,973 | 18,093,456 | 18,486,064 | 46.0 | 1,368 | 0 | 21 | 0 |
| OGS-00014 | sorted | 30,380,465 | 27,017,333 | 13,511,166 | 13,847,377 | 45.6 | 1,053 | 0 | 19 | 0 |
| OGS-00015 | sorted | 11,650,615 | 9,417,976 | 4,712,724 | 4,959,840 | 42.6 | 241 | 0 | 8 | 0 |
| OGS-00016 | sorted | 27,929,380 | 26,537,156 | 13,267,886 | 13,363,556 | 47.8 | 1,691 | 0 | 20 | 0 |
| OGS-00017 | sorted | 21,549,493 | 19,620,525 | 9,808,262 | 9,980,748 | 46.3 | 2,754 | 0 | 0 | 0 |
| OGS-00024 | ref-first | 12,703,501 | 10,493,312 | 5,249,757 | 7,453,744 | 58.7 | 1,034 | 0 | 0 | 0 |
| OGS-00025 | ref-first | 2,293,885 | 1,878,304 | 940,982 | 1,352,903 | 59.0 | 1,038 | 0 | 0 | 0 |
| OGS-00026 | ref-first | 2,746,673 | 2,260,189 | 1,133,639 | 1,613,034 | 58.7 | 971 | 0 | 0 | 0 |
| OGS-00027 | ref-first | 8,925,496 | 8,925,496 | 4,465,437 | 4,460,023 | 50.0 | 19,250 | 17 | 4 | 0 |
| OGS-00032 | ref-first | 18,286,586 | 14,884,766 | 7,449,737 | 10,827,265 | 59.2 | 369 | 9,402 | 54 | 1 |
| OGS-00033 | ref-first | 35,073,658 | 29,628,378 | 14,838,495 | 20,210,671 | 57.6 | 193 | 24,066 | 157 | 5 |
| **all 20** | | **367,275,032** | **324,669,231** | **162,357,886** | **190,855,559** | **52.0** | | **523,705** | **37,230** | **17** |

"variants" counts every row. "SNVs respelt" is the SNVs whose reference base sorts
second. "variants re-signed" is the rows whose A1 is REF: SNVs, trimmed substitutions
and indels. A re-signed variant's cells are at most its variants × the Store's Analyses,
321.6 billion in all; the arrays were not read, so that is a bound on a Dense grid's
cells, missing ones included, not a count. "strand flips" and "neither" are the rows
dropped as `allele_not_reference` (§4). The 1,271 rows of OGS-00009 off the primary
contigs are not judged.

- **Strand flips, a published silent error: 522,606 SNVs are stored on the other strand
  of GRCh38**, where only a complement matches the genome. 489,046 are in OGS-00011, and
  most of the rest in OGS-00033 and OGS-00032 (harmonised GWAS-SSF), for example
  `1:10389:C:T` at a genome `A`. Today's alphabetical spelling stores each under an ALID
  that does not join the same variant elsewhere: a source on the forward strand names it
  by the complement pair. No error is raised. Under the 28 Nov ruling they are dropped
  (§4), never complemented, so the 0.4.0 rebuild clears it.
- **Neither allele, nor a complement, is the reference: 36,886 SNVs**, 36,856 of them
  spelt by a source. **Every one is a palindromic pair**, A/T at a genome C or G, or C/G
  at an A or T: for example `1:10174:A:T` at a `C` (OGS-00011). A non-palindromic pair's
  two alleles and their complements cover all four bases, so it always matches or
  strand-flips. #517's first example, G/T at a genome A, is a strand flip (T's
  complement is A).
- **Equal-length substitutions are trimmed first** (§2). 6,416 of the 6,444 become SNVs,
  for example `1:1948942:CC:TC` → `1:1948942:C:T`. Of those, 1,099 only match by
  complement and 250 match neither strand. The 28 that stay substitutions are true
  multi-base changes: 14 match neither strand, 0 only a complement. The 80 sorted-Store
  indels whose alleles fit neither reading are dropped the same way.
- **In all, 563,046 rows are dropped as `allele_not_reference`**:
  - the strand flips and the rows matching neither strand above;
  - 1,715 at a genome `N`;
  - 396 that lie past their contig's end;
  - the 80 indels.

  528,763 of them are OGS-00011's.
- **REF mismatches:** 17 declared indels of the reference-first Stores, as stage 1
  found. In the sorted Stores, 13,494,767 indels fit both readings, which only their
  sources can settle (the rebuild re-reads them), and 3 fit only A2.
- **Left alignment** respells 17,357 indels: those the reference-first Stores declare,
  and those the genome settles in the sorted ones.

**The lookup's cost.** For each Store, the REF lookup is timed apart from reading its
Variant Table, with the genome memory-mapped (one 3.1 GB byte file, page cache shared by
the workers).

- **OGS-00013, the largest Store** (40,200,979 variants): the gather of its 36,184,973
  SNV and substitution sites took 0.50 s warm (14 ns a site), and 0.70 s on the first
  pass, which faults the map's pages in. Left-shifting the 394,548 indels GRCh38 settles
  took 1.3 s. Reading its Variant Table took 138.5 s, so the lookup is 1.4% of it.
- **OGS-00011** (47,920,732 variants, reference-first): the gather took 0.54 s warm
  (0.75 s first), and its 6,472,328 indels left-shifted in 15.9 s (2.5 µs each, in
  Python), against 162.9 s to read its table: 10%.

Across the 20 Stores the warm gather took 13 to 19 ns a site (Stores above a million
sites), and the first pass at most 0.75 s. In an earlier run on a heavily loaded host,
not kept, the first pass took up to 39 s while seven workers waited on page faults; a
build pays that once per page per host. Indels took 2.3 to 3.3 µs each. A build reads
its sources, which are larger than the Store, so the lookup's share there is smaller
still.

### The query contract around it (owner, 28 Nov)

- A Store is queried only by an rsid or a CPRA.
- Every result carries the CPRA, REF and ALT, with beta and EAF signed for ALT and no
  per-row orientation flag; users align their own tables first, with #518's tool.
- rsids come from dbSNP, indexed as integers, with a per-Store alias index (#524), in
  the same 0.4.0 step.

## Decision (revised 28 Nov 2026)

### 1. The rule: REF:ALT for every variant, signed for ALT

A variant's key is its **CPRA**, `chrom:pos:REF:ALT`, its normalised VCF
representation on the release's Reference Assembly, GRCh38. REF is the GRCh38 allele
(§3), and an indel is trimmed and left-aligned (§2). This holds for SNVs, equal-length
substitutions and indels alike, so one rule replaces today's two: alphabetical alleles
for an SNV, the declared reference first for an indel (ADR 0079).

**Every statistic is signed for ALT.** Beta, z and the direction of effect refer to
ALT, and the Effect Allele Frequency is ALT's frequency. Every builder's orientation
step flips a source row whose effect allele is REF, the same mechanism that flips for
allele order today.

The convention follows:

- OpenGWAS GWAS-VCF, whose `ES` is ALT's effect;
- gnomAD's `AF`, plink's and Pan-UKB LD's;
- most consortium files.

The identifier is the field's own: gnomAD, Open Targets, FinnGen and Pan-UKB all write
`CHROM POS REF ALT`. It translates exactly to SPDI and VRS (§6). A build already needs
the reference sequence for indels, so the alphabetical SNV rule no longer saves it
anything.

### 2. The normal form: VCF's left shift (question 2)

An indel's CPRA is **trimmed and left-aligned** against GRCh38, as `bcftools norm -f`
does it:

- shared trailing bases are dropped;
- then shared leading bases, down to one anchor base;
- then the indel shifts left while the base before it equals its moved sequence's last
  base.

VCF's padding base is kept, and REF stays first. **An equal-length substitution is
trimmed first** (ruled 28 Nov): shared trailing, then leading bases go, so `CC:TC` is
the SNV `C:T` and joins the SNV it is. Rule 1 then applies. Of the 6,444
substitutions in the published Stores, 6,416 become SNVs (Context). The owners are
`normalise_indel` and, for the trim, `trim_alleles`, built in
`opengwasdb.variants.left_align` (slice 2), which moves to ogquery (§7).
`normalise_indel` agrees with bcftools on all 10,000 Store indels checked
(`docs/benchmark-output/opengwasdb_479_left_align_verification.json`).

Compared on one row set, the 23,557,748 REF-matching observed indels of the
reference-first Stores:

| normal form | respelt | % | widened |
|---|---:|---:|---:|
| VCF left shift | 16,369 | 0.069 | 0 |
| SPDI/VRS full justification | 20,406,267 | 86.6 | 20,404,200 |

Full justification spans the whole repeat, so it widens 86.6% of indels. Among the
widened ones (here over the Stores' observed and no-source rows), the median widening
is 11 to 20 bases, and three widen by 501 to 1,999. The 2,044 unanchored delins are
not shifted by either form; bcftools re-anchors them, and they are listed in the
artifact. Left-shifted VCF is what nearly every source on the host already writes, so
a CPRA read off a VCF stays the CPRA. A fully justified key would not be a VCF
record. **Ruled 27 Nov: left shift.**

### 3. REF comes from GRCh38

**The sequence is the release assembly's.** A build reads one reference, the byte
genome (§7), whose sequence digest the manifest names (§9). REF is settled once per
site, as follows.

- **A source that declares REF/ALT** (GWAS-VCF, harmonised GWAS-SSF's `hm_code` 10/11
  layout, FinnGen) is checked against the genome. A declared REF the genome does not
  carry is **dropped and counted**: `ref_mismatch` for an SNV or a substitution,
  `indel_reference_mismatch` for an indel. Today the latter is 17 of 23.6 M declared
  indels. Nothing is kept unchecked or respelt to fit.
- **A source that gives only effect and other alleles.**
  - For an SNV, the allele equal to the genome base is REF.
  - If neither is, the row is **dropped and counted** as `allele_not_reference`, even
    where a complement matches (ruled 28 Nov). It is never complemented: A/G at a
    genome T may be a forward-strand multi-allelic site, not a reverse-strand report.
  - A palindromic SNV (A/T, C/G) takes REF from the genome. Its effect-allele strand
    ambiguity stays the EAF orientation check's job (`build/eaf_orientation.py`).
- **Neither allele is the reference** (§4): dropped and counted.
- **An indel** is left-shifted (§2) with its declared REF checked against the genome,
  and an undeclared indel is handled as §5 states.

**A lift projects a variant's span, not its first base.** Until #479, `lifted_rows`
placed every variant by its first base and, on a reverse-strand block, complemented
the alleles without reversing them. #479 changed both. A multi-base substitution is
placed by its span (`_place_span`, `ecbdd324`): every base on one contig and strand, each
the next along in the strand's direction, so within one chain block, by
`span_lift.span_target`, which the
LD import shares (`5490c968`). #517 moved the builders' lift onto the chain's blocks
themselves (`span_lift.span_in_one_block`, both ends in one block of one chain), the
rule its indel projection uses, since two chains meeting with no gap pass the per-base
run but are not one block. On a reverse-strand block its alleles are
reverse-complemented by the one projection every lift calls,
`project_lifted_alleles`. An indel is refused until its projection is built
(`IndelLiftRefused`, slice 4a). That projection must:

1. map the reference allele's span, and require it to lie in one chain block and on
   one strand (`span_target` maps every base of the span and requires each to land
   next to the one before, which a block boundary always breaks);
2. reverse-complement the alleles on a reverse-strand block;
3. re-anchor on GRCh38, since reversal puts the anchor base on the right;
4. check the projected REF against GRCh38, dropping a contradiction as
   `lift_reference_mismatch` (379 of 1.74 M forward-strand Pan-UKB indels);
5. then trim and left-align, as for any indel.

REF agreement shows only that the REF matches; the end-and-block check is what ties
the projection to the source's variant. So the REF in a CPRA is always GRCh38's.

**Identity stays (Reference Assembly, CPRA).** A CPRA is bound to its assembly.
Moving to T2T or a pangenome is a lift plus re-normalisation, and it may turn a GRCh38
deletion into an insertion. No identity is claimed across assemblies. When the
reference allele is the minor one, nothing changes: REF is the reference, not the
major allele, and ALT's effect is still the effect.

### 4. Alleles that do not include the reference: dropped and counted

**Ruled 28 Nov (owner): a row whose alleles do not include the GRCh38 base is dropped
and counted as `allele_not_reference`, and never complemented.** A row whose alleles
match only by complement, A/G at a genome T, may be a forward-strand multi-allelic site
rather than a reverse-strand report, so complementing it could store the wrong variant.
The same drop takes a row neither of whose alleles, nor their complements, is the
genome's, for example a palindromic A/T at a genome C. It also takes a position where
the genome reads `N` or that lies past its contig's end. The rule set's version moves.

Today such rows are stored under their sorted alleles. The strand flips among them are
a **published silent error**: 522,606 SNVs, 489,046 of them in OGS-00011, sit under
ALIDs that do not join the same variant from a forward-strand source, and nothing says
so. The 0.4.0 rebuild clears it by dropping them, as ruling 6 lets the rebuild clear
the completion error. Measured before the build lands (Context, "What REF:ALT
changes"): 563,046 rows in all, 522,606 complement-matching SNVs and 36,886 that match
neither strand among them. The figures #517 quotes, 522,608 complement-matching rows
(489,048 in OGS-00011) and 38,963 matching neither strand, come from the same
measurement before substitutions were trimmed. Trimming (§2) turns 6,416 substitutions
into SNVs: 1,099 of those match only by complement and 250 neither strand, where 1,997
substitutions had matched neither before.

### 5. Undeclared indels stay dropped (questions 4 and 5)

**Ruling 3 stands: an undeclared indel is dropped** (ADR 0079 §2). #517 briefly said
"settled by the genome"; that was the orchestrator's error, corrected on 28 Nov. A
genome lookup orients an anchored indel only when exactly one reading fits: an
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
Store. Of the panels' unsettled indels, the genome would orient 240 of UKB's 56,372,
and none of HGDP+1kGP's 2,675,816.

Why ruling 3 declines that recovery:

- A recovered key is right whenever the source's coordinates and alleles are, but those
  sources say least about their alleles.
- A recovery that returns only insertions skews a Store's indels.
- Neither flanking sequence nor an ancestral allele settles a both-fit indel. The
  flanks are the repeat, and an ancestral allele says which state is older, not which
  allele the source called the reference.

So every undeclared indel stays dropped, and `indel_reference_from_genome` is not a
reason.

### 6. SPDI and VRS at the edges (question 6)

Neither identifier is stored: both are exact translations at the edges, not the key
(owner, 28 Nov). A CPRA *is* SPDI with VCF's padding base, so **SPDI** follows from it
directly; its canonical (fully justified) form also needs the indel's right roll.
**VRS 2.0** Alleles (`ga4gh:VA.…`) need the fully justified state and the chromosome's
refget digest, a table of 25 constants per assembly. **Both are computed on demand in
ogquery (#450)**, and the right roll reads the byte genome that forms the CPRA (§7), so
neither needs a FASTA or pysam. That replaces the 27 Nov ruling's "optional extra that
reads a FASTA" (ruling 4). The roll (a `uint16` per indel row; none measured above
1,999) is not stored. An SNV's SPDI needs no sequence, since REF is in its CPRA.

### 7. One owner, in ogquery

**Ruled 28 Nov (owner): CPRA formation lives in ogquery.** ogdb-api uses only ogquery,
so the one owner goes there: `to_cpra`, which forms a CPRA from (chrom, pos, alleles)
and the reference; the trim and left shift (`trim_alleles`, `normalise_indel`); and the
reference reader. The engine's `opengwasdb.variants` calls it, and forms no CPRA of its
own. Its parts:

- **The reference: a memory-mapped uint8 byte genome.** GRCh38's 25 primary contigs,
  one byte per base, about 3.1 GB, with a contig index and the sequence digest that
  0.4.0 manifests name (§9). It is derived once from
  `/data/opengwasdb/reference/grch38/GRCh38.primary.fa.gz` (from UCSC hg38, source sha256
  `c1dd8706…527d4`, the source of the LD import's FASTA too), which stays the recorded
  source, and it carries its own checksum and provenance. That FASTA's sequence digest
  is `263979d2…789e258` (§9), computed through `FastaSequence` on 28 Nov. ogquery reads
  the file with numpy alone, so it gains no pysam. Builds, ogquery and the API read the
  same file, so all three spell a CPRA from one byte-identical reference, and workers
  share one page-cache copy. An SNV's REF is an index into it. The API deploys ogquery
  and the file; the clients call the API's alignment endpoint (#518).
- **The normal form moves there.** `opengwasdb/variants/left_align.py` (layer 0,
  built) is pure, and moves to ogquery as #517's first slice. It holds:
  - the `ReferenceSequence` protocol (`fetch(chrom, start, end) -> str`,
    `digest() -> str`), which the byte genome implements;
  - `trim_alleles(pos, ref, alt, *, keep=1)`, VCF's parsimony, which trims a
    substitution (§2);
  - `normalise_indel(chrom, pos, ref, alt, *, sequence) -> (pos, ref, alt)`, which
    raises `ReferenceAlleleMismatch` for a declared reference the sequence does not
    carry.
- **The FASTA reader stays in the engine.** `opengwasdb/variants/fasta_sequence.py`
  (built) holds `FastaSequence`, which reads an indexed FASTA through pysam, imported
  on use, and defines the digest in §9's words. The byte genome is derived and checked
  through it, and the bcftools verification reads GRCh38 through it. It needs a `.fai`
  and never writes one.
- **REF looked up once per unique site**, on the union the build already forms, not
  per source row. Indels are left-shifted once each, memoised per distinct indel. The
  measured cost is in Context, "What REF:ALT changes".
- **Orientation rides on routing.** Each routing entry carries whether the source's
  effect allele is ALT, so Pass 2 stays one pass.
- **The callers pass the reference.** `orient_to_canonical` and `canonical_alid`, as
  they become CPRA functions, take it as a required keyword, as `other_is_reference`
  was made required, so a caller that forgets it fails at type-check and at run time.
- **Panels and LD Stores are spelt once**, at panel build and LD import, through
  ogquery's `to_cpra`: completion's `canonical_panel_alid`/`indel_key`, the LD build
  (`ld/build/variant_set.py`, `ld/build/importing/lift.py`) and Variant Reference
  extraction. Completion then unions CPRAs, so it no longer imputes a variant observed
  under another spelling (§10). `sorted_spelling` retires with #462.
- **Readers.** The import lift's own FASTA reader (`_reference`, which scans a plain
  gzip FASTA for one whole chromosome) gives way to the byte genome with #462.
- **The lift stays in the engine.** The span projection (§3) has its own owner,
  `opengwasdb/variants/span_lift.py` (layer 0, built): `span_target` and
  `reverse_complement`, which `build/liftover.py`, the GWAS-VCF projection
  (`project_lifted_alleles`) and the LD import's `lift.py` all call. #517 adds
  `project_indel_span(blocks, seq, chrom, pos, ref, alt)` there, over a chain-block
  lookup that returns the block holding a position, so both ends can be required to
  share one, with `seq` the byte genome.

### 8. Format 0.4.0

**`format_version` 0.4.0, a new series.** The sign convention is why. A 0.3 reader
would read ALT-signed statistics as signed for the key's first allele, a silent sign
error on every variant whose REF sorts first and on every indel. And under ADR 0105
§2 and spec §21.1, a change a reader would misinterpret moves the series. A package
without the 0.4 series refuses a 0.4.0 Store by name ("a release series this build does
not implement"), as the 0.3 series is refused by 0.2 packages. This supersedes ruling 5
(0.3.1), which covered indels only.

- **Rebuild, never rewrite.** A respelt key can move a row, a re-signed row's every
  statistic changes, and a merge makes two rows one, which ADR 0072's D5 must judge
  per Analysis from the source rows. So a 0.3 Store reaches 0.4.0 only by a rebuild
  from its sources. `rewrite-release` and the converter keep writing 0.3.0 and 0.2.0.
  Epic #367's rebuild of the 0.3.0 Stores runs at 0.4.0.
- **Completion refuses a source older than 0.4.0.** Otherwise it would place REF:ALT
  panel variants, signed for ALT, beside A1-signed observed ones.
- **The stamp.** `format_version_for` gains the REF:ALT feature: a release whose keys
  are CPRAs and whose statistics are ALT-signed is 0.4.0. One stamped 0.4.0 without
  the `cpra_normal_form` entry (§9) disagrees with itself, which `manifest.format_stamp`
  fails.
- **New Validation Rules** (spec §20.0):
  - `manifest.cpra_normal_form`, the entry present and in its vocabulary;
  - `variant_table.indel_trimmed`, reference-free;
  - `variant_table.ref_alt` and `variant_table.indel_left_aligned`, a sampled REF
    check and the left shift, judged when `validate --reference` names a byte genome
    (or a FASTA) whose sequence digest is the release's.

  `validate` needs no reference otherwise: the manifest carries the sequence digest.
- **Admission** gains `ref_mismatch`, `allele_not_reference` (strand flips included),
  `indel_reference_mismatch` and `lift_reference_mismatch`. The rule set's version
  moves.
- The release records `provenance.reference_sequence` (path, file sha256, assembly).

### 9. The join guard, under 0.4.0

A package that knows 0.4.0 also reads the 0.3 and 0.2 series, so a process can still
join a 0.3 Store with a 0.4 one. That join is worse than the indel miss the 0.3.1 guard
was designed for: **an SNV whose REF sorts first keeps its key string, and its
statistics change sign**. A join on the string matches, and silently mis-signs. The
guard of 27 Nov is kept, and its vocabulary widens.

**The fact: a manifest entry, `cpra_normal_form`, required from 0.4.0.**

```json
"cpra_normal_form": {
  "alleles": "ref_alt",
  "signed_for": "alt",
  "indels": "left_aligned",
  "sequence": {"assembly": "GRCh38", "digest": "<sha256 of the primary contigs' sequences>"}
}
```

- **Values.** `alleles`, `signed_for` and `indels` are controlled vocabularies. 0.4.0
  writes `ref_alt`, `alt`, `left_aligned`.
- **A release without the entry** has its form derived from its stamp:
  - 0.2.2 to 0.3.0: `alleles: snv_sorted_indel_reference_first`, `signed_for: a1`,
    `indels: as_spelt`;
  - before 0.2.2: `alleles: sorted`;
  - a converted release whose `provenance.converted_from.deviations` lists
    `variant_table.indel_order` (OGS-00009, OGS-00012 to -17): `alleles: sorted` too.

  The derivation is one function of the Store Reader's, so no caller reads the stamp
  for it.
- `sequence.digest` is `ReferenceSequence.digest()`, a digest of the sequence, not of
  the FASTA file, so one sequence recompressed, re-wrapped or written as the byte genome
  gives one digest. It is
  defined, in these words in `FastaSequence.digest` too, as: The SHA-256, in
  lower-case hex, of one ASCII line per primary contig the FASTA holds, in the variant
  order (1-22, X, Y, MT): the contig's chromosome label (spec §4), a tab, its
  length in bases, a tab, the lower-case hex SHA-256 of its upper-cased sequence, and
  a newline. Line wrapping, compression, case, contig naming (`chr1` or `1`) and
  contigs off the primary assembly do not enter it. For the LD import's UCSC hg38
  (sha256 `c1dd8706…527d4`) it is `263979d2…789e258`, computed both through
  `FastaSequence` and from the gzip source
  (`docs/benchmark-output/opengwasdb_479_left_align_verification.json`), and the
  installed `/data/opengwasdb/reference/grch38/GRCh38.primary.fa.gz` gives the same. REF and left
  alignment are relative to a sequence, so two releases spelt against different
  sequences are different forms. The file's sha256 stays in
  `provenance.reference_sequence`.
- **Why a manifest field, not the stamp alone.**
  - LD Stores have their own format series, and #462 gives them the same entry, so one
    comparison serves a Store Release against an LD Store.
  - The sequence is not in the stamp.
  - Spec §21.2 requires manifest-based feature discovery.
- A 0.4.0 release without the entry, or with a value outside the vocabulary, is
  refused at open (§21.2's unknown-vocabulary rule) and fails `validate`.

**The owners, all in ogquery's Store Reader, because every reader opens through it.**

1. `ogquery.format.CpraNormalForm` and `cpra_normal_form(manifest)`: the form of a
   release or an LD Store, from the entry or the stamp. `StoreRelease.cpra_normal_form`
   and the LD Store reader expose it.
2. `ogquery.format.require_joinable(a, b)` raises `CpraNormalFormMismatch` when two
   forms differ. It names both releases, both forms, and the remedy: rebuild the older
   Store. There is no override. **Every join the package makes calls it before
   comparing a key**:
   - completion against its panel and indel-reference tables;
   - clumping (`opengwasdb.clumps.open_ld_stores`);
   - the source-fidelity check;
   - any ogquery query that takes two releases.
3. **At open**, `open_release` and the LD Store's open record each opened release's form
   in a process-wide registry. Opening a release whose form differs from one already
   open in the process issues `MixedCpraNormalForms`.
   - It is a `UserWarning` subclass, sent through `warnings.warn` and the log, naming
     both releases and both forms, once per pair of forms.
   - It warns rather than refuses because opening two releases is not a join:
     `validate` over many Stores, the catalogue generators in `opengwasdb-stores`.
   - A caller that joins makes it an error with
     `warnings.simplefilter("error", MixedCpraNormalForms)`. `ogdb`'s commands that open
     more than one release do so.
4. **Answers name their effect allele.** Every resolved row already carries
   `effect_allele` (`resolve_rows`): ALT on a 0.4.0 release, A1 on an older one. An
   `Associations` answer carries its release's form. So a tool joining two answers can
   call `require_joinable`, or align on the named effect allele, which is correct
   across forms.
5. **An indel miss is never bare.** On a 0.4.0 release, an untrimmed indel CPRA is
   refused, naming the trimmed one (reference-free). An absent indel CPRA is reported
   absent with a diagnostic naming the release's form.

**What an older package does: it refuses.** A package without the 0.4 series refuses
a 0.4.0 Store by series. The cost the 0.3.1 ruling accepted, an old reader reading the
new Store behind a generic warning and missing shifted indels in a mixed join, no
longer arises: no package reads a 0.4.0 Store without knowing its sign convention.
The same check also catches a join that is silent today: a converted Store that sorts
its indels against a reference-first one, where every deletion misses.

### 10. The completion error is cleared by the rebuild

**Ruled 27 Nov: no repair and no erratum.** Seven Stores have a completion that imputed
an indel a source had observed under another spelling: 121 groups, and 70,256
Analysis-variant pairs holding both an observed and an imputed cell (Findings). They
keep them until epic #367's rebuild. The rebuild spells panel and Store CPRAs through
one function (§7), so completion unions one spelling of each variant and imputes no
observed one. Re-running `benchmarks/measure_indel_normalisation.py` on the rebuilt
Stores must find no merge group holding an observed and a completion-added row. §9's
check does not catch this error, which is inside one release.

## Implementation: #517's done-when

Slices 2 (the normal-form owner, `left_align.py`, pure, beside the FASTA reader
`fasta_sequence.py`) and 4a (the lift's refusal of an indel, and the span placement of
a substitution through `span_lift.py`) are built on `orch/367/479`. The rest:

1. **This ADR records the rule** (done here). CONTEXT.md's A1/A2 vocabulary becomes
   REF/ALT and effect allele when #517 lands. A note marks it planned. Spec §2 (the
   `cpra_normal_form` entry), §4 (the CPRA, replacing the ALID), §9 (signed for ALT) and
   §21 (0.4.0) change with the build.
2. **Measured before the build lands** (done here). Per Store:
   - SNV ALIDs respelt and variants re-signed;
   - "neither allele is the reference" rows;
   - strand flips;
   - REF mismatches;
   - the lookup's build-time cost.

   The numbers are in Context, "What REF:ALT changes".
3. **One owner in ogquery** forms every CPRA (§7): `to_cpra`, the trim and left shift,
   and the byte-genome reader, numpy only. The first slice moves
   `opengwasdb/variants/left_align.py` there (already pure; the FASTA reader is apart,
   in `fasta_sequence.py`), and derives the byte genome from
   `/data/opengwasdb/reference/grch38/GRCh38.primary.fa.gz` with its checksum,
   provenance and sequence digest. The engine's `opengwasdb.variants` calls it for the
   per-site REF lookup on the union, and every builder, completion panel key, Variant
   Reference extraction and the LD import go through it. `span_lift.py` gains the
   indel projection, which replaces the indel refusal.
4. **Every builder writes 0.4.0**: CPRAs and ALT-signed statistics, with orientation
   carried on routing. It records `cpra_normal_form` and
   `provenance.reference_sequence`. The byte genome is required on every build and
   `complete-*`, and completion refuses older sources. Each new Admission reason (§8)
   is counted, and each new Validation Rule is in spec §20.0. Tests fail first.
5. **ogquery reads 0.4.0**, and ships before any 0.4.0 Store is written. It brings:
   - the 0.4 series in `SUPPORTED_FORMAT_VERSIONS` and `WRITTEN_FORMAT_VERSIONS`;
   - §9's `CpraNormalForm`, `require_joinable` and `MixedCpraNormalForms`;
   - effect = ALT in `resolve_rows`;
   - the indel diagnostics;
   - CPRA formation itself (item 3).

   Packages without the 0.4 series refuse 0.4.0, which they already do. opengwasdb's
   `ogquery` floor moves to that release.
6. **The package's joins call `require_joinable`**: completion,
   `clumps.open_ld_stores`, the source-fidelity check. `ogdb`'s multi-release commands
   make `MixedCpraNormalForms` an error.
7. **LD Stores (#462)** adopt the same identity and sign convention, r signed for ALT,
   in one LD Store format step, with the `cpra_normal_form` entry. The Pan-UKB import
   takes the span lift.
8. **`opengwasdb-stores` and the clients** (opengwasr, opengwaspy) follow, with their
   docs: the catalogue, the query walkthrough and the vocabulary.
9. **The rebuild** of the 0.3.0 Stores (epic #367's follow-up) runs at 0.4.0. It then
   re-runs the measurements: no respelling, and no mixed observed/completion-added
   group.

## Alternatives considered

### A. Reference-first indels, alphabetical SNVs (ruled 27 Nov; superseded 28 Nov)

The 27 Nov rulings below: an indel's ALID is left-aligned with its declared reference
first, as ADR 0079 already spelt it; an SNV keeps its alphabetical alleles; statistics
are signed for A1; the format is 0.3.1. On the reference-first Stores:

- it respells 16,369 of 23,557,748 REF-matching observed indels (0.069%);
- it re-signs none;
- it changes 2,070 joins over 55 Store/panel pairs.

It is the smallest change, which is its case. It was superseded for three reasons:

- It keeps two A1 rules, alphabetical for SNVs and reference-first for indels.
- Its SNV order follows no source: a GWAS-VCF, gnomAD or Pan-UKB row is REF:ALT and
  effect-for-ALT, so every one is re-sorted on the way in, and, where the order flips,
  re-signed.
- It needed §9's mechanism to make a mixed join with a 0.3.0 Store loud in packages
  that knew 0.3.1. Older packages read the new Store behind a generic warning.

REF:ALT ends the first two, and a new series ends the third, at the cost of the
re-signing Context measures.

### B. Alphabetical alleles with an I/D flag (owner, 27 Nov; not adopted 28 Nov)

**Not adopted (28 Nov).** #517 takes REF:ALT instead (§1), which gives this scheme's
one effect-allele rule with no fifth field. Its numbers stay as measured.

The scheme sorts an indel's alleles alphabetically, as an SNV's are, so A1 (the
effect allele) is the alphabetically first allele of every variant. A fifth field
carries the reference fact that allele order carries today: `1:1000:A:AGG:I` (the
reference is the shorter allele, `A`), `1:1000:A:AGG:D` (the longer, `AGG`).
Left-shift normalisation (§2) still runs underneath. Measured by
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
  refuses by name. It is not the 0.3.1 ruled for normalisation, and the 27 Nov guard (now §9),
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

**Why it was not adopted** (as recommended on 27 Nov, and still so against REF:ALT):

1. It puts the reference fact in a field a consumer can drop, and dropping it is
   silent: 2.11 M sites in today's Stores would merge an insertion with its
   deletion. REF:ALT, like reference-first, carries the fact in the allele order,
   which every four-field consumer keeps.
2. It needs a new ALID grammar, four fields or five, in spec §4, ogquery and every
   client. REF:ALT keeps the one grammar.
3. Its one advantage over reference-first, one A1 rule for every variant, REF:ALT has
   too (the effect allele is ALT), and REF:ALT's order is the sources' own.



## Rulings (27 Nov 2026), as revised 28 Nov 2026

1. Normal form: **VCF left shift** (trim, then left-shift against GRCh38, keeping VCF's
   padding base). *Revised 28 Nov:* it is now every variant's normal form, REF:ALT; SNVs
   no longer keep the alphabetical sort.
2. Lifts and REF: an indel whose declared reference GRCh38 does not carry is **dropped
   and counted**. Indels lift by their **span**: both ends in one chain block,
   reverse-complemented on reverse-strand blocks, re-anchored, REF-checked against
   GRCh38, then normalised. *Stands*, and extends to SNVs and substitutions (§3).
3. Undeclared indels: **keep dropping them**. *Stands* (§5; #517's "settled by the
   genome" was an error, corrected 28 Nov).
4. SPDI/VRS: **computed on demand in ogquery**, behind a FASTA-reading extra; the roll
   is not stored. *Revised 28 Nov:* computed in ogquery from the byte genome, with no
   FASTA-reading extra (§6, §7).
5. Format: **0.3.1**, with §9's mechanism. *Superseded 28 Nov:* **0.4.0** (§8). The
   join guard stays, for packages that read both series.
6. The completion error: **no repair or erratum**; the rebuild, with one owner for
   panel and Store ALIDs, clears it (§10). *Stands.*
7. The further proposals below **stay outside this decision**. *Revised 28 Nov:*
   trimming equal-length substitutions is now part of the normal form (§2).

Further rulings of 28 Nov, on the measurement of REF:ALT:

8. **Strand flips: drop, never complement.** A row whose alleles do not include the
   GRCh38 base is dropped as `allele_not_reference` (§4).
9. **Equal-length substitutions are trimmed first** (§2), then rule 1 applies.
10. **The key is named CPRA**, and **CPRA formation lives in ogquery**, reading a
    memory-mapped uint8 byte genome with numpy (owner; §7).

## Further proposals (outside this decision)

- **Trim equal-length substitutions.** *Ruled 28 Nov, now §2:* 6,416 of the
  6,444 in the published Stores become SNVs.
- **Require a FASTA for an SNV-only build too.** *Resolved by #517:* every build forms
  REF from the genome, so every build reads the byte genome.

## Consequences

- **Builds, ogquery and the API read one GRCh38 byte genome** (§7), derived from
  `/data/opengwasdb/reference/grch38/GRCh38.primary.fa.gz` (installed 28 Nov). ogquery
  owns CPRA formation and reads the genome with numpy, gaining no pysam.
- **The key is called CPRA.** The docs, CONTEXT.md, the spec and 0.4.0's names say so;
  ogquery, the clients and `opengwasdb-stores` follow in their lanes.
- **Every 0.3 Store is rebuilt to 0.4.0.** About half its SNVs are respelt, the half
  whose REF sorts second. About the other half are re-signed, with every reference-first
  indel (Context, "What REF:ALT changes"). Indels respelt by left alignment, and their
  merges, are counted in the Admission Record.
- **Rows whose alleles do not include the GRCh38 base are dropped and counted**
  (`allele_not_reference`, `ref_mismatch`), not stored under a spelling no other source
  can name. On the published Stores that is 563,046 rows, 528,763
  of them OGS-00011's. Strand flips are not complemented.
- **The effect allele is ALT everywhere**, which matches GWAS-VCF, gnomAD, plink and
  Pan-UKB LD, so most sources map as written.
- **Completion stops imputing a variant a source observed under another spelling**, once
  the seven affected Stores are rebuilt. Until then they hold the 70,256 pairs.
- **A package without the 0.4 series refuses a 0.4.0 Store.** A package with it refuses
  a join across forms in its own code, and warns by name when a process opens releases
  of two forms (§9).
- **Clients' A1/A2 vocabulary becomes REF/ALT and effect allele**, and a Store is
  queried by rsid or CPRA (#524), a user's own table aligned first (#518).
