# rsids come from dbSNP, joined on the CPRA, indexed as integers with a per-Store alias index

**Status: Accepted (28 Nov 2026).** The owner's decision on
[#524](https://github.com/opengwas/opengwasdb/issues/524) (28 Nov 2026), in format
0.4.0 ([#517](https://github.com/opengwas/opengwasdb/issues/517),
[ADR 0108](0108-indel-alids-are-normalised-against-the-release-assembly.md)). It
supersedes, for 0.4.0, [ADR 0066](0066-withhold-an-rsid-its-sources-dispute.md)'s
harvest of the sources' names, which stands for the 0.3 series (ADR 0066 carries the
banner). It resolves
[#398](https://github.com/opengwas/opengwasdb/issues/398) by construction. Stage A of
#524 (this ADR, the spec's rsid text, the derivation owner and the measurement) lands
before stage B, which wires the owner into the builders and writes the indexes.

## Context

A 0.3 Store names each variant by the first rsid a source gives it, in `(rank, site)`
order, and withholds a name its sources dispute (ADR 0066). Sources annotate with
different dbSNP builds, and dbSNP merges retire rsids, so one variant is named
differently in different Stores, and within one Store the name depends on which source
is listed first. #398's scan of OGS-00011 found at least 8,933 sites its sources name
two ways, from a sample of 812 of 3,245 sources. The 0.3 string index holds each name in
a 24-byte slot: 1.12 GB + 186 MB in OGS-00011.

0.4.0 keys every variant by its CPRA, the VCF-normalised `chrom:pos:REF:ALT` on GRCh38
(ADR 0108), and dbSNP's VCF is VCF on GRCh38. dbSNP build 157 (December 2024) is the
input: `GCF_000001405.40.gz` (29,552,227,779 bytes, md5
`6a6f313e92a39c337571174dad12cfe1`) and `refsnp-merged.json.bz2` (813,797,312 bytes,
md5 `5d9c56c9b8c3412eb0195a63f12e1ebf`), downloaded with the owner's approval into
`/data/opengwasdb/reference/dbsnp/157/`, md5-verified, with `provenance.json`.

## Decision

### 1. The rule

- **Each variant's rsid is dbSNP's, joined on its CPRA.** The join is exact, on the
  CPRA, with each dbSNP row given its CPRA by the same owner every Store's CPRA comes
  from (ogquery's `to_cpra`, with dbSNP's REF declared). A multi-allelic dbSNP record
  is split, one row per ALT, and each ALT meets the CPRA it forms.
- **A variant dbSNP does not name has no rsid.** A source's own name is never used:
  one rule, and no name that is not `rs` and dbSNP's.
- **A dispute is named by its lowest rsid** (amended 1 Dec 2026: the owner's
  [ruling on #367](https://github.com/opengwas/opengwasdb/issues/367#issuecomment-7327950201),
  carried out by [#541](https://github.com/opengwas/opengwasdb/issues/541), and the
  [decision on #541](https://github.com/opengwas/opengwasdb/issues/541#issuecomment-7329159550)
  that the table version selects the meaning of the counts). A CPRA dbSNP gives two or
  more current rsids is named by the lowest rs number; the others are **dropped**,
  are not aliases, and find nothing. The rule is per CPRA: an rsid dropped at one CPRA
  still names any other CPRA it alone names. A merged rsid still resolves through the
  alias index (§3). The derived table lists every dispute, with its rsids and the one
  chosen, and counts the CPRAs resolved and the rsids dropped (counted per CPRA).

  *Why.* As first accepted, a dispute was withheld: the table named no variant at the
  CPRA, so in dbSNP 157 103,843 CPRAs (170,523 rsids) had no name, rs9630785
  (`18:45983506:G:A`) and rs6603786 (`1:1252613:C:G`) among them. None of the 170,523
  is a *merged* rsid in dbSNP's merge list (each is a live VCF record, and the
  derivation found `dropped.merged_rsid_live: 0`), so none could be found as an alias instead;
  some are the *target* of a merge, and §3 says where those merges go. Most are a
  long-established rsid beside duplicates dbSNP build 155 minted: 67,614 of the
  103,843 have exactly one rsid below rs1,500,000,000. The lowest is that rsid.

  *Consequence: table format version 2.* A table derived under this rule declares
  `opengwasdb-dbsnp-rsids` format version **2**; one derived under the first rule
  declares 1. The directory names `cpra-rsids-v3` and `-v4` are derivation labels, not
  format versions: `-v3` declares 1, `-v4` declares 2. A build refuses any table that
  is not the integer 2, naming the version found. A Store records the version it was
  named from (`provenance.dbsnp.table.format_version`), and the version selects what
  its `variants.disputed` counts: under 1, the variants a dispute left unnamed; under
  2, the variants named by the lowest of several rsids, a subset of `named`. A
  Reference Completion, a Hybrid Increment and a splice refuse a table whose version
  differs from the one their source Store recorded (or a source that records none),
  so no release is named by two rules. Readers (ogquery from 0.11.0) accept both
  versions, each with its own invariant. The Store format stays 0.4.0: no 0.4.0 Store
  was published under version 1.
- **The dbSNP release is a recorded build input**, like the Byte Genome: every 0.4.0
  build and Reference Completion is given one derived table (`--dbsnp PATH`), refuses
  to run without it, refuses one formed against another sequence, and each 0.4.0
  manifest names it (`provenance.dbsnp`: the build, the reference, both files' md5 and
  SHA-256, the table's format and sequence digest, and the counts). A Reference
  Completion refuses a table of another dbSNP release than its source's.

### 2. The derived table

`opengwasdb.variants.dbsnp` is the one owner, and `opengwasdb derive-dbsnp-rsids`
derives the table once per dbSNP release. Its layout is the one the builders join on:

- the key sorts and joins exactly, never a hash. An SNV is one uint64,
  `chromosome_rank << 36 | pos << 4 | REF << 2 | ALT` (bases A 0, C 1, G 2, T 3); every
  other CPRA is a site uint64 (`chromosome_rank << 32 | pos`) with its `REF:ALT` bytes
  (`:` sorts before every base, so the bytes sort as (REF, ALT) does), built by one
  encoder for the derivation and the lookup. Both run in the Variant Table's order. A
  value that does not fit its field (a position of 2^32 or more, a contig off the 25
  primary labels) is refused, never masked: `1:4294967300:C:T` would otherwise pack as
  `1:4:C:T`;
- rsids are uint32 (§4);
- disputes, rows `to_cpra` does not form (by status), and rows it respells (by kind)
  are each listed in full beside the table, and counted in its `provenance.json`, with
  the records dropped on each contig that is not primary, the checksums of the dbSNP
  files and the VCF's index, the Byte Genome's sequence digest, each output file's
  SHA-256 and the commit that derived it. The lists are gzipped with no timestamp, so
  one input derives the same bytes;
- the reader (`DbsnpRsids`) refuses to open a table whose arrays are not
  one-dimensional of their dtypes, whose keys do not rise as its binary search assumes,
  or which holds rs0: a disordered table would miss rows silently.

  *Amended 2 Dec 2026 (#536).* The order scan, which reads all ~1.2 billion rows and
  cost ~18 s on every open, now runs once, at derivation, and again in
  `opengwasdb validate-reference --dbsnp DIR`. An ordinary open of a table that records
  `order_verified` does not scan: it trusts that record after comparing every file's size
  and mtime with the receipt derivation wrote, refusing on any difference. A table
  without `order_verified` (`cpra-rsids-v4`) is still scanned on every open, with a
  warning. The dtype, dimension and length checks above still run on every open.

**dbSNP is normalised, and a respelling is a finding.** Every dbSNP row goes through
`to_cpra`. The derivation counts a row it respells by why: a multi-allelic record's
shared padding trimmed after the split (`split_trimmed`, expected of a split, as
`bcftools norm -m-any` trims it too), a biallelic record trimmed (`trimmed`), or an
indel shifted left (`shifted`).

### 3. Merge chains resolve to the current rsid

dbSNP's `refsnp-merged.json` gives each merged rsid the rsid it merged into, and each
record's `dbsnp1_merges` the older rsids merged into it. A chain `a → b → c` (b itself
merged later) **resolves**: both `a` and `b` are held as aliases of `c`. Reason: an
alias must be one search (the owner's decision: one alias search, then one rsid
search), and a chain's end is well-defined whenever the chain neither branches nor
cycles; refusing chains would leave every rsid merged twice unfindable, though dbSNP
says exactly where it went. A chain of any length that ends is followed to its end.
**Refused**, counted, and left out: a record naming other than one target, or naming
rs0, an rsid recorded with two targets (a branch), a chain through any of those, and a
link on a cycle or leading into one. Cycles are found by visiting, not by a depth cap:
each link is settled once its target's is, and the links left when a pass settles
nothing are exactly those whose chains never end. The table also drops a pair whose
merged rsid dbSNP's VCF still names live (it is a name, not an alias) and one whose
current rsid names no CPRA in the table (it can find no variant).

**A merge into a dropped duplicate follows it** (#541). Where a chain's current rsid is
one §1 drops at a disputed CPRA, the alias goes where that rsid goes: to every CPRA it
still names, alone or as the winner of another dispute, and otherwise nowhere (the
pair is dropped as `dropped.current_not_named`). It is never re-pointed to the rsid
that won the dispute it lost: dbSNP recorded the merge into the duplicate, not into the
winner, and a re-pointed alias would be a merge dbSNP never made. In dbSNP 157, 266 of
the 21,472,383 resolved pairs end at an rsid dropped at some dispute:

- 192 end at an rsid dropped at every dispute it is in: 75 find the CPRA it names
  alone, and 117 find nothing;
- 74 end at one of the 614 rsids that lose one dispute but win another, and find the
  CPRA it wins: rs144345154 merges into rs111702243 and finds the CPRA rs111702243
  names.

### 4. The integer width: uint32

dbSNP 157's largest rs number is **2,552,305,714** (over 1,248,982,038 records), 59%
of uint32's 4,294,967,295.

A uint32 index entry is 4 bytes and a uint64 entry 8; the row beside it is 4 either
way. Projected from the 0.3 Variant Tables of the 20 published Stores (below; a
projection, not a 0.4.0 build's sizes), the rsid index takes **2,821 MB at uint32 and
4,232 MB at uint64** (+1,411 MB, +50%), against 9,268 MB for 0.3's string index on disk;
OGS-00011's takes 377 MB against 566 MB (and 1,301 MB at 0.3). The alias index doubles
too: 1,228 MB against 2,455 MB.

The headroom is 1.74e9 rs numbers. dbSNP's rs numbers rose from about 1.0e9 (b151,
2017) to 2.55e9 (b157, December 2024), about 0.2e9 a year (#524, the orchestrator's
measurement), which leaves **about 8.7 years** at that rate. The recent pace is slower:
the largest rs number among records whose `dbSNPBuildID` is 156 is 2,535,750,372, and
among 157's 2,552,305,714, 16.6 M apart (that field is the first build of an RS's
submissions, so its maxima are not a clean timeline, and this is indicative only).
Either way uint32 lasts past five years, so the choice is not close.

**uint32.** The saving is a third of every Store's rsid index, permanently, against a
format step in about a decade. The failure is loud, never silent: deriving the table
refuses an rs number past uint32 (`RsidTooWide`), so no build can write a truncated
name, and widening the index then is a format change (spec §21.1).

### 5. The index layouts (format 0.4.0)

- **The rsid index**, `variant_rsid_index.npy` (`<u4`, non-decreasing) and
  `variant_rsid_index_rows.npy` (`<i4`, each entry's Variant Index, rising within one
  rs number): every named row once, an unnamed row never. Inverted, it is the record of
  each row's rsid, which the Variant Table's `rsid` column and every answer restate.
  It replaces 0.3.0's 24-byte `variant_rsid_bytes.npy` / `variant_rsid_rows.npy`.
- **The alias index**, per Store, `variant_rsid_alias_merged.npy` (`<u4`, strictly
  rising) and `variant_rsid_alias_current.npy` (`<u4`): the table's merged → current
  pairs kept exactly where the current rsid is in the Store's rsid index, sorted by the
  merged one. No merged rsid is in the rsid index.
- **The chr:pos index** is unchanged (`variant_position*.npy`).
- Validation (spec §20.0a): `variant_table.rsid_integer_index` (the index is sorted and
  complete), `variant_table.rsid_alias_index` (every alias's current rsid is in the
  Store, and no merged rsid is a name), `variant_table.rsid_dbsnp` (with
  `validate --dbsnp PATH`, a sample of rows carries the table's names), and
  `manifest.dbsnp`.

### 6. An rsid query resolves an alias, and says so

An rsid (`rs` and a decimal number, no leading zero) is searched as an integer: one
binary search of the rsid index; on a miss, one of the alias index's merged rsids, then
one of the rsid index for its current rsid. A translated answer carries an `RsidAlias`
record (`identifier` asked, `rsid` answered, `release_id`): an `Associations` answer as
`aliases`, `variants()` as an `RsidAliasWarning`, the CLI on stderr, as text or, with
`--format json`, as one JSON object a line beside §19's unchanged array (spec §19).
Rows carry their current rsid, never the merged one asked. Any other non-CPRA
identifier is refused (`MalformedIdentity`). ogquery's reader lane implements this
from the spec (§4.0).

## What was measured (28–29 Nov 2026, before the build)

**The derivation** (`opengwasdb derive-dbsnp-rsids`, from a clean tree at `65fbac3c`,
which its `provenance.json` records; dbSNP 157 into
`/data/opengwasdb/reference/dbsnp/157/derived/cpra-rsids-v2`, 19.5 GB; 12 workers, at
load 80–125 on 224 cores). Its arrays are byte-identical to those of the first
derivation (`cpra-rsids`, at `35bf09f2`, 28 Nov), and its lists are identical once
decompressed (the first run's gzip headers carried timestamps; this one's carry none,
and `provenance.json` records each output's SHA-256):

- 1,172,661,216 records on the 25 primary contigs, and 76,320,822 records on 673 other
  contigs dropped (counted per contig in `provenance.json`), giving 1,391,479,602 (site, ALT) rows: 1,243,885,610 SNV rows and 147,368,103 others
  in the table.
- **Natural join: it holds.** `to_cpra` returned `ok` for 1,391,467,853 rows. No row was
  a `ref_mismatch` or `off_sequence`, and **none was shifted left**. The rows it did not
  form: 10,845 with an N or another non-ACGT base in an allele, 904 with no ALT (`.`).
  Respelt: 19,266,861 multi-allelic rows trimmed of the padding their record shares
  (`split_trimmed`, as `bcftools norm -m-any` trims them), and **246,583 biallelic
  delins trimmed of a padding base** (`trimmed`, 0.018% of rows; `1:631534:GTA:GC` is
  the CPRA `1:631535:TA:C`). Both meet the Store's CPRA because both pass through
  `to_cpra`.
- **103,843 CPRAs dbSNP gives two or more current rsids** (96,938 SNVs; 97,773 with two
  names, 6,070 with three to nine), withheld and listed in `disputes.tsv.gz`. They
  cluster in repeated and NUMT sequence (`1:629016:A:G`: rs1325922414 and
  rs2100352749).
- Merges: 21,585,672 records and 1,280,706 `dbsnp1_merges` links gave 20,577,878 pairs;
  1,150,302 of them by following a chain to its end (the longest chain needs no cap).
  Refused: 83,077 branched, 23,340 records naming other than one target (most name
  none), none naming rs0, 6,872 chains through those, no cycle. Dropped: 894,505 whose
  current rsid names no CPRA in the table, and none whose merged rsid is live. (The
  first run counted 1,157,174 chains followed: it counted the 6,872 refused ones too.)
- **15 minutes wall** (`/usr/bin/time`: 15:05; 884 s in the derivation, of which
  chr2's contig, the longest, took 543 s). Peak memory 62.7 GB summed across the
  processes, 21.8 GB in one. The first derivation took 1:02:00 and 84 GB (69 GB in the
  parent), most of it numpy 2's hash-based `np.unique` over 1.4 billion rsids, which an
  in-place sort (`sorted_unique`) replaced. Opening the table, with the reader's checks
  of its dtypes and order, takes 19 s.
- **The owner switch changes nothing** (29 Nov). Re-derived at `1a0878a7`, where SNVs are
  settled by ogquery's `to_cpra_snvs` and disputes spelt by `format_cpra`, into
  `cpra-rsids-v3`: every output file, its lists included, is byte-identical to
  `cpra-rsids-v2`'s, and every count is equal (15:24 wall, 66.2 GB peak summed, 21.8 GB
  in one process).

**The measurement** (`benchmarks/measure_dbsnp_rsids.py` from a clean tree at
`1a0878a7`, against `cpra-rsids-v3`, with every SNV settled and every CPRA spelt by
ogquery's `to_cpra_snvs` and `format_cpra`; `docs/benchmark-output/opengwasdb_524_dbsnp_rsids.json`;
every count, size and example equals the measurements' against `cpra-rsids-v2` at
`20cc11e2` and `cpra-rsids` at `a9ff9ed9`):
every published Store's rows, read through `measure_ref_alt.py`'s path, given option C's
CPRA, and joined. "No CPRA"
is #517's drops (mostly a sorted Store's indels both of whose alleles fit, and
`allele_not_reference`), which no rsid rule changes. "Changed (merged)" counts the
changed names whose 0.3 name is a merged rsid of dbSNP's, which the alias index still
finds. "Lost" is a 0.3 name for a variant dbSNP does not name or disputes. "Join s" is
the lookup, the index sort and the alias filter, in a 7-worker pool on the loaded host;
reading the table and forming the CPRAs is #517's cost.

**The index sizes are projections from the 0.3 Variant Tables, not 0.4.0 sizes** (the
JSON's `size_basis`). Each named 0.3 row is one entry, but §4.0 makes two spellings of
one CPRA one variant: 11,753 entries over the 20 Stores are a second row of a CPRA
another row already names ("entries sharing a CPRA"; in OGS-00011 the ALIDs
`1:1875912:A:T` and `1:1875912:AAGTTA:TAGTTA` are both the CPRA `1:1875912:T:A`), so a 0.4.0 build holds that many fewer. And a sorted Store's indel is
given the allele GRCh38 carries as its declared REF, as `measure_ref_alt` reads it,
where §4.0 forms no CPRA for an indel none declared: 1,380,866 such REFs over the seven
sorted Stores ("indel REFs inferred"), whose rows a 0.4.0 build of those sources forms
only from a source that declares the REF. Both are under 0.4% of the entries, so the
uint32 decision (§4) does not turn on them.

| Store | variants | dbSNP names | absent | disputed | no CPRA | kept | changed (merged) | gained | lost | rsid index MB u32 / u64 / 0.3 (projected) | entries sharing a CPRA | indel REFs inferred | alias pairs (MB, projected) | join s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OGS-00011 | 47,920,732 | 47,159,884 | 223,134 | 8,941 | 528,773 | 44,287,157 | 1,436,713 (1,134,047) | 1,436,014 | 220,616 | 377.3 / 565.9 / 1301.2 | 6,702 | 0 | 16,104,621 (128.84) | 239.97 |
| OGS-00013 | 40,200,979 | 36,564,364 | 9,185 | 5,972 | 3,621,458 | 35,504,623 | 2,435 (70) | 1,057,306 | 3,962 | 292.5 / 438.8 / 1035.0 | 3 | 394,548 | 6,621,894 (52.98) | 112.87 |
| OGS-00033 | 35,073,658 | 35,014,747 | 27,493 | 6,926 | 24,492 | 30,841,257 | 625,915 (517,785) | 3,547,575 | 15,543 | 280.1 / 420.2 / 882.2 | 2,131 | 0 | 15,856,260 (126.85) | 206.48 |
| OGS-00014 | 30,380,465 | 27,346,852 | 7,658 | 4,033 | 3,021,922 | 26,568,624 | 2,170 (46) | 776,058 | 2,872 | 218.8 / 328.2 / 780.1 | 3 | 341,210 | 6,465,564 (51.72) | 94.8 |
| OGS-00016 | 27,929,380 | 26,628,513 | 145 | 2,784 | 1,297,938 | 26,626,329 | 2,184 (46) | 0 | 2,929 | 213.0 / 319.5 / 782.0 | 0 | 94,286 | 6,185,413 (49.48) | 79.08 |
| OGS-00004 | 23,726,262 | 23,706,944 | 14,644 | 4,666 | 8 | 19,875,775 | 126,817 (101,527) | 3,704,352 | 5,885 | 189.7 / 284.5 / 560.2 | 572 | 0 | 14,087,617 (112.7) | 158.13 |
| OGS-00017 | 21,549,493 | 19,688,327 | 97,912 | 2,771 | 1,760,483 | 19,392,042 | 3 (3) | 296,282 | 3,901 | 157.5 / 236.3 / 572.1 | 0 | 168,485 | 5,961,972 (47.7) | 61.14 |
| OGS-00003 | 21,327,043 | 21,222,230 | 101,882 | 2,931 | 0 | 20,428,766 | 490 (490) | 792,974 | 4,181 | 169.8 / 254.7 / 572.1 | 0 | 0 | 9,213,660 (73.71) | 82.37 |
| OGS-00012 | 20,548,967 | 19,340,765 | 1,171 | 2,173 | 1,204,858 | 19,172,614 | 1,502 (40) | 166,649 | 2,100 | 154.7 / 232.1 / 563.9 | 0 | 89,494 | 6,010,420 (48.08) | 58.95 |
| OGS-00032 | 18,286,586 | 18,257,038 | 16,044 | 3,943 | 9,561 | 15,654,512 | 390,970 (294,794) | 2,211,556 | 6,950 | 146.1 / 219.1 / 449.7 | 2,341 | 0 | 13,734,855 (109.88) | 131.59 |
| OGS-00005 | 18,483,436 | 18,464,241 | 15,370 | 3,821 | 4 | 14,091,038 | 66,413 (52,743) | 4,306,790 | 5,422 | 147.7 / 221.6 / 396.6 | 0 | 0 | 13,691,062 (109.53) | 137.83 |
| OGS-00006 | 12,058,872 | 12,055,566 | 1,673 | 1,633 | 0 | 11,486,720 | 1,973 (1,253) | 566,873 | 3,147 | 96.4 / 144.7 / 321.8 | 0 | 0 | 5,783,891 (46.27) | 41.86 |
| OGS-00015 | 11,650,615 | 9,663,526 | 6,901 | 2,139 | 1,978,049 | 8,770,510 | 729 (6) | 892,287 | 803 | 77.3 / 116.0 / 261.4 | 1 | 254,590 | 5,606,650 (44.85) | 39.55 |
| OGS-00024 | 12,703,501 | 12,690,096 | 10,916 | 2,489 | 0 | 6,752,937 | 668 (405) | 5,936,491 | 1,750 | 101.5 / 152.3 / 189.2 | 0 | 0 | 11,158,849 (89.27) | 84.13 |
| OGS-00027 | 8,925,496 | 8,923,420 | 1,010 | 1,030 | 36 | 8,780,287 | 140,856 (139,526) | 2,277 | 2,038 | 71.4 / 107.1 / 249.9 | 0 | 0 | 5,173,158 (41.39) | 28.18 |
| OGS-00009 | 11,191,070 | 10,577,115 | 1,286 | 1,156 | 611,513 | 9,840,209 | 1,971 (1,365) | 734,935 | 2,109 | 84.6 / 126.9 / 275.7 | 0 | 38,253 | 5,594,573 (44.76) | 34.24 |
| OGS-00026 | 2,746,673 | 2,743,393 | 2,882 | 398 | 0 | 1,282,600 | 146 (132) | 1,460,647 | 419 | 21.9 / 32.9 / 35.9 | 0 | 0 | 3,202,037 (25.62) | 22.38 |
| OGS-00025 | 2,293,885 | 2,290,718 | 2,484 | 683 | 0 | 1,129,065 | 134 (120) | 1,161,519 | 243 | 18.3 / 27.5 / 31.6 | 0 | 0 | 2,694,985 (21.56) | 19.84 |
| OGS-00007 | 159,816 | 159,811 | 0 | 0 | 5 | 159,774 | 37 (36) | 0 | 0 | 1.3 / 1.9 / 4.5 | 0 | 0 | 150,054 (1.2) | 2.35 |
| OGS-00001 | 118,103 | 118,023 | 78 | 1 | 1 | 71,336 | 14,983 (14,975) | 31,704 | 0 | 0.9 / 1.4 / 2.4 | 0 | 0 | 143,777 (1.15) | 2.94 |
| **all 20** | 367,275,032 | 352,615,573 | 541,868 | 58,490 | 14,059,101 | 320,716,175 | 2,817,109 (2,259,409) | 29,082,289 | 284,870 | 2821 / 4232 / 9268 | 11,753 | 1,380,866 | 153,441,312 (1228) | 1639 |

- **dbSNP names 96.0% of all variants** (352.6 M of 367.3 M); 541,868 are absent and
  58,490 disputed.
- **Names change for 2,817,109 variants (0.8%)**, 2,259,409 of them because the Store
  spells a merged rsid: under 0.4.0 that rsid still finds the variant, through the alias
  index, and says so. 29.1 M variants with no name at 0.3 gain one; 284,870 lose
  theirs.
- **#398's cases, on OGS-00011 only**: #398's scan (every 4th source) covered that Store
  alone, so the other 19 record `"measured": false` and why. Of case 1's 6,503 ALIDs
  dbSNP names 5,628 by one of the sources' names, 520 by another, 82 by none, and
  disputes 14; 259 form no CPRA. Of case 2's 5,505: 5,103, 43, 88 and 14; 257 form none.
  Every one gets one name or none, by one rule.
- **The join costs 2–4 minutes on the largest Stores** (OGS-00011: 184 s lookup, 47 s
  alias filter, 9 s index sort), in pure-Python CPRA parsing that stage B replaces with
  keys it already holds; the whole table is memory-mapped, never loaded.

## Alternatives considered

- **Keep harvesting the sources' names (ADR 0066).** Rejected by the owner: a name that
  depends on source order and dbSNP build is not one name per variant, and #398's two
  cases persist.
- **Fall back to a source's name where dbSNP has none.** Rejected: two rules, and a
  Store could carry a name dbSNP retired or never issued, with nothing to say which
  rule named it.
- **A hash of the CPRA as the table's key.** Rejected: a collision would give one
  variant another's name silently; the exact key costs a variable-length tail for the
  ~9% of rows that are not SNVs.
- **Refuse merge chains.** Rejected (§3).
- **uint64.** Weighed in §4.

## Consequences

- One name per variant, the same in every 0.4.0 Store built from one dbSNP release.
  #398's case 1 (one key named two ways) and case 2 (two allele orders named two ways)
  cannot arise: there is one key, and one source of names.
- A variant a source named and dbSNP does not loses its name; a variant no source named
  and dbSNP does gains one (measured above).
- A new dbSNP release renames nothing in a published Store: names change only when a
  Store is rebuilt against the new table, and its manifest says which release it was.
- Every 0.4.0 build and Reference Completion reads the derived table (19.5 GB for
  dbSNP 157 on disk, memory-mapped); `--dbsnp PATH` joins `--byte-genome PATH` as a
  required input.
- The Variant Reference's version 2 carries no `rsid` column, and the
  `--on-rsid-conflict` option has nothing to decide for a 0.4.0 build (stage B removes
  or refuses it there).
- Stage B (#524) wires `opengwasdb.variants.dbsnp` into the builders and `validate`,
  writes the four files and `provenance.dbsnp`, and the ogquery reader lane reads them.
