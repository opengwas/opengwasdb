# Format 0.3.0: a variable-length ALID sidecar, and the rewrite that derives it

## Status

Accepted. Issue [#467](https://github.com/opengwas/opengwasdb/issues/467), the tracer of epic
[#450](https://github.com/opengwas/opengwasdb/issues/450)'s format tickets (#467-#472). #467-#472
ship in one package release, so format 0.3.0 is one format version with one backfill (the
owner's plan of record, 23 Nov 2026).

What this ADR changes in other documents:

- Spec [§1](../spec/store-format.md#1-store-release-envelope), §1.1, §4: the envelope names the
  sidecar's four files from 0.3.0 and the fixed-width pair before it; §4 states the layout.
- Spec §20.0: a new rule, `variant_table.alid_sidecar`.
- From #468 (§6): spec §1, §1.1 and §4 name the position sidecar's three files and how a range is
  answered; §20.0 adds `variant_table.position_sidecar`; §21.3 and §21.4 add it to 0.3.0 and to
  the rewrite.
- Spec §21.1-§21.4: 0.3.0 in each table, and `ogdb rewrite-release` among the migrations.
- From #469 (§7): spec §1, §1.1 and §4 drop `variant_offsets.npy` from 0.3.0 and say how a row's
  rsID and the variant count are read without the Variant Table, and give the `.tbi` rebuild
  command; §20.0 adds `variant_table.rsid_rows` and restates `rows` and `representatives`;
  §21.3 and §21.4 add the change to 0.3.0 and to the rewrite.
- From #470 (§8): spec §1, §1.1 and §4 name the `source_alid` sidecar's three files and say
  what a row's `source_alid` is; §20.0 adds `variant_table.source_alid_sidecar` and restates
  `variant_table.source_alid`; §21.3 and §21.4 add it to 0.3.0 and to the rewrite.
- From #471 (the dated section below): spec §1, §1.1, §10a, §18, §20 and §20.0 for what
  0.3.0 drops, and banners on [ADR 0001](0001-hybrid-sqlite-zarr-store-envelope.md) and
  [ADR 0057](0057-store-format-0-2-0-zarr-v3-with-sharding.md) §5.
- From #472 (the dated section below): spec §1, §1.1, §16, §20.0 and §21.4 for the Hybrid
  Dense Component that shares the variant sidecars, and `CONTEXT.md`'s **Dense Component**.
- From #492 (the dated section "25 Nov 2026 (#492)" below): spec §20.0 and §21.4 for
  `--convert-legacy`, `provenance.converted_from` and the rules a converted release reports
  as warnings. It amends §3's "Only 0.2.3 is a source" and "Hosted releases are not
  rewritten", and the Consequences' "Nothing hosted is rewritten".
- From #504 (the dated section "26 Nov 2026 (#504)" below): spec §20.0 and §21.4 for the
  fourth recorded deviation, `variant_table.lifted_contig`, and `lifted_contig_unjudged`. It
  amends #492's "only for the three rules a conversion records".
- [ADR 0038](0038-store-format-versioning-and-migration-policy.md) and
  [ADR 0041](0041-reset-format-version-and-drop-pre-release-formats.md) stand: this applies them.

**Who decided.** The layout's bounds (plain `.npy`, row to ALID in O(1), a vectorised binary
search, every ALID indexed), the version, the rewrite's shape and its proof are the #450
orchestration's rulings for #467, under the owner's plan of record. The details below are this
ADR's.

## Context

Every 0.2 release indexes its ALIDs in two sorted arrays: `variant_alid_bytes.npy`, each ALID in a
fixed `|S32` slot, and `variant_alid_rows.npy`, each slot's row. A fixed width is what lets
`np.searchsorted` run over a memory map. Two costs follow:

1. **An ALID over 32 bytes is not in the index** (#127: casting it in truncated two indels onto one
   key). The Variant Axis finds it by a tabix scan of the BGZF Variant Table, which only pysam reads
   and which the Store Reader is to stop opening (#476). OGS-00010 holds 115,043 such ALIDs; the
   real releases measured here hold 238 (OGS-00007), 287 (OGS-00025) and 2,026 (OGS-00024).
2. **Naming a row inverts the index.** The pair maps ALID to row. Row to ALID, which every resolved
   result needs, builds the inverse permutation on first use, an allocation the size of the axis
   (#465).

## Decision

### 1. The sidecar

Four plain `.npy` files beside the Variant Table, each memory-mappable and read with numpy alone
(`opengwasdb.store_reader.alid_sidecar`, which imports nothing else):

| file | dtype | length | holds |
|---|---|---|---|
| `variant_alid_utf8.npy` | `uint8` | total bytes | every row's ALID, UTF-8, in row order |
| `variant_alid_offsets.npy` | `<u8` | rows + 1 | row `i` is `utf8[offsets[i]:offsets[i+1]]` |
| `variant_alid_keys.npy` | `\|S24` | rows | each ALID's first 24 bytes, in full-byte order |
| `variant_alid_order.npy` | `<i4` | rows | the row of each key |

- **Row to ALID** is two reads of `offsets` and a slice of `utf8`: nothing is inverted.
- **ALID to row** is a `searchsorted` of the keys, vectorised over a batch. A query shorter than 24
  bytes is its own key, and the one stored ALID with that key is its match. A longer one is
  compared on its full bytes against the stored ALIDs sharing its key, which run in full-byte order
  and are bisected.
- **Every ALID is indexed**, however long, and the writer refuses an empty ALID or one that names
  two rows.

The key is a search aid, never an identity. 24 bytes because ALID length is mean 14.7-14.9 and p99
18-21 across the pilots and the three releases measured; 0.13-0.5% of their ALIDs reach 24 bytes,
so nearly every search ends at the key.

The codec's `write_alid_sidecar` is the sidecar's one writer. A build or a completion reaches it
through `write_variant_axis`, the axis's one writer, which every build and completion path already
calls; the rewrite (§3) calls it directly, as it rewrites the ALID index and nothing else of the
axis. The Hybrid's nested Dense Component writes its own sidecar through `write_variant_axis`; #472
makes it share the root's.

### 2. Format 0.3.0, a new series

A 0.2 reader looks up an ALID in `variant_alid_bytes.npy`. A 0.3.0 release has none, so that reader
would scan or miss every lookup while treating the release as fully understood. Under ADR 0041
this is an incompatible change, so the series moves. A package without 0.3 refuses a 0.3.0 release
by name, and this package reads 0.1, 0.2 and 0.3 (`SUPPORTED_FORMAT_VERSIONS`).

0.3.0 is 0.2.3 with the sidecar: reference-first indels (ADR 0079) and the SE count (ADR 0068)
stay. `format_version_for` stamps 0.3.0 on a release that carries the sidecar. It refuses to stamp a
sidecar beside sorted indels or without the count, because no version describes that release.
Builds and completion stamp 0.3.0. A completion of a 0.2.2 or 0.2.3 source does too: it rewrites
the axis through `write_variant_axis`. The 0.1.0-to-0.2.0 converter still writes 0.2.0 and copies
its source's fixed-width pair.

The fixed-width pair is not written from 0.3.0. A 0.3.0 release carrying it fails its closed
envelope, and a 0.2 release carrying the sidecar fails too (`envelope_at`). A reader takes
whichever index the release holds.

### 3. The rewrite: `ogdb rewrite-release SOURCE DESTINATION`

ADR 0038 makes a transformation produce a new, immutable release. `opengwasdb.store.rewrite` derives
a 0.3.0 Staged Release from a 0.2.3 one:

1. It refuses before writing anything: a destination that exists, is the source or lies inside it,
   and every source but 0.2.3. That includes one already 0.3.0, and a Hybrid whose two manifests
   are not both 0.2.3.
2. It copies the source (`cp -a --reflink=auto`), so an unchanged array costs no space where the
   filesystem can share blocks.
3. It runs `STEPS` on the copy, in order. Each step is one named change. #467's step,
   `alid_sidecar`, writes each component's sidecar from its Variant Table. It does not use the
   fixed-width pair, which lacks the long ALIDs, and it refuses a table whose rows are out of order
   or disagree with `variant_offsets.npy`. Then it deletes the pair. #468-#472 each append a step.
4. It stamps every manifest 0.3.0 with one fresh `release_id` and `created_at`, keeps `store_id`,
   and records a `format_rewrite` provenance block: the source `release_id`, the from and to
   versions, the steps, the tool, the time and the commit. From #468 it also records the range
   probes the release could not pose (`range_questions_not_posed`, §6). ADR 0038 §5 settles the identity: a new
   `release_id`, with the source named in provenance. The 0.2.0 converter set the precedent for
   `store_id` and for one `release_id` across both Hybrid manifests.
5. **The proof.** It asks the source and the staged copy the same deterministic questions
   (`opengwasdb.store.query_digests`) and refuses on any difference in any array of any answer:
   - each Analysis (at most 8, spread);
   - a PheWAS by ALID and by rsID of 7 variants spread over the axis, and of two identifiers no
     release holds;
   - a range PheWAS and a lookup;
   - the top hits at five thresholds, overall and per Analysis;
   - all of these both Observed-Only and with imputed cells;
   - the `variants_table()` and `analyses_table()`, column by column;
   - the resolved rows of the lookup, the range and the widest top hits;
   - the **ALID probes**: a PheWAS of each of the release's 3 longest ALIDs and of the first ALID at
     each of 23, 24, 25, 32 and 33 bytes, where an index changes how it searches, and one lookup of
     them all. Spread variants are short (the longest asked on OGS-00007 is 15 bytes), so without
     the probes no question reaches the sidecar's full-byte compare.

   The step also searches for every ALID it wrote and refuses unless each names its own row, so
   a search fault the questions miss still stops the rewrite.

   That code moved from `tests/store_reader_digests.py` into production. The golden-digest test
   calls it, so the proof and the test have one owner.
6. It validates the copy and publishes it by rename only if it is clean. Any failure discards the
   staging directory, and the source is never written.

Staging, the destination refusals and the validation gate are the converter's helpers
(`opengwasdb.store.convert`).

**Only 0.2.3 is a source.** 0.3.0 keeps 0.2.3's features. A 0.2.0, 0.2.1 or 0.2.2 release lacks
reference-first indels, the SE count, or both. No mechanical step can supply them: the reference
allele of a sorted indel is not in the release, and a 0.2.2 release may hold SEs above 65,504 that
0.2.3 leaves out. Such a release is rebuilt. This matters for the backfill
(opengwasdb-stores#498): no hosted release is 0.2.3 today (see Consequences).

**What the rewrite is for (the owner, 23 Nov 2026, in the #450 run; opengwas/opengwasdb-stores#498).**
Hosted releases are not rewritten. Once every 0.3.0 format change (#467-#472) is in, every Store is
rebuilt from source at 0.3.0. The rewrite stays a 0.2.3-only tool: the digest-equality proof that
each format step changes no answer, run on the fixture releases and on small real ones, and the
frame #468-#472 extend.

**The proof is sized for fixtures and small releases.** Its questions are bounded in Analyses and
variants, not in rows, and on a large Dense release some cannot run. Measured on OGS-00016 (Dense,
27.9 M variants, 1,691 Analyses):
- each `analysis` call takes 57 s and 1 GB, and the set asks 16 per side;
- `range_phewas` covers chromosome 1 from 48,327 to 50,802,392: 499,400 variants by 1,691
  Analyses, 844 M cells, each resolved to a row. That is infeasible;
- `variants_table()` would need about 17 GB, extrapolated from OGS-00025.

No bounded variant of the proof is built: under the owner's decision no large release is
rewritten.

*Note, 25 Nov 2026 (#492):* superseded. The owner's decision that day converts the large
priority Stores, so the proof is bounded: its range PheWAS spans at most 10,000 variants and
2,500,000 cells (`RANGE_ROWS_ASKED`, `RANGE_CELLS_ASKED`), for every source, 0.2.3 included.
Where the bound narrows it, `release_answers` names the narrowed range
(`narrowed_range_question`), the log says so, and `format_rewrite.range_question_narrowed`
records it beside `range_questions_not_posed`; it is None where the whole span was asked, as
on every fixture release. The other questions are bounded in Analyses and variants already;
`variants_table()` is read whole (26 GB peak on OGS-00015's 11.65 M rows). See the dated
section "25 Nov 2026 (#492)".

### 4. Validation

`variant_table.alid_sidecar` (spec §20.0) judges a 0.3.0 release from the one streamed read of its
Variant Table. It checks five things:

- each row's sidecar ALID is the table's;
- the offsets start at 0, rise with every row and end at the byte array's end;
- the order names every row once, so every ALID is indexed;
- each key is the first 24 bytes of its row's ALID;
- the keys run in the strict order of the full ALID bytes, so no ALID names two rows.

A missing sidecar file fails `envelope.required`.

### 5. One ALID index, two implementations

`opengwasdb.store_reader.alid_index` is the one place that knows there are two ALID indexes. Both
answer one interface:
- `search`: each ALID's row, `ABSENT`, or `UNINDEXED` for an ALID the 0.2 slot cannot hold;
- `alids`: each row's ALID, None where the index has none;
- `unindexed_rows`;
- `problems`: what the validator's two rules report.

**One key chooses it: the release's `format_version`** (`alid_index_kind`). The Variant Axis takes
the version from the manifest and opens that kind only (`open_alid_index`). The envelope, its
required entries and both validator rules (each with a version `when=`) ask the same function. The
files present choose nothing:
- a stray sidecar beside a 0.2.3 release's pair is never read, and `envelope.closed` reports it;
- a release whose version carries an index whose files are missing is refused by name. Every
  readable version carries one, so no release is read by scanning the table for every ALID. A
  0.1.0 release without the pair, such as the retired OGS-00010, is refused, as `validate` already
  failed it.

The Variant Axis and `check-observed-view` read the table only for an `UNINDEXED` ALID, which the
0.2 pair alone answers.

**Order.** The axis answers ALIDs in the order asked, then rsIDs, on either index; a 0.2 release
once put the scanned long ALIDs last. A Dense `lookup` keeps that order. A Ragged or Hybrid `lookup`
returns its associations in row order whatever it was asked, on both formats, and #467 does not
change that.

**What #476 deletes**, when the 0.2 series stops being read:
- `FixedWidthAlidIndex` and its entry in `ALID_INDEX_KINDS`;
- the 0.2 branch of `alid_index_kind`;
- `UNINDEXED`, with the axis's and `check-observed-view`'s table reads for it;
- the `variant_table.alid_index` rule and its `when=`, which then leave `variant_table.alid_sidecar`
  without a `when=`.

### 6. The position sidecar (#468, 23 Nov 2026)

**Context.** A 0.2 release answers `range_phewas` by a tabix fetch of its BGZF Variant Table. That
loads pysam, which the Store Reader is to stop importing (#464, #476), and it is the last query
shape that reads the table to find its rows (#465). Rows are already in genomic order: a Variant
Index is sorted by `alid_sort_key`, and tabix refuses a table out of order. So a sorted array of
positions answers a range by binary search.

**Decision.** Three plain `.npy` files beside the Variant Table
(`opengwasdb.store_reader.position_sidecar`, numpy and the standard library only):

| file | dtype | length | holds |
|---|---|---|---|
| `variant_position.npy` | `<u4` | rows | each row's position, in row order |
| `variant_position_chromosomes.npy` | `\|S<n>` | chromosomes | each chromosome once, as the table spells it, in row order |
| `variant_position_chromosome_offsets.npy` | `<u8` | chromosomes + 1 | chromosome `k`'s rows are `offsets[k]:offsets[k+1]` |

- **A range is two `searchsorted` calls** in its chromosome's slice: the first position at or after
  `start`, and the first after `end`. The rows between are the answer, ascending. The chromosome
  is normalised first, by the existing owner (`normalise_chromosome`, which the Variant Axis
  already applied before a tabix fetch).
- **The dtypes.** A position fits `uint32`: the longest human chromosome is 248,956,422 bases,
  and `<u4` holds 4,294,967,295. That is 4 bytes a row, against the 8 of `<i8`. The row offsets
  are `<u8`, as the ALID sidecar's are; there are a few dozen of them. The labels are stored, not
  implied by a fixed list, because a release may hold a contig outside `1`-`22`, `X`, `Y` and `MT`,
  which `chromosome_sort_key` sorts after them by its text.
- **The order is the canonical chromosome order**, the order the rows are in. The writer takes the
  order as an argument (`chromosome_key`), so the codec does not restate it, and refuses rows not
  in it: a chromosome whose rows are not contiguous, a position that falls within a chromosome, a
  position outside `1..2**32-1`, an empty label, or chromosomes out of `chromosome_sort_key`'s
  order.
- **One writer.** `write_position_sidecar` is it. `write_variant_axis` calls it, so every build and
  completion writes the sidecar, the Hybrid's nested Dense Component included; #472 removes that
  copy. The rewrite calls it directly, as its own step.
- **0.2.x is unchanged.** A 0.2 release answers a range by tabix, through the legacy seam, as it
  did. Like the ALID index, the version chooses (`carries_position_sidecar`): a 0.3.0 release
  missing the sidecar is refused (`MissingPositionSidecar`), not read by tabix. A stray sidecar
  beside a 0.2 release is not read, and `envelope.closed` reports it.
- **Edge cases match tabix.** `TabixVariantTable.fetch` returns no rows when tabix refuses, so a
  0.2 release answers an `end` before `start`, and a chromosome it lacks, with no rows. The
  sidecar answers both the same way. A `start` of 0 or less starts at the first position, as
  tabix's `max(0, start - 1)` does.
- **`VariantAxis.range`**, which returns records rather than rows, finds its rows in the sidecar and
  reads them with `by_indices`. `VariantAxis.tabix_range` keeps the tabix read, and the validator
  uses it, because the `.tbi` still ships as a convenience (spec §1.1).

**The rewrite step**, `position_sidecar`, writes each component's sidecar from its Variant Table,
streamed in row order and checked against `variant_offsets.npy`. It does not open the release's
search indexes, because an earlier step rewrites them. Before it ends, it reads the sidecar back
and refuses unless every row is at the table's chromosome and position.

**The proof's range probes.** `query_digests.range_questions` picks the ranges from the release's
own rows, so they are deterministic. Each is asked both Observed-Only and with imputed cells:
- `first`, `to_first`: the first variant's position, and from 1 to it;
- `last`, `from_last`: the last variant's position, and from it to 500,000,000. That bound is past
  every human position and inside the 2^29 a tabix index addresses;
- `boundary/before`, `boundary/after`: from the last variant before the first chromosome boundary
  to that chromosome's end, and from the next chromosome's start to its first variant;
- `empty/between`: between the first two variants of one chromosome with a position free between
  them;
- `empty/chromosome`: the first of `1`-`22`, `X`, `Y`, `MT` the release lacks;
- `shared`, `shared/from_before`, `shared/to_after`: the first position several variants share,
  alone, from the position before it, and to the position after it.

A release that cannot pose one leaves that question out. A release with one chromosome, for
example, has no boundary. The rewrite does not leave a question out silently. Its log line names
each question it could not pose, and `provenance.format_rewrite.range_questions_not_posed`
records them. The probes are their own section, `range_probes`, so the golden pins keep their
shapes.

The six `store_reader_digests` fixtures that the rewrite tests use leave out five or six questions:
- All six leave out `boundary/before`, `boundary/after`, `shared`, `shared/from_before` and
  `shared/to_after`. Each holds one chromosome and no shared position.
- `dense_observed` also leaves out `empty/between`. No position is free between two of its
  variants.

`tests/one_source_releases.LAYOUTS` builds a Dense, Ragged and Hybrid release over three
chromosomes that poses all eleven questions. The `range_releases` session fixture builds them once.
`test_rewrite_release.test_the_proof_asks_every_range_question` sends the 0.2.3
form of the Dense one through `rewrite_release`. It asserts that the source and the staged release are
both asked all eleven questions and answer them identically. That test covers every question the
digest fixtures leave out.

**A known cost: the rewrite streams each table twice.** The ALID step and the position step each
read the Variant Table on their own, and each holds a Python list per row. That doubles the
rewrite's main cost, which matters at ukb-b's scale. One pass could feed both steps. It is not
worth the change now: the rewrite is a proof, run on fixtures and small releases, and every hosted
Store is rebuilt at 0.3.0 instead (the owner's ruling, recorded in §3).

**Validation.** `variant_table.position_sidecar` (spec §20.0) judges a 0.3.0 release from the one
streamed read of its table. It checks that:
- each row's chromosome and position are the table's;
- each array has its dtype;
- the offsets start at 0, rise with every chromosome and end at the row count;
- each chromosome is named once, in the canonical order;
- no position is 0, and none falls within a chromosome.

`envelope.required` names each missing file. `variant_table.representatives` still checks the tabix
index on 0.3.0.

The reader refuses some sidecars at open (`MalformedPositionSidecar`): offsets that do not number
the chromosomes plus one, a chromosome named twice, and a label that is not UTF-8. Read as they
stand, these would answer one chromosome's ranges from another's rows, or from none. The check
reads only the chromosomes, a few dozen. The Variant Axis opens the sidecar on first use, so in the
validator such a sidecar fails `variant_table.position_sidecar` alone. The comparison of each row
against the table is `PositionSidecar.misplaced`, shared by the rule and the rewrite's read-back.

**Alternatives considered.**
- *A fixed chromosome list, offsets only.* It needs no label file, but it cannot hold a contig, and
  the canonical order would then be stated in the format as well as in `chromosome_sort_key`.
- *One `(chromosome rank, position)` key per row*, searched once. It costs 4 bytes more a row,
  and needs the rank in the codec.
- *`int64` positions.* 8 bytes a row for nothing: no position needs more than 32 bits.
- *Keep tabix on 0.3.0.* pysam would stay on the query path, and #476 could not remove it.

### 7. The Variant Table leaves the read path (#469, 24 Nov 2026)

**Context.** After §1-§6 a 0.3.0 query still read `variants.tsv.gz` for two things: the rsID of a
resolved row (`resolve(include_variant_info=True)`), and `variants_table()`. Both went through
pysam: a BGZF seek per row, located by `variant_offsets.npy`, or a whole-table scan. The variant
count was the length of `variant_offsets.npy`. ADR 0102 classes the table a convenience from 0.3.0
and drops the offsets.

**Decision.**

- **A row's identity comes from the sidecars.** Its ALID is the ALID sidecar's. Its chromosome,
  position and alleles are its ALID's, parsed by the existing owner (`identity_by_indices`). Its
  rsID is the rsID index's, inverted (`opengwasdb.store_reader.rsid_index`). The variant count is
  the ALID sidecar's rows. `VariantAxis.variants_table()` and `rsids_by_indices` answer from these
  on 0.3.0, and from the table on 0.2.x, unchanged.
- **How 0.2.x spells a row's rsID, kept.** The table gives a row one rsID cell. A blank cell (`.`)
  is `None` in `variants_table()` and `.` in a resolved row. A cell naming several (a GWAS-VCF
  `ID` such as `rs1;rs2`) is that cell, whole. The rsID index holds each row's cell whole, so its
  inversion gives the same. An rsID naming several rows (a multi-allelic site) names each.
- **The inversion is paid for once it would cost less than the scans.** Until it is inverted, a
  call asking for up to 32 rows scans `variant_rsid_rows.npy` in chunks, which allocates nothing
  the size of the axis. The index counts what its scans have cost and inverts, once, into one
  `int32` per row, kept for later calls, when the next scan would take the total past one
  inversion. A call asking more than 32 rows inverts at once. Measured on OGS-00004 (23,726,262 rows,
  20,008,480 named, page cache warm): the scan takes 0.04 s for 1 row, 0.07 s for 7 and 0.25 s
  for 32; the inversion takes 1.0 s and keeps 95 MB (184 MB at its peak), then any number of rows
  is a gather. Inverting the whole index to name one row would repeat #465's mistake.
- **What the table's rsID is, the index must say.** The reader names a row's rsID from the index
  alone. A new rule, `variant_table.rsid_rows`, checks that the inverted index names every row by
  the table's rsID, and a blank row by none. The 0.2 series left an rsID wider than the index's
  24-byte slot out of the index and kept it in the table. On 0.3.0 that rsID would vanish from
  every answer, so `write_variant_axis` refuses one (`UnindexableRsidError`). None of the six
  releases measured holds one. OGS-00003, OGS-00004, OGS-00007 and OGS-00025 hold 41,789,333 named
  rows of 46,400,721, every one `rs` and digits (`scratch/469/rsid_census.txt`); OGS-00009 and
  OGS-00016 (39.1 M rows) hold none over 12 bytes (`scratch/469-review/census.txt`). The owner
  chose the refusal (24 Nov, #469 review). The caveat: the 0.3.0 rebuild reads sources, not these
  tables, and the GWAS-VCF reader keeps an `ID` cell whole (`readers/gwas_vcf.py`), so a source
  whose cell names several rsIDs past 24 bytes (three of nine digits already are) is refused at
  build.
- **A 0.3.0 release without the rsID index is refused** (`MissingRsidIndex`). Read as it stands,
  it would name no row's rsID. A 0.2 release built before #109 still opens without one.
- **`variant_offsets.npy` is not written from 0.3.0.** A 0.3.0 release carrying it fails its
  closed envelope; a 0.2 Dense release missing it fails `envelope.required`, as before. The Dense
  builder's `provenance.dense.variant_axis.row_offsets` no longer names it, and the `index.sqlite`
  `dense` blob that also named it is gone from 0.3.0 (#471, the section below).
- **The record methods still read the table** (superseded by §8, #470, which moves them to
  the sidecars). `by_index`, `by_indices`, `all`, `records` and
  `range` return every column, `source_alid` included, and only the table holds `source_alid` until
  #470. The builders, completion and the validator call them; no query does. On 0.3.0 `by_index`
  fetches the row by tabix where the position sidecar places it, one fetch a row, so `by_indices`
  and `range` cost one fetch a row there too. Each says so in its docstring.
- **The CLI loads no pysam for a query.** `opengwasdb query-*` imports only what a query needs:
  Reference Completion, whose LD panel reader loads pysam, is imported inside the `complete-*`
  commands, and the variant-axis writer imports pysam when it writes.
- **The validator.** `variant_table.rows` counts against the ALID sidecar on 0.3.0.
  `variant_table.representatives` checks only the tabix index there: the position sidecar places
  the rows, and `variant_table.position_sidecar` judges that row by row. `hybrid.coverage`
  compares ALIDs from the sidecars on 0.3.0.
- **The `.tbi` can be rebuilt** with `tabix -s1 -b2 -e2 -c'#' variants.tsv.gz`. On OGS-00007 the
  rebuilt index decompresses to the bytes of the shipped one, and answers all 170,943 positions
  identically. So does `Rsamtools::indexTabix("variants.tsv.gz", seq = 1, start = 2, end = 2,
  comment = "#")` (Rsamtools 2.28.0), which spec §4 gives too.

**The rewrite step**, `variant_offsets`, fits #471's step frame (the section below). It leaves the
file out of the copy (`leaves_out`), so the steps that stream the staged Variant Table check its rows
against the source's offsets. Its `run` comes last: it refuses unless the staged ALID and position
sidecars each count the rows the source's `variant_offsets.npy` does, and drops the Dense
provenance's `row_offsets`. The `index.sqlite` `dense` blob, which named the file too, is dropped
with the rest of `metadata` by #471's `provenance_index` step. The proof already asked `variants_table()` and the resolved rows of the lookup, the range
and the widest top hits, with variant info, so it needs no new question.

**Evidence.** `tests/test_variant_table_off_read_path.py` gives every fixture rsIDs that plant a row
naming none, two rows naming one, and a cell naming several. These fixtures are the six digest
releases and the three one-source layouts. Each 0.3.0 release answers `variants_table()` and the
resolved rows of every Analysis, a lookup and the top hits at 5e-4 exactly as its 0.2.3 form, scanned
and inverted. In a fresh interpreter, with each table and `.tbi` made unreadable, every question of the
proof is answered without importing pysam, on each layout Observed-Only and Reference-Completed; so is
every `opengwasdb query-*` command, with `--variant-info`.

On OGS-00007 (Ragged, 171,006 variants, 0.2.1, read only, its version refusal bypassed as
for #467), the rewrite runs every step and its proof passes in 18.8 s. The proof asks 146
questions, 9 ALID probes and 22 range probes. The published copy carries no
`variant_offsets.npy`, and `variant_table.rsid_rows` passes on it. Each read below ran in a
fresh process, twice, with the same answer digest on both formats:

| read | 0.2.1 (table) | 0.3.0 (sidecars) | pysam loaded on 0.3.0 |
|---|---:|---:|---|
| `variants_table()`, 171,006 rows | 0.93 s | 0.54 s | no |
| `resolve(analysis, include_variant_info=True)`, 14,894 rows | 0.89 s | 0.12 s | no |

The spec review (`scratch/469-review/`) rewrote two more, read only. OGS-00024 (Ragged, 7,067,555
rows, 1,034 Analyses) published in 849 s, and its proof matched on all 146 questions. Its
`variants_table()` was identical column by column, and so were its resolved rows. With the table at
mode 0, `variants_table()` took 20.5 s on 0.3.0 against 34.0 s on 0.2.1. OGS-00002 holds 37,575 rows
with no rsID. Its proof passed, and its resolved rows carried the same count of `.` in each
Analysis.

**ogdb-api breaks on a 0.3.0 release.** It reads `variant_offsets.npy` and seeks into the
Variant Table through the axis's private attributes. Its owner moves its pin (#450, 23 Nov).

**Alternatives considered.**
- *Invert the whole index on first use, always.* It is simpler, but it costs 1.0 s and 95 MB on
  OGS-00004 to name one row.
- *Keep the rsID in a row-ordered sidecar.* It would make a row's rsID a slice, at the cost of a
  second copy of every name. The inversion's one-off second does not justify it.
- *Write `.` to the table for an over-wide rsID.* The table and the index would then agree, but
  the answer would differ from what 0.2.x gave. Refusing the build loses nothing silently.

### 8. The `source_alid` sidecar (#470, 24 Nov 2026)

**Context.** A row's `source_alid` is the ALID its source spelt it by: for a lifted row the
pre-liftover ALID, the one link from a GRCh38 row back to the dataset it came from. Every
build writes an unlifted row's as its own ALID: the VCF, SSF, BESD and Hybrid builds take
it from their routing, and `ogdb build-dense`, which lifts nothing, writes each row's own
ALID (from #470; before it, that build wrote none). A collision (#85) leaves a row none, and so
does a row Reference Completion added from the panel. After §7 only the Variant Table held
it, in its eighth column, so a 0.3.0 query could not return it, and completion of a 0.3.0
source, the record methods and the source-fidelity join still read the table for it (#449
made completion keep it).

**Decision.**

- **A state a row, and text for lifted rows only.** Three plain `.npy` files beside the
  Variant Table (`opengwasdb.store_reader.source_alid_sidecar`, numpy and the standard
  library only):

  | file | dtype | length | holds |
  |---|---|---|---|
  | `variant_source_alid_state.npy` | `\|u1` | rows | each row's state: 0, none; 1, its own ALID; 2, another ALID, held below |
  | `variant_source_alid_utf8.npy` | `uint8` | total bytes | each state-2 row's `source_alid`, UTF-8, in row order |
  | `variant_source_alid_offsets.npy` | `<u8` | state-2 rows + 1 | the `k`-th state-2 row's is `utf8[offsets[k]:offsets[k+1]]` |

  Why (the owner's ruling, 24 Nov 2026, on the sizes under **Size** below): a release built
  on its own assembly names its own ALID on every row, and a sidecar holding each row's
  text would repeat the ALID sidecar's, byte for byte, and outgrow the table it replaces.
  "Ship only what is read" (ADR 0102) rules out storing it twice. The state costs one byte
  a row; a lifted row's text is stored whole, however long.
- **A state-2 row's text is found by its rank.** The reader gathers the state-2 rows'
  numbers once, from the state, on first use (`SourceAlidSidecar.lifted_rows`), and
  binary-searches them. That costs one scan of a byte a row and an array the size of the
  lifted rows, which is nothing on a release that lifted nothing. A rank computed for every
  row would be an 8-byte array a row, the cost this layout avoids, and a second file of
  state-2 row numbers would restate the state. The first read also refuses a state outside
  0-2, or offsets that do not number the state-2 rows plus one
  (`MalformedSourceAlidSidecar`).
- **The codec does not read the ALID sidecar.** A state-1 row's value is its ALID, which the
  caller passes in: the Variant Axis gives its ALID index's `alids`. Nothing looks a row up
  by its `source_alid` except `validate --source`'s join: it finds a state-1 row by the ALID
  index's search, and scans the text for the rest, a window at a time, by length
  (`SourceAlidSidecar.rows_of`).
- **One writer.** `write_source_alid_sidecar` is it, and it decides each row's state by
  comparing its `source_alid` with its ALID. `write_variant_axis` calls it, before it
  writes the table, so every build and completion writes the sidecar and completion
  keeps each observed row's value through #449's `carried_source_alids`. The rewrite calls
  it directly, as its own step. It refuses a value the table could not hold as the sidecar
  does: `.`, the table's blank, which the table reads as none, and one holding a tab, a
  newline or NUL (`UnencodableSourceAlidError`).
- **The reads.** On 0.3.0 the `source_alid` of `variants_table()`, of a resolved row with
  variant info (`source_alids_by_indices`) and of every record comes from the sidecar.
  `by_index`, `by_indices`, `all`, `records` and `range` name their rows from the sidecars
  alone (`sidecar_records`), which retires §7's last exception: no 0.3.0 read of a row,
  query or not, opens `variants.tsv.gz`. The validator reads the table through
  `written_table_records`, which it checks the sidecars against, and through
  `tabix_range`. Every one of these reads makes the one version split, `reads_table`.
- **The source-fidelity join keeps its liftover fallback.** `indices_by_source_alid` finds
  a state-1 row through the ALID index and scans the lifted text for the rest. When no row
  has a `source_alid`, every state 0, it returns None, as it does for a 0.2 table that
  predates the column: a 0.3.0 release rewritten from such a table holds nothing to join
  on. On a release whose manifest records no lift, `validate --source` then lifts its
  samples itself (#473) rather than count them unmatched. On one that records a lift
  (every Dense VCF build records `provenance.chain_file`) `variant_table.source_alid`
  (#449) fails first and `fidelity.source`, which runs behind it, is skipped: such a
  release is rebuilt, and the fallback is never reached. Both were tested end to end on
  a lifted Dense build whose states are all 0, until the test-suite cut of #534 left
  the rule's refusal to `tests/test_source_alid_sidecar.py` on a lifted Ragged build.
  Since 24 Nov 2026 (#486) every cross-assembly check also lifts its samples whatever
  the join finds, through the chain the release records, to orient them: the join
  still decides only which row a sample is compared with.
- **The column is new on every format.** `variants_table()`, the variant-only reads #484
  added (`variants()`, `variants_in_range()`) and resolved rows with variant info gain
  `source_alid`, as they name rsIDs. The three reads share one projection of a row, the
  axis's `rows_by_indices` (`variants_table()` is it over every row), on `VariantAxis`
  and `PanelVariantAxis` alike: `None` in `variants_table()` and `.` in a
  resolved row where a row has none. A 0.2 release reads it from its table, so the
  rewrite's proof compares it, and a table written before the column gives none. The
  `opengwasdb query-* --variant-info` TSV names its columns and is unchanged.
- **The version chooses**, as for the other sidecars (`carries_source_alid_sidecar`): a
  0.3.0 release missing the files fails `envelope.required` and is refused at open
  (`MissingSourceAlidSidecar`), never read as naming none; a 0.2 release carrying them fails
  `envelope.closed`. A sidecar whose offsets do not start at 0 and end at the byte array's
  length, or whose arrays are not of their dtypes, is refused at open, and one with a
  state outside 0-2, or offsets that do not number the state-2 rows, at its first read
  (`MalformedSourceAlidSidecar`); the sidecar opens on first use, so in the validator it
  fails `variant_table.source_alid_sidecar` alone.
- **A Hybrid.** The sidecar lives at the root only. A 0.3.0 Dense Component carries no
  Variant Axis (#472): its three files fall out of `envelope_at`'s component envelope, so
  Hybrid completion drops the copy the Dense completion writes
  (`COMPLETED_DENSE_COMPONENT_COPIES`), with no list of its own. `PanelVariantAxis` answers
  each panel row's `source_alid` as its shared row's, in `source_alids_by_indices`,
  `variants_table()`, the records and `indices_by_source_alid`, so a Dense Analysis's
  resolved rows read the shared table's value, which completion keeps, and never the
  Dense copy's, which it left blank (opengwasdb-stores#499).

**The rewrite step**, `source_alid_sidecar`, runs after `position_sidecar`. It streams each
component's table, a Hybrid's Dense Component excepted (it gets no sidecar, and
`dense_shared_axis` drops its table), in row order, checked against the source's `variant_offsets.npy`, writes
the sidecar from its `source_alid` column and each row's ALID, so the states are the table's
(state 0 on every row of a seven-column table), and reads it back: it refuses unless every
row's state, and every lifted row's text, is the table's. That makes the rewrite
stream each table three times; §6's note on the cost stands. The proof needs no new question:
`variants_table()` compares every row's `source_alid`, and the resolved rows of the lookup,
the range and the widest top hits compare the rows those answers reach.

**Validation.** `variant_table.source_alid_sidecar` (spec §20.0) folds over the one streamed
read of the table: each row's state against the one its table `source_alid` and ALID give,
and each lifted row's text against the table's (`differing`, shared with the rewrite's
read-back); the dtypes; every state 0, 1 or 2; offsets that number the state-2 rows plus one
and rise with each, so text is held for those rows alone; and one row per row.
`variant_table.source_alid` (#449) counts sourced rows from the sidecar on 0.3.0.

**Evidence.** `tests/test_source_alid_sidecar.py` plants, in each of the six digest
releases (every layout, both completion states), a collision row, an unlifted row, a lifted
one, and lifted values of 24, 32, 33 and 130 bytes. Each 0.3.0 release returns them through
`variants_table()` and resolved rows, exactly as its 0.2.3 form does from its table. A lifted
Dense and a lifted Hybrid completion keep every observed row's value and give a panel row none.
The codec writes a collision row state 0, an unlifted row state 1 and a lifted row state 2
with its text, and a 169-byte value round-trips whole. The validator fails a sidecar that
makes a collision row lifted, gives a lifted row other text, is one row short, or holds a
state byte of 3. Since the test-suite cut of #534 the module holds one case of each: the
Ragged Observed-Only release, planted and read back; a completed Ragged release keeping its
observed rows' values and giving a panel row none; and a collision row made lifted. #469's
fresh-interpreter probe now also asks each row's `source_alid` and every record method, with
the table unreadable, and loads no pysam.

Two real releases were rewritten, read only, with the version refusal bypassed as for #467:
- **OGS-00007** (Ragged, 0.2.1, 171,006 rows) in 23.1 s. All 146 questions, 9 ALID probes,
  22 range probes and 3 misses matched, `source_alid` among them in `variants_table()` and the
  5 resolved shapes. Its table holds no `source_alid`, so every row is state 0 and the
  sidecar is 171,398 B, its state and three headers, against 2,492,367 B of
  `variants.tsv.gz`. Read back, all 171,006 rows equal the table's. With the table
  unreadable the rewritten release answered `variants_table()`, the resolved rows of an
  Analysis, `records` and the source-fidelity join in 1.6 s, without pysam.
- **OGS-00001** (Ragged BESD, 0.2.0, which records a lift of 86,376 variants) in 15.5 s. All
  146 questions, 4 ALID probes, 16 range probes and 3 misses matched. It was built before
  #449, so its table holds no `source_alid` either (86,768 B against 1,231,739 B), and
  `variant_table.source_alid` fails it, as it fails the source.

None of the eight hosted releases checked holds a lifted `source_alid`: OGS-00001, -00002,
-00003 and -00007 were read whole, and OGS-00004, -00009, -00015 and -00027 over their first
299,999 rows. Each row is blank or names its own ALID.

**Size.** A release built on its own assembly gives every row its own ALID. Stored as text a
row, the sidecar first written for #470 repeated the ALID sidecar's: on OGS-00003 (Dense,
21,327,043 rows, each its own ALID) it would have been 489,484,138 B, the ALID sidecar's
318,867,530 B of text byte for byte and 170,616,352 B of offsets. That is 23.0 B a row, and
1.34 times the 366,598,962 B `variants.tsv.gz`. OGS-00011's 47,920,778 shared rows would
have cost about 1.1 GB. With a state a row, OGS-00003's sidecar is 21,327,435 B (measured,
read only: every row state 1), 1.00 B a row and 5.8% of its table. OGS-00011's shared rows,
all state 1 (opengwasdb-stores#499), come to 47,921,162 B by the same count, 5.8% of its
823,175,062 B table. A lifted row adds its text and 8 bytes of offset.

**Alternatives considered.**
- *Each row's text, with row offsets* (#470 as first written). 23.0 B a row on OGS-00003,
  most of it the ALID sidecar's text again (**Size**).
- *Reuse the ALID sidecar's codec with keys.* A search nothing asks for, at 28 bytes a row.
- *A fixed-width `|S<n>` array.* An indel's `source_alid` runs past 100 bytes; a width that
  held it would cost it on every row, and a narrower one would truncate.
- *One row index into the ALID sidecar instead of the text.* Most rows of a lifted release
  name an ALID the release does not hold (the GRCh37 spelling), so the text is needed.
- *Keep `source_alid` in the table only.* Completion and the source-fidelity join would keep
  pysam, and a 0.3.0 query could not trace a row to its source.

## Consequences

- **A range on 0.3.0 reads neither the Variant Table nor its tabix index** (#468):
  `range_phewas` answers in every layout without importing pysam, and exactly as the 0.2.3 form of
  the release does by tabix (`tests/test_range_phewas_0_3_0.py`). The position sidecar costs 4
  bytes a row, and a few bytes a chromosome.
- **The Store Reader resolves every ALID on 0.3.0 without the Variant Table.** `lookup` and `phewas`
  by an ALID over 32 bytes return its row in every layout without importing pysam
  (`tests/test_long_alid_0_3_0.py`). On 0.2.3 the same questions return the same rows by the scan.
- **Size.** The sidecar holds every ALID whole, so it is about 40% larger than the pair it
  replaces. On OGS-00024 (7.07 M rows) the pair is 254 MB and the sidecar 359 MB, of which 57 MB
  is the 8-byte offsets. #469 drops `variant_offsets.npy`, 8 bytes per row (§7).
- **Nothing hosted is rewritten.** Of the 20 hosted releases under `/data/opengwasdb/stores`:
  - 11 are 0.2.0;
  - 5 are 0.2.1;
  - 3 are 0.2.2;
  - 1 is 0.1.0;
  - none is 0.2.3.

  By the owner's decision (§3), all of them are rebuilt from source at 0.3.0
  (opengwas/opengwasdb-stores#498).
- **Cost of the proof.** A small Ragged release is proved in seconds (OGS-00007, 171,006 variants:
  21 s in all); OGS-00025 (1.18 M variants, 1,038 Analyses) in 2 × 72 s. A large Dense release is
  out of its reach (§3).
- **Tests build 0.2.3 releases** by turning a 0.3.0 build back (`tests/format_0_2_3.py`). The nine
  completion pins, turned back so, match their previous pins in every entry but the Dense
  `overview.html`, which lists the files.

## 23 Nov 2026 (#471): what else 0.3.0 drops

[ADR 0102](0102-what-a-store-release-ships.md) classifies every component a release ships.
Issue [#471](https://github.com/opengwas/opengwasdb/issues/471) carries its drops into 0.3.0,
the same format version as the sidecar, so there is still one backfill. From 0.3.0:

- **`index.sqlite` holds only `completion_quality`**, and ships only where that table does: in
  a Reference-Completed release, a Hybrid's in its Dense Component. The envelope is therefore
  a function of layout, version and completion state (`envelope_at`, `ships_index`). An
  Observed-Only release, and a Hybrid's outer release, carrying one fails `envelope.closed`.
  An `index.sqlite` holding anything else fails `sqlite.provenance_only`.
- **The `metadata` table is gone**: its `dense` layout blob and the unread `schema_version`,
  `n_variants` and `n_analyses`. `manifest.json` is the one copy of the layout the blob held,
  and `layout.recorded` and `hybrid.recordings` read the manifest and the root attributes.
- **`variant_aliases` is gone.** On 0.3.0 the Store Reader never opens `index.sqlite`: an
  rsID the rsID index lacks is a miss, and SQLite is not loaded. On 0.2 the fallback stays
  until #476 retires it.
- **The Top-Hit tiers' `abs_z` and `p_value` are gone.** The validator recomputes both from
  `z` through `opengwasdb.store_reader.stats`. `top_hits.threshold` fails a tier row whose
  recomputed |z| does not clear its threshold, on every format. `top_hits.abs_z` holds a 0.2
  tier's stored pair to the recomputed one: `abs_z` within the 1e-3 it always used, and
  `p_value` within 1e-3 relative.

`completion_quality` and `on_panel` stay, as provenance.

Builds and completion write 0.3.0's tiers. Rebuilding the index of an existing 0.2 release
(`ogdb build-dense-top-hits`, `build-ragged-top-hits`) keeps that release's format, as #313
requires: its tiers get `abs_z` and `p_value` back, recomputed from `z`
(`top_hits.write_stored_p`).

**The rewrite** drops all four in two steps after `alid_sidecar` and `position_sidecar`.
`provenance_index` writes a Reference-Completed component a new `index.sqlite` holding only
`completion_quality`, copied with its schema. `tier_stored_p` drops each tier's pair, and has
no `run`: neither copies what it drops. A step names the paths it drops
(`RewriteStep.leaves_out`), and the copy leaves them out, so a later step that needed one
would read it from the source. Each step's `refuse` hook runs before anything is staged,
and refuses a source whose drop would change an answer or lose evidence:
- a `variant_aliases` rsID the rsID index lacks;
- a `dense` blob that disagrees with the manifest;
- a Reference-Completed component with no `completion_quality`;
- an `index.sqlite` table it does not know;
- a tier storing one of `abs_z` and `p_value` without the other;
- a tier whose stored pair is not what its `z` implies;
- a consolidated-metadata record over a tier.

The rewrite finds a Hybrid and its Dense Component from the root manifest's layout
(`Component`), not from directory names. #470 and #472 add their steps to this frame.

The proof also asks about rsIDs no release names, by PheWAS and inside a lookup (its
`misses` section). On 0.2 those reach `variant_aliases`; on 0.3.0 they are misses.

Two real releases were rewritten, each with the version refusal bypassed as for #467:

- **OGS-00007** (Ragged Observed-Only, 0.2.1) took 21.6 s, before #468's step. All 146
  questions, 9 ALID probes and 3 misses matched. It left out 71,412 B: `abs_z` 24,224 B and
  `p_value` 47,188 B over three tiers, and an empty `index.sqlite`.
- **OGS-00006** (Ragged Reference-Completed, 0.2.1) took 2,183 s, of which 1,976 s were the two
  sides of the proof. All 146 questions, 9 ALID probes, 22 range probes and 3 misses matched.
  It left out 19,012,514 B: `abs_z` 3,452,953 B, `p_value` 14,969,737 B, and the source's
  589,824 B `index.sqlite`. The new one holds the same 7,509 `completion_quality` rows.

On its first run the rewrite refused OGS-00006. In each tier, 226 rows (|z| 37.7 to 40)
stored `p_value` 0.0. Here `store_reader.stats` recomputes a subnormal, 4.1e-311 at |z| 37.7:
the build's scipy `erfc` flushed it to zero, and `math.erfc` does not. Both say p
underflows, so `stored_p_agrees` allows an absolute difference up to float64's smallest
normal number, and no more. Under that rule all 54 tiers agree, over the 18 hosted 0.2
components whose tiers total under 1.2 GB (|z| up to 200.8).

ADR 0102's Consequences gives the same drops on the large releases: 575 MB of tier arrays
on OGS-00009, and 2.09 GB on OGS-00011's Dense Component.

## 24 Nov 2026 (#472): the Hybrid Dense Component shares the variant sidecars

[ADR 0102](0102-what-a-store-release-ships.md) §4 removes the Hybrid duplication: a 0.2
Hybrid's Dense Component carries its own copy of the shared Variant Table's rows, of every
search index over them, and of `analyses.tsv`. Issue
[#472](https://github.com/opengwas/opengwasdb/issues/472) carries it into 0.3.0, the same
format version, so there is still one backfill.

**What the Dense Component carries from 0.3.0.** `manifest.json`, `data.zarr/`,
`dense_to_shared.npy` and, when Reference-Completed, `index.sqlite` with its
`completion_quality` (`SHARED_AXIS_DENSE_COMPONENT_ENVELOPE`, `envelope_at`). No Variant
Table, `.tbi`, ALID, position or rsID sidecar, `analyses.tsv` or `overview.html`. What is
dropped is derived from the envelopes, never listed again: `DENSE_COMPONENT_COPIES` is the
0.2.3 component's envelope less the 0.3.0 one's (what the rewrite leaves out), and
`COMPLETED_DENSE_COMPONENT_COPIES` a standalone 0.3.0 Dense release's less it (what
completion drops). Each would have been one more file per sidecar for #467, #468
and #470 to write twice, and on a completed Hybrid the copy is already wrong (#481).

**How it is read.** One function decides that a release is a Dense Component that shares
the axis, `shared_axis_root`: the version chooses, as everywhere in 0.3.0
(`dense_component_shares_axis`), and the component's place says it is one (`hybrid_root_of`:
the `dense/` directory of a release whose manifest says `hybrid`; a parent manifest that
exists but cannot be read is refused, `UnreadableHybridManifest`). `StoreRelease`, the
Variant Axis's guard, the rewrite and the validator ask it. It reads the filesystem, so it
changes when a staged root's manifest lands; completion writes that manifest before it
drops the copies, and nothing opens the component in between.

- `StoreRelease.variant_axis()` of such a component is `PanelVariantAxis`
  (`opengwasdb.store_reader.panel_axis`): the shared axis seen through the map. A panel row's
  variant is the shared row the map names; a shared row's panel row is a binary search of the
  map, `hybrid.panel_rows`, the one search of it, which the query facade asks too. It answers
  what a `VariantAxis` answers, in panel rows, without inheriting from it; readers are typed
  `AnyVariantAxis`, so each is checked against both. It refuses
  (`DenseComponentSharesAxis`) to hand out an index the component does not carry. Its
  `analyses_path` is the root's. So completion, the validator and the Indexed Variant Subset builder, which open the
  component as a release, read the shared copies without knowing it.
- `HybridStoreQuery` resolves an identifier and a range once, against the shared sidecars,
  and reaches Dense rows through the map. `phewas` and `lookup` already did (#465);
  `range_phewas` now does too. Its nested Dense query is handed the shared Analyses and a
  `PanelVariantAxis` over the facade's own shared axis, on every format, so it opens no axis
  of its own.

**What `dense/analyses.tsv` held that the root does not.** Two columns differ. Its Top-Hit
Counts count the Dense Component alone (#107); nothing reads them. Its
`n_missing_se_out_of_range` counts the associations left out of the Dense Component alone
(ADR 0068). Two things read that:
- Hybrid completion carried the source Overflow's count forward as the root's less the
  component's. On 0.3.0 the Dense completion reads the root's Analyses through the
  component, so it carries the root's count, both components', into the completed Dense
  Component's, and the source Overflow's count is already there: the completed root counts
  what a completion of the 0.2.3 form counts (`_root_analyses`).
- `analyses.se_out_of_range_partition` held the root's count at least the component's. On
  0.3.0 there is nothing to compare, and it does not judge the component.

The table rules (`analyses.*`) judge a 0.3.0 Hybrid's root `analyses.tsv`, its one copy of
the Analyses; before 0.3.0 they judged the Dense Component's copy and never the root's, and
they still do.

**Builds** write the map and no copy. The build's #255 read-back of the Dense Component's
table against its names becomes a read-back of the map against the shared ALID sidecar
just written (`require_panel_mapped`). The map's invariants are stated once,
`check_dense_to_shared` (in range, strictly ascending, one entry per Dense row), and the
comparison of each Dense row's ALID with its mapped shared row's once, `misnamed_panel_rows`:
the build's read-back, the rewrite's refusal and the validator ask both. The single-pass build's rewrite of the Dense table
when the global rsID rekey moved a panel name is gone with the table.

**Completion** runs the unchanged Dense completion on the component, as before. It writes
the completed component as a standalone Dense release, own Variant Table included, and the
Hybrid completion reads the completed panel from it. Once the shared table and the map are
written, the map is read back against the shared ALID sidecar, and the copies are dropped
(`_drop_dense_copies`). Writing them to drop them costs one Variant Table write of the
panel: 9.5 ms of a 3.0 s fixture completion, and on OGS-00011's 14,267,257-row panel 94 s
to write 1,371,261,555 B and 0.08 s to drop them, against that release's 73,388 s
completion (`scratch/472/copy_cost.py`). Not writing them would mean a second Dense completion path, which the module's
design (one Dense completion, reused unchanged) is there to avoid.

**The rewrite step**, `dense_shared_axis`, runs before `variant_offsets`, which stays last
to count the sidecars the others wrote. It leaves the Dense Component's copies out of the
copy, and the earlier steps write it no sidecar
(`Component.carries_axis`). Its `refuse` hook streams both Variant Tables of the source side
by side, once, and refuses unless the map names one shared row for each Dense row, in range,
strictly ascending, and holding that row's ALID. It does not compare the copies' rsID or
`source_alid` columns: on a completed release the Dense copy lost some of each (#481), and the
shared table, which every query already reads, kept them. The proof needs no new question:
every question it asks of a Hybrid now reaches the Dense Component through the map.

**Indexed Variant Subsets** (fix round 1). A subset records the release it was built
from, its `source_release_id` and `source_format_version`, so that a reader refuses one
built from another release (ADR 0061). The rewrite mints a new `release_id` and
version, so a subset copied unchanged was stale: OGS-00004's `hm3` failed
`subsets.indexed`, and the live OGS-00011's would have failed after its proof. ADR 0061
makes a subset a non-authoritative derived artifact, rebuildable from the release and the
variant list. The rewrite changes no Store Variant Index and no stored code, so the subset
holds the same cells of the new release, and its step `indexed_subsets` renames it rather
than rebuilding it: it writes the two attributes (`restamp_indexed_subsets`) and keeps
the rest. It refuses a source whose subset already names another release, and never
freshens a stale one. The proof now asks each subset the spread Analyses, Observed-Only
and not, on both sides, and `subsets.indexed`, which compares every decoded cell of the
subset with the primary planes, judges the result. Rebuilding was the alternative; it
costs a full build of each subset (956 s for `hm3` on the completed OGS-00011) and
proves nothing the comparison does not.

**Validation.** The `variant_table.*` rules do not judge a 0.3.0 Dense Component: it has no
table. `hybrid.dense_to_shared` judges the map against the shared axis (in range, strictly
ascending, no row twice, each by its own finding); `hybrid.coverage` against the Dense side,
which from 0.3.0 is only the panel, the rows of its grid: one map entry for each. Before
0.3.0 the Dense side is still the component's Variant Table, whose representative rows' ALIDs
are compared, as they were.

**Evidence.** `tests/test_what_0_3_0_drops.py`. Both Hybrid digest releases,
Observed-Only and Reference-Completed, carry only the four entries above, validate clean,
and refuse a stray copy (`envelope.closed`). Their Dense axis answers, row by row, what the
shared axis answers at the mapped row. Each corruption of the map fails one rule by itself:
a row out of range, a row named twice and a descending pair fail `hybrid.dense_to_shared`,
a map one row short fails `hybrid.coverage`. A Hybrid completed from its 0.3.0 form, from
its 0.2.3 form, and rewritten from the 0.2.3 form of that completion, answer every
question of the proof identically. The rewrite drops the copies, refuses three maps that
misname a Dense row, and publishes a source whose Dense copy has lost every rsID, naming
each row by the shared table's. After fix round 1 the module holds 26 tests; on the code
before #472, 22 fail and the 3 sharing one rewrite fixture error in it. The one that passes,
a 0.2 map naming another variant, holds behaviour that was already there.
`test_rewrite_release` proves both Hybrid digest releases through the rewrite, as before.

**OGS-00004** (Hybrid Observed-Only, 0.2.2, 23,726,262 shared rows, 13,718,605 panel
rows, 10 Analyses) was rewritten read only, its version refusal bypassed as for #467
(`scratch/472/real_rewrite_472.py`). The proof asked 142 questions, 9 ALID probes, 20
range probes and 3 rsID misses, and every answer matched; it took 715 s on the source and
487 s on the copy, and 1,662 s in all, at 20 GB peak RSS. The copy's
`hybrid.dense_to_shared`, `hybrid.coverage` and closed envelope pass; it fails only what
the bypass brings (a 0.2.2 `analyses.tsv` has no `n_missing_se_out_of_range`) and its
`hm3` Indexed Variant Subset, which named the source's `release_id` and version; the
`indexed_subsets` step now carries it over (above). Rewritten again with it (fix round 2,
`scratch/472/real_rewrite_472_v3.py`, 1,264 s), the proof matched on every question, the
16 subset questions included; the whole validator, `subsets.indexed` included, passed the
copy but for the `n_missing_se_out_of_range` column the 0.2.2 source lacks; and `hm3`
named the new `release_id` and 0.3.0 with its `builder_version` and `created_at` kept. In
the same run the package before #472 (the integration tip, `34fa74c5`, in its own
interpreter, its path asserted) digested the source: it and this package reading the copy
agree on all 142 questions, both `range_phewas` included, the 9 ALID probes, the 20 range
probes, the 3 misses and both tables (`scratch/472/OGS-00004.tip-vs-472.txt`). That, and
the unchanged golden digests of the two Hybrid fixtures, which the pre-#472 reader pinned,
are the comparison of the old read path with the new. The Dense Component's
0.2 copies came to 1,098,940,214 B, the figure ADR 0102 §4 gives. A 0.3.0 component that
kept its copy would carry 1,265,761,783 B: its table, `.tbi`, rsID index, `analyses.tsv`
and `overview.html` as the source holds them, and the ALID and position sidecars sized
from the shared ones at the mapped rows (`scratch/472/dense_bytes.py`).

**OGS-00011 as completed** (Hybrid Reference-Completed, 0.2.0, the release #481 describes,
now under `replaced/20261122T224238Z`; 48,069,918 shared rows, 14,267,257 panel rows,
3,169 Analyses) was rewritten the same way, read only. Its whole proof is too large for
it (ADR 0105 §3): the one broad `range_phewas`, from the first variant of chromosome 1 to
the last variant's position, would read about 600,000 panel rows by 3,169 Analyses on each
side. So the comparison ran outside the proof, as the #472 ruling preferred to a named
allowance (`scratch/472/real_rewrite_472_v2.py`): every other question was asked of both
sides, 140 questions, 9 ALID probes, 20 range probes and 3 rsID misses, in 3,693 s and
2,448 s at 57 GB peak RSS, and **no answer changed**. The rewrite then published, and the
rules it touches (the envelope, `hybrid.*`, `variant_table.*`, `sqlite.provenance_only`,
the Analysis ids) pass on the copy; a whole validation of this release takes 9.7 h on one
worker (its `completion-validate` record), so the rest was not run. The Dense Component's
0.2 copies came to 1,175,803,588 B, ADR 0102 §4's figure; a 0.3.0 component keeping its
copy would carry 1,347,866,437 B.

**No digest changed on the rsID lookups #481 lost**, because the miss was already gone
from the read path: #465 made `HybridStoreQuery.lookup` resolve identifiers against the
shared axis, and `phewas` always had. The loss is still in the 0.2 Dense copy, and the
rewrite drops it. Of the 850,273 Dense rows whose copy names no rsID where the shared
table does, 200 spread over the axis were asked by rsID and by ALID, as a PheWAS and as a
lookup over five of their Analyses, of the source read with this package and of the
rewritten copy (`scratch/472/rsid_481_check.py`). All 200 gave the same answers on both,
and by rsID the same as by ALID; `rs761832497`, #481's example, gives 3,131 rows to the
PheWAS and 5 to the lookup either way.

## 24 Nov 2026 (#474): the Store Reader contract bundle

Format 0.3.0 is what ogquery, opengwaspy, opengwasr and any other port read, so what a
0.3.0 release answers is committed as data they can test against:
`tests/store_reader_contract/`, whose README is its format. Issue
[#474](https://github.com/opengwas/opengwasdb/issues/474).

- **Nine releases, versioned apart from the format.** The six digest releases and the
  three range releases, built by the test suite's builders and given, through the helpers
  the tests plant with, what so small a build lacks: ALIDs of 23, 24, 25, 32, 33, 101 and
  160 bytes, rows with no rsID, a two-rsID cell, a multi-allelic rsID, `source_alid` in
  states 0, 1 and 2 (§8) and an Indexed Variant Subset. `VERSION` names the bundle's own
  version and the `format_version` it is; a change to a release or an answer raises the
  first, and a new format is a new bundle.
- **Two states the validator refuses.** An infinite SE, which a release before 0.2.3 may
  hold (ADR 0068), and a tier without `analysis_offsets`, which every format requires and
  spec §18 still answers. A reader meets both, so the contract holds them; `ogdb validate`
  fails those four releases on those rules alone. The rewrite publishes only a release
  the validator passes, so the format parity test gives them to the rewritten release.
- **Answers.** `query_digests.questions` enumerates every question once, the refusals
  among them (`top_hits`, `analysis()` and `lookup()` of an unknown Analysis, a range on
  chromosome `27`), so the rewrite's proof compares them too. `release_answers` asks each
  once per open and renders it twice: its digest, and readable rows -- the row count, the
  first rows and the first row of each `association_status`, and a refusal's type and named
  `fields` -- which a port compares, since the digests hash numpy dtype names and Python
  `repr`s. JSON holds no NaN, so a NaN or infinite value is spelt as a string.
- **An unknown Analysis is refused on every shape** (the owner, 24 Nov 2026). `analysis()`,
  `lookup()` and the Rho reads answered one with an empty result; they raise
  `UnknownAnalysisError` through `AnalysesIndex.require_index`, as `top_hits` did (#483).
- **Read through the Store Reader alone.** `release_answers` takes the facade's opener
  (`query`, default `query_store`), and the subsets are listed by the Store Reader
  (`list_indexed_subsets` moved to `opengwasdb.store_reader.indexed`, and its callers with
  it). `open_release(path)` refused a 0.3.0 release opened without a Variant Table reader,
  though no 0.3.0 read uses one; it now gives the axis `NoVariantTable`, which refuses
  every read by name, and still refuses a 0.2 release. The contract test calls
  `open_release(path)` plainly and loads no pandas, scipy, pysam or sqlite3.
- **Byte for byte, with no new seam.** No builder takes its time, its version or its
  source paths as an input, so the generator re-stamps them after the build -- every
  `created_at`, an Indexed Variant Subset's `builder_version`, and the build root in a
  Ragged build's provenance -- and refuses a release in which an original is left. It
  runs in the test task's environment with one Blosc thread: without `PYTHONNOUSERSITE`
  a user-site numpy shadowed the locked one and moved completion's quality statistics in
  their last bits. It refuses a release in which any other time or absolute path is left
  in a text file. `pixi run -e dev contract-check` fails unless a fresh run writes the
  committed bundle exactly, so a change to a builder shows as a change to the bundle; it
  also runs six of the nine format-parity cases, which every test run would otherwise pay
  for, and `test` runs the other three.
- **It replaces `tests/golden/store_reader_digests.json`.** Those pins asked the same
  questions of the six digest releases unplanted; two pin sets of one function would each
  need regenerating on every change to an answer.

## 25 Nov 2026 (#492): converting a 0.2.0-0.2.2 Dense release, with recorded deviations

Issue [#492](https://github.com/opengwas/opengwasdb/issues/492). **The owner's decision (25 Nov
2026):** the priority Stores (OGS-00009, OGS-00012 to 00017, all 0.2.0 Dense) are converted to
0.3.0 first, accepting known, recorded deviations, and rebuilt from source later. Rebuilding
them takes from about 15 h (OGS-00015) to 156 h (OGS-00016) each. This amends §3's "Only 0.2.3
is a source" for a Dense release behind an explicit flag; a 0.2.3 source is rewritten as before.

**The command.** `ogdb rewrite-release SOURCE DESTINATION --convert-legacy --lifted|--not-lifted`
(`opengwasdb.store.legacy_conversion`). Without the flag a 0.2.0-0.2.2 source is refused as
before, and the refusal now names the flag. With it, a 0.2.3 source is refused (it needs no
conversion), and so are Ragged and Hybrid sources: none of the priority Stores needs them.
`--n-workers`, which the rewrite takes too, sizes the final validation as it sizes `validate`'s. The conversion uses the rewrite's frame and adds three steps to `STEPS`:

| Gap from 0.2.3 | What the conversion does |
|---|---|
| An SE above 65,504 stored (ADR 0068) | **Fixed.** Step `se_out_of_range`: each cell whose SE decodes above `SE_FLOAT16_MAX` (`se_above_bound`, the bound's one comparison), `+inf` included, gets the missing codes `storable` would have left: z, SE and frequency missing and imputed flag 0. Its exact-value side-table entries are removed. This is done in the grid and in each Indexed Variant Subset (`legacy_masking`), and the cell's row leaves every Top-Hit tier. `n_missing_se_out_of_range` counts the cells per Analysis, and `n_hits_*` is recounted from the tiers. Step `completion_quality_missing`, after `provenance_index`, counts each masked cell on a panel row of a completed release as missing in its block's `completion_quality` row. |
| A sample-size plane or a Rho Matrix, in the grid or a subset | **Refused** before a cell is read: what a build holds there for a left-out association is not the mask's to decide. No priority Store carries one. |
| A Reference-Completed release with no `on_panel` | **Refused** where a cell is masked: no array then says which masked cells `completion_quality` counts. |
| A completion's fill above the bound | **Refused.** It would also move a block's `n_imputed`, which no record attributes. No priority Store holds one that has been measured (OGS-00015 holds none). |
| `source_alid` of an unlifted release (#470) | **Fixed.** Step `own_source_alid` rewrites the table's column through its one writer (`variants.axis.rewrite_source_alid_column`), then `source_alid_sidecar` writes the sidecar from it. A row that any cell is observed in gets its own ALID (state 1). A row completion added from the panel gets none, as completion leaves it (`carried_source_alids`). Those panel rows are the rows with no observed cell, and the conversion refuses unless they number the completion's `n_variants_new`. |
| An indel's ALID before 0.2.2 (ADR 0079) | **Recorded** as the deviation `variant_table.indel_order`. The reference allele of a sorted indel is not in the release, so the ALIDs are carried byte for byte. |
| `source_alid` of a lifted release | **Recorded** as the deviation `variant_table.source_alid`, with state 0 carried. A release built before #449 did not keep the pre-liftover ALID. |
| An SE exception table rounded to `float16` before the plan was chosen (#355) | **Recorded** as the deviation `side_tables.se_exceptions_rounded`, only where the source holds one: the conversion asks the rule's own measurement (`side_tables.rounded_se_exceptions`) of the table it will keep, the source's less the exceptions above 65,504 it masks, and records `se_exceptions_rounded` and `se_exceptions`, the counts. The exact SEs are not in the release; the rounded ones are what it serves today, within 2⁻¹¹ relative. Added by the owner's ruling on #492 (25 Nov 2026), after OGS-00015's first conversion was refused for it. |

**Lifted or not is the operator's to say, and is recorded.** No Dense manifest records its
Analyses' source assembly, and every Dense VCF build records a chain label, whether it lifted
anything or not (`variant_table._judges_source_alid`). The release cannot tell, so
`--lifted` or `--not-lifted` is required, and `converted_from.lifted_decided_by` names it. The
evidence is outside the release, in each Store's `records/build.json`: its `--source-assembly`
(`hg19` for OGS-00009 only; `GRCh38`/`hg38` for OGS-00012 to 00017) and its log line "N
variants already GRCh38 -- no liftover needed". `--not-lifted` on a table that already names
another ALID as a row's `source_alid` is refused, because the release then lifted it.

**Provenance.** Every converted manifest is stamped `0.3.0` and records
`provenance.converted_from`: `source_format_version`, `source_release_id`, `engine`, the
commit, `deviations` (validator rule names), `lifted`, `lifted_decided_by`, the masked count
and a note. `format_rewrite` names the conversion's steps among the rest, with the source's
own `from_format_version`. A completed release also records the count's parts in
`provenance.completion.se_out_of_range`: all of them `observed`, since a fill is refused. A
rebuild from source writes no `converted_from`, which clears it.

**Validation: exactly the recorded rules are downgraded, in one place.** `Rule.finding` lowers
a judgement's error to a warning when the release's `converted_from.deviations` names the
rule, and only for the three rules a conversion records (`legacy_conversion.DEVIATION_RULES`),
each for its reason: `variant_table.source_alid` where `lifted` is true,
`variant_table.indel_order` from a source before 0.2.2, `side_tables.se_exceptions_rounded`
with its counts (`judge_converted_from`). Any other entry is not lowered and fails the new
rule `manifest.converted_from` (fix round 2 of #492: a hand-edited list blanking
`n_missing_se_out_of_range` and naming `analyses.se_out_of_range_count` validated with two
warnings). The message then states that the conversion recorded it and that a rebuild fixes it. Every
other rule is unchanged. A rule that could not read what it judges still fails, and nothing is
skipped. Drop a rule from `deviations` and the release fails it again
(`test_without_the_recorded_deviation_the_same_release_fails`). A sorted indel spelt sorted
throughout cannot trip `variant_table.indel_order`: the table agrees with itself, and an
unlifted row's `source_alid` is now its own ALID. The rule therefore fires only where a row
contradicts itself, which no converted priority Store is known to hold. The deviation is
recorded either way. `side_tables.se_exceptions_rounded` sets its severity by format (an
error from 0.2.2, a warning before it); on a release whose format owes the error it now
judges through `Rule.finding` like every rule, so the same record lowers it, with no case of
its own. Unlisted, it fails a converted release
(`test_a_converted_release_not_listing_the_rounding_fails_it`).

The deviations a conversion can record, by rule (three as decided here; the fourth is the
amendment of 26 Nov 2026 below):

| Rule | Recorded when |
|---|---|
| `variant_table.indel_order` | the source is before 0.2.2 |
| `variant_table.source_alid` | `--lifted` |
| `side_tables.se_exceptions_rounded` | the source's SE exception table is rounded (#355) |
| `variant_table.lifted_contig` | `--lifted`, where rows on alt, random or unplaced contigs have no `source_alid` (#504, amendment below) |

**The proof compares each change; it does not skip it.** The source is asked the rewrite's
questions through a view of its 0.2 reader that makes exactly the conversion's changes
(`legacy_expected`):
- a masked cell decodes as missing at the grid reader, so every question treats it as a cell
  that was always missing (left out of a region, `missing` in a read of named cells);
- the cell leaves the tiers, and `n_hits_*` drops by the masked cells each tier held;
- `n_missing_se_out_of_range` holds the plan's count;
- an unlifted row names the expected `source_alid` in `variants_table()` and resolved rows.

The staged release must then answer every question identically. A conversion that masks one
cell too few, or names another `source_alid` on one row, is refused
(`test_the_proof_refuses_*`). Without the view, the fixtures differ on 268 to 274 questions.
`query_digests.adapter_name` reads a private subclass as its public facade.

**The range question is bounded**: at most 10,000 variants and 2,500,000 cells, variants
by Analyses (`query_digests.RANGE_ROWS_ASKED`, `RANGE_CELLS_ASKED`). §3 measured the range
PheWAS over OGS-00016's chromosome 1 at 844 M cells, which is infeasible. Bounded, it still
crosses many rows: 10,000 on OGS-00015 (241 Analyses), 994 on OGS-00009 (2,514). Every
fixture release, and so the Store Reader contract bundle (#474), is asked the same range as
before.

**Evidence.** On the fixtures, `tests/test_rewrite_release.py` covers:
- Dense Observed-Only and Reference-Completed, in the 0.2.0 shape of the hosted Stores
  (`tests/format_0_2_0.py`), with two SEs above 65,504, one of them a top hit;
- a lifted conversion;
- a sorted indel;
- the refusals the compatibility table promises, and a conversion whose answers would
  differ from its source's other than by the masking is not published.

The real-data conversion of OGS-00015 is in the #492 report and in this section's
Consequences.

**Consequences.**
- The 0.3.0 releases converted this way are not those a rebuild writes. They keep the sorted
  indels of a source before 0.2.2, and a lifted one names no pre-liftover ALID. The validator
  says so on every run. Where a cell was masked, EAF at that variant can differ from a
  rebuild's by up to about 5e-5, because a rebuild's per-variant median baseline would leave
  the cell out (ADR 0068, Consequences). The conversion keeps the baseline, so every other
  cell decodes exactly as before.
- A masked panel cell of a completed release is counted in its block's `completion_quality`
  row only where the block is unambiguous: the Analysis's one row, or the one block whose
  `<chromosome>/<start>-<end>` holds the row's position, the block that starts there at a
  shared boundary (the owner's ruling of 5 Nov 2026). Any other cell is refused
  (`legacy_quality`).
- The masking writes rewrite the shards they touch; a release with no SE above the bound
  writes no array.
- **OGS-00015, read only, into scratch (25 Nov 2026):**
  - The read found 0 SEs above 65,504. It found 2,314,706 rows with no observed cell, equal
    to `n_variants_new`.
  - The proof matched on all 140 questions, 9 ALID probes, 22 range probes, 16 subset
    questions and 3 misses.
  - The whole run took 41 min at a peak RSS of 25.9 GB, and wrote 0.87 GB; the remaining
    7.5 GB was reflinked.
  - **Validation refused it, so nothing was published.** `side_tables.se_exceptions_rounded`
    found that 3,046,179 of its 3,074,915 SE exceptions (99.07%) are float16 values: the
    plane was rounded before its plan was chosen (#355). That rule warns before 0.2.2 and
    fails from it.
  - All seven priority Stores hold such exceptions (99.07% to 100%). The rounding cannot be
    undone. The owner ruled that it is recorded, as the third deviation (above).
- **OGS-00015 again, after that ruling (`cacbe380`, read only, into scratch):**
  - The proof matched every answer again.
  - The conversion published, recording `indel_order` and `se_exceptions_rounded` with
    3,046,179 of 3,074,915.
  - It took 36 min 11 s at `--n-workers 8`: read 341 s, the source's answers 593 s, the
    staged release's 713 s, validation 371 s. Peak RSS was 26.0 GB.
  - The full validator reports no error, no skip, and one warning: the recorded
    `side_tables.se_exceptions_rounded`. `variant_table.indel_order` does not fire, for the
    reason above.

## 26 Nov 2026 (#504): a lifted release's unjudged off-primary rows, a fourth deviation

**The gap.** `variant_table.lifted_contig` judges a row on an alt, random or unplaced contig
by the contig of its `source_alid`. A lifted release converted here carries no `source_alid`
(the `variant_table.source_alid` deviation above), so the rule can judge none of those rows.
It then gives a hard-coded warning, "N not judged (no source ALID)". That warning went to no
recorded deviation, so publishing the converted release (opengwasdb-stores ADR 0042,
`publish-rewrite`) refused it. OGS-00009 (UKB-B, hg19 to hg38), converted at `c8ebe4ca`, has
**1,271** such rows: `7_KI270803v1_alt` 750, `8_KI270821v1_alt` 327,
`14_GL000009v2_random` 35, and others. They hold 1,959,551 observed cells. Its 0.2.0 record
passed only because that validator (`d405de0a`) predates the rule.

**The owner's ruling (25 Nov 2026; AskUserQuestion in the orchestrating session, posted as
item 6 of
[opengwas/opengwasdb-stores#520](https://github.com/opengwas/opengwasdb-stores/issues/520#issuecomment-7185997253)):**
record it as an engine deviation, convert OGS-00009 again and publish it. The rows are kept, as in
0.2.0. A rebuild from source drops a row lifted onto such a contig as `lift_off_primary`
(#376).

**What changes:**

- **The conversion records it.** On `--lifted`, the plan counts the table's rows on a
  non-primary contig with no `source_alid`. It uses the rule's own test
  (`is_primary_contig`, a blank `source_alid` as `parse_variant_line` reads it) on the
  table the conversion carries unchanged. Where there are any,
  `variant_table.lifted_contig` joins `deviations` and the count is recorded as
  `converted_from.lifted_contig_unjudged`. `--not-lifted` names each observed row's own
  ALID, so the rule judges every row and nothing is recorded.
- **`judge_converted_from` accepts it only for a reason.** `lifted` must be true,
  `variant_table.source_alid` must be listed too (without it every row is judged), and
  `lifted_contig_unjudged` must be a positive count. Any other listing fails
  `manifest.converted_from` and is not lowered.
- **The validator lowers only the unjudged warning.** Where the release records the
  deviation and the count equals what the rule finds, the "not judged" finding goes through
  `Rule.finding` and carries the conversion's note. Its rule is still
  `variant_table.lifted_contig`.
  - If the count differs, the finding is an **error**: the record does not describe the
    table.
  - With no recorded deviation (a 0.3.0 build, an unlifted conversion, or a lifted one that
    does not list it), it is the plain warning, as before.
  - A row the rule *does* judge as lifted onto such a contig is given its severity by
    format explicitly, so this deviation never lowers it: it stays an error from 0.2.2.

The stores side follows the merge: `publish_rewrite.DEVIATION_RULES` gains the rule, and
OGS-00009 is converted again.

## Alternatives considered

- **Widen the fixed slot** (`|S64`, `|S128`). It still leaves some ALID out (OGS-00007 holds one of
  87 bytes, and the fixture indel here is 607), and it costs the width on every row.
- **Hash long ALIDs into the slot.** A hash names no row on its own, so row to ALID would still
  need the table, and a collision is a wrong answer that looks right.
- **Keys of 16 or 32 bytes.** A 16-byte key is the whole ALID only for an ALID under 16 bytes; every
  ALID of 16 bytes or more is confirmed on its full bytes. That is 5.4% of OGS-00007's ALIDs and
  7.4% of OGS-00025's, against 0.50% and 0.13% at 24 bytes. A 32-byte key costs 8 bytes a row more
  to send 0.15% and 0.03% to that compare.
- **Arrow or Parquet.** A dependency the Store Reader does not otherwise need, for two arrays.
- **Rewrite in place.** ADR 0038 makes a release immutable. A derived release can be proved
  against its source, and an in-place edit cannot.
