# A Dense Store keeps its sources' per-variant N, in a grid of its variant_level Analyses

## Status

Accepted. Epic [#579](https://github.com/opengwas/opengwasdb/issues/579); this ADR lands with
its first ticket, [#585](https://github.com/opengwas/opengwasdb/issues/585). The Hybrid
layout ([#586](https://github.com/opengwas/opengwasdb/issues/586)) and the query side
(opengwas/ogquery#66) build on it.

- **Ruled by the owner, 11 December 2026** (#579): decision 1, the flag rule (any
  variation), and that `format_version` stays 0.4.0.
- **Ruled by the owner, 12 December 2026** (#585): decisions 3 (`uint32`), 5 (rounding),
  6 (an N below 1, and the opt-out), 7 (every source's N column resolved), and the
  declaration's home and the chunk shape in decisions 2 and 4.
- **Taken in implementation, 12 December 2026** (#585): decisions 8 to 10.
- **Added by the owner, 12 December 2026** (#585): decision 11, a GWAS-VCF's per-row N,
  read by its reader and handed to the same module `build-dense` uses.
- **Amended by the owner, 14 December 2026** (#587, epic #579): decision 6 also refuses an
  N column whose largest N is under 1% of the Analysis's `sample_size`. Fifteen Analyses
  of OGS-00011 (GCST011071 to GCST011086) hold a count of studies, 10 to 52, in `n`
  against `sample_size`s of 14,000 to 1.9 million: every value is whole and above 1, so
  the N-below-1 refusal let them through, and they were excluded by manifest. The same
  judge refuses them now, in every builder and the repair, and `validate`'s
  `sample_size.largest_n` fails a release already written with one.

## Context

Before this change the GWAS-SSF reader read a row's N only to derive beta and SE from a
z-score, then dropped it, and the Dense layout had nowhere to put one: only the Ragged
layout had an `n` plane (ADR 0067). A Reference Completion therefore treats every row as
measured at the Analysis's whole `sample_size`, and where a source's rows come from a
subset of its cohorts the imputed SE is too small (#579).

Prevalence, over the first 300,000 rows of every GWAS-SSF source in OGS-00011 (Hybrid,
3,317 Analyses), OGS-00032 and OGS-00033, with the N column the reader resolves:

| Store | no N column | constant N | varying N | non-whole N | N below 1 |
|---|---|---|---|---|---|
| OGS-00011 | 1,757 | 634 | 926 | 108 | 2 |
| OGS-00032 | 214 | 111 | 44 | 0 | 0 |
| OGS-00033 | 126 | 28 | 39 | 0 | 0 |

"Varying" is any variation, a missing N among present ones included: the epic's 678
variable plus 248 near-constant in OGS-00011. The two Analyses with an N below 1 are
GCST004772 (2.2e-9 to 0.999999) and GCST006979 (0 to 1), whose `n` column is not a sample
size. No source in the three Stores names its N column ambiguously (0 of 3,879 Analyses).

A GWAS-VCF reports a row's N in FORMAT `SS`. Over the first 300,000 records of every
source of the nine 0.4.0 Stores `build-dense-vcf` built:

| Store | Analyses | declare `SS` | varying | constant | every `SS` missing | non-whole | below 1 |
|---|---|---|---|---|---|---|---|
| OGS-00003 | 10 | 0 | | | | | |
| OGS-00008 | 10 | 10 | 0 | 0 | 10 | 0 | 0 |
| OGS-00009 | 2,514 | 2,514 | 0 | 0 | 2,514 | 0 | 0 |
| OGS-00012 | 1,669 | 0 | | | | | |
| OGS-00013 | 1,368 | 0 | | | | | |
| OGS-00014 | 1,053 | 0 | | | | | |
| OGS-00015 | 241 | 0 | | | | | |
| OGS-00016 | 1,691 | 0 | | | | | |
| OGS-00017 | 2,754 | 0 | | | | | |

The 2,524 that declare it are IEU `ukb-b` VCFs whose every `SS` read is `.`. So no
published GWAS-VCF Store holds a per-variant N today; decision 11 is for the sources
that will.

## Decision

1. **An Analysis whose stored N vary at all is `variant_level`, and keeps them.** Any
   variation counts, a missing N among present ones included, so storage is lossless with
   no threshold to defend. Variation is judged on the source's N, before the rounding of
   decision 5 (`1000.1` and `1000.4` vary, and store `1000` twice), over the cells the
   build stores, after normalisation and Association Admission: a dropped row, or a cell
   left out for its SE, takes its N with it. Every other Analysis is `analysis_level` and
   stores no N.
2. **The N is a grid of the flagged Analyses only, declared in `encoding.n_grid`.**
   `data.zarr/n` is `[n_variants × k]`, one column per `variant_level` Analysis, and
   `encoding.n_grid = {"kind": "uint32", "analysis_index": [...]}` maps column `j` to its
   Analysis. It is an optional `StoreEncoding` field, not the Ragged plane's `n`: that
   key carries ADR 0067's rule that an `n` plane needs `float16` SE, which must not
   apply to a Dense component. A component with no flagged Analysis declares no
   `n_grid` and writes no array. Its array role is `DENSE_SAMPLE_SIZE_GRID`.

   > **Amended 12 Dec 2026 (#586).** ADR 0067's rule that an `n` plane needs `float16`
   > SE no longer holds: #586 lifted it (Consequences, and ADR 0067's banner), so an `n`
   > plane decides nothing about how SE is coded. The grid keeps its own key all the
   > same: `encoding.n` declares a Ragged plane, one code per association, while a Dense
   > component's N is a grid of the flagged Analyses' columns, whose column map `n`
   > does not carry. A Hybrid declares both, one per component.
3. **The codes are `uint32`, the Ragged plane's**: `2³² − 1` missing, `1 … 2³² − 2` that
   many participants, `0` invalid, written through `encode_sample_sizes`. The grid's
   fill value is the missing code. Measured below, a per-Analysis dictionary saved 10.8%
   of the bytes, short of the 25% the owner set as the price of a second code path; a
   delta filter and `float32` cost more.
4. **Chunks `[1000, 64]` inside `[100000, 1024]` shards**, the Dense statistic planes'
   shape. Every column belongs to a flagged Analysis, so the narrow grid writes no empty
   chunk. The spec's §10a table lists the role.
5. **A non-whole N is rounded to the nearest whole count, half to even** (`numpy.rint`),
   once, in `whole_sample_sizes`, before `encode_sample_sizes`, which still refuses
   anything not whole. In a Hybrid build the judge rounds both components' N, and the
   Dense grid and the Overflow CSR store the judgement's whole counts; neither rounds its
   spill again. A stored N therefore differs from its source's by at most 0.5.
   `provenance.sample_size.analyses` records, per flagged Analysis, the rows rounded and
   the largest distance one moved, beside the source file, the column read, and the
   rows held and missing.
6. **An N below 1 stops the build, naming the Analysis and the row.** It is no sample
   size, rounded or not. Nor does a column whose largest N, over every component, is under
   1% of the Analysis's positive `sample_size` (amended 14 December 2026): the build stops,
   naming the Analysis, that N and the `sample_size`. A build-input manifest says a source's N column is not a sample
   size, and why, in `sample_size_column_exclusion_reason`: that Analysis's reader then
   neither resolves nor parses the column, so neither a header naming it twice nor a
   cell that is no number stops the build; it stores no N, and
   `provenance.sample_size.excluded` records the reason. The name follows the manifest's
   `sample_size_*` columns. A z-score source with the field is refused, since its SE is
   derived from that column.
7. **Every source's N column is resolved**, not only a z-score source's, under the
   reader's duplicate and ambiguity rules, in `resolve_sample_size_column` (a padded
   spelling is the same column). A header naming it twice stops the build, naming the
   opt-out, unless the manifest's opt-out says neither column is one. An association
   TSV's spellings, `n` and `sample_size` in any case, go through the same resolver. A
   manifest field that names the column for an ambiguous header was not built: no
   source needs it.
8. **The rows decide the scope.** A manifest's `analysis_level`, which the Store
   generators write for every Analysis without reading its rows, gives way to what the
   stored N show, and the Analysis's `provenance.sample_size.analyses` entry records the
   manifest's value as `declared_sample_size_scope`. A manifest's `variant_level` for an
   Analysis whose stored N do not vary refuses the build: no column of the grid would
   back it.
9. **Only a 0.4.0 release holds the grid.** A 0.3-series Dense build that would write
   one is refused, rather than written without the N or with an array no 0.3 reader
   knows. Otherwise a 0.3-series build is as it was: it writes each Analysis's
   `sample_size_scope` as its manifest gave it, and decisions 5 to 8 do not apply.
10. **`sample_size` keeps the manifest's figure**, whatever the scope.
11. **A GWAS-VCF's N is its FORMAT `SS`, judged by the same module.** The reader queries
    `SS` as one more optional record tag beside `EZ ES SE AF LP` where the header
    declares it, and puts each row's on the batch's `n`, NaN where it is `.`. It reads
    `SS` as the source wrote it: htslib holds a declared Float in 32 bits and prints six
    digits (`1000001` and `1000002` both as `1e+06`, `0.9999999` as `1`), so the query
    reads the source through `bcftools reheader` with `SS` declared a String, in the same
    single pass and at no measured cost (32.3 and 35.0 s against 32.7 and 34.4 s for
    `ukb-b-10001`'s 5,352,901 records). `reheader` reads a BGZF or plain source itself
    but refuses an ordinary gzip one, which is recognised by its first bytes as htslib
    recognises it, never by its name. That is streamed into it from the opened file by
    the package's own `_gunzip`, run isolated (`python -I -S`), so no tool but bcftools is
    needed. zlib's gzip wrapper checks every member as htslib does: its header, with any
    FEXTRA, FNAME, FCOMMENT and FHCRC field, its reserved flags and method, and its
    trailer's CRC-32 and length; members may follow one another, and anything else after
    the last (padding, stray bytes) is refused, as htslib refuses it. Every process is
    registered as it starts and exit-checked, so a damaged source fails the read; a read
    that stops early or cannot start stops and reaps them all. Only `.` is missing: any other cell that is not a
    finite number (`12,14` on a biallelic record, text, `inf`) stops the read, naming the
    record. A header
    without `SS` carries no N, and none is derived from another tag (`NC`, a header's
    case and control counts). `sample_size_column_exclusion_reason` stops it being read.
    A row's N follows it through Variant Routing: a lift's allele swap leaves it as it
    is, a duplicate collapse keeps the first row's, and a row Admission drops takes it.
    `build-dense-vcf` spills each column's stored rows' N beside the column and hands
    them, per Analysis in grid row order, to `dense_sample_sizes`, the entry point
    `build-dense` calls (`build-hybrid` judges both its components at once, #586): one scope rule, rounding, N-below-1
    refusal, opt-out, provenance block and grid writer, judged before any array is
    written. Its `provenance.sample_size` names the column `SS`.

## Evidence

Bytes per cell of each option, on the real per-row N of eight variable-N sources from
OGS-00011, in genomic order, cut into 1,000-row chunks and compressed with the Store's
own codec (Blosc Zstandard level 3, bitshuffle), each shard index entry included. The
eight are the first variable-N sources of a seeded shuffle of OGS-00011; two of those,
GCST005811 and GCST90012007, hold non-whole N, so the whole-count comparison takes the
next two, GCST90274782 and GCST90310293, in their place.

| Analysis | rows | distinct N | `uint32` | `uint32` + delta | dictionary | `float32` |
|---|---|---|---|---|---|---|
| GCST003373 | 2,190,077 | 4,390 | 1.150 | 1.224 | 1.198 (`uint16`) | 1.164 |
| GCST90274782 | 12,776,142 | 8,420 | 1.755 | 1.827 | 1.779 (`uint16`) | 1.864 |
| GCST90310293 | 16,264,820 | 723 | 2.232 | 2.593 | 1.278 (`uint16`) | 2.432 |
| GCST90451722 | 8,171,573 | 4 | 0.299 | 0.346 | 0.154 (`uint8`) | 0.310 |
| GCST90451754 | 8,170,860 | 4 | 0.286 | 0.344 | 0.154 (`uint8`) | 0.293 |
| GCST90624175 | 16,256,576 | 388,822 | 2.562 | 2.777 | does not fit `uint16` | 2.919 |
| GCST90628013 | 12,404,683 | 9,171 | 1.613 | 1.636 | 1.561 (`uint16`) | 1.748 |
| GCST90809414 | 16,330,646 | 201,841 | 2.392 | 2.429 | does not fit `uint16` | 2.752 |
| **all eight** | 92,565,377 | | **1.801** | 1.933 | 1.607 (−10.8%) | 1.998 |

The dictionary total keeps `uint32` for the two sources it cannot code. Of the two
non-whole sources, measured before rounding, GCST005811 takes 0.585 bytes a cell as a
dictionary and 1.047 as `float32`, and GCST90012007 1.792 and 2.504.

`benchmarks/measure_dense_n_encoding.py` measures it, and with `--pick` chooses the
eight; its output is `docs/benchmark-output/opengwasdb_585_dense_n_encoding.json`, and
`benchmarks/README.md` gives the commands. The prevalence table was counted once, over
every source, by scripts kept with #585's report (`reports/585-evidence/`:
`prevalence.py`, `prevalence_other.py`, `ambiguous.py`, and for GWAS-VCF
`vcf_ss_prevalence.py`).

## Considered options

- **A threshold below which N counts as constant** (the epic's "near-constant", fewer
  than 1% of rows more than 5% off the median). Rejected by the owner: storage would be
  lossy for 248 Analyses of OGS-00011, with a threshold to defend.
- **A grid over every Analysis.** 3,317 columns in OGS-00011 where 926 hold an N that
  varies: each constant Analysis's column one value repeated, and each Analysis without
  an N a column of missing codes.
- **Reusing `encoding.n`.** Its `float16`-SE rule is the Ragged plane's and would forbid a
  Dense component a residual SE plan. (Amended 12 Dec 2026: #586 lifted that rule; `n`
  still declares a plane, not a grid's column map, decision 2.)
- **Dictionary codes.** 10.8% smaller, below the 25% bar, and a second code path for
  every reader.
- **Storing a non-whole N as `float32`.** 11% more bytes than `uint32`, and a query
  presents N as an observed count.

## Consequences

- A 0.4.0 Dense Store's `analyses.tsv` `sample_size_scope` now says, for every
  Analysis, which have a per-variant N. A Store built from sources with no N column is
  unchanged apart from that column, which reads `analysis_level` where it was blank.
- A reader that does not know `n_grid` (ogquery at 0f60794, checked) opens such a release
  and reads every association as before, without the N.
- The `n` array name is the Dense root's; the Ragged plane's is `ragged/n`. The role
  table maps each.
- Validation checks the grid against its declaration and `analyses.tsv` in both
  directions, every code, and that a cell where its Analysis has no association holds
  the missing code (`dense_sample_size.*`, spec §20.0). An `n` array nothing declares
  stays `encoding.n`'s fault.
- ADR 0067's "Dense and Hybrid carry no `n`" no longer holds for Dense, nor, from #586,
  for a Hybrid; its banner says so.
- A 0.4.0 Hybrid (#586) keeps an Analysis's N in both components, judged once over both
  (`judge_sample_sizes` in `opengwasdb.model.sample_size`, which `build-dense*` call
  too): an Analysis whose Dense N is one figure and whose Overflow N another varies. Its
  Dense Component declares `encoding.n_grid` and no `n`; its root, the Ragged Overflow,
  declares `encoding.n` and no `n_grid`; both or neither, which `hybrid.plan` checks.
  `provenance.sample_size` is the root's, over both. Each row's N goes through Pass 2's
  spills and the off-reference fold beside its z and SE, the fold keeping a collapsed
  key's first row's. A 0.4.0 build's CPRA routing places every source site in Pass 1
  and folds nothing; a build routed by a Variant Reference alone folds, and its judge
  sees the folded rows' N, so it refuses an Analysis whose N varies only there (decision
  9) rather than publish it as holding none. Every `n` plane, a Hybrid's Overflow's and
  a Ragged release's, built, completed or repaired in place, is written by one function,
  `write_sample_size_plane` (`layouts/ragged/zarr_csr.py`), which takes only valid
  `uint32` codes and refuses a float N or the code 0.
- Splice and Increment carry N (#587, amending this consequence, which had them refuse
  a release keeping it): an Increment keeps its own Analyses' N, built and completed as
  any Hybrid, and a splice carries each kept and added `variant_level` Analysis's grid
  column and Overflow segment, proving them against their sources (ADR 0112 §4).
- A 0.4.0 `build-ragged-ssf` release (#586) keeps the same N in its `n` plane, by the
  same judge, on each Analysis's stored rows after Admission, the lift and duplicate
  collapse (a collapsed site keeps its first row's N); its plan declares `encoding.n`
  only where an Analysis is flagged, and adds it to the plan the SEs decided. Its
  `sample_size_column_exclusion_reason` stops the reader reading an N column, as the
  Dense and Hybrid builders' does.
- An `n` plane or grid no longer decides how SE is coded (ADR 0067 §4 lifted): a Hybrid
  keeping N keeps its `int8_residual` SE, as do OGS-00032 and -33 when rebuilt.
- A `build-dense-vcf` Store from sources without `SS` is byte-identical to one built
  before this change, apart from `analyses.tsv`'s `sample_size_scope` (and its cells in
  `overview.html`), which reads `analysis_level` where it was blank (checked once against
  a8238108, `reports/585-evidence/seam5_vcf_byte_identity.out`).
- Every Dense grid is written by one function, `write_dense_grid`
  (`layouts/dense/sample_size.py`), a shard row (100,000 rows) at a time, from one column
  per flagged Analysis held in memory or a `numpy.memmap`. Of the columns it holds one
  band of codes at a time, 4 bytes a cell (400 kB a column), and reads a memmap column a
  band at a time, nothing around it, dropping each band from the page cache once written,
  so a repair on a host serving Stores holds a band, not the grid, and does not evict
  their cache (#586, for #588's OGS-00011 repair: about 45 GB of grid). A build still
  holds its columns in memory, 4 bytes a cell (8 for `build-dense-vcf`'s floats).
- A 0.4.0 release built before this ADR gets its N without a rebuild:
  `opengwasdb repair-sample-sizes` reads only the sources whose N vary, proves each row
  against its stored cell, and swaps in a new release (#588, ADR 0118).
- `complete-dense` and `complete-hybrid` carry N (#587, amending this ADR's first
  consequence, which had them refuse a source keeping it): each `variant_level`
  Analysis's tags are fitted and scored at their stored N (ADR 0116 decision 3), and the
  completed release keeps the grid and the Overflow's plane, the missing code at every
  imputed cell (spec §12.2).
