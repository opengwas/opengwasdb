# Package version and Store format compatibility

**The package version and a Store Release's `format_version` are different
things and move independently.** A Store records the `format_version` it was
written against; the package records which formats it can read and write. A
package release may move neither, one, or both numbers.

| package | writes `format_version` | reads |
|---|---|---|
| 0.2.0 | 0.1 | 0.1 |
| 0.3.0 to 0.8.0 (every merge to `main` is a version) | 0.2.0 from every builder and the converter | 0.1.0, 0.2.0 |
| the release #430 merges as (0.9.0, from 0.8.0 and a `breaking` fragment) | each release the lowest version its features use: 0.2.1 for a Ragged release carrying `regions.tsv`, 0.2.0 for every other, the converter's output included | 0.1.0, 0.2.0, 0.2.1 |
| the release #307's integration branch merges as (0.10.0), to 0.12.0 | 0.2.2 from every builder and from completion, with or without `regions.tsv`, since every build spells an indel reference first (#381); 0.2.0 from the converter | 0.1.0, 0.2.0, 0.2.1, 0.2.2 |
| the release epic #347's second run merges as (after 0.12.0, a `changed` fragment) | 0.2.3 from every builder and from completion, a 0.2.2 source's completion included, since each records `n_missing_se_out_of_range` (#338, ADR 0068); 0.2.0 from the converter, which refuses a source holding an SE above 65,504 | 0.1.0, 0.2.0, 0.2.1, 0.2.2, 0.2.3 |
| the release epic #450 merges as (after 0.16.1, `breaking` fragments) | 0.3.0 from every builder and from completion, a 0.2.2 or 0.2.3 source's completion included, and from `ogdb rewrite-release` of a 0.2.3 release (#467-#472, ADR 0105, ADR 0102); 0.2.0 from the converter | 0.1.0, 0.2.0, 0.2.1, 0.2.2, 0.2.3, 0.3.0 |
| the release epic #525 merges as (#517 and #524) | `build-dense`, `build-dense-vcf`, `build-hybrid`, `build-ragged-ssf` and `build-ragged-besd` write 0.4.0 with both `--byte-genome` and `--dbsnp`. `complete-dense`, `complete-hybrid` and `complete-ragged` write 0.4.0 from a 0.4.0 source using its verified Byte Genome and derived dbSNP table (§21.4, ADRs 0110 and 0111). Dense and Ragged resume reopen their recorded inputs. The builders and completion of supported older sources still write 0.3.0 without reference flags, as does `ogdb rewrite-release`. The converter writes 0.2.0 | 0.1.0, 0.2.0, 0.2.1, 0.2.2, 0.2.3, 0.3.0, 0.4.0 (through ogquery's 0.4.0 reader) |
| the release epic #508 merges as (issues #522 and #508, ADR 0112) | 0.3.1 at a 0.3-series Hybrid root, which carries its collision record, from `build-hybrid`, `complete-hybrid` and `splice-release`; 0.3.0 for its nested Dense Component, for every other 0.3-series release and from `ogdb rewrite-release`; 0.4.0 as the release epic #525 writes it, a 0.4.0 Hybrid splice included; 0.2.0 from the converter | 0.1.0, 0.2.0, 0.2.1, 0.2.2, 0.2.3, 0.3.0, 0.3.1, 0.4.0 |
| the release epic #556 merges as (ADR 0116) | as epic #508's row, except that a 0.4.0 Reference-Completed component holds `r2_pred`, a `uint8` score per cell, in place of the `imputed` mask (spec §15.1). 0.3-series completion still writes `imputed` | as epic #508's row. A 0.4.0 Reference-Completed component carrying `imputed`, or carrying no `r2_pred`, is refused; none was published |

**A 0.4.0 Store records the dbSNP table it was named from** (`provenance.dbsnp.table`,
spec §4.0), and that table's own `format_version` moves apart from the Store's. Since
#541 (ADR 0110 §1) this engine opens a version-2 table alone: version 1
(`cpra-rsids-v3`) withheld a disputed CPRA, and version 2 names it by its lowest rsid.

| Store records `provenance.dbsnp.table.format_version` | read, query, `validate` | complete, splice, Increment | build |
|---|---|---|---|
| 1 (built before #541) | yes, through ogquery 0.11 (`DBSNP_TABLE_VERSIONS`) and the `manifest.dbsnp` rule | refused: each opens its `--dbsnp` table, version 2, and requires the source to record that same table; rebuild the source against it | — |
| 2 | yes | yes, with the table the source records | every 0.4.0 builder writes it |

The engine advertises 0.4.0 at `opengwasdb.store.open.CURRENT_FORMAT_VERSION`
for the Stores runtime pin. The supported 0.4.0 workflow requires the paired
Byte Genome and derived dbSNP inputs and an Observed-Only 0.4.0 completion
parent. Standalone commands retain their existing feature-based format stamps.
The legacy rewrite still targets 0.3.0.

`extract-observed` (ADR 0126) takes a Reference-Completed 0.4.0 Dense or Hybrid release
and writes an Observed-Only release of 0.4.0. It adds the optional
`provenance.extracted_from`, which needs no newer reader.

`splice-release --drop` and `--add` (ADR 0112) take a Reference-Completed Hybrid
of the 0.3 series or of 0.4.0 and write a release of the same series; an Increment
must be of its SOURCE's series. For a 0.4.0 SOURCE, the write and `--prove-only` take
its verified `--byte-genome` and `--dbsnp` with its recorded Clumping and Indexed
Variant Subset inputs, and an add supplies a native 0.4.0 Increment and the same
`--source-record` used to build it. The new Release retains format 0.4.0, joins dbSNP
on the resulting CPRA axis, and records the Increment's content fingerprint in its
lineage. When the splice keeps every SOURCE Analysis, both manifests carry the sum of
the two builds' Admission totals.

They also take a Reference-Completed Dense release of 0.4.0 (ADR 0125), never of an earlier
format, and write 0.4.0. Its Variant Axis files are carried byte for byte, dbSNP names included.
The rule `side_tables.eaf_baseline`, new with it, judges every release and moves no format: a
cell it fails already read as having no frequency.

Dense 0.4.0 completion reuses format 10 block checkpoints after verifying the
source identity, Byte Genome sequence digest and LD Reference Panel digest.
Older CPRA checkpoints require a fresh completion, and the refusal names the
format found. The 0.3 series uses format 5 block checkpoints. Both moved last with
#599, which keys each fill by its block row and holds the block's ALIDs once (a
fill went from 77 bytes to 17); a format-9 or format-4 checkpoint is refused. Both formats moved
with #557 (ADR 0116), because every fill now carries its `r2_pred` code: a format-5
or format-3 checkpoint holds none, so it is refused rather than read with a
made-up code. The CPRA format moved again, to 7, with #579: a format-6 checkpoint's
fills were scored on the block's 95% eigensystem, not on the components the fit kept,
and a release mixing the two would hold scores that mean different things. A 0.4.0
completed release scored on the fit's components records
`provenance.completion.r2_pred_basis: "fit_components"`; one without the key was
scored on the 95% basis. It moved to 8 with #587: a format-7 checkpoint's fills were
fitted at `reference_n` for every tag, where a `variant_level` Analysis of a Dense release
or Hybrid Dense Component is now fitted at each tag's N, and its rows record no
`n_observed` or `r2_pred_scoring`. It moved to 9 with #587's follow-up (14 December): an
Analysis that keeps per-variant N is now fitted, scored and scaled at the largest N it
stores, where a format-8 checkpoint's fills of it are at its `sample_size`. None of these
moves `format_version`: the array and
its codes are read the same way, and a table without the two audit columns is still read.

**Epic #556 replaces a 0.4.0 Reference-Completed component's `imputed` mask with
`r2_pred`, and `format_version` stays 0.4.0** (owner ruling 6, 6 December 2026;
ADR 0116). `r2_pred` is `uint8` with fill value 255: 1 to 254 is an imputed cell's
coded score, and 255 is every other cell (spec §15.1). A 0.4.0 query of such a
release adds `r2_pred` and `effective_n` (spec §19). **A 0.4.0 Reference-Completed
`imputed` was never published.** Every 0.4.0 Store under `/data/opengwasdb/stores-0.4.0`
was Observed-Only when the change was made, checked on 6 December 2026. So a 0.4.0
Reference-Completed component carrying `imputed`, or carrying no `r2_pred`, is refused
on opening, and no reader reads 0.4.0 both ways. 0.3-series releases keep `imputed`,
read and written as before. An Observed-Only 0.4.0 release holds neither array and is
unchanged.

**#585 adds an optional per-variant sample-size grid to a 0.4.0 Dense component, and
`format_version` stays 0.4.0** (owner ruling, 11 December 2026; ADR 0117; spec §6a, §8).
`data.zarr/n` is `uint32`, one column per Analysis whose stored N vary, declared by
`encoding.n_grid`; a component whose Analyses each have one N declares no `n_grid` and is
unchanged, apart from `analyses.tsv`'s `sample_size_scope`, which a 0.4.0 `build-dense`
or `build-dense-vcf` now writes (`analysis_level`) where it left it blank; a 0.3-series build writes it as
before. A reader that does not know `n_grid`, such as ogquery at 0f60794 and v0.16.0
(checked), opens such a release and reads every
association as before, without the N. OGS-00009, OGS-00012 and OGS-00017 were published
at 0.4.0 on 12 December 2026, before the grid: they carry no `n_grid` and no `n` array,
and their `sample_size_scope` is the build manifest's `analysis_level` for every Analysis.
They remain valid, since `dense_sample_size.scope` refuses only a `variant_level`
Analysis without a column of a grid, and the other grid rules judge a grid that is there
(OGS-00012 at head: `dense_sample_size.*` and `encoding.n` pass). Readers read them as
before.

**#586 lets a 0.4.0 Hybrid keep the same N, in both its components, and
`format_version` stays 0.4.0** (ADR 0117; spec §6a, §8). Its Dense Component carries the
`n_grid` above for its panel rows; its root, the Ragged Overflow, an `n` plane for its
Overflow rows, declared by `encoding.n`, beside whatever SE plan the release measured
(ADR 0067 §4's `float16` rule lifted). A Hybrid whose Analyses each have one N carries
neither and is unchanged, apart from `analyses.tsv`'s `sample_size_scope`, which a 0.4.0
`build-hybrid` now writes (`analysis_level`) where it left it blank. A reader before
the lift (ogquery before opengwas/opengwasdb#586's 7658f09) refuses an `encoding` block
that declares `n` beside `int8_residual` SE, so it refuses such a Hybrid rather than
misreading it; one that knows the lift reads every association, and the Overflow's N.
A 0.4.0 `build-ragged-ssf` release keeps the same N in its `n` plane, which every Ragged
reader already knows; its `analyses.tsv` likewise reads `analysis_level` where it was
blank.

**#568 adds `observed_maf_floor` to a 0.4.0 Observed-Only release's `analyses.tsv`, and
`format_version` stays 0.4.0** (spec §7a, §21.1). The column records each Analysis's
Observed MAF Floor, derived at build time from the frequencies the release stores, so a
completion reads it instead of passing over every frequency first. It is derived and
rebuildable: a 0.4.0 release built before #568 has none, and its completion derives the
same floors. An earlier package, or the pinned ogquery, reads such a release as before and
shows the column as one more field: `analyses_table()` returns every `analyses.tsv` column,
so it does not ignore it. No association value it reads changes, and for a correct floor
its completion, which derives the floors from the stored frequencies, writes the same
release. A completed release does not carry the column; `validate` fails one that does,
and holds its `completion_observed_maf_floor` to its observed frequencies (spec §12.2).

**Reading a 0.4.0 Reference-Completed release needs the score-aware ogquery**: the
ogquery release carrying opengwas/ogquery#35, which reads `r2_pred`, answers
`r2_pred` and `effective_n`, and refuses a 0.4.0 Reference-Completed component that
carries `imputed` or no `r2_pred`. An earlier ogquery does not read `r2_pred`, so it
is not a reader of such a release. An Observed-Only 0.4.0 release and every 0.3-series
release read as before with either.
From ogquery 0.18 (#597, opengwas/ogquery#66), an imputed row's `effective_n` scales
`completion_reference_n`. A release completed before #587, or any release without that
column, does not say which reference N its completion used: the Analysis's `sample_size`
or, since 14 December 2026, its largest stored N. The reader uses `sample_size` only where
the two rules agree. That is where the release keeps no per-variant N, or where the
Analysis is `analysis_level`. A query that returns imputed rows of an Analysis that keeps
per-variant N in such a release is refused with `MissingSampleSize`, naming the Analysis.
The same query in Observed-Only Query mode (`observed_only`) still answers, as do imputed
rows of the Analyses the two rules agree on. A recorded value that is blank, cut short or
wrongly spelt is refused too (spec §8).

The two `format_version` values in that table are different formats despite
reading alike: `0.1` is the pre-release format 0.2.0 wrote, and `0.1.0` is the
reset (#143, ADR 0041). Nothing supported reads `0.1`, and the shapes cannot be
confused by a reader — only by a person reading this table, which is why it
says so here.

`0.3.0` is the first version tagged from `main`. A cut dated 2026-09-12 was
also called `0.3.0` in `pyproject.toml` and `CHANGELOG.md` but was never
tagged, so no release carried it and it has no row; the entries it holds ship
in the tagged `0.3.0`, which writes and reads format `0.2.0`.

The `0.3.0` row is the state #247 leaves: every builder writes 0.2.0 (Zarr v3
with sharding, the shapes ADR 0058 decided) and the converter writes the same
format from a 0.1.0 source, so a build and a conversion of the same release
carry the same layout. `0.1.0` (Zarr v2) stays readable; a 0.1.0 source is no
longer writable, which is why completion refuses it and names the converter.
Deleting the v2 reader is a later decision (ADR 0057).

**#381 moves `format_version` to 0.2.2 (ADR 0079).** An indel's ALID spells its
reference allele first, so a deletion is `1:827587:GGGGCC:G` where 0.2.0 and
0.2.1 spelt it like the insertion, `1:827587:G:GGGGCC`, and its statistic is
signed for the reference allele; SNVs, substitutions and insertions keep their
spelling. #381 took 0.2.1 on #307's integration branch, but #430 released 0.2.1
first, in package 0.9.0, for a Ragged release carrying `regions.tsv`; a released
format keeps its meaning, so #381 is 0.2.2, the next unused version (the
orchestrator's ruling of 11 Nov, ADR 0079's note). On #430's scheme a release is
stamped the lowest version its features use, and every build of this package
spells its indels reference first, so every build and every completion writes
0.2.2, with or without `regions.tsv`. The arrays and encodings are 0.2.0's, so it
is the compatible remainder: a package that knows only 0.2.0 or 0.2.1 (0.9.0
included) reads a 0.2.2 Store's data as written and warns that it is newer. It
must not complete one, and does not: 0.2.2 is not a format it writes, and
completing it would spell the panel's indels sorted beside the Store's own
deletions. **Package 0.9.0's `validate` fails every 0.2.2 Store**, with one error
from its stamp rule, which knows no 0.2.2: `release is stamped 0.2.2, but a
release carrying no region table is 0.2.0`, or `… carrying regions.tsv is 0.2.1`
for a Store with the table (measured on three Stores this package built). The fix
is to upgrade the package, not to re-stamp the Store: re-stamped, it passes 0.9.0's
`validate`, 0.9.0 completes it with its panel's indels sorted beside the Store's
reference-first deletions, and this package reads the result as a 0.2.1 Store,
whose indel spelling `variant_table.indel_order` does not judge. This package does
not repeat that for a later version: it reads a Store newer than 0.2.2 with the
same newer-remainder warning, and its `manifest.format_stamp` warns that the
package must be upgraded instead of judging the stamp. A 0.2.0 or
0.2.1 Store is read and validated as before and never rewritten. Five rules are
gated at 0.2.2, the first format this package's builders write, by one test of
the stamp: `variant_table.indel_order` does not judge an earlier Store, and
`variant_table.lifted_contig`, `variant_table.assembly_gap` (#410),
`associations.z_plausible` (#510) and the exact-SE share rule,
`side_tables.se_exceptions_rounded`, report what they find on it as a warning
rather than an error. This package refuses to
complete it (rebuild it, then complete), and spells a source's indels sorted
when it checks source fidelity against it. The converter writes 0.2.0 from a
0.1.0 Store, whose indels it cannot re-spell. #338's reference branch also used
0.2.1; it landed after #381 and took 0.2.3 (below). A Reference-Completed 0.2.2
release also records, in `provenance.completion.panel_indels`, how its panel's
indels took their reference; a package that does not know the key reads it as
any other provenance.

**#298 renames one manifest value without moving `format_version`, under spec
§21.0.** A release written since it says `association_coverage: gwas` where an
earlier build said `full`; the two spell one fact, every release built before it
stays readable (`full` is read as `gwas`), and no array, encoding or required
entry changes. Before format `1.0`, a change confined to a manifest vocabulary
is applied by editing the existing Stores' metadata in place — here, a sweep in
`opengwasdb-stores` — and does not move the version, so this is a pre-release
rule rather than a reading of §21.1. It costs the other direction: a package
built *before* #298 does not know `gwas` and refuses such a release by name, and
that refusal is the accepted price of one vocabulary across the three
repositories and the published Stores (spec §21.0, §21.2; ADR 0064 §5).

The `full` read is **transitional** (ADR 0064 §5a): it stays until no published
Store says `full` and no supported pin writes it, and is then removed.

**#302 adds an optional plane without moving `format_version` or the
`encoding` block's `version`.** A release without per-association sample sizes
declares no `encoding.n` and is byte-identical to one written before; one with
them carries `ragged/n` and `ragged/by_variant/n`. A package built before #302
reads the latter as it always read a Ragged release, without `n`, but its
validator refuses `ragged/by_variant/n` as an unregistered array (ADR 0067).

**#301 adds a provenance key without moving `format_version`.** A Ragged
completion whose SE is `int8_residual` records each Analysis's SE exception
share in `provenance.completion.se_exceptions` (ADR 0078). No array or
encoding changes: the completed planes are coded against the source's own
`se_coefficients`, which every reader already decodes, and a package built
before #301 reads the new key as it reads any other provenance.

**#430 adds format 0.2.1, stamped only on a release that uses it.** A Ragged
release built with `build-ragged-ssf --regions` carries `regions.tsv`, the region
table its build recorded (spec §1, §17), and declares it in `manifest.json` as
`"regions": {"path": "regions.tsv", "sha256": …}` (§2), which is how a reader
finds it (§21.2). §21.1 makes such an addition compatible, a patch move, and the
owner decided on 2026-11-11 that a build stamps each release the lowest version
whose features it uses (§21.3, amending ADR 0038 §3): 0.2.1 is 0.2.0 plus that
file, so in package 0.9.0 a release carrying it was 0.2.1 and every other release,
Dense, Hybrid, Ragged without a table and every converted one, was 0.2.0, byte for
byte as before. 0.9.0's completion kept its source's version, and 0.9.0 completed,
and added the variant index to, 0.2.0 and 0.2.1 releases alike. This package keeps
the rule, but every release it builds or completes spells its indels reference
first, so it writes 0.2.2 (#381, above); it still adds the variant index to a 0.2.0
or 0.2.1 release, and completes only a 0.2.2 one.

What an earlier package does with a 0.2.1 release, measured on OGS-00007 rebuilt
with its table (0.7.4, and 0.8.0 at `d12c8c4`): it reads it, logging that 0.2.1 is
a newer compatible version than it knows; it ignores the `regions` entry; its
`validate` refuses `regions.tsv` as an unexpected store entry; and its
`complete-ragged` refuses the release, whose format it reads but cannot write
(ADR 0038 §4), so neither completes it outside its regions nor drops its table.
0.8.0 refuses it sooner without `--regions`, its coverage being `cis_and_signals`.
Stamped 0.2.0, the same Store was completed by both: 0.7.4 by the old rule, whole
LD blocks (101,308 imputed cells where the regions give 18,352), and 0.8.0 inside
the same regions when given `--regions`, each writing neither the file nor the
entry. The patch move is what stops that.

**#338 moves `format_version` to 0.2.3 (ADR 0068).** An association whose SE is
above 65,504, the largest a `float16` plane holds, is no longer stored as `+inf`
(or, below 65,520, as a finite 65,504) beside a finite z: every builder and every
completion leaves it out, z and SE together, under every plan, and `analyses.tsv`
counts it per Analysis in the new store-only column `n_missing_se_out_of_range`,
required on every row from 0.2.3 and optional below it, where absent or blank means
unknown, never 0. A Hybrid root counts both components and its Dense Component its
own. 0.2.3 is 0.2.2 with the count, so every build and every completion writes it --
a completion of a 0.2.2 source is stamped 0.2.3, carrying its source's features and
adding the count, and records what it left out in
`provenance.completion.se_out_of_range`. The converter still writes 0.2.0 and
carries no count; it refuses a 0.1.0 source holding such an SE, naming each
Analysis, rather than copy it. A 0.2.2 Store reads and completes without a warning.
A package that knows only 0.2.2 (0.12.0 and earlier) reads a 0.2.3 Store's data as
written, ignores the column and warns that the Store is newer; its completion
refuses it. Package 0.9.0's `validate` fails a 0.2.3 Store on its stamp rule, as it
fails a 0.2.2 one, and 0.10.0 to 0.12.0 warn that the package must be upgraded: the
fix is again to upgrade, not to re-stamp. This package's `validate` keeps #337's
warning for a Store before 0.2.3 holding `+inf` -- OGS-00011 holds 8 such cells
until opengwasdb-stores#403 -- and fails a 0.2.3 Store holding any SE above 65,504.

**#467 starts format 0.3.0, a new series (ADR 0105, ADR 0041).** #467-#472 ship in
one package release, so 0.3.0 is one format version with one backfill. A 0.3.0 release indexes its ALIDs with a
variable-length sidecar, `variant_alid_utf8.npy`, `variant_alid_offsets.npy`,
`variant_alid_keys.npy` and `variant_alid_order.npy` (spec §4), which holds every
ALID however long, where the 0.2 series' fixed-width `variant_alid_bytes.npy` /
`variant_alid_rows.npy` left out each ALID over 32 bytes (115,043 on OGS-00010) and
a reader found those by scanning the Variant Table. 0.3.0 keeps every 0.2.3 feature.
Every build and completion writes it. A package without the 0.3 series refuses a
0.3.0 release by name (`… declares format_version='0.3.0', a release series this
build does not implement; readable series: ['0.1', '0.2']`), because it would find no
ALID index it knows; this package reads 0.2 releases' fixed-width pair as before. An
existing 0.2.3 release reaches 0.3.0 by `ogdb rewrite-release SOURCE DESTINATION`,
which derives a new release and proves before publishing that it answers every
question of a fixed set exactly as its source did (spec §21.4). A release before
0.2.3 is not rewritten: it lacks 0.2.3's features, which no rewrite can add, so it is
rebuilt. No hosted Store is rewritten either: every Store is
rebuilt from source at 0.3.0 (the owner, 23 Nov 2026; opengwas/opengwasdb-stores#498),
and the rewrite is the proof, on fixture and small releases, that each format step
changes no answer. A 0.2.4 Store is still newer than this package writes in its series, and
its stamp is not judged.

**#468 adds the position sidecar to 0.3.0 (ADR 0105 §6)**: `variant_position.npy`, `variant_position_chromosomes.npy` and
`variant_position_chromosome_offsets.npy` (spec §4). A 0.3.0 release answers
`range_phewas` from them by binary search, without tabix or pysam; a 0.2 release
answers by tabix as before. A 0.3.0 release without them is refused by name.

**#469 takes the Variant Table off 0.3.0's read path (ADR 0105 §7).** A 0.3.0 release no longer carries `variant_offsets.npy`, and its
queries never read `variants.tsv.gz`: the sidecars answer `variants_table()` and a
resolved row's rsID. A 0.3.0 release carrying the offsets fails `envelope.closed`. A 0.2
release is read as before.

**#470 adds the `source_alid` sidecar to 0.3.0 (ADR 0105 §8)**: `variant_source_alid_state.npy`, `variant_source_alid_utf8.npy` and
`variant_source_alid_offsets.npy` (spec §4): each row's state (none, its own ALID, or
another), and the pre-liftover ALID of each lifted row. A 0.3.0 release's `variants_table()`, resolved
rows with variant info and record methods give `source_alid` from them; a 0.2 release
gives it from its table, as `variants_table()` and resolved rows now do on every format.
A 0.3.0 release without them is refused by name (`MissingSourceAlidSidecar`).

**#471 drops from 0.3.0 what nothing read, or only the validator read and recomputes
(ADR 0102).** `index.sqlite` holds only `completion_quality`, so an Observed-Only 0.3.0
release, and a Hybrid's outer release, carries none; its `metadata` table and
`variant_aliases` are gone, and the Top-Hit tiers store `z` but not `abs_z` or `p_value`.
This package's Store Reader never opens a 0.3.0 release's `index.sqlite`, and an rsID its
rsID index lacks is a miss. A 0.2 release keeps all of them and is read as before, its
`variant_aliases` fallback included; rebuilding its Top-Hit Index keeps its tiers' `abs_z`
and `p_value`. `ogdb rewrite-release` drops them from a 0.2.3 source. A 0.3.0 release
carrying them fails `validate` (`envelope.closed`, `top_hits.arrays`).

**#472 drops a 0.3.0 Hybrid Dense Component's copy of the shared variants and Analyses
(ADR 0102 §4).** `dense/` holds `manifest.json`, `data.zarr/`, `dense_to_shared.npy` and,
Reference-Completed, `index.sqlite`; its Variant Table and `.tbi`, ALID, position and
rsID indexes, `analyses.tsv` and `overview.html` are gone, and a 0.3.0 Dense Component
carrying any of them fails `envelope.closed`. Every query, on every format, reads the
Dense Component's variants through the shared Variant Axis and `dense_to_shared.npy`,
and its Analyses from the Hybrid's `analyses.tsv` (spec §16). `VariantAxis(<hybrid>/dense)`
on a 0.3.0 release raises `DenseComponentSharesAxis`. A 0.2 Hybrid keeps its copy, which
the validator and completion still read. `ogdb rewrite-release` drops the copy from a 0.2.3
source and refuses one whose `dense_to_shared.npy` does not name each Dense row's shared row.

**#417 adds the Clumps of the 5e-8 tier to format 0.3.0 without moving it (ADR 0106 §9,
spec §21.1).** A release clumped by #418's step carries `top_hits/p_5e_08/clumps/default/` in
each component with a 5e-8 tier. It declares them in `manifest.json` as `"clumps": {"tier":
"p_5e_08", "configuration": "default"}` and has two more `analyses.tsv` columns, `n_loci_5e8`
and `n_unclumped_5e8` (spec §2, §7a, §18.1). The table above is unchanged: no package writes
or reads a different version for them, and a clumped and an unclumped release are both 0.3.0.

At #417 the step supports 0.3.0 releases and refuses other formats by name. No 0.2 or 0.1.0
release carries Clumps, and none is converted to gain them. #420 adds them in place to the
registered Stores once opengwas/opengwasdb-stores#498 has rebuilt them at 0.3.0 (the owner,
25 Nov 2026) and once a query reads the Clumps, #419's Top-Hit Query (spec §1.1, ADR 0106 §11),
keeping each `release_id` and `format_version` (spec §21.4).

What a package that knows 0.3.0 and nothing of the Clumps, such as the release epic #450 merges as,
does with a clumped 0.3.0 release was measured on main's fixtures on 25 Nov 2026 (ADR 0106 §9):
- it reads every association and column it knew, identically, and ignores the entry and the
  two columns;
- its `validate` fails no rule it did not fail without them, because the closed envelope judges
  only top-level entries and the Top-Hit rules only the tier arrays they name;
- its completion writes a 0.3.0 release without the group, the entry or the columns, which
  validates clean, and the Store Release Build clumps it again.

Nothing is misread or half-carried. That is why this is not a patch move, unlike #430's 0.2.1.

**#519 adds `ld_stores_y` to the `clumps` attribute, and `format_version` does not move (spec
§18.1, ADR 0109 decision 5).** The step always writes it, each ancestry's Y Store by identity,
`{}` when none was given; it is optional when read, so the 15 Stores clumped before #519, which
lack it, stay valid. What package 0.28.0, which knows nothing of it, does with a Store clumped
with a Y Store was measured on this package's fixture (a Dense release of X and Y rows clumped
with a males-only Genotype Store as its Y Store, #519 round 8):
- its clumps rules without `--ld-store` pass: the key is ignored;
- its `validate --ld-store` fails `clumps.reclump` ("lead and r differ from a re-clump"): it
  re-clumps the Y rows against the LD Store alone, which holds no Y, and finds them changed.

The fix is to upgrade the package and give `validate --ld-store-y` the Y Store the group
records. A Store clumped with no Y Store (`ld_stores_y` `{}`) clumps its Y rows absent either
way.

**#519, part 2, adds `ld_stores_mt` the same way, and `format_version` does not move.** The
step always writes it, each ancestry's MT Store by identity, `{}` when none was given; it is
optional when read. What package 0.29.0, which knows `ld_stores_y` and nothing of
`ld_stores_mt`, does with a Store clumped with an MT Store was measured on 29 Nov 2026 (a Dense
release of 30 X and 30 MT rows, clumped against an X LD Store with an MT LD Store of both sexes
as its MT Store; `fffc46a5`):
- its clumps rules without `--ld-store` pass: the key is ignored;
- its `validate --ld-store` fails `clumps.reclump` ("a: lead and r differ from a re-clump"): it
  re-clumps the MT rows against the LD Store alone and finds them changed.

The fix is the same: upgrade, and give `validate --ld-store-mt` the MT Store the group records;
the package at this change passes that Store with `--ld-store` and `--ld-store-mt`. A Store
clumped with no MT Store clumps its MT rows absent either way, but only because no LD Store
holds MT: all six under `/data/opengwasdb/ld-stores/` hold chromosomes 1–22 alone (verified 29
November 2026). 0.29.0 would clump the MT rows of an LD Store holding MT; this package refuses
such an `--ld-store`, naming `--ld-store-mt`.

**#519, part 2, also adds two LD Store provenance records, and the LD Store `format_version` does
not move:** a borrowed PC Check's `adjustment.pc_check_from` (ld-store §7), and a joined Store's
merged `source.description` (`joined_onto`, `far_bp_by_chromosome` with X) and `source.sha256`
(`variants:X` beside the autosomes' pins). What package 0.29.0 (`45053133`) does with them was
measured on 29 Nov 2026, with `opengwasdb ld validate --threads 4` from its tree:
- the real EUR Y Store borrowing a chr22 main Store's check (`scratch/519-mt/r2/eur-y.store`):
  all 31 rules ok, exit 0;
- a joined fixture Store (the Pan-UKB fixture's chromosomes 1 and 2 with an X import joined onto
  them, `tests/ld/test_import_join.py`): all 31 rules ok, exit 0.

The #529 package reports the same on both. 0.29.0 ignores
`pc_check_from`, and reads `source.description` as the string it is. It does not check
`pc_check_from`'s shape, so a malformed borrowed record passes it, and only this package's
`provenance.complete` reports it.

**#566 stores the Clumps at kb 8,000 and adds `unassigned_as` to the `clumps` attribute, and
`format_version` does not move (spec §18.1, ADR 0106 as amended 7 Dec 2026).** A release
clumped before #566 records kb 10,000 and no `unassigned_as`; this package still validates it,
at the window it records, and reads the missing key as null. What package v0.34.2 (`bd4796b3`), which
knows only kb 10,000, does with releases this package clumped was measured on 7 Dec 2026, on the
Clumps fixture's Reference-Completed Dense release (`tests/clump_stores.py`) clumped against the
Test Panel's LD Store:
- clumped without `--unassigned-ancestry`: `validate` fails `clumps.structure` ("the clumps
  attribute's kb is 8000, not 10000"), with and without `--ld-store`;
- clumped with `--unassigned-ancestry EUR`: it also fails `clumps.ancestry` ("c: assigned_ancestry
  '' has no LD Store, and rows not marked −4") and `clumps.counts`;
- in both, its Store Reader reads the Clumps (`read_clumps`): the extra key is ignored.

Nothing is misread: the older package refuses the new Clumps by name. The fix is to upgrade.
ogquery 0.12.0 reads the group too, since it requires only the keys it knows.

**#522 adds 0.3.1 for the Hybrid collision record** (owner ruling, 30 Nov 2026,
ADR 0112 §9). A Hybrid root declares `source_alid_collisions` and holds the sidecar
files beside its shared Variant Table. Its Dense Component retains 0.3.0. The builder
writes the record, completion carries it, and splice maintains it. A 0.3.0 Hybrid
without a record still validates and can receive a 0.3.1 Increment. A drop of such a
Hybrid keeps 0.3.0. Clumping accepts either implemented 0.3 stamp and preserves it.

The locked `ogquery` 0.10 reader reads 0.3.1 as a compatible remainder of the 0.3
series and warns that it is newer. Engine writers and validation recognise both 0.3
stamps. The Stores runtime probe, `opengwasdb.store.open.CURRENT_FORMAT_VERSION`, stays
0.4.0, the source-build format; the engine's writable-version list
(`opengwasdb.store.WRITTEN_FORMAT_VERSIONS`) adds 0.3.1. `opengwasdb info` reports the
actual stamp of each release.

## LD Stores and Genotype Stores

An LD Store's `format_version` is its own series (`docs/spec/ld-store.md` §13), as is a Genotype
Store's (`docs/spec/genotype-store.md`). Neither moves with a Store Release's. The two series
share the number 0.3.0 from #538 by coincidence: an LD Store of 0.3.0 and a Genotype Store of
0.3.0 are different formats, told apart by their root key.

| package | writes (LD Store / Genotype Store) | reads | joins a Store Release of |
|---|---|---|---|
| until epic #525's #462 | 0.2.0 / 0.1.0, keyed by sorted ALID, r for A1 | 0.1.0, 0.2.0 / 0.1.0 | 0.2.x to 0.3.x (0.2.2 on by translating indels, ADR 0106 §6) |
| from epic #525's #462 (the release epic #525 merges as) | 0.3.0 / 0.2.0, keyed by CPRA, r for ALT, with `cpra_normal_form` (ADR 0111) | 0.1.0, 0.2.0, 0.3.0 / 0.1.0, 0.2.0 | a sorted store: 0.2.x to 0.3.x; a CPRA store: 0.4.0 on its sequence. Any other pair is refused (`require_ld_joinable`, ADR 0108 §9) |
| from epic #526's #538 | 0.3.0 / 0.3.0: a Genotype Store of 0.3.0 holds the autosomes, X, Y and MT, each chromosome read from its own sample mask with its own n and t_far (ADR 0113). An LD Store is unchanged | 0.1.0, 0.2.0, 0.3.0 / 0.1.0, 0.2.0, 0.3.0 (through ogquery's 0.3.0 Genotype Store reader) | as above |

A package from #462 on cannot clump a 0.3 Store Release against an LD Store it builds, nor a 0.4.0
release against a published (sorted) one. Use a sorted LD Store with a 0.3 Store Release or a
CPRA LD Store with a 0.4.0 Store Release on the same sequence. The rule applies to every mapped
store, including Y and MT.

A CPRA Pan-UKB import can use `--join-onto` with a CPRA LD Store on the same Byte Genome
sequence. To extend the published sorted autosomes with a CPRA X import, first rebuild the
autosomes at LD Store format 0.3.0. The published autosomes remain readable in their own format.

## Keeping this page true

A pull request that moves `format_version`, or changes which formats the
package writes or reads, adds the row here in the same change — its changelog
fragment says so too, and `CONTRIBUTING.md` lists it in the checklist before a
merge. A compatibility table that lags the code is worse than none: it is how
someone builds a store in the wrong format and finds out at read time.
