# Benchmarks

Each script builds (or reuses) a store, runs timed queries, and writes its results
to `docs/benchmark-output/` as a JSON file.  The comparison Quarto document
(`docs/benchmark-output/opengwasdb_vs_besdq_comparison.qmd`) reads those JSON
files at render time — re-running a script and re-rendering the QMD is all that
is needed to reproduce or update the report.

---

## HM3 extraction in the generic benchmarks (#272)

Every generic benchmark built on the shared workload records an `hm3_extract`
object for each benchmarked Store: the selected Analysis's extraction through
the Store's **HM3 Indexed Variant Subset** (the conventional `hm3` name,
ADR 0061). The one seam that produces it is
`benchmarks._query_shapes.measure_hm3_extract(query, analysis_id,
store_path=…, reps=…)`; the five full-scale harnesses and
`benchmark_store_comparison.py` all call it, so the record below is the stable
contract the release-side report (`opengwas/opengwasdb-stores#212`) consumes.
HM3 is a *default derived artifact*, not a Store validity requirement, so a
Store without one must never fail a benchmark run. The object's `status` is one
of four values, and only `measured` carries a timing:

| `status` | meaning | fields beside `status`/`subset` |
|---|---|---|
| `measured` | the Store publishes a structurally valid `hm3` subset and it was read | `analysis_id`, `first_read_ms`, `median_ms`, `p95_ms`, `reps`, `result_count`, `warm_result_count`, and the subset's recorded counts and provenance (`subset_n_variants`, `subset_n_analyses`, `subset_requested_count`, `subset_resolved_count`, `subset_absent_count`, `subset_reference_assembly`, `subset_input_sha256`) |
| `missing` | the Store has a Dense Component (Dense or Hybrid) and publishes no subset named `hm3` | `detail` names the absent subset |
| `not_applicable` | the Store is Ragged-only; an Indexed Variant Subset is Dense-only (ADR 0061) | `detail` names the layout reason |
| `unsupported` | the Store publishes an `hm3` group whose *declared* schema or encoding is one this build cannot read (forward compatibility) | `detail` names the unsupported contract |

The three non-measured states are non-failing: they say *why* no measurement
exists rather than recording a zero, because absence and a zero-row extraction
are different facts. `result_count == 0` under `status: measured` is a real
result (the selected Analysis has no finite cells at the subset's variants),
never a stand-in for a missing index.

One failure class stays loud by design. A subset that is **present and
structurally valid** whose extraction then raises is a defect in a valid index;
the harness propagates the error rather than downgrading it to `missing`,
because a broken index reported as absent is a wrong answer that looks right.
The same applies to a present but damaged or stale group: it is surfaced, not
silently reported as absent. `unsupported` is reserved for the narrow case where
the group's own declared schema or encoding kind is unknown to this build.

The name `hm3` is the benchmark's only handle on the subset: it detects whether
a usable subset is published, not whether that subset was built from the
canonical HapMap3 GRCh38 list. Verifying the list is the maintained Reference
Resource's job (opengwas/opengwasdb-stores#208), so the benchmark needs no
HapMap3 ALID list of its own.

---

## Scripts

### `benchmark_reader_projection.py`

Measures the projection-aware tabular reader paths added in issue #179 against
the retained full-row parser that previously powered `stream_variants()`. For
one FinnGen R13 source and one GWAS-SSF source it records, under the same warm
operating-system cache condition:

1. decompression-only throughput;
2. projected `stream_variants()` throughput;
3. legacy full-row variant throughput;
4. `stream_associations()` throughput; and
5. peak RSS for each isolated workload.

The harness refuses to write an artifact if projected and legacy variant row
counts differ. The committed production measurement can be regenerated with:

```bash
pixi run -e dev python benchmarks/benchmark_reader_projection.py \
  --finngen /data/opengwasdb/raw/finngen-r13-10/finngen_R13_BMI_IRN.gz \
  --gwas-ssf /data/opengwasdb/raw/ebi-sun-pqtl-10/filtered/GCST90240120.filtered.tsv.gz \
  --repetitions 1 \
  --output docs/benchmark-output/opengwasdb_reader_projection_benchmark.json
```

Use more repetitions when reporting stable timing beyond the issue-179
acceptance measurement; each repetition performs both full-row scans of the
21.3-million-row FinnGen file and therefore takes several minutes.

---

### `benchmark_extract_variant_reference.py`

Synthetic scaling benchmark for the genomic-window map + tree-reduce
(issues #188 and #191). Every generated GWAS-SSF source carries the same
genome-wide panel -- thousands of positions spread across all chromosomes at a
near-uniform spacing -- so cross-file overlap is total and every worker
contributes a shard to every genomic window. That is the production shape: the
tree reduce cannot be skipped, and the `reduced` column below stays equal to the
window count. The run asserts every artifact is byte-identical to the first
before reporting any timing, so a fast wrong answer fails.

Map (per-source extraction), reduce (windowed tree-merge) and write (artifact
assembly) are timed and reported separately, alongside the end-to-end total and
speedup and the window/shard counts, so a regression in one phase cannot be
averaged away into the total.

```bash
pixi run -e dev python benchmarks/benchmark_extract_variant_reference.py \
  --n-files 128 --variants-per-file 4000 \
  --worker-counts 1 2 4 8 --window-sizes-mb 5 20 --reduction-batch-sizes 4 16 \
  --repetitions 3 --output /tmp/opengwasdb_extract_variant_reference_benchmark.json
```

**Current-implementation baseline** (128 sources × 4,002 genome-wide panel
positions = 4,002 union variants, `nproc=224` Intel Xeon Platinum 8480+, medians
of 3 repetitions, `speedup` against the median serial total). Re-run, not
hand-edited:

```
128 sources x 4002 genome-wide panel positions, 4002 unique variants
workers  window batch    total      map   reduce    write    other speedup  windows  shards  reduced
      1       5     4    0.966    0.909    0.000    0.045    0.012   1.00x        0       0        0
      1       5    16    0.970    0.922    0.000    0.045    0.003   0.99x        0       0        0
      1      20     4    0.964    0.916    0.000    0.044    0.004   1.00x        0       0        0
      1      20    16    0.960    0.911    0.000    0.045    0.004   1.01x        0       0        0
      2       5     4    1.238    0.956    0.085    0.071    0.125   0.78x      614    1228      614
      2       5    16    0.910    0.674    0.082    0.071    0.083   1.06x      614    1228      614
      2      20     4    0.788    0.658    0.029    0.070    0.031   1.23x      162     324      162
      2      20    16    0.793    0.660    0.031    0.070    0.031   1.22x      162     324      162
      4       5     4    0.937    0.664    0.087    0.071    0.116   1.03x      614    2456      614
      4       5    16    0.959    0.672    0.090    0.072    0.126   1.01x      614    2456      614
      4      20     4    0.776    0.629    0.031    0.071    0.046   1.24x      162     648      162
      4      20    16    0.775    0.635    0.029    0.071    0.039   1.25x      162     648      162
      8       5     4    1.000    0.462    0.236    0.077    0.225   0.97x      614    4912      614
      8       5    16    0.878    0.466    0.103    0.073    0.237   1.10x      614    4912      614
      8      20     4    0.569    0.352    0.075    0.072    0.070   1.70x      162    1296      162
      8      20    16    0.492    0.353    0.035    0.038    0.066   1.96x      162    1296      162
byte-identical artifact across all 16 configurations
```

The map phase dominates and parallelises to ~2.6x on 8 workers at 20 Mb windows;
the reduce stays small at this union size, while the 5 Mb grid shows the cost of
merging 614 windows. Later #190 work is judged against these numbers.

**Real-data verification** (2026-09-19, IEU compute node, `nproc=224`, real
sources under `/data/opengwasdb/raw/`). The synthetic grid above isolates the
reduce; this run checks the rewrite against real input. The manifest is 82
sources -- 64 UKB GWAS-VCF (hg19), 16 EBI GWAS-SSF (hg38) and 2 FinnGen R13
(hg38), 15.6 GB -- and every run calls `extract_variant_reference(manifest, out,
window_size_mb=20, reduction_batch_size=4, liftover_failure_threshold=1.0)`
with the worker count shown:

```
82 real sources (64 UKB hg19 + 16 EBI hg38 + 2 FinnGen hg38), 15.6 GB
workers    total      map   reduce    write   variants  source_keys  windows  shards  reduced  levels    RSS
      1   2232.3   1326.2    394.8    509.4   28,488,575  38,302,643      322    8779      321       3  1909 MB
     16    204.3    138.1     29.0     34.9   28,488,575  38,302,643      322   10514      321       3  1893 MB
speedup    10.9x     9.6x     13.6x     14.6x
```

The serial and 16-worker artifacts are byte-identical (decompressed sha256
`aa55d7003241a2d7c51e169c41f2cfe0a536eba5e042ba15a40ce491e1e192b8`), and the
reduction descends three levels at this union size, so it is not the
single-level no-op the small synthetic panels can hide.

Parent peak RSS is flat with respect to union size. All-hg38 EBI manifests at 16
workers, union grown ~9x, `ru_maxrss` of the parent process only (a fork-pool
worker's memory is not the parent's):

| EBI sources | union variants | parent peak RSS | reduce levels |
|---:|---:|---:|---:|
| 1 | 2,314,363 | 1893 MB | 0 |
| 4 | 8,786,033 | 1901 MB | 1 |
| 16 | 21,236,235 | 1911 MB | 2 |
| 32 | 21,328,262 | 1889 MB | 2 |

Artifact identity: on a 9-source real mixed manifest (6 UKB hg19 + 1 FinnGen
hg38 + 2 EBI hg38) the current streaming artifact and the pre-#190 materialising
writer's both carry 21,559,975 variants; the `alid`, `chromosome`, `position`,
`a1`, `a2` and `source_keys` columns are byte-identical. 1,229 of the 21,559,975
rows differ in the `rsid` column only: 1,226 are the deterministic `(rank,
site)` tie-break accumulated between the pre-#190 commit and the current writer
(#192, #194, #195), and 3 are the streaming path declining to take an rsid from
a pre-lift tuple that failed liftover but whose raw string coincides with a
valid hg38 tuple. No variant, coordinate, allele or source-key value differs.

Store identity (#185): a real 4-source manifest (2 UKB hg19 + 2 EBI hg38,
4,616,591 variants x 4 analyses) built once with `build-dense-vcf` and once with
`build-dense-vcf --variant-reference` from that manifest's extraction artifact
produces stores whose every file is byte-identical except `manifest.json`, and
that differs only in `created_at` and the provenance `builder` /
`variant_reference` fields.

---

### `benchmark_vcf_ukb_chr1_dense.py`

Builds and benchmarks a dense observed-only store from the 100 UKB chr1 GWAS-VCF
dataset.  Requires the VCFs at `/home/gh13047/repo/besdq/data/vcf-ukb/` and the
besdq repo at `/home/gh13047/repo/besdq/`.

**Output files written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_vcf_ukb_chr1_benchmark.json` | Post-optimisation query timings |
| `besdq_ukb_chr1_benchmark.json` | besdq baseline (copied from besdq repo) |
| `opengwasdb_vcf_ukb_chr1_benchmark.qmd` | Per-run standalone QMD |

**Usage** (run from the repo root — uses this repo's Pixi-managed `dev`
environment, no separate conda env required):

```bash
# First run — build the store and benchmark (takes ~10 min)
pixi run -e dev python benchmarks/benchmark_vcf_ukb_chr1_dense.py --rebuild --reps 10

# Subsequent runs — reuse existing store, re-benchmark only
pixi run -e dev python benchmarks/benchmark_vcf_ukb_chr1_dense.py --reps 10
```

The `--row-baseline` flag accepts a path to an earlier JSON to show speedup ratios:

```bash
python benchmarks/benchmark_vcf_ukb_chr1_dense.py \
    --row-baseline docs/benchmark-output/opengwasdb_vcf_ukb_chr1_array_benchmark.json \
    --reps 10
```

---

### `benchmark_vcf_ukb_chr1_1000_dense.py`

Builds and benchmarks dense observed-only stores from the larger UKB chr1
GWAS-VCF manifest. The `--analysis-count` flag selects the first N analyses from
the source manifest, so the same script can produce the 128-analysis and
1000-analysis comparison JSONs.

**Output files written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_vcf_ukb_chr1_128_benchmark.json` | 128-analysis scaling benchmark |
| `opengwasdb_vcf_ukb_chr1_1000_benchmark.json` | 1000-analysis scaling benchmark |
| `opengwasdb_vcf_ukb_chr1_1000_benchmark.qmd` | Standalone 128 vs 1000 report |

**Usage**:

```bash
pixi run -e dev python benchmarks/benchmark_vcf_ukb_chr1_1000_dense.py \
  --analysis-count 128 --rebuild --reps 10

pixi run -e dev python benchmarks/benchmark_vcf_ukb_chr1_1000_dense.py \
  --analysis-count 1000 --rebuild --reps 10
```

---

### `benchmark_ragged_besd.py`

Benchmarks a ragged observed-only store built from BESD files.  Six query
patterns are timed and a storage comparison against the source BESD is included.
Defaults to the pre-built eqtlgen-cis store.

**Output files written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_eqtlgen_ragged_benchmark.json` | Query timings + storage comparison |
| `opengwasdb_eqtlgen_ragged_benchmark.qmd` | Self-contained Quarto report (rendered to HTML) |

**Usage** (run from the repo root):

```bash
# Benchmark existing store (no rebuild)
pixi run -e dev python benchmarks/benchmark_ragged_besd.py --reps 5

# Force a full rebuild then benchmark
pixi run -e dev python benchmarks/benchmark_ragged_besd.py --rebuild --reps 5

# Use a different BESD source (e.g. hg19 with liftover)
pixi run -e dev python benchmarks/benchmark_ragged_besd.py \
    --besd /path/to/prefix \
    --store /path/to/out.opengwasdb \
    --source-build hg19 \
    --tissue Whole_Blood
```

**Render the QMD** (uses this repo's `report` pixi environment, which provides
`quarto` plus the Jupyter/matplotlib stack the reports need — see
`pyproject.toml`'s `[tool.pixi.feature.report]`):

```bash
cd docs/benchmark-output
pixi run -e report quarto render opengwasdb_eqtlgen_ragged_benchmark.qmd
```

**Query patterns:**

| Pattern | Description |
|---|---|
| `analysis` | All cis associations for one probe (O(1) CSR slice) |
| `range_by_probe` | All analyses whose TSS falls in a 2 Mb window |
| `range` | All associations where the variant falls in a 2 Mb window (O(n) scan) |
| `phewas` | One variant across all analyses (O(n) scan) |
| `tophits` | Top-10 hits by \|z\| from precomputed index |
| `random_lookup` | 100 random variants × 10 random analyses |

---

### `benchmark_ukbb_dense.py`

Benchmarks the genome-wide `ukb-b` Dense Store Release: query timings for the
bulk/phewas/regional/top-hits/random-lookup shapes, per-shape peak memory,
storage vs its source VCF, build time, and an MR IVW validation. Requires the
store tree, a build manifest and the source VCFs. The artifact records the
store's `format_version` and `encoding`, so a format-2.0 timing cannot be
mistaken for a format-3.0 one (issue #148).

The current release under measurement is **OGS-00009** (`ukb-b-full-observed`):
2,024 Analyses, 9,847,701 variants. The script's built-in `--store` default
points at an older 2,514-Analysis store that no longer exists, so pass the
paths explicitly as below.

The MR pair is `ukb-b-17805` (cholesterol lowering medication) ->
`ukb-b-1668` (ICD10 I25.1 atherosclerotic heart disease). The exposure is a
treatment proxy, so that estimate is confounded by indication and is a
pipeline correctness check, not a causal result; the `ukb-b` collection carries
no LDL or lipid biomarker to do better with.

`--skip-rss` drops the memory probes when only timings are wanted. Each probe
re-opens the store in a fresh interpreter, so they roughly double the run.

**Output files written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_ukbb_dense_benchmark.json` | Query timings + memory + storage + MR result |
| `opengwasdb_ogs00009_dense_benchmark.qmd` / `.html` | Rendered report (linked from `docs/index.html`) |

Note that `opengwasdb_ukbb_dense_benchmark.qmd` is a *different* report — the
format-2.0 vs 3.0 comparison for issue #148 — and reads the
`opengwasdb_ukbb_dense_issue148_*.json` artifacts, not this one.

**Usage** (run from the repo root, in the Pixi `dev` environment):

```bash
pixi run -e dev python benchmarks/benchmark_ukbb_dense.py \
    --reps 5 \
    --store /data/opengwasdb/stores/OGS-00009/store.opengwasdb \
    --manifest /data/opengwasdb/stores/OGS-00009/work/analyses.tsv \
    --build-seconds 21298 \
    --output docs/benchmark-output/opengwasdb_ukbb_dense_benchmark.json
```

`--manifest` takes the release's own `work/analyses.tsv`, whose
`analysis_id`/`source_file` columns the harness reads directly. `--build-seconds`
supplies the build wall clock for a release whose build time lives in its
`records/build.json` step record rather than in a parsable build log.

Render the report with the `report` environment:

```bash
cd docs/benchmark-output && pixi run -e report quarto render \
    opengwasdb_ogs00009_dense_benchmark.qmd --to html
```

The `--top-hits-experiment` mode re-measures top-hit index chunk sizes
against the same store and updates the existing JSON:

```bash
pixi run -e dev python benchmarks/benchmark_ukbb_dense.py --top-hits-experiment
```

Render the report with the `report` environment:

```bash
pixi run -e report quarto render docs/benchmark-output/opengwasdb_ukbb_dense_benchmark.qmd
```

---

### `benchmark_ogs00010_completed.py`

Benchmarks the Reference-Completed full-scale release **OGS-00010** (the
OGS-00009 `ukb-b` store completed against the EUR LD panel) and writes the
artifact the Reference-Completed showcase report renders. Covers:

1. the same query shapes as `benchmark_ukbb_dense.py`, driven identically
   (same Analysis, same PheWAS variant, same region, and the same random
   variant/analysis selections re-derived from the source release's recorded
   axis size and seed), plus the `observed_only=True` variants of the
   top-hits and bulk shapes;
2. per-shape baseline/peak RSS, same fresh-interpreter probe method;
3. the cell budget (observed / imputed / rejected / off-panel) from the
   release manifest's completion provenance and the indexed top-hit tiers;
4. imputation performance and quality: the `complete` step record
   (`records/complete.json` on the release tree) for wall clock, blocks and
   throughput, and the `completion_quality` table for the per-(Analysis,
   block) Pearson-r distribution;
5. three MR pairs (BMI -> CHD, the statin-use LDL proxy -> CHD, past tobacco
   smoking -> the C34.1 cancer-site trait), each on all variants, on
   `observed_only`, and on imputed-in-both sides, with per-instrument
   scatter data and a 2 Mb regional window around each exposure's strongest
   imputed hit carrying every axis variant's status;
6. a cross-release fidelity check: the statin-pair cells OGS-00009 reports
   must decode identically (z and se) and keep status `observed` inside
   OGS-00010, or the run fails loudly.

The per-shape RSS probe method (fresh interpreter, background peak sampler,
`/proc/self/statm`) lives in `benchmarks/_rss.py` and is shared with
`benchmark_ukbb_dense.py`, so the two reports measure memory the same way and
their numbers stay comparable.

**Output files written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_ogs00010_completed_benchmark.json` | The full measurement artifact |
| `opengwasdb_ogs00010_completed_benchmark.qmd` / `.html` | Rendered showcase report (linked from `docs/index.html`) |

**Usage** (run from the repo root, on the machine holding the stores):

```bash
pixi run -e dev python benchmarks/benchmark_ogs00010_completed.py \
    --reps 5 \
    --store /data/opengwasdb/stores/OGS-00010/store.opengwasdb \
    --source-store /data/opengwasdb/stores/OGS-00009/store.opengwasdb \
    --manifest /data/opengwasdb/stores/OGS-00009/work/analyses.tsv \
    --output docs/benchmark-output/opengwasdb_ogs00010_completed_benchmark.json

cd docs/benchmark-output && pixi run -e report quarto render \
    opengwasdb_ogs00010_completed_benchmark.qmd
```

All paths above are the script's built-in defaults. The report's prose is
computed from the artifact at render time (no hand-edited numbers); the
gate-rejected tail of the imputation-quality histogram is exported as
explicit bins plus `n_attempts_below_gate` so no attempt row can silently
drop out of the plot.

The script refuses to run against a stale reference: it re-measures the
source release's PheWAS count and aborts if it disagrees with the published
OGS-00009 artifact, and it aborts on any MR condition that resolves to zero
instruments. `--skip-rss` drops the memory probes for a timings-only run.

---

### `check-observed-view` on OGS-00009 -> OGS-00010 (#289)

No script: the benchmark is the command, run on the published pair (both
read-only, format 0.1.0) and its verdict committed unedited as
`docs/benchmark-output/ogs00009_ogs00010_check_observed_view.json`:

```sh
pixi run -e dev opengwasdb check-observed-view \
  /data/opengwasdb/stores/OGS-00009/store.opengwasdb \
  /data/opengwasdb/stores/OGS-00010/store.opengwasdb \
  --seed 20261021 --n-random 1000 \
  --output docs/benchmark-output/ogs00009_ogs00010_check_observed_view.json
```

It reproduces the stores prototype behind stores ADR 0037 on every source cell:
1,077 chunk-rows (random 1000, chromosome edge 24, final partial 1, writer band
boundary 54), 2,179,242,824 cells compared, 1,250,967,477 observed, every
mismatch counter 0, and the two mask and missingness counters (`imputed_mask_invalid`,
`z_se_missingness_mismatch`) 0. `inserted_rows` is 530,711 against the
prototype's 530,140: the spans now partition the completed axis, so 571 inserted
rows that fell between two sampled chunk-rows' old spans are examined too. The
run took 632 s (11:02-11:13 BST, outside the nightly snapshot of `/data`); the
prototype took 684 s. Re-run it, never edit it, when
the command, completion's band rule or either Store changes.

---

### `benchmark_indexed_subset.py` (#267)

Promotes the issue-262 prototype into the maintained, reproducible measurement
of an Indexed Variant Subset (ADR 0061) at production scale. On **OGS-00009**
it builds the complete full-statistic HapMap3 index (Z, SE and EAF — not a
Z-only projection) and measures whether one Analysis's full result can be read
from the index in under a second.

The harness has one publication gate: it compares the indexed result against the
ordinary result filtered to the subset's Store Variant Indices across **all six
result fields** (`variant_index`, `analysis_index`, `z`, `se`, `eaf`,
`association_status`), and **refuses to publish unless every field is present on
both sides, non-empty, dtype- and length-matched and exactly equal**. A field
missing from both sides fails: it was not measured, not agreed. The comparison
is a pure function in the harness and is tested against the omissions and
mismatches it must catch (a missing field, a dtype change, a dropped row, an
empty result, a changed value).

Three measurement-truthfulness rules matter:

- **The authoritative release is never written.** The run copies the Store
  Release into `--work` as a scratch copy, preferring a **verified** reflink
  (`cp -a --reflink=always`, which fails rather than silently falling back) and
  using a documented full copy where the filesystem cannot share extents; the
  artifact records the method in `store.copy_kind` (`reflink`, `full_copy` or
  `reused_scratch_copy`), plus both the
  `authoritative_path` and the measured scratch `path`. It records a recursive
  `(path, size, mtime)` fingerprint plus `manifest.json`/`analyses.tsv` content
  hashes of the original before and after, and reports
  `targets.original_store_unchanged`.
- **Physical bytes, not apparent bytes.** The index's allocated bytes
  (`st_blocks * 512`, directories included, equal to `du -s -B1`) are measured
  directly, not inferred from the writer's uncompressed sizes, and the baseline
  is the untouched release's own physical size. The artifact carries both
  logical and physical totals plus a per-plane breakdown.
- **The before/after bracket is provable.** `ordinary_before` is measured only
  after any pre-existing subset is removed from the scratch copy (or when the
  copy carries none), the build runs next, and `ordinary_after` follows it. The
  artifact records `run.subset_present_during_ordinary_before`,
  `run.subset_published_by_this_run` and `targets.ordinary_bracketed`, and a
  run that cannot prove the bracket records `ordinary_bracketed = false` rather
  than pretending.

The variant counts are the **writer's own** `requested`/`resolved`/`absent`,
reconciled against the HapMap3 rsid resolution and the ALID list's SHA-256; a
non-zero writer `absent` or an unbalanced rsid budget fails the run before an
artifact is written. The canonical GRCh38 HapMap3 ALID list is derived from the
publisher-verified LDSC source (`w_hm3.snplist.gz`, MD5
`153ecc2bcfa740afafe656e6a384d769`) by rsid **and** allele compatibility against
the store's Variant Index. rsids absent from the Store axis and
present-but-allele-incompatible rsids are counted, never substituted. Because an
absent rsid has no GRCh38 position in the release, it cannot appear in the ALID
list: the writer's own `absent` count is zero while the rsid-level absence is
recorded separately under `input.hapmap3_resolution`. The build also refuses to
guess when a rsid matches several allele-compatible Store rows.

**Output files written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_267_indexed_subset_benchmark.json` | The full measurement artifact (all fields #267 names, schema `6`) |
| `opengwasdb_267_indexed_subset_benchmark.qmd` / `.html` | Rendered report, reads the artifact at render time |

**Usage** (run from the repo root, on the machine holding the store):

```bash
# Fresh run: reflink the release into scratch, remove any existing subset from
# that scratch copy, measure ordinary_before, build, measure ordinary_after.
pixi run -e dev python benchmarks/benchmark_indexed_subset.py \
    --store /data/opengwasdb/stores/OGS-00009/store.opengwasdb \
    --work /data/opengwasdb/work/267-indexed \
    --analysis-id ukb-b-17805 \
    --subset-name hm3 \
    --reps 5 \
    --reuse-copy --reset-subset \
    --output docs/benchmark-output/opengwasdb_267_indexed_subset_benchmark.json

cd docs/benchmark-output && pixi run -e report quarto render \
    opengwasdb_267_indexed_subset_benchmark.qmd
```

All paths above are the script's built-in defaults. The build runs as a
subprocess under `/usr/bin/time -v`, so its peak RSS does not include the
harness's query caches. Two things are recorded separately:

* the **writer source-block invariant** — `BAND_CELLS` (default **65,536,000**
  = one 65,536-variant v2 output chunk × a 1,000-Analysis primary read unit)
  bounds the largest materialised source block to
  `max(BAND_CELLS, one physical output unit)`, with the measured cells and the
  derived raw bytes recorded per plane/dtype;
* the **preserved #267 RSS acceptance threshold** — **1,146.1 MB** from the
  original 4,000,000-cell declaration. It is deliberately *not* re-derived from
  the writer default, so the run still reports `rss_within_bound = false` at
  ~1,238 MB rather than being turned green by a widened model. The measured
  peak is ALID-resolution-bound, not writer-band-bound.

`--reuse-copy` reuses an existing scratch copy
instead of refusing to overwrite it; when that copy
already carries the subset, `--build-stats <artifact>` is **required** (the
measured build block is reused and validated) or `--reset-subset` removes the
subset from the scratch copy so this run builds it fresh. Reusing an existing
subset without either is refused, so a zero build block can never be written.
The same invocation is available as `pixi run -e dev benchmark-indexed-subset`.

**Measurement stability.** The committed artifact records both the reachable
git commit it was measured at and a fingerprint of the `opengwasdb` sources
that actually ran. A later documentation-only commit (for example correcting
stale CLI help or error wording) changes no measured code path and does not
invalidate the artifact; re-run the harness only when benchmarked code changes
do.

---

### `benchmark_ragged_completion_streams.py` (#424)

Times each phase of `complete-ragged` on a subset of a real Ragged Store and
projects Phase 3 to the full Store: everything after the blocks, the shard
pass, the assembly, the CSR write with its variant index, and the top hits. Written for
OGS-00006 (1,400 Analyses, 10.0B fills), whose first completion held 178 GB
at 11% of its merge. The subset uses two existing mechanisms and nothing new
in the package: `impute_analysis_ids` completes the first `--n-analyses`
Analyses and carries the rest observed-only, and `--ld-dir` may be a directory
of a few chromosomes symlinked from the real panel. Phases are timed by
wrapping the completion module's own phase functions under either
generation's names, so one script times the code before #424 and after it;
RSS is sampled per phase with `benchmarks/_rss.py`, and the run goes under
`/usr/bin/time -v` for the lifetime peak. Each artifact records the commit of
the tree whose package it measured, and a run refuses a tree with uncommitted
changes under `opengwasdb/`.

Two Phase 3 costs a subset cannot show are measured apart. `shard-append`: the
shard pass files each checkpoint's records a batch at a time, and a subset has
one batch where the full Store has its whole batch count. `batch-peak`: what
reading one batch shard allocates per byte of shard, and what stays held while
the next is read, since a subset never holds a full batch. `project` combines
two runs and both: time off the line through the two runs' Phase 3 against
fills plus the extra filing cost per checkpoint, memory from its parts
(`_memory_model`), set beside the larger run's measured peaks.

The artifacts of the #424 runs are in
`docs/benchmark-output/ragged_completion_streams/`. They were run at `1ab2b09`
and `bd04698`, on the published Observed-Only Store as it then was (format
0.2.0), before #430 bounded completion to regions and #381 made completion
refuse a 0.2.0 source. The commands below are those runs; they reproduce them
only from a worktree of those commits (see the paragraph after them). At today's
code, use the #430 recipe below, whose source and panel completion accepts.

```bash
# A chr15-22 panel: the real panel's chromosome directories, linked, and the
# files beside them, the indel-reference table among them.
mkdir -p /data/opengwasdb/work/odb424/panel-chr15-22/EUR
for f in /data/opengwasdb/reference/ld/EUR/*; do b=$(basename "$f")
  if [[ ! "$b" =~ ^[0-9]+$ ]] || (( b >= 15 )); then
    ln -sfn "$f" /data/opengwasdb/work/odb424/panel-chr15-22/EUR/"$b"; fi; done

for n in 25 100; do
  /usr/bin/time -v pixi run -e dev python benchmarks/benchmark_ragged_completion_streams.py \
      run --source /data/opengwasdb/stores/OGS-00006/store.opengwasdb \
      --ld-dir /data/opengwasdb/work/odb424/panel-chr15-22 --n-analyses $n --n-workers 16 \
      --dest /data/opengwasdb/work/odb424/runs/head-$n.opengwasdb \
      --output docs/benchmark-output/ragged_completion_streams/head-$n.json
done
pixi run -e dev python benchmarks/benchmark_ragged_completion_streams.py shard-append \
    --batches 47 --output docs/benchmark-output/ragged_completion_streams/shard-append.json
pixi run -e dev python benchmarks/benchmark_ragged_completion_streams.py batch-peak \
    --output docs/benchmark-output/ragged_completion_streams/batch-peak.json
pixi run -e dev python benchmarks/benchmark_ragged_completion_streams.py project \
    docs/benchmark-output/ragged_completion_streams/head-25.json \
    docs/benchmark-output/ragged_completion_streams/head-100.json \
    --full-fills 10001552498 --full-checkpoints 1348 \
    --shard-append docs/benchmark-output/ragged_completion_streams/shard-append.json \
    --batch-peak docs/benchmark-output/ragged_completion_streams/batch-peak.json \
    --output docs/benchmark-output/ragged_completion_streams/projection.json
```

`--batches 47` is the full Store's count: 12.36B cells at 2**28 records a
batch; `project` refuses a measurement of fewer. To time the code before #424,
run `run` from a detached worktree of that commit (`git worktree add --detach`)
with `PYTHONPATH` set to it and `python -P`, so its package is imported
instead of the checkout's and the artifact names its commit.

**Since #430** completion fills each Analysis only inside the regions its source
Store records in `regions.tsv`, so OGS-00006, whose coverage is `signals_only`,
runs from an Observed-Only source built with its bundle's region table
(`build-ragged-ssf --regions .../stores/OGS-00006/sidecars/sparse_regions.tsv`;
the published Store is now Reference-Completed, and was built without one). **Since
#381** that source must also be a build of this package: completion refuses a Store
whose indels are sorted (format 0.2.1 or earlier, ADR 0079), and every build of this
package writes 0.2.2. A 0.2.2 build of OGS-00006 has no indel at all: its GWAS-SSF
sources carry no harmoniser columns, so the build drops their 594,623 indel variants
(`indel_ssf_unharmonised`) and keeps the same 11,491,840 SNVs. A run from a source
carrying `regions.tsv` adds `region_accounting`: per completed Analysis, its
significant regions and their extent on the run's panel, and the cells completion
added it, read back from both Stores and tested against the table here rather than
by the package's own region code; `added_outside_regions` and `observed_rows_lost`
must be 0. `regions-projection` counts, for every Analysis, the panel variants inside
its regions that it does not observe, which is what a completion adds it: on a run's
panel it is checked against that run, Analysis by Analysis
(`checked_against_run.disagreeing` must be empty), and on the full panel it is the
full Store's cells, the `--full-fills` for `project`. The #430 artifacts are
`regions-*.json` in the same directory.

The chr15-22 panel holds the real panel's chromosome directories 15 to 22 and its
indel-reference table (`indel_reference.tsv.gz`, its index and its provenance),
linked. Without the table the panel places no indel and the runs complete none
(ADR 0079). `STORES` is a checkout of opengwasdb-stores, whose bundle holds the
region table, and the source is built from the bundle's own build argv (the
published Store's `records/build.json`) with `--admission-record`, required since
#357, and `--regions` added.

```bash
STORES=path/to/opengwasdb-stores
SRC=/data/opengwasdb/work/odb430/OGS-00006-0.2.2.opengwasdb
PANEL=/data/opengwasdb/work/odb430/panel-chr15-22
OUT=docs/benchmark-output/ragged_completion_streams
pixi run -e dev opengwasdb build-ragged-ssf /data/opengwasdb/stores/OGS-00006/work/analyses.tsv \
    /data/opengwasdb/stores/OGS-00006/source $SRC --store-id OGS-00006 --release-id OGS-00006 \
    --association-coverage signals_only \
    --admission-record $SRC.admission \
    --regions $STORES/stores/OGS-00006/sidecars/sparse_regions.tsv
mkdir -p $PANEL/EUR
for c in $(seq 15 22); do ln -sfn /data/opengwasdb/reference/ld/EUR/$c $PANEL/EUR/$c; done
for f in indel_reference.tsv.gz indel_reference.tsv.gz.tbi indel_reference.json; do
  ln -sfn /data/opengwasdb/reference/ld/EUR/$f $PANEL/EUR/$f; done
for n in 25 100; do
  /usr/bin/time -v pixi run -e dev python benchmarks/benchmark_ragged_completion_streams.py \
      run --source $SRC --n-analyses $n --n-workers 16 --ld-dir $PANEL \
      --dest /data/opengwasdb/work/odb430/runs/head-$n.opengwasdb --output $OUT/regions-head-$n.json
done
for panel in $PANEL /data/opengwasdb/reference/ld; do
  pixi run -e dev python benchmarks/benchmark_ragged_completion_streams.py regions-projection \
      --source $SRC --ld-dir $panel --run $OUT/regions-head-100.json \
      --output $OUT/regions-projection-$(basename $panel).json
done
# The full Store's shape: 1,038,245 cells over 1,286 blocks, one batch.
pixi run -e dev python benchmarks/benchmark_ragged_completion_streams.py shard-append \
    --analyses 6 --fills-per-block 135 --batches 1 --output $OUT/regions-shard-append.json
pixi run -e dev python benchmarks/benchmark_ragged_completion_streams.py project \
    $OUT/regions-head-25.json $OUT/regions-head-100.json \
    --full-fills 1038245 --full-checkpoints 1286 \
    --shard-append $OUT/regions-shard-append.json --batch-peak $OUT/batch-peak.json \
    --output $OUT/regions-projection-phase3.json
```

`regions-head-*.json`, `regions-projection-*.json` and `regions-shard-append.json`
were measured at `b897533` (#432), on a build of package 0.9.0 carrying
`regions.tsv`: format 0.2.1, its indels sorted and the panel read as before #381,
every indel named by its sorted alleles and none re-signed. On that reading the full
Store adds 1,038,245 cells (`regions-projection-ld.json`), where its first completion
added 10,001,552,498; the subsets imputed every cell they added, and the chr15-22
projection agrees with the 100-Analysis run for all 100 Analyses. `project` reads
Phase 3's time off a line through two runs 17,191 fills apart, both carrying the
same 58M observed rows, so host noise sets its slope: here the 100-Analysis run's
Phase 3 took 184 s and the 25-Analysis run's 192 s, so `project` records no time
(`phase3_not_fitted`) rather than extrapolate a negative one. The full Store holds
59.1M cells, 1.7% more than the 100-Analysis run's 58.1M; the memory model puts it
at 9.4 GB at assembly and 12.8 GB at write.

`regions-0.2.1-*.json` were measured at `48c0576`, before #432, on a build of this
branch whose indels were spelt reference first: format 0.2.1 as #381 first numbered
it, 0.2.2 since main's #432 took 0.2.1. The 100-Analysis run imputes 38,861 cells,
none outside a region, and loses no observed row; on chromosomes 15-22 the
projection agrees with it Analysis by Analysis; on the full panel the full Store
adds 2,160,436 cells, about twice the sorted figure, because the build drops the
Store's indels and every panel indel inside a region becomes a cell completion adds.

### `benchmark_store_comparison.py`

Compares several Store Releases holding **the same data in different physical
shapes** — the instrument epic #240 measures with. Later tickets convert one
source release into Zarr v3 sharded copies (`[1000, 1000]`, `[1000, 128]`,
`[1000, 64]` inner chunks) and compare them against the pre-upgrade baseline
this script records for **OGS-00009 on zarr 2.18**. For every labelled store it
records:

1. **footprint**: total file count, `du -sb` apparent bytes and
   `du -s --block-size=1` allocated bytes, plus a per-array breakdown of all
   three and of the array's **largest file** — the shard a 0.2.0 copy, host or
   HTTP range request moves (arrays are found by `.zarray` **or** `zarr.json`,
   so the same walker covers the v2 baseline and the v3 sharded copies); group
   metadata and the non-Zarr envelope (variant table, SQLite index, `.npy`
   indexes, manifest) are totalled separately. The walked totals are checked
   against `du`, so a footprint that disagrees with itself fails rather than
   being published;
2. **the seven query shapes** of the OGS-00009/OGS-00016 reports, through the
   shared `benchmarks/_query_shapes.py`: median and p95 time over `--reps`
   after one warm-up, result count, and peak RSS from the fresh-interpreter
   probe (`benchmarks/_rss.py`);
3. **the identity check**: every store must return IDENTICAL results for every
   shape — the same six arrays, in the same order, with the same dtype and
   bit-equal values (NaN compared by position, not payload). Each array is
   hashed (`sha256` of dtype, shape, order and values) rather than held. A
   mismatch exits non-zero, naming the shape, the stores and the differing
   arrays, and writes no artifact; results are never sorted or normalised to
   make them agree.

The **selection** — the statin-use exposure `ukb-b-17805`, the chr19
APOE/APOC region, the PheWAS variant taken from the exposure's strongest
genome-wide hit, and the seeded random variant/Analysis draws — is resolved
ONCE against the first store and applied unchanged to every store, and is
recorded in the artifact. `--skip-rss` drops the per-shape RSS probes (roughly
halving the run); each probe re-invokes the script in a fresh interpreter with
the same selection passed on the command line.

**A Hybrid store adds four Dense-only shapes.** A Hybrid answers a lookup in
three parts: the Dense Component's cells, the resolve of every requested
identifier on the shared variant axis, and a search of each requested Analysis's
Ragged Overflow segment. Only the first is what a reader who queries the
reference axis alone pays, so a Hybrid column also times that part on its own
(names end `_dense_only`, read from `q._dense`, never through the Hybrid):

| Shape | What it reads |
|---|---|
| `regional_dense_only` | the window × every Analysis, from the Dense Component's own `range_phewas` |
| `regional_one_analysis_dense_only` | the window's **panel** ALIDs × the exposure |
| `random_lookup_10_variants_100_analyses_dense_only` | 10 panel variants × the 100 random Analyses |
| `random_lookup_100_variants_10_analyses_dense_only` | 100 panel variants × 10 of those Analyses |

The panel identifiers are drawn with the same `default_rng(0)` over the
component's own axis (`_query_shapes.resolve_dense_alids`), resolved once
against the first store and recorded in the selection as `dense_random_alids`,
so an RSS probe and every other store read the identical identifiers. A Dense or
Ragged store gets no such shapes and its artifact is unchanged: there its plain
`lookup`/`range_phewas` already is the panel query. Because the shapes exist
only on Hybrid columns, comparing a Hybrid with a Dense store lists them under
`identity.shapes_not_compared` rather than pretending they agree.

The environment block records the zarr/numcodecs/numpy/python versions, the
installed `opengwasdb` commit, host, `nproc`, the 1-minute load average before
and after each store's run, the cache condition, and the **effective reader
configuration read back from the process** (`use_threads`, the real pipeline
class on an opened plane, `codec_pipeline.max_workers`). The top level also
carries #253's `opengwasdb_path` and `opengwasdb_fingerprint`, so an artifact
cannot claim a revision it did not import. Each store's `dataset.layout`
records its planes' inner chunk and shard, read back from the arrays. The node
holds about 1 TB of page cache and a cold cache cannot be forced without root,
so the artifact states plainly that the numbers are warm-cache numbers
(`environment.cache`).

**Output files written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_store_comparison_ogs00009_zarr2.json` | The committed OGS-00009 zarr-2.18 baseline and #240's before/after reference |
| `opengwasdb_store_comparison_ogs00009_zarr3.json` | OGS-00009 on zarr-python 3 at `83b8b23`, #244's Stage B run (`--reps 5`, peak memory) |
| `opengwasdb_store_comparison_ogs00009_zarr2_stage_b_pair.json` | The zarr 2.18 run at `745796c` made back to back with it, which the whole-Analysis guard compares against |
| `opengwasdb_store_comparison_ogs00009_zarr3_set_l.md` | The pair judged against set L, generated by `zarr3_lever_tables.py stage-b` |
| `opengwasdb_246_shapes/opengwasdb_store_comparison_ogs00009_zarr2.json` | #246's fresh zarr 2.18 run of `v2-c1000`, the pair the whole-Analysis guard uses |
| `opengwasdb_246_shapes/opengwasdb_store_comparison_ogs00009_shapes.json` | #246's zarr 3 run: `v2-c1000`, `v3-c1000`, `v3-c128`, `v3-c64` and `v3-c64-topshard1` in one process, so the identity check spans every configuration |
| `opengwasdb_246_shapes/opengwasdb_store_comparison_ogs00009_shapes_set_l.md` | Every configuration judged against set L and the whole-Analysis guard, generated by `zarr3_lever_tables.py shapes` |
| `opengwasdb_246_shapes/opengwasdb_ogs00009_shapes.qmd` / `.html` | The rendered #246 report: footprint, conversion cost, set L, whole-Analysis memory, shard sizes, builder memory, screening and the top-hit comparison |

**Usage** (run from the repo root, on the machine holding the stores):

```bash
# The committed baseline: OGS-00009 as it is today, read with zarr 2.18.
pixi run -e dev python benchmarks/benchmark_store_comparison.py \
    --store v2-c1000=/data/opengwasdb/stores/OGS-00009/store.opengwasdb \
    --reps 5 \
    --output docs/benchmark-output/opengwasdb_store_comparison_ogs00009_zarr2.json

# #246: the 2.18 pair first, from its own (zarr 2.18) environment, then every
# zarr 3 configuration in one process so the identity check spans them all.
(cd /tmp/epic240/244/base-src && pixi run -e dev python \
    benchmarks/benchmark_store_comparison.py \
    --store v2-c1000=/data/opengwasdb/stores/OGS-00009/store.opengwasdb \
    --reps 5 --output /tmp/epic240/246/zarr2.json)
pixi run -e dev python benchmarks/benchmark_store_comparison.py \
    --store v2-c1000=/data/opengwasdb/stores/OGS-00009/store.opengwasdb \
    --store v3-c1000=/data/opengwasdb/work/epic240/246/OGS-00009-v3-c1000 \
    --store v3-c128=/data/opengwasdb/work/epic240/246/OGS-00009-v3-c128 \
    --store v3-c64=/data/opengwasdb/work/epic240/245/OGS-00009-v3-c64 \
    --reps 5 --output /tmp/epic240/246/shapes.json
pixi run -e dev python benchmarks/zarr3_lever_tables.py shapes \
    --base /tmp/epic240/246/zarr2.json --head /tmp/epic240/246/shapes.json
```

Every store but the first is checked against the first, so the first store is
the reference for both the selection and the identity check. The script
refuses a duplicate label, a missing store directory, an exposure Analysis
with no genome-wide hits, or a partial random selection.

**Stores holding different data (#312).** A rebuild set beside the release it
replaces cannot pass the identity check, so two opt-ins exist, and neither
changes a run that uses neither:

* `--selection FILE` times a caller-resolved selection (JSON, the keys the
  harness records under `selection`) instead of resolving one from the first
  store. Four optional keys travel with it, so an RSS probe builds the same
  shapes: `regional_alids` pins the region's ALIDs for `regional_one_analysis`;
  `shared_analyses` adds `phewas_shared_analyses` and `regional_shared`, the
  `phewas`/`regional` questions asked of those Analyses only;
  `observed_only_shapes` adds `tophits_observed_only` and `bulk_observed_only`;
  and `dense_random_alids` pins the Dense-only shapes' panel variants. A
  selection without `dense_random_alids` is resolved against the first store
  when that store is Hybrid.
* `--allow-different-results` records which shapes' results differed, under
  `identity.differing_shapes`, with `identity.required: false`, instead of
  refusing to write the artifact.

With `--selection`, every store is refused when the selection's variants or
Analyses do not all resolve on it, so a smaller query is never timed as the same
one. The check runs only then: on the default path it would warm the ALID index
before the timed shapes. An anchor option (`--exposure`, `--phewas-alid`,
`--region`) given beside `--selection` is an error, not a silent override. The
artifact records the selection under `selection`, and `selection_source` records
its file's sha256 rather than a path that may be temporary. Every timing
row now also carries `first_call_ms` (the warm-up call alone, without digesting
it), `warm_ms` (each timed call, in order) and the 1-, 5- and 15-minute load
average before and after the shape. The median and p95 are computed as before.

---

### `benchmark_ogs00009_vs_ogs00010.py` (#312)

Compares the rebuilt ukb-b Reference-Completed Store **OGS-00009** (format
0.2.0, 2,514 Analyses, completed against the UKB EUR LD panel) with the
**OGS-00010** it replaces (format 0.1.0, 2,024 Analyses, HGDP+1KGP EUR panel),
before the old Stores are deleted. The two differ in membership, panel, hg19
lift (#288), format and identity model at once, so each section holds the
others fixed where it can:

1. **identity and provenance** from each manifest and its step records. The
   panel is read from `records/complete.json`, because `ld_panel_id` is a
   constant (`eur-hg38-gpm`) in both manifests;
2. **the observed axes, exhaustively**: each Store's Observed-Only parent's
   variant table is its observed axis.
   - Every variant only one Store carries is paired with its strand-complemented
     spelling: renamed, or collapsed onto an existing ALID.
   - Each variant is placed under the hg19 → hg38 chain's forward or reverse
     blocks, and each pair is verified with the package's own `lifted_rows`.
   - A palindrome under blocks of both orientations is oriented by lifting its
     hg19 `source_alid` (from the old parent) through the chain, never by
     which orientation its cells fit. One the chain maps both ways is counted
     as "palindrome, strand ambiguous", not (a).

   The run stops if a one-sided variant lies outside every reverse-strand
   block, or a reproduction count falls short;
3. **observed-cell fidelity**, by ALID over the shared Analyses, on two strata:
   - every observed variant the lift could touch, plus every build-collision
     row of either Store and its counterpart;
   - 1,000 seeded windows of 500 consecutive old observed variants
     (`--fidelity-*`).

   Every old observed cell gets one category:
   - identical;
   - (a) re-oriented by #288;
   - (b) present in only one Store (renamed);
   - (d) build collision, opengwas/opengwasdb#325;
   - palindrome, strand ambiguous;
   - (c) unexplained, including a variant gone with no lift evidence.

   Any (c) cell, or any new observed cell no old one accounts for outside a
   collision row, stops the run and writes the partial result beside the
   output. z is compared bit for bit. SE and EAF are compared within both
   Stores' half quantisation steps, plus float32 rounding of a frequency near
   0 or 1;
4. **build collisions** (`benchmarks/_build_collisions.py`), read from each
   Store on its own, because a collision both Stores share is invisible to the
   diff:
   - Every row with a blank `source_alid` in the Observed-Only parent is
     confirmed on the published axis under the same rsid.
   - Its hg19 sources are reconstructed from a source GWAS-VCF
     (`--source-manifest`) with that Store's own lift: the installed package
     when the build revision's lift files are blob-identical to HEAD, otherwise
     a `git archive` of that revision's self-contained `liftover.py` under
     `--lift-workdir`.
   - Whose statistics the row holds is decided from the source VCFs of two
     Analyses.
   - Where the row's variant stands in the other Store is looked up on that
     Store's whole axis: observed, in its own spelling or #288's complement,
     then panel-only. The record says whether the other Store has it, under
     which rsid, and whether it collides there too.

   The run stops if a row's statistics match neither source. An archived lift
   is re-extracted whenever the workdir copy is not the revision's blob.
   `--earlier-queries LABEL=PATH` (repeatable) copies an earlier run's warm
   timings into `earlier_runs`, with that file's sha256 and commit, so the
   report can show how far lookup timings moved between runs on a shared host;
5. **MR positive controls** (`benchmark_ogs00010_completed.mr_condition`) on
   both Stores. The run stops if an observed-only estimate changes sign or
   significance;
6. **regional profiles** (`benchmark_ogs00010_completed.window_profile`) around
   each exposure's strongest imputed hit in each Store, and APOE, coded
   observed / imputed / panel-only / missing;
7. **structure**: `compare_store_releases.discover_arrays`, which now reads
   Zarr v2 `.zarray` arrays as well as v3. Each Dense plane's stored Blosc
   `typesize` is set against its element size. Where they differ, 200 seeded
   inner chunks are re-encoded both ways, so the report can say what the
   setting costs: 0.2.0 SE planes inherit typesize 4 from their float32
   scratch plane (`encoding.se._rewrite_arrays`);
8. **query time and size**: `benchmark_store_comparison.py` run as a
   subprocess on both Stores, with `--selection` (ALIDs both completed axes
   carry, the shared Analyses, the region's shared ALIDs, observed-only shapes)
   and `--allow-different-results`. Its footprint gives the size section's bytes
   per cell.

**Output files written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_ogs00009_vs_ogs00010.json` | The comparison artifact (sections 1-6 and the size section) |
| `opengwasdb_ogs00009_vs_ogs00010_queries.json` | The store-comparison harness's artifact for both Stores |
| `opengwasdb_ogs00009_vs_ogs00010.qmd` / `.html` | The rendered report; it also reads #246's same-data shape comparison for the format-only effect |

**Usage** (run from the repo root, on the machine holding the stores; every
path is a default):

```bash
pixi run -e dev python benchmarks/benchmark_ogs00009_vs_ogs00010.py --reps 7
cd docs/benchmark-output && pixi run -e report quarto render \
    opengwasdb_ogs00009_vs_ogs00010.qmd
```

The defaults name the two parents' archived trees under
`/data/opengwasdb/stores/OGS-00009/replaced/`, so the run reproduces only
while those exist.

---

### `benchmark_ogs00011_hybrid.py` (#252)

Benchmarks the GWAS-Catalog-EUR Hybrid Store Release **OGS-00011**: the seven
shared query shapes plus an off-axis PheWAS, the largest-Overflow bulk read and
the four Dense-only twins, eight known-locus checks, two pleiotropic PheWAS,
three IVW Mendelian randomisation pairs with observed/imputed strata, and three
regional windows. It runs the same fresh-interpreter RSS probe as
`benchmark_ukbb_dense.py` and `benchmark_finngen_dense.py`, and shares its
Analysis-summary, storage, selection, known-locus, pleiotropic-PheWAS and IVW
report helpers with that harness through `benchmarks/_hybrid_report.py`.
`benchmarks/measure_hybrid_component_split.py` measures how each Analysis
splits between the two components.

**Dense-only shapes.** A Hybrid lookup also resolves every identifier on the
shared variant axis and searches each requested Analysis's Overflow segment, so
a Hybrid lookup time is not what a reader who queries only the reference (panel)
variants pays. `_query_shapes.dense_component_query_patterns` adds the four
shapes that ask the same questions of `q._dense` alone, and `_patterns` times
them beside the common ones:

| Shape | What it reads |
|---|---|
| `regional_dense_only` | the TCF7L2 window × every Analysis, from the Dense Component |
| `regional_one_analysis_dense_only` | the window's panel ALIDs × `GCST006867` |
| `random_lookup_10_variants_100_analyses_dense_only` | 10 panel variants × the 100 random Analyses |
| `random_lookup_100_variants_10_analyses_dense_only` | 100 panel variants × 10 of those Analyses |

Their 100 variants are drawn with `default_rng(0)` from the Dense axis (panel
size `len(q._dense_to_shared)`), not from the shared axis: an off-axis ALID has
no Dense row and would silently shorten the query.

**MR strata.** Each `mr` entry's headline keys (`ivw_beta`, `ivw_se`,
`ivw_se_fixed`, `ivw_pval`, `cochran_q`, `q_df`, `n_instruments`,
`n_instruments_overflow`, `sign_concordant_fraction`, `median_instrument_F`)
describe the instruments `instrument_filter` names: `both_observed` by default,
because an imputed cell's z is shrunk towards zero and understates the effect,
falling back to `all` only when fewer than three instruments are observed on
both sides (`_hybrid_report.default_mr_estimate`). `all_instruments` holds the
same estimate over every instrument, with `n_overflow`, and `strata` holds it
for `both_observed`, `both_imputed` and `mixed` (one side observed, the other
imputed), `null` for a stratum holding fewer than three instruments. Every
estimate is `_hybrid_report.ivw`, with the meaning the other full-scale MR
reports give these names: beta = Σ(bx·by/sy²)/Σ(bx²/sy²), `se_fixed` =
√(1/Σ(bx²/sy²)), `se` the multiplicative random-effects SE (`se_fixed` ×
max(1, √(Q/df))), and `p` the two-sided normal p from `se`. Every instrument
carries `beta_exp`, `se_exp`, `beta_out`, `se_out`, `status_exp`,
`status_out` and the `component` that holds it. `n_instruments_raw` and
`clump_kb` describe the instrument selection, `elapsed_s` the whole pair.

**`regional_windows`.** One profile per `REGIONAL_LOCI` entry — TCF7L2 in
`GCST006867`, FTO in `GCST90029007`, PCSK9 in `GCST90239658`, each a ±500 kb
window around its lead variant. Every shared-axis ALID in the window is looked
up for that one Analysis (`lookup`, so the Hybrid path the report measures), and
the record is `{analysis_id, gene, lead_alid, chromosome, start, end, n_observed,
n_imputed, rows, elapsed_s}` where each row is
`[position, neglog10_p, status, component]` — the p from the `log_ndtr` form that
stays finite at huge z, so a peak is never flattened by a naive tail.

**Artifacts from the OGS-00011 full-scale run:**

| File | Description |
|---|---|
| `opengwasdb_ogs00011_hybrid_benchmark.json` | The measurement: storage by component against the source GWAS-SSF, the build's step records, fourteen timed query shapes (the seven shared, four Dense-only, an off-axis PheWAS, the largest-Overflow bulk read and its Dense control) with p95, repetitions and row counts, per-shape peak RSS from the fresh-interpreter probe, the HM3 extract, the same Analysis's source-file parse for comparison, eight known loci with the component that answered each, two pleiotropic PheWAS, three IVW pairs with their observed/imputed strata, three ±500 kb regional windows, plus the commit, time, and `opengwasdb` path and fingerprint. |
| `opengwasdb_ogs00011_hybrid_benchmark.qmd` | The report's source. It reads the JSON beside it and computes every figure on the page from it. |
| `opengwasdb_ogs00011_hybrid_benchmark.html` | The rendered report, self-contained (`embed-resources: true`) with the code hidden. |

The command that produced the JSON:

```bash
pixi run -e dev python benchmarks/benchmark_ogs00011_hybrid.py \
    --store /data/opengwasdb/stores/OGS-00011/store.opengwasdb \
    --manifest /data/opengwasdb/stores/OGS-00011/work/analyses.tsv \
    --records /data/opengwasdb/stores/OGS-00011/records \
    --output docs/benchmark-output/opengwasdb_ogs00011_hybrid_benchmark.json
```

and the report, rendered from `docs/benchmark-output`:

```bash
cd docs/benchmark-output && pixi run -e report quarto render opengwasdb_ogs00011_hybrid_benchmark.qmd
```

The current artifacts measure the Store published on 25 Nov 2026: OGS-00011's
rebuild (opengwas/opengwasdb-stores#478), with 3,245 Analyses at format 0.2.3.
They were measured at `40446bb0`, the engine that finished that release, from
a worktree put first on `PYTHONPATH`. The harness cannot run on `main` since
#480 removed `HybridStoreQuery._shared_is_on_panel` (#491). The 1 Nov
measurement of the 3,169-Analysis Store is in git history.

`benchmarks/ogs00011_ab.py` is the committed before/after entry point: for each
shape it runs the before tree and then the after tree back to back, each in a
fresh interpreter that imports its own tree's `opengwasdb`, and records elapsed,
peak RSS, the loads at each run's start and end and a sha256 of the answer. Its
`--identity` mode does the same for a lighter public-query set, one tree at a
time.

**Artifacts written for #252:**

| File | Description |
|---|---|
| `opengwasdb_ogs00011_hybrid_252_ab.json` | Interleaved before/after: each shape run on the branch base `f168ef1` and then on the fix's HEAD, back to back, with elapsed, peak RSS, the 1/5/15-minute loads at each run's start and end, a sha256 of the answer, and per-shape time limits. Generated by `ogs00011_ab.py`; every shape's before and after hash is equal. **Not a quiet-node measurement.** |
| `opengwasdb_252_spot_identity.json` | `ogs00011_ab.py --identity` run against the two trees on OGS-00001, OGS-00006 and OGS-00004, with per-query sha256 and row counts, and each tree's commit and `opengwasdb` fingerprint. |
| `opengwasdb_252_segment_order.json` | The release-evidence run of `benchmarks/check_store_segment_order.py` over every registered Ragged and Hybrid Store: per Store the segments checked, entries read, wall time and peak RSS for the `variant_index` sorted-segment rule. **Not a quiet-node measurement.** |

`benchmarks/check_store_segment_order.py` runs only that one validation rule
(the `variant_index` sorted-segment invariant, spec §11/§20), not the whole of
`validate_store`, and reads the array in 1,000,000-cell windows so its peak
memory is bounded. The windows run over the whole sequence, not one Analysis's
segment at a time: a window spans segments, and each cell's Analysis is read
from the offsets. So `entries_checked` is every entry on an ordered Store, and
on a Store with a break, the entries up to the end of the window holding the
first one. `pixi run -e dev python
benchmarks/check_store_segment_order.py --root /data/opengwasdb/stores` is the
command that produced the artifact above.

The repeatable command that produces the three-store identity artifact (the
before tree is a checkout of the branch base `f168ef1`):

```bash
pixi run -e dev python benchmarks/ogs00011_ab.py --identity \
    --before-tree /tmp/252-before --after-tree "$PWD" \
    --identity-store /data/opengwasdb/stores/OGS-00001/store.opengwasdb \
    --identity-store /data/opengwasdb/stores/OGS-00006/store.opengwasdb \
    --identity-store /data/opengwasdb/stores/OGS-00004/store.opengwasdb \
    --output docs/benchmark-output/opengwasdb_252_spot_identity.json
```

---

### `benchmark_finngen_dense.py`

Benchmarks the full-scale FinnGen R13 Dense Store Release **OGS-00016**. It
measures the same seven query shapes on the same fresh-interpreter RSS probe as
`benchmark_ukbb_dense.py` (`benchmarks/_query_shapes.py` holds the shared shape
construction and probe contract, issue #241), so the two full-scale reports are
comparable, and adds the checks a FinnGen release can be held to that a UK
Biobank one cannot:

1. storage against the source `.gz` files, by store component, plus the build's
   own step records (build / top-hits / overview / validate);
2. the bulk shape against the shape the source is laid out for, a single
   `pd.read_csv` of the same Analysis's file;
3. known-locus checks: the lead variants of well-established associations must
   be recovered with the published risk allele and genome-wide significance;
4. a PheWAS of two pleiotropic variants across all Analyses; and
5. three IVW Mendelian randomisation pairs run end to end through the store.

Cell-by-cell agreement with the source files is a separate, heavier harness:
`validate_finngen_source_fidelity.py` below. The benchmark refuses to report a
compression ratio when any source file is missing, rather than dividing by a
partial total.

**Output files written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_ogs00016_finngen_benchmark.json` | Query timings + memory + storage + known loci + MR |
| `opengwasdb_ogs00016_finngen_benchmark.qmd` / `.html` | Rendered report. **Not** linked from `docs/index.html`: #237 holds the `[1000, 1000]` report back until the rechunked store is benchmarked. |

**Usage** (run from the repo root, on the machine holding the store):

```bash
pixi run -e dev python benchmarks/benchmark_finngen_dense.py \
    --reps 5 \
    --store /data/opengwasdb/stores/OGS-00016/store.opengwasdb \
    --source-dir /data/opengwasdb/raw/finngen-r13/releases/r13-full/source \
    --records /data/opengwasdb/stores/OGS-00016/records \
    --output docs/benchmark-output/opengwasdb_ogs00016_finngen_benchmark.json
```

`--skip-rss` drops the memory probes for a timings-only run. One Analysis's
bulk shape on OGS-00016 takes roughly a minute and peaks around 23 GB RSS, so a
full run is long and is usually started in the background with its log in
`/tmp`.

---

### `validate_finngen_source_fidelity.py`

Compares a FinnGen R13 Dense Store Release cell by cell against the source files
it was built from. `opengwasdb validate` checks a store's internal consistency;
it never opens a source file, so this harness closes that loop: for each sampled
Analysis it parses the whole source `.gz`, matches every row to the store's
variant axis with its own allele-pair matcher (deliberately not the builder's),
decodes the store's cells through the public query API, and compares `z` against
`beta / sebeta`, `se` against `sebeta`, and `eaf` against `af_alt` (or
`1 - af_alt` when the orientation is flipped). It reports source rows with no
cell, store cells with no source row, and disagreements about missingness.

The gates come from the encoding the store declares in its manifest (ADR 0037):
`z` within half a step of its int16 fixed-point scale, `se` within the ADR's 1%
ordinary-cell bound, and `eaf` within the half-step of its int8 residual code. A
store that fails any gate exits non-zero after writing the record, so a partial
pass cannot be mistaken for a clean one.

The sample is fixed by the harness: six named anchors (the two
inverse-rank-normalised quantitative traits, the flagship endpoints, an endpoint
and its `_WIDE` twin, and the smallest case count), `--n-random` further random
Analyses drawn with `--seed`, or an explicit `--analyses` list. Each source's
SHA-256 is checked against the build manifest unless `--no-checksum` is passed.

**Output file written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_ogs00016_source_fidelity.json` | Per-Analysis cell counts, gate errors and verdicts |

**Usage** (run from the repo root, on the machine holding the store and sources):

```bash
pixi run -e dev python benchmarks/validate_finngen_source_fidelity.py \
    --store /data/opengwasdb/stores/OGS-00016/store.opengwasdb \
    --source-dir /data/opengwasdb/raw/finngen-r13/releases/r13-full/source \
    --manifest /data/opengwasdb/stores/OGS-00016/work/analyses.tsv \
    --output docs/benchmark-output/opengwasdb_ogs00016_source_fidelity.json
```

A shorter run is possible by narrowing the sample, e.g. `--analyses
finngen-r13-BMI_IRN` (or `--n-random 0`), which is the form used to check the
harness still runs after a change. The full sampled run reads one whole source
file per Analysis plus the 21-million-row variant axis, so it is slow and
memory-hungry.

---

### `benchmark_se_residual_queries.py`

Compares physical-SE query latency between the format-2.0 `float16` release
and its format-3.0 residual-`se` twin (ADR 0037 section 3, #118). Takes the
**before** store path and the **after** store path as positional arguments;
both must be real Store Releases with top-hit indexes, because the script
picks its Analysis, variant and region from the first store's own top hits.
The regeneration command for the current FinnGen R13 pilot evidence is
recorded in `docs/benchmark-output/opengwasdb_se_residual_implementation.md`
and reproduces:

```bash
pixi run -e dev python benchmarks/benchmark_se_residual_queries.py \
  /data/opengwasdb/wip/rebuild-117/finngen-r13__r13-pilot-20 \
  /data/opengwasdb/wip/rebuild-117/finngen-r13__r13-pilot-20-se3-benchmark \
  --repetitions 5 \
  --output docs/benchmark-output/opengwasdb_se_residual_implementation.json
```

The float16/after pair must be **copies of the same release** at the two
formats: the comparison is meaningless across different stores. Each store
record carries that store's `format_version` and `encoding`, so the JSON
cannot be mistaken about which format a latency column describes.

---

### `benchmark_completion_calibration_variable_n.py` (#595)

Calibrates variable-N Reference Completion with held-out observed associations. For each
selected Analysis and LD block of an **Observed-Only** release, it hides a fifth of the
observed rows. The holdouts are scattered or in windows of 40 consecutive rows, and both
schemes run on every pair. The production completion (`completion.block.run_block`, through
the pinned Dense reader) imputes them under two reference-N rules on the same holdouts:
- `old`: `sample_size`;
- `corrected`: the largest stored N over both components.

The fills are compared with the hidden truths:
- achieved against predicted r2 by band;
- SE on the reference-N scale;
- beta slope;
- beta by MAF bin, and the effective N (N_ref × r2) against the observed N, by band;
- interval coverage and, apart from it, fill coverage, each with its denominator. Fill
  coverage counts each hidden target as filled, below its Observed MAF Floor, gated
  (r < `min_cor`), without r from a fit (`no_r`), unfitted as the fit returned none
  (`fit_none`; production records no r for both, so the harness watches the fit) or
  dropped (scored, but code 0 or not admissible, which production removes before its fill
  rows);
- false and missed hits, in every cell, with their denominators.

Each T measure of the verdict's cell carries a 95% cluster-bootstrap interval (clusters
are Analysis × block, drawn with replacement, a repeated cluster counted each time). The
draws are made in one process, in order, from the seed; their statistics are computed in
batches across `--workers` forked processes, each draw gathering only the columns its
statistics read (`METRIC_COLUMNS`, `SIGNAL_DTYPE`), never the target rows, so the result
is byte for byte the one process's. The
old and corrected rules are paired on the same targets: the two rules hold out the same
rows, and a target held out under one rule only stops the run. A target keeps its
corrected N stratum under both rules, so a target that the changed reference N moves
between strata is compared with itself; how many moved, and where, is reported. Each
paired cell gives both rules' fill coverage and signal counts and their differences, and,
on the targets both rules filled, matched by identity, each measure on the targets in its
own band or range under both rules: band by band (`BINS`) every measure and its
difference, then the T measures, T1 on common band members and T3, T4 and each part of T5
on their own predicted-r2 ranges, with intervals in the verdict's cell. A target whose
score moves it between bands is counted (`moved`) and compared in neither band, so a
difference is never of different targets; one crossing a gate's edge inside its band
(0.571 to 0.630 crosses T5's 0.6) stays in its band and leaves that gate alone. Each rule's own strata and bands are reported apart (`measures`).

The measures are split by N stratum and class:
- A: reference N changed;
- B: reference N unchanged;
- C: no N, the controls.

Classes A and B are also reported each in its own cells, apart from the pooled A and B
(`variable_n`) the verdict reads; they never gate.

A control whose answer differs between the rules stops the run; the controls count as
identical only once classes B and C were each compared informatively in each scheme: a
pair with a defined r and a fill at a hidden target. A pair with nothing held out, no r or
no prediction at a hidden target compares nothing. Class A, whose reference N changed, must
feed a judged gate in the verdict's population in each scheme (`contribution`, by class
and gate): a target in a T1 band judged pass or fail, or in a T3, T4 or T5 range with
enough evidence. A fill in a band reported only (below 0.5), sparse or undefined is a
prediction, not evidence. The pooled A and B measures are unchanged. Equal estimates have
no regression or correlation: `constant` reads equality from the values, since rounding
leaves 240 copies of 0.1 a std of 1.4e-17. A block that did not load, an
empty result (its eigensystem did not load) or a selected Analysis without a completion
row also stops the run. Pairs with too few eligible rows, or too few tags once masked,
are counted with their reason. A target of a variable-N Analysis needs stored N of its own.
`evaluate` and `zscale` gather every fit they ask of a block (rules, schemes, production
counts, scales) and run them on one read of it: its verified eigensystem and its observed Z,
SE, EAF and stored N at the selected Analyses' columns alone, shared by all its fits, the
distinct blocks split over `--workers` forked processes (`Harness.fit_all`), the results the
one process's, in its order. The panel's chromosomes are prepared across the
same workers, one a process, and kept in panel order (`PanelBlocks.prepare`). A block that is both an extension block (E) and a signal block
(S) is kept as read through the extension decision, and the extension reads only the
columns S did not. Isolation is tested from the release files on: a copy of a
synthetic Hybrid whose stored Z, SE and N are rewritten at the hidden targets, opened
afresh, gives the same frozen metadata and the same fills under both rules; only N above
the largest, which is fixed metadata read over every row as production reads it, moves the
reference N, and a plan drawn before is then refused. The z-scale sensitivity (`zscale`) is reported by class,
apart from accuracy. Helpers: `_calibration_shared.py` (bands, MAF bins and measures
shared with #579), `_variable_n_holdout.py` (holdout, masking, comparisons, tolerances,
offered verdict) and `_variable_n_plan.py` (the protocol, selection and the evaluation
gate).

**Tolerances: owner ruling of 17 Dec 2026**
([#595](https://github.com/opengwas/opengwasdb/issues/595#issuecomment-7814335688)). The
owner approved the proposed tolerances, and they are the defaults of `Tolerances`:

| Gate | Criterion |
|---|---|
| T1 r2 overstatement | ≤ 0.05 for bands from 0.8, ≤ 0.10 from 0.5 to 0.8; understatement ≤ 0.10 |
| T2 weighted mean calibration gap | ≤ 0.05 scattered, ≤ 0.08 contiguous, scores from 0.5 |
| T3 median scaled SE ratio | 0.90–1.20, scores from 0.5 |
| T4 beta slope | 0.90–1.10, scores from 0.8 |
| T5 interval coverage | ≥ 92% from 0.8, ≥ 80% from 0.6 to 0.8 |
| T6 false significant hits | ≤ 5% of at least 20 imputed hits; fewer is inconclusive |

The ruling also fixes how the gates are applied:
- The gates judge targets observed at N ≥ 90% of the reference N (protocol D2). The
  lower-N strata are reported separately and never gate.
- T6 is judged under the corrected rule on classes A and B, full N, MAF ≥ 1%, random and
  signal blocks together, and each scheme on its own hits: one scheme cannot rescue the
  other. Every other cell is reported only.
- A band with no achieved r2 (no correlation) is undefined: inconclusive, never a fail.
  A material sparse or undefined band calls for the extension whatever any other band
  shows.
- A band is judged only with ≥ 200 targets, ≥ 5 Analysis × block clusters and ≥ 3
  Analyses. A sparser band is reported but not judged. The harness holds every gate to the
  same minima on its own targets: T3 (scores from 0.5), T4 (from 0.8) and each part of T5
  (from 0.8; 0.6 to 0.8), reported apart. A gate short of them is inconclusive, so a
  single perfect target cannot pass it. The protocol exempts an immaterial sparse band of
  T1 only; T3–T5 have no such exemption here (a conservative reading, for the owner).
- In the verdict's cell a gate passing at its point estimate is inconclusive without a
  complete interval: all 1,000 planned draws must give its statistic. Draws where it is
  undefined or not finite are counted apart, never redrawn or replaced. So is T6, which
  cannot pass on one pair's hits. A failure stays a failure; without a complete interval
  it is not labelled uncertain.
- If a sparse band from 0.5 holds ≥ 5% of production's fills, the random blocks are
  extended once, with the plan's 40 predefined blocks `E`. An E short of 40 (a panel with
  too few autosomal blocks left) is not run: the first summary, inconclusive, stands. Only E is run, and summarised
  with R's evidence. The bands that called for the extension stay required, whatever the
  new production shares: if one is still sparse, it stays inconclusive. An unknown share
  counts as material. An Analysis's targets in an extension block that is one of its own
  signal blocks stay in S, and never enter accuracy; nor do its full-tag fills there enter
  the production shares a sparse band is weighed by.
- Fill coverage and interval coverage are reported separately.
- Each ancestry and each scheme is evaluated separately, with 95% cluster-bootstrap
  intervals.

Each result records its tolerances, its bootstrap draws (1,000) and whether they are the
approved ones. Only a protocol sets them; the command line offers neither, and a test
protocol's other values are recorded as not approved, so its verdict is never PASS.

The verdict is PASS only on complete passing evidence, identical controls, approved
inputs and approved tolerances, and, in each scheme, an estimable comparison of class A's
own targets, of class B's own and of class C's own in a band or range the verdict judges
(`class_a_informative`, `class_b_informative`, `class_c_informative`): an achieved r2 in
a judged band or a beta slope in a judged T4 range, each on at least three of the
class's targets there, every value finite, the residual degree of freedom a regression
needs (`MIN_REGRESSION_TARGETS`). One target, two (any two distinct pairs correlate
perfectly, whatever their signs), or targets imputed alike never give one. Class C is
never pooled with A and B; its comparison is only checked for being estimable there
(`control_contribution`). The identity checks of B and C stand apart from this. Any fail is FAIL, and anything else
is INCONCLUSIVE, naming each requirement unmet (`unmet`). A FAIL names
its uncertain measures (intervals reaching the pass region), and those the controls fail
too (not N-specific). Results are strict JSON: an absent measure is null, never NaN. The verdict
is offered for the owner's agreement. The ruling approves no real input and no evaluation:
**any bounded input rebuild and the real evaluation need separate approval**, and no
publication is authorised.

The selection, seed, model (the EUR cap of 200, `min_cor` and `thresh`), exclusions,
forced Analyses and tolerances are `PROTOCOL_595`'s, bound to the protocol document's
sha256; the command line offers no other. `_variable_n_plan.py` is the one owner of
drawing a plan and checking one. `plan` draws an unapproved plan, for every ancestry of
the protocol, at a committed engine revision. It records:
- each Analysis left out, with its reason (the protocol's exclusions, not completed by
  production, or no usable sample_size, read by production's `sample_size_reference_n`,
  so a blank one is left out rather than crashing the census), each class's population and
  the Analyses drawn from it, A, B then C from one stream `default_rng([595, 0, store_no])`. Production's own `impute_set` decides what it completes: the ancestry filter
  less the protocol's exclusions, named not imputed as the completion names them;
- R, exactly 40 autosomal blocks (a Store with fewer has no plan); E, the 40 extension blocks, from the rest; and S, up to 5 blocks
  per class-A Analysis outside R, by descending peak |z| with ties in genome order. A
  signal block that the extension also drew stays that Analysis's signal block: its
  targets are counted once, in S, and the number left out of E is named;
- the content of every file of the release (planes, maps and indexes included; a linked
  directory followed and bound, one reached twice refused), the byte genome and the
  panel's own gate digest;
- each selected Analysis's frozen metadata: scope, sample_size, reference N under each
  rule and Observed MAF Floor. These are fixed metadata, read over every row as production
  reads them, never training inputs;
- every Analysis's Observed MAF Floor and where it came from (`floors`: `source` and
  `values`, each floor's text in `analysis_index` order): `recorded`, as the build recorded
  them in `analyses.tsv` (#568), or `derived`, for a release built before #568 that records
  none (OGS-00011's 13 Dec release). Derived floors are production's: a Hybrid's each the
  lower of its Dense Component's grid floor and its Overflow's (`release_floors`, the rule
  and Analysis order `complete-hybrid` applies through `_floors_to_derive` and
  `also_observed`), a Dense release's its grid's. They are derived **once, in `plan`**,
  in the release's band pass (`release_values`) over `--workers` forked processes;
  `evaluate`, `zscale` and each Store's process read them back from the plan, bound by its
  sha256 and the release's content digests, and never derive them again; a plan without
  derived floors for a release that records none is refused.
- every Analysis's largest stored N over both components (`largest`: `source` `derived`,
  each Analysis holding N with its largest, in `analysis_index` order): no build records
  one, so it is always derived, in the same band pass as the floors, and read back the
  same way. The pass reads the grid's planes once, by row of shards (z and eaf in
  half-shard column blocks only where floors are derived, the `n` codes whole): a shard's
  chunks lie in Morton order, so a narrower band of rows fetches the gaps between its
  chunks too (one shard row of OGS-00011's z: 349.7 MB stored, 518.9 MB read by
  5,000-row bands). The Overflow is read by contiguous chunk run, each run's bounds
  set before any cell is read: where floors are derived its `z`, `se`, `eaf` and `n` once each,
  every cell judged by the owner's association check (`classify`; a band holding an invalid
  cell, a partial one among them, is refused as `sequence_floors` refuses it), the EAF
  baseline read once, by chunk run across the workers, and held for every share; the
  exception table read forward a band at a time, each share's cells cut by its chunks, so
  a share holds about a band's entries and a chunk is read by at most the two shares it
  borders, and MAF and N
  reduced per Analysis span, never per cell; else its `n` plane alone, once. Each band's codes are reduced per Analysis to its least and largest
  held code and given to the owner (`LargestSampleSizes.add_codes`), which refuses an
  unreadable code as `grid_largest_sample_sizes` and `sequence_largest_sample_sizes` do;
  the shares are joined by `larger_sample_sizes` and `ObservedMafFloors.lower`. Recorded floors are read from
  `analyses.tsv` and must equal the plan's. Never floored over a Hybrid's Dense Component
  alone. A replay derives the floors of its own input only if it records none (the AFR
  replay's does).

`evaluate` and `zscale` read the plan once and stop unless all of these hold:
- its sha256 is given and matches the bytes read;
- it covers each ancestry of the protocol once, and is complete and the protocol's: classes
  A, B and C each selected and disjoint, frozen metadata of each Analysis's own class,
  unique autosomal blocks, R the protocol's count, R and E apart, no S block in R, no set
  over its count;
- every Store in it is marked approved;
- the engine revision is the plan's (the commit and the fingerprint of the `opengwasdb`
  actually imported), with no uncommitted change. The run's revision is fixed as it
  starts and holds the whole run: each Store's process, which imports the code afresh,
  checks its own against the plan's before it opens the release, and refuses a mismatch
  by name; and a record is not written once the revision has changed since the start (a
  commit, checkout or re-lock mid-run), so Stores run on other code are never pooled
  under one revision. Each record carries the run's revision (`engine_rev`) and the
  plan's (`plan_engine_rev`) beside `plan_sha256`; a replay's, the inputs'
  (`inputs_engine_rev`) beside `inputs_sha256`;
- drawn again from the open release, the plan is the same: content digests, panel digest,
  exclusions, populations, selection, frozen metadata and blocks. The plan's word is never
  taken for its own membership. The signal stratum's peaks are read from the z plane alone,
  at the selected Analyses' columns and the blocks' matched rows grouped by row of shards,
  each band read once for every block it holds, the bands split in contiguous runs over
  `--workers`. Where `plan` derives floors, the peaks of every Analysis come from the
  floors' own read of z in the band pass, and nothing reads z for them again. On
  evaluation the Z this redraw reads of the blocks the plan fits (R, S, E) is kept, and
  their fits' reader is served it (`_ServedZ`), so no fit reads a Z cell the redraw read.
  Binding the content hashes the whole release twice
  (plan and evaluation), file by file over `--workers` forked processes, the digest the
  one process's. With the files in the page cache, OGS-00011 (149 GB) took 140 s in one
  process and 18.5 s over 16 workers; OGS-00032 10.5 and 2.3 s; OGS-00033 15.1 and 2.8 s
  (`resume-20/private595-logs/fix4-digest-*.log` in the #579 orchestration directory).

Each Store of `evaluate`, and of `zscale` (its record `stores` by label, `complete` and
`pending`, as `evaluate`'s), runs under its own limit, `Protocol.store_hours` (3 h,
protocol §10), in a spawned process of its own (`_variable_n_supervise.run_supervised`): its verification,
fits, eigensystem loads and bootstrap summary all count, and the parent waits for its
result no longer than the limit: one absolute deadline until every byte of the result is
received (a reader thread takes it off the pipe and records the monotonic time it had it
all; the parent waits on that thread and accepts only an outcome received by the deadline,
however late the parent itself wakes), so a result that starts arriving before the limit
and pauses midway, or completes just after it, is stopped at the limit, never accepted
late. A limit checked between calls could not stop a call already
under way. At the limit the parent kills the Store's whole process group, wherever
it is, so nothing it started outlives it; the child also kills its group if its parent
dies. A record marked `complete: false`, naming the Stores still to come, is written after
each Store; a Store reaching its limit writes the finished Stores and the aborted one by
name (`aborted`, with its reason and the limit), with no result of it, and stops the run
non-zero. A Store that fails is named with its error (`failed`) and the error raised in the
parent as itself, the child's traceback a note; a process that ends with no result is a
`StoreFailed` naming its exit code, as is a result the parent cannot read. The group is
killed before its leader is reaped, so no signal reaches a reused process id. Only a run that finishes writes `complete: true`. Each
record, of every command, replaces the last whole or not at all (`replace_record`), and is
private to the user who ran the command, readable and writable by no one else, from its
first byte on: an unpublished research record. It is staged beside `--out` in a file of a
unique name `mkstemp` creates, set to 0600 on its descriptor before its first byte (so a
restrictive umask cannot leave the run unable to replace its own snapshot), flushed, and
renamed over `--out` with that mode; no mode, group or ACL is set after the write, so
neither the umask nor a directory's inherited ACL widens it. A new `--out` is 0600, and so
is an existing one once replaced, whatever its mode, group or ACL had been: to share a
record, review it and share a copy.

`--out` is checked before any Store is opened or any input hashed, once the command's
input document is read (and, for `evaluate`, `zscale` and `replay`, verified against its
sha256), and again before each record replaces it. It is refused (`PlanRefused`) if it is
one of the inputs that document declares (the document itself, a byte genome, a refit
table) or lies within one (a Store, a panel's `ld_dir`, a completed release, a probe's
dumps): a report never replaces what the run reads (protocol §10), as `zscale --out
plan.json` once replaced the approved plan. `--out`'s components are followed in
filesystem order, as the kernel takes them: a link's target replaces the link where it is
met, and `..` climbs from the directory actually reached, not from the text before it.
`--out` is refused if it ends at an input file or within an input tree, resolved, or if
any link it follows on the way lies within an input tree, wherever the path goes after
it: a release may hold linked directories, and a path that follows one has entered the
Store, so `<store>/data.zarr/z/c/0/0` is refused though `z` and `c` both link out of the
Store. A linked parent that leads into an input is refused, as `--out` ends in it. Only `--out`'s
own components are examined, never the input trees, so a path that follows no link
inside an input and ends outside every input is an ordinary output: a report beside a
Store, one reached by climbing out of a Store through its ordinary directories (`..`),
and the target of a Store's linked directory named by its own path.
More than 40 links along `--out` is refused (`ELOOP`). It is
refused as well, before the first Store runs, if its directory cannot be opened, written
and searched (`EACCES`), or an existing `--out` is one the user may not write (`EACCES`),
a directory (`EISDIR`) or a symbolic link, FIFO or device (`EINVAL`), which a rename would
replace rather than write. A write that fails before the rename, on a full disk or a
file-size limit, removes the stage and raises, the last whole record in place. The rename
is the commit point: if the directory's flush fails after it, the error is raised and the
new record is in place whole, but whether it survives a crash is uncertain; nothing is
rolled back and no recovery copy is kept. Each
Store's process imports the harness afresh, a few seconds against an evaluation's hour.

`replay` reproduces or explains the AFR regression (protocol §9, Z1 and Z3) on the
comparison inputs, apart from accuracy: it is labelled outcome-selected and gives no
verdict. Given the Observed-Only input, the old- and corrected-rule releases completed from
it, and the dumped fit inputs with the table `dryrun/587-refn/refit.py` printed of them
(required: the refits are part of the evidence), it reports:
- the refit of every dump against that table, to its 3 decimals (Z1); each mismatch, and
  each dump or line missing from the other side, is written with both sides, an undefined
  r as null, so a failed replay reports why;
- the public completion with nothing hidden under each rule against that rule's release,
  r and imputed count block for block, on the blocks whose imputed count differs between
  the releases and the control blocks named (Z1, "18 + 3 blocks"; r moves on every block
  of a rescaled Analysis), every expected pair present or named missing;
- each Analysis's stored fills (`stored`): the cells each completed release holds
  imputed, read a window at a time through the Association Reader and compared by
  canonical variant identity (CPRA), never by row or block, so a shifted axis or block
  changes nothing: how many each holds, how many the corrected retained, lost and gained,
  with the first 20 of each difference. A release not Reference-Completed, a layout other
  than Dense or Hybrid, an absent Analysis, unjoinable keys, a key held twice or cells out
  of variant order are refused. Each lost cell is attributed by its CPRA to the block
  whose old-rule replay filled it, and each gained cell to the corrected rule's
  (`attribution`); a cell no replayed block filled is `unassigned`, one two blocks filled
  `ambiguous` (spec §12: agreeing fills of overlapping blocks are one stored cell), and one
  a block that was not replayed could have filled `unexamined`, each counted and the first
  20 named, and each block an ambiguous or unexamined cell could be owned by counted among
  its `candidates`: no owner is chosen. Replay picks blocks by changed attempt counts, and
  an overlapping block can share a lost cell with an unchanged count, so every block that
  could fill a changed cell is first found (`plausible_holders`): each attempted block (a
  `completion_quality` row with imputed attempts under either rule) that can fill a CPRA a
  replayed block can, by the panel's own keys less ceded endpoints, and each attempted
  block whose gate changed. Those not replayed are named (`unexamined_blocks`); they are
  not replayed, so a cell they could fill is withheld from any owner. The replayed blocks
  that can hold a cell no replay filled are its `possible` owners, whether the cell is
  unassigned or, as an unreplayed block can also hold it, unexamined. A side whose replayed blocks filled
  nothing leaves every cell of it unassigned. Beside the stream only the replayed
  blocks' fill keys are held. The replayed fills a release does not hold imputed are
  counted by rule and block (`not_held`: overwritten by a crossover's observation, or held
  missing, spec §12);
- the releases' own account per Analysis: blocks whose gate the corrected rule failed
  (r under the gate, or none), admitted or unchanged (a block without r, or under the
  gate, under both rules is unchanged); of the failed, those to which stored losses are
  attributed (`lost`, with `lost_cells` by block) and, apart, those that lost no stored
  fill (`zero_loss`: no old fill, or only attempts a crossover overwrote, and no unmatched
  lost cell it could hold); the candidates of an ambiguous or unexamined loss and the
  possible owners of an unassigned one (`unresolved`, never `zero_loss`); whether every
  loss is attributed (`loss_complete`, with `unattributed`: the unassigned, ambiguous and
  unexamined counts, candidates, possible owners and examples); a stored loss on a block whose gate did not fail (`lost_elsewhere`); the
  blocks to which stored gains are attributed (`gained`) and, apart, openings that gained
  nothing (`zero_gain`), with `gain_unresolved` and `gain_complete` likewise; the
  blocks whose count changed with the attempts there under each rule, and in all
  (`attempts`, `attempted`: `completion_quality` counts attempts, which a Hybrid crossover
  can overwrite with an observation, spec §12, so they are a diagnostic, never read as
  fills held); its replayed r by rule and block beside its reference N under each rule,
  and whether each replayed pair's codes rose, fell, stayed, had no fills or filled other
  targets, compared target by target;
- whether the regression is reproduced (`reproduction`), bound to what the comparison
  observed (`PROTOCOL_595.regression`), each part named: every expected pair agrees; the
  21 dumps refit to the table, each at both reference Ns to the r replayed on its own
  block under the rule of that N; GCST90239668's stored losses are attributed to exactly
  18 blocks whose gate failed, 3 of them without r, none to another block, and every lost
  or gained cell to one replayed block (`fills_attributed`: none unassigned, ambiguous or
  unexamined); with a loss unattributed neither
  the block count nor its undefined subset is judged, and with a gain unattributed no
  absence of gains is;
  it gained fills on no block (a gate opening without a fill is not a gain); its stored
  fills lost exactly 19,783 cells and gained none, so every other is retained
  (`fills_lost`, `no_fill_gained`). A block whose attempts changed only as a crossover
  overwrote them is not a lost block, whatever its attempt counts; GCST90239674
  changed no attempt count and kept the same stored fills (`control_fills_kept`); and on
  3 control blocks the Analysis's codes rose and the control's
  stayed identical (protocol §9). Which blocks and dumps those are is an owner-approved
  `BlockInventory`'s: `PROTOCOL_595`'s is `AFR_INVENTORY`, approved by the owner on
  21 Dec 2026 (opengwas/opengwasdb#595, comment 7905813112). It was transcribed read-only
  from `dryrun/587-refn`'s artefacts, not from its report: the 18 blocks whose imputed
  count went from more than 0 to 0 in the two completed releases' `completion_quality`
  (no other count changed), the 3 of them without r under the corrected rule
  (`16/24344311-26119504`, `20/12037214-13707828`, `6/135614756-138017959`), the 3 control
  blocks (`1/102190802-103548953`, `1/103548953-105886179`, `1/105886179-109703087`), and
  the 21 dumps and rows of `refit.txt`, each named for its block. A protocol without an
  inventory reports a replay matching every count `unverified`, never reproduced; none is
  inferred from its inputs.
  Any other change is never reproduced;
- holdouts of the Analysis on the blocks that lost its stored fills (`lost`), rejected and
  undefined-r apart, by rule and scheme, with fill coverage and the accuracy of what was
  filled (Z3); a gate change that lost no stored fill, a crossover-only block included, is
  not among them. Z3 runs only on a complete loss population: with a loss unassigned,
  ambiguous or unexamined it is withheld (`withheld`), no block read, and the unresolved
  blocks, counts, candidates, possible owners and examples are reported in its place.

`replay-inputs` records the inputs unapproved, at a committed revision, and refuses inputs
other than the frozen regression's (its Analysis, control, 3 control blocks, the
inventory's, reference Ns 29,612 and 99,432, scales 1, 3 and 10,
each in that order, the order of the refit table's columns):
the paths, the Analysis, controls and control
blocks, and the content of the release, the byte genome,
both completed releases, each probe dump and the refit table, with the panel's digest.
`replay` reads that record only under its sha256, once the owner has marked it approved,
and refuses it if any input has changed since. It has run only on synthetic stand-ins (a
fit whose r follows the scale of z~), whose two-block panel has no control block, so the
synthetic round trip is never called reproduced; on the real AFR inputs it needs the
owner's approval, as the evaluation does. The synthetic panel's second block holds only a
crossover target, so its one attempt is lost while no stored fill is: it is `zero_loss`,
outside the undefined subset and Z3, and its attempt is `not_held`. Its two blocks share
no fillable CPRA, so none is left unexamined and Z3 runs; overlapping blocks are tested
on fills merged by production's own merger (`apply_fill_batch`). Z2, the z-scale breadth
on R, stays `zscale`.

**Order.** The inventory is part of the code, so it was committed before any `plan` or
`replay-inputs` is run: both bind the engine revision, and a later commit makes every
plan or inputs record drawn before it invalid (`load_plan`, `read_replay`).

**Approval.** `approved` is set by hand, in a plan on each Store and in replay inputs on
`replay_inputs`, and only together with an `approval` beside it naming the owner's
approval comment (for example `opengwas/opengwasdb#595, comment <id>`): at a plan's top
level, and in `replay_inputs`. The record's sha256 is then taken again. Each result
records that reference beside the sha256 it ran under (`plan_approval`, `inputs_approval`;
null where none was given).

**Usage**, once the owner has approved the inputs (`stores.json` gives each Store's
`label`, `root`, `ld_dir` and `byte_genome`):

```bash
H=benchmarks/benchmark_completion_calibration_variable_n.py
pixi run -e dev python $H plan --stores stores.json --workers 16 --out plan.json  # unapproved draft
pixi run -e dev python $H evaluate --workers 16 --plan plan.json --plan-sha256 <sha256> --out result.json
pixi run -e dev python $H zscale --workers 16 --plan plan.json --plan-sha256 <sha256> --out zscale.json
pixi run -e dev python $H replay-inputs --store afr.json --analysis GCST90239668 \
  --control GCST90239674 --completed old=<base release> --completed corrected=<new release> \
  --block <control block> --probe <dumps> --refit refit.txt --reference-n 29612,99432 \
  --weight-n 29612 --out replay-inputs.json  # unapproved draft
pixi run -e dev python $H replay --inputs replay-inputs.json --inputs-sha256 <sha256> \
  --out replay.json
```

It has been run only on the synthetic fixtures of `tests/test_completion_calibration.py`.

---

### `benchmark_completion_calibration.py` (#579)

Calibrates Reference Completion on the Pan-UKB EUR panel against the fit size. On real
Dense Store Releases and the composite EUR panel blocks in each Store's completion
checkpoint, it holds out 20% of each sampled Analysis's observed variants in a block,
imputes them with the production fit at 200 and at 500 eigenvectors, and scores them with
`predicted_r2` on the 95% basis and on the fit-sized bases. It also converts the imputed z
to beta as completion does, and times each fit and score in production's shape (every
observed tag, every unobserved target, PR #577's per-tag-set memo). With `--rates` it reads
each named completion's observed rate from its checkpoint.

**Output file written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_579_completion_calibration.json` | Aggregates only: calibration by band, fit-size gains, beta accuracy, histograms for the figures, timings, rates |

The report `opengwasdb_579_completion_calibration.qmd` reads it. **Usage**, on the IEU
compute node where the Stores and checkpoints live:

```bash
pixi run -e dev python benchmarks/benchmark_completion_calibration.py \
    --store OGS-00009=/data/opengwasdb/stores-0.4.0/OGS-00009 \
    --store OGS-00017=/data/opengwasdb/stores-0.4.0/OGS-00017 \
    --rates OGS-00009=/data/opengwasdb/stores-0.4.0/OGS-00009 \
    --rates OGS-00011=/data/opengwasdb/stores-0.4.0/OGS-00011 \
    --rates OGS-00012=/data/opengwasdb/stores-0.4.0/OGS-00012 \
    --rates OGS-00017=/data/opengwasdb/stores-0.4.0/OGS-00017 \
    --blocks 40 --analyses 16 --nproc 40 \
    --out docs/benchmark-output/opengwasdb_579_completion_calibration.json
pixi run -e report quarto render docs/benchmark-output/opengwasdb_579_completion_calibration.qmd
```

A Store root without a checkpoint's `cpra-panel/` stops the run. The checkpoint is a
completion's working state and is deleted when that completion publishes, so the run
reproduces only while one exists.

---

### `benchmark_hybrid_finalisation.py` (#591)

Where a Hybrid completion spends its time after the LD blocks, on bounded worlds that need
no production data, and the baseline #592-#594 are held to.

**The worlds.** `_hybrid_world.py` writes each world (a Byte Genome, a dbSNP table, a
panel keyed on read, GWAS-VCFs) and builds its Observed-Only Hybrid with the package's own
extraction and `build_hybrid_from_vcf_manifest`. A world holds Overflow observations
crossing onto fills, onto failed and onto skipped cells, an Analysis left Observed-Only by
name, code-range exceptions, Analyses whose N varies (the narrow `n` grid), off-panel
controls and enough backbone rows for six 100,000-row shards. `sparse` and `dense` put the
blocks across every row shard or inside the first, which also changes every site's values
and which blocks the fit fills; `no-crossover` leaves the crossover sites off the panel,
which changes every block's LD problem. Each world is its own workload: the control shows
the path with no crossovers, and a crossover cost is never a difference between worlds.
A world's inputs are byte-identical wherever it is built (`inputs_sha256`); a world is
reused only after every file is read again and found as recorded. The variant reference
the world extracts is not an input, but its digest is in the built Store's manifest:
`extract-variant-reference` stamps each of its two gzip members with the wall clock, so
for each frozen world the generator writes the frozen members' mtimes into it after
extraction, and stops unless the file is then the frozen one byte for byte, its digest
the frozen manifest's (#592; any other change is refused, and the extractor is
unchanged). The GWAS-VCFs are written by the world's own writer, not `tests/pass2_fixtures.write_vcf`: that writer sits
in the test tree (beside pytest and `extraction_fixtures`), which a benchmark does not
import, and takes ES where the world writes ES from z.

**What is measured.** Each completion runs `complete_hybrid_store`, unchanged, in a fresh
interpreter with BLAS at one thread. The harness wraps the completion's own functions for
the run and charges each exclusively along its call path, so the phases partition the
wall time: the Dense pass's axis, LD blocks, merge, band write, finalise and its Dense
Top-Hit build; Overflow and prior-state reads; mapping and crossover selection; encoding;
each plane's `write_shard_cells`; side tables; the `n` grid; records; the Dense Top-Hit
build after the fold, the Overflow's, the hit counts and the Variant Index; the Overflow
rebuild. Each phase records wall and CPU time, the workers' CPU, `/proc/self/io`, the
workers' block I/O, the Store's shard writes and their bytes (`count_shard_writes`) and
the peak RSS of the process tree. Each run's headline figures are its total, its LD block
time and throughput (imputing Analysis-block pairs a second), its combined finalisation
(everything after the LD blocks, the Dense pass's band write and index included), its
Dense index builds and its `analyses.tsv` writes.

**#592's seam** was `store.arrays.write_shard_cells`, which grouped a plane's cells by
shard with one comparison of every coordinate per touched shard, plane by plane. Since
#592 the fold partitions its cells once per placement (`store.shard_groups.ShardGroups.of`)
and `store.arrays.write_shard_groups` reads each touched shard's band, patches it and writes
it whole, for every plane of that placement. The harness times both, charged to the fold
phase that calls them (a plane write, `se_exact` or the `n` grid), so no time moves between
categories; it counts `partitions[<shape>/<shards>]` and `partition_groups[...]` per
placement, `shard_groups[<plane>]` per plane, and the whole-shard writes and bytes per array
from the Store's recorder. The baseline's `write_shard_cells[<plane>]` paths keep their
category.

**Partial and overlapping counters.** The recorder sees this process's writes only. At
two workers the Dense pass runs in forked workers, so its shard writes and their bytes
under `dense_pass.*` are partial (the sparse band write records 48 writes at one worker and
18 at two); nothing infers the missing ones. `/proc/self/io` adds each reaped worker's I/O
to the parent's, so `rchar`, `wchar`, `read_bytes` and `write_bytes` already hold
`worker_read_bytes` and `worker_write_bytes`, charged to the phase that reaped the worker:
never add the two. `cpu_s` is the parent's alone, `worker_cpu_s` the reaped workers'. Every
record states this per field under `scope`.

**The reference.** Each completion's release is judged in its own invocation, then
deleted. `validate` and `check-observed-view` must pass; every probe must hold the literal
answer worked from the world's formulas: a fill (its score a code, its effective N the
reference N times it, its SE ADR 0116's `s / sqrt(2p(1 - p) N r)` with `s` worked from its
block's tags, its EAF the panel's), the crossovers in a filled block, on a
floor-skipped cell and in a failed block, a crossover carrying a stored N beside a fill
with the fallback N, an exception's exact z and SE, an excluded Analysis's crossover and
its missing target, the off-panel control and an observed tag. The rest is recorded
decoded (ADR 0080): each array's metadata and decoded values, the `.npy` tables,
`analyses.tsv`'s rows, `variants.tsv.gz`'s text, the ordered `completion_quality` rows
(`ReleaseIndex`), both manifests but for `created_at`, each Analysis's Top-Hit Counts.
Every run's reference must pass alone and equal every other's. A probe's record must be
complete, and is judged again from the cell it recorded, so an empty record or a record
whose own verdict is wrong is refused.

**The budget** is enforced while each invocation (world setup, completion, reference)
runs: the parent samples the process tree's RSS every 5 ms and the invocation's directory
every 0.25 s (`TMPDIR` inside it), and kills the process group past 4 GiB RSS, 4 GiB
scratch or 300 s, then holds the samplers' last readings and the whole wall time to the
budget again once the child has exited. A sampler still running after its block is
refused, and a scratch directory that cannot be listed is an error, never zero bytes (a
temporary tree that vanished holds none). A peak shorter than its interval can be missed,
so the recorded peaks are lower bounds beside their sample counts. Tree RSS counts a page two forks share in
each, so it can overstate memory, never understate it. Linux only: `/proc/<pid>/statm`,
`/proc/<pid>/task/<pid>/children`, `/proc/self/io` and `/proc/meminfo`, checked first.

**Retention.** `run` refuses an `--out` or `--logs` that exists and writes each run under a
new `WORK/runs/<stamp>`; each release is deleted after its reference
(`--keep-releases` keeps them). Each invocation's log and result stay under `--logs`.
The record holds the run's argv and a `replay` command with its paths as placeholders.

**Checking a baseline.** `check` (the default) holds the committed record to the SHA-256
of the 18 runs' record as `run` wrote it, pinned in the harness (`FROZEN_RAW_SHA256`,
`e1f19e57…0c15d`, verified against the archived per-run records by both reviews of
17 Dec): it refuses the record unless, without `scope` and `annotation`, it hashes to that
digest, its annotation names it, and its `scope` is the harness's, criteria included.
`check --fresh` holds a new run's record to that verified one: the ruling's protocol
(`sparse`, `dense` and `no-crossover`, 1 and 2 workers, 3 repetitions, each once), the
same world inputs, each world's reference equal object for object (every probe's every
field, the ordered quality rows, Top-Hit Counts, both validators' full verdicts, arrays,
tables and manifests), each run giving that answer and the same completion result. Both
also refuse what a record's own evidence cannot carry: NaN or Infinity, a resource
reading that is negative or missing, no samples, a peak past the budget, an invocation
without its start or end load, a completion's own sampled RSS that is no whole reading of
its phases inside the budget, a findings list that is not an explicit list, a worker count
or repetition that is not a whole number, a digest that is not hex, an `argv` the
harness's own parser refuses or whose worlds, worker counts and repetitions are not the
protocol's and the record's, a `replay` that is not its `argv`'s, a probe whose reader
fields are not valid values, a derived figure that is not its phases'. Passing `check
--fresh` accepts no performance: it says the answers and evidence are a replay, nothing
about cost. A record's own digests
authenticate nothing. `run` holds each known world's reference to the frozen one before
it reports a run without problems. The `tiny` world is a smoke of `run` only: `check`
refuses its record, which is not the protocol. Neither command approves performance.

**What the probes can and cannot tell.** A fill's score code and z are the fit's output,
pinned from the verified baseline; its SE and effective N follow from them by ADR 0116.
Every Analysis of these worlds has a reference N equal to its declared 20,000, so the
probes cannot tell the largest-stored-N rule from the declared N; #596 holds distinct
values.

**Comparing a candidate (#592).** `compare CANDIDATE --out REPORT` holds a fresh record to
the frozen baseline and writes what it finds; it approves no speedup. It **refuses** when
the baseline is not the frozen record, when the candidate is no replay of it (every check
of `check --fresh`, which also refuses a zero wall time or tree RSS, and a run's reference
record holding anything beside its findings, time and invocation, or a time outside its
invocation's), when the two are not matched (host, CPU count and memory throughout,
thread settings, budget, sampling, worker counts, repetitions, and each world built afresh
or reused alike), and repetition by repetition: when it writes other fold arrays than the
baseline wrote (one missing, the `n` grid's included, is refused) or any more often than
the baseline's most for that array, judged array by array and never as a sum; when its
partition evidence is not exactly one whole `partitions[...]` and `partition_groups[...]`
counter for each placement its fold arrays have, as the verified reference records their
shape and shard, one partition each, touching the shards each of its arrays wrote, with
one `shard_groups[...]` counter per fold array equal to its writes and written shards and
the cells partitioned counted; and when any category the baseline timed is missing or
timed at no time, or one it did not time appears. It calls a comparison **inconclusive**
when a median start or end load is more than twice or less than half the baseline's (the
ratio #591's first comparison applied), and lists every **regression**, a category, the
total or the combined finalisation whose median is slower by more than the greater of 10%
and 0.3 s, whatever else it finds. It reports medians and ranges of time, I/O (the run's
and the fold's) and each invocation's peak RSS and scratch, before and after, per world
and worker count.

**#592's measurement.** `opengwasdb_592_hybrid_finalisation_candidate.json` is the
protocol run at 3118273f, every world built afresh, and
`opengwasdb_592_hybrid_finalisation_comparison.json` is `compare`'s report on it (both in
`docs/benchmark-output/`). All 18 runs reproduce the frozen references; nothing is refused
or inconclusive. Each crossover repetition partitions once per placement (two placements)
and writes each fold array exactly as often as the baseline's most: 6 times per array on
`sparse`, once on `dense`. The fold's shard-write bytes are equal, run for run (1,514,017
on `sparse`, 1,269,678 on `dense`); peak tree RSS (1.04-1.13 GiB at one worker, 2.22-2.51
at two, before and after) and peak scratch (72.9-73.4 MiB) are comparable, not
equal. `compare` lists seven regressions, all at one worker:

| World | Figure | Baseline median (s) | Candidate median (s) |
|---|---|---|---|
| sparse | total | 138.473 | 152.886 |
| sparse | `dense_pass.ld_blocks` | 89.655 | 104.639 |
| dense | total | 138.943 | 157.071 |
| dense | `dense_pass.ld_blocks` | 89.622 | 104.398 |
| dense | `dense_pass.other` | 4.673 | 5.158 |
| dense | `indexing.variant_index` | 1.700 | 2.061 |
| no-crossover | `dense_pass.ld_blocks` | 88.212 | 100.271 |

Their cause is not established. The product code those phases run is the base's (the
changed write path runs only in the crossover fold), but the harness around them is not:
#592 changed `_rss.py` (one statm reader for both samplers) and the instrumentation. The
`no-crossover` world, which never folds, slowed alike; CPU time in those phases rose more
than wall time (`ld_blocks` 95 to 123 CPU s at one worker); and the supervisor's RSS
sampler took 133 readings a second where the baseline's took 184. These are correlations
from one unpaired run each side, hours apart, not a measured cause; start and end loads
were within the ratio `compare` accepts. Within the fold, the `n` grid's write rose from
0.05 to 0.25 s on `sparse` (0.03 to 0.06 s on `dense`), the same bytes now written as six
whole-shard writes, below the 0.3 s floor; partitioning took about 2 ms a placement. The
combined finalisation went from 42.0 to 38.8 s on `sparse` at one worker and from 32.3 to
34.8 s at two, both inside the threshold. #592 has no speed target and claims none;
proving an improvement is #593's.

**#592's final measurement.** After the review fixes, the protocol ran once more from a
clean, read-only checkout of f29c5bea, every world built afresh
(`opengwasdb_592_hybrid_finalisation_final_candidate.json`, `compare`'s report
`opengwasdb_592_hybrid_finalisation_final_comparison.json`; 02:00-02:57 UTC on 18 Dec). All
18 runs reproduce the frozen references, and nothing is refused: every crossover
repetition partitions once per placement, writes each of the five fold arrays exactly as
often as the baseline's most (6 on `sparse`, 1 on `dense`), and writes the same fold
shard-write bytes run for run; peak tree RSS and scratch are comparable. Three
comparisons are **inconclusive** by load: `dense` at one worker (median start load 18.9
against 9.3, end 28.1 against 9.5) and `no-crossover` at two (median end load 6.0 against
12.3); `compare` says to rerun them paired, and that rerun has not been made. Five
regressions are listed; their causes are not established:

| World, workers | Figure | Baseline median (s) | Candidate median, range (s) |
|---|---|---|---|
| sparse, 1 | total | 138.473 | 158.355 (116.0-161.1) |
| sparse, 1 | `dense_pass.ld_blocks` | 89.655 | 104.720 (80.2-108.3) |
| dense, 1 | `indexing.dense_after_fold` | 5.531 | 6.117 (5.78-6.15) |
| dense, 2 | `dense_pass.band_write` | 6.020 | 7.188 (4.15-26.15) |
| no-crossover, 1 | `dense_pass.ld_blocks` | 88.212 | 100.980 (100.3-102.0) |

The `n` grid's write is again 0.05 to 0.24 s on `sparse` and 0.03 to 0.06 s on `dense`.

**#593: the crossovers in the Dense output.** Since #593 the Hybrid hands the Dense pass
its crossovers, placed on the completed axis before any LD block runs, and each band write
writes its crossovers' cells in its one write of each shard; the pass then builds the
Dense Top-Hit Index and counts once, from the final cells. There is no fold: no
prior-state read, no plane rewrite, no `n` grid rewrite, no second index build. The
harness times the placement (`crossover_placement`, inside the Dense pass, so
`dense_pass.other`), the band's crossover write (`crossover_write`,
`dense_pass.band_write`) and the Hybrid's check of what was written (`crossover_check`,
`records`); the fold's labels are kept (`RETIRED`) only to summarise the baseline's and
#592's runs. Each band worker now records its own shard writes (`worker_bands`,
`worker_shard_writes`) and the run reports every Dense grid's whole-run writes and distinct
shards, the parent's and the workers' together (`shard_keys_written`; a band whose worker
recorded nothing is listed in `unrecorded_bands`), so at two workers the writes are no
longer partial. `crossovers_written` counts the cells the band writes wrote.

**Comparing a #593 candidate.** `compare CANDIDATE --out REPORT --ticket 593` holds a fresh
record to the frozen baseline. It **refuses** what `compare` refuses for a replay (every
check of `check --fresh`, matched host and configuration, cache protocol), and each run
that does not build the Dense Top-Hit Index exactly once; that does not write each shard
of each Dense grid exactly once over the whole run, workers included, as the verified
reference's shape and shard give them (z, SE, EAF, `r2_pred` and the `n` grid: six each;
an `n` grid missing or short is a missing N); that at two workers records no band worker,
or names a band whose worker recorded nothing; that wrote other than the 73,728
crossovers the baseline folded (0 for the control); or that lacks a timed category the
baseline timed, other than those #593 moved into the band write or removed
(`MOVED_593`: plane writes, `n` grid, side tables, encoding, the after-fold index). It
reports #593's **criterion** per crossover world and worker count: the median combined
finalisation at least 10% below the baseline's (sparse 41.96 / 32.34 s, dense 40.65 /
31.95 s at 1 / 2 workers), the work moved into the band write counted since the band
write is inside the combined figure. A criterion is **missed** where an upstream phase
(`dense_pass.axis`, `dense_pass.ld_blocks`) regressed, since work moved there would leave
the combined figure, wherever the comparison is refused, and where that world and worker
count is inconclusive by load. It
lists every regression, as `compare` does, and costs before and after. Counter controls
in `test_hybrid_finalisation_benchmark.py` show each refusal: an extra build, an extra
write in the parent or a worker, a missing or short `n` grid, dropped worker evidence, a
dropped crossover, a missing timing, mismatched inputs or host; work shifted upstream;
an inconclusive load.

**Whose bytes and whose clocks.** A cost report (`COST_SCOPE`) gives the shard write bytes
of the parent (`shard_write_bytes_parent`: at two workers none of the band workers'), of the
band workers (`shard_write_bytes_workers`, from each worker's own record; 0 at one worker)
and their total apart. The frozen baseline's workers recorded nothing, so its two-worker
workers' bytes and total are reported **unavailable**, never inferred. Each forked band
worker also records its own wall and CPU time and the wrapped phases it ran (its
`crossover_write`), reported as `worker_time_s`: the workers run at once, inside the
parent's band write, so these overlap each other and the parent's elapsed time and are
never added to it. The `/proc/self/io` counters (`rchar`, `wchar`, `read_bytes`,
`write_bytes`) already include every reaped worker's.

**A paired rerun.** `paired MANIFEST --out REPORT` judges a rerun of the #591 baseline's
own code (9b4a1129) and a candidate's, run in turn: each world, worker count and repetition
once on each side, adjacent, the side run first alternating. Where the package imported is
the baseline's fold, the harness wraps it as the baseline's harness did, under the labels
`RETIRED` keeps (`LEGACY_WRAPPED`, `instrumentation`), and records the band workers' writes
and timers on both sides alike; a package with some of each code is refused. Each slot's
`run` record must give the frozen answers and inputs, its code the side's
(`instrumented_code` 591 or 593) and one package fingerprint a side. The report gives, per
world and worker count, the medians and ranges of the total, the LD blocks and the combined
finalisation on each side and the candidate's paired differences, costs, regressions,
inconclusive loads and #593's criterion against the paired baseline. It is a timing
diagnostic only: the frozen record stays the frozen reference and `compare --ticket 593`
the frozen gate (`PAIRED_SCOPE`).

**#593's measurement.** `opengwasdb_593_hybrid_finalisation_candidate.json` is the protocol
run from a clean, read-only archive of 5bff6e8f, every world built afresh (23:57-00:55 UTC,
18-19 Dec, load 4.7-9.5 at the starts), and
`opengwasdb_593_hybrid_finalisation_comparison.json` is `compare --ticket 593`'s report on
it (the per-world inconclusive rule as committed beside it; the measured code is
5bff6e8f's). All 18 runs reproduce the frozen references and `check --fresh` passes;
nothing is refused: every run built the Dense Top-Hit Index once, wrote each shard of z,
SE, EAF, `r2_pred` and the `n` grid once (six each, the band workers' three bands recorded
at two workers, none unrecorded) and wrote 73,728 crossovers in each crossover world.
**The criterion is met at one of four**: dense at two workers. No speedup is accepted for
the other three:

| World, workers | Baseline median (s) | Target (s) | #593 median, range (s) | Reduction | Verdict |
|---|---|---|---|---|---|
| sparse, 1 | 41.96 | 37.76 | 37.10 (28.55-37.53) | 11.6% | missed: inconclusive (end load 6.8 against 13.9), and `dense_pass.ld_blocks` regressed |
| sparse, 2 | 32.34 | 29.10 | 29.68 (26.04-29.69) | 8.2% | missed |
| dense, 1 | 40.65 | 36.59 | 36.20 (34.29-36.66) | 10.9% | missed: `dense_pass.ld_blocks` regressed (89.6 to 107.4 s) |
| dense, 2 | 31.95 | 28.76 | 27.04 (26.28-28.64) | 15.4% | met |

The categories #593 removed or moved are gone (their baseline medians sum to 6.0-6.9 s at
one worker and 4.0-4.7 s at two, the after-fold index most of it); what replaced them costs
about 0.17 s: the placement 0.05 s,
the band's crossover write 0.1 s at one worker, the check 0.016 s. The rest of the
combined figure ran slower than the baseline in most phases, as in #592's final run. Nine
regressions are listed; their causes are not established: `dense_pass.ld_blocks` at one
worker on all three worlds (88-90 s to 101-107 s; the code is unchanged, and the
`no-crossover` control, which writes no crossover, slowed alike), the total on sparse at
one worker (138.5 to 152.4 s), `dense_pass.index` on sparse at both worker counts and on
dense at two (by 0.3-0.8 s), and `indexing.variant_index` on sparse at two and dense at
one (by 0.3-0.4 s). LD throughput was 13.9-14.7 imputing pairs a second at one worker
(baseline 16.6-16.9) and 35.2-36.2 at two (34.6-36.8). At one worker, where every shard
write is the parent's, the run's shard-write bytes fell by 0.90-1.12 MiB (sparse 3.83 to
2.72 MiB, dense 3.47 to 2.57 MiB). At two workers the candidate's run wrote 2.72 MiB
(sparse) and 2.57 MiB (dense): the parent 2.13 / 2.07 MiB and the band workers 0.59 /
0.49 MiB. The baseline's workers recorded nothing, so its two-worker total is
unavailable and no two-worker reduction is claimed. An earlier version of this paragraph
and of the comparison file compared parent-only bytes at two workers; the comparison
file is now `compare --ticket 593` re-derived from the same archived runs, with the bytes
apart. `write_bytes` (worker-inclusive) fell by 1.4-1.7 MiB; the control's are
unchanged. Peak tree RSS rose by 0.06-0.08 GiB at one worker (sparse 1.11 to 1.19 GiB)
and 0.15-0.22 GiB at two (sparse 2.50 to 2.65 GiB): the Hybrid now reads its Overflow
before the Dense pass and holds it through it, and each forked band worker's RSS counts
those pages again. Peak scratch is unchanged (72.9-73.4 MiB). The longest invocation took
159 s.

**#593's paired rerun.** `opengwasdb_593_hybrid_finalisation_paired.json` is `paired`'s
report on a rerun of the #591 baseline's own code (a read-only archive of 9b4a1129, its
package fingerprint the frozen record's) and of 6c92e17e, both under 6c92e17e's harness:
three repetitions of each world at one and two workers, each slot's two runs adjacent, the
side run first alternating (14:16-16:12 UTC, 19 Dec, load 5.1-70.2 at the starts, median
10.7; every world built fresh by its first run). All 36 runs reproduce the frozen answers;
nothing is refused. It is a timing diagnostic, not the frozen gate. Medians, ranges in
brackets, seconds:

| World, workers | Total: baseline / #593 | LD blocks: baseline / #593 | Combined finalisation: baseline / #593 | Reduction | Verdict |
|---|---|---|---|---|---|
| sparse, 1 | 160.5 (153.4-164.2) / 148.4 (144.5-156.9) | 108.1 (103.0-109.5) / 106.6 (105.0-110.1) | 43.06 (40.68-45.98) / 36.17 (28.19-38.19) | 16.0% | met |
| sparse, 2 | 78.8 (62.1-85.9) / 78.3 (68.6-81.4) | 42.2 (29.5-42.6) / 41.6 (38.8-42.8) | 27.59 (26.38-35.84) / 28.40 (20.67-29.46) | -2.9% | missed; `dense_pass.axis` regressed |
| dense, 1 | 151.6 (149.5-159.0) / 139.9 (95.9-149.9) | 108.8 (99.6-109.7) / 102.8 (66.4-104.4) | 40.14 (34.08-42.26) / 28.25 (22.11-36.23) | 29.6% | inconclusive: start load 20.5 against 8.9 |
| dense, 2 | 77.8 (75.3-85.1) / 78.7 (78.4-79.6) | 40.0 (39.9-42.6) / 42.7 (40.0-42.8) | 31.69 (26.46-33.89) / 27.98 (26.67-29.26) | 11.7% | met |
| no-crossover, 1 | 143.9 (133.5-146.8) / 146.4 (137.5-148.9) | 98.8 (98.4-101.4) / 101.4 (96.0-102.3) | 36.61 (25.46-37.58) / 36.48 (33.05-37.74) | control | |
| no-crossover, 2 | 76.1 (55.5-79.5) / 72.1 (65.2-79.9) | 39.6 (26.1-42.4) / 37.8 (34.1-41.5) | 27.03 (22.37-28.10) / 28.20 (26.26-29.35) | control | |

**Met at two of four, missed at one, one inconclusive**; no speedup is accepted from it.
Eight regressions are listed, none of them in the LD blocks; their causes are not
established: on sparse at two workers `dense_pass.axis` (7.44 to 9.15 s),
`dense_pass.index` (2.43 to 3.11 s), `dense_pass.other` (3.87 to 4.64 s) and
`indexing.variant_index` (1.04 to 2.14 s), which did not regress on dense at two; on
the control `dense_pass.other` and `shared_tables` at one worker and
`dense_pass.band_write` and `overflow_rebuild` at two. The one-worker LD regression of the
unpaired run is not reproduced paired: the baseline's own code took 98.4-109.7 s here
against the frozen record's 88-90 s, the paired LD differences are -1.5, -6.9 and +0.9 s at
one worker, and imputing pairs a second were 13.6-15.1 (baseline) and 13.5-22.4 (#593).
Each run built the Dense Top-Hit Index once (twice for the baseline's crossover worlds).
Shard-write bytes, workers included: sparse 3.83 to 2.72 MiB and dense 3.47 to 2.57 MiB at
both worker counts (at two, the baseline's workers 0.53 / 0.49 MiB, #593's 0.59 / 0.49);
the control's are unchanged. Overlapping band-worker wall time, summed over bands, was
9.0 s against 11.1 s (sparse), 9.7 against 9.9 (dense) and 9.7 against 7.2 (control). Peak
tree RSS rose by 0.04-0.08 GiB at one worker and 0.04-0.22 GiB at two (largest 2.69 GiB);
peak scratch at most 97 MiB; the longest invocation 169 s.

**#593's bounded Overflow pass** (20 Dec). A Hybrid completion now decodes its Overflow
once, in windows: the largest stored N, and a legacy source's (no recorded floors)
Overflow MAF floors, are taken in that decode, and the decoded columns and placed
crossovers go to files under the staged release (`.overflow-scratch`, about 24 bytes an
association and 24 a crossover) rather than staying in memory through the LD fit. The files
are read a window at a time and never held mapped (`FileColumn`; #593 review): a gather maps
a file only for itself and releases its pages a run of 4,096 positions at a time, so none
of their pages is resident as the fit starts, where a mapping kept would have left all of
them (24 MiB for 1,048,576 associations, 96 MiB for 4,194,304). The scratch must be removed
before the staging is published: a file that cannot be removed fails the completion, and a
completion that already failed keeps its own error. `counting_source_reads(source)`
counts a source's cells read by component (`overflow`, `dense`, root), plane and phase
(`READ_PHASES`); the tests hold a modern and a legacy source to one Overflow decode, and
the Dense grid floor pass to legacy sources only. A diagnostic run of 6f43c7e1 (one
repetition, every world at one and two workers, BLAS at one thread, load 14-43; not a
protocol run and not compared) reproduced every frozen reference at both worker counts,
peak tree RSS at most 2.65 GiB, scratch at most 77 MiB, the longest invocation 158 s.
Its source reads on sparse at two workers: each Overflow association plane once in the
decode (`variant_index` twice inside the Store Reader's decode), the Overflow's per-variant
`eaf_baseline` once more for the shared tables, and the Dense `n` grid once for its largest
N (5,990,688 cells). The 18-run comparison is left to a quiet slot.

**One opening of the source per inline LD pass** (#593). At one worker a single process
runs every LD block in turn, and each block used to open the source's release twice, its
arrays and its Dense grid reader again, re-reading the release's metadata each time. The
pass now opens them once for all its blocks (`_OpenedSource`); each block still opens and
closes the variant axis it matches its rows on, since an axis kept for the pass left
97–100% of its key sidecars' pages resident by the pass's end, a cost that grows with the
source's variants. A pool's workers each open their own per block, as before. On the
diagnostic sparse world (48 blocks, one worker, no sampler, two alternated runs each):
block setup 15.3–15.5 s → 6.7 s, the LD step 84.0–85.2 s → 74.1–74.8 s, source openings 96
→ 1 and grid readers 48 → 1, the pass's RSS growth unchanged (+3 to +14 MiB); under the
harness's current phase sampler on both sides, 8 blocks took 17.4 and 19.3 s → 15.4 and
15.7 s. The axis opening left (about 5 s over the 48 blocks, mostly the reader's
release-level metadata checks) is the reader's and is not changed here. The one-worker
LD rise against the frozen record is the harness's sampler, not the code; measured apart,
it is unchanged by this.

**The eliminated pre-pass, charged back** (#593 review). The frozen code (9b4a1129) read
the Overflow's `n` plane, and its floors, before its Dense pass, inside `dense_pass.other`,
which the combined finalisation counts; #593 eliminated that pass, and may take no credit
for it. `prepass --work WORK --frozen-tree ARCHIVE --out PREPASS --logs LOGS` times the
frozen code's own pre-pass (`_overflow_floors`, then `sequence_largest_sample_sizes`) on
each crossover world a `run` generated under `WORK`, five times by default, each world in
one bounded invocation that sees only the archive's `opengwasdb`, refused unless its
fingerprint is the frozen record's. `charged COMPARISON --prepass PREPASS --out REPORT`
adds each world's worst duration to the candidate's median and holds it to the
comparison's own target, naming any criterion met only on the pre-pass's credit; it
changes no workload, comparator or record, and approves no speedup by itself. On the
diagnostic worlds (75,264 Overflow associations, 11 Analyses holding N) the worst was
0.044 s (sparse) and 0.045 s (dense); charged back on the committed #593 comparison it
changed no verdict (dense at two workers 27.04 + 0.05 s against 28.76 s).

**#593's final measurement** (20 Dec). `opengwasdb_593_hybrid_finalisation_final_candidate.json`
is the protocol run of **ad66f9fc**, taken from a clean, read-only archive with every world built
afresh (04:48–05:44 UTC; load 9.1–22.1 at the completion starts). Its package fingerprint
(`52862118…`) is ad66f9fc's. Beside it are three reports:

- `…_final_comparison.json`: `compare --ticket 593`'s report on the run.
- `…_final_prepass.json`: the frozen code's pre-pass, timed on the same worlds five times each.
  The worst time was 0.034 s on sparse and 0.026 s on dense.
- `…_final_charged.json`: `charged`'s report, from the comparison and the pre-pass.

The harness has not changed since ad66f9fc, and it re-derives both reports byte for byte from the
archived record. The next commit, 243c102a, only moves the LD pass's task planning and inline
opening into helpers. It was **not timed**, and its fingerprint differs.

All 18 runs reproduce the frozen references, and `check --fresh` passes. Nothing is refused or
inconclusive, and no upstream phase regressed. Every run did these things:

- built the Dense Top-Hit Index exactly once;
- wrote each shard of z, SE, EAF, `r2_pred` and the `n` grid once, six shards each (at two
  workers, all three band workers' bands were recorded);
- wrote 73,728 crossovers in each crossover world, and none in the control.

**The criterion is met at all four**, and is still met with the pre-pass's worst time charged
back:

| World, workers | Baseline median (s) | Target (s) | ad66f9fc median, range (s) | Reduction | Pre-pass charged (s) |
|---|---|---|---|---|---|
| sparse, 1 | 41.960 | 37.764 | 30.159 (27.10–36.63) | 28.1% | 30.193 |
| sparse, 2 | 32.338 | 29.104 | 27.561 (27.08–29.31) | 14.8% | 27.595 |
| dense, 1 | 40.652 | 36.587 | 29.396 (25.00–30.70) | 27.7% | 29.422 |
| dense, 2 | 31.950 | 28.755 | 24.994 (22.27–27.49) | 21.8% | 25.020 |

**How much of the reduction the crossovers explain.** The control writes no crossovers, yet it
also got faster. Its combined finalisation fell from 36.18 to 24.43 s at one worker and from
29.51 to 26.76 s at two.

- **At one worker,** the crossover worlds fell by 11.80 s (sparse) and 11.26 s (dense). The
  control fell by 11.75 s. This comparison therefore cannot attribute the one-worker reduction
  to the crossover work.
- **At two workers,** the crossover worlds fell by 4.78 and 6.96 s, against the control's
  2.76 s.

Most of the control's one-worker fall is in two phases whose work it does as before: the band
write (12.39 to 6.58 s) and the Dense index (5.40 to 3.29 s). At b17cdf14 the same two phases
took 11.26 and 5.12 s. The cause is not established.

What the record can attribute is the work itself:

- The categories #593 removed had baseline medians of 6.88 / 4.69 s on sparse at one / two
  workers, and 6.04 / 3.97 s on dense. These are the plane writes, side tables, `n` grid,
  encoding and the after-fold index.
- What replaced them took 0.08–0.11 s at the median: the placement (0.02 s), the band's
  crossover write (0.04–0.05 s) and the check (0.02–0.04 s).

**The one regression: one index build doing the second build's work.** It is
`dense_pass.index` on sparse at one worker: 5.146 to 5.891 s median (5.45–6.32), above the
0.515 s threshold. It stays listed.

Comparing the same phase is not comparing the same work:

- **The baseline's first build** indexed the cells before the fold: it read 1.09 MiB (logical)
  and wrote 0.58 MiB.
- **The baseline's after-fold build** indexed the final cells: 17.51 MiB read, 1.04 MiB written.
- **#593's one build** reads 17.48 MiB and writes 1.04 MiB. That is the after-fold build's
  work, with the crossover cells already present. Dense shows the same pattern: 1.02 and
  7.23 MiB in the baseline's two builds, 7.20 MiB now.
- **The control** reads 1.05 MiB in the baseline and 1.03 MiB now.
- `read_bytes` is 0 throughout, so every read was served from the page cache.

Compared like for like:

- **Same work:** the after-fold build took 5.661 s against 5.891 s now, 0.23 s slower. That is
  below the regression threshold.
- **Both builds per run:** the baseline's two builds took 10.806 s at the median (6.74–11.31),
  against 5.891 s for #593's one, 45.5% less. At the other three crossover worlds and worker
  counts the saving is 45–57%.
- **CPU:** 11.45 s for the baseline's two builds, against 7.58 s for the one.

CPU exceeds wall time in every #593 index build, the control's included. This is consistent
with the harness's process-tree sampler running in the same process: its CPU is charged to
whichever phase is running (see the source-opening paragraph above). Phase CPU is therefore not comparable
between the two harnesses.

At b17cdf14 this phase took 5.247 s, under the threshold, and the Top-Hit code is the same in
both commits. The difference between the two runs is host variability.

**The whole path.** Medians, frozen baseline → ad66f9fc, with the range for ad66f9fc's totals:

| World, workers | Total s | LD blocks s | LD pairs/s | Process CPU s (parent + workers) | Shard-write MiB | `write_bytes` MiB | Peak tree RSS GiB, complete (ad66f9fc reference) | Peak scratch MiB |
|---|---|---|---|---|---|---|---|---|
| sparse, 1 | 138.5 → 103.0 (97.4–142.2) | 89.7 → 64.0 | 16.6 → 23.3 | 146.3 → 121.7 | 3.83 → 2.72 | 77.3 → 79.0 | 1.13 → 1.17 (0.94) | 73.4 → 76.7 |
| sparse, 2 | 82.1 → 78.0 (77.8–79.6) | 40.5 → 41.5 | 36.8 → 35.8 | 35.5 + 100.2 → 49.8 + 95.8 | n/a → 2.72 (workers 0.59) | 77.3 → 79.1 | 2.51 → 2.61 (0.94) | 73.4 → 76.7 |
| dense, 1 | 138.9 → 129.8 (122.6–137.6) | 89.6 → 95.7 | 16.6 → 15.5 | 146.1 → 152.1 | 3.47 → 2.57 | 76.8 → 78.8 | 1.06 → 1.11 (0.90) | 73.2 → 76.5 |
| dense, 2 | 84.0 → 75.1 (72.7–79.0) | 43.0 → 42.6 | 34.6 → 35.0 | 36.4 + 102.9 → 46.8 + 95.8 | n/a → 2.57 (workers 0.49) | 76.8 → 78.8 | 2.26 → 2.47 (0.91) | 73.2 → 76.5 |
| no-crossover, 1 | 132.9 → 123.4 (120.3–124.0) | 88.2 → 90.3 | 16.9 → 16.5 | 141.6 → 143.9 | 1.79 → 1.79 | 75.6 → 77.4 | 1.12 → 1.17 (0.94) | 72.9 → 74.7 |
| no-crossover, 2 | 79.4 → 76.3 (74.6–77.2) | 41.4 → 40.4 | 35.9 → 36.8 | 34.5 + 96.8 → 50.1 + 91.2 | n/a → 1.79 (workers 0.51) | 75.6 → 77.4 | 2.46 → 2.66 (0.94) | 73.0 → 74.7 |

Notes on the columns:

- **Total and LD.** Full completion, LD included, was 3.9–25.6% faster, but no speedup is
  claimed from it.
- **One-worker LD.** The LD code is identical in all three worlds, yet one-worker LD took 64.0 s
  on sparse (two runs at 64 s, one at 96.5 s), 95.7 s on dense and 90.3 s on the control. The
  frozen record had 88–90 s on all three. The source has been opened once per pass since
  de5cdd99, which may explain sparse, but the spread is the host's. No LD speedup is claimed,
  and the dense rise (+6.1 s) is under its 8.96 s threshold.
- **CPU.** At two workers the parent's CPU rose by 10–16 s in every world, the control's
  included. Of that, 12.5–13.5 s is charged to the LD phase while the parent waits on its
  workers, alike in every world. That fits the sampler, not the crossovers. The workers' CPU fell by
  4–7 s.
- **Writes.** One-worker shard writes fell by 1.11 MiB (sparse) and 0.90 MiB (dense); the
  control's did not change. The frozen record has no two-worker worker bytes, so no two-worker
  reduction is claimed. `write_bytes` rose by 1.7–2.0 MiB in every world, the control's
  included. That is about the size of the Overflow scratch: 24 bytes for each of 75,264
  associations is 1.72 MiB. The record does not attribute it.
- **Logical reads are matched.** `rchar` varies by at most 0.11% between repetitions of a world,
  while totals vary by up to 43%. The reads are the same work each time; the time spread is the
  host's.

**Remaining serial costs** at two workers, all in the parent (ad66f9fc medians). Each is within
the regression threshold of the baseline. This change adds no concurrency to any of them.

| Phase | Seconds |
|---|---|
| Dense axis (upstream of the combined figure) | 8.75–9.10 |
| `dense_pass.other` | 3.39–3.58 |
| Dense index | 2.71–3.52 |
| Shared tables | 2.88–2.94 |
| Overflow decode (`prior_reads`) | 2.35–2.63 |
| Mapping | 2.21–2.23 |
| Variant Index | 1.94–2.07 |
| Overflow rebuild and its index | 1.29–1.62 |
| Finalise | 1.11–1.18 |

**Crossover, control, exclusion and Increment.**

- **Probes.** In every run, all 12 reference probes give the frozen answers, at each world's
  pinned digest. The probes cover crossovers onto filled, failed and floor cells, one with a
  stored N, one with an exception, and one of an Analysis excluded from completion (left
  Observed-Only by name), whose target is absent. They also include an off-panel control.
- **The control.** The same probes resolve to the Overflow, and no crossover is placed or
  written.
- **The Increment** is not one of the benchmark's worlds.
  `test_a_splice_adds_an_increment_that_keeps_n` completes an Increment with a crossover. It
  checks that the crossover is written once and that its tiers are the final cells. That test
  passed at 243c102a, together with the benchmark's own unit tests.

**Limits.**

- This is one unpaired run, hours after the frozen record. At one worker, the control's fall
  shows host and harness variability as large as the reduction itself.
- Phase CPU includes the sampler's.
- Peak RSS is sampled across the process tree every 5 ms, so a peak between readings can be
  missed. Each forked worker's shared pages count again.
- Physical I/O is not measured.
- The 39 setup, completion and reference invocations stayed within budget: at most 147 s,
  2.66 GiB of tree RSS and 99.3 MiB of scratch (at setup).

**History.** The previous protocol run, of b17cdf14 (03:01–04:03 UTC), is not archived here. It
met the criterion only at two workers. At one worker `dense_pass.ld_blocks` regressed (89.7 s
to 106.0 s on sparse, 104.8 s on dense), which counts as upstream. That rise is the harness
sampler's, as diagnosed above.

**No production run and no speedup are approved by this.** The evidence review and #594's
interruption checks remain.

**#594's fresh-path gate** (20 Dec). `opengwasdb_594_hybrid_finalisation_candidate.json` is
the protocol run of **94e4e993**, every world built afresh (07:18–08:15 UTC, load 12.0–14.5).
Its package fingerprint (`da7c0760…`) is 94e4e993's. It measures the fresh path, which since
#594 also writes the finalisation record: the merge's arrays, a record per band and a marker
per unit. It does not measure a resume. The two later fixes (b0a325dc and 7005818e) change only
the resume of a finished Hybrid and where the package version is imported. Beside it are four
reports:

- `…_comparison.json`: `compare --ticket 593`'s report.
- `…_prepass.json`: the frozen pre-pass, timed five times. The worst time was 0.037 s on sparse
  and 0.038 s on dense.
- `…_charged.json`: `charged`'s report.
- `…_scaling.json`: [`hybrid_worker_scaling.py`](hybrid-worker-scaling.md)'s report, made from
  the record and its logs.

All four re-derive byte for byte from the archived record and the run's logs. The run directory
in the records' arguments reads `<run>`; nothing else changed.

All 18 runs reproduce the frozen references, and `check --fresh` passes. Nothing is refused or
inconclusive, and **no equivalent phase regressed**: #593's one regression, the one-worker sparse
index, is 5.254 s here against the baseline's 5.146 s. Every run built the Dense Top-Hit Index
once and wrote each of six shards of z, SE, EAF, `r2_pred` and the `n` grid once. At two
workers, every band was written in a worker.

**The criterion is met at all four**, and is still met with the pre-pass charged back. Both this
run and #593's final run are held to the same frozen baseline, unpaired and hours apart. This
table does not compare #594 with #593:

| World, workers | Baseline median (s) | Target (s) | 94e4e993 median, range (s) | Reduction | Pre-pass charged (s) | #593 final, ad66f9fc (s) |
|---|---|---|---|---|---|---|
| sparse, 1 | 41.960 | 37.764 | 31.693 (25.39–32.44) | 24.5% | 31.730 | 30.159 |
| sparse, 2 | 32.338 | 29.104 | 28.401 (26.93–28.57) | 12.2% | 28.438 | 27.561 |
| dense, 1 | 40.652 | 36.587 | 32.029 (31.98–42.58) | 21.2% | 32.067 | 29.396 |
| dense, 2 | 31.950 | 28.755 | 26.894 (25.29–29.47) | 15.8% | 26.932 | 24.994 |
| no-crossover, 1 (control) | 36.180 | – | 33.183 | – | – | 24.433 |
| no-crossover, 2 (control) | 29.514 | – | 26.545 | – | – | 26.758 |

The one-worker control's 24.43 s at ad66f9fc is not repeated here (33.18 s). That fits the
host variability #593's final run could not attribute. The one-worker band write is 9.8–10.8 s
here against 6.6–8.7 s there, so no difference between the two commits is claimed. The largest
of the 39 invocations took 149.7 s, 2.66 GiB of sampled tree RSS and 108.9 MiB of scratch.

**Worker scaling, at the two measured counts** (`…_scaling.json`). Every pool reached the
capacity requested: 2 at two workers, for the LD blocks, merge, band write and top-hit scan.
"Worker CPU" is in core equivalents, with utilisation of that capacity in brackets:

| World | Total median, 1 → 2 workers (s) | Speedup | LD blocks worker CPU | Band write worker CPU | Index worker CPU | Peak tree RSS at 2 (GiB) |
|---|---|---|---|---|---|---|
| sparse | 131.0 → 78.2 | 1.676× | 1.95 (0.98) | 1.45 (0.73) | 1.35 (0.68) | 2.66 |
| dense | 139.7 → 79.0 | 1.767× | 1.92 (0.96) | 1.46 (0.73) | 1.34 (0.67) | 2.47 |
| no-crossover | 128.7 → 76.0 | 1.694× | 1.96 (0.98) | 1.47 (0.73) | 1.34 (0.67) | 2.66 |

The independent units are 48 LD blocks, 3 bands and 3 top-hit bands, so the band write and the
scan cannot use more than three workers on these worlds. The merge's units are not counted.
Neither are processes, threads, process limits, per-worker RSS or cache state: the report marks
them unavailable. Two measured points give no knee, and nothing is extrapolated. The 4, 8, 16
and 32 worker points are pending an approved budget, and need a world with at least 32 bands.

**What belongs downstream** (ruling of 17 Dec). #592's checks are `compare`'s, above.
#593 adds worker instrumentation: exactly one Dense index build per run, rewrites
including the workers', the Increment check and the combined finalisation criterion. #594 interrupts at each
declared boundary. Splice is #597's. The criteria they apply are the ruling's, recorded
under `scope.criteria`: a regression is a median slower by more than the greater of 10%
and 0.3 s, for equivalent phases or in total; #593 needs a median combined finalisation at
least 10% lower on both crossover worlds at each worker count, work moved into the Dense
output included; an inconclusive result needs a paired rerun. No speedup has been accepted.

**The baseline**, run at 9b4a1129 on 17 Dec 2026 (19:49-20:48 UTC, a 224-core node at load 9-16, BLAS at one thread). Each world was built fresh: setup took 71-102 s, 1.5 GiB and 99 MiB. All 18 runs passed every check and gave their world's one reference. The medians below have their min-max ranges over 3 repetitions. The longest invocation took 146 s.

| World | Workers | Total s | LD blocks s | LD pairs/s | Combined finalisation s | Dense index builds | Peak tree RSS GiB (complete / reference) | Peak scratch MiB | Start load |
|---|---|---|---|---|---|---|---|---|---|
| sparse | 1 | 138.5 (133.4-142.1) | 89.7 (87.7-90.1) | 16.6 | 42.0 (34.8-43.4) | 2 | 1.13 / 0.94 | 73 | 9.7 |
| sparse | 2 | 82.1 (78.3-85.1) | 40.5 (38.8-42.6) | 36.8 | 32.3 (30.2-34.0) | 2 | 2.51 / 0.94 | 73 | 9.9 |
| dense | 1 | 138.9 (138.8-139.8) | 89.6 (89.4-92.3) | 16.6 | 40.7 (38.0-42.1) | 2 | 1.06 / 0.91 | 73 | 9.3 |
| dense | 2 | 84.0 (83.7-84.4) | 43.0 (42.9-43.4) | 34.6 | 31.9 (31.4-32.9) | 2 | 2.26 / 0.89 | 73 | 9.7 |
| no-crossover | 1 | 132.9 (132.1-133.9) | 88.2 (87.8-88.3) | 16.9 | 36.2 (35.3-37.2) | 1 | 1.12 / 0.94 | 73 | 11.5 |
| no-crossover | 2 | 79.4 (78.3-80.2) | 41.4 (41.0-41.5) | 35.9 | 29.5 (28.3-29.8) | 1 | 2.46 / 0.94 | 73 | 12.3 |

Each category's median exclusive time, at 1 / 2 workers:

| Category (median s, 1 / 2 workers) | sparse | dense | no-crossover |
|---|---|---|---|
| dense_pass.band_write | 11.77 / 6.78 | 11.26 / 6.02 | 12.39 / 7.31 |
| dense_pass.index | 5.15 / 3.30 | 5.47 / 3.06 | 5.40 / 3.33 |
| dense_pass.finalise | 0.07 / 0.06 | 0.06 / 0.06 | 0.06 / 0.06 |
| mapping | 2.57 / 2.67 | 2.66 / 2.77 | 2.73 / 2.71 |
| prior_reads | 2.67 / 2.79 | 2.69 / 2.79 | 2.40 / 2.52 |
| plane_writes | 0.91 / 0.93 | 0.31 / 0.32 | 0.00 / 0.00 |
| side_tables | 0.24 / 0.24 | 0.15 / 0.14 | 0.00 / 0.00 |
| n_grid | 0.05 / 0.05 | 0.03 / 0.03 | 0.00 / 0.00 |
| records | 0.10 / 0.10 | 0.10 / 0.10 | 0.02 / 0.02 |
| indexing.dense_after_fold | 5.66 / 3.46 | 5.53 / 3.46 | 0.00 / 0.00 |
| indexing.overflow | 0.51 / 0.51 | 0.46 / 0.52 | 0.65 / 0.66 |
| indexing.hit_counts | 0.04 / 0.04 | 0.04 / 0.04 | 0.05 / 0.04 |
| indexing.variant_index | 1.80 / 1.81 | 1.70 / 1.76 | 1.89 / 1.84 |
| overflow_rebuild | 0.70 / 0.72 | 0.70 / 0.73 | 0.77 / 0.76 |
| shared_tables | 2.77 / 2.84 | 2.81 / 2.93 | 2.89 / 2.89 |
| finalise | 1.08 / 1.12 | 1.10 / 1.12 | 1.09 / 1.16 |
| encoding | 0.02 / 0.02 | 0.02 / 0.02 | 0.00 / 0.00 |
| unattributed | 0.37 / 0.33 | 0.34 / 0.36 | 0.36 / 0.38 |

Both crossover worlds fold 73,728 crossovers and leave none out. `sparse`'s fold writes each of z, SE, EAF and r2_pred 6 whole shards, against `dense`'s 1 (at one worker; at two the parent's writes only). The Dense Top-Hit Index is built twice in a crossover world and once in the control. `sparse` at one worker spans 34.8-43.4 s of combined finalisation.

The committed record is the run's output with two keys appended on 17 Dec, `scope` and `annotation`; no measured value moved. Without them it hashes to the run's raw `e1f19e57…0c15d`, which `check` verifies.

**Output file written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_591_hybrid_finalisation_baseline.json` | The baseline: per world, its dimensions, setup, reference and its digest, each run's phases, headline, shard writes, counters and invocation resources, and medians with ranges over repetitions; `scope` (what each counter counts, what is partial, the criteria and who owns each later check) and `annotation` (the raw digest) |
| `opengwasdb_593_hybrid_finalisation_candidate.json` | #593's protocol run at 5bff6e8f, with each band worker's shard writes and the whole run's per Dense grid |
| `opengwasdb_593_hybrid_finalisation_comparison.json` | `compare --ticket 593`'s report on it: refusals, inconclusive loads, regressions, the criterion per crossover world and worker count, costs before and after |
| `opengwasdb_593_hybrid_finalisation_paired.json` | `paired`'s report on #593's paired rerun of 9b4a1129 and 6c92e17e: order, fingerprints, figures per world and worker count per side and paired, costs, regressions, inconclusive loads, the criterion against the paired baseline |
| `opengwasdb_593_hybrid_finalisation_final_candidate.json` | #593's final protocol run, of ad66f9fc (20 Dec): the record `run` wrote, unedited |
| `opengwasdb_593_hybrid_finalisation_final_comparison.json` | `compare --ticket 593`'s report on it |
| `opengwasdb_593_hybrid_finalisation_final_prepass.json` | `prepass`'s timing of the frozen code's Overflow pre-pass on the same run's worlds |
| `opengwasdb_593_hybrid_finalisation_final_charged.json` | `charged`'s report: the comparison's criterion with that pre-pass charged back |
| `opengwasdb_594_hybrid_finalisation_candidate.json` | #594's protocol run, of 94e4e993 (20 Dec): the record `run` wrote, the run directory in its arguments read `<run>` |
| `opengwasdb_594_hybrid_finalisation_comparison.json` | `compare --ticket 593`'s report on it |
| `opengwasdb_594_hybrid_finalisation_prepass.json` | `prepass`'s timing of the frozen code's Overflow pre-pass on the same run's worlds |
| `opengwasdb_594_hybrid_finalisation_charged.json` | `charged`'s report: the comparison's criterion with that pre-pass charged back |
| `opengwasdb_594_hybrid_restart_matrix.json` | `restart`'s record of b0a325dc at every boundary and `--legacy`, 1 and 2 workers: interrupted, resumed and fresh times, ledger, `/proc/self/io`, checkpoint bytes, invocation resources |
| `opengwasdb_594_hybrid_restart_publish.json` | `restart`'s record of 7005818e at the publish boundary alone, 1 and 2 workers |
| `opengwasdb_594_hybrid_finalisation_scaling.json` | `hybrid_worker_scaling.py`'s report on the run and its logs: throughput, phase timing, configured capacity, what is unavailable, and the pending 4–32 worker plan |

**Usage**, on a Linux node:

```bash
pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py run \
    --work /path/to/scratch/591 --workers 1 2 --reps 3 --logs /path/to/logs \
    --out docs/benchmark-output/opengwasdb_591_hybrid_finalisation_baseline.json
pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py check \
    docs/benchmark-output/opengwasdb_591_hybrid_finalisation_baseline.json
pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py compare OUT.json \
    --out REPORT.json --ticket 593
pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py prepass --work WORK \
    --frozen-tree FROZEN_ARCHIVE --out PREPASS.json --logs PREPASS_LOGS
pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py charged REPORT.json \
    --prepass PREPASS.json --out CHARGED.json
```

#### Restart cost (#594): `restart`

`restart` interrupts a completion at each boundary the finalisation record declares
(`RESTART_BOUNDARIES`: after an LD block, before the merge, after a band, before the side
tables, the Dense records, the Dense index, inside the Hybrid's own unit, and with the Hybrid
finished but unpublished), by raising in the function the kill falls in, then resumes it
with `complete-hybrid-resume`, each in its own bounded invocation (BLAS at one thread,
300 s, 4 GiB tree RSS and 4 GiB scratch, as `run`'s). Beside them it runs the same
completion uninterrupted and, with `--legacy`, #569's resume from the blocks alone (the
record removed after a kill before the Dense index). Every resumed release's reference must
equal the uninterrupted one's, or the run stops. Each resume records the record's ledger
(`hybrid_checkpoint.Ledger`) and the process's `/proc/self/io`. What each counts:

- `checked_files` / `checked_bytes`: the staged files held to a marker by `stat` alone,
  and the sum of their sizes; no byte of them is read. A file checked at two boundaries
  in one resume is counted twice, so the bytes can exceed the staged release's size.
- `reread_bytes`: the record's own files the record reads back -- markers, band records,
  the merge's arrays, the source listing (`source.json`), the copies a replay puts back. A
  band record counts the fields read, as stored in its archive, not the whole file: past
  the side tables a resume reads its counts alone, not its side-table entries (since
  941af2e6; before, every field, counted as the file's size). It is a lower bound on the
  record's bytes read: `record.json`, read again at each bindings check, is not counted, nor
  are the staged files a unit copies before it runs, nor a band archive's directory. A
  system-call trace of a resume through the Hybrid's unit, at 16462112 on the tests' study,
  counted 104,126 B of record files read where the ledger said 73,446.
- `source_checked_files` / `source_checked_bytes`: the source's files outside its Dense
  Component held to the record's `source.json` by `stat` alone, and their sizes (since
  92b7e340); no byte of them is read for it.
- `/proc/self/io` (`rchar`, `read_bytes`): everything else the process read, which the
  ledger does not see -- the input checks (source manifests hashed, the panel, the genome
  mapped), the axis made again, the Overflow decode, the Hybrid unit's reads of the Dense
  outputs, and Python's own imports.

Two different fallbacks are easy to confuse. **Observed MAF floors**: a source whose
`analyses.tsv` records them (#568) is read for none; one built before #568 has its floors
derived again on every resume, the Dense grid's by `grid_floors` and the Overflow's from
its decode -- including the resume that finds the Hybrid finished, which otherwise decodes
nothing. **The old checkpoint**: one without `finalisation/` (#569, or killed before the
merge was recorded) resumes from its blocks, every unit after them run again (`--legacy`).
It approves no speedup; the 1- and 2-worker acceptance gate stays `run` and
`compare --ticket 593`, unchanged.

**Restart is not the scaling experiment.** `restart` measures what an interruption costs, at
one and two workers, and refuses more. Its record's `scaling` names the worker counts
`SCALING_WORKERS` declares (1, 2, 4, 8, 16, 32): 1 and 2 measured, 4–32 pending. Worker scaling
is measured from `run`'s records by its own protocol, [Hybrid finalisation worker
scaling](hybrid-worker-scaling.md). That protocol has evidence at 1 and 2 workers (#594's
fresh-path gate, above). The 4–32 points stay pending until a resource budget is approved; a
larger point may exceed the 4 GiB invocation budget, and the bounded worlds' 3 bands cap the
band write and top-hit scan at three workers.

```bash
pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py restart \
    --work /path/to/scratch/594 --workloads sparse --workers 1 2 --legacy \
    --out RESTART.json --logs RESTART_LOGS
```

**#594's restart evidence** (20 Dec). There are two records, measured separately. In both, the
run directory reads `<run>`.

- **`opengwasdb_594_hybrid_restart_matrix.json`** covers every boundary, `--legacy` included, on
  the sparse world at one and two workers. It ran **b0a325dc**: package fingerprint `e8ff56f8…`,
  from a frozen copy, so its `commit` is empty. At this revision a resume that finds the Hybrid
  finished checks every staged file by `stat`. It does not yet hold the record's bindings, and
  it decodes the Overflow. 7005818e corrects both.
- **`opengwasdb_594_hybrid_restart_publish.json`** covers the publish boundary alone, at
  **7005818e** (`0fd658d8…`), from a clean checkout.

Every resumed release is the uninterrupted one's (`same_release`).

These are **restart costs**: one repetition each, on a shared host at load 11–29. They are not
performance figures; the fresh-path timing is the gate above. The times are:

- **Interrupted:** the killed attempt's own time, which is sunk.
- **Resumed:** the resume's time inside its process, with the whole invocation's time
  (interpreter and imports included) in brackets.
- **Fresh:** the same completion uninterrupted, in the same record.

An interruption costs the two together; the restart saves fresh minus resumed. "Bytes checked"
are the staged files' sizes, held to their markers by `stat` and never read. "Reread" are the
record's own files read back (`hybrid_checkpoint.Ledger`). Everything else read is in each run's
`io`.

| Interrupted at | 1 worker: interrupted / resumed / fresh s | 2 workers: interrupted / resumed / fresh s | Reused → replayed | Bands reused / written (1, 2 workers) | Staged files checked (MB) | Record reread (MB) |
|---|---|---|---|---|---|---|
| after an LD block | 16.4 / 117.1 (121.5) / 109.7 | 15.4 / 60.1 (64.2) / 50.6 | – → – | 0 / 3, 0 / 3 | 31 (34.8) | 0 |
| before the merge | 86.4 / 46.1 (50.5) / 109.7 | 55.3 / 36.0 (40.6) / 50.6 | – → – | 0 / 3, 0 / 3 | 31 (34.8) | 0 |
| after a band | 94.0 / 34.6 (39.0) / 109.7 | 60.9 / 28.8 (33.2) / 50.6 | merge → bands | 1 / 2, 2 / 1 | 316–326 (144.4–144.7) | 2.53–2.88 |
| before the side tables | 103.3 / 26.8 (31.0) / 109.7 | 64.1 / 25.0 (29.5) / 50.6 | merge → bands | 3 / 0, 3 / 0 | 336 (144.8) | 3.14 |
| in the Dense records | 102.0 / 26.4 (30.8) / 109.7 | 60.6 / 16.5 (20.6) / 50.6 | merge, bands → records | 0 / 0 | 302 (109.6) | 3.15 |
| before the Dense index | 94.3 / 28.3 (32.7) / 109.7 | 64.0 / 24.8 (29.5) / 50.6 | merge, bands, records → – | 0 / 0 | 228 (73.7) | 3.16 |
| in the Hybrid's unit | 109.9 / 21.5 (26.1) / 109.7 | 68.6 / 13.5 (17.1) / 50.6 | the four Dense units → hybrid | 0 / 0 | 153 (37.7) | 3.25 |
| finished, unpublished | 75.2 / 1.9 (5.4) / 109.7 | 77.5 / 2.7 (7.2) / 50.6 | hybrid → – | 0 / 0 | 208 (39.4) | 0.05 |
| `--legacy`: no record, from the blocks | 85.1 / 34.8 (37.9) / 109.7 | 58.1 / 25.6 (29.7) / 50.6 | – → – | 0 / 3, 0 / 3 | 31 (34.8) | 0 |

**The finished boundary at 7005818e** (`…_restart_publish.json`, fresh 118.5 s at one worker and
71.0 s at two):

- The resume took 0.2 s (3.4) and 0.3 s (4.7), against 1.9 s and 2.7 s at b0a325dc.
- It checked the same 208 files (39.4 MB) by `stat`, held every binding to the record, and read
  47,389 B of record.
- The source's floors are recorded, so it decoded nothing and wrote no scratch.

**Reading the matrix:**

- **Before the merge is recorded,** a resume has nothing past the blocks to reuse. Its work is
  the old checkpoint's resume (`--legacy`), though it took 46.1 / 36.0 s here against 34.8 /
  25.6 s, in one repetition each. A kill after the first block resumes slower than a fresh run,
  because its LD pass also restarts the work it lost.
- **Once the merge is recorded,** a resume writes only the bands not recorded and replays only
  the unit it was in.
- **The fresh time** differs between the two records (109.7 and 118.5 s at one worker) and from
  the gate's medians. That spread is the host's.
- **The checkpoint** held 41–46 MB of staged release from the merge onward, against 0.6–3.3 MB of
  blocks before it.

**What it does not cover.** Each kill raises an exception inside the process, at a declared
function. The record's own files are fsynced; shards and band records are not. A host crash can
therefore leave a recorded file torn. A stale or torn file is refused by name (the interruption
tests cover each case), and the recovery is to remove the checkpoint's `finalisation/` and
`staged/`, which resumes from its blocks, or to use `--overwrite`. The same recovery applies to a
record from another package version or record format. A checkpoint from before #594 has no
record and resumes from its blocks, as `--legacy` measures.

**An independent tiny probe at 7005818e** (not archived; it ran under `strace` and call
counters, so its times only identify repeated work):

- **Design.** It completed the tests' study from two sources, one recording its observed MAF
  floors and one built before #568. Each was killed twice and resumed twice along two chains:
  - in a band, then entering the Hybrid's unit, then published;
  - entering the Hybrid's unit, then at publication, then published.
- **Answers.** All seven comparisons give the same release, and every resume checks the
  source's identity, sample sizes, floors and panel again.
- **Writes.** No Dense plane shard was written by two invocations: 13 + 60 shards across a
  chain, the fresh run's 73. The only files written more than once are the Hybrid unit's three
  declared Dense files, `record.json`, `panel-read-version` and the Overflow scratch, which is
  never recorded.
- **The finished resume, recorded floors:** no Overflow decode and no Dense cell read. It checked
  146 staged files by `stat` and read 34,492 B of record and 66,521 B of source (its manifests
  and tables).
- **The finished resume, pre-#568 source:** one decode and the 40-cell `grid_floors` pass, which
  its floors need.
- **The same resume at earlier revisions.** At 16462112 it checked no staged file before
  publishing, and decoded the Overflow for both sources; the same trace counted that. b0a325dc
  added the `stat` check of every staged file against the last marker, which the matrix above
  records (208 files). 7005818e also holds the record's bindings and decodes the Overflow only
  where the floors need it.
- **Ledger limits.** `reread_bytes` is a lower bound: `record.json` is re-read at each bindings
  check and not counted.

---

### `measure_pilot_releases.py`

Records, for each Store Release named on the command line, what the #117
pilot-rebuild evidence in ADR 0037 and the CHANGELOG was measured against:
per-store and per-component cell counts, the encoding plan each release
declares, compressed bytes for the whole release, each component and each
statistic plane, the standalone validation outcome, the source identity and
checksums the release itself records, and the measured commit and timestamp.
It is the repository-side harness the ADR's B/cell tables needed: a `du` of
the `eaf` plane divided by that plane's recorded `n_cells` reproduces the
"rebuilt-pilot plane B/cell" column, and a per-variant array such as
`eaf_reference` divided by its `n_cells` reproduces ADR 0037 section 4's
figures, without re-reading the stores.

**Output file written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_pilot_rebuild_measurements.json` | One record per measured store |

**Usage** — regenerate the committed artifact from the rebuilt pilot stores
(must be run where the stores live, e.g. the IEU compute node's
`/data/opengwasdb/wip/rebuild-117/`):

```bash
pixi run -e dev python benchmarks/measure_pilot_releases.py \
  /data/opengwasdb/wip/rebuild-117/finngen-r13__r13-pilot-20 \
  /data/opengwasdb/wip/rebuild-117/eqtlgen-cis-pilot__pilot-10 \
  /data/opengwasdb/wip/rebuild-117/eqtlgen-cis-pilot__pilot-10-completed \
  /data/opengwasdb/wip/rebuild-117/gwas-catalog-eur-hybrid__eur-hybrid-pilot-10 \
  /data/opengwasdb/wip/rebuild-117/gwas-catalog-eur-hybrid__eur-hybrid-quant-pilot-10 \
  /data/opengwasdb/wip/rebuild-117/metabolome-plasma-2023__2023-chen-full-european \
  /data/opengwasdb/wip/rebuild-117/pqtl-interval-2018__2018-sun-pilot-10 \
  --output docs/benchmark-output/opengwasdb_pilot_rebuild_measurements.json
```

A missing store, unreadable manifest or component without a plane to count
stops the run with a message naming the store, and nothing is written — the
driver refuses to publish a partial artifact. Validation failures are
recorded, not fatal: the format-2.0 #117 rebuilds predate later validator
rules (#127 truncated ALIDs, #135 unchunked per-variant planes), so an
artifact that silently dropped a store failing those rules would
misrepresent what was measured.

---

### `measure_epic307_evidence.py`

One command for epic #307's timing evidence. It re-derives the epic's tables
from the inputs they were assembled from and writes one JSON artifact:

1. **Steps and phases** — for every `records/<step>.json` of each
   `--store LABEL=PATH`: the step's wall time, every `log_phase` pair
   (`X: start` … `X: done in 1h28m`) with its start, end and span (the
   minute-rounded `done in` value is recorded beside it, not instead of it),
   every progress phase (`X: n/N done (extra) — elapsed …, ETA …`) with the
   pace it achieved, and the count of lines that looked like a phase or
   progress line and did not parse. A step or phase "overlaps a window" when any
   part of it falls inside one; windows are half-open intervals on the log
   lines' own clock.
2. **The reader A/B** — for each `--source CAPABILITY=PATH`, three sides
   interleaved round by round in fresh interpreters: the current reader, a
   control reader exported with `git archive` from `--control-revision` (the
   epic measured at `d405de0`, and both readers changed after it), and the parse
   floor. A reader side reads the associations as Pass 2 does: as the reader's
   association batches where it offers them (FinnGen, since #318), else one at
   a time, so against a control from before #318 the A/B is batches against
   rows. The floor
   is recorded by its method: a `pandas` C-engine read of the seven columns a
   tabular association row is built from plus `z = beta / sebeta`, or the
   GWAS-VCF reader's own `bcftools query` format with no per-record Python. Both
   skip orientation and Analysis admission, so they bound the gain rather than
   predict it. Every side reports the `opengwasdb` it imported, and a reader
   that streams a different number of associations than the control is refused.
3. **The comparison** — every figure in the epic's tables beside its measured
   value, whether the record reproduces it, and the reason when it does not.

`--store` requires a valid `--tz ZONE`: the Store host's declared **log-clock
zone**, not the machine executing the parser. It is also required for
`--window`. UTC record timestamps and offset-bearing window endpoints convert
to that zone before dropping `tzinfo`; naive log lines and window endpoints
retain their wall-clock readings. `log_clock_tz` and `method_note` record the
declaration even without daily windows. The public `parse_record`,
`measure_store`, `parse_window` and `daily_windows` APIs likewise require `tz`.
There is no implicit Europe/London or executing-host fallback (issue #436).
The artifact keeps naive ISO timestamps and wall-clock duration semantics:
a naive log line in the repeated fallback hour cannot distinguish `fold`.

`--window START/END` is one interval (an END before its START ends the next
day). `--daily-window HH:MM-HH:MM --tz ZONE --daily-from DATE --until DATE`
repeats the nightly snapshot from `--daily-from` over every night up to
`--until`; without it a step that ran overnight is reported at the pace the
backup let it have. The daily window is an assumption read off 22 Oct's
observation and applied back to 14 Oct, the first night of the October
records, where OGS-00016's build slows in the same hours; the September build
is left outside it, the epic having read it as clean. The artifact records it
as an assumption. `--store` takes a replaced or retired Store's directory
too, under any label: the September OGS-00009 build and OGS-00010's completion
are read from where those Stores' files now sit.

**Output file written to `docs/benchmark-output/`:**

| File | Description |
|---|---|
| `opengwasdb_epic307_evidence.json` | Per Store: every step with its phases, window flags (`null` where a time is unknown) and clean rates, including each clean interval more than 3x the median; per source: the reader A/B samples, per-round paired ratios, medians, control and floor method; the epic comparison with a verdict, a checked reason and checked notes per row; the run's revision, argv and `host` load window. **Not a quiet-node measurement**: read the load at its start and end in the artifact's `host` block, and each sample's in `reader_ab[].samples`, before reading any timing. |

**Usage** — the sources are read-only and every side is I/O bound, so take the
host's shared heavy-job lock around it (`flock -w 14400 <lock> …`); the artifact
records the 1/5/15-minute load at the run's start and end, and per A/B sample:

The control is the epic's own revision. The harness runs `git archive` on it,
fingerprints the archive's own bytes, and imports the exported tree in the
control's fresh interpreters, so the fingerprint names the commit and not a
tree someone left on disk:

```bash
pixi run -e dev python benchmarks/measure_epic307_evidence.py \
  --store OGS-00009=/data/opengwasdb/stores/OGS-00009 \
  --store OGS-00016=/data/opengwasdb/stores/OGS-00016 \
  --store OGS-00017=/data/opengwasdb/stores/OGS-00017 \
  --store OGS-00011=/data/opengwasdb/stores/OGS-00011 \
  --store OGS-00012=/data/opengwasdb/stores/OGS-00012 \
  --store OGS-00013=/data/opengwasdb/stores/OGS-00013 \
  --store OGS-00009-sept=/data/opengwasdb/stores/OGS-00009/replaced/20261021T223815Z \
  --store OGS-00010-retired=/data/opengwasdb/work/retired/OGS-00010 \
  --window 2026-10-22T01:06/2026-10-22T16:10 \
  --daily-window 01:06-16:10 --tz Europe/London \
  --daily-from 2026-10-14 --until 2026-11-02 \
  --source opengwasdb.finngen-r13=/data/opengwasdb/finngen-r13/releases/r13-full/source/finngen_R13_AB1_ACTINOMYCOSIS.gz \
  --source opengwasdb.gwas-vcf=/data/opengwasdb/raw/gwas-vcf/ukb-b/ukb-b-10001.vcf.gz \
  --control-revision d405de0 \
  --repetitions 6 --source-repetitions opengwasdb.gwas-vcf=10 \
  --output docs/benchmark-output/opengwasdb_epic307_evidence.json
```

`--repetitions` is the rounds per source: an even number, six by default, so
head and control each lead half of them; `--source-repetitions CAPABILITY=N`
gives a cheap source more rounds. The A/B reports each round's head / control
ratio with that round's load and who ran first, the sign test and the Wilcoxon
signed-rank p over the ratios, and names a direction only from at least six
rounds with both p under 0.05; otherwise the row says the run is not resolved.
The artifact records the control's revision and the fingerprint of the
`opengwasdb` each side imported, and the run is refused if the control's
fingerprint is not the archive's or is this checkout's. The output path is
checked first, so a committed artifact is refused before any sample is taken.

A step's `wall_seconds` is the record's own `elapsed_seconds`, and its phases
need not sum to it: a step can run for hours outside any phase it logs, and that
unattributed time is the point of #308–#310. The Stores named above are the
epic's own (OGS-00009 and the full-size OGS-00016/17/11, plus OGS-00012/13 for
its step rows); a Store re-encoded after its build still has the build's
records, so these baselines are times, not bytes.

**The after-measurement (#322).** `--after LABEL` names a `--store` holding an
end-to-end run on the finished engine: OGS-00009 rebuilt from its own inputs and
run as the Store Release Build plans it after opengwasdb-stores#357/#358 (the
Dense build with its inline Top-Hit Index and no standalone rebuild, validation
at the build's worker count, the hm3 subset, Reference Completion and the
completed release's subset, overview, validation and Observed-View Check). The
artifact gains an `after` block (`benchmarks/_epic307_after.py`): every row of
the epic's OGS-00009 table with #311's baseline -- the same derivation over the
published Store's October records -- the after value, their ratio, and each of
the epic's projections for that row (after steps 2–4, and the two step-5
scenarios) marked `met` or `missed`, a miss with its checked reason. A
projection is met at most 5% (or one second) above it; the standalone Top-Hit
rebuild meets its zero only when the after Store has no record of it. The
block also attributes the run's unprojected phases (completion's five, #309;
the EAF survey's, #310), sums every planned step, and judges milestone #388's
"an evening" (9 h) on the span from the first step's start to the last step's
end, with the largest attributed phase beside the verdict. The after-measurement
reads records only; `--source` adds the reader A/B as before.

`--cold` adds two sides to the reader A/B, `parse_floor_cold` and
`reader_base_cold`: the same measurement on the file just evicted from the page
cache (`posix_fadvise(POSIX_FADV_DONTNEED)`, no privilege needed), each sample
marked `page_cache: evicted`. Every other sample follows an untimed warming read,
so without them nothing says what a cold read costs, and the epic's single
readings may have been cold ones. The floor and control-over-floor rows then
check their reasons against both: the epic's reading among the cold samples, or
the epic's ratio nearer the cold one; and where the cache moves the ratio less
than its distance from the epic's, they say it cannot be separated. A cache
explanation is consistent with those samples, not proof of an unrecorded
historical cache state.

`--reader-evidence FILE` instead carries an existing A/B unchanged, preserving
its original revision, timestamp and hash in `reader_evidence_origin`. It cannot
be combined with `--source`: old head/control comparisons still concern the old
head. `--reader-cache-probes DIR` attaches #322's existing exploratory probe
logs separately, without replacing the original samples or calling a reader.

```bash
pixi run -e dev python benchmarks/measure_epic307_evidence.py \
  --store OGS-00009=/data/opengwasdb/stores/OGS-00009 \
  --store OGS-00009-322=<RD>/scratch/322/OGS-00009 \
  --window 2026-10-22T01:06/2026-10-22T16:10 \
  --daily-window 01:06-16:10 --tz Europe/London \
  --daily-from 2026-10-14 --until 2026-11-02 \
  --after OGS-00009-322 \
  --reader-evidence docs/benchmark-output/opengwasdb_epic307_evidence.json \
  --reader-cache-probes docs/benchmark-output/epic307_322/reader-cache \
  --output <RD>/scratch/322/after-reproduced.json
```

| File | Description |
|---|---|
| `opengwasdb_epic307_after.json` | Baseline/after phase rows, all epic projections, unprojected steps and milestone #388's verdict; carried reader evidence and cache-probe attribution. |
| `opengwasdb_epic307_profiles.json` | All existing whole-tree snapshots and three native worker profiles, with sample-weighted native shares and input hashes. |
| `opengwasdb_epic307_after.md` | Measurement discussion, full-size #312 proof, correctness classification, reader attribution and artifact-only reproduction commands. |

The completed release took **36,777.574 s**, missing nine hours by
**4,377.574 s**, principally the **16,443.2 s LD-block phase**. Pass 2 is the
only phase projection missed; OGS-00009 still uses per-row GWAS-VCF. See the
measurement discussion for the distinction between the epic's six-step sum
and the complete release, and the historical SE narrowing that its strict
codec-only comparison bound does not include.

`benchmarks/summarise_epic307_profiles.py RUN_DIR --output OUT` reads only
existing py-spy files. Native shares pool sample counts before division;
non-native numpy callers are not classified as interpreter time.
`benchmarks/attribute_epic307_comparison.py SCRATCH --output OUT` reads the
completed comparison, Admission Record and eight variant metadata rows; it
never repeats the statistic-plane comparison. Both outputs record provenance.
Do not rebuild OGS-00009 or repeat its completion/index/comparison to regenerate
the summaries.

---

### `compare_top_hits.py`

Recovered from #322's original scratch harness, this read-only command compares
all Top-Hit Index arrays as decoded values, the index group's attributes and
each tier's attributes. It also counts each tier's hits in 1,024-Analysis
column bands (ADR 0058). The JSON records its committed generator, invocation
and code provenance; a difference returns exit status 1. Its output must be
outside both input Stores. It never rebuilds an index.

The exact invocation for the two already-built OGS-00009 Stores is recorded in
`docs/benchmark-output/epic307_322/top-hits-comparison-provenance.json` and the
measurement discussion. That note links the original measurement to the
recovered committed harness; the full-size comparison was not repeated for
review. Unit fixtures reproduce all 24 arrays and three nonempty bands.

### `compare_store_releases.py`

Compares two Store Releases array by array (metadata, decoded values), with
`analyses.tsv`, `variants.tsv.gz` and the encoding plans. Arrays are compared
position by position, so two releases whose variant axes differ are not
comparable that way.

`--aligned` (#322) compares two Dense releases whose axes differ -- a rebuild
that drops rows (#376's off-primary lifts) or spells an indel's ALID the other
way round (#381) -- through the reader every query uses. Different declared
Reference Assemblies are refused before alignment: a coordinate string is not
cross-assembly identity. Rows are matched by ALID exactly, as
`check-observed-view` maps them. Opposite-order indels left over are paired as
historical respellings only across the format-semantics boundary: one release
before 0.2.2 with sorted indels, the other at 0.2.2+ with reference-first indels.
The right-hand Z is then negated and EAF taken as `1 − EAF`. Two reference-first
Stores' opposite-order indels remain separate left/right-only identities: they
may be a real insertion and deletion (ADR 0079). Ambiguous pairs stay unpaired. Each pair's decoded Z, SE and EAF are compared
cell by cell. A differing SE is counted three ways: a `float16` rounding of the
other side (#355), within both releases' codec bound (a refitted `int8_residual`
model re-quantises every coded cell: half a `residual_range / 127` step each in
log space), or beyond it. Nothing is called expected: the caller names the change
behind each kind. It runs on the fork pool with `--n-workers`, a band of
`--band-rows` rows at a time.

```bash
pixi run -e dev python benchmarks/compare_store_releases.py REBUILD PUBLISHED \
  --aligned --n-workers 32 --output OUT.json
```

Beside `OUT.json` it writes `OUT.unmatched.tsv` (every row not matched by ALID,
with its Store Variant Table row) and `OUT.codes.npz` (every compared pair's rows
and its difference code, the bits in the report's `row_codes`).

---

### #244: zarr-python 3's read levers, and the 0.2.0 shape screen

#244 moved the package to zarr-python 3.4. These scripts measured what that
cost, which runtime settings recovered it (ADR 0056), and whether the move is
safe for builds. They also screened chunk shapes for format 0.2.0 (#246), and
measured the duplicate EAF read (#253). Their outputs are committed under
`docs/benchmark-output/opengwasdb_zarr3_read_levers/`.
`PROVENANCE.md` in that directory says, for each output, which script made it,
which commit it measured and when. Most were measured once at #244 and not
re-run.

`_zarr3_levers.py` holds what the scripts share: the pipeline labels, the order
the shapes were timed in, and the readers for the attribution and harness
outputs. The shapes themselves are `_query_shapes.common_query_patterns`.

| Script | Measures | Output (in the directory above) |
|---|---|---|
| `zarr3_attribution.py` | the query shapes per zarr configuration, each in a fresh process under the checkout and environment it measures, configurations interleaved per round | `attribution/attribution.jsonl`, `decide_mw.out` |
| `zarr3_lever_tables.py` | the tables #244, #240, #246 and #253 quote, from those outputs, plus `decision` -- #246's configurations, conversion costs, set-L medians, whole-Analysis guard and memory, builder memory, files and shard sizes, the s256 difference, the top-hit A/B and the slice screen, all from the committed `docs/benchmark-output/opengwasdb_246_shapes/` artifacts -- for the ADR and the issue comments to paste verbatim | stdout |
| `top_hit_shard_ab.py` | #246's top-hit index, sharded against effectively unsharded: an interleaved A/B (both stores in one process, sides alternating sample by sample, every sample kept, result digests compared) | `docs/benchmark-output/opengwasdb_246_shapes/opengwasdb_top_hit_shard_ab.json` |
| `zarr3_blosc_decode.py` | one real `[1000, 1000]` chunk's decode time, Blosc threads off and on | `blosc_decode_{1,2}.json` |
| `zarr3_fork_probe.py` | whether forked workers finish their read under each lever | `fork_probe.out` |
| `zarr3_pool_fork_repro.py` | the standalone reproducer for zarr-developers/zarr-python#4478 | `repro_pool_fork_min.out` |
| `zarr3_fork_paths.py` | every fork-pool build path at `n_workers=2`, after the parent used the levers | `fork_paths-*.log` |
| `zarr3_fixture_trees.py` | one fixture store per builder path, with a given checkout's code | (trees, not committed) |
| `zarr3_compare_trees.py` | two such trees: chunk bytes apart from metadata, and whether differing chunks decode equal | `compare-split-*.txt`, `chunk-diff-decode-fused-default.json` |
| `zarr3_encode_scope.py` | compressed tile sizes and band-write time per lever, on real OGS-00009 | `encode_scope.out` |
| `zarr3_se_plan.py` | the SE encoding plan chosen on a real OGS-00009 slice, per lever and worker count | `se_plan_check*.out` (see below) |
| `zarr3_spot_queries.py` | spot queries with every returned array hashed, and the comparison of two records | `spot-*.json`, `spot-step1-compare.txt` |
| `shape_slice.py` | a 100,000-variant slice of OGS-00009 `z` in candidate shapes; its raw reads; per-plane decode times | `slice/slice_read_*.jsonl`, `slice/round1/`, `slice/decode_by_plane.jsonl`, `slice_build.out` |
| `shape_harness_geometry.py` | the arrays and chunks each harness shape reads, re-expressed per candidate chunk | `slice/harness_geometry.json` |
| `shape_screen.py` | the read cost model, the shape screen, the expected 0.2.0 times, the model's rank check, the slice table | `slice/{cost_model,screen,expected_020,screen_rank_check}.{json,out}` |
| `eaf_read_split.py` | each query's time inside the EAF reads, split by caller (#253) | `eaf/eaf_split_{1,2}.json` |
| `eaf_semantics_check.py` | which EAF residual SE decodes against on a Reference-Completed release (#253) | `eaf/eaf_semantics_check.json` |

`zarr3_se_plan.py`'s output is committed twice: the `1c27e64`/`8cc6ba1`
transcripts (#244), and `se_plan_check-format020.out` with
`se_plan_check_fused-format020.out`, the same six runs on a format 0.2.0 store,
whose command and date `PROVENANCE.md` records.

The #242 harness made the paired 2.18 / zarr 3 runs (`stage-a*`) and the
peak-memory runs (`rss-*`), each environment running its own checkout's copy:

```bash
(cd /path/to/base && pixi run -e dev python benchmarks/benchmark_store_comparison.py \
    --store zarr2=/data/opengwasdb/stores/OGS-00009/store.opengwasdb \
    --reps 3 --skip-rss --output /tmp/stage-a-step1-base.json)
pixi run -e dev python benchmarks/benchmark_store_comparison.py \
    --store zarr3=/data/opengwasdb/stores/OGS-00009/store.opengwasdb \
    --reps 3 --skip-rss --output /tmp/stage-a-step1-head.json
# Peak memory: the same with --reps 1 and without --skip-rss.
```

**Stage B**, #244's acceptance run, is the same harness as a back-to-back pair:
zarr 2.18 first, then zarr 3. Each run uses `--reps 5` with the peak-memory
probes, and starts only when the 1-minute load is below 3. A committed script,
not a hand, judges the pair against set L and the whole-Analysis guard:

```bash
(cd /path/to/base && PYTHONNOUSERSITE=1 pixi run -e dev python \
    benchmarks/benchmark_store_comparison.py --store zarr2=$OGS9 --reps 5 \
    --output /tmp/stage-b-base.json)
PYTHONNOUSERSITE=1 pixi run -e dev python benchmarks/benchmark_store_comparison.py \
    --store zarr3=$OGS9 --reps 5 --output /tmp/stage-b-head.json
pixi run -e dev python benchmarks/zarr3_lever_tables.py stage-b \
    --pair /tmp/stage-b-base.json /tmp/stage-b-head.json
```

A result within 30% of a limit, either side, makes the verdict "NOT YET" until a
second pair is given with another `--pair`. The whole-Analysis guard counts as a
limit for this. The committed pair is in the table above.

**Usage.** OGS-00009 is `/data/opengwasdb/stores/OGS-00009/store.opengwasdb` on
the IEU compute node. The query selection is the one the committed #242
baseline recorded. Start a timing run only when the 1-minute load is below 3.

```bash
# The attribution: five configurations, three rounds. The checkouts are the
# zarr 2.18 base (745796c, with its own environment), 708d179 from before the
# levers, and the head.
pixi run -e dev python benchmarks/zarr3_attribution.py \
    --store $OGS9 \
    --selection docs/benchmark-output/opengwasdb_store_comparison_ogs00009_zarr2.json \
    --config base_218=default:$BASE:$BASE/.pixi/envs/dev/bin/python \
    --config i_none=default:$C708:$HEAD_PY \
    --config ii_bt=default+bt:$C708:$HEAD_PY \
    --config iii_bt_fused=fused_mw1+bt:$C708:$HEAD_PY \
    --config iv_head=asis:.:$HEAD_PY \
    --rounds 3 --reps 7 --with-bulk --output-dir /tmp/attribution
pixi run -e dev python benchmarks/zarr3_lever_tables.py attribution   # or pairs, memory, ...

# Fork safety. A hang is the failure looked for: the probe prints HANG and exits 3.
pixi run -e dev python benchmarks/zarr3_fork_probe.py fused_mw1+bt --scratch /tmp/probe
pixi run -e dev python benchmarks/zarr3_pool_fork_repro.py --max-workers 1
timeout 600 pixi run -e dev python benchmarks/zarr3_fork_paths.py --out /tmp/fork-paths \
    --store $OGS9

# Build output: build the trees under each checkout with BLOSC_NTHREADS=1, then compare.
BLOSC_NTHREADS=1 pixi run -e dev python benchmarks/zarr3_fixture_trees.py --repo . \
    --out /tmp/trees-head
pixi run -e dev python benchmarks/zarr3_compare_trees.py split /tmp/trees-base /tmp/trees-head
pixi run -e dev python benchmarks/zarr3_encode_scope.py fused_mw1+bt --store $OGS9 \
    --scratch /tmp/enc
pixi run -e dev python benchmarks/zarr3_se_plan.py asis 4 --store $OGS9 --scratch /tmp/se

# The 0.2.0 screen: build the slice, read it (shape_slice.py's docstring has the
# three-round loop), then run the analysis steps in order.
pixi run -e dev python benchmarks/shape_slice.py build --source $OGS9 --out /tmp/slice
pixi run -e dev python benchmarks/shape_slice.py decode --source $OGS9 >> decode_by_plane.jsonl
pixi run -e dev python benchmarks/shape_harness_geometry.py --store $OGS9 \
    --output harness_geometry.json
S="pixi run -e dev python benchmarks/shape_screen.py"   # each step reads the one before
$S cost-model --outputs $OUT --json $OUT/slice/cost_model.json
$S screen --outputs $OUT --json $OUT/slice/screen.json
$S expected --outputs $OUT --json $OUT/slice/expected_020.json
$S rank-check --outputs $OUT --json $OUT/slice/screen_rank_check.json
```

The analysis scripts (`zarr3_lever_tables.py`, `shape_screen.py`) read the
committed directory by default, so they reproduce the committed tables and
JSON without a store. Every table #244, #246 and #253 quotes is byte-identical
to their output. `shape_screen.py cost-model` matches the committed
`cost_model.json` except in the last digits of its floats, and so does the
original script re-run: the least-squares fit is not bit-reproducible run to
run.

**#246's screening beyond the four converted shapes.** The cost model already
enumerates `[1000, 256]` and `[500, 256]` (`shape_harness_geometry.py`'s
`CANDIDATES`), so `screen.json` carries them; `shape_slice.py` now builds and
reads them too (`v3_r1000c256_s`, `v3_r500c256_s`). To keep #244's committed
round files intact, that read is a separate file each `shape_screen.py` step
picks up if present:

```bash
OUT=/tmp/epic240/246/levers           # a copy of the committed levers directory
pixi run -e dev python benchmarks/shape_slice.py build --source $OGS9 --out /tmp/epic240/246/slice
pixi run -e dev python benchmarks/shape_slice.py read /tmp/epic240/246/slice step1 \
  v2_c1000,v3_c1000_s,v3_c128_s,v3_c64_s,v3_r2000c128_s,v3_r4000c256_s,v3_r250c512_s,\
  v3_r1000c256_s,v3_r500c256_s > $OUT/slice/slice_read_step1_246.jsonl
S="pixi run -e dev python benchmarks/shape_screen.py"
$S rank-check --outputs $OUT --json $OUT/slice/screen_rank_check.json
```

The #242 harness needs one more piece of care: `v3-c64-topshard1` is the same
conversion as `v3-c64` with `--top-hit-shard-chunks 1`, so the artifact's
`dataset.layout` says which top-hit shard each store holds.

---

### `routing_fixture_trees.py` (#352)

The characterisation instrument for moving Variant Routing into its own module.
It builds one small Store, Variant Reference artifact or refusal per routing
path from fixed inputs, with whichever checkout `--repo` names, and compares two
such trees file by file. `inputs` writes the inputs once, with the base
checkout; `build` builds the 28 cases; `seed` fails the two checkpointed cases
after `pass2` and after `fold` and archives each checkpoint; `resume` resumes
those archives with another checkout. `compare` compares raw bytes, except that
a manifest is compared without its `created_at` and a gzip file decompressed;
with `--resumed`, against a resumed tree, an SQLite file is compared by its
dump, because a resume writes the index metadata a second time. The script's
docstring lists the paths and the commands.

Three cases, `dense-lift-n{1,2}` and `hybrid-panel-lift`, hold what a checkout
before #325 stores: both hg19 sources that land on `4:5501:A:G`, one with the other's
statistics. They are `until="#325"`: `build --cases base` builds them with the inputs'
base checkout, and the default `all` leaves them out for `dense-lift-collision-n{1,2}`
and `hybrid-panel-lift-collision`, the same inputs `since` #325, which expect the ALID
absent. No results of this instrument are committed; at the integration tip the
base and head trees of #325 compare equal over the eight cases both build, apart
from `admission.json`'s rules version (`admission/14` to `admission/15`).

Two cases, extraction's refusal of a reverse-strand lift, record an outcome that
arrived with #354's guard (98a6e7a), after the inputs' base (6415be4). Build
them with `--cases since` at that commit or later, build the base with
`--cases base`, and compare each part under the same `--cases`.

At 6415be4, two builds of the 26 base cases compare equal (1,906 files), and
each seeded checkpoint resumed at that commit equals the fresh checkpointed
build. Each case checks it reached its path (the ALIDs it must hold or lack, the
refusal it must raise, the dispute it must meet) before anything compares it.

## Comparison document

After all JSONs are present in `docs/benchmark-output/`, render the comparison report:

```bash
pixi run -e report quarto render docs/benchmark-output/opengwasdb_vs_besdq_comparison.qmd
```

The rendered HTML is written to the same directory.

---

## JSON schema

Every artifact written through `benchmarks/_artifact.py` —
`measure_pilot_releases.py`, `measure_top_hit_rebuild.py`,
`benchmark_se_residual_queries.py` and `benchmark_ukbb_dense.py` — records
its own provenance at the top level: `commit` (the short SHA the measurement
was taken at) and `measured_at` (UTC ISO-8601). An artifact without them, or
whose `commit` is older than the numbers beside it, is stale evidence.

All opengwasdb benchmark JSONs share a common top-level structure:

```json
{
  "dataset":  { "n_variants": int, "n_analyses": int },
  "build":    { "store_path": str, "build_seconds": float|null, "liftover_failure_count": int },
  "storage":  { "store_bytes": int, "store_mb": float },
  "selection": { ... query parameters used ... },
  "timings": [
    {
      "query": str,
      "median_ms": float,
      "p95_ms": float,
      "result_count": int,
      "besdq_zstd_median_ms": float,   // present if besdq baseline loaded
      "ratio_vs_besdq": float,         // present if besdq baseline loaded
      "row_api_median_ms": float,      // present if --row-baseline supplied
      "speedup_vs_row_api": float,     // present if --row-baseline supplied
      "notes": str                     // present if ratio > 2×
    }
  ]
}
```

The besdq baseline JSON (`besdq_ukb_chr1_benchmark.json`) uses a different
structure produced by `besdq/scripts/dense_05_query_benchmark.py`:

```json
{
  "zstd_bitshuffle": {
    "regional":      { "median_ms": float, ... },
    "phewas":        { "median_ms": float, ... },
    ...
  },
  "raw_float16": { ... }
}
```

## Reference Completion block profiles (#309, #422)

`profile_reference_completion.py block SOURCE LD_PANEL --block BLOCK.tsv
--work NEW_DIR --output result.json` runs the real fits and checkpoint writer
for one LD block. Its exclusive stage timings sum to the independently timed
block wall time, and the artifact records the commit, package fingerprint and
host load. Compare the same block and source at base and head, interleaving
runs under the run's timing lock. `kernel_cell_prep_and_fill_loop` retains its
historical stage name after #422 replaces the per-cell loop with arrays;
report it together with `owned_rows` against #309's recorded 23.5%.

Pass `--keep-checkpoint` to retain `NEW_DIR/profile-block.npz` for exact
comparison of every checkpoint array, including ALIDs, z/SE and quality rows.
The default still removes the profile's checkpoint. Both modes refuse an
existing work directory. #422 leaves checkpoint format 3 unchanged: it gathers
ALIDs encoded once per block, narrows z/SE to float32 at the same writer, and
keeps the existing field order, dtypes and long-ALID side arrays. A single-block
speed-up does not establish the epic's whole-release timing criterion.

The [16 Nov 2026 array-fill profile](../docs/benchmark-output/reference_completion_arrays_ogs00009.json)
records two interleaved base/head pairs on the same 7,024-variant,
2,514-Analysis block. Mean block time falls from 189.3 to
137.5 seconds (27.4% less); preparation plus ownership falls
from 24.5% to 1.1% of block time, beside #309's historical 23.5%.
Both real checkpoints are byte-identical, each with 9,833,613 fills. The
[completed OGS-00003 pilot comparison](../docs/benchmark-output/reference_completion_arrays_pilot_ogs00003.json)
finds identical decoded bytes in all 41 arrays and identical 13,570 quality
rows. This ten-Analysis pilot takes about 13 minutes on either revision;
its timing does not establish a whole-release speed-up.

## Indel normalisation: how many ALIDs would change (#479)

`measure_indel_normalisation.py` measures, against GRCh38, the indel ALIDs that
trimming and left alignment would respell, the distinct ALIDs that would merge
into another of the same source, and the joins between sources it would gain. It
reads four kinds of source through the package's owners: Store Releases
(`--store`, rows classed as observed, completion-added or no-source by what each
Store records; `--observed-predecessor` names an archived observed-only release
for a Store whose `source_alid` a conversion lost), LD panel indel-reference
tables (`--panel-table`, through completion's provenance-checked opener), a
GRCh37 Hail export lifted by the engine's own `lifted_rows` (`--lift-source`),
and the indels an Admission Record dropped for an undeclared reference
(`--dropped-indels`). It runs `bcftools norm -f <GRCh38> -m-any -c e` over each
source's REF-matching indels, checks bcftools against its own left shift,
compares VCF's left shift with SPDI/VRS full justification on the same rows,
and, for a merge of an observed row with a completion-added one, counts through
the Store Reader the Analyses that hold both an observed and an imputed cell.
Stores that still sort their indels are normalised under the readings GRCh38
allows and reported apart. It reads Stores only, and writes its scratch (a
derived primary-contig, upper-cased FASTA, and VCFs deleted after use) under
`--work`. `--workers` is at most 7, so the parent, its workers and one
`bcftools` each stay within 16 processes.

    pixi run -e dev python benchmarks/measure_indel_normalisation.py \
        --source-fasta /data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz \
        --work /data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/479 \
        --store OGS-00011=/data/opengwasdb/stores/OGS-00011/store.opengwasdb ... \
        --observed-predecessor OGS-00009=/data/opengwasdb/stores/OGS-00009/replaced/20261023T190459Z/store.opengwasdb \
        --panel-table ukb-eur=/data/opengwasdb/reference/ld/ukb/indel_reference.tsv.gz ... \
        --lift-source panukb-hg19=/data/opengwasdb/work/ogld/scratch/10/variants-autosomes.tsv.bgz \
        --dropped-indels dropped-OGS-00006=/data/opengwasdb/stores/OGS-00006/store.opengwasdb.admission ... \
        --workers 7

The run of 27 Nov 2026 (20 Stores, five panel tables, Pan-UKB, nine Admission
Records) is [`opengwasdb_479_indel_normalisation.json`](../docs/benchmark-output/opengwasdb_479_indel_normalisation.json),
and ADR 0108 reads it. Its `argv` names every source.

`--lift-source` measured the lift as it was: an indel placed by its first base.
#479 then made `lifted_rows` refuse an indel (`IndelLiftRefused`), so the option
runs at `739f8759`, the commit the artifact records, and at a later commit stops,
naming that commit. The script now reads through the owners (contig labels by
`is_primary_contig`/`normalise_chromosome`, the trim by `trim_alleles`, panel
tables by `indel_reference_rows`). Re-run so at `3e9c5c06` with every source but
`--lift-source` (18 min 46 s, 6.5 GiB peak): all 34 other sources and their 55 joins
are identical to the published run's.

## Indel normal form: `normalise_indel` against bcftools (#479)

`verify_left_align.py` holds ADR 0108's owner of an indel's VCF normal form,
`ogquery.cpra.normalise_indel` (moved from `opengwasdb.variants.left_align`, #517), to `bcftools norm -f <GRCh38>
-m-any -c e` on the indels of the Stores it is given, read as
`measure_indel_normalisation.py` reads them. It compares every row bcftools
respells, then a seeded random sample of the rows it leaves alone, up to `--n`;
checks that every row whose declared reference GRCh38 does not carry is refused;
and checks `FastaSequence.digest()` on the derived FASTA against the same digest
streamed from the gzip source. It exits non-zero on any disagreement. The default
suite cannot run it: it needs the 3 GB FASTA. One process and one `bcftools`.

    pixi run -e dev python benchmarks/verify_left_align.py \
        --source-fasta /data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz \
        --work /data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/479 \
        --store OGS-00011=/data/opengwasdb/stores/OGS-00011/store.opengwasdb \
        --store OGS-00004=/data/opengwasdb/stores/OGS-00004/store.opengwasdb

The run of 28 Nov 2026 at `5cbeea54` (OGS-00011 and OGS-00004: 9,845,392
REF-matching indels, 8,844 of which bcftools respells) is
[`opengwasdb_479_left_align_verification.json`](../docs/benchmark-output/opengwasdb_479_left_align_verification.json):
all 8,844 respelt rows and 1,156 sampled unchanged ones agree, the 10 REF
mismatches are refused, and the two digests agree. Re-run at `3e9c5c06`, after
`normalise_indel` and `FastaSequence` were split into two modules and the script
labelled contigs through the owners (4 min 55 s): every count identical.

## Indel spelling: alphabetical alleles with an I/D flag (#479)

`measure_indel_flag_scheme.py` measures the owner's alternative to reference-first
indel ALIDs (ADR 0108, "Alternative considered"): an indel spelt with its alleles
sorted, as an SNV is, and a fifth field saying whether the reference is the shorter
allele (`I`) or the longer (`D`). On the Stores and panel tables
`measure_indel_normalisation.py` reads, through the same readers, it counts per
Store the indels whose A1 would flip (their reference sorts second, so their
statistics would be re-signed), the flag on every shape of indel and the
equal-length substitutions that take none, a round trip from the scheme back to the
reference-first ALID (what SPDI and VRS are computed from), and, for the converted
Stores that sort their indels, how many flags GRCh38 alone could settle. Joins
between every reference-first Store and every panel are counted in both spellings.
At most 7 workers.

    pixi run -e dev python benchmarks/measure_indel_flag_scheme.py \
        --source-fasta /data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz \
        --work /data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/479 \
        --store OGS-00011=/data/opengwasdb/stores/OGS-00011/store.opengwasdb ... \
        --observed-predecessor OGS-00009=/data/opengwasdb/stores/OGS-00009/replaced/20261023T190459Z/store.opengwasdb \
        --panel-table ukb-eur=/data/opengwasdb/reference/ld/ukb/indel_reference.tsv.gz ... \
        --workers 7

The run of 28 Nov 2026 at `dd68171a` (20 Stores, five panel tables; 22 min 39 s
under host load, 3.5 GiB peak, counts identical to the first run's) is
[`opengwasdb_479_indel_flag_scheme.json`](../docs/benchmark-output/opengwasdb_479_indel_flag_scheme.json),
and ADR 0108's "Alternative considered" section reads it. Re-run at `3e9c5c06`,
reading panel tables through `indel_reference_rows` (5 min 38 s): every count and
join identical.

## Every ALID REF:ALT, signed for ALT: what would change (#517)

`measure_ref_alt.py` measures the owner's decision of 28 Nov (issue #517, ADR 0108
as revised) on the published Stores, read through the Variant Table's owner: every
row is put against the GRCh38 base or span at its position. A row whose A1 is the
reference is **re-signed** (its statistics refer to A1 today, to ALT then); one
whose A2 is the reference is **respelt** (its alleles swap) and keeps its sign. It
also counts strand flips (only a reverse complement matches), rows where **neither
allele is the reference** (#517's new drop), indel REF mismatches, the sorted
Stores' indels the genome cannot settle, and each indel's left shift. A re-signed
row's cells are bounded by the Store's Analyses; the arrays are not read. The
genome is written once as one memory-mapped byte file, and each Store's REF lookup
is timed apart from reading its table: the SNV gather from the memory map, and
`normalise_indel` over every indel. At most 7 workers.

    pixi run -e dev python benchmarks/measure_ref_alt.py \
        --source-fasta /data/opengwasdb/work/ogld/scratch/10/downloads/hg38.fa.gz \
        --work /data/opengwasdb/work/orchestrate/opengwasdb-367/scratch/479 \
        --store OGS-00013=/data/opengwasdb/stores/OGS-00013/store.opengwasdb ... \
        --workers 7

The run of 28 Nov 2026 at `b82d4595` (20 Stores; 6 min 3 s, 11.1 GiB peak, 7 workers)
is [`opengwasdb_517_ref_alt.json`](../docs/benchmark-output/opengwasdb_517_ref_alt.json),
and ADR 0108's "What REF:ALT changes" reads it. Re-run at `3e9c5c06`, trimming by
`trim_alleles` and judging strand flips by `span_lift.reverse_complement` (6 min 17 s):
every count identical; only the timings, taken under host load, differ.

## The Dense `n` grid's encoding: bytes per cell (#585)

`measure_dense_n_encoding.py` measures what ADR 0117 chose the Dense per-variant N grid's
codes from. Each source's `n` column, in genomic order, is cut into the grid's
1,000-row inner chunks and compressed with the Store's own codec (`compressor()`), each
shard index entry counted, as `uint32`, `uint32` through a delta filter, a per-Analysis
dictionary (`uint8` or `uint16` codes plus the dictionary) and `float32`. `--pick 10`
lists the first ten GWAS-SSF Analyses of OGS-00011 whose N varies in their first 300,000
rows, in a shuffle seeded with 585: the eight measured, and the two that replace the
eight's non-whole GCST005811 and GCST90012007 in the whole-count comparison. Read-only on
the sources.

    pixi run -e dev python benchmarks/measure_dense_n_encoding.py \
        --analyses-tsv /data/opengwasdb/stores-0.4.0/OGS-00011/work/analyses.tsv --pick 10
    pixi run -e dev python benchmarks/measure_dense_n_encoding.py \
        --analyses-tsv /data/opengwasdb/stores-0.4.0/OGS-00011/work/analyses.tsv \
        --out docs/benchmark-output/opengwasdb_585_dense_n_encoding.json \
        GCST003373 GCST005811 GCST90012007 GCST90274782 GCST90310293 GCST90451722 \
        GCST90451754 GCST90624175 GCST90628013 GCST90809414

The run of 12 Dec 2026 (10 sources, 4 min 16 s; the pick 9 s) is
[`opengwasdb_585_dense_n_encoding.json`](../docs/benchmark-output/opengwasdb_585_dense_n_encoding.json),
and ADR 0117's "Evidence" reads it: over the eight whole-count sources' 92,565,377 cells,
`uint32` takes 1.801 bytes a cell, the dictionary 1.607, the delta filter 1.933 and
`float32` 1.998.
