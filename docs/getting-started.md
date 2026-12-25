# Getting started

This page takes a fresh checkout to a local Store Release, validates it, and runs the query commands used by the rest of the documentation. It deliberately uses an in-repository fixture so the first run needs no production data or machine-specific paths.

## Install the development environment

To use the package without a checkout, `pip install opengwasdb` is enough;
[Installing OpenGWASDB](install.md) covers that, and this page's commands work
with it once `pixi run -e dev` is dropped. For a checkout, install
[Pixi](https://pixi.sh), then run commands through the Pixi environments declared in `pyproject.toml`:

```bash
pixi run -e dev test        # pytest
pixi run -e dev lint        # ruff check .
pixi run -e dev typecheck   # mypy opengwasdb
```

The `dev` environment includes Python dependencies plus native tooling such as `bcftools`. The separate `report` environment is only needed for rendering benchmark Quarto documents:

```bash
pixi run -e report quarto render docs/benchmark-output/opengwasdb_vs_besdq_comparison.qmd
```

For ad hoc Python commands, use the managed interpreter rather than a bare system `python`:

```bash
pixi run -e dev python -c "import opengwasdb; print(opengwasdb.__version__)"
```

## Build a tiny Dense Store Release

The tiny source is `docs/examples/tiny/`. Its build manifest, `manifest.tsv`, has one row per Analysis; each row names that Analysis's association TSV (`height_eur.tsv`, `ldl_eur.tsv`), which holds associations only. Together they have four observed associations across two Analyses and three variants. It is intentionally small; production Store Releases are normally built from GWAS-VCF, GWAS-SSF, BESD, or the `opengwasdb-stores` generators.

```bash
rm -rf /tmp/opengwasdb-tiny.opengwasdb /tmp/opengwasdb-tiny.admission
pixi run -e dev opengwasdb build-dense \
  /tmp/opengwasdb-tiny.opengwasdb \
  --manifest docs/examples/tiny/manifest.tsv \
  --store-id tiny \
  --release-id observed-v1 \
  --admission-record /tmp/opengwasdb-tiny.admission
```

Every builder writes an Admission record -- what each Analysis examined,
admitted and dropped, and why -- to the directory `--admission-record` names,
beside the Store and never inside it (ADR 0072).

Expected shape:

```json
{"association_coverage": "gwas", "n_analyses": 2, "n_variants": 3, "output_path": "/tmp/opengwasdb-tiny.opengwasdb"}
```

## Validate and inspect the Store Release

Always validate a Store Release before treating query results as evidence:

```bash
pixi run -e dev opengwasdb validate /tmp/opengwasdb-tiny.opengwasdb
```

Expected output:

```text
valid
```

On a full-size Dense release, `--n-workers N` reads the planes' bands on N forked
workers, as many as a quarter of the host's available memory holds, and reports
exactly what one process reports.

Inspect the release envelope and declared encodings:

```bash
pixi run -e dev opengwasdb info /tmp/opengwasdb-tiny.opengwasdb
```

You should see `format_version: 0.3.0`, `primary_layout: dense`, and `completion_state: observed_only`.

## Query by variant

`query-phewas` extracts one variant across all Analyses. Identifiers may be rsids or canonical ALIDs.

```bash
pixi run -e dev opengwasdb query-phewas \
  /tmp/opengwasdb-tiny.opengwasdb \
  rs111 \
  --variant-info
```

Expected rows:

```text
analysis_id	analysis_label	rsid	chromosome	position	alid	effect_allele	other_allele	z	se	beta	p	eaf	association_status
height_eur	Height EUR pilot	rs111	1	100	1:100:A:G	A	G	2	0.0999756	0.199951	0.0455	.	observed
ldl_eur	LDL EUR pilot	rs111	1	100	1:100:A:G	A	G	-6	0.199951	-1.19971	1.97e-09	.	observed
```

The `.` in `eaf` is intentional for this fixture: it carries no Effect Allele Frequency plane, so the query returns absence rather than fabricating a default.

## Query by exact variant and Analysis

`query-lookup` takes comma-separated variants and comma-separated Analysis IDs. The second query uses the canonical ALID after allele normalisation; the source row at position 200 is stored as `1:200:C:T` and its signed `z` is negated because the source effect allele was not canonical A1.

```bash
pixi run -e dev opengwasdb query-lookup \
  /tmp/opengwasdb-tiny.opengwasdb \
  1:200:C:T \
  height_eur \
  --variant-info
```

Expected row:

```text
analysis_id	analysis_label	rsid	chromosome	position	alid	effect_allele	other_allele	z	se	beta	p	eaf	association_status
height_eur	Height EUR pilot	rs222	1	200	1:200:C:T	C	T	-6	0.119995	-0.719971	1.97e-09	.	observed
```

## Query top hits

The tiny Dense builder writes the top-hit index as part of the build. The default threshold is genome-wide significance, `p <= 5e-8`.

```bash
pixi run -e dev opengwasdb query-top-hits \
  /tmp/opengwasdb-tiny.opengwasdb \
  --limit 3 \
  --variant-info
```

Expected rows:

```text
analysis_id	analysis_label	rsid	chromosome	position	alid	effect_allele	other_allele	z	se	beta	p	eaf	association_status
height_eur	Height EUR pilot	rs222	1	200	1:200:C:T	C	T	-6	0.119995	-0.719971	1.97e-09	.	observed
ldl_eur	LDL EUR pilot	rs111	1	100	1:100:A:G	A	G	-6	0.199951	-1.19971	1.97e-09	.	observed
```

## Spell your own variant table as a Store does

`to-cpra` aligns a TSV of variants (chromosome, position, `a1` the effect allele, `a2`, and
optionally the table's REF) to GRCh38 and adds five columns: `cpra`, `ref`, `alt`,
`effect_is_alt` (whether `a1` is ALT: where it is `false`, a statistic signed for `a1` must be negated to match a Store's ALT-signed one) and `status`. The CPRA is the string a 0.4.0 Store is
keyed by (ADR 0108), formed by ogquery from the byte genome that `derive-byte-genome` writes.

```bash
pixi run -e dev opengwasdb to-cpra table.tsv \
  --byte-genome GRCh38.bytes \
  --chr-column CHROM --pos-column BP --a1-column EA --a2-column OA --ref-column REF \
  --output aligned.tsv --json summary.json
```

Name the columns with the `--*-column` options (the defaults are `chr`, `pos`, `a1`, `a2`; a
missing column is refused, naming the ones the table has). Without `--ref-column` an indel
cannot be aligned (`indel_unresolved`). `--assembly GRCh37` lifts the table first (with
`--chain-file`, or pyliftover's builtin chain) and gives a row the lift drops `lift_failed`.
A row that cannot be aligned has a `status` other than `ok` and empty cells: nothing is guessed
and nothing is complemented. The per-status counts go to stderr, and to `--json`. The table is
read, aligned and written `--chunk-rows` rows at a time (default 1,000,000), so memory follows the
chunk and the output is the same at any size. The default peaked at 7.7 GB RSS on a 21.3 million
row FinnGen table. Use fewer rows per chunk to reduce memory use. The command stages named
outputs and publishes each complete file exclusively after the table succeeds. When both paths
are requested, it publishes the JSON summary first. If TSV publication then fails, the command
leaves the summary in place and reports both destinations, along with any staging cleanup error.
Retry with unused paths for `--output` and `--json`. The JSON `output` field records the requested
TSV path, or `null` when the TSV is written to stdout. Stdout streams each chunk and can contain
earlier rows after a late parse error. Check the exit status before using the results in either
output mode.

The tool spells each row as a Store would spell that site. Whether a build keeps the row also
depends on the other rows the build sees: two source sites a lift puts on one GRCh38 site are
judged together (spec §4.0), which a table alone cannot show. In the table, an empty cell, `.`
or `NA` in the REF column declares nothing; the library takes `None` or an empty string only,
and a REF of `.` or `NA` there is `invalid_allele`.
The library's `assembly` argument describes the input table. Its target genome, including
an in-memory reader, must declare `assembly="GRCh38"`.

The statuses: `ok`; `ref_mismatch` (the declared REF is not the genome's);
`allele_not_reference` (neither allele is the genome's); `indel_unresolved` (an indel with no
declared REF); `off_sequence` (an `N`, or off the contig); `contig_not_primary` (not 1-22, X, Y
or MT); `invalid_allele` (empty, not A/C/G/T, two alike, or a REF that is neither allele);
`position_missing` (a GRCh38 row with no position: NaN, masked or None, from the library;
a GRCh37 table's positions must be integers, and `opengwasdb to-cpra` refuses an empty or
non-integer position by line); `lift_failed` (GRCh37 only).

## Indexed Variant Subsets (fast repeated extraction)

An **Indexed Variant Subset** is an optional, rebuildable Dense query index over
a caller-supplied list of canonical ALIDs (ADR 0061). It covers every Analysis in
the Dense store and holds the full available statistics (Z, SE and EAF, with
the release's Association Status for a Reference-Completed store), laid out
Analysis-major. It is derived data: adding or deleting it changes no association
and no Analytical Metadata. On a **Hybrid** release, name the release root: the
index is built over the self-contained Dense Component's on-panel variants and
stored at `<root>/dense/data.zarr/indexed_subsets/<name>`. Ragged releases have
none.

Build one from a list of canonical ALIDs (one per nonblank line) and the list's
Reference Assembly. The assembly must match the release's, because cross-Store
Variant Identity is assembly plus ALID:

```bash
pixi run -e dev opengwasdb build-indexed-subset \
  /tmp/opengwasdb-tiny.opengwasdb hm3 \
  --variant-list /tmp/hm3.alid.txt \
  --reference-assembly GRCh38
```

The build copies the planes and re-keys the side tables on every CPU it may use, as
many workers as a quarter of the host's available memory holds; `--n-workers N` sets
the count, and the index it writes is the same at any count. `build-dense-rho` does the
same.

Then read one Analysis through it — the result is identical to filtering the
ordinary `query-analysis` result to that subset:

```bash
pixi run -e dev opengwasdb query-analysis \
  /tmp/opengwasdb-tiny.opengwasdb height_eur --indexed-subset hm3
```

A requested canonical ALID that belongs **only to a Hybrid release's
shared/overflow axis** fails the build and is named: the index covers the Dense
Component's on-panel variants, and silently counting an off-panel ALID as absent
would return a plausible, incomplete answer. `--overflow-only skip` leaves those
ALIDs out instead and records how many, beside the absent count (the first 20
skipped ALIDs are sampled in the summary and the subset's own metadata). An ALID
absent from the shared union table as well is still counted and recorded as
absent. On a Dense release the option is accepted and has no effect.

`--overwrite` atomically replaces an existing subset of the same name.
`--band-cells` bounds the Analysis tile a build materialises: the variant band
is the index's own inner chunk (v2) or shard (v3), so every compressed output
file is encoded exactly once, and the largest source block held is
`max(band-cells, one output chunk/shard)`, independent of the subset's variant
count. The complete write is staged and published by rename; the staged
publication gate checks every structural invariant exhaustively and compares the
decoded Z/SE/EAF and Association Status of a bounded deterministic sample of
cells. Standalone `opengwasdb validate` remains **exhaustive** and decodes every
indexed cell, so it is the audit for a corruption outside the build sample.
`opengwasdb
regenerate-overview STORE` lists every published subset — name,
requested/resolved/absent counts, input checksum, Reference Assembly and build
provenance read from the group's own metadata, with the physical size computed
from the group's files at render time. An unreadable group, one whose
recorded name disagrees with its directory, or one that fails the structural
read seam (missing/extra arrays, wrong shapes or counts) is surfaced as an
invalid entry rather than silently omitted, and is not also listed or counted
as a valid subset.

Failure behaviour is deliberate and loud:

- a malformed, repeated or non-canonical ALID fails the build, naming the line;
- a Reference Assembly mismatch, a subset name outside
  `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`, or a list matching no Store variant is
  refused before anything is written;
- ALIDs absent from the Store Variant Table are **counted and recorded, never
  treated as present**;
- `--indexed-subset` on an unknown, incomplete, stale or corrupt subset stops
  with an error naming the Store and subset. On a Hybrid root it reads the
  nested Dense Component's index, remaps its Variant Indices into the shared
  space, and never reads or appends the Ragged Overflow; it never falls back to
  the ordinary query path, because a silent fallback would return the slow
  answer while appearing to be indexed;
- `--indexed-subset` on a Ragged release still stops with an error naming the
  Store and subset: Indexed Variant Subsets are Dense-only;
- a query without `--indexed-subset` is unchanged and consults no subset state.

## Where to go next

- Store contract: [`docs/spec/store-format.md`](spec/store-format.md)
- Domain glossary: [`CONTEXT.md`](../CONTEXT.md)
- Design decisions: [`docs/adr/`](adr/)
- Benchmark commands: [`benchmarks/README.md`](../benchmarks/README.md)

The broader query walkthrough and production Store Release catalogue live in the sibling `opengwasdb-stores` repository. If a change alters CLI output, manifest fields, or `analyses.tsv` columns, update that documentation too.

## Troubleshooting

### `pixi` is not found

Some machines install Pixi under `~/.pixi/bin` without adding it to `PATH`:

```bash
export PATH="$HOME/.pixi/bin:$PATH"
```

### A command works with `pixi run -e dev` but not with `python` or `opengwasdb`

Use the Pixi-managed commands unless you have installed the package and native tools yourself. `bcftools` is supplied by the Pixi environment, not by `pip install -e .`.

### A variant query returns no rows

No rows can mean several different things:

- the variant identifier is not present in this Store Release;
- the Analysis did not retain that association, especially in a Store Release whose `association_coverage` is narrower than `gwas` (`cis`, `cis_and_signals` or `signals_only` — `ogdb info` prints it);
- the Store Release is Reference-Completed and the requested observed-only mode excludes imputed associations;
- the identifier is an ALID in a different allele order or Reference Assembly.

Use `--variant-info` while debugging so the returned chromosome, position, alleles, rsid, and ALID are visible.

### Effect Allele Frequency is `.`

`.` means absent. It is different from `0`, `0.5`, or a panel frequency. Observed associations whose source reported no EAF remain absent; Reference EAF is only reported for imputed associations when the completed release carries it.

### Reference completion imputes zero Analyses, or every Analysis

Completion is ancestry-matched when `assigned_ancestry` is populated. A mismatch between the `--ancestry` value and the Analysis metadata can exclude every Analysis; a Store Release with no assigned ancestry cannot prove the chosen LD Reference Panel matches its Analyses. Current code surfaces these cases, but the safe response is to inspect `analyses.tsv` and the completion summary before using the completed release.

### Benchmark numbers changed

Benchmark artifacts are measurements. Re-run the relevant `benchmarks/*.py` script and render the corresponding Quarto document with the `report` environment; do not hand-edit benchmark numbers.
