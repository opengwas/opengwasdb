# A release built without per-variant N is repaired by a validated whole-release swap

## Status

Accepted. Epic [#579](https://github.com/opengwas/opengwasdb/issues/579), ticket
[#588](https://github.com/opengwas/opengwasdb/issues/588). Decisions 1 to 9 are the
brief's of 12 December 2026; their implementation is `opengwasdb.store.sample_size_repair`
and `opengwasdb repair-sample-sizes`. The Hybrid sink (decision 6) writes through
[#586](https://github.com/opengwas/opengwasdb/issues/586)'s functions.

## Context

ADR 0117 gives a 0.4.0 Dense release, and with #586 a Hybrid one, each source's row N
where it varies. Releases built before it hold every association but none of their N.
OGS-00011 (Pan-UKB EUR, Hybrid, 3,317 Analyses, 124 GiB) took 39 h to build; a rebuild
re-reads all 3,317 sources to add N to the few hundred whose N vary. The repair reads
each source at most once, writes only the N, and proves it wrote it where the build
stored each association.

No in-place exception of spec §21.4 covers it: it changes Analytical Metadata
(`sample_size_scope`) and adds data. So it derives a new release, with a fresh
`release_id`, and puts it where its source was.

## Decision

1. **A staged copy, swapped in whole.** The release is copied beside itself
   (`.{name}.repair-sample-sizes.staged`, a reflink where the filesystem shares blocks,
   `rewrite.copy_release`), written, stamped, held to what the repair writes (decision
   8), and swapped in by
   two renames under the parent's lock (`store.swap.ReleaseSwap`): the release to
   `.{name}.repair-sample-sizes.old`, the copy to the release, the backup removed. Every
   run first settles what a dead one left (`recover_interrupted_release_swap`): the
   release and a staged copy, the copy goes; the release and the backup, the swap landed
   and the backup goes; the backup alone or with the copy, the original is put back and
   the repair runs afresh. Any other combination is refused untouched. `--into PATH`
   publishes the copy at a new path and swaps nothing; only it takes `--analyses`.
   `--prove-only` stops before the copy: it reads, matches, proves and judges, and writes
   nothing but its spill.
2. **Refused before anything is written**: a Reference-Completed release (its imputed
   SEs were made without N; repair the Observed-Only release, then complete it again), a
   release already carrying N (a declared grid or plane, `provenance.sample_size`, or a
   `variant_level` Analysis), one before 0.4.0, and one with a sibling named for it
   (`.{name}.*`) the repair does not own. A release lock under a parent's
   `.release-locks/` refuses while its pid lives; a dead pid's is logged and ignored.
3. **The build's inputs, held to the release's record.** The manifest must name exactly
   the release's Analyses. The Byte Genome must have the digest and sha256
   `provenance.reference_sequence` records, the dbSNP table the identity
   `provenance.dbsnp` records, and the Variant Reference the sha256
   `provenance.build_inputs` records. Any difference is refused.
4. **One read per source.** An Analysis whose manifest opts its N column out, or whose
   reader reads none, is not read. Every other source is read once, its batches spilled
   to disk as read. If its
   N is the same on every row it yields, every stored cell has that N, so it is
   `analysis_level` and the repair stops there. The rest are matched and judged from
   that one read, Analyses in parallel (`--n-workers`).
5. **Each cell's row, by key and z** (amended 12 December 2026, plan 588-join; this
   replaced routing each source again, which cost about 45 µs a row). Every row of the
   one read is keyed as a build keys it (`variants.cpra.settle_sites`: SNVs in bulk, each
   other site once, against the release's Byte Genome, a row's `ref` declared where its
   reader or the row says so), and looked up among the release's CPRAs. Only rows the
   Analysis's Admission keeps are candidates, judged per batch as Pass 2 judges them
   (`Gate.admit`): on OGS-00011, ten cells of GCST90503108 had a row of the same key and
   agreeing z ahead of theirs that the MAF floor drops. A row that meets
   a stored cell is that cell's row only if its z, signed for the CPRA's ALT, and its SE,
   over the phenotype SD, agree with the cell (`validation.fidelity.compare_cells`). Of
   the rows that agree, the first in source order is the cell's (ADR 0072). A row that
   meets a cell and disagrees is another spelling, or a row the build dropped, and is
   counted (`rows_unmatched`), not refused. Every stored cell must get a row: a cell
   that none agrees with refuses its Analysis, naming the cell's CPRA and stored z and
   SE. No N is guessed. A source not on GRCh38 is refused, since its rows are not at
   their stored positions. The release's Admission counts are no longer replayed: the
   per-cell proof is stronger.
6. **Judged and written as the builder judges and writes.** Scope, rounding, the
   N-below-1 refusal and the `provenance.sample_size` entry are
   `model.sample_size`'s. A layout reads its cells and writes its N through one seam,
   `SampleSizeSink`. Both sinks spill each flagged Analysis's Dense codes, one `uint32`
   column per Analysis, beside the staged copy, and hand them memory-mapped to #586's
   `write_dense_grid`, which writes the `n` grid a shard's rows at a time, so memory
   never holds the grid. The Hybrid sink reads the Dense Component through
   `dense_to_shared.npy` and the Overflow's CSR rows, and writes through #586's functions
   alone: the judge over both components, `write_dense_grid`,
   `write_sample_size_plane` followed by `build_variant_index`, and `component_encodings`.
   A source is read once; its batches are spilled as read and replayed to both routing
   passes, so a worker holds one batch of it, not the file.
7. **Recorded as a new release.** A fresh `release_id` and `created_at` on every
   manifest. `provenance.sample_size` as the builder writes it, and
   `provenance.sample_size_repair`: the command, engine version and inputs, the flagged
   Analyses, and per Analysis examined its outcome and rows read, routed, matched and
   unmatched, and cells unreached. A `provenance.lineage` entry (spec §2b) adds and drops
   nothing.

8. **Only N proven changed, not the whole copy validated** (owner, 12 December 2026).
   Full validation of OGS-00011's repaired copy took 1 h 44 m, re-checking data the
   repair never touched. Before the sink writes, every file of the staged copy is
   recorded (path, size, modification time). After writing and stamping, a file
   added, changed or removed that the repair does not write refuses the run, naming each.
   The repair writes each manifest, `analyses.tsv` and `overview.html`, and its sink's
   arrays: the `n` grid, and on a Hybrid the Overflow's `n` plane and its by-variant copy.

## Considered options

- **Rebuild.** 39 h for OGS-00011, and every build-time change since it was built
  changes its cells too.
- **Route the whole union again.** Reproduces the build's table exactly. It reads all
  3,317 sources in a Pass 1 and the flagged ones again in Pass 2, about 22 h.
- **Write in place, keeping `release_id`.** Rejected: an Analysis's scope is Analytical
  Metadata, and §21.4 derives a new release for any change to it.
- **A hardlinked copy.** Rejected: an array write would go through to the source. A
  reflink shares blocks only until the copy writes them.

## Consequences

- A repaired release equals the N-aware build of the same sources in its `n` arrays,
  `analyses.tsv` and manifest `encoding` and `provenance.sample_size`, as the test of
  record (`tests/test_sample_size_repair.py`) asserts. It differs in `release_id`,
  `created_at`, `provenance.lineage` and `provenance.sample_size_repair`.
- On a filesystem without reflinks the copy is a full copy: 124 GiB for OGS-00011. The
  run prints the free space the copy consumed.
- A cell's row is found without Variant Routing, so a keying the build would have
  routed otherwise, such as a site only another source declared, leaves a cell with no
  agreeing row. The run then stops, naming it; it does not guess.
- `build-hybrid`'s `_routed_column` calls `layouts.dense.routed_read.route_analysis`, so a
  Hybrid build and a repair read, route and admit one Analysis through one function.
- A Hybrid repair rebuilds the Overflow's by-variant copy whole (OGS-00011: 2.7 billion
  rows).
