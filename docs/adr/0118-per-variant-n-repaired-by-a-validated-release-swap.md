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
   `rewrite.copy_release`), written, stamped, validated with no errors, and swapped in by
   two renames under the parent's lock (`store.swap.ReleaseSwap`): the release to
   `.{name}.repair-sample-sizes.old`, the copy to the release, the backup removed. Every
   run first settles what a dead one left (`recover_interrupted_release_swap`): the
   release and a staged copy, the copy goes; the release and the backup, the swap landed
   and the backup goes; the backup alone or with the copy, the original is put back and
   the repair runs afresh. Any other combination is refused untouched. `--into PATH`
   publishes the copy at a new path and swaps nothing; only it takes `--analyses`.
   `--prove-only` stops before the copy: it reads, routes, proves and judges, and writes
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
   reader reads none, is not read. Every other source is read once into memory. If its
   N is the same on every row it yields, every stored cell has that N, so it is
   `analysis_level` and the repair stops there. The rest are routed, admitted, matched
   and judged from that one read, Analyses in parallel (`--n-workers`).
5. **Routed as the build routed, and proven.** One source's sites are routed under the
   release's own authority and settlement (`route_variants`), and its rows admitted
   through the step the Dense builder uses (`layouts.dense.routed_read`). The build
   routed the union of all sources, which needs a Pass 1 over all of them, so the repair
   routes one source at a time and proves the result instead. The proof has three
   parts. The Analysis's Admission drops, by reason, must equal what the release
   recorded (`admission-counts.json`, or a Dense build's Admission Record), under the
   same rule set. Every matched row's z and SE must agree with its stored cell
   (`validation.fidelity.compare_cells`: codec quantisation, SE over the phenotype SD,
   ADR 0084), and one disagreement stops the run, naming the Analysis, the variant and
   both values. Rows that meet no stored cell, plus stored cells that no row reaches,
   must not exceed 0.1% of the Analysis's rows.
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
- Routing one source at a time can differ from the union only through another source:
  a site that only another source declared, or an unplaced row that only another
  source's sighting placed. The Admission and cell proofs catch either difference, and
  the run stops. It does not guess.
- `build-hybrid`'s `_routed_column` calls `layouts.dense.routed_read.route_analysis`, so a
  Hybrid build and a repair read, route and admit one Analysis through one function.
- A Hybrid repair rebuilds the Overflow's by-variant copy whole (OGS-00011: 2.7 billion
  rows).
