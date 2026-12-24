# Completion writes its planes a unit at a time, across workers

Issue [#321](https://github.com/opengwas/opengwasdb/issues/321), under epic
#307. This ADR supersedes the part of ADR 0023 that kept Reference
Completion's write in one process: ADR 0023's LD-block pool, its checkpoints
and its resume are unchanged.

## Context

ADR 0023 parallelised the LD blocks and left everything after them to the
parent: it applied every block's fills and made the one write, because block
boundaries do not align with zarr's chunks and two workers could have written
one chunk file. Since then issue 044 made that write stream row bands from
per-band fill shards, #247 made every completion band whole Dense shards, and
#424 gave Ragged completion the same fill shards and one CSR writer.

The write stayed serial, and on the largest Stores it is hours. #309's profile
of OGS-00009 (`docs/benchmark-output/reference_completion_bands_ogs00009.json`)
put the Dense band write at 5.9 h of the 14.1 h completion:

- 63% of it read source planes. Three passes each read the grid: the
  statistic pass read z and SE, the EAF pass read the source's frequencies
  again cell by cell (`DenseEafPlane.points`, 26.8%), and the SE rewrite read
  the `float32` scratch plane twice more, once to count its exceptions (11.8%)
  and once to code it (7.9%).
- 25% computed, and 11% wrote.

OGS-00012's write ran for over 1.5 h at about 26% CPU. The owner wants a Store
of OGS-00009's size completed in an evening, about 9 h.

## Decision

**The write after the LD blocks runs a unit at a time on a pool of forked
workers: a Dense row band, a Ragged Analysis. Each unit is read once and
completed whole; the parent takes the units' results in unit order.**

- **A Dense band is one pass** (`_complete_band`). One read of the band's
  source rows yields z, SE and the EAF the reader decoded the SE against. The
  band's fills land, its missingness is counted, and `AssociationCodec` (ADR
  0077) codes z, then EAF, then SE against the EAF a reader decodes. Each
  plane's rows are written once, in the destination's dtype. There is no
  `float32` SE scratch plane and no rewrite. The band's reads, counts and
  encodes step through it 2^24 cells at a time, so their `float64`
  intermediates stay bounded at any width.
- **A Dense worker writes its own band.** A band is whole Dense shards
  (`completion_band_rows`, #247), so no two workers write one shard file: the
  alignment ADR 0023 lacked. The worker returns its counts and its side-table
  entries. The parent adds the counts, lays the z overflow, EAF exception and
  SE exception entries end to end in band order, and writes each table once.
  The entries are not sorted into place, so a band taken out of order makes a
  table its own rule refuses. The parent also logs, by variant, the fills
  each band dropped (D8).
- **A Ragged worker completes one Analysis** (`_complete_analysis`): it reads
  the Analysis's source rows and lands its fills. The parent reads each batch's
  fill shard once, hands each Analysis its fills, and adds the completed rows
  to the one `RaggedCSRWriter` in Analysis order, so the sequence and its
  offsets are the ones one process writes.
- **The Ragged sequence is then written a region at a time on the same pool**
  (`RaggedCSRWriter.flush_regions`). A region is whole sequence shards (#249),
  so its worker writes every plane of it; it codes its cells once, through
  `AssociationCodec`, SE against the EAF a reader decodes rather than against
  the frequency plane read back from disk. The parent lays the regions' side-
  table entries end to end in region order (`codec.table_end_to_end`), and adds
  their SE exception counts. A writer
  that fits its own SE model, a Ragged build's, needs its whole frequency plane
  before it can code SE, so builds still write through `flush`.
- **The fill-shard pass resolves its checkpoints on the same pool.** The
  parent stays the only writer of the shard files and of `completion_quality`,
  in checkpoint-name order.
- **A Dense band is split by column shard where whole bands would idle workers**
  (#599 round 4, `_column_parts`). OGS-00011's one-shard band of 3,317 Analyses costs
  14.3 GB a worker with the 3 GiB it keeps, so round 3's resumed run, against a
  157,591 MiB budget beside a 36,897 MiB parent, wrote with 10 of 24 workers. A band is then cut into
  parts, each whole column shards of every plane the band writes, and each part is a
  unit of the pool, sized with its own busiest crossovers: the widest part that lets
  the budget run as many workers as there are units and were asked for. A part reads
  the cross of its band's rows and its Analyses, and its Analyses' fills alone: since
  #599 round 5 the merge routes each fill by band and by `z`'s column shard, keeping
  each file's records in checkpoint order, so each fill file is read once. It writes
  its own shards, so no two
  workers write one shard file. The `n` grid is narrower than the planes (OGS-00011's
  955 columns are one shard), so a part saves its columns of it; the parent takes a
  band's parts in order, adds their counts, lays their side-table entries in flat
  order, writes the band's `n` rows once, and only then records the band (#594).
  The release is the one a whole band writes: OGS-00011's Dense Component in 976
  parts of 1,024 Analyses matched the 244 whole bands' in all 5,266 array files,
  byte for byte. Its band write took 34 min 11 s on 23 workers, against 47 min 20 s on
  10. Parts cost 41% more worker time in all (user time, 9.5% kernel), so the gain
  is less than the workers'. Both runs imputed one Analysis of the 3,317 (the rest
  named not imputed, to bound the run): 7.0 M imputed cells, where a full completion
  writes about 6.7 B fills. The figures time the read, encode and write of every cell
  and the crossovers, but not a full run's fill reads and fill applications.
- **The Overflow decode reduces with `ufunc.at`.** Each decode band's lowest MAF and
  largest N per Analysis are `np.minimum.at` and `np.maximum.at`. A sort and
  `reduceat` was measured instead and is not used: 17 s against 9 s over OGS-00011's
  881 M cells (numpy 2.4.6), the same values.
- **The pool is `--n-workers`, capped by memory** (`encoding.memory.pool_workers`,
  one helper for every pool). The workers and the parent together stay within
  a quarter of `MemAvailable` at the phase's start, as for the Dense build's
  EAF encode (#320). The parent counts at its resident set when the pool
  starts (since #599 round 3, its anonymous and shared-memory pages, `RssAnon` +
  `RssShmem`: the clean pages of the files it maps are reclaimable, and
  `MemAvailable` already counts them as available; OGS-00011's band-write parent
  mapped 15.5 GB of dbSNP table, which had cost the pool two workers), and a Ragged assembly's parent also counts the 17 bytes a row its
  writer will hold by the end. Each unit's working set was measured with
  `--write-workers` above 1 (the profiler) or by the pilot harness, each worker's
  private memory sampled. Every budget includes the fork's floor, 512 MiB, which
  `pool_workers` adds to every pool's unit (`FORK_FLOOR_BYTES`):

  | unit | budget | measured |
  |---|---|---|
  | Dense band | 256 MiB + 28 B a cell + 96 B a crossover, and since #599 round 3 the 3 GiB a band's worker keeps of what it frees (`KEPT_FREE_BYTES`: glibc's trim threshold and top pad, set so the band's arrays are not faulted in again; 92% of the band write's worker time had been in the kernel) (#599; was 4 GiB + 24 B a cell, 16.4 GB for a 200,000-row band of OGS-00009's 2,514 Analyses): 24.4 GB with the fork's floor and the 3 GiB kept (21.2 GB without the 3 GiB) for OGS-00011's busiest 200,000-row band of 3,317 Analyses and 18.9 M crossovers; at the one-shard, 100,000-row band OGS-00011 now gets, 14.3 GB for its busiest band (10.7 M crossovers), and 8.7 GB for one 1,024-Analysis part of it (below) | 10.2 GB on OGS-00009; 16.7 GB peak RSS over the fork on OGS-00011's busiest band, 23.1 B a cell over its 122 bands (#599) |
  | checkpoint | historical: 512 MiB + 4 x the largest checkpoint file, 7.10 GB for OGS-00009's 8-band slice, whose largest was 1.64 GB. Since #599 the code budgets 7 x (`_RESOLVE_BYTES_PER_CHECKPOINT_BYTE`): a checkpoint keys each fill by its block row, 17 bytes a fill, and resolving one holds about 101 bytes a fill | 4.57 GB (`bands_ogs00009_head-b8-w4-record.json`, under the old 77-byte fills) |
  | Ragged Analysis | 512 MiB + 16 B a merged-axis variant + 32 B a row of the largest Analysis | 264 MB on the OGS-00006 subset (budget 935 MB) |
  | Ragged region | 512 MiB + 120 B a cell | 5.15 GB for a 50 M-cell region (budget 6.5 GB) |

  The parent's resident set is counted although `MemAvailable` already
  leaves it out. That double count costs a worker on OGS-00009 (13 band
  workers where 14 would fit in a 235 GB budget), and it is a margin kept on
  purpose. The parent also counts the results it holds for its workers, two
  a worker at most (`RESULTS_HELD_PER_WORKER`, the ordered pool's one window),
  and no pool forks more workers than it has units. Each
  pool logs the count it ran with, the unit's figure, the results', the
  parent's, and the budget.
- **Resume is unchanged: it redoes the write.** Only LD blocks are
  checkpointed. A failure in the write discards the staged release (ADR 0043),
  and a resume runs the merge and the whole write again from the block
  checkpoints.

**"Identical" means decoded values and metadata, not stored bytes.** Where #599's
changelog says a parallel step writes the one-process result "file for file" or
"byte for byte", it means each chunk's decompressed bytes. #599's two-Analysis
A/B (OGS-00033's sample, AFR panel, 12 workers), re-run in round 4 at 4299cbd3
(the column parts and the last side-table change) against daee9005: 1,236 of
1,251 files byte-identical, the manifests and overview differing in
`release_id` and `created_at`, and 12 shard files (Ragged planes, the by-variant
index, SE exception tables) differing in their stored bytes, with 0 of their
decoded cells different. The
release comparison tool (`benchmarks/compare_store_releases.py`) compares every
array's metadata, its on-disk size included, and its decoded values. It also
compares `analyses.tsv` and `variants.tsv.gz`. The tests add the
`completion_quality` rows in order, and the manifest but for `created_at`. The
stored bytes are not compared. The parent compresses a chunk with Blosc
threads, which write its blocks in the order they finish, while a forked worker
compresses single-threaded (ADR 0056). Two runs of the serial code already
differ there.

## Considered options

- **Keep the three passes and run each on the pool** (the SE rewrite already
  takes `n_workers`). Rejected: every pass would still read the grid, so the
  EAF pass and the SE count and read (46.5% of the write between them) would
  stay. The `float32` scratch plane, 4 bytes a cell beside the release, would
  stay too.
- **Workers return codes and the parent writes**, as the SE rewrite and the
  Dense build's EAF encode do. Rejected: the parent's compression and write
  would be serial again (11% of the write on one process). Every band's codes
  would also cross the pool's pipe, 5 bytes a cell: about 140 GB on OGS-00009.
- **Continue the write on resume.** Rejected. The staged release would have to
  survive a failure, which ADR 0043's staging does not allow, and every
  band's counts and side-table entries would need a checkpoint: a new
  checkpoint format. The LD blocks are the hours of a run, and a resume
  already keeps them.
- **Units of one shard on both axes**, a row band by 1,024 Analyses, so a
  worker's memory would not grow with the Store's width. Rejected at first: fill
  shards are cut by row band, so each unit would read its band's whole shard,
  and the memory cap turned width into fewer workers. Adopted in #599 round 4
  where that cap idles workers (the column parts above). The fill shards are now cut
  by band and column shard too, and parts are as wide as the budget allows.

## Consequences

- The write can run on fewer workers than `--n-workers`. The log line names
  how many, the unit's estimate, and the budget.
- The pooled write was measured on OGS-00009 at 4 write workers: 8 bands in
  480 s, 3,358 s scaled by the pool's waves to the full run, against #309's
  21,179 s. How it scales beyond 4 workers, to the 13 a full run gets, is
  measured by #322's full-size rebuild.
- Peak scratch disk falls by the `float32` SE plane and its `int8` copy. At
  every array write the staged planes hold no more than the release they
  become. The tiers #200 targets, the
  block checkpoints and the fill shards, this decision does not change: on
  OGS-00003 the checkpoints are 77.3 bytes per imputed cell at base and 77.5
  at head (#361's checkpoints carry long ALIDs whole), and the fill shards
  16.0 at both, so 93.3 and 93.5 together. #200 measured 92 on OGS-00010 and
  sets a target of 16 or fewer; reaching it is #200's work (one ALID per
  block, no second copy of the fills), not this decision's.
- A Dense band worker holds its band whole: 18 bytes a cell of values and
  codes, and its reads' and encodes' steps beside them, measured at 10.2 GB
  private for a 200,000-row band of OGS-00009's 2,514 Analyses.
- `benchmarks/profile_reference_completion.py` attributes the one pass to
  reading, computing and writing. With `--write-workers` above 1 it times the
  pool's band write as one stage, records each worker's private memory, and
  refuses a slice with fewer bands than workers, whose time would not scale
  by bands.
- A Ragged Analysis's own warnings (an observed duplicate, a fill D5 drops)
  are logged by the worker that completes it, through the handlers it
  inherited. A Dense band's dropped fills are logged by the parent.
