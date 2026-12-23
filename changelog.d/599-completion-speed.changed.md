- **Reference Completion's LD-block fits run without scikit-learn's per-alpha checks
  (#599).** Profiled on a real OGS-00011 block (chr22, 11,401 rows, 3,317 Analyses),
  `ElasticNetCV` validated its Gram matrix again at each of its 100 alphas on every
  fold: 1.7 million `check_array` calls in one block. The completion now runs the same
  fit with scikit-learn's own path functions (`completion.elastic_net`), checks skipped,
  and Analyses observed at the same rows of a block share their folds and Gram
  matrices. Every fill is bit-for-bit the same (all 331 sampled fits of the block, and
  the tests' designs with and without weights and Gram matrices). CPU per fit fell from
  155 ms to 104 ms; the coordinate descent itself is 59-61 ms of either.
- **A completion's block checkpoints key each fill by its block row (#599).** A fill
  held its 64-byte ALID: 77 bytes a fill, about 605 GB of checkpoints written and read
  back for OGS-00011, and a binary search of the axis's ALIDs per fill to merge them. A
  fill is now 17 bytes, naming its row of the block's keys, which the checkpoint holds
  once and the merge resolves once a block. The CPRA block checkpoint format moves to
  10 and the 0.3 one to 5; an older checkpoint is refused, naming its format, and the
  completion starts again.
- **A completion reads each Analysis's observed MAF floor and largest N once, and a
  resume reads them from its checkpoint (#599).** The floors a source built before #568
  needs and the Dense grid's largest N were two serial passes, made again by every
  resume (and the Overflow decoded again by a resume of a finished Hybrid). They are now
  one banded pass across the completion's workers (`grid_observations`), whose bands'
  lowest and largest are exactly the serial read's, before any block runs. The
  checkpoint binds both (`analysis_observed_maf_floors`, the new
  `analysis_largest_sample_sizes`), and a resume reads them there, never deriving
  either again, and refuses by name a checkpoint without them or with them edited.
- **The Overflow's decode records the variants it uses a byte each (#599),** not as a
  Python set of every variant. Its per-cell reductions stay `np.maximum.at` and
  `np.minimum.at`: with numpy 2, a `reduceat` per Analysis's run measured slower (17 s
  against 9 s over 881 million cells, the same values).
- **A Hybrid completion remaps the Overflow's associations by table (#599).** The check
  that every crossover landed on its published row (1.85 billion for OGS-00011) and the
  rebuild's move of every association onto the completed axis (881 million) looked each
  one up in two Python dicts: 1,201 ns an association, about 55 minutes between them. Each
  is now one array lookup, built once over the Overflow's variants: 23 ns, the same
  indices, and still refusing a variant the source's axis does not name.
- **A Hybrid completion rebuilds its Overflow from files, a region at a time across its
  workers (#599).** The rebuild held every association in the writer (about 21 GB for
  OGS-00011's 881 million) and wrote them in one process. Each Analysis's columns now go
  to files as they are remapped, mapped back for a write of whole shards per worker
  (`flush_regions`, which now writes `se_exact` too). Under a `float16` SE plan, the
  plan every published Hybrid uses, every decoded value is unchanged, and so is every
  inner chunk: a real two-Analysis completion's 12 shards differ only in the order of
  the blocks inside a Blosc frame, which multithreaded Blosc writes as they finish.
  Under an `int8_residual` plan the old write left an occasional carried SE a `float32`
  step off its source value, against #301's rule that a carried cell decodes exactly;
  the region write decodes each exactly, a correction.
- **The band write sizes its pool on measured bands (#599).** `_band_bytes` was an
  unmeasured 4 GiB + 24 B a cell + 256 B a crossover, 23.3 GiB for OGS-00011's busiest
  band, which took 15.6 GiB (peak RSS over its worker's fork, 122 real bands). It is now
  256 MiB + 28 B a cell + 96 B a crossover (23.1 B and 56 B measured, 14 MiB fixed), so
  the pool runs more workers on the same host.
- **scikit-learn is bounded to 1.9, and a fit that raises fails its block (#599 review).**
  The fit calls scikit-learn's private path functions, which the bit-for-bit test holds
  to `ElasticNetCV` on 1.9.0 and 1.9.1 only; 1.5.2 to 1.8.0 fail it, and 1.5.2's
  `_alpha_grid` refuses the fit's `positive`. That error was counted as a fit that found
  nothing, so every fill was lost silently. `pyproject.toml` and the pixi table now
  require `>=1.9,<1.10`, and an exception inside a fit propagates; under two tags and
  tags that all hold one z remain no fill, as they always were.
- **A Hybrid completion's resume reduces no N it discards (#599 review).** Its Overflow
  decode, for the columns alone, still took every window's largest N and threw it away;
  it now only refuses an N that is no sample size, as a fresh decode does.
- **A Ragged completion reads its largest N in bands across its workers (#599 review).**
  The fallback read of each Analysis's largest stored N over a Ragged release's `n` plane
  ran serially, a million cells at a time; it is now a banded pass, the parent taking
  the larger of each band's.
- **A completion command runs on every usable CPU unless given `--n-workers`, and its LD
  blocks run while they fit memory (#599).** `complete-dense`, `complete-ragged`,
  `complete-hybrid` and their resumes defaulted to one worker. They now ask for
  `usable_cpus()`, and each pool is capped by memory. The LD block pool was uncapped. It
  now charges each block 256 MiB + 100 B a cell (rows × Analyses read; 71 B measured,
  84.5 B at most, over 96 real OGS-00011 blocks) and runs the largest first. A block
  starts only while every running block, and each worker's fork floor, fits a quarter
  of available memory beside the parent. Checkpoints are unchanged.
- **A Hybrid completion decodes its Overflow across its workers (#599 review).** The one
  decode of the Overflow ran serially: on OGS-00011 it decoded the source Overflow's
  2.735 billion cells in one process, and with the crossovers it took 39 minutes. It now runs bands of whole
  reader windows across the completion's workers. Each band writes its rows of the
  column files in place and hands back its floors, largest N and used variants. The
  windows are the reader's own, so every value is the one-process decode's. Each chunk
  of `z`, `se`, `eaf` and `n` is read once, and `variant_index` twice: once for the rows
  and once for the EAF baseline's gather. That second read, and the baseline gathered
  again each window, are inside the Store Reader's plane and need an ogquery option.
- **A completion's band is as many whole shards as its measured cost fits (#599).** A
  band was 250,000 rows whatever the width: 200,000 rows by 3,317 Analyses, about 15 GiB
  a worker, so OGS-00011's band write ran 6 to 9 workers. A band is now whole shards, as
  many as keep `_band_bytes` within 4 GiB, one at least: one 100,000-row shard for
  OGS-00011, half the memory, so twice the workers on the same budget. The rule reads only
  the grid, so a resume cuts the same bands. Bands one shard and three shards high write
  the same release, cell for cell.
- **The Ragged Top-Hit scan runs across a completion's workers (#599 review).** Its
  slices were scanned in one process: 6 min 39 s over OGS-00011's 881-million-cell
  Overflow. Bands of 32 slices now run across the workers, each opening its own reader,
  and the parent takes their candidates in band order. The index is the serial scan's,
  array for array. A build, a splice and both completions pass their workers.
- **A Hybrid completion remaps its Overflow across its workers (#599 review).** The remap
  onto the shared axis, the judgement of each association and the spill to files ran one
  Analysis after another in one process. Runs of whole Analyses, about 20 million
  associations each, now run across the workers, each spilling to files of its own. The
  rebuild's writer takes the runs on in Analysis order and maps every part's files for
  the region write. The release is the one-process rebuild's, file for file in
  decompressed bytes (a chunk's stored bytes can differ: compression order, ADR 0080).
- **The by-variant index is built across a completion's workers (#599 review).** Its
  count, partition and band assembly ran in one process: 9 min 35 s for OGS-00011's
  Overflow. Runs of whole Analyses, about 50 million associations each, are now counted,
  partitioned into band spill files of their own and re-keyed across the workers. The
  parent turns the runs' counts into each run's first destination per variant. Each band
  is assembled from its runs' spills and written as whole shards on a worker. The
  exception tables are read once, by the parent. The index is the one-process build's,
  in decompressed bytes.
- **The band write's workers keep the memory they free (#599 round 3).** Each band's
  forked worker tells glibc not to hand freed arrays back to the kernel: no `mmap`
  allocations, and the heap trimmed only past 2 GiB free. OGS-00011's band write had
  spent 92% of its workers' time in the kernel (150 s user against 1,829 s system, at
  30,000 page faults a second), faulting back in what it had just freed. The band's
  estimate counts the up to 3 GiB a worker keeps. Other pools keep glibc's defaults: kept
  memory let 24 LD-block workers run 18% faster, but each held 2.2 GiB more, which costs a
  memory-capped pool 28% of its workers.
- **A pool's parent counts the memory it holds, not the files it maps (#599 round 3).**
  `resident_bytes` is now the parent's anonymous and shared-memory pages, not its whole
  `VmRSS`. At OGS-00011's band write, 15.5 GB of the parent's 37.8 GB was the dbSNP table
  it maps. Those are clean file pages that `MemAvailable` already counts as available,
  so counting them again as held cost the pool two workers.
- **A narrow release keeps its bands (#599 round 3).** A completion band takes whole
  shards up to 250,000 rows as well as up to its byte target. Without the cap, a
  2-Analysis Hybrid's 20.6 million rows fit one band, and its band write ran on one
  worker.
- **A band write's side tables are written as their runs are released (#599 round 3).**
  `write_exact_table_runs` builds each column of z's overflow table and of the EAF
  exception table from the bands' runs, releasing each run as it is copied. Previously
  the runs were laid end to end into a second copy while all of them were still held.
  OGS-00011's 2.02 G EAF exceptions (24 GB) were held twice that way, and its
  completion's parent peaked at 91.3 GiB, 36 GiB over what it held through the bands.
  The stored table is unchanged.
- **A Ragged completion's resume reads its floors and largest N from its checkpoint (#599
  round 4).** The start derives each Analysis's observed MAF floor and largest stored N
  once and binds both in `build_params.json` (`analysis_observed_maf_floors`,
  `analysis_largest_sample_sizes`), as the Dense pass does. A resume reads them back and
  scans the sequence for neither. A checkpoint that binds either not at all is refused by
  name (spec §12.1). Previously a Ragged resume scanned N again, and one built before #568
  derived its floors again.
- **The by-variant index reads each source chunk once per pass (#599 round 4).** Its runs
  are chunk-aligned ranges of cells rather than whole Analyses. Each run reads windows of
  whole chunks, one plane at a time, and slices each Analysis's share from the window it
  holds, with Analysis IDs taken from the offsets. Previously a chunk two Analyses shared
  was read once for each of them. The real OGS-00011 Overflow's offsets imply 7,722 chunk
  reads a plane, against 4,408 distinct chunks. The index is unchanged, in decompressed bytes.
- **A build records its observed MAF floors across its workers (#599 round 4).**
  `sequence_floors` reads bands of whole windows across forked workers, each opening its
  own reader. `release_floors` passes the build's workers to both the grid pass and the
  sequence pass. Hybrid and Dense VCF builds now record their floors across `--n-workers`,
  and so do Ragged GWAS-SSF builds. A Ragged completion of a source built before #568
  derives its floors this way too. Previously the Overflow pass, over OGS-00011's 2.735
  billion cells, ran in one process. The floors are unchanged.
- **A completion's band write splits a band by column shard as well as by row (#599
  round 4).** Where whole bands would let fewer workers run than the write was given, the
  write splits each band into parts. Each part is whole column shards of every plane, and
  is a unit of the pool, sized with its own crossovers against the memory budget: the
  widest part that keeps every allowed worker busy. A part reads its own columns of the
  source and fills, and writes its own shards. The parent then takes a band's parts
  together: it sums their counts, lays their side-table runs in flat order, writes the
  band's rows of the narrower `n` grid from the parts' columns of it, and records the band
  once every part is on disk. The release is the same, cell for cell, however a band is
  cut, and a run stopped inside a part resumes to it. On OGS-00011 (24 workers asked for)
  the band write ran 976 parts of 1,024 Analyses on 23 workers in 34 min 11 s, against
  47 min 20 s for 244 whole bands on 10. Its Dense Component matched the whole bands'
  byte for byte, in all 5,266 array files. A part's worker peaked at 25.3 GiB, against
  30.1 GiB for a whole band. The workers' total time rose 41%, almost all of it in user
  time, and the parent ran at about 91% CPU. Both runs imputed one Analysis of the 3,317
  (7.0 M imputed cells, against about 6.7 B fills in a full completion), so they do not
  time a full run's fill reads.
- **The Reference Completion profiler's `bands` subcommand runs again (#599 round 4).**
  It sizes its slice's bands for their Analyses, as the completion does, and calls the
  block scheduler and the merge as they now are. A test runs it on a small Dense
  completion.
- **A weighted fit no longer changes the next fit at its tags (#599 round 5).** Within a
  block, Analyses observed at the same tags share one design. With one component kept,
  that design is one column, so scikit-learn took it without copying it. The weighted
  refit of an Analysis with per-variant N then rescaled it in place, and a later
  scalar-N Analysis at the same tags was fitted on the weighted rows: its fills changed,
  or were lost. The weighted refit now fits a copy of its own, as a wider design always
  got.
- **Each column part reads only its own fills (#599 round 5).** The merge cut fill files
  by row band alone, so each part of a band read the band's whole file and kept its own
  Analyses' records. On OGS-00011, four parts a band read each record four times. The
  merge now routes each fill by row band and by `z`'s column shard, and keeps each file's
  records in checkpoint order. A part reads its own columns' files, and a whole band reads
  all of them in column order, so each fill file is read once. A cell's value does not
  depend on the order its fills arrive in. Only the order of the dropped-fill log
  changes, which now runs a column shard at a time.
- **Recording floors reads no N (#599 round 5).** A floor is a frequency's. A build's
  grid pass still reduced the whole `n` grid (52.4 GB decoded at OGS-00011's scale) and
  discarded it, and the sequence pass decoded every window's SE and N. The grid pass now
  reads `n` only for a caller that asks its largest N, and the sequence pass opens its
  readers with `read_n=False`, so no window reads an `n` code. On OGS-00027 and OGS-00004
  the floors match the previous code's.
- **The Ragged Top-Hit scan reads each input once (#599 round 6).** A slice gathered its
  candidates' Variant Indexes, then the EAF baseline once for their SE and again for their
  output. Six workers read 97 GB of OGS-00011's 162 MB baseline. Each process now reads
  the per-variant baseline and reference whole, once. A slice's Variant Indexes and mask go
  to its EAF decode, and that EAF to the SE decode and the index. Slices are cut to whole
  200,000-cell chunks, so none reads a chunk another read. On the completed OGS-00011
  Overflow's first 200 M cells at 6 workers, the candidates are identical, the scan takes
  16.5 s against 99.7 s, and the bytes read (`rchar`) are 11.5 GB against 49.2 GB.
- **A resumed CPRA Increment gates its panel once (#599 round 6).** The resume's preflight
  gated SOURCE's panel, and the Dense pass then opened and hashed it again: an 843 GB read
  on the EUR panel. Both resume paths, the one that runs the pass and the one that only
  checks its inputs before publication, now hold the checkpoint's panel digest, lineage
  and read state to the panel the preflight gated and the inputs it bound.
- **A band's parts read their source as a banded pass does (#599 round 6).** A part's
  chunks lie between other parts' chunks in their shards, and zarr's default coalescing
  read those as well. Each band unit now runs under `banded_reads`, so a shard's byte
  ranges are read one by one.
