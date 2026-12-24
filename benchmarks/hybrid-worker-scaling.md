# Hybrid finalisation worker scaling (#594)

`benchmarks/hybrid_worker_scaling.py` reports what a record of
`benchmarks/benchmark_hybrid_finalisation.py run` says about worker scaling. It
reads the record and the logs `run` wrote beside it, and runs nothing. It
approves nothing either: no speedup and no production-scale claim come from the
bounded worlds.

```bash
pixi run -e dev python benchmarks/hybrid_worker_scaling.py RECORD.json \
    --logs LOGS --out REPORT.json
```

The report keeps **what was executed** (`executed`: the measured worker counts,
their figures, their throughput and any knee) apart from **the plan**. The plan
(`plan`) lists the settings that have not been run, why, and how much
independent work each phase has for them.

## What it reads, and what it cannot

- **Acceptance is the harness's own.** A record at the #591 protocol (1 and 2
  workers) is held to `baseline_problems`. Any other record is held to the same
  per-run checks (`_run_problems`), which cover the budget, answers, derived
  figures, NaN, the thread settings, the sampling and one machine throughout.
  Every worker count must be in `SCALING_WORKERS`, with every repetition
  present. A refused record gets no figures.
- **Capacity is configured, not observed.** A log counts as a run's only when
  the log directory's `<tag>.json` equals the run's record. Each pool's
  configured capacity is then read from that log.
  - The memory scheduler's line `Band write: A of B worker(s)` gives A, against
    B, the request after it was capped at the phase's units. The same holds for
    `Checkpoint merge` and `Top-hit scan`.
  - The LD pool's capacity is its logged request: `run_block_tasks` passes
    `n_workers` unchanged to its fork pool.
  - A one-worker run has no pool and logs no line. It must reap no worker CPU.

  If a log or a line is absent, that phase's capacity is **unavailable** and
  the setting is unattributed. It is never filled from the request.
- **Observed figures.** These are the harness's exclusive per-phase counters,
  as medians with ranges.
  - CPU is given in **core equivalents**: CPU seconds over the phase's wall
    seconds, the parent's and the reaped workers' apart, never rounded into a
    worker count.
  - Worker utilisation of capacity divides the workers' core equivalents by the
    attributed capacity.
  - `rchar`/`wchar` are logical I/O and `read_bytes`/`write_bytes` physical.
    Both already include `worker_*`, which is never added to them.
  - Peak tree RSS and scratch are sampled lower bounds. Shared pages count once
    per fork.
- **Unavailable, because not recorded:**
  - the number of processes or threads that actually ran. BLAS and OpenMP at
    one thread limit only those libraries, and other native code may run
    threads of its own. At one worker the parent's LD-phase CPU is 1.18–1.20
    core equivalents, and which threads spent it is not recorded;
  - RLIMIT_NPROC and CPU affinity;
  - each worker's own RSS;
  - the merge's unit count;
  - the page cache's state. Nothing drops or reads it, and physical read
    counters alone do not show it.
- **Throughput and knee.** Throughput is each setting's median total against the
  fewest workers', and it is always reported. The knee is the first worker
  count that is not faster than the one before it by more than `CRITERIA`'s
  allowance, max(10 %, 0.3 s), and the recommendation is the count before the
  knee. Both are given only when three conditions hold:
  - there are three or more settings;
  - capacity is attributed in every phase and every repetition;
  - `_load_problems` finds the load comparable.

  Otherwise the report says why it gives neither. Two points never give a knee.

## Executed: the self-check on #593's final record

This is the committed record
`docs/benchmark-output/opengwasdb_593_hybrid_finalisation_final_candidate.json`
(ad66f9fc, 18 runs, 3 repetitions), read with that run's own logs. All three
worlds were accepted, with the same answers at both settings and comparable
load. The capacity at two workers was 2 in every phase and repetition. The
median LD-phase worker CPU was 1.93–1.95 core equivalents, and the band write
used 0.73–0.74 of its capacity.

| world | w1 median s (range) | w2 median s (range) | w2 vs w1 | peak tree RSS w1 / w2 GiB |
|---|---|---|---|---|
| sparse | 103.0 (97.4–142.2) | 78.0 (77.8–79.6) | 1.322× | 1.17 / 2.61 |
| dense | 129.8 (122.6–137.6) | 75.1 (72.7–79.0) | 1.729× | 1.10 / 2.46 |
| no-crossover | 123.4 (120.3–124.0) | 76.3 (74.5–77.2) | 1.618× | 1.16 / 2.66 |

Peak scratch was 74–76 MiB. No knee or recommendation is given, because there
are two settings.

## Plan: not run, pending an approved resource budget

Nothing in this section has been executed. The two-worker limit stays in force,
and `restart` refuses more than two workers. Points 4, 8, 16 and 32 need a
resource budget the owner approves. Once that is approved:

```bash
pixi run -e dev python benchmarks/benchmark_hybrid_finalisation.py run --work WORK \
    --workers 1 2 4 8 16 32 --reps 3 --out OUT.json --logs LOGS
pixi run -e dev python benchmarks/hybrid_worker_scaling.py OUT.json --logs LOGS --out R.json
```

This holds fixed, without changing the measured protocol:

- the same verified worlds (`verify_world`);
- answers pinned to the frozen baseline, and one reference across all settings;
- repetitions interleaved (repetition outer, workers inner);
- BLAS at one thread and the harness's `BUDGET`;
- worlds reused as `run` reuses them;
- one host.

**What has to change first**, each by its owner in a reviewed change:

1. **The budget.** The harness kills an invocation past 4 GiB of tree RSS. The
   two-worker runs already peak at 2.66 GiB, so a larger point may be refused,
   and that would be reported, not relaxed. A separate scaling budget is the
   owner's to approve. `BUDGET` is not edited.
2. **Enough independent work.** The 48 LD blocks give at least one per worker
   up to 32, which is 1.5 a worker at 32. Band write and top-hit scan have 3
   bands, so their capacity is capped at 3 whatever is requested
   (`plan.readiness`). Scaling those phases needs a world with at least 32
   bands: ≥ 6.4 M rows at 200,000-row bands, or ≥ 8 M at 250,000. That is a new
   world, which needs approval.
3. **Observation.** Counting the processes and threads that actually ran, or
   the page cache's state, needs new instrumentation, which is out of scope
   here. Until then capacity stays configured, and CPU stays in core
   equivalents.
