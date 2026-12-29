- **A forked worker no longer waits for ever as it exits, and its pool's close with
  it.** Python 3.12 wakes every process pool as a process exits, under a lock of each
  pool's own, and a forked child inherits that table. A worker forked while another
  thread of its parent was submitting to a process pool got a copy of that lock held,
  and waited on it for good once its work was done. This held the OGS-00011 splice
  proof's answer walks for 1 h 56 min on 28 Dec 2026, where ogquery's `pooled` forked
  beside the proof's own fork pool. Every child forked in an engine process, by the
  engine's pools or ogquery's, now forgets its parent's process pools
  (`opengwasdb.forked_exit`). And a worker of the engine's pool ends its own exit
  `build.ordered_pool.EXIT_GRACE_SECONDS` (60 s) after it begins, should something else
  hold it, and the pool names it in a warning. A worker that cannot set that timer works
  without it. A task given to `ordered_map` must not leave a thread of its own at work
  when it returns.
- **The splice proof no longer stops for good when an answer walk forks during Rho.** A
  walk forked a pool while the proof's main thread ran Rho's sums as a DGEMM on several
  OpenBLAS threads, and OpenBLAS's fork handler and the DGEMM then waited on each other
  for ever. While the answer walks run, the process's BLAS is now held to one thread
  (`build.ordered_pool.single_threaded_blas`, held by the walks from before their thread
  starts until it ends), and a cap opened inside it walks the dynamic loader no more. Only
  walks begun beside the cells cost Rho's sums anything: on OGS-00011 about 147 s on one
  thread, against 34 s on eight.
