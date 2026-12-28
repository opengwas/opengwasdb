- **A forked worker no longer waits for ever as it exits, and its pool's close with
  it.** Python 3.12 wakes every process pool as a process exits, under a lock of each
  pool's own, and a forked child inherits that table. A worker forked while another
  thread of its parent was submitting to a process pool got a copy of that lock held,
  and waited on it for good once its work was done. This held the OGS-00011 splice
  proof's answer walks for 1 h 56 min on 28 Dec 2026, where ogquery's `pooled` forked
  beside the proof's own fork pool. Every child forked in an engine process, by the
  engine's pools or ogquery's, now forgets its parent's process pools
  (`opengwasdb.forked_exit`). A worker of the engine's pool that has returned all its
  work but has not exited after `build.ordered_pool.EXIT_GRACE_SECONDS` (60 s) is
  ended and named in a warning, instead of holding the close for ever.
