- **A splice no longer stops for good when a worker is forked as a log line is written.** A
  stream holds a lock while it writes. A worker forked while another thread was writing to
  stderr got a copy of that lock held, and waited on it for ever: at its own first log line,
  or at the flush of stderr it ends with. This held a Dense splice's proof for 2 h 9 min on
  29 Dec 2026. Every child forked in an engine process, by the engine's pools or ogquery's,
  now writes to the same file through a stream of its own (`opengwasdb.forked_exit`).
- **`pip install opengwasdb` now requires `ogquery>=0.24,<0.25`.** The lock holds 0.24.1, which
  ends a band worker 60 s after its exit begins, should something else hold it, and names it
  in a warning (opengwas/ogquery#91).
