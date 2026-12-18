- **`opengwasdb info --format json --content-digest` prints `content_digest`, a sha256 over
  every file's path and every byte of a Store Release (#579, opengwas/opengwasdb-stores#627).**
  It lets the registry tell that two snapshots of a release hold the same bytes, which
  `--fingerprint` cannot: the fingerprint hashes paths, sizes and metadata, so a Dense
  plane chunk with one byte flipped at the same size keeps the same fingerprint, and now
  changes the content digest. The algorithm (`opengwasdb-store-content-sha256-v1`) and a
  test vector are in the spec's `info` entry. It is opt-in and reads the whole release;
  without the flag `info` reads and prints what it did before. With it, everything `info`
  prints, the manifest's identity included, comes from one observation of the release (ADR
  0119): an inventory taken before any reader opens it and again before anything is
  printed. It refuses, by name and with nothing on stdout, a release path that is a link,
  any link or special file under it or, for `<release>/dense`, at the Hybrid's
  `manifest.json` or `analyses.tsv` that its reader consumes (so with the flag a FIFO
  manifest no longer blocks `info`), anything unreadable, a Store it cannot open (without
  a traceback), and a change while it runs that the entries' stamps show, even if it is
  put back. Links among the path's ancestor directories are followed. The flag is refused
  without `--format json` rather than ignored. A Hybrid's Dense Component answers on its
  own as `info <release>/dense`.
