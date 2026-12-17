- **`opengwasdb info --format json --content-digest` prints `content_digest`, a sha256 over
  every file's path and every byte of a Store Release (#579, opengwas/opengwasdb-stores#627).**
  It lets the registry tell that two snapshots of a release hold the same bytes, which
  `--fingerprint` cannot: the fingerprint hashes paths, sizes and metadata, so a Dense plane
  chunk with one byte flipped at the same size keeps the same fingerprint, and now changes
  the content digest. The algorithm (`opengwasdb-store-content-sha256-v1`) and a test vector
  are in the spec's `info` entry. It is opt-in and reads the whole release; without the flag
  `info` reads and prints what it did before. It refuses, by name, a symbolic link, a
  special file, anything unreadable and a release that changes while it is read, and the
  flag is refused without `--format json` rather than ignored. A Hybrid's Dense Component
  answers on its own as `info <release>/dense`.
