# A Store Release's content digest is read through `info`, from one observation

## Status

Accepted. Epic [#579](https://github.com/opengwas/opengwasdb/issues/579), paired with
[opengwas/opengwasdb-stores#627](https://github.com/opengwas/opengwasdb-stores/issues/627)
(stores ADR 0023 has the registry read Store bytes only through this package's CLI). The
command, algorithm and refusals are spec §`info`; the owner is
`opengwasdb.store.fingerprint` (`content_digest`, `guarded_release`, `take_inventory`).

## Context

Before reusing a producer's output, the registry needs to know whether two snapshots of a
release hold the same bytes. It also needs to know the identity it registers. The engine
already had `info --fingerprint` (ADR 0112 §9). That fingerprint hashes paths, sizes and
metadata files, so a Dense plane chunk rewritten at the same size keeps it. The
whole-answer digest, `ogquery.digests.release_digests`, costs about half an hour on
OGS-00011 and digests answers, not bytes.

The first version computed its digest after `info` had read the manifest, which left
three faults:

- A manifest replaced in between gave exit 0, one release's identity and another
  snapshot's digest.
- A FIFO at `manifest.json` blocked `info`.
- A release path that was a link, or a directory swapped for an identical copy, passed.

## Decision

1. **Algorithm `opengwasdb-store-content-sha256-v1`.** A sha256 over every regular file,
   taken in order of its relative path's bytes. Each file contributes:
   - its path's length (u64, big-endian);
   - the path;
   - its content's length (u64, big-endian);
   - the content.

   Nothing else is hashed: no mode, owner, time, device or inode. A copy or a move gives
   the same value. The name is recorded beside the value, so a later algorithm gets a
   new name and never changes this one. The spec's test vector was computed with
   `printf` and `sha256sum`, not by the engine.
2. **Opt-in, through `info`.** `info --format json --content-digest` adds
   `content_digest: {algorithm, sha256}`. Without the flag, `info` reads and prints what
   it did before. The flag in text mode is refused, not ignored. `--fingerprint` keeps its
   algorithm and its meaning.
3. **One observation.** With the flag, an inventory of the release is taken before
   anything opens it. It refuses a linked or non-directory path, any link or special file,
   anything unreadable, and a missing or non-regular `manifest.json`. Every directory and
   file is stamped with device, inode, size, mtime and ctime. When the release is a Dense
   Component, its reader consumes two Hybrid files: the parent's `manifest.json`, read
   whole to tell the directory is a component, and its `analyses.tsv`. The reader's own
   test applies (`store_reader.hybrid.hybrid_manifest_of`: a directory named `DENSE_SUBDIR`
   under a `manifest.json`). Those two files are inputs, not ancestors. They must be
   regular, not a link or special file, or the run is refused by name before any reader
   opens them; a FIFO there would block the reader. They are stamped with the parent
   directory, and never digested. A release of any other name has no parent file looked
   at. A link among the path's ancestor directories is followed as the system follows it.

   Then the following run:
   - the manifest read;
   - `analyses.tsv` and `regions.tsv`;
   - `--fingerprint`;
   - the content pass. It opens each directory from its parent without following links,
     and holds each directory and file to its stamp.

   A second inventory must equal the first. Otherwise the run is refused by name, exit 1,
   with nothing on stdout. An error raised inside while the release changed is reported
   as that change. Any other error, such as a Store `info` cannot open, is printed as
   `error: <path>: <type>: <message>`, exit 1, without a traceback.
4. **One shared stamp.** `opengwasdb.model.file_stamp.FileStamp` is the stamp the LD panel
   inventory already took. Each user keeps its own use of it: the LD inventory holds a
   directory to its identity only, and the digest holds directories to the full stamp.
   The LD panel version text is unchanged, as a test pins.

## Consequences

- A digest reads every byte once, plus two stat walks. Its cost on a real release is the
  cost of reading it. It was not measured here.
- Only a change the stamps show is detected: device, inode, size, mtime and ctime of the
  entries the inventory records. A change that leaves every one of them as it was is not
  seen. Nothing here makes the filesystem atomic.
- A release path that is itself a link is refused, and so is a link at a Dense
  Component's Hybrid manifest or `analyses.tsv`. A link among the ancestor directories
  is not.
- The refusals, a FIFO's included, come with `--content-digest` only. Without the flag,
  `info` opens the release as it always did, and a FIFO at its manifest blocks it as
  before.
- The digest says that two snapshots hold the same bytes, nothing more. It does not
  replace a splice's recorded fingerprint, its proof, the enriched validation of
  opengwas/opengwasdb#596, or a producer's receipt, which the registry keeps outside the
  Store.

## Rejected

- **Hashing the digest into the Store.** A Store that names its own bytes cannot be
  retried in place, and the registry already keeps receipts outside the Store.
- **Extending `--fingerprint` to hash planes.** Its value is recorded in every splice
  lineage as `opengwasdb-release-fingerprint-v1`; changing what it covers would break
  every recorded value.
- **Guarding `--fingerprint` alone.** That would change its I/O and refuse the links it
  lists today (ADR 0112 §9). The guard comes with the new flag only.
- **Holding the open descriptor of every directory for the whole run.** The number of
  directories grows with the release and a process's descriptors are limited. Only one
  file's chain of directories is open at a time.
