"""A Store Release's content fingerprint: what a splice read, checked at publication (ADR 0112 §9).

A splice records the fingerprint of the release it read as `source_fingerprint` in its lineage
entry (spec §2b), and the registry refuses to publish the spliced release unless the live
release still has both that `release_id` and that fingerprint. The `release_id` alone does not
name the parent: an in-place post addition (stores ADR 0044) changes a published release and
keeps its `release_id`.

The fingerprint is a sha256 over two things, so any file added, removed or resized, and any
metadata rewritten, changes it:

1. a sorted listing of every regular file under the release, nested Dense Component
   included, each with its relative path and byte size;
2. the sha256 of the content of every metadata file: each `manifest.json`, `analyses.tsv`,
   `index.sqlite`, `admission-counts.json` and every `zarr.json` under a `data.zarr` tree.

It does not hash the planes: a rewrite that keeps every path and size and touches no metadata
file is not seen, and the registry's check that the published directory is unchanged since the
splice started covers that case (stores ADR 0045 §6). The whole-answer digest is
`ogquery.digests.release_digests`, which costs about half an hour on OGS-00011.

`content_digest` is the other, opt-in measure: a sha256 over every file's path and every
byte, for a registry that must know two snapshots of a release hold the same bytes
(#579, opengwas/opengwasdb-stores#627). It reads the whole release, so nothing computes it
unless asked (`info --content-digest`). It does not replace the fingerprint, which a splice
records, nor a splice's proof or a release's validation: equal bytes say nothing about
whether those bytes are right.
"""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import Any

from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE

#: The algorithm's name, recorded beside the digest so a later one can be told apart.
ALGORITHM = "opengwasdb-release-fingerprint-v1"

#: Metadata files hashed by content, by name: every one is small, and every in-place post
#: addition (Rho, Clumps, an Indexed Variant Subset, a recount) rewrites one of them.
_METADATA_NAMES = frozenset({
    "manifest.json", "analyses.tsv", "index.sqlite", ADMISSION_COUNTS_FILE,
})
_ZARR_METADATA = "zarr.json"

#: The content digest's algorithm name (spec, `info --content-digest`).
CONTENT_ALGORITHM = "opengwasdb-store-content-sha256-v1"

#: Bytes read at a time: the digest's memory does not grow with a file's size.
_CHUNK = 1 << 20

class FingerprintError(ValueError):
    """`release_fingerprint` was given a path that is not a Store Release directory, or
    could not read all of one: a partial inventory is never a fingerprint."""


def release_fingerprint(release: str | Path) -> dict[str, Any]:
    """The fingerprint of the Store Release at `release`:
    `{"algorithm": ALGORITHM, "sha256": ..., "n_files": ...}` (module docstring).

    Deterministic: the same files, sizes and metadata give the same digest wherever the
    release lies. A symbolic link is listed by its own path and target, never followed.
    """
    root = Path(release)
    if not (root / "manifest.json").is_file():
        raise FingerprintError(f"{root}: no manifest.json; this is not a Store Release")
    digest = hashlib.sha256()
    n_files = 0
    for relative, path in _files(root):
        n_files += 1
        try:
            line = _entry(relative, path)
        except OSError as exc:
            raise _unread(path, exc) from exc
        digest.update(line.encode("utf-8"))
    return {"algorithm": ALGORITHM, "sha256": digest.hexdigest(), "n_files": n_files}


def _unread(path: str | Path | None, exc: OSError) -> FingerprintError:
    return FingerprintError(
        f"{path}: {exc.strerror or exc}; the release cannot be fingerprinted from a partial "
        "inventory"
    )


def _refuse(exc: OSError) -> None:
    """`os.walk`'s `onerror`: a directory it cannot list is refused, never skipped."""
    raise _unread(exc.filename, exc) from exc


def _files(root: Path) -> list[tuple[str, Path]]:
    """Every file under `root`, and every symbolic link to a directory (which the walk
    does not follow), with its POSIX path relative to `root`, sorted by that path."""
    found: list[tuple[str, Path]] = []
    for directory, dirs, names in os.walk(root, onerror=_refuse):
        links = [name for name in dirs if (Path(directory) / name).is_symlink()]
        for name in [*names, *links]:
            path = Path(directory) / name
            found.append((path.relative_to(root).as_posix(), path))
    return sorted(found)


def _entry(relative: str, path: Path) -> str:
    """One file's line of the listing: its path, its size, and a metadata file's sha256."""
    if path.is_symlink():
        return f"L\t{relative}\t{os.readlink(path)}\n"
    size = path.stat().st_size
    content = _content_sha256(path) if _is_metadata(relative) else "-"
    return f"F\t{relative}\t{size}\t{content}\n"


def _is_metadata(relative: str) -> bool:
    name = relative.rsplit("/", 1)[-1]
    if name in _METADATA_NAMES:
        return True
    return name == _ZARR_METADATA and "data.zarr/" in f"{relative}"


def _content_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


#: What a listed file must still be when it is opened, read and listed again.
_Key = tuple[int, int, int, int, int]


def content_digest(release: str | Path) -> dict[str, str]:
    """The sha256 of every regular file under `release`, path and bytes:
    `{"algorithm": CONTENT_ALGORITHM, "sha256": ...}`.

    Each file, in the order of its relative path's bytes (POSIX separators, the names as
    the filesystem holds them), contributes the 8-byte big-endian length of that path, the
    path, the 8-byte big-endian length of its content, and the content. Directories count
    only through the files under them. No timestamp, mode or owner is read into the digest,
    so a copy or a move gives the same value.

    Refused, by name, rather than digested in part: a release with no regular
    `manifest.json`; any symbolic link (a link's bytes are another file's, and its target's
    name is not content); any entry that is neither a regular file nor a directory; anything
    that cannot be listed or read; and a release that changes while it is read, seen as a
    file whose identity, size or times differ from its listing, or a second listing that
    differs from the first. Memory is one chunk and the listing, whatever the files' size.
    """
    root = os.fsencode(Path(release))
    manifest = os.path.join(root, b"manifest.json")
    try:
        mode = os.lstat(manifest).st_mode
    except OSError as exc:
        raise FingerprintError(
            f"{Path(release)}: no manifest.json; this is not a Store Release"
        ) from exc
    if not stat.S_ISREG(mode):
        raise FingerprintError(
            f"{os.fsdecode(manifest)}: not a regular file; this is not a Store Release"
        )
    listing = _listing(root)
    digest = hashlib.sha256()
    for relative, key in listing:
        digest.update(len(relative).to_bytes(8, "big") + relative)
        digest.update(key[2].to_bytes(8, "big"))
        _stream(os.path.join(root, relative), key, digest)
    if _listing(root) != listing:
        raise FingerprintError(
            f"{Path(release)}: the release changed while the digest was taken; nothing is "
            "reported for a release that is being written"
        )
    return {"algorithm": CONTENT_ALGORITHM, "sha256": digest.hexdigest()}


def _listing(root: bytes) -> list[tuple[bytes, _Key]]:
    """Every regular file under `root`, by relative path bytes, with its `_key`; a link or
    any other kind of entry is refused."""
    found: list[tuple[bytes, _Key]] = []
    pending = [b""]
    while pending:
        _scan(root, pending.pop(), pending, found)
    return sorted(found)


def _scan(root: bytes, relative_dir: bytes, pending: list[bytes],
          found: list[tuple[bytes, _Key]]) -> None:
    """List one directory: its files into `found`, its directories into `pending`."""
    directory = os.path.join(root, relative_dir)
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                relative = os.path.join(relative_dir, entry.name)
                status = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(status.st_mode):
                    pending.append(relative)
                elif stat.S_ISREG(status.st_mode):
                    found.append((relative, _key(status)))
                else:
                    raise _not_a_file(entry.path, status.st_mode)
    except OSError as exc:
        raise _unread(exc.filename or os.fsdecode(directory), exc) from exc


def _key(status: os.stat_result) -> _Key:
    return (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns,
            status.st_ctime_ns)


def _not_a_file(path: bytes, mode: int) -> FingerprintError:
    kind = "a symbolic link" if stat.S_ISLNK(mode) else "a special file"
    return FingerprintError(
        f"{os.fsdecode(path)}: {kind}, not a regular file or directory; a release's content "
        "digest reads only the release's own files"
    )


def _stream(path: bytes, key: _Key, digest: Any) -> None:
    """Add `path`'s bytes to `digest` a chunk at a time, refusing a file that is not the
    one listed or that changes before it is read to its end."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise _unread(os.fsdecode(path), exc) from exc
    try:
        unchanged = (_key(os.fstat(fd)) == key and _read_whole(fd, key[2], digest)
                     and _key(os.fstat(fd)) == key)
    except OSError as exc:
        raise _unread(os.fsdecode(path), exc) from exc
    finally:
        os.close(fd)
    if not unchanged:
        raise FingerprintError(
            f"{os.fsdecode(path)}: changed while it was read; nothing is reported for a "
            "release that is being written"
        )


def _read_whole(fd: int, size: int, digest: Any) -> bool:
    """Feed `fd` to `digest` to its end; whether that was exactly `size` bytes."""
    n_read = 0
    while chunk := os.read(fd, _CHUNK):
        n_read += len(chunk)
        digest.update(chunk)
    return n_read == size


__all__ = [
    "ALGORITHM", "CONTENT_ALGORITHM", "FingerprintError", "content_digest",
    "release_fingerprint",
]
