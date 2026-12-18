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
whether those bytes are right. `guarded_release` holds a whole `info` run to one observation
of the release, so the identity it prints and the digest describe the same files (ADR 0119).
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opengwasdb.model.file_stamp import FileStamp, file_stamp
from opengwasdb.model.manifest import ADMISSION_COUNTS_FILE
from opengwasdb.store_reader.hybrid import DENSE_SUBDIR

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


@dataclass(frozen=True)
class ReleaseInventory:
    """One observation of a release (`take_inventory`): the stamp of the release directory
    itself (key `b""`), of every directory under it, and of every regular file, by path
    relative to the release as the filesystem's bytes. Files are sorted by that path."""

    root: Path
    directories: dict[bytes, FileStamp]
    files: tuple[tuple[bytes, FileStamp], ...]
    #: A Dense Component's Hybrid directory, `manifest.json` and `analyses.tsv`, by real
    #: path, which its reader consumes (`_enclosing`): compared, never digested.
    enclosing: tuple[tuple[bytes, FileStamp], ...] = ()


def content_digest(release: str | Path) -> dict[str, str]:
    """The sha256 of every regular file under `release`, path and bytes:
    `{"algorithm": CONTENT_ALGORITHM, "sha256": ...}`, taken inside `guarded_release`.

    Each file, in the order of its relative path's bytes (POSIX separators, the names as
    the filesystem holds them), contributes the 8-byte big-endian length of that path, the
    path, the 8-byte big-endian length of its content, and the content. Directories count
    only through the files under them. Stamps are compared, never hashed, so a copy or a
    move gives the same value. Memory is one chunk and the inventory, whatever the files'
    size.
    """
    with guarded_release(release) as inventory:
        digest = digest_of(inventory)
    return digest


@contextmanager
def guarded_release(release: str | Path) -> Iterator[ReleaseInventory]:
    """Hold everything read inside the block to one observation of `release`.

    The inventory is taken first, before any reader opens a file, and refuses, by name: a
    release path that is a link or not a directory; any symbolic link or special file under
    it (a FIFO's reader would block); anything it cannot list; and a release with no regular
    `manifest.json`. Taken again when the block ends, it must equal the first, stamp for
    stamp, every directory included, so an entry added, removed, renamed, swapped or rewritten
    meanwhile is refused even when it was put back. An error inside the block is reported as
    that change when the release changed. It detects what the stamps show; it does not make
    the filesystem hold still.
    """
    inventory = take_inventory(release)
    try:
        yield inventory
    except FingerprintError:
        raise
    except Exception as exc:
        if _changed_since(inventory):
            raise _release_changed(inventory.root) from exc
        raise
    if _changed_since(inventory):
        raise _release_changed(inventory.root)


def take_inventory(release: str | Path) -> ReleaseInventory:
    """`ReleaseInventory` of `release`, each directory opened from its parent's descriptor
    without following a link and held to the stamp its listing gave (`guarded_release`)."""
    root = Path(release)
    path = os.fsencode(root)
    try:
        status = os.lstat(path)
    except OSError as exc:
        raise FingerprintError(
            f"{root}: {exc.strerror or exc}; this is not a Store Release"
        ) from exc
    if not stat.S_ISDIR(status.st_mode):
        raise _not_a_file(path, status.st_mode)
    directories = {b"": file_stamp(status)}
    files: list[tuple[bytes, FileStamp]] = []
    fd = _open_directory(path, None, directories[b""], path)
    try:
        _walk(fd, b"", path, directories, files)
    finally:
        os.close(fd)
    if not any(relative == _MANIFEST for relative, _ in files):
        raise FingerprintError(
            f"{root / 'manifest.json'}: absent or not a regular file; this is not a Store "
            "Release"
        )
    return ReleaseInventory(root, directories, tuple(sorted(files)), _enclosing(path))


def _enclosing(path: bytes) -> tuple[tuple[bytes, FileStamp], ...]:
    """The Hybrid files a Dense Component's reader consumes, refused unless regular and
    stamped: inputs of the run, though they lie outside the component and its digest.

    The reader tells a component by its place (`store_reader.hybrid.hybrid_manifest_of`): a
    directory named `DENSE_SUBDIR` whose parent holds a `manifest.json`, which it reads
    whole, and it then counts the parent's `analyses.tsv`. A FIFO or link there would block
    or redirect that read, so it is refused before any reader opens anything. A release of
    any other name has no parent file read, and none is looked at. Ancestor directories
    are followed (`os.path.realpath`); only these two files are held to their kind.
    """
    real = os.path.realpath(path)
    if os.path.basename(real) != os.fsencode(DENSE_SUBDIR):
        return ()
    parent = os.path.dirname(real)
    manifest = _input_stamp(os.path.join(parent, _MANIFEST))
    if manifest is None:
        return ()
    analyses = _input_stamp(os.path.join(parent, b"analyses.tsv"))
    return ((parent, file_stamp(os.lstat(parent))), manifest,
            *(() if analyses is None else (analyses,)))


def _input_stamp(path: bytes) -> tuple[bytes, FileStamp] | None:
    """A reader input's stamp, None when absent; a link or special file is refused."""
    try:
        status = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _unread(os.fsdecode(path), exc) from exc
    if not stat.S_ISREG(status.st_mode):
        raise _not_a_file(path, status.st_mode)
    return path, file_stamp(status)


def digest_of(inventory: ReleaseInventory) -> dict[str, str]:
    """`content_digest`'s value for the files `inventory` lists, each read once and held to
    its stamp, its directories reopened from the release down and held to theirs."""
    digest = hashlib.sha256()
    with _Directories(inventory) as directories:
        for relative, stamp in inventory.files:
            digest.update(len(relative).to_bytes(8, "big") + relative)
            digest.update(stamp.size.to_bytes(8, "big"))
            parent, name = os.path.split(relative)
            _stream(directories.fd(parent), name, directories.shown(relative), stamp, digest)
    return {"algorithm": CONTENT_ALGORITHM, "sha256": digest.hexdigest()}


_MANIFEST = b"manifest.json"
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def _walk(fd: int, relative: bytes, shown: bytes, directories: dict[bytes, FileStamp],
          files: list[tuple[bytes, FileStamp]]) -> None:
    """Record the directory open at `fd` and everything under it."""
    for name, stamp in _entries(fd, relative, shown, files):
        child, child_shown = _join(relative, name), os.path.join(shown, name)
        directories[child] = stamp
        child_fd = _open_directory(name, fd, stamp, child_shown)
        try:
            _walk(child_fd, child, child_shown, directories, files)
        finally:
            os.close(child_fd)


def _entries(fd: int, relative: bytes, shown: bytes,
             files: list[tuple[bytes, FileStamp]]) -> list[tuple[bytes, FileStamp]]:
    """One directory's regular files, into `files`; its subdirectories, returned. Anything
    else is refused."""
    subdirectories: list[tuple[bytes, FileStamp]] = []
    try:
        with os.scandir(fd) as entries:
            for entry in entries:
                name = os.fsencode(entry.name)
                status = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(status.st_mode):
                    subdirectories.append((name, file_stamp(status)))
                elif stat.S_ISREG(status.st_mode):
                    files.append((_join(relative, name), file_stamp(status)))
                else:
                    raise _not_a_file(os.path.join(shown, name), status.st_mode)
    except OSError as exc:
        raise _unread(os.fsdecode(shown), exc) from exc
    return subdirectories


def _join(relative: bytes, name: bytes) -> bytes:
    return name if not relative else relative + b"/" + name


def _open_directory(name: bytes, dir_fd: int | None, stamp: FileStamp, shown: bytes) -> int:
    try:
        fd = os.open(name, _DIRECTORY_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        raise _unread(os.fsdecode(shown), exc) from exc
    if file_stamp(os.fstat(fd)) != stamp:
        os.close(fd)
        raise _file_changed(shown)
    return fd


class _Directories:
    """The open directories from the release down to the one last asked for: files come
    in path order, so siblings reuse their parents' descriptors and only the depth of the
    tree is ever open."""

    def __init__(self, inventory: ReleaseInventory) -> None:
        self._inventory = inventory
        self._root = os.fsencode(inventory.root)
        self._open: list[tuple[bytes, int]] = []

    def __enter__(self) -> _Directories:
        root = _open_directory(self._root, None, self._inventory.directories[b""], self._root)
        self._open.append((b"", root))
        return self

    def __exit__(self, *_: object) -> None:
        for _relative, fd in self._open:
            os.close(fd)
        self._open.clear()

    def shown(self, relative: bytes) -> bytes:
        return os.path.join(self._root, relative)

    def fd(self, relative: bytes) -> int:
        while not _within(relative, self._open[-1][0]):
            os.close(self._open.pop()[1])
        current, fd = self._open[-1]
        rest = relative[len(current):].lstrip(b"/")
        for name in rest.split(b"/") if rest else ():
            current = _join(current, name)
            fd = _open_directory(name, fd, self._inventory.directories[current],
                                 self.shown(current))
            self._open.append((current, fd))
        return fd


def _within(relative: bytes, directory: bytes) -> bool:
    return not directory or relative == directory or relative.startswith(directory + b"/")


def _not_a_file(path: bytes, mode: int) -> FingerprintError:
    kinds = {stat.S_ISLNK(mode): "a symbolic link", stat.S_ISREG(mode): "a file"}
    kind = kinds.get(True, "a special file")
    return FingerprintError(
        f"{os.fsdecode(path)}: {kind}, where a release's content digest reads only regular "
        "files and directories"
    )


def _file_changed(shown: bytes) -> FingerprintError:
    return FingerprintError(
        f"{os.fsdecode(shown)}: changed while it was read; nothing is reported for a "
        "release that is being written"
    )


def _release_changed(root: Path) -> FingerprintError:
    return FingerprintError(
        f"{root}: the release changed while the digest was taken; nothing is reported for "
        "a release that is being written"
    )


def _changed_since(inventory: ReleaseInventory) -> bool:
    try:
        return take_inventory(inventory.root) != inventory
    except FingerprintError:
        return True


def _stream(dir_fd: int, name: bytes, shown: bytes, stamp: FileStamp, digest: Any) -> None:
    """Add the file's bytes to `digest` a chunk at a time, refusing a file that is not the
    one listed or that changes before it is read to its end."""
    try:
        fd = os.open(name, _FILE_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        raise _unread(os.fsdecode(shown), exc) from exc
    try:
        unchanged = (file_stamp(os.fstat(fd)) == stamp and _read_whole(fd, stamp.size, digest)
                     and file_stamp(os.fstat(fd)) == stamp)
    except OSError as exc:
        raise _unread(os.fsdecode(shown), exc) from exc
    finally:
        os.close(fd)
    if not unchanged:
        raise _file_changed(shown)


def _read_whole(fd: int, size: int, digest: Any) -> bool:
    """Feed `fd` to `digest` to its end; whether that was exactly `size` bytes."""
    n_read = 0
    while chunk := os.read(fd, _CHUNK):
        n_read += len(chunk)
        digest.update(chunk)
    return n_read == size


__all__ = [
    "ALGORITHM", "CONTENT_ALGORITHM", "FingerprintError", "ReleaseInventory", "content_digest",
    "digest_of", "guarded_release", "release_fingerprint", "take_inventory",
]
