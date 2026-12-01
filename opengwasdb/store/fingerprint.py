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
"""

from __future__ import annotations

import hashlib
import os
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


__all__ = ["ALGORITHM", "FingerprintError", "release_fingerprint"]
