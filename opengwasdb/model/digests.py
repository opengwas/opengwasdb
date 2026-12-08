"""A file's SHA-256: the one owner every record of a file's identity calls; and a set of
files' digest (`files_sha256`), which an LD panel's digest and a Gram cache's share.

A manifest's input checksums (`resolve_manifest`), a chain's, a byte genome's source
FASTA's (`variants.byte_genome`) and the fidelity chain's all name a file by this digest,
so it lives here, below every layer that records one (#517's review).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path


def compute_file_sha256(path: Path | str, chunk_size: int = 65536) -> str:
    """The SHA-256 of the file at ``path``, as lower-case hex, read ``chunk_size`` at a time."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def files_sha256(files: Iterable[tuple[str, int, str]]) -> str:
    """The SHA-256 over the line ``<name>\n<size>\n<sha256>\n`` of each ``(name, size,
    sha256)`` of ``files``, in the order given: a set of files' identity, one changed byte,
    name or size of any changing it. ``name`` is the file's path under the set's root, POSIX
    spelt, so the digest does not depend on where the set lies."""
    outer = hashlib.sha256()
    for name, size, digest in files:
        outer.update(f"{name}\n{size}\n{digest}\n".encode())
    return outer.hexdigest()
