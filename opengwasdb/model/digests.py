"""A file's SHA-256: the one owner every record of a file's identity calls.

A manifest's input checksums (`resolve_manifest`), a chain's, a byte genome's source
FASTA's (`variants.byte_genome`) and the fidelity chain's all name a file by this digest,
so it lives here, below every layer that records one (#517's review).
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def compute_file_sha256(path: Path | str, chunk_size: int = 65536) -> str:
    """The SHA-256 of the file at ``path``, as lower-case hex, read ``chunk_size`` at a time."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()
