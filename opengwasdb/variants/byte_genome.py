"""Deriving the byte genome from the FASTA it is recorded against (issue #517, ADR 0108 §7).

CPRA formation reads REF from a memory-mapped byte genome (`ogquery.genome`, ogquery ADR
0003), so builds, ogquery and the Data API spell a CPRA from one byte-identical
reference. ogquery writes and reads that file with numpy alone; the FASTA it is derived
from is read here, through `FastaSequence` (pysam), and handed to ogquery's
`write_byte_genome` contig by contig.

`derive_byte_genome` is the one derivation. It records where the bytes came from (the
FASTA's path, SHA-256 and sequence digest; the command, package and version; the time),
and publishes nothing until the digest computed from the written bytes is the FASTA's and
the sidecar's checksums are the bytes' (`ByteGenome.verify`). An existing file is never
overwritten.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ogquery.genome import ByteGenome, ByteGenomeError, sidecar_path, write_byte_genome

from opengwasdb.variants.fasta_sequence import FastaSequence
from opengwasdb.version import __version__

#: How many bases are read from the FASTA and written at a time.
_CHUNK = 1 << 24


class DerivedDigestMismatch(ByteGenomeError):
    """The written bytes do not give the FASTA's sequence digest: nothing is published."""


@dataclass(frozen=True, slots=True)
class DerivedByteGenome:
    """What `derive_byte_genome` published."""

    path: Path
    sidecar: Path
    sequence_digest: str
    data_sha256: str
    source_sha256: str
    contigs: int
    bases: int


def derive_byte_genome(
    fasta: Path, output: Path, *, command: str, assembly: str = "GRCh38"
) -> DerivedByteGenome:
    """Write the byte genome ``output`` (and its sidecar) from the indexed FASTA ``fasta``.

    Every primary contig the FASTA holds is written, upper-cased, in the variant order.
    ``command`` is the derivation as it was invoked, recorded in the sidecar's
    provenance. The genome is written under a temporary directory beside ``output``,
    verified (`ByteGenome.verify`, and its digest against `FastaSequence.digest`), and
    only then given its names, by hard links that refuse a name already taken
    (`FileExistsError`). A digest that differs raises `DerivedDigestMismatch`, and
    nothing is left behind.
    """
    output = Path(output)
    for existing in (output, sidecar_path(output)):
        if os.path.lexists(existing):
            raise FileExistsError(f"{existing}: a byte genome is never overwritten")
    with closing(FastaSequence(fasta)) as sequence:
        provenance = _provenance(sequence, command)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as work:
            staged = Path(work) / output.name
            write_byte_genome(staged, _contigs(sequence), assembly=assembly, provenance=provenance)
            with ByteGenome.open(staged) as genome:
                genome.verify()
                digest = genome.digest()
                if digest != provenance["source"]["sequence_digest"]:
                    raise DerivedDigestMismatch(
                        f"{output}: the written bytes give the sequence digest {digest}, but "
                        f"{fasta} gives {provenance['source']['sequence_digest']}; nothing is "
                        "published"
                    )
                n_bases = sum(genome.length(label) for label in genome.contigs)
                n_contigs = len(genome.contigs)
            _readable_as_umask_allows(staged, sidecar_path(staged))
            # `verify` has just held the sidecar's checksum to the bytes.
            data_sha256 = json.loads(sidecar_path(staged).read_text(encoding="utf-8"))[
                "data_sha256"
            ]
            _publish(staged, output)
    return DerivedByteGenome(
        path=output,
        sidecar=sidecar_path(output),
        sequence_digest=digest,
        data_sha256=data_sha256,
        source_sha256=provenance["source"]["sha256"],
        contigs=n_contigs,
        bases=n_bases,
    )


def _provenance(sequence: FastaSequence, command: str) -> dict[str, Any]:
    return {
        "source": {
            "path": str(sequence.path.resolve()),
            "sha256": _sha256(sequence.path),
            "sequence_digest": sequence.digest(),
        },
        "derived_by": {"package": "opengwasdb", "version": __version__, "command": command},
        "derived_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _contigs(sequence: FastaSequence) -> Iterator[tuple[str, Iterator[str]]]:
    for label in sequence.contigs:
        length = sequence.length(label)
        yield label, (
            sequence.fetch(label, start, min(start + _CHUNK, length))
            for start in range(0, length, _CHUNK)
        )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _readable_as_umask_allows(*paths: Path) -> None:
    """Give ``paths`` the mode a new file gets: ogquery stages through `mkstemp`, which
    creates them 0600, and a byte genome is read by every build, ogquery and the API."""
    umask = os.umask(0)
    os.umask(umask)
    for path in paths:
        path.chmod(0o666 & ~umask)


def _publish(staged: Path, output: Path) -> None:
    """Link the staged data file, then its sidecar, to their names; a name already taken
    refuses (`os.link` never replaces), and a data file whose sidecar could not land is
    removed, so a sidecar exists only beside its complete, verified data file."""
    try:
        os.link(staged, output)
    except FileExistsError as error:
        raise FileExistsError(f"{output}: a byte genome is never overwritten") from error
    try:
        os.link(sidecar_path(staged), sidecar_path(output))
    except BaseException as error:
        output.unlink()
        if isinstance(error, FileExistsError):
            raise FileExistsError(
                f"{sidecar_path(output)}: a byte genome is never overwritten"
            ) from error
        raise
