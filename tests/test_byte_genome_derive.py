"""Deriving the byte genome from a FASTA (issue #517, ADR 0108 §7, §9; ogquery ADR 0003).

The engine reads the FASTA (`FastaSequence`) and ogquery writes the bytes
(`write_byte_genome`); the derivation is trusted only when the digest computed from the
written bytes is the FASTA's.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pysam
import pytest
from ogquery.genome import ByteGenome, sidecar_path
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.variants import byte_genome
from opengwasdb.variants.byte_genome import DerivedDigestMismatch, derive_byte_genome
from opengwasdb.variants.fasta_sequence import FastaSequence
from opengwasdb.version import __version__

#: `printf '1\t8\t<sha256 GATCAAAA>\nMT\t4\t<sha256 ACGT>\n' | sha256sum`, computed by the
#: shell (as `tests/test_fasta_sequence.py`'s literal): the FASTA below's sequence digest.
DIGEST = "9290091f6ee828a6013296a1b5c2bb577dcd7aae644c5cfec11677449b97b55f"


@pytest.fixture
def fasta(tmp_path: Path) -> Path:
    # UCSC names, soft-masked, wrapped, and an off-primary contig the genome must not hold.
    path = tmp_path / "ref.fa"
    path.write_text(">chr1\nGATC\naaaa\n>chrM\nacgt\n>chr1_KI270706v1_random\nNNNN\n")
    pysam.faidx(str(path))
    assert FastaSequence(path).contigs == ("1", "MT")
    assert FastaSequence(path).digest() == DIGEST
    return path


def test_the_derived_genome_holds_the_fastas_sequence_and_digest(
    fasta: Path, tmp_path: Path
) -> None:
    out = tmp_path / "genome" / "ref.bytes"
    out.parent.mkdir()
    derived = derive_byte_genome(fasta, out, command="opengwasdb derive-byte-genome x y")
    assert derived.path == out
    assert derived.sequence_digest == DIGEST
    with ByteGenome.open(out) as genome:
        genome.verify()
        assert genome.contigs == ("1", "MT")
        assert genome.fetch("1", 0, 8) == "GATCAAAA"
        assert genome.fetch("MT", 0, 4) == "ACGT"
        assert genome.digest() == DIGEST
        assert genome.assembly == "GRCh38"
    assert out.read_bytes() == b"GATCAAAAACGT"
    # Nothing but the data file and its sidecar is left in the directory.
    assert sorted(p.name for p in out.parent.iterdir()) == ["ref.bytes", "ref.bytes.json"]


def test_the_sidecar_records_where_the_genome_came_from(fasta: Path, tmp_path: Path) -> None:
    out = tmp_path / "ref.bytes"
    derive_byte_genome(fasta, out, command="opengwasdb derive-byte-genome ref.fa ref.bytes")
    recorded = json.loads(sidecar_path(out).read_text())["provenance"]
    assert recorded["source"] == {
        "path": str(fasta.resolve()),
        "sha256": hashlib.sha256(fasta.read_bytes()).hexdigest(),
        "sequence_digest": DIGEST,
    }
    assert recorded["derived_by"] == {
        "package": "opengwasdb",
        "version": __version__,
        "command": "opengwasdb derive-byte-genome ref.fa ref.bytes",
    }
    assert datetime.fromisoformat(recorded["derived_at"]).tzinfo is not None


@pytest.mark.parametrize("taken", ["ref.bytes", "ref.bytes.json"])
def test_an_existing_file_is_never_overwritten(fasta: Path, tmp_path: Path, taken: str) -> None:
    out = tmp_path / "ref.bytes"
    (tmp_path / taken).write_text("someone else's")
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(FileExistsError, match=taken):
        derive_byte_genome(fasta, out, command="c")
    assert (tmp_path / taken).read_text() == "someone else's"
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_a_genome_whose_digest_is_not_the_fastas_is_not_published(
    fasta: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out" / "ref.bytes"
    out.parent.mkdir()
    monkeypatch.setattr(byte_genome.FastaSequence, "digest", lambda self: "0" * 64)
    with pytest.raises(DerivedDigestMismatch, match=DIGEST):
        derive_byte_genome(fasta, out, command="c")
    assert list(out.parent.iterdir()) == []


def test_the_command_derives_and_reports_the_digest(fasta: Path, tmp_path: Path) -> None:
    out = tmp_path / "ref.bytes"
    result = CliRunner().invoke(app, ["derive-byte-genome", str(fasta), str(out)])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["sequence_digest"] == DIGEST
    assert summary["path"] == str(out)
    assert summary["contigs"] == 2 and summary["bases"] == 12
    command = json.loads(sidecar_path(out).read_text())["provenance"]["derived_by"]["command"]
    assert command.startswith("opengwasdb derive-byte-genome ")
    again = CliRunner().invoke(app, ["derive-byte-genome", str(fasta), str(out)])
    assert again.exit_code == 1
    assert "never overwritten" in again.stderr


def test_the_published_files_are_readable_as_the_umask_allows(
    fasta: Path, tmp_path: Path
) -> None:
    """ogquery stages through `mkstemp`, which creates files 0600; a byte genome is read by
    every build, ogquery and the Data API, so it is published as any new file is."""
    import os

    umask = os.umask(0o022)
    try:
        out = tmp_path / "ref.bytes"
        derive_byte_genome(fasta, out, command="c")
    finally:
        os.umask(umask)
    assert out.stat().st_mode & 0o777 == 0o644
    assert sidecar_path(out).stat().st_mode & 0o777 == 0o644
