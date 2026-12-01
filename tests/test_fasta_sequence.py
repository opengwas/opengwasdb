"""The engine's FASTA reader, `FastaSequence` (issue #479, ADR 0108 §9; #517).

The normal form it is read for, `trim_alleles` and `normalise_indel`, moved to ogquery
(`ogquery.cpra`, opengwas/ogquery#14) with its tests; what stays here is the reader the
byte genome is derived from: what it holds, what it refuses, and its digest.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pysam
import pytest
from ogquery.cpra import ContigNotHeld, PositionOutsideContig

from opengwasdb.variants.fasta_sequence import FastaSequence, UnindexedFasta

#: Contig 1, by 1-based position:
#:   1 G  2 A  3 T  4 C  5 A  6 A  7 A  8 A  9 G 10 T 11 C 12 A 13 C 14 A
#:  15 C 16 A 17 G 18 G 19 T 20 T 21 A 22 C 23 G 24 T 25 A 26 C 27 G 28 T
#: `CAAAA` at 4-8, `(CA)x3` at 11-16 after the `T` at 10.
CONTIG_1 = "GATCAAAAGTCACACAGGTTACGTACGT"
#: Contig 2 starts inside a run of `A`, so no base lies left of the repeat.
CONTIG_2 = "AAACGTTGCA"


def _fasta(path: Path, text: str) -> Path:
    path.write_text(text)
    pysam.faidx(str(path))
    return path


@pytest.fixture
def sequence(tmp_path: Path) -> FastaSequence:
    # Soft-masked (lower case) and wrapped, as hg38 is: neither may change a result.
    wrapped = "\n".join(CONTIG_1[i : i + 10] for i in range(0, len(CONTIG_1), 10))
    path = _fasta(tmp_path / "t.fa", f">chr1\n{wrapped.lower()}\n>chr2\n{CONTIG_2}\n")
    held = FastaSequence(path)
    assert held.fetch("1", 0, len(CONTIG_1)) == CONTIG_1
    assert held.fetch("2", 0, len(CONTIG_2)) == CONTIG_2
    return held


def test_a_contig_the_fasta_does_not_hold_is_refused(sequence: FastaSequence) -> None:
    with pytest.raises(ContigNotHeld, match="22"):
        sequence.fetch("22", 0, 1)


def test_a_position_past_a_contigs_end_is_refused(sequence: FastaSequence) -> None:
    assert sequence.fetch("1", 27, 28) == "T"
    with pytest.raises(PositionOutsideContig, match="28"):
        sequence.fetch("1", 27, 29)
    with pytest.raises(PositionOutsideContig):
        sequence.fetch("1", -1, 2)


def test_a_fasta_without_its_index_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bare.fa"
    path.write_text(">1\nACGT\n")
    with pytest.raises(UnindexedFasta, match="faidx"):
        FastaSequence(path)
    assert not (tmp_path / "bare.fa.fai").exists()  # never written beside the FASTA


def _words(text: str) -> str:
    return " ".join(text.split())


def test_the_digest_is_defined_in_the_adr_in_the_docstrings_words() -> None:
    """ADR 0108 §9 and `FastaSequence.digest` state the definition in the same words."""
    adr = next(Path("docs/adr").glob("0108-*.md")).read_text(encoding="utf-8")
    definition = _words((FastaSequence.digest.__doc__ or "").split("\n\n")[0])
    assert definition.startswith("The SHA-256, in lower-case hex, of one ASCII line")
    assert definition in _words(adr.replace("> ", ""))


def test_the_digest_is_of_the_sequence_not_the_file(tmp_path: Path) -> None:
    """The literal is `printf '1\\t8\\t<sha256 GATCAAAA>\\nMT\\t4\\t<sha256 ACGT>\\n' | sha256sum`,
    computed by the shell: contigs by label in the variant order, each sequence upper-cased."""
    ucsc = _fasta(
        tmp_path / "ucsc.fa",
        ">chr1\nGATC\naaaa\n>chrM\nacgt\n>chr1_KI270706v1_random\nNNNN\n",
    )
    renamed = _fasta(tmp_path / "renamed.fa", ">MT\nACGT\n>1\nGATCAAAA\n")
    changed = _fasta(tmp_path / "changed.fa", ">1\nGATCAAAT\n>MT\nACGT\n")
    expected = "9290091f6ee828a6013296a1b5c2bb577dcd7aae644c5cfec11677449b97b55f"
    assert FastaSequence(ucsc).digest() == expected
    assert FastaSequence(renamed).digest() == expected
    assert FastaSequence(changed).digest() != expected


def test_importing_the_reader_loads_no_htslib() -> None:
    """pysam is imported when a FASTA is opened, not when the module is: the identity
    owner's importers (`ogquery.cpra`, which has no pysam) load none (ADR 0108 §7)."""
    code = (
        "import sys, ogquery.cpra, opengwasdb.variants.fasta_sequence; "
        "print('pysam' in sys.modules)"
    )
    shown = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert shown.stdout.strip() == "False", shown.stderr
