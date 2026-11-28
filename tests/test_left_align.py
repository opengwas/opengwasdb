"""A variant's VCF normal form against a reference sequence (issue #479, ADR 0108 §2, §9).

Every expectation below is written by hand from the fixture sequence, and was
checked once against `bcftools norm -f -c e` (1.24) on the same FASTA; the
equivalence on real indels is `benchmarks/verify_left_align.py`'s, not this suite's.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pysam
import pytest

from opengwasdb.variants.fasta_sequence import FastaSequence, UnindexedFasta
from opengwasdb.variants.left_align import (
    ContigNotHeld,
    NotAnIndel,
    PositionOutsideContig,
    ReferenceAlleleMismatch,
    normalise_indel,
    trim_alleles,
)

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


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        # The ADR's trim: shared trailing bases go, the anchor stays.
        (("1", 4, "CA", "CAA"), (4, "C", "CA")),
        # A deletion and an insertion in the `CAAAA` repeat, spelt at its right end.
        (("1", 7, "AA", "A"), (4, "CA", "C")),
        (("1", 8, "A", "AA"), (4, "C", "CA")),
        # A deletion and an insertion of a whole `CA` unit in `(CA)x3`.
        (("1", 14, "ACA", "A"), (10, "TCA", "T")),
        (("1", 16, "A", "ACA"), (10, "T", "TCA")),
        # A delins sharing its first base: trimmed to an unanchored delins, not shifted.
        (("1", 17, "GGTT", "GA"), (18, "GTT", "A")),
        (("1", 18, "GTT", "A"), (18, "GTT", "A")),
        # At a contig's start no base lies to the left: the first base stays the anchor.
        (("2", 2, "AA", "A"), (1, "AA", "A")),
        (("2", 3, "A", "AA"), (1, "A", "AA")),
        # Already in normal form.
        (("1", 4, "CA", "C"), (4, "CA", "C")),
    ],
)
def test_an_indel_is_trimmed_and_left_shifted(
    sequence: FastaSequence, given: tuple[str, int, str, str], expected: tuple[int, str, str]
) -> None:
    chrom, pos, ref, alt = given
    assert normalise_indel(chrom, pos, ref, alt, sequence=sequence) == expected


def test_the_declared_reference_must_be_the_sequences(sequence: FastaSequence) -> None:
    # Position 4 is `C`: an indel declaring `G` there is not this sequence's.
    with pytest.raises(ReferenceAlleleMismatch, match="1:4"):
        normalise_indel("1", 4, "GA", "G", sequence=sequence)


def test_alleles_of_one_length_are_not_an_indel(sequence: FastaSequence) -> None:
    with pytest.raises(NotAnIndel):
        normalise_indel("1", 4, "C", "T", sequence=sequence)
    with pytest.raises(NotAnIndel):
        normalise_indel("1", 4, "CA", "TA", sequence=sequence)


def test_a_contig_the_fasta_does_not_hold_is_refused(sequence: FastaSequence) -> None:
    with pytest.raises(ContigNotHeld, match="22"):
        sequence.fetch("22", 0, 1)
    with pytest.raises(ContigNotHeld):
        normalise_indel("22", 10, "AA", "A", sequence=sequence)


def test_a_position_past_a_contigs_end_is_refused(sequence: FastaSequence) -> None:
    assert sequence.fetch("1", 27, 28) == "T"
    with pytest.raises(PositionOutsideContig, match="28"):
        sequence.fetch("1", 27, 29)
    with pytest.raises(PositionOutsideContig):
        sequence.fetch("1", -1, 2)
    # A deletion whose span runs off the end of contig 2 (10 bases).
    with pytest.raises(PositionOutsideContig):
        normalise_indel("2", 10, "AC", "A", sequence=sequence)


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


@pytest.mark.parametrize(
    ("given", "keep", "expected"),
    [
        # #517's substitution normal form (ruled 28 Nov): trailing, then leading.
        ((100, "CC", "TC"), 1, (100, "C", "T")),
        ((100, "GCA", "GTA"), 1, (101, "C", "T")),
        ((100, "AC", "GT"), 1, (100, "AC", "GT")),  # no shared base: a substitution stays
        ((100, "A", "G"), 1, (100, "A", "G")),
        # An anchored indel keeps its padding base, and is not shifted (no sequence).
        ((100, "CA", "C"), 1, (100, "CA", "C")),
        ((100, "CAG", "CG"), 1, (100, "CA", "C")),
        # keep=0: stripped to the bases that differ, an indel's shorter allele to nothing.
        ((100, "CA", "C"), 0, (101, "A", "")),
        ((100, "AT", "T"), 0, (100, "A", "")),
        ((100, "CC", "TC"), 0, (100, "C", "T")),
    ],
)
def test_alleles_are_trimmed_trailing_bases_first(
    given: tuple[int, str, str], keep: int, expected: tuple[int, str, str]
) -> None:
    assert trim_alleles(*given, keep=keep) == expected


def test_the_normal_form_loads_no_htslib() -> None:
    """The pure module moves to ogquery, which has no pysam (ADR 0108 §7): importing it
    must not import pysam, which only `fasta_sequence` opens, on use."""
    code = (
        "import sys, opengwasdb.variants.left_align, opengwasdb.variants.fasta_sequence; "
        "print('pysam' in sys.modules)"
    )
    shown = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert shown.stdout.strip() == "False", shown.stderr
