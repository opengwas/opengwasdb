"""`opengwasdb.variants.naming.to_cpra`: a user's table spelt as a Store spells it (#518).

GRCh38 is ogquery's `align`; GRCh37 lifts first, by the engine's own lift, over a chain
whose strands are known by construction. Every expectation is worked by hand from the
genome and chain below.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from ogquery.genome import ByteGenome, write_byte_genome

from opengwasdb.variants.naming import (
    LIFT_FAILED,
    STATUSES,
    UnsupportedAssembly,
    status_counts,
    to_cpra,
)

#: GRCh38 contig 1 (the same as ogquery's test genome), 1-based:
#:   1 G  2 A  3 T  4 C  5 A  6 A  7 A  8 A  9 G 10 T 11 C 12 A 13 C 14 A
#:  15 C 16 A 17 G 18 G 19 T 20 T 21 A 22 C 23 G 24 T 25 A 26 C 27 G 28 T
CONTIG_1 = "GATCAAAAGTCACACAGGTTACGTACGT"
#: Contig 2, 1-based:
#:   1 G  2 A  3 T  4 T  5 A  6 C  7 A  8 G  9 G 10 C 11 T 12 T 13 A 14 C
#:  15 C 16 G 17 A 18 T 19 G 20 C 21 A 22 A 23 T 24 C 25 G 26 T 27 A 28 C
CONTIG_2 = "GATTACAGGCTTACCGATGCAATCGTAC"
SIZE = 28
ALT_CONTIG = "11_KI270927v1_alt"


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ByteGenome]:
    path = write_byte_genome(
        tmp_path_factory.mktemp("genome") / "t.bytes",
        [("1", [CONTIG_1]), ("2", [CONTIG_2])],
        assembly="GRCh38",
        provenance={"source": "test_naming"},
    )
    with ByteGenome.open(path) as held:
        yield held


@pytest.fixture(scope="module")
def chain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """hg19 chr1 is GRCh38 chr1 (forward, identity); hg19 chr2 is GRCh38 chr2 reversed, so
    a 1-based position p is 29 - p, complemented; hg19 chr4 lands on an alt contig; hg19 chr3
    has no chain. Each chain covers its whole 28-base contig."""
    path = tmp_path_factory.mktemp("chain") / "t.chain"
    path.write_text(
        f"chain 1000 chr1 {SIZE} + 0 {SIZE} chr1 {SIZE} + 0 {SIZE} 1\n{SIZE}\n\n"
        f"chain 1000 chr2 {SIZE} + 0 {SIZE} chr2 {SIZE} - 0 {SIZE} 2\n{SIZE}\n\n"
        f"chain 1000 chr4 {SIZE} + 0 {SIZE} chr{ALT_CONTIG} {SIZE} + 0 {SIZE} 3\n{SIZE}\n\n",
        encoding="utf-8",
    )
    return path


def _lift(
    genome: ByteGenome, chain: Path, chrom: str, pos: int, a1: str, a2: str, ref: str | None = None
) -> tuple[object, ...]:
    got = to_cpra(
        genome, [chrom], np.array([pos]), [a1], [a2], None if ref is None else [ref],
        assembly="GRCh37", chain_file=chain,
    )
    return (got.status[0], got.cpra[0], got.ref[0], got.alt[0], got.effect_is_alt[0])


def _none(status: str) -> tuple[object, ...]:
    return (status, None, None, None, None)


def test_a_lifted_indel_on_a_forward_block(genome: ByteGenome, chain: Path) -> None:
    # `AA/A` at 1:7 declaring AA is `CA/C` at 1:4, as on GRCh38 itself.
    assert _lift(genome, chain, "1", 7, "AA", "A", "AA") == ("ok", "1:4:CA:C", "CA", "C", False)
    assert _lift(genome, chain, "1", 8, "AA", "A", "A") == ("ok", "1:4:C:CA", "C", "CA", True)


def test_a_row_the_chain_puts_on_an_alt_contig_is_lift_failed(
    genome: ByteGenome, chain: Path
) -> None:
    assert _lift(genome, chain, "4", 5, "A", "C") == _none(LIFT_FAILED)
    assert _lift(genome, chain, "4", 5, "AA", "A", "AA") == _none(LIFT_FAILED)


def test_a_table_of_every_status(genome: ByteGenome, chain: Path) -> None:
    rows = [
        ("1", 1, "A", "G", None),      # ok
        ("1", 1, "A", "C", "A"),       # ref_mismatch: GRCh38's G is neither allele
        ("1", 1, "C", "T", None),      # allele_not_reference
        ("1", 7, "AA", "A", None),     # indel_unresolved
        ("chrUn", 1, "A", "C", None),  # contig_not_primary
        ("1", 1, "A", "N", None),      # invalid_allele
        ("3", 1, "A", "C", None),      # lift_failed
    ]
    got = to_cpra(
        genome, [r[0] for r in rows], np.array([r[1] for r in rows]), [r[2] for r in rows],
        [r[3] for r in rows], [r[4] for r in rows], assembly="GRCh37", chain_file=chain,
    )
    assert got.status.tolist() == [
        "ok", "ref_mismatch", "allele_not_reference", "indel_unresolved",
        "contig_not_primary", "invalid_allele", "lift_failed",
    ]
    counts = status_counts(got)
    assert list(counts) == list(STATUSES)
    # A GRCh37 table's positions must be integers, so no row of it lacks one; a GRCh38
    # table's can (ogquery 0.20), and is asked below.
    unasked = ("off_sequence", "position_missing")
    assert all(counts[s] == 1 for s in STATUSES if s not in unasked)
    assert all(counts[s] == 0 for s in unasked)

    # A GRCh38 row with no position is named, not guessed and not raised (ogquery#68).
    missing = to_cpra(genome, ["1", "1"], np.array([1.0, np.nan]), ["A", "A"], ["G", "G"],
                      [None, None])
    assert missing.status.tolist() == ["ok", "position_missing"]
    assert status_counts(missing)["position_missing"] == 1

    # A lifted SNV whose declared REF GRCh38 does not carry, but whose other allele it
    # does, is spelt as a Store keeps it (#540): REF taken from GRCh38, the effect allele
    # signed for the resulting ALT. Where GRCh38 carries neither, and for a substitution
    # whatever it carries, the row is `ref_mismatch`, which a Store drops.
    # hg19 1:1 declares A; GRCh38 1:1 is G, the other allele: REF G, the effect allele A ALT.
    assert _lift(genome, chain, "1", 1, "A", "G", "A") == ("ok", "1:1:G:A", "G", "A", True)
    # hg19 2:22 declares C, projected G at 2:7, an A: REF A, the effect allele T (A) is REF.
    assert _lift(genome, chain, "2", 22, "T", "C", "C") == ("ok", "2:7:A:G", "A", "G", False)
    # GRCh38 1:1 is G: neither A nor C.
    assert _lift(genome, chain, "1", 1, "A", "C", "A") == _none("ref_mismatch")
    # hg19 2:21-22 GT/CT declaring GT projects to AC/AG at 2:7-8 (AG): its other allele is
    # GRCh38's, but only an SNV is spelt again (#540's ruling), so the substitution is not.
    assert _lift(genome, chain, "2", 21, "CT", "GT", "GT") == _none("ref_mismatch")


def test_assemblies(genome: ByteGenome, chain: Path) -> None:
    with pytest.raises(UnsupportedAssembly):
        to_cpra(genome, ["1"], [1], ["A"], ["G"], assembly="GRCh36")
    with pytest.raises(ValueError, match="not lifted"):
        to_cpra(genome, ["1"], [1], ["A"], ["G"], chain_file=chain)
    with pytest.raises(TypeError):
        to_cpra(genome, ["1"], ["1"], ["A"], ["G"], assembly="GRCh37", chain_file=chain)
    with pytest.raises(ValueError, match="one row each"):
        to_cpra(genome, ["1", "1"], [1, 2], ["A"], ["G", "C"], assembly="GRCh37", chain_file=chain)


class _MemoryGenome:
    def __init__(self, assembly: str) -> None:
        self.assembly = assembly

    def fetch(self, chrom: str, start: int, end: int) -> str:
        return CONTIG_1[start:end]

    def digest(self) -> str:
        return "fixture"

    def length(self, chrom: str) -> int:
        return len(CONTIG_1)

    def bases(self, chrom: str, positions: npt.ArrayLike) -> npt.NDArray[np.uint8]:
        return np.frombuffer(CONTIG_1.encode("ascii"), dtype=np.uint8)[np.asarray(positions) - 1]


def test_an_in_memory_reader_must_declare_grch38() -> None:
    genome = _MemoryGenome("GRCh38")
    assert to_cpra(genome, ["1"], [1], ["A"], ["G"]).cpra.tolist() == ["1:1:G:A"]
    genome.assembly = "GRCh37"
    with pytest.raises(ValueError, match="target genome.*GRCh37.*GRCh38"):
        to_cpra(genome, ["1"], [1], ["A"], ["G"])
    del genome.assembly
    with pytest.raises(ValueError, match="target genome must declare GRCh38"):
        to_cpra(genome, ["1"], [1], ["A"], ["G"])


# --- Review round 1 (#518): labels, alleles before the lift, the one primary filter -------------


@pytest.fixture(scope="module")
def sex_genome(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ByteGenome]:
    path = write_byte_genome(
        tmp_path_factory.mktemp("sexgenome") / "t.bytes",
        [("1", [CONTIG_1]), ("X", [CONTIG_1]), ("MT", [CONTIG_1])],
        assembly="GRCh38",
        provenance={"source": "test_naming"},
    )
    with ByteGenome.open(path) as held:
        yield held


def test_every_spelling_of_the_mitochondrion_is_lifted_alike(
    sex_genome: ByteGenome, tmp_path: Path,
) -> None:
    """PLINK's numeric `26`, through a chain keyed `chrMT`, lifts as `MT` does."""
    chain_label, label = "chrMT", "26"
    chain = tmp_path / "mitochondrial.chain"
    chain.write_text(
        f"chain 1000 {chain_label} {SIZE} + 0 {SIZE} chrM {SIZE} + 0 {SIZE} 1\n{SIZE}\n\n",
        encoding="utf-8",
    )
    assert _lift(sex_genome, chain, label, 1, "A", "G") == ("ok", "MT:1:G:A", "G", "A", True)
    assert _lift(sex_genome, chain, label, 7, "AA", "A", "AA") == (
        "ok", "MT:4:CA:C", "CA", "C", False,
    )


def test_an_exact_mt_chain_key_takes_precedence(tmp_path: Path) -> None:
    from opengwasdb.build.liftover import LiftedRow, lift_batch

    label, target = "chrM", "1"
    chain = tmp_path / "both.chain"
    chain.write_text(
        f"chain 1000 chrM {SIZE} + 0 {SIZE} chr1 {SIZE} + 0 {SIZE} 1\n{SIZE}\n\n"
        f"chain 1000 chrMT {SIZE} + 0 {SIZE} chr2 {SIZE} + 0 {SIZE} 2\n{SIZE}\n\n",
        encoding="utf-8",
    )
    rows = [(label, 1, "A", "G"), (label, 1, "AG", "GT")]
    lifted = lift_batch(rows, from_build="hg19", to_build="hg38", chain_file=chain, sequence=None)
    assert lifted.rows == {row: LiftedRow(target, 1, row[2], row[3], "+") for row in rows}


def test_a_bad_allele_is_invalid_even_where_the_chain_has_no_locus(
    genome: ByteGenome, chain: Path
) -> None:
    a1, a2, ref = "A", "A", None
    # Contig 3 has no chain: the lift would drop the row, but the table's alleles are wrong
    # first, and `invalid_allele` is what says so.
    assert _lift(genome, chain, "3", 5, a1, a2, ref) == _none("invalid_allele")
