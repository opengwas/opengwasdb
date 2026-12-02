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


def test_grch38_is_oglquerys_align(genome: ByteGenome) -> None:
    got = to_cpra(genome, ["chr1", "1"], [1, 1], ["A", "C"], ["G", "T"])
    assert got.status.tolist() == ["ok", "allele_not_reference"]
    assert got.cpra.tolist() == ["1:1:G:A", None]
    assert got.effect_is_alt.tolist() == [True, None]


def test_a_lifted_snv_on_a_forward_block(genome: ByteGenome, chain: Path) -> None:
    # hg19 1:1 is GRCh38 1:1, a G: the effect allele A is ALT.
    assert _lift(genome, chain, "chr1", 1, "A", "G") == ("ok", "1:1:G:A", "G", "A", True)
    assert _lift(genome, chain, "1", 1, "G", "A") == ("ok", "1:1:G:A", "G", "A", False)


def test_a_lifted_snv_on_a_reverse_block_is_complemented(genome: ByteGenome, chain: Path) -> None:
    # hg19 2:22 is GRCh38 2:7 (an A); the source's T/C are the target's A/G, so a1=T is REF.
    assert _lift(genome, chain, "2", 22, "T", "C") == ("ok", "2:7:A:G", "A", "G", False)
    assert _lift(genome, chain, "2", 22, "C", "T") == ("ok", "2:7:A:G", "A", "G", True)


def test_a_lifted_snv_the_genome_does_not_carry_is_never_guessed(
    genome: ByteGenome, chain: Path
) -> None:
    # The lift's complement is the only one: the target holds an A at 2:7; A/G lifts to T/C.
    assert _lift(genome, chain, "2", 22, "A", "G") == _none("allele_not_reference")


def test_a_lifted_declared_reference_the_genome_contradicts(
    genome: ByteGenome, chain: Path
) -> None:
    """A lifted SNV whose declared REF GRCh38 does not carry, but whose other allele it
    does, is spelt as a Store keeps it (#540): REF taken from GRCh38, the effect allele
    signed for the resulting ALT. Where GRCh38 carries neither, and for a substitution
    whatever it carries, the row is `ref_mismatch`, which a Store drops."""
    # hg19 1:1 declares A; GRCh38 1:1 is G, the other allele: REF G, the effect allele A ALT.
    assert _lift(genome, chain, "1", 1, "A", "G", "A") == ("ok", "1:1:G:A", "G", "A", True)
    # hg19 2:22 declares C, projected G at 2:7, an A: REF A, the effect allele T (A) is REF.
    assert _lift(genome, chain, "2", 22, "T", "C", "C") == ("ok", "2:7:A:G", "A", "G", False)
    # GRCh38 1:1 is G: neither A nor C.
    assert _lift(genome, chain, "1", 1, "A", "C", "A") == _none("ref_mismatch")
    # hg19 2:21-22 GT/CT declaring GT projects to AC/AG at 2:7-8 (AG): its other allele is
    # GRCh38's, but only an SNV is spelt again (#540's ruling), so the substitution is not.
    assert _lift(genome, chain, "2", 21, "CT", "GT", "GT") == _none("ref_mismatch")


def test_a_lifted_substitution_is_placed_by_its_span(genome: ByteGenome, chain: Path) -> None:
    # hg19 2:21-22 is GRCh38 2:7-8 (AG): the source's CT/GT are AG/AC there, trimmed to G/C at 8.
    got = _lift(genome, chain, "2", 21, "CT", "GT", "CT")
    assert got == ("ok", "2:8:G:C", "G", "C", False)


def test_a_lifted_indel_on_a_forward_block(genome: ByteGenome, chain: Path) -> None:
    # `AA/A` at 1:7 declaring AA is `CA/C` at 1:4, as on GRCh38 itself.
    assert _lift(genome, chain, "1", 7, "AA", "A", "AA") == ("ok", "1:4:CA:C", "CA", "C", False)
    assert _lift(genome, chain, "1", 8, "AA", "A", "A") == ("ok", "1:4:C:CA", "C", "CA", True)


def test_a_lifted_indel_on_a_reverse_block(genome: ByteGenome, chain: Path) -> None:
    # The source's `AA/A` at 2:17 is the target's `TT` at 2:11-12 deleted a T, re-anchored on the
    # C at 2:10: `CTT/CT`, which shifts left no further than `CT/C` at 2:10.
    assert _lift(genome, chain, "2", 17, "AA", "A", "AA") == ("ok", "2:10:CT:C", "CT", "C", False)
    # The insertion: its REF is the one A at 2:17, the target's T at 2:12, re-anchored on 2:11
    # and shifted left to `C/CT` at 2:10; the effect allele `AA` is ALT.
    assert _lift(genome, chain, "2", 17, "AA", "A", "A") == ("ok", "2:10:C:CT", "C", "CT", True)


def test_a_row_the_chain_places_nowhere_is_lift_failed(genome: ByteGenome, chain: Path) -> None:
    assert _lift(genome, chain, "3", 5, "A", "C") == _none(LIFT_FAILED)  # no chain for chr3
    assert _lift(genome, chain, "1", 29, "A", "C") == _none(LIFT_FAILED)  # past the block
    assert _lift(genome, chain, "1", 0, "A", "C") == _none(LIFT_FAILED)
    # An indel across the block's end is placed nowhere, never by its first base.
    assert _lift(genome, chain, "1", 28, "TA", "T", "TA") == _none(LIFT_FAILED)


def test_a_row_the_chain_puts_on_an_alt_contig_is_lift_failed(
    genome: ByteGenome, chain: Path
) -> None:
    assert _lift(genome, chain, "4", 5, "A", "C") == _none(LIFT_FAILED)
    assert _lift(genome, chain, "4", 5, "AA", "A", "AA") == _none(LIFT_FAILED)


def test_the_statuses_ogquery_gives_before_a_lift_are_kept(genome: ByteGenome, chain: Path) -> None:
    assert _lift(genome, chain, "chrUn", 5, "A", "C") == _none("contig_not_primary")
    assert _lift(genome, chain, "1", 5, "A", "N") == _none("invalid_allele")
    assert _lift(genome, chain, "1", 5, "A", "A") == _none("invalid_allele")
    assert _lift(genome, chain, "1", 7, "AA", "A", "T") == _none("invalid_allele")
    assert _lift(genome, chain, "1", 7, "AA", "A") == _none("indel_unresolved")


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
    assert all(counts[s] == 1 for s in STATUSES if s != "off_sequence")
    assert counts["off_sequence"] == 0


def test_assemblies(genome: ByteGenome, chain: Path) -> None:
    with pytest.raises(UnsupportedAssembly):
        to_cpra(genome, ["1"], [1], ["A"], ["G"], assembly="GRCh36")
    with pytest.raises(ValueError, match="not lifted"):
        to_cpra(genome, ["1"], [1], ["A"], ["G"], chain_file=chain)
    with pytest.raises(TypeError):
        to_cpra(genome, ["1"], ["1"], ["A"], ["G"], assembly="GRCh37", chain_file=chain)
    with pytest.raises(ValueError, match="one row each"):
        to_cpra(genome, ["1", "1"], [1, 2], ["A"], ["G", "C"], assembly="GRCh37", chain_file=chain)


@pytest.mark.parametrize("assembly", ["GRCh38", "GRCh37"])
def test_the_library_refuses_a_grch37_target_before_alignment_or_lift(
    tmp_path: Path, assembly: str,
) -> None:
    path = write_byte_genome(
        tmp_path / "grch37.bytes", [("1", [CONTIG_1])], assembly="GRCh37", provenance={},
    )
    chain_file = tmp_path / "absent.chain" if assembly == "GRCh37" else None
    with ByteGenome.open(path) as genome:
        assert genome.fetch("1", 0, 1) == "G"  # would otherwise yield an ok CPRA
        with pytest.raises(ValueError, match="target genome.*GRCh37.*GRCh38"):
            to_cpra(genome, ["1"], [1], ["A"], ["G"], assembly=assembly, chain_file=chain_file)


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

SEX_CONTIGS = ("X", "MT")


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


@pytest.fixture(scope="module")
def sex_chain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """UCSC's names: hg19 chrX and chrM are GRCh38 chrX and chrM, forward, identity."""
    path = tmp_path_factory.mktemp("sexchain") / "t.chain"
    path.write_text(
        f"chain 1000 chrX {SIZE} + 0 {SIZE} chrX {SIZE} + 0 {SIZE} 1\n{SIZE}\n\n"
        f"chain 1000 chrM {SIZE} + 0 {SIZE} chrM {SIZE} + 0 {SIZE} 2\n{SIZE}\n\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("label", ["X", "23", "x", "chrX", "chrx", "CHRX"])
def test_every_spelling_of_x_is_lifted_alike(
    sex_genome: ByteGenome, sex_chain: Path, label: str
) -> None:
    assert _lift(sex_genome, sex_chain, label, 1, "A", "G") == ("ok", "X:1:G:A", "G", "A", True)
    assert _lift(sex_genome, sex_chain, label, 7, "AA", "A", "AA")[0] == "ok"


@pytest.mark.parametrize("chain_label", ["chrM", "chrMT"])
@pytest.mark.parametrize("label", ["MT", "M", "chrM", "chrMT", "mt", "26"])
def test_every_spelling_of_the_mitochondrion_is_lifted_alike(
    sex_genome: ByteGenome, tmp_path: Path, chain_label: str, label: str,
) -> None:
    chain = tmp_path / "mitochondrial.chain"
    chain.write_text(
        f"chain 1000 {chain_label} {SIZE} + 0 {SIZE} chrM {SIZE} + 0 {SIZE} 1\n{SIZE}\n\n",
        encoding="utf-8",
    )
    assert _lift(sex_genome, chain, label, 1, "A", "G") == ("ok", "MT:1:G:A", "G", "A", True)
    assert _lift(sex_genome, chain, label, 7, "AA", "A", "AA") == (
        "ok", "MT:4:CA:C", "CA", "C", False,
    )


@pytest.mark.parametrize(("label", "target"), [("chrMT", "2"), ("chrM", "1")])
def test_an_exact_mt_chain_key_takes_precedence(tmp_path: Path, label: str, target: str) -> None:
    from opengwasdb.build.liftover import LiftedRow, lift_batch

    chain = tmp_path / "both.chain"
    chain.write_text(
        f"chain 1000 chrM {SIZE} + 0 {SIZE} chr1 {SIZE} + 0 {SIZE} 1\n{SIZE}\n\n"
        f"chain 1000 chrMT {SIZE} + 0 {SIZE} chr2 {SIZE} + 0 {SIZE} 2\n{SIZE}\n\n",
        encoding="utf-8",
    )
    rows = [(label, 1, "A", "G"), (label, 1, "AG", "GT")]
    lifted = lift_batch(rows, from_build="hg19", to_build="hg38", chain_file=chain, sequence=None)
    assert lifted.rows == {row: LiftedRow(target, 1, row[2], row[3], "+") for row in rows}


@pytest.mark.parametrize("label", ["23", "chr23", "X"])
@pytest.mark.parametrize(("ref", "alt"), [("A", "G"), ("AG", "GT")], ids=["point", "span"])
def test_x_aliases_prefer_the_canonical_key_in_a_dual_key_chain(
    tmp_path: Path, label: str, ref: str, alt: str,
) -> None:
    from opengwasdb.build.liftover import LiftedRow, lift_batch

    # The two keys cover the same source interval with different targets and offsets.
    path = tmp_path / "x-alias.chain"
    path.write_text(
        "chain 100 chr23 12 + 0 12 chr1 24 + 12 24 1\n12\n\n"
        "chain 100 chrX 12 + 0 12 chrX 24 + 5 17 2\n12\n\n",
        encoding="utf-8",
    )
    row = (label, 2, ref, alt)
    lifted = lift_batch([row], from_build="hg19", to_build="hg38", chain_file=path, sequence=None)
    assert (lifted.attempts, lifted.failures) == (1, 0)
    assert lifted.rows[row] == LiftedRow("X", 7, ref, alt, "+")


@pytest.mark.parametrize(
    ("a1", "a2", "ref"),
    [("A", "A", None), ("a", "A", None), ("A", "N", None), ("", "A", None), ("A", "-", None),
     ("A", "C", "T"), ("AA", "A", "T"), ("AA", "AA", None)],
)
def test_a_bad_allele_is_invalid_even_where_the_chain_has_no_locus(
    genome: ByteGenome, chain: Path, a1: str, a2: str, ref: str | None
) -> None:
    # Contig 3 has no chain: the lift would drop the row, but the table's alleles are wrong
    # first, and `invalid_allele` is what says so.
    assert _lift(genome, chain, "3", 5, a1, a2, ref) == _none("invalid_allele")


def test_a_good_row_at_the_same_unmapped_locus_is_lift_failed(
    genome: ByteGenome, chain: Path
) -> None:
    assert _lift(genome, chain, "3", 5, "A", "C") == _none(LIFT_FAILED)
    assert _lift(genome, chain, "3", 5, "AA", "A", "AA") == _none(LIFT_FAILED)


def test_the_library_refuses_a_cli_missing_token_as_a_declared_reference(
    genome: ByteGenome,
) -> None:
    # `.` and `NA` are the CLI's spelling of "no REF"; the library takes None or "" only.
    for token in (".", "NA"):
        got = to_cpra(genome, ["1"], [1], ["A"], ["G"], [token])
        assert got.status.tolist() == ["invalid_allele"]
    assert to_cpra(genome, ["1"], [1], ["A"], ["G"], [""]).status.tolist() == ["ok"]
    assert to_cpra(genome, ["1"], [1], ["A"], ["G"], [None]).status.tolist() == ["ok"]


def test_the_lifted_target_filter_is_the_one_routing_uses() -> None:
    from opengwasdb.build.liftover import LiftedRow, off_primary_keys
    from opengwasdb.variants.routing import lift

    rows = {
        "a": LiftedRow("1", 5, "A", "C", "+"),
        "b": LiftedRow("11_KI270927v1_alt", 5, "A", "C", "+"),
        "c": LiftedRow("X", 5, "A", "C", "+"),
    }
    assert off_primary_keys(rows) == ["b"]
    assert list(lift.split_lifted(rows).away) == off_primary_keys(rows)


def test_the_package_exports_to_cpra() -> None:
    from opengwasdb.variants import to_cpra as exported
    from opengwasdb.variants.naming import to_cpra as owner

    assert exported is owner
