"""Liftover loss classes against a tiny chain and reference (opengwas/ogld#93)."""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fasta_genome import fasta_genome
from ogquery.genome import ByteGenome
from ogquery.ld.store import CpraVariants

from opengwasdb.ld.build.importing.lift import (
    Lifted,
    SourceVariant,
    _alt_frequency,
    drop_displaced,
    far_distance,
    lift_variants,
    variant_chromosomes,
)
from opengwasdb.ld.format import NEAR_BP

FIXTURE = Path(__file__).parent / "data" / "panukb"


def tiny() -> ByteGenome:
    """`tiny.fa`, A at every base of chr22's 200, as the Byte Genome the import reads."""
    return ByteGenome.open(fasta_genome(FIXTURE / "tiny.fa"))


def lifted(source: list[int], target: list[int]) -> Lifted:
    positions = np.array(target, dtype=np.int64)
    count = len(positions)
    return Lifted(
        CpraVariants(
            np.array(["1"] * count),
            positions,
            np.array([f"1:{position}:A:C" for position in positions]),
            np.array(["A"] * count),
            np.array(["C"] * count),
            np.full(count, 0.25),
        ),
        np.arange(count, dtype=np.int64),
        np.array(source, dtype=np.int64),
        np.ones(count, dtype=np.int64),
        np.zeros(count, dtype=bool),
    )


def test_displaced_segment_is_dropped_to_reach_target() -> None:
    table = lifted(
        [1, 500_000, 1_000_000, 11_000_100, 11_000_200, 12_000_000],
        [1, 500_000, 1_000_000, 2_000_000, 2_000_100, 12_000_000],
    )
    assert far_distance(table.source_position, table.variants.position) < NEAR_BP
    kept, dropped = drop_displaced("1", table, target=8_000_000, cap=10_000)
    assert dropped == 2
    assert kept.index.tolist() == [0, 1, 2, 5]
    assert kept.source_position.tolist() == [1, 500_000, 1_000_000, 12_000_000]
    assert far_distance(kept.source_position, kept.variants.position) >= 8_000_000


def test_lift_reference_mismatch_unmapped_and_collision_are_counted() -> None:
    rows = [
        SourceVariant(0, "22", 1, "A", "C", 0.25),
        SourceVariant(1, "22", 2, "A", "G", 0.1),
        SourceVariant(2, "22", 2, "A", "G", 0.2),
        SourceVariant(3, "22", 80, "A", "G", 0.1),  # chain gap
        SourceVariant(4, "22", 101, "A", "C", 0.1),  # reverse REF = T, not A
        SourceVariant(5, "22", 102, "T", "G", 0.1),  # reverse REF = A
    ]
    table, losses = lift_variants(rows, FIXTURE / "tiny.chain", tiny())
    assert len(table) == 2
    assert losses == {
        "liftover_identity_collision": 2,
        "lift_unmapped": 1,
        "lift_reference_mismatch": 1,
    }
    # Keyed by CPRA, REF first: the reverse-strand row's REF T reads A on GRCh38's strand.
    assert table.cpra.tolist() == ["22:1:A:C", "22:59:A:C"]
    # r and AF are for ALT as published (#462): a 0.2.0 import keyed these by A1 = A, the REF,
    # negated r (sign −1) and stored 1 − AF; a CPRA import negates nothing.
    assert table.sign.tolist() == [1, 1]
    assert table.negative_strand.tolist() == [False, True]
    assert table.index.tolist() == [0, 5]
    assert table.source_position.tolist() == [1, 102]
    assert table.variants.position.tolist() == [1, 59]
    assert table.variants.alt_frequency.tolist() == [0.25, 0.1]


def test_a_deletion_lifts_by_its_span_and_is_keyed_reference_first_and_left_aligned() -> None:
    # #462's defect case: a deletion a 0.2.0 import keyed as the sorted `22:1:A:AA`, the insertion's
    # spelling too. Lifted by its whole REF span and normalised against the genome, it is the CPRA
    # `22:1:AA:A`: REF first, and shifted left through the run of A's to the contig's start.
    rows = [SourceVariant(0, "22", 10, "AA", "A", 0.3), SourceVariant(1, "22", 20, "A", "AC", 0.2)]
    table, losses = lift_variants(rows, FIXTURE / "tiny.chain", tiny())
    assert losses == {"liftover_identity_collision": 0}
    assert table.cpra.tolist() == ["22:1:AA:A", "22:20:A:AC"]
    assert table.sign.tolist() == [1, 1]
    assert table.variants.alt_frequency.tolist() == [0.3, 0.2]


def test_a_deletion_whose_span_crosses_a_chain_gap_is_unmapped() -> None:
    # The REF span 49–50 ends at the first block's last base, and 50–51 crosses into the gap.
    rows = [SourceVariant(0, "22", 50, "AA", "A", 0.3)]
    table, losses = lift_variants(rows, FIXTURE / "tiny.chain", tiny())
    assert len(table) == 0
    assert losses["lift_unmapped"] == 1


def test_tsv_liftover_input_streams_one_chromosome_before_later_bad_row(tmp_path) -> None:
    tsv = tmp_path / "variants.tsv"
    tsv.write_text(
        'locus\talleles\tAF\tidx\n1:1\t["A","C"]\t0.1\t0\n'
        '2:1\t["A","C"]\t0.2\t1\nY:1\t["A","C"]\t0.1\t2\n'
    )
    chromosomes = variant_chromosomes(tsv)
    name, rows = next(chromosomes)
    assert name == "1"
    assert rows == [SourceVariant(0, "1", 1, "A", "C", 0.1)]
    with pytest.raises(ValueError, match="unsupported chromosome Y"):
        next(chromosomes)


def test_complete_chromosome_loses_nothing() -> None:
    table = lifted([1, 2_000_000, 12_000_000], [1, 2_000_000, 12_000_000])
    assert far_distance(table.source_position, table.variants.position) >= 8_000_000
    kept, dropped = drop_displaced("1", table, target=8_000_000, cap=10_000)
    assert dropped == 0
    assert kept.index.tolist() == table.index.tolist()
    np.testing.assert_array_equal(kept.source_position, table.source_position)
    np.testing.assert_array_equal(kept.variants.position, table.variants.position)


def test_displaced_segment_over_cap_is_refused_with_its_spans() -> None:
    table = lifted(
        [1, 500_000, 1_000_000, 11_000_100, 11_000_200, 12_000_000],
        [1, 500_000, 1_000_000, 2_000_000, 2_000_100, 12_000_000],
    )
    assert far_distance(table.source_position, table.variants.position) < NEAR_BP
    with pytest.raises(ValueError, match="displaced segment") as refusal:
        drop_displaced("1", table, target=8_000_000, cap=1)
    message = str(refusal.value)
    assert "chromosome 1" in message
    assert "GRCh37 11000100-11000200" in message
    assert "GRCh38 2000000-2000100" in message
    assert "target 8000000" in message


def test_a_real_near_band_hole_keeps_the_near_band_refusal() -> None:
    table = lifted(
        [1, 500_000, 1_000_000, 11_000_100, 11_000_200, 12_000_000],
        [1, 500_000, 1_000_000, 2_000_000, 2_000_100, 12_000_000],
    )
    assert far_distance(table.source_position, table.variants.position) <= NEAR_BP
    with pytest.raises(ValueError, match="chromosome 1: liftover leaves holes in the Near Band"):
        drop_displaced("1", table, target=8_000_000, cap=0)


def test_a_short_radius_with_a_complete_near_band_names_the_radius_and_target() -> None:
    table = lifted([1, 500_000, 16_000_000, 16_000_100], [1, 500_000, 6_000_000, 6_000_100])
    reached = far_distance(table.source_position, table.variants.position)
    assert NEAR_BP < reached < 8_000_000
    with pytest.raises(ValueError, match="short of target") as refusal:
        drop_displaced("1", table, target=8_000_000, cap=0)
    message = str(refusal.value)
    assert "Near Band" not in message
    assert f"chromosome 1: liftover reaches a complete radius of {reached}" in message
    assert "target 8000000" in message


def test_a_radius_of_exactly_the_near_band_is_a_complete_near_band_short_of_target() -> None:
    # The first pair outside the source band is 3,000,001 apart: far_bp is inclusive.
    table = lifted([1, 10_000_002], [1, 3_000_002])
    assert far_distance(table.source_position, table.variants.position) == NEAR_BP
    with pytest.raises(ValueError, match="short of target") as refusal:
        drop_displaced("1", table, target=8_000_000, cap=0)
    assert f"complete radius of {NEAR_BP}," in str(refusal.value)
    assert "Near Band" not in str(refusal.value)


def test_equal_segments_tie_drops_the_one_with_the_lowest_grch37_position() -> None:
    table = lifted([1, 500_000, 11_000_100, 11_000_200], [1, 500_000, 2_000_000, 2_000_100])
    assert far_distance(table.source_position, table.variants.position) < NEAR_BP
    first, dropped = drop_displaced("1", table, target=8_000_000, cap=10_000)
    again, _ = drop_displaced("1", table, target=8_000_000, cap=10_000)
    assert dropped == 2
    assert first.index.tolist() == again.index.tolist() == [2, 3]


def test_complete_radius_uses_lifted_not_source_distances() -> None:
    # Target distance 9,000,001 joins a pair outside the published source band.
    assert far_distance(np.array([1, 10_000_002]), np.array([1, 9_000_002])) == 9_000_000


def test_tiny_alt_frequency_is_kept() -> None:
    rows = [SourceVariant(0, "22", 1, "A", "C", 4.6625e-09)]
    table, losses = lift_variants(rows, FIXTURE / "tiny.chain", tiny())
    assert losses.get("invalid_frequency", 0) == 0
    assert table.cpra.tolist() == ["22:1:A:C"]
    assert np.float32(table.variants.alt_frequency[0]) == np.float32(4.6625e-09)


def test_an_alt_frequency_rounding_to_one_in_float32_is_dropped() -> None:
    assert np.float32(1 - 4.6625e-09) == 1.0
    rows = [SourceVariant(0, "22", 1, "AA", "A", 1 - 4.6625e-09)]
    table, losses = lift_variants(rows, FIXTURE / "tiny.chain", tiny())
    assert len(table) == 0
    assert losses.get("invalid_frequency", 0) == 1


@pytest.mark.parametrize("af", [float("nan"), 0.0, 1.0, -0.1])
def test_regression_guard_unusable_frequency_is_still_invalid(af: float) -> None:
    rows = [SourceVariant(0, "22", 1, "A", "C", af)]
    table, losses = lift_variants(rows, FIXTURE / "tiny.chain", tiny())
    assert len(table) == 0
    assert losses["invalid_frequency"] == 1


def test_out_of_range_float64_is_refused_before_the_cast_without_a_warning() -> None:
    # float32(1e300) overflows with a RuntimeWarning; the float64 range check must refuse it first.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _alt_frequency(1e300) == "invalid_frequency"


# ------------------------------------------------------------------ chrX (#519, ADR 0109)


def x_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """A chain lifting GRCh37 chrX:2,699,501-2,699,600 to GRCh38 chrX:2,781,451-2,781,550, which
    straddles GRCh38's PAR1 end (2,781,479), and a chrX of A's to check alleles against."""
    chain = tmp_path / "x.chain"
    chain.write_text(
        "chain 100 chrX 155270560 + 2699500 2699600 chrX 156040895 + 2781450 2781550 1\n100\n\n"
    )
    fasta = tmp_path / "x.fa"
    line = "A" * 60
    fasta.write_text(">chrX\n" + "\n".join([line] * (2_781_600 // 60 + 1)) + "\n")
    return chain, fasta


def test_an_x_variant_lifts_and_one_lifted_into_a_par_is_lost(tmp_path) -> None:
    """Pan-UKB published non-PAR X only (GRCh37 X:2,699,528-154,930,725); a variant lifting into a
    GRCh38 PAR would put a hemizygous r on a diploid PAR variant, so it is lost, counted."""
    rows = [
        SourceVariant(0, "X", 2_699_510, "A", "C", 0.2),  # -> 2,781,460, inside PAR1
        SourceVariant(1, "X", 2_699_590, "A", "G", 0.3),  # -> 2,781,540, non-PAR
    ]
    chain, fasta = x_inputs(tmp_path)
    table, losses = lift_variants(rows, chain, ByteGenome.open(fasta_genome(fasta)))
    assert table.cpra.tolist() == ["X:2781540:A:G"]
    assert losses["liftover_into_par"] == 1


def test_an_x_row_of_the_variant_table_is_read() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as where:
        tsv = Path(where) / "variants.tsv"
        tsv.write_text('locus\talleles\tAF\tidx\nX:2699590\t["A","G"]\t0.3\t0\n')
        name, rows = next(variant_chromosomes(tsv))
    assert name == "X" and rows == [SourceVariant(0, "X", 2_699_590, "A", "G", 0.3)]


def test_an_import_holding_x_records_its_ploidy_and_the_producer_s_coding() -> None:
    from opengwasdb.ld.build.importing.run import import_variant_filters

    autosomes = import_variant_filters(["21", "22"])
    assert autosomes["autosomes_only"] is True and "ploidy" not in autosomes
    with_x: dict[str, Any] = dict(import_variant_filters(["22", "X"]))
    assert with_x["autosomes_only"] is False
    ploidy = with_x["ploidy"]
    assert ploidy["chromosomes"] == ["X"]
    assert ploidy["male_x_coding"] == "0/2"
    assert ploidy["males"] is None and ploidy["females"] is None, "Pan-UKB publishes no split"
    assert "compute_ld_matrix.py" in ploidy["male_x_coding_evidence"]


def test_a_position_two_chains_place_is_an_ambiguous_named_loss(tmp_path: Path) -> None:
    # ADR 0101: an ambiguous mapping is a named loss, never the highest-scoring chain's. Two
    # chains place GRCh37 chr22:1-50, one onto 1-50 and one onto 101-150 of a contig of A's.
    chain = tmp_path / "two.chain"
    chain.write_text(
        "chain 100 chr22 200 + 0 50 chr22 200 + 0 50 1\n50\n\n"
        "chain 90 chr22 200 + 0 50 chr22 200 + 100 150 2\n50\n\n"
    )
    rows = [
        SourceVariant(0, "22", 10, "A", "C", 0.2),
        SourceVariant(1, "22", 20, "AA", "A", 0.3),
    ]
    table, losses = lift_variants(rows, chain, tiny())
    assert len(table) == 0
    assert losses["liftover_ambiguous"] == 2
