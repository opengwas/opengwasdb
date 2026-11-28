"""#519 / ADR 0109: the copies of a chromosome a sample carries, by position and sex.

The expected zones are GRCh38's pseudoautosomal boundaries as the GRC publishes them
(PAR1 X:10,001-2,781,479, PAR2 X:155,701,383-156,030,895; on Y, PAR1 Y:10,001-2,781,479 and
PAR2 Y:56,887,903-57,217,415), written here as literals, not read from the module.
"""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.variants.ploidy import PloidyError, Zone, span_zone, zones


@pytest.mark.parametrize(
    ("chromosome", "position", "zone"),
    [
        ("1", 1_000_000, Zone.DIPLOID),
        ("22", 50_000_000, Zone.DIPLOID),
        ("X", 10_001, Zone.DIPLOID),  # PAR1's first base
        ("X", 2_781_479, Zone.DIPLOID),  # PAR1's last base
        ("X", 2_781_480, Zone.X_HEMIZYGOUS),  # the first base after PAR1
        ("X", 10_000, Zone.X_HEMIZYGOUS),  # below PAR1: X-specific in GRCh38
        ("X", 30_000_000, Zone.X_HEMIZYGOUS),
        ("X", 155_701_382, Zone.X_HEMIZYGOUS),
        ("X", 155_701_383, Zone.DIPLOID),  # PAR2's first base
        ("X", 156_030_895, Zone.DIPLOID),
        ("X", 156_030_896, Zone.X_HEMIZYGOUS),
        ("Y", 2_781_480, Zone.Y_MALE),
        ("Y", 14_500_000, Zone.Y_MALE),
        ("Y", 56_887_902, Zone.Y_MALE),
        ("MT", 1, Zone.MT),
        ("MT", 16_569, Zone.MT),
    ],
)
def test_each_position_has_the_zone_grch38_gives_it(
    chromosome: str, position: int, zone: Zone
) -> None:
    assert zones(chromosome, np.array([position])).tolist() == [zone]


def test_zones_are_computed_for_a_run_of_positions_at_once() -> None:
    found = zones("X", np.array([5_000, 2_000_000, 3_000_000, 155_800_000]))
    expected = [Zone.X_HEMIZYGOUS, Zone.DIPLOID, Zone.X_HEMIZYGOUS, Zone.DIPLOID]
    assert found.tolist() == expected


@pytest.mark.parametrize("position", [10_001, 2_781_479, 56_887_903, 57_217_415])
def test_a_y_position_inside_a_par_is_refused_because_par_is_kept_on_x(position: int) -> None:
    with pytest.raises(PloidyError, match="kept on X"):
        zones("Y", np.array([position]))


@pytest.mark.parametrize("label", ["chrX", "23", "XY", "PAR1", "M", "HLA-A"])
def test_a_label_that_is_not_canonical_is_refused(label: str) -> None:
    with pytest.raises(PloidyError, match="canonical"):
        zones(label, np.array([1_000]))


@pytest.mark.parametrize(
    ("chromosome", "start", "end", "zone"),
    [
        ("X", 10_001, 2_781_479, Zone.DIPLOID),
        ("X", 2_781_480, 155_701_382, Zone.X_HEMIZYGOUS),
        ("X", 155_701_383, 156_030_895, Zone.DIPLOID),
        ("Y", 2_781_480, 56_887_902, Zone.Y_MALE),
        ("MT", 1, 16_569, Zone.MT),
        ("7", 1, 159_345_973, Zone.DIPLOID),
    ],
)
def test_a_span_inside_one_zone_has_that_zone(
    chromosome: str, start: int, end: int, zone: Zone
) -> None:
    assert span_zone(chromosome, start, end) is zone


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (2_000_000, 2_781_480),  # PAR1 into non-PAR, by one base
        (2_781_479, 3_000_000),
        (155_000_000, 155_701_383),  # non-PAR into PAR2
        (100_000, 156_000_000),  # all three
    ],
)
def test_a_span_across_a_par_boundary_is_refused(start: int, end: int) -> None:
    with pytest.raises(PloidyError, match="crosses a pseudoautosomal boundary"):
        span_zone("X", start, end)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (5_000, 3_000_000),  # both ends outside Y's PAR1 (10,001-2,781,479), spanning it
        (50_000_000, 58_000_000),  # both ends outside Y's PAR2 (56,887,903-57,217,415)
    ],
)
def test_a_y_span_across_a_y_par_is_refused(start: int, end: int) -> None:
    """A Y block whose ends lie outside Y's PARs but which spans one is refused, as a span
    across a PAR boundary on X is (#519 review c2)."""
    with pytest.raises(PloidyError, match="pseudoautosomal"):
        span_zone("Y", start, end)


def test_a_y_span_between_the_pars_is_y() -> None:
    assert span_zone("Y", 2_781_480, 56_887_902) is Zone.Y_MALE
