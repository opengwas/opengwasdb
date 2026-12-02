"""The build side of the format: how r is quantised, and the floors and t_far that decide which
pairs a store keeps (`docs/spec/ld-store.md` §3).

Every expected value is independent of the code under test. They are literals from the
spec's tables (`docs/spec/ld-store.md` §3) and from the walkthroughs of
`proto/1-ld-store-layout@65f94ca:prototypes/answer-semantics.html`, which computed them in
JavaScript. None is recomputed the way `opengwasdb.ld.format` computes it. Hypothesis holds the
properties: the round-trip bound, and that no pair the builder skips could reach the floor.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import opengwasdb.ld.format as fmt

# r in the closed interval the format stores.
R = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)
# t_far's range for any panel the formula admits: the 0.001 floor up to just below 1.
T = st.floats(min_value=0.001, max_value=0.999, allow_nan=False)


# ------------------------------------------------------------------ §3 quantisation


def test_the_step_and_the_error_bound_are_the_store_s_own() -> None:
    # The issue's table: max error in r 2.4×10⁻⁴ at × 2047.
    encoding = fmt.REncoding(2047)
    assert encoding.step == 1 / 2047
    assert encoding.max_error == 1 / (2 * 2047)
    assert pytest.approx(2.44e-4, rel=5e-3) == encoding.max_error  # printed to 3 figures


#: (scale, r, code): r = ±1 is exact, and a tie rounds half to even.
QUANTISED = [
    (511, 1.0, 511),
    (511, -1.0, -511),
    (511, 0.0, 0),
    # 0.5 × 511 is exactly 255.5: half to even gives 256, as at every odd scale.
    (511, 0.5, 256),
    (511, -0.5, -256),
    (2047, 1.0, 2047),
    (2047, 0.5, 1024),
    (32767, 1.0, 32767),
    (32767, -1.0, -32767),
    (32767, 0.5, 16384),
]


def test_quantise_literals() -> None:
    for scale, r, code in QUANTISED:
        out = fmt.REncoding(scale).quantise(r)
        assert out.dtype == np.dtype("int16")
        assert int(out) == code, (scale, r)


def test_a_value_that_is_not_a_correlation_is_refused_not_clamped() -> None:
    for r in (math.nan, math.inf, -math.inf, 1.001, -1.5):
        with pytest.raises(ValueError, match="not a correlation"):
            fmt.REncoding(511).quantise(np.array([0.1, r]))


@given(r=R)
def test_round_trip_is_within_half_the_store_s_step(r: float) -> None:
    encoding = fmt.REncoding(511)
    back = float(encoding.dequantise(encoding.quantise(r)))
    assert abs(back - r) <= 1 / (2 * 511) * (1 + 1e-9)


# ------------------------------------------------------------------ §3 t_far and its floor

# (n, k, the store's scale, t_far as the spec's §3 table prints it, far code floor, code of a
# pair at exactly t_far, whether that pair is stored, the true r² cut). From docs/spec/ld-store.md
# §3, each panel at its own scale (ADR 0090), on the samples each build keeps: the unrelated ones
# (ADR 0088, decision 11), EUR 665, AFR 608, EAS 724, SAS 672, AMR 341. The Test Panel keeps all
# 771 EUR members (owner's ruling), so the Test Store's rows are its own. The values were computed
# in 50-digit decimal arithmetic, outside ogld.
T_FAR_TABLE = [
    ("UK Biobank EUR (Pan-UKB)", 420542, 15, 2047, 0.001, 65, 65, True, 0.0009929),
    ("HGDP+1kGP EUR", 665, 0, 511, 0.0313855, 91, 91, True, 0.0313657),
    ("HGDP+1kGP EUR", 665, 10, 511, 0.0318654, 92, 91, False, 0.0320627),
    ("HGDP+1kGP AFR", 608, 0, 511, 0.0343328, 95, 95, True, 0.0341997),
    ("HGDP+1kGP AFR", 608, 10, 511, 0.0349079, 96, 95, False, 0.0349273),
    ("HGDP+1kGP EAS", 724, 0, 511, 0.0288243, 87, 87, True, 0.0286543),
    ("HGDP+1kGP EAS", 724, 10, 511, 0.0292286, 88, 87, False, 0.0293207),
    ("HGDP+1kGP SAS", 672, 0, 511, 0.0310581, 91, 90, False, 0.0313657),
    ("HGDP+1kGP SAS", 672, 10, 511, 0.0315280, 91, 91, True, 0.0313657),
    ("HGDP+1kGP AMR", 341, 0, 511, 0.0612941, 127, 127, True, 0.0612829),
    ("HGDP+1kGP AMR", 341, 10, 511, 0.0631515, 129, 128, False, 0.0632360),
    ("the Test Store (n = 771)", 771, 10, 511, 0.0274211, 85, 85, True, 0.0273446),
]


def test_t_far_and_its_floor_match_the_spec_table() -> None:
    for panel, n, k, scale, printed, floor, exact_code, stored, cut in T_FAR_TABLE:
        encoding = fmt.REncoding(scale)
        tf = fmt.t_far(n, k)
        assert tf == pytest.approx(printed, abs=5e-8), panel
        assert encoding.far_code_floor(tf) == floor, panel
        exact = int(encoding.quantise(math.sqrt(tf)))
        assert exact == exact_code, panel
        assert (exact >= floor) is stored, panel
        # A true r² past the cut quantises to the floor; short of it, one code below. The cut is
        # printed to 7 places, so 1×10⁻⁷ either side is clear of it.
        assert int(encoding.quantise(math.sqrt(cut + 1e-7))) >= floor, panel
        assert int(encoding.quantise(math.sqrt(cut - 1e-7))) < floor, panel


# The floors at × 32767, the one scale before ogld#16: the floor is the encoding's, so one t_far
# gives each scale its own. 5850 is what the real EUR chr22 build at × 32767 records (ld-store §6);
# the rows at 771, 816 and 345 are ld-store §3's former table, on all of each panel's v2 members.
WIDEST_FLOORS = [
    (49766, 10, 1037),
    (665, 10, 5850),
    (771, 0, 5391),
    (771, 10, 5426),
    (816, 10, 5273),
    (345, 0, 8066),
]


def test_the_floor_at_the_widest_scale_is_the_former_table_s() -> None:
    for n, k, floor in WIDEST_FLOORS:
        assert fmt.REncoding(32767).far_code_floor(fmt.t_far(n, k)) == floor, (n, k)


def test_a_panel_too_small_for_t_far_below_one_is_refused() -> None:
    # §12 provenance.threshold: n − k − 1 > q, so t_far < 1; and k counts covariates, so k ≥ 0.
    for n, k in [(21, 0), (771, -1)]:
        with pytest.raises(ValueError, match="n"):
            fmt.t_far(n, k)


def test_far_code_floor_refuses_a_value_that_is_not_an_r_squared() -> None:
    with pytest.raises(ValueError, match="r²"):
        fmt.REncoding(511).far_code_floor(-0.1)


@given(r=R, t=T)
def test_every_r_whose_code_reaches_the_floor_is_above_least_r(r: float, t: float) -> None:
    # The builder judges only |r| ≥ least_r(floor): no pair it skips could have reached it.
    encoding = fmt.REncoding(511)
    floor = encoding.far_code_floor(t)
    if abs(int(encoding.quantise(r))) >= floor:
        assert abs(r) >= encoding.least_r(floor)
