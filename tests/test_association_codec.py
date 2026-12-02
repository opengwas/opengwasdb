"""What a component stores of a batch of associations, and how it encodes them (#350)."""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.admission import NotAdmitted
from opengwasdb.encoding import association_codec
from opengwasdb.encoding.association_codec import (
    AssociationCodec,
    CellValues,
    Placement,
    storable,
)
from opengwasdb.encoding.codec import (
    SeExceptionBuilder,
    SeOutOfRange,
    StoreCodec,
)
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.model.analyses import Analysis, with_se_out_of_range
from opengwasdb.store_reader.encoding.codec import se_from_log
from opengwasdb.store_reader.encoding.plan import (
    EafEncoding,
    SeEncoding,
    StoreEncoding,
    ZEncoding,
)


def _f32(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


# ── storable: Admission's guarantee, asserted ────────────────────────────────

#: float16 NaNs other than `np.nan`'s 0x7e00: a payload, a sign and a signalling NaN.
ODD_MARKERS = {"payload": 0x7E01, "negative": 0xFE00, "signalling": 0x7C01}


def test_a_missing_marker_other_than_the_canonical_nan_is_refused() -> None:
    """A negative float16 NaN in SE is refused, not stored as missing (one case
    of every odd marker, plane and dtype the rule covers)."""
    plane, bits, dtype = "se", ODD_MARKERS["negative"], np.float16
    """Spec §15: a float plane's missing marker is `np.nan`'s NaN, and a builder
    rejects any other. A decoded `float16` plane carries a payload into
    `float32`, and a `float16` plane would store it again as itself."""
    from opengwasdb.store_reader.associations import non_canonical

    z = np.array([1.0, np.nan], dtype=dtype)
    se = np.array([0.1, np.nan], dtype=dtype)
    {"z": z, "se": se}[plane][1] = np.array([bits], np.uint16).view(np.float16)[0]
    # Fixture first: the cell is missing in both planes, and its marker is odd.
    assert np.isnan(z[1]) and np.isnan(se[1])
    assert non_canonical({"z": z, "se": se}[plane]).tolist() == [False, True]
    with pytest.raises(
        NotAdmitted,
        match=r"complete-x: .*a missing marker other than the canonical NaN: 1\); first .* "
        r"at \(1,\)",
    ):
        storable(CellValues(z, se), 0, 1, where="complete-x", phenotype_sd=PhenotypeSd.APPLIED)


def test_a_batch_wider_than_one_window_is_judged_window_by_window(monkeypatch) -> None:
    monkeypatch.setattr(association_codec, "_WINDOW", 4)
    z = np.ones((6, 2), dtype=np.float32)
    se = np.full((6, 2), 0.5, dtype=np.float32)
    se[5, 0] = np.inf
    kept = storable(CellValues(z, se), np.arange(2), 2, where="x", phenotype_sd=PhenotypeSd.APPLIED)
    assert kept.se_out_of_range.tolist() == [1, 0]
    z[4, 1] = np.nan
    with pytest.raises(NotAdmitted, match=r"from index 4 of the batch's first axis.*at \(0, 1\)"):
        storable(CellValues(z, se), np.arange(2), 2, where="x", phenotype_sd=PhenotypeSd.APPLIED)


# ── AssociationCodec: one encode, in the order the planes allow ──────────────

_RESIDUAL = StoreEncoding(
    z=ZEncoding("int16_fixed", scale=1024),
    se=SeEncoding("int8_residual", residual_range=0.5),
    eaf=EafEncoding("int8_residual", residual_range=0.5),
)
_N_VARIANTS, _N_ANALYSES = 10_000, 4


def test_a_frequency_the_plan_has_no_plane_for_is_refused() -> None:
    plan = StoreEncoding(z=_RESIDUAL.z, se=SeEncoding("float16"))
    cells = CellValues(_f32(1.0), _f32(0.1), eaf=_f32(0.3))
    at = Placement.pairs(np.array([0]), np.array([0]), _N_ANALYSES)
    with pytest.raises(ValueError, match="x: 1 cell"):
        AssociationCodec(plan).encode(cells, at, where="x")
    assert (
        AssociationCodec(plan).encode(CellValues(_f32(1.0), _f32(0.1)), at, where="x").eaf is None
    )


def test_the_exact_rule_predicts_from_the_frequency_decode_se_reads() -> None:
    """`decode_se` narrows the EAF to `float32` before predicting, so the exact rule
    must predict from that same value (issue #301). Given a `float64` frequency that
    is not a `float32`, a carried cell built on the narrowed prediction decodes to
    its value bit for bit and keeps its code. Predicted from the value as given, the
    cell looks drifted and is held as an exception -- a code and a table entry no
    reader needs."""
    codec, step = StoreCodec(_RESIDUAL), _RESIDUAL.se.step
    coefficients = np.array([[-3.0, -0.5]], np.float32)
    # Four tenths of the way to the next `float32`: every frequency narrows back to
    # the one it was built from, and none is itself a `float32`.
    narrowed = np.linspace(0.03, 0.97, 64, dtype=np.float32)
    eaf = narrowed.astype(np.float64) + 0.4 * (
        np.nextafter(narrowed, np.float32(1.0)).astype(np.float64) - narrowed
    )
    analysis = np.zeros(len(eaf), np.int64)
    at = Placement.pairs(np.arange(len(eaf)), np.zeros(len(eaf), np.int64), 1)
    as_read = codec._se_prediction(narrowed, analysis, coefficients)
    as_given = codec._se_prediction(eaf, analysis, coefficients)
    codes = np.arange(len(eaf)) % 20 + 5
    se = se_from_log(as_read + codes * step)
    assert np.array_equal(eaf.astype(np.float32), narrowed), "fixture: each one narrows back"
    assert not np.array_equal(narrowed, eaf), "fixture: none is a float32 already"
    moved = se_from_log(as_given + codes * step) != se
    assert moved.any(), "fixture: the two predictions must disagree about some decode"

    exceptions = SeExceptionBuilder()
    written = codec.encode_se(
        se,
        eaf=eaf,
        analysis_index=analysis,
        coefficients=coefficients,
        exceptions=exceptions,
        exact=np.ones(len(eaf), dtype=bool),
        positions=at.positions,
    )

    assert written.tolist() == codes.tolist(), "a carried cell on the reader's code keeps it"
    assert exceptions.table().index.tolist() == []
    back = codec.decode_se(
        written, eaf=eaf, analysis_index=analysis, coefficients=coefficients, positions=at.positions
    )
    assert back.view(np.uint32).tolist() == se.view(np.uint32).tolist()


# ── an SE above float16's range (issue #338, ADR 0068) ──────────────────────
# No encoder writes one, and `analyses.tsv` counts what a build left out. A Dense
# build is tested in `test_dense_vcf_build.py`, completion and the Observed-View
# Check in `test_se_out_of_range_completion.py`.


def _se_plan(kind: str) -> StoreEncoding:
    return StoreEncoding(
        z=ZEncoding("float16"),
        se=SeEncoding(kind, 0.5) if kind == "int8_residual" else SeEncoding(kind),
        eaf=EafEncoding("float32"),
    )


def _encode_se(kind: str, values: list[float]) -> np.ndarray:
    from opengwasdb.encoding.codec import SeExceptionBuilder

    n = len(values)
    return StoreCodec(_se_plan(kind)).encode_se(
        np.array(values, dtype=np.float32),
        eaf=np.full(n, 0.3, dtype=np.float32),
        analysis_index=np.zeros(n, dtype=np.int64),
        coefficients=np.array([[np.log(0.1), -0.5]], dtype=np.float32),
        positions=np.arange(n),
        exceptions=SeExceptionBuilder(),
    )


def test_encode_se_refuses_an_se_above_the_bound() -> None:
    kind, bad = "float16", 1e9
    with pytest.raises(SeOutOfRange, match=r"1 standard error.*above 65,504"):
        _encode_se(kind, [0.1, bad])


def test_a_carried_count_is_added_and_an_unknown_one_is_refused() -> None:
    carried = with_se_out_of_range([Analysis("a"), Analysis("b")], np.array([2, 0]))
    assert [
        a.n_missing_se_out_of_range
        for a in with_se_out_of_range(carried, np.array([1, 0]), carried_forward=True)
    ] == ["3", "0"]
    with pytest.raises(ValueError, match="unknown"):
        with_se_out_of_range([Analysis("a")], np.array([1]), carried_forward=True)
    with pytest.raises(ValueError, match="2 counts for 1 Analyses"):
        with_se_out_of_range([Analysis("a")], np.array([1, 2]))
