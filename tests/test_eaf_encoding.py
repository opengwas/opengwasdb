"""Residual-coded `eaf`: the plan, the baseline, the codec and its side table.

Issue #116 / ADR 0037 §2 and §4. The unit-level half of the change -- the
layout round-trips live in `test_eaf_encoding_layouts.py`.

The bounded per-variant baseline for a Ragged Overflow plane (issue #226) walks
variant-aligned blocks of the per-Analysis runs rather than sizing every
intermediate to the plane (~750 GiB on OGS-00011's Overflow). It must give
*exactly* the baseline the unbounded path does -- a store whose baselines
shifted would decode every residual differently.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from opengwasdb.encoding import (
    EafExceptionBuilder,
    StoreCodec,
    eaf_baseline_from_grid,
    eaf_baseline_from_pairs,
)
from opengwasdb.encoding.codec import eaf_baseline_from_sorted_runs
from opengwasdb.store_reader.encoding.codec import EafExceptionTable
from opengwasdb.store_reader.encoding.plan import (
    EAF_EXCEPTION,
    ENCODING_VERSION,
    EafBaselineError,
    EafEncoding,
    EafMeasurements,
    EncodingMeasurements,
    StoreEncoding,
    UnsupportedEncoding,
)


def _measurements(**overrides: object) -> EncodingMeasurements:
    """A build with plenty of EAF-bearing cells per variant and tight residuals."""
    fields: dict[str, object] = {
        "n_cells": 80_000,
        "n_eaf_cells": 80_000,
        "n_variants": 10_000,
        "exception_fraction": {0.5: 0.0, 1.0: 0.0, 2.0: 0.0},
    }
    fields.update(overrides)
    eaf = EafMeasurements(**fields)  # type: ignore[arg-type]
    return EncodingMeasurements(n_analyses=8, eaf=eaf)


def _residual_plan(residual_range: float = 0.5) -> StoreEncoding:
    plan = StoreEncoding.decide(_measurements())
    assert plan.eaf.kind == "int8_residual"
    return StoreEncoding(
        z=plan.z,
        se=plan.se,
        eaf=EafEncoding(kind="int8_residual", residual_range=residual_range),
        version=plan.version,
    )


def _round_trip(
    values: np.ndarray, baseline: np.ndarray, plan: StoreEncoding | None = None
) -> tuple[np.ndarray, np.ndarray, EafExceptionTable]:
    """Encode at flat positions 0..n and decode straight back."""
    plan = plan or _residual_plan()
    exceptions = EafExceptionBuilder()
    positions = np.arange(values.size).reshape(values.shape)
    codes = StoreCodec(plan).encode_eaf(
        values, baseline=baseline, positions=positions, exceptions=exceptions
    )
    table = exceptions.table()
    decoded = StoreCodec(plan, eaf_exceptions=table).decode_eaf(
        codes, baseline=baseline, positions=positions
    )
    return codes, decoded, table


# ── The plan ────────────────────────────────────────────────────────────────


def test_decide_settles_the_plan_the_measurements_call_for():
    """Residual when the baseline amortises, at the smallest range within the
    exception budget (the measured GWAS Catalog case, ADR 0037 §2) or else the
    widest; `float32` when one cell per variant makes the baseline cost more
    than it saves (issue #116 review); `absent` when no Analysis reports one."""
    decide = StoreEncoding.decide
    plan = decide(_measurements()).eaf
    assert (plan.kind, plan.residual_range) == ("int8_residual", 0.5)
    budget = {0.5: 0.0375, 1.0: 0.0171, 2.0: 0.0087}
    assert decide(_measurements(exception_fraction=budget)).eaf.residual_range == 1.0
    widest = {0.5: 0.4, 1.0: 0.3, 2.0: 0.2}
    assert decide(_measurements(exception_fraction=widest)).eaf.residual_range == 2.0
    sparse = _measurements(n_cells=10_000, n_eaf_cells=10_000, n_variants=10_000)
    assert decide(sparse).eaf.kind == "float32"
    assert decide(EncodingMeasurements(n_analyses=8)).eaf.kind == "absent"
    assert decide(_measurements(n_eaf_cells=0)).eaf.kind == "absent"


def test_the_eaf_plan_round_trips_through_the_manifest():
    plan = StoreEncoding.decide(_measurements()).with_eaf_reference(True)
    payload = json.loads(json.dumps(plan.to_manifest()))
    assert StoreEncoding.from_manifest(payload) == plan
    assert payload["eaf"] == {
        "kind": "int8_residual",
        "residual_range": 0.5,
        "reference": True,
    }


def test_reader_rejects_an_eaf_encoding_kind_it_does_not_implement():
    payload = StoreEncoding.decide(_measurements()).to_manifest()
    payload["eaf"]["kind"] = "int16_log_maf"
    with pytest.raises(UnsupportedEncoding, match="int16_log_maf"):
        StoreEncoding.from_manifest(payload)


def test_an_encoding_block_this_build_cannot_read_is_refused():
    """A block of this version without its `eaf` plan is malformed, and reading
    it as an older one is the inference-from-absence the persisted plan exists
    to stop (issue #119). A block with no version, or version 1 or 2, predates
    the format reset (issue #143): no reader of those formats remains."""
    payload = StoreEncoding.decide(_measurements()).to_manifest()
    assert payload["version"] == ENCODING_VERSION
    payload.pop("eaf")
    with pytest.raises(UnsupportedEncoding, match="must declare an eaf plan"):
        StoreEncoding.from_manifest(payload)
    old = {"z": {"kind": "int16_fixed", "scale": 1024}, "se": {"kind": "float16"}}
    with pytest.raises(UnsupportedEncoding, match="declares no version"):
        StoreEncoding.from_manifest(old)
    for version in (1, 2):
        with pytest.raises(UnsupportedEncoding, match="not the one this build"):
            StoreEncoding.from_manifest({"version": version, **old, "eaf": {"kind": "absent"}})


# ── The baseline ────────────────────────────────────────────────────────────


def test_a_baseline_float32_cannot_represent_is_no_baseline_at_all():
    """`expit` of a large logit rounds to exactly 1.0 in `float32`, and 1.0 has
    no logit. Such a variant gets no baseline and its cells are held exactly,
    rather than being nudged to the nearest representable neighbour -- which
    would move a MAF of 1e-9 to one of 6e-8 without saying so."""
    baseline = eaf_baseline_from_grid(np.array([[1 - 1e-9, 1 - 2e-9], [1e-9, 2e-9]]))
    assert np.isnan(baseline[0])
    assert 0.0 < baseline[1] < 1.0  # the low tail is representable, and kept

    values = np.array([[1 - 1e-9, 1 - 2e-9]])
    codes, decoded, table = _round_trip(values, baseline[:1, None].repeat(2, axis=1))
    assert list(codes[0]) == [EAF_EXCEPTION, EAF_EXCEPTION]
    np.testing.assert_array_equal(decoded[0], values[0].astype(np.float32))


def _runs(n_analyses: int, n_variants: int, seed: int, *, nan_fraction: float):
    """Per-Analysis `(variant_index, eaf)` runs, each sorted by variant index."""
    rng = np.random.default_rng(seed)
    index_runs, value_runs = [], []
    for _ in range(n_analyses):
        size = int(rng.integers(0, n_variants + 1))
        index = np.sort(rng.choice(n_variants, size=size, replace=False)).astype(np.int32)
        values = rng.uniform(0.001, 0.999, size=size).astype(np.float32)
        values[rng.random(size) < nan_fraction] = np.nan
        index_runs.append(index)
        value_runs.append(values)
    return index_runs, value_runs


def _assert_identical(got, want):
    """Bit-identical, counting NaN as equal -- a variant with no baseline must
    stay without one rather than becoming a number."""
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(got[~np.isnan(got)], want[~np.isnan(want)])


@pytest.mark.parametrize("cell_budget", [1, 10_000])
def test_every_block_size_gives_the_flat_path_s_baseline(cell_budget):
    """A variant's cells must never be split across blocks: if they were, each
    half would take its own median and the result would drift with the budget."""
    n_variants = 250
    index_runs, value_runs = _runs(9, n_variants, 11, nan_fraction=0.15)
    flat = eaf_baseline_from_pairs(
        np.concatenate(index_runs), np.concatenate(value_runs), n_variants
    )

    _assert_identical(
        eaf_baseline_from_sorted_runs(index_runs, value_runs, n_variants, cell_budget=cell_budget),
        flat,
    )


@pytest.mark.parametrize(
    ("index_runs", "value_runs"),
    [
        ([np.empty(0, dtype=np.int32)], [np.empty(0, dtype=np.float32)]),
        ([np.array([0, 1], dtype=np.int32)], [np.array([np.nan, np.nan], dtype=np.float32)]),
    ],
    ids=["empty run", "all NaN"],
)
def test_a_plane_with_nothing_usable_yields_no_baselines(index_runs, value_runs):
    baseline = eaf_baseline_from_sorted_runs(index_runs, value_runs, 2)
    assert baseline.shape == (2,)
    assert np.isnan(baseline).all()


def test_an_unsorted_run_is_refused_rather_than_silently_miscomputed():
    index_runs = [np.array([2, 0, 1], dtype=np.int32)]
    value_runs = [np.array([0.2, 0.4, 0.6], dtype=np.float32)]
    with pytest.raises(EafBaselineError, match="not sorted by variant index"):
        eaf_baseline_from_sorted_runs(index_runs, value_runs, 3)


def test_runs_that_do_not_pair_up_are_refused():
    with pytest.raises(EafBaselineError, match="does not match"):
        eaf_baseline_from_sorted_runs(
            [np.array([0, 1], dtype=np.int32)], [np.array([0.5], dtype=np.float32)], 2
        )
    with pytest.raises(EafBaselineError, match="does not match"):
        eaf_baseline_from_sorted_runs([np.array([0], dtype=np.int32)], [], 1)


# ── The codec ───────────────────────────────────────────────────────────────


def test_a_value_outside_zero_to_one_fails_the_build():
    with pytest.raises(ValueError, match="not a frequency"):
        _round_trip(np.array([[1.4]]), np.array([[0.5]], dtype=np.float32))


def test_a_plane_the_codec_cannot_decode_fails_loudly_rather_than_as_a_number():
    """No baseline, a dtype the manifest does not declare, an exception cell the
    table has no entry for, a reference-bearing plane read without its imputed
    mask: each would otherwise decode to a plausible frequency."""
    plan = _residual_plan()
    with pytest.raises(EafBaselineError, match="eaf_baseline"):
        StoreCodec(plan).decode_eaf(np.zeros(4, dtype=np.int8))
    with pytest.raises(ValueError, match="manifest disagree"):
        StoreCodec(plan).decode_eaf(
            np.zeros(4, dtype=np.float32), baseline=np.full(4, 0.3, dtype=np.float32)
        )
    codec = StoreCodec(plan, eaf_exceptions=EafExceptionTable.empty())
    with pytest.raises(ValueError, match="eaf exception table has no entry"):
        codec.decode_eaf(
            np.array([EAF_EXCEPTION], dtype=np.int8),
            baseline=np.array([0.3], dtype=np.float32),
            positions=np.array([0]),
        )
    with pytest.raises(EafBaselineError, match="imputed mask"):
        StoreCodec(plan.with_eaf_reference(True)).decode_eaf(
            np.zeros(2, dtype=np.int8), baseline=np.full(2, 0.3, dtype=np.float32)
        )
