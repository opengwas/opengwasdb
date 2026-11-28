"""Tests for zarr CSR ragged storage (issue 035)."""

import numpy as np
import pytest
from bare_release import BARE
from stored_rows import stored_rows

from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.store.arrays import open_group
from opengwasdb.store_reader.csr import RaggedCSRReader
from opengwasdb.store_reader.encoding.plan import (
    EafEncoding,
    EncodingMeasurements,
    SeEncoding,
    StoreEncoding,
    ZEncoding,
)
from opengwasdb.store_reader.layout import ArrayRole, shard_layout

# These tests exercise the CSR arrays directly, in a bare directory with no
# manifest.json, so they pass the plan explicitly where a real store's reader
# would read it from the release (ADR 0037).
ENCODING = StoreEncoding.decide(EncodingMeasurements(n_analyses=1))
# The variant axis these fixtures draw indices from. The writer needs it to
# size the per-variant `eaf_baseline` array (ADR 0037 §2); a bare CSR with no
# variant table has no other way to know how long the axis is.
_N_VARIANTS = 10_000_000
# Half a fixed-point step at scale 1/1024, which is the most a round trip can
# move a z-score.
Z_TOL = 1.0 / 2048


def _make_writer(n_analyses: int, seed: int = 42) -> tuple[RaggedCSRWriter, list[tuple]]:
    rng = np.random.default_rng(seed)
    writer = RaggedCSRWriter(_N_VARIANTS)
    expected = []
    for i in range(n_analyses):
        count = int(rng.integers(0, 500))
        vi = np.sort(rng.integers(0, 10_000_000, size=count)).astype(np.int32)
        z = rng.standard_normal(count).astype(np.float32)
        se = np.abs(rng.standard_normal(count)).astype(np.float16)
        writer.add_analysis(vi, z, se, phenotype_sd=PhenotypeSd.APPLIED)
        expected.append((vi, z, se))
    return writer, expected


def test_round_trip_small(tmp_path):
    writer, expected = _make_writer(20)
    writer.flush(tmp_path, ENCODING)

    reader = RaggedCSRReader(tmp_path, ENCODING, identity=BARE)
    assert reader.n_analyses == 20

    for i, (vi, z, se) in enumerate(expected):
        result = stored_rows(tmp_path, i, ENCODING, BARE)
        np.testing.assert_array_equal(result.variant_index, vi)
        np.testing.assert_allclose(result.z, z, atol=Z_TOL)
        np.testing.assert_array_equal(result.se, se)


def test_round_trip_large(tmp_path):
    writer, expected = _make_writer(1000)
    writer.flush(tmp_path, ENCODING)

    reader = RaggedCSRReader(tmp_path, ENCODING, identity=BARE)
    assert reader.n_analyses == 1000
    assert reader.n_associations == sum(len(v) for v, _, _ in expected)

    # Spot-check a few analyses
    for i in [0, 1, 500, 999]:
        vi, z, se = expected[i]
        result = stored_rows(tmp_path, i, ENCODING, BARE)
        np.testing.assert_array_equal(result.variant_index, vi)
        np.testing.assert_allclose(result.z, z, atol=Z_TOL)
        np.testing.assert_array_equal(result.se, se)


def test_empty_analysis(tmp_path):
    writer = RaggedCSRWriter(_N_VARIANTS)
    writer.add_analysis(
        np.array([1, 2, 3], dtype=np.int32),
        np.array([1.0, -2.0, 0.5], dtype=np.float32),
        np.array([0.1, 0.2, 0.3], dtype=np.float16),
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    writer.add_analysis(
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float16),
        np.empty(0, dtype=np.float16),
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    writer.add_analysis(
        np.array([100], dtype=np.int32),
        np.array([3.0], dtype=np.float16),
        np.array([0.5], dtype=np.float16),
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    writer.flush(tmp_path, ENCODING)

    reader = RaggedCSRReader(tmp_path, ENCODING, identity=BARE)
    assert reader.n_analyses == 3

    empty = stored_rows(tmp_path, 1, ENCODING, BARE)
    assert len(empty.variant_index) == 0
    assert len(empty.z) == 0
    assert len(empty.se) == 0

    last = stored_rows(tmp_path, 2, ENCODING, BARE)
    assert len(last.variant_index) == 1
    assert int(last.variant_index[0]) == 100


def test_all_empty_analyses(tmp_path):
    writer = RaggedCSRWriter(_N_VARIANTS)
    for _ in range(5):
        writer.add_analysis(
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float16),
            np.empty(0, dtype=np.float16),
            phenotype_sd=PhenotypeSd.APPLIED,
        )
    writer.flush(tmp_path, ENCODING)

    reader = RaggedCSRReader(tmp_path, ENCODING, identity=BARE)
    assert reader.n_analyses == 5
    assert reader.n_associations == 0
    for i in range(5):
        result = stored_rows(tmp_path, i, ENCODING, BARE)
        assert len(result.variant_index) == 0


def test_n_associations_counter(tmp_path):
    writer = RaggedCSRWriter(_N_VARIANTS)
    writer.add_analysis(
        np.array([1, 2], dtype=np.int32),
        np.array([1.0, 2.0], dtype=np.float16),
        np.array([0.1, 0.2], dtype=np.float16),
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    writer.add_analysis(
        np.array([3, 4, 5], dtype=np.int32),
        np.array([3.0, 4.0, 5.0], dtype=np.float16),
        np.array([0.3, 0.4, 0.5], dtype=np.float16),
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    assert writer.n_associations == 5
    writer.flush(tmp_path, ENCODING)

    reader = RaggedCSRReader(tmp_path, ENCODING, identity=BARE)
    assert reader.n_associations == 5


# One Analysis's arrays, all three associations long. `eaf` and `n` are the
# optional planes (ADR 0036, ADR 0067), so a caller passes None for either.
_PARALLEL_ARRAYS = {
    "variant_index": np.array([3, 5, 9], dtype=np.int32),
    "z": np.array([0.5, -1.5, 2.5], dtype=np.float32),
    "se": np.array([0.1, 0.2, 0.3], dtype=np.float32),
    "eaf": np.array([0.2, 0.4, 0.6], dtype=np.float32),
    "n": np.array([1_000, 2_000, 3_000], dtype=np.int32),
}


def _add(writer: RaggedCSRWriter, arrays: dict[str, np.ndarray]) -> None:
    writer.add_analysis(
        arrays["variant_index"],
        arrays["z"],
        arrays["se"],
        arrays["eaf"],
        arrays["n"],
        phenotype_sd=PhenotypeSd.APPLIED,
    )


@pytest.mark.parametrize("shortened", list(_PARALLEL_ARRAYS))
def test_an_array_that_is_not_parallel_is_refused_and_writes_nothing(shortened):
    """Every array of an Analysis must be as long as every other one (#364).

    The writer took the cells' length from one array and indexed the rest with
    it, so a length-1 SE beside three variants stored three associations
    carrying that one SE's value and the write succeeded (#357). The refusal
    names every array's length, so it points at the array that was wrong.
    """
    arrays = dict(_PARALLEL_ARRAYS)
    writer = RaggedCSRWriter(_N_VARIANTS)
    _add(writer, arrays)
    assert writer.n_associations == 3

    arrays[shortened] = arrays[shortened][:1]
    with pytest.raises(ValueError) as refusal:
        _add(writer, arrays)

    message = str(refusal.value)
    for name in _PARALLEL_ARRAYS:
        assert f"{name} of length {1 if name == shortened else 3}" in message
    assert writer.n_associations == 3
    assert writer.n_analyses == 1


def test_the_reproduced_length_one_se_is_refused_before_it_broadcasts():
    """The case #357 reproduced, without the optional planes (#364)."""
    writer = RaggedCSRWriter(_N_VARIANTS)
    with pytest.raises(ValueError, match=r"se of length 1"):
        writer.add_analysis(
            np.array([1, 2, 3], dtype=np.int32),
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([0.1], dtype=np.float32),
            phenotype_sd=PhenotypeSd.APPLIED,
        )
    assert writer.n_associations == 0
    assert writer.n_analyses == 0


@pytest.mark.parametrize("plane", ["z", "se"])
def test_a_marker_other_than_the_canonical_nan_is_refused_before_it_is_narrowed(plane):
    """Spec §15: a missing marker is `np.nan`'s NaN, judged in the dtype the
    caller hands over. Narrowed to float32 first, a float64 NaN with a payload
    in its low bits came out canonical and was stored as a missing row."""
    from opengwasdb.admission import NotAdmitted
    from opengwasdb.store_reader.associations import non_canonical

    z = np.array([1.0, np.nan, 2.0])
    se = np.array([0.1, np.nan, 0.2])
    {"z": z, "se": se}[plane][1] = np.array([0x7FF8000000000001], np.uint64).view(np.float64)[0]
    # Fixture first: missing in both planes, odd in float64, and canonical once narrowed.
    assert np.isnan(z[1]) and np.isnan(se[1])
    assert non_canonical({"z": z, "se": se}[plane]).tolist() == [False, True, False]
    assert not non_canonical({"z": z, "se": se}[plane].astype(np.float32)).any()
    writer = RaggedCSRWriter(_N_VARIANTS)

    with pytest.raises(NotAdmitted, match="a missing marker other than the canonical NaN: 1"):
        writer.add_analysis(
            np.array([1, 2, 3], dtype=np.int32), z, se, where="build-x",
            phenotype_sd=PhenotypeSd.APPLIED,
        )
    assert writer.n_associations == 0


# The Dense and Ragged per-variant shard policies differ above 1,000,000
# elements: `PER_VARIANT` caps a shard at 1,000,000 and `RAGGED_PER_VARIANT` at
# 10,000,000 (ADR 0059). 2,000,000 variants is the smallest length where a
# directly-opened `data.zarr/ragged` group (whose `path` is "") would show a
# wrong role.
_ROLE_N_VARIANTS = 2_000_000


def test_the_ragged_eaf_baseline_takes_the_ragged_shard_policy(tmp_path):
    """A big Ragged per-variant array must not get the Dense shard (#247 r1).

    `RaggedCSRWriter` opens `<store>/data.zarr/ragged` as the group **root**, so
    Zarr reports `group.path == ""`; a role inferred from the path would select
    the Dense `PER_VARIANT` policy (shard 1,000,000) instead of
    `RAGGED_PER_VARIANT` (shard 2,000,000), and the release would not match the
    converter's layout.
    """
    encoding = StoreEncoding(
        z=ZEncoding(kind="int16_fixed", scale=1024),
        se=SeEncoding(kind="float16"),
        eaf=EafEncoding(kind="int8_residual", residual_range=0.5),
    )
    writer = RaggedCSRWriter(_ROLE_N_VARIANTS)
    writer.add_analysis(
        np.array([0, 1, 2], dtype=np.int32),
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        eaf=np.array([0.2, 0.3, 0.4], dtype=np.float32),
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    writer.flush(
        tmp_path,
        encoding,
        eaf_baseline=np.zeros(_ROLE_N_VARIANTS, dtype=np.float32),
    )

    root = open_group(tmp_path / "data.zarr" / "ragged", "r")
    baseline = root["eaf_baseline"]
    assert tuple(int(size) for size in baseline.chunks) == (200_000,)
    assert tuple(int(size) for size in baseline.shards) == (2_000_000,)
    # The two policies really differ at this length, or the assertion above would
    # hold for either role.
    dense_policy = shard_layout(
        ArrayRole.PER_VARIANT, (2_000_000,), inner_chunk=(200_000,)
    )
    ragged_policy = shard_layout(
        ArrayRole.RAGGED_PER_VARIANT, (2_000_000,), inner_chunk=(200_000,)
    )
    assert dense_policy == (1_000_000,)
    assert ragged_policy == (2_000_000,)
