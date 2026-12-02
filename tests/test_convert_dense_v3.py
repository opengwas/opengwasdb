"""The Dense 0.1.0 -> 0.2.0 converter and the 0.2.0 validation rules (#245).

The converter's job is a physical one: re-write every array in a Dense
Observed-Only release as Zarr v3 with the sharding codec, holding the same
stored codes.  The tests therefore assert one thing a wrong conversion would
still satisfy only by accident -- that every query shape returns identical
results on source and converted, the legacy ruling's one round trip -- and one
thing a *plausible* conversion would fail: that nothing is published when a
destination shard disagrees with the source.

`converted_dense_store` is session-scoped: the fixture store is 1005 x 120, so
its converted planes have more than one inner chunk **and** more than one shard
on both axes, which is what makes the assertions below non-vacuous.  The module
asserts that geometry before asserting anything about the conversion.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dense_sources import build_dense_fixture
from legacy_fixtures import relayout_dense_as_0_1_0

from benchmarks import _query_shapes
from benchmarks.benchmark_store_comparison import assert_identical, result_digests
from opengwasdb.query import query_store
from opengwasdb.store import open as store_open
from opengwasdb.store.arrays import (
    create_array,
    open_group,
)
from opengwasdb.store.convert import (
    ConversionError,
    ConversionVerificationError,
    convert_release,
    verify_conversion,
)
from opengwasdb.store_reader import format as store_format
from opengwasdb.store_reader.arrays import inner_chunk_of
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.validation import validate_store

#: The fixture's geometry: more than 1,000 variants so the Dense variant-axis
#: inner chunk (fixed at 1,000) splits, and more than 100 Analyses so the
#: standard random-lookup shapes can draw their 100 from it.
N_VARIANTS = 1005
N_ANALYSES = 120
DENSE_ANALYSIS_CHUNK = 4
DENSE_SHARD = (1000, 8)

SOURCE_HEADER = (
    "analysis_id\tphenotype_id\tphenotype_label\tanalysis_label\tchromosome\tposition"
    "\teffect_allele\tother_allele\tz\tse\teaf\trsid\tstored_effect_scale"
)


def _write_source(path: Path) -> Path:
    """A Dense Observed-Only source with the geometry the tests need."""
    rng = np.random.default_rng(7)
    lines = [SOURCE_HEADER]
    for a in range(N_ANALYSES):
        analysis_id = f"a{a + 1:03d}"
        for v in range(N_VARIANTS):
            position = 100_000 + v * 137
            z = float(rng.normal(0, 1.5))
            if v % 97 == 0:
                z = 5.5 + (a % 3)
            se = 0.05 + 0.001 * (v % 7)
            eaf = 0.05 + 0.9 * ((v * 7 + a) % 100) / 100.0
            columns = [
                analysis_id,
                f"p{a + 1:03d}",
                f"Trait {a + 1}",
                f"Trait {a + 1} primary",
                "1",
                str(position),
                "A",
                "G",
                f"{z:.6f}",
                f"{se:.6f}",
                f"{eaf:.6f}",
                f"rs{v}",
                "sd",
            ]
            lines.append("\t".join(columns))
    source = path / "associations.tsv"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return source


@pytest.fixture(scope="session")
def dense_conversion(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """(source, converted) Dense releases, built once for the session.

    Since #247 the builders write only 0.2.0, so the 0.1.0 source is produced by
    relaying the built release out as Zarr v2 (`tests/legacy_fixtures.py`) -- a
    genuine 0.1.0 store, which is what the converter is defined against.
    """
    root = tmp_path_factory.mktemp("convert-dense")
    source = _write_source(root)
    built = root / "built-0.2.0.opengwasdb"
    build_dense_fixture(
        [source],
        built,
        store_id="fixture-dense",
        release_id="source-v1",
        reference_assembly="GRCh37",
    )
    source_store = root / "source.opengwasdb"
    relayout_dense_as_0_1_0(built, source_store)
    converted = root / "converted.opengwasdb"
    convert_release(
        source_store,
        converted,
        dense_analysis_chunk=DENSE_ANALYSIS_CHUNK,
        dense_shard=DENSE_SHARD,
        workers=2,
    )
    return source_store, converted


@pytest.fixture(scope="session")
def dense_source(dense_conversion: tuple[Path, Path]) -> Path:
    return dense_conversion[0]


@pytest.fixture(scope="session")
def converted_dense_store(dense_conversion: tuple[Path, Path]) -> Path:
    return dense_conversion[1]


def _copy_release(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination)
    return destination


#: Rows each deterministic query shape must return from the fixture.  A shape
#: whose query silently returned nothing would still "match" its converted
#: store; these make the identity check non-vacuous (CONTRIBUTING.md).
MEANINGFUL_ROWS = {
    "bulk": N_VARIANTS,
    "phewas": N_ANALYSES,
    "regional": N_VARIANTS * N_ANALYSES,
    "regional_one_analysis": N_VARIANTS,
    "random_lookup_10_variants_100_analyses": 10 * 100,
    "random_lookup_100_variants_10_analyses": 100 * 10,
}


def _assert_meaningful(shape: str, result: dict[str, Any]) -> None:
    """The source result must have rows, and the expected count where fixed."""
    rows = len(result["z"])
    assert rows > 0, f"{shape} returned no rows; the identity check would be vacuous"
    expected = MEANINGFUL_ROWS.get(shape)
    if expected is not None:
        assert rows == expected, f"{shape} returned {rows} rows, expected {expected}"


# ── the fixture is meaningful before anything is asserted about it ───────────


def test_the_fixture_has_more_than_one_inner_chunk_and_shard_on_both_axes(
    converted_dense_store: Path,
):
    """Without this, a conversion that wrote one chunk per shard could still
    pass every equality below, because there would be nothing to shard."""
    root = open_group(converted_dense_store / "data.zarr", "r")
    for name in ("z", "se", "eaf"):
        array = root[name]
        assert array.shards is not None, name
        inner = inner_chunk_of(array)
        shard = tuple(int(size) for size in array.shards)
        shape = tuple(int(size) for size in array.shape)
        assert shape[0] > inner[0] and shape[0] > shard[0], (name, shape, inner, shard)
        assert shape[1] > inner[1] and shape[1] > shard[1], (name, shape, inner, shard)
        # The shard is a whole multiple of the inner chunk on each axis.
        for outer, inner_axis in zip(shard, inner, strict=True):
            assert outer % inner_axis == 0


def test_the_fixture_source_is_zarr_v2_and_the_conversion_is_zarr_v3(
    dense_source: Path, converted_dense_store: Path
):
    assert (dense_source / "data.zarr" / "z" / ".zarray").is_file()
    assert not (dense_source / "data.zarr" / "z" / "zarr.json").exists()
    assert (converted_dense_store / "data.zarr" / "z" / "zarr.json").is_file()
    assert not (converted_dense_store / "data.zarr" / "z" / ".zarray").exists()
    assert (
        json.loads((converted_dense_store / "data.zarr" / "zarr.json").read_text())[
            "zarr_format"
        ]
        == 3
    )


# ── the top-hit shard width is a parameter (#246) ────────────────────────────


# ── every query shape returns identical results ──────────────────────────────


def _patterns(store: Path) -> dict[str, Any]:
    query = query_store(store)
    analyses = query.analyses_table()
    random_alids, random_analyses = _query_shapes.resolve_axis_selections(
        query._variant_axis,
        analyses,
        int(query._root["z"].shape[0]),
        len(analyses),
    )
    first = query._variant_axis.by_index(0, expect_space=query._variant_axis.index_space)
    assert first is not None
    return _query_shapes.common_query_patterns(
        query,
        exposure="a001",
        phewas_alid=first.alid,
        region=("1", 0, 200_000_000),
        random_alids=random_alids,
        random_analyses=random_analyses,
    )


def test_every_query_shape_returns_identical_results(
    dense_source: Path, converted_dense_store: Path
):
    source_patterns = _patterns(dense_source)
    converted_patterns = _patterns(converted_dense_store)
    assert set(source_patterns) == set(converted_patterns)
    assert len(source_patterns) == 7
    source_results: dict[str, dict[str, str]] = {}
    for name, pattern in source_patterns.items():
        result = pattern()
        _assert_meaningful(name, result)
        source_results[name] = result_digests(result)
    converted_results = {
        name: result_digests(fn()) for name, fn in converted_patterns.items()
    }
    assert_identical("source", source_results, "converted", converted_results)


# ── the verifier ─────────────────────────────────────────────────────────────


def test_the_verifier_catches_a_corrupted_shard(
    dense_source: Path, converted_dense_store: Path, tmp_path: Path
):
    """Corrupt one destination shard's values after conversion, through zarr."""
    corrupted = _copy_release(converted_dense_store, tmp_path / "corrupted.opengwasdb")
    root = open_group(corrupted / "data.zarr", "r+")
    array = root["z"]
    assert tuple(array.shards) == DENSE_SHARD
    # Write inside exactly one shard, so the corruption is local and the verifier
    # must find it by value comparison rather than by a shape difference.
    array[0:DENSE_SHARD[0] // 2, 0 : DENSE_SHARD[1] // 2] = 12345

    with pytest.raises(ConversionVerificationError, match="not bit-identical"):
        verify_conversion(dense_source, corrupted)


# ── refusals ─────────────────────────────────────────────────────────────────


def _fake_release(root: Path, **manifest: object) -> Path:
    """A directory with only a manifest.json, enough for a manifest-level refusal."""
    release = root / "store.opengwasdb"
    release.mkdir(parents=True)
    payload = {
        "format_version": "0.1.0",
        "primary_layout": "dense",
        "completion_state": "observed_only",
        "release_id": "fake",
        "store_id": "fake",
    }
    payload.update(manifest)
    (release / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return release


def test_an_already_converted_source_is_refused(tmp_path: Path):
    source = _fake_release(tmp_path, format_version="0.2.0")
    with pytest.raises(ConversionError, match="already converted"):
        convert_release(source, tmp_path / "out.opengwasdb")


def test_a_source_of_another_format_is_refused(tmp_path: Path):
    source = _fake_release(tmp_path, format_version="0.1.5")
    with pytest.raises(ConversionError, match="not a general migration tool"):
        convert_release(source, tmp_path / "out.opengwasdb")


def test_an_unknown_array_fails_the_conversion(
    dense_source: Path, tmp_path: Path
):
    """A path the seam cannot name a role for is never copied with a guess."""
    source = _copy_release(dense_source, tmp_path / "source.opengwasdb")
    root = open_group(source / "data.zarr", "r+")
    create_array(
        root,
        "mystery_plane",
        ArrayRole.TOP_HIT_INDEX,
        shape=(10,),
        dtype="int32",
        fill_value=0,
    )

    with pytest.raises(ConversionError, match="mystery_plane"):
        convert_release(source, tmp_path / "out.opengwasdb")


# ── validation: the Zarr format matches format_version ───────────────────────


# ── validation: the recorded layout matches the arrays ───────────────────────


# ── validation: the per-variant rule applies to the inner chunk ──────────────


def _rewrite_baseline(root: Any, values: np.ndarray, inner: int, shard: int) -> None:
    """Re-write `eaf_baseline` with the given inner chunk and shard, same values."""
    create_array(
        root,
        "eaf_baseline",
        ArrayRole.PER_VARIANT,
        data=values,
        dtype="float32",
        fill_value=0.0,
        inner_chunk=(inner,),
        shards=(shard,),
        compressor=None,
        overwrite=True,
    )


def test_the_per_variant_rule_judges_the_inner_chunk_not_the_shard(
    converted_dense_store: Path, tmp_path: Path
):
    """A sharded array's `chunks` is the inner chunk and `shards` the file unit.

    The rule must read the inner chunk: a shard larger than the bound is
    allowed (it is only a file), an inner chunk larger than it is not.
    """
    store = _copy_release(converted_dense_store, tmp_path / "coarse.opengwasdb")
    root = open_group(store / "data.zarr", "r+")
    expected = int(inner_chunk_of(root["z"])[0])
    values = np.asarray(root["eaf_baseline"][:])
    length = int(values.shape[0])
    assert expected == min(1000, length)  # the bound is the plane's variant chunk
    assert length > expected  # so an inner chunk of expected * 2 really exceeds it

    # Inner chunk at the bound but a much larger shard: still valid.
    _rewrite_baseline(root, values, expected, expected * 3)
    assert validate_store(store).ok

    # Now an inner chunk above the bound: invalid, and named.
    _rewrite_baseline(root, values, expected * 2, expected * 2)
    result = validate_store(store)

    assert not result.ok
    assert any(
        "eaf_baseline" in error and "inner chunk" in error for error in result.errors
    ), result.errors

    assert not result.ok
    assert any(
        "eaf_baseline" in error and "inner chunk" in error for error in result.errors
    ), result.errors


# ── validation: 0.2.0 is readable but not yet writable ───────────────────────


def test_completion_refuses_a_converted_0_2_0_source(converted_dense_store: Path):
    """A converted release keeps its 0.1.0 source's sorted indel ALIDs, so it is
    0.2.0, and a build that writes 0.2.2 refuses to complete it (ADR 0038 §4,
    ADR 0079): it is rebuilt first."""
    version = store_open.open_store(converted_dense_store).manifest.format_version
    assert version == "0.2.0"
    with pytest.raises(store_format.UnsupportedFormatVersion, match="Rebuild the release"):
        store_open.check_writable_format_version(version)


# ── the seam's shard policy is the one authority ─────────────────────────────


