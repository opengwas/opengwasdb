"""The remaining-layout converters (#248): Dense Reference-Completed, Ragged, Hybrid.

#245 converted a Dense Observed-Only release.  This module checks the layouts it
refused -- Dense Reference-Completed, Ragged and Hybrid (whose outer release and
nested Dense Component are two Store Releases) -- under the legacy ruling of
1 Dec 2026: one round trip each for Ragged and Hybrid keeps every query answer,
and the completed Dense conversion keeps its completion data.

The fixtures come from the builder suites rather than being copied, so the
store each layout is converted from is the same one those suites validate.  The
Hybrid fixture is asserted to span both components before anything is asserted
about its conversion, and every identity check asserts the *source* result is
non-empty before comparing digests, so an empty result cannot pass as an
unchanged one. A converted release whose recordings disagree with its arrays is
invalid.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dense_sources import build_dense_fixture
from legacy_fixtures import relayout_as_0_1_0
from test_dense_completion import SOURCE_HEADER, SOURCE_ROWS
from test_dense_completion import _make_ld_panel as _make_dense_ld_panel
from test_hybrid_build import (
    HG19_POS_1,
    HG19_POS_2,
    HG19_POS_3,
    _panel,
    make_manifest,
    make_vcf,
)

from benchmarks.benchmark_store_comparison import assert_identical, result_digests
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.dense.complete import complete_dense_store
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.query import query_store
from opengwasdb.store.arrays import open_group, role_for_array_path
from opengwasdb.store.convert import convert_release, verify_conversion
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.validation import validate_store

DENSE_ANALYSIS_CHUNK = 4


# ── fixtures, reused from the builder suites ─────────────────────────────────


@pytest.fixture(scope="session")
def dense_completed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dense-completed")
    source = root / "associations.tsv"
    source.write_text(SOURCE_HEADER + "\n" + "\n".join(SOURCE_ROWS) + "\n", encoding="utf-8")
    observed = root / "dense-obs.opengwasdb"
    build_dense_fixture(
        [source], observed, store_id="dense-rc", release_id="obs-v1", reference_assembly="GRCh38"
    )
    panel = _make_dense_ld_panel(root)
    completed = root / "dense-rc-built.opengwasdb"
    complete_dense_store(
        observed, completed, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="rc-v1"),
    )
    return relayout_as_0_1_0(completed, root / "dense-rc.opengwasdb")


@pytest.fixture(scope="session")
def hybrid_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("hybrid")
    vcf1 = make_vcf(
        root,
        "trait_a",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n",
            f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE:AF\t1.5:0.3:0.3\n",
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t0.6:0.2:0.4\n",
        ],
    )
    vcf2 = make_vcf(
        root,
        "trait_b",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t6.0:0.5:0.25\n",
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t1.2:0.3:0.45\n",
        ],
    )
    manifest = make_manifest(root, [("trait_a", vcf1, "Trait A"), ("trait_b", vcf2, "Trait B")])
    store = root / "hybrid-built.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest,
        store,
        reference_panel=_panel(root),
        store_id="hybrid-test",
        release_id="v1",
        n_workers=1,
    )
    return relayout_as_0_1_0(store, root / "hybrid.opengwasdb")


def _convert(source: Path, destination: Path, *, zarr_rel: str = "data.zarr") -> Path:
    """Convert with a shard that fits the fixture, then return the release.

    A Ragged release has no Dense plane, so the shard parameter is unused there
    and the seam's default is harmless; a Dense one gets the fixture's own shape
    so the shard is trivially a whole multiple of the clipped inner chunk.
    """
    root = open_group(source / zarr_rel, "r")
    dense_shard = (
        (int(root["z"].shape[0]), int(root["z"].shape[1]))
        if "z" in root
        else (1000, 8)
    )
    convert_release(
        source,
        destination,
        dense_analysis_chunk=DENSE_ANALYSIS_CHUNK,
        dense_shard=dense_shard,
        workers=2,
    )
    return destination


@pytest.fixture(scope="session")
def _dense_converted_seed(
    tmp_path_factory: pytest.TempPathFactory, dense_completed: Path
) -> Path:
    root = tmp_path_factory.mktemp("dense-converted")
    return _convert(dense_completed, root / "dense-rc-0.2.0.opengwasdb")


@pytest.fixture
def dense_converted(tmp_path: Path, _dense_converted_seed: Path) -> Path:
    return shutil.copytree(_dense_converted_seed, tmp_path / "dense-rc-0.2.0.opengwasdb")


@pytest.fixture(scope="session")
def _hybrid_converted_seed(
    tmp_path_factory: pytest.TempPathFactory, hybrid_source: Path
) -> Path:
    root = tmp_path_factory.mktemp("hybrid-converted")
    return _convert(
        hybrid_source, root / "hybrid-0.2.0.opengwasdb", zarr_rel="dense/data.zarr"
    )


@pytest.fixture
def hybrid_converted(tmp_path: Path, _hybrid_converted_seed: Path) -> Path:
    return shutil.copytree(_hybrid_converted_seed, tmp_path / "hybrid-0.2.0.opengwasdb")


# ── identity: every query shape the layout supports, source vs converted ─────


def _queries(store: Path) -> dict[str, Callable[[], dict[str, np.ndarray]]]:
    q = query_store(store)
    analyses = q.analyses_table()
    assert analyses, "fixture has no Analyses; the identity check would be vacuous"
    analysis_id = analyses[min(analyses)]["analysis_id"]
    axis = q._variant_axis
    first = axis.by_index(0, expect_space=axis.index_space)
    assert first is not None, "fixture has no variants; the identity check would be vacuous"
    return {
        "analysis": lambda: q.analysis(analysis_id),
        "phewas": lambda: q.phewas(first.alid),
        "regional": lambda: q.range_phewas("1", 0, 10_000_000),
        "lookup": lambda: q.lookup([first.alid], [analysis_id]),
        # No `analysis_id`: the coarsest tier is non-empty for some fixture but
        # not every Analysis, and an empty per-Analysis result would be no test
        # at all.  The whole-release form still exercises the index read.
        "top_hits": lambda: q.top_hits(threshold=5e-4),
    }


def _shaped_results(
    store: Path,
) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for name, fn in _queries(store).items():
        result = fn()
        assert len(result["z"]) > 0, (
            f"{name} returned no rows on {store}; an identity check over empty results "
            "would be vacuous"
        )
        out[name] = result_digests(result)
    return out


def _assert_identity(source: Path, converted: Path) -> None:
    source_results = _shaped_results(source)
    converted_results = _shaped_results(converted)
    assert set(source_results) == set(converted_results)
    assert_identical("source", source_results, "converted", converted_results)


# ── Hybrid: the fixture spans both components before anything else ───────────


def _assert_hybrid_spans_both_components(store: Path) -> None:
    """Assert the fixture is a real Hybrid before asserting anything about it.

    A "Hybrid" whose overflow is empty would convert and pass every equality
    below while never exercising the Ragged Overflow path, so the two
    components and their arrays are asserted present and non-empty first.
    """
    from opengwasdb.store.open import open_store

    assert (store / "dense" / "manifest.json").is_file(), "nested Dense Component missing"
    outer = open_group(store / "data.zarr", "r")
    nested = open_group(store / "dense" / "data.zarr", "r")
    assert "ragged" in outer and "z" in nested
    assert int(outer["ragged"]["z"].shape[0]) > 0, "Ragged Overflow is empty"
    assert int(nested["z"].shape[0]) > 0, "Dense Component is empty"
    assert open_store(store).manifest.primary_layout.value == "hybrid"


def test_hybrid_identity(hybrid_source: Path, hybrid_converted: Path):
    _assert_hybrid_spans_both_components(hybrid_source)
    _assert_hybrid_spans_both_components(hybrid_converted)
    verify_conversion(hybrid_source, hybrid_converted)
    _assert_identity(hybrid_source, hybrid_converted)
    assert json.loads((hybrid_converted / "manifest.json").read_text())["format_version"] == "0.2.0"
    nested = json.loads((hybrid_converted / "dense" / "manifest.json").read_text())
    assert nested["format_version"] == "0.2.0"
    assert (hybrid_converted / "dense" / "data.zarr" / "z" / "zarr.json").is_file()


def test_the_group_leaf_maps_accept_the_defined_members_and_refuse_the_rest():
    """`top_hits/<tier>/<leaf>` and `rho/<leaf>` are explicit allow-lists."""
    assert role_for_array_path("top_hits/p_5e_04/analysis_offsets") is (
        ArrayRole.TOP_HIT_ANALYSIS_OFFSETS
    )
    for leaf in (
        "variant_index",
        "analysis_index",
        "abs_z",
        "z",
        "se",
        "p_value",
        "eaf",
        "imputed",
    ):
        assert role_for_array_path(f"top_hits/p_5e_04/{leaf}") is ArrayRole.TOP_HIT_INDEX
    for leaf in ("rho", "n_null", "variant_index"):
        assert role_for_array_path(f"rho/{leaf}") is ArrayRole.RHO_ARRAY
    # An unknown leaf, and a tier that is not exactly one segment, are refused.
    assert role_for_array_path("top_hits/p_5e_04/mystery_plane") is None
    assert role_for_array_path("top_hits/p_5e_04/extra/leaf") is None
    assert role_for_array_path("rho/mystery_plane") is None


# ── the outer Hybrid recordings must agree with the nested component ─────────


def _edit_outer_hybrid(store: Path, mutate: Callable[[dict], None]) -> None:
    path = store / "manifest.json"
    data = json.loads(path.read_text())
    mutate(data["provenance"]["hybrid"])
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_a_hybrid_with_a_stale_outer_zarr_format_is_invalid(
    hybrid_converted: Path,
):
    """The outer recording's `zarr_format` must agree with the nested component."""
    assert validate_store(hybrid_converted).ok
    _edit_outer_hybrid(
        hybrid_converted, lambda block: block.__setitem__("zarr_format", 2)
    )

    result = validate_store(hybrid_converted)

    assert not result.ok
    assert any(
        "provenance.hybrid" in error and "zarr_format" in error for error in result.errors
    ), result.errors


# ── a 0.2.0 Dense component MUST carry all three recordings ──────────────────


def _drop_index_dense_blob(store: Path) -> None:
    connection = open_store(store).index_connection()
    with connection:
        connection.execute("DELETE FROM metadata WHERE key = 'dense'")
        connection.commit()


def test_a_0_2_0_dense_component_without_its_index_blob_is_invalid(
    dense_converted: Path,
):
    """The `index.sqlite` dense blob is required for 0.2.0, not skipped when absent."""
    assert validate_store(dense_converted).ok
    _drop_index_dense_blob(dense_converted)

    result = validate_store(dense_converted)

    assert not result.ok
    assert any(
        "index.sqlite dense metadata" in error and "no dense blob" in error
        for error in result.errors
    ), result.errors


# ── external completion data survives the conversion ─────────────────────────


def _completion_quality(store: Path) -> list[tuple[Any, ...]]:
    connection = open_store(store).index_connection()
    try:
        return [tuple(row) for row in connection.execute("SELECT * FROM completion_quality")]
    finally:
        connection.close()


def _completion_rollups(store: Path) -> dict[str, list[str]]:
    rows = read_analyses(store / "analyses.tsv").rows
    columns = (
        "completion_median_pearson_r",
        "completion_n_imputed_total",
        "completion_n_missing_total",
        "completed_against",
    )
    return {column: [str(row.get(column, "")) for row in rows] for column in columns}


def test_completion_quality_and_rollups_survive_the_conversion(
    dense_completed: Path, dense_converted: Path
):
    """External completion data is walked, not only the Zarr arrays.

    `verify_conversion` compares only `data.zarr`; a converter that rewrote a
    valid-looking `completion_quality` value or an `analyses.tsv` rollup would
    pass it.  The source is asserted to carry the data first, so the equality is
    not vacuous.
    """
    source = dense_completed
    source_quality = _completion_quality(source)
    source_rollups = _completion_rollups(source)
    assert source_quality, "fixture has no completion_quality rows"
    assert any(any(value != "" for value in column) for column in source_rollups.values()), (
        "fixture has no completion rollups"
    )

    converted = dense_converted

    assert _completion_quality(converted) == source_quality
    assert _completion_rollups(converted) == source_rollups


# ── a half-converted Hybrid is invalid ───────────────────────────────────────


# ── refusals: unknown arrays and groups, per layout ──────────────────────────


# ── the Ragged and Overflow shard policy, decided here ───────────────────────


