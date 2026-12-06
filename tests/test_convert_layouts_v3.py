"""The remaining-layout converters (#248): Dense Reference-Completed, Ragged, Hybrid.

Under the owner's legacy ruling (1 Dec 2026, #534) the 0.1.0 converter keeps one round
trip, the Dense Observed-Only one in `test_convert_dense_v3.py`. This module keeps what
that round trip cannot see: a completed Dense conversion keeps its completion data
(`completion_quality` and the rollups), which a converter that rewrote them would pass
its own verifier with, and the group leaf maps refuse a member they do not define.
"""

from __future__ import annotations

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

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.dense.complete import complete_dense_store
from opengwasdb.query import query_store
from opengwasdb.store.arrays import open_group, role_for_array_path
from opengwasdb.store.convert import convert_release
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.layout import ArrayRole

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


# ── Hybrid: the fixture spans both components before anything else ───────────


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
        "r2_pred",
    ):
        assert role_for_array_path(f"top_hits/p_5e_04/{leaf}") is ArrayRole.TOP_HIT_INDEX
    # The score plane sits where `imputed` does: the Dense grid and the Ragged sequence (#559).
    assert role_for_array_path("r2_pred") is role_for_array_path("imputed")
    assert role_for_array_path("ragged/r2_pred") is role_for_array_path("ragged/imputed")
    assert role_for_array_path("indexed_subsets/panel/r2_pred") is ArrayRole.INDEXED_SUBSET_PLANE
    assert role_for_array_path("indexed_subsets/r2_pred") is None
    assert role_for_array_path("indexed_subsets/panel/mystery") is None
    for leaf in ("rho", "n_null", "variant_index"):
        assert role_for_array_path(f"rho/{leaf}") is ArrayRole.RHO_ARRAY
    # An unknown leaf, and a tier that is not exactly one segment, are refused.
    assert role_for_array_path("top_hits/p_5e_04/mystery_plane") is None
    assert role_for_array_path("top_hits/p_5e_04/extra/leaf") is None
    assert role_for_array_path("rho/mystery_plane") is None


# ── the outer Hybrid recordings must agree with the nested component ─────────


# ── a 0.2.0 Dense component MUST carry all three recordings ──────────────────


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


