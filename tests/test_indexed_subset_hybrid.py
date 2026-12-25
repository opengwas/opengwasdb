
"""Indexed Variant Subsets over a Hybrid release (issue #271).

A Hybrid release's Indexed Variant Subset belongs to its self-contained Dense
Component, so it is built and stored at
``<root>/dense/data.zarr/indexed_subsets/<name>``.  A Hybrid-root selector is
answered from that index alone: the Dense Component's panel-local Variant
Indices are remapped through ``dense_to_shared.npy``, the Ragged Overflow is
never read or concatenated, and the ordinary Hybrid query is unchanged.  A
requested canonical ALID that belongs only to the shared/overflow axis fails the
build rather than being silently counted absent -- the plausible-wrong-answer
class this project refuses.

The observed-only fixture is the same union/overflow hybrid
``test_query_metadata_reads`` uses.
"""

from __future__ import annotations

import shutil
from pathlib import Path

# Third-party imports and the shared fixtures this suite reuses from siblings.
import numpy as np
import pytest
import zarr
from test_hybrid_build import (
    HG38_ALID_1,
    HG38_ALID_2,
    HG38_ALID_3,
)
from test_indexed_subset_query import _assert_results_equal, _ordinary_filtered
from test_query_metadata_reads import _hybrid

# Project imports.
from opengwasdb.layouts.dense.indexed_subsets import (
    IndexedSubsetExistsError,
    OverflowOnlyPolicy,
    build_indexed_subset,
    remove_indexed_subset,
    resolve_variant_list,
)
from opengwasdb.query import query_store
from opengwasdb.store_reader.hybrid import dense_component_path, dense_to_shared_path
from opengwasdb.store_reader.indexed import (
    INDEXED_SUBSETS_GROUP,
    IndexedSubsetError,
    IndexedSubsetLayoutError,
    list_indexed_subsets,
    open_indexed_subset,
)
from opengwasdb.validation import validate_store

#: On-panel ALIDs of the ``_hybrid`` fixture (its reference panel).
ON_PANEL = [HG38_ALID_1, HG38_ALID_3]
OFF_PANEL_ALID = HG38_ALID_2
ABSENT_ALID = "1:99999999:A:G"
ASSEMBLY = "GRCh38"


def _write_list(path: Path, alids: list[str]) -> Path:
    path.write_text("\n".join(alids) + "\n", encoding="utf-8")
    return path


def _build(store: Path, name: str, variant_list: Path, **kwargs: object) -> object:
    return build_indexed_subset(
        store, name, variant_list, reference_assembly=ASSEMBLY, **kwargs, n_workers=1
    )


def _analyse(store: Path, analysis_id: str, **kwargs: object) -> dict[str, np.ndarray]:
    with query_store(store) as query:
        return query.analysis(analysis_id, **kwargs)


def _subset_group(store: Path, name: str = "hm3") -> zarr.Group:
    """Open the nested Dense Component's published group for in-place damage."""
    path = dense_component_path(store) / "data.zarr" / INDEXED_SUBSETS_GROUP / name
    return zarr.open_group(str(path), mode="r+", zarr_format=3)


def _shared_indices(store: Path, variant_index: np.ndarray) -> np.ndarray:
    """Map a subset's dense-local Variant Indices onto the shared index space."""
    panel = np.load(dense_to_shared_path(store))
    return panel[np.asarray(variant_index, dtype="int64")].astype("int32")


# ── Observed-Only Hybrid fixtures ───────────────────────────────────────────


@pytest.fixture(scope="module")
def observed_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Observed-Only Hybrid release with no index yet."""
    tmp = tmp_path_factory.mktemp("hybrid_indexed")
    return _hybrid(tmp, tmp)


@pytest.fixture(scope="module")
def indexed_root(observed_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The Hybrid root with one ``hm3`` index over its on-panel ALIDs only."""
    store = observed_root
    _build(store, "hm3", _write_list(tmp_path_factory.mktemp("list") / "hm3.txt", ON_PANEL))
    return store


@pytest.fixture
def root_copy(indexed_root: Path, tmp_path: Path) -> Path:
    """A per-test copy so a destructive failure test cannot poison the module."""
    return shutil.copytree(indexed_root, tmp_path / "hybrid.opengwasdb")


# ── Build placement and discovery ───────────────────────────────────────────


# ── Overflow-only rejection (the load-bearing #271 rule) ────────────────────


def test_hybrid_build_counts_a_truly_absent_alid_but_does_not_fail(
    observed_root: Path, tmp_path: Path
) -> None:
    store = shutil.copytree(observed_root, tmp_path / "absent.opengwasdb")
    result = _build(
        store, "hm3", _write_list(tmp_path / "hm3.txt", [*ON_PANEL, ABSENT_ALID])
    )
    assert result.requested_count == len(ON_PANEL) + 1
    assert result.resolved_count == len(ON_PANEL)
    assert result.absent_count == 1
    assert list_indexed_subsets(store) == ("hm3",)


# ── Overflow-only skip on request (#324) ────────────────────────────────────


def test_hybrid_build_skips_an_overflow_only_alid_on_request(
    observed_root: Path, tmp_path: Path
) -> None:
    """`skip` leaves the Overflow-only ALID out, and counts it separately.

    The three ALIDs exercise the three classes at once: one Dense Component
    variant, one present only on the shared/Overflow axis, and one absent from
    both. The truly absent count must stay separate from the skipped count.
    """
    store = shutil.copytree(observed_root, tmp_path / "skip.opengwasdb")
    result = _build(
        store,
        "hm3",
        _write_list(tmp_path / "hm3.txt", [HG38_ALID_1, OFF_PANEL_ALID, ABSENT_ALID]),
        overflow_only="skip",
    )

    assert result.requested_count == 3
    assert result.resolved_count == 1
    assert result.absent_count == 1, "the truly absent ALID keeps its own count"
    assert result.overflow_only.policy is OverflowOnlyPolicy.SKIP
    assert result.overflow_only.count == 1
    assert result.overflow_only.sample == (OFF_PANEL_ALID,)

    subset = open_indexed_subset(store, "hm3")
    assert subset.n_subset_variants == 1
    assert subset.absent_count == 1
    assert subset.n_overflow_only == 1
    assert subset.overflow_only_sample == (OFF_PANEL_ALID,)
    expected = resolve_variant_list(dense_component_path(store), [HG38_ALID_1])
    np.testing.assert_array_equal(subset.variant_index, expected.variant_index)

    attrs = dict(_subset_group(store).attrs)
    assert attrs["overflow_only_count"] == 1
    assert list(attrs["overflow_only_sample"]) == [OFF_PANEL_ALID]
    assert attrs["absent_count"] == 1

    # The recorded count is what keeps a skipped ALID from reading as resolved.
    del _subset_group(store).attrs["overflow_only_count"]
    refused = validate_store(store)
    assert not refused.ok
    assert any("do not add up" in error for error in refused.errors), refused.errors


def test_ragged_release_is_still_refused_for_build_and_query(tmp_path: Path) -> None:
    from test_ragged_build_ssf import _make_fixture

    from tests.ssf_builds import build_ragged_from_ssf

    manifest, filtered = _make_fixture(tmp_path)
    store = tmp_path / "ragged.opengwasdb"
    build_ragged_from_ssf(
        manifest, filtered, store, store_id="ragged-test", release_id="v1",
        association_coverage="cis_and_signals",
    )
    with pytest.raises(IndexedSubsetError, match="Dense"):
        _build(store, "hm3", _write_list(tmp_path / "hm3.txt", ON_PANEL))
    with query_store(store) as query:
        analysis_id = next(iter(query.analyses_table().values()))["analysis_id"]
        with pytest.raises(IndexedSubsetLayoutError, match="Dense-only"):
            query.analysis(analysis_id, indexed_subset="hm3")


# ── Query: remap, no overflow, no fallback ──────────────────────────────────


def test_hybrid_indexed_query_is_the_ordinary_result_remapped_and_filtered(
    indexed_root: Path,
) -> None:
    subset = open_indexed_subset(indexed_root, "hm3")
    shared = _shared_indices(indexed_root, subset.variant_index)
    for analysis_id in ("trait_a", "trait_b"):
        ordinary = _analyse(indexed_root, analysis_id)
        expected = _ordinary_filtered(ordinary, shared)
        assert len(expected["z"]) > 0, "the filtered ordinary result must be non-empty"
        _assert_results_equal(_analyse(indexed_root, analysis_id, indexed_subset="hm3"), expected)
    # trait_a has an overflow row the subset excludes, so the filter is meaningful.
    assert len(_analyse(indexed_root, "trait_a")["z"]) > len(shared)


# ── Failure semantics: unknown, stale, corrupt, no fallback ─────────────────


# ── Reference-Completed Hybrid fixture ──────────────────────────────────────


# ── Lifecycle: overwrite, removal, atomicity ────────────────────────────────


def test_hybrid_overwrite_and_remove_resolve_the_root(indexed_root: Path, tmp_path: Path) -> None:
    store = shutil.copytree(indexed_root, tmp_path / "lifecycle.opengwasdb")
    with pytest.raises(IndexedSubsetExistsError):
        _build(store, "hm3", _write_list(tmp_path / "again.txt", ON_PANEL))
    _build(store, "hm3", _write_list(tmp_path / "again.txt", ON_PANEL), overwrite=True)
    assert list_indexed_subsets(store) == ("hm3",)
    assert remove_indexed_subset(store, "hm3") is True
    assert list_indexed_subsets(store) == ()
    assert remove_indexed_subset(store, "hm3") is False
    # The authoritative Hybrid path is untouched.
    assert len(_analyse(store, "trait_a")["z"]) > 0


# ── Validation and overview through the Hybrid root ─────────────────────────


def test_hybrid_validation_refuses_a_corrupt_nested_index(root_copy: Path) -> None:
    _subset_group(root_copy).attrs["statistic_profile"] = "z_only"
    result = validate_store(root_copy)
    assert not result.ok
    assert any("hm3" in error for error in result.errors), result.errors


# ── CLI ─────────────────────────────────────────────────────────────────────


