"""Tests for the Dense-only query shapes a Hybrid store adds.

A Hybrid store answers a lookup in three parts -- the Dense Component's cells,
the shared-axis identifier resolve and each requested Analysis's Overflow
segment -- and only the first is what a reader who queries the reference axis
alone pays. The `_dense_only` twins exist to time that first part on its own,
so the two silent failures they can have are tested here: drawing their
variants from the wrong axis (which asks a smaller question), and reaching
through the Hybrid instead of the component (which times the very work they
exist to separate out).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from benchmarks import _query_shapes, benchmark_store_comparison
from opengwasdb.store_reader.variant_axis import CpraVariantRecord


def _result() -> dict[str, np.ndarray]:
    return {
        "variant_index": np.zeros(1, dtype="int32"),
        "analysis_index": np.zeros(1, dtype="int32"),
        "z": np.ones(1, dtype="float32"),
        "se": np.full(1, 0.1, dtype="float32"),
        "eaf": np.full(1, 0.3, dtype="float32"),
        "association_status": np.array(["observed"], dtype=object),
    }


class _Axis:
    """A variant axis that names every record after its own index."""

    def __init__(self, n_variants: int, in_window: list[int] | None = None) -> None:
        self.n_variants = n_variants
        self.in_window = [0, 1, 2] if in_window is None else in_window
        self.by_index_calls: list[int] = []
        #: The space the axis numbers, which a caller must name (ogquery#13).
        self.index_space = object()

    def by_index(self, index: int, *, expect_space: object) -> Any:
        assert expect_space is self.index_space, "read in another index space"
        self.by_index_calls.append(int(index))
        return SimpleNamespace(alid=f"1:{int(index)}:A:C", variant_index=int(index))

    def range_indices(self, chromosome: str, start: int, end: int) -> np.ndarray:
        return np.asarray(self.in_window)


class _PartialAxis(_Axis):
    """A Dense axis that cannot resolve every drawn index."""

    def by_index(self, index: int, *, expect_space: object) -> Any:
        if int(index) % 4 == 0:
            return None
        return super().by_index(index, expect_space=expect_space)


class _Dense:
    """The Dense Component stand-in: records the calls its patterns make."""

    def __init__(self, n_variants: int) -> None:
        self._variant_axis = _Axis(n_variants)
        self.calls: list[tuple[Any, ...]] = []

    def lookup(self, alids: list[str], analyses: list[str]) -> dict[str, np.ndarray]:
        self.calls.append(("lookup", list(alids), list(analyses)))
        return _result()

    def range_phewas(self, chromosome: str, start: int, end: int) -> dict[str, np.ndarray]:
        self.calls.append(("range_phewas", chromosome, start, end))
        return _result()


class _Hybrid:
    """A Hybrid stand-in whose shared-axis surface fails if a pattern reaches it."""

    def __init__(self, n_panel: int) -> None:
        self._dense = _Dense(n_panel)
        self._dense_to_shared = np.arange(n_panel, dtype="int32")

    @property
    def _variant_axis(self) -> Any:
        raise AssertionError("a Dense-only pattern reached the shared axis")

    def lookup(self, *args: Any) -> dict[str, np.ndarray]:
        raise AssertionError("a Dense-only pattern called the Hybrid's lookup")

    def range_phewas(self, *args: Any) -> dict[str, np.ndarray]:
        raise AssertionError("a Dense-only pattern called the Hybrid's range_phewas")


def test_dense_only_alids_resolve_against_the_panel_and_refuse_a_partial_selection():
    hybrid = _Hybrid(n_panel=1000)
    alids = benchmark_store_comparison.dense_only_alids(hybrid)

    assert len(alids) == _query_shapes.RANDOM_AXIS_SIZE
    partial = _Hybrid(n_panel=1000)
    partial._dense._variant_axis = _PartialAxis(1000)
    with pytest.raises(SystemExit, match="partial selection"):
        benchmark_store_comparison.dense_only_alids(partial)


class _CpraAxis(_Axis):
    """A format-0.4.0 axis: its records are named by CPRA and carry no ALID."""

    def by_index(self, index: int, *, expect_space: object) -> Any:
        assert expect_space is self.index_space, "read in another index space"
        self.by_index_calls.append(int(index))
        position = int(index) + 1
        return CpraVariantRecord(
            variant_index=int(index), chromosome="1", position=position, ref="A", alt="C",
            cpra=f"1:{position}:A:C", rsid=None,
        )


class _CpraStore:
    """A 0.4.0 Store whose top hit and draws all resolve through `_CpraAxis`."""

    def __init__(self, n_variants: int, n_analyses: int) -> None:
        self._variant_axis = _CpraAxis(n_variants)
        self._analyses = {i: {"analysis_id": f"A{i}"} for i in range(n_analyses)}

    def analyses_table(self) -> dict[int, dict[str, Any]]:
        return self._analyses

    def top_hits(self, **_filters: Any) -> dict[str, np.ndarray]:
        return {
            "analysis_index": np.array([0, 0, 1], dtype="int32"),
            "variant_index": np.array([7, 41, 9], dtype="int32"),
            "z": np.array([6.0, -9.5, 20.0], dtype="float32"),
        }

    def close(self) -> None:
        pass


def test_the_selection_names_a_0_4_0_store_s_variants_by_cpra(monkeypatch):
    # A 0.4.0 record has no `alid` (spec §4.0); every draw and the derived PheWAS
    # variant must use the row's own key, or the harness cannot run on any 0.4.0 Store.
    store = _CpraStore(n_variants=1000, n_analyses=200)
    axis = store._variant_axis
    assert not hasattr(axis.by_index(0, expect_space=axis.index_space), "alid")
    monkeypatch.setattr(_query_shapes, "open_benchmark_store", lambda path: (store, None))

    selection = benchmark_store_comparison._resolve_selection(
        benchmark_store_comparison.StoreSpec("cpra", Path("unused")), exposure="A0",
    )

    assert selection["phewas_alid"] == "1:42:A:C", "the exposure's strongest hit, |z| 9.5"
    assert len(selection["random_alids"]) == _query_shapes.RANDOM_AXIS_SIZE
    assert all(alid.endswith(":A:C") for alid in selection["random_alids"])
    assert _query_shapes.regional_alids(axis, ("1", 1, 3)) == ["1:1:A:C", "1:2:A:C", "1:3:A:C"]
    assert len(_query_shapes.resolve_dense_alids(axis, 1000)) == _query_shapes.RANDOM_AXIS_SIZE
    # With no row reader to ask, the probe falls back to the last sampled variant.
    assert _query_shapes.probe_variant_alid(SimpleNamespace(_variant_axis=axis)) == "1:1000:A:C"
