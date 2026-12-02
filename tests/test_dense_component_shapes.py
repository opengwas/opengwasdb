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

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from benchmarks import _query_shapes, benchmark_store_comparison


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
