"""Row and band geometry (ld-store §2, §4, §5) against loops over positions, one pair at a time:
what the spec says in words, written the slow way, never by calling the code under test."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from opengwasdb.ld.format.geometry import (
    chromosome_ranges,
    chromosome_ranges_from_counts,
)


@pytest.mark.parametrize("count", [-1])
def test_joined_chromosome_counts_must_be_positive_integers(count) -> None:
    with pytest.raises(ValueError, match=r"chromosome 2.*positive integer"):
        chromosome_ranges_from_counts([("1", 3), ("2", count)])


def test_joined_chromosome_counts_cannot_repeat_a_chromosome() -> None:
    with pytest.raises(ValueError, match="chromosome 1 is not contiguous"):
        chromosome_ranges_from_counts([("1", 3), ("2", 3), ("1", 2)])


# ------------------------------------------------------------------ chromosomes

labels = st.sampled_from(["1", "2", "10", "X"])


def runs_of(chrom: list[str]) -> dict[str, tuple[int, int]] | None:
    """Each label's [first row, last row + 1) by walking the rows; None when a label returns."""
    runs: dict[str, tuple[int, int]] = {}
    for row, name in enumerate(chrom):
        if name not in runs:
            runs[name] = (row, row + 1)
        elif runs[name][1] == row:
            runs[name] = (runs[name][0], row + 1)
        else:
            return None
    return runs


@given(st.lists(labels, max_size=12))
def test_chromosome_ranges_are_the_runs_of_equal_labels(chrom: list[str]) -> None:
    runs = runs_of(chrom)
    if runs is not None:
        assert chromosome_ranges(np.array(chrom, dtype=np.str_)) == runs
    else:
        with pytest.raises(ValueError, match="not contiguous"):
            chromosome_ranges(np.array(chrom, dtype=np.str_))


# ------------------------------------------------------------------ bounded iteration


@pytest.mark.parametrize(
    "dtype",
    [np.dtype("S3")],
    ids=["S"],
)
def test_chromosome_ranges_names_are_str_whatever_the_labels_dtype(dtype: np.dtype) -> None:
    labels = np.array(["21", "21", "22", "X"], dtype=dtype)
    ranges = chromosome_ranges(labels)
    assert ranges == {"21": (0, 2), "22": (2, 3), "X": (3, 4)}
    assert all(type(name) is str for name in ranges)
