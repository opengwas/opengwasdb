"""One banded parallel pass over a plane (#599), and the read counts that test a pass.

A synthetic grid of 400 rows by 6 Analyses, in two row shards of two column chunks, stands
in for a Store's plane: `read_counts` must see a plane read again, a column at a time, as
read more than once, and read once in bands as once, in every forked worker; `banded_pass`
must read it once, in bands, across the workers, and return each band's result in band
order.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from read_counts import counted_reads

from opengwasdb.encoding import banding
from opengwasdb.store.banded_pass import OpensOnce, RowWindow, banded_pass, grid_bands, read_rows

ROWS, COLS = 400, 6


def _cells() -> np.ndarray:
    return np.random.default_rng(599).integers(0, 2**31, (ROWS, COLS), dtype=np.int32)


@pytest.fixture
def grid(tmp_path: Path) -> Path:
    """A 400 x 6 `z` plane of random codes, in 200-row shards of 100 x 3 chunks."""
    root = tmp_path / "grid.zarr"
    group = zarr.open_group(str(root), mode="w")
    plane = group.create_array("z", shape=(ROWS, COLS), chunks=(100, 3), shards=(200, 6),
                               dtype="int32")
    plane[:] = _cells()
    return root


@dataclass(frozen=True)
class _Sum(OpensOnce):
    """Each band's row sums and the process that read it: a consumer of the one read."""

    root: str

    def band(self, r0: int, r1: int) -> tuple[int, int, np.ndarray]:
        plane = self.opened(lambda: zarr.open_group(self.root, mode="r")["z"])
        held = read_rows({"z": plane}, r0, r1)["z"]
        return r0, os.getpid(), held.sum(axis=1)


def test_a_plane_read_twice_is_counted_twice_and_once_once(
    grid: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In row bands of whole shards: once. Whole, then again a column at a time through
    `oindex`: every chunk once, then once more for each of its three columns."""
    with counted_reads(monkeypatch, tmp_path / "once") as reads:
        plane = zarr.open_group(str(grid), mode="r")["z"]
        for r0 in range(0, ROWS, 200):
            np.asarray(plane[r0 : r0 + 200])
    reads.assert_once(grid, ("z",), tol=1.0)
    assert reads.times(grid, "z") == 1.0
    with counted_reads(monkeypatch, tmp_path / "twice") as reads:
        plane = zarr.open_group(str(grid), mode="r")["z"]
        np.asarray(plane[:])
        for column in range(COLS):
            np.asarray(plane.oindex[:, column])
    assert reads.times(grid, "z") == 4.0
    with pytest.raises(AssertionError):
        reads.assert_once(grid, ("z",))
    assert reads.processes(grid, "z") == {os.getpid()}


def test_a_banded_pass_reads_each_cell_once_across_spawned_workers(
    grid: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four bands, two to a shard, on two forked workers: every band's result, in band
    order; the plane read once, though zarr would read a half shard's neighbours with it
    (`BAND_COALESCE_GAP_BYTES`); the reads split between two processes, neither of them
    this one."""
    bands = [(0, 100), (100, 200), (200, 300), (300, 400)]
    with counted_reads(monkeypatch, tmp_path / "reads", rendezvous=2) as reads:
        results = list(banded_pass(_Sum(str(grid)), bands, 2, what="test", band_bytes=1))
    expected = _cells().sum(axis=1)
    assert [r0 for r0, _, _ in results] == [0, 100, 200, 300]
    assert np.array_equal(np.concatenate([sums for _, _, sums in results]), expected)
    reads.assert_once(grid, ("z",), tol=1.0)
    workers = reads.processes(grid, "z")
    assert len(workers) == 2 and os.getpid() not in workers
    assert workers == {pid for _, pid, _ in results}


@dataclass(frozen=True)
class _Invalid(_Sum):
    """`_Sum`, but rows [200, 300) hold a cell §15 forbids, as an Overflow read refuses it."""

    def band(self, r0: int, r1: int) -> tuple[int, int, np.ndarray]:
        from ogquery.associations.record import InvalidAssociations

        if r0 == 200:
            raise InvalidAssociations(f"Ragged Overflow of {self.root}", np.array([241]),
                                      np.array([5]), np.array([3]))
        return super().band(r0, r1)


def test_a_band_refused_in_a_worker_names_its_cell_and_band_as_inline(grid: Path) -> None:
    """A band's refusal reaches the parent as the band raised it, naming the variant and
    Analysis, on two workers as on one (never `BrokenProcessPool`, #599 review 2), and says
    which pass and band it came from."""
    from ogquery.associations.record import InvalidAssociations

    bands = [(0, 100), (100, 200), (200, 300), (300, 400)]
    refused = []
    for workers in (1, 2):
        with pytest.raises(InvalidAssociations) as caught:
            list(banded_pass(_Invalid(str(grid)), bands, workers, what="test cells",
                             band_bytes=1))
        refused.append(caught.value)
    inline, forked = refused
    assert str(forked) == str(inline) and "variant 241, analysis 5" in str(forked)
    assert getattr(forked, "__notes__", None) == getattr(inline, "__notes__", None) == [
        "test cells: the band of rows [200, 300)"]


def test_one_worker_runs_the_bands_here(grid: Path) -> None:
    results = list(banded_pass(_Sum(str(grid)), [(0, 250), (250, 400)], 1, what="test",
                               band_bytes=1))
    assert {pid for _, pid, _ in results} == {os.getpid()}


def test_bands_follow_the_budget_whole_chunks_and_every_reporting_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A budget of 12 rows over 6 columns at 10-row chunks is one chunk a band; a consumer
    reporting by 25 rows cuts a band at 25 (a 40-row grid)."""
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", banding.BYTES_PER_CELL * COLS * 12)
    assert grid_bands(40, COLS, 10) == [(0, 10), (10, 20), (20, 30), (30, 40)]
    assert grid_bands(40, COLS, 10, cuts=[25]) == [
        (0, 10), (10, 20), (20, 25), (25, 30), (30, 40)]
    assert grid_bands(0, COLS, 10) == []
    # A budget below one chunk's height still reads whole chunks.
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", banding.BYTES_PER_CELL * COLS * 4)
    assert grid_bands(40, COLS, 10)[:2] == [(0, 10), (10, 20)]


def test_a_held_band_answers_only_its_own_rows() -> None:
    window = RowWindow(np.arange(12).reshape(4, 3), 8, (40, 3))
    assert window[9:11].tolist() == [[3, 4, 5], [6, 7, 8]]
    with pytest.raises(IndexError):
        window[7:9]
    row: Any = 8  # a row index, which a window refuses: it holds slices of rows alone
    with pytest.raises(TypeError):
        window[row]
