"""One banded parallel pass over a plane (#599), and the read counts that test a pass.

A synthetic grid of 40 rows by 6 Analyses stands in for a Store's plane: `read_counts`
must see a plane read twice as twice and once as once, however the reads are cut, and in
every spawned worker; `banded_pass` must read it once, in bands, across the workers, and
return each band's result in band order.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import zarr
from read_counts import counted_reads

from opengwasdb.encoding import banding
from opengwasdb.store.banded_pass import OpensOnce, RowWindow, banded_pass, grid_bands, read_rows

ROWS, COLS = 40, 6


@pytest.fixture
def grid(tmp_path: Path) -> Path:
    """A 40 x 6 `z` plane, chunked 10 x 3, its cells numbered."""
    root = tmp_path / "grid.zarr"
    group = zarr.open_group(str(root), mode="w")
    plane = group.create_array("z", shape=(ROWS, COLS), chunks=(10, 3), dtype="int32")
    plane[:] = np.arange(ROWS * COLS, dtype=np.int32).reshape(ROWS, COLS)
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
    """Whole, then again column by column through `oindex`: two reads of every cell. A
    first read in row bands is one."""
    with counted_reads(monkeypatch, tmp_path / "once") as reads:
        plane = zarr.open_group(str(grid), mode="r")["z"]
        for r0 in range(0, ROWS, 7):
            np.asarray(plane[r0 : r0 + 7])
    assert reads.times_read(grid, "z") == 1
    with counted_reads(monkeypatch, tmp_path / "twice") as reads:
        plane = zarr.open_group(str(grid), mode="r")["z"]
        np.asarray(plane[:])
        for column in range(COLS):
            np.asarray(plane.oindex[:, column])
    assert reads.times_read(grid, "z") == 2
    assert reads.processes(grid, "z") == {os.getpid()}


def test_a_banded_pass_reads_each_cell_once_across_spawned_workers(
    grid: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four bands on two workers: every band's result, in band order; every cell read once;
    the reads split between two processes, neither of them this one."""
    bands = [(0, 10), (10, 20), (20, 30), (30, 40)]
    with counted_reads(monkeypatch, tmp_path / "reads", rendezvous=2) as reads:
        results = list(banded_pass(_Sum(str(grid)), bands, 2, what="test", band_bytes=1))
    expected = np.arange(ROWS * COLS).reshape(ROWS, COLS).sum(axis=1)
    assert [r0 for r0, _, _ in results] == [0, 10, 20, 30]
    assert np.array_equal(np.concatenate([sums for _, _, sums in results]), expected)
    assert reads.times_read(grid, "z") == 1
    workers = reads.processes(grid, "z")
    assert len(workers) == 2 and os.getpid() not in workers
    assert workers == {pid for _, pid, _ in results}


def test_one_worker_runs_the_bands_here(grid: Path) -> None:
    results = list(banded_pass(_Sum(str(grid)), [(0, 25), (25, 40)], 1, what="test",
                               band_bytes=1))
    assert {pid for _, pid, _ in results} == {os.getpid()}


def test_bands_follow_the_budget_whole_chunks_and_every_reporting_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A budget of 12 rows over 6 columns at 10-row chunks is one chunk a band; a consumer
    reporting by 25 rows cuts a band at 25."""
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", banding.BYTES_PER_CELL * COLS * 12)
    assert grid_bands(ROWS, COLS, 10) == [(0, 10), (10, 20), (20, 30), (30, 40)]
    assert grid_bands(ROWS, COLS, 10, cuts=[25]) == [
        (0, 10), (10, 20), (20, 25), (25, 30), (30, 40)]
    assert grid_bands(0, COLS, 10) == []


def test_a_held_band_answers_only_its_own_rows() -> None:
    window = RowWindow(np.arange(12).reshape(4, 3), 8, (40, 3))
    assert window[9:11].tolist() == [[3, 4, 5], [6, 7, 8]]
    with pytest.raises(IndexError):
        window[7:9]
    with pytest.raises(TypeError):
        window[8]  # type: ignore[index]
