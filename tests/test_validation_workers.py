"""`validate --n-workers N` spreads each Dense grid's band pass across forked workers (#315).

The parent reads the first band itself, so what the folds load on their first block
is loaded once and inherited, then hands the rest to the ordered fork pool, one band
a task, and adds each band's outcomes in band order. The report is the one a single
process makes, rides included: the subset digests, the EAF exception table's spans,
the Top-Hit folds. This file holds the pool's own behaviour and the two cases of
`worker_passes` that hold it to that: the rich release's two undecodable bands, the
earlier finishing last, and the small release's paged EAF exception table missing an
entry a worker's band needs.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from shutil import copytree
from typing import Any

import pytest
from worker_passes import (
    MIN_BANDS,
    RICH,
    WORKERS,
    Case,
    _bands,
    _failed,
    _Finished,
    _grid,
    _narrow,
    _reads_bands,
    _report,
    assert_the_same_report,
    cases_of,
    worker_floor_pinned,
)

from opengwasdb.validation import run, scans, validate_store

_pinned = worker_floor_pinned()
case = cases_of("rich_seed", "small_seed", "residual_ragged")


@pytest.fixture(scope="module")
def residual_ragged(residual_ragged_scenario: Any) -> Path:
    """The residual Ragged release: two Analyses of 604 cells, residual SE, an imputed
    mask and an EAF plane."""
    return Path(residual_ragged_scenario.completed)


def test_the_report_is_the_same_at_one_and_several_workers(case: tuple[Path, Case]) -> None:
    assert_the_same_report(*case)


# ── The reduction is in band order ───────────────────────────────────────────


def test_bands_are_added_in_band_order_whatever_order_workers_finish_in(
    tmp_path: Path, small_seed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two bands cannot be read, each in its own words; the first of them in band order
    is made to finish after the second. The report names the first: added in the
    order the workers finished, it would name the second."""
    store = copytree(small_seed, tmp_path / "store.opengwasdb")
    n_bands = 2 * WORKERS + 1
    rows = int(_grid(store)["z"].shape[0]) // n_bands + 1
    _narrow(monkeypatch, store, rows)
    assert _bands(store) == [n_bands], "every band past the parent's must be in flight at once"
    unreadable = frozenset({2, 5})
    _reads_bands(monkeypatch, rows, _Finished(n_bands), unreadable=unreadable)
    serial = _report(store, 1)
    finished = _Finished(n_bands)
    _reads_bands(monkeypatch, rows, finished, slow=2, after=5, unreadable=unreadable)

    spread = _report(store, WORKERS)

    done = list(finished.order[: finished.count.value])
    assert done.index(5) < done.index(2), f"band 2 must finish after band 5: {done}"
    assert {pid for pid in finished.pids if pid} - {os.getpid()}, "workers must read bands"
    [message] = [f[3] for f in serial if f[0] == "associations.decodable"]
    assert message == "validation failed: band 2's chunks cannot be read"
    assert spread == serial


def test_a_hybrid_analysis_summed_over_its_components_reports_the_same_at_several_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`associations.z_plausible` sums a Hybrid Analysis's counts over its Dense
    Component and Overflow (#510). The Dense grid's bands are read across workers and
    added in band order before the sum, so the one finding, 999 Dense rows all at 5e-8
    beside an Overflow at 20%, is the one a single process reports."""
    from test_z_plausibility import _ON_PANEL, _SPLIT, _SPLIT_CLEAN, _hybrid_store

    from opengwasdb.validation.rules import z_plausibility as zp

    store = _hybrid_store(tmp_path, split=_SPLIT, clean=_SPLIT_CLEAN)
    _narrow(monkeypatch, store, _ON_PANEL // MIN_BANDS)
    bands = _bands(store)
    assert bands and min(bands) >= MIN_BANDS, f"the grid must span {MIN_BANDS} bands: {bands}"

    serial = _report(store, 1)
    spread = _report(store, WORKERS)

    assert _failed(spread) == {zp.RULE}
    assert spread == serial
    [message] = [message for rule, _, _, message, _ in spread if rule == zp.RULE]
    assert "'split': 52.0% of 2,499 observed associations at 5e-8" in message


def test_a_worker_that_dies_fails_the_run_naming_its_band(
    tmp_path: Path, rich_seed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker killed mid-band -- for memory, say -- fails the run: no Store finding is
    made of a read that never finished, and the band it was reading is named."""
    store = copytree(rich_seed, tmp_path / "store.opengwasdb")
    _narrow(monkeypatch, store, RICH)
    assert min(_bands(store)) >= MIN_BANDS
    read, driver = scans.GridSplit.read, os.getpid()

    def dies(self: scans.GridSplit, unit: scans.GridBand) -> scans.Block:
        if unit.r0 == RICH and os.getpid() != driver:
            os._exit(1)
        return read(self, unit)

    monkeypatch.setattr(scans.GridSplit, "read", dies)

    awaited = r"waiting for the result of band 1 \(rows 20 to 40\)"
    with pytest.raises(run.WorkerLost, match=awaited):
        validate_store(store, n_workers=WORKERS)


def test_a_fork_the_host_refuses_fails_the_run(
    tmp_path: Path, rich_seed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host out of processes refuses the pool's fork: the run fails, saying no band
    was handed out -- the pool forks its workers as it is made, on the thread that
    makes it (#594), before the pass takes its first band; no Store finding is made of
    a read never begun."""
    store = copytree(rich_seed, tmp_path / "store.opengwasdb")
    _narrow(monkeypatch, store, RICH)
    assert min(_bands(store)) >= MIN_BANDS

    def refused() -> int:
        raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")

    monkeypatch.setattr(os, "fork", refused)

    awaited = r"pool failed \(BlockingIOError\(11, .*\)\) before any band was handed to it$"
    with pytest.raises(run.PoolFailure, match=awaited):
        validate_store(store, n_workers=WORKERS)


def test_no_workers_is_refused_before_anything_is_read(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="n_workers must be at least 1, got 0"):
        validate_store(tmp_path / "absent.opengwasdb", n_workers=0)
