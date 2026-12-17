"""The Hybrid finalisation benchmark measures what it says, on a world whose answers are known
(#591).

`benchmarks/benchmark_hybrid_finalisation.py` completes `benchmarks/_hybrid_world.py`'s
worlds with the package's own `complete_hybrid_store` and charges its time to operations.
Its numbers are re-run, not tested; what is tested is that it cannot report a wrong one:
that its phases partition the run, its counters count, and the reference it hands
#592-#594 holds the right cells. The ``tiny`` world (6 Analyses, 4 blocks of 16 sites, one
shard) is built once.

Site ``i`` is at ``2,800,001 + 16 i``. The tiny grid has 268 slots; block ``b`` starts at
``25 + 67 b``, so block 0's crossover sites are ``i`` = 28, 32, 36, 40 (``j`` = 3, 7, 11,
15; 32 and 40 have panel EAF 0.02) and its off-panel control is ``i`` = 41. Worked by
hand from the formulas in `_hybrid_world` (z, then EAF ``0.1 + 0.4 k / 8`` with
``k = (7 i + a) % 9``, then SE ``1 / sqrt(2 N EAF (1 - EAF))``):

- ``a02`` at ``i`` = 28 (block 0, where it has tags, so the Dense pass fills the cell): z
  ``(28*31 + 2*17) % 97 = 29``, ``29 / 97 * 12 - 6 = -2.4124``; ``k = 198 % 9 = 0``, EAF
  0.1; no `SS`, so N is the declared 20,000 and SE ``1 / sqrt(3600) = 1/60``.
- ``a00`` at ``i`` = 32 (a floor site, so a skipped cell; ``a00`` varies its N): z
  ``992 % 97 = 22``, ``-3.2784``; ``k = 224 % 9 = 8``, EAF 0.5; N
  ``20000 - 500 * (32 % 7) = 18000``; SE ``1 / sqrt(9000)``.
- ``a01`` at ``i`` = 41 (the off-panel control): z ``(1271 + 17) % 97 = 27``, ``-2.6598``.
- Every Analysis observes 4 crossover sites in each of 4 blocks: 16 crossovers each, 96 in
  all, and ``a05``, left Observed-Only by name, overwrites no fill.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import pytest

from benchmarks import benchmark_hybrid_finalisation as bench
from benchmarks._hybrid_world import WORKLOADS, build_world

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

#: The codecs' bounds: z is `int16_fixed` at scale 1024; a residual EAF or SE, or float16.
Z_STEP = 1 / 1024


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("hybrid-finalisation")
    world = build_world(root / "world", WORKLOADS["tiny"])
    destination = root / "run" / "completed.opengwasdb"
    destination.parent.mkdir()
    started = time.perf_counter()
    report = bench.complete_once(world, destination, n_workers=1)
    report["external_wall_s"] = time.perf_counter() - started
    report["reference"] = bench.reference(world, destination)
    return report


def _cell(measured: dict[str, Any], case: str) -> dict[str, Any]:
    cell = measured["reference"]["cells"][case]
    assert cell["found"], f"fixture: {case} is a cell the release holds"
    return cell


def test_the_world_reaches_every_case_and_the_release_passes_its_checks(
    measured: dict[str, Any],
) -> None:
    """Each case is present before anything is asserted about it, and the reference's
    release validates and keeps its source's observed view."""
    overwritten = measured["reference"]["records"]["completed.opengwasdb/dense"][
        "crossover_overwritten"]
    assert sum(overwritten["n_imputed"]) > 0, "fixture: a crossover lands on a fill"
    assert sum(overwritten["n_below_floor"]) > 0, "fixture: a crossover lands on a skip"
    failed = [m - s for m, s in zip(overwritten["n_missing"], overwritten["n_below_floor"],
                                    strict=True)]
    assert sum(failed) > 0, "fixture: a crossover lands on a failed cell"
    # 4 blocks x 4 crossover sites, each overwriting a fill or a missing cell.
    assert [i + m for i, m in zip(overwritten["n_imputed"], overwritten["n_missing"],
                                  strict=True)] == [16] * 6
    assert overwritten["n_imputed"][5] == 0 and overwritten["n_below_floor"][5] == 0
    assert measured["counters"]["crossovers_folded"] == 96
    assert measured["counters"]["crossovers_left_out"] == 0
    assert measured["reference"]["validate"] == {"ok": True, "failed": []}
    assert measured["reference"]["observed_view"] == {"passed": True, "failures": []}


def test_each_crossover_carries_its_own_observation_and_n(measured: dict[str, Any]) -> None:
    """The fold writes the source's own value over a fill and over a skipped cell, with its
    N, and the off-panel control stays in the Overflow with its own: literals worked in the
    module docstring, never read from the code under test."""
    fill = _cell(measured, "crossover_onto_fill")
    assert (fill["analysis_id"], fill["cpra"]) == ("a02", "1:2800449:A:G")
    found = fill["found"]
    assert found["association_status"] == "observed" and found["r2_pred"] is None
    assert found["z"] == pytest.approx(-2.4124, abs=Z_STEP)
    assert found["se"] == pytest.approx(1 / 60, rel=2e-3)
    assert found["eaf"] == pytest.approx(0.1, abs=2e-3)
    assert (found["n"], found["n_basis"]) == (20000.0, "analysis_level")

    skipped = _cell(measured, "crossover_onto_skipped")
    assert (skipped["analysis_id"], skipped["cpra"]) == ("a00", "1:2800513:A:G")
    found = skipped["found"]
    assert found["association_status"] == "observed" and found["r2_pred"] is None
    assert found["z"] == pytest.approx(-3.2784, abs=Z_STEP)
    assert found["se"] == pytest.approx(1 / math.sqrt(9000), rel=2e-3)
    assert found["eaf"] == pytest.approx(0.5, abs=2e-3)
    assert (found["n"], found["n_basis"]) == (18000.0, "stored")

    control = _cell(measured, "off_panel_control")
    assert (control["analysis_id"], control["cpra"]) == ("a01", "1:2800657:A:G")
    assert control["found"]["z"] == pytest.approx(-2.6598, abs=Z_STEP)
    # One control a block, each observed by all 6 Analyses: the Overflow is those alone.
    assert (measured["result"]["n_off_panel"], measured["result"]["n_overflow"]) == (4, 24)
    assert _cell(measured, "imputed_fill")["found"]["association_status"] == "imputed"


def test_the_phases_partition_the_run_and_the_counters_count(measured: dict[str, Any]) -> None:
    """Exclusive charges add up to the measured wall time, every category the ticket names
    is charged, and the shard counters are the tiny world's: one shard, 96 cells a plane."""
    charged = sum(phase["wall_s"] for phase in measured["phases"].values())
    # Charged once each: neither double counted (above the wall) nor lost (well below it).
    assert 0.9 * measured["external_wall_s"] <= charged <= measured["external_wall_s"]
    summary = bench.summarise(measured["phases"])
    for category in ("dense_pass.ld_blocks", "mapping", "prior_reads", "encoding",
                     "plane_writes", "side_tables", "n_grid", "records", "indexing",
                     "overflow_rebuild"):
        assert summary[category]["wall_s"] > 0, category
    assert summary["unattributed"]["wall_s"] < 0.2 * charged
    for plane in ("z", "se", "eaf", "r2_pred"):
        assert measured["counters"][f"shard_write.{plane}.cells"] == 96
        assert measured["counters"][f"shard_write.{plane}.shards_touched"] == 1
        assert measured["counters"][f"shard_write.{plane}.coordinates_compared"] == 96
    # The Dense Top-Hit Index is built by the Dense pass and again after the fold (#593).
    assert measured["counters"]["calls.dense_finalise"] == 1
    assert measured["counters"]["calls.dense_top_hits"] == 1


def test_a_reference_that_differs_between_worker_counts_stops_the_run() -> None:
    same = {"digest": "x", "cells": {}}
    runs = [{"n_workers": 1, "reference": same}, {"n_workers": 2, "reference": dict(same)}]
    assert bench.require_one_reference(runs, "w") == same
    runs[1]["reference"] = {"digest": "y", "cells": {}}
    with pytest.raises(SystemExit, match=r"2 worker\(s\) differs from the first in \['digest'\]"):
        bench.require_one_reference(runs, "w")


def test_a_renamed_completion_function_stops_the_harness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A wrapped function that no longer exists is refused before anything runs, so a
    rename cannot leave its time charged to its caller unnoticed."""
    monkeypatch.setattr(bench, "WRAPPED", (
        *bench.WRAPPED, ("opengwasdb.layouts.hybrid.complete", "_no_such_phase", "x", "x"),
    ))
    import opengwasdb.layouts.hybrid.complete as complete

    original = complete._fold_panel_crossovers
    with pytest.raises(AttributeError, match="_no_such_phase"):
        with bench.instrumented(bench.Ledger(tmp_path)):
            pass
    assert complete._fold_panel_crossovers is original, "every wrapper is restored"
