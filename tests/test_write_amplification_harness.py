"""The write-amplification harness's fixture reaches what it measures (#249).

The harness builds a synthetic Ragged component to measure the sequence write
amplification. Its silent failure would be a fixture that never reaches the residual
SE/EAF branches and side tables (round 1 found the first fixture took `se float16` /
`eaf float32` and exercised none of them).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.measure_write_amplification import measure


def test_the_synthetic_reaches_the_residual_paths_and_side_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small flush writes the residual planes, every side table, and a real region peak."""
    from reader_constants import set_reader_constant

    import benchmarks.measure_write_amplification as amp
    import opengwasdb.store_reader.layout as store_layout

    # Several regions in a cheap fixture: a 200-cell shard (one 200-cell inner
    # chunk) with a 200-cell region, so six regions cover 1,200 cells.
    for name in ("RAGGED_SEQUENCE_SHARD_ELEMENTS", "ASSOCIATION_SEQUENCE_CHUNK"):
        set_reader_constant(monkeypatch, store_layout, name, 200)
        monkeypatch.setattr(amp, name, 200)
    payload = measure(
        SimpleNamespace(
            legacy_step=False,
            work=tmp_path / "amp",
            total_cells=1200,
            n_analyses=2,
            n_variants=500,
            seed=0,
            region_cells=200,
        )
    )
    assert payload["encoding"]["se"]["kind"] == "int8_residual"
    assert payload["encoding"]["eaf"]["kind"] == "int8_residual"
    for name in (
        "eaf_baseline",
        "eaf_exception_index",
        "se_coefficients",
        "se_exception_index",
        "z_overflow_index",
    ):
        assert name in payload["arrays"], sorted(payload["arrays"])
    for name in ("eaf_exception_index", "se_exception_index", "z_overflow_index"):
        assert payload["arrays"][name]["final_bytes"] > 0, name
    # The planted exact exceptions make the tables non-empty, not just present.
    assert payload["arrays"]["eaf"]["shards"] == 6
    assert payload["arrays"]["eaf"]["max_writes_one_shard"] == 1
    assert payload["seed"] == 0
    # The fixture really is several regions, and each window's allocation peak is
    # the region's: the SE half allocates at least its float32 error plane, so a
    # peak below `cells x 4 B` is a collapsed or out-of-window measurement -- the
    # failure mode the RSS delta cannot show (#249 r3).
    largest = payload["largest_region_cells"]
    assert largest == 200, payload["region_step_cells"]
    assert payload["eaf_region_alloc_peak_bytes"] > 0, payload
    assert payload["se_region_alloc_peak_bytes"] >= largest * 4, payload[
        "se_region_alloc_peak_bytes"
    ]
    assert payload["region_alloc_peak_bytes"] == max(
        payload["eaf_region_alloc_peak_bytes"], payload["se_region_alloc_peak_bytes"]
    )
    assert payload["region_bytes_per_cell"] >= 4, payload["region_bytes_per_cell"]


def _run(legacy_step: bool) -> dict[str, object]:
    return {
        "legacy_step": legacy_step,
        "commit": "abc1234",
        "shard_elements": 50_000_000,
        "inner_chunk": 200_000,
        "region_cells": 1 << 22,
        "total_cells": 1,
        "n_analyses": 1,
        "n_variants": 1,
        "seed": 0,
        "encoding": {"se": {"kind": "int8_residual"}},
    }


