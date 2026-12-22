"""The residual `eaf` encode's row bands run across a memory-sized pool (#320).

The encode transposes the staged `float32` grid into three outputs: the
per-variant baseline, the `int8` residual plane and the exception table, a band
of rows per worker. A band's table is one run of a table sorted by flat
position, and `eaf_exception_table` refuses runs assembled out of order, so a
parent that concatenated them in completion order fails rather than writing a
table whose positions point at other cells.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import opengwasdb.encoding.memory as memory
import opengwasdb.layouts.dense.build_vcf as dense_build
from opengwasdb.encoding import StoreCodec
from opengwasdb.store_reader.encoding.plan import EafEncoding, SeEncoding, StoreEncoding, ZEncoding

_N_VARIANTS = 600
_ANALYSES = ("a", "b", "c")
#: Rows per band: three of them over the fixture's axis.
_BAND_ROWS = 200
_N_BANDS = _N_VARIANTS // _BAND_ROWS


def _residual_codec() -> StoreCodec:
    return StoreCodec(
        StoreEncoding(
            z=ZEncoding("float16"),
            se=SeEncoding("float16"),
            eaf=EafEncoding("int8_residual", residual_range=0.5),
        )
    )


# ── The memory budget that bounds the pool (#320) ────────────────────────────
#
# The cap is arithmetic between a reading of the host's memory and a band's
# size, so it is checked where it is decided rather than through a build.


def _one_worker() -> int:
    """Bytes one worker costs the budget for a fixture band: the fork's floor and
    the band's cells, and the two encoded bands the parent may hold for it."""
    return memory.worker_bytes(
        dense_build._eaf_band_bytes(len(_ANALYSES), _BAND_ROWS)
    ) + memory.RESULTS_HELD_PER_WORKER * dense_build._eaf_band_result_bytes(
        len(_ANALYSES), _BAND_ROWS
    )


def _host(monkeypatch: pytest.MonkeyPatch, available: int | None, parent: int) -> None:
    """A host with `available` bytes available, and a parent holding `parent`."""
    monkeypatch.setattr(memory, "available_memory_bytes", lambda path=memory.MEMINFO: available)
    monkeypatch.setattr(memory, "resident_bytes", lambda path=memory.SELF_STATUS: parent)


def _encode_pool(caplog: pytest.LogCaptureFixture, requested: int) -> int:
    with caplog.at_level(logging.INFO, logger=memory.log.name):
        return dense_build._eaf_encode_pool(_fake_context(), requested)


def test_a_budget_below_one_band_warns_and_still_runs_one_worker(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The overrun the cap exists for: less than a worker's worth of the quarter.

    One worker is still one band, so the encode runs -- but it runs into a
    budget it does not fit, and that is a warning, not a line of progress.
    """
    _host(monkeypatch, memory.MEMORY_BUDGET_DIVISOR * _one_worker() // 2, 0)

    assert _encode_pool(caplog, 3) == 1, "the floor is one worker, never zero"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("which will overrun it" in message for message in warnings), warnings


def test_an_unreadable_meminfo_runs_one_worker_and_says_why(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _host(monkeypatch, None, 0)

    assert _encode_pool(caplog, 3) == 1
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("meminfo" in message and "one worker" in message for message in warnings), warnings


class _Plane:
    """A stand-in for the `eaf` array the parent writes bands into."""

    def __init__(self, shape: tuple[int, int]) -> None:
        self.codes = np.zeros(shape, dtype=np.int8)

    def __setitem__(self, key: slice, value: np.ndarray) -> None:
        self.codes[key] = value


class _Grid:
    """A stand-in for the staged `float32` grid: plausible frequencies, band at a time."""

    def __init__(self, n_analyses: int) -> None:
        self.n_analyses = n_analyses

    def __getitem__(self, key: slice) -> np.ndarray:
        rows = np.linspace(0.05, 0.95, key.stop - key.start)[:, None]
        return np.repeat(rows, self.n_analyses, axis=1).astype(np.float32)


def _fake_context() -> object:
    """A context over the stand-in grid: no store, three bands, three Analyses."""
    return dense_build._EafBandContext(
        staging=_Grid(len(_ANALYSES)),
        codec=_residual_codec(),
        n_analyses=len(_ANALYSES),
        band_rows=_BAND_ROWS,
        n_variants=_N_VARIANTS,
    )


def test_the_bands_run_on_the_pool_the_budget_sized(monkeypatch: pytest.MonkeyPatch) -> None:
    """The band loop forks the workers the budget allows, not the ones asked for."""
    seen: list[int] = []
    real = dense_build.ordered_map

    def spy(fn, items, n_workers, **kwargs):
        seen.append(n_workers)
        return real(fn, items, n_workers, **kwargs)

    _host(monkeypatch, memory.MEMORY_BUDGET_DIVISOR * 2 * _one_worker(), 0)
    monkeypatch.setattr(dense_build, "ordered_map", spy)
    plane = _Plane((_N_VARIANTS, len(_ANALYSES)))
    baseline = np.full(_N_VARIANTS, np.nan, dtype=np.float32)

    tables = dense_build._write_eaf_bands(plane, baseline, _fake_context(), 0.0, n_workers=3)

    assert len(tables) == _N_BANDS
    assert np.isfinite(baseline).all(), "the bands' baselines were not written"
    assert seen == [2], f"the encode did not run on the pool the budget sized: {seen}"


def test_a_band_of_the_wrong_length_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The parent knows where a band ends, so a short result cannot land beside it."""
    real = dense_build._encode_eaf_band

    def truncating(context: object, r0: int) -> object:
        band = real(context, r0)
        return dense_build._EncodedEafBand(
            start=band.start,
            codes=band.codes,
            baseline=band.baseline[:-1],
            exceptions=band.exceptions,
        )

    monkeypatch.setattr(dense_build, "_encode_eaf_band", truncating)
    plane = _Plane((_N_VARIANTS, len(_ANALYSES)))
    with pytest.raises(ValueError, match="rows"):
        dense_build._write_eaf_bands(
            plane,
            np.full(_N_VARIANTS, np.nan, dtype=np.float32),
            _fake_context(),
            0.0,
            n_workers=1,
        )


# ── a band write's side tables, written as their runs are released (#599 round 3) ─────


def _runs(starts: list[int], length: int) -> list[Any]:
    from opengwasdb.store_reader.encoding.codec import EafExceptionTable

    return [EafExceptionTable(index=np.arange(s, s + length, dtype=np.int64),
                              value=np.arange(s, s + length, dtype=np.float32) / 7)
            for s in starts]


def test_a_side_table_is_written_from_its_runs_as_they_are_released(tmp_path: Path) -> None:
    """OGS-00011's band write held 2.02 G EAF exceptions (24 GB) as one run a band, then
    laid them end to end into one more copy to write them: its parent peaked at 91.3 GiB,
    36 GiB over what it held. The table is written from its runs, each released as it is
    copied, and stores what the runs laid end to end store."""
    import zarr

    from opengwasdb.encoding.codec import table_end_to_end, write_exact_table
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.store_reader.encoding.codec import EafExceptionTable

    starts = [0, 50, 10_000, 10_040, 2_000_000]
    expected = zarr.open_group(str(tmp_path / "a"), mode="w", zarr_format=3)
    write_exact_table(table_end_to_end(EafExceptionTable, _runs(starts, 30)), expected)
    tables = dense_complete._BandTables(eaf_exceptions=_runs(starts, 30))
    written = zarr.open_group(str(tmp_path / "b"), mode="w", zarr_format=3)
    dense_complete._write_side_tables(written, tables, eaf=True)
    assert tables.eaf_exceptions == [], "each run released once written"
    for name in ("eaf_exception_index", "eaf_exception_value"):
        assert (tmp_path / "a" / name / "zarr.json").read_bytes() == (
            tmp_path / "b" / name / "zarr.json").read_bytes()
        np.testing.assert_array_equal(written[name][:], expected[name][:])
    assert written["eaf_exception_index"].shape == (150,)
    assert written["z_overflow_index"].shape == (0,)


def test_side_table_runs_out_of_order_are_refused(tmp_path: Path) -> None:
    import zarr

    from opengwasdb.layouts.dense import complete as dense_complete

    group = zarr.open_group(str(tmp_path), mode="w", zarr_format=3)
    for starts in ([100, 0], [0, 29]):  # out of order; overlapping at the seam
        tables = dense_complete._BandTables(eaf_exceptions=_runs(starts, 30))
        with pytest.raises(ValueError, match="sorted and unique"):
            dense_complete._write_side_tables(group, tables, eaf=True)
