"""The post-Pass-2 tail's row-chunk loops parallelise without changing a byte (#221).

The SE fit, measurement, count and rewrite, and the top-hit gather, all walk
independent zarr row chunks. Run across ``--n-workers`` they must produce the
serial path's encoding, coefficients, rewritten plane, exception table and
Top-Hit Indexes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr

from opengwasdb.build import ordered_pool
from opengwasdb.encoding import se as se_module
from opengwasdb.encoding.se import optimise_dense_se_joint
from opengwasdb.store_reader.encoding.plan import EafEncoding, SeEncoding, StoreEncoding, ZEncoding

_PRELIMINARY = StoreEncoding(
    z=ZEncoding("float16"), se=SeEncoding("float16"), eaf=EafEncoding("float32")
)
_ROW_CHUNK = 1000


def _se_group(tmp_path: Path, name: str):
    """A well-fitted six-chunk SE plane with exceptions in two of its chunks.

    Rows 10 and 2500 sit in row chunks 0 and 2; a reduction that consumed the
    chunks out of order would place their side-table rows the other way round.
    """
    group = zarr.open_group(str(tmp_path / name), mode="w", zarr_format=2)
    n_rows = 6000
    eaf = np.linspace(0.05, 0.95, n_rows, dtype=np.float32)[:, None]
    predictor = np.log(2 * eaf * (1 - eaf))
    se = np.exp(-3.0 - 0.5 * predictor).astype(np.float32)
    for row in (10, 2500):
        se[row, 0] = np.float32(np.exp(-3.0 - 0.5 * predictor[row, 0] + 8.0))
    group.create_array("eaf", data=np.asarray(eaf, dtype="float32"), chunks=(_ROW_CHUNK, 1))
    group.create_array("se", data=np.asarray(se, dtype="float32"), chunks=(_ROW_CHUNK, 1))
    group.create_array(
        "z", data=np.asarray(np.ones_like(eaf), dtype="float16"), chunks=(_ROW_CHUNK, 1)
    )
    return group


def _se_snapshot(group) -> dict[str, np.ndarray]:
    return {
        "se": np.asarray(group["se"][:]),
        "coefficients": np.asarray(group["se_coefficients"][:]),
        "exceptions": np.asarray(group["se_exception_index"][:]),
        "exception_values": np.asarray(group["se_exception_value"][:]),
    }


# ── SE: parallel equals serial, and the reduction respects chunk order ──────


def test_se_parallel_matches_serial_across_several_chunks(tmp_path) -> None:
    serial_group = _se_group(tmp_path, "serial.zarr")
    parallel_group = _se_group(tmp_path, "parallel.zarr")

    serial_choice, serial_coefficients = optimise_dense_se_joint(
        serial_group, _PRELIMINARY, n_workers=1
    )
    parallel_choice, parallel_coefficients = optimise_dense_se_joint(
        parallel_group, _PRELIMINARY, n_workers=3
    )

    # The fixture only means anything if the coding was chosen and there are
    # exceptions in more than one row chunk to order.
    assert serial_choice.se.is_residual, "fixture is meaningful only if coding is chosen"
    assert serial_coefficients is not None
    serial = _se_snapshot(serial_group)
    assert len(serial["exceptions"]) >= 2
    assert len(np.unique(serial["exceptions"] // _ROW_CHUNK)) > 1

    assert parallel_choice == serial_choice
    assert parallel_coefficients is not None
    np.testing.assert_array_equal(parallel_coefficients, serial_coefficients)
    parallel = _se_snapshot(parallel_group)
    for name, values in serial.items():
        np.testing.assert_array_equal(parallel[name], values, err_msg=name)


def test_the_se_reduction_is_sensitive_to_chunk_order(tmp_path, monkeypatch) -> None:
    """If the reduction ignored order, this fixture would be indistinguishable.

    The companion parallel-equals-serial test therefore fails for any
    reduction that consumes chunks as they complete.
    """
    ordered = _se_group(tmp_path, "ordered.zarr")
    optimise_dense_se_joint(ordered, _PRELIMINARY, n_workers=1)
    expected = _se_snapshot(ordered)

    real_map = ordered_pool.ordered_map

    def reversed_map(fn, items, n_workers):
        return iter(reversed(list(real_map(fn, items, n_workers))))

    monkeypatch.setattr(se_module, "ordered_map", reversed_map)
    reversed_group = _se_group(tmp_path, "reversed.zarr")
    optimise_dense_se_joint(reversed_group, _PRELIMINARY, n_workers=1)
    got = _se_snapshot(reversed_group)

    assert not np.array_equal(got["exceptions"], expected["exceptions"])


# ── Top-hit index: gather and index identical across workers ────────────────


