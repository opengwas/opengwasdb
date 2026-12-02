"""Tests for the reproducible pilot-measurement harness (issue #117 evidence).

The driver (`benchmarks/measure_pilot_releases.py`) is the repository-side
measurement harness ADR 0037's byte tables were missing. A CSR component's cell
count must come from its offsets (associations, not a sparse grid), or the
artifact reports a plausible wrong number.
"""

from __future__ import annotations

import numpy as np
import zarr

from benchmarks.measure_pilot_releases import _csr_cells
from opengwasdb.store_reader.manifest import StoreManifest


def test_csr_cells_count_stored_associations_not_grid_cells(tmp_path):
    """A Ragged CSR component counts its offsets rows, so a sparse store is not
    charged for the empty grid cells a Dense layout would have filled."""
    group = zarr.open_group(str(tmp_path / "data.zarr" / "ragged"), mode="w", zarr_format=2)
    group.create_array("offsets", data=np.asarray([0, 2, 5], dtype="int64"))
    group.create_array("z", data=np.zeros(5, dtype=np.int16), chunks=(3,))

    component = _csr_cells(
        store_path=tmp_path,
        zarr_root=tmp_path / "data.zarr",
        group_name="ragged",
        manifest=_ragged_manifest(),
    )

    assert component["kind"] == "ragged_csr"
    assert component["cells"]["n_analyses"] == 2
    assert component["cells"]["n_cells"] == 5
    assert component["arrays"]["z"]["n_cells"] == 5
    assert component["data_bytes"] > 0


def _ragged_manifest():
    # A minimal Ragged manifest: the driver reads only the encoding block for
    # a CSR component's record, so the rest of the metadata is not exercised
    # here.
    return StoreManifest.from_dict(
        {
            "store_id": "test",
            "release_id": "test-1",
            "format_version": "0.1.0",
            "primary_layout": "ragged",
            "association_coverage": "cis_and_signals",
            "completion_state": "observed_only",
            "reference_assembly": "GRCh38",
            "encoding": {
                "version": 3,
                "z": {"kind": "int16_fixed", "scale": 1024},
                "se": {"kind": "float16"},
                "eaf": {"kind": "absent"},
            },
        }
    )


