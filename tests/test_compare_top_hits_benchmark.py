"""The recovered #312 harness reports two top-hit indexes as different when one value differs.

The full-size comparison is re-run, not unit-tested (owner ruling, 1 Dec 2026).
"""

from __future__ import annotations

import json
from shutil import copytree

import numpy as np
import zarr
from dense_sources import write_release_manifest

from benchmarks.compare_top_hits import main


def _index_store(path):
    root = zarr.open_group(path / "data.zarr", mode="w")
    root.create_array("z", shape=(1, 2050), chunks=(1, 1), shards=(1, 1024), dtype="int16")
    index = root.create_group("top_hits")
    index.attrs["thresholds"] = [5e-8, 5e-6, 5e-4]
    for tier, threshold in (("p_5e_08", 5e-8), ("p_5e_06", 5e-6), ("p_5e_04", 5e-4)):
        group = index.create_group(tier)
        group.attrs.update({"threshold": threshold, "order": "analysis_index,variant_index"})
        arrays = {
            "analysis_index": np.array([0, 1024, 2048], dtype=np.uint32),
            "analysis_offsets": np.searchsorted([0, 1024, 2048], np.arange(2051)),
            "variant_index": np.zeros(3, dtype=np.uint32),
            "z": np.array([6.0, 7.0, -8.0], dtype=np.float32),
            "abs_z": np.array([6.0, 7.0, 8.0], dtype=np.float32),
            "se": np.array([0.1, 0.2, 0.3], dtype=np.float32),
            "eaf": np.array([0.2, 0.4, 0.6], dtype=np.float32),
            "p_value": np.array([1e-9, 1e-10, 1e-12], dtype=np.float64),
        }
        for name, values in arrays.items():
            group.create_array(name, data=values)
    write_release_manifest(path, store_id="index-proof")
    return path


def test_harness_fails_when_one_tier_value_differs(tmp_path):
    """A harness that called two different indexes identical would publish a false proof."""
    inline = _index_store(tmp_path / "inline")
    standalone = copytree(inline, tmp_path / "standalone")
    output = tmp_path / "proof.json"
    assert main([str(inline), str(standalone), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["identical"]

    zarr.open_group(standalone / "data.zarr", mode="r+")["top_hits/p_5e_04/z"][0] = 9.0

    assert main([str(inline), str(standalone), "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert not report["identical"]
    assert report["arrays_differing"]
