"""The store-comparison harness's identity check refuses an incomplete result.

The harness is the instrument epic #240 measures with; a result missing an array
must fail its identity digest loudly, never digest as if the array were empty.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.benchmark_store_comparison import (
    result_digests,
)
from opengwasdb.store_reader.stats import association_statistics


def _result(
    z: list[float], eaf: list[float] | None = None
) -> dict[str, np.ndarray]:
    n = len(z)
    z_plane, se_plane = np.asarray(z, dtype="float32"), np.full(n, 0.5, dtype="float32")
    derived = association_statistics(z_plane, se_plane)
    return {
        "variant_index": np.arange(n, dtype="int32"),
        "analysis_index": np.zeros(n, dtype="int32"),
        "z": z_plane,
        "se": se_plane,
        "beta": derived.beta,
        "pval": derived.pval,
        "eaf": np.asarray(eaf if eaf is not None else [0.3] * n, dtype="float32"),
        "association_status": np.array(["observed"] * n, dtype=object),
    }


def test_result_digests_rejects_a_result_missing_an_array():
    result = _result([1.0])
    del result["eaf"]

    with pytest.raises(SystemExit, match="missing array"):
        result_digests(result)


_SELECTION = {
    "exposure_analysis_id": "e",
    "phewas_alid": "1:5:A:C",
    "region": {"chrom": "1", "start": 1, "end": 10},
    "random_alids": ["1:2:A:G"],
    "random_analyses": ["a"],
    "regional_alids": ["1:3:C:T", "1:4:A:T"],
}


