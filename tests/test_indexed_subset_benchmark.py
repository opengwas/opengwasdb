"""The #267 Indexed Variant Subset benchmark harness refuses a result that is not exact.

The harness publishes the production measurement only when the indexed answer equals
the ordinary one, field by field. One changed value must make it say so rather than
publish a plausible timing for a wrong answer. The figures themselves are re-run, not
unit-tested.
"""

from __future__ import annotations

import numpy as np

from benchmarks import benchmark_indexed_subset as bench


def test_compare_indexed_to_ordinary_rejects_one_changed_value() -> None:
    ordinary = {
        "variant_index": np.array([1, 4, 7, 9], dtype="int32"),
        "analysis_index": np.full(4, 3, dtype="int32"),
        "z": np.array([0.5, -1.25, np.nan, 2.0], dtype="float32"),
        "se": np.array([0.1, 0.2, 0.3, 0.4], dtype="float32"),
        "eaf": np.array([0.11, np.nan, 0.33, 0.44], dtype="float32"),
        "association_status": np.array(["observed"] * 4),
    }
    subset = np.array([1, 7])
    indexed = {name: values.copy() for name, values in
               bench.subset_ordinary_rows(ordinary, subset).items()}
    assert indexed["variant_index"].tolist() == [1, 7]
    assert bench.compare_indexed_to_ordinary(ordinary, indexed, subset)["exact"] is True

    indexed["z"][0] = np.float32(0.5001)
    result = bench.compare_indexed_to_ordinary(ordinary, indexed, subset)

    assert result["exact"] is False
    assert result["fields"]["z"] is False
    assert result["fields"]["se"] is True
