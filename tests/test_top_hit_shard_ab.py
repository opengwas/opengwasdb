"""The query A/B runners (#246's top-hit shard A/B, #253's interleaved EAF A/B) refuse
to report a comparison that cannot mean anything.

The runners themselves need the heavy-job lock: they open real Store Releases and time
queries on each. What is tested here is what would make them report a plausible wrong
answer: two sides under one label (one side's timings silently overwrite the other's),
and a result digest that misses a value, dtype, shape or NaN-position difference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks._query_ab import digest
from benchmarks.top_hit_shard_ab import main


def test_two_sides_with_the_same_label_are_refused(tmp_path: Path):
    output = str(tmp_path / "out.json")
    with pytest.raises(SystemExit, match="must differ"):
        main(["--config", f"a={tmp_path / 'a'}", "--config", f"a={tmp_path / 'b'}",
              "--output", output])


def test_digest_sees_values_dtype_shape_and_nan_positions() -> None:
    """Two results differ in the digest if they differ in any of those."""
    base = {"z": np.array([1.0, np.nan, 3.0], dtype="float32")}
    assert digest(base) == digest({"z": base["z"].copy()})
    assert digest(base) != digest({"z": np.array([1.0, 3.0, np.nan], dtype="float32")})
    assert digest(base) != digest({"z": np.array([1.0, 2.0, 3.0], dtype="float32")})
    assert digest(base) != digest({"z": np.array([1.0, np.nan, 3.0], dtype="float64")})
    assert digest(base) != digest({"z": np.array([1.0, np.nan], dtype="float32")})
    assert digest(base) != digest({"se": base["z"].copy()})
