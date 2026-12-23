"""`splice-release --add` and `validate` refuse a collision record held anywhere but the
Hybrid's root (ADR 0112, #522).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from splice_releases import copied

from opengwasdb.layouts.hybrid.splice import (
    SpliceError,
    plan_splice,
)
from opengwasdb.layouts.hybrid.splice_proof import prove_splice
from opengwasdb.store.collisions import COLLIDED_FILENAME
from opengwasdb.store_reader.guard import ReleaseIdentity
from tests.splice_add_cases import _manifest
from tests.splice_add_cases import replaced as replaced

# ── the collision record ─────────────────────────────────────────────────────


@pytest.mark.parametrize(("side", "artifact"), [
    ("source", "file"), ("increment", "entry"), ("staged", "file"), ("staged", "entry"),
    ("source", "root data"), ("increment", "dense data"),
    ("staged", "root data"), ("staged", "dense data"),
])
def test_splice_refuses_a_collision_record_misplaced_outside_the_hybrid_root(
    replaced: dict[str, Any], splice_seed: Path, splice_increment: Path, tmp_path: Path,
    side: str, artifact: str,
) -> None:
    source, increment, staged = splice_seed, splice_increment, replaced["path"]
    damaged = copied({"source": source, "increment": increment, "staged": staged}[side], tmp_path)
    dense = damaged / "dense"
    where = "dense"
    if artifact == "file":
        np.save(dense / COLLIDED_FILENAME, np.array([], dtype="<u4"))
    elif artifact.endswith("data"):
        holder = damaged if artifact == "root data" else dense
        np.save(holder / "data.zarr" / COLLIDED_FILENAME, np.array([], dtype="<u4"))
        where = "data.zarr/"
    else:
        manifest = _manifest(dense)
        manifest["provenance"].setdefault("build_inputs", {})["source_alid_collisions"] = {
            "n_rows": 0, "kept_unknown": False,
        }
        (dense / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SpliceError, match=f"{where}.*source_alid_collisions.*Hybrid"):
        if side == "staged":
            plan = plan_splice(source, add=increment, drop=["a"])
            manifest = _manifest(damaged)
            identity = ReleaseIdentity(manifest["store_id"], manifest["release_id"])
            prove_splice(plan, damaged, identity)
        else:
            plan_splice(damaged if side == "source" else source,
                        add=damaged if side == "increment" else increment, drop=["a"])


@pytest.mark.parametrize("component", ["", "dense"])
def test_validation_refuses_collision_files_under_data_zarr(
    splice_seed: Path, tmp_path: Path, component: str,
) -> None:
    from opengwasdb.validation import validate_store

    source = copied(splice_seed, tmp_path)
    path = source / component / "data.zarr" / COLLIDED_FILENAME
    np.save(path, np.array([], dtype="<u4"))
    result = validate_store(source)
    assert result.failed() == {"manifest.format_stamp"}
    assert any(f"data.zarr/{COLLIDED_FILENAME}" in error for error in result.errors)
