"""Declaring a release Reference-Completed without completing it, in a test (#521).

A test that asks what a reader does with a completed grid lacking its imputed mask edits
a built Observed-Only release into one that says it is completed. Its manifest and its
store's own record must both say so: a reader holds the two to each other and refuses a
release where they disagree (ogquery#13), before it would reach the mask.
"""

from __future__ import annotations

import json
from pathlib import Path

import zarr


def declare_reference_completed(release: Path) -> None:
    """Make the release (or component) at `release` declare itself Reference-Completed:
    its `manifest.json` and its `data.zarr`'s recorded `completion_state`."""
    path = release / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["completion_state"] = "reference_completed"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    zarr.open_group(str(release / "data.zarr"), mode="r+").attrs[
        "completion_state"
    ] = "reference_completed"
