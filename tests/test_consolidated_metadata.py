"""Writes refuse a group that consolidated metadata describes (#244 review, finding 1).

zarr-python 3's ``open_group`` reads a Zarr v2 ``.zmetadata`` (or a v3
``consolidated_metadata`` block) in place of the live array metadata whenever
one exists; zarr 2.18 did not. The package never writes consolidated metadata,
and none of its writes -- array creation, deletion, the directory moves `repair`
and the SE fallback make -- update one. Under zarr 3 a write beneath a
consolidated record therefore leaves a release whose next open reads stale
shapes and chunks: the review reproduced a rechunked `eaf_baseline` reopening
with its old `(8,)` chunks and failing to reshape.

So every writable open, and every move, refuses before changing anything when a
consolidated record describes the group, its own or an enclosing group's. Read
opens are unaffected.

A handle opened before the record appeared must refuse too (#244 review round 2,
finding 1). The reviewer replaced an 8-element array with a 3-element one through
such a handle; the record kept shape 8, and a fresh open silently returned
``[0, 1, 2, 0, 0, 0, 0, 0]``. So every metadata write and every delete through a
seam-opened store checks again, whatever API made it: the seam's `create_array`,
`create_group` and `require_group`, zarr's own attribute writes, and ``del``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from opengwasdb.store.arrays import (
    ConsolidatedMetadataError,
    create_array,
    open_group,
    open_group_for_write,
)
from opengwasdb.store_reader.layout import ArrayRole


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under `root`, by relative path, with its bytes."""
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def _consolidate(group_path: Path, zarr_format: int = 2) -> None:
    zarr.consolidate_metadata(str(group_path), zarr_format=zarr_format)
    if zarr_format == 2:
        assert (group_path / ".zmetadata").is_file(), "consolidation wrote no .zmetadata"
    assert zarr.open_group(str(group_path), mode="r").metadata.consolidated_metadata is not None


def _group_with_subgroup(path: Path, zarr_format: int = 2) -> Path:
    """A group holding one array and one subgroup with an array of its own.

    Zarr v2 through the seam, as every build writes it; Zarr v3 through zarr, as
    #245's converter will, uncompressed because the seam's codec is v2-only.
    """
    if zarr_format == 2:
        root = open_group_for_write(path, "w", zarr_format=2)
    else:
        root = zarr.open_group(str(path), mode="w", zarr_format=3)
    kwargs = {"compressor": None} if zarr_format == 3 else {}
    create_array(
        root, "a", ArrayRole.PER_VARIANT, data=np.arange(8, dtype="float32"), hint=2, **kwargs
    )
    sub = root.create_group("sub")
    create_array(
        sub, "b", ArrayRole.PER_VARIANT, data=np.arange(4, dtype="float32"), hint=2, **kwargs
    )
    return path


# ── handles opened before the record appeared (round 2) ──────────────────────


def _codec(zarr_format: int) -> dict[str, Any]:
    return {"compressor": None} if zarr_format == 3 else {}


#: Two ways the package changes metadata through a handle it already holds.
STALE_HANDLE_WRITES: dict[str, Callable[[Any, int], object]] = {
    # The review's reproduction: 8 elements replaced by 3.
    "create_array overwrite": lambda g, f: create_array(
        g,
        "a",
        ArrayRole.PER_VARIANT,
        data=np.arange(3, dtype="float32"),
        hint=2,
        overwrite=True,
        **_codec(f),
    ),
    # Round 3: zarr deletes the chunks beyond the new shape *before* it writes the
    # new metadata, so a check on the metadata write alone fires too late. The
    # review saw [0, 1, 2, 3, 0, 0, 0, 0] read back under the old shape 8.
    "resize shrink": lambda g, f: g["a"].resize((3,)),
}


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("write", sorted(STALE_HANDLE_WRITES))
def test_a_handle_opened_before_consolidation_cannot_change_metadata(
    tmp_path: Path, zarr_format: int, write: str
) -> None:
    path = _group_with_subgroup(tmp_path / "g.zarr", zarr_format)
    group = open_group(path, "r+")
    # Four chunk files, so a shrink to 3 has whole chunks to delete.
    assert group["a"].shape == (8,) and group["a"].chunks == (2,)
    _consolidate(path, zarr_format)
    before = _tree(path)

    with pytest.raises(ConsolidatedMetadataError):
        STALE_HANDLE_WRITES[write](group, zarr_format)

    assert _tree(path) == before
    # The record still describes the release, so a fresh open reads the truth.
    reopened = open_group(path)
    np.testing.assert_array_equal(reopened["a"][:], np.arange(8, dtype="float32"))
    assert sorted(reopened.array_keys()) == ["a"] and sorted(reopened.group_keys()) == ["sub"]


