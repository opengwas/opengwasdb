"""HM3 extraction in the generic benchmark workload must stay loud (issue #272).

The benchmark measures a default *derived* artifact and reports a missing one as a
non-failing status. The one failure class that must stay loud: a subset that is
present and structurally valid whose extraction then fails is *not* silently
downgraded to "missing".

The release is the Store Reader contract bundle's committed `dense_observed`, copied,
whose Indexed Variant Subset `contract` stands in for `hm3`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import zarr

from benchmarks import _hm3
from opengwasdb.store_reader.indexed import (
    INDEXED_SUBSETS_GROUP,
    IndexedSubsetError,
)

RELEASE = Path(__file__).parent / "store_reader_contract" / "releases" / "dense_observed"


def test_present_but_damaged_subset_raises_rather_than_reading_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Path(shutil.copytree(RELEASE, tmp_path / "store.opengwasdb"))
    monkeypatch.setattr(_hm3, "HM3_SUBSET_NAME", "contract")
    assert _hm3.classify_hm3(store).status == "measured", "the subset must start valid"
    group = zarr.open_group(
        str(store / "data.zarr" / INDEXED_SUBSETS_GROUP / "contract"), mode="r+", zarr_format=3
    )
    del group["se"]
    group.create_array(
        "se",
        shape=(int(group.attrs["n_analyses"]), int(group.attrs["n_subset_variants"])),
        chunks=(1, int(group.attrs["n_subset_variants"])),
        shards=(1, int(group.attrs["n_subset_variants"])),
        dtype="float16",
    )

    with pytest.raises(IndexedSubsetError):
        _hm3.classify_hm3(store)
