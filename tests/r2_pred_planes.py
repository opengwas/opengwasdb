"""Turn a completed fixture's stored `imputed` mask into an `r2_pred` plane (#559).

The writers still write `imputed` until #560-#562 convert them, so a test builds the plane the
way the format stores it: in every group that holds `imputed`, a `uint8` `r2_pred` of the same
shape, chunks and shards, fill 255, holding `CODE` where the mask said imputed and 255 elsewhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.convert import _group_paths

#: A code that is neither 0 nor 255, for a cell the writer scored.
CODE = 200


def convert(store: Path) -> list[str]:
    """Replace `imputed` by `r2_pred` wherever the Store holds it; the groups converted."""
    root = store_arrays.open_group_for_write(store / "data.zarr", "a")
    converted: list[str] = []
    for path in ["", *_group_paths(root)]:
        group = root[path] if path else root
        if "imputed" not in group.array_keys():
            continue
        flags = np.asarray(group["imputed"][...])
        codes = np.where(flags == 1, CODE, R2_NONE).astype(np.uint8)
        leaf = f"{path}/r2_pred" if path else "r2_pred"
        store_arrays.create_array(
            group, "r2_pred", store_arrays.role_for_array_path(leaf), data=codes,
            fill_value=R2_NONE, inner_chunk=tuple(_inner(group["imputed"])),
            shards=_shards(group["imputed"]),
        )
        del group["imputed"]
        converted.append(path or "<root>")
    return converted


def _inner(array: Any) -> tuple[int, ...]:
    from opengwasdb.store_reader.arrays import inner_chunk_of

    return tuple(int(c) for c in inner_chunk_of(array))


def _shards(array: Any) -> tuple[int, ...] | None:
    shards = getattr(array, "shards", None)
    return None if shards is None else tuple(int(s) for s in shards)
