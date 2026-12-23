"""A spliced exact-value table written as its runs arrive, never held whole (#599).

A Dense exact-value table (spec §6a) is keyed row-major, so the splice's banded surgery
(`splice_dense`) makes it a band's run of entries at a time, in key order. The table is
stored as one shard of uncompressed inner chunks (`write_exact_table`'s layout: the seam's
`EXCEPTION_TABLE` role, `compressor=None`), and zarr writes a shard only from the whole
array in memory: 24 GB for OGS-00011's 2.02e9-entry `eaf` table, twice over while it was
re-keyed and merged (the audit's ~48 GB).

`StreamedTable` writes the same bytes without the table: each run is appended to the
shard's data section as it comes; `finish` creates the arrays' metadata as
`write_exact_table` does, pads the last inner chunk with the fill value, and appends the
shard index (each chunk's offset and length) and its CRC-32C, as zarr's `sharding_indexed`
codec lays them out with `write_empty_chunks` on, the package's setting. A layout other
than that one (compressed, more than one shard, the index first) is refused, never
written some other way.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import google_crc32c
import numpy as np

from opengwasdb.encoding.codec import EXACT_TABLE_CHUNK
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store_reader.encoding.codec import SparseExactTable
from opengwasdb.store_reader.layout import ArrayRole

__all__ = ["StreamedTable"]

#: The sharding codec's layout `StreamedTable` writes, and no other.
_INNER = [{"name": "bytes", "configuration": {"endian": "little"}}]
_INDEX = [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}]


class StreamedTable:
    """One exact-value table, its index and value arrays, written run by run into `group`
    (the directory `path`) in key order: `add` each run, then `finish`."""

    def __init__(self, path: Path, table_type: type[SparseExactTable], role: ArrayRole) -> None:
        self.path, self.table_type, self.role = path, table_type, role
        self.names: dict[str, np.dtype[Any]] = {table_type.index_name: np.dtype("<i8"),
                                                table_type.value_name: np.dtype("<f4")}
        self.parts = {name: path / f".{name}.splicing" for name in self.names}
        for part in self.parts.values():
            part.write_bytes(b"")
        self.n = 0
        self.last: int | None = None

    def add(self, keys: np.ndarray, values: np.ndarray) -> None:
        """Append a run: its keys ascend, each above every key before it."""
        if len(keys) != len(values):
            raise ValueError(f"{self.table_type.what} table: {len(keys)} keys and "
                             f"{len(values)} values in one run")
        if not len(keys):
            return
        keys = np.asarray(keys, dtype=np.int64)
        if (self.last is not None and int(keys[0]) <= self.last) or bool(
                np.any(keys[1:] <= keys[:-1])):
            raise ValueError(f"{self.table_type.what} table: a run's keys do not ascend "
                             "from the table's last")
        self.last = int(keys[-1])
        for name, data in zip(self.names, (keys, values), strict=True):
            with self.parts[name].open("ab") as handle:
                handle.write(np.ascontiguousarray(data, dtype=self.names[name]).data)
        self.n += len(keys)

    def finish(self, group: Any) -> None:
        """Create both arrays as `write_exact_table` would for the table written, and put
        each one's shard in place."""
        for name, dtype in self.names.items():
            array = store_arrays.create_array(
                group, name, self.role, shape=(self.n,), dtype=str(dtype), compressor=None,
                hint=EXACT_TABLE_CHUNK, overwrite=True,
            )
            self._close(name, array, dtype)

    def discard(self) -> None:
        """Remove the partial shards (a failed splice)."""
        for part in self.parts.values():
            part.unlink(missing_ok=True)

    def _close(self, name: str, array: Any, dtype: np.dtype[Any]) -> None:
        chunk, shard = _one_shard(array, self.n)
        if self.n == 0:
            self.parts[name].unlink()
            return
        fill = np.asarray(array.fill_value, dtype=dtype)
        width = chunk * dtype.itemsize
        index = np.empty((shard // chunk, 2), dtype="<u8")
        index[:, 0] = np.arange(shard // chunk, dtype=np.uint64) * np.uint64(width)
        index[:, 1] = width
        with self.parts[name].open("ab") as handle:
            handle.write(np.full(shard - self.n, fill, dtype=dtype).data)
            handle.write(index.data)
            handle.write(np.array([google_crc32c.value(index.tobytes())], dtype="<u4").data)
        target = self.path / name / "c" / "0"
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(self.parts[name], target)


def _one_shard(array: Any, n: int) -> tuple[int, int]:
    """The array's inner chunk and shard, where it is the layout `StreamedTable` writes:
    one shard of uncompressed little-endian chunks, its index last; else refused."""
    metadata = json.loads(json.dumps(array.metadata.to_dict(), default=str))
    chunk, shard = int(array.chunks[0]), int((array.shards or (0,))[0])
    if not (_written_layout(metadata) and n <= shard and shard % chunk == 0):
        raise ValueError(f"{array.path}: not one shard of uncompressed chunks, its index last; "
                         "a spliced table is written only so")
    return chunk, shard


def _written_layout(metadata: dict[str, Any]) -> bool:
    """Whether the array's codecs are the one `sharding_indexed` layout written here."""
    codecs = metadata["codecs"]
    sharding = codecs[0].get("configuration", {}) if len(codecs) == 1 else {}
    return all((codecs[0]["name"] == "sharding_indexed", sharding.get("codecs") == _INNER,
                sharding.get("index_codecs") == _INDEX, sharding.get("index_location") == "end",
                metadata["chunk_key_encoding"]["configuration"]["separator"] == "/"))
