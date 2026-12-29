"""An exact-value table written as its runs arrive, never held whole (#599).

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

`EncodedTable` is its compressed counterpart, for a table whose length is known before its
entries come: an Indexed Variant Subset's side table, re-keyed and merged in bounded key
ranges (`indexed_subsets._merged_runs`), whose arrays carry the subset's compressor. Each
inner chunk is encoded as it fills, by zarr itself through an array of that one chunk with
the shard's inner codecs (`_ChunkEncoder`), and the shard's index records each chunk's
offset and length; a Zarr v2 array, which has no shard, is written a chunk at a time.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import google_crc32c
import numpy as np

from opengwasdb.encoding.codec import EXACT_TABLE_CHUNK
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store_reader.encoding.codec import SparseExactTable
from opengwasdb.store_reader.layout import ArrayRole

__all__ = ["EncodedTable", "StreamedTable", "streamed_tables"]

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
        self.last = _ascending(self.table_type, keys, self.last)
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


@contextmanager
def streamed_tables(
    path: Path, kinds: Mapping[str, type[SparseExactTable]]
) -> Iterator[dict[str, StreamedTable]]:
    """A Dense grid's exact-value tables, by index name, open to take their runs into the
    group at ``path``: finished on leaving, or, on a failure, their partial shards removed."""
    tables = {name: StreamedTable(path, kind, store_arrays.role_for_array_path(name)
                                  or ArrayRole.EXCEPTION_TABLE)
              for name, kind in kinds.items()}
    try:
        yield tables
        group = store_arrays.open_group_for_write(path, "a")
        for table in tables.values():
            table.finish(group)
    except BaseException:
        for table in tables.values():
            table.discard()
        raise


def _ascending(table_type: type[SparseExactTable], keys: np.ndarray, last: int | None) -> int:
    """The run's last key, where its keys ascend from the table's ``last``; else refused."""
    if (last is not None and int(keys[0]) <= last) or bool(np.any(keys[1:] <= keys[:-1])):
        raise ValueError(f"{table_type.what} table: a run's keys do not ascend "
                         "from the table's last")
    return int(keys[-1])


class EncodedTable:
    """One exact-value table of ``length`` entries, its index and value arrays created in
    `group` (the directory `path`) as `write_exact_table` creates them with ``compressor``,
    and written run by run in key order: `add` each run, then `finish`. It holds at most
    one inner chunk of each column beside the run it is given."""

    def __init__(self, group: Any, path: Path, table_type: type[SparseExactTable],
                 role: ArrayRole, length: int, compressor: Any) -> None:
        self.table_type, self.length = table_type, length
        self.columns = [
            _EncodedColumn(store_arrays.create_array(
                group, name, role, shape=(length,), dtype=dtype, compressor=compressor,
                hint=EXACT_TABLE_CHUNK, overwrite=True), path / name, np.dtype(dtype))
            for name, dtype in ((table_type.index_name, "<i8"), (table_type.value_name, "<f4"))
        ]
        self.n = 0
        self.last: int | None = None

    def add(self, keys: np.ndarray, values: np.ndarray) -> None:
        """Append a run: its keys ascend, each above every key before it."""
        if len(keys) != len(values) or self.n + len(keys) > self.length:
            raise ValueError(f"{self.table_type.what} table: a run of {len(keys)} keys and "
                             f"{len(values)} values after {self.n} of {self.length}")
        if not len(keys):
            return
        self.last = _ascending(self.table_type, np.asarray(keys, dtype=np.int64), self.last)
        for column, data in zip(self.columns, (keys, values), strict=True):
            column.add(data)
        self.n += len(keys)

    def finish(self) -> None:
        """Write each column's last chunk, and its shard's index, once every entry is in."""
        if self.n != self.length:
            raise ValueError(f"{self.table_type.what} table: {self.n} of its {self.length} "
                             "entries written")
        for column in self.columns:
            column.finish()

    def discard(self) -> None:
        """Remove the partial shards (a failed build)."""
        for column in self.columns:
            column.discard()


class _EncodedColumn:
    """One column of an `EncodedTable`: its entries gathered into whole inner chunks, each
    encoded and appended to the shard as it fills (Zarr v3), or written to its own chunk
    file (Zarr v2)."""

    def __init__(self, array: Any, path: Path, dtype: np.dtype[Any]) -> None:
        self.array, self.path, self.dtype = array, path, dtype
        self.chunk = int(array.chunks[0])
        self.held: list[np.ndarray] = []
        self.n_held = 0
        self.at = 0
        self.encoder = None if array.shards is None else _ChunkEncoder(array)
        self.part = path.parent / f".{path.name}.encoding"
        self.spans: list[tuple[int, int]] = []
        if self.encoder is not None:
            self.part.write_bytes(b"")

    def add(self, data: np.ndarray) -> None:
        self.held.append(np.asarray(data, dtype=self.dtype))
        self.n_held += len(data)
        while self.n_held >= self.chunk:
            self._emit(self.chunk)

    def finish(self) -> None:
        if self.n_held:
            self._emit(self.n_held)
        if self.encoder is not None:
            self._close_shard()

    def discard(self) -> None:
        self.part.unlink(missing_ok=True)

    def _emit(self, n: int) -> None:
        """Write the first ``n`` held entries, one inner chunk or the array's last."""
        joined = np.concatenate(self.held) if len(self.held) > 1 else self.held[0]
        data, rest = joined[:n], joined[n:]
        self.held, self.n_held = ([rest] if len(rest) else []), len(rest)
        if self.encoder is None:
            self.array[self.at : self.at + n] = data
        else:
            encoded = self.encoder.encode(data)
            offset = self.spans[-1][0] + self.spans[-1][1] if self.spans else 0
            with self.part.open("ab") as handle:
                handle.write(encoded)
            self.spans.append((offset, len(encoded)))
        self.at += n

    def _close_shard(self) -> None:
        if self.at == 0:
            self.part.unlink()
            return
        shard = int(self.array.shards[0])
        if len(self.spans) != shard // self.chunk:
            raise ValueError(f"{self.array.path}: {len(self.spans)} chunks written of the "
                             f"{shard // self.chunk} its shard holds")
        index = np.asarray(self.spans, dtype="<u8")
        with self.part.open("ab") as handle:
            handle.write(index.data)
            handle.write(np.array([google_crc32c.value(index.tobytes())], dtype="<u4").data)
        target = self.path / "c" / "0"
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(self.part, target)


class _ChunkEncoder:
    """An array's inner chunk as its shard stores it, encoded by zarr: written to a
    one-chunk array in memory with the shard's inner codecs and fill value, the chunk at
    the array's edge padded with that fill value as zarr pads it. Only the one `sharding_
    indexed` layout `StreamedTable` writes is taken, whatever its inner compressor."""

    def __init__(self, array: Any) -> None:
        metadata = json.loads(json.dumps(array.metadata.to_dict(), default=str))
        if not (_written_layout(metadata, inner=None) and array.shards[0] % array.chunks[0] == 0):
            raise ValueError(f"{array.path}: not one shard of chunks, its index last; a "
                             "table is streamed only so")
        self.chunk, self.fill = int(array.chunks[0]), array.fill_value
        self.scratch, self.held = store_arrays.inner_chunk_array(array)
        mine = json.loads(json.dumps(self.scratch.metadata.to_dict()["codecs"], default=str))
        if mine != metadata["codecs"][0]["configuration"]["codecs"]:
            raise ValueError(f"{array.path}: its inner codecs are not ones a chunk can be "
                             "encoded with alone")

    def encode(self, data: np.ndarray) -> bytes:
        padded = np.full(self.chunk, self.fill, dtype=data.dtype)
        padded[: len(data)] = data
        self.scratch[:] = padded
        return bytes(self.held["c/0"].to_bytes())


def _one_shard(array: Any, n: int) -> tuple[int, int]:
    """The array's inner chunk and shard, where it is the layout `StreamedTable` writes:
    one shard of uncompressed little-endian chunks, its index last; else refused."""
    metadata = json.loads(json.dumps(array.metadata.to_dict(), default=str))
    chunk, shard = int(array.chunks[0]), int((array.shards or (0,))[0])
    if not (_written_layout(metadata) and n <= shard and shard % chunk == 0):
        raise ValueError(f"{array.path}: not one shard of uncompressed chunks, its index last; "
                         "a spliced table is written only so")
    return chunk, shard


def _written_layout(metadata: dict[str, Any], inner: list[Any] | None = _INNER) -> bool:
    """Whether the array's codecs are the one `sharding_indexed` layout written here: its
    inner codecs ``inner``, or any where ``inner`` is None (`EncodedTable`)."""
    codecs = metadata["codecs"]
    sharding = codecs[0].get("configuration", {}) if len(codecs) == 1 else {}
    return all((codecs[0]["name"] == "sharding_indexed",
                inner is None or sharding.get("codecs") == inner,
                sharding.get("index_codecs") == _INDEX, sharding.get("index_location") == "end",
                metadata["chunk_key_encoding"]["configuration"]["separator"] == "/"))
