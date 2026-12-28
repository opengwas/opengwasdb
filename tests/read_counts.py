"""Count the bytes a pass reads of a Store's planes, in this process and in every worker
its fork pool starts (#599; CONTRIBUTING, "Reads are counted in tests").

`counted_reads` wraps zarr's one read of a stored file, `zarr.storage._local._get`, and
records how many bytes each read returned, from which file, in which process. A forked
worker inherits the wrap, so its reads are counted as the parent's are; each process
appends to its own file.

Bytes, not elements, because a plane is stored in chunks: a read of one column decodes the
whole chunk it sits in, so a pass reading a column at a time reads each chunk once for
every column of it, and only the bytes show it (the #599 audit scored the answer proof 1x
by elements and 24x by bytes). `Reads.times` is the bytes read of a plane over its bytes on
disk: about 1 for a plane read once, 2 for a re-read. A shard's index, which a read of
any part of the shard reads again, is left out of both: chunk bytes are what a pass reads
once or more than once. A fixture must
store each plane in at least two row shards and two column chunks (`rechunked`), or a
re-read of a column, or a band read twice, can hide inside one chunk.

A small Store's bands take less time than a worker takes to start, so one worker could take
them all and a split would be luck. With ``rendezvous=n``, each worker's first band of a
`banded_pass` waits until ``n`` workers have begun one (or a minute has passed): a pass that
runs its bands in one process, or on one worker, still shows as one.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
import zarr.storage._local as local_store
from zarr.abc.store import SuffixByteRequest

#: The arrays of a Dense grid a pass reads.
PLANES = ("z", "se", "eaf", "imputed", "r2_pred", "n", "se_exact")
#: A Hybrid's Overflow planes, a row per association (`group_path` ``data.zarr/ragged``).
OVERFLOW = ("variant_index", "z", "se", "eaf", "n", "se_exact")


@dataclass(frozen=True)
class Reads:
    """The reads `counted_reads` recorded, in every process."""

    directory: Path

    def _rows(self) -> list[tuple[int, str, int]]:
        """Each chunk read: its process, file and bytes, a shard's index left out."""
        found = []
        for log in sorted(self.directory.glob("*.tsv")):
            for line in log.read_text(encoding="utf-8").splitlines():
                pid, path, kind, size, _ = line.split("\t")
                if kind == "index":
                    continue
                if kind == "whole":
                    size = str(int(size) - _index_bytes(Path(path).parents[_depth(path)]))
                found.append((int(pid), path, int(size)))
        return found

    def _of(self, release: Path, plane: str) -> list[tuple[int, str, int]]:
        prefix = f"{Path(release).resolve() / plane}/"
        return [row for row in self._rows() if row[1].startswith(prefix)]

    def bytes_read(self, release: Path, plane: str) -> int:
        """The bytes read of ``release``'s array at ``plane``, a path below the release
        (``dense/data.zarr/z``), metadata aside."""
        return sum(size for _, _, size in self._of(release, plane))

    def times(self, release: Path, plane: str) -> float:
        """The plane's bytes read over its bytes on disk: 0 unread, about 1 read once."""
        return self.bytes_read(release, plane) / chunk_bytes(Path(release) / plane)

    def processes(self, release: Path, plane: str) -> set[int]:
        """The processes that read the plane."""
        return {pid for pid, _, _ in self._of(release, plane)}

    def chunk_reads(self, release: Path, plane: str, *, workers_only: bool = False,
                    processes: set[int] | None = None) -> Counter[tuple[int, ...]]:
        """How often each stored chunk of the plane was read, by its chunk coordinates in
        the whole array: a read covering a chunk's payload in its shard (the shard's index
        says where) counts as one read of that chunk. Unlike `times`, a chunk read twice
        cannot be offset by another left unread. ``workers_only`` counts the forked
        workers' reads alone, not this process's; ``processes``, those processes' alone."""
        array = Path(release).resolve() / plane
        counts: Counter[tuple[int, ...]] = Counter()
        for log in sorted(self.directory.glob("*.tsv")):
            for line in log.read_text(encoding="utf-8").splitlines():
                pid, path, kind, size, start = line.split("\t")
                if kind == "index" or not path.startswith(f"{array}/"):
                    continue
                if workers_only and int(pid) == os.getpid():
                    continue
                if processes is not None and int(pid) not in processes:
                    continue
                first = 0 if kind == "whole" else int(start)
                for coords, offset, length in _payloads(array, Path(path)):
                    if first <= offset and offset + length <= first + int(size):
                        counts[coords] += 1
        return counts

    def assert_once(self, release: Path, planes: tuple[str, ...], tol: float = 1.1) -> None:
        """Each of ``planes`` read, and at most once: within ``tol`` of its bytes on disk,
        which the shard indexes a banded read takes again carry it a little past."""
        times = {plane: round(self.times(release, plane), 3) for plane in planes}
        assert all(0 < t <= tol for t in times.values()), (str(release), times)


def chunk_bytes(plane: Path) -> int:
    """A stored array's chunk bytes: its files', less its metadata and each shard's index."""
    files = [f for f in plane.rglob("*") if f.is_file() and f.name != "zarr.json"]
    return sum(f.stat().st_size for f in files) - len(files) * _index_bytes(plane)


def _index_bytes(plane: Path) -> int:
    """The bytes of each shard's index of the array at ``plane``; 0 for one not sharded."""
    import json

    meta = json.loads((plane / "zarr.json").read_text(encoding="utf-8"))
    codec = meta["codecs"][0]
    if codec["name"] != "sharding_indexed":
        return 0
    shard = meta["chunk_grid"]["configuration"]["chunk_shape"]
    inner = codec["configuration"]["chunk_shape"]
    chunks = int(np.prod([-(-s // c) for s, c in zip(shard, inner, strict=True)]))
    checksum = any(c["name"] == "crc32c" for c in codec["configuration"]["index_codecs"])
    return 16 * chunks + (4 if checksum else 0)


def _payloads(array: Path, shard: Path) -> list[tuple[tuple[int, ...], int, int]]:
    """Each stored chunk of a shard file: its coordinates in the whole array, and where its
    payload lies in the file, from the shard's index (C order of the shard's chunks; an
    unwritten chunk is left out). An unsharded file is its one chunk."""
    import json

    meta = json.loads((array / "zarr.json").read_text(encoding="utf-8"))
    index = shard.relative_to(array).parts[1:]
    where = tuple(int(i) for i in index)
    codec = meta["codecs"][0]
    if codec["name"] != "sharding_indexed":
        return [(where, 0, shard.stat().st_size)]
    outer = meta["chunk_grid"]["configuration"]["chunk_shape"]
    inner = codec["configuration"]["chunk_shape"]
    per = [o // i for o, i in zip(outer, inner, strict=True)]
    size = _index_bytes(array)
    data = shard.read_bytes()
    table = np.frombuffer(data[len(data) - size:][: 16 * int(np.prod(per))], dtype="<u8")
    found = []
    for ordinal, (offset, length) in enumerate(table.reshape(-1, 2).tolist()):
        if offset == 2**64 - 1:
            continue
        local = np.unravel_index(ordinal, per)
        coords = tuple(int(w * p + c) for w, p, c in zip(where, per, local, strict=True))
        found.append((coords, int(offset), int(length)))
    return found


def _depth(path: str) -> int:
    """How far up a chunk file's path its array's directory is (`c/<row>/<col>`)."""
    parts = Path(path).parts
    return parts[::-1].index("c") if "c" in parts else 0


#: What `counted_reads` records with, while it is open.
_recording: dict[str, Any] = {}


def _counted_get(path: Path, prototype: Any, byte_range: Any) -> Any:
    result = _recording["get"](path, prototype, byte_range)
    directory = _recording.get("directory")
    if directory is not None and result is not None and Path(path).name != "zarr.json":
        kind = ("index" if isinstance(byte_range, SuffixByteRequest)
                else "whole" if byte_range is None else "range")
        start = getattr(byte_range, "start", getattr(byte_range, "offset", -1))
        with (directory / f"{os.getpid()}.tsv").open("a", encoding="utf-8") as out:
            out.write(f"{os.getpid()}\t{Path(path).resolve()}\t{kind}\t{len(result)}"
                      f"\t{start}\n")
    return result


#: How long a worker's first band waits for the others (`rendezvous`), in seconds.
_RENDEZVOUS_S = 60.0


def _meeting_run_band(work: Any, band: tuple[int, int]) -> Any:
    """`banded_pass._run_band`, its first band in each process held for the others."""
    meeting = _recording.get("meeting")
    if meeting is not None and os.getpid() not in _recording["met"]:
        _recording["met"].add(os.getpid())
        directory, n = meeting
        directory.mkdir(exist_ok=True)
        (directory / str(os.getpid())).touch()
        deadline = time.monotonic() + _RENDEZVOUS_S
        while len(list(directory.iterdir())) < n and time.monotonic() < deadline:
            os.sched_yield()
    return _recording["run_band"](work, band)


@contextmanager
def counted_reads(
    monkeypatch: pytest.MonkeyPatch, directory: Path, *, rendezvous: int = 1
) -> Iterator[Reads]:
    """Count the bytes read of every stored array, here and in every forked worker, for
    the scope; with ``rendezvous``, hold each worker's first band for the others (module
    docstring)."""
    from opengwasdb.store import banded_pass

    directory.mkdir(parents=True, exist_ok=True)
    meeting = (directory / "rendezvous", rendezvous) if rendezvous > 1 else None
    _recording.update(get=local_store._get, directory=directory,
                      run_band=banded_pass._run_band, met=set(), meeting=meeting)
    monkeypatch.setattr(local_store, "_get", _counted_get)
    monkeypatch.setattr(banded_pass, "_run_band", _meeting_run_band)
    try:
        yield Reads(directory)
    finally:
        monkeypatch.setattr(local_store, "_get", _recording["get"])
        monkeypatch.setattr(banded_pass, "_run_band", _recording["run_band"])
        _recording.clear()


def rechunked(release: Path, shards: tuple[int, ...], chunks: tuple[int, ...],
              planes: tuple[str, ...] = PLANES, group_path: str = "dense/data.zarr") -> Path:
    """``release`` with each of ``planes`` of its Dense grid (or of the group at
    ``group_path``, such as a Hybrid's Overflow, ``data.zarr/ragged``) stored again in
    ``shards`` of ``chunks``, its values, codecs and attributes kept: a fixture with several
    shards and chunks, where a re-read cannot hide in one chunk (module docstring)."""
    group = zarr.open_group(str(release / group_path), mode="a")
    for name in planes:
        if name not in group:
            continue
        old = group[name]
        values = np.asarray(old[...])
        shape = tuple(int(n) for n in old.shape)
        inner = tuple(min(c, n) for c, n in zip(chunks, shape, strict=True))
        # A shard holds whole chunks: the most of them within ``shards`` and the array.
        outer = tuple(max(c, min(s, n) // c * c)
                      for s, c, n in zip(shards, inner, shape, strict=True))
        settings = {"dtype": old.dtype, "compressors": old.compressors,
                    "fill_value": old.metadata.fill_value, "attributes": dict(old.attrs)}
        del group[name]
        group.create_array(name, shape=shape, chunks=inner, shards=outer,
                           **settings)[...] = values
    return release
