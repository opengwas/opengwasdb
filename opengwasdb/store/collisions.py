"""The `source_alid` collision record: the shared rows two source origins collided onto
(spec §2c, ADR 0112 §7, #522).

The `source_alid` sidecar writes a collided row and a row no source observed alike, as
`NONE`, so every build records its collided rows itself. They are a sidecar beside the
Variant Table, not a manifest list: a mixed-assembly build can collide millions of rows.

- ``variant_source_alid_collisions.npy`` (``<u4``, strictly ascending): the collided rows;
- ``variant_source_alid_collisions_known.npy`` (``<u4``, strictly ascending), only in a
  *partial* record: the rows whose status the record decides. Every other row's is
  unknown and inferred from observation. A release spliced onto a SOURCE built before
  the record carries one: its kept SOURCE rows are unknown, the rows only an Increment
  brought are known, and a recorded collision is one wherever it is.

`provenance.build_inputs.source_alid_collisions` records the record's presence and counts:
``{"n_rows": int, "kept_unknown": bool}``, with ``"n_known": int`` where ``kept_unknown``.
Absent, the release records none (built before the record); present and anything else,
``null`` included, is refused, never read as absent.

This module is the record's one codec: its writers (build, completion, splice) and its
readers (the merge; the proof, by its own read of these files; validation) take the names
from here.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zipfile import BadZipFile

import numpy as np

from opengwasdb.store_reader.source_alid_sidecar import NONE

if TYPE_CHECKING:
    from opengwasdb.store_reader.release import StoreRelease
    from opengwasdb.store_reader.variant_axis import VariantAxis

#: The `build_inputs` key the record's entry is written under.
COLLISIONS = "source_alid_collisions"

COLLIDED_FILENAME = "variant_source_alid_collisions.npy"
KNOWN_FILENAME = "variant_source_alid_collisions_known.npy"
#: Both files, in the order `CollisionRecord.write` names them.
COLLISION_FILENAMES: tuple[str, ...] = (COLLIDED_FILENAME, KNOWN_FILENAME)

ROW_DTYPE = np.dtype("<u4")

#: Inspect the mmap in batches even for a build that records millions of collisions.
_ROW_BATCH = 1 << 20


class CollisionRecordError(ValueError):
    """A collision record that cannot be read as one: refused, never read as absent."""

    def __init__(self, diagnostic: str, *, store: Path | None = None) -> None:
        self.diagnostic = diagnostic
        super().__init__(diagnostic if store is None else f"{store}: {diagnostic}")


@dataclass(frozen=True)
class CollisionRecord:
    """The collided rows, and, for a partial record, the rows whose status it decides."""

    collided: np.ndarray
    known: np.ndarray | None = None

    @classmethod
    def of(cls, collided: Any, known: Any = None) -> CollisionRecord:
        """A record from row collections, sorted and made unique."""
        rows = np.unique(np.asarray(collided, dtype=np.int64))
        held = None if known is None else np.unique(np.asarray(known, dtype=np.int64))
        return cls(rows, held)

    @property
    def partial(self) -> bool:
        return self.known is not None

    def entry(self) -> dict[str, Any]:
        """The manifest entry: presence and counts, never the rows."""
        out: dict[str, Any] = {"n_rows": int(len(self.collided)), "kept_unknown": self.partial}
        if self.known is not None:
            out["n_known"] = int(len(self.known))
        return out

    def write(self, store_path: Path) -> None:
        """Both files into `store_path`; a complete record leaves no known-rows file."""
        np.save(Path(store_path) / COLLIDED_FILENAME, _rows(self.collided))
        known = Path(store_path) / KNOWN_FILENAME
        if self.known is not None:
            np.save(known, _rows(self.known))
        elif known.exists():
            known.unlink()

    def collided_at(self, rows: np.ndarray) -> np.ndarray:
        """For each of `rows`, whether the record holds a collision there."""
        return np.isin(np.asarray(rows, dtype=np.int64), self.collided)

    def decides(self, rows: np.ndarray) -> np.ndarray:
        """For each of `rows`, whether the record decides it: every row of a complete
        record, a recorded collision, or a row a partial record lists as known."""
        rows = np.asarray(rows, dtype=np.int64)
        if self.known is None:
            return np.ones(len(rows), dtype=bool)
        return self.collided_at(rows) | np.isin(rows, self.known)


def _rows(values: np.ndarray) -> np.ndarray:
    rows = np.asarray(values, dtype=np.int64)
    if len(rows) and (rows[0] < 0 or rows[-1] > np.iinfo(ROW_DTYPE).max):
        raise CollisionRecordError(f"a collision record row is out of range: {rows[[0, -1]]}")
    if len(rows) > 1 and not bool((np.diff(rows) > 0).all()):
        raise CollisionRecordError("a collision record's rows are not strictly ascending")
    return rows.astype(ROW_DTYPE)


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _file_error(path: Path, message: str) -> CollisionRecordError:
    return CollisionRecordError(f"{path.name}: {message}", store=path.parent)


def has_record(store: StoreRelease) -> bool:
    """Whether a release has a manifest entry or either file, even if incomplete."""
    return (declares_record(store.manifest.provenance)
            or any(_exists(store.path / name) for name in COLLISION_FILENAMES))


def declares_record(provenance: Mapping[str, Any]) -> bool:
    """The manifest states the feature even when its entry needs to be refused."""
    inputs = provenance.get("build_inputs")
    return isinstance(inputs, Mapping) and COLLISIONS in inputs


def recorded(store: StoreRelease) -> CollisionRecord | None:
    """The release's record checked against its own axis and backed by its on-disk
    arrays. Only a release with neither an entry nor any file predates the record."""
    entry = check_record_files(store)
    if entry is None:
        return None
    record = _load_record(store.path, entry)
    if len(record.collided) or (record.known is not None and len(record.known)):
        with closing(store.own_variant_axis(aliases=False)) as axis:
            _check_axis(store.path, axis, record)
    return record


def check_record_files(store: StoreRelease) -> Mapping[str, Any] | None:
    """Check the entry and its file set without reading any rows."""
    inputs = store.manifest.provenance.get("build_inputs")
    label = f"provenance.build_inputs.{COLLISIONS}"
    if not isinstance(inputs, Mapping) or COLLISIONS not in inputs:
        if has_record(store):
            raise CollisionRecordError(
                f"{label} is not recorded, and the release holds its file(s)", store=store.path)
        return None
    entry = inputs[COLLISIONS]
    fault = entry_fault(entry)
    if fault:
        raise CollisionRecordError(f"{label} {fault}", store=store.path)
    assert isinstance(entry, Mapping)
    _require_file(store.path / COLLIDED_FILENAME)
    known = store.path / KNOWN_FILENAME
    if entry["kept_unknown"]:
        _require_file(known)
    elif _exists(known):
        raise _file_error(known, f"held, and {label} is a whole record")
    return entry


def _load_record(path: Path, entry: Mapping[str, Any]) -> CollisionRecord:
    collided = _load(path / COLLIDED_FILENAME, entry["n_rows"])
    known = _load(path / KNOWN_FILENAME, entry["n_known"]) if entry["kept_unknown"] else None
    return CollisionRecord(collided, known)


def _check_axis(path: Path, axis: VariantAxis, record: CollisionRecord) -> None:
    """A collision is always written as none in the source ALID sidecar (ADR 0105 §8)."""
    sidecar = axis.source_alid_sidecar if len(record.collided) else None
    if len(record.collided) and sidecar is None:
        raise _file_error(path / COLLIDED_FILENAME, "missing its source ALID sidecar")
    state = None if sidecar is None else sidecar.state
    _check_rows(path / COLLIDED_FILENAME, record.collided, axis.n_variants, state)
    if record.known is not None:
        _check_rows(path / KNOWN_FILENAME, record.known, axis.n_variants)


def written(store_path: Path) -> CollisionRecord | None:
    """The record a writer just wrote into `store_path`, read from its files alone, for
    the manifest entry it must now state; None where it wrote none."""
    collided = Path(store_path) / COLLIDED_FILENAME
    if not collided.exists():
        return None
    known = Path(store_path) / KNOWN_FILENAME
    return CollisionRecord(np.asarray(np.load(collided), dtype=np.int64),
                           np.asarray(np.load(known), dtype=np.int64) if known.exists() else None)


def entry_fault(entry: Any) -> str | None:
    """Why `entry` is not a record's manifest entry, or None."""
    if not isinstance(entry, Mapping):
        return f"is {entry!r:.60}, not an entry of counts"
    if not _count(entry.get("n_rows")) or not isinstance(entry.get("kept_unknown"), bool):
        return f"is {dict(entry)!r:.80}: it records n_rows and kept_unknown"
    if entry["kept_unknown"] != ("n_known" in entry) or (
            entry["kept_unknown"] and not _count(entry["n_known"])):
        return f"is {dict(entry)!r:.80}: n_known is recorded exactly where kept_unknown is"
    return None


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _require_file(path: Path) -> None:
    if not _exists(path):
        raise _file_error(path, "the collision record names it, and it is missing")
    if not path.is_file():
        raise _file_error(path, "the collision record must be a regular file")


def _load(path: Path, n_rows: int) -> np.ndarray:
    try:
        rows = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, EOFError, BadZipFile) as exc:
        detail = str(exc).replace(str(path), path.name)
        raise _file_error(path, f"cannot read the collision record: {detail}") from exc
    if not isinstance(rows, np.ndarray):
        rows.close()
        raise _file_error(path, "the collision record must be a NumPy array")
    if rows.dtype != ROW_DTYPE or rows.ndim != 1 or len(rows) != n_rows:
        raise _file_error(
            path, f"{rows.dtype} {rows.shape}, and the record names {n_rows} {ROW_DTYPE} rows")
    return rows


def _check_rows(path: Path, rows: np.ndarray, n_variants: int,
                state: np.ndarray | None = None) -> None:
    last = -1
    for lo in range(0, len(rows), _ROW_BATCH):
        part = rows[lo : lo + _ROW_BATCH]
        if int(part[0]) <= last or (part[1:] <= part[:-1]).any():
            raise _file_error(path, "rows are out of strictly ascending order")
        last = int(part[-1])
        if last >= n_variants:
            raise _file_error(path, f"row {last} is beyond the axis's {n_variants}")
        if state is not None:
            named = state[part] != NONE
            if named.any():
                row = int(part[named.argmax()])
                raise _file_error(path, f"recorded collision at row {row} with a named source_alid")
