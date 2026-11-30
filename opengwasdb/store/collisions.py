"""The `source_alid` collision record: the shared rows two source origins collided onto
(spec §2c, ADR 0109 §7, #522).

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: The `build_inputs` key the record's entry is written under.
COLLISIONS = "source_alid_collisions"

COLLIDED_FILENAME = "variant_source_alid_collisions.npy"
KNOWN_FILENAME = "variant_source_alid_collisions_known.npy"
#: Both files, in the order `CollisionRecord.write` names them.
COLLISION_FILENAMES: tuple[str, ...] = (COLLIDED_FILENAME, KNOWN_FILENAME)

ROW_DTYPE = np.dtype("<u4")


class CollisionRecordError(ValueError):
    """A collision record that cannot be read as one: refused, never read as absent."""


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


def recorded(store_path: Path, provenance: Mapping[str, Any]) -> CollisionRecord | None:
    """The record of the release at `store_path`, whose manifest provenance is
    `provenance`; None where `build_inputs` holds no entry (built before the record). A
    present entry that is not one (``null`` included), or files that disagree with it,
    are refused (`CollisionRecordError`)."""
    inputs = provenance.get("build_inputs")
    if not isinstance(inputs, Mapping) or COLLISIONS not in inputs:
        return None
    entry = inputs[COLLISIONS]
    fault = entry_fault(entry)
    if fault:
        raise CollisionRecordError(f"{store_path}: build_inputs.{COLLISIONS} {fault}")
    collided = _load(Path(store_path) / COLLIDED_FILENAME, entry["n_rows"])
    known = _load(Path(store_path) / KNOWN_FILENAME, entry["n_known"]) if entry["kept_unknown"] \
        else None
    return CollisionRecord(collided, known)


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


def _load(path: Path, n_rows: int) -> np.ndarray:
    if not path.exists():
        raise CollisionRecordError(f"{path}: the collision record names it, and it is missing")
    rows = np.load(path, mmap_mode="r")
    if rows.dtype != ROW_DTYPE or rows.ndim != 1 or len(rows) != n_rows:
        raise CollisionRecordError(
            f"{path}: {rows.dtype} {rows.shape}, and the record names {n_rows} {ROW_DTYPE} rows")
    return np.asarray(rows, dtype=np.int64)
