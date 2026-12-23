"""A panel's verified digest, kept and reused while its inputs stand as they were hashed (#599).

The one gate (`completion.ld_panel.open_cpra_panel_at`) reads every byte of a panel before a
completion reads any of it, to hash it. The Pan-UKB EUR panel is 843 GB, about 206 s of hashing
for each command of the variable-N calibration harness, and each of its commands gated the
panel again (#599's final review). A `VerifiedDigests` record keeps what one gate verified: each
input's SHA-256, with the stamp the file had when it was hashed (`model.file_stamp`: device,
inode, size, modification and change times, which a completion's reads are already held to,
`PanelInputs`), and the panel's digest. A later gate of the same panel, its inventory at the
same stamps, takes each file's SHA-256 from the record instead of reading the file, and checks
everything else as it always does: the manifest, its ancestry and genome, each file's size and
recorded hash, each block's contract, and the digest itself.

A panel whose inputs have changed since its record was written, a file added, removed or
rewritten (a rewrite moves its change time, whatever its modification time says), is refused,
naming the first change, and nothing of the record is used: remove the record to verify the
panel afresh. A record is written only once a gate has passed, and replaced only by hand.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opengwasdb.ld.format.cpra_panel import CpraPanelError
from opengwasdb.model.ld_panel_files import PanelInputs

__all__ = ["RECORD_KIND", "VerifiedDigests"]

#: What a record calls itself, and the version of its shape.
RECORD_KIND = "opengwasdb.verified-panel-digest"
RECORD_VERSION = 1

Hashes = Callable[[Sequence[Path]], list[str]]


class VerifiedDigests:
    """The record of one panel's verified digest in ``directory``, for its gate to read
    (`hashes`) and, once the gate has passed, to keep (`keep`)."""

    def __init__(self, path: Path, identity: Mapping[str, Any], inputs: PanelInputs,
                 recorded: Mapping[str, Any] | None) -> None:
        self.path = path
        self._identity = dict(identity)
        self._inputs = inputs
        self._recorded = recorded
        self._hashed: dict[Path, str] = {}

    @classmethod
    def open(cls, directory: Path, root: Path, ancestry: str, genome_digest: str | None,
             inputs: PanelInputs) -> VerifiedDigests:
        """The record of the panel at ``root`` (resolved), as ``ancestry``'s, on the genome
        of ``genome_digest`` (None for a 0.3 completion's), read under ``inputs``; refused
        where it holds another panel, or one whose inputs have changed since."""
        identity = {"root": str(root), "ancestry": ancestry, "cpra": inputs.cpra,
                    "genome": genome_digest}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = Path(directory) / f"{key[:32]}.json"
        recorded = _read(path)
        if recorded is not None:
            _require_same_panel(path, recorded, identity)
            _require_unchanged(path, recorded, inputs, root)
        return cls(path, identity, inputs, recorded)

    @property
    def reused(self) -> bool:
        """Whether the gate takes its hashes from the record rather than the files."""
        return self._recorded is not None

    def hashes(self, sha256_each: Hashes) -> Hashes:
        """What the gate hashes its inputs with: the record's SHA-256 of each, where the
        record holds the inventory the gate reads under; else ``sha256_each``, each hash
        kept for the record."""
        root = Path(self._identity["root"])
        if self._recorded is not None:
            return functools.partial(_recorded, self.path, self._recorded["files"], root)

        def hashed(paths: Sequence[Path]) -> list[str]:
            digests = sha256_each(paths)
            self._hashed.update(zip(paths, digests, strict=True))
            return digests

        return hashed

    def keep(self, digest: str) -> None:
        """Hold the panel to the record's digest, or, where the gate has just hashed it,
        write the record (whole or not at all): ``digest`` is the panel digest the gate
        computed, after every check it makes passed."""
        if self._recorded is not None:
            if self._recorded["digest"] != digest:
                raise CpraPanelError(
                    f"{self.path} records the panel digest {self._recorded['digest']}, and "
                    f"its gate gives {digest} from the same inputs: the record is not this "
                    "panel's. Remove it to verify the panel afresh"
                )
            return
        root = Path(self._identity["root"])
        files = {
            _name(path, root): {"stamp": list(stamp), "sha256": self._hashed.get(path)}
            for path, stamp in sorted(self._inputs.files.items())
        }
        record = {"kind": RECORD_KIND, "version": RECORD_VERSION, **self._identity,
                  "inventory": self._inputs.version, "digest": digest, "files": files,
                  "verified_at": datetime.now(UTC).isoformat(timespec="seconds")}
        _write(self.path, json.dumps(record, indent=1, sort_keys=True) + "\n")


def _recorded(path: Path, files: Mapping[str, Any], root: Path,
              paths: Sequence[Path]) -> list[str]:
    """Each of ``paths``' SHA-256 as the record at ``path`` holds it; refused where it
    holds none, as a gate never left one unhashed."""
    found = [(files.get(_name(p, root)) or {}).get("sha256") for p in paths]
    unhashed = [str(p) for p, sha in zip(paths, found, strict=True) if not isinstance(sha, str)]
    if unhashed:
        raise CpraPanelError(f"{path} records no SHA-256 of {unhashed[0]}: remove it to verify "
                             "the panel afresh")
    return [str(sha) for sha in found]


def _name(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _read(path: Path) -> dict[str, Any] | None:
    """The record at ``path``, or None where there is none; refused where it is not one."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        record = json.loads(text)
    except ValueError as exc:
        raise CpraPanelError(f"{path} is not a verified panel digest record: {exc}") from exc
    if not isinstance(record, dict) or (record.get("kind"), record.get("version")) != (
            RECORD_KIND, RECORD_VERSION):
        raise CpraPanelError(
            f"{path} is not a {RECORD_KIND} record of version {RECORD_VERSION}; remove it to "
            "verify the panel afresh"
        )
    return record


def _require_same_panel(path: Path, recorded: Mapping[str, Any],
                        identity: Mapping[str, Any]) -> None:
    held = {key: recorded.get(key) for key in identity}
    if held != dict(identity):
        raise CpraPanelError(
            f"{path} records the panel {held}, not {dict(identity)}: remove it to verify the "
            "panel afresh"
        )


def _require_unchanged(path: Path, recorded: Mapping[str, Any], inputs: PanelInputs,
                       root: Path) -> None:
    """Refuse a panel whose inventory is not the one its record verified, naming the first
    file added, removed or rewritten since (or, where the files are as they were, the
    directories): its recorded digest is not reused."""
    if recorded.get("inventory") == inputs.version:
        return
    now = {_name(p, root): list(stamp) for p, stamp in inputs.files.items()}
    changes = _changes({name: entry.get("stamp") for name, entry in recorded["files"].items()},
                       now)
    first = changes[0] if changes else "its directories were replaced or renamed"
    raise CpraPanelError(
        f"the panel at {root} has changed since {path} verified it at "
        f"{recorded.get('verified_at')}: {first} ({max(len(changes), 1)} change(s)). Its "
        "recorded digest is not reused, and nothing was read: remove the record to verify the "
        "panel afresh"
    )


def _changes(then: Mapping[str, Any], now: Mapping[str, Any]) -> list[str]:
    """Each file added, removed or rewritten between two inventories, by name."""
    return [
        *(f"{name} added" for name in sorted(set(now) - set(then))),
        *(f"{name} removed" for name in sorted(set(then) - set(now))),
        *(f"{name} rewritten (stamp {then[name]}, now {now[name]})"
          for name in sorted(set(now) & set(then)) if now[name] != then[name]),
    ]


def _write(path: Path, text: str) -> None:
    """``path`` written whole or not at all: staged beside it, flushed, renamed over it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".writing", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
