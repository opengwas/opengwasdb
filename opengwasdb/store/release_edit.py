"""What a command that edits a whole Store Release in place shares, beside its swap
(`store.swap.ReleaseSwap`): the refusal of another tool's leftovers, the staged copy, and
the proof that only the files the command writes were touched.

`repair-sample-sizes` (#588, ADR 0118) and `rescale-effects` (ADR 0122) both stage a copy,
write a few of its arrays and its metadata, and swap it in. Each raises its own refusal, so
every function here takes the exception it raises."""

from __future__ import annotations

import json
import logging
import os
import resource
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

from opengwasdb.store.rewrite import copy_release
from opengwasdb.store.swap import ReleaseSwap

log = logging.getLogger(__name__)

Refusal = Callable[[str], Exception]

#: What an edit writes in any release, beside its own arrays: each manifest; each
#: `analyses.tsv`; and the overview page that shows them.
STAMPED = ("manifest.json", "analyses.tsv", "overview.html")


def refuse_stale_beside(
    target: Path, swap: ReleaseSwap, refusal: Refusal, *, also_owned: Sequence[str] = ()
) -> None:
    """Refuse a sibling of ``target`` named for it (``.{name}.*``) that this command does
    not own: another tool's staging, checkpoint or backup, which only its owner can say
    is dead. A release lock under a parent's `.release-locks/` naming a live process
    refuses too; one naming a dead process is ignored, and the log says so."""
    owned = {path.name for path in swap.owned()} | set(also_owned)
    stale = sorted(
        entry.name for entry in target.parent.iterdir()
        if entry.name.startswith(f".{target.name}.") and entry.name not in owned
    )
    if stale:
        raise refusal(
            f"beside {target} lie {', '.join(stale)}, which {swap.operation} does not own; "
            "their owner must remove them first"
        )
    for lock in _release_locks(target):
        _judge_lock(lock, refusal)


def _release_locks(target: Path) -> list[Path]:
    store_id = _store_id(target)
    return [
        parent / ".release-locks" / f"{store_id}.lock"
        for parent in (target.parent, target.parent.parent)
        if store_id and (parent / ".release-locks" / f"{store_id}.lock").is_file()
    ]


def _store_id(target: Path) -> str | None:
    try:
        return str(json.loads((target / "manifest.json").read_text(encoding="utf-8"))["store_id"])
    except (OSError, KeyError, ValueError):
        return None


def _judge_lock(lock: Path, refusal: Refusal) -> None:
    """Refuse a release lock whose process is alive; say so where it is dead."""
    words = lock.read_text(encoding="utf-8").replace(",", " ").split()
    pid = int(words[1]) if len(words) > 1 and words[0] == "pid" and words[1].isdigit() else None
    if pid is None:
        raise refusal(f"{lock} names no pid; inspect it and remove it")
    if _alive(pid):
        raise refusal(f"{lock} is held by the live process {pid}")
    log.warning("ignoring the stale release lock %s: its process %d is not running", lock, pid)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass(frozen=True)
class Copied:
    seconds: float
    bytes_consumed: int


def staged_copy(release: Path, staged: Path, refusal: Refusal) -> Copied:
    """The release copied to ``staged``, a reflink where the filesystem can: the free
    space the copy consumed says whether it fell back to a full copy."""
    if staged.exists():
        raise refusal(f"{staged} exists; a copy is never written over another")
    free = shutil.disk_usage(staged.parent).free
    started = time.perf_counter()
    copy_release(release, staged)
    return Copied(time.perf_counter() - started, free - shutil.disk_usage(staged.parent).free)


def inventory(store: Path) -> dict[str, tuple[int, int]]:
    """Every file of ``store``: its path, size and modification time (ns)."""
    found = {}
    for path in store.rglob("*"):
        if path.is_file():
            stat = path.stat()
            found[path.relative_to(store).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return found


def require_only_written(
    staged: Path, before: Mapping[str, tuple[int, int]], writes: Sequence[str],
    refusal: Refusal,
) -> None:
    """Refuse a staged copy in which a file the command does not write was added, changed
    or removed: it writes ``writes`` (patterns) and the metadata (`STAMPED`), and leaves
    every other byte of the release as it was, so full validation is not needed (owner,
    12 Dec 2026)."""
    after = inventory(staged)
    touched = sorted(
        path for path in set(before) | set(after) if before.get(path) != after.get(path)
    )
    allowed = (*STAMPED, *writes)
    stray = [path for path in touched if not any(fnmatch(path, pattern) for pattern in allowed)]
    if stray:
        raise refusal(
            f"{staged}: the repair changed {len(stray)} file(s) it does not write "
            f"({', '.join(stray)}); nothing was swapped"
        )


def peak_rss() -> int:
    """The largest resident set of this process or any child it waited for, in bytes."""
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return int(max(own, children)) * 1024
