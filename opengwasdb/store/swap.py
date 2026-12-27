"""Staged in-place swap for a Store array, with recovery from a death mid-swap.

`opengwasdb.repair` and `opengwasdb.reencode` both replace one array with a
freshly written copy staged beside it in the same group.  The copy is verified
before the swap, then swapped in with two renames -- ``name -> backup``,
``copy -> name`` -- so the original survives until the copy has landed.  A
process that dies between the renames leaves a state the next run settles; a
state no single death leaves is refused rather than guessed.

The staged and backup names differ per operation (``.{name}.rechunking`` /
``.{name}.reencoding`` and ``.{name}.old``), so the caller supplies
``swap_names`` and the wording the refusal and warnings use.

`ReleaseSwap` is the same two renames one level up, for a whole Store Release: a copy
staged beside the release (a reflink copy, `rewrite.copy_release`) is written, validated
and then swapped in, and `recover_interrupted_release_swap` settles every state a death
leaves (`repair-sample-sizes`, #588). `staging()`'s own commit rolls back an exception,
but nothing reads a killed commit's ``.{name}.old`` back; this one does.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from opengwasdb.store.arrays import move_in_group
from opengwasdb.store.open import destination_lock

log = logging.getLogger(__name__)


def swap_staged(group: Any, name: str, temporary: str, backup: str) -> None:
    """Swap `temporary` into `name`, keeping the original under `backup` until it lands."""
    move_in_group(group, name, backup)
    try:
        move_in_group(group, temporary, name)
    except Exception:
        move_in_group(group, backup, name)
        raise
    del group[backup]


def recover_interrupted_swap(
    group: Any,
    name: str,
    label: str,
    *,
    swap_names: Callable[[str], tuple[str, str]],
    refusal: Callable[[str], Exception],
    copied: str,
    operation: str,
) -> None:
    """Put `name` back in one piece after a staged swap interrupted mid-rename.

    Each rename is atomic but the pair is not, and an exception handler cannot
    roll back a process that died.  The one safe reading of each state a death
    leaves is settled here; any other state is refused with nothing touched.
    """
    temporary, backup = swap_names(name)
    roles = {"array": name, "copy": temporary, "backup": backup}
    present = frozenset(role for role, entry in roles.items() if entry in group)
    if present <= frozenset({"array"}):
        return
    if present == frozenset({"array", "copy"}):
        del group[temporary]
        log.warning("%s/%s: removed the unfinished %s copy %s", label, name, copied, temporary)
        return
    if present == frozenset({"copy", "backup"}):
        move_in_group(group, backup, name)
        del group[temporary]
        log.warning(
            "%s/%s: restored the original from %s (a dead %s)", label, name, backup, operation
        )
        return
    if present == frozenset({"array", "backup"}):
        del group[backup]
        log.warning("%s/%s: removed %s left after a completed swap", label, name, backup)
        return
    found = ", ".join(roles[role] for role in sorted(present))
    raise refusal(
        f"{label}/{name}: found {found}, a state no single interrupted {operation} "
        "leaves; it cannot tell which is the original. Inspect them and remove the stale ones."
    )


class ReleaseSwapRefusal(Exception):
    """Beside a release, a state no single interrupted swap leaves; nothing was touched."""


@dataclass(frozen=True)
class ReleaseSwap:
    """The names one operation's whole-release swap uses beside ``release``: the staged
    copy it writes and validates, and the backup the original waits under while the
    staged copy is renamed in. Each is the operation's own, so a recovery never takes
    another tool's directory for one of them."""

    release: Path
    operation: str

    @property
    def staged(self) -> Path:
        return self.release.with_name(f".{self.release.name}.{self.operation}.staged")

    @property
    def backup(self) -> Path:
        return self.release.with_name(f".{self.release.name}.{self.operation}.old")

    @property
    def lock(self) -> Path:
        """The file a run holds (`held_for_run`): one per destination and operation."""
        return self.release.with_name(f".{self.release.name}.{self.operation}.lock")

    def owned(self) -> tuple[Path, Path]:
        """The two paths beside the release that are this operation's own."""
        return self.staged, self.backup


def swap_release(swap: ReleaseSwap) -> None:
    """Swap the staged copy in for the release, under the parent's lock: the release to
    its backup, the copy to the release, then the backup removed. An exception between
    the renames puts the release back; a death there is `recover_interrupted_release_swap`'s.
    """
    release, staged, backup = swap.release, swap.staged, swap.backup
    with destination_lock(release):
        release.rename(backup)
        try:
            staged.rename(release)
        except BaseException:
            backup.rename(release)
            raise
    shutil.rmtree(backup)


def publish_staged(swap: ReleaseSwap) -> None:
    """Rename the staged copy to the release path, which must not exist: the end of a run
    that writes a new release rather than replacing one (`--into`)."""
    with destination_lock(swap.release):
        if swap.release.exists():
            raise ReleaseSwapRefusal(f"{swap.release} exists; nothing was published there")
        swap.staged.rename(swap.release)


def recover_interrupted_release_swap(swap: ReleaseSwap) -> str | None:
    """Put the release back in one piece after a run of ``swap.operation`` died; return
    what was done, None where nothing was left behind.

    - the release and a staged copy: the run died before swapping; the copy goes.
    - the release and the backup: the swap landed; the backup goes.
    - the backup alone, or with the staged copy: the run died between the two renames;
      the original is restored and the copy goes, so the next run repairs it afresh.

    Any other state (the release, the copy and the backup together; a staged copy with no
    original) is refused with nothing touched: no single death leaves it.
    """
    release, staged, backup = swap.release, swap.staged, swap.backup
    with destination_lock(release):
        present = frozenset(
            name for name, path in (("release", release), ("staged", staged), ("backup", backup))
            if path.exists()
        )
        return _settle(swap, present)


def recover_interrupted_publish(swap: ReleaseSwap) -> str | None:
    """`recover_interrupted_release_swap` for a run that publishes a new release where none
    lay (`publish_staged`, `--into`): a staged copy alone is what one that died before
    publishing leaves, and it goes. A release, alone or not, is the caller's to judge; a
    backup is no state such a run leaves, and is refused with nothing touched."""
    release, staged, backup = swap.release, swap.staged, swap.backup
    with destination_lock(release):
        present = frozenset(
            name for name, path in (("release", release), ("staged", staged), ("backup", backup))
            if path.exists()
        )
        if present == {"staged"}:
            shutil.rmtree(staged)
            return f"removed {staged}, left unpublished by an interrupted {swap.operation}"
        if "backup" not in present:
            return None
    raise ReleaseSwapRefusal(
        f"{release}: found {', '.join(sorted(present))} of a {swap.operation} publish, a state "
        f"no interrupted run that publishes a new release leaves. Inspect {release}, "
        f"{staged} and {backup} and remove the stale ones."
    )


def _settle(swap: ReleaseSwap, present: frozenset[str]) -> str | None:
    """What `recover_interrupted_release_swap` does in each state it is found in."""
    if present <= {"release"}:
        return None
    if present == {"release", "staged"}:
        shutil.rmtree(swap.staged)
        return f"removed the unswapped staged copy {swap.staged}"
    if present == {"release", "backup"}:
        shutil.rmtree(swap.backup)
        return f"removed {swap.backup}, left after a completed swap"
    if present in ({"backup"}, {"backup", "staged"}):
        swap.backup.rename(swap.release)
        if "staged" in present:
            shutil.rmtree(swap.staged)
        return f"restored {swap.release} from {swap.backup} (a {swap.operation} died mid-swap)"
    found = ", ".join(sorted(present))
    raise ReleaseSwapRefusal(
        f"{swap.release}: found {found} of a {swap.operation} swap, a state no single "
        "interrupted run leaves; it cannot tell which is the original. Inspect "
        f"{swap.release}, {swap.staged} and {swap.backup} and remove the stale ones."
    )


class ReleaseRunHeld(ReleaseSwapRefusal):
    """Another live run of the operation holds the destination; nothing was touched."""


@dataclass
class RunLock:
    """A run's hold on its destination (`held_for_run`), and what the file it holds says:
    whether a run that held it before began a stage there and died before it settled one
    (`inherited`), the only proof that a stage or backup at the swap's paths is the
    operation's own. A run records its own stage before it makes one (`staging`) and clears
    the record once the stage is published, swapped or removed (`settled`)."""

    swap: ReleaseSwap
    fd: int
    inherited: bool
    staged: bool = field(default=False)

    def staging(self) -> None:
        self._write({"pid": os.getpid(), "staged": True})
        self.staged = True

    def settled(self) -> None:
        self._write({"pid": os.getpid(), "staged": False})
        self.staged = False
        self.inherited = False

    def leftovers(self) -> list[Path]:
        """The stage and backup a run of the operation would leave, present now."""
        return [path for path in self.swap.owned() if path.exists()]

    def _write(self, record: dict[str, Any]) -> None:
        data = json.dumps(record).encode()
        os.ftruncate(self.fd, 0)
        os.pwrite(self.fd, data, 0)
        os.fsync(self.fd)


@contextmanager
def held_for_run(swap: ReleaseSwap) -> Iterator[RunLock]:
    """Hold ``swap``'s destination for a whole run, recovery through publication: an
    exclusive ``flock`` on `ReleaseSwap.lock`, beside the destination and named for it and
    the operation, so runs to other destinations in the directory go on. A second run is
    refused at once, naming the holder, rather than waiting on it.

    The file outlives a run that dies with a stage recorded (`RunLock.staging`), and so
    tells the next holder the stage is the operation's own; otherwise it is removed on the
    way out, by its holder while it holds it. A run that opened the file just before it was
    removed holds an inode no path names: it sees that and opens it again.

    Advisory and host-local, as `directory_lock` is."""
    fd = _locked(swap)
    lock = RunLock(swap, fd, inherited=_record(fd).get("staged") is True)
    try:
        lock._write({"pid": os.getpid(), "staged": lock.inherited})
        yield lock
    finally:
        if not (lock.staged or lock.inherited) or not lock.leftovers():
            swap.lock.unlink(missing_ok=True)
        os.close(fd)


def _locked(swap: ReleaseSwap) -> int:
    """An open descriptor of `ReleaseSwap.lock` this process holds the ``flock`` on, the path
    still naming it; `ReleaseRunHeld` where another holds it."""
    while True:
        fd = os.open(swap.lock, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                raise
            raise ReleaseRunHeld(
                f"another {swap.operation} is writing {swap.release} ({_holder(swap.lock)}); "
                "nothing was touched"
            ) from None
        if _names(swap.lock, fd):
            return fd
        os.close(fd)


def _names(path: Path, fd: int) -> bool:
    """Whether ``path`` still names the file ``fd`` holds."""
    try:
        return os.stat(path).st_ino == os.fstat(fd).st_ino
    except FileNotFoundError:
        return False


def _record(fd: int) -> dict[str, Any]:
    raw = os.pread(fd, 4096, 0)
    try:
        found = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def _holder(lock: Path) -> str:
    try:
        return f"process {json.loads(lock.read_text(encoding='utf-8'))['pid']}"
    except (OSError, ValueError, KeyError, TypeError):
        return f"it holds {lock}"
