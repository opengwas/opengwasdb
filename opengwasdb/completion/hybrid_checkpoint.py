"""Durable Hybrid finalisation: an interrupted `complete-hybrid` resumes past its LD blocks (#594).

A 0.4.0 Hybrid completion checkpoints its Dense pass's LD blocks beside its destination
(#569, `completion.checkpoint`). This module is the record of the work after them: the
staged release the Hybrid writes, kept in the checkpoint between runs, and what each unit of
it left there, so that `complete-hybrid-resume` reuses what an interrupted run finished,
verified, and replays only the unit it did not.

**The units.** In the order a completion runs them (`STAGES`):

- ``dense_merge``: the Dense Component's axis files, empty planes, fill shards and quality rows;
- each Dense band: every plane's whole shards of its rows (`BandRecords`);
- ``dense_bands``: the side tables, once every band is written;
- ``dense_records``: the Dense manifest, the fill shards removed;
- ``dense_index``: the Dense Top-Hit Index and its counts in `analyses.tsv`;
- ``hybrid``: the crossovers' records, the shared Variant Axis and map, the rebuilt Overflow
  and its indexes, the root manifest and `analyses.tsv`, and the Dense copies dropped.

A unit is durable once its marker is written (`complete`), after everything it wrote; a
band once its record is (`BandRecords.write`), which the worker that wrote it writes, so a
band never waits for an earlier one to be taken before it counts. The marker records every
file of the staged release with its size and mtime; a resume checks them by `stat`, reading
none back (`Ledger.checked_bytes`).

**What a resume replays.** The unit an interruption fell in, from the state the last marker
recorded: whatever the unit created is removed and whatever it may change (`Stage.modifies`)
is restored from the copy taken before it ran (`enter`). A Dense band in flight is written
again whole, its shards replaced, never patched. A file a finished unit wrote that is gone,
another size or rewritten since is refused, by name: a resume never publishes work it cannot
show is the work recorded.

**What a resume always does again.** Every check of its inputs (the source, its Analyses'
sample sizes and observed MAF floors, the panel, the Byte Genome, the dbSNP files), the
Overflow's decode, which those checks read, the completed axis and the crossovers'
placement, which are held in memory only: `Finalisation.require_bindings` holds what they
give to what the record bound (`bindings`), so a resume against another source, panel,
reference N, exclusion or algorithm is refused before any unit is reused. The algorithm is
the code itself (`implementation`), not only the installed version, which an editable
checkout keeps across a switch -- the code this process loaded, not its files when first
asked: a run whose package is no longer as it loaded it records and publishes nothing
(`require_loaded`). A resume whose record holds the Hybrid finished decodes no Overflow
unless its source records no floors (#568); every resume first holds the source's files
outside its Dense Component -- the Overflow's shards among them -- by `stat` to what the
run that began the record found of them before it read any (`SOURCE`), so a shard
truncated, replaced or gone since is refused by name, the finished release's publication
included.

**Where the staged release is.** In a run, where `OpenGWASDBStore.staging` put it, beside
the destination; the record names it (`work`). Interrupted by an exception, it is moved
into the checkpoint (`STAGED_DIR`, `retained`) once every worker the run forked has exited,
Ctrl-C while they finish held back (`build.ordered_pool.interrupts_held`); killed, it stays
where it was, and the resume moves it there (`recover_staging`). Only one process works a
checkpoint at a time (`RunLock`). The staged release is published only by the staging
commit, whole, and never holds this record.

Durable against an interrupted process -- an exception, a signal, the OOM killer, a job
limit -- on a host that stays up: the record and its markers are fsynced, the shards and a
band's record are not (one sync a key would be the churn #593's write avoided), so after a
host crash a size and mtime check is not proof of a shard's content. Recover then as from
any refusal here: remove the checkpoint's `finalisation/` and `staged/` to resume from its
LD blocks, or start again with `--overwrite`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import shutil
import zipfile
from collections.abc import Container, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.layouts.hybrid.checkpoint import load_npz, read_json, save_npz
from opengwasdb.model.files import write_atomically
from opengwasdb.store.open import staging_work_dir

log = logging.getLogger(__name__)

#: The record's own format. A resume refuses a record of another format, or one written by
#: another package version or other code (`require_bindings`), before anything in it is
#: reused. 2: the record holds what it found of its source (`SOURCE`) and binds the code
#: (`implementation`); a format 1 record is refused, and resumes from its LD blocks once
#: its `finalisation/` and `staged/` are removed.
FINALISATION_FORMAT = 2

#: Where the record is, in the checkpoint.
FINALISATION_DIR = "finalisation"
#: Where an interrupted run's staged release is kept, in the checkpoint.
STAGED_DIR = "staged"
#: The record's file: its format, what it was bound to, and where the staged release is.
RECORD = "record.json"
#: The Overflow's decoded columns, which every run writes afresh in its staged release
#: (`hybrid.complete._overflow_scratch`): never recorded, never reused.
SCRATCH = ".overflow-scratch"
#: The record's file of what the run that began it found of its source (`source_listing`).
SOURCE = "source.json"
#: The source's Dense Component, which the Dense pass's own checks hold (#569), not `SOURCE`.
_SOURCE_DENSE = "dense"
#: The source's manifest, which a checkpoint holds by its SHA-256 (`source_identity`), so a
#: byte-identical rewrite of it is the same source: not `SOURCE`'s.
_SOURCE_MANIFEST = "manifest.json"

_BANDS = "bands"
_BEFORE = "before"
_SET_ASIDE = "set-aside"
_PUBLISHING = "publishing.json"


#: The bindings a resume whose record holds the Hybrid finished does not make again: the
#: completed axis, its Analyses and the crossovers' count are made from the source, the
#: panel and the parameters, which it holds to the checkpoint (`check_resumed_pass`) and to
#: the record (every other binding); the record must hold them all the same.
DERIVED_BINDINGS = ("axis", "analyses", "crossovers")


class FinalisationRefused(ValueError):
    """A recorded finalisation cannot be resumed: say why, and how to recover."""

    def __init__(self, checkpoint: Path, why: str) -> None:
        super().__init__(
            f"{why}. The checkpoint at {checkpoint} cannot resume its finalisation: remove "
            f"{checkpoint / FINALISATION_DIR} and {checkpoint / STAGED_DIR} to resume from its "
            "LD blocks, or restart the completion with --overwrite"
        )


@dataclass(frozen=True)
class Stage:
    """One unit of the finalisation: its name, the files it may change that a unit before it
    wrote (``modifies``, by their path in the staged release), and those it may delete
    (``removes``, by path prefix): files no later unit reads and the release never holds. A
    file a unit changes or removes without saying so is refused when it completes: its
    replay could not put the file back. A file a unit takes out of the release for good is
    set aside (`Finalisation.set_aside`), never deleted, so its replay can put it back."""

    name: str
    modifies: tuple[str, ...] = ()
    removes: tuple[str, ...] = ()

    def may_remove(self, name: str) -> bool:
        return any(name.startswith(prefix) for prefix in self.removes)


#: The units, in the order a completion runs them. ``dense_bands`` also stands for each band.
STAGES: tuple[Stage, ...] = (
    Stage("dense_merge"),
    Stage("dense_bands"),
    Stage("dense_records", removes=("dense/fill_shards/",)),
    # `overview.html` is rendered again wherever the manifest or `analyses.tsv` is written.
    Stage("dense_index", modifies=("dense/analyses.tsv", "dense/overview.html")),
    # The Hybrid's own phases after its Dense pass, one unit: the crossovers' records, the
    # shared axis, the Overflow rebuilt on it, the root manifest and Top-Hit Index, and the
    # Dense Component's copies dropped. Each reads what the one before it holds in memory
    # only, so the unit is replayed whole, from the files the Dense pass left. It deletes
    # nothing: the Dense copies it drops (`_drop_dense_copies`) are set aside.
    Stage("hybrid", modifies=("dense/manifest.json", "dense/analyses.tsv", "dense/overview.html")),
)
_NAMES = tuple(stage.name for stage in STAGES)
_BY_NAME = {stage.name: stage for stage in STAGES}


@dataclass
class Ledger:
    """What a run did with the record, for its report and the benchmark (#594): units and
    bands reused and replayed, the bytes it checked by `stat` and those it read back, and
    the files a replay removed or restored."""

    reused: list[str] = field(default_factory=list)
    replayed: list[str] = field(default_factory=list)
    bands_reused: int = 0
    bands_written: int = 0
    checked_files: int = 0
    checked_bytes: int = 0
    #: The source's files a resume held to the record (`SOURCE`) by `stat`, and their bytes.
    source_checked_files: int = 0
    source_checked_bytes: int = 0
    reread_bytes: int = 0
    discarded_files: int = 0
    discarded_bytes: int = 0
    restored_files: int = 0

    def summary(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


#: The last run's ledger in this process, for the benchmark and tests: None before one.
LAST_LEDGER: list[Ledger] = []


class RunLock:
    """An exclusive `flock` held for a whole run on the destination a checkpoint is for,
    taken without waiting: a second `complete-hybrid` or `complete-hybrid-resume` for it is
    refused, never queued, and a dead holder's lock goes with its process -- and with the
    last of its forked workers, which hold it while they can still write, even after the
    run lets go (`release`).

    The lock is a file beside the checkpoint (`lock_path`), not the checkpoint directory:
    a fresh run takes it before it may discard a checkpoint (``--overwrite``) and keeps it
    while it removes its own once published, so the lock outlives the directory it guards,
    and it is never inside a release. Its holder removes it as it lets go; a run that opened
    the file as it went takes the one there now (`_holds`)."""

    def __init__(self, checkpoint: Path) -> None:
        self.checkpoint = Path(checkpoint)
        self.path = lock_path(self.checkpoint)
        self.fd: int | None = None

    def acquire(self) -> None:
        if self.fd is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while self.fd is None:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                os.close(fd)
                raise FileExistsError(
                    f"Another complete-hybrid or complete-hybrid-resume is working the "
                    f"destination of the checkpoint at {self.checkpoint} ({self.path}): wait "
                    "for it to finish, or stop it first"
                ) from exc
            if _holds(fd, self.path):
                self.fd = fd
            else:
                os.close(fd)

    def release(self) -> None:
        """Let go, removing the file only once no process holds it: a process this run forked
        while it held the lock shares it, so the file stays, and the destination held, while
        any such process lives -- a run that took a file made again could not keep out a
        writer of the last one (#594 review). The lock is tried again through a descriptor
        of its own, opened before letting go: taken, nobody else held it."""
        if self.fd is None:
            return
        held, self.fd = self.fd, None
        try:
            probe = os.open(self.path, os.O_RDWR)
        except FileNotFoundError:
            os.close(held)
            return
        try:
            os.close(held)
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log.warning("%s is still held by a process this run forked: it is kept, and "
                            "its destination held, until that process exits", self.path)
                return
            if _holds(probe, self.path):
                self.path.unlink()
        finally:
            os.close(probe)


def lock_path(checkpoint: Path) -> Path:
    """The file `RunLock` holds for the destination ``checkpoint`` is for, beside it."""
    return Path(checkpoint).with_name(f"{Path(checkpoint).name}.lock")


def _holds(fd: int, path: Path) -> bool:
    """Whether the file locked through ``fd`` is the one at ``path``: not one its last
    holder removed as it let go, between this run opening it and locking it."""
    try:
        at = path.stat()
    except FileNotFoundError:
        return False
    held = os.fstat(fd)
    return (held.st_dev, held.st_ino) == (at.st_dev, at.st_ino)


def finalisation_dir(checkpoint: Path) -> Path:
    return Path(checkpoint) / FINALISATION_DIR


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """One file of the record, staged, flushed and renamed (`write_atomically`)."""
    write_atomically(path, json.dumps(dict(payload), indent=2, sort_keys=True) + "\n")


def recover_staging(checkpoint: Path, dst: Path, lock: RunLock) -> Path | None:
    """The staged release a resume adopts, in the checkpoint (`STAGED_DIR`), or None where
    the checkpoint records no finalisation and the resume starts one from its LD blocks.

    Taken under ``lock``. Refused, by name: a record of another format; a checkpoint whose
    release was published (its destination holds the release the record was publishing);
    a record whose staged release is in neither place it can be. A record its run never
    finished writing (no `RECORD`) is removed, with any staged release beside it: it
    records nothing a resume could reuse.
    """
    lock.acquire()
    record_dir = finalisation_dir(checkpoint)
    staged = Path(checkpoint) / STAGED_DIR
    if not (record_dir / RECORD).exists():
        for unfinished in (record_dir, staged):
            if unfinished.exists():
                log.info("Removing %s: its finalisation record was never begun", unfinished)
                shutil.rmtree(unfinished)
        return None
    record = _read_record(checkpoint)
    _refuse_published(checkpoint, dst, record_dir)
    work = _recorded_work(checkpoint, dst, record)
    if staged.exists():
        # A run killed after naming its staging directory and before moving the staged
        # release into it left that directory empty; it holds nothing to keep.
        with suppress(FileNotFoundError):
            work.rmdir()
        return staged
    if work.is_dir():
        log.info("Moving %s, which a killed run left, into %s", work, staged)
        work.rename(staged)
        return staged
    raise FinalisationRefused(
        checkpoint, f"its staged release is neither at {staged} nor at {work}")


def _recorded_work(checkpoint: Path, dst: Path, record: Mapping[str, Any]) -> Path:
    """Where the record says the run that last held it staged its release: a staging
    directory of ``dst`` by the staging owner's own rule (`staging_work_dir`), or refused --
    a record naming anything else never sends a move there."""
    try:
        return staging_work_dir(dst, str(record.get("work", "")))
    except ValueError as exc:
        raise FinalisationRefused(checkpoint, f"its record names {exc}") from exc


def hand_back(checkpoint: Path, work: Path) -> bool:
    """Keep the staged release at ``work``, which a failure left, once a run has begun the
    record in ``checkpoint`` (`RECORD`): moved into the checkpoint (`STAGED_DIR`), or, where
    that move fails, left where it is, which the record names (`adopting`) -- never deleted.
    False before the record is begun: there is nothing a resume could reuse, and the staging
    discards it as it always has (`OpenGWASDBStore.staging`'s ``retain_on_failure_to``
    retains unconditionally, and would make a checkpoint of a run refused before it claimed
    one); and False while the checkpoint still holds the staged release, an adoption having
    failed before its move, when ``work`` is only the staging's own empty directory."""
    target = Path(checkpoint) / STAGED_DIR
    if not (finalisation_dir(checkpoint) / RECORD).exists() or target.exists():
        return False
    if Path(work).exists():
        try:
            Path(work).rename(target)
        except OSError:
            log.warning("Could not keep the staged release %s at %s; it is kept where it is, "
                        "which the checkpoint's record names", work, target)
    return True


def adopting(checkpoint: Path, work: Path) -> None:
    """Record ``work`` as where the staged release is going, before it is moved there
    (`OpenGWASDBStore.staging`'s ``on_adopt``): a kill on either side of the move leaves it
    where the record says, or still in the checkpoint (`recover_staging`)."""
    record = _read_record(checkpoint)
    _write_json(finalisation_dir(checkpoint) / RECORD, {**record, "work": Path(work).name})


def _read_record(checkpoint: Path) -> dict[str, Any]:
    path = finalisation_dir(checkpoint) / RECORD
    try:
        record: dict[str, Any] = read_json(path)
    except (OSError, ValueError) as exc:
        raise FinalisationRefused(checkpoint, f"{path} cannot be read ({exc})") from exc
    if record.get("format") != FINALISATION_FORMAT:
        raise FinalisationRefused(
            checkpoint,
            f"its finalisation record is format {record.get('format')!r}; this version reads "
            f"{FINALISATION_FORMAT}",
        )
    return record


def _refuse_published(checkpoint: Path, dst: Path, record_dir: Path) -> None:
    """Refuse a checkpoint whose release the destination already holds: it is spent, and a
    resume would take a published release for one to finish."""
    marker = record_dir / _PUBLISHING
    if not marker.exists():
        return
    manifest = Path(dst) / "manifest.json"
    published = read_json(marker)["manifest_sha256"]
    if manifest.exists() and _sha256(manifest) == published:
        raise FileExistsError(
            f"The release at {dst} is the one the checkpoint at {checkpoint} was publishing: "
            f"it was published, and the checkpoint is spent. Remove {checkpoint}"
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


#: The package whose code a run completes with: `implementation`'s files.
_PACKAGE = Path(__file__).resolve().parents[1]


def _package_files() -> Iterator[tuple[str, str]]:
    """Every file of the package `implementation` reads, by its path there and its path, in
    order: its modules and the data files they read, never compiled bytecode. Plain strings:
    a `Path` a file made the walk ten times slower, and it runs at each `require_loaded`."""
    base = str(_PACKAGE)
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        under = os.path.relpath(root, base).replace(os.sep, "/")
        for name in sorted(files):
            if not name.endswith((".pyc", ".pyo")):
                yield (name if under == "." else f"{under}/{name}"), os.path.join(root, name)


def _package_listing() -> dict[str, list[int]]:
    """Each of the package's files (`_package_files`) with its size and mtime."""
    stats = ((name, os.stat(path)) for name, path in _package_files())
    return {name: [stat.st_size, stat.st_mtime_ns] for name, stat in stats}


#: The package's files as they were when this module was loaded, with the code that writes
#: a finalisation (`layouts.dense.complete` imports it): the code this process runs is what
#: they held then (#594 review).
_LOADED = _package_listing()


class ImplementationChanged(RuntimeError):
    """The package's files are not what this process loaded its code from: a checkout
    switched under it. Nothing it writes could be bound to the code that wrote it."""


def require_loaded() -> None:
    """Refuse to go on where the package's files are not as this process loaded them
    (`_LOADED`) -- one gone, new, or of another size or mtime: an editable checkout switched
    since, its version the same. The code running is then neither the code its files hold
    nor one `implementation` can name, and work recorded under either would be reused by the
    other (#594 review). A stat of each file, about 350 of them (2.5 ms): checked as a finalisation
    is opened, as each of its units is recorded and before it is published, never a band.
    A file changed with its size and mtime put back is not seen; nor is a switch while
    the package was still being imported, before this module."""
    current = _package_listing()
    for name in sorted(set(_LOADED) | set(current)):
        if current.get(name) == _LOADED.get(name):
            continue
        why = ("is gone" if name not in current else "is new" if name not in _LOADED
               else f"is now {current[name][0]:,} bytes, or was rewritten")
        raise ImplementationChanged(
            f"The opengwasdb package at {_PACKAGE} is not the code this process loaded: "
            f"{name} {why} since. Run again in a fresh process, which runs the code its files "
            "hold; a checkpoint this run made is kept, and resumes")


@cache
def implementation() -> str:
    """A digest of the code this process completes with: every file of the `opengwasdb`
    package (`_package_files`), by its path in the package, its size and its bytes. The
    installed version cannot tell an editable checkout switched to other code from the one a
    record was made under; this can (#594 review). Nothing about where the package is
    installed or how it got there -- git, a wheel -- enters it, so a copy of the same code
    elsewhere gives the same digest.

    Read from the files once a process, at the first call, and only while they are as the
    process loaded them (`require_loaded`, before and after): the digest names the code
    running, not code switched in since. Bounded by the package's size (about 6 MB, read
    once a process). Any change to the package refuses a resume, as any other installed
    version does: a record is never reused across code it cannot show is the code that made
    it."""
    require_loaded()
    digest = hashlib.sha256()
    for relative, path in _package_files():
        data = Path(path).read_bytes()
        digest.update(f"{relative}\0{len(data)}\0".encode())
        digest.update(data)
    require_loaded()
    return digest.hexdigest()


def bindings_digest(values: Iterable[str]) -> str:
    """A SHA-256 of ``values`` in order, one a line: how a record binds an axis's keys."""
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _listing(work: Path) -> dict[str, list[int]]:
    """Every file of the staged release at ``work`` but the Overflow's scratch, by its path
    there, with its size and mtime: what a unit's marker records and a resume checks."""
    out: dict[str, list[int]] = {}
    for root, dirs, files in os.walk(work):
        if Path(root) == work and SCRATCH in dirs:
            dirs.remove(SCRATCH)
        for name in files:
            path = Path(root) / name
            info = path.stat()
            out[str(path.relative_to(work))] = [info.st_size, info.st_mtime_ns]
    return out


def source_listing(source: Path) -> dict[str, list[int]]:
    """Every file of the source release at ``source`` outside its Dense Component -- its
    Ragged Overflow and the shared axis, which a Hybrid completion decodes -- but its
    manifest, held by its digest, by its path there, with its size and mtime: what a record
    holds of its source (`SOURCE`), and a resume checks by `stat`, decoding nothing (#594
    review)."""
    out: dict[str, list[int]] = {}
    for root, dirs, files in os.walk(source):
        if Path(root) == Path(source):
            dirs[:] = [d for d in dirs if d != _SOURCE_DENSE]
            files = [f for f in files if f != _SOURCE_MANIFEST]
        for name in files:
            info = (Path(root) / name).stat()
            out[(Path(root) / name).relative_to(source).as_posix()] = [
                info.st_size, info.st_mtime_ns]
    return out


def _first_change(
    recorded: Mapping[str, list[int]], current: Mapping[str, list[int]], source: Path,
) -> str | None:
    """The first of the source's files, by name, that is not as ``recorded`` -- gone, new, or
    another size or mtime -- said as a refusal says it; None where every one is."""
    for name in sorted(set(recorded) | set(current)):
        if name not in current:
            why = f"is gone from {source}"
        elif name not in recorded:
            why = f"is new in {source}"
        elif current[name] != recorded[name]:
            why = f"is now {current[name][0]:,} bytes in {source} or was rewritten since"
        else:
            continue
        held = f"{recorded[name][0]:,} bytes" if name in recorded else "no such file"
        return f"{name}, which the source held at {held} when this record was begun, {why}"
    return None


class Finalisation:
    """The record of one Hybrid completion's finalisation, in its ``checkpoint``, for the
    staged release at ``work`` (#594), completing ``source``. Held by one run; see the
    module's account."""

    def __init__(self, checkpoint: Path, work: Path, lock: RunLock,
                 source: Path | None = None) -> None:
        self.checkpoint = Path(checkpoint)
        self.work = Path(work)
        self.lock = lock
        self.source = source
        self.dir = finalisation_dir(self.checkpoint)
        self.ledger = Ledger()
        LAST_LEDGER[:] = [self.ledger]
        self._done: dict[str, dict[str, Any]] = {}
        #: Whether this run adopted a recorded finalisation, whose interrupted unit it
        #: replays; a first run's units have nothing to put back.
        self.resumed = self.started
        self._restored: str | None = None
        #: What a first run finds of its source, before it reads any of it, which its
        #: record holds once begun (`begin`).
        self._source = None if source is None or self.resumed else source_listing(source)

    def _open(self) -> None:
        """Adopt a recorded finalisation: its markers read, its source held to what the run
        that began it found (`_require_source`), the decoded Overflow an interrupted run left
        removed, and the unit it was in put back (`_restore_pending`). First, on any run, the
        package's files are held to the code this process loaded (`require_loaded`)."""
        require_loaded()
        if self.resumed:
            shutil.rmtree(self.work / SCRATCH, ignore_errors=True)
            self._load()
            self._require_source()
            self._restore_pending()

    def _require_source(self) -> None:
        """Refuse a resume whose source is not as the run that began the record found it,
        naming the first file that is gone, new, or another size or mtime -- a shard
        truncated or replaced since -- before anything recorded is reused, a finished
        release's publication included: the Overflow a finished record holds was decoded
        from those files, and a resume that publishes decodes none of them (#594 review)."""
        if self.source is None:
            return
        path = self.dir / SOURCE
        try:
            recorded: dict[str, list[int]] = read_json(path)
        except (OSError, ValueError) as exc:
            raise FinalisationRefused(self.checkpoint, f"{path} cannot be read ({exc})") from exc
        self.ledger.reread_bytes += path.stat().st_size
        current = source_listing(self.source)
        self.ledger.source_checked_files += len(current)
        self.ledger.source_checked_bytes += sum(size for size, _ in current.values())
        changed = _first_change(recorded, current, self.source)
        if changed is not None:
            raise FinalisationRefused(self.checkpoint, changed)

    # ── the record ────────────────────────────────────────────────────────────

    @property
    def started(self) -> bool:
        """Whether a run recorded its finalisation here (`begin`)."""
        return (self.dir / RECORD).exists()

    def claimed(self) -> None:
        """The run's checkpoint is claimed: hold it for the run (`RunLock`)."""
        self.lock.acquire()

    def _load(self) -> None:
        """Read the record and its markers, refusing a torn sequence. The record already
        names this run's staged release, from before it was adopted (`adopting`)."""
        _read_record(self.checkpoint)
        self._done = {}
        for stage in _NAMES:
            marker = self.dir / f"{stage}.json"
            if not marker.exists():
                break
            self.ledger.reread_bytes += marker.stat().st_size
            self._done[stage] = read_json(marker)
        later = [s for s in _NAMES[len(self._done):] if (self.dir / f"{s}.json").exists()]
        if later:
            raise FinalisationRefused(
                self.checkpoint, f"its finalisation markers are torn: {later[0]} without "
                f"{_NAMES[len(self._done)]}")

    def begin(self, bindings: Mapping[str, Any], data: Mapping[str, Any],
              **arrays: np.ndarray) -> None:
        """Record the finalisation once its first unit, ``dense_merge``, is on disk: the
        arrays it keeps (`arrays`), its marker with ``data``, then the record, which is what
        makes the staged release one a resume adopts. An interruption before the record
        leaves none, and the resume removes the rest (`recover_staging`)."""
        require_loaded()
        self.dir.mkdir(exist_ok=True)
        if arrays:
            save_npz(self.dir / "dense_merge.npz", **arrays)
        if self._source is not None:
            _write_json(self.dir / SOURCE, self._source)
        self._mark("dense_merge", data)
        _write_json(self.dir / RECORD, {
            "format": FINALISATION_FORMAT, "work": self.work.name, "bindings": dict(bindings),
        })

    def require_bindings(
        self, bindings: Mapping[str, Any], *, derived: Iterable[str] = (),
    ) -> None:
        """Refuse a resume whose inputs, as this run reads them, give other ``bindings`` than
        the record's -- another source, panel, reference N, observed MAF floor, exclusion,
        axis, encoding, band layout, crossover set or package version -- naming each.
        ``derived``: bindings the record must hold that this run does not make again, each
        made from inputs it holds to the checkpoint itself (`DERIVED_BINDINGS`)."""
        recorded = _read_record(self.checkpoint).get("bindings", {})
        derived = set(derived)
        differing = sorted(
            key for key in set(recorded) | set(bindings) | derived
            if key not in recorded
            or (key not in derived and recorded.get(key) != bindings.get(key))
        )
        if differing:
            raise FinalisationRefused(
                self.checkpoint,
                "its finalisation was recorded under other "
                + ", ".join(f"{key} ({recorded.get(key)!r} -> {bindings.get(key)!r})"
                            for key in differing),
            )

    def arrays(self, stage: str) -> dict[str, np.ndarray] | None:
        """The arrays ``stage`` kept (`begin`), read back; None where it kept none."""
        path = self.dir / f"{stage}.npz"
        if not path.exists():
            return None
        self.ledger.reread_bytes += path.stat().st_size
        return load_npz(path)

    def done(self, stage: str) -> dict[str, Any] | None:
        """What ``stage``'s marker recorded (`complete`'s ``data``), None until it is
        written."""
        marker = self._done.get(stage)
        return None if marker is None else dict(marker["data"])

    def reuse(self, stage: str) -> dict[str, Any] | None:
        """``stage``'s data where it is done, counted as reused; None where it must run."""
        data = self.done(stage)
        if data is not None:
            self.ledger.reused.append(stage)
        return data

    # ── a unit's run ──────────────────────────────────────────────────────────

    def enter(self, stage: str) -> None:
        """Make the staged release what the last marker recorded before ``stage`` runs: on a
        first run a no-op but for the copies of what it may change; on a replay, what the
        interrupted attempt created removed, what it changed or set aside put back."""
        before = self._previous(stage)
        unit = _BY_NAME[stage]
        copies = self.dir / _BEFORE / stage
        if before is not None and self.resumed and self._restored != stage:
            self._replay(stage, before)
        if not copies.exists():
            self._copy_before(unit, copies)

    def _restore_pending(self) -> None:
        """Put the staged release back for the first unit the record does not hold done, as
        soon as the run adopts it: before anything reads it, a unit's own file included. The
        bands are put back when the band write starts (`enter_bands`). With every unit done,
        the staged release is held to the last marker before it is published."""
        pending = next((s for s in _NAMES if s not in self._done), None)
        if pending is None:
            self.verify(self._done[_NAMES[-1]]["files"])
            return
        if pending == "dense_bands":
            return
        before = self._previous(pending)
        if before is not None:
            self._replay(pending, before)

    def _replay(self, stage: str, before: Mapping[str, Any]) -> None:
        unit = _BY_NAME[stage]
        if self._restore(unit, before["files"], self.dir / _BEFORE / stage):
            self.ledger.replayed.append(stage)
        self._restored = stage

    def complete(self, stage: str, data: Mapping[str, Any] | None = None) -> None:
        """``stage`` is on disk: hold its changes to what the units before it wrote to what it
        declares, then write its marker, and drop the copies and set-aside files it no
        longer needs."""
        before = self._previous(stage)
        if before is not None:
            self._require_declared(_BY_NAME[stage], before["files"])
        self._mark(stage, data or {})
        shutil.rmtree(self.dir / _BEFORE / stage, ignore_errors=True)
        shutil.rmtree(self.dir / _SET_ASIDE / stage, ignore_errors=True)

    def set_aside(self, stage: str, path: Path) -> None:
        """Remove ``path`` from the staged release for ``stage`` by moving it into the record,
        so a replay of the unit can put it back; dropped once the unit completes."""
        relative = path.relative_to(self.work)
        target = self.dir / _SET_ASIDE / stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)

    def _mark(self, stage: str, data: Mapping[str, Any]) -> None:
        require_loaded()
        marker = {"files": _listing(self.work), "data": dict(data)}
        _write_json(self.dir / f"{stage}.json", marker)
        self._done[stage] = marker

    def _previous(self, stage: str) -> dict[str, Any] | None:
        index = _NAMES.index(stage)
        if index == 0:
            return None
        prior = _NAMES[index - 1]
        if prior not in self._done:
            raise RuntimeError(f"finalisation unit {stage} entered before {prior} completed")
        return self._done[prior]

    def _copy_before(self, unit: Stage, copies: Path) -> None:
        """Copy what ``unit`` may change, before it runs: its replay's way back."""
        staging = copies.with_name(copies.name + ".tmp")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        absent = []
        for name in unit.modifies:
            source = self.work / name
            if source.exists():
                (staging / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, staging / name)
            else:
                absent.append(name)
        (staging / ".absent.json").write_text(json.dumps(absent), encoding="utf-8")
        staging.rename(copies)

    def _restore(self, unit: Stage, recorded: Mapping[str, list[int]], copies: Path) -> bool:
        """Put the staged release back as ``recorded``; whether anything had to be: what
        ``unit`` set aside moved back, what it created removed, what it changed copied back
        from ``copies``, then every recorded file verified. A recorded file the unit may
        remove and has removed stays removed: its replay removes it again."""
        changed = self._put_back_set_aside(unit)
        current = _listing(self.work)
        for name in sorted(set(current) - set(recorded)):
            self._discard(self.work / name, current[name][0])
            changed = True
        removed = {name for name in set(recorded) - set(current) if unit.may_remove(name)}
        kept = {k: v for k, v in recorded.items() if k not in removed}
        restored = self._copy_back(unit, kept, current, copies)
        changed |= bool(removed) | bool(restored)
        self.verify(kept, restored=restored)
        _remove_empty_dirs(self.work, kept)
        return changed

    def _put_back_set_aside(self, unit: Stage) -> bool:
        set_aside = self.dir / _SET_ASIDE / unit.name
        if not set_aside.exists():
            return False
        for path in sorted(p for p in set_aside.rglob("*") if p.is_file()):
            target = self.work / path.relative_to(set_aside)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
        shutil.rmtree(set_aside)
        return True

    def _copy_back(
        self, unit: Stage, recorded: Mapping[str, list[int]], current: Mapping[str, list[int]],
        copies: Path,
    ) -> set[str]:
        """Each file ``unit`` may change that differs from ``recorded``, copied back from the
        copy taken before it ran: the names copied."""
        restored = set()
        for name in unit.modifies:
            copy = copies / name
            if not copy.exists() or current.get(name) == recorded.get(name):
                continue
            (self.work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(copy, self.work / name)
            self.ledger.restored_files += 1
            self.ledger.reread_bytes += copy.stat().st_size
            restored.add(name)
        return restored

    def _discard(self, path: Path, size: int) -> None:
        path.unlink()
        self.ledger.discarded_files += 1
        self.ledger.discarded_bytes += size

    def verify(
        self, recorded: Mapping[str, list[int]], *, restored: Iterable[str] = (),
    ) -> None:
        """Refuse unless every file ``recorded`` is in the staged release at its size and
        mtime; those a replay just copied back (``restored``) at their size only."""
        modifies = set(restored)
        for name, (size, mtime) in sorted(recorded.items()):
            path = self.work / name
            try:
                info = path.stat()
            except FileNotFoundError:
                raise FinalisationRefused(
                    self.checkpoint, f"{name}, which a finished unit wrote, is gone") from None
            self.ledger.checked_files += 1
            self.ledger.checked_bytes += info.st_size
            if info.st_size != size or (name not in modifies and info.st_mtime_ns != mtime):
                raise FinalisationRefused(
                    self.checkpoint,
                    f"{name}, which a finished unit wrote at {size:,} bytes, is now "
                    f"{info.st_size:,} bytes or was rewritten since",
                )

    def _require_declared(self, unit: Stage, recorded: Mapping[str, list[int]]) -> None:
        """Refuse a unit that changed or removed a file an earlier unit wrote and does not say
        it may: a replay of it would not put that file back (a guard on this code)."""
        current = _listing(self.work)
        aside = self.dir / _SET_ASIDE / unit.name
        for name, entry in sorted(recorded.items()):
            if name in unit.modifies:
                continue
            if name not in current:
                if unit.may_remove(name) or (aside / name).is_file():
                    continue
                raise RuntimeError(f"finalisation unit {unit.name} removed {name} undeclared")
            if current[name] != entry:
                raise RuntimeError(f"finalisation unit {unit.name} rewrote {name} undeclared")

    # ── the bands ─────────────────────────────────────────────────────────────

    def bands(self) -> BandRecords:
        return BandRecords(self.dir / _BANDS)

    def enter_bands(
        self, n_bands: int, unread: Container[str] = (),
    ) -> dict[int, dict[str, np.ndarray]]:
        """The bands already written and recorded, each verified (`BandRecords.load`), and
        the staged release put back to the merge's record plus those bands' files: what a
        band in flight wrote is removed, to be written again whole. Once the band write is
        done -- its side tables written -- each record's fields ``unread`` names, which only
        those tables needed, are neither read nor kept (#594 review)."""
        if "dense_bands" in self._done:
            return self.bands().load(n_bands, self, unread=unread)
        recorded = self.bands().load(n_bands, self)
        keep = dict(self._done["dense_merge"]["files"])
        for arrays in recorded.values():
            keep.update(_band_files(arrays))
        current = _listing(self.work)
        stray = sorted(set(current) - set(keep))
        for name in stray:
            self._discard(self.work / name, current[name][0])
        self.verify(self._done["dense_merge"]["files"])
        self.ledger.bands_reused = len(recorded)
        if recorded or stray:
            self.ledger.replayed.append("dense_bands")
        return recorded

    # ── the run's end ─────────────────────────────────────────────────────────

    @contextmanager
    def retained(self) -> Iterator[None]:
        """On any exception, keep the staged release once the run has begun its record
        (`hand_back`), and leave the staging context nothing to discard; before, there is
        nothing a resume could reuse, and the staging discards it as it always has. A resumed
        record is adopted first (`_open`), so a refusal of it keeps the staged release too.
        The staging hands back what fails after this, its commit (`OpenGWASDBStore.staging`'s
        ``hand_back``)."""
        try:
            self._open()
            yield
        except BaseException:
            hand_back(self.checkpoint, self.work)
            raise

    def publishing(self) -> None:
        """Record the manifest of the release about to be published, so a resume after the
        commit finds it published (`recover_staging`). Not where the package's files are no
        longer the code that wrote it (`require_loaded`)."""
        require_loaded()
        if self.started:
            _write_json(self.dir / _PUBLISHING,
                       {"manifest_sha256": _sha256(self.work / "manifest.json")})
        log.info("Hybrid finalisation: %s", json.dumps(self.ledger.summary()))


def _band_files(arrays: Mapping[str, np.ndarray]) -> dict[str, list[int]]:
    files: dict[str, list[int]] = json.loads(str(arrays[BandRecords.FILES]))
    return files


def _remove_empty_dirs(work: Path, recorded: Mapping[str, Any]) -> None:
    """Remove the directories a replay emptied that no recorded file is under, deepest
    first; the staged release's own and the scratch's stay."""
    keep = {Path(".")} | {parent for name in recorded for parent in Path(name).parents}
    for root, _, _ in os.walk(work, topdown=False):
        relative = Path(root).relative_to(work)
        if relative not in keep and not str(relative).startswith(SCRATCH):
            with suppress(OSError):  # not empty: it holds a file no unit recorded yet
                Path(root).rmdir()


@dataclass(frozen=True)
class BandRecords:
    """Each Dense band's record, written by the worker that wrote the band, once its every
    plane's shards are on disk: its outcome's arrays and the files it wrote, by their path in
    the staged release, with their sizes and mtimes. Picklable: a band worker inherits it."""

    directory: Path
    FILES = "__files__"
    BAND = "__band__"

    def path(self, band: int) -> Path:
        return self.directory / f"band-{band:06d}.npz"

    def write(
        self, band: int, arrays: Mapping[str, np.ndarray], files: Iterable[Path], work: Path,
    ) -> None:
        """Record ``band`` (atomically: a torn record is no record)."""
        listing = {}
        for path in files:
            info = path.stat()
            listing[str(path.relative_to(work))] = [info.st_size, info.st_mtime_ns]
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.path(band)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as handle:
            np.savez(handle, allow_pickle=False, **{
                **arrays, self.BAND: np.array([band], dtype=np.int64),
                self.FILES: np.array(json.dumps(listing, sort_keys=True)),
            })
        tmp.replace(target)

    def load(
        self, n_bands: int, owner: Finalisation, unread: Container[str] = (),
    ) -> dict[int, dict[str, np.ndarray]]:
        """Every recorded band below ``n_bands``, its files checked by `stat`, but for the
        fields ``unread`` names, which are not read; refused for a record that cannot be
        read, of another band, or whose files are not as written. The bytes read back
        (`Ledger.reread_bytes`) are those of the fields read, as stored."""
        out: dict[int, dict[str, np.ndarray]] = {}
        if not self.directory.exists():
            return out
        for path in sorted(self.directory.glob("band-*.npz")):
            arrays = self._read(path, owner, unread)
            band = int(arrays[self.BAND][0])
            if path != self.path(band) or band >= n_bands:
                raise FinalisationRefused(
                    owner.checkpoint, f"{path} records band {band} of {n_bands}")
            owner.verify(_band_files(arrays))
            out[band] = arrays
        return out

    def _read(
        self, path: Path, owner: Finalisation, unread: Container[str],
    ) -> dict[str, np.ndarray]:
        """The record at ``path``'s fields but those ``unread`` names (its band and files are
        always read), their stored bytes counted as read back; refused where it cannot be
        read, or holds no band."""
        try:
            with np.load(path, allow_pickle=False) as data:
                names = [name for name in data.files
                         if name not in unread or name in (self.BAND, self.FILES)]
                arrays = {name: data[name] for name in names}
                owner.ledger.reread_bytes += sum(
                    data.zip.getinfo(f"{name}.npy").compress_size for name in names)
            if arrays.get(self.BAND, np.empty(0)).shape != (1,):
                raise ValueError("it records no band")
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            raise FinalisationRefused(owner.checkpoint, f"{path} cannot be read ({exc})") from exc
        return arrays


def band_shard_files(zarr_dir: Path, arrays: Iterable[Any], r0: int, r1: int) -> list[Path]:
    """The shard files of rows ``[r0, r1)`` of each of ``arrays`` (zarr arrays under
    ``zarr_dir``) that are on disk: a shard of fill values alone is never written."""
    files = []
    for array in arrays:
        shards = array.shards or array.chunks
        rows, cols = int(shards[0]), int(shards[1])
        for i in range(r0 // rows, -(-r1 // rows)):
            for j in range(-(-int(array.shape[1]) // cols)):
                key = array.metadata.chunk_key_encoding.encode_chunk_key((i, j))
                path = Path(zarr_dir) / array.path / key
                if path.exists():
                    files.append(path)
    return files


__all__ = [
    "FINALISATION_DIR", "FINALISATION_FORMAT", "LAST_LEDGER", "RECORD", "SCRATCH", "SOURCE",
    "STAGED_DIR",
    "STAGES", "BandRecords", "Finalisation", "FinalisationRefused", "ImplementationChanged",
    "Ledger", "RunLock", "Stage", "band_shard_files", "bindings_digest", "finalisation_dir",
    "implementation", "recover_staging", "require_loaded", "source_listing",
]
