"""The digest of the LD panel a completion read (#327, spec §12.1).

It is a full-content hash of the files the loader reads, framed by path and size;
these tests state what that is by hand and then change one thing at a time.
"""

from __future__ import annotations

import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from opengwasdb.completion import parallel
from opengwasdb.completion.checkpoint import checked_panel_version, protect_panel_reads
from opengwasdb.completion.ld_panel import (
    panel_digest,
)
from opengwasdb.model.ld_panel_files import (
    PanelInputChanged,
    _versioned_entries,
    bound_panel_inputs,
    panel_file_opener,
    scan_panel_inputs,
)


def _tiny_panel(root: Path) -> Path:
    """Two blocks, a table with no matrix, an indel-reference provenance and two files
    completion never reads."""
    files = {
        "1/b1.tsv": b"tsv-one\n", "1/b1.ldeig.npz": b"npz-one",
        "2/b2.tsv": b"tsv-two\n", "2/b2.unphased.vcor1.gz": b"gz-two",
        "indel_reference.json": b"{}",
        "1/b3.tsv": b"a table with no matrix: the EAF reader reads it\n",
        "notes.rds": b"not an input", "1/run.log": b"not an input either",
    }
    for name, content in files.items():
        path = root / "EUR" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


def test_a_file_that_cannot_be_hashed_raises_not_hashed_as_none(tmp_path: Path, monkeypatch):
    from opengwasdb.completion import ld_panel

    root = _tiny_panel(tmp_path)

    def unreadable(path: Path) -> str:
        raise RuntimeError(f"cannot hash {path.name}")

    monkeypatch.setattr(ld_panel, "_sha256", unreadable)
    with pytest.raises(RuntimeError, match="cannot hash"):
        panel_digest(root, "EUR")


def test_a_member_resolving_to_the_filesystem_root_is_stamped(tmp_path: Path) -> None:
    root = Path(tmp_path.anchor)
    member = tmp_path / "1"
    member.symlink_to(root, target_is_directory=True)
    entries, resolved, legacy = _versioned_entries((tmp_path, member))
    stat = root.stat()
    assert resolved[member] == root
    assert entries[root] == (stat.st_dev, stat.st_ino)
    assert legacy[root].st_ino == stat.st_ino


def test_the_panel_version_hashes_each_stamp_as_plain_integers(tmp_path: Path) -> None:
    """A captured version names a checkpoint's panel, so its text must not move when the
    stamp gains a type (`model.file_stamp`, #579): each entry is its path, then its stamp
    written as a tuple of integers, as before the type existed."""
    import hashlib

    panel = _tiny_panel(tmp_path)
    inputs = scan_panel_inputs(panel, "EUR")
    directories = (panel / "EUR", *(panel / "EUR" / chrom for chrom in inputs.tables))
    entries, _, _ = _versioned_entries((panel, *directories, *inputs.files))
    text = "".join(f"{path}\n{tuple(int(v) for v in stamp)}\n" for path, stamp in entries.items())
    assert len(inputs.files) == 6, "fixture: tables, matrices and the provenance are inputs"
    assert inputs.version == hashlib.sha256(text.encode()).hexdigest()


def _open_after_worker_failure(path: Path | None) -> None:
    if path is None:
        raise RuntimeError("first worker failed")
    with open(path, "rb", opener=panel_file_opener) as handle:
        assert handle.read() == b"npz-one"
    raise LookupError("second worker failed")


@pytest.fixture
def pool_panel(tmp_path: Path) -> tuple[Path, Path, Path]:
    panel = _tiny_panel(tmp_path / "panel")
    current = panel / "EUR"
    replacement = shutil.copytree(current, tmp_path / "replacement")
    return panel, current / "1" / "b1.ldeig.npz", replacement


def test_block_pool_interrupted_while_joining_pending_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pool_panel: tuple[Path, Path, Path],
) -> None:
    panel, matrix, replacement = pool_panel
    inputs = scan_panel_inputs(panel, "EUR")
    observed = _replace_on_second_result(monkeypatch, matrix, replacement, False)
    shutdown = ProcessPoolExecutor.shutdown
    outcome_known, deliver, join_interrupted = _interrupt_pool_join(monkeypatch, observed)
    opener = panel_file_opener

    def delay_open_result(name: str, flags: int) -> int:
        try:
            return opener(name, flags)
        finally:
            outcome_known.set()
            assert deliver.wait(10), "parent did not release the pending result"

    monkeypatch.setattr(f"{__name__}.panel_file_opener", delay_open_result)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    bound, guard = bound_panel_inputs(inputs), protect_panel_reads(checkpoint, panel, "EUR", inputs)
    try:
        with pytest.raises((KeyboardInterrupt, ValueError)) as raised, bound, guard:
            parallel.run_block_tasks([None, matrix], 2, _open_after_worker_failure)
    finally:
        deliver.set()
        for executor in join_interrupted:
            shutdown(executor)

    assert join_interrupted
    assert scan_panel_inputs(panel, "EUR").version == inputs.version
    [later] = observed
    assert isinstance(later, PanelInputChanged)
    assert str(matrix) in str(later)
    assert (checkpoint / "panel-read-version").read_text() == "unverified\n"
    with pytest.raises(ValueError, match="worker.*--overwrite"):
        checked_panel_version(checkpoint, panel, "EUR", cpra=False)
    assert "Restart" in str(raised.value)


def _interrupt_pool_join(monkeypatch: pytest.MonkeyPatch, observed):
    ctx = multiprocessing.get_context("fork")
    outcome_known, deliver = ctx.Event(), ctx.Event()
    join_interrupted: list[ProcessPoolExecutor] = []
    shutdown = ProcessPoolExecutor.shutdown

    def interrupt_shutdown(executor, *args, **kwargs):
        manager = executor._executor_manager_thread
        assert manager is not None

        def interrupt_join() -> None:
            assert outcome_known.wait(10), "the second worker did not check the panel"
            assert not observed, "the second result must still be pending"
            join_interrupted.append(executor)
            raise KeyboardInterrupt("executor join interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(manager, "join", interrupt_join)
            shutdown(executor, *args, **kwargs)

    monkeypatch.setattr(ProcessPoolExecutor, "shutdown", interrupt_shutdown)
    return outcome_known, deliver, join_interrupted


def _replace_on_second_result(
    monkeypatch: pytest.MonkeyPatch, matrix: Path, replacement: Path | None,
    interrupt: bool,
):
    first_delivered = multiprocessing.get_context("fork").Event()
    observed: list[BaseException | None] = []
    original_open = os.open
    current = matrix.parent.parent
    saved = current.with_name("original")

    def open_replacement(path, flags, *args, **kwargs):
        if path != matrix or replacement is None:
            return original_open(path, flags, *args, **kwargs)
        assert first_delivered.wait(10), "parent did not receive the first worker error"
        current.rename(saved)
        replacement.rename(current)
        try:
            return original_open(path, flags, *args, **kwargs)
        finally:
            current.rename(replacement)
            saved.rename(current)

    def first_error_then_second(futures):
        first, second = futures
        result = first.result

        def first_result():
            try:
                if interrupt:
                    assert isinstance(first.exception(timeout=10), RuntimeError)
                    raise KeyboardInterrupt("completion interrupted")
                return result(timeout=10)
            finally:
                first_delivered.set()

        first.result = first_result
        second.add_done_callback(lambda future: observed.append(future.exception()))
        yield from futures

    monkeypatch.setattr(os, "open", open_replacement)
    monkeypatch.setattr(parallel, "as_completed", first_error_then_second)
    return observed
