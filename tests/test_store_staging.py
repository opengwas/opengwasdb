"""Concurrency, interruption and commit contracts of ``OpenGWASDBStore.staging``.

The staging context is the only thing between a half-written build and a
published Store Release, and every guarantee it makes is about a situation
with more than one participant: a second invocation for the same destination,
an error mid-build, a ``KeyboardInterrupt``, or a failure during the commit
swap itself. These tests drive the real context manager rather than a build,
so the interleavings are exact and the suite stays fast.
"""

from __future__ import annotations

import errno
import shutil
from pathlib import Path

import pytest

from opengwasdb.store.open import OpenGWASDBStore


def _staging_siblings(dst: Path) -> list[Path]:
    """Every staging work directory ``dst`` could have created beside it.

    The live pattern is ``.{name}.tmp.{pid}.{random}``; matching the ``.tmp``
    prefix also catches the fixed ``.{name}.tmp`` an older build left behind,
    so this asserts "no staging directory remains" for both.
    """
    return sorted(dst.parent.glob(f".{dst.name}.tmp*"))


def test_a_second_no_overwrite_commit_fails_loudly_and_leaves_the_winner(
    tmp_path: Path,
) -> None:
    """Two no-overwrite builds may start while the destination is absent; the
    first to publish wins and the second is refused at commit time. The
    entry-time existence check is only fail-fast -- it cannot see a
    destination that is published while this build is still running."""
    dst = tmp_path / "dest.opengwasdb"
    with pytest.raises(FileExistsError, match="already exists"):
        with OpenGWASDBStore.staging(dst) as outer:
            outer_work = outer.path
            with OpenGWASDBStore.staging(dst) as inner:
                inner_work = inner.path
                (inner.path / "which").write_bytes(b"inner")
            assert dst.exists(), "the inner context must publish at its exit"
    assert (dst / "which").read_bytes() == b"inner"
    assert not outer_work.exists(), "the refused run cleans up after itself"
    assert not inner_work.exists(), "the committed work directory moved, not copied"
    assert _staging_siblings(dst) == []


def test_a_failed_swap_restores_the_previous_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the new release cannot be moved into place, the old one is moved back
    rather than left stranded at ``.{name}.old``, and the work directory is
    discarded."""
    dst = tmp_path / "release.opengwasdb"
    dst.mkdir()
    (dst / "content").write_bytes(b"old")
    real_rename = Path.rename
    work_holder: list[Path] = []

    def flaky_rename(self: Path, target: Path) -> Path:
        if work_holder and self == work_holder[0]:
            raise OSError(errno.EIO, "simulated swap failure")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky_rename)
    with pytest.raises(OSError, match="simulated swap failure"):
        with OpenGWASDBStore.staging(dst, overwrite=True) as staged:
            work_holder.append(staged.path)
            (staged.path / "content").write_bytes(b"new")
    assert (dst / "content").read_bytes() == b"old"
    assert not work_holder[0].exists()
    assert not dst.with_name(f".{dst.name}.old").exists()
    assert _staging_siblings(dst) == []




def test_an_adopted_release_is_announced_before_it_moves_and_named_by_the_owner_alone(
    tmp_path: Path,
) -> None:
    """``on_adopt`` is told the work directory while the retained release is still where it
    was, so a caller can record where it is going before a kill can strand it there (#594);
    `staging_work_dir` accepts that name and no other: not the destination, another
    release beside it, or a path out of its directory."""
    from opengwasdb.store.open import staging_work_dir

    dst = tmp_path / "dest.opengwasdb"
    retained = tmp_path / "checkpoint" / "staged"
    retained.mkdir(parents=True)
    (retained / "which").write_bytes(b"retained")
    seen: list[tuple[Path, bool]] = []
    with OpenGWASDBStore.staging(
        dst, adopt=retained, on_adopt=lambda work: seen.append((work, retained.exists())),
    ) as staged:
        assert seen == [(staged.path, True)], "announced before the move"
        assert staging_work_dir(dst, staged.path.name) == staged.path
    assert (dst / "which").read_bytes() == b"retained"
    for name in (dst.name, f".{dst.name}.old", f".{dst.name}.tmp.", "checkpoint",
                 f".{dst.name}.tmp.x/../checkpoint", f".other.tmp.{seen[0][0].name}"):
        with pytest.raises(ValueError, match="is not this destination's staging"):
            staging_work_dir(dst, name)
    assert _staging_siblings(dst) == []


def test_a_failed_commit_is_offered_to_hand_back_before_it_is_discarded(
    tmp_path: Path,
) -> None:
    """A commit refused because another release was published meanwhile offers the work
    directory to ``hand_back`` first (#594): taken, it is never deleted; declined, or with
    no ``hand_back`` at all, it is discarded as it always was."""
    from opengwasdb.store.open import DestinationExistsError

    dst = tmp_path / "dest.opengwasdb"
    for takes in (True, False, None):
        offered: list[Path] = []

        def hand_back(
            work: Path, takes: bool | None = takes, offered: list[Path] = offered,
        ) -> bool:
            offered.append(work)
            return bool(takes)

        with pytest.raises(DestinationExistsError, match="another process published"):
            with OpenGWASDBStore.staging(
                dst, hand_back=None if takes is None else hand_back,
            ) as staged:
                (staged.path / "finished").write_bytes(b"work")
                dst.mkdir()
        assert offered == ([] if takes is None else [staged.path])
        assert staged.path.exists() is bool(takes)
        assert not (dst / "finished").exists()
        if takes:
            assert (staged.path / "finished").read_bytes() == b"work"
            shutil.rmtree(staged.path)
        shutil.rmtree(dst)
    assert _staging_siblings(dst) == []
