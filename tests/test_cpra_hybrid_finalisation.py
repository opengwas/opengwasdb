"""A Hybrid completion killed in its Hybrid phases or its finalisation resumes from what it
recorded, and refuses stale or damaged evidence by name (#517).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from tests.cli_output import normalize_cli_output
from tests.cpra_hybrid_cases import (
    _RESUME,
    _build_hybrid,
    _complete_hybrid_args,
    _completed_straight_through,
    _conflicting,
    _counting_crossovers_and_builds,
    _interrupted,
    _recorded_band_files,
    _refused_as_held,
    _resumed,
    _same_hybrid_release,
    _tiny_dense_shards,
)
from tests.cpra_hybrid_cases import study as study

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


def _first_removal_only(real: Any, owner: Any, stage: str, path: Path) -> None:
    """The Hybrid's unit killed as it sets a Dense copy aside, the copy moved."""
    real(owner, stage, path)


def test_a_hybrid_completion_killed_in_its_hybrid_phases_reuses_its_dense_pass(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Killed before the merge (nothing recorded but blocks), then in the Hybrid's own phases,
    then after it had set three Dense copies aside, then with the Hybrid finished and unpublished,
    whose staged release a hard kill leaves beside the destination (#594): each resume reuses
    the whole Dense pass once it is recorded -- no block, band, crossover or Dense Top-Hit
    Index again -- puts back what the Hybrid's unit changed, replays it whole, and publishes
    the uninterrupted run's release; one whose record holds the Hybrid finished checks its
    inputs, as every resume does, and publishes it as it is."""
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.test_cpra_completion import counting

    src = _build_hybrid(tmp_path, study)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    checkpoint = Path(str(dst.parent / f".{dst.name}.checkpoint"))
    resume = [_RESUME, str(checkpoint)]

    _interrupted(monkeypatch, args, dst, dense_complete, "_merge_checkpoint_fills")
    assert not (checkpoint / "finalisation").exists() and not (checkpoint / "staged").exists()
    assert len(list((checkpoint / "blocks").iterdir())) == 2, "fixture: both blocks"

    ledger = _interrupted(monkeypatch, resume, dst, hybrid_complete, "_remap_shared_axis")
    assert ledger.reused == [] and (checkpoint / "staged").is_dir()
    _refuses_a_damaged_hybrid_replay(checkpoint, dst)
    blocks = counting(monkeypatch, dense_complete, "_run_block")
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    # Killed setting aside its third Dense copy, the first not also kept as a copy: a
    # variant axis file (`analyses.tsv` and `overview.html` go first, `_drop_dense_copies`).
    ledger = _interrupted(monkeypatch, resume, dst, hybrid_checkpoint.Finalisation, "set_aside",
                          after=2, partial=_first_removal_only)
    assert ledger.reused == ["dense_merge", "dense_bands", "dense_records", "dense_index"]
    assert (blocks, sum(written), builds, ledger.bands_written) == ([], 0, [], 0)
    assert ledger.replayed == [], "killed before the Hybrid's unit changed a file"

    ledger = _interrupted(monkeypatch, resume, dst, hybrid_checkpoint.Finalisation, "publishing")
    assert "hybrid" in ledger.replayed and ledger.restored_files >= 1, "the copy set aside"
    # A hard kill leaves the staged release where the run wrote it, beside the destination.
    record = json.loads((checkpoint / "finalisation" / "record.json").read_text())
    (checkpoint / "staged").rename(dst.parent / record["work"])
    # A finished release is published only as its unit recorded it: a file rewritten since
    # is refused by name, before anything is published (#594).
    finished = dst.parent / record["work"] / "manifest.json"
    stamp = finished.stat()
    os.utime(finished, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
    with pytest.raises(hybrid_checkpoint.FinalisationRefused,
                       match="manifest.json, which a finished unit wrote .* rewritten since"):
        hybrid_complete.resume_hybrid_completion(checkpoint)
    assert not dst.exists() and (checkpoint / "staged" / "manifest.json").is_file()
    finished = checkpoint / "staged" / "manifest.json"
    os.utime(finished, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    _refuses_a_finished_resume(checkpoint, dst, src, monkeypatch)
    _survives_kills_as_it_adopts(checkpoint, dst, src)

    runs = counting(monkeypatch, dense_complete, "_run_completion")
    checks = counting(monkeypatch, hybrid_complete, "check_resumed_pass")
    decoded = counting(monkeypatch, hybrid_complete, "_read_source_overflow")
    # Held through its publication and the removal of its checkpoint (#594 review).
    with _conflicting(monkeypatch, hybrid_complete._ResumedPass, "published",
                      [[*args, "--overwrite"], resume]) as held:
        _resumed(checkpoint)
    _refused_as_held(held, 2)
    assert hybrid_checkpoint.LAST_LEDGER[0].reused[-1] == "hybrid"
    assert (runs, checks, blocks, sum(written), builds) == ([], [1], [], 0, [])
    assert decoded == [], "the source records its floors: no Overflow to decode for them"
    assert list(dst.parent.glob(f".{dst.name}.tmp.*")) == [], "no staging directory left"
    _same_hybrid_release(straight, dst)


def _refuses_a_damaged_hybrid_replay(checkpoint: Path, dst: Path) -> None:
    """A Hybrid unit is replayed only from the Dense pass its markers recorded (#594 review):
    a Dense file the pass wrote and the unit never removes -- the reference EAF and the EAF
    baseline, which no band record lists, and a band's z shard, shrunk -- gone or another
    size is refused by name, the destination untouched and the staged release kept. (The
    copies the unit sets aside are put back, never taken for removed: the replay after the
    kill in `set_aside` below.)"""
    from opengwasdb.completion.hybrid_checkpoint import FinalisationRefused
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion

    staged = checkpoint / "staged"

    def shard_of(plane: str) -> Path:
        found = sorted(p for p in (staged / "dense").rglob("*")
                       if p.is_file() and f"/{plane}/c/" in p.as_posix())
        assert found, f"fixture: a recorded {plane} shard"
        return found[0]

    for path, shrink in ((shard_of("eaf_reference"), False), (shard_of("eaf_baseline"), False),
                         (shard_of("z"), True)):
        kept, stamp = path.read_bytes(), path.stat()
        if shrink:
            path.write_bytes(kept[:-1])
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        else:
            path.unlink()
        with pytest.raises(FinalisationRefused,
                           match=f"{path.relative_to(staged)}, which a finished unit wrote"):
            resume_hybrid_completion(checkpoint)
        assert not dst.exists() and (staged / "dense").is_dir()
        path.write_bytes(kept)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def _hard_killed(checkpoint: Path, module: Any, name: str) -> None:
    """Resume ``checkpoint`` in a forked process killed by SIGKILL as soon as ``module.name``
    returns: no handler runs, as when a job is killed (#594 review)."""
    import multiprocessing
    import signal

    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion

    def run() -> None:
        real = getattr(module, name)

        def then_killed(*a: Any, **k: Any) -> Any:
            out = real(*a, **k)
            os.kill(os.getpid(), signal.SIGKILL)
            return out

        setattr(module, name, then_killed)
        resume_hybrid_completion(checkpoint)

    child = multiprocessing.get_context("fork").Process(target=run)
    child.start()
    child.join(120)
    assert child.exitcode == -signal.SIGKILL, child.exitcode


def _survives_kills_as_it_adopts(checkpoint: Path, dst: Path, src: Path) -> None:
    """A resume killed the moment it has recorded where the checkpoint's staged release is
    going, then two killed the moment they have moved it there, leave a release the one after
    adopts (#594 review): the record names where it is going before it goes, and an empty
    staging directory a kill left before the move is removed. A record
    naming anything but this destination's staging -- the source, the destination itself --
    is refused by name, and nothing it names is moved."""
    import opengwasdb.layouts.hybrid.complete as hybrid_complete
    import opengwasdb.store.open as store_open
    from opengwasdb.completion.hybrid_checkpoint import FinalisationRefused
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion

    record_path = checkpoint / "finalisation" / "record.json"
    _hard_killed(checkpoint, hybrid_complete, "adopting")
    named = dst.parent / json.loads(record_path.read_text())["work"]
    assert (checkpoint / "staged").is_dir() and named.is_dir() and not any(named.iterdir())
    for _ in range(2):
        _hard_killed(checkpoint, store_open, "_adopt_staging_work_dir")
        assert not (checkpoint / "staged").exists() and not dst.exists()
        record = json.loads(record_path.read_text())
        assert (dst.parent / record["work"] / "manifest.json").is_file(), record
    assert not named.exists()
    record = record_path.read_bytes()
    for name in (os.path.relpath(src, dst.parent), dst.name,
                 f".{dst.name}.tmp.x/../{os.path.relpath(src, dst.parent)}"):
        moved = json.loads(record)
        record_path.write_text(json.dumps({**moved, "work": name}))
        with pytest.raises(FinalisationRefused, match="is not this destination's staging"):
            resume_hybrid_completion(checkpoint)
        assert (src / "manifest.json").is_file() and not dst.exists()
    record_path.write_bytes(record)


def _resumed_from_a_checkout(
    checkpoint: Path, tree: Path, *, revised: bool,
) -> subprocess.CompletedProcess[str]:
    """`complete-hybrid-resume` of ``checkpoint`` run by the package copied to ``tree`` --
    an editable checkout moved, or (``revised``) switched to code differing by one byte, its
    size the same -- its installed version, the distribution's metadata, the same (#594
    review)."""
    import opengwasdb

    if not tree.exists():
        shutil.copytree(Path(opengwasdb.__file__).parent, tree / "opengwasdb",
                        ignore=shutil.ignore_patterns("__pycache__"))
    module = tree / "opengwasdb" / "layouts" / "dense" / "complete.py"
    ours, theirs = b'"""Dense Reference Completion', b'"""dense Reference Completion'
    text = module.read_bytes().replace(theirs, ours, 1)
    assert text.startswith(ours), "fixture: the module's first line"
    module.write_bytes(text.replace(ours, theirs, 1) if revised else text)
    run = (
        "import sys, opengwasdb, opengwasdb.version as v; "
        "assert opengwasdb.__file__.startswith(sys.argv[1]), opengwasdb.__file__; "
        "assert v.__version__ == sys.argv[2], v.__version__; "
        "from opengwasdb.cli.main import app; app(sys.argv[3:], prog_name='opengwasdb')"
    )
    return subprocess.run(
        [sys.executable, "-c", run, str(tree), opengwasdb.version.__version__, _RESUME,
         str(checkpoint)],
        cwd=tree, env={**os.environ, "PYTHONPATH": str(tree)}, capture_output=True, text=True,
        timeout=240, check=False,
    )


#: `_run_switched`'s script: a Python process that imports the completion from the checkout
#: it is run from, then sees that checkout switched to code differing by one byte, its size
#: the same -- at once (``before``), as it imputes its first LD block (``in-ld``), or never
#: (``fresh``) -- and runs the CLI given it, under this module's fixture's patches.
_SWITCHED = """
import sys
from pathlib import Path

import pytest

tree, when, *args = sys.argv[1:]
from opengwasdb.layouts.dense import complete as dense  # the band writer, loaded

module = Path(dense.__file__)
assert module.is_relative_to(tree), module
from opengwasdb.cli.main import app
from tests.test_cpra_completion import _project_on_the_first_eigenvector
from tests.cpra_hybrid_cases import _tiny_dense_shards

patch = pytest.MonkeyPatch()
_tiny_dense_shards(patch)
_project_on_the_first_eigenvector(patch)
# One worker, as tests/conftest.py runs a completion: the switch below patches this process.
from opengwasdb.cli import main as cli_main

patch.setattr(cli_main, "_completion_workers", lambda n_workers: n_workers or 1)


def switch():
    text = module.read_bytes()
    assert text.startswith(b'\"\"\"Dense Reference Completion'), "fixture: the first line"
    module.write_bytes(text.replace(b'\"\"\"Dense', b'\"\"\"dense', 1))


if when == "before":
    switch()
elif when == "in-ld":
    first = dense._run_block

    def switching(*a, **k):
        if dense._run_block is switching:
            dense._run_block = first
            switch()
        return first(*a, **k)

    patch.setattr(dense, "_run_block", switching)
app(args, prog_name="opengwasdb")
"""


def _run_switched(tree: Path, when: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    """``args`` run by `_SWITCHED`, from a copy of this package at ``tree``, the checkout of
    an editable install (#594 review)."""
    import opengwasdb

    if not (tree / "opengwasdb").exists():
        shutil.copytree(Path(opengwasdb.__file__).parent, tree / "opengwasdb",
                        ignore=shutil.ignore_patterns("__pycache__"))
    repo = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-c", _SWITCHED, str(tree), when, *args], cwd=tree,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (tree, repo, repo / "tests")))},
        capture_output=True, text=True, timeout=240, check=False,
    )


def _refuses_a_checkout_switched_under_a_loaded_writer(
    src: Path, panel: Path, study: tuple[Path, ...], straight: Path, tmp_path: Path,
) -> None:
    """A process that has loaded the band writer from an editable checkout, which is then
    switched to other code -- its installed version the same -- before the run begins, or
    while it imputes its LD blocks, is refused before it records anything of its
    finalisation: the code it runs is not the code its files now hold, so a record bound to
    either would be bound wrongly, and a band it wrote would be reused by the other (#594
    review). Retried in a fresh process, whose code is its files', it publishes the
    uninterrupted release."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for

    for when in ("before", "in-ld"):
        tree, dst = tmp_path / f"switched-{when}", tmp_path / f"switched-{when}-release"
        result = _run_switched(tree, when, _complete_hybrid_args(src, dst, panel, study))
        error = normalize_cli_output(result.stderr)  # as the CLI wrapped and styled it, plain
        assert result.returncode != 0, (when, result.stdout, error[-2000:])
        assert "is not the code this process loaded: layouts/dense/complete.py" in error, error
        checkpoint = checkpoint_dir_for(dst)
        assert not dst.exists() and not (checkpoint / "finalisation").exists()
        if when == "in-ld":
            assert sorted((checkpoint / "blocks").glob("*.npz")), "fixture: blocks, then refused"
        retry = (["complete-hybrid-resume", str(checkpoint)] if checkpoint.exists()
                 else _complete_hybrid_args(src, dst, panel, study))
        done = _run_switched(tree, "fresh", retry)
        assert done.returncode == 0, (when, done.stdout, done.stderr[-3000:])
        _same_hybrid_release(straight, dst)


def _refused_from_a_checkout(
    checkpoint: Path, dst: Path, tree: Path, *, revised: bool, naming: str,
) -> str:
    """`_resumed_from_a_checkout` refused, naming ``naming``, the checkpoint kept; its error."""
    result = _resumed_from_a_checkout(checkpoint, tree, revised=revised)
    error = normalize_cli_output(result.stderr)  # as the CLI wrapped and styled it, plain
    assert result.returncode != 0 and "FinalisationRefused" in error, (result.stdout, error)
    assert f"recorded under other {naming} (" in error, error
    assert not dst.exists() and (checkpoint / "staged").is_dir()
    return error


def _refuses_a_damaged_source_overflow(
    src: Path, refused: Callable[[str], None],
) -> None:
    """The source's Overflow SE shard truncated to two bytes, its mtime kept, then gone: each
    refused by name (``refused``, given the message) before anything recorded is reused,
    as a fresh completion refuses the shard, then put back as it was (#594 review). The
    record holds what the run that began it found of the source's files outside its Dense
    Component; nothing is decoded to check it."""
    shard = src / "data.zarr" / "ragged" / "se" / "c" / "0"
    kept, stamp = shard.read_bytes(), shard.stat()
    assert len(kept) > 2, "fixture: a shard to truncate"
    shard.write_bytes(kept[:2])
    os.utime(shard, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    refused("data.zarr/ragged/se/c/0, which the source held at")
    shard.unlink()
    refused("data.zarr/ragged/se/c/0, which the source held at")
    shard.write_bytes(kept)
    os.utime(shard, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def _refuses_a_finished_resume(
    checkpoint: Path, dst: Path, src: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checkpoint whose record holds the Hybrid finished, its publication all that is left,
    is refused by name, each put back after, the destination untouched and the staged
    release kept (#594): another package version; an Analysis left Observed-Only, or a
    recorded sample size, unlike what the record was made under; a record without a binding
    the resume does not make again (`DERIVED_BINDINGS`); a data file away from the manifest
    truncated, or gone; the source's Overflow damaged since the run read it."""
    import opengwasdb.version
    from opengwasdb.completion.hybrid_checkpoint import FinalisationRefused
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    def refused(message: str) -> None:
        with pytest.raises(FinalisationRefused, match=message):
            hybrid_complete.resume_hybrid_completion(checkpoint)
        assert not dst.exists() and (checkpoint / "staged" / "manifest.json").is_file()

    with monkeypatch.context() as other:
        other.setattr(opengwasdb.version, "__version__", "0.0.0+another")
        refused(r"recorded under other package \(")
    # Its checkout switched to other code, the installed version unchanged (#594 review).
    _refused_from_a_checkout(checkpoint, dst, checkpoint.parent / "checkout", revised=True,
                             naming="implementation")
    _refuses_a_damaged_source_overflow(src, refused)
    params_path = checkpoint / "build_params.json"
    params = params_path.read_bytes()
    for key, value in (
        ("hybrid_completion", {**json.loads(params)["hybrid_completion"],
                               "not_imputed": [{"analysis_id": "extra", "reason": "r"}]}),
        ("analysis_sample_sizes", {"edited": 1}),
    ):
        params_path.write_text(json.dumps({**json.loads(params), key: value}))
        refused(rf"params\.{key} \(")
        params_path.write_bytes(params)
    record_path = checkpoint / "finalisation" / "record.json"
    record = record_path.read_bytes()
    bindings = json.loads(record)["bindings"]
    assert {"axis", "analyses", "crossovers"} <= set(bindings), "fixture: a whole record"
    del bindings["axis"]
    record_path.write_text(json.dumps({**json.loads(record), "bindings": bindings}))
    refused(r"recorded under other axis \(None")
    record_path.write_bytes(record)
    staged = checkpoint / "staged"
    data = sorted(p for p in (staged / "dense").rglob("*") if p.is_file() and "/z/c/" in str(p))
    assert data, "fixture: the Dense z plane's shards"
    kept = data[0].read_bytes()
    stamp = data[0].stat()
    data[0].write_bytes(kept[:-1])
    os.utime(data[0], ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    refused(f"{data[0].relative_to(staged)}, which a finished unit wrote")
    data[0].unlink()
    refused(f"{data[0].relative_to(staged)}, which a finished unit wrote")
    data[0].write_bytes(kept)
    os.utime(data[0], ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def test_a_finalisation_resume_refuses_stale_or_damaged_evidence_by_name(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorded finalisation is reused only as it was recorded, under the inputs it was
    recorded under (#594). Refused by name, each restored after, the staged release kept:
    another package version (the algorithm); an Analysis left Observed-Only that was not
    (an exclusion); a band's shard rewritten since; a band's record torn; markers out of
    sequence; a record of another format; a second run on the checkpoint. The source's own
    changes are refused before anything is adopted, as #569's resume refuses them. The
    checkpoint then resumes to the uninterrupted release; a checkpoint whose release was
    published is refused as spent."""
    import opengwasdb.version
    from opengwasdb.completion.hybrid_checkpoint import FinalisationRefused, RunLock
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion
    from tests.test_cpra_completion import _checkpoint_bytes

    src = _build_hybrid(tmp_path, study)
    _tiny_dense_shards(monkeypatch)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    checkpoint = Path(str(dst.parent / f".{dst.name}.checkpoint"))
    _interrupted(monkeypatch, args, dst, dense_complete, "_finalise_release")
    record_dir = checkpoint / "finalisation"
    band_file = sorted(_recorded_band_files(checkpoint))[0]

    def refused(error: type[Exception], message: str) -> None:
        with pytest.raises(error, match=message):
            resume_hybrid_completion(checkpoint)
        assert (checkpoint / "staged").is_dir() and not dst.exists()

    with monkeypatch.context() as other:
        other.setattr(opengwasdb.version, "__version__", "0.0.0+another")
        refused(FinalisationRefused, r"recorded under other package \(")
    params_path = checkpoint / "build_params.json"
    params = params_path.read_bytes()
    edited = json.loads(params)
    edited["hybrid_completion"]["not_imputed"] = [{"analysis_id": "extra", "reason": "r"}]
    params_path.write_text(json.dumps(edited))
    refused(FinalisationRefused, r"params\.hybrid_completion \(")
    # The record binds the code the run completes with, not where it is installed: an
    # editable checkout switched to other code -- its installed version the same -- is
    # refused, a copy of this code elsewhere is not (the exclusion edited above is refused
    # alone).
    tree = tmp_path / "checkout"
    _refused_from_a_checkout(checkpoint, dst, tree, revised=True, naming="implementation")
    moved = _refused_from_a_checkout(checkpoint, dst, tree, revised=False,
                                     naming="params.hybrid_completion")
    assert "implementation" not in moved, moved
    params_path.write_bytes(params)
    _refuses_a_checkout_switched_under_a_loaded_writer(src, panel, study, straight, tmp_path)

    shard = checkpoint / "staged" / band_file
    recorded = shard.stat()
    os.utime(shard, ns=(recorded.st_atime_ns, recorded.st_mtime_ns + 10**9))
    refused(FinalisationRefused, f"{band_file}, which a finished unit wrote .* rewritten since")
    os.utime(shard, ns=(recorded.st_atime_ns, recorded.st_mtime_ns))
    band_record = sorted((record_dir / "bands").glob("band-*.npz"))[-1]
    original = band_record.read_bytes()
    band_record.write_bytes(original[: len(original) // 2])
    refused(FinalisationRefused, f"{band_record} cannot be read")
    band_record.write_bytes(original)
    marker = record_dir / "dense_bands.json"
    kept = marker.read_bytes()
    marker.unlink()
    refused(FinalisationRefused, "markers are torn: dense_records without dense_bands")
    marker.write_bytes(kept)
    record = (record_dir / "record.json").read_bytes()
    (record_dir / "record.json").write_text(json.dumps({**json.loads(record), "format": 0}))
    refused(FinalisationRefused, "record is format 0; this version reads 2")
    (record_dir / "record.json").write_bytes(record)
    holder = RunLock(checkpoint)
    holder.acquire()
    try:
        refused(FileExistsError, "Another complete-hybrid or complete-hybrid-resume")
    finally:
        holder.release()
    _reads_its_checkpoint_only_under_its_lock(checkpoint, dst, monkeypatch)
    # The source's own change is refused before the record is touched, as before #594.
    before = _checkpoint_bytes(checkpoint)
    manifest = src / "manifest.json"
    kept = manifest.read_bytes()
    manifest.write_bytes(kept + b"\n")
    refused(ValueError, "records source_identity=")
    manifest.write_bytes(kept)
    assert _checkpoint_bytes(checkpoint) == before
    _refuses_a_damaged_source_overflow(src, partial(refused, FinalisationRefused))

    _keeps_a_finished_release_its_commit_failed(checkpoint, dst, monkeypatch)
    # Killed the moment its commit has swapped the release in, before its checkpoint goes.
    import opengwasdb.store.open as store_open

    _hard_killed(checkpoint, store_open, "_commit_staged_release")
    _same_hybrid_release(straight, dst)
    assert (record_dir / "publishing.json").exists()
    with pytest.raises(FileExistsError, match="it was published, and the checkpoint is spent"):
        resume_hybrid_completion(checkpoint)
    _same_hybrid_release(straight, dst)
    assert list(dst.parent.glob(f".{dst.name}.tmp.*")) == []


def _reads_its_checkpoint_only_under_its_lock(
    checkpoint: Path, dst: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resume reads its checkpoint once, holding the destination (#594 review): an
    `--overwrite` start that discards the checkpoint, claims one of its own with other
    parameters and is interrupted, all before the resume takes the lock, leaves the resume
    working the replacement it then finds -- here one naming another source, which it
    refuses by name -- never the parameters it was started with. The destination is the
    one the checkpoint is named for (`checkpoint_dir_for`): a record naming another is
    refused, and so is a checkpoint not named for one; each is left as it was."""
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion
    from tests.test_cpra_completion import _checkpoint_bytes

    before = _checkpoint_bytes(checkpoint)
    aside = checkpoint.with_name("discarded-by-the-overwrite")
    original = (checkpoint / "build_params.json").read_bytes()
    params = json.loads(original)
    another = dst.parent / "another-source"
    replacement = {**params, "hybrid_completion": {
        **params["hybrid_completion"], "source_path": str(another)}}
    real, raced = hybrid_checkpoint.RunLock.acquire, []

    def overwritten_first(lock: Any) -> None:
        if not raced:  # the overwrite runs, and is interrupted, before this lock is taken
            raced.append(1)
            checkpoint.rename(aside)
            checkpoint.mkdir()
            (checkpoint / "build_params.json").write_text(json.dumps(replacement))
        real(lock)

    with monkeypatch.context() as patched:
        patched.setattr(hybrid_checkpoint.RunLock, "acquire", overwritten_first)
        with pytest.raises(Exception, match="another-source"):
            resume_hybrid_completion(checkpoint)
    assert raced and not dst.exists() and not another.exists()
    shutil.rmtree(checkpoint)
    aside.rename(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before

    elsewhere = {**params, "hybrid_completion": {
        **params["hybrid_completion"], "dest_path": str(dst.parent / "elsewhere")}}
    (checkpoint / "build_params.json").write_text(json.dumps(elsewhere))
    with pytest.raises(ValueError, match="records the destination .*elsewhere"):
        resume_hybrid_completion(checkpoint)
    (checkpoint / "build_params.json").write_bytes(original)
    renamed = checkpoint.with_name("renamed-checkpoint")
    checkpoint.rename(renamed)
    with pytest.raises(ValueError, match="is not named for a destination"):
        resume_hybrid_completion(renamed)
    renamed.rename(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before and not dst.exists()


def _keeps_a_finished_release_its_commit_failed(
    checkpoint: Path, dst: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resume whose adoption, or whose commit, fails keeps the staged release (#594
    review): adopting it raising leaves it in the checkpoint; another release published at
    the destination meanwhile refuses the commit, and an error in the commit before its swap,
    each hand it back to the checkpoint, the destination as it was; a kill once the record
    says what it is publishing leaves it beside the destination, where the record names it.
    Each time the next resume finds it."""
    import opengwasdb.store.open as store_open
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion

    staged = checkpoint / "staged"

    def failing(module: Any, name: str, error: BaseException) -> None:
        def fails(*a: Any, **k: Any) -> Any:
            raise error

        with monkeypatch.context() as patched:
            patched.setattr(module, name, fails)
            with pytest.raises(type(error)):
                resume_hybrid_completion(checkpoint)
        assert (staged / "dense" / "manifest.json").is_file(), f"kept after {name}"
        assert list(dst.parent.glob(f".{dst.name}.tmp.*")) == [] and not dst.exists()

    failing(hybrid_complete, "adopting", OSError("adopting failed"))
    failing(store_open, "_commit_staged_release", KeyboardInterrupt())
    assert (staged / "manifest.json").is_file(), "the commit's: the Hybrid finished"
    interloper = dst / "manifest.json"

    real_commit = store_open._commit_staged_release

    def lost_race(*a: Any, **k: Any) -> Any:
        dst.mkdir()  # another release published at the destination while this one finished
        interloper.write_text("{}")
        return real_commit(*a, **k)

    with monkeypatch.context() as patched:
        patched.setattr(store_open, "_commit_staged_release", lost_race)
        with pytest.raises(FileExistsError, match="another process published"):
            resume_hybrid_completion(checkpoint)
    assert (staged / "manifest.json").is_file() and interloper.read_text() == "{}"
    shutil.rmtree(dst)
    _hard_killed(checkpoint, hybrid_checkpoint.Finalisation, "publishing")
    record = json.loads((checkpoint / "finalisation" / "record.json").read_text())
    assert not staged.exists() and not dst.exists()
    assert (dst.parent / record["work"] / "manifest.json").is_file()
