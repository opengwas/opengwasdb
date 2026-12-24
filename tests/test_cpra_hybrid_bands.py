"""A Hybrid completion's Dense bands: the same release whatever their height or column parts,
its Overflow remapped across workers, and a completion killed in its bands resuming from
the bands it recorded (#517).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from typer.testing import CliRunner

from opengwasdb.cli.main import app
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


def _first_plane_only(real: Any, plan: Any, codes: dict[str, Any], r0: int, r1: int) -> None:
    """A band killed after one plane of its rows is written: a partly written group."""
    name = sorted(codes)[0]
    real(plan, {name: codes[name]}, r0, r1)


def _published_unrewritten(dst: Path, files: dict[str, list[int]]) -> None:
    """Each of ``files`` is in the published release as it was recorded: a band verified
    once is never written again (its mtime is the first write's)."""
    assert files, "fixture: bands were recorded"
    for name, (size, mtime) in files.items():
        info = (dst / name).stat()
        assert (info.st_size, info.st_mtime_ns) == (size, mtime), name


def test_a_hybrid_completion_writes_the_same_release_whatever_its_band_height(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#599 round 3: the band write's height is chosen from what a band costs, so a release
    must not depend on it. Bands a shard high and bands three shards high write the same
    release, cell for cell and record for record, crossovers and side tables included."""
    from opengwasdb.layouts.dense import complete as dense_complete

    src = _build_hybrid(tmp_path, study)
    _tiny_dense_shards(monkeypatch)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    z = zarr.open_group(str(straight / "dense" / "data.zarr"), mode="r")["z"]
    assert -(-z.shape[0] // z.shards[0]) >= 4, "fixture: bands a shard high, several"
    monkeypatch.setattr(dense_complete, "_BAND_ROWS", 3 * int(z.shards[0]))
    taller = tmp_path / "taller"
    heights: list[int] = []
    real = dense_complete._write_band

    def recorded(plan: Any, codes: Any, r0: int, r1: int) -> None:
        heights.append(r1 - r0)
        real(plan, codes, r0, r1)

    monkeypatch.setattr(dense_complete, "_write_band", recorded)
    done = CliRunner().invoke(app, _complete_hybrid_args(src, taller, panel, study))
    assert done.exit_code == 0, (done.output, done.exception)
    assert max(heights) == 3 * int(z.shards[0]), "fixture: bands three shards high"
    _same_hybrid_release(straight, taller)


def _two_column_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Completed Dense planes in shards two rows high and two Analyses wide: this study's
    three Analyses in two column shards, its axis in several row shards."""
    from reader_constants import set_reader_constant

    import opengwasdb.layouts.dense.complete as dense_complete
    import opengwasdb.store_reader.layout as layout_module

    set_reader_constant(monkeypatch, layout_module, "DENSE_SHARD_SHAPE", (2, 2))
    set_reader_constant(monkeypatch, layout_module, "DENSE_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "DEFAULT_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "_BAND_ROWS", 2)


def _count_fill_reads(monkeypatch: pytest.MonkeyPatch, module: Any, log: Path) -> None:
    """Log each fill file a band's worker reads: its path, the records read from it, and
    the column shards (two Analyses wide) those records' Analyses fall in."""
    real = module.iter_fill_records

    def counted(path: Path) -> Any:
        n, shards = 0, set()
        for records in real(path):
            n += len(records)
            shards |= {int(a) // 2 for a in records["ai"]}
            yield records
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"{path}\t{n}\t{','.join(map(str, sorted(shards)))}\n")

    monkeypatch.setattr(module, "iter_fill_records", counted)


def test_a_hybrid_completion_writes_the_same_release_whatever_its_column_parts(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#599 review round 2: a band's work is split by column shard as well as by row, so the
    write uses the CPUs it is given. A band in two parts, each a column shard written by a
    worker of its own (the parent writing the band's narrow `n` rows and its record), writes
    the release a band whole writes, cell for cell and record for record, crossovers and side
    tables included; and a run killed inside a part resumes to it."""
    from opengwasdb.layouts.dense import complete as dense_complete

    src = _build_hybrid(tmp_path, study)
    _two_column_shards(monkeypatch)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    z = zarr.open_group(str(straight / "dense" / "data.zarr"), mode="r")["z"]
    assert z.shape[1] == 3 and z.shards[1] == 2, "fixture: two column shards"
    monkeypatch.setattr(dense_complete, "_PART_SHARDS", 1)
    parts: list[tuple[int, int]] = []
    real = dense_complete._write_part

    def spied(plan: Any, codes: Any, r0: int, r1: int, c0: int, c1: int) -> None:
        parts.append((c0, c1))
        real(plan, codes, r0, r1, c0, c1)

    monkeypatch.setattr(dense_complete, "_write_part", spied)
    reads = tmp_path / "fill-reads.tsv"
    _count_fill_reads(monkeypatch, dense_complete, reads)
    gaps = tmp_path / "read-gaps.txt"
    seed = dense_complete._seed_band

    def seeded(plan: Any, r0: int, r1: int, part: Any) -> Any:
        with open(gaps, "a", encoding="utf-8") as fh:  # a file: the parts run in workers
            fh.write(f"{zarr.config.get('array.sharding_coalesce_max_gap_bytes')}\n")
        return seed(plan, r0, r1, part)

    monkeypatch.setattr(dense_complete, "_seed_band", seeded)
    split = tmp_path / "split"
    done = CliRunner().invoke(
        app, [*_complete_hybrid_args(src, split, panel, study), "--n-workers", "3"])
    assert done.exit_code == 0, (done.output, done.exception)
    _same_hybrid_release(straight, split)
    # Review round 4: a part reads its source cells as a banded pass does, a shard's byte
    # ranges one by one, never coalesced across its other parts' chunks between them.
    from opengwasdb.store.arrays import BAND_COALESCE_GAP_BYTES

    seen = gaps.read_text(encoding="utf-8").split()
    assert seen and set(seen) == {str(BAND_COALESCE_GAP_BYTES)}, seen
    # Review round 3: each part reads its own Analyses' fills, not its band's every fill.
    # The merge routes them by band and column shard, so each fill file is read once, by
    # the part whose columns hold every record in it.
    read = [line.split("\t") for line in reads.read_text(encoding="utf-8").splitlines()]
    assert sum(int(n) for _, n, _ in read) > 0, "fixture: the parts read fills"
    paths = [path for path, _, _ in read]
    assert len(paths) == len(set(paths)), "a fill file read once"
    assert all(len(set(shards.split(","))) == 1 for _, _, shards in read if shards), (
        "a fill file holds one column shard's records")
    reads.unlink()

    killed = tmp_path / "killed"
    _interrupted(monkeypatch, _complete_hybrid_args(src, killed, panel, study), killed,
                 dense_complete, "_write_part", after=3)
    assert set(parts) == {(0, 2), (2, 3)}, "fixture: each band written in two parts"
    from opengwasdb.completion.checkpoint import checkpoint_dir_for

    _resumed(checkpoint_dir_for(killed))
    _same_hybrid_release(straight, killed)


def test_a_hybrid_completion_remaps_its_overflow_in_runs_across_workers(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#599 review: the Overflow's remap onto the shared axis and its spill run in runs of
    Analyses across the workers, each spilling to files of its own, which the rebuild's
    writer adopts in Analysis order: the release is the one-process rebuild's."""
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    cut = hybrid_complete.analysis_runs
    offsets = np.array([0, 0, 5, 6, 6, 30, 31])
    assert cut(offsets, 5) == [(0, 2), (2, 4), (4, 5), (5, 6)]
    assert cut(offsets, 100) == [(0, 6)] and cut(offsets, 1)[-1] == (5, 6)
    src = _build_hybrid(tmp_path, study)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    monkeypatch.setattr(hybrid_complete, "analysis_runs",
                        lambda offsets, _: [(a, a + 1) for a in range(len(offsets) - 1)])
    runs: list[list[tuple[int, int]]] = []
    real = hybrid_complete.banded_pass

    def spied(work: Any, cut: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(work, hybrid_complete._RemapRun):
            runs.append(list(cut))
        return real(work, cut, *args, **kwargs)

    monkeypatch.setattr(hybrid_complete, "banded_pass", spied)
    spread = tmp_path / "spread"
    done = CliRunner().invoke(
        app, [*_complete_hybrid_args(src, spread, panel, study), "--n-workers", "3"])
    assert done.exit_code == 0, (done.output, done.exception)
    assert runs and len(runs[0]) >= 3, "fixture: the remap ran in several runs"
    _same_hybrid_release(straight, spread)


def test_a_band_is_as_many_whole_shards_as_its_measured_cost_fits() -> None:
    """#599 round 3: a band is whole shards (a band ending inside one would read-modify-write
    it), as many as keep its worker's measured bytes (`_band_bytes`) within the target, one
    at least: the pool then runs as many bands as memory holds, however wide the grid."""
    from opengwasdb.layouts.dense import complete as dense_complete

    rows = dense_complete.completion_band_rows
    target, cap = dense_complete._BAND_TARGET_BYTES, dense_complete._BAND_ROW_CAP
    assert rows(100_000, 3_317) == 100_000, "OGS-00011's width: one shard"
    # A narrow grid keeps the bands it had (#247), so its pool still spreads them across the
    # workers: a 2-Analysis Hybrid's 20.6 M rows in 103 bands, not in one.
    assert rows(100_000, 2) == 200_000, "OGS-00033's 2 Analyses: two shards, as before"
    for shard, width in ((100_000, 3_317), (100_000, 64), (1_000, 955), (1_000, 2)):
        band = rows(shard, width)
        assert band % shard == 0 and band >= shard, (shard, width, band)
        assert band == shard or (dense_complete._band_bytes(width, band) <= target
                                 and band <= cap)
        assert (dense_complete._band_bytes(width, band + shard) > target
                or band + shard > cap), (shard, width, band)


def test_a_hybrid_completion_killed_in_its_dense_bands_reuses_every_recorded_band(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Killed between bands, then inside one after a plane of it was written, then before
    the side tables, in the Dense records and before the Dense Top-Hit Index, and resumed each
    time (#594): every
    band recorded is reused, verified by size and mtime and never written again; the band a
    kill fell in is discarded and written whole; each crossover is written by the run that
    writes its band; and the release is the uninterrupted run's, cell for cell and record for
    record, its Dense Top-Hit Index built once, by the run that publishes."""
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_cpra_completion import counting

    src = _build_hybrid(tmp_path, study)
    _tiny_dense_shards(monkeypatch)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    z = zarr.open_group(str(straight / "dense" / "data.zarr"), mode="r")["z"]
    n_bands = -(-z.shape[0] // z.shards[0])
    assert n_bands >= 4, "fixture: several bands"
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    checkpoint = Path(str(dst.parent / f".{dst.name}.checkpoint"))
    resume = [_RESUME, str(checkpoint)]

    # A conflicting overwrite or resume while the run holds its destination is refused at
    # once, and the checkpoint it would have discarded is the run's (#594 review).
    # The destination is what is held, however the checkpoint is spelt.
    spelt = tmp_path / "spelt-otherwise"
    spelt.symlink_to(checkpoint, target_is_directory=True)
    conflicts = [[*args, "--overwrite"], resume, [_RESUME, str(spelt)]]
    with _conflicting(monkeypatch, dense_complete, "_merge_checkpoint_fills", conflicts) as held:
        ledger = _interrupted(monkeypatch, args, dst, dense_complete, "_complete_band", after=1)
    _refused_as_held(held, 3)
    assert ledger.reused == [] and len(_recorded_band_files(checkpoint)) > 0
    first = _recorded_band_files(checkpoint)

    ledger = _interrupted(monkeypatch, resume, dst, dense_complete, "_write_band", after=1,
                          partial=_first_plane_only)
    assert ledger.reused == ["dense_merge"] and ledger.bands_reused == 1
    ledger = _interrupted(monkeypatch, resume, dst, dense_complete, "_write_side_arrays")
    # The band killed with one plane written: its shard discarded, the band written whole.
    assert ledger.bands_reused == 2 and ledger.discarded_files >= 1
    assert ledger.bands_written == 0, "killed before the band write's record"
    assert "dense_bands" in ledger.replayed
    # Killed in the Dense records' unit, after it removed the fill shards: the one removal a
    # unit makes for good, which its replay makes again (#594 review).
    ledger = _interrupted(monkeypatch, resume, dst, dense_complete, "_write_completed_manifest")
    assert ledger.reused == ["dense_merge"] and ledger.bands_reused == n_bands
    assert not (checkpoint / "staged" / "dense" / "fill_shards").exists()
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    ledger = _interrupted(monkeypatch, resume, dst, dense_complete, "_finalise_release")
    assert ledger.reused == ["dense_merge", "dense_bands"] and "dense_records" in ledger.replayed
    assert (sum(written), builds) == (0, []), "every band reused: no crossover written"

    blocks = counting(monkeypatch, dense_complete, "_run_block")
    # Past its side tables, a resume reads each band's counts alone (#594 review): a record
    # whose side-table entries cannot be read still resumes to the same release.
    _side_table_entries_unreadable(checkpoint)
    # Resumed through a symlink to it: the checkpoint it removes once it publishes is the
    # one linked to, and the link, which is not the checkpoint's, is left (#594 review).
    summary = _resumed(spelt)
    assert not checkpoint.exists() and spelt.is_symlink()
    assert summary["n_imputed"] > 0
    assert blocks == [] and builds == [1] and sum(written) == 0
    _same_hybrid_release(straight, dst)
    _published_unrewritten(dst, first)


def _side_table_entries_unreadable(checkpoint: Path) -> None:
    """Every band record's side-table entries and dropped fills -- what only the side tables
    and the fills' log read -- replaced by bytes no array is read from, each record's other
    fields, its counts and files, as they were."""
    import zipfile

    unread = {"dropped", *(f"{t}.{p}" for t in ("z_overflow", "eaf_exceptions", "se_exceptions")
                           for p in ("index", "value"))}
    records = sorted((checkpoint / "finalisation" / "bands").glob("band-*.npz"))
    assert records, "fixture: recorded bands"
    for record in records:
        with zipfile.ZipFile(record) as old:
            members = {info.filename: old.read(info) for info in old.infolist()}
        assert unread <= {name.removesuffix(".npy") for name in members}, sorted(members)
        with zipfile.ZipFile(record, "w") as new:
            for name, data in members.items():
                # The `.npy` magic, then nothing an array is read from: a read raises.
                new.writestr(name, b"\x93NUMPY\x01\x00broken" if name[:-4] in unread else data)

#: `_band_at_work`'s: the real band write, and the descriptor its workers report on.
_BAND_AT_WORK: dict[str, Any] = {}


def _band_at_work(plan: Any, band: int) -> Any:
    """Band 0 written; every later band's worker reports its pid and works on until killed,
    as one mid-band does. Module-level, so the band pool can send it to its workers."""
    import signal

    from tests.test_ordered_pool import report_pid

    if band == 0:
        return _BAND_AT_WORK["real"](plan, band)
    report_pid(_BAND_AT_WORK["report"])
    signal.pause()


def test_a_hybrid_completion_killed_outright_takes_its_band_workers_with_it(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completion with two band workers, its own process killed by SIGKILL while both are
    mid-band, leaves no worker writing or holding its destination (#594 review): both exit
    with it (`killed_with_its_workers`), and a resume started at once is not refused, reuses
    the band recorded before the kill and publishes the uninterrupted run's release."""
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.completion.checkpoint import checkpoint_dir_for
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_hybrid_completion import _band_write_host
    from tests.test_ordered_pool import killed_with_its_workers

    src = _build_hybrid(tmp_path, study)
    _tiny_dense_shards(monkeypatch)
    # Two band workers whatever the host's memory: a small runner's budget, after a long
    # session, would size the pool to one, and the second worker this waits for never starts.
    _band_write_host(monkeypatch, "ample")
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    checkpoint = Path(str(dst.parent / f".{dst.name}.checkpoint"))
    args = [*_complete_hybrid_args(src, dst, panel, study), "--n-workers", "2"]

    def run(report: int) -> None:
        _BAND_AT_WORK.update(real=dense_complete._complete_band, report=report)
        monkeypatch.setattr(dense_complete, "_complete_band", _band_at_work)  # here alone
        CliRunner().invoke(app, args)

    killed_with_its_workers(run, 2, within=120)
    assert not dst.exists() and (checkpoint / "finalisation" / "record.json").is_file()
    _resumed(checkpoint)
    assert hybrid_checkpoint.LAST_LEDGER[0].bands_reused >= 1, "band 0, recorded before"
    _same_hybrid_release(straight, dst)

    # A Python caller that runs the completion on a thread of its own, killed outright.
    threaded = tmp_path / "threaded"

    def on_a_thread(report: int) -> None:
        import threading

        from opengwasdb.completion.ld_panel import PanelSource
        from opengwasdb.completion.options import CompletionOptions
        from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

        _BAND_AT_WORK.update(real=dense_complete._complete_band, report=report)
        monkeypatch.setattr(dense_complete, "_complete_band", _band_at_work)  # here alone
        caller = threading.Thread(target=complete_hybrid_store, args=(
            src, threaded, PanelSource(str(panel), "EUR", None),
            CompletionOptions(release_id="completed", n_workers=2),
        ), kwargs={"byte_genome": study[0], "dbsnp": tmp_path / "dbsnp" / "table"})
        caller.start()
        caller.join()

    killed_with_its_workers(on_a_thread, 2, within=120)
    _resumed(checkpoint_dir_for(threaded))
    _same_hybrid_release(straight, threaded)

    interrupted = tmp_path / "interrupted"
    _interrupted_as_it_takes_a_band(
        [*_complete_hybrid_args(src, interrupted, panel, study), "--n-workers", "2"],
        monkeypatch)
    _resumed(checkpoint_dir_for(interrupted))
    _same_hybrid_release(straight, interrupted)


def _band_held(plan: Any, band: int) -> Any:
    """Band 0 written; every later band's worker reports its pid and waits for the test's
    word before it writes its band, as one mid-band when the run is interrupted does."""
    import select

    from tests.test_ordered_pool import report_pid

    if band:
        report_pid(_BAND_AT_WORK["report"])
        select.select([_BAND_AT_WORK["go"]], [], [])
    return _BAND_AT_WORK["real"](plan, band)


def _interrupted_as_it_takes_a_band(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """The real CLI given ``args`` (two band workers) in a process of its own, sent SIGINT --
    Ctrl-C -- while it takes band 0's outcome, both workers mid-band, and again as it waits
    on them (#594 review). The second is held back while they finish their bands: the run
    hands its staged release back to its checkpoint, and lets go of its destination, only
    once neither worker lives -- at each, the test sees every worker gone -- so none writes
    to a release handed back, or after another run takes the destination. The run exits,
    publishing nothing, and leaves its checkpoint to resume."""
    import concurrent.futures
    import logging
    import multiprocessing
    import signal

    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_ordered_pool import _alive, _Lines, stopped

    report_r, report_w = os.pipe()
    go_r, go_w = os.pipe()
    real_progress, real_release = dense_complete.log_progress, hybrid_checkpoint.RunLock.release
    real_hand_back = hybrid_checkpoint.hand_back
    real_shutdown = concurrent.futures.ProcessPoolExecutor.shutdown
    taken: list[bool] = []

    def say(*words: object) -> None:
        os.write(report_w, " ".join(map(str, words)).encode() + b"\n")

    def taking(log: Any, phase: str, *a: Any, **k: Any) -> None:
        if phase == dense_complete.BAND_PHASE:
            taken.append(True)
            say("taking")
            signal.pause()
        real_progress(log, phase, *a, **k)

    def joining(pool: Any, *a: Any, **k: Any) -> None:
        if taken:
            say("joining")
        real_shutdown(pool, *a, **k)

    def alive() -> list[int]:
        return [p.pid for p in multiprocessing.active_children()]

    def handing_back(checkpoint: Path, work: Path) -> bool:
        say("handed back", *alive())
        return real_hand_back(checkpoint, work)

    def releasing(lock: Any) -> None:
        if lock.fd is not None:
            say("released", *alive())
        real_release(lock)

    class Held(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            say("held")

    def run() -> None:
        _BAND_AT_WORK.update(real=dense_complete._complete_band, report=report_w, go=go_r)
        monkeypatch.setattr(dense_complete, "_complete_band", _band_held)  # here alone
        monkeypatch.setattr(dense_complete, "log_progress", taking)
        monkeypatch.setattr(concurrent.futures.ProcessPoolExecutor, "shutdown", joining)
        monkeypatch.setattr(hybrid_checkpoint, "hand_back", handing_back)
        monkeypatch.setattr(hybrid_checkpoint.RunLock, "release", releasing)
        logging.getLogger("opengwasdb.build.ordered_pool").addHandler(Held())
        app(args, prog_name="opengwasdb")

    child = multiprocessing.get_context("fork").Process(target=run)
    child.start()
    os.close(report_w)
    lines = _Lines(report_r)
    workers: set[int] = set()

    def said(*first: str) -> Callable[[list[str]], bool]:
        return lambda seen: any(line.split(" ")[0] in first for line in seen)

    try:
        lines.until(lambda seen: "taking" in seen
                    and len({line for line in seen if line.isdigit()}) >= 2, within=120)
        workers = {int(line) for line in lines.seen if line.isdigit()}
        os.kill(child.pid, signal.SIGINT)
        lines.until(said("joining"), within=120)
        assert all(_alive(pid) for pid in workers), "fixture: both workers mid-band"
        os.kill(child.pid, signal.SIGINT)
        lines.until(said("held", "handed", "released"), within=120)
        early = [line for line in lines.seen if line.startswith(("handed", "released"))]
        assert not early, f"{early} as workers {sorted(workers)} were mid-band"
        os.write(go_w, b"go")
        lines.until(said("released"), within=120)
        let_go = [line for line in lines.seen if line.startswith(("handed", "released"))]
        assert let_go == ["handed back", "released"], (
            f"let go with workers alive: {let_go}; workers {sorted(workers)}")
        assert not [pid for pid in workers if _alive(pid)]
        child.join(120)
        assert child.exitcode not in (0, None), child.exitcode
    finally:
        stopped(child, workers, (report_r, go_r, go_w))
    assert not Path(args[2]).exists()
