"""An interrupted Hybrid completion resumes to the release an uninterrupted one writes, and
keeps what it left uncompleted by name (#517).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.variants.dbsnp import PROVENANCE, DbsnpError
from tests.cpra_hybrid_cases import (
    _build_hybrid,
    _complete_hybrid_args,
    _completed_straight_through,
    _counting_crossovers_and_builds,
    _killed,
    _resumed,
    _same_hybrid_release,
    _two_block_panel,
)
from tests.cpra_hybrid_cases import study as study
from tests.cpra_stores import (
    analyses_column,
    without_observed_floors,
)

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


#: The validation rules on a completion's floors and its skips (#565, #568).
_FLOOR_RULES = frozenset({
    "analyses.observed_maf_floor", "completion.below_floor", "completion.below_floor_total",
    "completion.quality_table",
})


def test_an_interrupted_hybrid_completion_resumes_to_the_uninterrupted_release(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Hybrid completion killed after its first LD block's checkpoint resumes with
    `complete-hybrid-resume` to the release an uninterrupted run writes (#569), crossover and
    Overflow carry-through included, and its floors and skips validate. `extra` observes
    nothing in the Dense Component, so its Observed MAF Floor is its Overflow's, 0.3 (#565):
    the floors the checkpoint binds are the whole Analysis's, recorded by the build (#568). A
    fresh start is refused while the checkpoint is there, naming the command that resumes it,
    and so is `complete-dense-resume`; a second invocation never discards the first's
    checkpoint. Before it resumes, the resume refuses by name, the checkpoint untouched, what
    only a Hybrid's checkpoint records (its root, its dbSNP files);
    the mismatches a Dense resume refuses are its tests'."""
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.validation.validate import validate_store
    from tests.test_cpra_completion import counting

    src = _build_hybrid(tmp_path, study)
    assert float(analyses_column(src, "observed_maf_floor")["extra"]) == pytest.approx(
        0.3, abs=1e-3
    ), "fixture: extra's floor is its Overflow's"
    panel, straight, done = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    _a_second_invocation_keeps_the_first_s_checkpoint(args, monkeypatch)
    checkpoint = _killed(monkeypatch, args, dense_complete, "_run_block", after=1)
    assert len(list((checkpoint / "blocks").iterdir())) == 1, "fixture: one block of two"
    again = CliRunner().invoke(app, args)
    assert isinstance(again.exception, FileExistsError), again.output
    assert f"Use complete-hybrid-resume {checkpoint} to continue it" in str(again.exception)
    _a_dense_resume_refuses_a_hybrid_checkpoint(checkpoint, src, monkeypatch)
    _a_hybrid_resume_refuses_what_it_must_not_mix(checkpoint, src, panel)
    blocks = counting(monkeypatch, dense_complete, "_run_block")
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    summary = _resumed(checkpoint)
    assert blocks == [1], "the resume runs the block the kill left, and only it"
    _same_hybrid_release(straight, dst)
    _each_crossover_written_once(dst, written, builds)
    assert summary["n_below_floor"] == json.loads(done.output.splitlines()[-1])["n_below_floor"]
    assert summary["n_below_floor"] > 0, "fixture: the floors skip targets"
    # Its arrays, tables and manifests are the uninterrupted run's, which other tests validate
    # whole (test_hybrid_cli_completes_the_shared_cpra_axis): here, the floors and skips.
    verdict = validate_store(
        dst, byte_genome=study[0], dbsnp=tmp_path / "dbsnp" / "table", rules=_FLOOR_RULES,
    )
    assert verdict.ok, verdict.findings
    assert not set(verdict.skipped) & _FLOOR_RULES, verdict.skipped


def test_a_hybrid_completion_of_a_source_built_before_568_resumes_too(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source recording no floor (built before #568): its completion derives each
    Analysis's floor over both components, the Overflow's in its one decode (#593), and
    binds them, with each one's largest N, in its checkpoint; a resume reads both there and
    derives neither again (#599): no pass over the grid, and an Overflow decode that
    summarises nothing, so an Overflow edited to give `extra` another floor changes nothing
    it reads. Killed after a block, or after its whole Dense pass, in the Hybrid's own phases
    (the checkpoint outlives the pass), it resumes to the uninterrupted run's release."""
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.test_cpra_completion import counting, derivations, floor_passes

    src = _build_hybrid(tmp_path, study)
    without_observed_floors(src)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    checkpoint = _killed(monkeypatch, args, dense_complete, "_run_block", after=1)
    real = hybrid_complete._read_source_overflow

    grid = floor_passes(monkeypatch, dense_complete)
    decodes: list[Any] = []

    def kept(*a: Any, **k: Any) -> Any:
        decodes.append(real(*a, **k))
        return decodes[-1]

    monkeypatch.setattr(hybrid_complete, "_read_source_overflow", kept)
    derived = derivations(monkeypatch)
    _resumed(checkpoint)
    assert derived == [], "the resume derived a floor or a largest N again"
    assert grid == [], "the resume read the Dense Component's floors from its checkpoint"
    assert [(d.record.floors, d.record.largest) for d in decodes] == [(None, None)], (
        "one decode of the Overflow, for its columns alone")
    _same_hybrid_release(straight, dst)

    shutil.rmtree(dst)
    checkpoint = _killed(monkeypatch, args, hybrid_complete, "_write_shared_tables_and_overflow")
    assert len(list((checkpoint / "blocks").iterdir())) == 2, "fixture: both blocks"
    blocks = counting(monkeypatch, dense_complete, "_run_block")
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    _resumed(checkpoint)
    assert blocks == [], "the resume runs no block: the pass checkpointed each"
    _same_hybrid_release(straight, dst)
    # The kill came after the Dense pass had written the crossovers, into the staged release
    # the checkpoint keeps (#594): the resume writes none again and builds no Dense index.
    assert (sum(written), builds) == (0, [])

    # Killed with the Hybrid finished, its publication all that is left: the resume decodes
    # nothing and derives nothing; it checks the inputs its checkpoint binds (#594, #599).
    shutil.rmtree(dst)
    checkpoint = _killed(monkeypatch, args, hybrid_checkpoint.Finalisation, "publishing")
    assert grid[-1:] == [True], "fixture: the start derived the floors in its one pass"
    decodes.clear()
    grid.clear()
    derived.clear()
    _resumed(checkpoint)
    assert hybrid_checkpoint.LAST_LEDGER[0].reused[-1] == "hybrid"
    assert (decodes, grid, derived) == ([], [], [])
    _same_hybrid_release(straight, dst)


def test_a_resumed_hybrid_completion_keeps_what_it_left_uncompleted_by_name(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--not-imputed` (#579) survives an interruption: the checkpoint records the names and
    reasons, and `complete-hybrid-resume`, which takes no option but the checkpoint, writes
    the release the uninterrupted run with the same names writes, `extra` left Observed-Only
    and its record in both manifests."""
    from opengwasdb.layouts.dense import complete as dense_complete

    src = _build_hybrid(tmp_path, study)
    notes = tmp_path / "not-imputed.json"
    reason = "n column holds study counts (owner, 14 Dec)"
    notes.write_text(json.dumps({"extra": reason}), encoding="utf-8")
    panel = _two_block_panel(tmp_path / "ld-panel")
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    straight = tmp_path / "straight"
    done = CliRunner().invoke(
        app, [*_complete_hybrid_args(src, straight, panel, study), "--not-imputed", str(notes)]
    )
    assert done.exit_code == 0, (done.output, done.exception)
    dst = tmp_path / "completed"
    args = [*_complete_hybrid_args(src, dst, panel, study), "--not-imputed", str(notes)]
    checkpoint = _killed(monkeypatch, args, dense_complete, "_run_block", after=1)
    _resumed(checkpoint)
    assert analyses_column(dst, "completed_against")["extra"] == ""
    assert analyses_column(dst, "completed_against")["vcf"] != "", "fixture: the others are"
    record = [{"analysis_id": "extra", "reason": reason}]
    for component in (dst, dst / "dense"):
        completion = json.loads((component / "manifest.json").read_text())["provenance"][
            "completion"]
        assert completion["not_imputed"] == record
    _same_hybrid_release(straight, dst)
    # Killed in the Hybrid's own unit, after it recorded the names and rewrote the Dense
    # records for the crossovers (#594): the resume puts both back and writes them once.
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    shutil.rmtree(dst)
    checkpoint = _killed(monkeypatch, args, hybrid_complete, "_write_shared_tables_and_overflow")
    _resumed(checkpoint)
    for component in (dst, dst / "dense"):
        completion = json.loads((component / "manifest.json").read_text())["provenance"][
            "completion"]
        assert completion["not_imputed"] == record
    _same_hybrid_release(straight, dst)


def _each_crossover_written_once(release: Path, written: list[int], builds: list[int]) -> None:
    """A resumed completion writes each crossover once, the ones the published release's
    records say it overwrote, and builds the Dense Top-Hit Index once (#593)."""
    overwritten = json.loads((release / "dense" / "manifest.json").read_text())["provenance"][
        "completion"]["crossover_overwritten"]
    crossovers = sum(overwritten["n_imputed"]) + sum(overwritten["n_missing"])
    assert crossovers > 0, "fixture: the completion has crossovers"
    assert (sum(written), builds) == (crossovers, [1])


def _a_second_invocation_keeps_the_first_s_checkpoint(
    args: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two invocations for one destination (ADR 0043): this one passes its check for a
    checkpoint, then another claims the checkpoint before this one's Dense pass does. Without
    `--overwrite` this one is refused, and the other's checkpoint is kept as it was: only the
    caller's `--overwrite` discards a checkpoint (#569 fix round 1)."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    checkpoint = checkpoint_dir_for(Path(args[2]))
    real = hybrid_complete._read_source_overflow

    def claimed_meanwhile(*a: Any, **k: Any) -> Any:
        checkpoint.mkdir()
        (checkpoint / "build_params.json").write_text('{"another": "run"}')
        return real(*a, **k)

    with monkeypatch.context() as patched:
        patched.setattr(hybrid_complete, "_read_source_overflow", claimed_meanwhile)
        refused = CliRunner().invoke(app, args)
    assert isinstance(refused.exception, FileExistsError), refused.output
    assert str(checkpoint) in str(refused.exception)
    assert (checkpoint / "build_params.json").read_text() == '{"another": "run"}'
    assert not Path(args[2]).exists()
    shutil.rmtree(checkpoint)


def _a_dense_resume_refuses_a_hybrid_checkpoint(
    checkpoint: Path, src: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`complete-dense-resume` would complete the Dense pass alone and publish no Hybrid, with
    neither the crossover nor the Overflow (#569): it refuses, naming the command that
    resumes it. So it does a Hybrid's Dense pass checkpoint from before #569, left in the
    staged release, which records no Hybrid: rerun `complete-hybrid`. Each refusal reads no
    more than the source's manifest: a release that cannot be opened is refused alike."""
    from opengwasdb.completion.checkpoint import HYBRID_COMPLETION_KEY
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_cpra_completion import _checkpoint_bytes

    def unopenable(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("its arrays cannot be opened")

    before = _checkpoint_bytes(checkpoint)
    older = checkpoint.parent / ".completed.tmp.1.older" / ".dense.checkpoint"
    shutil.copytree(checkpoint, older)
    params = json.loads((older / "build_params.json").read_text())
    params.pop(HYBRID_COMPLETION_KEY)
    (older / "build_params.json").write_text(json.dumps(params))
    with monkeypatch.context() as patched:
        patched.setattr(dense_complete, "open_store", unopenable)
        refused = CliRunner().invoke(app, ["complete-dense-resume", str(checkpoint)])
        assert f"complete-hybrid-resume {checkpoint}" in str(refused.exception), refused
        legacy = CliRunner().invoke(app, ["complete-dense-resume", str(older)])
        assert f"rerun complete-hybrid on {src}" in str(legacy.exception), legacy
    assert _checkpoint_bytes(checkpoint) == before
    shutil.rmtree(older.parent)


def _a_hybrid_resume_refuses_what_it_must_not_mix(
    checkpoint: Path, src: Path, panel: Path,
) -> None:
    """What only a Hybrid's checkpoint binds, changed, is refused by name before any write,
    the checkpoint untouched: the root's manifest and the dbSNP files. Each is restored
    after."""
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion
    from tests.test_cpra_completion import _checkpoint_bytes

    before = _checkpoint_bytes(checkpoint)
    edits: list[tuple[Path, bytes, type[Exception], str]] = [
        (src / "manifest.json", b"\n", ValueError, "records source_identity="),
        (src.parent / "dbsnp" / "table" / PROVENANCE, b"\n", DbsnpError, "dbSNP files changed"),
    ]
    for path, appended, error, message in edits:
        original = path.read_bytes()
        path.write_bytes(original + appended)
        try:
            with pytest.raises(error, match=message):
                resume_hybrid_completion(checkpoint)
        finally:
            path.write_bytes(original)
        assert _checkpoint_bytes(checkpoint) == before, path
