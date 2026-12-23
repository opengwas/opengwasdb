"""The CPRA Hybrid study the `test_cpra_hybrid*` modules build, and the helpers that
complete it straight through, kill it, and resume it (#517).
"""

from __future__ import annotations

import contextlib
import gzip
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner, Result

from opengwasdb.admission import admission_record_for
from opengwasdb.cli.main import app
from tests.cpra_stores import (
    unharmonised_ssf,
    zarr_values,
)
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome, study_dbsnp
from tests.pass2_fixtures import write_vcf

_PANEL = {
    "1:100003:T:C": ("vcf", 5.0, 0.2),
    "1:100004:CA:C": ("vcf", 2.0, 0.3),
    "1:100009:G:A": ("ssf", -4.0, 0.8),
    "1:100013:C:T": ("vcf", 2.0, 0.1),
}

_HEADER = (
    "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
    "\tsource_reader_capability\tsource_assembly\n"
)

_VCF = "opengwasdb.gwas-vcf"

_SSF = "opengwasdb.gwas-ssf"


def _row(trait: str, path: Path, capability: str, assembly: str = "hg38") -> str:
    return f"{trait}\t{path}\t{trait}\t10000\tsd\tdeclared_standardised\t{capability}\t{assembly}\n"



@pytest.fixture
def study(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    return _study(tmp_path)



def _study(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    genome = primary_genome(tmp_path / "grch38.bytes")
    vcf = write_vcf(tmp_path / "panel.vcf", [
        ("1", 100_003, "T", "C", 0.5, 0.1, 0.2),
        ("1", 100_007, "AA", "A", 0.1, 0.05, 0.3),
        # The SSF declares nothing at these same two tuples. The genome is G at both.
        ("1", 100_009, "A", "G", 0.4, 0.1, 0.2),
        ("1", 100_017, "C", "T", 0.3, 0.1, 0.5),
        ("1", 100_013, "CA", "TA", 0.4, 0.2, 0.1),
    ])
    ssf = unharmonised_ssf(tmp_path / "panel.tsv", [
        ("1", 100_009, "A", "G", 0.4, 0.1, 0.2),
        ("1", 100_017, "C", "T", 0.3, 0.1, 0.5),
    ])
    extra = write_vcf(tmp_path / "overflow.vcf", [("1", 100_011, "C", "T", -0.2, 0.1, 0.7)])
    rows = _HEADER + _row("vcf", vcf, _VCF) + _row("ssf", ssf, _SSF)
    extraction_manifest = tmp_path / "extract.tsv"
    extraction_manifest.write_text(rows, encoding="utf-8")
    manifest = tmp_path / "build.tsv"
    manifest.write_text(rows + _row("extra", extra, _VCF), encoding="utf-8")
    reference = tmp_path / "panel.variant-ref.tsv.gz"
    result = CliRunner().invoke(app, [
        "extract-variant-reference", str(extraction_manifest), "--output-path", str(reference),
        "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    # Extraction's gzip header records the time it was written, so the digest a build's
    # manifest records of this input would differ each run; without it, the pinned build
    # (`matches_cpra_pin`) is the same each run.
    reference.write_bytes(gzip.compress(gzip.decompress(reference.read_bytes()), mtime=0))
    return genome, manifest, reference, extraction_manifest



def _build_hybrid(
    tmp_path: Path, study: tuple[Path, Path, Path, Path], axis_flag: str = "--variant-reference",
) -> Path:
    genome, manifest, reference, _ = study
    store = tmp_path / "hybrid.opengwasdb"
    table = dbsnp_writer_table(tmp_path / "dbsnp", genome)
    result = CliRunner().invoke(app, [
        "build-hybrid", str(manifest), str(store), axis_flag, str(reference),
        "--byte-genome", str(genome), "--dbsnp", str(table),
        "--store-id", "s", "--release-id", "r",
        "--admission-record", str(admission_record_for(store)),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    return store


def _two_block_panel(root: Path) -> Path:
    """`test_cpra_completion.write_panel`'s rows over two LD blocks, so a completion can be
    killed between them."""
    from tests.test_cpra_completion import _PANEL, _write_panel_block

    for name, rows in (("100003-100011", _PANEL[:3]), ("100016-100022", _PANEL[3:])):
        _write_panel_block(root, name, rows)
    return root


def _completed_straight_through(
    src: Path, study: tuple[Path, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Result]:
    """The two-block panel, and ``src`` completed against it uninterrupted, at `straight`."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    panel = _two_block_panel(tmp_path / "ld-panel")
    _project_on_the_first_eigenvector(monkeypatch)
    straight = tmp_path / "straight"
    done = CliRunner().invoke(app, _complete_hybrid_args(src, straight, panel, study))
    assert done.exit_code == 0, (done.output, done.exception)
    return panel, straight, done


def _complete_hybrid_args(src: Path, dst: Path, panel: Path, study: tuple[Path, ...]) -> list[str]:
    return [
        "complete-hybrid", str(src), str(dst), "--ld-panel", str(panel),
        "--byte-genome", str(study[0]), "--dbsnp", str(dst.parent / "dbsnp" / "table"),
        "--release-id", "completed",
    ]


def _killed(
    monkeypatch: pytest.MonkeyPatch, args: list[str], module: Any, name: str, *, after: int = 0,
) -> Path:
    """Run ``args`` with ``module.name`` raising once it has run ``after`` times, as a kill
    there would; return the checkpoint the completion left (`checkpoint_dir_for`)."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for

    real, calls = getattr(module, name), []

    def killed(*a: object, **k: object) -> object:
        calls.append(1)
        if len(calls) > after:
            raise RuntimeError(f"killed in {name}")
        return real(*a, **k)

    with monkeypatch.context() as kill:
        kill.setattr(module, name, killed)
        interrupted = CliRunner().invoke(app, args)
    assert isinstance(interrupted.exception, RuntimeError), interrupted.output
    assert f"killed in {name}" in str(interrupted.exception)
    assert not Path(args[2]).exists()
    return checkpoint_dir_for(Path(args[2]))


def _resumed(checkpoint: Path) -> dict[str, Any]:
    """`complete-hybrid-resume` of ``checkpoint``, which it removes once it publishes, and
    lets go of its destination."""
    real = checkpoint.resolve()
    resumed = CliRunner().invoke(app, ["complete-hybrid-resume", str(checkpoint)])
    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    assert not checkpoint.exists() and not real.exists()
    _let_go(real)
    return json.loads(resumed.output.splitlines()[-1])


def _let_go(checkpoint: Path) -> None:
    """No run holds the destination ``checkpoint`` is for, and its lock is gone with it."""
    from opengwasdb.completion.hybrid_checkpoint import RunLock

    assert not checkpoint.with_name(f"{checkpoint.name}.lock").exists()
    lock = RunLock(checkpoint)
    lock.acquire()
    lock.release()


@contextlib.contextmanager
def _conflicting(
    monkeypatch: pytest.MonkeyPatch, module: Any, name: str, attempts: list[list[str]],
) -> Iterator[list[Any]]:
    """The first time ``module.name`` runs, each of ``attempts`` -- another `complete-hybrid`
    with ``--overwrite``, a `complete-hybrid-resume` -- is made for the same destination
    while the run holds it (#594 review); their results, in order."""
    results: list[Any] = []
    real = getattr(module, name)

    def contended(*a: Any, **k: Any) -> Any:
        if not results:
            results.extend(CliRunner().invoke(app, args) for args in attempts)
        return real(*a, **k)

    with monkeypatch.context() as patched:
        patched.setattr(module, name, contended)
        yield results


def _refused_as_held(results: list[Any], attempts: int) -> None:
    """Each conflicting invocation refused as the destination being worked, at once."""
    assert len(results) == attempts, "fixture: the conflicts were made"
    for result in results:
        assert isinstance(result.exception, FileExistsError), (result.output, result.exception)
        assert "Another complete-hybrid or complete-hybrid-resume is working" in str(
            result.exception)


def _same_hybrid_release(straight: Path, resumed: Path) -> None:
    """Every array value, `analyses.tsv`, the quality rows and the manifests but for when
    each was written, the crossover's record among them, of the root and its Dense
    Component (`completion_releases.assert_same_release`)."""
    from tests.completion_releases import assert_same_release

    for component, quality in ((Path("."), False), (Path("dense"), True)):
        assert_same_release(straight / component, resumed / component, quality=quality)
        assert zarr_values(straight / component) == zarr_values(resumed / component)
    assert (straight / "analyses.tsv").read_bytes() == (resumed / "analyses.tsv").read_bytes()
    overwritten = json.loads((resumed / "dense" / "manifest.json").read_text())["provenance"][
        "completion"
    ]["crossover_overwritten"]
    assert overwritten["n_missing"][2] == 1, "fixture: the crossover lands on extra's skip"


def _tiny_dense_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Completed Dense planes in two-row shards, one a band: this study's axis in several
    bands, so a completion can be killed between bands and inside one (#594)."""
    from reader_constants import set_reader_constant

    import opengwasdb.layouts.dense.complete as dense_complete
    import opengwasdb.store_reader.layout as layout_module

    set_reader_constant(monkeypatch, layout_module, "DENSE_SHARD_SHAPE", (2, 4))
    set_reader_constant(monkeypatch, layout_module, "DENSE_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "DEFAULT_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "_BAND_ROWS", 2)


def _interrupted(
    monkeypatch: pytest.MonkeyPatch, args: list[str], dst: Path, module: Any, name: str,
    *, after: int = 0, partial: Callable[..., Any] | None = None,
) -> Any:
    """Run ``args`` (`complete-hybrid` or `complete-hybrid-resume`) with ``module.name``
    raising once it has run ``after`` times, as a kill there would -- after ``partial``'s
    share of its work, where given (a partly written group) -- and return the run's ledger.
    Nothing is published."""
    from opengwasdb.completion import hybrid_checkpoint

    real, calls = getattr(module, name), []

    def killed(*a: Any, **k: Any) -> Any:
        calls.append(1)
        if len(calls) > after:
            if partial is not None:
                partial(real, *a, **k)
            raise RuntimeError(f"killed in {name}")
        return real(*a, **k)

    hybrid_checkpoint.LAST_LEDGER.clear()
    with monkeypatch.context() as kill:
        kill.setattr(module, name, killed)
        interrupted = CliRunner().invoke(app, args)
    assert isinstance(interrupted.exception, RuntimeError), (interrupted.output,
                                                             interrupted.exception)
    assert f"killed in {name}" in str(interrupted.exception)
    assert not dst.exists()
    _let_go(dst.parent / f".{dst.name}.checkpoint")
    return hybrid_checkpoint.LAST_LEDGER[0] if hybrid_checkpoint.LAST_LEDGER else None


def _recorded_band_files(checkpoint: Path) -> dict[str, list[int]]:
    """Every recorded band's files, by path in the staged release, with size and mtime."""
    files: dict[str, list[int]] = {}
    for record in sorted((checkpoint / "finalisation" / "bands").glob("band-*.npz")):
        with np.load(record) as data:
            files.update(json.loads(str(data["__files__"])))
    return files


_RESUME = "complete-hybrid-resume"


def _counting_crossovers_and_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[int], list[int]]:
    """The crossovers each band write wrote, and the Dense Top-Hit builds, while patched:
    the Dense pass's, and one by the Hybrid under the name it imported the builder as
    before #593 (`build_dense_top_hit_indexes`), so a second build is counted wherever it
    is made. A crossover writer of another name writes none, as far as this counts."""
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    written: list[int] = []
    real = getattr(dense_complete, "_write_crossovers", None)

    def counted(*args: Any, **kwargs: Any) -> Any:
        assert real is not None
        tables, record = real(*args, **kwargs)
        written.append(0 if record is None else record.n_cells)
        return tables, record

    if real is not None:
        monkeypatch.setattr(dense_complete, "_write_crossovers", counted)
    builds: list[int] = []
    for module, name in ((dense_complete, "build_top_hit_indexes"),
                         (hybrid_complete, "build_dense_top_hit_indexes")):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, _counted(getattr(module, name), builds))
    return written, builds


def _counted(real: Any, calls: list[int]) -> Any:
    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    return counted
