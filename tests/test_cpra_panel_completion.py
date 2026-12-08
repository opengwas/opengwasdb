"""#535 / ADR 0114: completing a 0.4.0 Store against a CPRA-native panel: the record, `validate`,
a Hybrid's record, and the one genome check, made before any block is read. And #558 / ADR 0116:
the score each fill carries, from the block's sample count the manifest records, with or without
a Gram cache, kept through a resume.

The study and the on-read panel are `test_cpra_completion`'s, less the one row no CPRA names
(`1:100022:A:G`). The CPRA-native panel holds the same five rows as `generate_panel` writes them
from a source holding them already keyed and signed for ALT, each worked from
`test_cpra_completion`'s docstring, never by the on-read loader:

| on-read row (`EA`)        | CPRA            | ALT is EA | ALT frequency |
|---------------------------|-----------------|-----------|---------------|
| 1:100003:C:T (C)          | 1:100003:T:C    | yes       | 0.8           |
| 1:100005:A:AA (A, REF AA) | 1:100004:CA:C   | yes       | 0.2           |
| 1:100011:C:T (C)          | 1:100011:C:T    | no        | 0.2           |
| 1:100016:A:G (A)          | 1:100016:A:G    | no        | 0.8           |
| 1:100021:A:G (G)          | 1:100021:A:G    | yes       | 0.2           |

Its LD is `R_ALT`, from dosages X with `XᵀX / n = R_ALT`. The native panel is completed through a
link to its root, as a caller may name it. Whether the two paths impute the same z is
`test_cpra_panel_equivalence`'s, with the production imputer on a larger block.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from ogquery.genome import ByteGenome
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.completion import ld_panel
from opengwasdb.completion.ld_panel import PanelGenomeMismatch
from opengwasdb.completion.manifest import PANEL_FIELDS_SINCE_327
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.completion.r2_score import GramCacheRefused
from opengwasdb.ld.build.cpra_panel import BlockSpan, DosageSource, SourceRows, generate_panel
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.ploidy import Zone
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp
from tests.gram_caches import write_gram_cache
from tests.test_cpra_completion import (
    _BLOCK,
    _PANEL,
    _complete,
    _manifest,
    _project_on_the_first_eigenvector,
    _write_panel_block,
    genome,
    source,
)
from tests.test_cpra_hybrid import _build_hybrid, study
from tests.test_cpra_ragged_completion import _Inputs, make_inputs
from tests.test_validation_cpra import messages

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")
#: The study and its genome, `test_cpra_completion`'s module fixtures, registered here by import.
#: So is the Hybrid one (`study`).
STUDY_FIXTURES = (genome, source, study)
#: The rule every refusal below is held to: `validate` runs it alone where a finding is expected.
RULE = "completion.ld_panel_genome"

ON_READ = [row for row in _PANEL if row[0] != "1:100022:A:G"]
#: (CPRA, position, REF, ALT, ALT frequency), as tabled above.
NATIVE = [
    ("1:100003:T:C", 100_003, "T", "C", 0.8),
    ("1:100004:CA:C", 100_004, "CA", "C", 0.2),
    ("1:100011:C:T", 100_011, "C", "T", 0.2),
    ("1:100016:A:G", 100_016, "A", "G", 0.8),
    ("1:100021:A:G", 100_021, "A", "G", 0.2),
]
R_ALT = np.array([
    [1.0, 0.6, 0.4, -0.3, 0.2],
    [0.6, 1.0, 0.5, -0.25, 0.1],
    [0.4, 0.5, 1.0, -0.35, -0.15],
    [-0.3, -0.25, -0.35, 1.0, -0.45],
    [0.2, 0.1, -0.15, -0.45, 1.0],
])
SAMPLES = 1000
RECORD: fmt.SourceRecord = {
    "kind": "test_rows", "id": "five rows", "digest": "0" * 64, "location": "here",
}


class _Rows(DosageSource):
    """An `LdSource` of the five rows on a genome of `sequence_digest`, at `positions`."""

    ancestry = "EUR"

    def __init__(self, sequence_digest: str, shift: int = 0) -> None:
        self.sequence_digest = sequence_digest
        self.shift = shift

    @property
    def record(self) -> fmt.SourceRecord:
        return RECORD

    def block_rows(self, span: BlockSpan, zone: Zone) -> SourceRows:
        assert zone is Zone.DIPLOID
        frequency = np.array([row[4] for row in NATIVE])
        return SourceRows(
            rows=np.arange(len(NATIVE), dtype=np.int64),
            cpra=np.array([f"1:{row[1] + self.shift}:{row[2]}:{row[3]}" for row in NATIVE]),
            position=np.array([row[1] + self.shift for row in NATIVE], dtype=np.int64),
            ref=np.array([row[2] for row in NATIVE]),
            alt=np.array([row[3] for row in NATIVE]),
            alt_frequency=frequency,
            mac=np.minimum(frequency, 1 - frequency) * 2 * SAMPLES,
            source_floor=fmt.MAC_MIN,
            n=SAMPLES,
        )

    def adjusted(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """X, n x 5, with `XᵀX / n = R_ALT`: the Cholesky factor, scaled, beside zero rows."""
        x = np.zeros((SAMPLES, len(NATIVE)))
        x[: len(NATIVE)] = np.sqrt(SAMPLES) * np.linalg.cholesky(R_ALT).T
        return x[:, rows]


def _digest(path: Path) -> str:
    with ByteGenome.open(path) as opened:
        return opened.digest()


def native_panel(root: Path, sequence_digest: str, shift: int = 0) -> Path:
    span = BlockSpan("1", 100_003 + shift, 100_022 + shift)
    generate_panel(_Rows(sequence_digest, shift), [span], root, ancestry="EUR")
    return root


@pytest.fixture(scope="module")
def completed(
    source: Path, genome: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, Path]:
    """The study completed on read and against the native panel, named through a link."""
    tmp = tmp_path_factory.mktemp("completed")
    _write_panel_block(tmp / "on-read", _BLOCK, ON_READ)
    native_panel(tmp / "native-target", _digest(genome))
    (tmp / "native").symlink_to(tmp / "native-target", target_is_directory=True)
    out = []
    for name in ("on-read", "native"):
        _complete(source, tmp / f"{name}.opengwasdb", tmp / name, genome)
        out.append(tmp / f"{name}.opengwasdb")
    return out[0], out[1]


@pytest.fixture(scope="module")
def ragged_study(tmp_path_factory: pytest.TempPathFactory) -> _Inputs:
    """The Ragged study, its genome and dbSNP table, built once: each test that completes it
    gives it a panel and a destination of its own (`inputs`)."""
    return make_inputs(tmp_path_factory.mktemp("ragged"))


@pytest.fixture
def inputs(ragged_study: _Inputs, tmp_path: Path) -> _Inputs:
    return replace(ragged_study, panel=tmp_path / "panel", destination=tmp_path / "completed")


def test_the_fixture_r_is_a_correlation_matrix_with_both_signs() -> None:
    assert np.linalg.eigvalsh(R_ALT).min() > 0 and (R_ALT < 0).any()
    x = _Rows("0" * 64).adjusted(np.arange(5, dtype=np.int64))
    np.testing.assert_allclose(x.T @ x / SAMPLES, R_ALT, atol=1e-12)


def test_the_completion_records_the_panel_s_genome_and_lineage_through_a_link(
    completed: tuple[Path, Path], genome: Path
) -> None:
    on_read, native = (_manifest(store)["provenance"]["completion"] for store in completed)
    assert Path(native["ld_panel_path"]).is_symlink()
    assert native["ld_panel_sequence_digest"] == _digest(genome)
    assert native["ld_panel_format"] == f"{fmt.FORMAT} {fmt.VERSION}"
    assert native["ld_panel_sources"] == [{**RECORD, "n_blocks": 1}]
    assert native["panel_indels"]["unplaced"]["no_reference"] == 0
    assert native["panel_indels"]["reference_from"] == "cpra"
    assert not set(fmt.LINEAGE_FIELDS) & set(on_read)


def _edited(store: Path, tmp_path: Path, edit: Any) -> Path:
    copy = tmp_path / store.name
    shutil.copytree(store, copy)
    path = copy / "manifest.json"
    manifest: dict[str, Any] = json.loads(path.read_text())
    edit(manifest["provenance"]["completion"])
    path.write_text(json.dumps(manifest, indent=2))
    return copy


def test_validate_passes_a_store_completed_against_its_own_genome(
    completed: tuple[Path, Path], genome: Path
) -> None:
    result = validate_store(completed[1], byte_genome=genome, dbsnp=study_dbsnp(genome))
    assert not messages(result, "completion.ld_panel_genome")
    assert "completion.ld_panel_genome" not in result.skipped


def test_validate_fails_a_store_whose_panel_was_on_another_genome(
    completed: tuple[Path, Path], tmp_path: Path
) -> None:
    other = "f" * 64
    store = _edited(completed[1], tmp_path, lambda c: c.update(ld_panel_sequence_digest=other))
    [finding] = messages(validate_store(store, rules=[RULE]), RULE)
    own = _manifest(store)["cpra_normal_form"]["sequence"]["digest"]
    assert other in finding and own in finding


@pytest.mark.parametrize("field", fmt.LINEAGE_FIELDS)
def test_validate_fails_a_native_completion_that_records_no_lineage(
    completed: tuple[Path, Path], tmp_path: Path, field: str
) -> None:
    store = _edited(completed[1], tmp_path, lambda c: c.pop(field))
    [finding] = messages(validate_store(store, rules=[RULE]), RULE)
    assert field in finding


def test_validate_fails_a_native_completion_that_records_no_panel_identity(
    completed: tuple[Path, Path], tmp_path: Path
) -> None:
    """The four fields #327 added, all gone: `completion.ld_panel` holds nothing of a record
    that names none of them, so the native panel's own rule must."""

    def strip(completion: dict[str, Any]) -> None:
        for field in PANEL_FIELDS_SINCE_327:
            completion.pop(field)

    store = _edited(completed[1], tmp_path, strip)
    [finding] = messages(validate_store(store, rules=[RULE]), RULE)
    assert all(field in finding for field in PANEL_FIELDS_SINCE_327)


@pytest.mark.parametrize(
    ("field", "value", "named"),
    [
        ("digest", None, "digest"), ("digest", "", "digest"), ("digest", "abc", "digest"),
        # JSON `true` is a Python int, and no count of blocks.
        ("n_blocks", True, "block count"),
    ],
)
def test_validate_fails_a_native_completion_whose_source_records_no_digest(
    completed: tuple[Path, Path], tmp_path: Path, field: str, value: object, named: str
) -> None:
    def edit(completion: dict[str, Any]) -> None:
        source = completion["ld_panel_sources"][0]
        if value is None:
            del source[field]
        else:
            source[field] = value

    store = _edited(completed[1], tmp_path, edit)
    found = messages(validate_store(store, rules=[RULE]), RULE)
    assert len(found) == 1 and named in found[0] and "ld_panel_sources" in found[0], found


def test_a_dense_completion_refuses_a_panel_on_another_genome_naming_both(
    source: Path, genome: Path, tmp_path: Path
) -> None:
    other = _digest(primary_genome(tmp_path / "other.bytes", changed=True))
    panel = native_panel(tmp_path / "panel", other)
    with pytest.raises(PanelGenomeMismatch) as refused:
        _complete(source, tmp_path / "completed.opengwasdb", panel, genome)
    assert other in str(refused.value) and _digest(genome) in str(refused.value)
    assert not (tmp_path / "completed.opengwasdb").exists()


def test_a_ragged_completion_that_reads_no_block_still_refuses_the_panel(
    inputs: _Inputs, tmp_path: Path
) -> None:
    """The native block lies at chr1:150,003-150,022, where the Analysis has no region, so no
    block is read: the panel's genome is refused all the same, naming both."""
    made = inputs
    other = _digest(primary_genome(tmp_path / "other.bytes", changed=True))
    native_panel(made.panel, other, shift=50_000)
    result = CliRunner().invoke(app, made.complete_args())
    assert isinstance(result.exception, PanelGenomeMismatch), (result.output, result.exception)
    assert other in str(result.exception) and _digest(made.genome) in str(result.exception)


def test_a_ragged_completion_that_reads_no_block_refuses_a_native_table_with_no_manifest(
    inputs: _Inputs,
) -> None:
    """A native block on chromosome 2, which no Analysis reaches, its `cpra_panel.json` gone:
    read as a panel keyed on read, no table of an unreached chromosome is read, so the run would
    finish having read no block. It is refused before any block is read, naming the table and
    the missing file."""
    made = inputs
    native_panel(made.panel, _digest(made.genome), shift=50_000)
    (made.panel / "EUR" / fmt.PROVENANCE_FILE).unlink()
    (made.panel / "EUR" / "1").rename(made.panel / "EUR" / "2")
    result = CliRunner().invoke(app, made.complete_args())
    assert isinstance(result.exception, fmt.CpraPanelError), (result.output, result.exception)
    assert "2/150003-150022.tsv" in str(result.exception)
    assert fmt.PROVENANCE_FILE in str(result.exception)


def test_a_dense_completion_refuses_another_genome_before_it_hashes_any_file(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The genome check is the gate's first: no byte of a block is read, hashing included,
    from a panel made on another genome."""
    hashed: list[Path] = []
    real = ld_panel._sha256

    def counted(path: Path) -> str:
        hashed.append(path)
        return real(path)

    other = _digest(primary_genome(tmp_path / "other.bytes", changed=True))
    panel = native_panel(tmp_path / "panel", other)
    monkeypatch.setattr(ld_panel, "_sha256", counted)
    with pytest.raises(PanelGenomeMismatch):
        _complete(source, tmp_path / "completed.opengwasdb", panel, genome)
    assert hashed == []


def test_the_lineage_is_the_panel_s_the_gate_verified_when_its_link_is_retargeted(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller names the native panel through a link, which is pointed at a panel keyed on
    read once the completion has opened it. The completion reads the panel it opened, and
    records that panel's lineage: never one read again through the link."""
    from opengwasdb.layouts.dense import complete as dense

    native_panel(tmp_path / "native", _digest(genome))
    _write_panel_block(tmp_path / "on-read", _BLOCK, ON_READ)
    link = tmp_path / "panel"
    link.symlink_to(tmp_path / "native", target_is_directory=True)
    run = dense._run_completion

    def retargeted(*args: Any, **kwargs: Any) -> Any:
        link.unlink()
        link.symlink_to(tmp_path / "on-read", target_is_directory=True)
        return run(*args, **kwargs)

    monkeypatch.setattr(dense, "_run_completion", retargeted)
    _complete(source, tmp_path / "completed.opengwasdb", link, genome)
    assert link.resolve() == (tmp_path / "on-read").resolve()
    record = _manifest(tmp_path / "completed.opengwasdb")["provenance"]["completion"]
    assert record.get("ld_panel_sources") == [{**RECORD, "n_blocks": 1}]
    assert record.get("ld_panel_sequence_digest") == _digest(genome)


def test_a_hybrid_records_its_dense_component_s_panel_lineage(
    study: tuple[Path, Path, Path, Path], tmp_path: Path
) -> None:
    src = _build_hybrid(tmp_path, study)
    panel = native_panel(tmp_path / "panel", _digest(study[0]))
    dest = tmp_path / "completed"
    result = CliRunner().invoke(app, [
        "complete-hybrid", str(src), str(dest), "--ld-panel", str(panel),
        "--byte-genome", str(study[0]), "--dbsnp", str(tmp_path / "dbsnp" / "table"),
        "--release-id", "completed",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    root, dense = (
        json.loads((path / "manifest.json").read_text())["provenance"]["completion"]
        for path in (dest, dest / "dense")
    )
    assert dense["ld_panel_sequence_digest"] == _digest(study[0])
    for field in fmt.LINEAGE_FIELDS:
        assert root[field] == dense[field], field


def test_a_hybrid_increment_s_panel_check_passes_the_gate_first(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Increment's preflight is given SOURCE's genome and a native panel made on another: it
    refuses the panel's genome, naming both digests, before any file of it is hashed, never as a
    pin that differs."""
    from types import SimpleNamespace

    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid.complete import _check_increment_inputs
    from opengwasdb.layouts.hybrid.increment import INCREMENT_OF
    from opengwasdb.model.digests import compute_file_sha256

    other = _digest(primary_genome(tmp_path / "other.bytes", changed=True))
    panel = native_panel(tmp_path / "panel", other)
    record = {"path": "source"}
    pins = SimpleNamespace(values={
        "cpra_normal_form": {"form": "source's"},
        "byte_genome_sha256": compute_file_sha256(genome),
        "dbsnp_inputs": None, "ld_ancestry": "EUR", "ld_panel_digest": "0" * 64,
    })
    target = SimpleNamespace(as_record=lambda: record, pins=pins, path=tmp_path / "source")
    manifest = SimpleNamespace(
        provenance={INCREMENT_OF: record}, cpra_normal_form_entry={"form": "source's"}
    )
    hashed: list[Path] = []
    real = ld_panel._sha256
    monkeypatch.setattr(ld_panel, "_sha256", lambda path: hashed.append(path) or real(path))
    with ByteGenome.open(genome) as handle, pytest.raises(Exception) as refused:
        _check_increment_inputs(
            manifest, ld_panel.PanelSource(str(panel), "EUR"), CompletionOptions(),
            SimpleNamespace(path=genome, handle=handle), None, target,
        )
    assert isinstance(refused.value, PanelGenomeMismatch), refused.value
    assert other in str(refused.value) and _digest(genome) in str(refused.value)
    assert hashed == []


def test_the_digest_command_opens_a_native_panel_through_the_gate(
    genome: Path, tmp_path: Path
) -> None:
    panel = native_panel(tmp_path / "panel", _digest(genome))
    refused = CliRunner().invoke(app, ["ld-panel-digest", str(panel)])
    assert refused.exit_code == 1 and "--byte-genome" in refused.output, refused.output
    printed = CliRunner().invoke(app, ["ld-panel-digest", str(panel), "--byte-genome", str(genome)])
    assert printed.exit_code == 0, (printed.output, printed.exception)
    with ByteGenome.open(genome) as handle:
        opened = ld_panel.open_cpra_panel(panel, "EUR", handle)
    assert printed.stdout.strip() == opened.digest


def test_a_dense_resume_whose_checkpoint_lost_the_lineage_is_refused(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopped once its fills are written, its checkpoint's `ld_panel_lineage` then removed:
    the resume refuses, where it would publish a native completion that records no lineage."""
    from opengwasdb.completion.checkpoint import LINEAGE_KEY, checkpoint_dir_for
    from opengwasdb.layouts.dense import complete
    from opengwasdb.layouts.dense.complete import resume_dense_completion

    panel = native_panel(tmp_path / "panel", _digest(genome))
    dst = tmp_path / "completed.opengwasdb"

    def stop(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("stopped after writing fills")

    with monkeypatch.context() as patch:
        patch.setattr(complete, "_stream_completed_arrays", stop)
        with pytest.raises(RuntimeError, match="stopped after writing fills"):
            _complete(source, dst, panel, genome)
    params_path = checkpoint_dir_for(dst) / "build_params.json"
    params = json.loads(params_path.read_text())
    assert params[LINEAGE_KEY]["ld_panel_sources"] == [{**RECORD, "n_blocks": 1}]
    del params[LINEAGE_KEY]
    params_path.write_text(json.dumps(params))
    with pytest.raises(ValueError, match=LINEAGE_KEY):
        resume_dense_completion(checkpoint_dir_for(dst))
    assert not dst.exists()


def test_a_ragged_completion_that_reads_no_block_records_the_native_panel(
    inputs: _Inputs, tmp_path: Path
) -> None:
    """The native block lies where no Analysis has a region, so no block is read: the record
    still names the panel's lineage and `reference_from` `cpra`, and `validate` fails it once
    the lineage is removed."""
    made = inputs
    native_panel(made.panel, _digest(made.genome), shift=50_000)
    result = CliRunner().invoke(app, made.complete_args())
    assert result.exit_code == 0, (result.output, result.exception)
    assert "LD blocks touched: 0" in result.output
    record = _manifest(made.destination)["provenance"]["completion"]
    assert record["panel_indels"]["reference_from"] == "cpra"
    assert record.get("ld_panel_sources") == [{**RECORD, "n_blocks": 1}]

    def strip(completion: dict[str, Any]) -> None:
        for field in fmt.LINEAGE_FIELDS:
            completion.pop(field)

    store = _edited(made.destination, tmp_path / "edited", strip)
    assert messages(validate_store(store, rules=[RULE]), RULE)


# ── #558: every fill scored on the native panel ──────────────────────────────────────────────

_NATIVE_BLOCK = "1/100003-100022"
#: Analysis a's fills against the native panel (n = `SAMPLES`), under the projection fit
#: `_project_on_the_first_eigenvector`: ``(row, analysis index, r2 code)``. The score's
#: arithmetic is worked by hand in `test_reference_n_fit`; here it is carried through a Store.
_SCORED = [(4, 0, 35), (5, 0, 23)]


def _recorded_fills(monkeypatch: pytest.MonkeyPatch) -> list[npt.NDArray[np.void]]:
    """Each Dense completion's fill records ``(row, analysis, z, se, r2_code)``, from its
    fill shards once the block checkpoints are merged into them: one array a run."""
    from opengwasdb.completion.fill_shards import FILL_RECORD_DTYPE
    from opengwasdb.layouts.dense import complete

    runs: list[npt.NDArray[np.void]] = []
    merge = complete.shard_checkpoint_fills

    def recorded(*args: Any, **kwargs: Any) -> Any:
        merged = merge(*args, **kwargs)
        shards = [np.fromfile(s, dtype=FILL_RECORD_DTYPE) for s in sorted(merged[0].iterdir())]
        runs.append(np.concatenate(shards) if shards else np.empty(0, FILL_RECORD_DTYPE))
        return merged

    monkeypatch.setattr(complete, "shard_checkpoint_fills", recorded)
    return runs


def _scored(fills: npt.NDArray[np.void]) -> list[tuple[int, int, int]]:
    return [(int(row), int(ai), int(code)) for row, ai, _, _, code in fills.tolist()]


def test_a_native_completion_resumed_elsewhere_keeps_its_relative_cache_and_its_scores(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completed once without a cache; then with one named by a relative path, stopped once
    its block is checkpointed and resumed from another directory. The resume opens the cache
    the run named, refusing it by name while it differs from the cache the run read, a block
    under a symlinked chromosome directory, which `GramCache.bind` reads through, included
    (#569 fix round 2), and both runs' fills are the same, bit for bit."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for
    from opengwasdb.layouts.dense import complete as dense

    _project_on_the_first_eigenvector(monkeypatch)
    fills = _recorded_fills(monkeypatch)
    panel = native_panel(tmp_path / "panel", _digest(genome))
    _complete(source, tmp_path / "direct.opengwasdb", panel, genome)
    archive = panel / "EUR" / f"{_NATIVE_BLOCK}.ldeig.npz"
    write_gram_cache(tmp_path / "cache", _NATIVE_BLOCK, archive, SAMPLES)
    chromosome = tmp_path / "cache" / _NATIVE_BLOCK.split("/")[0]
    elsewhere = chromosome.rename(tmp_path / "chromosome-elsewhere")
    chromosome.symlink_to(elsewhere, target_is_directory=True)

    monkeypatch.chdir(tmp_path)
    dst = tmp_path / "cached.opengwasdb"
    original = dense.write_block_checkpoint

    def stop(*args: Any, **kwargs: Any) -> None:
        original(*args, **kwargs)
        raise RuntimeError("stopped after the block checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(dense, "write_block_checkpoint", stop)
        with pytest.raises(RuntimeError, match="stopped after the block checkpoint"):
            _complete(source, dst, panel, genome, options=CompletionOptions(
                r2_gram_cache=Path("cache")
            ))
    monkeypatch.chdir(panel)
    # A cache changed since the checkpoint, one matrix entry, is refused by name (#569).
    cached = tmp_path / "cache" / f"{_NATIVE_BLOCK}.npz"
    assert cached.parent.is_symlink() and cached.is_file(), "fixture: read through the link"
    original = cached.read_bytes()
    with np.load(cached) as saved:
        arrays = {name: saved[name] for name in saved.files}
    arrays["gram_lower"][-1] += 0.25
    np.savez(cached, **arrays)
    with pytest.raises(GramCacheRefused, match="changed since this checkpoint"):
        dense.resume_dense_completion(checkpoint_dir_for(dst))
    cached.write_bytes(original)
    with monkeypatch.context() as patch:
        patch.setattr(dense, "run_block", None)  # the resume reads the checkpointed block
        dense.resume_dense_completion(checkpoint_dir_for(dst))
    direct, resumed = fills
    assert _scored(direct) == _SCORED
    assert resumed.tobytes() == direct.tobytes()


def test_an_analysis_left_observed_only_needs_no_sample_size(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_cpra_completion import _without_sample_size

    _project_on_the_first_eigenvector(monkeypatch)
    fills = _recorded_fills(monkeypatch)
    blank = _without_sample_size(source, tmp_path / "blank", "b")
    panel = native_panel(tmp_path / "panel", _digest(genome))
    _complete(blank, tmp_path / "a-only.opengwasdb", panel, genome, impute_analysis_ids={"a"})
    [run] = fills
    assert _scored(run) == _SCORED


def test_a_completion_keyed_on_read_scores_by_each_block_s_recorded_sample_count(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The on-read panel's block, its provenance recording n = `SAMPLES`, then 25: the same
    fills, each scored lower where the shrinkage, ``2 / sqrt(n)``, is larger; and the digest
    the completion records, of the panel it read, differs (epic #556, ruling (b))."""
    _project_on_the_first_eigenvector(monkeypatch)
    fills = _recorded_fills(monkeypatch)
    digests = []
    for n in (SAMPLES, 25):
        _write_panel_block(tmp_path / f"n{n}", _BLOCK, ON_READ, n_individuals=n)
        _complete(source, tmp_path / f"n{n}.opengwasdb", tmp_path / f"n{n}", genome)
        digests.append(_manifest(tmp_path / f"n{n}.opengwasdb")["provenance"]["completion"][
            "ld_panel_digest"
        ])
    many, few = (_scored(run) for run in fills)
    assert [fill[:2] for fill in many] == [fill[:2] for fill in few] == [(4, 0), (5, 0)]
    assert all(0 < low[2] < high[2] for low, high in zip(few, many, strict=True))
    assert digests[0] != digests[1]


def test_a_gram_cache_of_another_archive_is_refused(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _project_on_the_first_eigenvector(monkeypatch)
    panel = native_panel(tmp_path / "panel", _digest(genome))
    archive = panel / "EUR" / f"{_NATIVE_BLOCK}.ldeig.npz"
    write_gram_cache(
        tmp_path / "cache", _NATIVE_BLOCK, archive, SAMPLES, eigendecomposition_sha256="0" * 64
    )
    with pytest.raises(GramCacheRefused, match="eigendecomposition_sha256 is '0000"):
        _complete(source, tmp_path / "refused.opengwasdb", panel, genome, options=(
            CompletionOptions(r2_gram_cache=tmp_path / "cache")
        ))


def test_a_ragged_native_completion_scores_its_fill(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Ragged study's one fill on the native panel, inside its regions: the variant the
    Dense study's row 5 holds, scored as it is there (code 35 of `_SCORED`'s row 4: the same
    block, tags and sample count)."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for
    from opengwasdb.layouts.ragged import complete as ragged

    _project_on_the_first_eigenvector(monkeypatch)
    native_panel(inputs.panel, _digest(inputs.genome))

    def stop(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("stopped after the block checkpoints")

    monkeypatch.setattr(ragged, "_write_completed_zarr", stop)
    result = CliRunner().invoke(app, inputs.complete_args())
    assert isinstance(result.exception, RuntimeError), (result.output, result.exception)
    [block] = (checkpoint_dir_for(inputs.destination) / "blocks").glob("*.npz")
    with np.load(block) as saved:
        assert saved["f_alid"].tolist() == [b"1:100016:A:G"]
        assert saved["f_r2"].tolist() == [35]
