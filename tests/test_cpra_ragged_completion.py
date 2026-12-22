"""Reference-complete a real Ragged 0.4.0 build inside its retained regions."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from ogquery.cpra_query import RsidAliasWarning
from ogquery.genome import ByteGenome
from ogquery.release import open_release
from region_tables import write_region_table
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.completion.checkpoint import (
    CPRA_CHECKPOINT_FORMAT,
    LARGEST_N_KEY,
    checkpoint_dir_for,
)
from opengwasdb.completion.impute import min_observed_points
from opengwasdb.completion.r2_score import ReferenceNMissing
from opengwasdb.completion.regions import region_blocks
from opengwasdb.layouts.ragged import complete
from opengwasdb.model.regions import read_store_regions
from opengwasdb.store.observed_maf_floor import FLOORS_KEY, ObservedMafFloorMissing
from opengwasdb.validation.observed_view import ObservedViewRefused
from opengwasdb.validation.validate import validate_store
from opengwasdb.variants.dbsnp import PROVENANCE, DbsnpError
from tests.cpra_stores import (
    analyses_column,
    assert_values,
    set_analyses_cells,
    source_cpras,
    values,
    without_observed_floors,
    zarr_values,
)
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.test_cpra_completion import (
    _never_again,
    _project_on_the_first_eigenvector,
    _without_sample_size,
    _write_panel_block,
    analyses_rows,
    assert_resume_refuses_changed_sample_sizes,
    derivations,
    quality_rows,
)
from tests.test_cpra_ragged_build import _A, _source

_LEFT = "1:100004:CAA:C"
_NAMED = "1:100016:A:G"
_OUTSIDE = "1:100021:A:G"


@dataclass(frozen=True)
class _Inputs:
    genome: Path
    dbsnp: Path
    panel: Path
    source: Path
    destination: Path

    def complete_args(self, destination: Path | None = None) -> list[str]:
        return [
            "complete-ragged", str(self.source), str(destination or self.destination),
            "--ld-panel", str(self.panel), "--byte-genome", str(self.genome),
            "--dbsnp", str(self.dbsnp), "--release-id", "completed",
        ]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> _Inputs:
    """The observed 0.4.0 build and what completes it, made once. Its `destination`
    is the completion `completed` makes; a test that writes copies what it writes to."""
    return make_inputs(tmp_path_factory.mktemp("cpra-ragged"))


#: The on-read panel's one block, `1/100005-100022`: (variant key, bp, EA, EAF of EA, REF).
PANEL_BLOCK = "100005-100022"
PANEL_ROWS = [
    ("1:100005:A:AA", 100_005, "A", 0.2, "AA"),
    ("1:100006:A:AAA", 100_006, "A", 0.3, "AAA"),
    ("1:100009:A:G", 100_009, "G", 0.4, ""),
    ("1:100011:C:T", 100_011, "C", 0.8, ""),
    ("1:100013:C:T", 100_013, "T", 0.1, ""),
    ("1:100016:A:G", 100_016, "A", 0.2, ""),
    ("1:100021:A:G", 100_021, "G", 0.2, ""),
    ("1:100022:A:G", 100_022, "A", 0.2, ""),
]


def make_inputs(
    tmp_path: Path, rows: list[tuple] = _A, sizes: list[int] | None = None
) -> _Inputs:
    """The observed Ragged study (Analysis a's `rows`, each row's N `sizes` where given),
    its genome, dbSNP table and on-read panel, under `tmp_path`."""
    genome = primary_genome(tmp_path / "genome.bytes")
    dbsnp = dbsnp_writer_table(tmp_path / "dbsnp", genome)
    panel = tmp_path / "panel"
    _write_panel_block(panel, PANEL_BLOCK, PANEL_ROWS)
    if sizes is None:
        _source(tmp_path / "a.tsv.gz", rows)
    else:
        _source_with_n(tmp_path / "a.tsv.gz", rows, sizes)
    manifest = tmp_path / "analyses.tsv"
    manifest.write_text(
        "analysis_index\tanalysis_id\tfiltered_file\tsource_genome_build"
        "\tstored_effect_scale\toriginal_sd_method\tsample_size_kind\tsample_size\n"
        "0\ta\ta.tsv.gz\thg38\tsd\tdeclared_standardised\ttotal\t10000\n",
        encoding="utf-8",
    )
    regions = write_region_table(tmp_path / "regions.tsv", [
        ("a", "cis", "1", 100_004, 100_004),
        ("a", "significant_trans", "1", 100_013, 100_016),
    ])
    source = tmp_path / "observed"
    built = CliRunner().invoke(app, [
        "build-ragged-ssf", str(manifest), str(tmp_path), str(source),
        "--store-id", "s", "--release-id", "observed",
        "--association-coverage", "cis_and_signals", "--allow-unverified-eaf",
        "--regions", str(regions), "--admission-record", str(tmp_path / "admission"),
        "--byte-genome", str(genome), "--dbsnp", str(dbsnp),
    ])
    assert built.exit_code == 0, (built.output, built.exception)
    return _Inputs(genome, dbsnp, panel, source, tmp_path / "completed")


def _source_with_n(path: Path, rows: list[tuple], sizes: list[int]) -> None:
    """`_source` with an `n` column: row k's N is ``sizes[k]``."""
    import gzip

    from tests.test_cpra_ragged_build import _HEADER

    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(_HEADER + "\tn\n" + "".join(
            "\t".join(map(str, (*row, n))) + "\n" for row, n in zip(rows, sizes, strict=True)
        ))


#: Analysis a's N in the six-N source, by `_A`'s rows: the last row, a ref_mismatch, is
#: dropped with its N, so the largest stored N is 6000, not 7000.
_SIX_N = [1000, 2000, 3000, 4000, 5000, 6000, 7000]


@pytest.fixture(scope="module")
def completed(inputs: _Inputs) -> dict:
    """`complete-ragged` of the observed build into `inputs.destination`, once: its
    summary line. Never written to."""
    with pytest.MonkeyPatch.context() as patch:
        _project_on_the_first_eigenvector(patch)
        result = CliRunner().invoke(app, inputs.complete_args())
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.output.splitlines()[-1])


def test_cli_preserves_observed_rows_and_adds_only_retained_cpras(
    inputs: _Inputs, completed: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    summary = completed
    assert summary["regions_without_block"] == []
    assert summary["association_coverage"] == "cis_and_signals"

    observed, completed = values(inputs.source), values(inputs.destination)
    assert len(observed) == 6
    assert_values({k: completed[k] for k in observed}, observed)
    assert set(completed) - set(observed) == {_LEFT, _NAMED}
    assert _OUTSIDE not in completed
    assert completed[_NAMED][1] < 0
    assert completed[_NAMED][2] == pytest.approx(0.8, abs=1e-3)
    origins = source_cpras(inputs.destination)
    assert {k: origins[k] for k in observed} == source_cpras(inputs.source)
    assert origins[_LEFT] is None and origins[_NAMED] is None

    with open_release(inputs.destination).query() as query:
        with pytest.warns(RsidAliasWarning, match="identifier=rs116 rsid=rs16"):
            rows = query.variants(["rs116"])
        assert [(row["cpra"], row["rsid"]) for row in rows.values()] == [(_NAMED, "rs16")]
        assert [r["rsid"] for r in query.variants(["rs12"]).values()] == ["rs12"]
        assert query.variants(["rs13"]) == {}
    verdict_path = tmp_path / "observed-view.json"
    checked = runner.invoke(app, [
        "check-observed-view", str(inputs.source), str(inputs.destination), "--seed", "2",
        "--output", str(verdict_path), "--ld-panel", str(inputs.panel),
    ])
    assert checked.exit_code == 0, (checked.output, checked.exception)
    assert json.loads(verdict_path.read_text())["passed"]
    with monkeypatch.context() as relative:  # the panel named relative to the working directory
        relative.chdir(inputs.panel.parent)
        checked = runner.invoke(app, [
            "check-observed-view", str(inputs.source), str(inputs.destination), "--seed", "2",
            "--output", str(verdict_path), "--ld-panel", inputs.panel.name,
        ])
    assert checked.exit_code == 0, (checked.output, checked.exception)
    assert json.loads(verdict_path.read_text())["passed"]
    validation = validate_store(inputs.destination, byte_genome=inputs.genome, dbsnp=inputs.dbsnp)
    assert validation.ok, validation.findings
    assert not {
        "variant_table.ref_alt", "variant_table.indel_left_aligned", "variant_table.rsid_dbsnp",
    } & validation.skipped.keys()
    assert (inputs.source / "regions.tsv").read_bytes() == (
        inputs.destination / "regions.tsv"
    ).read_bytes()
    table = read_store_regions(inputs.source)
    assert table is not None
    cis = tuple(region for region in table.regions["a"] if region.kind == "cis")
    assert len(cis) == 1 and cis[0].end == 100_004
    with ByteGenome.open(inputs.genome) as genome:
        left = region_blocks({0: cis}, inputs.panel, "EUR", genome=genome)
    assert not left.uncovered
    assert [block.block_id for block in left.blocks[0]] == ["1/100005-100022"]


@pytest.fixture(params=["as built", "six N", "before #568"])
def resumable(
    request: pytest.FixtureRequest, inputs: _Inputs, completed: dict,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[_Inputs, str | None]:
    """A source a resume is tried on, its straight-through completion at `destination`, and
    the largest N its checkpoint must bind for Analysis a (blank where it keeps none): the
    module's build; one whose six kept rows hold six N (#599 review round 2); and the
    module's build as it was before #568, its floors not recorded but derived."""
    if request.param == "as built":
        return inputs, ""
    root = tmp_path_factory.mktemp("resumable")
    if request.param == "six N":
        case, largest = make_inputs(root, sizes=_SIX_N), "6000.0"
    else:
        older = Path(shutil.copytree(inputs.source, root / "older"))
        without_observed_floors(older)
        case, largest = replace(inputs, source=older, destination=root / "completed"), ""
    with pytest.MonkeyPatch.context() as patch:
        _project_on_the_first_eigenvector(patch)
        result = CliRunner().invoke(app, case.complete_args())
    assert result.exit_code == 0, (result.output, result.exception)
    return case, largest


def test_ragged_resume_keeps_cpra_blocks_and_refuses_changed_table(
    resumable: tuple[_Inputs, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Interrupted after its block checkpoint, a completion resumes to the straight-through
    release, refusing changed inputs by name. Its floors and each Analysis's largest N were
    derived once, at the start, and bound in the checkpoint: the resume reads them back and
    derives neither again (spec §12.1, #599), and refuses a checkpoint binding either not at
    all -- for every source, one keeping six N and one built before #568 among them."""
    inputs, largest = resumable
    _project_on_the_first_eigenvector(monkeypatch)
    destination = tmp_path / "completed"
    destination.mkdir()
    previous = destination / "previous"
    previous.write_bytes(b"previous release")

    def interrupted(*args, **kwargs):
        raise RuntimeError("stopped after block checkpoints")

    runner = CliRunner()
    with monkeypatch.context() as patched:
        patched.setattr(complete, "_write_completed_zarr", interrupted)
        stopped = runner.invoke(app, [*inputs.complete_args(destination), "--overwrite"])
    assert isinstance(stopped.exception, RuntimeError)
    assert "stopped after block checkpoints" in str(stopped.exception)
    checkpoint = checkpoint_dir_for(destination)
    saved = (checkpoint / "build_params.json").read_bytes()
    assert json.loads(saved)["checkpoint_format"] == CPRA_CHECKPOINT_FORMAT
    blocks = {path: path.read_bytes() for path in (checkpoint / "blocks").glob("*.npz")}
    assert len(blocks) == 1
    names = inputs.dbsnp / PROVENANCE
    original = names.read_bytes()
    names.write_bytes(original + b"\n")
    try:
        with pytest.raises(DbsnpError, match="checkpoint's dbSNP files changed"):
            complete.resume_ragged_completion(checkpoint)
    finally:
        names.write_bytes(original)
    assert previous.read_bytes() == b"previous release"
    assert (checkpoint / "build_params.json").read_bytes() == saved
    assert all(path.read_bytes() == payload for path, payload in blocks.items())

    def must_reuse(*args, **kwargs):
        raise AssertionError("resuming should reuse the already completed CPRA block")

    # Its fills were fitted at Analysis a's reference N: a changed one is refused by name.
    assert_resume_refuses_changed_sample_sizes(
        inputs.source / "analyses.tsv", "a",
        lambda: complete.resume_ragged_completion(checkpoint), checkpoint,
    )
    params = json.loads(saved)
    assert params[LARGEST_N_KEY]["analyses"] == [["a", largest]]
    assert FLOORS_KEY in params, "fixture: the start bound the floors"
    for key in (FLOORS_KEY, LARGEST_N_KEY):
        (checkpoint / "build_params.json").write_text(
            json.dumps({k: v for k, v in params.items() if k != key}))
        with pytest.raises(ValueError, match=f"records no {key}"):
            complete.resume_ragged_completion(checkpoint)
        (checkpoint / "build_params.json").write_bytes(saved)
    monkeypatch.setattr(complete, "_run_block", must_reuse)
    with monkeypatch.context() as patched:
        derived = derivations(patched)
        for name in ("sequence_floors", "sequence_largest_sample_sizes"):
            patched.setattr(complete, name, _never_again)
        resumed = runner.invoke(app, ["complete-ragged-resume", str(checkpoint)])
    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    assert derived == [], "the resume derived a floor or a largest N again"
    assert not checkpoint.exists()
    assert set(values(destination)) - set(values(inputs.source)) == {_LEFT, _NAMED}
    # Resumed from its checkpoint, the release holds what the straight-through run wrote,
    # every array of it: r2_pred, its by-variant copy and the Top-Hit tiers among them.
    straight = zarr_values(inputs.destination)
    tiers = {k for k in straight if k.startswith("top_hits/") and k.endswith("/z")}
    assert tiers, "fixture: the release holds Top-Hit tiers"
    assert {k.removesuffix("/z") + "/r2_pred" for k in tiers} <= straight.keys()
    assert {"ragged/r2_pred", "ragged/by_variant/r2_pred"} <= straight.keys()
    scores = np.frombuffer(straight["ragged/r2_pred"][1], dtype=np.uint8)
    assert ((scores > 0) & (scores < 255)).sum() == 2  # the two fills, scored
    assert zarr_values(destination) == straight


def test_ragged_completion_refuses_an_analysis_without_a_sample_size_by_name(
    inputs: _Inputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """§12.2: an Analysis without a reference N is refused, by name, once it has fills to
    fit, and no release is written; one that receives no fills completes without it."""
    # The production fit, unmocked, on the study without its 1:100011 row: the Analysis has
    # three observed tags in the panel's one block (the left-aligned deletion at 100004 is
    # its 100005 row) and missing rows it owns there, one tag short of the fit's polynomial
    # gate (`impute.min_observed_points`). It gets no fills, so completes with or without N.
    (tmp_path / "few").mkdir()
    few = make_inputs(tmp_path / "few", [row for row in _A if row[1] != 100_011])
    tags = [c for c in values(few.source) if 100_004 <= int(c.split(":")[1]) <= 100_022]
    assert len(tags) == 3 == min_observed_points() - 1, f"fixture: three tags, {tags}"
    short = {}
    for name in ("kept", "blank"):
        source = few.source if name == "kept" else _without_sample_size(
            few.source, tmp_path / "few-blank", "a"
        )
        args = few.complete_args(tmp_path / f"few-{name}.opengwasdb")
        args[1] = str(source)
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, (name, result.output, result.exception)
        short[name] = values(tmp_path / f"few-{name}.opengwasdb")
    np.testing.assert_equal(short["blank"], short["kept"])  # NaN-aware: a missing row's z
    filled = {c for c, cell in short["kept"].items() if np.isfinite(cell[1])}
    assert filled == {c for c, cell in values(few.source).items() if np.isfinite(cell[1])}, (
        "fixture: the production fit writes no fills"
    )

    _project_on_the_first_eigenvector(monkeypatch)
    blank = _without_sample_size(inputs.source, tmp_path / "blank", "a")
    args = inputs.complete_args(tmp_path / "refused")
    args[1] = str(blank)
    refused = CliRunner().invoke(app, args)
    assert isinstance(refused.exception, ReferenceNMissing)
    assert "a ('')" in str(refused.exception)
    assert not (tmp_path / "refused").exists()

    # The same panel, with both of the Analysis's regions outside its one block: the
    # Analysis is given no block, so no fills, and completes with or without its N.
    elsewhere = {}
    for kept in (True, False):
        name = "kept" if kept else "blank"
        source = Path(shutil.copytree(inputs.source, tmp_path / f"outside-{name}"))
        _move_regions(source, {"a__cis__000": 200_004, "a__significant_trans__001": 300_013})
        if not kept:
            source = _without_sample_size(source, tmp_path / f"outside-{name}-n", "a")
        args = inputs.complete_args(tmp_path / f"outside-{name}.opengwasdb")
        args[1] = str(source)
        result = CliRunner().invoke(app, [*args, "--cis-window-bp", "0"])
        assert result.exit_code == 0, (result.output, result.exception)
        summary = json.loads(result.output.splitlines()[-1])
        assert len(summary["regions_without_block"]) == 2, "fixture: no region meets a block"
        elsewhere[name] = values(tmp_path / f"outside-{name}.opengwasdb")
    assert elsewhere["kept"] == elsewhere["blank"] == values(inputs.source)


def test_a_ragged_target_rarer_than_the_analysis_s_observed_floor_gets_no_row(
    inputs: _Inputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Analysis a's rarest observed association is `1:100013:C:T` at EAF 0.1, its observed
    MAF floor (#565). With `1:100016:A:G` at panel ALT frequency 0.05 it is skipped: the
    Analysis holds no row there, as before completion, and counts it apart from its missing;
    `1:100004:CAA:C`, at 0.3, is filled as before."""
    _project_on_the_first_eigenvector(monkeypatch)
    panel = tmp_path / "panel"
    _write_panel_block(panel, PANEL_BLOCK, [
        (key, bp, ea, 0.95 if key == _NAMED else eaf, ref)
        for key, bp, ea, eaf, ref in PANEL_ROWS
    ])
    args = inputs.complete_args(tmp_path / "floored")
    args[args.index("--ld-panel") + 1] = str(panel)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    summary = json.loads(result.output.splitlines()[-1])

    observed, held = values(inputs.source), values(tmp_path / "floored")
    assert set(held) - set(observed) == {_LEFT}
    [row] = analyses_rows(tmp_path / "floored").values()
    assert float(row["completion_observed_maf_floor"]) == pytest.approx(0.1, abs=1e-6)
    assert (row["completion_n_below_floor_total"], row["completion_n_imputed_total"]) == (
        "1", "1",
    )
    assert quality_rows(tmp_path / "floored") == {0: (1, 0, 1)}
    assert summary["n_below_floor"] == 1
    verdict = validate_store(tmp_path / "floored", byte_genome=inputs.genome, dbsnp=inputs.dbsnp)
    assert verdict.ok, verdict.findings


def test_two_overlapping_ragged_blocks_count_a_target_both_skip_once(
    inputs: _Inputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocks `100005-100016` and `100013-100022` overlap past an endpoint, and agree on
    `1:100016:A:G`'s panel frequency, 0.95, below Analysis a's floor of 0.1: both own it and
    both skip it. Each block's `completion_quality` row counts its own attempt; the release
    holds no row there, and `analyses.tsv` and the summary count the one target it leaves
    alone (#565 fix round 1). Reconstructed from the frequency the release stores, two
    attempts against one row was refused as a frequency conflict there was not."""
    _project_on_the_first_eigenvector(monkeypatch)
    rows = [
        (key, bp, ea, 0.95 if key == _NAMED else eaf, ref)
        for key, bp, ea, eaf, ref in PANEL_ROWS
    ]
    panel = tmp_path / "panel"
    _write_panel_block(panel, "100005-100016", [row for row in rows if row[1] <= 100_016])
    _write_panel_block(panel, "100013-100022", [row for row in rows if row[1] >= 100_013])
    args = inputs.complete_args(tmp_path / "overlapping")
    args[args.index("--ld-panel") + 1] = str(panel)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    summary = json.loads(result.output.splitlines()[-1])

    assert _below_by_block(tmp_path / "overlapping") == {
        "1/100005-100016": 1, "1/100013-100022": 1,
    }, "fixture: both blocks skip the shared target"
    assert _NAMED not in values(tmp_path / "overlapping")
    [row] = analyses_rows(tmp_path / "overlapping").values()
    assert row["completion_n_below_floor_total"] == "1"
    assert summary["n_below_floor"] == 1
    verdict = validate_store(
        tmp_path / "overlapping", byte_genome=inputs.genome, dbsnp=inputs.dbsnp
    )
    assert verdict.ok, verdict.findings

    # Two rows count attempts, so the total may be less than their sum, but never less than
    # either row: a block that skipped a target left that target alone (#565 fix round 2).
    set_analyses_cells(tmp_path / "overlapping", "completion_n_below_floor_total", "0")
    verdict = validate_store(
        tmp_path / "overlapping", byte_genome=inputs.genome, dbsnp=inputs.dbsnp
    )
    assert verdict.failed() == {"completion.below_floor_total"}, verdict.findings
    [finding] = [f.message for f in verdict.of("completion.below_floor_total")]
    assert "completion_n_below_floor_total=0" in finding


def test_a_ragged_recorded_floor_completes_as_a_derived_one_without_the_pre_pass(
    inputs: _Inputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Ragged 0.4.0 build records Analysis a's Observed MAF Floor, 0.1 (#568): its
    completion reads it and runs no pass over the sequence's frequencies; a copy without the
    column, as built before #568, derives it. Both skip `1:100016:A:G` (panel MAF 0.05) and
    write the same rows and records."""
    from tests.test_cpra_completion import counting

    _project_on_the_first_eigenvector(monkeypatch)
    panel = tmp_path / "panel"
    _write_panel_block(panel, PANEL_BLOCK, [
        (key, bp, ea, 0.95 if key == _NAMED else eaf, ref)
        for key, bp, ea, eaf, ref in PANEL_ROWS
    ])
    older = Path(shutil.copytree(inputs.source, tmp_path / "older"))
    without_observed_floors(older)
    passes = counting(monkeypatch, complete, "sequence_floors")
    summaries = {}
    for name, source in (("recorded", inputs.source), ("derived", older)):
        args = inputs.complete_args(tmp_path / name)
        args[1], args[args.index("--ld-panel") + 1] = str(source), str(panel)
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, (result.output, result.exception)
        summaries[name] = json.loads(result.output.splitlines()[-1])
        assert passes == ([] if name == "recorded" else [1]), name

    assert summaries["recorded"]["n_below_floor"] == summaries["derived"]["n_below_floor"] == 1
    assert analyses_rows(tmp_path / "recorded") == analyses_rows(tmp_path / "derived")
    assert quality_rows(tmp_path / "recorded") == quality_rows(tmp_path / "derived")
    assert zarr_values(tmp_path / "recorded") == zarr_values(tmp_path / "derived")
    assert analyses_column(tmp_path / "derived", "completion_observed_maf_floor") == (
        analyses_column(inputs.source, "observed_maf_floor")
    )
    verdict = validate_store(tmp_path / "recorded", byte_genome=inputs.genome, dbsnp=inputs.dbsnp)
    assert verdict.ok, verdict.findings


def test_validate_fails_a_ragged_recorded_floor_unlike_its_stored_frequencies(
    inputs: _Inputs, tmp_path: Path,
) -> None:
    """`analyses.observed_maf_floor` judges a sequence as it judges a grid (#568): Analysis
    a's rarest stored row is at 0.1, so a recorded 0.3 fails by name."""
    tampered = Path(shutil.copytree(inputs.source, tmp_path / "tampered"))
    set_analyses_cells(tampered, "observed_maf_floor", "0.3")
    verdict = validate_store(tampered, byte_genome=inputs.genome, dbsnp=inputs.dbsnp)
    assert verdict.failed() == {"analyses.observed_maf_floor"}, verdict.findings
    [finding] = [f.message for f in verdict.of("analyses.observed_maf_floor")]
    assert "analysis 'a' records observed_maf_floor=0.3, but" in finding


def test_a_source_row_at_a_skipped_target_is_kept_as_it_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source may already hold a row at a target its blocks skip below the floor: a
    missing row (ADR 0036), which the floor's reader passes over as it carries no value.
    The Analysis's view there is what it was before completion (#565 fix round 2): the
    source's row, unchanged, not an added row, and the block's skip still counted."""
    _project_on_the_first_eigenvector(monkeypatch)
    (tmp_path / "study").mkdir()
    study = make_inputs(tmp_path / "study")
    source = study.source
    _plant_a_missing_row(source, "1:100013:C:T")
    # The planted row was the build's floor, 0.1: a source recording it no longer holds it
    # (`analyses.observed_maf_floor`), so this one records none, and its completion derives
    # the floor of what it holds (#568).
    without_observed_floors(source)
    before = values(source)
    assert np.isnan(before["1:100013:C:T"][1]), "fixture: the source holds a missing row there"
    panel = tmp_path / "panel"  # its MAF 0.1 is below the floor of what remains, 0.2
    _write_panel_block(panel, PANEL_BLOCK, [
        (key, bp, ea, 0.3 if key == _NAMED else eaf, ref) for key, bp, ea, eaf, ref in PANEL_ROWS
    ])
    inputs = replace(study, panel=panel, destination=tmp_path / "completed")
    result = CliRunner().invoke(app, inputs.complete_args())
    assert result.exit_code == 0, (result.output, result.exception)

    [row] = analyses_rows(inputs.destination).values()
    assert float(row["completion_observed_maf_floor"]) == pytest.approx(0.2, abs=1e-6)
    assert row["completion_n_below_floor_total"] == "1"
    after = values(inputs.destination)
    assert np.isnan(after["1:100013:C:T"][1])
    assert after["1:100013:C:T"][2] == before["1:100013:C:T"][2] or (
        np.isnan(after["1:100013:C:T"][2]) and np.isnan(before["1:100013:C:T"][2])
    )
    assert set(after) - set(before) == {_LEFT, _NAMED}
    summary = json.loads(result.output.splitlines()[-1])
    assert (summary["n_below_floor"], summary["n_missing"]) == (1, 0)
    verdict = validate_store(inputs.destination, byte_genome=inputs.genome, dbsnp=inputs.dbsnp)
    assert verdict.ok, [f for f in verdict.findings if f.severity.value == "error"]


def _plant_a_missing_row(store: Path, cpra: str) -> None:
    """Make ``store``'s observed row at ``cpra`` a missing row: its Z and SE the missing
    codes, its EAF none, in the sequence and its by-variant copy."""
    import zarr
    from ogquery.encoding.plan import SE_MISSING, Z_MISSING

    from tests.cpra_stores import axis_cpras

    row = axis_cpras(store).index(cpra)
    group = zarr.open_group(str(store / "data.zarr"), mode="r+")
    for part in ("ragged", "ragged/by_variant"):
        arrays = group[part]
        at = (  # a sequence names its rows' variants; the by-variant copy is in axis order
            int(np.flatnonzero(np.asarray(arrays["variant_index"][...]) == row)[0])
            if "variant_index" in arrays else int(arrays["offsets"][row])
        )
        for name, code in (("z", Z_MISSING), ("se", SE_MISSING), ("eaf", np.nan)):
            values_of = np.asarray(arrays[name][...])
            values_of[at] = code
            arrays[name][...] = values_of


def _below_by_block(store: Path) -> dict[str, int]:
    """Analysis a's `completion_quality` `n_below_floor` by block."""
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(store / "index.sqlite")) as db:
        return {
            str(block): int(below) for block, below in db.execute(
                "SELECT block_id, n_below_floor FROM completion_quality"
            )
        }


def test_assembly_gathers_each_analysis_s_fills_and_skips_in_record_order_across_batches(
    tmp_path: Path,
) -> None:
    """Assembly reads one batch's shards at a time and hands each Analysis exactly its own
    fill and skip records, in the order the shards hold them (checkpoint order, then block
    order), grouped by one stable sort rather than a scan per Analysis (#565 follow-up: the
    scan took 79 minutes over OGS-00027's 129 million skip records). Analyses 0 and 1 are
    batch 0 and Analysis 2 batch 1; each shard is appended in two parts, interleaved, with
    each Analysis's rows out of ascending order, so a grouping that sorted by row or lost
    the record order would differ. Analysis 3, batch 2, has shards that hold nothing."""
    from opengwasdb.completion import fill_shards

    def shard(dtype: np.dtype, records: list[tuple[int, int]]) -> np.ndarray:
        out = np.zeros(len(records), dtype=dtype)
        if records:
            out["ai"], out["row"] = zip(*records, strict=True)
        return out

    parts = {  # batch -> two appended parts of (ai, row)
        0: [[(1, 9), (0, 7), (1, 2)], [(0, 3), (1, 5), (0, 8)]],
        1: [[(2, 6), (2, 1)], [(2, 4)]],
        2: [[]],
    }
    for batch, chunks in parts.items():
        for chunk in chunks:
            with open(fill_shards.skip_shard_path(tmp_path, batch), "ab") as fh:
                shard(fill_shards.SKIP_RECORD_DTYPE, chunk).tofile(fh)
            with open(fill_shards.fill_shard_path(tmp_path, batch), "ab") as fh:
                shard(fill_shards.FILL_RECORD_DTYPE, chunk).tofile(fh)

    gathered = {
        ai: (fills["row"].tolist(), skips.tolist())
        for ai, fills, skips in complete._analysis_fills(tmp_path, np.array([0, 0, 1, 2]))
    }
    expected = {0: [7, 3, 8], 1: [9, 2, 5], 2: [6, 1, 4], 3: []}
    assert gathered == {ai: (rows, rows) for ai, rows in expected.items()}


def test_validate_fails_a_ragged_imputed_row_rarer_than_its_analysis_s_recorded_floor(
    inputs: _Inputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`completion.below_floor` judges a sequence as it judges a grid (#565): written by a
    completion that ignored the floor, the row at `1:100016:A:G` fails it by name."""
    from opengwasdb.completion import block

    _project_on_the_first_eigenvector(monkeypatch)
    def unfloored(eaf: np.ndarray, _floor: float) -> np.ndarray:
        return np.zeros(len(eaf), dtype=bool)

    monkeypatch.setattr(block, "below_floor", unfloored)
    panel = tmp_path / "panel"
    _write_panel_block(panel, PANEL_BLOCK, [
        (key, bp, ea, 0.95 if key == _NAMED else eaf, ref)
        for key, bp, ea, eaf, ref in PANEL_ROWS
    ])
    args = inputs.complete_args(tmp_path / "unfloored")
    args[args.index("--ld-panel") + 1] = str(panel)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert np.isfinite(values(tmp_path / "unfloored")[_NAMED][1]), "fixture: it is filled"

    verdict = validate_store(tmp_path / "unfloored", byte_genome=inputs.genome, dbsnp=inputs.dbsnp)
    assert verdict.failed() == {"completion.below_floor"}, verdict.findings
    [finding] = [f.message for f in verdict.of("completion.below_floor")]
    assert "analysis 'a' has 1 imputed cell(s)" in finding


def test_ragged_completion_refuses_an_analysis_without_a_usable_frequency_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """§12.2: an Analysis whose observed associations carry no usable frequency has no
    observed MAF floor (#565). It is refused, by name, once it has fills to fit, and no
    release is written; given no block, so no fills, it completes, its floor blank."""
    _project_on_the_first_eigenvector(monkeypatch)
    (tmp_path / "blank").mkdir()
    blank = make_inputs(tmp_path / "blank", [(*row[:6], "NA", *row[7:]) for row in _A])
    observed = values(blank.source)
    assert observed and all(np.isnan(cell[2]) for cell in observed.values()), (
        "fixture: observed rows, none with a frequency"
    )
    # Its build records no floor for it: blank, never a default (#568).
    assert analyses_column(blank.source, "observed_maf_floor") == {"a": ""}
    refused = CliRunner().invoke(app, blank.complete_args(tmp_path / "refused"))
    assert isinstance(refused.exception, ObservedMafFloorMissing), refused.output
    assert "Analysis a has fills to fit" in str(refused.exception)
    assert not (tmp_path / "refused").exists()

    source = Path(shutil.copytree(blank.source, tmp_path / "outside"))
    _move_regions(source, {"a__cis__000": 200_004, "a__significant_trans__001": 300_013})
    args = blank.complete_args(tmp_path / "outside.opengwasdb")
    args[1] = str(source)
    result = CliRunner().invoke(app, [*args, "--cis-window-bp", "0"])
    assert result.exit_code == 0, (result.output, result.exception)
    [row] = analyses_rows(tmp_path / "outside.opengwasdb").values()
    assert (row["completion_observed_maf_floor"], row["completion_n_below_floor_total"]) == (
        "", "0",
    )


def _move_regions(store: Path, starts: dict[str, int]) -> None:
    """Move each named region of ``store``'s region table to one base at ``starts[id]``,
    re-declaring the table's sha256 in the manifest."""
    import hashlib

    table = store / "regions.tsv"
    header, *rows = table.read_text(encoding="utf-8").splitlines()
    names = header.split("\t")
    moved = [header]
    for row in rows:
        cells = row.split("\t")
        at = starts[cells[names.index("region_id")]]
        cells[names.index("start")] = cells[names.index("end")] = str(at)
        moved.append("\t".join(cells))
    table.write_text("\n".join(moved) + "\n", encoding="utf-8")
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    manifest["regions"]["sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    (store / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_ragged_observed_view_refuses_a_different_reference(
    inputs: _Inputs, completed: dict, tmp_path: Path,
) -> None:
    from opengwasdb.validation.observed_view import check_observed_view

    panel = Path(shutil.copytree(inputs.panel, tmp_path / "panel"))
    panel_table = panel / "EUR" / "1" / "100005-100022.tsv"
    panel_table.write_bytes(panel_table.read_bytes() + b"\n")
    with pytest.raises(ObservedViewRefused, match="recorded panel digest"):
        check_observed_view(inputs.source, inputs.destination, seed=2, ld_panel=panel)


# ── #559: an r2_pred plane in a Ragged completed component and its by-variant copy ──


def _r2_destination(release: Path, tmp_path: Path) -> Path:
    """A copy of the completed Store a test may corrupt; its score planes are the writer's."""
    from opengwasdb.store import arrays as store_arrays

    store = tmp_path / "r2.opengwasdb"
    shutil.copytree(release, store)
    root = store_arrays.open_group(store / "data.zarr", "r")
    assert "r2_pred" in root["ragged"] and "r2_pred" in root["ragged"]["by_variant"]
    assert "imputed" not in root["ragged"] and "imputed" not in root["ragged"]["by_variant"]
    return store


def _ragged(store: Path):
    from opengwasdb.store import arrays as store_arrays

    return store_arrays.open_group_for_write(store / "data.zarr", "a")["ragged"]


def _failed(inputs: _Inputs, store: Path) -> dict[str, list[str]]:
    """Every rule that failed, with its messages: the exact set a corruption must produce."""
    from opengwasdb.validation.rule import Severity

    result = validate_store(store, byte_genome=inputs.genome, dbsnp=inputs.dbsnp)
    found: dict[str, list[str]] = {}
    for f in result.findings:
        if f.severity is Severity.ERROR:
            found.setdefault(f.rule, []).append(f.message)
    return found


def test_a_ragged_component_with_an_r2_pred_plane_validates(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    store = _r2_destination(inputs.destination, tmp_path)
    assert _failed(inputs, store) == {}
    assert (np.asarray(_ragged(store)["r2_pred"][...]) != 255).sum() == 2  # the two fills


@pytest.mark.parametrize("codes", [(100, 200), (200, 100)])
def test_ragged_fills_agreeing_on_z_and_se_but_not_on_the_code_are_all_dropped(
    codes: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """The duplicate rule (orchestrator ruling, epic #556): two blocks' fills of one cell
    agree only when Z, SE and the code are all equal; otherwise the cell is left missing,
    whichever fill comes first. A cell whose fills agree on all three keeps their code."""
    from types import SimpleNamespace

    from opengwasdb.completion import fill_shards

    z, se = np.full(3, np.nan, np.float32), np.full(3, np.nan, np.float32)
    imp, r2 = np.zeros(3, np.uint8), np.full(3, 255, np.uint8)
    fills = np.zeros(4, dtype=fill_shards.FILL_RECORD_DTYPE)
    fills["row"], fills["z"], fills["se"] = [10, 10, 11, 11], [1.5, 1.5, 2.0, 2.0], 0.25
    fills["r2_code"] = [*codes, 150, 150]
    axis = SimpleNamespace(variants={10: SimpleNamespace(alid="1:10:A:G")})
    complete._apply_fills(0, z, se, imp, r2, fills, np.array([0, 0, 1, 1]), axis)

    assert np.isnan(z[0]) and np.isnan(se[0]) and (imp[0], r2[0]) == (0, 255)
    assert (float(z[1]), float(se[1]), imp[1], r2[1]) == (2.0, 0.25, 1, 150)
    assert (imp[2], r2[2]) == (0, 255) and np.isnan(z[2])
    assert "1:10:A:G" in caplog.text and "duplicate_conflicting" in caplog.text


def test_a_completion_without_an_n_plane_reads_back_effective_n_and_its_se(
    inputs: _Inputs, completed: dict
) -> None:
    """The writer -> reader seam without an `n` plane (epic #556): through the pinned ogquery,
    an imputed row's `effective_n` is `sample_size * code / 254` exactly, and its SE is ruling
    3's from the decoded code, every tag at the reference N, within the SE codec's step."""
    from ogquery.release import open_release

    from opengwasdb.completion.precision import effective_n, imputed_se, se_scale_s
    from opengwasdb.store_reader.encoding.plan import StoreEncoding
    from tests.cpra_stores import axis_cpras

    with open_release(inputs.destination).query() as query:
        rows = query.analysis("a")
    assert "n" not in rows
    imputed = np.flatnonzero(~np.isnan(rows["r2_pred"]))
    names = axis_cpras(inputs.destination)
    assert {names[int(v)] for v in rows["variant_index"][imputed]} == {_LEFT, _NAMED}
    codes = rows.r2_code[imputed]
    assert np.array_equal(rows["effective_n"][imputed], effective_n(10_000.0, codes))

    # The block's tags (its observed rows), each at its panel frequency; 2pq is the same
    # for either allele. Every tag is at the reference N, the manifest's 10,000.
    tags = {"1:100011:C:T": 0.8, "1:100009:G:A": 0.4, "1:100013:C:T": 0.1, "1:100004:CA:C": 0.2}
    with open_release(inputs.source).query() as query:
        source = query.analysis("a")
    source_names = axis_cpras(inputs.source)
    se_of = {
        source_names[int(v)]: float(s)
        for v, s in zip(source["variant_index"], source["se"], strict=True)
    }
    assert set(tags) <= set(se_of)
    s = se_scale_s(np.array([se_of[c] for c in tags]), np.array(list(tags.values())), 10_000.0)
    want = imputed_se(s, rows["eaf"][imputed], 10_000.0, codes)
    manifest = json.loads((inputs.destination / "manifest.json").read_text())
    plan = StoreEncoding.from_manifest(manifest["encoding"])
    step = 0.5 / 127 if plan.se.is_residual else 2.0**-11  # the SE codec's step (§12.2)
    np.testing.assert_allclose(rows["se"][imputed], want, rtol=step, atol=0)


def test_a_disagreeing_by_variant_r2_pred_copy_is_caught(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    import numpy as np

    store = _r2_destination(inputs.destination, tmp_path)
    index = _ragged(store)["by_variant"]
    copy = np.asarray(index["r2_pred"][...])
    copy[int(np.flatnonzero(copy != 255)[0])] = 100  # still imputed, another score
    index["r2_pred"][...] = copy

    failed = _failed(inputs, store)

    assert set(failed) == {"by_variant.sample", "by_variant.planes"}
    assert len(failed["by_variant.sample"]) == 1
    message = failed["by_variant.sample"][0]
    assert "r2_pred" in message and "!= source" in message
    # Held whole, not by sample: `by_variant.planes` reads every row of the copy.
    assert failed["by_variant.planes"] == [
        "data.zarr/ragged/by_variant/r2_pred: its codes are not the Analysis-sorted "
        "planes' for the same associations (data.zarr/ragged/r2_pred)"
    ]


def test_a_by_variant_copy_that_is_not_uint8_or_not_filled_with_255_is_refused(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    import numpy as np

    from opengwasdb.store import arrays as store_arrays

    store = _r2_destination(inputs.destination, tmp_path)
    index = _ragged(store)["by_variant"]
    codes = np.asarray(index["r2_pred"][...])
    role = store_arrays.ArrayRole.ASSOCIATION_SEQUENCE
    for data, fill, said in (
        (codes.astype(np.int16), 255, "is int16, not uint8"),
        (codes, 0, "has fill value 0, not 255"),
    ):
        store_arrays.create_array(
            index, "r2_pred", role, data=data, fill_value=fill, overwrite=True
        )
        assert _failed(inputs, store) == {
            "completion.r2_pred_dtype": [
                f"data.zarr/ragged/by_variant/r2_pred {said} (spec §15.1)"
            ]
        }


def test_a_by_variant_copy_carrying_imputed_beside_a_scored_component_is_refused(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    import numpy as np

    from opengwasdb.store import arrays as store_arrays

    store = _r2_destination(inputs.destination, tmp_path)
    index = _ragged(store)["by_variant"]
    flags = (np.asarray(index["r2_pred"][...]) != 255).astype(np.uint8)
    del index["r2_pred"]
    store_arrays.create_array(
        index, "imputed", store_arrays.ArrayRole.ASSOCIATION_SEQUENCE, data=flags
    )
    failed = _failed(inputs, store)
    assert set(failed) == {"by_variant.members"}
    assert len(failed["by_variant.members"]) == 2  # present on one side only, each plane


def test_a_by_variant_r2_pred_copy_with_a_trailing_code_is_refused_by_length(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    import numpy as np

    from opengwasdb.store import arrays as store_arrays

    store = _r2_destination(inputs.destination, tmp_path)
    index = _ragged(store)["by_variant"]
    codes = np.asarray(index["r2_pred"][...])
    longer = np.append(codes, np.uint8(0))
    store_arrays.create_array(
        index, "r2_pred", store_arrays.ArrayRole.ASSOCIATION_SEQUENCE, data=longer,
        fill_value=255, overwrite=True,
    )
    failed = _failed(inputs, store)
    assert set(failed) == {"by_variant.offsets"}
    assert failed["by_variant.offsets"] == [
        f"data.zarr/ragged/by_variant/r2_pred has {len(longer)} entries but the component "
        f"has {len(codes)} associations"
    ]


def test_a_ragged_code_of_0_is_refused_by_name(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    import numpy as np

    store = _r2_destination(inputs.destination, tmp_path)
    ragged = _ragged(store)
    held = np.asarray(ragged["r2_pred"][...])
    held[int(np.flatnonzero(held != 255)[0])] = 0
    ragged["r2_pred"][...] = held

    failed = _failed(inputs, store)

    # The copy, left as it was, now differs from the sequence: both copy rules say so.
    assert set(failed) == {
        "completion.r2_pred_code_zero", "by_variant.sample", "by_variant.planes"
    }
    assert failed["completion.r2_pred_code_zero"] == [
        "data.zarr/ragged/r2_pred holds 1 cell(s) with code 0: a fill whose score code is 0 "
        "is dropped, not stored"
    ]


def test_a_0_4_0_ragged_component_carrying_imputed_in_place_of_r2_pred_is_refused(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    """Ruling 6 of epic #556, for Ragged (#561): a 0.4.0 completed component scores its fills,
    and one carrying `imputed` (or nothing) in `r2_pred`'s place is refused on opening, so
    `validate` names it at its first rule and judges nothing else of it."""
    for replacement, said in _MASK_REPLACEMENTS:
        store = _replaced_mask(inputs.destination, tmp_path / str(replacement), replacement)
        failed = _failed(inputs, store)
        assert set(failed) == {"manifest.loads"}
        assert len(failed["manifest.loads"]) == 1
        assert "Ragged component" in failed["manifest.loads"][0]
        assert said in failed["manifest.loads"][0]


#: Each way a 0.4.0 completed sequence can lack its score plane, and what the reader says of it.
_MASK_REPLACEMENTS = (
    ("imputed", "carries an 'imputed' mask; 0.4.0 stores 'r2_pred' in its place"),
    (None, "carries no 'r2_pred' score plane"),
)


def _replaced_mask(release: Path, where: Path, replacement: str | None) -> Path:
    """A copy of the completed release whose `r2_pred` is gone, `replacement` (0/1 flags of
    the same cells, by the one imputed predicate) in its place where one is named."""
    from opengwasdb.encoding.r2_pred import imputed_from_codes
    from opengwasdb.store import arrays as store_arrays

    store = _r2_destination(release, where)
    ragged = _ragged(store)
    flags = imputed_from_codes(ragged["r2_pred"][...])
    assert flags.dtype == np.uint8 and flags.sum() == 2  # the two fills
    del ragged["r2_pred"]
    if replacement is not None:
        store_arrays.create_array(
            ragged, replacement, store_arrays.ArrayRole.ASSOCIATION_SEQUENCE, data=flags
        )
    return store


# ── #561: check-observed-view judges a 0.4.0 Ragged target's r2_pred (spec §20.4) ──


def _observed_view(inputs: _Inputs, target: Path) -> dict:
    """The Ragged check's verdict on `target` against the source, every Analysis compared."""
    from opengwasdb.validation.observed_view import check_observed_view

    return check_observed_view(
        inputs.source, target, seed=2, n_random=10, ld_panel=inputs.panel
    ).record


def _edited_codes(release: Path, where: Path, edit) -> Path:
    """A copy of the completed release whose flat `r2_pred` codes, `z` and `se` `edit`
    changes in place, given the release's codec to read and write missing markers (and,
    to read only, each row's variant index and the per-variant panel frequency)."""
    from opengwasdb.store import open_store
    from opengwasdb.store_reader.encoding.codec import StoreDecoder

    store = _r2_destination(release, where)
    ragged = _ragged(store)
    edited = ("r2_pred", "z", "se")
    planes = {
        name: np.asarray(ragged[name][...])
        for name in (*edited, "variant_index", "eaf_reference")
    }
    edit(planes, StoreDecoder(open_store(store).manifest.encoding))
    for name in edited:
        ragged[name][...] = planes[name]
    return store


def test_ragged_observed_view_names_an_observed_row_carrying_a_code(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    """The handoff's seam: an observed cell with a code other than 255 is named."""
    clean = _observed_view(inputs, inputs.destination)
    assert clean["passed"] and clean["totals"]["imputed"] == 2  # the two fills

    def score_an_observed_row(planes: dict, codec) -> None:
        # One on a panel variant, so a reader that takes it as imputed has the panel's
        # frequency to read it with, and its residual SE decodes (ADR 0037 §4).
        on_panel = np.isfinite(planes["eaf_reference"][planes["variant_index"]])
        observed = (planes["r2_pred"] == 255) & ~codec.missing_mask(planes["z"]) & on_panel
        planes["r2_pred"][np.flatnonzero(observed)[0]] = 100

    edited = _edited_codes(inputs.destination, tmp_path, score_an_observed_row)
    verdict = _observed_view(inputs, edited)
    assert not verdict["passed"]
    assert verdict["totals"]["observed_marked_imputed"] == 1
    assert verdict["totals"]["imputed_mask_invalid"] == 0
    assert "observed_marked_imputed" in verdict["failing_counters"]


def test_ragged_observed_view_counts_a_code_0_on_a_missing_row_once(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    """§20.4: `imputed_mask_invalid` counts "a code of 0, or a code other than 255 on a cell
    whose Z or SE is missing": one cell that is both is one invalid cell."""

    def zero_a_missing_fill(planes: dict, codec) -> None:
        row = np.flatnonzero(planes["r2_pred"] != 255)[0]
        planes["r2_pred"][row] = 0
        planes["z"][row] = codec.z_fill_value
        planes["se"][row] = codec.se_fill_value

    edited = _edited_codes(inputs.destination, tmp_path, zero_a_missing_fill)
    verdict = _observed_view(inputs, edited)
    assert not verdict["passed"]
    assert verdict["totals"]["imputed_mask_invalid"] == 1


def test_ragged_observed_view_refuses_a_target_without_its_score_plane(
    inputs: _Inputs, completed: dict, tmp_path: Path
) -> None:
    for replacement, said in _MASK_REPLACEMENTS:
        store = _replaced_mask(inputs.destination, tmp_path / str(replacement), replacement)
        with pytest.raises(ObservedViewRefused, match=said):
            _observed_view(inputs, store)

    # The plane is judged as stored, before a reader narrows it: an int16 plane holding 511
    # at an observed row would read as 255, the code it does not hold.
    from opengwasdb.store import arrays as store_arrays

    store = _r2_destination(inputs.destination, tmp_path / "int16")
    ragged = _ragged(store)
    codes = np.asarray(ragged["r2_pred"][...]).astype(np.int16)
    codes[np.flatnonzero(codes == 255)[0]] = 511
    store_arrays.create_array(
        ragged, "r2_pred", store_arrays.ArrayRole.ASSOCIATION_SEQUENCE, data=codes,
        dtype=np.int16, fill_value=255, overwrite=True,
    )
    with pytest.raises(ObservedViewRefused, match=r"ragged/r2_pred is int16, not uint8"):
        _observed_view(inputs, store)
