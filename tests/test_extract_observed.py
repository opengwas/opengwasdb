"""`extract-observed` (ADR 0126): a completed release's observed view is the Observed-Only
release it was completed from, less the rows nothing observes, and completes to the same
release again; for a Dense release and a Hybrid alike."""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.completion.extract_dense import _TABLES, observed_rows, write_observed_grid
from opengwasdb.completion.extract_observed import ExtractionError, extract_observed
from opengwasdb.layouts.dense.build import write_analyses_tsv
from opengwasdb.layouts.dense.sample_size import create_dense_grid
from opengwasdb.model.analyses import read_analysis_records
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.open import open_store
from opengwasdb.store.streamed_table import streamed_tables
from opengwasdb.store_reader.encoding.plan import (
    EafEncoding,
    NGridEncoding,
    SeEncoding,
    StoreEncoding,
    ZEncoding,
)
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.validation.observed_view import check_observed_view
from opengwasdb.validation.validate import validate_store
from tests import cpra_contract_world as world
from tests.cpra_hybrid_cases import (
    _build_hybrid,
    _complete_hybrid_args,
    _completed_straight_through,
    _tiny_dense_shards,
)
from tests.cpra_hybrid_cases import study as study

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

Cell = tuple[str, int]
World = dict[str, Any]
BUILDERS: dict[str, tuple[Callable[..., Path], Callable[..., Path]]] = {
    "dense": (world.build_dense, world.complete_dense),
    "hybrid": (world.build_hybrid, world.complete_hybrid),
}


@pytest.fixture(scope="module")
def releases(tmp_path_factory: pytest.TempPathFactory) -> World:
    """Each layout built, completed and extracted, once."""
    root = tmp_path_factory.mktemp("extract")
    with world.committed_chain():
        inputs = world.write_inputs(root / "inputs")
        out: World = {"inputs": inputs}
        for layout, (build, complete) in BUILDERS.items():
            observed = build(inputs, root / f"{layout}_observed")
            completed = complete(inputs, observed, root / f"{layout}_completed")
            extracted = root / f"{layout}_extracted"
            extract_observed(completed, extracted, byte_genome=inputs.genome,
                             dbsnp=inputs.dbsnp, n_workers=2)
            out[layout] = {"observed": observed, "completed": completed, "extracted": extracted}
    return out


def _cells(path: Path, *, observed_only: bool = False) -> dict[Cell, tuple[float, ...]]:
    """Every association a release stores, by CPRA and Analysis, read by the Store Reader
    across both of a Hybrid's components: Z, SE, EAF and N."""
    from opengwasdb.store_reader.associations import Cells, CsrReader, DenseGridReader

    store = open_store(path)
    axis = store.variant_axis(aliases=False)
    names = [str(r["cpra"]) for r in axis.records()]
    axis.close()
    hybrid = store.manifest.primary_layout.value == "hybrid"
    grid = store.dense_component() if hybrid else store
    shared = np.load(dense_to_shared_path(path)) if hybrid else np.arange(len(names))
    reader = DenseGridReader.open(grid.arrays(mode="r"), grid.manifest.encoding, source="test")
    found = reader.inspect(Cells.variants(np.arange(reader.n_variants, dtype=np.int64)),
                           expect_spaces=reader.spaces).associations("test")
    width = reader.n_analyses
    scores = grid.arrays(mode="r").get("r2_pred")
    imputed = (np.zeros(reader.n_variants * width, bool) if scores is None
               else np.asarray(scores[:]).reshape(-1) != 255)
    n = _grid_n(grid, reader.n_variants, width)
    out: dict[Cell, tuple[float, ...]] = {}
    for at in np.flatnonzero(~np.isnan(found.z.reshape(-1))):
        if not (observed_only and imputed[at]):
            row, analysis = divmod(int(at), width)
            out[names[int(shared[row])], analysis] = (
                float(found.z.reshape(-1)[at]), float(found.se.reshape(-1)[at]),
                float(found.eaf.reshape(-1)[at]), n[at])
    if hybrid:
        csr = CsrReader.open(path, source="test", requires_mask=False)
        offsets = np.asarray(csr.structure.offsets)
        rows = csr.read(Cells.positions(np.arange(offsets[-1], dtype=np.int64)),
                        expect_spaces=csr.spaces)
        variants = np.asarray(csr.structure.variant_index(0, int(offsets[-1])))
        for k in range(int(offsets[-1])):
            analysis = int(np.searchsorted(offsets, k, side="right")) - 1
            cell = (names[int(variants[k])], analysis)
            assert cell not in out, "an association in both components"
            out[cell] = (float(rows.z[k]), float(rows.se[k]), float(rows.eaf[k]), np.nan)
    return out


def _grid_n(grid: Any, n_rows: int, width: int) -> np.ndarray:
    out = np.full((n_rows, width), np.nan)
    declared = grid.manifest.encoding.n_grid
    if declared is not None:
        codes = np.asarray(grid.arrays(mode="r")["n"][:])
        out[:, list(declared.analysis_index)] = np.where(codes == 2**32 - 1, np.nan, codes)
    return out.reshape(-1)


def _same(left: dict[Cell, tuple[float, ...]], right: dict[Cell, tuple[float, ...]]) -> None:
    assert left.keys() == right.keys()
    for cell, values in left.items():
        np.testing.assert_array_equal(values, right[cell], err_msg=str(cell))


def _analyses(path: Path) -> list[dict[str, str]]:
    with (path / "analyses.tsv").open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@pytest.mark.parametrize("layout", BUILDERS)
def test_the_observed_view_is_the_source_the_release_was_completed_from(
    releases: World, layout: str,
) -> None:
    built, completed, extracted = (
        releases[layout][k] for k in ("observed", "completed", "extracted"))
    want = _cells(built)
    assert len(_cells(completed)) > len(want), "fixture: the completion imputed cells"
    assert np.isfinite([v[3] for v in want.values()]).any(), "fixture: some rows keep their N"
    _same(_cells(extracted), want)
    _same(_cells(completed, observed_only=True), want)
    assert _analyses(extracted) == _analyses(built)
    names = [{str(r["cpra"]): r["source_cpra"] for r in open_store(p).variant_axis(
        aliases=False).records()} for p in (built, extracted)]
    assert names[1] == {k: names[0][k] for k in names[1]}
    assert set(names[1]) == {cpra for cpra, _ in want}


@pytest.mark.parametrize("layout", BUILDERS)
def test_the_observed_view_validates_and_proves_against_the_completed_release(
    releases: World, layout: str,
) -> None:
    completed, extracted = (releases[layout][k] for k in ("completed", "extracted"))
    result = validate_store(extracted)
    assert not result.errors, result.errors
    verdict = check_observed_view(extracted, completed, seed=1, n_random=1000)
    assert verdict.passed, verdict.failures
    manifest = json.loads((extracted / "manifest.json").read_text())
    held = json.loads((completed / "manifest.json").read_text())
    assert manifest["completion_state"] == "observed_only"
    assert manifest["release_id"] == f"{held['release_id']}-observed"
    assert manifest["provenance"]["extracted_from"]["release_id"] == held["release_id"]
    assert not {"completion", "source_release_id"} & set(manifest["provenance"])


@pytest.mark.parametrize("layout", BUILDERS)
def test_the_observed_view_completes_to_the_same_release(
    releases: World, layout: str, tmp_path: Path,
) -> None:
    """What re-completion rests on: against the panel the release was completed with, its
    observed view gives every association back, observed and imputed."""
    again = BUILDERS[layout][1](releases["inputs"], releases[layout]["extracted"],
                                tmp_path / "again")
    assert not validate_store(again).errors
    _same(_cells(again), _cells(releases[layout]["completed"]))


def test_a_crossover_stays_in_the_dense_component_whatever_the_band(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Overflow association the completion moved onto a panel row is an observation, and is
    extracted from where it now is: the Overflow holds what the completed one holds, and
    completing again gives the same release. Written in many bands, on two workers."""
    built = _build_hybrid(tmp_path, study)
    _tiny_dense_shards(monkeypatch)
    panel, completed, _ = _completed_straight_through(built, study, tmp_path, monkeypatch)
    extracted, again = tmp_path / "extracted", tmp_path / "again"
    extract_observed(completed, extracted, byte_genome=study[0],
                     dbsnp=tmp_path / "dbsnp" / "table", n_workers=2)
    ragged = [zarr.open_group(str(p / "data.zarr" / "ragged"), mode="r")
              for p in (built, completed, extracted)]
    assert ragged[0]["z"].shape[0] > ragged[1]["z"].shape[0], "fixture: a crossover"
    grid = zarr.open_group(str(extracted / "dense" / "data.zarr"), mode="r")["z"]
    assert grid.shape[0] > 2 * grid.shards[0], "fixture: several bands"
    for name in ("z", "se", "eaf", "offsets"):
        np.testing.assert_array_equal(ragged[2][name][:], ragged[1][name][:])
    _same(_cells(extracted), _cells(built))
    done = CliRunner().invoke(app, _complete_hybrid_args(extracted, again, panel, study))
    assert done.exit_code == 0, (done.output, done.exception)
    _same(_cells(again), _cells(completed))


N_ROWS, N_ANALYSES = 23, 5


def _completed_grid(path: Path, rng: np.random.Generator) -> tuple[Any, StoreEncoding]:
    """A completed Dense grid of random codes at ``path``: rows nothing observes among the
    others, exact values on observed and imputed cells alike, and an `n` on every cell."""
    encoding = StoreEncoding(
        z=ZEncoding("int16_fixed", scale=1024),
        se=SeEncoding(kind="int8_residual", residual_range=1.0),
        eaf=EafEncoding(kind="int8_residual", residual_range=1.0, reference=True),
        n_grid=NGridEncoding((1, 3)))
    shape = (N_ROWS, N_ANALYSES)
    group = store_arrays.open_group_for_write(path / "data.zarr", "w")
    r2 = rng.choice([255, 40, 200], size=shape, p=[0.5, 0.25, 0.25]).astype(np.uint8)
    r2[::4] = 90
    z = rng.integers(-900, 900, size=shape).astype(np.int16)
    z[(r2 == 255) & (rng.random(shape) < 0.3)] = np.iinfo(np.int16).min
    for name, codes, fill in (
        ("z", z, np.iinfo(np.int16).min), ("se", rng.integers(-99, 99, shape, np.int8), -128),
        ("eaf", rng.integers(-99, 99, shape, np.int8), -128),
    ):
        store_arrays.create_array(group, name, ArrayRole.DENSE_STATISTIC_PLANE, data=codes,
                                  fill_value=fill, hint=(1, 2))
    store_arrays.create_array(group, "r2_pred", ArrayRole.DENSE_IMPUTED_MASK, data=r2,
                              fill_value=255, hint=(1, 2))
    create_dense_grid(group, N_ROWS, 2)
    group["n"][:] = rng.integers(1, 9000, (N_ROWS, 2), np.uint32)
    store_arrays.create_array(group, "eaf_baseline", ArrayRole.PER_VARIANT,
                              data=rng.random(N_ROWS).astype(np.float32), component_chunk=2)
    store_arrays.create_array(group, "se_coefficients", ArrayRole.SE_COEFFICIENTS,
                              data=rng.random((N_ANALYSES, 3)))
    with streamed_tables(path / "data.zarr", _TABLES) as tables:
        for table in tables.values():
            keys = np.flatnonzero(rng.random(N_ROWS * N_ANALYSES) < 0.6)
            table.add(keys, rng.random(len(keys)).astype(np.float32))
    return zarr.open_group(str(path / "data.zarr"), mode="r"), encoding


@pytest.mark.parametrize("n_workers", [1, 3])
def test_a_grid_keeps_the_codes_of_its_observed_cells_and_nothing_of_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_workers: int,
) -> None:
    """Against a cell-by-cell reading: planes, `n`, and each exact-value table under its new
    keys, whatever the bands and the steps they are read by."""
    _tiny_dense_shards(monkeypatch)
    monkeypatch.setattr("opengwasdb.completion.extract_dense._STEP_CHUNKS", 3)
    source, target = tmp_path / "source", tmp_path / "target"
    target.mkdir()
    src, encoding = _completed_grid(source, np.random.default_rng(3))
    observed = (src["z"][:] != np.iinfo(np.int16).min) & (src["r2_pred"][:] == 255)
    kept = np.flatnonzero(observed.any(axis=1))
    assert 0 < len(kept) < N_ROWS and kept[0] > 0, "fixture: rows leave, the first of them"
    found = observed_rows(source, encoding, n_workers)
    np.testing.assert_array_equal(found.rows.kept, kept)
    np.testing.assert_array_equal(found.cells, observed.sum(axis=0))
    write_observed_grid(source, target, encoding, found, n_workers)
    out = zarr.open_group(str(target / "data.zarr"), mode="r")
    masks = {"z": observed, "se": observed, "eaf": observed, "n": observed[:, [1, 3]]}
    for name, mask in masks.items():
        want = np.where(mask, src[name][:], src[name].fill_value)[kept]
        np.testing.assert_array_equal(out[name][:], want, err_msg=name)
    np.testing.assert_array_equal(out["eaf_baseline"][:], src["eaf_baseline"][:][kept])
    np.testing.assert_array_equal(out["se_coefficients"][:], src["se_coefficients"][:])
    for name, kind in _TABLES.items():
        old = {divmod(int(k), N_ANALYSES): float(v) for k, v in zip(
            src[name][:], src[kind.value_name][:], strict=True)}
        assert any(not observed[cell] for cell in old), "fixture: a fill's exact value"
        want = {(int(np.searchsorted(kept, r)), c): v
                for (r, c), v in old.items() if observed[r, c]}
        new = {divmod(int(k), N_ANALYSES): float(v) for k, v in zip(
            out[name][:], out[kind.value_name][:], strict=True)}
        assert want and new == want, name
        assert (np.diff(out[name][:]) > 0).all()
    assert set(out.array_keys()) == set(src.array_keys()) - {"r2_pred"}


def test_a_z_plane_with_no_missing_code_is_refused(tmp_path: Path) -> None:
    """A NaN equals nothing, so a floating Z would read every missing cell as observed."""
    _, encoding = _completed_grid(tmp_path, np.random.default_rng(3))
    with pytest.raises(ExtractionError, match="float16"):
        observed_rows(tmp_path, replace(encoding, z=ZEncoding("float16")), 1)


def test_a_fill_left_missing_for_its_se_is_not_the_sources(
    releases: World, tmp_path: Path,
) -> None:
    """The count a completed release records is its source's plus the fills it left out: the
    observed view records the source's."""
    completed = tmp_path / "completed"
    shutil.copytree(releases["dense"]["completed"], completed)
    manifest = json.loads((completed / "manifest.json").read_text())
    manifest["provenance"]["completion"]["se_out_of_range"]["imputed"][0] += 2
    (completed / "manifest.json").write_text(json.dumps(manifest))
    records = read_analysis_records(completed / "analyses.tsv")
    first = int(records[0].n_missing_se_out_of_range)
    write_analyses_tsv(completed, [
        replace(records[0], n_missing_se_out_of_range=str(first + 2)), *records[1:]])
    inputs = releases["inputs"]
    extract_observed(completed, tmp_path / "out", byte_genome=inputs.genome, dbsnp=inputs.dbsnp)
    assert _analyses(tmp_path / "out") == _analyses(releases["dense"]["observed"])


def _edited(releases: World, tmp_path: Path, edit: Callable[[Any], None]) -> Path:
    path = tmp_path / "edited"
    shutil.copytree(releases["dense"]["completed"], path)
    edit(zarr.open_group(str(path / "data.zarr"), mode="a"))
    return path


def test_what_has_no_observed_view_is_refused_and_nothing_is_written(
    releases: World, tmp_path: Path,
) -> None:
    def unknown(group: Any) -> None:
        group.create_array("surprise", shape=(1,), dtype="int8")

    inputs, dst = releases["inputs"], tmp_path / "out"
    unknown_array = _edited(releases, tmp_path, unknown)
    cases = [
        (releases["dense"]["observed"], dst, "observed view already"),
        (unknown_array, dst, "surprise"),
        (releases["dense"]["completed"], releases["dense"]["observed"], "never writes over"),
        (releases["dense"]["completed"], releases["dense"]["completed"] / "in", "lies in"),
    ]
    for source, to, message in cases:
        with pytest.raises(ExtractionError, match=message):
            extract_observed(source, to, byte_genome=inputs.genome, dbsnp=inputs.dbsnp)
    assert not dst.exists()
    assert not list(tmp_path.glob(".out*"))


def test_the_command_reports_what_it_wrote(releases: World, tmp_path: Path) -> None:
    inputs, out = releases["inputs"], tmp_path / "out"
    done = CliRunner().invoke(app, [
        "extract-observed", str(releases["hybrid"]["completed"]), str(out), "--byte-genome",
        str(inputs.genome), "--dbsnp", str(inputs.dbsnp), "--release-id", "again",
        "--n-workers", "1",
    ])
    assert done.exit_code == 0, (done.output, done.exception)
    said = json.loads(done.stdout[done.stdout.index("{"):])
    assert said["release_id"] == "again"
    assert said["n_observed_dense"] + said["n_overflow"] == len(_cells(out))
