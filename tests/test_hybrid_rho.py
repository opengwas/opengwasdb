"""The Rho Matrix of a Hybrid release's Dense Component (#496).

`build-dense-rho` takes the Hybrid release and builds the matrix in its Dense Component,
`dense/data.zarr/rho`, over the component's Analyses; it refuses the Dense Component by
the release's name, however the path names it. An Analysis with no observed association
in the Dense Component -- an Overflow-only Analysis -- has no Rho: the matrix records
exactly which they are, and the Store Reader refuses a Rho query naming one rather than
answer NaN.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr
from completion_state import declare_reference_completed
from overflow_only_hybrid import (
    ANALYSES,
    OVERFLOW_ONLY,
    RHO_OPTIONS,
    UNTHINNED_ONLY,
    overflow_only_hybrid,
)
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.dense.rho import (
    RhoBuildPathError,
    build_dense_rho,
)
from opengwasdb.query import query_store
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.planes import DenseZPlane
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.rho import OVERFLOW_ONLY_ATTR
from opengwasdb.validation import validate_store

OVERFLOW_ONLY_INDEX = ANALYSES.index(OVERFLOW_ONLY)
UNTHINNED_ONLY_INDEX = ANALYSES.index(UNTHINNED_ONLY)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The release as built, never written to: copy it to change it."""
    return overflow_only_hybrid(tmp_path_factory.mktemp("overflow-only-hybrid"))



@pytest.fixture
def hybrid(built: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(built, tmp_path / "hybrid.opengwasdb"))



@pytest.fixture(scope="module")
def rho_built(built: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The release with its Dense Component's Rho Matrix built, never written to."""
    release = Path(shutil.copytree(built, tmp_path_factory.mktemp("rho") / "h.opengwasdb"))
    build_dense_rho(release, **RHO_OPTIONS, n_workers=1)
    return release



@pytest.fixture
def with_rho(rho_built: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(rho_built, tmp_path / "hybrid.opengwasdb"))



def _rho_group(release: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(release / "dense" / "data.zarr" / "rho", mode=mode)



def _record(release: Path, overflow_only: list) -> None:
    _rho_group(release, "r+").attrs[OVERFLOW_ONLY_ATTR] = overflow_only



def test_a_ragged_release_is_refused(range_releases: dict[str, Path], tmp_path: Path):
    ragged = Path(shutil.copytree(range_releases["ragged"], tmp_path / "ragged"))
    with pytest.raises(RhoBuildPathError, match="Ragged"):
        build_dense_rho(ragged, n_workers=1)
    assert not (ragged / "data.zarr" / "rho").exists()



def test_the_cli_takes_the_hybrid_and_refuses_its_dense_component(hybrid: Path):
    options = [
        "--window-bp", str(RHO_OPTIONS["window_bp"]),
        "--z-thresh", str(RHO_OPTIONS["z_thresh"]),
        "--min-nulls", str(RHO_OPTIONS["min_nulls"]),
    ]
    runner = CliRunner()
    refused = runner.invoke(app, ["build-dense-rho", str(hybrid / "dense"), *options])
    assert refused.exit_code == 1
    assert f"build-dense-rho {hybrid.resolve()}" in refused.output
    assert not (hybrid / "dense" / "data.zarr" / "rho").exists()

    done = runner.invoke(app, ["build-dense-rho", str(hybrid), *options])
    assert done.exit_code == 0, done.output
    assert (hybrid / "dense" / "data.zarr" / "rho").is_dir()



def _complete_in_name(release: Path, imputed_columns: list[int] | None) -> None:
    """Declare the Dense Component Reference-Completed; with `imputed_columns`, give it
    an imputed mask flagging every observed cell of those Analyses imputed."""
    declare_reference_completed(release / "dense")
    if imputed_columns is None:
        return
    component = open_store(release).dense_component()
    z = DenseZPlane.open(component.arrays(), component.manifest.encoding)
    grid = z.band(0, z.shape[0])
    mask = np.zeros(grid.shape, dtype=np.uint8)
    mask[:, imputed_columns] = np.isfinite(grid[:, imputed_columns])
    root = store_arrays.open_group_for_write(release / "dense" / "data.zarr", "a")
    store_arrays.create_array(
        root, "imputed", ArrayRole.DENSE_IMPUTED_MASK, data=mask,
        compressor=store_arrays.compressor(),
    )



def test_a_completed_component_without_its_mask_is_refused(hybrid: Path):
    """Read without its imputed mask, every imputed Z would pass for observed."""
    _complete_in_name(hybrid, None)
    with pytest.raises(ValueError, match="imputed mask"):
        build_dense_rho(hybrid, **RHO_OPTIONS, n_workers=1)
    assert not (hybrid / "dense" / "data.zarr" / "rho").exists()



def test_imputed_z_is_never_observed(hybrid: Path):
    """An Analysis whose every Dense cell is imputed has no observed association there:
    it is Overflow-only, and has no null support with anyone."""
    _complete_in_name(hybrid, [0])
    build_dense_rho(hybrid, **RHO_OPTIONS, n_workers=1)
    group = _rho_group(hybrid)
    assert group.attrs[OVERFLOW_ONLY_ATTR] == [0, OVERFLOW_ONLY_INDEX]
    assert (group["n_null"][:] == 0).all()



def test_validation_requires_exactly_the_overflow_only_analyses(with_rho: Path):
    """Membership is a fact of the Dense Component -- no observed association there --
    not of null support: `trait_d` has none and is Dense, so a record listing it
    beside `trait_c` fails, as one that left `trait_c` out (letting a query answer
    NaN for it) would."""
    _record(with_rho, [OVERFLOW_ONLY_INDEX, UNTHINNED_ONLY_INDEX])
    assert validate_store(with_rho).failed() == {"rho.overflow_only"}



def test_a_malformed_record_is_refused_not_coerced(with_rho: Path):
    """A boolean is not an Analysis index, though Python would count `True` as 1."""
    _record(with_rho, [True, 2])
    query = query_store(with_rho)
    try:
        with pytest.raises(ValueError, match=OVERFLOW_ONLY_ATTR):
            query.rho_row("trait_a")
    finally:
        query.close()
    assert "rho.overflow_only" in validate_store(with_rho).failed()



def test_the_existing_rho_rules_judge_the_dense_components_matrix(with_rho: Path):
    """Not skipped, and not passed for want of a target: none of them skips the Dense
    Component, and an out-of-range rho there fails `rho.values`."""
    clean = validate_store(with_rho)
    assert clean.ok, clean.errors
    assert not [f for f in clean.skips if f.rule.startswith("rho.")]

    group = _rho_group(with_rho, "r+")
    rho = group["rho"][:]
    rho[0] = 1.5
    group["rho"][:] = rho
    report = validate_store(with_rho)
    assert report.failed() == {"rho.values"}, report.errors
    assert [f.target for f in report.of("rho.values")] == ["dense/data.zarr"], report.errors


@pytest.mark.parametrize("window_bp", [RHO_OPTIONS["window_bp"], 10**9])
def test_the_component_thins_the_shared_sidecar_at_its_rows(
    hybrid: Path, monkeypatch: pytest.MonkeyPatch, window_bp: int
):
    """From format 0.3.0 the component's rows are placed by the shared axis's position
    sidecar at their shared rows (`dense_to_shared`), never by the axis's records (#599
    post: OGS-00011's 24.4 million spent 300 s and 12 GiB), and thinning keeps the rows
    that thinning the records keeps. Off-panel variants interleave the panel's, so a
    panel row read as a shared row places it wrongly; a window wider than a chromosome
    keeps one row a chromosome, so only the chromosomes tell the windows apart."""
    from contextlib import closing

    from opengwasdb.layouts.dense.rho import select_thinned_variants
    from opengwasdb.store_reader.panel_axis import PanelVariantAxis

    release = open_store(hybrid / "dense")
    with closing(release.variant_axis(aliases=False)) as axis:
        assert isinstance(axis, PanelVariantAxis), "fixture: a component on the shared axis"
        rows = np.asarray(axis.dense_to_shared)
        assert not np.array_equal(rows, np.arange(rows.size)), "fixture: off-panel rows"
        records = axis.all()
    expected = select_thinned_variants(
        np.array([r.chromosome for r in records]),
        np.array([r.position for r in records], dtype=np.int64), window_bp)
    assert 1 < len(expected) < len(records), "fixture: thinning drops rows"
    assert len({records[i].chromosome for i in expected}) == 2, "fixture: both chromosomes"

    def built(self: object) -> object:
        raise AssertionError("the Variant Axis's records were built")

    monkeypatch.setattr(PanelVariantAxis, "records", built)
    monkeypatch.setattr(PanelVariantAxis, "all", built)
    build_dense_rho(hybrid, **{**RHO_OPTIONS, "window_bp": window_bp}, n_workers=1)
    assert _rho_group(hybrid)["variant_index"][:].tolist() == expected.tolist()
