"""Compare the keys and ALT-signed values of native CPRA completion outputs."""

from __future__ import annotations

import shutil
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
from test_check_observed_view import _assert_refused, _run, _verdict

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.layouts.dense.complete import complete_dense_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.codec import StoreDecoder
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp
from tests.test_cpra_builds import build_study
from tests.test_cpra_completion import (
    _cells,
    _different_genome,
    _project_on_the_first_eigenvector,
    write_panel,
)

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


@pytest.fixture(scope="module")
def cpra_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    work = tmp_path_factory.mktemp("cpra-observed-view")
    observed = build_study(work / "observed", primary_genome(work / "grch38.bytes"))
    panel = write_panel(work / "panel")
    completed = work / "completed.opengwasdb"
    complete_dense_store(
        observed, completed, PanelSource(panel, "EUR"), CompletionOptions(min_cor=0),
        byte_genome=work / "grch38.bytes", dbsnp=study_dbsnp(work / "grch38.bytes"),
    )
    return observed, completed


def test_a_native_cpra_completion_passes_the_observed_view_cli(tmp_path, cpra_pair):
    observed, completed = cpra_pair
    before, after = _cells(observed), _cells(completed)
    assert before["1:100011:C:T"][1] == -2.0  # ALT is opposite the panel's effect allele.
    assert after["1:100011:C:T"] == before["1:100011:C:T"]
    assert open_store(completed).manifest.format_version == "0.4.0"
    out = tmp_path / "verdict.json"
    result = _run(observed, completed, out)
    assert result.exit_code == 0, result.output
    verdict = _verdict(result, out)
    assert verdict["passed"] and verdict["totals"]["parent_observed"] == len(before)
    assert verdict["axis"]["parent_rows_unmapped"] == 0
    assert verdict["totals"]["inserted_rows"] > 0


def test_observed_view_refuses_different_byte_genomes_even_with_equal_cells(tmp_path, cpra_pair):
    observed, completed = cpra_pair
    other = build_study(tmp_path / "other", _different_genome(tmp_path / "other.bytes"))
    assert _cells(observed) == _cells(other)
    before = open_store(other).cpra_normal_form
    after = open_store(completed).cpra_normal_form
    assert before.sequence is not None and after.sequence is not None
    assert before.sequence.digest != after.sequence.digest
    out = tmp_path / "verdict.json"
    _assert_refused(_run(other, completed, out), out, "cannot join release")


def test_observed_view_refuses_an_unreadable_cpra_index(tmp_path, cpra_pair):
    """A completed release whose CPRA index is missing."""
    observed, completed = cpra_pair
    changed = copytree(completed, tmp_path / "changed.opengwasdb")
    index = changed / "variant_cpra_keys.npy"
    assert index.is_file()
    index.unlink()
    out = tmp_path / "verdict.json"
    _assert_refused(_run(observed, changed, out), out, "CPRA sidecar")


# ── #560: a 0.4.0 target carries r2_pred, and the check judges it (spec §20.4) ──


@pytest.fixture(scope="module")
def scored_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """The study completed so that two cells are imputed (the fit projected on the block's
    first eigenvector, as `test_cpra_completion` does), each carrying a score code."""
    work = tmp_path_factory.mktemp("cpra-observed-view-scored")
    observed = build_study(work / "observed", primary_genome(work / "grch38.bytes"))
    panel = write_panel(work / "panel")
    completed = work / "completed.opengwasdb"
    with pytest.MonkeyPatch.context() as patch:
        _project_on_the_first_eigenvector(patch)
        complete_dense_store(
            observed, completed, PanelSource(panel, "EUR"), CompletionOptions(min_cor=0),
            byte_genome=work / "grch38.bytes", dbsnp=study_dbsnp(work / "grch38.bytes"),
        )
    assert (np.asarray(open_store(completed).arrays(mode="r")["r2_pred"][...]) != R2_NONE).any()
    return observed, completed


def _totals(tmp_path: Path, observed: Path, target: Path) -> dict[str, int]:
    out = tmp_path / "verdict.json"
    result = _run(observed, target, out)
    assert result.exit_code == 1, result.output  # a failed check, not a refusal
    return dict(_verdict(result, out)["totals"])


def _edited(tmp_path: Path, completed: Path, edit) -> Path:
    """A copy of the completed release whose `r2_pred` plane `edit` changes in place."""
    changed = copytree(completed, tmp_path / "edited.opengwasdb")
    plane = open_store(changed).arrays(mode="r+")["r2_pred"]
    codes = np.asarray(plane[...])
    edit(codes, np.asarray(open_store(changed).arrays(mode="r")["z"][...]))
    plane[...] = codes
    return changed


def _missing(store: Path, z: np.ndarray) -> np.ndarray:
    """Which stored z cells are missing, as the release's own codec says (spec §15)."""
    return StoreDecoder(open_store(store).manifest.encoding).missing_mask(z)


def test_an_observed_cell_carrying_a_score_fails_the_observed_view(tmp_path, cpra_pair):
    observed, completed = cpra_pair

    def score_an_observed_cell(codes: np.ndarray, z: np.ndarray) -> None:
        row, col = np.argwhere((codes == R2_NONE) & ~_missing(completed, z))[0]
        codes[row, col] = 100

    totals = _totals(tmp_path, observed, _edited(tmp_path, completed, score_an_observed_cell))
    assert totals["observed_marked_imputed"] >= 1
    assert totals["imputed_mask_invalid"] == 0


def test_a_code_of_zero_or_a_score_on_a_missing_cell_is_an_invalid_mask(tmp_path, scored_pair):
    observed, completed = scored_pair

    def zero(codes: np.ndarray, z: np.ndarray) -> None:
        row, col = np.argwhere(codes != R2_NONE)[0]
        codes[row, col] = 0

    assert _totals(tmp_path, observed, _edited(tmp_path, completed, zero))[
        "imputed_mask_invalid"
    ] == 1
    shutil.rmtree(tmp_path / "edited.opengwasdb")

    def score_a_missing_cell(codes: np.ndarray, z: np.ndarray) -> None:
        row, col = np.argwhere((codes == R2_NONE) & _missing(completed, z))[0]
        codes[row, col] = 100

    assert _totals(tmp_path, observed, _edited(tmp_path, completed, score_a_missing_cell))[
        "imputed_mask_invalid"
    ] >= 1


def test_a_0_4_0_target_carrying_imputed_is_refused_by_the_observed_view(tmp_path, scored_pair):
    from opengwasdb.store import arrays as store_arrays

    observed, completed = scored_pair
    changed = copytree(completed, tmp_path / "flags.opengwasdb")
    root = open_store(changed).arrays(mode="r+")
    flags = (np.asarray(root["r2_pred"][...]) != R2_NONE).astype("uint8")
    del root["r2_pred"]
    store_arrays.create_array(
        root, "imputed", store_arrays.ArrayRole.DENSE_IMPUTED_MASK, data=flags
    )
    out = tmp_path / "verdict.json"
    _assert_refused(_run(observed, changed, out), out, "'imputed' mask; 0.4.0 stores 'r2_pred'")

    # The score plane is judged as stored, before a reader narrows it: an int16 plane
    # holding 511 at an observed cell would read as 255, a code it does not hold.
    changed = copytree(completed, tmp_path / "int16.opengwasdb")
    root = open_store(changed).arrays(mode="r+")
    codes = np.asarray(root["r2_pred"][...]).astype(np.int16)
    codes[tuple(np.argwhere(codes == R2_NONE)[0])] = 511
    store_arrays.create_array(
        root, "r2_pred", store_arrays.ArrayRole.DENSE_IMPUTED_MASK, data=codes,
        dtype=np.int16, fill_value=255, overwrite=True,
    )
    _assert_refused(_run(observed, changed, out), out, "r2_pred is int16, not uint8")
