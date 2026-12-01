"""Compare the keys and ALT-signed values of native CPRA completion outputs."""

from __future__ import annotations

from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
from test_check_observed_view import _assert_refused, _patch, _run, _verdict

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.dense.complete import complete_dense_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.planes import DenseZPlane
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp
from tests.test_cpra_builds import build_study
from tests.test_cpra_completion import _cells, _different_genome, write_panel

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


def test_observed_view_fails_on_a_changed_alt_signed_cell(tmp_path, cpra_pair):
    observed, completed = cpra_pair
    changed = copytree(completed, tmp_path / "changed.opengwasdb")
    cpra = "1:100011:C:T"
    assert _cells(changed)[cpra][1] == _cells(observed)[cpra][1] == -2.0
    axis = open_store(changed).variant_axis(aliases=False)
    try:
        row = axis.index_of(cpra)
    finally:
        axis.close()
    assert row is not None
    _patch(changed, DenseZPlane, np.array([row]), np.array([0]), np.array([2.0], np.float32))
    assert _cells(changed)[cpra][1] == 2.0
    out = tmp_path / "verdict.json"
    result = _run(observed, changed, out)
    assert result.exit_code == 1, result.output
    verdict = _verdict(result, out)
    assert verdict["passed"] is False
    assert verdict["totals"]["z_mismatch"] == 1
    assert verdict["failures"] == ["z_mismatch"]


@pytest.mark.parametrize("corrupt", [False, True])
def test_observed_view_refuses_an_unreadable_cpra_index(tmp_path, cpra_pair, corrupt):
    observed, completed = cpra_pair
    changed = copytree(completed, tmp_path / "changed.opengwasdb")
    index = changed / "variant_cpra_keys.npy"
    assert index.is_file()
    if corrupt:
        index.write_bytes(b"broken NumPy index")
    else:
        index.unlink()
    out = tmp_path / "verdict.json"
    _assert_refused(_run(observed, changed, out), out, "CPRA sidecar")
