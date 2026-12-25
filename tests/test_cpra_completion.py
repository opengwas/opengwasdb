"""Reference Completion of a 0.4.0 source writes 0.4.0 (#517; store-format §2, §13 "Completing
a 0.4.0 release", §21.4).

The builders' study (`tests/test_cpra_builds.py`, on the genome `tests/cpra_genome.py`
describes) is built at 0.4.0 and completed against a one-block panel worked by hand. The fit is
replaced by a projection on the block's first eigenvector, so every imputed value below is
arithmetic on the panel, never what the completion computed:

- The block's LD is all ones, so its one eigenvector is ``s / sqrt(6)``, ``s`` each row's sign
  once it is placed for ALT: ``-1`` for a row whose `EA` is its CPRA's REF (negated), ``+1``
  otherwise. Projecting the observed z on it imputes ``s_i * sum(s_j z_j) / n_observed``.
- Analysis ``a`` observes three panel rows: ``1:100003:T:C`` (z 5, `EA` C = ALT, s +1),
  ``1:100011:C:T`` (z -2, `EA` C = REF, s -1) and the deletion the panel spells
  ``1:100005:A:AA`` with REF ``AA``, which is the source's ``1:100004:CA:C`` (z 2, `EA` A = ALT,
  s +1). So ``sum(s_j z_j) / 3 = (5 + 2 + 2) / 3 = 3``.
- It imputes ``1:100016:A:G`` (`EA` A = REF at 100016, s -1): z = -3, its EAF the complement of
  the panel's 0.2, 0.8; and ``1:100021:A:G`` (`EA` G = ALT): z = +3, EAF 0.2.
- Unflipped, ``1:100011:C:T`` would add -2, not +2, and every imputed |z| would be 5/3.
- Every panel frequency here is 0.2 or 0.8, so ``2 p (1 - p) = 0.32`` throughout and the
  scalar-N SE is the median observed SE, 0.1. The fill carries the score ``r`` the panel gives
  a perfectly tagged target (``_R2_CODE``, 1 minus the panel's shrinkage, as a code), and its
  stored SE is that SE over ``sqrt(r)`` and its Z the projection times ``sqrt(r)`` (ADR 0116).
- ``1:100022:A:G`` has neither allele the genome's base (C): no CPRA, counted
  ``allele_not_reference`` (owner's ruling, 28 Nov 2026), never complemented.
"""

from __future__ import annotations

import errno
import json
import os
import resource
import shutil
import threading
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.genome import ByteGenome
from ogquery.release import open_release

from opengwasdb.completion.checkpoint import (
    CPRA_CHECKPOINT_FORMAT,
    LARGEST_N_KEY,
    PREPARED_PANEL_DIR,
    SAMPLE_SIZES_KEY,
    checkpoint_dir_for,
)
from opengwasdb.completion.genome import (
    ByteGenomeNotTheSources,
    ByteGenomeRequired,
    OlderSourceRefused,
)
from opengwasdb.completion.ld_panel import (
    PanelSampleCountMissing,
    PanelSource,
    load_block,
    load_ld_eigenvectors,
    panel_digest,
    panel_input_files,
)
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.completion.r2_score import ReferenceNMissing
from opengwasdb.encoding.r2_pred import R2_NONE
from opengwasdb.layouts.dense import complete as complete_module
from opengwasdb.layouts.dense.complete import complete_dense_store, resume_dense_completion
from opengwasdb.model.ld_panel_files import (
    PanelInputChanged,
    PanelInputUnavailable,
    bound_panel_inputs,
    scan_panel_inputs,
)
from opengwasdb.store.observed_maf_floor import (
    FLOORS_KEY,
    ObservedMafFloorMissing,
)
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.validation.validate import validate_store
from tests.cpra_stores import (
    analyses_column,
    set_analyses_cells,
    without_observed_floors,
    zarr_values,
)
from tests.dbsnp_writer_fixtures import primary_genome, study_dbsnp
from tests.ld_blocks import compress_indel_reference
from tests.test_cpra_builds import _EXPECTED, _GRCH38_ROWS, _HG19_ROWS, build_study
from tests.test_validation_cpra import _wrong_ref, messages

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

#: The panel block: (SNP, BP, EA, EAF, REF), the REF cell empty where the block declares none.
_PANEL = [
    ("1:100003:C:T", 100_003, "C", 0.8, ""),  # genome T: CPRA 1:100003:T:C, EA = ALT
    ("1:100005:A:AA", 100_005, "A", 0.2, "AA"),  # the source's 1:100004:CA:C, EA = ALT
    ("1:100011:C:T", 100_011, "C", 0.8, ""),  # genome C: EA = REF, flipped
    ("1:100016:A:G", 100_016, "A", 0.2, ""),  # genome A: EA = REF, flipped; imputed
    ("1:100021:A:G", 100_021, "G", 0.2, ""),  # genome A: EA = ALT; imputed
    ("1:100022:A:G", 100_022, "A", 0.2, ""),  # genome C: neither allele, no CPRA
]


def _floored_rows() -> list[tuple[str, int, str, float | str, str]]:
    """`_PANEL` with `1:100021:A:G` at ALT frequency 0.05, below Analysis a's observed MAF
    floor of 0.1 (#565)."""
    return [
        (snp, bp, ea, 0.05 if bp == 100_021 else eaf, reference)
        for snp, bp, ea, eaf, reference in _PANEL
    ]
_BLOCK = "100003-100022"

#: Each imputed cell of Analysis a, (z, SE, EAF), worked in the module docstring.
#: The r2_pred code each fill carries: the panel's 5 variants shrink a perfect score by 2/sqrt(n).
_R2_CODE = 233
_R = _R2_CODE / 254
_IMPUTED = {
    "1:100016:A:G": (-3.0 * _R**0.5, 0.1 / _R**0.5, 0.8),
    "1:100021:A:G": (3.0 * _R**0.5, 0.1 / _R**0.5, 0.2),
}
#: The source's cells, which completion carries unchanged, worked in `test_cpra_builds`.
_OBSERVED = _EXPECTED


def write_panel(root: Path) -> Path:
    _write_panel_block(root, _BLOCK, _PANEL)
    return root


#: The sample count each block of `_write_panel_block` records, as a panel keyed on read does.
PANEL_N = 1000


def _write_panel_block(
    root: Path, name: str, rows: list[tuple[str, int, str, float | str, str]],
    *, with_ref: bool = True, n_individuals: int | None = PANEL_N,
) -> None:
    """A block of a panel keyed on read: its table, its eigendecomposition and, unless
    ``n_individuals`` is None, its provenance recording the block's sample count."""
    block_dir = root / "EUR" / "1"
    block_dir.mkdir(parents=True, exist_ok=True)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP" + ("\tREF" if with_ref else "")]
    for snp, bp, ea, eaf, ref in rows:
        a, b = snp.split(":")[2:]
        line = f"1\t{snp}\t{b if ea == a else a}\t{ea}\t{eaf}\t{bp}"
        lines.append(line + (f"\t{ref}" if with_ref else ""))
    (block_dir / f"{name}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    values, vectors = np.linalg.eigh(np.ones((len(rows), len(rows))))
    np.savez_compressed(
        block_dir / f"{name}.ldeig", values=values[::-1], vectors=vectors[:, ::-1]
    )
    if n_individuals is not None:
        (block_dir / f"{name}.provenance.json").write_text(
            json.dumps({"n_individuals": n_individuals}), encoding="utf-8"
        )


def _project_on_the_first_eigenvector(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fit, replaced by the projection the module docstring works by hand, and the
    fit's gate with it: the projection fits from one observed tag, where the polynomial
    rescale needs `impute.min_observed_points`."""
    from opengwasdb.completion import block

    def fit(z, eigenvectors, eigenvalues, *, min_cor, sample_weight=None):
        v = eigenvectors[:, 0]
        seen = np.isfinite(z)
        return v * (v[seen] @ z[seen]) / (v[seen] @ v[seen]), 0.9

    monkeypatch.setattr(block, "impute_z_block", fit)
    monkeypatch.setattr(block, "min_observed_points", lambda: 1)


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return primary_genome(tmp_path_factory.mktemp("genome") / "grch38.bytes")


@pytest.fixture(scope="module")
def source(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_study(tmp_path_factory.mktemp("study"), genome)


@pytest.fixture
def panel(tmp_path: Path) -> Path:
    return write_panel(tmp_path / "panel")


def _complete(source: Path, dst: Path, panel: Path, genome: Path | None, **kw: Any) -> Any:
    sequence = _manifest(source)["provenance"].get("reference_sequence")
    table = None if sequence is None else study_dbsnp(Path(sequence["path"]))
    return complete_dense_store(
        source, dst, PanelSource(str(panel), "EUR"), byte_genome=genome, dbsnp=table, **kw
    )


@pytest.fixture
def completed(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    _project_on_the_first_eigenvector(monkeypatch)
    _complete(source, tmp_path / "completed.opengwasdb", panel, genome)
    return tmp_path / "completed.opengwasdb"


def _cells(store: Path) -> dict[str, tuple[str, float, float, float, int]]:
    """Every (CPRA, Analysis) cell the release holds, read through ogquery's 0.4.0 reader, with
    its imputed flag from the release's mask."""
    release = open_release(store)
    axis = release.variant_axis(aliases=False)
    assert axis.keys_are_cpra
    rows = np.arange(axis.n_variants, dtype=np.int64)
    cpras = list(axis.identity_by_indices(rows, expect_space=axis.index_space)["cpra"])
    root = open_store(store).arrays(mode="r")
    if "r2_pred" in root:
        imputed = (root["r2_pred"][:] != R2_NONE).astype("u1")
    else:
        imputed = root["imputed"][:] if "imputed" in root else np.zeros((len(cpras), 2), "u1")
    out: dict[str, tuple[str, float, float, float, int]] = {}
    with release.query() as q:
        ids = [row["analysis_id"] for row in q.analyses_table().values()]
        found = q.lookup(cpras, ids)
        for k in range(found.count):
            row, analysis = int(found["variant_index"][k]), int(found["analysis_index"][k])
            assert cpras[row] not in out, f"{cpras[row]} has one cell in this study"
            out[cpras[row]] = (
                ids[analysis], float(found["z"][k]), float(found["se"][k]),
                float(found["eaf"][k]), int(imputed[row, analysis]),
            )
    return out


def _manifest(store: Path) -> dict[str, Any]:
    return dict(json.loads((store / "manifest.json").read_text(encoding="utf-8")))


def test_a_0_4_0_source_completes_to_0_4_0_with_alt_signed_values(completed: Path) -> None:
    cells = _cells(completed)
    assert sorted(cells) == sorted([*_OBSERVED, *_IMPUTED])
    for cpra, (z, se, eaf) in _IMPUTED.items():
        analysis, got_z, got_se, got_eaf, flag = cells[cpra]
        assert (analysis, flag) == ("a", 1), cpra
        assert got_z == pytest.approx(z, abs=2e-3), cpra
        assert got_se == pytest.approx(se, abs=1e-3), cpra
        assert got_eaf == pytest.approx(eaf, abs=1e-3), cpra
    for cpra, (analysis, z, eaf) in _OBSERVED.items():
        assert cells[cpra][0] == analysis and cells[cpra][4] == 0, cpra
        assert cells[cpra][1] == pytest.approx(z, abs=1e-3), cpra
        assert cells[cpra][3] == pytest.approx(eaf, abs=1e-3), cpra


def analyses_rows(store: Path) -> dict[str, dict[str, str]]:
    """Each Analysis's `analyses.tsv` row, by `analysis_id`."""
    return {row["analysis_id"]: row for row in read_analyses(store / "analyses.tsv").rows}


def quality_rows(store: Path) -> dict[int, tuple[int, int, int]]:
    """Each Analysis's `completion_quality` row of the one block, as (imputed, missing,
    below floor)."""
    import sqlite3

    with closing(sqlite3.connect(store / "index.sqlite")) as db:
        return {
            int(a): (int(i), int(m), int(f)) for a, i, m, f in db.execute(
                "SELECT analysis_index, n_imputed, n_missing, n_below_floor "
                "FROM completion_quality"
            )
        }


def test_a_target_rarer_than_the_analysis_s_observed_floor_gets_no_fill(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Analysis a's rarest observed association is `1:100013:C:T` at EAF 0.1, so its floor
    is 0.1 (#565). With `1:100021:A:G` at panel ALT frequency 0.05 it is skipped: no cell,
    no score, counted apart from the missing; `1:100016:A:G`, at 0.2, is filled as before.
    Analysis b's floor is 0.4 (`3:100004:CA:C` at 0.6), above every target here, and it
    observes nothing on chromosome 1: its five targets are all below its floor."""
    _project_on_the_first_eigenvector(monkeypatch)
    panel = _floored_panel(tmp_path / "panel")
    dst = tmp_path / "floored.opengwasdb"
    result = _complete(source, dst, panel, genome)

    cells = _cells(dst)
    assert "1:100021:A:G" not in cells
    assert cells["1:100016:A:G"][4] == 1
    assert cells["1:100016:A:G"][1] == pytest.approx(_IMPUTED["1:100016:A:G"][0], abs=2e-3)
    row = list(_cpras_of(dst)).index("1:100021:A:G")
    data = _data(dst)
    assert (data["r2_pred"][row, :] == R2_NONE).all()

    records = analyses_rows(dst)
    floor_a = records["a"]["completion_observed_maf_floor"]
    assert float(floor_a) == pytest.approx(0.1, abs=1e-6) and repr(float(floor_a)) == floor_a
    assert float(records["b"]["completion_observed_maf_floor"]) == pytest.approx(0.4, abs=1e-6)
    assert {k: r["completion_n_below_floor_total"] for k, r in records.items()} == {
        "a": "1", "b": "5",
    }
    assert {k: r["completion_n_imputed_total"] for k, r in records.items()} == {
        "a": "1", "b": "0",
    }
    assert quality_rows(dst) == {0: (1, 0, 1), 1: (0, 0, 5)}
    assert result.n_below_floor == 6
    # A skipped target is not a failed imputation (#565 fix round 1): the six are skips.
    assert result.n_missing_imputation_failed == 0
    assert _manifest(dst)["provenance"]["completion"]["n_missing_imputation_failed"] == 0
    assert validate_store(dst, byte_genome=genome).ok

    # A record that counts the six skips as failures as well, the conflation the first
    # 0.4.0 writer made, holds more failures than the planes can (#565 fix round 1).
    manifest = _manifest(dst)
    manifest["provenance"]["completion"]["n_missing_imputation_failed"] = 6
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    verdict = validate_store(dst, byte_genome=genome)
    assert verdict.failed() == {"completion.failed_total"}, verdict.findings
    [finding] = messages(verdict, "completion.failed_total")
    assert "n_missing_imputation_failed=6" in finding and "6 of them skipped" in finding


def test_two_overlapping_blocks_count_a_target_both_skip_once(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocks `100003-100021` and `100016-100022` overlap past an endpoint, so both own
    `1:100016:A:G` and `1:100021:A:G`. Each block's `completion_quality` row counts its own
    attempts, so both rows count the skip at `1:100021:A:G`, at panel ALT frequency 0.05, below
    Analysis a's floor of 0.1; `analyses.tsv` and the summary count the cells the release
    leaves alone, so it is one skip there, as a cell two blocks fill is one imputed cell (§12).
    Analysis b skips its five targets, two of them twice."""
    _project_on_the_first_eigenvector(monkeypatch)
    rows = _floored_rows()
    panel = tmp_path / "panel"
    _write_panel_block(panel, "100003-100021", [row for row in rows if row[1] <= 100_021])
    _write_panel_block(panel, "100016-100022", [row for row in rows if row[1] >= 100_016])
    dst = tmp_path / "overlapping.opengwasdb"
    result = _complete(source, dst, panel, genome)

    attempts = _quality_by_block(dst)
    assert {key: below for key, (_imputed, _missing, below) in attempts.items()} == {
        (0, "1/100003-100021"): 1, (0, "1/100016-100022"): 1,
        (1, "1/100003-100021"): 5, (1, "1/100016-100022"): 2,
    }, "fixture: both blocks skip the shared targets"
    assert "1:100021:A:G" not in _cells(dst)
    assert {k: r["completion_n_below_floor_total"] for k, r in analyses_rows(dst).items()} == {
        "a": "1", "b": "5",
    }
    assert (result.n_below_floor, result.n_missing_imputation_failed) == (6, 0)
    assert validate_store(dst, byte_genome=genome).ok


def test_three_overlapping_blocks_count_a_target_all_skip_once(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ld panel` with user windows can give a CPRA three owning blocks (#565 fix round 2:
    the reviewer's three chr1 windows over real HGDP+1kGP genotypes shared 52). Each
    block's row counts its attempt at `1:100021:A:G`, below Analysis a's floor; the release
    leaves the one cell alone and `analyses.tsv` counts it once, after every block ran."""
    _project_on_the_first_eigenvector(monkeypatch)
    rows = _floored_rows()
    panel = tmp_path / "panel"
    for name, start in (("100003-100022", 100_003), ("100011-100022", 100_011),
                        ("100016-100022", 100_016)):
        _write_panel_block(panel, name, [row for row in rows if row[1] >= start])
    dst = tmp_path / "three.opengwasdb"
    result = _complete(source, dst, panel, genome)

    attempts = _quality_by_block(dst)
    skips = sum(below for (analysis, _), (_i, _m, below) in attempts.items() if analysis == 0)
    assert skips == 3, ("fixture: all three blocks skip the shared target", attempts)
    assert "1:100021:A:G" not in _cells(dst)
    assert analyses_rows(dst)["a"]["completion_n_below_floor_total"] == "1"
    assert result.n_missing_imputation_failed == 0
    assert validate_store(dst, byte_genome=genome).ok


def _quality_by_block(store: Path) -> dict[tuple[int, str], tuple[int, int, int]]:
    """Each `completion_quality` row by (Analysis, block), as (imputed, missing, below)."""
    import sqlite3

    with closing(sqlite3.connect(store / "index.sqlite")) as db:
        return {
            (int(a), str(b)): (int(i), int(m), int(f)) for a, b, i, m, f in db.execute(
                "SELECT analysis_index, block_id, n_imputed, n_missing, n_below_floor "
                "FROM completion_quality"
            )
        }


def test_validate_fails_an_imputed_cell_rarer_than_its_analysis_s_recorded_floor(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`completion.below_floor` (#565, §12.2): the panel frequency an imputed cell stores is
    the one the kernel floored it by, so a release whose fills ignored the floor its
    `analyses.tsv` records fails by name, and fails nothing else."""
    from opengwasdb.completion import block

    _project_on_the_first_eigenvector(monkeypatch)
    panel = _floored_panel(tmp_path / "panel")
    # A writer that ignores the floor: its gate passes every target, and the panel MAF it
    # records for each position it owns is no floor's concern.
    monkeypatch.setattr(block, "below_floor", lambda eaf, _floor: np.zeros(len(eaf), bool))
    monkeypatch.setattr(block, "panel_maf", lambda eaf: np.full(len(eaf), 0.5, np.float32))
    dst = tmp_path / "unfloored.opengwasdb"
    _complete(source, dst, panel, genome)
    assert _cells(dst)["1:100021:A:G"][4] == 1, "fixture: the unfloored writer fills it"
    assert float(analyses_rows(dst)["a"]["completion_observed_maf_floor"]) == pytest.approx(
        0.1, abs=1e-6
    )

    verdict = validate_store(dst, byte_genome=genome)
    assert verdict.failed() == {"completion.below_floor"}, verdict.findings
    [finding] = messages(verdict, "completion.below_floor")
    assert "analysis 'a' has 1 imputed cell(s)" in finding
    assert "completion_observed_maf_floor" in finding


@pytest.mark.parametrize(
    ("floor", "message"),
    [
        (None, "records no completion_observed_maf_floor"),
        ("0.7", "has completion_observed_maf_floor='0.7', which is not a frequency"),
        ("", "but a blank completion_observed_maf_floor, so none can be judged"),
    ],
)
def test_validate_fails_a_0_4_0_completion_whose_floor_it_cannot_read(
    completed: Path, genome: Path, floor: str | None, message: str
) -> None:
    """`completion.below_floor` judges no cell against a floor it cannot read: a 0.4.0
    completed release whose `analyses.tsv` records none, one that is no MAF, or a blank one
    for an Analysis with imputed cells (#565 fix round 1: blank is absence, which only an
    Analysis completion gave nothing may record), fails it, and fails nothing else."""
    assert analyses_rows(completed)["a"]["completion_n_imputed_total"] == "2", (
        "fixture: Analysis a has imputed cells"
    )
    set_analyses_cells(completed, "completion_observed_maf_floor", floor, only="a")
    verdict = validate_store(completed, byte_genome=genome)
    assert verdict.failed() == {"completion.below_floor"}, verdict.findings
    [finding] = messages(verdict, "completion.below_floor")
    assert message in finding


def _floored_panel(root: Path) -> Path:
    """The one-block panel of `_floored_rows`
    (`test_a_target_rarer_than_the_analysis_s_observed_floor_gets_no_fill`)."""
    _write_panel_block(root, _BLOCK, _floored_rows())
    return root


def counting(monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> list[int]:
    """Count the calls of ``module.name``, which still runs: a floor pre-pass (#568)."""
    calls: list[int] = []
    real = getattr(module, name)

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


def derivations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each call, by name, of the primitives every derivation of an observed MAF floor or a
    largest N runs, whichever pass runs it, before #599 and since: a grid band's frequencies
    (`FloorReader.add_grid`), a decoded sequence's (`FloorReader.add_observed`), and N codes
    (`largest_sample_size._sizes`) or decoded counts (`LargestSampleSizes.add`). A resume
    reads both from its checkpoint (#599), so it makes none of these calls; before #599 it
    made them again. In-process calls only: a forked band worker's are its own."""
    from opengwasdb.store import largest_sample_size, observed_maf_floor

    calls: list[str] = []
    for owner, name in ((observed_maf_floor.FloorReader, "add_grid"),
                        (observed_maf_floor.FloorReader, "add_observed"),
                        (largest_sample_size, "_sizes"),
                        (largest_sample_size.LargestSampleSizes, "add")):
        real = getattr(owner, name)

        def spy(*args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            calls.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(owner, name, spy)
    return calls


def floor_passes(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[bool]:
    """Each call of ``module.grid_observations``, which still runs, by whether it derived
    floors (#599): the one pass over a grid a 0.4.0 completion makes before its blocks."""
    calls: list[bool] = []
    real = module.grid_observations

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(bool(kwargs["floors"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "grid_observations", counted)
    return calls


def test_a_recorded_floor_completes_as_a_derived_one_without_the_pre_pass(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 0.4.0 build records each Analysis's Observed MAF Floor (#568), so a completion reads
    it and runs no pass over the grid's frequencies first; a source built before #568
    records none, and its completion derives the floors as #565 did. Both complete to the
    same skips, records and arrays. Each completed release records the floor it used as
    `completion_observed_maf_floor`, the source's, and drops `observed_maf_floor`, an
    Observed-Only release's record for its completion to read."""
    _project_on_the_first_eigenvector(monkeypatch)
    panel = _floored_panel(tmp_path / "panel")
    older = tmp_path / "older.opengwasdb"
    shutil.copytree(source, older)
    without_observed_floors(older)
    assert set(analyses_column(source, "observed_maf_floor")) == {"a", "b"}, "fixture"

    passes = floor_passes(monkeypatch, complete_module)
    recorded = _complete(source, tmp_path / "recorded.opengwasdb", panel, genome)
    assert passes == [False], "a completion of a source recording its floors read every frequency"
    derived = _complete(older, tmp_path / "derived.opengwasdb", panel, genome)
    assert passes == [False, True], "a source recording no floor derives them in its one pass"

    assert (recorded.n_below_floor, derived.n_below_floor) == (6, 6), "fixture: it skips"
    assert analyses_rows(tmp_path / "recorded.opengwasdb") == analyses_rows(
        tmp_path / "derived.opengwasdb"
    )
    assert quality_rows(tmp_path / "recorded.opengwasdb") == quality_rows(
        tmp_path / "derived.opengwasdb"
    )
    assert zarr_values(tmp_path / "recorded.opengwasdb") == zarr_values(
        tmp_path / "derived.opengwasdb"
    )
    assert analyses_column(
        tmp_path / "derived.opengwasdb", "completion_observed_maf_floor"
    ) == analyses_column(source, "observed_maf_floor")
    for store in ("recorded", "derived"):
        header = (tmp_path / f"{store}.opengwasdb" / "analyses.tsv").read_text().split("\n")[0]
        assert "observed_maf_floor" not in header.split("\t"), store
        verdict = validate_store(tmp_path / f"{store}.opengwasdb", byte_genome=genome)
        assert verdict.ok, verdict.findings


def test_a_completion_refuses_a_recorded_floor_that_is_no_frequency(
    source: Path, genome: Path, panel: Path, tmp_path: Path
) -> None:
    """A recorded floor the completion cannot read as a frequency is refused, by name, before
    any block runs; it is never read as no floor, or derived again in its place (#568)."""
    tampered = tmp_path / "tampered.opengwasdb"
    shutil.copytree(source, tampered)
    set_analyses_cells(tampered, "observed_maf_floor", "0.7", only="b")
    with pytest.raises(ValueError, match=r"Analysis b .*observed_maf_floor='0\.7'"):
        _complete(tampered, tmp_path / "out.opengwasdb", panel, genome)


@pytest.mark.parametrize(
    ("column", "floor", "message"),
    [
        ("observed_maf_floor", "0.2", "records observed_maf_floor=0.2, but"),
        ("observed_maf_floor", "", "records a blank observed_maf_floor, but"),
        ("observed_maf_floor", "0.7", "observed_maf_floor='0.7', which is not a frequency"),
    ],
)
def test_validate_fails_a_recorded_floor_unlike_the_stored_frequencies(
    source: Path, genome: Path, tmp_path: Path, column: str, floor: str, message: str
) -> None:
    """`analyses.observed_maf_floor` (#568, spec §20.0): an Analysis's recorded Observed MAF
    Floor is the minimum MAF of the frequencies its release stores. A release recording
    another floor, a blank where there are frequencies, or no frequency at all, fails it by
    name, and fails nothing else."""
    tampered = tmp_path / "tampered.opengwasdb"
    shutil.copytree(source, tampered)
    assert validate_store(tampered, byte_genome=genome).ok, "fixture"
    set_analyses_cells(tampered, column, floor, only="a")
    verdict = validate_store(tampered, byte_genome=genome)
    assert verdict.failed() == {"analyses.observed_maf_floor"}, verdict.findings
    [finding] = messages(verdict, "analyses.observed_maf_floor")
    assert "analysis 'a'" in finding and message in finding


def test_validate_fails_a_completed_release_whose_floor_its_observations_do_not_have(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completion trusts a recorded floor that is a frequency (#568): Analysis a's,
    0.10000002384185791, edited to 0.01, fills a target its observations do not reach and
    skips one fewer. The completed release it publishes records the floor it applied, and
    `analyses.observed_maf_floor` holds that to the release's own observed minimum, exactly
    for a Dense completion, which keeps its source's codes: it fails a by name, and nothing
    else. The untampered completion passes
    (`test_a_recorded_floor_completes_as_a_derived_one_without_the_pre_pass`)."""
    _project_on_the_first_eigenvector(monkeypatch)
    panel = _floored_panel(tmp_path / "panel")
    tampered = tmp_path / "tampered.opengwasdb"
    shutil.copytree(source, tampered)
    assert analyses_column(tampered, "observed_maf_floor")["a"] == "0.10000002384185791", (
        "fixture"
    )
    set_analyses_cells(tampered, "observed_maf_floor", "0.01", only="a")
    out = tmp_path / "out.opengwasdb"
    result = _complete(tampered, out, panel, genome)
    assert result.n_below_floor == 5, "fixture: the completion trusted 0.01, skipping one fewer"
    verdict = validate_store(out, byte_genome=genome)
    assert verdict.failed() == {"analyses.observed_maf_floor"}, verdict.findings
    [finding] = messages(verdict, "analyses.observed_maf_floor")
    assert "analysis 'a' was completed with completion_observed_maf_floor=0.01, but" in finding
    assert "0.10000002384185791" in finding


def test_a_tampered_record_names_an_analysis_the_release_holds(
    source: Path, tmp_path: Path
) -> None:
    """`set_analyses_cells` refuses an Analysis the release does not hold, rather than
    rewriting nothing and leaving a tampering test to pass on an untampered release."""
    copy = Path(shutil.copytree(source, tmp_path / "copy.opengwasdb"))
    with pytest.raises(AssertionError, match="holds no Analysis 'c'"):
        set_analyses_cells(copy, "observed_maf_floor", "0.3", only="c")


def test_validate_fails_a_completed_release_carrying_observed_maf_floor(
    completed: Path, genome: Path
) -> None:
    """A completed release drops `observed_maf_floor` (spec §7a): one carrying it, even with
    the floors its completion applied, fails `analyses.observed_maf_floor`, and nothing else."""
    from opengwasdb.model.analyses import write_analysis_columns

    applied = analyses_column(completed, "completion_observed_maf_floor")
    assert validate_store(completed, byte_genome=genome).ok, "fixture"
    write_analysis_columns(
        completed / "analyses.tsv", {"observed_maf_floor": list(applied.values())}
    )
    verdict = validate_store(completed, byte_genome=genome)
    assert verdict.failed() == {"analyses.observed_maf_floor"}, verdict.findings
    [finding] = messages(verdict, "analyses.observed_maf_floor")
    assert "of a completed release carries observed_maf_floor" in finding


def test_validate_requires_a_0_4_0_quality_table_to_count_its_skips(
    completed: Path, genome: Path
) -> None:
    """A 0.4.0 `completion_quality` carries `n_below_floor` (#565, spec §20.0): one without
    it fails by name, never read as a table that skipped nothing."""
    import sqlite3

    with closing(sqlite3.connect(completed / "index.sqlite")) as db:
        assert "n_below_floor" in {row[1] for row in db.execute(
            "PRAGMA table_info(completion_quality)"
        )}, "fixture: a 0.4.0 table"
        db.execute("ALTER TABLE completion_quality DROP COLUMN n_below_floor")
        db.commit()
    verdict = validate_store(completed, byte_genome=genome)
    assert "completion.quality_table" in verdict.failed(), verdict.findings
    [finding] = messages(verdict, "completion.quality_table")
    assert "missing columns: n_below_floor" in finding


@pytest.mark.parametrize(("edit", "fault"), [
    ("UPDATE completion_quality SET r2_pred_scoring = 'approximate'",
     "unknown r2_pred_scoring"),
    ("UPDATE completion_quality SET r2_pred_scoring = NULL WHERE n_imputed > 0",
     "imputed cells with no r2_pred_scoring"),
    ("UPDATE completion_quality SET n_observed = -1", "negative n_observed"),
    ("UPDATE completion_quality SET n_observed = 0 WHERE r2_pred_scoring IS NOT NULL",
     "scored with no observed tag"),
    ("ALTER TABLE completion_quality DROP COLUMN n_observed", "without n_observed"),
])
def test_validate_holds_each_quality_row_s_audit_to_its_counts(
    completed: Path, genome: Path, edit: str, fault: str
) -> None:
    """A 0.4.0 completion's `completion_quality` records, per (Analysis, block), the tags
    its fit was given and how its fills were scored (#587): `validate` fails a row whose
    audit cannot be what the completion wrote, by name."""
    import sqlite3

    with closing(sqlite3.connect(completed / "index.sqlite")) as db:
        rows = db.execute(
            "SELECT n_imputed, n_observed, r2_pred_scoring FROM completion_quality"
        ).fetchall()
        assert any(i > 0 and n == 3 and m == "exact" for i, n, m in rows), rows
        db.execute(edit)
        db.commit()
    verdict = validate_store(completed, byte_genome=genome)
    assert "completion.quality_table" in verdict.failed(), verdict.findings
    assert any(fault in finding for finding in messages(verdict, "completion.quality_table"))


def test_validate_fails_a_skip_total_its_quality_rows_cannot_hold(
    completed: Path, genome: Path
) -> None:
    """`completion_n_below_floor_total` counts each target an Analysis skipped once; its
    blocks' rows count attempts, so it is no greater than their sum, and equals the one
    row's where there is one (#565 fix round 1). Nor can the planes hold that many skipped
    cells beside the failures the manifest records, which `completion.failed_total` says."""
    rows = analyses_rows(completed)
    assert rows["a"]["completion_n_below_floor_total"] == "0", "fixture: nothing skipped"
    set_analyses_cells(completed, "completion_n_below_floor_total", "9999", only="a")
    verdict = validate_store(completed, byte_genome=genome)
    assert verdict.failed() == {
        "completion.below_floor_total", "completion.failed_total",
    }, verdict.findings
    [finding] = messages(verdict, "completion.below_floor_total")
    assert "analysis 'a' declares completion_n_below_floor_total=9999" in finding


@pytest.mark.parametrize(
    ("corrupt", "rule", "message"),
    [
        (_wrong_ref, "variant_table.ref_alt", "has REF 'G', but the sequence carries 'T'"),
    ],
)
def test_validate_finds_an_independent_axis_corruption_after_completion(
    completed: Path, genome: Path, corrupt, rule: str, message: str
) -> None:
    corrupt(completed)
    [finding] = messages(validate_store(completed, byte_genome=genome), rule)
    assert message in finding


def test_a_resumed_0_4_0_completion_verifies_its_genome_again_and_writes_the_same(
    completed: Path, source: Path, panel: Path, genome: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupted after the block checkpoint holding the scores is written, the completion
    resumes to every array of the straight-through run (`completed`), `r2_pred` included."""
    from opengwasdb.completion import checkpoint
    from opengwasdb.store.convert import _array_paths

    dst = tmp_path / "resumed.opengwasdb"

    def crash(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("crash after the block checkpoints")

    real = complete_module._stream_completed_arrays
    monkeypatch.setattr(complete_module, "_stream_completed_arrays", crash)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="crash after the block checkpoints"):
        _complete(source, dst, panel.relative_to(tmp_path), genome)
    checkpoints = sorted((checkpoint.checkpoint_dir_for(dst) / "blocks").glob("*.npz"))
    assert checkpoints, "a block checkpoint was written before the interruption"
    scores = np.concatenate([np.load(path)["f_r2"] for path in checkpoints])
    assert len(scores) == len(_IMPUTED) and (scores != R2_NONE).all() and (scores != 0).all()
    params = json.loads(
        (checkpoint.checkpoint_dir_for(dst) / "build_params.json").read_text(encoding="utf-8")
    )
    assert params["byte_genome"] == str(genome.resolve())
    assert params["checkpoint_format"] == CPRA_CHECKPOINT_FORMAT
    expected_digest = _manifest(source)["cpra_normal_form"]["sequence"]["digest"]
    assert params["byte_genome_digest"] == expected_digest
    assert params["source_identity"]["release_id"] == _manifest(source)["release_id"]
    _assert_old_checkpoint_refused(checkpoint.checkpoint_dir_for(dst), params)
    monkeypatch.setattr(complete_module, "_stream_completed_arrays", real)
    monkeypatch.chdir(tmp_path.parent)
    _assert_uncounted_block_refused(checkpoint.checkpoint_dir_for(dst))
    # The fills of Analysis a were fitted at its reference N: a changed one is refused.
    assert_resume_refuses_changed_sample_sizes(
        source / "analyses.tsv", "a",
        lambda: resume_dense_completion(checkpoint.checkpoint_dir_for(dst)),
        checkpoint.checkpoint_dir_for(dst),
    )
    with monkeypatch.context() as patched:  # #599: a resume derives neither again
        patched.setattr(complete_module, "grid_observations", _never_again)
        derived = derivations(patched)
        resume_dense_completion(checkpoint.checkpoint_dir_for(dst))  # the table as it was
    assert derived == [], "a resume derived a floor or a largest N again"
    cells = _cells(dst)
    assert {k for k, v in cells.items() if v[4]} == set(_IMPUTED)
    for cpra, (z, se, eaf) in _IMPUTED.items():
        assert cells[cpra][1:4] == pytest.approx((z, se, eaf), abs=2e-3), cpra
    assert _manifest(dst)["format_version"] == "0.4.0"
    straight, again = (open_store(path).arrays(mode="r") for path in (completed, dst))
    paths = list(_array_paths(straight))
    assert paths == list(_array_paths(again))
    assert "r2_pred" in paths and any(p.endswith("/r2_pred") for p in paths)
    for path in paths:
        values = np.asarray(straight[path][...])
        held = np.asarray(again[path][...])
        assert np.array_equal(values, held, equal_nan=values.dtype.kind == "f"), path


def test_a_capped_completion_fits_on_at_most_its_cap_and_resumes_with_it(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``max_components`` caps the eigenvectors every block's fit sees (stores#601: a
    Pan-UKB EUR block keeps ~1,400 at 0.9); its checkpoint records the cap, a resume fits
    with it again and the release's completion provenance names it. Each fill's r2_pred is
    scored on the components the fit kept (#579): a score on more of the block's LD than
    the fit used overstated the fit's accuracy (Pan-UKB EUR fills scored 0.8-0.9 achieved
    0.51 on UK Biobank), and the release says which basis it was scored on."""
    from opengwasdb.completion import block, checkpoint

    _project_on_the_first_eigenvector(monkeypatch)
    projected = block.impute_z_block
    scored = block.predicted_r2
    widths: list[int] = []
    fitted: list[np.ndarray] = []
    score_widths: list[int] = []

    def fit(z, eigenvectors, eigenvalues, **kw):
        widths.append(eigenvectors.shape[1])
        fitted.append(eigenvectors)
        assert len(eigenvalues) == eigenvectors.shape[1]
        return projected(z, eigenvectors, eigenvalues, **kw)

    def score(basis, tags, targets, weights):
        vectors = fitted[-1]  # the fit of this Analysis in this block runs first
        score_widths.append(basis.w.shape[1])
        assert np.allclose(basis.w, vectors @ (vectors.T @ basis.w)), (
            "the score's basis lies outside the components the fit kept"
        )
        return scored(basis, tags, targets, weights)

    def full_rank(blk, thresh, **kw):
        n = blk.n_ld_snps
        return np.arange(n, 0, -1, dtype=np.float64), np.eye(n)

    monkeypatch.setattr(block, "impute_z_block", fit)
    monkeypatch.setattr(block, "predicted_r2", score)
    monkeypatch.setattr(block, "load_ld_eigenvectors", full_rank)
    _complete(source, tmp_path / "uncapped.opengwasdb", panel, genome)
    assert widths and min(widths) > 2, "the uncapped fit sees more than the cap"
    uncapped = _manifest(tmp_path / "uncapped.opengwasdb")["provenance"]["completion"]
    assert "max_components" not in uncapped
    assert uncapped["r2_pred_basis"] == "fit_components", "a reader can tell the score's basis"

    dst = tmp_path / "capped.opengwasdb"
    real = complete_module._stream_completed_arrays

    def crash(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("crash after the block checkpoints")

    widths.clear()
    score_widths.clear()
    monkeypatch.setattr(complete_module, "_stream_completed_arrays", crash)
    with pytest.raises(RuntimeError, match="crash after the block checkpoints"):
        _complete(source, dst, panel, genome, options=CompletionOptions(max_components=2))
    assert widths and set(widths) == {2}
    assert score_widths and set(score_widths) == {2}, "every fill is scored on the cap's 2"
    ckpt = checkpoint.checkpoint_dir_for(dst)
    assert json.loads((ckpt / "build_params.json").read_text())["max_components"] == 2
    for path in (ckpt / "blocks").glob("*.npz"):
        path.unlink()  # the resume fits every block again, as the run did
    widths.clear()
    monkeypatch.setattr(complete_module, "_stream_completed_arrays", real)
    resume_dense_completion(ckpt)
    assert widths and set(widths) == {2}
    capped = _manifest(dst)["provenance"]["completion"]
    assert capped["max_components"] == 2 and capped["r2_pred_basis"] == "fit_components"


def _assert_old_checkpoint_refused(checkpoint: Path, params: dict[str, Any]) -> None:
    """Format 4 settled indels through a stale table; format 5's fills carry no
    r2_code (#557); format 6's were scored on the 95% basis, not the components the fit
    kept (#579); format 7's were fitted without each tag's per-variant N and its rows
    count no `n_observed` (#587); format 8's were fitted at an Analysis's sample_size where
    it keeps N (#587); format 9 keyed each fill by a 64-byte ALID (#599). A resume refuses
    each, naming the format it found."""
    path = checkpoint / "build_params.json"
    original = path.read_bytes()
    for old, why in (
        (4, "stale cached table"), (5, "no r2_pred code"), (6, "95% basis"),
        (7, "fitted without each tag's per-variant N"), (8, "fitted at its sample_size"),
        (9, "64-byte ALID"),
    ):
        path.write_text(json.dumps({**params, "checkpoint_format": old}))
        before = _checkpoint_bytes(checkpoint)
        with pytest.raises(
            ValueError,
            match=(
                f"CPRA checkpoint format {old}; this version needs {CPRA_CHECKPOINT_FORMAT} "
                f".*{why}"
            ),
        ):
            resume_dense_completion(checkpoint)
        assert _checkpoint_bytes(checkpoint) == before
    # One that records no Analysis sample sizes says nothing of the N its fills were fitted at.
    path.write_text(json.dumps({k: v for k, v in params.items() if k != SAMPLE_SIZES_KEY}))
    before = _checkpoint_bytes(checkpoint)
    with pytest.raises(ValueError, match="records no Analysis sample sizes"):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before
    # One that records no observed MAF floors was not floored by them (#565).
    path.write_text(json.dumps({k: v for k, v in params.items() if k != FLOORS_KEY}))
    before = _checkpoint_bytes(checkpoint)
    with pytest.raises(ValueError, match=f"records no {FLOORS_KEY}: its fills were not floored"):
        resume_dense_completion(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before
    # Nor one without the largest N each Analysis stores, which a resume reads, never derives
    # again (#599), or with either edited.
    assert LARGEST_N_KEY in params, "fixture: the start bound them"
    edited = json.loads(json.dumps(params))
    edited[LARGEST_N_KEY]["analyses"][0][1] = "1.0"
    for damaged, refusal in (
        ({k: v for k, v in params.items() if k != LARGEST_N_KEY},
         f"records no {LARGEST_N_KEY}: the largest N"),
        (edited, f"{LARGEST_N_KEY} does not match its own digest"),
    ):
        path.write_text(json.dumps(damaged))
        before = _checkpoint_bytes(checkpoint)
        with pytest.raises(ValueError, match=refusal):
            resume_dense_completion(checkpoint)
        assert _checkpoint_bytes(checkpoint) == before
    path.write_bytes(original)


def _assert_uncounted_block_refused(checkpoint: Path) -> None:
    """A 0.4.0 block checkpoint whose rows do not count their targets below the floor is
    refused by name at the merge, never read as counting none (#565); nor one whose rows
    record no observed tags or scoring method, never read as no tags and no score (#587)."""
    block = sorted((checkpoint / "blocks").glob("*.npz"))[0]
    saved = block.read_bytes()
    for dropped in ("q_nfloor", "q_nobs", "q_scoring"):
        with np.load(block, allow_pickle=False) as arrays:
            kept = {name: arrays[name] for name in arrays.files if name != dropped}
        assert len(kept) < len(arrays.files), f"fixture: a 0.4.0 checkpoint holds {dropped}"
        with open(block, "wb") as handle:
            np.savez(handle, **kept)
        with pytest.raises(ValueError, match=rf"LD block .* holds no {dropped}"):
            resume_dense_completion(checkpoint)
        block.write_bytes(saved)


def _never_again(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError(
        "a resume derived the floors or largest N its checkpoint binds (#599)"
    )

def _without_sample_size(source: Path, copy: Path, analysis_id: str) -> Path:
    """A copy of ``source`` whose Analysis ``analysis_id`` records no ``sample_size``."""
    shutil.copytree(source, copy)
    set_sample_size(copy / "analyses.tsv", analysis_id, "")
    return copy


def set_sample_size(table: Path, analysis_id: str, value: str) -> None:
    """Record ``value`` as Analysis ``analysis_id``'s ``sample_size`` in ``table``."""
    set_analyses_cells(table.parent, "sample_size", value, only=analysis_id)


def assert_resume_refuses_changed_sample_sizes(
    table: Path, analysis_id: str, resume: Callable[[], object], checkpoint: Path
) -> None:
    """A resume after Analysis ``analysis_id``'s ``sample_size`` in ``table`` is blanked, or
    changed, is refused by name, the checkpoint left as it was: its fills were fitted at the
    old reference N (§12.1). The table is restored after."""
    original = table.read_bytes()
    before = _checkpoint_bytes(checkpoint)
    try:
        for value in ("", "20000"):
            set_sample_size(table, analysis_id, value)
            with pytest.raises(ValueError, match=(
                rf"sample_size of Analysis {analysis_id} \(.*\) changed .*restart the completion"
            )):
                resume()
            assert _checkpoint_bytes(checkpoint) == before
    finally:
        table.write_bytes(original)


def test_an_analysis_to_be_completed_without_a_sample_size_is_refused_by_name(
    source: Path, panel: Path, genome: Path, tmp_path: Path, completed: Path
) -> None:
    """Refused, by name, once it has fills to fit, and no release is written: each fill's
    beta, SE and effective N scale by its reference N (#558, §12.2). Analysis b, observed
    only on chromosome 3, where the panel has no block, has none, and completes without it."""
    blank = _without_sample_size(source, tmp_path / "blank", "a")
    dst = tmp_path / "refused.opengwasdb"
    with pytest.raises(ReferenceNMissing, match=r"Analysis a \(''\) has fills to fit"):
        _complete(blank, dst, panel, genome)
    assert not dst.exists()

    without_fills = _without_sample_size(source, tmp_path / "blank-b", "b")
    _complete(without_fills, tmp_path / "b.opengwasdb", panel, genome)
    cells = _cells(tmp_path / "b.opengwasdb")
    assert cells == _cells(completed)
    assert {analysis for analysis, *_rest in cells.values() if _rest[-1]} == {"a"}, (
        "fixture: Analysis a, not b, receives fills"
    )


def _without_frequencies(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """``rows`` (GWAS-VCF records) with no allele frequency: AF ``.``."""
    return [(*row[:-1], ".") for row in rows]


def test_an_analysis_to_be_completed_without_a_usable_frequency_is_refused_by_name(
    genome: Path, panel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Analysis that observes no usable frequency has no observed MAF floor (#565, §12.2).
    Refused, by name, once it has fills to fit, and no release is written; Analysis b, which
    has none (the panel has no block on chromosome 3), completes without one, its floor
    recorded blank."""
    _project_on_the_first_eigenvector(monkeypatch)
    blank = build_study(tmp_path / "blank-a", genome, grch38_rows=_without_frequencies(
        _GRCH38_ROWS
    ))
    dst = tmp_path / "refused.opengwasdb"
    with pytest.raises(ObservedMafFloorMissing, match="Analysis a has fills to fit but no "
                       "observed association with a usable frequency"):
        _complete(blank, dst, panel, genome)
    assert not dst.exists()

    without_fills = build_study(
        tmp_path / "blank-b", genome, hg19_rows=_without_frequencies(_HG19_ROWS)
    )
    _complete(without_fills, tmp_path / "b.opengwasdb", panel, genome)
    records = analyses_rows(tmp_path / "b.opengwasdb")
    assert records["b"]["completed_against"] == "EUR", "fixture: b is completed"
    assert records["b"]["completion_n_imputed_total"] == "0"
    assert records["b"]["completion_observed_maf_floor"] == ""
    assert float(records["a"]["completion_observed_maf_floor"]) == pytest.approx(0.1, abs=1e-6)
    assert validate_store(tmp_path / "b.opengwasdb", byte_genome=genome).ok


def test_a_0_4_0_completion_against_a_block_with_no_sample_count_is_refused_before_it_runs(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A panel keyed on read records each block's sample count in its provenance, which every
    0.4.0 fill's score shrinks by (#558, epic #556 ruling (b)): a block without one is refused,
    never given an assumed one. Its scores with one are `test_cpra_panel_completion`'s."""
    _project_on_the_first_eigenvector(monkeypatch)
    panel = tmp_path / "panel"
    _write_panel_block(panel, _BLOCK, _PANEL, n_individuals=None)
    dst = tmp_path / "refused.opengwasdb"
    with pytest.raises(
        PanelSampleCountMissing, match=rf"LD block 1/{_BLOCK} .*{_BLOCK}\.provenance\.json does not"
    ):
        _complete(source, dst, panel, genome)
    assert not list((checkpoint_dir_for(dst) / "blocks").glob("*.npz"))


def test_a_block_s_provenance_is_in_a_0_4_0_panel_digest_and_never_a_0_3_one(
    panel: Path, genome: Path
) -> None:
    """A 0.4.0 completion reads each block's sample count from it, so its digest hashes it; a
    0.3 completion reads none, and its digest is the one it was before the record was read."""
    record = panel / "EUR" / "1" / f"{_BLOCK}.provenance.json"
    assert json.loads(record.read_text()) == {"n_individuals": PANEL_N}

    def digests() -> tuple[str, str]:
        with ByteGenome.open(genome) as handle:
            return panel_digest(panel, "EUR"), panel_digest(panel, "EUR", handle)

    recorded = digests()
    record.write_text(json.dumps({"n_individuals": PANEL_N + 1}))
    changed = digests()
    record.unlink()
    absent = digests()
    assert changed[0] == recorded[0] == absent[0]
    assert len({recorded[1], changed[1], absent[1]}) == 3
    assert absent[1] == absent[0]


def _different_genome(path: Path) -> Path:
    return primary_genome(path, changed=True)


def _old_destination(dst: Path) -> Path:
    dst.mkdir()
    (dst / "previous-release").write_bytes(b"published")
    return dst


def _saved_params(dst: Path, **params: Any) -> Path:
    checkpoint = checkpoint_dir_for(dst)
    checkpoint.mkdir()
    path = checkpoint / "build_params.json"
    path.write_text(json.dumps({"dest_path": str(dst), **params}) + "\n")
    return path


def test_dense_resume_verifies_genome_before_repairing_panel_identity(
    source: Path, panel: Path, genome: Path, tmp_path: Path
) -> None:
    dst = _old_destination(tmp_path / "resume")
    bad = _different_genome(tmp_path / "other.bytes")
    params = _saved_params(
        dst, source_path=str(source), ld_dir=str(panel), ancestry="EUR", byte_genome=str(bad),
    )
    before = params.read_bytes()
    with pytest.raises(ByteGenomeNotTheSources):
        resume_dense_completion(params.parent)
    assert params.read_bytes() == before
    assert (dst / "previous-release").read_bytes() == b"published"


def test_dense_resume_refuses_a_replacement_source_at_the_same_paths(
    source: Path, panel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _project_on_the_first_eigenvector(monkeypatch)
    dst = _old_destination(tmp_path / "resume")
    source_copy = tmp_path / "source"
    shutil.copytree(source, source_copy)
    local_genome = primary_genome(tmp_path / "genome.bytes")
    with monkeypatch.context() as patch:
        def stop_before_publish(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("stop after block checkpoints")

        patch.setattr(
            "opengwasdb.layouts.dense.complete._stream_completed_arrays", stop_before_publish
        )
        with pytest.raises(RuntimeError, match="stop after block checkpoints"):
            _complete(
                source_copy, dst, panel, local_genome, options=CompletionOptions(overwrite=True)
            )

    checkpoint = checkpoint_dir_for(dst)
    params = (checkpoint / "build_params.json").read_bytes()
    [block] = (checkpoint / "blocks").glob("*.npz")
    fills = block.read_bytes()
    manifest = _manifest(source_copy)
    manifest["release_id"] += "-replacement"
    (source_copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checkpoint.*source"):
        resume_dense_completion(checkpoint)
    assert (checkpoint / "build_params.json").read_bytes() == params
    assert block.read_bytes() == fills
    assert (dst / "previous-release").read_bytes() == b"published"


def test_dense_worker_rejects_a_matrix_opened_from_the_replacement_directory(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    current = tmp_path / "current"
    chrom = panel / "EUR" / "1"
    current.mkdir()
    chrom.rename(current / "1")
    chrom.symlink_to(current / "1", target_is_directory=True)
    replacement = tmp_path / "replacement"
    shutil.copytree(current, replacement)
    matrix = replacement / "1" / f"{_BLOCK}.ldeig.npz"
    assert matrix.read_bytes() == (chrom / matrix.name).read_bytes()
    saved = tmp_path / "original"
    complete_blocks = complete._complete_pending_blocks

    def swap_during_worker_reads(*args: Any, **kwargs: Any):
        current.rename(saved)
        replacement.rename(current)
        try:
            return complete_blocks(*args, **kwargs)
        finally:
            current.rename(replacement)
            saved.rename(current)

    _project_on_the_first_eigenvector(monkeypatch)
    monkeypatch.setattr(complete, "_complete_pending_blocks", swap_during_worker_reads)
    dst = _old_destination(tmp_path / "published")
    before = _checkpoint_bytes(dst)
    with pytest.raises(ValueError, match=r"LD panel changed at .*\.ldeig\.npz"):
        _complete(
            source, dst, panel, genome, options=CompletionOptions(overwrite=True, n_workers=2),
        )
    checkpoint = checkpoint_dir_for(dst)
    assert list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))
    assert not list((checkpoint / "blocks").glob("*.npz"))
    assert _checkpoint_bytes(dst) == before


def _resume_without_recomputing_fills(
    checkpoint: Path, dst: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    def unexpected_block(*args: Any, **kwargs: Any) -> None:
        pytest.fail("resume discarded a guarded fill")

    monkeypatch.setattr(complete, "_run_block", unexpected_block)
    resume_dense_completion(checkpoint)
    assert not checkpoint.exists()
    assert {cpra for cpra, cell in _cells(dst).items() if cell[4]} == set(_IMPUTED)


def test_a_0_4_0_checkpoint_notices_an_edited_block_record(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 0.4.0 completion reads each block's sample count from its record, so the inventory its
    checkpoint binds holds the record: one edited after a hard stop mid-read is a changed panel
    (#558, fix round 2). A 0.3 one's is `test_dense_completion`'s `TestZeroThreeInventory`."""
    from opengwasdb.layouts.dense import complete

    _project_on_the_first_eigenvector(monkeypatch)
    dst = tmp_path / "stopped.opengwasdb"
    checkpoint = checkpoint_dir_for(dst)
    reading: list[str] = []

    def stop(*args: Any, **kwargs: Any) -> None:
        reading.append((checkpoint / "panel-read-version").read_text())
        raise RuntimeError("stopped mid-read")

    with monkeypatch.context() as patch:
        patch.setattr(complete, "_stream_completed_arrays", stop)
        with pytest.raises(RuntimeError, match="stopped mid-read"):
            _complete(source, dst, panel, genome)
    [marker] = reading
    assert marker.startswith("bound-inputs-v1:") and "verified" not in marker
    (checkpoint / "panel-read-version").write_text(marker)  # as a hard stop leaves it
    record = panel / "EUR" / "1" / f"{_BLOCK}.provenance.json"
    record.write_text(json.dumps({"n_individuals": PANEL_N - 1}))
    with pytest.raises(PanelInputChanged, match=f"LD panel changed at {panel.resolve()}"):
        resume_dense_completion(checkpoint)


def test_dense_resume_preserves_a_late_hash_change(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.layouts.dense import complete

    _project_on_the_first_eigenvector(monkeypatch)
    dst = _old_destination(tmp_path / "published")
    before = _checkpoint_bytes(dst)
    checkpoint = checkpoint_dir_for(dst)

    def stop_after_fill(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("stopped after writing fills")

    with monkeypatch.context() as patch:
        patch.setattr(complete, "_stream_completed_arrays", stop_after_fill)
        with pytest.raises(RuntimeError, match="stopped after writing fills"):
            _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))
    artifacts = _checkpoint_bytes(checkpoint)
    assert artifacts[Path("panel-read-version")] == b"bound-inputs-v1:verified\n"
    assert list((checkpoint / "blocks").glob("*.npz"))
    assert list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))

    inputs = scan_panel_inputs(panel, "EUR", cpra=True)
    [table, archive] = panel_input_files(panel, "EUR")
    replacement = shutil.copytree(archive.parent, tmp_path / "replacement")
    attempts: list[Path] = []
    with monkeypatch.context() as patch:
        _fail_two_resume_hash_opens(patch, table, archive, replacement, attempts)
        with pytest.raises(PanelInputChanged, match=archive.name):
            resume_dense_completion(checkpoint)
    assert sorted(attempts) == sorted([table, archive])
    assert scan_panel_inputs(panel, "EUR", cpra=True).version == inputs.version
    with pytest.raises(PanelInputChanged, match="LD panel changed"):
        resume_dense_completion(checkpoint)
    artifacts[Path("panel-read-version")] = b"changed\n"
    assert _checkpoint_bytes(checkpoint) == artifacts
    assert _checkpoint_bytes(dst) == before


def _fail_two_resume_hash_opens(
    patch: pytest.MonkeyPatch, table: Path, archive: Path, replacement: Path,
    attempts: list[Path],
) -> None:
    first_started = threading.Event()
    second_started = threading.Event()
    first: list[threading.Thread] = []
    original_open = os.open
    chrom = archive.parent
    saved = replacement.with_name("original")
    # The gate reads the table's header once, alone, before it hashes any file (ADR 0114 §2):
    # that read is let through, and the hashes' two opens are the ones failed.
    header_read: list[Path] = []

    def open_panel(path: Path, *args: Any, **kwargs: Any) -> int:
        if path == table and not header_read:
            header_read.append(path)
            return original_open(path, *args, **kwargs)
        if path == table:
            attempts.append(path)
            first.append(threading.current_thread())
            first_started.set()
            assert second_started.wait(10)
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), str(path))
        if path == archive:
            attempts.append(path)
            second_started.set()
            assert first_started.wait(10)
            first[0].join(10)
            assert not first[0].is_alive(), "the transient error must arrive first"
            chrom.rename(saved)
            replacement.rename(chrom)
            try:
                return original_open(path, *args, **kwargs)
            finally:
                chrom.rename(replacement)
                saved.rename(chrom)
        return original_open(path, *args, **kwargs)

    patch.setattr(os, "open", open_panel)


def test_dense_retries_eio_at_the_npz_zip_end_record(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.completion import ld_panel
    from opengwasdb.layouts.dense import complete

    second = "100023-100024"
    _write_panel_block(panel, second, [("1:100023:A:G", 100_023, "G", 0.2, "")])
    table = panel / "EUR" / "1" / f"{second}.tsv"
    archive = table.with_suffix(".ldeig.npz")
    # #566's one-eigenpair NPZ has its ZIP end-of-central-directory record at offset 506.
    np.savez(archive, values=np.array([1.0]), vectors=np.array([[1.0]]))
    assert archive.read_bytes()[506:510] == b"PK\x05\x06"
    with bound_panel_inputs(scan_panel_inputs(panel, "EUR", cpra=True)):
        block = load_block(table)
        assert block is not None and block.ld_path is None
        values, vectors = load_ld_eigenvectors(block, 0.99)
    np.testing.assert_array_equal(values, [1.0])
    np.testing.assert_array_equal(vectors, [[1.0]])

    dst = _old_destination(tmp_path / "published")
    old = _checkpoint_bytes(dst)
    checkpoint = checkpoint_dir_for(dst)
    first_fill = checkpoint / "blocks" / f"1__{_BLOCK}.npz"
    failed_fill = checkpoint / "blocks" / f"1__{second}.npz"
    _project_on_the_first_eigenvector(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(ld_panel, "open", _fail_zip_end_io(archive, first_fill), raising=False)
        with pytest.raises(PanelInputUnavailable) as interrupted:
            _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))
    assert interrupted.value.errno == errno.EIO
    assert interrupted.value.filename == str(archive)
    assert _checkpoint_bytes(dst) == old
    assert first_fill.stat().st_size > 0 and not failed_fill.exists()
    assert len(list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))) == 2
    assert (checkpoint / "panel-read-version").read_text().strip() == (
        "bound-inputs-v1:" + scan_panel_inputs(panel, "EUR", cpra=True).version
    )

    run_block = complete._run_block

    def retry_failed_block(task: Any) -> None:
        assert task.checkpoint_path == failed_fill
        run_block(task)
        with np.load(failed_fill) as fill:
            np.testing.assert_array_equal(fill["q_ai"], [0, 1])

    monkeypatch.setattr(complete, "_run_block", retry_failed_block)
    resume_dense_completion(checkpoint)
    assert not checkpoint.exists()
    assert {cpra for cpra, cell in _cells(dst).items() if cell[4]} == set(_IMPUTED)


def _fail_zip_end_io(archive: Path, first_fill: Path):
    """An `open` whose handle on ``archive`` fails reading the 22-byte end record."""

    def open_npz(path: Path, *args: Any, **kwargs: Any):
        handle = open(path, *args, **kwargs)
        if path == archive:
            read, position = handle.read, handle.tell

            def fail_at_end_record(*args: int):
                if args == (22,) and position() == 506:
                    assert first_fill.stat().st_size > 0
                    raise OSError(errno.EIO, os.strerror(errno.EIO))
                return read(*args)

            handle.read = fail_at_end_record
        return handle

    return open_npz


def test_dense_retries_a_native_tabix_reopen_without_errno(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.completion import ld_panel
    from opengwasdb.layouts.dense import complete

    _write_panel_block(panel, _BLOCK, _PANEL, with_ref=False)
    _write_indel_evidence(panel / "EUR", "AA", "settled_agree")
    _project_on_the_first_eigenvector(monkeypatch)
    dst = _old_destination(tmp_path / "published")
    old = _checkpoint_bytes(dst)
    checkpoint = checkpoint_dir_for(dst)
    def interrupt_after_fill(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("interrupted after fill")

    with monkeypatch.context() as patch:
        patch.setattr(complete, "_stream_completed_arrays", interrupt_after_fill)
        with pytest.raises(RuntimeError, match="interrupted after fill"):
            _complete(source, dst, panel, genome, options=CompletionOptions(overwrite=True))
    artifacts = _checkpoint_bytes(checkpoint)
    assert list((checkpoint / "blocks").glob("*.npz"))
    assert list((checkpoint / PREPARED_PANEL_DIR).glob("*/*.npz"))

    table = panel / "EUR" / "indel_reference.tsv.gz"
    with monkeypatch.context() as patch:
        patch.setattr(ld_panel.pysam, "TabixFile", _exhaust_tabix_descriptors(table))
        with pytest.raises(PanelInputUnavailable) as interrupted:
            resume_dense_completion(checkpoint)
    assert interrupted.value.errno is None
    assert interrupted.value.filename == str(table)
    assert str(interrupted.value.__cause__).startswith("could not open file")
    artifacts[Path("panel-read-version")] = (
        "bound-inputs-v1:" + scan_panel_inputs(panel, "EUR", cpra=True).version + "\n"
    ).encode()
    assert _checkpoint_bytes(checkpoint) == artifacts
    assert _checkpoint_bytes(dst) == old

    _resume_without_recomputing_fills(checkpoint, dst, monkeypatch)


def _exhaust_tabix_descriptors(table: Path):
    from opengwasdb.completion import ld_panel

    native_tabix = ld_panel.pysam.TabixFile

    def reopen(path: str, *, index: str):
        assert Path(path).parent == Path(index).parent == Path("/proc/self/fd")
        assert Path(os.readlink(path)) == table
        assert Path(os.readlink(index)) == table.with_suffix(".gz.tbi")
        free_fd = os.open(os.devnull, os.O_RDONLY)
        os.close(free_fd)
        limits = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (free_fd, limits[1]))
        try:
            return native_tabix(path, index=index)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, limits)

    return reopen


def test_a_second_completion_reads_replaced_indel_evidence(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _project_on_the_first_eigenvector(monkeypatch)
    _write_panel_block(panel, _BLOCK, _PANEL, with_ref=False)
    published = panel / "EUR"
    _write_indel_evidence(published, "AA", "settled_agree")
    first = tmp_path / "first"
    _complete(source, first, panel, genome)
    first_record = _manifest(first)["provenance"]["completion"]
    assert first_record["panel_indels"]["n_placed"] == 1
    [old_table] = first_record["panel_indels"]["tables"]

    replacement = tmp_path / "replacement"
    replacement.mkdir()
    _write_indel_evidence(replacement, ".", "no_evidence")
    for file in replacement.iterdir():
        file.replace(published / file.name)
    second = tmp_path / "second"
    _complete(source, second, panel, genome)
    second_record = _manifest(second)["provenance"]["completion"]
    assert second_record["ld_panel_digest"] != first_record["ld_panel_digest"]
    [new_table] = second_record["panel_indels"]["tables"]
    assert new_table["sha256"] != old_table["sha256"]
    assert second_record["panel_indels"]["n_placed"] == 0
    assert second_record["panel_indels"]["unplaced"]["no_reference"] == 1


def _write_indel_evidence(directory: Path, ref: str, outcome: str) -> None:
    plain = directory / "indel_reference.tsv"
    plain.write_text(f"1\t100005\tA\tAA\t{ref}\t{outcome}\n")
    compress_indel_reference(plain)


def test_shared_cpras_keep_only_unambiguous_alt_frequencies(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    alt, ref = "0.3", "0.7"
    # Both copies of 100021 imply the same ALT EAF in the input text.
    # At 100016 the first block implies ALT EAF 0.8 and this one 0.6.
    _write_panel_block(panel, _BLOCK, [
        (snp, bp, ea, alt if bp == 100_021 else eaf, reference)
        for snp, bp, ea, eaf, reference in _PANEL
    ])
    _write_panel_block(panel, "100016-100021", [
        ("1:100016:A:G", 100_016, "G", 0.6, ""),
        ("1:100021:A:G", 100_021, "A", ref, ""),
    ])
    _project_on_the_first_eigenvector(monkeypatch)
    dst = tmp_path / "shared"
    _complete(source, dst, panel, genome, options=CompletionOptions(n_workers=2))
    cells = _cells(dst)
    assert cells["1:100021:A:G"][3:] == (float(np.float32(alt)), 1)
    assert cells["1:100016:A:G"][4] == 1
    assert np.isnan(cells["1:100016:A:G"][3])
    # No CPRA panel built from LD blocks holds two frequencies for one CPRA (#565 fix round
    # 1: of 4,550 CPRAs in two blocks across the five HGDP+1kGP panels, every one is at an
    # endpoint and none differs), so a release whose imputed cell stores no EAF cannot be
    # judged against its floor and fails by name rather than passing.
    verdict = validate_store(dst, byte_genome=genome)
    assert verdict.failed() == {"completion.imputed_eaf"}, verdict.findings
    [finding] = messages(verdict, "completion.imputed_eaf")
    assert "analysis 'a' has 1 imputed cell(s)" in finding and "no EAF" in finding


def _checkpoint_bytes(directory: Path) -> dict[Path, bytes | None]:
    return {
        path.relative_to(directory): path.read_bytes() if path.is_file() else None
        for path in directory.rglob("*")
    }


def test_a_0_3_source_under_a_0_4_completion_is_refused_by_its_format_version(
    genome: Path, panel: Path, tmp_path: Path
) -> None:
    older = build_study(tmp_path / "older", None, hg19_rows=_HG19_ROWS[1:])
    assert _manifest(older)["format_version"] == "0.3.0"
    dst = tmp_path / "older.opengwasdb"
    with pytest.raises(OlderSourceRefused, match=r"'0\.3\.0'.*[Rr]ebuild it at 0\.4\.0"):
        _complete(older, dst, panel, genome)
    assert not dst.exists()


def test_the_cli_takes_byte_genome(
    source: Path, panel: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    _project_on_the_first_eigenvector(monkeypatch)
    dst = tmp_path / "cli.opengwasdb"
    refused = CliRunner().invoke(
        app, ["complete-dense", str(source), str(dst), "--ld-panel", str(panel)]
    )
    assert refused.exit_code != 0 and isinstance(refused.exception, ByteGenomeRequired)
    done = CliRunner().invoke(
        app,
        [
            "complete-dense", str(source), str(dst), "--ld-panel", str(panel),
            "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)),
        ],
    )
    assert done.exit_code == 0, done.output
    assert _manifest(dst)["format_version"] == "0.4.0"
    assert {k for k, v in _cells(dst).items() if v[4]} == set(_IMPUTED)
    shutil.rmtree(dst)


# ── #559: an r2_pred plane beside the cells, judged by the rules that judge `imputed` ──


def _r2_completed(completed: Path) -> Path:
    """The completed fixture, its writer's `r2_pred` plane and tiers asserted present (#560)."""
    data = _data(completed)
    assert "r2_pred" in data and "imputed" not in data
    tiers = [key for key in data["top_hits"] if "r2_pred" in data["top_hits"][key]]
    assert tiers and all("imputed" not in data["top_hits"][key] for key in tiers)
    return completed


def _data(store: Path) -> Any:
    from opengwasdb.store import arrays as store_arrays

    return store_arrays.open_group_for_write(store / "data.zarr", "a")


def _failed(store: Path, genome: Path) -> dict[str, list[str]]:
    """Every rule that failed, with its messages: the exact set a corruption must produce."""
    from opengwasdb.validation.rule import Severity

    found: dict[str, list[str]] = {}
    for f in validate_store(store, byte_genome=genome).findings:
        if f.severity is Severity.ERROR:
            found.setdefault(f.rule, []).append(f.message)
    return found


def test_a_completed_dense_component_with_an_r2_pred_plane_validates(
    completed: Path, genome: Path
) -> None:
    _r2_completed(completed)
    result = validate_store(completed, byte_genome=genome)
    assert result.ok, [f for f in result.findings if f.severity.name == "ERROR"]


def _edit_r2(store: Path, edit: Any) -> None:
    plane = _data(store)["r2_pred"]
    codes = np.asarray(plane[...])
    edit(codes)
    plane[...] = codes


def test_a_code_of_0_is_refused_by_name(completed: Path, genome: Path) -> None:
    _r2_completed(completed)

    def zero(codes: np.ndarray) -> None:
        codes[np.argwhere(codes != 255)[0][0], np.argwhere(codes != 255)[0][1]] = 0

    _edit_r2(completed, zero)
    assert _failed(completed, genome) == {
        "completion.r2_pred_code_zero": [
            "data.zarr/r2_pred holds 1 cell(s) with code 0: a fill whose score code is 0 is "
            "dropped, not stored"
        ]
    }


def test_a_component_carrying_both_an_imputed_and_an_r2_pred_plane_is_refused(
    completed: Path, genome: Path
) -> None:
    from opengwasdb.store import arrays as store_arrays

    _r2_completed(completed)
    group = _data(completed)
    shape = group["r2_pred"].shape
    store_arrays.create_array(
        group, "imputed", store_arrays.ArrayRole.DENSE_IMPUTED_MASK, data=np.zeros(shape, "uint8")
    )
    # The pinned reader refuses to open it, which stops every other rule: `manifest.loads` is
    # the whole verdict of a full run, and names the problem (`completion.one_mask` is the
    # same check for a reader that opens it; its own unit test is in test_dense_array_validation).
    failed = _failed(completed, genome)
    assert set(failed) == {"manifest.loads"}
    assert "carries both an 'imputed' mask and an 'r2_pred' score plane" in (
        failed["manifest.loads"][0]
    )


def test_a_0_4_0_completed_dense_component_carrying_imputed_is_refused(
    completed: Path, genome: Path
) -> None:
    """0.4.0 never published an `imputed` mask (ruling 6): the layout's writer stores `r2_pred`,
    so a component with the flags instead is refused, not read as a score-less completion."""
    from opengwasdb.store import arrays as store_arrays

    _r2_completed(completed)
    group = _data(completed)
    flags = (np.asarray(group["r2_pred"][...]) != R2_NONE).astype("uint8")
    del group["r2_pred"]
    store_arrays.create_array(
        group, "imputed", store_arrays.ArrayRole.DENSE_IMPUTED_MASK, data=flags
    )
    # The pinned reader refuses it at open, which stops every other rule, so `manifest.loads` is
    # the whole verdict of a full run (`completion.score_required` is the same refusal for a
    # reader that opens it; its unit test is in test_dense_array_validation).
    failed = _failed(completed, genome)
    assert set(failed) == {"manifest.loads"}, failed
    assert "carries an 'imputed' mask; 0.4.0 stores 'r2_pred' in its place" in (
        failed["manifest.loads"][0]
    )


def _replace(group: Any, name: str, role: Any, data: np.ndarray, fill: Any) -> None:
    from opengwasdb.store import arrays as store_arrays

    store_arrays.create_array(group, name, role, data=data, fill_value=fill, overwrite=True)


def test_an_r2_pred_plane_that_is_not_uint8_or_not_filled_with_255_is_refused(
    completed: Path, genome: Path
) -> None:
    from opengwasdb.store import arrays as store_arrays

    _r2_completed(completed)
    group = _data(completed)
    codes = np.asarray(group["r2_pred"][...])
    role = store_arrays.ArrayRole.DENSE_IMPUTED_MASK
    _replace(group, "r2_pred", role, codes.astype(np.int16), 255)
    assert _failed(completed, genome) == {
        "completion.r2_pred_dtype": ["data.zarr/r2_pred is int16, not uint8 (spec §15.1)"]
    }
    _replace(group, "r2_pred", role, codes, 0)
    assert _failed(completed, genome) == {
        "completion.r2_pred_dtype": ["data.zarr/r2_pred has fill value 0, not 255 (spec §15.1)"]
    }


def test_a_wrong_shape_does_not_hide_a_wrong_type(completed: Path, genome: Path) -> None:
    """`one_mask` and `r2_pred_dtype` read no shape, so a shape failure does not suppress them."""
    from opengwasdb.store import arrays as store_arrays

    _r2_completed(completed)
    group = _data(completed)
    codes = np.asarray(group["r2_pred"][...])
    wide = np.concatenate([codes, codes[:, :1]], axis=1).astype(np.int16)
    _replace(group, "r2_pred", store_arrays.ArrayRole.DENSE_IMPUTED_MASK, wide, 255)
    failed = _failed(completed, genome)
    # `layout.recorded` is genuinely expected: the manifest records the grid the plane left.
    assert set(failed) == {"completion.mask", "completion.r2_pred_dtype", "layout.recorded"}
    assert failed["completion.r2_pred_dtype"] == [
        "data.zarr/r2_pred is int16, not uint8 (spec §15.1)"
    ]


def _a_tier(store: Path) -> Any:
    tiers = _data(store)["top_hits"]
    key = sorted(tiers.group_keys())[0]
    assert int(tiers[key]["variant_index"].shape[0]) > 0, "the tier must hold cells"
    return key, tiers[key]


def test_a_tier_copy_narrowed_from_a_wider_type_is_refused_not_read(
    completed: Path, genome: Path
) -> None:
    """An int16 511 is not the sentinel: a copy of another type is refused before any read."""
    from opengwasdb.store import arrays as store_arrays

    _r2_completed(completed)
    key, tier = _a_tier(completed)
    wide = np.asarray(tier["r2_pred"][...]).astype(np.int16)
    wide[0] = 511
    _replace(tier, "r2_pred", store_arrays.ArrayRole.TOP_HIT_INDEX, wide, 255)
    assert _failed(completed, genome) == {
        "top_hits.structure": [f"top-hit index {key} r2_pred is int16, not uint8 (spec §15.1)"]
    }


def test_a_tier_that_carries_imputed_or_no_score_under_a_scored_component_is_refused(
    completed: Path, genome: Path
) -> None:
    from opengwasdb.store import arrays as store_arrays

    _r2_completed(completed)
    key, tier = _a_tier(completed)
    flags = (np.asarray(tier["r2_pred"][...]) != 255).astype(np.uint8)
    del tier["r2_pred"]
    store_arrays.create_array(tier, "imputed", store_arrays.ArrayRole.TOP_HIT_INDEX, data=flags)
    failed = _failed(completed, genome)  # the pinned reader refuses the tier at open
    assert set(failed) == {"manifest.loads"}
    assert f"top-hit tier {key!r}" in failed["manifest.loads"][0]
    del tier["imputed"]  # a tier with no score at all is this validator's to refuse
    assert _failed(completed, genome) == {
        "top_hits.structure": [
            f"top-hit index {key} carries no r2_pred beside a component that scores its fills "
            "(spec §15.1)"
        ]
    }


# ── #560: the Dense writer's seams: reader, resume, and the tiers beside the grid ──


def test_the_pinned_reader_gives_each_fill_the_effective_n_and_se_its_code_implies(
    completed: Path,
) -> None:
    """Writer -> reader: ``effective_n == sample_size x code / 254`` exactly, and the stored SE
    is `imputed_se`'s within the SE codec's step (an `int8_residual` step is 0.5/127 in log
    space), for every imputed cell, with `r2_pred` the decoded stored code."""
    from opengwasdb.completion.precision import effective_n, imputed_se, se_scale_s

    release = open_release(completed)
    axis = release.variant_axis(aliases=False)
    rows = np.arange(axis.n_variants, dtype=np.int64)
    cpras = list(axis.identity_by_indices(rows, expect_space=axis.index_space)["cpra"])
    codes = np.asarray(open_store(completed).arrays(mode="r")["r2_pred"][:])
    with release.query() as q:
        table = q.analyses_table()
        ids = [row["analysis_id"] for row in table.values()]
        sample = {row["analysis_id"]: float(row["sample_size"]) for row in table.values()}
        found = q.lookup(cpras, ids)
        r2, n_eff = found["r2_pred"], found["effective_n"]
    imputed = ~np.isnan(r2)
    assert imputed.sum() == len(_IMPUTED), "only the two fills are scored"
    # The panel the fills were scaled on: Analysis a's three observed tags and the panel's EAFs.
    tag_se, tag_eaf = np.array([0.1, 0.1, 0.05]), np.array([0.8, 0.8, 0.2])
    for k in np.flatnonzero(imputed):
        row, analysis = int(found["variant_index"][k]), int(found["analysis_index"][k])
        code, n = codes[row, analysis], sample[ids[analysis]]
        assert code not in (0, R2_NONE)
        assert n_eff[k] == n * code / 254  # exactly: one multiply, one divide
        assert n_eff[k] == effective_n(n, code)
        assert r2[k] == code / 254
        scale = se_scale_s(tag_se, tag_eaf, n)
        expected = imputed_se(scale, found["eaf"][k], n, code)
        assert scale > 0
        assert abs(np.log(found["se"][k] / expected)) <= 0.5 / 127, (found["se"][k], expected)
    observed = ~imputed
    assert np.isnan(n_eff[observed]).all() and np.isnan(r2[observed]).all()


@pytest.fixture
def strong_completed(
    genome: Path, tmp_path: Path, panel: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """The study with Analysis a's effects tripled, so its two fills (|z| about 8.6) reach every
    Top-Hit Index tier. The tiers are only meaningful for agreement if they hold scored cells."""
    from tests.test_cpra_builds import _GRCH38_ROWS

    rows = [(c, p, r, a, es * 3, se, eaf) for c, p, r, a, es, se, eaf in _GRCH38_ROWS]
    strong = build_study(tmp_path / "strong", genome, grch38_rows=rows)
    _project_on_the_first_eigenvector(monkeypatch)
    _complete(strong, tmp_path / "strong-completed.opengwasdb", panel, genome)
    return tmp_path / "strong-completed.opengwasdb"


def _cpras_of(store: Path) -> list[str]:
    axis = open_release(store).variant_axis(aliases=False)
    return list(axis.identity_by_indices(
        np.arange(axis.n_variants, dtype=np.int64), expect_space=axis.index_space)["cpra"])


def _build_subset(store: Path, tmp_path: Path, name: str, members: list[str]) -> None:
    """Publish an Indexed Variant Subset `name` of the CPRAs `members`."""
    from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset

    listing = tmp_path / f"{name}.txt"
    listing.write_text("\n".join(members) + "\n", encoding="utf-8")
    build_indexed_subset(store, name, listing, reference_assembly="GRCh38", n_workers=1)


def test_the_top_hit_tiers_and_subsets_agree_with_the_grid_on_status_and_score(
    strong_completed: Path, genome: Path, tmp_path: Path,
) -> None:
    """Agreement: a tier cell's code is the grid's at its (variant, Analysis), and an indexed
    subset's `r2_pred` is the grid's restricted to its variants. Each tier and each subset is
    asserted to hold a scored cell first, so agreement is about scores and not only about 255."""
    completed = strong_completed
    root = open_store(completed).arrays(mode="r")
    grid = np.asarray(root["r2_pred"][:])
    scored = grid != R2_NONE
    assert scored.sum() == len(_IMPUTED), "the fixture's two fills are its scored cells"
    cpras = _cpras_of(completed)
    imputed_cpras = [cpras[r] for r in np.flatnonzero(scored.any(axis=1))]
    listings = {"all": cpras, "fills": imputed_cpras}
    for name, members in listings.items():
        _build_subset(completed, tmp_path, name, members)
    root = open_store(completed).arrays(mode="r")  # reopened: the subsets are new groups
    tiers = list(root["top_hits"])
    assert len(tiers) >= 3
    for key in tiers:
        tier = root["top_hits"][key]
        rows = np.asarray(tier["variant_index"][:]).astype(np.int64)
        cols = np.asarray(tier["analysis_index"][:]).astype(np.int64)
        copy = np.asarray(tier["r2_pred"][:])
        assert "imputed" not in tier
        assert (copy != R2_NONE).any(), f"tier {key} holds no scored cell"
        assert np.array_equal(copy, grid[rows, cols]), key
    for name in listings:
        subset = root["indexed_subsets"][name]
        assert "imputed" not in subset
        picked = np.asarray(subset["variant_index"][:]).astype(np.int64)
        copy = np.asarray(subset["r2_pred"][:])
        assert (copy != R2_NONE).any(), f"subset {name} holds no scored cell"
        assert np.array_equal(copy, grid[picked, :].T), name
    assert validate_store(completed, byte_genome=genome).ok


# ── #560 fix round 1: what a fill must carry, and when two fills agree (spec §12) ──


def _fills(*rows: tuple[int, int, float, float, int]) -> np.ndarray:
    from opengwasdb.completion.fill_shards import FILL_RECORD_DTYPE

    return np.array(list(rows), dtype=FILL_RECORD_DTYPE)


def _apply(records: np.ndarray, tmp_path: Path, shape: tuple[int, int] = (4, 2)) -> tuple:
    """One shard of `records` applied to an empty band, as the Dense writer applies it."""
    from opengwasdb.completion.fill_shards import fill_shard_path
    from opengwasdb.layouts.dense.complete import _apply_fill_shard_records

    path = fill_shard_path(tmp_path, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        records.tofile(fh)
    z = np.full(shape, np.nan, dtype=np.float32)
    se = np.full(shape, np.nan, dtype=np.float32)
    flags = np.zeros(shape, dtype=np.uint8)
    codes = np.full(shape, R2_NONE, dtype=np.uint8)
    out = _apply_fill_shard_records(z, se, flags, path, 0, r2_band=codes)
    return z, se, flags, codes, out


@pytest.mark.parametrize("code", [R2_NONE, 0])
def test_the_writer_refuses_a_fill_payload_with_no_usable_code(tmp_path: Path, code: int) -> None:
    """Dense and Ragged judge a fill's code in one place (`FillScores.judged`)."""
    from types import SimpleNamespace

    from opengwasdb.completion.fill_shards import FILL_RECORD_DTYPE
    from opengwasdb.layouts.ragged import complete as ragged

    with pytest.raises(ValueError, match=rf"dense: .*1 fill\(s\).*code {code}\)"):
        _apply(_fills((1, 0, 3.0, 0.1, 100), (2, 1, 3.0, 0.1, code)), tmp_path)

    fills = np.zeros(2, dtype=FILL_RECORD_DTYPE)
    fills["row"], fills["z"], fills["se"], fills["r2_code"] = [10, 11], 3.0, 0.1, [100, code]
    cells = [np.full(2, np.nan, np.float32), np.full(2, np.nan, np.float32)]
    flags, codes = np.zeros(2, np.uint8), np.full(2, R2_NONE, np.uint8)
    axis = SimpleNamespace(variants={})
    with pytest.raises(ValueError, match=rf"ragged: Analysis 3: 1 fill\(s\).*code {code}\)"):
        ragged._apply_fills(3, *cells, flags, codes, fills, np.arange(2), axis, scored=True)


def test_the_writer_refuses_fills_that_carry_no_code_field(tmp_path: Path) -> None:
    from opengwasdb.completion.fill_shards import FillScores

    legacy = np.zeros(2, dtype=[("row", np.int32), ("ai", np.int32), ("z", np.float32)])
    band = np.full((2, 1), R2_NONE, np.uint8)
    with pytest.raises(ValueError, match="shard: the fills carry no r2_pred code"):
        FillScores.judged(band, legacy, "shard")


@pytest.mark.parametrize("order", [(100, 200), (200, 100)])
def test_fills_that_differ_only_in_their_code_disagree_and_are_all_dropped(
    tmp_path: Path, order: tuple[int, int]
) -> None:
    """The score is part of what a fill says: equal Z and SE with two codes keep neither, in
    either arrival order, so no code survives by being first."""
    z, se, flags, codes, _ = _apply(
        _fills((1, 0, 3.0, 0.1, order[0]), (1, 0, 3.0, 0.1, order[1])), tmp_path
    )
    assert flags.sum() == 0 and np.isnan(z).all() and np.isnan(se).all()
    assert (codes == R2_NONE).all()


def test_fills_that_agree_on_z_se_and_code_are_one(tmp_path: Path) -> None:
    z, se, flags, codes, _ = _apply(
        _fills((1, 0, 3.0, 0.1, 100), (1, 0, 3.0, 0.1, 100)), tmp_path
    )
    assert flags[1, 0] == 1 and codes[1, 0] == 100 and flags.sum() == 1


def test_a_second_batch_with_another_code_conflicts_with_the_fill_a_cell_holds(
    tmp_path: Path,
) -> None:
    """Across batches: the cell holds code 100, an agreeing fill leaves it, one that differs in
    code alone drops it."""
    from opengwasdb.completion.fill_shards import FillScores, apply_fill_batch

    shape = (2, 1)
    z, se = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32)
    flags, band = np.zeros(shape, np.uint8), np.full(shape, R2_NONE, np.uint8)
    one = np.array([0])
    for code, held in ((100, 1), (100, 1), (200, 2)):
        apply_fill_batch(
            z, se, flags, one, one, np.array([3.0], np.float32), np.array([0.1], np.float32),
            scores=FillScores(band, np.array([code], np.uint8)),
        )
        assert flags[0, 0] == held


def test_a_valid_scored_store_vouches_for_its_subset_by_digest(
    completed: Path, genome: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The pass digests the stored codes, as the subset does: no unit falls back to a
    cell-by-cell comparison (ADR 0074)."""
    import logging
    import re

    _build_subset(completed, tmp_path, "all", _cpras_of(completed))
    with caplog.at_level(logging.INFO):
        assert validate_store(completed, byte_genome=genome).ok
    lines = [m for m in caplog.messages if "units compared cell by cell" in m]
    assert lines, "the subset walk reports how many units it compared"
    assert all(re.search(r"\b0 of \d+ units compared cell by cell", m) for m in lines), lines


def test_a_subset_score_plane_whose_declared_fill_is_not_255_is_refused(
    completed: Path, genome: Path, tmp_path: Path
) -> None:
    """The subset's `r2_pred` is held to the plane's contract (dtype and fill, spec §15.1), not
    only to a dtype string: a fill of 0 would read every unwritten cell as a score."""
    from opengwasdb.store import arrays as store_arrays

    _build_subset(completed, tmp_path, "all", _cpras_of(completed))
    assert validate_store(completed, byte_genome=genome).ok
    subset = _data(completed)["indexed_subsets"]["all"]
    codes = np.asarray(subset["r2_pred"][...])
    store_arrays.create_array(
        subset, "r2_pred", store_arrays.ArrayRole.INDEXED_SUBSET_PLANE, data=codes,
        fill_value=0, overwrite=True,
    )
    found = [
        f.message for f in validate_store(completed, byte_genome=genome).findings
        if "indexed subset 'all' r2_pred has fill value 0, not 255" in f.message
    ]
    assert found


@pytest.mark.parametrize("records_floors", [True, False], ids=["recorded", "before-568"])
def test_a_fresh_completion_reads_each_source_chunk_once_a_pass(
    source: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    records_floors: bool,
) -> None:
    """The whole of a fresh 0.4.0 completion's reads of its source's Dense planes, in every
    process (#599 review): each chunk read at most once by each of its passes over them,
    the blocks' reads and the band write's, and, for a source built before #568, which
    records no floors, the one banded pre-pass that derives them; a source recording its
    floors is read by no pre-pass. Planes stored in one-row-band chunks, so a pass reading a
    chunk twice shows."""
    from read_counts import counted_reads, rechunked

    _project_on_the_first_eigenvector(monkeypatch)
    panel = _floored_panel(tmp_path / "panel")
    copy = tmp_path / "source.opengwasdb"
    shutil.copytree(source, copy)
    if not records_floors:
        without_observed_floors(copy)
    rechunked(copy, (2, 1), (2, 1), group_path="data.zarr")
    with counted_reads(monkeypatch, tmp_path / "reads") as reads:
        _complete(copy, tmp_path / "completed.opengwasdb", panel, genome)
    # The completion's own staging is read too, and renamed away by now: keep the source's.
    root = f"{copy.resolve()}/"
    for log in reads.directory.glob("*.tsv"):
        lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
        log.write_text("".join(row for row in lines if row.split("\t")[1].startswith(root)),
                       encoding="utf-8")
    passes = 2 if records_floors else 3
    for plane in ("z", "se", "eaf"):
        counts = reads.chunk_reads(copy, f"data.zarr/{plane}")
        assert len(counts) == 6, f"fixture: {plane} in six chunks"
        assert max(counts.values()) == passes, (plane, counts)
        assert min(counts.values()) >= passes - 1, (plane, counts)
