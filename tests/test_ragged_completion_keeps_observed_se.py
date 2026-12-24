"""`complete-ragged` keeps a residual SE plane's observed values exactly (issue #301).

Completion used to refit `se_coefficients` over the completed rows, so every
observed SE of a residual-coded Store was re-quantised against a new model. On
three Chen 2023 Analyses all 135,596 observed SEs moved (median 0.09%, max
0.14%), and the strict Ragged Observed-View Check (#296) refused the pair with
`se_mismatch`. The owner's decision (option 1, 4 Nov 2026): completion keeps the
source's coefficients, every observed cell decodes to the source's value and
every observed exception is carried, imputed cells are coded against the
source's model, and one outside the residual range is an exact exception. The
2% per-Analysis exception budget is recorded and reported by name, never met by
refitting or by falling back to `float16`.

One residual-coded source (`test_ragged_residual_completion`'s), completed two
ways:

* `in_range` -- that module's panel: the imputed cells sit near the source's SE
  model, so they code as ordinary residuals. That module's session fixture
  builds this one, since its source, panel and completion arguments are the
  same.
* `out_of_range` -- a panel whose frequencies at the observed positions are a
  tenth of the Store's, so the scalar-N SE it imputes sits about 1.1 log-units
  below the source's model, beyond the residual range. Only `b` is admitted, so
  `b` breaches the 2% budget and `a`, carried observed-only, does not.

"""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
from logged_warnings import logged_warnings
from stored_rows import stored_rows
from test_ragged_residual_completion import _FREQS, RaggedResidualScenario, _source_bp

from opengwasdb import open_store
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.encoding.codec import StoreCodec, se_residual_codes
from opengwasdb.layouts.ragged.complete import complete_ragged_store
from opengwasdb.model.analyses import read_analysis_records
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store_reader.encoding.codec import se_from_log
from opengwasdb.store_reader.encoding.plan import SE_EXCEPTION, SE_MISSING
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation import validate_store
from opengwasdb.variants.axis import VariantAxis

# Panel-only positions of the out-of-range panel: half-way between source rows
# 0..11, inside the block and the cis window.
_N_NEW = 12
_NEW_FREQ = 0.3


@dataclass(frozen=True)
class _Cell:
    """One association as a Store holds it: its decoded SE, its SE code, its flag."""

    se: np.float32
    code: int
    imputed: bool
    exact: np.float32 | None  # the exception table's value, for a `-127` cell


@dataclass(frozen=True)
class _Completion:
    path: Path
    panel: Path
    n_imputed: int
    warnings: list[str]


@dataclass(frozen=True)
class _Completions:
    source: Path
    runs: dict[str, _Completion]


@dataclass(frozen=True)
class _Pinned:
    """A copy of the fixture source holding one exact SE exception whose value is
    half a code step from the nearest code, and that copy's completion."""

    source: Path
    completed: _Completion
    key: tuple[str, str]  # (Analysis id, ALID) of the patched cell
    value: np.float32  # the value the source now holds for it


#: How far from the nearest code the patched cell's residual sits, in steps. Half
#: a step is the largest distance a code cannot express; well inside +-127.
_OFF_GRID_STEPS = 20.5
#: Analysis `a`'s source row to patch: observed, on the panel, not an exception.
_PINNED_ROW = 20


def _panel_eaf_text(value: float) -> str:
    return f"{value:.7g}"


def _write_panel(block_dir: Path, rows: list[tuple[str, float, int]], seed: int) -> None:
    """One chr-1 LD block: its variant table and a precomputed eigendecomposition.

    Each row's LD and `EAF` are coded on its ALID's A1, which it names as its
    `EA`; a panel row whose `EA` is neither allele is not placed (ADR 0079).
    """
    block_dir.mkdir(parents=True)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    lines += [
        f"1\t{alid}\t{alid.split(':')[3]}\t{alid.split(':')[2]}\t{_panel_eaf_text(eaf)}\t{bp}"
        for alid, eaf, bp in rows
    ]
    (block_dir / "skewed.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n = len(rows)
    noise = np.random.default_rng(seed).normal(size=(n, n))
    ld = noise @ noise.T + np.eye(n) * n * 0.1
    values, vectors = np.linalg.eigh((ld + ld.T) / 2)
    order = np.argsort(values)[::-1]
    np.savez(block_dir / "skewed.ldeig.npz", values=values[order], vectors=vectors[:, order])


def _skewed_panel_rows() -> list[tuple[str, float, int]]:
    """Source rows 0..39 at a tenth of the Store's frequency, then the panel-only rows."""
    rows = [(f"1:{_source_bp(k)}:A:G", float(_FREQS[k]) / 10, _source_bp(k)) for k in range(40)]
    rows += [
        (f"1:{_source_bp(k) + 500}:A:G", _NEW_FREQ, _source_bp(k) + 500) for k in range(_N_NEW)
    ]
    return rows


def _complete(
    source: Path, root: Path, panel: Path, impute_analysis_ids: set[str] | None = None
) -> _Completion:
    with logged_warnings() as warnings:
        result = complete_ragged_store(
            source,
            root / "comp.opengwasdb",
            PanelSource(panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp"),
            cis_window_bp=1_000_000,
            impute_analysis_ids=impute_analysis_ids,
        )
    if impute_analysis_ids is not None:
        _record_left_out(root / "comp.opengwasdb", impute_analysis_ids)
    return _Completion(root / "comp.opengwasdb", panel, result.n_imputed, warnings)


def _record_left_out(release: Path, imputed: set[str]) -> None:
    """The library call's explicit impute set leaves Analyses out that the ancestry filter
    admits, and records no reason; `validate`'s routing rule refuses that (#579), so the
    fixture records why, as `complete-hybrid --not-imputed` would."""
    from opengwasdb.store_reader.analyses import read_analyses

    path = release / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["provenance"]["completion"]["not_imputed"] = [
        {"analysis_id": row["analysis_id"], "reason": "fixture: this completion imputes b only"}
        for row in read_analyses(release / "analyses.tsv").rows
        if row["analysis_id"] not in imputed
    ]
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@pytest.fixture(scope="module")
def completions(
    tmp_path_factory: pytest.TempPathFactory, residual_ragged_scenario: RaggedResidualScenario
) -> _Completions:
    """That module's completed release reused as `in_range`, whose source, panel and
    completion arguments are the same (session-scoped, so it is built once), and
    `out_of_range`, a completion of the same source against its own panel.
    """
    root = tmp_path_factory.mktemp("keeps_observed_se_301")
    source, panel = residual_ragged_scenario.source, residual_ragged_scenario.panel
    skewed = root / "out_of_range" / "panel"
    _write_panel(skewed / "EUR" / "1", _skewed_panel_rows(), seed=301)
    return _Completions(
        source,
        {
            "in_range": _Completion(
                residual_ragged_scenario.completed,
                panel,
                residual_ragged_scenario.result.n_imputed,
                residual_ragged_scenario.warnings,
            ),
            "out_of_range": _complete(
                source, root / "out_of_range", skewed, impute_analysis_ids={"b"}
            ),
        },
    )


def _ragged(store: Path):
    return open_store(store).arrays(mode="r")["ragged"]


def _alid_of(store: Path, variant_index: int) -> str:
    with closing(VariantAxis(store)) as axis:
        return next(v.alid for v in axis.all() if v.variant_index == variant_index)


@pytest.fixture(scope="module")
def off_grid(completions: _Completions, tmp_path_factory: pytest.TempPathFactory) -> _Pinned:
    """The fixture source copied, with one observed cell re-coded as an exact
    exception whose value is half a code step off the grid and in range -- the
    drift ADR 0078's first case describes -- then completed.

    A copy, so the module's own source keeps the two exceptions its tests assert.
    The value comes from the codec's own prediction over the frequency the cell
    decodes to, never from a hand-written model (issue #301).
    """
    root = tmp_path_factory.mktemp("off_grid_301")
    source = Path(copytree(completions.source, root / "source.opengwasdb"))
    group = open_store(source).arrays(mode="a")["ragged"]
    encoding = StoreManifest.load(source).encoding
    codec = StoreCodec(encoding)
    ai, k = 0, _PINNED_ROW
    offsets, variants = group["offsets"][:], group["variant_index"][:]
    row = stored_rows(source, ai)
    at = int(offsets[ai]) + k
    assert int(variants[at]) == int(row.variant_index[k]), "fixture: row order is plane order"
    prediction = codec._se_prediction(
        np.asarray(row.eaf[k : k + 1], dtype=np.float32),
        np.array([ai], np.int64),
        group["se_coefficients"][:],
    )
    value = se_from_log(prediction + _OFF_GRID_STEPS * encoding.se.step)[0]
    residual = np.log(np.float64(value)) - prediction
    steps = float(residual[0]) / encoding.se.step
    assert abs(steps - _OFF_GRID_STEPS) < 0.1, f"fixture: {steps} is not half a step off grid"
    assert abs(steps) < 127, f"fixture: {steps} must be inside the residual range"
    _, exceptional = se_residual_codes(
        np.array([value]), np.asarray(row.eaf[k : k + 1], dtype=np.float32),
        np.array([ai], np.int64), group["se_coefficients"][:], encoding.se.step,
    )
    assert not exceptional[0], "fixture: in range, so only the carry can hold this cell"

    # Re-key the plane and its table the way the store keeps them: sorted by index.
    group["se"][at] = SE_EXCEPTION
    index = np.append(group["se_exception_index"][:], at)
    values = np.append(group["se_exception_value"][:], value)
    order = np.argsort(index, kind="stable")
    for name, data in (("se_exception_index", index), ("se_exception_value", values)):
        create_array(
            group,
            name,
            ArrayRole.EXCEPTION_TABLE,
            data=data[order],
            compressor=compressor(),
            overwrite=True,
        )
    key = ("a", _alid_of(source, int(row.variant_index[k])))
    patched = _cells(source)[key]
    assert patched.code == SE_EXCEPTION and patched.exact is not None, "fixture: held exactly"
    completed = _complete(source, root, completions.runs["in_range"].panel)
    return _Pinned(source, completed, key, np.float32(patched.exact))


def _analysis_ids(store: Path) -> list[str]:
    return [a.analysis_id for a in read_analysis_records(store / "analyses.tsv")]


def _cells(store: Path) -> dict[tuple[str, str], _Cell]:
    """Every association of a Store, keyed by (Analysis id, ALID)."""
    group = _ragged(store)
    offsets, codes = group["offsets"][:], group["se"][:]
    flags = group["imputed"][:] if "imputed" in group else np.zeros(len(codes), np.uint8)
    exact = dict(
        zip(
            group["se_exception_index"][:].tolist(),
            group["se_exception_value"][:].tolist(),
            strict=True,
        )
    )
    with closing(VariantAxis(store)) as axis:
        alid = {v.variant_index: v.alid for v in axis.all()}
    cells: dict[tuple[str, str], _Cell] = {}
    for ai, analysis_id in enumerate(_analysis_ids(store)):
        row = stored_rows(store, ai)
        for i, (vi, se) in enumerate(zip(row.variant_index, row.se, strict=True)):
            at = int(offsets[ai]) + i
            held = exact.get(at)
            cells[(analysis_id, alid[int(vi)])] = _Cell(
                np.float32(se), int(codes[at]), bool(flags[at]),
                None if held is None else np.float32(held),
            )
    return cells


def _observed_in_source(completions: _Completions) -> dict[tuple[str, str], _Cell]:
    cells = _cells(completions.source).items()
    observed = {key: cell for key, cell in cells if cell.code != SE_MISSING}
    assert len(observed) == 600 + 596, "fixture: the source holds 1,196 observed SEs"
    return observed


def _bits(value: np.float32) -> int:
    return int(np.float32(value).view(np.uint32))


# --- the fixtures are meaningful before anything is asserted about them ------


# --- observed cells are carried exactly ---------------------------------------


@pytest.mark.parametrize("name", ["out_of_range"])
def test_every_observed_se_decodes_bit_identical(completions: _Completions, name: str) -> None:
    observed = _observed_in_source(completions)
    completed = _cells(completions.runs[name].path)
    moved = {
        key: (float(cell.se), float(completed[key].se))
        for key, cell in observed.items()
        if _bits(completed[key].se) != _bits(cell.se) or completed[key].imputed
    }
    assert not moved, f"{len(moved)} of {len(observed)} observed SEs changed, e.g. " + str(
        list(moved.items())[:3]
    )


# --- imputed cells are coded against the source's model -----------------------


# --- the exception budget is recorded and reported, never handled ---------------


def test_validate_accepts_a_completed_store_over_budget(completions: _Completions) -> None:
    """The budget bounds side-table bytes, not accuracy (ADR 0037 §3), so `validate`
    does not enforce it: a completed Store whose imputed cells breach it is valid.
    Enforcing it there would refuse what completion is told to keep (ADR 0078)."""
    run = completions.runs["out_of_range"]
    manifest = json.loads((run.path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["provenance"]["completion"]["se_exceptions"]["over_budget"] == ["b"]
    result = validate_store(run.path)
    assert result.ok, result.errors
