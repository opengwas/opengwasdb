"""Reference Completion and an SE above float16's range (issue #338, ADR 0068).

A completed release holds no association whose SE is above 65,504: a source
cell holding one -- only a release before format 0.2.3 does -- is not carried,
a fill with one is left missing, and each Analysis's `n_missing_se_out_of_range`
is its source's count carried forward plus both, which the completion records
apart (`provenance.completion.se_out_of_range`). The Observed-View Check holds
the count to exactly that.

A release before 0.2.3 is built here by this package with the gate disabled
(`_as_before_0_2_3`): `storable` keeps every cell and the encoders narrow as
they did, so a `float16` plane holds `+inf` and a residual one an exact
exception, consistently across every array that holds the cell. It is then
stamped 0.2.2 and its count column removed, as such a release has none.

Completion never re-quantises an observed exception (#390, extending #301's SE rule): a
source cell held as an exact exception whose value, coded against the completed release's
baseline, lands inside the range would, re-encoded without the carry, become a code that
decodes half a step away.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
import pytest
import test_dense_completion as tdc
import test_hybrid_completion as thc
import test_ragged_completion as trc
from dense_sources import build_dense_fixture
from format_0_2_3 import follow_stamp
from stored_rows import stored_rows
from test_check_observed_view import HEADER, ROWS
from test_hybrid_completion import (
    _residual_hybrid_crossover_source,
    _residual_ld_panel_with_crossover,
)

import opengwasdb.completion.block as block_module
from opengwasdb import StoreManifest
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.encoding import SE_EXCEPTION, association_codec, codec, se
from opengwasdb.encoding.association_codec import CellValues, Storable
from opengwasdb.encoding.codec import se_from_log, se_log_prediction
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.dense import build_vcf
from opengwasdb.layouts.dense.complete import complete_dense_store
from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
from opengwasdb.layouts.ragged import zarr_csr
from opengwasdb.layouts.ragged.complete import complete_ragged_store
from opengwasdb.model.analyses import (
    N_MISSING_SE_OUT_OF_RANGE,
    read_analysis_records,
    write_analyses,
)
from opengwasdb.query import query_store
from opengwasdb.store.arrays import ArrayRole, compressor, create_array
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import AnalysesTable, read_analyses
from opengwasdb.store_reader.hybrid import dense_to_shared_path
from opengwasdb.validation import validate_store
from opengwasdb.validation.observed_view import check_observed_view
from opengwasdb.variants.axis import VariantAxis

#: An SE above the bound; `float16` narrows it to `+inf`.
HUGE = 100_000.0


# ── a release written before format 0.2.3 ───────────────────────────────────


@contextmanager
def _as_before_0_2_3(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Build as this package did before issue #338: every cell stored, an SE above
    the bound narrowed by the plan, and nothing counted."""
    real = association_codec.storable

    def kept_whole(
        cells: CellValues, analyses, n_analyses: int, *, where: str, phenotype_sd: PhenotypeSd
    ) -> Storable:
        owner = np.broadcast_to(np.asarray(analyses, dtype=np.int64), np.shape(cells.z))
        se_values = phenotype_sd.standardised(np.asarray(cells.se), owner, n_analyses)
        cells = CellValues(cells.z, se_values, cells.eaf, cells.imputed)
        with np.errstate(invalid="ignore"):
            stand_in = np.where(se_values > 65504.0, np.float32(1.0), se_values)
        judged = real(  # Admission's other rules still hold of every cell
            CellValues(cells.z, stand_in, cells.eaf, cells.imputed), analyses, n_analyses,
            where=where, phenotype_sd=PhenotypeSd.APPLIED,
        )
        none = np.zeros(n_analyses, dtype=np.int64)
        return Storable(cells, np.ones(np.shape(cells.z), dtype=bool) & judged.stored, none, none)

    with monkeypatch.context() as patched:
        # The Dense build reaches the gate through `association_codec` itself.
        for module in (association_codec, build_vcf, hybrid_build, zarr_csr):
            patched.setattr(module, "storable", kept_whole)
        for module in (codec, se):
            patched.setattr(module, "require_se_in_range", lambda *_a, **_k: None)
        # Nor did a residual encoder hold a code reading above the bound exactly.
        patched.setattr(codec, "se_above_bound", lambda v: np.zeros(np.shape(v), dtype=bool))
        yield


def _stamp_0_2_2(store: Path) -> None:
    """Stamp a release (and a Hybrid's Dense Component) 0.2.2, without the count."""
    for release in (store, store / "dense"):
        manifest_path = release / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_path.write_text(
            json.dumps({**manifest, "format_version": "0.2.2"}), encoding="utf-8"
        )
        follow_stamp(release)
        table = read_analyses(release / "analyses.tsv")
        fields = tuple(f for f in table.fieldnames if f != N_MISSING_SE_OUT_OF_RANGE)
        rows = tuple({k: v for k, v in row.items() if k in fields} for row in table.rows)
        write_analyses(release / "analyses.tsv", AnalysesTable(fields, rows))


def _recorded(store: Path) -> list[str]:
    return [a.n_missing_se_out_of_range for a in read_analysis_records(store / "analyses.tsv")]


def _set_recorded(store: Path, counts: list[str]) -> None:
    table = read_analyses(store / "analyses.tsv")
    rows = tuple(
        {**row, N_MISSING_SE_OUT_OF_RANGE: count}
        for row, count in zip(table.rows, counts, strict=True)
    )
    write_analyses(store / "analyses.tsv", AnalysesTable(table.fieldnames, rows))


def _parts(store: Path) -> dict:
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    return manifest["provenance"]["completion"]["se_out_of_range"]


def _set_parts(store: Path, parts: dict | None) -> None:
    manifest_path = store / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if parts is None:
        del manifest["provenance"]["completion"]["se_out_of_range"]
    else:
        manifest["provenance"]["completion"]["se_out_of_range"] = parts
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _quality(store: Path) -> tuple[int, int]:
    with sqlite3.connect(store / "index.sqlite") as db:
        return db.execute(
            "SELECT COALESCE(SUM(n_imputed), 0), COALESCE(SUM(n_missing), 0) "
            "FROM completion_quality"
        ).fetchone()


def _validates_cleanly(store: Path) -> None:
    result = validate_store(store)
    assert result.ok, result.errors
    assert not [w for w in result.warnings if "infinite" in w.lower()], result.warnings


# ── Dense: a source cell above the bound ─────────────────────────────────────


@pytest.fixture(scope="module")
def dense_pair(tmp_path_factory) -> tuple[Path, Path]:
    """A 0.2.2 Dense source holding `+inf` at a1's 1:1000000, and its completion."""
    root = tmp_path_factory.mktemp("se-out-of-range-dense")
    fields = [row.split("\t") for row in ROWS]
    assert (fields[2][0], fields[2][5]) == ("a1", "1000000")
    fields[2][9] = str(HUGE)
    rows = root / "associations.tsv"
    rows.write_text(HEADER + "\n" + "\n".join("\t".join(f) for f in fields) + "\n")
    observed = root / "obs.opengwasdb"
    with pytest.MonkeyPatch.context() as monkeypatch, _as_before_0_2_3(monkeypatch):
        build_dense_fixture(
            [rows], observed, store_id="t", release_id="obs", reference_assembly="GRCh38"
        )
    _stamp_0_2_2(observed)
    completed = root / "comp.opengwasdb"
    complete_dense_store(
        observed, completed, PanelSource(tdc._make_ld_panel(root), ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp"),
    )
    return observed, completed


def _dense_cell(store: Path, alid: str, analysis: int) -> tuple[float, float, int]:
    from opengwasdb.store_reader.encoding.planes import DenseSePlane, DenseZPlane

    opened = open_store(store)
    axis = opened.variant_axis(aliases=False)  # a 0.3.0 Component's is the shared one
    try:
        row = axis.by_identifier(alid).variant_index
    finally:
        axis.close()
    root, encoding = opened.arrays(mode="r"), opened.manifest.encoding
    rows, cols = np.array([row]), np.array([analysis])
    imputed = int(root["imputed"][row, analysis]) if "imputed" in root else 0
    return (
        float(DenseZPlane.open(root, encoding).points(rows, cols)[0]),
        float(DenseSePlane.open(root, encoding).points(rows, cols)[0]),
        imputed,
    )


def _check(observed: Path, completed: Path, **extra) -> dict:
    return check_observed_view(observed, completed, seed=7, **extra).record


@pytest.mark.parametrize(
    ("observed", "imputed"), [([2], [-1])], ids=["negative-imputed"],
)
def test_each_recorded_part_is_a_non_negative_count(observed, imputed) -> None:
    """Each part is judged on its own, not through the sum (spec §7a)."""
    from opengwasdb.completion.se_out_of_range import LeftOut

    block = {"se_out_of_range": {"observed": observed, "imputed": imputed}}
    with pytest.raises(ValueError, match="non-negative"):
        LeftOut.from_provenance(block, 1)


@pytest.mark.parametrize(
    ("counts", "parts"),
    [
        (["", "0"], None),  # blank: unknown, never read as 0
        (["1", "0"], "absent"),  # the parts unrecorded
        (["1", "0"], {"observed": [1, 0], "imputed": [0.0, 0]}),  # not an integer
    ],
    ids=["blank", "unrecorded", "float-part"],
)
def test_the_check_fails_any_count_but_the_exact_one(tmp_path, dense_pair, counts, parts) -> None:
    import shutil

    observed, completed = dense_pair
    edited = shutil.copytree(completed, tmp_path / "edited.opengwasdb")
    _set_recorded(edited, counts)
    if parts is not None:
        _set_parts(edited, None if parts == "absent" else parts)

    record = _check(observed, edited)

    assert not record["passed"]
    assert set(record["failures"]) <= {
        "se_out_of_range_miscounted", "se_out_of_range_unaccounted"
    }, record["failures"]


def test_a_completion_before_0_2_3_must_leave_nothing_out(tmp_path, dense_pair) -> None:
    """A target stamped before 0.2.3 was written by a completion that carried every
    cell, so a source cell it lacks is unaccounted, not left out."""
    import shutil

    observed, completed = dense_pair
    edited = shutil.copytree(completed, tmp_path / "edited.opengwasdb")
    manifest = json.loads((edited / "manifest.json").read_text(encoding="utf-8"))
    (edited / "manifest.json").write_text(json.dumps({**manifest, "format_version": "0.2.2"}))
    follow_stamp(edited)

    record = _check(observed, edited)

    assert "observed_missing_in_child" in record["failures"], record["failures"]


# ── Dense: a fill above the bound ────────────────────────────────────────────


def _oversized_fills(monkeypatch: pytest.MonkeyPatch) -> None:
    """An imputed SE above the bound needs an unrealistic panel, so the imputation's
    SE is scaled at its seam, `completion.block.scalar_n_se`."""
    real = block_module.scalar_n_se
    monkeypatch.setattr(
        block_module, "scalar_n_se", lambda *a, **k: np.asarray(real(*a, **k)) * 1e9
    )


# ── Ragged ───────────────────────────────────────────────────────────────────


def _besd_source(tmp_path: Path, probe_assocs, **build) -> Path:
    prefix = trc._make_besd_fixture(tmp_path, freqs=(0.3, 0.45, 0.2), probe_assocs=probe_assocs)
    observed = tmp_path / "obs.opengwasdb"
    trc.build_ragged_from_besd(
        prefix, observed, store_id="t", release_id="obs", tissue="Blood",
        association_coverage="cis", **build,
    )
    return observed


def _complete_ragged(observed: Path, tmp_path: Path, name: str) -> tuple[Path, Path]:
    panel = trc._make_ld_panel(tmp_path, "1", 900_000, 1_300_000)
    out = tmp_path / name
    complete_ragged_store(
        observed, out, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp"), cis_window_bp=500_000,
    )
    return out, panel


def test_a_ragged_completion_leaves_out_a_source_row_above_the_bound(tmp_path, monkeypatch):
    """The first probe's rs1002 carries SE 100,000 in a 0.2.2 source."""
    assocs = [[(0, 0.1, 0.02), (1, -0.2, HUGE)], [(1, 0.5, 0.05), (2, -0.15, 0.025)]]
    with _as_before_0_2_3(monkeypatch):
        observed = _besd_source(tmp_path, assocs)
    _stamp_0_2_2(observed)
    first = stored_rows(observed, 0)
    assert len(first.variant_index) == 2 and np.isinf(first.se).sum() == 1, "fixture: +inf held"

    completed, panel = _complete_ragged(observed, tmp_path, "comp.opengwasdb")

    held = stored_rows(completed, 0)
    assert not np.isinf(held.se).any()
    assert held.se[~np.isnan(held.se)].tolist().count(np.float32(0.02)) <= 1
    assert _recorded(completed) == ["1", "0"]
    assert _parts(completed) == {"observed": [1, 0], "imputed": [0, 0]}
    _validates_cleanly(completed)
    record = _check(observed, completed, ld_panel=panel, ancestry="EUR")
    assert record["passed"], record["failures"]
    assert record["se_out_of_range"]["found"] == {"ENSG00000000001::Blood": 1}


def test_a_ragged_fill_above_the_bound_is_left_missing_and_counted(tmp_path, monkeypatch):
    """The Ragged Observed-View fixture: the panel-only SNP is imputed for `eur_rich`
    and `eur_traitless`, the two Analyses observing five block SNPs."""
    from test_observed_view_ragged import SOURCES, _build_source

    observed = _build_source(tmp_path / "src", SOURCES)
    panel = trc._make_rich_ld_panel(tmp_path)

    def complete(name: str) -> Path:
        out = tmp_path / name
        complete_ragged_store(
            observed, out, PanelSource(panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp"), cis_window_bp=500_000,
        )
        return out

    baseline = complete("baseline.opengwasdb")
    flags = np.asarray(open_store(baseline).arrays(mode="r")["ragged"]["imputed"][:])
    assert int(flags.sum()) == 2, "fixture: one imputed row in each of two Analyses"
    assert _recorded(baseline) == ["0", "0", "0", "0"] and _quality(baseline)[0] == 2

    _oversized_fills(monkeypatch)
    completed = complete("oversized.opengwasdb")

    group = open_store(completed).arrays(mode="r")["ragged"]
    assert int(np.asarray(group["imputed"][:]).sum()) == 0
    assert not np.isinf(np.asarray(group["se"][:], dtype=np.float32)).any()
    assert _recorded(completed) == ["1", "0", "1", "0"]
    assert _parts(completed) == {"observed": [0, 0, 0, 0], "imputed": [1, 0, 1, 0]}
    assert _quality(completed) == (0, _quality(baseline)[1] + 2)
    _validates_cleanly(completed)
    record = _check(observed, completed, ld_panel=panel, ancestry="EUR")
    assert record["passed"], record["failures"]


# ── Hybrid ───────────────────────────────────────────────────────────────────


def test_a_hybrid_completion_counts_what_each_component_left_out(tmp_path, monkeypatch):
    """trait_a's hg19 2,000,000 is an Overflow row the LD panel makes a crossover, and
    its 1,200,000 one that stays off the panel; a 0.2.2 source holds both with SE
    100,000. Neither is carried: the crossover is not folded, so its Dense cell is
    Dense completion's, and the Overflow row is dropped. The Dense Component's
    completion records the crossover, which would have been its cell, in its parts;
    the root counts both (issue #338, ADR 0068 defect 1, #472)."""
    with _as_before_0_2_3(monkeypatch):
        src = thc.build_two_trait_source(
            tmp_path,
            {
                "trait_a": [
                    (100_000, "2.0:0.5"), (1_000_000, "1.5:0.3"), (1_200_000, f"1.0:{HUGE}"),
                    (2_000_000, f"1.2:{HUGE}"),
                ],
                "trait_c": [(100_000, "2.2:0.5"), (1_000_000, "1.6:0.3")],
            },
        )
    _stamp_0_2_2(src)
    overflow = open_store(src).arrays(mode="r")["ragged"]
    held = np.asarray(overflow["se"][:], dtype=np.float32)
    assert np.isinf(held).sum() == 2 and int(overflow["offsets"][1]) == 2, (
        "fixture: trait_a's two Overflow rows hold +inf"
    )

    dst = tmp_path / "dst.opengwasdb"
    complete_hybrid_store(
        src, dst, PanelSource(thc._make_ld_panel_with_crossover(tmp_path)),
        CompletionOptions(min_cor=0.0, thresh=0.9),
    )

    # The completed Dense Component counts the crossover in its completion's parts; at
    # 0.3.0 it has no analyses.tsv of its own, and the root counts both (#472).
    assert not (dst / "dense" / "analyses.tsv").exists()
    assert _recorded(dst) == ["2", "0"]
    assert _parts(dst / "dense") == {"observed": [1, 0], "imputed": [0, 0]}
    assert _parts(dst) == {"observed": [2, 0], "imputed": [0, 0]}
    z, se_value, imputed = _dense_cell(dst / "dense", thc.OFF_PANEL_ALID, 0)
    assert not np.isinf(se_value)
    assert imputed == 1 or (np.isnan(z) and np.isnan(se_value)), "Dense completion's own"
    assert int(open_store(dst).arrays(mode="r")["ragged"]["offsets"][1]) == 0
    _validates_cleanly(dst)
    record = _check(src, dst)
    assert record["passed"], record["failures"]
    assert record["se_out_of_range"]["found"] == {"trait_a": 2}


# ── the converter ────────────────────────────────────────────────────────────


def test_the_converter_refuses_a_ragged_source_holding_one_naming_the_analysis(
    tmp_path, monkeypatch
) -> None:
    from legacy_fixtures import relayout_as_0_1_0

    from opengwasdb.store.convert import ConversionError, convert_release

    assocs = [[(0, 0.1, 0.02), (1, -0.2, HUGE)], [(1, 0.5, 0.05), (2, -0.15, 0.025)]]
    with _as_before_0_2_3(monkeypatch):
        built = _besd_source(tmp_path, assocs)
    source = relayout_as_0_1_0(built, tmp_path / "source.opengwasdb")

    destination = tmp_path / "converted.opengwasdb"
    with pytest.raises(
        ConversionError,
        match=r"in Analyses ENSG00000000001::Blood: 1 \(arrays .*data\.zarr/ragged/se: 1",
    ):
        convert_release(source, destination)
    assert not destination.exists()


# ── an observed SE exception kept (#390) ───────────────────────────────────

_OFF_GRID_STEPS = 20.5  # half a code step: the most a code cannot express


def _put(group, name: str, data: np.ndarray) -> None:
    """Replace one exception-table array of a store the test is patching."""
    create_array(
        group, name, ArrayRole.EXCEPTION_TABLE, data=data, compressor=compressor(), overwrite=True
    )


def _index_of(store: Path, alid: str) -> int:
    with closing(VariantAxis(store)) as axis:
        return next(v.variant_index for v in axis.all() if v.alid == alid)


def _pin_crossover_se(src: Path, alid: str, eaf: float) -> np.float32:
    """Re-code the Ragged component's crossover SE for trait_a (Analysis 0) as an
    exact exception half a step off the *Dense Component's* model, in range."""
    store = open_store(src)
    dense = store.dense_component().arrays(mode="r")
    encoding = StoreManifest.load(src / "dense").encoding
    prediction = se_log_prediction(
        np.array([eaf], np.float32), np.array([0], np.int64), dense["se_coefficients"][:]
    )
    value = np.float32(se_from_log(prediction + _OFF_GRID_STEPS * encoding.se.step)[0])
    group = store.arrays(mode="a")["ragged"]
    with closing(VariantAxis(src)) as axis:
        index = next(r.variant_index for r in axis.all() if r.alid == alid)
    offsets, variants = group["offsets"][:], group["variant_index"][:]
    at = int(offsets[0]) + int(np.flatnonzero(variants[offsets[0] : offsets[1]] == index)[0])
    group["se"][at] = SE_EXCEPTION
    table = np.append(group["se_exception_index"][:], at)
    values = np.append(group["se_exception_value"][:], value)
    order = np.argsort(table, kind="stable")
    for name, data in (("se_exception_index", table[order]), ("se_exception_value", values[order])):
        _put(group, name, data)
    return value


def test_hybrid_overflow_rebuild_keeps_an_observed_se_exception(tmp_path: Path) -> None:
    """The rebuilt Overflow re-codes its observed cells against the shared model; an
    exact SE exception half a step off it must come back as the source held it (#390).

    SE only, as above: no Hybrid fixture has a residual EAF plane."""
    src, crossover, _se, _eaf = _residual_hybrid_crossover_source(tmp_path)
    alid, eaf = "1:310000:A:G", np.float32(0.10 + 10 * 0.80 / 199)  # off-panel row 10
    assert alid != crossover, "fixture: an Overflow cell that stays in the Overflow"

    def overflow_se(store: Path) -> np.float32:
        with closing(VariantAxis(store)) as axis:
            index = next(r.variant_index for r in axis.all() if r.alid == alid)
        with query_store(store) as q:
            r = q.analysis("trait_a", observed_only=True)
        return np.float32(r["se"][list(r["variant_index"]).index(index)])

    pinned = _pin_crossover_se(src, alid, float(eaf))
    assert overflow_se(src) == pinned, "fixture: the source decodes to the pinned SE"
    ld = _residual_ld_panel_with_crossover(tmp_path, crossover, _eaf)
    dst = tmp_path / "dst.opengwasdb"
    complete_hybrid_store(src, dst, PanelSource(ld), CompletionOptions(min_cor=0.0, thresh=0.9))
    assert _index_of(dst, alid) not in np.load(dense_to_shared_path(dst)), (
        "fixture: the pinned cell is still an Overflow cell after completion"
    )
    got = overflow_se(dst)
    assert got == pinned, f"the Overflow rebuild moved an observed SE: {got!r} != {pinned!r}"


def test_a_residual_ragged_analysis_left_with_one_se_completes_against_its_sources_model(
    tmp_path, monkeypatch
):
    """The refit gap ADR 0077 recorded, which ADR 0078 closed (issue #301).

    The first probe's two SEs fit the source's residual model; leaving out the one
    above the bound leaves it one. Completion fits nothing -- it codes every cell
    against its source's `se_coefficients` -- so it neither fails nor falls back to
    float16: the model is the source's bit for bit, and the SE it keeps decodes as
    the source's does.
    """
    assocs = [
        [(0, 0.1, 0.02), (1, -0.2, HUGE)],
        [(0, 0.3, 0.04), (1, 0.5, 0.05), (2, -0.15, 0.025)],
    ]
    with _as_before_0_2_3(monkeypatch):
        observed = _besd_source(tmp_path, assocs, store_esi_eaf=True, allow_unverified_eaf=True)
    _stamp_0_2_2(observed)
    source = open_store(observed)
    assert source.manifest.encoding.se.kind == "int8_residual", "fixture: a residual plan"
    first = stored_rows(observed, 0)
    assert len(first.se) == 2 and float(first.se[1]) == pytest.approx(HUGE, rel=1e-5), (
        "fixture: the exception held"
    )

    completed, _ = _complete_ragged(observed, tmp_path, "comp.opengwasdb")

    target = open_store(completed)
    assert target.manifest.encoding.se == source.manifest.encoding.se
    coefficients = [
        np.asarray(store.arrays(mode="r")["ragged"]["se_coefficients"][:])
        for store in (source, target)
    ]
    assert np.array_equal(*coefficients)
    held = stored_rows(completed, 0)
    observed_rows = held.flags == 0 if held.flags is not None else np.ones(len(held.se), bool)
    assert held.se[observed_rows & ~np.isnan(held.se)].tolist() == [float(first.se[0])]
    assert _recorded(completed) == ["1", "0"]
    _validates_cleanly(completed)
