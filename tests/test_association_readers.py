"""One contract for every association reader (ADR 0070).

The same table of associations is written into a Dense grid and a CSR, and
each reader is asked the same regions. What differs between them is only what
each layout stores: a grid holds no association at a missing cell, a CSR holds
a row for every attempted pair. Presence, Status, the frequency column and the
§15 refusal are asserted identical, against the table -- never against another
reader. The Indexed Variant Subset adapter is pinned to its own Dense release.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import residual_stores
import zarr
from bare_release import BARE
from store_reads import chunk_reads, duplicate_chunk_keys
from test_indexed_subsets import _build
from test_ragged_residual_completion import RaggedResidualScenario

from opengwasdb.encoding import StoreCodec
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.ragged.by_variant import build_variant_index
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.associations import (
    Associations,
    Cells,
    CsrReader,
    DenseGridReader,
    InvalidAssociations,
    State,
    SubsetReader,
)
from opengwasdb.store_reader.csr import RAGGED_ZARR_PATH
from opengwasdb.store_reader.encoding.plan import (
    EAF_ABSENT,
    EafEncoding,
    SeEncoding,
    StoreEncoding,
    ZEncoding,
)
from opengwasdb.store_reader.manifest import StoreManifest

N_VARIANTS = 8
N_ANALYSES = 3
NAN = np.nan
ENCODING = StoreEncoding(
    z=ZEncoding(kind="int16_fixed", scale=1024),
    se=SeEncoding(kind="float16"),
    eaf=EafEncoding(kind="float32"),
)


class Cell(NamedTuple):
    variant: int
    analysis: int
    z: float
    se: float
    eaf: float
    flag: int


#: Every attempted cell; a grid's other cells are missing. Values are exact in
#: float16 SE and the int16 Z code (scale 1024), so decoded equals written.
TABLE = (
    Cell(0, 0, 1.5, 0.125, 0.25, 0),
    Cell(1, 0, 2.0, np.inf, 0.375, 0),  # +inf SE: present (spec §15, #338)
    Cell(2, 0, NAN, NAN, NAN, 0),  # a stored missing row
    Cell(3, 0, -1.0, 0.25, 0.5, 1),
    Cell(1, 1, 0.5, 0.375, 0.625, 0),
    Cell(4, 1, 3.0, 0.0625, 0.75, 1),
    Cell(5, 2, 1.0, 0.125, NAN, 0),
)

def _write_dense(
    path: Path, table: tuple[Cell, ...], encoding: StoreEncoding = ENCODING
) -> zarr.Group:
    codec = StoreCodec(encoding)
    z = np.full((N_VARIANTS, N_ANALYSES), NAN, np.float32)
    se = np.full_like(z, NAN)
    eaf = np.full_like(z, NAN)
    flags = np.zeros(z.shape, np.uint8)
    for c in table:
        z[c.variant, c.analysis] = c.z
        se[c.variant, c.analysis] = c.se
        eaf[c.variant, c.analysis] = c.eaf
        flags[c.variant, c.analysis] = c.flag
    group = zarr.open_group(path, mode="w")
    group.create_array("z", data=codec.encode_z(z))
    group.create_array("se", data=se.astype(np.float16))
    group.create_array("eaf", data=eaf)
    group.create_array("imputed", data=flags)
    return group


def _write_csr(path: Path, table: tuple[Cell, ...], encoding: StoreEncoding = ENCODING) -> Path:
    """The table as an association sequence. The writer refuses a cell with one
    of z and SE missing, and leaves out one whose SE is above float16's range
    (issue #338), so each is written with a stand-in SE and its SE planted
    afterwards: the `+inf` a release before format 0.2.3 holds, which a reader
    still reads as present."""
    writer = RaggedCSRWriter(N_VARIANTS)
    flags: list[int] = []
    planted: list[tuple[int, float]] = []
    for analysis in range(N_ANALYSES):
        rows = sorted((c for c in table if c.analysis == analysis), key=lambda c: c.variant)
        se = np.array([c.se for c in rows], np.float32)
        z = np.array([c.z for c in rows], np.float32)
        stand_in = (np.isnan(se) & ~np.isnan(z)) | np.isinf(se)
        planted.extend((len(flags) + int(i), float(se[i])) for i in np.flatnonzero(stand_in))
        writer.add_analysis(
            np.array([c.variant for c in rows], np.int32),
            z,
            np.where(stand_in, np.float32(1.0), se),
            eaf=np.array([c.eaf for c in rows], np.float32),
            phenotype_sd=PhenotypeSd.APPLIED,
        )
        flags.extend(c.flag for c in rows)
    writer.flush(path, encoding)
    ragged = zarr.open_group(path / RAGGED_ZARR_PATH, mode="a")
    for position, value in planted:
        ragged["se"][position] = np.float16(value)
    ragged.create_array("imputed", data=np.array(flags, np.uint8))
    build_variant_index(path, n_axis=N_VARIANTS)
    return path


def _readers(
    tmp_path: Path, table: tuple[Cell, ...], encoding: StoreEncoding = ENCODING
) -> dict[str, DenseGridReader | CsrReader]:
    # A bare grid or sequence records no completion state; this one carries a mask.
    dense = DenseGridReader.open(
        _write_dense(tmp_path / "grid.zarr", table, encoding), encoding, requires_mask=True,
        identity=BARE,
    )
    csr = CsrReader.open(
        _write_csr(tmp_path / "csr", table, encoding), encoding, requires_mask=True,
        identity=BARE,
    )
    csr.open_variant_index(N_VARIANTS)
    return {"dense": dense, "csr": csr}


@pytest.fixture(scope="module")
def readers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, DenseGridReader | CsrReader]:
    return _readers(tmp_path_factory.mktemp("readers"), TABLE)


def test_fixture_holds_every_valid_state_and_an_infinite_se(readers) -> None:
    found = readers["csr"].inspect(
        Cells.analyses(range(N_ANALYSES)), expect_spaces=readers["csr"].spaces
    )
    assert set(found.state.tolist()) == {State.OBSERVED, State.MISSING, State.IMPUTED}
    assert np.isinf(found.se).sum() == 1
    # Decoded equals written, so the assertions below compare against the table.
    by_cell = {(c.variant, c.analysis): c for c in TABLE}
    for v, a, z in zip(found.variant_index, found.analysis_index, found.z, strict=True):
        assert np.array_equal(z, by_cell[(int(v), int(a))].z, equal_nan=True)


def _expected(cells: list[Cell]) -> dict[str, list]:
    status = ["missing" if np.isnan(c.z) else ("imputed" if c.flag else "observed") for c in cells]
    return {
        "variant_index": [c.variant for c in cells],
        "analysis_index": [c.analysis for c in cells],
        "z": [c.z for c in cells],
        "se": [c.se for c in cells],
        "eaf": [c.eaf for c in cells],
        "association_status": status,
    }


def _assert_rows(result, cells: list[Cell]) -> None:
    expected = _expected(cells)
    for key in ("variant_index", "analysis_index", "association_status"):
        assert result[key].tolist() == expected[key], key
    for key in ("z", "se", "eaf"):
        assert np.array_equal(result[key], np.array(expected[key], np.float32), equal_nan=True), key


def _stored(layout: str, cells: list[Cell]) -> list[Cell]:
    """What a layout returns of these cells: a grid stores no missing one."""
    return cells if layout == "csr" else [c for c in cells if not np.isnan(c.z)]


def _in_order(analyses: range) -> list[Cell]:
    return sorted(
        (c for c in TABLE if c.analysis in analyses), key=lambda c: (c.analysis, c.variant)
    )


def _regions() -> dict[str, tuple[Cells, list[Cell]]]:
    """Each region a reader reads, and the table's cells it answers, in order."""
    pairs = [TABLE[3], TABLE[0], TABLE[1]]
    variants = np.array([c.variant for c in pairs])
    analyses = np.array([c.analysis for c in pairs])
    return {
        "analysis, its variants ascending": (Cells.analysis(0), _in_order(range(0, 1))),
        "variants, every Analysis at each": (
            Cells.variants([1, 4]),
            sorted(
                (c for c in TABLE if c.variant in (1, 4)), key=lambda c: (c.variant, c.analysis)
            ),
        ),
        "cross, Analysis-major in request order": (
            Cells.cross((0, 1, 3, 4), [1, 0]),
            [c for a in (1, 0) for c in _in_order(range(a, a + 1)) if c.variant in (0, 1, 3, 4)],
        ),
        "pairs, each in request order": (
            Cells.pairs(variants, analyses),
            pairs,
        ),
        "a span of Analyses, each in turn": (Cells.analyses(1, 3), _in_order(range(1, 3))),
    }


@pytest.mark.parametrize("layout", ["dense", "csr"])
def test_each_region_answers_its_cells_in_request_order(readers, layout) -> None:
    reader = readers[layout]
    for cells, expected in _regions().values():
        _assert_rows(reader.read(cells, expect_spaces=reader.spaces), _stored(layout, expected))
    # Observed-Only drops the imputed rows and keeps the missing ones.
    _assert_rows(
        reader.read(Cells.analysis(0), observed_only=True, expect_spaces=reader.spaces),
        _stored(layout, [c for c in _in_order(range(0, 1)) if c.flag == 0]),
    )
    if layout == "csr":  # flat positions, in the order given
        rows = _in_order(range(N_ANALYSES))
        found = reader.read(Cells.positions(np.array([3, 0, 3])), expect_spaces=reader.spaces)
        _assert_rows(found, [rows[3], rows[0], rows[3]])


def _size(window: Cells) -> int:
    """The cells a window names: its flat positions, or its variants × Analyses."""
    if window.kind == "positions":
        assert window.pos is not None
        return len(window.pos)
    assert window.kind == "cross" and window.vi is not None and window.ai is not None
    return len(window.vi) * len(window.ai)


def _outside(index: int) -> str:
    return rf"Analysis index {index} is outside \[0, {N_ANALYSES}\)"


@pytest.mark.parametrize("layout", ["dense", "csr"])
def test_a_region_naming_an_analysis_or_variant_outside_the_axis_is_refused(
    readers, layout
) -> None:
    """Asked for, Analysis -1 would read the last Analysis's cells as its own, and an
    empty scan reads as "no hits": the refusal comes before any window does. Variant -1
    would read the last variant's cells as its own on a grid, and on a CSR read as a
    variant with no associations."""
    reader = readers[layout]
    with pytest.raises(IndexError, match=_outside(-1)):
        reader.windows(Cells.analysis(-1), max_cells=3, expect_spaces=reader.spaces)
    with pytest.raises(IndexError, match=_outside(N_ANALYSES)):
        reader.read(Cells.cross([5], [N_ANALYSES]), expect_spaces=reader.spaces)
    with pytest.raises(IndexError, match=rf"variant index -1 is outside \[0, {N_VARIANTS}\)"):
        reader.read(Cells.variants([-1]), expect_spaces=reader.spaces)


def _assert_windows_join_to_reads(
    reader: DenseGridReader | CsrReader, region: Cells | None, whole, max_cells: int
) -> None:
    """`region`'s windows, read and joined, are `whole`, its own read."""
    windows = list(reader.windows(region, max_cells=max_cells, expect_spaces=reader.spaces))
    assert len(windows) > 1 and all(_size(window) <= max_cells for window in windows)
    joined = Associations.concat(
        [reader.read(window, expect_spaces=reader.spaces) for window in windows]
    )
    for key in whole:
        assert np.array_equal(joined[key], whole[key], equal_nan=key in ("z", "se", "eaf")), key


def test_windows_read_a_built_dense_release_as_its_whole_analyses(dense_residual) -> None:
    """Windows of 37 variants, the last one short, meet imputed cells: each one's
    frequency is the panel's, and its SE is decoded from that frequency."""
    release, _observed, _panel, imputed = dense_residual
    grid = _grid(release.store)
    assert grid.n_variants % 37 and imputed[:, 1].any()
    region = Cells.analysis(1)
    _assert_windows_join_to_reads(
        grid, region, grid.read(region, expect_spaces=grid.spaces), max_cells=37
    )
    every = grid.read(Cells.analyses(0, grid.n_analyses), expect_spaces=grid.spaces)
    _assert_windows_join_to_reads(grid, None, every, max_cells=37)


def test_n_rides_with_its_rows(tmp_path) -> None:
    writer = RaggedCSRWriter(N_VARIANTS)
    writer.add_analysis(
        np.array([2, 5], np.int32),
        np.array([1.0, 2.0], np.float32),
        np.array([0.5, 0.25], np.float32),
        n=np.array([1000, 2000], np.uint32),
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    encoding = StoreEncoding(
        z=ENCODING.z, se=ENCODING.se, eaf=EafEncoding(kind="absent"), n=_n_encoding()
    )
    writer.flush(tmp_path, encoding)
    csr = CsrReader.open(tmp_path, encoding, requires_mask=False, identity=BARE)
    assert csr.read(Cells.analysis(0), expect_spaces=csr.spaces)["n"].tolist() == [1000.0, 2000.0]
    assert csr.read(Cells.positions(np.array([1])), expect_spaces=csr.spaces)["n"].tolist() == [
        2000.0
    ]
    grid = DenseGridReader.open(
        _write_dense(tmp_path / "g", TABLE), ENCODING, requires_mask=True, identity=BARE
    )
    assert "n" not in grid.read(Cells.analysis(0), expect_spaces=grid.spaces)


def _n_encoding():
    from opengwasdb.store_reader.encoding.plan import NEncoding

    return NEncoding()


# ── the Indexed Variant Subset adapter ───────────────────────────────────────


def test_a_subset_inspects_exactly_as_its_dense_release(
    dense_residual, dense_residual_subset: str
) -> None:
    release, _observed, _panel, imputed = dense_residual
    store = open_store(release.store)
    subset = SubsetReader.open(release.store, dense_residual_subset)
    grid = DenseGridReader.open(store.arrays(mode="r"), store.manifest.encoding)
    variants = np.array(_subset_rows(imputed))
    for analysis in range(grid.n_analyses):
        mine = subset.inspect(Cells.analysis(analysis), expect_spaces=subset.spaces)
        theirs = grid.inspect(Cells.cross(variants, [analysis]), expect_spaces=grid.spaces)
        assert mine.variant_index.tolist() == theirs.variant_index.tolist()
        assert mine.state.tolist() == theirs.state.tolist()
        for plane in ("z", "se", "eaf"):
            assert np.array_equal(
                getattr(mine, plane), getattr(theirs, plane), equal_nan=True
            ), plane
        read = subset.read(Cells.analysis(analysis), expect_spaces=subset.spaces)
        assert read["variant_index"].tolist() == [
            int(v) for v, s in zip(theirs.variant_index, theirs.state, strict=True) if s != 0
        ]


def test_a_subset_refuses_an_analysis_outside_its_axis_with_index_error(
    dense_residual, dense_residual_subset: str
) -> None:
    """The same `IndexError` every other reader raises (issue #393)."""
    subset = SubsetReader.open(dense_residual[0].store, dense_residual_subset)
    with pytest.raises(IndexError, match="Analysis index"):
        subset.read(Cells.analysis(-1), expect_spaces=subset.spaces)


# ── a non-canonical missing marker (spec §15) ────────────────────────────────

#: A float16 NaN other than `np.nan`'s 0x7e00: a payload a reader must refuse.
PAYLOAD_NAN = 0x7E01


def _plant_payload(array: zarr.Array, index: tuple[int, ...]) -> None:
    """Write `PAYLOAD_NAN`'s bits into one cell of a float16 plane, and check they stuck."""
    array[index] = np.array([PAYLOAD_NAN], np.uint16).view(np.float16)[0]
    assert int(np.asarray(array[index]).view(np.uint16)) == PAYLOAD_NAN


@pytest.mark.parametrize("layout", ["dense", "csr"])
def test_a_non_canonical_marker_is_refused_and_inspect_counts_it(tmp_path, layout) -> None:
    # Both markers set, so the cell is missing by every other rule: only its payload is wrong.
    reader = _readers(tmp_path, (*TABLE, Cell(6, 2, NAN, NAN, NAN, 0)))[layout]
    if layout == "dense":
        _plant_payload(zarr.open_group(tmp_path / "grid.zarr", mode="r+")["se"], (6, 2))
    else:
        ragged = zarr.open_group(tmp_path / "csr" / RAGGED_ZARR_PATH, mode="r+")
        start = int(np.asarray(ragged["offsets"][2]))
        _plant_payload(ragged["se"], (start + 1,))  # Analysis 2 holds variants 5 and 6
    with pytest.raises(InvalidAssociations, match="non_canonical"):
        reader.read(Cells.analysis(2), expect_spaces=reader.spaces)
    assert (
        reader.inspect(Cells.analysis(2), expect_spaces=reader.spaces)
        .tally()
        .count(State.NON_CANONICAL)
        == 1
    )
    assert reader.read(
        Cells.analysis(0), expect_spaces=reader.spaces
    ).count  # a region without the cell still reads


def _alid_list(path: Path, alids: list[str]) -> Path:
    path.write_text("\n".join(alids) + "\n", encoding="utf-8")
    return path


# ── residual SE: every adapter decodes SE through the frequency it reads ─────
#
# Residual SE (ADR 0037 §3) is predicted from EAF, so each region reads the
# imputed mask, then EAF with the panel substituted on imputed cells, then SE
# from that one EAF read (#253). These pin, for the Dense, CSR and subset adapters
# and each region kind, that the shared read lines up (and, on a subset, is read
# once): observed cells carry the cohort's frequency and imputed ones the panel's,
# `observed_only` cuts every column together, and a missing grid cell drops out
# rather than shifting its neighbours' frequencies.

_EAF_ARRAYS = ("eaf", "eaf_baseline", "imputed")


def _observed_z(row: int) -> float:
    """The residual Dense source's z: 8 on every 50th variant, 1 elsewhere."""
    return 8.0 if row % 50 == 0 else 1.0


class _Release(NamedTuple):
    store: Path
    analysis: dict[str, int]  # Analysis ID -> index
    alid: dict[int, str]  # variant index -> ALID


def _release(store: Path) -> _Release:
    with query_store(store) as query:
        return _Release(
            store,
            {row["analysis_id"]: i for i, row in query.analyses_table().items()},
            {i: row["alid"] for i, row in query.variants_table().items()},
        )


def _grid(store: Path, component: str = "") -> DenseGridReader:
    release = open_store(store / component if component else store)
    return DenseGridReader.open(release.arrays(mode="r"), release.manifest.encoding)


def _sequence(store: Path, *, requires_mask: bool | None = None) -> CsrReader:
    reader = CsrReader.open(store, requires_mask=requires_mask)
    reader.open_variant_index(len(_release(store).alid))
    return reader


@pytest.fixture(scope="module")
def dense_residual(tmp_path_factory: pytest.TempPathFactory):
    store, observed, panel = residual_stores.dense_completed(
        tmp_path_factory.mktemp("residual_dense")
    )
    imputed = np.asarray(zarr.open_group(store / "data.zarr", mode="r")["imputed"][:], bool)
    return _release(store), observed, panel, imputed


@pytest.fixture(scope="module")
def dense_residual_subset(dense_residual, tmp_path_factory: pytest.TempPathFactory) -> str:
    """An Indexed Variant Subset of the residual release, over imputed and observed rows."""
    release, _observed, _panel, imputed = dense_residual
    path = tmp_path_factory.mktemp("residual_subset") / "list.txt"
    alids = [release.alid[r] for r in _subset_rows(imputed)]
    _build(release.store, "residual", _alid_list(path, alids))
    return "residual"


def _subset_rows(imputed: np.ndarray) -> list[int]:
    """The subset's rows: observed ones and the first three imputed in Analysis 1."""
    return sorted({0, 1, 50, *np.flatnonzero(imputed[:, 1])[:3].tolist()})


@pytest.fixture(scope="module")
def ragged_residual(residual_ragged_scenario: RaggedResidualScenario):
    """The session's residual Ragged release, which no test here writes to."""
    return residual_ragged_scenario, _release(residual_ragged_scenario.completed)


def test_the_residual_releases_are_residual_and_impute(dense_residual, ragged_residual) -> None:
    release, observed, panel, imputed = dense_residual
    manifest = StoreManifest.load(release.store)
    assert manifest.encoding.se.is_residual and imputed.any()
    root = zarr.open_group(release.store / "data.zarr", mode="r")
    assert np.all(np.asarray(root["se"][:])[imputed] != 0), "imputed cells carry se codes"
    # An imputed cell's raw EAF is the absent code: only the panel substitution
    # gives it a frequency, and the panel differs from the cohort's.
    assert np.all(np.asarray(root["eaf"][:])[imputed] == EAF_ABSENT)
    observed_row = int(np.argmax(~imputed[:, 1]))
    assert not np.isclose(panel[observed_row], observed[observed_row])
    scenario, _ = ragged_residual
    encoding = StoreManifest.load(scenario.completed).encoding
    assert encoding.se.is_residual and encoding.eaf.reference and scenario.result.n_imputed


def _dense_regions(imputed: np.ndarray) -> dict[str, Cells]:
    row = int(np.flatnonzero(imputed[:, 1])[0])
    return {
        "analysis": Cells.analysis(1),
        "variant": Cells.variants([row]),
        "band": Cells.variants(np.arange(imputed.shape[0])),
        "cross": Cells.cross([0, row], [0, 1]),
        "pairs": Cells.pairs(np.array([0, row]), np.array([0, 1])),
    }


def _assert_dense_answers(found, observed, panel, label: str) -> None:
    """Every Dense cell decodes to the source's or the panel's value, by its status."""
    rows = found["variant_index"].astype(np.int64)
    status = found["association_status"]
    is_observed, is_imputed = status == "observed", status == "imputed"
    assert is_observed.any() and np.all(is_observed | is_imputed), label
    np.testing.assert_allclose(found["eaf"][is_observed], observed[rows[is_observed]], rtol=0.02)
    np.testing.assert_allclose(found["eaf"][is_imputed], panel[rows[is_imputed]], rtol=0.02)
    assert np.all(np.isfinite(found["se"])) and np.all(found["se"] > 0), label
    np.testing.assert_allclose(
        found["z"][is_observed], [_observed_z(int(r)) for r in rows[is_observed]], rtol=1e-3
    )


def _assert_observed_only_lockstep(full, filtered, label: str) -> None:
    """`observed_only` drops the imputed rows from every column together."""
    keep = full["association_status"] != "imputed"
    assert keep.any() and not keep.all(), f"{label} must hold observed and imputed rows"
    assert filtered.count == int(keep.sum()), label
    for key in full:
        np.testing.assert_array_equal(full[key][keep], filtered[key], err_msg=f"{label}:{key}")


def test_a_dense_region_decodes_the_source_and_the_panel_unmixed(dense_residual) -> None:
    release, observed, panel, imputed = dense_residual
    grid = _grid(release.store)
    seen_imputed = False
    for name, region in _dense_regions(imputed).items():
        found = grid.read(region, expect_spaces=grid.spaces)
        _assert_dense_answers(found, observed, panel, name)
        seen_imputed |= bool((found["association_status"] == "imputed").any())
        if name in ("analysis", "band", "cross"):
            _assert_observed_only_lockstep(
                found, grid.read(region, observed_only=True, expect_spaces=grid.spaces), name
            )
    assert seen_imputed, "the regions above must reach imputed cells"


def test_a_missing_grid_cell_drops_out_rather_than_shifting_frequencies(tmp_path) -> None:
    """The shared read is the whole column; a mask that slid would hand every
    later cell its neighbour's frequency -- wrong, plausible and silent (#253)."""
    store = residual_stores.dense_observed_missing(tmp_path)
    frequencies = np.linspace(0.05, 0.95, 600, dtype=np.float32)
    grid = _grid(store)
    found = grid.read(Cells.analysis(_release(store).analysis["b"]), expect_spaces=grid.spaces)
    rows = found["variant_index"].tolist()
    assert residual_stores.MISSING_VARIANT - 1 not in rows and len(rows) == 599
    np.testing.assert_allclose(found["eaf"], frequencies[found["variant_index"]], rtol=0.02)


def test_a_subset_reads_once_and_decodes_as_its_release(
    dense_residual, dense_residual_subset, monkeypatch
) -> None:
    release, observed, panel, _imputed = dense_residual
    subset = SubsetReader.open(release.store, dense_residual_subset)
    with chunk_reads(monkeypatch, _EAF_ARRAYS) as reads:
        found = subset.read(Cells.analysis(1), expect_spaces=subset.spaces)
    assert duplicate_chunk_keys(reads) == {}, "the subset re-read EAF chunks"
    _assert_dense_answers(found, observed, panel, "subset")
    _assert_observed_only_lockstep(
        found,
        subset.read(Cells.analysis(1), observed_only=True, expect_spaces=subset.spaces),
        "subset",
    )


def _csr_regions(release: _Release, reader: CsrReader) -> dict[str, Cells]:
    first = int(
        reader.read(Cells.analysis(release.analysis["a"]), expect_spaces=reader.spaces)[
            "variant_index"
        ][0]
    )
    start, end = reader.structure.span(
        release.analysis["b"], expect_space=reader.structure.spaces.analysis
    )
    return {
        "analysis": Cells.analysis(release.analysis["b"]),
        "analyses": Cells.analyses([release.analysis["b"]]),
        "cross": Cells.cross([first], [release.analysis["b"]]),
        "positions": Cells.positions(np.arange(start, end)),
    }


def test_a_csr_region_decodes_the_source_and_the_panel_unmixed(ragged_residual) -> None:
    scenario, release = ragged_residual
    expected, panel = scenario.expected_observed(), scenario.panel_eaf
    analysis_id = {i: a for a, i in release.analysis.items()}
    reader = _sequence(release.store)
    seen_imputed = 0
    for name, region in _csr_regions(release, reader).items():
        found = reader.read(region, expect_spaces=reader.spaces)
        assert found.count, name
        for vi, ai, se, eaf, status in zip(
            found["variant_index"], found["analysis_index"], found["se"], found["eaf"],
            found["association_status"], strict=True,
        ):
            alid = release.alid[int(vi)]
            if status == "missing":
                assert np.isnan(se) and np.isnan(eaf), name
            elif status == "imputed":
                seen_imputed += 1
                np.testing.assert_allclose(eaf, panel[alid], rtol=0.02)
                assert np.isfinite(se) and se > 0
            else:
                want_se, want_eaf = expected[analysis_id[int(ai)]][alid]
                np.testing.assert_allclose(eaf, want_eaf, rtol=0.02)
                np.testing.assert_allclose(se, want_se, rtol=0.02)
    assert seen_imputed, "the regions above must reach imputed cells"
    region = Cells.analysis(release.analysis["b"])
    _assert_observed_only_lockstep(
        reader.read(region, expect_spaces=reader.spaces),
        reader.read(region, observed_only=True, expect_spaces=reader.spaces),
        "csr analysis",
    )


# ── a completed release read directly, without its mask ─────────────────────


def _without_mask(store: Path, components: tuple[str, ...]) -> None:
    """Delete the imputed mask, and the panel frequencies it would key, so the release
    reads like a completion whose panel carried no EAF: nothing else refuses it."""
    for component in components:
        for name in ("imputed", "eaf_reference", "by_variant/imputed"):
            shutil.rmtree(store / component / name, ignore_errors=True)
    path = store / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["encoding"]["eaf"]["reference"] = False
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_a_direct_open_of_a_completed_release_without_its_mask_is_refused(
    dense_residual, ragged_residual, tmp_path
) -> None:
    """The reader infers the requirement from the release itself; no caller has to ask."""
    dense = Path(shutil.copytree(dense_residual[0].store, tmp_path / "dense"))
    _without_mask(dense, ("data.zarr",))
    release = open_store(dense)
    assert release.manifest.completion_state.value == "reference_completed"
    with pytest.raises(ValueError, match="carries no imputed mask"):
        DenseGridReader.open(release.arrays(mode="r"), release.manifest.encoding)
    ragged = Path(shutil.copytree(ragged_residual[1].store, tmp_path / "ragged"))
    _without_mask(ragged, (RAGGED_ZARR_PATH,))
    with pytest.raises(ValueError, match="carries no imputed mask"):
        CsrReader.open(ragged)


def test_a_reader_that_cannot_tell_whether_a_mask_is_owed_refuses(tmp_path) -> None:
    """A grid or sequence that records no completion state cannot say whether it owes
    a mask; the caller must."""
    group = _write_dense(tmp_path / "grid.zarr", TABLE)
    with pytest.raises(ValueError, match="cannot tell"):
        DenseGridReader.open(group, ENCODING, identity=BARE)
    csr = _write_csr(tmp_path / "csr", TABLE)  # its writer records the state; drop it
    del zarr.open_group(csr / RAGGED_ZARR_PATH, mode="r+").attrs["completion_state"]
    with pytest.raises(ValueError, match="cannot tell"):
        CsrReader.open(csr, ENCODING, identity=BARE)
