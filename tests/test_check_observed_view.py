"""The Observed-View Check (issue #289, stores ADR 0037).

Every test goes through the CLI or the module's one public entry point. The
fixture pair is the Dense observed -> completed pair of `test_dense_completion`
with an EAF column added, so that all three statistics can be perturbed, and
its expected counts are worked by hand from the source rows and the LD panel
below -- never counted with the code under test.
"""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copytree

import numpy as np
import plane_edits
import pytest
import test_dense_completion as tdc
import zarr
from cli_output import normalize_cli_output
from dense_sources import build_dense_fixture
from format_0_2_3 import component_as_0_2_3
from reader_constants import set_reader_constant
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.dense.complete import complete_dense_store
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.alid_index import MissingAlidIndex
from opengwasdb.store_reader.encoding.planes import DenseSePlane, DenseZPlane
from opengwasdb.validation.observed_view import check_observed_view

HEADER = tdc.SOURCE_HEADER + "\teaf"
# The `test_dense_completion` source, one frequency per row. Five distinct variants
# (1:1000000:A:G is observed by both Analyses), six observed cells, two Analyses.
EAFS = ["0.30", "0.31", "0.32", "0.34", "0.36", "0.38"]
ROWS = [f"{row}\t{eaf}" for row, eaf in zip(tdc.SOURCE_ROWS, EAFS, strict=True)]
# The LD panel adds 1:1050000:C:T between the source rows 1:1000000 and 1:1100000, and two
# chr2 rows after every source row. One chunk-row holds the whole source, so its span is the
# whole child and all three inserted rows are examined.
N_PARENT, N_CHILD, N_ANALYSES, N_OBSERVED, N_INSERTED = 5, 8, 2, 6, 3


def _build_pair(root: Path, rows: list[str], panel: Path) -> tuple[Path, Path]:
    source = root / "associations.tsv"
    source.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    observed, completed = root / "obs.opengwasdb", root / "comp.opengwasdb"
    build_dense_fixture(
        [source], observed, store_id="test", release_id="obs-v1", reference_assembly="GRCh38"
    )
    complete_dense_store(
        observed, completed, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"),
    )
    return observed, completed


@pytest.fixture(scope="module")
def _pair_seed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("observed-view-pair")
    return _build_pair(root, ROWS, tdc._make_ld_panel(root))


@pytest.fixture
def pair(tmp_path: Path, _pair_seed: tuple[Path, Path]) -> tuple[Path, Path]:
    observed, completed = _pair_seed
    return (
        copytree(observed, tmp_path / "obs.opengwasdb"),
        copytree(completed, tmp_path / "comp.opengwasdb"),
    )


def _run(source: Path, target: Path, out: Path, *extra: str, seed: int = 7):
    return CliRunner().invoke(
        app,
        ["check-observed-view", str(source), str(target), "--seed", str(seed),
         "--output", str(out), *extra],
    )


def _verdict(result, out: Path) -> dict:
    assert out.exists(), result.output
    return json.loads(out.read_text())


def _cell(store: Path, alid: str, analysis: str) -> tuple[np.ndarray, np.ndarray]:
    found = query_store(store).lookup([alid], [analysis])
    assert len(found["z"]) == 1, f"fixture must observe {alid} in {analysis}"
    return (
        np.array([int(found["variant_index"][0])]),
        np.array([int(found["analysis_index"][0])]),
    )


def _plane(store: Path, cls):
    opened = open_store(store)
    return cls.open(opened.arrays(mode="r+"), opened.manifest.encoding)


def _patch(store: Path, cls, rows, cols, values) -> None:
    """One plane's cells overwritten: a state no writer produces (`plane_edits`)."""
    opened = open_store(store)
    plane_edits.patch(opened.arrays(mode="r+"), opened.manifest.encoding, cls, rows, cols, values)


def _row_of(store: Path, alid: str) -> int:
    from opengwasdb.variants.axis import VariantAxis

    axis = VariantAxis(store)
    try:
        record = axis.by_identifier(alid)
        assert record is not None, f"fixture must hold {alid}"
        return record.variant_index
    finally:
        axis.close()


# --- seam 1: a fixture pair passes -----------------------------------------


def test_a_completed_fixture_pair_passes_with_hand_counted_totals(tmp_path, pair):
    observed, completed = pair
    assert open_store(completed).arrays(mode="r")["imputed"].shape == (N_CHILD, N_ANALYSES)
    out = tmp_path / "verdict.json"

    result = _run(observed, completed, out)

    assert result.exit_code == 0, result.output
    verdict = _verdict(result, out)
    assert json.loads(result.stdout) == verdict
    assert verdict["passed"] is True and verdict["failures"] == []
    assert verdict["seed"] == 7
    assert verdict["axis"]["n_parent"] == N_PARENT
    assert verdict["axis"]["n_child"] == N_CHILD
    assert verdict["axis"]["parent_rows_unmapped"] == 0
    assert verdict["axis"]["order_preserved"] is True
    assert verdict["analyses"]["identical"] is True
    # One parent chunk-row holds the whole grid, so it is every stratum but the boundary one.
    assert verdict["bands_checked"] == 1
    assert verdict["bands_by_stratum"] == {
        "random": 1, "chrom_edge": 1, "final_partial": 1, "writer_band_boundary": 0,
    }
    totals = verdict["totals"]
    assert totals["cells_compared"] == N_PARENT * N_ANALYSES
    assert totals["parent_observed"] == N_OBSERVED
    assert totals["inserted_rows"] == N_INSERTED
    assert all(totals[name] == 0 for name in (
        "z_mismatch", "se_mismatch", "eaf_mismatch", "observed_marked_imputed",
        "observed_missing_in_child", "missing_became_observed", "inserted_observed_cells",
    ))
    assert verdict["max_abs_diff"] == {"z": 0.0, "se": 0.0, "eaf": 0.0}
    assert verdict["source"]["release_id"] == "obs-v1"
    assert verdict["target"]["release_id"] == "comp-v1"
    assert verdict["source"]["store_id"] == verdict["target"]["store_id"] == "test"


# --- seam 2: negative controls ---------------------------------------------


def _perturb_se(store: Path) -> None:
    rows, cols = _cell(store, "1:1000000:A:G", "a1")
    plane = _plane(store, DenseSePlane)
    _patch(store, DenseSePlane, rows, cols, plane.points(rows, cols) * 2.0)


def _point_alids_at_each_others_rows(store: Path, first: bytes, second: bytes) -> None:
    component_as_0_2_3(store)  # the fixed-width pair, a 0.2 release's, is the one corrupted
    alids = np.load(store / "variant_alid_bytes.npy")
    rows = np.load(store / "variant_alid_rows.npy")
    i, j = (int(np.flatnonzero(alids == alid)[0]) for alid in (first, second))
    rows[[i, j]] = rows[[j, i]]
    np.save(store / "variant_alid_rows.npy", rows)


def test_a_misaligned_axis_fails_and_still_writes_a_verdict(tmp_path, pair):
    observed, completed = pair
    _point_alids_at_each_others_rows(completed, b"1:900000:A:G", b"1:950000:A:C")
    out = tmp_path / "verdict.json"

    result = _run(observed, completed, out)

    assert result.exit_code == 1, result.output
    verdict = _verdict(result, out)
    assert verdict["passed"] is False
    assert verdict["axis"]["order_preserved"] is False
    assert "order_not_preserved" in verdict["failures"]
    assert verdict["bands_checked"] == 0  # rows that do not line up are not compared


# --- a part that was not compared is unchecked, not zero (issue #375) ------


def _rename_an_alid(store: Path, alid: bytes, replacement: bytes) -> None:
    """Give one indexed row a nearby position's ALID, which no other Store holds.

    The caller moves a position by one base (`1:1100000:A:C` -> `1:1100001:A:C`), so the
    source row finds nothing to map to. The new key sorts between the same neighbours as
    the old one, so the index stays searchable and only that one row's identity moves.
    """
    component_as_0_2_3(store)  # the fixed-width pair, a 0.2 release's, is the one corrupted
    path = store / "variant_alid_bytes.npy"
    alids = np.load(path)
    at = int(np.flatnonzero(alids == alid)[0])
    assert len(replacement) <= alids.dtype.itemsize
    alids[at] = replacement
    np.save(path, alids)


def test_an_unmappable_axis_reports_the_uncompared_counters_as_unchecked(tmp_path, pair):
    """No cell was inspected, so no counter may read as a measured zero (issue #375).

    The completed axis no longer holds one source ALID, so the check cannot line the
    two up and never compares a cell -- and the SE it would have counted is planted
    in exactly that uncompared part. The verdict still fails on the structural count.
    """
    observed, completed = pair
    _perturb_se(completed)
    rows, cols = _cell(observed, "1:1000000:A:G", "a1")
    assert not np.array_equal(
        _plane(observed, DenseSePlane).points(rows, cols),
        _plane(completed, DenseSePlane).points(rows, cols),
    ), "fixture must hold an SE the sample would count"
    _rename_an_alid(completed, b"1:1100000:A:C", b"1:1100001:A:C")
    out = tmp_path / "verdict.json"

    result = _run(observed, completed, out)

    assert result.exit_code == 1, result.output
    verdict = _verdict(result, out)
    assert verdict["passed"] is False
    assert verdict["failures"] == ["parent_rows_unmapped"]
    assert verdict["axis"]["parent_rows_unmapped"] == 1
    assert verdict["bands_checked"] == 0
    assert verdict["bands_by_stratum"] == {
        "random": None, "chrom_edge": None, "final_partial": None,
        "writer_band_boundary": None,
    }
    assert verdict["totals"]["se_mismatch"] is None
    assert all(value is None for value in verdict["totals"].values()), verdict["totals"]
    assert verdict["max_abs_diff"] == {"z": None, "se": None, "eaf": None}


# --- a non-canonical missing marker (spec §15, issue #373) -------------------


def test_a_different_analyses_order_fails(tmp_path, pair):
    observed, completed = pair
    path = completed / "analyses.tsv"
    header, *lines = path.read_text().splitlines()
    assert len(lines) == N_ANALYSES
    path.write_text("\n".join([header, *reversed(lines)]) + "\n")
    out = tmp_path / "verdict.json"

    result = _run(observed, completed, out)

    assert result.exit_code == 1, result.output
    verdict = _verdict(result, out)
    assert verdict["analyses"]["identical"] is False
    assert verdict["failures"] == ["analyses_mismatch"]
    assert verdict["totals"]["se_mismatch"] is None
    assert all(value is None for value in verdict["totals"].values()), verdict["totals"]


# --- an infinite value is a value (issue #337) -----------------------------


# --- seam 3: refusals ------------------------------------------------------


def _assert_refused(result, out: Path, reason: str) -> None:
    assert result.exit_code == 2, result.output
    assert reason in normalize_cli_output(result.output)
    assert not out.exists(), "nothing was checked, so no verdict is written"


def test_a_ragged_source_with_a_dense_target_is_refused(tmp_path, pair):
    import test_ragged_completion as trc

    from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd

    ragged = tmp_path / "ragged.opengwasdb"
    build_ragged_from_besd(
        trc._make_besd_fixture(tmp_path), ragged, store_id="r", release_id="r1", tissue="Blood",
        association_coverage="cis_and_signals",
    )
    out = tmp_path / "verdict.json"

    _assert_refused(_run(ragged, pair[1], out), out, "mixed-layout pair")


def test_a_hybrid_root_is_checked_rather_than_refused(tmp_path):
    # A Hybrid pair with no crossover and one Overflow association that stays put; the
    # Hybrid check itself is tested in `test_observed_view_hybrid`.
    import test_hybrid_completion as thc

    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

    hybrid, completed = thc._build_source(tmp_path), tmp_path / "comp.opengwasdb"
    complete_hybrid_store(
        hybrid, completed, PanelSource(thc._make_ld_panel(tmp_path)), CompletionOptions(min_cor=0.0)
    )
    out = tmp_path / "verdict.json"

    result = _run(hybrid, completed, out)

    assert result.exit_code == 0, result.output
    verdict = _verdict(result, out)
    assert verdict["layout"] == "hybrid"
    assert verdict["components"]["overflow"]["n_child_associations"] == 1


def test_a_reference_completed_source_is_refused(tmp_path, pair):
    _, completed = pair
    out = tmp_path / "verdict.json"

    _assert_refused(
        _run(completed, completed, out), out,
        "is not Observed-Only (completion_state=reference_completed)",
    )


# --- seam 4: strata --------------------------------------------------------

# 12 source rows on chr1 with LD-panel rows interleaved, so a child row is not its parent row:
#   child row  0  1  2  3* 4  5  6  7  8  9* 10 11 12* 13 14 15* 16*   (* panel-only)
#   parent row 0  1  2     3  4  5  6  7     8  9     10 11
# at positions 900000 + 20000 * i (i < 10), 1110000 and 1120000; the panel adds 1:950000:A:C,
# 1:1050000:C:T and 1:1100000:A:C inside the span and two chr2 rows after it.
_STRATA_POSITIONS = [900_000 + 20_000 * i for i in range(10)] + [1_110_000, 1_120_000]


def _small_chunked_pair(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, positions: list[int]
) -> tuple[Path, Path]:
    """The geometry of `test_a_dense_completion_writes_whole_shards`, with a wider axis.

    Parent chunk-rows of 2 rows; the child shard is 4 rows and the writer's memory target
    6 rows, so the writer band is one 4-row shard. The check reads that off the child, so
    the patch must still be in place when it runs.
    """
    from dense_sources import build_dense_fixture

    import opengwasdb.layouts.dense.complete as complete_module
    import opengwasdb.store_reader.layout as layout_module

    set_reader_constant(monkeypatch, layout_module, "DENSE_SHARD_SHAPE", (4, 2))
    set_reader_constant(monkeypatch, layout_module, "DENSE_CHUNK_SHAPE", (2, 1))
    monkeypatch.setattr(complete_module, "DEFAULT_CHUNK_SHAPE", (2, 1))
    monkeypatch.setattr(complete_module, "_BAND_ROWS", 6)
    rows = [
        f"a1\tp1\tTrait\tTrait primary\t1\t{pos}\tA\tG\t2.0\t0.1\trs{i}\tsd\t0.3"
        for i, pos in enumerate(positions)
    ]
    source = tmp_path / "associations.tsv"
    source.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    observed, completed = tmp_path / "obs.opengwasdb", tmp_path / "comp.opengwasdb"
    build_dense_fixture(
        [source], observed, store_id="s", release_id="obs",
        reference_assembly="GRCh38", chunk_shape=(2, 1),
    )
    complete_dense_store(
        observed, completed, PanelSource(tdc._make_ld_panel(tmp_path), ancestry="EUR"),
        CompletionOptions(min_cor=0.0),
    )
    # The patched shard shape reached the writer AND is the one the readers will check: a
    # patch that missed one side would build the fixture at another geometry (#475).
    z = zarr.open_group(str(completed / "data.zarr"), mode="r")["z"]
    assert (z.shards[0], z.chunks[0]) == (4, 2)  # rows: the patch reached the writer
    return observed, completed


@pytest.fixture
def small_chunked_pair(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    return _small_chunked_pair(monkeypatch, tmp_path, _STRATA_POSITIONS)


def _observe_child_row(store: Path, row: int) -> None:
    rows, cols = np.array([row]), np.array([0])
    _patch(store, DenseZPlane, rows, cols, np.array([2.5], dtype=np.float32))
    _patch(store, DenseSePlane, rows, cols, np.array([0.3], dtype=np.float32))


def test_sampling_the_whole_grid_examines_every_inserted_row(small_chunked_pair):
    """Child rows 3, 9, 12, 15, 16 are inserted. Chunk-rows of two source rows put 12
    between chunk-rows, where a span ending at a chunk-row's last mapped row never looks."""
    observed, completed = small_chunked_pair
    assert _row_of(completed, "1:950000:A:C") == 3, "fixture must interleave panel rows"
    _observe_child_row(completed, 12)

    verdict = check_observed_view(observed, completed, seed=1, n_random=1000).record

    assert verdict["totals"]["inserted_observed_cells"] == 1
    assert "inserted_observed_cells" in verdict["failures"]


# --- seam 5: wide ALIDs ----------------------------------------------------

#: A 40-base substitution: 1:1150000:ACGT...:TGCA... is 92 bytes, wider than the
#: 32-byte index key. Not an indel, which an association TSV cannot place (ADR 0079).
_LONG_ALLELE = "ACGT" * 10
_LONG_OTHER = "TGCA" * 10


def _with_a_long_substitution(root: Path) -> tuple[Path, Path]:
    long_row = (
        f"a1\tp1\tHeight\tHeight primary\t1\t1150000\t{_LONG_ALLELE}\t{_LONG_OTHER}"
        "\t1.2\t0.3\trsL\tsd\t0.4"
    )
    return _build_pair(root, [*ROWS, long_row], tdc._make_ld_panel(root))


def test_a_parent_row_wider_than_the_alid_index_is_mapped_not_unmapped(tmp_path):
    """A 0.2 pair's fixed-width index leaves the long ALID out, and the check reads it
    from the table: the row is mapped."""
    observed, completed = _with_a_long_substitution(tmp_path)
    for store in (observed, completed):
        component_as_0_2_3(store)
    indexed = len(np.load(observed / "variant_alid_bytes.npy"))
    assert indexed == N_PARENT, "fixture must leave the long ALID out of the index"
    unindexed = 1

    verdict = check_observed_view(observed, completed, seed=1).record

    assert verdict["axis"]["n_parent"] == N_PARENT + 1
    assert verdict["axis"]["parent_rows_unmapped"] == 0
    assert verdict["axis"]["parent_rows_unindexed"] == unindexed
    assert verdict["axis"]["child_rows_unindexed"] == unindexed
    assert verdict["axis"]["order_preserved"] is True
    assert verdict["totals"]["parent_observed"] == N_OBSERVED + 1
    assert verdict["passed"], verdict["failures"]


def test_a_store_missing_its_alid_index_is_refused_not_scanned(pair):
    """Every readable version carries an ALID index. A Store missing its own is
    incomplete, and the check refuses it by naming the files (#467 review); it once
    mapped every row by scanning the table."""
    observed, completed = pair
    store = observed
    component_as_0_2_3(store)
    (store / "variant_alid_bytes.npy").unlink()

    with pytest.raises(MissingAlidIndex, match="variant_alid_bytes.npy"):
        check_observed_view(observed, completed, seed=1)


def test_an_axis_rows_that_fails_to_open_closes_its_axis(monkeypatch, tmp_path):
    """`_AxisRows` holds the Variant Axis its ALID index reads through; when `__init__` raises
    nobody holds the object, so it must release the axis (ogquery 0.2 `close()`) itself."""
    from types import SimpleNamespace

    from opengwasdb.validation import observed_view

    closed = []

    class Index:
        def unindexed_rows(self, n_rows):
            raise RuntimeError("index unreadable")

    axis = SimpleNamespace(alid_index=Index(), close=lambda: closed.append(True))
    store = SimpleNamespace(shared_root=tmp_path, variant_axis=lambda aliases: axis)
    monkeypatch.setattr(observed_view, "open_store", lambda path: store)

    with pytest.raises(RuntimeError, match="index unreadable"):
        observed_view._AxisRows(tmp_path, 3)
    assert closed == [True]
