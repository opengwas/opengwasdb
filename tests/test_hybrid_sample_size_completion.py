"""`complete-hybrid` completes both components of a Hybrid that keeps per-variant N, reads
the Overflow's N once in bands across workers, and leaves each named Analysis uncompleted
as its record says (#586, ADR 0117). The study is `hybrid_sample_size_study`'s.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.model.analyses import read_analysis_records
from opengwasdb.store_reader.encoding.plan import N_MISSING
from opengwasdb.store_reader.hybrid import dense_component_path
from tests.cpra_stores import analyses_column, set_analyses_cells
from tests.dbsnp_writer_fixtures import genome as genome
from tests.dbsnp_writer_fixtures import study_dbsnp
from tests.hybrid_sample_size_study import (
    DENSE_N,
    OVERFLOW_N,
    STUDY_COUNTS,
    _completed,
    _completion_panel,
    _copy,
    _failed,
    dense_cpras,
    dense_n,
    overflow_n,
)
from tests.hybrid_sample_size_study import store as store
from tests.sample_size_fixtures import manifest_of

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


def test_complete_hybrid_completes_both_components_with_n(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#587's third criterion. `complete-hybrid` fits each flagged Analysis's Dense
    Component tags at their stored N; the completed Dense Component's grid holds each
    observed cell's source N, a crossover's Overflow N included, and the missing code at
    every fill; and the rebuilt Overflow's `n` plane holds the N of every row it keeps."""
    from opengwasdb.completion import block
    from opengwasdb.validation import validate_store
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    fitted: dict[tuple[int, int], float] = {}
    kernel = block.complete_block_for_analysis

    def spy(z, se, eaf, positions, *args, n_dense=None, **kwargs):
        if n_dense is not None:
            fitted.update({
                (int(p), round(float(abs(z_)), 3)): float(n)
                for p, n, z_ in zip(positions, n_dense, z, strict=True) if np.isfinite(z_)
            })
        return kernel(z, se, eaf, positions, *args, n_dense=n_dense, **kwargs)

    monkeypatch.setattr(block, "complete_block_for_analysis", spy)
    out = _completed(store, tmp_path, genome)
    # The fit was given `vary`'s Dense N at its tags (its 3000 and 1000 among them).
    assert {1000.0, 2000.0, 3000.0} <= set(fitted.values())
    assert "1:100003:T:C" in dense_cpras(out), "fixture: the panel extended the component"
    grid = dense_n(out)
    want_dense = {
        analysis: {**cells, **({"1:100003:T:C": 6000} if analysis == "cross" else {})}
        for analysis, cells in DENSE_N.items()
    }
    for analysis, cells in want_dense.items():
        held = {c: n for c, n in grid[analysis].items() if n != N_MISSING}
        assert held == {c: n for c, n in cells.items() if n != N_MISSING}, analysis
    imputed = _imputed_dense_cells(out)
    for analysis, cells in grid.items():
        assert all(cells[c] == N_MISSING for c in imputed[analysis]), analysis
    assert set(imputed["cross"]) == {"1:100009:G:A", "1:100011:C:T"}, "fixture: cross is filled"
    overflow = overflow_n(out)
    want_overflow = {**OVERFLOW_N, "cross": {}}  # its one Overflow row crossed over
    for analysis, cells in want_overflow.items():
        assert overflow[analysis] == cells, analysis
    assert overflow["const"] == {}, "const's Overflow row crossed over too"
    assert validate_store(out).errors == []
    _assert_column_parts_write_the_n_a_whole_band_does(store, tmp_path, genome, monkeypatch)


def _assert_column_parts_write_the_n_a_whole_band_does(
    store: Path, tmp_path: Path, genome: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#599 review round 2: a band split by column shard writes its planes a part at a
    time, but the `n` grid, narrower than the planes, a band at a time from its parts'
    columns of it. In shards two Analyses wide, a band in parts writes the completed Dense
    Component a band written whole does, its `n` grid among it."""
    from reader_constants import set_reader_constant

    import opengwasdb.layouts.dense.complete as dense_complete
    import opengwasdb.store_reader.layout as layout_module
    from tests.cpra_stores import zarr_values

    set_reader_constant(monkeypatch, layout_module, "DENSE_SHARD_SHAPE", (2, 2))
    set_reader_constant(monkeypatch, layout_module, "DENSE_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "DEFAULT_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "_BAND_ROWS", 2)
    whole = _completed(store, tmp_path, genome, "whole.opengwasdb")
    sizes: list[int] = []
    real = dense_complete._write_band_sizes

    def spied(plan: Any, band: int, r0: int, r1: int) -> None:
        sizes.append(len([p for p in plan.parts if p.j1 > p.j0]))
        real(plan, band, r0, r1)

    monkeypatch.setattr(dense_complete, "_write_band_sizes", spied)
    monkeypatch.setattr(dense_complete, "_PART_SHARDS", 1)
    parts = _completed(store, tmp_path, genome, "parts.opengwasdb")
    grid = zarr.open_group(str(parts / "dense" / "data.zarr"), mode="r")
    assert grid["n"].shape[1] < grid["z"].shape[1], "fixture: the n grid is narrower"
    assert sizes and max(sizes) >= 2, "fixture: a band's n rows from two parts"
    assert zarr_values(parts / "dense") == zarr_values(whole / "dense")
    assert zarr_values(parts) == zarr_values(whole)


def test_complete_hybrid_reads_the_overflow_once_for_its_largest_n(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each Analysis's reference N is the largest N it stores in either component (#587),
    and the Overflow's is taken in the completion's one decode of the Overflow, never in a
    pass of its own (#593): every source read is counted by component, plane and phase, and
    no phase but the decode reads a plane of the Overflow's associations, its `n` among
    them. `cross`'s largest is its Overflow's 6,000, above its Dense Component's 5,000, and
    is the N it is completed at; `vary`'s, the Dense Component's 3,000, is read from the
    grid; and an N code no count spells, in the Overflow, is refused before any block runs,
    as the decode refuses it."""
    from benchmarks.benchmark_hybrid_finalisation import counting_source_reads
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_cpra_completion import _project_on_the_first_eigenvector
    from tests.test_cpra_hybrid import _require_one_overflow_pass

    _project_on_the_first_eigenvector(monkeypatch)
    plans: list[Any] = []
    real = dense_complete._scoring_plan

    def kept(*args: Any, **kwargs: Any) -> Any:
        plans.append(real(*args, **kwargs))
        return plans[-1]

    monkeypatch.setattr(dense_complete, "_scoring_plan", kept)
    with counting_source_reads(store) as reads:
        out = _completed(store, tmp_path, genome)
    assert "n" in reads.by_plane("overflow"), "fixture: the Overflow keeps N"
    _require_one_overflow_pass(reads, store, "n")
    [plan] = plans
    ids = [a.analysis_id for a in read_analysis_records(store / "analyses.tsv")]
    reference = {ids[i]: n for i, n in plan.reference_n.sizes.items()}
    assert (reference["cross"], reference["vary"]) == (6000.0, 3000.0), reference
    recorded = {a.analysis_id: a.completion_reference_n
                for a in read_analysis_records(out / "analyses.tsv")}
    assert recorded["cross"] == "6000", recorded

    damaged = Path(shutil.copytree(store, tmp_path / "damaged.opengwasdb"))
    plane = zarr.open_array(damaged / "data.zarr" / "ragged" / "n", mode="r+")
    codes = np.asarray(plane[:])
    codes[0] = 0
    plane[:] = codes
    blocks: list[int] = []
    run_block = dense_complete._run_block
    monkeypatch.setattr(dense_complete, "_run_block",
                        lambda *a, **k: blocks.append(1) or run_block(*a, **k))
    with pytest.raises(ValueError, match="n code 0, which is no sample size"):
        _completed(damaged, tmp_path / "again", genome)
    assert blocks == []


def _complete_not_imputing(
    store: Path, genome: Path, tmp_path: Path, named: dict[str, str] | str,
    out: str = "completed",
) -> tuple[Path, Any]:
    """`complete-hybrid --not-imputed` of ``store``, the named Analyses and reasons in a
    JSON file (``named`` as text is written as it is): the destination and the CLI's
    result."""
    notes = tmp_path / f"{out}.not-imputed.json"
    notes.write_text(named if isinstance(named, str) else json.dumps(named), encoding="utf-8")
    panel = tmp_path / "panel"
    if not panel.exists():
        _completion_panel(panel)
    dst = tmp_path / f"{out}.opengwasdb"
    result = CliRunner().invoke(app, [
        "complete-hybrid", str(store), str(dst), "--ld-panel", str(panel),
        "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)),
        "--not-imputed", str(notes),
    ])
    return dst, result


def test_complete_hybrid_leaves_each_named_analysis_uncompleted(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's ruling of 14 Dec (#579): an Analysis whose `n` counts studies is not
    completed. `--not-imputed` leaves it Observed-Only inside the completed release: no
    imputed cell, `completed_against` and `completion_reference_n` blank, while every
    other Analysis is completed; both manifests record it, with its reason, in
    `provenance.completion.not_imputed`, which is the evidence `validate` reads."""
    from opengwasdb.validation import validate_store
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    out, result = _complete_not_imputing(store, genome, tmp_path, {"cross": STUDY_COUNTS})
    assert result.exit_code == 0, (result.output, result.exception)
    against = analyses_column(out, "completed_against")
    assert against["cross"] == "" and against["vary"] == "EUR", against
    assert analyses_column(out, "completion_n_imputed_total")["cross"] == "0"
    assert analyses_column(out, "completion_reference_n")["cross"] == ""
    # Completed, cross holds two fills (test_complete_hybrid_completes_both_components_with_n).
    assert _imputed_dense_cells(out)["cross"] == [], "cross is left Observed-Only"
    record = [{"analysis_id": "cross", "reason": STUDY_COUNTS}]
    for component in (out, dense_component_path(out)):
        assert manifest_of(component)["provenance"]["completion"]["not_imputed"] == record
    assert validate_store(out).errors == []


def _edit_completion(copy: Path, change: Any) -> None:
    """``change`` both manifests' `provenance.completion`."""
    for component in (copy, dense_component_path(copy)):
        path = component / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        change(manifest["provenance"]["completion"])
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _forget_not_imputed(copy: Path) -> None:
    _edit_completion(copy, lambda completion: completion.pop("not_imputed"))


def _forget_the_root_record(copy: Path) -> None:
    path = copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["provenance"]["completion"].pop("not_imputed")
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _name_a_completed_analysis(copy: Path) -> None:
    _edit_completion(copy, lambda completion: completion["not_imputed"].append(
        {"analysis_id": "vary", "reason": STUDY_COUNTS}))


def _name_an_unknown_analysis(copy: Path) -> None:
    _edit_completion(copy, lambda completion: completion["not_imputed"].append(
        {"analysis_id": "ghost", "reason": STUDY_COUNTS}))


def _name_one_twice(copy: Path) -> None:
    """A blank reason hidden behind a valid one for the same id (review, fix round 1)."""
    _edit_completion(copy, lambda completion: completion["not_imputed"].insert(
        0, {"analysis_id": "cross", "reason": " "}))


def _leave_a_fully_observed_analysis_unrecorded(copy: Path) -> None:
    """`vary` holds no imputed and no missing cell (the fixture says so): blanked, it is an
    eligible Analysis left uncompleted with nothing for the attempt counts to miss, which
    only the routing rule can see (review, fix round 1)."""
    assert analyses_column(copy, "completion_n_missing_total")["vary"] == "0", "fixture"
    assert analyses_column(copy, "completion_n_imputed_total")["vary"] == "0", "fixture"
    set_analyses_cells(copy, "completed_against", "", only="vary")
    set_analyses_cells(copy, "completion_reference_n", "", only="vary")


ROUTING = "completion.not_imputed"


@pytest.mark.parametrize(("break_it", "expected"), [
    (_forget_not_imputed, {ROUTING: "'cross'", "completion.quality_counts": "analysis 1:"}),
    (_forget_the_root_record, {ROUTING: "Dense Component"}),
    (_name_a_completed_analysis, {ROUTING: "'vary'"}),
    (_name_an_unknown_analysis, {ROUTING: "'ghost'"}),
    (_name_one_twice, {ROUTING: "more than once"}),
    (_leave_a_fully_observed_analysis_unrecorded, {ROUTING: "'vary'"}),
], ids=["no-record", "no-root-record", "names-a-completed", "names-unknown", "names-twice",
        "fully-observed-unrecorded"])
def test_validate_holds_an_uncompleted_analysis_to_its_record(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    break_it: Any, expected: dict[str, str],
) -> None:
    """Routing has a rule of its own, `completion.not_imputed` (#579, fix round 1): an
    Analysis the ancestry filter admits and the release leaves uncompleted is named in both
    manifests' `not_imputed`, identically; without it the release fails as a broken filter
    would, cells to miss or none. A record naming an Analysis twice, one the release does
    not hold, or one that was completed after all fails it too. The intact release passes."""
    from opengwasdb.validation import validate_store
    from opengwasdb.validation.rule import Severity
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    out, result = _complete_not_imputing(store, genome, tmp_path, {"cross": STUDY_COUNTS})
    assert result.exit_code == 0, (result.output, result.exception)
    assert validate_store(out).errors == [], "fixture: the intact release validates"
    break_it(out)
    failed = [(f.rule, f.message) for f in validate_store(out).findings
              if f.severity is Severity.ERROR]
    for rule, text in expected.items():
        assert any(name == rule and text in message for name, message in failed), failed
    assert {name for name, _message in failed} <= {*expected, "completion.quality_counts"}, failed


@pytest.mark.parametrize(("named", "refusal"), [
    ({"nobody": STUDY_COUNTS}, "'nobody'"),
    ({"cross": " "}, "reason"),
    ('{"cross": " ", "cross": "' + STUDY_COUNTS + '"}', "more than once"),
])
def test_complete_hybrid_refuses_a_not_imputed_list_it_cannot_honour(
    store: Path, genome: Path, tmp_path: Path, named: dict[str, str] | str, refusal: str,
) -> None:
    """An id the source does not hold, one named with no reason, or one named twice (a
    blank reason hidden behind a valid one, which a JSON object would keep only the last
    of) is refused before anything is written."""
    from tests.cli_output import normalize_cli_output

    out, result = _complete_not_imputing(store, genome, tmp_path, named)
    assert result.exit_code != 0
    said = normalize_cli_output(str(result.exception) + result.output)
    assert refusal in said, (result.output, result.exception)
    assert not out.exists()


def _imputed_dense_cells(store: Path) -> dict[str, list[str]]:
    """Each Analysis's imputed Dense Component cells, by CPRA."""
    ids = list(analyses_column(store, "analysis_id"))
    codes = np.asarray(
        zarr.open_group(dense_component_path(store) / "data.zarr", mode="r")["r2_pred"]
    )
    cpras = dense_cpras(store)
    return {
        analysis: [cpras[r] for r in np.flatnonzero(codes[:, j] != 255).tolist()]
        for j, analysis in enumerate(ids)
    }


#: The contract bundle's Hybrid, whose SE the joint fit codes `int8_residual`.
CONTRACT_HYBRID = (
    Path(__file__).parent / "store_reader_contract" / "0.4.0" / "releases" / "hybrid_observed"
)


def test_a_hybrid_keeping_n_keeps_its_residual_se_and_validates(tmp_path: Path) -> None:
    """The contract world's `b` keeps its N (all on the panel): its Hybrid declares the two
    halves beside `int8_residual` SE, ogquery opens it, and `ogdb validate` accepts it."""
    from ogquery.csr import RaggedCSRReader

    root, dense = manifest_of(CONTRACT_HYBRID), manifest_of(dense_component_path(CONTRACT_HYBRID))
    assert root["encoding"]["se"]["kind"] == "int8_residual"
    assert dense["encoding"]["se"] == root["encoding"]["se"]
    index = list(analyses_column(CONTRACT_HYBRID, "analysis_id")).index("b")
    assert dense["encoding"]["n_grid"] == {"kind": "uint32", "analysis_index": [index]}
    assert root["encoding"]["n"] == {"kind": "uint32"} and "n" not in dense["encoding"]
    n = RaggedCSRReader(CONTRACT_HYBRID).n_slice(0, 10**9)
    assert len(n) and np.isnan(n).all()  # `b` has no Overflow row, and only `b` keeps N
    assert _failed(_copy(CONTRACT_HYBRID, tmp_path)) == set()


def test_the_largest_n_of_decoded_counts_is_the_largest_of_their_codes() -> None:
    """A Hybrid completion takes each Analysis's largest Overflow N from its decode (#593):
    the counts the Store Reader decodes the codes to, exactly, in `float64`, NaN for the
    missing code. Their maximum is the maximum `sequence_largest_sample_sizes` takes over
    the codes, as `int64`, an Analysis holding none absent, whatever the pieces: in
    `analysis_index` order, as a decode reads them, or shuffled. A count no code spells --
    0, a fraction, above `N_MAX` -- is refused by Analysis, never read as one; the codes'
    own refusal is unchanged."""
    from ogquery.encoding.codec import decode_sample_sizes

    from opengwasdb.store.largest_sample_size import LargestSampleSizes
    from opengwasdb.store_reader.encoding.plan import N_MAX

    rng = np.random.default_rng(593)
    analysis = np.sort(rng.integers(0, 7, 5_000))
    codes = rng.integers(1, 3_000_000, 5_000).astype(np.uint32)
    codes[rng.random(5_000) < 0.3] = N_MISSING
    codes[analysis == 4] = N_MISSING  # one Analysis holding no N
    codes[17] = N_MAX
    by_codes, by_counts = LargestSampleSizes(7), LargestSampleSizes(7)
    for part in np.array_split(np.arange(5_000), 9):
        by_codes.add_codes(analysis[part], codes[part], "codes")
        by_counts.add(analysis[part], decode_sample_sizes(codes[part], "uint32"))
    want = {int(a): float(codes[(analysis == a) & (codes != N_MISSING)].astype(np.int64).max())
            for a in range(7) if a != 4}
    assert by_codes.sizes() == by_counts.sizes() == want
    assert want[int(analysis[17])] == float(N_MAX)
    shuffled, unsorted = rng.permutation(5_000), LargestSampleSizes(7)
    for part in np.array_split(shuffled, 9):
        unsorted.add(analysis[part], decode_sample_sizes(codes[part], "uint32"))
    assert unsorted.sizes() == want
    for bad in (0.0, 2.5, float(N_MAX) + 1, -3.0):
        counts = np.array([10.0, bad, np.nan])
        with pytest.raises(ValueError, match=r"analysis_index 6 holds N .*no sample size"):
            LargestSampleSizes(7).add(np.array([5, 6, 6]), counts)
    with pytest.raises(ValueError, match="analysis_index 3 holds code 0"):
        LargestSampleSizes(7).add_codes(np.array([3]), np.array([0], dtype=np.uint32), "x")


def test_one_banded_pass_reads_the_grids_floors_and_largest_n_as_a_serial_read(
    store: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A completion reads a Dense grid's observed MAF floors and the largest N of its `n`
    grid in one banded pass before its blocks (`grid_observations`, #599). Split a row a
    band across forked workers, it gives exactly what one whole serial read gives: the
    lowest usable MAF of each Analysis's cells with a Z, and its column's largest N. One
    Analysis's lowest-frequency cell is read with its EAF and no Z, a missing cell, so it
    floors nothing: its floor is its next one, never that cell's."""
    import dataclasses

    from opengwasdb.store import observed_maf_floor
    from opengwasdb.store.largest_sample_size import grid_largest_sample_sizes
    from opengwasdb.store.observed_maf_floor import FloorReader, grid_observations
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.associations import Cells, DenseGridReader

    dense = open_store(dense_component_path(store))
    ids = [a.analysis_id for a in read_analysis_records(store / "analyses.tsv")]
    reader = DenseGridReader.open(dense.arrays(mode="r"), dense.manifest.encoding, source="test")
    whole = reader.inspect(
        Cells.variants(np.arange(reader.n_variants)), expect_spaces=reader.spaces
    ).associations("test")
    z = whole.z.reshape(-1, len(ids)).copy()
    eaf = whole.eaf.reshape(-1, len(ids)).astype(np.float64)
    maf = np.where(np.isnan(z) | np.isnan(eaf), np.inf, np.minimum(eaf, 1 - eaf))
    unique = [c for c in range(len(ids)) if np.isfinite(maf[:, c]).sum() > 1
              and (maf[:, c] == maf[:, c].min()).sum() == 1]
    assert unique, "fixture: an Analysis with one lowest-frequency cell and others"
    hidden = (int(np.argmin(maf[:, unique[0]])), unique[0])
    z[hidden] = np.nan  # its EAF stays: a missing cell, read with a frequency
    eaf[np.isnan(z)] = np.nan
    serial = FloorReader(ids)
    serial.add_grid(eaf)
    largest = grid_largest_sample_sizes(dense)
    assert reader.n_variants > 2 and largest and serial.floors().floors, "fixture"
    assert serial.floors().floors[hidden[1]] > maf[hidden], "fixture: the hidden cell floored"

    class _Hiding:
        """The grid's reader, its cell ``hidden`` read with its EAF and no Z."""

        def __init__(self, real: Any) -> None:
            self.real = real

        def __getattr__(self, name: str) -> Any:
            return getattr(self.real, name)

        def inspect(self, cells: Any, **kwargs: Any) -> Any:
            return _HiddenZ(self.real.inspect(cells, **kwargs), np.asarray(cells.vi),
                            self.real.n_analyses)

    class _HiddenZ:
        def __init__(self, found: Any, rows: np.ndarray, width: int) -> None:
            self.found, self.rows, self.width = found, rows, width

        def associations(self, source: str) -> Any:
            got = self.found.associations(source)
            zz = np.array(got.z).reshape(-1, self.width)
            zz[np.flatnonzero(self.rows == hidden[0]), hidden[1]] = np.nan
            return dataclasses.replace(got, z=zz.reshape(-1))

    real_open = observed_maf_floor.DenseGridReader.open
    monkeypatch.setattr(observed_maf_floor.DenseGridReader, "open",
                        lambda *a, **k: _Hiding(real_open(*a, **k)))

    rows = reader.n_variants
    monkeypatch.setattr(observed_maf_floor, "grid_bands",
                        lambda *a, **k: [(r, r + 1) for r in range(rows)])
    for workers in (1, 3):
        found = grid_observations(dense, ids, floors=True, n_workers=workers)
        assert found.floors == serial.floors(), workers
        assert found.largest == largest, workers
    assert grid_observations(dense, ids, floors=False, n_workers=3).floors is None
    monkeypatch.undo()
    _assert_release_floors_take_the_workers(store, ids, monkeypatch, tmp_path)


def _assert_release_floors_take_the_workers(
    store: Path, ids: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """#599 review round 2: a build records its floors (`release_floors`) over its grid and
    its Overflow, each in a banded pass across the build's workers, and gets what one
    process gets. A window a cell and a band a window, so the Overflow is several bands.

    Review round 3: a floor is a frequency's, so neither pass reads an N: not the Dense
    Component's `n` grid, which the grid pass reduces only for a caller asking its largest
    N, nor the Overflow's `n` plane."""
    from read_counts import counted_reads

    from opengwasdb.store import observed_maf_floor
    from opengwasdb.store.observed_maf_floor import release_floors

    serial = release_floors(store, ids)
    assert serial.floors, "fixture: floors"
    passes: list[tuple[str, int, int]] = []
    real = observed_maf_floor.banded_pass

    def spied(work: Any, bands: Any, n_workers: int, **kwargs: Any) -> Any:
        passes.append((kwargs["what"], n_workers, len(bands)))
        return real(work, bands, n_workers, **kwargs)

    monkeypatch.setattr(observed_maf_floor, "banded_pass", spied)
    monkeypatch.setattr(observed_maf_floor, "_SEQUENCE_WINDOW", 1)
    monkeypatch.setattr(observed_maf_floor, "_SEQUENCE_BAND_WINDOWS", 1)
    with counted_reads(monkeypatch, tmp_path / "floor-reads") as reads:
        assert release_floors(store, ids, n_workers=3) == serial
    for plane in ("dense/data.zarr/z", "data.zarr/ragged/z"):
        assert reads.bytes_read(store, plane) > 0, f"fixture: the floors read {plane}"
    for plane in ("dense/data.zarr/n", "data.zarr/ragged/n"):
        assert (store / plane).exists(), f"fixture: the release keeps {plane}"
        assert reads.bytes_read(store, plane) == 0, f"floors read {plane}"
    assert {what for what, _, _ in passes} == {
        "the observed MAF floors and largest N", "the observed MAF floors of a sequence"}
    assert all(workers == 3 for _, workers, _ in passes), passes
    assert max(n for what, _, n in passes if "sequence" in what) > 1, "fixture: bands"


def _made(directory: Path) -> Path:
    directory.mkdir()
    return directory


def test_a_resume_s_overflow_decode_reduces_no_n_but_still_refuses_a_bad_one(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: a Hybrid completion's resume decodes the Overflow again for its columns
    (`summarise=False`), its largest N already in its checkpoint, so it reduces none: the
    decode of this Overflow, which keeps N, used to take every window's maxima and discard
    them. It still refuses an N that is no sample size, as a fresh decode does, and a
    fresh decode (`summarise`) takes each Analysis's largest Overflow N."""
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.test_cpra_completion import derivations

    derived = derivations(monkeypatch)
    resumed = hybrid_complete._read_overflow_columns(
        store, summarise=False, scratch=_made(tmp_path / "resumed"))
    assert derived == [], "a resume's decode reduced N it discards"
    assert resumed.record.largest is None
    fresh = hybrid_complete._read_overflow_columns(
        store, summarise=True, scratch=_made(tmp_path / "fresh"))
    assert "add" in derived, "fixture: a fresh decode reduces the N its Overflow keeps"
    names = list(analyses_column(store, "analysis_id"))
    assert fresh.record.largest == {
        names.index(name): float(max(sizes.values()))
        for name, sizes in OVERFLOW_N.items() if sizes
    }

    real = hybrid_complete.CsrReader.read

    def zero_n(self: Any, *args: Any, **kwargs: Any) -> Any:
        found = real(self, *args, **kwargs)
        if found.n is not None and (~np.isnan(found.n)).any():
            found.n[np.flatnonzero(~np.isnan(found.n))[0]] = 0.0
        return found

    monkeypatch.setattr(hybrid_complete.CsrReader, "read", zero_n)
    with pytest.raises(ValueError, match="no sample size"):
        hybrid_complete._read_overflow_columns(
            store, summarise=False, scratch=_made(tmp_path / "bad"))


def test_the_overflow_is_decoded_in_bands_across_workers_as_one_process_decodes_it(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: a Hybrid completion's one decode of its Overflow runs as a banded pass
    across the completion's workers, each band whole windows of the reader's: the columns
    written, the variants used, the floors and the largest N are the one-process decode's,
    whatever the split (here a window a cell and a band a window)."""
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.cpra_stores import without_observed_floors

    source = tmp_path / "source.opengwasdb"
    shutil.copytree(store, source)
    without_observed_floors(source)  # built before #568: the decode derives its floors

    def decoded(name: str, workers: int) -> Any:
        return hybrid_complete._read_overflow_columns(
            source, summarise=True, scratch=_made(tmp_path / name), n_workers=workers)

    serial = decoded("serial", 1)
    bands: list[int] = []
    real = hybrid_complete.banded_pass

    def spied(work: Any, cut: Any, *args: Any, **kwargs: Any) -> Any:
        bands.append(len(cut))
        return real(work, cut, *args, **kwargs)

    monkeypatch.setattr(hybrid_complete, "banded_pass", spied)
    monkeypatch.setattr(hybrid_complete, "_DECODE_WINDOW", 1)
    monkeypatch.setattr(hybrid_complete, "_DECODE_BAND_WINDOWS", 1)
    banded = decoded("banded", 3)
    total = int(serial.offsets[-1])
    assert total > 3 and bands == [total], "fixture: the decode ran a band a cell"
    for name in ("variant_index", "z", "se", "eaf", "n"):
        want, got = getattr(serial, name)[0:total], getattr(banded, name)[0:total]
        assert want.dtype == got.dtype and want.tobytes() == got.tobytes(), name
    assert bytes(serial.used).rstrip(b"\0") == bytes(banded.used).rstrip(b"\0")
    assert serial.record.largest and banded.record.largest == serial.record.largest
    assert serial.record.floors is not None and serial.record.floors.floors
    assert banded.record.floors == serial.record.floors


def test_the_sequence_s_largest_n_is_read_in_bands_across_workers(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: a Ragged completion's fallback read of each Analysis's largest N, over
    its `n` plane, runs as a banded pass across the completion's workers: the bands' largest,
    taken together, are the serial read's, whatever their split (here, this Hybrid's
    Overflow plane a cell a band)."""
    from opengwasdb.store import largest_sample_size
    from opengwasdb.store_reader.stored import sequence_arrays

    plane = sequence_arrays(store)["n"]
    assert int(plane.shape[0]) > 2, "fixture: the plane splits into several bands"
    monkeypatch.setattr(largest_sample_size, "_SEQUENCE_STEP", 1)
    passes: list[tuple[int, int]] = []
    real = largest_sample_size.banded_pass

    def counted(work: Any, bands: Any, n_workers: int, **kwargs: Any) -> Any:
        passes.append((len(bands), n_workers))
        return real(work, bands, n_workers, **kwargs)

    monkeypatch.setattr(largest_sample_size, "banded_pass", counted)
    names = list(analyses_column(store, "analysis_id"))
    want = {names.index(name): float(max(sizes.values()))
            for name, sizes in OVERFLOW_N.items() if sizes}
    assert largest_sample_size.sequence_largest_sample_sizes(store, n_workers=3) == want
    assert passes == [(int(plane.shape[0]), 3)]


def test_the_overflow_decode_reads_each_chunk_of_its_planes_once(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: the Overflow's banded decode reads each chunk of each plane it decodes
    once, in whichever worker, its bands cut at whole windows of whole chunks. Planes
    stored a window to a chunk, so a band re-reading a neighbour's chunk shows."""
    from read_counts import counted_reads, rechunked

    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    source = tmp_path / "source.opengwasdb"
    shutil.copytree(store, source)
    planes = ("z", "se", "eaf", "n", "variant_index")
    rechunked(source, (1,), (1,), planes=planes, group_path="data.zarr/ragged")
    monkeypatch.setattr(hybrid_complete, "_DECODE_WINDOW", 1)
    monkeypatch.setattr(hybrid_complete, "_DECODE_BAND_WINDOWS", 1)
    with counted_reads(monkeypatch, tmp_path / "reads") as reads:
        hybrid_complete._read_overflow_columns(
            source, summarise=True, scratch=_made(tmp_path / "decoded"), n_workers=3)
    for plane in planes:
        counts = reads.chunk_reads(source, f"data.zarr/ragged/{plane}")
        assert len(counts) > 2, f"fixture: {plane} in several chunks, each read"
        assert len(reads.processes(source, f"data.zarr/ragged/{plane}")) > 1, plane
        assert set(counts.values()) == {READS_A_DECODE[plane]}, (plane, counts)


#: How often the decode reads each chunk of a plane. The reader reads `variant_index`
#: twice a window: for the rows, and for the EAF baseline's gather (ogquery's
#: `RaggedEafPlane.read_slice`), which no caller of the reader can hand the first read.
READS_A_DECODE = {"z": 1, "se": 1, "eaf": 1, "n": 1, "variant_index": 2}
