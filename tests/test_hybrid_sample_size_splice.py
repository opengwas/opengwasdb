"""A splice carries each kept Analysis's per-variant N and an Increment's, and the reference
N an older completion applied (#586, ADR 0117). The study is
`hybrid_sample_size_study`'s.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from ogquery.release import open_release
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.store_reader.hybrid import dense_component_path
from tests.cpra_stores import analyses_column, set_analyses_cells
from tests.dbsnp_writer_fixtures import genome as genome
from tests.dbsnp_writer_fixtures import study_dbsnp
from tests.hybrid_sample_size_study import (
    STUDY_COUNTS,
    _completed,
    dense_n,
    overflow_n,
    write_study,
)
from tests.hybrid_sample_size_study import store as store
from tests.sample_size_fixtures import manifest_of

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


FLAGGED = ("vary", "cross", "offref")


@pytest.mark.parametrize("drop", [("cross",), FLAGGED])
def test_a_splice_carries_each_kept_analysis_s_n(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    drop: tuple[str, ...],
) -> None:
    """#587's sixth criterion (#586's seam 7 refused this release). A splice of a completed
    Hybrid that keeps N carries each kept Analysis's Dense grid column, under its new
    index, and its Overflow N, code for code, and its provenance; dropping every Analysis
    that keeps N leaves a release that declares none. The splice proves and validates it."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    completed = _completed(store, tmp_path, genome)
    grid, overflow = dense_n(completed), overflow_n(completed)
    assert set(grid) == set(FLAGGED) and grid["cross"], "fixture: the completion kept N"
    spliced = tmp_path / "spliced"
    result = CliRunner().invoke(app, [
        "splice-release", str(completed), str(spliced), "--drop", ",".join(drop),
        "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["validate"]["ok"]
    kept = [analysis for analysis in FLAGGED if analysis not in drop]
    root, dense = manifest_of(spliced), manifest_of(dense_component_path(spliced))
    recorded = [entry["analysis_id"] for entry in root["provenance"]["sample_size"]["analyses"]]
    assert recorded == kept
    if not kept:
        assert "n" not in root["encoding"] and "n_grid" not in dense["encoding"]
        assert "n" not in zarr.open_group(dense_component_path(spliced) / "data.zarr", mode="r")
        assert "n" not in zarr.open_group(spliced / "data.zarr" / "ragged", mode="r")
        return
    assert root["encoding"]["n"] == {"kind": "uint32"}
    ids = list(analyses_column(spliced, "analysis_id"))
    assert dense["encoding"]["n_grid"]["analysis_index"] == [ids.index(a) for a in kept]
    assert dense_n(spliced) == {analysis: grid[analysis] for analysis in kept}
    assert overflow_n(spliced) == {analysis: overflow[analysis] for analysis in ids}


#: The Increment's one Analysis: N varying over its Dense Component rows and two Overflow
#: rows, one of which (`1:100003:T:C`) crosses onto the completion panel, as SOURCE's
#: `cross` does: splice-add requires both sides to record crossovers alike.
ADDED = ("hg38", [
    ("1", 100_001, "G", "A", 0.25, 0.1, 0.3),
    ("1", 100_002, "A", "C", 0.25, 0.1, 0.3),
    ("1", 100_003, "T", "C", 0.25, 0.1, 0.3),
    ("1", 100_012, "A", "G", 0.25, 0.1, 0.3),
], ["4000", "4500", "4700", "4800"])


def _increment(
    source: Path, store: Path, tmp_path: Path, genome: Path, monkeypatch: pytest.MonkeyPatch,
    study: dict[str, tuple[str, list[Any], list[str]]],
    not_imputed: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    """An Increment of ``source`` holding ``study``, built and completed (``not_imputed``
    left Observed-Only), and the source record it was built with."""
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
    from tests.test_splice_cpra_add import _source_record

    # Three rows cannot reach the 500 an orientation is verified on against SOURCE's EAF
    # Baselines, to which an Increment is pinned (ADR 0112 §3); orientation is not these
    # tests', so its verdict is not enforced here.
    monkeypatch.setattr(hybrid_build, "enforce_eaf_orientation", lambda *a, **k: None)
    tmp = tmp_path / "increment-inputs"
    tmp.mkdir()
    built = store.parent
    record = _source_record(source, built / "study.variant-ref.tsv.gz", study_dbsnp(genome),
                            tmp / "source.json", panel=built / "panel.txt")
    observed = tmp_path / "increment.observed"
    build_hybrid_from_vcf_manifest(
        write_study(tmp, study, opt_out={}), observed,
        variant_reference=built / "study.variant-ref.tsv.gz",
        reference_panel=built / "panel.txt", chain_file=built / "two_strand.chain",
        store_id="n", release_id="inc", byte_genome=genome, dbsnp=study_dbsnp(genome),
        increment_of=source, source_record=json.loads(record.read_text()),
    )
    increment = tmp_path / "increment.opengwasdb"
    complete_hybrid_store(
        observed, increment, PanelSource(str(tmp_path / "panel"), "EUR"),
        byte_genome=genome, dbsnp=study_dbsnp(genome), increment_of=source,
        not_imputed=not_imputed,
    )
    return increment, record


def _spliced(
    source: Path, increment: Path, record: Path, genome: Path, tmp_path: Path, *args: str,
) -> Any:
    return CliRunner().invoke(app, [
        "splice-release", str(source), str(tmp_path / "spliced"), "--add", str(increment),
        "--source-record", str(record),
        "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)), *args,
    ])


def test_a_splice_adds_an_increment_that_keeps_n(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#587's sixth criterion, for an add. An Increment of a Hybrid that keeps N keeps its
    own Analyses' N, built and completed, and a splice adding it carries both sides' N:
    SOURCE's columns and segments as they were, and the added Analysis's after them."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    source = _completed(store, tmp_path, genome)
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    increment, record = _increment(source, store, tmp_path, genome, monkeypatch,
                                   {"added": ADDED})
    added_grid, added_overflow = dense_n(increment)["added"], overflow_n(increment)["added"]
    assert [added_grid[c] for c in ("1:100001:G:A", "1:100002:A:C", "1:100003:T:C")] == [
        4000, 4500, 4700], "fixture: the Increment keeps N, its crossover's in the grid"
    assert added_overflow == {"1:100012:A:G": 4800}, "fixture: and in its Overflow"
    _the_increment_s_crossover_is_written_once(increment, written, builds)
    result = _spliced(source, increment, record, genome, tmp_path)
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["validate"]["ok"]
    spliced = tmp_path / "spliced"
    assert dense_n(spliced) == {**dense_n(source), "added": added_grid}
    assert overflow_n(spliced) == {**overflow_n(source), "added": added_overflow}
    recorded = manifest_of(spliced)["provenance"]["sample_size"]["analyses"]
    assert [entry["analysis_id"] for entry in recorded] == [*FLAGGED, "added"]
    _n_is_carried_across_workers(source, increment, record, tmp_path, monkeypatch)


def _n_is_carried_across_workers(
    source: Path, increment: Path, record: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#599 final review: the surgery carries the Overflow's N in windows of whole output
    shards across its workers, as it carries every other sequence (on round 9's offsets the
    plane was read an Analysis at a time in one process, 2,728 chunk touches over 1,873
    chunks, every kept segment held before the write), and the plane it writes is the one
    writer's (`write_sample_size_plane`) of the segments that hold N, file for file."""
    import shutil
    from dataclasses import replace

    from read_counts import OVERFLOW, counted_reads, rechunked

    from opengwasdb.layouts.hybrid import splice, splice_n
    from opengwasdb.layouts.ragged.zarr_csr import write_sample_size_plane
    from opengwasdb.store.rewrite import copy_release
    from opengwasdb.store_reader.layout import ArrayRole

    copy = tmp_path / "n-source"
    shutil.copytree(source, copy)
    rechunked(copy, (1,), (1,), planes=OVERFLOW, group_path="data.zarr/ragged")
    plan = splice.plan_splice(source, add=increment,
                              source_record=json.loads(record.read_text()))
    plan = replace(plan, source=copy)
    monkeypatch.setattr(splice, "_SEGMENT_READ", 1)
    create = splice.store_arrays.create_array

    def small_shards(group: Any, name: str, role: Any, **kwargs: Any) -> Any:
        if role is ArrayRole.ASSOCIATION_SEQUENCE and "data" not in kwargs:
            kwargs.update(inner_chunk=(1,), shards=(1,))
        return create(group, name, role, **kwargs)

    monkeypatch.setattr(splice.store_arrays, "create_array", small_shards)
    staged = tmp_path / "n-staged"
    copy_release(copy, staged, splice._left_out(copy))
    with counted_reads(monkeypatch, tmp_path / "n-reads", rendezvous=2) as reads:
        splice._splice_overflow(plan, copy, staged, None, n_workers=2)
    assert len(reads.processes(copy, "data.zarr/ragged/n")) == 2
    new_offsets = np.asarray(zarr.open_array(str(staged / "data.zarr/ragged/offsets"))[:])
    kept_total = int(splice.kept_offsets(
        np.asarray(zarr.open_array(str(copy / "data.zarr/ragged/offsets"))[:]),
        plan.analysis_map)[-1])
    # `offref`'s two Overflow rows: one segment, split across two one-row windows.
    assert kept_total >= 2, "fixture: the kept segments span several windows"
    codes = {}
    for column in splice_n.spliced_columns(plan):
        held = zarr.open_group(str((copy if column.side == "source" else increment)
                                   / "data.zarr/ragged"), mode="r")
        bounds = np.asarray(held["offsets"][:])
        codes[column.analysis_index] = np.asarray(
            held["n"][int(bounds[column.old]):int(bounds[column.old + 1])])
    write_sample_size_plane(zarr.open_group(str(tmp_path / "n-oracle"), mode="w"),
                            new_offsets, codes)

    def files(array: Path) -> dict[str, bytes]:
        return {str(p.relative_to(array)): p.read_bytes()
                for p in sorted(array.rglob("*")) if p.is_file()}

    written = files(staged / "data.zarr/ragged/n")
    assert written == files(tmp_path / "n-oracle" / "n") and len(written) > 2


def _the_increment_s_crossover_is_written_once(
    increment: Path, written: list[int], builds: list[int],
) -> None:
    """An Increment's completion writes its crossover in the Dense pass's band write, once,
    and builds the Dense Top-Hit Index once, from the final cells (#593): the crossover is
    an observation with no score, its exact SE and source N held; the records count the
    one cell it overwrote; and every tier and Top-Hit Count is the final cells'."""
    from tests.test_hybrid_completion import _tiers_are_the_final_cells

    overwritten = manifest_of(dense_component_path(increment))["provenance"]["completion"][
        "crossover_overwritten"]
    assert sum(overwritten["n_imputed"]) + sum(overwritten["n_missing"]) == 1
    assert (sum(written), builds) == (1, [1])
    with open_release(increment).query() as query:
        hits = query.lookup(["1:100003:T:C"], ["added"])
        assert hits.count == 1
        found = {key: hits[key][0] for key in ("association_status", "r2_pred", "se", "n")}
    assert found["association_status"] == "observed"
    assert found["r2_pred"] is None or np.isnan(found["r2_pred"]), "no imputation score"
    assert float(found["se"]) == pytest.approx(0.1, rel=1e-3), "its exact SE"
    assert int(found["n"]) == 4700, "its source N"
    # z 2.5: the crossover is a hit at no tier, so the tiers are held to the brute force.
    _tiers_are_the_final_cells(increment, None)


def _counting_crossovers_and_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[int], list[int]]:
    from tests.cpra_hybrid_cases import _counting_crossovers_and_builds as counting

    return counting(monkeypatch)


#: The Analyses #579's targeted repair replaces (`cross`, completed with the fix) or leaves
#: Observed-Only (`vary`, whose N counts studies), and the one it drops (`offref`), so that
#: every kept Analysis's reference N was its `sample_size` under either rule.
REPLACED, LEFT_UNCOMPLETED, DROPPED_ONLY = "cross", "vary", "offref"


def _replace_into_an_older_completion(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    *, strip: str, repaired: bool = False,
) -> tuple[Path, Any]:
    """#579's targeted repair at fixture scale: SOURCE completed, the Increment re-completes
    `cross` and leaves `vary` uncompleted, and the splice replaces both and drops `offref`.
    ``strip`` names the side whose `completion_reference_n` is taken away, as a completion
    from before #587's ruling leaves it: `source` or `increment`. ``repaired`` gives SOURCE
    the record `repair-sample-sizes` leaves, as OGS-00011's was repaired in place."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    source = _completed(store, tmp_path, genome)
    if strip == "source":
        set_analyses_cells(source, "completion_reference_n", None)
    if repaired:
        _record_an_in_place_repair(source)
    increment, record = _increment(
        source, store, tmp_path, genome, monkeypatch,
        {REPLACED: ADDED, LEFT_UNCOMPLETED: ADDED}, not_imputed={LEFT_UNCOMPLETED: STUDY_COUNTS},
    )
    if strip == "increment":
        set_analyses_cells(increment, "completion_reference_n", None)
    drop = ",".join((REPLACED, LEFT_UNCOMPLETED, DROPPED_ONLY))
    return tmp_path / "spliced", _spliced(source, increment, record, genome, tmp_path,
                                          "--drop", drop)


def test_a_splice_states_the_reference_n_an_older_completion_applied(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#579's targeted repair. SOURCE was completed before #587's ruling, so its
    `analyses.tsv` records no `completion_reference_n`: its reference N was each Analysis's
    `sample_size`. A splice adding an Increment that records the column writes it for every
    row: the Increment's values, and for each kept completed row its `sample_size`, blank
    for one not completed; the lineage entry says so. The Increment's `not_imputed` record
    is carried, and the release validates."""
    spliced, result = _replace_into_an_older_completion(
        store, genome, tmp_path, monkeypatch, strip="source")
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["validate"]["ok"]
    assert analyses_column(spliced, "completed_against") == {
        "const": "EUR", "notn": "EUR", REPLACED: "EUR", LEFT_UNCOMPLETED: ""}
    assert analyses_column(spliced, "completion_reference_n") == {
        "const": "10000", "notn": "10000", REPLACED: "4800", LEFT_UNCOMPLETED: ""}
    record = [{"analysis_id": LEFT_UNCOMPLETED, "reason": STUDY_COUNTS}]
    for component in (spliced, dense_component_path(spliced)):
        assert manifest_of(component)["provenance"]["completion"]["not_imputed"] == record
    entry = manifest_of(spliced)["provenance"]["lineage"][-1]
    assert entry["completion_reference_n"]["filled_from"] == "sample_size"
    assert entry["completion_reference_n"]["analyses"] == ["const", "notn"]


#: What `repair-sample-sizes` finds for each SOURCE Analysis (`AnalysisRepair`): the three
#: whose N varies flagged, `const` read and constant, `notn` excluded by its manifest.
REPAIRED = {
    "vary": ("flagged", {"rows_read": 3, "rows_routed": 3, "rows_matched": 3}),
    "cross": ("flagged", {"rows_read": 3, "rows_routed": 3, "rows_matched": 3}),
    "const": ("raw_constant", {"rows_read": 2}),
    "notn": ("excluded", {}),
    "offref": ("flagged", {"rows_read": 4, "rows_routed": 4, "rows_matched": 3,
                           "rows_unmatched": 1}),
}


def _record_an_in_place_repair(source: Path) -> dict[str, Any]:
    """SOURCE's root manifest given `provenance.sample_size_repair` as `repair-sample-sizes`
    writes it (`_repair_record`): a line per Analysis it examined, and the flagged ids."""
    from opengwasdb.store import open_store
    from opengwasdb.store.sample_size_repair import AnalysisRepair, RepairInputs, _repair_record

    ids = list(analyses_column(source, "analysis_id"))
    outcomes = [AnalysisRepair(aid, ids.index(aid), outcome, **counts)
                for aid, (outcome, counts) in REPAIRED.items()]
    record = _repair_record(outcomes, RepairInputs(Path("m.tsv"), Path("g.2bit"), Path("d")),
                            "2026-12-13T00:00:00+00:00")
    assert sorted(record["flagged"]) == sorted(FLAGGED), "fixture: the Analyses that keep N"
    open_store(source).amend_provenance({"sample_size_repair": record})
    return record


def test_a_splice_carries_an_in_place_repair_s_record_for_the_kept(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#579's targeted repair met OGS-00011's in-place N repair (13 Dec): SOURCE's
    `sample_size_repair` holds a line per Analysis examined and the ids it flagged. The
    splice keeps the kept Analyses' lines, exactly, and flags only among them (#597): a
    replaced Analysis was rebuilt from its sources, so the repair no longer describes it,
    and the Increment holds no such record. OGS-00011's copy flagged all 955 after it."""
    spliced, result = _replace_into_an_older_completion(
        store, genome, tmp_path, monkeypatch, strip="source", repaired=True)
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["validate"]["ok"]
    written = manifest_of(tmp_path / "completed.opengwasdb")["provenance"]["sample_size_repair"]
    repair = manifest_of(spliced)["provenance"]["sample_size_repair"]
    kept = [line for line in written["analyses"] if line["analysis_id"] == "const"]
    assert repair == {**written, "flagged": [], "analyses": kept}


def test_a_splice_plan_refuses_a_per_analysis_record_it_cannot_carry(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A per-Analysis provenance list splice does not know is refused by `--plan`, before
    anything is staged, not hours into the splice at its tables phase (#579, 16 Dec)."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    source = _completed(store, tmp_path, genome)
    path = source / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["provenance"]["made_up"] = {"analyses": [{"analysis_id": "const"}]}
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    increment, record = _increment(source, store, tmp_path, genome, monkeypatch,
                                   {REPLACED: ADDED})
    result = _spliced(source, increment, record, genome, tmp_path, "--drop", REPLACED, "--plan")
    assert result.exit_code != 0
    assert "made_up/analyses" in result.output
    assert not (tmp_path / "spliced").exists()


@pytest.mark.parametrize("sample_size", ["10000", "12.5", "1e5", "0", "-3", "", "nan", "inf",
                                         "abc"])
def test_a_splice_reads_a_sample_size_as_completion_reads_it(sample_size: str) -> None:
    """The reference N a splice restates for an older SOURCE's kept row is the one that
    completion applied (#579): its `sample_size` read by completion's own reader
    (`sample_size_reference_n`), not a copy of it (review, fix round 1), so a value one
    reads as no N the other never fills."""
    from types import SimpleNamespace

    from opengwasdb.completion import r2_score
    from opengwasdb.layouts.hybrid import splice_reference_n

    assert splice_reference_n.sample_size_reference_n is r2_score.sample_size_reference_n
    analysis: Any = SimpleNamespace(analysis_id="kept", sample_size=sample_size)
    completion = r2_score.reference_n_text(
        r2_score.reference_sample_sizes([(0, analysis)]), 0, completed=True)
    filled = splice_reference_n.filled_value(
        {"completed_against": "EUR", "sample_size": sample_size})
    assert filled == completion
    assert splice_reference_n.filled_value(
        {"completed_against": "", "sample_size": sample_size}) == ""


def test_a_splice_refuses_an_increment_that_records_no_reference_n_where_source_does(
    store: Path, genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other way round, the added rows would be stated at no reference N where the
    kept ones are: refused by name before anything is written."""
    spliced, result = _replace_into_an_older_completion(
        store, genome, tmp_path, monkeypatch, strip="increment")
    assert result.exit_code != 0
    assert "completion_reference_n" in str(result.exception) + result.output, result.output
    assert not spliced.exists()
