"""A build's Association Admission record (issue #357).

The record is written beside the Store Release: one part per Analysis while
the build runs, then `admission.json`. These tests cover the record on its own
and as each builder writes it: the same at one worker and at two, and its
counts the ones the Store's `info_score` provenance reports.
"""

from __future__ import annotations

import json
from pathlib import Path

import besd_fixtures
import numpy as np
import pytest
import test_info_score_hybrid_build as info_fixture
from admission_helpers import logged, record_analyses

from opengwasdb.admission import (
    AdmissionRecord,
    AnalysisRules,
    Reason,
    RecordIncomplete,
    SourceRows,
    admission_record_for,
)
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.model.maf_policy import MafPolicy, MafState
from opengwasdb.readers.interface import ImputationScoreStatus

FILTERED_MAF = MafPolicy(0.05, MafState.FILTERED)


def _rows(af: list[float]) -> SourceRows:
    return SourceRows(
        eaf=np.asarray(af, dtype=np.float64),
        imputation_score=np.full(len(af), np.nan),
        imputation_status=np.array([ImputationScoreStatus.UNDECLARED] * len(af), dtype=object),
    )


def _judge(record: AdmissionRecord, analysis_id: str, af: list[float]) -> None:
    with record.gate(AnalysisRules(analysis_id, maf=FILTERED_MAF)) as gate:
        gate.source_rows(_rows(af))


def test_a_gate_that_raises_writes_no_part(tmp_path: Path):
    record = AdmissionRecord.open(tmp_path / "rec", ["A"], command="build-test")
    with pytest.raises(RuntimeError, match="source failed"):
        with record.gate(AnalysisRules("A")) as gate:
            gate.source_rows(_rows([0.3]))
            raise RuntimeError("source failed")

    with pytest.raises(RecordIncomplete):
        record.finish()


@pytest.mark.parametrize(
    "count",
    [
        # An `admission/17` part (#540).
        "lift_reference_changed",
        # A part written before #542 counted the hm 14-16 rows dbSNP checks.
        "hm_unplaced_verified",
    ],
)
def test_finish_refuses_a_part_written_before_a_kept_count_was_counted(
    tmp_path: Path, count: str
):
    """A part an earlier build wrote lacks a count of rows `admission/18` keeps; an
    `admission/18` summary built from it would report a count nobody took (#540, #542)."""
    first = AdmissionRecord.open(tmp_path / "rec", ["A"], command="build-test")
    _judge(first, "A", [0.3])
    part = tmp_path / "rec" / "parts" / "0.json"
    data = json.loads(part.read_text(encoding="utf-8"))
    assert data[count] == 0, "fixture: the part records the count"
    del data[count]
    part.write_text(json.dumps(data), encoding="utf-8")

    resumed = AdmissionRecord.open(tmp_path / "rec", ["A"], command="build-test", resume=True)
    with pytest.raises(RecordIncomplete, match=rf"'A'.*{count}.*again"):
        resumed.finish()
    assert not (tmp_path / "rec" / "admission.json").exists()


def test_a_part_written_for_another_manifest_is_refused(tmp_path: Path):
    first = AdmissionRecord.open(tmp_path / "rec", ["A"], command="build-test")
    _judge(first, "A", [0.3])

    other = AdmissionRecord.open(tmp_path / "rec", ["Z"], command="build-test", resume=True)
    with pytest.raises(RecordIncomplete, match="another manifest"):
        other.finish()


def _three_analysis_manifest(tmp_path: Path) -> Path:
    """Three Analyses with an INFO threshold that drops rows in each."""
    lines: list[str] = []
    for i, analysis_id in enumerate(("GCST_A", "GCST_B", "GCST_C")):
        directory = tmp_path / analysis_id
        directory.mkdir()
        rows = [*info_fixture.SCORED_ROWS[i:], info_fixture.NO_EFFECT_ROW]
        source = info_fixture._write_source(directory / f"{analysis_id}.tsv.gz", rows)
        manifest = info_fixture._manifest(directory, source, "0.7", analysis_id)
        text = manifest.read_text(encoding="utf-8")
        header, row = text.splitlines()
        lines = lines or [header]
        lines.append(row)
    manifest = tmp_path / "analyses.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _hybrid(tmp_path: Path, manifest: Path, n_workers: int) -> Path:
    store = tmp_path / f"store-{n_workers}.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest,
        store,
        reference_panel=info_fixture._panel(tmp_path),
        store_id="s",
        release_id="r",
        n_workers=n_workers,
    )
    return store


def test_a_hybrid_record_is_the_same_at_one_and_two_workers(tmp_path: Path):
    manifest = _three_analysis_manifest(tmp_path)
    one, two = _hybrid(tmp_path, manifest, 1), _hybrid(tmp_path, manifest, 2)

    record = admission_record_for(one) / "admission.json"
    written = json.loads(record.read_text(encoding="utf-8"))
    # Fixture first: the record names all three Analyses, and each dropped rows,
    # so equal records are not two records of nothing.
    assert [a["analysis_id"] for a in written["analyses"]] == ["GCST_A", "GCST_B", "GCST_C"]
    assert all(a["dropped"].get("info_below_threshold", 0) > 0 for a in written["analyses"])
    assert record.read_bytes() == (admission_record_for(two) / "admission.json").read_bytes()


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("maf_threshold", "0.01", "--store-esi-eaf"),
        ("info_score_threshold", "0.6", "INFO policy"),
    ],
)
def test_a_besd_build_refuses_a_filter_it_cannot_judge(
    tmp_path: Path, column: str, value: str, match: str
):
    """D2: a BESD source has no imputation score, and its only frequency is the
    `.esi`'s, which the build reads only with `store_esi_eaf`."""
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    besd_fixtures.write_esi(
        fixture / "test.esi",
        [{"chr": "1", "snp_id": "rs1", "bp": 1_000_000, "a1": "A", "a2": "G"}],
    )
    besd_fixtures.write_epi(fixture / "test.epi", [{"chr": "1", "probe_id": "ENSG1", "bp": 1}])
    besd_fixtures.write_besd_sparse_3f(fixture / "test.besd", 1, [[(0, 0.1, 0.02)]])
    overlay = tmp_path / "analyses.tsv"
    overlay.write_text(f"analysis_id\t{column}\nENSG1\t{value}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        build_ragged_from_besd(
            fixture / "test", tmp_path / "besd.opengwasdb", store_id="s", release_id="r",
            association_coverage="cis_and_signals", analyses_path=overlay,
        )


def test_a_besd_probe_naming_a_snp_twice_is_resolved_by_d5(tmp_path: Path):
    """A BESD probe can name one SNP twice: rows that agree are one association,
    and rows that disagree (z 2 and 3) are both dropped and logged by ESI row,
    where both used to be stored."""
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    snps: list[besd_fixtures.EsiRow] = [
        {"chr": "1", "snp_id": f"rs{i}", "bp": 1_000_000 + 100_000 * i, "a1": "A", "a2": "G"}
        for i in range(3)
    ]
    besd_fixtures.write_esi(fixture / "test.esi", snps)
    probes = [{"chr": "1", "probe_id": "ENSG0", "bp": 1_050_000}]
    besd_fixtures.write_epi(fixture / "test.epi", probes)
    besd_fixtures.write_besd_sparse_3f(
        fixture / "test.besd",
        1,
        [[(0, 0.2, 0.1), (1, 0.4, 0.1), (0, 0.3, 0.1), (1, 0.4, 0.1), (2, 0.1, 0.1)]],
    )
    store = tmp_path / "besd.opengwasdb"
    result = build_ragged_from_besd(
        fixture / "test", store, store_id="s", release_id="r",
        association_coverage="cis_and_signals",
    )

    assert result.n_associations == 2
    (analysis,) = record_analyses(store)
    assert (analysis["examined"], analysis["admitted"]) == (5, 2)
    assert analysis["dropped"] == {"duplicate_collapsed": 1, "duplicate_conflicting": 2}
    assert logged(admission_record_for(store), 0)[1:] == [
        ["esi:0", "duplicate_conflicting"], ["esi:0", "duplicate_conflicting"],
    ]


def test_a_later_stage_s_drops_join_its_analysis_once_however_often_it_runs(tmp_path: Path):
    """The Hybrid's fold drops rows its gate admitted: its stage part is added
    to the Analysis, and a stage run again replaces what it wrote."""
    record = AdmissionRecord.open(tmp_path / "rec", ["A"], command="build-test")
    _judge(record, "A", [0.3, 0.3, 0.3])
    for _ in range(2):
        with record.stage("A", "fold") as gate:
            gate.duplicates(["1:5:A:G", "1:5:A:G"], 0)

    counts = record.finish().counts["A"]

    assert (counts.examined, counts.admitted) == (3, 1)
    assert counts.dropped == {Reason.DUPLICATE_CONFLICTING: 2}
    assert logged(tmp_path / "rec", 0, "fold")[1:] == [["1:5:A:G", "duplicate_conflicting"]] * 2
    with pytest.raises(ValueError, match="identifier"):
        with record.stage("A", "../fold"):
            pass


