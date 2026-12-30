"""The effect labels: what an Analysis's beta means beyond its scale (ADR 0128)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from opengwasdb.build.resolve_manifest import _parse_effect_scale, _parse_sd_method
from opengwasdb.layouts.build_manifest import original_sd_divisor
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.model.analyses import (
    AnalysesTable,
    Analysis,
    PassthroughMetadata,
    analyses_table_from_records,
    read_analysis_records,
    validate_analyses,
    write_analyses,
    write_analysis_records,
)
from opengwasdb.model.effect_labels import EFFECT_LABEL_COLUMNS
from opengwasdb.model.enums import OriginalSdMethod, StoredEffectScale
from opengwasdb.readers.effect_source import (
    CaseControlZScoreError,
    EffectSource,
    EffectSourceKind,
    refuse_case_control_z_score,
)
from opengwasdb.store.effect_rescale import plan_rescales
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.validation.validate import validate_store
from tests.test_dense_vcf_build import HG19_POS_1, HG19_POS_3, _make_manifest, _make_vcf

IN_UNITS = {"stored_effect_scale": "source_units", "original_sd_method": "unavailable",
            "effect_unit": "mmHg"}
PER_SD = {"stored_effect_scale": "sd", "original_sd_method": "declared_standardised"}

#: Each row that contradicts itself, and what the refusal says.
CONTRADICTIONS = [
    ({**IN_UNITS, "effect_unit": ""}, "no effect_unit"),
    ({**IN_UNITS, "original_sd_method": "declared_standardised"}, "SD is not known"),
    ({**IN_UNITS, "original_sd_method": "binary_trait"}, "SD is not known"),
    ({**PER_SD, "effect_unit": "mmHg"}, "which is its unit"),
    ({**PER_SD, "effect_type": "interaction"}, "no effect_exposure"),
    ({**PER_SD, "effect_type": "additive", "effect_exposure": "sex"}, "which has none"),
    ({**PER_SD, "effect_exposure": "sex"}, "which has none"),
    ({**PER_SD, "effect_type": "main_effect_in_interaction_model",
      "effect_exposure_unit": "kg"}, "effect_exposure_unit but no"),
    ({**PER_SD, "effect_type": " additive"}, "padded|invalid"),
]
UNKNOWN = [({**PER_SD, "effect_type": "epistatic"}, "invalid effect_type 'epistatic'"),
           ({**PER_SD, "effect_derivation": "gwas"}, "invalid effect_derivation 'gwas'")]
AGREEING = [
    IN_UNITS,
    {**PER_SD, "effect_type": "interaction", "effect_exposure": "sex"},
    {**PER_SD, "effect_type": "main_effect_in_interaction_model"},
    {**PER_SD, "effect_type": "main_effect_in_interaction_model", "effect_exposure": "smoking",
     "effect_exposure_unit": "pack-years", "effect_derivation": "mtag"},
    {**PER_SD, "effect_type": "", "effect_derivation": ""},
    PER_SD,
]


@pytest.mark.parametrize(("row", "said"), [*CONTRADICTIONS, *UNKNOWN])
def test_a_manifest_row_whose_labels_contradict_is_refused_by_name(
    row: dict[str, str], said: str
) -> None:
    with pytest.raises(ValueError, match=said) as refused:
        PassthroughMetadata.from_manifest_row(row, analysis_id="GCST1")
    assert "GCST1" in str(refused.value)


@pytest.mark.parametrize("row", AGREEING)
def test_a_manifest_row_whose_labels_agree_is_copied(row: dict[str, str]) -> None:
    """A column the manifest lacks stays None, and a blank stays blank: never `additive`."""
    held = PassthroughMetadata.from_manifest_row(row, analysis_id="GCST1")
    assert {name: getattr(held, name) for name in EFFECT_LABEL_COLUMNS} == {
        name: row.get(name) for name in EFFECT_LABEL_COLUMNS}


def test_a_table_gains_the_columns_only_where_an_analysis_has_one(tmp_path: Path) -> None:
    plain = analyses_table_from_records([Analysis(analysis_id="a")])
    assert not set(EFFECT_LABEL_COLUMNS) & set(plain.fieldnames)
    records = [Analysis(analysis_id="a"), Analysis(analysis_id="b", effect_derivation="mtag")]
    write_analysis_records(tmp_path / "analyses.tsv", records)
    table = read_analyses(tmp_path / "analyses.tsv")
    assert set(EFFECT_LABEL_COLUMNS) <= set(table.fieldnames)
    assert [row["effect_derivation"] for row in table.rows] == ["", "mtag"]
    # read and written again, as a completion does, it is the same table
    write_analysis_records(tmp_path / "again.tsv", read_analysis_records(tmp_path / "analyses.tsv"))
    assert (tmp_path / "again.tsv").read_bytes() == (tmp_path / "analyses.tsv").read_bytes()


def test_source_units_divide_by_nothing_and_every_other_scale_still_refuses_unavailable() -> None:
    assert original_sd_divisor(IN_UNITS, "a", "m.tsv") == 1.0
    with pytest.raises(ValueError, match="unavailable"):
        original_sd_divisor({**IN_UNITS, "stored_effect_scale": "log_or"}, "a", "m.tsv")
    with pytest.raises(ValueError, match="carries no SD"):
        original_sd_divisor({**IN_UNITS, "original_sd": "2"}, "a", "m.tsv")


def test_the_resolver_estimates_no_sd_for_a_declared_source_units_row() -> None:
    scale = _parse_effect_scale("source_units")
    assert scale is StoredEffectScale.SOURCE_UNITS
    assert _parse_sd_method("unavailable", scale) is OriginalSdMethod.UNAVAILABLE


@pytest.mark.parametrize("scale", [s for s in StoredEffectScale if s is not StoredEffectScale.SD])
def test_a_z_derived_effect_is_per_sd_and_no_other_scale(scale: StoredEffectScale) -> None:
    source = EffectSource(
        kind=EffectSourceKind.Z_SCORE, column_name="z", is_derived=True, assumes_standardised=True)
    refuse_case_control_z_score(source, StoredEffectScale.SD)
    with pytest.raises(CaseControlZScoreError, match=scale.value):
        refuse_case_control_z_score(source, scale)


@pytest.mark.parametrize(("kind", "cases", "controls", "ok"), [
    ("case_control", "10", "20", True), ("case_control", "", "", False),
    ("case_control", "10", "", False), ("total", "", "", True), ("effective", "", "", True),
    ("total", "10", "", False), ("", "", "", False),
])
@pytest.mark.parametrize("scale", ["log_or", "log_hazard"])
def test_a_log_scale_row_has_both_counts_or_says_they_are_not_known(
    scale: str, kind: str, cases: str, controls: str, ok: bool
) -> None:
    row = {"analysis_id": "a", "stored_effect_scale": scale, "sample_size_kind": kind,
           "n_cases": cases, "n_controls": controls}
    errors = validate_analyses(AnalysesTable(tuple(row), (row,)))
    assert any("but no n_c" in error for error in errors) is not ok


def _labelled_build(tmp_path: Path) -> Path:
    vcfs = [(name, _make_vcf(tmp_path, name, [
        f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t{beta}\n",
        f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE\t1.2:0.3\n"]), name)
        for name, beta in (("units", "6.0:1.5"), ("sexed", "2.0:0.5"))]
    manifest = _make_manifest(tmp_path, vcfs, scales={"units": "source_units"},
                              sd_methods={"units": "unavailable"})
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    labels = {"units": {"effect_unit": "mmHg", "effect_type": "additive"},
              "sexed": {"effect_type": "interaction", "effect_exposure": "sex"}}
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, [*rows[0], *EFFECT_LABEL_COLUMNS], delimiter="\t",
                                restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows({**row, **labels[row["trait_id"]]} for row in rows)
    release = tmp_path / "store.opengwasdb"
    build_dense_from_vcf_manifest(manifest, release, store_id="s", release_id="r")
    return release


def test_a_build_copies_the_labels_and_stores_source_units_undivided(tmp_path: Path) -> None:
    from opengwasdb.store.open import open_store

    release = _labelled_build(tmp_path)
    result = validate_store(release)
    assert result.ok, result.errors
    rows = {row["analysis_id"]: row for row in read_analyses(release / "analyses.tsv").rows}
    assert (rows["units"]["stored_effect_scale"], rows["units"]["effect_unit"]) == (
        "source_units", "mmHg")
    assert (rows["sexed"]["effect_type"], rows["sexed"]["effect_exposure"]) == (
        "interaction", "sex")
    se = open_store(release).arrays(mode="r")["se"][:]
    assert sorted(se[:, int(rows["units"]["analysis_index"])].tolist()) == pytest.approx(
        [0.3, 1.5], rel=1e-3)

    # `validate` reports what a manifest would have been refused for
    path = release / "analyses.tsv"
    table = read_analyses(path)
    write_analyses(path, AnalysesTable(table.fieldnames, tuple(
        {**row, "effect_unit": "", "effect_exposure": ""} for row in table.rows)))
    errors = " ".join(validate_store(release).errors)
    assert "no effect_unit" in errors and "no effect_exposure" in errors


def test_the_correction_tool_moves_nothing_into_or_out_of_source_units() -> None:
    held = {"analysis_id": "a", "stored_effect_scale": "sd", "original_sd": "2",
            "original_sd_method": "estimated_from_source_maf"}
    row = {"analysis_id": "a", "basis": "label_only", "stored_effect_scale": "source_units",
           "n_cases": "", "n_controls": "", "source": "s", "reason": "r"}
    assert "needs its effect_unit" in plan_rescales([row], [held], {})[1][0]
    back = {**row, "stored_effect_scale": "sd"}
    assert "out of source_units" in plan_rescales([back], [{**held, **IN_UNITS}], {})[1][0]
