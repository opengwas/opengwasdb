"""Shared Analysis Metadata model + analyses.tsv writer/reader (issue #67).

Exercises `opengwasdb.model.analyses.Analysis`/`analyses_table_from_records`/
`write_analysis_records`/`read_analysis_records` by building a table
directly -- no layout builder depends on this model yet (that migration is
issue #68 onward), so these tests never go through a builder entrypoint.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from opengwasdb.model.analyses import (
    ANALYSIS_COLUMNS,
    EFFECT_CONSISTENCY_OUTCOME_COLUMNS,
    EFFECT_CONSISTENCY_SCAN_COLUMNS,
    RETIRED_ANALYSIS_COLUMNS,
    AnalysesTable,
    Analysis,
    analyses_table_from_records,
    read_analysis_records,
    write_analyses,
    write_analysis_records,
)
from opengwasdb.store_reader.analyses import read_analyses

_RETIRED_COLUMNS = set(RETIRED_ANALYSIS_COLUMNS)

_FULL_ANALYSIS = Analysis(
    analysis_id="ieu-a-7",
    analysis_label="Body mass index",
    trait_ontology_id="EFO:0004340",
    trait_ontology_label="body mass index",
    tissue="whole_blood",
    context="cis",
    trait_chr="7",
    trait_bp="127881331",
    stored_effect_scale="sd",
    effect_unit="mmHg",
    effect_type="interaction",
    effect_exposure="smoking",
    effect_exposure_unit="cigarettes per day",
    effect_derivation="direct",
    original_effect_scale="sd",
    original_sd="1.0",
    original_sd_method="source_provided",
    original_sd_dispersion="0.02",
    assigned_ancestry="EUR",
    ancestry_assignment_method="source_trusted_no_af",
    ancestry_prop={"EUR": "0.98", "AFR": "0.02"},
    sample_size_kind="cohort",
    sample_size_scope="analysis_level",
    sample_size="184305",
    n_cases="60801",
    n_controls="123504",
    eaf_scope="association",
    eaf_source="study",
    license="CC0",
    publication_doi="10.1000/example",
    publication_pmid="12345678",
    consortium="GIANT",
    first_author="Yengo L",
    completed_against="1kg_eur",
    completion_median_pearson_r="0.91",
    completion_n_imputed_total="1200",
    completion_n_missing_total="3",
    completion_observed_maf_floor="0.0123",
    completion_n_below_floor_total="7",
    completion_reference_n="48211",
    n_missing_se_out_of_range="2",
    eaf_orientation="passed",
    eaf_orientation_r="0.999200",
    eaf_orientation_n="18422",
    observed_maf_floor="0.0123",
    # `refused` is the one outcome that fills every column; no Store holds it.
    effect_consistency="refused",
    effect_consistency_reason="median_abs_delta",
    effect_consistency_median_abs_delta="29.6",
    effect_consistency_median_delta="-29.6",
    effect_consistency_n="20000",
    effect_consistency_n_hits_z="45",
    effect_consistency_n_hits_p="44",
    effect_consistency_n_z_only_far="5",
    effect_consistency_n_p_only_far="4",
    effect_consistency_n_rows_scanned="50000",
    effect_consistency_hits_disagree="true",
    se_from_p_value="0.25",
    n_hits_5e8="42",
    n_hits_5e6="120",
    n_hits_5e4="900",
)

_MINIMAL_ANALYSIS = Analysis(analysis_id="ieu-a-8")


def test_analysis_columns_match_the_adr_0035_order():
    # `eaf_scope` joined the list in ADR 0036, between the sample-size
    # interpretation columns and the effect-scale ones it sits alongside.
    # `eaf_orientation*` joined it for issue #115, alongside the other
    # build-time evidence columns a store carries and a manifest cannot, and
    # `n_missing_se_out_of_range` for issue #338, beside the completion counts,
    # and `effect_consistency*` for issue #510, beside the orientation evidence;
    # `completion_observed_maf_floor` and `completion_n_below_floor_total` for #565,
    # after the completion counts, then `completion_reference_n` for #587;
    # `observed_maf_floor` for #568, beside the orientation
    # evidence, the other build-time fact about the frequencies a release stores;
    # `eaf_source` for opengwasdb#609 (ADR 0123), beside `eaf_scope`, the other thing
    # that says how to read the `eaf` cells; the five `effect_*` labels for ADR 0128,
    # beside the scale they qualify.
    assert ANALYSIS_COLUMNS == (
        "analysis_index",
        "analysis_id",
        "analysis_label",
        "trait_ontology_id",
        "trait_ontology_label",
        "tissue",
        "context",
        "trait_chr",
        "trait_bp",
        "stored_effect_scale",
        "effect_unit",
        "effect_type",
        "effect_exposure",
        "effect_exposure_unit",
        "effect_derivation",
        "assigned_ancestry",
        "ancestry_assignment_method",
        "sample_size_kind",
        "sample_size_scope",
        "sample_size",
        "n_cases",
        "n_controls",
        "eaf_scope",
        "eaf_source",
        "original_effect_scale",
        "original_sd",
        "original_sd_method",
        "original_sd_dispersion",
        "license",
        "publication_doi",
        "publication_pmid",
        "consortium",
        "first_author",
        "completed_against",
        "completion_median_pearson_r",
        "completion_n_imputed_total",
        "completion_n_missing_total",
        "completion_observed_maf_floor",
        "completion_n_below_floor_total",
        "completion_reference_n",
        "n_missing_se_out_of_range",
        "eaf_orientation",
        "eaf_orientation_r",
        "eaf_orientation_n",
        "observed_maf_floor",
        "effect_consistency",
        "effect_consistency_reason",
        "effect_consistency_median_abs_delta",
        "effect_consistency_median_delta",
        "effect_consistency_n",
        *EFFECT_CONSISTENCY_SCAN_COLUMNS,
        "n_hits_5e8",
        "n_hits_5e6",
        "n_hits_5e4",
    )
    assert _RETIRED_COLUMNS.isdisjoint(ANALYSIS_COLUMNS)


def test_the_round_trip_fixture_populates_every_column():
    """Guard on the round-trip tests below, which are only as complete as this
    fixture is.

    `_analysis_row`/`_analysis_from_row` map each column by hand, so a field
    added to `Analysis` and to `ANALYSIS_COLUMNS` but forgotten in the mappers
    writes a permanently blank column -- and a round-trip test whose fixture
    leaves that field blank passes anyway, proving nothing. This asserts the
    fixture is meaningful before anything is asserted about it.
    """
    blank = [
        name
        for name, value in dataclasses.asdict(_FULL_ANALYSIS).items()
        if name != "analysis_index" and not value
    ]
    assert blank == [], f"_FULL_ANALYSIS leaves {blank} blank, so the round trip skips them"


def test_write_then_read_round_trips_every_populated_column(tmp_path):
    path = tmp_path / "analyses.tsv"

    write_analysis_records(path, [_FULL_ANALYSIS])
    reread = read_analysis_records(path)

    # analysis_index isn't a field the caller sets on _FULL_ANALYSIS -- the
    # writer assigns it from list position (index 0 here), and read
    # populates it back from the row, so the only expected diff is that.
    assert reread == [dataclasses.replace(_FULL_ANALYSIS, analysis_index="0")]


def test_duplicate_analysis_id_is_rejected_by_the_writer():
    duplicate = Analysis(analysis_id=_MINIMAL_ANALYSIS.analysis_id, analysis_label="different row")

    with pytest.raises(ValueError, match=_MINIMAL_ANALYSIS.analysis_id):
        analyses_table_from_records([_MINIMAL_ANALYSIS, duplicate])


def test_blank_analysis_id_is_rejected():
    with pytest.raises(ValueError, match="analysis_id"):
        Analysis(analysis_id="")


def test_a_table_written_before_the_effect_consistency_columns_is_rewritten_without_them(
    tmp_path: Path,
) -> None:
    """A completion or `--convert-legacy` reads a release built before #510 and writes
    its `analyses.tsv` again: the columns stay absent, so the release stays honestly
    pre-check (a warning) rather than gaining blanks a build since #510 never writes
    (an error). A table that has them keeps them, blank or not (#510)."""
    built = analyses_table_from_records([Analysis(analysis_id="a"), Analysis(analysis_id="b")])
    assert set(EFFECT_CONSISTENCY_OUTCOME_COLUMNS) <= set(built.fieldnames)
    kept = tuple(c for c in built.fieldnames if c not in EFFECT_CONSISTENCY_OUTCOME_COLUMNS)
    old = tmp_path / "old.tsv"
    write_analyses(old, AnalysesTable(kept, tuple({c: r[c] for c in kept} for r in built.rows)))
    assert not set(EFFECT_CONSISTENCY_OUTCOME_COLUMNS) & set(read_analyses(old).fieldnames)

    rewritten = tmp_path / "rewritten.tsv"
    write_analysis_records(rewritten, read_analysis_records(old))
    assert not set(EFFECT_CONSISTENCY_OUTCOME_COLUMNS) & set(read_analyses(rewritten).fieldnames)

    new = tmp_path / "new.tsv"
    write_analyses(new, built)
    again = tmp_path / "again.tsv"
    write_analysis_records(again, read_analysis_records(new))
    assert set(EFFECT_CONSISTENCY_OUTCOME_COLUMNS) <= set(read_analyses(again).fieldnames)

