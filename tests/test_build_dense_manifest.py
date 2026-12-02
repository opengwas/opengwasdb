"""`build-dense` reads a build manifest: what it takes from a row, and what it refuses."""

from __future__ import annotations

from pathlib import Path

import pytest

import opengwasdb.model.manifest_columns as mc
from opengwasdb.admission.rules import AnalysisRules
from opengwasdb.build.observed import build_dense_observed_from_manifest
from opengwasdb.layouts.dense import AnalysisSource, build_dense_observed_store
from opengwasdb.model.analyses import Analysis
from opengwasdb.query import query_store
from opengwasdb.readers.interface import StreamTally
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.validation import validate_store

_HEADER = "chromosome\tposition\teffect_allele\tother_allele\tz\tse\n"
_ROW = "1\t100\tA\tG\t2.0\t0.2\n"
_BUILD = {"store_id": "s", "release_id": "r", "reference_assembly": "GRCh37"}


def _analysis(tmp_path: Path, name: str, body: str = _ROW) -> dict[str, str]:
    path = tmp_path / f"{name}.tsv"
    path.write_text(_HEADER + body, encoding="utf-8")
    return {
        "analysis_id": name, "source_file": str(path), "stored_effect_scale": "sd",
        "original_sd_method": "declared_standardised",
    }


def _build(tmp_path: Path, *rows: dict[str, str], **options: str) -> Path:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "\t".join(columns) + "\n"
        + "".join("\t".join(row.get(c, "") for c in columns) + "\n" for row in rows),
        encoding="utf-8",
    )
    store = tmp_path / "store.opengwasdb"
    build_dense_observed_from_manifest(
        manifest, store, store_id="s", release_id="r", admission_record=tmp_path / "adm", **options
    )
    return store


def test_an_sd_rescaling_method_divides_the_analysis_standard_errors(tmp_path: Path) -> None:
    """The phenotype SD standardises an Analysis's SEs as in `build-dense-vcf` (#18)."""
    rescaled = {
        **_analysis(tmp_path, "rescaled"),
        "original_sd_method": "source_provided", "original_sd": "2",
    }
    store = _build(tmp_path, rescaled, _analysis(tmp_path, "plain"))

    found = query_store(store).lookup(["1:100:A:G"], ["rescaled", "plain"])
    se = dict(zip(found["analysis_index"].tolist(), found["se"].tolist(), strict=True))
    assert se[0] == pytest.approx(0.1, rel=1e-3)
    assert se[1] == pytest.approx(0.2, rel=1e-3)


def test_a_non_finite_original_sd_is_refused_naming_the_analysis(tmp_path: Path) -> None:
    """Issue #366: `inf` is no divisor -- it would store every standard error as
    0 and say nothing -- so a Dense build refuses it at manifest read, as every
    other builder reading the same manifest now does."""
    row = {
        **_analysis(tmp_path, "infinite"),
        "original_sd_method": "source_provided",
        "original_sd": "inf",
    }

    with pytest.raises(ValueError, match="infinite") as raised:
        _build(tmp_path, row)
    assert "original_sd" in str(raised.value)


def test_a_row_in_another_assembly_is_refused_because_build_dense_does_not_lift(
    tmp_path: Path,
) -> None:
    row = {**_analysis(tmp_path, "a"), "source_assembly": "hg38"}
    with pytest.raises(ValueError, match="analysis 'a' is hg38, but build-dense does not lift"):
        _build(tmp_path, row)


def test_a_row_naming_another_reader_is_refused(tmp_path: Path) -> None:
    row = {**_analysis(tmp_path, "a"), "source_reader_capability": "opengwasdb.gwas-ssf"}
    with pytest.raises(ValueError, match="does not read; it reads 'opengwasdb.association-tsv'"):
        _build(tmp_path, row)


def test_a_manifest_naming_an_analysis_twice_is_refused_naming_it_and_its_rows(
    tmp_path: Path,
) -> None:
    row = _analysis(tmp_path, "a")
    with pytest.raises(ValueError, match=r"analysis 'a' is named by rows 2 and 3"):
        _build(tmp_path, row, row, _analysis(tmp_path, "z"))


def test_the_writer_refuses_an_analysis_named_twice(tmp_path: Path) -> None:
    source = AnalysisSource(
        analysis=Analysis(analysis_id="a", stored_effect_scale="sd"),
        rules=AnalysisRules("a"),
        se_divisor=1.0,
        batches=[],
        tally=StreamTally(),
    )
    with pytest.raises(ValueError, match="Analyses named more than once: a"):
        build_dense_observed_store([source, source], tmp_path / "store.opengwasdb", **_BUILD)


def test_an_analysis_whose_file_holds_no_association_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="analysis 'empty'.*holds no associations"):
        _build(tmp_path, _analysis(tmp_path, "empty", body=""))


def test_fidelity_compares_the_source_after_the_declared_standardisation(tmp_path: Path) -> None:
    """A Store built from a manifest declaring SD 2 holds SE 0.1 of a source SE of 0.2,
    and validates against that manifest."""
    rescaled = {
        **_analysis(tmp_path, "rescaled"),
        "original_sd_method": "source_provided", "original_sd": "2",
    }
    store = _build(tmp_path, rescaled)

    result = validate_store(store, source=tmp_path / "manifest.tsv")

    assert result.ok, result.errors


def test_fidelity_refuses_a_bare_association_tsv(tmp_path: Path) -> None:
    store = _build(tmp_path, _analysis(tmp_path, "a"))

    result = validate_store(store, source=tmp_path / "a.tsv")

    assert result.failed() == {"fidelity.source"}
    assert "names no Analysis" in result.errors[0]


def test_fidelity_refuses_a_manifest_with_no_rows(tmp_path: Path) -> None:
    store = _build(tmp_path, _analysis(tmp_path, "a"))
    empty = tmp_path / "empty-manifest.tsv"
    empty.write_text(
        "analysis_id\tsource_file\tstored_effect_scale\toriginal_sd_method\n", encoding="utf-8"
    )

    result = validate_store(store, source=empty)

    assert result.failed() == {"fidelity.source"}
    assert "contains no rows" in result.errors[0]


def test_fidelity_refuses_a_source_that_names_nothing_to_check(tmp_path: Path) -> None:
    store = _build(tmp_path, _analysis(tmp_path, "a"))

    result = validate_store(store, source=[])

    assert result.failed() == {"fidelity.source"}
    assert "names no Analysis to check" in result.errors[0]


def test_analyses_tsv_has_real_top_hit_counts(dense_fixture_store: Path) -> None:
    """`analyses.tsv` counts each Analysis's hits at every tier (ADR 0032), not zeros."""
    # a1: z=2.0, z=-3.0 -- neither passes any threshold (loosest is 5e-4).
    # a2: z=6.0, z=6.0 -- both pass all three thresholds.
    rows = {r["analysis_id"]: r for r in read_analyses(dense_fixture_store / "analyses.tsv").rows}
    for column in ("n_hits_5e8", "n_hits_5e6", "n_hits_5e4"):
        assert rows["a1"][column] == "0"
        assert rows["a2"][column] == "2"


# ── manifest column names: canonical over legacy, and a missing one named (#170, ADR 0034) ──


def test_manifest_column_prefers_canonical_over_legacy():
    # When canonical and legacy are both present, canonical always wins.
    fieldnames = ["analysis_id", "trait_id", "sample_size", "n", "source_file", "filtered_file"]
    assert mc.manifest_column(fieldnames, "analysis_id") == "analysis_id"
    assert mc.manifest_column(fieldnames, "sample_size") == "sample_size"
    assert mc.manifest_column(fieldnames, "source_file") == "source_file"
    assert mc.manifest_column(fieldnames, "analysis_label") is None


def test_required_manifest_column_raises_with_informative_message():
    with pytest.raises(
        ValueError,
        match=r"manifest /tmp/test\.tsv is missing required column: 'analysis_id' "
        r"\(legacy name 'trait_id'\)",
    ):
        mc.required_manifest_column(["other"], "analysis_id", "/tmp/test.tsv")

    with pytest.raises(
        ValueError,
        match=r"manifest /tmp/test\.tsv is missing required column: 'source_file' "
        r"\(legacy aliases: 'file_path', 'filtered_file'\)",
    ):
        mc.required_manifest_column(["other"], "source_file", "/tmp/test.tsv")

    with pytest.raises(
        ValueError,
        match=r"missing required column: 'unaliased_col'",
    ):
        mc.required_manifest_column(["other"], "unaliased_col")
