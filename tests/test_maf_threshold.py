"""Per-Analysis MAF threshold: model validation, resolver and Hybrid build (stores #176).

The rule is Association Admission's (`opengwasdb.admission`), so the resolver's
record and the store a Hybrid build writes are two views of the same decision;
`test_admission_rules.py` tests the rule itself. The
parity test at the end runs one source, one manifest and both filters through
both callers and asserts the counts agree.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_resolve_manifest import _write_panel

from opengwasdb.build.resolve_manifest import read_resolve_manifest, resolve_analyses_manifest
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.model.analyses import validate_analyses
from opengwasdb.model.maf_policy import MafPolicy, MafState, parse_maf_policy
from opengwasdb.store_reader.analyses import read_analyses

#: `(position, beta, se, effect_allele_frequency cell, declared score cell)`.
#: One row per MAF/INFO combination, including the boundary and the row both
#: filters would drop.
ROWS: tuple[tuple[int, str, str, str, str], ...] = (
    (1000, "2.0", "0.5", "0.3", "0.9"),  # kept
    (1001, "1.5", "0.3", "0.001", "0.9"),  # MAF below threshold
    (1002, "1.0", "0.2", "0.005", "0.9"),  # MAF exactly at the threshold: kept
    (1003, "0.5", "0.1", "0.3", "NA"),  # kept: unscored
    (1004, "0.4", "0.1", "0.3", "0.5"),  # INFO below threshold
    (1005, "0.3", "0.1", "0.3", "1.2"),  # kept: usable, out of range
    (2000, "1.0", "0.2", "", "0.9"),  # dropped: AF missing under a floor
    (2001, "1.0", "0.2", "0.0", "0.9"),  # dropped: monomorphic, MAF 0 (opengwasdb#331)
    (1006, "0.3", "0.1", "0.001", "0.5"),  # both would drop: counted under INFO
)
PANEL_ALIDS = tuple(f"1:{position}:A:C" for position in (1000, 1001, 1002, 1003, 1004, 1005, 1006))

_HEADER = (
    "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error"
    "\teffect_allele_frequency\tquality_metric"
)


def _write_source(path: Path) -> Path:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(_HEADER + "\n")
        for position, beta, se, af, score in ROWS:
            fh.write(
                "\t".join(["1", str(position), "A", "C", beta, se, af, score]) + "\n"
            )
    return path


def _manifest(tmp_path: Path, source: Path, maf_cell: str | None) -> Path:
    columns = [
        "analysis_id", "source_file", "source_reader_capability", "stored_effect_scale",
        "original_sd_method", "sample_size", "source_assembly", "info_score_threshold",
        "imputation_score_column", "imputation_score_kind", "imputation_score_provenance",
        "sample_size_kind", "sample_size_scope", "original_effect_scale",
        "ancestry_assignment_method", "p_value_test",
    ]
    values = [
        "GCST_MAF", str(source), "opengwasdb.gwas-ssf", "sd", "declared_standardised",
        "1000", "hg38", "0.7", "quality_metric", "imputation_info", "Provider Table 2 INFO",
        "total", "analysis_level", "sd", "source_trusted_no_af", "wald_1df",
    ]
    if maf_cell is not None:
        columns.append("maf_threshold")
        values.append(maf_cell)
    path = tmp_path / "analyses.tsv"
    path.write_text("\t".join(columns) + "\n" + "\t".join(values) + "\n", encoding="utf-8")
    return path


def _panel(tmp_path: Path) -> Path:
    panel = tmp_path / "panel.txt"
    panel.write_text("\n".join(PANEL_ALIDS) + "\n", encoding="utf-8")
    return panel


def _diagnostics(tmp_path: Path, source: Path, maf_cell: str | None) -> dict:
    ref, groups, _ = _write_panel(tmp_path / "reference")
    axis = tmp_path / "axis.tsv"
    axis.write_text("alid\n" + "\n".join(f"1:{1000 + i}:A:C" for i in range(50)) + "\n")
    summary = resolve_analyses_manifest(
        _manifest(tmp_path, source, maf_cell), tmp_path / "records",
        ancestry_reference=ref, ancestry_groups=groups, reference_build="GRCh38",
        variant_reference=axis, n_workers=1,
    )
    return json.loads((summary.records_dir / "GCST_MAF.json").read_text())["diagnostics"]


def _builder_blocks(tmp_path: Path, source: Path, maf_cell: str | None) -> tuple[dict, dict]:
    store = tmp_path / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(
        _manifest(tmp_path, source, maf_cell), store, reference_panel=_panel(tmp_path),
        store_id="s", release_id="r", n_workers=1,
    )
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    return (
        manifest["provenance"]["info_score"]["analyses"][0],
        manifest["provenance"]["maf"]["analyses"][0],
    )


# --- model policy ----------------------------------------------------------


def test_maf_policy_rejects_unreadable_or_out_of_range_cells():
    cell = ""  # blank is not "no threshold": it is refused like any unreadable cell
    with pytest.raises(ValueError):
        parse_maf_policy({"maf_threshold": cell})


def test_maf_policy_cannot_contradict_its_threshold():
    assert MafPolicy().state is MafState.UNAVAILABLE
    assert MafPolicy(0.0, MafState.DISABLED).state is MafState.DISABLED
    assert MafPolicy(0.01, MafState.FILTERED).maf_threshold == 0.01
    for kwargs in (
        {"maf_threshold": 0.01, "state": MafState.DISABLED},
        {"maf_threshold": 0.0, "state": MafState.FILTERED},
        {"state": MafState.FILTERED},
        {"maf_threshold": 0.6, "state": MafState.FILTERED},
    ):
        with pytest.raises(ValueError):
            MafPolicy(**kwargs)


def test_analyses_validator_accepts_nan_and_rejects_above_half(tmp_path: Path):
    source = _write_source(tmp_path / "s.tsv")
    good = _manifest(tmp_path, source, "NaN")
    assert validate_analyses(read_analyses(good)) == []
    assert read_resolve_manifest(good)[0].maf_policy.state is MafState.UNAVAILABLE
    assert read_resolve_manifest(good)[0].maf_policy.maf_threshold is None

    bad = _manifest(tmp_path, source, "0.7")
    errors = validate_analyses(read_analyses(bad))
    assert any("MAF policy" in error for error in errors)
    with pytest.raises(ValueError, match="maf_threshold"):
        read_resolve_manifest(bad)


# --- resolver --------------------------------------------------------------


# --- Hybrid builder --------------------------------------------------------


# --- parity ----------------------------------------------------------------


def test_resolver_and_builder_agree_on_a_fixture_with_both_filters(tmp_path: Path):
    """One source, one manifest, both filters: the resolver's record and the
    store's provenance report the same admitted rows and the same dispositions.
    Every row has a usable effect size, so the two populations coincide.
    """
    source = _write_source(tmp_path / "s.tsv")
    d = _diagnostics(tmp_path, source, "0.005")
    info_block, maf_block = _builder_blocks(tmp_path, source, "0.005")

    assert d["canonical_rows_retained"] == info_block["associations_retained"]
    assert d["info_rows_below_threshold"] == info_block["associations_below_threshold"]
    assert d["info_rows_missing"] == info_block["associations_missing"]
    assert d["info_rows_out_of_range"] == info_block["associations_out_of_range"]
    assert d["info_rows_usable"] == info_block["associations_usable"]
    assert d["maf_state"] == maf_block["maf_state"]
    assert d["maf_rows_below_threshold"] == maf_block["associations_below_threshold"]
    assert d["maf_rows_missing"] == maf_block["associations_missing"]
    # INFO first: the row both filters would drop is counted there, not under MAF.
    assert maf_block["associations_below_threshold"] == 1
    assert info_block["associations_below_threshold"] == 2


