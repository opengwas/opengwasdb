"""Provider-declared INFO policy at the public analyses.tsv and resolver seams (#175, #176)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_resolve_manifest import _write_panel

from opengwasdb.build.resolve_manifest import read_resolve_manifest, resolve_analyses_manifest
from opengwasdb.model.analyses import validate_analyses
from opengwasdb.model.info_score_policy import (
    InfoScorePolicy,
    InfoScoreState,
    parse_info_score_policy,
)
from opengwasdb.readers.interface import ImputationScoreDeclaration, ImputationScoreKind
from opengwasdb.store_reader.analyses import read_analyses

BASE = {
    "analysis_id": "GCST1",
    "source_file": "example.tsv.gz",
    "source_reader_capability": "opengwasdb.gwas-ssf",
    "source_genome_build": "GRCh38",
    "stored_effect_scale": "sd",
    "sample_size_kind": "total",
    "sample_size_scope": "analysis_level",
    "sample_size": "1000",
    "original_effect_scale": "sd",
    "original_sd_method": "source_provided",
    "ancestry_assignment_method": "source_trusted_no_af",
    "p_value_test": "wald_1df",
}
DECLARATION = {
    "imputation_score_column": "quality_metric",
    "imputation_score_kind": "imputation_info",
    "imputation_score_provenance": (
        "Provider documentation: Table 2 reports per-variant imputation INFO"
    ),
}


def _manifest(tmp_path, **updates):
    row = {**BASE, **updates}
    path = tmp_path / "analyses.tsv"
    path.write_text("\t".join(row) + "\n" + "\t".join(row.values()) + "\n")
    return path


@pytest.mark.parametrize("updates,fragment", [
    ({"info_score_threshold": "NaN", **DECLARATION}, "NaN"),
    ({"info_score_threshold": "inf"}, "info_score_threshold"),
    (
        {"info_score_threshold": "0.5", **DECLARATION, "imputation_score_kind": "frequency"},
        "imputation_score_kind",
    ),
    (
        {"info_score_threshold": "0.5", **DECLARATION,
         "source_reader_capability": "opengwasdb.gwas-vcf"},
        "source_reader_capability",
    ),
])
def test_public_and_resolver_reject_unsafe_manifest(tmp_path, updates, fragment):
    path = _manifest(tmp_path, **updates)
    errors = validate_analyses(read_analyses(path))
    assert errors and fragment in errors[0]
    with pytest.raises(ValueError, match=fragment):
        read_resolve_manifest(path)


def test_policy_never_uses_header_or_provenance_from_column_name():
    assert parse_info_score_policy({**BASE, "INFO": "0.9"}).imputation_score_declaration is None
    with pytest.raises(ValueError, match="imputation_score_provenance"):
        parse_info_score_policy({
            **BASE, "info_score_threshold": "0.5", **DECLARATION,
            "imputation_score_provenance": "quality_metric",
        })


def test_duplicate_manifest_policy_column_is_ambiguous(tmp_path):
    path = _manifest(tmp_path, info_score_threshold="0.8", **DECLARATION)
    text = path.read_text()
    path.write_text(
        text.replace("info_score_threshold", "info_score_threshold\tinfo_score_threshold")
    )
    errors = validate_analyses(read_analyses(path))
    assert any("ambiguous INFO policy column" in error for error in errors)
    with pytest.raises(ValueError, match="ambiguous INFO policy column"):
        read_resolve_manifest(path)


SCORE_DECLARATION = ImputationScoreDeclaration(
    "quality_metric", ImputationScoreKind.IMPUTATION_INFO, "Provider Table 2 INFO"
)


# ── the resolver (#175, #176) ────────────────────────────────────────────────
# The fixture's canonical rows carry one score per disposition. Only a *usable*
# score below a positive threshold is dropped.


@pytest.fixture
def sources(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    ref, groups, _ = _write_panel(tmp_path / "reference")
    axis = tmp_path / "axis.tsv"
    axis.write_text("alid\n" + "\n".join(f"1:{1000 + i}:A:C" for i in range(50)) + "\n")
    source = tmp_path / "scores.tsv"
    source.write_text(
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\t"
        "standard_error\teffect_allele_frequency\tquality_metric\tINFO\n"
        + "\n".join(
            f"1\t{pos}\tA\tC\t{beta}\t0.1\t0.3\t{score}\t0.99"
            for pos, beta, score in (
                (1000, "0.2", "0.69"), (1001, "0.2", "0.7"),
                (2000, "0.2", "0.8"), (1002, "0.2", "NA"),
                (1003, "0.2", "oops"), (1004, "0.2", "inf"),
                (1005, "0.2", "1.1"), (1006, "NA", "0.9"),
            )
        ) + "\n"
    )
    return ref, groups, axis, source


def _resolve_manifest(
    path: Path, source: Path, policy: str, analysis_id: str = "GCST_INFO",
    method: str = "source_provided",
) -> Path:
    names = ["analysis_id", "source_file", "source_reader_capability", "source_genome_build",
             "stored_effect_scale", "original_sd_method", "sample_size", "p_value_test"]
    values = [analysis_id, str(source), "opengwasdb.gwas-ssf", "GRCh38", "sd", method, "1000",
              "wald_1df"]
    if policy != "legacy":
        names.append("info_score_threshold")
        values.append(policy)
    if policy not in ("legacy", "NaN"):
        names += ["imputation_score_column", "imputation_score_kind",
                  "imputation_score_provenance"]
        values += ["quality_metric", "imputation_info", "Provider Table 2 INFO"]
    path.write_text("\t".join(names) + "\n" + "\t".join(values) + "\n")
    return path


def _resolve(tmp_path: Path, sources: tuple[Path, Path, Path, Path], policy: str,
             *, source: Path | None = None, max_rows: int | None = None,
             method: str = "source_provided", resume: bool = False) -> dict:
    ref, groups, axis, original = sources
    summary = resolve_analyses_manifest(
        _resolve_manifest(tmp_path / "manifest.tsv", source or original, policy, method=method),
        tmp_path / "records",
        ancestry_reference=ref, ancestry_groups=groups, reference_build="GRCh38",
        variant_reference=axis, max_rows=max_rows, n_workers=1, resume=resume,
    )
    assert summary.n_total == 1
    return json.loads((summary.records_dir / "GCST_INFO.json").read_text())


def test_declared_column_missing_is_a_controlled_failure(tmp_path: Path, sources):
    no_column = tmp_path / "no_column.tsv"
    no_column.write_text("\n".join(
        "\t".join(cell for index, cell in enumerate(line.split("\t")) if index != 7)
        for line in sources[3].read_text().splitlines()
    ) + "\n")
    missing = _resolve(tmp_path, sources, "0.7", source=no_column)
    assert missing["status"] == "controlled_failure"
    assert "GCST_INFO" in missing["error"]
    assert "quality_metric" in missing["error"]


def test_policy_state_cannot_contradict_threshold_and_declaration():
    assert InfoScorePolicy().state is InfoScoreState.LEGACY_ABSENT
    assert InfoScorePolicy(state=InfoScoreState.UNAVAILABLE).info_score_threshold is None
    assert InfoScorePolicy(0.0, SCORE_DECLARATION, InfoScoreState.DISABLED).state is (
        InfoScoreState.DISABLED
    )
    assert InfoScorePolicy(0.7, SCORE_DECLARATION, InfoScoreState.FILTERED).state is (
        InfoScoreState.FILTERED
    )
    for kwargs in (
        {"info_score_threshold": 0.7},
        {"imputation_score_declaration": SCORE_DECLARATION},
        {"info_score_threshold": 0.7, "imputation_score_declaration": SCORE_DECLARATION},
        {"info_score_threshold": 0.7, "imputation_score_declaration": SCORE_DECLARATION,
         "state": InfoScoreState.DISABLED},
        {"info_score_threshold": 0.0, "imputation_score_declaration": SCORE_DECLARATION,
         "state": InfoScoreState.FILTERED},
        {"state": InfoScoreState.FILTERED},
        # `no_usable_scores` is an outcome, never a constructible policy state.
        {"info_score_threshold": 0.7, "imputation_score_declaration": SCORE_DECLARATION,
         "state": InfoScoreState.NO_USABLE_SCORES},
        {"info_score_threshold": -0.1, "imputation_score_declaration": SCORE_DECLARATION,
         "state": InfoScoreState.FILTERED},
        {"info_score_threshold": float("nan"), "imputation_score_declaration": SCORE_DECLARATION,
         "state": InfoScoreState.FILTERED},
    ):
        with pytest.raises(ValueError):
            InfoScorePolicy(**kwargs)
