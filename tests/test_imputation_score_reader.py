"""Provider-declared imputation quality in GWAS-SSF's three public streams (#175)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from opengwasdb.readers.gwas_ssf import GwasSsfReader
from opengwasdb.readers.interface import (
    ImputationScoreDeclaration,
    ImputationScoreKind,
    ImputationScoreStatus,
)
from opengwasdb.readers.tabular import metrics_chunks_from_rows

_HEADER = (
    "chromosome\tbase_pair_location\tother_allele\teffect_allele\tbeta\t"
    "standard_error\teffect_allele_frequency"
)


def _file(path: Path, headers: str, scores: list[str]) -> Path:
    path.write_text(
        _HEADER
        + "\t"
        + headers
        + "\n"
        + "".join(
            f"1\t{100 + i}\tA\tG\t0.2\t0.1\t0.1\t{score}\n" for i, score in enumerate(scores)
        ),
        encoding="utf-8",
    )
    return path


def _declared(
    name: str = "info", kind: ImputationScoreKind = ImputationScoreKind.IMPUTATION_INFO
) -> ImputationScoreDeclaration:
    return ImputationScoreDeclaration(
        name, kind, "provider documentation: imputation INFO for this Analysis"
    )


def test_declared_score_same_on_associations_rows_and_bounded_chunks(tmp_path: Path) -> None:
    values = ["0", "0.6", "1", "", "NA", "#NA", "bogus", "inf", "-0.1", "1.01"]
    path = _file(tmp_path / "quality.tsv", "info", values)
    reader = GwasSsfReader(path, chunk_rows=2, imputation_score_declaration=_declared())
    expected = [
        ImputationScoreStatus.USABLE,
        ImputationScoreStatus.USABLE,
        ImputationScoreStatus.USABLE,
        ImputationScoreStatus.MISSING,
        ImputationScoreStatus.MISSING,
        ImputationScoreStatus.MISSING,
        ImputationScoreStatus.MALFORMED,
        ImputationScoreStatus.NONFINITE,
        ImputationScoreStatus.OUT_OF_RANGE,
        ImputationScoreStatus.OUT_OF_RANGE,
    ]
    associations = list(reader.stream_associations())
    rows = list(reader.stream_metrics())
    chunks = list(reader.stream_metric_chunks())
    assert len(associations) == len(rows) == sum(map(len, chunks)) == len(values)
    assert [row.imputation_score.status for row in rows] == expected
    assert [a.imputation_score for a in associations] == [row.imputation_score for row in rows]
    assert [s for chunk in chunks for s in chunk.imputation_score_status] == expected
    assert [row.imputation_score.value for row in rows[:3]] == [0.0, 0.6, 1.0]
    assert [float(v) for chunk in chunks for v in chunk.imputation_score][:3] == [0.0, 0.6, 1.0]
    # Scored rows with no number are missing/malformed/nonfinite; a finite score
    # outside [0, 1] keeps its number and is `OUT_OF_RANGE` but still usable
    # (stores #176).
    assert all(row.imputation_score.value is None for row in rows[3:8])
    assert [row.imputation_score.value for row in rows[8:]] == [-0.1, 1.01]
    assert all(
        math.isnan(float(v)) for v in [v for chunk in chunks for v in chunk.imputation_score][3:8]
    )
    assert [float(v) for chunk in chunks for v in chunk.imputation_score][8:] == [-0.1, 1.01]
    fallback_chunks = list(metrics_chunks_from_rows(rows, chunk_rows=2))
    assert [s for chunk in fallback_chunks for s in chunk.imputation_score_status] == expected


@pytest.mark.parametrize(
    "name,kind,provenance",
    [
        ("", ImputationScoreKind.IMPUTATION_INFO, "provider"),
        ("info", "other", "provider"),
        ("info", ImputationScoreKind.IMPUTATION_INFO, "  "),
    ],
)
def test_declaration_requires_exact_name_kind_and_provenance(
    name: str, kind: ImputationScoreKind, provenance: str
) -> None:
    with pytest.raises(ValueError):
        ImputationScoreDeclaration(name, kind, provenance)
