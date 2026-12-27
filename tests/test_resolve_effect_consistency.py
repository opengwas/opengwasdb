"""The resolver checks a source's effect against its own p-value (#345, ADR 0069).

A source whose `beta` holds odds ratios, or whose `odds_ratio` holds log-odds,
is read without complaint -- both are finite numbers -- and the z-score a build
would store from it is wrong by a scale. The source's own p-value is the
independent witness. These tests drive `resolve_analysis` and
`resolve_analyses_manifest` on small GWAS-SSF files built here, so the verdict
each is expected to reach comes from how the file was made, not from running the
check on it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from test_resolve import _GATES, _alid, _panel_frequencies
from test_resolve import _write_panel as _write_resolve_panel
from test_resolve_manifest import _write_panel as _write_manifest_panel

from opengwasdb.ancestry.reference import AncestryReference
from opengwasdb.build.effect_consistency import (
    ConsistencySkip,
    EffectConsistencyPolicy,
)
from opengwasdb.build.resolve import AnalysisRequest, AnalysisResolution, resolve_analysis
from opengwasdb.build.resolve_manifest import read_resolve_manifest, resolve_analyses_manifest
from opengwasdb.model.enums import OriginalSdMethod, StoredEffectScale
from opengwasdb.model.p_value_test import PValueTest
from opengwasdb.readers.column_map import COLUMN_MAP_CAPABILITY, as_column_map
from opengwasdb.readers.gwas_ssf import _METRICS_COLUMNS, GwasSsfReader
from opengwasdb.readers.registry import resolve_reader
from opengwasdb.readers.tabular import stream_projected_metric_chunks

N_ROWS = 120
_SE = 0.05
#: |z| from 0.5 to 12: source p-values from ~0.6 down to ~1e-33.
_Z = np.concatenate([np.linspace(0.5, 12.0, N_ROWS // 2), -np.linspace(0.6, 11.0, N_ROWS // 2)])


@pytest.fixture
def panel(tmp_path: Path) -> AncestryReference:
    return _write_resolve_panel(
        tmp_path, [_alid(index) for index in range(200)], _panel_frequencies()
    )


def _two_sided_p(z: np.ndarray) -> np.ndarray:
    return 2.0 * stats.norm.sf(np.abs(z))


def _write(path: Path, columns: Sequence[str], cells: dict[str, Sequence[object]]) -> Path:
    """One GWAS-SSF file; `cells` maps a column name to its per-row values."""
    rows = len(next(iter(cells.values())))
    lines = ["\t".join(columns)]
    for index in range(rows):
        fixed = {
            "chromosome": "1",
            "base_pair_location": str(1000 + index),
            "effect_allele": "A",
            "other_allele": "C",
            "effect_allele_frequency": "0.3",
        }
        values = {**fixed, **{name: str(column[index]) for name, column in cells.items()}}
        lines.append("\t".join(values[column] for column in columns))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


_BASE = ["chromosome", "base_pair_location", "effect_allele", "other_allele"]


def _beta_file(tmp_path: Path, *, beta_holds: str = "beta", p_scale: float = 1.0) -> Path:
    """A source built from known z: beta = z * se, p = the two-sided p of z.

    `beta_holds="odds_ratio"` writes exp(beta) into the `beta` column -- the
    defect of GCST002047.
    """
    beta = _Z * _SE
    shown = np.exp(beta) if beta_holds == "odds_ratio" else beta
    return _write(
        tmp_path / "beta.tsv",
        [*_BASE, "beta", "standard_error", "p_value", "effect_allele_frequency"],
        {
            "beta": [f"{v:.10g}" for v in shown],
            "standard_error": [f"{_SE:.10g}"] * N_ROWS,
            "p_value": [f"{v:.6g}" for v in _two_sided_p(_Z) * p_scale],
        },
    )


def _log_odds_in_odds_ratio_file(tmp_path: Path) -> Path:
    """The defect of GCST004461: log-odds written into `odds_ratio`.

    Every effect is positive so every row stays usable and the row-wise reading
    `log(odds_ratio)` is finite on all of them.
    """
    z = np.abs(_Z)
    return _write(
        tmp_path / "logodds.tsv",
        [*_BASE, "odds_ratio", "standard_error", "p_value"],
        {
            "odds_ratio": [f"{v:.10g}" for v in z * _SE],
            "standard_error": [f"{_SE:.10g}"] * N_ROWS,
            "p_value": [f"{v:.6g}" for v in _two_sided_p(z)],
        },
    )


def _resolve(
    path: Path,
    panel: AncestryReference,
    *,
    policy: EffectConsistencyPolicy | None = None,
    evidence_sample: int = 20_000,
    p_value_test: PValueTest = PValueTest.WALD_1DF,
) -> AnalysisResolution:
    request = AnalysisRequest(
        "GCST000001", path, 20_000.0, OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF,
        StoredEffectScale.SD,
        **({} if policy is None else {"effect_consistency_policy": policy}),
        p_value_test=p_value_test,
    )
    return _resolve_request(request, path, panel, evidence_sample=evidence_sample)


def _resolve_request(
    request: AnalysisRequest, path: Path, panel: AncestryReference, *, evidence_sample: int = 20_000
) -> AnalysisResolution:
    return resolve_analysis(
        request,
        reader=GwasSsfReader(path),
        reference=panel,
        gates=_GATES,
        evidence_sample=evidence_sample,
    )


def _projected(path: Path):
    chunks = list(stream_projected_metric_chunks(path, _METRICS_COLUMNS))
    return {
        name: np.concatenate([getattr(chunk, name) for chunk in chunks])
        for name in ("beta", "se", "p_value", "se_from_p_value")
    }


def _assert_meaningful(path: Path, *, admitted: int = N_ROWS) -> dict[str, np.ndarray]:
    """The fixture reaches the check: rows admitted, p-values present and wide-ranging."""
    columns = _projected(path)
    assert len(columns["beta"]) == admitted
    assert np.isfinite(columns["p_value"]).all()
    log_p = np.log10(columns["p_value"])
    assert log_p.max() - log_p.min() > 20, "p-values must span orders of magnitude"
    return columns


# --- refusal -----------------------------------------------------------------


def test_a_beta_column_holding_odds_ratios_is_refused(tmp_path: Path, panel):
    path = _beta_file(tmp_path, beta_holds="odds_ratio")
    columns = _assert_meaningful(path)
    # The effects really are on the wrong scale: every value is exp(true beta),
    # near 1, where a beta of this study would be within +-0.6.
    assert np.allclose(np.log(columns["beta"]), _Z * _SE, atol=1e-8)
    assert columns["beta"].min() > 0.5

    result = _resolve(path, panel)

    assert result.error, "an effect on the wrong scale must fail the resolution"
    assert "p-value" in result.error and "threshold 1" in result.error
    assert result.phenotype_sd is None
    measured = result.diagnostics.effect_consistency
    assert measured is not None and measured.refused
    assert measured.n_rows_compared == N_ROWS
    assert measured.median_abs_delta is not None and measured.median_abs_delta > 5.0
    assert f"{measured.median_abs_delta:.3g}" in result.error


def test_an_odds_ratio_column_holding_log_odds_is_refused(tmp_path: Path, panel):
    path = _log_odds_in_odds_ratio_file(tmp_path)
    columns = _assert_meaningful(path)
    # What the build would store is log(log-odds): negative for every row here,
    # which no study of effects this size produces by chance.
    assert (columns["beta"] < 0).all()

    result = _resolve(path, panel)

    assert result.error
    assert result.diagnostics.effect_consistency is not None
    assert result.diagnostics.effect_consistency.refused


# --- resolves, measurement recorded ------------------------------------------


def test_a_sample_bound_below_the_minimum_is_refused_loudly(tmp_path: Path, panel):
    path = _beta_file(tmp_path)
    with pytest.raises(ValueError, match=r"evidence_sample.*\b1\b.*min_compared_rows.*\b50\b"):
        _resolve(path, panel, evidence_sample=1)


def test_implied_p_survives_a_z_where_the_naive_form_underflows(tmp_path: Path, panel):
    # |z| = 137: 2 * sf(137) is 0.0 in float64, so a naive implementation gives
    # log10(0) = -inf. The reported p, 1e-3000 in the real world, is written at
    # the smallest value a float holds so the row stays comparable.
    assert 2.0 * stats.norm.sf(137.0) == 0.0
    path = _write(
        tmp_path / "huge.tsv",
        [*_BASE, "beta", "standard_error", "p_value"],
        {"beta": ["13.7"] * 3, "standard_error": ["0.1"] * 3, "p_value": ["5e-324"] * 3},
    )
    policy = EffectConsistencyPolicy(max_median_abs_delta=1e6, min_compared_rows=1)

    measured = _resolve(path, panel, policy=policy).diagnostics.effect_consistency

    assert measured is not None and measured.median_abs_delta is not None
    assert math.isfinite(measured.median_abs_delta)
    # By hand: ln p = ln 2 - z²/2 - ln(z√(2π)) = 0.693 - 9384.5 - 5.839 = -9389.65,
    # so log10 p = -4077.87; the reported 5e-324 is log10 = -323.31. Δ = -3754.56.
    assert measured.median_delta == pytest.approx(-3754.56, abs=0.1)


# --- a FinnGen source, through its map and through its reader -----------------


# --- disagreement among significant variants (stores #643) -------------------


def _rounded_se_file(tmp_path: Path) -> Path:
    """A rounded SE leaves the median comparison clean but moves many tail rows."""
    z = np.array(
        [0.0] * 100
        + [2.5, 2.7, 2.9, 3.1, 3.3, 3.5, 3.7, 3.9, 4.1, 4.3]
        + [5.5, 5.7, 5.9, 6.1, 6.3, 6.5, 6.7]
    )
    p = _two_sided_p(z)
    rounded_se = np.array([0.1] * 100 + [0.02] * 17)
    beta = z * 0.05
    return _write(
        tmp_path / "rounded-se.tsv",
        [*_BASE, "beta", "standard_error", "p_value", "effect_allele_frequency"],
        {
            "beta": [f"{value:.10g}" for value in beta],
            "standard_error": [f"{value:.10g}" for value in rounded_se],
            "p_value": [f"{value:.10g}" for value in p],
        },
    )


def test_rounded_standard_errors_flag_disagreement_without_refusing(
    tmp_path: Path, panel
):
    path = _rounded_se_file(tmp_path)
    columns = _projected(path)
    assert len(columns["beta"]) == 117
    assert not columns["se_from_p_value"].any()

    result = _resolve(path, panel)

    assert result.error == "", "the median comparison still passes this source"
    measured = result.diagnostics.effect_consistency
    assert measured is not None and not measured.refused
    assert measured.n_hits_z == 17
    assert measured.n_hits_p == 7
    assert measured.n_z_only_far == 10
    assert measured.n_p_only_far == 0
    assert measured.n_rows_scanned == 117
    assert measured.hits_disagree
    assert measured.se_from_p_value == 0.0


# --- skips are recorded ------------------------------------------------------


@pytest.mark.parametrize(
    ("n_z_only", "n_p_only", "flagged"),
    [(0, 0, False), (4, 0, False), (5, 0, False), (0, 6, True)],
)
def test_hit_disagreement_needs_five_rows_and_more_than_five_percent(
    tmp_path: Path, panel, n_z_only: int, n_p_only: int, flagged: bool
):
    shared = 100 - n_z_only - n_p_only
    source_z = np.array([6.0] * shared + [2.0] * n_z_only + [6.0] * n_p_only + [0.0] * 100)
    stored_z = np.array([6.0] * shared + [6.0] * n_z_only + [2.0] * n_p_only + [0.0] * 100)
    path = _write(
        tmp_path / "tail.tsv",
        [*_BASE, "beta", "standard_error", "p_value", "effect_allele_frequency"],
        {
            "beta": [f"{value:.10g}" for value in stored_z * 0.1],
            "standard_error": ["0.1"] * len(source_z),
            "p_value": [f"{value:.10g}" for value in _two_sided_p(source_z)],
        },
    )
    assert shared + n_z_only == 100 or n_p_only == 6

    measured = _resolve(path, panel).diagnostics.effect_consistency

    assert measured is not None
    assert measured.hits_disagree is flagged
    assert measured.n_z_only_far == n_z_only
    assert measured.n_p_only_far == n_p_only


def test_the_se_from_p_fraction_counts_some_derived_rows(tmp_path: Path, panel):
    standard_errors = ["" if index % 2 else "0.05" for index in range(N_ROWS)]
    path = _write(
        tmp_path / "mixed-se.tsv",
        [*_BASE, "beta", "standard_error", "p_value", "effect_allele_frequency"],
        {
            "beta": [f"{value:.8g}" for value in _Z * _SE],
            "standard_error": standard_errors,
            "p_value": [f"{value:.6g}" for value in _two_sided_p(_Z)],
        },
    )
    columns = _projected(path)
    assert columns["se_from_p_value"].sum() == 60

    measured = _resolve(path, panel).diagnostics.effect_consistency

    assert measured is not None
    assert measured.se_from_p_value == 0.5
    assert measured.n_rows_scanned == N_ROWS


def test_a_source_with_no_p_value_column_is_skipped_with_a_reason(tmp_path: Path, panel):
    path = _write(
        tmp_path / "nop.tsv",
        [*_BASE, "beta", "standard_error"],
        {"beta": [f"{v:.8g}" for v in _Z * _SE], "standard_error": [str(_SE)] * N_ROWS},
    )
    assert np.isfinite(_projected(path)["beta"]).all()

    result = _resolve(path, panel)

    assert result.error == ""
    measured = result.diagnostics.effect_consistency
    assert measured is not None and not measured.refused
    assert measured.skip_reason is ConsistencySkip.NO_SOURCE_P_VALUE
    assert measured.median_abs_delta is None
    assert measured.se_from_p_value is None


def test_a_source_whose_every_se_comes_from_its_p_value_is_skipped(tmp_path: Path, panel):
    path = _write(
        tmp_path / "pse.tsv",
        [*_BASE, "beta", "p_value"],
        {
            "beta": [f"{v:.8g}" for v in _Z * _SE],
            "p_value": [f"{v:.6g}" for v in _two_sided_p(_Z)],
        },
    )
    columns = _assert_meaningful(path)
    assert columns["se_from_p_value"].all(), "every standard error must be derived"

    result = _resolve(path, panel)

    assert result.error == ""
    measured = result.diagnostics.effect_consistency
    assert measured is not None and not measured.refused
    assert measured.skip_reason is ConsistencySkip.ALL_SE_FROM_P_VALUE
    assert measured.se_from_p_value == 1.0


def test_the_hit_counts_and_se_provenance_reach_the_resolution_record(tmp_path: Path):
    records = _records(tmp_path, {"ROUNDED": _rounded_se_file(tmp_path)})

    measured = records["ROUNDED"]["diagnostics"]["effect_consistency"]
    assert measured["n_hits_z"] == 17
    assert measured["n_hits_p"] == 7
    assert measured["n_z_only_far"] == 10
    assert measured["n_p_only_far"] == 0
    assert measured["n_rows_scanned"] == 117
    assert measured["hits_disagree"] is True
    assert measured["se_from_p_value"] == 0.0


# --- the Resolution Record ---------------------------------------------------


def _manifest(
    tmp_path: Path, sources: dict[str, Path], declared: dict[str, str] | None = None
) -> Path:
    """One row per source; `declared` gives an Analysis another p-value test."""
    columns = [
        "analysis_id", "source_file", "source_reader_capability", "source_genome_build",
        "stored_effect_scale", "original_sd_method", "sample_size", "p_value_test",
    ]
    lines = ["\t".join(columns)]
    for analysis_id, source in sources.items():
        lines.append(
            "\t".join(
                [analysis_id, str(source), "opengwasdb.gwas-ssf", "GRCh38",
                 "sd", "source_provided", "1000",
                 (declared or {}).get(analysis_id, "wald_1df")]
            )
        )
    path = tmp_path / "manifest.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _records(
    tmp_path: Path, sources: dict[str, Path], declared: dict[str, str] | None = None, **kwargs
) -> dict[str, dict]:
    reference, groups, _ = _write_manifest_panel(tmp_path / "reference")
    summary = resolve_analyses_manifest(
        _manifest(tmp_path, sources, declared),
        tmp_path / "records",
        ancestry_reference=reference,
        ancestry_groups=groups,
        reference_build="GRCh38",
        n_workers=1,
        **kwargs,
    )
    return {
        analysis_id: json.loads((summary.records_dir / f"{analysis_id}.json").read_text())
        for analysis_id in sources
    }


# --- the second refusal: a stored z deflated against the source p (#370) -----

#: Source p-values uniform on (0, 1): a null-dominated Analysis. Their median
#: -log10 p is log10(2) = 0.301, the deflated-z fixture's signed median.
_N_NULL = 400
_NULL_Z = stats.norm.ppf(1.0 - (np.arange(_N_NULL) + 0.5) / (2.0 * _N_NULL))


def _deflated_file(tmp_path: Path) -> Path:
    """SPACox's defect (GCST90275159-66): beta 9.0 and se 1000 on every row.

    The stored z is 0.009 on every row, carrying no signal, while the file's p
    carries the true signal of a null-dominated study.
    """
    return _write(
        tmp_path / "deflated.tsv",
        [*_BASE, "beta", "standard_error", "p_value", "effect_allele_frequency"],
        {
            "beta": ["9.0"] * _N_NULL,
            "standard_error": ["1000"] * _N_NULL,
            "p_value": [f"{v:.8g}" for v in _two_sided_p(_NULL_Z)],
        },
    )


def _signed_and_absolute_medians(path: Path) -> tuple[float, float]:
    from opengwasdb.build.effect_consistency import log10_two_sided_p

    columns = _projected(path)
    z = columns["beta"] / columns["se"]
    delta = log10_two_sided_p(z) - np.log10(columns["p_value"])
    return float(np.median(delta)), float(np.median(np.abs(delta)))


def test_a_deflated_z_is_refused_by_the_signed_rule_though_its_abs_median_is_under_one(
    tmp_path: Path, panel
):
    path = _deflated_file(tmp_path)
    signed, absolute = _signed_and_absolute_medians(path)
    # The fixture reaches the second rule only: the |Δ| rule cannot fire on it.
    assert 0.25 < signed < 0.35
    assert absolute < 1.0

    result = _resolve(path, panel)

    assert result.error, "a z carrying no signal beside a p that does must be refused"
    measured = result.diagnostics.effect_consistency
    assert measured is not None and measured.refused
    assert measured.refused_by == "median_delta"
    assert measured.median_delta is not None and 0.25 < measured.median_delta < 0.35
    assert "median signed" in result.error and "above the threshold 0.1" in result.error
    assert f"{measured.median_delta:.3g}" in result.error


def _finngen_with_halved_complement_p(tmp_path: Path) -> Path:
    """GCST90446466's defect: `p_value` holds 1 - p/2; beta and se are sound."""
    lines = ["#chrom\tpos\tref\talt\trsids\tnearest_genes\tpval\tmlogp\tbeta\tsebeta\taf_alt"]
    p = 1.0 - _two_sided_p(_Z) / 2.0
    for index in range(N_ROWS):
        lines.append(
            f"1\t{1000 + index}\tC\tA\t\tG\t{p[index]:.8g}\t0\t{_Z[index] * _SE:.10g}\t{_SE}\t0.3"
        )
    path = tmp_path / "mislabelled_p.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _map_without_p_value(tmp_path: Path):
    text = (
        Path(__file__).parents[1] / "opengwasdb/readers/column_maps/finngen-r13.toml"
    ).read_text(encoding="utf-8")
    assert 'p_value = "pval"' in text and 'p_value_form = "p"' in text
    declared = text.replace('p_value = "pval"\n', "").replace('p_value_form = "p"\n', "")
    assert "pval" not in declared.replace("`pval`", "")
    path = tmp_path / "no-p.toml"
    path.write_text(declared.replace('name = "finngen-r13"', 'name = "no-p"'), encoding="utf-8")
    return as_column_map(path)


def test_a_source_whose_map_omits_p_value_is_skipped_not_refused(tmp_path: Path, panel):
    path = _finngen_with_halved_complement_p(tmp_path)
    request = AnalysisRequest(
        "FG1", path, 20_000.0, OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF, StoredEffectScale.SD,
        p_value_test=PValueTest.WALD_1DF,
    )

    def resolve_through(column_map):
        reader = resolve_reader(
            COLUMN_MAP_CAPABILITY, path, StoredEffectScale.SD, column_map=column_map
        )
        return resolve_analysis(request, reader=reader, reference=panel, gates=_GATES)

    # Read through a map that declares `pval`, the mislabelled column is refused...
    declared = resolve_through(as_column_map("finngen-r13"))
    assert declared.error
    # ...and through one that does not, the sound beta and se resolve, the check skipped.
    omitted = resolve_through(_map_without_p_value(tmp_path))
    assert omitted.error == ""
    measured = omitted.diagnostics.effect_consistency
    assert measured is not None and not measured.refused
    assert measured.skip_reason is ConsistencySkip.NO_SOURCE_P_VALUE


def test_the_signed_threshold_is_validated_and_in_the_fingerprint():
    default = EffectConsistencyPolicy()
    assert default.max_median_delta == 0.1
    assert default.as_fingerprint() == {
        "max_median_abs_delta": 1.0, "max_median_delta": 0.1, "min_compared_rows": 50,
    }
    changed = EffectConsistencyPolicy(max_median_delta=0.2)
    assert changed.as_fingerprint() != default.as_fingerprint()
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_median_delta"):
            EffectConsistencyPolicy(max_median_delta=bad)


def test_a_deflated_record_names_the_rule_that_refused_it(tmp_path: Path):
    records = _records(tmp_path, {"DEFLATED": _deflated_file(tmp_path)})

    record = records["DEFLATED"]
    assert record["status"] == "controlled_failure"
    measured = record["diagnostics"]["effect_consistency"]
    assert measured["refused"] is True and measured["refused_by"] == "median_delta"


# --- the declared p-value test (#371, ADR 0085) ------------------------------


def test_a_manifest_that_declares_no_p_value_test_is_refused(tmp_path: Path):
    path = _manifest(tmp_path, {"X": _beta_file(tmp_path)})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].endswith("\tp_value_test")
    path.write_text("".join(line.rsplit("\t", 1)[0] + "\n" for line in lines), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required column 'p_value_test'.*no default"):
        read_resolve_manifest(path)


@pytest.mark.parametrize("cell", [" "])
def test_a_blank_or_unknown_declaration_names_its_analysis(tmp_path: Path, cell: str):
    path = _manifest(tmp_path, {"X": _beta_file(tmp_path)}, {"X": cell})

    with pytest.raises(ValueError, match="analysis 'X': invalid p_value_test"):
        read_resolve_manifest(path)


#: The constructor as a caller without the engine's types sees it: opengwasdb-stores
#: imports it untyped and passes its manifest's cell.
_UNTYPED_REQUEST: Callable[..., AnalysisRequest] = AnalysisRequest


def _untyped_request(declared: object, path: Path | str = "x.tsv.gz") -> AnalysisRequest:
    return _UNTYPED_REQUEST(
        "GCST000001", path, 20_000.0, OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF,
        p_value_test=declared,
    )


def test_a_declaration_given_as_its_string_is_the_declaration(tmp_path: Path, panel):
    """A caller holding the manifest's cell, not the enum, gets the same verdict.

    The resolver compares the declaration by identity. Unconverted, the string
    "mr_mega" would match neither the refusal nor the skip, so it would be read
    as a Wald test, silently.
    """
    path = _beta_file(tmp_path, beta_holds="odds_ratio")
    assert _resolve(path, panel).error, "the source must fail when declared a Wald test"

    refused = _resolve_request(_untyped_request("mr_mega", path), path, panel)
    assert refused.error.startswith("p_value_test is mr_mega")
    assert refused.diagnostics.rows_read == 0

    joint = _resolve_request(_untyped_request("joint_2df", path), path, panel)
    assert not joint.error
    assert joint.diagnostics.effect_consistency.skip_reason is ConsistencySkip.JOINT_TEST_P_VALUE
    assert joint.diagnostics.effect_consistency.n_hits_z == 0
    assert joint.diagnostics.effect_consistency.n_hits_p == 0
    assert joint.diagnostics.effect_consistency.n_rows_scanned == 0


@pytest.mark.parametrize("value", ["MR_MEGA"])
def test_a_request_with_an_unknown_declaration_is_refused_when_made(value: object):
    with pytest.raises(ValueError, match="analysis 'GCST000001': invalid p_value_test"):
        _untyped_request(value)


