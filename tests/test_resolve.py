"""Tests for the one-pass pre-build resolver (issue #207).

Exercised through `resolve_analysis` itself, on real GWAS-SSF files and a real
Ancestry Reference Panel written to a temporary directory, because the thing
under test is the whole path -- one scan of one source producing both an
ancestry fit and a phenotype-SD estimate -- rather than any one helper.

The two equivalences that matter are asserted against the implementations this
replaces, not against constants: the ancestry fit against
`assign_from_source` (what `assign-ancestry` calls today) and the phenotype SD
against `estimate_manifest_phenotype_sd` (what `estimate-phenotype-sd` calls
today), both on the same file.
"""

from __future__ import annotations

import gzip
import io
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest

from opengwasdb.ancestry.catalogue import assignment_method
from opengwasdb.ancestry.mixture import Gates
from opengwasdb.ancestry.reference import AncestryReference, load_reference
from opengwasdb.build.phenotype_sd import estimate_phenotype_sd
from opengwasdb.build.resolve import (
    AfReference,
    AnalysisRequest,
    AnalysisResolution,
    ScanLimit,
    ScanStop,
    SdReason,
    SdStatus,
    resolve_analysis,
)
from opengwasdb.model.enums import (
    AncestryAssignmentMethod,
    EafSource,
    OriginalSdMethod,
    StoredEffectScale,
)
from opengwasdb.model.p_value_test import PValueTest
from opengwasdb.readers.gwas_ssf import GwasSsfReader
from opengwasdb.readers.gwas_vcf import (
    GwasVcfReader,
)
from opengwasdb.readers.tabular import DEFAULT_CHUNK_ROWS

N_VARIANTS = 200
_STUDY_N = 20_000.0
_TRUE_SD = 2.0
_PANEL_GROUPS = ("United Kingdom", "Finland", "Africa (West)", "Asia (East)")
_SUPERPOP_OF = {
    "United Kingdom": "EUR",
    "Finland": "EUR",
    "Africa (West)": "AFR",
    "Asia (East)": "EAS",
}
# The harmonised GWAS-SSF columns these fixtures carry, in file order.
_SSF_COLUMNS = tuple(
    "chromosome base_pair_location effect_allele other_allele beta standard_error"
    " effect_allele_frequency".split()
)
# Deliberately looser than the ADR-0028 defaults on the residual, because this
# synthetic panel's groups differ by drift rather than by independent draws --
# see `panel` for why that shape is the honest one here. The gates are the
# caller's, which is what makes passing them in the point.
_GATES = Gates(tau=0.60, delta=0.15, n_min=10, residual_max=0.20)


@pytest.fixture
def panel(tmp_path: Path) -> AncestryReference:
    return _write_panel(
        tmp_path, [_alid(index) for index in range(N_VARIANTS)], _panel_frequencies()
    )


def _panel_frequencies() -> np.ndarray:
    """The correlated panel frequencies, from a fixed seed.

    Correlated on purpose: real populations agree about which allele is the
    common one, so a study's frequencies correlate with the reference consensus
    near +1 -- which is the separation the EAF-orientation gate reads. Groups
    drawn independently would correlate around 0.5 and would test that gate on
    data it never sees.
    """
    rng = np.random.default_rng(207)
    baseline = rng.uniform(0.05, 0.95, size=(N_VARIANTS, 1))
    drift = rng.normal(0.0, 0.08, size=(N_VARIANTS, len(_PANEL_GROUPS)))
    return np.clip(baseline + drift, 0.01, 0.99)


def _write_panel(
    directory: Path, alids: Sequence[str], frequencies: np.ndarray
) -> AncestryReference:
    """Write an Ancestry Reference Panel + its fine→super-population map, and load it."""
    directory.mkdir(parents=True, exist_ok=True)
    header = ["alid", "chromosome", "position", "effect_allele", "other_allele", "rsid"]
    lines = ["\t".join([*header, *_PANEL_GROUPS])]
    for index, alid in enumerate(alids):
        chromosome, position, a1, a2 = alid.split(":")
        cells = [alid, chromosome, position, a1, a2, f"rs{index}"]
        lines.append("\t".join([*cells, *(f"{value:.6g}" for value in frequencies[index])]))
    (directory / "ref_freqs.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    groups = ["group\tsuper_pop"]
    groups += [f"{group}\t{_SUPERPOP_OF[group]}" for group in _PANEL_GROUPS]
    (directory / "ancestry_groups.tsv").write_text("\n".join(groups) + "\n", encoding="utf-8")
    # maf_floor=0: keep every synthetic variant regardless of MAF.
    return load_reference(
        directory / "ref_freqs.tsv", directory / "ancestry_groups.tsv", maf_floor=0.0
    )


def _alid(index: int) -> str:
    """Canonical ALID for variant `index`; A1=A, so an A/C row is unflipped."""
    return f"1:{1000 + index}:A:C"


def _mixture(panel: AncestryReference, weights: Mapping[str, float]) -> np.ndarray:
    """Per-variant frequencies for a study that is `weights` of these groups."""
    frequencies = np.zeros(panel.n_variants)
    for group, weight in weights.items():
        frequencies += weight * panel.freqs[:, panel.groups.index(group)]
    return frequencies


def _se_for(frequencies: np.ndarray, *, sd: float = _TRUE_SD, n: float = _STUDY_N) -> np.ndarray:
    """The `se` ADR-0029's model implies for a known true SD -- its inverse.

    `sd_hat = median(se * sqrt(2f(1-f))) * sqrt(N)`, so a fixture built this way
    has `sd` as its exact answer rather than as an approximation a loose
    tolerance could hide a defect inside.
    """
    return sd / np.sqrt(2.0 * frequencies * (1.0 - frequencies) * n)


def _row(
    index: int,
    frequency: float,
    se: float,
    *,
    beta: float = 0.1,
    effect: str = "A",
    other: str = "C",
) -> dict[str, str]:
    """One GWAS-SSF row; `frequency` is the frequency of the *effect* allele."""
    return {
        "chromosome": "1",
        "base_pair_location": str(1000 + index),
        "effect_allele": effect,
        "other_allele": other,
        "beta": f"{beta:.10g}",
        "standard_error": f"{se:.10g}",
        "effect_allele_frequency": f"{frequency:.10g}",
    }


def _study_rows(
    frequencies: np.ndarray, *, betas: np.ndarray | None = None
) -> list[dict[str, str]]:
    se = _se_for(frequencies)
    if betas is None:
        return [
            _row(index, float(frequency), float(error))
            for index, (frequency, error) in enumerate(zip(frequencies, se, strict=True))
        ]
    return [
        _row(index, float(frequency), float(error), beta=float(beta))
        for index, (frequency, error, beta) in enumerate(
            zip(frequencies, se, betas, strict=True)
        )
    ]


def _write_ssf(
    path: Path, rows: Sequence[Mapping[str, str]], columns: Sequence[str] = _SSF_COLUMNS
) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\t".join(columns) + "\n")
        for row in rows:
            fh.write("\t".join(row[column] for column in columns) + "\n")
    return path


def _write_vcf(
    path: Path,
    freqs: np.ndarray,
    *,
    beta: float | None = 0.2,
    missing_se_at: int | None = None,
    missing_af_at: int | None = None,
    include_af: bool = True,
) -> Path:
    errors = _se_for(freqs)
    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=EZ,Number=1,Type=Float,Description="Z score">\n'
        '##FORMAT=<ID=ES,Number=1,Type=Float,Description="Effect size">\n'
        '##FORMAT=<ID=SE,Number=1,Type=Float,Description="Standard error">\n'
        + (
            '##FORMAT=<ID=AF,Number=1,Type=Float,Description="Effect allele frequency">\n'
            if include_af else ""
        )
        + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n"
    )
    rows = []
    for index, (frequency, se) in enumerate(zip(freqs, errors, strict=True)):
        se_text = "." if index == missing_se_at else f"{se:.12g}"
        es_text = "." if beta is None else f"{beta:.12g}"
        ez_text = "." if beta is None or index == missing_se_at else f"{beta / se:.12g}"
        value = f"{ez_text}:{es_text}:{se_text}"
        format_fields = "EZ:ES:SE"
        if include_af:
            af_text = "." if index == missing_af_at else f"{frequency:.12g}"
            value += f":{af_text}"
            format_fields += ":AF"
        rows.append(
            f"1\t{1000 + index}\t.\tC\tA\t.\tPASS\t.\t{format_fields}\t{value}\n"
        )
    path.write_text(header + "".join(rows), encoding="utf-8")
    return path


def _study_file(
    tmp_path: Path,
    panel: AncestryReference,
    weights: Mapping[str, float],
    *,
    name: str = "study.tsv.gz",
    columns: Sequence[str] = _SSF_COLUMNS,
    betas: np.ndarray | None = None,
) -> Path:
    frequencies = _mixture(panel, weights)
    return _write_ssf(
        tmp_path / name, _study_rows(frequencies, betas=betas), columns=columns
    )


def _resolve(
    path: Path,
    panel: AncestryReference,
    method: OriginalSdMethod = OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF,
    *,
    sample_size: float | None = _STUDY_N,
    stored_effect_scale: StoredEffectScale = StoredEffectScale.SD,
    extraction_panel: Sequence[str] | None = None,
    af_references: Mapping[str, AfReference] | None = None,
    evidence_sample: int = 20_000,
    scan_limit: ScanLimit | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> AnalysisResolution:
    return resolve_analysis(
        AnalysisRequest(
            "GCST000001", path, sample_size, method, stored_effect_scale,
            p_value_test=PValueTest.WALD_1DF,
        ),
        reader=GwasSsfReader(path, chunk_rows=chunk_rows),
        reference=panel,
        gates=_GATES,
        extraction_panel=extraction_panel,
        af_references=af_references,
        evidence_sample=evidence_sample,
        scan_limit=scan_limit,
    )


def _resolve_vcf(
    path: Path,
    panel: AncestryReference,
    method: OriginalSdMethod = OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF,
    scale: StoredEffectScale = StoredEffectScale.SD,
    af_references: Mapping[str, AfReference] | None = None,
    scan_limit: ScanLimit | None = None,
    chunk_rows: int = 50_000,
) -> AnalysisResolution:
    return resolve_analysis(
        AnalysisRequest(
            "GCST000001", path, _STUDY_N, method, scale, p_value_test=PValueTest.WALD_1DF
        ),
        reader=GwasVcfReader(path, scale, chunk_rows=chunk_rows),
        reference=panel,
        gates=_GATES,
        af_references=af_references,
        scan_limit=scan_limit,
    )


def _assigned_european(tmp_path: Path, panel: AncestryReference) -> Path:
    return _study_file(tmp_path, panel, {"United Kingdom": 1.0})


def _assert_same_fit(left, right) -> None:
    """The same ancestry fit, allowing for `assign_ancestry`'s float noise.

    The NNLS reduction order follows the dict insertion order, which follows the
    source's row order, so two orderings of the same rows differ in the last few
    bits of `residual`, the compositions and `eaf_orientation_r` -- around 1e-17
    on these numbers. Everything a caller routes on is exact, and is asserted
    exactly.
    """
    assert left.assigned_ancestry == right.assigned_ancestry
    assert left.gate_reason == right.gate_reason
    assert left.dominant_superpop == right.dominant_superpop
    assert left.af_overlap == right.af_overlap
    assert left.eaf_orientation == right.eaf_orientation
    for field in ("dominant_proportion", "runner_up_margin", "residual", "eaf_orientation_r"):
        assert getattr(left, field) == pytest.approx(getattr(right, field), abs=1e-9)
    for superpop, proportion in left.superpop_composition.items():
        assert proportion == pytest.approx(right.superpop_composition[superpop], abs=1e-9)


# --- one scan, both stages -------------------------------------------------


# --- the phenotype-SD half: every controlled outcome ------------------------


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (OriginalSdMethod.BINARY_TRAIT, SdReason.NON_QUANTITATIVE),
        (OriginalSdMethod.UNAVAILABLE, SdReason.NO_TIER_SELECTED),
    ],
)
def test_tiers_that_are_not_estimated_are_skipped_with_their_own_reason(
    tmp_path, panel, method, expected
):
    """The tier is the caller's decision, so a non-estimation tier is a skip."""
    path = _assigned_european(tmp_path, panel)

    resolution = _resolve(path, panel, method)

    assert resolution.phenotype_sd is not None
    assert resolution.phenotype_sd.status is SdStatus.SKIPPED
    assert resolution.phenotype_sd.reason is expected
    assert resolution.phenotype_sd.estimate is None


def test_reference_maf_tier_leaves_out_rows_the_reference_does_not_cover(tmp_path, panel):
    """A row the declared reference has no frequency for is left out, not filled in."""
    path = _assigned_european(tmp_path, panel)
    covered = {_alid(index): 0.5 for index in range(N_VARIANTS // 2)}

    resolution = _resolve(
        path,
        panel,
        OriginalSdMethod.ESTIMATED_FROM_REFERENCE_MAF,
        af_references={"EUR": AfReference("panel-eur", covered)},
    )

    assert resolution.phenotype_sd is not None
    assert resolution.phenotype_sd.status is SdStatus.ESTIMATED
    assert resolution.phenotype_sd.n_evidence_considered == N_VARIANTS
    assert resolution.phenotype_sd.n_estimate_inputs == N_VARIANTS // 2


def test_unassigned_ancestry_does_not_borrow_another_ancestries_reference(tmp_path, panel):
    """An admixed Analysis gets no reference, rather than the EUR one nearby."""
    path = _study_file(
        tmp_path, panel, {"United Kingdom": 0.5, "Africa (West)": 0.5}, name="admixed.tsv.gz"
    )
    lookup = {_alid(index): 0.5 for index in range(N_VARIANTS)}

    resolution = _resolve(
        path,
        panel,
        OriginalSdMethod.ESTIMATED_FROM_REFERENCE_MAF,
        af_references={"EUR": AfReference("panel-eur", lookup)},
    )

    assert resolution.ancestry is not None
    assert resolution.ancestry.assigned_ancestry is None
    assert resolution.ancestry.gate_reason in {"proportion", "margin"}
    assert resolution.phenotype_sd is not None
    assert resolution.phenotype_sd.status is SdStatus.SKIPPED
    assert resolution.phenotype_sd.reason is SdReason.NO_REFERENCE_RESOURCE_FOR_ANCESTRY
    assert resolution.phenotype_sd.reference_id == ""


def test_beta_distribution_tier_estimates_from_the_betas(tmp_path, panel):
    """The lowest-confidence tier still runs off the one scan's own betas."""
    rng = np.random.default_rng(2071)
    betas = rng.normal(0.0, 0.3, size=N_VARIANTS)
    path = _study_file(tmp_path, panel, {"United Kingdom": 1.0}, name="betas.tsv.gz", betas=betas)

    resolution = _resolve(path, panel, OriginalSdMethod.ESTIMATED_FROM_BETA_DISTRIBUTION)

    assert resolution.phenotype_sd is not None
    estimate = resolution.phenotype_sd.estimate
    assert estimate is not None
    expected = estimate_phenotype_sd(
        OriginalSdMethod.ESTIMATED_FROM_BETA_DISTRIBUTION, _STUDY_N, beta=betas
    )
    assert estimate.sd == pytest.approx(expected.sd)
    assert estimate.dispersion == pytest.approx(expected.dispersion)
    assert resolution.phenotype_sd.n_estimate_inputs == N_VARIANTS


# --- the ancestry half: gates are the caller's, semantics are not ----------


def test_other_allele_effect_orientation_is_resolved_not_mis_read(tmp_path, panel):
    """A study whose effect allele is the non-A1 allele is oriented, not flagged.

    ADR 0036's rule: the stored frequency follows the stored effect allele, so a
    swapped pair must land on the same fit as an unswapped one.
    """
    frequencies = _mixture(panel, {"United Kingdom": 1.0})
    swapped = [
        _row(index, 1.0 - float(frequency), float(error), effect="C", other="A")
        for index, (frequency, error) in enumerate(
            zip(frequencies, _se_for(frequencies), strict=True)
        )
    ]
    path = _write_ssf(tmp_path / "swapped.tsv.gz", swapped)

    resolution = _resolve(path, panel)
    unswapped = _resolve(_assigned_european(tmp_path, panel), panel)

    assert resolution.ancestry is not None
    assert resolution.ancestry.assigned_ancestry == "EUR"
    assert resolution.ancestry.gate_reason == "ok"
    _assert_same_fit(resolution.ancestry, unswapped.ancestry)


# --- bounded evidence ------------------------------------------------------


# --- controlled failures and caller errors ---------------------------------


def test_gwas_vcf_missing_se_is_not_ancestry_evidence(tmp_path, panel):
    frequencies = _mixture(panel, {"United Kingdom": 1.0})
    path = _write_vcf(tmp_path / "missing-se.vcf", frequencies, missing_se_at=0)
    resolution = _resolve_vcf(path, panel)

    assert resolution.ancestry is not None
    assert resolution.ancestry.af_overlap == N_VARIANTS - 1


def test_gwas_vcf_early_close_preserves_already_failed_query(tmp_path, panel, monkeypatch):
    path = _write_vcf(
        tmp_path / "failed-before-cap.vcf", _mixture(panel, {"United Kingdom": 1.0})
    )

    class _AlreadyFailed:
        def __init__(self, _command, *, stdout, stderr, text):
            del stdout, text
            self.stdout = io.StringIO(
                "1\t1000\t.\tC\tA\t1\t0.2\t0.1\t0.3\n"
                "1\t1001\t.\tC\tA\t1\t0.2\t0.1\t0.3\n"
            )
            stderr.write("failed before resolver cap")

        def poll(self):
            return 17

        def terminate(self):
            raise AssertionError("an already-exited process must not be terminated")

        def wait(self, timeout=None):
            del timeout
            return 17

    monkeypatch.setattr(
        "opengwasdb.readers.gwas_vcf._format_tags", lambda _path: {"EZ", "ES", "SE", "AF"}
    )
    monkeypatch.setattr("opengwasdb.readers.gwas_vcf.subprocess.Popen", _AlreadyFailed)
    resolution = _resolve_vcf(
        path, panel, scan_limit=ScanLimit(max_rows=1), chunk_rows=1
    )

    assert "bcftools record query failed (17)" in resolution.error
    assert str(path) in resolution.error
    assert resolution.ancestry is None


def test_gwas_vcf_capped_close_terminates_then_kills_and_reaps(tmp_path, panel, monkeypatch):
    path = _write_vcf(
        tmp_path / "cancel-at-cap.vcf", _mixture(panel, {"United Kingdom": 1.0})
    )
    events: list[str] = []

    class _TrackedOutput(io.StringIO):
        def close(self):
            events.append("stdout.close")
            super().close()

    class _IgnoresTerminate:
        killed = False

        def __init__(self, _command, *, stdout, stderr, text):
            del stdout, stderr, text
            self.stdout = _TrackedOutput(
                "1\t1000\t.\tC\tA\t1\t0.2\t0.1\t0.3\t.\t.\n"
                "1\t1001\t.\tC\tA\t1\t0.2\t0.1\t0.3\t.\t.\n"
            )

        def poll(self):
            events.append("poll")
            return None

        def terminate(self):
            events.append("terminate")

        def kill(self):
            self.killed = True
            events.append("kill")

        def wait(self, timeout=None):
            events.append(f"wait:{timeout}")
            if not self.killed:
                raise subprocess.TimeoutExpired("bcftools", timeout)
            return -9

    monkeypatch.setattr(
        "opengwasdb.readers.gwas_vcf._format_tags", lambda _path: {"EZ", "ES", "SE", "AF"}
    )
    monkeypatch.setattr("opengwasdb.readers.gwas_vcf.subprocess.Popen", _IgnoresTerminate)
    resolution = _resolve_vcf(
        path, panel, scan_limit=ScanLimit(max_rows=1), chunk_rows=1
    )

    assert resolution.error == ""
    assert resolution.diagnostics.rows_read == 1
    assert events == [
        "poll", "terminate", "stdout.close", "wait:5.0", "kill", "wait:5.0"
    ]


def test_non_positive_evidence_sample_is_refused_loudly(tmp_path, panel):
    """A bound that bounds nothing is a caller defect, not a per-Analysis outcome."""
    path = _assigned_european(tmp_path, panel)

    with pytest.raises(ValueError, match="positive row count"):
        _resolve(path, panel, evidence_sample=0)


def test_fixture_standard_deviation_is_recovered_to_ten_significant_figures(tmp_path, panel):
    """The fixture is meaningful before anything is asserted about it."""
    frequencies = _mixture(panel, {"United Kingdom": 1.0})
    implied = _se_for(frequencies) * np.sqrt(2.0 * frequencies * (1.0 - frequencies) * _STUDY_N)

    assert N_VARIANTS >= 100, "too few variants for a stable median"
    assert frequencies.min() > 0.0 and frequencies.max() < 1.0, "frequencies must be usable"
    assert frequencies.max() - frequencies.min() > 0.5, "frequencies must genuinely vary"
    assert math.isclose(float(np.median(implied)), _TRUE_SD, rel_tol=1e-9)


# --- frequencies that are the LD panel's (opengwasdb#609, ADR 0123) ---------


def _resolve_panel_frequencies(
    path: Path,
    panel: AncestryReference,
    declared_ancestry: str | None,
    af_references: Mapping[str, AfReference] | None = None,
    method: OriginalSdMethod = OriginalSdMethod.ESTIMATED_FROM_REFERENCE_MAF,
) -> AnalysisResolution:
    return resolve_analysis(
        AnalysisRequest(
            "GCST000001", path, _STUDY_N, method,
            p_value_test=PValueTest.WALD_1DF, eaf_source=EafSource.REFERENCE_PANEL,
            declared_ancestry=declared_ancestry,
        ),
        reader=GwasSsfReader(path),
        reference=panel,
        gates=_GATES,
        af_references=af_references,
    )


@pytest.mark.parametrize(
    ("declared", "assigned", "method"),
    [
        ("EUR", "EUR", AncestryAssignmentMethod.SOURCE_TRUSTED_NO_AF),
        (None, None, AncestryAssignmentMethod.UNASSIGNED),
    ],
)
def test_panel_frequencies_are_not_fitted_for_ancestry(
    tmp_path, panel, declared, assigned, method
):
    """A fit would return whatever ancestry the frequencies were taken from, so none is
    made: the publication's ancestry stands, or the Analysis is Unassigned."""
    path = _study_file(tmp_path, panel, {"Africa (West)": 1.0})
    fitted = _resolve(path, panel).ancestry
    assert fitted is not None and fitted.assigned_ancestry == "AFR", "fixture: a fit says AFR"

    resolution = _resolve_panel_frequencies(path, panel, declared)

    assert not resolution.error
    assert resolution.ancestry is not None
    assert resolution.ancestry.assigned_ancestry == assigned
    assert resolution.ancestry.gate_reason == "panel_frequencies"
    assert resolution.ancestry.af_overlap == 0
    assert resolution.ancestry.superpop_composition == {}
    # The scan still reads as far as it would have, so its cost is unchanged.
    assert resolution.diagnostics.ancestry_sites == fitted.af_overlap
    assert assignment_method(resolution.ancestry) is method


def test_a_declared_ancestry_outside_the_reference_is_refused(tmp_path, panel):
    path = _study_file(tmp_path, panel, {"United Kingdom": 1.0})

    resolution = _resolve_panel_frequencies(path, panel, "European")

    assert "'European'" in resolution.error and "AFR, EAS, EUR" in resolution.error


@pytest.mark.parametrize("declared_reference", [False, True])
def test_panel_frequencies_estimate_the_sd_from_the_files_own_frequencies(
    tmp_path, panel, declared_reference
):
    """The SD is `estimated_from_reference_maf`, from the frequencies the file holds
    (they are the panel's): never from a declared reference, which needs an ancestry
    no fit established. `_se_for` makes the file's frequencies give exactly 2.0."""
    path = _assigned_european(tmp_path, panel)
    elsewhere = {_alid(index): 0.5 for index in range(N_VARIANTS)}
    references = {"EUR": AfReference("panel-eur", elsewhere)} if declared_reference else None

    resolution = _resolve_panel_frequencies(path, panel, "EUR", references)

    sd = resolution.phenotype_sd
    assert sd is not None and sd.status is SdStatus.ESTIMATED
    assert sd.estimate is not None
    assert sd.estimate.method is OriginalSdMethod.ESTIMATED_FROM_REFERENCE_MAF
    assert math.isclose(sd.estimate.sd, _TRUE_SD, rel_tol=1e-9)
    assert sd.n_estimate_inputs == N_VARIANTS
    assert sd.reference_id == ""


def test_panel_frequencies_leave_the_beta_tier_as_it_is(tmp_path, panel):
    """Only the reference-MAF tier reads frequencies, so only it takes the file's: a
    beta-distribution estimate is the same whoever's frequencies the file holds."""
    path = _assigned_european(tmp_path, panel)
    beta = OriginalSdMethod.ESTIMATED_FROM_BETA_DISTRIBUTION
    study = resolve_analysis(
        AnalysisRequest("GCST000001", path, _STUDY_N, beta, p_value_test=PValueTest.WALD_1DF),
        reader=GwasSsfReader(path), reference=panel, gates=_GATES,
    ).phenotype_sd
    assert study is not None and study.status is SdStatus.ESTIMATED, (
        "fixture: the study's betas give an estimate")

    marked = _resolve_panel_frequencies(path, panel, "EUR", method=beta).phenotype_sd

    assert marked == study


# --- bounded scans (issue #209) -------------------------------------------


def test_the_row_limit_wins_when_one_row_reaches_both_bounds(tmp_path, panel):
    path = _assigned_european(tmp_path, panel)

    resolution = _resolve(
        path, panel, scan_limit=ScanLimit(max_rows=5, max_ancestry_sites=5)
    )

    assert resolution.diagnostics.stop_reason is ScanStop.ROW_LIMIT
    assert resolution.diagnostics.ancestry_stop_reason is ScanStop.ROW_LIMIT
    assert resolution.diagnostics.rows_read == 5
    assert resolution.diagnostics.ancestry_rows_read == 5


@pytest.mark.parametrize("limit", [ScanLimit(max_rows=0)])
def test_a_non_positive_bound_is_refused_rather_than_defaulted(tmp_path, panel, limit):
    path = _assigned_european(tmp_path, panel)

    with pytest.raises(ValueError, match="positive"):
        _resolve(path, panel, scan_limit=limit)


