"""An Analysis whose every row was dropped is refused, not stored empty (#613).

`ieu-a-831`, 5,223,057 rows with no allele frequency under a MAF threshold, entered a
completed Hybrid as an empty column: the build, the splice's proof and `validate` passed,
and a query read it as a study with no associations.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
from test_z_plausibility import _NULL, _ON_PANEL, _SPLIT_CLEAN, _hybrid_store, _store

from opengwasdb.admission import AdmissionCounts, EmptyAnalysisError, Reason, require_associations
from opengwasdb.layouts.dense import build_vcf
from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.validation.rules import empty_analyses
from opengwasdb.validation.validate import validate_store

_EMPTY = np.full(len(_NULL), np.nan)


def _with_frequencies(tmp_path: Path, frequencies: list[str]) -> tuple[Path, Path]:
    """A one-Analysis manifest under a 0.005 MAF threshold, and a panel of all its rows."""
    source = tmp_path / "ieu-a-831.tsv"
    source.write_text(
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error"
        "\teffect_allele_frequency\n"
        + "".join(f"1\t{1000 + i}\tA\tC\t0.1\t0.1\t{f}\n" for i, f in enumerate(frequencies)),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tsource_assembly\tsource_reader_capability\tmaf_threshold\n"
        f"ieu-a-831\t{source}\tRA\t1000\tsd\tdeclared_standardised\thg38"
        "\topengwasdb.gwas-ssf\t0.005\n",
        encoding="utf-8",
    )
    panel = tmp_path / "panel.txt"
    panel.write_text("".join(f"1:{1000 + i}:A:C\n" for i in range(len(frequencies))), "utf-8")
    return manifest, panel


def _build(tmp_path: Path, frequencies: list[str]) -> Path:
    manifest, panel = _with_frequencies(tmp_path, frequencies)
    store = tmp_path / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store, reference_panel=panel, store_id="s", release_id="r"
    )
    return store


def test_a_study_with_no_frequency_under_a_maf_threshold_is_refused(tmp_path: Path) -> None:
    with pytest.raises(
        EmptyAnalysisError, match=r"'ieu-a-831' \(8 rows examined, dropped as maf_missing 8\)"
    ):
        _build(tmp_path, [""] * 8)
    assert not (tmp_path / "store.opengwasdb").exists()


@pytest.mark.parametrize(("missing", "warned"), [(1, False), (3, True)])
def test_a_study_missing_over_a_tenth_of_its_frequencies_is_built_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, missing: int, warned: bool
) -> None:
    with caplog.at_level(logging.WARNING, logger="opengwasdb.admission.empty"):
        assert _build(tmp_path, [""] * missing + ["0.3"] * (10 - missing)).exists()
    told = [r.getMessage() for r in caplog.records if r.name == "opengwasdb.admission.empty"]
    assert told == (
        ["Analysis 'ieu-a-831' lost 3 of 10 rows (30.0%) for having no allele frequency, "
         "which its MAF threshold needs"] if warned else []
    )


def test_every_empty_analysis_is_named_in_one_refusal() -> None:
    counts = {
        "sound": AdmissionCounts(examined=5, admitted=4, dropped={Reason.MAF_MISSING: 1}),
        "gone": AdmissionCounts(
            examined=5, dropped={Reason.MAF_MISSING: 2, Reason.MAF_BELOW_THRESHOLD: 3}
        ),
        "no rows": AdmissionCounts(),
    }
    with pytest.raises(EmptyAnalysisError, match=r"^2 Analysis/Analyses") as refused:
        require_associations(counts)
    assert "'gone' (5 rows examined, dropped as maf_below_threshold 3, maf_missing 2)" in str(
        refused.value
    )
    assert "'no rows' (its source gave no row)" in str(refused.value)
    assert "sound" not in str(refused.value)


def _found(store: Path) -> list[str]:
    result = validate_store(store)
    assert result.failed() <= {empty_analyses.RULE}, result.errors
    return [finding.message for finding in result.of(empty_analyses.RULE)]


def test_validate_fails_a_dense_store_an_earlier_build_left_an_empty_analysis_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(EmptyAnalysisError):
        _store(tmp_path, clean=_NULL, gone=_EMPTY)
    monkeypatch.setattr(build_vcf, "require_associations", lambda counts: counts)
    [message] = _found(_store(tmp_path, clean=_NULL, gone=_EMPTY))
    assert "hold no observed association: 'gone'." in message


def test_validate_counts_a_hybrid_analysis_over_both_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One Analysis is in the Dense Component alone and one in the Overflow alone: each
    holds associations. Only the one in neither is empty."""
    dense_only, overflow_only = _SPLIT_CLEAN.copy(), _SPLIT_CLEAN.copy()
    dense_only[_ON_PANEL:] = np.nan
    overflow_only[:_ON_PANEL] = np.nan
    monkeypatch.setattr(hybrid_build, "require_associations", lambda counts: counts)
    store = _hybrid_store(
        tmp_path, dense=dense_only, overflow=overflow_only,
        gone=np.full(len(_SPLIT_CLEAN), np.nan),
    )
    [message] = _found(store)
    assert "1 Analysis/Analyses" in message and "association: 'gone'." in message
