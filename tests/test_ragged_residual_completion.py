"""Ragged Reference Completion of a residual-`se` source, end to end (issue #140).

Issue #140 asks that a complete Ragged Store Release "select, write, complete,
query, derive, and validate residual-coded SE" on the same terms as Dense:
observed cells must round-trip under the completed plan and imputed cells --
whose frequencies are the LD panel's -- must decode to a finite EAF and a
finite, positive physical SE. The Dense and Hybrid layouts each have an
end-to-end test that completes a residual source against a panel; Ragged had
none, even though `complete.py` re-encodes the CSR from scratch -- a path no
fixture exercised (issue #140 AC5/AC9).

The fixture below is meaningful on three axes:

* The source genuinely selects `int8_residual`: each Analysis's SE tracks its
  frequency-predicted value closely, so the measured decision is the residual
  coding -- except for one cell per Analysis that deviates by a full log-unit
  and can only be held as an exact exception.
* The completed release gains imputed cells: one Analysis observes every
  block variant while the other leaves four in-block positions unobserved, and
  the LD panel adds four positions the store never held -- three carry a panel
  frequency and impute, one carries none and must stay explicitly missing
  rather than receiving a fabricated SE (ADR 0037 §4, #159).

The scenario is built once per session (`conftest.residual_ragged_scenario`) and
shared by the modules that read a residual-coded Ragged release.

`format_version` is the source's; completion writes into the source's arrays
and therefore its encoding (ADR 0038 §4). Like Dense completion, Ragged
completion codes every cell against the source's own `se_coefficients` rather
than refitting them over the completed rows, so an observed cell reads back
exactly the value the source decodes (issue #301, whose own tests are in
`test_ragged_completion_keeps_observed_se.py`).
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np
import pytest
from logged_warnings import logged_warnings
from stored_rows import stored_rows

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.ragged.complete import complete_ragged_store
from opengwasdb.query import query_store
from opengwasdb.variants.axis import VariantAxis
from tests.ssf_builds import build_ragged_from_ssf

# One thousand base pairs apart, so the whole block of interest sits inside a
# single cis window around the trait position used in the manifest.
N_SOURCE = 600
_BP_FIRST = 1_000_000
_BP_STEP = 1_000
_TRAIT_BP = 1_020_000
_FREQS = np.linspace(0.05, 0.95, N_SOURCE, dtype=np.float32)

# Block positions analysis `b` leaves unobserved (analysis `a` still observes
# them, so they exist on the source's axis and only `b` needs them imputed).
_B_MISSING = frozenset({36, 37, 38, 39})
# Panel-only positions the source never holds: three that impute and one whose
# panel frequency is absent, which must remain an explicit missing row.
_NEW_BPS = (1_000_500, 1_001_500, 1_002_500)
_EAF_LESS_BP = 1_003_500
# The exact-exception cells: one per Analysis, a full log-unit off the model.
_EXACT_EXCEPTION = {"a": 10, "b": 12}


def _expected_se(frequencies: np.ndarray, offset: float) -> np.ndarray:
    """SE that tracks the MAF model plus a small periodic wobble.

    The wobble keeps the fixture honest -- perfectly on-model values would all
    land on one residual code -- while staying far inside the ±0.5 range the
    build selects, so nearly every cell codes as an ordinary residual.
    """
    return np.exp(
        (-3.0 + offset)
        - 0.5 * np.log(2 * frequencies * (1 - frequencies))
        + 0.12 * np.sin(np.arange(len(frequencies)) * (0.07 + offset))
    ).astype(np.float32)


def _source_bp(k: int) -> int:
    return _BP_FIRST + k * _BP_STEP


def _source_z(k: int) -> float:
    """The z-score a source row carries.

    Every tenth variant is a decisive hit (|z| = 8, p ~ 1e-15) so the store's
    top-hit tiers are populated, while the LD block's own variants vary enough
    for the completion kernel's elastic-net fit to clear its correlation gate:
    a block whose z values were nearly constant would let imputation depend on
    the arbitrary sign of one LD matrix draw.
    """
    if k % 10 == 0:
        return 8.0
    if k < 60:
        return (0.0, 1.4, -0.9, 2.3, -1.7, 3.0, -2.1, 1.1, -1.2, 2.8)[k % 10]
    return 1.0


def _write_filtered_ssf(path: Path, rows: list[tuple[int, float, float, float]]) -> None:
    """One filtered GWAS-SSF file: (bp, beta, se, eaf) rows for chr 1 A/G."""
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(
            "chromosome\tbase_pair_location\teffect_allele\tother_allele"
            "\tbeta\tstandard_error\teffect_allele_frequency\n"
        )
        for bp, beta, se, eaf in rows:
            fh.write(f"1\t{bp}\tA\tG\t{beta:.7g}\t{se:.7g}\t{eaf:.7g}\n")


def _write_source_manifest(path: Path) -> None:
    path.write_text(
        "analysis_index\tanalysis_id\ttrait_id\ttrait_chr\ttrait_bp\tn\tfiltered_file\t"
        "source_genome_build\n"
        f"0\ta\tT1\t1\t{_TRAIT_BP}\t50000\ta.tsv.gz\tGRCh38\n"
        f"1\tb\tT2\t1\t{_TRAIT_BP}\t50000\tb.tsv.gz\tGRCh38\n",
        encoding="utf-8",
    )


def build_residual_ssf_source(root: Path) -> tuple[Path, dict[str, np.ndarray]]:
    """A residual-codable Ragged observed store from EAF-carrying GWAS-SSF.

    Returns the store path and, per Analysis, the physical SE array the source
    rows carry (already perturbed for the two exact-exception cells), so a
    caller can assert against what it put in.
    """
    per_analysis_se = {"a": _expected_se(_FREQS, 0.0), "b": _expected_se(_FREQS, 0.2)}
    for analysis_id, k in _EXACT_EXCEPTION.items():
        per_analysis_se[analysis_id][k] *= float(np.exp(1.0))

    filtered_dir = root / "filtered"
    filtered_dir.mkdir(parents=True)
    rows_a: list[tuple[int, float, float, float]] = []
    rows_b: list[tuple[int, float, float, float]] = []
    for k in range(N_SOURCE):
        z = _source_z(k)
        rows_a.append(
            (_source_bp(k), z * per_analysis_se["a"][k], per_analysis_se["a"][k], _FREQS[k])
        )
        if k not in _B_MISSING:
            rows_b.append(
                (_source_bp(k), z * per_analysis_se["b"][k], per_analysis_se["b"][k], _FREQS[k])
            )
    _write_filtered_ssf(filtered_dir / "a.tsv.gz", rows_a)
    _write_filtered_ssf(filtered_dir / "b.tsv.gz", rows_b)
    _write_source_manifest(root / "manifest.tsv")

    store = root / "obs.opengwasdb"
    build_ragged_from_ssf(
        root / "manifest.tsv", filtered_dir, store, store_id="residual-rag", release_id="obs",
        allow_unverified_eaf=True, association_coverage="cis",
    )
    return store, per_analysis_se


def write_eaf_carrying_panel(panel_root: Path) -> Path:
    """An LD panel whose single chr-1 block adds four positions to the source.

    The block's variant table lists the first 40 source variants (the cis
    window the manifest's trait position sits inside), the three panel-only
    positions that impute, and one panel-only position with no frequency --
    which is a panel this pipeline is required to complete against (issue
    #113) but cannot derive an imputed SE from. The eigendecomposition is
    precomputed and stored, which is the artifact completion actually reads
    (ADR 0031, spec §13.1).
    """
    rows: list[tuple[str, float, int]] = [
        (f"1:{_source_bp(k)}:A:G", float(_FREQS[k]), _source_bp(k)) for k in range(40)
    ]
    rows += [(f"1:{bp}:A:G", float(_FREQS[k]), bp) for k, bp in enumerate(_NEW_BPS)]
    rows.append((f"1:{_EAF_LESS_BP}:A:G", float("nan"), _EAF_LESS_BP))

    block_dir = panel_root / "EUR" / "1"
    block_dir.mkdir(parents=True)
    tsv_lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    for alid, eaf, bp in rows:
        chrom, _, ea, oa = alid.split(":")
        eaf_text = "" if np.isnan(eaf) else f"{eaf:.7g}"
        tsv_lines.append(f"{chrom}\t{alid}\t{oa}\t{ea}\t{eaf_text}\t{bp}")
    (block_dir / "residual-block.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    n = len(rows)
    rng = np.random.default_rng(140)
    noise = rng.normal(size=(n, n))
    ld = noise @ noise.T + np.eye(n) * n * 0.1
    eigenvalues, eigenvectors = np.linalg.eigh((ld + ld.T) / 2)
    order = np.argsort(eigenvalues)[::-1]
    np.savez(
        block_dir / "residual-block.ldeig.npz",
        values=eigenvalues[order],
        vectors=eigenvectors[:, order],
    )
    return panel_root


def _panel_eaf_by_alid(panel: Path) -> dict[str, float]:
    with open(panel / "EUR" / "1" / "residual-block.tsv", encoding="utf-8") as fh:
        return {
            row["SNP"]: float(row["EAF"])
            for row in csv.DictReader(fh, delimiter="\t")
            if row["EAF"]
        }


class RaggedResidualScenario:
    """The observed source, its residual-codable fixture values and the
    completed release built from it -- shared by every test in this module.

    `warnings` is what that one completion logged, kept because the session
    fixture is also the completion an under-budget Analysis is asserted silent
    on (`test_ragged_completion_keeps_observed_se.py`).
    """

    def __init__(self, tmp_path_factory: pytest.TempPathFactory) -> None:
        root = tmp_path_factory.mktemp("ragged_residual_140")
        self.source, self.expected_se = build_residual_ssf_source(root)
        self.panel = write_eaf_carrying_panel(root / "ld_panel")
        self.panel_eaf = _panel_eaf_by_alid(self.panel)
        self.completed = root / "comp.opengwasdb"
        with logged_warnings() as warnings:
            self.result = complete_ragged_store(
                self.source, self.completed, PanelSource(self.panel, ancestry="EUR"),
                CompletionOptions(min_cor=0.0, release_id="comp"), cis_window_bp=1_000_000,
            )
        self.warnings = warnings

    def expected_observed(self) -> dict[str, dict[str, tuple[float, float]]]:
        """The source's decoded observed cells per Analysis, keyed by ALID.

        What the completed release has to reproduce: the physical `se` and
        `eaf` the source store itself reads back (fixture source values after
        the source's own quantisation).
        """
        axis = VariantAxis(self.source)
        alid_by_index = {v.variant_index: v.alid for v in axis.all()}
        axis.close()
        out: dict[str, dict[str, tuple[float, float]]] = {}
        for ai, analysis_id in enumerate(("a", "b")):
            row = stored_rows(self.source, ai)
            out[analysis_id] = {
                alid_by_index[int(vi)]: (float(se), float(eaf))
                for vi, se, eaf in zip(row.variant_index, row.se, row.eaf, strict=True)
            }
        return out


@pytest.fixture(scope="module")
def scenario(residual_ragged_scenario: RaggedResidualScenario) -> RaggedResidualScenario:
    """`shared_releases.residual_ragged`, built once per session and read here."""
    return residual_ragged_scenario


def test_imputed_cells_decode_panel_eaf_and_finite_positive_se(scenario) -> None:
    """Imputed cells read the panel's frequency, and cells the panel cannot
    serve stay explicitly missing instead of being substituted with one."""
    with query_store(scenario.completed) as query:
        results = {analysis_id: query.analysis(analysis_id) for analysis_id in ("a", "b")}

    axis = VariantAxis(scenario.completed)
    alid_by_index = {v.variant_index: v.alid for v in axis.all()}
    axis.close()

    any_imputed = False
    for analysis_id, result in results.items():
        imputed = result["association_status"] == "imputed"
        missing = result["association_status"] == "missing"
        assert imputed.sum() > 0, f"analysis {analysis_id} must gain imputed cells"
        any_imputed = True
        assert missing.sum() == 1
        for vi, se, eaf, z, status in zip(
            result["variant_index"],
            result["se"],
            result["eaf"],
            result["z"],
            result["association_status"],
            strict=True,
        ):
            alid = alid_by_index[int(vi)]
            if status == "imputed":
                assert np.isfinite(z), alid
                assert np.isfinite(se) and se > 0, f"{alid}: imputed se not finite positive"
                assert np.isfinite(eaf), f"{alid}: imputed cell has no decodable EAF (#159)"
                np.testing.assert_allclose(
                    float(eaf), scenario.panel_eaf[alid], rtol=1e-6, err_msg=alid
                )
            elif status == "missing":
                assert alid == f"1:{_EAF_LESS_BP}:A:G", (
                    f"{alid}: only the EAF-less panel position may stay missing"
                )
                assert np.isnan(z) and np.isnan(se) and np.isnan(eaf), (
                    f"{alid}: a missing cell must read NaN, never a substituted value"
                )
    assert any_imputed


