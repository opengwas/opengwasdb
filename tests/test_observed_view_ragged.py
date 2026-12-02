"""The Observed-View Check for a Ragged Store (issue #296, stores ADR 0037).

Every test goes through the CLI. The fixture is an Observed-Only Ragged Store of four
Analyses and the `complete-ragged` output made from it, with the one-block LD panel of
`test_ragged_completion`. Its expected counts are worked by hand from the source rows and
the panel below -- never counted with the code under test.

The panel has six SNPs in one chr1 block (900,000-1,150,000, 1:1050500:C:T among them).
The Analyses (`afr_other` reports no EAF; see `NO_EAF`):

=============== ========== ============================= =====================================
Analysis        ancestry   source associations          completed against the one block
=============== ========== ============================= =====================================
`eur_rich`      EUR, cis   5 on the block + 1:400000     the panel-only SNP is imputed (1)
`eur_sparse`    EUR, cis   2 on the block                too few to fit: 4 NaN rows
`eur_traitless` EUR, none  5 on the block                its significant region spans it; 1 imputed
`afr_other`     AFR        5 on the block                not admitted: carried through
=============== ========== ============================= =====================================

`eur_traitless` has no Trait position, so the source is built with the region table
(`TABLE`) that gives it its one significant region, as `regions.tsv`, which completion and
the check both read (issue #430); the others are completed in their Trait position's cis
window.
"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import test_check_observed_view as tcov
import test_dense_completion as tdc
import test_ragged_completion as trc
import zarr
from cli_output import normalize_cli_output
from region_tables import edit_manifest, write_region_table
from stored_rows import stored_rows
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.ragged.complete import complete_ragged_store
from opengwasdb.store_reader.csr import RAGGED_ZARR_PATH, RaggedCSRReader
from opengwasdb.variants.axis import VariantAxis
from tests.ssf_builds import build_ragged_from_ssf

COLUMNS = [
    "chromosome", "base_pair_location", "effect_allele", "other_allele",
    "beta", "standard_error", "effect_allele_frequency",
]
BLOCK = [
    (900_000, "A", "G"), (950_000, "A", "C"), (1_000_000, "A", "G"),
    (1_100_000, "C", "T"), (1_150_000, "A", "G"),
]
OFF_BLOCK = (400_000, "A", "G")
SOURCES = {
    "eur_rich": [*BLOCK, OFF_BLOCK],
    "eur_sparse": BLOCK[:2],
    "eur_traitless": BLOCK,
    "afr_other": BLOCK,
}
ANALYSES = [
    {"analysis_id": "eur_rich", "trait_chr": "1", "trait_bp": 1_050_000, "ancestry": "EUR"},
    {"analysis_id": "eur_sparse", "trait_chr": "1", "trait_bp": 1_050_000, "ancestry": "EUR"},
    {"analysis_id": "eur_traitless", "ancestry": "EUR"},
    {"analysis_id": "afr_other", "trait_chr": "1", "trait_bp": 1_050_000, "ancestry": "AFR"},
]
#: The region table completion and the check are given: `eur_traitless`'s significant region
#: spans the block's six panel SNPs, 900,000-1,150,000.
TABLE = [("eur_traitless", "significant_trans", "1", 900_000, 1_150_000)]
# Hand counts: source associations 6 + 2 + 5 + 5; the one panel-only SNP imputed for the two
# Analyses that observe five block SNPs; the four block positions `eur_sparse` cannot fit are
# NaN rows; one retained region (the block) for each of the three admitted Analyses.
EXPECTED = {"observed_in_source": 18, "imputed": 2, "nan_rows": 4, "regions": 3}
N_ANALYSES = 4
# `afr_other` reports no frequency. One Analysis without EAF keeps SE as float16 for the whole
# Store (ADR 0037 section 3), which completion then carries exactly. Residual-coded SE is carried
# exactly too (issue #301); `test_ragged_completion_keeps_observed_se.py` checks that pair.
NO_EAF = "afr_other"


def _write_filtered(path: Path, rows: list[tuple[int, str, str]], *, with_eaf: bool) -> None:
    columns = COLUMNS if with_eaf else COLUMNS[:-1]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\t".join(columns) + "\n")
        for i, (bp, effect, other) in enumerate(rows):
            z = 0.5 + 0.37 * i * (-1) ** i
            eaf = round(0.1 + 0.07 * i + (bp % 7) * 0.01, 4)
            cells = [1, bp, effect, other, round(z * 0.15, 6), 0.15, eaf][: len(columns)]
            fh.write("\t".join(str(cell) for cell in cells) + "\n")


def _build_source(
    root: Path,
    sources: dict[str, list[tuple[int, str, str]]],
    analyses: list[dict] = ANALYSES,
    regions: list[tuple[str, str, str, int, int]] = TABLE,
) -> Path:
    filtered = root / "filtered"
    filtered.mkdir(parents=True)
    for name, rows in sources.items():
        _write_filtered(filtered / f"{name}.tsv.gz", rows, with_eaf=name != NO_EAF)
    manifest = root / "manifest.tsv"
    trc._write_ssf_manifest(manifest, [
        {
            "analysis_index": i, "analysis_id": a["analysis_id"], "trait_id": f"T{i}",
            "trait_chr": a.get("trait_chr", ""), "trait_bp": a.get("trait_bp", ""),
            "n": 5000, "mhc": "FALSE", "filtered_file": f"{a['analysis_id']}.tsv.gz",
            "assigned_ancestry": a["ancestry"], "source_genome_build": "GRCh38",
        }
        for i, a in enumerate(analyses)
    ])
    observed = root / "obs.opengwasdb"
    # A Ragged build states its Association Coverage (issue #298). `cis_and_signals`
    # is what the builder wrote before the coverage was a build input, so the
    # fixture keeps the manifest it had when the check was written.
    build_ragged_from_ssf(
        manifest, filtered, observed, store_id="test", release_id="obs-v1",
        association_coverage="cis_and_signals",
        regions=write_region_table(root / "sparse_regions.tsv", regions),
    )
    return observed


@pytest.fixture(scope="module")
def _pair_seed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    root = tmp_path_factory.mktemp("observed-view-ragged")
    observed = _build_source(root, SOURCES)
    panel = trc._make_rich_ld_panel(root)
    completed = root / "comp.opengwasdb"
    complete_ragged_store(
        observed, completed, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"), cis_window_bp=500_000,
    )
    return observed, completed, panel


@pytest.fixture
def pair(tmp_path: Path, _pair_seed: tuple[Path, Path, Path]) -> tuple[Path, Path, Path]:
    observed, completed, panel = _pair_seed
    return (
        shutil.copytree(observed, tmp_path / "obs.opengwasdb"),
        shutil.copytree(completed, tmp_path / "comp.opengwasdb"),
        shutil.copytree(panel, tmp_path / "panel"),
    )


def _run(source, target, out, *extra, seed=7, panel=None, ancestry="EUR"):
    options = ["--ld-panel", str(panel)] if panel is not None else []
    if panel is not None and ancestry:
        options += ["--ancestry", ancestry]
    return CliRunner().invoke(
        app,
        ["check-observed-view", str(source), str(target), "--seed", str(seed),
         "--output", str(out), *options, *extra],
    )


def _verdict(result, out: Path) -> dict:
    assert out.exists(), result.output
    return json.loads(out.read_text())


def _check(pair, tmp_path, *extra, **kwargs):
    observed, completed, panel = pair
    out = tmp_path / "verdict.json"
    result = _run(observed, completed, out, *extra, panel=panel, **kwargs)
    return result, _verdict(result, out)


# --- the fixture is meaningful before anything is asserted about it ---------


def _flat(store: Path, analysis_index: int, alid: str) -> int:
    """The flat position of one Analysis's association at `alid`."""
    axis = VariantAxis(store)
    try:
        index = {v.alid: v.variant_index for v in axis.all()}[alid]
    finally:
        axis.close()
    reader = RaggedCSRReader(store)
    start, end = reader.span(analysis_index, expect_space=reader.spaces.analysis)
    row = reader.variant_index(start, end).tolist().index(index)
    return start + row


# --- seam 1: the pair passes, with hand-counted totals ----------------------


def test_a_ragged_pair_passes_with_hand_counted_totals(tmp_path, pair):
    result, verdict = _check(pair, tmp_path)

    assert result.exit_code == 0, result.output
    assert verdict["passed"] is True and verdict["failures"] == []
    assert verdict["seed"] == 7
    totals = verdict["totals"]
    assert {key: totals[key] for key in EXPECTED} == EXPECTED
    assert verdict["sample"]["analyses_checked"] == N_ANALYSES
    assert verdict["sample"]["non_admitted"] == 1
    listing = {a["analysis_id"]: a for a in verdict["sample"]["analyses"]}
    assert "non_admitted" in listing["afr_other"]["strata"]
    assert listing["afr_other"]["admitted"] is False
    assert listing["eur_rich"]["admitted"] is True
    assert verdict["analyses"]["identical"] is True
    assert verdict["axis"]["parent_rows_unmapped"] == 0
    assert all(totals[name] == 0 for name in verdict["failing_counters"]), totals


# --- seam 2: negative controls ---------------------------------------------


def _target_group(store: Path):
    return zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r+")


def _failing(pair, tmp_path, counter: str, expected: int = 1):
    result, verdict = _check(pair, tmp_path)
    assert result.exit_code == 1, result.output
    assert verdict["passed"] is False
    assert verdict["totals"][counter] == expected, verdict["totals"]
    assert counter in verdict["failures"]
    return verdict


def test_a_changed_observed_z_fails(tmp_path, pair):
    _, completed, _ = pair
    position = _flat(completed, 0, "1:900000:A:G")
    before = stored_rows(completed, 0).z.copy()
    _target_group(completed)["z"][position] += 1
    assert not np.array_equal(stored_rows(completed, 0).z, before)

    _failing(pair, tmp_path, "z_mismatch")


def test_a_source_whose_coverage_is_not_cis_is_refused_without_regions_tsv(tmp_path, pair):
    """As completion refuses it (issue #430): the source is `cis_and_signals`, whose regions
    only the `regions.tsv` its build recorded holds."""
    observed, completed, panel = pair
    (observed / "regions.tsv").unlink()
    edit_manifest(observed, lambda m: {k: v for k, v in m.items() if k != "regions"})
    out = tmp_path / "verdict.json"

    _assert_refused(
        _run(observed, completed, out, panel=panel), out,
        "Association Coverage is cis_and_signals and it holds no regions.tsv",
    )


# --- an infinite value is a value (issue #337) -----------------------------


# --- a non-canonical missing marker (spec §15, issue #373) -----------------


# --- a part that was not compared is unchecked, not zero (issue #375) ------


def test_differing_analyses_report_the_uncompared_counters_as_unchecked(tmp_path, pair):
    """Analyses the two Stores do not list alike are not compared, cell by cell (issue #375).

    The planted Z is in the part the sample would have compared, so a counter reading
    0 would claim a clean census of a cell nobody looked at. The verdict still fails on
    the Analyses, which is the structural count.
    """
    _, completed, _ = pair
    position = _flat(completed, 0, "1:900000:A:G")
    before = stored_rows(completed, 0).z.copy()
    _target_group(completed)["z"][position] += 1
    assert not np.array_equal(stored_rows(completed, 0).z, before)
    path = completed / "analyses.tsv"
    header, *lines = path.read_text().splitlines()
    assert len(lines) == N_ANALYSES
    renamed = lines[0].replace("eur_rich", "eur_rich_renamed")
    assert renamed != lines[0], "fixture must hold the Analysis this test renames"
    path.write_text("\n".join([header, renamed, *lines[1:]]) + "\n", encoding="utf-8")

    result, verdict = _check(pair, tmp_path)

    assert result.exit_code == 1, result.output
    assert verdict["passed"] is False
    assert verdict["analyses"]["identical"] is False
    assert verdict["failures"] == ["analyses_mismatch"]
    assert verdict["sample"]["analyses_checked"] == 0
    assert verdict["sample"]["by_stratum"] == {
        "random": None, "non_admitted": None, "largest": None, "empty": None,
        "trait_less": None,
    }
    assert verdict["totals"]["z_mismatch"] is None
    assert all(value is None for value in verdict["totals"].values()), verdict["totals"]
    assert verdict["max_abs_diff"] == {"z": None, "se": None, "eaf": None}


# --- seam 3: refusals ------------------------------------------------------


def _assert_refused(result, out: Path, reason: str) -> None:
    assert result.exit_code == 2, result.output
    assert reason in normalize_cli_output(result.output)
    assert not out.exists(), "nothing was checked, so no verdict is written"


def test_a_ragged_pair_without_the_ld_panel_is_refused(tmp_path, pair):
    observed, completed, _ = pair
    out = tmp_path / "verdict.json"

    _assert_refused(_run(observed, completed, out), out, "--ld-panel")


def test_an_ld_panel_without_the_ancestry_is_refused(tmp_path, pair):
    observed, completed, panel = pair
    out = tmp_path / "verdict.json"

    result = _run(observed, completed, out, panel=panel, ancestry="AFR")

    _assert_refused(result, out, "completed against ancestry EUR")


def test_an_ld_panel_without_the_ancestry_directory_is_refused(tmp_path, pair):
    observed, completed, panel = pair
    shutil.rmtree(panel / "EUR")
    out = tmp_path / "verdict.json"

    _assert_refused(_run(observed, completed, out, panel=panel), out, "LD panel")


@pytest.fixture(scope="module")
def _dense_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A Dense pair, built once: a refusal reads neither Store's cells."""
    dense = tmp_path_factory.mktemp("dense")
    return tcov._build_pair(dense, tcov.ROWS, tdc._make_ld_panel(dense))


@pytest.mark.parametrize("option", ["--ancestry"])
def test_a_ragged_only_option_is_refused_for_a_dense_pair(tmp_path, pair, option, _dense_pair):
    _, _, panel = pair
    source, target = _dense_pair
    out = tmp_path / "verdict.json"
    value = str(panel) if option == "--ld-panel" else "EUR"

    result = CliRunner().invoke(
        app,
        ["check-observed-view", str(source), str(target), "--seed", "7", "--output", str(out),
         option, value],
    )

    _assert_refused(result, out, "only for a Ragged pair")


def test_a_target_without_its_ragged_group_is_refused(tmp_path, pair):
    observed, completed, panel = pair
    shutil.rmtree(completed / RAGGED_ZARR_PATH)
    out = tmp_path / "verdict.json"

    _assert_refused(_run(observed, completed, out, panel=panel), out, "cannot be opened")


@pytest.mark.parametrize(("role", "array"), [("source", "eaf")])
def test_a_store_missing_an_eaf_array_is_refused(tmp_path, pair, role, array):
    observed, completed, panel = pair
    shutil.rmtree((observed if role == "source" else completed) / RAGGED_ZARR_PATH / array)
    out = tmp_path / "verdict.json"

    _assert_refused(_run(observed, completed, out, panel=panel), out, "cannot be opened")


def test_an_analysis_emptied_in_the_target_reports_its_associations_as_missing(tmp_path, pair):
    """`afr_other` is the last Analysis, so dropping its five rows is a truncation."""
    _, completed, _ = pair
    root = _target_group(completed)
    offsets = root["offsets"][:]
    assert offsets[-1] - offsets[-2] == 5
    for name in ("variant_index", "z", "se", "eaf", "imputed"):
        root[name].resize((int(offsets[-2]),))
    root["offsets"][-1] = offsets[-2]
    root.attrs["n_associations"] = int(offsets[-2])

    verdict = _failing(pair, tmp_path, "observed_missing_in_target", expected=5)

    assert verdict["totals"]["observed_in_source"] == 18


# --- seam 4: reproducibility ------------------------------------------------


