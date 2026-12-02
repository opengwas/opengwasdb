"""Integration tests for ragged reference completion (issues 039-042)."""

from __future__ import annotations

import gzip
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import panel_identity_checks as checks
import pytest
import zarr
from ld_blocks import write_gzipped_matrix
from region_tables import NO_SIGNIFICANT_REGIONS, every_analysis, with_regions
from stored_rows import stored_rows

from opengwasdb.completion.ld_panel import LdPanelNotFoundError, PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.layouts.ragged.complete import complete_ragged_store
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import UnknownAnalysisError
from opengwasdb.store_reader.csr import RAGGED_ZARR_PATH, RaggedCSRReader
from opengwasdb.store_reader.top_hits import threshold_key
from opengwasdb.validation.validate import validate_store

# ── Synthetic BESD fixture (reused from test_ragged_build_besd.py) ─────────

def _write_esi(path: Path, snps: list[dict]) -> None:
    with open(path, "w") as fh:
        for s in snps:
            freq = s.get("freq", "NA")
            fh.write(f"{s['chr']}\t{s['snp_id']}\t0\t{s['bp']}\t{s['a1']}\t{s['a2']}\t{freq}\n")


def _write_epi(path: Path, probes: list[dict]) -> None:
    with open(path, "w") as fh:
        for p in probes:
            fh.write(f"{p['chr']}\t{p['probe_id']}\t0\t{p['bp']}\t{p.get('gene', 'NA')}\t+\n")


def _write_besd_sparse_3f(path: Path, n_probes: int, probe_assocs: list[list[tuple]]) -> None:
    rowid, val, cols = [], [], []
    offset = 0
    for assocs in probe_assocs:
        n = len(assocs)
        cols.append(offset)
        cols.append(offset + n)
        for snp_idx, beta, _ in assocs:
            rowid.append(snp_idx)
            val.append(beta)
        for _, _, se in assocs:
            rowid.append(0)
            val.append(se)
        offset += 2 * n
    cols.append(offset)
    col_num = (n_probes << 1) + 1
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", 0x40400000))
        fh.write(struct.pack("<Q", len(val)))
        fh.write(struct.pack(f"<{col_num}Q", *cols))
        fh.write(struct.pack(f"<{len(val)}I", *rowid))
        fh.write(struct.pack(f"<{len(val)}f", *val))


def _write_checkpoint(dst: Path, observed_store: Path, ld_panel: Path, **extra) -> Path:
    """A checkpoint directory for a ragged completion of ``observed_store`` against
    ``ld_panel``, started as a run starts one (`start_checkpoint`), with ``extra``
    build parameters."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for, start_checkpoint

    checkpoint_dir = checkpoint_dir_for(dst)
    (checkpoint_dir / "blocks").mkdir(parents=True)
    params = {
        "source_path": str(Path(observed_store).resolve()),
        "dest_path": str(dst.resolve()),
        "ld_dir": str(Path(ld_panel).resolve()),
        "ancestry": "EUR", "cis_window_bp": 500_000, "min_cor": 0.0, "thresh": 0.9,
        "release_id": None, "impute_analysis_ids": None, "region_cap_bp": 1_000_000, **extra,
    }
    start_checkpoint(checkpoint_dir, params, PanelSource(ld_panel), genome=None)
    return checkpoint_dir


def _make_besd_fixture(
    tmp_path: Path,
    freqs: tuple[float, ...] | None = None,
    probe_assocs: list[list[tuple]] | None = None,
) -> Path:
    """Two probes over three variants. `freqs`, one per variant, fills the
    `.esi`'s frequency column, which is otherwise `NA`; `probe_assocs`, one
    `(snp, beta, se)` list per probe, replaces the default associations."""
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    snps: list[dict] = [
        {"chr": "1", "snp_id": "rs1001", "bp": 1_000_000, "a1": "A", "a2": "G"},
        {"chr": "1", "snp_id": "rs1002", "bp": 1_100_000, "a1": "C", "a2": "T"},
        {"chr": "1", "snp_id": "rs1003", "bp": 1_200_000, "a1": "A", "a2": "C"},
    ]
    if freqs is not None:
        for snp, freq in zip(snps, freqs, strict=True):
            snp["freq"] = freq
    probes = [
        {"chr": "1", "probe_id": "ENSG00000000001", "bp": 1_050_000, "gene": "GENE1"},
        {"chr": "1", "probe_id": "ENSG00000000002", "bp": 1_150_000, "gene": "GENE2"},
    ]
    probe_assocs = probe_assocs or [
        [(0, 0.1, 0.02), (1, -0.2, 0.03)],
        [(1, 0.5, 0.05), (2, -0.15, 0.025)],
    ]
    _write_esi(fixture / "test.esi", snps)
    _write_epi(fixture / "test.epi", probes)
    _write_besd_sparse_3f(fixture / "test.besd", len(probes), probe_assocs)
    return fixture / "test"


# ── Synthetic LD panel fixture ──────────────────────────────────────────────

def _make_ld_panel(tmp_path: Path, chrom: str, start: int, end: int) -> Path:
    """Create a tiny synthetic LD panel block directory (flat layout)."""
    block_name = f"{start}-{end}"
    panel_dir = tmp_path / "ld_panel" / "EUR" / chrom
    panel_dir.mkdir(parents=True)

    # Two reference-panel variants, one of which is NOT in the observed store
    ref_snps = [
        ("1:1000000_A_G", 0.3, 1_000_000),   # same as rs1001
        ("1:1050500_C_T", 0.4, 1_050_500),   # new — not in observed store
        ("1:1100000_C_T", 0.45, 1_100_000),  # same as rs1002
    ]
    n = len(ref_snps)

    tsv_lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    for alid, eaf, _bp in ref_snps:
        chrom_, rest = alid.split(":")
        bp_str = rest.split("_")[0]
        a1, a2 = rest.split("_")[1], rest.split("_")[2]
        tsv_lines.append(f"{chrom_}\t{alid}\t{a2}\t{a1}\t{eaf}\t{bp_str}")
    (panel_dir / f"{block_name}.tsv").write_text("\n".join(tsv_lines) + "\n")

    # Random positive-definite LD matrix
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n))
    ld = A @ A.T + np.eye(n) * n * 0.1

    write_gzipped_matrix(panel_dir / f"{block_name}.unphased.vcor1.gz", ld)

    return tmp_path / "ld_panel"


def _assert_completed_stores_equal(dst_a, dst_b) -> None:
    """Assert two completed ragged stores hold identical per-Analysis rows.

    Count equality is not enough for the resume and n_workers parity seams the
    CSR-assembly phase must preserve: the assembly could reorder cells between
    Analyses, or reclassify them between observed/imputed/missing, and the
    totals would still match. Compare the decoded per-Analysis rows
    (variant order, z/se/eaf) and the imputed mask instead."""
    reader_a = RaggedCSRReader(dst_a)
    reader_b = RaggedCSRReader(dst_b)
    assert reader_a.n_analyses == reader_b.n_analyses
    assert reader_a.n_associations == reader_b.n_associations
    for ai in range(reader_a.n_analyses):
        a, b = stored_rows(dst_a, ai), stored_rows(dst_b, ai)
        assert np.array_equal(a.variant_index, b.variant_index), f"analysis {ai} variants differ"
        assert np.array_equal(a.z, b.z, equal_nan=True), f"analysis {ai} z differs"
        assert np.array_equal(a.se, b.se, equal_nan=True), f"analysis {ai} se differs"
        assert np.array_equal(a.eaf, b.eaf, equal_nan=True), f"analysis {ai} eaf differs"
    imp_a = zarr.open_group(str(dst_a / RAGGED_ZARR_PATH), mode="r")["imputed"][:]
    imp_b = zarr.open_group(str(dst_b / RAGGED_ZARR_PATH), mode="r")["imputed"][:]
    assert np.array_equal(imp_a, imp_b), "imputed masks differ"


# ── Tests ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def _observed_store_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("ragged-completion-observed")
    prefix = _make_besd_fixture(root)
    out = root / "obs.opengwasdb"
    # A cis Store: its regions are its Analyses' cis windows, which completion
    # needs no region table for (issue #430).
    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="obs-v1", tissue="Blood",
        association_coverage="cis",
    )
    return out


@pytest.fixture
def observed_store(tmp_path: Path, _observed_store_seed: Path) -> Path:
    return shutil.copytree(_observed_store_seed, tmp_path / "obs.opengwasdb")


@pytest.fixture(scope="module")
def _ld_panel_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_ld_panel(
        tmp_path_factory.mktemp("ragged-completion-panel"), "1", 900_000, 1_300_000
    )


@pytest.fixture
def ld_panel(tmp_path: Path, _ld_panel_seed: Path) -> Path:
    return shutil.copytree(_ld_panel_seed, tmp_path / "ld_panel")


@pytest.fixture(scope="module")
def _completed_store_seed(
    tmp_path_factory: pytest.TempPathFactory,
    _observed_store_seed: Path,
    _ld_panel_seed: Path,
) -> Path:
    root = tmp_path_factory.mktemp("ragged-completion-completed")
    observed = shutil.copytree(_observed_store_seed, root / "obs.opengwasdb")
    panel = shutil.copytree(_ld_panel_seed, root / "ld_panel")
    dst = root / "comp.opengwasdb"
    complete_ragged_store(
        observed, dst, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"), cis_window_bp=500_000,
    )
    return dst


@pytest.fixture
def completed_store(tmp_path: Path, _completed_store_seed: Path) -> Path:
    return shutil.copytree(_completed_store_seed, tmp_path / "comp.opengwasdb")


class TestTopHitCountsRefreshedByCompletion:
    """Issue #73: completion recomputes Top-Hit Counts from the post-
    completion top-hit index rather than carrying forward pre-completion
    counts, which would go stale once imputation changes the association
    list a threshold is evaluated against."""

    def test_completed_top_hit_counts_match_completed_top_hit_index(self, completed_store):
        from opengwasdb.store_reader.analyses import read_analyses
        from opengwasdb.top_hits import read_top_hit_counts

        table = read_analyses(completed_store / "analyses.tsv")
        rows = sorted(table.rows, key=lambda r: int(r["analysis_index"]))
        expected = read_top_hit_counts(completed_store, len(rows))
        for column in ("n_hits_5e8", "n_hits_5e6", "n_hits_5e4"):
            assert [int(r[column]) for r in rows] == expected[column]

    def test_completed_top_hit_counts_visible_via_query_facade(self, completed_store):
        from opengwasdb.query import query_store

        q = query_store(completed_store)
        analyses = q.analyses_table()
        q.close()
        assert any(int(row["n_hits_5e4"]) > 0 for row in analyses.values())

    def test_completion_overwrites_stale_pre_completion_counts(
        self, tmp_path, observed_store, ld_panel
    ):
        """A source analyses.tsv carrying obviously wrong (stale)
        pre-completion counts must not survive into the completed store --
        add_hit_counts recomputes them from the completed store's own
        top-hit index rather than adding onto whatever the source said, so
        the completed values equal a fresh recomputation for every threshold
        column and the stale marker is neither retained nor double-counted."""
        from opengwasdb.model.analyses import write_analyses
        from opengwasdb.store_reader.analyses import read_analyses
        from opengwasdb.top_hits import read_top_hit_counts

        analyses_path = observed_store / "analyses.tsv"
        table = read_analyses(analyses_path)
        rows = [
            {**row, "n_hits_5e8": "999", "n_hits_5e6": "999", "n_hits_5e4": "999"}
            for row in table.rows
        ]
        write_analyses(analyses_path, type(table)(fieldnames=table.fieldnames, rows=tuple(rows)))

        dst = tmp_path / "comp_stale.opengwasdb"
        complete_ragged_store(
            observed_store, dst, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0), cis_window_bp=500_000,
        )

        dst_rows = sorted(
            read_analyses(dst / "analyses.tsv").rows,
            key=lambda r: int(r["analysis_index"]),
        )
        expected = read_top_hit_counts(dst, len(dst_rows))
        for column in ("n_hits_5e8", "n_hits_5e6", "n_hits_5e4"):
            assert all(r[column] != "999" for r in dst_rows)
            assert [int(r[column]) for r in dst_rows] == expected[column]


def _mask_counts(store: Path, n_analyses: int) -> list[int]:
    """Per Analysis, the rows its imputed mask marks (an independent read)."""
    ragged = open_store(store).arrays(mode="r")["ragged"]
    offsets, imputed = ragged["offsets"][:], ragged["imputed"][:]
    return [
        int((imputed[int(offsets[i]):int(offsets[i + 1])] == 1).sum()) for i in range(n_analyses)
    ]


def _overlapping_rich_completion(tmp_path, monkeypatch, fit):
    """The rich fixture completed against its one block and a copy of it under another
    name, with every block's fit stubbed (so convergence is not in question)."""
    from opengwasdb.completion import block

    monkeypatch.setattr(block, "impute_z_block", fit)
    prefix = _make_rich_besd_fixture(tmp_path)
    observed = tmp_path / "rich_obs.opengwasdb"
    build_ragged_from_besd(
        prefix, observed, store_id="test", release_id="obs-v1", tissue="Blood",
        association_coverage="cis",
    )
    panel = _make_rich_ld_panel(tmp_path)
    chromosome = panel / "EUR" / "1"
    for source in sorted(chromosome.glob("900000-1300000.*")):
        shutil.copy(source, chromosome / source.name.replace("1300000", "1300001"))
    assert len(list(chromosome.glob("*.tsv"))) == 2  # fixture first: two blocks
    dst = tmp_path / "overlapping.opengwasdb"
    complete_ragged_store(
        observed, dst, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"), cis_window_bp=500_000,
    )
    return dst


def test_a_row_two_overlapping_blocks_fill_is_declared_once(tmp_path, monkeypatch):
    """Both blocks fill the same panel-only row alike: one imputed row, so the
    declared total is the mask's, not twice it (#362)."""
    from opengwasdb.store_reader.analyses import read_analyses

    dst = _overlapping_rich_completion(
        tmp_path, monkeypatch, lambda z, *args, **kwargs: (np.full(len(z), 2.0), 0.9)
    )

    rows = sorted(read_analyses(dst / "analyses.tsv").rows, key=lambda r: int(r["analysis_index"]))
    masked = _mask_counts(dst, len(rows))
    assert masked == [1]  # the one panel-only row, filled by both blocks
    assert [int(r["completion_n_imputed_total"]) for r in rows] == masked


def test_a_row_two_overlapping_blocks_both_fail_is_declared_missing_once(tmp_path, monkeypatch):
    """Both blocks fail the same panel-only row: one row left missing, so the
    declared missing total is 1, not the blocks' 2 (#362)."""
    from opengwasdb.store_reader.analyses import read_analyses

    dst = _overlapping_rich_completion(
        tmp_path, monkeypatch, lambda z, *args, **kwargs: (None, float("nan"))
    )

    ragged = open_store(dst).arrays(mode="r")["ragged"]
    held = RaggedCSRReader(dst).z_slice(0, int(ragged["offsets"][-1]))
    assert int((ragged["imputed"][:] == 1).sum()) == 0  # fixture first: nothing filled
    assert int(np.isnan(held).sum()) == 1  # the one panel-only row, left missing
    rows = read_analyses(dst / "analyses.tsv").rows
    assert [int(r["completion_n_missing_total"]) for r in rows] == [1]


def test_the_missing_rule_alone_fails_a_ragged_missing_total_above_the_rows_held(
    tmp_path, monkeypatch
):
    """One panel row both blocks fail is one row left missing. A release declaring 2 holds
    one row, which the rule judges on its own: a Ragged release cannot tell a failed attempt
    from a missing row its source stored, so it bounds the declaration above (#362)."""
    from opengwasdb.model.analyses import write_analyses
    from opengwasdb.store_reader.analyses import read_analyses

    dst = _overlapping_rich_completion(
        tmp_path, monkeypatch, lambda z, *args, **kwargs: (None, float("nan"))
    )
    rule = {"completion.missing_total"}
    assert validate_store(dst, rules=rule).failed() == set()  # fixture first: declared 1, held 1
    table = read_analyses(dst / "analyses.tsv")
    assert table.rows[0]["completion_n_missing_total"] == "1"
    table.rows[0]["completion_n_missing_total"] = "2"
    write_analyses(dst / "analyses.tsv", table)

    result = validate_store(dst, rules=rule)

    assert result.failed() == rule
    (message,) = result.of("completion.missing_total")
    assert "declares completion_n_missing_total=2" in str(message)


class TestCompletionRollupColumns:
    """Issue #70: analyses.tsv's completion-rollup columns
    (completion_median_pearson_r, completion_n_imputed_total,
    completion_n_missing_total) are populated per Analysis, cross-checked
    against an independent read of the completion_quality SQLite table
    (which stays SQLite-only per ADR 0030 -- only the rollup travels into
    analyses.tsv)."""

    def test_rollup_columns_match_completion_quality_table(self, completed_store):
        import sqlite3

        from opengwasdb.store_reader.analyses import read_analyses

        table = read_analyses(completed_store / "analyses.tsv")
        rows = {int(r["analysis_index"]): r for r in table.rows}
        for column in (
            "completion_median_pearson_r", "completion_n_imputed_total",
            "completion_n_missing_total",
        ):
            assert column in table.fieldnames

        conn = sqlite3.connect(str(completed_store / "index.sqlite"))
        conn.row_factory = sqlite3.Row
        try:
            for ai, row in rows.items():
                quality_rows = conn.execute(
                    "SELECT pearson_r, n_imputed, n_missing FROM completion_quality "
                    "WHERE analysis_index = ?",
                    (ai,),
                ).fetchall()
                expected_imputed = sum(int(r["n_imputed"]) for r in quality_rows)
                expected_missing = sum(int(r["n_missing"]) for r in quality_rows)
                assert int(row["completion_n_imputed_total"]) == expected_imputed
                assert int(row["completion_n_missing_total"]) == expected_missing

                r_values = [
                    float(r["pearson_r"]) for r in quality_rows if r["pearson_r"] is not None
                ]
                if r_values:
                    assert row["completion_median_pearson_r"] != ""
                    assert float(row["completion_median_pearson_r"]) == pytest.approx(
                        float(np.median(r_values))
                    )
                else:
                    assert row["completion_median_pearson_r"] == ""
        finally:
            conn.close()

    def test_completed_against_recorded_when_ancestry_matches(self, completed_store):
        from opengwasdb.store_reader.analyses import read_analyses

        rows = read_analyses(completed_store / "analyses.tsv").rows
        # This fixture's build carries no assigned_ancestry column, so
        # derive_impute_analysis_ids() returns None (impute everything) and
        # every Analysis is completed against the requested panel ancestry.
        assert {r["completed_against"] for r in rows} == {"EUR"}


class TestCompletionFiles:
    def test_creates_store_directory(self, completed_store):
        assert completed_store.exists()
        assert (completed_store / "manifest.json").exists()
        assert (completed_store / "variants.tsv.gz").exists()
        assert (completed_store / "analyses.tsv").exists()
        assert (completed_store / "index.sqlite").exists()

    def test_does_not_carry_forward_traits_tsv(self, completed_store):
        # traits.tsv.gz (issue 034) is retired (issue #69): Reference
        # Completion no longer copies it forward, since analyses.tsv is the
        # sole source of truth for a completed Analysis's Trait position too.
        assert not (completed_store / "traits.tsv.gz").exists()

    def test_manifest_completion_state(self, completed_store):
        m = json.loads((completed_store / "manifest.json").read_text())
        assert m["completion_state"] == "reference_completed"
        assert "completion" in m["provenance"]

    def test_completion_keeps_a_narrower_sources_coverage(self, tmp_path, ld_panel):
        """A Ragged release can hold any of the four coverages, and completion
        fills imputed cells without changing what the release retains, so the
        source's value is the completed release's -- not a layout default
        (issue #298)."""

        prefix = _make_besd_fixture(tmp_path)
        source = tmp_path / "signals.opengwasdb"
        build_ragged_from_besd(
            prefix, source, store_id="test", release_id="obs-v1",
            association_coverage="signals_only",
        )
        # The fixture must reach the completion path this test is about -- a
        # source at the default would pass whether or not the value is copied.
        assert json.loads((source / "manifest.json").read_text())[
            "association_coverage"
        ] == "signals_only"

        completed = tmp_path / "completed.opengwasdb"
        complete_ragged_store(
            with_regions(source, NO_SIGNIFICANT_REGIONS),
            completed,
            PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0),
            cis_window_bp=500_000,
        )

        manifest = json.loads((completed / "manifest.json").read_text())
        assert manifest["completion_state"] == "reference_completed"
        assert manifest["association_coverage"] == "signals_only"

    def test_cli_complete_ragged_reports_the_narrower_coverage_it_kept(
        self, tmp_path, ld_panel
    ):
        """The ragged capacity is the whole point: a `signals_only` source stays
        `signals_only` through completion, and the command says so (#294, #298)."""

        from typer.testing import CliRunner

        from opengwasdb.cli.main import app

        prefix = _make_besd_fixture(tmp_path)
        source = tmp_path / "signals.opengwasdb"
        build_ragged_from_besd(
            prefix, source, store_id="test", release_id="obs-v1",
            association_coverage="signals_only",
        )
        assert json.loads((source / "manifest.json").read_text())[
            "association_coverage"
        ] == "signals_only"

        completed = tmp_path / "completed.opengwasdb"
        # A signals_only Store's regions are its regions.tsv's (issue #430): here
        # none but its Analyses' cis windows.
        with_regions(source, NO_SIGNIFICANT_REGIONS)
        result = CliRunner().invoke(
            app,
            [
                "complete-ragged", str(source), str(completed),
                "--ld-panel", str(ld_panel), "--min-cor", "0.0",
                "--cis-window-bp", "500000",
            ],
        )

        assert result.exit_code == 0, result.output
        payload = json.loads(result.output.strip().splitlines()[-1])
        assert payload["association_coverage"] == "signals_only"
        assert (payload["n_regions_without_block"], payload["regions_without_block"]) == (0, [])
        assert json.loads((completed / "manifest.json").read_text())[
            "association_coverage"
        ] == "signals_only"

    def test_imputed_array_present(self, completed_store):
        root = open_store(completed_store).arrays(mode="r")["ragged"]
        assert "imputed" in root

    def test_imputed_array_aligned_with_z(self, completed_store):
        root = open_store(completed_store).arrays(mode="r")["ragged"]
        assert root["imputed"].shape[0] == root["z"].shape[0]

    def test_imputed_values_are_0_or_1(self, completed_store):
        root = open_store(completed_store).arrays(mode="r")["ragged"]
        imp = root["imputed"][:]
        assert np.all((imp == 0) | (imp == 1))

    def test_imputed_1_rows_have_finite_z(self, completed_store):
        root = open_store(completed_store).arrays(mode="r")["ragged"]
        z = root["z"][:].astype("float32")
        imp = root["imputed"][:]
        assert np.all(np.isfinite(z[imp == 1]))

    def test_variant_table_larger_than_source(self, completed_store, observed_store):
        from opengwasdb.variants.axis import VariantAxis
        obs_ax = VariantAxis(observed_store)
        comp_ax = VariantAxis(completed_store)
        assert comp_ax.n_variants >= obs_ax.n_variants
        obs_ax.close()
        comp_ax.close()

    def test_completion_keeps_the_observed_store_rsids(self, completed_store, observed_store):
        """Issue #109: completion rewrote variants.tsv.gz and passed no rsids,
        so every Reference-Completed Ragged store silently lost them -- the
        eqtlgen-cis pilot went from 49,967 named rows to none. Rows the panel
        adds are genuinely unnamed and stay blank."""
        from opengwasdb.variants.axis import VariantAxis

        obs_ax = VariantAxis(observed_store)
        comp_ax = VariantAxis(completed_store)
        try:
            observed_rsids = {r.alid: r.rsid for r in obs_ax.all() if r.rsid}
            assert observed_rsids, "fixture must name some variants for this to mean anything"
            completed_rsids = {r.alid: r.rsid for r in comp_ax.all() if r.rsid}
            assert completed_rsids == observed_rsids
            alid, rsid = next(iter(observed_rsids.items()))
            record = comp_ax.by_identifier(rsid)
            assert record is not None and record.alid == alid
        finally:
            obs_ax.close()
            comp_ax.close()

    def test_completion_does_not_lose_observed_eaf(self, tmp_path, ld_panel):
        """Completion rewrites the CSR, so observed EAF has to be carried across
        it explicitly (ADR 0036) -- the same way rsids do (issue #109). The BESD
        fixture has no frequencies at all, so this builds an SSF store that
        does, rather than asserting a vacuous equality on empty arrays."""
        import gzip

        from tests.ssf_builds import build_ragged_from_ssf

        filtered_dir = tmp_path / "filtered"
        filtered_dir.mkdir()
        with gzip.open(filtered_dir / "a.tsv.gz", "wt", encoding="utf-8") as fh:
            fh.write(
                "chromosome\tbase_pair_location\teffect_allele\tother_allele"
                "\tbeta\tstandard_error\teffect_allele_frequency\n"
            )
            fh.write("1\t1000000\tA\tG\t0.1\t0.02\t0.3\n")
            fh.write("1\t1100000\tC\tT\t-0.2\t0.03\t0.45\n")
        manifest = tmp_path / "ssf_manifest.tsv"
        # A Trait position, so the Analysis is completed in a cis region (issue #430).
        manifest.write_text(
            "analysis_index\tanalysis_id\tfiltered_file\tn\tassigned_ancestry"
            "\tsource_genome_build\ttrait_chr\ttrait_bp\n"
            "0\tanalysis_a\ta.tsv.gz\t1000\tEUR\tGRCh38\t1\t1050000\n",
            encoding="utf-8",
        )
        observed = tmp_path / "ssf_obs.opengwasdb"
        build_ragged_from_ssf(
            manifest, filtered_dir, observed, store_id="t", release_id="obs",
            association_coverage="cis",
        )

        source = stored_rows(observed, 0)
        observed_eaf = {
            int(vi): float(e)
            for vi, e in zip(source.variant_index, source.eaf, strict=True)
            if np.isfinite(e)
        }
        assert observed_eaf, "fixture must carry EAF for this to mean anything"

        completed = tmp_path / "ssf_comp.opengwasdb"
        complete_ragged_store(
            observed, completed, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp"), cis_window_bp=500_000,
        )

        from opengwasdb.variants.axis import VariantAxis

        obs_axis, comp_axis = VariantAxis(observed), VariantAxis(completed)
        try:
            obs_alid = {r.variant_index: r.alid for r in obs_axis.all()}
            comp_alid = {r.variant_index: r.alid for r in comp_axis.all()}
        finally:
            obs_axis.close()
            comp_axis.close()

        comp = stored_rows(completed, 0)
        completed_eaf = {
            comp_alid[int(vi)]: float(e)
            for vi, e in zip(comp.variant_index, comp.eaf, strict=True)
            if np.isfinite(e)
        }
        assert completed_eaf == {obs_alid[vi]: e for vi, e in observed_eaf.items()}

    def test_completion_quality_table_exists(self, completed_store):
        import sqlite3
        conn = sqlite3.connect(str(completed_store / "index.sqlite"))
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        assert "completion_quality" in tables

    def test_overwrite_raises_without_flag(
        self, tmp_path, observed_store, ld_panel, completed_store
    ):
        with pytest.raises(FileExistsError):
            complete_ragged_store(
                observed_store, completed_store, PanelSource(ld_panel),
                CompletionOptions(min_cor=0.0),
            )

    def test_ld_dir_already_holding_the_ancestry_directory_raises(
        self, tmp_path, observed_store, ld_panel
    ):
        """A caller passing ``ld_panel/EUR`` instead of ``ld_panel`` as ``ld_dir``
        resolves every chromosome to ``ld_panel/EUR/EUR/{chr}``, which never
        exists. Before this check, that scanned every analysis, touched zero LD
        blocks, and finished reporting "0 imputed" indistinguishably from a
        genuine result (this exact shape reached eqtlgen-cis-pilot's own
        Reference-Completed evidence for #133). It must now refuse up front
        instead, and must not create the destination.
        """
        dst = tmp_path / "should_not_exist.opengwasdb"
        with pytest.raises(LdPanelNotFoundError):
            complete_ragged_store(
                observed_store, dst, PanelSource(ld_panel / "EUR", ancestry="EUR"),
                CompletionOptions(min_cor=0.0),
            )
        assert not dst.exists()


class TestPanelAlidCanonicalisation:
    """Before the fix, ragged completion resolved panel ids with a bare
    ``chr``-prefix strip instead of ``canonical_panel_alid()``, so an
    underscore-form id (``chr:pos_ref_alt``, the production UKB EUR panel's
    convention) never matched the colon-delimited canonical variant table --
    a panel-only variant was silently dropped from the completed store
    rather than imputed. The ``ld_panel``/``completed_store`` fixtures above
    already use underscore-form ids, but their block is too small (one
    unobserved target, two observed points) for ``poly_rescale``'s degree-3
    fit ever to succeed regardless of the alid bug, so that gap alone
    wouldn't be caught by a test asserting actual imputation. This test uses
    a block large enough (7 observed points) for imputation to genuinely
    succeed, so the assertion demonstrates the fix rather than an
    unreachable target (issue #52).
    """

    @staticmethod
    def _write_underscore_panel(panel_dir: Path, snps: list[tuple[int, str, str, float]]) -> None:
        panel_dir.mkdir(parents=True)
        tsv_lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
        for bp, a1, a2, eaf in snps:
            snp_id = f"1:{bp}_{a1}_{a2}"  # production-panel underscore form
            tsv_lines.append(f"1\t{snp_id}\t{a2}\t{a1}\t{eaf}\t{bp}")
        (panel_dir / "block.tsv").write_text("\n".join(tsv_lines) + "\n")

        n = len(snps)
        rng = np.random.default_rng(0)
        A = rng.standard_normal((n, n))
        ld = A @ A.T + np.eye(n) * n * 0.1
        write_gzipped_matrix(panel_dir / "block.unphased.vcor1.gz", ld)

    @classmethod
    def completed_on_underscore_panel(
        cls, tmp_path: Path, observed_store: Path, observed_bp: list[int]
    ) -> Path:
        """`observed_store` completed against one chr1 block in the underscore form,
        over `observed_bp` and the panel-only 1:1050000:C:T, in its cis windows."""
        cls._write_underscore_panel(
            tmp_path / "ld_panel_us" / "EUR" / "1",
            [(bp, "A", "G", 0.35) for bp in observed_bp] + [(1_050_000, "C", "T", 0.40)],
        )
        completed_store = tmp_path / "comp.opengwasdb"
        complete_ragged_store(
            observed_store, completed_store, PanelSource(tmp_path / "ld_panel_us", ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp-v1"), cis_window_bp=500_000,
        )
        return completed_store

    def test_new_panel_variant_in_underscore_form_is_imputed(self, tmp_path):
        from opengwasdb.store_reader.alid import parse_canonical_alid
        from opengwasdb.variants.axis import VariantAxis

        # 7 observed positions (alleles already alphabetically A1<A2, so no
        # orientation flip) plus one new, unobserved target at 1050000.
        observed_bp = [800_000, 850_000, 900_000, 950_000, 1_000_000, 1_100_000, 1_150_000]
        z_values = [1.0, -1.2, 2.0, -0.5, 1.5, -2.0, 0.8]
        se = 0.15

        snps = [
            {"chr": "1", "snp_id": f"rs{i}", "bp": bp, "a1": "A", "a2": "G"}
            for i, bp in enumerate(observed_bp)
        ]
        probes = [{"chr": "1", "probe_id": "ENSG00000000099", "bp": 975_000, "gene": "GENE99"}]
        probe_assocs = [[(i, z * se, se) for i, z in enumerate(z_values)]]

        fixture = tmp_path / "fixture"
        fixture.mkdir()
        _write_esi(fixture / "test.esi", snps)
        _write_epi(fixture / "test.epi", probes)
        _write_besd_sparse_3f(fixture / "test.besd", len(probes), probe_assocs)

        observed_store = tmp_path / "obs.opengwasdb"
        build_ragged_from_besd(
            fixture / "test", observed_store, store_id="test", release_id="obs-v1", tissue="Blood",
            association_coverage="cis",
        )

        completed_store = self.completed_on_underscore_panel(tmp_path, observed_store, observed_bp)

        comp_ax = VariantAxis(completed_store)
        rec = comp_ax.by_alid(parse_canonical_alid("1:1050000:C:T"))
        comp_ax.close()
        assert rec is not None, "new panel variant missing from the completed variant table"

        q = query_store(completed_store)
        result = q.analysis("ENSG00000000099::Blood")
        q.close()

        idx = np.where(result["variant_index"] == rec.variant_index)[0]
        assert len(idx) == 1, "new panel variant missing from the completed association list"
        assert result["association_status"][idx[0]] == "imputed"
        assert np.isfinite(result["z"][idx[0]])


_SSF_HEADER = [
    "chromosome", "base_pair_location", "effect_allele", "other_allele",
    "beta", "standard_error", "rsid", "variant_id",
]


def _write_ssf_filtered(path: Path, rows: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\t".join(_SSF_HEADER) + "\n")
        for row in rows:
            fh.write("\t".join(str(row.get(col, "")) for col in _SSF_HEADER) + "\n")


def _write_ssf_manifest(path: Path, rows: list[dict]) -> None:
    header = [
        "analysis_index", "analysis_id", "trait_id",
        "analysis_label", "trait_ontology_id", "trait_ontology_label",
        "trait_chr", "trait_bp", "n", "tissue", "context", "mhc", "filtered_file",
        "assigned_ancestry", "source_genome_build",
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join(str(row.get(col, "")) for col in header) + "\n")


def _write_ssf_filtered_with_eaf(path: Path, rows: list[tuple[int, float, float, float]]) -> None:
    """A filtered file whose rows carry a frequency (unlike `_SSF_HEADER`)."""
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(
            "chromosome\tbase_pair_location\teffect_allele\tother_allele"
            "\tbeta\tstandard_error\teffect_allele_frequency\n"
        )
        for bp, z, se, eaf in rows:
            fh.write(f"1\t{bp}\tA\tG\t{z * se:.6f}\t{se}\t{eaf}\n")


# The Analysis observes every one of these block positions (z/se/eaf pairwise
# distinct per row, so a swap cannot be mistaken for the right answer) plus one
# position (`400_000`) that lies outside the block's base-pair extent and so can
# only reach the completed Analysis through Phase 3's off-window carry from the
# fold. `1:1050000:C:T` is on the block but never observed: it proves the block
# was enumerated and both of the fold's consumers actually ran.
_OBSERVED_ON_BLOCK = [
    # (bp, z, se, eaf)
    (800_000, 1.5, 0.15, 0.10),
    (850_000, -2.0, 0.15, 0.20),
    (900_000, 2.5, 0.15, 0.30),
    (950_000, -3.0, 0.15, 0.40),
    (1_000_000, 3.5, 0.15, 0.60),
    (1_100_000, -4.0, 0.15, 0.80),
    (1_150_000, 4.5, 0.15, 0.90),
]
_OBSERVED_OFF_BLOCK = [(400_000, 5.0, 0.15, 0.50)]
_PANEL_ONLY_BP = 1_050_000


class TestObservedAlidMapsRecord:
    """Issue #130: the fold from an Analysis's observed CSR rows onto per-ALID
    maps must expose z/se/eaf as named record fields, not as a positional
    tuple. A bundle travelling by position lets a consumer read a statistic
    from the wrong slot -- or lose a map entirely -- without raising; an
    observed SE placed where EAF is read back is still a *valid* frequency, so
    the completed store encodes it, validates clean, and reads it confidently
    wrong. Values are dyadic (float32-exact) and pairwise-distinct per row, so
    the field assertions cannot pass on a swapped or missing map."""

    def test_each_field_is_its_own_statistics_alid_keyed_map(self):
        from opengwasdb.layouts.ragged.complete import _observed_alid_maps, _ObservedAlidMaps
        from opengwasdb.store_reader.associations import Associations

        src_alids = ["1:100:A:G", "1:200:C:T", "1:300:A:C"]
        obs = Associations.from_decoded(
            # Shuffled on purpose: the fold must bind each value to the ALID of
            # the row that carried it, not to a positional twin.
            variant_index=np.array([2, 0, 1], dtype=np.int32),
            analysis_index=0,
            z=np.array([1.25, -2.5, 3.75], dtype=np.float32),
            se=np.array([0.25, 0.0625, 0.125], dtype=np.float32),
            eaf=np.array([0.75, 0.25, 0.5], dtype=np.float32),
        )

        maps = _observed_alid_maps(obs, src_alids)

        assert isinstance(maps, _ObservedAlidMaps), (
            "the fold must return the named record, not a positional tuple"
        )
        assert not isinstance(maps, tuple), "positional unpacking must not be possible"
        assert maps.z_by_alid == {"1:100:A:G": -2.5, "1:200:C:T": 3.75, "1:300:A:C": 1.25}
        assert maps.se_by_alid == {"1:100:A:G": 0.0625, "1:200:C:T": 0.125, "1:300:A:C": 0.25}
        assert maps.eaf_by_alid == {"1:100:A:G": 0.25, "1:200:C:T": 0.5, "1:300:A:C": 0.75}

    def test_an_empty_analysis_yields_all_three_maps(self):
        from opengwasdb.layouts.ragged.complete import _observed_alid_maps
        from opengwasdb.store_reader.associations import Associations

        obs = Associations.from_decoded(
            variant_index=np.empty(0, dtype=np.int32),
            analysis_index=0,
            z=np.empty(0, dtype=np.float32),
            se=np.empty(0, dtype=np.float32),
            eaf=np.empty(0, dtype=np.float32),
        )

        maps = _observed_alid_maps(obs, [])

        assert maps.z_by_alid == {}
        assert maps.se_by_alid == {}
        assert maps.eaf_by_alid == {}


class TestCompletedStoreKeepsObservedStatistics:
    """Completion rewrites each Analysis's CSR, so every statistic an observed
    row carries must survive the rewrite per ALID -- z and se as much as the
    EAF ADR 0036 explicitly carries. The rows meet the rewrite through the
    observed fold, and a statistic reaching the wrong field of that fold is a
    silent wrong answer (an observed SE in the EAF slot is a *valid*
    frequency), so this asserts every observed row's z, se and eaf in the
    completed store equal the source's, exactly, for rows that reach the
    completed Analysis through each of the fold's two consumers: on an
    enumerated LD block (the block reader and Phase 3's reference-row
    assembly) and off every block (Phase 3's off-window carry)."""

    @staticmethod
    def _write_panel(panel_dir: Path) -> None:
        panel_dir.mkdir(parents=True)
        lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
        for bp, _z, _se, eaf in _OBSERVED_ON_BLOCK:
            lines.append(f"1\t1:{bp}_A_G\tG\tA\t{eaf}\t{bp}")
        lines.append(f"1\t1:{_PANEL_ONLY_BP}_C_T\tT\tC\t0.4\t{_PANEL_ONLY_BP}")
        (panel_dir / "block1.tsv").write_text("\n".join(lines) + "\n")

        n = len(lines) - 1
        rng = np.random.default_rng(0)
        matrix = rng.standard_normal((n, n))
        ld = matrix @ matrix.T + np.eye(n) * n * 0.1
        write_gzipped_matrix(panel_dir / "block1.unphased.vcor1.gz", ld)

    def test_observed_z_se_and_eaf_survive_completion(self, tmp_path):
        from opengwasdb.layouts.ragged.complete import complete_ragged_store
        from opengwasdb.variants.axis import VariantAxis
        from tests.ssf_builds import build_ragged_from_ssf

        filtered_dir = tmp_path / "filtered"
        filtered_dir.mkdir()
        _write_ssf_filtered_with_eaf(
            filtered_dir / "analysis_a.tsv.gz", _OBSERVED_ON_BLOCK + _OBSERVED_OFF_BLOCK
        )
        manifest = tmp_path / "manifest.tsv"
        _write_ssf_manifest(manifest, [
            {"analysis_index": 0, "analysis_id": "analysis_a", "trait_id": "T1",
             "trait_chr": "1", "trait_bp": 975_000, "n": 5000, "mhc": "FALSE",
             "filtered_file": "analysis_a.tsv.gz", "assigned_ancestry": "EUR",
             "source_genome_build": "GRCh38"},
        ])

        observed = tmp_path / "obs.opengwasdb"
        build_ragged_from_ssf(
            manifest, filtered_dir, observed, store_id="test", release_id="obs",
            association_coverage="cis",
        )

        src = stored_rows(observed, 0)
        obs_axis = VariantAxis(observed)
        try:
            expected = {
                obs_axis.by_index(int(vi), expect_space=obs_axis.index_space).alid: (
                    float(z),
                    float(se),
                    float(eaf),
                )
                for vi, z, se, eaf in zip(
                    src.variant_index.tolist(), src.z, src.se, src.eaf, strict=True
                )
            }
        finally:
            obs_axis.close()
        assert len(expected) == len(_OBSERVED_ON_BLOCK) + len(_OBSERVED_OFF_BLOCK), (
            "fixture must observe every declared row for this to mean anything"
        )
        assert all(len({z, se, eaf}) == 3 for z, se, eaf in expected.values()), (
            "z/se/eaf must be pairwise distinct per row or a swap could pass unnoticed"
        )
        panel_only = f"1:{_PANEL_ONLY_BP}:C:T"
        assert panel_only not in expected

        self._write_panel(tmp_path / "panel" / "EUR" / "1")
        completed = tmp_path / "comp.opengwasdb"
        complete_ragged_store(
            observed, completed, PanelSource(tmp_path / "panel", ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="comp"), cis_window_bp=500_000,
        )

        comp = stored_rows(completed, 0)
        comp_axis = VariantAxis(completed)
        try:
            comp_by_alid = {
                comp_axis.by_index(int(vi), expect_space=comp_axis.index_space).alid: (
                    float(z),
                    float(se),
                    float(eaf),
                )
                for vi, z, se, eaf in zip(
                    comp.variant_index.tolist(), comp.z, comp.se, comp.eaf, strict=True
                )
            }
        finally:
            comp_axis.close()
        assert panel_only in comp_by_alid, (
            "no LD block was enumerated, so the fold's consumers never ran "
            "and this test cannot fail"
        )
        for alid, stats in expected.items():
            assert comp_by_alid.get(alid) == stats, (
                f"observed row {alid} lost or rewrote a statistic on completion"
            )


class TestAncestryMatchedRaggedCompletion:
    """Before the fix, complete_ragged_store had no impute_analysis_ids
    parameter at all, and even once added, the derivation was inert against
    real ragged sources: neither ragged builder's SQLite analyses schema
    carried assigned_ancestry, so derive_impute_analysis_ids always saw no
    ancestry information and imputed everything. build_ragged_from_ssf now
    reads an optional assigned_ancestry manifest column (mirroring dense's
    build_vcf.py), and complete_ragged_store derives the filter from it --
    this test proves an EUR panel actually imputes an EUR-assigned Analysis
    while leaving an AFR-assigned one observed-only, and that
    completed_against is recorded per Analysis (issue #52).
    """

    def test_only_matching_ancestry_analysis_is_imputed(self, tmp_path):
        import sqlite3

        from opengwasdb.store_reader.alid import parse_canonical_alid
        from opengwasdb.store_reader.analyses import read_analyses
        from opengwasdb.variants.axis import VariantAxis
        from tests.ssf_builds import build_ragged_from_ssf

        observed_bp = [800_000, 850_000, 900_000, 950_000, 1_000_000, 1_100_000, 1_150_000]
        z_values = [1.0, -1.2, 2.0, -0.5, 1.5, -2.0, 0.8]
        se = 0.15

        filtered_dir = tmp_path / "filtered"
        filtered_dir.mkdir()
        for analysis_id in ("eur_trait", "afr_trait"):
            _write_ssf_filtered(filtered_dir / f"{analysis_id}.tsv.gz", [
                {
                    "chromosome": "1", "base_pair_location": bp,
                    "effect_allele": "A", "other_allele": "G",
                    "beta": z * se, "standard_error": se, "rsid": f"rs{bp}",
                }
                for bp, z in zip(observed_bp, z_values, strict=True)
            ])

        manifest = tmp_path / "manifest.tsv"
        _write_ssf_manifest(manifest, [
            {"analysis_index": 0, "analysis_id": "eur_trait", "trait_id": "T1",
             "trait_chr": "1", "trait_bp": 975_000, "n": 5000, "mhc": "FALSE",
             "filtered_file": "eur_trait.tsv.gz", "assigned_ancestry": "EUR",
             "source_genome_build": "GRCh38"},
            {"analysis_index": 1, "analysis_id": "afr_trait", "trait_id": "T2",
             "trait_chr": "1", "trait_bp": 975_000, "n": 5000, "mhc": "FALSE",
             "filtered_file": "afr_trait.tsv.gz", "assigned_ancestry": "AFR",
             "source_genome_build": "GRCh38"},
        ])

        observed_store = tmp_path / "obs.opengwasdb"
        build_ragged_from_ssf(
            manifest, filtered_dir, observed_store, store_id="test", release_id="obs-v1",
            association_coverage="cis",
        )

        obs_table = read_analyses(observed_store / "analyses.tsv")
        rows = {r["analysis_id"]: r["assigned_ancestry"] for r in obs_table.rows}
        assert rows == {"eur_trait": "EUR", "afr_trait": "AFR"}

        completed_store = TestPanelAlidCanonicalisation.completed_on_underscore_panel(
            tmp_path, observed_store, observed_bp
        )

        comp_table = read_analyses(completed_store / "analyses.tsv")
        completed_against = {r["analysis_id"]: r["completed_against"] for r in comp_table.rows}
        assert completed_against == {"eur_trait": "EUR", "afr_trait": ""}

        comp_ax = VariantAxis(completed_store)
        rec = comp_ax.by_alid(parse_canonical_alid("1:1050000:C:T"))
        comp_ax.close()
        assert rec is not None

        obs_ax = VariantAxis(observed_store)
        afr_observed_alids = set()
        obs_q = query_store(observed_store)
        afr_observed = obs_q.analysis("afr_trait")
        obs_q.close()
        for vi in afr_observed["variant_index"].tolist():
            afr_observed_alids.add(obs_ax.by_index(vi, expect_space=obs_ax.index_space).alid)
        obs_ax.close()

        q = query_store(completed_store)
        eur_result = q.analysis("eur_trait")
        afr_result = q.analysis("afr_trait")
        q.close()

        eur_idx = np.where(eur_result["variant_index"] == rec.variant_index)[0]
        assert len(eur_idx) == 1
        assert eur_result["association_status"][eur_idx[0]] == "imputed"
        assert np.isfinite(eur_result["z"][eur_idx[0]])

        # Ancestry-mismatched (ADR 0028: "left observed-only"): the new panel
        # variant must not appear at all, and the association list must be
        # exactly the untouched source (compared by ALID, since variant_index
        # spaces differ between the observed and completed variant tables) --
        # not expanded with a "missing" row for a reference-panel position
        # this Analysis was never completed against, even though the same
        # block/data shape succeeded for EUR.
        assert len(np.where(afr_result["variant_index"] == rec.variant_index)[0]) == 0
        assert len(afr_result["z"]) == len(afr_observed["z"]) == len(observed_bp)
        assert set(afr_result["association_status"].tolist()) == {"observed"}
        comp_ax2 = VariantAxis(completed_store)
        afr_result_alids = {
            comp_ax2.by_index(vi, expect_space=comp_ax2.index_space).alid
            for vi in afr_result["variant_index"].tolist()
        }
        comp_ax2.close()
        assert afr_result_alids == afr_observed_alids

        afr_index = next(
            int(r["analysis_index"]) for r in comp_table.rows if r["analysis_id"] == "afr_trait"
        )
        with sqlite3.connect(str(completed_store / "index.sqlite")) as conn:
            afr_quality_rows = conn.execute(
                "SELECT COUNT(*) FROM completion_quality WHERE analysis_index = ?", (afr_index,)
            ).fetchone()[0]
        assert afr_quality_rows == 0


class TestParallelAndResume:
    def test_n_workers_matches_serial(self, tmp_path, observed_store, ld_panel):
        serial_dst = tmp_path / "serial.opengwasdb"
        serial = complete_ragged_store(
            observed_store, serial_dst, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="serial"), cis_window_bp=500_000,
        )
        parallel_dst = tmp_path / "parallel.opengwasdb"
        parallel = complete_ragged_store(
            observed_store,
            parallel_dst,
            PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0, release_id="parallel", n_workers=2),
            cis_window_bp=500_000,
        )
        assert parallel.n_variants == serial.n_variants
        assert parallel.n_imputed == serial.n_imputed
        assert parallel.n_missing == serial.n_missing
        assert parallel.n_associations == serial.n_associations
        assert serial.n_associations > 0, "fixture must complete some rows to mean anything"
        _assert_completed_stores_equal(serial_dst, parallel_dst)

    def test_cli_n_workers_reaches_the_block_pool(self, tmp_path, observed_store, ld_panel):
        """`complete-ragged --n-workers` sizes the LD-block pool, as `complete-dense` and
        `complete-hybrid` already do; without it the command completes every block in one
        process (stores #224)."""
        from typer.testing import CliRunner

        from opengwasdb.cli.main import app

        result = CliRunner().invoke(
            app,
            [
                "complete-ragged", str(observed_store), str(tmp_path / "cli.opengwasdb"),
                "--ld-panel", str(ld_panel), "--min-cor", "0.0",
                "--cis-window-bp", "500000", "--n-workers", "2",
            ],
        )

        assert result.exit_code == 0, result.output
        assert "(n_workers=2)" in result.output

    def test_resume_matches_fresh_run(self, tmp_path, observed_store, ld_panel):

        from opengwasdb.layouts.ragged.complete import resume_ragged_completion

        fresh_dst = tmp_path / "fresh.opengwasdb"
        fresh = complete_ragged_store(
            observed_store, fresh_dst, PanelSource(ld_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0), cis_window_bp=500_000,
        )

        resumable_dst = tmp_path / "resumable.opengwasdb"
        checkpoint_dir = _write_checkpoint(
            resumable_dst, observed_store, ld_panel, regions=None, regions_sha256=None
        )
        resumed = resume_ragged_completion(checkpoint_dir)

        assert resumed.n_variants == fresh.n_variants
        assert resumed.n_imputed == fresh.n_imputed
        assert resumed.n_missing == fresh.n_missing
        assert resumed.n_associations == fresh.n_associations
        assert not checkpoint_dir.exists()
        assert validate_store(resumable_dst).ok
        _assert_completed_stores_equal(resumable_dst, fresh_dst)


    def test_a_resume_refuses_a_block_checkpoint_an_older_package_wrote(
        self, tmp_path, observed_store, ld_panel, monkeypatch
    ):
        """As for Dense: a block checkpoint written before endpoint ownership
        (ADR 0072) may count a fill the next block now owns, so a resume
        refuses it rather than mix it with checkpoints written since."""
        from test_dense_completion import assert_a_resume_refuses_an_older_checkpoint

        from opengwasdb.layouts.ragged import complete as ragged_module
        from opengwasdb.layouts.ragged.complete import resume_ragged_completion

        real_run_block = ragged_module._run_block

        def crash_after_the_block(task):
            real_run_block(task)
            raise RuntimeError("simulated crash")

        monkeypatch.setattr(ragged_module, "_run_block", crash_after_the_block)
        dst = tmp_path / "resumed.opengwasdb"
        with pytest.raises(RuntimeError, match="simulated crash"):
            complete_ragged_store(
                observed_store, dst, PanelSource(ld_panel, ancestry="EUR"),
                CompletionOptions(min_cor=0.0), cis_window_bp=500_000,
            )
        monkeypatch.undo()

        assert_a_resume_refuses_an_older_checkpoint(dst, resume_ragged_completion)

    def test_a_resume_refuses_a_checkpoint_written_before_the_region_rule(
        self, tmp_path, observed_store, ld_panel
    ):
        """A checkpoint from before issue #430 holds whole blocks' fills and counts:
        resumed beside ones bounded to the regions, its fills outside them would be
        counted in `completion_quality` and stored nowhere. Its build parameters
        record no region table, which is how a resume tells it apart."""

        from opengwasdb.layouts.ragged.complete import resume_ragged_completion

        dst = tmp_path / "resumed.opengwasdb"
        checkpoint_dir = _write_checkpoint(dst, observed_store, ld_panel)

        with pytest.raises(ValueError, match="issue #430"):
            resume_ragged_completion(checkpoint_dir)
        assert not dst.exists()


class TestValidation:
    def test_valid_completed_store_passes(self, completed_store):
        result = validate_store(completed_store)
        assert result.ok, result.errors

    def test_observed_store_still_passes(self, observed_store):
        result = validate_store(observed_store)
        assert result.ok, result.errors

    def test_corrupt_imputed_array_fails(self, completed_store):
        root = open_store(completed_store).arrays(mode="r+")["ragged"]
        imp = root["imputed"][:]
        # Set imputed=1 where z is NaN
        z = root["z"][:].astype("float32")
        nan_positions = np.where(~np.isfinite(z))[0]
        if len(nan_positions) > 0:
            imp[nan_positions[0]] = 1
            root["imputed"][:] = imp
            result = validate_store(completed_store)
            assert not result.ok

    def test_stray_file_in_completed_store_fails(self, completed_store):
        # Issue #80: the closed-envelope check applies to Reference-Completed
        # releases too, not just Observed-Only ones -- Reference Completion
        # adds no new top-level entry, so the same allowed set governs both.
        (completed_store / "traits.tsv.gz").write_bytes(b"stray")

        result = validate_store(completed_store)

        assert not result.ok
        assert any(
            "unexpected store entry" in error and "traits.tsv.gz" in error
            for error in result.errors
        )

    def test_out_of_range_completion_quality_analysis_index_fails(self, completed_store):
        """A quality row naming an Analysis the CSR does not have fails loudly.

        Dense validation always enforced this positional-reference rule (ADR
        0030 consequences); Ragged validation used to check only the table's
        presence and columns, so a Ragged store whose quality rows described a
        nonexistent Analysis validated cleanly. The CSR's own Analysis count
        is the bound the shared rule now checks.
        """
        import sqlite3

        assert validate_store(completed_store).ok
        root = open_store(completed_store).arrays(mode="r")
        offsets = root["ragged"]["offsets"][:]
        n_analyses = len(offsets) - 1
        assert n_analyses >= 1
        # mutation is meaningful: the fixture's quality rows are all in range
        conn = sqlite3.connect(str(completed_store / "index.sqlite"))
        try:
            existing = conn.execute(
                "SELECT analysis_index, block_id, pearson_r, n_imputed, n_missing "
                "FROM completion_quality LIMIT 1"
            ).fetchone()
            assert existing is not None, "fixture must write completion_quality rows"
            assert 0 <= existing[0] < n_analyses
            conn.execute(
                "INSERT INTO completion_quality "
                "(analysis_index, block_id, pearson_r, n_imputed, n_missing) "
                "VALUES (?, ?, ?, ?, ?)",
                (n_analyses, existing[1], existing[2], existing[3], existing[4]),
            )
            conn.commit()
        finally:
            conn.close()

        result = validate_store(completed_store)

        assert not result.ok
        assert any(
            error
            == f"completion_quality has 1 row(s) with analysis_index "
            f"outside analyses.tsv's range [0, {n_analyses})"
            for error in result.errors
        )


_RESULT_KEYS = (
    "variant_index",
    "analysis_index",
    "z",
    "se",
    "beta",  # derived from z and se (ADR 0104)
    "pval",
    "eaf",
    "association_status",
)


def _assert_results_identical(
    left: dict[str, np.ndarray], right: dict[str, np.ndarray]
) -> None:
    """Row-for-row equality of two phewas-shaped results.

    Integer keys compare exactly; float keys NaN-aware and exactly (both sides
    come through the same decode, so a difference is a decode bug, not
    rounding); statuses compare exactly.
    """
    assert tuple(left) == _RESULT_KEYS
    assert tuple(right) == _RESULT_KEYS
    for name in ("variant_index", "analysis_index"):
        np.testing.assert_array_equal(left[name], right[name])
    for name in ("z", "se", "beta", "pval", "eaf"):
        np.testing.assert_allclose(left[name], right[name], rtol=0, atol=0, equal_nan=True)
    np.testing.assert_array_equal(left["association_status"], right["association_status"])


def _force_imputed_row(store_path: Path, analysis_index: int, variant_vi: int) -> None:
    """Write imputed=1 onto an Analysis's observed (finite) row for a variant,
    so `observed_only` has a row to drop."""
    root = open_store(store_path).arrays(mode="r+")
    ragged = root["ragged"]
    offsets = ragged["offsets"][:]
    start, end = int(offsets[analysis_index]), int(offsets[analysis_index + 1])
    z_segment = RaggedCSRReader(store_path).z_slice(start, end)
    vi_segment = ragged["variant_index"][start:end]
    matches = np.where((vi_segment == variant_vi) & np.isfinite(z_segment))[0]
    assert len(matches) == 1, "fixture must give exactly one finite observed row to force"
    pos = start + int(matches[0])
    imputed = ragged["imputed"][:]
    imputed[pos] = 1
    ragged["imputed"][:] = imputed
    # Keep the variant-centric index consistent with the plane it duplicates:
    # a query now reads the index's mask (ADR 0060), and validation rejects a
    # stale one.  A variant's rows are contiguous and Analysis-ascending.
    if "by_variant" in ragged:
        index = ragged["by_variant"]
        by_offsets = index["offsets"][:]
        block_start, block_end = int(by_offsets[variant_vi]), int(by_offsets[variant_vi + 1])
        block_ai = index["analysis_index"][block_start:block_end]
        rel = int(np.searchsorted(block_ai, analysis_index))
        assert block_ai[rel] == analysis_index, "forced cell must be in the index"
        index_imputed = index["imputed"][:]
        index_imputed[block_start + rel] = 1
        index["imputed"][:] = index_imputed


class TestQuery:
    def test_top_hits_uses_indexed_reference_frequency(self, completed_store):
        q = query_store(completed_store)
        expected = q.top_hits(threshold=5e-4)["eaf"]

        def fail_eaf_pairs(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("top_hits should read indexed frequencies")

        q._csr.eaf_pairs = fail_eaf_pairs
        result = q.top_hits(threshold=5e-4)
        np.testing.assert_array_equal(result["eaf"], expected)
        q.close()

    def test_selected_top_hits_match_global_and_filter_imputed(self, completed_store):
        q = query_store(completed_store)
        global_result = q.top_hits(threshold=5e-4)
        selected = q.top_hits(analysis_id="ENSG00000000001::Blood", threshold=5e-4)
        observed = q.top_hits(
            analysis_id="ENSG00000000001::Blood", threshold=5e-4, observed_only=True
        )
        expected = global_result["analysis_index"] == 0
        for name in ("variant_index", "analysis_index", "z", "se", "association_status"):
            np.testing.assert_array_equal(selected[name], global_result[name][expected])
        assert "imputed" not in set(observed["association_status"].tolist())
        q.close()

    def test_top_hits_fallback_matches_indexed_path(self, completed_store):
        """The full-CSR-scan fallback and the precomputed-index fast path must
        return the identical result (same order, same rows) for the same
        call -- issue 051. Force the fallback by deleting the precomputed
        top-hit group for a threshold the store already built, and compare
        both the default call and an observed_only+limit call, since the two
        filters interact (limit must apply after observed_only) and that
        interaction is exactly what previously diverged between the two
        paths."""
        threshold = 5e-4
        path = f"top_hits/{threshold_key(threshold)}"
        q = query_store(completed_store)
        indexed_default = q.top_hits(threshold=threshold)
        indexed_filtered = q.top_hits(threshold=threshold, observed_only=True, limit=1)
        q.close()
        assert len(indexed_default["z"]) > 0

        root = open_store(completed_store).arrays(mode="r+")
        del root[path]

        q2 = query_store(completed_store)
        assert path not in q2.store.arrays(mode="r")
        fallback_default = q2.top_hits(threshold=threshold)
        fallback_filtered = q2.top_hits(threshold=threshold, observed_only=True, limit=1)
        for name in ("variant_index", "analysis_index", "z", "se", "association_status"):
            np.testing.assert_array_equal(fallback_default[name], indexed_default[name])
            np.testing.assert_array_equal(fallback_filtered[name], indexed_filtered[name])
        q2.close()

    def test_top_hits_fallback_excludes_earliest_hit_when_forced_imputed(self, completed_store):
        """Force the genomically-first significant hit in one analysis to
        read as imputed, so observed_only must drop it and limit=1 must
        still return the *next* (observed) hit rather than an empty result.
        This is the exact scenario the original bug got wrong: applying
        limit before observed_only would slice down to the now-imputed
        first hit, then filter it away, leaving nothing -- the default-args
        parity test above can't distinguish that because this fixture's
        completion run happens to impute nothing (0 imputed, 3 missing), so
        observed_only is otherwise a no-op on it."""
        threshold = 5e-4
        root = open_store(completed_store).arrays(mode="r+")
        del root[f"top_hits/{threshold_key(threshold)}"]

        ragged = root["ragged"]
        offsets = ragged["offsets"][:]
        start, end = int(offsets[0]), int(offsets[1])  # analysis_index 0 == ENSG00000000001::Blood
        # Decoded, not raw: a missing cell in a fixed-point plane is a sentinel,
        # which `isfinite` would happily accept (ADR 0037).
        z_segment = RaggedCSRReader(completed_store).z_slice(start, end)
        finite = np.where(np.isfinite(z_segment))[0]
        assert len(finite) >= 2, "fixture must have >=2 finite associations in analysis 0"
        forced_offset = start + int(finite[0])
        second_variant_index = int(ragged["variant_index"][start + int(finite[1])])

        imputed = ragged["imputed"][:]
        imputed[forced_offset] = 1
        ragged["imputed"][:] = imputed

        q = query_store(completed_store)
        result = q.top_hits(
            analysis_id="ENSG00000000001::Blood", threshold=threshold, observed_only=True, limit=1
        )
        assert len(result["z"]) == 1
        assert result["association_status"][0] == "observed"
        assert int(result["variant_index"][0]) == second_variant_index
        q.close()

    def test_top_hits_fallback_filters_by_analysis_id(self, completed_store):
        threshold = 5e-4
        root = open_store(completed_store).arrays(mode="r+")
        del root[f"top_hits/{threshold_key(threshold)}"]
        q = query_store(completed_store)
        selected = q.top_hits(analysis_id="ENSG00000000001::Blood", threshold=threshold)
        assert len(selected["z"]) > 0
        assert set(selected["analysis_index"].tolist()) == {0}
        q.close()

    def test_variants_table_and_analyses_table(self, completed_store):
        q = query_store(completed_store)
        variants = q.variants_table()
        analyses = q.analyses_table()
        assert len(variants) > 0
        assert len(analyses) > 0
        assert all(
            {"alid", "chromosome", "position", "effect_allele", "other_allele", "rsid"}
            <= v.keys()
            for v in variants.values()
        )
        assert all("analysis_id" in a for a in analyses.values())
        q.close()

    def test_context_manager(self, completed_store):
        with query_store(completed_store) as q:
            assert q.analyses_table()

    def test_analysis_returns_imputed_by_default(self, completed_store):
        q = query_store(completed_store)
        result = q.analysis("ENSG00000000001::Blood")
        assert "association_status" in result
        statuses = set(result["association_status"].tolist())
        # Should have at least "observed"; may also have "imputed" or "missing"
        assert "observed" in statuses
        q.close()

    def test_analysis_observed_only_excludes_imputed(self, completed_store):
        q = query_store(completed_store)
        all_result = q.analysis("ENSG00000000001::Blood")
        obs_result = q.analysis("ENSG00000000001::Blood", observed_only=True)
        # observed-only must be a subset
        assert len(obs_result["z"]) <= len(all_result["z"])
        statuses = set(obs_result["association_status"].tolist())
        assert "imputed" not in statuses
        q.close()

    def test_association_status_field_always_present(self, completed_store):
        q = query_store(completed_store)
        result = q.analysis("ENSG00000000001::Blood")
        assert "association_status" in result
        assert len(result["association_status"]) == len(result["z"])
        q.close()

    def test_observed_store_has_status_observed(self, observed_store):
        q = query_store(observed_store)
        result = q.analysis("ENSG00000000001::Blood")
        assert "association_status" in result
        statuses = set(result["association_status"].tolist())
        assert statuses.issubset({"observed"})
        q.close()

    def test_range_by_analysis_observed_only(self, completed_store):
        q = query_store(completed_store)
        result = q.range_by_analysis("1", 900_000, 1_300_000, observed_only=True)
        statuses = set(result["association_status"].tolist())
        assert "imputed" not in statuses
        q.close()

    def test_phewas_and_range_phewas_decode_known_rows(self, observed_store):
        """Both hit paths decode the observed-only fixture's rows to the same
        hand-derivable answers: analysis 0 (ENSG00000000001::Blood) holds
        rs1001 and rs1002, analysis 1 (ENSG00000000002::Blood) holds rs1002
        and rs1003, and a range over all three variants returns all four rows
        analysis-major (CSR flat order) with analysis_index 0,0,1,1. The
        exact analysis_indexes come from the fixture, not from the methods
        under test, so a shared decode bug (say an off-by-one in the CSR
        offset decode) cannot hide behind the two methods agreeing."""
        q = query_store(observed_store)
        analyses = q.analyses_table()
        by_id = {row["analysis_id"]: index for index, row in analyses.items()}
        assert by_id == {
            "ENSG00000000001::Blood": 0,
            "ENSG00000000002::Blood": 1,
        }, "fixture must have exactly these two analyses in this order"

        p1001 = q.phewas("rs1001")
        assert len(p1001["z"]) == 1, "rs1001 is only in analysis 0"
        np.testing.assert_array_equal(p1001["variant_index"], [0])
        np.testing.assert_array_equal(p1001["analysis_index"], [0])
        np.testing.assert_allclose(p1001["z"], [0.1 / 0.02])
        np.testing.assert_allclose(p1001["se"], [0.02], rtol=1e-3)
        assert p1001["association_status"].tolist() == ["observed"]

        p1002 = q.phewas("rs1002")
        assert len(p1002["z"]) == 2, "rs1002 is in both analyses"
        np.testing.assert_array_equal(p1002["variant_index"], [1, 1])
        np.testing.assert_array_equal(p1002["analysis_index"], [0, 1])
        np.testing.assert_allclose(p1002["z"], [-0.2 / 0.03, 0.5 / 0.05], rtol=1e-3)
        np.testing.assert_allclose(p1002["se"], [0.03, 0.05], rtol=1e-3)
        assert p1002["association_status"].tolist() == ["observed", "observed"]

        p1003 = q.phewas("rs1003")
        assert len(p1003["z"]) == 1, "rs1003 is only in analysis 1"
        np.testing.assert_array_equal(p1003["variant_index"], [2])
        np.testing.assert_array_equal(p1003["analysis_index"], [1])
        np.testing.assert_allclose(p1003["z"], [-0.15 / 0.025], rtol=1e-3)

        regional = q.range_phewas("1", 1_000_000, 1_200_000)
        np.testing.assert_array_equal(regional["variant_index"], [0, 1, 1, 2])
        np.testing.assert_array_equal(regional["analysis_index"], [0, 0, 1, 1])
        assert regional["association_status"].tolist() == ["observed"] * 4
        # Observed-only source carries no EAF array (ADR 0036): all-NaN, not zeros.
        assert np.all(np.isnan(regional["eaf"]))
        q.close()

    def test_phewas_and_range_phewas_agree_per_variant(self, observed_store, completed_store):
        """For every variant the store holds, the phewas result is identical
        row-for-row to the regional result restricted to that variant's own
        position -- on both an observed-only store (no imputed array at all)
        and a reference-completed one (missing cells decoding to status
        'missing'), with and without observed_only. `range_phewas` and
        `phewas` share one CSR hit decode; if one method drifted, the other
        would not follow."""
        for path in (observed_store, completed_store):
            q = query_store(path)
            variants = q.variants_table()
            assert len(variants) >= 3, "fixture must hold >=3 variants for this to mean anything"
            regional = q.range_phewas("1", 900_000, 1_300_000)
            assert len(regional["z"]) > 0, "fixture must hold >=1 row for this to mean anything"
            if path == completed_store:
                assert "observed" in set(regional["association_status"].tolist())
                assert "missing" in set(regional["association_status"].tolist())
            for variant in variants.values():
                for observed_only in (False, True):
                    p = q.phewas(variant["alid"], observed_only=observed_only)
                    r = q.range_phewas(
                        variant["chromosome"],
                        int(variant["position"]),
                        int(variant["position"]),
                        observed_only=observed_only,
                    )
                    assert len(p["z"]) > 0, f"{variant['alid']} must have hits in the fixture"
                    _assert_results_identical(p, r)
            q.close()

    def test_phewas_and_range_phewas_observed_only_and_eaf(self, completed_store):
        """Forcing one observed row to read as imputed makes observed_only drop
        it from both hit paths, and that row's EAF resolves to the LD panel's
        frequency (reference EAF on an imputed cell of a source that reported
        no frequencies; ADR 0036). The shared decode must apply the filter and
        the status/EAF decode identically in both methods."""
        q = query_store(completed_store)
        analyses = q.analyses_table()
        by_id = {row["analysis_id"]: index for index, row in analyses.items()}
        ai = by_id["ENSG00000000001::Blood"]
        rs1001_index, rs1001 = next(
            (index, v) for index, v in q.variants_table().items() if v["rsid"] == "rs1001"
        )
        before = q.phewas(rs1001["alid"])
        assert len(before["z"]) == 2, "rs1001 must hit both analyses in the completed fixture"
        assert set(before["association_status"].tolist()) == {"observed", "missing"}
        assert sum(np.isfinite(before["z"])) == 1, "fixture must leave one observed row to force"
        q.close()

        _force_imputed_row(completed_store, ai, rs1001_index)
        q = query_store(completed_store)
        statuses = q.phewas(rs1001["alid"])["association_status"].tolist()
        assert statuses.count("imputed") == 1, "forced row must read imputed on the shared decode"
        assert statuses.count("missing") == 1
        for observed_only in (False, True):
            p = q.phewas(rs1001["alid"], observed_only=observed_only)
            r = q.range_phewas(
                rs1001["chromosome"],
                int(rs1001["position"]),
                int(rs1001["position"]),
                observed_only=observed_only,
            )
            _assert_results_identical(p, r)

        forced = q.phewas(rs1001["alid"])
        imp_row = int(np.where(np.asarray(forced["association_status"]) == "imputed")[0][0])
        np.testing.assert_allclose(forced["eaf"][imp_row], [0.3], rtol=1e-6)
        others = np.delete(forced["eaf"], imp_row)
        assert np.all(np.isnan(others)), "observed/missing rows must stay all-NaN on this store"

        filtered = q.phewas(rs1001["alid"], observed_only=True)
        assert len(filtered["z"]) == 1
        assert filtered["association_status"].tolist() == ["missing"]
        q.close()

    def test_phewas_and_range_phewas_empty_hits(self, observed_store):
        """Absence and zero are different (CONTRIBUTING): a variant no store
        holds, a chromosome with no variants, and a gap between real variants
        all come back as the same six empty parallel arrays -- never a
        defaulted row, never fewer keys."""
        q = query_store(observed_store)
        empties = [
            q.phewas("rs-does-not-exist"),
            q.range_phewas("2", 1, 5_000_000),
            q.range_phewas("1", 1_030_000, 1_070_000),
        ]
        for result in empties:
            assert tuple(result) == _RESULT_KEYS
            assert len(result["variant_index"]) == 0
            assert result["variant_index"].dtype == np.dtype("int32")
            assert result["analysis_index"].dtype == np.dtype("int32")
            for name in ("z", "se", "eaf"):
                assert result[name].dtype == np.dtype("float32")
            assert result["association_status"].dtype == np.dtype(object)
        q.close()


# Panel SNPs for the gene-target-less fixture: six in one chr1 block, of which
# the store observes five. Enough observed points for `poly_rescale` to fit
# (`min_observed_points()` == 4), and one panel-only variant to prove the block
# was enumerated.
_RICH_PANEL_SNPS = [
    ("1:900000:A:G", 0.35, 900_000),
    ("1:950000:A:C", 0.32, 950_000),
    ("1:1000000:A:G", 0.30, 1_000_000),
    ("1:1050500:C:T", 0.40, 1_050_500),   # panel-only: never observed by the store
    ("1:1100000:C:T", 0.45, 1_100_000),
    ("1:1150000:A:G", 0.28, 1_150_000),
]
_RICH_OBSERVED = [snp for snp in _RICH_PANEL_SNPS if snp[0] != "1:1050500:C:T"]


def _make_rich_ld_panel(tmp_path: Path) -> Path:
    """One chr1 block over `_RICH_PANEL_SNPS`, in the panel's native id form."""
    panel_dir = tmp_path / "rich_panel" / "EUR" / "1"
    panel_dir.mkdir(parents=True)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    for alid, eaf, _bp in _RICH_PANEL_SNPS:
        chrom, pos, a1, a2 = alid.split(":")
        lines.append(f"{chrom}\t{chrom}:{pos}_{a1}_{a2}\t{a2}\t{a1}\t{eaf}\t{pos}")
    (panel_dir / "900000-1300000.tsv").write_text("\n".join(lines) + "\n")

    n = len(_RICH_PANEL_SNPS)
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n))
    ld = A @ A.T + np.eye(n) * n * 0.1
    write_gzipped_matrix(panel_dir / "900000-1300000.unphased.vcor1.gz", ld)
    return tmp_path / "rich_panel"


def _make_rich_besd_fixture(tmp_path: Path) -> Path:
    """One probe observing five of the block's six panel SNPs."""
    fixture = tmp_path / "rich_fixture"
    fixture.mkdir()
    snps = []
    for alid, _eaf, bp in _RICH_OBSERVED:
        chrom, pos, a1, a2 = alid.split(":")
        snps.append({"chr": chrom, "snp_id": f"rs{pos}", "bp": bp, "a1": a1, "a2": a2})
    probes = [{"chr": "1", "probe_id": "ENSG00000000001", "bp": 1_050_000, "gene": "GENE1"}]
    # Distinct effect sizes: `elastic_net_impute` refuses a block whose observed
    # z-scores are all identical.
    assocs = [[(i, 0.1 * (i + 1), 0.02) for i in range(len(snps))]]
    _write_esi(fixture / "test.esi", snps)
    _write_epi(fixture / "test.epi", probes)
    _write_besd_sparse_3f(fixture / "test.besd", len(probes), assocs)
    return fixture / "test"


class TestGeneTargetLessAnalyses:
    """Issue #102: a Store Family with no single encoding gene per Analysis
    (small-molecule metabolomics, say) has no `trait_chr`/`trait_bp` at all --
    by design, and documented as such in the registry's schema. Block
    enumeration was scoped entirely to a cis window around that position, so
    for those families Reference Completion was a **complete no-op**: 0 blocks
    enumerated, 0 new panel variants, 0 imputed, and a release stamped
    `reference_completed` whose associations are byte-identical to its
    observed-only source.

    Issue #430 then found the rule #102 chose, any block holding four of the
    Analysis's observations, completing a QC panel's every block. Such an
    Analysis is now completed inside the significant regions its build's region
    table records (`test_ragged_completion_regions.py`); these tests keep #102's
    question, whether the block is reached at all, asked of that rule.

    These tests assert on **block enumeration** -- did the store gain the
    panel-only variants of a block it should have completed -- rather than on
    imputed counts, because whether `ElasticNetCV` converges on a fixture this
    small is not deterministic (`test_dense_completion.py` notes the same
    fragility).
    """

    #: In the fixture's panel block and never observed by the store, so it can
    #: only reach the completed store if that block was enumerated.
    PANEL_ONLY_ALID = "1:1050500:C:T"

    @pytest.fixture
    def rich_observed_store(self, tmp_path):
        prefix = _make_rich_besd_fixture(tmp_path)
        out = tmp_path / "rich_obs.opengwasdb"
        build_ragged_from_besd(
            prefix, out, store_id="test", release_id="obs-v1", tissue="Blood",
            association_coverage="cis_and_signals",
        )
        return out

    @pytest.fixture
    def rich_panel(self, tmp_path):
        return _make_rich_ld_panel(tmp_path)

    @staticmethod
    def _drop_trait_positions(store: Path) -> None:
        """Blank `trait_chr`/`trait_bp` and nothing else, so the only
        difference from a store that does get completed is the one thing this
        issue is about."""
        from opengwasdb.model.analyses import write_analyses
        from opengwasdb.store_reader.analyses import read_analyses

        table = read_analyses(store / "analyses.tsv")
        rows = [{**row, "trait_chr": "", "trait_bp": ""} for row in table.rows]
        write_analyses(
            store / "analyses.tsv", type(table)(fieldnames=table.fieldnames, rows=tuple(rows))
        )

    @staticmethod
    def _alids(store: Path) -> set[str]:
        from opengwasdb.variants.axis import VariantAxis

        axis = VariantAxis(store)
        try:
            return {v.alid for v in axis.all()}
        finally:
            axis.close()

    def test_the_fixture_is_meaningful_before_anything_is_asserted_about_it(
        self, rich_observed_store, rich_panel
    ):
        """The Analysis must observe enough of the block to be imputable at
        all (`min_observed_points()`), and the panel-only variant must be
        absent from the source -- or the assertions below prove nothing."""
        from opengwasdb.completion.impute import min_observed_points

        observed = self._alids(rich_observed_store)
        assert self.PANEL_ONLY_ALID not in observed
        panel_alids = {alid for alid, _eaf, _bp in _RICH_PANEL_SNPS}
        assert len(observed & panel_alids) >= min_observed_points()
        assert "1:1050500_C_T" in (
            rich_panel / "EUR" / "1" / "900000-1300000.tsv"
        ).read_text()

    def test_an_analysis_with_a_trait_position_still_uses_its_cis_window(
        self, tmp_path, rich_observed_store, rich_panel
    ):
        """The unchanged path, asserted so the new one cannot be mistaken for
        it."""
        dst = tmp_path / "with_positions.opengwasdb"
        complete_ragged_store(
            with_regions(rich_observed_store, NO_SIGNIFICANT_REGIONS),
            dst,
            PanelSource(rich_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0),
            cis_window_bp=500_000,
        )
        assert self.PANEL_ONLY_ALID in self._alids(dst)

    def test_an_analysis_with_no_trait_position_is_completed_in_its_significant_region(
        self, tmp_path, rich_observed_store, rich_panel
    ):
        self._drop_trait_positions(rich_observed_store)
        dst = tmp_path / "no_positions.opengwasdb"

        with_regions(rich_observed_store, every_analysis(
            rich_observed_store, "significant_trans", "1", 900_000, 1_150_000
        ))
        complete_ragged_store(
            rich_observed_store, dst, PanelSource(rich_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0), cis_window_bp=500_000,
        )

        assert self.PANEL_ONLY_ALID in self._alids(dst), (
            "no LD block was enumerated for a gene-target-less Analysis: reference "
            "completion did nothing but relabel the store"
        )

    def test_an_analysis_whose_region_touches_no_block_is_left_alone(
        self, tmp_path, rich_observed_store
    ):
        """The pass-through path still exists: a region the panel has no block
        under completes nothing. It is not refused, since a panel gap is real,
        and it is not silent: the result names it (issue #430)."""
        import csv

        self._drop_trait_positions(rich_observed_store)
        empty_panel = tmp_path / "empty_panel"
        (empty_panel / "EUR" / "22").mkdir(parents=True)
        dst = tmp_path / "no_blocks.opengwasdb"
        with_regions(rich_observed_store, every_analysis(
            rich_observed_store, "significant_trans", "1", 900_000, 1_150_000
        ))
        with open(rich_observed_store / "regions.tsv", encoding="utf-8") as fh:
            region_ids = tuple(row["region_id"] for row in csv.DictReader(fh, delimiter="\t"))
        assert len(region_ids) == 1, "the fixture must hold a region for the panel to miss"

        result = complete_ragged_store(
            rich_observed_store, dst, PanelSource(empty_panel, ancestry="EUR"),
            CompletionOptions(min_cor=0.0), cis_window_bp=500_000,
        )

        assert result.n_imputed == 0
        assert self._alids(dst) == self._alids(rich_observed_store)
        assert result.regions_without_block == region_ids


class TestRaggedLookupSeam:
    """`RaggedStoreQuery.lookup` must agree row-for-row with the per-Analysis
    projection (`analysis`) restricted to the wanted variants — same decode,
    same order, same statuses — for identifiers, Analyses, imputed/missing
    rows, and duplicate requested Analysis IDs."""

    def _wanted(self, q, identifiers: list[str]) -> np.ndarray:
        """The store-local variant indices the identifiers resolve to."""
        return np.unique(
            np.concatenate([q.phewas(identifier)["variant_index"] for identifier in identifiers])
        ).astype("int32")

    def test_lookup_matches_filtered_analysis_results(self, completed_store):
        q = query_store(completed_store)
        identifiers = ["rs1001", "rs1002"]
        analysis_ids = ["ENSG00000000001::Blood", "ENSG00000000002::Blood"]
        wanted = self._wanted(q, identifiers)
        result = q.lookup(identifiers, analysis_ids)

        parts = []
        for aid in analysis_ids:
            part = q.analysis(aid)
            keep = np.isin(part["variant_index"], wanted)
            parts.append({name: part[name][keep] for name in part})
        expected = {name: np.concatenate([p[name] for p in parts]) for name in _RESULT_KEYS}
        for name in _RESULT_KEYS:
            np.testing.assert_array_equal(result[name], expected[name])
        q.close()

    def test_lookup_unknown_identifiers_and_analysis_ids(self, completed_store):
        q = query_store(completed_store)
        assert len(q.lookup(["rs999999"], ["ENSG00000000001::Blood"])["z"]) == 0
        # An unknown Analysis is refused, never an empty answer (#474).
        for identifiers in (["rs1001"], ["rs1001", "rs1002"], []):
            with pytest.raises(UnknownAnalysisError, match="ENSG00000000099::Blood"):
                q.lookup(identifiers, ["ENSG00000000099::Blood"])
        empty = q.lookup([], ["ENSG00000000001::Blood"])
        assert tuple(empty) == _RESULT_KEYS
        assert len(empty["z"]) == 0
        q.close()

    def test_lookup_observed_only_and_duplicate_analysis_ids(self, completed_store):
        q = query_store(completed_store)
        duplicated = q.lookup(
            ["rs1001", "rs1002"], ["ENSG00000000001::Blood", "ENSG00000000001::Blood"]
        )
        single = q.lookup(["rs1001", "rs1002"], ["ENSG00000000001::Blood"])
        assert len(duplicated["z"]) == 2 * len(single["z"])
        np.testing.assert_array_equal(
            duplicated["analysis_index"], np.concatenate([single["analysis_index"]] * 2)
        )

        obs = q.lookup(
            ["rs1001", "rs1002"], ["ENSG00000000001::Blood"], observed_only=True
        )
        assert set(obs["association_status"].tolist()) <= {"observed", "missing"}
        # observed_only must equal analysis(observed_only) restricted
        restricted = q.analysis("ENSG00000000001::Blood", observed_only=True)
        keep = np.isin(restricted["variant_index"], self._wanted(q, ["rs1001", "rs1002"]))
        for name in ("variant_index", "analysis_index", "z", "se", "eaf", "association_status"):
            np.testing.assert_array_equal(obs[name], restricted[name][keep])
        q.close()

    def test_lookup_row_order_and_key_shape(self, observed_store):
        q = query_store(observed_store)
        result = q.lookup(
            ["rs1001", "rs1002"], ["ENSG00000000001::Blood", "ENSG00000000002::Blood"]
        )
        assert tuple(result) == _RESULT_KEYS
        # analysis 0 holds rs1001+rs1002, analysis 1 holds rs1002: analysis-major order
        np.testing.assert_array_equal(result["variant_index"], [0, 1, 1])
        np.testing.assert_array_equal(result["analysis_index"], [0, 0, 1])
        for name in ("variant_index", "analysis_index"):
            assert result[name].dtype.kind == "i"
        for name in ("z", "se", "eaf"):
            assert result[name].dtype.kind == "f"
        q.close()


class TestObservedDuplicates:
    """D5 in Reference Completion (issue #357): a source Store's repeated
    (variant, Analysis) and a variant two LD blocks fill are resolved by
    Association Admission's duplicate rule, where a map used to keep the last.
    Rows that agree collapse to the first; rows that disagree are all dropped."""

    _ALIDS = ["1:100:A:G", "1:200:C:T", "1:300:A:C"]

    @staticmethod
    def _observed():
        from opengwasdb.store_reader.associations import Associations

        # Variant 0 twice, agreeing on z and SE but not on EAF; variant 1
        # twice, disagreeing; variant 2 once.
        return Associations.from_decoded(
            variant_index=np.array([0, 1, 0, 1, 2], dtype=np.int32),
            analysis_index=0,
            z=np.array([1.0, 2.0, 1.0, 3.0, 4.0], dtype=np.float32),
            se=np.array([0.25, 0.5, 0.25, 0.5, 0.125], dtype=np.float32),
            eaf=np.array([0.25, 0.5, 0.75, 0.5, 0.5], dtype=np.float32),
        )

    def test_the_block_reader_s_maps_hold_each_variant_by_the_rule(self):
        from opengwasdb.layouts.ragged.complete import _observed_alid_maps

        maps = _observed_alid_maps(self._observed(), self._ALIDS)

        assert maps.z_by_alid == {"1:100:A:G": 1.0, "1:300:A:C": 4.0}
        assert maps.eaf_by_alid == {"1:100:A:G": 0.25, "1:300:A:C": 0.5}

    def test_an_analysis_no_block_touches_passes_through_each_variant_once(self, caplog):
        from types import SimpleNamespace

        from opengwasdb.layouts.ragged.complete import _completed_analysis

        completed = _completed_analysis(
            0,
            source=SimpleNamespace(read=lambda cells, expect_spaces: self._observed(), spaces=None),
            src_alids=self._ALIDS,
            axis=_axis(self._ALIDS),
            reference=[],
            fills=_fills([]),
        )

        assert completed.vi.tolist() == [0, 2]
        assert completed.z.tolist() == [1.0, 4.0]
        assert completed.eaf.tolist() == [0.25, 0.5]
        assert "2 observed row(s) at 1 variant(s) disagree" in caplog.text

    def test_fills_two_blocks_disagree_on_are_dropped(self):
        completed = _completed_from_fills(
            self._ALIDS[:2],
            {z: [("1:100:A:G", 1.0, 0.25), ("1:200:C:T", z, 0.5)] for z in (1.5, 2.5)},
        )

        assert completed.vi.tolist() == [0, 1]
        assert (completed.z[0], completed.se[0], completed.imp[0]) == (1.0, 0.25, 1)
        assert np.isnan(completed.z[1]) and completed.imp[1] == 0
        assert (completed.n_imputed, completed.n_missing) == (1, 1)


def test_a_half_missing_source_cell_is_refused_even_where_no_block_completes(observed_store):
    """D1 (issue #357): spec §15 forbids a cell with one of z and SE missing.
    An Analysis no completable block touches is carried through as it stands,
    so its half-missing cell is refused rather than written: the Association
    Reader the source is read through refuses it."""
    from opengwasdb.layouts.ragged.complete import _completed_analysis
    from opengwasdb.store_reader.associations import CsrReader, InvalidAssociations
    from opengwasdb.store_reader.manifest import StoreManifest
    from opengwasdb.variants.axis import VariantAxis

    assert StoreManifest.load(observed_store).encoding.se.kind == "float16"
    ragged = zarr.open_group(observed_store / RAGGED_ZARR_PATH, mode="r+")
    start, stop = (int(x) for x in np.asarray(ragged["offsets"][0:2]))
    assert stop > start and np.isfinite(float(ragged["se"][start])), "a present cell to break"
    ragged["se"][start] = np.float16(np.nan)
    alids = [v.alid for v in VariantAxis(observed_store).all()]

    with pytest.raises(InvalidAssociations, match=r"partial 1"):
        _completed_analysis(
            0,
            source=CsrReader.open(observed_store),
            src_alids=alids,
            axis=_axis(alids),
            reference=[],
            fills=_fills([]),
        )


#: Six variants, each reached by two rows that disagree on z.
_SIX = [f"1:{100 * (i + 1)}:A:G" for i in range(6)]


def test_a_block_cedes_its_end_only_for_an_analysis_completed_against_the_next():
    """Blocks are half-open (ADR 0072): the block that starts at a shared
    endpoint owns it for an Analysis completed against both blocks. One
    completed against the ending block alone has no block after it there, so
    that block keeps its end, as a chromosome's last block does."""
    from opengwasdb.completion.ld_panel import SharedEndpoint
    from opengwasdb.layouts.ragged.complete import _BlockPlan

    endpoint = frozenset({"1:200:A:G"})
    plan = _BlockPlan(
        source=None,
        state=None,
        regions={},
        analysis_to_blocks={0: ["1/100-200", "1/200-300"], 1: ["1/100-200"]},
        block_to_tsv={},
        block_to_analyses={"1/100-200": [0, 1], "1/200-300": [0]},
        block_chromosome={},
        block_canonical_alids={},
        block_positions={},
        new_alids=set(),
        panel_placement={},
        endpoints={"1/100-200": SharedEndpoint("1/200-300", endpoint)},
    )

    assert plan.ceded("1/100-200") == {0: endpoint}
    assert plan.ceded("1/200-300") == {}


def _logged_drops(caplog) -> list[tuple[str, str]]:
    """Each row completion logged as dropped: its variant and the reason."""
    drops = []
    for record in caplog.records:
        message = record.getMessage()
        if ": dropped " in message:
            alid = message.split(": dropped ", 1)[1].split(" (", 1)[0].split()[-1]
            drops.append((alid, message.rsplit(": ", 1)[1]))
    return drops


def _axis(alids: list[str]):
    """A merged axis holding exactly `alids`, each source row its own row."""
    from opengwasdb.layouts.ragged.complete import _MergedAxis
    from opengwasdb.variants import CanonicalVariant

    fields = [alid.split(":") for alid in alids]
    variants = [CanonicalVariant(chrom, int(pos), a1, a2) for chrom, pos, a1, a2 in fields]
    return _MergedAxis(
        variants=variants,
        new_variants=[],
        new_alid_to_idx={alid: i for i, alid in enumerate(alids)},
        src_idx_remap=np.arange(len(alids)),
    )


def _fills(rows: list[tuple[int, float, float]]) -> np.ndarray:
    """Analysis 0's fill records, as a batch's fill shard gives them."""
    from opengwasdb.completion.fill_shards import FILL_RECORD_DTYPE

    records = np.zeros(len(rows), dtype=FILL_RECORD_DTYPE)
    for i, (row, z, se) in enumerate(rows):
        records[i] = (row, 0, z, se)
    return records


def _completed_from_fills(alids: list[str], blocks: dict[float, list[tuple[str, float, float]]]):
    """Analysis 0, observing nothing and completed against `alids`, given one
    block's ``(alid, z, se)`` fills per entry, in block order."""
    from types import SimpleNamespace

    from opengwasdb.layouts.ragged.complete import _completed_analysis
    from opengwasdb.store_reader.associations import Associations

    nothing = Associations.from_decoded(
        variant_index=np.empty(0, dtype=np.int32),
        analysis_index=0,
        z=np.empty(0, dtype=np.float32),
        se=np.empty(0, dtype=np.float32),
        eaf=np.empty(0, dtype=np.float32),
    )
    row = {alid: i for i, alid in enumerate(alids)}
    return _completed_analysis(
        0,
        source=SimpleNamespace(read=lambda cells, expect_spaces: nothing, spaces=None),
        src_alids=[],
        axis=_axis(alids),
        reference=[np.arange(len(alids))],
        fills=_fills([(row[a], z, se) for fills in blocks.values() for a, z, se in fills]),
    )


def test_every_fill_completion_drops_is_logged(caplog):
    """D8 (issue #357): a row dropped for a reason other than a declared filter
    is logged, every one, where completion logs its drops. Six variants two LD
    blocks fill differently drop twelve fills, and the log names all twelve."""
    completed = _completed_from_fills(
        _SIX, {z: [(alid, z, 0.5) for alid in _SIX] for z in (1.5, 2.5)}
    )

    assert completed.n_imputed == 0 and completed.n_missing == 6
    assert np.isnan(completed.z).all()
    assert sorted(_logged_drops(caplog)) == sorted(
        (alid, "duplicate_conflicting") for alid in _SIX * 2
    )


def test_every_observed_row_completion_drops_is_logged(caplog):
    """The same for a source Store's observed rows: twelve rows at six
    variants that disagree are all named, not a sample of them."""
    from types import SimpleNamespace

    from opengwasdb.layouts.ragged.complete import _completed_analysis
    from opengwasdb.store_reader.associations import Associations

    observed = Associations.from_decoded(
        variant_index=np.tile(np.arange(6, dtype=np.int32), 2),
        analysis_index=0,
        z=np.repeat(np.array([1.0, 2.0], dtype=np.float32), 6),
        se=np.full(12, 0.25, dtype=np.float32),
        eaf=np.full(12, 0.5, dtype=np.float32),
    )

    completed = _completed_analysis(
        0,
        source=SimpleNamespace(read=lambda cells, expect_spaces: observed, spaces=None),
        src_alids=_SIX,
        axis=_axis(_SIX),
        reference=[],
        fills=_fills([]),
    )

    assert completed.vi.tolist() == []
    assert sorted(_logged_drops(caplog)) == sorted(
        (alid, "duplicate_conflicting") for alid in _SIX * 2
    )


def test_a_carried_analysis_is_written_in_the_completed_axis_order(tmp_path):
    """Issue #424: an Analysis completion carries through unchanged is remapped
    onto the completed axis, whose order at one position can differ from its
    source's. `build_ragged_from_ssf` keeps two variants at one position in the
    order its file gave them; the completed axis orders them by allele. The
    remapped rows were written unsorted -- 265 descending pairs in 176 of
    OGS-00006's Analyses, a release `validate` refuses (spec §11) and whose
    variant-side lookups binary-search to a wrong row (#252). Each Analysis's
    segment is now written in variant order, the rows unchanged."""
    from contextlib import closing

    from opengwasdb.validation.rules.sequence import segment_order_errors
    from opengwasdb.variants.axis import VariantAxis
    from tests.ssf_builds import build_ragged_from_ssf

    filtered = tmp_path / "filtered"
    filtered.mkdir()
    rows = [(1_000_000, "C", "T", 2.0), (1_000_000, "A", "C", -3.0), (1_100_000, "A", "G", 1.0)]
    _write_ssf_filtered(filtered / "t.tsv.gz", [
        {"chromosome": "1", "base_pair_location": bp, "effect_allele": ea, "other_allele": oa,
         "beta": z * 0.1, "standard_error": 0.1, "rsid": f"rs{i}"}
        for i, (bp, ea, oa, z) in enumerate(rows)
    ])
    manifest = tmp_path / "manifest.tsv"
    _write_ssf_manifest(manifest, [
        {"analysis_index": 0, "analysis_id": "t", "trait_id": "T", "trait_chr": "1",
         "trait_bp": 1_050_000, "n": 1000, "mhc": "FALSE", "filtered_file": "t.tsv.gz",
         "source_genome_build": "GRCh38"},
    ])
    observed = tmp_path / "obs.opengwasdb"
    build_ragged_from_ssf(
        manifest, filtered, observed, store_id="t", release_id="obs",
        association_coverage="cis",
    )
    with closing(VariantAxis(observed)) as axis:
        source_order = [v.alid for v in axis.all()]
    assert source_order[:2] == ["1:1000000:C:T", "1:1000000:A:C"], "fixture: file order kept"
    completed = tmp_path / "comp.opengwasdb"

    complete_ragged_store(
        observed,
        completed,
        PanelSource(_make_ld_panel(tmp_path, "1", 900_000, 1_300_000), ancestry="EUR"),
        CompletionOptions(release_id="comp"),
        cis_window_bp=500_000,
        impute_analysis_ids=set(),
    )

    ragged = zarr.open_group(str(completed / RAGGED_ZARR_PATH), mode="r")
    offsets = ragged["offsets"][:]
    errors: list[str] = []
    segment_order_errors(ragged, offsets, int(offsets[-1]), errors, "data.zarr/ragged")
    assert errors == []
    with closing(VariantAxis(completed)) as axis:
        alids = [
            axis.by_index(int(v), expect_space=axis.index_space).alid
            for v in stored_rows(completed, 0).variant_index
        ]
    assert alids == ["1:1000000:A:C", "1:1000000:C:T", "1:1100000:A:G"]
    np.testing.assert_allclose(stored_rows(completed, 0).z, [-3.0, 2.0, 1.0], atol=1e-3)


#: What 1ab2b09 wrote for `test_a_stored_missing_observed_row_is_never_filled`.
_STORED_MISSING_TOTALS = {"n_imputed": 10, "n_missing": 2}


def test_a_stored_missing_observed_row_is_never_filled(tmp_path):
    """Issue #424: a source Analysis may hold a row whose z and SE are both
    missing, which the Association Reader returns as a missing association.
    Completion's block reader sees that position unobserved, so a block fills
    it; but the row is the source's, and completion carries every source row
    as it stands (ADR 0036). It stays missing, counted neither imputed nor
    missing, as 1ab2b09 kept it; the totals are 1ab2b09's."""
    from contextlib import closing

    from test_ragged_residual_completion import build_residual_ssf_source, write_eaf_carrying_panel

    from opengwasdb.store_reader.encoding.plan import EAF_ABSENT, SE_MISSING, Z_MISSING
    from opengwasdb.variants.axis import VariantAxis

    observed, _ = build_residual_ssf_source(tmp_path / "source")
    ragged = zarr.open_group(str(observed / RAGGED_ZARR_PATH), mode="r+")
    with closing(VariantAxis(observed)) as axis:
        row = axis.by_identifier("1:1030000:A:G").variant_index  # source row 30, in the block
    start, stop = (int(x) for x in ragged["offsets"][1:3])
    at = start + int(np.flatnonzero(ragged["variant_index"][start:stop] == row)[0])
    ragged["z"][at], ragged["se"][at], ragged["eaf"][at] = Z_MISSING, SE_MISSING, EAF_ABSENT
    held = stored_rows(observed, 1)
    assert np.isnan(held.z[held.variant_index == row]).all(), "fixture: a stored missing row"
    completed = tmp_path / "comp.opengwasdb"

    result = complete_ragged_store(
        observed,
        completed,
        PanelSource(write_eaf_carrying_panel(tmp_path / "ld_panel"), ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp"),
        cis_window_bp=1_000_000,
    )

    with closing(VariantAxis(completed)) as axis:
        out_row = axis.by_identifier("1:1030000:A:G").variant_index
    rows = stored_rows(completed, 1)
    at_row = rows.variant_index == out_row
    assert at_row.sum() == 1 and np.isnan(rows.z[at_row]).all() and np.isnan(rows.se[at_row]).all()
    group = zarr.open_group(str(completed / RAGGED_ZARR_PATH), mode="r")
    first = int(group["offsets"][1]) + int(np.flatnonzero(at_row)[0])
    assert group["imputed"][first] == 0
    assert {"n_imputed": result.n_imputed, "n_missing": result.n_missing} == (
        _STORED_MISSING_TOTALS
    )
    # The block attempted the stored missing row and its fill was superseded by the source's
    # row (ADR 0036): the quality row counts the attempt, one more than the rows held imputed,
    # which `completion.quality_counts` bounds by the missing rows held and the totals judge
    # exactly (#362).
    from completion_counts import quality_counts

    (attempts,) = [counts for (analysis, _block), counts in quality_counts(completed).items()
                   if analysis == 1]
    imputed = group["imputed"][int(group["offsets"][1]) : int(group["offsets"][2])]
    imputed_held = int((imputed == 1).sum())
    assert attempts[0] == imputed_held + 1  # fixture: the superseded fill, the 8 against 7
    rules = {"completion.quality_counts", "completion.imputed_total", "completion.missing_total"}
    result = validate_store(completed, rules=rules)
    assert result.failed() == set(), result.errors



def _record(store: Path) -> dict:
    return open_store(store).manifest.provenance["completion"]


class TestLdPanelIdentity(checks.PanelIdentityTests):
    """A completion records the panel it read, not a constant (#327)."""

    @pytest.fixture
    def ways(self, observed_store, monkeypatch):
        """The three callables `panel_identity_checks` runs a Ragged completion through."""
        from opengwasdb.layouts.ragged import complete as ragged_module
        from opengwasdb.layouts.ragged.complete import resume_ragged_completion

        def complete(dst, panel, name=None):
            return complete_ragged_store(
                observed_store, dst, PanelSource(panel, ancestry="EUR", name=name),
                CompletionOptions(min_cor=0.0), cis_window_bp=500_000,
            ).output_path

        interrupt = checks.interrupting(complete, ragged_module, monkeypatch)
        return complete, interrupt, resume_ragged_completion

    def test_the_cli_names_the_panel_and_refuses_a_blank_name(
        self, tmp_path, observed_store, ld_panel
    ):
        from typer.testing import CliRunner

        from opengwasdb.cli.main import app

        argv = [
            "complete-ragged", str(observed_store), str(tmp_path / "cli.opengwasdb"),
            "--ld-panel", str(ld_panel), "--min-cor", "0.0", "--cis-window-bp", "500000",
        ]
        blank = CliRunner().invoke(app, [*argv, "--ld-panel-id", ""])
        assert blank.exit_code != 0 and "empty" in blank.output
        named = CliRunner().invoke(app, [*argv, "--ld-panel-id", "cli-named"])
        assert named.exit_code == 0, named.output
        assert _record(tmp_path / "cli.opengwasdb")["ld_panel_id"] == "cli-named"
