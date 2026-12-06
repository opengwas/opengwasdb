"""Integration tests for ragged reference completion (issues 039-042)."""

from __future__ import annotations

import gzip
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
import zarr
from ld_blocks import write_gzipped_matrix
from region_tables import every_analysis, with_regions
from stored_rows import stored_rows

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.layouts.ragged.complete import complete_ragged_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.csr import RAGGED_ZARR_PATH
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


    def test_completion_quality_table_exists(self, completed_store):
        import sqlite3
        conn = sqlite3.connect(str(completed_store / "index.sqlite"))
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        assert "completion_quality" in tables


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


class TestParallelAndResume:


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
        records[i] = (row, 0, z, se, 203)
    return records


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


