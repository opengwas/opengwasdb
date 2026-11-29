"""Integration test for ragged BESD builder (issue 036)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from besd_fixtures import write_besd_sparse_3f, write_epi, write_esi
from cli_output import normalize_cli_output
from liftover_fixtures import (
    STRAND_CHAIN_SIZE,
    write_collision_chain,
    write_cross_chromosome_chain,
    write_two_strand_chain,
)
from sd_scaling import require_not_rescaling, require_rescaling
from stored_rows import stored_rows

from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import UnknownAnalysisError
from opengwasdb.store_reader.associations import Cells, CsrReader
from opengwasdb.store_reader.csr import RaggedCSRReader

# ── Synthetic BESD fixture ────────────────────────────────────────────────────

def _make_besd_fixture(tmp_path: Path) -> Path:
    """Create a 3-probe synthetic BESD dataset in tmp_path/fixture/."""
    fixture = tmp_path / "fixture"
    fixture.mkdir()

    snps = [
        {"chr": "1", "snp_id": "rs1001", "bp": 1_000_000, "a1": "A", "a2": "G"},
        {"chr": "1", "snp_id": "rs1002", "bp": 1_100_000, "a1": "C", "a2": "T"},
        {"chr": "1", "snp_id": "rs1003", "bp": 1_200_000, "a1": "A", "a2": "C"},
        {"chr": "2", "snp_id": "rs2001", "bp": 2_000_000, "a1": "G", "a2": "T"},
        {"chr": "2", "snp_id": "rs2002", "bp": 2_100_000, "a1": "A", "a2": "T"},
    ]
    probes = [
        {"chr": "1", "probe_id": "ENSG00000000001", "bp": 1_050_000, "gene": "GENE1"},
        {"chr": "1", "probe_id": "ENSG00000000002", "bp": 1_150_000, "gene": "GENE2"},
        {"chr": "2", "probe_id": "ENSG00000000003", "bp": 2_050_000, "gene": "GENE3"},
    ]
    # probe 0: SNPs 0,1 (rs1001, rs1002)
    # probe 1: SNP 2 (rs1003)
    # probe 2: SNPs 3,4 (rs2001, rs2002)
    probe_assocs = [
        [(0, 0.1, 0.02), (1, -0.2, 0.03)],
        [(2, 0.5, 0.05)],
        [(3, 0.3, 0.04), (4, -0.15, 0.025)],
    ]

    write_esi(fixture / "test.esi", snps)
    write_epi(fixture / "test.epi", probes)
    write_besd_sparse_3f(fixture / "test.besd", len(probes), probe_assocs)
    return fixture / "test"


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_build_creates_store_files(tmp_path):
    prefix = _make_besd_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"

    result = build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", tissue="Whole_Blood",
        association_coverage="cis_and_signals",
    )

    assert out.exists()
    assert (out / "manifest.json").exists()
    assert (out / "variants.tsv.gz").exists()
    assert (out / "analyses.tsv").exists()
    # traits.tsv.gz (issue 034) is retired (issue #69): a Trait's genomic
    # position lives in analyses.tsv's own trait_chr/trait_bp columns now,
    # not a second, independently-shaped tabix-indexed position file.
    assert not (out / "traits.tsv.gz").exists()
    assert not (out / "index.sqlite").exists()  # 0.3.0 Observed-Only (ADR 0102, #471)
    assert (out / "data.zarr" / "ragged").exists()

    assert result.n_variants == 5
    assert result.n_analyses == 3


def _build_store(tmp_path: Path, name: str = "out.opengwasdb") -> Path:
    """Build the fixture's Observed-Only store, stating what it retains.

    A BESD fixture is a cis-eQTL-style file set, so `cis_and_signals` is what
    these tests describe; a Ragged build has no default to fall back on
    (issue #298).
    """
    prefix = _make_besd_fixture(tmp_path)
    out = tmp_path / name
    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1",
        association_coverage="cis_and_signals",
    )
    return out


def test_manifest_primary_layout(tmp_path):
    import json
    prefix = _make_besd_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"
    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1",
        association_coverage="cis",
    )

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["primary_layout"] == "ragged"
    assert manifest["completion_state"] == "observed_only"
    assert manifest["reference_assembly"] == "GRCh38"
    assert manifest["association_coverage"] == "cis"


def test_besd_build_requires_an_association_coverage(tmp_path):
    """A Ragged Store can hold any of the four coverages, so the builder cannot
    choose one: the eQTLGen cis Stores that say `cis_and_signals` are what the
    layout default produced (issue #298)."""
    prefix = _make_besd_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"

    with pytest.raises(TypeError, match="association_coverage"):
        build_ragged_from_besd(
            prefix, out, store_id="test", release_id="v1"
        )

    assert not out.exists()


def test_cli_build_ragged_besd_refuses_to_guess_the_coverage(tmp_path):
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    prefix = _make_besd_fixture(tmp_path)
    out = tmp_path / "cli_out.opengwasdb"

    result = CliRunner().invoke(
        app,
        ["build-ragged-besd", str(prefix), str(out),
         "--admission-record", str(tmp_path / "admission"),
         "--store-id", "cli-test", "--release-id", "v1"],
    )

    assert result.exit_code != 0
    # Rich wraps and styles the missing-option error under CI's colour terminal.
    assert "--association-coverage" in normalize_cli_output(result.output)
    assert not out.exists()


def test_analyses_tsv_carries_probe_identities(tmp_path):
    from opengwasdb.store_reader.analyses import read_analyses

    prefix = _make_besd_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"
    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", tissue="Whole_Blood",
        association_coverage="cis_and_signals",
    )

    table = read_analyses(out / "analyses.tsv")
    assert len(table.rows) == 3
    gene_ontology_ids = {r["trait_ontology_id"] for r in table.rows}
    assert gene_ontology_ids == {
        "ENSEMBL:ENSG00000000001", "ENSEMBL:ENSG00000000002", "ENSEMBL:ENSG00000000003",
    }


def test_zarr_csr_associations(tmp_path):
    out = _build_store(tmp_path)

    csr = RaggedCSRReader(out)
    assert csr.n_analyses == 3
    assert csr.n_associations == 5  # 2 + 1 + 2

    # Probe 0 has 2 associations
    a0 = stored_rows(out, 0)
    assert len(a0.variant_index) == 2

    # Probe 1 has 1 association
    a1 = stored_rows(out, 1)
    assert len(a1.variant_index) == 1

    # Probe 2 has 2 associations
    a2 = stored_rows(out, 2)
    assert len(a2.variant_index) == 2


def test_z_scores_computed_correctly(tmp_path):
    out = _build_store(tmp_path)

    # Probe 1: single assoc beta=0.5, se=0.05 → z=10.0
    a1 = stored_rows(out, 1)
    assert len(a1.z) == 1
    assert abs(float(a1.z[0]) - 10.0) < 0.001  # fixed-point 1/1024 (ADR 0037)


def test_top_hit_index_built_inline(tmp_path):
    """build_ragged_from_besd auto-builds the top-hit index."""
    out = _build_store(tmp_path)

    root = open_store(out).arrays(mode="r")
    assert "top_hits" in root
    # At least one threshold group must exist
    assert len(list(root["top_hits"].keys())) > 0


def test_top_hit_index_schema(tmp_path):
    """Each threshold group has the expected arrays and attribute."""
    out = _build_store(tmp_path)
    build_ragged_top_hit_indexes(out)  # idempotent rebuild

    root = open_store(out).arrays(mode="r")
    for key in root["top_hits"]:
        group = root["top_hits"][key]
        for name in ("variant_index", "analysis_index", "z", "se"):
            assert name in group, f"missing {name} in {key}"
        for name in ("abs_z", "p_value"):  # dropped from 0.3.0 (ADR 0102, #471)
            assert name not in group, f"{name} in {key}"
        n = group["variant_index"].shape[0]
        for name in ("analysis_index", "z", "se"):
            assert group[name].shape[0] == n
        assert "threshold" in group.attrs


def test_top_hit_z_values_match_csr(tmp_path):
    """Top-hit z values round-trip through the stored CSR correctly."""
    out = _build_store(tmp_path)

    csr = RaggedCSRReader(out)
    root = open_store(out).arrays(mode="r")

    # Use the loosest threshold to get all 5 hits
    loosest_key = sorted(root["top_hits"].keys())[-1]
    group = root["top_hits"][loosest_key]
    vis = group["variant_index"][:].astype(int)
    ais = group["analysis_index"][:].astype(int)
    zs = group["z"][:].astype("float32")

    reader = CsrReader.open(out, requires_mask=False)
    whole = reader.inspect(Cells.analyses(0, csr.n_analyses), expect_spaces=reader.spaces)
    offsets, vi_all, z_all = csr.offsets, whole.variant_index, whole.z

    for vi, ai, z_hit in zip(vis, ais, zs, strict=True):
        start, end = int(offsets[ai]), int(offsets[ai + 1])
        pos = start + int(np.searchsorted(vi_all[start:end], vi))
        assert pos < end and int(vi_all[pos]) == vi
        assert np.isclose(float(z_all[pos]), float(z_hit), rtol=1e-2, atol=1e-2)


def test_top_hits_query_uses_index(tmp_path):
    """RaggedStoreQuery.top_hits reads from the precomputed index."""
    from opengwasdb.query import query_store
    out = _build_store(tmp_path)

    q = query_store(out)
    # Threshold 5e-4 should return all 5 associations (all have |z| > 3.48)
    result = q.top_hits(threshold=5e-4)
    assert len(result["z"]) == 5
    assert "variant_index" in result and "analysis_index" in result


def test_top_hits_query_selects_one_analysis_from_index(tmp_path):
    from opengwasdb.query import query_store

    out = _build_store(tmp_path)

    q = query_store(out)
    global_result = q.top_hits(threshold=5e-4)
    selected = q.top_hits(analysis_id="ENSG00000000001", threshold=5e-4, limit=1)

    assert selected["analysis_index"].tolist() == [0]
    assert selected["variant_index"].tolist() == global_result["variant_index"][:1].tolist()
    # an Analysis the release does not hold is refused, not answered with nothing (#483)
    with pytest.raises(UnknownAnalysisError, match="GCST-no-such"):
        q.top_hits(analysis_id="GCST-no-such", threshold=5e-4)


def test_validation_rejects_ragged_top_hit_offsets(tmp_path):
    from opengwasdb.validation import validate_store

    out = _build_store(tmp_path)
    root = open_store(out).arrays(mode="r+")
    offsets = root["top_hits/p_5e_04/analysis_offsets"][:]
    offsets[-1] -= 1
    root["top_hits/p_5e_04/analysis_offsets"][:] = offsets

    result = validate_store(out)
    assert not result.ok
    assert any("invalid analysis offsets" in error for error in result.errors)


def test_validation_checks_threshold_for_legacy_index_without_eaf(tmp_path):
    from opengwasdb.validation import validate_store

    prefix = _make_besd_fixture(tmp_path)
    out = tmp_path / "store.opengwasdb"
    build_ragged_from_besd(
        prefix, out, store_id="s", release_id="r", association_coverage="cis_and_signals",
    )
    root = open_store(out).arrays(mode="a")
    group = root["top_hits/p_5e_04"]
    assert "eaf" not in group
    group.attrs["threshold"] = 1e-20

    result = validate_store(out)
    assert not result.ok
    assert any("above threshold" in error for error in result.errors)


def test_analyses_tsv_has_no_sql_table_and_carries_molecular_columns(tmp_path):
    """Issue #69: analyses.tsv is the sole source of truth for Analytical
    Metadata; the store's index.sqlite carries no `analyses` table, and the
    molecular/context columns the BESD path already collects (gene, tissue,
    genomic position) are carried into the shared schema."""
    from opengwasdb.store_reader.analyses import read_analyses

    prefix = _make_besd_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"
    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", tissue="Blood",
        association_coverage="cis_and_signals",
    )

    # No index.sqlite at all, from 0.3.0 (ADR 0102, #471), so no table in one.
    assert not (out / "index.sqlite").exists()

    table = read_analyses(out / "analyses.tsv")
    rows = {r["analysis_id"]: r for r in table.rows}
    assert rows["ENSG00000000001::Blood"]["analysis_label"] == "GENE1"
    assert rows["ENSG00000000001::Blood"]["trait_ontology_id"] == "ENSEMBL:ENSG00000000001"
    assert rows["ENSG00000000001::Blood"]["trait_ontology_label"] == "Ensembl"
    assert rows["ENSG00000000001::Blood"]["tissue"] == "Blood"
    assert rows["ENSG00000000001::Blood"]["trait_chr"] == "1"
    assert rows["ENSG00000000001::Blood"]["trait_bp"] == "1050000"


def test_top_hit_counts_in_analyses_tsv_match_top_hit_index(tmp_path):
    """Issue #73: Ragged builds persist per-Analysis Top-Hit Counts in
    analyses.tsv, matching what the store's own top-hit index actually
    contains -- not zero, not stale."""
    from opengwasdb.store_reader.analyses import read_analyses
    from opengwasdb.top_hits import read_top_hit_counts

    out = _build_store(tmp_path)

    table = read_analyses(out / "analyses.tsv")
    rows = sorted(table.rows, key=lambda r: int(r["analysis_index"]))
    expected = read_top_hit_counts(out, len(rows))
    for column in ("n_hits_5e8", "n_hits_5e6", "n_hits_5e4"):
        assert [int(r[column]) for r in rows] == expected[column]
    # All 5 associations clear the loosest threshold (test_top_hits_query_uses_index).
    assert sum(int(r["n_hits_5e4"]) for r in rows) == 5


def test_analyses_table_groups_by_gene(tmp_path):
    """Issue #71/#81: a caller who used to group Ragged Analyses via the
    retired dual analysis_id-or-trait_id lookup can instead filter
    analyses_table() (the same shape Dense/Hybrid return) on
    trait_ontology_id (ADR 0035: gene identity travels via
    analysis_label/trait_ontology_id, not dedicated gene_id/gene_name
    columns)."""
    from opengwasdb.query import query_store

    out = _build_store(tmp_path)

    q = query_store(out)
    analyses = q.analyses_table()
    q.close()

    by_gene_ontology_id = {row["trait_ontology_id"]: idx for idx, row in analyses.items()}
    assert by_gene_ontology_id["ENSEMBL:ENSG00000000002"] is not None
    matched = [
        idx for idx, row in analyses.items()
        if row["trait_ontology_id"] == "ENSEMBL:ENSG00000000002"
    ]
    assert len(matched) == 1
    assert analyses[matched[0]]["analysis_id"] == "ENSG00000000002"


def test_range_by_analysis_matches_trait_position(tmp_path):
    """Issue #69/#71: genomic-range-by-Trait-position lookup keeps working
    after retiring both the SQL analyses table and the tabix-indexed
    traits.tsv.gz sidecar (issue #69: not a second, independently-shaped
    metadata file) -- analyses.tsv's own trait_chr/trait_bp columns are now
    the sole source of truth `range_by_analysis()` scans."""
    from opengwasdb.query import query_store

    out = _build_store(tmp_path)

    from opengwasdb.store_reader.analyses import read_analyses

    # Independent oracle: compute the expected analysis_index set by hand
    # from the same analyses.tsv rows the query facade reads, rather than
    # hardcoding the expected indices, so a filtering-logic bug in
    # range_by_analysis() (wrong comparison operator, wrong column) would
    # be caught even though both sides ultimately read the same file.
    table = read_analyses(out / "analyses.tsv")
    expected = {
        int(r["analysis_index"])
        for r in table.rows
        if r["trait_chr"] == "1" and 1_000_000 <= int(r["trait_bp"]) <= 1_200_000
    }
    assert expected == {0, 1}  # chr1 probes at 1_050_000/1_150_000; chr2 probe excluded

    q = query_store(out)
    result = q.range_by_analysis("1", 1_000_000, 1_200_000)
    q.close()

    assert set(result["analysis_index"].tolist()) == expected


def test_overwrite_flag(tmp_path):
    prefix = _make_besd_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"

    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", association_coverage="cis_and_signals",
    )
    with pytest.raises(FileExistsError):
        build_ragged_from_besd(
            prefix, out, store_id="test", release_id="v1", association_coverage="cis_and_signals",
        )

    # With overwrite=True should succeed
    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", overwrite=True,
        association_coverage="cis_and_signals",
    )
    assert out.exists()


def test_hg19_source_build_lifts_variant_coordinates(tmp_path):
    """The hg19 → hg38 liftover phase of build_ragged_from_besd runs before
    the variant axis is written: a variant stored under an hg19 source_build
    sits at its hg38 position, and its probe's associations still land.

    Positions are the known-good pair test_liftover.py locks (hg19
    1:100000 → hg38 1:100000 identity; hg19 1:1000000 → hg38 1:1064620), so
    the second ESI row proves a real translation happened — a build that
    silently skipped the lift would store it at 1:1000000 and fail here."""
    from opengwasdb.variants.legacy_table import iter_variant_records

    fixture = tmp_path / "fixture_hg19"
    fixture.mkdir()
    snps = [
        {"chr": "1", "snp_id": "rs1001", "bp": 100_000, "a1": "A", "a2": "G"},
        {"chr": "1", "snp_id": "rs1002", "bp": 1_000_000, "a1": "C", "a2": "T"},
    ]
    probes = [
        # hg19 1:500000 is in a gap; since #433 a probe that cannot lift is refused.
        {"chr": "1", "probe_id": "ENSG00000000001", "bp": 100_000, "gene": "GENE1"}
    ]
    # Both ESI rows lift to distinct hg38 positions (100000 vs 1064620); the
    # fixture must span a real translation or the assertion proves nothing.
    assert snps[1]["bp"] != 1_064_620
    write_esi(fixture / "test.esi", snps)
    write_epi(fixture / "test.epi", probes)
    write_besd_sparse_3f(fixture / "test.besd", len(probes), [[(0, 0.1, 0.02), (1, -0.2, 0.03)]])

    result = build_ragged_from_besd(
        fixture / "test", tmp_path / "out.opengwasdb", store_id="test", release_id="v1",
        source_build="hg19", association_coverage="cis_and_signals",
    )

    assert result.n_variants == 2
    assert result.n_analyses == 1
    assert result.n_associations == 2
    stored = {
        r.alid: r
        for r in iter_variant_records(tmp_path / "out.opengwasdb" / "variants.tsv.gz")
    }
    assert set(stored) == {"1:100000:A:G", "1:1064620:C:T"}
    assert stored["1:1064620:C:T"].position == 1_064_620


def test_hg19_source_build_fails_loudly_when_liftover_loses_a_variant(tmp_path):
    """A hg19 source set whose ESI rows mostly fail to lift stops the build:
    build_liftover_lookup's failure threshold (1% by default) is fail-loud by
    design, and build_ragged_from_besd must not paper over it by storing the
    unlifted rows at their hg19 coordinates (a silent wrong-answer store)."""
    from opengwasdb.build.liftover import LiftoverFailureError

    fixture = tmp_path / "fixture_hg19_gap"
    fixture.mkdir()
    # hg19 1:200000 sits in an unsequenced gap and never lifts (test_liftover).
    snps = [
        {"chr": "1", "snp_id": "rs1001", "bp": 100_000, "a1": "A", "a2": "G"},
        {"chr": "1", "snp_id": "rs1002", "bp": 200_000, "a1": "C", "a2": "T"},
    ]
    probes = [
        {"chr": "1", "probe_id": "ENSG00000000001", "bp": 150_000, "gene": "GENE1"}
    ]
    write_esi(fixture / "test.esi", snps)
    write_epi(fixture / "test.epi", probes)
    write_besd_sparse_3f(fixture / "test.besd", len(probes), [[(0, 0.1, 0.02), (1, -0.2, 0.03)]])

    with pytest.raises(LiftoverFailureError):
        build_ragged_from_besd(
            fixture / "test", tmp_path / "out.opengwasdb", store_id="test", release_id="v1",
            source_build="hg19", association_coverage="cis_and_signals",
        )


def _hg19_indel_fixture(tmp_path: Path) -> Path:
    """An hg19 `.esi` with an SNV and an insertion; hg19 1:100000 and 1:1000000 both lift."""
    fixture = tmp_path / "fixture_hg19_indel"
    fixture.mkdir()
    snps = [
        {"chr": "1", "snp_id": "rs1001", "bp": 100_000, "a1": "A", "a2": "G"},
        {"chr": "1", "snp_id": "rs1002", "bp": 1_000_000, "a1": "C", "a2": "CT"},
    ]
    assert len(snps[1]["a1"]) != len(snps[1]["a2"]), "the fixture must hold an indel"
    probes = [
        {"chr": "1", "probe_id": "ENSG00000000001", "bp": 100_000, "gene": "GENE1"}
    ]
    write_esi(fixture / "test.esi", snps)
    write_epi(fixture / "test.epi", probes)
    write_besd_sparse_3f(fixture / "test.besd", len(probes), [[(0, 0.1, 0.02), (1, -0.2, 0.03)]])
    return fixture / "test"


def test_hg19_source_build_never_stores_a_lifted_indel(tmp_path):
    """An `.esi` indel declares no reference (ADR 0079), so the builder leaves it out as a
    malformed identity before the lift, and the Store holds the SNV alone (#479)."""
    from opengwasdb.variants.legacy_table import iter_variant_records

    out = tmp_path / "out.opengwasdb"
    build_ragged_from_besd(
        _hg19_indel_fixture(tmp_path), out, store_id="test", release_id="v1",
        source_build="hg19", association_coverage="cis_and_signals",
    )
    assert [r.alid for r in iter_variant_records(out / "variants.tsv.gz")] == ["1:100000:A:G"]


def test_hg19_source_build_refuses_an_indel_that_reaches_its_lift(tmp_path, monkeypatch):
    """Behind that drop, the builder's lift refuses an indel itself (#479, ADR 0108 §3):
    with the malformed-row check bypassed, the build stops before writing, naming it,
    rather than place the insertion by its first base."""
    from opengwasdb.build.liftover import IndelLiftRefused
    from opengwasdb.layouts.ragged import build_besd

    monkeypatch.setattr(build_besd, "_malformed_esi_rows", lambda _snps: {})
    out = tmp_path / "out.opengwasdb"
    with pytest.raises(IndelLiftRefused, match="1:1000000:C:CT"):
        build_ragged_from_besd(
            _hg19_indel_fixture(tmp_path), out, store_id="test", release_id="v1",
            source_build="hg19", association_coverage="cis_and_signals",
        )
    assert not (out / "manifest.json").exists()


def test_no_analyses_manifest_build_is_byte_identical(tmp_path):
    """Issue #173: omitting --analyses produces byte-identical outputs."""
    prefix = _make_besd_fixture(tmp_path)
    out1 = tmp_path / "out1.opengwasdb"
    out2 = tmp_path / "out2.opengwasdb"

    build_ragged_from_besd(
        prefix, out1, store_id="test", release_id="v1", tissue="Blood",
        association_coverage="cis_and_signals",
    )
    build_ragged_from_besd(
        prefix, out2, store_id="test", release_id="v1", tissue="Blood",
        association_coverage="cis_and_signals",
    )

    assert (out1 / "analyses.tsv").read_bytes() == (out2 / "analyses.tsv").read_bytes()


def test_analyses_overlay_applies_passthrough_metadata_and_attributes(tmp_path):
    """Issue #173: --analyses overlays metadata, sample_size, original_sd, and attribution."""
    from opengwasdb.store_reader.analyses import read_analyses

    prefix = _make_besd_fixture(tmp_path)
    manifest = tmp_path / "analyses_overlay.tsv"
    manifest.write_text(
        "analysis_id\tsample_size\tsample_size_kind\tsample_size_scope\tstored_effect_scale\t"
        "original_sd_method\toriginal_sd\tassigned_ancestry\tancestry_assignment_method\t"
        "ancestry_prop_EUR\tlicense\tpublication_doi\tpublication_pmid\tconsortium\t"
        "first_author\ttissue\n"
        "ENSG00000000001\t31684\ttotal\tanalysis\tsd\tsource_provided\t4.2\tEUR\tconsensus\t"
        "0.95\tCC-BY-4.0\t10.1038/s41588-021-00913-z\t34475573\teQTLGen\tVosa\tWhole_Blood\n"
        "ENSG00000000002\t31684\ttotal\tanalysis\tsd\tsource_provided\t4.2\tEUR\tconsensus\t"
        "0.95\tCC-BY-4.0\t10.1038/s41588-021-00913-z\t34475573\teQTLGen\tVosa\tWhole_Blood\n"
        "ENSG00000000003\t31684\ttotal\tanalysis\tsd\tsource_provided\t4.2\tEUR\tconsensus\t"
        "0.95\tCC-BY-4.0\t10.1038/s41588-021-00913-z\t34475573\teQTLGen\tVosa\tWhole_Blood\n",
        encoding="utf-8",
    )
    out = tmp_path / "out_overlay.opengwasdb"
    result = build_ragged_from_besd(
        prefix, out, store_id="eqtlgen", release_id="v1", analyses_path=manifest,
        association_coverage="cis_and_signals",
    )
    assert result.n_analyses == 3

    table = read_analyses(out / "analyses.tsv")
    assert len(table.rows) == 3
    r0 = table.rows[0]
    assert r0["analysis_id"] == "ENSG00000000001"
    assert r0["sample_size"] == "31684"
    assert r0["sample_size_kind"] == "total"
    assert r0["sample_size_scope"] == "analysis"
    assert r0["original_sd_method"] == "source_provided"
    assert r0["original_sd"] == "4.2"
    assert r0["assigned_ancestry"] == "EUR"
    assert r0["ancestry_assignment_method"] == "consensus"
    assert r0["ancestry_prop_EUR"] == "0.95"
    assert r0["license"] == "CC-BY-4.0"
    assert r0["publication_doi"] == "10.1038/s41588-021-00913-z"
    assert r0["consortium"] == "eQTLGen"
    assert r0["first_author"] == "Vosa"
    assert r0["tissue"] == "Whole_Blood"


# ── phenotype-SD standardisation (issue #18, #366) ───────────────────────────

def _write_sd_manifest(tmp_path: Path, method: str, sd: str) -> Path:
    """One overlay manifest declaring an `original_sd` tier for every probe."""
    manifest = tmp_path / "sd_overlay.tsv"
    rows = "".join(
        f"ENSG0000000000{probe}\t1000\tsd\t{method}\t{sd}\n" for probe in (1, 2, 3)
    )
    manifest.write_text(
        "analysis_id\tsample_size\tstored_effect_scale\toriginal_sd_method\toriginal_sd\n"
        + rows,
        encoding="utf-8",
    )
    return manifest


def test_besd_se_is_standardised_by_the_manifests_original_sd(tmp_path):
    """Issue #366: a rescaling `original_sd` divides BESD's SEs, as it does in
    Dense, Dense-from-VCF and Hybrid, and `z` is scale-free so it stays as given.

    The values are the fixture's own, not the new code's arithmetic: probe 1
    holds beta=0.5 and se=0.05, so it stores z=10.0 and se=0.025 (0.05 / 2.0).
    """
    from opengwasdb.model.enums import OriginalSdMethod
    from opengwasdb.store_reader.analyses import read_analyses

    require_rescaling(OriginalSdMethod.SOURCE_PROVIDED)
    prefix = _make_besd_fixture(tmp_path)
    manifest = _write_sd_manifest(tmp_path, "source_provided", "2.0")
    out = tmp_path / "out_sd.opengwasdb"

    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", analyses_path=manifest,
        association_coverage="cis_and_signals",
    )

    declared = {
        row["analysis_id"]: (row["original_sd_method"], row["original_sd"])
        for row in read_analyses(out / "analyses.tsv").rows
    }
    assert declared["ENSG00000000002"] == ("source_provided", "2.0"), (
        "the declared SD must reach analyses.tsv, or the fixture declared nothing to divide by"
    )

    probe1 = stored_rows(out, 1)
    assert len(probe1.variant_index) == 1, "probe 1 must carry its one association"
    assert float(probe1.se[0]) == pytest.approx(0.025, rel=1e-3)  # source 0.05 / 2.0
    assert float(probe1.z[0]) == pytest.approx(10.0, rel=1e-3)  # beta 0.5 / se 0.05

    probe0 = stored_rows(out, 0)
    assert sorted(float(value) for value in probe0.se) == pytest.approx(
        [0.01, 0.015], rel=1e-3  # source 0.02 and 0.03, each / 2.0
    )


def test_besd_se_is_untouched_by_a_method_that_does_not_rescale(tmp_path):
    """Issue #366: `declared_standardised` carries no SD magnitude, so the SEs
    are stored as the source gave them."""
    from opengwasdb.model.enums import OriginalSdMethod

    require_not_rescaling(OriginalSdMethod.DECLARED_STANDARDISED)
    prefix = _make_besd_fixture(tmp_path)
    manifest = _write_sd_manifest(tmp_path, "declared_standardised", "")
    out = tmp_path / "out_no_rescale.opengwasdb"

    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", analyses_path=manifest,
        association_coverage="cis_and_signals",
    )

    probe1 = stored_rows(out, 1)
    assert len(probe1.variant_index) == 1, "probe 1 must carry its one association"
    assert float(probe1.se[0]) == pytest.approx(0.05, rel=1e-3)  # source se, undivided


@pytest.mark.parametrize("bad_sd", ["inf", "0", "-1"])
def test_besd_refuses_a_non_finite_or_non_positive_original_sd(tmp_path, bad_sd):
    """Issue #366 acceptance 2: an `inf` SD would store every SE as 0, and 0 or a
    negative SD is no divisor at all; the build stops and names the Analysis."""
    prefix = _make_besd_fixture(tmp_path)
    manifest = _write_sd_manifest(tmp_path, "source_provided", bad_sd)

    with pytest.raises(ValueError, match="ENSG00000000001") as raised:
        build_ragged_from_besd(
            prefix, tmp_path / "out_bad_sd.opengwasdb", store_id="test", release_id="v1",
            analyses_path=manifest, association_coverage="cis_and_signals",
        )
    assert "original_sd" in str(raised.value)


def test_besd_refuses_an_original_sd_that_names_no_method(tmp_path):
    """Issue #366: a magnitude with no tier would be copied into analyses.tsv
    while never being divided by -- a Store claiming an SD it did not apply."""
    prefix = _make_besd_fixture(tmp_path)
    manifest = _write_sd_manifest(tmp_path, "", "2.0")

    with pytest.raises(ValueError, match="no original_sd_method") as raised:
        build_ragged_from_besd(
            prefix, tmp_path / "out_no_method.opengwasdb", store_id="test", release_id="v1",
            analyses_path=manifest, association_coverage="cis_and_signals",
        )
    assert "ENSG00000000001" in str(raised.value)


def test_besd_refuses_original_sd_method_unavailable(tmp_path):
    """Issue #18: `unavailable` says the SD could not be established upstream, so
    there is nothing to standardise by; every other builder refuses it too."""
    prefix = _make_besd_fixture(tmp_path)
    manifest = _write_sd_manifest(tmp_path, "unavailable", "")

    with pytest.raises(ValueError, match="ENSG00000000001") as raised:
        build_ragged_from_besd(
            prefix, tmp_path / "out_unavailable.opengwasdb", store_id="test", release_id="v1",
            analyses_path=manifest, association_coverage="cis_and_signals",
        )
    assert "unavailable" in str(raised.value)


def test_analyses_overlay_malformed_sample_size_fails_loudly(tmp_path):
    """Issue #173: malformed sample_size (e.g. '31,684') fails loudly naming analysis and value."""
    prefix = _make_besd_fixture(tmp_path)
    manifest = tmp_path / "malformed_n.tsv"
    manifest.write_text(
        "analysis_id\tsample_size\n"
        "ENSG00000000001\t31,684\n"
        "ENSG00000000002\t1000\n"
        "ENSG00000000003\t1000\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match=r"analysis 'ENSG00000000001' has invalid sample_size '31,684'"
    ):
        build_ragged_from_besd(
            prefix, tmp_path / "out_bad_n.opengwasdb", store_id="t", release_id="v1",
            analyses_path=manifest, association_coverage="cis_and_signals",
        )


def test_analyses_overlay_with_tissue_suffix_joins_correctly(tmp_path):
    """Issue #173: when tissue is supplied, manifest joined by suffixed analysis_id."""
    from opengwasdb.store_reader.analyses import read_analyses

    prefix = _make_besd_fixture(tmp_path)
    manifest = tmp_path / "analyses_tissue_suffixed.tsv"
    manifest.write_text(
        "analysis_id\tsample_size\tlicense\n"
        "ENSG00000000001::Whole_Blood\t31684\tCC-BY-4.0\n"
        "ENSG00000000002::Whole_Blood\t31684\tCC-BY-4.0\n"
        "ENSG00000000003::Whole_Blood\t31684\tCC-BY-4.0\n",
        encoding="utf-8",
    )
    out = tmp_path / "out_tissue_overlay.opengwasdb"
    build_ragged_from_besd(
        prefix, out, store_id="eqtlgen", release_id="v1", tissue="Whole_Blood",
        analyses_path=manifest, association_coverage="cis_and_signals",
    )

    table = read_analyses(out / "analyses.tsv")
    assert len(table.rows) == 3
    assert table.rows[0]["analysis_id"] == "ENSG00000000001::Whole_Blood"
    assert table.rows[0]["sample_size"] == "31684"
    assert table.rows[0]["license"] == "CC-BY-4.0"
    assert table.rows[0]["tissue"] == "Whole_Blood"


def test_besd_derived_trait_position_stays_authoritative(tmp_path):
    """Issue #173: BESD-derived trait_chr and trait_bp stay authoritative over manifest."""
    from opengwasdb.store_reader.analyses import read_analyses

    prefix = _make_besd_fixture(tmp_path)
    manifest = tmp_path / "analyses_pos_conflict.tsv"
    # Supply conflicting trait_chr and trait_bp in manifest
    manifest.write_text(
        "analysis_id\ttrait_chr\ttrait_bp\tsample_size\n"
        "ENSG00000000001\t99\t9999999\t1000\n"
        "ENSG00000000002\t99\t9999999\t1000\n"
        "ENSG00000000003\t99\t9999999\t1000\n",
        encoding="utf-8",
    )
    out = tmp_path / "out_pos.opengwasdb"
    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", analyses_path=manifest,
        association_coverage="cis_and_signals",
    )

    table = read_analyses(out / "analyses.tsv")
    # Position from EPI probe: probe 1 is chr1:1050000, probe 2 is chr1:1150000
    assert table.rows[0]["trait_chr"] == "1"
    assert table.rows[0]["trait_bp"] == "1050000"
    assert table.rows[1]["trait_chr"] == "1"
    assert table.rows[1]["trait_bp"] == "1150000"
    assert table.rows[2]["trait_chr"] == "2"
    assert table.rows[2]["trait_bp"] == "2050000"


def test_analyses_manifest_mismatch_fails_loudly_in_both_directions(tmp_path):
    """Issue #173: mismatch between BESD EPI probes and manifest fails loudly naming the IDs."""
    prefix = _make_besd_fixture(tmp_path)

    # 1. Manifest has extra ID not in BESD EPI
    manifest_extra = tmp_path / "extra_id.tsv"
    manifest_extra.write_text(
        "analysis_id\tsample_size\n"
        "ENSG00000000001\t1000\n"
        "ENSG00000000002\t1000\n"
        "ENSG00000000003\t1000\n"
        "ENSG00000099999\t1000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ENSG00000099999"):
        build_ragged_from_besd(
            prefix, tmp_path / "out_extra.opengwasdb", store_id="t", release_id="v1",
            analyses_path=manifest_extra, association_coverage="cis_and_signals",
        )

    # 2. Manifest is missing an ID that exists in BESD EPI
    manifest_missing = tmp_path / "missing_id.tsv"
    manifest_missing.write_text(
        "analysis_id\tsample_size\n"
        "ENSG00000000001\t1000\n"
        "ENSG00000000002\t1000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ENSG00000000003"):
        build_ragged_from_besd(
            prefix, tmp_path / "out_missing.opengwasdb", store_id="t", release_id="v1",
            analyses_path=manifest_missing, association_coverage="cis_and_signals",
        )


def test_cli_build_ragged_besd_accepts_analyses_option(tmp_path):
    """Issue #173: CLI build-ragged-besd accepts --analyses option."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app
    from opengwasdb.store_reader.analyses import read_analyses

    prefix = _make_besd_fixture(tmp_path)
    manifest = tmp_path / "cli_analyses.tsv"
    manifest.write_text(
        "analysis_id\tsample_size\tlicense\n"
        "ENSG00000000001\t5000\tCC0\n"
        "ENSG00000000002\t5000\tCC0\n"
        "ENSG00000000003\t5000\tCC0\n",
        encoding="utf-8",
    )
    out = tmp_path / "cli_out.opengwasdb"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "build-ragged-besd",
            str(prefix),
            str(out),
            "--admission-record", str(tmp_path / "admission"),
            "--store-id", "cli-test",
            "--release-id", "v1",
            "--analyses", str(manifest),
            "--association-coverage", "cis_and_signals",
        ],
    )
    assert result.exit_code == 0, result.output
    table = read_analyses(out / "analyses.tsv")
    assert table.rows[0]["sample_size"] == "5000"
    assert table.rows[0]["license"] == "CC0"



# ── hg19 lift: the mapping's strand (issue #284) ──────────────────────────────
#
# The chain fixture mirrors chr2 (1-based p -> STRIDE - p + 1, alleles
# complemented) and leaves chr3 alone, so the expected values below come from
# the chain's own arithmetic and the hand-built ESI rows, not from the code.

_REVERSE_SNP = {"chr": "2", "snp_id": "rs284001", "bp": 1_000, "a1": "A", "a2": "G"}
_FORWARD_SNP = {"chr": "3", "snp_id": "rs284002", "bp": 1_000, "a1": "C", "a2": "T"}
_REVERSE_SNP_HG38_ALID = f"2:{STRAND_CHAIN_SIZE - 1_000 + 1}:C:T"
_FORWARD_SNP_HG38_ALID = "3:1000:C:T"
#: The reverse-strand row's hg38 position carrying its *hg19* alleles: what the
#: strand-blind lift stored there, and what a reference may report instead.
_REVERSE_SNP_HG19_ALLELES_AT_HG38 = f"2:{STRAND_CHAIN_SIZE - 1_000 + 1}:A:G"


def _write_strand_fixture(root: Path) -> Path:
    """One reverse-strand and one forward-strand SNP, each in one Analysis."""
    fixture = root / "fixture_hg19_strand"
    fixture.mkdir()
    write_esi(fixture / "test.esi", [_REVERSE_SNP, _FORWARD_SNP])
    write_epi(
        fixture / "test.epi",
        [{"chr": "2", "probe_id": "ENSG00000028401", "bp": 1_000, "gene": "GENE284"}],
    )
    # beta/se = +2 for the reverse-strand row, -3 for the forward one.
    write_besd_sparse_3f(fixture / "test.besd", 1, [[(0, 0.2, 0.1), (1, -0.3, 0.1)]])
    return fixture / "test"


def _write_reference_alleles(root: Path, alids: list[str]) -> Path:
    reference = root / "reference-alleles.txt"
    reference.write_text("".join(f"{alid}\n" for alid in alids), encoding="utf-8")
    return reference


def test_reverse_strand_hg19_snp_is_stored_as_the_resolver_orients_it(tmp_path):
    """The builder and the resolver must share one lift (issue #284).

    A reverse-strand hg19 SNP's alleles are complemented before its ALID is
    formed, so the Store holds the variant the resolver's `oriented_variant`
    holds -- and its z-score is signed against the allele the canonical ALID
    calls A1, which changes too: the ESI's effect allele `A` becomes `T`, the
    canonical A1 is `C`, so the sign flips.
    """
    from opengwasdb.readers.gwas_vcf import load_liftover, oriented_variant
    from opengwasdb.variants.axis import VariantAxis
    from opengwasdb.variants.legacy_table import iter_variant_records

    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    prefix = _write_strand_fixture(tmp_path)
    reference = _write_reference_alleles(
        tmp_path, [_REVERSE_SNP_HG38_ALID, _FORWARD_SNP_HG38_ALID]
    )
    out = tmp_path / "out.opengwasdb"

    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", source_build="hg19", chain_file=chain,
        variant_reference=reference, association_coverage="cis_and_signals",
    )

    stored = {r.alid for r in iter_variant_records(out / "variants.tsv.gz")}
    assert len(stored) == 2, "both fixture rows must reach the Store for this to mean anything"
    resolver = load_liftover("hg19", "hg38", str(chain))
    beta_by_alid = {_REVERSE_SNP_HG38_ALID: 2.0, _FORWARD_SNP_HG38_ALID: -3.0}
    expected_z: dict[str, float] = {}
    for snp in (_REVERSE_SNP, _FORWARD_SNP):
        orientation = oriented_variant(
            resolver, snp["chr"], str(snp["bp"]), snp["a1"], snp["a2"], other_is_reference=False
        )
        assert orientation is not None, "the fixture row must lift to be compared"
        assert orientation.variant.alid in stored, (
            f"the builder stored {sorted(stored)}, the resolver orients "
            f"{snp['snp_id']} to {orientation.variant.alid}"
        )
        sign = -1.0 if orientation.flipped else 1.0
        expected_z[orientation.variant.alid] = sign * beta_by_alid[orientation.variant.alid]

    axis = VariantAxis(out)
    try:
        associations = stored_rows(out, 0)
        z_by_alid = {
            axis.by_index(int(index), expect_space=axis.index_space).alid: float(z)
            for index, z in zip(associations.variant_index, associations.z, strict=True)
        }
    finally:
        axis.close()
    assert set(z_by_alid) == stored
    for alid, expected in expected_z.items():
        assert z_by_alid[alid] == pytest.approx(expected, abs=1e-3), alid


def test_hg19_lift_disagreeing_with_the_reference_fails_the_build_by_name(tmp_path):
    """The rule that would have caught #284: alleles must agree with the hg38
    reference at the lifted position. The reference here carries the hg19-strand
    alleles at that position -- exactly the variant the strand-blind lift wrote."""
    from opengwasdb.build.liftover import LiftedAlleleMismatchError

    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    prefix = _write_strand_fixture(tmp_path)
    reference = _write_reference_alleles(
        tmp_path, [_REVERSE_SNP_HG19_ALLELES_AT_HG38, _FORWARD_SNP_HG38_ALID]
    )
    assert _REVERSE_SNP_HG19_ALLELES_AT_HG38 != _REVERSE_SNP_HG38_ALID, (
        "the fixture reference must disagree with the correct lift for this to test anything"
    )
    out = tmp_path / "out.opengwasdb"

    with pytest.raises(LiftedAlleleMismatchError, match=_REVERSE_SNP_HG38_ALID):
        build_ragged_from_besd(
            prefix, out, store_id="test", release_id="v1", source_build="hg19", chain_file=chain,
            variant_reference=reference, association_coverage="cis_and_signals",
        )

    assert not out.exists(), "a failed build must not leave a release at the destination"


def test_hg19_lift_without_a_reference_records_that_nothing_was_checked(tmp_path, caplog):
    """No reference is a warning and a recorded absence, never a silent pass:
    a store must say whether its lifted alleles were checked."""
    import json

    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    prefix = _write_strand_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"

    with caplog.at_level("WARNING"):
        build_ragged_from_besd(
            prefix, out, store_id="test", release_id="v1", source_build="hg19", chain_file=chain,
            association_coverage="cis_and_signals",
        )

    assert "variant-reference" in caplog.text
    lift = json.loads((out / "manifest.json").read_text())["provenance"]["lift"]
    assert lift["reference"] is None
    assert lift["n_reference_absent"] is None
    assert lift["n_lifted"] == 2


# ── hg19 lift: two entries collapsing onto one hg38 variant (issue #304) ──────
#
# The chain fixture's two chains image overlapping target intervals, so hg19
# 501 and 1001 both land on hg38 5501. Which of them owns an association there
# is unknowable, so the policy is the Dense VCF builder's: an ambiguous lift is
# dropped, never resolved by a guess. Two more rows lift clear of the collision
# and must survive, or the drop would be indistinguishable from a lift that
# simply lost everything.

_COLLIDING_ALID = "1:5501:A:G"
_SURVIVING_ALIDS = ("1:6001:C:T", "1:6101:A:C")


def _write_collision_fixture(root: Path) -> Path:
    """Two hg19 rows that lift onto one hg38 variant, and two that do not.

    Probe 28201 holds associations at all four rows; probe 28202 only at the two
    colliding ones, so it must come out empty rather than keep a row.
    """
    fixture = root / "fixture_hg19_collision"
    fixture.mkdir()
    write_esi(fixture / "test.esi", [
        {"chr": "1", "snp_id": "rs296001", "bp": 501, "a1": "A", "a2": "G"},
        {"chr": "1", "snp_id": "rs296002", "bp": 1001, "a1": "A", "a2": "G"},
        {"chr": "1", "snp_id": "rs296003", "bp": 1501, "a1": "C", "a2": "T"},
        {"chr": "1", "snp_id": "rs296004", "bp": 1601, "a1": "A", "a2": "C"},
    ])
    write_epi(fixture / "test.epi", [
        {"chr": "1", "probe_id": "ENSG00000029601", "bp": 1_000, "gene": "GENE296A"},
        {"chr": "1", "probe_id": "ENSG00000029602", "bp": 2_000, "gene": "GENE296B"},
    ])
    write_besd_sparse_3f(fixture / "test.besd", 2, [
        [(0, 0.2, 0.1), (1, 0.4, 0.1), (2, 0.6, 0.1), (3, 0.8, 0.1)],
        [(0, 0.2, 0.1), (1, 0.4, 0.1)],
    ])
    return fixture / "test"


def _stored_alids(release: Path) -> list[str]:
    """Every ALID of `release`'s Variant Axis, in row order."""
    from opengwasdb.variants.axis import VariantAxis

    axis = VariantAxis(release)
    try:
        return [
            axis.by_index(i, expect_space=axis.index_space).alid for i in range(axis.n_variants)
        ]
    finally:
        axis.close()


def test_hg19_lift_collision_drops_every_entry_and_association_in_the_group(
    tmp_path, capsys
):
    """Both entries and every association that reaches the collided variant go,
    the rest of the file set builds, the drop is reported, and the Store
    validates -- the collision must not survive as a duplicate `variant_index`
    in one Analysis's CSR segment."""
    import json

    from opengwasdb.validation import validate_store

    chain = write_collision_chain(tmp_path / "hg19ToHg38.chain")
    prefix = _write_collision_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"

    result = build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", source_build="hg19", chain_file=chain,
        association_coverage="cis_and_signals",
    )

    printed = capsys.readouterr().out
    assert "collision" in printed.lower(), "the drop must be reported on stdout"
    assert "2 ESI entries" in printed, printed

    stored = _stored_alids(out)
    assert _COLLIDING_ALID not in stored, (
        f"an ambiguous lift must not enter the axis: {stored}"
    )
    assert stored == list(_SURVIVING_ALIDS), stored
    assert result.n_variants == 2
    assert result.n_associations == 2, "the colliding rows' associations must go too"

    assert len(stored_rows(out, 0).z) == 2
    assert len(stored_rows(out, 1).z) == 0, "a probe with only colliding rows is empty"

    lift = json.loads((out / "manifest.json").read_text())["provenance"]["lift"]
    assert lift["n_collisions"] == 2, lift
    assert lift["n_collision_groups"] == 1, lift
    assert lift["n_lifted"] == 4, lift

    # #325's rule and recording: the rows are `lift_collision`, and the ledger names
    # each source locus by its own key and rsid.
    from opengwasdb.admission import admission_record_for

    record = admission_record_for(out)
    first, second = json.loads((record / "admission.json").read_text())["analyses"]
    assert (first["admitted"], first["dropped"]) == (2, {"lift_collision": 2})
    assert (second["admitted"], second["dropped"]) == (0, {"lift_collision": 2})
    assert (record / "lift_collisions.tsv").read_text().splitlines() == [
        "target_alid\tsource_key\trsid",
        f"{_COLLIDING_ALID}\t1:501:A:G\trs296001",
        f"{_COLLIDING_ALID}\t1:1001:A:G\trs296002",
    ]

    validated = validate_store(out)
    assert validated.ok, validated.errors


def test_hg19_one_locus_in_both_allele_orders_is_no_lift_collision(tmp_path):
    """One hg19 locus listed as `A:G` and `G:A` lifts to one variant from one locus:
    #325's rule finds no collision there, so no ledger is written and nothing is
    counted `lift_collision`. The two entries still claim one variant, which the
    `.esi` axis cannot hold twice, so both go as a listed duplicate (`off_axis`)."""
    import json

    from opengwasdb.admission import admission_record_for

    chain = write_collision_chain(tmp_path / "hg19ToHg38.chain")
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    write_esi(fixture / "test.esi", [
        {"chr": "1", "snp_id": "rs1", "bp": 1501, "a1": "C", "a2": "T"},
        {"chr": "1", "snp_id": "rs2", "bp": 1501, "a1": "T", "a2": "C"},
        {"chr": "1", "snp_id": "rs3", "bp": 1601, "a1": "A", "a2": "C"},
    ])
    write_epi(fixture / "test.epi", [
        {"chr": "1", "probe_id": "ENSG00000000001", "bp": 1_000, "gene": "GENEA"},
    ])
    write_besd_sparse_3f(fixture / "test.besd", 1, [[(0, 0.2, 0.1), (1, 0.4, 0.1), (2, 0.6, 0.1)]])
    out = tmp_path / "out.opengwasdb"

    build_ragged_from_besd(
        fixture / "test", out, store_id="test", release_id="v1", source_build="hg19",
        chain_file=chain, association_coverage="cis_and_signals",
    )

    record = admission_record_for(out)
    (only,) = json.loads((record / "admission.json").read_text())["analyses"]
    assert (only["admitted"], only["dropped"]) == (1, {"off_axis": 2})
    assert not (record / "lift_collisions.tsv").exists()


# ── same assembly: one variant listed twice (issue #304) ─────────────────────
#
# No lift is involved, so the ambiguity is not a chain's: the file set simply
# lists one variant under two entries (here with the allele pair swapped, which
# is also what a second spelling of a variant looks like). Both go, because a
# Ragged CSR cannot hold one Analysis twice at one variant, and a probe's
# association cannot be attributed to one of two entries that name it.

_SAME_ASSEMBLY_SURVIVOR = "1:1100000:C:T"


def _write_same_assembly_duplicate_fixture(root: Path) -> Path:
    """An hg38 file set that lists one variant twice, and one variant once.

    Probe 30401 holds associations at all three rows; probe 30402 only at the
    two duplicated ones, so it must come out empty rather than keep a row.
    """
    fixture = root / "fixture_hg38_duplicate"
    fixture.mkdir()
    write_esi(fixture / "test.esi", [
        {"chr": "1", "snp_id": "rs304201", "bp": 1_000_000, "a1": "A", "a2": "G"},
        {"chr": "1", "snp_id": "rs304202", "bp": 1_000_000, "a1": "G", "a2": "A"},
        {"chr": "1", "snp_id": "rs304203", "bp": 1_100_000, "a1": "C", "a2": "T"},
    ])
    write_epi(fixture / "test.epi", [
        {"chr": "1", "probe_id": "ENSG00000030401", "bp": 1_000_000, "gene": "GENE304A"},
        {"chr": "1", "probe_id": "ENSG00000030402", "bp": 2_000_000, "gene": "GENE304B"},
    ])
    write_besd_sparse_3f(fixture / "test.besd", 2, [
        [(0, 0.2, 0.1), (1, 0.4, 0.1), (2, 0.6, 0.1)],
        [(0, 0.2, 0.1)],
    ])
    return fixture / "test"


def test_same_assembly_duplicate_variant_is_dropped_and_counted_at_the_root(
    tmp_path, capsys
):
    """A duplicate variant with no lift involved is refused the same way, and
    recorded where a build with no lift record can hold it: the provenance's
    root, beside no `lift` block at all -- inventing one would claim a lift
    that never happened."""
    import json

    from opengwasdb.validation import validate_store

    prefix = _write_same_assembly_duplicate_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"

    result = build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", association_coverage="cis_and_signals",
    )

    printed = capsys.readouterr().out
    assert "Variant collisions: 2 ESI entries in 1 group(s)" in printed, printed

    stored = _stored_alids(out)
    assert stored == [_SAME_ASSEMBLY_SURVIVOR], stored
    assert result.n_variants == 1
    assert result.n_associations == 1, "the duplicated entries' associations must go too"

    # Their associations reach no axis, and the Admission record names each (D6).
    import gzip

    from opengwasdb.admission import admission_record_for

    record = admission_record_for(out)
    first, second = json.loads((record / "admission.json").read_text())["analyses"]
    assert (first["admitted"], first["dropped"]) == (1, {"off_axis": 2})
    assert (second["admitted"], second["dropped"]) == (0, {"off_axis": 1})
    with gzip.open(record / "dropped" / "0.tsv.gz", "rt") as fh:
        assert fh.read().splitlines()[1:] == ["esi:0\toff_axis", "esi:1\toff_axis"]

    assert len(stored_rows(out, 0).z) == 1
    assert len(stored_rows(out, 1).z) == 0, "a probe with only duplicated rows is empty"

    provenance = json.loads((out / "manifest.json").read_text())["provenance"]
    assert "lift" not in provenance, (
        f"a build that never lifted must not record a lift block: {sorted(provenance)}"
    )
    assert provenance["n_collisions"] == 2, provenance
    assert provenance["n_collision_groups"] == 1, provenance

    validated = validate_store(out)
    assert validated.ok, validated.errors


# ── hg19 lift: each Analysis's Trait position (issue #433) ───────────────────
#
# Positions are the pair test_liftover.py locks: hg19 1:100000 → hg38 1:100000
# (identity) and hg19 1:1000000 → hg38 1:1064620; hg19 1:200000 sits in a gap
# and never lifts. The lifted values are the chain's, not this code's.


def _write_trait_position_fixture(root: Path, probe_bps: list[int]) -> Path:
    """One probe per ``probe_bps`` entry on chr1, each with one association."""
    fixture = root / "fixture_trait_positions"
    fixture.mkdir()
    # Both SNPs lift, so only the probes' own positions can fail the build.
    snps = [
        {"chr": "1", "snp_id": "rs1001", "bp": 100_000, "a1": "A", "a2": "G"},
        {"chr": "1", "snp_id": "rs1002", "bp": 1_000_000, "a1": "C", "a2": "T"},
    ]
    probes = [
        {"chr": "1", "probe_id": f"ENSG0000000000{i + 1}", "bp": bp, "gene": f"GENE{i + 1}"}
        for i, bp in enumerate(probe_bps)
    ]
    write_esi(fixture / "test.esi", snps)
    write_epi(fixture / "test.epi", probes)
    write_besd_sparse_3f(
        fixture / "test.besd", len(probes), [[(0, 0.1, 0.02)] for _ in probes]
    )
    return fixture / "test"


def _trait_positions(store: Path) -> dict[str, tuple[str, str]]:
    from opengwasdb.model.analyses import read_analysis_records

    return {
        a.analysis_id: (a.trait_chr, a.trait_bp)
        for a in read_analysis_records(store / "analyses.tsv")
    }


def test_hg19_trait_positions_are_lifted_with_the_variants(tmp_path):
    """An hg19 source's Trait positions are in the Store's assembly: a probe at
    hg19 1:1000000 is recorded at 1:1064620, never at its GRCh37 position."""
    prefix = _write_trait_position_fixture(tmp_path, [100_000, 1_000_000])
    out = tmp_path / "out.opengwasdb"

    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1",
        source_build="hg19", association_coverage="cis_and_signals",
    )

    assert _trait_positions(out) == {
        "ENSG00000000001": ("1", "100000"),
        "ENSG00000000002": ("1", "1064620"),
    }
    assert "trait_positions" not in json.loads((out / "manifest.json").read_text())[
        "provenance"
    ]["lift"]


def test_unliftable_trait_position_is_blank_counted_and_named(tmp_path, monkeypatch, capsys):
    """A probe at hg19 1:200000 (a gap) gets no Trait position -- not its GRCh37
    one -- and the build says so in its summary, manifest and admission record."""
    from opengwasdb.layouts.ragged import build_besd

    monkeypatch.setattr(build_besd, "_LIFTOVER_FAILURE_THRESHOLD", 0.5)
    prefix = _write_trait_position_fixture(tmp_path, [1_000_000, 200_000])
    out = tmp_path / "out.opengwasdb"
    record = tmp_path / "record"

    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", source_build="hg19",
        association_coverage="cis_and_signals", admission_record=record,
    )

    assert _trait_positions(out) == {
        "ENSG00000000001": ("1", "1064620"),
        "ENSG00000000002": ("", ""),
    }
    assert (record / "trait_positions_unlifted.tsv").read_text() == (
        "analysis_id\nENSG00000000002\n"
    )
    summary = capsys.readouterr().out
    assert "Trait positions lifted: 1/2; 1 Analyses have no Trait position" in summary
    assert "ENSG00000000002" in summary
    assert "trait_positions" not in json.loads((out / "manifest.json").read_text())[
        "provenance"
    ]["lift"]


def test_trait_positions_that_mostly_fail_to_lift_refuse_the_build(tmp_path):
    """One probe in two unlifted is past the variant lift's threshold: refused."""
    from opengwasdb.build.liftover import LiftoverFailureError

    prefix = _write_trait_position_fixture(tmp_path, [1_000_000, 200_000])

    with pytest.raises(LiftoverFailureError, match="Trait-position"):
        build_ragged_from_besd(
            prefix, tmp_path / "out.opengwasdb", store_id="test", release_id="v1",
            source_build="hg19", association_coverage="cis_and_signals",
        )


def test_grch38_trait_positions_are_the_epis_and_nothing_is_recorded(tmp_path):
    """A GRCh38 source is untouched: the EPI's positions, no lift block, no list."""
    prefix = _write_trait_position_fixture(tmp_path, [1_000_000, 200_000])
    out = tmp_path / "out.opengwasdb"
    record = tmp_path / "record"

    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1",
        association_coverage="cis_and_signals", admission_record=record,
    )

    assert _trait_positions(out) == {
        "ENSG00000000001": ("1", "1000000"),
        "ENSG00000000002": ("1", "200000"),
    }
    assert "lift" not in json.loads((out / "manifest.json").read_text())["provenance"]
    assert not (record / "trait_positions_unlifted.tsv").exists()


def test_a_reused_admission_directory_keeps_no_stale_loss_list(tmp_path, monkeypatch):
    """The loss list describes the build that wrote the record: a GRCh38 build
    that reuses an hg19 build's Admission directory does not inherit its list."""
    from opengwasdb.layouts.ragged import build_besd

    monkeypatch.setattr(build_besd, "_LIFTOVER_FAILURE_THRESHOLD", 0.5)
    prefix = _write_trait_position_fixture(tmp_path, [1_000_000, 200_000])
    record = tmp_path / "record"
    build_ragged_from_besd(
        prefix, tmp_path / "hg19.opengwasdb", store_id="test", release_id="v1",
        source_build="hg19", association_coverage="cis_and_signals", admission_record=record,
    )
    assert (record / "trait_positions_unlifted.tsv").exists()

    build_ragged_from_besd(
        prefix, tmp_path / "hg38.opengwasdb", store_id="test", release_id="v1",
        association_coverage="cis_and_signals", admission_record=record,
    )

    assert not (record / "trait_positions_unlifted.tsv").exists()


def _write_cross_chromosome_fixture(root: Path) -> Path:
    """A probe the chain keeps on chr3 and one it moves from chr1 to chr2."""
    fixture = root / "fixture_cross_chromosome"
    fixture.mkdir()
    snps = [
        {"chr": "3", "snp_id": "rs3001", "bp": 1_000, "a1": "A", "a2": "G"},
        {"chr": "3", "snp_id": "rs3002", "bp": 2_000, "a1": "C", "a2": "T"},
    ]
    probes = [
        {"chr": "3", "probe_id": "ENSG00000000001", "bp": 1_000, "gene": "GENE1"},
        {"chr": "1", "probe_id": "ENSG00000000002", "bp": 500, "gene": "GENE2"},
    ]
    write_esi(fixture / "test.esi", snps)
    write_epi(fixture / "test.epi", probes)
    write_besd_sparse_3f(fixture / "test.besd", 2, [[(0, 0.1, 0.02)], [(1, 0.1, 0.02)]])
    return fixture / "test"


def test_a_position_the_chain_moves_to_another_chromosome_gets_no_trait_position(
    tmp_path, monkeypatch, capsys
):
    """The chain maps chr1:500 onto chr2:500. That is a lift, but not of a Trait
    that sits on chr1: the Analysis is blank, counted and named, never at 2:500."""
    from opengwasdb.layouts.ragged import build_besd

    chain = write_cross_chromosome_chain(tmp_path / "cross.chain")
    monkeypatch.setattr(build_besd, "_LIFTOVER_FAILURE_THRESHOLD", 0.5)
    prefix = _write_cross_chromosome_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"
    record = tmp_path / "record"

    build_ragged_from_besd(
        prefix, out, store_id="test", release_id="v1", source_build="hg19",
        chain_file=chain, association_coverage="cis_and_signals", admission_record=record,
    )

    assert _trait_positions(out) == {
        "ENSG00000000001": ("3", "1000"),
        "ENSG00000000002": ("", ""),
    }
    assert (record / "trait_positions_unlifted.tsv").read_text() == (
        "analysis_id\nENSG00000000002\n"
    )
    assert "ENSG00000000002" in capsys.readouterr().out


def test_trait_positions_the_chain_moves_to_other_chromosomes_refuse_the_build(tmp_path):
    from opengwasdb.build.liftover import LiftoverFailureError

    chain = write_cross_chromosome_chain(tmp_path / "cross.chain")
    prefix = _write_cross_chromosome_fixture(tmp_path)

    with pytest.raises(LiftoverFailureError, match="Trait-position"):
        build_ragged_from_besd(
            prefix, tmp_path / "out.opengwasdb", store_id="test", release_id="v1",
            source_build="hg19", chain_file=chain, association_coverage="cis_and_signals",
        )
