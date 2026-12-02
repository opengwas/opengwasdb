"""Integration test for ragged BESD builder (issue 036)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from besd_fixtures import write_besd_sparse_3f, write_epi, write_esi
from cli_output import normalize_cli_output
from liftover_fixtures import (
    STRAND_CHAIN_SIZE,
    write_collision_chain,
    write_two_strand_chain,
)
from stored_rows import stored_rows

from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.csr import RaggedCSRReader
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation import validate_store
from opengwasdb.variants.axis import VariantAxis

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


def test_a_besd_build_reads_back_at_0_3_0(tmp_path):
    """The builder <-> reader round trip at format 0.3.0, the format a build given
    no byte genome writes: each probe's associations as the fixture writes them,
    z = beta / se on the `.esi`'s first allele (fixed-point 1/1024, ADR 0037)."""
    out = _build_store(tmp_path)
    assert StoreManifest.load(out).format_version == "0.3.0"

    csr = RaggedCSRReader(out)
    assert (csr.n_analyses, csr.n_associations) == (3, 5)
    alid = {v.variant_index: v.alid for v in VariantAxis(out).all()}
    expected = [
        {"1:1000000:A:G": (5.0, 0.02), "1:1100000:C:T": (-0.2 / 0.03, 0.03)},
        {"1:1200000:A:C": (10.0, 0.05)},
        {"2:2000000:G:T": (7.5, 0.04), "2:2100000:A:T": (-6.0, 0.025)},
    ]
    for analysis, want in enumerate(expected):
        rows = stored_rows(out, analysis)
        got = {
            alid[int(i)]: (float(z), float(se))
            for i, z, se in zip(rows.variant_index, rows.z, rows.se, strict=True)
        }
        assert got.keys() == want.keys(), analysis
        for key, (z, se) in want.items():
            assert got[key][0] == pytest.approx(z, abs=1e-3), key
            assert got[key][1] == pytest.approx(se, rel=5e-3), key
    result = validate_store(out)
    assert result.ok, result.errors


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


# ── hg19 lift: the mapping's strand (issue #284) ──────────────────────────────
#
# The chain fixture mirrors chr2 (1-based p -> STRIDE - p + 1, alleles
# complemented) and leaves chr3 alone, so the expected values below come from
# the chain's own arithmetic and the hand-built ESI rows, not from the code.

_REVERSE_SNP = {"chr": "2", "snp_id": "rs284001", "bp": 1_000, "a1": "A", "a2": "G"}
_FORWARD_SNP = {"chr": "3", "snp_id": "rs284002", "bp": 1_000, "a1": "C", "a2": "T"}
_REVERSE_SNP_HG38_ALID = f"2:{STRAND_CHAIN_SIZE - 1_000 + 1}:C:T"
_FORWARD_SNP_HG38_ALID = "3:1000:C:T"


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


def test_trait_positions_that_mostly_fail_to_lift_refuse_the_build(tmp_path):
    """One probe in two unlifted is past the variant lift's threshold: refused."""
    from opengwasdb.build.liftover import LiftoverFailureError

    prefix = _write_trait_position_fixture(tmp_path, [1_000_000, 200_000])

    with pytest.raises(LiftoverFailureError, match="Trait-position"):
        build_ragged_from_besd(
            prefix, tmp_path / "out.opengwasdb", store_id="test", release_id="v1",
            source_build="hg19", association_coverage="cis_and_signals",
        )


