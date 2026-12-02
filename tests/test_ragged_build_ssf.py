"""Integration test for the ragged GWAS-SSF builder (ticket 074).

Mirrors tests/test_ragged_build_besd.py's structure -- build_ragged_from_ssf
is the BESD builder's sibling for filtered GWAS-SSF sources.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest
from cli_output import normalize_cli_output
from stored_rows import stored_rows

from opengwasdb.layouts.ragged.build_ssf import build_ragged_from_ssf as real_build_ragged_from_ssf
from opengwasdb.store_reader.csr import RaggedCSRReader
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation import validate_store
from opengwasdb.variants.axis import VariantAxis
from tests.ssf_builds import build_ragged_from_ssf, declare_scale

_SSF_HEADER = [
    "chromosome",
    "base_pair_location",
    "effect_allele",
    "other_allele",
    "beta",
    "standard_error",
    "effect_allele_frequency",
    "rsid",
    "variant_id",
]


def _write_filtered(path: Path, rows: list[dict]) -> None:
    """Rows under GWAS-SSF's columns, then any other column the first row names
    (a harmoniser's `hm_code`)."""
    header = _SSF_HEADER + [name for name in (rows[0] if rows else {}) if name not in _SSF_HEADER]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join(str(row.get(col, "")) for col in header) + "\n")


#: Every column the Ragged SSF builder's manifest may carry, in written order.
_MANIFEST_HEADER = [
    "analysis_index",
    "analysis_id",
    "trait_id",
    "analysis_label",
    "trait_ontology_id",
    "trait_ontology_label",
    "trait_chr",
    "trait_bp",
    "n",
    "tissue",
    "context",
    "mhc",
    "filtered_file",
    "source_genome_build",
    "original_sd_method",
    "original_sd",
]


def _write_one_association(filtered_dir: Path, name: str = "trait_a.tsv.gz") -> None:
    """One unambiguous association, for tests about the manifest rather than the rows."""
    _write_filtered(
        filtered_dir / name,
        [
            {
                "chromosome": "1",
                "base_pair_location": 100_000,
                "effect_allele": "A",
                "other_allele": "G",
                "beta": 1.0,
                "standard_error": 0.5,
                "rsid": "rs1",
            },
        ],
    )


def _write_manifest(path: Path, rows: list[dict]) -> None:
    header = _MANIFEST_HEADER
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join(str(row.get(col, "")) for col in header) + "\n")


def _make_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Two analyses sharing one variant (1:100000:A:G).

    trait_a (analysis_index 0):
      row1: chr1:100000 A/G, beta=1.0 se=0.5, rsid=rs1        -> A canonical, no flip, z=2.0
      row2: chr1:200000 G/A, beta=1.0 se=0.25, rsid=rs2       -> A canonical (A<G), flip, z=-4.0
      row3: chr1:300000 C/T, beta=1.0 se=NA (unparseable)     -> dropped
      row4: chr1:400000 C/T, beta=1.0 se=0 (non-positive)     -> dropped
      row5: chr1:600000 C/T, beta=inf se=0.5 (non-finite beta) -> dropped

    trait_b (analysis_index 1):
      row1: chr2:500000 C/T, beta=2.0 se=0.5, rsid="" variant_id=rs5fb
            -> no flip, z=4.0, rsid via fallback
      row2: chr1:100000 A/G, beta=0.5 se=0.25, no rsid
            -> same variant as trait_a row1, no flip, z=2.0
    """
    filtered_dir = tmp_path / "filtered"
    filtered_dir.mkdir()

    _write_filtered(
        filtered_dir / "trait_a.tsv.gz",
        [
            {
                "chromosome": "1",
                "base_pair_location": 100_000,
                "effect_allele": "A",
                "other_allele": "G",
                "beta": 1.0,
                "standard_error": 0.5,
                "rsid": "rs1",
            },
            {
                "chromosome": "1",
                "base_pair_location": 200_000,
                "effect_allele": "G",
                "other_allele": "A",
                "beta": 1.0,
                "standard_error": 0.25,
                "rsid": "rs2",
            },
            {
                "chromosome": "1",
                "base_pair_location": 300_000,
                "effect_allele": "C",
                "other_allele": "T",
                "beta": 1.0,
                "standard_error": "NA",
            },
            {
                "chromosome": "1",
                "base_pair_location": 400_000,
                "effect_allele": "C",
                "other_allele": "T",
                "beta": 1.0,
                "standard_error": 0.0,
            },
            {
                "chromosome": "1",
                "base_pair_location": 600_000,
                "effect_allele": "C",
                "other_allele": "T",
                "beta": "inf",
                "standard_error": 0.5,
            },
        ],
    )
    _write_filtered(
        filtered_dir / "trait_b.tsv.gz",
        [
            {
                "chromosome": "2",
                "base_pair_location": 500_000,
                "effect_allele": "C",
                "other_allele": "T",
                "beta": 2.0,
                "standard_error": 0.5,
                "variant_id": "rs5fb",
            },
            {
                "chromosome": "1",
                "base_pair_location": 100_000,
                "effect_allele": "A",
                "other_allele": "G",
                "beta": 0.5,
                "standard_error": 0.25,
            },
        ],
    )

    manifest = tmp_path / "manifest.tsv"
    _write_manifest(
        manifest,
        [
            {
                "analysis_index": 0,
                "analysis_id": "trait_a",
                "trait_id": "T1",
                "analysis_label": "GENE1",
                "trait_ontology_id": "ENSEMBL:ENSG00001",
                "trait_ontology_label": "Ensembl",
                "trait_chr": "1",
                "trait_bp": 150_000,
                "n": 5000,
                "tissue": "Liver",
                "context": "",
                "mhc": "FALSE",
                "filtered_file": "trait_a.tsv.gz",
                "source_genome_build": "GRCh38",
            },
            {
                "analysis_index": 1,
                "analysis_id": "trait_b",
                "trait_id": "T2",
                "analysis_label": "GENE2",
                "trait_ontology_id": "ENSEMBL:ENSG00002",
                "trait_ontology_label": "Ensembl",
                "trait_chr": "2",
                "trait_bp": 500_000,
                "n": 6000,
                "tissue": "Blood",
                "context": "",
                "mhc": "FALSE",
                "filtered_file": "trait_b.tsv.gz",
                "source_genome_build": "GRCh38",
            },
        ],
    )
    return manifest, filtered_dir


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_ragged_build_requires_an_association_coverage(tmp_path):
    """A Ragged Store is the only layout that can hold any of the four values,
    so no default is right: the layout constant `cis_and_signals` is what
    mislabelled OGS-00006 and the eQTLGen cis Stores (issue #298)."""
    manifest, filtered_dir = _make_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"

    with pytest.raises(TypeError, match="association_coverage"):
        build_ragged_from_ssf(
            manifest, filtered_dir, out, store_id="test", release_id="v1"
        )

    assert not out.exists()


def test_a_ragged_ssf_build_reads_back_at_0_3_0(tmp_path):
    """The builder <-> reader round trip at format 0.3.0, the format a build
    given no byte genome writes: each value worked by hand from `_make_fixture`."""
    manifest, filtered_dir = _make_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"
    build_ragged_from_ssf(
        manifest, filtered_dir, out, store_id="test", release_id="v1",
        association_coverage="cis_and_signals",
    )
    assert StoreManifest.load(out).format_version == "0.3.0"

    csr = RaggedCSRReader(out)
    assert csr.n_analyses == 2
    assert csr.n_associations == 4

    a0 = stored_rows(out, 0)
    a1 = stored_rows(out, 1)
    assert len(a0.variant_index) == 2  # the three malformed rows were dropped
    assert len(a1.variant_index) == 2

    # trait_a row1: A canonical (A<G), no flip, beta/se = 1.0/0.5 = 2.0
    variants = VariantAxis(out).all()
    alid_by_index = {v.variant_index: v.alid for v in variants}
    a0_z = dict(zip((alid_by_index[int(i)] for i in a0.variant_index), a0.z, strict=True))
    a0_se = dict(zip((alid_by_index[int(i)] for i in a0.variant_index), a0.se, strict=True))
    assert a0_z["1:100000:A:G"] == pytest.approx(2.0, rel=5e-3)
    assert a0_se["1:100000:A:G"] == pytest.approx(0.5, rel=5e-3)
    # trait_a row2: G/A -> A canonical -> flip -> z = -(1.0/0.25) = -4.0; se unaffected by flip
    assert a0_z["1:200000:A:G"] == pytest.approx(-4.0, rel=5e-3)
    assert a0_se["1:200000:A:G"] == pytest.approx(0.25, rel=5e-3)

    a1_z = dict(zip((alid_by_index[int(i)] for i in a1.variant_index), a1.z, strict=True))
    a1_se = dict(zip((alid_by_index[int(i)] for i in a1.variant_index), a1.se, strict=True))
    assert a1_z["2:500000:C:T"] == pytest.approx(4.0, rel=5e-3)
    assert a1_se["2:500000:C:T"] == pytest.approx(0.5, rel=5e-3)
    assert a1_z["1:100000:A:G"] == pytest.approx(2.0, rel=5e-3)  # shared variant
    assert a1_se["1:100000:A:G"] == pytest.approx(0.25, rel=5e-3)

    rsid_by_alid = {v.alid: v.rsid for v in variants}
    assert rsid_by_alid["1:100000:A:G"] == "rs1"  # from trait_a's rsid column
    assert rsid_by_alid["1:200000:A:G"] == "rs2"
    assert rsid_by_alid["2:500000:C:T"] == "rs5fb"  # rsid column blank, variant_id fallback
    result = validate_store(out)
    assert result.ok, result.errors


def _build_with_scale_column(tmp_path, scale: str | None, method: str):
    """The package's own build over `_make_fixture`'s manifest, with the scale and
    method it states (a scale of None leaves the column out)."""
    manifest, filtered_dir = _make_fixture(tmp_path)
    with open(manifest, encoding="utf-8") as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh]
    header = rows[0]
    at = header.index("original_sd_method")
    extra = [] if scale is None else ["stored_effect_scale"]
    manifest.write_text(
        "\n".join(
            "\t".join(
                [*row[:at], method if i else "original_sd_method", *row[at + 1:],
                 *(extra if not i else [scale] * len(extra))]
            )
            for i, row in enumerate(rows)
        ) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.opengwasdb"
    real_build_ragged_from_ssf(
        manifest, filtered_dir, out, store_id="test", release_id="v1",
        association_coverage="cis_and_signals",
    )
    return out


@pytest.mark.parametrize("scale", [None])
def test_a_scale_the_manifest_does_not_declare_is_refused(tmp_path, scale):
    """The build assumes no scale: an unknown or absent one is refused, naming the
    Analysis, before anything is written (issue #366)."""
    with pytest.raises(ValueError, match=r"analysis 'trait_a'.*stored_effect_scale"):
        _build_with_scale_column(tmp_path, scale, "declared_standardised")
    assert not (tmp_path / "out.opengwasdb").exists()


@pytest.mark.parametrize("method", [""])
def test_an_sd_row_with_no_standardising_method_is_refused_by_name(tmp_path, method):
    """Ragged SSF used to default the scale to `sd` and read a blank method as
    divisor 1.0, building an undivided Analysis labelled SD Units (issue #366,
    ADR 0084)."""
    with pytest.raises(ValueError, match=r"analysis 'trait_a'.*SD Units need a rescaling"):
        _build_with_scale_column(tmp_path, "sd", method)
    assert not (tmp_path / "out.opengwasdb").exists()


def test_non_dense_analysis_index_fails_loudly(tmp_path):
    filtered_dir = tmp_path / "filtered"
    filtered_dir.mkdir()
    _write_one_association(filtered_dir)
    manifest = tmp_path / "manifest.tsv"
    # analysis_index jumps 0 -> 2, not dense.
    _write_manifest(
        manifest,
        [
            {"analysis_index": 0, "analysis_id": "trait_a", "trait_id": "T1",
             "filtered_file": "trait_a.tsv.gz", "source_genome_build": "GRCh38"},
            {"analysis_index": 2, "analysis_id": "trait_b", "trait_id": "T2",
             "filtered_file": "trait_a.tsv.gz", "source_genome_build": "GRCh38"},
        ],
    )
    out = tmp_path / "out.opengwasdb"

    with pytest.raises(ValueError, match="analysis_index must be 0..n-1"):
        build_ragged_from_ssf(
            manifest, filtered_dir, out, store_id="test", release_id="v1",
            association_coverage="cis_and_signals",
        )


def _invoke_cli_build(manifest, filtered_dir, out, *extra: str):
    """Run `build-ragged-ssf` through the CLI, with whatever options a test adds."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    declare_scale(manifest)
    return CliRunner().invoke(
        app,
        [
            "build-ragged-ssf",
            str(manifest),
            str(filtered_dir),
            str(out),
            "--admission-record", f"{out}.admission",
            "--store-id", "cli-test",
            "--release-id", "v1",
            *extra,
        ],
    )


def test_cli_build_ragged_ssf_refuses_to_guess_the_coverage(tmp_path):
    manifest, filtered_dir = _make_fixture(tmp_path)
    out = tmp_path / "out.opengwasdb"

    result = _invoke_cli_build(manifest, filtered_dir, out)

    assert result.exit_code != 0
    # Rich wraps and styles the missing-option error under CI's colour terminal.
    assert "--association-coverage" in normalize_cli_output(result.output)
    assert not out.exists()


def test_emptied_analysis_keeps_its_slot_and_scope(tmp_path):
    """issue #101's dedupe can empty an entire analysis: when an analysis's
    rows all resolve to conflicting duplicates, none survives -- but it must
    still occupy its CSR slot and analyses.tsv row. Skipping it would shift
    every later analysis's associations onto the wrong analysis, silently."""
    from opengwasdb.store_reader.analyses import read_analyses
    from opengwasdb.validation import validate_store

    filtered_dir = tmp_path / "filtered"
    filtered_dir.mkdir()
    _write_filtered(
        filtered_dir / "conflict.tsv.gz",
        [
            {
                "chromosome": "1", "base_pair_location": 100_000,
                "effect_allele": "A", "other_allele": "G",
                "beta": 1.0, "standard_error": 0.5,
            },
            {
                "chromosome": "1", "base_pair_location": 100_000,
                "effect_allele": "A", "other_allele": "G",
                "beta": -1.0, "standard_error": 0.5,
            },
        ],
    )
    _write_filtered(
        filtered_dir / "healthy.tsv.gz",
        [
            {
                "chromosome": "2", "base_pair_location": 500_000,
                "effect_allele": "C", "other_allele": "T",
                "beta": 2.0, "standard_error": 0.5,
                "effect_allele_frequency": 0.25,
            },
        ],
    )
    manifest = tmp_path / "manifest.tsv"
    _write_manifest(
        manifest,
        [
            {"analysis_index": 0, "analysis_id": "conflict_trait",
             "filtered_file": "conflict.tsv.gz", "source_genome_build": "GRCh38"},
            {"analysis_index": 1, "analysis_id": "healthy_trait",
             "filtered_file": "healthy.tsv.gz", "source_genome_build": "GRCh38"},
        ],
    )
    out = tmp_path / "out.opengwasdb"
    result = build_ragged_from_ssf(
        manifest, filtered_dir, out, store_id="test", release_id="v1",
        association_coverage="cis_and_signals",
    )
    assert result.n_analyses == 2
    assert result.n_associations == 1  # only the healthy analysis survives
    csr = RaggedCSRReader(out)
    assert csr.n_analyses == 2
    assert len(stored_rows(out, 0).variant_index) == 0
    a1 = stored_rows(out, 1)  # its rows must not have shifted onto slot 0
    assert len(a1.variant_index) == 1
    assert a1.z[0] == pytest.approx(4.0, rel=5e-3)
    assert a1.eaf[0] == pytest.approx(0.25, rel=5e-3)
    scopes = {r["analysis_id"]: r["eaf_scope"] for r in read_analyses(out / "analyses.tsv").rows}
    assert scopes == {"conflict_trait": "absent", "healthy_trait": "association"}
    assert validate_store(out).ok


def _one_analysis(tmp_path: Path, rows: list[dict], **manifest: str) -> tuple[Path, Path]:
    """A one-Analysis build input: ``rows`` in one filtered file, and its manifest."""
    filtered_dir = tmp_path / "filtered"
    filtered_dir.mkdir()
    _write_filtered(filtered_dir / "trait.tsv.gz", rows)
    header = ["analysis_index", "analysis_id", "filtered_file", *manifest]
    path = tmp_path / "manifest.tsv"
    path.write_text(
        "\t".join(header) + "\n" + "\t".join(["0", "trait", "trait.tsv.gz", *manifest.values()])
        + "\n",
        encoding="utf-8",
    )
    return path, filtered_dir


def test_a_declared_build_other_than_grch38_is_refused_without_a_chain_file(tmp_path):
    """A GRCh37 source is lifted (#386), by a chain the build must be given."""
    manifest, filtered_dir = _one_analysis(tmp_path, [{
        "chromosome": "1", "base_pair_location": 100_000, "effect_allele": "A",
        "other_allele": "G", "beta": 1.0, "standard_error": 0.5,
    }], source_genome_build="GRCh37")
    with pytest.raises(
        ValueError, match=r"analysis 'trait' declares source_genome_build hg19.*--chain-file"
    ):
        build_ragged_from_ssf(
            manifest, filtered_dir, tmp_path / "out.opengwasdb", store_id="t",
            release_id="v1", association_coverage="cis_and_signals",
        )


@pytest.mark.parametrize("declared", [{"source_genome_build": ""}], ids=["blank"])
def test_a_row_declaring_no_build_is_refused_naming_its_analysis(tmp_path, declared):
    """A Ragged SSF Store is one build, and every source declares its own: a
    row with no `source_genome_build` is refused, not read as GRCh38."""
    manifest, filtered_dir = _one_analysis(tmp_path, [{
        "chromosome": "1", "base_pair_location": 100_000, "effect_allele": "A",
        "other_allele": "G", "beta": 1.0, "standard_error": 0.5,
    }], **declared)
    out = tmp_path / "out.opengwasdb"
    with pytest.raises(ValueError, match="analysis 'trait' declares no source_genome_build"):
        build_ragged_from_ssf(
            manifest, filtered_dir, out,
            store_id="t", release_id="v1", association_coverage="cis_and_signals",
        )
    assert not out.exists()
