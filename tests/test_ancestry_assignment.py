"""Tracer tests for ancestry assignment (issue 062), its calibration (issue 064) and
store routing.

Exercises the whole chain on tiny synthetic data: reference loader → AF extraction
(oriented, palindromic-filtered) → NNLS mixture → multi-gate rule → Catalogue TSV;
then relabelling a Catalogue under new gates from its stored stats, and routing its
rows to a store by assigned or reported ancestry and genome coverage.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from opengwasdb.ancestry import (
    AncestryReference,
    Gates,
    assign_ancestry,
    assign_from_vcf,
    calibrate,
    catalogue_fieldnames,
    load_reference,
    write_catalogue,
)
from opengwasdb.ancestry.catalogue import BUILD_COLUMNS, CatalogueRow, read_catalogue
from opengwasdb.ancestry.routing import ROUTING_COLUMNS, finalize_catalogue, reported_to_superpop
from opengwasdb.cli.main import app
from opengwasdb.layouts.build_manifest import read_manifest
from opengwasdb.readers.gwas_vcf import write_regions_file

# Fine groups (two EUR subgroups + one AFR + one EAS) and their super-populations.
GROUPS = ["United Kingdom", "Finland", "Africa (West)", "Asia (East)"]
GROUP_TO_SUPERPOP = {
    "United Kingdom": "EUR",
    "Finland": "EUR",
    "Africa (West)": "AFR",
    "Asia (East)": "EAS",
}
N_VARIANTS = 40


def _reference_freqs() -> np.ndarray:
    """Distinct, well-separated frequency profiles per group (identifiable fit)."""
    rng = np.random.default_rng(20260710)
    return rng.uniform(0.05, 0.95, size=(N_VARIANTS, len(GROUPS)))


def _write_reference(tmp_path: Path, freqs: np.ndarray) -> tuple[Path, Path, list[str]]:
    """Write a tiny reference panel + group map; return (freqs, groups, alids)."""
    alids = [f"1:{1000 + i}:A:C" for i in range(N_VARIANTS)]
    freqs_path = tmp_path / "ref_freqs.tsv"
    header = ["alid", "chromosome", "position", "effect_allele", "other_allele", "rsid", *GROUPS]
    lines = ["\t".join(header)]
    for i, alid in enumerate(alids):
        chrom, pos, a1, a2 = alid.split(":")
        cells = [alid, chrom, pos, a1, a2, f"rs{i}", *[f"{f:.6g}" for f in freqs[i]]]
        lines.append("\t".join(cells))
    freqs_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    groups_path = tmp_path / "ancestry_groups.tsv"
    glines = ["group\tsuper_pop"] + [f"{g}\t{GROUP_TO_SUPERPOP[g]}" for g in GROUPS]
    groups_path.write_text("\n".join(glines) + "\n", encoding="utf-8")
    return freqs_path, groups_path, alids


@pytest.fixture
def reference(tmp_path) -> AncestryReference:
    freqs = _reference_freqs()
    freqs_path, groups_path, _alids = _write_reference(tmp_path, freqs)
    # maf_floor=0: keep every synthetic variant regardless of MAF.
    return load_reference(freqs_path, groups_path, maf_floor=0.0)


def _correlated_reference_freqs() -> np.ndarray:
    """A per-variant baseline plus per-group drift -- the shape a real panel has.

    `_reference_freqs` draws each group independently, which makes the fit
    maximally identifiable and is right for the mixture tests. It is wrong for
    the orientation tests: real populations agree about which allele is the
    common one, so a study correlates with the reference consensus at about
    +0.98 (measured +0.9992 on real data), where independent draws give only
    +0.54. Testing an orientation rule against a reference whose groups do not
    agree with each other would be testing it on data it will never see.
    """
    rng = np.random.default_rng(20260822)
    baseline = rng.uniform(0.05, 0.95, size=(N_VARIANTS, 1))
    drift = rng.normal(0.0, 0.08, size=(N_VARIANTS, len(GROUPS)))
    return np.clip(baseline + drift, 0.01, 0.99)


@pytest.fixture
def correlated_reference(tmp_path) -> AncestryReference:
    freqs_path, groups_path, _alids = _write_reference(
        tmp_path, _correlated_reference_freqs()
    )
    return load_reference(freqs_path, groups_path, maf_floor=0.0)


# --- reference loader ------------------------------------------------------


# --- AF extraction (moved to tests/test_readers.py, issue #21) -------------
#
# `extract_af_at_sites`'s orientation/palindrome/liftover behaviour is now
# `GwasVcfReader.extract_at_sites`'s, tested alongside the rest of the reader
# in `tests/test_readers.py`.


def _af_vcf(tmp_path: Path, rows: list[str]) -> Path:
    # AF and SE FORMAT fields: extract_at_sites (issue #21) is a combined AF+SE
    # lookup and drops a site missing either, so every row must carry both.
    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=AF,Number=A,Type=Float,Description="Allele frequency">\n'
        '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
        "##SAMPLE=<ID=S1,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
    )
    path = tmp_path / "study.vcf"
    path.write_text(header + "".join(rows), encoding="utf-8")
    return path


# --- mixture + gates -------------------------------------------------------


def _study_af(reference, weights: dict[str, float]) -> dict[str, float]:
    """Synthesize per-variant AF as a group mixture of reference frequencies."""
    b = np.zeros(reference.n_variants)
    for group, w in weights.items():
        b += w * reference.freqs[:, reference.groups.index(group)]
    return dict(zip(reference.alids.tolist(), b.tolist(), strict=True))


def _gates() -> Gates:
    return Gates(tau=0.90, delta=0.20, n_min=10, residual_max=0.05)


def test_admixed_is_unassigned(reference):
    study = _study_af(reference, {"United Kingdom": 0.5, "Africa (West)": 0.5})
    result = assign_ancestry(study, reference, _gates())
    assert result.assigned_ancestry is None
    assert result.gate_reason in {"proportion", "margin"}


# --- end-to-end via VCF ----------------------------------------------------


def _bgzip_index(vcf: Path) -> Path:
    """Compress + tabix-index a plain VCF via bcftools (what -R index-jumps need)."""
    import subprocess

    out = vcf.with_suffix(".vcf.gz")
    subprocess.run(
        ["bcftools", "view", str(vcf), "-Oz", "-o", str(out), "--write-index=tbi"],
        check=True,
        capture_output=True,
    )
    return out


def test_assign_from_vcf_end_to_end(tmp_path, reference):
    study = _study_af(reference, {"United Kingdom": 1.0})
    rows = []
    for alid, af in study.items():
        _chrom, pos, _a1, _a2 = alid.split(":")
        # REF=C ALT=A → canonical A1=A=ALT, AF unflipped.
        rows.append(f"1\t{pos}\t.\tC\tA\t.\tPASS\t.\tAF:SE\t{af:.6g}:0.1\n")
    vcf = _bgzip_index(_af_vcf(tmp_path, rows))
    regions = write_regions_file(reference.index.keys(), tmp_path / "regions.txt")
    result = assign_from_vcf(vcf, reference, _gates(), regions_file=regions)
    assert result.assigned_ancestry == "EUR"
    assert result.af_overlap == N_VARIANTS


# --- catalogue writer: superset of the build manifest ----------------------


def test_catalogue_is_manifest_superset(tmp_path, reference):
    study = _study_af(reference, {"United Kingdom": 1.0})
    assigned = assign_ancestry(study, reference, _gates())
    admixed = assign_ancestry(
        _study_af(reference, {"United Kingdom": 0.5, "Asia (East)": 0.5}), reference, _gates()
    )
    rows = [
        CatalogueRow("t1", "/data/t1.vcf.gz", "Trait One", 1000, "European", assigned),
        CatalogueRow("t2", "/data/t2.vcf.gz", "Trait Two", 2000, "Mixed", admixed),
    ]
    path = write_catalogue(
        tmp_path / "catalogue.tsv",
        rows,
        reference.superpops,
        catalogue_version="cat-v1",
        ancestry_reference_version="prive2022-hg38",
    )

    # Header carries build columns first, then annotations + version stamps.
    header = path.read_text().splitlines()[0].split("\t")
    assert header[:4] == BUILD_COLUMNS
    assert "assigned_ancestry" in header and "catalogue_version" in header
    assert catalogue_fieldnames(reference.superpops) == header

    # The Catalogue carries BUILD_COLUMNS (trait_id/file_path/trait_name/n)
    # plus its ancestry annotations, but is not on its own a complete build
    # manifest as of issue #17: stored_effect_scale is a genuinely separate
    # build input ancestry assignment never needs (it may run before a
    # study's effect scale is even resolved), so read_manifest correctly
    # rejects a Catalogue file until something adds that column
    # (opengwasdb.ancestry.subset does this when bridging into an actual
    # build).
    import csv

    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert [r["trait_id"] for r in rows] == ["t1", "t2"]
    assert rows[0]["file_path"] == "/data/t1.vcf.gz"
    assert rows[0]["n"] == "1000"
    with pytest.raises(ValueError, match="stored_effect_scale"):
        read_manifest(path)

    # Parked (non-EUR/Unassigned) analyses are present and labelled, not dropped.
    import csv

    with open(path, newline="", encoding="utf-8") as fh:
        records = list(csv.DictReader(fh, delimiter="\t"))
    assert records[0]["assigned_ancestry"] == "EUR"
    assert records[1]["assigned_ancestry"] == "Unassigned"
    assert records[0]["ancestry_assignment_method"] == "af_assigned"
    assert records[1]["ancestry_assignment_method"] == "unassigned"
    assert records[0]["catalogue_version"] == "cat-v1"


# --- EAF orientation (issue #115) ------------------------------------------
#
# The residual gate's comment has always named "mis-oriented AF" as one of the
# things it catches, and it does catch it. What it cannot do is say so: a
# flipped study, a corrupt AF column and a genuinely unusual cohort all come
# back as `gate_reason="residual"`, and only the first of those is something a
# curator can act on by excluding the source or reporting it upstream.
#
# Measured on the real `GCST003566` (chr22 against the Ancestry Reference
# Panel): residual 0.5788 as published, 0.0146 with the frequencies un-flipped,
# against a residual_max of 0.06. The correlation reads -0.9992 and +0.9992.


def test_catalogue_carries_the_orientation_evidence(tmp_path, correlated_reference):
    study = _study_af(correlated_reference, {"United Kingdom": 1.0})
    flipped = {alid: 1.0 - value for alid, value in study.items()}
    rows = [
        CatalogueRow("ok-study", "/tmp/a.vcf.gz", "A", 100, "European",
                     assign_ancestry(study, correlated_reference, _gates())),
        CatalogueRow("flipped-study", "/tmp/b.tsv.gz", "B", 100, "European",
                     assign_ancestry(flipped, correlated_reference, _gates()),
                     source_reader_capability="opengwasdb.gwas-ssf"),
    ]
    path = write_catalogue(
        tmp_path / "catalogue.tsv", rows, correlated_reference.superpops,
        catalogue_version="v1", ancestry_reference_version="test",
    )

    written = {r["trait_id"]: r for r in read_catalogue(path)}
    assert written["ok-study"]["eaf_orientation"] == "passed"
    assert written["flipped-study"]["eaf_orientation"] == "failed"
    assert float(written["flipped-study"]["eaf_orientation_r"]) < -0.9
    assert written["flipped-study"]["gate_reason"] == "eaf_orientation"
    # The capability travels with the row, so a Catalogue of non-GWAS-VCF
    # sources can drive a build (the builders' manifest reader reads it).
    assert written["flipped-study"]["source_reader_capability"] == "opengwasdb.gwas-ssf"
    assert written["ok-study"]["source_reader_capability"] == "opengwasdb.gwas-vcf"


# --- calibration: relabelling from stored stats (issue 064) ----------------

def _catalogue_row(
    trait_id, reported, assigned, dom_sp, dom_prop, margin, overlap=50000, residual=0.02
):
    """A synthetic Catalogue row: the columns calibration reads. Stored stats let a
    Catalogue be relabelled under new gates without any allele-frequency re-extraction."""
    return {
        "trait_id": trait_id,
        "file_path": f"/data/{trait_id}.vcf.gz",
        "trait_name": trait_id,
        "n": "1000",
        "assigned_ancestry": assigned,
        "reported_population": reported,
        "af_overlap": str(overlap),
        "nnls_residual": f"{residual:.6g}",
        "dominant_superpop": dom_sp,
        "dominant_proportion": f"{dom_prop:.6g}",
        "runner_up_margin": f"{margin:.6g}",
        "gate_reason": "ok" if assigned != "Unassigned" else "proportion",
        "catalogue_version": "cat-v1",
        "ancestry_reference_version": "prive2022-hg38",
        "gate_tau": "0.9",
        "gate_delta": "0.2",
        "gate_n_min": "20000",
        "gate_residual_max": "0.06",
    }


def _catalogue_rows():
    return [
        _catalogue_row("eur1", "European", "EUR", "EUR", 0.97, 0.9),
        _catalogue_row("eur2", "White European", "Unassigned", "EUR", 0.88, 0.7),  # below τ=0.9
        _catalogue_row("afr1", "African", "AFR", "AFR", 0.95, 0.85),
        _catalogue_row("mix1", "Mixed", "Unassigned", "EUR", 0.55, 0.1),
        _catalogue_row("eas1", "East Asian", "EAS", "EAS", 0.99, 0.95),
    ]


def _write_catalogue(tmp_path: Path, rows) -> Path:
    path = tmp_path / "catalogue.tsv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_normalise_reported():
    assert calibrate.normalise_reported("European") == "EUR"
    assert calibrate.normalise_reported("East Asian") == "EAS"
    assert calibrate.normalise_reported("Mixed") == "Mixed"
    assert calibrate.normalise_reported("African American") == "Mixed"  # admixed
    assert calibrate.normalise_reported("") == "Unknown"


def test_calibrate_cli_prints_crosstab_and_relabels(tmp_path):
    catalogue = _write_catalogue(tmp_path, _catalogue_rows())
    out = tmp_path / "relabelled.tsv"
    report = tmp_path / "disagreements.tsv"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "calibrate-ancestry",
            str(catalogue),
            "--tau",
            "0.85",
            "--delta",
            "0.2",
            "--out",
            str(out),
            "--report",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "reported\\assigned" in result.output
    assert "disagreements" in result.output
    assert report.exists() and out.exists()

    with open(out, newline="", encoding="utf-8") as fh:
        relabelled = {r["trait_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
    assert relabelled["eur2"]["assigned_ancestry"] == "EUR"  # admitted at τ=0.85
    assert relabelled["eur2"]["gate_tau"] == "0.85"


def test_calibration_leaves_an_unfitted_panel_frequency_row_as_it_was(tmp_path):
    """A row whose frequencies are the LD panel's was never fitted (ADR 0123): its zero
    overlap is no measurement, so new gates must not turn its declared ancestry into
    `Unassigned` beside a `source_trusted_no_af` method."""
    panel_row = {**_catalogue_row("pan1", "European", "EUR", "", 0.0, 0.0, overlap=0,
                                  residual=float("nan")),
                 "gate_reason": "panel_frequencies",
                 "ancestry_assignment_method": "source_trusted_no_af"}
    rows = [{**row, "ancestry_assignment_method": "af_assigned"} for row in _catalogue_rows()]
    out = tmp_path / "relabelled.tsv"

    result = CliRunner().invoke(app, [
        "calibrate-ancestry", str(_write_catalogue(tmp_path, [*rows, panel_row])),
        "--tau", "0.85", "--delta", "0.2", "--out", str(out),
        "--report", str(tmp_path / "disagreements.tsv")])

    assert result.exit_code == 0, result.output
    relabelled = {r["trait_id"]: r for r in read_catalogue(out)}
    assert relabelled["eur2"]["assigned_ancestry"] == "EUR", "fixture: the gates moved"
    assert {k: relabelled["pan1"][k] for k in (
        "assigned_ancestry", "gate_reason", "ancestry_assignment_method")} == {
        "assigned_ancestry": "EUR", "gate_reason": "panel_frequencies",
        "ancestry_assignment_method": "source_trusted_no_af"}


# --- store routing: reported fallback and the coverage gate ----------------


def test_reported_to_superpop():
    assert reported_to_superpop("European") == "EUR"
    assert reported_to_superpop("European (Sardinian)") == "EUR"
    assert reported_to_superpop("East Asian") == "EAS"
    assert reported_to_superpop("African American") == "AFR"
    assert reported_to_superpop("Hispanic or Latin American") == "AMR"
    assert reported_to_superpop("Iranian") == "MID"
    assert reported_to_superpop("Indian") == "SAS"
    assert reported_to_superpop("Mixed") is None
    assert reported_to_superpop("") is None


def test_finalize_catalogue_augments_and_tallies(tmp_path):
    cat = tmp_path / "catalogue.tsv"
    cat.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tassigned_ancestry\treported_population\n"
        "s1\t/d/s1.vcf.gz\tS1\t100\tEUR\tMixed\n"            # af-assigned, GW → keep
        "s2\t/d/s2.vcf.gz\tS2\t100\tUnassigned\tEuropean\n"  # fallback EUR, GW → keep
        "s3\t/d/s3.vcf.gz\tS3\t100\tUnassigned\tMixed\n"     # unroutable → drop (ancestry)
        "s4\t/d/s4.vcf.gz\tS4\t100\tEUR\tEuropean\n",        # af EUR but low cov → drop (coverage)
        encoding="utf-8",
    )
    cov = tmp_path / "coverage.tsv"
    cov.write_text(
        "trait_id\ttotal_variants\tn_autosomes\tfrac_largest_chrom\n"
        "s1\t6000000\t22\t0.09\n"
        "s2\t6000000\t22\t0.09\n"
        "s3\t6000000\t22\t0.09\n"
        "s4\t191000\t22\t0.08\n",
        encoding="utf-8",
    )
    out = tmp_path / "routed.tsv"
    tally = finalize_catalogue(cat, cov, out)
    assert tally == {"kept": 2, "dropped_ancestry": 1, "dropped_coverage": 1,
                     "reported_fallback": 1}

    rows = {r["trait_id"]: r for r in csv.DictReader(open(out), delimiter="\t")}
    for col in ROUTING_COLUMNS:
        assert col in rows["s1"]
    assert rows["s1"]["routing_ancestry"] == "EUR" and rows["s1"]["store_eligible"] == "True"
    assert rows["s2"]["routing_source"] == "reported-fallback"
    assert rows["s3"]["routing_ancestry"] == "" and rows["s3"]["store_eligible"] == "False"
    assert rows["s4"]["routing_ancestry"] == "EUR" and rows["s4"]["low_coverage"] == "True"
    assert rows["s4"]["store_eligible"] == "False"

    # Still carries the build manifest's own trait_id/file_path/trait_name/n
    # columns, though not on its own a complete build manifest as of issue
    # #17: stored_effect_scale is a genuinely separate build input ancestry
    # routing never needs.
    assert set(rows) == {"s1", "s2", "s3", "s4"}
    assert rows["s1"]["file_path"] == "/d/s1.vcf.gz"
