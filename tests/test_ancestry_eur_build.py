"""Build a EUR Hybrid store from an Analysis Catalogue subset (issue 065).

The Catalogue is a superset of the build manifest, so selecting EUR is a pure row
filter. The unchanged build-hybrid consumes it; per-Analysis Assigned Ancestry
rides straight into the store's ``analyses.tsv`` as part of the build (issue #22),
and release-level Catalogue provenance is folded into ``manifest.json``.
Non-EUR/Unassigned Analyses are absent from the store (still parked in the
Catalogue).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from opengwasdb.ancestry.subset import build_hybrid_from_catalogue, subset_catalogue
from opengwasdb.cli.main import app
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.variants.dbsnp import DbsnpError


def _ancestry_map(store: Path) -> dict[str, str]:
    """Return {analysis_id: assigned_ancestry} from the store's analyses.tsv."""
    return {row["analysis_id"]: row["assigned_ancestry"] for row in read_analyses(
        store / "analyses.tsv"
    ).rows}


# hg19 coordinates that liftover to the hybrid fixture's hg38 ALIDs.
HG19_POS_1 = 100_000
HG19_POS_2 = 1_000_000
HG19_POS_3 = 1_500_000
HG38_ALID_1 = "1:100000:A:G"  # on-panel → Dense Component
HG38_ALID_3 = "1:1564620:A:G"  # on-panel → Dense Component


def _vcf(tmp_path: Path, name: str) -> Path:
    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">\n'
        '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
        '##FORMAT=<ID=EZ,Number=A,Type=Float,Description="Z-score">\n'
        "##SAMPLE=<ID=STUDY1,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1\n"
    )
    rows = (
        f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"
        f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"
        f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE\t0.6:0.2\n"
    )
    path = tmp_path / f"{name}.vcf"
    path.write_text(header + rows, encoding="utf-8")
    return path


def _panel(tmp_path: Path) -> Path:
    panel = tmp_path / "panel.txt"
    panel.write_text(f"{HG38_ALID_1}\n{HG38_ALID_3}\n", encoding="utf-8")
    return panel


def _catalogue(tmp_path: Path) -> Path:
    """A Catalogue with two EUR, one AFR, and one Unassigned Analysis."""
    vcfs = {name: _vcf(tmp_path, name) for name in ("eur_a", "eur_b", "afr_c", "unassigned_d")}
    header = [
        "trait_id",
        "file_path",
        "trait_name",
        "n",
        "assigned_ancestry",
        "reported_population",
        "ancestry_prop_EUR",
        "ancestry_prop_AFR",
        "catalogue_version",
        "ancestry_reference_version",
    ]
    ver = ["cat-v1", "prive2022-hg38"]
    rows = [
        ["eur_a", str(vcfs["eur_a"]), "EUR A", "1000", "EUR", "European", "0.95", "0.02", *ver],
        ["eur_b", str(vcfs["eur_b"]), "EUR B", "1200", "EUR", "European", "0.91", "0.04", *ver],
        ["afr_c", str(vcfs["afr_c"]), "AFR C", "900", "AFR", "African", "0.03", "0.92", *ver],
        [
            "und_d", str(vcfs["unassigned_d"]), "Und", "800", "Unassigned", "Mixed",
            "0.4", "0.4", *ver,
        ],
    ]
    path = tmp_path / "catalogue.tsv"
    path.write_text(
        "\t".join(header) + "\n" + "\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8"
    )
    return path


def test_legacy_unassigned_catalogue_subset_records_failed_assignment(tmp_path):
    """A pre-#86 Catalogue has no method column, but still records that its
    Unassigned rows came from an attempted AF assignment whose gates failed."""
    manifest = tmp_path / "unassigned_manifest.tsv"
    subset_catalogue(
        _catalogue(tmp_path),
        manifest,
        ancestry="Unassigned",
        stored_effect_scale="sd",
        original_sd_method="declared_standardised",
    )

    from opengwasdb.layouts.build_manifest import read_manifest

    loaded = read_manifest(manifest)
    assert [row.trait_id for row in loaded] == ["und_d"]
    assert loaded[0].metadata.ancestry_assignment_method == "unassigned"


def test_build_hybrid_from_catalogue_cli(tmp_path):
    catalogue = _catalogue(tmp_path)
    store = tmp_path / "eur_cli.opengwasdb"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "build-hybrid-from-catalogue",
            str(catalogue),
            str(store),
            "--reference-panel",
            str(_panel(tmp_path)),
            "--admission-record",
            str(tmp_path / "admission"),
            "--store-id",
            "eur-store",
            "--release-id",
            "v1",
            "--stored-effect-scale",
            "sd",
            "--original-sd-method",
            "declared_standardised",
        ],
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output.strip().splitlines()[-1])
    assert summary["ancestry"] == "EUR"
    assert summary["n_kept"] == 2 and summary["n_total"] == 4
    assert _ancestry_map(store) == {"eur_a": "EUR", "eur_b": "EUR"}
    # The record is where the caller named it, and not beside the Store.
    assert (tmp_path / "admission" / "admission.json").is_file()
    assert not (tmp_path / "eur_cli.opengwasdb.admission").exists()


def test_unpaired_catalogue_reference_does_not_write_the_filtered_manifest(
    tmp_path: Path,
) -> None:
    out = tmp_path / "existing.opengwasdb"
    out.mkdir()
    previous = out / "previous"
    previous.write_bytes(b"previous store")
    manifest = out.with_suffix(".manifest.tsv")
    manifest.write_bytes(b"previous manifest")

    with pytest.raises(DbsnpError, match="--dbsnp.*--byte-genome"):
        build_hybrid_from_catalogue(
            tmp_path / "absent.tsv", out,
            reference_panel=tmp_path / "panel.txt", store_id="cpra", release_id="r1",
            stored_effect_scale="sd", original_sd_method="declared_standardised",
            overwrite=True, byte_genome=tmp_path / "reference",
        )
    assert previous.read_bytes() == b"previous store"
    assert manifest.read_bytes() == b"previous manifest"
    assert sorted(tmp_path.iterdir()) == sorted([out, manifest])
