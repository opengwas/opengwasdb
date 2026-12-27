"""Tests for the assign-ancestry pipeline + CLI (issue 063).

Builds a tiny reference panel and a handful of synthetic (bgzipped, indexed)
GWAS-VCFs, then drives the whole Catalogue-annotation path — asserting parking of
non-EUR/Unassigned Analyses, version stamps, and that the output is independent of
worker count and reproducible.
"""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fork_order import CompletionOrder
from typer.testing import CliRunner

from opengwasdb.ancestry import (
    Gates,
    annotate_catalogue,
    load_reference,
    read_source_manifest,
)
from opengwasdb.ancestry import pipeline as ancestry_pipeline
from opengwasdb.ancestry.catalogue import read_catalogue
from opengwasdb.cli.main import app
from opengwasdb.readers.gwas_ssf import GWAS_SSF_CAPABILITY

GROUPS = ["United Kingdom", "Finland", "Africa (West)", "Asia (East)"]
GROUP_TO_SUPERPOP = {
    "United Kingdom": "EUR",
    "Finland": "EUR",
    "Africa (West)": "AFR",
    "Asia (East)": "EAS",
}
N_VARIANTS = 40


def _write_reference(tmp_path: Path) -> tuple[Path, Path, np.ndarray]:
    rng = np.random.default_rng(20260711)
    freqs = rng.uniform(0.05, 0.95, size=(N_VARIANTS, len(GROUPS)))
    alids = [f"1:{1000 + i}:A:C" for i in range(N_VARIANTS)]

    freqs_path = tmp_path / "ref_freqs.tsv"
    header = ["alid", "chromosome", "position", "effect_allele", "other_allele", "rsid", *GROUPS]
    lines = ["\t".join(header)]
    for i, alid in enumerate(alids):
        chrom, pos, a1, a2 = alid.split(":")
        lines.append(
            "\t".join([alid, chrom, pos, a1, a2, f"rs{i}", *[f"{f:.6g}" for f in freqs[i]]])
        )
    freqs_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    groups_path = tmp_path / "ancestry_groups.tsv"
    groups_path.write_text(
        "group\tsuper_pop\n" + "".join(f"{g}\t{GROUP_TO_SUPERPOP[g]}\n" for g in GROUPS),
        encoding="utf-8",
    )
    return freqs_path, groups_path, freqs


def _study_vcf(tmp_path: Path, name: str, freqs: np.ndarray, weights: dict[str, int]) -> Path:
    """A bgzipped+indexed GWAS-VCF whose AF is a group mixture of the reference."""
    b = np.zeros(N_VARIANTS)
    for group, w in weights.items():
        b += w * freqs[:, GROUPS.index(group)]
    b /= sum(weights.values())

    # AF and SE FORMAT fields: extract_at_sites (issue #21) is a combined AF+SE
    # lookup and drops a site missing either, so every row must carry both.
    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=AF,Number=A,Type=Float,Description="Allele frequency">\n'
        '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
        "##SAMPLE=<ID=S1,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
    )
    rows = "".join(
        f"1\t{1000 + i}\t.\tC\tA\t.\tPASS\t.\tAF:SE\t{b[i]:.6g}:0.1\n" for i in range(N_VARIANTS)
    )
    plain = tmp_path / f"{name}.vcf"
    plain.write_text(header + rows, encoding="utf-8")
    out = tmp_path / f"{name}.vcf.gz"
    subprocess.run(
        ["bcftools", "view", str(plain), "-Oz", "-o", str(out), "--write-index=tbi"],
        check=True,
        capture_output=True,
    )
    return out


def _gates() -> Gates:
    return Gates(tau=0.90, delta=0.20, n_min=10, residual_max=0.05)


@pytest.fixture
def scenario(tmp_path):
    freqs_path, groups_path, freqs = _write_reference(tmp_path)
    reference = load_reference(freqs_path, groups_path, maf_floor=0.0)
    studies = {
        "eur_clean": _study_vcf(tmp_path, "eur", freqs, {"United Kingdom": 1}),
        "afr_clean": _study_vcf(tmp_path, "afr", freqs, {"Africa (West)": 1}),
        "admixed": _study_vcf(tmp_path, "mix", freqs, {"United Kingdom": 1, "Asia (East)": 1}),
    }
    manifest = tmp_path / "source_manifest.tsv"
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\treported_population\tsource_genome_build"
    ]
    lines.append(f"eur1\t{studies['eur_clean']}\tEUR study\t1000\tEuropean\tGRCh38")
    lines.append(f"afr1\t{studies['afr_clean']}\tAFR study\t2000\tAfrican\tGRCh38")
    lines.append(f"mix1\t{studies['admixed']}\tMixed study\t3000\tMixed\tGRCh38")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path, reference, manifest, freqs_path, groups_path


# The scenario's three Analyses, and the order the fixture manifest lists them.
_SCENARIO_IDS = ["eur1", "afr1", "mix1"]
_SCENARIO_ORDER = CompletionOrder(len(_SCENARIO_IDS))
_REAL_ANNOTATE_ONE = ancestry_pipeline._annotate_one
#: Set by the test, so the worker below can recognise its Analysis: the pool
#: hands it the task, and the task carries no index of its own.
_INDEX_BY_SOURCE: dict[str, int] = {}


def _annotate_one_finishing_last(context: Any, task: tuple[str, str, str]) -> Any:
    """The pipeline's own worker, held so the first Analysis finishes last."""
    index = _INDEX_BY_SOURCE[task[0]]
    if index == 0:
        _SCENARIO_ORDER.wait_for_the_rest()
    result = _REAL_ANNOTATE_ONE(context, task)
    _SCENARIO_ORDER.claim(index)
    return result


def test_catalogue_keeps_input_order_when_the_first_analysis_finishes_last(
    scenario, monkeypatch
):
    """`fork_each` yields in completion order (#395): the Catalogue must not.

    The first Analysis is held until the other two have finished, so a pipeline
    that paired the pool's results with the manifest by position would give an
    Analysis another Analysis's Ancestry Assignment -- a confidently wrong
    label on a real cohort, invisible in the row order.
    """
    tmp_path, reference, manifest, _fp, _gp = scenario
    src = read_source_manifest(manifest)
    assert [row.trait_id for row in src] == _SCENARIO_IDS
    _SCENARIO_ORDER.reset()
    _INDEX_BY_SOURCE.update({row.file_path: i for i, row in enumerate(src)})
    monkeypatch.setattr(ancestry_pipeline, "_annotate_one", _annotate_one_finishing_last)

    rows = annotate_catalogue(
        src,
        reference,
        _gates(),
        tmp_path / "ordered.tsv",
        catalogue_version="cat-v1",
        ancestry_reference_version="prive2022-hg38",
        n_workers=len(_SCENARIO_IDS),
        reference_build="GRCh38",
    )

    assert [row.trait_id for row in rows] == _SCENARIO_IDS
    # The fit travels with its own Analysis: the first-listed is EUR, the
    # second AFR, and the admixed one is parked Unassigned.
    assert {row.trait_id: row.assignment.assigned_ancestry for row in rows} == {
        "eur1": "EUR",
        "afr1": "AFR",
        "mix1": None,
    }
    # Meaningful only if the pool really finished in another order: the
    # Analysis input order demands first is the one that finished last.
    finished = _SCENARIO_ORDER.order()
    assert sorted(finished) == list(range(len(_SCENARIO_IDS)))
    assert finished[-1] == 0


def _assign_ancestry_args(
    manifest: Path, catalogue: Path, freqs_path: Path, groups_path: Path, *extra: str
) -> list[str]:
    """The scenario's CLI arguments, plus any per-test *extra* flags."""
    return [
        "assign-ancestry",
        str(manifest),
        str(catalogue),
        "--ancestry-reference",
        str(freqs_path),
        "--ancestry-groups",
        str(groups_path),
        "--reference-build",
        "GRCh38",
        "--maf-floor",
        "0.0",
        "--tau",
        "0.90",
        "--delta",
        "0.20",
        "--n-min",
        "10",
        "--residual-max",
        "0.05",
        *extra,
    ]


def test_assign_ancestry_cli(scenario):
    tmp_path, _reference, manifest, freqs_path, groups_path = scenario
    catalogue = tmp_path / "catalogue.tsv"
    runner = CliRunner()
    result = runner.invoke(
        app,
        _assign_ancestry_args(
            manifest, catalogue, freqs_path, groups_path, "--catalogue-version", "cat-v1"
        ),
    )
    assert result.exit_code == 0, result.output
    import json

    summary = json.loads(result.output.strip().splitlines()[-1])
    assert summary["n_analyses"] == 3
    assert summary["n_assigned"] == 2  # EUR + AFR assigned; admixed parked
    assert summary["n_parked"] == 1
    assert summary["superpops"] == ["AFR", "EAS", "EUR"]

    # The Catalogue carries trait_id/file_path/trait_name/n (the build
    # manifest's own columns) plus its ancestry annotations, in order. It is
    # not, on its own, a complete build manifest as of issue #17:
    # stored_effect_scale is a genuinely separate build input ancestry
    # assignment never needs (opengwasdb.ancestry.subset stamps it on when
    # bridging a Catalogue subset into an actual build).
    header = catalogue.read_text().splitlines()[0].split("\t")
    assert header[:4] == ["trait_id", "file_path", "trait_name", "n"]
    assert "catalogue_version" in header and "ancestry_reference_version" in header

    rows = catalogue.read_text().splitlines()[1:]
    assert [r.split("\t")[0] for r in rows] == ["eur1", "afr1", "mix1"]


def _with_panel_frequencies(manifest: Path, cells: dict[str, tuple[str, str]]) -> Path:
    """`manifest` with `eaf_source` and `assigned_ancestry` columns, from `cells`
    (`{trait_id: (eaf_source, assigned_ancestry)}`); a row not named is blank in both."""
    header, *rows = manifest.read_text(encoding="utf-8").splitlines()
    lines = [header + "\teaf_source\tassigned_ancestry"]
    for row in rows:
        source, ancestry = cells.get(row.split("\t")[0], ("", ""))
        lines.append(f"{row}\t{source}\t{ancestry}")
    out = manifest.with_name("marked_" + manifest.name)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def test_a_catalogue_makes_no_fit_to_frequencies_that_are_the_panels(scenario, monkeypatch):
    """`afr1`'s frequencies fit AFR; marked as the LD panel's and declared EUR, its
    declaration stands unfitted and its file is never read; `mix1`, marked with no
    declaration, is Unassigned (ADR 0123). The Catalogue keeps the column, so a build
    from it records the marking too."""
    tmp_path, reference, manifest, freqs_path, groups_path = scenario
    marked = _with_panel_frequencies(manifest, {
        "afr1": ("reference_panel", "EUR"), "mix1": ("reference_panel", "")})
    read: list[str] = []

    def _counted(context: Any, task: tuple[str, str, str]) -> Any:
        read.append(task[0])
        return _REAL_ANNOTATE_ONE(context, task)

    monkeypatch.setattr(ancestry_pipeline, "_annotate_one", _counted)
    catalogue = tmp_path / "marked.tsv"

    result = CliRunner().invoke(app, _assign_ancestry_args(
        marked, catalogue, freqs_path, groups_path, "--n-workers", "1"))

    assert result.exit_code == 0, result.output
    rows = {r["trait_id"]: r for r in read_catalogue(catalogue)}
    assert {t: (r["assigned_ancestry"], r["ancestry_assignment_method"], r["gate_reason"],
                r["af_overlap"], r["eaf_source"]) for t, r in rows.items()} == {
        "eur1": ("EUR", "af_assigned", "ok", str(N_VARIANTS), "study"),
        "afr1": ("EUR", "source_trusted_no_af", "panel_frequencies", "0", "reference_panel"),
        "mix1": ("Unassigned", "unassigned", "panel_frequencies", "0", "reference_panel"),
    }
    assert read == [str(row.file_path) for row in read_source_manifest(manifest)[:1]]

    plain = tmp_path / "plain.tsv"
    assert CliRunner().invoke(app, _assign_ancestry_args(
        manifest, plain, freqs_path, groups_path)).exit_code == 0
    assert "eaf_source" not in read_catalogue(plain)[0], (
        "a manifest without the column writes a Catalogue without it")


def test_a_catalogue_refuses_a_declared_ancestry_outside_the_reference(scenario):
    tmp_path, reference, manifest, _fp, _gp = scenario
    marked = _with_panel_frequencies(manifest, {"afr1": ("reference_panel", "European")})

    with pytest.raises(ValueError, match="'afr1' declares ancestry 'European'"):
        annotate_catalogue(
            read_source_manifest(marked), reference, _gates(), tmp_path / "refused.tsv",
            catalogue_version="v", ancestry_reference_version="r", reference_build="GRCh38",
        )
    assert not (tmp_path / "refused.tsv").exists()


def test_read_source_manifest_falls_back_to_analysis_id_when_label_blank(tmp_path):
    """Ancestry manifests fall back to analysis_id when analysis_label is present but blank."""
    manifest = tmp_path / "blank_label.tsv"
    manifest.write_text(
        "analysis_id\tsource_file\tanalysis_label\tsample_size\tsource_genome_build\n"
        "eur1\t/build/eur.vcf.gz\t\t1000\thg38\n",
        encoding="utf-8",
    )

    rows = read_source_manifest(manifest)
    assert len(rows) == 1
    assert rows[0].trait_name == "eur1"


def test_cross_build_liftover_changes_coordinates_before_ancestry_fit(
    scenario, tmp_path, monkeypatch
):
    """The fixture genuinely has different coordinates on each build.

    Without the configured lift it has zero overlap; with the lift it reaches
    the existing ancestry fit. This is the silent-as-if-aligned #277 path, not
    merely an assertion that a CLI option was accepted.
    """
    _root, reference, manifest, _fp, _gp = scenario
    shifted_alids = np.array(
        [
            f"{chrom}:{int(pos) + 64620}:{a1}:{a2}"
            for alid in reference.alids
            for chrom, pos, a1, a2 in [alid.split(":")]
        ]
    )
    shifted = replace(
        reference,
        alids=shifted_alids,
        index={alid: i for i, alid in enumerate(shifted_alids)},
    )
    source = read_source_manifest(manifest)[0]
    source = replace(source, source_genome_build="hg19")

    class _Shift:
        def convert_coordinate(self, chrom, pos0):
            return [(chrom, pos0 + 64620, "+", 0)]

    monkeypatch.setattr("opengwasdb.ancestry.pipeline.load_liftover", lambda **_kwargs: _Shift())
    chain = tmp_path / "fixture.chain.gz"
    chain.write_bytes(b"fake chain: loader is replaced by deterministic fixture")

    rows = annotate_catalogue(
        [source],
        shifted,
        _gates(),
        tmp_path / "lifted.tsv",
        catalogue_version="cat-v1",
        ancestry_reference_version="ref-hg38",
        reference_build="GRCh38",
        chain_file=chain,
    )

    assert rows[0].assignment.af_overlap == N_VARIANTS, "fixture must exercise moved sites"
    assert rows[0].assignment.assigned_ancestry == "EUR"


def test_cross_build_requires_configured_supported_liftover(scenario, tmp_path):
    _root, reference, manifest, _fp, _gp = scenario
    rows = read_source_manifest(manifest)
    cross_build = [
        type(row)(**{**row.__dict__, "source_genome_build": "hg19"}) for row in rows[:1]
    ]

    with pytest.raises(ValueError, match="--chain-file"):
        annotate_catalogue(
            cross_build,
            reference,
            _gates(),
            tmp_path / "missing-chain.tsv",
            catalogue_version="cat-v1",
            ancestry_reference_version="ref",
            reference_build="hg38",
        )

    unsupported = [
        type(cross_build[0])(
            **{
                **cross_build[0].__dict__,
                "source_reader_capability": GWAS_SSF_CAPABILITY,
            }
        )
    ]
    chain = tmp_path / "fake.chain.gz"
    chain.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="unsupported.*opengwasdb.gwas-ssf"):
        annotate_catalogue(
            unsupported,
            reference,
            _gates(),
            tmp_path / "unsupported.tsv",
            catalogue_version="cat-v1",
            ancestry_reference_version="ref",
            reference_build="hg38",
            chain_file=chain,
        )


