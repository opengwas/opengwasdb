"""Ancestry-matched completion (issue 066).

On a mixed store, only Analyses whose Assigned Ancestry matches the applied panel
are imputed; the rest stay observed-only and declare none of the completion they did
not get. `derive_impute_analysis_ids` (ADR 0028, issue #108) decides which Analyses a
panel may impute: an ancestry label it cannot map matches nothing, never everything.

Each trait observes six panel SNPs; the LD block adds a panel-only SNP
(1:1264620:C:T, in no VCF) as a genuine imputation target — enough observed points
to survive the imputation quality fit's outlier removal. Only the
panel-ancestry-matching trait may fill that target.

hg19 → hg38 anchors (all A/G): 100000→100000, 700000→764620, 900000→964620,
1100000→1164620, 1300000→1364620, 1500000→1564620.
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import pytest
from test_hybrid_completion import build_over_panel

from opengwasdb.completion.ancestry_filter import (
    AncestryFilterError,
    canonical_ancestry,
    derive_impute_analysis_ids,
)
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.hybrid.complete import complete_hybrid_store
from opengwasdb.store_reader.analyses import read_analyses


def _analyses_by_id(store: Path) -> dict[str, dict[str, str]]:
    return {row["analysis_id"]: row for row in read_analyses(store / "analyses.tsv").rows}

PANEL_ALIDS = [
    "1:100000:A:G",
    "1:764620:A:G",
    "1:964620:A:G",
    "1:1164620:A:G",
    "1:1364620:A:G",
    "1:1564620:A:G",
]


def _vcf(tmp_path: Path, name: str) -> Path:
    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">\n'
        '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
        '##FORMAT=<ID=EZ,Number=A,Type=Float,Description="Z-score">\n'
        "##SAMPLE=<ID=S,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
    )
    # Six observed panel SNPs (enough points to survive outlier removal in the
    # imputation quality fit). The target 1:1264620 is panel-only (in no VCF).
    rows = [
        "1\t100000\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",
        "1\t700000\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.4\n",
        "1\t900000\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.5:0.3\n",
        "1\t1100000\t.\tA\tG\t.\tPASS\t.\tES:SE\t0.6:0.2\n",
        "1\t1300000\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.2:0.3\n",
        "1\t1500000\t.\tA\tG\t.\tPASS\t.\tES:SE\t0.9:0.25\n",
    ]
    p = tmp_path / f"{name}.vcf"
    p.write_text(header + "".join(rows), encoding="utf-8")
    return p


def _write_ld_block(block_dir: Path, block_name: str, snps, rho: float = 0.7) -> None:
    """Write a flat LD block with a strong equicorrelation matrix (rho off-diagonal).

    Equicorrelation gives a dominant top eigenvector, so imputation of the held-out
    panel SNP reliably fills — unlike a random matrix, whose weak structure the
    elastic-net kernel collapses to a rejected (NaN) fit.
    """
    block_dir.mkdir(parents=True, exist_ok=True)
    n = len(snps)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    for alid, eaf, bp in snps:
        chrom, _pos, a1, a2 = alid.split(":")
        lines.append(f"{chrom}\t{alid}\t{a2}\t{a1}\t{eaf}\t{bp}")
    (block_dir / f"{block_name}.tsv").write_text("\n".join(lines) + "\n")
    ld = np.full((n, n), rho)
    np.fill_diagonal(ld, 1.0)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        for row in ld:
            gz.write(("\t".join(f"{v:.6f}" for v in row) + "\n").encode())
    (block_dir / f"{block_name}.unphased.vcor1.gz").write_bytes(buf.getvalue())


def _make_ld_panel(tmp_path: Path) -> Path:
    root = tmp_path / "ld_panel"
    _write_ld_block(
        root / "EUR" / "1", "100000-1600000",
        [
            ("1:100000:A:G", 0.35, 100_000),
            ("1:764620:A:G", 0.30, 764_620),
            ("1:964620:A:G", 0.40, 964_620),
            ("1:1164620:A:G", 0.42, 1_164_620),
            ("1:1264620:C:T", 0.40, 1_264_620),  # panel-only → imputation target
            ("1:1364620:A:G", 0.44, 1_364_620),
            ("1:1564620:A:G", 0.45, 1_564_620),
        ],
    )
    return root


def _build_source(tmp_path: Path, ancestry: dict[str, str]) -> Path:
    vcfs = {name: _vcf(tmp_path, name) for name in ancestry}
    manifest = tmp_path / "manifest.tsv"
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        "\tassigned_ancestry"
    ]
    for name, anc in ancestry.items():
        lines.append(f"{name}\t{vcfs[name]}\t{name}\t1000\tsd\tdeclared_standardised\t{anc}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return build_over_panel(tmp_path, manifest, PANEL_ALIDS)


def test_an_excluded_analysis_declares_none_of_the_completion_it_did_not_get(tmp_path):
    """The metadata of an ancestry-excluded Analysis must describe its own cells.

    The blocks are imputed for every Analysis and the ancestry-match filter is
    applied afterwards, so a nonmatching Analysis arrives at the writer with
    both fills and completion-quality rows. Dropping only the fills left
    `completion_n_imputed_total` counting cells the release does not hold --
    and, because these VCFs carry no frequency while the panel does,
    `eaf_scope` was derived from that count and stamped `association` on an
    Analysis whose every cell reads NaN (ADR 0028, ADR 0037 §4).
    """
    src = _build_source(tmp_path, {"trait_eur": "EUR", "trait_eas": "EAS"})
    dst = tmp_path / "dst.opengwasdb"
    complete_hybrid_store(
        src, dst, PanelSource(_make_ld_panel(tmp_path), ancestry="EUR"),
        CompletionOptions(min_cor=0.0, thresh=0.9),
    )

    analyses = _analyses_by_id(dst)
    eur, eas = analyses["trait_eur"], analyses["trait_eas"]
    # Fixture meaningfulness: without a completed Analysis to compare against,
    # "declares nothing" would hold for a run that imputed nothing at all.
    assert int(eur["completion_n_imputed_total"]) > 0, "nothing was imputed; nothing is under test"
    assert eur["eaf_scope"] == "association", "the panel's frequencies never reached the release"

    assert int(eas["completion_n_imputed_total"] or 0) == 0
    assert eas["completion_median_pearson_r"] == ""
    assert eas["eaf_scope"] != "association", (
        "an Analysis excluded from completion holds no imputed cell, so it holds no "
        "frequency for one"
    )


# ── which Analyses a panel may impute (ADR 0028, issue #108) ─────────────────


def _ancestry_rows(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"analysis_id": aid, "assigned_ancestry": anc} for aid, anc in pairs]


def test_an_unmappable_ancestry_label_matches_nothing_rather_than_everything():
    """"Mixed" is known-but-unroutable (ADR 0028): it is not EUR, and it must
    not become EUR by failing to normalise."""
    with pytest.raises(AncestryFilterError):
        derive_impute_analysis_ids(_ancestry_rows(("a1", "Mixed"), ("a2", "admixed")), "EUR")


def test_north_african_is_not_african():
    """`ancestry.routing`'s substring matching answers AFR here, because
    `african` precedes `north africa` in its ordered list. Guessing at a
    cohort's free-text description that way is tolerable; deciding which
    Analyses an LD panel may impute that way is not -- it would impute a NAF
    store against the AFR panel and refuse it against its own."""
    assert canonical_ancestry("North African") == "NAF"
    assert canonical_ancestry("African") == "AFR"
    with pytest.raises(AncestryFilterError):
        derive_impute_analysis_ids(_ancestry_rows(("a1", "North African"),), "AFR")
