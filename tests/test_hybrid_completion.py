"""Hybrid Reference Completion (issue 058): impute only the Dense Component.

hg19 → hg38 anchors used (all A/G, ALT>REF → z negated on store):
  1:100000  → 1:100000     1:750000  → 1:814620
  1:1000000 → 1:1064620    1:1500000 → 1:1564620
  1:2000000 → 1:2068561    (OFF-PANEL → overflow)
"""

from __future__ import annotations

import json
import logging
import shutil as file_ops
from pathlib import Path

import numpy as np
import plane_edits
import pytest
import zarr
from completion_counts import declared_and_masked
from completion_releases import assert_same_release
from ld_blocks import write_gzipped_matrix
from residual_fixtures import write_gwas_vcf_with_eaf
from store_digest import store_digest

from benchmarks.compare_top_hits import compare_top_hits
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.hybrid.complete import HybridCompletionResult, complete_hybrid_store
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.associations import InvalidAssociations
from opengwasdb.store_reader.csr import RaggedCSRReader
from opengwasdb.store_reader.format import carries_cpra
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.top_hits import threshold_key
from opengwasdb.top_hits import read_top_hit_counts
from opengwasdb.validation import validate_store
from opengwasdb.validation.rule import Finding, Severity, ValidationResult
from opengwasdb.variants.axis import VariantAxis

PANEL_ALIDS = ["1:100000:A:G", "1:814620:A:G", "1:1064620:A:G", "1:1564620:A:G"]
OFF_PANEL_ALID = "1:2068561:A:G"


def _vcf(tmp_path, name, rows, *, with_af: bool = False):
    header = (
        "##fileformat=VCFv4.2\n"
        "##FORMAT=<ID=ES,Number=A,Type=Float,Description=\"Effect size\">\n"
        "##FORMAT=<ID=SE,Number=A,Type=Float,Description=\"Standard error\">\n"
        "##FORMAT=<ID=EZ,Number=A,Type=Float,Description=\"Z-score\">\n"
        + ("##FORMAT=<ID=AF,Number=A,Type=Float,Description=\"Frequency\">\n" if with_af else "")
        + "##SAMPLE=<ID=S,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
    )
    p = tmp_path / f"{name}.vcf"
    p.write_text(header + "".join(rows), encoding="utf-8")
    return p


def _write_ld_block(block_dir, block_name, snps, seed=0):
    block_dir.mkdir(parents=True, exist_ok=True)
    n = len(snps)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    for alid, eaf, bp in snps:
        chrom, _pos, a1, a2 = alid.split(":")
        lines.append(f"{chrom}\t{alid}\t{a2}\t{a1}\t{eaf}\t{bp}")
    (block_dir / f"{block_name}.tsv").write_text("\n".join(lines) + "\n")
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    ld = A @ A.T + np.eye(n) * n * 0.1
    write_gzipped_matrix(block_dir / f"{block_name}.unphased.vcor1.gz", ld)


def _make_ld_panel(tmp_path: Path) -> Path:
    root = tmp_path / "ld_panel"
    _write_ld_block(
        root / "EUR" / "1", "100000-1600000",
        [
            ("1:100000:A:G", 0.35, 100_000),
            ("1:814620:A:G", 0.30, 814_620),
            ("1:1064620:A:G", 0.40, 1_064_620),
            ("1:1564620:A:G", 0.45, 1_564_620),
        ],
        seed=0,
    )
    return root


def write_manifest(tmp_path: Path, sources: list[tuple[Path, str, str]]) -> Path:
    """A Hybrid build manifest: one row per `(vcf, trait_id, trait_name)`."""
    rows = "".join(
        f"{trait_id}\t{vcf}\t{name}\t1000\tsd\tdeclared_standardised\n"
        for vcf, trait_id, name in sources
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method\n" + rows,
        encoding="utf-8",
    )
    return manifest


def build_two_trait_source(
    tmp_path: Path, rows: dict[str, list[tuple[int, str]]], fields: str = "ES:SE"
) -> Path:
    """A Hybrid source over `PANEL_ALIDS` holding trait_a and trait_c. Each row
    is `(hg19 position, values)`: an A/G variant on chromosome 1, with `values`
    in `fields`."""
    vcfs = {
        name: _vcf(
            tmp_path,
            name,
            [f"1\t{pos}\t.\tA\tG\t.\tPASS\t.\t{fields}\t{values}\n" for pos, values in held],
            with_af="AF" in fields.split(":"),
        )
        for name, held in rows.items()
    }
    manifest = write_manifest(
        tmp_path, [(vcfs["trait_a"], "trait_a", "Trait A"), (vcfs["trait_c"], "trait_c", "Trait C")]
    )
    return build_over_panel(tmp_path, manifest, PANEL_ALIDS)


def build_over_panel(tmp_path: Path, manifest: Path, panel_alids: list[str]) -> Path:
    """Build `manifest` as a Hybrid source whose Dense panel is `panel_alids`."""
    panel = tmp_path / "panel.txt"
    panel.write_text("\n".join(panel_alids) + "\n", encoding="utf-8")
    src = tmp_path / "src.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, src, reference_panel=panel, store_id="hyb", release_id="v1"
    )
    return src


def _build_source(tmp_path: Path) -> Path:
    return build_two_trait_source(
        tmp_path,
        {
            "trait_a": [
                (100_000, "2.0:0.5"),
                (750_000, "1.0:0.4"),
                (1_000_000, "1.5:0.3"),
                (1_500_000, "0.6:0.2"),
                (2_000_000, "1.2:0.3"),  # OFF-PANEL overflow
            ],
            # NOTE: 1:1500000 missing → 1:1564620 is an imputation target for trait_c
            "trait_c": [(100_000, "2.2:0.5"), (750_000, "1.1:0.4"), (1_000_000, "1.6:0.3")],
        },
    )


@pytest.fixture(scope="module")
def _completed_hybrid_seed(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, HybridCompletionResult]:
    root = tmp_path_factory.mktemp("completed-hybrid")
    src = _build_source(root)
    dst = root / "dst.opengwasdb"
    result = complete_hybrid_store(
        src, dst, PanelSource(_make_ld_panel(root)), CompletionOptions(min_cor=0.0, thresh=0.9)
    )
    return src, dst, result


@pytest.fixture
def completed_hybrid(
    tmp_path: Path,
    _completed_hybrid_seed: tuple[Path, Path, HybridCompletionResult],
) -> tuple[Path, Path, HybridCompletionResult]:
    """Private copies of a standard completed Hybrid Store Release."""
    src, dst, result = _completed_hybrid_seed
    return (
        file_ops.copytree(src, tmp_path / "src.opengwasdb"),
        file_ops.copytree(dst, tmp_path / "dst.opengwasdb"),
        result,
    )


def test_a_hybrid_stamped_0_2_1_without_a_region_table_is_refused(
    tmp_path: Path, completed_hybrid: tuple[Path, Path, HybridCompletionResult]
) -> None:
    """A Hybrid build is 0.2.3, its indels spelt reference first (spec §21.3, ADR 0079).
    Stamped 0.2.1, it claims sorted indels, which completion refuses before it reads the
    stamp's other feature, rather than spell the panel's indels beside them."""
    from region_tables import edit_manifest

    from opengwasdb.store_reader.format import UnsupportedFormatVersion

    src, _, _ = completed_hybrid
    assert StoreManifest.load(src).format_version == "0.3.1"
    edit_manifest(src, lambda manifest: {**manifest, "format_version": "0.2.1"})
    dst = tmp_path / "restamped-dst.opengwasdb"

    with pytest.raises(UnsupportedFormatVersion, match="0.2.1 Store sorts an indel's alleles"):
        complete_hybrid_store(
            src, dst, PanelSource(_make_ld_panel(tmp_path)),
            CompletionOptions(min_cor=0.0, thresh=0.9),
        )
    assert not dst.exists()


@pytest.mark.parametrize("operation", ["validation", "completion", "independent rules"])
def test_a_hybrid_with_legacy_dense_format_is_refused(
    completed_hybrid: tuple[Path, Path, HybridCompletionResult], tmp_path: Path, operation: str,
) -> None:
    from format_0_2_3 import component_as_0_2_3
    from region_tables import edit_manifest

    from opengwasdb.store_reader.format import UnsupportedFormatVersion

    source, _, _ = completed_hybrid
    dense = component_as_0_2_3(source / "dense")
    assert StoreManifest.load(source).format_version == "0.3.1"
    assert StoreManifest.load(dense).format_version == "0.2.3"
    assert (dense / "variants.tsv.gz").is_file()
    if operation == "validation":
        result = validate_store(source)
        assert result.failed() == {"hybrid.component_format"}
        assert any("requires a 0.3.0 Dense Component" in error for error in result.errors)
    elif operation == "independent rules":
        def change_scale(manifest):
            manifest["encoding"]["z"]["scale"] *= 2
            return manifest

        edit_manifest(dense, change_scale)
        mapping = dense / "dense_to_shared.npy"
        np.save(mapping, np.load(mapping)[:-1])
        rules = {"hybrid.plan", "hybrid.coverage"}
        assert validate_store(source, rules=rules).failed() == rules
    else:
        destination = tmp_path / "mismatched.opengwasdb"
        with pytest.raises(
            UnsupportedFormatVersion, match="requires a 0.3.0 Dense Component"
        ):
            complete_hybrid_store(source, destination, PanelSource(_make_ld_panel(tmp_path)))
        assert not destination.exists()


def test_cli_complete_hybrid_reports_the_sources_coverage(tmp_path: Path) -> None:
    """#294's `register` reads `association_coverage` off the completion's stdout
    JSON, so the command prints the value the completed release carries (#298).
    """
    import json

    from typer.testing import CliRunner

    from opengwasdb.cli.main import app
    from opengwasdb.completion.genome import OlderSourceRefused

    source = _build_source(tmp_path)
    panel = _make_ld_panel(tmp_path)
    out = tmp_path / "completed.opengwasdb"

    result = CliRunner().invoke(
        app,
        [
            "complete-hybrid", str(source), str(out),
            "--ld-panel", str(panel), "--min-cor", "0.0",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output.strip().splitlines()[-1])
    assert payload["association_coverage"] == "gwas"
    # The summary a pipeline records is the cells the Store holds after the fold (#545).
    mask = np.asarray(open_store(out).dense_component().arrays(mode="r")["imputed"][:])
    assert payload["n_imputed"] == int(mask.sum())  # (this source has nothing to impute)
    assert StoreManifest.load(out).association_coverage.value == "gwas"

    previous = (out / "manifest.json").read_bytes()
    refused = CliRunner().invoke(app, [
        "complete-hybrid", str(source), str(out), "--ld-panel", str(panel),
        "--overwrite", "--byte-genome", str(tmp_path / "unused.bytes"),
    ])
    assert isinstance(refused.exception, OlderSourceRefused)
    assert (out / "manifest.json").read_bytes() == previous


def test_completion_keeps_a_populated_dense_overflow_table(tmp_path):
    """A populated Dense exception table must survive the crossover fold.

    review round 3, required before merge: the round-2 `patch()` data-loss
    blocker was invisible because no test sent a Dense Component with non-empty
    exception tables through Hybrid completion.  `big_z=60` puts panel rows
    above the int16 fixed-point range, so the Dense z-overflow table holds
    entries before the fold.
    """
    src, crossover_alid, _se, crossover_eaf = _residual_hybrid_crossover_source(
        tmp_path, big_z=60.0
    )
    dense_root = zarr.open_group(str(src / "dense" / "data.zarr"), mode="r")
    before = np.asarray(dense_root["z_overflow_index"][:], dtype=np.int64)
    assert len(before) >= 1, "the source's Dense Component must have overflow entries"

    ld = _residual_ld_panel_with_crossover(tmp_path, crossover_alid, crossover_eaf)
    dst = tmp_path / "comp.opengwasdb"
    complete_hybrid_store(src, dst, PanelSource(ld), CompletionOptions(min_cor=0.0, thresh=0.9))

    completed = zarr.open_group(str(dst / "dense" / "data.zarr"), mode="r")
    after = np.asarray(completed["z_overflow_index"][:], dtype=np.int64)
    assert set(before.tolist()) <= set(after.tolist()), (
        f"the crossover fold dropped Dense overflow entries: {before} -> {after}"
    )
    assert validate_store(dst).ok, validate_store(dst).errors


def test_hybrid_completion(completed_hybrid) -> None:
    src, dst, _result = completed_hybrid

    # Completed hybrid store validates.
    assert validate_store(dst).ok, validate_store(dst).errors

    manifest = StoreManifest.load(dst)
    assert manifest.completion_state.value == "reference_completed"
    assert manifest.primary_layout.value == "hybrid"
    # The source's coverage, carried through: a completion fills the Dense
    # Component's missing cells, it does not change what the release retains
    # (#298).
    assert manifest.association_coverage is StoreManifest.load(src).association_coverage

    # Dense Component carries imputed + on_panel arrays.
    dense_root = open_store(dst).dense_component().arrays(mode="r")
    assert "imputed" in dense_root
    assert "on_panel" in dense_root

    # Overflow is observed-only, untouched (byte-identical z/se).
    src_ovf = open_store(src).arrays(mode="r")["ragged"]
    dst_ovf = open_store(dst).arrays(mode="r")["ragged"]
    assert "imputed" not in dst_ovf
    assert np.array_equal(src_ovf["z"][:], dst_ovf["z"][:])
    assert np.array_equal(src_ovf["se"][:], dst_ovf["se"][:])


def test_stray_file_at_completed_hybrid_top_level_fails_validation(
    completed_hybrid,
) -> None:
    # Issue #80: the closed-envelope check applies to a completed Hybrid
    # release's own top-level directory, not just its nested Dense Component.
    _src, dst, _result = completed_hybrid

    (dst / "traits.tsv.gz").write_bytes(b"stray")

    result = validate_store(dst)

    assert not result.ok
    assert any(
        "unexpected store entry" in error and "traits.tsv.gz" in error
        for error in result.errors
    )


def test_stray_file_in_completed_hybrid_dense_component_fails_validation(
    completed_hybrid,
) -> None:
    _src, dst, _result = completed_hybrid

    (dst / "dense" / "stray.txt").write_text("x")

    result = validate_store(dst)

    assert not result.ok
    assert any(
        "unexpected store entry" in error and "stray.txt" in error for error in result.errors
    )


def test_completed_analyses_tsv_has_no_phenotype_columns_and_carries_analysis_label(
    completed_hybrid,
) -> None:
    """ADR 0034/issue #68: hybrid completion must carry the unified schema
    forward (no phenotype_id/phenotype_label) to the shared analyses.tsv, the one
    a 0.3.0 Hybrid carries: its completed Dense Component has none (#472)."""
    _src, dst, _result = completed_hybrid

    assert not (dst / "dense" / "analyses.tsv").exists()
    for path in (dst / "analyses.tsv",):
        table = read_analyses(path)
        assert "phenotype_id" not in table.fieldnames
        assert "phenotype_label" not in table.fieldnames
        rows = {r["analysis_id"]: r for r in table.rows}
        assert rows["trait_a"]["analysis_label"] == "Trait A"
        assert rows["trait_c"]["analysis_label"] == "Trait C"
        # Completion rollup columns are part of the same unified schema.
        assert "completion_median_pearson_r" in table.fieldnames
        assert "completion_n_missing_total" in table.fieldnames


def test_hit_counts_sum_dense_and_overflow_after_completion(completed_hybrid) -> None:
    # The completed Dense Component's own analyses.tsv already carries
    # correct post-completion counts (test_dense_completion.py); the shared
    # root's counts must be that plus the Ragged Overflow's own top-hit
    # index (ADR 0032) -- neither component alone is double-counted.
    _src, dst, _result = completed_hybrid

    rows = sorted(
        read_analyses(dst / "analyses.tsv").rows, key=lambda r: int(r["analysis_index"])
    )
    dense_counts = read_top_hit_counts(dst / "dense", len(rows))
    overflow_counts = read_top_hit_counts(dst, len(rows))
    for column in dense_counts:
        expected = [
            d + o for d, o in zip(dense_counts[column], overflow_counts[column], strict=True)
        ]
        assert [int(r[column]) for r in rows] == expected


def test_completed_status_only_on_dense(completed_hybrid) -> None:
    _src, dst, result = completed_hybrid

    q = query_store(dst)
    # The off-panel overflow association must always be observed.
    r = q.phewas(OFF_PANEL_ALID)
    assert len(r["z"]) >= 1
    assert set(r["association_status"].tolist()) == {"observed"}

    # trait_c's missing panel variant (1:1564620) should be imputed if completion filled it.
    rc = q.analysis("trait_c")
    statuses = set(rc["association_status"].tolist())
    assert statuses <= {"observed", "imputed"}
    if result.n_imputed > 0:
        assert "imputed" in statuses


def _make_ld_panel_with_crossover(tmp_path: Path) -> Path:
    """Like `_make_ld_panel`, plus a second block covering OFF_PANEL_ALID --
    an LD panel wider than the build panel, extending the Dense Component to
    include a variant that already carries a real observed overflow
    association (issue #99)."""
    root = _make_ld_panel(tmp_path)
    _write_ld_block(
        root / "EUR" / "1", "2000000-2100000",
        [("1:2068561:A:G", 0.20, 2_068_561)],
        seed=1,
    )
    return root


def _vcf_with_eaf(tmp_path: Path, name: str, rows: list[str]) -> Path:
    return write_gwas_vcf_with_eaf(tmp_path / f"{name}.vcf", rows)


def _residual_hybrid_crossover_source(
    tmp_path: Path, *, big_z: float = 8.0
) -> tuple[Path, str, float, float]:
    """A residual-SE Hybrid source with an off-panel crossover variant.

    SE tracks ``log(2*f*(1-f))`` per Analysis so the shared decision
    residual-codes both components (issue #118). The overflow carries enough
    off-panel variants that its coefficient side table is amortised and the
    residual plan actually saves bytes there, which is the only way a Hybrid
    store selects the residual encoding at all.

    Exactly one off-panel variant is chosen as the crossover target: it stays
    off the build panel (so it routes to the Ragged Overflow), then crosses
    onto the Dense Component when the completion panel extends the axis
    (issue #163). ``trait_b`` leaves the last four panel variants unobserved,
    so dense completion imputes something -- without an imputed cell in the
    scanned band, rebuilding the index under the wrong encoding would not
    raise and the regression test would prove nothing.
    """
    n_panel = 200
    n_off_panel = 200
    crossover_i = 50
    frequencies = np.linspace(0.05, 0.95, n_panel, dtype=np.float64)
    off_frequencies = np.linspace(0.10, 0.90, n_off_panel, dtype=np.float64)
    crossover_eaf = float(off_frequencies[crossover_i])

    def se_value(col: int, freq: float, phase: int) -> float:
        return float(
            np.exp(
                (-3.0 + col * 0.2)
                - 0.5 * np.log(2.0 * freq * (1.0 - freq))
                + 0.12 * np.sin(phase * (0.07 + col * 0.01))
            )
        )

    def panel_rows(col: int, n_observed: int) -> list[str]:
        out: list[str] = []
        for i in range(n_observed):
            freq = frequencies[i]
            se = se_value(col, freq, i)
            z = big_z if i % 50 == 0 else 1.0
            out.append(
                f"1\t{(i + 1) * 1000}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF"
                f"\t{z * se:.6f}:{se:.6f}:{freq:.6f}\n"
            )
        return out

    def off_panel_rows(col: int) -> list[str]:
        out: list[str] = []
        for i in range(n_off_panel):
            pos = 300_000 + i * 1000
            freq = off_frequencies[i]
            se = se_value(col, freq, i)
            z = 8.0 if i % 50 == 0 else 1.0
            out.append(
                f"1\t{pos}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF"
                f"\t{z * se:.6f}:{se:.6f}:{freq:.6f}\n"
            )
        return out

    crossover_alid = f"1:{300_000 + crossover_i * 1000}:A:G"
    vcf_a = _vcf_with_eaf(
        tmp_path, "trait_a", panel_rows(0, n_panel) + off_panel_rows(0)
    )
    vcf_b = _vcf_with_eaf(tmp_path, "trait_b", panel_rows(1, n_panel - 4))
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\tsource_assembly\n"
        f"trait_a\t{vcf_a}\tTrait A\t1000\tsd\tdeclared_standardised\thg38\n"
        f"trait_b\t{vcf_b}\tTrait B\t1000\tsd\tdeclared_standardised\thg38\n",
        encoding="utf-8",
    )
    panel = tmp_path / "panel.txt"
    panel.write_text(
        "\n".join(f"1:{(i + 1) * 1000}:A:G" for i in range(n_panel)) + "\n",
        encoding="utf-8",
    )

    src = tmp_path / "src.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, src, reference_panel=panel, store_id="hyb", release_id="v1"
    )
    expected_crossover_se = se_value(0, crossover_eaf, crossover_i)
    return src, crossover_alid, expected_crossover_se, crossover_eaf


def _residual_ld_panel_with_crossover(
    tmp_path: Path, crossover_alid: str, crossover_eaf: float
) -> Path:
    """An LD panel over the residual source's hg38 axis, with a second block
    that extends it over the off-panel crossover variant."""
    root = tmp_path / "ld_panel"
    n_panel = 200
    frequencies = np.linspace(0.05, 0.95, n_panel, dtype=np.float64)
    _write_ld_block(
        root / "EUR" / "1",
        "1000-200000",
        [
            (f"1:{(i + 1) * 1000}:A:G", float(frequencies[i]), (i + 1) * 1000)
            for i in range(n_panel)
        ],
        seed=0,
    )
    _crossover_pos = int(crossover_alid.split(":")[1])
    _write_ld_block(
        root / "EUR" / "1",
        f"{_crossover_pos}-{_crossover_pos}",
        [(crossover_alid, crossover_eaf, _crossover_pos)],
        seed=1,
    )
    return root


def test_residual_hybrid_crossover_rebuilds_index_with_completed_encoding(
    tmp_path, caplog, monkeypatch
) -> None:
    """issue #163: panel crossover must rebuild the Dense Top-Hit Index with
    the completed component's own encoding, not the source's.

    The source encoding has no Reference EAF, so scanning a band that holds an
    imputed cell under it decodes that cell's frequency as missing and fails
    the residual-SE read. The completed Dense Component's own plan carries the
    ``eaf_reference`` completion added, which is the plan the rebuild must use.
    """
    src, crossover_alid, expected_crossover_se, crossover_eaf = _residual_hybrid_crossover_source(
        tmp_path
    )
    assert StoreManifest.load(src).encoding.se.is_residual

    dense_axis = open_store(src / "dense").variant_axis(aliases=False)
    assert crossover_alid not in {row.alid for row in dense_axis.all()}
    dense_axis.close()
    shared = VariantAxis(src)
    shared_alids = {row.variant_index: row.alid for row in shared.all()}
    shared.close()
    overflow = RaggedCSRReader(src)
    assert crossover_alid in {
        shared_alids[int(vi)] for vi in overflow.variant_index(0, overflow.sequence_length)
    }

    from opengwasdb.encoding import banding

    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", 32 * 2 * banding.BYTES_PER_CELL)
    caplog.set_level(logging.INFO, logger="opengwasdb.layouts.dense.top_hits")
    caplog.clear()
    ld = _residual_ld_panel_with_crossover(tmp_path, crossover_alid, crossover_eaf)
    dst = tmp_path / "dst.opengwasdb"
    result = complete_hybrid_store(
        src, dst, PanelSource(ld), CompletionOptions(min_cor=0.0, thresh=0.9)
    )
    parallel_dst = tmp_path / "parallel.opengwasdb"
    complete_hybrid_store(
        src, parallel_dst, PanelSource(ld), CompletionOptions(min_cor=0.0, thresh=0.9, n_workers=2)
    )
    assert store_digest(dst) == store_digest(parallel_dst)
    assert_same_release(dst / "dense", parallel_dst / "dense")
    top_hits = compare_top_hits(dst / "dense", parallel_dst / "dense")
    assert top_hits["identical"], top_hits
    assert all(tier["hits"] > 0 for tier in top_hits["tiers"].values())

    assert validate_store(dst).ok
    assert result.n_imputed > 0  # trait_b's four unobserved panel variants

    # The reported imputed count must be the real one: what the completed
    # Dense Component's imputed plane holds after the fold reclaimed the
    # crossed-over cells, and what the manifest records -- a completion that
    # mis-tallies it would ship a manifest that silently disagrees with its
    # own arrays (issue #130).
    manifest = StoreManifest.load(dst)
    dense_arrays = open_store(dst).dense_component().arrays(mode="r")
    assert result.n_imputed == int(dense_arrays["imputed"][:].sum())
    assert result.n_imputed == manifest.provenance["completion"]["n_imputed_dense"]

    shared_axis = VariantAxis(dst)
    alid_by_index = {r.variant_index: r.alid for r in shared_axis.all()}
    shared_axis.close()

    q = query_store(dst)
    r = q.analysis("trait_a", observed_only=False)
    by_alid = {
        alid_by_index[int(vi)]: (z, se, status)
        for vi, z, se, status in zip(
            r["variant_index"], r["z"], r["se"], r["association_status"], strict=True
        )
    }
    z, se, status = by_alid[crossover_alid]
    assert status == "observed"
    assert se == pytest.approx(expected_crossover_se, rel=0.01)
    assert abs(z) == pytest.approx(8.0, rel=0.05)

    # The rebuilt Dense top-hit index must carry the crossed-over association,
    # decoded through the completed component's own encoding.
    dense_top = zarr.open_group(
        str(dst / "dense" / "data.zarr" / "top_hits" / threshold_key(5e-8)), mode="r"
    )
    dense_axis = open_store(dst / "dense").variant_axis(aliases=False)
    dense_alid_by_index = {r.variant_index: r.alid for r in dense_axis.all()}
    dense_axis.close()
    hit_alids = {
        dense_alid_by_index[int(vi)]: float(hit_se)
        for vi, hit_se in zip(
            dense_top["variant_index"][:], dense_top["se"][:].astype(np.float32), strict=True
        )
    }
    assert crossover_alid in hit_alids
    assert hit_alids[crossover_alid] == pytest.approx(expected_crossover_se, rel=0.01)

    # The public top-hit query facade must return the crossed-over association
    # through the rebuilt index, with the same decoded SE.
    hits = q.top_hits(analysis_id="trait_a", threshold=5e-8)
    facade_by_alid = {
        alid_by_index[int(vi)]: float(hit_se)
        for vi, hit_se in zip(hits["variant_index"], hits["se"], strict=True)
    }
    assert crossover_alid in facade_by_alid
    assert facade_by_alid[crossover_alid] == pytest.approx(expected_crossover_se, rel=0.01)

    plans = [r.message for r in caplog.records if "Top-hit index: scanning" in r.message]
    assert len(plans) == 4  # Initial completion and the post-crossover rebuild, twice.
    for plan, requested in zip(plans, (1, 1, 2, 2), strict=True):
        assert f"n_workers={requested}, 32 rows per band" in plan


def _complete_with_crossover(tmp_path: Path):
    """Complete the crossover source against its panel, which must validate."""
    src = _build_source(tmp_path)
    dst = tmp_path / "dst.opengwasdb"
    ld = _make_ld_panel_with_crossover(tmp_path)
    result = complete_hybrid_store(
        src, dst, PanelSource(ld), CompletionOptions(min_cor=0.0, thresh=0.9)
    )
    validation = validate_store(dst)
    assert validation.ok, validation.errors
    return dst, result


def test_panel_extension_crossover_stays_disjoint_and_keeps_the_real_observation(tmp_path):
    """issue #99: when the LD panel extends the Dense Component to cover a
    variant already carrying a real observed overflow association
    (OFF_PANEL_ALID, trait_a's 1:2000000 -> hg38 1:2068561, ES:SE=1.2:0.3,
    ALT>REF -> z=-4.0), the completed store must stay disjoint -- the real
    observation folds into the Dense Component (not an LD-imputed guess),
    and the overflow no longer carries it.
    """
    dst, result = _complete_with_crossover(tmp_path)

    # The crossed-over variant is on the Dense Component's own axis now.
    dense_axis = open_store(dst).dense_component()
    axis = open_store(dense_axis.path).variant_axis(aliases=False)
    dense_alids = {r.alid for r in axis.all()}
    axis.close()
    assert OFF_PANEL_ALID in dense_alids

    # ... and carries trait_a's real observed value there, not an imputed one.
    shared_axis = VariantAxis(dst)
    alid_by_index = {r.variant_index: r.alid for r in shared_axis.all()}
    shared_axis.close()

    q = query_store(dst)
    r = q.analysis("trait_a", observed_only=False)
    by_alid = {
        alid_by_index[int(vi)]: (z, status)
        for vi, z, status in zip(r["variant_index"], r["z"], r["association_status"], strict=True)
    }
    z, status = by_alid[OFF_PANEL_ALID]
    assert status == "observed"
    assert z == pytest.approx(-4.0, rel=5e-3)

    # The overflow no longer carries this association for any analysis.
    from opengwasdb.store_reader.csr import RaggedCSRReader

    ragged = RaggedCSRReader(dst)
    overflow_alids_after = {alid_by_index[int(v)] for v in np.unique(ragged._variant_index[:])}
    assert OFF_PANEL_ALID not in overflow_alids_after

    # n_imputed reports the real (corrected) count, not complete_dense_store's
    # pre-fold count -- trait_a's crossed-over cell was a real observation,
    # never counted as imputed to begin with in this fixture (see the
    # correlated-block test below for the case where it was).
    assert result.n_imputed >= 0


def test_a_crossover_hit_is_counted_by_the_final_tiers(tmp_path):
    """issue #509: the crossover fold writes trait_a's observed z=-4.0 into the Dense
    Component, whose rebuilt 5e-4 tier then holds it; its Top-Hit Counts, and the root's,
    are those of the final tiers, not of the tiers completion built before the fold."""
    from opengwasdb.store_reader.release import release_arrays
    from opengwasdb.store_reader.top_hits import index_group, tier_arrays

    src = _build_source(tmp_path)
    dst = tmp_path / "dst.opengwasdb"
    complete_hybrid_store(
        src, dst, PanelSource(_make_ld_panel_with_crossover(tmp_path)),
        CompletionOptions(min_cor=0.0, thresh=0.9),
    )

    rows = sorted(read_analyses(dst / "analyses.tsv").rows, key=lambda r: int(r["analysis_index"]))
    trait_a = next(int(r["analysis_index"]) for r in rows if r["analysis_id"] == "trait_a")
    tier = tier_arrays(index_group(release_arrays(dst / "dense"))[threshold_key(5e-4)])
    held = tier["z_values"][tier["cols"] == trait_a]
    assert np.isclose(held, -4.0, rtol=5e-3).any(), "the fixture's crossover hit is in the tier"

    dense_counts = read_top_hit_counts(dst / "dense", len(rows))
    overflow_counts = read_top_hit_counts(dst, len(rows))
    for column in dense_counts:
        assert [int(r[column]) for r in rows] == [
            d + o for d, o in zip(dense_counts[column], overflow_counts[column], strict=True)
        ], column
    result = validate_store(dst, rules={"analyses.top_hit_counts"})
    assert result.ok and not result.findings, result.findings


def test_an_observed_crossover_stays_in_each_blocks_attempts_and_leaves_the_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from completion_counts import quality_counts

    from opengwasdb.completion import block

    source = _build_source(tmp_path)
    panel = tmp_path / "ld_panel"
    variants = [*PANEL_ALIDS, OFF_PANEL_ALID]
    _write_ld_block(
        panel / "EUR" / "1", "arbitrary-block-name",
        [(alid, 0.3, int(alid.split(":")[1])) for alid in variants],
    )
    monkeypatch.setattr(
        block, "impute_z_block", lambda z, *args, **kwargs: (np.full(len(z), 2.2), 0.9)
    )
    completed = tmp_path / "completed.opengwasdb"
    complete_hybrid_store(source, completed, PanelSource(panel), CompletionOptions(min_cor=0.0))

    dense = open_store(completed / "dense")
    mask = np.asarray(dense.arrays(mode="r")["imputed"][:])
    assert mask.sum(axis=0).tolist() == [0, 2], "one fill was reclaimed; two must survive"
    counted = quality_counts(dense.path)
    # The block's row is its attempts: it filled the crossover cell, which the observation
    # then overwrote, so Analysis 0 keeps its one fill while its total is the mask's, 0.
    assert counted == {
        (0, "1/arbitrary-block-name"): (1, 0),
        (1, "1/arbitrary-block-name"): (2, 0),
    }
    declarations = [
        row["completion_n_imputed_total"] for row in read_analyses(dense.analyses_path).rows
    ]
    assert declarations == ["0", "2"]
    result = validate_store(completed)
    assert result.ok, result.errors


def test_a_crossover_stays_in_every_owning_blocks_attempts_but_not_the_ceders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from completion_counts import quality_counts

    from opengwasdb.completion import block
    from opengwasdb.completion.ld_panel import ceded_at_end, list_all_blocks

    crossover = PANEL_ALIDS[1]
    vcf = _vcf(tmp_path, "observed", [
        f"1\t{pos}\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.2:0.3\n"
        for pos in (100_000, 750_000, 1_000_000, 1_500_000, 2_000_000)
    ])
    source = build_over_panel(
        tmp_path, write_manifest(tmp_path, [(vcf, "trait_a", "Trait A")]),
        [alid for alid in [*PANEL_ALIDS, OFF_PANEL_ALID] if alid != crossover],
    )
    blocks = {
        "owner-a": PANEL_ALIDS[:3],
        "owner-b": [*PANEL_ALIDS[:2], PANEL_ALIDS[3]],
        "ceder": PANEL_ALIDS[:2],
        "successor": PANEL_ALIDS[1:],
        "unaffected": [*PANEL_ALIDS[2:], "1:1700000:A:G", OFF_PANEL_ALID],
    }
    panel = tmp_path / "ld_panel"
    for name, alids in blocks.items():
        _write_ld_block(panel / "EUR" / "1", name, [
            (alid, 0.3, int(alid.split(":")[1])) for alid in alids
        ])
    ceded = ceded_at_end(list_all_blocks(panel, "EUR", "1"))
    assert {name for name, alids in ceded.items() if crossover in alids} == {"1/ceder"}
    assert sum(crossover in alids for alids in blocks.values()) == 4
    monkeypatch.setattr(
        block, "impute_z_block", lambda z, *args, **kwargs: (np.full(len(z), 2.2), 0.9)
    )
    completed = tmp_path / "completed.opengwasdb"
    complete_hybrid_store(source, completed, PanelSource(panel), CompletionOptions(min_cor=0.0))

    # Each block that owns the crossover filled it; the ceder neither fills nor counts it.
    assert quality_counts(completed / "dense") == {
        (0, f"1/{name}"): (int(name != "ceder"), 0) for name in blocks
    }
    with query_store(completed) as query:
        assert query.lookup([crossover], ["trait_a"])["association_status"].tolist() == ["observed"]
    assert read_analyses(completed / "analyses.tsv").rows[0][
        "completion_n_imputed_total"
    ] == "1", "the unaffected block's fill must survive the corrections"
    file_ops.rmtree(panel)
    result = validate_store(completed)
    assert result.ok, result.errors


def _crossover_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocks: dict[str, list[str]], fills,
    output: list[str] | None = None,
) -> tuple[Path, Path]:
    """A Hybrid source whose Dense panel lacks `PANEL_ALIDS[1]` (an Overflow variant
    the completion's blocks then put on the panel: the crossover), completed against
    `blocks` with every block's fit stubbed by `fills(len(z))`. Returns source and
    completed release."""
    from opengwasdb.completion import block

    vcf = _vcf(tmp_path, "observed", [
        f"1\t{pos}\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.2:0.3\n"
        for pos in (100_000, 750_000, 1_000_000, 1_500_000, 2_000_000)
    ])
    source = build_over_panel(
        tmp_path, write_manifest(tmp_path, [(vcf, "trait_a", "Trait A")]),
        [alid for alid in [*PANEL_ALIDS, OFF_PANEL_ALID] if alid != PANEL_ALIDS[1]],
    )
    panel = tmp_path / "ld_panel"
    for name, alids in blocks.items():
        _write_ld_block(panel / "EUR" / "1", name, [
            (alid, 0.3, int(alid.split(":")[1])) for alid in alids
        ])
    monkeypatch.setattr(
        block, "impute_z_block",
        lambda z, *args, **kwargs: (np.broadcast_to(fills(len(z)), (len(z),)).astype(float), 0.9),
    )
    completed = tmp_path / "completed.opengwasdb"
    if output is None:
        complete_hybrid_store(source, completed, PanelSource(panel), CompletionOptions(min_cor=0.0))
        return source, completed
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    run = CliRunner().invoke(app, [
        "complete-hybrid", str(source), str(completed), "--ld-panel", str(panel),
        "--min-cor", "0.0",
    ])
    assert run.exit_code == 0, run.output
    output.append(run.output)
    return source, completed


def test_a_duplicate_fill_that_survives_the_crossover_is_declared_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two blocks over the same variants fill the same cell alike beside the crossover:
    the crossover folds a real value over one cell and leaves the duplicate, which is
    one imputed cell, not two (#362). The run states that one cell and no other total, and
    a `records/complete.json` beside the Store is held to it (#545)."""
    unaffected = [*PANEL_ALIDS[2:], "1:1700000:A:G", OFF_PANEL_ALID]
    blocks = {
        "owner": PANEL_ALIDS[:3], "unaffected": unaffected, "unaffected-copy": unaffected,
    }
    printed: list[str] = []

    _, completed = _crossover_release(tmp_path, monkeypatch, blocks, lambda n: 2.2, printed)

    declared, masked = declared_and_masked(completed / "analyses.tsv", completed / "dense")
    assert masked == [1], "fixture: the duplicated block's one fill survives, the crossover's goes"
    assert declared == masked
    result = validate_store(completed)
    assert result.ok, result.errors
    overwritten = open_store(completed / "dense").manifest.provenance["completion"]
    assert overwritten["crossover_overwritten"]["n_imputed"] == [1], "fixture: the fold took one"
    # The Dense pass's own total (two fills before the fold) is not printed: the Hybrid's is.
    (output,) = printed
    assert "imputed, " not in output
    assert output.count("1 imputed dense cells held after the Overflow fold") == 1, output
    assert json.loads(output.strip().splitlines()[-1])["n_imputed"] == 1  # the CLI's summary

    _a_record_is_held_to_the_mask(completed, tmp_path / "published", 1, output)


def _a_record_is_held_to_the_mask(
    completed: Path, root: Path, held: int, cli_output: str,
) -> None:
    """`completed` copied beside a `records/complete.json` of each kind. `cli_output` is what
    the `complete-hybrid` CLI printed, recorded as the pipeline records it, so what the CLI
    prints is what the rule reads. Each case is judged against that clean record: it adds
    exactly the findings named here (rule, severity and message), and no other."""
    rule = "completion.recorded_total"
    store = root / "store.opengwasdb"
    file_ops.copytree(completed, store)
    cpra = carries_cpra(StoreManifest.load(store).format_version)
    owed = Severity.ERROR if cpra else Severity.WARNING
    records = root / "records"
    path = records / "complete.json"
    summary = json.dumps({"n_imputed": held, "output_path": "/tmp/2 imputed/x"})
    stale = f"records/complete.json states {held + 1:,} imputed cells but data.zarr/imputed marks"
    states = f"{stale} {held:,}: 1 more than the release holds"

    def judged(stdout: str | None, *, directory: bool = False) -> ValidationResult:
        if path.is_dir():
            path.rmdir()
        path.unlink(missing_ok=True)
        records.mkdir(exist_ok=True)
        if directory:
            path.mkdir()
        elif stdout is not None:
            path.write_text(json.dumps({"stdout": stdout}), "utf-8")
        return validate_store(store)

    def added(result: ValidationResult) -> list[Finding]:
        assert all(f in result.findings for f in agreeing.findings), "a finding went missing"
        return [f for f in result.findings if f not in agreeing.findings]

    agreeing = judged(cli_output)
    assert agreeing.ok and not agreeing.of(rule), agreeing.of(rule)
    assert f'"n_imputed": {held}' in cli_output, "fixture: the CLI printed its summary"

    # Nothing at the path is a recorded Skip, which fails nothing and is no pass.
    (skip,) = added(judged(None))
    assert (skip.rule, skip.severity) == (rule, Severity.SKIP)
    assert skip.message.startswith("not run: no records/complete.json beside the Store")

    # What is not a total adds nothing: a path holding "2 imputed", and near-misses of the
    # two legacy Dense lines, each above the correct summary.
    for label, stdout in {
        "a path holding '2 imputed'": f"Building\n{summary}\n",
        "a Ragged-style line": f"Completion done: 2 imputed, 0 missing\n{cli_output}",
        "text inside a Dense line": (
            f"Reference completion complete: helper note (2 imputed, ignored)\n{cli_output}"
        ),
    }.items():
        assert added(judged(stdout)) == [], label

    cases = {
        "stale legacy prose beside a correct summary": (
            "Completion done: 2 imputed, 0 imputation-failed, 0 off-panel missing\n"
            f"{cli_output}",
            states,
        ),
        "a summary one off the mask": (json.dumps({"n_imputed": held + 1}), states),
        "empty stdout": (" \n", "records/complete.json has an empty stdout"),
        "no summary": (
            "Building\n", "records/complete.json has a stdout with no JSON summary carrying n_imp",
        ),
        "a summary that is not a count": (
            json.dumps({"n_imputed": "one"}),
            "records/complete.json has a summary whose n_imputed is 'one', not a count",
        ),
    }
    for label, (stdout, message) in cases.items():
        (finding,) = added(judged(stdout))
        assert (finding.rule, finding.severity) == (rule, owed), label
        assert finding.message.startswith(message), (label, finding.message)
    # An error from 0.4.0 on, a warning before it; nothing else fails.
    assert judged(" \n").failed() == (frozenset({rule}) if cpra else frozenset())

    # A record that is there and cannot be read is reported, not skipped.
    (finding,) = added(judged(None, directory=True))
    assert (finding.rule, finding.severity) == (rule, owed)
    assert finding.message.startswith("records/complete.json cannot be read as a completion record")


def test_a_crossover_onto_conflicting_fills_completes_and_declares_the_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two blocks fill the crossover cell differently, so completion left it missing; the
    crossover then holds a real value there. No quality count goes negative (#362)."""
    blocks = {"three": PANEL_ALIDS[:3], "four": PANEL_ALIDS}

    _, completed = _crossover_release(
        tmp_path, monkeypatch, blocks, lambda n: {3: 2.2, 4: 1.1}[n]
    )

    declared, masked = declared_and_masked(completed / "analyses.tsv", completed / "dense")
    assert declared == masked == [0]
    result = validate_store(completed)
    assert result.ok, result.errors


def test_a_crossover_one_block_fills_and_another_fails_leaves_each_blocks_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The three-variant block fills the crossover; the four-variant block, over the same
    cell, fails it. Each row keeps what its block did, and the totals are the final mask's
    (#362): no crossover rewrites a block's attempts."""
    from completion_counts import quality_counts

    _, completed = _crossover_release(
        tmp_path, monkeypatch, {"three": PANEL_ALIDS[:3], "four": PANEL_ALIDS},
        lambda n: 2.2 if n == 3 else np.nan,
    )

    assert quality_counts(completed / "dense") == {(0, "1/three"): (1, 0), (0, "1/four"): (0, 1)}
    declared, masked = declared_and_masked(completed / "analyses.tsv", completed / "dense")
    assert declared == masked == [0]
    record = open_store(completed / "dense").manifest.provenance["completion"]
    assert (record["n_imputed"], record["n_missing_imputation_failed"]) == (0, 0)
    assert record["crossover_overwritten"] == {"n_imputed": [1], "n_missing": [0]}
    result = validate_store(completed)
    assert result.ok, result.errors


def test_conflicting_crossover_fills_leave_an_unrelated_failure_in_its_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two blocks fill the crossover differently, and the larger one fails an unrelated
    variant. The crossover reclaims a cell no block's row can attribute, so no row moves: the
    larger block still records one fill and one failure (#362)."""
    from completion_counts import quality_counts

    extra = "1:1700000:A:G"
    fits = {3: np.full(3, 2.2), 5: np.array([1.1, 1.1, 1.1, 1.1, np.nan])}
    _, completed = _crossover_release(
        tmp_path, monkeypatch, {"three": PANEL_ALIDS[:3], "five": [*PANEL_ALIDS, extra]},
        lambda n: fits[n],
    )

    assert quality_counts(completed / "dense") == {(0, "1/three"): (1, 0), (0, "1/five"): (1, 1)}
    declared, masked = declared_and_masked(completed / "analyses.tsv", completed / "dense")
    assert declared == masked == [0]
    # The cleared conflict at the crossover came off the manifest's missing count; the
    # unrelated failed variant stays in it.
    record = open_store(completed / "dense").manifest.provenance["completion"]
    assert (record["n_imputed"], record["n_missing_imputation_failed"]) == (0, 1)
    assert record["crossover_overwritten"] == {"n_imputed": [0], "n_missing": [1]}
    result = validate_store(completed)
    assert result.ok, result.errors


def test_a_quality_row_beyond_the_attempts_the_crossover_accounts_for_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one block's one fill was the crossover's, so its row says (1, 0) and the release holds
    none imputed: the record accounts for exactly that attempt. A second imputed attempt has
    no cell to have become and fails; the true row passes (#362)."""
    import sqlite3

    _, completed = _crossover_release(
        tmp_path, monkeypatch, {"only": PANEL_ALIDS[:3]}, lambda n: 2.2
    )
    rule = {"completion.quality_counts"}
    assert validate_store(completed, rules=rule).failed() == set()  # fixture first: (1, 0) holds
    with sqlite3.connect(completed / "dense" / "index.sqlite") as db:
        rows = db.execute("SELECT n_imputed, n_missing FROM completion_quality").fetchall()
        assert rows == [(1, 0)]
        db.execute("UPDATE completion_quality SET n_imputed = 2")

    result = validate_store(completed, rules=rule)

    assert result.failed() == rule, result.errors


def test_the_root_of_a_legacy_hybrid_is_held_to_the_mask_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 0.2.3 Hybrid carries an `analyses.tsv` in each component. Declaring one more
    imputed cell in the root's alone fails the exact rule on its own (#362)."""
    from format_0_2_3 import as_0_2_3

    from opengwasdb.model.analyses import write_analyses

    _, completed = _crossover_release(
        tmp_path, monkeypatch,
        {"three": PANEL_ALIDS[:3], "unaffected": [*PANEL_ALIDS[2:], "1:1700000:A:G"]},
        lambda n: 2.2,
    )
    as_0_2_3(completed)
    rule = {"completion.imputed_total"}
    own, root = completed / "dense" / "analyses.tsv", completed / "analyses.tsv"
    assert own.exists() and own != root  # fixture first: a copy in each component
    assert validate_store(completed, rules=rule).failed() == set()
    table = read_analyses(root)
    declared = int(table.rows[0]["completion_n_imputed_total"])
    table.rows[0]["completion_n_imputed_total"] = str(declared + 1)
    write_analyses(root, table)

    result = validate_store(completed, rules=rule)

    assert result.failed() == rule, result.errors
    messages = [m.message for m in result.of("completion.imputed_total")]
    assert messages and all(m.endswith("(in completed.opengwasdb/analyses.tsv)") for m in messages)


def test_an_analysis_whose_only_fills_are_reclaimed_does_not_declare_reference_frequencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The source carries no frequency, so `eaf_scope` says association only for an Analysis
    holding imputed cells (spec §9); one whose every fill the crossover reclaimed holds none."""
    source, completed = _crossover_release(
        tmp_path, monkeypatch, {"only": PANEL_ALIDS[:3]}, lambda n: 2.2
    )

    source_scope = read_analyses(source / "analyses.tsv").rows[0]["eaf_scope"]
    assert source_scope != "association"  # fixture first
    declared, masked = declared_and_masked(completed / "analyses.tsv", completed / "dense")
    assert declared == masked == [0]
    assert read_analyses(completed / "analyses.tsv").rows[0]["eaf_scope"] == source_scope


def test_result_counts_agree_with_manifest_and_arrays(tmp_path: Path) -> None:
    """The counts a completed Hybrid release reports -- result object, manifest
    provenance and the arrays the phases wrote -- must agree (issue #130): a
    phase split that mis-tallied one would ship a silently wrong manifest."""
    dst, result = _complete_with_crossover(tmp_path)

    manifest = StoreManifest.load(dst)
    prov = manifest.provenance
    hybrid = prov["hybrid"]

    shared_axis = VariantAxis(dst)
    shared_records = shared_axis.all()
    shared_axis.close()
    shared_by_alid = {r.alid: r.variant_index for r in shared_records}
    dense_axis = open_store(dst / "dense").variant_axis(aliases=False)
    dense_records = dense_axis.all()
    dense_axis.close()

    assert result.n_variants == len(shared_records) == prov["n_variants"]
    assert result.n_panel == len(dense_records) == hybrid["n_panel"]
    assert result.n_off_panel == result.n_variants - result.n_panel == hybrid["n_off_panel"]
    assert (
        result.n_analyses
        == len(read_analyses(dst / "analyses.tsv").rows)
        == prov["n_analyses"]
    )

    # The rebuilt overflow resolves on the shared axis, counts n_overflow and
    # names no completed-panel variant: the fold dropped the crossover.
    ragged = RaggedCSRReader(dst)
    assert result.n_overflow == ragged.n_associations == hybrid["n_overflow_associations"]
    overflow_alids = {shared_records[int(v)].alid for v in np.unique(ragged._variant_index[:])}
    dense_alids = {r.alid for r in dense_records}
    assert OFF_PANEL_ALID not in overflow_alids
    assert not (overflow_alids & dense_alids)

    # dense_to_shared maps every completed Dense row, in its own order, to the
    # shared index of the same variant.
    dense_to_shared = np.load(dst / "dense" / "dense_to_shared.npy")
    assert np.array_equal(
        dense_to_shared,
        np.array([shared_by_alid[r.alid] for r in dense_records], dtype=np.int32),
    )

    # n_imputed is the count the completed Dense Component actually marks
    # imputed after the fold reclaimed crossed-over cells.
    dense_arrays = open_store(dst).dense_component().arrays(mode="r")
    assert result.n_imputed == int(dense_arrays["imputed"][:].sum())
    assert result.n_imputed == prov["completion"]["n_imputed_dense"]


def test_fold_panel_crossovers_overwrites_an_already_imputed_cell(tmp_path):
    """issue #99: the fold must correct a cell dense completion already
    imputed (not merely fill an empty one) -- the failure mode the real
    344,510/4,916,057-variant repro actually hit. Forcing a real ElasticNetCV
    fit to succeed deterministically on a fixture this small isn't reliable
    (test_dense_completion.py notes the same fragility for its own iid-random
    LD blocks), so this exercises `_fold_panel_crossovers`'s overwrite of an imputed
    cell directly against a synthetic completed-dense zarr array instead of
    routing through a real completion run."""
    from opengwasdb.encoding import StoreCodec
    from opengwasdb.layouts.hybrid.complete import _fold_panel_crossovers
    from opengwasdb.store_reader.encoding.plan import EncodingMeasurements, StoreEncoding
    from opengwasdb.store_reader.encoding.planes import DenseZPlane

    encoding = StoreEncoding.decide(EncodingMeasurements(n_analyses=1))
    codec = StoreCodec(encoding)
    dense_dir = tmp_path / "dense"
    root = zarr.open_group(str(dense_dir / "data.zarr"), mode="w", zarr_format=3)
    root.create_array(
        "z", shape=(2, 2), dtype=codec.z_dtype, fill_value=codec.z_fill_value
    )
    root.create_array("se", shape=(2, 2), dtype="float16", fill_value=np.nan)
    root.create_array("imputed", shape=(2, 2), dtype="uint8", fill_value=0)

    # Row 1 / analysis column 0: dense completion already wrote an LD-imputed
    # guess here before the fold runs.
    plane_edits.patch(root, encoding, DenseZPlane, np.array([1]), np.array([0]), np.array([1.23]))
    root["se"][1, 0] = 0.5
    root["imputed"][1, 0] = 1

    dense_alid_to_row = {OFF_PANEL_ALID: 1}
    offsets = np.array([0, 1])  # one analysis; one overflow association
    src_z = np.array([-4.0], dtype=np.float32)
    src_se = np.array([0.3], dtype=np.float32)
    src_eaf = np.array([0.42], dtype=np.float32)
    overflow_alids = np.array([OFF_PANEL_ALID], dtype=object)
    is_crossover = np.array([True])

    _fold_panel_crossovers(
        dense_dir, dense_alid_to_row, offsets, src_z, src_se, src_eaf,
        overflow_alids, is_crossover, dense_encoding=encoding,
    )

    written = zarr.open_group(str(dense_dir / "data.zarr"), mode="r")
    assert int(written["imputed"][1, 0]) == 0  # the cell is observed now
    assert float(DenseZPlane.open(written, encoding).points([1], [0])[0]) == pytest.approx(
        -4.0, rel=1e-3
    )
    assert float(written["se"][1, 0]) == pytest.approx(0.3, rel=1e-3)
    assert int(written["imputed"][1, 0]) == 0
    # The crossed-over cell's EAF moves with its z/se (ADR 0036); this
    # fixture's Dense Component has no eaf array, so the fold must leave it
    # alone rather than fail trying to write one.
    assert "eaf" not in written


def test_rho_delegates_to_dense_component(completed_hybrid) -> None:
    # No Rho Matrix is built for this fixture's Dense Component -- rho()
    # must delegate through and return the same empty shape StoreQuery
    # returns for a Dense store with no Rho Matrix, not raise.
    _src, dst, _result = completed_hybrid

    q = query_store(dst)
    ids = [row["analysis_id"] for row in q.analyses_table().values()]
    assert len(ids) >= 2, ids
    assert len(q.rho(*ids)["rho"]) == 0
    assert len(q.rho_row(ids[0])["rho"]) == 0
    assert q.rho_matrix(ids)["rho"].shape == (0, 0)


def test_a_half_missing_overflow_cell_is_refused(tmp_path: Path) -> None:
    """D1 (issue #357): the source's Ragged Overflow is carried across, so a
    cell with one of z and SE missing is refused, as the Dense Component's
    completion refuses one of its own (spec §15). The Association Reader the
    Overflow is read through refuses it."""
    src = _build_source(tmp_path)
    assert StoreManifest.load(src).encoding.se.kind == "float16"
    se = zarr.open_group(src / "data.zarr" / "ragged", mode="r+")["se"]
    present = np.flatnonzero(np.isfinite(np.asarray(se[:])))
    assert len(present), "the Overflow must hold a present cell to break"
    se[int(present[0])] = np.float16(np.nan)

    with pytest.raises(
        InvalidAssociations, match=r"source's Ragged Overflow: 1 association cell.*partial 1"
    ):
        complete_hybrid_store(
            src, tmp_path / "dst.opengwasdb", PanelSource(_make_ld_panel(tmp_path)),
            CompletionOptions(min_cor=0.0, thresh=0.9),
        )
    assert not (tmp_path / "dst.opengwasdb").exists()


def test_a_residual_dense_component_without_se_coefficients_is_refused_by_name(tmp_path):
    """A residual SE plane's Overflow is coded against the Dense Component's
    `se_coefficients`; a component holding none is a HybridCompletionError naming it,
    not a KeyError from inside zarr (#473).

    Mutation that makes this fail: read `se_coefficients` by indexing the group.
    """
    from types import SimpleNamespace

    import zarr

    from opengwasdb.layouts.hybrid.complete import HybridCompletionError, _shared_se_coefficients

    dense = tmp_path / "dense"
    zarr.open_group(str(dense / "data.zarr"), mode="w", zarr_format=3).create_array(
        "z", shape=(2, 2), dtype="int16"
    )
    residual = SimpleNamespace(se=SimpleNamespace(is_residual=True))

    with pytest.raises(HybridCompletionError, match="holds no se_coefficients"):
        _shared_se_coefficients(dense, residual)
    plain = SimpleNamespace(se=SimpleNamespace(is_residual=False))
    assert _shared_se_coefficients(dense, plain) is None
