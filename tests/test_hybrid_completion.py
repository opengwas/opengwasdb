"""Hybrid Reference Completion (issue 058): impute only the Dense Component.

hg19 → hg38 anchors used (all A/G, ALT>REF → z negated on store):
  1:100000  → 1:100000     1:750000  → 1:814620
  1:1000000 → 1:1064620    1:1500000 → 1:1564620
  1:2000000 → 1:2068561    (OFF-PANEL → overflow)
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil as file_ops
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from completion_counts import declared_and_masked
from ld_blocks import write_gzipped_matrix
from residual_fixtures import write_gwas_vcf_with_eaf

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.hybrid.complete import HybridCompletionResult, complete_hybrid_store
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.format import carries_cpra
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.top_hits import read_top_hit_counts
from opengwasdb.validation import validate_store
from opengwasdb.validation.rule import Finding, Severity, ValidationResult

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


def test_hybrid_completion(_completed_hybrid_seed) -> None:
    """The completed Hybrid round trip, read only: it shares the module's release."""
    src, dst, _result = _completed_hybrid_seed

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

    # ADR 0034/issue #68: completion carries the unified schema forward (no
    # phenotype_id/phenotype_label) to the shared analyses.tsv, the one a 0.3.0
    # Hybrid carries: its completed Dense Component has none (#472).
    assert not (dst / "dense" / "analyses.tsv").exists()
    table = read_analyses(dst / "analyses.tsv")
    assert "phenotype_id" not in table.fieldnames
    assert "phenotype_label" not in table.fieldnames
    labels = {r["analysis_id"]: r["analysis_label"] for r in table.rows}
    assert labels["trait_a"] == "Trait A" and labels["trait_c"] == "Trait C"
    assert "completion_median_pearson_r" in table.fieldnames
    assert "completion_n_missing_total" in table.fieldnames

    # The shared root's Top-Hit Counts are the completed Dense Component's plus the
    # Ragged Overflow's own top-hit index (ADR 0032): neither is double-counted.
    rows = sorted(table.rows, key=lambda r: int(r["analysis_index"]))
    dense_counts = read_top_hit_counts(dst / "dense", len(rows))
    overflow_counts = read_top_hit_counts(dst, len(rows))
    for column in dense_counts:
        expected = [
            d + o for d, o in zip(dense_counts[column], overflow_counts[column], strict=True)
        ]
        assert [int(r[column]) for r in rows] == expected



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



def test_a_crossover_folds_its_observation_and_every_count_follows_it(tmp_path: Path) -> None:
    """The LD panel extends the Dense Component over OFF_PANEL_ALID, which already holds
    trait_a's real observation (ES:SE=1.2:0.3, ALT>REF, so z=-4.0). The fold carries the
    observation into the Dense Component, not an imputed guess (#99); the rebuilt 5e-4 tier
    holds it and every Top-Hit Count is the final tiers' (#509); and the result, the manifest
    and the arrays report the same counts (#130). Each was a silent wrong answer.

    The completion runs under #591's benchmark ledger, which must change none of that: its
    phases partition the run, it counts each Dense Top-Hit build apart (the Dense pass's,
    then the one after the fold, #593), and the fold's one crossover is one whole-shard
    write per plane, as the Store's own recorder saw it (#592)."""
    from benchmarks import benchmark_hybrid_finalisation as bench
    from opengwasdb.store_reader.csr import RaggedCSRReader
    from opengwasdb.store_reader.release import release_arrays
    from opengwasdb.store_reader.top_hits import index_group, threshold_key, tier_arrays
    from opengwasdb.variants.axis import VariantAxis

    dst = tmp_path / "dst.opengwasdb"
    source, panel = _build_source(tmp_path), _make_ld_panel_with_crossover(tmp_path)
    started = time.perf_counter()
    result, ledger = bench.measure(lambda: complete_hybrid_store(
        source, dst, PanelSource(panel), CompletionOptions(min_cor=0.0, thresh=0.9),
    ))
    elapsed = time.perf_counter() - started
    validation = validate_store(dst)
    assert validation.ok, validation.errors

    shared_axis = VariantAxis(dst)
    shared_records = shared_axis.all()
    shared_axis.close()
    dense_axis = open_store(dst / "dense").variant_axis(aliases=False)
    dense_records = dense_axis.all()
    dense_axis.close()
    dense_alids = {r.alid for r in dense_records}
    assert OFF_PANEL_ALID in dense_alids, "the fixture's crossover is on the Dense axis"

    # #99: the real observation, not an imputed one, and the Overflow no longer holds it.
    alid_by_index = {r.variant_index: r.alid for r in shared_records}
    r = query_store(dst).analysis("trait_a", observed_only=False)
    by_alid = {
        alid_by_index[int(vi)]: (z, status)
        for vi, z, status in zip(r["variant_index"], r["z"], r["association_status"], strict=True)
    }
    z, status = by_alid[OFF_PANEL_ALID]
    assert status == "observed" and z == pytest.approx(-4.0, rel=5e-3)
    ragged = RaggedCSRReader(dst)
    overflow_alids = {shared_records[int(v)].alid for v in np.unique(ragged._variant_index[:])}
    assert OFF_PANEL_ALID not in overflow_alids and not (overflow_alids & dense_alids)

    # #509: the rebuilt tier holds the hit, and the counts are the final tiers'.
    rows = sorted(read_analyses(dst / "analyses.tsv").rows, key=lambda r: int(r["analysis_index"]))
    trait_a = next(int(r["analysis_index"]) for r in rows if r["analysis_id"] == "trait_a")
    tier = tier_arrays(index_group(release_arrays(dst / "dense"))[threshold_key(5e-4)])
    assert np.isclose(tier["z_values"][tier["cols"] == trait_a], -4.0, rtol=5e-3).any()
    dense_counts = read_top_hit_counts(dst / "dense", len(rows))
    overflow_counts = read_top_hit_counts(dst, len(rows))
    for column in dense_counts:
        assert [int(r[column]) for r in rows] == [
            d + o for d, o in zip(dense_counts[column], overflow_counts[column], strict=True)
        ], column

    # #130: result, manifest provenance and arrays agree.
    prov = StoreManifest.load(dst).provenance
    hybrid = prov["hybrid"]
    assert result.n_variants == len(shared_records) == prov["n_variants"]
    assert result.n_panel == len(dense_records) == hybrid["n_panel"]
    assert result.n_off_panel == result.n_variants - result.n_panel == hybrid["n_off_panel"]
    assert result.n_analyses == len(rows) == prov["n_analyses"]
    assert result.n_overflow == ragged.n_associations == hybrid["n_overflow_associations"]
    shared_by_alid = {r.alid: r.variant_index for r in shared_records}
    assert np.array_equal(
        np.load(dst / "dense" / "dense_to_shared.npy"),
        np.array([shared_by_alid[r.alid] for r in dense_records], dtype=np.int32),
    )
    dense_arrays = open_store(dst).dense_component().arrays(mode="r")
    assert result.n_imputed == int(dense_arrays["imputed"][:].sum())

    # #591: the ledger charged each second once.
    assert ledger["counters"]["crossovers_folded"] == 1
    charged = sum(phase["wall_s"] for phase in ledger["phases"].values())
    assert 0.9 * elapsed <= charged <= elapsed
    summary = bench.summarise(ledger["phases"])
    for category in ("dense_pass.ld_blocks", "dense_pass.index", "dense_pass.band_write",
                     "prior_reads", "indexing.overflow", "overflow_rebuild"):
        assert summary[category]["wall_s"] > 0, category
    # #593: the Dense pass's band write wrote the crossover, once, and nothing wrote over
    # the Dense output after it: one Dense Top-Hit build, from the final cells, and every
    # shard of every plane written once in the whole run.
    counters = ledger["counters"]
    planes = {"imputed", "se", "z"}
    assert _whole_run_writes(ledger, planes) == {
        plane: (_shard_count(dense_arrays[plane]),) * 2 for plane in planes}
    assert counters["calls.dense_index_build_first"] == 1
    assert "calls.dense_index_build_after_fold" not in counters
    assert {"plane_writes", "n_grid", "indexing.dense_after_fold"}.isdisjoint(summary)
    assert counters["crossovers_written"] == 1
    # This Dense Component holds no EAF or r2_pred plane, so nothing writes either.
    assert {"eaf", "r2_pred"}.isdisjoint(set(dense_arrays))
    assert not [k for k in counters if k.startswith(("partitions[", "shard_groups["))]
    # Every tier holds exactly the brute-force answer of the final cells, the crossover's
    # observation among them, and the root's counts are those tiers' (ADR 0107).
    _tiers_are_the_final_cells(dst, OFF_PANEL_ALID)


def _shard_count(array: Any) -> int:
    """How many shards ``array`` has: the product of its grid of whole shards."""
    shards = array.shards or array.chunks
    return math.prod(-(-n // s) for n, s in zip(array.shape, shards, strict=True))


def _whole_run_writes(ledger: dict[str, Any], arrays: set[str]) -> dict[str, tuple[int, int]]:
    """Each Dense grid array's shard writes in the whole run, wherever they were made, and
    the distinct shards they wrote: equal where no shard was written twice."""
    keys = ledger["shard_keys_written"]
    return {array: (keys[array]["writes"], keys[array]["distinct"]) for array in sorted(arrays)}


def _tiers_are_the_final_cells(release: Path, crossover: str | int | None) -> None:
    """Each stored tier of ``release`` answers exactly the rows a brute-force filter of
    each Analysis's decoded associations gives, in genomic order, observed only or not;
    the tier at 5e-4 holds ``crossover``'s observation (its ALID, or its Variant Index row on
    a CPRA axis; None where it holds no hit); and every Analysis's recorded
    Top-Hit Counts are the ones `recount_top_hits` derives from the tiers (#509, ADR 0107):
    a count of the tiers before the crossovers would differ."""
    from opengwasdb.store.top_hit_counts import recount_top_hits
    from opengwasdb.store_reader.stats import z_critical

    def keyed(result: Any) -> list[tuple[int, int, float, int]]:
        return list(zip(result.analysis_index.tolist(), result.variant_index.tolist(),
                        result.z.tolist(), result.status.tolist(), strict=True))

    with query_store(release) as q:
        ids = [row["analysis_id"] for _, row in sorted(q.analyses_table().items())]
        crossover_index = crossover
        if isinstance(crossover, str):
            axis = q.store.variant_axis(aliases=False)
            crossover_index = next(r.variant_index for r in axis.all() if r.alid == crossover)
            axis.close()
        for threshold in (5e-8, 5e-6, 5e-4):
            for observed in (False, True):
                every = [row for aid in ids
                         for row in keyed(q.analysis(aid, observed_only=observed))]
                cut = z_critical(threshold)
                want = sorted((r for r in every if abs(r[2]) >= cut), key=lambda r: r[:2])
                assert keyed(q.top_hits(threshold=threshold, observed_only=observed)) == want
                if threshold == 5e-4 and crossover_index is not None:
                    assert any(r[1] == crossover_index for r in want), "the crossover's hit"
    before = read_analyses(release / "analyses.tsv").rows
    copy = release.parent / f"{release.name}-recounted"
    file_ops.copytree(release, copy)
    recount_top_hits(copy)
    assert read_analyses(copy / "analyses.tsv").rows == before


def _placement(array: object) -> object:
    from opengwasdb.store.shard_groups import Placement

    return Placement.of(array)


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



def test_a_crossover_stays_in_every_owning_blocks_attempts_but_not_the_ceders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#396: a variant two LD blocks share is owned by the block that starts there.
    Every block that owns the crossover fills it and keeps it in its attempts; the
    block that cedes it at its end neither fills nor counts it.

    The fold takes the crossover's fill, so the Dense pass imputed two cells and the
    release holds one: `complete-hybrid` states that one and no other total, and a
    `records/complete.json` beside the Store is held to it (#545). The #595 replay's
    stored fills (`stored_fills`) are that one, not the four attempts."""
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
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    run = CliRunner().invoke(app, [
        "complete-hybrid", str(source), str(completed), "--ld-panel", str(panel),
        "--min-cor", "0.0",
    ])
    assert run.exit_code == 0, run.output

    # Each block that owns the crossover filled it; the ceder neither fills nor counts it.
    assert quality_counts(completed / "dense") == {
        (0, f"1/{name}"): (int(name != "ceder"), 0) for name in blocks
    }
    with query_store(completed) as query:
        status = query.lookup([crossover], ["trait_a"])["association_status"].tolist()
    assert status == ["observed"]
    assert read_analyses(completed / "analyses.tsv").rows[0][
        "completion_n_imputed_total"
    ] == "1", "the unaffected block's fill must survive the corrections"
    overwritten = open_store(completed / "dense").manifest.provenance["completion"]
    assert overwritten["crossover_overwritten"]["n_imputed"] == [1], "fixture: the fold took one"
    # #595's AFR replay reads what the release holds, never the attempts: four blocks
    # counted an attempt, three of them at the crossover, and the release stores one fill.
    from benchmarks.benchmark_completion_calibration_variable_n import stored_fills

    held = stored_fills(completed, completed, ["trait_a"])["trait_a"]
    assert sum(n for n, _ in quality_counts(completed / "dense").values()) == 4
    assert (held["old"], held["corrected"], held["lost"], held["gained"]) == (1, 1, 0, 0)
    # The Dense pass's own total (two fills before the fold) is not printed: the Hybrid's is.
    output = run.output
    assert "imputed, " not in output
    assert output.count("1 imputed dense cells held after the Overflow fold") == 1, output
    summary = json.loads(output.strip().splitlines()[-1])
    assert summary["n_imputed"] == 1  # the CLI's summary
    assert "n_below_floor" not in summary, "a 0.3 completion's summary is unchanged (#565)"
    file_ops.rmtree(panel)
    result = validate_store(completed)
    assert result.ok, result.errors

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


def _crossover_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocks: dict[str, list[str]], fills,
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
    complete_hybrid_store(source, completed, PanelSource(panel), CompletionOptions(min_cor=0.0))
    return source, completed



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



#: A Dense Component of 25 variants x 6 Analyses in 10 x 4 shards, so its last row and
#: column of shards are clipped; Analyses 1 and 4 keep a per-variant N in a narrow grid
#: of 2 columns in 10 x 2 shards (#592).
_FOLD_SHAPE, _FOLD_SHARD, _FOLD_N_COLUMNS = (25, 6), (10, 4), (1, 4)
#: The crossovers, in the source Overflow's order (by Analysis): ``(row, Analysis, z, SE,
#: EAF, N)``. Row 3's and row 21's N go to the grid's columns 0 and 1; row 12's Analysis
#: keeps a column but this row holds no N; row 24's z is past the code's range and its EAF
#: is missing.
_FOLDED = (
    (2, 0, -4.0, 0.3, 0.42, np.nan),
    (3, 1, 2.5, 0.2, 0.1, 18000.0),
    (21, 4, -1.0, 0.1, 0.6, 15000.0),
    (12, 4, 1.5, 0.12, 0.33, np.nan),
    (24, 5, 150.0, 0.05, np.nan, np.nan),
)
#: Each prior plane's value everywhere before the fold: Dense completion's fills, each
#: with a score (code 200), and no N.
_PRIOR = {"z": 100, "se": 0.5, "eaf": 0.25, "r2_pred": 200, "se_exact": 0.5}


def _sharded_fold_component(dense_dir: Path, se_exact_shard: tuple[int, int]) -> object:
    """The fold's target: every plane a 0.4.0 Dense Component holds, filled."""
    from opengwasdb.store.arrays import create_array, open_group_for_write, sharded_compressor
    from opengwasdb.store_reader.encoding.plan import N_GRID_ARRAY, N_MISSING
    from opengwasdb.store_reader.layout import ArrayRole

    root = open_group_for_write(dense_dir / "data.zarr", "w", zarr_format=3)
    for name, dtype, shard in (("z", "int16", _FOLD_SHARD), ("se", "float16", _FOLD_SHARD),
                               ("eaf", "float32", _FOLD_SHARD), ("r2_pred", "uint8", _FOLD_SHARD),
                               ("se_exact", "float32", se_exact_shard)):
        array = create_array(root, name, ArrayRole.DENSE_STATISTIC_PLANE, shape=_FOLD_SHAPE,
                             dtype=dtype, fill_value=0, compressor=sharded_compressor(),
                             inner_chunk=(5, 2), shards=shard)
        array[...] = np.full(_FOLD_SHAPE, _PRIOR[name], dtype=dtype)
    # `create_dense_grid`'s array, in shards small enough to be several here.
    grid = create_array(root, N_GRID_ARRAY, ArrayRole.DENSE_SAMPLE_SIZE_GRID,
                        shape=(_FOLD_SHAPE[0], len(_FOLD_N_COLUMNS)), dtype=np.uint32,
                        fill_value=N_MISSING, compressor=sharded_compressor(),
                        inner_chunk=(5, 2), shards=(10, 2))
    assert tuple(grid.shards) == (10, 2), "fixture: the narrow grid has its own placement"
    return root


@pytest.fixture(scope="module")
def tiny_world(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """The Hybrid finalisation benchmark's `tiny` world (#591): a 0.4.0 Observed-Only Hybrid
    holding every crossover case, built in seconds by the package's own builders."""
    from benchmarks._hybrid_world import WORKLOADS, build_world

    return build_world(tmp_path_factory.mktemp("tiny") / "world", WORKLOADS["tiny"])


def _small_dense_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Completed Dense planes in 64-row shards, one a band: several bands, so a two-worker
    band write forks (`test_check_observed_view`'s patch, at this world's size)."""
    from reader_constants import set_reader_constant

    import opengwasdb.layouts.dense.complete as dense_complete
    import opengwasdb.store_reader.layout as layout_module

    set_reader_constant(monkeypatch, layout_module, "DENSE_SHARD_SHAPE", (64, 4))
    set_reader_constant(monkeypatch, layout_module, "DENSE_CHUNK_SHAPE", (32, 2))
    monkeypatch.setattr(dense_complete, "DEFAULT_CHUNK_SHAPE", (32, 2))
    monkeypatch.setattr(dense_complete, "_BAND_ROWS", 64)


#: The completed Dense Component's planes, each of which a band writes whole.
_PLANES = ("z", "se", "eaf", "r2_pred", "n")


def _scratch_mappings(where: str) -> tuple[int, int]:
    """How many of this process's mappings are of files whose path holds ``where``, and how
    many of their bytes are resident, as Linux reports them (`/proc/self/smaps`):
    file-backed pages, which count toward the resident memory a worker pool is sized by,
    and which `tracemalloc` never sees."""
    count = resident = 0
    inside = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        fields = line.split()
        if fields and re.fullmatch(r"[0-9a-f]+-[0-9a-f]+", fields[0]):
            inside = len(fields) >= 6 and where in " ".join(fields[5:])
            count += inside
        elif inside and fields[:1] == ["Rss:"]:
            resident += int(fields[1]) * 1024
    return count, resident


_MiB = 1024**2

#: Hosts the band write is sized against, as `opengwasdb.encoding.memory` reads them:
#: `MemAvailable` and the parent's resident set, in bytes. ``tight`` holds no band worker
#: beside its 459 MiB parent (the parent of the GitHub runner of CI run 50589760066 on
#: ec3991ef), and ``ample`` has room for two.
_BAND_WRITE_HOSTS = {
    "ample": (4 * 16_384 * _MiB, 459 * _MiB),
    # A budget that holds no band worker beside the parent. The hosted runner's 3,493 MiB
    # held none at the unmeasured 4 GiB band (#597); at the measured estimate (#599) it
    # holds two of the tiny world's 768 MiB bands, so the inline route is a smaller host's.
    "tight": (4 * 1_024 * _MiB, 459 * _MiB),
}


def _band_write_host(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    """The memory readings `pool_workers` sizes the band write's pool from, and the band
    write cuts its bands into parts by (`_shards_a_part`, which reads them by its own import),
    fixed to ``host``'s, so the route a two-worker request takes is the case's, not the
    machine's: a 16 GB runner cut its bands into parts where a larger host did not."""
    import opengwasdb.encoding.memory as memory
    import opengwasdb.layouts.dense.complete as dense_complete

    available, parent = _BAND_WRITE_HOSTS[host]
    for owner in (memory, dense_complete):
        monkeypatch.setattr(owner, "available_memory_bytes",
                            lambda path=memory.MEMINFO: available)
        monkeypatch.setattr(owner, "resident_bytes", lambda path=memory.SELF_STATUS: parent)


def _band_write_pools(records: list[logging.LogRecord]) -> list[str]:
    """What the band write's pool sizing said, its warnings and its count."""
    from opengwasdb.layouts.dense.complete import BAND_PHASE

    return [r.getMessage() for r in records if r.getMessage().startswith(f"{BAND_PHASE}: ")]


@pytest.mark.parametrize(
    ("n_workers", "host", "band_workers"),
    [(1, None, 1), (2, "ample", 2), (2, "tight", 1)],
    ids=["one-worker", "two-workers", "two-workers-inline-within-a-tight-budget"],
)
def test_every_crossover_is_written_once_in_the_dense_output(
    tiny_world: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, n_workers: int, host: str | None, band_workers: int,
) -> None:
    """The `tiny` world's crossovers land on fills, on cells that failed to impute, on cells
    skipped below the floor, and for an Analysis left Observed-Only by name (#591). Each
    probe holds the literal answer worked from the world's formulas -- the observation's z,
    SE, EAF and N, no score -- both validators pass, and the Dense records count what the
    crossovers overwrote, each kind present (#362, #565). The Dense pass writes every
    crossover in its band write, once (#593): every shard of every plane, the `n` grid's
    included, is written once in the whole run, by the parent or a forked band worker, and
    the Dense Top-Hit Index is built once, from the final cells. Two requested workers fork
    every band where the host's budget holds two band workers, and run every band in the
    parent where it holds none, as the hosted runner's did (#597). At one worker, its inline
    LD pass opens the source's release and grid reader once for every block, and each block
    its own variant axis, closed with it (#593; `test_an_inline_ld_pass_opens_its_source_once`).
    Two requested workers write each band in parts, a column shard each, as a runner whose
    budget holds no two whole bands does (#599): the benchmark records each part, and its
    ledger takes a band's parts together, so every count is a whole band's."""
    import opengwasdb.layouts.dense.complete as dense_complete
    from benchmarks import benchmark_hybrid_finalisation as bench
    from opengwasdb.store_reader.release import release_arrays
    from tests.test_dense_completion import _Openings

    _small_dense_shards(monkeypatch)
    if host is not None:
        _band_write_host(monkeypatch, host)
        monkeypatch.setattr(dense_complete, "_PART_SHARDS", 1)
    caplog.set_level(logging.INFO, logger="opengwasdb.encoding.memory")
    at_fit: list[tuple[int, int]] = []
    fit = dense_complete._complete_pending_blocks

    def entering_the_fit(*args: Any, **kwargs: Any) -> Any:
        at_fit.append(_scratch_mappings("/.overflow-scratch/"))
        return fit(*args, **kwargs)

    monkeypatch.setattr(dense_complete, "_complete_pending_blocks", entering_the_fit)
    sized: list[tuple[int, int]] = []
    sizes = dense_complete._band_workers

    def sizing(requested: int, analyses: int, rows: int, bands: int, busiest: int) -> int:
        sized.append((bands, busiest))
        return sizes(requested, analyses, rows, bands, busiest)

    monkeypatch.setattr(dense_complete, "_band_workers", sizing)
    openings = _Openings(monkeypatch)
    dst = tmp_path / "completed"
    report = bench.complete_once(tiny_world, dst, n_workers)
    parts = report["worker_parts"]
    if n_workers == 2 and band_workers == 2:
        # fixture: each band was written in parts, each recorded by the worker that wrote it.
        assert parts and min(parts.values()) > 1, parts
    else:
        assert parts == {}, parts
    # fixture: the band write's pool was sized for this case's host, to its band workers.
    # One requested worker never reads the host; two say what they found.
    pools = _band_write_pools(caplog.records)
    if n_workers == 1:
        assert pools == [], pools
    else:
        assert pools[-1].startswith(f"Band write: {band_workers} of 2 worker(s); "), pools
        overruns = [m for m in pools if m.endswith("running on one worker, which will overrun it")]
        assert len(overruns) == (band_workers == 1), pools
    if n_workers == 1:
        [(stores, readers, axes, closed, blocks)] = openings.counts()
        assert blocks >= 2, "fixture: several blocks"
        assert (stores, readers, axes, closed) == (1, 1, blocks, blocks)
    reference = bench.reference(tiny_world, dst)
    assert bench.reference_problems(reference, "tiny") == []
    # The decoded Overflow and the placed crossovers were files in the staging, never
    # published, and none of them is mapped as the fit starts (#593 review).
    assert not any(p.name == ".overflow-scratch" for p in dst.rglob("*"))
    assert at_fit == [(0, 0)], at_fit

    completion = reference["manifests"]["dense"]["provenance"]["completion"]
    overwritten = {key: sum(values) for key, values in completion["crossover_overwritten"].items()}
    assert min(overwritten.values()) > 0, f"fixture: every kind is overwritten {overwritten}"
    arrays = release_arrays(dst / "dense")
    shards = {plane: _shard_count(arrays[plane]) for plane in _PLANES}
    assert min(shards.values()) > 1, "fixture: several shards a plane"
    written = report["shard_keys_written"]
    assert {plane: (written[plane]["writes"], written[plane]["distinct"]) for plane in _PLANES} == {
        plane: (count, count) for plane, count in shards.items()}
    assert report["headline"]["dense_index_builds"] == 1
    assert {"plane_writes", "n_grid", "indexing.dense_after_fold"}.isdisjoint(report["summary"])
    counters = report["counters"]
    assert counters["crossovers_written"] == counters["crossovers_folded"] == (
        overwritten["n_imputed"] + overwritten["n_missing"])
    # The pool was sized for the band holding the most crossovers (#594): some, not all.
    [(bands, busiest)] = sized
    assert bands > 1 and 0 < busiest < counters["crossovers_written"], sized
    # At two band workers every band ran in a fork and recorded its writes and its own
    # timers there: the workers' bytes beside the parent's, their clocks apart from its
    # elapsed time; at one the parent ran every band and its own phases hold them.
    assert report["instrumented_code"] == "593"
    by_workers, timers = report["worker_shard_writes"], report["worker_time"]
    run = {"n_workers": n_workers, "complete": report}
    parent_writes = [p for p in report["phases"] if p.endswith("/crossover_write")]
    if band_workers == 1:
        assert (report["worker_bands"], by_workers, timers["bands"]) == ([], {}, [])
        assert report["unrecorded_bands"] == [] and bench._worker_bytes(run) == 0.0
        # A two-worker request run inline records no worker clock, which the benchmark
        # reports as missing rather than as a worker that took no time.
        assert bench._worker_timer(run, "wall_s") == (0.0 if n_workers == 1 else None)
        assert parent_writes != []
    else:
        z = arrays["z"]
        assert report["worker_bands"] == list(range(-(-z.shape[0] // z.shards[0])))
        assert report["unrecorded_bands"] == []
        # A band written in parts has its narrow `n` rows written by the parent, which no
        # part's columns cover whole (`_take_parts`); every other plane by its workers.
        by_parts = [plane for plane in _PLANES if plane != "n"]
        assert "n" not in by_workers and "n" in shards, (by_workers, shards)
        assert {plane: by_workers[plane]["writes"] for plane in by_parts} == {
            plane: shards[plane] for plane in by_parts}
        assert bench._worker_bytes(run) == sum(e["bytes"] for e in by_workers.values()) > 0
        assert timers["bands"] == report["worker_bands"] and parent_writes == []
        crossover_write = timers["phases"]["crossover_write"]
        assert crossover_write["calls"] == sum(parts.values())
        assert 0 < crossover_write["wall_s"] < timers["wall_s"] and timers["cpu_s"] > 0
        assert bench._worker_timer(run, "crossover_write") == crossover_write["wall_s"]


def _placed_crossovers_of(
    n: np.ndarray, *, grid: bool, scratch: Path, rows: tuple[int, ...] = (2, 3, 12, 21, 24),
) -> tuple[Any, dict[str, int]]:
    """A `_Crossovers` over five Overflow associations of six Analyses, each on the Dense
    axis at ``rows``, its Ns ``n``, placing into ``scratch``; the Dense Component's `n` grid
    of Analyses 1 and 4, or none. The rows ascend as the variants do, as both axes keep one
    order."""
    import dataclasses

    from opengwasdb.layouts.hybrid.complete import _Crossovers, _SourceOverflow
    from opengwasdb.store_reader.encoding.plan import (
        EncodingMeasurements,
        NGridEncoding,
        StoreEncoding,
    )

    encoding = dataclasses.replace(
        StoreEncoding.decide(EncodingMeasurements(n_analyses=6)),
        n_grid=NGridEncoding((1, 4)) if grid else None)
    overflow = _SourceOverflow(
        offsets=np.array([0, 1, 2, 2, 2, 4, 5]),
        variant_index=np.arange(5, dtype=np.int32),
        z=np.array([-4.0, 2.5, -1.0, 1.5, 150.0], dtype=np.float32),
        se=np.array([0.3, 0.2, 0.1, 0.12, 0.05], dtype=np.float32),
        eaf=np.array([0.42, 0.1, 0.6, 0.33, np.nan], dtype=np.float32),
        n_analyses=6,
        vi_to_key={k: f"1:{r}:A:G" for k, r in enumerate(rows)},
        source_key_by_key={}, rsid_by_alid={}, n=n,
    )
    return _Crossovers(overflow, encoding, scratch), {f"1:{r}:A:G": r for r in rows}


def _wide_overflow(
    empty: tuple[int, ...], crossing: list[int], scratch: Path,
) -> tuple[Any, dict[str, int], np.ndarray]:
    """A `_Crossovers` over 40 Analyses of 10,000 Overflow associations each but ``empty``,
    which hold none (their offsets repeat), each Analysis over the same 10,000 variants; the
    variants ``crossing`` on the completed Dense axis, at row 100,000 + the variant. Also
    each association's Analysis, worked from the sizes."""
    import dataclasses

    from opengwasdb.layouts.hybrid.complete import _Crossovers, _SourceOverflow
    from opengwasdb.store_reader.encoding.plan import EncodingMeasurements, StoreEncoding

    n_analyses, per = 40, 10_000
    sizes = np.array([0 if a in empty else per for a in range(n_analyses)])
    total = int(sizes.sum())
    overflow = _SourceOverflow(
        offsets=np.concatenate([[0], np.cumsum(sizes)]),
        variant_index=np.tile(np.arange(per, dtype=np.int32), n_analyses - len(empty)),
        z=np.full(total, 2.0, dtype=np.float32), se=np.full(total, 0.1, dtype=np.float32),
        eaf=np.full(total, 0.3, dtype=np.float32), n_analyses=n_analyses,
        vi_to_key={v: f"1:{v + 1}:A:G" for v in range(per)},
        source_key_by_key={}, rsid_by_alid={}, n=None,
    )
    encoding = dataclasses.replace(
        StoreEncoding.decide(EncodingMeasurements(n_analyses=n_analyses)), n_grid=None)
    row_of = {f"1:{v + 1}:A:G": 100_000 + v for v in crossing}
    return _Crossovers(overflow, encoding, scratch), row_of, np.repeat(np.arange(n_analyses), sizes)


@pytest.mark.parametrize("crossing", [list(range(0, 10_000, 400)), []],
                         ids=["crossovers", "none"])
def test_placing_crossovers_holds_nothing_one_an_association_or_a_crossover(
    crossing: list[int], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Placing a Hybrid's crossovers before the Dense pass's fit makes no array as long as
    the Overflow -- an Analysis index, a key or a mask one an association -- and keeps
    nothing one a crossover in memory through the fit (#593 review): the cells are written
    to files a chunk at a time, by Analysis and row, and each band finds its own. An
    Overflow of 2.7 billion associations would otherwise hold tens of gigabytes through
    every LD block. The cells keep each crossover's position, not a copy of its observation,
    which its band gathers when it writes it. An Analysis with no association (a repeated
    offset) leaves every later crossover in its own Analysis, one left out for its SE is
    counted in its own, and with no crossover nothing is placed."""
    import tracemalloc

    from opengwasdb.completion.crossover_cells import FileColumn
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    monkeypatch.setattr(hybrid_complete, "_PLACEMENT_CHUNK", 4_096, raising=False)
    empty = (0, 7, 8, 39)
    crossovers, row_of, analysis_of = _wide_overflow(empty, crossing, tmp_path / "scratch")
    overflow = crossovers.overflow
    total = len(overflow.variant_index)
    expected = np.flatnonzero(np.isin(overflow.variant_index, crossing))
    assert total == len(analysis_of) == 360_000 and len(expected) == 36 * len(crossing)
    if crossing:  # one crossover of Analysis 9, after the two empty ones, unstorable
        unstorable = int(overflow.offsets[9]) + crossing[1]
        overflow.se[unstorable] = 1e5
        expected = expected[expected != unstorable]
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        cells = crossovers.place(row_of)
        retained, peak = (m - before for m in tracemalloc.get_traced_memory())
    finally:
        tracemalloc.stop()
    # By Analysis, and within one by row, as the Overflow holds them.
    assert cells.positions[:].tolist() == expected.tolist()
    assert cells.rows[:].tolist() == (100_000 + overflow.variant_index[expected]).tolist()
    assert cells.columns[:].tolist() == analysis_of[expected].tolist()
    selection = crossovers.selected()
    assert selection.n_crossing == 36 * len(crossing)
    assert selection.left_out.tolist() == [int(bool(crossing) and a == 9) for a in range(40)]
    # Nothing one an association or one a crossover kept, nor made but a chunk's: what is
    # kept is each Overflow variant's completed row (16 bytes) and one an Analysis. A mask
    # one an association alone would be 360,000 bytes.
    per_variant = 16 * len(overflow.vi_to_key) + 64 * 1024
    assert retained <= per_variant, retained
    assert peak <= 2 * per_variant + 64 * 4_096 + 64 * 1024, peak
    assert isinstance(cells.positions, FileColumn), "a file's, read a window at a time"
    assert cells.observations.z is overflow.z and cells.observations.se is overflow.se
    observed = cells.observed(np.arange(len(cells)))
    assert observed.z.tolist() == [2.0] * len(cells)
    assert np.isnan(observed.n).all()
    # A band finds its own cells, in row order and in a row by Analysis, and no other.
    if crossing:
        r0, r1 = 100_000 + crossing[3], 100_000 + crossing[6]
        band = cells.within(r0, r1)
        want = [(r, a) for r, a in sorted(zip(cells.rows[:].tolist(), cells.columns[:].tolist(),
                                               strict=True)) if r0 <= r < r1]
        assert list(zip(cells.rows[band].tolist(), cells.columns[band].tolist(),
                        strict=True)) == want
        assert len(want) == 3 * 36


@pytest.mark.parametrize(("grid", "n_at", "analysis"), [
    # No grid at all, and the first crossover (Analysis 0) holds an N.
    (False, 0, 0),
    # A grid of Analyses 1 and 4; Analysis 5's crossover holds an N it has no column for.
    (True, 4, 5),
])
def test_a_crossover_n_with_no_grid_column_is_refused_by_name_when_placed(
    grid: bool, n_at: int, analysis: int, tmp_path: Path,
) -> None:
    """A crossover holding an N where the Dense Component keeps no column for its Analysis
    would lose it: a HybridCompletionError naming the Analysis, raised as the crossovers are
    placed, which the Dense pass does before any block runs or any plane is written (#592
    review, #593). Each N the grid keeps goes to its own Analysis's column. Two crossovers of
    one Analysis whose rows do not ascend as its variants do -- two axes out of one order,
    which a band's search would miss -- are refused as they are placed."""
    from opengwasdb.completion.crossover_cells import CrossoverError
    from opengwasdb.layouts.hybrid.complete import HybridCompletionError

    n = np.full(5, np.nan)
    n[n_at] = 12_000.0
    crossovers, row_of = _placed_crossovers_of(n, grid=grid, scratch=tmp_path / "refused")
    with pytest.raises(HybridCompletionError, match=f"analysis_index {analysis} holds an N"):
        crossovers.place(row_of)
    assert crossovers.selection is None

    held = np.array([np.nan, 18_000.0, np.nan, 15_000.0, np.nan])
    kept, row_of = _placed_crossovers_of(held, grid=True, scratch=tmp_path / "kept")
    cells = kept.place(row_of)
    assert cells.rows[:].tolist() == [2, 3, 12, 21, 24]
    assert cells.columns[:].tolist() == [0, 1, 4, 4, 5]
    assert cells.n_columns[:].tolist() == [-1, 0, -1, 1, -1]
    observed = cells.observed(np.arange(len(cells)))
    assert observed.n is not None and observed.n[1] == 18_000.0 and observed.n[3] == 15_000.0
    assert observed.z.tolist() == pytest.approx([-4.0, 2.5, -1.0, 1.5, 150.0])

    swapped, row_of = _placed_crossovers_of(
        held, grid=True, scratch=tmp_path / "swapped", rows=(2, 3, 21, 12, 24))
    with pytest.raises(CrossoverError, match="Dense row 12, analysis_index 4, or one out of"):
        swapped.place(row_of)


def test_a_crossover_n_is_refused_before_any_block_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal of an N with nowhere to go comes before the Dense pass runs a block: the
    LD blocks are the expensive part, and a refusal after them wastes them (#593). The
    fixture's Dense Component keeps no `n` grid; its crossover is given an N here."""
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from opengwasdb.layouts.hybrid.complete import HybridCompletionError

    real = hybrid_complete._read_source_overflow

    def with_n(*args: Any, **kwargs: Any) -> Any:
        import dataclasses

        overflow = real(*args, **kwargs)
        assert overflow.n is None, "fixture: the Overflow keeps no N"
        return dataclasses.replace(overflow, n=np.full(len(overflow.z), 20_000.0))

    blocks: list[int] = []
    run_block = dense_complete._run_block
    monkeypatch.setattr(hybrid_complete, "_read_source_overflow", with_n)
    monkeypatch.setattr(dense_complete, "_run_block",
                        lambda *a, **k: blocks.append(1) or run_block(*a, **k))
    source, panel = _build_source(tmp_path), _make_ld_panel_with_crossover(tmp_path)
    with pytest.raises(HybridCompletionError, match="holds an N, but the Dense Component's n"):
        complete_hybrid_store(source, tmp_path / "dst", PanelSource(panel),
                              CompletionOptions(min_cor=0.0, thresh=0.9))
    assert blocks == []
    assert not (tmp_path / "dst").exists()


def test_a_crossover_written_twice_missed_or_misplaced_is_refused() -> None:
    """Each crossover has one owner, written once (#593): two for one cell are refused as
    they are placed; so is one on a row the source's Dense grid holds, whose cell is
    observed already; a band write that wrote fewer or more than it was given, and a
    completed axis that names a crossover's variant at another row than its band write
    used, are refused before any record is written."""
    import dataclasses
    from types import SimpleNamespace

    from opengwasdb.completion.crossover_cells import (
        CrossoverCells,
        CrossoverError,
        Observations,
        Overwritten,
    )
    from opengwasdb.layouts.dense.complete import (
        _placed_crossovers,
        _require_every_crossover_written,
    )
    from opengwasdb.layouts.hybrid.complete import (
        HybridCompletionError,
        _require_written,
        _Selection,
    )

    def cells(rows: list[int], columns: list[int]) -> CrossoverCells:
        k = len(rows)
        held = Observations(*(np.ones(k, dtype=np.float32),) * 3)
        return CrossoverCells.of(np.array(rows), np.array(columns), np.full(k, -1),
                                 np.arange(k), held)

    with pytest.raises(CrossoverError, match="two crossovers for Dense row 3, analysis_index 1"):
        cells([3, 5, 3], [1, 0, 1])
    two = cells([5, 3], [0, 1])
    assert (two.rows.tolist(), two.columns.tolist()) == ([5, 3], [0, 1]), "by Analysis"
    assert two.within(0, 8).tolist() == [1, 0], "a band's in row order"

    axis = SimpleNamespace(n_variants=8, n_analyses=2, new_alid_to_idx={},
                           out_to_src=np.array([0, 1, 2, -1, -1, 4, -1, -1]),
                           merged_variants=[SimpleNamespace(alid=f"v{i}") for i in range(8)])
    with pytest.raises(CrossoverError, match="row 5 \\(v5\\), which the source's Dense grid"):
        _placed_crossovers(SimpleNamespace(place=lambda row_of: two), axis)
    assert _placed_crossovers(SimpleNamespace(place=lambda row_of: cells([3, 6], [1, 0])),
                              axis) is not None

    record = dataclasses.replace(Overwritten.zeros(2, residual=False), n_cells=1)
    plan = SimpleNamespace(crossovers=two)
    for written in (record, dataclasses.replace(record, n_cells=3), None):
        with pytest.raises(CrossoverError, match="wrote [0-9] of 2 crossovers"):
            _require_every_crossover_written(plan, SimpleNamespace(overwritten=written))
    _require_every_crossover_written(
        plan, SimpleNamespace(overwritten=dataclasses.replace(record, n_cells=2)))

    # Overflow associations of variants a, b, c; a and c placed, at rows 3 and 6.
    overflow = SimpleNamespace(variant_index=np.array([10, 11, 12]),
                               vi_to_key={10: "a", 11: "b", 12: "c"})
    held = Observations(*(np.ones(3, dtype=np.float32),) * 3)
    placed = CrossoverCells.of(np.array([6, 3]), np.array([0, 1]), np.full(2, -1),
                               np.array([2, 0]), held)
    selection = _Selection(SimpleNamespace(), 2, np.zeros(2, dtype=np.int64), placed)
    dense = SimpleNamespace(overwritten=dataclasses.replace(record, n_cells=2),
                            alid_to_row={"a": 3, "c": 7})
    with pytest.raises(HybridCompletionError, match="at another row than its band write"):
        _require_written(dense, selection, overflow)
    del dense.alid_to_row["c"]  # the published axis lost c: its row is none, not 6
    with pytest.raises(HybridCompletionError, match="at another row than its band write"):
        _require_written(dense, selection, overflow)
    dense.alid_to_row["c"] = 6
    assert _require_written(dense, selection, overflow) is dense.overwritten
    # Looked up by table, one an association (#599): a variant no Overflow association
    # uses, or past the source's axis, is refused, never read as a row.
    from opengwasdb.layouts.hybrid.complete import _VariantRows

    rows = _VariantRows.of({12: "c", 10: "a", 11: "b"}, {"a": 3, "c": 6})
    assert rows.rows(np.array([12, 10, 11, 12])).tolist() == [6, 3, -1, 6]
    assert rows.crossing(np.array([11, 10])).tolist() == [False, True]
    for unknown in (9, 13, -1):
        with pytest.raises(HybridCompletionError, match=f"variant_index {unknown} is not"):
            rows.rows(np.array([10, unknown]))
    dense.overwritten = record
    with pytest.raises(HybridCompletionError, match="wrote 1 crossover\\(s\\) of the 2"):
        _require_written(dense, selection, overflow)


def test_each_band_s_crossovers_are_counted_from_their_placement(tmp_path: Path) -> None:
    """How many crossovers each band holds, counted from the placed cells' rows alone, in
    files as a Hybrid places them (#594): no observation is read, so sizing the band write's
    pool rereads nothing of the source."""
    from opengwasdb.completion.crossover_cells import CrossoverSpill, Observations

    held = Observations(*(np.ones(6, dtype=np.float32),) * 3)
    spill = CrossoverSpill(tmp_path / "crossovers", held)
    # Analysis 0 at rows 1, 5 and 9; Analysis 2 at rows 4, 5 and 11; bands of 4 rows.
    spill.add(np.array([1, 5, 9, 4, 5, 11]), np.array([0, 0, 0, 2, 2, 2]),
              np.full(6, -1), np.arange(6))
    cells = spill.cells()
    observed = cells.observations
    gathered: list[int] = []
    real = observed.at

    def counting(positions: np.ndarray) -> Any:
        gathered.append(len(positions))
        return real(positions)

    object.__setattr__(observed, "at", counting)
    assert cells.per_band(4, 3).tolist() == [1, 3, 2]
    assert cells.per_band(4, 4).tolist() == [1, 3, 2, 0]
    assert gathered == [], "no observation is read to count them"


def test_a_band_write_pool_budgets_its_busiest_band_s_crossovers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """The #593 review's case at full logical size, allocating none of it: a 200,000-row
    band of ADR 0080's 2,514 Analyses holding 200 million crossovers. Its values, codes and
    crossover arrays take at least 18.65 GB, over the 14.89 GB a band alone is budgeted, so
    a worker's estimate counts the busiest band's crossovers and the parent's share of its
    result (#594), and a host two crossover-free bands fit runs this one band at a time."""
    import logging

    import opengwasdb.encoding.memory as memory
    from opengwasdb.layouts.dense import complete as dense_complete

    rows, analyses, crossovers, bands = 200_000, 2_514, 200_000_000, 3
    free = memory.worker_bytes(dense_complete._band_bytes(analyses, rows))
    assert free == pytest.approx(14.89e9, rel=0.01), "fixture: the band's estimate (#599)"
    busy = memory.worker_bytes(dense_complete._band_bytes(analyses, rows, crossovers))
    assert busy >= 18.65e9, busy
    assert dense_complete._band_result_bytes(analyses, rows, crossovers) >= (
        dense_complete._band_result_bytes(analyses, rows) + 36 * crossovers)

    parent = 1 << 30
    # A band's worker also keeps what it frees, which the pool counts (#599 round 3).
    per_worker = free + dense_complete.KEPT_FREE_BYTES + (
        memory.RESULTS_HELD_PER_WORKER * dense_complete._band_result_bytes(analyses, rows))
    available = memory.MEMORY_BUDGET_DIVISOR * (parent + 2 * per_worker)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda path=memory.MEMINFO: available)
    monkeypatch.setattr(memory, "resident_bytes", lambda path=memory.SELF_STATUS: parent)
    with caplog.at_level(logging.INFO, logger=memory.log.name):
        assert dense_complete._band_workers(2, analyses, rows, bands, 0) == 2
        assert dense_complete._band_workers(2, analyses, rows, bands, crossovers) == 1
    assert any("200,000,000 crossovers" in r.getMessage() for r in caplog.records)


#: Band-worker footprints measured with `complete-hybrid` on real Stores (#599): each band's
#: peak RSS (`VmHWM`, reset per band) less its worker's RSS at the fork, which is the
#: parent's pages it shares. (Analyses, rows, crossovers, bytes): OGS-00011's worst of 122
#: 200,000-row bands of 3,317 Analyses, its band with the fewest crossovers, and the worst
#: of 104 bands of the 2-Analysis OGS-00033 sample (#587).
_MEASURED_BANDS = [
    (3_317, 200_000, 18_901_972, int(15.59 * 1024**3)),
    (3_317, 200_000, 1_435_930, int(13.72 * 1024**3)),
    (2, 200_000, 24, int(14.1 * 1024**2)),
]


@pytest.mark.parametrize(("analyses", "rows", "crossovers", "measured"), _MEASURED_BANDS)
def test_a_band_s_estimate_covers_its_measured_footprint_without_overstating_it(
    analyses: int, rows: int, crossovers: int, measured: int
) -> None:
    """The band write's pool divides the host by `_band_bytes` (#599): it must cover every
    measured band, with room, or a pool overruns the host; overstated, the pool runs
    fewer workers than the host holds (OGS-00011's ran 9 of 32, then 6 of 12, at a 23.3 GiB
    estimate of a 15.6 GiB band). A wide band within 35% above its measurement; a narrow one,
    whose estimate is the fixed part, of one step's intermediates, under 256 MiB beside it."""
    from opengwasdb.layouts.dense import complete as dense_complete

    estimate = dense_complete._band_bytes(analyses, rows, crossovers)
    assert estimate >= 1.2 * measured if analyses > 2 else estimate >= measured
    assert estimate <= (1.35 * measured if analyses > 2 else measured + 256 * 1024**2)


@pytest.mark.parametrize(("scored", "observed_code"), [(True, 255), (False, 0)])
def test_a_crossover_over_an_observed_cell_is_refused(scored: bool, observed_code: int) -> None:
    """A band's crossover meeting a cell its band holds observed -- no fill in its mask
    (no score in a 0.4.0 `r2_pred`, flag 0 in a 0.3 `imputed`) and a value -- is refused
    by row: a crossover never has a second owner (#593). Over a fill or a missing cell it
    counts what it replaced, per Analysis, and those skipped below the floor."""
    from types import SimpleNamespace

    from opengwasdb.completion.crossover_cells import CrossoverError
    from opengwasdb.layouts.dense.complete import _replaced

    mask = "r2_pred" if scored else "imputed"
    fill = 40 if scored else 1
    codec = SimpleNamespace(plan=SimpleNamespace(se=SimpleNamespace(is_residual=False)))
    skips = SimpleNamespace(skipped=lambda rows, cols: rows == 12)
    plan = SimpleNamespace(scored=scored, mask=mask, skips=skips, codec=codec, n_analyses=3)
    z = np.array([[np.nan, 1.5, np.nan], [2.0, np.nan, np.nan]], dtype=np.float32)
    codes = {mask: np.array([[observed_code, fill, observed_code],
                             [observed_code, observed_code, observed_code]], dtype=np.uint8)}
    rows, local = np.array([10, 11, 12]), np.array([0, 1, 1])
    record = _replaced(plan, z, codes, rows, local, np.array([1, 1, 2]))
    assert [record.imputed.tolist(), record.missing.tolist(), record.skipped.tolist()] == [
        [0, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert record.n_cells == 3 and record.written_se is None
    with pytest.raises(CrossoverError, match="row 11 meets an observed cell"):
        _replaced(plan, z, codes, np.array([10, 11]), np.array([0, 1]), np.array([1, 0]))


def test_a_completion_without_crossovers_writes_none_and_indexes_once(tmp_path: Path) -> None:
    """The no-crossover control: the LD panel adds no Overflow variant, so the Dense pass is
    given crossovers and writes none; its records hold no `crossover_overwritten`; the
    Dense Top-Hit Index is built once and every plane's shard written once (#593)."""
    from benchmarks import benchmark_hybrid_finalisation as bench

    dst = tmp_path / "dst.opengwasdb"
    source, panel = _build_source(tmp_path), _make_ld_panel(tmp_path)
    _, ledger = bench.measure(lambda: complete_hybrid_store(
        source, dst, PanelSource(panel), CompletionOptions(min_cor=0.0, thresh=0.9)))
    assert validate_store(dst).ok
    arrays = open_store(dst).dense_component().arrays(mode="r")
    planes = {"imputed", "se", "z"}
    assert _whole_run_writes(ledger, planes) == {
        plane: (_shard_count(arrays[plane]),) * 2 for plane in planes}
    counters = ledger["counters"]
    assert counters["calls.dense_index_build_first"] == 1
    assert "calls.dense_index_build_after_fold" not in counters
    completion = StoreManifest.load(dst / "dense").provenance["completion"]
    assert "crossover_overwritten" not in completion
    assert (counters["crossovers_folded"], counters["crossovers_written"]) == (0, 0)


def test_a_partition_of_other_cells_is_refused_before_a_plane_is_written(
    tmp_path: Path,
) -> None:
    """`write_dense_cells` handed a partition of other cells, the same cells in another
    order here, would put each value in another cell: it is refused, and no shard of any
    plane is written (#592)."""
    import dataclasses

    from opengwasdb.encoding.association_codec import AssociationCodec, CellValues, Placement
    from opengwasdb.encoding.planes import write_dense_cells
    from opengwasdb.store.arrays import count_shard_writes, open_group_for_write
    from opengwasdb.store.shard_groups import CellPartitions
    from opengwasdb.store_reader.encoding.plan import (
        EafEncoding,
        EncodingMeasurements,
        StoreEncoding,
    )

    encoding = dataclasses.replace(
        StoreEncoding.decide(EncodingMeasurements(n_analyses=_FOLD_SHAPE[1])),
        eaf=EafEncoding("float32"))
    _sharded_fold_component(tmp_path / "dense", _FOLD_SHARD)
    root = open_group_for_write(tmp_path / "dense" / "data.zarr", "a")
    rows, cols = np.array([2, 21], dtype=np.int64), np.array([0, 4], dtype=np.int64)
    encoded = AssociationCodec.of_component(root, encoding).encode(
        CellValues(np.array([1.0, 2.0], np.float32), np.array([0.1, 0.2], np.float32),
                   np.array([0.3, 0.4], np.float32)),
        Placement.pairs(rows, cols, _FOLD_SHAPE[1]), where="test",
        carried=np.ones(2, dtype=bool))
    with count_shard_writes() as recorder, pytest.raises(ValueError, match="other coordinates"):
        write_dense_cells(root, encoding, rows, cols, encoded,
                          cells=CellPartitions(rows[::-1], cols[::-1]))
    assert recorder.chunk_writes() == {}


def test_a_residual_dense_component_without_se_coefficients_is_refused_by_name(tmp_path):
    """A residual SE plane's Overflow is coded against the Dense Component's
    `se_coefficients`; a component holding none is a HybridCompletionError naming it,
    not a KeyError from inside zarr (#473).

    Mutation that makes this fail: read `se_coefficients` by indexing the group.
    """
    from types import SimpleNamespace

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


def test_the_union_sort_keys_each_chromosome_spelling_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The completed Hybrid's shared axis is sorted by `sorted_alids` (`_remap_shared_axis`),
    whose order is `alid_sort_key`'s, exactly, whatever spelling a chromosome is given in.
    Its key is the work of a row's chromosome, normalised and ranked: once a spelling, not
    once a row, as #593's profile found it at most of the union's 2.3 s on the sparse world.
    An unsupported chromosome is refused as before."""
    from opengwasdb.store_reader.identity import UnsupportedChromosome
    from opengwasdb.variants import axis

    spellings = ["1", "chr1", "2", "10", "chr10", "X", "chrX", "23", "Y", "MT", "chrM",
                 "GL000192.1", "22"]
    rng = np.random.default_rng(593)
    alids = [f"{spellings[int(c)]}:{int(p)}:{a}:{b}"
             for c, p, a, b in zip(rng.integers(0, len(spellings), 4_000),
                                   rng.integers(1, 250_000_000, 4_000),
                                   rng.choice(list("ACGT"), 4_000),
                                   rng.choice(["C", "G", "TA", "GAT"], 4_000), strict=True)]
    alids += alids[:50]  # repeats, which the sort makes unique
    expected = sorted(set(alids), key=axis.alid_sort_key)
    calls: list[str] = []
    real = axis.normalise_chromosome
    monkeypatch.setattr(axis, "normalise_chromosome",
                        lambda c: calls.append(c) or real(c))
    assert axis.sorted_alids(alids) == expected
    assert sorted(calls) == sorted(set(spellings)), "one normalisation a spelling"
    with pytest.raises(UnsupportedChromosome):
        axis.sorted_alids(["1:5:A:G", "99:5:A:G"])
    # Nor is a row's ALID split, or its key built, one row at a time in Python: the union
    # sorted OGS-00011's ~50M ALIDs in 318 s that way, most of its planning (#599 fix 2).

    class Unsplit(str):
        def split(self, *args: Any, **kwargs: Any) -> list[str]:
            raise AssertionError("an ALID split in Python")

    assert axis.sorted_alids([Unsplit(alid) for alid in alids]) == expected
    # In axis order, one spelling a chromosome, its rows are runs, each placed once and
    # each spelling still normalised once.
    calls.clear()
    one_each = ("1", "2", "10", "22", "GL000192.1")
    in_order = [alid for alid in expected if alid.split(":")[0] in one_each]
    in_order += [f"{alid}T" for alid in in_order]
    assert [in_order[i] for i in axis.alid_order(axis.alid_text(in_order))] == sorted(
        in_order, key=axis.alid_sort_key)
    assert sorted(calls) == sorted(one_each), "one normalisation a spelling"
    with pytest.raises(ValueError, match="1:5:A"):
        axis.sorted_alids(["1:5:A:G", "1:5:A"])



def test_placing_and_checking_crossovers_leaves_no_scratch_page_resident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Hybrid's decoded Overflow and placed crossovers are files in its staging (#593), and
    the Dense pass's fit starts with none of their pages resident (#593 review): placement
    and the checks of every cell read them a window at a time, and a band gathers its own
    crossovers' observations and releases them. Mapped once instead, every page placement
    touched stayed resident, file-backed memory the worker pool counts: 24 MiB for 1,048,576
    associations, a crossover every 400 variants faulting in every page of every column.
    The probe's instrument is checked first: one column mapped and read whole is resident,
    nearly every page, and released with its mapping. While a band gathers, a mapping holds
    at most a run of positions' pages at once, each run's released before the next: up to
    64 KiB a position, as a fault on a mapped file maps its cached neighbours too (Linux
    fault-around), against every page the band touched were none released."""
    import dataclasses
    import gc
    import mmap

    from opengwasdb.completion import crossover_cells
    from opengwasdb.completion.crossover_cells import FileColumn
    from opengwasdb.layouts.hybrid.complete import _ColumnFiles, _Crossovers, _SourceOverflow
    from opengwasdb.store_reader.encoding.plan import (
        EncodingMeasurements,
        NGridEncoding,
        StoreEncoding,
    )

    n_analyses, per, every = 64, 16_384, 400
    scratch = tmp_path / ".overflow-scratch"
    scratch.mkdir()
    files = _ColumnFiles(scratch / "overflow", carries_n=True, n_rows=n_analyses * per)
    for a in range(n_analyses):
        files.write(a * per, np.arange(per, dtype=np.int32), np.full(per, 2.0),
                    np.full(per, 0.1), np.full(per, 0.3), np.full(per, 1_000.0 + a))
    variant_index, z, se, eaf, n = files.columns()
    assert isinstance(z, FileColumn) and n is not None, "fixture: the columns are files"
    total = n_analyses * per
    assert total == 1_048_576 and len(variant_index) == len(n) == total
    on_disk = sum(f.stat().st_size for f in (scratch / "overflow").iterdir())
    assert on_disk == 24 * total, "fixture: 24 bytes an association"
    # The instrument: a column mapped and read whole is resident, then released with it.
    whole = np.memmap(scratch / "overflow" / "n.bin", dtype=np.float64, mode="r")
    assert float(whole.sum()) > 0
    assert _scratch_mappings(str(scratch))[1] >= 0.9 * 8 * total, "fixture: smaps sees it"
    del whole
    gc.collect()
    assert _scratch_mappings(str(scratch))[1] <= 64 * 1024, "fixture: released with it"
    # A file of other than its values' bytes is refused, and so is a view of a mapping
    # kept past it, which would read a closed one.
    with pytest.raises(crossover_cells.CrossoverError, match="holds 4,194,304 bytes"):
        FileColumn(scratch / "overflow" / "z.bin", np.float32, total + 1)
    with pytest.raises(BufferError):
        z.with_mapping(lambda values, release: values[:3])

    overflow = _SourceOverflow(
        offsets=np.arange(n_analyses + 1) * per, variant_index=variant_index, z=z, se=se,
        eaf=eaf, n_analyses=n_analyses, vi_to_key={v: f"1:{v + 1}:A:G" for v in range(per)},
        source_key_by_key={}, rsid_by_alid={}, n=n,
    )
    encoding = dataclasses.replace(
        StoreEncoding.decide(EncodingMeasurements(n_analyses=n_analyses)),
        n_grid=NGridEncoding(tuple(range(n_analyses))))
    crossing = range(0, per, every)
    cells = _Crossovers(overflow, encoding, scratch).place(
        {f"1:{v + 1}:A:G": 100_000 + v for v in crossing})
    assert len(cells) == n_analyses * len(crossing)
    # The Dense pass's checks of every cell before its fit (`_placed_crossovers`,
    # `_require_crossover_sizes`), then the fit's entry: nothing of the scratch resident.
    for part in cells.chunks():
        columns = cells.columns[part]
        assert (cells.rows[part] >= 100_000).all() and (columns < n_analyses).all()
        assert (cells.n_columns[part] == columns).all()
    assert _scratch_mappings(str(scratch))[1] <= 64 * 1024, _scratch_mappings(str(scratch))
    # A band gathers its own crossovers' observations a run at a time, each run's pages
    # released before the next, and holds none of the files after.
    run = 16
    monkeypatch.setattr(crossover_cells, "GATHER_POSITIONS", run)
    held: list[int] = []
    mapped_once = FileColumn.with_mapping

    def watched(column: FileColumn, read: Any) -> Any:
        def reading(values: np.ndarray, release: Any) -> Any:
            def releasing(start: int, stop: int) -> None:
                if column.path.name == "n.bin":  # the widest column, sampled alone
                    held.append(_scratch_mappings(str(column.path))[1])
                release(start, stop)

            return read(values, releasing)

        return mapped_once(column, reading)

    monkeypatch.setattr(FileColumn, "with_mapping", watched)
    band = cells.within(100_000, 100_000 + per // 2)
    assert len(band) == n_analyses * len(range(0, per // 2, every))
    observed = cells.observed(band)
    assert observed.n.tolist() == (1_000.0 + cells.columns[band]).tolist()
    assert observed.z.tolist() == [2.0] * len(band)
    assert len(band) > 64 * run and len(held) > 64, "fixture: the gathers run many runs"
    assert max(held) <= run * 64 * 1024 + 2 * mmap.PAGESIZE, max(held)
    assert _scratch_mappings(str(scratch))[1] <= 64 * 1024, _scratch_mappings(str(scratch))


@pytest.mark.parametrize("aborted", [False, True], ids=["completed", "aborted"])
def test_a_scratch_file_that_cannot_be_removed_is_never_published(
    tiny_world: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aborted: bool,
) -> None:
    """A Hybrid completion publishes only once its scratch -- the decoded Overflow and the
    placed crossovers -- is removed from its staging (#593 review): a file that cannot be
    removed fails the completion, and nothing is published, never a release carrying a
    decoded column. Work that failed already keeps its own error: the cleanup's is not
    raised over it."""
    import errno

    from benchmarks._hybrid_world import not_imputed
    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    unlink = os.unlink
    refused: list[str] = []

    def failing_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(os.fspath(path)).name == "z.bin":
            refused.append(os.fspath(path))
            raise OSError(errno.EIO, "injected", os.fspath(path))
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", failing_unlink)
    if aborted:
        def failed(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("the work failed")

        monkeypatch.setattr(hybrid_complete, "_write_shared_tables_and_overflow", failed)
    dst = tmp_path / "completed"
    with pytest.raises(RuntimeError if aborted else OSError) as raised:
        hybrid_complete.complete_hybrid_store(
            tiny_world.source, dst, PanelSource(tiny_world.panel), CompletionOptions(),
            byte_genome=tiny_world.genome, dbsnp=tiny_world.dbsnp,
            not_imputed=not_imputed(tiny_world.workload),
        )
    assert refused, "fixture: the scratch's z.bin was to be removed"
    assert ("the work failed" in str(raised.value)) is aborted
    assert not dst.exists()


@pytest.mark.parametrize("plan_kind", ["float16_exact", "residual"])
def test_the_overflow_rebuilt_from_files_by_regions_is_the_held_flush_s_bytes_or_exact(
    tmp_path: Path, plan_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Hybrid completion rebuilds its Overflow from files, never held (`_SpilledWriter`),
    a region of whole shards at a time across workers (`flush_regions`, #599). Every file
    it writes, chunks, tables and metadata, is byte for byte what the writer holding every
    Analysis in memory writes in one `flush` under a `float16` SE plan with an `n` plane
    and `se_exact`. Under a residual one, coded against a given model and baseline, it
    decodes every carried SE to its source value, which the held flush did not (#301).
    Shards of 500 cells, each its own region, so several regions span several Analyses."""
    from reader_constants import set_reader_constant

    from opengwasdb.encoding.sd_units import PhenotypeSd
    from opengwasdb.layouts.hybrid.complete import _SpilledWriter
    from opengwasdb.layouts.ragged import zarr_csr
    from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
    from opengwasdb.store_reader import layout as store_layout
    from opengwasdb.store_reader.encoding.plan import (
        EafEncoding,
        NEncoding,
        SeEncoding,
        StoreEncoding,
        ZEncoding,
    )

    rng = np.random.default_rng(599)
    n_variants, n_analyses = 5_000, 7
    residual = plan_kind == "residual"
    plan = StoreEncoding(
        z=ZEncoding("float16"),
        se=SeEncoding("int8_residual", 0.5) if residual else SeEncoding("float16"),
        eaf=EafEncoding("int8_residual", 0.5) if residual else EafEncoding("float32"),
        n=None if residual else NEncoding(),
    )
    analyses = []
    for ai in range(n_analyses):
        k = int(rng.integers(0, 1_500)) if ai != 3 else 0  # one Analysis holding nothing
        vi = np.sort(rng.choice(n_variants, k, replace=False))
        eaf = rng.uniform(0.01, 0.99, k)
        if not residual:  # a residual SE is coded against every cell's frequency
            eaf[rng.random(k) < 0.1] = np.nan
        n = np.where(rng.random(k) < 0.2, np.nan, rng.integers(1_000, 500_000, k).astype(float))
        analyses.append((vi, rng.normal(0, 3, k), rng.uniform(0.005, 0.2, k), eaf,
                         None if residual else n))
    assert sum(len(a[0]) for a in analyses) > 4_000, "fixture: regions span Analyses"
    set_reader_constant(monkeypatch, store_layout, "RAGGED_SEQUENCE_SHARD_ELEMENTS", 500)
    set_reader_constant(monkeypatch, store_layout, "ASSOCIATION_SEQUENCE_CHUNK", 100)
    monkeypatch.setattr(zarr_csr, "sequence_region_step", lambda _total, _cells: 500)
    kwargs: dict[str, Any] = {}
    if residual:
        kwargs |= {"eaf_baseline": rng.uniform(0.05, 0.95, n_variants).astype(np.float32),
                   "se_coefficients": np.column_stack(
                       [rng.normal(-3, 0.2, n_analyses), rng.normal(-0.5, 0.05, n_analyses)])}
    held, spilled = RaggedCSRWriter(n_variants, carried=True), _SpilledWriter(
        n_variants, tmp_path / "spill")
    for writer in (held, spilled):
        for ai, (vi, z, se, eaf, n) in enumerate(analyses):
            writer.add_analysis(vi, z, se, eaf=eaf, n=n, where=f"test {ai}",
                                phenotype_sd=PhenotypeSd.APPLIED)
    # As the completion's workers spill it (#599 review): a part of its own for each run of
    # Analyses, which the parent's writer adopts in order.
    adopted = _SpilledWriter(n_variants, tmp_path / "adopted")
    for part, run in enumerate(((0, 2), (2, 3), (3, 6), (6, n_analyses))):
        worker = _SpilledWriter(n_variants, tmp_path / f"part-{part}")
        for ai in range(*run):
            vi, z, se, eaf, n = analyses[ai]
            worker.add_analysis(vi, z, se, eaf=eaf, n=n, where=f"test {ai}",
                                phenotype_sd=PhenotypeSd.APPLIED)
        adopted.adopt(worker.part())
    held.flush(tmp_path / "held", plan, exact_se=not residual, **kwargs)
    for writer, name in ((spilled, "spilled"), (adopted, "adopted")):
        with writer.mapped():
            writer.flush_regions(tmp_path / name, plan, exact_se=not residual,
                                 n_workers=3, **kwargs)
    assert adopted.n_analyses == n_analyses and (
        adopted.se_out_of_range == spilled.se_out_of_range).all()

    def files(root: Path) -> dict[str, bytes]:
        return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
                if p.is_file()}

    want, got = files(tmp_path / "held"), files(tmp_path / "spilled")
    assert files(tmp_path / "adopted") == got, "the adopted parts flush as one spill"
    assert any("se_exact" in name for name in want) is not residual, "fixture: se_exact"
    assert any("se_exception" in name for name in want) is residual, "fixture: exceptions"
    assert sorted(got) == sorted(want)
    differ = [name for name in want if got[name] != want[name]]
    assert spilled._variant_indices == [], "nothing held mapped after the flush"
    if not residual:
        assert differ == []
        return
    # A correction, approved: a residual SE is coded against the frequency a reader decodes,
    # every carried cell to decode to exactly its source value (#301). The region write
    # decodes each to its source SE; the held `flush`, which read the frequencies back from
    # its own plane, left one a float32 step off it. Only the SE plane and its exceptions
    # differ.
    assert {name.split("/")[2] for name in differ} <= {"se", "se_exception_index",
                                                        "se_exception_value"}
    source = np.concatenate([se for _, _, se, _, _ in analyses]).astype(np.float32)
    assert (_decoded_se(tmp_path / "spilled", plan, len(source)) == source).all()
    off = _decoded_se(tmp_path / "held", plan, len(source)) != source
    assert int(off.sum()) == 1, "fixture: the old write left one carried SE off its source"


def _decoded_se(store: Path, plan: Any, total: int) -> np.ndarray:
    """A Ragged sequence's SEs as a reader decodes them, as `float32`."""
    import zarr
    from ogquery.encoding.planes import RaggedSePlane

    group = zarr.open_group(store / "data.zarr" / "ragged", mode="r")
    decoded: np.ndarray = RaggedSePlane.open(group, plan).slice(0, total).astype(np.float32)
    return decoded
