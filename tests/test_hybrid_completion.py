"""Hybrid Reference Completion (issue 058): impute only the Dense Component.

hg19 → hg38 anchors used (all A/G, ALT>REF → z negated on store):
  1:100000  → 1:100000     1:750000  → 1:814620
  1:1000000 → 1:1064620    1:1500000 → 1:1564620
  1:2000000 → 1:2068561    (OFF-PANEL → overflow)
"""

from __future__ import annotations

import json
import shutil as file_ops
import time
from pathlib import Path
from typing import Any

import numpy as np
import plane_edits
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

    # #591: the ledger charged each second once and saw the fold's writes.
    assert ledger["counters"]["crossovers_folded"] == 1
    charged = sum(phase["wall_s"] for phase in ledger["phases"].values())
    assert 0.9 * elapsed <= charged <= elapsed
    summary = bench.summarise(ledger["phases"])
    for category in ("dense_pass.ld_blocks", "dense_pass.index", "prior_reads", "plane_writes",
                     "indexing.dense_after_fold", "indexing.overflow", "overflow_rebuild"):
        assert summary[category]["wall_s"] > 0, category
    counters = ledger["counters"]
    assert (counters["calls.dense_index_build_first"],
            counters["calls.dense_index_build_after_fold"]) == (1, 1)
    # This Dense Component holds no EAF or r2_pred plane, so the fold writes neither
    # (`_write_crossover_cells` writes those only where they are).
    assert {"eaf", "r2_pred"}.isdisjoint(set(dense_arrays))
    fold = bench.shard_writes_by_category(ledger["shard_writes_by_path"])["plane_writes"]
    assert {array: (e["writes"], e["shards"]) for array, e in fold.items()} == {
        plane: (1, 1) for plane in ("imputed", "se", "z")}
    # One partition of the crossover's cells serves the three planes, each written once
    # per shard it touches (#592); this component keeps no `n` grid, so nothing else.
    assert {k: v for k, v in counters.items() if k.startswith("partitions[")} == {
        f"partitions[{bench.placement_key(_placement(dense_arrays['z']))}]": 1}
    assert {k: v for k, v in counters.items() if k.startswith("shard_groups[")} == {
        f"shard_groups[{plane}]": 1 for plane in ("imputed", "se", "z")}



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


@pytest.mark.parametrize(("se_exact_shard", "partitions"), [
    # se_exact shares the planes' placement, so their one partition.
    ((10, 4), {"partitions[25x6/10x4]": 1, "partitions[25x2/10x2]": 1}),
    # se_exact in other shards is partitioned on its own, never handed the planes'.
    ((5, 4), {"partitions[25x6/10x4]": 1, "partitions[25x6/5x4]": 1,
              "partitions[25x2/10x2]": 1}),
])
def test_the_fold_writes_each_touched_shard_once_per_plane_from_one_partition_a_placement(
    tmp_path: Path, se_exact_shard: tuple[int, int], partitions: dict[str, int],
) -> None:
    """Five crossovers over three of six shards, two of them clipped at the edge: each
    plane, `se_exact` and the narrow `n` grid included, rewrites each shard it touches
    once and whole, from one partition per placement (#592). Each cell gets its own
    observation (z, an exception's exact z, SE, a missing EAF, its exact SE, its N through
    the grid's column map, no score in place of the stale one); every other cell and
    shard keeps what it held."""
    import dataclasses

    from benchmarks import benchmark_hybrid_finalisation as bench
    from opengwasdb.layouts.hybrid.complete import _fold_panel_crossovers
    from opengwasdb.store.arrays import require_whole_shard_writes
    from opengwasdb.store_reader.encoding.plan import (
        N_MISSING,
        EafEncoding,
        EncodingMeasurements,
        NGridEncoding,
        StoreEncoding,
    )
    from opengwasdb.store_reader.encoding.planes import DenseZPlane

    encoding = dataclasses.replace(
        StoreEncoding.decide(EncodingMeasurements(n_analyses=_FOLD_SHAPE[1])),
        eaf=EafEncoding("float32"), n_grid=NGridEncoding(_FOLD_N_COLUMNS))
    dense_dir = tmp_path / "dense"
    _sharded_fold_component(dense_dir, se_exact_shard)
    rows, cols, z, se, eaf, n = (np.array(column) for column in zip(*_FOLDED, strict=True))
    # One Overflow row of Analysis 2 stays off the Dense axis: not a crossover.
    alids = np.array([f"1:{r}:A:G" for r in rows[:2]] + ["1:999:A:G"]
                     + [f"1:{r}:A:G" for r in rows[2:]], dtype=object)
    crossover = alids != "1:999:A:G"
    offsets = np.array([0, 1, 2, 3, 3, 5, 6])
    flat = [np.insert(values.astype(np.float32), 2, np.float32(1.0)) for values in (z, se, eaf)]
    with require_whole_shard_writes():
        _, ledger = bench.measure(lambda: _fold_panel_crossovers(
            dense_dir, {f"1:{r}:A:G": int(r) for r in rows}, offsets, *flat, alids, crossover,
            dense_encoding=encoding, src_n=np.insert(n, 2, np.nan)))

    written = bench.shard_writes_by_category(ledger["shard_writes_by_path"])
    # se_exact touches 3 shards in either placement: (0, 0), (2, 1), (1, 1) of 10 x 4, and
    # (0, 0), (4, 1), (2, 1) of 5 x 4.
    assert {array: (e["writes"], e["shards"]) for array, e in written["plane_writes"].items()
            if not array.startswith(("z_overflow",))} == {
        "z": (3, 3), "se": (3, 3), "eaf": (3, 3), "r2_pred": (3, 3),
        "se_exact": (3, 3)}
    assert {array: (e["writes"], e["shards"]) for array, e in written["n_grid"].items()} == {
        "n": (2, 2)}
    assert {k: v for k, v in ledger["counters"].items() if k.startswith("partitions[")} == (
        partitions)

    root = zarr.open_group(str(dense_dir / "data.zarr"), mode="r")
    decoded = DenseZPlane.open(root, encoding).points(rows, cols)
    assert np.allclose(decoded[:4], [-4.0, 2.5, -1.0, 1.5], atol=1 / 2048)
    assert decoded[4] == pytest.approx(150.0, rel=1e-6)
    expected = {name: np.full(_FOLD_SHAPE, value, dtype=root[name].dtype)
                for name, value in _PRIOR.items() if name != "z"}
    for name, values in (("se", [0.3, 0.2, 0.1, 0.12, 0.05]),
                         ("eaf", [0.42, 0.1, 0.6, 0.33, np.nan]),
                         ("r2_pred", [255] * 5), ("se_exact", [0.3, 0.2, 0.1, 0.12, 0.05])):
        expected[name][rows, cols] = values
        assert np.array_equal(root[name][...], expected[name], equal_nan=True), name
    z_codes = np.asarray(root["z"][...])
    untouched = np.ones(_FOLD_SHAPE, dtype=bool)
    untouched[rows, cols] = False
    assert (z_codes[untouched] == 100).all()
    grid = np.full((_FOLD_SHAPE[0], 2), N_MISSING, dtype=np.uint32)
    grid[3, 0], grid[21, 1] = 18000, 15000
    assert np.array_equal(root["n"][...], grid)


def _fold_without_grid(tmp_path: Path, n: np.ndarray, *, grid: bool) -> tuple[Any, Any]:
    """The `_FOLDED` crossovers folded into a component with or without its narrow `n`
    grid, each crossover's N ``n``: the fold's shard writes and the component."""
    import dataclasses

    from benchmarks import benchmark_hybrid_finalisation as bench
    from opengwasdb.layouts.hybrid.complete import _fold_panel_crossovers
    from opengwasdb.store.arrays import open_group_for_write
    from opengwasdb.store_reader.encoding.plan import (
        N_GRID_ARRAY,
        EafEncoding,
        EncodingMeasurements,
        NGridEncoding,
        StoreEncoding,
    )

    encoding = dataclasses.replace(
        StoreEncoding.decide(EncodingMeasurements(n_analyses=_FOLD_SHAPE[1])),
        eaf=EafEncoding("float32"), n_grid=NGridEncoding(_FOLD_N_COLUMNS) if grid else None)
    dense_dir = tmp_path / "dense"
    root = _sharded_fold_component(dense_dir, _FOLD_SHARD)
    if not grid:
        del root[N_GRID_ARRAY]
    root = open_group_for_write(dense_dir / "data.zarr", "a")
    assert (N_GRID_ARRAY in root) == grid, "fixture: the grid is there or not"
    rows, cols, z, se, eaf, _ = (np.array(column) for column in zip(*_FOLDED, strict=True))
    alids = np.array([f"1:{r}:A:G" for r in rows], dtype=object)
    offsets = np.array([0, 1, 2, 2, 2, 4, 5])
    flat = [values.astype(np.float32) for values in (z, se, eaf)]
    _, ledger = bench.measure(lambda: _fold_panel_crossovers(
        dense_dir, {f"1:{r}:A:G": int(r) for r in rows}, offsets, *flat, alids,
        np.ones(len(rows), dtype=bool), dense_encoding=encoding, src_n=n))
    return bench.shard_writes_by_category(ledger["shard_writes_by_path"]), root


def test_a_fold_without_an_n_grid_and_no_crossover_n_writes_none(tmp_path: Path) -> None:
    """A Dense Component with no `n` grid and crossovers holding no N: the fold writes its
    planes and nothing for N, and is no error (#592 review: an IndexError on base)."""
    written, root = _fold_without_grid(tmp_path, np.full(len(_FOLDED), np.nan), grid=False)
    assert set(written["plane_writes"]) >= {"z", "se", "eaf", "r2_pred"}
    assert written.get("n_grid", {}) == {}
    assert "n" not in root


@pytest.mark.parametrize(("grid", "n_at", "analysis"), [
    # No grid at all, and the first crossover (Analysis 0) holds an N.
    (False, 0, 0),
    # A grid of Analyses 1 and 4; Analysis 5's crossover holds an N it has no column for.
    (True, 4, 5),
])
def test_a_crossover_n_with_no_grid_column_is_refused_by_name_before_any_write(
    tmp_path: Path, grid: bool, n_at: int, analysis: int,
) -> None:
    """A crossover holding an N where the Dense Component keeps no column for its Analysis
    would lose it: a HybridCompletionError naming the Analysis, raised before any plane or
    grid shard is written (#592 review: the planes were written first, and without a grid
    an IndexError came instead)."""
    from opengwasdb.layouts.hybrid.complete import HybridCompletionError
    from opengwasdb.store_reader.encoding.plan import N_MISSING

    n = np.full(len(_FOLDED), np.nan)
    n[n_at] = 12_000.0
    with pytest.raises(HybridCompletionError, match=f"analysis_index {analysis} holds an N"):
        _fold_without_grid(tmp_path, n, grid=grid)
    root = zarr.open_group(str(tmp_path / "dense" / "data.zarr"), mode="r")
    for name, value in _PRIOR.items():
        assert (np.asarray(root[name][...]) == np.asarray(value, root[name].dtype)).all(), name
    if grid:
        assert (np.asarray(root["n"][...]) == N_MISSING).all()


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
