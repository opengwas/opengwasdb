"""End-to-end tests for the Hybrid build + unified query (issues 055/056).

Reuses the dense VCF fixture coordinates. The reference panel deliberately holds
only two of the three variants so the third routes to the Ragged Overflow.

Panel (on-panel → Dense Component):
  1:100000:A:G     (HG38_ALID_1)
  1:1564620:A:G    (HG38_ALID_3)
Off-panel (→ Ragged Overflow):
  1:1064620:C:T    (HG38_ALID_2)
"""

from __future__ import annotations

import gzip
import json
import shutil
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import zarr
from admission_helpers import logged, record_analyses
from cli_output import normalize_cli_output
from extraction_fixtures import write_hg38_artifact
from liftover_fixtures import (
    STRAND_ROWS,
    assert_strand_statistics,
    strand_vcf_rows,
    write_two_strand_chain,
)
from store_assertions import (
    assert_hybrid_stores_match,
    assert_same_band_arrays,
    assert_same_top_hits,
)
from unknown_key_oracle import encode_keys

from opengwasdb.admission import admission_record_for
from opengwasdb.ancestry.reference import AncestryReference
from opengwasdb.build.resolve import AnalysisRequest, resolve_analysis
from opengwasdb.build.resolve_manifest import load_variant_reference
from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.hybrid.key_runs import HG38, KeyRun, column_run, read_run
from opengwasdb.layouts.hybrid.unknown_keys import (
    UnknownKeyEncodingError,
    check_hash,
    encode_key,
)
from opengwasdb.model.enums import OriginalSdMethod, StoredEffectScale
from opengwasdb.model.p_value_test import PValueTest
from opengwasdb.query import query_store
from opengwasdb.readers import GWAS_SSF_CAPABILITY
from opengwasdb.readers.gwas_ssf import GwasSsfReader
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import UnknownAnalysisError, read_analyses
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.top_hits import threshold_key
from opengwasdb.validation import validate_store
from opengwasdb.variants.reference import read_variant_reference

HG19_POS_1 = 100_000
HG19_POS_2 = 1_000_000
HG19_POS_3 = 1_500_000

HG38_ALID_1 = "1:100000:A:G"
HG38_ALID_2 = "1:1064620:C:T"
HG38_ALID_3 = "1:1564620:A:G"


def _vcf_header(study_type: str = "Continuous") -> str:
    return (
        "##fileformat=VCFv4.2\n"
        "##FORMAT=<ID=ES,Number=A,Type=Float,Description=\"Effect size\">\n"
        "##FORMAT=<ID=SE,Number=A,Type=Float,Description=\"Standard error\">\n"
        "##FORMAT=<ID=EZ,Number=A,Type=Float,Description=\"Z-score\">\n"
        "##FORMAT=<ID=AF,Number=A,Type=Float,Description=\"Alternate allele frequency\">\n"
        f"##SAMPLE=<ID=STUDY1,StudyType={study_type}>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1\n"
    )


def make_vcf(tmp_path: Path, name: str, rows: list[str], study_type: str = "Continuous") -> Path:
    path = tmp_path / f"{name}.vcf"
    path.write_text(_vcf_header(study_type) + "".join(rows), encoding="utf-8")
    return path


def make_manifest(
    tmp_path: Path,
    entries: list[tuple[str, Path, str]],
    scales: dict[str, str] | None = None,
    sd_methods: dict[str, str] | None = None,
    sds: dict[str, str] | None = None,
) -> Path:
    """Write the build manifest; see the identical helper in
    test_dense_vcf_build.py for the full rationale -- this builder shares
    its manifest reader with the dense one."""
    scales = scales or {}
    sd_methods = sd_methods or {}
    sds = sds or {}
    manifest = tmp_path / "manifest.tsv"
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd"
    ]
    for trait_id, file_path, trait_name in entries:
        scale = scales.get(trait_id, "sd")
        sd_method = sd_methods.get(trait_id, "declared_standardised")
        sd = sds.get(trait_id, "")
        lines.append(
            f"{trait_id}\t{file_path}\t{trait_name}\t1000\t{scale}\t{sd_method}\t{sd}"
        )
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _panel(tmp_path: Path) -> Path:
    panel = tmp_path / "panel.txt"
    panel.write_text(f"{HG38_ALID_1}\n{HG38_ALID_3}\n", encoding="utf-8")
    return panel


@pytest.fixture(scope="module", params=[1, 2], ids=["serial", "parallel"])
def _hybrid_store_seed(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Path:
    seed_path = tmp_path_factory.mktemp(f"hybrid-store-{request.param}")
    vcf1 = make_vcf(
        seed_path,
        "trait_a",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n",  # z -4.0 dense
            f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE:AF\t1.5:0.3:0.3\n",  # z -5.0 OVERFLOW
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t0.6:0.2:0.4\n",  # z  3.0 dense
        ],
    )
    vcf2 = make_vcf(
        seed_path,
        "trait_b",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t6.0:0.5:0.25\n",  # z -12.0 dense
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t1.2:0.3:0.45\n",  # z   4.0 dense
        ],
    )
    manifest = make_manifest(
        seed_path, [("trait_a", vcf1, "Trait A"), ("trait_b", vcf2, "Trait B")]
    )
    store_path = seed_path / f"store_{request.param}.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest,
        store_path,
        reference_panel=_panel(seed_path),
        store_id="hybrid-test",
        release_id="v1",
        n_workers=request.param,
    )
    return store_path


@pytest.fixture
def hybrid_store(tmp_path: Path, _hybrid_store_seed: Path) -> Path:
    """Give each test an isolated copy of an expensive, immutable seed store."""
    store_path = tmp_path / _hybrid_store_seed.name
    shutil.copytree(_hybrid_store_seed, store_path)
    return store_path


def test_manifest_is_hybrid(hybrid_store):
    manifest = StoreManifest.load(hybrid_store)
    assert manifest.primary_layout.value == "hybrid"
    # `gwas` is the only coverage a Hybrid release can carry (issue #298): its
    # missing cells already mean "not observed", which completion imputes.
    assert manifest.association_coverage.value == "gwas"
    assert StoreManifest.load(hybrid_store / "dense").association_coverage.value == "gwas"


def test_hybrid_build_refuses_a_coverage_it_cannot_hold(hybrid_store, tmp_path):
    """Issue #298: a Hybrid release states `gwas` or refuses, it does not
    write a manifest that claims a narrower coverage than it can mean."""
    import pytest

    from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest

    vcf = make_vcf(
        tmp_path, "trait_a", [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n"]
    )
    manifest = make_manifest(tmp_path, [("trait_a", vcf, "Trait A")])
    out = tmp_path / "refused.opengwasdb"

    with pytest.raises(ValueError, match="cannot carry association_coverage=signals_only"):
        build_hybrid_from_vcf_manifest(
            manifest,
            out,
            reference_panel=_panel(tmp_path),
            store_id="hybrid-test",
            release_id="v1",
            association_coverage="signals_only",
        )

    assert not out.exists()


def test_analyses_tsv_has_no_phenotype_columns_and_carries_analysis_label(hybrid_store):
    """ADR 0034/issue #68: the Hybrid builder writes the unified schema in its one
    analyses.tsv, the shared one: from 0.3.0 its Dense Component carries none (#472)."""
    assert not (hybrid_store / "dense" / "analyses.tsv").exists()
    for path in (hybrid_store / "analyses.tsv",):
        table = read_analyses(path)
        assert "phenotype_id" not in table.fieldnames
        assert "phenotype_label" not in table.fieldnames
        rows = {r["analysis_id"]: r for r in table.rows}
        assert rows["trait_a"]["analysis_label"] == "Trait A"
        assert rows["trait_b"]["analysis_label"] == "Trait B"


def test_stored_effect_scale_comes_from_manifest_not_header(tmp_path):
    """The ieu-a-7 fix (issue #17), hybrid path: a VCF header says
    ``StudyType=Continuous`` but the manifest declares ``log_or`` -- the
    built store must record the manifest's value."""
    vcf = make_vcf(
        tmp_path,
        "trait_a",
        [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"],
        study_type="Continuous",
    )
    manifest = make_manifest(
        tmp_path, [("trait_a", vcf, "Trait A")], scales={"trait_a": "log_or"}
    )
    store_path = tmp_path / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=_panel(tmp_path),
        store_id="s", release_id="r",
    )

    q = query_store(store_path)
    analyses = q.analyses_table()
    assert analyses[0]["stored_effect_scale"] == "log_or"


def test_missing_required_manifest_field_fails_the_build_loudly(tmp_path):
    """A manifest missing stored_effect_scale must fail the build with a
    clear error before any I/O, not fall back to VCF-header inference or a
    silent default (issue #17)."""
    rows = [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"]
    vcf = make_vcf(tmp_path, "trait_a", rows)
    manifest_path = tmp_path / "manifest.tsv"
    manifest_path.write_text(
        "trait_id\tfile_path\ttrait_name\tn\n"
        f"trait_a\t{vcf}\tTrait A\t1000\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="stored_effect_scale"):
        build_hybrid_from_vcf_manifest(
            manifest_path, tmp_path / "store.opengwasdb",
            reference_panel=_panel(tmp_path), store_id="s", release_id="r",
        )


def test_continuous_trait_rescaled_by_manifest_original_sd(tmp_path):
    """issue #18 AC1, hybrid path: a continuous-trait Analysis with a
    manifest-supplied original_sd != 1 has its se divided by that SD, for
    both the on-panel (Dense Component) and off-panel (overflow) associations
    of the same study."""
    vcf = make_vcf(
        tmp_path,
        "trait_a",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",  # on-panel, se=0.5
            f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.4\n",  # off-panel, se=0.4
        ],
    )
    manifest = make_manifest(
        tmp_path,
        [("trait_a", vcf, "Trait A")],
        sd_methods={"trait_a": "source_provided"},
        sds={"trait_a": "2.0"},
    )
    store_path = tmp_path / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=_panel(tmp_path), store_id="s", release_id="r",
    )

    q = query_store(store_path)
    on_panel = q.lookup([HG38_ALID_1], ["trait_a"])
    off_panel = q.lookup([HG38_ALID_2], ["trait_a"])
    assert on_panel["se"][0] == pytest.approx(0.25, rel=5e-3)  # 0.5 / 2.0
    assert off_panel["se"][0] == pytest.approx(0.2, rel=5e-3)  # 0.4 / 2.0


def test_binary_trait_never_rescaled(tmp_path):
    """issue #18 AC2, hybrid path: original_sd_method=binary_trait is never
    rescaled, for either the on-panel or off-panel associations of the study."""
    vcf = make_vcf(
        tmp_path,
        "trait_b",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",  # on-panel, se=0.5
            f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.4\n",  # off-panel, se=0.4
        ],
    )
    manifest = make_manifest(
        tmp_path,
        [("trait_b", vcf, "Trait B")],
        scales={"trait_b": "log_or"},
        sd_methods={"trait_b": "binary_trait"},
    )
    store_path = tmp_path / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=_panel(tmp_path), store_id="s", release_id="r",
    )

    q = query_store(store_path)
    on_panel = q.lookup([HG38_ALID_1], ["trait_b"])
    off_panel = q.lookup([HG38_ALID_2], ["trait_b"])
    assert on_panel["se"][0] == pytest.approx(0.5, rel=5e-3)
    assert off_panel["se"][0] == pytest.approx(0.4, rel=5e-3)


def test_original_sd_method_unavailable_fails_the_build_loudly(tmp_path):
    """issue #18 AC3, hybrid path: original_sd_method=unavailable fails the
    build rather than assuming sd=1."""
    rows = [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"]
    vcf = make_vcf(tmp_path, "trait_a", rows)
    manifest = make_manifest(
        tmp_path, [("trait_a", vcf, "Trait A")], sd_methods={"trait_a": "unavailable"}
    )

    with pytest.raises(ValueError, match="unavailable"):
        build_hybrid_from_vcf_manifest(
            manifest, tmp_path / "store.opengwasdb",
            reference_panel=_panel(tmp_path), store_id="s", release_id="r",
        )


def test_store_envelope(hybrid_store):
    assert (hybrid_store / "manifest.json").exists()
    assert (hybrid_store / "variants.tsv.gz").exists()
    assert (hybrid_store / "dense" / "data.zarr").exists()
    assert (hybrid_store / "data.zarr" / "ragged").exists()
    assert (hybrid_store / "dense" / "dense_to_shared.npy").exists()


def test_dense_matrix_is_panel_sized(hybrid_store):
    root = open_store(hybrid_store).dense_component().arrays(mode="r")
    # 2 panel variants × 2 analyses (off-panel variant is NOT a dense row).
    assert root["z"].shape == (2, 2)


def test_shared_table_is_union(hybrid_store):
    manifest = StoreManifest.load(hybrid_store)
    assert manifest.provenance["hybrid"]["n_panel"] == 2
    assert manifest.provenance["hybrid"]["n_off_panel"] == 1
    assert manifest.provenance["n_variants"] == 3


def test_lookup_on_panel_hits_dense(hybrid_store):
    q = query_store(hybrid_store)
    r = q.lookup([HG38_ALID_1], ["trait_a"])
    assert len(r["z"]) == 1
    assert r["z"][0] == pytest.approx(-4.0, rel=5e-3)
    assert r["association_status"][0] == "observed"


def test_lookup_off_panel_hits_overflow(hybrid_store):
    q = query_store(hybrid_store)
    r = q.lookup([HG38_ALID_2], ["trait_a"])
    assert len(r["z"]) == 1
    assert r["z"][0] == pytest.approx(-5.0, rel=5e-3)


def test_off_panel_variant_absent_from_dense_matrix(hybrid_store):
    """The overflow variant must NOT occupy a dense row (disjoint partition)."""
    q = query_store(hybrid_store)
    variants = q.variants_table()
    off_shared = next(
        k for k, v in variants.items() if v["alid"] == HG38_ALID_2
    )
    dense_to_shared = np.load(hybrid_store / "dense" / "dense_to_shared.npy")
    assert off_shared not in dense_to_shared.tolist()


def test_phewas_off_panel(hybrid_store):
    q = query_store(hybrid_store)
    r = q.phewas(HG38_ALID_2)
    # Only trait_a observed the off-panel variant.
    assert len(r["z"]) == 1
    assert r["z"][0] == pytest.approx(-5.0, rel=5e-3)


def test_analysis_unions_both_components(hybrid_store):
    q = query_store(hybrid_store)
    r = q.analysis("trait_a")
    # trait_a: 2 dense (ALID_1, ALID_3) + 1 overflow (ALID_2) = 3
    assert len(r["z"]) == 3
    assert set(np.round(r["z"], 1).tolist()) == {-4.0, -5.0, 3.0}


def test_range_phewas_unions_components(hybrid_store):
    q = query_store(hybrid_store)
    # Range covering all three variants (1:100000 .. 1:1564620).
    r = q.range_phewas("1", 1, 2_000_000)
    variants = q.variants_table()
    alids = {variants[int(vi)]["alid"] for vi in r["variant_index"]}
    assert {HG38_ALID_1, HG38_ALID_2, HG38_ALID_3} <= alids


def test_top_hits_merges_components(hybrid_store):
    q = query_store(hybrid_store)
    r = q.top_hits(threshold=5e-4)
    variants = q.variants_table()
    alids = {variants[int(vi)]["alid"] for vi in r["variant_index"]}
    # The off-panel overflow hit (z=-5.0) must appear alongside dense hits.
    assert HG38_ALID_2 in alids
    assert list(zip(r["analysis_index"], r["variant_index"], strict=True)) == sorted(
        zip(r["analysis_index"], r["variant_index"], strict=True)
    )


def test_top_hits_reads_both_component_frequencies_from_indexes(hybrid_store):
    q = query_store(hybrid_store)
    expected = q.top_hits(threshold=5e-4)["eaf"]

    def fail_dense(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Dense top hits should use indexed frequencies")

    def fail_overflow(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Overflow top hits should use indexed frequencies")

    q._dense._grid.inspect = fail_dense
    q._csr.eaf_pairs = fail_overflow
    result = q.top_hits(threshold=5e-4)
    np.testing.assert_array_equal(result["eaf"], expected)
    q.close()


@pytest.mark.parametrize(
    ("drop_dense", "drop_overflow"),
    [(True, False), (False, True), (True, True)],
    ids=["dense-legacy", "overflow-legacy", "both-legacy"],
)
def test_top_hits_match_with_legacy_component_indexes(hybrid_store, drop_dense, drop_overflow):
    """One consistent result whether either, both or neither index carries eaf.

    All three combinations that need a fallback, including the two where the
    components disagree about where their frequencies come from.
    """
    q = query_store(hybrid_store)
    expected = q.top_hits(threshold=5e-4)["eaf"]
    q.close()
    assert len(expected) > 0, "fixture produced no top hits; the comparison would be vacuous"
    assert np.isfinite(expected).all(), "fixture carries no frequencies to compare"

    key = threshold_key(5e-4)
    if drop_dense:
        root = zarr.open_group(str(hybrid_store / "dense" / "data.zarr"), mode="a", zarr_format=3)
        del root[f"top_hits/{key}"]["eaf"]
    if drop_overflow:
        root = zarr.open_group(str(hybrid_store / "data.zarr"), mode="a", zarr_format=3)
        del root[f"top_hits/{key}"]["eaf"]

    q = query_store(hybrid_store)
    actual = q.top_hits(threshold=5e-4)["eaf"]
    q.close()
    np.testing.assert_array_equal(actual, expected)


def test_top_hits_selects_and_merges_one_analysis(hybrid_store):
    q = query_store(hybrid_store)
    global_result = q.top_hits(threshold=5e-4)
    selected = q.top_hits(analysis_id="trait_a", threshold=5e-4)
    expected = global_result["analysis_index"] == 0

    for name in ("variant_index", "analysis_index", "z", "se", "association_status"):
        np.testing.assert_array_equal(selected[name], global_result[name][expected])
    assert len(selected["z"]) == 2  # one Dense hit and one overflow hit
    # an Analysis the release does not hold is refused, not answered with nothing (#483)
    with pytest.raises(UnknownAnalysisError, match="GCST-no-such"):
        q.top_hits(analysis_id="GCST-no-such", threshold=5e-4)


def test_top_hit_counts_sum_dense_and_overflow_components(hybrid_store):
    # trait_a: z=-4.0 (dense), z=-5.0 (overflow), z=3.0 (dense).
    #   5e-8: none pass (z_critical=5.45)          -> 0
    #   5e-6: only |5.0| passes (z_critical=4.56)  -> 1
    #   5e-4: |4.0| and |5.0| pass (z_critical=3.48) -> 2
    # trait_b: z=-12.0 (dense), z=4.0 (dense).
    #   5e-8/5e-6: only |12.0| passes -> 1
    #   5e-4: both pass -> 2
    rows = {r["analysis_id"]: r for r in read_analyses(hybrid_store / "analyses.tsv").rows}
    assert rows["trait_a"]["n_hits_5e8"] == "0"
    assert rows["trait_a"]["n_hits_5e6"] == "1"
    assert rows["trait_a"]["n_hits_5e4"] == "2"
    assert rows["trait_b"]["n_hits_5e8"] == "1"
    assert rows["trait_b"]["n_hits_5e6"] == "1"
    assert rows["trait_b"]["n_hits_5e4"] == "2"


# ── Validation (issue 059) ───────────────────────────────────────────────────


def test_validate_passes(hybrid_store):
    result = validate_store(hybrid_store)
    assert result.ok, result.errors


def test_validate_catches_imputed_overflow(hybrid_store):
    """An imputed array on the overflow must fail — the overflow is never imputed."""
    root = open_store(hybrid_store).arrays(mode="a")["ragged"]
    n = int(root["offsets"][:][-1])
    create_array(
        root,
        "imputed",
        ArrayRole.ASSOCIATION_SEQUENCE,
        data=np.zeros(max(n, 1), dtype="uint8"),
        compressor=compressor(),
    )
    result = validate_store(hybrid_store)
    assert not result.ok
    assert any("overflow" in e.lower() and "imputed" in e.lower() for e in result.errors)


def test_validate_catches_disjoint_violation(hybrid_store):
    """Point an overflow entry at an on-panel variant → disjoint partition fails."""
    dense_to_shared = np.load(hybrid_store / "dense" / "dense_to_shared.npy")
    on_panel_shared = int(dense_to_shared[0])
    root = open_store(hybrid_store).arrays(mode="a")["ragged"]
    vi = root["variant_index"][:]
    if len(vi) == 0:
        pytest.skip("no overflow associations to corrupt")
    vi[0] = on_panel_shared
    root["variant_index"][:] = vi
    result = validate_store(hybrid_store)
    assert not result.ok
    assert any("disjoint" in e.lower() for e in result.errors)


def test_validate_catches_overflow_top_hit_offsets(hybrid_store):
    root = open_store(hybrid_store).arrays(mode="r+")
    offsets = root["top_hits/p_5e_04/analysis_offsets"][:]
    offsets[-1] -= 1
    root["top_hits/p_5e_04/analysis_offsets"][:] = offsets

    result = validate_store(hybrid_store)
    assert not result.ok
    assert any("invalid analysis offsets" in error for error in result.errors)


# --- GWAS-SSF source_reader_capability (issue #84) ---

_SSF_HEADER = [
    "chromosome",
    "base_pair_location",
    "effect_allele",
    "other_allele",
    "beta",
    "standard_error",
]


def _write_ssf(path: Path, rows: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\t".join(_SSF_HEADER) + "\n")
        for row in rows:
            fh.write("\t".join(str(row.get(col, "")) for col in _SSF_HEADER) + "\n")


def test_gwas_ssf_capability_builds_a_hybrid_store_alongside_gwas_vcf(tmp_path):
    """issue #84: a manifest row whose source_reader_capability names the new
    GWAS-SSF reader builds through the same Hybrid pipeline as a GWAS-VCF row,
    with no source-format branching in build_hybrid_from_vcf_manifest itself
    -- trait_ssf (GWAS-SSF) and trait_b (GWAS-VCF, default capability) are
    built from the same manifest. Same dense/overflow/dense z pattern as
    `hybrid_store`'s trait_a, sourced from a filtered/harmonised GWAS-SSF
    file instead of a VCF.
    """
    ssf_path = tmp_path / "trait_ssf.tsv.gz"
    _write_ssf(
        ssf_path,
        [
            # effect_allele=G, other_allele=A -> A1=A, effect != A1 -> flip -> z=-4.0, dense
            {
                "chromosome": "1", "base_pair_location": HG19_POS_1,
                "effect_allele": "G", "other_allele": "A",
                "beta": 2.0, "standard_error": 0.5,
            },
            # effect_allele=T, other_allele=C -> A1=C, effect != A1 -> flip -> z=-5.0, overflow
            {
                "chromosome": "1", "base_pair_location": HG19_POS_2,
                "effect_allele": "T", "other_allele": "C",
                "beta": 1.5, "standard_error": 0.3,
            },
            # effect_allele=A, other_allele=G -> A1=A, effect == A1 -> no flip -> z=3.0, dense
            {
                "chromosome": "1", "base_pair_location": HG19_POS_3,
                "effect_allele": "A", "other_allele": "G",
                "beta": 0.6, "standard_error": 0.2,
            },
        ],
    )
    vcf_b = make_vcf(
        tmp_path,
        "trait_b",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t6.0:0.5\n",
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE\t1.2:0.3\n",
        ],
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\tsource_reader_capability\n"
        f"trait_ssf\t{ssf_path}\tTrait SSF\t1000\tsd\tdeclared_standardised"
        f"\t\t{GWAS_SSF_CAPABILITY}\n"
        f"trait_b\t{vcf_b}\tTrait B\t1000\tsd\tdeclared_standardised\t\t\n",
        encoding="utf-8",
    )
    store_path = tmp_path / "store_ssf.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=_panel(tmp_path),
        store_id="hybrid-ssf-test", release_id="v1",
    )

    result = validate_store(store_path)
    assert result.ok, result.errors

    q = query_store(store_path)
    on_panel = q.lookup([HG38_ALID_1], ["trait_ssf"])
    off_panel = q.lookup([HG38_ALID_2], ["trait_ssf"])
    analysis = q.analysis("trait_ssf")
    q.close()

    assert on_panel["z"][0] == pytest.approx(-4.0, rel=5e-3)
    assert off_panel["z"][0] == pytest.approx(-5.0, rel=5e-3)
    assert set(np.round(analysis["z"], 1).tolist()) == {-4.0, -5.0, 3.0}


#: The MAF fixture's rows: `(position, effect, other, beta, se, frequency cell)`,
#: all hg38. The rejected rows carry a distinctive |z| of 10, so a row that
#: slipped through admission is visible in the stored statistics, not merely in
#: a count.
_MAF_FIXTURE_ROWS: tuple[tuple[int, str, str, str, str, str], ...] = (
    (100_000, "A", "G", "2.0", "0.5", "0.3"),  # kept: MAF 0.3, on the panel
    (1_064_620, "C", "T", "10.0", "1.0", "0.0"),  # rejected: monomorphic
    (1_564_620, "A", "G", "10.0", "1.0", "0.001"),  # rejected: MAF 0.001
    (2_000_000, "C", "T", "10.0", "1.0", "1.0"),  # rejected: monomorphic
    (4_000_000, "C", "G", "10.0", "1.0", ""),  # rejected: blank cell
    (3_000_000, "G", "A", "1.5", "0.3", "0.4"),  # kept: MAF 0.4, off panel
)

#: The off-panel variants whose only row the filter must reject.
_MAF_REJECTED_OFF_PANEL_ALIDS = (HG38_ALID_2, "1:2000000:C:T", "1:4000000:C:G")
#: The off-panel variant whose row it keeps -- the axis/query positive control.
_MAF_KEPT_OFF_PANEL_ALID = "1:3000000:A:G"


def _maf_filtered_manifest(tmp_path: Path) -> tuple[Path, Path]:
    """A GWAS-SSF source declaring `maf_threshold: 0.005`, and its 2-ALID panel.

    Two of the six rows are common enough to keep (MAF 0.3 on the panel, 0.4 off
    it); four are not (`0.0`, `1.0`, a blank cell and MAF 0.001).
    """
    header = [
        "chromosome", "base_pair_location", "effect_allele", "other_allele",
        "beta", "standard_error", "effect_allele_frequency",
    ]
    ssf_path = tmp_path / "monomorphic.tsv.gz"
    with gzip.open(ssf_path, "wt", encoding="utf-8") as handle:
        handle.write("\t".join(header) + "\n")
        for position, effect, other, beta, se, af in _MAF_FIXTURE_ROWS:
            handle.write(
                "\t".join(["1", str(position), effect, other, beta, se, af]) + "\n"
            )

    panel = tmp_path / "panel.txt"
    panel.write_text(f"{HG38_ALID_1}\n{HG38_ALID_3}\n", encoding="utf-8")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\tsource_reader_capability"
        "\tsource_assembly\tmaf_threshold\n"
        f"trait_ssf\t{ssf_path}\tTrait SSF\t1000\tsd\tdeclared_standardised\t\t"
        f"{GWAS_SSF_CAPABILITY}\thg38\t0.005\n",
        encoding="utf-8",
    )
    return manifest, panel


def test_a_monomorphic_frequency_row_does_not_enter_a_maf_filtered_store(tmp_path):
    """Opengwas #331: `effect_allele_frequency = 0.0` is MAF 0, not missing.

    A common-variant Store declaring `maf_threshold: 0.005` must not admit a
    monomorphic row -- nor one whose frequency is blank, nor one at 1.0: every
    one of them is a row the filter cannot call common, and admitting them as
    `maf_missing` is how 192M associations of rare and unjudgeable variation
    reached a shared variant axis (stores #371).

    What admission removes is the row's *association*: in a two-pass build the
    variant keeps the name Pass 1 harvested for it (issue #255), so this asserts
    the stored associations, the queries they answer and the build's MAF
    dispositions rather than axis membership. Single-pass is the other case --
    `test_a_single_pass_build_leaves_no_variant_for_a_rejected_row`.
    """
    manifest, panel = _maf_filtered_manifest(tmp_path)
    store_path = tmp_path / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=panel,
        store_id="maf-filtered", release_id="v1",
    )

    result = validate_store(store_path)
    assert result.ok, result.errors

    provenance = json.loads((store_path / "manifest.json").read_text())["provenance"]
    maf = provenance["maf"]["analyses"][0]
    # Asserted meaningful first: exactly the four rows the filter must reject
    # were rejected, for the reasons the fixture gave them.
    assert maf["maf_state"] == "filtered"
    assert (maf["associations_below_threshold"], maf["associations_missing"]) == (1, 3)

    q = query_store(store_path)
    try:
        analysis = q.analysis("trait_ssf")
        # Positive control: the two rows the filter must keep answer a query.
        kept = q.lookup([HG38_ALID_1, _MAF_KEPT_OFF_PANEL_ALID], ["trait_ssf"])
        rejected = q.lookup(
            [*_MAF_REJECTED_OFF_PANEL_ALIDS, HG38_ALID_3], ["trait_ssf"]
        )
    finally:
        q.close()

    assert sorted(np.round(analysis["z"], 1).tolist()) == [-5.0, 4.0]
    assert np.isfinite(analysis["z"]).all()
    assert sorted(np.round(kept["z"], 1).tolist()) == [-5.0, 4.0]
    assert set(kept["association_status"]) == {"observed"}
    # Not one rejected row answers a query, on-panel or off: the two monomorphic
    # rows, the blank-frequency row and the below-threshold row left no
    # association behind.
    assert len(rejected["z"]) == 0

    dense_alids = [record.alid for record in _dense_records(store_path)]
    assert HG38_ALID_3 in dense_alids, "the panel variant keeps its Pass-1 name (#255)"


def test_a_single_pass_build_leaves_no_variant_for_a_rejected_row(tmp_path):
    """Opengwas #331 in OGS-00011's shape: single-pass with `--variant-reference`.

    A single-pass build bypasses Pass 1, so an off-panel variant reaches the
    shared axis only through Pass 2's unknown-key fold -- and therefore only
    from an association admission kept. A row the MAF floor rejects must leave
    no variant behind, or the axis names a site whose frequency the Store
    refused; on OGS-00011 that was 101,098,177 off-panel variants.

    The reference's own ALIDs stay whatever happens to their rows: the axis is
    the reference, and a rejected row is not a reason to drop a variant the
    reference names (#255).
    """
    from opengwasdb.variants.legacy_table import iter_variant_records

    manifest, panel = _maf_filtered_manifest(tmp_path)
    store_path = tmp_path / "single-pass.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store_path, variant_reference=panel,
        store_id="maf-single", release_id="v1",
    )

    result = validate_store(store_path)
    assert result.ok, result.errors

    provenance = json.loads((store_path / "manifest.json").read_text())["provenance"]
    maf = provenance["maf"]["analyses"][0]
    # Asserted meaningful first: the four rejected rows were really there.
    assert (maf["associations_below_threshold"], maf["associations_missing"]) == (1, 3)

    shipped = {record.alid for record in iter_variant_records(store_path / "variants.tsv.gz")}
    assert _MAF_KEPT_OFF_PANEL_ALID in shipped, (
        "the kept off-panel row is what puts a variant on the axis at all"
    )
    assert {HG38_ALID_1, HG38_ALID_3} <= shipped, "the reference's ALIDs are the axis"
    assert shipped & set(_MAF_REJECTED_OFF_PANEL_ALIDS) == set(), (
        "a rejected row must not name a variant on a single-pass axis"
    )


# --- source_assembly (issue #85): per-row declared source genome build ---


def _manifest_with_source_assembly(
    tmp_path: Path, entries: list[tuple[str, Path, str, str]]
) -> Path:
    """Like `make_manifest`, plus a `source_assembly` column per entry."""
    manifest = tmp_path / "manifest.tsv"
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\tsource_assembly"
    ]
    for trait_id, file_path, trait_name, source_assembly in entries:
        lines.append(
            f"{trait_id}\t{file_path}\t{trait_name}\t1000\tsd\tdeclared_standardised\t"
            f"\t{source_assembly}"
        )
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def test_hg38_source_assembly_is_not_lifted_in_hybrid_build(tmp_path):
    """issue #85: a row declaring source_assembly=hg38 passes through with no
    liftover in the Hybrid builder too -- HG19_POS_2 (1,000,000) is a
    position the real hg19->hg38 chain shifts to 1,064,620 (HG38_ALID_2); if
    it were lifted a second time despite the hg38 declaration, the store
    would show that shifted position instead of the source file's own
    1,000,000. This is the exact bug the real GWAS-Catalog-SSF reproduction
    in issue #85 found: an already-hg38 harmonised source silently re-lifted.
    """
    vcf = make_vcf(
        tmp_path, "trait_ssf",
        [f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"],  # z=5.0, flip->-5.0
    )
    manifest = _manifest_with_source_assembly(tmp_path, [("trait_ssf", vcf, "Trait SSF", "hg38")])
    store_path = tmp_path / "store.opengwasdb"

    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=_panel(tmp_path),
        store_id="hybrid-hg38-test", release_id="v1",
    )

    q = query_store(store_path)
    result = q.analysis("trait_ssf")
    vt = q.variants_table()
    q.close()

    assert len(result["z"]) == 1
    variant = vt[int(result["variant_index"][0])]
    assert variant["position"] == HG19_POS_2
    assert result["z"][0] == pytest.approx(-5.0, rel=5e-3)


def test_mixed_hg19_and_hg38_manifest_builds_hybrid_store(tmp_path):
    """issue #85: a Hybrid build mixing a default (hg19) row and an
    explicitly-hg38 row lifts only the hg19 row -- the scenario the bug
    report specifically named (a GWAS-VCF row alongside a harmonised
    GWAS-SSF row in one build)."""
    vcf_hg19 = make_vcf(
        tmp_path, "trait_vcf",
        [f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE\t0.6:0.2\n"],  # lifted -> 1564620
    )
    vcf_hg38 = make_vcf(
        tmp_path, "trait_ssf",
        [f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"],  # not lifted; stays 1000000
    )
    manifest = _manifest_with_source_assembly(
        tmp_path,
        [("trait_vcf", vcf_hg19, "Trait VCF", ""), ("trait_ssf", vcf_hg38, "Trait SSF", "hg38")],
    )
    store_path = tmp_path / "store.opengwasdb"

    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=_panel(tmp_path),
        store_id="hybrid-mixed-test", release_id="v1",
    )

    q = query_store(store_path)
    vt = q.variants_table()
    vcf_result = q.analysis("trait_vcf")
    ssf_result = q.analysis("trait_ssf")
    q.close()

    assert vt[int(vcf_result["variant_index"][0])]["position"] == 1_564_620
    assert vt[int(ssf_result["variant_index"][0])]["position"] == HG19_POS_2


def test_analyses_table_reports_shared_not_dense_only_hit_counts(hybrid_store):
    """`analyses_table()` must report the shared table's Top-Hit Counts, which
    include the Ragged Overflow Component's hits, not the Dense Component's
    panel-local counts (issue #107).

    The two legitimately differ: the Dense Component's own Top-Hit Index counts
    only on-panel hits. Before 0.3.0 its own `analyses.tsv` held those counts, and
    delegating to it silently undercounted every Analysis with off-panel hits --
    on the `gwas-catalog-eur-hybrid` pilot that hid 4,476 real hits, one Analysis
    by 27%. From 0.3.0 the component carries no `analyses.tsv` (#472); its
    panel-local counts are read from its own index here, to show they differ.
    """
    from opengwasdb.model.analyses import read_analysis_records, reset_top_hit_counts
    from opengwasdb.top_hits import add_hit_counts

    assert not (hybrid_store / "dense" / "analyses.tsv").exists()
    shared = read_analyses(hybrid_store / "analyses.tsv").rows
    dense_only = add_hit_counts(
        hybrid_store / "dense",
        reset_top_hit_counts(read_analysis_records(hybrid_store / "analyses.tsv")),
    )
    shared_by_id = {r["analysis_id"]: r for r in shared}
    dense_by_id = {a.analysis_id: {"n_hits_5e6": a.n_hits_5e6} for a in dense_only}

    # trait_a's middle variant is off-panel (routed to the Overflow) with
    # z = -5.0 -> p ~ 5.7e-7, so it clears 5e-6/5e-4 but not 5e-8. That makes
    # the shared and dense-only counts genuinely differ for this fixture --
    # without which this test could pass on a store where the bug is invisible.
    assert shared_by_id["trait_a"]["n_hits_5e6"] != dense_by_id["trait_a"]["n_hits_5e6"]

    q = query_store(hybrid_store)
    try:
        table = q.analyses_table()
    finally:
        q.close()

    by_id = {row["analysis_id"]: row for row in table.values()}
    for analysis_id, shared_row in shared_by_id.items():
        for column in ("n_hits_5e8", "n_hits_5e6", "n_hits_5e4"):
            assert by_id[analysis_id][column] == shared_row[column], (
                f"{analysis_id}.{column}: analyses_table() returned "
                f"{by_id[analysis_id][column]!r} (the Dense Component's "
                f"panel-local count) rather than the shared table's "
                f"{shared_row[column]!r}"
            )


# --- Phase-split seam locks (issue #130) --------------------------------------


def _two_assembly_collision(tmp_path: Path) -> tuple[Path, Path]:
    """The manifest and panel of `test_two_assemblies_colliding_on_one_hg38_alid_...`:
    an hg19 row lifting onto HG38_ALID_2, an hg38 row naming it directly, and an hg19
    row lifting cleanly onto HG38_ALID_3, the one panel row."""
    # trait_vcf (hg19): 1:1000000 lifts onto 1:1064620 (HG38_ALID_2).
    # trait_ssf (hg38): a literal 1:1064620 row, no lift. The raw tuples
    # differ (1000000 vs 1064620), so this is a post-liftover provenance
    # collision -- NOT the cross-assembly ambiguous-tuple case _lift_manifest_
    # variants drops outright, which is tested in the dense suite.
    assert HG19_POS_2 != 1_064_620
    vcf_hg19 = make_vcf(
        tmp_path, "trait_vcf",
        [f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"],
    )
    vcf_hg38 = make_vcf(
        tmp_path, "trait_ssf",
        ["1\t1064620\t.\tC\tT\t.\tPASS\t.\tES:SE\t2.0:0.4\n"],
    )
    # trait_clean (hg19) lifts to a *different* ALID (HG38_ALID_3), so the
    # build also records a positive provenance row to compare the None against.
    vcf_clean = make_vcf(
        tmp_path, "trait_clean",
        [f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE\t0.6:0.2\n"],
    )
    manifest = _manifest_with_source_assembly(
        tmp_path,
        [
            ("trait_vcf", vcf_hg19, "Trait VCF", ""),
            ("trait_ssf", vcf_hg38, "Trait SSF", "hg38"),
            ("trait_clean", vcf_clean, "Trait Clean", ""),
        ],
    )
    panel = tmp_path / "panel.txt"
    panel.write_text(f"{HG38_ALID_3}\n", encoding="utf-8")

    return manifest, panel


def test_two_assemblies_colliding_on_one_hg38_alid_record_no_source_origin(tmp_path):
    """One hg38 variant reached by two manifest rows from *different* raw
    tuples -- an hg19 row that lifts onto it and an already-hg38 row that
    names it directly -- is one stored variant whose provenance is genuinely
    ambiguous (issue #85): recording either origin would misattribute the
    other's row, so the variant table must write no source_alid, while the
    rows that did not collide keep theirs. This is the hybrid partition +
    provenance seam the phase split must not move: the variant is stored
    once, both Analyses' associations route to it, and the two component
    variant tables agree.
    """
    from opengwasdb.variants.legacy_table import iter_variant_records

    manifest, panel = _two_assembly_collision(tmp_path)
    store_path = tmp_path / "store.opengwasdb"

    result = build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=panel,
        store_id="s", release_id="r",
    )
    # The fixture must span both components and a real collision for the
    # provenance assertions below to mean anything.
    assert result.n_panel == 1
    assert result.n_off_panel == 1
    assert result.n_variants == 2

    validation = validate_store(store_path)
    assert validation.ok, validation.errors

    shared_rows = {r.alid: r for r in iter_variant_records(store_path / "variants.tsv.gz")}
    assert set(shared_rows) == {HG38_ALID_2, HG38_ALID_3}
    # Collided origin -> no source_alid (ambiguous, never guessed).
    assert shared_rows[HG38_ALID_2].source_alid is None
    # Unambiguous origin survives the build.
    assert shared_rows[HG38_ALID_3].source_alid == "1:1500000:A:G"
    # The build records the collision itself, beside its rsID disputes: the sidecar's
    # none cannot tell it from a row no source observed (#522, ADR 0112 §7). The manifest
    # holds the count, the rows a sidecar.
    inputs = json.loads((store_path / "manifest.json").read_text())["provenance"]
    assert inputs["build_inputs"]["source_alid_collisions"] == {"n_rows": 1,
                                                                 "kept_unknown": False}
    assert _collided_alids(store_path) == [HG38_ALID_2]

    dense_rows = {r.alid: r for r in _dense_records(store_path)}
    assert set(dense_rows) == {HG38_ALID_3}
    assert dense_rows[HG38_ALID_3].source_alid == "1:1500000:A:G"

    q = query_store(store_path)
    try:
        vcf_result = q.analysis("trait_vcf")
        ssf_result = q.analysis("trait_ssf")
        clean_result = q.analysis("trait_clean")
        vt = q.variants_table()
    finally:
        q.close()

    assert len(vcf_result["z"]) == 1
    assert len(ssf_result["z"]) == 1
    assert len(clean_result["z"]) == 1
    # Both Analyses observed the same physical variant -> one stored row.
    assert vcf_result["variant_index"][0] == ssf_result["variant_index"][0]
    assert vt[int(vcf_result["variant_index"][0])]["alid"] == HG38_ALID_2
    assert vt[int(clean_result["variant_index"][0])]["alid"] == HG38_ALID_3


def _collided_alids(store: Path) -> list[str]:
    """The ALIDs of the rows the release's collision record holds."""
    from opengwasdb.store.collisions import recorded

    opened = open_store(store)
    record = recorded(opened)
    assert record is not None and record.known is None
    return [r.alid for r in opened.variant_axis(aliases=False).records()
            if r.variant_index in set(record.collided.tolist())]


@pytest.fixture(scope="module")
def collision_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The two-assembly collision build, once for the module's record checks."""
    root = tmp_path_factory.mktemp("collision")
    manifest, panel = _two_assembly_collision(root)
    store = root / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(manifest, store, reference_panel=panel,
                                   store_id="s", release_id="r")
    assert validate_store(store).ok
    return store


def test_the_collision_build_stamps_its_shared_axis_only(collision_build: Path) -> None:
    root = open_store(collision_build)
    assert root.manifest.format_version == "0.3.1"
    assert root.dense_component().manifest.format_version == "0.3.0"


@pytest.mark.parametrize(("version", "missing", "rules"), [
    ("0.3.0", "nothing", {"manifest.format_stamp", "envelope.closed"}),
    ("0.3.1", "record", {"manifest.format_stamp"}),
    ("0.3.1", "sidecar", {"variant_table.collisions_recorded"}),
])
def test_validate_refuses_a_hybrid_collision_stamp_mismatch(
    collision_build: Path, tmp_path: Path, version: str, missing: str, rules: set[str],
) -> None:
    from opengwasdb.store.collisions import COLLIDED_FILENAME, COLLISIONS

    store = Path(shutil.copytree(collision_build, tmp_path / collision_build.name))
    path = store / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["format_version"] = version
    if missing == "record":
        del manifest["provenance"]["build_inputs"][COLLISIONS]
    if missing != "nothing":
        (store / COLLIDED_FILENAME).unlink()
    path.write_text(json.dumps(manifest))
    assert validate_store(store).failed() == rules


def _row_of(store: Path, alid: str) -> int:
    return next(r.variant_index for r in open_store(store).variant_axis(aliases=False).records()
                if r.alid == alid)


@pytest.mark.parametrize("case", ["names its source", "beyond the axis", "duplicate",
                                  "entry null", "count wrong"])
def test_a_collision_record_that_is_not_the_axis_s_is_refused(
    collision_build: Path, tmp_path: Path, case: str
) -> None:
    """`variant_table.collisions_recorded`: the entry is counts, and the sidecar strictly
    ascending rows of the axis, each written with no source_alid (#522)."""
    from opengwasdb.store.collisions import COLLIDED_FILENAME, ROW_DTYPE

    store = Path(shutil.copytree(collision_build, tmp_path / collision_build.name))
    collided, named = _row_of(store, HG38_ALID_2), _row_of(store, HG38_ALID_3)
    rows = {"names its source": [named], "beyond the axis": [collided, 10**6],
            "duplicate": [collided, collided]}.get(case)
    written = json.loads((store / "manifest.json").read_text())
    entry = written["provenance"]["build_inputs"]
    if rows is not None:
        np.save(store / COLLIDED_FILENAME, np.asarray(rows, dtype=ROW_DTYPE))
        entry["source_alid_collisions"]["n_rows"] = len(rows)
    elif case == "entry null":
        entry["source_alid_collisions"] = None
    else:
        entry["source_alid_collisions"]["n_rows"] = 2
    (store / "manifest.json").write_text(json.dumps(written))
    result = validate_store(store)
    assert result.failed() == {"variant_table.collisions_recorded"}
    (message,) = [f.message for f in result.findings
                  if f.rule == "variant_table.collisions_recorded"]
    assert message.startswith(("variant_source_alid_collisions.npy:",
                               "provenance.build_inputs.source_alid_collisions "))
    assert str(store) not in message


def test_a_resumed_build_keeps_its_collision_record(tmp_path, monkeypatch):
    """The collision record is the axis's, read from the provenance map the checkpoint
    holds, so a build resumed after a crash records the same collided rows (#522)."""
    from opengwasdb.layouts.hybrid.build import resume_hybrid_build
    from opengwasdb.layouts.hybrid.checkpoint import checkpoint_dir_for

    manifest, panel = _two_assembly_collision(tmp_path)
    store = tmp_path / "resumed.opengwasdb"

    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated crash in the joint SE fit")

    monkeypatch.setattr(hybrid_build, "_fit_joint_se", explode)
    with pytest.raises(RuntimeError, match="simulated crash"):
        build_hybrid_from_vcf_manifest(manifest, store, reference_panel=panel,
                                       store_id="s", release_id="r", checkpoint=True)
    monkeypatch.undo()
    assert not store.exists() and checkpoint_dir_for(store).exists()
    resume_hybrid_build(checkpoint_dir_for(store))
    assert _collided_alids(store) == [HG38_ALID_2]


def test_analysis_with_frequencies_only_in_overflow_is_stamped_association(tmp_path):
    """ADR 0036 eaf_scope is a union over what the two components stored, so
    an Analysis whose frequencies all sit in the Ragged Overflow and none on
    the Dense Component must still be stamped ``association`` on *both*
    analyses.tsv files, and its overflow EAF must reach query. The union is
    only knowable after both components have been read, so a phase split that
    stamped either component's files from its own answer alone would silently
    downgrade this Analysis to ``absent``.
    """
    vcf = make_vcf(
        tmp_path, "trait_a",
        [
            # On-panel (dense) association, source reports no frequency.
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",
            # Off-panel (overflow) association, source reports a frequency.
            f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE:AF\t1.5:0.3:0.2\n",
        ],
    )
    manifest = make_manifest(tmp_path, [("trait_a", vcf, "Trait A")])
    store_path = tmp_path / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=_panel(tmp_path),
        store_id="s", release_id="r",
    )

    q = query_store(store_path)
    try:
        on_panel = q.lookup([HG38_ALID_1], ["trait_a"])
        off_panel = q.lookup([HG38_ALID_2], ["trait_a"])
    finally:
        q.close()

    # The fixture must genuinely span both components and carry the frequency
    # on the overflow side only, or the scope assertion proves nothing.
    assert len(on_panel["z"]) == 1
    assert len(off_panel["z"]) == 1
    assert np.isnan(on_panel["eaf"][0])
    # Source reports 0.2 for the ALT allele (T), which sorts after the stored
    # effect allele C: the store answers the frequency of C, i.e. 1 - 0.2.
    assert off_panel["eaf"][0] == pytest.approx(0.8, rel=5e-3)

    for path in (store_path / "analyses.tsv",):
        row = read_analyses(path).rows[0]
        assert row["analysis_id"] == "trait_a"
        assert row["eaf_scope"] == "association", (
            f"{path}: the overflow-only frequency did not reach eaf_scope"
        )


def test_cli_default_source_assembly_applies_to_hybrid_build(tmp_path):
    """Issue #174: source_assembly CLI default applies to rows that omit the column."""
    vcf = make_vcf(
        tmp_path, "trait_hybrid_ass",
        [f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"],
    )
    manifest = tmp_path / "manifest_no_assembly.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method\n"
        f"trait_hybrid_ass\t{vcf}\tTrait Hybrid Ass\t1000\tsd\tdeclared_standardised\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "hybrid_default_ass.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, out_path, reference_panel=_panel(tmp_path),
        store_id="def_ass", release_id="v1", source_assembly="hg38",
    )
    with query_store(out_path) as q:
        looked_up = q.lookup(["1:1000000:C:T"], ["trait_hybrid_ass"])
        assert len(looked_up["z"]) == 1
        # beta=1.5 / se=0.3 -> z=5.0 (flipped -> -5.0)
        assert looked_up["z"][0] == pytest.approx(-5.0, rel=5e-3)


def test_cli_default_source_assembly_per_row_override_hybrid(tmp_path):
    """Issue #174: per-row source_assembly overrides CLI default option in Hybrid builds."""
    vcf_hg38 = make_vcf(
        tmp_path, "hybrid_row_38",
        [f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"],
    )
    vcf_hg19 = make_vcf(
        tmp_path, "hybrid_row_19",
        [f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE\t0.6:0.2\n"],
    )
    manifest = _manifest_with_source_assembly(
        tmp_path,
        [
            ("hybrid_row_38", vcf_hg38, "Row 38", "hg38"),
            ("hybrid_row_19", vcf_hg19, "Row 19", "hg19"),
        ],
    )
    out_override = tmp_path / "hybrid_override_ass.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, out_override, reference_panel=_panel(tmp_path),
        store_id="over_ass", release_id="v1", source_assembly="hg19",
    )
    with query_store(out_override) as q:
        looked = q.lookup(["1:1000000:C:T", "1:1564620:A:G"], ["hybrid_row_38", "hybrid_row_19"])
        # hybrid_row_38 kept 1,000,000 unlifted; hybrid_row_19 lifted 1,500,000 -> 1,564,620
        assert len(looked["z"]) == 2
        assert looked["association_status"].tolist() == ["observed", "observed"]


def test_cli_invalid_options_fail_at_parse_time_hybrid(tmp_path):
    """Issue #174: invalid CLI options fail at parse time in build-hybrid."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    runner = CliRunner()
    panel = str(_panel(tmp_path))
    args = [
        "build-hybrid",
        str(tmp_path / "manifest.tsv"),
        str(tmp_path / "out.opengwasdb"),
        "--reference-panel",
        panel,
        "--admission-record", str(tmp_path / "admission"), "--store-id",
        "s",
        "--release-id",
        "r",
    ]

    res_cap = runner.invoke(app, [*args, "--source-reader-capability", "unknown_capability"])
    assert res_cap.exit_code != 0
    clean_cap_output = normalize_cli_output(res_cap.output)
    assert "unknown source reader capability 'unknown_capability'" in clean_cap_output
    known = "known: opengwasdb.association-tsv, opengwasdb.besd, opengwasdb.column-map"
    assert known in clean_cap_output

    res_ass = runner.invoke(app, [*args, "--source-assembly", "unknown_build"])
    assert res_ass.exit_code != 0
    clean_ass_output = normalize_cli_output(res_ass.output)
    assert "unknown genome build 'unknown_build'" in clean_ass_output.lower()
    assert "use hg19/hg38 or aliases grch37/grch38" in clean_ass_output.lower()


# ── single-pass builds from a precomputed variant reference (issue #186) ─────


def _hybrid_manifest(tmp_path: Path) -> Path:
    """The same two-trait, three-variant manifest the `hybrid_store` fixture uses."""
    vcf1 = make_vcf(
        tmp_path,
        "trait_a",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n",  # dense
            f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE:AF\t1.5:0.3:0.3\n",  # overflow
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t0.6:0.2:0.4\n",  # dense
        ],
    )
    vcf2 = make_vcf(
        tmp_path,
        "trait_b",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t6.0:0.5:0.25\n",  # dense
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t1.2:0.3:0.45\n",  # dense
        ],
    )
    return make_manifest(
        tmp_path, [("trait_a", vcf1, "Trait A"), ("trait_b", vcf2, "Trait B")]
    )


def _write_reference_artifact(
    tmp_path: Path, manifest: Path, *, panel_only: bool = False
) -> Path:
    """Write the artifact the inline two-pass Pass 1 would recompute.

    Extracted from the manifest, by the build's own union, lift and naming
    rules. ``panel_only`` then drops the off-panel source key so the artifact
    is a genuine external panel: only the Dense axis is named, and the
    off-panel hg19 source can only be resolved during Pass 2.
    """
    from extraction_fixtures import extract_from_manifest

    from opengwasdb.variants.axis import sorted_alids
    from opengwasdb.variants.reference import read_variant_reference, write_variant_reference

    union = tmp_path / "union.variant-ref.tsv.gz"
    extract_from_manifest(manifest, union)
    if not panel_only:
        return union
    extracted = read_variant_reference(union)
    panel = {HG38_ALID_1, HG38_ALID_3}
    source_lookup = {
        key: alid for key, alid in extracted.source_lookup.items() if alid in panel
    }
    path = tmp_path / "panel-only.variant-ref.tsv.gz"
    write_variant_reference(
        path,
        sorted_alids(panel),
        source_lookup,
        extracted.rsid_by_alid,
        reoriented=extracted.reoriented & source_lookup.keys(),
    )
    return path


def _dense_records(store: Path) -> list:
    """The Dense Component's variants, in its rows: from 0.3.0 the shared table's rows
    `dense_to_shared.npy` names (#472)."""
    axis = open_store(store / "dense").variant_axis(aliases=False)
    try:
        return axis.all()
    finally:
        axis.close()


def _assert_hybrid_build_fails_naming_keys(
    manifest: Path, store: Path, reference: Path, *keys: str
) -> None:
    """Build until the injected hash collision fails it, naming every raw key."""
    with pytest.raises(UnknownKeyEncodingError) as excinfo:
        build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, store_id="s", release_id="r"
        )
    message = str(excinfo.value)
    for key in keys:
        assert key in message


def _cross_analysis_collision_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Two Analyses, each with one off-reference indel the other lacks, so a
    forced hash collision between them is invisible to the per-column encoder.

    GRCh38 sources since #479: a lift refuses an indel (ADR 0108 §2), and these
    were hg19 rows whose lift is the identity at 1:100000 and 1:2000000-3000000."""
    from opengwasdb.variants.reference import write_variant_reference

    vcf_a = make_vcf(
        tmp_path,
        "trait_a",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n",  # on-panel
            "1\t2000000\t.\tC\tCT\t.\tPASS\t.\tES:SE:AF\t1.0:0.5:0.2\n",  # off-ref, A only
        ],
    )
    vcf_b = make_vcf(
        tmp_path,
        "trait_b",
        [
            "1\t1564620\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t3.0:0.5:0.2\n",  # on-panel
            "1\t3000000\t.\tC\tCA\t.\tPASS\t.\tES:SE:AF\t1.5:0.5:0.2\n",  # off-ref, B only
        ],
    )
    manifest = _manifest_with_source_assembly(
        tmp_path, [("trait_a", vcf_a, "Trait A", "hg38"), ("trait_b", vcf_b, "Trait B", "hg38")]
    )
    reference = tmp_path / "panel-only.variant-ref.tsv.gz"
    write_variant_reference(
        reference,
        [HG38_ALID_1, HG38_ALID_3],
        {
            ("1", HG19_POS_1, "A", "G"): HG38_ALID_1,
            ("1", 1564620, "G", "A"): HG38_ALID_3,
        },
        reoriented=(),
    )
    return manifest, reference


@pytest.mark.parametrize("artifact_keys", [False, True], ids=["identity", "explicit-source-keys"])
def test_resolver_overlap_routes_lowercase_ssf_to_dense(tmp_path, artifact_keys):
    """The resolver's on-axis rows must populate Dense cells, not Overflow.

    Both inputs are GRCh38: this tests source-allele case, not a guessed
    hg19-to-hg38 mapping. A reversed allele order also checks that key matching
    does not change the source effect's sign or frequency orientation.
    """
    source = tmp_path / "lowercase.tsv.gz"
    with gzip.open(source, "wt", encoding="utf-8") as handle:
        handle.write("\t".join([*_SSF_HEADER, "effect_allele_frequency"]) + "\n")
        handle.write("1\t100000\tg\ta\t2\t0.5\t0.2\n")
        handle.write("1\t100001\ta\tg\t0.6\t0.2\t0.4\n")
        handle.write("1\t100002\tc\tt\t1\t0.5\t0.3\n")
    axis = tmp_path / "axis.txt"
    if artifact_keys:
        from opengwasdb.variants.reference import write_variant_reference

        axis = tmp_path / "axis.variant-ref.tsv.gz"
        write_variant_reference(
            axis, ["1:100000:A:G", "1:100001:A:G"],
            {
                ("1", 100000, "a", "g"): "1:100000:A:G",
                ("1", 100001, "g", "a"): "1:100001:A:G",
            },
            reoriented=(),
        )
    else:
        axis.write_text("1:100000:A:G\n1:100001:A:G\n", encoding="utf-8")
    reference = AncestryReference(
        alids=np.array(["1:100000:A:G", "1:100001:A:G"], dtype=object),
        freqs=np.array([[0.8], [0.4]]), groups=["EUR"], superpops=["EUR"],
        group_superpop_index=np.array([0]), group_to_superpop={"EUR": "EUR"},
        index={"1:100000:A:G": 0, "1:100001:A:G": 1},
    )
    resolution = resolve_analysis(
        AnalysisRequest(
            "trait", source, 1000, OriginalSdMethod.DECLARED_STANDARDISED,
            p_value_test=PValueTest.WALD_1DF,
        ),
        reader=GwasSsfReader(source, StoredEffectScale.SD), reference=reference,
        variant_reference=load_variant_reference(axis),
    )
    assert not resolution.error
    assert resolution.diagnostics.rows_read == 3
    assert resolution.diagnostics.variant_reference_rows_matched == 2

    manifest = _manifest_with_source_assembly(tmp_path, [("trait", source, "Trait", "hg38")])
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace(
            "source_assembly\n", "source_assembly\tsource_reader_capability\n"
        ).replace("\thg38\n", f"\thg38\t{GWAS_SSF_CAPABILITY}\n"),
        encoding="utf-8",
    )
    store = tmp_path / "store.opengwasdb"
    result = build_hybrid_from_vcf_manifest(
        manifest, store, variant_reference=axis, store_id="s", release_id="r"
    )
    assert result.n_panel == 2
    assert result.n_off_panel == 1
    assert result.n_overflow == 1
    assert validate_store(store).ok
    with gzip.open(store / "variants.tsv.gz", "rt", encoding="utf-8") as handle:
        stored = handle.read()
    assert "1:100000:A:G\t.\t1:100000:A:G" in stored
    with query_store(store) as query:
        dense = query.analysis("trait")
        dense_rows = open_store(store).dense_component().arrays(mode="r")["z"][:, 0]
        assert int(np.isfinite(dense_rows).sum()) == (
            resolution.diagnostics.variant_reference_rows_matched
        )
        assert len(dense["z"]) == resolution.diagnostics.rows_read
        first = query.lookup(["1:100000:A:G"], ["trait"])
        assert first["z"][0] == pytest.approx(-4.0, rel=5e-3)
        assert first["eaf"][0] == pytest.approx(0.8, abs=0.01)
        second = query.lookup(["1:100001:A:G"], ["trait"])
        assert second["z"][0] == pytest.approx(3.0, rel=5e-3)
        overflow = query.lookup(["1:100002:C:T"], ["trait"])
        assert overflow["z"][0] == pytest.approx(2.0, rel=5e-3)


def _route_only_by_reference(monkeypatch: pytest.MonkeyPatch, hybrid_build: ModuleType) -> None:
    """Make the build refuse to route by Pass 1's union.

    A reference that names no rsids still has its sources read once, for the
    names (issue #255), so it is the routing authority this pins, not the read.
    """
    from opengwasdb.variants.routing import FromReference

    real_route = hybrid_build.route_variants

    def _by_reference(sources, authority, **kwargs):
        if not isinstance(authority, FromReference):
            raise AssertionError("Pass 1's union routed despite --variant-reference")
        return real_route(sources, authority, **kwargs)

    monkeypatch.setattr(hybrid_build, "route_variants", _by_reference)


class TestVariantReference:
    def test_reference_alone_is_a_full_union_single_pass_build(self, tmp_path):
        """With no separate panel the reference's own ALIDs are the Dense axis;
        all three observed variants are on it and the overflow is empty."""
        manifest = _hybrid_manifest(tmp_path)
        reference = _write_reference_artifact(tmp_path, manifest)
        store = tmp_path / "union.opengwasdb"

        result = build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, store_id="s", release_id="r"
        )

        assert result.n_panel == 3
        assert result.n_off_panel == 0
        assert result.n_overflow == 0
        assert validate_store(store).ok
        with query_store(store) as q:
            assert q.lookup([HG38_ALID_1], ["trait_a"])["z"][0] == pytest.approx(-4.0, rel=5e-3)

    def test_reference_plus_panel_partitions_and_matches_two_pass(self, tmp_path, monkeypatch):
        """A full-union reference plus a subset ``--reference-panel`` routes the
        off-panel variant to the Overflow and reproduces the legacy two-pass
        store exactly, routed by the reference rather than Pass 1's union."""
        import opengwasdb.layouts.hybrid.build as hybrid_build

        manifest = _hybrid_manifest(tmp_path)
        reference = _write_reference_artifact(tmp_path, manifest)
        panel = _panel(tmp_path)

        two_pass = tmp_path / "two-pass.opengwasdb"
        build_hybrid_from_vcf_manifest(
            manifest, two_pass, reference_panel=panel, store_id="s", release_id="r"
        )

        _route_only_by_reference(monkeypatch, hybrid_build)

        single_pass = tmp_path / "single-pass.opengwasdb"
        result = build_hybrid_from_vcf_manifest(
            manifest, single_pass, reference_panel=panel, variant_reference=reference,
            store_id="s", release_id="r", n_workers=2,
        )

        assert result.n_panel == 2
        assert result.n_off_panel == 1
        assert result.n_overflow == 1
        assert_hybrid_stores_match(two_pass, single_pass)

    def test_panel_only_reference_lifts_off_reference_during_pass2(self, tmp_path, monkeypatch):
        """A panel-only reference names only the Dense axis; the off-panel hg19
        variant is unknown until Pass 2, is lifted there, and lands in the
        Overflow -- matching the legacy two-pass store."""
        import opengwasdb.layouts.hybrid.build as hybrid_build

        manifest = _hybrid_manifest(tmp_path)
        reference = _write_reference_artifact(tmp_path, manifest, panel_only=True)

        two_pass = tmp_path / "two-pass.opengwasdb"
        build_hybrid_from_vcf_manifest(
            manifest, two_pass, reference_panel=_panel(tmp_path), store_id="s", release_id="r"
        )

        _route_only_by_reference(monkeypatch, hybrid_build)

        single_pass = tmp_path / "single-pass.opengwasdb"
        result = build_hybrid_from_vcf_manifest(
            manifest, single_pass, variant_reference=reference, store_id="s", release_id="r",
            n_workers=2,
        )

        assert result.n_panel == 2
        assert result.n_off_panel == 1
        assert result.n_overflow == 1
        assert_hybrid_stores_match(two_pass, single_pass)

    def test_off_panel_and_off_reference_overflow_indices_are_remapped(self, tmp_path):
        """B1: a partial reference plus a strict-subset panel writes on-reference
        off-panel variants under the initial shared indices during Pass 2; a
        genuinely off-reference variant then shifts that axis. The existing
        spills must be re-keyed, or they silently point at the wrong variant.

        The off-reference variant sorts *between* two known off-panel variants,
        so every later index moves -- the shift that exposes the stale index.
        """
        vcf_a = make_vcf(
            tmp_path,
            "trait_a",
            [
                f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n",  # dense A
                f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE:AF\t1.5:0.3:0.3\n",  # off-panel B
                f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t0.6:0.2:0.4\n",  # off-panel C
            ],
        )
        # hg38, position 500000: sorts between HG38_ALID_1 (100000) and
        # HG38_ALID_2 (1064620), so it inserts at shared index 1.
        vcf_d = make_vcf(
            tmp_path,
            "trait_d",
            ["1\t500000\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t0.8:0.4:0.25\n"],
        )
        ref_manifest = _manifest_with_source_assembly(
            tmp_path, [("trait_a", vcf_a, "Trait A", "")]
        )
        reference = _write_reference_artifact(tmp_path, ref_manifest)
        build_manifest = _manifest_with_source_assembly(
            tmp_path,
            [("trait_a", vcf_a, "Trait A", ""), ("trait_d", vcf_d, "Trait D", "hg38")],
        )
        panel = tmp_path / "panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n", encoding="utf-8")  # strict subset of the reference

        two_pass = tmp_path / "two-pass.opengwasdb"
        build_hybrid_from_vcf_manifest(
            build_manifest, two_pass, reference_panel=panel, store_id="s", release_id="r"
        )
        single_pass = tmp_path / "single-pass.opengwasdb"
        result = build_hybrid_from_vcf_manifest(
            build_manifest, single_pass, reference_panel=panel,
            variant_reference=reference, store_id="s", release_id="r",
        )

        # The fixture must actually exercise the shift: one on-reference
        # off-panel variant above and one below the inserted off-reference one.
        assert result.n_panel == 1
        assert result.n_off_panel == 3
        assert result.n_overflow == 3
        assert_hybrid_stores_match(two_pass, single_pass)

        with query_store(single_pass) as q:
            assert q.lookup([HG38_ALID_1], ["trait_a"])["z"][0] == pytest.approx(-4.0, rel=5e-3)
            assert q.lookup([HG38_ALID_2], ["trait_a"])["z"][0] == pytest.approx(-5.0, rel=5e-3)
            assert q.lookup([HG38_ALID_3], ["trait_a"])["z"][0] == pytest.approx(3.0, rel=5e-3)
            assert q.lookup(["1:500000:A:G"], ["trait_d"])["z"][0] == pytest.approx(-2.0, rel=5e-3)

    def test_inconsistent_panel_defers_to_the_reference(self, tmp_path, caplog):
        """A panel carrying an ALID the reference does not is inconsistent, so
        the reference axis wins (with a warning) instead of failing the build."""
        import logging

        manifest = _hybrid_manifest(tmp_path)
        reference = _write_reference_artifact(tmp_path, manifest)
        bad_panel = tmp_path / "bad-panel.txt"
        bad_panel.write_text(f"{HG38_ALID_1}\n9:1:A:G\n", encoding="utf-8")
        store = tmp_path / "inconsistent.opengwasdb"

        with caplog.at_level(logging.WARNING):
            result = build_hybrid_from_vcf_manifest(
                manifest, store, reference_panel=bad_panel,
                variant_reference=reference, store_id="s", release_id="r",
            )

        assert "--variant-reference takes precedence" in caplog.text
        assert result.n_panel == 3  # the reference's own axis, not the bad panel
        assert result.n_off_panel == 0
        assert validate_store(store).ok

    def test_neither_reference_nor_panel_fails_loudly(self, tmp_path):
        manifest = _hybrid_manifest(tmp_path)
        with pytest.raises(ValueError, match="--reference-panel or --variant-reference"):
            build_hybrid_from_vcf_manifest(
                manifest, tmp_path / "store.opengwasdb", store_id="s", release_id="r"
            )

    def test_cli_accepts_variant_reference_without_reference_panel(self, tmp_path):
        from typer.testing import CliRunner

        from opengwasdb.cli.main import app

        manifest = _hybrid_manifest(tmp_path)
        reference = _write_reference_artifact(tmp_path, manifest)
        store = tmp_path / "cli.opengwasdb"

        result = CliRunner().invoke(
            app,
            [
                "build-hybrid", str(manifest), str(store),
                "--variant-reference", str(reference),
                "--admission-record", str(tmp_path / "admission"),
                "--store-id", "s", "--release-id", "r",
            ],
        )

        assert result.exit_code == 0, result.output
        assert validate_store(store).ok

    def test_logs_single_pass(self, tmp_path, caplog):
        """A reference that names no rsids still logs the single-pass axis, and
        logs the Pass 1 harvest it runs for identifiers (issue #255), as one
        that carries rsids does (#258, covered by
        ``TestVariantReferenceRsids.test_the_references_names_win_over_the_sources``)."""
        import logging

        manifest = _hybrid_manifest(tmp_path)
        reference = _write_reference_artifact(tmp_path, manifest)
        store = tmp_path / "logged.opengwasdb"

        with caplog.at_level(logging.INFO):
            build_hybrid_from_vcf_manifest(
                manifest, store, variant_reference=reference, store_id="s", release_id="r"
            )

        assert "Single-pass build: variant axis loaded from" in caplog.text
        # The fixture's VCF IDs are '.', so the artifact carries no rsids; the
        # harvest runs either way (#258).
        assert "Pass 1 harvest resolved" in caplog.text

    def test_off_reference_variant_that_fails_liftover_is_dropped(self, tmp_path):
        """A failed off-reference lift is dropped under the threshold -- it must
        not crash the spill merge while its sibling lifts successfully."""
        from opengwasdb.variants.reference import write_variant_reference

        vcf = make_vcf(
            tmp_path, "trait_mixed",
            [
                f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",  # on-panel
                f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n",  # off-ref, lifts
                "1\t200000\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.0:0.5\n",           # off-ref, fails
            ],
        )
        manifest = make_manifest(tmp_path, [("trait_mixed", vcf, "Trait mixed")])
        reference = tmp_path / "panel-only.variant-ref.tsv.gz"
        write_variant_reference(
            reference, [HG38_ALID_1], {("1", HG19_POS_1, "A", "G"): HG38_ALID_1},
            reoriented=()
        )
        store = tmp_path / "failed-lift.opengwasdb"

        result = build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, store_id="s", release_id="r",
            liftover_failure_threshold=1.0,
        )

        assert result.n_panel == 1
        assert result.n_off_panel == 1
        assert result.n_overflow == 1
        assert validate_store(store).ok

    def test_off_reference_hash_collision_fails_the_build_naming_both_keys(
        self, tmp_path, monkeypatch
    ):
        """Two distinct off-reference keys forced onto one hash must fail the
        build loudly, naming both, rather than silently merging one into the
        other. The collision is injected through the module's hash function."""
        import opengwasdb.layouts.hybrid.unknown_keys as unknown_keys
        from opengwasdb.variants.reference import write_variant_reference

        vcf = make_vcf(
            tmp_path,
            "trait_collide",
            [
                f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n",  # on-panel
                "1\t2000000\t.\tC\tCT\t.\tPASS\t.\tES:SE:AF\t1.0:0.5:0.2\n",  # off-ref indel
                "1\t3000000\t.\tC\tCA\t.\tPASS\t.\tES:SE:AF\t1.5:0.5:0.2\n",  # off-ref indel
            ],
        )
        # GRCh38 since #479: a lift refuses an indel (ADR 0108 §2).
        manifest = _manifest_with_source_assembly(
            tmp_path, [("trait_collide", vcf, "Trait collide", "hg38")]
        )
        reference = tmp_path / "panel-only.variant-ref.tsv.gz"
        write_variant_reference(
            reference, [HG38_ALID_1], {("1", HG19_POS_1, "A", "G"): HG38_ALID_1},
            reoriented=()
        )
        monkeypatch.setattr(unknown_keys, "_stable_hash", lambda key: 99)

        _assert_hybrid_build_fails_naming_keys(
            manifest,
            tmp_path / "collision.opengwasdb",
            reference,
            "1:2000000:C:CT",
            "1:3000000:C:CA",
        )

    def test_cross_analysis_hash_collision_fails_the_build_naming_both_keys(
        self, tmp_path, monkeypatch
    ):
        """A hash is a function of the key string alone, so two keys that never
        share an Analysis can still collide. The per-column encoder cannot see
        that; the build-wide check must, and must name both keys (issue #218
        review round 1)."""
        import opengwasdb.layouts.hybrid.unknown_keys as unknown_keys

        manifest, reference = _cross_analysis_collision_fixture(tmp_path)
        monkeypatch.setattr(unknown_keys, "_stable_hash", lambda key: 99)

        _assert_hybrid_build_fails_naming_keys(
            manifest,
            tmp_path / "cross-collision.opengwasdb",
            reference,
            "1:2000000:C:CT",
            "1:3000000:C:CA",
        )

    def test_collision_of_both_hashes_still_fails_the_build_naming_both_keys(
        self, tmp_path, monkeypatch
    ):
        """The check hash is only a fast filter: two raw keys colliding on the
        encoded value *and* the check hash must still fail the build, naming
        both, never merge into one variant (#222 review round 2)."""
        import opengwasdb.layouts.hybrid.unknown_keys as unknown_keys

        manifest, reference = _cross_analysis_collision_fixture(tmp_path)
        monkeypatch.setattr(unknown_keys, "_stable_hash", lambda key: 99)
        monkeypatch.setattr(unknown_keys, "check_hash", lambda key: 7)
        monkeypatch.setattr(hybrid_build, "check_hash", lambda key: 7)

        _assert_hybrid_build_fails_naming_keys(
            manifest,
            tmp_path / "double-collision.opengwasdb",
            reference,
            "1:2000000:C:CT",
            "1:3000000:C:CA",
        )

    def test_collision_where_all_keys_drop_still_fails_the_build_naming_both_keys(
        self, tmp_path, monkeypatch
    ):
        """When all off-reference keys drop during resolution (e.g. declared on
        conflicting assemblies), the empty-resolved branch must still verify
        every column's hashed rows against canonical keys rather than returning
        early, so cross-column collisions still fail loudly naming both keys."""
        import opengwasdb.layouts.hybrid.unknown_keys as unknown_keys
        from opengwasdb.variants.reference import write_variant_reference

        vcf_a = make_vcf(
            tmp_path,
            "trait_a",
            [
                # on-panel
                f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n",
                # off-ref, A only (hg19): a two-base substitution, hashed as an indel is,
                # since a lift refuses an indel (#479, ADR 0108 §2) and this one is lifted
                "1\t2000000\t.\tCA\tTG\t.\tPASS\t.\tES:SE:AF\t1.0:0.5:0.2\n",
            ],
        )
        vcf_b = make_vcf(
            tmp_path,
            "trait_b",
            [
                # on-panel (HG38_ALID_3)
                "1\t1564620\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t3.0:0.5:0.2\n",
                # off-ref, B only (hg38)
                "1\t3000000\t.\tC\tCA\t.\tPASS\t.\tES:SE:AF\t1.5:0.5:0.2\n",
            ],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path,
            [
                ("trait_a", vcf_a, "Trait A", "hg19"),
                ("trait_b", vcf_b, "Trait B", "hg38"),
            ],
        )
        reference = tmp_path / "panel-only.variant-ref.tsv.gz"
        write_variant_reference(
            reference,
            [HG38_ALID_1, HG38_ALID_3],
            {
                ("1", HG19_POS_1, "A", "G"): HG38_ALID_1,
                ("1", 1564620, "A", "G"): HG38_ALID_3,
            },
            reoriented=(),
        )
        monkeypatch.setattr(unknown_keys, "_stable_hash", lambda key: 99)
        monkeypatch.setattr(unknown_keys, "check_hash", lambda key: 7)
        monkeypatch.setattr(hybrid_build, "check_hash", lambda key: 7)

        _assert_hybrid_build_fails_naming_keys(
            manifest,
            tmp_path / "double-collision-dropped.opengwasdb",
            reference,
            "1:2000000:CA:TG",
            "1:3000000:C:CA",
        )

    def test_off_reference_key_declared_on_two_assemblies_is_dropped(self, tmp_path):
        """The same raw key named hg19 in one Analysis and hg38 in another names
        two different physical loci. The sorted key table must drop it rather
        than pick an assembly -- the rule the dict-based resolution applied."""
        reference = _write_reference_artifact(
            tmp_path, _hybrid_manifest(tmp_path), panel_only=True
        )
        vcf_hg19 = make_vcf(
            tmp_path, "two_asm_hg19", ["1\t1000000\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"]
        )
        vcf_hg38 = make_vcf(
            tmp_path, "two_asm_hg38", ["1\t1000000\t.\tC\tT\t.\tPASS\t.\tES:SE\t2.0:0.4\n"]
        )
        manifest = _manifest_with_source_assembly(
            tmp_path,
            [
                ("two_asm_hg19", vcf_hg19, "hg19 row", ""),
                ("two_asm_hg38", vcf_hg38, "hg38 row", "hg38"),
            ],
        )
        store = tmp_path / "two-assembly.opengwasdb"

        result = build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, store_id="s", release_id="r"
        )

        assert result.n_panel == 2
        assert result.n_off_panel == 0, "the ambiguous key must resolve to nothing"
        assert result.n_overflow == 0, "its associations must be dropped with it"
        assert validate_store(store).ok

    def test_off_reference_key_joining_an_on_reference_alid_blanks_its_provenance(
        self, tmp_path
    ):
        """An off-reference key that lifts onto an ALID Pass 1 already knew is not
        a new shared variant. Its source coordinate disagrees with the one Pass 1
        recorded, so the variant table must write no source_alid (issue #85)
        rather than misattribute one row's association to the other's variant."""
        from opengwasdb.variants.legacy_table import iter_variant_records

        # The reference names ALID_1 and ALID_2 directly as hg38 source keys, so
        # Pass 1 knows ALID_2; the panel keeps only ALID_1, which makes ALID_2 an
        # on-reference off-panel variant rather than an off-reference discovery.
        vcf_ref = make_vcf(
            tmp_path,
            "join_ref_hg38",
            [
                "1\t100000\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.2\n",
                "1\t1064620\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.0:0.2\n",
            ],
        )
        ref_manifest = _manifest_with_source_assembly(
            tmp_path, [("join_ref", vcf_ref, "Ref", "hg38")]
        )
        reference = _write_reference_artifact(tmp_path, ref_manifest)
        vcf_join = make_vcf(
            tmp_path, "join_hg19", ["1\t1000000\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"]
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("join_hg19", vcf_join, "Join", "")]
        )
        panel = tmp_path / "join-panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n", encoding="utf-8")
        store = tmp_path / "join.opengwasdb"

        result = build_hybrid_from_vcf_manifest(
            manifest, store, reference_panel=panel, variant_reference=reference,
            store_id="s", release_id="r",
        )

        assert result.n_panel == 1
        assert result.n_off_panel == 1, "ALID_2 is on-reference but off-panel"
        assert result.n_overflow == 1
        validation = validate_store(store)
        assert validation.ok, validation.errors
        rows = {r.alid: r for r in iter_variant_records(store / "variants.tsv.gz")}
        assert set(rows) == {HG38_ALID_1, HG38_ALID_2}
        assert rows[HG38_ALID_2].source_alid is None

    def test_two_off_reference_raw_keys_join_one_new_alid(self, tmp_path):
        """Two raw keys from different assemblies can name one physical variant: an
        hg19 key that lifts onto an hg38 coordinate and an hg38 key written
        directly. Both must route to the one stored variant, and their disagreeing
        origins must blank its source_alid rather than record either."""
        from opengwasdb.variants.legacy_table import iter_variant_records

        reference = _write_reference_artifact(
            tmp_path, _hybrid_manifest(tmp_path), panel_only=True
        )
        vcf_hg19 = make_vcf(
            tmp_path, "same_hg19", ["1\t1000000\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"]
        )
        vcf_hg38 = make_vcf(
            tmp_path, "same_hg38", ["1\t1064620\t.\tC\tT\t.\tPASS\t.\tES:SE\t2.0:0.4\n"]
        )
        manifest = _manifest_with_source_assembly(
            tmp_path,
            [
                ("same_hg19", vcf_hg19, "hg19 row", ""),
                ("same_hg38", vcf_hg38, "hg38 row", "hg38"),
            ],
        )
        store = tmp_path / "same.opengwasdb"

        result = build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, store_id="s", release_id="r"
        )

        assert result.n_panel == 2
        assert result.n_off_panel == 1, "both raw keys resolve onto one new variant"
        assert result.n_overflow == 2, "both Analyses' associations route to it"
        validation = validate_store(store)
        assert validation.ok, validation.errors
        rows = {r.alid: r for r in iter_variant_records(store / "variants.tsv.gz")}
        assert set(rows) == {HG38_ALID_1, HG38_ALID_2, HG38_ALID_3}
        assert rows[HG38_ALID_2].source_alid is None

    def test_two_raw_keys_in_same_analysis_that_disagree_are_both_dropped(self, tmp_path):
        """D5 (issue #357) in the fold: two raw keys of one Analysis that the
        fold resolves to one Variant Index (A:G and G:A, both A:G) and that
        disagree are both dropped and logged, where the later used to win
        (issue #223). Two SNV rows are one variant read from opposite alleles,
        so the source's declared reference does not choose between them."""
        reference = _write_reference_artifact(
            tmp_path, _hybrid_manifest(tmp_path), panel_only=True
        )
        # In a single study, row 1 is 1:500000:A:G (ES 1.0 -> z -2.0) and
        # row 2 is 1:500000:G:A (ES 2.0 -> z -4.0).
        vcf = make_vcf(
            tmp_path,
            "trait_same",
            [
                "1\t500000\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.5\n",
                "1\t500000\t.\tG\tA\t.\tPASS\t.\tES:SE\t2.0:0.5\n",
            ],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("trait_same", vcf, "Same Analysis", "hg38")]
        )
        store = tmp_path / "same_analysis.opengwasdb"

        result = build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, store_id="s", release_id="r",
            n_workers=2,
        )

        assert result.n_panel == 2
        assert result.n_overflow == 0, "neither of two disagreeing rows is stored"
        # Both raw keys resolve to one variant, which then holds no association, so
        # it leaves the axis (#257).
        assert result.n_off_panel_without_association == 1
        assert result.n_off_panel == 0

        validation = validate_store(store)
        assert validation.ok, validation.errors
        (analysis,) = record_analyses(store)
        assert analysis["dropped"] == {"duplicate_conflicting": 2}
        assert logged(admission_record_for(store), 0, "fold")[1:] == [
            ["1:500000:A:G", "duplicate_conflicting"]
        ] * 2

    @pytest.mark.parametrize("deletion_first", [True, False], ids=["deletion", "insertion"])
    def test_the_fold_resolves_an_insertion_and_a_deletion_to_two_variants(
        self, tmp_path, deletion_first
    ):
        """BMI_IRN's pair, which no reference names: GWAS-VCF declares `REF`
        the reference, so the fold resolves `G>GGGGCC` and `GGGGCC>G` to two
        ALIDs, each spelt reference first (ADR 0079), and the Overflow stores
        both rows wherever they fall."""
        reference = _write_reference_artifact(
            tmp_path, _hybrid_manifest(tmp_path), panel_only=True
        )
        rows = [
            "1\t827587\t.\tG\tGGGGCC\t.\tPASS\t.\tES:SE\t-0.00115727:0.0135908\n",
            "1\t827587\t.\tGGGGCC\tG\t.\tPASS\t.\tES:SE\t0.0226233:0.05058\n",
        ]
        vcf = make_vcf(tmp_path, "bmi_irn", rows[::-1] if deletion_first else rows)
        manifest = _manifest_with_source_assembly(
            tmp_path, [("bmi_irn", vcf, "BMI_IRN", "hg38")]
        )
        store = tmp_path / "reversed.opengwasdb"

        result = build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, store_id="s", release_id="r",
            n_workers=2,
        )

        assert (result.n_off_panel, result.n_overflow) == (2, 2)
        with query_store(store) as q:
            insertion = q.lookup(["1:827587:G:GGGGCC"], ["bmi_irn"])
            deletion = q.lookup(["1:827587:GGGGCC:G"], ["bmi_irn"])
        # Each z is signed for its reference allele, A1: the insertion's
        # effect allele `GGGGCC` is its A2, and so is the deletion's `G`.
        assert insertion["z"].tolist() == pytest.approx([0.00115727 / 0.0135908], abs=1e-3)
        assert deletion["z"].tolist() == pytest.approx([-0.0226233 / 0.05058], abs=1e-3)
        (analysis,) = record_analyses(store)
        assert analysis["dropped"] == {}
        # The fold dropped nothing, so it logged nothing.
        assert not (admission_record_for(store) / "dropped" / "0.fold.tsv.gz").exists()

    def test_manifest_records_the_variant_reference(self, tmp_path):
        manifest = _hybrid_manifest(tmp_path)
        reference = _write_reference_artifact(tmp_path, manifest)
        store = tmp_path / "provenance.opengwasdb"

        build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, store_id="s", release_id="r"
        )

        provenance = StoreManifest.load(store).provenance
        assert provenance["variant_reference"] == str(reference)
        assert provenance["builder"] == "opengwasdb.v0.1_hybrid_single_pass"


def test_hybrid_band_write_matches_serial_across_workers(tmp_path):
    """Issue #220: the Dense Component band write loads each band's columns
    across ``--n-workers``; a Hybrid Store Release (and its nested Dense
    Component) must be identical to the serial build's. A one-column chunk over
    two Analyses puts the overflow cell and the top hit in different bands."""
    vcf_a = make_vcf(
        tmp_path,
        "trait_a",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n",  # z -4.0, hit
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t0.6:0.2:0.4\n",  # z  3.0
        ],
    )
    vcf_b = make_vcf(
        tmp_path,
        "trait_b",
        [
            # |z| = 137 is beyond the int16 fixed-point plane -> overflow table.
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t68.5:0.5:0.25\n",
        ],
    )
    manifest = make_manifest(
        tmp_path, [("trait_a", vcf_a, "Trait A"), ("trait_b", vcf_b, "Trait B")]
    )
    serial = tmp_path / "serial.opengwasdb"
    parallel = tmp_path / "parallel.opengwasdb"
    for out, workers in ((serial, 1), (parallel, 2)):
        build_hybrid_from_vcf_manifest(
            manifest,
            out,
            reference_panel=_panel(tmp_path),
            store_id="s",
            release_id="r",
            n_workers=workers,
            chunk_shape=(1000, 1),
        )

    assert validate_store(parallel).ok
    rs = open_store(serial).dense_component().arrays(mode="r")
    rp = open_store(parallel).dense_component().arrays(mode="r")

    if "z_overflow_index" in rs:
        assert rs["z_overflow_index"][:].size > 0, "fixture carries no z overflow cell"
    assert_same_band_arrays(rs, rp)
    assert_same_top_hits(rs, rp, ("variant_index", "analysis_index", "z", "se"))

    ss = {r["analysis_id"]: r["eaf_scope"] for r in read_analyses(serial / "analyses.tsv").rows}
    ps = {r["analysis_id"]: r["eaf_scope"] for r in read_analyses(parallel / "analyses.tsv").rows}
    assert ss == ps


# ── Off-reference key resolution stays memory-bounded (ticket #222 review) ──


def _hg38_key_run(positions: range, column: int = 0) -> KeyRun:
    """A column run of distinct packed hg38 SNV keys."""
    keys = np.array([encode_key(f"1:{position}:A:G") for position in positions], dtype=np.uint64)
    empty = np.empty(0, dtype=np.uint64)
    return column_run(keys, empty, empty, column=column, assembly_bit=HG38)


class _LiveRuns:
    """Hand out runs one at a time, recording before each how many earlier
    ones are still alive -- i.e. retained by the code under test."""

    def __init__(self, n: int) -> None:
        self._runs = [_hg38_key_run(range(100 + i * 50, 300 + i * 50), i) for i in range(n)]
        self._alive: list[weakref.ref[np.ndarray]] = []
        self.live_counts: list[int] = []

    def next(self) -> KeyRun:
        self.live_counts.append(sum(ref() is not None for ref in self._alive))
        run = self._runs.pop(0)
        self._alive.append(weakref.ref(run.values))
        return run


def _key_prepared(spill_dir: Path, n: int) -> SimpleNamespace:
    rows = [SimpleNamespace(source_assembly="hg38") for _ in range(n)]
    return SimpleNamespace(spill_dir=spill_dir, manifest_rows=rows)


def _key_options(n_workers: int) -> SimpleNamespace:
    return SimpleNamespace(n_workers=n_workers, liftover_failure_threshold=1.0, chain_file=None)


def test_key_chunk_worker_folds_columns_one_at_a_time(tmp_path, monkeypatch):
    """A worker must not hold every column's keys before merging: at
    OGS-00011 scale a chunk is dozens of columns of tens of millions of keys."""
    live = _LiveRuns(24)
    monkeypatch.setattr(
        hybrid_build, "_column_key_run", lambda spill_dir, col, assembly: live.next()
    )
    cols = tuple(range(24))
    out = hybrid_build._summarise_key_chunk(
        (tmp_path, cols, ("hg38",) * 24, tmp_path / "keyrun.0.npz")
    )
    merged = read_run(out)
    assert len(live.live_counts) == 24, "the fixture must reach every column"
    assert merged.size == 200 + 23 * 50
    assert max(live.live_counts) <= 1, f"columns retained: {live.live_counts}"


def test_off_reference_resolution_folds_worker_results_as_they_arrive(monkeypatch):
    """Review round 1 blocker: ``list(ordered_map(...))`` retained every worker
    result in the parent before one all-at-once merge. Workers now return
    spill paths; each must be loaded only when folded, and released after."""
    live = _LiveRuns(32)

    def _fake_ordered_map(fn, items, n_workers):
        for item in items:
            yield item[-1]

    monkeypatch.setattr(hybrid_build, "ordered_map", _fake_ordered_map)
    monkeypatch.setattr(hybrid_build, "_load_key_run", lambda path: live.next())
    resolved = hybrid_build._resolve_off_reference_keys(
        _key_prepared(Path("unused"), 32), _key_options(8)
    )
    assert len(live.live_counts) == 32, "the fixture must yield one result per chunk task"
    assert resolved is not None
    assert len(resolved.keys) == 200 + 31 * 50
    assert max(live.live_counts) <= 1, f"worker results retained: {live.live_counts}"


def test_off_reference_resolution_spills_and_removes_worker_results(tmp_path, monkeypatch):
    """The worker result crosses the pool as a spill path; the parent reads it
    back to the same keys and deletes the spill once loaded."""
    run = _hg38_key_run(range(100, 400))
    monkeypatch.setattr(hybrid_build, "_column_key_run", lambda spill_dir, col, assembly: run)
    resolved = hybrid_build._resolve_off_reference_keys(
        _key_prepared(tmp_path, 1), _key_options(1)
    )
    assert resolved is not None
    np.testing.assert_array_equal(resolved.keys, run.values)
    assert list(tmp_path.iterdir()) == [], "the key-run spill must be removed once read"


def _write_unknown_spill(spill_dir: Path, col: int, raw_keys: list[str]) -> None:
    """A column's ``.unk`` spill and side file, as Pass 2 writes them."""
    encoded = encode_keys(raw_keys)
    np.savez(
        spill_dir / f"{col}.unk.npz",
        keys=encoded.values,
        hashed_index=encoded.hashed_index,
    )
    hybrid_build._write_unknown_side_file(spill_dir, col, encoded.hashed_raw)


def test_off_reference_resolution_reads_hashed_raw_keys_after_the_merge(tmp_path):
    """Runs carry no raw strings; each distinct hashed key's string is read
    back from a column that declared it, so indels still canonicalise."""
    _write_unknown_spill(tmp_path, 0, ["1:5:A:G", "1:7:CT:C"])
    _write_unknown_spill(tmp_path, 1, ["1:7:CT:C", "2:9:GA:G", "1:5:A:G"])
    resolved = hybrid_build._resolve_off_reference_keys(
        _key_prepared(tmp_path, 2), _key_options(2)
    )
    assert resolved is not None
    assert sorted(resolved.alids) == ["1:5:A:G", "1:7:CT:C", "2:9:GA:G"]
    assert not [path for path in tmp_path.iterdir() if "keyrun" in path.name]


def test_hashed_raw_read_pairs_each_value_with_its_own_raw_key(tmp_path):
    """The side file is in row order, the requested values in sorted order;
    each value must come back with its own raw key, not its neighbour's."""
    raw = ["1:9:CT:C", "1:5:GA:G", "1:7:TA:T", "1:3:CA:C"]
    _write_unknown_spill(tmp_path, 0, raw)
    values = np.array([encode_key(key) for key in raw], dtype=np.uint64)
    order = np.argsort(values)
    assert order.tolist() != list(range(len(raw))), "the fixture's file order must differ"
    wanted = np.sort(values)[1:3]
    checks = np.array(
        [check_hash(raw[index]) for index in order[1:3].tolist()], dtype=np.uint64
    )
    fetched = hybrid_build._column_hashed_raw((tmp_path, 0, wanted, checks))
    assert [encode_key(key) for key in fetched] == wanted.tolist()


def test_hashed_raw_read_refuses_a_side_file_that_no_longer_matches(tmp_path):
    """The merge verified each hashed key by its check hash; reading the raw
    key back must re-verify it rather than trust whatever the file now says."""
    _write_unknown_spill(tmp_path, 0, ["1:7:CT:C"])
    value = np.array([encode_key("1:7:CT:C")], dtype=np.uint64)
    right = np.array([check_hash("1:7:CT:C")], dtype=np.uint64)
    assert hybrid_build._column_hashed_raw((tmp_path, 0, value, right)) == ["1:7:CT:C"]
    with pytest.raises(UnknownKeyEncodingError, match="no longer matches"):
        hybrid_build._column_hashed_raw((tmp_path, 0, value, right + np.uint64(1)))



# ── rsids for a single-pass variant-reference build (issue #255) ─────────────
#
# The single-pass path equals the two-pass path by construction: when the
# reference names no rsids it runs Pass 1's own harvest -- the same
# `stream_variants` superset, the same `(rank, site)` ordering -- so a row the
# association stream never sees, or Hybrid admission rejects, still names its
# variant.

#: A fourth, off-panel site only one source observes.
HG38_ALID_4 = "1:2000000:C:T"


def _rsid_hybrid_manifest(tmp_path: Path, *, maf_threshold: str | None = None) -> Path:
    """Two hg38 sources naming rsids, disagreeing on one variant, leaving one
    blank, with two off-panel (Overflow) variants between them."""
    first = make_vcf(
        tmp_path,
        "rsid_first",
        [
            "1\t100000\trs1\tA\tG\t.\tPASS\t.\tES:SE:AF\t2.0:0.5:0.2\n",    # ALID_1 panel
            "1\t1064620\trs2\tC\tT\t.\tPASS\t.\tES:SE:AF\t1.5:0.3:0.3\n",   # ALID_2 overflow
            "1\t1564620\t.\tG\tA\t.\tPASS\t.\tES:SE:AF\t0.6:0.2:0.4\n",     # ALID_3 blank
        ],
    )
    second = make_vcf(
        tmp_path,
        "rsid_second",
        [
            "1\t100000\trsX\tA\tG\t.\tPASS\t.\tES:SE:AF\t6.0:0.5:0.25\n",   # conflict
            "1\t1564620\trs3\tG\tA\t.\tPASS\t.\tES:SE:AF\t1.2:0.3:0.995\n",
            "1\t2000000\trs4\tC\tT\t.\tPASS\t.\tES:SE:AF\t0.9:0.4:0.49\n",  # ALID_4 overflow
        ],
    )
    headers = "\tsource_assembly"
    extra = "\thg38"
    if maf_threshold is not None:
        headers += "\tmaf_threshold"
        extra += f"\t{maf_threshold}"
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd" + headers + "\n"
        f"rsid_first\t{first}\tFirst\t1000\tsd\tdeclared_standardised\t{extra}\n"
        f"rsid_second\t{second}\tSecond\t1000\tsd\tdeclared_standardised\t{extra}\n",
        encoding="utf-8",
    )
    return manifest


def _panel_file(tmp_path: Path, name: str = "panel.txt") -> Path:
    panel = tmp_path / name
    panel.write_text(f"{HG38_ALID_1}\n{HG38_ALID_3}\n", encoding="utf-8")
    return panel


def _hybrid_axis_rsids(store: Path) -> dict[str, str]:
    with gzip.open(store / "variants.tsv.gz", "rt", encoding="utf-8") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle if not line.startswith("#")]
    return {row[5]: ("" if row[6] == "." else row[6]) for row in rows}


def _build_two_and_single(
    tmp_path: Path, manifest: Path, panel: Path, *, n_workers: int = 1
) -> tuple[Path, Path]:
    """The `--reference-panel` and plain-ALID `--variant-reference` builds of
    one fixture, the pair the issues-#255 equality assertions compare."""
    two_pass = tmp_path / "two-pass.opengwasdb"
    single_pass = tmp_path / "single-pass.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest, two_pass, reference_panel=panel, store_id="s", release_id="r"
    )
    build_hybrid_from_vcf_manifest(
        manifest, single_pass, variant_reference=panel, store_id="s", release_id="r",
        n_workers=n_workers,
    )
    return two_pass, single_pass


class TestVariantReferenceRsids:
    def test_plain_alid_panel_keeps_the_same_rsids_as_the_two_pass_panel(self, tmp_path):
        """Issue #255: ``--variant-reference <plain ALID list>`` must write the
        same rsids as ``--reference-panel``, for panel and Overflow variants
        alike -- not blank the column."""
        manifest = _rsid_hybrid_manifest(tmp_path)
        panel = _panel_file(tmp_path)
        two_pass = tmp_path / "two-pass.opengwasdb"
        single_pass = tmp_path / "single-pass.opengwasdb"
        build_hybrid_from_vcf_manifest(
            manifest, two_pass, reference_panel=panel, store_id="s", release_id="r"
        )
        result = build_hybrid_from_vcf_manifest(
            manifest, single_pass, variant_reference=panel, store_id="s", release_id="r",
            n_workers=2,
        )

        expected = {
            HG38_ALID_1: "rs1",   # first source in manifest order wins
            HG38_ALID_2: "rs2",   # off-panel, only named in the Overflow
            HG38_ALID_3: "rs3",   # first source blank, the second names it
            HG38_ALID_4: "rs4",
        }
        assert _hybrid_axis_rsids(two_pass) == expected
        assert _hybrid_axis_rsids(single_pass) == expected
        assert (result.n_panel, result.n_off_panel) == (2, 2)
        assert validate_store(single_pass).ok
        assert_hybrid_stores_match(two_pass, single_pass)

    def test_named_off_reference_row_without_an_association_is_not_stored(self, tmp_path):
        """The reproduction of issue #255 round 2, which #257 settled: a named
        off-reference row with no usable association is on neither axis. The
        two-pass build sees it in Pass 1's union and drops it after Pass 2; the
        single-pass build never discovers it (owner's ruling, 27 Nov 2026)."""
        vcf = make_vcf(
            tmp_path,
            "unusable_off",
            [
                "1\t100000\trsPANEL\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",
                # Named, off-reference, and dropped from the association stream.
                "1\t2000000\trsDROPPED_OFF\tC\tT\t.\tPASS\t.\tES:SE\t1.0:0.0\n",
            ],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("unusable_off", vcf, "Unusable off", "hg38")]
        )
        panel = tmp_path / "one-panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n", encoding="utf-8")
        two_pass, single_pass = _build_two_and_single(tmp_path, manifest, panel)

        assert _hybrid_axis_rsids(two_pass) == {HG38_ALID_1: "rsPANEL"}
        assert _hybrid_axis_rsids(single_pass) == {HG38_ALID_1: "rsPANEL"}
        assert_hybrid_stores_match(two_pass, single_pass)

    def test_lowercase_on_reference_row_keeps_its_name(self, tmp_path):
        """Issue #255, round 3: the Hybrid routing case-folds, so a lowercase
        source row lands on the upper-case reference ALID. Its name must land
        there too -- the candidates are keyed with the same case-folded key
        the association routing keys with, so the rekey and the oracle see the
        keys the association uses."""
        vcf = make_vcf(
            tmp_path,
            "lower_on",
            ["1\t100000\trsLOWER\ta\tg\t.\tPASS\t.\tES:SE\t1.5:0.3\n"],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("lower_on", vcf, "Lower", "hg38")]
        )
        panel = tmp_path / "lower-panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n", encoding="utf-8")
        store = tmp_path / "lower-on.opengwasdb"
        build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=panel, store_id="s", release_id="r"
        )

        assert validate_store(store).ok
        assert _hybrid_axis_rsids(store) == {HG38_ALID_1: "rsLOWER"}
        with query_store(store) as query:
            hit = query.lookup([HG38_ALID_1], ["lower_on"])
        assert len(hit["z"]) == 1
        assert hit["z"][0] == pytest.approx(-5.0, rel=5e-3)

    def test_lowercase_off_reference_row_keeps_its_name(self, tmp_path):
        """The off-reference half of the same case-fold: the fold encodes an
        unknown key upper-cased (`routing_key`), so a lowercase source row
        becomes an Overflow variant whose name must be stored with it."""
        vcf = make_vcf(
            tmp_path,
            "lower_off",
            [
                "1\t100000\trsPANEL\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",
                "1\t2000000\trsLOWER_OFF\tc\tt\t.\tPASS\t.\tES:SE\t0.9:0.4\n",
            ],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("lower_off", vcf, "Lower off", "hg38")]
        )
        panel = tmp_path / "lower-off-panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n", encoding="utf-8")
        store = tmp_path / "lower-off.opengwasdb"
        result = build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=panel, store_id="s", release_id="r"
        )

        assert result.n_overflow == 1
        assert validate_store(store).ok
        assert _hybrid_axis_rsids(store) == {
            HG38_ALID_1: "rsPANEL",
            HG38_ALID_4: "rsLOWER_OFF",
        }

    @staticmethod
    def _errors_but_source_alid(store: Path) -> list[str]:
        result = validate_store(store)
        return [
            f.message for f in result.findings
            if f.severity.name == "ERROR" and f.rule != "variant_table.source_alid"
        ]

    def test_fold_earlier_candidate_beats_a_later_reference_one(self, tmp_path):
        """Issue #255, round 3: the global `(rank, site)` order decides, even
        when the two candidates reach one ALID through different routes. An
        earlier hg19 row lifts to the off-panel ALID through the fold and a
        later hg38 row reaches the same ALID through the (blank-rsid) reference;
        the two-pass build writes the earlier name, so the single-pass build
        must too -- one combined routing, one rekey, one oracle."""
        early = make_vcf(
            tmp_path,
            "early_hg19",
            ["1\t1000000\trsEARLY\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"],
        )
        late = make_vcf(
            tmp_path,
            "late_hg38",
            ["1\t1064620\trsLATE\tC\tT\t.\tPASS\t.\tES:SE\t1.2:0.3\n"],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path,
            [("early", early, "Early", "hg19"), ("late", late, "Late", "hg38")],
        )
        panel = tmp_path / "prec-panel.txt"
        panel.write_text("1:1064619:A:G\n", encoding="utf-8")
        reference = tmp_path / "prec-axis.variant-ref.tsv.gz"
        from opengwasdb.variants.reference import write_variant_reference

        write_variant_reference(
            reference,
            ["1:1064619:A:G", "1:1064620:C:T"],
            {("1", 1064620, "C", "T"): "1:1064620:C:T"},
            reoriented=(),
        )
        two_pass = tmp_path / "prec-two.opengwasdb"
        single_pass = tmp_path / "prec-one.opengwasdb"
        build_hybrid_from_vcf_manifest(
            manifest, two_pass, reference_panel=panel, store_id="s", release_id="r"
        )
        build_hybrid_from_vcf_manifest(
            manifest, single_pass, variant_reference=reference, reference_panel=panel,
            store_id="s", release_id="r",
        )

        assert _hybrid_axis_rsids(two_pass)["1:1064620:C:T"] == "rsEARLY"
        assert _hybrid_axis_rsids(single_pass)["1:1064620:C:T"] == "rsEARLY"
        # Apart from `variant_table.source_alid`: every variant here is seen from both
        # assemblies, so the routing blanks each one's `source_alid` by design (#85,
        # `routing/route.py` `source_alids`), and the rule fails a table with none. A real
        # mixed release always has rows that only one assembly saw.
        assert not self._errors_but_source_alid(two_pass)
        assert not self._errors_but_source_alid(single_pass)

    @pytest.mark.parametrize(
        ("hg38_alleles", "hg19_alleles"),
        [(("C", "T"), ("C", "T")), (("c", "t"), ("C", "T")), (("C", "T"), ("c", "t"))],
        ids=["same-tuple", "hg38-lower", "hg19-lower"],
    )
    def test_cross_assembly_tuple_is_not_named_from_the_other_locus(
        self, tmp_path, hg38_alleles, hg19_alleles
    ):
        """Issue #255, round 4: an identity declared under both assemblies is two
        physical loci, and the two-pass build drops it from both. The harvest's
        candidates must drop it too, or an hg38 row's name lands on the ALID the
        hg19 row's association was lifted to. Alleles are upper-cased before
        identity (issue #360), so a pair whose case differs is that identity
        too, and is dropped alike rather than refused."""
        (ref38, alt38), (ref19, alt19) = hg38_alleles, hg19_alleles
        hg38 = make_vcf(
            tmp_path,
            "hg38_named",
            [
                "1\t100000\trsPANEL\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",
                # hg38 1:1000000 C/T is named but has no usable association.
                f"1\t1000000\trsHG38_LOCUS\t{ref38}\t{alt38}\t.\tPASS\t.\tES:SE\t1.0:0\n",
            ],
        )
        hg19 = make_vcf(
            tmp_path,
            "hg19_unnamed",
            # The same identity, lifted to a different locus and unnamed.
            [f"1\t1000000\t.\t{ref19}\t{alt19}\t.\tPASS\t.\tES:SE\t1.5:0.3\n"],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("a38", hg38, "A hg38", "hg38"), ("b19", hg19, "B hg19", "hg19")]
        )
        panel = tmp_path / "cross-panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n", encoding="utf-8")
        two_pass = tmp_path / "cross-two.opengwasdb"
        single_pass = tmp_path / "cross-one.opengwasdb"
        build_hybrid_from_vcf_manifest(
            manifest, two_pass, reference_panel=panel, store_id="s", release_id="r"
        )
        build_hybrid_from_vcf_manifest(
            manifest, single_pass, variant_reference=panel, store_id="s", release_id="r"
        )

        assert "rsHG38_LOCUS" not in _hybrid_axis_rsids(two_pass).values()
        assert "rsHG38_LOCUS" not in _hybrid_axis_rsids(single_pass).values()
        # The hg19 row's association is stored, but unnamed -- never the other
        # locus's name.
        assert _hybrid_axis_rsids(single_pass).get("1:1064620:C:T", "") == ""
        assert validate_store(two_pass).ok
        assert validate_store(single_pass).ok

    @pytest.mark.parametrize("assembly", ["hg38", "hg19"], ids=["reference", "fold"])
    def test_mixed_case_conflicting_names(self, tmp_path, assembly):
        """Two raw sites spelt in different case are one variant (issue #360),
        and both harvests compare the names a routing key's spellings carry
        (issue #379): under `refuse` the two-pass and the single-pass build
        refuse them, on the reference path (hg38) and the fold path (hg19)
        alike, rather than silently keep one (issue #255, round 4). Under
        `drop` the two-pass build stores both associations on the variant and
        names it nothing."""
        first = make_vcf(
            tmp_path, "first", ["1\t1000000\trsUPPER\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"]
        )
        second = make_vcf(
            tmp_path, "second", ["1\t1000000\trslower\tc\tt\t.\tPASS\t.\tES:SE\t0.9:0.3\n"]
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("first", first, "First", assembly), ("second", second, "Second", assembly)]
        )
        panel = tmp_path / "case-panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n", encoding="utf-8")

        for axis in ("reference_panel", "variant_reference"):
            with pytest.raises(ValueError, match="case.?fold"):
                build_hybrid_from_vcf_manifest(
                    manifest, tmp_path / f"case-{axis}.opengwasdb", store_id="s",
                    release_id="r", **{axis: panel},
                )
        two_pass = tmp_path / "case.opengwasdb"
        build_hybrid_from_vcf_manifest(
            manifest, two_pass, reference_panel=panel, store_id="s", release_id="r",
            on_rsid_conflict="drop",
        )
        alid = "1:1000000:C:T" if assembly == "hg38" else HG38_ALID_2
        assert _hybrid_axis_rsids(two_pass)[alid] == ""
        with query_store(two_pass) as query:
            assert len(query.lookup([alid], ["first", "second"])["z"]) == 2

    def _named_reference_fixture(self, tmp_path):
        """The #255 round-4 reviewer's fixture: an artifact naming only
        ``1:100000:A:G -> rsPANEL``, the name the source gives it, over a source that
        also names a reference row the artifact leaves unnamed and an Overflow row."""
        vcf = make_vcf(
            tmp_path,
            "named",
            [
                "1\t100000\trsPANEL\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",
                "1\t1564620\trsUNNAMED_REF\tA\tG\t.\tPASS\t.\tES:SE\t0.7:0.2\n",
                "1\t2000000\trsOFF\tC\tT\t.\tPASS\t.\tES:SE\t0.9:0.4\n",
            ],
        )
        manifest = _manifest_with_source_assembly(tmp_path, [("named", vcf, "Named", "hg38")])
        panel = tmp_path / "named-panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n{HG38_ALID_3}\n", encoding="utf-8")
        reference = tmp_path / "named.variant-ref.tsv.gz"
        write_hg38_artifact(reference, [HG38_ALID_1, HG38_ALID_3], {HG38_ALID_1: "rsPANEL"})
        assert read_variant_reference(reference).rsid_by_alid == {HG38_ALID_1: "rsPANEL"}, (
            "fixture: the reference names one of its two rows"
        )
        return manifest, panel, reference

    def test_named_reference_fills_the_rows_it_leaves_unnamed(self, tmp_path, caplog):
        """Issue #258 (Fill): a reference that names some rsids no longer leaves the
        rest blank. The harvest still runs and names the reference's own unnamed row
        and the fold-discovered Overflow row, as the two-pass build does."""
        import logging

        manifest, panel, reference = self._named_reference_fixture(tmp_path)
        two_pass = tmp_path / "named-two.opengwasdb"
        single_pass = tmp_path / "named-one.opengwasdb"
        build_hybrid_from_vcf_manifest(
            manifest, two_pass, reference_panel=panel, store_id="s", release_id="r"
        )
        with caplog.at_level(logging.WARNING):
            result = build_hybrid_from_vcf_manifest(
                manifest, single_pass, variant_reference=reference, reference_panel=panel,
                store_id="s", release_id="r",
            )

        expected = {HG38_ALID_1: "rsPANEL", HG38_ALID_3: "rsUNNAMED_REF", HG38_ALID_4: "rsOFF"}
        assert _hybrid_axis_rsids(two_pass) == expected
        assert _hybrid_axis_rsids(single_pass) == expected
        assert result.n_overflow == 1
        assert validate_store(single_pass).ok
        assert "stored with no rsid" not in caplog.text

    def test_a_lost_filled_name_fails_the_build(self, tmp_path, monkeypatch):
        """The value oracle covers a named reference's fill: a rekey that loses the
        name it fills for the reference's own unnamed row fails the build (#258)."""
        from opengwasdb.variants.routing import names

        manifest, panel, reference = self._named_reference_fixture(tmp_path)
        real_rekey = names._rekey_rsids_to_alids
        dropped: list[str] = []

        def _drop_the_filled_entry(source_lookup, rsid_by_site):
            rekeyed = real_rekey(source_lookup, rsid_by_site)
            if rekeyed.pop(HG38_ALID_3, None) is not None:
                dropped.append(HG38_ALID_3)
            return rekeyed

        monkeypatch.setattr(names, "_rekey_rsids_to_alids", _drop_the_filled_entry)
        with pytest.raises(ValueError, match="disagrees with the routed harvest"):
            build_hybrid_from_vcf_manifest(
                manifest, tmp_path / "lost.opengwasdb", variant_reference=reference,
                reference_panel=panel, store_id="s", release_id="r",
            )
        assert dropped, "the fault never reached the filled name"

    def test_admission_rejected_row_still_names_its_variant(self, tmp_path):
        """Hybrid admission (a MAF threshold here) runs inside Pass 2, after the
        reader. A row it drops still names its variant, so the harvest -- taken
        from the variant stream -- keeps the identifier the two-pass build
        keeps."""
        manifest = _rsid_hybrid_manifest(tmp_path, maf_threshold="0.02")
        panel = _panel_file(tmp_path)
        two_pass, single_pass = _build_two_and_single(tmp_path, manifest, panel)

        # Asserted meaningful first: the 0.02 MAF threshold really drops the
        # second source's EAF 0.995 row (MAF 0.005) for panel variant ALID_3 --
        # yet the variant keeps the name that row's source gave it.
        stats = json.loads((single_pass / "manifest.json").read_text())["provenance"]
        assert sum(
            entry["associations_below_threshold"] for entry in stats["maf"]["analyses"]
        ) > 0
        assert _hybrid_axis_rsids(single_pass) == _hybrid_axis_rsids(two_pass)
        assert "" not in _hybrid_axis_rsids(single_pass).values()

    def test_off_reference_partial_loss_fails_the_build(self, tmp_path, monkeypatch):
        """The rule cannot miss an Overflow-only loss: the oracle walks every
        routed candidate, off-reference ones included, so a rekey that drops
        just an off-reference ALID fails the build."""
        from opengwasdb.variants.routing import names

        manifest = _rsid_hybrid_manifest(tmp_path)
        panel = _panel_file(tmp_path)
        real_rekey = names._rekey_rsids_to_alids
        dropped: list[str] = []

        def _drop_the_overflow_entry(source_lookup, rsid_by_site):
            rekeyed = real_rekey(source_lookup, rsid_by_site)
            # An off-panel (Overflow) variant's name, present only once the fold
            # has routed it.
            if rekeyed.pop(HG38_ALID_2, None) is not None:
                dropped.append(HG38_ALID_2)
            return rekeyed

        monkeypatch.setattr(names, "_rekey_rsids_to_alids", _drop_the_overflow_entry)
        with pytest.raises(ValueError, match="disagrees with the routed harvest"):
            build_hybrid_from_vcf_manifest(
                manifest, tmp_path / "lost.opengwasdb", variant_reference=panel,
                store_id="s", release_id="r",
            )
        assert dropped == [HG38_ALID_2], "the fault never reached the Overflow name"

    def test_written_shared_table_disagreeing_with_the_map_fails_the_build(
        self, tmp_path, monkeypatch
    ):
        """The read-back rule: writing the root table from a map that is not the
        resolved one fails before publication, on the bytes."""
        manifest = _rsid_hybrid_manifest(tmp_path)
        panel = _panel_file(tmp_path)
        real_write = hybrid_build.write_variant_table

        def _blank_rsids(store_path, alids, hg38_to_source, rsid_by_alid, **kwargs):
            real_write(store_path, alids, hg38_to_source, {}, **kwargs)

        monkeypatch.setattr(hybrid_build, "write_variant_table", _blank_rsids)
        with pytest.raises(ValueError, match="carries rsid"):
            build_hybrid_from_vcf_manifest(
                manifest, tmp_path / "blanked.opengwasdb", variant_reference=panel,
                store_id="s", release_id="r",
            )

    def test_the_references_names_win_over_the_sources(self, tmp_path, caplog):
        """A reference carrying its own rsids still has the sources harvested (#258),
        and where it names a variant its name is stored, whatever the sources call it.
        The build counts the variants the two name differently."""
        import logging

        from opengwasdb.variants.reference import write_variant_reference

        first = make_vcf(
            tmp_path, "named",
            ["1\t100000\trsSOURCE\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("named", first, "Named", "hg38")]
        )
        reference = tmp_path / "named.variant-ref.tsv.gz"
        write_variant_reference(
            reference,
            [HG38_ALID_1],
            {("1", 100000, "A", "G"): HG38_ALID_1},
            {HG38_ALID_1: "rsCURATED"},
            reoriented=(),
        )
        store = tmp_path / "named.opengwasdb"
        with caplog.at_level(logging.INFO):
            build_hybrid_from_vcf_manifest(
                manifest, store, variant_reference=reference, store_id="s", release_id="r"
            )

        assert _hybrid_axis_rsids(store) == {HG38_ALID_1: "rsCURATED"}
        assert "Pass 1 harvest resolved" in caplog.text
        assert "1 variant(s) the Variant Reference names differently" in caplog.text

    def test_sources_with_no_rsids_still_build(self, tmp_path):
        """The rule cannot fire falsely: a source that names no rsids builds a
        valid store whose table has none."""
        vcf = make_vcf(
            tmp_path,
            "unnamed",
            ["1\t100000\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("unnamed", vcf, "Unnamed", "hg38")]
        )
        panel = tmp_path / "unnamed-panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n", encoding="utf-8")
        store = tmp_path / "unnamed.opengwasdb"
        build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=panel, store_id="s", release_id="r"
        )
        assert validate_store(store).ok
        assert set(_hybrid_axis_rsids(store).values()) == {""}


# ── The lift's strand, and the statistics it re-orients (issue #284) ─────────
#
# As in test_dense_vcf_build.py: the fixture chain mirrors chr2 and leaves chr3
# alone, and `liftover_fixtures.STRAND_ROWS` states what each row must store.
# The panel is parameterised so that each *swapping* row -- the reverse
# non-palindromic and the reverse palindromic variant -- is routed through the
# Overflow in one case and through the Dense Component in another: a panel that
# holds both leaves only the forward, non-swapping row off-panel, and a correction
# applied after the on/off-panel split would then go untested.

_HYBRID_STRAND_CASES = [
    # (case, panel ALIDs, rows expected in the Ragged Overflow)
    ("both_reverse_rows_on_panel", ["2:999001:C:T", "2:998001:A:T"], ["forward"]),
    ("non_palindromic_in_overflow", ["2:998001:A:T"], ["reverse", "forward"]),
    ("palindromic_in_overflow", ["2:999001:C:T"], ["reverse_palindromic", "forward"]),
]


def _components_by_alid(store_path: Path) -> dict[str, str]:
    """Which component each Store variant is stored in: `dense` or `overflow`.

    On-panel is the Dense Component's own axis (`dense/dense_to_shared.npy`
    names the shared index of every dense row); everything else that carries
    associations is in the Ragged Overflow's cell-keyed variant indices.
    """
    with query_store(store_path) as query:
        alid_by_shared = {index: v["alid"] for index, v in query.variants_table().items()}
    dense_shared = {int(index) for index in np.load(store_path / "dense" / "dense_to_shared.npy")}
    overflow = open_store(store_path).arrays(mode="r")["ragged"]
    overflow_shared = {int(index) for index in np.unique(overflow["variant_index"][:])}
    return {
        alid: ("dense" if index in dense_shared else "overflow")
        for index, alid in alid_by_shared.items()
        if index in dense_shared or index in overflow_shared
    }


@pytest.mark.parametrize(
    ("case", "panel_alids", "overflow_rows"),
    _HYBRID_STRAND_CASES,
    ids=[case for case, _panel, _overflow in _HYBRID_STRAND_CASES],
)
def test_hybrid_build_reorients_statistics_a_reverse_strand_lift_renames(
    tmp_path, case, panel_alids, overflow_rows
):
    """issue #284: both components must sign a lifted variant's statistics
    against the alleles the lift stored, not the ones the source reported.

    The routing is asserted first, so the case that puts a swapping row in the
    Overflow is shown to do so before anything is claimed about its statistics.
    """
    from residual_fixtures import write_gwas_vcf_with_eaf

    vcf = write_gwas_vcf_with_eaf(tmp_path / "strand.vcf", strand_vcf_rows())
    manifest = make_manifest(tmp_path, [("trait", vcf, "Trait")])
    panel = tmp_path / "panel.txt"
    panel.write_text("".join(f"{alid}\n" for alid in panel_alids), encoding="utf-8")
    store_path = tmp_path / f"store-{case}.opengwasdb"

    build_hybrid_from_vcf_manifest(
        manifest, store_path, reference_panel=panel,
        store_id="hybrid-strand", release_id="v1",
        chain_file=write_two_strand_chain(tmp_path / "hg19ToHg38.chain"),
    )

    assert {name for name, *_rest in STRAND_ROWS if name in overflow_rows} == set(
        overflow_rows
    ), "the case must name rows the fixture actually has"
    components = _components_by_alid(store_path)
    for name, _chrom, _pos, _ref, _alt, alid, _z, _eaf in STRAND_ROWS:
        expected = "overflow" if name in overflow_rows else "dense"
        assert components.get(alid) == expected, (
            f"{case}: {name} ({alid}) routed to {components.get(alid)}, expected {expected}"
        )

    with query_store(store_path) as query:
        assert_strand_statistics(query, "trait")


def test_single_pass_build_from_an_extracted_artifact_reorients_as_two_pass(tmp_path):
    """issue #354: an artifact extracted over a reverse-strand lift records the
    keys it re-oriented, so a Hybrid build routed by it stores each strand row
    under the two-pass ALID with the two-pass sign. Every row is on the
    reference, so none reaches the fold's lift."""
    from extraction_fixtures import extract_from_manifest
    from residual_fixtures import write_gwas_vcf_with_eaf

    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    vcf = write_gwas_vcf_with_eaf(tmp_path / "strand.vcf", strand_vcf_rows())
    manifest = make_manifest(tmp_path, [("trait", vcf, "Trait")])
    artifact = tmp_path / "strand.variant-ref.tsv.gz"
    extract_from_manifest(manifest, artifact, chain_file=chain)
    store_path = tmp_path / "store.opengwasdb"

    build_hybrid_from_vcf_manifest(
        manifest, store_path, variant_reference=artifact,
        store_id="hybrid-strand-artifact", release_id="v1", chain_file=chain,
    )

    assert set(_components_by_alid(store_path).values()) == {"dense"}
    with query_store(store_path) as query:
        assert_strand_statistics(query, "trait")


def test_single_pass_off_reference_lift_refuses_to_store_unoriented_statistics(tmp_path):
    """issue #284: a single-pass build's off-reference variants are lifted during
    the fold, which carries no orientation, so a reverse-strand row there would be
    stored under the projected alleles carrying the source's sign. Until the fold
    carries the lift's orientation, that build must fail rather than publish it.

    The reference is an artifact that routes only the forward variant, so both chr2
    rows -- the reverse-strand pair -- are off-reference and reach the fold's lift. (A
    plain list routes every hg19 row by Pass 1's lift, which orients it: issue #260.)"""
    from residual_fixtures import write_gwas_vcf_with_eaf

    from opengwasdb.layouts.hybrid.key_table import UnorientedOffReferenceLiftError
    from opengwasdb.variants.reference import write_variant_reference

    vcf = write_gwas_vcf_with_eaf(tmp_path / "strand.vcf", strand_vcf_rows())
    manifest = make_manifest(tmp_path, [("trait", vcf, "Trait")])
    reference = tmp_path / "axis.variant-ref.tsv.gz"
    write_variant_reference(
        reference, ["3:1000:A:G"], {("3", 1_000, "G", "A"): "3:1000:A:G"}, {"3:1000:A:G": "rs3"},
        reoriented=(),
    )
    store_path = tmp_path / "store.opengwasdb"

    with pytest.raises(UnorientedOffReferenceLiftError, match="2:1000:G:A"):
        build_hybrid_from_vcf_manifest(
            manifest, store_path, variant_reference=reference,
            store_id="hybrid-strand-single", release_id="v1",
            chain_file=write_two_strand_chain(tmp_path / "hg19ToHg38.chain"),
        )

    assert not store_path.exists(), "a failed build must not leave a release behind"


def test_a_two_pass_build_refuses_an_off_reference_spill(tmp_path, monkeypatch):
    """D6 (issue #357): a two-pass axis is the sources' whole union, so Pass 2
    drops and logs an unmatched row and nothing folds a `.unk` spill. One that
    appears all the same is refused, where it used to be deleted unread."""
    real_spill = hybrid_build._off_reference_spill

    def _spill_a_row(unmatched, gate):
        spill = real_spill(unmatched, gate)
        assert not len(spill[0]), "a two-pass Pass 2 spills nothing of its own"
        one = np.ones(1, dtype=np.float32)
        keys = encode_keys(["1:5:A:G"])
        return keys.values, one, one, one, keys.hashed_index, []

    monkeypatch.setattr(hybrid_build, "_off_reference_spill", _spill_a_row)
    with pytest.raises(RuntimeError, match=r"two-pass Hybrid build found \d+ off-reference"):
        build_hybrid_from_vcf_manifest(
            _hybrid_manifest(tmp_path), tmp_path / "store.opengwasdb",
            reference_panel=_panel(tmp_path), store_id="s", release_id="r",
        )


def test_a_hybrid_spilled_column_whose_arrays_are_not_parallel_is_refused_and_writes_nothing(
    tmp_path,
) -> None:
    """The Hybrid's spill is its Dense VCF twin's: one cell per entry in each
    spill it writes, or the band-write phase reads a column the source never
    had (issue #392)."""
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    empty_f32 = np.empty(0, dtype=np.float32)
    empty_i64 = np.empty(0, dtype=np.int64)
    dense = (
        np.arange(3, dtype=np.int64),
        np.ones(3, dtype=np.float32),
        np.full(2, 0.1, dtype=np.float32),
        np.full(3, 0.3, dtype=np.float32),
    )
    overflow = (empty_i64, empty_f32, empty_f32, empty_f32)
    off_reference = (np.empty(0, dtype=np.uint64), empty_f32, empty_f32, empty_f32, empty_i64, [])
    with pytest.raises(
        ValueError,
        match=r"hybrid spill, analysis_index 0: rows of length 3, z of length 3, "
        r"se of length 2 and eaf of length 3 must be parallel",
    ):
        hybrid_build._spill_hybrid_column(spill_dir, 0, dense, overflow, off_reference)
    assert list(spill_dir.iterdir()) == []


def test_pass_2_hands_back_freed_memory_after_each_analysis(tmp_path, monkeypatch):
    """Issue #451: a Pass 2 worker lives for the whole pass, and kept the
    high-water of every Analysis it had routed until it gave back what each
    freed. A single-pass build, as OGS-00011's is; serial, so the routing runs
    here and the count is this process's."""
    calls: list[int] = []
    monkeypatch.setattr(hybrid_build, "release_freed_heap", lambda: calls.append(1))
    manifest = _rsid_hybrid_manifest(tmp_path)
    build_hybrid_from_vcf_manifest(
        manifest, tmp_path / "store.opengwasdb", variant_reference=_panel_file(tmp_path),
        store_id="s", release_id="r", n_workers=1,
    )

    assert len(calls) == 2, "one hand-back for each of the two Analyses routed"
