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
from types import SimpleNamespace

import numpy as np
import pytest
from admission_helpers import record_analyses
from extraction_fixtures import write_hg38_artifact
from liftover_fixtures import (
    assert_strand_statistics,
    strand_vcf_rows,
    write_two_strand_chain,
)
from unknown_key_oracle import encode_keys

from opengwasdb.admission import admission_record_for
from opengwasdb.layouts.hybrid import build as hybrid_build
from opengwasdb.layouts.hybrid.build import build_hybrid_from_vcf_manifest
from opengwasdb.layouts.hybrid.key_runs import HG38, KeyRun, column_run
from opengwasdb.layouts.hybrid.unknown_keys import (
    UnknownKeyEncodingError,
    check_hash,
    encode_key,
)
from opengwasdb.query import query_store
from opengwasdb.store.arrays import compressor, create_array
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import UnknownAnalysisError, read_analyses
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.store_reader.manifest import StoreManifest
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



@pytest.fixture(scope="module")
def _hybrid_store_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The module's Hybrid release, built across two workers: read it, never write it."""
    seed_path = tmp_path_factory.mktemp("hybrid-store")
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
    store_path = seed_path / "store.opengwasdb"
    build_hybrid_from_vcf_manifest(
        manifest,
        store_path,
        reference_panel=_panel(seed_path),
        store_id="hybrid-test",
        release_id="v1",
        n_workers=2,
    )
    return store_path



@pytest.fixture
def hybrid_store(tmp_path: Path, _hybrid_store_seed: Path) -> Path:
    """Give each test an isolated copy of an expensive, immutable seed store."""
    store_path = tmp_path / _hybrid_store_seed.name
    shutil.copytree(_hybrid_store_seed, store_path)
    return store_path



def test_the_hybrid_release_round_trips(_hybrid_store_seed):
    """The 0.3-series Hybrid build (its root stamped 0.3.1, #522), read back: its
    envelope, the disjoint partition, each query shape across both components, the
    Top-Hit Counts and the analyses table, and a passing validation."""
    store = _hybrid_store_seed
    manifest = StoreManifest.load(store)
    assert manifest.primary_layout.value == "hybrid"
    # `gwas` is the only coverage a Hybrid release can carry (issue #298): its
    # missing cells already mean "not observed", which completion imputes.
    assert manifest.association_coverage.value == "gwas"
    assert StoreManifest.load(store / "dense").association_coverage.value == "gwas"
    for entry in ("manifest.json", "variants.tsv.gz", "dense/data.zarr", "data.zarr/ragged",
                  "dense/dense_to_shared.npy"):
        assert (store / entry).exists(), entry
    assert manifest.provenance["hybrid"]["n_panel"] == 2
    assert manifest.provenance["hybrid"]["n_off_panel"] == 1
    assert manifest.provenance["n_variants"] == 3
    # 2 panel variants x 2 analyses: the off-panel variant is not a dense row.
    assert open_store(store).dense_component().arrays(mode="r")["z"].shape == (2, 2)

    q = query_store(store)
    variants = q.variants_table()
    off_shared = next(k for k, v in variants.items() if v["alid"] == HG38_ALID_2)
    assert off_shared not in np.load(store / "dense" / "dense_to_shared.npy").tolist()
    on_panel = q.lookup([HG38_ALID_1], ["trait_a"])
    assert on_panel["z"].tolist() == pytest.approx([-4.0], rel=5e-3)
    assert on_panel["association_status"].tolist() == ["observed"]
    assert q.lookup([HG38_ALID_2], ["trait_a"])["z"].tolist() == pytest.approx([-5.0], rel=5e-3)
    # Only trait_a observed the off-panel variant.
    assert q.phewas(HG38_ALID_2)["z"].tolist() == pytest.approx([-5.0], rel=5e-3)
    # trait_a: 2 dense (ALID_1, ALID_3) + 1 overflow (ALID_2).
    assert sorted(np.round(q.analysis("trait_a")["z"], 1).tolist()) == [-5.0, -4.0, 3.0]
    ranged = q.range_phewas("1", 1, 2_000_000)
    assert {variants[int(vi)]["alid"] for vi in ranged["variant_index"]} >= {
        HG38_ALID_1, HG38_ALID_2, HG38_ALID_3
    }
    hits = q.top_hits(threshold=5e-4)
    # The off-panel overflow hit (z=-5.0) appears alongside the dense hits, in order.
    assert HG38_ALID_2 in {variants[int(vi)]["alid"] for vi in hits["variant_index"]}
    pairs = list(zip(hits["analysis_index"], hits["variant_index"], strict=True))
    assert pairs == sorted(pairs)
    selected = q.top_hits(analysis_id="trait_a", threshold=5e-4)
    assert len(selected["z"]) == 2  # one Dense hit and one overflow hit
    # an Analysis the release does not hold is refused, not answered with nothing (#483)
    with pytest.raises(UnknownAnalysisError, match="GCST-no-such"):
        q.top_hits(analysis_id="GCST-no-such", threshold=5e-4)
    q.close()

    # ADR 0034/issue #68: the one analyses.tsv, the shared one, carries the
    # unified schema; from 0.3.0 the Dense Component carries none (#472).
    assert not (store / "dense" / "analyses.tsv").exists()
    table = read_analyses(store / "analyses.tsv")
    assert "phenotype_id" not in table.fieldnames
    assert "phenotype_label" not in table.fieldnames
    rows = {r["analysis_id"]: r for r in table.rows}
    assert rows["trait_a"]["analysis_label"] == "Trait A"
    # Top-Hit Counts sum the components. trait_a: z=-4.0 (dense), -5.0 (overflow),
    # 3.0 (dense); trait_b: z=-12.0 and 4.0 (dense). At 5e-8 z_critical is 5.45,
    # at 5e-6 4.56 and at 5e-4 3.48.
    counts = {
        a: tuple(rows[a][f"n_hits_{t}"] for t in ("5e8", "5e6", "5e4"))
        for a in ("trait_a", "trait_b")
    }
    assert counts == {"trait_a": ("0", "1", "2"), "trait_b": ("1", "1", "2")}

    result = validate_store(store)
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
    assert len(vi) > 0, "fixture: the overflow holds an association to corrupt"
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



class TestVariantReference:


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


    def test_the_fold_resolves_an_insertion_and_a_deletion_to_two_variants(self, tmp_path):
        """BMI_IRN's pair, which no reference names: GWAS-VCF declares `REF`
        the reference, so the fold resolves `G>GGGGCC` and `GGGGCC>G` to two
        ALIDs, each spelt reference first (ADR 0079), and the Overflow stores
        both rows, the deletion read first: neither's statistics land under the
        other's ALID (#382)."""
        reference = _write_reference_artifact(
            tmp_path, _hybrid_manifest(tmp_path), panel_only=True
        )
        rows = [
            "1\t827587\t.\tG\tGGGGCC\t.\tPASS\t.\tES:SE\t-0.00115727:0.0135908\n",
            "1\t827587\t.\tGGGGCC\tG\t.\tPASS\t.\tES:SE\t0.0226233:0.05058\n",
        ]
        vcf = make_vcf(tmp_path, "bmi_irn", rows[::-1])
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



def test_hashed_raw_read_refuses_a_side_file_that_no_longer_matches(tmp_path):
    """The merge verified each hashed key by its check hash; reading the raw
    key back must re-verify it rather than trust whatever the file now says."""
    _write_unknown_spill(tmp_path, 0, ["1:7:CT:C"])
    value = np.array([encode_key("1:7:CT:C")], dtype=np.uint64)
    right = np.array([check_hash("1:7:CT:C")], dtype=np.uint64)
    assert hybrid_build._column_hashed_raw((tmp_path, 0, value, right)) == ["1:7:CT:C"]
    with pytest.raises(UnknownKeyEncodingError, match="no longer matches"):
        hybrid_build._column_hashed_raw((tmp_path, 0, value, right + np.uint64(1)))



#: A fourth, off-panel site only one source observes.
HG38_ALID_4 = "1:2000000:C:T"



def _hybrid_axis_rsids(store: Path) -> dict[str, str]:
    with gzip.open(store / "variants.tsv.gz", "rt", encoding="utf-8") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle if not line.startswith("#")]
    return {row[5]: ("" if row[6] == "." else row[6]) for row in rows}



class TestVariantReferenceRsids:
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

    def test_cross_assembly_tuple_is_not_named_from_the_other_locus(self, tmp_path):
        """Issue #255, round 4: an identity declared under both assemblies is two
        physical loci, and the two-pass build drops it from both. The harvest's
        candidates must drop it too, or an hg38 row's name lands on the ALID the
        hg19 row's association was lifted to. Alleles are upper-cased before
        identity (issue #360), so a pair whose case differs is that identity
        too, and is dropped alike rather than refused."""
        (ref38, alt38), (ref19, alt19) = ("C", "T"), ("c", "t")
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
            [
                f"1\t1000000\t.\t{ref19}\t{alt19}\t.\tPASS\t.\tES:SE\t1.5:0.3\n",
                # On the panel once lifted, so the Dense-only build stores the Analysis.
                f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE\t0.6:0.2\n",
            ],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("a38", hg38, "A hg38", "hg38"), ("b19", hg19, "B hg19", "hg19")]
        )
        panel = tmp_path / "cross-panel.txt"
        panel.write_text(f"{HG38_ALID_1}\n{HG38_ALID_3}\n", encoding="utf-8")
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
        return keys.values, one, one, one, keys.hashed_index, [], None

    monkeypatch.setattr(hybrid_build, "_off_reference_spill", _spill_a_row)
    with pytest.raises(RuntimeError, match=r"two-pass Hybrid build found \d+ off-reference"):
        build_hybrid_from_vcf_manifest(
            _hybrid_manifest(tmp_path), tmp_path / "store.opengwasdb",
            reference_panel=_panel(tmp_path), store_id="s", release_id="r",
        )
