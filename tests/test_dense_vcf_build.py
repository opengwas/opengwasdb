"""End-to-end tests for the two-pass VCF dense build pipeline.

All fixtures use synthetic GWAS-VCF files written to tmp_path.
Real pyliftover is used with known hg19 positions that map successfully to hg38.

Known positions:
  hg19 1:100000  → hg38 1:100000   (REF=A, ALT=G → ALID 1:100000:A:G, flip=True  → z=-z)
  hg19 1:1000000 → hg38 1:1064620  (REF=C, ALT=T → ALID 1:1064620:C:T, flip=True  → z=-z)
  hg19 1:1500000 → hg38 1:1564620  (REF=G, ALT=A → ALID 1:1564620:A:G, flip=False → z unchanged)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from cli_output import normalize_cli_output
from query_assertions import decoded_se
from residual_fixtures import (
    MAF_VCF_FREQUENCIES,
    maf_vcf_rows,
    write_gwas_vcf_with_eaf,
    write_hg38_manifest,
)

from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.model.analyses import read_analysis_records
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.plan import SE_EXCEPTION, SE_MISSING
from opengwasdb.store_reader.encoding.planes import DenseSePlane
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation import validate_store
from opengwasdb.variants.axis import VariantAxis
from opengwasdb.variants.reference import read_variant_reference, write_variant_reference
from tests.dbsnp_writer_fixtures import genome as genome

# hg19 positions used in fixtures and their expected hg38 positions
HG19_POS_1 = 100_000   # → hg38 100000  REF=A ALT=G  (ALT>REF → flip, stored z = -z)
HG19_POS_2 = 1_000_000  # → hg38 1064620 REF=C ALT=T  (ALT>REF → flip, stored z = -z)
HG19_POS_3 = 1_500_000  # → hg38 1564620 REF=G ALT=A  (ALT<REF → no flip)

HG38_ALID_1 = "1:100000:A:G"


def _vcf_header(study_type: str = "Continuous") -> str:
    return (
        "##fileformat=VCFv4.2\n"
        "##FILTER=<ID=PASS,Description=\"All filters passed\">\n"
        "##FORMAT=<ID=ES,Number=A,Type=Float,Description=\"Effect size\">\n"
        "##FORMAT=<ID=SE,Number=A,Type=Float,Description=\"Standard error\">\n"
        "##FORMAT=<ID=EZ,Number=A,Type=Float,Description=\"Z-score\">\n"
        f"##SAMPLE=<ID=STUDY1,StudyType={study_type}>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY1\n"
    )


def _make_vcf(tmp_path: Path, name: str, rows: list[str], study_type: str = "Continuous") -> Path:
    path = tmp_path / f"{name}.vcf"
    path.write_text(_vcf_header(study_type) + "".join(rows), encoding="utf-8")
    return path


def _make_manifest(
    tmp_path: Path,
    entries: list[tuple[str, Path, str]],
    scales: dict[str, str] | None = None,
    sd_methods: dict[str, str] | None = None,
    sds: dict[str, str] | None = None,
) -> Path:
    """Write the build manifest: trait_id/file_path/trait_name/n (also the
    Analysis Catalogue's BUILD_COLUMNS) plus the required stored_effect_scale
    (issue #17) and original_sd_method/original_sd (issue #18). `scales`/
    `sd_methods`/`sds` override the value per trait_id (defaults `"sd"` and
    `"declared_standardised"` -- i.e. no rescaling, `original_sd` blank),
    letting a test declare values that disagree with its VCF's own
    ``##SAMPLE`` header -- the manifest always wins.
    """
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


@pytest.fixture(scope="module")
def two_trait_store(tmp_path_factory):
    """Store built from two VCF fixtures with three variants each. Never written to."""
    tmp_path = tmp_path_factory.mktemp("two_trait")
    vcf1 = _make_vcf(
        tmp_path,
        "trait_a",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",  # z=4.0, flip→-4.0
            f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n",  # z=5.0, flip→-5.0
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE\t0.6:0.2\n",  # z=3.0, no flip
        ],
    )
    vcf2 = _make_vcf(
        tmp_path,
        "trait_b",
        [
            f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t6.0:0.5\n",  # z=12.0, flip→-12.0
            f"1\t{HG19_POS_3}\t.\tG\tA\t.\tPASS\t.\tES:SE\t1.2:0.3\n",  # z=4.0, no flip
        ],
        # The ieu-a-7 scenario: header says Continuous, but this is really a
        # case-control trait -- the manifest (below) declares log_or, and
        # that value must win (issue #17), not this header.
        study_type="Continuous",
    )
    manifest = _make_manifest(
        tmp_path,
        [("trait_a", vcf1, "Trait A"), ("trait_b", vcf2, "Trait B")],
        scales={"trait_b": "log_or"},
    )
    store_path = tmp_path / "store.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest,
        store_path,
        store_id="test-store",
        release_id="v1",
    )
    return store_path


def test_a_dense_vcf_build_round_trips_through_the_reader_at_0_3_0(two_trait_store):
    """The Dense builder's release reads back as its sources said, at format 0.3.0.

    The envelope is 0.3.0's (no `index.sqlite`, no `variant_offsets.npy`, #469, ADR
    0102); z is signed for A1, so a flipped row reads negated (`-4.0`) and an unflipped
    one keeps its sign (`3.0`); a cell the source lacks is absent, not zero; and the
    manifest's `stored_effect_scale` wins over the VCF header's (issue #17).
    """
    manifest = json.loads((two_trait_store / "manifest.json").read_text())
    assert manifest["format_version"] == "0.3.0"
    assert manifest["reference_assembly"] == "GRCh38"
    assert manifest["completion_state"] == "observed_only"
    assert manifest["association_coverage"] == "gwas"  # the only coverage Dense holds (#298)
    assert not (two_trait_store / "index.sqlite").exists()
    assert (two_trait_store / "variant_alid_offsets.npy").exists()
    assert not (two_trait_store / "variant_offsets.npy").exists()
    result = validate_store(two_trait_store)
    assert result.ok, result.errors

    root = open_store(two_trait_store).arrays(mode="r")
    assert root["z"].shape == root["se"].shape == (3, 2)
    with query_store(two_trait_store) as query:
        # ALT=G > REF=A: A1 is REF, z negated; ES=2.0/SE=0.5 = 4.0 -> -4.0.
        assert query.lookup([HG38_ALID_1], ["trait_a"])["z"].tolist() == pytest.approx(
            [-4.0], rel=5e-3
        )
        # ALT=A < REF=G: A1 is ALT, z kept; ES=0.6/SE=0.2 = 3.0.
        assert query.lookup(["1:1564620:A:G"], ["trait_a"])["z"].tolist() == pytest.approx(
            [3.0], rel=5e-3
        )
        # trait_b has no row at 1:1064620:C:T, so only trait_a answers there.
        by_id = {row["analysis_id"]: (index, row) for index, row in query.analyses_table().items()}
        phewas = query.phewas("1:1064620:C:T")
        assert phewas["analysis_index"].tolist() == [by_id["trait_a"][0]]
        assert by_id["trait_a"][1]["stored_effect_scale"] == "sd"
        assert by_id["trait_b"][1]["stored_effect_scale"] == "log_or"


def test_build_refuses_a_coverage_a_dense_matrix_cannot_hold(tmp_path):
    """Issue #298: refuse rather than write a manifest whose missing cells
    would mean two different things."""
    vcf = _make_vcf(
        tmp_path, "trait_a", [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"]
    )
    manifest = _make_manifest(tmp_path, [("trait_a", vcf, "Trait A")])
    store_path = tmp_path / "store.opengwasdb"

    with pytest.raises(ValueError, match="cannot carry association_coverage=cis"):
        build_dense_from_vcf_manifest(
            manifest,
            store_path,
            store_id="test-store",
            release_id="v1",
            association_coverage="cis",
        )

    assert not store_path.exists()


def test_original_sd_method_unavailable_fails_the_build_loudly(tmp_path):
    """issue #18 AC3: original_sd_method=unavailable is handled the same way
    #17 handles any other missing required field -- flagged/failed, not
    silently assumed to be 1."""
    rows = [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"]
    vcf = _make_vcf(tmp_path, "trait_a", rows)
    manifest = _make_manifest(
        tmp_path, [("trait_a", vcf, "Trait A")], sd_methods={"trait_a": "unavailable"}
    )

    with pytest.raises(ValueError, match="unavailable"):
        build_dense_from_vcf_manifest(
            manifest, tmp_path / "store.opengwasdb", store_id="s", release_id="r"
        )


def test_sd_rescale_method_without_original_sd_fails_the_build_loudly(tmp_path):
    """A method that carries an SD magnitude (e.g. source_provided) but no
    usable original_sd value must fail loudly rather than silently skip
    rescaling (issue #18)."""
    rows = [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"]
    vcf = _make_vcf(tmp_path, "trait_a", rows)
    manifest = _make_manifest(
        tmp_path, [("trait_a", vcf, "Trait A")], sd_methods={"trait_a": "source_provided"}
    )  # original_sd left blank

    with pytest.raises(ValueError, match="original_sd"):
        build_dense_from_vcf_manifest(
            manifest, tmp_path / "store.opengwasdb", store_id="s", release_id="r"
        )


def test_stray_original_sd_without_a_rescale_method_fails_the_build_loudly(tmp_path):
    """A tier that carries no SD magnitude (declared_standardised, binary_trait)
    must reject a stray original_sd value rather than silently ignoring it --
    a manifest declaring both is self-contradictory (issue #18)."""
    rows = [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"]
    vcf = _make_vcf(tmp_path, "trait_a", rows)
    manifest = _make_manifest(
        tmp_path,
        [("trait_a", vcf, "Trait A")],
        sd_methods={"trait_a": "declared_standardised"},
        sds={"trait_a": "1.5"},
    )

    with pytest.raises(ValueError, match="original_sd"):
        build_dense_from_vcf_manifest(
            manifest, tmp_path / "store.opengwasdb", store_id="s", release_id="r"
        )


# --- source_assembly (issue #85): per-row declared source genome build ---


def test_read_manifest_rejects_invalid_source_assembly(tmp_path):
    from opengwasdb.layouts.build_manifest import read_manifest

    vcf = _make_vcf(
        tmp_path, "trait_a", [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"]
    )
    manifest = _manifest_with_source_assembly(tmp_path, [("trait_a", vcf, "Trait A", "hg17")])

    with pytest.raises(ValueError, match="source_assembly"):
        read_manifest(manifest)


def _manifest_with_source_assembly(
    tmp_path: Path, entries: list[tuple[str, Path, str, str]]
) -> Path:
    """Like `_make_manifest`, plus a `source_assembly` column per entry."""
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


def _eaf_vcf(tmp_path: Path, name: str, spec: list[tuple[int, float, float, float, float]]) -> Path:
    """A GWAS-VCF with frequencies, from ``(pos, z, es, se, af)`` rows."""
    return write_gwas_vcf_with_eaf(
        tmp_path / f"{name}.vcf",
        [
            f"1\t{pos}\t.\tA\tG\t.\tPASS\t.\tES:SE:EZ:AF\t{es}:{se}:{z}:{af}\n"
            for pos, z, es, se, af in spec
        ],
    )


class TestParallelBandWrite:
    """Issue #220: the z/se/eaf band passes load a band's columns across
    ``--n-workers`` while every order-dependent output stays the serial path's.

    The fixture deliberately spans two bands (a 2-wide analysis chunk over four
    Analyses of different sizes, so columns finish out of order), carries a z
    overflow cell in each band, has top hits in both bands, and holds
    frequencies. A reduction that combined results in completion order, or
    against the wrong Analysis, cannot pass this by luck.
    """

    def _manifest(self, tmp_path: Path) -> Path:
        # 137 and -120 are outside the int16 fixed-point plane (|z| <= ~32) and
        # land in the overflow table; 4.0 and 5.0 clear the loosest top-hit
        # tier's |z| >= 3.4808. Column sizes differ (1, 2, 3, 2).
        entries = [
            (
                "trait_a",
                _eaf_vcf(tmp_path, "trait_a", [(HG19_POS_1, 137.0, 13.7, 0.1, 0.2)]),
                "Trait A",
            ),
            (
                "trait_b",
                _eaf_vcf(
                    tmp_path,
                    "trait_b",
                    [(HG19_POS_2, 4.0, 2.0, 0.5, 0.3), (HG19_POS_3, 1.0, 1.0, 1.0, 0.4)],
                ),
                "Trait B",
            ),
            (
                "trait_c",
                _eaf_vcf(
                    tmp_path,
                    "trait_c",
                    [
                        (HG19_POS_1, -120.0, -12.0, 0.1, 0.25),
                        (HG19_POS_2, 5.0, 2.5, 0.5, 0.35),
                        (HG19_POS_3, 0.5, 0.5, 1.0, 0.45),
                    ],
                ),
                "Trait C",
            ),
            (
                "trait_d",
                _eaf_vcf(
                    tmp_path,
                    "trait_d",
                    [(HG19_POS_1, 0.2, 0.2, 1.0, 0.5), (HG19_POS_3, 3.6, 1.8, 0.5, 0.55)],
                ),
                "Trait D",
            ),
        ]
        return _make_manifest(tmp_path, entries)

    def _build(self, manifest: Path, out: Path, n_workers: int) -> Path:
        build_dense_from_vcf_manifest(
            manifest,
            out,
            store_id="s",
            release_id="r",
            n_workers=n_workers,
            chunk_shape=(1000, 2),
            allow_unverified_eaf=True,
        )
        return out

    def test_a_pool_that_yields_out_of_order_fails_loudly(self, tmp_path, monkeypatch):
        """If a worker pool ever returned a column's result against another
        Analysis, the build must stop rather than write it into the wrong
        band slot (issue #220). The real ``ordered_map`` preserves input
        order; this replaces it with a deliberately out-of-order reduction."""
        import opengwasdb.layouts.dense.build_vcf as build_vcf

        def reversed_map(fn, items, n_workers):
            results = [fn(item) for item in items]
            yield from reversed(results)

        monkeypatch.setattr(build_vcf, "ordered_map", reversed_map)
        with pytest.raises(ValueError, match="arrived out of order"):
            self._build(self._manifest(tmp_path), tmp_path / "store.opengwasdb", 2)


def test_build_honours_source_reader_capability_column(tmp_path, monkeypatch):
    """A non-GWAS-VCF, non-bcftools reader can drive a build end-to-end when a
    manifest row declares a different source_reader_capability (issue #20) --
    the builder never assumes GWAS-VCF, it resolves whatever the manifest names."""
    from opengwasdb.readers import registry as readers_registry
    from opengwasdb.readers.fake import FakeReader
    from opengwasdb.readers.interface import ReaderAssociation

    fake_capability = "opengwasdb.test-fake"

    def _fake_factory(path, stored_effect_scale):
        return FakeReader(
            associations=[
                ReaderAssociation(
                    chromosome="1",
                    position=HG19_POS_1,
                    ref="A",
                    alt="G",
                    z=-2.0,
                    se=0.5,
                    stored_effect_scale=stored_effect_scale,
                )
            ]
        )

    monkeypatch.setitem(readers_registry._READERS, fake_capability, _fake_factory)

    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\tsource_reader_capability\n"
        f"fake_trait\tunused-placeholder-path\tFake Trait\t1000\tsd"
        f"\tdeclared_standardised\t\t{fake_capability}\n",
        encoding="utf-8",
    )
    store_path = tmp_path / "store.opengwasdb"
    build_dense_from_vcf_manifest(manifest, store_path, store_id="s", release_id="r")

    query = query_store(store_path)
    result = query.analysis("fake_trait")
    assert len(result["z"]) == 1
    assert result["z"][0] == pytest.approx(-2.0, rel=5e-3)


#: An SE `float16` cannot hold: near 1.0 its spacing is 2**-10, so this rounds
#: to exactly 1.0. A build reads the source's `float32` 1.00010001..., which
#: spec §6a says an exact exception stores unchanged (issue #355). Written as
#: five significant digits because the GWAS-VCF reader's `bcftools query`
#: prints an SE at six, so a longer literal would not survive the source.
_UNREPRESENTABLE_SE_TEXT = "1.0001"
_UNREPRESENTABLE_SE = np.float32(1.0001)
#: An SE `float16` cannot hold in the other direction: above 65,504 its rounding
#: is `+inf`. A residual plan could hold it as an exact exception (issue #355), but
#: from format 0.2.3 no plan holds it: the association is not stored (issue #338).
_LARGE_SE_TEXT = "100000.0"
_LARGE_SE = np.float32(100000.0)
#: The row the odd SE sits on. 451st variant, and |z| = 8, so the exception is
#: also a top hit: one fixture proves the plane and the index agree.
_EXCEPTION_ROW = 300


def _exception_se_rows(column: int, *, se_text: str | None) -> list[str]:
    """Shared frequency-fixture rows, optionally with one SE the plan cannot code.

    Every other row's SE tracks the MAF model, so the plane is eligible for
    residual coding. The odd row's does not, which puts its residual outside
    every candidate range, so the build must store it exactly.
    """
    rows = maf_vcf_rows(column, lambda _row, _col: 1.0)
    if se_text is not None:
        position = (_EXCEPTION_ROW + 1) * 1000
        frequency = MAF_VCF_FREQUENCIES[_EXCEPTION_ROW]
        rows[_EXCEPTION_ROW] = (
            f"1\t{position}\t.\tA\tG\t.\tPASS\t.\tES:SE:AF\t"
            f"{8.0 * float(se_text):.6f}:{se_text}:{frequency:.6f}\n"
        )
    return rows


def _build_with_odd_se(tmp_path: Path, label: str, se_text: str) -> tuple[Path, Path]:
    """A residual Dense release of two Analyses, t0 carrying `se_text` as one SE.

    Returns the store and the manifest it was built from, which is also the
    source `fidelity.source` checks it against.
    """
    vcfs = {
        tid: write_gwas_vcf_with_eaf(
            tmp_path / f"{tid}.vcf",
            _exception_se_rows(col, se_text=se_text if col == 0 else None),
        )
        for col, tid in enumerate(("t0", "t1"))
    }
    manifest = write_hg38_manifest(tmp_path / f"{label}.manifest.tsv", vcfs)
    store = tmp_path / f"{label}.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, store_id="s", release_id="r", chunk_shape=(100, 2)
    )
    return store, manifest


@pytest.fixture(scope="module")
def residual_se_exception_store(tmp_path_factory) -> tuple[Path, Path]:
    """A residual Dense release whose t0 carries one SE `float16` cannot hold."""
    return _build_with_odd_se(
        tmp_path_factory.mktemp("residual-se-exception"), "exception", _UNREPRESENTABLE_SE_TEXT
    )


@pytest.fixture(scope="module")
def large_se_store(tmp_path_factory) -> tuple[Path, Path]:
    """A residual Dense release whose t0 carries one SE above `float16`'s range."""
    return _build_with_odd_se(tmp_path_factory.mktemp("large-se"), "large", _LARGE_SE_TEXT)


def _exception_cell(store: Path) -> tuple[int, str]:
    """The variant row and ALID that carry the fixture's odd SE."""
    alid = f"1:{(_EXCEPTION_ROW + 1) * 1000}:A:G"
    axis = VariantAxis(store)
    rows = {record.alid: int(record.variant_index) for record in axis.all()}
    axis.close()
    return rows[alid], alid


def _stored_exception(store: Path, row: int) -> float:
    """The SE exception table's value at `row` in Analysis 0, asserted to be an exception.

    A table entry the plane does not ask for is not what these tests are about,
    so the cell's `-127` code and its one table position are checked first.
    """
    root = open_store(store).arrays(mode="r")
    assert int(np.asarray(root["se"][row, 0])) == SE_EXCEPTION, (
        "the odd SE must be an exact exception, or the table is not under test"
    )
    flat = row * int(root["se"].shape[1])
    index = np.asarray(root["se_exception_index"][:]).tolist()
    assert index.count(flat) == 1
    return float(np.asarray(root["se_exception_value"][:])[index.index(flat)])


def test_residual_se_exception_is_the_source_se_float16_cannot_hold(
    residual_se_exception_store: tuple[Path, Path],
) -> None:
    """Issue #355: a Dense build stores an exact SE exception as the source's
    `float32`, not as the `float16` the plane happened to scratch in.

    The pre-fix band write rounded every SE to `float16` before the float32
    scratch plane held it, so the exception table held 1.0 beside a source that
    said 1.0001 -- a value a query could not tell from a correctly stored one.
    """
    store, _manifest = residual_se_exception_store
    assert np.float16(_UNREPRESENTABLE_SE) == np.float16(1.0), (
        "the fixture must carry an SE float16 cannot represent, or this proves nothing"
    )
    assert StoreManifest.load(store).encoding.se.is_residual, (
        "the fixture must residual-code its se plane"
    )
    row, alid = _exception_cell(store)
    stored = _stored_exception(store, row)
    assert stored == float(_UNREPRESENTABLE_SE), (
        f"the exception table holds {stored!r}; the source carried "
        f"{float(_UNREPRESENTABLE_SE)!r}"
    )
    assert stored != float(np.float16(_UNREPRESENTABLE_SE))

    root = open_store(store).arrays(mode="r")
    decoded = DenseSePlane.open(root, StoreManifest.load(store).encoding).band(row, row + 1)[0, 0]
    assert float(decoded) == float(_UNREPRESENTABLE_SE)
    assert decoded_se(store, alid, "t0") == float(_UNREPRESENTABLE_SE)
    assert validate_store(store).ok, validate_store(store).errors


def test_an_se_above_float16s_range_is_left_out_counted_and_not_failed_by_fidelity(
    large_se_store: tuple[Path, Path],
) -> None:
    """Issue #338: an SE of 100,000 is left out, z and SE together, under a residual
    plan as under a `float16` one, and counted; the build neither fails (#355) nor
    holds it. `fidelity.source` does not fail the release for leaving it out: a
    missing store cell is not compared.
    """
    store, manifest = large_se_store
    with np.errstate(over="ignore"):
        assert float(np.float16(_LARGE_SE)) == float("inf"), (
            "the fixture must carry an SE whose float16 reference is +inf, or this proves nothing"
        )
    assert StoreManifest.load(store).encoding.se.is_residual
    row, _alid = _exception_cell(store)
    root = open_store(store).arrays(mode="r")
    assert int(np.asarray(root["se"][row, 0])) == SE_MISSING
    assert row * int(root["se"].shape[1]) not in np.asarray(root["se_exception_index"][:])
    assert [a.n_missing_se_out_of_range for a in read_analysis_records(store / "analyses.tsv")] == [
        "1", "0"
    ]
    result = validate_store(store, source=manifest)
    assert "fidelity.source" not in result.failed(), result.errors
    assert result.ok, result.errors


def test_cli_invalid_options_fail_at_parse_time_dense(tmp_path):
    """Issue #174: invalid CLI options fail at parse time."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    runner = CliRunner()
    args_base = [
        "build-dense-vcf",
        str(tmp_path / "manifest.tsv"),
        str(tmp_path / "out.opengwasdb"),
        "--admission-record", str(tmp_path / "admission"), "--store-id", "s",
        "--release-id", "r",
    ]

    res_cap = runner.invoke(app, [*args_base, "--source-reader-capability", "unknown_capability"])
    assert res_cap.exit_code != 0
    clean_cap_output = normalize_cli_output(res_cap.output)
    assert "unknown source reader capability 'unknown_capability'" in clean_cap_output
    known = "known: opengwasdb.association-tsv, opengwasdb.besd, opengwasdb.column-map"
    assert known in clean_cap_output

    res_ass = runner.invoke(app, [*args_base, "--source-assembly", "unknown_build"])
    assert res_ass.exit_code != 0
    clean_ass_output = normalize_cli_output(res_ass.output)
    assert "unknown genome build 'unknown_build'" in clean_ass_output.lower()
    assert "use hg19/hg38 or aliases grch37/grch38" in clean_ass_output.lower()


def test_build_dense_vcf_cli_keeps_an_ordinary_gzip_source_s_ss_as_spelt(genome, tmp_path):
    """A source compressed by gzip rather than bgzip, as most arrive (#585): the CLI reads
    each row's `SS` as the file spells it, so two Ns a Float's six digits would print
    alike are a varying N, flagged and stored row by row."""
    import gzip
    import subprocess

    import zarr
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app
    from tests.cpra_stores import analyses_column, axis_cpras
    from tests.dbsnp_writer_fixtures import study_dbsnp
    from tests.pass2_fixtures import write_vcf

    rows = [("1", 100_001, "G", "A", 0.2, 0.1, 0.3), ("1", 100_002, "A", "C", 0.2, 0.1, 0.3)]
    plain = write_vcf(tmp_path / "vary.vcf", rows, sample_sizes=["1000001", "1000002"])
    source = tmp_path / "vary.vcf.gz"
    source.write_bytes(gzip.compress(plain.read_bytes()))
    kind = subprocess.run(["htsfile", str(source)], check=True, capture_output=True, text=True)
    assert " gzip-compressed" in kind.stdout, kind.stdout
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
        f"\tsource_assembly\nvary\t{source}\tvary\t10000\tsd\tdeclared_standardised\thg38\n",
        encoding="utf-8",
    )
    store = tmp_path / "gzip.opengwasdb"
    result = CliRunner().invoke(app, [
        "build-dense-vcf", str(manifest), str(store), "--store-id", "s", "--release-id", "r",
        "--admission-record", str(tmp_path / "admission"), "--byte-genome", str(genome),
        "--dbsnp", str(study_dbsnp(genome)),
    ])
    assert result.exit_code == 0, (normalize_cli_output(result.output), result.exception)
    grid = zarr.open_group(store / "data.zarr", mode="r")["n"][:, 0].tolist()
    assert dict(zip(axis_cpras(store), grid, strict=True)) == {
        "1:100001:G:A": 1_000_001, "1:100002:A:C": 1_000_002,
    }
    assert analyses_column(store, "sample_size_scope") == {"vary": "variant_level"}


def test_direct_api_empty_source_assembly_fails_loudly(tmp_path):
    """Passing source_assembly='' fails loudly rather than silently defaulting to hg19."""
    vcf = _make_vcf(
        tmp_path, "trait_empty_ass",
        [f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n"],
    )
    manifest = tmp_path / "manifest_empty_ass.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method\n"
        f"trait_empty_ass\t{vcf}\tTrait Empty Ass\t1000\tsd\tdeclared_standardised\n",
        encoding="utf-8",
    )
    store_path = tmp_path / "store.opengwasdb"
    with pytest.raises(ValueError, match=r"[Uu]nknown genome build ''"):
        build_dense_from_vcf_manifest(
            manifest, store_path, store_id="s", release_id="r", source_assembly=""
        )

    with pytest.raises(ValueError, match=r"unknown source reader capability ''"):
        build_dense_from_vcf_manifest(
            manifest, store_path, store_id="s", release_id="r", source_reader_capability=""
        )


# ── a precomputed variant reference that cannot be read (issue #185) ─────────


class TestVariantReferenceErrors:
    def _one_row_manifest(self, tmp_path: Path) -> Path:
        vcf = _make_vcf(
            tmp_path, "trait_a",
            [f"1\t{HG19_POS_1}\t.\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"],
        )
        return _make_manifest(tmp_path, [("trait_a", vcf, "Trait A")])

    def test_missing_file_fails_loudly(self, tmp_path):
        manifest = self._one_row_manifest(tmp_path)
        with pytest.raises(ValueError, match="does not exist"):
            build_dense_from_vcf_manifest(
                manifest, tmp_path / "store.opengwasdb", store_id="s", release_id="r",
                variant_reference=tmp_path / "absent.variant-ref.tsv.gz",
            )

    def test_empty_reference_fails_loudly(self, tmp_path):
        import gzip

        manifest = self._one_row_manifest(tmp_path)
        empty = tmp_path / "empty.variant-ref.tsv.gz"
        with gzip.open(empty, "wt", encoding="utf-8"):
            pass
        with pytest.raises(ValueError, match="is empty"):
            build_dense_from_vcf_manifest(
                manifest, tmp_path / "store.opengwasdb", store_id="s", release_id="r",
                variant_reference=empty,
            )

    def test_reference_with_no_alid_rows_fails_loudly(self, tmp_path):
        import gzip

        manifest = self._one_row_manifest(tmp_path)
        header_only = tmp_path / "header-only.variant-ref.tsv.gz"
        with gzip.open(header_only, "wt", encoding="utf-8") as handle:
            handle.write(
                "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys\n"
            )
        with pytest.raises(ValueError, match="contained no ALIDs"):
            build_dense_from_vcf_manifest(
                manifest, tmp_path / "store.opengwasdb", store_id="s", release_id="r",
                variant_reference=header_only,
            )

    def test_invalid_alid_fails_loudly(self, tmp_path):
        manifest = self._one_row_manifest(tmp_path)
        bad = tmp_path / "bad.alids"
        bad.write_text("1:100000:A:G\nnot-an-alid\n", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid ALID"):
            build_dense_from_vcf_manifest(
                manifest, tmp_path / "store.opengwasdb", store_id="s", release_id="r",
                variant_reference=bad,
            )

    def test_mismatched_artifact_columns_fail_loudly(self, tmp_path):
        import gzip

        manifest = self._one_row_manifest(tmp_path)
        bad = tmp_path / "mismatch.variant-ref.tsv.gz"
        with gzip.open(bad, "wt", encoding="utf-8") as handle:
            handle.write(
                "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys\n"
            )
            handle.write("1:100000:A:G\t1\t999\tA\tG\t\t1:100000:A:G\t\n")
        with pytest.raises(ValueError, match="row columns describe"):
            build_dense_from_vcf_manifest(
                manifest, tmp_path / "store.opengwasdb", store_id="s", release_id="r",
                variant_reference=bad,
            )

    def test_tabular_reference_without_known_columns_fails_loudly(self, tmp_path):
        import gzip

        bad = tmp_path / "unknown.tsv.gz"
        with gzip.open(bad, "wt", encoding="utf-8") as handle:
            handle.write("foo\tbar\n1\t2\n")
        with pytest.raises(ValueError, match="neither an 'alid' nor a 'routed_source_keys' column"):
            read_variant_reference(bad)

    def test_variant_artifact_missing_required_column_fails_loudly(self, tmp_path):
        import gzip

        bad = tmp_path / "missing-column.variant-ref.tsv.gz"
        with gzip.open(bad, "wt", encoding="utf-8") as handle:
            handle.write("#alid\tchromosome\tposition\ta1\ta2\n1:100000:A:G\t1\t100000\tA\tG\n")
        with pytest.raises(ValueError, match="missing the column"):
            read_variant_reference(bad)

    def test_conflicting_source_key_fails_loudly(self, tmp_path):
        import gzip

        bad = tmp_path / "conflict.variant-ref.tsv.gz"
        with gzip.open(bad, "wt", encoding="utf-8") as handle:
            handle.write(
                "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys\n"
            )
            handle.write("1:100000:A:G\t1\t100000\tA\tG\t\t1:200000:A:G\t\n")
            handle.write("1:100000:C:T\t1\t100000\tC\tT\t\t1:200000:A:G\t\n")
        with pytest.raises(ValueError, match="maps to both"):
            read_variant_reference(bad)

    def test_duplicate_alid_in_artifact_fails_loudly(self, tmp_path):
        import gzip

        bad = tmp_path / "duplicate.variant-ref.tsv.gz"
        with gzip.open(bad, "wt", encoding="utf-8") as handle:
            handle.write(
                "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys\n"
            )
            handle.write("1:100000:A:G\t1\t100000\tA\tG\t\t1:100000:A:G\t\n")
            handle.write("1:100000:A:G\t1\t100000\tA\tG\t\t1:100000:A:G\t\n")
        with pytest.raises(ValueError, match="duplicate ALID"):
            read_variant_reference(bad)

    def test_invalid_source_key_fails_loudly(self, tmp_path):
        import gzip

        bad = tmp_path / "bad-key.variant-ref.tsv.gz"
        with gzip.open(bad, "wt", encoding="utf-8") as handle:
            handle.write(
                "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys\n"
            )
            handle.write("1:100000:A:G\t1\t100000\tA\tG\t\t1:not-a-position:A:G\t\n")
        with pytest.raises(ValueError, match="invalid source key"):
            read_variant_reference(bad)

    def test_reoriented_key_its_row_does_not_route_fails_loudly(self, tmp_path):
        """A key the lift re-oriented is one it placed on that row (#354)."""
        import gzip

        bad = tmp_path / "stray.variant-ref.tsv.gz"
        with gzip.open(bad, "wt", encoding="utf-8") as handle:
            handle.write(
                "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys\n"
            )
            handle.write("2:999001:C:T\t2\t999001\tC\tT\t\t2:1000:G:A\t2:2000:T:A\n")
        with pytest.raises(ValueError, match="not one of its source keys"):
            read_variant_reference(bad)

    @pytest.mark.parametrize("cell", [";", "2:1000:G:A;2:1000:G:A"], ids=["lone", "twice"])
    def test_a_malformed_key_list_fails_naming_its_row(self, tmp_path, cell):
        """An empty cell lists no keys; a list with an empty element or a key
        named twice is a corrupt artifact, not fewer keys (#354)."""
        import gzip

        column = "reoriented_keys"
        cells = {"routed_source_keys": "2:1000:G:A", column: cell}
        bad = tmp_path / "malformed.variant-ref.tsv.gz"
        with gzip.open(bad, "wt", encoding="utf-8") as handle:
            handle.write(
                "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys\n"
            )
            handle.write(
                f"2:999001:C:T\t2\t999001\tC\tT\t\t{cells['routed_source_keys']}"
                f"\t{cells['reoriented_keys']}\n"
            )
        with pytest.raises(ValueError, match=rf"row '2:999001:C:T'.*{column}"):
            read_variant_reference(bad)

    def test_writing_a_reoriented_key_that_routes_nowhere_fails_loudly(self, tmp_path):
        with pytest.raises(ValueError, match="route nowhere"):
            write_variant_reference(
                tmp_path / "stray.variant-ref.tsv.gz",
                ["2:999001:C:T"],
                {("2", 1000, "G", "A"): "2:999001:C:T"},
                reoriented={("2", 2000, "T", "A")},
            )


# ── rsids for a single-pass variant-reference build (issue #255) ─────────────
#
# When the reference carries no rsids, the single-pass path runs Pass 1's own
# harvest and keeps its map; these tests pin that the map is checked, and that a
# name follows the reference's routing.


def _named_vcf_manifest(tmp_path: Path) -> Path:
    """One hg38 GWAS-VCF source with named rows, one of them an SE=0 row the
    association stream drops -- the shapes the harvest must carry."""
    source = _make_vcf(
        tmp_path,
        "capability",
        [
            "1\t100000\trs1\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",
            "1\t1064620\trs2\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n",
            "1\t1564620\trsDROPPED\tG\tA\t.\tPASS\t.\tES:SE\t0.6:0.0\n",
        ],
    )
    return _manifest_with_source_assembly(tmp_path, [("capability", source, "Capability", "hg38")])


def _plain_alid_list(tmp_path: Path, manifest: Path) -> Path:
    """The manifest's own variant union as a plain ALID list (no rsids)."""
    from opengwasdb.layouts.build_manifest import read_manifest
    from opengwasdb.variants.routing import LiftedUnion, route_variants

    sources = [row.source for row in read_manifest(manifest)]
    alids = route_variants(sources, LiftedUnion()).alids
    path = tmp_path / "plain.alids"
    path.write_text("\n".join(alids) + "\n", encoding="utf-8")
    return path


def _axis_rsids(store: Path) -> dict[str, str]:
    from opengwasdb.variants.legacy_table import iter_variant_records

    return {r.alid: (r.rsid or "") for r in iter_variant_records(store / "variants.tsv.gz")}


def _rsid_fault_target(tmp_path: Path) -> tuple[Path, Path, object]:
    """A manifest, its plain-ALID reference, and the routing module to wrap."""
    from opengwasdb.variants.routing import names

    manifest = _named_vcf_manifest(tmp_path)
    return manifest, _plain_alid_list(tmp_path, manifest), names


class TestPlainAlidReferenceRsids:
    def test_partial_harvest_loss_fails_the_build(self, tmp_path, monkeypatch):
        """Issue #255's rule, on partial loss: the resolved map is compared
        against an independent oracle built from the candidates and the routing,
        so a rekey that drops one entry fails the build rather than blanking a
        row."""
        manifest, plain, names = _rsid_fault_target(tmp_path)
        real_rekey = names._rekey_rsids_to_alids

        def _drop_one(source_lookup, rsid_by_site):
            rekeyed = real_rekey(source_lookup, rsid_by_site)
            rekeyed.pop(next(iter(sorted(rekeyed))))
            return rekeyed

        monkeypatch.setattr(names, "_rekey_rsids_to_alids", _drop_one)
        with pytest.raises(ValueError, match="disagrees with the routed harvest"):
            build_dense_from_vcf_manifest(
                manifest, tmp_path / "lost.opengwasdb", store_id="s", release_id="r",
                variant_reference=plain,
            )

    def test_rsid_follows_the_reference_routing_not_pass_1(self, tmp_path):
        """An rsid must land on the ALID its association lands on (issue #255,
        round 2). A reference may route a source key to a different ALID than
        Pass 1's own liftover would; the reference is the authority, so the name
        follows its routing rather than a fresh Pass 1 lift."""
        source_alid = "1:100000:A:G"
        routed_alid = "1:200000:C:T"
        vcf = _make_vcf(
            tmp_path,
            "custom",
            ["1\t100000\trsSOURCE\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n"],
        )
        manifest = _manifest_with_source_assembly(
            tmp_path, [("a", vcf, "A", "hg38")]
        )
        reference = tmp_path / "custom.variant-ref.tsv.gz"
        write_variant_reference(
            reference,
            [source_alid, routed_alid],
            {
                ("1", 100000, "A", "G"): routed_alid,
                # An unrelated explicit source key for the first ALID, so the
                # artifact does not add its identity key and reject the
                # intentional disagreement.
                ("9", 999, "A", "C"): source_alid,
            },
            {},
            reoriented=(),
        )
        store = tmp_path / "custom-routing.opengwasdb"
        build_dense_from_vcf_manifest(
            manifest, store, store_id="s", release_id="r", variant_reference=reference
        )

        assert validate_store(store).ok
        assert _axis_rsids(store) == {source_alid: "", routed_alid: "rsSOURCE"}
        # And the association really is on the routed row, not the source one.
        from opengwasdb.store_reader.encoding.planes import DenseZPlane

        opened = open_store(store)
        z = DenseZPlane.open(opened.arrays(mode="r"), opened.manifest.encoding).column(0)
        assert np.isnan(z[0])   # the source ALID holds no association
        assert z[1] == pytest.approx(-4.0, rel=5e-3)

    def test_written_table_disagreeing_with_the_map_fails_the_build(
        self, tmp_path, monkeypatch
    ):
        """The read-back rule: if the table on disk is not the table the map
        describes, the build refuses before it publishes."""
        import opengwasdb.layouts.dense.build_vcf as build_vcf

        manifest = _named_vcf_manifest(tmp_path)
        plain = _plain_alid_list(tmp_path, manifest)
        real_write = build_vcf.write_variant_axis

        def _blank_rsids(path, variants, rsid_by_alid, source_alids=None):
            real_write(path, variants, {}, source_alids)

        monkeypatch.setattr(build_vcf, "write_variant_axis", _blank_rsids)
        with pytest.raises(ValueError, match="carries rsid"):
            build_dense_from_vcf_manifest(
                manifest, tmp_path / "blanked.opengwasdb", store_id="s", release_id="r",
                variant_reference=plain,
            )
