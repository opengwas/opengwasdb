"""Extraction, routing and Hybrid axes agree on CPRA and ALT-signed values (#517)."""

from __future__ import annotations

import gzip
import json
from contextlib import closing
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest
from ogquery.release import open_release
from typer.testing import CliRunner, Result

from opengwasdb.admission import admission_record_for
from opengwasdb.admission.rules import Reason
from opengwasdb.build.cpra_build import open_cpra_build
from opengwasdb.cli.main import app
from opengwasdb.layouts.build_manifest import read_manifest
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.layouts.hybrid import build as hybrid
from opengwasdb.model.digests import compute_file_sha256
from opengwasdb.store.open import open_store
from opengwasdb.variants.cpra import LiftMismatchCarriesAllele
from opengwasdb.variants.reference import (
    CPRA_MARKER,
    REFERENCE_FIRST_MARKER,
    UnsupportedReferenceVersion,
    read_variant_reference,
)
from opengwasdb.variants.routing import extract, route
from opengwasdb.variants.routing.cpra import CpraSettlement
from tests.cli_output import normalize_cli_output
from tests.cpra_genome import write_genome
from tests.cpra_stores import (
    assert_subset,
    assert_values,
    dropped,
    harmonised_ssf,
    matches_cpra_pin,
    source_cpras,
    unharmonised_ssf,
    values,
)
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.extraction_fixtures import extract_from_manifest
from tests.liftover_fixtures import STRAND_CHAIN_SIZE, write_collision_chain, write_two_strand_chain
from tests.pass2_fixtures import write_vcf

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

_PANEL = {
    "1:100003:T:C": ("vcf", 5.0, 0.2),
    "1:100004:CA:C": ("vcf", 2.0, 0.3),
    "1:100009:G:A": ("ssf", -4.0, 0.8),
    "1:100013:C:T": ("vcf", 2.0, 0.1),
}
_OVERFLOW = {"1:100011:C:T": ("extra", -2.0, 0.7)}
_DROPS = {"vcf": {"ref_mismatch": 2}, "ssf": {"allele_not_reference": 1}, "extra": {}}
_HEADER = (
    "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
    "\tsource_reader_capability\tsource_assembly\n"
)
_VCF = "opengwasdb.gwas-vcf"
_SSF = "opengwasdb.gwas-ssf"


def _row(trait: str, path: Path, capability: str, assembly: str = "hg38") -> str:
    return f"{trait}\t{path}\t{trait}\t10000\tsd\tdeclared_standardised\t{capability}\t{assembly}\n"


@pytest.fixture
def study(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    return write_study(tmp_path)


def write_study(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """The study's Byte Genome, build manifest, Variant Reference and extraction manifest,
    written in ``tmp_path`` (`study`; a module-scoped fixture's own directory)."""
    genome = primary_genome(tmp_path / "grch38.bytes")
    vcf = write_vcf(tmp_path / "panel.vcf", [
        ("1", 100_003, "T", "C", 0.5, 0.1, 0.2),
        ("1", 100_007, "AA", "A", 0.1, 0.05, 0.3),
        # The SSF declares nothing at these same two tuples. The genome is G at both.
        ("1", 100_009, "A", "G", 0.4, 0.1, 0.2),
        ("1", 100_017, "C", "T", 0.3, 0.1, 0.5),
        ("1", 100_013, "CA", "TA", 0.4, 0.2, 0.1),
    ])
    ssf = unharmonised_ssf(tmp_path / "panel.tsv", [
        ("1", 100_009, "A", "G", 0.4, 0.1, 0.2),
        ("1", 100_017, "C", "T", 0.3, 0.1, 0.5),
    ])
    extra = write_vcf(tmp_path / "overflow.vcf", [("1", 100_011, "C", "T", -0.2, 0.1, 0.7)])
    rows = _HEADER + _row("vcf", vcf, _VCF) + _row("ssf", ssf, _SSF)
    extraction_manifest = tmp_path / "extract.tsv"
    extraction_manifest.write_text(rows, encoding="utf-8")
    manifest = tmp_path / "build.tsv"
    manifest.write_text(rows + _row("extra", extra, _VCF), encoding="utf-8")
    reference = tmp_path / "panel.variant-ref.tsv.gz"
    result = CliRunner().invoke(app, [
        "extract-variant-reference", str(extraction_manifest), "--output-path", str(reference),
        "--byte-genome", str(genome),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    # Extraction's gzip header records the time it was written, so the digest a build's
    # manifest records of this input would differ each run; without it, the pinned build
    # (`matches_cpra_pin`) is the same each run.
    reference.write_bytes(gzip.compress(gzip.decompress(reference.read_bytes()), mtime=0))
    return genome, manifest, reference, extraction_manifest


def test_extraction_freezes_the_source_effect_orientation(
    study: tuple[Path, Path, Path, Path],
) -> None:
    _genome, _manifest, reference, _ = study
    with gzip.open(reference, "rt", encoding="utf-8") as handle:
        assert handle.readline() == CPRA_MARKER
        assert handle.readline().strip().split("\t") == [
            "#cpra", "chromosome", "position", "ref", "alt",
            "routed_source_keys", "reoriented_keys",
        ]
    held = read_variant_reference(reference, cpras=True)
    assert held.alids == list(_PANEL)
    assert held.source_lookup[("1", 100_007, "AA", "A")] == "1:100004:CA:C"
    assert held.source_lookup[("1", 100_013, "CA", "TA")] == "1:100013:C:T"
    assert held.reoriented == {("1", 100_009, "A", "G")}


def _build_hybrid(
    tmp_path: Path, study: tuple[Path, Path, Path, Path], axis_flag: str = "--variant-reference",
) -> Path:
    genome, manifest, reference, _ = study
    store = tmp_path / "hybrid.opengwasdb"
    table = dbsnp_writer_table(tmp_path / "dbsnp", genome)
    result = CliRunner().invoke(app, [
        "build-hybrid", str(manifest), str(store), axis_flag, str(reference),
        "--byte-genome", str(genome), "--dbsnp", str(table),
        "--store-id", "s", "--release-id", "r",
        "--admission-record", str(admission_record_for(store)),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    return store


@pytest.mark.parametrize("axis_flag", ["--variant-reference", "--reference-panel"])
def test_hybrid_cli_writes_both_axes_from_the_same_cpras(
    tmp_path: Path, study: tuple[Path, Path, Path, Path], axis_flag: str,
) -> None:
    store = _build_hybrid(tmp_path, study, axis_flag)
    reference = study[2]
    _assert_build_input_digests(
        store, reference if axis_flag == "--variant-reference" else None,
        reference if axis_flag == "--reference-panel" else None,
    )
    assert_values(values(store), _PANEL | _OVERFLOW)
    assert dropped(store) == _DROPS
    assert source_cpras(store) == {cpra: cpra for cpra in _PANEL | _OVERFLOW}
    _assert_panel_and_manifests(store, study[0])
    if axis_flag == "--variant-reference":
        matches_cpra_pin("hybrid_study", store)


def test_an_rsid_indexed_at_the_root_but_off_the_dense_panel_is_answered_not_absent(
    tmp_path: Path, study: tuple[Path, Path, Path, Path],
) -> None:
    """#544: `rs16` is dbSNP's at 1:100016:A:G, which only the Overflow holds here. The
    Hybrid root indexes it, so the query answers it and reports no `rsid_absent`; an rsid it
    does not index still does."""
    genome, manifest, reference, _ = study
    extra = write_vcf(tmp_path / "off-panel.vcf", [("1", 100_016, "A", "G", 0.3, 0.1, 0.4)])
    wider = tmp_path / "wider.tsv"
    wider.write_text(
        manifest.read_text(encoding="utf-8") + _row("off", extra, _VCF), encoding="utf-8"
    )
    store = _build_hybrid(tmp_path, (genome, wider, reference, manifest))
    runner = CliRunner()
    assert "1:100016:A:G" in values(store), dropped(store)
    # Off the panel: the Dense Component holds neither the CPRA nor the rsid, and the root
    # indexes both.
    with closing(open_store(store / "dense").variant_axis(aliases=False)) as dense_axis:
        assert not len(dense_axis.resolve_identifiers(["1:100016:A:G"]).indices)
        assert not len(dense_axis.resolve_identifiers(["rs16"]).indices)
    with closing(open_store(store).variant_axis(aliases=False)) as root_axis:
        assert len(root_axis.resolve_identifiers(["rs16"]).indices) == 1
    for asked_as in ("rs16", "chr1:100016:a:g"):
        asked = runner.invoke(app, ["query-phewas", str(store), asked_as, "--format", "json"])
        assert asked.exit_code == 0, (asked_as, asked.stdout, asked.stderr)
        assert asked.stderr == ""
        assert [row["cpra"] for row in json.loads(asked.stdout)] == ["1:100016:A:G"]
    missing = runner.invoke(app, ["query-phewas", str(store), "rs99999", "--format", "json"])
    assert missing.exit_code == 1
    assert json.loads(missing.stderr)["reason"] == "rsid_absent"


def _build_subset(store: Path, name: str, path: Path, *flags: str) -> Result:
    return CliRunner().invoke(app, [
        "build-indexed-subset", str(store), name, "--variant-list", str(path),
        "--reference-assembly", "GRCh38", *flags,
    ])


def test_indexed_subset_hybrid_classifies_requests_on_the_owning_axis(
    tmp_path: Path, study: tuple[Path, Path, Path, Path],
) -> None:
    store = _build_hybrid(tmp_path, study)
    assert_values(values(store), _PANEL | _OVERFLOW)
    on_panel, overflow, absent = "1:100003:T:C", "1:100011:C:T", "1:100003:T:G"
    path = tmp_path / "panel.txt"
    path.write_text(f"{on_panel}\n", encoding="utf-8")
    result = _build_subset(store, "panel", path)
    assert result.exit_code == 0, result.output
    stats = ([5.0], [0.1], [0.2])
    subset = assert_subset(store, "panel", [on_panel], 0, stats)
    assert subset.store_path == store / "dense"
    assert (subset.requested_count, subset.resolved_count, subset.absent_count) == (1, 1, 0)
    before = {p: p.read_bytes() for p in subset.path.rglob("*") if p.is_file()}

    path.write_text(f"{on_panel}\n{overflow}\n{absent}\n", encoding="utf-8")
    result = _build_subset(store, "panel", path, "--overwrite")
    assert result.exit_code == 1, result.output
    assert "shared/overflow" in result.output and overflow in result.output
    assert {p: p.read_bytes() for p in subset.path.rglob("*") if p.is_file()} == before

    result = _build_subset(store, "skip", path, "--overflow-only", "skip")
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output.strip().splitlines()[-1])
    assert (
        summary["requested_count"], summary["resolved_count"], summary["absent_count"]
    ) == (3, 1, 1)
    assert summary["overflow_only"] == {
        "policy": "skip", "n_overflow_only": 1, "sample": [overflow],
    }
    skipped = assert_subset(store, "skip", [on_panel], 0, stats)
    assert skipped.overflow_only_sample == (overflow,)
    assert (skipped.requested_count, skipped.resolved_count, skipped.absent_count) == (3, 1, 1)
    assert skipped.n_overflow_only == 1


@pytest.mark.parametrize(("swapped", "canonical"), [
    ("1:100003:C:T", "1:100003:T:C"),
    ("1:100011:T:C", "1:100011:C:T"),
])
def test_indexed_subset_hybrid_refuses_swapped_cpras_even_under_skip(
    tmp_path: Path, study: tuple[Path, Path, Path, Path], swapped: str, canonical: str,
) -> None:
    store = _build_hybrid(tmp_path, study)
    assert_values(values(store), _PANEL | _OVERFLOW)
    on_panel = "1:100009:G:A"
    path = tmp_path / "swapped.txt"
    path.write_text(f"{on_panel}\n{swapped}\n", encoding="utf-8")
    result = _build_subset(store, "swapped", path, "--overflow-only", "skip")
    assert result.exit_code == 1, result.output
    assert f"{path}:2:" in result.output and canonical in result.output
    assert not (store / "dense" / "data.zarr" / "indexed_subsets").exists()

    if canonical in _OVERFLOW:
        dense = store / "dense"
        path.write_text(f"{on_panel}\n{swapped}\n{canonical}\n", encoding="utf-8")
        result = _build_subset(dense, "direct", path)
        assert result.exit_code == 0, result.output
        subset = assert_subset(dense, "direct", [on_panel], 1, ([-4], [0.1], [0.8]))
        assert (subset.requested_count, subset.resolved_count, subset.absent_count) == (3, 1, 2)
        assert subset.n_overflow_only == 0


def _assert_panel_and_manifests(store: Path, genome: Path) -> None:
    shared = open_release(store).variant_axis(aliases=False)
    dense = open_release(store / "dense").variant_axis(aliases=False)
    mapped = np.load(store / "dense" / "dense_to_shared.npy")
    assert dense.n_variants == len(mapped) == len(_PANEL) < shared.n_variants
    dense_rows = dense.identity_by_indices(np.arange(len(mapped)), expect_space=dense.index_space)
    shared_rows = shared.identity_by_indices(mapped, expect_space=shared.index_space)
    assert {key: col.tolist() for key, col in dense_rows.items()} == {
        key: col.tolist() for key, col in shared_rows.items()
    }
    assert dense_rows["cpra"].tolist() == list(_PANEL)

    root, component = [
        json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        for path in (store, store / "dense")
    ]
    assert root["format_version"] == component["format_version"] == "0.4.0"
    assert root["cpra_normal_form"] == component["cpra_normal_form"]
    assert root["cpra_normal_form"]["signed_for"] == "alt"
    for key in ("reference_sequence", "admission"):
        assert root["provenance"][key] == component["provenance"][key]
    sequence = root["provenance"]["reference_sequence"]
    assert sequence["path"] == str(genome)
    assert sequence["digest"] == root["cpra_normal_form"]["sequence"]["digest"]
    assert root["provenance"]["admission"] == {
        "rules": "admission/18",
        "dropped": {str(reason): {"ref_mismatch": 2, "allele_not_reference": 1}.get(str(reason), 0)
                    for reason in Reason},
    }
    assert (store / "variant_cpra_utf8.npy").is_file()
    assert (store / "variant_source_cpra_state.npy").is_file()
    assert not (store / "variant_alid_utf8.npy").exists()
    assert not (store / "dense" / "variant_cpra_utf8.npy").exists()


def test_dense_vcf_uses_the_same_v2_routes_but_only_the_reference_axis(
    tmp_path: Path, study: tuple[Path, Path, Path, Path],
) -> None:
    genome, manifest, reference, _ = study
    store = tmp_path / "dense.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, store, variant_reference=reference, byte_genome=genome,
        store_id="s", release_id="r",
        dbsnp=dbsnp_writer_table(tmp_path / "dbsnp", genome),
    )
    assert_values(values(store), _PANEL)
    assert dropped(store) == {**_DROPS, "extra": {"off_axis": 1}}


def test_a_v2_plain_reference_keeps_an_unobserved_panel_cpra(
    tmp_path: Path, study: tuple[Path, Path, Path, Path],
) -> None:
    genome, manifest, _reference, _ = study
    unobserved = "1:100015:C:A"
    panel = tmp_path / "panel.txt"
    panel.write_text(CPRA_MARKER + "\n".join([*_PANEL, unobserved]) + "\n", encoding="utf-8")
    store = tmp_path / "s.opengwasdb"
    result = hybrid.build_hybrid_from_vcf_manifest(
        manifest, store, variant_reference=panel, byte_genome=genome,
        store_id="s", release_id="r", dbsnp=dbsnp_writer_table(tmp_path / "dbsnp", genome),
    )
    assert result.n_panel == 5 and result.n_off_panel == result.n_overflow == 1
    assert_values(values(store), _PANEL | _OVERFLOW)
    assert source_cpras(store) == ({cpra: cpra for cpra in _PANEL | _OVERFLOW} | {unobserved: None})


@pytest.mark.parametrize("builder,axis", [
    (hybrid.build_hybrid_from_vcf_manifest, "variant_reference"),
    (hybrid.build_hybrid_from_vcf_manifest, "reference_panel"),
    (build_dense_from_vcf_manifest, "variant_reference"),
])
@pytest.mark.parametrize("key,detail", [
    ("1:100015:A:C", "ref_mismatch"),
    ("1:100007:AA:A", "1:100004:CA:C"),
])
def test_build_refuses_an_unobserved_cpra_that_is_not_normal(
    tmp_path: Path, study: tuple[Path, Path, Path, Path], builder, axis: str,
    key: str, detail: str,
) -> None:
    genome, manifest, _reference, _ = study
    panel = tmp_path / "panel.txt"
    panel.write_text(CPRA_MARKER + "\n".join([*_PANEL, key]) + "\n", encoding="utf-8")
    assert key in read_variant_reference(panel, cpras=True).alids
    store = tmp_path / "s.opengwasdb"
    options = {axis: panel, "dbsnp": dbsnp_writer_table(tmp_path / "dbsnp", genome)}
    with pytest.raises(ValueError, match=f"{key}.*{detail}"):
        builder(manifest, store, byte_genome=genome, store_id="s", release_id="r", **options)
    assert not store.exists()


def test_v2_extraction_coalesces_indels_shifted_across_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse_global_union(*_args: object, **_kwargs: object) -> None:
        pytest.fail("V2 extraction materialised the genome-wide union")

    monkeypatch.setattr(route, "materialize_site_union", refuse_global_union)
    genome = write_genome(tmp_path / "grch38.bytes")
    manifest = tmp_path / "study.tsv"
    rows = []
    for name, pos in (("a", 100_005), ("b", 100_007)):
        vcf = write_vcf(tmp_path / f"{name}.vcf", [("1", pos, "AA", "A", 0.2, 0.1, 0.6)])
        rows.append(_row(name, vcf, _VCF))
    manifest.write_text(_HEADER + "".join(rows), encoding="utf-8")
    readbacks = []
    for workers, width, n_windows in ((1, 1.0, 0), (2, 0.000002, 2)):
        path = tmp_path / f"extract-{workers}.tsv.gz"
        result = extract_from_manifest(
            manifest, path, byte_genome=genome, n_workers=workers, window_size_mb=width,
        )
        assert result.n_variants == 1 and result.n_source_keys == 2
        assert result.n_windows == n_windows
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            readbacks.append(handle.read())
    assert readbacks[0] == readbacks[1]
    assert readbacks[1].splitlines()[-1].split("\t") == [
        "1:100004:CA:C", "1", "100004", "CA", "C", "1:100005:AA:A;1:100007:AA:A", "",
    ]


def test_v2_extraction_drops_cross_window_lift_collisions(tmp_path: Path) -> None:
    genome = write_genome(tmp_path / "grch38.bytes")
    chain = write_collision_chain(tmp_path / "fixture.chain")
    vcf = write_vcf(tmp_path / "lift.vcf", [
        ("1", 501, "T", "C", 0.2, 0.1, 0.6),
        ("1", 1_001, "T", "C", 0.2, 0.1, 0.6),
        ("1", 1_501, "T", "G", 0.2, 0.1, 0.6),
    ])
    manifest = tmp_path / "study.tsv"
    manifest.write_text(_HEADER + _row("lifted", vcf, _VCF, "hg19"), encoding="utf-8")
    reference = tmp_path / "lift.variant-ref.tsv.gz"
    result = extract_from_manifest(
        manifest, reference, byte_genome=genome, chain_file=chain, window_size_mb=0.0005,
    )
    assert read_variant_reference(reference, cpras=True).source_lookup == {
        ("1", 1_501, "T", "G"): "1:6001:T:G",
    }
    assert {(row.alid, row.source_key) for row in result.lift_collisions} == {
        ("1:5501:T:C", "1:501:T:C"), ("1:5501:T:C", "1:1001:T:C"),
    }


@pytest.mark.parametrize("existing", [False, True], ids=["new", "overwrite"])
def test_interrupted_v2_append_preserves_destination(
    study: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, existing: bool,
) -> None:
    genome, _manifest, reference, manifest = study
    output = reference.with_name("replacement.tsv.gz")
    previous = gzip.compress(gzip.decompress(reference.read_bytes()), mtime=0)
    if existing:
        output.write_bytes(previous)
        output.chmod(0o640)
    before = set(output.parent.iterdir())
    copy = extract.shutil.copyfileobj
    copied = False

    def interrupt_second_member(source: BinaryIO, target: BinaryIO) -> None:
        nonlocal copied
        if copied:
            target.flush()
            assert read_variant_reference(Path(target.name), cpras=True).alids == ["1:100003:T:C"]
            raise OSError("interrupted after one complete member")
        copy(source, target)
        copied = True

    with monkeypatch.context() as patch:
        patch.setattr(extract.shutil, "copyfileobj", interrupt_second_member)
        with pytest.raises(OSError, match="interrupted after one complete member"):
            extract_from_manifest(manifest, output, byte_genome=genome, window_size_mb=0.000002)
    assert (output.read_bytes() if output.exists() else None) == (previous if existing else None)
    assert set(output.parent.iterdir()) == before

    result = extract_from_manifest(manifest, output, byte_genome=genome, window_size_mb=0.000002)
    assert result.output_path == output
    assert output.read_bytes() != previous
    assert gzip.decompress(output.read_bytes()) == gzip.decompress(previous)
    if existing:
        assert output.stat().st_mode & 0o777 == 0o640


def test_failed_v2_compression_preserves_existing_reference(
    study: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    genome, _manifest, reference, manifest = study
    previous = reference.read_bytes()
    before = set(reference.parent.iterdir())

    def fail_compression(*_args: object, **_kwargs: object) -> None:
        raise OSError("compression failed")

    monkeypatch.setattr(extract, "_write_member", fail_compression)
    with pytest.raises(OSError, match="compression failed"):
        extract_from_manifest(manifest, reference, byte_genome=genome)
    assert reference.read_bytes() == previous
    assert set(reference.parent.iterdir()) == before


@pytest.fixture
def mixed_extraction(tmp_path: Path) -> tuple[Path, Path, Path]:
    genome = write_genome(tmp_path / "grch38.bytes")
    chain = write_collision_chain(tmp_path / "mixed.chain")
    # The lifted deletions land at 100005 and 100007, on opposite sides of a
    # 2 bp target window boundary. Both delete the same A from the chr3 repeat.
    with chain.open("a", encoding="utf-8") as handle:
        handle.write(
            f"chain 1000 chr3 {STRAND_CHAIN_SIZE} + 0 200 "
            f"chr3 {STRAND_CHAIN_SIZE} + 99950 100150 3\n200\n\n"
        )
    lifted = write_vcf(tmp_path / "lifted.vcf", [
        ("1", 501, "T", "C", 0.2, 0.1, 0.6),
        ("1", 1_001, "T", "C", 0.2, 0.1, 0.6),
        ("3", 55, "AA", "A", 0.2, 0.1, 0.6),
        ("3", 57, "AA", "A", 0.2, 0.1, 0.6),
        # #540: lifted to 3:100011, a C, the source's ALT: kept with REF C, and the effect
        # allele C is REF, so the site is re-oriented for ALT T.
        ("3", 61, "T", "C", 0.6, 0.1, 0.25),
    ])
    native = harmonised_ssf(tmp_path / "native.tsv", [
        (("1", 5_501, "T", "C", 0.2, 0.1, 0.6), "10"),
        (("3", 100_006, "AA", "A", 0.2, 0.1, 0.6), "10"),
        (("3", 100_009, "A", "G", 0.2, 0.1, 0.6), "12"),
    ])
    manifest = tmp_path / "mixed.tsv"
    manifest.write_text(
        _HEADER + _row("lifted", lifted, _VCF, "hg19") + _row("native", native, _SSF),
        encoding="utf-8",
    )
    return genome, chain, manifest


#: The refusal of a settlement that drops the lifted 3:61 T/C (#540), whichever process
#: settles it: the Analysis that read it, and the site as its source spells it.
_EXTRACTION_REFUSAL = (
    "Analysis 'lifted': source site 3:61:T:C: 1 lifted SNV(s) dropped as "
    "lift_reference_mismatch carry an allele GRCh38 holds (first: 3:100011, alleles C/T, "
    "GRCh38 C); such a site is kept, its REF taken from GRCh38 (spec §4.0, #540)"
)


@pytest.mark.parametrize(("width", "workers"), [(1.0, 1), (0.000002, 2)])
def test_mixed_v2_extraction_matches_builder_routing_across_target_windows(
    mixed_extraction: tuple[Path, Path, Path], width: float, workers: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    genome, chain, manifest = mixed_extraction
    # A settlement that drops the lifted SNV GRCh38 carries the ALT of is refused, by the
    # serial run and through `ordered_map`'s pool alike, with one message.
    with monkeypatch.context() as patched:
        patched.setattr(
            "opengwasdb.variants.cpra._change_lifted_references", lambda *_args: None
        )
        with pytest.raises(LiftMismatchCarriesAllele) as refused:
            extract_from_manifest(
                manifest, manifest.with_suffix(".refused.tsv.gz"), byte_genome=genome,
                chain_file=chain, window_size_mb=width, n_workers=workers,
            )
    assert str(refused.value) == _EXTRACTION_REFUSAL
    output = manifest.with_suffix(".tsv.gz")
    result = extract_from_manifest(
        manifest, output, byte_genome=genome, chain_file=chain,
        window_size_mb=width, n_workers=workers,
    )
    assert set(result.lift_collisions) == {
        ("1:5501:T:C", "1:501:T:C", ""), ("1:5501:T:C", "1:1001:T:C", ""),
    }
    assert (result.n_variants, result.n_source_keys) == (4, 6)
    frozen = read_variant_reference(output, cpras=True)
    assert frozen.source_lookup == {
        ("1", 5_501, "T", "C"): "1:5501:T:C",
        ("3", 55, "AA", "A"): "3:100004:CA:C",
        ("3", 57, "AA", "A"): "3:100004:CA:C",
        ("3", 61, "T", "C"): "3:100011:C:T",
        ("3", 100_006, "AA", "A"): "3:100004:CA:C",
        ("3", 100_009, "A", "G"): "3:100009:G:A",
    }
    assert set(frozen.reoriented) == {("3", 100_009, "A", "G"), ("3", 61, "T", "C")}

    sources = [row.source for row in read_manifest(manifest)]
    cpra = open_cpra_build(genome)
    try:
        routing = route.route_variants(
            sources, route.LiftedUnion(chain), cpra=CpraSettlement.noted(cpra.genome),
            union=route.UnionOptions(window_size_mb=width), n_workers=workers,
        )
    finally:
        cpra.genome.close()
    assert set(result.lift_collisions) == set(routing.lift_drops.sources)
    axis = routing.cpras
    assert frozen.alids == axis
    table = routing.table([axis])
    assert len(table) == len(frozen.source_lookup)
    for site, cpra_key in frozen.source_lookup.items():
        entry = table.entry(site)
        assert entry is not None
        assert axis[entry.target] == cpra_key
        assert entry.effect_is_alt == (site not in frozen.reoriented)
    assert table.entry(("1", 501, "T", "C")) is None
    assert table.entry(("1", 1_001, "T", "C")) is None


def test_a_frozen_source_effect_orientation_must_agree_with_settlement(
    tmp_path: Path, study: tuple[Path, Path, Path, Path],
) -> None:
    genome, manifest, reference, _ = study
    with gzip.open(reference, "rt", encoding="utf-8") as handle:
        original = handle.read()
    text = original.replace("\t1:100009:A:G\t1:100009:A:G\n", "\t1:100009:A:G\t\n")
    assert text != original
    with gzip.open(reference, "wt", encoding="utf-8") as handle:
        handle.write(text)
    store = tmp_path / "s.opengwasdb"
    with pytest.raises(ValueError, match="route for 1:100009:A:G disagrees.*flip=True"):
        hybrid.build_hybrid_from_vcf_manifest(
            manifest, store, variant_reference=reference, byte_genome=genome,
            store_id="s", release_id="r", dbsnp=dbsnp_writer_table(tmp_path / "dbsnp", genome),
        )
    assert not store.exists()


def test_a_v2_reference_keeps_a_lifted_indels_source_locus(tmp_path: Path) -> None:
    """chr3 is lifted by the identity chain. Beside the indel, an SNV whose declared REF T
    GRCh38 does not carry but whose ALT C it does (100011) is kept at 3:100011:C:T, signed
    for T: z = -(0.6 / 0.1), EAF 1 - 0.25 (#540); one GRCh38 carries neither allele of (C
    at 100015) is dropped as lift_reference_mismatch."""
    genome = primary_genome(tmp_path / "grch38.bytes")
    chain = write_two_strand_chain(tmp_path / "fixture.chain")
    vcf = write_vcf(tmp_path / "lift.vcf", [
        ("3", 100_007, "AA", "A", 0.2, 0.1, 0.6),
        ("3", 100_011, "T", "C", 0.6, 0.1, 0.25),
        ("3", 100_015, "A", "G", 0.7, 0.1, 0.5),
    ])
    manifest = tmp_path / "study.tsv"
    manifest.write_text(_HEADER + _row("lifted", vcf, _VCF, "hg19"), encoding="utf-8")
    reference = tmp_path / "lift.variant-ref.tsv.gz"
    result = extract_from_manifest(manifest, reference, byte_genome=genome, chain_file=chain)
    assert result.n_variants == result.n_source_keys == 2
    assert read_variant_reference(reference, cpras=True).source_lookup == {
        ("3", 100_007, "AA", "A"): "3:100004:CA:C",
        ("3", 100_011, "T", "C"): "3:100011:C:T",
    }
    store = tmp_path / "lifted.opengwasdb"
    hybrid.build_hybrid_from_vcf_manifest(
        manifest, store, variant_reference=reference, byte_genome=genome,
        chain_file=chain, store_id="s", release_id="r",
        dbsnp=dbsnp_writer_table(tmp_path / "dbsnp", genome),
    )
    assert_values(
        values(store),
        {"3:100004:CA:C": ("lifted", 2.0, 0.6), "3:100011:C:T": ("lifted", -6.0, 0.75)},
    )
    assert source_cpras(store) == {
        "3:100004:CA:C": "3:100007:AA:A", "3:100011:C:T": "3:100011:C:T",
    }
    assert dropped(store) == {"lifted": {"lift_reference_mismatch": 1}}
    summary = json.loads((admission_record_for(store) / "admission.json").read_text("utf-8"))
    assert [row["lift_reference_changed"] for row in summary["analyses"]] == [1]


def test_cpra_hybrid_resume_reuses_the_recorded_axis_and_admission(
    tmp_path: Path, study: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    genome, manifest, reference, _ = study
    store = tmp_path / "resumed.opengwasdb"
    table = dbsnp_writer_table(tmp_path / "dbsnp", genome)

    def interrupted(*_args: object) -> None:
        raise RuntimeError("interrupted before publication")

    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "_finalise_store", interrupted)
        with pytest.raises(RuntimeError, match="interrupted before publication"):
            hybrid.build_hybrid_from_vcf_manifest(
                manifest, store, variant_reference=reference, byte_genome=genome,
                store_id="s", release_id="r", checkpoint=True, dbsnp=table,
            )
    hybrid.resume_hybrid_build(hybrid.checkpoint_dir_for(store))
    assert_values(values(store), _PANEL | _OVERFLOW)
    _assert_panel_and_manifests(store, genome)
    _assert_build_input_digests(store, reference, None)


def _assert_build_input_digests(
    store: Path, variant_reference: Path | None, reference_panel: Path | None,
) -> None:
    """Every fresh Hybrid build, an ordinary 0.4.0 one included, records the SHA-256 of
    its Variant Reference and reference panel in `build_inputs` (ADR 0112 §3), which an
    Increment's attestation is then held to."""
    recorded = json.loads((store / "manifest.json").read_text())["provenance"]["build_inputs"]
    assert recorded == {
        "variant_reference_sha256": (
            None if variant_reference is None else compute_file_sha256(variant_reference)
        ),
        "reference_panel_sha256": (
            None if reference_panel is None else compute_file_sha256(reference_panel)
        ),
    }


def test_cpra_hybrid_resume_refuses_an_unchecked_recorded_axis(
    tmp_path: Path, study: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    genome, manifest, _reference, _ = study
    panel = tmp_path / "unchecked.txt"
    wrong_ref = "1:100015:A:C"
    panel.write_text(CPRA_MARKER + "\n".join([*_PANEL, wrong_ref]) + "\n", encoding="utf-8")
    store = tmp_path / "resumed.opengwasdb"
    table = dbsnp_writer_table(tmp_path / "dbsnp", genome)

    def interrupted(*_args: object) -> None:
        raise RuntimeError("interrupted before publication")

    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "require_axis_cpras", lambda *_args, **_kwargs: None)
        patch.setattr(hybrid, "_finalise_store", interrupted)
        with pytest.raises(RuntimeError, match="interrupted before publication"):
            hybrid.build_hybrid_from_vcf_manifest(
                manifest, store, variant_reference=panel, byte_genome=genome,
                store_id="s", release_id="r", checkpoint=True, dbsnp=table,
            )
    with pytest.raises(ValueError, match=f"{wrong_ref}.*ref_mismatch"):
        hybrid.resume_hybrid_build(hybrid.checkpoint_dir_for(store))
    assert not store.exists()


@pytest.mark.parametrize("axis", ["reference_panel", "variant_reference"])
@pytest.mark.parametrize("version", [1, 2])
def test_hybrid_refuses_incompatible_versions_before_reading_sources(
    tmp_path: Path, axis: str, version: int,
) -> None:
    genome = primary_genome(tmp_path / "grch38.bytes") if version == 1 else None
    table = dbsnp_writer_table(tmp_path / "dbsnp", genome) if genome is not None else None
    ref = tmp_path / "ref.txt"
    ref.write_text(
        (REFERENCE_FIRST_MARKER if version == 1 else CPRA_MARKER) + "1:100003:T:C\n",
        encoding="utf-8",
    )
    with pytest.raises(UnsupportedReferenceVersion, match=f"version {version}"):
        hybrid.build_hybrid_from_vcf_manifest(
            tmp_path / "missing.tsv", tmp_path / "s.opengwasdb", **{axis: ref},
            byte_genome=genome, store_id="s", release_id="r", dbsnp=table,
        )


def _completed_cells(store: Path, keys: list[str]) -> dict[tuple[int, int], tuple[float, ...]]:
    with open_release(store).query() as query:
        analyses = [a["analysis_id"] for a in query.analyses_table().values()]
        hits = query.lookup(keys, analyses)
    return {
        (int(hits["variant_index"][i]), int(hits["analysis_index"][i])): (
            float(hits["z"][i]), float(hits["se"][i]), float(hits["eaf"][i]),
        )
        for i in range(hits.count)
    }


def test_hybrid_cli_completes_the_shared_cpra_axis(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ogquery.cpra_query import RsidAliasWarning

    from opengwasdb.store.open import RSID_INTEGER_FILENAMES
    from opengwasdb.validation.observed_view import check_observed_view
    from opengwasdb.validation.validate import validate_store
    from tests.test_cpra_completion import _project_on_the_first_eigenvector, write_panel

    write_vcf(tmp_path / "overflow.vcf", [
        ("1", 100_011, "C", "T", -0.2, 0.1, 0.7),
        ("1", 100_015, "C", "A", 0.3, 0.1, 0.45),
    ])
    src = _build_hybrid(tmp_path, study)
    genome = study[0]
    original = _PANEL | _OVERFLOW | {"1:100015:C:A": ("extra", 3.0, 0.45)}
    assert_values(values(src), original)
    panel = write_panel(tmp_path / "ld-panel")
    _project_on_the_first_eigenvector(monkeypatch)

    dest = tmp_path / "completed"
    table = tmp_path / "dbsnp" / "table"
    completed = CliRunner().invoke(app, [
        "complete-hybrid", str(src), str(dest), "--ld-panel", str(panel),
        "--byte-genome", str(genome), "--dbsnp", str(table), "--release-id", "completed",
    ])
    assert completed.exit_code == 0, (completed.output, completed.exception)

    source_keys = list(source_cpras(src))
    completed_keys = source_cpras(dest)
    added = {"1:100016:A:G", "1:100021:A:G"}
    assert set(completed_keys) == set(source_keys) | added
    assert {k: completed_keys[k] for k in source_keys} == source_cpras(src)
    assert all(completed_keys[k] is None for k in added)
    keys = list(completed_keys)
    observed = _completed_cells(src, source_keys)
    found = _completed_cells(dest, keys)
    for (row, analysis), cells in observed.items():
        assert found[keys.index(source_keys[row]), analysis] == cells
    # The panel reports A as EA at 100016 and G as EA at 100021. Both have
    # ALT G, so the LD sign reverses only at the first site.
    for key, sign, eaf in [("1:100016:A:G", -1, 0.8), ("1:100021:A:G", 1, 0.2)]:
        z, _se, actual_eaf = found[keys.index(key), 0]
        assert np.sign(z) == sign
        assert actual_eaf == pytest.approx(eaf, abs=1e-3)

    root, dense = [json.loads((p / "manifest.json").read_text()) for p in (dest, dest / "dense")]
    assert root["release_id"] == dense["release_id"] == "completed"
    assert root["format_version"] == dense["format_version"] == "0.4.0"
    assert root["cpra_normal_form"] == dense["cpra_normal_form"]
    for key in ("reference_sequence", "admission"):
        assert root["provenance"][key] == dense["provenance"][key]
    for manifest in (root, dense):
        assert manifest["provenance"]["source_release_id"] == "r"
    root_completion = root["provenance"]["completion"]
    dense_completion = dense["provenance"]["completion"]
    for key in ("ld_panel_digest", "panel_indels", "panel_snvs_unplaced"):
        assert root_completion[key] == dense_completion[key]
    assert root_completion["panel_snvs_unplaced"]["allele_not_reference"] == 1
    assert root["provenance"]["hybrid"]["n_overflow_associations"] == 1
    mapped = np.load(dest / "dense" / "dense_to_shared.npy")
    panel_keys = [keys[row] for row in mapped]
    assert "1:100011:C:T" in panel_keys and "1:100015:C:A" not in panel_keys
    imputed = open_release(dest / "dense").arrays()["imputed"]
    assert int(imputed[panel_keys.index("1:100011:C:T"), 2]) == 0
    assert all(int(imputed[panel_keys.index(key), 0]) == 1 for key in added)
    assert not list((dest / "dense").glob("variant_*.npy"))
    assert not (dest / "dense" / "variants.tsv.gz").exists()
    check = check_observed_view(src, dest, seed=2)
    assert check.passed, check.failures()
    verdict = validate_store(dest, byte_genome=genome, dbsnp=table)
    assert verdict.ok, verdict.findings
    assert "variant_table.rsid_dbsnp" not in verdict.skipped
    assert RSID_INTEGER_FILENAMES <= {path.name for path in dest.iterdir()}
    assert "dbsnp" not in dense["provenance"]
    provenance = root["provenance"]["dbsnp"]
    assert provenance["variants"] == {"named": 4, "disputed": 1, "absent": 4}
    assert provenance["aliases"] == 3
    with open_release(src).query() as source_query:
        assert source_query.variants(["rs16"]) == {}
    with open_release(dest).query() as query:
        with pytest.warns(RsidAliasWarning, match="identifier=rs116 rsid=rs16"):
            named = query.variants(["rs116"])
        assert [(v["cpra"], v["rsid"]) for v in named.values()] == [("1:100016:A:G", "rs16")]
        assert [r["rsid"] for r in query.variants(["rs12"]).values()] == ["rs12"]
        assert query.variants(["rs13"]) == {}



@pytest.mark.parametrize("provide_genome", [False, True], ids=["missing", "wrong-sequence"])
def test_hybrid_completion_refuses_the_wrong_genome_before_replacing_a_release(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, provide_genome: bool,
) -> None:
    from opengwasdb.completion.genome import ByteGenomeNotTheSources, ByteGenomeRequired
    from tests.test_cpra_completion import _different_genome, _old_destination

    src = _build_hybrid(tmp_path, study)
    dest = _old_destination(tmp_path / "existing")
    args = ["complete-hybrid", str(src), str(dest), "--ld-panel", str(tmp_path / "unused")]
    args.append("--overwrite")
    if provide_genome:
        args.extend(("--byte-genome", str(_different_genome(tmp_path / "different.bytes"))))

    before = set(tmp_path.iterdir())
    result = CliRunner().invoke(app, args)
    expected = ByteGenomeNotTheSources if provide_genome else ByteGenomeRequired
    assert isinstance(result.exception, expected)
    assert (dest / "previous-release").read_bytes() == b"published"
    assert before == set(tmp_path.iterdir())
    assert_values(values(src), _PANEL | _OVERFLOW)



def test_hybrid_completion_requires_the_sources_dbsnp_table(
    study: tuple[Path, Path, Path, Path], tmp_path: Path,
) -> None:
    from tests.dbsnp_writer_fixtures import dbsnp_writer_table
    from tests.test_cpra_completion import _old_destination

    src = _build_hybrid(tmp_path, study)
    dest = _old_destination(tmp_path / "existing")
    args = [
        "complete-hybrid", str(src), str(dest), "--ld-panel", str(tmp_path / "unused"),
        "--byte-genome", str(study[0]), "--overwrite",
    ]
    other = dbsnp_writer_table(tmp_path / "different-dbsnp", study[0], alias=999)
    before = set(tmp_path.iterdir())
    missing = CliRunner().invoke(app, args)
    message = normalize_cli_output(missing.output)
    assert missing.exit_code == 2 and "requires --dbsnp PATH" in message
    mismatched = CliRunner().invoke(app, [*args, "--dbsnp", str(other)])
    message = normalize_cli_output(mismatched.output)
    assert mismatched.exit_code == 2 and "source provenance.dbsnp" in message
    assert "merged SHA-256" in message
    assert (dest / "previous-release").read_bytes() == b"published"
    assert set(tmp_path.iterdir()) == before
    assert_values(values(src), _PANEL | _OVERFLOW)
