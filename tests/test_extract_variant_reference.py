"""Tests for the standalone extract-variant-reference stage (issue #187).

The command is the upstream half of the two-stage single-pass build: it writes
the ``*.variant-ref.tsv.gz`` artifact ``build-dense-vcf --variant-reference``
consumes. These tests cover the artifact's columns, the liftover and
first-named-rsid rules, generic reading across GWAS-VCF / GWAS-SSF / FinnGen,
the CLI surface, and that two stages match one command bit for bit."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from extraction_fixtures import extract_from_manifest
from liftover_fixtures import assert_strand_statistics, strand_vcf_rows, write_two_strand_chain
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.dense.build_vcf import build_dense_from_vcf_manifest
from opengwasdb.query import query_store
from opengwasdb.readers.gwas_ssf import GWAS_SSF_CAPABILITY
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.top_hits import threshold_key
from opengwasdb.validation import validate_store
from opengwasdb.variants.reference import UnmarkedArtifactError
from opengwasdb.variants.routing import extract_variant_reference

# Known hg19 -> hg38 translations (see test_dense_vcf_build.py's docstring).
HG19_POS_1 = 100_000   # identity -> 1:100000, REF=A ALT=G
HG19_POS_2 = 1_000_000  # -> 1:1064620, REF=C ALT=T

HG38_ALID_2 = "1:1064620:C:T"


def _vcf_header() -> str:
    return (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=ES,Number=A,Type=Float,Description="Effect size">\n'
        '##FORMAT=<ID=SE,Number=A,Type=Float,Description="Standard error">\n'
        '##FORMAT=<ID=EZ,Number=A,Type=Float,Description="Z-score">\n'
        '##FORMAT=<ID=AF,Number=A,Type=Float,Description="Allele frequency">\n'
        "##SAMPLE=<ID=STUDY_A,StudyType=Continuous>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSTUDY_A\n"
    )


def _make_vcf(tmp_path: Path, name: str, rows: list[str]) -> Path:
    path = tmp_path / f"{name}.vcf"
    path.write_text(_vcf_header() + "".join(rows), encoding="utf-8")
    return path


def _two_variant_vcf(tmp_path: Path, name: str = "trait_a") -> Path:
    """A VCF with one identity-lift and one genuinely-shifted hg19 variant."""
    return _make_vcf(
        tmp_path,
        name,
        [
            f"1\t{HG19_POS_1}\trs1\tA\tG\t.\tPASS\t.\tES:SE\t2.0:0.5\n",
            f"1\t{HG19_POS_2}\t.\tC\tT\t.\tPASS\t.\tES:SE\t1.5:0.3\n",
        ],
    )


def _write_ssf(path: Path, rows: list[tuple[str, int, str, str, str]]) -> None:
    """A minimal GWAS-SSF file: chromosome, position, other/effect, rsid."""
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(
            "chromosome\tbase_pair_location\tother_allele\teffect_allele\trsid"
            "\tbeta\tstandard_error\n"
        )
        for chrom, pos, other, effect, rsid in rows:
            fh.write(f"{chrom}\t{pos}\t{other}\t{effect}\t{rsid}\t0.1\t0.05\n")




def _make_manifest(
    tmp_path: Path,
    entries: list[tuple[str, Path, str, str]],
    *,
    name: str = "manifest.tsv",
) -> Path:
    """One row per ``(trait_id, source_file, capability, assembly)``.

    ``capability``/``assembly`` empty means the row omits the column so the
    builder's default applies; here both columns are always present for a
    deterministic fixture.
    """
    manifest = tmp_path / name
    lines = [
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\tsource_reader_capability\tsource_assembly"
    ]
    for trait_id, file_path, capability, assembly in entries:
        lines.append(
            f"{trait_id}\t{file_path}\t{trait_id}\t1000\tsd\tdeclared_standardised\t"
            f"\t{capability}\t{assembly}"
        )
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _artifact_text(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return handle.read()


# ── artifact content ─────────────────────────────────────────────────────────


# ── failing loudly ───────────────────────────────────────────────────────────


def test_manifest_with_no_rows_fails_loudly(tmp_path):
    manifest = tmp_path / "empty.tsv"
    manifest.write_text(
        "trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale"
        "\toriginal_sd_method\toriginal_sd\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        ["extract-variant-reference", str(manifest), "--output-path", str(tmp_path / "o.gz")],
    )
    assert isinstance(result.exception, ValueError)
    assert "contains no rows" in str(result.exception)
    with pytest.raises(ValueError, match="no sources"):
        extract_variant_reference([], tmp_path / "out.variant-ref.tsv.gz")


def test_the_command_names_the_manifest_whose_sources_resolve_no_variants(tmp_path):
    """The command, not routing, knows the manifest, so it names it."""
    vcf = _make_vcf(tmp_path, "trait_empty", [])
    manifest = _make_manifest(tmp_path, [("trait_empty", vcf, "", "")])
    out = tmp_path / "out.variant-ref.tsv.gz"

    result = CliRunner().invoke(
        app, ["extract-variant-reference", str(manifest), "--output-path", str(out)]
    )

    assert isinstance(result.exception, ValueError)
    assert str(result.exception) == (
        f"manifest {manifest} yielded no hg38 variants to reference"
    )
    assert not out.exists()


def test_liftover_failure_above_threshold_raises(tmp_path):
    from opengwasdb.build.liftover import LiftoverFailureError

    vcf = _make_vcf(
        tmp_path,
        "trait_bad",
        [
            "1\t200000\t.\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.5\n",
            "1\t300000\t.\tC\tT\t.\tPASS\t.\tES:SE\t0.5:0.2\n",
        ],
    )
    manifest = _make_manifest(tmp_path, [("trait_bad", vcf, "", "")])

    with pytest.raises(LiftoverFailureError):
        extract_from_manifest(
            manifest,
            tmp_path / "out.variant-ref.tsv.gz",
            liftover_failure_threshold=0.01,
        )


# ── genomic windows and hierarchical reduction (issue #188) ──────────────────


def _wide_manifest(tmp_path: Path, *, n_files: int = 4, per_file: int = 8) -> Path:
    """A manifest spanning several windows and with overlapping sources.

    Every file shares ``1:500000`` so the reduction has genuine overlap to
    collapse, and each file's other variants spread over tens of megabases so
    different window sizes partition them differently.
    """
    entries: list[tuple[str, Path, str, str]] = []
    for file_idx in range(n_files):
        rows: list[str] = []
        for j in range(per_file):
            position = 100_000 + j * 3_000_000 + file_idx * 1000
            rsid = f"rs{file_idx}_{j}" if (file_idx + j) % 3 == 0 else "."
            rows.append(f"1\t{position}\t{rsid}\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.5\n")
        rows.append(f"1\t500000\trs_shared_{file_idx}\tC\tT\t.\tPASS\t.\tES:SE\t1.0:0.5\n")
        vcf = _make_vcf(tmp_path, f"wide_{file_idx}", rows)
        entries.append((f"wide_{file_idx}", vcf, "", "hg38"))
    return _make_manifest(tmp_path, entries, name="wide.tsv")


def _many_variant_manifest(
    tmp_path: Path, *, n_files: int = 2, per_file: int = 1_200, name: str = "many.tsv"
) -> Path:
    """A manifest whose sources overlap heavily inside one genomic window.

    Each file carries ``per_file`` distinct positions and every file repeats
    the same positions, so the union is exactly ``per_file`` variants while
    the map reads ``n_files * per_file`` rows. A low ``map_spill_records``
    therefore forces several spills per worker, all routed to one window
    buffer -- the shape issue #194 is about.
    """
    entries: list[tuple[str, Path, str, str]] = []
    for file_idx in range(n_files):
        rows = [
            f"1\t{100_000 + j * 1_000}\t"
            f"{f'rs{file_idx}_{j}' if j % 2 == 0 else '.'}\t"
            f"A\tG\t.\tPASS\t.\tES:SE\t1.0:0.5\n"
            for j in range(per_file)
        ]
        vcf = _make_vcf(tmp_path, f"many_{file_idx}", rows)
        entries.append((f"many_{file_idx}", vcf, "", "hg38"))
    return _make_manifest(tmp_path, entries, name=name)


def _extract_with_spill(
    manifest: Path, artifact: Path, *, n_workers: int, spill_records: int
) -> None:
    """Extract into ``artifact`` with one 200 Mb window and a chosen spill size.

    A single wide window keeps every variant in one window buffer, so a low
    threshold is guaranteed to force spills -- the shape the spill tests need.
    """
    extract_from_manifest(
        manifest,
        artifact,
        n_workers=n_workers,
        window_size_mb=200.0,
        map_spill_records=spill_records,
    )


def _imbalanced_manifest(
    tmp_path: Path, *, huge_rows: int = 400, small_rows: int = 15, n_small: int = 12
) -> Path:
    """One source far larger on disk than many small, overlapping sources.

    The one big source would set the map makespan if it shared a chunk; the
    small sources share the same positions so the reduce has real overlap to
    collapse (issue #195).
    """
    huge = _make_vcf(
        tmp_path,
        "huge",
        [
            f"1\t{100_000 + j * 1_000}\t"
            f"{f'rs_huge_{j}' if j % 2 == 0 else '.'}\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.5\n"
            for j in range(huge_rows)
        ],
    )
    entries: list[tuple[str, Path, str, str]] = [("huge", huge, "", "hg38")]
    for i in range(n_small):
        small = _make_vcf(
            tmp_path,
            f"small_{i}",
            [
                f"1\t{100_000 + j * 1_000}\t"
                f"{f'rs_{i}_{j}' if j % 3 == 0 else '.'}\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.5\n"
                for j in range(small_rows)
            ],
        )
        entries.append((f"small_{i}", small, "", "hg38"))
    return _make_manifest(tmp_path, entries, name="imbalanced.tsv")


def test_window_partition_is_non_overlapping_and_genome_ordered():
    """Issue #188 AC: windows are ``(chromosome, floor(position / size))`` --
    non-overlapping, and comparable in genomic order (2 before 10, X after 22)."""
    from opengwasdb.variants.windows import window_key, window_size_bp

    size_bp = window_size_bp(1.0)
    assert size_bp == 1_000_000
    assert window_key("1", 0, size_bp) == window_key("1", 999_999, size_bp)
    assert window_key("1", 1_000_000, size_bp) != window_key("1", 999_999, size_bp)
    assert window_key("1", 1, size_bp)[0] != window_key("2", 1, size_bp)[0]
    assert window_key("2", 1, size_bp) < window_key("10", 1, size_bp)
    assert window_key("22", 1, size_bp) < window_key("X", 1, size_bp)
    with pytest.raises(ValueError, match="window size must be positive"):
        window_size_bp(0)


def test_reduction_batch_size_below_two_fails_loudly(tmp_path):
    manifest = _wide_manifest(tmp_path)
    with pytest.raises(ValueError, match="reduction batch size must be at least 2"):
        extract_from_manifest(
            manifest,
            tmp_path / "out.variant-ref.tsv.gz",
            n_workers=2,
            reduction_batch_size=1,
        )


def test_cli_map_spill_records_rejects_non_positive(tmp_path):
    manifest = _many_variant_manifest(tmp_path, per_file=8)
    result = CliRunner().invoke(
        app,
        [
            "extract-variant-reference", str(manifest),
            "--output-path", str(tmp_path / "out.variant-ref.tsv.gz"),
            "--map-spill-records", "0",
        ],
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "map spill record count must be at least 1" in str(result.exception)


def test_artifact_is_bit_identical_across_spill_thresholds(tmp_path):
    """Issue #194 AC: the spill threshold changes only how a worker buffers;
    the artifact is bit-for-bit identical for every threshold, including ones
    low enough to force many spills per worker."""
    manifest = _many_variant_manifest(tmp_path)
    n_workers = 1
    baseline: str | None = None
    for spill_records in (5_000_000, 1_000, 500, 50):
        artifact = (
            tmp_path / f"spill-{n_workers}-{spill_records}.variant-ref.tsv.gz"
        )
        _extract_with_spill(
            manifest, artifact, n_workers=n_workers, spill_records=spill_records
        )
        text = _artifact_text(artifact)
        if baseline is None:
            baseline = text
        else:
            assert text == baseline, (n_workers, spill_records)
    assert baseline is not None and len(baseline.splitlines()) > 1_000


# ── size-balanced chunking (issue #195) ──────────────────────────────────────


def test_imbalanced_manifest_artifact_is_identical_across_worker_counts(tmp_path):
    """Issue #195 AC: the size-balanced split never changes the artifact -- it
    is identical to the serial read and across every worker count."""
    manifest = _imbalanced_manifest(tmp_path)
    baseline: str | None = None
    for n_workers in (1, 3):
        artifact = tmp_path / f"imbalanced-{n_workers}.variant-ref.tsv.gz"
        extract_from_manifest(
            manifest, artifact, n_workers=n_workers, window_size_mb=200.0
        )
        text = _artifact_text(artifact)
        if baseline is None:
            baseline = text
        else:
            assert text == baseline, n_workers
    assert baseline is not None and len(baseline.splitlines()) > 400


# ── streaming all-hg38 artifact (issue #196) ────────────────────────────────


def _materialised_union(
    manifest: Path,
    *,
    n_workers: int,
    window_size_mb: float,
    reduction_batch_size: int = 16,
    map_spill_records: int = 5_000_000,
    liftover_failure_threshold: float = 0.01,
) -> tuple[dict, dict[str, str], set]:
    """Pass 1's union held whole in memory, lifted: its site map, its names,
    and the keys its lift re-oriented.

    The names are the independent oracle the build checks its rekey against
    (`expected_rsids_by_routing`), so this needs no private rekey.
    """
    from opengwasdb.layouts.build_manifest import read_manifest
    from opengwasdb.variants.reference import expected_rsids_by_routing
    from opengwasdb.variants.routing.lift import place_union
    from opengwasdb.variants.routing.union import (
        UnionOptions,
        consume_shards,
        materialize_site_union,
    )

    tuples_by_assembly, rsid_by_site = consume_shards(
        [row.source for row in read_manifest(manifest)],
        materialize_site_union,
        n_workers=n_workers,
        options=UnionOptions(window_size_mb, reduction_batch_size, map_spill_records),
        stats=None,
    )
    placed = place_union(
        tuples_by_assembly,
        chain_file=None,
        failure_threshold=liftover_failure_threshold,
    )
    source_lookup = placed.lookup
    return source_lookup, expected_rsids_by_routing(rsid_by_site, source_lookup), placed.reoriented


def _materialising_writer_output(
    manifest: Path,
    *,
    n_workers: int = 2,
    window_size_mb: float = 5.0,
    reduction_batch_size: int = 16,
    map_spill_records: int = 5_000_000,
    liftover_failure_threshold: float = 0.01,
) -> str:
    """The retired materialising path's artifact text, from the same manifest."""
    from opengwasdb.variants.reference import write_variant_reference

    source_lookup, rsid_by_alid, reoriented = _materialised_union(
        manifest,
        n_workers=n_workers,
        window_size_mb=window_size_mb,
        reduction_batch_size=reduction_batch_size,
        map_spill_records=map_spill_records,
        liftover_failure_threshold=liftover_failure_threshold,
    )
    out = Path(manifest).parent / "materialised.variant-ref.tsv.gz"
    write_variant_reference(
        out,
        list(set(source_lookup.values())),
        source_lookup,
        rsid_by_alid,
        window_size_mb=window_size_mb,
        reoriented=reoriented,
    )
    return _artifact_text(out)


def test_all_hg38_manifest_with_no_variants_fails_loudly(tmp_path):
    """Issue #196 AC: an all-hg38 manifest resolving no variants fails before
    writing anything, on the streaming path too."""
    vcf = _make_vcf(tmp_path, "empty_hg38", [])
    manifest = _make_manifest(tmp_path, [("empty_hg38", vcf, "", "hg38")])
    out = tmp_path / "empty.variant-ref.tsv.gz"

    with pytest.raises(ValueError, match="yielded no hg38 variants"):
        extract_from_manifest(manifest, out)
    assert not out.exists(), "a failed streaming extraction must not leave a partial artifact"


def _hg19_hg38_manifest(tmp_path: Path) -> Path:
    """An hg19 source and an hg38 source sharing some pre-lift tuples.

    Some positions lift, some fail, and the first few collide with an hg38 row
    at the same pre-lift string, so the comparison exercises collision dropping,
    liftover failure omission, re-windowing and per-ALID grouping (issue #197).
    """
    positions = [100_000, 1_000_000, 1_500_000, 2_500_000, 4_000_000]
    hg19 = _make_vcf(
        tmp_path,
        "hg19_rows",
        [
            f"1\t{pos}\t"
            f"{f'rs_hg19_{pos}' if pos % 2 == 0 else '.'}"
            f"\tA\tG\t.\tPASS\t.\tES:SE\t1.0:0.5\n"
            for pos in positions
        ],
    )
    hg38 = tmp_path / "hg38_rows.tsv.gz"
    _write_ssf(hg38, [("1", pos, "A", "G", f"rs_hg38_{pos}") for pos in positions[:3]])
    return _make_manifest(
        tmp_path,
        [("hg19", hg19, "", ""), ("hg38", hg38, GWAS_SSF_CAPABILITY, "hg38")],
    )


def test_hg19_and_mixed_streaming_matches_the_materialising_writer(tmp_path):
    """Issue #197 AC: hg19 and mixed artifacts are byte-identical to the retired
    materialising writer's, with windows, batches and spills small enough to split."""
    n_workers, window_size_mb, batch, spill = 1, 1, 2, 3
    manifest = _hg19_hg38_manifest(tmp_path)
    expected = _materialising_writer_output(
        manifest,
        n_workers=n_workers,
        window_size_mb=window_size_mb,
        reduction_batch_size=batch,
        map_spill_records=spill,
        liftover_failure_threshold=1.0,
    )
    actual = tmp_path / f"hg19-{n_workers}-{window_size_mb}-{batch}-{spill}.variant-ref.tsv.gz"

    extract_from_manifest(
        manifest,
        actual,
        n_workers=n_workers,
        window_size_mb=window_size_mb,
        reduction_batch_size=batch,
        map_spill_records=spill,
        liftover_failure_threshold=1.0,
    )

    assert expected.splitlines()[0] == "#opengwasdb-variant-reference\t1"
    assert expected.splitlines()[1] == (
        "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys"
    )
    assert len(expected.splitlines()) > 2
    assert _artifact_text(actual) == expected


#: An artifact as every engine before issue #354 wrote it: no reoriented_keys.
_UNMARKED_ARTIFACT = (
    "#alid\tchromosome\tposition\ta1\ta2\trsid\tsource_keys\n"
    f"{HG38_ALID_2}\t1\t1064620\tC\tT\trs2\t1:{HG19_POS_2}:C:T\n"
)


def test_an_artifact_without_reoriented_keys_is_refused_with_a_re_extract_message(tmp_path):
    """Issue #354: an artifact from an older engine cannot say which keys its
    lift re-oriented, and one written before extraction refused a
    reverse-strand lift may name their ALIDs on the source's strand. Reading
    it as re-orienting nothing would store a wrong sign that looks right, so a
    build refuses it and says to extract it again."""
    old = tmp_path / "old.variant-ref.tsv.gz"
    with gzip.open(old, "wt", encoding="utf-8") as handle:
        handle.write(_UNMARKED_ARTIFACT)
    vcf = _two_variant_vcf(tmp_path)
    manifest = _make_manifest(tmp_path, [("trait_a", vcf, "", "")])
    store = tmp_path / "store.opengwasdb"

    with pytest.raises(UnmarkedArtifactError) as refused:
        build_dense_from_vcf_manifest(
            manifest, store, store_id="s", release_id="r", variant_reference=old
        )

    message = str(refused.value)
    assert str(old) in message
    assert "reoriented_keys" in message
    assert "extract-variant-reference" in message
    assert not store.exists(), "a refused build must leave no release"


def _built_two_pass_and_from_its_artifact(
    tmp_path: Path, manifest: Path, chain: Path, **extraction: Any
) -> tuple[Path, Path, Path]:
    """``manifest`` built two-pass, its Variant Reference extracted, and the
    manifest built again single-pass from that artifact, all through ``chain``.
    Returns the two-pass Store, the artifact and the single-pass Store."""
    two_pass = tmp_path / "two-pass.opengwasdb"
    artifact = tmp_path / "lifted.variant-ref.tsv.gz"
    single_pass = tmp_path / "single-pass.opengwasdb"
    build_dense_from_vcf_manifest(
        manifest, two_pass, store_id="s", release_id="r", chain_file=chain
    )
    extract_from_manifest(manifest, artifact, chain_file=chain, n_workers=2, **extraction)
    build_dense_from_vcf_manifest(
        manifest,
        single_pass,
        store_id="s",
        release_id="r",
        chain_file=chain,
        variant_reference=artifact,
    )
    return two_pass, artifact, single_pass


def test_single_pass_build_from_an_artifact_stores_what_two_pass_stores_on_both_strands(
    tmp_path,
):
    """Issue #354: a Dense build routed by an extracted artifact stores the
    two-pass build's ALIDs and signs. The fixture's reverse-strand rows are
    the cases an artifact naming only pre-lift alleles gets wrong: `2:1000:G:A`
    moves to `2:999001:C:T` at z -2, and the palindromic `2:2000:T:A` keeps
    its ALID `2:998001:A:T` and must still be re-signed."""
    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    vcf = _make_vcf(tmp_path, "strand_rows", strand_vcf_rows())
    manifest = _make_manifest(tmp_path, [("trait", vcf, "", "")])

    two_pass, _artifact, single_pass = _built_two_pass_and_from_its_artifact(
        tmp_path, manifest, chain, window_size_mb=0.05
    )

    with query_store(two_pass) as query:
        assert_strand_statistics(query, "trait")
    with query_store(single_pass) as query:
        assert_strand_statistics(query, "trait")
    _assert_dense_stores_data_identical(two_pass, single_pass)


# ── two-stage build == one command ───────────────────────────────────────────


def _assert_dense_stores_data_identical(reference: Path, candidate: Path) -> None:
    """The stored data (axis, z/se, top hits, analyses) matches exactly.

    ``manifest.json`` is excluded: it carries a ``created_at`` timestamp and
    the axis-origin provenance, which are expected to differ between runs.
    """
    assert validate_store(candidate).ok, validate_store(candidate).errors
    with gzip.open(reference / "variants.tsv.gz", "rt", encoding="utf-8") as handle:
        left_axis = handle.read()
    with gzip.open(candidate / "variants.tsv.gz", "rt", encoding="utf-8") as handle:
        right_axis = handle.read()
    assert left_axis == right_axis
    np.testing.assert_array_equal(
        np.load(reference / "variant_alid_offsets.npy"),
        np.load(candidate / "variant_alid_offsets.npy"),
    )

    left_root = open_store(reference).arrays(mode="r")
    right_root = open_store(candidate).arrays(mode="r")
    for name in ("z", "se"):
        np.testing.assert_array_equal(left_root[name][:], right_root[name][:])
    for threshold in (5e-4, 5e-6, 5e-8):
        key = f"top_hits/{threshold_key(threshold)}"
        for field in ("variant_index", "analysis_index", "z", "se"):
            np.testing.assert_array_equal(left_root[key][field][:], right_root[key][field][:])
    assert (reference / "analyses.tsv").read_text() == (candidate / "analyses.tsv").read_text()


# ── lift collisions (issues #325, #260) ──────────────────────────────────────


