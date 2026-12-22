"""Extraction, routing and Hybrid axes agree on CPRA and ALT-signed values (#517)."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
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
from opengwasdb.store_reader.associations import Cells, DenseGridReader, Status
from opengwasdb.variants.axis import alid_sort_key
from opengwasdb.variants.cpra import LiftMismatchCarriesAllele
from opengwasdb.variants.dbsnp import PROVENANCE, SNV_RSID, DbsnpError, DbsnpRsids
from opengwasdb.variants.reference import (
    CPRA_MARKER,
    REFERENCE_FIRST_MARKER,
    UnsupportedReferenceVersion,
    read_variant_reference,
)
from opengwasdb.variants.routing import route
from opengwasdb.variants.routing.cpra import CpraSettlement
from tests.cli_output import SCORED_TSV_TAIL, normalize_cli_output, tsv_records
from tests.completion_releases import quality_rows
from tests.cpra_stores import (
    analyses_column,
    assert_records_its_observed_floors,
    assert_subset,
    assert_values,
    dropped,
    harmonised_ssf,
    matches_cpra_pin,
    set_analyses_cells,
    source_cpras,
    unharmonised_ssf,
    values,
    without_observed_floors,
    zarr_values,
)
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome, study_dbsnp
from tests.extraction_fixtures import extract_from_manifest
from tests.liftover_fixtures import STRAND_CHAIN_SIZE, write_collision_chain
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
    return _study(tmp_path)



def _study(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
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
        "--byte-genome", str(genome), "--dbsnp", str(study_dbsnp(genome)),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    # Extraction's gzip header records the time it was written, so the digest a build's
    # manifest records of this input would differ each run; without it, the pinned build
    # (`matches_cpra_pin`) is the same each run.
    reference.write_bytes(gzip.compress(gzip.decompress(reference.read_bytes()), mtime=0))
    return genome, manifest, reference, extraction_manifest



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



def _build_subset(store: Path, name: str, path: Path, *flags: str) -> Result:
    return CliRunner().invoke(app, [
        "build-indexed-subset", str(store), name, "--variant-list", str(path),
        "--reference-assembly", "GRCh38", *flags,
    ])



@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[tuple[Path, Path, Path, Path], Path]:
    """The study and the format-0.4.0 Hybrid built from it: read it, never write it."""
    root = tmp_path_factory.mktemp("cpra-hybrid")
    study = _study(root)
    return study, _build_hybrid(root, study)



def test_indexed_subset_hybrid_classifies_requests_on_the_owning_axis(
    tmp_path: Path, built: tuple[tuple[Path, Path, Path, Path], Path],
) -> None:
    store = Path(shutil.copytree(built[1], tmp_path / "hybrid.opengwasdb"))
    assert_values(values(store), _PANEL | _OVERFLOW)
    # The study's Hybrid, built on its Variant Reference, is what the code before #537 wrote.
    matches_cpra_pin("hybrid_study", built[1])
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



@pytest.fixture
def mixed_extraction(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    # Every primary contig, which a dbSNP table is derived against; chr1 and chr3 are
    # `write_genome`'s.
    genome = primary_genome(tmp_path / "grch38.bytes")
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
    return genome, chain, manifest, dbsnp_writer_table(tmp_path / "dbsnp", genome)


#: The refusal of a settlement that drops the lifted 3:61 T/C (#540), whichever process
#: settles it: the Analysis that read it, and the site as its source spells it.
_EXTRACTION_REFUSAL = (
    "Analysis 'lifted': source site 3:61:T:C: 1 lifted SNV(s) dropped as "
    "lift_reference_mismatch carry an allele GRCh38 holds (first: 3:100011, alleles C/T, "
    "GRCh38 C); such a site is kept, its REF taken from GRCh38 (spec §4.0, #540)"
)


def test_mixed_v2_extraction_matches_builder_routing_across_target_windows(
    mixed_extraction: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    genome, chain, manifest, table = mixed_extraction
    # A version-2 extraction keeps and drops by the build's dbSNP table, so it needs one.
    with pytest.raises(DbsnpError, match="--dbsnp and --byte-genome must be supplied together"):
        extract_from_manifest(manifest, manifest.with_suffix(".unnamed.tsv.gz"),
                              byte_genome=genome, chain_file=chain)
    # A settlement that drops the lifted SNV GRCh38 carries the ALT of is refused, by the
    # serial run and through `ordered_map`'s pool alike, with one message.
    for width, workers in ((1.0, 1), (0.000002, 2)):
        with monkeypatch.context() as patched:
            patched.setattr(
                "opengwasdb.variants.cpra._change_lifted_references", lambda *_args: None
            )
            with pytest.raises(LiftMismatchCarriesAllele) as refused:
                extract_from_manifest(
                    manifest, manifest.with_suffix(".refused.tsv.gz"), byte_genome=genome,
                    dbsnp=table, chain_file=chain, window_size_mb=width, n_workers=workers,
                )
        assert str(refused.value) == _EXTRACTION_REFUSAL, (width, workers)
    output = manifest.with_suffix(".tsv.gz")
    result = extract_from_manifest(
        manifest, output, byte_genome=genome, dbsnp=table, chain_file=chain,
        window_size_mb=1.0, n_workers=1,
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
            sources, route.LiftedUnion(chain),
            cpra=CpraSettlement.noted(cpra.genome, DbsnpRsids(table)),
            union=route.UnionOptions(window_size_mb=1.0), n_workers=1,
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
    checkpoint = hybrid.checkpoint_dir_for(store)
    # #536: the table is identified by each file's size and mtime and the SHA-256 its
    # derivation recorded, not re-hashed. A moved mtime is refused, naming the file, and so
    # is a different table at the same path whose receipt agrees with it; neither adopts
    # the stage.
    payload, receipt = table / SNV_RSID, table / PROVENANCE
    stats = {path: path.stat() for path in (payload, receipt)}
    before, recorded = payload.read_bytes(), receipt.read_bytes()
    os.utime(payload, ns=(stats[payload].st_atime_ns, stats[payload].st_mtime_ns + 10**9))
    with pytest.raises(ValueError, match=rf"{SNV_RSID} mtime_ns is"):
        hybrid.resume_hybrid_build(checkpoint)
    assert checkpoint.is_dir() and not store.exists()
    changed = bytearray(before)
    changed[-1] ^= 1
    payload.write_bytes(changed)
    replaced = json.loads(recorded)
    replaced["outputs"][SNV_RSID].update(
        sha256=hashlib.sha256(changed).hexdigest(), mtime_ns=payload.stat().st_mtime_ns,
    )
    receipt.write_text(json.dumps(replaced))
    with pytest.raises(ValueError, match=r"different dbsnp/(provenance\.json|snv_rsid\.npy) "):
        hybrid.resume_hybrid_build(checkpoint)
    assert checkpoint.is_dir() and not store.exists()
    for path, content in ((payload, before), (receipt, recorded)):
        path.write_bytes(content)
        os.utime(path, ns=(stats[path].st_atime_ns, stats[path].st_mtime_ns))
    hybrid.resume_hybrid_build(checkpoint)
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



def test_hybrid_refuses_incompatible_versions_before_reading_sources(tmp_path: Path) -> None:
    for version, axis in ((1, "variant_reference"), (2, "reference_panel")):
        genome = primary_genome(tmp_path / f"grch38-{version}.bytes") if version == 1 else None
        table = (
            dbsnp_writer_table(tmp_path / "dbsnp", genome) if genome is not None else None
        )
        ref = tmp_path / f"ref-{version}.txt"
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
        ("1", 100_015, "C", "A", 0.4, 0.1, 0.45),  # z = 4: inside the 5e-4 tier
    ])
    # z = 7 at the first tag, so the fill vcf holds at 100016 clears the 5e-4 tier: an imputed
    # top hit (the other Analyses' values are the study's).
    write_vcf(tmp_path / "panel.vcf", [
        ("1", 100_003, "T", "C", 0.7, 0.1, 0.2),
        ("1", 100_007, "AA", "A", 0.1, 0.05, 0.3),
        ("1", 100_009, "A", "G", 0.4, 0.1, 0.2),
        ("1", 100_017, "C", "T", 0.3, 0.1, 0.5),
        ("1", 100_013, "CA", "TA", 0.4, 0.2, 0.1),
    ])
    src = _build_hybrid(tmp_path, study)
    genome = study[0]
    original = _PANEL | _OVERFLOW | {
        "1:100003:T:C": ("vcf", 7.0, 0.2), "1:100015:C:A": ("extra", 4.0, 0.45)}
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
    _the_floor_skips_are_summed(dest, json.loads(completed.output.splitlines()[-1]))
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
    codes = open_release(dest / "dense").arrays()["r2_pred"]
    # The crossover is an observation (code 255, no score); an added cell holds its fill's.
    assert int(codes[panel_keys.index("1:100011:C:T"), 2]) == 255
    assert all(0 < int(codes[panel_keys.index(key), 0]) < 255 for key in added)
    assert not list((dest / "dense").glob("variant_*.npy"))
    assert not (dest / "dense" / "variants.tsv.gz").exists()
    check = check_observed_view(src, dest, seed=2)
    assert check.passed, check.failures()
    _a_scored_crossover_is_named_end_to_end(src, dest, tmp_path, panel_keys.index("1:100011:C:T"))
    _every_query_agrees_on_the_score(dest)
    _the_reader_gives_each_fill_its_effective_n_and_se(src, dest)
    verdict = validate_store(dest, byte_genome=genome, dbsnp=table)
    assert verdict.ok, verdict.findings
    _the_floor_is_of_every_association_an_analysis_observes(dest)
    _a_crossover_onto_a_skipped_cell_is_neither_a_skip_nor_a_failure(dest)
    _a_skip_recorded_as_a_failure_s_crossover_fails(dest, genome, table)
    # The Overflow is observed by construction: it holds no mask of either kind (ADR 0026).
    overflow = open_release(dest).arrays()["ragged"]
    assert not {"imputed", "r2_pred"} & set(overflow)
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


def test_a_hybrid_build_records_each_analysis_s_floor_over_both_components(
    built: tuple[tuple[Path, Path, Path, Path], Path], tmp_path: Path,
) -> None:
    """A Hybrid's one `analyses.tsv` records each Analysis's Observed MAF Floor over every
    association it observes (#568): `extra` observes nothing in the Dense Component, so its
    floor is its Overflow's, 0.3 (`1:100011:C:T` at 0.7); vcf's is `1:100013:C:T` at 0.1,
    ssf's `1:100009:G:A` at 0.8. `analyses.observed_maf_floor` judges the two components
    together: each alone would fail `extra` or pass a floor neither holds. The release
    passes every rule; each tampered copy is judged by that rule alone."""
    from opengwasdb.validation.validate import validate_store

    study, store = built
    assert_records_its_observed_floors(store, {"vcf": 0.1, "ssf": 0.2, "extra": 0.3})
    table = store.parent / "dbsnp" / "table"
    assert validate_store(store, byte_genome=study[0], dbsnp=table).ok
    for analysis, floor in (("extra", "0.35"), ("vcf", "0.2")):
        tampered = Path(shutil.copytree(store, tmp_path / f"tampered-{analysis}"))
        set_analyses_cells(tampered, "observed_maf_floor", floor, only=analysis)
        verdict = validate_store(
            tampered, byte_genome=study[0], dbsnp=table, rules={"analyses.observed_maf_floor"}
        )
        assert verdict.failed() == {"analyses.observed_maf_floor"}, verdict.findings
        [finding] = [f.message for f in verdict.of("analyses.observed_maf_floor")]
        assert f"analysis {analysis!r} records observed_maf_floor={floor}, but" in finding


def _one_overflow_decode(source: Path) -> dict[str, int]:
    """The cells of each Overflow plane one windowed decode of the whole Overflow reads, by
    the Store Reader alone: what a completion that reads it once reads (#593)."""
    from benchmarks.benchmark_hybrid_finalisation import counting_source_reads
    from opengwasdb.store_reader.associations import CsrReader

    with counting_source_reads(source) as reads:
        reader = CsrReader.open(source, source="one decode", requires_mask=False)
        for window in reader.windows():
            reader.read(window, expect_spaces=reader.spaces)
    planes = reads.by_plane("overflow")
    total = int(reader.structure.sequence_length)
    assert total > 0 and planes["z"] == planes["se"] == planes["eaf"] == total, (
        "fixture: the Overflow holds associations, and one decode reads each once", planes)
    return planes


#: The Overflow's planes of one entry an association, which only a pass over the
#: associations reads (`offsets` is one an Analysis, `eaf_baseline` one a variant).
_ASSOCIATION_PLANES = frozenset({"variant_index", "z", "se", "eaf", "n", "se_exact"})


def _require_one_overflow_pass(reads: Any, source: Path, name: str) -> None:
    """A completion's reads of its source's Overflow (`counting_source_reads`) make one pass
    over its associations (#593): its decode reads what one windowed decode by the Store
    Reader reads, plane for plane, and no other phase reads a plane of an association."""
    report = json.dumps(reads.report()["overflow"])
    decode = {plane: cells for (component, plane, phase), cells in reads.cells.items()
              if component == "overflow" and phase == "_read_source_overflow"}
    assert decode == _one_overflow_decode(source), (name, report)
    again = {(plane, phase) for (component, plane, phase) in reads.cells
             if component == "overflow" and phase != "_read_source_overflow"
             and plane in _ASSOCIATION_PLANES}
    assert again == set(), (name, report)


def test_a_hybrid_recorded_floor_completes_as_a_derived_one_without_the_pre_passes(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`complete-hybrid` of a source recording its floors (#568) runs neither pre-pass, the
    Dense Component's or the Overflow's; a copy without the column, as built before #568,
    derives the Overflow's in the one decode of the Overflow the completion makes anyway
    (#593) and the Dense Component's in the one pass over the grid that reads its largest N
    (`grid_observations`, #599), and takes the lower. Every source read is counted by
    component, plane and phase: the Overflow is read once, every plane of it, by that
    decode, from either source; only the older one's pass decodes the grid's frequencies
    before the blocks. Both complete to the same
    records, skips, quality rows and arrays, `extra`'s floor its Overflow's 0.3 in each,
    recorded as the completion's: a completed release drops `observed_maf_floor`, an
    Observed-Only release's record."""
    from benchmarks.benchmark_hybrid_finalisation import counting_source_reads
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_cpra_completion import (
        _project_on_the_first_eigenvector,
        analyses_rows,
        floor_passes,
        write_panel,
    )

    src = _build_hybrid(tmp_path, study)
    older = Path(shutil.copytree(src, tmp_path / "older.opengwasdb"))
    without_observed_floors(older)
    panel = write_panel(tmp_path / "ld-panel")
    _project_on_the_first_eigenvector(monkeypatch)
    grid = floor_passes(monkeypatch, dense_complete)
    for name, source in (("recorded", src), ("derived", older)):
        with counting_source_reads(source) as reads:
            result = CliRunner().invoke(app, [
                "complete-hybrid", str(source), str(tmp_path / name), "--ld-panel", str(panel),
                "--byte-genome", str(study[0]), "--dbsnp", str(tmp_path / "dbsnp" / "table"),
                "--release-id", "completed",
            ])
        assert result.exit_code == 0, (name, result.output, result.exception)
        assert grid == ([False] if name == "recorded" else [False, True]), name
        _require_one_overflow_pass(reads, source, name)
        # The Dense fallback, apart: only the older source's pass decodes the grid's
        # frequencies before the blocks, outside every phase that reads it later.
        before = {plane for plane, phases in reads.report().get("dense", {}).items()
                  if "other" in phases}
        assert ("eaf" in before) is (name == "derived"), reads.report()

    recorded, derived = analyses_rows(tmp_path / "recorded"), analyses_rows(tmp_path / "derived")
    assert recorded == derived
    # A Hybrid's completion_quality is its Dense Component's: the Overflow is not imputed.
    assert quality_rows(tmp_path / "recorded" / "dense") == quality_rows(
        tmp_path / "derived" / "dense"
    )
    with closing(sqlite3.connect(tmp_path / "recorded" / "dense" / "index.sqlite")) as db:
        [(skips,)] = db.execute("SELECT SUM(n_below_floor) FROM completion_quality").fetchall()
    assert skips > 0, "fixture: the floors skip targets"
    assert float(recorded["extra"]["completion_observed_maf_floor"]) == pytest.approx(
        0.3, abs=1e-3
    )
    assert {k: r["completion_observed_maf_floor"] for k, r in recorded.items()} == (
        analyses_column(src, "observed_maf_floor")
    )
    assert all("observed_maf_floor" not in row for row in recorded.values())
    for component in (Path("."), Path("dense")):
        assert zarr_values(tmp_path / "recorded" / component) == zarr_values(
            tmp_path / "derived" / component
        ), component


def test_validate_fails_a_hybrid_completion_that_trusted_a_wrong_recorded_floor(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Hybrid completion carries every observation code for code, its crossover's too
    (#390), and no splice added an Analysis, so each applied floor is its observed minimum
    exactly (#568 fix round 2): `vcf`'s recorded 0.10000002384185791, edited to 0.0999 and
    trusted, completes, and validate on the completed release fails `vcf` by name, never
    excused by the Dense plan's half step."""
    from opengwasdb.validation.validate import validate_store
    from tests.test_cpra_completion import _project_on_the_first_eigenvector, write_panel

    src = _build_hybrid(tmp_path, study)
    assert analyses_column(src, "observed_maf_floor")["vcf"] == "0.10000002384185791", "fixture"
    set_analyses_cells(src, "observed_maf_floor", "0.0999", only="vcf")
    _project_on_the_first_eigenvector(monkeypatch)
    table = tmp_path / "dbsnp" / "table"
    result = CliRunner().invoke(app, [
        "complete-hybrid", str(src), str(tmp_path / "completed"),
        "--ld-panel", str(write_panel(tmp_path / "ld-panel")), "--byte-genome", str(study[0]),
        "--dbsnp", str(table), "--release-id", "completed",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    verdict = validate_store(
        tmp_path / "completed", byte_genome=study[0], dbsnp=table,
        rules={"analyses.observed_maf_floor"},
    )
    assert verdict.failed() == {"analyses.observed_maf_floor"}, verdict.findings
    [finding] = [f.message for f in verdict.of("analyses.observed_maf_floor")]
    assert "analysis 'vcf' was completed with completion_observed_maf_floor=0.0999, but" in (
        finding
    )


#: The validation rules on a completion's floors and its skips (#565, #568).
_FLOOR_RULES = frozenset({
    "analyses.observed_maf_floor", "completion.below_floor", "completion.below_floor_total",
    "completion.quality_table",
})


def _two_block_panel(root: Path) -> Path:
    """`test_cpra_completion.write_panel`'s rows over two LD blocks, so a completion can be
    killed between them."""
    from tests.test_cpra_completion import _PANEL, _write_panel_block

    for name, rows in (("100003-100011", _PANEL[:3]), ("100016-100022", _PANEL[3:])):
        _write_panel_block(root, name, rows)
    return root


def _completed_straight_through(
    src: Path, study: tuple[Path, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Result]:
    """The two-block panel, and ``src`` completed against it uninterrupted, at `straight`."""
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    panel = _two_block_panel(tmp_path / "ld-panel")
    _project_on_the_first_eigenvector(monkeypatch)
    straight = tmp_path / "straight"
    done = CliRunner().invoke(app, _complete_hybrid_args(src, straight, panel, study))
    assert done.exit_code == 0, (done.output, done.exception)
    return panel, straight, done


def _complete_hybrid_args(src: Path, dst: Path, panel: Path, study: tuple[Path, ...]) -> list[str]:
    return [
        "complete-hybrid", str(src), str(dst), "--ld-panel", str(panel),
        "--byte-genome", str(study[0]), "--dbsnp", str(dst.parent / "dbsnp" / "table"),
        "--release-id", "completed",
    ]


def _killed(
    monkeypatch: pytest.MonkeyPatch, args: list[str], module: Any, name: str, *, after: int = 0,
) -> Path:
    """Run ``args`` with ``module.name`` raising once it has run ``after`` times, as a kill
    there would; return the checkpoint the completion left (`checkpoint_dir_for`)."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for

    real, calls = getattr(module, name), []

    def killed(*a: object, **k: object) -> object:
        calls.append(1)
        if len(calls) > after:
            raise RuntimeError(f"killed in {name}")
        return real(*a, **k)

    with monkeypatch.context() as kill:
        kill.setattr(module, name, killed)
        interrupted = CliRunner().invoke(app, args)
    assert isinstance(interrupted.exception, RuntimeError), interrupted.output
    assert f"killed in {name}" in str(interrupted.exception)
    assert not Path(args[2]).exists()
    return checkpoint_dir_for(Path(args[2]))


def _resumed(checkpoint: Path) -> dict[str, Any]:
    """`complete-hybrid-resume` of ``checkpoint``, which it removes once it publishes, and
    lets go of its destination."""
    real = checkpoint.resolve()
    resumed = CliRunner().invoke(app, ["complete-hybrid-resume", str(checkpoint)])
    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    assert not checkpoint.exists() and not real.exists()
    _let_go(real)
    return json.loads(resumed.output.splitlines()[-1])


def _let_go(checkpoint: Path) -> None:
    """No run holds the destination ``checkpoint`` is for, and its lock is gone with it."""
    from opengwasdb.completion.hybrid_checkpoint import RunLock

    assert not checkpoint.with_name(f"{checkpoint.name}.lock").exists()
    lock = RunLock(checkpoint)
    lock.acquire()
    lock.release()


@contextlib.contextmanager
def _conflicting(
    monkeypatch: pytest.MonkeyPatch, module: Any, name: str, attempts: list[list[str]],
) -> Iterator[list[Any]]:
    """The first time ``module.name`` runs, each of ``attempts`` -- another `complete-hybrid`
    with ``--overwrite``, a `complete-hybrid-resume` -- is made for the same destination
    while the run holds it (#594 review); their results, in order."""
    results: list[Any] = []
    real = getattr(module, name)

    def contended(*a: Any, **k: Any) -> Any:
        if not results:
            results.extend(CliRunner().invoke(app, args) for args in attempts)
        return real(*a, **k)

    with monkeypatch.context() as patched:
        patched.setattr(module, name, contended)
        yield results


def _refused_as_held(results: list[Any], attempts: int) -> None:
    """Each conflicting invocation refused as the destination being worked, at once."""
    assert len(results) == attempts, "fixture: the conflicts were made"
    for result in results:
        assert isinstance(result.exception, FileExistsError), (result.output, result.exception)
        assert "Another complete-hybrid or complete-hybrid-resume is working" in str(
            result.exception)


def _same_hybrid_release(straight: Path, resumed: Path) -> None:
    """Every array value, `analyses.tsv`, the quality rows and the manifests but for when
    each was written, the crossover's record among them, of the root and its Dense
    Component (`completion_releases.assert_same_release`)."""
    from tests.completion_releases import assert_same_release

    for component, quality in ((Path("."), False), (Path("dense"), True)):
        assert_same_release(straight / component, resumed / component, quality=quality)
        assert zarr_values(straight / component) == zarr_values(resumed / component)
    assert (straight / "analyses.tsv").read_bytes() == (resumed / "analyses.tsv").read_bytes()
    overwritten = json.loads((resumed / "dense" / "manifest.json").read_text())["provenance"][
        "completion"
    ]["crossover_overwritten"]
    assert overwritten["n_missing"][2] == 1, "fixture: the crossover lands on extra's skip"


def test_an_interrupted_hybrid_completion_resumes_to_the_uninterrupted_release(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Hybrid completion killed after its first LD block's checkpoint resumes with
    `complete-hybrid-resume` to the release an uninterrupted run writes (#569), crossover and
    Overflow carry-through included, and its floors and skips validate. `extra` observes
    nothing in the Dense Component, so its Observed MAF Floor is its Overflow's, 0.3 (#565):
    the floors the checkpoint binds are the whole Analysis's, recorded by the build (#568). A
    fresh start is refused while the checkpoint is there, naming the command that resumes it,
    and so is `complete-dense-resume`; a second invocation never discards the first's
    checkpoint. Before it resumes, the resume refuses by name, the checkpoint untouched, what
    only a Hybrid's checkpoint records (its root, its dbSNP files);
    the mismatches a Dense resume refuses are its tests'."""
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.validation.validate import validate_store
    from tests.test_cpra_completion import counting

    src = _build_hybrid(tmp_path, study)
    assert float(analyses_column(src, "observed_maf_floor")["extra"]) == pytest.approx(
        0.3, abs=1e-3
    ), "fixture: extra's floor is its Overflow's"
    panel, straight, done = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    _a_second_invocation_keeps_the_first_s_checkpoint(args, monkeypatch)
    checkpoint = _killed(monkeypatch, args, dense_complete, "_run_block", after=1)
    assert len(list((checkpoint / "blocks").iterdir())) == 1, "fixture: one block of two"
    again = CliRunner().invoke(app, args)
    assert isinstance(again.exception, FileExistsError), again.output
    assert f"Use complete-hybrid-resume {checkpoint} to continue it" in str(again.exception)
    _a_dense_resume_refuses_a_hybrid_checkpoint(checkpoint, src, monkeypatch)
    _a_hybrid_resume_refuses_what_it_must_not_mix(checkpoint, src, panel)
    blocks = counting(monkeypatch, dense_complete, "_run_block")
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    summary = _resumed(checkpoint)
    assert blocks == [1], "the resume runs the block the kill left, and only it"
    _same_hybrid_release(straight, dst)
    _each_crossover_written_once(dst, written, builds)
    assert summary["n_below_floor"] == json.loads(done.output.splitlines()[-1])["n_below_floor"]
    assert summary["n_below_floor"] > 0, "fixture: the floors skip targets"
    # Its arrays, tables and manifests are the uninterrupted run's, which other tests validate
    # whole (test_hybrid_cli_completes_the_shared_cpra_axis): here, the floors and skips.
    verdict = validate_store(
        dst, byte_genome=study[0], dbsnp=tmp_path / "dbsnp" / "table", rules=_FLOOR_RULES,
    )
    assert verdict.ok, verdict.findings
    assert not set(verdict.skipped) & _FLOOR_RULES, verdict.skipped


def test_a_hybrid_completion_of_a_source_built_before_568_resumes_too(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source recording no floor (built before #568): its completion derives each
    Analysis's floor over both components, the Overflow's in its one decode (#593), and
    binds them, with each one's largest N, in its checkpoint; a resume reads both there and
    derives neither again (#599): no pass over the grid, and an Overflow decode that
    summarises nothing, so an Overflow edited to give `extra` another floor changes nothing
    it reads. Killed after a block, or after its whole Dense pass, in the Hybrid's own phases
    (the checkpoint outlives the pass), it resumes to the uninterrupted run's release."""
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.test_cpra_completion import counting, derivations, floor_passes

    src = _build_hybrid(tmp_path, study)
    without_observed_floors(src)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    checkpoint = _killed(monkeypatch, args, dense_complete, "_run_block", after=1)
    real = hybrid_complete._read_source_overflow

    grid = floor_passes(monkeypatch, dense_complete)
    decodes: list[Any] = []

    def kept(*a: Any, **k: Any) -> Any:
        decodes.append(real(*a, **k))
        return decodes[-1]

    monkeypatch.setattr(hybrid_complete, "_read_source_overflow", kept)
    derived = derivations(monkeypatch)
    _resumed(checkpoint)
    assert derived == [], "the resume derived a floor or a largest N again"
    assert grid == [], "the resume read the Dense Component's floors from its checkpoint"
    assert [(d.record.floors, d.record.largest) for d in decodes] == [(None, None)], (
        "one decode of the Overflow, for its columns alone")
    _same_hybrid_release(straight, dst)

    shutil.rmtree(dst)
    checkpoint = _killed(monkeypatch, args, hybrid_complete, "_write_shared_tables_and_overflow")
    assert len(list((checkpoint / "blocks").iterdir())) == 2, "fixture: both blocks"
    blocks = counting(monkeypatch, dense_complete, "_run_block")
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    _resumed(checkpoint)
    assert blocks == [], "the resume runs no block: the pass checkpointed each"
    _same_hybrid_release(straight, dst)
    # The kill came after the Dense pass had written the crossovers, into the staged release
    # the checkpoint keeps (#594): the resume writes none again and builds no Dense index.
    assert (sum(written), builds) == (0, [])

    # Killed with the Hybrid finished, its publication all that is left: the resume decodes
    # nothing and derives nothing; it checks the inputs its checkpoint binds (#594, #599).
    shutil.rmtree(dst)
    checkpoint = _killed(monkeypatch, args, hybrid_checkpoint.Finalisation, "publishing")
    assert grid[-1:] == [True], "fixture: the start derived the floors in its one pass"
    decodes.clear()
    grid.clear()
    derived.clear()
    _resumed(checkpoint)
    assert hybrid_checkpoint.LAST_LEDGER[0].reused[-1] == "hybrid"
    assert (decodes, grid, derived) == ([], [], [])
    _same_hybrid_release(straight, dst)


def _tiny_dense_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Completed Dense planes in two-row shards, one a band: this study's axis in several
    bands, so a completion can be killed between bands and inside one (#594)."""
    from reader_constants import set_reader_constant

    import opengwasdb.layouts.dense.complete as dense_complete
    import opengwasdb.store_reader.layout as layout_module

    set_reader_constant(monkeypatch, layout_module, "DENSE_SHARD_SHAPE", (2, 4))
    set_reader_constant(monkeypatch, layout_module, "DENSE_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "DEFAULT_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "_BAND_ROWS", 2)


def _interrupted(
    monkeypatch: pytest.MonkeyPatch, args: list[str], dst: Path, module: Any, name: str,
    *, after: int = 0, partial: Callable[..., Any] | None = None,
) -> Any:
    """Run ``args`` (`complete-hybrid` or `complete-hybrid-resume`) with ``module.name``
    raising once it has run ``after`` times, as a kill there would -- after ``partial``'s
    share of its work, where given (a partly written group) -- and return the run's ledger.
    Nothing is published."""
    from opengwasdb.completion import hybrid_checkpoint

    real, calls = getattr(module, name), []

    def killed(*a: Any, **k: Any) -> Any:
        calls.append(1)
        if len(calls) > after:
            if partial is not None:
                partial(real, *a, **k)
            raise RuntimeError(f"killed in {name}")
        return real(*a, **k)

    hybrid_checkpoint.LAST_LEDGER.clear()
    with monkeypatch.context() as kill:
        kill.setattr(module, name, killed)
        interrupted = CliRunner().invoke(app, args)
    assert isinstance(interrupted.exception, RuntimeError), (interrupted.output,
                                                             interrupted.exception)
    assert f"killed in {name}" in str(interrupted.exception)
    assert not dst.exists()
    _let_go(dst.parent / f".{dst.name}.checkpoint")
    return hybrid_checkpoint.LAST_LEDGER[0] if hybrid_checkpoint.LAST_LEDGER else None


def _first_plane_only(real: Any, plan: Any, codes: dict[str, Any], r0: int, r1: int) -> None:
    """A band killed after one plane of its rows is written: a partly written group."""
    name = sorted(codes)[0]
    real(plan, {name: codes[name]}, r0, r1)


def _first_removal_only(real: Any, owner: Any, stage: str, path: Path) -> None:
    """The Hybrid's unit killed as it sets a Dense copy aside, the copy moved."""
    real(owner, stage, path)


def _recorded_band_files(checkpoint: Path) -> dict[str, list[int]]:
    """Every recorded band's files, by path in the staged release, with size and mtime."""
    files: dict[str, list[int]] = {}
    for record in sorted((checkpoint / "finalisation" / "bands").glob("band-*.npz")):
        with np.load(record) as data:
            files.update(json.loads(str(data["__files__"])))
    return files


def _published_unrewritten(dst: Path, files: dict[str, list[int]]) -> None:
    """Each of ``files`` is in the published release as it was recorded: a band verified
    once is never written again (its mtime is the first write's)."""
    assert files, "fixture: bands were recorded"
    for name, (size, mtime) in files.items():
        info = (dst / name).stat()
        assert (info.st_size, info.st_mtime_ns) == (size, mtime), name


_RESUME = "complete-hybrid-resume"


def test_a_hybrid_completion_writes_the_same_release_whatever_its_band_height(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#599 round 3: the band write's height is chosen from what a band costs, so a release
    must not depend on it. Bands a shard high and bands three shards high write the same
    release, cell for cell and record for record, crossovers and side tables included."""
    from opengwasdb.layouts.dense import complete as dense_complete

    src = _build_hybrid(tmp_path, study)
    _tiny_dense_shards(monkeypatch)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    z = zarr.open_group(str(straight / "dense" / "data.zarr"), mode="r")["z"]
    assert -(-z.shape[0] // z.shards[0]) >= 4, "fixture: bands a shard high, several"
    monkeypatch.setattr(dense_complete, "_BAND_ROWS", 3 * int(z.shards[0]))
    taller = tmp_path / "taller"
    heights: list[int] = []
    real = dense_complete._write_band

    def recorded(plan: Any, codes: Any, r0: int, r1: int) -> None:
        heights.append(r1 - r0)
        real(plan, codes, r0, r1)

    monkeypatch.setattr(dense_complete, "_write_band", recorded)
    done = CliRunner().invoke(app, _complete_hybrid_args(src, taller, panel, study))
    assert done.exit_code == 0, (done.output, done.exception)
    assert max(heights) == 3 * int(z.shards[0]), "fixture: bands three shards high"
    _same_hybrid_release(straight, taller)


def _two_column_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Completed Dense planes in shards two rows high and two Analyses wide: this study's
    three Analyses in two column shards, its axis in several row shards."""
    from reader_constants import set_reader_constant

    import opengwasdb.layouts.dense.complete as dense_complete
    import opengwasdb.store_reader.layout as layout_module

    set_reader_constant(monkeypatch, layout_module, "DENSE_SHARD_SHAPE", (2, 2))
    set_reader_constant(monkeypatch, layout_module, "DENSE_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "DEFAULT_CHUNK_SHAPE", (1, 2))
    monkeypatch.setattr(dense_complete, "_BAND_ROWS", 2)


def _count_fill_reads(monkeypatch: pytest.MonkeyPatch, module: Any, log: Path) -> None:
    """Log each fill file a band's worker reads: its path, the records read from it, and
    the column shards (two Analyses wide) those records' Analyses fall in."""
    real = module.iter_fill_records

    def counted(path: Path) -> Any:
        n, shards = 0, set()
        for records in real(path):
            n += len(records)
            shards |= {int(a) // 2 for a in records["ai"]}
            yield records
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"{path}\t{n}\t{','.join(map(str, sorted(shards)))}\n")

    monkeypatch.setattr(module, "iter_fill_records", counted)


def test_a_hybrid_completion_writes_the_same_release_whatever_its_column_parts(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#599 review round 2: a band's work is split by column shard as well as by row, so the
    write uses the CPUs it is given. A band in two parts, each a column shard written by a
    worker of its own (the parent writing the band's narrow `n` rows and its record), writes
    the release a band whole writes, cell for cell and record for record, crossovers and side
    tables included; and a run killed inside a part resumes to it."""
    from opengwasdb.layouts.dense import complete as dense_complete

    src = _build_hybrid(tmp_path, study)
    _two_column_shards(monkeypatch)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    z = zarr.open_group(str(straight / "dense" / "data.zarr"), mode="r")["z"]
    assert z.shape[1] == 3 and z.shards[1] == 2, "fixture: two column shards"
    monkeypatch.setattr(dense_complete, "_PART_SHARDS", 1)
    parts: list[tuple[int, int]] = []
    real = dense_complete._write_part

    def spied(plan: Any, codes: Any, r0: int, r1: int, c0: int, c1: int) -> None:
        parts.append((c0, c1))
        real(plan, codes, r0, r1, c0, c1)

    monkeypatch.setattr(dense_complete, "_write_part", spied)
    reads = tmp_path / "fill-reads.tsv"
    _count_fill_reads(monkeypatch, dense_complete, reads)
    gaps = tmp_path / "read-gaps.txt"
    seed = dense_complete._seed_band

    def seeded(plan: Any, r0: int, r1: int, part: Any) -> Any:
        with open(gaps, "a", encoding="utf-8") as fh:  # a file: the parts run in workers
            fh.write(f"{zarr.config.get('array.sharding_coalesce_max_gap_bytes')}\n")
        return seed(plan, r0, r1, part)

    monkeypatch.setattr(dense_complete, "_seed_band", seeded)
    split = tmp_path / "split"
    done = CliRunner().invoke(
        app, [*_complete_hybrid_args(src, split, panel, study), "--n-workers", "3"])
    assert done.exit_code == 0, (done.output, done.exception)
    _same_hybrid_release(straight, split)
    # Review round 4: a part reads its source cells as a banded pass does, a shard's byte
    # ranges one by one, never coalesced across its other parts' chunks between them.
    from opengwasdb.store.arrays import BAND_COALESCE_GAP_BYTES

    seen = gaps.read_text(encoding="utf-8").split()
    assert seen and set(seen) == {str(BAND_COALESCE_GAP_BYTES)}, seen
    # Review round 3: each part reads its own Analyses' fills, not its band's every fill.
    # The merge routes them by band and column shard, so each fill file is read once, by
    # the part whose columns hold every record in it.
    read = [line.split("\t") for line in reads.read_text(encoding="utf-8").splitlines()]
    assert sum(int(n) for _, n, _ in read) > 0, "fixture: the parts read fills"
    paths = [path for path, _, _ in read]
    assert len(paths) == len(set(paths)), "a fill file read once"
    assert all(len(set(shards.split(","))) == 1 for _, _, shards in read if shards), (
        "a fill file holds one column shard's records")
    reads.unlink()

    killed = tmp_path / "killed"
    _interrupted(monkeypatch, _complete_hybrid_args(src, killed, panel, study), killed,
                 dense_complete, "_write_part", after=3)
    assert set(parts) == {(0, 2), (2, 3)}, "fixture: each band written in two parts"
    from opengwasdb.completion.checkpoint import checkpoint_dir_for

    _resumed(checkpoint_dir_for(killed))
    _same_hybrid_release(straight, killed)


def test_a_hybrid_completion_remaps_its_overflow_in_runs_across_workers(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#599 review: the Overflow's remap onto the shared axis and its spill run in runs of
    Analyses across the workers, each spilling to files of its own, which the rebuild's
    writer adopts in Analysis order: the release is the one-process rebuild's."""
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    cut = hybrid_complete.analysis_runs
    offsets = np.array([0, 0, 5, 6, 6, 30, 31])
    assert cut(offsets, 5) == [(0, 2), (2, 4), (4, 5), (5, 6)]
    assert cut(offsets, 100) == [(0, 6)] and cut(offsets, 1)[-1] == (5, 6)
    src = _build_hybrid(tmp_path, study)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    monkeypatch.setattr(hybrid_complete, "analysis_runs",
                        lambda offsets, _: [(a, a + 1) for a in range(len(offsets) - 1)])
    runs: list[list[tuple[int, int]]] = []
    real = hybrid_complete.banded_pass

    def spied(work: Any, cut: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(work, hybrid_complete._RemapRun):
            runs.append(list(cut))
        return real(work, cut, *args, **kwargs)

    monkeypatch.setattr(hybrid_complete, "banded_pass", spied)
    spread = tmp_path / "spread"
    done = CliRunner().invoke(
        app, [*_complete_hybrid_args(src, spread, panel, study), "--n-workers", "3"])
    assert done.exit_code == 0, (done.output, done.exception)
    assert runs and len(runs[0]) >= 3, "fixture: the remap ran in several runs"
    _same_hybrid_release(straight, spread)


def test_a_band_is_as_many_whole_shards_as_its_measured_cost_fits() -> None:
    """#599 round 3: a band is whole shards (a band ending inside one would read-modify-write
    it), as many as keep its worker's measured bytes (`_band_bytes`) within the target, one
    at least: the pool then runs as many bands as memory holds, however wide the grid."""
    from opengwasdb.layouts.dense import complete as dense_complete

    rows = dense_complete.completion_band_rows
    target, cap = dense_complete._BAND_TARGET_BYTES, dense_complete._BAND_ROW_CAP
    assert rows(100_000, 3_317) == 100_000, "OGS-00011's width: one shard"
    # A narrow grid keeps the bands it had (#247), so its pool still spreads them across the
    # workers: a 2-Analysis Hybrid's 20.6 M rows in 103 bands, not in one.
    assert rows(100_000, 2) == 200_000, "OGS-00033's 2 Analyses: two shards, as before"
    for shard, width in ((100_000, 3_317), (100_000, 64), (1_000, 955), (1_000, 2)):
        band = rows(shard, width)
        assert band % shard == 0 and band >= shard, (shard, width, band)
        assert band == shard or (dense_complete._band_bytes(width, band) <= target
                                 and band <= cap)
        assert (dense_complete._band_bytes(width, band + shard) > target
                or band + shard > cap), (shard, width, band)


def test_a_hybrid_completion_killed_in_its_dense_bands_reuses_every_recorded_band(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Killed between bands, then inside one after a plane of it was written, then before
    the side tables, in the Dense records and before the Dense Top-Hit Index, and resumed each
    time (#594): every
    band recorded is reused, verified by size and mtime and never written again; the band a
    kill fell in is discarded and written whole; each crossover is written by the run that
    writes its band; and the release is the uninterrupted run's, cell for cell and record for
    record, its Dense Top-Hit Index built once, by the run that publishes."""
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_cpra_completion import counting

    src = _build_hybrid(tmp_path, study)
    _tiny_dense_shards(monkeypatch)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    z = zarr.open_group(str(straight / "dense" / "data.zarr"), mode="r")["z"]
    n_bands = -(-z.shape[0] // z.shards[0])
    assert n_bands >= 4, "fixture: several bands"
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    checkpoint = Path(str(dst.parent / f".{dst.name}.checkpoint"))
    resume = [_RESUME, str(checkpoint)]

    # A conflicting overwrite or resume while the run holds its destination is refused at
    # once, and the checkpoint it would have discarded is the run's (#594 review).
    # The destination is what is held, however the checkpoint is spelt.
    spelt = tmp_path / "spelt-otherwise"
    spelt.symlink_to(checkpoint, target_is_directory=True)
    conflicts = [[*args, "--overwrite"], resume, [_RESUME, str(spelt)]]
    with _conflicting(monkeypatch, dense_complete, "_merge_checkpoint_fills", conflicts) as held:
        ledger = _interrupted(monkeypatch, args, dst, dense_complete, "_complete_band", after=1)
    _refused_as_held(held, 3)
    assert ledger.reused == [] and len(_recorded_band_files(checkpoint)) > 0
    first = _recorded_band_files(checkpoint)

    ledger = _interrupted(monkeypatch, resume, dst, dense_complete, "_write_band", after=1,
                          partial=_first_plane_only)
    assert ledger.reused == ["dense_merge"] and ledger.bands_reused == 1
    ledger = _interrupted(monkeypatch, resume, dst, dense_complete, "_write_side_arrays")
    # The band killed with one plane written: its shard discarded, the band written whole.
    assert ledger.bands_reused == 2 and ledger.discarded_files >= 1
    assert ledger.bands_written == 0, "killed before the band write's record"
    assert "dense_bands" in ledger.replayed
    # Killed in the Dense records' unit, after it removed the fill shards: the one removal a
    # unit makes for good, which its replay makes again (#594 review).
    ledger = _interrupted(monkeypatch, resume, dst, dense_complete, "_write_completed_manifest")
    assert ledger.reused == ["dense_merge"] and ledger.bands_reused == n_bands
    assert not (checkpoint / "staged" / "dense" / "fill_shards").exists()
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    ledger = _interrupted(monkeypatch, resume, dst, dense_complete, "_finalise_release")
    assert ledger.reused == ["dense_merge", "dense_bands"] and "dense_records" in ledger.replayed
    assert (sum(written), builds) == (0, []), "every band reused: no crossover written"

    blocks = counting(monkeypatch, dense_complete, "_run_block")
    # Past its side tables, a resume reads each band's counts alone (#594 review): a record
    # whose side-table entries cannot be read still resumes to the same release.
    _side_table_entries_unreadable(checkpoint)
    # Resumed through a symlink to it: the checkpoint it removes once it publishes is the
    # one linked to, and the link, which is not the checkpoint's, is left (#594 review).
    summary = _resumed(spelt)
    assert not checkpoint.exists() and spelt.is_symlink()
    assert summary["n_imputed"] > 0
    assert blocks == [] and builds == [1] and sum(written) == 0
    _same_hybrid_release(straight, dst)
    _published_unrewritten(dst, first)


def _side_table_entries_unreadable(checkpoint: Path) -> None:
    """Every band record's side-table entries and dropped fills -- what only the side tables
    and the fills' log read -- replaced by bytes no array is read from, each record's other
    fields, its counts and files, as they were."""
    import zipfile

    unread = {"dropped", *(f"{t}.{p}" for t in ("z_overflow", "eaf_exceptions", "se_exceptions")
                           for p in ("index", "value"))}
    records = sorted((checkpoint / "finalisation" / "bands").glob("band-*.npz"))
    assert records, "fixture: recorded bands"
    for record in records:
        with zipfile.ZipFile(record) as old:
            members = {info.filename: old.read(info) for info in old.infolist()}
        assert unread <= {name.removesuffix(".npy") for name in members}, sorted(members)
        with zipfile.ZipFile(record, "w") as new:
            for name, data in members.items():
                # The `.npy` magic, then nothing an array is read from: a read raises.
                new.writestr(name, b"\x93NUMPY\x01\x00broken" if name[:-4] in unread else data)

#: `_band_at_work`'s: the real band write, and the descriptor its workers report on.
_BAND_AT_WORK: dict[str, Any] = {}


def _band_at_work(plan: Any, band: int) -> Any:
    """Band 0 written; every later band's worker reports its pid and works on until killed,
    as one mid-band does. Module-level, so the band pool can send it to its workers."""
    import signal

    from tests.test_ordered_pool import report_pid

    if band == 0:
        return _BAND_AT_WORK["real"](plan, band)
    report_pid(_BAND_AT_WORK["report"])
    signal.pause()


def test_a_hybrid_completion_killed_outright_takes_its_band_workers_with_it(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completion with two band workers, its own process killed by SIGKILL while both are
    mid-band, leaves no worker writing or holding its destination (#594 review): both exit
    with it (`killed_with_its_workers`), and a resume started at once is not refused, reuses
    the band recorded before the kill and publishes the uninterrupted run's release."""
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.completion.checkpoint import checkpoint_dir_for
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_hybrid_completion import _band_write_host
    from tests.test_ordered_pool import killed_with_its_workers

    src = _build_hybrid(tmp_path, study)
    _tiny_dense_shards(monkeypatch)
    # Two band workers whatever the host's memory: a small runner's budget, after a long
    # session, would size the pool to one, and the second worker this waits for never starts.
    _band_write_host(monkeypatch, "ample")
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    checkpoint = Path(str(dst.parent / f".{dst.name}.checkpoint"))
    args = [*_complete_hybrid_args(src, dst, panel, study), "--n-workers", "2"]

    def run(report: int) -> None:
        _BAND_AT_WORK.update(real=dense_complete._complete_band, report=report)
        monkeypatch.setattr(dense_complete, "_complete_band", _band_at_work)  # here alone
        CliRunner().invoke(app, args)

    killed_with_its_workers(run, 2, within=120)
    assert not dst.exists() and (checkpoint / "finalisation" / "record.json").is_file()
    _resumed(checkpoint)
    assert hybrid_checkpoint.LAST_LEDGER[0].bands_reused >= 1, "band 0, recorded before"
    _same_hybrid_release(straight, dst)

    # A Python caller that runs the completion on a thread of its own, killed outright.
    threaded = tmp_path / "threaded"

    def on_a_thread(report: int) -> None:
        import threading

        from opengwasdb.completion.ld_panel import PanelSource
        from opengwasdb.completion.options import CompletionOptions
        from opengwasdb.layouts.hybrid.complete import complete_hybrid_store

        _BAND_AT_WORK.update(real=dense_complete._complete_band, report=report)
        monkeypatch.setattr(dense_complete, "_complete_band", _band_at_work)  # here alone
        caller = threading.Thread(target=complete_hybrid_store, args=(
            src, threaded, PanelSource(str(panel), "EUR", None),
            CompletionOptions(release_id="completed", n_workers=2),
        ), kwargs={"byte_genome": study[0], "dbsnp": tmp_path / "dbsnp" / "table"})
        caller.start()
        caller.join()

    killed_with_its_workers(on_a_thread, 2, within=120)
    _resumed(checkpoint_dir_for(threaded))
    _same_hybrid_release(straight, threaded)

    interrupted = tmp_path / "interrupted"
    _interrupted_as_it_takes_a_band(
        [*_complete_hybrid_args(src, interrupted, panel, study), "--n-workers", "2"],
        monkeypatch)
    _resumed(checkpoint_dir_for(interrupted))
    _same_hybrid_release(straight, interrupted)


def _band_held(plan: Any, band: int) -> Any:
    """Band 0 written; every later band's worker reports its pid and waits for the test's
    word before it writes its band, as one mid-band when the run is interrupted does."""
    import select

    from tests.test_ordered_pool import report_pid

    if band:
        report_pid(_BAND_AT_WORK["report"])
        select.select([_BAND_AT_WORK["go"]], [], [])
    return _BAND_AT_WORK["real"](plan, band)


def _interrupted_as_it_takes_a_band(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """The real CLI given ``args`` (two band workers) in a process of its own, sent SIGINT --
    Ctrl-C -- while it takes band 0's outcome, both workers mid-band, and again as it waits
    on them (#594 review). The second is held back while they finish their bands: the run
    hands its staged release back to its checkpoint, and lets go of its destination, only
    once neither worker lives -- at each, the test sees every worker gone -- so none writes
    to a release handed back, or after another run takes the destination. The run exits,
    publishing nothing, and leaves its checkpoint to resume."""
    import concurrent.futures
    import logging
    import multiprocessing
    import signal

    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_ordered_pool import _alive, _Lines, stopped

    report_r, report_w = os.pipe()
    go_r, go_w = os.pipe()
    real_progress, real_release = dense_complete.log_progress, hybrid_checkpoint.RunLock.release
    real_hand_back = hybrid_checkpoint.hand_back
    real_shutdown = concurrent.futures.ProcessPoolExecutor.shutdown
    taken: list[bool] = []

    def say(*words: object) -> None:
        os.write(report_w, " ".join(map(str, words)).encode() + b"\n")

    def taking(log: Any, phase: str, *a: Any, **k: Any) -> None:
        if phase == dense_complete.BAND_PHASE:
            taken.append(True)
            say("taking")
            signal.pause()
        real_progress(log, phase, *a, **k)

    def joining(pool: Any, *a: Any, **k: Any) -> None:
        if taken:
            say("joining")
        real_shutdown(pool, *a, **k)

    def alive() -> list[int]:
        return [p.pid for p in multiprocessing.active_children()]

    def handing_back(checkpoint: Path, work: Path) -> bool:
        say("handed back", *alive())
        return real_hand_back(checkpoint, work)

    def releasing(lock: Any) -> None:
        if lock.fd is not None:
            say("released", *alive())
        real_release(lock)

    class Held(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            say("held")

    def run() -> None:
        _BAND_AT_WORK.update(real=dense_complete._complete_band, report=report_w, go=go_r)
        monkeypatch.setattr(dense_complete, "_complete_band", _band_held)  # here alone
        monkeypatch.setattr(dense_complete, "log_progress", taking)
        monkeypatch.setattr(concurrent.futures.ProcessPoolExecutor, "shutdown", joining)
        monkeypatch.setattr(hybrid_checkpoint, "hand_back", handing_back)
        monkeypatch.setattr(hybrid_checkpoint.RunLock, "release", releasing)
        logging.getLogger("opengwasdb.build.ordered_pool").addHandler(Held())
        app(args, prog_name="opengwasdb")

    child = multiprocessing.get_context("fork").Process(target=run)
    child.start()
    os.close(report_w)
    lines = _Lines(report_r)
    workers: set[int] = set()

    def said(*first: str) -> Callable[[list[str]], bool]:
        return lambda seen: any(line.split(" ")[0] in first for line in seen)

    try:
        lines.until(lambda seen: "taking" in seen
                    and len({line for line in seen if line.isdigit()}) >= 2, within=120)
        workers = {int(line) for line in lines.seen if line.isdigit()}
        os.kill(child.pid, signal.SIGINT)
        lines.until(said("joining"), within=120)
        assert all(_alive(pid) for pid in workers), "fixture: both workers mid-band"
        os.kill(child.pid, signal.SIGINT)
        lines.until(said("held", "handed", "released"), within=120)
        early = [line for line in lines.seen if line.startswith(("handed", "released"))]
        assert not early, f"{early} as workers {sorted(workers)} were mid-band"
        os.write(go_w, b"go")
        lines.until(said("released"), within=120)
        let_go = [line for line in lines.seen if line.startswith(("handed", "released"))]
        assert let_go == ["handed back", "released"], (
            f"let go with workers alive: {let_go}; workers {sorted(workers)}")
        assert not [pid for pid in workers if _alive(pid)]
        child.join(120)
        assert child.exitcode not in (0, None), child.exitcode
    finally:
        stopped(child, workers, (report_r, go_r, go_w))
    assert not Path(args[2]).exists()


def test_a_hybrid_completion_killed_in_its_hybrid_phases_reuses_its_dense_pass(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Killed before the merge (nothing recorded but blocks), then in the Hybrid's own phases,
    then after it had set three Dense copies aside, then with the Hybrid finished and unpublished,
    whose staged release a hard kill leaves beside the destination (#594): each resume reuses
    the whole Dense pass once it is recorded -- no block, band, crossover or Dense Top-Hit
    Index again -- puts back what the Hybrid's unit changed, replays it whole, and publishes
    the uninterrupted run's release; one whose record holds the Hybrid finished checks its
    inputs, as every resume does, and publishes it as it is."""
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.test_cpra_completion import counting

    src = _build_hybrid(tmp_path, study)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    checkpoint = Path(str(dst.parent / f".{dst.name}.checkpoint"))
    resume = [_RESUME, str(checkpoint)]

    _interrupted(monkeypatch, args, dst, dense_complete, "_merge_checkpoint_fills")
    assert not (checkpoint / "finalisation").exists() and not (checkpoint / "staged").exists()
    assert len(list((checkpoint / "blocks").iterdir())) == 2, "fixture: both blocks"

    ledger = _interrupted(monkeypatch, resume, dst, hybrid_complete, "_remap_shared_axis")
    assert ledger.reused == [] and (checkpoint / "staged").is_dir()
    _refuses_a_damaged_hybrid_replay(checkpoint, dst)
    blocks = counting(monkeypatch, dense_complete, "_run_block")
    written, builds = _counting_crossovers_and_builds(monkeypatch)
    # Killed setting aside its third Dense copy, the first not also kept as a copy: a
    # variant axis file (`analyses.tsv` and `overview.html` go first, `_drop_dense_copies`).
    ledger = _interrupted(monkeypatch, resume, dst, hybrid_checkpoint.Finalisation, "set_aside",
                          after=2, partial=_first_removal_only)
    assert ledger.reused == ["dense_merge", "dense_bands", "dense_records", "dense_index"]
    assert (blocks, sum(written), builds, ledger.bands_written) == ([], 0, [], 0)
    assert ledger.replayed == [], "killed before the Hybrid's unit changed a file"

    ledger = _interrupted(monkeypatch, resume, dst, hybrid_checkpoint.Finalisation, "publishing")
    assert "hybrid" in ledger.replayed and ledger.restored_files >= 1, "the copy set aside"
    # A hard kill leaves the staged release where the run wrote it, beside the destination.
    record = json.loads((checkpoint / "finalisation" / "record.json").read_text())
    (checkpoint / "staged").rename(dst.parent / record["work"])
    # A finished release is published only as its unit recorded it: a file rewritten since
    # is refused by name, before anything is published (#594).
    finished = dst.parent / record["work"] / "manifest.json"
    stamp = finished.stat()
    os.utime(finished, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
    with pytest.raises(hybrid_checkpoint.FinalisationRefused,
                       match="manifest.json, which a finished unit wrote .* rewritten since"):
        hybrid_complete.resume_hybrid_completion(checkpoint)
    assert not dst.exists() and (checkpoint / "staged" / "manifest.json").is_file()
    finished = checkpoint / "staged" / "manifest.json"
    os.utime(finished, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    _refuses_a_finished_resume(checkpoint, dst, src, monkeypatch)
    _survives_kills_as_it_adopts(checkpoint, dst, src)

    runs = counting(monkeypatch, dense_complete, "_run_completion")
    checks = counting(monkeypatch, hybrid_complete, "check_resumed_pass")
    decoded = counting(monkeypatch, hybrid_complete, "_read_source_overflow")
    # Held through its publication and the removal of its checkpoint (#594 review).
    with _conflicting(monkeypatch, hybrid_complete._ResumedPass, "published",
                      [[*args, "--overwrite"], resume]) as held:
        _resumed(checkpoint)
    _refused_as_held(held, 2)
    assert hybrid_checkpoint.LAST_LEDGER[0].reused[-1] == "hybrid"
    assert (runs, checks, blocks, sum(written), builds) == ([], [1], [], 0, [])
    assert decoded == [], "the source records its floors: no Overflow to decode for them"
    assert list(dst.parent.glob(f".{dst.name}.tmp.*")) == [], "no staging directory left"
    _same_hybrid_release(straight, dst)


def _refuses_a_damaged_hybrid_replay(checkpoint: Path, dst: Path) -> None:
    """A Hybrid unit is replayed only from the Dense pass its markers recorded (#594 review):
    a Dense file the pass wrote and the unit never removes -- the reference EAF and the EAF
    baseline, which no band record lists, and a band's z shard, shrunk -- gone or another
    size is refused by name, the destination untouched and the staged release kept. (The
    copies the unit sets aside are put back, never taken for removed: the replay after the
    kill in `set_aside` below.)"""
    from opengwasdb.completion.hybrid_checkpoint import FinalisationRefused
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion

    staged = checkpoint / "staged"

    def shard_of(plane: str) -> Path:
        found = sorted(p for p in (staged / "dense").rglob("*")
                       if p.is_file() and f"/{plane}/c/" in p.as_posix())
        assert found, f"fixture: a recorded {plane} shard"
        return found[0]

    for path, shrink in ((shard_of("eaf_reference"), False), (shard_of("eaf_baseline"), False),
                         (shard_of("z"), True)):
        kept, stamp = path.read_bytes(), path.stat()
        if shrink:
            path.write_bytes(kept[:-1])
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        else:
            path.unlink()
        with pytest.raises(FinalisationRefused,
                           match=f"{path.relative_to(staged)}, which a finished unit wrote"):
            resume_hybrid_completion(checkpoint)
        assert not dst.exists() and (staged / "dense").is_dir()
        path.write_bytes(kept)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def _hard_killed(checkpoint: Path, module: Any, name: str) -> None:
    """Resume ``checkpoint`` in a forked process killed by SIGKILL as soon as ``module.name``
    returns: no handler runs, as when a job is killed (#594 review)."""
    import multiprocessing
    import signal

    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion

    def run() -> None:
        real = getattr(module, name)

        def then_killed(*a: Any, **k: Any) -> Any:
            out = real(*a, **k)
            os.kill(os.getpid(), signal.SIGKILL)
            return out

        setattr(module, name, then_killed)
        resume_hybrid_completion(checkpoint)

    child = multiprocessing.get_context("fork").Process(target=run)
    child.start()
    child.join(120)
    assert child.exitcode == -signal.SIGKILL, child.exitcode


def _survives_kills_as_it_adopts(checkpoint: Path, dst: Path, src: Path) -> None:
    """A resume killed the moment it has recorded where the checkpoint's staged release is
    going, then two killed the moment they have moved it there, leave a release the one after
    adopts (#594 review): the record names where it is going before it goes, and an empty
    staging directory a kill left before the move is removed. A record
    naming anything but this destination's staging -- the source, the destination itself --
    is refused by name, and nothing it names is moved."""
    import opengwasdb.layouts.hybrid.complete as hybrid_complete
    import opengwasdb.store.open as store_open
    from opengwasdb.completion.hybrid_checkpoint import FinalisationRefused
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion

    record_path = checkpoint / "finalisation" / "record.json"
    _hard_killed(checkpoint, hybrid_complete, "adopting")
    named = dst.parent / json.loads(record_path.read_text())["work"]
    assert (checkpoint / "staged").is_dir() and named.is_dir() and not any(named.iterdir())
    for _ in range(2):
        _hard_killed(checkpoint, store_open, "_adopt_staging_work_dir")
        assert not (checkpoint / "staged").exists() and not dst.exists()
        record = json.loads(record_path.read_text())
        assert (dst.parent / record["work"] / "manifest.json").is_file(), record
    assert not named.exists()
    record = record_path.read_bytes()
    for name in (os.path.relpath(src, dst.parent), dst.name,
                 f".{dst.name}.tmp.x/../{os.path.relpath(src, dst.parent)}"):
        moved = json.loads(record)
        record_path.write_text(json.dumps({**moved, "work": name}))
        with pytest.raises(FinalisationRefused, match="is not this destination's staging"):
            resume_hybrid_completion(checkpoint)
        assert (src / "manifest.json").is_file() and not dst.exists()
    record_path.write_bytes(record)


def _resumed_from_a_checkout(
    checkpoint: Path, tree: Path, *, revised: bool,
) -> subprocess.CompletedProcess[str]:
    """`complete-hybrid-resume` of ``checkpoint`` run by the package copied to ``tree`` --
    an editable checkout moved, or (``revised``) switched to code differing by one byte, its
    size the same -- its installed version, the distribution's metadata, the same (#594
    review)."""
    import opengwasdb

    if not tree.exists():
        shutil.copytree(Path(opengwasdb.__file__).parent, tree / "opengwasdb",
                        ignore=shutil.ignore_patterns("__pycache__"))
    module = tree / "opengwasdb" / "layouts" / "dense" / "complete.py"
    ours, theirs = b'"""Dense Reference Completion', b'"""dense Reference Completion'
    text = module.read_bytes().replace(theirs, ours, 1)
    assert text.startswith(ours), "fixture: the module's first line"
    module.write_bytes(text.replace(ours, theirs, 1) if revised else text)
    run = (
        "import sys, opengwasdb, opengwasdb.version as v; "
        "assert opengwasdb.__file__.startswith(sys.argv[1]), opengwasdb.__file__; "
        "assert v.__version__ == sys.argv[2], v.__version__; "
        "from opengwasdb.cli.main import app; app(sys.argv[3:], prog_name='opengwasdb')"
    )
    return subprocess.run(
        [sys.executable, "-c", run, str(tree), opengwasdb.version.__version__, _RESUME,
         str(checkpoint)],
        cwd=tree, env={**os.environ, "PYTHONPATH": str(tree)}, capture_output=True, text=True,
        timeout=240, check=False,
    )


#: `_run_switched`'s script: a Python process that imports the completion from the checkout
#: it is run from, then sees that checkout switched to code differing by one byte, its size
#: the same -- at once (``before``), as it imputes its first LD block (``in-ld``), or never
#: (``fresh``) -- and runs the CLI given it, under this module's fixture's patches.
_SWITCHED = """
import sys
from pathlib import Path

import pytest

tree, when, *args = sys.argv[1:]
from opengwasdb.layouts.dense import complete as dense  # the band writer, loaded

module = Path(dense.__file__)
assert module.is_relative_to(tree), module
from opengwasdb.cli.main import app
from tests.test_cpra_completion import _project_on_the_first_eigenvector
from tests.test_cpra_hybrid import _tiny_dense_shards

patch = pytest.MonkeyPatch()
_tiny_dense_shards(patch)
_project_on_the_first_eigenvector(patch)
# One worker, as tests/conftest.py runs a completion: the switch below patches this process.
from opengwasdb.cli import main as cli_main

patch.setattr(cli_main, "_completion_workers", lambda n_workers: n_workers or 1)


def switch():
    text = module.read_bytes()
    assert text.startswith(b'\"\"\"Dense Reference Completion'), "fixture: the first line"
    module.write_bytes(text.replace(b'\"\"\"Dense', b'\"\"\"dense', 1))


if when == "before":
    switch()
elif when == "in-ld":
    first = dense._run_block

    def switching(*a, **k):
        if dense._run_block is switching:
            dense._run_block = first
            switch()
        return first(*a, **k)

    patch.setattr(dense, "_run_block", switching)
app(args, prog_name="opengwasdb")
"""


def _run_switched(tree: Path, when: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    """``args`` run by `_SWITCHED`, from a copy of this package at ``tree``, the checkout of
    an editable install (#594 review)."""
    import opengwasdb

    if not (tree / "opengwasdb").exists():
        shutil.copytree(Path(opengwasdb.__file__).parent, tree / "opengwasdb",
                        ignore=shutil.ignore_patterns("__pycache__"))
    repo = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-c", _SWITCHED, str(tree), when, *args], cwd=tree,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (tree, repo, repo / "tests")))},
        capture_output=True, text=True, timeout=240, check=False,
    )


def _refuses_a_checkout_switched_under_a_loaded_writer(
    src: Path, panel: Path, study: tuple[Path, ...], straight: Path, tmp_path: Path,
) -> None:
    """A process that has loaded the band writer from an editable checkout, which is then
    switched to other code -- its installed version the same -- before the run begins, or
    while it imputes its LD blocks, is refused before it records anything of its
    finalisation: the code it runs is not the code its files now hold, so a record bound to
    either would be bound wrongly, and a band it wrote would be reused by the other (#594
    review). Retried in a fresh process, whose code is its files', it publishes the
    uninterrupted release."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for

    for when in ("before", "in-ld"):
        tree, dst = tmp_path / f"switched-{when}", tmp_path / f"switched-{when}-release"
        result = _run_switched(tree, when, _complete_hybrid_args(src, dst, panel, study))
        error = normalize_cli_output(result.stderr)  # as the CLI wrapped and styled it, plain
        assert result.returncode != 0, (when, result.stdout, error[-2000:])
        assert "is not the code this process loaded: layouts/dense/complete.py" in error, error
        checkpoint = checkpoint_dir_for(dst)
        assert not dst.exists() and not (checkpoint / "finalisation").exists()
        if when == "in-ld":
            assert sorted((checkpoint / "blocks").glob("*.npz")), "fixture: blocks, then refused"
        retry = (["complete-hybrid-resume", str(checkpoint)] if checkpoint.exists()
                 else _complete_hybrid_args(src, dst, panel, study))
        done = _run_switched(tree, "fresh", retry)
        assert done.returncode == 0, (when, done.stdout, done.stderr[-3000:])
        _same_hybrid_release(straight, dst)


def _refused_from_a_checkout(
    checkpoint: Path, dst: Path, tree: Path, *, revised: bool, naming: str,
) -> str:
    """`_resumed_from_a_checkout` refused, naming ``naming``, the checkpoint kept; its error."""
    result = _resumed_from_a_checkout(checkpoint, tree, revised=revised)
    error = normalize_cli_output(result.stderr)  # as the CLI wrapped and styled it, plain
    assert result.returncode != 0 and "FinalisationRefused" in error, (result.stdout, error)
    assert f"recorded under other {naming} (" in error, error
    assert not dst.exists() and (checkpoint / "staged").is_dir()
    return error


def _refuses_a_damaged_source_overflow(
    src: Path, refused: Callable[[str], None],
) -> None:
    """The source's Overflow SE shard truncated to two bytes, its mtime kept, then gone: each
    refused by name (``refused``, given the message) before anything recorded is reused,
    as a fresh completion refuses the shard, then put back as it was (#594 review). The
    record holds what the run that began it found of the source's files outside its Dense
    Component; nothing is decoded to check it."""
    shard = src / "data.zarr" / "ragged" / "se" / "c" / "0"
    kept, stamp = shard.read_bytes(), shard.stat()
    assert len(kept) > 2, "fixture: a shard to truncate"
    shard.write_bytes(kept[:2])
    os.utime(shard, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    refused("data.zarr/ragged/se/c/0, which the source held at")
    shard.unlink()
    refused("data.zarr/ragged/se/c/0, which the source held at")
    shard.write_bytes(kept)
    os.utime(shard, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def _refuses_a_finished_resume(
    checkpoint: Path, dst: Path, src: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checkpoint whose record holds the Hybrid finished, its publication all that is left,
    is refused by name, each put back after, the destination untouched and the staged
    release kept (#594): another package version; an Analysis left Observed-Only, or a
    recorded sample size, unlike what the record was made under; a record without a binding
    the resume does not make again (`DERIVED_BINDINGS`); a data file away from the manifest
    truncated, or gone; the source's Overflow damaged since the run read it."""
    import opengwasdb.version
    from opengwasdb.completion.hybrid_checkpoint import FinalisationRefused
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    def refused(message: str) -> None:
        with pytest.raises(FinalisationRefused, match=message):
            hybrid_complete.resume_hybrid_completion(checkpoint)
        assert not dst.exists() and (checkpoint / "staged" / "manifest.json").is_file()

    with monkeypatch.context() as other:
        other.setattr(opengwasdb.version, "__version__", "0.0.0+another")
        refused(r"recorded under other package \(")
    # Its checkout switched to other code, the installed version unchanged (#594 review).
    _refused_from_a_checkout(checkpoint, dst, checkpoint.parent / "checkout", revised=True,
                             naming="implementation")
    _refuses_a_damaged_source_overflow(src, refused)
    params_path = checkpoint / "build_params.json"
    params = params_path.read_bytes()
    for key, value in (
        ("hybrid_completion", {**json.loads(params)["hybrid_completion"],
                               "not_imputed": [{"analysis_id": "extra", "reason": "r"}]}),
        ("analysis_sample_sizes", {"edited": 1}),
    ):
        params_path.write_text(json.dumps({**json.loads(params), key: value}))
        refused(rf"params\.{key} \(")
        params_path.write_bytes(params)
    record_path = checkpoint / "finalisation" / "record.json"
    record = record_path.read_bytes()
    bindings = json.loads(record)["bindings"]
    assert {"axis", "analyses", "crossovers"} <= set(bindings), "fixture: a whole record"
    del bindings["axis"]
    record_path.write_text(json.dumps({**json.loads(record), "bindings": bindings}))
    refused(r"recorded under other axis \(None")
    record_path.write_bytes(record)
    staged = checkpoint / "staged"
    data = sorted(p for p in (staged / "dense").rglob("*") if p.is_file() and "/z/c/" in str(p))
    assert data, "fixture: the Dense z plane's shards"
    kept = data[0].read_bytes()
    stamp = data[0].stat()
    data[0].write_bytes(kept[:-1])
    os.utime(data[0], ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    refused(f"{data[0].relative_to(staged)}, which a finished unit wrote")
    data[0].unlink()
    refused(f"{data[0].relative_to(staged)}, which a finished unit wrote")
    data[0].write_bytes(kept)
    os.utime(data[0], ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def test_a_finalisation_resume_refuses_stale_or_damaged_evidence_by_name(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorded finalisation is reused only as it was recorded, under the inputs it was
    recorded under (#594). Refused by name, each restored after, the staged release kept:
    another package version (the algorithm); an Analysis left Observed-Only that was not
    (an exclusion); a band's shard rewritten since; a band's record torn; markers out of
    sequence; a record of another format; a second run on the checkpoint. The source's own
    changes are refused before anything is adopted, as #569's resume refuses them. The
    checkpoint then resumes to the uninterrupted release; a checkpoint whose release was
    published is refused as spent."""
    import opengwasdb.version
    from opengwasdb.completion.hybrid_checkpoint import FinalisationRefused, RunLock
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion
    from tests.test_cpra_completion import _checkpoint_bytes

    src = _build_hybrid(tmp_path, study)
    _tiny_dense_shards(monkeypatch)
    panel, straight, _ = _completed_straight_through(src, study, tmp_path, monkeypatch)
    dst = tmp_path / "completed"
    args = _complete_hybrid_args(src, dst, panel, study)
    checkpoint = Path(str(dst.parent / f".{dst.name}.checkpoint"))
    _interrupted(monkeypatch, args, dst, dense_complete, "_finalise_release")
    record_dir = checkpoint / "finalisation"
    band_file = sorted(_recorded_band_files(checkpoint))[0]

    def refused(error: type[Exception], message: str) -> None:
        with pytest.raises(error, match=message):
            resume_hybrid_completion(checkpoint)
        assert (checkpoint / "staged").is_dir() and not dst.exists()

    with monkeypatch.context() as other:
        other.setattr(opengwasdb.version, "__version__", "0.0.0+another")
        refused(FinalisationRefused, r"recorded under other package \(")
    params_path = checkpoint / "build_params.json"
    params = params_path.read_bytes()
    edited = json.loads(params)
    edited["hybrid_completion"]["not_imputed"] = [{"analysis_id": "extra", "reason": "r"}]
    params_path.write_text(json.dumps(edited))
    refused(FinalisationRefused, r"params\.hybrid_completion \(")
    # The record binds the code the run completes with, not where it is installed: an
    # editable checkout switched to other code -- its installed version the same -- is
    # refused, a copy of this code elsewhere is not (the exclusion edited above is refused
    # alone).
    tree = tmp_path / "checkout"
    _refused_from_a_checkout(checkpoint, dst, tree, revised=True, naming="implementation")
    moved = _refused_from_a_checkout(checkpoint, dst, tree, revised=False,
                                     naming="params.hybrid_completion")
    assert "implementation" not in moved, moved
    params_path.write_bytes(params)
    _refuses_a_checkout_switched_under_a_loaded_writer(src, panel, study, straight, tmp_path)

    shard = checkpoint / "staged" / band_file
    recorded = shard.stat()
    os.utime(shard, ns=(recorded.st_atime_ns, recorded.st_mtime_ns + 10**9))
    refused(FinalisationRefused, f"{band_file}, which a finished unit wrote .* rewritten since")
    os.utime(shard, ns=(recorded.st_atime_ns, recorded.st_mtime_ns))
    band_record = sorted((record_dir / "bands").glob("band-*.npz"))[-1]
    original = band_record.read_bytes()
    band_record.write_bytes(original[: len(original) // 2])
    refused(FinalisationRefused, f"{band_record} cannot be read")
    band_record.write_bytes(original)
    marker = record_dir / "dense_bands.json"
    kept = marker.read_bytes()
    marker.unlink()
    refused(FinalisationRefused, "markers are torn: dense_records without dense_bands")
    marker.write_bytes(kept)
    record = (record_dir / "record.json").read_bytes()
    (record_dir / "record.json").write_text(json.dumps({**json.loads(record), "format": 0}))
    refused(FinalisationRefused, "record is format 0; this version reads 2")
    (record_dir / "record.json").write_bytes(record)
    holder = RunLock(checkpoint)
    holder.acquire()
    try:
        refused(FileExistsError, "Another complete-hybrid or complete-hybrid-resume")
    finally:
        holder.release()
    _reads_its_checkpoint_only_under_its_lock(checkpoint, dst, monkeypatch)
    # The source's own change is refused before the record is touched, as before #594.
    before = _checkpoint_bytes(checkpoint)
    manifest = src / "manifest.json"
    kept = manifest.read_bytes()
    manifest.write_bytes(kept + b"\n")
    refused(ValueError, "records source_identity=")
    manifest.write_bytes(kept)
    assert _checkpoint_bytes(checkpoint) == before
    _refuses_a_damaged_source_overflow(src, partial(refused, FinalisationRefused))

    _keeps_a_finished_release_its_commit_failed(checkpoint, dst, monkeypatch)
    # Killed the moment its commit has swapped the release in, before its checkpoint goes.
    import opengwasdb.store.open as store_open

    _hard_killed(checkpoint, store_open, "_commit_staged_release")
    _same_hybrid_release(straight, dst)
    assert (record_dir / "publishing.json").exists()
    with pytest.raises(FileExistsError, match="it was published, and the checkpoint is spent"):
        resume_hybrid_completion(checkpoint)
    _same_hybrid_release(straight, dst)
    assert list(dst.parent.glob(f".{dst.name}.tmp.*")) == []


def _reads_its_checkpoint_only_under_its_lock(
    checkpoint: Path, dst: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resume reads its checkpoint once, holding the destination (#594 review): an
    `--overwrite` start that discards the checkpoint, claims one of its own with other
    parameters and is interrupted, all before the resume takes the lock, leaves the resume
    working the replacement it then finds -- here one naming another source, which it
    refuses by name -- never the parameters it was started with. The destination is the
    one the checkpoint is named for (`checkpoint_dir_for`): a record naming another is
    refused, and so is a checkpoint not named for one; each is left as it was."""
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion
    from tests.test_cpra_completion import _checkpoint_bytes

    before = _checkpoint_bytes(checkpoint)
    aside = checkpoint.with_name("discarded-by-the-overwrite")
    original = (checkpoint / "build_params.json").read_bytes()
    params = json.loads(original)
    another = dst.parent / "another-source"
    replacement = {**params, "hybrid_completion": {
        **params["hybrid_completion"], "source_path": str(another)}}
    real, raced = hybrid_checkpoint.RunLock.acquire, []

    def overwritten_first(lock: Any) -> None:
        if not raced:  # the overwrite runs, and is interrupted, before this lock is taken
            raced.append(1)
            checkpoint.rename(aside)
            checkpoint.mkdir()
            (checkpoint / "build_params.json").write_text(json.dumps(replacement))
        real(lock)

    with monkeypatch.context() as patched:
        patched.setattr(hybrid_checkpoint.RunLock, "acquire", overwritten_first)
        with pytest.raises(Exception, match="another-source"):
            resume_hybrid_completion(checkpoint)
    assert raced and not dst.exists() and not another.exists()
    shutil.rmtree(checkpoint)
    aside.rename(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before

    elsewhere = {**params, "hybrid_completion": {
        **params["hybrid_completion"], "dest_path": str(dst.parent / "elsewhere")}}
    (checkpoint / "build_params.json").write_text(json.dumps(elsewhere))
    with pytest.raises(ValueError, match="records the destination .*elsewhere"):
        resume_hybrid_completion(checkpoint)
    (checkpoint / "build_params.json").write_bytes(original)
    renamed = checkpoint.with_name("renamed-checkpoint")
    checkpoint.rename(renamed)
    with pytest.raises(ValueError, match="is not named for a destination"):
        resume_hybrid_completion(renamed)
    renamed.rename(checkpoint)
    assert _checkpoint_bytes(checkpoint) == before and not dst.exists()


def _keeps_a_finished_release_its_commit_failed(
    checkpoint: Path, dst: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resume whose adoption, or whose commit, fails keeps the staged release (#594
    review): adopting it raising leaves it in the checkpoint; another release published at
    the destination meanwhile refuses the commit, and an error in the commit before its swap,
    each hand it back to the checkpoint, the destination as it was; a kill once the record
    says what it is publishing leaves it beside the destination, where the record names it.
    Each time the next resume finds it."""
    import opengwasdb.store.open as store_open
    from opengwasdb.completion import hybrid_checkpoint
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion

    staged = checkpoint / "staged"

    def failing(module: Any, name: str, error: BaseException) -> None:
        def fails(*a: Any, **k: Any) -> Any:
            raise error

        with monkeypatch.context() as patched:
            patched.setattr(module, name, fails)
            with pytest.raises(type(error)):
                resume_hybrid_completion(checkpoint)
        assert (staged / "dense" / "manifest.json").is_file(), f"kept after {name}"
        assert list(dst.parent.glob(f".{dst.name}.tmp.*")) == [] and not dst.exists()

    failing(hybrid_complete, "adopting", OSError("adopting failed"))
    failing(store_open, "_commit_staged_release", KeyboardInterrupt())
    assert (staged / "manifest.json").is_file(), "the commit's: the Hybrid finished"
    interloper = dst / "manifest.json"

    real_commit = store_open._commit_staged_release

    def lost_race(*a: Any, **k: Any) -> Any:
        dst.mkdir()  # another release published at the destination while this one finished
        interloper.write_text("{}")
        return real_commit(*a, **k)

    with monkeypatch.context() as patched:
        patched.setattr(store_open, "_commit_staged_release", lost_race)
        with pytest.raises(FileExistsError, match="another process published"):
            resume_hybrid_completion(checkpoint)
    assert (staged / "manifest.json").is_file() and interloper.read_text() == "{}"
    shutil.rmtree(dst)
    _hard_killed(checkpoint, hybrid_checkpoint.Finalisation, "publishing")
    record = json.loads((checkpoint / "finalisation" / "record.json").read_text())
    assert not staged.exists() and not dst.exists()
    assert (dst.parent / record["work"] / "manifest.json").is_file()


def test_a_resumed_hybrid_completion_keeps_what_it_left_uncompleted_by_name(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--not-imputed` (#579) survives an interruption: the checkpoint records the names and
    reasons, and `complete-hybrid-resume`, which takes no option but the checkpoint, writes
    the release the uninterrupted run with the same names writes, `extra` left Observed-Only
    and its record in both manifests."""
    from opengwasdb.layouts.dense import complete as dense_complete

    src = _build_hybrid(tmp_path, study)
    notes = tmp_path / "not-imputed.json"
    reason = "n column holds study counts (owner, 14 Dec)"
    notes.write_text(json.dumps({"extra": reason}), encoding="utf-8")
    panel = _two_block_panel(tmp_path / "ld-panel")
    from tests.test_cpra_completion import _project_on_the_first_eigenvector

    _project_on_the_first_eigenvector(monkeypatch)
    straight = tmp_path / "straight"
    done = CliRunner().invoke(
        app, [*_complete_hybrid_args(src, straight, panel, study), "--not-imputed", str(notes)]
    )
    assert done.exit_code == 0, (done.output, done.exception)
    dst = tmp_path / "completed"
    args = [*_complete_hybrid_args(src, dst, panel, study), "--not-imputed", str(notes)]
    checkpoint = _killed(monkeypatch, args, dense_complete, "_run_block", after=1)
    _resumed(checkpoint)
    assert analyses_column(dst, "completed_against")["extra"] == ""
    assert analyses_column(dst, "completed_against")["vcf"] != "", "fixture: the others are"
    record = [{"analysis_id": "extra", "reason": reason}]
    for component in (dst, dst / "dense"):
        completion = json.loads((component / "manifest.json").read_text())["provenance"][
            "completion"]
        assert completion["not_imputed"] == record
    _same_hybrid_release(straight, dst)
    # Killed in the Hybrid's own unit, after it recorded the names and rewrote the Dense
    # records for the crossovers (#594): the resume puts both back and writes them once.
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    shutil.rmtree(dst)
    checkpoint = _killed(monkeypatch, args, hybrid_complete, "_write_shared_tables_and_overflow")
    _resumed(checkpoint)
    for component in (dst, dst / "dense"):
        completion = json.loads((component / "manifest.json").read_text())["provenance"][
            "completion"]
        assert completion["not_imputed"] == record
    _same_hybrid_release(straight, dst)


def _counting_crossovers_and_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[int], list[int]]:
    """The crossovers each band write wrote, and the Dense Top-Hit builds, while patched:
    the Dense pass's, and one by the Hybrid under the name it imported the builder as
    before #593 (`build_dense_top_hit_indexes`), so a second build is counted wherever it
    is made. A crossover writer of another name writes none, as far as this counts."""
    from opengwasdb.layouts.dense import complete as dense_complete
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    written: list[int] = []
    real = getattr(dense_complete, "_write_crossovers", None)

    def counted(*args: Any, **kwargs: Any) -> Any:
        assert real is not None
        tables, record = real(*args, **kwargs)
        written.append(0 if record is None else record.n_cells)
        return tables, record

    if real is not None:
        monkeypatch.setattr(dense_complete, "_write_crossovers", counted)
    builds: list[int] = []
    for module, name in ((dense_complete, "build_top_hit_indexes"),
                         (hybrid_complete, "build_dense_top_hit_indexes")):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, _counted(getattr(module, name), builds))
    return written, builds


def _counted(real: Any, calls: list[int]) -> Any:
    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    return counted


def _each_crossover_written_once(release: Path, written: list[int], builds: list[int]) -> None:
    """A resumed completion writes each crossover once, the ones the published release's
    records say it overwrote, and builds the Dense Top-Hit Index once (#593)."""
    overwritten = json.loads((release / "dense" / "manifest.json").read_text())["provenance"][
        "completion"]["crossover_overwritten"]
    crossovers = sum(overwritten["n_imputed"]) + sum(overwritten["n_missing"])
    assert crossovers > 0, "fixture: the completion has crossovers"
    assert (sum(written), builds) == (crossovers, [1])


def _a_second_invocation_keeps_the_first_s_checkpoint(
    args: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two invocations for one destination (ADR 0043): this one passes its check for a
    checkpoint, then another claims the checkpoint before this one's Dense pass does. Without
    `--overwrite` this one is refused, and the other's checkpoint is kept as it was: only the
    caller's `--overwrite` discards a checkpoint (#569 fix round 1)."""
    from opengwasdb.completion.checkpoint import checkpoint_dir_for
    from opengwasdb.layouts.hybrid import complete as hybrid_complete

    checkpoint = checkpoint_dir_for(Path(args[2]))
    real = hybrid_complete._read_source_overflow

    def claimed_meanwhile(*a: Any, **k: Any) -> Any:
        checkpoint.mkdir()
        (checkpoint / "build_params.json").write_text('{"another": "run"}')
        return real(*a, **k)

    with monkeypatch.context() as patched:
        patched.setattr(hybrid_complete, "_read_source_overflow", claimed_meanwhile)
        refused = CliRunner().invoke(app, args)
    assert isinstance(refused.exception, FileExistsError), refused.output
    assert str(checkpoint) in str(refused.exception)
    assert (checkpoint / "build_params.json").read_text() == '{"another": "run"}'
    assert not Path(args[2]).exists()
    shutil.rmtree(checkpoint)


def _a_dense_resume_refuses_a_hybrid_checkpoint(
    checkpoint: Path, src: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`complete-dense-resume` would complete the Dense pass alone and publish no Hybrid, with
    neither the crossover nor the Overflow (#569): it refuses, naming the command that
    resumes it. So it does a Hybrid's Dense pass checkpoint from before #569, left in the
    staged release, which records no Hybrid: rerun `complete-hybrid`. Each refusal reads no
    more than the source's manifest: a release that cannot be opened is refused alike."""
    from opengwasdb.completion.checkpoint import HYBRID_COMPLETION_KEY
    from opengwasdb.layouts.dense import complete as dense_complete
    from tests.test_cpra_completion import _checkpoint_bytes

    def unopenable(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("its arrays cannot be opened")

    before = _checkpoint_bytes(checkpoint)
    older = checkpoint.parent / ".completed.tmp.1.older" / ".dense.checkpoint"
    shutil.copytree(checkpoint, older)
    params = json.loads((older / "build_params.json").read_text())
    params.pop(HYBRID_COMPLETION_KEY)
    (older / "build_params.json").write_text(json.dumps(params))
    with monkeypatch.context() as patched:
        patched.setattr(dense_complete, "open_store", unopenable)
        refused = CliRunner().invoke(app, ["complete-dense-resume", str(checkpoint)])
        assert f"complete-hybrid-resume {checkpoint}" in str(refused.exception), refused
        legacy = CliRunner().invoke(app, ["complete-dense-resume", str(older)])
        assert f"rerun complete-hybrid on {src}" in str(legacy.exception), legacy
    assert _checkpoint_bytes(checkpoint) == before
    shutil.rmtree(older.parent)


def _a_hybrid_resume_refuses_what_it_must_not_mix(
    checkpoint: Path, src: Path, panel: Path,
) -> None:
    """What only a Hybrid's checkpoint binds, changed, is refused by name before any write,
    the checkpoint untouched: the root's manifest and the dbSNP files. Each is restored
    after."""
    from opengwasdb.layouts.hybrid.complete import resume_hybrid_completion
    from tests.test_cpra_completion import _checkpoint_bytes

    before = _checkpoint_bytes(checkpoint)
    edits: list[tuple[Path, bytes, type[Exception], str]] = [
        (src / "manifest.json", b"\n", ValueError, "records source_identity="),
        (src.parent / "dbsnp" / "table" / PROVENANCE, b"\n", DbsnpError, "dbSNP files changed"),
    ]
    for path, appended, error, message in edits:
        original = path.read_bytes()
        path.write_bytes(original + appended)
        try:
            with pytest.raises(error, match=message):
                resume_hybrid_completion(checkpoint)
        finally:
            path.write_bytes(original)
        assert _checkpoint_bytes(checkpoint) == before, path


def _the_floor_is_of_every_association_an_analysis_observes(dest: Path) -> None:
    """Analysis `extra` observes nothing in the source's Dense Component: its observed MAF
    floor is its Overflow's, 0.3 (`1:100011:C:T` at 0.7; `1:100015:C:A` is at 0.45), and the
    Hybrid's one `analyses.tsv` records it (#565). The others' are their grids'."""
    from tests.test_cpra_completion import analyses_rows

    rows = analyses_rows(dest)
    assert not (dest / "dense" / "analyses.tsv").exists()
    floors = {k: row["completion_observed_maf_floor"] for k, row in rows.items()}
    assert float(floors["extra"]) == pytest.approx(0.3, abs=1e-6), floors
    assert float(floors["vcf"]) == pytest.approx(0.1, abs=1e-6), floors
    assert all(row["completion_n_below_floor_total"].isdigit() for row in rows.values())


def _a_crossover_onto_a_skipped_cell_is_neither_a_skip_nor_a_failure(dest: Path) -> None:
    """Analysis `extra`'s floor, 0.3, is above every panel MAF of the block, so the Dense
    pass skipped each of its targets, `1:100011:C:T` (panel MAF 0.2) among them; the
    crossover then folds its Overflow observation into that cell (#565 fix round 1). The
    fold takes it off `extra`'s skips, as it takes an overwritten fill off its imputed
    total, and off nothing else: a skipped cell was never a failed imputation, so the
    manifest's `n_missing_imputation_failed` is the Dense pass's, the panel-row cells left
    missing less the skips."""
    from tests.test_cpra_completion import analyses_rows

    dense = json.loads((dest / "dense" / "manifest.json").read_text())["provenance"]
    overwritten = dense["completion"]["crossover_overwritten"]
    assert overwritten["n_missing"][2] == 1, "fixture: the crossover lands on extra's skip"
    rows = analyses_rows(dest)
    assert rows["extra"]["completion_n_below_floor_total"] == "4"
    component = open_store(dest / "dense")
    arrays = component.arrays(mode="r")
    grid = DenseGridReader.open(arrays, component.manifest.encoding, source="the test")
    on_panel = np.flatnonzero(np.asarray(arrays["on_panel"][...]))
    cells = np.stack(np.meshgrid(on_panel, np.arange(grid.n_analyses), indexing="ij"))
    pairs = Cells.pairs(cells[0].ravel(), cells[1].ravel())
    status = grid.read(pairs, expect_spaces=grid.spaces).status
    missing_on_panel = int((status == Status.MISSING).sum())
    rows = analyses_rows(dest)
    skipped = sum(int(r["completion_n_below_floor_total"]) for r in rows.values())
    assert dense["completion"]["n_missing_imputation_failed"] == missing_on_panel - skipped


def _a_skip_recorded_as_a_failure_s_crossover_fails(dest: Path, genome: Path, table: Path) -> None:
    """The crossover overwrote one of `extra`'s skipped cells, so its one quality row's five
    skips are four held (§20.0: equal, not at most). A record that says the overwritten cell
    was a failure instead, its skips 5 and the Dense failures 4, leaves every total in its
    bounds, and only the crossover's own count of the skips it overwrote can say otherwise
    (#565 fix round 2). Last, as it edits ``dest``."""
    from opengwasdb.validation.validate import validate_store
    from tests.test_cpra_completion import analyses_rows

    assert analyses_rows(dest)["extra"]["completion_n_below_floor_total"] == "4", "fixture"
    lines = (dest / "analyses.tsv").read_text(encoding="utf-8").splitlines()
    names = lines[0].split("\t")
    at, id_at = names.index("completion_n_below_floor_total"), names.index("analysis_id")
    for k, line in enumerate(lines[1:], start=1):
        cells = line.split("\t")
        if cells[id_at] == "extra":
            cells[at] = "5"
        lines[k] = "\t".join(cells)
    (dest / "analyses.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = json.loads((dest / "dense" / "manifest.json").read_text())
    completion = manifest["provenance"]["completion"]
    assert completion["n_missing_imputation_failed"] == 5, "fixture"
    completion["n_missing_imputation_failed"] = 4
    (dest / "dense" / "manifest.json").write_text(json.dumps(manifest, indent=2))
    verdict = validate_store(dest, byte_genome=genome, dbsnp=table)
    assert verdict.failed() == {"completion.below_floor_total"}, verdict.findings
    [finding] = [f.message for f in verdict.of("completion.below_floor_total")]
    assert "analysis 'extra' declares completion_n_below_floor_total=5" in finding


def _the_floor_skips_are_summed(dest: Path, summary: dict) -> None:
    """The CLI summary's `n_below_floor` is the Analyses' recorded skips, summed (#565)."""
    from tests.test_cpra_completion import analyses_rows

    rows = analyses_rows(dest).values()
    assert summary["n_below_floor"] == sum(int(r["completion_n_below_floor_total"]) for r in rows)


#: The panel block's tags (`test_cpra_completion.write_panel`) by CPRA, with the panel's
#: frequency of the allele it reports; `2pq` is the same for either allele.
_PANEL_TAG_EAF = {"1:100003:T:C": 0.8, "1:100004:CA:C": 0.2, "1:100011:C:T": 0.8}


def _the_reader_gives_each_fill_its_effective_n_and_se(src: Path, dest: Path) -> None:
    """Writer -> reader, as Dense and Ragged assert it: through the pinned reader every imputed
    cell's `effective_n` is `sample_size x code / 254` exactly, its `r2_pred` the decoded stored
    code, and its SE `imputed_se`'s from the Analysis's observed tags in the block (a Hybrid's
    Dense Component has no `n` plane: every tag at the reference N) within the SE codec's step.
    `query-analysis --format json` prints both keys as the reader answers them (spec §19)."""
    from opengwasdb.completion.precision import effective_n, imputed_se, se_scale_s

    with open_release(dest).query() as query:
        table = query.analyses_table()
        ids = [row["analysis_id"] for row in table.values()]
        sample = {row["analysis_id"]: float(row["sample_size"]) for row in table.values()}
        cpras = [row["cpra"] for row in query.variants_table().values()]
        found = query.lookup(cpras, ids)
    codes = np.asarray(open_store(dest).dense_component().arrays(mode="r")["r2_pred"][:])
    to_dense = {int(shared): dense for dense, shared in enumerate(
        np.load(dest / "dense" / "dense_to_shared.npy"))}
    with open_release(src).query() as query:
        tags = query.lookup(list(_PANEL_TAG_EAF), ids)
        tag_cpras = [row["cpra"] for row in query.variants_table().values()]
    imputed = np.flatnonzero(np.asarray(found["association_status"]) == "imputed")
    assert len(imputed) >= 2, "fixture: the Analyses' fills"
    for k in imputed:
        row, analysis = int(found["variant_index"][k]), int(found["analysis_index"][k])
        code, n = int(codes[to_dense[row], analysis]), sample[ids[analysis]]
        assert 0 < code < 255
        assert found["effective_n"][k] == n * code / 254 == effective_n(n, code)
        assert found["r2_pred"][k] == code / 254
        held = [
            i for i in range(tags.count)
            if int(tags["analysis_index"][i]) == analysis
            and str(tags["association_status"][i]) == "observed"
        ]
        assert len(held) >= 2, "fixture: the Analysis's fit had two tags"
        scale = se_scale_s(
            np.array([float(tags["se"][i]) for i in held]),
            np.array([_PANEL_TAG_EAF[tag_cpras[int(tags["variant_index"][i])]] for i in held]),
            n,
        )
        expected = imputed_se(scale, float(found["eaf"][k]), n, code)
        assert abs(np.log(float(found["se"][k]) / float(expected))) <= 0.5 / 127, (
            found["se"][k], expected)
    observed = np.ones(found.count, dtype=bool)
    observed[imputed] = False
    assert np.isnan(found["effective_n"][observed]).all()
    assert np.isnan(found["r2_pred"][observed]).all()

    first = int(found["analysis_index"][imputed[0]])
    printed = CliRunner().invoke(
        app, ["query-analysis", str(dest), ids[first], "--format", "json"]
    )
    assert printed.exit_code == 0, (printed.output, printed.exception)
    rows = json.loads(printed.stdout)
    scored = [row for row in rows if row["association_status"] == "imputed"]
    answered = [k for k in imputed if int(found["analysis_index"][k]) == first]
    assert sorted((row["r2_pred"], row["effective_n"]) for row in scored) == sorted(
        (float(found["r2_pred"][k]), float(found["effective_n"][k])) for k in answered
    )
    assert all(row["r2_pred"] is None for row in rows if row not in scored)
    tsv = CliRunner().invoke(app, ["query-analysis", str(dest), ids[first]])
    assert tsv.exit_code == 0, (tsv.output, tsv.exception)
    header, records = tsv_records(tsv.stdout)
    assert header[-3:] == SCORED_TSV_TAIL, header
    assert sorted(
        (row["r2_pred"], row["effective_n"]) for row in records
        if row["association_status"] == "imputed"
    ) == sorted((repr(float(found["r2_pred"][k])), repr(float(found["effective_n"][k])))
                for k in answered)
    assert all(row["r2_pred"] == row["effective_n"] == "." for row in records
               if row["association_status"] != "imputed")


def _a_scored_crossover_is_named_end_to_end(
    src: Path, dest: Path, tmp_path: Path, crossover_row: int
) -> None:
    """A present crossover that carries a code is the crossover check's verdict, not the Dense
    check's: `crossovers.observed_marked_imputed`, and no `dense.imputed_mask_invalid` (§20.4)."""
    from opengwasdb.validation.observed_view import check_observed_view

    marked = tmp_path / "marked"
    shutil.copytree(dest, marked)
    codes = open_store(marked).dense_component().arrays(mode="r+")["r2_pred"]
    assert int(codes[crossover_row, 2]) == 255
    codes[crossover_row, 2] = 100
    verdict = check_observed_view(src, marked, seed=2)
    assert not verdict.passed
    assert "crossovers.observed_marked_imputed" in verdict.failures, verdict.failures
    assert not [f for f in verdict.failures if f.endswith("imputed_mask_invalid")]
    assert verdict.record["crossovers"]["totals"]["observed_marked_imputed"] == 1


def _every_query_agrees_on_the_score(dest: Path) -> None:
    """Through the pinned reader, the Analysis, by-variant, lookup and top-hit queries give a
    cell one status, `r2_pred` and `effective_n`, whichever component holds it: an imputed
    Dense cell, a crossover folded in from the Overflow, and an Overflow association."""
    cells: dict[str, dict[tuple[str, str], tuple[Any, ...]]] = {}

    def note(source: str, found: Any, cpras: dict[int, str], analyses: dict[int, str]) -> None:
        for i in range(found.count):
            scored = [float(found[name][i]) for name in ("r2_pred", "effective_n")]
            cell = (cpras[int(found["variant_index"][i])],
                    analyses[int(found["analysis_index"][i])])
            assert cell not in cells.setdefault(source, {}), (source, cell)
            cells[source][cell] = (
                str(found["association_status"][i]),
                *(None if np.isnan(x) else x for x in scored), float(found["pval"][i]),
            )

    with open_release(dest).query() as query:
        variants = {i: row["cpra"] for i, row in query.variants_table().items()}
        analyses = {i: row["analysis_id"] for i, row in query.analyses_table().items()}
        for analysis in analyses.values():
            note("analysis", query.analysis(analysis), variants, analyses)
            note("top_hits", query.top_hits(analysis_id=analysis, threshold=5e-4), variants,
                 analyses)
        for cpra in variants.values():
            note("by_variant", query.phewas(cpra), variants, analyses)
        note("lookup", query.lookup(list(variants.values()), list(analyses.values())),
             variants, analyses)
    reference = cells["analysis"]
    assert {s: len(c) for s, c in cells.items() if s in ("by_variant", "lookup")} == {
        "by_variant": len(reference), "lookup": len(reference)}
    for source in ("by_variant", "lookup"):
        assert cells[source] == reference, source
    hits = {cell for cell, held in reference.items() if held[3] <= 5e-4}
    assert set(cells["top_hits"]) == hits and hits
    for cell, held in cells["top_hits"].items():
        assert held == reference[cell], cell
    statuses = {cell: held[0] for cell, held in reference.items()}
    for held in reference.values():
        assert (held[1] is None) == (held[2] is None) == (held[0] != "imputed")
    # The fixture reaches each component: an imputed hit, a folded crossover, and an Overflow
    # association that clears the loosest tier.
    assert any(statuses[cell] == "imputed" for cell in hits), "an imputed top hit"
    assert ("1:100015:C:A", "extra") in hits, "an Overflow association in the tier"
    assert statuses[("1:100011:C:T", "extra")] == "observed", "the folded crossover"



def test_hybrid_completion_requires_the_sources_dbsnp_table(
    built: tuple[tuple[Path, Path, Path, Path], Path], tmp_path: Path,
) -> None:
    from tests.test_cpra_completion import _old_destination

    study, src = built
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


def test_a_sequence_s_floor_is_of_the_frequencies_of_cells_with_a_z() -> None:
    """The Overflow's observed MAF floor of a source built before #568 is taken in its one
    decode (#593) by the rule `sequence_floors` applies (`FloorReader.add_observed`): a
    cell's frequency counts where it has a Z, so a missing cell, a valid read, floors
    nothing whatever frequency it carries; nor does an unusable frequency; and an Analysis
    with none has no floor, named. Pieces in any order give the same floors, as do cells
    in any order within a piece."""
    from opengwasdb.store.observed_maf_floor import FloorReader

    nan = np.nan
    analysis = np.array([0, 0, 0, 1, 1, 2])
    z = np.array([nan, 1.5, -2.0, 0.3, nan, nan])
    eaf = np.array([0.001, 0.8, 0.25, 0.97, 0.002, 0.4])
    whole, pieces = FloorReader(["a", "b", "c"]), FloorReader(["a", "b", "c"])
    whole.add_observed(analysis, z, eaf)
    for part in (slice(3, 6), slice(0, 2), slice(2, 3)):
        pieces.add_observed(analysis[part], z[part], eaf[part])
    backwards = FloorReader(["a", "b", "c"])
    backwards.add_observed(analysis[::-1], z[::-1], eaf[::-1])
    for floors in (whole.floors(), pieces.floors(), backwards.floors()):
        assert floors.floors == pytest.approx({0: 0.2, 1: 0.03})
        assert floors.without == {2: "c"}


def test_the_completed_dense_axis_is_read_for_its_keys_alone(
    study: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After its Dense pass a Hybrid completion holds the completed Dense axis's keys, in
    row order, to union with the Overflow's (#593). It reads them from the axis's own key
    index, a window at a time: never every row's coordinates, alleles and source CPRA, which
    it would discard, and which the Dense Component's own axis files, dropped before
    publication, are the only record of. The keys are the ones every field of every row
    names, in the same order, each at its own row."""
    from ogquery.variant_axis import VariantAxis

    from opengwasdb.completion.keys import source_records
    from opengwasdb.layouts.hybrid import complete as hybrid_complete
    from tests.test_cpra_completion import _project_on_the_first_eigenvector, write_panel

    src = _build_hybrid(tmp_path, study)
    panel = write_panel(tmp_path / "ld-panel")
    _project_on_the_first_eigenvector(monkeypatch)
    whole_rows: list[tuple[str, str]] = []
    for method in ("identity_by_indices", "source_alids_by_indices", "records", "by_indices"):
        real = getattr(VariantAxis, method)

        def spied(self: Any, *args: Any, _real: Any = real, _method: str = method,
                  **kwargs: Any) -> Any:
            whole_rows.append((str(self.store_path), _method))
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(VariantAxis, method, spied)
    held: list[tuple[list[str], list[str], dict[str, int]]] = []
    real_pass = hybrid_complete._complete_dense_component

    def completed(*args: Any, **kwargs: Any) -> Any:
        dense = real_pass(*args, **kwargs)
        with closing(open_store(dense.dir).variant_axis(aliases=False)) as axis:
            every_field = [row.key for row in source_records(axis, cpra=True)]
        held.append((dense.alids, every_field, dense.alid_to_row))
        return dense

    monkeypatch.setattr(hybrid_complete, "_complete_dense_component", completed)
    result = CliRunner().invoke(app, [
        "complete-hybrid", str(src), str(tmp_path / "completed"), "--ld-panel", str(panel),
        "--byte-genome", str(study[0]), "--dbsnp", str(tmp_path / "dbsnp" / "table"),
        "--release-id", "completed",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    [(alids, every_field, rows)] = held
    assert len(every_field) > 1 and every_field == sorted(every_field, key=alid_sort_key)
    assert alids == every_field
    assert rows == {key: row for row, key in enumerate(every_field)}
    # The spy saw the test's own read, of every field; the completion's is of keys alone.
    staged_dense = [(path, m) for path, m in whole_rows
                    if Path(path).name == "dense" and Path(path).parent != src]
    assert staged_dense == [(staged_dense[0][0], "identity_by_indices"),
                            (staged_dense[0][0], "source_alids_by_indices")], staged_dense


def test_a_completed_axis_s_keys_are_refused_from_the_other_series_or_a_row_unnamed() -> None:
    """The key read refuses an ALID-keyed axis where a 0.4.0 completion's is keyed by CPRA,
    as reading every field did, and a row its key index leaves without a key, which a
    0.4.0 axis never does: never a key skipped or invented."""
    from types import SimpleNamespace

    from opengwasdb.completion.keys import WrongSeriesAxis, source_keys

    space = object()

    def index(keys: list[str | None]) -> Any:
        return SimpleNamespace(alids=lambda rows, expect_space: np.array(
            [keys[r] for r in rows], dtype=object) if expect_space is space else None)

    alid_keyed = SimpleNamespace(keys_are_cpra=False, store_path="alid.opengwasdb",
                                 n_variants=1, index_space=space, alid_index=index(["1:5:A:G"]))
    with pytest.raises(WrongSeriesAxis, match="keyed by ALID"):
        source_keys(alid_keyed, cpra=True)
    unnamed = SimpleNamespace(keys_are_cpra=True, store_path="cpra.opengwasdb", n_variants=3,
                              index_space=space, alid_index=index(["1:5:A:G", None, "1:9:C:T"]))
    with pytest.raises(ValueError, match="row 1 of cpra.opengwasdb has no key"):
        source_keys(unnamed, cpra=True)
    named = SimpleNamespace(keys_are_cpra=True, store_path="cpra.opengwasdb", n_variants=2,
                            index_space=space, alid_index=index(["1:5:A:G", "1:9:C:T"]))
    assert source_keys(named, cpra=True) == ["1:5:A:G", "1:9:C:T"]
