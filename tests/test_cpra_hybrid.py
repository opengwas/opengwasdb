"""Extraction, routing and Hybrid axes agree on CPRA and ALT-signed values (#517)."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.release import open_release
from typer.testing import CliRunner, Result

from opengwasdb.admission import EmptyAnalysisError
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
from tests.cpra_hybrid_cases import _HEADER, _PANEL, _SSF, _VCF, _build_hybrid, _row, _study
from tests.cpra_hybrid_cases import study as study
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
    values,
    without_observed_floors,
    zarr_values,
)
from tests.dbsnp_writer_fixtures import dbsnp_writer_table, primary_genome
from tests.extraction_fixtures import extract_from_manifest
from tests.liftover_fixtures import STRAND_CHAIN_SIZE, write_collision_chain
from tests.pass2_fixtures import write_vcf

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

_OVERFLOW = {"1:100011:C:T": ("extra", -2.0, 0.7)}

_DROPS = {"vcf": {"ref_mismatch": 2}, "ssf": {"allele_not_reference": 1}, "extra": {}}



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
    table = dbsnp_writer_table(tmp_path / "dbsnp", genome)

    def build() -> None:
        build_dense_from_vcf_manifest(
            manifest, store, variant_reference=reference, byte_genome=genome,
            store_id="s", release_id="r", dbsnp=table,
        )

    # "extra" has its one row off the reference axis, so a Dense build would store it empty.
    with pytest.raises(EmptyAnalysisError, match=r"^1 Analysis.*'extra' \(1 rows .*off_axis 1\)"):
        build()
    assert not store.exists()
    write_vcf(tmp_path / "overflow.vcf", [
        ("1", 100_011, "C", "T", -0.2, 0.1, 0.7), ("1", 100_016, "A", "G", 0.3, 0.1, 0.4),
    ])
    reference = tmp_path / "wider.txt"
    reference.write_text(CPRA_MARKER + "\n".join([*_PANEL, "1:100016:A:G"]) + "\n", "utf-8")
    build()
    assert_values(values(store), _PANEL | {"1:100016:A:G": ("extra", 3.0, 0.4)})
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
