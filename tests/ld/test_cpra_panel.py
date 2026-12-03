"""#535 / ADR 0114: a CPRA-native completion panel generated from a CPRA Genotype Store.

The source is the Test Panel's Genotype Store built at k = 0, so its r is Pearson's r of ALT
dosages. Every expectation is worked from the Test Panel's own hard calls, never from the
generator or the store's reader: a row's MAC is its minor allele count over the kept samples,
and the r the eigenvectors must reproduce is `numpy.corrcoef` of the rows' ALT dosages, to float
precision: the panel's LD is the dosages', never the store's rounded and masked r.

The block is chr22:20,000,000-20,061,000, which holds Test Panel rows 495-511. All pass the
store's own filters (MAC >= 20); row 505 (MAC 33) is below the panel's floor of 50, so the panel
drops it and holds 16 rows, two of them indels.

A completion opens the panel through one gate (`open_cpra_panel`) before it reads any block: the
panel's manifest (`cpra_panel.json`) records every block's files with their sizes and SHA-256s,
and each way a panel was found broken in review is refused there, naming the file.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import build_fixtures as fx
import numpy as np
import numpy.typing as npt
import panel_genome
import pytest
import testdata
from ogquery.genome import ByteGenome
from ogquery.ld.format import InputError

from opengwasdb.completion.ld_panel import open_cpra_panel, panel_digest
from opengwasdb.ld.build.cpra_panel import GeneratedPanel, GenotypeStoreSource
from opengwasdb.ld.build.inputs import read_keep
from opengwasdb.ld.format.cpra_panel import CpraPanelError

BLOCK = ("22", 20_000_000, 20_061_000)
DROPPED_ROW = 505


def kept_columns() -> npt.NDArray[np.intp]:
    """The psam columns of the samples the keep file keeps."""
    iids = [line.split()[0] for line in testdata.panel().psam.read_text().splitlines()[1:]]
    keep = set(read_keep(testdata.panel().keep, fx.PANEL_ID))
    return np.array([i for i, iid in enumerate(iids) if iid in keep], dtype=np.intp)


def block_rows() -> npt.NDArray[np.int64]:
    """The Test Panel rows in the block that the store holds (its filters)."""
    v = testdata.variants()
    chrom, start, end = BLOCK
    inside = (v.chrom == chrom) & (v.pos >= start) & (v.pos <= end) & v.passes_filters
    return np.flatnonzero(inside).astype(np.int64)


def hand_mac(rows: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    calls = fx.hard_calls()[rows][:, kept_columns()].astype(np.int64)
    alt = calls.sum(axis=1)
    return np.minimum(alt, 2 * calls.shape[1] - alt)


def panel_rows() -> npt.NDArray[np.int64]:
    rows = block_rows()
    return rows[hand_mac(rows) >= 50]


def panel_genome_handle() -> ByteGenome:
    return ByteGenome.open(panel_genome.genome_for((testdata.panel().pgen,)))


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from opengwasdb.ld.build import build_genotypes

    out = tmp_path_factory.mktemp("cpra-genotype-store") / "sidecar"
    build_genotypes(fx.inputs(testdata.panel().pgen, 0), out)
    return out


def _generate(store: Path, root: Path, **options: float) -> GeneratedPanel:
    from opengwasdb.ld.build.cpra_panel import BlockSpan, GenotypeStoreSource, generate_panel

    with GenotypeStoreSource.open(store) as source:
        return generate_panel(source, [BlockSpan(*BLOCK)], root, ancestry="EUR", **options)


@pytest.fixture(scope="module")
def generated(store: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, GeneratedPanel]:
    root = tmp_path_factory.mktemp("cpra-panel") / "panel"
    return root, _generate(store, root)


@pytest.fixture(scope="module")
def every_component(store: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same block with every component kept, so its eigensystem is the whole r."""
    root = tmp_path_factory.mktemp("cpra-panel-whole") / "panel"
    _generate(store, root, stored_variance=1.0)
    return root


def test_the_fixture_holds_what_it_names() -> None:
    rows = block_rows()
    assert rows.tolist() == list(range(495, 512))
    assert hand_mac(np.array([DROPPED_ROW]))[0] == 33
    kept = panel_rows()
    assert len(kept) == 16 and DROPPED_ROW not in kept
    v = testdata.variants()
    assert sum(len(v.ref[r]) != len(v.alt[r]) for r in kept) == 2


def _block_files(root: Path) -> tuple[list[dict[str, str]], dict[str, npt.NDArray[np.float64]]]:
    chrom, start, end = BLOCK
    stem = root / "EUR" / chrom / f"{start}-{end}"
    lines = stem.with_suffix(".tsv").read_text().splitlines()
    header = lines[0].split("\t")
    table = [dict(zip(header, line.split("\t"), strict=True)) for line in lines[1:]]
    with np.load(stem.with_suffix(".ldeig.npz")) as saved:
        arrays = {name: saved[name] for name in saved.files}
    return table, arrays


def _dosage_r(table: list[dict[str, str]]) -> npt.NDArray[np.float64]:
    by_cpra = dict(zip(fx.cpras(panel_rows()), panel_rows().tolist(), strict=True))
    order = [by_cpra[row["cpra"]] for row in table]
    return np.corrcoef(fx.hard_calls()[order][:, kept_columns()].astype(np.float64))


def test_a_block_s_rows_are_its_cpras_sorted_with_alt_frequencies(
    generated: tuple[Path, GeneratedPanel],
) -> None:
    root, _made = generated
    table, _arrays = _block_files(root)
    expected = sorted(
        zip(fx.cpras(panel_rows()), testdata.variants().pos[panel_rows()].tolist(), strict=True),
        key=lambda kp: (kp[1], kp[0].split(":")[2], kp[0].split(":")[3]),
    )
    assert [row["cpra"] for row in table] == [cpra for cpra, _ in expected]
    assert [int(row["position"]) for row in table] == [pos for _, pos in expected]
    by_cpra = dict(zip(fx.cpras(panel_rows()), panel_rows().tolist(), strict=True))
    calls = fx.hard_calls()[:, kept_columns()]
    for row in table:
        alt = calls[by_cpra[row["cpra"]]].sum() / (2 * calls.shape[1])
        assert float(row["alt_frequency"]) == pytest.approx(alt, abs=1e-6), row["cpra"]


def test_its_whole_eigensystem_is_the_alt_dosage_r_to_float_precision(
    every_component: Path,
) -> None:
    table, arrays = _block_files(every_component)
    expected = _dosage_r(table)
    values, vectors = arrays["values"], arrays["vectors"]
    rebuilt = vectors @ np.diag(values[: vectors.shape[1]]) @ vectors.T
    np.testing.assert_allclose(rebuilt, expected, atol=1e-10)
    # The fixture's r is signed, and holds pairs a rounding to 1/511 would move.
    assert (expected < -0.05).any()
    assert np.abs(np.round(expected * 511) / 511 - expected).max() > 1e-4


def test_its_stored_components_miss_only_the_mass_they_leave_out(
    generated: tuple[Path, GeneratedPanel],
) -> None:
    root, _made = generated
    table, arrays = _block_files(root)
    values, vectors = arrays["values"], arrays["vectors"]
    k = vectors.shape[1]
    assert len(values) == len(table) and 0 < k <= len(table)
    assert values[:k].sum() >= 0.99 * values.sum() and (values >= 0).all()
    rebuilt = vectors @ np.diag(values[:k]) @ vectors.T
    assert np.abs(rebuilt - _dosage_r(table)).max() <= values[k:].sum() + 1e-10


def test_its_provenance_names_the_genome_the_source_and_the_rules(
    generated: tuple[Path, GeneratedPanel], store: Path
) -> None:
    from opengwasdb.ld.format.provenance import provenance_sha256

    root, made = generated
    record = json.loads((root / "EUR" / "cpra_panel.json").read_text())["cpra_panel"]
    attributes = json.loads((store / "zarr.json").read_text())["attributes"]["genotype_store"]
    assert record["sequence_digest"] == attributes["cpra_normal_form"]["sequence"]["digest"]
    (source,) = record["sources"]
    assert source == {
        "kind": "genotype_store",
        "id": fx.PANEL_ID,
        "digest": provenance_sha256(attributes),
        "location": str(store),
    }
    assert record["rules"]["mac_min"] == 50 and record["rules"]["mac_min_haploid"] == 10
    (block,) = record["blocks"].values()
    centred = fx.hard_calls()[panel_rows()][:, kept_columns()].astype(np.float64)
    centred -= centred.mean(axis=1, keepdims=True)
    stem = "22/20000000-20061000"
    held = {s: (root / "EUR" / f"{stem}{s}").read_bytes() for s in (".tsv", ".ldeig.npz")}
    assert block == {
        "source": 0, "n_variants": 16, "n_dropped_mac": 1, "n": len(kept_columns()),
        "source_mac_floor": 20, "mac_floor": 50, "rank": int(np.linalg.matrix_rank(centred)),
        "components": block["components"], "variance": block["variance"],
        "files": {
            f"{stem}{suffix}": {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for suffix, data in held.items()
        },
    }
    with panel_genome_handle() as genome:
        assert made.digest == panel_digest(root, "EUR", genome)


def test_the_generated_panel_loads_with_no_row_flipped_or_unplaced(
    generated: tuple[Path, GeneratedPanel],
) -> None:
    from opengwasdb.completion.ld_panel import list_all_blocks

    root, _made = generated
    with panel_genome_handle() as genome:
        opened = open_cpra_panel(root, "EUR", genome)
        (block,) = list_all_blocks(root, "EUR", "22", genome=genome, panel=opened)
    assert block.n_ld_snps == 16
    assert not block.flipped.any()
    assert all(alid is not None for alid in block.alids)
    assert sum(block.unplaced_indels.values()) == 0 and block.unplaced_indels["no_reference"] == 0
    assert sum(block.unplaced_snvs.values()) == 0
    assert block.n_indels == block.n_indels_placed == 2
    assert block.eaf_for_a1() is block.oriented_eaf


def _manifest_edited_in_place(root: Path, recorded: str) -> None:
    """The reviewer's edit: the manifest's genome rewritten to ``recorded`` in place, of the same
    size, its inode kept and its mtime put back, so its stat stamp is the one it had."""
    path = root / "EUR" / "cpra_panel.json"
    before = path.stat()
    data = path.read_bytes()
    held = json.loads(data)["cpra_panel"]["sequence_digest"]
    assert data.count(held.encode()) == 1 and len(recorded) == len(held) != 0
    path.write_bytes(data.replace(held.encode(), recorded.encode()))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino, before.st_size, before.st_mtime_ns
    )


@pytest.mark.parametrize("how", ["another_genome", "manifest_edited_in_place"])
def test_a_panel_on_another_genome_is_refused_at_open_naming_both_digests(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, how: str
) -> None:
    """The gate is given another genome than the panel's (`another_genome`), or the panel's
    own after the panel was opened once and its manifest's genome rewritten in place with its
    stat stamp kept (`manifest_edited_in_place`): the gate reads the manifest as it is now,
    never as it was when last opened, and refuses it."""
    from opengwasdb.completion.ld_panel import PanelGenomeMismatch

    root, made = generated
    recorded = made.provenance["sequence_digest"]
    other = panel_genome.with_base((testdata.panel().pgen,), "21", 1, "A", tmp_path / "g.bytes")
    if how == "manifest_edited_in_place":
        root, other = _copy(generated, tmp_path), panel_genome.genome_for((testdata.panel().pgen,))
        with ByteGenome.open(other) as genome:
            open_cpra_panel(root, "EUR", genome)
        recorded = "f" * 64
        _manifest_edited_in_place(root, recorded)
    with ByteGenome.open(other) as genome:
        assert genome.digest() != recorded
        with pytest.raises(PanelGenomeMismatch) as refused:
            open_cpra_panel(root, "EUR", genome)
    assert recorded in str(refused.value) and genome.digest() in str(refused.value)


def test_a_cpra_native_panel_is_refused_to_a_0_3_completion(
    generated: tuple[Path, GeneratedPanel],
) -> None:
    root, _made = generated
    with pytest.raises(CpraPanelError, match="0.4.0"):
        open_cpra_panel(root, "EUR", None)


def _copy(generated: tuple[Path, GeneratedPanel], tmp_path: Path) -> Path:
    root, _made = generated
    shutil.copytree(root, tmp_path / "panel")
    return tmp_path / "panel"


def _stem(root: Path) -> Path:
    chrom, start, end = BLOCK
    return root / "EUR" / chrom / f"{start}-{end}"


def test_a_native_block_without_its_provenance_is_refused_not_read_as_legacy(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path
) -> None:
    from opengwasdb.completion.ld_panel import list_all_blocks

    root = _copy(generated, tmp_path)
    (root / "EUR" / "cpra_panel.json").unlink()
    with panel_genome_handle() as genome, pytest.raises(CpraPanelError, match="cpra_panel.json"):
        list_all_blocks(root, "EUR", "22", genome=genome)


def test_a_panel_named_through_a_link_to_another_name_loads_as_the_ancestry_asked_for(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path
) -> None:
    """`EUR` is a link to a directory named otherwise: the gate opens it as EUR, and its block
    loads from the inventory the gate verified, never re-read as the target's own name."""
    from opengwasdb.completion.ld_panel import list_all_blocks

    copied = _copy(generated, tmp_path)
    (copied / "EUR").rename(copied / "eur-hgdp-v2")
    root = tmp_path / "linked"
    root.mkdir()
    (root / "EUR").symlink_to(copied / "eur-hgdp-v2", target_is_directory=True)
    with panel_genome_handle() as genome:
        opened = open_cpra_panel(root, "EUR", genome)
        (block,) = list_all_blocks(root, "EUR", "22", genome=genome, panel=opened)
    assert block.block_id == "22/20000000-20061000" and block.n_ld_snps == 16
    assert (opened.root, opened.ancestry) == (root.resolve() / "EUR", "EUR")


def _rewrite_archive(stem: Path, edit: Any) -> None:
    """The block's `.ldeig.npz` written again with `edit` applied to its arrays."""
    path = stem.with_suffix(".ldeig.npz")
    with np.load(path) as saved:
        arrays = {name: saved[name] for name in saved.files}
    edit(arrays)
    with path.open("wb") as handle:
        np.savez(handle, **arrays)


def _replace_sidecar(arrays: dict[str, Any]) -> None:
    """Every key's bytes replaced by another CPRA's of the same length: the sidecar names other
    rows, its offsets and order unchanged."""
    utf8 = arrays["cpra_utf8"].copy()
    utf8[utf8 == ord("A")] = ord("T")
    arrays["cpra_utf8"] = utf8


def _break(root: Path, fault: str) -> str:
    """Break the panel at `root` as `fault` names, and return the file the gate must name."""
    stem = _stem(root)
    name = stem.relative_to(root / "EUR").as_posix()
    if fault == "no_provenance_no_archive":
        (root / "EUR" / "cpra_panel.json").unlink()
        stem.with_suffix(".ldeig.npz").unlink()
        return "cpra_panel.json"
    if fault == "truncated_archive":
        _rewrite_archive(stem, lambda a: a.update(vectors=a["vectors"][:, :1]))
    elif fault == "no_vectors":
        _rewrite_archive(stem, lambda a: a.pop("vectors"))
    elif fault == "replaced_sidecar":
        _rewrite_archive(stem, _replace_sidecar)
    elif fault == "edited_table":
        table = stem.with_suffix(".tsv")
        table.write_text(table.read_text().replace("\t0.", "\t1.", 1))
        return f"{name}.tsv"
    elif fault == "undeclared":
        for suffix in (".tsv", ".ldeig.npz"):
            shutil.copy(stem.with_suffix(suffix), stem.with_name("1-2").with_suffix(suffix))
        return "22/1-2"
    elif fault == "missing":
        for suffix in (".tsv", ".ldeig.npz"):
            stem.with_suffix(suffix).unlink()
    elif fault == "no_npz":
        stem.with_suffix(".ldeig.npz").unlink()
    return f"{name}.ldeig.npz"


GATE_FAULTS = [
    "no_provenance_no_archive", "truncated_archive", "no_vectors", "replaced_sidecar",
    "edited_table", "undeclared", "missing", "no_npz",
]


@pytest.mark.parametrize("fault", GATE_FAULTS)
def test_the_one_gate_refuses_each_broken_panel_naming_the_file(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, fault: str
) -> None:
    root = _copy(generated, tmp_path)
    with panel_genome_handle() as genome:
        assert open_cpra_panel(root, "EUR", genome) is not None  # the copy passes, unbroken
        named = _break(root, fault)
        with pytest.raises(CpraPanelError, match=named.replace(".", r"\.")):
            open_cpra_panel(root, "EUR", genome)


@pytest.mark.parametrize("digest", ["", "abc"])
def test_a_source_without_a_sha256_digest_is_refused(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, digest: str
) -> None:
    root = _copy(generated, tmp_path)
    path = root / "EUR" / "cpra_panel.json"
    document = json.loads(path.read_text())
    document["cpra_panel"]["sources"][0]["digest"] = digest
    path.write_text(json.dumps(document))
    with panel_genome_handle() as genome, pytest.raises(CpraPanelError, match="digest"):
        open_cpra_panel(root, "EUR", genome)


@pytest.mark.parametrize("basis", ["dosage_mean_over_2n", "alt_count_over_2n"])
def test_a_source_s_non_par_x_eaf_basis_is_one_532_names(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, basis: str
) -> None:
    """A source's `non_par_x_eaf_basis` (ADR 0115; owner ruling, 3 Dec 2026), where it records
    one, is a basis #532 names (`FREQUENCY_BASES`): Pan-UKB's opens; any other is refused."""
    root = _copy(generated, tmp_path)
    path = root / "EUR" / "cpra_panel.json"
    document = json.loads(path.read_text())
    document["cpra_panel"]["sources"][0]["non_par_x_eaf_basis"] = basis
    path.write_text(json.dumps(document))
    with panel_genome_handle() as genome:
        if basis == "dosage_mean_over_2n":
            assert open_cpra_panel(root, "EUR", genome) is not None
        else:
            with pytest.raises(CpraPanelError, match="sources must list"):
                open_cpra_panel(root, "EUR", genome)


def _manifest(root: Path) -> tuple[Path, dict[str, Any]]:
    path = root / "EUR" / "cpra_panel.json"
    return path, json.loads(path.read_text())


def _rehash(root: Path, **declared: float) -> None:
    """The manifest rewritten to record each file's bytes as they now are, and `declared` set on
    the block: a manifest that hides an edit from the digest check."""
    path, document = _manifest(root)
    (block,) = document["cpra_panel"]["blocks"].values()
    block.update(declared)
    for name, record in block["files"].items():
        data = (root / "EUR" / name).read_bytes()
        record.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    path.write_text(json.dumps(document))


def _one_vector(stem: Path) -> None:
    _rewrite_archive(stem, lambda a: a.update(vectors=a["vectors"][:, :1]))


def _first_share(stem: Path) -> float:
    with np.load(stem.with_suffix(".ldeig.npz")) as saved:
        return float(saved["values"][0] / saved["values"].sum())


#: Each broken block, its manifest rewritten to hash as it now is, and what the refusal names.
CONTRACT_FAULTS = {
    # The reviewer's: one of the declared vectors kept, every hash rewritten to match.
    "one_vector": (_one_vector, {}, "1 eigenvector"),
    # The same, its manifest also declaring one component holding its true share of the mass.
    "short_mass": (_one_vector, {"components": 1, "variance": "first"}, "0.99"),
    "replaced_sidecar": (lambda stem: _rewrite_archive(stem, _replace_sidecar), {}, "sidecar"),
}


@pytest.mark.parametrize("fault", CONTRACT_FAULTS)
def test_a_manifest_rewritten_to_match_a_broken_block_is_refused(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, fault: str
) -> None:
    root = _copy(generated, tmp_path)
    breaks, declared, named = CONTRACT_FAULTS[fault]
    breaks(_stem(root))
    if declared.get("variance") == "first":
        declared = {**declared, "variance": _first_share(_stem(root))}
    _rehash(root, **declared)
    assert _first_share(_stem(root)) < 0.99  # one component holds less than the floor
    with panel_genome_handle() as genome, pytest.raises(CpraPanelError) as refused:
        open_cpra_panel(root, "EUR", genome)
    assert named in str(refused.value) and "20000000-20061000" in str(refused.value)


@pytest.mark.parametrize("field", ["files", "variance"])
def test_a_manifest_block_without_its_files_or_variance_is_refused(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, field: str
) -> None:
    root = _copy(generated, tmp_path)
    path, document = _manifest(root)
    for block in document["cpra_panel"]["blocks"].values():
        del block[field]
    path.write_text(json.dumps(document))
    with panel_genome_handle() as genome, pytest.raises(CpraPanelError, match=field):
        open_cpra_panel(root, "EUR", genome)


@pytest.mark.parametrize("given", ["gate", "inventory"])
def test_a_panel_is_refused_for_another_ancestry_than_its_own(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, given: str
) -> None:
    """EUR's panel read as AFR's: its directory renamed AFR, every file as its manifest records
    it, given to the gate (`gate`); or AFR a link to EUR, and AFR's blocks asked for with the
    inventory the gate verified for EUR (`inventory`, the reviewer's)."""
    from opengwasdb.completion.ld_panel import list_all_blocks

    root = _copy(generated, tmp_path)
    with panel_genome_handle() as genome, pytest.raises(CpraPanelError) as refused:
        if given == "gate":
            (root / "EUR").rename(root / "AFR")
            open_cpra_panel(root, "AFR", genome)
        (root / "AFR").symlink_to(root / "EUR", target_is_directory=True)
        opened = open_cpra_panel(root, "EUR", genome)
        list_all_blocks(root, "AFR", "22", genome=genome, panel=opened)
    assert "'EUR'" in str(refused.value) and "'AFR'" in str(refused.value)


def _zero_vectors(stem: Path) -> None:
    """The reviewer's swap: every eigenvector zeroed, of the declared shape, the eigenvalues
    kept, so the archive holds to its block's declared contract."""
    _rewrite_archive(stem, lambda a: a.update(vectors=np.zeros_like(a["vectors"])))


#: Each block file broken in place after the gate, its manifest untouched: the file the
#: refusal names, and why.
SWAPS = {
    "one_vector": (_one_vector, ".ldeig.npz", "SHA-256"),
    "replaced_sidecar": (
        lambda stem: _rewrite_archive(stem, _replace_sidecar), ".ldeig.npz", "SHA-256"
    ),
    "zeroed_vectors": (_zero_vectors, ".ldeig.npz", "SHA-256"),
    # The reviewer's: the panel's only table deleted, so the live directory holds no block.
    "deleted_table": (lambda stem: stem.with_suffix(".tsv").unlink(), ".tsv", "missing"),
    "deleted_archive": (
        lambda stem: stem.with_suffix(".ldeig.npz").unlink(), ".ldeig.npz", "missing"
    ),
    # Its chromosome's directory deleted: the chromosomes read are the manifest's too.
    "deleted_chromosome": (lambda stem: shutil.rmtree(stem.parent), ".tsv", "missing"),
}


@pytest.mark.parametrize("fault", SWAPS)
def test_a_block_broken_after_the_gate_is_refused_when_it_is_loaded(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, fault: str
) -> None:
    """The panel passes the gate, then a block file is replaced or deleted, the manifest
    untouched: the blocks are the ones the manifest the gate verified declares, and the load
    hashes the bytes it opens against it, refusing a file it lacks or one with other bytes,
    though a zeroed archive of the declared shape holds to the block's declared contract."""
    from opengwasdb.completion.ld_panel import (
        list_all_blocks,
        load_ld_eigenvectors,
        panel_chromosomes,
    )

    root = _copy(generated, tmp_path)
    breaks, named, why = SWAPS[fault]
    with panel_genome_handle() as genome:
        opened = open_cpra_panel(root, "EUR", genome)
        breaks(_stem(root))
        with pytest.raises(CpraPanelError) as refused:
            for chrom in panel_chromosomes(root, "EUR", opened):
                for block in list_all_blocks(root, "EUR", chrom, genome=genome, panel=opened):
                    load_ld_eigenvectors(block, 0.9)
    assert f"20000000-20061000{named}" in str(refused.value)
    assert why in str(refused.value)


@pytest.mark.parametrize("fault", ["intact", "no_provenance", "no_provenance_no_archive"])
def test_a_native_table_loads_only_with_the_inventory_the_gate_verified(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """`load_block` is given a native table and no inventory from the gate: it is refused,
    never returned as no block, and known from its header before the table is parsed."""
    from opengwasdb.completion import ld_panel

    root = _copy(generated, tmp_path)
    if fault != "intact":
        (root / "EUR" / "cpra_panel.json").unlink()
    if fault == "no_provenance_no_archive":
        _stem(root).with_suffix(".ldeig.npz").unlink()

    def parsed(path: Path) -> None:
        raise AssertionError(f"{path} was parsed before its header was read")

    monkeypatch.setattr(ld_panel, "_read_block_tsv", parsed)
    named = "the gate" if fault == "intact" else "cpra_panel.json"
    with panel_genome_handle() as genome, pytest.raises(CpraPanelError, match=named):
        ld_panel.load_block(_stem(root).with_suffix(".tsv"), genome=genome)


def test_a_join_compares_the_panel_s_genome_and_resolves_its_root_once(
    generated: tuple[Path, GeneratedPanel], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completion's join: the panel bound and gated (`bound_cpra_panel`), the identity it
    records from that inventory (`PanelIdentity.read`), then every block of every chromosome
    loaded with it. The genome's digest is compared once and the panel root resolved once, by
    the gate; the inventory carries both results (#526: one check per join; spec §13.3)."""
    from opengwasdb.completion.ld_panel import (
        PanelIdentity,
        PanelSource,
        bound_cpra_panel,
        list_all_blocks,
        panel_chromosomes,
    )
    from opengwasdb.model.ld_panel_files import bound_panel_inputs

    root, _made = generated
    compared: list[str] = []
    resolved: list[Path] = []
    real = Path.resolve
    with panel_genome_handle() as handle:
        genome: Any = SimpleNamespace(digest=lambda: compared.append("") or handle.digest())
        monkeypatch.setattr(Path, "resolve", lambda path, *a, **k: resolved.append(path) or real(
            path, *a, **k
        ))
        gated = bound_cpra_panel(root, "EUR", genome)
        with bound_panel_inputs(gated.inputs):
            identity = PanelIdentity.read(
                PanelSource(root, "EUR"), genome=genome, gated=gated.opened
            )
            blocks = [
                block for chrom in panel_chromosomes(root, "EUR", identity.opened)
                for block in list_all_blocks(root, "EUR", chrom, genome=genome,
                                             panel=identity.opened)
            ]
        monkeypatch.undo()
    assert len(blocks) == 1 and identity.opened is gated.opened
    assert len(compared) == 1
    assert len(resolved) == 1, resolved


@pytest.mark.parametrize("link", ["unchanged", "retargeted"])
def test_a_panel_gated_through_a_root_link_loads_through_that_name(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, link: str
) -> None:
    """The panel root is named through a link at the gate. A block loads through that same
    name while the link is unchanged; once it is pointed elsewhere, the blocks listed through
    the name are the verified inventory's, read from the root the gate resolved."""
    from opengwasdb.completion.ld_panel import list_all_blocks, load_block

    copied = _copy(generated, tmp_path)
    named = tmp_path / "linked"
    named.symlink_to(copied, target_is_directory=True)
    with panel_genome_handle() as genome:
        opened = open_cpra_panel(named, "EUR", genome)
        if link == "unchanged":
            block = load_block(_stem(named).with_suffix(".tsv"), genome=genome, panel=opened)
            assert block is not None
        else:
            named.unlink()
            named.symlink_to(tmp_path, target_is_directory=True)
            (block,) = list_all_blocks(named, "EUR", "22", genome=genome, panel=opened)
    assert block.block_id == "22/20000000-20061000" and block.n_ld_snps == 16
    assert block.tsv_path.parent.parent == opened.root == copied.resolve() / "EUR"


def _reordered(stem: Path) -> None:
    """The reviewer's damage: the table's columns reordered, its archive gone."""
    table = stem.with_suffix(".tsv")
    rows = [line.split("\t") for line in table.read_text().splitlines()]
    table.write_text("".join("\t".join(reversed(row)) + "\n" for row in rows))
    stem.with_suffix(".ldeig.npz").unlink()


@pytest.mark.parametrize("damage", ["none", "reordered_without_archive"])
def test_a_native_panel_without_its_manifest_is_refused_before_any_file_is_hashed(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    """The manifest gone, and the table whole (`none`) or its native columns reordered with its
    archive gone (`reordered_without_archive`): its columns, in any order, say it is native, so
    the panel is refused, never read as keyed on read and found to hold no block."""
    from opengwasdb.completion import ld_panel

    root = _copy(generated, tmp_path)
    (root / "EUR" / "cpra_panel.json").unlink()
    if damage != "none":
        _reordered(_stem(root))
        header = _stem(root).with_suffix(".tsv").read_text().splitlines()[0].split("\t")
        assert header == ["alt_frequency", "position", "cpra"]
    hashed: list[Path] = []
    real = ld_panel._sha256
    monkeypatch.setattr(ld_panel, "_sha256", lambda path: hashed.append(path) or real(path))
    with panel_genome_handle() as genome, pytest.raises(CpraPanelError, match="cpra_panel.json"):
        ld_panel.PanelIdentity.read(ld_panel.PanelSource(root, "EUR"), genome=genome)
    assert hashed == []


def _without_vectors(stem: Path) -> None:
    _rewrite_archive(stem, lambda a: a.pop("vectors"))


def test_a_block_whose_eigenvectors_go_missing_is_refused_not_skipped(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path
) -> None:
    """Loaded whole, then its `.ldeig.npz` loses `vectors` before the block is completed:
    `run_block` refuses it, where a block keyed on read would be warned of and skipped."""
    from opengwasdb.completion.block import ObservedReader, run_block
    from opengwasdb.completion.ld_panel import LDBlock, list_all_blocks

    root = _copy(generated, tmp_path)
    with panel_genome_handle() as genome:
        opened = open_cpra_panel(root, "EUR", genome)
        (block,) = list_all_blocks(root, "EUR", "22", genome=genome, panel=opened)
    _without_vectors(_stem(root))

    def no_reader(_block: LDBlock, _keys: list[str | None]) -> tuple[list[int], ObservedReader]:
        raise AssertionError("the block's LD is read before any Analysis")

    with pytest.raises(CpraPanelError, match=r"ldeig\.npz"):
        run_block(block.tsv_path, 0.9, 0.0, None, no_reader, prepared=block)


def test_the_cli_generates_a_panel_from_a_regions_file(
    store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from opengwasdb.ld.cli import main

    regions = tmp_path / "regions.tsv"
    chrom, start, end = BLOCK
    regions.write_text(
        f"chr\tstart\tend\tancestry\n{chrom}\t{start}\t{end}\tEUR\n{chrom}\t1\t2\tAFR\n"
    )
    argv = ["panel", str(tmp_path / "panel"), "--genotypes", str(store), "--blocks", str(regions),
            "--ancestry", "EUR", "--threads", "1"]
    assert main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    assert (printed["n_blocks"], printed["n_variants"], printed["empty_blocks"]) == (1, 16, [])
    with panel_genome_handle() as genome:
        assert printed["panel_digest"] == panel_digest(tmp_path / "panel", "EUR", genome)
    assert main(argv) == 2  # a panel is written once


def test_a_build_never_touches_another_build_s_work(store: Path, tmp_path: Path) -> None:
    """A concurrent build of the same panel works in a directory of its own: this build neither
    deletes nor publishes it, and publishes only its own blocks."""
    root = tmp_path / "panel"
    other = root / ".EUR.partial" / "21"
    other.mkdir(parents=True)
    (other / "1-2.tsv").write_text("another build's block\n")
    made = _generate(store, root)
    assert (other / "1-2.tsv").exists(), "a concurrent build's work was deleted"
    assert (other / "1-2.tsv").read_text() == "another build's block\n"
    assert sorted(p.name for p in (root / "EUR").iterdir()) == ["22", "cpra_panel.json"]
    assert list(made.provenance["blocks"]) == ["22/20000000-20061000"]
    assert not [p for p in root.iterdir() if p.name.startswith(".EUR.tmp")]


def test_a_panel_the_gate_refuses_is_never_published(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The generator gates the panel it staged before it publishes it: a block the gate refuses
    (here its variance) leaves nothing at the destination, staged work included."""
    from opengwasdb.completion import ld_panel

    monkeypatch.setattr(
        ld_panel, "block_contract_problem", lambda *_a, **_k: "records a variance it does not hold"
    )
    root = tmp_path / "panel"
    with pytest.raises(CpraPanelError, match="records a variance it does not hold"):
        _generate(store, root)
    assert list(root.iterdir()) == []


def test_a_store_before_0_3_0_is_refused_naming_its_format(store: Path) -> None:
    from ogquery.ld.genotypes.reader import GenotypeReader

    reader = GenotypeReader.open(store)
    try:
        assert reader.provenance["format_version"] == "0.3.0"  # the fixture's own is accepted
        older = SimpleNamespace(
            provenance={**reader.provenance, "format_version": "0.2.0"},
            cpra_normal_form=reader.cpra_normal_form,
        )
        with pytest.raises(InputError, match="format '0.2.0'.*0.3.0"):
            GenotypeStoreSource(older, store)
    finally:
        reader.close()


class _Calls:
    """The store's reader, with `calls` substituted for the decoded dosages of the rows they
    name: a source whose stored ALT frequency rounds a fractional count up to the floor."""

    def __init__(self, reader: Any, calls: dict[int, npt.NDArray[np.float64]]) -> None:
        self._reader, self._calls = reader, calls

    def __getattr__(self, name: str) -> Any:
        return getattr(self._reader, name)

    def dosages(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        out: npt.NDArray[np.float64] = self._reader.dosages(rows).copy()
        for at, row in enumerate(rows.tolist()):
            if row in self._calls:
                out[at] = self._calls[row]
        return out


def test_mac_is_counted_from_the_calls_so_49_75_misses_a_floor_of_50(
    store: Path, tmp_path: Path
) -> None:
    """Two of the block's kept rows given decoded dosages whose ALT count is 49.75 and 50: the
    first is dropped and the second kept, as the build's filter compares a fractional count to
    its floor directly. Their stored frequencies are their real calls' (MAC 60 or more), so
    rounding a stored frequency x copies would keep both."""
    from ogquery.ld.genotypes.reader import GenotypeReader

    from opengwasdb.ld.build.cpra_panel import BlockSpan, generate_panel
    from opengwasdb.variants.ploidy import Zone

    span = BlockSpan(*BLOCK)
    reader = GenotypeReader.open(store)
    try:
        n = reader.chromosome_samples("22").n
        real = GenotypeStoreSource(reader, store).block_rows(span, Zone.DIPLOID)
        first, second = (int(r) for r in real.rows[real.mac >= 60][:2])
        quarter, fifty = np.zeros(n), np.zeros(n)
        quarter[:24], quarter[24] = 2.0, 1.75  # 49.75 ALT copies
        fifty[:25] = 2.0  # 50
        source = GenotypeStoreSource(_Calls(reader, {first: quarter, second: fifty}), store)
        found = source.block_rows(span, Zone.DIPLOID)
        made = generate_panel(source, [span], tmp_path / "panel", ancestry="EUR")
    finally:
        reader.close()
    mac = dict(zip(found.rows.tolist(), found.mac.tolist(), strict=True))
    assert (mac[first], mac[second]) == (49.75, 50.0)
    stored = dict(zip(real.rows.tolist(), real.alt_frequency.tolist(), strict=True))
    for row in (first, second):
        assert min(stored[row], 1 - stored[row]) * 2 * n >= 59.5
    (block,) = made.provenance["blocks"].values()
    assert (block["n_variants"], block["n_dropped_mac"]) == (15, 2)  # row 505 and the 49.75 row
    table = (tmp_path / "panel" / "EUR" / "22" / "20000000-20061000.tsv").read_text()
    cpra = dict(zip(real.rows.tolist(), real.cpra.tolist(), strict=True))
    assert f"{cpra[first]}\t" not in table and f"{cpra[second]}\t" in table


#: The non-PAR X block's first two rows: 26 and 50 males carry ALT (dosage 2, one copy each),
#: everyone else REF. A male's copy counted twice would give 52 and 100, both over the floor.
X_CARRIERS = (26, 50)


@pytest.fixture(scope="module")
def x_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A one-Store Genotype Store of chr22's records relabelled non-PAR X, every male
    hemizygous (`test_build_ploidy`), the block's first two rows carried by `X_CARRIERS` males."""
    import test_build_ploidy as ploidy

    from opengwasdb.ld.build import build_genotypes

    root = tmp_path_factory.mktemp("x-store")
    calls = ploidy.hemizygous(fx.hard_calls()[ploidy.chr22()], ploidy.MALES)
    at = int(np.searchsorted(ploidy.chr22(), block_rows()[0]))
    males = np.flatnonzero(ploidy.MALES)
    for offset, carriers in enumerate(X_CARRIERS):
        calls[at + offset] = 0
        calls[at + offset, males[:carriers]] = 2
    build_genotypes(fx.inputs(ploidy.write(root / "x", "X", calls), 0), root / "store")
    return root / "store"


def test_mac_on_non_par_x_counts_a_male_s_one_copy(x_store: Path, tmp_path: Path) -> None:
    from opengwasdb.ld.build.cpra_panel import BlockSpan, generate_panel
    from opengwasdb.variants.ploidy import Zone

    span = BlockSpan("X", BLOCK[1], BLOCK[2])
    with GenotypeStoreSource.open(x_store) as source:
        found = source.block_rows(span, Zone.X_HEMIZYGOUS)
        made = generate_panel(source, [span], tmp_path / "panel", ancestry="EUR")
    assert found.mac[:2].tolist() == [26.0, 50.0]
    table = (tmp_path / "panel" / "EUR" / "X" / f"{BLOCK[1]}-{BLOCK[2]}.tsv").read_text()
    assert f"{found.cpra[0]}\t" not in table and f"{found.cpra[1]}\t" in table
    (block,) = made.provenance["blocks"].values()
    assert block["mac_floor"] == 50 and block["n"] == 771


class _Provenance:
    """The store's reader, its provenance's filesets replaced by `filesets`."""

    def __init__(self, reader: Any, filesets: list[dict[str, Any]]) -> None:
        self._reader = reader
        self.provenance = {**reader.provenance, "filesets": filesets}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._reader, name)


def test_mac_on_non_par_x_takes_its_sexes_from_every_psam(x_store: Path, tmp_path: Path) -> None:
    """X's fileset's psam gives no SEX; another fileset's, read for another mask, gives every
    sample's, as the build reads sexes from every psam (`passes.plan`). The carriers' one copy
    each is counted from those sexes, selected to X's own samples."""
    from ogquery.ld.genotypes.reader import GenotypeReader

    from opengwasdb.ld.build.cpra_panel import BlockSpan
    from opengwasdb.variants.ploidy import Zone

    reader = GenotypeReader.open(x_store)
    try:
        (fileset,) = reader.provenance["filesets"]
        psam = x_store / str(fileset["psam"]["path"])
        unsexed = tmp_path / "unsexed.psam"
        lines = psam.read_text().splitlines()
        unsexed.write_text("".join(f"{line.split()[0]}\n" for line in lines))
        assert "SEX" in psam.read_text().splitlines()[0]
        filesets = [
            {**fileset, "psam": {**fileset["psam"], "path": str(unsexed)}},
            {**fileset, "mask": int(fileset.get("mask", 0)) + 1,
             "psam": {**fileset["psam"], "path": str(psam)}},
        ]
        source = GenotypeStoreSource(_Provenance(reader, filesets), x_store)
        found = source.block_rows(BlockSpan("X", BLOCK[1], BLOCK[2]), Zone.X_HEMIZYGOUS)
    finally:
        reader.close()
    assert found.mac[:2].tolist() == [26.0, 50.0]
