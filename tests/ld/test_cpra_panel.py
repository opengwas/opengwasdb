"""#535 / ADR 0114: a CPRA-native completion panel generated from a CPRA Genotype Store.

The source is the Test Panel's Genotype Store built at k = 0, so its r is Pearson's r of ALT
dosages. Every expectation is worked from the Test Panel's own hard calls, never from the
generator or the store's reader: a row's MAC is its minor allele count over the kept samples,
and the r the eigenvectors must reproduce is `numpy.corrcoef` of the rows' ALT dosages, to float
precision: the panel's LD is the dosages', never the store's rounded and masked r.

The block is chr22:20,000,000-20,061,000, which holds Test Panel rows 495-511. All pass the
store's own filters (MAC >= 20); row 505 (MAC 33) is below the panel's floor of 50, so the panel
drops it and holds 16 rows, two of them indels.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import build_fixtures as fx
import numpy as np
import numpy.typing as npt
import panel_genome
import pytest
import testdata
from ogquery.genome import ByteGenome

from opengwasdb.completion.ld_panel import open_cpra_panel
from opengwasdb.ld.build.cpra_panel import GeneratedPanel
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
    assert block == {
        "source": 0, "n_variants": 16, "n_dropped_mac": 1, "n": len(kept_columns()),
        "source_mac_floor": 20, "mac_floor": 50, "rank": int(np.linalg.matrix_rank(centred)),
        "components": block["components"], "variance": block["variance"],
    }
    from opengwasdb.completion.ld_panel import PanelIdentity, PanelSource

    assert made.digest == PanelIdentity.read(PanelSource(str(root), "EUR")).digest


def test_the_generated_panel_loads_with_no_row_flipped_or_unplaced(
    generated: tuple[Path, GeneratedPanel],
) -> None:
    from opengwasdb.completion.ld_panel import list_all_blocks

    root, _made = generated
    with panel_genome_handle() as genome:
        assert open_cpra_panel(root, "EUR", genome) is not None
        (block,) = list_all_blocks(root, "EUR", "22", genome=genome)
    assert block.n_ld_snps == 16
    assert not block.flipped.any()
    assert all(alid is not None for alid in block.alids)
    assert sum(block.unplaced_indels.values()) == 0 and block.unplaced_indels["no_reference"] == 0
    assert sum(block.unplaced_snvs.values()) == 0
    assert block.n_indels == block.n_indels_placed == 2
    assert block.eaf_for_a1() is block.oriented_eaf


def test_a_panel_on_another_genome_is_refused_at_open_naming_both_digests(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path
) -> None:
    from opengwasdb.completion.ld_panel import PanelGenomeMismatch

    root, made = generated
    panel_digest = made.provenance["sequence_digest"]
    other = panel_genome.with_base((testdata.panel().pgen,), "21", 1, "A", tmp_path / "g.bytes")
    with ByteGenome.open(other) as genome:
        assert genome.digest() != panel_digest
        with pytest.raises(PanelGenomeMismatch) as refused:
            open_cpra_panel(root, "EUR", genome)
    assert panel_digest in str(refused.value) and genome.digest() in str(refused.value)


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


@pytest.mark.parametrize("fault", ["undeclared", "missing", "no_npz"])
def test_open_refuses_blocks_the_provenance_does_not_reconcile_with(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path, fault: str
) -> None:
    root = _copy(generated, tmp_path)
    stem = _stem(root)
    if fault == "undeclared":
        for suffix in (".tsv", ".ldeig.npz"):
            shutil.copy(stem.with_suffix(suffix), stem.with_name("1-2").with_suffix(suffix))
    elif fault == "missing":
        for suffix in (".tsv", ".ldeig.npz"):
            stem.with_suffix(suffix).unlink()
    else:
        stem.with_suffix(".ldeig.npz").unlink()
    with panel_genome_handle() as genome, pytest.raises(CpraPanelError, match="22/"):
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


def _without_vectors(stem: Path) -> None:
    path = stem.with_suffix(".ldeig.npz")
    with np.load(path) as saved:
        kept = {name: saved[name] for name in saved.files if name != "vectors"}
    with path.open("wb") as handle:
        np.savez(handle, **kept)


def test_a_block_without_its_eigenvectors_is_refused_at_load(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path
) -> None:
    from opengwasdb.completion.ld_panel import list_all_blocks

    root = _copy(generated, tmp_path)
    _without_vectors(_stem(root))
    with panel_genome_handle() as genome, pytest.raises(CpraPanelError, match="vectors"):
        list_all_blocks(root, "EUR", "22", genome=genome)


def test_a_block_whose_eigenvectors_go_missing_is_refused_not_skipped(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path
) -> None:
    """Loaded whole, then its `.ldeig.npz` loses `vectors` before the block is completed:
    `run_block` refuses it, where a block keyed on read would be warned of and skipped."""
    from opengwasdb.completion.block import ObservedReader, run_block
    from opengwasdb.completion.ld_panel import LDBlock, list_all_blocks

    root = _copy(generated, tmp_path)
    with panel_genome_handle() as genome:
        (block,) = list_all_blocks(root, "EUR", "22", genome=genome)
    _without_vectors(_stem(root))

    def no_reader(_block: LDBlock, _keys: list[str | None]) -> tuple[list[int], ObservedReader]:
        raise AssertionError("the block's LD is read before any Analysis")

    with pytest.raises(CpraPanelError, match="vectors"):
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
    from opengwasdb.completion.ld_panel import PanelIdentity, PanelSource

    assert printed["panel_digest"] == PanelIdentity.read(
        PanelSource(str(tmp_path / "panel"), "EUR")
    ).digest
    assert main(argv) == 2  # a panel is written once
