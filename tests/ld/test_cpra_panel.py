"""#535 / ADR 0114: a CPRA-native completion panel generated from a CPRA Genotype Store.

The source is the Test Panel's Genotype Store built at k = 0, so its r is Pearson's r of ALT
dosages. Every expectation is worked from the Test Panel's own hard calls, never from the
generator or the store's reader: a row's MAC is its minor allele count over the kept samples,
and the r the eigenvectors must reproduce is `numpy.corrcoef` of the rows' ALT dosages.

The block is chr22:20,000,000-20,061,000, which holds Test Panel rows 495-511. All pass the
store's own filters (MAC >= 20); row 505 (MAC 33) is below the panel's floor of 50, so the panel
drops it and holds 16 rows, two of them indels.
"""

from __future__ import annotations

import json
from pathlib import Path

import build_fixtures as fx
import numpy as np
import numpy.typing as npt
import panel_genome
import pytest
import testdata
from ogquery.genome import ByteGenome

from opengwasdb.ld.build.cpra_panel import GeneratedPanel
from opengwasdb.ld.build.inputs import read_keep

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


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from opengwasdb.ld.build import build_genotypes

    out = tmp_path_factory.mktemp("cpra-genotype-store") / "sidecar"
    build_genotypes(fx.inputs(testdata.panel().pgen, 0), out)
    return out


@pytest.fixture(scope="module")
def generated(store: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, GeneratedPanel]:
    from opengwasdb.ld.build.cpra_panel import BlockSpan, GenotypeStoreSource, generate_panel

    root = tmp_path_factory.mktemp("cpra-panel") / "panel"
    with GenotypeStoreSource.open(store) as source:
        made = generate_panel(source, [BlockSpan(*BLOCK)], root, ancestry="EUR")
    return root, made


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


def test_its_eigenvectors_reproduce_the_alt_dosage_r(
    generated: tuple[Path, GeneratedPanel],
) -> None:
    root, _made = generated
    table, arrays = _block_files(root)
    by_cpra = dict(zip(fx.cpras(panel_rows()), panel_rows().tolist(), strict=True))
    order = [by_cpra[row["cpra"]] for row in table]
    expected = np.corrcoef(fx.hard_calls()[order][:, kept_columns()].astype(np.float64))
    values, vectors = arrays["values"], arrays["vectors"]
    k = vectors.shape[1]
    assert len(values) == len(table) and 0 < k <= len(table)
    rebuilt = vectors @ np.diag(values[:k]) @ vectors.T
    # The store quantises r at 1/511; the vectors left out hold the rest of the eigenvalue mass.
    tolerance = 1.0 / 511 + float(np.maximum(values[k:], 0).sum())
    assert np.abs(rebuilt - expected).max() <= tolerance
    # The fixture's r is signed: an ALT-signed panel keeps some r negative.
    assert (expected < -0.05).any()


def test_its_provenance_names_the_genome_the_source_and_the_rules(
    generated: tuple[Path, GeneratedPanel], store: Path
) -> None:
    root, made = generated
    record = json.loads((root / "EUR" / "cpra_panel.json").read_text())["cpra_panel"]
    attributes = json.loads((store / "zarr.json").read_text())["attributes"]["genotype_store"]
    genome = attributes["cpra_normal_form"]["sequence"]["digest"]
    assert record["sequence_digest"] == genome
    import hashlib

    (source,) = record["sources"]
    assert source == {
        "kind": "genotype_store",
        "id": fx.PANEL_ID,
        "digest": hashlib.sha256((store / "zarr.json").read_bytes()).hexdigest(),
        "location": str(store),
    }
    assert record["rules"]["mac_min"] == 50 and record["rules"]["mac_min_haploid"] == 10
    (block,) = record["blocks"].values()
    assert block["source"] == 0 and block["n_variants"] == 16 and block["n_dropped_mac"] == 1
    from opengwasdb.completion.ld_panel import PanelIdentity, PanelSource

    assert made.digest == PanelIdentity.read(PanelSource(str(root), "EUR")).digest


def test_the_generated_panel_loads_with_no_row_flipped_or_unplaced(
    generated: tuple[Path, GeneratedPanel],
) -> None:
    from opengwasdb.completion.ld_panel import list_all_blocks

    root, _made = generated
    genome = ByteGenome.open(panel_genome.genome_for((testdata.panel().pgen,)))
    with genome:
        (block,) = list_all_blocks(root, "EUR", "22", genome=genome)
    assert block.n_ld_snps == 16
    assert not block.flipped.any()
    assert all(alid is not None for alid in block.alids)
    assert sum(block.unplaced_indels.values()) == 0 and block.unplaced_indels["no_reference"] == 0
    assert sum(block.unplaced_snvs.values()) == 0
    assert block.n_indels == block.n_indels_placed == 2
    assert block.eaf_for_a1() is block.oriented_eaf


def test_a_panel_on_another_genome_is_refused_naming_both_digests(
    generated: tuple[Path, GeneratedPanel], tmp_path: Path
) -> None:
    from opengwasdb.completion.ld_panel import PanelGenomeMismatch, list_all_blocks

    root, made = generated
    panel_digest = made.provenance["sequence_digest"]
    other = panel_genome.with_base((testdata.panel().pgen,), "21", 1, "A", tmp_path / "g.bytes")
    with ByteGenome.open(other) as genome:
        assert genome.digest() != panel_digest
        with pytest.raises(PanelGenomeMismatch) as refused:
            list_all_blocks(root, "EUR", "22", genome=genome)
    assert panel_digest in str(refused.value) and genome.digest() in str(refused.value)


def test_a_cpra_native_panel_is_refused_to_a_0_3_completion(
    generated: tuple[Path, GeneratedPanel],
) -> None:
    from opengwasdb.completion.ld_panel import list_all_blocks
    from opengwasdb.ld.format.cpra_panel import CpraPanelError

    root, _made = generated
    with pytest.raises(CpraPanelError, match="0.4.0"):
        list_all_blocks(root, "EUR", "22")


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
