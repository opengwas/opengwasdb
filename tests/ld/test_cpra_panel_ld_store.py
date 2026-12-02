"""#539: a CPRA-native panel block from an LD Store, and a panel composed of several sources.

Three stores are built from the Test Panel on one Byte Genome, the genome its chr21 and chr22
records and a PAR1 fileset's records imply (`joint_genome`):
- `ld_store`, an LD Store of the Test Panel at k = 0 and Pan-UKB's scale, 2047 (ADR 0090), so
  its r is Pearson's r of ALT dosages, quantised to 1/2047;
- `genotypes`, the Test Panel's Genotype Store at k = 0: the same 771 samples, unquantised;
- `par_genotypes`, a Genotype Store of chr22's records relabelled into X's PAR1.

Every expectation is worked from the Test Panel's hard calls, never from the generator or a
store's reader: the r of a block is `numpy.corrcoef` of its rows' ALT dosages, and its stored
quantisation is that r rounded to 1/2047 here (`np.rint`, as spec §3 rounds).

The block is chr22:20,000,000-20,061,000, which holds 16 rows at MAC >= 50 (`test_cpra_panel`).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import numpy.typing as npt
import panel_genome
import pytest
import test_build_ploidy as ploidy
import testdata
from ogquery.genome import ByteGenome
from ogquery.ld.format import InputError
from test_cpra_panel import BLOCK, kept_columns, panel_rows

from opengwasdb.completion.ld_panel import (
    PanelIdentity,
    PanelSource,
    list_all_blocks,
    open_cpra_panel,
    panel_digest,
)
from opengwasdb.ld.build.cpra_panel import (
    BlockSpan,
    GeneratedPanel,
    GenotypeStoreSource,
    Part,
    composite_parts,
    generate_composite,
    generate_panel,
)
from opengwasdb.ld.build.ld_store_source import LdStoreSource
from opengwasdb.ld.format import cpra_panel as fmt
from opengwasdb.ld.format.cpra_panel import CpraPanelError
from opengwasdb.ld.format.provenance import provenance_sha256
from opengwasdb.variants.ploidy import Zone

#: Pan-UKB EUR's scale (ld-store §3): r̂ = code / 2047, at most 1/4094 from r.
SCALE = 2047
#: PAR1 positions of the relabelled chr22 records, 50 bp apart (`test_build_ploidy`).
PAR_SPAN = BlockSpan("X", ploidy.PAR1_FROM, ploidy.PAR1_FROM + 50 * 600)

pytestmark = pytest.mark.timeout(60)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The three stores, on one genome."""
    import opengwasdb.ld
    from opengwasdb.ld.build import build_genotypes

    root = tmp_path_factory.mktemp("cpra-panel-ld-store")
    calls = fx.hard_calls()[ploidy.chr22()]
    positions = ploidy.PAR1_FROM + np.arange(len(ploidy.chr22()), dtype=np.int64) * 50
    par = ploidy.write(root / "par", "X", calls, positions=positions)
    genome = panel_genome.genome_for((testdata.panel().pgen, par))
    pgen = testdata.panel().pgen
    out = {"genome": genome}
    out["ld_store"] = root / "ld.store"
    opengwasdb.ld.build(fx.inputs(pgen, 0, r_scale=SCALE, byte_genome=genome), out["ld_store"])
    out["genotypes"] = root / "genotypes"
    build_genotypes(fx.inputs(pgen, 0, byte_genome=genome), out["genotypes"])
    out["par_genotypes"] = root / "par-genotypes"
    build_genotypes(fx.inputs(par, 0, byte_genome=genome), out["par_genotypes"])
    return out


def _attributes(store: Path, key: str) -> dict[str, Any]:
    attributes: dict[str, Any] = json.loads((store / "zarr.json").read_text())["attributes"][key]
    return attributes


def _dosage_r(cpras: list[str]) -> npt.NDArray[np.float64]:
    """`numpy.corrcoef` of the named rows' ALT dosages over the kept samples, in that order."""
    by_cpra = dict(zip(fx.cpras(panel_rows()), panel_rows().tolist(), strict=True))
    order = [by_cpra[key] for key in cpras]
    return np.corrcoef(fx.hard_calls()[order][:, kept_columns()].astype(np.float64))


def _block(root: Path, chrom: str = BLOCK[0], name: str = f"{BLOCK[1]}-{BLOCK[2]}") -> Any:
    stem = root / "EUR" / chrom / name
    lines = stem.with_suffix(".tsv").read_text().splitlines()
    header = lines[0].split("\t")
    table = [dict(zip(header, line.split("\t"), strict=True)) for line in lines[1:]]
    with np.load(stem.with_suffix(".ldeig.npz")) as saved:
        return table, saved["values"].copy(), saved["vectors"].copy()


def _whole(source: Any, root: Path) -> GeneratedPanel:
    """The block generated from `source` with every component kept, so it is the whole r."""
    return generate_panel(source, [BlockSpan(*BLOCK)], root, ancestry="EUR", stored_variance=1.0)


@pytest.fixture(scope="module")
def both(built: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The block generated whole from the LD Store and from the Genotype Store."""
    roots = {kind: tmp_path_factory.mktemp(f"whole-{kind}") / "panel" for kind in ("ld", "gt")}
    with LdStoreSource.open(built["ld_store"]) as source:
        _whole(source, roots["ld"])
    with GenotypeStoreSource.open(built["genotypes"]) as genotypes:
        _whole(genotypes, roots["gt"])
    return roots


def test_the_fixtures_hold_what_they_name(built: dict[str, Path]) -> None:
    ld = _attributes(built["ld_store"], "ld_store")
    assert ld["format_version"] == "0.3.0" and ld["encoding"]["r_scale"] == SCALE
    assert ld["panel"]["n"] == len(kept_columns()) == 771 and ld["adjustment"]["k"] == 0
    assert ld["near_bp"] == 3_000_000
    digests = {
        _attributes(built[name], key)["cpra_normal_form"]["sequence"]["digest"]
        for name, key in [("ld_store", "ld_store"), ("genotypes", "genotype_store"),
                          ("par_genotypes", "genotype_store")]
    }
    assert len(digests) == 1  # one genome
    v = testdata.variants()
    chr22 = v.pos[v.chrom == "22"]
    assert chr22.max() - chr22.min() > 3_000_000  # a block can span past the Near Band


def test_an_ld_store_block_and_a_genotype_store_block_of_the_same_samples_agree(
    both: dict[str, Path],
) -> None:
    """The same 771 samples' r, read from an LD Store (quantised to 1/2047) and from a Genotype
    Store (unquantised dosages): each block's eigensystem is its source's r, and the two agree
    within what the quantisation moves, worked from the hard calls alone.

    E = r̂ - r is the quantisation, every element at most 1/4094. By Weyl, each eigenvalue of r̂
    is within ‖E‖₂ of r's; clipping r̂'s negative eigenvalues to 0 brings them nearer r's, all
    non-negative. By Davis-Kahan, an eigenvector of r whose eigenvalue is `gap` from its
    neighbours turns by at most sin θ ≤ 2‖E‖₂ / gap."""
    ld_table, ld_values, ld_vectors = _block(both["ld"])
    gt_table, gt_values, gt_vectors = _block(both["gt"])
    assert [row["cpra"] for row in ld_table] == [row["cpra"] for row in gt_table]
    for ld_row, gt_row in zip(ld_table, gt_table, strict=True):
        assert float(ld_row["alt_frequency"]) == pytest.approx(float(gt_row["alt_frequency"]),
                                                              abs=1e-7)
    r = _dosage_r([row["cpra"] for row in gt_table])
    quantised = np.rint(r * SCALE) / SCALE
    error = np.linalg.norm(quantised - r, 2)
    assert 0 < np.abs(quantised - r).max() <= 1 / (2 * SCALE)

    # Each block is its own source's r: the dosages' exactly, the LD Store's r̂ projected onto
    # the positive semi-definite matrices (its negative eigenvalues set to 0).
    truth = np.linalg.eigvalsh(r)[::-1]
    np.testing.assert_allclose(gt_values, np.clip(truth, 0, None), atol=1e-10)
    stored = np.linalg.eigvalsh(quantised)[::-1]
    np.testing.assert_allclose(ld_values, np.clip(stored, 0, None), atol=1e-10)
    k = ld_vectors.shape[1]
    rebuilt = ld_vectors @ np.diag(ld_values[:k]) @ ld_vectors.T
    np.testing.assert_allclose(rebuilt, quantised, atol=-stored.min(initial=0.0) + 1e-10)

    # The two agree within the quantisation, and differ: the comparison is not of one path.
    assert np.abs(ld_values - gt_values).max() <= error + 1e-12
    assert np.abs(ld_values - gt_values).max() > 1e-9
    assert np.abs(rebuilt - r).max() <= 1 / (2 * SCALE) + error + 1e-12
    gaps = np.where(np.eye(len(truth), dtype=bool), np.inf, np.abs(truth[:, None] - truth))
    separated = [i for i in range(min(k, gt_vectors.shape[1])) if gaps[i].min() > 4 * error]
    assert len(separated) >= 3
    for i in separated:
        cosine = abs(float(ld_vectors[:, i] @ gt_vectors[:, i]))
        assert np.sqrt(max(0.0, 1 - cosine**2)) <= 2 * error / gaps[i].min() + 1e-9, i


def test_the_ld_store_block_records_its_source_and_its_quantisation(
    built: dict[str, Path], both: dict[str, Path]
) -> None:
    record = json.loads((both["ld"] / "EUR" / "cpra_panel.json").read_text())["cpra_panel"]
    attributes = _attributes(built["ld_store"], "ld_store")
    assert record["sources"] == [{
        "kind": "ld_store",
        "id": fx.PANEL_ID,
        "digest": provenance_sha256(attributes),
        "location": str(built["ld_store"]),
    }]
    assert record["sequence_digest"] == attributes["cpra_normal_form"]["sequence"]["digest"]
    (block,) = record["blocks"].values()
    assert (block["source"], block["n"], block["n_variants"], block["n_dropped_mac"]) == (
        0, 771, 16, 1
    )
    assert (block["source_mac_floor"], block["mac_floor"]) == (20, 50)
    # The block's rank is 13 of 16 for exact duplicates, which round to one code: no eigenvalue
    # of its stored r is negative past float error (`test_quantisation_s_negative_...`).
    table, _values, _vectors = _block(both["ld"])
    stored = np.linalg.eigvalsh(np.rint(_dosage_r([r["cpra"] for r in table]) * SCALE) / SCALE)
    assert stored.min() > -1e-12 and block["rank"] == 13
    assert block["quantisation"] == {
        "r_scale": SCALE, "negative_eigenvalues": 0, "negative_mass": 0.0
    }
    assert record["rules"]["ld"] == {"ld_store": fmt.LD_FROM_STORED_R}


def test_quantisation_s_negative_eigenvalues_are_set_to_0_and_recorded() -> None:
    """r of 12 rows over 6 samples has rank 6, and rounding it to 1/2047 moves its six zero
    eigenvalues either way: the negative ones are set to 0 and counted, every one within
    m/(2s), and the rest are r̂'s own, worked with numpy alone."""
    from opengwasdb.ld.build.ld_store_source import correlation_eigensystem

    dosages = np.random.default_rng(539).integers(0, 3, size=(6, 12)).astype(np.float64)
    r = np.corrcoef(dosages, rowvar=False)
    quantised = np.rint(r * SCALE) / SCALE
    expected = np.linalg.eigvalsh(quantised)[::-1]
    negative = expected[expected < -1e-12]
    assert len(negative) >= 2 and negative.min() < -1e-5  # the fixture's quantisation shows
    assert -negative.min() <= 12 / (2 * SCALE)
    made = correlation_eigensystem(quantised, SCALE, BlockSpan(*BLOCK))
    np.testing.assert_allclose(made.values, np.clip(expected, 0, None), atol=1e-12)
    assert made.rank == int((expected > 1e-12).sum())
    assert made.quantisation == {
        "r_scale": SCALE, "negative_eigenvalues": len(negative),
        "negative_mass": pytest.approx(float(-negative.sum()), abs=1e-12),
    }
    rebuilt = made.vectors @ np.diag(made.values[: made.rank]) @ made.vectors.T
    np.testing.assert_allclose(rebuilt, quantised, atol=-negative.min() + 1e-12)


class _Reader:
    """An LD Store's reader with `edit` applied to every r matrix it reads."""

    def __init__(self, reader: Any, edit: Any) -> None:
        self._reader, self._edit = reader, edit

    def __getattr__(self, name: str) -> Any:
        return getattr(self._reader, name)

    def region_r(self, start: int, stop: int) -> npt.NDArray[np.float64]:
        out: npt.NDArray[np.float64] = self._edit(self._reader.region_r(start, stop).copy())
        return out


@pytest.fixture
def ld_reader(built: dict[str, Path]) -> Iterator[Any]:
    from ogquery.ld.store.reader import StoreReader

    reader = StoreReader.open(built["ld_store"])
    try:
        yield reader
    finally:
        reader.close()


def _one_pair_unstored(r: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r[1, 4] = r[4, 1] = np.nan
    return r


def _not_a_correlation(r: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Three rows each at r = 0.9 with the next, and the first and third at -0.9: no samples
    give it, and its smallest eigenvalue, -0.8, is far past what rounding to 1/2047 can move."""
    r[:3, :3] = [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]
    return r


@pytest.mark.parametrize(
    ("edit", "named"),
    [(_one_pair_unstored, "holds no r for 1 pair"), (_not_a_correlation, "not a correlation")],
)
def test_an_ld_store_block_without_a_whole_correlation_is_refused(
    ld_reader: Any, built: dict[str, Path], tmp_path: Path, edit: Any, named: str
) -> None:
    """A pair inside the block the store holds no r for (`pair_r`'s NaN) is refused, never set
    to 0; so is an r no samples could give."""
    source = LdStoreSource(_Reader(ld_reader, edit), built["ld_store"])
    with pytest.raises(InputError, match=named) as refused:
        generate_panel(source, [BlockSpan(*BLOCK)], tmp_path / "panel", ancestry="EUR")
    assert "22/20000000-20061000" in str(refused.value)
    assert not (tmp_path / "panel" / "EUR").exists()


def test_an_ld_store_block_past_the_near_band_is_refused(
    built: dict[str, Path], tmp_path: Path
) -> None:
    """A block whose rows lie more than near_bp apart needs pairs the LD Store holds only as
    Far Pairs or the Bound: refused before any r is read, naming the block and near_bp."""
    v = testdata.variants()
    first = int(v.pos[v.chrom == "22"].min())
    span = BlockSpan("22", first, first + 3_500_000)
    with LdStoreSource.open(built["ld_store"]) as source:
        held = source.block_rows(span, Zone.DIPLOID).position
        assert held.max() - held.min() > 3_000_000
        with pytest.raises(InputError, match="3,000,000") as refused:
            generate_panel(source, [span], tmp_path / "panel", ancestry="EUR")
    assert span.name in str(refused.value) and "Near Band" in str(refused.value)


@pytest.fixture(scope="module")
def composite(
    built: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, GeneratedPanel, list[Part]]:
    """The EUR composite's split of a chr22 block and a PAR1 block: chr22 from the LD Store,
    PAR1 from the Genotype Store (#526)."""
    root = tmp_path_factory.mktemp("composite") / "panel"
    spans = [BlockSpan(*BLOCK), PAR_SPAN]
    with LdStoreSource.open(built["ld_store"]) as ld, \
            GenotypeStoreSource.open(built["par_genotypes"]) as genotypes:
        parts = composite_parts(spans, ld_store=ld, genotypes=genotypes)
        made = generate_composite(parts, root, ancestry="EUR")
    return root, made, parts


def test_a_composite_loads_with_each_block_s_source_and_passes_the_one_gate(
    built: dict[str, Path], composite: tuple[Path, GeneratedPanel, list[Part]]
) -> None:
    root, made, parts = composite
    assert [[span.name for span in part.blocks] for part in parts] == [
        ["22/20000000-20061000"], [PAR_SPAN.name]
    ]
    record = made.provenance
    assert [(s["kind"], s["location"]) for s in record["sources"]] == [
        ("ld_store", str(built["ld_store"])), ("genotype_store", str(built["par_genotypes"]))
    ]
    assert record["sources"][1]["digest"] == provenance_sha256(
        _attributes(built["par_genotypes"], "genotype_store")
    )
    assert {name: block["source"] for name, block in record["blocks"].items()} == {
        "22/20000000-20061000": 0, PAR_SPAN.name: 1
    }
    assert set(record["rules"]["ld"]) == {"ld_store", "genotype_store"}
    assert "quantisation" not in record["blocks"][PAR_SPAN.name]
    with ByteGenome.open(built["genome"]) as genome:
        identity = PanelIdentity.read(PanelSource(root, "EUR"), genome=genome)
        assert identity.opened is not None and made.digest == panel_digest(root, "EUR", genome)
        loaded = [
            block for chrom in ("22", "X")
            for block in list_all_blocks(root, "EUR", chrom, genome=genome, panel=identity.opened)
        ]
    assert [block.block_id for block in loaded] == ["22/20000000-20061000", PAR_SPAN.name]
    assert loaded[0].n_ld_snps == 16 and loaded[1].n_ld_snps > 16
    for block in loaded:
        assert not block.flipped.any() and all(alid is not None for alid in block.alids)
        assert block.unplaced_indels["no_reference"] == 0 and sum(block.unplaced_snvs.values()) == 0
    assert [s["n_blocks"] for s in identity.lineage["ld_panel_sources"]] == [1, 1]


def test_a_source_on_another_genome_is_refused_naming_both(
    built: dict[str, Path], tmp_path: Path
) -> None:
    """The Genotype Store of the Test Panel's own genome, which lacks PAR1's records, beside the
    LD Store on the joint genome: refused before any block is read, naming both digests."""
    from opengwasdb.ld.build import build_genotypes

    other = tmp_path / "other"
    build_genotypes(fx.inputs(testdata.panel().pgen, 0), other)
    with LdStoreSource.open(built["ld_store"]) as ld, GenotypeStoreSource.open(other) as gt:
        assert ld.sequence_digest != gt.sequence_digest
        parts = [Part(ld, [BlockSpan(*BLOCK)]), Part(gt, [BlockSpan("21", 1, 2)])]
        with pytest.raises(InputError) as refused:
            generate_composite(parts, tmp_path / "panel", ancestry="EUR")
    assert ld.sequence_digest in str(refused.value) and gt.sequence_digest in str(refused.value)
    assert not (tmp_path / "panel" / "EUR").exists()


class _Unread:
    """A source that refuses to be read: the composite's checks run before any block."""

    ld_from = "nowhere: it is never read"

    def __init__(self, kind: str) -> None:
        import hashlib

        self.sequence_digest = "0" * 64
        digest = hashlib.sha256(kind.encode()).hexdigest()
        self.record = {"kind": kind, "id": kind, "digest": digest, "location": kind}

    def block_rows(self, *_args: Any) -> Any:
        raise AssertionError("a block was read before the composite was checked")

    eigensystem = block_rows


#: #519's X, Y and MT blocks at PAR1, its boundary, the last non-PAR block, PAR2, Y and MT
#: (`make_non_autosomal_regions`, sha256 1ad80ecf...), and a chr22 block.
NON_AUTOSOMAL = [
    BlockSpan("X", 10_001, 2_781_479), BlockSpan("X", 2_781_480, 3_850_000),
    BlockSpan("X", 153_530_000, 155_701_382), BlockSpan("X", 155_701_383, 156_030_895),
    BlockSpan("Y", 2_781_480, 56_887_902), BlockSpan("MT", 1, 16_569),
    BlockSpan("22", 20_000_000, 20_061_000),
]


def test_the_eur_split_takes_par_y_and_mt_from_the_genotype_store() -> None:
    ld, gt = _Unread("ld_store"), _Unread("genotype_store")
    parts = composite_parts(NON_AUTOSOMAL, ld_store=ld, genotypes=gt)
    assert [(part.source, [s.name for s in part.blocks]) for part in parts] == [
        (ld, ["X/2781480-3850000", "X/153530000-155701382", "22/20000000-20061000"]),
        (gt, ["X/10001-2781479", "X/155701383-156030895", "Y/2781480-56887902", "MT/1-16569"]),
    ]


@pytest.mark.parametrize(
    ("parts", "named"),
    [
        # A block across PAR1's end: two ploidy zones, refused (ADR 0109 D4).
        ([("ld_store", [BlockSpan("X", 2_700_000, 2_800_000)])], "pseudoautosomal"),
        # One block from both sources.
        ([("ld_store", [BlockSpan(*BLOCK)]), ("genotype_store", [BlockSpan(*BLOCK)])],
         "22/20000000-20061000"),
        # Blocks of two sources overlapping by more than a shared endpoint.
        ([("ld_store", [BlockSpan("22", 1, 100)]), ("genotype_store", [BlockSpan("22", 50, 200)])],
         "overlap"),
        # One source given twice.
        ([("ld_store", [BlockSpan("22", 1, 100)]), ("ld_store", [BlockSpan("22", 100, 200)])],
         "twice"),
    ],
)
def test_no_block_crosses_a_par_or_mixes_sources(
    tmp_path: Path, parts: list[tuple[str, list[BlockSpan]]], named: str
) -> None:
    sources = {kind: _Unread(kind) for kind in ("ld_store", "genotype_store")}
    given = [Part(sources[kind], spans) for kind, spans in parts]
    with pytest.raises(InputError, match=named):
        generate_composite(given, tmp_path / "panel", ancestry="EUR")
    assert not (tmp_path / "panel" / "EUR").exists()


def test_blocks_sharing_an_endpoint_are_one_composite(
    built: dict[str, Path], tmp_path: Path
) -> None:
    """Blocks inclusive at both ends share their boundary row, as every regions file cuts them
    (ADR 0072): two blocks of two sources meeting at one position are a composite."""
    start, middle, end = BLOCK[1], 20_030_000, BLOCK[2]
    with LdStoreSource.open(built["ld_store"]) as ld, \
            GenotypeStoreSource.open(built["genotypes"]) as gt:
        made = generate_composite(
            [Part(ld, [BlockSpan("22", start, middle)]), Part(gt, [BlockSpan("22", middle, end)])],
            tmp_path / "panel", ancestry="EUR",
        )
    assert {name: block["source"] for name, block in made.provenance["blocks"].items()} == {
        f"22/{start}-{middle}": 0, f"22/{middle}-{end}": 1
    }


def test_the_cli_generates_the_composite_and_records_its_regions_files(
    built: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import hashlib

    from opengwasdb.ld.cli import main

    regions = tmp_path / "regions.tsv"
    regions.write_text(
        "chr\tstart\tend\n"
        f"{BLOCK[0]}\t{BLOCK[1]}\t{BLOCK[2]}\n{PAR_SPAN.chrom}\t{PAR_SPAN.start}\t{PAR_SPAN.end}\n"
    )
    argv = ["panel", str(tmp_path / "panel"), "--ld-store", str(built["ld_store"]),
            "--genotypes", str(built["par_genotypes"]), "--blocks", str(regions),
            "--ancestry", "EUR", "--threads", "1"]
    assert main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    assert (printed["n_blocks"], printed["empty_blocks"]) == (2, [])
    assert [s["kind"] for s in printed["sources"]] == ["ld_store", "genotype_store"]
    record = json.loads((tmp_path / "panel" / "EUR" / "cpra_panel.json").read_text())
    assert record["cpra_panel"]["rules"]["regions"] == [
        {"path": str(regions), "sha256": hashlib.sha256(regions.read_bytes()).hexdigest()}
    ]
    with ByteGenome.open(built["genome"]) as genome:
        assert printed["panel_digest"] == panel_digest(tmp_path / "panel", "EUR", genome)


@pytest.mark.parametrize(
    "quantisation",
    [{"r_scale": 0, "negative_eigenvalues": 0, "negative_mass": 0.0},
     {"r_scale": SCALE, "negative_eigenvalues": 0, "negative_mass": -1.0},
     {"r_scale": SCALE, "negative_eigenvalues": 0}],
)
def test_a_block_s_malformed_quantisation_is_refused_at_the_gate(
    built: dict[str, Path], both: dict[str, Path], tmp_path: Path, quantisation: dict[str, Any]
) -> None:
    import shutil

    root = tmp_path / "panel"
    shutil.copytree(both["ld"], root)
    path = root / "EUR" / "cpra_panel.json"
    document = json.loads(path.read_text())
    (block,) = document["cpra_panel"]["blocks"].values()
    block["quantisation"] = quantisation
    path.write_text(json.dumps(document))
    with ByteGenome.open(built["genome"]) as genome:
        with pytest.raises(CpraPanelError, match="quantisation"):
            open_cpra_panel(root, "EUR", genome)
