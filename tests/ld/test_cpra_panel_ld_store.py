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
import os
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
from test_cpra_panel import (
    BLOCK,
    _block_files,
    _dosage_r,
    block_rows,
    hand_mac,
    kept_columns,
    store,
)

from opengwasdb.completion.ld_panel import (
    PanelIdentity,
    PanelSource,
    list_all_blocks,
    open_cpra_panel,
    panel_digest,
)
from opengwasdb.ld.build.cpra_panel import (
    BlockLd,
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
#: `test_cpra_panel`'s Genotype Store of the Test Panel on its own genome, registered by import.
GENOTYPE_STORE_FIXTURES = (store,)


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


def _block(root: Path) -> tuple[list[dict[str, str]], Any, Any]:
    table, arrays = _block_files(root)
    return table, arrays["values"], arrays["vectors"]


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
    r = _dosage_r(gt_table)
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
    stored = np.linalg.eigvalsh(np.rint(_dosage_r(table) * SCALE) / SCALE)
    assert stored.min() > -1e-12 and block["rank"] == 13
    assert block["quantisation"] == {
        "scale": SCALE, "unstored_far_pairs": 0, "unmeasured_beyond_far_bp": 0,
        "negative_eigenvalues": 0, "negative_mass": 0.0, "negative_mass_share": 0.0,
    }
    assert record["rules"]["ld"] == {"ld_store": fmt.LD_FROM_STORED_R}
    # The method says what the block's r is (spec §13.3): both fills, the near refusal, the
    # clipping, each as done, never "every pair in the Near Band and none missing".
    method = record["rules"]["ld"]["ld_store"]
    for done in ("a pair within near_bp with no stored r is refused",
                 "a pair between near_bp and far_bp the store holds no r for enters as 0",
                 "|r| < 0.0315", "a pair past far_bp, never measured, enters as 0",
                 "no measured bound", "set to 0 and recorded per block"):
        assert done in method, done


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
        "scale": SCALE, "unstored_far_pairs": 0, "unmeasured_beyond_far_bp": 0,
        "negative_eigenvalues": len(negative),
        "negative_mass": pytest.approx(float(-negative.sum()), abs=1e-12),
        "negative_mass_share": pytest.approx(float(-negative.sum()) / 12, abs=1e-12),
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
    [(_one_pair_unstored, "holds no r for .* within near_bp 3,000,000"),
     (_not_a_correlation, "no rounding of a correlation")],
)
def test_an_ld_store_block_without_a_whole_correlation_is_refused(
    ld_reader: Any, built: dict[str, Path], tmp_path: Path, edit: Any, named: str
) -> None:
    """A pair within near_bp the store holds no r for (`region_r`'s NaN) is refused, never set
    to 0, naming both rows; so is an r no samples could give."""
    source = LdStoreSource(_Reader(ld_reader, edit), built["ld_store"])
    with pytest.raises(InputError, match=named) as refused:
        generate_panel(source, [BlockSpan(*BLOCK)], tmp_path / "panel", ancestry="EUR")
    assert "22/20000000-20061000" in str(refused.value)
    assert not (tmp_path / "panel" / "EUR").exists()


def _first_chr22() -> int:
    v = testdata.variants()
    return int(v.pos[v.chrom == "22"].min())


@pytest.mark.parametrize("past_far_bp", [False, True])
def test_an_unstored_pair_past_the_near_band_enters_as_0_and_is_counted(
    built: dict[str, Path], tmp_path: Path, past_far_bp: bool
) -> None:
    """A block whose rows lie more than near_bp apart (owner rulings, 2 Dec 2026): a pair past
    near_bp is held only where its code reaches far_code_floor, so each the store does not hold
    enters as 0 and is counted in the block's quantisation; a pair past far_bp, which the store
    never measured, enters as 0 too, counted apart. Worked from the hard calls: r rounded to
    1/2047, a pair past near_bp whose code is below the floor set to 0, every pair past far_bp
    set to 0, and the block's eigenvalues those of that matrix, its negative ones clipped and
    recorded: their count, their mass and its share of the trace (owner ruling, 3 Dec 2026)."""
    attributes = _attributes(built["ld_store"], "ld_store")
    near, far, floor = attributes["near_bp"], attributes["far_bp"], attributes["far_code_floor"]
    width = far + 500_000 if past_far_bp else 3_500_000
    span = BlockSpan("22", _first_chr22(), _first_chr22() + width)
    with LdStoreSource.open(built["ld_store"]) as source:
        made = generate_panel(source, [span], tmp_path / "panel", ancestry="EUR",
                              stored_variance=1.0)
    stem = tmp_path / "panel" / "EUR" / "22" / f"{span.start}-{span.end}"
    table = [line.split("\t") for line in stem.with_suffix(".tsv").read_text().splitlines()[1:]]
    keys, position = [row[0] for row in table], np.array([int(row[1]) for row in table])
    every = fx.cpras(np.arange(len(testdata.variants().pos)))
    by_cpra = {key: row for row, key in enumerate(every)}
    rows = np.array([by_cpra[key] for key in keys])
    assert (hand_mac(rows) >= 50).all()
    code = np.rint(np.corrcoef(fx.hard_calls()[rows][:, kept_columns()].astype(float)) * SCALE)
    distance = np.abs(position[:, None] - position[None, :])
    past = distance > near
    unmeasured = distance > far
    unstored = past & ~unmeasured & (np.abs(code) < floor)
    assert int(past.sum()) > 0 and position.max() - position.min() > near  # the fixture shows
    assert unmeasured.any() == past_far_bp
    assert (code[unmeasured] != 0).any() == past_far_bp  # an unmeasured pair the fill moves
    expected = np.where(unstored | unmeasured, 0.0, code / SCALE)
    (block,) = made.provenance["blocks"].values()
    quantisation = block["quantisation"]
    assert quantisation["unstored_far_pairs"] == int(unstored.sum()) // 2 > 0
    assert quantisation["unmeasured_beyond_far_bp"] == int(unmeasured.sum()) // 2
    with np.load(stem.with_suffix(".ldeig.npz")) as saved:
        values = saved["values"]
    filled = np.linalg.eigvalsh(expected)[::-1]
    negative = filled[filled < -1e-10]
    assert bool(len(negative)) == past_far_bp  # filled past far_bp, r̂ is indefinite
    np.testing.assert_allclose(values, np.clip(filled, 0, None), atol=1e-10)
    assert quantisation["negative_eigenvalues"] == len(negative)
    mass = float(-negative.sum())
    assert quantisation["negative_mass"] == pytest.approx(mass, rel=1e-9)
    share = quantisation["negative_mass_share"]
    assert share == pytest.approx(mass / np.trace(expected), rel=1e-9)
    assert (share > 0) == past_far_bp


class _Provenance:
    """An LD Store's reader, its provenance's `edits` applied (each a dotted path and value),
    and each named row's ALT frequency replaced (`frequency`)."""

    def __init__(
        self, reader: Any, edits: dict[str, Any], frequency: dict[int, float] | None = None
    ) -> None:
        import copy

        self._reader, self._frequency = reader, frequency or {}
        self.provenance = copy.deepcopy(reader.provenance)
        for path, value in edits.items():
            *parents, leaf = path.split(".")
            node = self.provenance
            for key in parents:
                node = node[key]
            node[leaf] = value

    def __getattr__(self, name: str) -> Any:
        return getattr(self._reader, name)

    def variants(self, rows: npt.NDArray[np.int64]) -> Any:
        from dataclasses import replace

        found = self._reader.variants(rows)
        frequency = np.asarray(found.alt_frequency, dtype=np.float64).copy()
        for at, row in enumerate(np.asarray(rows).tolist()):
            frequency[at] = self._frequency.get(row, frequency[at])
        return replace(found, alt_frequency=frequency)


#: The X LD Store's first two rows in the block: 40 and 50 heterozygous females, everyone else
#: REF. A male's X is one copy (ADR 0109 D1), so their frequencies are over 2·females + males,
#: and their MACs 40 and 50; over 2n they would be 53.4 and 66.7, both over the floor.
X_HETEROZYGOUS = (40, 50)


@pytest.fixture(scope="module")
def x_ld_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An LD Store of chr22's records relabelled non-PAR X, every male hemizygous
    (`test_build_ploidy`), built from genotypes, so it records its sex split."""
    import opengwasdb.ld

    root = tmp_path_factory.mktemp("x-ld-store")
    calls = ploidy.hemizygous(fx.hard_calls()[ploidy.chr22()], ploidy.MALES)
    at = int(np.searchsorted(ploidy.chr22(), block_rows()[0]))
    females = np.flatnonzero(~ploidy.MALES)
    for offset, carriers in enumerate(X_HETEROZYGOUS):
        calls[at + offset] = 0
        calls[at + offset, females[:carriers]] = 1
    pgen = ploidy.write(root / "x", "X", calls)
    opengwasdb.ld.build(fx.inputs(pgen, 0, r_scale=SCALE), root / "store")
    return root / "store"


X_SPAN = BlockSpan("X", BLOCK[1], BLOCK[2])


def test_x_mac_counts_a_male_s_one_copy_by_the_store_s_sex_split(
    x_ld_store: Path, tmp_path: Path
) -> None:
    """The reviewer's case at the Test Panel's scale: 40 heterozygous females, true MAC 40, are
    dropped at the floor of 50; 50 are kept. The store records the split it counted by."""
    ploidy_record = _attributes(x_ld_store, "ld_store")["variant_filters"]["ploidy"]
    assert (ploidy_record["males"], ploidy_record["females"]) == (386, 385)
    with LdStoreSource.open(x_ld_store) as source:
        found = source.block_rows(X_SPAN, Zone.X_HEMIZYGOUS)
        generate_panel(source, [X_SPAN], tmp_path / "panel", ancestry="EUR")
    assert found.mac[:2].tolist() == [40.0, 50.0]
    table = (tmp_path / "panel" / "EUR" / "X" / f"{BLOCK[1]}-{BLOCK[2]}.tsv").read_text()
    assert f"{found.cpra[0]}\t" not in table and f"{found.cpra[1]}\t" in table


def test_x_mac_of_50_males_and_50_females_with_40_heterozygous_is_40(x_ld_store: Path) -> None:
    """The reviewer's numbers: a store of 50 males and 50 females recording an ALT frequency of
    40 copies, as float32 holds it, over 2·50 + 50: its MAC is 40, below the floor, never the
    53.3 that frequency x 2n gives."""
    from ogquery.ld.store.reader import StoreReader

    reader = StoreReader.open(x_ld_store)
    try:
        first = int(reader.rows_in("X", BLOCK[1], BLOCK[2])[0])
        edits = {"panel.n": 100, "variant_filters.ploidy.males": 50,
                 "variant_filters.ploidy.females": 50}
        frequency = {first: float(np.float32(40 / 150))}
        source = LdStoreSource(_Provenance(reader, edits, frequency), x_ld_store)
        found = source.block_rows(X_SPAN, Zone.X_HEMIZYGOUS)
    finally:
        reader.close()
    assert found.mac[0] == 40.0


#: Pan-UKB's frequency basis, as #532 records it in every converted Store's
#: `source.description` (owner ruling, 2 Dec 2026): mean dosage / 2 over its n samples, a male's
#: non-PAR X coded 0/2.
PAN_UKB_FREQUENCY = {
    "basis": "dosage_mean_over_2n",
    "url": "https://github.com/atgu/ukbb_pan_ancestry/blob/"
    "2dea609c1daf3db374f0fd95c7c99f0647a3df36/compute_ld_matrix.py#L217-L227",
    "commit": "2dea609c1daf3db374f0fd95c7c99f0647a3df36",
}


def _pan_ukb(frequency: dict[str, Any] | None) -> dict[str, Any]:
    """Provenance edits that make the X store read as Pan-UKB's conversion: an ld_matrix with
    no sex split, its `source.description` recording `frequency` (none where None)."""
    description: dict[str, Any] = {"panel": "Pan-UKB EUR"}
    if frequency is not None:
        description["frequency"] = frequency
    return {"source.kind": "ld_matrix", "variant_filters.ploidy.males": None,
            "variant_filters.ploidy.females": None,
            "source.description": json.dumps(description, sort_keys=True)}


def test_x_mac_on_pan_ukb_s_frequency_basis_is_its_lower_bound(
    x_ld_store: Path, tmp_path: Path
) -> None:
    """Pan-UKB's frequency is mean dosage / 2 over its n samples, a male's X coded 0/2: a count
    over 2n, D, counts each male's copy twice, so the true minor allele count lies between D/2
    (every minor copy a male's) and D (every one a female's), and with no sex split recorded no
    closer. The row's MAC is D/2, the lower bound, so a row kept reaches the floor whoever
    carries it: 100 copies over 2n is 50, kept; 99 is 49.5, dropped."""
    from ogquery.ld.store.reader import StoreReader

    n = _attributes(x_ld_store, "ld_store")["panel"]["n"]
    reader = StoreReader.open(x_ld_store)
    try:
        first = int(reader.rows_in("X", BLOCK[1], BLOCK[2])[0])
        frequency = {first + at: float(np.float32(count / (2 * n)))
                     for at, count in enumerate((100, 99))}
        edits = _pan_ukb({**PAN_UKB_FREQUENCY, "n": n})
        source = LdStoreSource(_Provenance(reader, edits, frequency), x_ld_store)
        found = source.block_rows(X_SPAN, Zone.X_HEMIZYGOUS)
        generate_panel(source, [X_SPAN], tmp_path / "panel", ancestry="EUR")
    finally:
        reader.close()
    assert found.mac[:2].tolist() == [50.0, 49.5]
    table = (tmp_path / "panel" / "EUR" / "X" / f"{BLOCK[1]}-{BLOCK[2]}.tsv").read_text()
    assert f"{found.cpra[0]}\t" in table and f"{found.cpra[1]}\t" not in table


def test_x_mac_is_read_from_the_basis_a_conversion_by_532_writes(tmp_path: Path) -> None:
    """The frequency basis's name and place are #532's writer's, not a hand-edited fixture's:
    `test_import_convert`'s source and legacy donor, on X, converted by `convert_panukb`. Its
    two non-PAR X rows (3,000,010 and 8,000,010; PAR1 ends at 2,781,479) are counted over the
    basis it records, min(f, 1 - f) x n, and the store records no sex split to count them by."""
    import test_import_convert as convert

    from opengwasdb.ld.build.importing.converting import convert_panukb

    source = convert.write_source(tmp_path / "source", chromosomes=("X",))
    convert.write_donor(source, tmp_path / "donor.store", tmp_path / "bindings")
    inputs = convert.convert_inputs({"root": tmp_path, "source": source}, tmp_path / "work")
    convert_panukb(inputs, tmp_path / "converted.store")
    with LdStoreSource.open(tmp_path / "converted.store") as store:
        ploidy = store._provenance["variant_filters"]["ploidy"]
        assert ploidy["males"] is None and ploidy["females"] is None, "no split to count by"
        found = store.block_rows(BlockSpan("X", 2_781_480, 8_000_013), Zone.X_HEMIZYGOUS)
        # Its non-PAR X EAF is Pan-UKB's dosage mean, written as stored (owner ruling, 3 Dec
        # 2026): the panel's record of the source says so (ADR 0115).
        assert store.record.get("non_par_x_eaf_basis") == "dosage_mean_over_2n"
    assert found.position.tolist() == [3_000_010, 8_000_010]
    n = convert.run.PANUKB_N
    minor = np.minimum(found.alt_frequency, 1 - found.alt_frequency)
    assert found.n == n and found.mac.tolist() == (minor * n).tolist()


@pytest.mark.parametrize(
    ("edits", "named"),
    [({"source.kind": "ld_matrix", "variant_filters.ploidy.males": None,
       "variant_filters.ploidy.females": None}, "records no copy count for non-PAR X"),
     ({"variant_filters.ploidy.males": None}, "records no copy count for non-PAR X"),
     ({"variant_filters.ploidy.males": 385}, "385 males and 385 females of n 771"),
     (_pan_ukb(None), "records no copy count for non-PAR X"),
     (_pan_ukb({**PAN_UKB_FREQUENCY, "n": 770}), "frequency basis over n 770, not its n 771"),
     (_pan_ukb({**PAN_UKB_FREQUENCY, "n": 771, "basis": "alt_count_over_2n"}),
      "'alt_count_over_2n'")],
)
def test_x_is_refused_from_a_store_that_records_no_sex_split(
    x_ld_store: Path, edits: dict[str, Any], named: str
) -> None:
    """A store that records neither a sex split nor a frequency basis (an ld_matrix import before
    #532 recorded Pan-UKB's): its frequencies' copies on non-PAR X are unknown, so its X is
    refused, never counted over 2n; so is a split or a basis that is not over the store's n,
    and a basis this package does not know."""
    from ogquery.ld.store.reader import StoreReader

    reader = StoreReader.open(x_ld_store)
    try:
        source = LdStoreSource(_Provenance(reader, edits), x_ld_store)
        with pytest.raises(InputError, match=named):
            source.block_rows(X_SPAN, Zone.X_HEMIZYGOUS)
    finally:
        reader.close()


def test_a_float32_frequency_of_an_exact_mac_of_50_keeps_its_floor(
    ld_reader: Any, built: dict[str, Path], tmp_path: Path
) -> None:
    """n = 665: an exact MAC of 50 is a frequency of 50/1330, which float32 stores as a value
    whose product with 1330 is 49.9999975. Rounded to the stored frequency's precision it is 50,
    and the row is kept."""
    span = BlockSpan(*BLOCK)
    first = int(ld_reader.rows_in(*BLOCK)[0])
    frequency = float(np.float32(50 / 1330))
    assert frequency * 1330 < 50
    source = LdStoreSource(_Provenance(ld_reader, {"panel.n": 665}, {first: frequency}),
                           built["ld_store"])
    found = source.block_rows(span, Zone.DIPLOID)
    made = generate_panel(source, [span], tmp_path / "panel", ancestry="EUR")
    assert found.mac[0] == 50.0
    (block,) = made.provenance["blocks"].values()
    assert block["n"] == 665
    table = (tmp_path / "panel" / "EUR" / "22" / f"{BLOCK[1]}-{BLOCK[2]}.tsv").read_text()
    assert f"{found.cpra[0]}\t" in table


#: The copies a Pan-UKB EUR frequency is over: 2n, n = 420,542.
_PAN_UKB_COPIES = 2 * 420_542


@pytest.mark.parametrize(
    ("frequency", "expected"),
    [
        # rs61746802 at 1:1327599, as Pan-UKB EUR stores it: 49.90235 copies, which one float32
        # step of its frequency (3.1e-6 copies) cannot reach 50 from.
        (np.float32(5.9331e-05), None),
        # X:3784297:C:G (Pan-UKB AF 1.1888e-04, GRCh37 X:3702338): 99.988 copies over 2n, D/2
        # 49.994 on non-PAR X, below the floor.
        (np.float32(1.1888e-04), None),
        # Exactly 50 copies, which float32 moves to 50.0000003: 50.
        (np.float32(50 / _PAN_UKB_COPIES), 50.0),
        # 50 minor copies, ALT the major allele: one float32 step near 1 is 0.05 copies, and the
        # stored frequency gives 49.982: 50.
        (np.float32(1 - 50 / _PAN_UKB_COPIES), 50.0),
    ],
    ids=["rs61746802", "X:3784297:C:G", "50 moved up", "50 as 1 - f"],
)
def test_a_count_is_rounded_to_a_whole_one_only_within_its_frequency_s_float32_step(
    frequency: np.float32, expected: float | None
) -> None:
    """A stored float32 frequency is within half a float32 step of the value it was cast
    from, so a count is that far from its own: a count within one step of the stored
    frequency, in copies, of a whole number is that number, and no other is moved."""
    from opengwasdb.ld.build.ld_store_source import minor_allele_counts

    stored = float(frequency)
    count = min(stored, 1 - stored) * _PAN_UKB_COPIES
    (found,) = minor_allele_counts(np.array([stored]), _PAN_UKB_COPIES)
    if expected is None:
        assert abs(count - round(count)) > 0.01  # the fixture's count is not whole
        assert found == count
    else:
        assert count != expected  # float32 moved the whole count
        assert found == expected


def test_a_chromosome_the_store_does_not_hold_is_refused(
    built: dict[str, Path], tmp_path: Path
) -> None:
    """The store holds chromosomes 21 and 22: a block on 1 is refused, naming it, never
    generated as a block with no rows (`empty_blocks`)."""
    span = BlockSpan("1", 1_000_000, 2_000_000)
    with LdStoreSource.open(built["ld_store"]) as source, \
            pytest.raises(InputError, match="1/1000000-2000000"):
        generate_panel(source, [span], tmp_path / "panel", ancestry="EUR")
    assert not (tmp_path / "panel" / "EUR").exists()


@pytest.mark.parametrize("kind", ["ld_store", "genotypes"])
def test_a_source_of_another_ancestry_is_refused(
    built: dict[str, Path], tmp_path: Path, kind: str
) -> None:
    """The Test Panel's stores record EUR: a panel for AFR from either is refused, naming it."""
    opener = LdStoreSource if kind == "ld_store" else GenotypeStoreSource
    with opener.open(built[kind]) as source, pytest.raises(InputError, match="'EUR'") as refused:
        generate_panel(source, [BlockSpan(*BLOCK)], tmp_path / "panel", ancestry="AFR")
    assert str(built[kind]) in str(refused.value) and "'AFR'" in str(refused.value)
    assert not (tmp_path / "panel").exists()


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
    ancestry = "EUR"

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


@pytest.mark.timeout(60)  # --jobs 2 spawns two worker processes, each importing the package
def test_the_cli_generates_the_composite_and_records_its_regions_files(
    built: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In two worker processes; the regions file is read once, and the blocks and the SHA-256
    the panel records are both of that one read."""
    import builtins
    import hashlib

    from opengwasdb.ld.cli import main

    regions = tmp_path / "regions.tsv"
    regions.write_text(
        "chr\tstart\tend\n"
        f"{BLOCK[0]}\t{BLOCK[1]}\t{BLOCK[2]}\n{PAR_SPAN.chrom}\t{PAR_SPAN.start}\t{PAR_SPAN.end}\n"
    )
    reads: list[str] = []
    real_bytes, real_text, real_open = Path.read_bytes, Path.read_text, builtins.open

    def counted(real: Any) -> Any:
        def read(path: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(path, str | os.PathLike) and Path(path) == regions:
                reads.append(real.__name__)
            return real(path, *args, **kwargs)
        return read

    monkeypatch.setattr(Path, "read_bytes", counted(real_bytes))
    monkeypatch.setattr(Path, "read_text", counted(real_text))
    monkeypatch.setattr(builtins, "open", counted(real_open))
    argv = ["panel", str(tmp_path / "panel"), "--ld-store", str(built["ld_store"]),
            "--genotypes", str(built["par_genotypes"]), "--blocks", str(regions),
            "--ancestry", "EUR", "--threads", "1", "--jobs", "2"]
    assert main(argv) == 0
    assert len(reads) == 1, reads
    printed = json.loads(capsys.readouterr().out)
    assert (printed["n_blocks"], printed["empty_blocks"]) == (2, [])
    assert [s["kind"] for s in printed["sources"]] == ["ld_store", "genotype_store"]
    record = json.loads((tmp_path / "panel" / "EUR" / "cpra_panel.json").read_text())
    assert record["cpra_panel"]["rules"]["regions"] == [
        {"path": str(regions), "sha256": hashlib.sha256(regions.read_bytes()).hexdigest()}
    ]
    with ByteGenome.open(built["genome"]) as genome:
        assert printed["panel_digest"] == panel_digest(tmp_path / "panel", "EUR", genome)


_VALID = {"scale": SCALE, "unstored_far_pairs": 0, "unmeasured_beyond_far_bp": 0,
          "negative_eigenvalues": 0, "negative_mass": 0.0,
          "negative_mass_share": 0.0}


def _gated(built: dict[str, Path], root: Path, edit: Any) -> None:
    """The panel at `root` with `edit` applied to its manifest's blocks, opened at the gate."""
    path = root / "EUR" / "cpra_panel.json"
    document = json.loads(path.read_text())
    edit(document["cpra_panel"]["blocks"])
    path.write_text(json.dumps(document))
    with ByteGenome.open(built["genome"]) as genome:
        open_cpra_panel(root, "EUR", genome)


@pytest.mark.parametrize(
    "quantisation",
    [{**_VALID, "scale": 0}, {**_VALID, "negative_mass": -1.0},
     {**_VALID, "negative_mass": float("inf")}, {**_VALID, "negative_mass": float("nan")},
     {**_VALID, "unstored_far_pairs": 1.5}, {**_VALID, "negative_eigenvalues": True},
     {**_VALID, "unmeasured_beyond_far_bp": -1},
     {key: value for key, value in _VALID.items() if key != "unstored_far_pairs"},
     {key: value for key, value in _VALID.items() if key != "unmeasured_beyond_far_bp"},
     {key: value for key, value in _VALID.items() if key != "negative_mass"},
     {key: value for key, value in _VALID.items() if key != "negative_mass_share"},
     {**_VALID, "negative_mass_share": -0.01}, {**_VALID, "negative_mass_share": float("nan")},
     {**_VALID, "negative_mass_share": "0"},
     None],
)
def test_an_ld_store_block_s_quantisation_is_required_and_whole_at_the_gate(
    built: dict[str, Path], both: dict[str, Path], tmp_path: Path,
    quantisation: dict[str, Any] | None,
) -> None:
    """An LD Store block's quantisation is required (None: removed), each count a whole number
    and its mass and the mass's share of the trace finite and non-negative; anything else is
    refused at the one gate."""
    import shutil

    root = tmp_path / "panel"
    shutil.copytree(both["ld"], root)

    def edit(blocks: dict[str, Any]) -> None:
        (block,) = blocks.values()
        assert block["quantisation"] == {**_VALID, "negative_mass": 0.0}  # the fixture's own
        if quantisation is None:
            del block["quantisation"]
        else:
            block["quantisation"] = quantisation

    with pytest.raises(CpraPanelError, match="quantisation"):
        _gated(built, root, edit)


def test_a_genotype_block_with_a_quantisation_is_refused_at_the_gate(
    built: dict[str, Path], composite: tuple[Path, GeneratedPanel, list[Part]], tmp_path: Path
) -> None:
    """A block from a Genotype Store holds its dosages' r, never a quantised one: a manifest
    that records a quantisation for it is refused, naming its source's kind."""
    import shutil

    root = tmp_path / "panel"
    shutil.copytree(composite[0], root)
    with pytest.raises(CpraPanelError, match="quantisation, though its source is a genotype"):
        _gated(built, root, lambda blocks: blocks[PAR_SPAN.name].update(quantisation=_VALID))


def test_a_panel_of_one_source_keeps_overlapping_blocks(
    built: dict[str, Path], tmp_path: Path
) -> None:
    """#535's behaviour: the overlap refusal is the composite's. One source's blocks, two of
    them overlapping, are generated as its regions file gives them."""
    spans = [BlockSpan("22", BLOCK[1], 20_040_000), BlockSpan("22", 20_030_000, BLOCK[2])]
    with GenotypeStoreSource.open(built["genotypes"]) as source:
        made = generate_panel(source, spans, tmp_path / "panel", ancestry="EUR")
    assert sorted(made.provenance["blocks"]) == sorted(span.name for span in spans)


@pytest.mark.timeout(60)  # it spawns two worker processes, each importing the package
def test_blocks_generated_in_worker_processes_make_the_same_panel(
    built: dict[str, Path], tmp_path: Path
) -> None:
    """The composite generated by two worker processes, each opening both stores again and
    using one BLAS thread: the same manifest, files and digest as generated here on one thread,
    block by block in order. (A decomposition's last bits follow its BLAS threads, so a panel
    is reproduced at the threads it was made with.)"""
    from threadpoolctl import threadpool_limits

    from opengwasdb.ld.build.cpra_panel import Jobs

    made = {}
    for name, jobs in (("here", None), ("workers", Jobs(2, threads=1))):
        with LdStoreSource.open(built["ld_store"]) as ld, \
                GenotypeStoreSource.open(built["par_genotypes"]) as genotypes, \
                threadpool_limits(limits=1):
            parts = composite_parts([BlockSpan(*BLOCK), PAR_SPAN], ld_store=ld,
                                    genotypes=genotypes)
            made[name] = generate_composite(parts, tmp_path / name, ancestry="EUR", jobs=jobs)
    here, workers = made["here"], made["workers"]
    assert len(here.provenance["blocks"]) == 2
    assert workers.provenance == here.provenance and workers.digest == here.digest
    for name in here.provenance["blocks"]:
        for suffix in fmt.BLOCK_FILES:
            path = Path("EUR") / f"{name}{suffix}"
            workers_bytes = (tmp_path / "workers" / path).read_bytes()
            assert workers_bytes == (tmp_path / "here" / path).read_bytes()


def test_a_source_made_from_a_reader_of_the_caller_s_own_is_not_reopened(
    ld_reader: Any, built: dict[str, Path], tmp_path: Path
) -> None:
    """A worker process would open the store again, without the caller's reader: refused."""
    from opengwasdb.ld.build.cpra_panel import Jobs

    source = LdStoreSource(_Reader(ld_reader, lambda r: r), built["ld_store"])
    with pytest.raises(InputError, match="reader of the caller's own"):
        generate_panel(source, [BlockSpan(*BLOCK)], tmp_path / "panel", ancestry="EUR",
                       jobs=Jobs(2))


def test_a_block_past_lapack_s_32_bit_indices_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LAPACK built with 32-bit integers addresses at most 2^31 - 1 elements: a block whose r
    has more is refused, never decomposed. Shown at a limit of 3 rows."""
    from opengwasdb.ld.build import ld_store_source

    assert ld_store_source.LAPACK_ROWS**2 <= 2**31 - 1 < (ld_store_source.LAPACK_ROWS + 1) ** 2
    monkeypatch.setattr(ld_store_source, "LAPACK_ROWS", 3)
    with pytest.raises(InputError, match="4 rows, past the 3"):
        ld_store_source.correlation_eigensystem(np.eye(4), SCALE, BlockSpan(*BLOCK))


class _SummedTwice(GenotypeStoreSource):
    """The Genotype Store's 16 rows in the block, with 13 eigenvalues and 3 zeros past them,
    whose float64 sum (numpy's pairwise sum) is larger over the 13 alone than over all 16."""

    VALUES = np.sort(np.random.default_rng(6).random(13) * 3)[::-1]

    def eigensystem(self, span: BlockSpan, rows: npt.NDArray[np.int64]) -> BlockLd:
        values = np.concatenate([self.VALUES, np.zeros(len(rows) - 13)])
        vectors = np.linalg.qr(np.random.default_rng(6).normal(size=(len(rows), 13)))[0]
        return BlockLd(values, vectors, 13)


def test_a_block_storing_every_component_records_a_share_of_exactly_1(
    built: dict[str, Path], tmp_path: Path
) -> None:
    """A block that stores every nonzero eigenvalue stores all of its mass: its variance is 1,
    never 1 + 2^-52 from summing the zeros past its rank in another order, which the gate
    refuses as past (0, 1] (the far_bp case met it at some BLAS thread counts)."""
    padded = np.concatenate([_SummedTwice.VALUES, np.zeros(3)])
    assert _SummedTwice.VALUES.sum() / padded.sum() > 1  # the fixture's rounding shows
    with _SummedTwice.open(built["genotypes"]) as source:
        made = generate_panel(source, [BlockSpan(*BLOCK)], tmp_path / "panel", ancestry="EUR",
                              stored_variance=1.0)
    (block,) = made.provenance["blocks"].values()
    assert (block["n_variants"], block["components"], block["variance"]) == (16, 13, 1.0)


def _never_read(r: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    raise AssertionError("a block's r was read before every block was checked")


def test_every_refused_block_is_named_at_once_before_any_is_decomposed(
    ld_reader: Any, built: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pre-pass (owner ruling, 2 Dec 2026): every block's span, source and row count are
    checked before any r is read, and every block refused is named in the one error, not the
    first alone when its turn comes. Shown at a LAPACK limit of 10 rows: the chr22 block holds
    16 at its floor; the store holds no chr1; one X block crosses PAR1's end. A block that
    passes is checked and named nowhere."""
    from opengwasdb.ld.build import ld_store_source

    monkeypatch.setattr(ld_store_source, "LAPACK_ROWS", 10)
    source = LdStoreSource(_Reader(ld_reader, _never_read), built["ld_store"])
    passing = BlockSpan("22", BLOCK[1], 20_010_000)
    assert 0 < len(source.block_rows(passing, Zone.DIPLOID).rows) <= 10
    refused_spans = [BlockSpan(*BLOCK), BlockSpan("1", 1_000_000, 2_000_000),
                     BlockSpan("X", 2_700_000, 2_800_000)]
    with pytest.raises(InputError) as refused:
        generate_panel(source, [passing, *refused_spans], tmp_path / "panel", ancestry="EUR")
    message = str(refused.value)
    assert "3 of 4 blocks refused" in message
    assert "16 rows at its MAC floor, past the 10" in message
    assert "no chromosome 1 in" in message and "pseudoautosomal" in message
    assert all(span.name in message for span in refused_spans) and passing.name not in message
    assert not (tmp_path / "panel" / "EUR").exists()


def test_the_composite_s_pre_pass_names_a_par_crossing_with_every_other_refusal(
    ld_reader: Any, built: dict[str, Path], tmp_path: Path
) -> None:
    """Routed by `composite_parts` to both sources, as `ld panel --ld-store --genotypes` routes
    a regions file: a block across PAR1's end (ADR 0109 D4) and one on a chromosome the LD
    Store does not hold are named in the one pre-pass error, before any r is read; the block
    that passes is named nowhere."""
    crossing = BlockSpan("X", 2_700_000, 2_800_000)
    absent = BlockSpan("1", 1_000_000, 2_000_000)
    ld = LdStoreSource(_Reader(ld_reader, _never_read), built["ld_store"])
    with GenotypeStoreSource.open(built["par_genotypes"]) as genotypes:
        parts = composite_parts([crossing, BlockSpan(*BLOCK), absent], ld_store=ld,
                                genotypes=genotypes)
        with pytest.raises(ValueError) as refused:
            generate_composite(parts, tmp_path / "panel", ancestry="EUR")
    message = str(refused.value)
    assert "2 of 3 blocks refused" in message
    assert f"block {crossing.name}: " in message and "pseudoautosomal" in message
    assert f"block {absent.name}: " in message and "no chromosome 1 in" in message
    assert f"{BLOCK[0]}/{BLOCK[1]}-{BLOCK[2]}" not in message
    assert not (tmp_path / "panel" / "EUR").exists()


def _legacy_panel(root: Path, blocks: dict[str, list[str]]) -> Path:
    """A legacy panel's directory: per chromosome, each named block's files, and a log."""
    for chrom, names in blocks.items():
        (root / chrom).mkdir(parents=True)
        for name in names:
            for suffix in (".tsv", ".ldeig.npz", ".ldeig.rds", ".afreq"):
                (root / chrom / f"{name}{suffix}").write_bytes(b"")
    (root / "full.log").write_text("not a block\n")
    return root


def test_the_regions_file_of_a_legacy_panel_is_its_blocks_by_name(tmp_path: Path) -> None:
    """The UKB EUR panel's blocks, as the composite takes them (owner ruling, 2 Dec 2026): every
    autosome in order, each block by start, the same bytes from the same directory."""
    from opengwasdb.ld.build.cpra_panel import read_blocks
    from opengwasdb.ld.build.panel_regions import AUTOSOMES, main

    blocks = {chrom: [f"{10 * i + 1}-{10 * i + 11}" for i in range(2)] for chrom in AUTOSOMES}
    blocks["2"] = ["100-200", "16103-1170341", "99-100"]  # by start, not by name
    root = _legacy_panel(tmp_path / "ukb", blocks)
    assert main([str(root), str(tmp_path / "regions.tsv")]) == 0
    lines = (tmp_path / "regions.tsv").read_text().splitlines()
    assert lines[:3] == ["chr\tstart\tend", "1\t1\t11", "1\t11\t21"]
    assert lines[3:6] == ["2\t99\t100", "2\t100\t200", "2\t16103\t1170341"]
    assert len(lines) == 1 + 2 * 22 + 1 and lines[-1] == "22\t11\t21"
    spans = read_blocks(tmp_path / "regions.tsv", "EUR")
    assert len(spans) == 45 and spans[2] == BlockSpan("2", 99, 100)
    with pytest.raises(InputError, match="written once"):
        main([str(root), str(tmp_path / "regions.tsv")])


@pytest.mark.parametrize(
    ("blocks", "named"),
    [({"1": ["1-2"]}, "lacks"),
     ({**{str(c): ["1-2"] for c in range(1, 23)}, "X": ["1-2"]}, "besides"),
     ({**{str(c): ["1-2"] for c in range(1, 22)}, "22": ["5-3"]}, "start at most end"),
     ({**{str(c): ["1-2"] for c in range(1, 22)}, "22": ["5-6x"]}, "<start>-<end>"),
     ({**{str(c): ["1-2"] for c in range(1, 22)}, "22": []}, "no block")],
)
def test_a_legacy_panel_s_directory_out_of_form_is_refused(
    tmp_path: Path, blocks: dict[str, list[str]], named: str
) -> None:
    from opengwasdb.ld.build.panel_regions import panel_regions

    with pytest.raises(InputError, match=named):
        panel_regions(_legacy_panel(tmp_path / "ukb", blocks))
