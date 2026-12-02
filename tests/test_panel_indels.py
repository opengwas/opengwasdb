"""An LD panel places an indel only by a declared reference, and signs it for A1 (#381).

A panel's id sorts its alleles, and its eigenvectors and EAF are for its `EA`,
the sorted-first allele. An indel's ALID spells its reference first (ADR 0079),
so a panel deletion's A1 is not its `EA`: its eigenvector row and its frequency
must be re-signed before they meet a Store's statistics. The reference comes
from the block's own `REF` column (HGDP AMR), or from the indel-reference table
beside the panel's blocks (`scripts/build_panel_indel_reference.py`); without
either the panel places no indel. A table is read only beside its provenance,
whose checksum it must match. The script that builds the table settles each panel indel
by GRCh38 evidence -- the HGDP+1kGP pvars and FinnGen's declared `ref` -- and an evidence
file it cannot read to its end fails the build.

Completing a 0.4.0 source (#462; store-format §13, ADR 0108 §7, §10), a panel row is keyed
by its CPRA against the Byte Genome, its `REF` column or the indel-reference table the
declared reference.
"""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, get_ident

import numpy as np
import pysam
import pytest
from ld_blocks import compress_indel_reference
from ogquery.genome import ByteGenome, write_byte_genome
from script_modules import load_script

from opengwasdb.completion.block import run_block
from opengwasdb.completion.ld_panel import (
    INDEL_REFERENCE_PROVENANCE,
    IndelReferenceTableError,
    PanelPlacement,
    load_block,
)
from opengwasdb.model.ld_panel_files import bound_panel_inputs, scan_panel_inputs

#: One block: four SNPs observed, and at 1:2500 an indel whose `EA` is the short
#: allele `G`. Its LD is coded on that `EA`: r = +0.8 with the first SNP.
SNPS = [
    ("1:1000:A:G", 1000, 0.3),
    ("1:2000:C:T", 2000, 0.4),
    ("1:2500:G:GGGGCC", 2500, 0.9),
    ("1:3000:A:C", 3000, 0.35),
    ("1:4000:G:T", 4000, 0.25),
]
INDEL = 2
OBSERVED_Z = {"1:1000:A:G": 5.0, "1:2000:C:T": 1.0, "1:3000:A:C": 0.5, "1:4000:G:T": -1.0}
INSERTION = "1:2500:G:GGGGCC"
DELETION = "1:2500:GGGGCC:G"
#: An SNV in the indel's place, for a block whose `EA` there is its A2.
SNV = "1:2500:G:T"
#: `PanelPlacement.record`'s unplaced indels, and SNVs, when every row is placed.
NO_INDEL_UNPLACED = {
    "no_reference": 0, "no_effect_allele": 0, "effect_allele_not_an_allele": 0,
    "identity_invalid": 0,
}
NO_SNV_UNPLACED = {"no_effect_allele": 0, "effect_allele_not_an_allele": 0, "identity_invalid": 0}


def _ld() -> np.ndarray:
    ld = np.eye(len(SNPS))
    ld[0, INDEL] = ld[INDEL, 0] = 0.8
    ld[1, 3] = ld[3, 1] = 0.3
    return ld


def _write_block(
    root: Path,
    *,
    reference: str | None = None,
    with_ref_column: bool = False,
    effect: dict[str, str] | None = None,
    snps: list[tuple[str, int, float]] = SNPS,
    with_ea_column: bool = True,
) -> Path:
    """One flat-layout block, `REF`/`ALT` columns written when asked. Each
    row's `EA` is its sorted-first allele, as the panels write it, unless
    ``effect`` gives the row's `EA` cell; without ``with_ea_column`` the block
    records no `OA` or `EA` at all."""
    block_dir = root / "EUR" / "1"
    block_dir.mkdir(parents=True)
    alleles = "\tOA\tEA" if with_ea_column else ""
    header = f"CHR\tSNP{alleles}\tEAF\tBP" + ("\tREF\tALT" if with_ref_column else "")
    lines = [header]
    for snp, bp, eaf in snps:
        _chrom, _pos, a1, a2 = snp.split(":")
        ea = (effect or {}).get(snp, a1)
        oa = a1 if ea == a2 else a2
        cells = f"\t{oa}\t{ea}" if with_ea_column else ""
        row = f"1\t{snp}{cells}\t{eaf}\t{bp}"
        if with_ref_column:
            ref = reference if snp == INSERTION and reference else a1
            alt = a2 if ref == a1 else a1
            row += f"\t{ref}\t{alt}"
        lines.append(row)
    tsv = block_dir / "1-5000.tsv"
    tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    values, vectors = np.linalg.eigh(_ld())
    np.savez_compressed(block_dir / "1-5000.ldeig", values=values[::-1], vectors=vectors[:, ::-1])
    return tsv


def _write_table(root: Path, reference: str, outcome: str = "settled_agree") -> None:
    """The indel-reference table beside the blocks, as the builder writes it."""
    path = root / "EUR" / "indel_reference.tsv"
    path.write_text(
        "#chromosome\tposition\tallele1\tallele2\treference\toutcome\n"
        f"1\t2500\tG\tGGGGCC\t{reference}\t{outcome}\n",
        encoding="utf-8",
    )
    compress_indel_reference(path)


def _fills(tsv: Path) -> dict[str, float]:
    """Each filled ALID's z, completing one Analysis observed at the four SNPs."""

    def make_reader(block, alids):
        z = np.array([OBSERVED_Z.get(a, np.nan) if a else np.nan for a in alids])
        se = np.where(np.isfinite(z), 0.1, np.nan)
        return [0], lambda _analysis: (z, se)

    result = run_block(tsv, 0.99, 0.0, None, make_reader)
    assert result is not None
    return {result.alids[fill["local_index"]]: fill["z"] for fill in result.fills}


def _unplaced(block) -> tuple[dict[str, int], dict[str, int]]:
    """The block's unplaced indels and SNVs by reason, as a completion records them."""
    placement = PanelPlacement()
    placement.add(block)
    record = placement.record()
    indels = record["panel_indels"]
    assert sum(indels["unplaced"].values()) == indels["n_indels"] - indels["n_placed"]
    return indels["unplaced"], record["panel_snvs_unplaced"]


def test_a_block_with_no_ea_column_places_no_row(tmp_path: Path):
    """Nothing says which allele any row's LD and EAF are for: an SNV is not
    taken as coded on its A1, and an indel is not placed either."""
    tsv = _write_block(tmp_path, reference="GGGGCC", with_ref_column=True, with_ea_column=False)

    block = load_block(tsv)

    assert block is not None
    assert block.alids == [None] * len(SNPS)
    assert _unplaced(block) == (
        {**NO_INDEL_UNPLACED, "no_effect_allele": 1}, {**NO_SNV_UNPLACED, "no_effect_allele": 4},
    )
    assert _fills(tsv) == {}


def test_a_row_whose_id_no_alid_can_spell_is_counted(tmp_path: Path):
    """The indel's reference, `G`, is found, but its other allele is outside the
    ALID alphabet."""
    snps = [*SNPS[:INDEL], ("1:2500:G:GNNNCC", 2500, 0.9), *SNPS[INDEL + 1:]]
    tsv = _write_block(tmp_path, with_ref_column=True, snps=snps)

    block = load_block(tsv)

    assert block is not None and block.alids[INDEL] is None
    assert _unplaced(block) == ({**NO_INDEL_UNPLACED, "identity_invalid": 1}, NO_SNV_UNPLACED)


def test_a_row_whose_ea_is_not_one_of_its_alleles_is_not_placed(tmp_path: Path):
    """Nothing says which allele such a row's LD and EAF are for, so it names
    no ALID, and the completion record counts it."""
    row = "1:1000:A:G"
    tsv = _write_block(tmp_path, reference="GGGGCC", with_ref_column=True, effect={row: "T"})

    block = load_block(tsv)

    assert block is not None
    index = [snp for snp, _bp, _eaf in SNPS].index(row)
    assert block.alids[index] is None
    assert not block.flipped[index]
    assert _unplaced(block) == (
        NO_INDEL_UNPLACED, {**NO_SNV_UNPLACED, "effect_allele_not_an_allele": 1}
    )


def test_a_table_without_its_provenance_is_refused(tmp_path: Path):
    tsv = _write_block(tmp_path)
    _write_table(tmp_path, "GGGGCC")
    (tmp_path / "EUR" / INDEL_REFERENCE_PROVENANCE).unlink()

    with pytest.raises(IndelReferenceTableError, match=INDEL_REFERENCE_PROVENANCE):
        load_block(tsv)


def test_a_table_its_provenance_does_not_checksum_is_refused(tmp_path: Path):
    tsv = _write_block(tmp_path)
    _write_table(tmp_path, "GGGGCC")
    path = tmp_path / "EUR" / INDEL_REFERENCE_PROVENANCE
    provenance = json.loads(path.read_text(encoding="utf-8"))
    provenance["table_sha256"] = "0" * 64
    path.write_text(json.dumps(provenance), encoding="utf-8")

    with pytest.raises(IndelReferenceTableError, match="table_sha256"):
        load_block(tsv)


def test_a_provenance_that_records_no_key_completion_needs_is_refused(tmp_path: Path):
    tsv = _write_block(tmp_path)
    _write_table(tmp_path, "GGGGCC")
    path = tmp_path / "EUR" / INDEL_REFERENCE_PROVENANCE
    provenance = json.loads(path.read_text(encoding="utf-8"))
    del provenance["counts"]
    path.write_text(json.dumps(provenance), encoding="utf-8")

    with pytest.raises(IndelReferenceTableError, match="records no counts"):
        load_block(tsv)


def test_concurrent_legacy_loads_reuse_only_their_own_tabix_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opengwasdb.completion import ld_panel

    tsv = _write_block(tmp_path)
    _write_table(tmp_path, "GGGGCC")
    inputs = scan_panel_inputs(tmp_path, "EUR")
    warmed = Event()
    both_reading = Barrier(2, timeout=10)
    cursors: dict[int, list[pysam.TabixFile]] = {}
    references = ld_panel._table_references

    def record(tabix: pysam.TabixFile, *args):
        cursors.setdefault(get_ident(), []).append(tabix)
        return references(tabix, *args)

    def read_twice(first: bool) -> int:
        with bound_panel_inputs(inputs):
            if not first:
                assert warmed.wait(10)
            for _ in range(2):
                block = load_block(tsv)
                assert block is not None and block.alids[INDEL] == DELETION
                warmed.set()
                both_reading.wait()
            return get_ident()

    monkeypatch.setattr(ld_panel, "_table_references", record)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(read_twice, True)
        second = pool.submit(read_twice, False)
        cursor_a, reused_a = cursors[first.result()]
        cursor_b, reused_b = cursors[second.result()]
    assert cursor_a is reused_a and cursor_b is reused_b
    assert cursor_a is not cursor_b


# ── the indel-reference table's builder (`scripts/build_panel_indel_reference.py`) ──

builder = load_script("build_panel_indel_reference")

#: ``(panel id, how the evidence reads it)``: one panel indel per outcome, and
#: an SNP the table never names.
PANEL = [
    ("1:100:A:AT", "settled_pvar"),
    ("1:200:C:CA", "settled_finngen"),
    ("1:300:G:GT", "settled_agree"),
    ("1:400:T:TA", "both_ways"),
    ("1:500:A:AC", "disagree"),
    ("1:600:C:CT", "no_evidence"),
    ("1:700:A:G", None),
]
#: pvar records: 100 a deletion; 300 an insertion; 400 both readings; 500 an
#: insertion that FinnGen reads as a deletion; and an unrelated SNP.
PVAR = [
    ("chr1", 100, "AT", "A"),
    ("chr1", 300, "G", "GT"),
    ("chr1", 400, "T", "TA"),
    ("chr1", 400, "TA", "T"),
    ("chr1", 500, "A", "AC"),
    ("chr1", 700, "A", "G"),
]
FINNGEN = [
    ("1", 200, "CA", "C"),
    ("1", 300, "G", "GT"),
    ("1", 500, "AC", "A"),
]


def _panel(root: Path, *, ukb_ids: bool = False) -> Path:
    """One block of `PANEL`'s variants, named ``chr:pos:a1:a2``, or as UKB
    names them, ``chr:pos_a1_a2``."""
    block_dir = root / "EUR" / "1"
    block_dir.mkdir(parents=True)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    for snp, _outcome in PANEL:
        c, pos, a1, a2 = snp.split(":")
        snp_id = f"{c}:{pos}_{a1}_{a2}" if ukb_ids else snp
        lines.append(f"1\t{snp_id}\t{a2}\t{a1}\t0.3\t{pos}")
    (block_dir / "1-1000.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Loading a block needs its LD to exist; these tests never read it.
    (block_dir / "1-1000.unphased.vcor1.gz").touch()
    return root / "EUR"


def _evidence(root: Path) -> tuple[Path, Path]:
    pvar = root / "chr1.pvar"
    pvar.write_text(
        "##fileformat=PVARv1.0\n#CHROM\tPOS\tID\tREF\tALT\n"
        + "".join(f"{c}\t{p}\t.\t{r}\t{a}\n" for c, p, r, a in PVAR),
        encoding="utf-8",
    )
    finngen = root / "finngen.tsv"
    finngen.write_text(
        "#chrom\tpos\tref\talt\trsids\n"
        + "".join(f"{c}\t{p}\t{r}\t{a}\t\n" for c, p, r, a in FINNGEN),
        encoding="utf-8",
    )
    return pvar, finngen


def _zstd(path: Path) -> Path:
    subprocess.run(["zstd", "-q", "-f", str(path), "-o", f"{path}.zst"], check=True)
    return Path(f"{path}.zst")


def test_a_compressed_pvar_is_read_to_its_end(tmp_path: Path):
    panel = _panel(tmp_path / "panel")
    pvar, finngen = _evidence(tmp_path)

    provenance = builder.build(panel, [_zstd(pvar)], finngen)

    assert provenance["counts"] == {outcome: 1 for outcome in builder.OUTCOMES}


# ── a 0.4.0 completion keys a panel row by its CPRA ──

#: GRCh38's contig 1 as these tests hold it: A everywhere, but G at 1000, C at 2000, T at 3000,
#: and `GTTA` at 2499-2502, a run of two T's after a G.
BASES = {1000: "G", 2000: "C", 3000: "T", 2499: "G", 2500: "T", 2501: "T", 2502: "A"}


def genome(tmp_path: Path) -> ByteGenome:
    contig = bytearray(b"A" * 5000)
    for position, base in BASES.items():
        contig[position - 1] = ord(base)
    path = write_byte_genome(
        tmp_path / "g.bytes", [("1", [bytes(contig)])], assembly="GRCh38", provenance={}
    )
    return ByteGenome.open(path)


def write_block(
    root: Path, name: str, rows: list[tuple[str, int, str, str | None]]
) -> tuple[Path, np.ndarray]:
    """A block of `(id, BP, EA, REF)` rows, a `REF`/`ALT` pair written where every row gives
    one, and its eigendecomposition; returns its TSV and its eigenvectors."""
    block_dir = root / "EUR" / "1"
    block_dir.mkdir(parents=True, exist_ok=True)
    with_ref = all(ref is not None for *_, ref in rows)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP" + ("\tREF\tALT" if with_ref else "")]
    for snp, bp, ea, ref in rows:
        a, b = snp.split(":")[2:]
        oa = b if ea == a else a
        line = f"1\t{snp}\t{oa}\t{ea}\t0.3\t{bp}"
        if with_ref:
            line += f"\t{ref}\t{b if ref == a else a}"
        lines.append(line)
    tsv = block_dir / f"{name}.tsv"
    tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ld = np.eye(len(rows))
    ld[0, -1] = ld[-1, 0] = 0.5
    values, vectors = np.linalg.eigh(ld)
    np.savez_compressed(block_dir / f"{name}.ldeig", values=values[::-1], vectors=vectors[:, ::-1])
    return tsv, vectors[:, ::-1]


def test_a_declared_ref_that_is_neither_allele_is_counted_not_ignored(tmp_path: Path) -> None:
    # The block declares REF `T` for an A/G row: a bad declaration. It is dropped under its own
    # reason and counted, never read as no declaration and keyed from the genome's base (G at
    # 1000 would key it `1:1000:G:A`).
    tsv, _ = write_block(tmp_path, "900-1100", [("1:1000:A:G", 1000, "A", "T")])
    block = load_block(tsv, genome=genome(tmp_path))
    assert block is not None
    assert block.alids == [None]
    assert block.unplaced_snvs["reference_not_an_allele"] == 1
