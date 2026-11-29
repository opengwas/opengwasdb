"""A panel row completing a 0.4.0 source is keyed by its CPRA and signed for ALT (#462).

Store-format §13, "Completing a 0.4.0 release" (ADR 0108 §7, §10): every panel row's key is
`to_cpra`'s against the Byte Genome, its `REF` column or the indel-reference table the declared
reference; its eigenvector row is negated and its frequency complemented where its `EA` is the
CPRA's REF; an SNV whose alleles do not include the genome's base names no CPRA and is counted
`allele_not_reference`. One indel the panel and a source spell two ways is one CPRA. The 0.3
series' ALID keys, read without a genome, are unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ogquery.genome import ByteGenome, write_byte_genome

from opengwasdb.completion.ld_panel import load_block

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


def test_an_snv_whose_ea_is_its_ref_is_flipped_and_one_off_the_genome_is_not_placed(
    tmp_path: Path,
) -> None:
    tsv, vectors = write_block(
        tmp_path,
        "900-3100",
        [
            ("1:1000:A:G", 1000, "A", None),  # genome G: REF G, ALT A = EA
            ("1:2000:C:T", 2000, "C", None),  # genome C: REF C = EA, flipped
            ("1:3000:A:C", 3000, "A", None),  # genome T: neither allele
        ],
    )
    block = load_block(tsv, genome=genome(tmp_path))
    assert block is not None
    assert block.alids == ["1:1000:G:A", "1:2000:C:T", None]
    assert block.flipped.tolist() == [False, True, False]
    assert block.unplaced_snvs["allele_not_reference"] == 1
    # The flipped row's eigenvector row is negated and its EAF complemented: both for ALT. A 0.3
    # completion keyed `1:2000:C:T` by A1 = C, its EA, and signed nothing.
    np.testing.assert_array_equal(block.oriented_eigenvectors(vectors)[1], -vectors[1])
    np.testing.assert_array_equal(block.oriented_eigenvectors(vectors)[0], vectors[0])
    assert block.eaf_for_a1().tolist() == [0.3, 0.7, 0.3]
    old = load_block(tsv)
    assert old is not None
    assert old.alids == ["1:1000:A:G", "1:2000:C:T", "1:3000:A:C"]
    assert old.flipped.tolist() == [False, False, False]


def test_a_panel_indel_spelt_otherwise_than_a_source_is_one_cpra(tmp_path: Path) -> None:
    # The panel writes the insertion of a T in the run `TT` at 2501; a source's VCF, normalised,
    # writes it at the G before the run, `1:2499:G:GT`. Keyed by CPRA the two are one variant,
    # so completion would never impute the panel's beside the source's observed one (ADR 0108
    # §10). Its EA is the short allele, the REF: flipped.
    tsv, _ = write_block(
        tmp_path,
        "2400-2600",
        [("1:2450:A:C", 2450, "A", "A"), ("1:2501:T:TT", 2501, "T", "T")],
    )
    block = load_block(tsv, genome=genome(tmp_path))
    assert block is not None
    assert block.alids == ["1:2450:A:C", "1:2499:G:GT"]
    assert block.flipped.tolist() == [True, True]
    assert block.n_indels == block.n_indels_placed == 1


def test_a_declared_ref_the_genome_does_not_carry_is_a_ref_mismatch(tmp_path: Path) -> None:
    tsv, _ = write_block(tmp_path, "900-1100", [("1:1000:A:G", 1000, "A", "A")])
    block = load_block(tsv, genome=genome(tmp_path))
    assert block is not None
    assert block.alids == [None]
    assert block.unplaced_snvs["ref_mismatch"] == 1


def test_a_declared_ref_that_is_neither_allele_is_counted_not_ignored(tmp_path: Path) -> None:
    # The block declares REF `T` for an A/G row: a bad declaration. It is dropped under its own
    # reason and counted, never read as no declaration and keyed from the genome's base (G at
    # 1000 would key it `1:1000:G:A`).
    tsv, _ = write_block(tmp_path, "900-1100", [("1:1000:A:G", 1000, "A", "T")])
    block = load_block(tsv, genome=genome(tmp_path))
    assert block is not None
    assert block.alids == [None]
    assert block.unplaced_snvs["reference_not_an_allele"] == 1
