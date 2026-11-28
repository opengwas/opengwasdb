"""#519 / ADR 0109: a completion panel block lies in one ploidy zone.

Completion's SE model scales by each variant's 2·EAF·(1 − EAF) and leans on that factor
cancelling inside a block; a block holding both PAR (diploid in everyone) and non-PAR X
(hemizygous in males) variants mixes two models, so it is refused when it is read, naming it.
Blocks on X inside one zone, on Y and on MT load as any block does. The boundaries are GRCh38's
(PAR1 X:10,001-2,781,479, PAR2 X:155,701,383-156,030,895), written as literals.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from ld_blocks import write_ld_block

from opengwasdb.completion.ld_panel import list_all_blocks, load_block
from opengwasdb.variants.ploidy import PloidyError


def block(tmp_path: Path, chrom: str, positions: list[int]) -> Path:
    snps = [(f"{chrom}:{p}:A:G", 0.3, p) for p in positions]
    name = f"{positions[0]}-{positions[-1]}"
    write_ld_block(tmp_path / "EUR" / chrom, name, snps, write_matrix=False, write_npz=True)
    return tmp_path / "EUR" / chrom / f"{name}.tsv"


@pytest.mark.parametrize(
    "positions",
    [
        [2_700_000, 2_781_479, 2_781_480, 2_900_000],  # PAR1 into non-PAR X
        [155_600_000, 155_701_382, 155_701_383],  # non-PAR X into PAR2
    ],
)
def test_a_block_across_a_par_boundary_is_refused_naming_it(
    tmp_path: Path, positions: list[int]
) -> None:
    tsv = block(tmp_path, "X", positions)
    with pytest.raises(PloidyError, match="crosses a pseudoautosomal boundary") as refused:
        load_block(tsv)
    assert tsv.stem in str(refused.value)


@pytest.mark.parametrize(
    ("chrom", "positions"),
    [
        ("X", [100_000, 2_000_000, 2_781_479]),  # inside PAR1
        ("X", [30_000_000, 30_100_000, 31_000_000]),  # non-PAR
        ("X", [155_701_383, 156_000_000]),  # inside PAR2
        ("Y", [3_000_000, 14_000_000, 20_000_000]),
        ("MT", [100, 7_000, 16_000]),
    ],
)
def test_a_block_inside_one_zone_loads(tmp_path: Path, chrom: str, positions: list[int]) -> None:
    loaded = load_block(block(tmp_path, chrom, positions))
    assert loaded is not None and loaded.n_ld_snps == len(positions)
    assert [b.block_id for b in list_all_blocks(tmp_path, "EUR", chrom)] == [loaded.block_id]
