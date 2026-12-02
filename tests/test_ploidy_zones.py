"""#519 / ADR 0109: the copies of a chromosome a sample carries, by position and sex.

The expected zones are GRCh38's pseudoautosomal boundaries as the GRC publishes them
(PAR1 X:10,001-2,781,479, PAR2 X:155,701,383-156,030,895; on Y, PAR1 Y:10,001-2,781,479 and
PAR2 Y:56,887,903-57,217,415), written here as literals, not read from the module.

A completion panel block lies in one zone: completion's SE model scales by each variant's
2·EAF·(1 − EAF) and leans on that factor cancelling inside a block, so a block holding both
PAR (diploid in everyone) and non-PAR X (hemizygous in males) variants mixes two models and
is refused when it is read, naming it. A block inside one zone loads as any block does.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ld_blocks import write_ld_block

from opengwasdb.completion.ld_panel import list_all_blocks, load_block
from opengwasdb.variants.ploidy import PloidyError, span_zone, zones


def test_a_label_that_is_not_canonical_is_refused() -> None:
    with pytest.raises(PloidyError, match="canonical"):
        zones("23", np.array([1_000]))


def test_a_y_span_across_a_y_par_is_refused() -> None:
    """A Y block whose ends lie outside Y's PARs but which spans one is refused, as a span
    across a PAR boundary on X is (#519 review c2): 5,000 and 3,000,000 lie either side of
    Y's PAR1 (10,001-2,781,479)."""
    with pytest.raises(PloidyError, match="pseudoautosomal"):
        span_zone("Y", 5_000, 3_000_000)


def block(tmp_path: Path, chrom: str, positions: list[int]) -> Path:
    snps = [(f"{chrom}:{p}:A:G", 0.3, p) for p in positions]
    name = f"{positions[0]}-{positions[-1]}"
    write_ld_block(tmp_path / "EUR" / chrom, name, snps, write_matrix=False, write_npz=True)
    return tmp_path / "EUR" / chrom / f"{name}.tsv"


def test_a_block_across_a_par_boundary_is_refused_naming_it(tmp_path: Path) -> None:
    """PAR1 into non-PAR X."""
    tsv = block(tmp_path, "X", [2_700_000, 2_781_479, 2_781_480, 2_900_000])
    with pytest.raises(PloidyError, match="crosses a pseudoautosomal boundary") as refused:
        load_block(tsv)
    assert tsv.stem in str(refused.value)


def test_a_block_inside_one_zone_loads(tmp_path: Path) -> None:
    positions = [100, 7_000, 16_000]
    loaded = load_block(block(tmp_path, "MT", positions))
    assert loaded is not None and loaded.n_ld_snps == len(positions)
    assert [b.block_id for b in list_all_blocks(tmp_path, "EUR", "MT")] == [loaded.block_id]
