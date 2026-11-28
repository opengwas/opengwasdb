"""#519 / ADR 0109: a completion panel block lies in one ploidy zone.

Completion's SE model scales by each variant's 2·EAF·(1 − EAF) and leans on that factor
cancelling inside a block; a block holding both PAR (diploid in everyone) and non-PAR X
(hemizygous in males) variants mixes two models, so it is refused when it is read, naming it.
Blocks on X inside one zone, on Y and on MT load as any block does. The boundaries are GRCh38's
(PAR1 X:10,001-2,781,479, PAR2 X:155,701,383-156,030,895), written as literals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ld_blocks import write_ld_block

from opengwasdb.completion.block import run_block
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


# ------------------------------------------------------------------------------ imputing cells

#: An AR(1) block: r between variants i and j is RHO^|i - j|. One causal variant, CAUSAL, at
#: z = Z_CAUSAL, so the noise-free z of variant i is Z_CAUSAL * RHO^|i - CAUSAL| (worked by
#: formula here, not by the engine). Every third variant is held out and imputed; at the
#: default 90% of variance the imputation is within 0.14 of the formula (measured), and a
#: failed one, which predicts about 0, misses by up to 7.6.
N_SNPS = 40
RHO = 0.95
CAUSAL = 20
Z_CAUSAL = 8.0
#: The per-copy standard error scale k: an observed SE is k / sqrt(2·EAF·(1 − EAF)), with EAF
#: over allele copies (ADR 0109), so the imputed SE must be the same k over the same factor.
K_SE = 0.05


def ar1_block(tmp_path: Path, chrom: str, start: int, step: int) -> tuple[Path, np.ndarray]:
    """A block of N_SNPS variants on `chrom` from `start`, `step` bp apart, with an AR(1)
    LD matrix's eigendecomposition and EAFs from 0.1 to 0.45; its TSV path and the EAFs."""
    folder = tmp_path / "EUR" / chrom
    folder.mkdir(parents=True)
    positions = start + step * np.arange(N_SNPS)
    eaf = np.linspace(0.1, 0.45, N_SNPS)
    lines = ["CHR\tSNP\tOA\tEA\tEAF\tBP"]
    for p, f in zip(positions.tolist(), eaf.tolist(), strict=True):
        lines.append(f"{chrom}\t{chrom}:{p}:A:G\tG\tA\t{f!r}\t{p}")
    name = f"{positions[0]}-{positions[-1]}"
    (folder / f"{name}.tsv").write_text("\n".join(lines) + "\n")
    i = np.arange(N_SNPS)
    ld = RHO ** np.abs(i[:, None] - i[None, :])
    values, vectors = np.linalg.eigh(ld)
    np.savez_compressed(folder / f"{name}.ldeig", values=values[::-1], vectors=vectors[:, ::-1])
    return folder / f"{name}.tsv", eaf


@pytest.mark.parametrize(
    ("chrom", "start", "step"),
    [
        ("X", 30_000_000, 5_000),  # non-PAR: one copy in a male
        ("X", 1_000_000, 5_000),  # PAR1: diploid in everyone
        ("Y", 14_000_000, 5_000),  # males only, one copy
        ("MT", 1_000, 100),  # one copy in everyone
    ],
)
def test_completion_imputes_held_out_cells_on_x_y_and_mt(
    tmp_path: Path, chrom: str, start: int, step: int
) -> None:
    tsv, eaf = ar1_block(tmp_path, chrom, start, step)
    expected_z = Z_CAUSAL * RHO ** np.abs(np.arange(N_SNPS) - CAUSAL)
    expected_se = K_SE / np.sqrt(2 * eaf * (1 - eaf))
    held_out = np.arange(N_SNPS) % 3 == 1
    assert held_out.sum() == 13 and not held_out[CAUSAL], "the causal variant is observed"
    observed = np.where(held_out, np.nan, expected_z)
    se = np.where(held_out, np.nan, expected_se)

    def reader(loaded: object, alids: list[str | None]) -> tuple[list[int], Any]:
        assert alids[0] == f"{chrom}:{start}:A:G", "the block's ALIDs are on its chromosome"
        return [0], lambda ai: (observed, se)

    result = run_block(tsv, 0.9, 0.7, None, reader)  # completion's default 90% variance
    assert result is not None and len(result.quality_rows) == 1
    fills = result.fills
    assert sorted(fills["local_index"].tolist()) == np.flatnonzero(held_out).tolist()
    order = np.argsort(fills["local_index"])
    z = fills["z"][order].astype(np.float64)
    np.testing.assert_allclose(z, expected_z[held_out], atol=0.25)
    np.testing.assert_allclose(fills["se"][order], expected_se[held_out], rtol=1e-5)
