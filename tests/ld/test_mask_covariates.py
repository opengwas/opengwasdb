"""A mask's covariates are the Store's PCs restricted to its samples (ADR 0113, decision 4). A
restricted basis that is not of full rank is refused, naming the mask's PCs, never repaired; and
every basis that is of full rank, and every whole-axis basis, is numpy's QR of the intercept and
the PCs, exactly as before #538 (#538, review 538b round 2).

On a 32-sample mask a PC can be constant, as a PC separating two groups is on a mask of one of
them. QR would still return a unit column for it, a direction set by rounding, and regressing that
out would move r. Dropping it was also wrong: a rule judging a PC by its residual against its
uncentred column took a PC varying by 1e-7 around its mean, which is full rank, for constant. The
rank is judged on the centred, column-scaled PCs instead, so only what the samples cannot tell
apart from a constant, or from the other PCs, is refused.

r is checked against `oracle_units`, least squares on the design, which shares no code with the
QR under test; `test_genotype_one_store` holds the one Store's Y and MT LD to it too. It is the
base branch's oracle (`genotypes_base`, which #534 deleted on main when it lost its last test
there), cut to what these tests call.
"""

from __future__ import annotations

import tracemalloc
from pathlib import Path
from typing import Any

import build_fixtures as fx
import numpy as np
import numpy.typing as npt
import pytest
import testdata

import opengwasdb.ld
from opengwasdb.ld.build import passes
from opengwasdb.ld.genotypes.adjust import Covariates, covariates, dependent_pcs, residuals
from opengwasdb.ld.genotypes.mask import SampleMask, masked_covariates

AXIS = 40
MASK = np.arange(32, dtype=np.int64)


def _dosages(seed: int) -> npt.NDArray[np.float64]:
    """Two correlated dosage rows over the mask's samples."""
    rng = np.random.default_rng(seed)
    dosages = rng.integers(0, 3, size=(2, len(MASK))).astype(np.float64)
    dosages[1] = np.where(rng.random(len(MASK)) < 0.6, dosages[0], dosages[1])
    return dosages


def _plain_qr(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The basis before #538 (`adjust.covariates` at 08608ee6): numpy's QR of the intercept and
    the PCs."""
    q, _ = np.linalg.qr(np.column_stack([np.ones(len(values)), values]))
    return q


def _r_qr(dosages: npt.NDArray[np.float64], basis: npt.NDArray[np.float64]) -> float:
    """r of the two rows with `basis` regressed out by the build's own `adjust.residuals`."""
    names = [f"PC{j}" for j in range(1, basis.shape[1])]
    (a, b), _ = residuals(dosages, Covariates(names, basis))
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def oracle_units(
    dosages: npt.NDArray[np.float64], values: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Each row of `dosages` (variants × samples) with the intercept and the PCs `values`
    (samples × k) regressed out, as a unit row vector: an independent oracle, least squares on
    the design (`numpy.linalg.lstsq`), not the build's QR basis. A row left with no variance is
    a fault of the caller's fixture, refused."""
    design = np.column_stack([np.ones(len(values)), values])
    fitted, *_ = np.linalg.lstsq(design, dosages.T, rcond=None)
    residual = dosages - (design @ fitted).T
    centred = dosages - dosages.mean(axis=1, keepdims=True)
    left = (residual**2).sum(axis=1)
    if (left <= 1e-12 * (centred**2).sum(axis=1)).any():
        raise ValueError("a row has no residual variance")
    unit: npt.NDArray[np.float64] = residual / np.sqrt(left)[:, None]
    return unit


def _r_oracle(dosages: npt.NDArray[np.float64], values: npt.NDArray[np.float64]) -> float:
    """r of the two rows with the intercept and `values` regressed out, by `oracle_units`."""
    unit = oracle_units(dosages, values)
    return float(unit[0] @ unit[1])


def _masked(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    names = [f"PC{j + 1}" for j in range(values.shape[1])]
    chosen = covariates(names, values, AXIS)
    return masked_covariates(chosen, SampleMask(MASK, "digest"), AXIS, values).basis


def test_a_pc_varying_by_1e_7_on_a_mask_is_kept_and_r_is_plain_qr_s() -> None:
    """The reviewer's full-rank case: PC1 varies by 1e-7 around its mean on the mask's 32
    samples. It is a direction of its own, so the basis is plain QR's, bit for bit."""
    rng = np.random.default_rng(538)
    values = rng.normal(size=(AXIS, 2))
    values[MASK, 0] = 0.25 + 1e-7 * rng.normal(size=len(MASK))
    spread = np.ptp(values[MASK, 0])
    assert 0 < spread < 1e-6, "PC1 barely varies on the mask, and does vary"
    dosages = _dosages(1)

    basis = _masked(values)

    np.testing.assert_array_equal(basis, _plain_qr(values[MASK]))
    assert _r_qr(dosages, basis) == pytest.approx(_r_oracle(dosages, values[MASK]), abs=1e-6)
    without = _r_qr(dosages, _plain_qr(values[MASK, 1:]))
    assert abs(_r_qr(dosages, basis) - without) > 1e-3, "PC1 moves r: dropping it would show"


def test_a_pc_that_is_a_constant_plus_a_small_independent_direction_is_regressed_out() -> None:
    """The reviewer's second case: PC1 = c + 1e-8 (a + b) over the mask, for the two dosage rows
    a and b. It spans a + b, so regressing it out leaves a = −b and r = −1."""
    dosages = _dosages(2)
    values = np.random.default_rng(3).normal(size=(AXIS, 1))
    values[MASK, 0] = 0.4 + 1e-8 * (dosages[0] + dosages[1])

    basis = _masked(values)

    np.testing.assert_array_equal(basis, _plain_qr(values[MASK]))
    assert _r_qr(dosages, basis) == pytest.approx(-1.0, abs=1e-6)
    assert _r_oracle(dosages, values[MASK]) == pytest.approx(-1.0, abs=1e-6)


@pytest.mark.parametrize("case", ["constant", "duplicate"])
def test_a_restricted_basis_that_is_not_of_full_rank_is_refused_naming_its_pcs(
    case: str,
) -> None:
    """A PC constant on the mask, or one equal to another there, adds no direction: refused,
    never dropped and never given QR's arbitrary column."""
    rng = np.random.default_rng(4)
    values = rng.normal(size=(AXIS, 3))
    if case == "constant":
        values[MASK, 1] = 0.5
        assert np.ptp(values[MASK, 1]) == 0 and np.ptp(values[:, 1]) > 0
    else:
        values[MASK, 2] = values[MASK, 0]
        assert not np.array_equal(values[:, 2], values[:, 0])
    expected = "PC2" if case == "constant" else "PC1, PC3"

    with pytest.raises(ValueError, match=rf"not of full rank.*{expected}"):
        _masked(values)


def test_the_whole_axis_keeps_plain_qr_however_its_pcs_depend() -> None:
    """A full-axis basis is never judged: duplicate PCs give QR's basis exactly as before #538,
    so no LD Store, nor the autosomes and X of a Genotype Store, moves."""
    values = np.random.default_rng(5).normal(size=(AXIS, 2))
    values[:, 1] = values[:, 0]

    chosen = covariates(["PC1", "PC2"], values, AXIS)

    np.testing.assert_array_equal(chosen.basis, _plain_qr(values))
    whole = SampleMask(np.arange(AXIS, dtype=np.int64), "digest")
    assert masked_covariates(chosen, whole, AXIS, values) is chosen


def test_an_ld_store_build_with_duplicate_pcs_regresses_out_plain_qr_s_basis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An LD Store has one sample axis, so its basis is never judged for rank: given PC2 = PC1
    it records k = 2 and regresses out numpy's QR of the intercept, PC1 and PC2, bit for bit what
    the build did before #538 (`_plain_qr`), never a basis with PC2's column dropped."""
    lines = [line.split("\t") for line in testdata.panel().pcs.read_text().splitlines()]
    for cells in lines[1:]:
        cells[2] = cells[1]
    pcs = tmp_path / "pcs.eigenvec"
    pcs.write_text("".join("\t".join(cells) + "\n" for cells in lines))
    chr22 = np.flatnonzero(testdata.variants().chrom == "22")
    fileset = fx.write_fileset(tmp_path / "chr22", chr22)
    used: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = []
    write_ld = passes.write_ld

    def spy(writer: Any, the_plan: passes.Plan, chromosomes: Any, chosen: Any, threads: int) -> Any:
        assert the_plan.pcs is not None
        columns = [the_plan.pcs.names.index(name) for name in chosen.names]
        used.append((chosen.basis, the_plan.pcs.values[:, columns]))
        return write_ld(writer, the_plan, chromosomes, chosen, threads)

    monkeypatch.setattr(passes, "write_ld", spy)
    made = opengwasdb.ld.build(fx.inputs(fileset, 2, pcs=pcs, k_min=2), tmp_path / "store")

    assert made["adjustment"]["covariates"] == ["PC1", "PC2"] and made["adjustment"]["k"] == 2
    ((basis, values),) = used
    np.testing.assert_array_equal(values[:, 0], values[:, 1])
    np.testing.assert_array_equal(basis, _plain_qr(values))


def test_the_rank_is_judged_without_an_n_by_n_matrix() -> None:
    """The rank's SVD is the reduced one (review 538c): on 5,000 samples, ten PCs, the full SVD's
    U alone is 5,000² doubles, 200 MB; the reduced one's is 5,000 × 10. The judgement is the
    same: the PCs are full rank, and none is named."""
    values = np.random.default_rng(538).normal(size=(5_000, 10))
    names = [f"PC{j + 1}" for j in range(10)]
    tracemalloc.start()
    try:
        named = dependent_pcs(names, values)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert named == []
    assert peak < 20_000_000, f"the rank's SVD peaked at {peak:,} bytes"
