"""A mask's covariates are the Store's PCs restricted to its samples (ADR 0113, decision 4), and
a PC that the restriction makes dependent on the intercept and the PCs before it is dropped, by
name, never turned into an arbitrary direction (#538, review 538b).

On a 32-sample mask a PC can be constant, as a PC separating two groups is on a mask of one of
them. Its restricted column is then the intercept times a number: it adds no direction to the
span the PCs are regressed out of. QR still returns a k + 1-th unit column for it, orthogonal to
the others but otherwise whatever the rounding made it, and regressing it out moved r
(0.57735 to 0.57296 in the review). Dropped, the span is exactly the intercept's and the other
PCs', which is what regressing out "the same PCs" means.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from opengwasdb.ld.genotypes.adjust import covariates
from opengwasdb.ld.genotypes.mask import SampleMask, masked_covariates

AXIS = 40
MASK = np.arange(32, dtype=np.int64)


def _pcs() -> npt.NDArray[np.float64]:
    """PC1 varies everywhere; PC2 is 0.5 on the mask's 32 samples and varies on the other 8."""
    rng = np.random.default_rng(538)
    pc1 = rng.normal(size=AXIS)
    pc2 = np.full(AXIS, 0.5)
    pc2[32:] = rng.normal(size=8)
    return np.column_stack([pc1, pc2])


def _r(dosages: npt.NDArray[np.float64], basis: npt.NDArray[np.float64]) -> float:
    """r of the two rows of `dosages` with `basis`'s span regressed out."""
    a, b = dosages - (dosages @ basis) @ basis.T
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def test_a_pc_constant_on_a_mask_is_dropped_and_r_is_that_of_the_other_pcs() -> None:
    values = _pcs()
    restricted = values[MASK]
    assert np.ptp(restricted[:, 1]) == 0 and np.ptp(values[:, 1]) > 0, "PC2 is constant on the mask"
    chosen = covariates(["PC1", "PC2"], values, AXIS)
    rng = np.random.default_rng(1)
    dosages = rng.integers(0, 3, size=(2, len(MASK))).astype(np.float64)
    dosages[1] = np.where(rng.random(len(MASK)) < 0.6, dosages[0], dosages[1])
    expected = _r(dosages, covariates(["PC1"], restricted[:, :1], len(MASK)).basis)

    masked = masked_covariates(chosen, SampleMask(MASK, "digest"), AXIS, values)

    assert abs(_r(dosages, masked.basis) - expected) < 1e-12, "r is the intercept's and PC1's"
    assert not chosen.dropped, "over the whole axis both PCs are independent"
    assert masked.dropped == ("PC2",)
    assert masked.names == ["PC1", "PC2"] and masked.k_kept == 1
    assert masked.basis.shape == (len(MASK), 3), "the basis keeps the Store's k + 1 columns"
    np.testing.assert_array_equal(masked.basis[:, 2], 0.0)
    kept = masked.basis[:, :2]
    np.testing.assert_allclose(kept.T @ kept, np.eye(2), atol=1e-12)


def test_independent_pcs_keep_the_qr_basis_bit_for_bit() -> None:
    """With every restricted PC independent, the basis is numpy's QR of them, unchanged: no Store
    built before this rule moves."""
    values = np.random.default_rng(2).normal(size=(AXIS, 2))
    masked = masked_covariates(
        covariates(["PC1", "PC2"], values, AXIS), SampleMask(MASK, "digest"), AXIS, values
    )
    q, _ = np.linalg.qr(np.column_stack([np.ones(len(MASK)), values[MASK]]))
    np.testing.assert_array_equal(masked.basis, q)
    assert masked.dropped == () and masked.k_kept == 2
