"""The PC Adjustment: a build's covariates, residuals and prepared Blocks (ADR 0099).

`Block` and `r`, which a tile and a Genotype Store's on-demand rows share, are ogquery's
(`ogquery.ld.genotypes.adjust`; opengwas/ogquery#11), imported here.

The covariates are an intercept and the kept PCs in sample order. At k = 0 the intercept
alone centres the dosages, giving Pearson r on complete genotypes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from ogquery.ld.genotypes.adjust import Block

#: A residual whose squared length is this small a share of the centred dosages' has no
#: variance after PC Adjustment, to float error: r with it is undefined (build-inputs §6, 4).
FLAT: Final = 1e-12


@dataclass(frozen=True)
class Covariates:
    """The covariates regressed out, by name, and an orthonormal basis of them with the
    intercept, (samples, k + 1), in the sample order. `dropped` names the PCs that were linearly
    dependent on the intercept and the PCs before them over these samples: their column of the
    basis is zero, since they add no direction to the span regressed out (#538)."""

    names: list[str]
    basis: npt.NDArray[np.float64]
    dropped: tuple[str, ...] = ()

    @property
    def k(self) -> int:
        return len(self.names)

    @property
    def k_kept(self) -> int:
        """The PCs that span a direction of their own over these samples: k less `dropped`."""
        return self.k - len(self.dropped)


def covariates(
    names: list[str], values: npt.NDArray[np.float64] | None, samples: int
) -> Covariates:
    """The intercept and the named PCs' `values` (samples, k), or the intercept alone.

    A PC whose column is dependent on the intercept and the PCs before it (`_independent`), as a
    PC is that is constant over a mask's samples, spans nothing they do not: QR would still give
    it a unit column, orthogonal to the others but otherwise whatever rounding made it, and
    regressing that out would move r. It is dropped, by name, and its column of the basis left
    zero, so the basis keeps k + 1 columns and its span is exactly the covariates' (#538). With
    every PC independent the basis is numpy's QR of them, as before."""
    columns = [np.ones(samples)]
    if values is not None:
        columns += [values[:, j] for j in range(values.shape[1])]
    stacked = np.column_stack(columns)
    keep = _independent(stacked)
    if len(keep) == stacked.shape[1]:
        basis, _ = np.linalg.qr(stacked)
        return Covariates(list(names), basis)
    kept, _ = np.linalg.qr(stacked[:, keep])
    basis = np.zeros_like(stacked)
    basis[:, keep] = kept
    dropped = tuple(names[j - 1] for j in range(1, stacked.shape[1]) if j not in keep)
    return Covariates(list(names), basis, dropped)


def _independent(columns: npt.NDArray[np.float64]) -> list[int]:
    """The columns, in order, that each leave more than `FLAT` of their squared length outside
    the span of the columns kept before them: a deterministic rule, the intercept first."""
    keep: list[int] = []
    for j in range(columns.shape[1]):
        column = columns[:, j]
        left = column
        if keep:
            q, _ = np.linalg.qr(columns[:, keep])
            left = column - q @ (q.T @ column)
        if left @ left > FLAT * (column @ column):
            keep.append(j)
    return keep


def residuals(
    dosages: npt.NDArray[np.float64], covariates: Covariates
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Each row of `dosages` (variants × samples) with the covariates regressed out, and which
    rows have no variance left: their residual is at most `FLAT` of their centred dosages'."""
    q = covariates.basis
    resid = dosages - (dosages @ q) @ q.T
    centred = dosages - dosages.mean(axis=1, keepdims=True)
    left = np.einsum("ij,ij->i", resid, resid)
    flat = left <= FLAT * np.einsum("ij,ij->i", centred, centred)
    return resid, flat


def prepare(
    dosages: npt.NDArray[np.float64],
    covariates: Covariates,
    a1_is_alt: npt.NDArray[np.bool_],
) -> Block:
    """Project ALT dosages once; refuse the same FLAT residuals as the builder (ld-store §6).

    Keeping the residual calculation (rather than subtracting squared norms) avoids
    cancellation in the FLAT check. Only projections and norms survive it (ADR 0099).
    """
    projection = dosages @ covariates.basis
    resid, flat = residuals(dosages, covariates)
    if flat.any():
        raise ValueError(f"{int(flat.sum())} variants have no residual variance: not dropped")
    norm = np.sqrt(np.einsum("ij,ij->i", resid, resid))
    return Block(dosages, projection, norm, np.where(a1_is_alt, 1.0, -1.0))
