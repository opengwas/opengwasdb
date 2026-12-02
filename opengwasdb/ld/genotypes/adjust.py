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
    intercept, (samples, k + 1), in the sample order."""

    names: list[str]
    basis: npt.NDArray[np.float64]

    @property
    def k(self) -> int:
        return len(self.names)


def covariates(
    names: list[str], values: npt.NDArray[np.float64] | None, samples: int
) -> Covariates:
    """The intercept and the named PCs' `values` (samples, k), or the intercept alone."""
    columns = [np.ones(samples)]
    if values is not None:
        columns += [values[:, j] for j in range(values.shape[1])]
    basis, _ = np.linalg.qr(np.column_stack(columns))
    return Covariates(list(names), basis)


#: A restricted basis is of full rank when its centred, column-scaled PCs' smallest singular value
#: is more than this share of their largest, and each PC's spread over the samples is more than
#: float rounding of its size could make (`dependent_pcs`). sqrt(FLAT): a direction resolved to
#: one part in a million, as FLAT judges a residual's squared length to one in 10¹².
RESOLVED: Final = 1e-6


def dependent_pcs(names: list[str], values: npt.NDArray[np.float64]) -> list[str]:
    """The PCs `names` whose `values` (samples, k) leave the intercept and the PCs short of full
    rank over these samples, or none (#538, ADR 0113 decision 4).

    Judged on the PCs centred (the intercept's direction taken out) and each scaled to unit
    length, so a PC is judged by its spread over the samples, not by its distance from zero: one
    varying by 1e-7 around 0.25 is a direction of its own. A PC is dependent if its spread is
    within rounding of a constant (at most `RESOLVED`⁻¹ ulps of its size), or if it lies in a
    direction the scaled PCs' smallest singular values (at most `RESOLVED` of the largest) leave
    unresolved; those PCs are named, in order."""
    centred = values - values.mean(axis=0)
    spread = np.sqrt(np.einsum("ij,ij->j", centred, centred))
    size = np.sqrt(np.einsum("ij,ij->j", values, values))
    flat = spread <= np.finfo(np.float64).eps / RESOLVED * size
    found = set(np.flatnonzero(flat).tolist())
    live = np.flatnonzero(~flat)
    if len(live):
        # The reduced SVD, so no n × n U is formed; with fewer samples than PCs, the full one
        # (its U at most k × k), whose directions past the singular values are null.
        scaled = centred[:, live] / spread[live]
        _, s, vt = np.linalg.svd(scaled, full_matrices=len(scaled) < len(live))
        s = np.concatenate([s, np.zeros(len(live) - len(s))])
        null = vt[s <= RESOLVED * s[0]]
        found |= {int(live[j]) for j in np.flatnonzero((np.abs(null) > RESOLVED).any(axis=0))}
    return [names[j] for j in sorted(found)]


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
