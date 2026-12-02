"""Sample masks: which of a Genotype Store's one sample axis each chromosome is read from (#538,
ADR 0113).

A Genotype Store of format 0.3.0 holds the autosomes, X, Y and MT of one ancestry. Its sample
axis is the ancestry's keep, in the build's sample order. Each fileset, and so each chromosome
it holds, is read from a **sample mask** of that axis:

- the autosomes and X: every kept sample;
- Y: the males its conversion kept (`haploid.convert`'s effective keep);
- MT: the kept samples with a chrM call that its conversion kept.

A chromosome's n is its mask's count, its covariate basis is the PCs restricted to its mask
(the autosomal PCs, borrowed within the Store: ADR 0109, D5), and its t_far is t_far(n, k). A
sample outside a chromosome's mask is never read as a genotype: its fileset's pgen is read for the
mask's samples alone, and no value stands in for the others.

Which samples a fileset's conversion kept is the build's to read (`opengwasdb.ld.build.passes`);
what a mask is, and what is computed over one, is here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from opengwasdb.ld.genotypes.adjust import Covariates, covariates


@dataclass(frozen=True)
class SampleMask:
    """A mask of the sample axis: its samples' positions on the axis, ascending, and the
    SHA-256 of their IIDs as `panel.samples_sha256` hashes a keep (ld-store §7)."""

    samples: npt.NDArray[np.int64]
    sha256: str

    @property
    def n(self) -> int:
        return len(self.samples)

    def covers(self, axis: int) -> bool:
        """Whether the mask is the whole axis of `axis` samples."""
        return self.n == axis


@dataclass(frozen=True)
class MaskedSamples:
    """One mask of a Store's sample axis and what the Store records over it: the covariates its
    chromosomes are adjusted by, and its males and females (None when any of its samples' sex is
    unknown, never 0, which would say there are none)."""

    mask: SampleMask
    covariates: Covariates
    males: int | None
    females: int | None

    def record(self, basis_rows: tuple[int, int]) -> dict[str, Any]:
        """Its `sample_masks` entry (genotype-store spec): its samples' positions on the axis,
        n, their `samples_sha256`, the rows of `basis.npy` its basis takes, the PCs dropped from
        its basis as dependent over its samples, and the k its basis keeps (#538)."""
        return {
            "n": self.mask.n,
            "samples": self.mask.samples.tolist(),
            "samples_sha256": self.mask.sha256,
            "basis_rows": list(basis_rows),
            "covariates_dropped": list(self.covariates.dropped),
            "k": self.covariates.k_kept,
        }


def masked_covariates(
    chosen: Covariates, mask: SampleMask, axis: int, values: npt.NDArray[np.float64] | None
) -> Covariates:
    """`chosen`'s covariates over `mask`'s samples: the intercept and the same PCs, their
    `values` (axis × k, in `chosen`'s order; None at k = 0) restricted to the mask's rows, with
    an orthonormal basis of their own; a PC the restriction makes dependent is dropped from it, by
    name (`covariates`). A mask that is the whole axis gets `chosen` itself, so a chromosome read
    from every sample is adjusted exactly as a Store of one axis adjusts it."""
    if mask.covers(axis):
        return chosen
    restricted = None if values is None else values[mask.samples]
    return covariates(chosen.names, restricted, mask.n)


__all__ = ["MaskedSamples", "SampleMask", "masked_covariates"]
