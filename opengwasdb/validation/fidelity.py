"""A stored cell held to the source row it was written from (issue #130, #588).

The one rule both the validator's source-fidelity check and `repair-sample-sizes` prove a
cell by: the source's z is put through the store's own codec (`StoreCodec.quantise_z`),
and its SE through the Store's SE transform, the division by the Analysis's phenotype SD
(ADR 0084), then the plan's rounding: under a residual `se` plan the reference is the
`float32` the codec codes from, and an ordinary cell is within the coding's tolerance of
it (spec §6a); under a `float16` plan it is the codec's rounding of it, since before 0.2.3
an SE of 65,520 or more is `+inf` there (spec §15). The tolerance is loose enough for that
rounding and far tighter than any sign, scale or column fault.

A cell the store holds no value at is not compared: whether that is a fault is the
caller's to say (the validator reports a store with no value at any sampled cell; the
repair counts the row as unmatched, per Analysis).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opengwasdb.encoding import StoreCodec
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.store_reader.associations import present as present_cells
from opengwasdb.store_reader.encoding.plan import StoreEncoding

#: The relative and absolute tolerance a stored cell is held to its source within.
FIDELITY_RTOL = 1e-2
FIDELITY_ATOL = 1e-2


@dataclass(frozen=True)
class CellComparison:
    """Pairs of stored cells and source rows, compared (`compare_cells`).

    ``present`` says, per pair, whether the store holds the cell; ``agrees`` whether a
    present cell is its source row's, False where the cell is absent. ``z_ref`` and
    ``se_ref`` are what the store's plan promises to hold for each source row.
    """

    present: np.ndarray
    agrees: np.ndarray
    z_ref: np.ndarray
    se_ref: np.ndarray

    @property
    def n_compared(self) -> int:
        return int(self.present.sum())

    @property
    def disagreeing(self) -> np.ndarray:
        """The positions of the present cells that disagree with their source rows."""
        return np.flatnonzero(self.present & ~self.agrees)


def compare_cells(
    encoding: StoreEncoding,
    stored_z: np.ndarray,
    stored_se: np.ndarray,
    source_z: np.ndarray,
    source_se: np.ndarray,
    *,
    phenotype_sd: PhenotypeSd = PhenotypeSd.APPLIED,
) -> CellComparison:
    """Hold each decoded stored cell to its source row (module docstring).

    ``source_z`` is signed on the stored A1. ``source_se`` is the source's, which
    ``phenotype_sd`` (one Analysis's, `PhenotypeSd.dividing_by`) standardises as `storable`
    did on the way in; `PhenotypeSd.APPLIED` compares it as given.
    """
    stored_z = np.asarray(stored_z)
    stored_se = np.asarray(stored_se)
    codec = StoreCodec(encoding)
    se = phenotype_sd.standardised(np.asarray(source_se, dtype=np.float32), 0, 1)
    z_ref = np.asarray(codec.quantise_z(np.asarray(source_z, dtype=np.float64)), np.float64)
    se_ref = (
        np.asarray(se, dtype=np.float32).astype(np.float64)
        if codec.encoding.se.is_residual
        else np.asarray(codec.float16_se(np.asarray(se)), dtype=np.float64)
    )
    present = present_cells(stored_z, stored_se)
    agrees = present & (
        np.isclose(stored_z, z_ref, rtol=FIDELITY_RTOL, atol=FIDELITY_ATOL)
        & np.isclose(stored_se, se_ref, rtol=FIDELITY_RTOL, atol=FIDELITY_ATOL)
    )
    return CellComparison(present, agrees, z_ref, se_ref)


__all__ = ["FIDELITY_ATOL", "FIDELITY_RTOL", "CellComparison", "compare_cells"]
