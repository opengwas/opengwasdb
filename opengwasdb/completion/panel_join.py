"""Join a Store's variants to a CPRA-native panel block's rows by sorted CPRA key (#535, ADR 0114).

A CPRA-native block holds its rows' CPRA sidecar, the layout a 0.4.0 Store's own CPRA sidecar
has (`ogquery.cpra_sidecar.CpraSidecar`): keys sorted by their bytes and each key's row. A Store
CPRA finds its panel row by one vectorised `searchsorted` over those keys, and a CPRA the block
does not hold finds none: that Store variant is off the panel. Nothing is re-spelt or re-signed,
since panel and Store were keyed on one Byte Genome (`ld_panel.require_panel_genome`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from ogquery.cpra_sidecar import CpraSidecar

from opengwasdb.ld.format.cpra_panel import SIDECAR_ARRAYS


@dataclass(frozen=True)
class PanelJoin:
    """Each Store key's panel row, ``-1`` where the panel holds no such CPRA."""

    rows: npt.NDArray[np.int64]

    @property
    def off_panel(self) -> npt.NDArray[np.bool_]:
        """The Store keys the panel does not hold."""
        off: npt.NDArray[np.bool_] = self.rows < 0
        return off

    @property
    def n_off_panel(self) -> int:
        return int(self.off_panel.sum())


def panel_keys(arrays: Sequence[npt.NDArray[np.generic]]) -> CpraSidecar:
    """A block's key sidecar from its four arrays, in `SIDECAR_ARRAYS` order."""
    if len(arrays) != len(SIDECAR_ARRAYS):
        raise ValueError(f"a key sidecar is {len(SIDECAR_ARRAYS)} arrays, not {len(arrays)}")
    utf8, offsets, keys, order = arrays
    return CpraSidecar(utf8, offsets, keys, order)


def join_by_cpra(store_keys: Sequence[str], panel: CpraSidecar) -> PanelJoin:
    """Each of `store_keys`' row in `panel`, by the panel's sorted keys (`CpraSidecar.search`)."""
    rows = np.asarray(panel.search(list(store_keys)), dtype=np.int64)
    return PanelJoin(rows)
