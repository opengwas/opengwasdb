"""How many rows of a Dense grid one step reads, counts or encodes at a time.

A step holds about `STEP_CELLS` cells, whatever the grid's width, so the decoded and
`float64` intermediates a step makes are bounded. The Dense completion steps through
each band by it, and the Observed MAF Floor's pass over a grid (`grid_floors`) through
the grid (#568): one owner, so the two read in the same steps.
"""

from __future__ import annotations

__all__ = ["STEP_CELLS", "step_rows"]

#: Cells one step holds at a time.
STEP_CELLS = 1 << 24


def step_rows(n_analyses: int) -> int:
    """Rows of a grid ``n_analyses`` wide one step reads, counts or encodes."""
    return max(1, STEP_CELLS // max(n_analyses, 1))
