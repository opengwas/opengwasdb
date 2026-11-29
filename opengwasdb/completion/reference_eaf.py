"""Reference-panel EAF for a completed release's imputed cells (ADR 0037 §4).

An imputed cell's EAF *is* the panel's, and it is identical for every Analysis
imputed at that variant, so it is one `float32` per variant rather than
per-cell data. Both the Dense and the Ragged completion pipelines need the same
two things from it, and they need them to agree: which frequency each variant
of the completed axis gets, and what an Analysis that gained imputed cells now
declares as its `eaf_scope`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ogquery.cpra import ReferenceSequence

from opengwasdb.build.eaf_orientation import panel_a1_eaf
from opengwasdb.completion.ld_panel import panel_alt_frequencies, panel_indel_frequencies
from opengwasdb.model.enums import EafScope
from opengwasdb.variants import CanonicalVariant


def panel_reference_eaf(
    ld_dir: str | Path,
    ancestry: str,
    variants: Sequence[CanonicalVariant],
    genome: ReferenceSequence | None = None,
) -> np.ndarray | None:
    """One A1-oriented panel frequency per variant of the completed axis; with a `genome` (a
    0.4.0 completion), one ALT frequency per CPRA, read from the blocks keyed by CPRA against
    it (`panel_alt_frequencies`), as the imputed statistics are signed for ALT.

    `None` when the panel declares none, so a release only claims to carry
    reference EAF when it has some to carry. Variants the panel does not hold
    -- every off-panel row the source contributed -- are NaN, which is correct:
    they have no imputed cells to describe.

    The panel is *asked*, not depended on. One with no `EAF` column, or no
    block tables at all, has no frequencies to give and is not an error (issue
    #113): its imputed cells read NaN, the same answer they gave before this
    encoding existed. A panel this pipeline can complete against must not
    become one it refuses to complete against merely because it was also asked
    for frequencies.

    Asked whatever the source declares, `absent` included. A source whose
    Analyses reported no frequency at all is the case #113 was raised about,
    and its completed release carries the panel's frequency on the cells it
    imputed and NaN on every observed one.
    """
    if genome is not None:
        panel = panel_alt_frequencies(ld_dir, ancestry, genome)
    else:
        panel = panel_a1_eaf(ld_dir, ancestry, required=False)
    if panel and genome is None:
        # `panel_a1_eaf` orients by EA and OA alone, which place no indel; the
        # panel's own reference places them, as completion does (ADR 0079).
        panel.update(panel_indel_frequencies(ld_dir, ancestry))
    if not panel:
        print("Reference EAF: the LD panel declares none; imputed cells will read NaN")
        return None
    reference = np.fromiter(
        (panel.get(v.alid, np.nan) for v in variants), dtype=np.float32, count=len(variants)
    )
    if not np.any(np.isfinite(reference)):
        return None
    print(
        f"Reference EAF: {int(np.count_nonzero(np.isfinite(reference))):,} of "
        f"{len(reference):,} variants carry a panel frequency"
    )
    return reference


def completed_eaf_scope(analysis: Any, rollup: Any, carries_reference: bool) -> str:
    """`eaf_scope` for a completed Analysis, from its completion's quality rollup
    (`eaf_scope_holding`)."""
    return eaf_scope_holding(analysis, int(rollup.n_imputed_total or 0), carries_reference)


def eaf_scope_holding(analysis: Any, n_imputed: int, carries_reference: bool) -> str:
    """`eaf_scope` for a completed Analysis that holds ``n_imputed`` imputed cells.

    An Analysis that gained imputed cells in a release carrying reference EAF
    now stores a frequency for them, whatever its source reported (ADR 0037
    §4). The declaration is derived from the release rather than copied
    forward: `eaf_scope` disagreeing with the arrays is the defect that got
    through review on #106.
    """
    if carries_reference and n_imputed > 0:
        return str(EafScope.ASSOCIATION.value)
    return str(analysis.eaf_scope)
