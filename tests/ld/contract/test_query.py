"""ogld#6's contract: clumping on a Test Store.

Expected clumps are plink2's leads at k = 0 (lane 2d's `clump_leads`), made with
`--clump-unphased` and the settings `clump_params()` gives (p1 = p2 = 5e-8, 3,000 kb), against the
committed k = 0 store (`tests/ld/data/test-panel/store-k0/`), which `scripts/ld/make_test_store.py`
writes from `reference_r(0)`.
"""

from __future__ import annotations

import math

import numpy as np
import support
from support import alids, panel_data, passing_rows

import opengwasdb.ld

#: plink2's unphased leads at r² 0.001 on the Test Panel (tests/ld/data/test-panel/README.md) are
#: held there, but a 0.2.0 store refuses r² 0.001 within 3 Mb: its t_partner is 0.01, so the
#: comparison that used them is answered at r² 0.01 only (ld-store §9).

# ------------------------------------------------------------------ clump


def p_value(z: np.ndarray) -> np.ndarray:
    return np.array([math.erfc(abs(x) / math.sqrt(2)) for x in z])


def candidates(p_max: float) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The passing rows at p ≤ p_max: ALIDs, |z| and rows."""
    z = panel_data().gwas().z
    rows = passing_rows()
    keep = rows[p_value(z[rows]) <= p_max]
    assert len(keep) > 2, f"the simulated GWAS must have hits at p ≤ {p_max}"
    return alids(keep), np.abs(z[keep]), keep


#: The committed k = 0 Test Store: `--r-scale=511 --t-partner=0.01 --k 0`.
STORE_K0 = support.TEST_STORE.parent / "store-k0"


def test_clump_leads_equal_plink2_s_at_k0() -> None:
    """Leads equal plink2's. plink2 v2.0.0-a.6.9LM joins a variant at r² > --clump-r2 and distance
    < --clump-kb × 1,000 (checked on a constructed pair at exactly r² 0.25, and at exactly 3 Mb),
    and so does `clump` (owner, 10 November 2026); `proxies` keeps ≥ and ≤. No candidate pair of
    the Test Panel sits on either edge, so the leads are the same under both; the edges are
    tested in ogquery's tests/ld/contract/test_query_edges.py (opengwas/ogquery#2)."""
    r2 = 0.01
    store = opengwasdb.ld.open(STORE_K0)
    assert store.provenance["adjustment"]["k"] == 0, "the store must be the k = 0 one"
    params = panel_data().clump_params()
    assert params.p1 == params.p2, "with p2 = p1, plink2's leads depend only on the p1 set"
    names, score, _ = candidates(params.p1)
    leads = set(store.clump(names, score, r2=r2, kb=params.kb).leads())
    plink2 = set(alids(panel_data().clump_leads(r2)))
    assert plink2, "plink2 must have found leads for this to mean anything"
    assert leads == plink2, (
        f"only ours: {sorted(leads - plink2)}; only plink2's: {sorted(plink2 - leads)}"
    )
