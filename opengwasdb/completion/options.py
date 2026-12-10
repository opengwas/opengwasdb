"""The tuning every Reference Completion takes (#327)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CompletionOptions:
    """The tuning every Reference Completion takes: how far imputed values must correlate
    with the panel and how much of its variance to keep (``min_cor``, ``thresh``), the
    release id to stamp, the block pool's size, whether to replace a Store already at
    the destination, and the panel's Gram cache a 0.4.0 completion may score fills with."""

    min_cor: float = 0.7
    thresh: float = 0.9
    #: The most eigenvectors a block's fit keeps, below ``thresh``'s count where a block
    #: needs more, or None for no ceiling. A Pan-UKB EUR block keeps ~1,400 at 0.9, so its
    #: fit costs 40-65 times one capped at 200 (stores#601, 10 Dec 2026).
    max_components: int | None = None
    release_id: str | None = None
    n_workers: int = 1
    overwrite: bool = False
    #: Whether a Dense pass states its imputed total. A Hybrid's Dense pass does not: the
    #: Overflow fold then replaces some of those cells, so the Hybrid states the total it holds.
    report_totals: bool = True
    #: The panel's r2_pred Gram cache (`opengwasdb.completion.r2_score.GramCache`), or None
    #: to score every fill directly. Only a 0.4.0 completion scores fills; an older one
    #: refuses a cache. The two give the same codes: a cache only saves time.
    r2_gram_cache: Path | None = None


#: The defaults, for a completion asked for nothing else. Frozen, so safe to share.
DEFAULT_OPTIONS = CompletionOptions()
