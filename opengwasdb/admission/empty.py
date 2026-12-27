"""What Admission left of each Analysis a genome-wide build stores (#613).

An Analysis whose every row was dropped used to enter the Store as an empty column: the
build, Reference Completion, a splice's proof and `validate` all passed, and a query
answered "no association" for a study that had simply lost its data. `ieu-a-831`, 5,223,057
rows with no allele frequency under a MAF threshold, did so in the rehearsal for
opengwasdb-stores#568. A Dense or Hybrid build refuses one as soon as Pass 2 has routed its
rows, before any array is written.

A Ragged build is not held to this: a molecular trait can have no row that passes its
filters, and its empty CSR slot says so (`build_ssf`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from opengwasdb.admission.rules import AdmissionCounts, Reason

__all__ = ["MAX_SHARE_MAF_MISSING", "EmptyAnalysisError", "require_associations"]

log = logging.getLogger(__name__)

#: The share of an Analysis's rows a MAF filter may drop for having no frequency before
#: the build says so.
MAX_SHARE_MAF_MISSING = 0.1


class EmptyAnalysisError(ValueError):
    """An Analysis of a genome-wide build has no admitted row."""


def require_associations(counts: Mapping[str, AdmissionCounts]) -> Mapping[str, AdmissionCounts]:
    """``counts`` as given, once every Analysis has an admitted row; every one that has none
    is named in one error, with why its rows were dropped. An Analysis that lost more than
    `MAX_SHARE_MAF_MISSING` of its rows for having no frequency is logged as a warning: the
    build stores it, and nothing in its associations says what is gone."""
    empty = [f"{key!r} ({_losses(held)})" for key, held in counts.items() if not held.admitted]
    if empty:
        raise EmptyAnalysisError(
            f"{len(empty)} Analysis/Analyses would be stored with no associations: "
            + "; ".join(empty)
            + ". Repair their sources or take them out of the manifest (#613)"
        )
    for analysis_id, held in counts.items():
        lost = held.dropped.get(Reason.MAF_MISSING, 0)
        if lost > MAX_SHARE_MAF_MISSING * held.examined:
            log.warning(
                "Analysis %r lost %s of %s rows (%.1f%%) for having no allele frequency, "
                "which its MAF threshold needs",
                analysis_id, f"{lost:,}", f"{held.examined:,}", 100 * lost / held.examined,
            )
    return counts


def _losses(held: AdmissionCounts) -> str:
    if not held.examined:
        return "its source gave no row"
    dropped = sorted(held.dropped.items(), key=lambda item: -item[1])
    reasons = ", ".join(f"{reason.value} {n:,}" for reason, n in dropped if n)
    return f"{held.examined:,} rows examined, dropped as {reasons}"
