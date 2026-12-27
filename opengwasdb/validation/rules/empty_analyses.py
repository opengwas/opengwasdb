"""Every Analysis of a genome-wide Dense or Hybrid release holds an observed association (#613).

An empty one answers every query as a study with no associations would. A build refuses to
write one (`admission.empty`); this holds a Store that came another way -- an earlier
build, or an Increment spliced in -- to the same. A Hybrid's Analysis is counted over the
Dense Component and the Overflow, and imputed cells do not count: they are the panel's.

A fold over the association scan, so it reads nothing of its own. A Ragged release is not
judged: a molecular trait can have no row that passes its filters.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from opengwasdb.store_reader.enums import AssociationCoverage, PrimaryStorageLayout
from opengwasdb.validation.rule import Kind, Rule, Target
from opengwasdb.validation.rules.associations import VALUES_AFTER
from opengwasdb.validation.rules.release import FoldByFormat
from opengwasdb.validation.rules.z_plausibility import analysis_ids, release_total
from opengwasdb.validation.scans import ASSOCIATIONS, Block

__all__ = ["RULE", "RULES"]

RULE = "associations.every_analysis"
_WAITING = "every_analysis/first_component"


def _judged(target: Target) -> bool:
    release = target.outer_release()
    return (
        release.layout is not PrimaryStorageLayout.RAGGED
        and target.store.manifest.association_coverage is AssociationCoverage.GWAS
    )


def _measure(_target: Target, block: Block) -> np.ndarray:
    return block.per_analysis(block.observed)[np.newaxis]


def _judge(target: Target, counts: np.ndarray) -> Iterator[str]:
    summed = release_total(target, np.asarray(counts).reshape(1, -1), _WAITING)
    if summed is None:
        return
    label, total = summed
    empty = np.flatnonzero(total[0] == 0).tolist()
    if not empty:
        return
    ids = analysis_ids(target)
    named = ", ".join(repr(ids.get(index, f"analysis_index {index}")) for index in empty)
    yield (
        f"{len(empty)} Analysis/Analyses in {label} hold no observed association: {named}. "
        "A query reads each as a study with no associations; its source lost every row on "
        "the way in. Take it out, or repair its source and add it again (#613)"
    )


RULES: tuple[Rule, ...] = (
    FoldByFormat(
        name=RULE,
        deviation_lowers=True,
        kinds=Kind.GRID | Kind.CSR,
        after=VALUES_AFTER,
        when=_judged,
        scan=ASSOCIATIONS,
        zero=np.zeros((1, 1), dtype=np.int64),
        measure=_measure,
        judge=_judge,
    ),
)
