"""One Analysis read, routed and admitted: the step every routed build shares.

`build-dense-vcf`'s Pass 2 (`build_vcf._route_and_spill`) and `repair-sample-sizes`
(`store.sample_size_repair`, #588) read one Analysis's source through its Source Reader,
its Admission gate judging each batch before the route table matches it, and the gate
counting what the reader and the table left out. The repair must find the row the build
stored at each cell, so it reads, routes and admits exactly as the build did, through
these two functions rather than a copy of them. `build-hybrid`'s `_routed_column` is the
same step (opengwas/opengwasdb#588's report names the cut).
"""

from __future__ import annotations

from opengwasdb.admission import Gate
from opengwasdb.readers.interface import SourceReader, StreamTally
from opengwasdb.readers.registry import SourceSpec, open_source
from opengwasdb.variants.routing import RoutedColumn, RouteTable


def open_analysis_reader(source: SourceSpec, gate: Gate, *, flags_unplaced: bool) -> SourceReader:
    """``source``'s reader as a routed build opens it: under its Analysis's
    imputation-score declaration, and, for a CPRA build (``flags_unplaced``), flagging the
    GWAS-SSF rows its harmoniser placed nowhere rather than dropping them (#542)."""
    return open_source(
        source,
        imputation_score_declaration=gate.rules.info.imputation_score_declaration,
        flag_unplaced=flags_unplaced,
    )


def route_analysis(table: RouteTable, reader: SourceReader, gate: Gate) -> RoutedColumn:
    """Read one Analysis once through ``table``, ``gate`` judging each batch before it is
    matched and counting what the reader and the table left out (#357, #540, #542)."""
    tally = StreamTally()
    routed = table.route_reader(
        reader, tally, admit=gate.admit, imputation_scores=gate.reads_imputation_scores
    )
    gate.streamed(tally)
    gate.reference_changed(routed.lift_reference_changed)
    gate.unplaced_rows(routed.hm_unplaced, routed.hm_unplaced_verified)
    return routed


__all__ = ["open_analysis_reader", "route_analysis"]
