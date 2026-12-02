"""Association Admission's rule set, through a counting gate (stores #175, #176).

Every builder and the resolver judge rows through one `Gate`, so these tests
exercise the rules at that seam: which rows a batch keeps, and the reason each
dropped row is counted under.
"""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.admission import (
    AdmissionCounts,
    AnalysisRules,
    Reason,
    SourceRows,
    counting_gate,
)
from opengwasdb.readers.interface import (
    ImputationScoreStatus,
)

USABLE = ImputationScoreStatus.USABLE


def test_a_collided_keys_rows_are_counted_by_whether_their_analysis_was_lifted():
    """#325: a lifted Analysis's row of a key a lift collision dropped is
    `lift_collision`; a GRCh38 one's that spells the key is `lift_ambiguous`. Which it is
    is never assumed. The other rows a gate counts outside a batch, #540's re-signed lifts
    and #542's checked hm 14-16 rows, are counted too, and never read back as 0."""
    keys, collided = ["1:501:A:G", "1:9:C:T"], {"1:501:A:G"}
    for lifted, reason in ((True, Reason.LIFT_COLLISION), (False, Reason.LIFT_AMBIGUOUS)):
        gate = counting_gate(AnalysisRules("A1"))
        gate.unplaced_off_axis(keys, (), collided, lifted=lifted)
        assert gate.counts.dropped == {reason: 1, Reason.OFF_AXIS: 1}
    with pytest.raises(ValueError, match="whether their Analysis was lifted"):
        counting_gate(AnalysisRules("A1")).unplaced_off_axis(keys, (), collided)

    # #540: rows kept at a lifted SNV whose REF was taken from GRCh38 are counted, not
    # dropped, and the count survives the record. #542: an hm 14-16 row whose raw
    # position checked out against dbSNP is counted kept; one that did not is examined
    # and dropped as hm_unplaced, and logged.
    gate = counting_gate(AnalysisRules("A1"))
    gate.reference_changed(2)
    gate.reference_changed(0)
    gate.unplaced_rows(["1:300:C:T"], 3)
    gate.unplaced_rows([], 0)
    counts = gate.counts
    assert (counts.examined, counts.admitted) == (1, 0)
    assert counts.lift_reference_changed == 2
    assert counts.hm_unplaced_verified == 3
    assert counts.dropped == {Reason.HM_UNPLACED: 1}
    assert gate.dropped == [("1:300:C:T", Reason.HM_UNPLACED)]
    assert AdmissionCounts.from_dict(counts.as_dict()) == counts
    # An earlier entry predates a kept count: it decodes as unrecorded, never as 0, and a
    # sum with it stays unrecorded (#540, #542).
    for kept in ("lift_reference_changed", "hm_unplaced_verified"):
        older = AdmissionCounts.from_dict(
            {key: n for key, n in counts.as_dict().items() if key != kept}
        )
        assert getattr(older, kept) is None
        assert getattr(older + counts, kept) is None
        assert getattr(counts + older, kept) is None


def test_a_batch_that_drops_a_logged_row_must_name_its_keys():
    rows = SourceRows(eaf=np.array([0.3]), se=np.array([0.0]))

    with pytest.raises(ValueError, match="names no source keys"):
        counting_gate(AnalysisRules("A1")).source_rows(rows)


def test_a_batch_whose_columns_disagree_in_length_is_refused():
    with pytest.raises(ValueError, match=r"\[2, 3\] row"):
        SourceRows(eaf=np.zeros(3), se=np.zeros(2))


@pytest.mark.parametrize(
    ("z", "se", "eaf", "imputed", "rule"),
    [
        ([1.0], [0.1], [1.0], None, "frequency outside"),
    ],
)
def test_require_admitted_refuses_each_broken_rule(z, se, eaf, imputed, rule):
    from opengwasdb.admission import NotAdmitted, require_admitted

    with pytest.raises(NotAdmitted, match=rf"codec: .*{rule}"):
        require_admitted(
            np.array(z),
            np.array(se),
            eaf=None if eaf is None else np.array(eaf),
            imputed=None if imputed is None else np.array(imputed, dtype=np.uint8),
            where="codec",
        )


def test_the_retired_reversed_indel_reason_keeps_its_place():
    """A reason's code is its position, and records name it (#316):
    `duplicate_reversed_indel`, which no rule gives since an indel's ALID spells
    its reference first (ADR 0079), keeps its member between the two duplicate
    reasons."""
    order = [reason.value for reason in Reason]
    first = order.index("duplicate_collapsed")
    assert order[first : first + 3] == [
        "duplicate_collapsed", "duplicate_reversed_indel", "duplicate_conflicting"
    ]


#: The five reasons `admission/17` adds (spec §4.0, §21.5), in their positions.
CPRA_REASONS = [
    "ref_mismatch",
    "allele_not_reference",
    "indel_reference_mismatch",
    "lift_reference_mismatch",
    "contig_not_primary",
]


def test_admission_17_appends_the_cpra_reasons_after_past_contig_end():
    """A reason's code is its position (#316), so the 0.4.0 reasons are appended, in
    spec §4.0's order, each logged by source key. The rule set is `admission/18`: the
    same reasons as `admission/17`, but a lifted SNV whose GRCh38 REF is its other allele
    is admitted and counted `lift_reference_changed` (#540, ADR 0072)."""
    from opengwasdb.admission import rules
    from opengwasdb.admission.record import ADMISSION_RULES
    from opengwasdb.variants import cpra

    order = [reason.value for reason in Reason]
    assert order[-7:-1] == ["past_contig_end", *CPRA_REASONS]
    assert {Reason(value) for value in CPRA_REASONS} <= rules.LOGGED
    assert ADMISSION_RULES == "admission/18"
    # The owner names the reasons by the same strings.
    assert [
        cpra.REF_MISMATCH, cpra.ALLELE_NOT_REFERENCE, cpra.INDEL_REFERENCE_MISMATCH,
        cpra.LIFT_REFERENCE_MISMATCH, cpra.CONTIG_NOT_PRIMARY,
    ] == CPRA_REASONS


def test_admission_18_appends_lift_rsid_disagrees_and_admission_17_lacks_it():
    """#543: `lift_rsid_disagrees` is appended last (a reason's code is its position), logged
    by source key, and named by `cpra` as the owner does. `admission/18` counts it;
    `admission/17`, every reason but it, so a release of either is read by its own set."""
    from opengwasdb.admission import rules
    from opengwasdb.admission.record import RULE_SET_REASONS
    from opengwasdb.variants import cpra

    assert [reason.value for reason in Reason][-1] == "lift_rsid_disagrees"
    assert cpra.LIFT_RSID_DISAGREES == "lift_rsid_disagrees"
    assert Reason("lift_rsid_disagrees") in rules.LOGGED
    assert {r.value for r in RULE_SET_REASONS["admission/18"]} == {r.value for r in Reason}
    assert {r.value for r in RULE_SET_REASONS["admission/17"]} == (
        {r.value for r in Reason} - {"lift_rsid_disagrees"}
    )


