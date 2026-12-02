"""Association Admission's rule set, through a counting gate (stores #175, #176).

Every builder and the resolver judge rows through one `Gate`, so these tests
exercise the rules at that seam: which rows a batch keeps, and the reason each
dropped row is counted under.
"""

from __future__ import annotations

import numpy as np
import pytest

from opengwasdb.admission import (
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
    is never assumed."""
    keys, collided = ["1:501:A:G", "1:9:C:T"], {"1:501:A:G"}
    for lifted, reason in ((True, Reason.LIFT_COLLISION), (False, Reason.LIFT_AMBIGUOUS)):
        gate = counting_gate(AnalysisRules("A1"))
        gate.unplaced_off_axis(keys, (), collided, lifted=lifted)
        assert gate.counts.dropped == {reason: 1, Reason.OFF_AXIS: 1}
    with pytest.raises(ValueError, match="whether their Analysis was lifted"):
        counting_gate(AnalysisRules("A1")).unplaced_off_axis(keys, (), collided)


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
    spec §4.0's order, each logged by source key, and the rule set is `admission/17`."""
    from opengwasdb.admission import rules
    from opengwasdb.admission.record import ADMISSION_RULES
    from opengwasdb.variants import cpra

    order = [reason.value for reason in Reason]
    assert order[-6:] == ["past_contig_end", *CPRA_REASONS]
    assert {Reason(value) for value in CPRA_REASONS} <= rules.LOGGED
    assert ADMISSION_RULES == "admission/17"
    # The owner names the reasons by the same strings.
    assert [
        cpra.REF_MISMATCH, cpra.ALLELE_NOT_REFERENCE, cpra.INDEL_REFERENCE_MISMATCH,
        cpra.LIFT_REFERENCE_MISMATCH, cpra.CONTIG_NOT_PRIMARY,
    ] == CPRA_REASONS


