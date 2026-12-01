"""`alid_record`: the 0.3 series' record narrowed, a 0.4.0 one refused (#517).

ogquery types a Store Variant Table row by either series; the engine's 0.3 code reads an
ALID, which a 0.4.0 row does not have, so it is refused rather than read as one.
"""

from __future__ import annotations

import pytest
from ogquery.variant_axis import CpraVariantRecord, VariantRecord

from opengwasdb.variants.axis import NotAnAlidRecord, alid_record


def test_a_0_3_record_passes_and_a_0_4_record_is_refused() -> None:
    record = VariantRecord(7, "1:9:A:G", "1", 9, "A", "G", None)
    assert alid_record(record) is record
    cpra = CpraVariantRecord(7, "1", 9, "G", "A", "1:9:G:A", None)
    with pytest.raises(NotAnAlidRecord, match="variant 7 is a CpraVariantRecord"):
        alid_record(cpra)
