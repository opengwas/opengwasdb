"""The build-cost harness fails loudly rather than record a wrong number (#249).

The harness runs hours-long builds and reads each one's wall time and peak RSS
from `time -v`; output without those numbers is refused rather than read as zero.
"""

from __future__ import annotations

import pytest

from benchmarks.measure_build_cost import parse_time_v


def test_parse_time_v_fails_loudly_without_the_numbers() -> None:
    with pytest.raises(ValueError, match="did not report"):
        parse_time_v("opengwasdb: everything worked\n")
