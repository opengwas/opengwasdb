"""The Reference Completion profiler's artifact says what it measured (#309).

What would mislead is a split that does not account for the call it came from, a
cleanup that deletes what it did not make or leaves what it did, or an artifact
that names code it did not run. Each is checked against something measured
separately from the stages themselves.
"""

from __future__ import annotations

import pytest

from benchmarks.profile_reference_completion import (
    check_accounts_for_wall,
)


def test_accounted_time_must_match_the_calls_wall_time() -> None:
    check_accounts_for_wall(98.0, 100.0)
    with pytest.raises(RuntimeError, match="missing from the table"):
        check_accounts_for_wall(60.0, 100.0)
    with pytest.raises(RuntimeError, match="counted twice"):
        check_accounts_for_wall(140.0, 100.0)


