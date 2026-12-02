"""The OGS-00011 A/B driver must refuse vacuous or unequal evidence (#252).

`benchmarks/ogs00011_ab.py` publishes the committed A/B and identity artifacts.
Round 2 of #252's review found that it would happily write an artifact for a run
whose reads were all empty or whose two sides disagreed. A before/after count
mismatch must fail.
"""

from __future__ import annotations

import pytest

from benchmarks import ogs00011_ab

_HASH_A = "a" * 64


def _record(count: int, *, sha: str = _HASH_A, timed_out: bool = False) -> dict:
    return {"result_count": count, "sha256": sha, "timed_out": timed_out, "limit_s": 300.0}


def test_a_count_mismatch_between_the_sides_fails() -> None:
    with pytest.raises(SystemExit):
        ogs00011_ab._check_pair("phewas", _record(3_152), _record(3_153))


