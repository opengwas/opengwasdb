"""`benchmarks/measure_hybrid_component_split.py`'s retained-count aggregate (#522 fix round
2, 8): an INFO count that is unknown (null, as a splice's reconstructed record holds, spec
§2c) makes the aggregate unknown, never a sum of the known counts set against every row."""

from __future__ import annotations

from benchmarks.measure_hybrid_component_split import retained_summary


def test_known_counts_sum() -> None:
    assert retained_summary({"a": 10, "b": 5}, ["a", "b"], stored=12) == (15, 3)


def test_an_unknown_count_makes_the_aggregate_unknown() -> None:
    assert retained_summary({"a": 10, "b": None}, ["a", "b"], stored=12) == (None, None)


def test_an_analysis_with_no_record_is_unknown_too() -> None:
    assert retained_summary({"a": 10}, ["a", "b"], stored=12) == (None, None)
