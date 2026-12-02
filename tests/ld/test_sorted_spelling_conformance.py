"""The sorted spelling an LD Store's ALIDs use, held to ogld's committed answers (ADR 0089).

`tests/ld/data/identity/` holds the engine's answers at opengwasdb `1ab2b09`, before ADR 0079
made indels reference first, when every ALID was spelt sorted (the commit is on each file's
first line; the README there says how they were made). They are the independent source: no
expected value here comes from `opengwasdb.variants`. LD Stores keep that spelling until #462
(owner, 23 November 2026, on #456), so `opengwasdb.variants.sorted_spelling` must give every
answer they hold, and the engine's reference-first rule must differ from them only where the
two spellings differ.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import pytest

from opengwasdb.store_reader.identity import VariantNormalisationError
from opengwasdb.variants.sorted_spelling import (
    DuplicateRecord,
    resolve_sorted_reversed_indels,
    sorted_alid_locus,
    sorted_identity,
)

DATA = Path(__file__).resolve().parent / "data" / "identity"


def _rows(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(newline="") as handle:
        header = handle.readline()
        assert header.startswith("# opengwasdb 1ab2b09:"), "the fixture is pinned before ADR 0079"
        return list(csv.DictReader(handle, delimiter="\t"))


ORIENT = _rows("orient.tsv")
CANONICAL = {*map(str, range(1, 23)), "X", "Y", "MT"}


def _position(text: str) -> Any:
    return int(text) if text.lstrip("-").isdigit() else text


def test_the_sorted_identity_is_the_committed_one() -> None:
    for row in ORIENT:
        _holds_the_committed_identity(row)


def _holds_the_committed_identity(row: dict[str, str]) -> None:
    args = (row["chrom"], _position(row["position"]), row["ref"], row["alt"])
    if row["error"]:
        with pytest.raises(
            VariantNormalisationError, match=rf"\A{re.escape(row['error'])}\Z"
        ) as fault:
            sorted_identity(*args)
        assert getattr(fault.value, "reason", "") == row["reason"], args
        return
    o = sorted_identity(*args)
    assert o.alid == row["alid"]
    assert (o.a1, o.a2) == (row["a1"], row["a2"])
    assert o.a1_is_alt is (row["a1_is_alt"] == "true")
    assert o.alid == f"{o.chrom}:{o.position}:{o.a1}:{o.a2}"
    # A label the engine passes through (`chr 22`, `-1`, `HLA-A`) forms an ALID no reader finds.
    named = o.chrom in CANONICAL
    assert sorted_alid_locus(o.alid) == ((o.chrom, o.position) if named else None)


@pytest.mark.parametrize(
    "records",
    [
        [("22", 5, "TA", "T"), ("22", 5, "ta", "t")],
        [("22", 5, "T", "TA"), ("22", 5, "TA", "T"), ("22", 5, "TA", "T")],
        [("22", 5, "A", "G"), ("22", 5, "G", "A")],
    ],
    ids=["identical", "third-copy", "snv-pair"],
)
def test_two_records_no_split_gives_are_refused(records: list[tuple[str, int, str, str]]) -> None:
    with pytest.raises(DuplicateRecord) as fault:
        resolve_sorted_reversed_indels(records)
    assert fault.value.reason == "duplicate_record"
