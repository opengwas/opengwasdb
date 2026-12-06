"""Dense Pass 2: the integer key join (#316) and a reader's association batches (#318).

A Routing Key becomes one ``uint64``: its chromosome, its position, and its
alleles -- exactly, for a one-base SNV, or by a hash of the whole key for
anything else. A hash only narrows the search: a row whose key is hashed is
matched only where its whole Routing Key equals the table's, so two keys a
hash sends to one integer can never trade rows.

A reader may offer `stream_association_batches`, its associations as columns.
Pass 2 then routes those columns, and reads any other reader one association
at a time, as before. Whichever it reads, an Analysis's routed column and its
Admission record are the same.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import numpy as np
import pytest

from opengwasdb.admission import AnalysisRules
from opengwasdb.admission.gate import counting_gate
from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.fake import FakeReader
from opengwasdb.readers.interface import (
    AssociationBatch,
    ImputationScoreStatus,
    ReaderAssociation,
    StreamTally,
)
from opengwasdb.variants.routing import RoutedColumn, RouteTable
from opengwasdb.variants.routing import keys as routing_keys
from opengwasdb.variants.routing.keys import (
    MAX_CHROMOSOMES,
    IntegerKeyCodec,
    raw_site_key,
    routing_key,
    split_raw_site_key,
)

SD = StoredEffectScale.SD


def _association(
    position: int, ref: str, alt: str, z: float, se: float, eaf: float | None = None
) -> ReaderAssociation:
    return ReaderAssociation("1", position, ref, alt, z, se, SD, eaf)


#: One Analysis's associations, meeting every case routing and Admission
#: decide: placed rows, a row off the axis, two agreeing rows (collapsed),
#: two disagreeing ones (dropped), a lower-case spelling, an unusable SE, an
#: effect the source does not report, and a frequency it does not report.
ASSOCIATIONS = [
    _association(100, "A", "G", 2.0, 0.5, 0.2),
    _association(200, "C", "T", -1.5, 0.25, 0.4),
    _association(250, "A", "C", 0.5, 0.1, 0.3),  # on no axis
    _association(300, "G", "A", 1.0, 0.2, 0.6),
    _association(300, "G", "A", 1.0, 0.2, 0.6),  # agrees: collapsed
    _association(400, "T", "G", 3.0, 0.1, 0.5),
    _association(400, "T", "G", -3.0, 0.1, 0.5),  # disagrees: both dropped
    _association(500, "g", "c", 0.7, 0.3),  # lower case, no frequency
    _association(600, "A", "T", 1.1, math.nan, 0.1),  # se unusable
    _association(700, "C", "A", math.nan, 0.4, 0.2),  # effect missing
    _association(800, "AT", "A", -0.25, 0.05, 0.05),  # a deletion
]

#: The sites the table places: every association's but the one at 250.
SITES = {
    ("1", 100, "A", "G"): "1:100:A:G",
    ("1", 200, "C", "T"): "1:200:C:T",
    ("1", 300, "G", "A"): "1:300:A:G",
    ("1", 400, "T", "G"): "1:400:G:T",
    ("1", 500, "G", "C"): "1:500:C:G",
    ("1", 600, "A", "T"): "1:600:A:T",
    ("1", 700, "C", "A"): "1:700:A:C",
    ("1", 800, "AT", "A"): "1:800:AT:A",
}


def _table() -> RouteTable:
    alids = sorted(set(SITES.values()))
    return RouteTable.build(SITES, (), [alids], keep_unmatched=True)


def _batch(rows: Sequence[ReaderAssociation]) -> AssociationBatch:
    """Built here, not by the code under test, so the two cannot share a defect."""
    return AssociationBatch(
        chromosome=np.array([a.chromosome for a in rows], dtype=object),
        position=np.array([a.position for a in rows], dtype=np.int64),
        ref=np.array([a.ref for a in rows], dtype=object),
        alt=np.array([a.alt for a in rows], dtype=object),
        z=np.array([a.z for a in rows], dtype=np.float64),
        se=np.array([a.se for a in rows], dtype=np.float64),
        eaf=np.array([math.nan if a.eaf is None else a.eaf for a in rows], dtype=np.float64),
        imputation_score=np.full(len(rows), math.nan),
        imputation_status=np.full(len(rows), ImputationScoreStatus.UNDECLARED, dtype=object),
    )


class BatchedFake(FakeReader):
    """A fake that offers its associations in batches of ``batch_rows``, and
    refuses to be read one association at a time."""

    def __init__(self, associations: Sequence[ReaderAssociation], batch_rows: int) -> None:
        super().__init__(associations)
        self._rows = list(associations)
        self._batch_rows = batch_rows

    def stream_associations(self, tally: StreamTally | None = None) -> Iterator[ReaderAssociation]:
        raise AssertionError("a reader that offers batches was read one association at a time")

    def stream_association_batches(
        self, tally: StreamTally | None = None
    ) -> Iterator[AssociationBatch]:
        for start in range(0, len(self._rows), self._batch_rows):
            yield _batch(self._rows[start : start + self._batch_rows])


def _bits(values: np.ndarray) -> list[int]:
    return np.asarray(values, dtype=np.float32).view(np.uint32).tolist()


def _routed(column: RoutedColumn) -> dict[str, object]:
    """Everything a routed column says, floats by their bits."""
    placed, unmatched = column.placed[0], column.unmatched
    return {
        "index": placed.index.tolist(),
        "z": _bits(placed.z), "se": _bits(placed.se), "eaf": _bits(placed.eaf),
        "conflicting": placed.conflicting.tolist(),
        "dropped": placed.dropped.tolist(),
        "collapsed": placed.collapsed,
        "unmatched": list(unmatched.keys),
        "unmatched_z": _bits(unmatched.z),
        "unmatched_conflicting": list(unmatched.conflicting),
        "n_unmatched": column.n_unmatched,
    }


def _per_row() -> tuple[dict[str, object], object, list[object]]:
    gate = counting_gate(AnalysisRules("a"))
    column = _table().route_column(iter(ASSOCIATIONS), admit=gate.admit)
    return _routed(column), gate.counts, gate.dropped


def test_a_reader_offering_batches_is_routed_from_them() -> None:
    """However the reader blocks its rows, the column and the Admission are the
    ones its associations give one at a time."""
    expected = _per_row()
    # Fixture first: the associations meet every case routing and Admission decide.
    routed, counts, _dropped = expected
    assert routed["collapsed"] == 1 and len(routed["conflicting"]) == 1
    assert routed["unmatched"] == ["1:250:A:C"]
    assert {reason.value for reason in counts.dropped} >= {"se_unusable", "effect_missing"}
    assert any(a.eaf is None for a in ASSOCIATIONS)
    assert any(a.ref.islower() for a in ASSOCIATIONS)

    for batch_rows in (3, len(ASSOCIATIONS)):
        reader = BatchedFake(ASSOCIATIONS, batch_rows)
        gate = counting_gate(AnalysisRules("a"))
        column = _table().route_reader(reader, StreamTally(), admit=gate.admit)
        assert (_routed(column), gate.counts, gate.dropped) == expected, batch_rows


# ── the integer key join ─────────────────────────────────────────────────────


def _every_key_collides(key: bytes) -> int:
    return 0


#: Indels at one position, and one an association names that no source did.
_INDELS = [("1", 100, "A", "AT"), ("1", 100, "AT", "A"), ("1", 100, "A", "ATT"),
           ("1", 100, "ATTT", "A"), ("1", 100, "a", "ac")]
_ABSENT = ("1", 100, "A", "AG")


def _site_association(site: tuple[str, int, str, str], z: float) -> ReaderAssociation:
    chrom, pos, ref, alt = site
    return ReaderAssociation(
        chrom, pos, ref, alt, z, 0.1, StoredEffectScale.SD
    )


def _encoded(sites: list[tuple[str, int, str, str]], chromosomes: list[str]):
    """``sites``' integer keys, under the hash a table built now would use."""
    codec = IntegerKeyCodec(chromosomes, routing_keys.key_hash)
    return codec.encode(*map(list, zip(*sites, strict=True)))


def test_keys_a_hash_sends_to_one_integer_each_reach_their_own_row(monkeypatch):
    monkeypatch.setattr(routing_keys, "key_hash", _every_key_collides)
    alids = [f"1:100:{ref.upper()}:{alt.upper()}" for _, _, ref, alt in _INDELS]
    table = RouteTable.build(
        dict(zip(_INDELS, alids, strict=True)), (), [alids], keep_unmatched=True
    )
    queried = [*_INDELS, _ABSENT]
    encoded = _encoded(queried, ["1"])
    # Fixture first: every query, the absent one too, shares one integer key.
    assert len(set(encoded.values.tolist())) == 1
    assert encoded.hashed.tolist() == list(range(len(queried)))

    column = table.route_column(
        [_site_association(site, float(i)) for i, site in enumerate(reversed(queried))]
    )
    placed = column.placed[0]
    by_index = dict(zip(placed.index.tolist(), placed.z.tolist(), strict=True))
    n = len(queried)
    assert by_index == {i: float(n - 1 - i) for i in range(len(_INDELS))}
    assert column.unmatched.keys == [routing_key(_ABSENT)]


# ── the integer key's limits ─────────────────────────────────────────────────


def test_a_table_codes_at_most_max_chromosomes_labels():
    """A chromosome code is 16 bits: one label more than they hold is
    refused, never wrapped onto another chromosome's code."""
    labels = [f"contig{i}" for i in range(MAX_CHROMOSOMES + 1)]
    IntegerKeyCodec(labels[:-1], routing_keys.key_hash)
    with pytest.raises(ValueError, match=f"names {MAX_CHROMOSOMES + 1} chromosomes"):
        IntegerKeyCodec(labels, routing_keys.key_hash)



def test_a_key_splits_back_to_its_site_whatever_its_contig_is_named():
    """`split_raw_site_key` is `raw_site_key` undone, on a Routing Key too. An allele never
    holds a colon, but a contig name may (GRCh38's `HLA-A*01:01:01:01`): the key is split
    from the right, never refused or misread for it (#554)."""
    sites = [("1", 4, "c", "t"), ("HLA-A*01:01:01:01", 12, "A", "G")]
    assert [split_raw_site_key(raw_site_key(site)) for site in sites] == sites
    assert split_raw_site_key(routing_key(sites[0])) == ("1", 4, "C", "T")

def test_a_position_the_field_cannot_hold_is_hashed_and_matched_on_the_full_key():
    """A position is 30 bits. One past them is hashed and confirmed, so it
    reaches its own row and no other: written into the field, 2^30 + 1 on
    chromosome 1 would carry into the chromosome bits and read as 2:1."""
    big, edge = ("1", 2**30, "A", "G"), ("1", 2**30 - 1, "A", "G")
    absent, other = ("1", 2**30 + 1, "A", "G"), ("2", 1, "A", "G")
    sites = {big: "1:1073741824:A:G", edge: "1:1073741823:A:G", other: "2:1:A:G"}
    alids = list(sites.values())
    table = RouteTable.build(sites, (), [alids], keep_unmatched=True)
    queried = [big, edge, absent, other]
    # Fixture first: the two positions past the field are hashed, the edge is exact.
    assert _encoded(queried, ["1", "2"]).hashed.tolist() == [0, 2]

    column = table.route_column(
        [_site_association(site, float(i)) for i, site in enumerate(queried)]
    )

    placed = column.placed[0]
    assert dict(zip(placed.index.tolist(), placed.z.tolist(), strict=True)) == {
        0: 0.0, 1: 1.0, 2: 3.0
    }
    assert column.unmatched.keys == [routing_key(absent)]
