"""Routing to CPRAs, signed for ALT (#517; spec §4.0 "Once per site", §5).

`route_variants(..., cpra=...)` settles every placed site to its CPRA and carries, on
each routing entry, the flip that signs its rows for ALT. Every expected value below is
worked by hand: a reader signs its rows for the source-assembly A1 (the pair sorted),
so the stored z is the source's z for its effect allele, negated exactly when that
allele is the CPRA's REF.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from liftover_fixtures import write_two_strand_chain
from ogquery.genome import ByteGenome, write_byte_genome

from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.fake import FakeReader
from opengwasdb.readers.interface import ReaderAssociation
from opengwasdb.readers.orientation import flipped_for_alt, routed_swap
from opengwasdb.readers.registry import SourceSpec
from opengwasdb.variants.routing import LiftedUnion, route_variants
from opengwasdb.variants.routing.cpra import CpraSettlement

#: Contig 1 by 1-based position: 4 is C, 9 is G, 13 is C.
CONTIG_1 = "GATCAAAAGTCACACAGGTTACGTACGT"
#: Contig 2 is the two-strand chain's reverse chain: hg19 chr2:p lifts to 1,000,001 - p,
#: complemented. GRCh38 carries `A` at 999,001 (hg19 1,000), 998,001 (hg19 2,000) and
#: 997,001 (hg19 3,000); every other base is `C`.
CONTIG_2_LENGTH = 1_000_000
LIFTED_BASES = {999_001: "A", 998_001: "A", 997_001: "A"}

_SOURCES: dict[str, FakeReader] = {}


@pytest.fixture
def genome(tmp_path: Path) -> Iterator[ByteGenome]:
    contig_2 = bytearray(b"C" * CONTIG_2_LENGTH)
    for position, base in LIFTED_BASES.items():
        contig_2[position - 1] = ord(base)
    path = tmp_path / "g.bytes"
    write_byte_genome(
        path, [("1", [CONTIG_1]), ("2", [bytes(contig_2)])], assembly="GRCh38", provenance={}
    )
    with ByteGenome.open(path) as held:
        assert held.fetch("1", 8, 9) == "G" and held.fetch("1", 3, 4) == "C"
        assert [held.fetch("2", p - 1, p) for p in LIFTED_BASES] == ["A", "A", "A"]
        yield held


def _association(
    chrom: str, pos: int, other: str, effect: str, z_effect: float, eaf_effect: float
) -> ReaderAssociation:
    """A row as a reader yields it: signed for the source-assembly A1, the lesser allele."""
    flipped = effect > other
    z, eaf = (-z_effect, 1 - eaf_effect) if flipped else (z_effect, eaf_effect)
    return ReaderAssociation(chrom, pos, other, effect, z, 0.1, StoredEffectScale.SD, eaf=eaf)


def _source(name: str, assembly: str, rows: list[ReaderAssociation]) -> SourceSpec:
    _SOURCES[name] = FakeReader(rows)
    return SourceSpec(name, name, "fake", assembly, StoredEffectScale.SD)


def _stored(axis, table, rows: list[ReaderAssociation]) -> dict[str, tuple[float, float]]:
    """Each routed row's stored (z, eaf), by the CPRA it reached."""
    placed = table.route_column(rows).placed[0]
    return {
        axis[i]: (round(float(z), 6), round(float(e), 6))
        for i, z, e in zip(placed.index.tolist(), placed.z, placed.eaf, strict=True)
    }


def test_the_flip_rule_is_the_effect_allele_being_ref() -> None:
    assert flipped_for_alt(effect_is_alt=False) and not flipped_for_alt(effect_is_alt=True)
    # A reader's flip and the site's compose: twice is none.
    assert [routed_swap(r, a) for r in (False, True) for a in (False, True)] == [
        True, False, False, True,
    ]


def test_each_row_is_stored_signed_for_alt(genome: ByteGenome, tmp_path: Path) -> None:
    native = [
        # 1:9 is G. Effect G is REF: stored for A, the source's z negated.
        _association("1", 9, "A", "G", 2.0, 0.3),
        # 1:4 is C. Effect T is ALT: stored as the source has it.
        _association("1", 4, "C", "T", 1.5, 0.2),
        # 1:13 is C, neither allele: dropped as allele_not_reference.
        _association("1", 13, "A", "G", 1.0, 0.5),
    ]
    reverse = [
        # hg19 2:1000 lifts to 999,001 on the reverse strand: C/T reads G/A, and GRCh38
        # carries A there. Effect T reads A, which is REF: stored for G, negated.
        _association("2", 1000, "C", "T", 2.0, 0.3),
    ]
    reverse_alt = [
        # hg19 2:2000 lifts to 998,001: T/C reads A/G, GRCh38 A. Effect C reads G, which
        # is ALT: stored as the source has it. (The 0.3 lift's own swap would have
        # negated it, for the lifted ALID's A1, A.)
        _association("2", 2000, "T", "C", 2.0, 0.3),
        # hg19 2:3000 declares C its REF, which reads G at 997,001, where GRCh38 has A.
        _association("2", 3000, "C", "T", 1.0, 0.5),
    ]
    sources = [
        _source("native", "hg38", native),
        _source("reverse", "hg19", reverse),
        _source("reverse_alt", "hg19", reverse_alt),
    ]
    chain = write_two_strand_chain(tmp_path / "strands.chain")
    routing = route_variants(
        sources,
        LiftedUnion(chain_file=chain),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, declares_reference=lambda key: key[1] == 3000),
    )
    assert routing.alids == ["1:4:C:T", "1:9:G:A", "2:998001:A:G", "2:999001:A:G"]
    assert routing.lifted_away == {
        "1:13:A:G": "allele_not_reference",
        "2:3000:C:T": "lift_reference_mismatch",
    }
    axis = routing.alids
    table = routing.table([axis])
    assert _stored(axis, table, native) == {"1:9:G:A": (-2.0, 0.7), "1:4:C:T": (1.5, 0.2)}
    assert _stored(axis, table, reverse) == {"2:999001:A:G": (-2.0, 0.7)}
    assert _stored(axis, table, reverse_alt) == {"2:998001:A:G": (2.0, 0.3)}


def test_a_cpra_routing_refuses_a_variant_reference(genome: ByteGenome) -> None:
    from opengwasdb.variants.reference import VariantReference
    from opengwasdb.variants.routing import FromReference

    reference = VariantReference(
        ["1:9:A:G"], {("1", 9, "A", "G"): "1:9:A:G"}, {}, explicit_source_keys=True,
        reoriented=frozenset(),
    )
    with pytest.raises(ValueError, match="version-2 reference"):
        route_variants(
            [], FromReference(reference),
            cpra=CpraSettlement(genome, declares_reference=lambda key: False),
        )


def test_without_a_genome_the_routing_is_the_0_3_one(tmp_path: Path) -> None:
    rows = [_association("1", 9, "A", "G", 2.0, 0.3)]
    routing = route_variants(
        [_source("native", "hg38", rows)], LiftedUnion(),
        readers=lambda spec: _SOURCES[spec.path],
    )
    assert routing.alids == ["1:9:A:G"]
    assert _stored(routing.alids, routing.table([routing.alids]), rows) == {
        "1:9:A:G": (-2.0, 0.7)
    }


def test_the_source_order_rule_is_the_alids() -> None:
    """`_source_ref_is_a1` restates `ref_is_a1` without its call, for Pass 1's millions
    of sites: held to it here on every shape a reader yields."""
    from opengwasdb.variants.normalise import ref_is_a1
    from opengwasdb.variants.routing.cpra import _source_ref_is_a1

    pairs = [("A", "G"), ("G", "A"), ("a", "G"), ("CA", "C"), ("C", "CA"), ("TC", "CC"),
             ("CC", "TC")]
    for ref, alt in pairs:
        assert _source_ref_is_a1(("1", 1, ref, alt)) == ref_is_a1(ref, alt), (ref, alt)


def test_a_lifted_indel_is_placed_by_its_span_and_signed_for_alt(
    genome: ByteGenome, tmp_path: Path
) -> None:
    """hg19 chr2 lifts in reverse onto contig 2, which is `C` around 995,000, so hg19's
    chr2 there is `G`. A declared GG>G at 5,000 reads CC>C at 995,000, re-anchored on
    994,999 and left-shifted through the run of C to the contig's start: 2:1:CC:C. Its
    effect allele, the deletion, is ALT, so the source's z stands. A declared AG>A at
    6,000 reads CT>T, which GRCh38 does not carry."""
    rows = [
        # A reader signs an indel for its REF (the 0.3 A1): z and eaf negated.
        ReaderAssociation("2", 5000, "GG", "G", -2.0, 0.1, StoredEffectScale.SD, eaf=0.7),
        ReaderAssociation("2", 6000, "AG", "A", -1.0, 0.1, StoredEffectScale.SD, eaf=0.5),
    ]
    chain = write_two_strand_chain(tmp_path / "strands.chain")
    routing = route_variants(
        [_source("indels", "hg19", rows)],
        LiftedUnion(chain_file=chain),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, declares_reference=lambda key: True),
    )
    assert routing.alids == ["2:1:CC:C"]
    assert routing.lifted_away == {"2:6000:AG:A": "lift_reference_mismatch"}
    axis = routing.alids
    assert _stored(axis, routing.table([axis]), rows) == {"2:1:CC:C": (2.0, 0.3)}


def test_without_a_genome_a_lifted_indel_is_still_refused(tmp_path: Path) -> None:
    from opengwasdb.build.liftover import IndelLiftRefused

    rows = [ReaderAssociation("2", 5000, "GG", "G", -2.0, 0.1, StoredEffectScale.SD)]
    with pytest.raises(IndelLiftRefused):
        route_variants(
            [_source("indels", "hg19", rows)],
            LiftedUnion(chain_file=write_two_strand_chain(tmp_path / "strands.chain")),
            readers=lambda spec: _SOURCES[spec.path],
        )
