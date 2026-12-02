"""Routing to CPRAs, signed for ALT (#517; spec §4.0 "Once per site", §5).

`route_variants(..., cpra=...)` settles every placed site to its CPRA and carries, on
each routing entry, the flip that signs its rows for ALT. Every expected value below is
worked by hand: a reader signs its rows for the source-assembly A1 (the pair sorted),
so the stored z is the source's z for its effect allele, negated exactly when that
allele is the CPRA's REF.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from liftover_fixtures import write_two_strand_chain
from ogquery.genome import ByteGenome, write_byte_genome

from opengwasdb.admission.gate import counting_gate
from opengwasdb.admission.rules import AnalysisRules, Reason
from opengwasdb.build.liftover import LiftoverFailureError
from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.fake import FakeReader
from opengwasdb.readers.interface import (
    AssociationBatch,
    ReaderAssociation,
    StreamTally,
    UndeclaredRows,
    batched,
)
from opengwasdb.readers.orientation import flipped_for_alt, routed_swap
from opengwasdb.readers.registry import SourceSpec
from opengwasdb.variants.cpra import CpraDrop, CpraVerdict, canonical_cpra
from opengwasdb.variants.normalise import ref_is_a1
from opengwasdb.variants.routing import LiftedUnion, route_variants
from opengwasdb.variants.routing.cpra import (
    ADMITS,
    DROPS,
    CpraSettlement,
    SettledSites,
    SiteDeclarations,
    UndeclaredSighting,
    declaration_verdicts,
    settle_placement,
    settle_rows,
)
from opengwasdb.variants.routing.keys import SourceKey, routing_key
from opengwasdb.variants.routing.lift_rsid import SiteRsids
from opengwasdb.variants.routing.table import RouteTable

#: Contig 1 by 1-based position: 4 is C, 9 is G, 13 is C.
CONTIG_1 = "GATCAAAAGTCACACAGGTTACGTACGT"
#: Contig 2 is the two-strand chain's reverse chain: hg19 chr2:p lifts to 1,000,001 - p,
#: complemented. GRCh38 carries `A` at 999,001 (hg19 1,000), 998,001 (hg19 2,000) and
#: 997,001 (hg19 3,000), `T` at 996,001 (hg19 4,000), 995,501 (hg19 4,500) and 1 (hg19
#: 1,000,000); every other base is `C`.
CONTIG_2_LENGTH = 1_000_000
LIFTED_BASES = {
    999_001: "A", 998_001: "A", 997_001: "A", 996_001: "T", 995_501: "T", 1: "T",
}
#: Contig 3 is the chain's forward chain, the identity: `C` but for `AAC` at 10,020-10,022.
CONTIG_3_REPEAT = {10_020: "A", 10_021: "A", 10_022: "C"}

_SOURCES: dict[str, FakeReader] = {}


@pytest.fixture
def genome(tmp_path: Path) -> Iterator[ByteGenome]:
    contig_2 = bytearray(b"C" * CONTIG_2_LENGTH)
    for position, base in LIFTED_BASES.items():
        contig_2[position - 1] = ord(base)
    contig_3 = bytearray(b"G" * CONTIG_2_LENGTH)
    for position, base in CONTIG_3_REPEAT.items():
        contig_3[position - 1] = ord(base)
    path = tmp_path / "g.bytes"
    write_byte_genome(
        path, [("1", [CONTIG_1]), ("2", [bytes(contig_2)]), ("3", [bytes(contig_3)])],
        assembly="GRCh38", provenance={},
    )
    with ByteGenome.open(path) as held:
        assert held.fetch("1", 8, 9) == "G" and held.fetch("1", 3, 4) == "C"
        assert [held.fetch("2", p - 1, p) for p in LIFTED_BASES] == list("AAATTT")
        assert held.fetch("3", 10_018, 10_023) == "GAACG"
        yield held


def _association(
    chrom: str, pos: int, other: str, effect: str, z_effect: float, eaf_effect: float
) -> ReaderAssociation:
    """A row as a reader yields it: signed for the source-assembly A1, the lesser allele."""
    flipped = effect > other
    z, eaf = (-z_effect, 1 - eaf_effect) if flipped else (z_effect, eaf_effect)
    return ReaderAssociation(chrom, pos, other, effect, z, 0.1, StoredEffectScale.SD, eaf=eaf)


def _source(
    name: str, assembly: str, rows: list[ReaderAssociation], *, declared: bool | None = True
) -> SourceSpec:
    """A fake source whose reader gives ``declared`` as its declaration of every row: a 0.4.0
    routing reads each row's own (#517), so a source of these tests says it."""
    _SOURCES[name] = FakeReader(rows, reference_declared=declared)
    return SourceSpec(name, name, "fake", assembly, StoredEffectScale.SD)


def _declared(
    rows: list[ReaderAssociation], *, declared: bool, into: SiteDeclarations | None = None
) -> SiteDeclarations:
    """Each row's site noted as a builder notes it in Pass 1: every row of a source that
    declares its `ref` the reference (``declared``), or of one that declares none."""
    into = SiteDeclarations() if into is None else into
    for row in rows:
        into.note((row.chromosome, row.position, row.ref, row.alt), declared=declared)
    return into


def _stored(axis, table, source: str) -> dict[str, tuple[float, float]]:
    """Each routed row of ``source`` stored (z, eaf), by the CPRA it reached; its reader
    says each row's declaration, as a build's Pass 2 reads it."""
    placed = table.route_reader(_SOURCES[source], StreamTally()).placed[0]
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
    ]
    reverse_declared = [
        # hg19 2:3000 declares C its REF, which reads G at 997,001, where GRCh38 has A:
        # its other allele, T, which reads A. Kept with REF taken from GRCh38 (#540):
        # effect T reads A, which is REF, so it is stored for G, negated and complemented.
        _association("2", 3000, "C", "T", 1.0, 0.2),
        # hg19 2:5000 declares A, which reads T at 995,001, where GRCh38 has C: neither
        # allele (T/A), so still lift_reference_mismatch.
        _association("2", 5000, "A", "T", 1.0, 0.4),
    ]
    sources = [
        _source("native", "hg38", native, declared=False),
        _source("reverse", "hg19", reverse, declared=False),
        _source("reverse_alt", "hg19", reverse_alt, declared=False),
        _source("reverse_declared", "hg19", reverse_declared),
    ]
    chain = write_two_strand_chain(tmp_path / "strands.chain")
    declarations = _declared(native + reverse + reverse_alt, declared=False)
    _declared(reverse_declared, declared=True, into=declarations)
    routing = route_variants(
        sources,
        LiftedUnion(chain_file=chain),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, declarations),
    )
    assert routing.cpras == [
        "1:4:C:T", "1:9:G:A", "2:997001:A:G", "2:998001:A:G", "2:999001:A:G",
    ]
    assert routing.lifted_away == {
        "1:13:A:G": "allele_not_reference",
        "2:5000:A:T": "lift_reference_mismatch",
    }
    axis = routing.cpras
    table = routing.table([axis])
    assert _stored(axis, table, "native") == {"1:9:G:A": (-2.0, 0.7), "1:4:C:T": (1.5, 0.2)}
    assert _stored(axis, table, "reverse") == {"2:999001:A:G": (-2.0, 0.7)}
    assert _stored(axis, table, "reverse_alt") == {"2:998001:A:G": (2.0, 0.3)}
    assert _stored(axis, table, "reverse_declared") == {"2:997001:A:G": (-1.0, 0.8)}
    # Its row is counted lift_reference_changed; no undeclared row ever is.
    changed = {
        name: table.route_reader(_SOURCES[name], StreamTally()).lift_reference_changed
        for name in ("native", "reverse", "reverse_alt", "reverse_declared")
    }
    assert changed == {"native": 0, "reverse": 0, "reverse_alt": 0, "reverse_declared": 1}


def test_a_cpra_routing_refuses_a_version_1_variant_reference(genome: ByteGenome) -> None:
    from opengwasdb.variants.reference import UnsupportedReferenceVersion, VariantReference
    from opengwasdb.variants.routing import FromReference

    reference = VariantReference(
        ["1:9:A:G"], {("1", 9, "A", "G"): "1:9:A:G"}, {}, explicit_source_keys=True,
        reoriented=frozenset(),
    )
    with pytest.raises(UnsupportedReferenceVersion, match="requires Variant Reference version 2"):
        route_variants(
            [], FromReference(reference),
            cpra=CpraSettlement(genome, SiteDeclarations()),
        )


def test_without_a_genome_the_routing_is_the_0_3_one(tmp_path: Path) -> None:
    rows = [_association("1", 9, "A", "G", 2.0, 0.3)]
    routing = route_variants(
        [_source("native", "hg38", rows)], LiftedUnion(),
        readers=lambda spec: _SOURCES[spec.path],
    )
    assert routing.alids == ["1:9:A:G"]
    assert _stored(routing.alids, routing.table([routing.alids]), "native") == {
        "1:9:A:G": (-2.0, 0.7)
    }


def test_a_lifted_indel_is_placed_by_its_span_and_signed_for_alt(
    genome: ByteGenome, tmp_path: Path
) -> None:
    """hg19 chr2 lifts in reverse onto contig 2, which is `C` around 995,000, so hg19's
    chr2 there is `G`. A declared GG>G at 5,000 reads CC>C at 995,000, re-anchored on
    994,999 and left-shifted through the run of C onto the contig's first base, T:
    2:1:TC:T. Its effect allele, the deletion, is ALT, so the source's z stands. A
    declared AG>A at 6,000 reads CT>T, which GRCh38 does not carry."""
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
        cpra=CpraSettlement(genome, _declared(rows, declared=True)),
    )
    assert routing.cpras == ["2:1:TC:T"]
    assert routing.lifted_away == {"2:6000:AG:A": "lift_reference_mismatch"}
    axis = routing.cpras
    assert _stored(axis, routing.table([axis]), "indels") == {"2:1:TC:T": (2.0, 0.3)}


def test_a_lifted_indel_its_projection_drops_keeps_the_reason(
    genome: ByteGenome, tmp_path: Path
) -> None:
    """Spec §4.0: a projection that fails is dropped with its reason, never admitted as
    projected. hg19 2:1,000,000 is the reverse chain's target base 1 (T): a declared A>AC
    there reads T>GT, which no base to its left can re-anchor, so it is
    `allele_not_reference`, not the CPRA 2:1:T:GT."""
    rows = [ReaderAssociation("2", 1_000_000, "A", "AC", 1.0, 0.1, StoredEffectScale.SD)]
    routing = route_variants(
        [_source("edge", "hg19", rows)],
        LiftedUnion(chain_file=write_two_strand_chain(tmp_path / "strands.chain")),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, _declared(rows, declared=True)),
    )
    assert routing.lifted_away == {"2:1000000:A:AC": "allele_not_reference"}
    assert routing.cpras == []


def test_without_a_genome_a_lifted_indel_is_still_refused(tmp_path: Path) -> None:
    from opengwasdb.build.liftover import IndelLiftRefused

    rows = [ReaderAssociation("2", 5000, "GG", "G", -2.0, 0.1, StoredEffectScale.SD)]
    with pytest.raises(IndelLiftRefused):
        route_variants(
            [_source("indels", "hg19", rows)],
            LiftedUnion(chain_file=write_two_strand_chain(tmp_path / "strands.chain")),
            readers=lambda spec: _SOURCES[spec.path],
        )


def test_each_entry_carries_whether_its_effect_allele_is_alt(
    genome: ByteGenome, tmp_path: Path
) -> None:
    """Spec §5: whether a site's effect allele is ALT rides on its routing entry, beside
    the flip Pass 2 applies (which composes it with the reader's own)."""
    rows = [
        _association("1", 9, "A", "G", 2.0, 0.3),  # effect G is 1:9's REF
        _association("1", 4, "C", "T", 1.5, 0.2),  # effect T is ALT at 1:4 (C)
    ]
    routing = route_variants(
        [_source("native", "hg38", rows, declared=False)], LiftedUnion(),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, _declared(rows, declared=False)),
    )
    table = routing.table([routing.cpras])
    # 1:9 A/G: the reader signed for A1 A, the effect is G (REF), stored for A (ALT):
    # the reader's flip is the one needed, so no swap. 1:4 C/T: the reader signed for C
    # (REF) though its effect T is ALT, so Pass 2 swaps it back.
    assert table.entry(("1", 9, "A", "G")) == (1, 0, False, False)
    assert table.entry(("1", 4, "C", "T")) == (0, 0, True, True)
    assert table.entry(("1", 5, "C", "T")) is None


def test_a_0_3_routing_carries_no_effect_is_alt_and_names_no_cpras(tmp_path: Path) -> None:
    rows = [_association("1", 9, "A", "G", 2.0, 0.3)]
    routing = route_variants(
        [_source("native", "hg38", rows)], LiftedUnion(),
        readers=lambda spec: _SOURCES[spec.path],
    )
    with pytest.raises(ValueError, match="read alids"):
        _ = routing.cpras
    with pytest.raises(ValueError, match="read reached_alids"):
        _ = routing.reached_cpras
    with pytest.raises(ValueError, match="read observed_alids"):
        _ = routing.observed_cpras
    assert routing.reached_alids == routing.observed_alids == {"1:9:A:G"}
    assert routing.table([routing.alids]).entry(("1", 9, "A", "G")) == (0, 0, False, None)


def test_a_cpra_routing_refuses_to_call_its_keys_alids(genome: ByteGenome) -> None:
    """Every name for the routing's keys says which kind they are: a CPRA routing's are
    `cpras`, `reached_cpras` and `observed_cpras`, and the 0.3 names refuse."""
    rows = [_association("1", 9, "A", "G", 2.0, 0.3)]
    routing = route_variants(
        [_source("native", "hg38", rows, declared=False)], LiftedUnion(),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, _declared(rows, declared=False)),
    )
    with pytest.raises(ValueError, match="read cpras"):
        _ = routing.alids
    with pytest.raises(ValueError, match="read reached_cpras"):
        _ = routing.reached_alids
    with pytest.raises(ValueError, match="read observed_cpras"):
        _ = routing.observed_alids
    # Undeclared, A/G at GRCh38's G forms 1:9:G:A.
    assert routing.reached_cpras == routing.observed_cpras == {"1:9:G:A"}


def test_every_reader_and_site_flip_on_the_reverse_route(
    genome: ByteGenome, tmp_path: Path
) -> None:
    """All four `routed_swap` cases on reverse-lifted SNVs, each worked by hand. A reader
    signs for the sorted A1 of the hg19 pair; the chain complements each allele."""
    rows = [
        # A1 C is the source's other allele: reader flipped. C/T reads G/A at 999,001
        # (A): effect T reads A, REF. (reader flipped, effect REF): stored for G, negated.
        _association("2", 1000, "C", "T", 2.0, 0.3),
        # T/C reads A/G at 998,001 (A); A1 C is the effect: not flipped; effect G is ALT.
        _association("2", 2000, "T", "C", 2.0, 0.3),
        # A/C reads T/G at 996,001 (T); A1 A is the other: flipped; effect G is ALT.
        _association("2", 4000, "A", "C", 2.0, 0.3),
        # G/A reads C/T at 995,501 (T); A1 A is the effect: not flipped; effect T is REF.
        _association("2", 4500, "G", "A", 2.0, 0.3),
    ]
    routing = route_variants(
        [_source("reverse", "hg19", rows, declared=False)],
        LiftedUnion(chain_file=write_two_strand_chain(tmp_path / "strands.chain")),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, _declared(rows, declared=False)),
    )
    axis = routing.cpras
    table = routing.table([axis])
    entries = [table.entry((r.chromosome, r.position, r.ref, r.alt)) for r in rows]
    reader_flipped = [r.ref < r.alt for r in rows]  # the reader's A1 is the other allele
    assert [(f, e.effect_is_alt) for f, e in zip(reader_flipped, entries, strict=True)] == [
        (True, False), (False, True), (True, True), (False, False),
    ]  # every case of routed_swap
    assert [e.swap for e in entries] == [False, False, True, True]
    assert _stored(axis, table, "reverse") == {
        "2:999001:A:G": (-2.0, 0.7),  # effect REF: negated
        "2:998001:A:G": (2.0, 0.3),  # effect ALT: as the source has it
        "2:996001:T:G": (2.0, 0.3),  # effect ALT
        "2:995501:T:C": (-2.0, 0.7),  # effect REF
    }


def test_two_spellings_of_one_lifted_indel_meet_at_one_cpra(
    genome: ByteGenome, tmp_path: Path
) -> None:
    """Spec §4.0: a lift collision is judged on the lift's placement, before
    normalisation. hg19 3:10020:AAC:AA and 3:10021:AC:A are placed apart by the forward
    chain (the identity), so they do not collide; both are the deletion of 10,022's C,
    3:10021:AC:A, and their rows meet there."""
    rows = [
        ReaderAssociation("3", 10_020, "AAC", "AA", -1.0, 0.1, StoredEffectScale.SD),
        ReaderAssociation("3", 10_021, "AC", "A", -1.0, 0.1, StoredEffectScale.SD),
    ]
    routing = route_variants(
        [_source("spellings", "hg19", rows)],
        LiftedUnion(chain_file=write_two_strand_chain(tmp_path / "strands.chain")),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, _declared(rows, declared=True)),
    )
    assert routing.lift_drops.sources == ()
    assert routing.lifted_away == {}
    assert routing.cpras == ["3:10021:AC:A"]
    table = routing.table([routing.cpras])
    assert [table.entry((r.chromosome, r.position, r.ref, r.alt)) for r in rows] == [
        (0, 0, True, True), (0, 0, True, True),
    ]


def _two_block_chain(path: Path) -> Path:
    """hg19 chr3 onto GRCh38 chr3, forward, in two blocks with a 10-base gap on both sides
    after source base 5,000: a span across 5,000-5,001 lies in no one block."""
    size = 1_000_000
    path.write_text(
        f"chain 1000 chr3 {size} + 0 {size} chr3 {size} + 0 {size} 1\n"
        f"5000 10 10\n{size - 5010}\n\n",
        encoding="utf-8",
    )
    return path


def test_an_indel_the_chain_places_nowhere_keeps_lift_unmapped(
    genome: ByteGenome, tmp_path: Path
) -> None:
    """Spec §4.1: a site the chain places nowhere is `lift_unmapped`. A span across two
    blocks is such a site, and keeps that reason through the routing rather than reaching
    Admission as `off_axis`; an SNV beside it lifts."""
    rows = [
        ReaderAssociation("3", 5_000, "GG", "G", -1.0, 0.1, StoredEffectScale.SD),
        _association("3", 4_000, "G", "A", 1.0, 0.5),
    ]
    routing = route_variants(
        [_source("crossing", "hg19", rows)],
        LiftedUnion(chain_file=_two_block_chain(tmp_path / "two-block.chain"),
                    failure_threshold=0.9),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, _declared(rows, declared=True)),
    )
    assert routing.lifted_away == {"3:5000:GG:G": "lift_unmapped"}
    assert routing.cpras == ["3:4000:G:A"]


def test_an_snv_the_chain_places_nowhere_keeps_lift_unmapped(
    genome: ByteGenome, tmp_path: Path
) -> None:
    """Spec §4.1, as the indel test above: an SNV in the chain's gap, and a two-base
    substitution across its block boundary, are placed nowhere, and reach Admission as
    `lift_unmapped`, not `off_axis`. Each still counts against the failure threshold."""
    rows = [
        _association("3", 5_005, "G", "A", 1.0, 0.5),
        ReaderAssociation("3", 5_000, "GG", "AC", -1.0, 0.1, StoredEffectScale.SD),
        _association("3", 4_000, "G", "A", 1.0, 0.5),
    ]
    union = LiftedUnion(
        chain_file=_two_block_chain(tmp_path / "two-block.chain"), failure_threshold=0.9
    )
    routing = route_variants(
        [_source("gap", "hg19", rows)], union,
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, _declared(rows, declared=True)),
    )
    assert routing.lifted_away == {
        "3:5005:G:A": "lift_unmapped", "3:5000:GG:AC": "lift_unmapped",
    }
    assert routing.cpras == ["3:4000:G:A"]
    with pytest.raises(LiftoverFailureError, match=r"\(2/3\)"):
        route_variants(
            [_source("gap", "hg19", rows)],
            LiftedUnion(chain_file=union.chain_file, failure_threshold=0.5),
            readers=lambda spec: _SOURCES[spec.path],
            cpra=CpraSettlement(genome, _declared(rows, declared=True)),
        )


def _declared_both_ways(
    order: str, pos: int = 9, other: str = "A", effect: str = "G"
) -> tuple[list[SourceSpec], SiteDeclarations]:
    """One SNV tuple in two sources: one declares its `ref` (``other``) the reference,
    the other declares nothing. By default A/G at 1:9, where GRCh38 is G: declared, it is
    `ref_mismatch`; undeclared, it would form 1:9:G:A. ``order`` says which source is
    read, and noted, first."""
    declared_rows = [_association("1", pos, other, effect, 2.0, 0.3)]
    undeclared_rows = [_association("1", pos, other, effect, 1.0, 0.4)]
    pair = [
        (_source("declares", "hg38", declared_rows), declared_rows, True),
        (_source("silent", "hg38", undeclared_rows, declared=False), undeclared_rows, False),
    ]
    if order == "undeclared first":
        pair.reverse()
    declarations = SiteDeclarations()
    for _spec, rows, declared in pair:
        _declared(rows, declared=declared, into=declarations)
    return [spec for spec, _rows, _declared_ in pair], declarations


@pytest.mark.parametrize("order", ["declared first", "undeclared first"])
def test_a_declared_mismatch_is_never_hidden_by_an_undeclared_sighting(
    genome: ByteGenome, order: str
) -> None:
    """Spec §4.0: which allele a source declares the reference is part of its site, and
    the tuple is routed per declaration (#517's ruling), whichever source comes first: the
    undeclared sighting's verdict routes it to 1:9:G:A, and the declared sighting is held
    off that entry (``blocked``), its rows counted as `ref_mismatch`."""
    sources, declarations = _declared_both_ways(order)
    assert declarations(("1", 9, "A", "G")) == (True, False)
    routing = route_variants(
        sources, LiftedUnion(), readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, declarations),
    )
    assert routing.cpras == ["1:9:G:A"]
    assert routing.drops_by_declaration == {("1:9:A:G", True): "ref_mismatch"}
    assert routing.unformed == {}
    table = routing.table([routing.cpras])
    assert table.entry(("1", 9, "A", "G")) is not None


@pytest.mark.parametrize("order", ["declared first", "undeclared first"])
def test_sightings_that_both_drop_are_no_disagreement(genome: ByteGenome, order: str) -> None:
    """1:3 is T. A source declaring A of A/C the reference contradicts GRCh38
    (`ref_mismatch`); one declaring neither offers no allele GRCh38 carries
    (`allele_not_reference`). Both drop, so nothing disagrees about what is routed: the
    build goes on, whichever source is read first, and the routing keeps each
    declaration's reason for the tuple, so slice 6 can count each source's rows under
    its own. Until Pass 2 can tell a row's declaration, the key's rows are counted under
    the declared sighting's reason, whichever source came first (``unformed``), and each
    row by its own declaration where its batch says it (`Gate.unplaced_unmatched`)."""
    sources, declarations = _declared_both_ways(order, pos=3, other="A", effect="C")
    assert declarations(("1", 3, "A", "C")) == (True, False)
    routing = route_variants(
        sources, LiftedUnion(),
        readers=lambda spec: _SOURCES[spec.path], cpra=CpraSettlement(genome, declarations),
    )
    assert routing.cpras == []
    assert routing.drops_by_declaration == {
        ("1:3:A:C", True): "ref_mismatch", ("1:3:A:C", False): "allele_not_reference",
    }
    assert routing.lifted_away == {"1:3:A:C": "ref_mismatch"}


def test_every_site_s_drop_is_kept_by_its_declaration(genome: ByteGenome) -> None:
    """A tuple sighted under one declaration that drops is in `drops_by_declaration`
    too: the record slice 6 counts by is every dropped sighting, not only the disputed."""
    rows = [_association("1", 9, "A", "G", 2.0, 0.3), _association("1", 4, "C", "T", 1.0, 0.4)]
    routing = route_variants(
        [_source("declares", "hg38", rows)], LiftedUnion(),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, _declared(rows, declared=True)),
    )
    assert routing.cpras == ["1:4:C:T"]
    assert routing.drops_by_declaration == {("1:9:A:G", True): "ref_mismatch"}
    assert routing.lifted_away == {"1:9:A:G": "ref_mismatch"}


def test_a_site_with_no_declaration_is_refused_never_dropped(genome: ByteGenome) -> None:
    """A declarations callable that answers nothing for a site would leave it settled
    under no declaration, so neither routed nor dropped with a reason: refused."""
    rows = [_association("1", 4, "C", "T", 2.0, 0.3)]
    with pytest.raises(UndeclaredSighting, match="1:4:C:T"):
        route_variants(
            [_source("native", "hg38", rows)], LiftedUnion(),
            readers=lambda spec: _SOURCES[spec.path],
            cpra=CpraSettlement(genome, lambda site: ()),
        )


def test_sightings_that_agree_route_as_one(genome: ByteGenome) -> None:
    """1:4 is C: declared or not, C/T settles to 1:4:C:T, effect T ALT."""
    declared_rows = [_association("1", 4, "C", "T", 2.0, 0.3)]
    undeclared_rows = [_association("1", 4, "C", "T", 1.0, 0.4)]
    declarations = _declared(declared_rows, declared=True)
    _declared(undeclared_rows, declared=False, into=declarations)
    routing = route_variants(
        [
            _source("declares", "hg38", declared_rows),
            _source("silent", "hg38", undeclared_rows, declared=False),
        ],
        LiftedUnion(), readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, declarations),
    )
    assert routing.cpras == ["1:4:C:T"]


def test_a_sighting_whose_reader_gives_no_declaration_is_refused_naming_it(
    genome: ByteGenome,
) -> None:
    """Pass 1 refuses a sighting that says nothing, naming its reader, though another
    source declares the same site: no site takes its declaration from another source's
    (the review's case, #517)."""
    rows = [_association("1", 4, "C", "T", 2.0, 0.3)]
    with pytest.raises(UndeclaredRows, match="FakeReader does not say whether 1:4:C:T"):
        route_variants(
            [_source("declares", "hg38", rows), _source("native", "hg38", rows, declared=None)],
            LiftedUnion(), readers=lambda spec: _SOURCES[spec.path],
            cpra=CpraSettlement(genome, SiteDeclarations()),
        )


def _declared_route(genome: ByteGenome, rows: list[ReaderAssociation]):
    """``rows`` routed from one source that declares them, and the routing's table."""
    routing = route_variants(
        [_source("declares", "hg38", rows)], LiftedUnion(),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, SiteDeclarations()),
    )
    axis = routing.cpras
    return axis, routing.table([axis])


def test_a_row_whose_reader_gives_no_declaration_is_refused_in_pass_2(
    genome: ByteGenome,
) -> None:
    """The review's case, in Pass 2: a reader that says nothing of its rows' declaration
    never stores a row on another reader's declared-only route; it is refused, named."""
    rows = [_association("1", 4, "C", "T", 2.0, 0.3)]
    _axis, table = _declared_route(genome, rows)
    silent = FakeReader(rows)
    with pytest.raises(UndeclaredRows, match="FakeReader does not say whether 1:4:C:T"):
        table.route_reader(silent, StreamTally())
    with pytest.raises(UndeclaredRows, match="1:4:C:T"):
        table.route_column(rows)


def test_a_row_under_a_declaration_pass_1_never_read_is_refused(genome: ByteGenome) -> None:
    """A row whose declaration no Pass 1 sighting of its site had (a reader whose two passes
    disagree) has no verdict of its own: refused, never placed on the declared route."""
    rows = [_association("1", 4, "C", "T", 2.0, 0.3)]
    axis, table = _declared_route(genome, rows)
    with pytest.raises(ValueError, match="1:4:C:T: no source was read under this row's"):
        table.route_reader(FakeReader(rows, reference_declared=False), StreamTally())
    assert _stored(axis, table, "declares") == {"1:4:C:T": (2.0, 0.3)}


# --- review round 2: no row takes a verdict that is not its own -----------------------------


def _batch(rows: list[ReaderAssociation], declared: list[object]) -> AssociationBatch:
    """``rows`` as one Pass 2 batch whose rows say ``declared``, as given."""
    (batch,) = batched(rows, rows=len(rows))
    return replace(batch, declared=np.array(declared, dtype=object))


@dataclass
class _Unmatched:
    keys: list[str]
    declared: np.ndarray | None

    def raw_keys_of(self, wanted: object) -> frozenset[str]:
        return frozenset()


def test_an_unmatched_row_with_no_verdict_for_its_own_declaration_is_refused() -> None:
    """Only the declared sighting of 1:9:A:G was read, and it dropped: an undeclared row of
    that key has no verdict of its own, and is refused, never counted `off_axis`."""
    gate = counting_gate(AnalysisRules("a"))
    unmatched = _Unmatched(["1:9:A:G"], np.array([False]))
    with pytest.raises(ValueError, match="1:9:A:G.*undeclared"):
        gate.unplaced_unmatched(
            unmatched, {}, (), lifted=False, cpra_drops={("1:9:A:G", True): "ref_mismatch"},
        )
    assert gate.counts.dropped.get(Reason.OFF_AXIS, 0) == 0


def test_a_row_whose_declaration_is_none_is_refused_never_read_as_false(
    genome: ByteGenome,
) -> None:
    """A batch whose rows say `None` per row has not said: refused, not coerced to False and
    placed on the undeclared route."""
    rows = [_association("1", 4, "C", "T", 2.0, 0.3)]
    routing = route_variants(
        [_source("silent", "hg38", rows, declared=False)], LiftedUnion(),
        readers=lambda spec: _SOURCES[spec.path],
        cpra=CpraSettlement(genome, SiteDeclarations()),
    )
    table = routing.table([routing.cpras])
    with pytest.raises(UndeclaredRows, match="1:4:C:T"):
        table.route_batches([_batch(rows, [None])])
    placed = table.route_batches([_batch(rows, [False])]).placed[0]
    assert len(placed.index) == 1


def _folded_table(verdicts: dict[tuple[str, int, str, str], int]) -> RouteTable:
    """1:4 C/T spelt in two cases, one Routing Key, each with its own verdicts."""
    sites = list(verdicts)
    return RouteTable.build(
        dict.fromkeys(sites, "1:4:C:T"), (), [["1:4:C:T"]], keep_unmatched=False,
        effect_is_alt=dict.fromkeys(sites, True), verdicts=verdicts.__getitem__,
    )


def test_folded_spellings_combine_their_verdicts_and_refuse_a_conflict() -> None:
    """`1:4:C:T` and `1:4:c:t` are one Routing Key. One admits the declared sighting, the
    other the undeclared: both rows are placed, whichever entry the lookup finds. One
    that admits and one that drops the same declaration cannot both stand: refused."""
    upper, lower = ("1", 4, "C", "T"), ("1", 4, "c", "t")
    table = _folded_table({upper: ADMITS[True], lower: ADMITS[False]})
    rows = [_association("1", 4, "C", "T", 2.0, 0.3)]
    for declared in (True, False):
        assert len(table.route_batches([_batch(rows, [declared])]).placed[0].index) == 1
    with pytest.raises(ValueError, match="1:4:C:T.*conflicting verdicts"):
        _folded_table({upper: ADMITS[True], lower: DROPS[True]})


def test_held_rows_each_take_their_own_declaration_s_verdict(genome: ByteGenome) -> None:
    """`settle_rows` (build-dense, a Ragged build's admitted rows): one tuple read declared
    and undeclared. Contig 1's 9 is G: a row that declares REF A is `ref_mismatch`, one that
    declares nothing forms 1:9:G:A. An undeclared A/C at a G is `allele_not_reference`.
    Contig 1's 4 is C: T/C with effect allele C forms 1:4:C:T, its effect allele REF."""
    sites = [("1", 9, "A", "G"), ("1", 9, "A", "G"), ("1", 9, "A", "C"), ("1", 4, "T", "C")]
    alids = ["1:9:A:G", "1:9:A:G", "1:9:A:C", "1:4:C:T"]
    settled = settle_rows(sites, alids, [True, False, False, False], genome)
    assert settled.cpra == [None, "1:9:G:A", None, "1:4:C:T"]
    assert settled.reason == [Reason.REF_MISMATCH, None, Reason.ALLELE_NOT_REFERENCE, None]
    # 1:9: the reader signed z for its A1 A, which is ALT: kept. 1:4: for its A1 C, which is
    # REF: flipped to ALT T.
    assert settled.flip.tolist() == [False, False, False, True]
    assert settled.key(0) == "1:9:A:G"


# -- Settlement as columns, against the per-site one (#537) --------------------------------

#: Each fixed case `test_the_column_settlement_is_the_per_site_one` settles, as (source
#: site, the ALID its placement reaches, lifted, swapped by the lift, declarations), on
#: this module's genome (1:4 C, 1:9 G, 1:13 C; 3:10020-10022 AAC in a run of G).
_EDGE_CASES: list[tuple[SourceKey, str, bool, bool, tuple[bool, ...]]] = [
    # Multi-allelic: two ALTs at 1:9 (G), each declared and not.
    (("1", 9, "G", "A"), "1:9:A:G", False, False, (True, False)),
    (("1", 9, "G", "T"), "1:9:G:T", False, False, (True, False)),
    # The declared REF is the other allele: ref_mismatch, held off the undeclared entry.
    (("1", 4, "T", "C"), "1:4:C:T", False, False, (True, False)),
    # REF in neither allele (1:13 is C): allele_not_reference.
    (("1", 13, "a", "g"), "1:13:A:G", False, False, (False,)),
    # Lifted SNVs whose GRCh38 REF is their other allele: kept, REF changed (#540).
    (("1", 9, "A", "G"), "1:9:A:G", True, False, (True,)),
    (("1", 4, "G", "C"), "1:4:C:G", True, False, (True,)),
    # A lifted SNV GRCh38 carries neither allele of: lift_reference_mismatch.
    (("1", 13, "A", "T"), "1:13:A:T", True, False, (True, False)),
    # A lifted SNV its lift swapped (#284), sighted undeclared, in lower case.
    (("1", 4, "t", "c"), "1:4:C:T", True, True, (False,)),
    # An indel, declared (forms) and undeclared (indel_reference_undeclared).
    (("3", 10_019, "GA", "G"), "3:10019:GA:G", False, False, (True, False)),
    # A lifted indel whose declared REF GRCh38 contradicts: lift_reference_mismatch.
    (("3", 10_019, "GC", "G"), "3:10019:GC:G", True, False, (True,)),
    # A substitution: one site, not an SNV.
    (("3", 10_020, "AA", "CC"), "3:10020:AA:CC", False, False, (True,)),
    # Off the primary contigs: native, and lifted there.
    (("1_KI270706v1_random", 5, "A", "G"), "1_KI270706v1_random:5:A:G", False, False, (True,)),
    (("1", 7, "A", "G"), "chrUn_KI270302v1:5:A:G", True, False, (False,)),
    # chr1 and 1 are one contig.
    (("chr1", 4, "C", "G"), "chr1:4:C:G", False, False, (True, False)),
]
class _FarRsids:
    """`LiftRsidCheck`'s answer for a fixture: rs N is placed far from a CPRA at position P
    where N + P is a multiple of 3, so a CPRA asked with another site's rsid is answered
    otherwise."""

    def disagreeing(self, cpras: list[str], rsids: list[str]) -> np.ndarray:
        assert len(cpras) == len(rsids)
        return np.array(
            [(int(rsid[2:]) + int(cpra.split(":")[1])) % 3 == 0 for cpra, rsid in zip(
                cpras, rsids, strict=True)],
            dtype=bool,
        )


def _random_cases(n: int, seed: int) -> list[tuple[SourceKey, str, bool, bool, tuple[bool, ...]]]:
    """``n`` sites on contig 1 (every position) and 3 (around its AAC run): SNVs, either
    case, and one-base indels; each lifted or not, swapped or not, sighted declared,
    undeclared or both. The ALID holds the alleles sorted, as a placement does."""
    rng = np.random.default_rng(seed)
    cases: dict[SourceKey, tuple[SourceKey, str, bool, bool, tuple[bool, ...]]] = {}
    while len(cases) < n:
        chrom, pos = ("1", int(rng.integers(1, 29))) if rng.random() < 0.6 else (
            "3", int(rng.integers(10_015, 10_026)))
        ref, alt = (str(b) for b in rng.choice(list("ACGT"), size=2, replace=False))
        if rng.random() < 0.15:
            alt = ref + alt
        if rng.random() < 0.2:
            ref, alt = ref.lower(), alt.lower()
        declarations = [(True,), (False,), (True, False), (False, True)][int(rng.integers(4))]
        a1, a2 = sorted((ref.upper(), alt.upper())) if len(ref) == len(alt) else (
            ref.upper(), alt.upper())
        site = (chrom, pos, ref, alt)
        cases[site] = (site, f"{chrom}:{pos}:{a1}:{a2}", bool(rng.random() < 0.5),
                       bool(rng.random() < 0.2), declarations)
    return list(cases.values())


def _settled_one_by_one(
    cases: list[tuple[SourceKey, str, bool, bool, tuple[bool, ...]]], genome: ByteGenome,
    rsids: dict[SourceKey, str], declarations: Callable[[SourceKey], tuple[bool, ...]],
) -> SettledSites:
    """The per-site settlement the column one replaced (#517, #540, #543): each sighting by
    the scalar `canonical_cpra`, each site held to one routing entry, its SNV sites first,
    each in placement order, then the rest."""
    sightings: list[tuple[SourceKey, bool, CpraVerdict]] = []
    lifted = {site for site, _alid, was_lifted, _swapped, _said in cases if was_lifted}
    for site, alid, was_lifted, swapped, _said in cases:
        chrom, pos, a1, a2 = alid.split(":")
        ref, alt = (a1, a2) if ref_is_a1(site[2], site[3]) != swapped else (a2, a1)
        for declared in declarations(site):
            verdict = canonical_cpra(
                chrom, int(pos), alt, ref, genome=genome,
                declared="other" if declared else None, lifted=was_lifted,
            )
            sightings.append((site, declared, verdict))
    is_snv = {site: len(alid.split(":")[2]) == len(alid.split(":")[3]) == 1
              for site, alid, *_ in cases}
    sightings.sort(key=lambda sighting: not is_snv[sighting[0]])
    by_site: dict[SourceKey, dict[bool, CpraVerdict]] = {}
    for site, declared, verdict in sightings:
        by_site.setdefault(site, {})[declared] = verdict
    for site in lifted:
        formed = [v for v in by_site[site].values() if v.formed]
        if formed and _FarRsids().disagreeing([formed[0].cpra], [rsids.get(site, "")])[0]:
            by_site[site] = {
                d: CpraVerdict(None, None, None, None, CpraDrop.LIFT_RSID_DISAGREES)
                if v.formed else v for d, v in by_site[site].items()
            }
    out = SettledSites({}, frozenset(), {}, {}, {})
    flips, blocked, changed = set(), set(), set()
    for site, verdicts in by_site.items():
        admitted = {(v.cpra, v.effect_is_alt) for v in verdicts.values() if v.formed}
        assert len(admitted) <= 1, site
        drops = {d: v.reason for d, v in verdicts.items() if not v.formed}
        for declared, reason in drops.items():
            out.drops_by_declaration[(routing_key(site), declared)] = reason
        if not admitted:
            out.unformed[routing_key(site)] = drops[True] if True in drops else drops[False]
            continue
        (out.lookup[site], out.effect_is_alt[site]), = admitted
        blocked |= {(site, declared) for declared in drops}
        if routed_swap(ref_is_a1(site[2], site[3]), out.effect_is_alt[site]):
            flips.add(site)
        if any(v.formed and v.reference_changed for v in verdicts.values()):
            changed.add(site)
    return replace(out, reoriented=frozenset(flips), blocked=frozenset(blocked),
                   reference_changed=frozenset(changed))


@pytest.mark.parametrize("seed", [None, 1, 2], ids=["edge", "random-1", "random-2"])
def test_the_column_settlement_is_the_per_site_one(genome: ByteGenome, seed: int | None) -> None:
    """#537: `settle_placement` holds its sightings and verdicts as columns and settles the
    SNVs in bulk (`to_cpra_snvs`); the settlement it replaced asked `to_cpra` site by site.
    Each gives the same CPRA, sign and drop reason for every site, and the same maps, in the
    same order, which the routing table and the axis are built from."""
    cases = _EDGE_CASES if seed is None else _random_cases(300, seed)
    lifted = {site for site, _alid, was_lifted, _swapped, _said in cases if was_lifted}
    # Every other lifted site's rsid is far from its position (`_FarRsids`).
    rsids = {
        site: f"rs{3 * (i + 1) - site[1] % 3 + i % 2}" for i, site in enumerate(sorted(lifted))
    }
    noted = SiteDeclarations()
    for site, _alid, _lifted, _swapped, said in cases:
        for declared in said:
            noted.note(site, declared=declared)
    # Noted, every site is (True, False) where sighted both ways; said, either order.
    said_of = {site: said for site, _alid, _lifted, _swapped, said in cases}
    for given in (noted, said_of.__getitem__):
        oracle = _settled_one_by_one(cases, genome, rsids, given)
        # The cases reach every branch they name: each reason, both flips, a blocked
        # sighting, a REF taken from GRCh38, and a far rsid's drop.
        reasons = set(oracle.drops_by_declaration.values())
        assert reasons >= {CpraDrop.REF_MISMATCH, CpraDrop.ALLELE_NOT_REFERENCE,
                           CpraDrop.LIFT_REFERENCE_MISMATCH, CpraDrop.LIFT_RSID_DISAGREES}
        if seed is None:
            assert reasons >= {CpraDrop.CONTIG_NOT_PRIMARY, CpraDrop.LIFT_OFF_PRIMARY,
                               CpraDrop.INDEL_REFERENCE_UNDECLARED}
        assert oracle.blocked and oracle.reference_changed and oracle.unformed
        assert 0 < len(oracle.reoriented) < len(oracle.lookup)
        settled = settle_placement(
            {site: alid for site, alid, *_ in cases},
            {site for site, _alid, _lifted, swapped, _said in cases if swapped},
            lifted=lifted, settlement=CpraSettlement(genome, given),
            site_rsids=SiteRsids(_FarRsids(), lambda site: rsids.get(site, "")),
        )
        for field in ("lookup", "effect_is_alt", "unformed", "drops_by_declaration"):
            assert list(getattr(settled, field).items()) == list(getattr(oracle, field).items())
        assert settled.reoriented == oracle.reoriented
        assert settled.blocked == oracle.blocked
        assert settled.reference_changed == oracle.reference_changed
        verdicts = declaration_verdicts(given, settled.blocked, settled.reference_changed)
        sites = list(settled.lookup)
        assert verdicts.column(sites).tolist() == [verdicts(site) for site in sites]
