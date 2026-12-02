"""Routing to CPRAs, signed for ALT (#517; spec §4.0 "Once per site", §5).

`route_variants(..., cpra=...)` settles every placed site to its CPRA and carries, on
each routing entry, the flip that signs its rows for ALT. Every expected value below is
worked by hand: a reader signs its rows for the source-assembly A1 (the pair sorted),
so the stored z is the source's z for its effect allele, negated exactly when that
allele is the CPRA's REF.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from liftover_fixtures import write_two_strand_chain
from ogquery.genome import ByteGenome, write_byte_genome

from opengwasdb.admission.gate import counting_gate
from opengwasdb.admission.rules import AnalysisRules, Reason
from opengwasdb.model.enums import StoredEffectScale
from opengwasdb.readers.fake import FakeReader
from opengwasdb.readers.interface import (
    AssociationBatch,
    ReaderAssociation,
    StreamTally,
    UndeclaredRows,
    batched,
)
from opengwasdb.readers.registry import SourceSpec
from opengwasdb.variants.routing import LiftedUnion, route_variants
from opengwasdb.variants.routing.cpra import (
    ADMITS,
    DROPS,
    CpraSettlement,
    SiteDeclarations,
    UndeclaredSighting,
)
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


