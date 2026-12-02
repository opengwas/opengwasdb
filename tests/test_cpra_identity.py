"""A source site's CPRA, or the Admission reason it has none (spec §4.0; #517).

Every expectation is worked by hand from the fixture genome below. The CPRA's rules are
ogquery's (`to_cpra`, tested there); what is tested here is the engine's use of them:
each `to_cpra` status mapped onto spec §4.0's table by the site's shape and whether it
was lifted, the contig rule judged first, and the bulk form agreeing with the single one
while reading each SNV position once.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from ogquery.genome import ByteGenome, write_byte_genome

from opengwasdb.variants.cpra import (
    CpraVerdict,
    Declared,
    GenomeLacksContig,
    SourceSite,
    canonical_cpra,
)

#: Contig 1, by 1-based position:
#:   1 G  2 A  3 T  4 C  5 A  6 A  7 A  8 A  9 G 10 T 11 C 12 A 13 C 14 A
#:  15 C 16 A 17 G 18 G 19 T 20 T 21 A 22 C 23 G 24 T 25 A 26 C 27 G 28 T
CONTIG_1 = "GATCAAAAGTCACACAGGTTACGTACGT"
#: Contig 2 holds a gap: positions 5 and 6 are `N`.
CONTIG_2 = "ACGTNNACGT"


@pytest.fixture
def genome(tmp_path: Path) -> Iterator[ByteGenome]:
    path = tmp_path / "g.bytes"
    write_byte_genome(
        path, [("1", [CONTIG_1]), ("2", [CONTIG_2])], assembly="GRCh38", provenance={}
    )
    with ByteGenome.open(path) as held:
        assert held.fetch("1", 3, 9) == "CAAAAG"  # the fixture is what the comments say
        assert held.fetch("2", 4, 6) == "NN"
        yield held


def _site(
    chromosome: str, position: int, effect: str, other: str,
    declared: Declared = None, lifted: bool = False,
) -> SourceSite:
    """A site, its declaration and lift said explicitly, as `SourceSite` requires."""
    return SourceSite(chromosome, position, effect, other, declared=declared, lifted=lifted)


def ok(cpra: str, effect_is_alt: bool) -> CpraVerdict:
    _chrom, _pos, ref, alt = cpra.split(":")
    return CpraVerdict(cpra, ref, alt, effect_is_alt, None)


def dropped(reason: str) -> CpraVerdict:
    return CpraVerdict(None, None, None, None, reason)


#: (site, verdict): one row of spec §4.0's table each, or a case the brief names.
CASES: list[tuple[SourceSite, CpraVerdict]] = [
    # Alleles of one length, none declared: the genome's base is REF. 9 is G.
    (_site("1", 9, "G", "A"), ok("1:9:G:A", False)),  # effect is REF: flipped
    (_site("1", 9, "T", "G"), ok("1:9:G:T", True)),  # effect is ALT: as it stands
    (_site("chr1", 9, "t", "g"), ok("1:9:G:T", True)),  # spelt as an identity is
    # Neither allele is G, and the complement (C) is never tried.
    (_site("1", 9, "A", "C"), dropped("allele_not_reference")),
    # Declared: the declared REF must be the genome's. 4 is C.
    (_site("1", 4, "C", "T", declared="effect"), ok("1:4:C:T", False)),
    (_site("1", 4, "C", "A", declared="other"), dropped("ref_mismatch")),
    # A substitution, none declared: trimmed first. GAT/GGT at 17 (GGT) is G/A at 18.
    (_site("1", 17, "GAT", "GGT"), ok("1:18:G:A", True)),
    # Declared: checked untrimmed. 4-5 is CA, so a declared CC is a mismatch though its
    # trimmed SNV, C, is the genome's.
    (_site("1", 4, "TC", "CC", declared="other"), dropped("ref_mismatch")),
    # A declared indel is left-shifted: AA>A at 7 in CAAAA (4-8) is CA>C at 4.
    (_site("1", 7, "A", "AA", declared="other"), ok("1:4:CA:C", True)),
    # A>AA (an insertion) at 8: C>CA at 4.
    (_site("1", 8, "AA", "A", declared="other"), ok("1:4:C:CA", True)),
    (_site("1", 4, "G", "GA", declared="other"), dropped("indel_reference_mismatch")),
    # An undeclared indel is not formed.
    (_site("1", 7, "A", "AA"), dropped("indel_reference_undeclared")),
    # A lifted site whose declared REF GRCh38 contradicts.
    (_site("1", 4, "C", "A", declared="other", lifted=True),
     dropped("lift_reference_mismatch")),
    # Off the 25 primary contigs.
    (_site("chrUn_KI270302v1", 5, "A", "G"), dropped("contig_not_primary")),
    (_site("chrUn_KI270302v1", 5, "A", "G", lifted=True), dropped("lift_off_primary")),
    # An N, a span that leaves its contig.
    (_site("2", 5, "A", "G"), dropped("allele_not_reference")),
    (_site("1", 29, "A", "G"), dropped("allele_not_reference")),
]


def test_each_site_forms_its_cpra_or_names_its_reason(genome: ByteGenome) -> None:
    """Each case of the table, and one of each of spec §4.0's reasons among them."""
    assert {v.reason for _, v in CASES} - {None} == {
        "ref_mismatch", "allele_not_reference", "indel_reference_mismatch",
        "lift_reference_mismatch", "contig_not_primary", "indel_reference_undeclared",
        "lift_off_primary",
    }
    for site, verdict in CASES:
        formed = canonical_cpra(
            site.chromosome, site.position, site.effect, site.other,
            genome=genome, declared=site.declared, lifted=site.lifted,
        )
        assert formed == verdict, site


def test_each_reason_is_an_admission_reason() -> None:
    from opengwasdb.admission.rules import Reason
    from opengwasdb.variants.cpra import CpraDrop

    assert {drop.value for drop in CpraDrop} <= {reason.value for reason in Reason}


def test_every_status_that_forms_none_maps_to_one_reason_and_ok_to_none() -> None:
    from ogquery.cpra import CpraStatus

    from opengwasdb.variants.cpra import CpraDrop, FormedIsNoDrop, drop_reason

    for status in CpraStatus:
        if status is CpraStatus.OK:
            with pytest.raises(FormedIsNoDrop):
                drop_reason(status, lifted=False, indel=False)
            continue
        for lifted in (False, True):
            for indel in (False, True):
                assert isinstance(drop_reason(status, lifted=lifted, indel=indel), CpraDrop)
    untyped: Any = drop_reason  # as a caller with a status ogquery added would call it
    with pytest.raises(AssertionError):
        untyped("not_a_status", lifted=False, indel=False)


def test_a_primary_contig_the_genome_lacks_is_refused_not_dropped(genome: ByteGenome) -> None:
    with pytest.raises(GenomeLacksContig, match="22"):
        canonical_cpra("22", 10, "A", "G", genome=genome, declared=None, lifted=False)


def _planted_snvs() -> list[SourceSite]:
    """Every pair of distinct bases, either case, declared or not, lifted or not, at a
    base of each kind (A, C, G, T), at an `N`, past the contig's end, and off the
    primary contigs."""
    places = [("1", 2), ("1", 4), ("1", 9), ("1", 3), ("2", 5), ("1", 29), ("chr1", 9),
              ("chrUn_KI270302v1", 5)]
    pairs = [(e, o) for e in "ACGTa" for o in "ACGTg" if e.upper() != o.upper()]
    return [
        _site(chrom, pos, e, o, declared=declared, lifted=lifted)
        for chrom, pos in places
        for e, o in pairs
        for declared in (None, "other")
        for lifted in (False, True)
    ]


def test_bulk_snv_settlement_agrees_with_the_per_site_one(genome: ByteGenome) -> None:
    from opengwasdb.variants.cpra import SnvSites, settle_snvs

    sites = _planted_snvs()
    assert {genome.fetch("1", p - 1, p) for p in (2, 4, 9, 3)} == set("ACGT")
    expected = [canonical_cpra(s.chromosome, s.position, s.effect, s.other, genome=genome,
                               declared=s.declared, lifted=s.lifted) for s in sites]
    assert {v.reason for v in expected} >= {
        None, "ref_mismatch", "lift_reference_mismatch", "allele_not_reference",
        "contig_not_primary", "lift_off_primary",
    }  # the planted set reaches every SNV outcome
    assert {v.effect_is_alt for v in expected if v.formed} == {True, False}
    assert settle_snvs(SnvSites.of(sites), genome=genome).verdicts() == expected


