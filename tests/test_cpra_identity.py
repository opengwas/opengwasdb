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

import numpy as np
import pytest
from ogquery.genome import ByteGenome, write_byte_genome

from opengwasdb.variants.cpra import (
    CpraVerdict,
    GenomeLacksContig,
    SourceSite,
    canonical_cpra,
    settle_sites,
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


def ok(cpra: str, effect_is_alt: bool) -> CpraVerdict:
    _chrom, _pos, ref, alt = cpra.split(":")
    return CpraVerdict(cpra, ref, alt, effect_is_alt, None)


def dropped(reason: str) -> CpraVerdict:
    return CpraVerdict(None, None, None, None, reason)


#: (site, verdict): one row of spec §4.0's table each, or a case the brief names.
CASES: list[tuple[SourceSite, CpraVerdict]] = [
    # Alleles of one length, none declared: the genome's base is REF. 9 is G.
    (SourceSite("1", 9, "G", "A"), ok("1:9:G:A", False)),  # effect is REF: flipped
    (SourceSite("1", 9, "T", "G"), ok("1:9:G:T", True)),  # effect is ALT: as it stands
    (SourceSite("chr1", 9, "t", "g"), ok("1:9:G:T", True)),  # spelt as an identity is
    # Neither allele is G, and the complement (C) is never tried.
    (SourceSite("1", 9, "A", "C"), dropped("allele_not_reference")),
    (SourceSite("1", 9, "C", "T"), dropped("allele_not_reference")),
    # Declared: the declared REF must be the genome's. 4 is C.
    (SourceSite("1", 4, "T", "C", declared="other"), ok("1:4:C:T", True)),
    (SourceSite("1", 4, "C", "T", declared="effect"), ok("1:4:C:T", False)),
    (SourceSite("1", 4, "C", "A", declared="other"), dropped("ref_mismatch")),
    # A substitution, none declared: trimmed first. CA/TA at 4 is C/T; GAT/GGT at 17
    # (GGT) is G/A at 18.
    (SourceSite("1", 4, "TA", "CA"), ok("1:4:C:T", True)),
    (SourceSite("1", 17, "GAT", "GGT"), ok("1:18:G:A", True)),
    # Declared: checked untrimmed. 4-5 is CA, so a declared CC is a mismatch though its
    # trimmed SNV, C, is the genome's.
    (SourceSite("1", 4, "TC", "CC", declared="other"), dropped("ref_mismatch")),
    (SourceSite("1", 4, "TA", "CA", declared="other"), ok("1:4:C:T", True)),
    # A declared indel is left-shifted: AA>A at 7 in CAAAA (4-8) is CA>C at 4.
    (SourceSite("1", 7, "A", "AA", declared="other"), ok("1:4:CA:C", True)),
    (SourceSite("1", 7, "AA", "A", declared="effect"), ok("1:4:CA:C", False)),
    # A>AA (an insertion) at 8: C>CA at 4.
    (SourceSite("1", 8, "AA", "A", declared="other"), ok("1:4:C:CA", True)),
    (SourceSite("1", 4, "G", "GA", declared="other"), dropped("indel_reference_mismatch")),
    # An undeclared indel is not formed.
    (SourceSite("1", 7, "A", "AA"), dropped("indel_reference_undeclared")),
    # A lifted site whose declared REF GRCh38 contradicts, of any shape.
    (SourceSite("1", 4, "C", "A", declared="other", lifted=True),
     dropped("lift_reference_mismatch")),
    (SourceSite("1", 4, "TC", "CC", declared="other", lifted=True),
     dropped("lift_reference_mismatch")),
    (SourceSite("1", 4, "G", "GA", declared="other", lifted=True),
     dropped("lift_reference_mismatch")),
    # A lifted site that matches is formed as a native one.
    (SourceSite("1", 7, "A", "AA", declared="other", lifted=True), ok("1:4:CA:C", True)),
    (SourceSite("1", 9, "A", "C", lifted=True), dropped("allele_not_reference")),
    # Off the 25 primary contigs.
    (SourceSite("chrUn_KI270302v1", 5, "A", "G"), dropped("contig_not_primary")),
    (SourceSite("1_KI270706v1_random", 5, "A", "G", declared="other"),
     dropped("contig_not_primary")),
    (SourceSite("chrUn_KI270302v1", 5, "A", "G", lifted=True), dropped("lift_off_primary")),
    # An N, a span that leaves its contig.
    (SourceSite("2", 5, "A", "G"), dropped("allele_not_reference")),
    (SourceSite("2", 5, "A", "C", declared="other"),
     dropped("allele_not_reference")),
    (SourceSite("1", 29, "A", "G"), dropped("allele_not_reference")),
    (SourceSite("1", 28, "TA", "GA", declared="other"), dropped("allele_not_reference")),
]


@pytest.mark.parametrize(("site", "verdict"), CASES, ids=[repr(s) for s, _ in CASES])
def test_each_site_forms_its_cpra_or_names_its_reason(
    genome: ByteGenome, site: SourceSite, verdict: CpraVerdict
) -> None:
    assert (
        canonical_cpra(
            site.chromosome, site.position, site.effect, site.other,
            genome=genome, declared=site.declared, lifted=site.lifted,
        )
        == verdict
    )


def test_every_reason_of_the_table_is_reached() -> None:
    """The cases plant one site of each of spec §4.0's reasons."""
    reasons = {v.reason for _, v in CASES} - {None}
    assert reasons == {
        "ref_mismatch", "allele_not_reference", "indel_reference_mismatch",
        "lift_reference_mismatch", "contig_not_primary", "indel_reference_undeclared",
        "lift_off_primary",
    }


def test_the_genome_is_a_required_keyword(genome: ByteGenome) -> None:
    untyped: Any = canonical_cpra  # called as a caller that skipped type-checking would
    with pytest.raises(TypeError):
        untyped("1", 9, "G", "A")
    with pytest.raises(TypeError):
        untyped("1", 9, "G", "A", genome)


def test_a_primary_contig_the_genome_lacks_is_refused_not_dropped(genome: ByteGenome) -> None:
    with pytest.raises(GenomeLacksContig, match="22"):
        canonical_cpra("22", 10, "A", "G", genome=genome)


def test_the_bulk_form_settles_each_site_as_the_single_one_does(genome: ByteGenome) -> None:
    sites = [site for site, _ in CASES]
    settled = settle_sites(sites + sites[::-1], genome=genome)
    assert settled == dict(CASES)


class _CountingGenome:
    """A genome that counts what it is asked: every SNV position once, in one gather."""

    def __init__(self, genome: ByteGenome) -> None:
        self._genome = genome
        self.gathered: list[tuple[str, list[int]]] = []
        self.fetched: list[tuple[str, int, int]] = []
        self.contigs = genome.contigs

    def length(self, chrom: str) -> int:
        return self._genome.length(chrom)

    def bases(self, chrom: str, positions: np.ndarray) -> np.ndarray:
        self.gathered.append((chrom, list(map(int, positions))))
        return self._genome.bases(chrom, positions)

    def fetch(self, chrom: str, start: int, end: int) -> str:
        self.fetched.append((chrom, start, end))
        return self._genome.fetch(chrom, start, end)

    def digest(self) -> str:
        return self._genome.digest()


def test_snv_bases_are_gathered_once_per_distinct_position(genome: ByteGenome) -> None:
    counting = _CountingGenome(genome)
    sites = [
        SourceSite("1", 9, "G", "A"),
        SourceSite("1", 9, "T", "G"),  # the same position, another site
        SourceSite("chr1", 9, "G", "A"),  # another spelling of the same position
        SourceSite("1", 4, "T", "C", declared="other"),
        SourceSite("2", 1, "A", "C"),
        SourceSite("1", 7, "A", "AA", declared="other"),  # an indel: read from the genome
    ]
    settled = settle_sites(sites * 3, genome=counting)
    assert len(settled) == len(sites)
    assert sorted(counting.gathered) == [("1", [4, 9]), ("2", [1])]
    # No SNV position was read again; only the indel's span and its left shift were.
    assert all(end - start > 1 or (chrom, end) not in {("1", 4), ("1", 9), ("2", 1)}
               for chrom, start, end in counting.fetched)
    assert settled[SourceSite("chr1", 9, "G", "A")] == ok("1:9:G:A", False)


def test_a_remembered_snv_verdict_is_placed_at_each_sites_own_position(
    genome: ByteGenome,
) -> None:
    """Positions 9 and 17 both carry G: one verdict, decided once, two CPRAs."""
    settled = settle_sites(
        [SourceSite("1", 9, "T", "G"), SourceSite("1", 17, "T", "G"),
         SourceSite("1", 18, "t", "g", declared="other")],
        genome=genome,
    )
    assert list(settled.values()) == [
        ok("1:9:G:T", True), ok("1:17:G:T", True), ok("1:18:G:T", True),
    ]


def _planted_snvs() -> list[SourceSite]:
    """Every pair of distinct bases, either case, declared or not, lifted or not, at a
    base of each kind (A, C, G, T), at an `N`, past the contig's end, and off the
    primary contigs."""
    places = [("1", 2), ("1", 4), ("1", 9), ("1", 3), ("2", 5), ("1", 29), ("chr1", 9),
              ("chrUn_KI270302v1", 5)]
    pairs = [(e, o) for e in "ACGTa" for o in "ACGTg" if e.upper() != o.upper()]
    return [
        SourceSite(chrom, pos, e, o, declared=declared, lifted=lifted)
        for chrom, pos in places
        for e, o in pairs
        for declared in (None, "other")
        for lifted in (False, True)
    ]


def test_bulk_snv_settlement_agrees_with_the_per_site_one(genome: ByteGenome) -> None:
    from opengwasdb.variants.cpra_bulk import SnvSites, settle_snvs

    sites = _planted_snvs()
    assert {genome.fetch("1", p - 1, p) for p in (2, 4, 9, 3)} == set("ACGT")
    expected = [canonical_cpra(s.chromosome, s.position, s.effect, s.other, genome=genome,
                               declared=s.declared, lifted=s.lifted) for s in sites]
    assert {v.reason for v in expected} >= {
        None, "ref_mismatch", "lift_reference_mismatch", "allele_not_reference",
        "contig_not_primary", "lift_off_primary",
    }  # the planted set reaches every SNV outcome
    bulk = settle_snvs(
        SnvSites(
            np.asarray([s.chromosome for s in sites], dtype=object),
            np.asarray([s.position for s in sites], dtype=np.int64),
            np.frombuffer("".join(s.effect for s in sites).encode(), dtype=np.uint8),
            np.frombuffer("".join(s.other for s in sites).encode(), dtype=np.uint8),
            np.asarray([s.declared == "other" for s in sites]),
            np.asarray([s.lifted for s in sites]),
        ),
        genome=genome,
    )
    got = [
        dropped(reason) if reason is not None else ok(
            f"{label}:{site.position}:{chr(ref)}:{chr(alt)}", bool(is_alt)
        )
        for site, label, ref, alt, is_alt, reason in zip(
            sites, bulk.label, bulk.ref, bulk.alt, bulk.effect_is_alt, bulk.reason, strict=True
        )
    ]
    assert got == expected
    assert bulk.formed.tolist() == [v.formed for v in expected]
