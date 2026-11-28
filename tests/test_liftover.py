"""Tests for opengwasdb.build.liftover."""

from __future__ import annotations

import pytest
from liftover_fixtures import (
    STRAND_CHAIN_SIZE,
    write_cross_chromosome_chain,
    write_two_strand_chain,
)

from opengwasdb.build.liftover import (
    IndelLiftRefused,
    LiftedAlleleMismatchError,
    LiftedRow,
    LiftoverFailureError,
    build_liftover_lookup,
    lifted_rows,
    read_reference_alleles,
    require_lifted_alleles_match_reference,
)
from opengwasdb.readers.gwas_vcf import project_lifted_alleles
from opengwasdb.variants.reference import UnmarkedArtifactError, read_variant_reference

# Known good positions: hg19 1:100000 → hg38 1:100000 (identity in this region)
# hg19 1:1000000 → hg38 1:1064620
KNOWN_HG19_POSITIONS = [
    ("1", 100_000, "A", "G"),
    ("1", 1_000_000, "C", "T"),
]


def test_build_liftover_lookup_returns_dict_for_successful_variants():
    result = build_liftover_lookup(KNOWN_HG19_POSITIONS)

    assert len(result) == 2
    for key in KNOWN_HG19_POSITIONS:
        assert key in result


def test_build_liftover_lookup_output_alids_have_canonical_ordering():
    variants = [("1", 100_000, "G", "A")]  # G > A, so A is A1
    result = build_liftover_lookup(variants)

    assert len(result) == 1
    alid = list(result.values())[0]
    parts = alid.split(":")
    a1, a2 = parts[2], parts[3]
    assert a1 <= a2  # A1 is alphabetically first


def test_build_liftover_lookup_known_coordinate_maps_correctly():
    # hg19 1:100000 → hg38 1:100000 (identity at this known position)
    result = build_liftover_lookup([("1", 100_000, "A", "G")])
    alid = result[("1", 100_000, "A", "G")]
    chrom, pos, a1, a2 = alid.split(":")
    assert chrom == "1"
    assert int(pos) == 100_000  # this position maps identically


def test_build_liftover_lookup_accepts_chr_prefixed_input():
    variants = [("chr1", 100_000, "A", "G")]
    result = build_liftover_lookup(variants)
    assert len(result) == 1
    # Key in dict preserves original form
    assert ("chr1", 100_000, "A", "G") in result


def test_build_liftover_lookup_omits_failed_variants_below_threshold():
    # Positions that don't lift (e.g., in unsequenced gaps) are omitted.
    # hg19 1:200000 fails; 1:100000 succeeds.
    variants = [("1", 200_000, "A", "G"), ("1", 100_000, "C", "T")]
    result = build_liftover_lookup(variants, failure_threshold=0.6)

    assert ("1", 100_000, "C", "T") in result
    assert ("1", 200_000, "A", "G") not in result


def test_build_liftover_lookup_raises_when_failure_rate_exceeds_threshold():
    # Both positions in a known gap so both should fail.
    # hg19 1:200000 and 1:300000 both fail liftover.
    variants = [
        ("1", 200_000, "A", "G"),
        ("1", 300_000, "C", "T"),
    ]
    with pytest.raises(LiftoverFailureError, match="failure rate"):
        build_liftover_lookup(variants, failure_threshold=0.01)


def test_build_liftover_lookup_empty_input_returns_empty_dict():
    result = build_liftover_lookup([])
    assert result == {}


def test_build_liftover_lookup_output_chrom_is_bare():
    result = build_liftover_lookup([("1", 100_000, "A", "G")])
    alid = list(result.values())[0]
    chrom = alid.split(":")[0]
    assert not chrom.startswith("chr")


# ── The mapping strand (issue #284) ───────────────────────────────────────────
#
# A chain block has an orientation, and on a reverse-strand block the source's
# alleles are read on the other strand of the target. The expected values below
# are the chain fixture's own arithmetic -- `write_two_strand_chain` mirrors
# chr2 (1-based p -> STRAND_CHAIN_SIZE - p + 1) and leaves chr3 alone -- not a
# reading of the code under test.


def test_build_liftover_lookup_complements_alleles_on_a_reverse_strand_mapping(tmp_path):
    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    variants = [("2", 1_000, "A", "G"), ("3", 1_000, "A", "G")]

    result = build_liftover_lookup(
        variants, from_build="hg19", to_build="hg38", chain_file=chain
    )

    assert len(result) == 2, "both fixture rows must lift for the pair to mean anything"
    # Chr3 is a forward-strand chain block: the same variant, unchanged.
    assert result[("3", 1_000, "A", "G")] == "3:1000:A:G"
    # Chr2 is a reverse-strand block: the mirror position, A->T and G->C, so the
    # canonical pair is C:T. The bug this test pins kept A:G here.
    reversed_alid = result[("2", 1_000, "A", "G")]
    assert reversed_alid == f"2:{STRAND_CHAIN_SIZE - 1_000 + 1}:C:T"


# ── An indel is refused, never placed by its first base (#479, ADR 0108 §3) ──
#
# `write_two_strand_chain` mirrors chr2: hg19 2:1000 is hg38 2:999001. The insertion
# A>AG there is, on the reverse strand, the insertion of C *before* the image of its
# anchor, so its VCF spelling is anchored at 2:999000. A one-base lift gives
# 2:999001:T:TC instead: the anchor's image, complemented and not reversed.


def test_an_indel_on_a_reverse_strand_block_is_refused_not_spelt_by_its_first_base(tmp_path):
    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    snv = ("2", 1_000, "A", "G")
    rows, attempts, failures = lifted_rows([snv], chain_file=chain)
    assert (attempts, failures) == (1, 0)
    assert rows[snv].position == STRAND_CHAIN_SIZE - 1_000 + 1  # the fixture lifts here

    with pytest.raises(IndelLiftRefused, match=r"2:1000:A:AG") as refused:
        lifted_rows([snv, ("2", 1_000, "A", "AG")], chain_file=chain)
    assert "2:999001:T:TC" not in str(refused.value)


@pytest.mark.parametrize("indel", [("3", 1_000, "A", "AG"), ("3", 1_000, "AG", "A")])
def test_an_indel_on_a_forward_strand_block_is_refused_too(tmp_path, indel):
    """A forward block's one-base lift is right only when the span stays in the block,
    which this lift never checks; both directions of indel are refused."""
    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    with pytest.raises(IndelLiftRefused, match="1 indel"):
        build_liftover_lookup([indel], chain_file=chain)


# ── A multi-base substitution is placed by its span (#479) ────────────────────
#
# hg19 2:1000-1001 reads `AC`; the reverse-strand block mirrors 1000 to 999001 and
# 1001 to 999000, so on GRCh38 the substitution starts at 999000 and reads, left to
# right, the complement of 1001 then of 1000: `GT`, with `GT` becoming `AC`. A
# one-base lift gave 2:999001 with `TG`/`CA`, complemented and not reversed.


def test_a_substitution_on_a_reverse_strand_block_is_reverse_complemented_at_its_span(
    tmp_path,
):
    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    key = ("2", 1_000, "AC", "GT")
    rows, attempts, failures = lifted_rows([key], chain_file=chain)
    assert (attempts, failures) == (1, 0)
    row = rows[key]
    assert (row.position, row.effect_allele, row.other_allele) == (
        STRAND_CHAIN_SIZE - 1_000,
        "GT",
        "AC",
    )
    assert row.alid == f"2:{STRAND_CHAIN_SIZE - 1_000}:AC:GT"


def test_a_substitution_on_a_forward_strand_block_keeps_its_alleles(tmp_path):
    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    key = ("3", 1_000, "AC", "GT")
    rows, _attempts, _failures = lifted_rows([key], chain_file=chain)
    assert (rows[key].position, rows[key].effect_allele, rows[key].other_allele) == (
        1_000,
        "AC",
        "GT",
    )


def test_a_substitution_whose_span_leaves_its_chain_block_is_not_placed(tmp_path):
    """`write_cross_chromosome_chain` maps hg19 chr1:1-1000 alone: a substitution at
    1000-1001 has its first base in the block and its second outside it."""
    chain = write_cross_chromosome_chain(tmp_path / "cross.chain")
    snv, straddling = ("1", 1_000, "A", "G"), ("1", 1_000, "AC", "GT")
    rows, attempts, failures = lifted_rows([snv, straddling], chain_file=chain)
    assert rows[snv].position == 1_000  # the fixture places the first base
    assert straddling not in rows
    assert (attempts, failures) == (2, 1)


# ── A multi-base pair checked on the other strand (#479) ─────────────────────
#
# hg19 2:1000-1001 `AA`>`CG` lands on the reverse-strand block at hg38 2:999000-999001,
# where it reads `TT`>`CG`: each allele reverse-complemented. `CG` reads the same either
# way; `AA` makes the pair asymmetric, so complementing without reversing gives `TT` and
# `GC`, a pair the target does not carry at that span.

_SUBSTITUTION_SOURCE = ("2", 1_000, "AA", "CG")


def test_the_resolver_and_the_builder_project_a_multi_base_pair_alike(tmp_path):
    """One projection for every lift (`project_lifted_alleles`), with no reversal added
    after it by the builder: the resolver's answer is the builder's."""
    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    rows, _attempts, _failures = lifted_rows([_SUBSTITUTION_SOURCE], chain_file=chain)
    row = rows[_SUBSTITUTION_SOURCE]
    assert (row.position, row.strand) == (STRAND_CHAIN_SIZE - 1_000, "-")
    assert (row.effect_allele, row.other_allele) == ("TT", "CG")
    assert project_lifted_alleles("-", "AA", "CG") == ("TT", "CG")


def test_a_multi_base_pair_lifted_unprojected_fails_against_the_reference(tmp_path):
    """The lift check reads a stored pair on the other strand reverse-complemented: the
    projected row is verified, and a row that kept the source's `AA`/`CG` on a
    reverse-strand block fails. A check that complemented without reversing would read
    that row as `TT`/`GC`, which the reference does not hold, and count it as another
    variant at the site instead."""
    chain = write_two_strand_chain(tmp_path / "hg19ToHg38.chain")
    rows, _attempts, _failures = lifted_rows([_SUBSTITUTION_SOURCE], chain_file=chain)
    projected = rows[_SUBSTITUTION_SOURCE]
    reference = _reference(tmp_path, [f"2:{STRAND_CHAIN_SIZE - 1_000}:CG:TT"])
    check = require_lifted_alleles_match_reference({_SUBSTITUTION_SOURCE: projected}, reference)
    assert (check.n_verified, check.n_other_variant) == (1, 0)

    unprojected = LiftedRow("2", projected.position, "AA", "CG", strand="-")
    with pytest.raises(LiftedAlleleMismatchError, match="2:1000:AA:CG"):
        require_lifted_alleles_match_reference({_SUBSTITUTION_SOURCE: unprojected}, reference)


# ── Checking the lift against reference alleles (issue #284) ─────────────────
#
# The rows below are the chain fixture's arithmetic done by hand: hg19
# 2:1000:A:G maps through the reverse-strand block to hg38 2:999001, where the
# reference holds C:T -- the complement of the source's pair.

_REVERSE_SOURCE = ("2", 1_000, "A", "G")
_REVERSE_LIFTED = LiftedRow(
    "2", STRAND_CHAIN_SIZE - 1_000 + 1, "T", "C", strand="-"
)


def _reference(tmp_path, alids):
    path = tmp_path / "reference.txt"
    path.write_text("".join(f"{alid}\n" for alid in alids), encoding="utf-8")
    return path


def test_lifted_alleles_are_verified_against_a_reference_that_holds_them(tmp_path):
    reference = _reference(tmp_path, ["2:999001:C:T"])

    check = require_lifted_alleles_match_reference(
        {_REVERSE_SOURCE: _REVERSE_LIFTED}, reference
    )

    assert check.n_lifted == 1
    assert check.n_verified == 1
    assert check.n_other_variant == 0
    assert check.n_absent == 0


def test_a_lift_that_kept_the_source_alleles_fails_on_its_own_strand(tmp_path):
    """The regression guard for #284 itself: with the projection dropped the
    stored pair is the source's A:G while the reference holds the projected
    C:T, and only the recorded strand distinguishes that from an ordinary
    second variant at the site."""
    reference = _reference(tmp_path, ["2:999001:C:T"])
    unprojected = LiftedRow(
        _REVERSE_LIFTED.chromosome, _REVERSE_LIFTED.position, "A", "G", strand="-"
    )
    assert frozenset({unprojected.effect_allele, unprojected.other_allele}) != frozenset(
        {_REVERSE_LIFTED.effect_allele, _REVERSE_LIFTED.other_allele}
    ), "the fixture rows must differ in allele, or this proves nothing"

    with pytest.raises(LiftedAlleleMismatchError, match="2:1000:A:G"):
        require_lifted_alleles_match_reference({_REVERSE_SOURCE: unprojected}, reference)


def test_a_reference_naming_another_variant_at_the_site_is_counted_not_failed(tmp_path):
    """A Variant Reference is a variant list, not a genome: a site it names with
    an unrelated pair cannot say whether this lift's variant exists, so it is
    counted rather than failed -- the class measured at 2,856 eQTLGen variants
    against the EUR alid panel with and without the strand fix."""
    reference = _reference(tmp_path, ["2:999001:G:T", "2:999002:A:C"])

    check = require_lifted_alleles_match_reference(
        {
            _REVERSE_SOURCE: _REVERSE_LIFTED,
            ("2", 1_001, "C", "T"): LiftedRow("2", 999_002, "C", "T"),
        },
        reference,
    )

    assert check.n_verified == 0
    assert check.n_other_variant == 2
    assert check.n_absent == 0


# ── The reference shapes the checker must accept (issue #284) ────────────────

_REFERENCE_POSITION = ("2", 999_001)


def test_read_reference_alleles_accepts_an_uncommented_alid_header(tmp_path):
    """`read_variant_reference` accepts a tab-separated table whose header is not
    commented, so the checker must too -- it must consume the header once, not
    parse it as a variant."""
    reference = tmp_path / "reference.tsv"
    reference.write_text(
        "alid\tchromosome\tposition\teffect_allele\tother_allele\trsid\n"
        "2:999001:C:T\t2\t999001\tC\tT\trs1\n",
        encoding="utf-8",
    )
    assert read_variant_reference(reference).alids == ["2:999001:C:T"], (
        "the fixture must be a reference `read_variant_reference` accepts"
    )

    pairs = read_reference_alleles(reference, [_REFERENCE_POSITION])

    assert pairs == {_REFERENCE_POSITION: {frozenset({"C", "T"})}}


def test_read_reference_alleles_accepts_a_commented_store_table_header(tmp_path):
    reference = tmp_path / "variants.tsv"
    reference.write_text(
        "#chromosome\tposition\tvariant_index\teffect_allele\tother_allele\talid\trsid"
        "\tsource_alid\n"
        "2\t999001\t0\tC\tT\t2:999001:C:T\t.\t.\n"
        "2\t999002\t1\tA\tC\t2:999002:A:C\t.\t.\n",
        encoding="utf-8",
    )
    assert read_variant_reference(reference).alids == ["2:999001:C:T", "2:999002:A:C"], (
        "the fixture must be a reference `read_variant_reference` accepts"
    )

    pairs = read_reference_alleles(reference, [_REFERENCE_POSITION, ("2", 999_002)])

    assert pairs == {
        _REFERENCE_POSITION: {frozenset({"C", "T"})},
        ("2", 999_002): {frozenset({"A", "C"})},
    }


def test_read_reference_alleles_accepts_an_artifact_header(tmp_path):
    reference = tmp_path / "axis.variant-ref.tsv"
    reference.write_text(
        "#alid\tchromosome\tposition\ta1\ta2\trsid\trouted_source_keys\treoriented_keys\n"
        "2:999001:C:T\t2\t999001\tC\tT\trs1\t2:1000:A:G\t2:1000:A:G\n",
        encoding="utf-8",
    )
    assert read_variant_reference(reference).alids == ["2:999001:C:T"], (
        "the fixture must be a reference `read_variant_reference` accepts"
    )

    pairs = read_reference_alleles(reference, [_REFERENCE_POSITION])

    assert pairs == {_REFERENCE_POSITION: {frozenset({"C", "T"})}}


def test_read_reference_alleles_refuses_an_unmarked_artifact_from_its_header(tmp_path):
    """Issue #354: an artifact from an engine before the record of the lift's
    re-orientation may name a reverse-strand variant on the source's strand
    (`2:999001:A:G` here, where the lift stores `C:T`), so a lift checked
    against it would be checked against the wrong thing. It is refused from its
    header, before any row is read: the second row is not an ALID at all."""
    reference = tmp_path / "old.variant-ref.tsv"
    reference.write_text(
        "#alid\tchromosome\tposition\ta1\ta2\trsid\tsource_keys\n"
        "2:999001:A:G\t2\t999001\tA\tG\trs1\t2:1000:A:G\n"
        "not-an-alid\t2\t999002\tA\tC\t\t2:999:A:C\n",
        encoding="utf-8",
    )

    with pytest.raises(UnmarkedArtifactError, match="extract-variant-reference"):
        read_reference_alleles(reference, [_REFERENCE_POSITION])


def test_read_reference_alleles_accepts_a_plain_alid_list(tmp_path):
    reference = tmp_path / "variants.alid.txt"
    reference.write_text("2:999001:C:T\n2:999002:A:C\n", encoding="utf-8")
    assert read_variant_reference(reference).alids == ["2:999001:C:T", "2:999002:A:C"], (
        "the fixture must be a reference `read_variant_reference` accepts"
    )

    pairs = read_reference_alleles(reference, [_REFERENCE_POSITION])

    assert pairs == {_REFERENCE_POSITION: {frozenset({"C", "T"})}}
