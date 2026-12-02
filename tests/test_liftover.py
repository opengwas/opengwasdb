"""Tests for opengwasdb.build.liftover."""

from __future__ import annotations

import pytest
from liftover_fixtures import (
    STRAND_CHAIN_SIZE,
    write_two_strand_chain,
)

from opengwasdb.build.liftover import (
    LiftedAlleleMismatchError,
    LiftedRow,
    LiftoverFailureError,
    build_liftover_lookup,
    lifted_rows,
    require_lifted_alleles_match_reference,
)


def test_build_liftover_lookup_accepts_chr_prefixed_input():
    variants = [("chr1", 100_000, "A", "G")]
    result = build_liftover_lookup(variants)
    assert len(result) == 1
    # Key in dict preserves original form
    assert ("chr1", 100_000, "A", "G") in result


def test_build_liftover_lookup_raises_when_failure_rate_exceeds_threshold():
    # Both positions in a known gap so both should fail.
    # hg19 1:200000 and 1:300000 both fail liftover.
    variants = [
        ("1", 200_000, "A", "G"),
        ("1", 300_000, "C", "T"),
    ]
    with pytest.raises(LiftoverFailureError, match="failure rate"):
        build_liftover_lookup(variants, failure_threshold=0.01)


# ── The mapping strand (issue #284) ───────────────────────────────────────────
#
# A chain block has an orientation, and on a reverse-strand block the source's
# alleles are read on the other strand of the target. The expected values below
# are the chain fixture's own arithmetic -- `write_two_strand_chain` mirrors
# chr2 (1-based p -> STRAND_CHAIN_SIZE - p + 1) and leaves chr3 alone -- not a
# reading of the code under test.


# ── An indel is refused, never placed by its first base (#479, ADR 0108 §3) ──
#
# `write_two_strand_chain` mirrors chr2: hg19 2:1000 is hg38 2:999001. The insertion
# A>AG there is, on the reverse strand, the insertion of C *before* the image of its
# anchor, so its VCF spelling is anchored at 2:999000. A one-base lift gives
# 2:999001:T:TC instead: the anchor's image, complemented and not reversed.


# ── A multi-base substitution is placed by its span (#479) ────────────────────
#
# hg19 2:1000-1001 reads `AC`; the reverse-strand block mirrors 1000 to 999001 and
# 1001 to 999000, so on GRCh38 the substitution starts at 999000 and reads, left to
# right, the complement of 1001 then of 1000: `GT`, with `GT` becoming `AC`. A
# one-base lift gave 2:999001 with `TG`/`CA`, complemented and not reversed.


# ── A multi-base pair checked on the other strand (#479) ─────────────────────
#
# hg19 2:1000-1001 `AA`>`CG` lands on the reverse-strand block at hg38 2:999000-999001,
# where it reads `TT`>`CG`: each allele reverse-complemented. `CG` reads the same either
# way; `AA` makes the pair asymmetric, so complementing without reversing gives `TT` and
# `GC`, a pair the target does not carry at that span.

_SUBSTITUTION_SOURCE = ("2", 1_000, "AA", "CG")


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


