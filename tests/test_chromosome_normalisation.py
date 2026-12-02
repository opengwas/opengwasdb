"""Canonical chromosome identity across source spelling conventions (issue #216)."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from opengwasdb.store_reader.identity import VariantNormalisationError, normalise_chromosome


def test_normalise_chromosome_aliases_closed_non_autosomal_sets() -> None:
    """Every spelling of X, Y and the mitochondrion is one chromosome, and the
    autosomes are left as they are."""
    sets = [
        (("23", "X", "x", "chrX", "chrx", "chr23"), "X"),
        (("24", "Y", "y", "chrY", "chry", "chr24"), "Y"),
        (("25", "26", "M", "m", "MT", "mt", "chrM", "chrMT", "chr25", "chr26"), "MT"),
    ]
    for spellings, canonical in sets:
        assert {normalise_chromosome(spelling) for spelling in spellings} == {canonical}
    assert [normalise_chromosome(str(number)) for number in range(1, 23)] == [
        str(number) for number in range(1, 23)
    ]


def test_normalise_chromosome_rejects_labels_outside_the_closed_numeric_set() -> None:
    for invalid in ("", "chr", "0", "27", "chr27"):
        with pytest.raises(VariantNormalisationError, match="chromosome"):
            normalise_chromosome(invalid)


def _write_ssf(path: Path, chromosome: str) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(
            "chromosome\tbase_pair_location\teffect_allele\tother_allele\t"
            "beta\tstandard_error\teffect_allele_frequency\n"
            f"{chromosome}\t100\tG\tA\t1.0\t0.5\t0.25\n"
        )
