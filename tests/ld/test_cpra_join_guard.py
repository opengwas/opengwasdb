"""The join guard between a Store Release and an LD Store, at clumping (#462; ADR 0108 §9).

A 0.4.0 release's keys are CPRAs with statistics for ALT; a CPRA LD Store's (format 0.3.0) are
the same, on a recorded sequence. A 0.3 release's keys are ALIDs with statistics for A1, which a
sorted LD Store (0.1.0, 0.2.0) answers by translation (ADR 0106 §6). Every other pair is refused
before a key is compared, naming both forms. The releases here are their forms alone, as ogquery
derives them (`ogquery.format.cpra_normal_form`): no builder writes 0.4.0 on this branch yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import build_fixtures as fx
import numpy as np
import pytest
from contract.support import TEST_STORE
from ogquery.format import CpraNormalForm, CpraSequence
from ogquery.genome import ByteGenome

from opengwasdb.clumps import (
    ClumpRefusal,
    _cpra_identity,
    close_ld_stores,
    open_ld_stores,
    require_joinable_store,
)


@dataclass(frozen=True)
class Release:
    """A release as the guard sees it: its form and its name."""

    cpra_normal_form: CpraNormalForm
    release_id: str


#: A 0.3 release's form, derived from its stamp (store-format §21.2).
RELEASE_0_3 = Release(
    CpraNormalForm("snv_sorted_indel_reference_first", "a1", "as_spelt", None), "r3"
)


def release_0_4(digest: str) -> Release:
    """A 0.4.0 release on the sequence of `digest`."""
    return Release(
        CpraNormalForm("ref_alt", "alt", "left_aligned", CpraSequence("GRCh38", digest)), "r4"
    )


@pytest.fixture(scope="module")
def cpra_store(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """The Test Panel built at k = 0 (a CPRA store), and the digest of the genome it records."""
    provenance, out = fx.test_panel_build(0, tmp_path_factory)
    digest = provenance["cpra_normal_form"]["sequence"]["digest"]
    genome = ByteGenome.open(fx.inputs(fx.testdata.panel().pgen).byte_genome)
    assert digest == genome.digest(), "the store records its genome's sequence digest"
    return out, digest


def _opened(location: Path, release: Release | None = None) -> None:
    opened = open_ld_stores({"EUR": location}, reference_assembly="GRCh38", release=release)
    close_ld_stores(opened)


def test_a_0_4_release_joins_a_cpra_ld_store_on_its_sequence(cpra_store: tuple[Path, str]) -> None:
    location, digest = cpra_store
    _opened(location, release_0_4(digest))


def test_a_0_4_release_is_refused_a_cpra_ld_store_on_another_sequence(
    cpra_store: tuple[Path, str],
) -> None:
    location, _ = cpra_store
    with pytest.raises(ClumpRefusal, match="cannot look up release 'r4'"):
        _opened(location, release_0_4("0" * 64))


def test_a_0_4_release_is_refused_a_sorted_ld_store() -> None:
    with pytest.raises(ClumpRefusal, match="signed_for=alt.*signed_for=a1"):
        _opened(TEST_STORE, release_0_4("0" * 64))


def test_a_0_3_release_is_refused_a_cpra_ld_store(cpra_store: tuple[Path, str]) -> None:
    location, _ = cpra_store
    with pytest.raises(ClumpRefusal, match="signed_for=a1.*signed_for=alt"):
        _opened(location, RELEASE_0_3)


def test_a_0_3_release_joins_a_sorted_ld_store_by_translation() -> None:
    _opened(TEST_STORE, RELEASE_0_3)


def test_compute_clumps_judges_the_join_for_a_caller_that_opened_without_the_release(
    cpra_store: tuple[Path, str],
) -> None:
    location, _ = cpra_store
    opened = open_ld_stores({"EUR": location}, reference_assembly="GRCh38")
    try:
        with pytest.raises(ClumpRefusal, match="cannot look up release 'r3'"):
            require_joinable_store(RELEASE_0_3, opened["EUR"])
    finally:
        close_ld_stores(opened)


def test_a_0_4_release_s_rows_are_looked_up_by_their_cpra_untranslated() -> None:
    found = {
        "chromosome": np.array(["1", "1", "1"]),
        "position": np.array([827587, 827587, 100]),
        "ref": np.array(["GGGGCC", "G", "T"]),
        "alt": np.array(["G", "GGGGCC", "C"]),
        "cpra": np.array(["1:827587:GGGGCC:G", "1:827587:G:GGGGCC", "1:100:T:C"]),
    }
    identity = _cpra_identity(found)
    # The deletion and the insertion are two keys, neither ambiguous; the SNV whose REF sorts
    # after its ALT keeps its CPRA, and nothing swaps: r is for ALT on both sides.
    assert identity.key.tolist() == found["cpra"].tolist()
    assert identity.swapped.tolist() == [False, False, False]
    assert identity.ambiguous.tolist() == [False, False, False]
    assert identity.indel.tolist() == [True, True, False]
