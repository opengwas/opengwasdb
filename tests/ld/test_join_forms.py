"""Joining closed chromosomes requires one normal form (ADR 0108 §9; #462).

`StoreWriter.join` assembles an import's single-chromosome stores into one. Each is a CPRA store
(LD Store 0.3.0) whose `cpra_normal_form` names the genome its keys were formed against, or a
sorted store with none. A joined store records one form, so every input's must be the producer's:
a chromosome formed against another genome, or a sorted chromosome beside CPRA ones, is refused
before anything is copied, never published under one digest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ogquery.ld.format.identity import cpra_entry
from ogquery.ld.store import CpraVariants, StoreReader, Variants
from store_copies import R_SCALE, TEST_STORE, sourced, writer_for_test_store

from opengwasdb.ld.store import StoreWriter

ONE, OTHER = "1" * 64, "2" * 64


def _rows(chrom: str) -> Variants:
    """Four of the Test Store's rows on `chrom`, within 3 Mb of each other."""
    reader = StoreReader.open(TEST_STORE)
    every = reader.variants(np.arange(reader.provenance["n_variants"], dtype=np.int64))
    assert isinstance(every, Variants)
    at = np.flatnonzero(every.chrom == chrom)[:4]
    picked = reader.variants(at.astype(np.int64))
    assert isinstance(picked, Variants)
    assert np.ptp(picked.position) <= 3_000_000
    return picked


def _cpra(v: Variants) -> CpraVariants:
    """The rows as a CPRA table: each A1/A2 pair read REF/ALT, a stand-in genome's spelling."""
    keys = [f"{c}:{p}:{a}:{b}" for c, p, a, b in zip(v.chrom, v.position, v.a1, v.a2, strict=True)]
    return CpraVariants(v.chrom, v.position, np.array(keys), v.a1, v.a2, v.a1_frequency)


def _store(path: Path, chrom: str, digest: str | None) -> tuple[Path, dict[str, Any]]:
    """A closed one-chromosome store: a CPRA store on `digest`, or a sorted one for None."""
    rows = _rows(chrom)
    table = rows if digest is None else _cpra(rows)
    writer = writer_for_test_store(path, table)
    r = np.full((4, 4), np.nan)
    r[np.triu_indices(4, k=1)] = np.array([10, -20, 30, 40, -50, 60]) / R_SCALE
    writer.write(writer.cut(0, r))
    given = sourced() if digest is None else sourced(cpra_normal_form=cpra_entry(digest))
    writer.finish(given)
    return path, dict(given)


def test_chromosomes_of_one_form_join(tmp_path: Path) -> None:
    a, given = _store(tmp_path / "a", "21", ONE)
    b, _ = _store(tmp_path / "b", "22", ONE)
    made = StoreWriter.join(tmp_path / "joined", [a, b], given)
    assert made["format_version"] == "0.3.0"
    assert made["cpra_normal_form"]["sequence"]["digest"] == ONE
    assert (tmp_path / "joined" / "variants" / "cpra_index").is_dir()


def test_a_chromosome_formed_against_another_genome_is_refused(tmp_path: Path) -> None:
    a, given = _store(tmp_path / "a", "21", ONE)
    b, _ = _store(tmp_path / "b", "22", OTHER)
    with pytest.raises(ValueError, match="chromosome 22 is of the form"):
        StoreWriter.join(tmp_path / "joined", [a, b], given)
    assert not (tmp_path / "joined").exists(), "nothing was copied"


def test_a_sorted_chromosome_beside_cpra_ones_is_refused(tmp_path: Path) -> None:
    a, given = _store(tmp_path / "a", "21", ONE)
    b, _ = _store(tmp_path / "b", "22", None)
    with pytest.raises(ValueError, match="alleles=sorted"):
        StoreWriter.join(tmp_path / "joined", [a, b], given)
    assert not (tmp_path / "joined").exists(), "nothing was copied"
