"""#252: the variant-side Ragged reads are at-position, and their segments are ordered.

Every query that reaches a Ragged store, or a Hybrid store's Ragged Overflow,
by variant was O(total associations) in time *and* memory: `lookup` decoded every
requested Analysis whole. None of that raised an error -- it just cost tens of
seconds and tens of GB at OGS-00011 scale.

This module pins what the search relies on and what it must not get wrong: a
lookup binary-searches a wide Analysis (reading few chunks), still resolves a
variant at a chunk boundary, and the builder and the validator hold each
Analysis's `variant_index` segment strictly increasing.
"""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from reader_constants import set_reader_constant

# `store_reads` is the chunk-count instrument #253 added: these tests count
# chunk reads at zarr's store rather than trusting a peak-memory number.
from store_reads import chunk_reads

from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.query import query_store
from opengwasdb.store_reader import layout as store_layout
from opengwasdb.store_reader.csr import RaggedCSRReader
from opengwasdb.validation import validate_store
from opengwasdb.validation.rules import sequence as sequence_rules
from tests.ssf_builds import build_ragged_from_ssf

_N_WIDE = 6_000


def _write_wide_ssf(path: Path, *, offset: int) -> None:
    header = (
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\t"
        "standard_error\teffect_allele_frequency\trsid\tvariant_id"
    )
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(header + "\n")
        for row in range(_N_WIDE):
            bp = 1_000 + row * 100 + offset
            z = 8.0 if row == 0 else 0.3  # a threshold-clearing hit per Analysis
            fh.write(
                f"1\t{bp}\tA\tG\t{z * 0.3:.6f}\t0.3\t{0.05 + 0.9 * (row % 9) / 8:.6f}\t"
                f"rs{offset}_{row}\t1:{bp}:A:G\n"
            )


def _write_store_manifest(path: Path) -> None:
    """The two-Analysis overview manifest the fixtures share."""
    path.write_text(
        "analysis_index\tanalysis_id\ttrait_id\ttrait_chr\ttrait_bp\tn\tfiltered_file\t"
        "source_genome_build\n"
        "0\ta\tT0\t1\t1000\t1000\ta.tsv.gz\tGRCh38\n"
        "1\tb\tT1\t1\t2000\t1000\tb.tsv.gz\tGRCh38\n",
        encoding="utf-8",
    )


def _prepare_wide_sources(root: Path) -> tuple[Path, Path]:
    """Write both Analyses' filtered SSF and the shared manifest under `root`."""
    filtered = root / "filtered"
    filtered.mkdir()
    _write_wide_ssf(filtered / "a.tsv.gz", offset=0)
    _write_wide_ssf(filtered / "b.tsv.gz", offset=50)
    manifest = root / "manifest.tsv"
    _write_store_manifest(manifest)
    return filtered, manifest


# ── a lookup binary-searches a wide Analysis instead of scanning it ─────────

#: A small association inner chunk, so an ordinary fixture's Analysis spans
#: many chunks and a scan of one is visibly different from a search of it. The
#: chunk is a per-role seam policy, so it is overridden for the fixture's build
#: and the built arrays carry it from then on.
_SMALL_CHUNK = 100


@pytest.fixture(scope="module")
def wide_small_chunks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A two-Analysis store with 100-element association chunks: ~60 per Analysis."""
    root = tmp_path_factory.mktemp("variant_side_small_chunks")
    filtered, manifest = _prepare_wide_sources(root)
    out = root / "small.opengwasdb"
    with pytest.MonkeyPatch.context() as patch:
        set_reader_constant(patch, store_layout, "ASSOCIATION_SEQUENCE_CHUNK", _SMALL_CHUNK)
        build_ragged_from_ssf(
            manifest, filtered, out, store_id="small", release_id="small",
            allow_unverified_eaf=True, association_coverage="cis_and_signals",
        )
    return out


def _segment_fixture(store: Path, analysis_index: int) -> tuple[zarr.Group, int, int, np.ndarray]:
    root = zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r")
    offsets = np.asarray(root["offsets"][:], dtype=np.int64)
    start, end = int(offsets[analysis_index]), int(offsets[analysis_index + 1])
    vi = np.asarray(root["variant_index"][start:end], dtype=np.int32)
    return root, start, end, vi


def test_lookup_binary_searches_a_wide_analysis(
    wide_small_chunks: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lookup reads O(log) chunks of the requested Analysis, not all of it.

    A genuine segment binary search touches only the chunks the halving visits;
    a windowed scan of the same segment reads every chunk. Three variants in an
    Analysis of ~60 chunks therefore separate the two decisively.
    """
    with query_store(wide_small_chunks) as query:
        root, start, end, vi = _segment_fixture(wide_small_chunks, 1)
        chunk = int(root["variant_index"].chunks[0])
        total_chunks = int(np.ceil((end - start) / chunk))
        assert total_chunks >= 50, "the requested Analysis must be wide to mean anything"
        analysis_id = str(query.analyses_table()[1]["analysis_id"])
        picks = np.linspace(0, len(vi) - 1, 3).astype(int)
        alids = [
            query._variant_axis.by_index(
                int(vi[p]), expect_space=query._variant_axis.index_space
            ).alid
            for p in picks
        ]
        assert len(set(alids)) == 3, "the picks must be distinct"
        with chunk_reads(monkeypatch, ("variant_index",)) as reads:
            result = query.lookup(alids, [analysis_id])
    assert len(result["z"]) == 3, "the three requested variants must be found"
    touched = len(set(reads["variant_index"]))
    assert touched <= 40, f"a scan would read all {total_chunks} chunks; read {touched}"
    assert touched < total_chunks


def _off_by_one_lower_bound(self, lo, hi, target, cache, total):
    """`<=` on the segment tail: a chunk whose last row equals the target is
    skipped to the next chunk, and the boundary row is then missed."""
    size = self.association_chunk
    low, high = lo // size, (hi - 1) // size
    while low < high:
        mid = (low + high) // 2
        tail = self._segment_tail(mid, lo, hi, cache, total)
        if tail <= target:
            low = mid + 1
        else:
            high = mid
    return low


def test_lookup_finds_a_variant_at_a_chunk_boundary(
    wide_small_chunks: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunk's first and last rows resolve; an off-by-one drops the last one."""
    with query_store(wide_small_chunks) as query:
        root, _start, _end, vi = _segment_fixture(wide_small_chunks, 1)
        chunk = int(root["variant_index"].chunks[0])
        analysis_id = str(query.analyses_table()[1]["analysis_id"])
        last_of_chunk = 2 * chunk - 1
        assert last_of_chunk < len(vi)
        assert vi[last_of_chunk] != vi[last_of_chunk + 1], "boundary rows must be distinct"
        boundary_alids = [
            query._variant_axis.by_index(
                int(vi[position]), expect_space=query._variant_axis.index_space
            ).alid
            for position in (last_of_chunk, 2 * chunk)
        ]
        for alid, position in zip(boundary_alids, (last_of_chunk, 2 * chunk), strict=True):
            found = query.lookup([alid], [analysis_id])
            assert found["variant_index"].tolist() == [int(vi[position])], (
                f"the row at flat position {position} (a chunk boundary) must resolve"
            )
    monkeypatch.setattr(RaggedCSRReader, "_chunk_lower_bound", _off_by_one_lower_bound)
    with query_store(wide_small_chunks) as query:
        missed = query.lookup([boundary_alids[0]], [analysis_id])
    assert len(missed["variant_index"]) == 0, (
        "the <=-on-the-chunk-tail off-by-one must miss the chunk's last row"
    )


# ── the builder guarantee the search relies on ──────────────────────────────


def test_writer_refuses_an_unsorted_analysis() -> None:
    """`segment_positions` binary-searches a sorted segment, so it is asserted."""
    writer = RaggedCSRWriter(100)
    with pytest.raises(ValueError, match="sorted ascending by variant_index"):
        writer.add_analysis(
            np.array([5, 9, 7], dtype=np.int32),
            np.zeros(3, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            phenotype_sd=PhenotypeSd.APPLIED,
        )


# ── the ordering invariant is validated on a persisted store ────────────────


@pytest.fixture(scope="module")
def tiny_ragged(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A validated two-Analysis Ragged store; each test mutates its own copy."""
    tmp_path = tmp_path_factory.mktemp("tiny_ragged")
    filtered = tmp_path / "filtered"
    filtered.mkdir()
    header = "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error\n"
    for name, offset in (("a", 0), ("b", 50)):
        with gzip.open(filtered / f"{name}.tsv.gz", "wt", encoding="utf-8") as fh:
            fh.write(header)
            for row in range(20):
                bp = 1_000 + row * 100 + offset
                fh.write(f"1\t{bp}\tA\tG\t0.3\t0.3\n")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "analysis_index\tanalysis_id\ttrait_id\ttrait_chr\ttrait_bp\tn\tfiltered_file\t"
        "source_genome_build\n"
        "0\ta\tT0\t1\t1000\t1000\ta.tsv.gz\tGRCh38\n"
        "1\tb\tT1\t1\t2000\t1000\tb.tsv.gz\tGRCh38\n",
        encoding="utf-8",
    )
    store = tmp_path / "tiny.opengwasdb"
    build_ragged_from_ssf(
        manifest, filtered, store, store_id="tiny", release_id="tiny", allow_unverified_eaf=True,
        association_coverage="cis_and_signals",
    )
    result = validate_store(store)
    assert result.ok, result.errors
    return store


def _second_segment_mutated(tiny: Path, tmp_path: Path, mutate: Any) -> Path:
    """A validated tiny store with the second Analysis's segment rewritten.

    `mutate` receives that segment's `variant_index` and returns what to store
    in its place, so each caller states only the defect it is testing for.
    """
    store = tmp_path / "tiny.opengwasdb"
    shutil.copytree(tiny, store)
    group = zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r+")
    offsets = np.asarray(group["offsets"][:], dtype=np.int64)
    start, end = int(offsets[1]), int(offsets[2])
    assert end - start >= 2, "the second Analysis must hold at least two rows"
    original = np.asarray(group["variant_index"][start:end], dtype=np.int32)
    group["variant_index"][start:end] = mutate(original.copy())
    return store


def test_validation_rejects_an_unsorted_persisted_segment(
    tiny_ragged: Path, tmp_path: Path
) -> None:
    """A persisted segment out of order must fail validation, not answer wrongly."""
    def swap_first_two(segment: np.ndarray) -> np.ndarray:
        segment[0], segment[1] = segment[1], segment[0]
        assert segment[0] > segment[1], "the swap must actually decrease the first row"
        return segment

    store = _second_segment_mutated(tiny_ragged, tmp_path, swap_first_two)

    mutated = validate_store(store)
    assert not mutated.ok, "an unsorted persisted segment must fail validation"
    assert any("non-decreasing" in error for error in mutated.errors), mutated.errors
    assert any("Analysis 1's segment" in error for error in mutated.errors), mutated.errors


def _ordered(
    monkeypatch: pytest.MonkeyPatch, offsets: list[int], values: list[int]
) -> tuple[list[str], int]:
    """The ordering rule alone over `values`, three cells read at a time."""
    monkeypatch.setattr(sequence_rules, "_ORDER_WINDOW", 3)
    errors: list[str] = []
    read = sequence_rules.segment_order_errors(
        {"variant_index": np.array(values, dtype=np.int32)},
        np.array(offsets, dtype=np.int64),
        offsets[-1],
        errors,
        "data.zarr/ragged",
    )
    return errors, read


def test_segment_order_detects_a_cross_window_decrease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decrease at the start of a window is caught by the cell carried across."""
    errors, read = _ordered(monkeypatch, [0, 4], [1, 2, 3, 2])
    assert errors == [
        "data.zarr/ragged/variant_index is not non-decreasing within Analysis 0's "
        "segment: offset 3 holds 2 after 3"
    ], "the first row of the second window is below the first window's last"
    assert read == 4


def test_validation_rejects_a_variant_held_twice_in_one_analysis_slice(
    tiny_ragged: Path, tmp_path: Path
) -> None:
    """One Analysis must not hold two associations at one variant.

    Two ESI entries that lift onto one canonical variant put the same
    `variant_index` in one segment. The segment stays non-decreasing, so the
    ordering rule passes it, and the top-hit index can only show it when the
    duplicated variant happens to clear a p-value tier. The CSR rule must
    catch it wherever it is, naming the Analysis.
    """
    def repeat_last(segment: np.ndarray) -> np.ndarray:
        segment[-1] = segment[-2]
        assert np.all(np.diff(segment) >= 0), (
            "the mutation must keep the segment non-decreasing, so only the "
            "duplicate rule can catch it"
        )
        return segment

    store = _second_segment_mutated(tiny_ragged, tmp_path, repeat_last)

    mutated = validate_store(store)
    assert not mutated.ok, "a duplicated variant in a segment must fail validation"
    assert any(
        "data.zarr/ragged/variant_index" in error and "repeats variant" in error
        for error in mutated.errors
    ), mutated.errors
    assert any("Analysis 1's segment" in error for error in mutated.errors), mutated.errors
