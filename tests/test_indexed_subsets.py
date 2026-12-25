"""Indexed Variant Subsets: build, atomic publication, and standalone validation.

Issue #264 implements the storage/lifecycle half of ADR 0061: one full-statistic,
all-Analysis Observed-Only Dense index, built atomically and validated against
the primary planes. Query integration is #265 and Reference-Completed support is
#266, so neither is exercised here.

The fixture is deliberately rich enough to reach every class the writer and the
validator must handle: a present cell and a missing one, a Z overflow cell, an
EAF exception and an SE exception. The suite asserts each of those exists in the
*primary* store before it asserts anything the index does with it -- a fixture
that never reaches the broken path proves nothing (CONTRIBUTING.md, "A test that
cannot fail is worse than no test").

Corruption tests are the one place a test reaches into the index's Zarr group:
the thing under test is precisely that a hand-damaged group fails validation, so
there is no API that could produce the damage. They run the `subsets.indexed`
rule alone; one clean Store is held to the whole validator.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import zarr
from dense_sources import build_dense_from_records
from legacy_fixtures import relayout_as_0_1_0

from opengwasdb.layouts.dense.build import NormalisedAssociation
from opengwasdb.layouts.dense.indexed_subsets import (
    DEFAULT_BAND_CELLS,
    IndexedSubsetExistsError,
    VariantListError,
    _validation_sample,
    build_indexed_subset,
    read_variant_list,
    remove_indexed_subset,
    validate_indexed_subsets,
)
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store_reader import layout as store_layout
from opengwasdb.store_reader.encoding.planes import DenseEafPlane, DenseSePlane, DenseZPlane
from opengwasdb.store_reader.indexed import (
    INDEXED_SUBSETS_GROUP,
    IndexedSubsetError,
    IndexedSubsetNameError,
    IndexedSubsetStaleError,
    open_indexed_subset,
    parse_indexed_subset_name,
)
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation import validate_store
from opengwasdb.variants import CanonicalVariant

N_VARIANTS = 320
N_ANALYSES = 4
#: Variants whose cells reach the special paths below. Small indices keep the
#: fixture cheap; the point is that the classes exist, not how many of them.
OVERFLOW_VARIANT = 5
MISSING_VARIANT = 11
EAF_EXCEPTION_VARIANT = 20
SE_EXCEPTION_VARIANT = 30
#: A canonical ALID that is not in the store at all.
ABSENT_ALID = "1:999999:A:G"
#: The validation rule the corruption tests run.
INDEXED = "subsets.indexed"


def alid(variant_index: int) -> str:
    return f"1:{variant_index + 1}:A:G"


def _fixture_records() -> list[NormalisedAssociation]:
    freqs = np.linspace(0.05, 0.95, N_VARIANTS, dtype=np.float32)
    records: list[NormalisedAssociation] = []
    for col in range(N_ANALYSES):
        analysis_id = f"a{col}"
        # log(se) tracks the MAF-predicted value, which is what makes the plan
        # residual-code `se`; the wobble keeps it off the exact model.
        se = np.exp(
            (-3.0 + col * 0.2)
            - 0.5 * np.log(2 * freqs * (1 - freqs))
            + 0.10 * np.sin(np.arange(N_VARIANTS) * (0.07 + col * 0.01))
        ).astype(np.float32)
        eaf = freqs.copy()
        z = np.full(N_VARIANTS, 1.0 + 0.1 * col, dtype=np.float64)
        z[OVERFLOW_VARIANT] = 100.0 + col  # beyond int16 fixed-point range
        if col == 0:
            z[MISSING_VARIANT] = np.nan
            se[MISSING_VARIANT] = np.nan
            eaf[MISSING_VARIANT] = np.nan
        if col == 1:
            eaf[EAF_EXCEPTION_VARIANT] = 0.999  # far from every baseline
        if col == 2:
            se[SE_EXCEPTION_VARIANT] = 0.0  # no logit, so an exact exception
        for row in range(N_VARIANTS):
            records.append(
                NormalisedAssociation(
                    analysis_id=analysis_id,
                    variant=CanonicalVariant("1", row + 1, "A", "G"),
                    z=float(z[row]),
                    se=None if np.isnan(se[row]) else float(se[row]),
                    eaf=None if np.isnan(eaf[row]) else float(eaf[row]),
                )
            )
    return records


def build_rich_store(store: Path) -> Path:
    """Build the rich Observed-Only Dense release the writer and query suites share.

    Extracted from the `rich_store` fixture so #265's query suite can build its
    own indexed copy without copying the fixture body (and so the two cannot
    drift into subtly different releases).
    """
    build_dense_from_records(
        _fixture_records(),
        store,
        store_id="idx-fixture",
        release_id="observed-v1",
        reference_assembly="GRCh38",
        chunk_shape=(100, N_ANALYSES),
    )
    return store


@pytest.fixture(scope="module")
def rich_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_rich_store(tmp_path_factory.mktemp("indexed") / "rich.opengwasdb")


def _write_standard_variant_list(path: Path) -> Path:
    """Write the shared unsorted list with present, absent, and blank entries."""
    alids = [
        alid(SE_EXCEPTION_VARIANT),
        alid(OVERFLOW_VARIANT),
        alid(200),
        alid(MISSING_VARIANT),
        alid(EAF_EXCEPTION_VARIANT),
        alid(42),
        ABSENT_ALID,
    ]
    path.write_text("\n".join(alids) + "\n\n", encoding="utf-8")
    return path


@pytest.fixture
def variant_list(tmp_path: Path) -> Path:
    return _write_standard_variant_list(tmp_path / "subset.alid.txt")


@pytest.fixture(scope="module")
def _indexed_store_seed(
    tmp_path_factory: pytest.TempPathFactory, rich_store: Path
) -> Path:
    root = tmp_path_factory.mktemp("indexed-subset-published")
    store = shutil.copytree(rich_store, root / "store.opengwasdb")
    variant_list = _write_standard_variant_list(root / "subset.alid.txt")
    _build(store, "hm3", variant_list)
    return store


@pytest.fixture
def indexed_store(tmp_path: Path, _indexed_store_seed: Path) -> Path:
    """A private copy of the common published subset used by corruption tests."""
    return shutil.copytree(_indexed_store_seed, tmp_path / "store.opengwasdb")


def _root(store: Path) -> zarr.Group:
    return zarr.open_group(str(store / "data.zarr"), mode="r")


def _index_group(store: Path, name: str) -> zarr.Group:
    return zarr.open_group(
        str(store / "data.zarr" / INDEXED_SUBSETS_GROUP / name), mode="r+"
    )


def _build(
    store: Path,
    name: str,
    variant_list: Path,
    *,
    reference_assembly: str = "GRCh38",
    overwrite: bool = False,
    band_cells: int = DEFAULT_BAND_CELLS,
) -> Path:
    build_indexed_subset(
        store,
        name,
        variant_list,
        reference_assembly=reference_assembly,
        overwrite=overwrite,
        band_cells=band_cells,
        n_workers=1,
    )
    return store


def _errors_for(store: Path) -> list[str]:
    return validate_store(store, rules={INDEXED}).errors


# ── Input contract ──────────────────────────────────────────────────────────


def test_subset_name_grammar_rejects_staging_and_internal_names() -> None:
    assert parse_indexed_subset_name("hm3-eur.v1") == "hm3-eur.v1"
    for bad in (".tmp", ".name.tmp.1", "a/b", "", "..", " leading", "trailing "):
        with pytest.raises(IndexedSubsetNameError):
            parse_indexed_subset_name(bad)


def test_read_variant_list_rejects_malformed_lines(tmp_path: Path) -> None:
    path = tmp_path / "bad.txt"
    path.write_text("1:100:A:G\nnot-an-alid\n", encoding="utf-8")
    with pytest.raises(VariantListError, match="canonical ALID"):
        read_variant_list(path)


def test_read_variant_list_counts_only_nonblank_lines_and_hashes_bytes(tmp_path: Path) -> None:
    path = tmp_path / "list.txt"
    raw = "1:100:A:G\n\n1:200:A:G\n"
    path.write_text(raw, encoding="utf-8")
    parsed = read_variant_list(path)
    assert parsed.alids == ("1:100:A:G", "1:200:A:G")
    assert parsed.sha256 == hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_build_rejects_assembly_mismatch(rich_store: Path, variant_list: Path) -> None:
    with pytest.raises(ValueError, match="assembly"):
        build_indexed_subset(
            rich_store, "mismatch", variant_list, reference_assembly="GRCh37", n_workers=1
        )


def test_build_rejects_zero_match(tmp_path: Path, rich_store: Path) -> None:
    only_absent = tmp_path / "absent.txt"
    only_absent.write_text(ABSENT_ALID + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no Store variants"):
        build_indexed_subset(
            rich_store, "empty", only_absent, reference_assembly="GRCh38", n_workers=1
        )


# ── Build ───────────────────────────────────────────────────────────────────


def test_decoded_index_values_equal_the_primary_planes(_indexed_store_seed: Path) -> None:
    """Every cell the index holds decodes to the primary plane's value.

    The fixture must reach a Z overflow, an EAF and an SE exception in the primary
    release and carry each into the index, or the equality proves nothing.
    """
    store = _indexed_store_seed
    encoding = StoreManifest.load(store).encoding
    assert encoding.z.is_fixed_point and encoding.eaf.is_residual and encoding.se.is_residual
    root = _root(store)
    for side_table in ("z_overflow_index", "eaf_exception_index", "se_exception_index"):
        assert len(root[side_table][:]) > 0, f"the fixture must reach {side_table}"
    subset = open_indexed_subset(store, "hm3")
    assert subset.variant_index.tolist() == [
        OVERFLOW_VARIANT, MISSING_VARIANT, EAF_EXCEPTION_VARIANT, SE_EXCEPTION_VARIANT, 42, 200
    ]
    assert (subset.requested_count, subset.resolved_count, subset.absent_count) == (7, 6, 1)
    assert subset.n_z_overflow > 0 and subset.n_eaf_exceptions > 0 and subset.n_se_exceptions > 0

    z_plane = DenseZPlane.open(root, encoding)
    eaf_plane = DenseEafPlane.open(root, encoding)
    se_plane = DenseSePlane.open(root, encoding)
    for analysis_index in range(N_ANALYSES):
        decoded = subset.decode_analysis(analysis_index, expect_space=subset.index_space)
        primary_eaf = eaf_plane.read_column(analysis_index).values
        primary_z = z_plane.column(analysis_index)[subset.variant_index]
        primary_se = se_plane.column(analysis_index, eaf=primary_eaf)[subset.variant_index]

        np.testing.assert_array_equal(decoded.z, primary_z, err_msg=f"z col {analysis_index}")
        np.testing.assert_array_equal(decoded.se, primary_se, err_msg=f"se col {analysis_index}")
        np.testing.assert_array_equal(
            decoded.eaf, primary_eaf[subset.variant_index], err_msg=f"eaf col {analysis_index}"
        )


# ── Atomic lifecycle ────────────────────────────────────────────────────────


def test_same_name_concurrent_builds_yield_one_winner(
    tmp_path: Path, rich_store: Path, variant_list: Path
) -> None:
    store = shutil.copytree(rich_store, tmp_path / "store.opengwasdb")
    # Publish and remove once so the namespace group exists before the race:
    # creating the namespace is not what this test is about.
    _build(store, "warmup", variant_list)
    remove_indexed_subset(store, "warmup")

    outcomes: list[object] = []
    barrier = threading.Barrier(2)

    def worker() -> None:
        barrier.wait()
        try:
            _build(store, "race", variant_list)
            outcomes.append("won")
        except IndexedSubsetExistsError as exc:
            outcomes.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert outcomes.count("won") == 1, outcomes
    assert sum(isinstance(item, IndexedSubsetExistsError) for item in outcomes) == 1
    assert validate_store(store).ok, "the clean control: the whole validator passes it"


# ── Output write amplification ──────────────────────────────────────────────


def test_output_v2_chunks_are_encoded_once(
    tmp_path: Path, rich_store: Path, variant_list: Path
) -> None:
    """#270: a deliberately tiny band must not make the writer re-encode an output file."""
    legacy = relayout_as_0_1_0(rich_store, tmp_path / "legacy.opengwasdb")
    with store_arrays.count_shard_writes(record_bytes=False) as recorder:
        _build(legacy, "hm3", variant_list, band_cells=8)
    counts = recorder.v2_chunk_writes()
    planes = {name: counts[name] for name in ("z", "se", "eaf") if name in counts}
    assert planes, "the fixture must write at least one statistic plane"
    for plane, chunks in planes.items():
        assert chunks, f"{plane} must have at least one physical file"
        assert max(chunks.values()) == 1, f"index {plane} rewrote a physical file"


def test_a_build_on_workers_writes_the_one_process_build(
    tmp_path: Path, rich_store: Path, variant_list: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 post: `build-indexed-subset` copies the planes and re-keys the side tables across
    forked workers (hm3 on OGS-00011 ran 5,331 s in one process, holding the EAF exception
    table's 2.02 G entries whole), and writes what one process does, file for file: every
    array and every attribute but the build's time. Units of a few cells and windows of one
    entry put the planes and the Z overflow table on more than one worker.

    The planes are stored in inner chunks two Analyses wide in shards of four: a tile is
    whole inner chunks, never fewer Analyses than one, so the workers read each chunk the
    subset's rows touch once (#599 workers review: 62-Analysis tiles over OGS-00011's
    64-wide chunks read hm3's chunks twice), however small the band budget."""
    import json

    from read_counts import counted_reads, rechunked
    from store_reads import reads_in_every_process

    from opengwasdb.layouts.dense import indexed_subsets

    planes = ("z", "se", "eaf")
    one, many = (rechunked(shutil.copytree(rich_store, tmp_path / f"{name}.opengwasdb"),
                           (160, 4), (80, 2), planes=planes, group_path="data.zarr")
                 for name in ("one", "many"))
    monkeypatch.setattr(indexed_subsets, "EXCEPTION_TABLE_WINDOW", 1)
    options = {"reference_assembly": "GRCh38", "band_cells": 8}
    build_indexed_subset(one, "hm3", variant_list, **options, n_workers=1)
    root = _root(rich_store)
    assert root["z_overflow_index"].shape[0] > 2, "fixture: a Z overflow table of windows"
    with (reads_in_every_process(monkeypatch, tmp_path / "reads") as reads,
          counted_reads(monkeypatch, tmp_path / "chunks") as chunks):
        build_indexed_subset(many, "hm3", variant_list, **options, n_workers=3)
    rows = np.asarray(_index_group(many, "hm3")["variant_index"][:])
    touched = {(int(r) // 80, c) for r in rows for c in (0, 1)}
    assert len({row for row, _ in touched}) > 1, "fixture: the subset spans row chunks"
    for name in planes:
        assert chunks.chunk_reads(many, f"data.zarr/{name}", workers_only=True) == (
            dict.fromkeys(touched, 1)), name

    def files(store: Path) -> dict[str, bytes]:
        group = store / "data.zarr" / INDEXED_SUBSETS_GROUP / "hm3"
        found = {str(p.relative_to(group)): p.read_bytes()
                 for p in sorted(group.rglob("*")) if p.is_file()}
        attrs = json.loads(found.pop("zarr.json"))
        attrs["attributes"].pop("created_at")
        return {**found, "zarr.json": json.dumps(attrs, sort_keys=True).encode()}

    written = files(one)
    assert len(written) > 8, "fixture: the planes, tables and metadata"
    assert files(many) == written
    primary = _root(many)
    planes_read = {read.pid for name in planes
                   for read in reads.get(str(primary[name].store_path), [])}
    assert len(planes_read - {os.getpid()}) > 1, f"the planes were read by {planes_read}"
    for name in ("z_overflow_index", "z_overflow_value"):
        readers = {read.pid for read in reads.get(str(primary[name].store_path), [])}
        assert len(readers) > 1, f"{name} was read by {readers}"
    # The workers' reads of the table are windows; the parent's whole read of it is the
    # publication gate's check of what they wrote (`_check_remapped_table`).
    workers = [read for read in reads.get(str(primary["z_overflow_index"].store_path), [])
               if read.pid != os.getpid()]
    assert workers and all(read.rows is not None and read.rows[1] - read.rows[0] == 1
                           for read in workers), workers


def test_a_side_table_is_merged_from_sorted_runs_in_bounded_ranges(
    tmp_path: Path, rich_store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 workers review: a side table's windows are re-keyed and sorted by their workers
    and spilled, and the parent merges them a range of keys at a time, never holding more
    than a window's entries (`EXCEPTION_TABLE_WINDOW`) whatever the subset's size: the hm3
    subset's 29.5 M EAF exceptions were sorted whole in the parent, and one covering
    OGS-00011's axis would have held 2.02 G (60 GiB). The table is the one a whole-table
    re-key gives (`_remap_side_table`), and the spilled runs are gone after."""
    from opengwasdb.layouts.dense import indexed_subsets
    from opengwasdb.store_reader.encoding.codec import ZOverflowTable

    monkeypatch.setattr(indexed_subsets, "EXCEPTION_TABLE_WINDOW", 1)
    root = _root(rich_store)
    n_analyses = int(root["z"].shape[1])
    subset = np.array([OVERFLOW_VARIANT, MISSING_VARIANT, EAF_EXCEPTION_VARIANT, 42, 200])
    names = ("z_overflow_index", "z_overflow_value")
    expected = indexed_subsets._remap_side_table(
        np.asarray(root[names[0]][:]), np.asarray(root[names[1]][:]), subset, n_analyses)
    assert len(expected[0]) > 2, "fixture: a table of several entries at the subset"
    parent, held = os.getpid(), []
    by_key = indexed_subsets._by_key

    def recorded(index: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if os.getpid() == parent:
            held.append(len(index))
        return by_key(index, value)

    monkeypatch.setattr(indexed_subsets, "_by_key", recorded)
    staged = tmp_path / "staged"
    group = store_arrays.open_group_for_write(staged, "w")
    source = indexed_subsets._SideSource(
        root, indexed_subsets._SubsetPaths(rich_store, staged, 3), n_workers=2)
    indexed_subsets._remap_and_write(group, source, ZOverflowTable, *names, subset, n_analyses)
    written = zarr.open_group(str(staged), mode="r")
    assert np.array_equal(written[names[0]][:], expected[0])
    assert np.array_equal(written[names[1]][:], expected[1])
    assert held and max(held) <= 1, f"the parent sorted {held} entries at once"
    assert not [p for p in staged.iterdir() if p.name.startswith(".")], "runs removed"


def test_merged_runs_keep_equal_keys_in_table_order() -> None:
    """A merge of sorted runs in ranges of keys is the runs joined in table order and
    sorted once, stably: equal keys in run order, then within their run's order, and no
    range holds more than its budget unless it is one key."""
    from opengwasdb.layouts.dense import indexed_subsets

    rng = np.random.default_rng(3)
    joined: list[tuple[np.ndarray, np.ndarray]] = []
    runs = []
    for run in range(5):
        keys = rng.integers(0, 40, size=int(rng.integers(0, 30)))
        values = (run * 1000 + np.arange(len(keys))).astype(np.float32)
        joined.append((keys, values))
        runs.append(indexed_subsets._by_key(keys, values))
    want = indexed_subsets._by_key(*indexed_subsets._joined(joined))
    ranges = list(indexed_subsets._merged_runs(runs, 6))
    keys = np.concatenate([k for k, _ in ranges])
    assert len(set(keys.tolist())) < len(keys), "fixture: equal keys across runs"
    assert np.array_equal(keys, want[0])
    assert np.array_equal(np.concatenate([v for _, v in ranges]), want[1])
    assert all(len(k) <= 6 or len(set(k.tolist())) == 1 for k, _ in ranges)


def test_the_gate_walks_the_eaf_table_across_the_workers(
    tmp_path: Path, rich_store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 post: a build's publication gate walks the release's EAF exception table for
    the subset's cells across the build's workers (one process walked OGS-00011's 2.02 G
    entries in 425 s), a window a worker, and finds the cells one process does."""
    from store_reads import reads_in_every_process

    from opengwasdb.layouts.dense import indexed_subsets

    store = shutil.copytree(rich_store, tmp_path / "store.opengwasdb")
    group = zarr.open_group(str(store / "data.zarr"), mode="r+")
    n_variants, n_analyses = group["z"].shape
    rng = np.random.default_rng(7)
    keys = np.unique(rng.integers(0, n_variants * n_analyses, 50)).astype(np.int64)
    group.create_array("eaf_exception_index", data=keys, overwrite=True)
    group.create_array("eaf_exception_value", data=rng.random(len(keys)).astype(np.float32),
                       overwrite=True)
    subset = np.unique(keys // n_analyses)[::2]
    monkeypatch.setattr(indexed_subsets, "EXCEPTION_TABLE_WINDOW", 4)
    root = zarr.open_group(str(store / "data.zarr"), mode="r")
    alone = indexed_subsets._subset_eaf_cells(root, subset, n_analyses)
    assert 0 < len(alone[0]) < len(keys), "fixture: some of the table's cells, not all"
    with reads_in_every_process(monkeypatch, tmp_path / "reads") as reads:
        walked = indexed_subsets._subset_eaf_cells(
            root, subset, n_analyses, indexed_subsets._TableWalk(store, 3))
    assert all(np.array_equal(a, b) for a, b in zip(walked, alone, strict=True))
    table = [read for read in reads.get(str(root["eaf_exception_index"].store_path), [])]
    assert len({read.pid for read in table}) > 1, table
    assert all(read.rows is not None and read.rows[1] - read.rows[0] <= 4 for read in table)


def test_v2_chunk_key_parser_rejects_v3_shard_keys() -> None:
    assert store_arrays.v2_chunk_array_key("z/0.0") == "z"
    assert store_arrays.v2_chunk_array_key("indexed_subsets/hm3/z/1.2") == (
        "indexed_subsets/hm3/z"
    )
    assert store_arrays.v2_chunk_array_key("z/c/0/0") is None
    assert store_arrays.v2_chunk_array_key("z/c/0") is None
    assert store_arrays.v2_chunk_array_key("z/.zarray") is None
    assert store_arrays.v2_chunk_array_key("zarr.json") is None


# ── Sampled publication gate and the exhaustive audit (#270) ────────────────

#: More variants than one Indexed Variant Subset inner chunk (65,536), so the
#: Analysis-major planes span more than one chunk without being a real corpus.
BIG_VARIANTS = 65_600


def test_sample_covers_write_unit_and_inner_chunk_boundaries() -> None:
    """A v3 sample anchors the shard boundary and a distinct inner chunk."""
    write_unit = 1_048_576
    inner_chunk = 65_536
    sample = _validation_sample(
        {"input_sha256": "ab" * 32},
        n_analyses=8,
        n_subset=4 * write_unit,
        write_unit=write_unit,
        inner_chunk=inner_chunk,
    )
    slots = {int(slot) for slot in sample.slots}
    assert write_unit in slots, "the physical write-unit boundary must be sampled"
    inner_only = {
        slot for slot in slots if slot % write_unit != 0 and slot % inner_chunk == 0
    }
    assert inner_only, "the inner-chunk spread must reach a non-shard boundary"
    assert sample.cells < 1_200
    assert "physical write-unit boundaries" in sample.strategy
    assert "inner-chunk boundaries" in sample.strategy


def test_build_sample_refuses_a_chunk_boundary_corruption(tmp_path: Path) -> None:
    """A corruption at a physical output boundary must fail the build sample.

    The sample deliberately includes the slot before each output boundary and
    the first slot after it, so an off-by-one or chunk-remap defect is caught
    even though the build no longer decodes the whole matrix.
    """
    store = tmp_path / "big.opengwasdb"
    build_dense_from_records(
        [
            NormalisedAssociation(
                "a", CanonicalVariant("1", row + 1, "A", "G"), z=float((row % 7) - 3), se=0.2
            )
            for row in range(BIG_VARIANTS)
        ],
        store,
        store_id="big",
        release_id="r",
        reference_assembly="GRCh38",
        chunk_shape=(1000, 1),
    )
    listing = tmp_path / "big.alid.txt"
    listing.write_text("\n".join(f"1:{row + 1}:A:G" for row in range(BIG_VARIANTS)) + "\n")
    _build(store, "big", listing)
    group = _index_group(store, "big")
    values = np.asarray(group["z"][:])
    boundary = store_layout.INDEXED_SUBSET_CHUNK
    assert boundary < values.shape[1], "the fixture must have a second output unit"
    values[0, boundary] = values[0, boundary] + 1
    group["z"][:] = values

    root = _root(store)
    n_variants, n_analyses = (int(size) for size in root["z"].shape)
    manifest = StoreManifest.load(store)
    for exhaustive in (False, True):
        errors: list[str] = []
        validate_indexed_subsets(
            store, root, manifest, n_variants, n_analyses, errors, exhaustive=exhaustive
        )
        assert any("z values" in error for error in errors), (exhaustive, errors)


# ── Standalone validation ───────────────────────────────────────────────────


def _namespace(store: Path) -> zarr.Group:
    return zarr.open_group(str(store / "data.zarr" / INDEXED_SUBSETS_GROUP), mode="r+")


def _recreate_array(
    group: zarr.Group,
    name: str,
    *,
    chunks: tuple[int, ...],
    shards: tuple[int, ...] | None = None,
    dtype: str | None = None,
) -> None:
    """Replace an index array with the same data in an explicitly wrong layout.

    This keeps the damaged group readable and lets the rule under test be the one
    that fails rather than a decode error.
    """
    data = np.asarray(group[name][:])
    if dtype is not None:
        data = data.astype(dtype)
    del group[name]
    group.create_array(name, data=data, chunks=chunks, shards=shards)


def _set(name: str, edit: Callable[[np.ndarray], None]) -> Callable[[Path], None]:
    """A damage that rewrites the `hm3` group's array `name` in place."""

    def damage(store: Path) -> None:
        group = _index_group(store, "hm3")
        values = np.asarray(group[name][:])
        edit(values)
        group[name][:] = values

    return damage


def _bump(values: np.ndarray) -> None:
    values[(0,) * values.ndim] += 1


def _missingness(store: Path) -> None:
    """Mark one present z cell missing without se, and one se cell without z."""
    _set("z", lambda v: v.__setitem__((0, 1), -32768))(store)
    _set("se", lambda v: v.__setitem__((2, 2), -128))(store)


def _zero_variants(store: Path) -> None:
    group = _index_group(store, "hm3")
    del group["variant_index"]
    group.create_array("variant_index", shape=(0,), chunks=(1,), shards=(1,), dtype="int32")
    group.attrs["n_subset_variants"] = 0


def _float16_se(store: Path) -> None:
    group = _index_group(store, "hm3")
    n_analyses, n_subset = (int(size) for size in group["se"].shape)
    del group["se"]
    group.create_array(
        "se", shape=(n_analyses, n_subset), chunks=(1, n_subset), shards=(1, n_subset),
        dtype="float16",
    )


def _mis_chunked_baseline(store: Path) -> None:
    group = _index_group(store, "hm3")
    n_subset = int(group.attrs["n_subset_variants"])
    _recreate_array(group, "eaf_baseline", chunks=(1,), shards=(n_subset,))


def _float_variant_index(store: Path) -> None:
    group = _index_group(store, "hm3")
    n_subset = int(group.attrs["n_subset_variants"])
    _recreate_array(
        group, "variant_index", chunks=(n_subset,), shards=(n_subset,), dtype="float32"
    )


def _surprise_array(store: Path) -> None:
    _index_group(store, "hm3").create_array(
        "surprise", shape=(1,), chunks=(1,), shards=(1,), dtype="int16"
    )


def _stray_file(store: Path) -> None:
    (store / "data.zarr" / INDEXED_SUBSETS_GROUP / "stray.txt").write_text("not a group")


def _out_of_bounds(values: np.ndarray) -> None:
    values[-1] = 10_000_000


#: (damage, a phrase validation must report, a phrase opening the subset must
#: raise -- or None where the read seam leaves the content to `validate`).
CORRUPTIONS: dict[str, tuple[Callable[[Path], None], str, str | None]] = {
    "temporary group": (
        lambda s: _namespace(s).create_group(".hm3.tmp.1234.abcd"), "temporary", None
    ),
    "stray entry": (_stray_file, "stray.txt", None),
    "explicit empty group": (
        lambda s: _namespace(s).create_group("empty"), "explicit empty group", None
    ),
    "unknown array": (_surprise_array, "surprise", None),
    "unsorted indices": (
        _set("variant_index", lambda v: v.__setitem__(slice(None), [5, 5, 11, 20, 30, 42])),
        "sorted",
        None,
    ),
    "out-of-bounds index": (_set("variant_index", _out_of_bounds), "bounds", None),
    "zero variants": (_zero_variants, "contains no variants", None),
    "z/se missingness": (_missingness, "missingness", None),
    "se value": (_set("se", _bump), "se values", None),
    "eaf baseline": (_set("eaf_baseline", _bump), "eaf_baseline", None),
    "se dtype": (_float16_se, "dtype", None),
    "mis-chunked side array": (_mis_chunked_baseline, "eaf_baseline", "eaf_baseline"),
    "float variant index": (_float_variant_index, "int32", "int32"),
}


@pytest.mark.parametrize("corruption", list(CORRUPTIONS))
def test_validation_rejects_a_damaged_subset(indexed_store: Path, corruption: str) -> None:
    damage, reported, refused = CORRUPTIONS[corruption]
    damage(indexed_store)

    errors = _errors_for(indexed_store)
    assert any(reported in error for error in errors), errors
    if refused is not None:
        with pytest.raises(IndexedSubsetError, match=refused) as excinfo:
            open_indexed_subset(indexed_store, "hm3")
        # A 1-D per-variant side array's mismatch must not claim a one-row rule.
        assert "Analysis row" not in str(excinfo.value)
        assert not any("Analysis row" in error for error in errors), errors


def test_a_defect_in_one_subset_does_not_hide_another_subsets(
    indexed_store: Path, variant_list: Path
) -> None:
    """Each published subset is judged on its own findings (issue #55).

    `a1` sorts before `hm3`; a missing attribute on it used to stop `hm3`'s
    value comparison, so `hm3`'s corrupted value went unreported.
    """
    store = _build(indexed_store, "a1", variant_list)
    del _index_group(store, "a1").attrs["input_sha256"]
    _set("z", _bump)(store)

    errors = _errors_for(store)

    assert any("indexed subset 'a1'" in error for error in errors), errors
    assert any("'hm3'" in error and "z values" in error for error in errors), errors


def test_open_refuses_a_subset_from_another_release(indexed_store: Path) -> None:
    """The read seam, which #265 builds on, rejects a stale index itself."""
    _index_group(indexed_store, "hm3").attrs["source_release_id"] = "another-release"

    with pytest.raises(IndexedSubsetStaleError, match="stale"):
        open_indexed_subset(indexed_store, "hm3")

