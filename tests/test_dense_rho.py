from __future__ import annotations

import math
import shutil
from typing import Any

import numpy as np
import pytest
from conftest import SOURCE_HEADER
from dense_sources import build_dense_fixture, build_dense_from_records

from opengwasdb.layouts.dense.build import NormalisedAssociation
from opengwasdb.layouts.dense.rho import (
    build_dense_rho,
    estimate_rho_cml,
    select_thinned_variants,
)
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.encoding.planes import DenseZPlane
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.validation import validate_store
from opengwasdb.variants import CanonicalVariant

#: The shared fixtures' source columns, which this file's sources write too.
RHO_SOURCE_HEADER = SOURCE_HEADER

N_PER_CHROM = 150
N_CHROM = 2
N_ANALYSES = 4
TRUE_RHO_01 = 0.4


def _make_rho_source(tmp_path, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = N_PER_CHROM * N_CHROM
    base = rng.standard_normal(n)
    z = {
        0: base,
        1: TRUE_RHO_01 * base + math.sqrt(1 - TRUE_RHO_01**2) * rng.standard_normal(n),
    }
    for a in range(2, N_ANALYSES):
        z[a] = rng.standard_normal(n)

    rows = []
    v = 0
    for c in range(N_CHROM):
        chrom = str(c + 1)
        for p in range(N_PER_CHROM):
            pos = (p + 1) * 100  # 100bp spacing -- >> any window_bp used below
            for a in range(N_ANALYSES):
                rows.append(
                    f"a{a}\tp{a}\tTrait{a}\tTrait{a} primary\t{chrom}\t{pos}\tA\tG\t"
                    f"{z[a][v]:.6f}\t1.0\trs{v}\tsd"
                )
            v += 1
    path = tmp_path / "rho_source.tsv"
    path.write_text(RHO_SOURCE_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path



@pytest.fixture
def rho_store_path(tmp_path):
    source = _make_rho_source(tmp_path)
    store_path = tmp_path / "rho-store.opengwasdb"
    build_dense_fixture(
        [source],
        store_path,
        store_id="rho-fixture",
        release_id="observed-v1",
        reference_assembly="GRCh37",
    )
    return store_path



def test_select_thinned_variants_keeps_first_per_window_per_chromosome():
    chromosomes = np.array(["1", "1", "1", "2", "2"])
    positions = np.array([100, 200, 20100, 100, 25000])

    idx = select_thinned_variants(chromosomes, positions, window_bp=10_000)

    assert idx.tolist() == [0, 2, 3, 4]
    assert select_thinned_variants(np.array([]), np.array([]), window_bp=1000).tolist() == []



@pytest.mark.parametrize("window_bp", [250, 1_000_000])
def test_build_dense_rho_thins_from_the_position_sidecar(rho_store_path, monkeypatch, window_bp):
    """From format 0.3.0 the build thins the position sidecar's columns, never the
    Variant Axis's records (#599 post: OGS-00011's 24.4 million spent 300 s and 12 GiB),
    and keeps the rows that thinning the records keeps. A window wider than a chromosome
    keeps one row a chromosome: only the chromosomes tell the windows apart."""
    from contextlib import closing

    release = open_store(rho_store_path)
    with closing(release.variant_axis(aliases=False)) as axis:
        assert axis.position_sidecar is not None, "fixture: a position sidecar"
        records = axis.all()
        axis_type = type(axis)
    expected = select_thinned_variants(
        np.array([r.chromosome for r in records]),
        np.array([r.position for r in records], dtype=np.int64), window_bp)
    assert 1 < len(expected) < len(records), "fixture: thinning keeps some rows of each"
    assert len({records[i].chromosome for i in expected}) == N_CHROM, "fixture: both"

    def built(self: Any) -> Any:
        raise AssertionError("the Variant Axis's records were built")

    monkeypatch.setattr(axis_type, "records", built)
    monkeypatch.setattr(axis_type, "all", built)
    build_dense_rho(rho_store_path, window_bp=window_bp, z_thresh=1.0, min_nulls=5, n_workers=1)
    thinned = open_store(rho_store_path).arrays(mode="r")["rho"]["variant_index"][:]
    assert np.asarray(thinned).tolist() == expected.tolist()


def test_estimate_rho_cml_recovers_known_correlation_and_nan_below_min_nulls():
    rng = np.random.default_rng(1)
    true_rho = 0.5
    n = 20_000
    x = rng.standard_normal(n)
    y = true_rho * x + math.sqrt(1 - true_rho**2) * rng.standard_normal(n)

    estimate = estimate_rho_cml(x, y, z_thresh=1.0, min_nulls=100)
    assert estimate == pytest.approx(true_rho, abs=0.1)

    # Independent (rho=0) pair also recovers near zero.
    z_indep = rng.standard_normal(n)
    estimate_zero = estimate_rho_cml(x, z_indep, z_thresh=1.0, min_nulls=100)
    assert estimate_zero == pytest.approx(0.0, abs=0.1)

    # Below min_nulls -> NaN, regardless of how good the data is.
    assert math.isnan(estimate_rho_cml(x[:10], y[:10], z_thresh=1.0, min_nulls=500))



def test_two_rho_defects_are_both_reported(rho_store_path):
    """A Rho Matrix sized for the wrong Analyses and one that miscounts its variants
    are two defects; the first no longer hides the second (issue #55)."""
    build_dense_rho(rho_store_path, window_bp=50, z_thresh=1.0, min_nulls=20, n_workers=1)
    assert validate_store(rho_store_path).ok
    group = open_store(rho_store_path).arrays(mode="a")["rho"]
    used = int(group.attrs["n_variants_used"])
    group.attrs["n_analyses"] = N_ANALYSES + 1
    group.attrs["n_variants_used"] = used + 1

    result = validate_store(rho_store_path)

    assert result.failed() == {"rho.analyses", "rho.variants"}
    assert result.errors == [
        f"rho group n_analyses attr {N_ANALYSES + 1} does not match "
        f"analyses.tsv's {N_ANALYSES}",
        f"rho variant_index has {used} entries but n_variants_used attr says {used + 1}",
    ]



def _unbanded_rho(store_path, z_thresh, min_nulls):
    """The Rho Matrix as `build_dense_rho` estimated it before #599 moved its read onto a
    banded pass: every Analysis's observed Z at the thinned rows read through the
    Association Reader, held whole, its sufficient statistics one product of the matrix."""
    from opengwasdb.layouts.dense.rho import (
        _estimate_all_pairs,
        _pairwise_sufficient_statistics,
        packed_pairs,
    )
    from opengwasdb.store_reader.associations.cells import Cells
    from opengwasdb.store_reader.associations.dense import DenseGridReader

    release = open_store(store_path)
    reader = DenseGridReader.open(release.arrays(mode="r"), release.manifest.encoding)
    thinned = np.asarray(release.arrays(mode="r")["rho"]["variant_index"][:], dtype=np.int64)
    found = reader.read(Cells.variants(thinned), observed_only=True, expect_spaces=reader.spaces)
    z = np.full((len(thinned), reader.n_analyses), np.nan)
    z[np.searchsorted(thinned, found.variant_index), found.analysis_index] = found.z
    mask = np.isfinite(z) & (np.abs(z) < z_thresh)
    a, b, c, n = _pairwise_sufficient_statistics(np.where(mask, z, 0.0), mask)
    rows, cols = packed_pairs(reader.n_analyses)
    rho = _estimate_all_pairs(a[rows, cols], b[rows, cols], c[rows, cols], n[rows, cols],
                              z_thresh, min_nulls, 1)
    return rho.astype("float16"), n[rows, cols].astype("int32")


@pytest.mark.parametrize("fixture", ["four-analyses", "residual-six-chunks"])
def test_parallel_build_matches_serial_build(rho_store_path, tmp_path, monkeypatch, fixture):
    """Serial and on three workers, the matrix is the one the Association Reader's thinned
    Z gives held whole (`_unbanded_rho`), bit for bit. The grid is read in one banded pass
    (#599): its `z` plane's reads tile it once, a band a read, across more than one process
    on three workers, and neither `se` nor `eaf` is read. The final review: the driver
    decoded Z, SE and EAF at the thinned rows, then scanned again for the Analyses they did
    not show. The per-pair MLE forks the workers memory holds (`pool_workers`), never
    every one asked for: `build-dense-rho` asks for every usable CPU (#599 post), counting
    the parent's buffers beside what it holds when the pool starts."""
    from store_reads import reads_in_every_process

    from opengwasdb.build import ordered_pool
    from opengwasdb.encoding import banding, memory
    from opengwasdb.layouts.dense import rho as rho_module

    store = rho_store_path if fixture == "four-analyses" else _residual_rho_store(tmp_path)
    options = ({"window_bp": 50, "min_nulls": 5} if fixture == "four-analyses"
               else {"window_bp": 1000, "min_nulls": 100})
    z = open_store(store).arrays(mode="r")["z"]
    # A band a chunk high (`grid_bands` never cuts one): six bands of the residual fixture.
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", 1)
    chunk = int(z.chunks[0])
    assert fixture == "four-analyses" or z.shape[0] >= 6 * chunk, "fixture: six bands"
    parallel_path = tmp_path / "rho-store-parallel.opengwasdb"
    shutil.copytree(store, parallel_path)

    build_dense_rho(store, z_thresh=1.0, n_workers=1, **options)
    sized: dict[str, int] = {}
    forked: list[int] = []

    parents: dict[str, int | None] = {}

    def capped(requested: int, unit_bytes: int, *, what: str, **kwargs: Any) -> int:
        parents[what] = kwargs.get("parent_bytes")
        sized[what] = memory.pool_workers(requested, unit_bytes, what=what, **kwargs)
        sized[what] = min(sized[what], 2)  # memory that holds two of the three
        return sized[what]

    def pool(n_workers: int) -> Any:
        forked.append(n_workers)
        return ordered_pool.single_threaded_fork_pool(n_workers)

    monkeypatch.setattr(rho_module, "pool_workers", capped, raising=False)
    # The parent's resident set, fixed, so what the MLE adds to it is seen exactly.
    monkeypatch.setattr(rho_module, "resident_bytes", lambda: 2**30, raising=False)
    monkeypatch.setattr(rho_module, "single_threaded_fork_pool", pool)
    with reads_in_every_process(monkeypatch, tmp_path / "reads") as reads:
        build_dense_rho(parallel_path, z_thresh=1.0, n_workers=3, **options)
    if fixture == "four-analyses":  # six pairs; the residual fixture's one is run here
        assert sized.get("the Rho Matrix's per-pair MLE") == 2, sized
        assert forked == [2], forked
        # The parent's batches pickled, results and their join, 48 bytes a pair beside
        # its resident set, are in its budget (#599 workers review: 294 MiB on OGS-00011).
        assert parents["the Rho Matrix's per-pair MLE"] == 2**30 + 48 * 6, parents

    serial_group = open_store(store).arrays(mode="r")["rho"]
    parallel_group = open_store(parallel_path).arrays(mode="r")["rho"]
    expected_rho, expected_n = _unbanded_rho(store, 1.0, options["min_nulls"])
    assert np.isfinite(expected_rho).any(), "fixture: a finite estimate"
    for group in (serial_group, parallel_group):
        assert np.asarray(group["rho"][:]).tobytes() == expected_rho.tobytes()
        assert np.array_equal(np.asarray(group["n_null"][:]), expected_n)
    grid = zarr_group(parallel_path)
    z_reads = reads.get(str(grid["z"].store_path), [])
    assert z_reads and all(read.rows is not None for read in z_reads), (
        f"z read other than a band at a time: {[r for r in z_reads if r.rows is None][:3]}")
    spans = sorted(read.rows for read in z_reads if read.rows is not None)
    assert spans[0][0] == 0 and spans[-1][1] == grid["z"].shape[0], spans
    assert all(hi == lo for (_, hi), (lo, _) in zip(spans, spans[1:], strict=False)), spans
    if fixture != "four-analyses":
        assert len(spans) == grid["z"].shape[0] // chunk, spans
        assert len({read.pid for read in z_reads}) > 1, "the bands were split over workers"
    held = [plane for plane in ("se", "eaf") if plane in grid]
    assert "se" in held, "fixture: an SE plane to leave unread"
    for plane in held:
        assert str(grid[plane].store_path) not in reads, f"{plane} was read"


def zarr_group(store_path):
    return open_store(store_path).arrays(mode="r")


def _residual_rho_store(tmp_path):
    """A residual-SE Dense store with correlated Z and rows spaced for thinning.

    SE is the residual-eligible per-MAF model (so the build genuinely selects
    ``int8_residual``), Z is drawn correlated between the two Analyses (so a
    Rho estimate is finite at a modest ``min_nulls``), and variants sit 1,000bp
    apart -- one per 1,000bp thinning window, so Rho uses every row.
    """
    rng = np.random.default_rng(0)
    n = 600
    frequencies = np.linspace(0.05, 0.95, n, dtype=np.float32)
    base = rng.standard_normal(n)
    second = TRUE_RHO_01 * base + math.sqrt(1 - TRUE_RHO_01**2) * rng.standard_normal(n)
    records: list[NormalisedAssociation] = []
    for col, (analysis_id, z_values) in enumerate((("a0", base), ("a1", second))):
        values = np.exp(
            (-3.0 + col * 0.2)
            - 0.5 * np.log(2 * frequencies * (1 - frequencies))
            + 0.12 * np.sin(np.arange(n) * (0.07 + col * 0.01))
        ).astype(np.float32)
        records.extend(
            NormalisedAssociation(
                analysis_id=analysis_id,
                variant=CanonicalVariant("1", (row + 1) * 1000, "A", "G"),
                z=float(z_values[row]),
                se=float(values[row]),
                eaf=float(frequencies[row]),
            )
            for row in range(n)
        )
    store_path = tmp_path / "residual-rho.opengwasdb"
    build_dense_from_records(
        records,
        store_path,
        store_id="residual-rho",
        release_id="observed-v1",
        reference_assembly="GRCh38",
        chunk_shape=(100, 2),
    )
    return store_path



def test_build_dense_rho_on_a_residual_store_reads_decoded_z(tmp_path):
    """Issue #142 AC3: Rho over a residual Store Release is a decoded-Z artifact.

    Rho is the Dense pair correlation over null Z-scores (ADR 0025), so it can
    only be built from the *decoded* Z plane -- on this fixture z is stored as
    int16 fixed-point codes, and a build that read raw codes would see values
    ~1,000x too large, find no nulls, and store NaN everywhere. The build must
    also leave the residual SE plane and its validation untouched, and the
    artifact must contain no SE bytes at all: the documented Rho artifact is
    ``rho``/``n_null``/``variant_index`` plus provenance attributes, exposed to
    the facade as float32 (never raw residual or fixed-point codes).
    """
    store_path = _residual_rho_store(tmp_path)
    encoding = StoreManifest.load(store_path).encoding
    assert encoding.se.is_residual, "fixture must residual-code its se plane to be meaningful"
    root = open_store(store_path).arrays(mode="r")
    assert root["z"].dtype == np.dtype("int16"), "fixture z must be coded for decode to matter"

    build_dense_rho(store_path, window_bp=1000, z_thresh=1.0, min_nulls=100, n_workers=1)

    result = validate_store(store_path)
    assert result.ok, result.errors

    root = open_store(store_path).arrays(mode="r")
    rho_group = root["rho"]
    assert set(rho_group.keys()) == {"n_null", "rho", "variant_index"}, (
        "the Rho artifact is decoded correlations plus support -- never SE bytes"
    )
    thinned = np.asarray(rho_group["variant_index"][:])
    # Variants sit exactly at 1,000bp multiples, so each lands at the start of
    # its own 1,000bp window and thinning keeps every row.
    assert len(thinned) == 600

    # The stored estimate is what the decoded Z plane gives a direct estimator.
    decoded = DenseZPlane.open(root, encoding).band(0, root["z"].shape[0])
    z0 = np.asarray(decoded[thinned, 0], dtype=np.float64)
    z1 = np.asarray(decoded[thinned, 1], dtype=np.float64)
    direct = estimate_rho_cml(z0, z1, z_thresh=1.0, min_nulls=100)
    nulls = np.isfinite(z0) & np.isfinite(z1) & (np.abs(z0) < 1.0) & (np.abs(z1) < 1.0)

    query = query_store(store_path)
    pair = query.rho("a0", "a1")
    assert pair["rho"].dtype == np.dtype("float32"), "the facade returns a decoded float32 artifact"
    assert len(pair["rho"]) == 1
    assert not math.isnan(float(pair["rho"][0]))
    assert float(pair["rho"][0]) == pytest.approx(direct, abs=1e-2)
    assert int(pair["n_null"][0]) == int(nulls.sum())
    assert int(pair["n_null"][0]) >= 100

    # The add-in-place Rho group leaves the residual se plane queryable and
    # still residual-coded -- nothing about building Rho rewrites se.
    assert StoreManifest.load(store_path).encoding.se.is_residual
