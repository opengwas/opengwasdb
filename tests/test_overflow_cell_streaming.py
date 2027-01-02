"""Streaming the Ragged Overflow Component's cells (#228), and its EAF baseline (#230).

The joint SE fit and the CSR flush both held a whole Overflow plane in memory,
which is ~1.3 TB and ~1.1 TB respectively on OGS-00011's 15,078,327,210 cells.
Streaming them has to change the footprint and nothing else: the oracle in
every equivalence test here is the materialising path itself, so the two cannot
drift apart silently.

A Hybrid build asks `RaggedCSRWriter` for the same per-variant EAF baseline
several times over the same cells. Holding the answer has to change the number
of passes and nothing else, so the baseline tests compare against the
re-deriving path itself: the baseline, the arrays coded against it and the
chosen plan must all be the ones the per-ask path produces.
"""

from __future__ import annotations

import multiprocessing
import os
import tracemalloc
from dataclasses import replace
from functools import partial
from itertools import pairwise
from pathlib import Path
from types import MethodType

import numpy as np
import pytest
import zarr
from reader_constants import set_reader_constant

import opengwasdb.store.arrays as store_arrays
from opengwasdb.encoding import codec, memory
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.ragged import own_plan, zarr_csr
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.store_reader import layout as store_layout
from opengwasdb.store_reader.encoding.plan import (
    EncodingMeasurements,
    StoreEncoding,
)

# Small enough that the cells amortise the per-variant baseline: a residual
# plane also stores one float32 per variant, so a plane with far more
# variants than cells is correctly encoded as float32 instead.
_N_VARIANTS = 2_000


# ── Seam: the streamed cell source ───────────────────────────────────────────


# ── Seam: the joint SE fit ───────────────────────────────────────────────────


# ── Seam: chunk-aligned batches for the byte measurement ─────────────────────


# ── Seam: the CSR flush ──────────────────────────────────────────────────────


def _model_writer(sizes, *, seed=0):
    """A writer whose SE follows the log-SE model, so a residual SE plane is
    worth choosing and the streamed SE write is actually exercised."""
    rng = np.random.default_rng(seed)
    truth = rng.uniform(0.05, 0.95, _N_VARIANTS)
    coefficients = np.array([-3.0, -0.5])
    writer = RaggedCSRWriter(_N_VARIANTS)
    for count in sizes:
        vi = np.sort(rng.choice(_N_VARIANTS, size=count, replace=False)).astype(np.int32)
        eaf = np.clip(truth[vi] + rng.normal(0, 0.002, count), 1e-4, 1 - 1e-4)
        x = np.log(2 * eaf * (1 - eaf))
        se = np.exp(coefficients[0] + coefficients[1] * x + rng.normal(0, 0.01, count))
        writer.add_analysis(
            vi,
            rng.standard_normal(count).astype(np.float32),
            se.astype(np.float32),
            eaf.astype(np.float32),
            phenotype_sd=PhenotypeSd.APPLIED,
        )
    return writer


def _residual_se_encoding(writer, n_analyses):
    eaf_measured = writer.eaf_measurements()
    preliminary = StoreEncoding.decide(
        EncodingMeasurements(n_analyses=n_analyses, eaf=eaf_measured)
    )
    final = StoreEncoding.decide(
        EncodingMeasurements(
            n_analyses=n_analyses,
            eaf=eaf_measured,
            se=writer.se_measurements(preliminary),
        )
    )
    assert final.eaf.is_residual, "fixture must select a residual EAF plane"
    assert final.se.is_residual, "fixture must select a residual SE plane"
    return final


def _stored(path):
    """Every array a flushed CSR wrote, by name, for comparison."""
    root = zarr.open_group(str(Path(path) / "data.zarr" / "ragged"), mode="r")
    out = {}

    def walk(node, prefix=""):
        for name in node.array_keys():
            out[f"{prefix}{name}"] = np.asarray(node[name][:])
        for name in node.group_keys():
            walk(node[name], f"{prefix}{name}/")

    walk(root)
    return out


def test_flush_writes_the_same_arrays_whatever_the_region_size(tmp_path, monkeypatch):
    """One region is the pre-streaming path, which the round-trip tests already
    pin as correct, so array-for-array agreement with a cut-up flush is what
    shows the streamed write changed the footprint and nothing else.

    #249 raises every region to a whole shard (50,000,000 elements in
    production), which for a fixture this size made the whole array one region
    and left the streaming path untested.  The shard and inner chunk are
    monkeypatched small so the cut flush really is several regions, and the
    region count is asserted before anything is compared (#249 review round 1).
    """
    set_reader_constant(monkeypatch, store_layout, "RAGGED_SEQUENCE_SHARD_ELEMENTS", 2000)
    set_reader_constant(monkeypatch, store_layout, "ASSOCIATION_SEQUENCE_CHUNK", 500)
    # Every Analysis carries enough cells to fit: `fit_se` declares the whole
    # plane ineligible unless every Analysis's coefficients come out finite, so
    # a one-cell Analysis would silently take the float16 branch and leave the
    # streamed SE write untested. The empty and single-cell Analyses are covered
    # by the cell-source tests above.
    sizes = [1500, 1800, 900, 1900]
    writer = _model_writer(sizes)
    encoding = _residual_se_encoding(writer, len(sizes))

    region_cells = 200
    regions = list(writer._flat_regions(writer.n_associations, region_cells))
    assert len(regions) > 1, regions

    writer.flush(tmp_path / "whole", encoding, region_cells=1 << 30)
    # The cut flush runs under the guard: every region must be a whole number of
    # shards, so the round-up in `sequence_region_step` is asserted here and not
    # only implied by equal values (#249 review round 2).
    with store_arrays.require_whole_shard_writes():
        writer.flush(tmp_path / "cut", encoding, region_cells=region_cells)

    whole, cut = _stored(tmp_path / "whole"), _stored(tmp_path / "cut")
    assert sorted(cut) == sorted(whole)
    for name in whole:
        np.testing.assert_array_equal(cut[name], whole[name], err_msg=name)


# ── Seam: the eaf write, and the fit reading it back (issue #232) ────────────


# ── the held EAF baseline (#230) ─────────────────────────────────────────────


#: The plane the flush test uses: enough cells per
#: Analysis that a residual EAF plane is worth choosing (a plane with far more
#: variants than cells is correctly `float32`), and no single-cell Analysis, so
#: the SE plane stays residual and the streamed SE write is exercised too.
_SIZES = [1500, 1800, 900, 1900]


def _recompute_each_time(self, encoding: StoreEncoding) -> np.ndarray | None:
    """The writer as it was before #230: derive on every ask, hold nothing."""
    return None if not encoding.eaf.is_residual else self._derive_eaf_baseline()


def test_the_baseline_is_derived_once_and_reused(tmp_path, monkeypatch) -> None:
    """One derivation across every phase that needs it, and the arrays and plan
    of a writer that re-derived on each ask.

    The count is what fails if a phase derives its own: `_eaf_baseline` is the
    single accessor the fit, the measurement, the standalone SE measurement and
    the flush all reach the baseline through, so a second pass over the plane
    shows up here as a second call.
    """
    derivations: list[int] = []
    derive = zarr_csr.eaf_baseline_from_sorted_runs

    def counted(index_runs, value_runs, n_variants, **options):
        derivations.append(1)
        return derive(index_runs, value_runs, n_variants, **options)

    monkeypatch.setattr(zarr_csr, "eaf_baseline_from_sorted_runs", counted)

    writer = _model_writer(_SIZES)
    encoding = _residual_se_encoding(writer, len(_SIZES))
    # Fixture is meaningful: every ask below really does ask for a baseline, and
    # the plane really is coded against one.
    assert encoding.eaf.is_residual, "fixture must select a residual EAF plane"

    held = writer._eaf_baseline(encoding)
    writer.se_fit_inputs(encoding)
    # The fit and the measurement read the frequencies back from the written
    # `eaf` plane, so the write comes first (issue #232).
    writer.write_eaf_plane(tmp_path / "reused", encoding, region_cells=512)
    list(writer.se_fit_batches(cell_budget=1024))
    list(writer.se_fit_chunk_batches(64, cell_budget=64 * 8))
    writer.flush_se(tmp_path / "reused", encoding, region_cells=512)

    assert len(derivations) == 1, f"baseline derived {len(derivations)} times over the same cells"
    assert writer._eaf_baseline(encoding) is held, "every ask must get the held array back"

    # The re-deriving writer is the pre-#230 behaviour on identical input, so
    # agreement with it is what shows reuse changed only the number of passes.
    rederiving = _model_writer(_SIZES)
    monkeypatch.setattr(rederiving, "_eaf_baseline", MethodType(_recompute_each_time, rederiving))
    rederiving_encoding = _residual_se_encoding(rederiving, len(_SIZES))
    rederiving.flush(tmp_path / "rederived", encoding, region_cells=512)

    assert len(derivations) > 1, "the comparison writer must really re-derive"
    assert rederiving_encoding == encoding, "reuse must not move the chosen plan"

    reused, each_time = _stored(tmp_path / "reused"), _stored(tmp_path / "rederived")
    assert sorted(reused) == sorted(each_time)
    for name in reused:
        np.testing.assert_array_equal(reused[name], each_time[name], err_msg=name)
    # The baseline itself is one of those arrays, so the equations every residual
    # in the plane is coded against are compared bit-for-bit above.
    assert "eaf_baseline" in reused


def test_an_analysis_added_after_a_derivation_drops_the_baseline() -> None:
    """A held baseline is a median over the cells that produced it, so a later
    `add_analysis` must not be coded against the older one -- a cell can be the
    only witness at its variant, and a variant with no witness has no baseline
    at all."""
    writer = _model_writer(_SIZES)
    encoding = _residual_se_encoding(writer, len(_SIZES))
    before = writer._eaf_baseline(encoding)
    assert before is writer._eaf_baseline(encoding)

    # A variant the held baseline has no value for, or only one Analysis's
    # value for: either way a second cell at it has to move the median.
    witnessed = np.bincount(
        np.concatenate(writer._variant_indices), minlength=writer._n_variants
    )
    target = int(np.flatnonzero(np.isnan(before) | (witnessed == 1))[0])
    extra = (
        np.array([target], dtype=np.int32),
        np.zeros(1, dtype=np.float32),
        np.ones(1, dtype=np.float32),
        np.array([0.99], dtype=np.float32),
    )
    writer.add_analysis(*extra, phenotype_sd=PhenotypeSd.APPLIED)
    after = writer._eaf_baseline(encoding)

    assert after is not before, "a new cell must invalidate the held baseline"
    assert not (np.isnan(before[target]) and np.isnan(after[target]))
    assert np.isnan(before[target]) or after[target] != before[target]

    # And what it recomputes is what a writer never asked before derives.
    scratch = _model_writer(_SIZES)
    scratch.add_analysis(*extra, phenotype_sd=PhenotypeSd.APPLIED)
    np.testing.assert_array_equal(scratch._eaf_baseline(encoding), after)




# ── A build that stands alone: its plan, and its cells on disk (#644) ────────


@pytest.mark.parametrize("workers", [1, 3])
def test_a_plan_decided_in_bands_is_the_whole_component_s(tmp_path, monkeypatch, workers) -> None:
    """`decide_own_plan` is the plan and the SE model of the writer's own whole-component
    measurements, whatever the bands and workers; each pass reads the planes it needs, each
    cell once, and given workers, in them."""
    monkeypatch.setattr(own_plan, "ASSOCIATION_SEQUENCE_CHUNK", 500)
    set_reader_constant(monkeypatch, store_layout, "ASSOCIATION_SEQUENCE_CHUNK", 500)
    whole = _model_writer(_SIZES)
    encoding = _residual_se_encoding(whole, len(_SIZES))
    monkeypatch.setattr(own_plan, "BAND_CELLS", 1000)
    log = tmp_path / "read.txt"  # a file, which a forked worker's reads reach too
    log.touch()
    held, ordered_map = RaggedCSRWriter.held, own_plan.ordered_map
    # The pass, and where its workers meet: one that takes a band waits until all have, so
    # that a quick one can't do them all.
    at: dict = {}

    def reads_of(name):
        lines = (line.split(maxsplit=4) for line in log.read_text().splitlines())
        return [line[1:] for line in lines if line[0] == name]

    def named(band, *args, **kwargs):
        # Before the pass forks its workers.
        at.update(name=band.__name__, all=multiprocessing.get_context("fork").Barrier(workers))
        yield from ordered_map(band, *args, **kwargs)

    def counted(self, offsets, lo, hi, *planes):
        first = str(os.getpid()) not in {pid for pid, *_ in reads_of(at["name"])}
        with log.open("a") as handle:
            handle.write(f"{at['name']} {os.getpid()} {lo} {hi} {' '.join(planes)}\n")
        if first:
            at["all"].wait(timeout=30)
        return held(self, offsets, lo, hi, *planes)

    # Memory for every worker asked for, whatever this machine has free: the barrier waits for all.
    monkeypatch.setattr(memory, "available_memory_bytes", lambda *_: 1 << 40)
    monkeypatch.setattr(own_plan, "ordered_map", named)
    monkeypatch.setattr(RaggedCSRWriter, "held", counted)
    banded = _model_writer(_SIZES)
    plan = own_plan.decide_own_plan(banded, n_plane=False, n_workers=workers)
    assert plan.encoding == encoding
    whole.flush(tmp_path, encoding)
    np.testing.assert_array_equal(plan.se_coefficients, _stored(tmp_path)["se_coefficients"])
    for name, planes in (("_eaf_band", "variant_index eaf"),
                         ("_fit_run", "variant_index se eaf"),
                         ("_measure_band", "variant_index se eaf")):
        reads = reads_of(name)
        assert {read[3] for read in reads} == {planes}
        bands = sorted((int(lo), int(hi)) for _, lo, hi, _ in reads)
        assert len(bands) > 1 and bands[0][0] == 0 and bands[-1][1] == banded.n_associations
        assert all(before[1] == after[0] for before, after in pairwise(bands)), name
        pids = {pid for pid, *_ in reads}
        assert len(pids) == workers, name
        assert (str(os.getpid()) in pids) == (workers == 1), name


def test_a_plan_of_analyses_with_no_association_is_decided() -> None:
    """A probe none of whose associations is admitted is kept, and a build may hold no other."""
    writer = _model_writer([0, 0])
    assert writer.n_analyses == 2 and writer.n_associations == 0
    plan = own_plan.decide_own_plan(writer, n_plane=False)
    assert not plan.encoding.se.is_residual and plan.se_coefficients is None


def test_a_plan_rules_out_a_range_as_the_whole_component_does(monkeypatch) -> None:
    """An Analysis whose SEs no model predicts puts the plane in `float16`, as the
    whole-component measurement does, and no band hands back the cells it cannot code."""
    writers = [_model_writer(_SIZES) for _ in range(2)]
    for writer in writers:
        rows = np.arange(0, _N_VARIANTS, 2, dtype=np.int32)
        writer.add_analysis(
            rows, np.zeros(len(rows), np.float32),
            np.where(rows % 4 == 0, 0.001, 20).astype(np.float32),
            np.full(len(rows), 0.3, np.float32), phenotype_sd=PhenotypeSd.APPLIED,
        )
    whole, banded = writers
    measured = EncodingMeasurements(n_analyses=5, eaf=whole.eaf_measurements())
    preliminary = StoreEncoding.decide(measured)
    want = StoreEncoding.decide(replace(measured, se=whole.se_measurements(preliminary)))
    assert not want.se.is_residual, "the fixture's last Analysis fits no candidate"
    returned: list[int] = []
    measure = own_plan._measure_band

    def counted(*args):
        cost = measure(*args)
        returned.append(sum(len(at) for at, _, _ in cost.exceptions.values()))
        return cost

    monkeypatch.setattr(own_plan, "_measure_band", counted)
    assert own_plan.decide_own_plan(banded, n_plane=False).encoding == want
    assert sum(returned) == 0


def test_spilled_cells_flush_as_held_ones_do(tmp_path) -> None:
    """Two writers' cells, spilled on their own axes and adopted on a joined one, are what
    one writer given them all there holds; one put off the axis is refused."""
    parts = [_model_writer([1500, 1800], seed=1), _model_writer([900, 1900], seed=2)]
    # Each part's axis within a joined one: every even row, then every third.
    joined = [2 * np.arange(_N_VARIANTS), 3 * np.arange(_N_VARIANTS)]
    n_joined = 3 * _N_VARIANTS
    together, adopted = RaggedCSRWriter(n_joined), RaggedCSRWriter(n_joined)
    for i, (part, rows) in enumerate(zip(parts, joined, strict=True)):
        directory = tmp_path / str(i)
        directory.mkdir()
        part.spill(directory)
        zarr_csr.remap_spilled_variants(directory, rows.astype(np.int32), n_joined)
        adopted.adopt_spill(directory)
        for a, b in pairwise(part.offsets.tolist()):
            at, *values = part.held(part.offsets, a, b, "variant_index", "z", "se", "eaf")
            together.add_analysis(
                rows[at].astype(np.int32), *values,
                phenotype_sd=PhenotypeSd.APPLIED,
            )
    assert adopted.offsets.tolist() == together.offsets.tolist() and adopted.n_analyses == 4
    plan = own_plan.decide_own_plan(together, n_plane=False)
    assert own_plan.decide_own_plan(adopted, n_plane=False).encoding == plan.encoding
    together.flush(tmp_path / "together", plan.encoding)
    adopted.flush(tmp_path / "adopted", plan.encoding)
    want, got = _stored(tmp_path / "together"), _stored(tmp_path / "adopted")
    assert sorted(got) == sorted(want)
    for name in want:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)
    with pytest.raises(ValueError, match="not on this axis"):
        RaggedCSRWriter(_N_VARIANTS).adopt_spill(tmp_path / "1")
    remap = partial(zarr_csr.remap_spilled_variants, tmp_path / "1")
    with pytest.raises(ValueError, match="do not keep their order"):
        remap(np.arange(n_joined)[::-1], n_joined)
    with pytest.raises(ValueError, match="at no row of an axis"):
        remap(np.arange(n_joined), n_joined - 1)
    with pytest.raises(ValueError, match="on another axis"):
        remap(np.arange(_N_VARIANTS), n_joined)


def test_a_baseline_block_reads_its_slice_of_a_run_and_not_the_run() -> None:
    """A genome-wide Analysis reaches every block: each looks its bounds up in the run as it
    is held, where a bound of another dtype has numpy convert all of it, a block at a time."""
    run = np.arange(1_000_000, dtype=np.int32)
    tracemalloc.start()
    try:
        found = codec._first_at(run, np.array([10, 20]))
        _size, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert found.tolist() == [10, 20] and peak < run.nbytes // 10
