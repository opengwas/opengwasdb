"""Ragged Reference Completion's write, spread over worker processes (#321).

After the LD-block phase, Ragged completion assembles each Analysis's
completed rows -- its observed rows read from the source, its fills, its
missing block positions -- and the writer lays them end to end in Analysis
order. The Analyses are assembled in a fork pool, as Dense writes its bands
there, and the worker count must change nothing in the Store Release.

The writer then writes the sequence a region of whole shards at a time, and
the regions run in the same pool, each worker writing its own shards.

The fixture is a residual-SE source of four Analyses over one LD block, each
leaving different block positions unobserved, and a panel that adds positions
the source never held, so every Analysis gains fills. Each test checks that
before relying on it. "Identical" is `completion_releases.assert_same_release`'s.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from completion_releases import CompletionInputs
from reader_constants import set_reader_constant
from test_ragged_residual_completion import (
    _FREQS,
    _TRAIT_BP,
    N_SOURCE,
    _expected_se,
    _source_bp,
    _source_z,
    _write_filtered_ssf,
    write_eaf_carrying_panel,
)

import opengwasdb.layouts.ragged.complete as complete_module
import opengwasdb.layouts.ragged.zarr_csr as zarr_csr
from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.layouts.ragged.complete import complete_ragged_store
from opengwasdb.layouts.ragged.zarr_csr import RaggedCSRWriter
from opengwasdb.store_reader import layout as store_layout
from opengwasdb.store_reader.csr import RAGGED_ZARR_PATH
from opengwasdb.store_reader.encoding.plan import EafEncoding, SeEncoding, StoreEncoding, ZEncoding
from opengwasdb.store_reader.manifest import StoreManifest
from tests.ssf_builds import build_ragged_from_ssf

#: Each Analysis's SE model offset, and the block positions it leaves unobserved.
ANALYSES = {
    "a": (0.0, frozenset()),
    "b": (0.2, frozenset({36, 37, 38, 39})),
    "c": (0.1, frozenset({5, 17, 30})),
    "d": (0.3, frozenset({1, 2, 3, 25})),
}
#: The source row of each Analysis whose SE is a full log-unit off its model,
#: which only an exact exception holds.
EXACT = 12
#: Frequencies far from their variant's baseline, which only an EAF exception
#: holds: one in the first Analysis, and so in the sequence's first region, and
#: one in a later region.
EAF_OUTLIERS = {("a", 3), ("c", 7)}


def _build_source(root: Path) -> Path:
    filtered = root / "filtered"
    filtered.mkdir(parents=True)
    lines = [
        "analysis_index\tanalysis_id\ttrait_id\ttrait_chr\ttrait_bp\tn\tfiltered_file\t"
        "source_genome_build"
    ]
    for index, (analysis_id, (offset, unobserved)) in enumerate(ANALYSES.items()):
        se = _expected_se(_FREQS, offset)
        se[EXACT] *= float(np.exp(1.0))
        rows = [
            (
                _source_bp(k),
                _source_z(k) * float(se[k]),
                float(se[k]),
                0.002 if (analysis_id, k) in EAF_OUTLIERS else float(_FREQS[k]),
            )
            for k in range(N_SOURCE)
            if k not in unobserved
        ]
        _write_filtered_ssf(filtered / f"{analysis_id}.tsv.gz", rows)
        lines.append(
            f"{index}\t{analysis_id}\tT{index}\t1\t{_TRAIT_BP}\t50000\t{analysis_id}.tsv.gz\t"
            "GRCh38"
        )
    (root / "manifest.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    store = root / "obs.opengwasdb"
    build_ragged_from_ssf(
        root / "manifest.tsv", filtered, store, store_id="parallel-rag", release_id="obs",
        allow_unverified_eaf=True, association_coverage="cis",
    )
    return store


def _complete(source: Path, panel: Path, dst: Path, n_workers: int) -> Path:
    complete_ragged_store(
        source,
        dst,
        PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp", n_workers=n_workers),
        cis_window_bp=1_000_000,
    )
    return dst


def _assert_fixture_is_meaningful(inputs: CompletionInputs) -> None:
    """Fills in at least three Analyses, a residual SE plane with exceptions."""
    assert StoreManifest.load(inputs.source).encoding.se.is_residual
    group = zarr.open_group(str(inputs.serial / RAGGED_ZARR_PATH), mode="r")
    offsets = np.asarray(group["offsets"][:])
    imputed = np.asarray(group["imputed"][:])
    filled = [
        ai for ai in range(len(offsets) - 1) if imputed[offsets[ai] : offsets[ai + 1]].any()
    ]
    assert len(filled) >= 3, filled
    assert int(group["se_exception_index"].shape[0]) >= 1


@pytest.fixture(scope="module")
def completion(tmp_path_factory: pytest.TempPathFactory) -> CompletionInputs:
    root = tmp_path_factory.mktemp("ragged-parallel-write")
    source = _build_source(root / "source")
    panel = write_eaf_carrying_panel(root / "ld_panel")
    serial = _complete(source, panel, root / "serial.opengwasdb", 1)
    inputs = CompletionInputs(source, panel, serial, _complete)
    _assert_fixture_is_meaningful(inputs)
    return inputs


# ── one worker against several, an Analysis finishing out of order ────────


# ── an interrupted write ───────────────────────────────────────────────────


# ── the sequence written a region at a time, a region finishing out of order ──

#: A sequence shard of 500 cells, so the fixture's sequence is several regions.
SHARD_CELLS = 500


def _narrow_shards(patch: pytest.MonkeyPatch) -> None:
    """500-cell shards, each its own region: a region is otherwise at least
    `DEFAULT_FLUSH_REGION_CELLS`, which holds the whole fixture."""
    set_reader_constant(patch, store_layout, "RAGGED_SEQUENCE_SHARD_ELEMENTS", SHARD_CELLS)
    set_reader_constant(patch, store_layout, "ASSOCIATION_SEQUENCE_CHUNK", 100)
    patch.setattr(zarr_csr, "sequence_region_step", lambda _total, _cells: SHARD_CELLS)


# ── refusals, and the region pool's size ──────────────────────────────────


def test_a_completed_analysis_out_of_place_is_refused(
    completion: CompletionInputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Analysis's rows that name another Analysis are refused, not appended
    under the offsets of the one the writer expects next."""
    real = complete_module._complete_analysis

    def mislabelled(assembly: Any, item: tuple[int, Any]) -> Any:
        ai, completed = real(assembly, item)
        return ai + 1, completed

    monkeypatch.setattr(complete_module, "_complete_analysis", mislabelled)
    with pytest.raises(RuntimeError, match="Analysis 1 arrived where Analysis 0 belongs"):
        completion.complete(tmp_path / "refused.opengwasdb", n_workers=1)


def test_a_region_outcome_out_of_place_is_refused(
    completion: CompletionInputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A region's table runs and counts that name another region are refused."""
    _narrow_shards(monkeypatch)
    real = zarr_csr._write_region

    def mislabelled(plan: Any, region: tuple[int, int]) -> Any:
        return replace(real(plan, region), lo=region[0] + 1)

    monkeypatch.setattr(zarr_csr, "_write_region", mislabelled)
    with pytest.raises(RuntimeError, match="region 1 arrived where region 0 belongs"):
        completion.complete(tmp_path / "refused.opengwasdb", n_workers=1)


def test_a_flush_of_regions_refuses_a_residual_plan_with_no_model(tmp_path: Path) -> None:
    """Regions code SE against a model they are given; a writer that would fit
    its own needs the whole frequency plane first, which `flush` writes."""
    writer = RaggedCSRWriter(4)
    writer.add_analysis(
        np.arange(4), np.ones(4), np.full(4, 0.1), eaf=np.full(4, 0.3, np.float32),
        phenotype_sd=PhenotypeSd.APPLIED,
    )
    plan = StoreEncoding(
        z=ZEncoding("float16"), se=SeEncoding("int8_residual", 0.5), eaf=EafEncoding("float32")
    )
    with pytest.raises(ValueError, match="codes SE against a given model"):
        writer.flush_regions(tmp_path / "refused.opengwasdb", plan, n_workers=2)




def test_the_ragged_top_hit_scan_across_workers_writes_the_serial_index(
    completion: CompletionInputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: the Ragged Top-Hit scan's slices run in bands across workers, each
    band handing back its candidates, which the parent takes in band order: the index is
    the serial scan's, array for array, however the slices are banded. A loose tier, so
    the candidates come from many bands."""
    import shutil

    from opengwasdb.layouts.ragged import top_hits as ragged_top_hits

    serial, banded = tmp_path / "serial", tmp_path / "banded"
    shutil.copytree(completion.serial, serial)
    shutil.copytree(completion.serial, banded)
    loose = (0.5,)
    ragged_top_hits.build_ragged_top_hit_indexes(serial, loose, slice_cells=3)
    bands: list[int] = []
    real = ragged_top_hits.banded_pass

    def spied(work: Any, cut: Any, *args: Any, **kwargs: Any) -> Any:
        bands.append(len(cut))
        return real(work, cut, *args, **kwargs)

    monkeypatch.setattr(ragged_top_hits, "banded_pass", spied)
    monkeypatch.setattr(ragged_top_hits, "_SLICES_A_BAND", 1)
    ragged_top_hits.build_ragged_top_hit_indexes(banded, loose, slice_cells=3, n_workers=3)
    assert bands and bands[0] > 10, "fixture: the scan ran in many bands"

    def tiers(store: Path) -> dict[str, bytes]:
        group = zarr.open_group(str(store / "data.zarr" / "top_hits"), mode="r")
        found = {f"{tier}/{name}": np.asarray(array[...]).tobytes()
                 for tier, sub in group.groups() for name, array in sub.arrays()}
        hits = [np.asarray(sub["z"][...]) for _, sub in group.groups() if "z" in sub]
        assert hits and len(hits[0]) > 10, "fixture: the tier holds hits from many bands"
        return found

    assert tiers(banded) == tiers(serial)


def test_the_ragged_top_hit_scan_reads_each_chunk_once(
    completion: CompletionInputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review round 4: a slice gathered its candidates' Variant Indexes, then the EAF
    baseline for their SE and again for their output, so six workers read 97 GB of
    OGS-00011's 162 MB baseline. Each process now reads the per-variant baseline and
    reference whole, once, and the sequence's chunks in slices aligned to them, each chunk
    once; a slice's Variant Indexes and EAF go to SE decoding and to the index. Its
    frequencies, SEs and mask are the reader's own at the hits' cells."""
    import shutil

    from read_counts import counted_reads, rechunked

    from opengwasdb.layouts.ragged import top_hits as ragged_top_hits
    from opengwasdb.store_reader.csr import RaggedCSRReader

    store = tmp_path / "store"
    shutil.copytree(completion.serial, store)
    sequence = ("variant_index", "z", "se", "eaf", "imputed")
    per_variant = ("eaf_baseline", "eaf_reference")
    rechunked(store, (500,), (100,), sequence + per_variant, group_path="data.zarr/ragged")
    monkeypatch.setattr(ragged_top_hits, "_SLICES_A_BAND", 2)
    with counted_reads(monkeypatch, tmp_path / "reads") as reads:
        # 250-cell slices, so unaligned they would straddle the 100-cell chunks.
        ragged_top_hits.build_ragged_top_hit_indexes(store, (0.5,), slice_cells=250,
                                                     n_workers=3)

    def plane(name: str) -> str:
        return f"data.zarr/ragged/{name}"

    for name in sequence:
        counts = reads.chunk_reads(store, plane(name))
        assert len(counts) > 20, f"fixture: {name} is read in many chunks"
        assert max(counts.values()) == 1, (name, counts)
    for name in per_variant:
        counts = reads.chunk_reads(store, plane(name))
        processes = reads.processes(store, plane(name))
        assert len(counts) > 5 and len(processes) > 1, f"fixture: {name} across workers"
        assert max(counts.values()) <= len(processes), (name, counts, processes)

    csr = RaggedCSRReader(store)
    mask = csr.mask_name
    assert mask is not None and csr.can_report_frequencies, "fixture: a completed sequence"
    group = zarr.open_group(str(store / "data.zarr" / "top_hits"), mode="r")
    for tier, sub in group.groups():
        variants = np.asarray(sub["variant_index"][...])
        slots, positions = csr.pair_positions(
            variants, np.asarray(sub["analysis_index"][...]), expect_spaces=csr.spaces)
        assert len(slots) == len(variants) > 10, f"fixture: {tier} holds many hits"
        np.testing.assert_array_equal(np.asarray(sub["eaf"][...])[slots], csr.eaf_at(positions))
        np.testing.assert_array_equal(np.asarray(sub["se"][...])[slots], csr.se_at(positions))
        np.testing.assert_array_equal(np.asarray(sub[mask][...])[slots], csr.imputed_at(positions))
