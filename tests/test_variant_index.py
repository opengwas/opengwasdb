"""#252 step 5: the variant-centric `by_variant/` index (ADR 0060).

The index is a `(variant_index, analysis_index)`-ordered duplicate of a Ragged
component's cell-keyed arrays, with `analysis_index` derived from the source's
offsets and the exception/overflow tables re-keyed to the duplicate's ordinals.
These tests pin four things that must not drift:

* the **path/role mapper** learns `ragged/by_variant/...` before a builder
  writes it, or a 0.2.0 conversion refuses the group;
* the **build** reproduces every cell -- values, ordering, the imputed mask and
  the exact exception values -- and the reader answers as the step-3 scan does;
* **validation** rejects a damaged or stale index;
* the **augment command** installs one atomically and refreshes the manifest and
  any consolidated-metadata record with it.

The wrong versions live in the damage tests: each writes a specific defect into
a valid index and asserts `validate` names it, so the digest and the structural
rules are known to have teeth.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from json import loads
from pathlib import Path
from shutil import copytree
from typing import Any

import numpy as np
import pytest
import zarr
from test_ragged_build_ssf import _make_fixture
from test_ragged_completion import _RESULT_KEYS
from test_ragged_residual_completion import RaggedResidualScenario

from opengwasdb.layouts.ragged.by_variant import add_variant_index
from opengwasdb.query import query_store
from opengwasdb.store import arrays as store_arrays
from opengwasdb.store import open_store
from opengwasdb.store_reader import layout as store_layout
from opengwasdb.store_reader.by_variant import (
    BY_VARIANT_GROUP,
    ByVariantReader,
    VariantIndexError,
    has_variant_index,
)
from opengwasdb.validation import validate_store
from opengwasdb.validation.rules import by_variant as by_variant_rules
from tests.ssf_builds import build_ragged_from_ssf

#: The arrays a `by_variant` group always carries beside its offsets.
_CORE_LEAVES = ("analysis_index", "z", "se")


# ── fixtures ────────────────────────────────────────────────────────────────


def _build_ssf_store(
    root: Path, *, name: str = "ragged.opengwasdb", **kwargs: object
) -> Path:
    """Build the two-Analysis SSF fixture into `root`, returning the store path."""
    root.mkdir(parents=True, exist_ok=True)
    manifest, filtered = _make_fixture(root)
    kwargs.setdefault("store_id", "idx")
    kwargs.setdefault("release_id", "v1")
    store = root / name
    build_ragged_from_ssf(
        manifest, filtered, store, **kwargs, association_coverage="cis_and_signals",
    )
    return store



def _strip_variant_index(store: Path) -> Path:
    """Remove by_variant/ group and manifest provenance to simulate an unindexed store."""
    shutil.rmtree(store / "data.zarr" / "ragged" / BY_VARIANT_GROUP)
    manifest_path = store / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data.get("provenance", {}).get("ragged", {}).pop("by_variant", None)
    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return store



@pytest.fixture(scope="module")
def observed_ssf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny observed Ragged store built by the SSF builder, index included."""
    return _build_ssf_store(tmp_path_factory.mktemp("variant_index_ssf"))



@pytest.fixture(scope="module")
def residual(tmp_path_factory: pytest.TempPathFactory) -> RaggedResidualScenario:
    """A completed fixture with residual-coded SE and imputed cells.

    The one fixture whose index must carry `imputed` and a re-keyed SE
    exception table, so a duplicate that dropped either is caught.
    """
    return RaggedResidualScenario(tmp_path_factory)



def test_path_mapper_learns_the_index_leaves() -> None:
    assert store_arrays.role_for_array_path("ragged/by_variant/offsets") is (
        store_layout.ArrayRole.RAGGED_PER_VARIANT
    )
    for leaf in _CORE_LEAVES + ("eaf", "imputed", "r2_pred"):
        assert store_arrays.role_for_array_path(f"ragged/by_variant/{leaf}") is (
            store_layout.ArrayRole.ASSOCIATION_SEQUENCE
        )
    for leaf in (
        "z_overflow_index",
        "z_overflow_value",
        "eaf_exception_index",
        "eaf_exception_value",
        "se_exception_index",
        "se_exception_value",
    ):
        assert store_arrays.role_for_array_path(f"ragged/by_variant/{leaf}") is (
            store_layout.ArrayRole.RAGGED_EXCEPTION_TABLE
        )
    assert store_arrays.role_for_array_path("ragged/by_variant/mystery") is None
    assert store_arrays.role_for_array_path("ragged/by_variant/deeper/leaf") is None



def _canonical(result: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    order = np.lexsort(
        (np.asarray(result["analysis_index"]), np.asarray(result["variant_index"]))
    )
    return {key: np.asarray(result[key])[order] for key in result}



def _ragged_oracle(query, wanted: np.ndarray, *, analysis_ids: list[str]) -> dict[str, np.ndarray]:
    """The Analysis-side decode, filtered to `wanted` -- #252's untouched oracle."""
    parts = []
    for aid in analysis_ids:
        part = query.analysis(aid)
        if len(part["z"]):
            keep = np.isin(part["variant_index"], wanted)
            parts.append({key: np.asarray(part[key])[keep] for key in _RESULT_KEYS})
    return {
        key: np.concatenate([np.asarray(p[key]) for p in parts]) if parts else np.empty(0)
        for key in _RESULT_KEYS
    }



def test_variant_shapes_match_analysis_side_oracle(residual: RaggedResidualScenario) -> None:
    """phewas, range_phewas and lookup, read through the index, equal the
    Analysis-side decode on the fixture carrying imputed cells and re-keyed SE
    exceptions -- the duplicates an index could silently drop or misread."""
    canon = _canonical
    index = open_store(residual.completed).arrays(mode="r")["ragged"][BY_VARIANT_GROUP]
    assert int(index["imputed"][:].sum()) > 0, "fixture must carry imputed cells"
    assert len(index["se_exception_index"][:]) > 0, "fixture must carry SE exceptions"
    with query_store(residual.completed) as query:
        table = query.variants_table()
        alid = str(next(iter(table.values()))["alid"])
        target = query._variant_axis.by_identifier(alid)
        assert target is not None
        analysis_ids = [
            str(row["analysis_id"]) for _, row in sorted(query.analyses_table().items())
        ]
        wanted_range = query._variant_axis.range_indices("1", 0, 2_000_000)

        got_phewas = query.phewas(alid)
        want_phewas = _ragged_oracle(
            query, np.array([target.variant_index]), analysis_ids=analysis_ids
        )
        assert len(got_phewas["z"]) == len(want_phewas["z"])
        for key in _RESULT_KEYS:
            np.testing.assert_array_equal(
                canon(got_phewas)[key], canon(want_phewas)[key], err_msg=f"phewas:{key}"
            )

        got_range = query.range_phewas("1", 0, 2_000_000)
        want_range = _ragged_oracle(query, wanted_range, analysis_ids=analysis_ids)
        assert len(got_range["z"]) == len(want_range["z"])
        for key in _RESULT_KEYS:
            np.testing.assert_array_equal(
                canon(got_range)[key], canon(want_range)[key], err_msg=f"range:{key}"
            )

        got_lookup = query.lookup([alid], analysis_ids)
        assert len(got_lookup["z"]) == len(want_phewas["z"])
        for key in _RESULT_KEYS:
            np.testing.assert_array_equal(
                canon(got_lookup)[key], canon(want_phewas)[key], err_msg=f"lookup:{key}"
            )



def test_the_index_built_across_workers_is_the_one_process_build_s(
    residual: RaggedResidualScenario, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#599 review: the build runs its runs of Analyses (counting, partitioning, re-keying
    the exception tables) and its bands (each a whole shard) across workers. Every file
    of the index is the one-process build's, byte for byte, on the fixture carrying an
    imputed mask and a re-keyed SE exception table. Shards of 40 rows and runs of an
    Analysis or two, so runs and bands straddle each other.

    Round 2 of its review: the source's cells are read in chunk-aligned windows, each
    Analysis's share sliced from them, never an Analysis at a time. Stored in chunks of 7
    cells, which an Analysis's segment starts inside, every chunk of every plane is
    read exactly once by the partition, and `variant_index` once more by the count."""
    from read_counts import counted_reads, rechunked
    from reader_constants import set_reader_constant

    from opengwasdb.layouts.ragged import by_variant

    set_reader_constant(monkeypatch, store_layout, "RAGGED_SEQUENCE_SHARD_ELEMENTS", 40)
    set_reader_constant(monkeypatch, store_layout, "ASSOCIATION_SEQUENCE_CHUNK", 20)
    monkeypatch.setattr(by_variant, "BAND_ROWS", 40)
    n_axis = by_variant.component_n_axis(residual.completed)
    planes = ("variant_index", "z", "se", "eaf", "imputed", "r2_pred", "n")

    for name in ("serial", "spread"):  # each source in chunks of 7, before any count
        copytree(residual.completed, tmp_path / name)
        shutil.rmtree(tmp_path / name / "data.zarr" / "ragged" / BY_VARIANT_GROUP)
        rechunked(tmp_path / name, (28,), (7,), planes, group_path="data.zarr/ragged")

    def built(name: str, **kwargs: Any) -> dict[str, bytes]:
        store = tmp_path / name
        group = store / "data.zarr" / "ragged" / BY_VARIANT_GROUP
        by_variant.build_variant_index(store, n_axis=n_axis, **kwargs)
        return {str(p.relative_to(group)): p.read_bytes()
                for p in sorted(group.rglob("*")) if p.is_file()}

    serial = built("serial")
    total = int(zarr.open_group(str(residual.completed / "data.zarr" / "ragged"),
                                mode="r")["offsets"][-1])
    assert total > 3 * 40, "fixture: the index in several bands"
    passes: list[int] = []
    real = by_variant.banded_pass

    def spied(work: Any, cut: Any, *args: Any, **kwargs: Any) -> Any:
        passes.append(len(cut))
        return real(work, cut, *args, **kwargs)

    monkeypatch.setattr(by_variant, "banded_pass", spied)
    monkeypatch.setattr(by_variant, "_RUN_ASSOCIATIONS", 30)
    with counted_reads(monkeypatch, tmp_path / "reads") as reads:
        spread = built("spread", n_workers=3)
    assert len(passes) >= 3 and min(passes) > 1, "fixture: runs and bands, several each"
    assert any("se_exception_index" in name for name in serial), "fixture: re-keyed SE"
    assert spread == serial
    source = tmp_path / "spread" / "data.zarr" / "ragged"
    offsets = np.asarray(zarr.open_group(str(source), mode="r")["offsets"][...])
    inside = [int(o) for o in offsets[1:-1] if int(o) % 7]
    assert inside, "fixture: an Analysis starts inside a chunk"
    read = {plane: reads.chunk_reads(source, plane) for plane in planes
            if (source / plane).is_dir()}
    assert {"variant_index", "z", "se"} <= read.keys()
    chunks = {(k,) for k in range(-(-total // 7))}
    for plane, counts in read.items():
        once = 2 if plane == "variant_index" else 1
        assert set(counts) == chunks and set(counts.values()) == {once}, (plane, counts)


def test_the_reader_recovers_each_rows_variant_from_the_offsets(observed_ssf: Path) -> None:
    reader = ByVariantReader(observed_ssf)
    for variant in range(reader.n_axis):
        first, last = reader.rows_for_variant(variant, expect_space=reader.index_space)
        if first == last:
            continue
        decoded = reader.decode(variant, variant, first, last, expect_space=reader.index_space)
        assert np.all(decoded["variant_index"] == variant)
        ordered = np.asarray(decoded["analysis_index"])
        assert np.all(np.diff(ordered) >= 0), "a variant's rows must be Analysis-ascending"



def _copy_and_validate(source: Path, tmp_path: Path) -> Path:
    store = tmp_path / f"{source.name}.copy"
    copytree(source, store)
    return store



def _damage(index: Path, name: str, values: np.ndarray) -> None:
    """Write `values` into a `by_variant/<name>` array, whole, in place."""
    root = store_arrays.open_group_for_write(index, "a")
    root[name][...] = values



def test_a_wrong_code_is_named_as_the_sequence_holds_it(
    observed_ssf: Path, tmp_path: Path
) -> None:
    """The sampled comparison names both codes as they are stored, word for word.

    Each source code is reported as a single-cell read returns it, a 0-d array,
    however the cells are read.
    """
    store = _copy_and_validate(observed_ssf, tmp_path)
    index = zarr.open_group(str(store / "data.zarr" / "ragged" / BY_VARIANT_GROUP), mode="r+")
    sequence = zarr.open_group(str(store / "data.zarr" / "ragged"), mode="r")
    first_variant = int(np.flatnonzero(np.diff(np.asarray(index["offsets"][:])) > 0)[0])
    row = int(index["offsets"][first_variant])
    analysis = int(index["analysis_index"][row])
    held = np.asarray(index["z"][:])
    held[row] = held[row] + 1
    index["z"][...] = held
    offsets = np.asarray(sequence["offsets"][:])
    segment = np.asarray(sequence["variant_index"][offsets[analysis] : offsets[analysis + 1]])
    source = int(offsets[analysis]) + int(np.searchsorted(segment, first_variant))

    result = validate_store(store)

    assert result.errors == [
        f"data.zarr/ragged/by_variant: (variant={first_variant}, analysis={analysis}) "
        f"z code {held[row]!r} != source {np.asarray(sequence['z'][source])!r}"
    ]



def _swap_two_analyses_of_one_variant(store: Path) -> None:
    """Flip the first two rows of a variant that genuinely holds two Analyses.

    Opened in whichever Zarr format the index is in, so a 0.1.0 index stays one.
    """
    index = zarr.open_group(str(store / "data.zarr" / "ragged" / BY_VARIANT_GROUP), mode="r+")
    offsets = np.asarray(index["offsets"][:], dtype=np.int64)
    analysis = np.asarray(index["analysis_index"][:])
    widths = np.diff(offsets)
    variant = int(np.argmax(widths >= 2))
    assert widths[variant] >= 2, "fixture must have a multi-Analysis variant"
    start = int(offsets[variant])
    analysis[start], analysis[start + 1] = analysis[start + 1], analysis[start]
    index["analysis_index"][...] = analysis.astype(index["analysis_index"].dtype)



def test_rows_out_of_order_are_found_across_a_window_edge(
    observed_ssf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index is read a window at a time; a variant's run crossing a window's
    edge is compared across it, with the row before the window carried in."""
    monkeypatch.setattr(by_variant_rules, "_WINDOW", 1)
    store = _copy_and_validate(observed_ssf, tmp_path)
    _swap_two_analyses_of_one_variant(store)

    result = validate_store(store)

    assert result.failed() == {"by_variant.order"}, result.errors
    assert result.errors == [
        "data.zarr/ragged/by_variant/analysis_index is not non-decreasing within "
        "a variant's block"
    ]



def test_validation_rejects_a_broken_offsets(observed_ssf: Path, tmp_path: Path) -> None:
    store = _copy_and_validate(observed_ssf, tmp_path)
    index = store / "data.zarr" / "ragged" / BY_VARIANT_GROUP
    offsets = np.asarray(store_arrays.open_group(index)["offsets"][:])
    offsets[0] = 1  # no longer spans [0, N)
    _damage(index, "offsets", offsets)
    result = validate_store(store)
    assert not result.ok
    assert any("offsets" in error for error in result.errors), result.errors



def test_augment_adds_the_index_and_records_provenance(observed_ssf: Path, tmp_path: Path) -> None:
    store = _strip_variant_index(_copy_and_validate(observed_ssf, tmp_path))
    assert not has_variant_index(store)
    result = add_variant_index(store)
    assert result.n_rows == int(np.asarray(open_store(store).arrays()["ragged"]["offsets"][-1]))
    assert has_variant_index(store)
    block = open_store(store).manifest.provenance["ragged"]["by_variant"]
    assert block["n_rows"] == result.n_rows
    assert validate_store(store).ok, validate_store(store).errors
    with pytest.raises(VariantIndexError):
        add_variant_index(store)



def test_augment_refuses_031_on_a_ragged_release_before_writing(tmp_path: Path) -> None:
    store = _strip_variant_index(_build_ssf_store(tmp_path / "aug", store_id="aug"))
    manifest_path = store / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["format_version"] == "0.3.0"
    manifest["format_version"] = "0.3.1"
    manifest_path.write_text(json.dumps(manifest))
    assert not has_variant_index(store)
    before = manifest_path.read_bytes()

    with pytest.raises(VariantIndexError, match="stamped 0.3.1.*source_alid_collisions"):
        add_variant_index(store)

    assert not has_variant_index(store)
    assert manifest_path.read_bytes() == before



@pytest.mark.parametrize(("fault", "message"), [
    ("orphan", "is not recorded"),
    ("missing", "the collision record names it, and it is missing"),
])
def test_augment_refuses_an_inconsistent_collision_file_set_before_writing(
    splice_seed: Path, tmp_path: Path, fault: str, message: str,
) -> None:
    from opengwasdb.store.collisions import COLLIDED_FILENAME, COLLISIONS

    store = _strip_variant_index(Path(copytree(splice_seed, tmp_path / "hybrid")))
    manifest_path = store / "manifest.json"
    if fault == "orphan":
        manifest = json.loads(manifest_path.read_text())
        manifest["format_version"] = "0.3.0"
        del manifest["provenance"]["build_inputs"][COLLISIONS]
        manifest_path.write_text(json.dumps(manifest))
    else:
        (store / COLLIDED_FILENAME).unlink()
    assert not has_variant_index(store)
    before = manifest_path.read_bytes()

    with pytest.raises(VariantIndexError, match=message):
        add_variant_index(store)

    assert not has_variant_index(store)
    assert manifest_path.read_bytes() == before



def test_validate_fails_when_variant_index_missing(
    observed_ssf: Path, tmp_path: Path
) -> None:
    """Validation fails on a missing variant index."""
    store = _strip_variant_index(_copy_and_validate(observed_ssf, tmp_path))
    result = validate_store(store)
    assert not result.ok
    assert any("by_variant" in err for err in result.errors)



@pytest.fixture(scope="module")
def legacy_ssf(observed_ssf: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 0.1.0 relayout of `observed_ssf`, which validates as one. Never written to."""
    from legacy_fixtures import relayout_as_0_1_0

    legacy = relayout_as_0_1_0(
        observed_ssf, tmp_path_factory.mktemp("variant_index_0_1_0") / "legacy.opengwasdb"
    )
    assert open_store(legacy).manifest.format_version == "0.1.0"
    assert validate_store(legacy).ok, validate_store(legacy).errors
    return legacy



def _as_0_1_0(legacy: Path, tmp_path: Path) -> Path:
    """A private copy of the 0.1.0 fixture."""
    return Path(copytree(legacy, tmp_path / "legacy.opengwasdb"))



def test_a_0_1_0_component_need_not_carry_the_variant_index(
    legacy_ssf: Path, tmp_path: Path
) -> None:
    """Spec §11.1 requires the index "in format_version 0.2.0" (#380).

    OGS-00004, -00005 and -00007 are 0.1.0 releases built before the index
    existed; requiring it failed them for a group their format never had. The
    rule records the absence as a skip, with its reason, not as a pass.
    """
    legacy = _strip_variant_index(_as_0_1_0(legacy_ssf, tmp_path))
    assert BY_VARIANT_GROUP not in open_store(legacy).arrays(mode="r")["ragged"]

    result = validate_store(legacy)

    assert result.ok, result.errors
    assert result.skipped["by_variant.present"] == (
        "a format 0.1.0 component need not carry the variant-centric index (spec §11.1)",
    )



def test_a_0_1_0_manifest_that_records_an_absent_index_still_fails(
    legacy_ssf: Path, tmp_path: Path
) -> None:
    """A manifest that records an index the release does not carry is wrong in any format."""
    legacy = _as_0_1_0(legacy_ssf, tmp_path)
    shutil.rmtree(legacy / "data.zarr" / "ragged" / BY_VARIANT_GROUP)

    result = validate_store(legacy)

    assert result.failed() == {"by_variant.present"}
    assert "the index it describes is absent" in result.errors[0]



def _ragged(store: Path) -> Path:
    return store / "data.zarr" / "ragged"



def test_validation_rejects_a_wrong_index_inner_chunk(observed_ssf: Path, tmp_path: Path) -> None:
    """The index's recorded layout must match the role policy, hint included."""
    store = _copy_and_validate(observed_ssf, tmp_path)
    root = store_arrays.open_group_for_write(store / "data.zarr" / "ragged", "a")
    index = root[BY_VARIANT_GROUP]
    analysis_index = np.asarray(index["analysis_index"][:], dtype=np.int32)
    store_arrays.create_array(
        index,
        "analysis_index",
        store_layout.ArrayRole.ASSOCIATION_SEQUENCE,
        data=analysis_index,
        dtype=np.int32,
        compressor=store_arrays.compressor(),
        hint=(100_000,),  # the policy's declared chunk is 200,000
        overwrite=True,
    )
    result = validate_store(store)
    assert not result.ok
    assert any("inner chunk" in error for error in result.errors), result.errors



def test_cli_build_variant_index_adds_it_and_refuses_0_1_0(
    observed_ssf: Path, legacy_ssf: Path, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    runner = CliRunner()
    store = _strip_variant_index(_copy_and_validate(observed_ssf, tmp_path))
    result = runner.invoke(app, ["build-variant-index", str(store)])
    assert result.exit_code == 0, result.output
    assert has_variant_index(store)

    legacy = _strip_variant_index(_as_0_1_0(legacy_ssf, tmp_path))
    refused = runner.invoke(app, ["build-variant-index", str(legacy)])
    assert refused.exit_code != 0
    assert "convert_store_to_0_2_0" in refused.output, refused.output



def test_peak_rss_reports_a_high_water_mark_not_the_current_rss() -> None:
    """`_peak_rss_bytes` reports a peak, not the RSS left after the build.

    #252 review round 4, finding 1: a `statm` sample taken once the build
    returned reported the process's baseline for a 9.9 GiB build.  The
    allocate/free/report sequence runs in a **fresh interpreter** (review
    round 5, finding 1): in a larger process the freed 512 MB sits under the
    process's own footprint, so a current-RSS read would pass the assertion by
    accident and the test could not fail.  A fresh process starts around
    150 MB, so the old function returns well under the allocation.
    """
    import subprocess

    program = (
        "import gc\n"
        "import numpy as np\n"
        "from opengwasdb.layouts.ragged.by_variant import _peak_rss_bytes\n"
        "block = np.ones(512 * 1024 * 1024 // 8, dtype=np.float64)\n"
        "del block\n"
        "gc.collect()\n"
        "print(_peak_rss_bytes())\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", program], capture_output=True, text=True, check=True
    )
    allocation = 512 * 1024 * 1024
    peak = int(completed.stdout.strip().splitlines()[-1])
    assert peak >= allocation, (
        f"a fresh interpreter reported a peak of {peak} bytes after making and "
        f"freeing a {allocation}-byte allocation; that is the current RSS, not a peak"
    )



def test_augment_recovers_a_leftover_building_group(observed_ssf: Path, tmp_path: Path) -> None:
    """A process killed during the build leaves `.building`, which is dropped."""
    store = _strip_variant_index(_copy_and_validate(observed_ssf, tmp_path))
    building = _ragged(store) / f"{BY_VARIANT_GROUP}.building"
    building.mkdir()
    (building / "zarr.json").write_text("{}")
    add_variant_index(store)
    assert has_variant_index(store)
    assert not building.exists()



def test_augment_recovers_a_half_finished_swap(observed_ssf: Path, tmp_path: Path) -> None:
    """A kill between the two install renames leaves `.old`; the next run restores it."""
    store = _copy_and_validate(observed_ssf, tmp_path)
    index = _ragged(store) / BY_VARIANT_GROUP
    old = _ragged(store) / f"{BY_VARIANT_GROUP}.variant-index.old"
    os.replace(index, old)  # target missing, backup holds the whole index
    add_variant_index(store, force=True)
    assert has_variant_index(store)
    assert not old.exists()
    assert validate_store(store).ok, validate_store(store).errors



def test_augment_restores_consolidated_metadata_on_failure(
    observed_ssf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zarr

    store = _strip_variant_index(
        _copy_and_validate(observed_ssf, tmp_path)
    )
    data_root = store / "data.zarr"
    zarr.consolidate_metadata(str(data_root), zarr_format=3)
    record_before = (data_root / "zarr.json").read_bytes()

    import opengwasdb.layouts.ragged.by_variant as module

    def _boom(_store_path: str | Path, _result: object) -> None:
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(module, "_record_index_in_manifest", _boom)
    with pytest.raises(RuntimeError):
        add_variant_index(store)
    assert (data_root / "zarr.json").read_bytes() == record_before, (
        "the consolidated record must be restored byte for byte"
    )
    assert not (data_root / "ragged" / BY_VARIANT_GROUP).exists()



def test_augment_refreshes_consolidated_metadata(observed_ssf: Path, tmp_path: Path) -> None:
    import zarr

    store = _strip_variant_index(
        _copy_and_validate(observed_ssf, tmp_path)
    )
    data_root = store / "data.zarr"
    zarr.consolidate_metadata(str(data_root), zarr_format=3)
    assert zarr.open_group(str(data_root), mode="r").metadata.consolidated_metadata is not None

    add_variant_index(store)

    assert has_variant_index(store)
    record = loads((data_root / "zarr.json").read_text())
    assert record.get("consolidated_metadata") is not None, "the record must be refreshed"
    # The refreshed record describes the group: a fresh open sees the new array.
    group = zarr.open_group(str(data_root), mode="r")
    assert "by_variant" in group["ragged"]
