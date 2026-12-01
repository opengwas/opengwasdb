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
from contextlib import contextmanager
from json import loads
from pathlib import Path
from shutil import copytree
from typing import Any

import numpy as np
import pytest
import zarr
from test_ragged_build_besd import _make_besd_fixture
from test_ragged_build_ssf import _make_fixture
from test_ragged_completion import _RESULT_KEYS
from test_ragged_residual_completion import RaggedResidualScenario

from opengwasdb.layouts.ragged import by_variant
from opengwasdb.layouts.ragged.build_besd import build_ragged_from_besd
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
def observed_besd(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A BESD-built Ragged store: no EAF array at all (ADR 0036)."""
    root = tmp_path_factory.mktemp("variant_index_besd")
    prefix = _make_besd_fixture(root)
    store = root / "ragged.opengwasdb"
    build_ragged_from_besd(
        prefix, store, store_id="idx-besd", release_id="v1", tissue="Blood",
        association_coverage="cis_and_signals",
    )
    return store


@pytest.fixture(scope="module")
def residual(tmp_path_factory: pytest.TempPathFactory) -> RaggedResidualScenario:
    """A completed fixture with residual-coded SE and imputed cells.

    The one fixture whose index must carry `imputed` and a re-keyed SE
    exception table, so a duplicate that dropped either is caught.
    """
    return RaggedResidualScenario(tmp_path_factory)


# ── the strict path/role mapper (red before it existed) ─────────────────────


def test_path_mapper_learns_the_index_leaves() -> None:
    assert store_arrays.role_for_array_path("ragged/by_variant/offsets") is (
        store_layout.ArrayRole.RAGGED_PER_VARIANT
    )
    for leaf in _CORE_LEAVES + ("eaf", "imputed"):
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


def test_group_mapper_records_the_index_group() -> None:
    assert store_arrays.is_recorded_group_path("ragged/by_variant")
    assert not store_arrays.is_recorded_group_path("ragged/by_variant/deeper")
    assert not store_arrays.is_recorded_group_path("ragged/other")


def test_offsets_hint_is_a_path_fact() -> None:
    assert (
        store_arrays.inner_chunk_hint_for_path("ragged/by_variant/offsets")
        == store_arrays.BY_VARIANT_OFFSETS_CHUNK
    )
    assert store_arrays.inner_chunk_hint_for_path("ragged/eaf_baseline") is None
    # The role's default follows the plane (200,000), which is why the path
    # hint is needed: without it a query reading one variant decompresses
    # 200,000 offsets.
    default = store_layout.chunk_layout(
        store_layout.ArrayRole.RAGGED_PER_VARIANT, (3,), component_chunk=200_000
    )
    hinted = store_layout.chunk_layout(
        store_layout.ArrayRole.RAGGED_PER_VARIANT,
        (3,),
        hint=store_arrays.inner_chunk_hint_for_path("ragged/by_variant/offsets"),
    )
    assert default == (3,)
    assert hinted == (3,)


# ── the builder writes the layout ADR 0060 decides ─────────────────────────


def test_builder_writes_the_decided_layout(observed_ssf: Path) -> None:
    assert has_variant_index(observed_ssf), "the SSF builder must write the index by default"
    root = open_store(observed_ssf).arrays(mode="r")["ragged"]
    index = root[BY_VARIANT_GROUP]
    n_axis = open_store(observed_ssf).manifest.provenance["n_variants"]
    assert root["offsets"].shape[0] - 1 == 2, "fixture must have two Analyses"
    assert index["offsets"].shape[0] == n_axis + 1
    assert set(index.array_keys()) >= set(_CORE_LEAVES)
    # The offsets array takes the path hint, clipped to its own length...
    assert int(index["offsets"].chunks[0]) == min(store_arrays.BY_VARIANT_OFFSETS_CHUNK, n_axis + 1)
    assert int(index["offsets"].shards[0]) % int(index["offsets"].chunks[0]) == 0
    # ...and a sequence leaf keeps the role's declared inner chunk.
    for leaf in _CORE_LEAVES:
        assert int(index[leaf].chunks[0]) == 200_000
    # The decided shards for a full-size array (ADR 0060): 10 M for the offset
    # axis, 50 M for the sequences.  A tiny fixture clips them to its own
    # extent, which is why the roles are checked on a large synthetic shape.
    assert store_layout.shard_layout(
        store_layout.ArrayRole.RAGGED_PER_VARIANT, (200_000_000,), inner_chunk=(1_000,)
    ) == (10_000_000,)
    assert store_layout.shard_layout(
        store_layout.ArrayRole.ASSOCIATION_SEQUENCE,
        (200_000_000,),
        inner_chunk=(200_000,),
    ) == (50_000_000,)
    # The variant axis is the store's own for a standalone Ragged component.
    assert int(index["offsets"][-1]) == int(root["offsets"][-1])


def test_eaf_is_absent_on_a_besd_build_like_the_component(observed_besd: Path) -> None:
    root = open_store(observed_besd).arrays(mode="r")["ragged"]
    assert "eaf" not in root
    assert "eaf" not in root[BY_VARIANT_GROUP]
    assert "z" in root[BY_VARIANT_GROUP]


def test_imputed_and_se_exceptions_are_duplicated(residual: RaggedResidualScenario) -> None:
    root = open_store(residual.completed).arrays(mode="r")["ragged"]
    index = root[BY_VARIANT_GROUP]
    assert "imputed" in root and "imputed" in index
    assert int(index["imputed"][:].sum()) > 0, "fixture must carry imputed cells"
    assert "se_exception_index" in root and "se_exception_index" in index
    assert len(index["se_exception_index"][:]) > 0, "fixture must carry SE exceptions"


# ── identity: indexed vs the step-3 scan, and the reader vs the CSR ─────────


def _canonical(result: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    order = np.lexsort(
        (np.asarray(result["analysis_index"]), np.asarray(result["variant_index"]))
    )
    return {key: np.asarray(result[key])[order] for key in result}


@pytest.mark.parametrize("fixture_name", ["observed_ssf", "observed_besd", "residual"])
def test_variant_shapes_match_analysis_side_oracle(
    request: pytest.FixtureRequest, fixture_name: str
) -> None:
    from test_variant_side_scans import _canonical as canon
    from test_variant_side_scans import _ragged_oracle

    fixture = request.getfixturevalue(fixture_name)
    store = fixture.completed if hasattr(fixture, "completed") else fixture
    with query_store(store) as query:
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
            query, np.array([target.variant_index]), analysis_ids=analysis_ids, observed_only=False
        )
        assert len(got_phewas["z"]) == len(want_phewas["z"])
        for key in _RESULT_KEYS:
            np.testing.assert_array_equal(
                canon(got_phewas)[key], canon(want_phewas)[key], err_msg=f"phewas:{key}"
            )

        got_range = query.range_phewas("1", 0, 2_000_000)
        want_range = _ragged_oracle(
            query, wanted_range, analysis_ids=analysis_ids, observed_only=False
        )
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


def test_a_range_block_holds_only_the_ranges_variants(observed_ssf: Path) -> None:
    reader = ByVariantReader(observed_ssf)
    low, high = 0, reader.n_axis - 1
    first, last = reader.rows_for_variant_range(low, high, expect_space=reader.index_space)
    decoded = reader.decode(low, high, first, last, expect_space=reader.index_space)
    assert len(decoded["z"]) == last - first
    assert decoded["variant_index"].min() >= low
    assert decoded["variant_index"].max() <= high


# ── validation (red: a damaged index passed silently before) ────────────────


def _copy_and_validate(source: Path, tmp_path: Path) -> Path:
    store = tmp_path / f"{source.name}.copy"
    copytree(source, store)
    return store


def _damage(index: Path, name: str, values: np.ndarray) -> None:
    """Write `values` into a `by_variant/<name>` array, whole, in place."""
    root = store_arrays.open_group_for_write(index, "a")
    root[name][...] = values


def test_validation_accepts_the_built_index(
    observed_ssf: Path, residual: RaggedResidualScenario
) -> None:
    assert validate_store(observed_ssf).ok, validate_store(observed_ssf).errors
    assert validate_store(residual.completed).ok, validate_store(residual.completed).errors


def test_validation_rejects_a_wrong_code(observed_ssf: Path, tmp_path: Path) -> None:
    store = _copy_and_validate(observed_ssf, tmp_path)
    index = store / "data.zarr" / "ragged" / BY_VARIANT_GROUP
    z = np.asarray(store_arrays.open_group(index)["z"][:])
    z[0] = z[0] + 1
    _damage(index, "z", z)
    result = validate_store(store)
    assert not result.ok
    assert any(BY_VARIANT_GROUP in error for error in result.errors), result.errors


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


def test_validation_rejects_a_swapped_analysis(observed_ssf: Path, tmp_path: Path) -> None:
    store = _copy_and_validate(observed_ssf, tmp_path)
    _swap_two_analyses_of_one_variant(store)
    result = validate_store(store)
    assert not result.ok
    assert any(BY_VARIANT_GROUP in error for error in result.errors), result.errors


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


def test_validation_rejects_a_stale_index_after_a_row_changes(
    residual: RaggedResidualScenario, tmp_path: Path
) -> None:
    """A valid index made stale by changing the Analysis-sorted plane fails."""
    store = _copy_and_validate(residual.completed, tmp_path)
    root = store_arrays.open_group_for_write(store / "data.zarr" / "ragged", "a")
    z = np.asarray(root["z"][:])
    changed = z.copy()
    changed[0] = np.int16(changed[0] + 1)
    root["z"][...] = changed
    result = validate_store(store)
    assert not result.ok
    assert any(
        "digest" in error or "counts" in error or BY_VARIANT_GROUP in error
        for error in result.errors
    )


# ── the augment command ─────────────────────────────────────────────────────


def test_augment_adds_the_index_and_records_provenance(tmp_path: Path) -> None:
    store = _strip_variant_index(_build_ssf_store(tmp_path / "aug", store_id="aug"))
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


def test_augment_never_leaves_the_retired_coverage_spelling(tmp_path: Path) -> None:
    """The augment rewrites `manifest.json` as JSON to record the index, so the
    coverage it leaves behind is the source's spelling. Writing an in-place
    edit in the retired vocabulary would keep `full` alive in a manifest this
    build just wrote (#298)."""
    store = _strip_variant_index(_build_ssf_store(tmp_path / "coverage", store_id="cov"))
    manifest_path = store / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["association_coverage"] = "full"
    manifest_path.write_text(json.dumps(manifest))

    add_variant_index(store)

    assert json.loads(manifest_path.read_text())["association_coverage"] == "gwas"
    assert validate_store(store).ok, validate_store(store).errors


def test_augment_is_idempotent(tmp_path: Path) -> None:
    """Rebuilding an already-indexed store with force=True produces a valid release."""
    store = _strip_variant_index(_build_ssf_store(tmp_path / "idempotent", store_id="idx"))
    result1 = add_variant_index(store)
    assert validate_store(store).ok, validate_store(store).errors
    result2 = add_variant_index(store, force=True)
    assert validate_store(store).ok, validate_store(store).errors
    assert result1.n_rows == result2.n_rows


def test_query_facade_refuses_store_without_variant_index(
    observed_ssf: Path, tmp_path: Path
) -> None:
    """Opening an unindexed store raises VariantIndexError naming ogdb build-variant-index."""
    store = _strip_variant_index(_copy_and_validate(observed_ssf, tmp_path))
    with pytest.raises(VariantIndexError, match="ogdb build-variant-index"):
        query_store(store)


def test_validate_fails_when_variant_index_missing(
    observed_ssf: Path, tmp_path: Path
) -> None:
    """Validation fails on a missing variant index."""
    store = _strip_variant_index(_copy_and_validate(observed_ssf, tmp_path))
    result = validate_store(store)
    assert not result.ok
    assert any("by_variant" in err for err in result.errors)


def _as_0_1_0(store: Path, tmp_path: Path) -> Path:
    """A 0.1.0 copy of `store`, which validates as one."""
    from legacy_fixtures import relayout_as_0_1_0

    legacy = relayout_as_0_1_0(store, tmp_path / "legacy.opengwasdb")
    assert open_store(legacy).manifest.format_version == "0.1.0"
    assert validate_store(legacy).ok, validate_store(legacy).errors
    return legacy


def test_a_0_1_0_component_need_not_carry_the_variant_index(
    observed_ssf: Path, tmp_path: Path
) -> None:
    """Spec §11.1 requires the index "in format_version 0.2.0" (#380).

    OGS-00004, -00005 and -00007 are 0.1.0 releases built before the index
    existed; requiring it failed them for a group their format never had. The
    rule records the absence as a skip, with its reason, not as a pass.
    """
    legacy = _strip_variant_index(_as_0_1_0(observed_ssf, tmp_path))
    assert BY_VARIANT_GROUP not in open_store(legacy).arrays(mode="r")["ragged"]

    result = validate_store(legacy)

    assert result.ok, result.errors
    assert result.skipped["by_variant.present"] == (
        "a format 0.1.0 component need not carry the variant-centric index (spec §11.1)",
    )


def test_a_0_1_0_component_that_carries_the_variant_index_is_still_checked(
    observed_ssf: Path, tmp_path: Path
) -> None:
    """Carrying the index is optional in 0.1.0; disagreeing with it is not."""
    legacy = _as_0_1_0(observed_ssf, tmp_path)
    _swap_two_analyses_of_one_variant(legacy)

    result = validate_store(legacy)

    assert result.failed() == {"by_variant.order"}, result.errors


def test_a_0_1_0_manifest_that_records_an_absent_index_still_fails(
    observed_ssf: Path, tmp_path: Path
) -> None:
    """A manifest that records an index the release does not carry is wrong in any format."""
    legacy = _as_0_1_0(observed_ssf, tmp_path)
    shutil.rmtree(legacy / "data.zarr" / "ragged" / BY_VARIANT_GROUP)

    result = validate_store(legacy)

    assert result.failed() == {"by_variant.present"}
    assert "the index it describes is absent" in result.errors[0]


def test_cli_rejects_no_variant_index_option() -> None:
    """CLI builders no longer accept --no-variant-index."""
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    runner = CliRunner()
    for cmd in (
        "build-ragged-ssf",
        "build-ragged-besd",
        "build-hybrid",
        "build-hybrid-from-catalogue",
    ):
        result = runner.invoke(app, [cmd, "--help"])
        assert "--no-variant-index" not in result.output, (
            f"{cmd} still advertises --no-variant-index"
        )


def test_completion_rebuilds_the_index(residual: RaggedResidualScenario) -> None:
    """A completed release's index describes the completed planes (ruling Q3).

    The observed source carries an index too; the completion remaps the variant
    axis and adds imputed cells, so carrying the source's index forward would
    be stale -- exactly what these two checks reject.
    """
    source_root = open_store(residual.source).arrays(mode="r")["ragged"]
    completed_root = open_store(residual.completed).arrays(mode="r")["ragged"]
    assert BY_VARIANT_GROUP in source_root and BY_VARIANT_GROUP in completed_root
    source_rows = int(source_root[BY_VARIANT_GROUP]["offsets"][-1])
    completed_rows = int(completed_root[BY_VARIANT_GROUP]["offsets"][-1])
    assert completed_rows == int(completed_root["offsets"][-1])
    assert completed_rows != source_rows, (
        "the completion added rows; a carried-forward index would still hold the "
        "source's count"
    )
    result = validate_store(residual.completed)
    assert result.ok, result.errors


def test_augment_rebuilds_with_force(tmp_path: Path) -> None:
    store = _build_ssf_store(tmp_path / "aug-force", store_id="aug")
    add_variant_index(store, force=True)
    assert validate_store(store).ok, validate_store(store).errors


def test_augment_rolls_back_when_the_install_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _strip_variant_index(_build_ssf_store(tmp_path / "aug-rollback", store_id="aug"))
    before = (store / "manifest.json").read_bytes()

    import opengwasdb.layouts.ragged.by_variant as module

    def _boom(_store_path: str | Path, _result: object) -> None:
        raise RuntimeError("simulated crash after the group was installed")

    monkeypatch.setattr(module, "_record_index_in_manifest", _boom)
    with pytest.raises(RuntimeError):
        add_variant_index(store)
    assert not (store / "data.zarr" / "ragged" / BY_VARIANT_GROUP).exists()
    assert not (store / "data.zarr" / "ragged" / f"{BY_VARIANT_GROUP}.building").exists()
    assert (store / "manifest.json").read_bytes() == before


def _ragged(store: Path) -> Path:
    return store / "data.zarr" / "ragged"


def test_reader_refuses_a_missing_required_array(tmp_path: Path) -> None:
    """A missing `by_variant/z` is a named error, not a bare KeyError later."""
    from opengwasdb.store_reader.by_variant import ByVariantReader

    store = _build_ssf_store(tmp_path / "missing-array", store_id="idx")
    root = store_arrays.open_group_for_write(store / "data.zarr" / "ragged", "a")
    del root[BY_VARIANT_GROUP]["z"]
    with pytest.raises(ValueError, match="missing"):
        ByVariantReader(store)


def test_reader_refuses_a_stale_index_at_open(tmp_path: Path) -> None:
    """`offsets[-1]` must equal the component's row count, or the index is stale."""
    from opengwasdb.store_reader.by_variant import ByVariantReader

    store = _build_ssf_store(tmp_path / "stale-at-open", store_id="idx")
    root = store_arrays.open_group_for_write(store / "data.zarr" / "ragged", "a")
    offsets = np.asarray(root[BY_VARIANT_GROUP]["offsets"][:])
    offsets[-1] = int(offsets[-1]) + 1
    root[BY_VARIANT_GROUP]["offsets"][:] = offsets
    with pytest.raises(ValueError, match="stale"):
        ByVariantReader(store)


def test_reader_refuses_a_missing_imputed_mask_on_reference_eaf(
    residual: RaggedResidualScenario, tmp_path: Path
) -> None:
    """A reference-EAF release without the index's mask must raise, not read zeros."""
    from opengwasdb.store_reader.by_variant import ByVariantReader
    from opengwasdb.store_reader.encoding.plan import EafBaselineError

    # A copy, so the destructive edit does not damage the module-scoped fixture
    # for the tests that share it (review round 2, finding 6).
    copied = tmp_path / "residual-copy"
    copytree(residual.completed, copied)
    root = store_arrays.open_group_for_write(copied / "data.zarr" / "ragged", "a")
    del root[BY_VARIANT_GROUP]["imputed"]
    with pytest.raises(EafBaselineError, match="imputed"):
        ByVariantReader(copied)


def test_validation_rejects_a_wrong_index_inner_chunk(tmp_path: Path) -> None:
    """The index's recorded layout must match the role policy, hint included."""
    store = _build_ssf_store(tmp_path / "wrong-chunk", store_id="idx")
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


def test_validation_rejects_a_missing_index_array(tmp_path: Path) -> None:
    store = _build_ssf_store(tmp_path / "missing-index-array", store_id="idx")
    root = store_arrays.open_group_for_write(store / "data.zarr" / "ragged", "a")
    del root[BY_VARIANT_GROUP]["analysis_index"]
    result = validate_store(store)
    assert not result.ok
    assert any("analysis_index" in error for error in result.errors), result.errors


def test_cli_build_variant_index_adds_it_and_refuses_0_1_0(tmp_path: Path) -> None:
    from legacy_fixtures import relayout_as_0_1_0
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    runner = CliRunner()
    store = _strip_variant_index(_build_ssf_store(tmp_path / "cli", store_id="cli"))
    result = runner.invoke(app, ["build-variant-index", str(store)])
    assert result.exit_code == 0, result.output
    assert has_variant_index(store)

    legacy = relayout_as_0_1_0(store, tmp_path / "cli-0.1.0")
    refused = runner.invoke(app, ["build-variant-index", str(legacy)])
    assert refused.exit_code != 0
    assert "convert_store_to_0_2_0" in refused.output, refused.output


def test_windowed_exception_table_reads_only_the_window() -> None:
    """A lookup on a multi-chunk table reads O(log + answer) cells, not the table.

    #252 review round 1, finding 2: the indexed decode read whole exception
    tables (2.1 GiB at OGS-00011).  This counts the cells the windowed table's
    `lookup` reads and asserts it is a small fraction of a 20 M-entry table.
    """
    total = 20_000_000  # 100 inner chunks (200,000 each) -- too many to read whole
    index = np.arange(total, dtype=np.int64) * 2  # positions 0, 2, 4, ...
    value = np.linspace(0.0, 1.0, total).astype(np.float32)
    counter = _CellCounter()
    with _windowed_table(index, value, 200_000, counter) as table:
        positions = index[-3:].copy()  # the table's tail
        got = table.lookup(positions)
        np.testing.assert_allclose(got, value[-3:])
    assert counter.cells < total // 4, (
        f"the windowed lookup read {counter.cells} of {total} cells; it must read a window"
    )


def test_windowed_exception_table_is_bounded_by_scattered_positions() -> None:
    """Scattered lookups read one chunk per position, not the whole span.

    #252 review round 2, finding 3: the window was `[min, max]`, so 20 cells
    picked across the table read everything between them (1.69 GiB on
    OGS-00011).  This builds a 512-chunk table, looks up 10 positions spread
    across it, and asserts the first lookup reads well under the span and a
    second reads almost nothing (the chunk-edge cache).
    """
    total = 32768  # 512 inner chunks of 64
    chunk = 64
    index = np.arange(total, dtype=np.int64) * 3
    value = np.linspace(0.0, 1.0, total).astype(np.float32)

    counter = _CellCounter()
    # A small scan window, so the scattered path reads several windows rather
    # than the whole table in one.
    from opengwasdb.store_reader.encoding.codec import WindowedExactTable

    original_window = WindowedExactTable.scan_window_entries
    WindowedExactTable.scan_window_entries = chunk * 8
    try:
        with _windowed_table(index, value, chunk, counter) as table:
            wanted = np.array(
                [index[i] for i in list(range(0, total, total // 10))[:10]], dtype=np.int64
            )
            assert len(wanted) == 10
            first = counter.cells
            got = table.lookup(wanted)
            read_first = counter.cells - first
            second = counter.cells
            table.lookup(wanted)
            read_second = counter.cells - second
            # The answer is right, and a scattered lookup reads windows rather
            # than the whole span between the first and last position.
            np.testing.assert_allclose(got, value[np.searchsorted(index, wanted)])
            assert len(wanted) < total // chunk, (
                "the fixture must have more chunks than positions for the bound to mean "
                "anything"
            )
            assert read_second < total, (
                f"a scattered lookup read {read_second} cells against a {total}-cell table; "
                "it must read windows, not the whole table"
            )
            assert read_second <= read_first, (
                f"a repeat read {read_second} cells against a first read of {read_first}; "
                "the chunk-edge cache must not make it worse"
            )
    finally:
        WindowedExactTable.scan_window_entries = original_window


class _CellCounter:
    def __init__(self) -> None:
        self.cells = 0
        self.calls = 0


class _CountedArray:
    def __init__(self, array: Any, counter: _CellCounter) -> None:
        self._array = array
        self._counter = counter

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._array.shape)

    @property
    def chunks(self) -> tuple[int, ...]:
        return tuple(self._array.chunks)

    def __getitem__(self, key: object) -> np.ndarray:
        out = self._array[key]
        self._counter.cells += int(np.size(out))
        self._counter.calls += 1
        return out


class _CountedGroup(dict):
    def __init__(self, arrays: dict) -> None:
        super().__init__(arrays)
        self._arrays = arrays

    def __getitem__(self, key: str) -> object:
        return self._arrays[key]

    def __contains__(self, key: object) -> bool:
        return key in self._arrays


@contextmanager
def _windowed_table(
    index: np.ndarray, value: np.ndarray, chunk: int, counter: _CellCounter
):
    """A `WindowedExactTable` over a real zarr group, counting cells read."""
    import tempfile

    from opengwasdb.store import arrays as store_arrays
    from opengwasdb.store_reader.encoding.codec import EafExceptionTable, WindowedExactTable

    directory = tempfile.mkdtemp(prefix="windowed-table-")
    root = store_arrays.open_group_for_write(Path(directory) / "t.zarr", "w")
    store_arrays.create_array(
        root, "eaf_exception_index", store_layout.ArrayRole.RAGGED_EXCEPTION_TABLE,
        data=index, dtype=np.int64, compressor=None, hint=chunk,
    )
    store_arrays.create_array(
        root, "eaf_exception_value", store_layout.ArrayRole.RAGGED_EXCEPTION_TABLE,
        data=value, dtype=np.float32, compressor=None, hint=chunk,
    )
    group = _CountedGroup(
        {
            "eaf_exception_index": _CountedArray(root["eaf_exception_index"], counter),
            "eaf_exception_value": _CountedArray(root["eaf_exception_value"], counter),
        }
    )
    try:
        yield WindowedExactTable.of(group, EafExceptionTable)
    finally:
        shutil.rmtree(directory)


def test_windowed_exception_table_reads_a_clustered_range_as_one_span() -> None:
    """A clustered lookup reads the span once, not one chunk per position.

    #252 round-2 regression: an analysis-side bulk decode passes a contiguous
    range of exception positions; scanning chunk by chunk there is 2.6x slower
    than one `searchsorted` over the span.  This asserts the span path.
    """
    entries, chunk = 32768, 64  # 512 inner chunks
    positions = np.arange(entries, dtype=np.int64) * 3
    freqs = np.linspace(0.0, 1.0, entries).astype(np.float32)
    counter = _CellCounter()
    with _windowed_table(positions, freqs, chunk, counter) as table:
        wanted = positions[:1000].copy()  # 1,000 adjacent entries
        first = counter.cells
        got = table.lookup(wanted)
        read = counter.cells - first
        np.testing.assert_allclose(got, freqs[:1000])
        # The span is 1,000 entries = 16 chunks; allow the bisect and slack, but
        # refuse anything near one chunk per position.
        assert read <= 60 * chunk, (
            f"clustered lookup read {read} cells for {len(wanted)} adjacent positions"
        )


def test_windowed_exception_table_bounds_the_number_of_zarr_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scattered lookup must not issue one zarr read per inner chunk.

    #252 round-3 finding 1: the per-chunk scan paid one zarr read per chunk per
    call, so a Dense column's ~1 M exception cells over a 165 M-entry table cost
    6-9 s.  This counts **zarr reads** (not cells) with the window set to the
    whole table, so the new batched scan needs one window read and the old
    per-chunk scan needs one per position.
    """
    from opengwasdb.store_reader.encoding.codec import WindowedExactTable

    total = 32768  # 512 inner chunks of 64
    chunk = 64
    index = np.arange(total, dtype=np.int64) * 3
    value = np.linspace(0.0, 1.0, total).astype(np.float32)
    monkeypatch.setattr(WindowedExactTable, "scan_window_entries", total)
    counter = _CellCounter()
    with _windowed_table(index, value, chunk, counter) as table:
        wanted = np.array(
            [index[i] for i in list(range(0, total, total // 40))[:40]], dtype=np.int64
        )
        assert len(wanted) == 40
        counter.calls = 0
        got = table.lookup(wanted)
        reads = counter.calls
        np.testing.assert_allclose(got, value[np.searchsorted(index, wanted)])
    # One window read (index + value) plus the bisect's cached chunk edges.  The
    # per-chunk scan issued roughly one data read per position.
    assert reads <= 60, f"scattered lookup issued {reads} zarr reads for {len(wanted)} positions"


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


def test_windowed_exception_table_scans_a_sparse_scatter_chunk_by_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A window holding few positions is not read whole.

    #252 review round 4, finding 2: production windows hold 40 chunks (~96 MB),
    so five scattered cells paid five whole windows.  This uses the production
    window shape and five positions and bounds the cells read to a small
    multiple of `positions x chunk x 2`, which the always-batch scan cannot
    meet (it reads a whole window per touched window).
    """
    from opengwasdb.store_reader.encoding.codec import WindowedExactTable

    total, chunk, window_chunks = 32768, 64, 40  # 512 chunks; production window = 40
    monkeypatch.setattr(WindowedExactTable, "scan_window_entries", chunk * window_chunks)
    index = np.arange(total, dtype=np.int64) * 3
    value = np.linspace(0.0, 1.0, total).astype(np.float32)
    counter = _CellCounter()
    with _windowed_table(index, value, chunk, counter) as table:
        wanted = np.array(
            [index[i] for i in (0, total // 5, 2 * total // 5, 3 * total // 5, total - 1)],
            dtype=np.int64,
        )
        assert len(wanted) == 5
        first = counter.cells
        got = table.lookup(wanted)
        read = counter.cells - first
        np.testing.assert_allclose(got, value[np.searchsorted(index, wanted)])
    bound = 8 * len(wanted) * chunk * 2
    assert read <= bound, (
        f"a 5-position sparse scatter read {read} cells; reading one chunk per "
        f"position is about {len(wanted) * chunk * 2} and the bound is {bound}"
    )


def test_windowed_exception_table_scan_terminates_with_an_unaligned_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unaligned scan window must not spin.

    #252 review round 4, finding 3: with `chunk = 7` and `window = 10` a chunk
    straddling a window's end (chunk 7 holds entry 55; the window ends at 50)
    left `j == i` and the loop never advanced -- the reviewer's fuzz hung for
    ten minutes.  The alarm turns that hang into a failure.
    """
    import signal

    from opengwasdb.store_reader.encoding.codec import WindowedExactTable

    total, chunk = 32768, 7  # 4,682 chunks; 10 % 7 != 0, so the window is unaligned
    monkeypatch.setattr(WindowedExactTable, "scan_window_entries", 10)
    index = np.arange(total, dtype=np.int64) * 3
    value = np.linspace(0.0, 1.0, total).astype(np.float32)
    counter = _CellCounter()

    def _alarm(_signum: int, _frame: object) -> None:
        raise TimeoutError("the scattered scan did not make progress")

    with _windowed_table(index, value, chunk, counter) as table:
        # Entry 55 is in chunk 7, which starts at 49 and so straddles a
        # 10-entry window ending at 50 -- the exact geometry that hung.
        wanted = np.array(
            [index[i] for i in (55, 7 * 100 + 6, 1000, 5000, total - 1)],
            dtype=np.int64,
        )
        previous = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, 20.0)
        try:
            got = table.lookup(wanted)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous)
        np.testing.assert_allclose(got, value[np.searchsorted(index, wanted)])


def test_augment_recovers_a_leftover_building_group(tmp_path: Path) -> None:
    """A process killed during the build leaves `.building`, which is dropped."""
    store = _strip_variant_index(_build_ssf_store(tmp_path / "aug-building", store_id="aug"))
    building = _ragged(store) / f"{BY_VARIANT_GROUP}.building"
    building.mkdir()
    (building / "zarr.json").write_text("{}")
    add_variant_index(store)
    assert has_variant_index(store)
    assert not building.exists()


def test_augment_recovers_a_half_finished_swap(tmp_path: Path) -> None:
    """A kill between the two install renames leaves `.old`; the next run restores it."""
    store = _build_ssf_store(tmp_path / "aug-swap", store_id="aug")
    index = _ragged(store) / BY_VARIANT_GROUP
    old = _ragged(store) / f"{BY_VARIANT_GROUP}.variant-index.old"
    os.replace(index, old)  # target missing, backup holds the whole index
    add_variant_index(store, force=True)
    assert has_variant_index(store)
    assert not old.exists()
    assert validate_store(store).ok, validate_store(store).errors


def test_force_rebuild_keeps_the_old_index_until_the_new_one_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--force` must not delete the old index before the new build succeeds."""
    store = _build_ssf_store(tmp_path / "aug-force-fail", store_id="aug")
    assert has_variant_index(store)

    import opengwasdb.layouts.ragged.by_variant as module

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("simulated build failure")

    monkeypatch.setattr(module, "build_variant_index", _boom)
    with pytest.raises(RuntimeError):
        add_variant_index(store, force=True)
    assert has_variant_index(store), "the old index must survive a failed rebuild"
    assert validate_store(store).ok, validate_store(store).errors


def test_augment_restores_consolidated_metadata_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zarr

    store = _strip_variant_index(
        _build_ssf_store(tmp_path / "aug-consolidated-fail", store_id="aug")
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


def test_augment_refreshes_consolidated_metadata(tmp_path: Path) -> None:
    import zarr

    store = _strip_variant_index(
        _build_ssf_store(tmp_path / "aug-consolidated", store_id="aug")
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


def test_a_rekeyed_exception_table_refuses_an_index_and_value_of_other_lengths(
    tmp_path,
) -> None:
    """Two positions with three values wrote two of the three and dropped the
    rest, in a table whose every entry is an exact value (issue #392)."""
    index = zarr.open_group(str(tmp_path / "by_variant.zarr"), mode="w", zarr_format=2)
    source = [
        (
            "se",
            "se_exception_index",
            "se_exception_value",
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )
    ]
    with pytest.raises(
        ValueError,
        match=r"re-keyed exception table at se_exception_index: positions of length 2 "
        r"and values of length 3 must be parallel",
    ):
        by_variant._write_rekeyed_tables(
            index,
            source,
            [[np.arange(2, dtype=np.int64)]],
            [[np.arange(3, dtype=np.float32)]],
        )
    assert list(index.array_keys()) == []


def test_no_exception_table_is_written_when_a_later_one_is_malformed(tmp_path) -> None:
    """A valid Z table ahead of a malformed SE table was written before the SE
    table was refused, leaving half a re-keyed index behind (issue #392)."""
    index = zarr.open_group(str(tmp_path / "by_variant.zarr"), mode="w", zarr_format=2)
    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
    source = [
        ("z", "z_overflow_index", "z_overflow_value", *empty),
        ("se", "se_exception_index", "se_exception_value", *empty),
    ]
    with pytest.raises(ValueError, match=r"se_exception_index: positions of length 2"):
        by_variant._write_rekeyed_tables(
            index,
            source,
            [[np.arange(2, dtype=np.int64)], [np.arange(2, dtype=np.int64)]],
            [[np.arange(2, dtype=np.float32)], [np.arange(1, dtype=np.float32)]],
        )
    assert list(index.array_keys()) == []
