"""Seam tests for the Dense value rules and the band scan they fold over (issues 130, #55).

The row-band validation of a Dense store was one 59-cyclomatic, 185-line function,
then a set of latch and report seams around a band state. Each check is now a
Validation Rule (ADR 0074): a fold measures every band and is judged on the total,
and the band scan reads each plane once for all of them. These tests hold each rule
to the malformed input it exists to report, measured on bands built from arrays
(`Block.of`) and judged as the runner would add them up. The store-level companions
live beside the store fixtures they corrupt (test_validation.py,
test_validate_presence.py, test_dense_completion.py).
"""

from __future__ import annotations

import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import zarr

from opengwasdb.store import arrays as store_arrays
from opengwasdb.store import open_store
from opengwasdb.store_reader import top_hits as reader_top_hits
from opengwasdb.store_reader.encoding.codec import EAF_BASELINE, EAF_REFERENCE
from opengwasdb.store_reader.encoding.plan import SeEncoding, StoreEncoding, ZEncoding
from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.validation import RULES, validate_store
from opengwasdb.validation.rule import Fold, Kind, Severity, Target
from opengwasdb.validation.rules import associations, completion
from opengwasdb.validation.run import evaluate
from opengwasdb.validation.scans import Block

FOLDS: dict[str, Fold[Any, Any]] = {rule.name: rule for rule in RULES if isinstance(rule, Fold)}

FLOAT16 = StoreEncoding(z=ZEncoding(kind="float16"), se=SeEncoding(kind="float16"))


def _grid(group: Any = None, n_variants: int = 3, n_analyses: int = 2) -> Target:
    target = Target(Kind.GRID, "data.zarr", group=group, encoding=FLOAT16)
    target.remember("n_variants", lambda: n_variants)
    target.remember("n_analyses", lambda: n_analyses)
    return target


def _judged(name: str, blocks: Sequence[Block], target: Target | None = None) -> list[str]:
    """What rule `name` reports on `blocks`, added up from its zero as the runner does."""
    fold = FOLDS[name]
    target = target if target is not None else _grid()
    total = fold.zero
    for block in blocks:
        total = total + fold.measure(target, block)
    return [finding.message for finding in fold.judged(target, total)]


def _checked(name: str, target: Target) -> list[str]:
    rule = next(rule for rule in associations.CHECKS if rule.name == name)
    return [finding.message for finding in evaluate([rule], [target]).findings]


def test_top_hit_arrays_remain_in_their_compact_contract_dtypes() -> None:
    group = zarr.group()
    arrays = {
        "variant_index": np.array([1, 2], dtype=np.uint32),
        "analysis_index": np.array([0, 1], dtype=np.uint32),
        "z": np.array([7.0, 8.0], dtype=np.float32),
        "se": np.array([0.1, 0.2], dtype=np.float32),
        "abs_z": np.array([7.0, 8.0], dtype=np.float32),
        "p_value": np.array([1e-10, 1e-12], dtype=np.float64),
        "analysis_offsets": np.array([0, 1, 2], dtype=np.uint64),
        "imputed": np.array([0, 1], dtype=np.uint8),
        "eaf": np.array([0.3, 0.4], dtype=np.float32),
    }
    for name, values in arrays.items():
        group.create_array(name, data=values)

    loaded = reader_top_hits.tier_arrays(group)

    assert loaded["rows"].dtype == np.uint32
    assert loaded["cols"].dtype == np.uint32
    assert loaded["offsets"].dtype == np.uint64
    assert sum(value.nbytes for value in loaded.values() if value is not None) == 74


def test_malformed_tiers_are_diagnosed_and_listed_after_the_well_formed_ones(
    dense_store_path: pathlib.Path,
) -> None:
    """A tier whose `threshold` will not parse must not stop the rules that report it.

    `broken_a` and `broken_b` carry no arrays, so `top_hits.arrays` says what each is
    missing and the value rules go on to diagnose the tiers that do hold cells. A
    listing that parsed every threshold to sort spent the whole rule set on a float
    conversion instead (#378 review 2).
    """
    root = open_store(dense_store_path).arrays(mode="a")
    root["se"][0, 0] = np.float16(-0.1)
    root["se"][0, 1] = np.nan
    for name in ("broken_a", "broken_b"):
        root["top_hits"].create_group(name)

    result = validate_store(dense_store_path)

    missing = "analysis_index, analysis_offsets, se, variant_index, z"  # 0.3.0's (#471)
    assert result.failed() == {
        "associations.se_negative",
        "associations.markers_paired",
        "top_hits.arrays",
        "top_hits.se",
    }
    assert result.errors == [
        "se contains negative finite values",
        "z and se missingness is inconsistent",
        f"top-hit index broken_a is missing {missing}",
        f"top-hit index broken_b is missing {missing}",
        "top-hit index p_5e_08 contains se value inconsistent with decoded se plane",
        "top-hit index p_5e_06 contains se value inconsistent with decoded se plane",
        "top-hit index p_5e_04 contains se value inconsistent with decoded se plane",
    ]


# ── The grid's planes: presence, shapes, per-variant side lengths ─────────


def test_grid_planes_name_every_missing_plane_z_first() -> None:
    assert _checked("grid.planes", _grid(zarr.group())) == [
        "missing data.zarr/z",
        "missing data.zarr/se",
    ]
    root = zarr.group()
    root.create_array("z", data=np.zeros((3, 2), dtype="float16"))
    assert _checked("grid.planes", _grid(root)) == ["missing data.zarr/se"]


def test_eaf_side_lengths_reject_short_per_variant_side_arrays() -> None:
    root = zarr.group()
    root.create_array(EAF_BASELINE, data=np.zeros(4, dtype="float32"))
    root.create_array(EAF_REFERENCE, data=np.zeros(5, dtype="float32"))
    assert _checked("grid.eaf_side_lengths", _grid(root, n_variants=6)) == [
        f"{EAF_BASELINE} has 4 entries but the variant axis has 6",
        f"{EAF_REFERENCE} has 5 entries but the variant axis has 6",
    ]


# ── Value rules: one fold, one finding ─────────────────────────────────────

_PRESENT = np.ones((1, 2), dtype=np.float32)


def test_one_band_with_a_negative_se_fails_the_rule() -> None:
    clean = Block.of(_PRESENT, [[0.1, 0.2]])
    bad = Block.of(_PRESENT, [[0.1, -0.2]], offset=2)
    assert _judged("associations.se_negative", [clean]) == []
    assert _judged("associations.se_negative", [clean, bad]) == [
        "se contains negative finite values"
    ]
    infinite_and_missing = Block.of(_PRESENT, [[-np.inf, np.nan]])
    assert _judged("associations.se_negative", [infinite_and_missing]) == []


def test_z_and_se_markers_must_agree_cell_by_cell() -> None:
    z = np.array([[np.nan, 1.0], [1.0, np.nan]], dtype=np.float32)
    crossed = Block.of(z, [[1.0, np.nan], [np.nan, 2.0]])
    agreeing = Block.of(z, [[np.nan, 1.0], [2.0, np.nan]])
    assert _judged("associations.markers_paired", [crossed]) == [
        "z and se missingness is inconsistent"
    ]
    assert _judged("associations.markers_paired", [agreeing]) == []


def test_a_mask_value_other_than_0_or_1_fails_wherever_it_sits() -> None:
    """A 2 beside a partial cell still reports the mask's own finding."""
    flags = np.array([[0, 2]], dtype=np.uint8)
    block = Block.of([[1.0, np.nan]], [[1.0, 1.0]], imputed=flags)
    assert _judged("completion.mask_binary", [block]) == [
        "data.zarr/imputed contains values other than 0 and 1"
    ]
    assert _judged("associations.markers_paired", [block]) == [
        "z and se missingness is inconsistent"
    ]


def test_an_off_panel_row_with_an_imputed_cell_fails() -> None:
    imputed = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    on_panel = np.array([1, 0], dtype=np.uint8)
    z = np.ones((2, 2), dtype=np.float32)
    off_panel = Block.of(z, z, imputed=imputed, on_panel=on_panel)
    assert _judged("completion.off_panel", [off_panel]) == [
        "off-panel (on_panel=0) rows have imputed=1 cells — off-panel is never imputable"
    ]
    on_panel_only = Block.of(z, z, imputed=imputed[::-1].copy(), on_panel=on_panel)
    assert _judged("completion.off_panel", [on_panel_only]) == []


def _r2_grid() -> Target:
    """A grid target whose group carries an `r2_pred` plane, so its rules word themselves so."""
    group = zarr.group()
    group.create_array("r2_pred", shape=(2, 2), dtype="uint8", fill_value=255)
    return _grid(group, n_variants=2)


def test_a_code_below_255_is_an_imputed_cell_to_every_imputed_rule() -> None:
    """One imputed predicate (#559): the existing rules judge `r2_pred` unchanged."""
    codes = np.array([[255, 200], [7, 255]], dtype=np.uint8)
    on_panel = np.array([1, 0], dtype=np.uint8)
    z = np.ones((2, 2), dtype=np.float32)
    block = Block.of(z, z, r2_codes=codes, on_panel=on_panel)
    assert block.imputed_cells.tolist() == [1, 1]  # a 200 and a 7, one in each Analysis
    assert block.imputed is not None and block.imputed.tolist() == [[0, 1], [1, 0]]
    assert _judged("completion.off_panel", [block], _r2_grid()) == [
        "off-panel (on_panel=0) rows have imputed=1 cells — off-panel is never imputable"
    ]


def test_a_code_of_0_fails_by_name() -> None:
    clean = Block.of([[1.0, 1.0]], [[1.0, 1.0]], r2_codes=[[255, 3]])
    zero = Block.of([[1.0, 1.0]], [[1.0, 1.0]], r2_codes=[[0, 3]], offset=2)
    assert _judged("completion.r2_pred_code_zero", [clean], _r2_grid()) == []
    assert _judged("completion.r2_pred_code_zero", [clean, zero], _r2_grid()) == [
        "data.zarr/r2_pred holds 1 cell(s) with code 0: a fill whose score code is 0 is "
        "dropped, not stored"
    ]


def test_a_code_where_z_or_se_is_missing_fails_by_name() -> None:
    z = np.array([[np.nan, 1.0]], dtype=np.float32)
    se = np.array([[np.nan, np.nan]], dtype=np.float32)
    block = Block.of(z, se, r2_codes=[[10, 255]])
    assert _judged("completion.r2_pred_present", [block], _r2_grid()) == [
        "r2_pred code != 255 cells have missing z-scores",
        "r2_pred code != 255 cells have NaN se values",
    ]
    present = Block.of([[1.0, 1.0]], [[1.0, 1.0]], r2_codes=[[10, 255]])
    assert _judged("completion.r2_pred_present", [present], _r2_grid()) == []


def test_a_component_with_both_masks_names_the_pair() -> None:
    both = zarr.group()
    both.create_array("imputed", shape=(2, 2), dtype="uint8")
    both.create_array("r2_pred", shape=(2, 2), dtype="uint8")
    assert list(completion.one_mask(_grid(both, n_variants=2))) == [
        "data.zarr/imputed and data.zarr/r2_pred are both present: a component carries "
        "one imputed mask, `imputed` or `r2_pred`, not both"
    ]
    assert list(completion.one_mask(_r2_grid())) == []


def _carrying_imputed(layout: PrimaryStorageLayout, format_version: str, kind: Kind) -> Target:
    from types import SimpleNamespace

    manifest = SimpleNamespace(
        primary_layout=layout, format_version=format_version,
        completion_state=CompletionState.REFERENCE_COMPLETED, provenance={},
    )
    flags = zarr.group()
    flags.create_array("imputed", shape=(2, 2), dtype="uint8")
    target = Target(kind, "data.zarr", SimpleNamespace(manifest=manifest), group=flags)
    target.remember("n_variants", lambda: 2)
    target.remember("n_analyses", lambda: 2)
    return target


def _score_required(target: Target) -> list[str]:
    """What the registered rule says of `target`: its `when`, kinds and order apply."""
    rule = next(r for r in completion.CHECKS if r.name == "completion.score_required")
    return [f.message for f in evaluate([rule], [target]).findings if f.severity is Severity.ERROR]


def test_a_0_4_0_component_carrying_imputed_is_refused_where_its_layout_stores_r2_pred() -> None:
    dense_040 = _carrying_imputed(PrimaryStorageLayout.DENSE, "0.4.0", Kind.GRID)
    assert _score_required(dense_040) == [
        "data.zarr/imputed is present in a 0.4.0 Reference-Completed component, which stores "
        "its imputed cells as data.zarr/r2_pred (an `imputed` mask belongs to format 0.3.x)"
    ]
    assert list(completion.score_required(_r2_grid())) == []
    # 0.3.x keeps `imputed`: ogquery names no score plane for that format.
    assert _score_required(_carrying_imputed(PrimaryStorageLayout.DENSE, "0.3.0", Kind.GRID)) == []
    # Ragged's writer stores `r2_pred` (#561), so its sequence is held to the same form.
    ragged = _carrying_imputed(PrimaryStorageLayout.RAGGED, "0.4.0", Kind.CSR)
    assert _score_required(ragged) == [
        "data.zarr/ragged/imputed is present in a 0.4.0 Reference-Completed component, which "
        "stores its imputed cells as data.zarr/ragged/r2_pred (an `imputed` mask belongs to "
        "format 0.3.x)"
    ]
    assert _score_required(_carrying_imputed(PrimaryStorageLayout.RAGGED, "0.3.0", Kind.CSR)) == []
    # Every layout is covered, so the rule has no layout set (#562). A Hybrid's Dense
    # Component is a Dense release of its own, and reaches the rule as one.
    assert not hasattr(completion, "SCORED_LAYOUTS")
    assert _score_required(_carrying_imputed(PrimaryStorageLayout.DENSE, "0.4.0", Kind.GRID))
    # The Hybrid's own sequence is its Overflow: observed by construction, no completed
    # component, so it holds no mask of either kind and the rule asks nothing of it.
    overflow = _carrying_imputed(PrimaryStorageLayout.HYBRID, "0.4.0", Kind.CSR)
    assert _score_required(overflow) == []


def test_a_tier_copy_of_an_r2_pred_code_is_held_to_the_plane(
    dense_store_path: pathlib.Path,
) -> None:
    """A tier copies the plane's code, so another score for an imputed cell, or a score
    on a cell the plane leaves unscored, is a disagreeing copy (#559)."""
    root = open_store(dense_store_path).arrays(mode="r+")
    tiers = reader_top_hits.index_group(root)
    keys = list(tiers)
    row, col = int(tiers[keys[0]]["variant_index"][0]), int(tiers[keys[0]]["analysis_index"][0])
    codes = np.full(root["z"].shape, 255, dtype=np.uint8)
    codes[row, col] = 100
    store_arrays.create_array(
        root, "r2_pred", ArrayRole.DENSE_IMPUTED_MASK, data=codes, fill_value=255
    )
    for key in keys:
        n = int(tiers[key]["variant_index"].shape[0])
        copy = np.full(n, 255, dtype=np.uint8)
        copy[tiers[key]["variant_index"][:] == row] = 100
        store_arrays.create_array(
            tiers[key], "r2_pred", ArrayRole.TOP_HIT_INDEX, data=copy, fill_value=255
        )
    assert validate_store(dense_store_path).ok

    for key in keys:
        copy = np.asarray(tiers[key]["r2_pred"][:])
        copy[copy != 255] = 101  # still imputed, another score
        tiers[key]["r2_pred"][:] = copy

    result = validate_store(dense_store_path)
    failed = {f.rule for f in result.findings if f.severity is Severity.ERROR}
    assert failed == {"top_hits.imputed"}, result.findings
    assert sorted(f.message for f in result.of("top_hits.imputed")) == sorted(
        f"top-hit index {key} contains imputed value inconsistent with imputed array"
        for key in keys
    )


def test_a_tier_score_copy_must_have_the_tier_s_shape(
    dense_store_path: pathlib.Path,
) -> None:
    """Aligned, not only typed: a copy of any other shape is refused, a (1, 1) and a (1, 2) one
    as surely as a longer one."""
    root = open_store(dense_store_path).arrays(mode="r+")
    tiers = reader_top_hits.index_group(root)
    key = sorted(tiers)[0]
    n = int(tiers[key]["variant_index"].shape[0])
    for shape in ((1, 1), (1, 2), (n, 2), (n + 1,)):
        if "r2_pred" in tiers[key]:
            del tiers[key]["r2_pred"]
        # The seam lays out only a 1-D tier column, so a 2-D copy is made by hand, and its
        # layout is a `zarr.format` finding of its own.
        if len(shape) == 1:
            store_arrays.create_array(
                tiers[key], "r2_pred", ArrayRole.TOP_HIT_INDEX, shape=shape, dtype="uint8",
                fill_value=255,
            )
        else:
            tiers[key].create_array("r2_pred", shape=shape, dtype="uint8", fill_value=255)
        result = validate_store(dense_store_path)
        failed = {
            f.rule: [x.message for x in result.of(f.rule)]
            for f in result.findings if f.severity is Severity.ERROR
        }
        assert set(failed) == {"top_hits.structure", *(["zarr.format"] if len(shape) == 2 else [])}
        assert failed["top_hits.structure"] == [
            f"top-hit index {key} r2_pred has shape {shape}, not ({n},) (spec §15.1)"
        ], shape


def test_a_decoded_frequency_outside_0_1_fails() -> None:
    outside = Block.of(_PRESENT, _PRESENT, eaf=[[0.3, 1.4]])
    missing = Block.of(_PRESENT, _PRESENT, eaf=[[0.3, np.nan]])
    with_frequencies = _grid({"eaf": outside.eaf})
    assert _judged("associations.eaf_range", [outside], with_frequencies) == [
        "data.zarr/eaf contains finite values outside [0, 1]"
    ]
    assert _judged("associations.eaf_range", [missing], with_frequencies) == []


def test_a_tier_flag_is_held_to_a_stored_mask_whatever_the_completion_state(
    dense_store_path: pathlib.Path,
) -> None:
    """An Observed-Only grid's mask flags no imputed cell, but a tier copies the mask
    as stored, so a tier flag of 0 against a stored 1 is still a wrong flag."""
    store = open_store(dense_store_path)
    assert store.manifest.completion_state is CompletionState.OBSERVED_ONLY
    root = store.arrays(mode="r+")
    tiers = reader_top_hits.index_group(root)
    keys = list(tiers)
    row, col = int(tiers[keys[0]]["variant_index"][0]), int(tiers[keys[0]]["analysis_index"][0])
    mask = np.zeros(root["z"].shape, dtype=np.uint8)
    mask[row, col] = 1
    root.create_array("imputed", shape=mask.shape, dtype="uint8")[:] = mask
    for key in keys:
        n = int(tiers[key]["variant_index"].shape[0])
        assert row in tiers[key]["variant_index"][:].tolist()
        tiers[key].create_array("imputed", shape=(n,), dtype="uint8")[:] = 0

    result = validate_store(dense_store_path, rules=["top_hits.imputed"])

    assert "top_hits.imputed" not in result.skipped
    assert sorted(f.message for f in result.of("top_hits.imputed")) == sorted(
        f"top-hit index {key} contains imputed value inconsistent with imputed array"
        for key in keys
    )


def test_a_top_hit_rule_lists_its_tiers_in_threshold_order(
    dense_store_path: pathlib.Path,
) -> None:
    """The same three failing tiers come out in one order, every run.

    A Zarr group's key order is its store's, which a store does not promise: this
    release reported its three tiers in three orders over six runs, so `errors`
    did too (#378).
    """
    root = open_store(dense_store_path).arrays(mode="a")
    root["se"][0, 0] = np.float16(-0.1)
    root["se"][0, 1] = np.nan
    tiers = reader_top_hits.index_group(open_store(dense_store_path).arrays(mode="r"))
    assert sorted(tiers) == ["p_5e_04", "p_5e_06", "p_5e_08"], "three tiers to fail"

    result = validate_store(dense_store_path)

    assert [f.message for f in result.of("top_hits.se")] == [
        f"top-hit index {key} contains se value inconsistent with decoded se plane"
        for key in ("p_5e_08", "p_5e_06", "p_5e_04")
    ]


