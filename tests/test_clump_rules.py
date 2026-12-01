"""The `clumps.*` Validation Rules, each against the corrupted Store it names (spec §20.0, #418).

A clumped Store passes every rule, the re-clump included; each corruption below is one of the
silent failures §20 lists, and fails the rule that names it.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from clump_stores import LD_STORE, Record, Row, _batch, copied, panel_rows, set_ancestry
from dense_sources import build_dense_from_records

from opengwasdb.clumps import ABSENT, ClumpRefusal, clump_store
from opengwasdb.model.analyses import write_analysis_columns
from opengwasdb.store.arrays import create_array, open_group
from opengwasdb.store.collisions import COLLIDED_FILENAME, COLLISIONS, CollisionRecord
from opengwasdb.store.open import COLLISION_RECORD_FORMAT_VERSION
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.layout import ArrayRole
from opengwasdb.validation import validate_store
from opengwasdb.validation.rules.clumps import (
    RULES,
    haploid_r2,
    member_r2,
    unstored,
    unstored_y,
)

EUR = {"EUR": LD_STORE}
CLUMP_RULES = [rule.name for rule in RULES]
CLUMPS = Path("data.zarr/top_hits/p_5e_08/clumps/default")


#: The rules a clumps/ group inside a tier could upset besides its own: the closed envelope,
#: the Zarr format of every node, and a tier's arrays and structure.
NEIGHBOURS = ["zarr.format", "envelope.closed", "top_hits.arrays", "top_hits.structure"]


@pytest.fixture(scope="module")
def clumped(clump_seeds: dict[str, Path], clumped_seeds: dict[str, Path]) -> dict[str, Path]:
    """The clumped completed Dense and Hybrid seeds, shared with `test_clumps`, and the Dense
    seed unclumped. Never written to: a test copies the one it corrupts."""
    return {"completed": clumped_seeds["completed"], "hybrid": clumped_seeds["hybrid"],
            "unclumped": clump_seeds["dense"]}


def _failed(store: Path, ld_stores: Mapping[str, Path] | None = None) -> set[str]:
    return set(validate_store(store, rules=CLUMP_RULES, ld_stores=ld_stores).failed())


def _arrays(store: Path) -> zarr.Group:
    return zarr.open_group(str(store / CLUMPS), mode="r+")


def _row(store: Path, analysis_id: str) -> int:
    rows = read_analyses(store / "analyses.tsv").rows
    return next(int(r["analysis_index"]) for r in rows if r["analysis_id"] == analysis_id)


def _slice(store: Path, analysis_id: str) -> tuple[int, int]:
    offsets = np.asarray(
        zarr.open_group(str(store / "data.zarr/top_hits/p_5e_08"), mode="r")["analysis_offsets"][:]
    )
    index = _row(store, analysis_id)
    return int(offsets[index]), int(offsets[index + 1])


def _set_counts(store: Path, analysis_id: str, n_loci: str) -> None:
    rows = sorted(read_analyses(store / "analyses.tsv").rows,
                  key=lambda r: int(r["analysis_index"]))
    write_analysis_columns(store / "analyses.tsv", {
        "n_loci_5e8": [n_loci if r["analysis_id"] == analysis_id else r["n_loci_5e8"]
                       for r in rows],
    })


# ── a clean Store passes ─────────────────────────────────────────────────────


def test_clumps_on_a_hybrid_with_a_collision_record(
    clump_seeds: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clump_seeds["hybrid"], tmp_path)
    manifest_path = store / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["format_version"] = COLLISION_RECORD_FORMAT_VERSION
    record = CollisionRecord.of([])
    manifest["provenance"].setdefault("build_inputs", {})[COLLISIONS] = record.entry()
    manifest_path.write_text(json.dumps(manifest))
    record.write(store)

    result = clump_store(store, EUR)
    assert result.n_loci_5e8 is not None and result.n_loci_5e8 > 0
    assert not _failed(store, EUR)
    stamp_and_envelope = ["manifest.format_stamp", "envelope.closed"]
    assert validate_store(store, rules=stamp_and_envelope).ok

    (store / COLLIDED_FILENAME).unlink()
    # The collision rule, not the stamp rule, reports a missing record file (spec §2c).
    fault = validate_store(store, rules=[*stamp_and_envelope, "variant_table.collisions_recorded"])
    assert any(COLLIDED_FILENAME in error for error in fault.errors)
    before = manifest_path.read_bytes()
    with pytest.raises(ClumpRefusal, match=COLLIDED_FILENAME):
        clump_store(store, EUR)
    assert manifest_path.read_bytes() == before


@pytest.mark.parametrize("name", ["completed", "hybrid"])
def test_a_clumped_store_is_valid_and_its_reclump_agrees(
    clumped: dict[str, Path], name: str
) -> None:
    result = validate_store(clumped[name], rules=[*CLUMP_RULES, *NEIGHBOURS], ld_stores=EUR)
    assert result.ok, result.errors
    ran = {f.rule for f in result.findings if f.severity == "skip"}
    assert not ran & set(CLUMP_RULES), [f for f in result.findings if f.rule in CLUMP_RULES]


def test_without_ld_stores_the_reclump_is_recorded_as_not_run(clumped: dict[str, Path]) -> None:
    result = validate_store(clumped["completed"], rules=CLUMP_RULES)
    assert result.ok, result.errors
    skips = [f for f in result.findings if f.rule == "clumps.reclump"]
    assert skips and all(f.severity == "skip" and "not run" in f.message for f in skips)


# ── clumps.declared ──────────────────────────────────────────────────────────


def test_a_group_the_manifest_does_not_declare_fails_declared(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    manifest = json.loads((store / "manifest.json").read_text())
    del manifest["clumps"]
    (store / "manifest.json").write_text(json.dumps(manifest))
    assert _failed(store) == {"clumps.declared"}


def test_a_clumps_array_where_the_group_belongs_fails_declared_by_name(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    """`clumps` is an array, not a group: the rule names that (ogquery's
    `clumps_configuration_problem`) instead of raising `AttributeError` on `.members()`."""
    store = copied(clumped["completed"], tmp_path)
    tier = zarr.open_group(str(store / "data.zarr/top_hits/p_5e_08"), mode="r+")
    del tier["clumps"]
    tier.create_array("clumps", shape=(3,), dtype="int8")
    result = validate_store(store, rules=CLUMP_RULES)
    assert "clumps.declared" in result.failed()
    messages = " ".join(str(finding) for finding in result.of("clumps.declared"))
    assert "clumps is an array, not a group" in messages


def test_columns_without_the_clumps_fail_declared(clumped: dict[str, Path], tmp_path: Path) -> None:
    store = copied(clumped["unclumped"], tmp_path)
    assert _failed(store) == set()
    n = len(read_analyses(store / "analyses.tsv").rows)
    write_analysis_columns(store / "analyses.tsv", {"n_loci_5e8": ["1"] * n,
                                                    "n_unclumped_5e8": ["0"] * n})
    assert _failed(store) == {"clumps.declared"}


def test_a_hybrid_declaring_the_clumps_in_one_manifest_fails_declared(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["hybrid"], tmp_path)
    dense = store / "dense" / "manifest.json"
    manifest = json.loads(dense.read_text())
    del manifest["clumps"]
    dense.write_text(json.dumps(manifest))
    assert _failed(store) == {"clumps.declared"}


# ── clumps.structure ─────────────────────────────────────────────────────────


def test_arrays_of_another_length_than_the_tier_fail_structure(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    group = open_group(store / CLUMPS, "r+")
    lead = np.asarray(group["lead"][:])
    create_array(group, "lead", ArrayRole.TOP_HIT_INDEX, data=lead[:-1], dtype="int32",
                 overwrite=True)
    assert _failed(store) == {"clumps.structure"}


def _y_entry(store: Path, **change: object) -> dict[str, Any]:
    """The EUR `ld_stores` entry's identity, as a Y Store entry records it, with `change`."""
    entry = dict(zarr.open_group(str(store / CLUMPS), mode="r").attrs["clumps"]["ld_stores"]["EUR"])
    for count in ("analyses", "rows_clumped", "rows_absent", "rows_ambiguous",
                  "indel_rows_by_sorted_spelling"):
        del entry[count]
    return {**entry, **change}


def _set_y_stores(store: Path, y_stores: object) -> None:
    _set_haploid_stores(store, "ld_stores_y", y_stores)


def _set_haploid_stores(store: Path, key: str, stores: object) -> None:
    """The `clumps` attribute's `key` (`ld_stores_y` or `ld_stores_mt`) set to `stores`, or
    removed where None."""
    group = zarr.open_group(str(store / CLUMPS), mode="r+")
    attribute = dict(group.attrs["clumps"])
    if stores is None:
        del attribute[key]
    else:
        attribute[key] = stores
    group.attrs["clumps"] = attribute


def test_a_clumped_store_records_its_y_stores_none_here(clumped: dict[str, Path]) -> None:
    group = zarr.open_group(str(clumped["completed"] / CLUMPS), mode="r")
    assert group.attrs["clumps"]["ld_stores_y"] == {}


def test_a_y_store_entry_like_its_ld_store_s_passes_structure(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    _set_y_stores(store, {"EUR": _y_entry(store)})
    assert "clumps.structure" not in _failed(store)


#: The `clumps` attribute's keys in the 15 published Stores that carry Clumps (OGS-00006's,
#: read 28 November 2026): clumped before #519, so with no `ld_stores_y` or `ld_stores_mt`.
PUBLISHED_KEYS = {
    "configuration", "threshold", "score", "ties", "kb", "join", "markers", "tier_rows",
    "ld_stores", "not_clumped", "opengwasdb", "created_at",
}


def test_a_clumps_attribute_shaped_like_a_published_store_s_passes_structure(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    """An absent `ld_stores_y` means the group was clumped with no Y Store, so its Y rows are
    absent (orchestrator's ruling, 28 November 2026; ogquery reads the key as optional)."""
    store = copied(clumped["completed"], tmp_path)
    _set_y_stores(store, None)
    _set_haploid_stores(store, "ld_stores_mt", None)
    attribute = zarr.open_group(str(store / CLUMPS), mode="r").attrs["clumps"]
    assert set(attribute) == PUBLISHED_KEYS
    assert _failed(store) == set()


def test_a_y_store_record_that_is_not_an_object_fails_structure(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    _set_y_stores(store, [])
    assert _failed(store) == {"clumps.structure"}


@pytest.mark.parametrize(
    ("y_stores", "why"),
    [
        ({"AFR": "y"}, "an ancestry with no LD Store"),
        ({"EUR": "r_scale"}, "another r_scale"),
        ({"EUR": "r2"}, "an r2 other than its t_far"),
    ],
)
def test_a_y_store_record_that_cannot_be_fails_structure(
    clumped: dict[str, Path], tmp_path: Path, y_stores: dict[str, str], why: str
) -> None:
    store = copied(clumped["completed"], tmp_path)
    ((ancestry, edit),) = y_stores.items()
    entry = _y_entry(store)
    if edit == "r_scale":
        entry = _y_entry(store, r_scale=int(entry["r_scale"]) * 2)
    elif edit == "r2":
        entry = _y_entry(store, r2=0.5)
    _set_y_stores(store, {ancestry: entry})
    assert _failed(store) == {"clumps.structure"}, why


def test_a_recorded_y_store_not_given_to_validate_is_not_re_clumped_and_said_so(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    """Re-clumped without its Y Store, an Analysis's Y rows would come back absent and differ
    for the wrong reason; the rule names the missing `--ld-store-y` instead."""
    store = copied(clumped["completed"], tmp_path)
    _set_y_stores(store, {"EUR": _y_entry(store)})
    result = validate_store(store, rules=CLUMP_RULES, ld_stores=EUR)
    messages = " ".join(f.message for f in result.of("clumps.reclump"))
    assert "no --ld-store-y EUR was given" in messages


# ── MT Stores, held as Y Stores are (#519, part 2) ────────────────────────────


def test_a_clumped_store_records_its_mt_stores_none_here(clumped: dict[str, Path]) -> None:
    group = zarr.open_group(str(clumped["completed"] / CLUMPS), mode="r")
    assert group.attrs["clumps"]["ld_stores_mt"] == {}


def test_a_clumps_attribute_without_ld_stores_mt_passes(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    """An absent `ld_stores_mt` means the group was clumped with no MT Store: optional when
    read, as `ld_stores_y` is."""
    store = copied(clumped["completed"], tmp_path)
    _set_haploid_stores(store, "ld_stores_mt", None)
    assert "ld_stores_y" in zarr.open_group(str(store / CLUMPS), mode="r").attrs["clumps"]
    assert _failed(store) == set()


def test_an_mt_store_entry_like_its_ld_store_s_passes_structure(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    _set_haploid_stores(store, "ld_stores_mt", {"EUR": _y_entry(store)})
    assert "clumps.structure" not in _failed(store)


@pytest.mark.parametrize(
    ("record", "why"),
    [
        ([], "not an object"),
        ({"AFR": "mt"}, "an MT Store for an ancestry with no ld_stores entry"),
        ({"EUR": "r_scale"}, "r_scale"),
        ({"EUR": "r2"}, "is not its t_far"),
    ],
    ids=["not-an-object", "no-ld-store", "r-scale", "r2"],
)
def test_an_mt_store_record_that_cannot_be_fails_structure(
    clumped: dict[str, Path], tmp_path: Path, record: object, why: str
) -> None:
    store = copied(clumped["completed"], tmp_path)
    if isinstance(record, dict):
        ((ancestry, edit),) = record.items()
        entry = _y_entry(store)
        if edit == "r_scale":
            entry = _y_entry(store, r_scale=int(entry["r_scale"]) * 2)
        elif edit == "r2":
            entry = _y_entry(store, r2=0.5)
        record = {ancestry: entry}
    _set_haploid_stores(store, "ld_stores_mt", record)
    result = validate_store(store, rules=CLUMP_RULES)
    assert set(result.failed()) == {"clumps.structure"}
    messages = " ".join(f.message for f in result.of("clumps.structure"))
    assert "ld_stores_mt" in messages and why in messages


def test_a_recorded_mt_store_not_given_to_validate_is_not_re_clumped_and_said_so(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    _set_haploid_stores(store, "ld_stores_mt", {"EUR": _y_entry(store)})
    result = validate_store(store, rules=CLUMP_RULES, ld_stores=EUR)
    messages = " ".join(f.message for f in result.of("clumps.reclump"))
    assert "no --ld-store-mt EUR was given" in messages


# ── clumps.markers ───────────────────────────────────────────────────────────


def test_an_imputed_row_clumped_fails_markers(clumped: dict[str, Path], tmp_path: Path) -> None:
    """The imputed row is made a member of a stronger lead on its chromosome, within the
    window and above r2, so only the marker rule can see that it was clumped at all."""
    from opengwasdb.store import open_store

    store = copied(clumped["completed"], tmp_path)
    a, b = _slice(store, "b")
    tier = zarr.open_group(str(store / "data.zarr/top_hits/p_5e_08"), mode="r")
    imputed = np.asarray(tier["imputed"][a:b]).astype(bool)
    abs_z = np.abs(np.asarray(tier["z"][a:b], dtype=np.float64))
    axis = open_store(store).variant_axis(aliases=False)
    found = axis.identity_by_indices(
        np.asarray(tier["variant_index"][a:b], dtype=np.int64), expect_space=axis.index_space
    )
    axis.close()
    arrays = _arrays(store)
    lead = np.asarray(arrays["lead"][a:b])
    k = int(np.flatnonzero(imputed)[0])
    reach = ((lead == np.arange(len(lead))) & (found["chromosome"] == found["chromosome"][k])
             & (np.abs(found["position"] - found["position"][k]) < 10_000_000)
             & (abs_z > abs_z[k]))
    assert reach.any(), "the fixture must have a stronger lead near its imputed row"
    arrays["lead"][a + k] = int(np.flatnonzero(reach)[0])
    arrays["r"][a + k] = 400
    assert _failed(store) == {"clumps.markers"}


# ── clumps.greedy ────────────────────────────────────────────────────────────


def test_a_lead_weaker_than_its_member_fails_greedy(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    a, b = _slice(store, "a")
    arrays = _arrays(store)
    lead = np.asarray(arrays["lead"][a:b])
    lead_offset = next(k for k in range(len(lead))
                       if lead[k] == k and ((lead == k).sum() > 1))
    member = int(np.flatnonzero((lead == lead_offset) & (np.arange(len(lead)) != lead_offset))[0])
    swapped = np.where(lead == lead_offset, member, lead)
    arrays["lead"][a:b] = swapped.astype(np.int32)
    assert _failed(store) == {"clumps.greedy"}


def test_a_member_on_y_is_held_to_its_y_store_s_r2() -> None:
    """Rows on 22, Y, Y and X; the LD Store's r2 is 0.03 and the Y Store's 0.2 (a smaller n):
    the two Y rows take 0.2, the others 0.03. Without a Y Store, every row takes 0.03."""
    chromosome = np.array(["22", "Y", "Y", "X"], dtype=object)
    assert member_r2(chromosome, {"r2": 0.03}, {"r2": 0.2}).tolist() == [0.03, 0.2, 0.2, 0.03]
    assert member_r2(chromosome, {"r2": 0.03}, None).tolist() == [0.03] * 4


def test_a_member_on_mt_is_held_to_its_mt_store_s_r2() -> None:
    chromosome = np.array(["22", "Y", "MT", "X"], dtype=object)
    both = {"Y": {"r2": 0.2}, "MT": {"r2": 0.1}}
    assert haploid_r2(chromosome, {"r2": 0.03}, both).tolist() == [0.03, 0.2, 0.1, 0.03]
    mt_alone = {"Y": None, "MT": {"r2": 0.1}}
    assert haploid_r2(chromosome, {"r2": 0.03}, mt_alone).tolist() == [0.03, 0.03, 0.1, 0.03]


def test_a_clumped_mt_row_without_an_mt_store_is_a_problem_and_an_absent_one_is_not() -> None:
    with_mt = np.array(["22", "MT"], dtype=object)
    assert "MT row clumped" in str(unstored(with_mt, {"Y": None, "MT": None}))
    assert unstored(with_mt, {"Y": None, "MT": {"r2": 0.2}}) is None
    assert unstored(np.array(["22", "X"], dtype=object), {"Y": None, "MT": None}) is None


def test_a_clumped_y_row_without_a_y_store_is_a_problem_and_an_absent_one_is_not() -> None:
    with_y = np.array(["22", "Y"], dtype=object)
    assert unstored_y(with_y, None) is not None and "Y row clumped" in unstored_y(with_y, None)
    assert unstored_y(with_y, {"r2": 0.2}) is None
    assert unstored_y(np.array(["22", "X"], dtype=object), None) is None


#: A Y variant outside Y's PARs, at a z that clears 5e-8 and is the slice's strongest.
Y_ROW = Row("Y", 7_000_000, "A", "G", 99.0)


#: An MT variant, at a z that clears 5e-8 and is the slice's strongest.
MT_ROW = Row("MT", 7_000, "A", "G", 99.0)


@pytest.fixture(scope="module")
def y_clumped(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Dense Store of one EUR Analysis, the Test Panel's rows and `Y_ROW`, clumped against
    the Test Panel's LD Store with no Y Store: its Y row is absent. Never written to."""
    return _clumped_with(tmp_path_factory, Y_ROW, "y")


@pytest.fixture(scope="module")
def mt_clumped(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`y_clumped`, with `MT_ROW` in place of `Y_ROW`, clumped with no MT Store."""
    return _clumped_with(tmp_path_factory, MT_ROW, "mt")


def _clumped_with(factory: pytest.TempPathFactory, extra: Row, name: str) -> Path:
    store = factory.mktemp(f"{name}-clumped") / f"{name}.opengwasdb"
    records = [Record("a", row) for row in [*panel_rows(), extra]]
    build_dense_from_records(records, store, batch=_batch, store_id=f"clumps-{name}",
                             release_id=f"clumps-{name}-obs", reference_assembly="GRCh38")
    set_ancestry(store, {"a": "EUR"})
    clump_store(store, {"EUR": LD_STORE})
    return store


def _y_offset(store: Path) -> int:
    """`Y_ROW`'s offset in the 5e-8 tier, asserted to be its only Y row, and absent."""
    return _offset_of(store, Y_ROW)


def _offset_of(store: Path, row: Row) -> int:
    """`row`'s offset in the 5e-8 tier, asserted to be its chromosome's only row, and absent."""
    from opengwasdb.store import open_store

    tier = zarr.open_group(str(store / "data.zarr/top_hits/p_5e_08"), mode="r")
    axis = open_store(store).variant_axis(aliases=False)
    found = axis.identity_by_indices(
        np.asarray(tier["variant_index"][:], dtype=np.int64), expect_space=axis.index_space
    )
    axis.close()
    (offset,) = np.flatnonzero(found["chromosome"] == row.chrom)
    assert int(found["position"][offset]) == row.pos
    assert int(_arrays(store)["lead"][offset]) == ABSENT, \
        f"with no {row.chrom} Store a {row.chrom} row is absent"
    return int(offset)


def _count_as_a_locus(store: Path) -> None:
    """Analysis `a`'s counts and EUR's `rows_absent` with one absent row made a locus, so
    `clumps.counts` agrees with the arrays."""
    (row,) = read_analyses(store / "analyses.tsv").rows
    write_analysis_columns(store / "analyses.tsv", {
        "n_loci_5e8": [str(int(row["n_loci_5e8"]) + 1)],
        "n_unclumped_5e8": [str(int(row["n_unclumped_5e8"]) - 1)],
    })
    group = zarr.open_group(str(store / CLUMPS), mode="r+")
    attribute = dict(group.attrs["clumps"])
    eur = dict(attribute["ld_stores"]["EUR"])
    eur["rows_absent"] -= 1
    attribute["ld_stores"] = {**attribute["ld_stores"], "EUR": eur}
    group.attrs["clumps"] = attribute


@pytest.mark.parametrize("y_stores", [None, {}], ids=["published-shape", "engine-written"])
def test_a_y_row_clumped_where_its_ancestry_records_no_y_store_fails_greedy(
    y_clumped: Path, tmp_path: Path, y_stores: dict[str, Any] | None
) -> None:
    """The Y row is made a lead of its own, with r +r_scale: every other check passes it, so
    only the Y Store check can see that the LD Store, which holds no Y, could not have clumped
    it (#519 spec review, item 2). `ld_stores_y` absent (a published Store) or empty."""
    store = copied(y_clumped, tmp_path)
    _set_y_stores(store, y_stores)
    assert _failed(store) == set(), "the clumped fixture is valid before the Y row is clumped"
    messages = _greedy_with_its_own_lead(store, _y_offset(store))
    assert "a Y row clumped where its ancestry records no Y Store" in messages


def _greedy_with_its_own_lead(store: Path, offset: int) -> str:
    """The row at `offset` made a lead of its own with r +r_scale, counted as a locus: only
    `clumps.greedy` fails, and its messages are returned."""
    arrays = _arrays(store)
    scale = int(zarr.open_group(str(store / CLUMPS), mode="r").attrs["clumps"]["ld_stores"]
                ["EUR"]["r_scale"])
    arrays["lead"][offset] = offset
    arrays["r"][offset] = scale
    _count_as_a_locus(store)
    result = validate_store(store, rules=CLUMP_RULES)
    assert set(result.failed()) == {"clumps.greedy"}
    return " ".join(f.message for f in result.of("clumps.greedy"))


@pytest.mark.parametrize("mt_stores", [None, {}], ids=["published-shape", "engine-written"])
def test_an_mt_row_clumped_where_its_ancestry_records_no_mt_store_fails_greedy(
    mt_clumped: Path, tmp_path: Path, mt_stores: dict[str, Any] | None
) -> None:
    """The MT row made a lead of its own: only the MT Store check can see that no MT Store
    could have clumped it. `ld_stores_mt` absent (a published Store) or empty."""
    store = copied(mt_clumped, tmp_path)
    _set_haploid_stores(store, "ld_stores_mt", mt_stores)
    assert _failed(store) == set(), "the clumped fixture is valid before the MT row is clumped"
    messages = _greedy_with_its_own_lead(store, _offset_of(store, MT_ROW))
    assert "an MT row clumped where its ancestry records no MT Store" in messages


# ── clumps.ancestry ──────────────────────────────────────────────────────────


def test_an_analysis_without_an_ld_store_counted_as_0_fails_ancestry(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    _set_counts(store, "c", "0")
    assert _failed(store) == {"clumps.ancestry"}


# ── clumps.counts ────────────────────────────────────────────────────────────


def test_a_count_that_disagrees_with_the_arrays_fails_counts(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    loci = next(r["n_loci_5e8"] for r in read_analyses(store / "analyses.tsv").rows
                if r["analysis_id"] == "a")
    _set_counts(store, "a", str(int(loci) + 1))
    assert _failed(store) == {"clumps.counts"}


# ── clumps.reclump ───────────────────────────────────────────────────────────


def _sign_flipped(clumped: Path, tmp_path: Path) -> Path:
    """A copy of `clumped` with one member's r negated: a sign not flipped, or flipped twice,
    which only a re-clump can see."""
    store = copied(clumped, tmp_path)
    a, b = _slice(store, "a")
    arrays = _arrays(store)
    lead = np.asarray(arrays["lead"][a:b])
    member = int(np.flatnonzero((lead >= 0) & (lead != np.arange(len(lead))))[0])
    arrays["r"][a + member] = -int(arrays["r"][a + member])
    return store


def test_a_sign_not_flipped_fails_reclump(clumped: dict[str, Path], tmp_path: Path) -> None:
    store = _sign_flipped(clumped["completed"], tmp_path)
    assert _failed(store) == set(), "only a re-clump sees a sign"
    assert _failed(store, ld_stores=EUR) == {"clumps.reclump"}


def test_the_cli_fidelity_seed_seeds_the_reclump_sample(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app

    store = _sign_flipped(clumped["completed"], tmp_path)
    seeds = {}
    for seed in ("7", None):
        argv = ["validate", str(store), "--format", "json", "--ld-store", f"EUR={LD_STORE}"]
        ran = CliRunner().invoke(app, argv + (["--fidelity-seed", seed] if seed else []))
        assert ran.exit_code == 1, ran.output
        found = [f["message"] for f in json.loads(ran.stdout)["findings"]
                 if f["rule"] == "clumps.reclump"]
        assert len(found) == 1, found
        seeds[seed] = found[0]
    assert "(seed 7, sample" in seeds["7"]
    assert "(seed 0, sample" in seeds[None]


def test_another_ld_store_than_the_one_recorded_fails_reclump(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    other = Path(shutil.copytree(LD_STORE, tmp_path / "ld.store"))
    meta = json.loads((other / "zarr.json").read_text())
    meta["attributes"]["ld_store"]["build"]["created_at"] = "2000-01-01T00:00:00Z"
    (other / "zarr.json").write_text(json.dumps(meta))
    assert _failed(clumped["completed"], ld_stores={"EUR": other}) == {"clumps.reclump"}
