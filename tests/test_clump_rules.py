"""The Clumps of a Store's 5e-8 tier, written by `opengwasdb clump` (ADR 0106, spec §18.1,
#418), and the `clumps.*` Validation Rules, each against the corrupted Store it names (spec
§20.0).

Each Store is built from Test Panel rows (`clump_stores`), so its tier holds loci the Test
Panel's LD Store can clump. What the step writes is compared with an independent re-clump: the
same rows given to `LDStore.clump` directly, their ALIDs put in the sorted spelling here, by
string, rather than through the step's own translation.

A clumped Store passes every rule, the re-clump included; each corruption below is one of the
silent failures §20 lists, and fails the rule that names it.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from clump_stores import (
    ANCESTRY,
    LD_STORE,
    REVERSED_INDEL,
    Record,
    Row,
    _batch,
    copied,
    panel_rows,
    require_meaningful,
    set_ancestry,
)
from dense_sources import build_dense_from_records
from ogquery.ld.query.ldstore import open as open_ld_store

from opengwasdb.clumps import (
    ABSENT,
    AMBIGUOUS,
    IMPUTED,
    NO_R,
    ClumpRefusal,
    StoredComponent,
    clump_store,
    compute_clumps,
    open_ld_stores,
    read_clumps,
)
from opengwasdb.ld.format import REncoding
from opengwasdb.model.analyses import TOP_HIT_COUNT_COLUMNS, write_analyses, write_analysis_columns
from opengwasdb.store import open_store
from opengwasdb.store.collisions import COLLIDED_FILENAME, COLLISIONS, CollisionRecord
from opengwasdb.store.open import COLLISION_RECORD_FORMAT_VERSION
from opengwasdb.store.top_hit_counts import recount_top_hits
from opengwasdb.store_reader.analyses import AnalysesTable, read_analyses
from opengwasdb.store_reader.top_hits import TierClumps
from opengwasdb.top_hits import recomputed_abs_z_and_p
from opengwasdb.validation import validate_store
from opengwasdb.validation.rules.clumps import (
    RULES,
    member_r2,
    unstored_y,
)

EUR = {"EUR": LD_STORE}
#: The stored Clumping Configuration's window, as spec §18.1 states it: kb 8,000, so
#: W = 8,000,000 bp (owner, 7 Dec 2026; #566). Written here, never imported from the code it
#: checks.
SPEC_KB = 8_000
#: The window releases clumped before #566 record, which stays valid for them.
EARLIER_KB = 10_000
#: The Pan-UKB EUR + X CPRA LD Store's recorded far_bp: its Far Pairs' shortest reach (chr9).
PAN_UKB_FAR_BP = 8_032_456
CLUMP_RULES = [rule.name for rule in RULES]
CLUMPS = Path("data.zarr/top_hits/p_5e_08/clumps/default")
#: The rules a clumps/ group inside a tier could upset besides its own: the closed envelope,
#: the Zarr format of every node, and a tier's arrays and structure.
NEIGHBOURS = ["zarr.format", "envelope.closed", "top_hits.arrays", "top_hits.structure"]


@pytest.fixture(scope="module")
def built(clump_seeds: dict[str, Path]) -> dict[str, Path]:
    """The four fixture Stores, built once a session and never written to."""
    return clump_seeds



@pytest.fixture(scope="module")
def clumped(clumped_seeds: dict[str, Path]) -> dict[str, Path]:
    """Each fixture Store, clumped against the EUR LD Store once a session; the completed
    one already held to the fixture's meaning (`require_meaningful`). Never written to: a
    test copies the one it corrupts."""
    return clumped_seeds



def _analysis_ids(store: Path) -> list[str]:
    rows = sorted(read_analyses(open_store(store).analyses_path).rows,
                  key=lambda row: int(row["analysis_index"]))
    return [row["analysis_id"] for row in rows]



def _slices(store: Path) -> dict[str, dict[str, np.ndarray]]:
    """Each Analysis's clump slice as written: shared Store Variant Index, ALID, z, imputed,
    `lead` and `r`, Dense Component rows first."""
    release = open_store(store)
    components = read_clumps(release)
    axis = release.variant_axis(aliases=False)
    out = {}
    for index, analysis_id in enumerate(_analysis_ids(store)):
        parts = [(c, int(c.tier.offsets[index]), int(c.tier.offsets[index + 1]))
                 for c in components]
        shared = np.concatenate([c.tier.shared[a:b] for c, a, b in parts])
        identity = axis.identity_by_indices(shared, expect_space=axis.index_space)
        # A 0.4.0 release names its rows by CPRA (spec §21.5); "alid" here is the row's key.
        keys = identity["cpra"] if "cpra" in identity else identity["alid"]
        out[analysis_id] = {
            "shared": shared,
            "alid": np.array([str(a) for a in keys]),
            "z": np.concatenate([c.tier.rows.z[a:b] for c, a, b in parts]),
            "imputed": np.concatenate([c.tier.imputed[a:b] for c, a, b in parts]),
            "lead": np.concatenate([_held(c).lead[a:b] for c, a, b in parts]),
            "r": np.concatenate([_held(c).r[a:b] for c, a, b in parts]),
        }
    axis.close()
    return out



def _held(component: StoredComponent) -> TierClumps:
    assert component.clumps is not None, f"{component.tier.label} holds no Clumps"
    return component.clumps



def _sorted(alid: str) -> tuple[str, bool]:
    """An ALID in an LD Store's sorted spelling, by string, and whether that swaps A1."""
    chrom, pos, a1, a2 = alid.split(":")
    return (f"{chrom}:{pos}:{a2}:{a1}", True) if a2 < a1 else (alid, False)



def _independent(part: dict[str, np.ndarray], ambiguous: set[str]) -> tuple[np.ndarray, np.ndarray]:
    """`lead` and `r` for one clumped Analysis's slice, re-clumped with `LDStore.clump`."""
    n = len(part["alid"])
    lead = np.full(n, ABSENT, dtype=np.int64)
    r = np.full(n, NO_R, dtype=np.int64)
    lead[part["imputed"]] = IMPUTED
    amb = ~part["imputed"] & np.isin(part["alid"], list(ambiguous))
    lead[amb] = AMBIGUOUS
    given = np.flatnonzero(~part["imputed"] & ~amb)
    spelt = [_sorted(str(a)) for a in part["alid"][given]]
    names = [s for s, _ in spelt]
    swapped = {s: flip for s, flip in spelt}
    abs_z = recomputed_abs_z_and_p(part["z"][given])[0].astype(np.float64)
    # Strongest first, ties by Store Variant Index: the order, turned into a score.
    order = sorted(range(len(given)), key=lambda k: (-abs_z[k], int(part["shared"][given[k]])))
    score = np.empty(len(given))
    score[order] = np.arange(len(given), 0, -1)
    with open_ld_store(LD_STORE) as ld:
        scale = REncoding.of(ld.provenance["encoding"]).scale
        found = ld.clump(names, score, r2=ld.t_far, kb=SPEC_KB)
    offset = dict(zip(names, given.tolist(), strict=True))
    for alid, lead_alid, value in zip(found.alid, found.lead, found.r, strict=True):
        row = offset[str(alid)]
        lead[row] = offset[str(lead_alid)]
        sign = -1 if swapped[str(alid)] != swapped[str(lead_alid)] else 1
        r[row] = sign * int(np.rint(value * scale))
    return lead, r



def _ambiguous() -> set[str]:
    chrom, pos, ref, alt, _z = REVERSED_INDEL
    return {f"{chrom}:{pos}:{ref}:{alt}", f"{chrom}:{pos}:{alt}:{ref}"}



def test_the_fixture_store_is_meaningful(clumped: dict[str, Path]) -> None:
    require_meaningful(clumped["completed"])
    slices = _slices(clumped["completed"])
    assert len(slices) == 4 and {ANCESTRY[k] for k in slices} == {"EUR", "", "AFR"}



def test_lead_and_r_equal_an_independent_reclump(clumped: dict[str, Path]) -> None:
    """`a` holds an absent row and an insertion and a deletion sharing a sorted spelling
    (ambiguous); `b` imputed rows: the re-clump marks each as the step must."""
    slices = _slices(clumped["completed"])
    for analysis_id in ("a", "b"):
        part = slices[analysis_id]
        lead, r = _independent(part, _ambiguous())
        assert part["lead"].tolist() == lead.tolist(), analysis_id
        assert part["r"].tolist() == r.tolist(), analysis_id
    assert np.isin(slices["a"]["alid"], list(_ambiguous())).sum() == 2, (
        "both the insertion and the deletion clear 5e-8"
    )



def test_a_reference_first_deletion_is_found_and_its_r_is_signed_to_the_store_a1(
    clumped: dict[str, Path],
) -> None:
    part = _slices(clumped["completed"])["a"]
    deletions = [k for k, alid in enumerate(part["alid"])
                 if _sorted(str(alid))[1] and alid not in _ambiguous()]
    members = [k for k in deletions if part["lead"][k] >= 0 and part["lead"][k] != k]
    assert members, "the fixture must have a reference-first deletion that joins a lead"
    with open_ld_store(LD_STORE) as ld:
        scale = REncoding.of(ld.provenance["encoding"]).scale
        for k in members:
            lead = int(part["lead"][k])
            row_sorted, _ = _sorted(str(part["alid"][k]))
            lead_sorted, lead_swapped = _sorted(str(part["alid"][lead]))
            ld_r = ld.matrix([row_sorted, lead_sorted]).r[0, 1]
            expected = -int(np.rint(ld_r * scale)) * (-1 if lead_swapped else 1)
            assert ld_r != 0
            assert int(part["r"][k]) == expected



def _unchanged(store: Path, before: str) -> None:
    assert (store / "manifest.json").read_text() == before
    assert not list(store.rglob("clumps"))
    assert "n_loci_5e8" not in (store / "analyses.tsv").read_text()



def test_a_store_older_than_0_3_0_is_refused_by_name(
    built: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(built["dense"], tmp_path)
    manifest = json.loads((store / "manifest.json").read_text())
    manifest["format_version"] = "0.2.3"
    (store / "manifest.json").write_text(json.dumps(manifest))
    before = (store / "manifest.json").read_text()
    with pytest.raises(ClumpRefusal, match=r"format_version 0\.2\.3.*0\.3\.0"):
        clump_store(store, EUR)
    _unchanged(store, before)



def _ld_store_copy(tmp_path: Path, *, without: tuple[str, ...] = (), **changes: object) -> Path:
    """A copy of the Test Panel's LD Store whose provenance has `changes`, and lacks the key
    `without` names, a path into the record (`("panel", "samples_sha256")`)."""
    copy = Path(shutil.copytree(LD_STORE, tmp_path / "ld.store"))
    meta = json.loads((copy / "zarr.json").read_text())
    record = meta["attributes"]["ld_store"]
    record.update(changes)
    if without:
        holder = record
        for key in without[:-1]:
            holder = holder[key]
        del holder[without[-1]]
    (copy / "zarr.json").write_text(json.dumps(meta))
    return copy



def test_an_ld_store_recording_null_is_refused_naming_the_value(
    built: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(built["dense"], tmp_path)
    before = (store / "manifest.json").read_text()
    null = _ld_store_copy(tmp_path, t_far=None)
    with pytest.raises(ClumpRefusal, match=rf"{null}.*records t_far as null"):
        clump_store(store, {"EUR": null})
    _unchanged(store, before)



def test_an_analyses_table_without_assigned_ancestry_is_refused(
    built: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(built["dense"], tmp_path)
    table = read_analyses(store / "analyses.tsv")
    write_analyses(store / "analyses.tsv", AnalysesTable(
        fieldnames=tuple(c for c in table.fieldnames if c != "assigned_ancestry"),
        rows=tuple({k: v for k, v in row.items() if k != "assigned_ancestry"}
                   for row in table.rows),
    ))
    before = (store / "manifest.json").read_text()
    with pytest.raises(ClumpRefusal, match=r"analyses.tsv has no assigned_ancestry column"):
        clump_store(store, EUR)
    _unchanged(store, before)



def test_an_ld_store_of_another_assembly_is_refused(built: dict[str, Path], tmp_path: Path) -> None:
    store = copied(built["dense"], tmp_path)
    before = (store / "manifest.json").read_text()
    other = _ld_store_copy(tmp_path, reference_assembly="GRCh37")
    with pytest.raises(ClumpRefusal, match=rf"{other}.*GRCh37.*GRCh38"):
        clump_store(store, {"EUR": other})
    _unchanged(store, before)



def test_an_ld_store_refusing_the_configuration_is_refused(
    built: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(built["dense"], tmp_path)
    before = (store / "manifest.json").read_text()
    short = _ld_store_copy(tmp_path, far_bp=5_000_000)
    with pytest.raises(ClumpRefusal, match=rf"{short}.*refuses the Clumping Configuration"):
        clump_store(store, {"EUR": short})
    _unchanged(store, before)



def test_an_ld_store_reaching_as_far_as_pan_ukb_answers_the_window(
    built: dict[str, Path], tmp_path: Path
) -> None:
    """Pan-UKB EUR's Far Pairs reach 8,032,456 bp: the stored window answers it, where the
    10,000 kb window before #566 was refused (`window_over_far`)."""
    store = copied(built["dense"], tmp_path)
    reach = _ld_store_copy(tmp_path, far_bp=PAN_UKB_FAR_BP)
    clump_store(store, {"EUR": reach})
    assert _attribute(store)["kb"] == SPEC_KB
    assert _failed(store) == set()


@pytest.mark.parametrize("ancestry", ["AFR", " "])
def test_an_unassigned_ancestry_without_an_ld_store_is_refused(
    built: dict[str, Path], tmp_path: Path, ancestry: str
) -> None:
    store = copied(built["dense"], tmp_path)
    before = (store / "manifest.json").read_text()
    with pytest.raises(ClumpRefusal, match="Unassigned Analyses are to be clumped as"):
        clump_store(store, EUR, unassigned_as=ancestry)
    _unchanged(store, before)


def test_a_store_with_no_5e_8_tier_is_refused(built: dict[str, Path], tmp_path: Path) -> None:
    store = copied(built["dense"], tmp_path)
    shutil.rmtree(store / "data.zarr" / "top_hits" / "p_5e_08")
    before = (store / "manifest.json").read_text()
    with pytest.raises(ClumpRefusal, match=r"no 5e-8 Top-Hit tier"):
        clump_store(store, EUR)
    _unchanged(store, before)



def test_a_completed_store_whose_tier_has_no_imputed_is_refused(
    built: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(built["completed"], tmp_path)
    shutil.rmtree(store / "data.zarr" / "top_hits" / "p_5e_08" / "imputed")
    before = (store / "manifest.json").read_text()
    with pytest.raises(ClumpRefusal, match=r"p_5e_08.*no `imputed` array"):
        clump_store(store, EUR)
    _unchanged(store, before)
    # The compute path, which the re-clump rule and a measurement call, refuses it too.
    opened = open_ld_stores(EUR, reference_assembly="GRCh38")
    try:
        with pytest.raises(ClumpRefusal, match=r"p_5e_08.*no `imputed` array"):
            compute_clumps(open_store(store), opened, y_stores={}, mt_stores={})
    finally:
        for mapped in opened.values():
            mapped.store.close()



def test_a_hybrid_declares_the_clumps_in_both_manifests(clumped: dict[str, Path]) -> None:
    store = clumped["hybrid"]
    for manifest in (store / "manifest.json", store / "dense" / "manifest.json"):
        assert json.loads(manifest.read_text())["clumps"] == {
            "tier": "p_5e_08", "configuration": "default"}
    group = zarr.open_group(str(store / "dense" / "data.zarr" / "top_hits" / "p_5e_08"), mode="r")
    assert group["clumps/default/lead"].dtype == np.int32
    assert group["clumps/default/r"].dtype == np.int16



def test_a_genotype_store_without_pgenlib_is_a_refusal_naming_the_ancestry_and_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ogquery refuses a Genotype Store without its `genotype` extra with `GenotypeExtraMissing`,
    an `ImportError`: `ogdb clump` handles a `ClumpRefusal`, so the open translates it, keeping the
    install hint."""
    genotype_store = Path(__file__).parent / "ld" / "data" / "test-panel" / "genotype-store"
    monkeypatch.setitem(sys.modules, "pgenlib", None)
    with pytest.raises(ClumpRefusal, match=r"\(for EUR\).*pip install 'ogquery\[genotype\]'"):
        open_ld_stores({"EUR": genotype_store}, reference_assembly="GRCh38")



def _attribute(store: Path) -> dict[str, Any]:
    return dict(zarr.open_group(str(store / CLUMPS), mode="r").attrs["clumps"])



def _set_attribute(store: Path, **changes: object) -> None:
    group = zarr.open_group(str(store / CLUMPS), mode="r+")
    group.attrs["clumps"] = {**dict(group.attrs["clumps"]), **changes}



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



def test_a_clumped_store_is_valid_and_its_reclump_agrees(clumped: dict[str, Path]) -> None:
    result = validate_store(clumped["completed"], rules=[*CLUMP_RULES, *NEIGHBOURS], ld_stores=EUR)
    assert result.ok, result.errors
    ran = {f.rule for f in result.findings if f.severity == "skip"}
    assert not ran & set(CLUMP_RULES), [f for f in result.findings if f.rule in CLUMP_RULES]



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



def test_a_hybrid_declaring_the_clumps_in_one_manifest_fails_declared(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["hybrid"], tmp_path)
    dense = store / "dense" / "manifest.json"
    manifest = json.loads(dense.read_text())
    del manifest["clumps"]
    dense.write_text(json.dumps(manifest))
    assert _failed(store) == {"clumps.declared"}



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



def test_a_clumped_y_row_without_a_y_store_is_a_problem_and_an_absent_one_is_not() -> None:
    with_y = np.array(["22", "Y"], dtype=object)
    assert unstored_y(with_y, None) is not None and "Y row clumped" in unstored_y(with_y, None)
    assert unstored_y(with_y, {"r2": 0.2}) is None
    assert unstored_y(np.array(["22", "X"], dtype=object), None) is None



#: A Y variant outside Y's PARs, at a z that clears 5e-8 and is the slice's strongest.
Y_ROW = Row("Y", 7_000_000, "A", "G", 99.0)



@pytest.fixture(scope="module")
def y_clumped(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Dense Store of one EUR Analysis, the Test Panel's rows and `Y_ROW`, clumped against
    the Test Panel's LD Store with no Y Store: its Y row is absent. Never written to."""
    return _clumped_with(tmp_path_factory, Y_ROW, "y")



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



def test_a_y_row_clumped_where_its_ancestry_records_no_y_store_fails_greedy(
    y_clumped: Path, tmp_path: Path
) -> None:
    """The Y row is made a lead of its own, with r +r_scale: every other check passes it, so
    only the Y Store check can see that the LD Store, which holds no Y, could not have clumped
    it (#519 spec review, item 2). `ld_stores_y` absent, as a published Store has it."""
    store = copied(y_clumped, tmp_path)
    _set_y_stores(store, None)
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



def test_an_analysis_without_an_ld_store_counted_as_0_fails_ancestry(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    _set_counts(store, "c", "0")
    assert _failed(store) == {"clumps.ancestry"}



@pytest.fixture(scope="module")
def unassigned_as_eur(built: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The completed Store clumped with its Unassigned Analysis `c` clumped as EUR (owner,
    7 Dec 2026; #566). Never written to: a test copies it to change it."""
    store = copied(built["completed"], tmp_path_factory.mktemp("unassigned-as-eur"))
    clump_store(store, EUR, unassigned_as="EUR")
    return store



def test_an_unassigned_analysis_is_clumped_as_the_ancestry_given(
    unassigned_as_eur: Path, clumped: dict[str, Path]
) -> None:
    rows = {r["analysis_id"]: r for r in read_analyses(unassigned_as_eur / "analyses.tsv").rows}
    assert ANCESTRY["c"] == "" and rows["c"]["assigned_ancestry"] == "", (
        "analyses.tsv keeps the blank: no ancestry was assigned"
    )
    assert int(rows["c"]["n_loci_5e8"]) > 0
    assert rows["d"]["n_loci_5e8"] == "", "AFR names an ancestry without an LD Store"
    attribute = _attribute(unassigned_as_eur)
    assert attribute["unassigned_as"] == "EUR"
    assert attribute["not_clumped"] == {"no_assigned_ancestry": 0, "no_ld_store": {"AFR": 1}}
    assert attribute["ld_stores"]["EUR"]["analyses"] == 3
    part = _slices(unassigned_as_eur)["c"]
    lead, r = _independent(part, _ambiguous())
    assert part["lead"].tolist() == lead.tolist() and part["r"].tolist() == r.tolist()
    # Without the option, as before: `c` is not clumped, and the attribute says so.
    before = read_analyses(clumped["completed"] / "analyses.tsv").rows
    assert next(r for r in before if r["analysis_id"] == "c")["n_loci_5e8"] == ""
    assert _attribute(clumped["completed"])["unassigned_as"] is None



def test_a_store_clumping_unassigned_analyses_is_valid_and_its_reclump_agrees(
    unassigned_as_eur: Path,
) -> None:
    result = validate_store(unassigned_as_eur, rules=[*CLUMP_RULES, *NEIGHBOURS], ld_stores=EUR)
    assert result.ok, result.errors



@pytest.mark.parametrize(("value", "failed"), [
    # The rows were clumped as EUR: an attribute saying otherwise leaves `c` clumped without
    # an LD Store (ancestry) and its rows counted under none (counts).
    (None, {"clumps.ancestry", "clumps.counts"}),
    ("AFR", {"clumps.structure", "clumps.ancestry", "clumps.counts"}),
    (7, {"clumps.structure", "clumps.ancestry", "clumps.counts"}),
])
def test_an_unassigned_as_the_rows_disagree_with_fails(
    unassigned_as_eur: Path, tmp_path: Path, value: object, failed: set[str]
) -> None:
    store = copied(unassigned_as_eur, tmp_path)
    _set_attribute(store, unassigned_as=value)
    assert _failed(store) == failed



@pytest.mark.parametrize(("kb", "failed"), [(EARLIER_KB, set()), (9_000, {"clumps.structure"})])
def test_a_release_keeps_the_window_it_was_clumped_at(
    clumped: dict[str, Path], tmp_path: Path, kb: int, failed: set[str]
) -> None:
    """A release clumped before #566 records kb 10,000 and is judged, and re-clumped, at it;
    a window the step never wrote is refused by name."""
    store = copied(clumped["completed"], tmp_path)
    _set_attribute(store, kb=kb)
    assert _failed(store) == failed
    assert _failed(store, ld_stores=EUR) == failed



def test_a_count_that_disagrees_with_the_arrays_fails_counts(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    store = copied(clumped["completed"], tmp_path)
    loci = next(r["n_loci_5e8"] for r in read_analyses(store / "analyses.tsv").rows
                if r["analysis_id"] == "a")
    _set_counts(store, "a", str(int(loci) + 1))
    assert _failed(store) == {"clumps.counts"}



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



def test_another_ld_store_than_the_one_recorded_fails_reclump(
    clumped: dict[str, Path], tmp_path: Path
) -> None:
    other = Path(shutil.copytree(LD_STORE, tmp_path / "ld.store"))
    meta = json.loads((other / "zarr.json").read_text())
    meta["attributes"]["ld_store"]["build"]["created_at"] = "2000-01-01T00:00:00Z"
    (other / "zarr.json").write_text(json.dumps(meta))
    assert _failed(clumped["completed"], ld_stores={"EUR": other}) == {"clumps.reclump"}



def test_the_recount_leaves_every_other_column_byte_identical_beside_clumps(
    clumped_seeds, tmp_path
):
    """The owner's ruling on ADR 0107 decision 3 (26 Nov 2026): `n_loci_5e8` and
    `n_unclumped_5e8` stay beside `n_hits_*`, and the recount leaves them, and every other
    column, as they were. The planted count is OGS-00011's case: an `n_hits_5e8` below
    the Analysis's loci and unclumped rows, which `clumps.counts` fails."""
    release = Path(shutil.copytree(clumped_seeds["completed"], tmp_path / "completed"))
    table = release / "analyses.tsv"
    rows = read_analyses(table).rows
    clumped = [i for i, row in enumerate(rows) if row.get("n_loci_5e8", "").isdigit()
               and int(row["n_loci_5e8"]) > 0]
    assert clumped, "the fixture holds an Analysis with Clumps"
    stale = [row["n_hits_5e8"] for row in rows]
    stale[clumped[0]] = "0"
    write_analysis_columns(table, {"n_hits_5e8": stale})
    before = table.read_text(encoding="utf-8").splitlines()
    assert "clumps.counts" in validate_store(release, rules={"clumps.counts"}).failed()

    run = recount_top_hits(release)

    after = table.read_text(encoding="utf-8").splitlines()
    header = before[0].split("\t")
    assert after[0] == before[0] and len(after) == len(before)
    assert {"n_loci_5e8", "n_unclumped_5e8"} <= set(header)
    kept = [i for i, column in enumerate(header) if column not in TOP_HIT_COUNT_COLUMNS]
    for old, new in zip(before[1:], after[1:], strict=True):
        old_fields, new_fields = old.split("\t"), new.split("\t")
        assert [old_fields[i] for i in kept] == [new_fields[i] for i in kept]
    assert sum(t.n_analyses_changed for t in run.tables) == 1
    result = validate_store(release, rules={"clumps.counts", "analyses.top_hit_counts"})
    assert result.ok and not result.failed(), result.errors


@pytest.mark.parametrize(("layout", "manifest_path"), [
    ("dense", "manifest.json"),
    ("ragged", "manifest.json"),
    ("hybrid", "dense/manifest.json"),
])
def test_the_clump_command_refuses_a_0_3_1_stamp_without_a_collision_record(
    built: dict[str, Path], tmp_path: Path, layout: str, manifest_path: str
) -> None:
    from typer.testing import CliRunner

    from opengwasdb.cli.main import app
    from opengwasdb.store.fingerprint import release_fingerprint
    from opengwasdb.validation import validate_store

    store = copied(built[layout], tmp_path)
    manifest = store / manifest_path
    assert validate_store(store).ok
    record = json.loads(manifest.read_text())
    assert record["format_version"] == "0.3.0"
    record["format_version"] = "0.3.1"
    manifest.write_text(json.dumps(record))
    assert "manifest.format_stamp" in validate_store(store).failed()
    before = release_fingerprint(store)

    refused = CliRunner().invoke(app, ["clump", str(store), "--ld-store", f"EUR={LD_STORE}"])

    assert refused.exit_code == 1, refused.output
    assert str(manifest.parent) in refused.stderr
    assert "stamped 0.3.1" in refused.stderr
    assert "no source_alid_collisions record" in refused.stderr
    assert release_fingerprint(store) == before
