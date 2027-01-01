"""`splice-release --drop`: Analyses leave a Hybrid Store Release, renumbered and proven (#521).

ADR 0112 §1-§9. The fixture is `splice_releases`' completed, clumped Hybrid with Rho and an
Indexed Variant Subset. One splice, run once through the command line for the module, drops
`a` (index 0, the worst case for the Dense planes: every column after it moves) and `e` (the
last index, and the only Analysis observing `E_ONLY`'s off-panel variants, which the drop
prunes). Every expected value is read from the source release through the query surface, or
is a literal; none comes from splice's code.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from cli_output import normalize_cli_output
from clump_stores import LD_STORE
from ogquery.analyses import UnknownAnalysisError
from read_counts import OVERFLOW, counted_reads, rechunked
from splice_releases import E_ONLY, SUBSET, answer_proof_stood_down, copied, subset_list
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.encoding import banding
from opengwasdb.query import query_store
from opengwasdb.splice.proof import prove_answers, prove_splice
from opengwasdb.splice.release import (
    SpliceError,
    SpliceProofError,
    SubsetInput,
    plan_splice,
    splice_release,
)
from opengwasdb.store.fingerprint import release_fingerprint
from opengwasdb.store_reader.analyses import AnalysesTable, read_analyses
from opengwasdb.store_reader.guard import ReleaseIdentity

DROPPED = ["a", "e"]
KEPT = ["b", "c", "d"]
EUR = {"EUR": str(LD_STORE)}

#: Every phase a splice of the fixture runs, in order: it has Rho, Clumps and a subset.
PHASES = [
    "copy", "dense", "overflow", "shared_axis", "by_variant", "tables", "rho", "tiers",
    "recount", "clumps", "indexed_subsets", "overview", "proof", "validate",
]


def _subsets(seed: Path) -> dict[str, SubsetInput]:
    return {SUBSET: SubsetInput(subset_list(seed.parent), "skip")}


def _command(seed: Path, destination: Path, *extra: str) -> list[str]:
    """The `splice-release` command line that drops `a` and `e` from `seed`."""
    listing = subset_list(destination.parent)
    return ["splice-release", str(seed), str(destination), "--drop", "a,e",
            "--ld-store", f"EUR={LD_STORE}", "--indexed-subset", f"{SUBSET}={listing},skip",
            *extra]


@pytest.fixture(scope="module")
def spliced(splice_seed: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The seed with `a` and `e` dropped, through the command line, once for the module: the
    published path, the one JSON object it printed, and what it logged.

    It is handed an attestation, which a drop uses none of (ADR 0112 §12)."""
    root = tmp_path_factory.mktemp("spliced")
    record = root / "source-record.json"
    record.write_text(json.dumps({"rsid_conflict_policy": "drop", "attested_by": "test"}))
    before = release_fingerprint(splice_seed)
    result = CliRunner().invoke(app, _command(
        splice_seed, root / "spliced.opengwasdb",
        "--reason", "erratum: test", "--source-record", str(record),
    ))
    assert result.exit_code == 0, result.output
    return {"path": root / "spliced.opengwasdb", "report": json.loads(result.stdout),
            "stdout": result.stdout, "stderr": result.stderr, "fingerprint_before": before}


def _ids(release: Path) -> list[str]:
    rows = sorted(read_analyses(release / "analyses.tsv").rows,
                  key=lambda row: int(row["analysis_index"]))
    return [row["analysis_id"] for row in rows]


def _by_alid(release: Path, analysis_id: str, **kwargs: Any) -> dict[str, tuple[Any, ...]]:
    """One Analysis's answer keyed by ALID: each row's z, se, eaf and status, as bytes."""
    query = query_store(release)
    try:
        answer = query.analysis(analysis_id, **kwargs)
        records = query.store.variant_axis(aliases=False)
        try:
            names = records.identity_by_indices(
                np.asarray(answer["variant_index"]), expect_space=answer.variant_space
            )["alid"]
        finally:
            records.close()
    finally:
        query.close()
    return {
        str(alid): tuple(np.asarray(answer[k])[i].tobytes() for k in ("z", "se", "eaf"))
        + (int(np.asarray(answer.status)[i]),)
        for i, alid in enumerate(names)
    }


def _rows(release: Path) -> dict[str, dict[str, str]]:
    return {r["analysis_id"]: r for r in read_analyses(release / "analyses.tsv").rows}


# ── the fixture means something ───────────────────────────────────────────────


def test_the_fixture_reaches_every_path_the_splice_rewrites(splice_seed: Path) -> None:
    """Exceptions in both components' tables, Overflow segments for the kept Analyses,
    imputed cells, an `E_ONLY` variant only `e` observes, Rho pairs, Clumps and a subset."""
    dense = zarr.open_group(str(splice_seed / "dense" / "data.zarr"), mode="r")
    ragged = zarr.open_group(str(splice_seed / "data.zarr" / "ragged"), mode="r")
    n = 5
    offsets = np.asarray(ragged["offsets"][:])
    for name in ("z_overflow_index", "eaf_exception_index"):
        columns = set((np.asarray(dense[name][:]) % n).tolist())
        segments = set(
            (np.searchsorted(offsets, np.asarray(ragged[name][:]), side="right") - 1).tolist()
        )
        for where, held in (("Dense", columns), ("Overflow", segments)):
            assert held & {1, 2, 3}, f"no kept Analysis holds a {where} {name} entry"
            assert held & {0, 4}, f"no dropped Analysis holds a {where} {name} entry"
    assert int(np.asarray(dense["imputed"][:, 1:4]).sum()) > 0, "no kept column is imputed"
    assert all(offsets[i + 1] > offsets[i] for i in range(n)), "an Analysis has no Overflow"
    ids = _ids(splice_seed)
    assert ids == ["a", "b", "c", "d", "e"]
    query = query_store(splice_seed)
    try:
        for row in E_ONLY:
            answer = query.phewas(row.alid)
            assert list(np.asarray(answer.analysis_index)) == [4], row.alid
    finally:
        query.close()
    assert np.isfinite(np.asarray(dense["rho"]["rho"][:], dtype=np.float64)).any()
    assert dense["rho"].attrs["overflow_only"] == []
    assert "clumps" in dense["top_hits"]["p_5e_08"]
    assert SUBSET in dense["indexed_subsets"]
    source = _rows(splice_seed)
    assert all(source[aid]["completion_n_missing_total"] != "" for aid in KEPT)
    assert sum(int(source[aid]["n_hits_5e8"]) for aid in KEPT) > 0
    assert source["b"]["n_loci_5e8"] not in ("", "0")


# ── seam 1: every kept Analysis answers as the source did ─────────────────────


@pytest.mark.parametrize("analysis_id", KEPT)
def test_a_kept_analysis_answers_exactly_as_the_source_did(
    splice_seed: Path, spliced: dict[str, Any], analysis_id: str
) -> None:
    expected = _by_alid(splice_seed, analysis_id)
    got = _by_alid(spliced["path"], analysis_id)
    assert len(expected) > 400
    assert got == expected


def test_kept_analyses_are_renumbered_in_their_source_order(spliced: dict[str, Any]) -> None:
    assert _ids(spliced["path"]) == KEPT


def test_the_dense_planes_and_tables_shrink_to_the_kept_columns(spliced: dict[str, Any]) -> None:
    dense = zarr.open_group(str(spliced["path"] / "dense" / "data.zarr"), mode="r")
    for name in ("z", "se", "eaf", "imputed"):
        assert dense[name].shape[1] == len(KEPT), name
    for name in ("z_overflow_index", "eaf_exception_index"):
        keys = np.asarray(dense[name][:])
        assert np.all(np.diff(keys) > 0), f"{name} is not strictly ascending"
        assert keys.max() < dense["z"].shape[0] * len(KEPT)


def test_the_overflow_holds_only_the_kept_segments(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    source = np.asarray(zarr.open_group(str(splice_seed / "data.zarr" / "ragged"))["offsets"][:])
    ragged = zarr.open_group(str(spliced["path"] / "data.zarr" / "ragged"), mode="r")
    offsets = np.asarray(ragged["offsets"][:])
    expected = [int(source[i + 1] - source[i]) for i in (1, 2, 3)]
    assert np.diff(offsets).tolist() == expected
    assert ragged.attrs["n_analyses"] == 3
    assert ragged.attrs["n_associations"] == sum(expected)


# ── seam 2: a dropped id is refused, never answered empty ─────────────────────


@pytest.mark.parametrize("analysis_id", DROPPED)
def test_a_dropped_analysis_is_refused_by_the_reader(
    spliced: dict[str, Any], analysis_id: str
) -> None:
    query = query_store(spliced["path"])
    try:
        with pytest.raises(UnknownAnalysisError):
            query.analysis(analysis_id)
        with pytest.raises(UnknownAnalysisError):
            query.top_hits(analysis_id=analysis_id)
    finally:
        query.close()


# ── seam 3: the refusals that apply to a drop ─────────────────────────────────


@pytest.mark.parametrize(
    ("drop", "reason"),
    [
        (["zz"], "does not hold"),
        (["a", "b", "c", "d", "e"], "no Analysis"),
        (["b", "b"], "more than once"),
        ([], "nothing to splice"),
        # `c` alone carries no assigned_ancestry: the ancestry filter's fallback would
        # switch on for a release whose Analyses all carried one before (§3).
        (["a", "b", "d", "e"], "fallback"),
    ],
)
def test_a_drop_the_adr_refuses_is_refused_by_name(
    splice_seed: Path, drop: list[str], reason: str
) -> None:
    with pytest.raises(SpliceError, match=reason):
        plan_splice(splice_seed, drop=drop)


@pytest.mark.parametrize("manifest_path", ["manifest.json", "dense/manifest.json"])
def test_splice_plan_refuses_disagreement_between_source_clumps_declarations(
    splice_seed: Path, tmp_path: Path, manifest_path: str,
) -> None:
    source = copied(splice_seed, tmp_path)
    path = source / manifest_path
    manifest = json.loads(path.read_text())
    assert manifest.pop("clumps")
    path.write_text(json.dumps(manifest))

    with pytest.raises(SpliceError, match="Dense Component and Ragged Overflow disagree on Clumps"):
        plan_splice(source, drop=DROPPED)


@pytest.mark.parametrize("remaining", [".", "dense"])
def test_splice_plan_refuses_clumps_left_by_an_interrupted_rerun(
    splice_seed: Path, tmp_path: Path, remaining: str,
) -> None:
    source = copied(splice_seed, tmp_path)
    for component in (".", "dense"):
        manifest_path = source / component / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest.pop("clumps")
        manifest_path.write_text(json.dumps(manifest))

        tier_path = source / component / "data.zarr/top_hits/p_5e_08"
        tier = zarr.open_group(str(tier_path), mode="r+")
        assert "clumps" in tier
        if component != remaining:
            del tier["clumps"]

    with pytest.raises(SpliceError, match="Clumps declaration and 5e-8 group disagree") as refused:
        plan_splice(source, drop=DROPPED)
    assert str(refused.value).startswith(f"{source / remaining}:")


def test_a_clumped_source_without_its_ld_store_is_refused(
    splice_seed: Path, tmp_path: Path
) -> None:
    with pytest.raises(SpliceError, match="--ld-store EUR"):
        splice_release(splice_seed, tmp_path / "out", drop=["e"],
                       indexed_subsets=_subsets(splice_seed))
    assert not (tmp_path / "out").exists()


def test_an_ld_store_the_source_did_not_clump_with_is_refused(
    splice_seed: Path, tmp_path: Path
) -> None:
    with pytest.raises(SpliceError, match="AFR"):
        splice_release(splice_seed, tmp_path / "out", drop=["e"],
                       ld_stores={**EUR, "AFR": str(LD_STORE)},
                       indexed_subsets=_subsets(splice_seed))


def test_a_subset_without_its_variant_list_is_refused(splice_seed: Path, tmp_path: Path) -> None:
    with pytest.raises(SpliceError, match=f"--indexed-subset {SUBSET}"):
        splice_release(splice_seed, tmp_path / "out", drop=["e"], ld_stores=EUR)


def test_a_variant_list_other_than_the_recorded_one_is_refused(
    splice_seed: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other.txt"
    other.write_text(subset_list(tmp_path).read_text(encoding="utf-8") + "21:1:A:G\n")
    with pytest.raises(SpliceError, match="input_sha256"):
        splice_release(splice_seed, tmp_path / "out", drop=["e"], ld_stores=EUR,
                       indexed_subsets={SUBSET: SubsetInput(other, "skip")})


def test_an_existing_destination_is_refused(splice_seed: Path, tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    with pytest.raises(SpliceError, match="already exists"):
        splice_release(splice_seed, tmp_path / "out", drop=["e"], ld_stores=EUR,
                       indexed_subsets=_subsets(splice_seed))


def _rho_attrs(release: Path) -> Any:
    return zarr.open_group(str(release / "dense" / "data.zarr" / "rho"), mode="r+").attrs


def test_a_rho_matrix_that_records_no_overflow_only_analyses_is_refused(
    splice_seed: Path, tmp_path: Path
) -> None:
    """ogquery's `recorded_overflow_only` refuses such a matrix: a NaN in it could be a pair
    without support or an Analysis without Rho. The splice reads it the same way."""
    copy = copied(splice_seed, tmp_path)
    del _rho_attrs(copy)["overflow_only"]
    with pytest.raises(SpliceError, match="overflow_only"):
        plan_splice(copy, drop=DROPPED)


@pytest.mark.parametrize("column", ["completion_n_missing_total", "completion_n_imputed_total"])
def test_a_kept_analysis_without_its_completion_counts_is_refused(
    splice_seed: Path, tmp_path: Path, column: str
) -> None:
    """`n_missing_off_panel` and `n_imputed` are restated from the kept rows'
    `completion_n_missing_total` and `completion_n_imputed_total`; a blank one is refused,
    never counted as 0."""
    copy = copied(splice_seed, tmp_path)
    path = copy / "analyses.tsv"
    header, *lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    names = header.rstrip("\n").split("\t")
    at, aid = names.index(column), names.index("analysis_id")
    for n, line in enumerate(lines):
        cells = line.rstrip("\n").split("\t")
        if cells[aid] == "c":
            cells[at] = ""
            lines[n] = "\t".join(cells) + "\n"
    path.write_text(header + "".join(lines), encoding="utf-8")
    with pytest.raises(SpliceError, match=rf"{column}.*'c'"):
        plan_splice(copy, drop=DROPPED)


# ── seam 4: orphan pruning ────────────────────────────────────────────────────


def test_variants_only_dropped_analyses_observed_leave_the_axis(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    before = json.loads((splice_seed / "manifest.json").read_text())["provenance"]
    after = json.loads((spliced["path"] / "manifest.json").read_text())["provenance"]
    assert after["n_variants"] == before["n_variants"] - len(E_ONLY)
    assert after["hybrid"]["n_off_panel"] == before["hybrid"]["n_off_panel"] - len(E_ONLY)
    query = query_store(spliced["path"])
    try:
        for row in E_ONLY:
            assert query.store.variant_axis(aliases=False).index_of(row.alid) is None
        assert query.variant_count() == before["n_variants"] - len(E_ONLY)
    finally:
        query.close()
    report = spliced["report"]
    assert sorted(report["variants_removed"]) == sorted(row.alid for row in E_ONLY)
    assert report["n_variants_before"] - report["n_variants_after"] == len(E_ONLY)


def test_every_sidecar_and_the_panel_map_agree_with_the_pruned_axis(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    """Each shared row's ALID, position, rsID and `source_alid` are the source's for the same
    ALID, and each Dense row still maps to the shared row of its own variant. (`validate`
    judged every sidecar before the release was published: the report's verdict.)"""
    pruned = {row.alid for row in E_ONLY}

    def rows(release: Path) -> list[tuple[Any, ...]]:
        axis = query_store(release).store.variant_axis(aliases=False)
        try:
            return [(r.alid, r.chromosome, r.position, r.rsid, r.source_alid)
                    for r in axis.records()]
        finally:
            axis.close()

    assert rows(spliced["path"]) == [r for r in rows(splice_seed) if r[0] not in pruned]
    source_map = np.load(splice_seed / "dense" / "dense_to_shared.npy")
    spliced_map = np.load(spliced["path"] / "dense" / "dense_to_shared.npy")
    source_alids = [r[0] for r in rows(splice_seed)]
    spliced_alids = [r[0] for r in rows(spliced["path"])]
    assert [spliced_alids[i] for i in spliced_map] == [source_alids[i] for i in source_map]
    assert spliced["report"]["validate"]["ok"] is True


# ── seam 5: derived data ──────────────────────────────────────────────────────


def _rho(release: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    group = zarr.open_group(str(release / "dense" / "data.zarr" / "rho"), mode="r")
    return np.asarray(group["rho"][:]), np.asarray(group["n_null"][:]), dict(group.attrs)


def test_kept_rho_pairs_are_the_source_bytes(splice_seed: Path, spliced: dict[str, Any]) -> None:
    rho, n_null, _attrs = _rho(splice_seed)
    rows, cols = np.tril_indices(5, k=-1)
    pair = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(rows, cols, strict=True))}
    kept = [1, 2, 3]
    new_rows, new_cols = np.tril_indices(3, k=-1)
    wanted = [pair[(kept[i], kept[j])] for i, j in zip(new_rows, new_cols, strict=True)]
    got_rho, got_null, attrs = _rho(spliced["path"])
    assert got_rho.tobytes() == rho[wanted].tobytes()
    assert got_null.tobytes() == n_null[wanted].tobytes()
    assert attrs["n_analyses"] == 3
    assert attrs["overflow_only"] == []
    assert np.isfinite(got_rho.astype(np.float64)).any()


def _tier_rows(release: Path, analysis_id: str) -> list[tuple[str, bytes]]:
    query = query_store(release)
    try:
        hits = query.top_hits(analysis_id=analysis_id, threshold=5e-4)
        axis = query.store.variant_axis(aliases=False)
        try:
            alids = axis.identity_by_indices(
                np.asarray(hits.variant_index), expect_space=hits.variant_space
            )["alid"]
        finally:
            axis.close()
    finally:
        query.close()
    return sorted((str(a), np.asarray(hits.z)[i].tobytes()) for i, a in enumerate(alids))


@pytest.mark.parametrize("analysis_id", KEPT)
def test_tiers_and_counts_are_recounted_for_the_kept_analyses(
    splice_seed: Path, spliced: dict[str, Any], analysis_id: str
) -> None:
    expected = _tier_rows(splice_seed, analysis_id)
    assert expected, "the fixture must give every kept Analysis a top hit"
    assert _tier_rows(spliced["path"], analysis_id) == expected
    columns = ("n_hits_5e8", "n_hits_5e6", "n_hits_5e4")
    source, after = _rows(splice_seed), _rows(spliced["path"])
    assert [after[analysis_id][c] for c in columns] == [source[analysis_id][c] for c in columns]
    for tier in ("p_5e_08", "p_5e_06", "p_5e_04"):
        for component in ("data.zarr", "dense/data.zarr"):
            group = zarr.open_group(str(spliced["path"] / component / "top_hits" / tier),
                                    mode="r")
            assert group["analysis_offsets"].shape == (4,)


def _tiers(release: Path, mode: str = "r") -> dict[str, Any]:
    """Each component's tiers."""
    return {f"{component}/{key}": zarr.open_group(
        str(release / component / "data.zarr" / "top_hits" / key), mode=mode)
        for component in (".", "dense") for key in ("p_5e_08", "p_5e_06", "p_5e_04")}


def _scaled_tier_se(release: Path, by: float) -> None:
    """Every tier's `se` off its plane's by ``by``: `rescale-effects` leaves it a last bit off."""
    for tier in _tiers(release, "r+").values():
        tier["se"][:] = (np.asarray(tier["se"][:]) * np.float64(1 + by)).astype(np.float32)


def _tier_ses(release: Path, analysis_id: str) -> dict[str, bytes]:
    at = _ids(release).index(analysis_id)
    return {key: np.asarray(tier["se"][:])[np.asarray(tier["analysis_index"][:]) == at].tobytes()
            for key, tier in _tiers(release).items()}


@pytest.mark.parametrize("adding", [False, True])
def test_a_kept_analysis_s_tier_ses_are_a_rescaled_source_s(
    splice_seed: Path, splice_increment: Path, tmp_path: Path, adding: bool,
) -> None:
    """OGS-00009's third stop (opengwasdb-stores#647): `rescale-effects` had rounded each tier's
    `float32` SE apart from its plane's, so tiers rebuilt from the planes were not SOURCE's and
    the proof refused them. Both components' are carried, past dropped Analyses on either side."""
    source = copied(splice_seed, tmp_path)
    _scaled_tier_se(source, 2e-7)
    assert _tier_ses(source, "b") != _tier_ses(splice_seed, "b"), "fixture: a last bit moved"
    result = CliRunner().invoke(app, _command(
        source, tmp_path / "out", *(["--add", str(splice_increment)] if adding else [])))
    assert result.exit_code == 0, result.output
    kept = {analysis: _tier_ses(tmp_path / "out", analysis) for analysis in KEPT}
    assert kept == {analysis: _tier_ses(source, analysis) for analysis in KEPT}
    for component in (".", "dense"):
        assert any(ses for held in kept.values() for key, ses in held.items()
                   if key.startswith(component + "/")), f"fixture: {component} holds a kept hit"


@pytest.mark.parametrize("edit", ["se", "variant_index"])
def test_a_tier_that_is_not_its_plane_s_copy_is_left_for_the_proof_to_judge(
    splice_seed: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture, edit: str,
) -> None:
    """An SE past `top_hits.se`'s bound, or one of another variant, is never carried."""
    source = copied(splice_seed, tmp_path)
    _scaled_tier_se(source, 1e-4 if edit == "se" else 2e-7)
    if edit == "variant_index":
        for tier in _tiers(source, "r+").values():
            tier["variant_index"][:] = np.asarray(tier["variant_index"][:])[::-1].copy()
    with pytest.raises(SpliceProofError) as found:
        splice_release(source, tmp_path / "out", drop=DROPPED, ld_stores=EUR,
                       indexed_subsets=_subsets(splice_seed))
    assert any("top_hits" in difference for difference in found.value.differences)
    assert "its SEs stand as rebuilt" in caplog.text
    assert not (tmp_path / "out").exists()


def test_clumps_are_recomputed_for_the_kept_analyses(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    attrs = zarr.open_group(
        str(spliced["path"] / "dense" / "data.zarr" / "top_hits" / "p_5e_08" / "clumps"
            / "default"), mode="r").attrs["clumps"]
    source = zarr.open_group(
        str(splice_seed / "dense" / "data.zarr" / "top_hits" / "p_5e_08" / "clumps"
            / "default"), mode="r").attrs["clumps"]
    # Of the kept, only `b` is EUR, the one ancestry mapped: one Analysis clumped, where the
    # source clumped three (`a`, `b`, `e`).
    assert source["ld_stores"]["EUR"]["analyses"] == 3
    assert attrs["ld_stores"]["EUR"]["analyses"] == 1
    assert attrs["created_at"] >= source["created_at"]
    rows, before = _rows(spliced["path"]), _rows(splice_seed)
    assert rows["b"]["n_loci_5e8"] == before["b"]["n_loci_5e8"] != ""
    assert rows["c"]["n_loci_5e8"] == ""


def test_a_splice_keeps_the_ancestry_the_source_clumped_unassigned_analyses_as(
    splice_seed: Path, tmp_path: Path
) -> None:
    """SOURCE recorded `unassigned_as` EUR (#566): the splice re-clumps with SOURCE's own
    configuration, so the Unassigned `c` stays clumped, in both components."""
    from opengwasdb.clumps import clump_store

    source = copied(splice_seed, tmp_path)
    clump_store(source, EUR, unassigned_as="EUR")
    assert _rows(source)["c"]["assigned_ancestry"] == "" != _rows(source)["c"]["n_loci_5e8"]
    out = tmp_path / "spliced.opengwasdb"
    with answer_proof_stood_down():
        splice_release(source, out, drop=DROPPED, ld_stores=EUR,
                       indexed_subsets=_subsets(splice_seed))
    for component in (".", "dense"):
        attrs = zarr.open_group(
            str(out / component / "data.zarr" / "top_hits" / "p_5e_08" / "clumps" / "default"),
            mode="r").attrs["clumps"]
        assert attrs["unassigned_as"] == "EUR", component
    assert _rows(out)["c"]["n_loci_5e8"] == _rows(source)["c"]["n_loci_5e8"]


def test_the_indexed_subset_is_rebuilt_for_the_spliced_release(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    group = zarr.open_group(
        str(spliced["path"] / "dense" / "data.zarr" / "indexed_subsets" / SUBSET), mode="r")
    manifest = json.loads((spliced["path"] / "manifest.json").read_text())
    assert group.attrs["n_analyses"] == 3
    assert group.attrs["source_release_id"] == manifest["release_id"]
    for analysis_id in KEPT:
        expected = _by_alid(splice_seed, analysis_id, indexed_subset=SUBSET)
        assert len(expected) > 100
        assert _by_alid(spliced["path"], analysis_id, indexed_subset=SUBSET) == expected


def _quality(release: Path) -> dict[tuple[str, str], dict[str, Any]]:
    ids = _ids(release)
    with sqlite3.connect(release / "dense" / "index.sqlite") as db:
        cursor = db.execute("SELECT * FROM completion_quality")
        names = [column[0] for column in cursor.description]
        rows = [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
    return {(ids[row.pop("analysis_index")], str(next(iter(row.values())))): row
            for row in rows}


def test_completion_quality_is_filtered_and_renumbered(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    source = _quality(splice_seed)
    # Completion imputes the EUR Analyses only (the ancestry filter), so they alone have
    # rows: `b` kept, `a` and `e` dropped.
    assert {key[0] for key in source} == set("abe")
    assert _quality(spliced["path"]) == {k: v for k, v in source.items() if k[0] in KEPT}


def test_the_completion_counts_are_the_kept_analyses(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    """The Dense manifest's completion counts restate the kept Analyses', read from the
    source's `analyses.tsv`: the cells each holds (#362), not its blocks' attempts, which
    count the cells its crossover overwrote too."""
    source, quality = _rows(splice_seed), _quality(splice_seed)
    held = sum(int(source[aid]["completion_n_imputed_total"]) for aid in KEPT)
    attempted = sum(int(row["n_imputed"]) for key, row in quality.items() if key[0] in KEPT)
    assert 0 < held < attempted, "the fixture's kept crossover overwrites an imputed attempt"
    completion = json.loads(
        (spliced["path"] / "dense" / "manifest.json").read_text())["provenance"]["completion"]
    assert completion["n_missing_off_panel"] == sum(
        int(source[aid]["completion_n_missing_total"]) for aid in KEPT)
    assert completion["n_imputed"] == held
    root = json.loads((spliced["path"] / "manifest.json").read_text())["provenance"]
    assert root["completion"]["n_imputed_dense"] == held


def test_the_crossover_record_keeps_the_kept_analyses(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    """`crossover_overwritten` is indexed by `analysis_index`: the kept entries, in order."""
    def record(release: Path) -> dict[str, list[int]]:
        manifest = json.loads((release / "dense" / "manifest.json").read_text())
        return manifest["provenance"]["completion"]["crossover_overwritten"]

    source, index = record(splice_seed), {aid: int(r["analysis_index"])
                                          for aid, r in _rows(splice_seed).items()}
    assert any(source[k][index[aid]] for k in source for aid in KEPT)
    assert any(source[k][index[aid]] for k in source for aid in DROPPED)
    assert record(spliced["path"]) == {
        k: [values[index[aid]] for aid in KEPT] for k, values in source.items()
    }


#: The fixture's imputation-failed cells, by Analysis: on-panel cells its Dense planes hold
#: missing, counted once by hand from the seed's planes (`e`'s 9 attempts, 1 overwritten).
FAILED_HELD = {"a": 0, "b": 0, "c": 0, "d": 0, "e": 8}


def _completion(release: Path) -> dict[str, Any]:
    manifest = json.loads((release / "dense" / "manifest.json").read_text())
    completion: dict[str, Any] = manifest["provenance"]["completion"]
    return completion


def test_imputation_failed_is_restated_as_a_delta(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    """`n_missing_imputation_failed` is SOURCE's total less what the dropped Analyses hold,
    counted from their own Dense columns (owner's ruling, #522)."""
    assert _completion(splice_seed)["n_missing_imputation_failed"] == sum(FAILED_HELD.values())
    assert _completion(spliced["path"])["n_missing_imputation_failed"] == sum(
        FAILED_HELD[aid] for aid in KEPT)


def test_imputation_failed_is_not_the_kept_quality_rows(
    splice_seed: Path, tmp_path: Path
) -> None:
    """`c` and `d` have no quality row, yet a crossover overwrote 6 missing attempts of
    each, and `e`'s row counts one overwritten attempt: the kept rows' sum (9) is not the
    cells the kept Analyses hold (8)."""
    dropped = ["c", "d"]
    rows = _quality(splice_seed)
    kept_rows = sum(int(row["n_missing"]) for key, row in rows.items() if key[0] not in dropped)
    held = sum(n for aid, n in FAILED_HELD.items() if aid not in dropped)
    assert {key[0] for key in rows}.isdisjoint(dropped)
    assert kept_rows != held
    out = tmp_path / "spliced.opengwasdb"
    with answer_proof_stood_down():
        splice_release(splice_seed, out, drop=dropped, ld_stores=EUR,
                       indexed_subsets=_subsets(splice_seed))
    assert _completion(out)["n_missing_imputation_failed"] == held


#: The seed's Dense grid: 465 rows of five Analyses, stored as one chunk.
DENSE_ROWS = 465


def _sharded(release: Path, directory: Path) -> Path:
    """A copy of ``release`` whose Dense planes are stored in three row shards of two
    column shards, each of 100 x 2 chunks, and its Overflow planes in chunks of 8 rows: a
    re-read of a band, a column or a segment cannot hide in one chunk (`read_counts`)."""
    copy = rechunked(copied(release, directory), shards=(200, 4), chunks=(100, 2))
    return rechunked(copy, shards=(32,), chunks=(8,), planes=(*OVERFLOW, *_PER_VARIANT),
                     group_path="data.zarr/ragged")


#: The Overflow's arrays read beside its planes: the per-variant baseline its EAF decode
#: gathers, and its EAF exception table.
_PER_VARIANT = ("eaf_baseline", "eaf_exception_index", "eaf_exception_value")


def _spans_of(monkeypatch: pytest.MonkeyPatch, release: Path) -> int:
    """Shrink the Overflow proof's windows to about a third of ``release``'s Overflow rows,
    in whole 8-row chunks, so its pass has several windows to split, and a long Analysis
    is split across two (`splice.overflow.SPAN_ROWS`); the windows' count."""
    from opengwasdb.splice import overflow as splice_overflow

    ragged = zarr.open_group(str(release / "data.zarr" / "ragged"), mode="r")
    rows = int(ragged["z"].shape[0])
    step = rows // 3 // 8 * 8
    assert step >= 2 * 8, "the Overflow spans several chunks a window"
    assert int(np.diff(np.asarray(ragged["offsets"][:])).max()) > step, "a long Analysis"
    monkeypatch.setattr(splice_overflow, "SPAN_ROWS", step)
    return -(-rows // step)


def _bands_of(monkeypatch: pytest.MonkeyPatch, rows: int, columns: int = 5) -> None:
    """Shrink the decoded-band budget to ``rows`` rows of ``columns`` Analyses, so a pass
    over the seed's 465-row grid has several bands to split (`banding.band_rows`)."""
    monkeypatch.setattr(banding, "DECODED_BAND_BYTES", banding.BYTES_PER_CELL * columns * rows)


def test_planning_counts_the_dropped_failures_in_one_pass_across_workers(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dropped Analyses' imputation failures are counted from one banded read of
    SOURCE's `z` plane, split across the workers, never a read of each column; the count is
    the serial one (#599, `_failed_dropped`)."""
    source = _sharded(splice_seed, tmp_path / "source")
    serial = plan_splice(source, drop=DROPPED).n_failed_dropped
    assert serial == FAILED_HELD["a"] + FAILED_HELD["e"] > 0
    _bands_of(monkeypatch, 100, columns=len(DROPPED))
    with counted_reads(monkeypatch, tmp_path / "reads", rendezvous=2) as reads:
        plan = plan_splice(source, drop=DROPPED, n_workers=2)
    assert plan.n_failed_dropped == serial
    # Each chunk holding a dropped column is read once, and no other chunk is: two columns
    # a chunk, so a column read twice a band shows here though `times` stays under 1.
    columns = np.flatnonzero(plan.analysis_map.old_to_new < 0)
    rows = zarr.open_array(str(source / "dense" / "data.zarr" / "z")).shape[0]
    expected = {(r, c // 2) for r in range(-(-rows // 100)) for c in columns.tolist()}
    assert len(expected) >= 2 * 2, "the dropped columns span two row shards and chunks"
    assert reads.chunk_reads(source, "dense/data.zarr/z") == dict.fromkeys(expected, 1)
    assert len(reads.processes(source, "dense/data.zarr/z")) == 2


def test_the_cell_proof_reads_each_plane_once_across_workers(
    splice_seed: Path, spliced: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every Dense plane of SOURCE and of the spliced release is read once, in bands, the
    bands split across two workers; the eaf decode takes the band's imputed mask from the
    one read, never reading it again (#599)."""
    _without_the_answer_proof(monkeypatch)
    source = _sharded(splice_seed, tmp_path / "source")
    got = _sharded(spliced["path"], tmp_path / "got")
    plan = plan_splice(source, drop=DROPPED)
    _bands_of(monkeypatch, 100)
    windows = _spans_of(monkeypatch, got)
    with counted_reads(monkeypatch, tmp_path / "reads", rendezvous=2) as reads:
        proof = prove_splice(plan, got, _identity(got), n_workers=2)
    assert proof["dense_cells"] == DENSE_ROWS * len(KEPT)
    planes = tuple(f"dense/data.zarr/{plane}" for plane in ("z", "se", "eaf", "imputed"))
    overflow = tuple(f"data.zarr/ragged/{plane}"
                     for plane in ("variant_index", "z", "se", "eaf", "n"))
    for release in (source, got):
        reads.assert_once(release, planes, tol=1.0)
        assert len(reads.processes(release, "dense/data.zarr/z")) == 2, release
        # A small exact table is held whole by each worker, never read again a band.
        for table in ("z_overflow_index", "se_exception_index"):
            if (release / "dense" / "data.zarr" / table).exists():
                assert reads.times(release, f"dense/data.zarr/{table}") <= 2.0, table
        # Two workers read the windows; the parent, the chunks two windows share.
        assert len(reads.processes(release, "data.zarr/ragged/z") - {os.getpid()}) == 2, release
        # The per-variant baseline and the exception table: each chunk once, for the pass.
        for table in _PER_VARIANT:
            counts = reads.chunk_reads(release, f"data.zarr/ragged/{table}")
            assert set(counts.values()) == {1}, (release, table, counts)
        # The windows are whole chunks of the spliced rows, so each of its chunks is read
        # once; SOURCE's rows two windows map to may share a chunk, which the parent reads
        # once and hands to both: every chunk once, of every plane (`variant_index` too).
        for plane in (p for p in overflow if (release / p).exists()):
            counts = reads.chunk_reads(release, plane)
            assert counts and set(counts.values()) == {1}, (release, plane, counts)
    assert windows > 2


def test_the_overflow_proof_reads_only_the_chunks_kept_rows_touch(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`c` dropped between `b` and `d`: a window of the spliced rows maps across `c`'s
    segment of SOURCE. It reads only the chunk-aligned runs its kept rows touch, each chunk
    once across windows and workers, never a chunk of `c`'s alone, and no window decodes
    more SOURCE rows than `SPAN_ROWS` (#599 review 2: on OGS-00011 one 4M-row window
    decoded 65.0M SOURCE rows across dropped Analyses)."""
    from opengwasdb.splice import overflow as splice_overflow

    _without_the_answer_proof(monkeypatch)
    out = tmp_path / "spliced.opengwasdb"
    with answer_proof_stood_down():
        splice_release(splice_seed, out, drop=["c"], ld_stores=EUR,
                       indexed_subsets=_subsets(splice_seed))
    source = _sharded(splice_seed, tmp_path / "source")
    got = _sharded(out, tmp_path / "got")
    plan = plan_splice(source, drop=["c"])
    _bands_of(monkeypatch, 100)
    # Windows of 400 rows: the one from 800 holds `b`'s last rows and `d`'s first, which
    # SOURCE holds 599 rows of `c` apart.
    monkeypatch.setattr(splice_overflow, "SPAN_ROWS", 400)
    offsets = np.asarray(zarr.open_array(str(source / "data.zarr" / "ragged" / "offsets"))[:])
    kept = np.flatnonzero(plan.analysis_map.old_to_new >= 0)
    touched = {(chunk,) for k in kept.tolist() if offsets[k + 1] > offsets[k]
               for chunk in range(offsets[k] // 8, (offsets[k + 1] - 1) // 8 + 1)}
    dropped = list(plan.analysis_ids).index("c")
    alone = set(range(-(-offsets[dropped] // 8), offsets[dropped + 1] // 8))
    assert len(alone) >= 2 and 0 < dropped < len(offsets) - 2, "c's own chunks, between"
    with counted_reads(monkeypatch, tmp_path / "reads", rendezvous=2) as reads:
        prove_splice(plan, got, _identity(got), n_workers=2)
    for plane in (p for p in (f"data.zarr/ragged/{p}" for p in OVERFLOW)
                  if (source / p).exists()):
        assert reads.chunk_reads(source, plane) == dict.fromkeys(touched, 1), plane
    for plane in (p for p in (f"data.zarr/ragged/{p}" for p in OVERFLOW) if (got / p).exists()):
        assert set(reads.chunk_reads(got, plane).values()) == {1}, plane
    # No window decodes more SOURCE rows than the bound, whatever it spans.
    work = splice_overflow._OverflowWork.of(plan, got)
    windows = work.layout.windows()
    assert len(windows) > 2
    assert max(work.layout.input_rows(a, b) for a, b in windows) <= splice_overflow.SPAN_ROWS


def test_the_spliced_overflow_baseline_reads_only_the_kept_segments(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`c` dropped between `b` and `d`: the spliced Overflow `eaf_baseline` marks the rows
    kept associations hold from the plan's bitmap, marked in its one read of
    `variant_index` (`SplicePlan.kept_observed`), reading none of the sequence itself, never
    the whole of it loaded, gathered and sorted (#599: 881M rows as int64 on OGS-00011,
    twice over)."""
    from opengwasdb.splice import release as splice

    source = _sharded(splice_seed, tmp_path / "source")
    plan = plan_splice(source, drop=["c"])
    offsets = np.asarray(zarr.open_array(str(source / "data.zarr" / "ragged" / "offsets"))[:])
    kept = np.flatnonzero(plan.analysis_map.old_to_new >= 0)
    src = zarr.open_group(str(source / "data.zarr" / "ragged"), mode="r")
    with counted_reads(monkeypatch, tmp_path / "reads") as reads:
        baseline = splice._spliced_overflow_baseline(plan, src, None)
    assert not reads.chunk_reads(source, "data.zarr/ragged/variant_index")
    # The rows SOURCE's kept associations hold keep SOURCE's baseline, moved; no other does.
    mapped = plan.shared_map.old_to_new
    variants = np.asarray(src["variant_index"][:], dtype=np.int64)
    held = np.zeros(plan.n_variants_after, dtype=bool)
    for k in kept.tolist():
        held[mapped[variants[offsets[k]:offsets[k + 1]]]] = True
    moved = np.full(plan.n_variants_after, np.nan, dtype=np.float32)
    moved[mapped[mapped >= 0]] = np.asarray(src["eaf_baseline"][:])[mapped >= 0]
    assert 0 < held.sum() < plan.n_variants_after
    assert np.array_equal(baseline, np.where(held, moved, np.nan), equal_nan=True)


def test_the_spliced_tiers_scan_the_overflow_across_the_workers_they_are_given(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The splice rebuilds the Overflow's tiers with its `--n-workers`: the Ragged top-hit
    scan reads its slices on that many forked workers (#599: on OGS-00011 it took 11.5 min
    in one process, given 24), and the tiers are the ones one process writes."""
    from opengwasdb.layouts.ragged.top_hits import build_ragged_top_hit_indexes

    tiers: dict[int, dict[str, np.ndarray]] = {}
    for n_workers in (1, 2):
        store = _sharded(splice_seed, tmp_path / f"store-{n_workers}")
        with counted_reads(monkeypatch, tmp_path / f"reads-{n_workers}",
                           rendezvous=n_workers) as reads:
            build_ragged_top_hit_indexes(store, n_workers=n_workers, slice_cells=64)
        root = zarr.open_group(str(store / "data.zarr" / "top_hits"), mode="r")
        tiers[n_workers] = {f"{tier}/{name}": np.asarray(root[tier][name][...])
                            for tier in root.group_keys() for name in root[tier].array_keys()}
        assert len(reads.processes(store, "data.zarr/ragged/z")) == n_workers
    assert any(len(values) for values in tiers[1].values()), "the tiers hold hits"
    assert tiers[1].keys() == tiers[2].keys()
    for name, values in tiers[1].items():
        assert np.array_equal(values, tiers[2][name], equal_nan=True), name


def test_the_plan_prunes_from_the_overflow_segments_read_once(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`e` dropped: the rows the drop prunes are those `e`'s segment holds and no kept
    segment or Dense row does, marked from the Overflow's `variant_index` itself, each chunk
    read at most once, never looked up row by row in `by_variant` (#599: planning sat in
    `by_variant`'s coordinate selection for minutes on OGS-00011)."""
    source = _sharded(splice_seed, tmp_path / "source")
    rechunked(source, (32,), (8,), planes=("analysis_index",),
              group_path="data.zarr/ragged/by_variant")
    expected = plan_splice(splice_seed, drop=DROPPED)
    assert sorted(expected.removed_alids) == sorted(row.alid for row in E_ONLY)
    with counted_reads(monkeypatch, tmp_path / "reads") as reads:
        plan = plan_splice(source, drop=DROPPED, n_workers=2)
    assert plan.removed_alids == expected.removed_alids
    assert np.array_equal(plan.shared_map.old_to_new, expected.shared_map.old_to_new)
    assert not reads.chunk_reads(source, "data.zarr/ragged/by_variant/analysis_index")
    assert set(reads.chunk_reads(source, "data.zarr/ragged/variant_index").values()) == {1}


def test_the_parallel_cell_proof_names_each_difference_the_serial_one_does(
    splice_seed: Path, spliced: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kept `z` code moved in the third band and an `eaf` code in the fifth, and a kept
    Overflow `z` code in the last segment: two workers name each, as one process does, the
    Dense ones by the Analysis and the row in the stored shard (§8b)."""
    _without_the_answer_proof(monkeypatch)
    got = copied(spliced["path"], tmp_path)
    ragged = zarr.open_group(str(got / "data.zarr" / "ragged"), mode="r+")
    last = int(np.asarray(ragged["offsets"][:])[-1]) - 1
    ragged["z"][last] = ragged["z"][last] + 1
    observed = np.flatnonzero(_observed_in_b(got))
    codes = np.asarray(zarr.open_array(str(got / "dense" / "data.zarr" / "eaf"))[:, 0])
    z_row = int(observed[(observed >= 200) & (observed < 300)][0])
    eaf_row = int(next(r for r in observed if r >= 400 and abs(int(codes[r])) < 100))
    for name, row in (("z", z_row), ("eaf", eaf_row)):
        plane = zarr.open_array(str(got / "dense" / "data.zarr" / name), mode="r+")
        plane[row, 0] = int(plane[row, 0]) + 1
    plan = plan_splice(splice_seed, drop=DROPPED)
    found = {}
    for n_workers in (1, 2):
        _bands_of(monkeypatch, 100)
        _spans_of(monkeypatch, got)
        with pytest.raises(SpliceProofError) as refused:
            prove_splice(plan, got, _identity(got), n_workers=n_workers)
        found[n_workers] = refused.value.differences
    assert found[2] == found[1]
    named = [d for d in found[2] if d.startswith("Dense")]
    assert [d.split(":")[0] for d in named] == [
        f"Dense z, rows 0-{DENSE_ROWS}", f"Dense eaf, rows 0-{DENSE_ROWS}"]
    assert named[0].startswith(f"Dense z, rows 0-{DENSE_ROWS}: b at row {z_row}: ")
    assert named[1].startswith(f"Dense eaf, rows 0-{DENSE_ROWS}: b at row {eaf_row}: ")
    assert f"Overflow z of {KEPT[-1]}: its segment differs from the source's" in found[2]


def test_a_dropped_analysis_with_observed_cells_left_out_is_refused(
    splice_seed: Path, tmp_path: Path
) -> None:
    """An observed cell left out for its SE (#338) is missing in the planes like an
    imputation-failed one, and nothing records which of them is on a panel row: the delta
    cannot be taken, so the drop is refused, never guessed."""
    copy = copied(splice_seed, tmp_path)
    path = copy / "dense" / "manifest.json"
    manifest = json.loads(path.read_text())
    record = manifest["provenance"]["completion"]["se_out_of_range"]
    record["observed"][_index(splice_seed)["e"]] = 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(SpliceError, match=r"'e'.*se_out_of_range"):
        plan_splice(copy, drop=DROPPED)


def _index(release: Path) -> dict[str, int]:
    return {aid: int(r["analysis_index"]) for aid, r in _rows(release).items()}


def test_the_overview_names_the_new_release(spliced: dict[str, Any]) -> None:
    manifest = json.loads((spliced["path"] / "manifest.json").read_text())
    page = (spliced["path"] / "overview.html").read_text(encoding="utf-8")
    assert manifest["release_id"] in page
    assert "splice-rel" not in page


# ── seam 6: lineage ───────────────────────────────────────────────────────────


def test_lineage_records_the_source_and_its_fingerprint(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    for name, version in (("manifest.json", "0.3.1"), ("dense/manifest.json", "0.3.0")):
        manifest = json.loads((spliced["path"] / name).read_text())
        assert manifest["release_id"] not in ("splice-rel", "")
        assert manifest["format_version"] == version
        (entry,) = manifest["provenance"]["lineage"]
        assert entry["source_release_id"] == "splice-rel"
        assert entry["source_fingerprint"] == spliced["fingerprint_before"]
        assert entry["increment_release_id"] is None
        assert entry["dropped"] == DROPPED and entry["added"] == []
        assert (entry["n_analyses_before"], entry["n_analyses_after"]) == (5, 3)
        assert entry["reason"] == "erratum: test"
        assert entry["tool"] == "opengwasdb splice-release"
        assert manifest["provenance"]["n_analyses"] == 3
    assert release_fingerprint(splice_seed) == spliced["fingerprint_before"]


def test_a_source_from_before_y_mt_and_the_collision_record_splices_and_proves(
    splice_seed: Path, tmp_path: Path,
) -> None:
    """A 0.3.0 SOURCE built before Y and MT Clumps (#519) and so before the collision
    record (#522): the drop and its `--prove-only` accept its Clumps, keep its counts, and
    keep it 0.3.0 with no collision record."""
    from opengwasdb.store.collisions import COLLISION_FILENAMES, COLLISIONS

    source = copied(splice_seed, tmp_path / "legacy")
    path = source / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["provenance"]["build_inputs"][COLLISIONS]
    manifest["format_version"] = "0.3.0"
    path.write_text(json.dumps(manifest))
    for name in COLLISION_FILENAMES:
        (source / name).unlink(missing_ok=True)
    _omit_empty_haploid_maps(source)

    destination = tmp_path / "drop"
    with answer_proof_stood_down():  # `--prove-only` below runs it in full
        run = CliRunner().invoke(app, _command(source, destination))
    assert run.exit_code == 0, run.output
    assert json.loads(run.stdout)["validate"]["ok"]
    for name in ("manifest.json", "dense/manifest.json"):
        held = json.loads((destination / name).read_text())
        assert held["format_version"] == "0.3.0"
        assert COLLISIONS not in held["provenance"].get("build_inputs", {})
    assert not any((destination / name).exists() for name in COLLISION_FILENAMES)
    counts = _rows(destination)["b"]
    assert counts["n_loci_5e8"] == _rows(source)["b"]["n_loci_5e8"] != "0"

    _omit_empty_haploid_maps(destination)
    proof = CliRunner().invoke(app, _command(source, destination, "--prove-only"))
    assert proof.exit_code == 0, proof.output
    assert json.loads(proof.stdout)["validate"]["ok"]


def _omit_empty_haploid_maps(store: Path) -> None:
    for component in ("data.zarr", "dense/data.zarr"):
        path = store / component / "top_hits/p_5e_08/clumps/default"
        attrs = zarr.open_group(str(path), mode="r+").attrs
        clumps = dict(attrs["clumps"])
        assert clumps.pop("ld_stores_y") == {}
        assert clumps.pop("ld_stores_mt") == {}
        attrs["clumps"] = clumps


def test_a_drop_records_no_attestation_it_did_not_use(spliced: dict[str, Any]) -> None:
    """A drop builds nothing against SOURCE's Variant Reference, so it uses none of the
    `--source-record` it was handed, and its lineage records none (ADR 0112 §9, §12)."""
    for name in ("manifest.json", "dense/manifest.json"):
        manifest = json.loads((spliced["path"] / name).read_text())
        assert manifest["provenance"]["lineage"][-1]["source_record"] is None


# ── seam 7: what the registry reads ───────────────────────────────────────────


def test_the_command_prints_one_json_object_and_logs_to_stderr(spliced: dict[str, Any]) -> None:
    """stdout is exactly the report, which the fixture parsed whole; the phases' progress
    is on stderr."""
    assert spliced["stdout"].count("\n") == 1 and spliced["stdout"].startswith("{")
    for phase in PHASES:
        assert f"{phase}:" in spliced["stderr"], phase
    phases = spliced["report"]["phases"]
    assert [phase["name"] for phase in phases] == PHASES
    assert all(phase["work"] and phase["seconds"] >= 0 for phase in phases)


def test_the_report_carries_the_verdict_and_the_post_step_counts(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    """Every count is the source's less the dropped Analyses', read from the source."""
    report = spliced["report"]
    manifest = json.loads((spliced["path"] / "manifest.json").read_text())
    assert report["release_id"] == manifest["release_id"]
    assert report["source_release_id"] == "splice-rel"
    assert report["dropped"] == DROPPED and report["added"] == [] and report["replaced"] == []
    assert (report["n_analyses_before"], report["n_analyses_after"]) == (5, 3)
    assert report["validate"]["ok"] is True
    assert set(report["validate"]) >= {"ok", "errors", "warnings", "findings"}
    every = {aid: len(_by_alid(splice_seed, aid)) for aid in "abcde"}
    source = _rows(splice_seed)
    counts = report["post_steps"]
    assert counts["n_associations"] == sum(every.values()) - every["a"] - every["e"]
    assert counts["n_top_hits"] == sum(int(source[aid]["n_hits_5e8"]) for aid in KEPT)
    # `b` is the one kept Analysis the EUR LD Store clumps.
    assert counts["n_loci_5e8"] == int(source["b"]["n_loci_5e8"])
    assert counts["n_unclumped_5e8"] == int(source["b"]["n_unclumped_5e8"])
    assert report["source_fingerprint"] == spliced["fingerprint_before"]
    assert report["proof"]["kept_analyses"] == 3
    assert report["proof"]["refused_ids"] == DROPPED
    assert report["proof"]["pruned_variants_absent"] == len(E_ONLY)
    answers = report["proof"]["answer_proof"]
    assert answers["differences"] == 0 and answers["questions"] > 100
    assert answers["pruned_alids_asked"] == len(E_ONLY)
    assert report["elapsed_s"] > 0


def test_info_prints_provenance_n_analyses_and_the_fingerprint(spliced: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["info", str(spliced["path"]), "--format", "json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["n_analyses"] == 3
    assert payload["provenance"]["lineage"][-1]["source_release_id"] == "splice-rel"
    assert "fingerprint" not in payload
    result = CliRunner().invoke(
        app, ["info", str(spliced["path"]), "--format", "json", "--fingerprint"]
    )
    assert json.loads(result.stdout)["fingerprint"] == release_fingerprint(spliced["path"])


def test_the_command_refuses_by_name(splice_seed: Path, tmp_path: Path) -> None:
    refused = CliRunner().invoke(
        app, ["splice-release", str(splice_seed), str(tmp_path / "out"), "--drop", "zz"])
    assert refused.exit_code == 1
    assert "does not hold" in refused.stderr and refused.stdout == ""


def test_an_unknown_subset_policy_is_refused_naming_the_subset(
    splice_seed: Path, tmp_path: Path
) -> None:
    args = _command(splice_seed, tmp_path / "out", "--plan")
    at = args.index("--indexed-subset") + 1
    args[at] = args[at].replace(",skip", ",sometimes")
    refused = CliRunner().invoke(app, args)
    assert refused.exit_code == 1
    assert f"--indexed-subset {SUBSET}" in refused.stderr and "sometimes" in refused.stderr


# ── --plan: every refusal, the maps and the work, nothing written ─────────────


def test_plan_prints_the_maps_and_the_work_and_writes_nothing(
    splice_seed: Path, tmp_path: Path
) -> None:
    result = CliRunner().invoke(app, _command(splice_seed, tmp_path / "out", "--plan"))
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan["analysis_map"] == {"a": None, "b": 0, "c": 1, "d": 2, "e": None}
    assert sorted(plan["variants_removed"]) == sorted(row.alid for row in E_ONLY)
    n_variants = json.loads(
        (splice_seed / "manifest.json").read_text())["provenance"]["n_variants"]
    assert plan["shared_map"] == {
        "n_before": n_variants, "n_after": n_variants - len(E_ONLY), "n_removed": len(E_ONLY),
        "n_added": 0,
    }
    assert [phase["name"] for phase in plan["phases"]] == PHASES
    assert all(phase["work"] for phase in plan["phases"])
    assert plan["source_fingerprint"] == release_fingerprint(splice_seed)
    assert not (tmp_path / "out").exists()


def test_plan_refuses_an_existing_destination(splice_seed: Path, tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    result = CliRunner().invoke(app, _command(splice_seed, tmp_path / "out", "--plan"))
    assert result.exit_code == 1
    assert "already exists" in result.stderr


def test_plan_refuses_a_rho_matrix_it_cannot_carry(splice_seed: Path, tmp_path: Path) -> None:
    copy = copied(splice_seed, tmp_path)
    _rho_attrs(copy)["grid_n"] = 7
    result = CliRunner().invoke(app, _command(copy, tmp_path / "out", "--plan"))
    assert result.exit_code == 1
    assert "grid_n 7" in result.stderr


# ── the proof refuses what it should ──────────────────────────────────────────


def _without_the_answer_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand the answer proof down where the cell proof is what a test proves: it is proven
    on the module's splice and by its own mutations, and costs seconds a run."""
    from opengwasdb.splice import proof as splice_proof

    monkeypatch.setattr(splice_proof, "_answer_proof", lambda *_args: ({}, []))


def test_the_proof_refuses_broken_surgery_and_publishes_nothing(
    splice_seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Dense exception table re-keyed with the wrong values, and the Overflow baseline
    left on the old axis: the proof names both, and the staging directory goes."""
    from opengwasdb.splice import dense as splice_dense
    from opengwasdb.splice import release as splice

    real = splice_dense.rekey_run

    def doubled(*args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        keys, values = real(*args, **kwargs)
        return keys, values * 2

    def unmoved(values: np.ndarray, old_to_new: np.ndarray, n_after: int,
                fill: Any = np.nan) -> np.ndarray:
        return values[:n_after].copy()

    monkeypatch.setattr(splice_dense, "rekey_run", doubled)
    monkeypatch.setattr(splice, "scatter_onto_axis", unmoved)
    _without_the_answer_proof(monkeypatch)
    with pytest.raises(SpliceProofError) as refused:
        splice_release(splice_seed, tmp_path / "out", drop=DROPPED, ld_stores=EUR,
                       indexed_subsets=_subsets(splice_seed))
    differences = refused.value.differences
    assert any(d.startswith("Dense") for d in differences), differences
    assert any(d.startswith("Overflow eaf") for d in differences), differences
    assert not (tmp_path / "out").exists()


def test_the_proof_compares_panel_eaf_where_no_eaf_plane_is_stored(
    splice_seed: Path, spliced: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A component with no `eaf` plane still answers an imputed cell with the panel's EAF
    (`eaf_reference`), so the cell proof compares it there too (ADR 0112 §8b)."""
    _without_the_answer_proof(monkeypatch)
    source = copied(splice_seed, tmp_path / "source")
    got = copied(spliced["path"], tmp_path / "got")
    for release in (source, got):
        # As a release none of whose Analyses reported a frequency declares it: no plane,
        # and the panel's `eaf_reference` for the imputed cells (ogquery's #113 case).
        shutil.rmtree(release / "dense" / "data.zarr" / "eaf")
        path = release / "dense" / "manifest.json"
        manifest = json.loads(path.read_text())
        assert manifest["encoding"]["eaf"]["reference"] is True
        manifest["encoding"]["eaf"] = {"kind": "absent", "reference": True}
        path.write_text(json.dumps(manifest))
    imputed = np.asarray(zarr.open_group(str(got / "dense" / "data.zarr"), mode="r")["imputed"])
    row = int(np.flatnonzero(imputed.any(axis=1))[0])
    reference = zarr.open_array(str(got / "dense" / "data.zarr" / "eaf_reference"), mode="r+")
    reference[row] = 0.321 if float(reference[row]) == np.float32(0.123) else 0.123
    plan = plan_splice(source, drop=DROPPED)
    with pytest.raises(SpliceProofError, match="Dense eaf"):
        prove_splice(plan, got, _identity(got))


def _identity(release: Path) -> ReleaseIdentity:
    manifest = json.loads((release / "manifest.json").read_text())
    return ReleaseIdentity(manifest["store_id"], manifest["release_id"])


def _observed_in_b(release: Path) -> np.ndarray:
    """The Dense rows where the kept `b` (the spliced release's column 0) is observed, with
    a z well inside the plane's range."""
    from ogquery.encoding.planes import DenseZPlane

    from opengwasdb.store.open import open_store

    group = zarr.open_group(str(release / "dense" / "data.zarr"), mode="r")
    decoded = DenseZPlane.open(group, open_store(release / "dense").manifest.encoding).band(
        0, group["z"].shape[0])[:, 0]
    imputed = np.asarray(group["imputed"][:, 0])
    observed: np.ndarray = np.isfinite(decoded) & (np.abs(decoded) < 5) & (imputed == 0)
    return observed


def test_the_answer_proof_refuses_one_kept_z_and_one_kept_eaf_code_moved(
    splice_seed: Path, spliced: dict[str, Any], tmp_path: Path
) -> None:
    """One observed `z` of the kept `b` (the spliced release's column 0) moved by one code,
    and at another row one `eaf` code: SOURCE's question set, projected, finds each, with
    no cell proof run (§8b, part 2). A drop re-derives no encoding plan, so every kept
    `eaf` code is carried byte for byte and compared exactly, within any half-step (ADR
    0112 §13)."""
    got = copied(spliced["path"], tmp_path)
    observed = np.flatnonzero(_observed_in_b(got))
    z_row = int(observed[0])
    plane = zarr.open_array(str(got / "dense" / "data.zarr" / "z"), mode="r+")
    plane[z_row, 0] = int(plane[z_row, 0]) + 1
    plane = zarr.open_array(str(got / "dense" / "data.zarr" / "eaf"), mode="r+")
    codes = np.asarray(plane[:, 0]).astype(np.int64)
    eaf_row = int(next(r for r in observed if r != z_row and abs(codes[r]) < 100))
    plane[eaf_row, 0] = codes[eaf_row] + 1
    plan = plan_splice(splice_seed, drop=DROPPED)
    with pytest.raises(SpliceProofError) as refused:
        prove_answers(plan, got, _identity(got))
    differences = refused.value.differences
    for plane_name in ("z", "eaf"):
        assert any(d.startswith("shapes/analysis/b/") and d.endswith(f"/{plane_name}")
                   for d in differences), (plane_name, differences)


def test_prove_only_proves_a_published_splice_and_writes_nothing(
    splice_seed: Path, spliced: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--prove-only` hands the proof (`prove_splice`) and `validate` the release a splice
    already wrote, the plan of SOURCE and the same request, and the identity its manifest
    records, with no surgery, and prints their report. Recording stubs stand in for both:
    the proof itself is proven on the module's splice."""
    from opengwasdb.splice import proof as splice_proof
    from opengwasdb.splice import release as splice

    calls: dict[str, Any] = {}

    def proof(plan: Any, destination: Path, identity: ReleaseIdentity, *,
              n_workers: int, beside: Any) -> dict[str, Any]:
        calls["proof"] = (plan, destination, identity)
        calls["proof_workers"] = n_workers
        beside()  # validate, beside the answer walks
        return {"recorded": "proof"}

    def validated(release: Path, inputs: Any, n_workers: int) -> dict[str, Any]:
        calls["validate"] = (release, inputs.ld_stores, n_workers)
        return {"ok": True}

    monkeypatch.setattr(splice_proof, "prove_splice", proof)
    monkeypatch.setattr(splice, "_validated", validated)
    before = release_fingerprint(spliced["path"])
    result = CliRunner().invoke(
        app, _command(splice_seed, spliced["path"], "--prove-only", "--n-workers", "3"))
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    plan, destination, identity = calls["proof"]
    assert plan.source == splice_seed.resolve() and list(plan.dropped) == DROPPED
    assert destination == spliced["path"].resolve() == calls["validate"][0]
    assert identity == _identity(spliced["path"])
    assert calls["validate"][1:] == (EUR, 3) and calls["proof_workers"] == 3
    assert report["proof"] == {"recorded": "proof"} and report["validate"] == {"ok": True}
    assert report["release_id"] == spliced["report"]["release_id"]
    assert [phase["name"] for phase in report["phases"]] == ["proof", "validate"]
    assert report["phases"][1]["beside"] == "proof"
    assert release_fingerprint(spliced["path"]) == before


def _lost(_item: int) -> int:
    """A pool worker that dies as it works, as one the kernel kills does."""
    os._exit(3)


@pytest.mark.parametrize("failing", [
    "validate", "proof", "both", "a validate worker", "an answer walk's worker"])
def test_prove_only_fails_by_the_name_of_what_failed(
    splice_seed: Path, spliced: dict[str, Any], monkeypatch: pytest.MonkeyPatch, failing: str,
) -> None:
    """`validate` runs beside the proof's answer walks (#599, `_proof_and_verdict`): a
    validate that fails, a proof that finds a difference, or a worker lost in either fails
    `--prove-only`, naming which; and where both fail, each is named, neither hidden by
    the other. The proof's cells and walks are real; validate is stubbed to fail or pass."""
    from opengwasdb.build.ordered_pool import ordered_map
    from opengwasdb.splice import proof as splice_proof
    from opengwasdb.splice import release as splice

    walks = splice_proof._answer_proof

    def answered(*args: Any) -> tuple[dict[str, Any], list[str]]:
        if failing == "an answer walk's worker":
            list(ordered_map(_lost, range(2), 2))
        counts, differences = walks(*args)
        if failing in ("proof", "both"):
            differences = [*differences, "a difference planted"]
        return counts, differences

    def validated(release: Path, _inputs: Any, _n_workers: int) -> dict[str, Any]:
        if failing == "a validate worker":
            list(ordered_map(_lost, range(2), 2))
        if failing in ("validate", "both"):
            raise SpliceError(f"{release} has 1 validation error(s)")
        return {"ok": True}

    monkeypatch.setattr(splice_proof, "_answer_proof", answered)
    monkeypatch.setattr(splice, "_validated", validated)
    before = release_fingerprint(spliced["path"])
    result = CliRunner().invoke(
        app, _command(splice_seed, spliced["path"], "--prove-only", "--n-workers", "2"))
    assert result.exit_code != 0, result.output
    if failing.endswith("worker"):
        from concurrent.futures.process import BrokenProcessPool

        assert isinstance(result.exception, BrokenProcessPool), result.exception
        named = "validate" if failing == "a validate worker" else "answer walks"
        assert any(named in note for note in result.exception.__notes__), (
            result.exception.__notes__)
    else:
        assert result.exit_code == 1, result.output
        assert ("differs: a difference planted" in result.stderr) == (failing != "validate")
        assert ("1 validation error(s)" in result.stderr) == (failing != "proof"), (
            result.stderr)
        if failing == "both":
            assert "validate failed too" in result.stderr, result.stderr
    assert release_fingerprint(spliced["path"]) == before


def test_prove_only_refuses_a_destination_missing_source_clumps(
    splice_seed: Path, spliced: dict[str, Any], tmp_path: Path,
) -> None:
    from opengwasdb.model.analyses import write_analyses

    destination = copied(spliced["path"], tmp_path)
    for component in (destination, destination / "dense"):
        manifest_path = component / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest.pop("clumps")
        manifest_path.write_text(json.dumps(manifest))
        tier = zarr.open_group(str(component / "data.zarr/top_hits/p_5e_08"), mode="r+")
        del tier["clumps"]
    analyses = destination / "analyses.tsv"
    table = read_analyses(analyses)
    counts = {"n_loci_5e8", "n_unclumped_5e8"}
    assert counts <= set(table.fieldnames)
    kept_columns = [name for name in table.fieldnames if name not in counts]
    retained = [{name: row[name] for name in kept_columns} for row in table.rows]
    write_analyses(analyses, AnalysesTable(fieldnames=kept_columns, rows=retained))
    before = release_fingerprint(destination)

    refused = CliRunner().invoke(app, _command(splice_seed, destination, "--prove-only"))

    assert refused.exit_code == 1, refused.output
    assert "SOURCE carries Clumps" in refused.stderr
    assert release_fingerprint(destination) == before


def test_prove_only_refuses_a_release_spliced_by_another_request(
    splice_seed: Path, spliced: dict[str, Any]
) -> None:
    args = _command(splice_seed, spliced["path"], "--prove-only")
    args[args.index("a,e")] = "a"
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "lineage" in result.stderr and "dropped" in result.stderr


def _rewrite_axis(release: Path, edit: Any) -> None:
    """Rewrite `release`'s shared axis through `edit`, which takes its variants (as
    `CanonicalVariant`s, in row order) and returns the new list; names are carried for the
    variants kept. Nothing else is rebuilt."""
    from opengwasdb.store.open import open_store
    from opengwasdb.variants.axis import write_variant_axis
    from opengwasdb.variants.normalise import CanonicalVariant

    axis = open_store(release).variant_axis(aliases=False)
    try:
        records = list(axis.records())
    finally:
        axis.close()
    variants = edit([CanonicalVariant(r.chromosome, r.position, r.effect_allele, r.other_allele)
                     for r in records])
    named = {r.alid: r for r in records}
    rsids = {alid: r.rsid for alid, r in named.items() if r.rsid}
    write_variant_axis(release, variants, rsids, [
        named[v.alid].source_alid if v.alid in named else None for v in variants
    ])


def _moved_on(variant: Any, by: int) -> Any:
    from opengwasdb.variants.normalise import CanonicalVariant

    return CanonicalVariant(variant.chromosome, variant.position + by, "A", "G")


def test_the_answer_proof_refuses_an_extra_alid_on_the_spliced_axis(
    splice_seed: Path, spliced: dict[str, Any], tmp_path: Path
) -> None:
    """The projection keeps only SOURCE's keys, so an ALID the spliced axis holds and no
    association names would pass unseen: the axis is held to SOURCE's under `shared_map`
    first, length and every ALID (ADR 0112 §2). Its `by_variant` is left as it was, so a
    reader of the release would refuse it on open: the axis check names it first."""
    got = copied(spliced["path"], tmp_path)
    _rewrite_axis(got, lambda variants: [*variants, _moved_on(variants[-1], 1_000)])
    plan = plan_splice(splice_seed, drop=DROPPED)
    with pytest.raises(SpliceProofError, match="shared axis") as refused:
        prove_answers(plan, got, _identity(got))
    n = plan.shared_map.n_after
    assert refused.value.differences == [refused.value.differences[0]]
    assert f"row {n}" in refused.value.differences[0], refused.value.differences


def test_the_answer_proof_refuses_a_same_length_alid_substitution(
    splice_seed: Path, spliced: dict[str, Any], tmp_path: Path
) -> None:
    """One ALID changed, the length kept: refused there, naming the row, with nothing
    projected after it."""
    got = copied(spliced["path"], tmp_path)
    _rewrite_axis(got, lambda variants: [*variants[:-1], _moved_on(variants[-1], 1_000)])
    plan = plan_splice(splice_seed, drop=DROPPED)
    with pytest.raises(SpliceProofError) as refused:
        prove_answers(plan, got, _identity(got))
    (difference,) = refused.value.differences
    assert difference.startswith(f"shared axis: row {plan.shared_map.n_after - 1}"), difference


def test_an_axis_mismatch_opens_the_spliced_release_for_no_query(
    splice_seed: Path, spliced: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The axis check gates the whole proof: on a mismatch neither the dropped-id probe
    nor the projector runs (recording stubs), in `prove_splice` as `--prove-only` runs it."""
    from opengwasdb.splice import proof as splice_proof
    from opengwasdb.store import query_digests

    called: list[str] = []
    for module, name in ((splice_proof, "_refused_analysis_ids"),
                         (splice_proof, "_present_alids"),
                         (query_digests, "projected_arrays")):
        monkeypatch.setattr(
            module, name, lambda *_a, _name=name, **_k: called.append(_name)
        )
    got = copied(spliced["path"], tmp_path)
    _rewrite_axis(got, lambda variants: [*variants[:-1], _moved_on(variants[-1], 1_000)])
    plan = plan_splice(splice_seed, drop=DROPPED)
    with pytest.raises(SpliceProofError, match="shared axis"):
        prove_splice(plan, got, _identity(got))
    assert called == []


def test_a_missing_alid_on_both_sides_is_a_difference() -> None:
    """Two rows that name no ALID do not agree: a missing ALID, on either side, differs
    (`ogquery.hybrid.misnamed_panel_rows`'s rule)."""
    from opengwasdb.splice.proof import _first_misnamed

    kept = np.array([0, 2, 3])
    assert _first_misnamed(kept, ["a", "c", "d"], ["a", "c", "d"]) is None
    assert _first_misnamed(kept, ["a", None, "d"], ["a", None, "d"]) == 1
    assert _first_misnamed(kept, ["a", "c", None], ["a", "c", "d"]) == 2
    assert _first_misnamed(kept, ["a", "x", "d"], ["a", "c", "d"]) == 1


def test_the_pruned_probes_span_every_pruned_alid() -> None:
    """Of 39 pruned ALIDs, the 20 asked span them all, both ends included (§8b)."""
    from types import SimpleNamespace

    from opengwasdb.splice.proof import _pruned_spread

    alids = tuple(f"1:{i}:A:C" for i in range(39))
    spread = _pruned_spread(SimpleNamespace(removed_alids=alids))
    assert len(spread) == 20 and spread[0] == alids[0] and spread[-1] == alids[-1]
    assert [alids.index(a) for a in spread] == sorted({alids.index(a) for a in spread})


def test_prove_only_refuses_a_reason(splice_seed: Path, spliced: dict[str, Any]) -> None:
    """A proof records nothing, so a `--reason` for it would be dropped: it is refused."""
    result = CliRunner().invoke(
        app, _command(splice_seed, spliced["path"], "--prove-only", "--reason", "rerun"))
    assert result.exit_code == 2
    plain = normalize_cli_output(result.output)
    assert "--reason 'rerun': --prove-only writes nothing" in plain


def test_prove_only_refuses_a_source_record(
    splice_seed: Path, spliced: dict[str, Any], tmp_path: Path
) -> None:
    """A proof uses no attestation and records none, so `--source-record` is refused with
    `--prove-only`; an ordinary drop still accepts it unused (ADR 0112 §12)."""
    record = tmp_path / "source-record.json"
    record.write_text(json.dumps({"attested_by": "test"}))
    result = CliRunner().invoke(app, _command(
        splice_seed, spliced["path"], "--prove-only", "--source-record", str(record)))
    assert result.exit_code == 2
    plain = normalize_cli_output(result.output)
    assert "--source-record" in plain
    assert "--prove-only uses no attestation and records none" in plain


def test_a_drop_leaves_the_dispute_count_unknown(
    spliced: dict[str, Any], splice_seed: Path
) -> None:
    """`rsid_disputes.n_keys` counts a build's disputed keys; after a splice that changes
    membership it is null, unknown, never SOURCE's count carried; the record is restated,
    its variants and `kept_unknown` SOURCE's (spec §2c, #522)."""
    def disputes(release: Path) -> dict[str, Any]:
        manifest = json.loads((release / "manifest.json").read_text())
        found: dict[str, Any] = manifest["provenance"]["build_inputs"]["rsid_disputes"]
        return found

    assert disputes(splice_seed)["n_keys"] == 0
    assert disputes(spliced["path"]) == {
        "n_keys": None, "alids": disputes(splice_seed)["alids"], "kept_unknown": False}
