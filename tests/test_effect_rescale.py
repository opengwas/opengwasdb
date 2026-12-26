"""`rescale-effects` puts a wrongly scaled Analysis on its true scale as a rebuild would,
wherever the release stores its SE, and changes nothing else (ADR 0122, spec §21.4,
opengwasdb-stores#643).

The release is `splice_releases`' completed Hybrid with every post step and SEs that vary:
a Dense Component and an Overflow, each with Top-Hit tiers, the Overflow by variant, and an
Indexed Variant Subset. Its `analyses.tsv` is then given the mistakes the command corrects:

- `a` is labelled SD Units and divided by 4 (`undo_sd`);
- `b`, which holds the imputed cells, is labelled log odds and is linear on 0/1;
- `d` is labelled SD Units, was divided by 0.4, and is linear on 0/1;
- `c` is labelled log odds and arrived standardised (`label_only`);
- `e` is right, and is not named.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from clump_stores import Row
from splice_add_cases import _subsets as subset_inputs
from splice_releases import (
    SUBSET,
    answer_proof_stood_down,
    build_published,
    copied,
    varied_se,
)
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.layouts.hybrid.splice_add import (
    DENSE_MANIFEST,
    INCREMENT,
    ROOT_MANIFEST,
)
from opengwasdb.model.analyses import write_analysis_columns
from opengwasdb.query import query_store
from opengwasdb.store import effect_rescale, swap
from opengwasdb.store.effect_rescale import (
    OPERATION,
    TABLE_COLUMNS,
    EffectRescaleRefusal,
    rescale_effects,
    se_arrays,
)
from opengwasdb.store.swap import ReleaseSwap
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.validation.validate import validate_store

IDS = ["a", "b", "c", "d", "e"]

#: The factor each correction applies, worked by hand from the metadata below.
FACTORS = {
    "a": 4.0,  # its original_sd
    "b": 1 / (0.1 * 0.9),  # 100 cases, 900 controls
    "c": 1.0,
    "d": 0.4 / (0.2 * 0.8),  # its original_sd undone, 200 cases, 800 controls
    "e": 1.0,
}

MISTAKES = {
    "a": {"stored_effect_scale": "sd", "original_effect_scale": "sd",
          "original_sd_method": "source_provided", "original_sd": "4", "sample_size_kind": "total"},
    "b": {"stored_effect_scale": "log_or", "original_effect_scale": "log_or",
          "original_sd_method": "binary_trait", "sample_size_kind": "case_control",
          "n_cases": "100", "n_controls": "900"},
    "c": {"stored_effect_scale": "log_or", "original_effect_scale": "log_or",
          "original_sd_method": "binary_trait", "sample_size_kind": "case_control",
          "n_cases": "300", "n_controls": "700"},
    "d": {"stored_effect_scale": "sd", "original_effect_scale": "sd",
          "original_sd_method": "estimated_from_source_maf", "original_sd": "0.4",
          "original_sd_dispersion": "0.01", "sample_size_kind": "total"},
}  # fmt: skip

TABLE = [
    ("a", "undo_sd", "log_or", "250", "750", "PMID 1", "logistic regression"),
    ("b", "linear_0_1", "log_or", "", "", "PMID 2", "BOLT-LMM on 0/1"),
    ("c", "label_only", "sd", "", "", "PMID 3", "standardised at source"),
    ("d", "linear_0_1", "log_or", "200", "800", "PMID 4", "linear regression on 0/1"),
]


def noisy_se(analysis_id: str, eaf: float, row: Row) -> float:
    """An SE its EAF does not predict, over a 200-fold range, so every plane keeps `float16`
    as OGS-00011's do: a residual plane is refused, and has its own test."""
    spread = ((row.pos * 7919 + ord(analysis_id)) % 1009) / 1008.0
    return round(0.02 * 200.0**spread, 6)


@pytest.fixture(scope="module")
def mistaken(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("mistaken")
    release = build_published(root, se=noisy_se)
    table = release / "analyses.tsv"
    rows = read_analyses(table).rows
    write_analysis_columns(table, {
        column: [MISTAKES.get(row["analysis_id"], {}).get(column, row.get(column, ""))
                 for row in rows]
        for column in effect_rescale.SCALE_COLUMNS
    })
    return release


def write_table(path: Path, rows: list[tuple[str, ...]]) -> Path:
    path.write_text("\n".join("\t".join(line) for line in [TABLE_COLUMNS, *rows]) + "\n")
    return path


@pytest.fixture(scope="module")
def corrected(mistaken: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("corrected")
    table = write_table(root / "table.tsv", TABLE)
    result = CliRunner().invoke(app, [
        OPERATION, str(mistaken), str(table), "--into", str(root / "fixed"), "--n-workers", "2",
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    return {"path": root / "fixed", "report": json.loads(result.stdout), "table": table}


def _rows(release: Path) -> dict[str, dict[str, str]]:
    return {row["analysis_id"]: row for row in read_analyses(release / "analyses.tsv").rows}


def _manifest(release: Path, name: str = ROOT_MANIFEST) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((release / name).read_text())
    return loaded


def _named(release: Path, array: effect_rescale.SeArray) -> np.ndarray:
    """The `analysis_index` of each element of an SE array, broadcast to its shape."""
    group = zarr.open_group(release / array.group, mode="r")
    parent = array.path.rpartition("/")[0]
    if array.layout == "grid":
        return np.broadcast_to(np.arange(array.shape[1]), array.shape)
    if array.layout == "rows":
        return np.broadcast_to(np.arange(array.shape[0])[:, None], array.shape)
    if array.layout == "segments":
        offsets = np.asarray(group[f"{parent}/offsets"][:]).astype(int)
        return np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    return np.asarray(group[f"{parent}/analysis_index"][:])


def _values(release: Path, array: effect_rescale.SeArray) -> np.ndarray:
    return np.asarray(zarr.open_group(release / array.group, mode="r")[array.path][:])


def test_the_fixture_stores_se_every_way_and_imputes(mistaken: Path) -> None:
    arrays = se_arrays(mistaken)
    assert {a.layout.value for a in arrays} == {"grid", "rows", "segments", "listed"}
    assert len(arrays) == 10
    for array in arrays:
        held = _named(mistaken, array)[np.isfinite(_values(mistaken, array))]
        assert {0, 1, 3} <= set(held.tolist()), f"{array.path} holds no cell of a rescaled Analysis"
        assert len(np.unique(_values(mistaken, array))) > 20
    assert int(_rows(mistaken)["b"]["completion_n_imputed_total"]) > 0


def test_every_copy_of_every_se_is_the_stored_one_times_its_factor(
    mistaken: Path, corrected: dict[str, Any]
) -> None:
    by_index = np.array([FACTORS[aid] for aid in IDS])
    for array in se_arrays(mistaken):
        old, new = _values(mistaken, array), _values(corrected["path"], array)
        factor = by_index[_named(mistaken, array)]
        expected = (old.astype(np.float64) * factor).astype(np.float16).astype(old.dtype)
        np.testing.assert_array_equal(new, np.where(factor == 1, old, expected), err_msg=array.path)


@pytest.mark.parametrize("analysis_id", IDS)
def test_the_reader_answers_with_the_corrected_effect_and_the_same_everything_else(
    mistaken: Path, corrected: dict[str, Any], analysis_id: str
) -> None:
    def answers(release: Path) -> list[Any]:
        query = query_store(release)
        try:
            return [query.analysis(analysis_id),
                    query.analysis(analysis_id, indexed_subset=SUBSET),
                    query.top_hits(analysis_id=analysis_id, threshold=5e-4)]
        finally:
            query.close()

    for old, new in zip(answers(mistaken), answers(corrected["path"]), strict=True):
        for name in ("variant_index", "z", "eaf"):
            np.testing.assert_array_equal(np.asarray(_get(new, name)), np.asarray(_get(old, name)))
        se, was = np.asarray(_get(new, "se"), float), np.asarray(_get(old, "se"), float)
        assert len(was)
        np.testing.assert_allclose(se, was * FACTORS[analysis_id], rtol=2**-11)


def _get(answer: Any, name: str) -> Any:
    try:
        return answer[name]
    except (TypeError, KeyError):
        return getattr(answer, name)


def test_the_metadata_says_what_a_build_on_the_true_scale_would(
    mistaken: Path, corrected: dict[str, Any]
) -> None:
    rows, was = _rows(corrected["path"]), _rows(mistaken)
    log_odds = {"stored_effect_scale": "log_or", "original_effect_scale": "log_or",
                "original_sd": "", "original_sd_dispersion": "",
                "original_sd_method": "binary_trait", "sample_size_kind": "case_control"}
    expected = {
        "a": {**log_odds, "n_cases": "250", "n_controls": "750"},
        "b": {**log_odds, "n_cases": "100", "n_controls": "900"},
        "c": {"stored_effect_scale": "sd", "original_effect_scale": "sd", "original_sd": "",
              "original_sd_method": "declared_standardised"},
        "d": {**log_odds, "n_cases": "200", "n_controls": "800"},
        "e": {},
    }  # fmt: skip
    for aid, columns in expected.items():
        assert rows[aid] == {**was[aid], **columns}


def test_the_release_validates_and_says_how_it_came_to_be(
    mistaken: Path, corrected: dict[str, Any]
) -> None:
    release = corrected["path"]
    assert validate_store(release).ok
    manifest, source = _manifest(release), _manifest(mistaken)
    assert manifest["release_id"] != source["release_id"]
    assert _manifest(release, DENSE_MANIFEST)["release_id"] == manifest["release_id"]
    for name in (ROOT_MANIFEST, DENSE_MANIFEST):
        entry = _manifest(release, name)["provenance"]["lineage"][-1]
        assert entry["source_release_id"] == source["release_id"]
        assert entry["tool"] == "opengwasdb rescale-effects"
    record = manifest["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    lines = {line["analysis_id"]: line for line in record["analyses"]}
    assert {aid: line["factor"] for aid, line in lines.items()} == pytest.approx(
        {aid: FACTORS[aid] for aid in "abcd"})
    assert lines["a"]["from"]["original_sd"] == "4"
    assert lines["a"]["source"] == "PMID 1"
    assert "effect_rescale" not in _manifest(release, DENSE_MANIFEST)["provenance"]


def test_each_se_array_is_read_once_and_only_where_a_rescaled_analysis_is(
    mistaken: Path, corrected: dict[str, Any]
) -> None:
    """A subset is stored an Analysis a shard, so `c` (factor 1) and `e` are never read."""
    once = 0
    for array in se_arrays(mistaken):
        held = _values(mistaken, array)
        once += held.nbytes * 3 // 5 if array.layout == "rows" else held.nbytes
    assert corrected["report"]["bytes_read"] == once


def test_only_the_se_arrays_and_the_metadata_are_written(
    mistaken: Path, corrected: dict[str, Any]
) -> None:
    def files(release: Path) -> dict[str, bytes]:
        return {p.relative_to(release).as_posix(): p.read_bytes()
                for p in release.rglob("*") if p.is_file()}

    old, new = files(mistaken), files(corrected["path"])
    assert set(old) == set(new)
    changed = {name for name in old if old[name] != new[name]}
    assert {name for name in changed if "/c/" not in name} == {
        ROOT_MANIFEST, DENSE_MANIFEST, "analyses.tsv", "overview.html",
        f"dense/data.zarr/indexed_subsets/{SUBSET}/zarr.json"}
    assert {name.rpartition("/c/")[0].rpartition("/")[2] for name in changed if "/c/" in name} == {
        "se"}


def test_an_analysis_is_rescaled_once(corrected: dict[str, Any], tmp_path: Path) -> None:
    """`b` is log odds before and after: only the record says its factor was applied."""
    table = write_table(tmp_path / "again.tsv", [TABLE[1]])
    with pytest.raises(EffectRescaleRefusal, match="'b' was rescaled already"):
        rescale_effects(corrected["path"], table, into=tmp_path / "twice")


@pytest.mark.parametrize("row, message", [
    (("zz", "label_only", "sd", "", "", "s", "r"), "not in the release"),
    (("a", "times_four", "log_or", "1", "1", "s", "r"), "is none of"),
    (("a", "undo_sd", "odds", "1", "1", "s", "r"), "is not a scale"),
    (("a", "undo_sd", "log_or", "", "", "s", "r"), "needs a positive whole n_cases"),
    (("a", "undo_sd", "log_or", "0", "5", "s", "r"), "needs a positive whole n_cases"),
    (("a", "undo_sd", "sd", "", "", "s", "r"), "undo_sd gives log odds or a log hazard"),
    (("a", "undo_sd", "log_or", "1", "1", "", "r"), "states its source and its reason"),
    (("b", "undo_sd", "log_or", "", "", "s", "r"), "divided nothing"),
    (("e", "linear_0_1", "log_or", "1", "1", "s", "r"), "not on its outcome's 0/1 scale"),
    (("b", "linear_0_1", "log_hazard", "", "", "s", "r"), "gives log odds only"),
    (("b", "label_only", "log_or", "", "", "s", "r"), "nothing to correct"),
])  # fmt: skip
def test_a_row_the_release_contradicts_is_refused_by_name(
    mistaken: Path, tmp_path: Path, row: tuple[str, ...], message: str
) -> None:
    table = write_table(tmp_path / "bad.tsv", [row])
    with pytest.raises(EffectRescaleRefusal, match=message):
        rescale_effects(mistaken, table, into=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_malformed_table_is_refused(mistaken: Path, tmp_path: Path) -> None:
    path = tmp_path / "t.tsv"
    path.write_text("analysis_id\tfactor\na\t4\n")
    with pytest.raises(EffectRescaleRefusal, match="its columns are not"):
        rescale_effects(mistaken, path, plan_only=True)
    with pytest.raises(EffectRescaleRefusal, match="names a more than once"):
        rescale_effects(mistaken, write_table(path, [TABLE[0], TABLE[0]]), plan_only=True)
    with pytest.raises(EffectRescaleRefusal, match="names no Analysis"):
        rescale_effects(mistaken, write_table(path, []), plan_only=True)


def test_a_plan_writes_nothing(mistaken: Path, corrected: dict[str, Any]) -> None:
    beside = sorted(mistaken.parent.iterdir())
    run = rescale_effects(mistaken, corrected["table"], plan_only=True)
    assert {a.analysis_id: a.factor for a in run.analyses} == pytest.approx(
        {aid: FACTORS[aid] for aid in "abcd"})
    assert sorted(mistaken.parent.iterdir()) == beside


def test_a_residual_se_plane_is_refused(tmp_path: Path) -> None:
    """Its codes are not SEs: multiplying them would be a silent wrong answer."""
    release = build_published(tmp_path, se=varied_se, residual=True)
    assert _manifest(release)["encoding"]["se"]["kind"] == "int8_residual"
    table = write_table(tmp_path / "t.tsv", [("e", "label_only", "log_or", "1", "1", "s", "r")])
    with pytest.raises(EffectRescaleRefusal, match="cannot rescale in place"):
        rescale_effects(release, table, plan_only=True)


@pytest.mark.parametrize("stored, factor, bad", [
    (1.0, 4.0, False), (60_000.0, 2.0, True), (1e-4, 0.5, True), (1e-7, 0.1, True),
    (0.0, 4.0, False), (float("nan"), 4.0, False),
])  # fmt: skip
def test_an_se_the_plane_cannot_hold_is_found(stored: float, factor: float, bad: bool) -> None:
    half = np.dtype(np.float16)
    _new, lost = effect_rescale.rescaled(np.array([stored], half), factor, half)
    assert lost.tolist() == [bad]


def test_a_tier_se_off_the_planes_values_is_found() -> None:
    _new, lost = effect_rescale.rescaled(
        np.array([0.1], np.float32), 4.0, np.dtype(np.float16))
    assert lost.tolist() == [True]


def test_an_overflowing_rescale_leaves_the_release_as_it_was(
    mistaken: Path, tmp_path: Path
) -> None:
    release = copied(mistaken, tmp_path)
    table = release / "analyses.tsv"
    rows = read_analyses(table).rows
    write_analysis_columns(table, {"original_sd": [
        "1e9" if row["analysis_id"] == "a" else row["original_sd"] for row in rows]})
    before = _manifest(release)
    where = r"1 Analysis.*: a \(.*in data.zarr/ragged/se.*in dense/data.zarr/se"
    with pytest.raises(EffectRescaleRefusal, match=where):
        rescale_effects(release, write_table(tmp_path / "t.tsv", [TABLE[0]]))
    assert _manifest(release) == before
    assert not ReleaseSwap(release, OPERATION).staged.exists()


def test_in_place_swaps_the_corrected_copy_in(
    mistaken: Path, corrected: dict[str, Any], tmp_path: Path
) -> None:
    release = copied(mistaken, tmp_path)
    run = rescale_effects(release, corrected["table"], n_workers=1)
    assert _manifest(release)["release_id"] == run.release_id
    assert [p.name for p in tmp_path.iterdir()] == [release.name]
    for array in se_arrays(release):
        np.testing.assert_array_equal(_values(release, array), _values(corrected["path"], array))


def test_a_run_that_dies_mid_swap_is_settled_by_the_next(
    mistaken: Path, corrected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = copied(mistaken, tmp_path)

    def die(swapping: ReleaseSwap) -> None:
        swapping.release.rename(swapping.backup)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(effect_rescale, "swap_release", die)
        with pytest.raises(KeyboardInterrupt):
            rescale_effects(release, corrected["table"])
    assert not release.exists()
    run = rescale_effects(release, corrected["table"])
    assert "restored" in str(run.recovered)
    assert _manifest(release)["release_id"] == run.release_id
    assert swap.recover_interrupted_release_swap(ReleaseSwap(release, OPERATION)) is None


def test_a_leftover_of_another_tool_refuses(
    mistaken: Path, corrected: dict[str, Any], tmp_path: Path
) -> None:
    release = copied(mistaken, tmp_path)
    (tmp_path / f".{release.name}.other.staged").mkdir()
    with pytest.raises(EffectRescaleRefusal, match="does not own"):
        rescale_effects(release, corrected["table"])


def test_a_stray_write_refuses(
    mistaken: Path, corrected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = effect_rescale._stamp

    def stamp_and_stray(source: Path, staged: Path, *rest: Any) -> str:
        (staged / "variants.tsv.gz").write_bytes(b"")
        return real(source, staged, *rest)

    monkeypatch.setattr(effect_rescale, "_stamp", stamp_and_stray)
    with pytest.raises(EffectRescaleRefusal, match="does not write"):
        rescale_effects(mistaken, corrected["table"], into=tmp_path / "out")
    assert not (tmp_path / "out").exists()


# ── the splice that follows ──────────────────────────────────────────────────


def test_a_splice_keeps_the_record_of_the_analyses_it_keeps(
    corrected: dict[str, Any], tmp_path: Path, mistaken: Path
) -> None:
    with answer_proof_stood_down():
        result = CliRunner().invoke(app, [
            "splice-release", str(corrected["path"]), str(tmp_path / "spliced"), "--drop", "a",
            *_splice_inputs(mistaken.parent), "--reason", "test"])  # fmt: skip
    assert result.exit_code == 0, result.output
    record = _manifest(tmp_path / "spliced")["provenance"]["effect_rescale"]
    assert [line["analysis_id"] for line in record["analyses"]] == ["b", "c", "d"]
    assert effect_rescale.record_faults(record) == []


def _splice_inputs(root: Path) -> list[str]:
    from clump_stores import LD_STORE

    return ["--ld-store", f"EUR={LD_STORE}", *subset_inputs(root)]


@pytest.mark.parametrize("where, side, message", [
    (DENSE_MANIFEST, "SOURCE", "written on the root manifest only"),
    (ROOT_MANIFEST, INCREMENT, "built on its true scale"),
])  # fmt: skip
def test_a_splice_refuses_the_record_where_the_command_never_writes_it(
    corrected: dict[str, Any], where: str, side: str, message: str
) -> None:
    from opengwasdb.layouts.hybrid.splice_add import (
        AddRefused,
        ProvenanceManifest,
        ProvenanceSide,
        refuse_unsupported_provenance,
    )

    provenance = {"effect_rescale": _manifest(corrected["path"])["provenance"]["effect_rescale"]}
    with pytest.raises(AddRefused, match=message):
        refuse_unsupported_provenance(
            provenance, ProvenanceSide(side, tuple(IDS), adding=True),
            ProvenanceManifest(where, "0.3.1"),
        )


def test_a_record_the_command_did_not_write_is_faulted(corrected: dict[str, Any]) -> None:
    record = _manifest(corrected["path"])["provenance"]["effect_rescale"]
    line = record["analyses"][0]
    for broken in ({**line, "factor": "4"}, {**line, "factor": -1.0}, {**line, "extra": 1},
                   {**line, "basis": "guess"}, {k: v for k, v in line.items() if k != "source"}):
        assert effect_rescale.record_faults({**record, "analyses": [broken]})
    assert effect_rescale.record_faults({**record, "command": "other"})
