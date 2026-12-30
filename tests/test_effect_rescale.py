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
import math
import os
import shutil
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
)
from typer.testing import CliRunner

from opengwasdb.cli.main import app
from opengwasdb.encoding.codec import SE_FLOAT16_MAX
from opengwasdb.model.analyses import write_analysis_columns
from opengwasdb.query import query_store
from opengwasdb.splice.add import (
    DENSE_MANIFEST,
    INCREMENT,
    ROOT_MANIFEST,
)
from opengwasdb.store import effect_rescale, swap
from opengwasdb.store.effect_rescale import (
    OPERATION,
    RECORD,
    TABLE_COLUMNS,
    UNIT_TABLE_COLUMNS,
    EffectRescaleRefusal,
    rescale_effects,
    se_arrays,
)
from opengwasdb.store.open import open_store
from opengwasdb.store.se_bound import largest_decodable
from opengwasdb.store.swap import ReleaseSwap
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.validation.validate import validate_store
from tests.dbsnp_writer_fixtures import genome as genome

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
    """The table, with a `source_unit` column where a row states one (a `divide_sd` row),
    a `stored_n_evidence` column after it where a row states that (a `correct_sd` row), and
    an `n` column after that where a row types one."""
    widest = max((len(row) for row in rows), default=len(TABLE_COLUMNS))
    columns = (*UNIT_TABLE_COLUMNS, "stored_n_evidence", "n")[:max(widest, len(TABLE_COLUMNS))]
    padded = [(*row, *[""] * (len(columns) - len(row))) for row in rows]
    path.write_text("\n".join("\t".join(line) for line in [columns, *padded]) + "\n")
    return path


def write_named(path: Path, rows: list[dict[str, str]]) -> Path:
    """The table with the columns its rows name, each once, in the order they first appear:
    any of the optional columns, in any order (a table's columns are named, not placed)."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    lines = [columns, *([row.get(column, "") for column in columns] for row in rows)]
    path.write_text("\n".join("\t".join(line) for line in lines) + "\n")
    return path


def named_row(analysis_id: str, basis: str, **columns: str) -> dict[str, str]:
    """A row of the table by its columns' names: the core ones, then any optional one."""
    return {"analysis_id": analysis_id, "basis": basis, "stored_effect_scale": "sd",
            "n_cases": "", "n_controls": "", "source": "PMID 8", "reason": "reviewed",
            **columns}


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
    for old, new in zip(_answers(mistaken, analysis_id), _answers(corrected["path"], analysis_id),
                        strict=True):
        for name in ("variant_index", "z", "eaf"):
            np.testing.assert_array_equal(np.asarray(_get(new, name)), np.asarray(_get(old, name)))
        se, was = np.asarray(_get(new, "se"), float), np.asarray(_get(old, "se"), float)
        assert len(was)
        np.testing.assert_allclose(se, was * FACTORS[analysis_id], rtol=2**-11)


def _answers(release: Path, analysis_id: str) -> list[Any]:
    """What the reader answers of an Analysis: its column, its subset's, its Top Hits."""
    query = query_store(release)
    try:
        return [query.analysis(analysis_id),
                query.analysis(analysis_id, indexed_subset=SUBSET),
                query.top_hits(analysis_id=analysis_id, threshold=5e-4)]
    finally:
        query.close()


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
    (("a", "undo_sd", "sd", "", "", "s", "r"), "undo_sd gives log odds, a log hazard or source"),
    (("a", "undo_sd", "log_or", "1", "1", "", "r"), "states its source and its reason"),
    (("b", "undo_sd", "log_or", "", "", "s", "r"), "divided nothing"),
    (("e", "linear_0_1", "log_or", "1", "1", "s", "r"), "not on its outcome's 0/1 scale"),
    (("b", "linear_0_1", "log_hazard", "", "", "s", "r"), "gives log odds only"),
    (("b", "label_only", "log_or", "", "", "s", "r"), "nothing to correct"),
    # The release holds b's 100 cases in 1,000: a table that restates them otherwise would
    # change its factor (OGS-00009's heart attack, 24%).
    (("b", "linear_0_1", "log_or", "120", "900", "s", "r"),
     "'b': n_cases 120 contradicts the release's 100"),
    (("b", "linear_0_1", "log_or", "100", "880", "s", "r"),
     "'b': n_controls 880 contradicts the release's 900"),
    (("a", "undo_sd", "log_or", "250", "750", "s", "r", "metres"),
     "source_unit is stated for divide_sd or undo_estimate only, not undo_sd"),
    # `undo_estimate` undoes an SD a build estimated, of an Analysis stored per SD: `a`'s 4
    # was the source's own, and `b` is log odds that nothing divided.
    (named_row("a", "undo_estimate", sd_to_undo="4", source_unit="z-scores"),
     "'a': undo_estimate: a 'sd' Analysis with original_sd_method 'source_provided' was not "
     "divided by an estimated SD"),
    (named_row("b", "undo_estimate", sd_to_undo="4", source_unit="z-scores"),
     "'b': undo_estimate: a 'log_or' Analysis"),
    (named_row("d", "undo_estimate", stored_effect_scale="log_or", n_cases="200",
               n_controls="800", sd_to_undo="0.4", source_unit="z-scores"),
     "'d': undo_estimate gives sd only"),
    # `sample_size_only` records a sample size and moves no cell, so it keeps the scale.
    (named_row("a", "sample_size_only"), "'a': sample_size_only needs the sample_size"),
    (named_row("b", "sample_size_only", sample_size="900", sample_size_evidence="900 people"),
     "'b': sample_size_only keeps the scale: its stored_effect_scale is 'log_or', not 'sd'"),
])  # fmt: skip
def test_a_row_the_release_contradicts_is_refused_by_name(
    mistaken: Path, tmp_path: Path, row: tuple[str, ...] | dict[str, str], message: str
) -> None:
    table = (write_named(tmp_path / "bad.tsv", [row]) if isinstance(row, dict)
             else write_table(tmp_path / "bad.tsv", [row]))
    with pytest.raises(EffectRescaleRefusal, match=message):
        rescale_effects(mistaken, table, into=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_malformed_table_is_refused(mistaken: Path, tmp_path: Path) -> None:
    path = tmp_path / "t.tsv"
    path.write_text("analysis_id\tfactor\na\t4\n")
    with pytest.raises(EffectRescaleRefusal, match="its columns are not"):
        rescale_effects(mistaken, path, plan_only=True)
    # The optional columns are named, not placed: any of them, in any order, each once; a
    # column the command does not know, or one named twice, is refused.
    core = "\t".join(TABLE_COLUMNS)
    for header, refused in ((f"{core}\tguess", "guess"), (f"{core}\tsource", "source")):
        path.write_text(f"{header}\n" + "\t".join([*TABLE[0], ""]) + "\n")
        with pytest.raises(EffectRescaleRefusal, match=rf"its columns are not .*: {refused}"):
            rescale_effects(mistaken, path, plan_only=True)
    reordered = write_named(path, [{"stored_n_evidence": "", "source_unit": "", "n": "",
                                    **dict(zip(TABLE_COLUMNS, TABLE[0], strict=True))}])
    (plan,) = rescale_effects(mistaken, reordered, plan_only=True).analyses
    assert plan.factor == FACTORS["a"]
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


def test_an_se_stored_another_way_is_refused(mistaken: Path, tmp_path: Path) -> None:
    """An SE array the command does not know (here an Increment's `se_exact` beside a
    release's plane): left as it was, it would answer on the old scale."""
    release = copied(mistaken, tmp_path)
    group = zarr.open_group(release / "dense" / "data.zarr", mode="a")
    group.create_array("se_exact", shape=(4,), dtype="float32")
    table = write_table(tmp_path / "t.tsv", [TABLE[0]])
    with pytest.raises(EffectRescaleRefusal, match="se_exact, which .* cannot rescale in place"):
        rescale_effects(release, table, plan_only=True)


@pytest.mark.parametrize("stored, factor, bad, held_as", [
    (1.0, 4.0, False, np.float16), (60_000.0, 2.0, True, np.float16),
    (1e-4, 0.5, True, np.float16), (1e-7, 0.1, True, np.float16),
    (0.0, 4.0, False, np.float16), (float("nan"), 4.0, False, np.float16),
    # A residual plane's exception, or a tier beside it, is a `float32`, which holds 375,000;
    # no release holds an SE above 65,504 (spec §15), and validation fails one that does.
    (60_000.0, 6.25, True, np.float32), (10_000.0, 6.25, False, np.float32),
])  # fmt: skip
def test_an_se_the_plane_cannot_hold_is_found(
    stored: float, factor: float, bad: bool, held_as: type
) -> None:
    dtype = np.dtype(held_as)
    _new, lost = effect_rescale.rescaled(np.array([stored], dtype), factor, dtype)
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


def test_an_into_that_dies_before_publishing_is_settled_by_the_next(
    mistaken: Path, corrected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that writes a new release leaves its staged copy alone if it dies before
    publishing it; the next run removes it and starts again, where a swap's recovery, which
    expects an original beside it, would refuse."""
    into = tmp_path / "out"
    with monkeypatch.context() as patch:
        patch.setattr(effect_rescale, "publish_staged", lambda _swap: (_ for _ in ()).throw(
            KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            rescale_effects(mistaken, corrected["table"], into=into)
    staged = ReleaseSwap(into, OPERATION).staged
    assert staged.is_dir() and not into.exists(), "the fixture must leave the stage alone"
    run = rescale_effects(mistaken, corrected["table"], into=into)
    assert "left unpublished" in str(run.recovered) and not staged.exists()
    for array in se_arrays(into):
        np.testing.assert_array_equal(_values(into, array), _values(corrected["path"], array))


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


def test_a_second_run_to_one_destination_is_refused_while_the_first_holds_it(
    mistaken: Path, corrected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two `--into` runs to one destination (the reviewers' race): the second, started as the
    first is about to publish, is refused naming the first and touches neither its stage nor
    its destination; the first publishes its own release, with its record, and its lock goes.
    Before, the second removed the first's stage and published its own copy under the
    first's success."""
    into = tmp_path / "out"
    held = ReleaseSwap(into, OPERATION)
    publish = effect_rescale.publish_staged
    second: list[BaseException] = []
    seen: list[tuple[bool, bool]] = []

    def overlapped(swapping: ReleaseSwap) -> None:
        try:
            rescale_effects(mistaken, corrected["table"], into=into)
        except EffectRescaleRefusal as exc:
            second.append(exc)
        seen.append((held.staged.is_dir(), into.exists()))
        publish(swapping)

    monkeypatch.setattr(effect_rescale, "publish_staged", overlapped)
    run = rescale_effects(mistaken, corrected["table"], into=into)
    assert len(second) == 1, "the second run is refused"
    assert f"another {OPERATION} is writing {into} (process " in str(second[0])
    assert seen == [(True, False)], "the first run's stage, untouched, and nothing published"
    manifest = _manifest(into)
    assert manifest["release_id"] == run.release_id and RECORD in manifest["provenance"]
    assert not held.lock.exists() and not held.staged.exists()


def test_a_source_at_the_stage_path_is_refused_untouched(
    mistaken: Path, corrected: dict[str, Any], tmp_path: Path
) -> None:
    """A release given as the source at the path `--into` stages at would be settled as a
    dead run's stage: it is refused with nothing touched, where recovery removed it."""
    from opengwasdb.store import release_edit

    into = tmp_path / "out"
    source = Path(shutil.copytree(mistaken, ReleaseSwap(into, OPERATION).staged))
    before = release_edit.inventory(source)
    with pytest.raises(EffectRescaleRefusal, match="where rescale-effects stages or keeps"):
        rescale_effects(source, corrected["table"], into=into)
    assert release_edit.inventory(source) == before and not into.exists()


def test_a_stage_nothing_proves_this_command_made_is_refused_untouched(
    mistaken: Path, corrected: dict[str, Any], tmp_path: Path
) -> None:
    """A directory at the stage path that no run of this command recorded making (its lock's
    file says so only for a run that died with a stage) is not removed: the run is refused
    naming it, and leaves no lock behind."""
    into = tmp_path / "out"
    held = ReleaseSwap(into, OPERATION)
    held.staged.mkdir()
    (held.staged / "kept").write_text("someone's", encoding="utf-8")
    with pytest.raises(EffectRescaleRefusal, match="nothing records that rescale-effects made"):
        rescale_effects(mistaken, corrected["table"], into=into)
    assert (held.staged / "kept").read_text(encoding="utf-8") == "someone's"
    assert not into.exists() and not held.lock.exists()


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
    from opengwasdb.splice.add import (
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


# ── An Analysis declared standardised that was not (OGS-00009's case) ──────────
#
# A residual release (`int8_residual` SE in both components, as OGS-00009's is), every
# Analysis declared `sd`/`declared_standardised`, whose SEs are on each one's own raw scale:
# ``SD / sqrt(2 f (1 - f) N)`` with N 1,000, a per-row wobble whose median is 1, and an
# outlier every 97th row that the residual plane holds as an exact exception.
#
# - `a` has an SD of 3 that no build divided by (`divide_sd`): factor 1/3;
# - `b`, which holds the imputed cells, is linear on 0/1 with 100 cases in 1,000, its implied
#   SD sqrt(0.1 * 0.9) = 0.3 (`linear_0_1`): factor 1 / (0.1 * 0.9);
# - `c` is standardised already (SD 1.02: nothing to undo);
# - `d` is called 0/1 with 100 cases but implies an SD of 0.6, twice sqrt(k (1 - k));
# - `e` has an SD of 2 and is not named: the untouched neighbour.

UNDIVIDED_SD = {"a": 3.0, "b": 0.3, "c": 1.02, "d": 0.6, "e": 2.0}
UNDIVIDED_N = 1000
UNDIVIDED_FACTORS = {"a": 1 / 3.0, "b": 1 / (0.1 * 0.9)}
#: The unit `a`'s source measured its trait in, as a reviewed table states it.
UNIT = "count of days per week"
UNDIVIDED_TABLE = [
    ("a", "divide_sd", "sd", "", "", "UK Biobank field 47", "raw units: implied SD 3", UNIT),
    ("b", "linear_0_1", "log_or", "100", "900", "UK Biobank field 20002", "linear on 0/1"),
]


def undivided_se(analysis_id: str, eaf: float, row: Row) -> float:
    wobble = 1.0 + 0.025 * (((row.pos // 11) % 13) - 6)
    outlier = 6.0 if row.pos % 97 == 0 else 1.0
    scale = UNDIVIDED_SD[analysis_id] / np.sqrt(2.0 * eaf * (1.0 - eaf) * UNDIVIDED_N)
    return round(float(scale * wobble * outlier), 7)


@pytest.fixture(scope="module")
def undivided(tmp_path_factory: pytest.TempPathFactory) -> Path:
    release = build_published(tmp_path_factory.mktemp("undivided"), se=undivided_se,
                              residual=True)
    table = release / "analyses.tsv"
    rows = read_analyses(table).rows
    counts = {"b": ("100", "900"), "d": ("100", "900")}
    write_analysis_columns(table, {
        "stored_effect_scale": ["sd"] * len(rows), "original_effect_scale": ["sd"] * len(rows),
        "original_sd_method": ["declared_standardised"] * len(rows),
        "original_sd": [""] * len(rows), "original_sd_dispersion": [""] * len(rows),
        "sample_size": [str(UNDIVIDED_N)] * len(rows),
        "sample_size_kind": ["case_control" if r["analysis_id"] in counts else "total"
                             for r in rows],
        "n_cases": [counts.get(r["analysis_id"], ("", ""))[0] for r in rows],
        "n_controls": [counts.get(r["analysis_id"], ("", ""))[1] for r in rows],
    })  # fmt: skip
    return release


@pytest.fixture(scope="module")
def standardised(undivided: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("standardised")
    table = write_table(root / "table.tsv", UNDIVIDED_TABLE)
    result = CliRunner().invoke(app, [
        OPERATION, str(undivided), str(table), "--into", str(root / "fixed"), "--n-workers", "2",
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    return {"path": root / "fixed", "report": json.loads(result.stdout), "table": table}


def _exception_owners(release: Path, group: str) -> set[int]:
    """The Analyses an SE exception table holds an entry of, its group's plane a Dense grid
    (`[variant, analysis]`) or an Overflow (by its offsets)."""
    opened = zarr.open_group(release / group, mode="r")
    positions = np.asarray(opened["se_exception_index"][:])
    if "offsets" in opened:
        offsets = np.asarray(opened["offsets"][:])
        return set((np.searchsorted(offsets, positions, side="right") - 1).tolist())
    return set((positions % opened["se"].shape[1]).tolist())


def test_the_undivided_fixture_is_residual_with_exceptions_and_imputes(undivided: Path) -> None:
    assert _manifest(undivided)["encoding"]["se"]["kind"] == "int8_residual"
    assert _manifest(undivided, DENSE_MANIFEST)["encoding"]["se"]["kind"] == "int8_residual"
    for group in ("dense/data.zarr", "data.zarr/ragged"):
        assert {0, 1} <= _exception_owners(undivided, group), group
    assert int(_rows(undivided)["b"]["completion_n_imputed_total"]) > 0


def test_each_undivided_analysis_is_put_on_its_true_scale(
    undivided: Path, standardised: dict[str, Any]
) -> None:
    lines = {a["analysis_id"]: a for a in standardised["report"]["analyses"]}
    assert lines["a"]["implied_sd"]["sd"] == pytest.approx(3.0, rel=3e-3)
    assert lines["b"]["implied_sd"]["sd"] == pytest.approx(0.3, rel=3e-3)
    assert lines["a"]["factor"] == pytest.approx(UNDIVIDED_FACTORS["a"], rel=3e-3)
    assert lines["b"]["factor"] == UNDIVIDED_FACTORS["b"]
    rows = _rows(standardised["path"])
    assert lines["a"]["factor"] == 1 / float(rows["a"]["original_sd"])
    assert rows["a"]["original_sd_method"] == "estimated_from_source_maf"
    assert rows["a"]["original_effect_scale"] == UNIT, "the unit the SD is of, as stated"
    assert float(rows["a"]["original_sd_dispersion"]) == pytest.approx(3 * 0.075, rel=0.05)
    assert (rows["a"]["stored_effect_scale"], rows["b"]["stored_effect_scale"]) == ("sd", "log_or")
    assert rows["b"]["original_sd_method"] == "binary_trait"
    for aid in "cde":
        assert rows[aid] == _rows(undivided)[aid]


@pytest.mark.parametrize("analysis_id", IDS)
def test_every_copy_of_an_undivided_se_takes_its_factor(
    undivided: Path, standardised: dict[str, Any], analysis_id: str
) -> None:
    """Through the reader: both components, the subset and every Top-Hit tier, observed,
    imputed and exceptional cells alike; Z and EAF untouched, and the neighbours exact."""
    lines = {a["analysis_id"]: a["factor"] for a in standardised["report"]["analyses"]}
    factor = lines.get(analysis_id, 1.0)

    for old, new in zip(_answers(undivided, analysis_id),
                        _answers(standardised["path"], analysis_id), strict=True):
        for name in ("variant_index", "z", "eaf"):
            np.testing.assert_array_equal(np.asarray(_get(new, name)), np.asarray(_get(old, name)))
        se, was = np.asarray(_get(new, "se"), float), np.asarray(_get(old, "se"), float)
        assert len(was)
        if factor == 1.0:
            np.testing.assert_array_equal(se, was)
        else:
            np.testing.assert_allclose(se, was * factor, rtol=1e-6)


def test_a_residual_plane_is_rescaled_through_its_coefficients_and_exceptions(
    undivided: Path, standardised: dict[str, Any]
) -> None:
    """The codes are not written; each intercept moves by log(factor) and each exact
    exception of a rescaled Analysis is multiplied; nothing of `c`, `d` or `e` moves."""
    def files(release: Path) -> dict[str, bytes]:
        return {p.relative_to(release).as_posix(): p.read_bytes()
                for p in release.rglob("*") if p.is_file()}

    old, new = files(undivided), files(standardised["path"])
    changed = {name.rpartition("/c/")[0] for name in old if old[name] != new[name]
               and "/c/" in name}
    assert {name.rpartition("/")[2] for name in changed} == {
        "se_coefficients", "se_exception_value", "se"}
    assert all(name.endswith("top_hits/" + name.split("top_hits/")[-1]) for name in changed
               if name.endswith("/se")), changed
    groups = ("dense/data.zarr", "data.zarr/ragged", f"dense/data.zarr/indexed_subsets/{SUBSET}")
    for group in groups:
        def coefficients(release: Path, group: str = group) -> np.ndarray:
            opened = zarr.open_group(release / group, mode="r")
            return np.asarray(opened["se_coefficients"][:], float)

        was, now = coefficients(undivided), coefficients(standardised["path"])
        shift = np.log([1 / float(_rows(standardised["path"])["a"]["original_sd"]),
                        UNDIVIDED_FACTORS["b"], 1, 1, 1])
        np.testing.assert_allclose(now[:, 0], was[:, 0] + shift, atol=1e-6, err_msg=group)
        np.testing.assert_array_equal(now[:, 1], was[:, 1])
        np.testing.assert_array_equal(now[2:], was[2:])


def test_the_estimate_reads_observed_cells_only(
    undivided: Path, standardised: dict[str, Any]
) -> None:
    """`b`'s imputed cells take its factor but are not evidence: its estimate is a median
    over exactly its observed cells of the Dense Component."""
    from opengwasdb.store.open import open_store
    from opengwasdb.store_reader.associations import Cells, DenseGridReader

    component = open_store(undivided / "dense")
    reader = DenseGridReader.open(component.arrays(), component.manifest.encoding,
                                  requires_mask=True)
    rows = np.arange(reader.n_variants)
    cells = Cells.cross(rows, [1])
    held = reader.read(cells, expect_spaces=reader.spaces)
    observed = reader.read(cells, observed_only=True, expect_spaces=reader.spaces)
    assert len(observed.se) < len(held.se), "the fixture must impute a Dense cell of b"
    lines = {a["analysis_id"]: a for a in standardised["report"]["analyses"]}
    assert lines["b"]["implied_sd"]["cells"] == len(observed.se)


def test_the_undivided_release_validates_and_records_each_estimate(
    standardised: dict[str, Any]
) -> None:
    release = standardised["path"]
    assert validate_store(release).ok
    record = _manifest(release)["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    lines = {line["analysis_id"]: line for line in record["analyses"]}
    assert set(lines["a"]["implied_sd"]) == {"sd", "dispersion", "cells"}
    assert lines["a"]["source_unit"] == UNIT
    assert lines["a"]["from"]["original_sd_method"] == "declared_standardised"
    assert (lines["b"]["basis"], "source_unit" in lines["b"]) == ("linear_0_1", False)
    unitless = {key: value for key, value in lines["a"].items() if key != "source_unit"}
    for broken in ({**lines["a"], "implied_sd": {"sd": "3"}}, {**lines["a"], "source_unit": ""},
                   unitless, {**lines["b"], "source_unit": UNIT}):
        assert effect_rescale.record_faults({**record, "analyses": [broken]}), broken


@pytest.mark.parametrize("rows, message", [
    ([("c", "divide_sd", "sd", "", "", "s", "r", UNIT)], r"'c': divide_sd: .*within 5% of 1"),
    ([("d", "linear_0_1", "log_or", "", "", "s", "r")],
     r"'d': linear_0_1: .*implied SD 0.\d+ is 100% from sqrt\(k \(1 - k\)\) = 0.3"),
    ([("a", "divide_sd", "log_or", "1", "1", "s", "r", UNIT)], "divide_sd gives sd only"),
    ([("c", "divide_sd", "sd", "", "", "s", "r", UNIT),
      ("d", "linear_0_1", "log_or", "", "", "s", "r")], r"'c': .*; 'd': "),
    # The numbers cannot tell a trait in raw units from one rank-normalised before its
    # model, which `divide_sd` would shrink: the table states the unit, and it is no SD.
    ([("a", "divide_sd", "sd", "", "", "s", "r")], r"'a': divide_sd needs the source_unit"),
    ([("a", "divide_sd", "sd", "", "", "s", "r", "SD")], r"'a': divide_sd: source_unit 'SD' is"),
    ([("a", "divide_sd", "sd", "", "", "s", "r", "rank-normalised")], "is not a raw unit"),
    ([("a", "divide_sd", "sd", "", "", "s", "r", "standard deviations")], "is not a raw unit"),
])  # fmt: skip
def test_an_undivided_row_its_cells_contradict_is_refused_by_name(
    undivided: Path, tmp_path: Path, rows: list[tuple[str, ...]], message: str
) -> None:
    with pytest.raises(EffectRescaleRefusal, match=message):
        rescale_effects(undivided, write_table(tmp_path / "bad.tsv", rows), plan_only=True)


def test_rows_that_cannot_be_measured_are_refused_with_every_other(
    undivided: Path, tmp_path: Path
) -> None:
    """`a`'s frequencies are a panel's, so its SD cannot be measured from its source's (the
    build would estimate it by `estimated_from_reference_maf`); `b` has no N to measure by;
    `zz` is not in the release. Each is named, together, before anything is measured."""
    release = copied(undivided, tmp_path)
    rows = read_analyses(release / "analyses.tsv").rows
    write_analysis_columns(release / "analyses.tsv", {
        "eaf_source": ["reference_panel" if r["analysis_id"] == "a" else "" for r in rows],
        "sample_size": ["" if r["analysis_id"] == "b" else r["sample_size"] for r in rows],
    })  # fmt: skip
    table = write_table(tmp_path / "t.tsv", [
        *UNDIVIDED_TABLE, ("zz", "label_only", "sd", "", "", "s", "r")])
    with pytest.raises(EffectRescaleRefusal) as refused:
        rescale_effects(release, table, plan_only=True)
    said = str(refused.value)
    assert "'a': divide_sd: its eaf_source is reference_panel" in said
    assert "'b': linear_0_1: sample_size '' gives no N" in said
    assert "'zz' is not in the release" in said


def test_rows_a_ragged_release_cannot_measure_are_refused_with_every_other(
    ragged_store_path: Path, tmp_path: Path
) -> None:
    """A Ragged release has no grid to measure an implied SD on (OGS-00027): its `divide_sd`
    row is named by Analysis beside `zz`, which is not in it, where one release-level error
    once dropped both names."""
    release = ragged_store_path
    rows = read_analyses(release / "analyses.tsv").rows
    assert [r["analysis_id"] for r in rows] == ["t1"], "fixture: one Analysis, t1"
    write_analysis_columns(release / "analyses.tsv", {"sample_size": ["10000"]})
    table = write_table(tmp_path / "t.tsv", [("t1", "divide_sd", "sd", "", "", "s", "r", UNIT),
                                             ("zz", "label_only", "sd", "", "", "s", "r")])
    with pytest.raises(EffectRescaleRefusal) as refused:
        rescale_effects(release, table, plan_only=True)
    said = str(refused.value)
    assert "'t1': divide_sd: a ragged release has no grid to measure an implied SD on" in said
    assert "'zz' is not in the release" in said


def test_a_residual_se_its_factor_carries_past_the_formats_bound_is_refused(
    undivided: Path, tmp_path: Path
) -> None:
    """`e`'s SEs, near 0.1, times an `original_sd` of 1e6 are 1e5: past the 65,504 a release
    holds. Its residual planes' model bounds every cell they predict without decoding one
    (`store.se_bound`), so the plan names it in each plane, beside every other fault."""
    release = copied(undivided, tmp_path)
    rows = read_analyses(release / "analyses.tsv").rows
    write_analysis_columns(release / "analyses.tsv", {
        "original_sd_method": ["source_provided" if r["analysis_id"] == "e"
                               else r["original_sd_method"] for r in rows],
        "original_sd": ["1e6" if r["analysis_id"] == "e" else r["original_sd"] for r in rows],
    })  # fmt: skip
    table = write_table(tmp_path / "t.tsv", [
        ("e", "undo_sd", "log_or", "100", "900", "s", "r"), ("zz", "label_only", "sd", "", "",
                                                          "s", "r")])
    with pytest.raises(EffectRescaleRefusal) as refused:
        rescale_effects(release, table, plan_only=True)
    said = str(refused.value)
    for plane in ("dense/data.zarr/se", "data.zarr/ragged/se",
                  f"dense/data.zarr/indexed_subsets/{SUBSET}/se"):
        assert f"'e': undo_sd: {plane} could decode an SE of up to" in said, plane
    assert "'zz' is not in the release" in said


@pytest.fixture(scope="module")
def bounded(
    undivided: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    """A residual SE plane of each layout over each EAF encoding, completed and not, with
    frequencies at both extremes: the reviewers' probes (opengwasdb-stores#643)."""
    root = tmp_path_factory.mktemp("bounded")
    return {"hybrid": undivided, **{kind: _extreme_release(root, kind) for kind in
                                    ("residual", "float32", "float32-completed")}}


@pytest.mark.parametrize("kind", ["hybrid", "residual", "float32", "float32-completed"])
def test_the_bound_holds_every_cell_a_residual_plane_decodes(
    bounded: dict[str, Path], kind: str, tmp_path: Path
) -> None:
    """The bound (`store.se_bound`) is at least every SE a residual plane's predicted cells
    decode to, Analysis by Analysis, in each plane: a Hybrid's Dense grid (completed, its
    frequencies residual with the panel's), its Indexed Subset and its Ragged Overflow; a
    Dense grid whose residual frequencies decode to the `float32` nearest 1; and `float32`
    frequencies from 1e-5 to 1 - 1e-5, observed and completed. Each fell short before: the
    rounded endpoint was dropped (62.18 bounding 101.20), the observed `float32` plane was
    not read (0.203 bounding 18.25). It refuses nothing real: under 10x the plane's largest
    SE (frequencies are pooled across Analyses, so one Analysis's bound can stand far above
    its own cells). A factor carrying the largest SE past 65,504 is refused by name."""
    release = bounded[kind]
    planes = _decoded_planes(release)
    assert {path for _, path, _, _ in planes} >= (
        {"se_coefficients", f"indexed_subsets/{SUBSET}/se_coefficients",
         "ragged/se_coefficients"} if kind == "hybrid" else {"se_coefficients"})
    bounds = largest_decodable([(component, path) for component, path, _, _ in planes], 2)
    worst: tuple[float, str] = (0.0, "")
    for (_, path, se, owner), bound in zip(planes, bounds, strict=True):
        assert len(se) > 400, f"fixture: {path} decodes cells"
        for index in np.unique(owner):
            mine = se[owner == index]
            assert mine.max() <= bound[index], (path, index, mine.max(), bound[index])
        assert bound.max() < 10 * se.max(), "a bound that refuses nothing real"
        if se.max() > worst[0]:
            worst = (float(se.max()), _analysis_ids(release)[int(owner[np.argmax(se)])])
    if kind != "hybrid":
        eaf = _decoded_eaf(release)
        assert eaf.min() < 1e-4 and eaf.max() > 1 - 1e-4, "fixture: frequencies at both ends"

    largest, analysis_id = worst
    copy = copied(release, tmp_path)
    rows = read_analyses(copy / "analyses.tsv").rows
    write_analysis_columns(copy / "analyses.tsv", {
        "original_sd_method": ["source_provided"] * len(rows),
        "original_sd": [f"{SE_FLOAT16_MAX / largest * 1.001:.6g}"] * len(rows)})  # fmt: skip
    table = write_table(tmp_path / "t.tsv",
                        [(analysis_id, "undo_sd", "log_or", "100", "900", "s", "r")])
    with pytest.raises(EffectRescaleRefusal,
                       match=rf"'{analysis_id}': undo_sd: .*could decode an SE of up to"):
        rescale_effects(copy, table, plan_only=True)


def test_the_bound_reads_each_frequency_array_once_across_the_workers(
    undivided: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Hybrid's three residual planes bounded together: every chunk of every array that
    holds frequencies is read once, by the workers, an array two planes share included (the
    Dense grid's group holds its subset's); an `int8` plane its baseline bounds, and a Top-Hit
    tier's copies, are not read."""
    from read_counts import counted_reads, rechunked

    from opengwasdb.store import se_bound

    release = copied(undivided, tmp_path)
    rechunked(release, (1000,), (250,), ("eaf_baseline", "eaf_reference"))
    monkeypatch.setattr(se_bound, "_UNIT_ELEMENTS", 250)
    planes = [(release / "dense", "se_coefficients"),
              (release / "dense", f"indexed_subsets/{SUBSET}/se_coefficients"),
              (release, "ragged/se_coefficients")]
    frequencies = sorted(
        meta.parent.relative_to(release).as_posix()
        for meta in release.rglob("zarr.json")
        if meta.parent.name in ("eaf_baseline", "eaf_reference", "eaf_exception_value"))
    assert len(frequencies) >= 8, f"fixture: frequencies in every plane: {frequencies}"
    with counted_reads(monkeypatch, tmp_path / "reads") as reads:
        largest_decodable(planes, 2)
    for array in frequencies:
        every = reads.chunk_reads(release, array)
        by_workers = reads.chunk_reads(release, array, workers_only=True)
        assert every and set(every.values()) == {1} and by_workers == every, (array, every)
    baseline = zarr.open_array(release / "dense/data.zarr/eaf_baseline", mode="r")
    assert baseline.shape[0] > 250, "fixture: a baseline of several chunks and units"
    assert len(reads.chunk_reads(release, "dense/data.zarr/eaf_baseline")) == -(
        -baseline.shape[0] // 250)
    for plane in ("dense/data.zarr/eaf", "data.zarr/ragged/eaf",
                  f"dense/data.zarr/indexed_subsets/{SUBSET}/eaf",
                  "dense/data.zarr/top_hits/p_5e_04/eaf"):
        assert reads.bytes_read(release, plane) == 0, plane


def _extreme_release(root: Path, kind: str) -> Path:
    """A Dense release of residual SEs (`bounded`): 17 Analyses whose residual frequencies
    run to the `float32` nearest 1 (`residual`), or one whose `float32` frequencies run from
    1e-5 to 1 - 1e-5 (`float32`), completed against the signal panel (`-completed`)."""
    from dense_sources import StreamTally, _batch
    from test_dense_completion import _SIGNAL_MISSING_IDX, _SIGNAL_POSITIONS, write_signal_panel

    from opengwasdb.completion.ld_panel import PanelSource
    from opengwasdb.completion.options import CompletionOptions
    from opengwasdb.layouts.dense.build import (
        AnalysisRules,
        AnalysisSource,
        NormalisedAssociation,
        build_dense_observed_store,
    )
    from opengwasdb.layouts.dense.complete import complete_dense_store
    from opengwasdb.model.analyses import Analysis
    from opengwasdb.variants import CanonicalVariant

    top = float(np.nextafter(np.float32(1), np.float32(0)))
    n = 3000
    if kind == "residual":
        shifts = np.linspace(-1.6, 1.6, 17)
        eafs = [expit_of(shift + np.linspace(-1.4, 1.4, n)) for shift in shifts]
        for eaf in eafs:  # every Analysis, so each end is its variant's baseline
            eaf[0], eaf[1] = top, 5e-5
        positions: list[int] = []
    else:
        eafs = [np.linspace(1e-5, 1 - 1e-5, n)]
        positions = [p for i, p in enumerate(_SIGNAL_POSITIONS) if i != _SIGNAL_MISSING_IDX]
    sources = []
    for col, eaf in enumerate(eafs):
        aid = f"a{col:02}"
        frequencies = np.concatenate([np.full(len(positions), 0.3), eaf])
        sites = [*positions, *(5_000_000 + 10 * i for i in range(n))]
        se = 0.035 / np.sqrt(2 * frequencies * (1 - frequencies))
        se *= 1 + 0.12 * np.sin(np.arange(len(se)) * 0.27)
        rows = [NormalisedAssociation(analysis_id=aid, variant=CanonicalVariant("1", pos, "A", "G"),
                                      z=1.0 + (i % 5), se=float(s), eaf=float(f))
                for i, (pos, f, s) in enumerate(zip(sites, frequencies, se, strict=True))]
        study = Analysis(analysis_id=aid, stored_effect_scale="sd", assigned_ancestry="EUR",
                         sample_size="1000", sample_size_kind="total",
                         sample_size_scope="analysis_level")
        sources.append(AnalysisSource(study, AnalysisRules(aid), 1.0, [_batch(rows)],
                                      StreamTally()))
    observed = root / f"{kind}.observed.opengwasdb"
    build_dense_observed_store(sources, observed, store_id=kind, release_id="observed",
                               reference_assembly="GRCh38", chunk_shape=(1000, len(eafs)))
    if not kind.endswith("-completed"):
        return observed
    completed = root / f"{kind}.opengwasdb"
    complete_dense_store(observed, completed,
                         PanelSource(write_signal_panel(root / "panel"), ancestry="EUR"),
                         CompletionOptions(min_cor=0.0, release_id="completed"))
    return completed


def expit_of(x: np.ndarray) -> np.ndarray:
    result: np.ndarray = 1.0 / (1.0 + np.exp(-x))
    return result


def _decoded_planes(release: Path) -> list[tuple[Path, str, np.ndarray, np.ndarray]]:
    """Each residual SE plane of ``release`` (component, coefficients) with the SE and the
    `analysis_index` of every predicted cell it decodes, through the Store Reader: a cell
    whose SE is one of its plane's exact exceptions is left out."""
    from opengwasdb.store_reader.associations import (
        Cells,
        CsrReader,
        DenseGridReader,
        SubsetReader,
    )

    found = []
    hybrid = (release / "dense" / "data.zarr").is_dir()
    for component in (release / "dense", release) if hybrid else (release,):
        store = open_store(component)
        group = store.arrays()
        encoding = store.manifest.encoding
        if "se_coefficients" in group:
            grid = DenseGridReader.open(group, encoding, requires_mask=_completed(group))
            cells = Cells.cross(np.arange(grid.n_variants), list(range(group["se"].shape[1])))
            found.append((component, "se_coefficients", grid.read(cells,
                                                                  expect_spaces=grid.spaces)))
        if f"indexed_subsets/{SUBSET}/se_coefficients" in group:
            subset = SubsetReader.open(component, SUBSET)
            found.append((component, f"indexed_subsets/{SUBSET}/se_coefficients", [
                subset.read(Cells.analysis(i), expect_spaces=subset.spaces)
                for i in range(group["se_coefficients"].shape[1])]))
        if "ragged/se_coefficients" in group:
            csr = CsrReader.open(component, encoding, requires_mask=False if hybrid else None,
                                 read_n=False)
            found.append((component, "ragged/se_coefficients", [
                csr.read(Cells.analysis(i), expect_spaces=csr.spaces)
                for i in range(group["ragged/se_coefficients"].shape[0])]))
    return [(component, path, *_predicted(component, path, read))
            for component, path, read in found]


def _completed(group: Any) -> bool:
    return "imputed" in group or "r2_pred" in group


def _predicted(component: Path, path: str, read: Any) -> tuple[np.ndarray, np.ndarray]:
    parts = read if isinstance(read, list) else [read]
    se = np.concatenate([np.asarray(part.se, dtype=float) for part in parts])
    owner = np.concatenate([np.asarray(part.analysis_index) for part in parts])
    group = zarr.open_group(component / "data.zarr", mode="r")
    parent = path.rpartition("/")[0]
    exact = [np.asarray(group[name][:], dtype=np.float32)
             for name in (f"{parent}/se_exception_value".lstrip("/"),
                          f"{parent}/by_variant/se_exception_value".lstrip("/"))
             if name in group]
    keep = np.isfinite(se) & ~np.isin(se.astype(np.float32), np.concatenate([[], *exact]))
    return se[keep], owner[keep]


def _decoded_eaf(release: Path) -> np.ndarray:
    eaf = np.concatenate([np.asarray(query_store(release).analysis(aid).eaf, dtype=float)
                          for aid in _analysis_ids(release)])
    return eaf[np.isfinite(eaf)]


def _analysis_ids(release: Path) -> list[str]:
    return [row["analysis_id"] for row in read_analyses(release / "analyses.tsv").rows]


def test_an_exception_its_factor_carries_past_the_formats_bound_is_refused(
    tmp_path: Path
) -> None:
    """A Dense release whose `x`, linear on 0/1 with 200 cases in 1,000 (factor 6.25), holds
    one SE of 60,000: an exact exception of its residual plane, which 6.25 carries to 375,000.
    The model's bound is far below it, so the write judges the exception, and refuses naming
    `x` with nothing published."""
    release = _dense_release(tmp_path, big={"x": 60_000.0})
    table = write_table(tmp_path / "t.tsv", [("x", "linear_0_1", "log_or", "", "", "s", "r")])
    with pytest.raises(EffectRescaleRefusal,
                       match=r"1 Analysis.*: x \(1 in data.zarr/se_exception_value\)"):
        rescale_effects(release, table, into=tmp_path / "fixed")
    assert not (tmp_path / "fixed").exists()
    assert not ReleaseSwap(tmp_path / "fixed", OPERATION).staged.exists()


def test_an_unstable_estimate_is_refused(
    undivided: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build's own check on the estimate's dispersion (a MAD of the implied SDs above
    0.5 is `unstable_implied_sd`): `a`'s is 0.225, so a bound of 0.2 refuses it."""
    monkeypatch.setattr(effect_rescale, "DISPERSION_MAX", 0.2)
    with pytest.raises(EffectRescaleRefusal, match=r"'a': divide_sd: .*dispersion 0.2\d+"):
        rescale_effects(undivided, write_table(tmp_path / "t.tsv", UNDIVIDED_TABLE[:1]),
                        plan_only=True)


def test_divide_sd_refuses_an_analysis_a_build_divided(mistaken: Path, tmp_path: Path) -> None:
    table = write_table(tmp_path / "t.tsv", [("d", "divide_sd", "sd", "", "", "s", "r", UNIT)])
    with pytest.raises(EffectRescaleRefusal, match="'d': divide_sd: .*divided by 0.4 already"):
        rescale_effects(mistaken, table, plan_only=True)


def _dense_release(root: Path, big: dict[str, float] | None = None) -> Path:
    """A Dense release (OGS-00009's layout) of one Analysis of each kind: `x` linear on 0/1
    with 200 cases in 1,000, `y` with an SD of 2 no build divided by, and `z` untouched;
    ``big`` gives an Analysis one SE far off its model, at its first variant."""
    from dense_sources import build_dense_from_records

    from opengwasdb.layouts.dense.build import NormalisedAssociation
    from opengwasdb.variants import CanonicalVariant

    sds = {"x": 0.4, "y": 2.0, "z": 1.5}
    records = []
    for col, (aid, sd) in enumerate(sorted(sds.items())):
        for row in range(3000):
            eaf = 0.05 + 0.9 * ((row * 37 + col) % 1000) / 1000
            wobble = 1.0 + 0.025 * ((row % 13) - 6)
            se = sd / np.sqrt(2 * eaf * (1 - eaf) * UNDIVIDED_N) * wobble
            if row == 0 and aid in (big or {}):
                se = (big or {})[aid]
            records.append(NormalisedAssociation(
                analysis_id=aid, variant=CanonicalVariant("1", 1000 + 10 * row, "A", "G"),
                z=0.5 + (row % 7) * 0.3, se=float(se), eaf=float(eaf)))
    release = root / "dense.opengwasdb"
    build_dense_from_records(records, release, store_id="d", release_id="d-v1",
                             reference_assembly="GRCh38", chunk_shape=(1000, 3))
    write_analysis_columns(release / "analyses.tsv", {
        "sample_size": [str(UNDIVIDED_N)] * 3,
        "sample_size_kind": ["case_control", "total", "total"],
        "n_cases": ["200", "", ""], "n_controls": ["800", "", ""]})  # fmt: skip
    return release


def test_a_dense_release_is_corrected_alike(tmp_path: Path) -> None:
    """`_dense_release`'s three Analyses: `x` and `y` corrected, `z` untouched."""
    release = _dense_release(tmp_path)
    table = write_table(tmp_path / "t.tsv", [("x", "linear_0_1", "log_or", "", "", "s", "r"),
                                             ("y", "divide_sd", "sd", "", "", "s", "r", UNIT)])
    run = rescale_effects(release, table, into=tmp_path / "fixed", n_workers=2)
    factors = {a.analysis_id: a.factor for a in run.analyses}
    assert factors["x"] == 1 / (0.2 * 0.8)
    assert factors["y"] == pytest.approx(0.5, rel=3e-3)
    for aid in "xyz":
        old = query_store(release).analysis(aid)
        new = query_store(tmp_path / "fixed").analysis(aid)
        np.testing.assert_array_equal(new["z"], old["z"])
        np.testing.assert_allclose(new["se"], old["se"] * factors.get(aid, 1.0), rtol=2**-11)
    assert validate_store(tmp_path / "fixed").ok


def test_a_splice_keeps_an_estimated_line(
    undivided: Path, standardised: dict[str, Any], tmp_path: Path
) -> None:
    with answer_proof_stood_down():
        result = CliRunner().invoke(app, [
            "splice-release", str(standardised["path"]), str(tmp_path / "spliced"),
            "--drop", "c", *_splice_inputs(undivided.parent), "--reason", "t"])
    assert result.exit_code == 0, result.output
    record = _manifest(tmp_path / "spliced")["provenance"]["effect_rescale"]
    assert [line["analysis_id"] for line in record["analyses"]] == ["a", "b"]
    assert effect_rescale.record_faults(record) == []


def test_the_estimate_reads_each_window_once_for_every_analysis_it_measures(
    undivided: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One read of each window of the grid, every Analysis being measured in it, never one
    read an Analysis, and none read again in a later round. Windows of 50 rows and rounds of
    4 give the fixture's 465 rows ten windows over three rounds; none reaches the bound, so
    every window is needed."""
    from opengwasdb.store import implied_sd

    reads: list[tuple[tuple[int, int], tuple[int, ...]]] = []
    real = implied_sd._Window.band

    def counted(self: Any, r0: int, r1: int, *runs: Any) -> Any:
        reads.append(((r0, r1), self.columns))
        return real(self, r0, r1, *runs)

    monkeypatch.setattr(implied_sd._Window, "band", counted)
    monkeypatch.setattr(implied_sd, "inner_chunk_of", lambda _array: (50,))
    monkeypatch.setattr(implied_sd, "_FIRST_ROUND", 4)
    table = write_table(tmp_path / "t.tsv", [*UNDIVIDED_TABLE,
                                             ("c", "label_only", "log_or", "1", "1", "s", "r")])
    run = rescale_effects(undivided, table, plan_only=True, n_workers=1)
    windows = [window for window, _ in reads]
    n_rows = zarr.open_group(undivided / "dense" / "data.zarr", mode="r")["z"].shape[0]
    assert n_rows > 400, "the fixture must span several windows"
    assert len(windows) == len(set(windows)) == -(-n_rows // 50)
    assert {columns for _, columns in reads} == {(0, 1)}
    assert sorted(windows)[0] == (0, 50) and windows[1] != (50, 100), "spread, not in order"
    lines = {a.analysis_id: a.implied for a in run.analyses}
    assert lines["a"] is not None and lines["a"].sd == pytest.approx(3.0, rel=3e-3)


# ── correct_sd: an SD estimated at the wrong N, corrected by the N the release holds ──
#
# A Dense release (as OGS-00011's Dense Component is) whose Analyses were divided by an SD
# a build estimated at a recorded `sample_size` of 20,000, which their per-variant N
# contradict (opengwasdb-stores#647):
# - `p` holds N of 4,000 to 6,000, one cell in 50 without one: its stored effects have an
#   SD of 0.5 at their own N, so its `original_sd` of 2.4 is twice the trait's 1.2;
# - `q` holds N near 20,000: its SD at them is 1.01, and there is nothing to correct;
# - `r` holds one N throughout, so the release keeps none for it (ADR 0117);
# - `u` is as `p` and is not named: the untouched neighbour;
# - `w` is declared standardised: no build estimated its SD;
# - `o` is as `r`, and its manifest row opted its N column out (ADR 0117 decision 6);
# - in `o`, `p`, `r` and `u` a variant rarer than 9% has an SE five times what its N
#   explains (Surendran's studies, opengwasdb-stores#647), which `correct_sd`'s frequency
#   floor of 10% leaves out; between 9% and 10% none is, so a stored EAF a rounding away
#   from 10% changes nothing.

N_RECORDED = 20_000
N_SD = {"o": 0.5, "p": 0.5, "q": 1.01, "r": 0.5, "u": 0.5, "w": 0.5}
N_ORIGINAL = {
    "o": ("2.4", "estimated_from_source_maf"), "p": ("2.4", "estimated_from_source_maf"),
    "q": ("1.3", "estimated_from_source_maf"), "r": ("2.4", "estimated_from_source_maf"),
    "u": ("2.4", "estimated_from_source_maf"),
    "w": ("", "declared_standardised"),
}  # fmt: skip
N_ROWS = 3000
RARE_INFLATION = 5.0


def _measured_cells(
    release: Path, aid: str, *, own_n: bool, floor: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Which of an Analysis's cells `correct_sd` measures, as its decoded EAF has them: a
    minor allele frequency of at least ``floor`` and, measured at its own N, a stored N; and
    every cell's N as the release answers it."""
    answer = query_store(release).analysis(aid)
    eaf = np.asarray(answer["eaf"], dtype=np.float64)
    keep = np.isfinite(np.asarray(answer["se"], dtype=np.float64)) & (eaf > 0) & (eaf < 1)
    keep &= np.minimum(eaf, 1 - eaf) >= floor
    if own_n:
        keep &= np.asarray(answer["n_basis"]) == "stored"
    return keep, np.asarray(answer["n"], dtype=np.float64)
#: What a reviewer states for `correct_sd`: why the stored N, not the recorded total, is
#: the study's. The numbers cannot always tell (BOLT-LMM's effective N, opengwasdb-stores#647).
EVIDENCE = "file n is each variant's total N; the paper's Table 1 gives 4,000 to 6,000"
#: Evidence for a typed n of 5,000, as a reviewer writes it: the recorded total beside it.
TYPED_EVIDENCE = "n is 5,000 on every row, against a recorded total of 20,000"
P_ROW = ("p", "correct_sd", "sd", "", "", "PMID 5", "SD estimated at 20,000", "", EVIDENCE)


def _stored_n(analysis_id: str, row: int) -> float:
    if analysis_id in "ro":
        return 5000.0
    if analysis_id == "q":
        return 19_000.0 + (row * 53) % 2001
    return math.nan if row % 50 == 0 else 4000.0 + (row * 53) % 2001


def _n_release(root: Path, genome: Path) -> Path:
    """A 0.4.0 Dense release built from association TSVs with an `n` column: each site a
    T/C SNV at the test genome's `T` (every 20th base from 20,001), and `o`'s column opted
    out by its manifest row (ADR 0117 decision 6). Every Analysis is built undivided and
    then given the scale columns a build that estimated its SD at 20,000 wrote."""
    from opengwasdb.build.observed import build_dense_observed_from_manifest
    from tests.dbsnp_writer_fixtures import study_dbsnp

    root.mkdir(parents=True, exist_ok=True)
    lines = ["trait_id\tfile_path\ttrait_name\tn\tstored_effect_scale\toriginal_sd_method"
             "\tsource_assembly\tsample_size_column_exclusion_reason"]
    for col, (aid, sd) in enumerate(sorted(N_SD.items())):
        out = ["chromosome\tposition\teffect_allele\tother_allele\tbeta\tse\teaf\tn"]
        for row in range(N_ROWS):
            eaf = 0.05 + 0.9 * ((row * 37 + col) % 1000) / 1000
            wobble = 1.0 + 0.025 * ((row % 13) - 6)
            n = _stored_n(aid, row)
            se = sd / np.sqrt(2 * eaf * (1 - eaf) * (5000.0 if math.isnan(n) else n)) * wobble
            if aid in "opru" and min(eaf, 1 - eaf) < 0.09:
                se *= RARE_INFLATION
            z = 0.5 + (row % 7) * 0.3
            out.append(f"1\t{20_001 + 20 * row}\tC\tT\t{z * se:.8g}\t{se:.8g}\t{eaf:.6g}"
                       f"\t{'NA' if math.isnan(n) else f'{n:.0f}'}")
        source = root / f"{aid}.tsv"
        source.write_text("\n".join(out) + "\n", encoding="utf-8")
        opted = "n column holds a count of studies" if aid == "o" else ""
        lines.append(f"{aid}\t{source}\t{aid}\t{N_RECORDED}\tsd\tdeclared_standardised\thg38"
                     f"\t{opted}")
    manifest = root / "manifest.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    release = root / "n.opengwasdb"
    build_dense_observed_from_manifest(
        manifest, release, store_id="n", release_id="n-v1", reference_assembly="GRCh38",
        byte_genome=genome, dbsnp=study_dbsnp(genome))
    aids = sorted(N_SD)
    write_analysis_columns(release / "analyses.tsv", {
        "sample_size_kind": ["total"] * len(aids),
        "original_sd": [N_ORIGINAL[aid][0] for aid in aids],
        "original_sd_method": [N_ORIGINAL[aid][1] for aid in aids],
        "original_sd_dispersion": ["0.1" if N_ORIGINAL[aid][0] else "" for aid in aids],
    })  # fmt: skip
    return release


@pytest.fixture(scope="module")
def stored_n(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _n_release(tmp_path_factory.mktemp("stored-n"), genome)


@pytest.fixture(scope="module")
def n_corrected(stored_n: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("n-corrected")
    table = write_table(root / "table.tsv", [P_ROW])
    result = CliRunner().invoke(app, [
        OPERATION, str(stored_n), str(table), "--into", str(root / "fixed"), "--n-workers", "2",
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    return {"path": root / "fixed", "report": json.loads(result.stdout), "table": table}


def test_the_stored_n_fixture_keeps_per_variant_n_where_it_varies(stored_n: Path) -> None:
    rows = _rows(stored_n)
    assert {aid: rows[aid]["sample_size_scope"] for aid in N_SD} == {
        "o": "analysis_level", "p": "variant_level", "q": "variant_level",
        "r": "analysis_level", "u": "variant_level", "w": "variant_level"}
    assert {aid: rows[aid]["sample_size"] for aid in N_SD} == dict.fromkeys(N_SD, "20000")
    assert _manifest(stored_n)["format_version"].startswith("0.4")
    assert _manifest(stored_n)["encoding"]["n_grid"]["analysis_index"] == [1, 2, 4, 5]
    assert _manifest(stored_n)["provenance"]["sample_size"]["excluded"] == [
        {"analysis_id": "o", "reason": "n column holds a count of studies"}]
    grid = zarr.open_group(stored_n / "data.zarr", mode="r")["n"]
    p = np.asarray(grid[:, 0])
    missing = p == np.iinfo(np.uint32).max
    assert len(p) == N_ROWS and int(missing.sum()) == N_ROWS // 50, "p's cells without an N"
    assert (int(p[~missing].min()), int(p[~missing].max())) == (4000, 6000)


def test_correct_sd_divides_by_the_sd_each_cell_s_own_n_implies(
    stored_n: Path, n_corrected: dict[str, Any]
) -> None:
    """`p`'s cells at their own N imply 0.5: its SE is multiplied by `original_sd /
    (original_sd * s)`, 2, and the row records the SD a build that read each variant's N
    would have estimated, 1.2, with its dispersion in the trait's units. At the recorded
    20,000 the same cells imply 1.0, and the report shows both."""
    line = {a["analysis_id"]: a for a in n_corrected["report"]["analyses"]}["p"]
    rows, was = _rows(n_corrected["path"]), _rows(stored_n)
    keep, n = _measured_cells(stored_n, "p", own_n=True)
    assert 0.8 * N_ROWS < keep.sum() < 0.9 * N_ROWS, "fixture: about one cell in nine rarer"
    assert line["implied_sd"]["sd"] == pytest.approx(0.5, rel=3e-3), "the rare cells left out"
    assert line["implied_sd"]["cells"] == int(keep.sum()), "each common cell with its own N"
    assert line["implied_sd"]["maf_min"] == 0.1
    assert line["implied_sd"]["n"] == {
        "min": int(n[keep].min()), "median": float(np.median(n[keep])), "max": int(n[keep].max())}
    assert line["implied_sd_at_sample_size"]["sd"] == pytest.approx(1.0, rel=0.01)
    assert line["implied_sd_at_sample_size"]["cells"] == line["implied_sd"]["cells"]
    every, (held, _) = line["implied_sd_all_frequencies"], _measured_cells(
        stored_n, "p", own_n=True, floor=0.0)
    assert every["cells"] == int(held.sum()) == N_ROWS - N_ROWS // 50, "every cell with an N"
    assert every["n"] == {"min": 4000, "median": float(np.median(n[held])), "max": 6000}
    assert every["sd"] > 1.02 * line["implied_sd"]["sd"], "the rare cells' SEs pull it up"
    assert line["stored_n_evidence"] == EVIDENCE
    assert float(rows["p"]["original_sd"]) == pytest.approx(1.2, rel=3e-3)
    assert line["factor"] == 2.4 / float(rows["p"]["original_sd"]), "a later undo_sd inverts it"
    assert float(rows["p"]["original_sd_dispersion"]) == pytest.approx(
        2.4 * line["implied_sd"]["dispersion"], rel=1e-5)
    changed = {"original_sd", "original_sd_dispersion"}
    assert {k: v for k, v in rows["p"].items() if k not in changed} == {
        k: v for k, v in was["p"].items() if k not in changed}, "sample_size and the rest kept"
    for aid in "oqruw":
        assert rows[aid] == was[aid]


def test_every_se_of_the_corrected_analysis_takes_its_factor_and_nothing_else_moves(
    stored_n: Path, n_corrected: dict[str, Any]
) -> None:
    factor = {a["analysis_id"]: a["factor"] for a in n_corrected["report"]["analyses"]}["p"]
    for aid in N_SD:
        old = query_store(stored_n).analysis(aid)
        new = query_store(n_corrected["path"]).analysis(aid)
        np.testing.assert_array_equal(new["z"], old["z"])
        np.testing.assert_array_equal(new["eaf"], old["eaf"])
        expected = old["se"] * (factor if aid == "p" else 1.0)
        np.testing.assert_allclose(new["se"], expected, rtol=0 if aid != "p" else 2**-11)
    assert validate_store(n_corrected["path"]).ok


def test_a_corrected_line_is_read_back_and_told_from_the_other_three(
    n_corrected: dict[str, Any]
) -> None:
    record = _manifest(n_corrected["path"])["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    (line,) = record["analyses"]
    assert set(line) - effect_rescale.LINE_KEYS == {
        "implied_sd", "implied_sd_at_sample_size", "implied_sd_all_frequencies",
        "stored_n_evidence"}
    assert set(line["implied_sd"]) == {"sd", "dispersion", "cells", "n", "maf_min"}
    assert set(line["implied_sd_all_frequencies"]) == {"sd", "dispersion", "cells", "n"}

    def without(key: str, inner: str = "implied_sd") -> dict[str, Any]:
        return {**line, inner: {k: v for k, v in line[inner].items() if k != key}}

    every = line["implied_sd_all_frequencies"]
    for broken in (
        without("n"), without("maf_min"), without("n", "implied_sd_all_frequencies"),
        {**line, "basis": "divide_sd"}, {**line, "stored_n_evidence": ""},
        {k: v for k, v in line.items() if k != "implied_sd_at_sample_size"},
        {k: v for k, v in line.items() if k != "implied_sd_all_frequencies"},
        {**line, "implied_sd": {**line["implied_sd"], "n": {"min": 4000}}},
        {**line, "implied_sd": {**line["implied_sd"], "maf_min": 0.0}},
        {**line, "implied_sd": {**line["implied_sd"], "maf_min": "0.1"}},
        {**line, "implied_sd_at_sample_size": line["implied_sd"]},
        {**line, "implied_sd_all_frequencies": {**every, "cells": line["implied_sd"]["cells"] - 1}},
    ):
        assert effect_rescale.record_faults({**record, "analyses": [broken]}), broken


@pytest.mark.parametrize("rows, message", [
    ([("q", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE)],
     r"'q': correct_sd: at each cell's own N its implied SD 1.01\d* is within \d+% of 1"),
    ([("r", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE)],
     r"'r': correct_sd: the release holds no per-variant N for it"),
    ([("w", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE)],
     r"'w': correct_sd: its original_sd_method 'declared_standardised' is no SD estimated"),
    ([("p", "correct_sd", "log_or", "1", "1", "s", "r", "", EVIDENCE)],
     "correct_sd gives sd only"),
    # Loh's BOLT-LMM studies record the effective N in their file's n: there the stored N
    # is the wrong one, which the numbers cannot always tell; the reviewer states why not.
    ([("p", "correct_sd", "sd", "", "", "s", "r")], r"'p': correct_sd needs the stored_n_evidence"),
    ([("p", "correct_sd", "sd", "", "", "s", "r", "", "n is the effective N")],
     r"'p': correct_sd: stored_n_evidence 'n is the effective N' says"),
    ([("p", "correct_sd", "sd", "", "", "s", "r", "", "BOLT-LMM Neff")], "says"),
    ([("p", "correct_sd", "sd", "", "", "s", "r", "metres", EVIDENCE)],
     "source_unit is stated for divide_sd or undo_estimate only, not correct_sd"),
    ([("q", "undo_sd", "log_or", "1", "1", "s", "r", "", EVIDENCE)],
     "stored_n_evidence is stated for correct_sd only, not undo_sd"),
    ([("q", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE),
      ("r", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE),
      ("w", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE)], r"'q': .*; 'r': .*; 'w': "),
    # A typed n is for an Analysis whose per-variant N the release does not keep, whole.
    ([("p", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE, "5000")],
     r"'p': correct_sd: the release holds per-variant N for it: the table's n 5000 is for "),
    *[([("r", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE, typed)],
       rf"'r': correct_sd: the table's n {typed!r} is no whole number of people")
      for typed in ("5,000", "0", "5000.5", "-5000", "n/a")],
    ([("q", "undo_sd", "log_or", "1", "1", "s", "r", "", "", "5000")],
     "n is typed for correct_sd only, not undo_sd"),
    ([("w", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE, "5000")],
     r"'w': correct_sd: its original_sd_method 'declared_standardised' is no SD estimated"),
    # A typed n is the file's one N, as its evidence states it: GCST90013422 typed 39,410
    # where its evidence says 19,705 planned 0.747 for 1.056, a correction reversed (N2
    # review round 1). Half of it, or the evidence's other figures, are not it either.
    *[([("r", "correct_sd", "sd", "", "", "s", "r", "", TYPED_EVIDENCE, typed)],
       rf"'r': correct_sd: the table's n {int(typed):,} is not a number its stored_n_evidence "
       r"states \(5,000, 20,000\)")
      for typed in ("10000", "2500", "4000")],
    ([("r", "correct_sd", "sd", "", "", "s", "r", "", "one n; it gives an SD of 1.06", "1")],
     r"the table's n 1 is not a number its stored_n_evidence states \(none\)"),  # a decimal's
    # ... and no more people than the release records for the study: N_RECORDED is 20,000.
    ([("r", "correct_sd", "sd", "", "", "s", "r", "", "one n of 40,000 throughout", "40000")],
     r"'r': correct_sd: the table's n 40,000 is more than the 20,000 people the release "
     r"records for the study \(sample_size\)"),
    # Equal to it, the N stands, and the evidence must say the fault is the frequencies.
    ([("r", "correct_sd", "sd", "", "", "s", "r", "", "one n of 20,000 throughout", "20000")],
     r"'r': correct_sd: the table's n 20,000 is the study's recorded sample_size, so the N "
     r"the SD was estimated at stands; its stored_n_evidence must say the fault is the allele "
     r"frequencies"),
])  # fmt: skip
def test_a_correct_sd_row_the_release_contradicts_is_refused_by_name(
    stored_n: Path, tmp_path: Path, rows: list[tuple[str, ...]], message: str
) -> None:
    with pytest.raises(EffectRescaleRefusal, match=message):
        rescale_effects(stored_n, write_table(tmp_path / "bad.tsv", rows), plan_only=True)


def test_a_typed_n_is_held_to_the_totals_a_release_records(
    stored_n: Path, tmp_path: Path
) -> None:
    """Where the release holds both counts, a typed n is held to them too: `r` recorded as
    2,000 cases and 2,000 controls cannot hold one N of 5,000. Recorded as 5,000 people, a
    typed 5,000 is its total: the N stands and the SD's fault is the frequencies it was
    estimated over, rare variants' SEs inflated five times (GCST90824165, whose file has no
    n), which its evidence says; it is measured above the floor at that N."""
    release = copied(stored_n, tmp_path)
    rows = read_analyses(release / "analyses.tsv").rows
    assert rows[[r["analysis_id"] for r in rows].index("r")]["sample_size"] == "20000"
    write_analysis_columns(release / "analyses.tsv", {
        key: ["2000" if r["analysis_id"] == "r" else r.get(key, "") for r in rows]
        for key in ("n_cases", "n_controls")})
    table = write_table(tmp_path / "t.tsv", [TYPED_ROWS[0]])
    with pytest.raises(EffectRescaleRefusal, match=r"'r': correct_sd: the table's n 5,000 is "
                       r"more than the 4,000 people .* \(n_cases and n_controls\)"):
        rescale_effects(release, table, plan_only=True)
    write_analysis_columns(release / "analyses.tsv", {
        "n_cases": [r.get("n_cases", "") if r["analysis_id"] != "r" else "" for r in rows],
        "n_controls": [r.get("n_controls", "") if r["analysis_id"] != "r" else "" for r in rows],
        "sample_size": ["5000" if r["analysis_id"] == "r" else r["sample_size"] for r in rows]})
    frequency = ("no n column; the recorded total of 5,000 is right, and rare variants' larger "
                 "SEs pulled the SD up: above 10% frequency it is half")
    for evidence, refused in (("one n of 5,000 throughout", "must say the fault is the allele "
                               "frequencies"), (frequency, None)):
        table = write_table(tmp_path / "t.tsv", [
            ("r", "correct_sd", "sd", "", "", "s", "r", "", evidence, "5000")])
        if refused:
            with pytest.raises(EffectRescaleRefusal, match=refused):
                rescale_effects(release, table, plan_only=True)
            continue
        (line,) = rescale_effects(release, table, plan_only=True).analyses
        assert line.implied is not None and line.implied.at_sample_size is not None
        assert line.implied.sd == pytest.approx(0.5, rel=3e-3)
        assert line.implied.at_sample_size.sd == line.implied.sd, "measured at the total"
        assert line.implied.all_frequencies is not None
        assert line.implied.all_frequencies.sd > 1.01 * line.implied.sd, "rare variants pull it"
        assert line.factor == pytest.approx(1 / 0.5, rel=3e-3)


TYPED_ROWS = [(aid, "correct_sd", "sd", "", "", "PMID 7", "SD estimated at 20,000", "",
               f"one n throughout; {aid}'s paper gives 5,000", "5000") for aid in "ro"]


@pytest.fixture(scope="module")
def n_typed(stored_n: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """`r` and `o` corrected by the n their table types: the release keeps no per-variant N
    for either, `r`'s being one N throughout and `o`'s column opted out."""
    root = tmp_path_factory.mktemp("n-typed")
    table = write_table(root / "table.tsv", [P_ROW, *TYPED_ROWS])
    result = CliRunner().invoke(app, [
        OPERATION, str(stored_n), str(table), "--into", str(root / "fixed"), "--n-workers", "2",
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    return {"path": root / "fixed", "report": json.loads(result.stdout), "table": table}


def test_correct_sd_measures_by_a_typed_n_where_the_release_keeps_none(
    stored_n: Path, n_typed: dict[str, Any]
) -> None:
    """At the typed 5,000 `r`'s and `o`'s cells imply 0.5, as `p`'s do at their own N, and
    the same limits hold; the line records the n as typed, and the N it measured by."""
    lines = {a["analysis_id"]: a for a in n_typed["report"]["analyses"]}
    rows, was = _rows(n_typed["path"]), _rows(stored_n)
    for aid in "ro":
        line = lines[aid]
        assert line["implied_sd"]["sd"] == pytest.approx(0.5, rel=3e-3)
        keep, _ = _measured_cells(stored_n, aid, own_n=False)
        assert line["implied_sd"]["cells"] == int(keep.sum()), "every common cell, at the one n"
        assert line["implied_sd_all_frequencies"]["cells"] == N_ROWS
        assert line["implied_sd_all_frequencies"]["n"] == line["implied_sd"]["n"]
        assert line["implied_sd"]["n"] == {"min": 5000, "median": 5000.0, "max": 5000}
        assert line["implied_sd_at_sample_size"]["sd"] == pytest.approx(1.0, rel=3e-3)
        assert line["n"] == "5000"
        assert line["factor"] == 2.4 / float(rows[aid]["original_sd"])
        assert float(rows[aid]["original_sd"]) == pytest.approx(1.2, rel=3e-3)
        assert rows[aid]["sample_size"] == was[aid]["sample_size"] == "20000"
    assert lines["p"]["n"] is None, "a line measured at its stored N types none"
    for aid in N_SD:
        old = query_store(stored_n).analysis(aid)
        new = query_store(n_typed["path"]).analysis(aid)
        factor = lines[aid]["factor"] if aid in lines else 1.0
        np.testing.assert_allclose(new["se"], old["se"] * factor,
                                   rtol=2**-11 if aid in lines else 0)
    assert validate_store(n_typed["path"]).ok


def test_a_typed_line_is_read_back_and_held_to_its_n(n_typed: dict[str, Any]) -> None:
    record = _manifest(n_typed["path"])["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    line = {a["analysis_id"]: a for a in record["analyses"]}["r"]
    assert set(line) - effect_rescale.LINE_KEYS == {
        "implied_sd", "implied_sd_at_sample_size", "implied_sd_all_frequencies",
        "stored_n_evidence", "n"}
    other = {"min": 4000, "median": 5000.0, "max": 6000}
    for broken in (
        {**line, "n": "5001"}, {**line, "n": 5000}, {**line, "n": ""}, {**line, "n": "5,000"},
        {**line, "implied_sd": {**line["implied_sd"], "n": other}},
        {**line, "implied_sd_all_frequencies": {**line["implied_sd_all_frequencies"],
                                                "n": other}},
        {**line, "basis": "divide_sd"},
    ):
        assert effect_rescale.record_faults({**record, "analyses": [broken]}), broken


def _spliced_with_an_add(genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`hybrid_sample_size_study`'s completed Hybrid with an Increment spliced in: `added`
    holds three observed cells in the Dense Component (N 4,000, 4,500 and 4,700), two
    imputed ones, and one observed in the Overflow (N 4,800), its index after SOURCE's;
    `const`, a kept SOURCE Analysis, holds one N throughout and keeps none. Each was
    divided by an SD of 0.5 a build estimated at the recorded 10,000."""
    from tests.hybrid_sample_size_study import _completed, build_study, write_study
    from tests.test_cpra_completion import _project_on_the_first_eigenvector
    from tests.test_hybrid_sample_size_splice import ADDED, _increment, _spliced

    _project_on_the_first_eigenvector(monkeypatch)
    built = tmp_path / "built"
    built.mkdir()
    store = build_study(built, genome, write_study(built))
    source = _completed(store, tmp_path, genome)
    increment, record = _increment(source, store, tmp_path, genome, monkeypatch,
                                   {"added": ADDED})
    result = _spliced(source, increment, record, genome, tmp_path)
    assert result.exit_code == 0, (result.output, result.exception)
    spliced = tmp_path / "spliced"
    rows = read_analyses(spliced / "analyses.tsv").rows
    estimated = {"original_sd": "0.5", "original_sd_dispersion": "0.01",
                 "original_sd_method": "estimated_from_source_maf"}
    write_analysis_columns(spliced / "analyses.tsv", {
        column: [value if r["analysis_id"] in ("added", "const") else r[column] for r in rows]
        for column, value in estimated.items()})
    return spliced


def test_correct_sd_corrects_an_analysis_a_splice_added_in_both_components(
    genome: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Analysis a splice added is measured by its own column of the spliced Dense grid,
    under its new index, and every SE of it, the Overflow's and the imputed cells' too, takes
    the factor; a kept Analysis keeping no per-variant N is measured by the n typed for it.
    The study holds a handful of cells: the floor of 100 is not this test's."""
    spliced = _spliced_with_an_add(genome, tmp_path, monkeypatch)
    rows = _rows(spliced)
    assert (rows["added"]["analysis_index"], rows["added"]["sample_size_scope"]) == (
        "5", "variant_level"), "fixture: the add's index is after SOURCE's, and it keeps N"
    assert 5 in _manifest(spliced / "dense")["encoding"]["n_grid"]["analysis_index"]
    assert rows["const"]["sample_size_scope"] == "analysis_level"
    before = {aid: query_store(spliced).analysis(aid) for aid in rows}
    added = before["added"]
    assert list(added["association_status"]) == ["observed"] * 3 + ["imputed"] * 2 + [
        "observed"], "fixture: three observed Dense cells, two imputed, one Overflow"
    assert list(added["n"][[0, 1, 2, 5]]) == [4000, 4500, 4700, 4800]
    monkeypatch.setattr(effect_rescale, "MIN_IMPLIED_CELLS", 2)
    table = write_table(tmp_path / "t.tsv", [
        ("added", "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE),
        ("const", "correct_sd", "sd", "", "", "s", "r", "", "one n of 5,000 throughout", "5000")])
    run = rescale_effects(spliced, table, into=tmp_path / "fixed", n_workers=2)
    lines = {a.analysis_id: a for a in run.analyses}
    implied = lines["added"].implied
    assert implied is not None and implied.n is not None
    assert (implied.cells, implied.n.as_dict()) == (
        3, {"min": 4000, "median": 4500.0, "max": 4700}), "its Dense observed cells, own N"
    se, eaf = added["se"][:3].astype(float), added["eaf"][:3].astype(float)
    assert implied.sd == pytest.approx(
        float(np.median(se * np.sqrt(2 * eaf * (1 - eaf) * added["n"][:3]))), rel=1e-6)
    assert lines["const"].implied is not None and lines["const"].implied.n is not None
    assert lines["const"].implied.n.as_dict() == {"min": 5000, "median": 5000.0, "max": 5000}
    after = {aid: query_store(tmp_path / "fixed").analysis(aid) for aid in rows}
    for aid in rows:
        factor = lines[aid].factor if aid in lines else 1.0
        np.testing.assert_array_equal(after[aid]["z"], before[aid]["z"])
        np.testing.assert_allclose(after[aid]["se"], before[aid]["se"] * factor,
                                   rtol=2**-10 if aid in lines else 0)
    assert lines["added"].factor == pytest.approx(1 / implied.sd, rel=1e-3)
    assert validate_store(tmp_path / "fixed").ok


def test_correct_sd_rows_that_cannot_be_measured_are_refused_with_every_other(
    stored_n: Path, tmp_path: Path
) -> None:
    """`p`'s frequencies are a panel's; `q`'s SD was estimated from one; `o`'s N column was
    opted out (ADR 0117 decision 6), its reason named; `u` is an interaction test, whose SE
    depends on how common its exposure is too; `zz` is not in the release."""
    release = copied(stored_n, tmp_path)
    rows = read_analyses(release / "analyses.tsv").rows
    write_analysis_columns(release / "analyses.tsv", {
        "eaf_source": ["reference_panel" if r["analysis_id"] == "p" else "" for r in rows],
        "original_sd_method": ["estimated_from_reference_maf" if r["analysis_id"] == "q"
                               else r["original_sd_method"] for r in rows],
        "analysis_label": ["HDL x anxiety interaction (1df test)" if r["analysis_id"] == "u"
                           else r["analysis_label"] for r in rows],
    })  # fmt: skip
    table = write_table(tmp_path / "t.tsv", [
        P_ROW, *[(aid, "correct_sd", "sd", "", "", "s", "r", "", EVIDENCE) for aid in "qou"],
        ("zz", "label_only", "sd", "", "", "s", "r")])
    with pytest.raises(EffectRescaleRefusal) as refused:
        rescale_effects(release, table, plan_only=True)
    said = str(refused.value)
    assert "'p': correct_sd: its eaf_source is reference_panel" in said
    assert "'q': correct_sd: its original_sd_method 'estimated_from_reference_maf'" in said
    assert ("'o': correct_sd: its N column was opted out (n column holds a count of studies)"
            in said)
    assert ("'u': correct_sd: its analysis_label 'HDL x anxiety interaction (1df test)' names "
            "an interaction or joint test") in said
    assert "'zz' is not in the release" in said


PANEL = {"ld_panel_id": "OGL-00007", "ancestry": "EUR"}
PANEL_EVIDENCE = ("file n is each variant's total N; its frequencies are OGL-00007's, the "
                  "EUR panel, as the study is")


def _panel_release(stored_n: Path, tmp_path: Path, *, completion: dict[str, str] | None,
                   ancestry: str = "EUR") -> Path:
    """`p` given a panel's frequencies, as a build does a study that reported none (ADR
    0123): its `eaf_source`, its SD's tier, its assigned ancestry and its orientation
    unverified; and the release's manifest the panel it was completed on
    (`provenance.completion`), where one is given."""
    release = copied(stored_n, tmp_path)
    rows = read_analyses(release / "analyses.tsv").rows
    mine = {"eaf_source": "reference_panel", "original_sd_method": "estimated_from_reference_maf",
            "assigned_ancestry": ancestry, "eaf_orientation": "unverified"}
    write_analysis_columns(release / "analyses.tsv", {
        key: [value if r["analysis_id"] == "p" else r.get(key, "") if key != "original_sd_method"
              else r[key] for r in rows] for key, value in mine.items()})
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["provenance"]["eaf_orientation"]["analyses"]:
        if entry["analysis_id"] == "p":
            entry["outcome"] = "unverified"
    if completion is not None:
        manifest["provenance"]["completion"] = {**manifest["provenance"].get("completion", {}),
                                                **completion}
    (release / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return release


def test_correct_sd_measures_a_panels_frequencies_of_the_studys_ancestry_where_flat(
    stored_n: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The orchestrator's ruling of 28 December 2026 (ADR 0122 decision 28): an SD estimated
    from a panel's frequencies is corrected from the cells that hold them where the panel the
    release was completed on is of the study's assigned ancestry, the evidence names it, and
    the SD is flat across frequency bands within 2%, each band recorded on the line; refused
    otherwise, case by case."""
    release = _panel_release(stored_n, tmp_path / "a", completion=PANEL)
    row = ("p", "correct_sd", "sd", "", "", "PMID 5", "SD estimated at 20,000", "", PANEL_EVIDENCE)
    run = rescale_effects(release, write_table(tmp_path / "t.tsv", [row]), into=tmp_path / "fixed")
    (plan,) = run.analyses
    assert plan.implied is not None and plan.implied.sd == pytest.approx(0.5, rel=3e-3)
    assert plan.after["original_sd_method"] == "estimated_from_reference_maf", "its tier stands"
    record = _manifest(tmp_path / "fixed")["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    (line,) = record["analyses"]
    assert line["frequency_panel"] == PANEL
    bands = line["implied_sd_by_frequency"]
    assert bands["within"] == 0.02
    assert [(b["maf_min"], b["maf_max"]) for b in bands["bands"]] == [
        (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]
    assert sum(b["cells"] for b in bands["bands"]) == line["implied_sd"]["cells"]
    assert max(abs(b["sd"] / line["implied_sd"]["sd"] - 1) for b in bands["bands"]) < 0.02
    assert validate_store(tmp_path / "fixed").ok
    first = bands["bands"][0]
    for broken in (
        {k: v for k, v in line.items() if k != "frequency_panel"},
        {k: v for k, v in line.items() if k != "implied_sd_by_frequency"},
        {**line, "frequency_panel": {"ld_panel_id": "OGL-00007"}},
        {**line, "implied_sd_by_frequency": {**bands, "bands": bands["bands"][1:]}},
        {**line, "implied_sd_by_frequency": {**bands, "within": 0.0001}},
        {**line, "implied_sd_by_frequency": {**bands, "bands": [
            {**first, "cells": first["cells"] + 1}, *bands["bands"][1:]]}},
        {**line, "implied_sd_by_frequency": {**bands, "bands": [
            {**first, "maf_min": 0.05}, *bands["bands"][1:]]}},
    ):
        assert effect_rescale.record_faults({**record, "analyses": [broken]}), broken
    for case, where, evidence, refused in (
        ("no panel recorded", _panel_release(stored_n, tmp_path / "b", completion=None),
         PANEL_EVIDENCE, "the release records no panel it was completed on"),
        ("another ancestry", _panel_release(stored_n, tmp_path / "c", completion=PANEL,
                                            ancestry="AFR"),
         PANEL_EVIDENCE, "of EUR ancestry, and its assigned_ancestry is 'AFR'"),
        ("evidence silent", release, EVIDENCE,
         "its stored_n_evidence does not say so: it must name OGL-00007 and EUR"),
        ("evidence half", release, EVIDENCE + "; OGL-00007", "it must name EUR"),
    ):
        table = write_table(tmp_path / "t.tsv", [(*row[:-1], evidence)])
        with pytest.raises(EffectRescaleRefusal, match=refused):
            rescale_effects(where, table, plan_only=True)
        assert case
    monkeypatch.setattr(effect_rescale, "PANEL_FLAT_WITHIN", 1e-4)
    with pytest.raises(EffectRescaleRefusal, match=r"'p': correct_sd: its frequencies are "
                       r"OGL-00007's, and the SD they imply \(0.5\d*\) is not flat across "
                       r"frequency bands within 0%, each from at least 100 cells: 0.\d+ between"):
        rescale_effects(release, write_table(tmp_path / "t.tsv", [row]), plan_only=True)


def test_correct_sd_refuses_too_few_cells_and_an_unstable_estimate(
    stored_n: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounds `divide_sd` keeps, over the cells above the frequency floor: `p` has 2,940
    cells with an N, fewer of them common, and a dispersion, in its trait's units as the
    build's check is, of 2.4 times about 0.03."""
    table = write_table(tmp_path / "t.tsv", [P_ROW])
    common = int(_measured_cells(stored_n, "p", own_n=True)[0].sum())
    monkeypatch.setattr(effect_rescale, "MIN_IMPLIED_CELLS", common + 1)
    with pytest.raises(EffectRescaleRefusal, match=(
            rf"'p': correct_sd: {common} observed cells with a minor allele frequency of at "
            r"least 10% give no implied SD")):
        rescale_effects(stored_n, table, plan_only=True)
    monkeypatch.setattr(effect_rescale, "MIN_IMPLIED_CELLS", 100)
    monkeypatch.setattr(effect_rescale, "DISPERSION_MAX", 0.01)
    with pytest.raises(EffectRescaleRefusal, match=r"'p': correct_sd: .*dispersion 0.0\d+"):
        rescale_effects(stored_n, table, plan_only=True)


def test_a_table_without_a_source_unit_may_state_stored_n_evidence(
    stored_n: Path, tmp_path: Path
) -> None:
    path = tmp_path / "t.tsv"
    row = [*P_ROW[:7], EVIDENCE]
    path.write_text("\t".join([*TABLE_COLUMNS, "stored_n_evidence"]) + "\n" + "\t".join(row)
                    + "\n")
    (plan,) = rescale_effects(stored_n, path, plan_only=True).analyses
    assert plan.factor == pytest.approx(2.0, rel=3e-3)


#: The side tables of `stored_n`'s grid a decode looks cells up in: each stored again in
#: chunks of 4 entries, so a chunk read twice cannot hide in one.
SIDE_TABLES = ("eaf_exception", "se_exception", "z_overflow")


def test_the_stored_n_estimate_reads_each_window_once_with_its_n(
    stored_n: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One read of each window of the grid, `z`, `se`, `eaf` and the `n` columns together,
    for every Analysis measured, whichever basis measures it; and each chunk of the side
    tables a decode looks cells up in (EAF and SE exceptions, Z overflow) read once in all,
    by one worker, each window handed its own entries: a window's lookups bisected each
    table on disk, in every worker, and read the same chunks again for every window (701 MB
    for 17 MB on OGS-00011, N2 review round 1)."""
    from read_counts import counted_reads, rechunked

    from opengwasdb.store import implied_sd

    reads: list[tuple[int, int]] = []
    real = implied_sd._Window.band

    def counted(self: Any, r0: int, r1: int, *tables: Any) -> Any:
        reads.append((r0, r1))
        return real(self, r0, r1, *tables)

    monkeypatch.setattr(implied_sd._Window, "band", counted)
    rows = read_analyses(stored_n / "analyses.tsv").rows
    release = copied(stored_n, tmp_path)
    rechunked(release, (1000, 6), (500, 6), planes=("z", "se", "eaf", "n"),
              group_path="data.zarr")
    rechunked(release, (1000,), (500,), planes=("eaf_baseline",), group_path="data.zarr")
    group = zarr.open_group(release / "data.zarr", mode="r")
    stored = [f"{table}_{part}" for table in SIDE_TABLES for part in ("index", "value")
              if group[f"{table}_index"].shape[0]]  # the fixture's Z overflow holds none
    rechunked(release, (16,), (4,), planes=tuple(stored), group_path="data.zarr")
    group = zarr.open_group(release / "data.zarr", mode="r")
    assert all(group[f"{table}_{part}"].chunks == (4,) and group[f"{table}_index"].shape[0] > 8
               for table in SIDE_TABLES[:2] for part in ("index", "value")), "fixture: chunks"
    write_analysis_columns(release / "analyses.tsv", {  # `w` at 5,000 implies about 0.5
        "sample_size": ["5000" if r["analysis_id"] == "w" else r["sample_size"] for r in rows]})
    table = write_table(tmp_path / "t.tsv", [
        P_ROW, ("w", "divide_sd", "sd", "", "", "s", "r", UNIT)])
    unread = rescale_effects(release, table, plan_only=True, n_workers=1)
    assert sorted(reads) == [(lo, lo + 500) for lo in range(0, N_ROWS, 500)]
    with counted_reads(monkeypatch, tmp_path / "reads", rendezvous=2) as counts:
        run = rescale_effects(release, table, plan_only=True, n_workers=2)
    # Each chunk of each table read once, by one worker; no window's worker reads one (the
    # SE bound's own pass reduces the EAF values once more, in processes of its own).
    windows = counts.processes(release, "data.zarr/z")
    assert len(windows) == 2, "fixture: the windows read on two workers"
    for table in SIDE_TABLES:
        index, value = (f"data.zarr/{table}_{part}" for part in ("index", "value"))
        readers = counts.processes(release, index)
        chunks = -(-zarr.open_array(release / index, mode="r").shape[0] // 4)
        for part in (index, value):
            read = counts.chunk_reads(release, part, processes=readers)
            assert sorted(read.values()) == [1] * chunks, (part, read)
        assert not readers & windows and os.getpid() not in readers, (table, readers)
    implied = {a.analysis_id: a.implied for a in run.analyses}
    assert implied["p"] is not None and implied["p"].n is not None
    assert implied["w"] is not None and implied["w"].n is None
    assert [a.implied for a in run.analyses] == [a.implied for a in unread.analyses]


# ── undo_estimate: an effect per SD at its source, divided again by an estimate ──────────
#
# `stored_n` with `p` and `r` given an `original_sd` of 1.05, as a build that estimated it
# wrote, though their effects were per SD at source (opengwasdb-stores#643, the 129):
# - `r` holds one N of 5,000 throughout and records 20,000: at the recorded 20,000 its
#   stored cells imply 1.0 above the frequency floor, so undone they imply 1.05, within 15%;
# - `p` keeps its N per variant, 4,000 to 6,000: at its own N its cells imply 0.5, so undone
#   they imply 0.525, which a row may undo only with a stated reason.

UNDONE_SD = "1.05"
PER_SD_UNIT = "residuals inverse-normal transformed before the model"
NUMERIC_ARGUMENT = ("its file cannot be in mg/dL, with an SD of 1.05, and its effects match "
                    "ieu-a-835's per SD to 2%")


def undo_row(analysis_id: str, **columns: str) -> dict[str, str]:
    return named_row(analysis_id, "undo_estimate", **{
        "sd_to_undo": UNDONE_SD, "source_unit": PER_SD_UNIT, **columns})


@pytest.fixture(scope="module")
def per_sd(stored_n: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    release = copied(stored_n, tmp_path_factory.mktemp("per-sd"))
    rows = read_analyses(release / "analyses.tsv").rows
    write_analysis_columns(release / "analyses.tsv", {
        "original_sd": [UNDONE_SD if r["analysis_id"] in "pr" else r["original_sd"]
                        for r in rows]})
    return release


def test_undo_estimate_multiplies_by_the_releases_own_sd_and_declares_it_standardised(
    per_sd: Path, tmp_path: Path
) -> None:
    """`r`'s SE is multiplied by the SD the release says it was divided by, exactly, and it
    is labelled as a build of a source per SD writes it; its undone cells, measured at the
    N it ends with (its recorded 20,000, typed), imply 1.05."""
    run = rescale_effects(per_sd, write_named(tmp_path / "t.tsv", [undo_row("r")]),
                          into=tmp_path / "fixed")
    (plan,) = run.analyses
    assert plan.factor == float(UNDONE_SD)
    assert plan.implied is not None and plan.implied.n is not None
    assert plan.implied.sd == pytest.approx(1.0, rel=3e-3)
    assert plan.implied.n.as_dict() == {"min": 20000, "median": 20000.0, "max": 20000}
    rows, was = _rows(tmp_path / "fixed"), _rows(per_sd)
    assert rows["r"] == {**was["r"], "original_sd": "", "original_sd_dispersion": "",
                         "original_sd_method": "declared_standardised",
                         "original_effect_scale": "sd"}
    for aid in N_SD:
        old, new = query_store(per_sd).analysis(aid), query_store(tmp_path / "fixed").analysis(aid)
        np.testing.assert_array_equal(new["z"], old["z"])
        np.testing.assert_allclose(new["se"], old["se"] * (plan.factor if aid == "r" else 1.0),
                                   rtol=2**-11 if aid == "r" else 0)
        assert aid == "r" or rows[aid] == was[aid]
    assert validate_store(tmp_path / "fixed").ok
    record = _manifest(tmp_path / "fixed")["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    (line,) = record["analyses"]
    assert set(line) - effect_rescale.LINE_KEYS == {"implied_sd", "source_unit"}
    assert (line["from"]["original_sd"], line["source_unit"]) == (UNDONE_SD, PER_SD_UNIT)
    unsaid = {k: v for k, v in line.items() if k != "source_unit"}
    for broken in (unsaid, {**line, "numeric_argument": NUMERIC_ARGUMENT},
                   {**line, "factor": 1.5}, {**line, "beyond_tolerance": ""},
                   {**line, "implied_sd": {"sd": 1.0}},
                   {**line, "to": {**line["to"], "original_sd_method": "binary_trait"}}):
        assert effect_rescale.record_faults({**record, "analyses": [broken]}), broken


def test_undo_estimate_takes_a_numeric_argument_or_a_reason_beyond_its_guard(
    per_sd: Path, tmp_path: Path
) -> None:
    """Thirty of OGS-00011's rest on numbers alone, with no wording from the paper: the row
    states its argument, and the line records it as such. `p` undone implies 0.525 at its
    own N: undone only with the reason the row states, which the line records."""
    table = write_named(tmp_path / "t.tsv", [
        undo_row("r", source_unit="", numeric_argument=NUMERIC_ARGUMENT),
        undo_row("p", beyond_tolerance="conditional on parental genotypes, which inflates SEs")])
    rescale_effects(per_sd, table, into=tmp_path / "fixed")
    record = _manifest(tmp_path / "fixed")["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    lines = {line["analysis_id"]: line for line in record["analyses"]}
    assert set(lines["r"]) - effect_rescale.LINE_KEYS == {"implied_sd", "numeric_argument"}
    assert lines["r"]["numeric_argument"] == NUMERIC_ARGUMENT
    assert set(lines["p"]) - effect_rescale.LINE_KEYS == {
        "implied_sd", "source_unit", "beyond_tolerance"}
    assert lines["p"]["implied_sd"]["sd"] == pytest.approx(0.5, rel=3e-3)
    assert 4000 <= lines["p"]["implied_sd"]["n"]["min"] < 4100, "at each cell's own N"
    assert lines["p"]["implied_sd"]["n"]["max"] > 5900


@pytest.mark.parametrize("row, message", [
    # GCST90239655's listed SD (1.24335) was the release's before the correction of the 114,
    # which moved it to 1.10438: the undo takes the release's own, and refuses another.
    (undo_row("r", sd_to_undo="1.24335"),
     r"'r': undo_estimate: its sd_to_undo 1.24335 is not the release's original_sd 1.05"),
    (undo_row("r", sd_to_undo=""), r"'r': undo_estimate needs the sd_to_undo"),
    (undo_row("r", source_unit=""),
     r"'r': undo_estimate needs the source's wording \(source_unit\) or a numeric_argument"),
    (undo_row("r", source_unit="mg/dL"),
     r"'r': undo_estimate: source_unit 'mg/dL' does not say the trait was standardised"),
    # Words that negate it say the opposite (review of 6276b5b5).
    (undo_row("r", source_unit="unstandardised mg/dL, not normalised"),
     r"'r': undo_estimate: source_unit 'unstandardised mg/dL, not normalised' does not say"),
    (undo_row("r", source_unit="non-standardized concentration"),
     r"'r': undo_estimate: source_unit 'non-standardized concentration' does not say"),
    (undo_row("r", source_unit="", numeric_argument="its effects match a per-SD study's"),
     r"'r': undo_estimate: its numeric_argument .* states no number"),
    (undo_row("r", numeric_argument=NUMERIC_ARGUMENT),
     r"'r': undo_estimate states one of source_unit and numeric_argument, not both"),
    (undo_row("w"), r"'w': undo_estimate: a 'sd' Analysis with original_sd_method "
                    r"'declared_standardised' was not divided by an estimated SD"),
    (undo_row("p"), r"'p': undo_estimate: undone, its cells imply an SD of 0.52\d* at N 4,0\d\d "
                    r"to [56],\d{3}, \d+% from 1 \(more than 15%\): beyond_tolerance must say why"),
    # The N a row ends with is applied first: at 5,000, `r`'s undone cells imply 0.525.
    (undo_row("r", sample_size="5000", sample_size_evidence="one n of 5,000 in its file"),
     r"'r': undo_estimate: undone, its cells imply an SD of 0.52\d* at N 5,000"),
    (undo_row("r", beyond_tolerance="a reason"),
     r"'r': undo_estimate: undone, its cells imply an SD of 1.05\d* .* within 15% of 1: "
     r"beyond_tolerance has nothing to explain"),
    (named_row("p", "correct_sd", source_unit="", stored_n_evidence=EVIDENCE,
               numeric_argument=NUMERIC_ARGUMENT),
     "numeric_argument is stated for undo_estimate only, not correct_sd"),
    (named_row("p", "correct_sd", stored_n_evidence=EVIDENCE, beyond_tolerance="why"),
     "beyond_tolerance is stated for undo_estimate only, not correct_sd"),
    (named_row("p", "correct_sd", stored_n_evidence=EVIDENCE, sd_to_undo="2.4"),
     "sd_to_undo is stated for undo_estimate only, not correct_sd"),
])  # fmt: skip
def test_an_undo_estimate_row_its_release_contradicts_is_refused_by_name(
    per_sd: Path, tmp_path: Path, row: dict[str, str], message: str
) -> None:
    with pytest.raises(EffectRescaleRefusal, match=message):
        rescale_effects(per_sd, write_named(tmp_path / "t.tsv", [row]), plan_only=True)


def test_undo_estimate_refuses_an_interaction(per_sd: Path, tmp_path: Path) -> None:
    """An interaction's effect is not per SD of the trait, whatever its SE implies: its
    units as reported are another scale's, not `undo_estimate` to `sd`'s."""
    release = copied(per_sd, tmp_path)
    rows = read_analyses(release / "analyses.tsv").rows
    write_analysis_columns(release / "analyses.tsv", {"analysis_label": [
        "Urate x BMI interaction" if r["analysis_id"] == "r" else r["analysis_label"]
        for r in rows]})
    with pytest.raises(EffectRescaleRefusal, match=r"'r': undo_estimate: its analysis_label "
                       r"'Urate x BMI interaction' names an interaction or joint test"):
        rescale_effects(release, write_named(tmp_path / "t.tsv", [undo_row("r")]),
                        plan_only=True)


# ── The recorded N: on any row, and alone by `sample_size_only` ───────────────────────────
#
# `hybrid_sample_size_study`'s Reference-Completed 0.4.0 Hybrid: `const` and `notn` are
# `analysis_level`, their `completion_reference_n` their `sample_size` of 10,000; `vary`
# keeps its N per variant, in its cells.

N_EVIDENCE = "the paper's Table 1 gives 8,000"


@pytest.fixture(scope="module")
def completed_study(genome: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.hybrid_sample_size_study import _completed, build_study, write_study

    root = tmp_path_factory.mktemp("completed-study")
    built = root / "built"
    built.mkdir()
    return _completed(build_study(built, genome, write_study(built)), root, genome)


def test_sample_size_only_moves_the_recorded_n_with_its_reference_n_and_no_cell(
    completed_study: Path, tmp_path: Path
) -> None:
    """An `analysis_level` Analysis's imputed cells do not depend on its N (the reference N
    cancels from their beta and SE), so only `sample_size` moves, and with it the
    `completion_reference_n` a reader states an imputed row's `effective_n` from."""
    rows, was = _rows(completed_study), None
    assert {aid: (r["sample_size_scope"], r["completion_reference_n"]) for aid, r in rows.items()
            if aid in ("const", "notn", "vary")} == {
        "const": ("analysis_level", "10000"), "notn": ("analysis_level", "10000"),
        "vary": ("variant_level", "3000")}, "fixture"
    table = write_named(tmp_path / "t.tsv", [
        named_row("const", "sample_size_only", sample_size="8000", sample_size_evidence=N_EVIDENCE),
        named_row("notn", "sample_size_only", sample_size="8000", sample_size_kind="effective",
                  sample_size_evidence="an effective size of 8,000, as its authors give it")])
    run = rescale_effects(completed_study, table, into=tmp_path / "fixed")
    assert [plan.factor for plan in run.analyses] == [1.0, 1.0]
    rows, was = _rows(tmp_path / "fixed"), _rows(completed_study)
    assert rows["const"] == {**was["const"], "sample_size": "8000",
                             "completion_reference_n": "8000"}
    assert rows["notn"] == {**was["notn"], "sample_size": "8000", "sample_size_kind": "effective",
                            "completion_reference_n": "8000"}
    assert all(rows[aid] == was[aid] for aid in rows if aid not in ("const", "notn"))

    def files(release: Path) -> dict[str, bytes]:
        return {p.relative_to(release).as_posix(): p.read_bytes()
                for p in release.rglob("*") if p.is_file()}

    old, new = files(completed_study), files(tmp_path / "fixed")
    assert {name for name in old if old[name] != new.get(name)} <= {
        ROOT_MANIFEST, DENSE_MANIFEST, "analyses.tsv", "overview.html"}, "no cell is written"
    assert validate_store(tmp_path / "fixed").ok
    record = _manifest(tmp_path / "fixed")["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    line = record["analyses"][0]
    assert set(line) - effect_rescale.LINE_KEYS == {"sample_size_evidence"}
    assert (line["from"]["sample_size"], line["to"]["completion_reference_n"]) == ("10000", "8000")
    for broken in ({k: v for k, v in line.items() if k != "sample_size_evidence"},
                   {**line, "factor": 2.0},
                   {**line, "to": {**line["to"], "original_sd": "2"}},
                   {**line, "from": {k: v for k, v in line["from"].items()
                                     if k != "completion_reference_n"}}):
        assert effect_rescale.record_faults({**record, "analyses": [broken]}), broken


@pytest.mark.parametrize("row, message", [
    (named_row("vary", "sample_size_only", sample_size="8000", sample_size_evidence=N_EVIDENCE),
     r"'vary': its N is kept per variant \(sample_size_scope 'variant_level'\)"),
    (named_row("const", "sample_size_only", sample_size="8,000", sample_size_evidence=N_EVIDENCE),
     r"'const': its sample_size '8,000' is no whole number of people"),
    (named_row("const", "sample_size_only", sample_size="8000"),
     r"'const': a sample_size needs the sample_size_evidence"),
    (named_row("const", "sample_size_only", sample_size="9000", sample_size_evidence=N_EVIDENCE),
     r"'const': its sample_size 9,000 is not a number its sample_size_evidence states "
     r"\(1, 8,000\)"),
    (named_row("const", "sample_size_only", sample_size="10000",
               sample_size_evidence="10,000 people"), r"'const': .*nothing to correct"),
    (named_row("const", "sample_size_only", sample_size_evidence=N_EVIDENCE),
     r"'const': sample_size_evidence is stated with a sample_size only"),
    (named_row("const", "sample_size_only", sample_size_kind="effective"),
     r"'const': sample_size_kind is stated with a sample_size only"),
    (named_row("const", "sample_size_only", sample_size="8000", sample_size_evidence=N_EVIDENCE,
               sample_size_kind="guess"),
     r"'const': its sample_size_kind 'guess' is not one"),
    # It records a sample size and nothing else: not counts the release does not hold.
    (named_row("const", "sample_size_only", sample_size="8000", sample_size_evidence=N_EVIDENCE,
               n_cases="3000", n_controls="5000"),
     r"'const': sample_size_only keeps the counts: the release holds n_cases '', not '3000'"),
])  # fmt: skip
def test_a_sample_size_row_the_release_contradicts_is_refused_by_name(
    completed_study: Path, tmp_path: Path, row: dict[str, str], message: str
) -> None:
    with pytest.raises(EffectRescaleRefusal, match=message):
        rescale_effects(completed_study, write_named(tmp_path / "t.tsv", [row]), plan_only=True)


def test_correct_sd_at_the_n_its_row_records(stored_n: Path, tmp_path: Path) -> None:
    """A recorded total above the file's own N (#643 issuecomment-8200609879's seven): one
    row measures the SD at the typed N and records it as the study's; the two must agree."""
    evidence = "one n of 5,000 in its file, against a recorded total of 20,000"
    row = named_row("r", "correct_sd", stored_n_evidence=evidence, n="5000", sample_size="5000",
                    sample_size_evidence=evidence)
    (plan,) = rescale_effects(stored_n, write_named(tmp_path / "t.tsv", [row]),
                              plan_only=True).analyses
    assert plan.factor == pytest.approx(2.0, rel=3e-3)
    assert plan.after["sample_size"] == "5000" and plan.before["sample_size"] == "20000"
    with pytest.raises(EffectRescaleRefusal,
                       match=r"'r': correct_sd: its n 5000 and its sample_size 6000 disagree"):
        rescale_effects(stored_n, write_named(tmp_path / "t.tsv", [
            {**row, "sample_size": "6000",
             "sample_size_evidence": evidence + "; 6,000 in Table 1"}]), plan_only=True)


# ── A second rescale of an Analysis: it follows the line it names ─────────────────────────


def test_a_second_rescale_follows_the_last_line_it_names(
    n_typed: dict[str, Any], tmp_path: Path
) -> None:
    """`r` was corrected by `correct_sd`; undoing its SD now is a second rescale, which the
    row allows by naming the line it follows (its `at`), still `r`'s last. A run of the same
    table again then refuses, as the guard against a factor applied twice always did."""
    release = n_typed["path"]
    (first,) = [line for line in _manifest(release)["provenance"]["effect_rescale"]["analyses"]
                if line["analysis_id"] == "r"]
    held = _rows(release)["r"]["original_sd"]
    undo = undo_row("r", sd_to_undo=held, beyond_tolerance="the file's N is 5,000, so 2.4")
    # An N alone moves no cell, so it is never a second rescale and names no line.
    rescale_effects(release, write_named(tmp_path / "n.tsv", [named_row(
        "r", "sample_size_only", sample_size="5000",
        sample_size_evidence="one n of 5,000 in its file")]), plan_only=True)
    for row, refused in (
        (undo, "'r' was rescaled already"),
        ({**undo, "follows": "2026-12-29T00:00:00+00:00"},
         r"'r': follows '2026-12-29T00:00:00\+00:00', not the at of its last line"),
        ({**undo_row("u", sd_to_undo="2.4"), "follows": first["at"]},
         r"'u': follows .* but no line records its cells rescaled"),
    ):
        with pytest.raises(EffectRescaleRefusal, match=refused):
            rescale_effects(release, write_named(tmp_path / "t.tsv", [row]), plan_only=True)
    table = write_named(tmp_path / "t.tsv", [{**undo, "follows": first["at"]}])
    rescale_effects(release, table, into=tmp_path / "fixed")
    record = _manifest(tmp_path / "fixed")["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    lines = [line for line in record["analyses"] if line["analysis_id"] == "r"]
    assert [line["basis"] for line in lines] == ["correct_sd", "undo_estimate"]
    assert lines[1]["follows"] == first["at"] and lines[1]["from"] == first["to"]
    assert lines[1]["factor"] == float(held)
    old, new = query_store(release).analysis("r"), query_store(tmp_path / "fixed").analysis("r")
    np.testing.assert_allclose(new["se"], old["se"] * float(held), rtol=2**-11)
    with pytest.raises(EffectRescaleRefusal, match=r"'r': follows .* not the at of its last"):
        rescale_effects(tmp_path / "fixed", table, plan_only=True)
    for broken in ([first, {k: v for k, v in lines[1].items() if k != "follows"}],
                   [first, {**lines[1], "follows": "2026-12-29T00:00:00+00:00"}],
                   [first, {**lines[1], "from": {**lines[1]["from"], "original_sd": "9"}}],
                   [{**first, "follows": lines[1]["at"]}, lines[1]]):
        others = [line for line in record["analyses"] if line["analysis_id"] != "r"]
        assert effect_rescale.record_faults({**record, "analyses": [*others, *broken]}), broken


def test_a_second_rescale_of_a_release_its_last_line_does_not_describe_is_refused(
    n_typed: dict[str, Any], tmp_path: Path
) -> None:
    """The factor follows from the release's own row: one that is not what its last line
    wrote (edited since) is refused, rather than undone by an SD nothing records."""
    release = copied(n_typed["path"], tmp_path)
    (first,) = [line for line in _manifest(release)["provenance"]["effect_rescale"]["analyses"]
                if line["analysis_id"] == "r"]
    rows = read_analyses(release / "analyses.tsv").rows
    write_analysis_columns(release / "analyses.tsv", {"original_sd": [
        "1.3" if r["analysis_id"] == "r" else r["original_sd"] for r in rows]})
    row = {**undo_row("r", sd_to_undo="1.3", beyond_tolerance="why"), "follows": first["at"]}
    with pytest.raises(EffectRescaleRefusal, match=r"'r': its original_sd '1.3' is not what "
                       r"the line it follows wrote \('1.2\d*'\)"):
        rescale_effects(release, write_named(tmp_path / "t.tsv", [row]), plan_only=True)


def test_a_row_that_moves_no_cell_names_no_line_it_follows(
    n_typed: dict[str, Any], tmp_path: Path
) -> None:
    """`follows` marks a second factor; a row that moves no cell never is one, so naming a line
    is refused rather than written into a record that every later run would refuse (review of
    6276b5b5)."""
    release = n_typed["path"]
    (first,) = [line for line in _manifest(release)["provenance"]["effect_rescale"]["analyses"]
                if line["analysis_id"] == "r"]
    row = {**named_row("r", "sample_size_only", sample_size="5000",
                       sample_size_evidence="one n of 5,000 in its file"), "follows": first["at"]}
    with pytest.raises(EffectRescaleRefusal, match=r"'r': sample_size_only moves no cell, so it "
                       r"follows no line"):
        rescale_effects(release, write_named(tmp_path / "t.tsv", [row]), plan_only=True)


def test_a_plan_whose_record_would_not_read_back_is_refused(
    n_typed: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record a run would write is held to `record_faults` at the plan, before any cell is
    written: a release no later run could read is never published."""
    release = n_typed["path"]
    table = write_named(tmp_path / "n.tsv", [named_row(
        "r", "sample_size_only", sample_size="5000",
        sample_size_evidence="one n of 5,000 in its file")])
    real = effect_rescale.record_faults

    def planted(record: Any) -> list[str]:  # faults only the record this run would write
        new = any(line["basis"] == "sample_size_only" for line in record["analyses"])
        return [*real(record), *(["planted"] if new else [])]

    monkeypatch.setattr(effect_rescale, "record_faults", planted)
    with pytest.raises(EffectRescaleRefusal, match=r"the record it would write is not one it reads"
                       r" back: planted"):
        rescale_effects(release, table, into=tmp_path / "fixed")
    assert not (tmp_path / "fixed").exists()


def test_drift_is_judged_against_what_each_column_s_last_writer_wrote() -> None:
    """Every drifted column is named, and an N an earlier line wrote is held even where the
    last line did not record one (review of 6276b5b5)."""
    scale = dict.fromkeys(effect_rescale.SCALE_COLUMNS, "")
    first = {"to": {**scale, "original_sd": "1.2", "sample_size": "5000"}}
    last = {"to": {**scale, "original_sd": "1.2"}}
    held = {**scale, "original_sd": "1.3", "original_sd_method": "x", "sample_size": "20000"}
    fault = effect_rescale._drift_fault("r", held, [first, last])
    assert fault is not None
    for column, was, wrote in (("original_sd", "1.3", "1.2"), ("original_sd_method", "x", ""),
                               ("sample_size", "20000", "5000")):
        assert f"its {column} {was!r} is not what the line it follows wrote ({wrote!r})" in fault


def test_undo_estimate_refuses_an_n_that_is_no_whole_number(per_sd: Path, tmp_path: Path) -> None:
    """Without per-variant N, its cells are measured at its one N, above the frequency floor;
    a recorded N that is no whole number gives none to measure by, so the row is refused rather
    than measured another way and recorded in a shape no reader accepts (review of 6276b5b5)."""
    release = copied(per_sd, tmp_path)
    rows = read_analyses(release / "analyses.tsv").rows
    write_analysis_columns(release / "analyses.tsv", {"sample_size": [
        "20000.5" if r["analysis_id"] == "r" else r["sample_size"] for r in rows]})
    with pytest.raises(EffectRescaleRefusal, match=r"'r': undo_estimate: its sample_size "
                       r"'20000.5' is no whole number of people"):
        rescale_effects(release, write_named(tmp_path / "t.tsv", [undo_row("r")]),
                        plan_only=True)


def test_a_splice_keeps_an_analysis_s_chained_lines_and_refuses_a_broken_chain(
    n_typed: dict[str, Any], tmp_path: Path
) -> None:
    """A splice holds a record to its writer: one line per Analysis, or a chain whose each
    later line follows the one before."""
    from opengwasdb.splice.add import (
        AddRefused,
        ProvenanceManifest,
        ProvenanceSide,
        refuse_unsupported_provenance,
    )

    release = n_typed["path"]
    (first,) = [line for line in _manifest(release)["provenance"]["effect_rescale"]["analyses"]
                if line["analysis_id"] == "r"]
    held = _rows(release)["r"]["original_sd"]
    table = write_named(tmp_path / "t.tsv", [{**undo_row(
        "r", sd_to_undo=held, beyond_tolerance="why"), "follows": first["at"]}])
    rescale_effects(release, table, into=tmp_path / "fixed")
    record = _manifest(tmp_path / "fixed")["provenance"]["effect_rescale"]
    side = ProvenanceSide("SOURCE", tuple(sorted(N_SD)), adding=True)
    refuse_unsupported_provenance({"effect_rescale": record}, side,
                                  ProvenanceManifest(ROOT_MANIFEST, "0.4.0"))
    unchained = [{k: v for k, v in line.items() if k != "follows"} for line in record["analyses"]]
    with pytest.raises(AddRefused, match="effect_rescale"):
        refuse_unsupported_provenance({"effect_rescale": {**record, "analyses": unchained}}, side,
                                      ProvenanceManifest(ROOT_MANIFEST, "0.4.0"))
