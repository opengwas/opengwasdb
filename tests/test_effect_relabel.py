"""`rescale-effects` sets a published Analysis's effect labels, puts one whose SD is not known
back in its source's units, and gives log odds whose case counts are not known (ADR 0128)."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from opengwasdb.model.analyses import write_analysis_columns
from opengwasdb.model.effect_labels import EFFECT_LABEL_COLUMNS
from opengwasdb.store import effect_rescale
from opengwasdb.store.effect_rescale import EffectRescaleRefusal, rescale_effects
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.validation.validate import validate_store
from tests.dbsnp_writer_fixtures import genome as genome
from tests.test_effect_rescale import (
    _manifest,
    _rows,
    _values,
    named_row,
    undo_row,
    write_named,
)
from tests.test_effect_rescale import (
    mistaken as mistaken,
)

INTERACTION = {"effect_type": "interaction", "effect_exposure": "current smoking",
               "effect_exposure_unit": "yes or no"}

#: `a` was divided by an SD of 4, `d` by an estimated 0.4; `c` is log odds; `e` is untouched.
ROWS = [
    named_row("a", "undo_sd", stored_effect_scale="source_units", effect_unit="mmHg",
              **INTERACTION),
    named_row("c", "labels_only", stored_effect_scale="log_or", effect_derivation="mtag"),
    named_row("d", "undo_sd", stored_effect_scale="log_or", n_cases="unknown",
              n_controls="unknown"),
]
NO_LABELS = dict.fromkeys(EFFECT_LABEL_COLUMNS, "")


@pytest.fixture(scope="module")
def relabelled(mistaken: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("relabelled")
    rescale_effects(mistaken, write_named(root / "t.tsv", ROWS), into=root / "fixed")
    return root / "fixed"


def test_each_row_ends_with_its_labels_and_the_scale_columns_a_build_writes(
    mistaken: Path, relabelled: Path
) -> None:
    was, now = _rows(mistaken), _rows(relabelled)
    assert not set(EFFECT_LABEL_COLUMNS) & set(was["a"]), "fixture: a Store without the columns"
    assert now["a"] == {
        **was["a"], **NO_LABELS, **INTERACTION, "effect_unit": "mmHg",
        "stored_effect_scale": "source_units", "original_effect_scale": "mmHg",
        "original_sd": "", "original_sd_method": "unavailable", "original_sd_dispersion": ""}
    assert now["c"] == {**was["c"], **NO_LABELS, "effect_derivation": "mtag"}
    # Its kind stays: it does not claim counts that nobody has.
    assert now["d"] == {
        **was["d"], **NO_LABELS, "stored_effect_scale": "log_or",
        "original_effect_scale": "log_or", "original_sd": "",
        "original_sd_method": "binary_trait", "original_sd_dispersion": "",
        "n_cases": "", "n_controls": "", "sample_size_kind": "total"}
    for untouched in ("b", "e"):  # a blank label is "not known", never a guess
        assert now[untouched] == {**was[untouched], **NO_LABELS}
    assert validate_store(relabelled).ok


def test_only_the_undone_analyses_cells_move(mistaken: Path, relabelled: Path) -> None:
    factors = np.array([4.0, 1.0, 1.0, 0.4, 1.0])
    grids = [a for a in effect_rescale.se_arrays(mistaken) if a.layout == "grid"]
    assert grids, "fixture"
    for array in grids:
        before, after = _values(mistaken, array), _values(relabelled, array)
        assert np.isfinite(before).any()
        np.testing.assert_allclose(
            after, before * factors[None, : before.shape[1]], rtol=2e-3, equal_nan=True)


def test_labels_only_writes_no_cell_and_is_never_a_second_rescale(
    relabelled: Path, tmp_path: Path
) -> None:
    """A label is corrected by stating another, on an Analysis rescaled already too, and one
    in `source_units` keeps its unit; every label not stated stands."""
    rows = [named_row("a", "labels_only", stored_effect_scale="source_units",
                      effect_exposure_unit="never or current")]
    run = rescale_effects(relabelled, write_named(tmp_path / "t.tsv", rows),
                          into=tmp_path / "again")
    was, now = _rows(relabelled), _rows(tmp_path / "again")
    assert now["a"] == {**was["a"], "effect_exposure_unit": "never or current"}
    assert {k: v for k, v in now.items() if k != "a"} == {k: v for k, v in was.items() if k != "a"}
    assert [plan.factor for plan in run.analyses] == [1.0]
    changed = {
        path.relative_to(relabelled).as_posix() for path in relabelled.rglob("*")
        if path.is_file()
        and path.read_bytes() != (tmp_path / "again" / path.relative_to(relabelled)).read_bytes()}
    assert changed and not [name for name in changed if "/c/" in name], changed
    provenance = _manifest(tmp_path / "again")["provenance"]
    assert effect_rescale.record_faults(provenance["effect_rescale"]) == []
    assert provenance["lineage"][-1]["reason"] == "effect labels set for 1 Analyses"
    assert validate_store(tmp_path / "again").ok


@pytest.mark.parametrize("row, message", [
    (named_row("a", "undo_sd", stored_effect_scale="source_units"), "but no effect_unit"),
    (named_row("a", "undo_sd", stored_effect_scale="log_or", n_cases="250", n_controls="750",
               effect_unit="mmHg"), "which is its unit"),
    # `a` was divided by 4: the numbers are per SD, and calling them mmHg would be false.
    (named_row("a", "label_only", stored_effect_scale="source_units", effect_unit="mmHg"),
     "its SE was divided by 4"),
    (named_row("c", "divide_sd", stored_effect_scale="source_units", effect_unit="mmHg",
               source_unit="mmHg"), "divide_sd gives sd only"),
    (named_row("c", "labels_only", stored_effect_scale="log_or"), "labels_only needs one of"),
    (named_row("c", "labels_only", effect_derivation="mtag"), "labels_only keeps the scale"),
    (named_row("c", "labels_only", stored_effect_scale="log_or", n_cases="1",
               effect_derivation="mtag"), "contradicts the release's 300"),
    (named_row("c", "labels_only", stored_effect_scale="log_or", effect_type="interaction"),
     "but no effect_exposure"),
    (named_row("c", "labels_only", stored_effect_scale="log_or", effect_type="gxe"),
     "invalid effect_type 'gxe'"),
    # A count nobody gave is still refused: the row must say it is not known, in both cells.
    (named_row("a", "undo_sd", stored_effect_scale="log_or"), "needs a positive whole n_cases"),
    (named_row("a", "undo_sd", stored_effect_scale="log_or", n_cases="unknown"),
     "in both n_cases and n_controls"),
    (named_row("a", "linear_0_1", stored_effect_scale="log_or", n_cases="unknown",
               n_controls="unknown"), "'unknown' counts are for undo_sd or label_only"),
    (named_row("c", "label_only", stored_effect_scale="log_hazard", n_cases="unknown",
               n_controls="unknown"), "contradicts the release's 300"),
])  # fmt: skip
def test_a_row_that_contradicts_itself_or_the_release_is_refused(
    mistaken: Path, tmp_path: Path, row: dict[str, str], message: str
) -> None:
    with pytest.raises(EffectRescaleRefusal, match=message):
        rescale_effects(mistaken, write_named(tmp_path / "t.tsv", [row]), into=tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("row, message", [
    (named_row("a", "undo_sd", stored_effect_scale="log_or", n_cases="1", n_controls="1"),
     "out of source_units"),
    (named_row("d", "sample_size_only", stored_effect_scale="log_or", sample_size="5",
               sample_size_evidence="5 people", effect_type="additive"),
     "sample_size_only sets no effect label"),
])  # fmt: skip
def test_a_row_the_relabelled_release_contradicts_is_refused(
    relabelled: Path, tmp_path: Path, row: dict[str, str], message: str
) -> None:
    at = _manifest(relabelled)["provenance"]["effect_rescale"]["analyses"][0]["at"]
    row = row if row["basis"] == "sample_size_only" else {**row, "follows": at}
    with pytest.raises(EffectRescaleRefusal, match=message):
        rescale_effects(relabelled, write_named(tmp_path / "t.tsv", [row]), plan_only=True)


def test_unknown_counts_beside_a_case_control_sample_size_are_refused(
    mistaken: Path, tmp_path: Path
) -> None:
    """The sample size would still claim cases and controls that nothing gives."""
    release = tmp_path / "release"
    shutil.copytree(mistaken, release)
    table = release / "analyses.tsv"
    write_analysis_columns(table, {"sample_size_kind": [
        "case_control" if row["analysis_id"] == "a" else row["sample_size_kind"]
        for row in read_analyses(table).rows]})
    row = named_row("a", "undo_sd", stored_effect_scale="log_or", n_cases="unknown",
                    n_controls="unknown")
    with pytest.raises(EffectRescaleRefusal, match="sample_size_kind 'case_control' does not"):
        rescale_effects(release, write_named(tmp_path / "t.tsv", [row]), plan_only=True)


def test_an_interaction_by_its_type_gives_no_sd_to_undo_an_estimate_by() -> None:
    assert undo_row("r")["basis"] == "undo_estimate"
    row = {"analysis_label": "Lung function", "effect_type": "interaction"}
    assert "effect_type is 'interaction'" in str(effect_rescale._interaction(row))
    assert effect_rescale._interaction({**row, "effect_type": "additive"}) is None
    assert effect_rescale._interaction({**row, "effect_type": ""}) is None


def _edit(record: dict[str, Any], line: int, **labels: str | None) -> dict[str, Any]:
    edited = copy.deepcopy(record)
    for name, value in labels.items():
        for side in ("from", "to"):
            if value is None:
                del edited["analyses"][line][side][name]
        if value is not None:
            edited["analyses"][line]["to"][name] = value
    return edited


def test_the_record_holds_the_labels_and_refuses_ones_no_run_writes(relabelled: Path) -> None:
    record = _manifest(relabelled)["provenance"]["effect_rescale"]
    assert effect_rescale.record_faults(record) == []
    a, c, d = record["analyses"]
    assert a["to"]["effect_unit"] == "mmHg" and a["from"]["effect_unit"] == ""
    assert not set(EFFECT_LABEL_COLUMNS) & set(d["to"]), "a row that sets no label records none"
    assert c["factor"] == 1.0
    for wrong in (
        _edit(record, 0, effect_unit=""),  # source units without a unit
        _edit(record, 0, effect_type="gxe"),  # outside the vocabulary
        _edit(record, 0, effect_exposure=None),  # four labels of the five
        _edit(record, 0, **dict.fromkeys(EFFECT_LABEL_COLUMNS)),  # source units, no labels
        _edit(record, 1, **dict.fromkeys(EFFECT_LABEL_COLUMNS)),  # labels_only, no labels
        _edit(record, 1, stored_effect_scale="log_hazard"),  # labels_only moved the scale
    ):
        assert effect_rescale.record_faults(wrong), wrong["analyses"][:2]
