"""Indexed Variant Subsets on Reference-Completed Dense stores (issue #266).

Issue #264 built the artifact for Observed-Only Dense releases and #265 wired
the selected-Analysis query to it.  This module pins the Reference-Completed
half: the index must carry the per-cell imputed mask and the subset reference
EAF, decode an imputed cell to the panel's frequency while leaving an observed
cell whose source reported none absent, and reproduce the ordinary
selected-Analysis result field for field -- including ``association_status``
and ``observed_only``.

Two fixtures reach the two EAF shapes a completed Dense release can have:

* the completed release with cohort EAF carries an ``eaf`` plane (its source
  reported frequencies) *and* reference EAF: observed cells read the cohort's
  value, an observed cell with no cohort value stays NaN, and the one imputed
  cell reads the panel's.
* the reference-only completed release carries reference EAF with **no**
  ``eaf`` plane at all (issue #113): every observed cell is NaN and only the
  imputed cell reads a frequency.  A reader that skipped the reference on the
  array's absence would return NaN there -- plausible, wrong, and exactly the
  class of defect this project refuses.

Each fixture is asserted to reach those states before anything is asserted
about the index (CONTRIBUTING.md, "A test that cannot fail is worse than no
test").
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from dense_sources import build_dense_from_records
from test_dense_completion import (
    _SIGNAL_N,
    _SIGNAL_POSITIONS,
    _SIGNAL_Z_TRUE,
    write_signal_panel,
)
from test_indexed_subset_query import _assert_results_equal, _invoke, _ordinary_filtered
from test_indexed_subsets import _index_group

from opengwasdb.completion.ld_panel import PanelSource
from opengwasdb.completion.options import CompletionOptions
from opengwasdb.layouts.dense.build import NormalisedAssociation
from opengwasdb.layouts.dense.complete import complete_dense_store
from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset
from opengwasdb.model.analyses import write_analyses
from opengwasdb.query import query_store
from opengwasdb.store.open import open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.indexed import open_indexed_subset
from opengwasdb.validation import validate_store
from opengwasdb.variants import CanonicalVariant
from opengwasdb.variants.axis import VariantAxis

#: The imputation target, left out of a1's source rows and held by the panel.
IMPUTED = 6
#: An observed cell whose source reported no frequency; the panel holds one.
NO_COHORT_EAF = 3
#: A canonical ALID the Store Variant Table does not carry.
ABSENT_ALID = "1:9999999:A:G"
#: The validation rule the corruption tests run.
INDEXED = "subsets.indexed"


def alid(variant_index: int) -> str:
    return f"1:{_SIGNAL_POSITIONS[variant_index]}:A:G"


def _record(
    analysis_id: str, variant_index: int, z: float, eaf: float | None
) -> NormalisedAssociation:
    return NormalisedAssociation(
        analysis_id,
        CanonicalVariant("1", _SIGNAL_POSITIONS[variant_index], "A", "G"),
        z=z,
        se=0.2,
        eaf=eaf,
    )


def _source_with_cohort_eaf(store: Path) -> Path:
    """EUR a1 observes all but the target; EAS a2 stays observed-only.

    a1's cell at ``NO_COHORT_EAF`` carries no cohort frequency.  a2 is left
    observed-only by its persisted ancestry.
    """
    records: list[NormalisedAssociation] = []
    for i, z in enumerate(_SIGNAL_Z_TRUE):
        if i == IMPUTED:
            continue
        records.append(_record("a1", i, float(z), None if i == NO_COHORT_EAF else 0.2))
    records.append(_record("a2", IMPUTED, 2.0, 0.25))
    records.append(_record("a2", 0, 1.0, 0.15))
    build_dense_from_records(
        records,
        store,
        store_id="completion-fixture",
        release_id="observed-v1",
        reference_assembly="GRCh38",
    )
    table = read_analyses(store / "analyses.tsv")
    for row in table.rows:
        row["assigned_ancestry"] = {"a1": "EUR", "a2": "EAS"}[row["analysis_id"]]
    write_analyses(store / "analyses.tsv", table)
    return store


def _source_without_cohort_eaf(store: Path) -> Path:
    """a1 observes every position but the target and reports no frequency at all."""
    records = [
        _record("a1", i, float(z), None)
        for i, z in enumerate(_SIGNAL_Z_TRUE)
        if i != IMPUTED
    ]
    build_dense_from_records(
        records,
        store,
        store_id="reference-only-fixture",
        release_id="observed-v1",
        reference_assembly="GRCh38",
    )
    return store


@pytest.fixture(scope="module")
def _signal_panel_seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_signal_panel(tmp_path_factory.mktemp("indexed-completion-panel") / "signal_panel")


def _completed_with_subset(
    root: Path, source: Callable[[Path], Path], panel_seed: Path
) -> Path:
    """Complete `source`'s release against a private panel copy and index all of it."""
    observed = source(root / "observed.opengwasdb")
    panel = shutil.copytree(panel_seed, root / "signal_panel")
    store = root / "completed.opengwasdb"
    complete_dense_store(
        observed, store, PanelSource(panel, ancestry="EUR"),
        CompletionOptions(min_cor=0.0, release_id="comp-v1"),
    )
    listing = root / "hm3.alid.txt"
    listing.write_text(
        "\n".join([*(alid(i) for i in range(_SIGNAL_N)), ABSENT_ALID]) + "\n",
        encoding="utf-8",
    )
    build_indexed_subset(store, "hm3", listing, reference_assembly="GRCh38", n_workers=1)
    return store


@pytest.fixture(scope="module")
def _completed_store_seed(
    tmp_path_factory: pytest.TempPathFactory, _signal_panel_seed: Path
) -> Path:
    """The completed release with cohort EAF and its `hm3` subset; never written to."""
    return _completed_with_subset(
        tmp_path_factory.mktemp("indexed-completion-completed"),
        _source_with_cohort_eaf,
        _signal_panel_seed,
    )


@pytest.fixture
def completed_store(tmp_path: Path, _completed_store_seed: Path) -> Path:
    return shutil.copytree(_completed_store_seed, tmp_path / "cohort-comp.opengwasdb")


def _analyse(store: Path, analysis_id: str, **kwargs: object) -> dict[str, np.ndarray]:
    with query_store(store) as query:
        return query.analysis(analysis_id, **kwargs)


def _variant_index_of(store: Path, variant: int) -> int:
    axis = VariantAxis(store)
    try:
        record = axis.by_identifier(alid(variant))
    finally:
        axis.close()
    assert record is not None, f"fixture must hold {alid(variant)}"
    return int(record.variant_index)


def test_indexed_equals_ordinary_and_each_eaf_comes_from_its_own_source(
    _completed_store_seed: Path,
) -> None:
    store = _completed_store_seed
    target = _variant_index_of(store, IMPUTED)
    no_cohort = _variant_index_of(store, NO_COHORT_EAF)
    root = open_store(store).arrays(mode="r")
    assert int(root["imputed"][:].sum()) == 1, "the fixture must hold exactly one imputed cell"
    reference = root["eaf_reference"][:]
    assert np.isfinite(reference[target]) and np.isfinite(reference[no_cohort]), (
        "the panel must hold a frequency to read, and one to leak"
    )
    subset = open_indexed_subset(store, "hm3")
    assert subset.has_imputed and subset.has_eaf
    assert (subset.resolved_count, subset.absent_count) == (_SIGNAL_N, 1)

    for analysis_id in ("a1", "a2"):
        for observed_only in (False, True):
            ordinary = _analyse(store, analysis_id, observed_only=observed_only)
            indexed = _analyse(
                store, analysis_id, observed_only=observed_only, indexed_subset="hm3"
            )
            expected = _ordinary_filtered(ordinary, subset.variant_index)
            assert len(expected["z"]) > 0, "the fixture must return rows"
            _assert_results_equal(indexed, expected)

    a1 = _analyse(store, "a1", indexed_subset="hm3")
    status = dict(zip(a1["variant_index"], a1["association_status"], strict=True))
    eaf = dict(zip(a1["variant_index"], a1["eaf"], strict=True))
    assert status[target] == "imputed"
    assert eaf[target] == pytest.approx(float(reference[target]))
    assert status[no_cohort] == "observed"
    assert np.isnan(eaf[no_cohort]), (
        "an observed cell with no cohort frequency must stay absent, never the panel's"
    )
    # a2 observed the same variant and was not completed; a1's imputed cell must
    # not make a2's observed cell read as imputed.
    a2 = _analyse(store, "a2", indexed_subset="hm3")
    assert a2["variant_index"].tolist() == [_variant_index_of(store, 0), target]
    assert set(a2["association_status"]) == {"observed"}
    assert validate_store(store, rules={INDEXED}).ok, "the clean control"


def test_build_on_reference_only_release_carries_reference_without_eaf(
    tmp_path: Path, _signal_panel_seed: Path
) -> None:
    store = _completed_with_subset(tmp_path, _source_without_cohort_eaf, _signal_panel_seed)
    manifest = open_store(store).manifest
    assert manifest.encoding.eaf.reference and manifest.encoding.eaf.is_absent, (
        "the fixture must reach the no-eaf-plane branch"
    )
    assert int(open_store(store).arrays(mode="r")["imputed"][:].sum()) == 1
    group = _index_group(store, "hm3")
    assert "eaf" not in group
    assert "eaf_reference" in group
    assert "imputed" in group
    subset = open_indexed_subset(store, "hm3")
    assert subset.has_eaf is False

    ordinary = _analyse(store, "a1")
    indexed = _analyse(store, "a1", indexed_subset="hm3")
    _assert_results_equal(indexed, _ordinary_filtered(ordinary, subset.variant_index))
    eaf = dict(zip(indexed["variant_index"], indexed["eaf"], strict=True))
    assert eaf[_variant_index_of(store, IMPUTED)] == pytest.approx(0.3, abs=1e-6)
    assert np.isnan(eaf[_variant_index_of(store, 0)])
    assert validate_store(store, rules={INDEXED}).ok


def test_damaged_mask_is_refused_by_the_cli(completed_store: Path) -> None:
    """A float mask a decoder would coerce to 0 while a truthy test sees imputed."""
    group = _index_group(completed_store, "hm3")
    n_analyses = int(group.attrs["n_analyses"])
    n_subset = int(group.attrs["n_subset_variants"])
    values = np.zeros((n_analyses, n_subset), dtype="float32")
    values[0, 0] = 0.5
    del group["imputed"]
    group.create_array("imputed", chunks=(1, n_subset), shards=(1, n_subset), data=values)

    code, output = _invoke(completed_store, "a1", "--indexed-subset", "hm3", "--format", "json")
    assert code == 1, output
    assert "error:" in output, output
    assert str(completed_store) in output and "hm3" in output, output


def _set(name: str, index: tuple[int, ...], value: float) -> Callable[[Path], None]:
    def damage(store: Path) -> None:
        group = _index_group(store, "hm3")
        values = np.asarray(group[name][:])
        values[index] = value
        group[name][:] = values

    return damage


def _delete(name: str) -> Callable[[Path], None]:
    def damage(store: Path) -> None:
        del _index_group(store, "hm3")[name]

    return damage


def _short_reference(store: Path) -> None:
    group = _index_group(store, "hm3")
    values = np.asarray(group["eaf_reference"][: _SIGNAL_N - 1])
    del group["eaf_reference"]
    group.create_array(
        "eaf_reference", chunks=(_SIGNAL_N - 1,), shards=(_SIGNAL_N - 1,), data=values
    )


#: (damage, phrases one finding must hold).
CORRUPTIONS: dict[str, tuple[Callable[[Path], None], tuple[str, ...]]] = {
    # a1's observed first cell marked imputed.
    "flipped mask": (_set("imputed", (0, 0), 1), ("imputed mask disagrees",)),
    # a2 has no association at slot 1: that missing cell marked imputed.
    "imputed missing cell": (_set("imputed", (1, 1), 1), ("marks a missing Z/SE cell imputed",)),
    "non-boolean mask": (_set("imputed", (0, 0), 2), ("values other than 0 and 1",)),
    "reference value": (_set("eaf_reference", (IMPUTED,), 0.9), ("eaf_reference disagrees",)),
    "missing mask": (_delete("imputed"), ("imputed", "missing")),
    "short reference": (_short_reference, ("eaf_reference has", "variants")),
}


@pytest.mark.parametrize("corruption", list(CORRUPTIONS))
def test_validation_rejects_a_damaged_completed_index(
    completed_store: Path, corruption: str
) -> None:
    damage, phrases = CORRUPTIONS[corruption]
    damage(completed_store)
    errors = validate_store(completed_store, rules={INDEXED}).errors
    assert any(all(p in error for p in phrases) for error in errors), errors
