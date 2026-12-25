"""Tests for opengwasdb/overview.py -- overview.html's house-style redesign
(issue #36) and its gather/render split (issue #57)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest
from dense_sources import build_dense_fixture

from opengwasdb import overview as overview_module
from opengwasdb.layouts.dense.indexed_subsets import build_indexed_subset
from opengwasdb.layouts.dense.rho import build_dense_rho
from opengwasdb.overview import (
    gather_store_overview,
    write_overview_html,
)
from opengwasdb.store_reader.analyses import AnalysesTable, read_analyses


def _table() -> AnalysesTable:
    return AnalysesTable(
        fieldnames=("analysis_index", "analysis_id", "phenotype_label", "sample_size"),
        rows=(
            {
                "analysis_index": "0",
                "analysis_id": "a1",
                "phenotype_label": "Height",
                "sample_size": "1000",
            },
            {
                "analysis_index": "1",
                "analysis_id": "a2",
                "phenotype_label": "",
                "sample_size": "",
            },
        ),
    )


def _write_manifest(store_path: Path) -> None:
    manifest = {
        "store_id": "fixture-store",
        "release_id": "v1",
        "completion_state": "observed_only",
    }
    (store_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_overview_html_header_summarises_manifest(tmp_path):
    _write_manifest(tmp_path)
    out = write_overview_html(tmp_path, _table())
    content = out.read_text(encoding="utf-8")
    assert "fixture-store" in content
    assert "release v1" in content
    assert "observed_only" in content
    assert "2 Analyses" in content


def test_overview_html_degrades_gracefully_without_manifest(tmp_path):
    out = write_overview_html(tmp_path, _table())
    content = out.read_text(encoding="utf-8")
    assert "2 Analyses" in content


# ── Rho Matrix tab (issue #41, ADR 0025) ─────────────────────────────────────

_RHO_SOURCE_HEADER = "\t".join(
    [
        "analysis_id", "phenotype_id", "phenotype_label", "analysis_label",
        "chromosome", "position", "effect_allele", "other_allele",
        "z", "se", "rsid", "stored_effect_scale",
    ]
)


def _build_rho_store(
    tmp_path: Path, *, n_analyses: int = 6, n_variants: int = 80, min_nulls: int = 5
) -> Path:
    """A small real Dense store with a computed Rho Matrix -- analysis 1 is
    correlated with analysis 0 (rho ~0.6), the rest are independent, so the
    Rho tab has non-trivial content to render (histogram spread, a
    top-positive pair, a clustered heatmap)."""
    rng = np.random.default_rng(0)
    base = rng.standard_normal(n_variants)
    rows = []
    for a in range(n_analyses):
        z = (
            0.6 * base + math.sqrt(1 - 0.6**2) * rng.standard_normal(n_variants)
            if a == 1
            else rng.standard_normal(n_variants)
        )
        for v in range(n_variants):
            pos = (v + 1) * 100
            rows.append(
                f"a{a}\tp{a}\tTrait {a}\tTrait {a} primary\t1\t{pos}\tA\tG\t"
                f"{z[v]:.5f}\t1.0\trs{v}\tsd"
            )
    source = tmp_path / "rho_source.tsv"
    source.write_text(_RHO_SOURCE_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

    store = tmp_path / "rho-store.opengwasdb"
    build_dense_fixture(
        [source], store, store_id="rho-fixture", release_id="v1", reference_assembly="GRCh37"
    )
    build_dense_rho(store, window_bp=50, z_thresh=1.0, min_nulls=min_nulls, n_workers=1)
    return store


def _rho_section(content: str) -> str:
    return content.split('id="tab-rho"')[1].split('id="tab-guide"')[0]


# ── The renderer takes a value, not a store (issue #57) ─────────────────────


# ── The gather step (issue #57) ─────────────────────────────────────────────


def test_gather_store_overview_lets_an_unexpected_failure_propagate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only failures an absent or damaged artifact raises are degraded.

    A failure the gather step has no account of -- here opening `data.zarr`
    raising `RuntimeError` -- must abort the gather rather than be read as "this
    release has no Rho Matrix", which is how a store that cannot be read gets
    rendered as a page that looks complete (issue #57; CONTRIBUTING, "fail
    loudly over degrading quietly"). A broad `except Exception` in the probe
    turns this red.
    """
    _write_manifest(tmp_path)
    (tmp_path / "data.zarr").mkdir()

    def explode(*_args: object, **_kwargs: object) -> NoReturn:
        raise RuntimeError("the zarr stack is broken")

    monkeypatch.setattr(overview_module, "release_arrays", explode)

    with pytest.raises(RuntimeError, match="the zarr stack is broken"):
        gather_store_overview(tmp_path, _table())


def test_rho_tab_heatmap_embeds_json_payload_with_nan_as_null(tmp_path):
    # A high min_nulls with only 80 variants per analysis guarantees some
    # pairs are NaN (below support floor) -- JSON must encode that as `null`,
    # not a bare `NaN` token (invalid JSON).
    store = _build_rho_store(tmp_path, min_nulls=1000)
    table = read_analyses(store / "analyses.tsv")
    content = write_overview_html(store, table).read_text(encoding="utf-8")
    section = _rho_section(content)

    assert 'class="rho-heatmap-data"' in section
    payload = json.loads(section.split('class="rho-heatmap-data">')[1].split("</script>")[0])
    assert payload["k"] == 6  # min(300, n_analyses)
    assert len(payload["labels"]) == 6
    assert len(payload["rho"]) == 36  # k * k, row-major
    assert any(v is None for v in payload["rho"])  # NaN pairs -> JSON null
    assert "NaN" not in json.dumps(payload)


# ── Indexed Variant Subsets tab (issue #267, ADR 0061) ──────────────────────


def _indexed_subset_variant_list(tmp_path: Path) -> Path:
    """Three canonical ALIDs: two in the fixture store, one absent."""
    path = tmp_path / "hm3.alid.txt"
    path.write_text("1:100:A:G\n1:200:A:G\n1:999999:A:G\n", encoding="utf-8")
    return path


def _build_indexed_subset_store(
    tmp_path: Path, *, subset_name: str = "hm3", n_variants: int = 20
) -> Path:
    """A small real Dense store carrying one published Indexed Variant Subset."""
    rows = []
    for a in range(2):
        for v in range(n_variants):
            pos = (v + 1) * 100
            rows.append(
                f"a{a}\tp{a}\tTrait {a}\tTrait {a} primary\t1\t{pos}\tA\tG\t"
                f"{1.0 + 0.1 * a + 0.01 * v:.5f}\t1.0\trs{v}\tsd"
            )
    source = tmp_path / "idx_source.tsv"
    source.write_text(_RHO_SOURCE_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    store = tmp_path / f"{subset_name}-store.opengwasdb"
    build_dense_fixture(
        [source],
        store,
        store_id="idx-fixture",
        release_id="idx-v1",
        reference_assembly="GRCh38",
    )
    build_indexed_subset(
        store,
        subset_name,
        _indexed_subset_variant_list(tmp_path),
        reference_assembly="GRCh38",
        n_workers=1,
    )
    return store


def _indexed_subsets_section(content: str) -> str:
    return content.split('id="tab-indexed-subsets"')[1].split('id="tab-guide"')[0]


def test_indexed_subsets_tab_marks_unreadable_group(tmp_path):
    store = _build_indexed_subset_store(tmp_path)
    damaged = store / "data.zarr" / "indexed_subsets" / "broken"
    damaged.mkdir()
    (damaged / "zarr.json").write_text("not json", encoding="utf-8")
    table = read_analyses(store / "analyses.tsv")

    content = write_overview_html(store, table).read_text(encoding="utf-8")
    section = _indexed_subsets_section(content)

    # The valid subset still renders, and the unreadable directory is surfaced
    # as an invalid entry rather than silently dropped (an omitted invalid group
    # and a store with no group would otherwise look identical).
    assert ">hm3<" in section
    assert "Invalid or unreadable entries" in section
    assert "broken" in section
    assert "unreadable Zarr group" in section
    # ...and it is not also rendered as a valid row or counted in the totals.
    valid_rows = section.split('id="indexed-subsets"')[1]
    assert "broken" not in valid_rows


def test_indexed_subsets_tab_marks_a_recorded_name_mismatch(tmp_path):
    store = _build_indexed_subset_store(tmp_path, subset_name="hm3")
    namespace = store / "data.zarr" / "indexed_subsets"
    (namespace / "hm3").rename(namespace / "panel")
    table = read_analyses(store / "analyses.tsv")

    content = write_overview_html(store, table).read_text(encoding="utf-8")
    section = _indexed_subsets_section(content)

    # The directory name is the identity; the recorded `hm3` is flagged, not
    # silently used to relabel the `panel` directory -- and an invalid entry is
    # not also listed/counted as a valid one.
    assert "panel" in section
    assert "disagrees with its directory name" in section
    assert "recorded name" in section
    assert "hm3" in section
    assert 'id="indexed-subsets"' not in section
    assert "No readable published subsets" in section


def test_indexed_subsets_tab_marks_a_partial_group(tmp_path):
    store = _build_indexed_subset_store(tmp_path)
    shutil.rmtree(store / "data.zarr" / "indexed_subsets" / "hm3" / "z")
    table = read_analyses(store / "analyses.tsv")

    content = write_overview_html(store, table).read_text(encoding="utf-8")
    section = _indexed_subsets_section(content)

    # The structural read seam catches a missing plane; the incomplete group is
    # flagged and not rendered/counted as a valid subset.
    assert "missing arrays" in section
    assert "No readable published subsets" in section
    assert 'id="indexed-subsets"' not in section


def _section_after_manifest_damage(tmp_path: Path, damage) -> str:
    store = _build_indexed_subset_store(tmp_path)
    damage(store)
    table = read_analyses(store / "analyses.tsv")
    content = write_overview_html(store, table).read_text(encoding="utf-8")
    return _indexed_subsets_section(content)


def _assert_structural_failure_is_flagged(section: str) -> None:
    assert "hm3" in section
    assert "Invalid or unreadable entries" in section
    assert "structural check could not read the store or group" in section
    assert 'id="indexed-subsets"' not in section


def test_indexed_subsets_tab_survives_a_corrupt_manifest(tmp_path):
    def corrupt(store):
        (store / "manifest.json").write_text("{not json", encoding="utf-8")

    section = _section_after_manifest_damage(tmp_path, corrupt)
    _assert_structural_failure_is_flagged(section)


def test_indexed_subset_value_leaves_an_absence_no_decision_defines_blank() -> None:
    """Only an attribute a decision gives a meaning to is filled in.

    The rest read blank, how the page shows every other unrecorded value, rather
    than as an invented number or a crash.
    """
    assert overview_module._indexed_subset_value({}, "overflow_only_count") == "0"
    assert overview_module._indexed_subset_value({}, "absent_count") == ""
    assert overview_module._indexed_subset_value({}, "created_at") == ""


@pytest.mark.parametrize("format_version", ["0.3.0"])
def test_guide_describes_every_file_a_release_carries(format_version: str) -> None:
    # The fallback keeps an unknown file visible, but a file this package
    # writes must say what it is: 0.3.0's sidecars once read "Internal store
    # file." and `variants.tsv.gz` "Read via the query API", which 0.3.0's
    # queries never do (ADR 0102).
    from opengwasdb.store.open import envelope_at
    from opengwasdb.store_reader.enums import CompletionState, PrimaryStorageLayout

    names: set[str] = set()
    for layout in PrimaryStorageLayout:
        for state in CompletionState:
            for component in (False, True) if layout is PrimaryStorageLayout.HYBRID else (False,):
                names |= envelope_at(layout, format_version, state, dense_component=component)
    assert {"variants.tsv.gz", "manifest.json"} <= names
    undescribed = sorted(names - overview_module._FILE_DESCRIPTIONS.keys())
    assert undescribed == []
    if format_version == "0.3.0":
        description = overview_module._FILE_DESCRIPTIONS["variants.tsv.gz"][1]
        assert "no query reads it" in description
